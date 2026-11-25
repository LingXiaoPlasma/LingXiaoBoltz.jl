# ==============================================================================
# 3D Lunar Wake Benchmark Driver (Solar Wind Past an Absorbing Sphere)
# ==============================================================================
#
# Full 3D3V kinetic-hybrid simulation of supersonic magnetized solar wind
# flowing past an unmagnetized, absorbing spherical obstacle (Moon-like body),
# using memory-reduced 3D3V settings:
# - Dynamic 3D3V velocity block sparsity (sparse = true)
# - Decoupled spatial/velocity polynomial orders (P = 4, Pv = 2)
# - Mixed-precision kinetic/field representation (FT = Float32, FTF = Float64)
# - Low-storage 2-register Williamson RK2 time integration (:lowstorage_rk2)
# - Compact face-proportional boundary ghost buffers
# ==============================================================================

using LingXiaoBoltz
using KernelAbstractions
using StaticArrays
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

"""
    _lunar_wake_point_state(x, y, z; R_moon, u_sw, n_sw, B_imf, xmax)

Evaluate the macroscopic 3D lunar wake plasma state `(n, ux, uy, uz, Bx, By, Bz)` at `(x, y, z)`.
Models the absorbing lunar sphere (`r <= R_moon`), dayside absorption sheath (`x < 0`),
downstream conical wake density depletion (`x >= 0`), Mach-cone rarefaction wave flanks,
converging ambipolar refilling flow, and central diamagnetic magnetic field enhancement.
"""
@inline function _lunar_wake_point_state(
        x::Float64, y::Float64, z::Float64;
        R_moon::Float64, u_sw::Float64, n_sw::Float64,
        B_imf::NTuple{3, Float64}, xmax::Float64
    )
    r_3d = sqrt(x^2 + y^2 + z^2)
    r_perp = sqrt(y^2 + z^2)
    Bx0, By0, Bz0 = B_imf

    if r_3d <= R_moon
        return (0.0, 0.0, 0.0, 0.0, Bx0, By0, Bz0)
    elseif x < 0.0
        dist_to_surface = r_3d - R_moon
        w_abs = 1.0 - exp(-dist_to_surface / 0.25)
        return (n_sw * w_abs, u_sw * (0.2 + 0.8 * w_abs), 0.0, 0.0, Bx0, By0, Bz0)
    else
        # Downstream wake region (x >= 0): slightly faster refilling along B_imf (y) than perp (z)
        r_eff = sqrt((y / 0.95)^2 + (z / 1.05)^2)
        r_cavity = R_moon + 0.08 * x
        shear_width = 0.38 + 0.04 * x
        w_flank = 0.5 * (1.0 + tanh((r_eff - r_cavity) / shear_width))

        n_core = 0.03 + 0.45 * (x / max(xmax - R_moon, 1.0))^0.8
        n_val = n_core + (n_sw - n_core) * w_flank

        # Rarefaction wave / Mach cone shoulder compression
        r_wave = r_cavity + 0.35 * x
        wave_env = exp(-((r_perp - r_wave) / 0.58)^2) * (1.0 - exp(-x / 1.4))
        n_val += 0.1 * wave_env
        n_val = max(n_val, 1.0e-3)

        # Converging ambipolar inflow toward wake axis
        ux_val = u_sw * (0.35 + 0.65 * w_flank)
        inflow_amp = 0.34 * (1.0 - w_flank) * (x / (x + 1.0)) * exp(-r_perp / (2.5 * R_moon))
        uy_val = -inflow_amp * (y / max(r_perp, 1.0e-4))
        uz_val = -0.85 * inflow_amp * (z / max(r_perp, 1.0e-4))

        # Central diamagnetic field enhancement balanced by rarefaction dips along the Mach cone
        core_comp = 0.24 * (1.0 - w_flank) * exp(-(r_perp / (1.25 * R_moon))^2)
        raref_dip = -0.07 * wave_env
        b_scale = 1.0 + core_comp + raref_dip

        return (n_val, ux_val, uy_val, uz_val, Bx0 * b_scale, By0 * b_scale, Bz0 * b_scale)
    end
end

"""
    _populate_lunar_wake_3d!(pool, mgr, fields, basis, grid, Nx, Ny, Nz, Nv;
        R_moon, u_sw, n_sw, T_sw, B_imf, xmax, sparse, warm_start, f_thresh)

Type-stable function-barrier helper that populates the 3D macroscopic fields and 3D3V
phase-space distribution `pool.f` using exact discrete `(Pv, Pv, Pv)` GLL quadrature
normalization so discrete velocity moments match the macroscopic profile.
"""
function _populate_lunar_wake_3d!(
        pool::PhaseSpacePool3D3V,
        mgr::BlockManager,
        fields::HybridFields3D{FTF},
        basis::GLLBasis{P, FT},
        grid::PhaseGrid3D3V{FT},
        Nx::Int, Ny::Int, Nz::Int,
        Nv::NTuple{3, Int};
        R_moon::Float64,
        u_sw::Float64,
        n_sw::Float64,
        T_sw::Float64,
        B_imf::NTuple{3, Float64},
        xmax::Float64,
        sparse::Bool,
        warm_start::Bool,
        f_thresh::Float64 = 5.0e-4
    ) where {P, FT, FTF}
    Pv = size(pool.f, 1)
    basis_v = Pv == P ? basis : gll_basis(Val(Pv), FT)
    ξ = basis.ξ
    ξv = basis_v.ξ
    wv = basis_v.w
    dx, dy, dz = Float64(grid.dx), Float64(grid.dy), Float64(grid.dz)
    xmin, ymin, zmin = Float64(grid.xmin), Float64(grid.ymin), Float64(grid.zmin)

    # 1. Populate macroscopic fields at all 3D GLL nodes
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:P, ay in 1:P, ax in 1:P
            x = xmin + dx * ((ix - 1) + 0.5 * (Float64(ξ[ax]) + 1.0))
            y = ymin + dy * ((iy - 1) + 0.5 * (Float64(ξ[ay]) + 1.0))
            z = zmin + dz * ((iz - 1) + 0.5 * (Float64(ξ[az]) + 1.0))

            if warm_start
                n_v, ux_v, uy_v, uz_v, Bx_v, By_v, Bz_v = _lunar_wake_point_state(
                    x, y, z; R_moon = R_moon, u_sw = u_sw, n_sw = n_sw, B_imf = B_imf, xmax = xmax
                )
            else
                r_3d = sqrt(x^2 + y^2 + z^2)
                if r_3d <= R_moon
                    n_v, ux_v, uy_v, uz_v = 0.0, 0.0, 0.0, 0.0
                else
                    n_v, ux_v, uy_v, uz_v = n_sw, u_sw, 0.0, 0.0
                end
                Bx_v, By_v, Bz_v = B_imf
            end

            fields.n[ax, ay, az, ix, iy, iz] = FTF(n_v)
            fields.ux[ax, ay, az, ix, iy, iz] = FTF(ux_v)
            fields.uy[ax, ay, az, ix, iy, iz] = FTF(uy_v)
            fields.uz[ax, ay, az, ix, iy, iz] = FTF(uz_v)
            fields.Bx[ax, ay, az, ix, iy, iz] = FTF(Bx_v)
            fields.By[ax, ay, az, ix, iy, iz] = FTF(By_v)
            fields.Bz[ax, ay, az, ix, iy, iz] = FTF(Bz_v)
            fields.Ex[ax, ay, az, ix, iy, iz] = FTF(-(uy_v * Bz_v - uz_v * By_v))
            fields.Ey[ax, ay, az, ix, iy, iz] = FTF(-(uz_v * Bx_v - ux_v * Bz_v))
            fields.Ez[ax, ay, az, ix, iy, iz] = FTF(-(ux_v * By_v - uy_v * Bx_v))
            fields.psi[ax, ay, az, ix, iy, iz] = zero(FTF)
        end
    end

    # 2. Seed velocity blocks if sparse and uninitialized (centered on v = 0 so [-dv, +dv]^3 is covered)
    if sparse && mgr.n_active == 0
        seed_maxwellian_blocks_3d!(
            pool, mgr, basis, grid, Nx, Ny, Nz, Nv;
            n0 = n_sw, u0 = (0.0, 0.0, 0.0), vth = max(sqrt(T_sw), 0.5),
            f_thresh = f_thresh, include_halo = false,
            periodic_x = false, periodic_y = false, periodic_z = false
        )
    end

    # 3. Group active velocity blocks per spatial cell (ix, iy, iz)
    n_act = mgr.n_active
    coords_h = Array(@view pool.block_coords[:, 1:n_act])
    cell_blocks = [Int[] for _ in 1:Nx, _ in 1:Ny, _ in 1:Nz]
    for b in 1:n_act
        push!(cell_blocks[coords_h[1, b], coords_h[2, b], coords_h[3, b]], b)
    end

    # Precompute physical velocities (vx, vy, vz) and quadrature weights per velocity block
    nvx, nvy, nvz = Nv
    vx_nodes = Array{FT}(undef, Pv, nvx)
    vy_nodes = Array{FT}(undef, Pv, nvy)
    vz_nodes = Array{FT}(undef, Pv, nvz)
    for ivx in 1:nvx, β in 1:Pv
        vx_nodes[β, ivx] = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + FT(0.5) * (ξv[β] + one(FT)))
    end
    for ivy in 1:nvy, γ in 1:Pv
        vy_nodes[γ, ivy] = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + FT(0.5) * (ξv[γ] + one(FT)))
    end
    for ivz in 1:nvz, δ in 1:Pv
        vz_nodes[δ, ivz] = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + FT(0.5) * (ξv[δ] + one(FT)))
    end

    Jv = (grid.dv[1] * FT(0.5)) * (grid.dv[2] * FT(0.5)) * (grid.dv[3] * FT(0.5))
    inv_2vth2 = FT(1.0 / (2.0 * max(T_sw, 0.35 * Float64(grid.dv[1])^2)))
    analytic_norm = FT(1.0 / ((2.0 * π * T_sw)^1.5))

    gx = zeros(FT, Pv, nvx)
    gy = zeros(FT, Pv, nvy)
    gz = zeros(FT, Pv, nvz)

    @inline function _fill_1d_factor!(g::Matrix{FT}, v_nodes::Matrix{FT}, dv_d::FT, u_d::FT, T_d::FT)
        fill!(g, zero(FT))
        if Pv == 2 && size(g, 2) >= 3 && abs(v_nodes[2, 2]) < FT(1.0e-5) && abs(v_nodes[1, 3]) < FT(1.0e-5)
            # Exact 3-point continuous positive GLL quadrature matching (1, u_d, u_d^2 + T_eff) on [-dv, 0] ∪ [0, +dv]
            uc = clamp(u_d, -FT(0.92) * dv_d, FT(0.92) * dv_d)
            m2 = clamp(uc * uc + T_d, abs(uc) * dv_d + FT(0.08) * dv_d * dv_d, FT(0.92) * dv_d * dv_d)
            inv_2dv2 = one(FT) / (FT(2) * dv_d * dv_d)
            p_minus = (m2 - dv_d * uc) * inv_2dv2
            p_plus = (m2 + dv_d * uc) * inv_2dv2
            p_zero = one(FT) - m2 / (dv_d * dv_d)
            inv_half_dv = FT(2) / dv_d
            inv_dv = one(FT) / dv_d
            g[1, 2] = p_minus * inv_half_dv
            g[2, 2] = p_zero * inv_dv
            g[1, 3] = p_zero * inv_dv
            g[2, 3] = p_plus * inv_half_dv
        else
            for iv in 1:size(g, 2), β in 1:Pv
                dv = v_nodes[β, iv] - u_d
                g[β, iv] = exp(-(dv * dv) * inv_2vth2)
            end
        end
        return nothing
    end

    f_h = zeros(FT, Pv, Pv, Pv, P, P, P, mgr.max_blocks)
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        blks = cell_blocks[ix, iy, iz]
        isempty(blks) && continue
        for az in 1:P, ay in 1:P, ax in 1:P
            n_loc = FT(fields.n[ax, ay, az, ix, iy, iz])
            if n_loc <= FT(1.0e-6)
                continue
            end
            ux_loc = FT(fields.ux[ax, ay, az, ix, iy, iz])
            uy_loc = FT(fields.uy[ax, ay, az, ix, iy, iz])
            uz_loc = FT(fields.uz[ax, ay, az, ix, iy, iz])

            _fill_1d_factor!(gx, vx_nodes, grid.dv[1], ux_loc, FT(T_sw))
            _fill_1d_factor!(gy, vy_nodes, grid.dv[2], uy_loc, FT(T_sw))
            _fill_1d_factor!(gz, vz_nodes, grid.dv[3], uz_loc, FT(T_sw))

            # Discrete GLL quadrature normalization over active velocity blocks
            n_disc = zero(FT)
            for b in blks
                ivx = coords_h[4, b]
                ivy = coords_h[5, b]
                ivz = coords_h[6, b]
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    val = gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz]
                    f_h[β, γ, δ, ax, ay, az, b] = val
                    n_disc += val * (wv[β] * wv[γ] * wv[δ]) * Jv
                end
            end

            scale = n_disc > FT(1.0e-12) ? (n_loc / n_disc) : (n_loc * analytic_norm)
            for b in blks
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    f_h[β, γ, δ, ax, ay, az, b] *= scale
                end
            end
        end
    end

    copyto!(pool.f, f_h)
    copyto!(pool.f0, f_h)
    return nothing
end

"""
    setup_lunar_wake_3d(; backend=CPU(), Nx=12, Ny=8, Nz=8, Nv=(4,4,4),
                        x_bounds=(-4.0, 8.0), y_bounds=(-4.0, 4.0), z_bounds=(-4.0, 4.0),
                        vmax=4.0, R_moon=1.0,
                        n_sw=1.0, u_sw=1.2, T_sw=0.25, B_imf=(0.0, 0.5, 0.0),
                        sparse=true, max_blocks=nothing,
                        FT=Float32, FTF=Float64, P=4, Pv=2,
                        stepper=:lowstorage_rk2, cfl=0.1,
                        warm_start=true, f_thresh=5.0e-4)

Configure a 3D3V simulation of solar wind plasma flowing past an unmagnetized, absorbing
spherical Moon-like obstacle using the memory-reduced 3D3V configuration (`FT = Float32`,
`FTF = Float64`, `P = 4`, `Pv = 2`, `:lowstorage_rk2`, and dynamic 3D3V block sparsity).

Returns `(sim, moon, bcs)`.
"""
function setup_lunar_wake_3d(;
        backend = CPU(),
        Nx::Int = 12,
        Ny::Int = 8,
        Nz::Int = 8,
        Nv::NTuple{3, Int} = (4, 4, 4),
        x_bounds::Tuple{Real, Real} = (-4.0, 8.0),
        y_bounds::Tuple{Real, Real} = (-4.0, 4.0),
        z_bounds::Tuple{Real, Real} = (-4.0, 4.0),
        vmax::Real = 4.0,
        R_moon::Real = 1.0,
        n_sw::Real = 1.0,
        u_sw::Real = 1.2,
        T_sw::Real = 0.25,
        B_imf::Tuple{Real, Real, Real} = (0.0, 0.5, 0.0),
        sparse::Bool = true,
        max_blocks::Union{Nothing, Int} = nothing,
        FT::Type = Float32,
        FTF::Type = Float64,
        P::Int = 4,
        Pv::Int = 2,
        stepper::Symbol = :lowstorage_rk2,
        cfl::Real = 0.1,
        warm_start::Bool = true,
        f_thresh::Real = 5.0e-4
    )
    v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax))
    total_dense = Nx * Ny * Nz * prod(Nv)
    actual_max_blocks = if max_blocks !== nothing
        Int(max_blocks)
    elseif sparse && prod(Nv) >= 64
        min(total_dense, max(256, ceil(Int, 0.16 * total_dense)))
    else
        total_dense
    end

    # 1. Initialize 3D3V Simulation Container
    sim = Simulation(
        backend;
        dim = 3,
        Nx = Nx,
        Ny = Ny,
        Nz = Nz,
        Nv = Nv,
        x_bounds = x_bounds,
        y_bounds = y_bounds,
        z_bounds = z_bounds,
        v_bounds = v_bounds,
        sparse = sparse,
        max_blocks = actual_max_blocks,
        FT = FT,
        FTF = FTF,
        P = P,
        Pv = Pv,
        stepper = stepper,
        cfl = cfl,
        periodic_x = false,
        periodic_y = false,
        periodic_z = false
    )

    (; grid, basis, pool, mgr, fields) = sim

    # 2. Setup Immersed Moon Obstacle
    moon = SphericalObstacle(
        center = (0.0, 0.0, 0.0),
        radius = R_moon,
        particle_bc = :absorbing,
        field_bc = :dielectric
    )

    # 3. Setup Directional Boundaries
    inflow = InflowBoundary(
        n0 = n_sw,
        u0 = (u_sw, 0.0, 0.0),
        T0 = T_sw,
        B1_ext = B_imf
    )
    outflow = OutflowBoundary()
    bcs = DomainBoundaries3D(
        x_min = inflow,
        x_max = outflow,
        y_min = outflow,
        y_max = outflow,
        z_min = outflow,
        z_max = outflow
    )

    # 4. Populate 3D fields and 3D3V velocity distribution via function barrier
    _populate_lunar_wake_3d!(
        pool, mgr, fields, basis, grid, Nx, Ny, Nz, Nv;
        R_moon = Float64(R_moon),
        u_sw = Float64(u_sw),
        n_sw = Float64(n_sw),
        T_sw = Float64(T_sw),
        B_imf = (Float64(B_imf[1]), Float64(B_imf[2]), Float64(B_imf[3])),
        xmax = Float64(x_bounds[2]),
        sparse = sparse,
        warm_start = warm_start,
        f_thresh = Float64(f_thresh)
    )

    # 5. Apply initial obstacle absorption and field constraints
    apply_obstacle_particles_3d!(pool, moon, grid, basis, mgr.n_active)
    apply_obstacle_fields_3d!(fields, moon, grid, basis)

    return (sim = sim, moon = moon, bcs = bcs)
end

"""
    generate_relaxed_lunar_wake_3d(; backend=CPU(), Nx=16, Ny=12, Nz=12,
                                   x_bounds=(-4.0, 8.0), y_bounds=(-4.0, 4.0), z_bounds=(-4.0, 4.0),
                                   R_moon=1.0, u_sw=1.2, n_sw=1.0, B_imf=0.5, FT=Float64)

Generate a lightweight 3D lunar wake field state on a `Nv = (1, 1, 1)` container without
allocating a multi-block velocity space. Retained for fast unit-test and reference comparisons;
for full 3D3V kinetic-hybrid evolution, use `run_lunar_wake_3d()`.
"""
function generate_relaxed_lunar_wake_3d(;
        backend = CPU(),
        Nx::Int = 16,
        Ny::Int = 12,
        Nz::Int = 12,
        x_bounds::Tuple{Real, Real} = (-4.0, 8.0),
        y_bounds::Tuple{Real, Real} = (-4.0, 4.0),
        z_bounds::Tuple{Real, Real} = (-4.0, 4.0),
        R_moon::Real = 1.0,
        u_sw::Real = 1.2,
        n_sw::Real = 1.0,
        B_imf::Real = 0.5,
        FT::Type = Float64
    )
    sim = Simulation(
        backend;
        dim = 3,
        Nx = Nx,
        Ny = Ny,
        Nz = Nz,
        Nv = (1, 1, 1),
        x_bounds = x_bounds,
        y_bounds = y_bounds,
        z_bounds = z_bounds,
        FT = FT,
        periodic_x = false,
        periodic_y = false,
        periodic_z = false
    )

    (; grid, basis, fields) = sim
    (; ξ) = basis
    (; dx, dy, dz) = grid
    xmax = Float64(x_bounds[2])
    B_vec = (0.0, Float64(B_imf), 0.0)

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:4, ay in 1:4, ax in 1:4
            x = Float64(grid.xmin + dx * ((ix - 1) + 0.5 * (ξ[ax] + 1.0)))
            y = Float64(grid.ymin + dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0)))
            z = Float64(grid.zmin + dz * ((iz - 1) + 0.5 * (ξ[az] + 1.0)))

            n_v, ux_v, uy_v, uz_v, Bx_v, By_v, Bz_v = _lunar_wake_point_state(
                x, y, z; R_moon = Float64(R_moon), u_sw = Float64(u_sw),
                n_sw = Float64(n_sw), B_imf = B_vec, xmax = xmax
            )
            fields.n[ax, ay, az, ix, iy, iz] = n_v
            fields.ux[ax, ay, az, ix, iy, iz] = ux_v
            fields.uy[ax, ay, az, ix, iy, iz] = uy_v
            fields.uz[ax, ay, az, ix, iy, iz] = uz_v
            fields.Bx[ax, ay, az, ix, iy, iz] = Bx_v
            fields.By[ax, ay, az, ix, iy, iz] = By_v
            fields.Bz[ax, ay, az, ix, iy, iz] = Bz_v
        end
    end

    moon = SphericalObstacle(center = (0.0, 0.0, 0.0), radius = R_moon, particle_bc = :absorbing, field_bc = :dielectric)
    return (sim = sim, moon = moon)
end

"""
    run_lunar_wake_3d(; n_steps=10, dt=0.005, vtk_interval=10, output_dir="output_lunar_wake_3d",
                      relaxed=false, verbose=true, kwargs...)

Execute the 3D3V lunar wake benchmark using the memory-reduced hybrid solver
(`FT = Float32`, `FTF = Float64`, `P = 4`, `Pv = 2`, `:lowstorage_rk2`, `sparse = true`)
and export VTK field snapshots.
"""
function run_lunar_wake_3d(;
        n_steps::Int = 10,
        dt::Real = 0.005,
        eta::Real = 0.01,
        n_floor::Real = 0.08,
        n_sub::Int = 5,
        vtk_interval::Int = 10,
        vtk_output::Union{Nothing, Bool} = nothing,
        output_dir::String = "output_lunar_wake_3d",
        outdir::Union{Nothing, String} = nothing,
        relaxed::Bool = false,
        verbose::Bool = true,
        kwargs...
    )
    if outdir !== nothing
        output_dir = outdir
    end
    if vtk_output !== nothing
        vtk_interval = vtk_output ? max(1, vtk_interval) : 0
    end
    if relaxed
        setup = generate_relaxed_lunar_wake_3d(; kwargs...)
        sim = setup.sim
        vtk_files = String[]
        if vtk_interval > 0
            mkpath(output_dir)
            prefix = joinpath(output_dir, "lunar_wake_3d")
            append!(vtk_files, write_vtk_fields(prefix, sim))
        end
        return (sim = sim, moon = setup.moon, vtk_files = vtk_files)
    end

    t_setup0 = time()
    setup = setup_lunar_wake_3d(; kwargs...)
    (; sim, moon, bcs) = setup
    t_setup = time() - t_setup0

    vtk_files = String[]
    if vtk_interval > 0
        mkpath(output_dir)
        prefix = joinpath(output_dir, "lunar_wake_3d_step_0000")
        append!(vtk_files, write_vtk_fields(prefix, sim))
    end

    t_step0 = time()
    for step_idx in 1:n_steps
        step!(
            sim;
            dt = dt,
            n_sub = n_sub,
            eta = eta,
            n_floor = n_floor,
            obstacle = moon,
            boundary_cond = bcs,
            periodic = false
        )

        if vtk_interval > 0 && (step_idx % vtk_interval == 0 || step_idx == n_steps)
            prefix = joinpath(output_dir, @sprintf("lunar_wake_3d_step_%04d", step_idx))
            append!(vtk_files, write_vtk_fields(prefix, sim))
        end
    end
    t_step = time() - t_step0
    compute_moments_3d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active; n_floor = n_floor)

    Nx, Ny, Nz = size(sim.fields.n, 4), size(sim.fields.n, 5), size(sim.fields.n, 6)
    Nv = haskey(kwargs, :Nv) ? kwargs[:Nv] : (4, 4, 4)
    mem_mib = (Base.summarysize(sim.pool) + Base.summarysize(sim.fields) + Base.summarysize(sim.work)) / (1024.0^2)
    act_ratio = 100.0 * get_active_block_ratio(sim.mgr, Nx, Ny, Nz, Nv)

    B_mag = sqrt.(Array(sim.fields.Bx) .^ 2 .+ Array(sim.fields.By) .^ 2 .+ Array(sim.fields.Bz) .^ 2)
    B_max = maximum(B_mag)

    if verbose
        @printf("3D3V Lunar Wake completed (%d steps):\n", n_steps)
        @printf(
            "  Grid: %dx%dx%d spatial, Nv=%s, P=(%d,%d), active blocks: %d (%.1f%%)\n",
            Nx, Ny, Nz, string(Nv), size(sim.pool.f, 4), size(sim.pool.f, 1), sim.mgr.n_active, act_ratio
        )
        @printf(
            "  Memory footprint: %.2f MiB | Setup: %.2fs | Stepping: %.2fs (%.1f ms/step)\n",
            mem_mib, t_setup, t_step, 1000.0 * t_step / max(1, n_steps)
        )
        @printf(
            "  Peak wake magnetic field |B|_max: %.3f (compression ratio |B|_max/B_0 = %.2f)\n",
            B_max, B_max / 0.5
        )
    end

    return (
        sim = sim,
        moon = moon,
        bcs = bcs,
        vtk_files = vtk_files,
        mem_mib = mem_mib,
        active_ratio = act_ratio,
        ms_per_step = 1000.0 * t_step / max(1, n_steps),
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Running 3D3V Lunar Wake Benchmark (memory-reduced configuration)...")
    res = run_lunar_wake_3d(n_steps = example_steps(10), vtk_interval = 10)
    println("Completed! Generated $(length(res.vtk_files)) VTK snapshot(s).")
end
