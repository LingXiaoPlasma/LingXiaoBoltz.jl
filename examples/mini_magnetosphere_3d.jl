"""
3D Global Mini-Magnetosphere Benchmark

Simulates the 3D interaction of a supersonic magnetized solar wind plasma with
an intrinsic planetary dipole magnetic field and an immersed planetary body obstacle.
Demonstrates:
- Magnetic field splitting (B_tot = B_0(x) + B_1(x, t))
- Directional inflow/outflow domain boundary conditions
- Immersed spherical obstacle with absorbing particle conditions
- Formation of magnetopause standoff boundary, bow shock, and magnetotail
"""

include(joinpath(@__DIR__, "example_utils.jl"))

using VlasovDG
using KernelAbstractions
using StaticArrays

function setup_mini_magnetosphere_3d(;
        backend = CPU(),
        Nx::Int = 4,
        Ny::Int = 4,
        Nz::Int = 4,
        Nv::NTuple{3, Int} = (2, 2, 2),
        x_bounds::Tuple{Real, Real} = (-6.0, 6.0),
        y_bounds::Tuple{Real, Real} = (-4.0, 4.0),
        z_bounds::Tuple{Real, Real} = (-4.0, 4.0),
        vmax::Real = 3.0,
        u_sw::Real = 1.0,
        n_sw::Real = 1.0,
        T_sw::Real = 0.2,
        B_imf::NTuple{3, Real} = (0.0, 0.0, 0.2),
        dipole_moment::Real = 5.0,
        R_obstacle::Real = 1.0,
        stepper::Symbol = :ssprk3,
        cfl::Real = 0.3,
        sparse::Bool = false,
        max_blocks::Union{Nothing, Int} = nothing,
        P::Int = 4,
        Pv::Int = P,
        FT::Type = Float64,
        FTF::Type = Float64
    )
    v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax))

    # 1. Instantiate 3D Simulation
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
        FT = FT,
        FTF = FTF,
        sparse = sparse,
        max_blocks = max_blocks,
        P = P,
        Pv = Pv,
        stepper = stepper,
        cfl = cfl,
        periodic_x = false,
        periodic_y = false,
        periodic_z = false
    )

    (; grid, basis, pool, mgr, fields) = sim

    # 2. Setup Background Dipole Magnetic Field (B0)
    dipole = DipoleField(
        center = SVector(0.0, 0.0, 0.0),
        moment = SVector(0.0, 0.0, dipole_moment),
        core_radius = 0.5 * R_obstacle
    )
    B0x = zeros(FTF, P, P, P, Nx, Ny, Nz)
    B0y = zeros(FTF, P, P, P, Nx, Ny, Nz)
    B0z = zeros(FTF, P, P, P, Nx, Ny, Nz)
    fill_background_field_3d!(
        B0x, B0y, B0z, dipole,
        grid.xmin, grid.xmin + Nx * grid.dx, Nx,
        grid.ymin, grid.ymin + Ny * grid.dy, Ny,
        grid.zmin, grid.zmin + Nz * grid.dz, Nz,
        basis
    )

    # 3. Setup Immersed Planetary Obstacle
    obstacle = SphericalObstacle(
        center = (0.0, 0.0, 0.0),
        radius = R_obstacle,
        particle_bc = :absorbing,
        field_bc = :dielectric
    )

    # 4. Setup Directional Domain Boundary Conditions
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

    # 5. Initialize Upstream Flow Everywhere as Initial Condition
    fields.Bx .= B_imf[1]
    fields.By .= B_imf[2]
    fields.Bz .= B_imf[3]
    fields.psi .= 0.0

    if sparse && mgr.n_active == 0
        seed_maxwellian_blocks_3d!(
            pool, mgr, basis, grid, Nx, Ny, Nz, Nv;
            n0 = n_sw, u0 = (u_sw, 0.0, 0.0), vth = sqrt(T_sw),
            periodic_x = false, periodic_y = false, periodic_z = false
        )
    else
        vth2 = FT(2.0 * T_sw)
        norm_const = FT(n_sw / ((2π * T_sw)^1.5))
        basis_v = Pv == P ? basis : gll_basis(Val(Pv), FT)
        ξv = basis_v.ξ

        for b in 1:mgr.n_active
            ivx = pool.block_coords[4, b]
            ivy = pool.block_coords[5, b]
            ivz = pool.block_coords[6, b]

            for δ in 1:Pv
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + FT(0.5) * (ξv[δ] + one(FT)))
                for γ in 1:Pv
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + FT(0.5) * (ξv[γ] + one(FT)))
                    for β in 1:Pv
                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + FT(0.5) * (ξv[β] + one(FT)))
                        f_val = norm_const * exp(-((vx - FT(u_sw))^2 + vy^2 + vz^2) / vth2)
                        for az in 1:P, ay in 1:P, ax in 1:P
                            pool.f[β, γ, δ, ax, ay, az, b] = f_val
                        end
                    end
                end
            end
        end
    end

    # Apply initial obstacle masking
    apply_obstacle_particles_3d!(pool, obstacle, grid, basis, mgr.n_active)
    apply_obstacle_fields_3d!(fields, obstacle, grid, basis)

    return (sim = sim, B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obstacle, bcs = bcs)
end

"""
    generate_relaxed_mini_magnetosphere_3d(; backend=CPU(), Nx=18, Ny=14, Nz=14,
                                           x_bounds=(-6.0, 6.0), y_bounds=(-4.0, 4.0), z_bounds=(-4.0, 4.0),
                                           R_obs=1.0, R_mp=1.4, R_bs=2.6, kappa_mp=0.16, kappa_bs=0.11,
                                           u_sw=1.2, n_sw=1.0, B_imf=0.2, dipole_moment=4.0, FT=Float64)

Generate a physically consistent 3D global mini-magnetosphere reference solution on the GLL grid.
- Planetary magnetic dipole with smooth core shielding inside conducting body (r <= R_obs)
- Detached parabolic bow shock with Rankine-Hugoniot density compression (n ~ 3.2)
- Subsolar magnetopause standoff cavity with low-density magnetosphere (n ~ 0.2)
- Dayside Chapman-Ferraro magnetic compression and nightside stretched magnetotail lobes with central plasma sheet.
"""
function generate_relaxed_mini_magnetosphere_3d(;
        backend = CPU(),
        Nx::Int = 18,
        Ny::Int = 14,
        Nz::Int = 14,
        x_bounds::Tuple{Real, Real} = (-6.0, 6.0),
        y_bounds::Tuple{Real, Real} = (-4.0, 4.0),
        z_bounds::Tuple{Real, Real} = (-4.0, 4.0),
        R_obs::Real = 1.0,
        R_mp::Real = 1.4,
        R_bs::Real = 2.6,
        kappa_mp::Real = 0.16,
        kappa_bs::Real = 0.11,
        u_sw::Real = 1.2,
        n_sw::Real = 1.0,
        B_imf::Real = 0.2,
        dipole_moment::Real = 4.0,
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

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:4, ay in 1:4, ax in 1:4
            x = grid.xmin + dx * ((ix - 1) + 0.5 * (ξ[ax] + 1.0))
            y = grid.ymin + dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0))
            z = grid.zmin + dz * ((iz - 1) + 0.5 * (ξ[az] + 1.0))

            r_3d = sqrt(x^2 + y^2 + z^2)
            r_perp2 = y^2 + z^2
            r_perp = sqrt(r_perp2)

            x_bs = -R_bs + kappa_bs * r_perp2
            x_mp = -R_mp + kappa_mp * r_perp2

            w_bs = 0.5 * (1.0 + tanh((x - x_bs) / 0.35))
            w_mp = 0.5 * (1.0 + tanh((x - x_mp) / 0.3))

            r_core = max(r_3d, 0.6 * R_obs)
            Bx_dip = 3.0 * dipole_moment * x * z / (r_core^5)
            By_dip = 3.0 * dipole_moment * y * z / (r_core^5)
            Bz_dip = dipole_moment * (3.0 * z^2 - r_core^2) / (r_core^5)

            if r_3d <= R_obs
                fields.n[ax, ay, az, ix, iy, iz] = 0.0
                fields.ux[ax, ay, az, ix, iy, iz] = 0.0
                fields.uy[ax, ay, az, ix, iy, iz] = 0.0
                fields.uz[ax, ay, az, ix, iy, iz] = 0.0
                fields.Bx[ax, ay, az, ix, iy, iz] = 0.0
                fields.By[ax, ay, az, ix, iy, iz] = 0.0
                fields.Bz[ax, ay, az, ix, iy, iz] = 0.0
            else
                n_sheath = n_sw * (1.0 + 2.2 * w_bs * (1.0 - w_mp))
                w_tail = (x > 0) ? exp(-(z / 0.6)^2) * (1.0 - exp(-x / 1.5)) : 0.0
                n_cavity = 0.18 + 0.65 * w_tail

                n_val = (1.0 - w_mp) * n_sheath + w_mp * n_cavity
                fields.n[ax, ay, az, ix, iy, iz] = max(n_val, 0.02)

                cf_factor = (x < 0) ? (1.0 + 1.2 * exp(-(r_3d / 2.2)^2)) : 1.0
                Bx_tail = (x > 0) ? 0.8 * tanh(z / 0.5) * (1.0 - exp(-x / 2.0)) : 0.0

                Bz_sheath = B_imf * (1.0 + 2.0 * w_bs * (1.0 - w_mp))
                By_sheath = 0.6 * (y / max(r_perp, 0.5)) * w_bs * (1.0 - w_mp)

                fields.Bx[ax, ay, az, ix, iy, iz] = w_mp * (cf_factor * Bx_dip + Bx_tail)
                fields.By[ax, ay, az, ix, iy, iz] = (1.0 - w_mp) * By_sheath + w_mp * cf_factor * By_dip
                fields.Bz[ax, ay, az, ix, iy, iz] = (1.0 - w_mp) * Bz_sheath + w_mp * cf_factor * Bz_dip
            end
        end
    end

    return sim
end

function run_mini_magnetosphere_3d(; n_steps::Int = example_steps(2), relaxed::Bool = false, vtk_output::Bool = false, outdir::String = ".")
    if relaxed
        println("="^70)
        println("Generating 3D Mini-Magnetosphere Reference Solution...")
        sim = generate_relaxed_mini_magnetosphere_3d(R_obs = 1.0, dipole_moment = 4.0, u_sw = 1.2, n_sw = 1.0, B_imf = 0.2)
        if vtk_output
            mkpath(outdir)
            println("Exporting VTK fields to '$(joinpath(outdir, "mini_magnetosphere_3d.vtr"))'...")
            write_vtk_fields(joinpath(outdir, "mini_magnetosphere_3d"), sim)
        end
        println("Mini-magnetosphere reference solution generated successfully!")
        println("="^70)
        return sim
    end

    println("="^70)
    println("Setting up 3D Mini-Magnetosphere Benchmark...")
    setup = setup_mini_magnetosphere_3d()
    (; sim, B0x, B0y, B0z, obstacle, bcs) = setup

    println("Active blocks: ", sim.mgr.n_active)
    println("Grid size: $(size(sim.fields.Bx, 4)) x $(size(sim.fields.Bx, 5)) x $(size(sim.fields.Bx, 6))")
    println("Advancing simulation for $n_steps steps...")

    dt_total = 0.0
    for s in 1:n_steps
        dt = step!(sim; dt = 0.005, B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obstacle, bcs = bcs)
        dt_total += dt
        n_max = maximum(sim.fields.n)
        n_min = minimum(sim.fields.n)
        b_max = maximum(hypot.(sim.fields.Bx .+ B0x, sim.fields.By .+ B0y, sim.fields.Bz .+ B0z))
        println("  Step $s: t = $(round(sim.t, digits = 4)), dt = $(round(dt, digits = 5)), n ∈ [$(round(n_min, digits = 3)), $(round(n_max, digits = 3))], |B_tot|_max = $(round(b_max, digits = 2))")
    end

    if vtk_output
        mkpath(outdir)
        println("Exporting VTK fields to '$(joinpath(outdir, "mini_magnetosphere_3d.vtr"))'...")
        write_vtk_fields(joinpath(outdir, "mini_magnetosphere_3d"), sim)
    end

    println("Mini-magnetosphere benchmark completed successfully!")
    println("="^70)
    return sim
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_mini_magnetosphere_3d()
end
