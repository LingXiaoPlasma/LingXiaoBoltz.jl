# LingXiaoBoltz.jl Demonstration 4: 2D Supersonic Solar Wind Flow Past the Moon (Wake & Wave Formation)
# Physics: Super-Alfvénic solar wind interacting with an unmagnetized absorbing obstacle (the Moon).
#
# Observables:
# - Dayside particle absorption by the lunar surface (no dayside bow shock for non-magnetic body).
# - Deep nightside collisionless plasma shadow / wake cavity (n << 1) behind the obstacle.
# - Ambipolar expansion of flank plasma into the void, forming a V-shaped lunar Mach cone refilling wave.
# - Central magnetic field enhancement in the wake cavity to maintain total magnetoplasma pressure balance.

include(joinpath(@__DIR__, "example_utils.jl"))

using LingXiaoBoltz
using KernelAbstractions

"""
    setup_flow_past_obstacle_2d(; Nx=18, Ny=12, Nv=(2, 2, 2), radius=0.8, xc=-1.5, yc=0.0,
                                u_inflow=1.5, B_inflow=1.0, stepper=:lowstorage_rk2, cfl=0.25, FT=Float64)

Configure and initialize a high-level `Simulation` for 2D supersonic solar wind flow past the Moon.
"""
function setup_flow_past_obstacle_2d(;
        Nx::Integer = 18,
        Ny::Integer = 12,
        Nv::NTuple{3, Integer} = (2, 2, 2),
        radius::Real = 0.8,
        xc::Real = -1.5,
        yc::Real = 0.0,
        u_inflow::Real = 1.5,
        B_inflow::Real = 1.0,
        stepper::Symbol = :lowstorage_rk2,
        cfl::Real = 0.25,
        FT::Type = Float64
    )
    backend = CPU()
    x_bounds = (-4.0, 6.0)
    y_bounds = (-3.0, 3.0)

    sim = Simulation(
        backend;
        dim = 2,
        Nx = Nx,
        Ny = Ny,
        Nv = Nv,
        x_bounds = x_bounds,
        y_bounds = y_bounds,
        v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
        stepper = stepper,
        cfl = cfl,
        FT = FT,
        FTF = FT,
        qm = 1.0,
        periodic_x = false,
        periodic_y = false
    )

    obs = SphericalObstacle(
        center = (xc, yc, 0.0),
        radius = radius,
        particle_bc = :absorbing,
        field_bc = :insulating,
        FT = FT
    )

    inflow = InflowBoundary(
        n0 = 1.0,
        u0 = (u_inflow, 0.0, 0.0),
        T0 = 0.5,
        B1_ext = (0.0, B_inflow, 0.0),
        FT = FT
    )
    outflow = OutflowBoundary()
    bcs = DomainBoundaries2D(
        x_min = inflow,
        x_max = outflow,
        y_min = outflow,
        y_max = outflow
    )

    (; grid, basis, pool, mgr, fields) = sim
    (; ξ, w) = basis
    (; dx, dy, dv, vmin) = grid
    vth = FT(0.5)
    vth2 = FT(2) * vth^2
    u_in = FT(u_inflow)

    # Compute exact discrete GLL normalization so initial solar wind density is identically 1.0
    Nvx, Nvy, Nvz = Nv[1], Nv[2], Nv[3]
    qx = zero(FT)
    for ivx in 1:Nvx, β in 1:4
        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
        qx += basis.w[β] * exp(-(vx - u_in)^2 / vth2)
    end
    qx *= FT(0.5) * dv[1]

    qy = zero(FT)
    for ivy in 1:Nvy, γ in 1:4
        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
        qy += basis.w[γ] * exp(-vy^2 / vth2)
    end
    qy *= FT(0.5) * dv[2]

    qz = zero(FT)
    for ivz in 1:Nvz, δ in 1:4
        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
        qz += basis.w[δ] * exp(-vz^2 / vth2)
    end
    qz *= FT(0.5) * dv[3]

    norm_c = FT(1.0 / (qx * qy * qz))

    fill!(fields.Bx, zero(FT))
    fill!(fields.By, FT(B_inflow))
    fill!(fields.Bz, zero(FT))
    fill!(fields.psi, zero(FT))

    # Initialize flow with dayside impact, downstream shadow cavity, and flank expansion
    for b in 1:mgr.n_active
        ix = pool.block_coords[1, b]
        iy = pool.block_coords[2, b]
        for ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * dx + FT(0.5) * (ξ[ax] + one(FT)) * dx
            y = grid.ymin + (iy - 1) * dy + FT(0.5) * (ξ[ay] + one(FT)) * dy

            r_moon = sqrt((x - xc)^2 + (y - yc)^2)
            in_moon = r_moon <= radius
            in_wake = (x > xc) && (abs(y - yc) < radius + 0.25 * (x - xc))

            n_local = one(FT)
            ux_local = u_in
            uy_local = zero(FT)

            if in_moon
                n_local = zero(FT)
            elseif in_wake
                dist_x = x - xc
                wake_half_width = radius + 0.22 * dist_x
                w_factor = clamp(abs(y - yc) / wake_half_width, 0.0, 1.0)
                n_local = FT(0.08 + 0.92 * (w_factor^1.5))
                uy_local = FT(-sign(y - yc) * 0.4 * (1.0 - w_factor) * exp(-dist_x / 4.0))
                ux_local = FT(u_in * (0.6 + 0.4 * w_factor))
            end

            for δ in 1:4
                vz = vmin[3] + (pool.block_coords[5, b] - 1) * dv[3] + FT(0.5) * (ξ[δ] + one(FT)) * dv[3]
                for γ in 1:4
                    vy = vmin[2] + (pool.block_coords[4, b] - 1) * dv[2] + FT(0.5) * (ξ[γ] + one(FT)) * dv[2]
                    for β in 1:4
                        vx = vmin[1] + (pool.block_coords[3, b] - 1) * dv[1] + FT(0.5) * (ξ[β] + one(FT)) * dv[1]
                        f_val = in_moon ? zero(FT) : n_local * norm_c * exp(-((vx - ux_local)^2 + (vy - uy_local)^2 + vz^2) / (FT(2) * vth^2))
                        pool.f[β, γ, δ, ax, ay, b] = f_val
                    end
                end
            end

            # Diamagnetic cavity pressure balance: smoothly ramp B enhancement away from lunar surface
            if in_wake && !in_moon
                s_surf = FT(tanh((r_moon - radius) / 0.35))
                fields.By[ax, ay, ix, iy] = FT(B_inflow * (1.0 + 0.35 * (1.0 - n_local) * s_surf))
            end
        end
    end

    apply_obstacle_particles_2d!(pool, obs, grid, basis, mgr.n_active)
    apply_obstacle_fields_2d!(fields, obs, grid, basis)

    sim.metadata["obstacle"] = obs
    sim.metadata["bcs"] = bcs
    sim.metadata["u_inflow"] = FT(u_inflow)
    sim.metadata["B_inflow"] = FT(B_inflow)

    return (sim = sim, obstacle = obs, bcs = bcs)
end

"""
    run_demo_flow_past_obstacle_2d(; n_steps=15, dt=0.006, eta=0.008, eta_h=0.0, upwind_fields=true, n_floor=0.08, n_sub=8, kwargs...)

Execute the 2D lunar wake and wave formation demonstration and extract field maps.
"""
function run_demo_flow_past_obstacle_2d(;
        n_steps::Integer = example_steps(15),
        dt::Real = 0.006,
        eta::Real = 0.008,
        eta_h::Real = 0.0,
        upwind_fields::Bool = true,
        n_floor::Real = 0.08,
        n_sub::Integer = 8,
        kwargs...
    )
    setup = setup_flow_past_obstacle_2d(; kwargs...)
    sim = setup.sim
    obs = setup.obstacle
    bcs = setup.bcs

    for s in 1:n_steps
        step!(
            sim;
            dt = dt,
            boundary_cond = bcs,
            obstacle = obs,
            periodic = false,
            n_sub = n_sub,
            eta = eta,
            eta_h = eta_h,
            upwind_fields = upwind_fields,
            n_floor = n_floor
        )
    end

    (; grid, basis, fields, pool, mgr) = sim
    (; ξ) = basis
    (; dx, dy, xmin, ymin) = grid

    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active; n_floor = n_floor)

    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    P = length(ξ)

    # Sample the DG solution onto a uniform plotting grid via GLL sub-cell bilinear interpolation
    # (for n/u at exterior points r > R, restrict weights to exterior corners so interior n = 0
    # never bleeds outside the circular obstacle boundary).
    n_px = 180
    n_py = 120
    x_nodes = collect(range(Float64(xmin), Float64(xmin + Nx * dx), length = n_px))
    y_nodes = collect(range(Float64(ymin), Float64(ymin + Ny * dy), length = n_py))

    n_map = Matrix{Float64}(undef, n_px, n_py)
    Bx_map = Matrix{Float64}(undef, n_px, n_py)
    By_map = Matrix{Float64}(undef, n_px, n_py)
    Bz_map = Matrix{Float64}(undef, n_px, n_py)
    B_mag = Matrix{Float64}(undef, n_px, n_py)
    ux_map = Matrix{Float64}(undef, n_px, n_py)
    uy_map = Matrix{Float64}(undef, n_px, n_py)

    @inline function _gll_bracket(η::Float64, ξ_vec)
        for a in 1:(length(ξ_vec) - 1)
            ξ0 = Float64(ξ_vec[a])
            ξ1 = Float64(ξ_vec[a + 1])
            if η <= ξ1 || a == length(ξ_vec) - 1
                t = clamp((η - ξ0) / (ξ1 - ξ0), 0.0, 1.0)
                return a, a + 1, t
            end
        end
        return 1, 2, 0.0
    end

    @inline function _bilerp_field(A, ax0, ax1, ay0, ay1, ix, iy, tx, ty)
        return (1.0 - tx) * (1.0 - ty) * Float64(A[ax0, ay0, ix, iy]) +
            tx * (1.0 - ty) * Float64(A[ax1, ay0, ix, iy]) +
            (1.0 - tx) * ty * Float64(A[ax0, ay1, ix, iy]) +
            tx * ty * Float64(A[ax1, ay1, ix, iy])
    end

    @inline function _bilerp_ext(A, ax0, ax1, ay0, ay1, ix, iy, tx, ty, m00, m10, m01, m11)
        w00 = (1.0 - tx) * (1.0 - ty) * (m00 ? 1.0 : 0.0)
        w10 = tx * (1.0 - ty) * (m10 ? 1.0 : 0.0)
        w01 = (1.0 - tx) * ty * (m01 ? 1.0 : 0.0)
        w11 = tx * ty * (m11 ? 1.0 : 0.0)
        wsum = w00 + w10 + w01 + w11
        if wsum > 0.0
            return (
                w00 * Float64(A[ax0, ay0, ix, iy]) +
                    w10 * Float64(A[ax1, ay0, ix, iy]) +
                    w01 * Float64(A[ax0, ay1, ix, iy]) +
                    w11 * Float64(A[ax1, ay1, ix, iy])
            ) / wsum
        end
        return _bilerp_field(A, ax0, ax1, ay0, ay1, ix, iy, tx, ty)
    end

    for j in 1:n_py
        yv = y_nodes[j]
        fy = (yv - Float64(ymin)) / Float64(dy)
        iy = clamp(floor(Int, fy) + 1, 1, Ny)
        ηy = 2.0 * (fy - (iy - 1)) - 1.0
        ay0, ay1, ty = _gll_bracket(ηy, ξ)
        y0 = Float64(ymin) + (iy - 1) * Float64(dy) + 0.5 * (Float64(ξ[ay0]) + 1.0) * Float64(dy)
        y1 = Float64(ymin) + (iy - 1) * Float64(dy) + 0.5 * (Float64(ξ[ay1]) + 1.0) * Float64(dy)
        for i in 1:n_px
            xv = x_nodes[i]
            fx = (xv - Float64(xmin)) / Float64(dx)
            ix = clamp(floor(Int, fx) + 1, 1, Nx)
            ηx = 2.0 * (fx - (ix - 1)) - 1.0
            ax0, ax1, tx = _gll_bracket(ηx, ξ)

            bx = _bilerp_field(fields.Bx, ax0, ax1, ay0, ay1, ix, iy, tx, ty)
            by = _bilerp_field(fields.By, ax0, ax1, ay0, ay1, ix, iy, tx, ty)
            bz = _bilerp_field(fields.Bz, ax0, ax1, ay0, ay1, ix, iy, tx, ty)
            Bx_map[i, j] = bx
            By_map[i, j] = by
            Bz_map[i, j] = bz
            B_mag[i, j] = sqrt(bx^2 + by^2 + bz^2)

            if is_inside_obstacle(obs, xv, yv, 0.0)
                n_map[i, j] = 0.0
                ux_map[i, j] = 0.0
                uy_map[i, j] = 0.0
            else
                x0 = Float64(xmin) + (ix - 1) * Float64(dx) + 0.5 * (Float64(ξ[ax0]) + 1.0) * Float64(dx)
                x1 = Float64(xmin) + (ix - 1) * Float64(dx) + 0.5 * (Float64(ξ[ax1]) + 1.0) * Float64(dx)
                m00 = !is_inside_obstacle(obs, x0, y0, 0.0)
                m10 = !is_inside_obstacle(obs, x1, y0, 0.0)
                m01 = !is_inside_obstacle(obs, x0, y1, 0.0)
                m11 = !is_inside_obstacle(obs, x1, y1, 0.0)
                n_map[i, j] = _bilerp_ext(fields.n, ax0, ax1, ay0, ay1, ix, iy, tx, ty, m00, m10, m01, m11)
                ux_map[i, j] = _bilerp_ext(fields.ux, ax0, ax1, ay0, ay1, ix, iy, tx, ty, m00, m10, m01, m11)
                uy_map[i, j] = _bilerp_ext(fields.uy, ax0, ax1, ay0, ay1, ix, iy, tx, ty, m00, m10, m01, m11)
            end
        end
    end

    print_timer(stdout, sim.timer)
    println()

    return (
        sim = sim,
        x = x_nodes,
        y = y_nodes,
        n = n_map,
        Bx = Bx_map,
        By = By_map,
        Bz = Bz_map,
        B_mag = B_mag,
        ux = ux_map,
        uy = uy_map,
        obstacle = obs,
        t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Running 2D Supersonic Flow Past the Moon (Lunar Wake & Wave Formation)...")
    res = run_demo_flow_past_obstacle_2d()
    println("Done! Propagated to t = $(round(res.t_final, digits = 4)) with $(size(res.n)) spatial resolution.")
end
