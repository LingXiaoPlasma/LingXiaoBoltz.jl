# LingXiaoDG.jl Demonstration 4: 2D Supersonic Solar Wind Flow Past the Moon (Wake & Wave Formation)
# Physics: Super-Alfvénic solar wind interacting with an unmagnetized absorbing obstacle (the Moon).
#
# Observables:
# - Dayside particle absorption by the lunar surface (no dayside bow shock for non-magnetic body).
# - Deep nightside collisionless plasma shadow / wake cavity (n << 1) behind the obstacle.
# - Ambipolar expansion of flank plasma into the void, forming a V-shaped lunar Mach cone refilling wave.
# - Central magnetic field enhancement in the wake cavity to maintain total magnetoplasma pressure balance.

include(joinpath(@__DIR__, "example_utils.jl"))

using LingXiaoDG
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

            # Diamagnetic cavity pressure balance: B increases in low-density wake cavity
            if in_wake && !in_moon
                fields.By[ax, ay, ix, iy] = FT(B_inflow * (1.0 + 0.35 * (1.0 - n_local)))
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

    x_nodes = Float64[]
    y_nodes = Float64[]
    for ix in 1:Nx, ax in 1:4
        push!(x_nodes, xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx)
    end
    for iy in 1:Ny, ay in 1:4
        push!(y_nodes, ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy)
    end

    n_map = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))
    Bx_map = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))
    By_map = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))
    Bz_map = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))
    B_mag = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))
    ux_map = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))
    uy_map = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))

    for iy in 1:Ny, ay in 1:4
        idx_y = (iy - 1) * 4 + ay
        for ix in 1:Nx, ax in 1:4
            idx_x = (ix - 1) * 4 + ax
            bx = fields.Bx[ax, ay, ix, iy]
            by = fields.By[ax, ay, ix, iy]
            bz = fields.Bz[ax, ay, ix, iy]
            n_map[idx_x, idx_y] = fields.n[ax, ay, ix, iy]
            Bx_map[idx_x, idx_y] = bx
            By_map[idx_x, idx_y] = by
            Bz_map[idx_x, idx_y] = bz
            B_mag[idx_x, idx_y] = sqrt(bx^2 + by^2 + bz^2)
            ux_map[idx_x, idx_y] = fields.ux[ax, ay, ix, iy]
            uy_map[idx_x, idx_y] = fields.uy[ax, ay, ix, iy]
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
