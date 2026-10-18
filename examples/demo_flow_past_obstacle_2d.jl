# VlasovDG.jl Demonstration 4: 2D Supersonic Plasma Flow Past an Immersed Obstacle
# Physics: Super-Alfvénic solar wind impacting an immersed absorbing cylindrical body with dielectric core.
#
# Observables:
# - Formation of a curved 2D bow shock and dayside magnetic pileup.
# - Downstream plasma wake shadow cavity behind the absorbing obstacle body.
# - Regularized Hall MHD electrodynamics without unphysical vacuum singularity.

using VlasovDG
using KernelAbstractions

"""
    setup_flow_past_obstacle_2d(; Nx=12, Ny=10, Nv=(2, 2, 2), radius=1.0, u_inflow=1.5, B_inflow=1.0, stepper=:lowstorage_rk2, cfl=0.25, FT=Float64)

Configure and initialize a high-level `Simulation` for 2D supersonic plasma flow past an immersed obstacle.
"""
function setup_flow_past_obstacle_2d(;
    Nx::Integer = 12,
    Ny::Integer = 10,
    Nv::NTuple{3, Integer} = (2, 2, 2),
    radius::Real = 1.0,
    u_inflow::Real = 1.5,
    B_inflow::Real = 1.0,
    stepper::Symbol = :lowstorage_rk2,
    cfl::Real = 0.25,
    FT::Type = Float64
)
    backend = CPU()
    x_bounds = (-4.0, 4.0)
    y_bounds = (-3.0, 3.0)

    sim = Simulation(backend;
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
        center = (0.0, 0.0, 0.0),
        radius = radius,
        particle_bc = :absorbing,
        field_bc = :dielectric,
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

    grid = sim.grid
    basis = sim.basis
    pool = sim.pool
    mgr = sim.mgr
    fields = sim.fields

    ξ = basis.ξ
    dx, dy = grid.dx, grid.dy
    dv, vmin = grid.dv, grid.vmin
    vth = FT(0.5)
    norm_c = FT(1.0 / ((2π * vth^2)^1.5))
    u_in = FT(u_inflow)

    fill!(fields.Bx, zero(FT))
    fill!(fields.By, FT(B_inflow))
    fill!(fields.Bz, zero(FT))
    fill!(fields.psi, zero(FT))

    for b in 1:mgr.n_active
        ix = pool.block_coords[1, b]
        iy = pool.block_coords[2, b]
        for ay in 1:4, ax in 1:4
            for δ in 1:4
                vz = vmin[3] + (pool.block_coords[5, b] - 1) * dv[3] + FT(0.5) * (ξ[δ] + one(FT)) * dv[3]
                for γ in 1:4
                    vy = vmin[2] + (pool.block_coords[4, b] - 1) * dv[2] + FT(0.5) * (ξ[γ] + one(FT)) * dv[2]
                    for β in 1:4
                        vx = vmin[1] + (pool.block_coords[3, b] - 1) * dv[1] + FT(0.5) * (ξ[β] + one(FT)) * dv[1]
                        pool.f[β, γ, δ, ax, ay, b] = norm_c * exp(-((vx - u_in)^2 + vy^2 + vz^2) / (FT(2) * vth^2))
                    end
                end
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
    run_demo_flow_past_obstacle_2d(; t_end=0.015, dt=nothing, kwargs...)

Execute the 2D plasma flow past obstacle demonstration and extract 2D field maps.
"""
function run_demo_flow_past_obstacle_2d(; t_end::Real = 0.015, dt = nothing, kwargs...)
    setup = setup_flow_past_obstacle_2d(; kwargs...)
    sim = setup.sim
    obs = setup.obstacle
    bcs = setup.bcs

    run_simulation!(sim;
        tspan = (0.0, t_end),
        dt = dt,
        boundary_cond = bcs,
        obstacle = obs,
        periodic = false,
        show_timer = false,
        verbose = false
    )

    compute_moments_2d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)

    Nx, Ny = size(sim.fields.Bx, 3), size(sim.fields.Bx, 4)
    ξ = sim.basis.ξ
    dx, dy = sim.grid.dx, sim.grid.dy

    x_nodes = Float64[]
    y_nodes = Float64[]
    for ix in 1:Nx, ax in 1:4
        push!(x_nodes, sim.grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx)
    end
    for iy in 1:Ny, ay in 1:4
        push!(y_nodes, sim.grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy)
    end

    n_map = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))
    Bx_map = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))
    By_map = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))
    Bz_map = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))
    B_mag  = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))
    ux_map = Matrix{Float64}(undef, length(x_nodes), length(y_nodes))

    idx_x = 0
    for ix in 1:Nx, ax in 1:4
        idx_x += 1
        idx_y = 0
        for iy in 1:Ny, ay in 1:4
            idx_y += 1
            bx = sim.fields.Bx[ax, ay, ix, iy]
            by = sim.fields.By[ax, ay, ix, iy]
            bz = sim.fields.Bz[ax, ay, ix, iy]
            n_map[idx_x, idx_y]  = sim.fields.n[ax, ay, ix, iy]
            Bx_map[idx_x, idx_y] = bx
            By_map[idx_x, idx_y] = by
            Bz_map[idx_x, idx_y] = bz
            B_mag[idx_x, idx_y]  = sqrt(bx^2 + by^2 + bz^2)
            ux_map[idx_x, idx_y] = sim.fields.ux[ax, ay, ix, iy]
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
        B_mag = B_mag,
        ux = ux_map,
        obstacle = obs,
        t_final = sim.t
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Running 2D Supersonic Flow Past Obstacle Demonstration...")
    res = run_demo_flow_past_obstacle_2d()
    println("Done! Propagated to t = $(round(res.t_final, digits=4)) with $(size(res.n)) spatial resolution.")
end
