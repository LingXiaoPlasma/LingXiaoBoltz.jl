# LingXiaoDG.jl Demonstration 3: 1D Collisionless Hybrid Shock Tube
# Physics: High-density, magnetized plasma expanding into a low-density downstream region
# (Brio-Wu / Riemann problem) in 1D3V phase space.
#
# Observables:
# - Formation of a fast collisionless shock and rarefaction wave.
# - Density and magnetic field jump across the shock front.
# - Outflow non-reflecting spatial boundary conditions.

include(joinpath(@__DIR__, "example_utils.jl"))

using LingXiaoDG
using KernelAbstractions

"""
    setup_shock_tube(; Nx=24, Nv=(4, 4, 4), Bx=0.75, stepper=:lowstorage_rk2, cfl=0.35, FT=Float64)

Configure and initialize a high-level `Simulation` for a 1D hybrid shock tube.
"""
function setup_shock_tube(;
        Nx::Integer = 24,
        Nv::NTuple{3, Integer} = (4, 4, 4),
        Bx::Real = 0.75,
        stepper::Symbol = :lowstorage_rk2,
        cfl::Real = 0.35,
        FT::Type = Float64
    )
    backend = CPU()
    x_min, x_max = -8.0, 8.0
    sim = Simulation(
        backend;
        dim = 1,
        Nx = Nx,
        Nv = Nv,
        x_bounds = (x_min, x_max),
        v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
        stepper = stepper,
        cfl = cfl,
        FT = FT,
        FTF = FT,
        Bx = Bx,
        qm = 1.0,
        periodic_x = false
    )

    (; grid, basis, pool, mgr, fields) = sim
    (; ξ) = basis
    (; dx, dv, vmin) = grid

    # Left state: nL = 1.0, ByL = 1.0
    # Right state: nR = 0.2, ByR = -0.5
    # Smooth transition with tanh(x / 0.6)
    for ix in 1:Nx
        x_cell = grid.xmin + (ix - 1) * dx
        for ax in 1:4
            x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * dx
            w = FT(0.5) * (one(FT) - tanh(x / FT(0.8)))
            By_val = FT(1.0) * w + FT(-0.5) * (one(FT) - w)

            fields.By[ax, ix] = By_val
            fields.Bz[ax, ix] = zero(FT)
            fields.Ex[ax, ix] = zero(FT)
            fields.Ey[ax, ix] = zero(FT)
            fields.Ez[ax, ix] = zero(FT)
        end
    end

    vth_L = FT(0.5)
    vth_R = FT(0.5)

    for b in 1:mgr.n_active
        ix = pool.block_coords[1, b]
        x_cell = grid.xmin + (ix - 1) * dx
        for ax in 1:4
            x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * dx
            w = FT(0.5) * (one(FT) - tanh(x / FT(0.8)))
            n_val = FT(1.0) * w + FT(0.2) * (one(FT) - w)
            vth = vth_L * w + vth_R * (one(FT) - w)

            norm_c = n_val / ((FT(2π) * vth^2)^1.5)

            for δ in 1:4
                vz = vmin[3] + (pool.block_coords[4, b] - 1) * dv[3] + FT(0.5) * (ξ[δ] + one(FT)) * dv[3]
                for γ in 1:4
                    vy = vmin[2] + (pool.block_coords[3, b] - 1) * dv[2] + FT(0.5) * (ξ[γ] + one(FT)) * dv[2]
                    for β in 1:4
                        vx = vmin[1] + (pool.block_coords[2, b] - 1) * dv[1] + FT(0.5) * (ξ[β] + one(FT)) * dv[1]
                        f_val = norm_c * exp(-(vx^2 + vy^2 + vz^2) / (FT(2) * vth^2))
                        pool.f[β, γ, δ, ax, b] = f_val
                    end
                end
            end
        end
    end

    sim.metadata["Bx"] = FT(Bx)
    sim.metadata["nL"] = FT(1.0)
    sim.metadata["nR"] = FT(0.2)

    return sim
end

"""
    run_demo_shock_tube(; t_end=0.2, dt=0.005, kwargs...)

Execute the 1D hybrid shock tube demonstration and return spatial profiles of density, velocity, and magnetic fields.
"""
function run_demo_shock_tube(; t_end::Real = 0.2, dt::Real = 0.005, kwargs...)
    t_end = smoke_mode() ? dt * example_steps(3) : t_end
    sim = setup_shock_tube(; kwargs...)
    bc = BoundaryCondition1D(left = :outflow, right = :outflow)
    (; grid, basis, pool, mgr, fields, timer) = sim
    (; ξ) = basis
    (; dx, xmin) = grid

    # Initial density and magnetic field
    compute_moments!(fields, pool, basis, grid, mgr)

    x_nodes = Float64[]
    n_init = Float64[]
    By_init = Float64[]
    Nx = size(fields.By, 2)
    for ix in 1:Nx
        x_cell = xmin + (ix - 1) * dx
        for ax in 1:4
            push!(x_nodes, x_cell + 0.5 * (ξ[ax] + 1.0) * dx)
            push!(n_init, fields.n[ax, ix])
            push!(By_init, fields.By[ax, ix])
        end
    end

    run_simulation!(sim; tspan = (0.0, t_end), dt = dt, boundary_cond = bc, show_timer = false, verbose = false)

    # Final moments
    compute_moments!(fields, pool, basis, grid, mgr)
    n_final = Float64[]
    ux_final = Float64[]
    By_final = Float64[]
    for ix in 1:Nx
        for ax in 1:4
            push!(n_final, fields.n[ax, ix])
            push!(ux_final, fields.ux[ax, ix])
            push!(By_final, fields.By[ax, ix])
        end
    end

    print_timer(stdout, timer)
    println()
    return (
        sim = sim,
        x = x_nodes,
        n0 = n_init,
        By0 = By_init,
        n = n_final,
        ux = ux_final,
        By = By_final,
        t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Running 1D Hybrid Shock Tube Demonstration...")
    res = run_demo_shock_tube()
    println("Done! Propagated to t = $(round(res.t_final, digits = 3)) with $(length(res.x)) GLL nodes.")
end
