# LingXiaoBoltz.jl Demonstration 2: Circularly Polarized Alfvén Wave Propagation
# Physics: Finite-amplitude circularly polarized transverse Alfvén wave propagating along
# a uniform guide field Bx = B0 in 1D3V phase space.
#
# Observables:
# - Exact propagation of the helical wave profile without nonlinear steepening (since |B| = const).
# - Propagation speed exactly equals the theoretical Alfvén speed v_A = B0 / sqrt(n0).
# - Preservation of wave amplitude and zero artificial magnetic divergence.

include(joinpath(@__DIR__, "example_utils.jl"))

using LingXiaoBoltz
using KernelAbstractions

"""
    setup_alfven_wave(; Nx=32, Nv=(8, 8, 8), deltaB=0.2, vth=0.5, B0=1.0, stepper=:lowstorage_rk2, cfl=0.4, FT=Float64)

Configure and initialize a high-level `Simulation` for non-linear circularly polarized Alfvén wave propagation.
"""
function setup_alfven_wave(;
        Nx::Integer = 16,
        Nv::NTuple{3, Integer} = (4, 4, 4),
        deltaB::Real = 0.2,
        vth::Real = 0.5,
        B0::Real = 1.0,
        stepper::Symbol = :lowstorage_rk2,
        cfl::Real = 0.4,
        FT::Type = Float64
    )
    backend = CPU()
    Lx = 2π
    sim = Simulation(
        backend;
        dim = 1,
        Nx = Nx,
        Nv = Nv,
        x_bounds = (0.0, Lx),
        v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
        stepper = stepper,
        cfl = cfl,
        FT = FT,
        FTF = FT,
        Bx = B0,
        qm = 1.0,
        periodic_x = true
    )

    (; grid, basis, pool, mgr, fields) = sim

    k = FT(2π / Lx)
    (; ξ) = basis
    (; dx, dv, vmin) = grid

    # Set up fields: By = deltaB * cos(k*x), Bz = deltaB * sin(k*x)
    for ix in 1:Nx
        x_cell = grid.xmin + (ix - 1) * dx
        for ax in 1:4
            x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * dx
            fields.By[ax, ix] = FT(deltaB) * cos(k * x)
            fields.Bz[ax, ix] = FT(deltaB) * sin(k * x)
            fields.Ex[ax, ix] = zero(FT)
            fields.Ey[ax, ix] = zero(FT)
            fields.Ez[ax, ix] = zero(FT)
        end
    end

    # Initialize shifted Maxwellian with drift u_y = -By/sqrt(n0), u_z = -Bz/sqrt(n0)
    for b in 1:mgr.n_active
        ix = pool.block_coords[1, b]
        x_cell = grid.xmin + (ix - 1) * dx
        for ax in 1:4
            x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * dx
            uy = -FT(deltaB) * cos(k * x)
            uz = -FT(deltaB) * sin(k * x)

            for δ in 1:4
                vz = vmin[3] + (pool.block_coords[4, b] - 1) * dv[3] + FT(0.5) * (ξ[δ] + one(FT)) * dv[3]
                for γ in 1:4
                    vy = vmin[2] + (pool.block_coords[3, b] - 1) * dv[2] + FT(0.5) * (ξ[γ] + one(FT)) * dv[2]
                    for β in 1:4
                        vx = vmin[1] + (pool.block_coords[2, b] - 1) * dv[1] + FT(0.5) * (ξ[β] + one(FT)) * dv[1]
                        f_val = exp(-(vx^2 + (vy - uy)^2 + (vz - uz)^2) / (FT(2) * FT(vth)^2)) / ((FT(2π) * FT(vth)^2)^1.5)
                        pool.f[β, γ, δ, ax, b] = f_val
                    end
                end
            end
        end
    end

    sim.metadata["deltaB"] = FT(deltaB)
    sim.metadata["v_A"] = FT(B0 / 1.0)
    sim.metadata["period"] = FT(Lx / (B0 / 1.0))

    return sim
end

"""
    run_demo_alfven_wave(; t_end=0.2, dt=0.0035, kwargs...)

Execute the circularly polarized Alfvén wave demonstration and return spatial field profiles.
"""
function run_demo_alfven_wave(; t_end::Real = 0.2, dt::Real = 0.0035, kwargs...)
    t_end = smoke_mode() ? dt * example_steps(3) : t_end
    sim = setup_alfven_wave(; kwargs...)
    (; grid, basis, fields) = sim
    (; ξ) = basis
    (; dx, xmin) = grid

    # Save initial fields
    x_nodes = Float64[]
    By_init = Float64[]
    Bz_init = Float64[]
    for ix in 1:size(fields.By, 2)
        x_cell = xmin + (ix - 1) * dx
        for ax in 1:length(ξ)
            push!(x_nodes, x_cell + 0.5 * (ξ[ax] + 1.0) * dx)
            push!(By_init, fields.By[ax, ix])
            push!(Bz_init, fields.Bz[ax, ix])
        end
    end

    run_simulation!(sim; tspan = (0.0, t_end), dt = dt, show_timer = false, verbose = false)

    By_final = Float64[]
    Bz_final = Float64[]
    for ix in 1:size(sim.fields.By, 2)
        for ax in 1:4
            push!(By_final, sim.fields.By[ax, ix])
            push!(Bz_final, sim.fields.Bz[ax, ix])
        end
    end

    print_timer(stdout, sim.timer)
    println()
    return (sim = sim, x = x_nodes, By0 = By_init, Bz0 = Bz_init, By = By_final, Bz = Bz_final, t_final = sim.t)
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Running Circularly Polarized Alfvén Wave Demonstration...")
    res = run_demo_alfven_wave()
    println("Done! Propagated to t = $(round(res.t_final, digits = 3)) over domain [0, 2π].")
end
