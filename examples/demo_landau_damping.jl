# VlasovDG.jl Demonstration 5: Collisionless Kinetic Landau Damping
# Physics: Electrostatic Langmuir wave damping by resonant thermal electrons in the
# 1D1V Vlasov-Poisson system, benchmarked against JuliaVlasov/VlasovSolvers.jl.
#
# Observables:
# - High-frequency Langmuir wave oscillations (omega_r ≈ 1.4156, period T ≈ 4.44).
# - Exponential collisionless decay of wave amplitude |Ex(t)| at the theoretical Landau rate gamma_L = 0.1533.
# - Phase-space filamentation and phase mixing in the kinetic distribution function f(x, vx).
# - Strict conservation of total mass and charge on the periodic DG-GLL grid.

using VlasovDG
using KernelAbstractions

"""
    setup_landau_damping(; Nx=24, Nv=(48, 1, 1), k=0.5, alpha=0.05, vth=1.0, stepper=:poisson_rk2, cfl=0.25, FT=Float64)

Configure and initialize a high-level `Simulation` for kinetic Landau damping in the
electrostatic Vlasov-Poisson system.
"""
function setup_landau_damping(;
        Nx::Integer = 24,
        Nv::NTuple{3, Integer} = (48, 1, 1),
        k::Real = 0.5,
        alpha::Real = 0.05,
        vth::Real = 1.0,
        stepper::Symbol = :poisson_rk2,
        cfl::Real = 0.25,
        FT::Type = Float64
    )
    backend = CPU()
    L = FT(2π / k)
    x_bounds = (zero(FT), L)
    v_bounds = ((-6.0, 6.0), (-1.0, 1.0), (-1.0, 1.0))

    sim = Simulation(
        backend;
        dim = 1,
        Nx = Nx,
        Nv = Nv,
        x_bounds = x_bounds,
        v_bounds = v_bounds,
        stepper = stepper,
        cfl = cfl,
        FT = FT,
        FTF = FT,
        qm = -1.0, # Electron Vlasov-Poisson benchmark
        Bx = 0.0,  # Unmagnetized electrostatic plasma
        periodic_x = true
    )

    grid = sim.grid
    basis = sim.basis
    pool = sim.pool
    mgr = sim.mgr
    fields = sim.fields

    ξ = basis.ξ
    dx = grid.dx
    dv, vmin = grid.dv, grid.vmin
    vth_val = FT(vth)
    norm_vx = FT(1.0 / (sqrt(2π) * vth_val))
    norm_vyz = FT(1.0 / (4.0)) # Normalization for 1D3V grid volume Δvy Δvz = 2 * 2 = 4

    # Initialize Maxwellian with spatial density perturbation: n(x) = 1 + α cos(k x)
    for b in 1:mgr.n_active
        ix = pool.block_coords[1, b]
        ivx = pool.block_coords[2, b]
        for ax in 1:4
            x = grid.xmin + (ix - 1) * dx + FT(0.5) * (ξ[ax] + one(FT)) * dx
            n_local = FT(1.0 + alpha * cos(k * x))
            for β in 1:4
                vx = vmin[1] + (ivx - 1) * dv[1] + FT(0.5) * (ξ[β] + one(FT)) * dv[1]
                f_val = n_local * norm_vx * exp(-vx^2 / (FT(2) * vth_val^2)) * norm_vyz
                for δ in 1:4, γ in 1:4
                    pool.f[β, γ, δ, ax, b] = f_val
                end
            end
        end
    end

    compute_moments!(fields, pool, basis, grid, mgr.n_active)
    solve_poisson_1d!(fields.Ex, fields.n, grid.dx, basis; q = -1.0, n0 = 1.0)

    sim.metadata["k"] = FT(k)
    sim.metadata["alpha"] = FT(alpha)
    sim.metadata["vth"] = FT(vth)
    sim.metadata["gamma_theory"] = FT(0.1533)
    sim.metadata["omega_theory"] = FT(1.4156)

    return sim
end

"""
    run_demo_landau_damping(; n_steps=250, dt=0.04, kwargs...)

Execute the kinetic Landau damping demonstration and record wave history and phase space.
Default parameters advance to t = 10.0, capturing multiple Langmuir oscillations and
demonstrating exponential decay matching theoretical rate gamma_L = 0.1533.
"""
function run_demo_landau_damping(;
        n_steps::Integer = 250,
        dt::Real = 0.04,
        kwargs...
    )
    sim = setup_landau_damping(; kwargs...)
    grid = sim.grid
    basis = sim.basis
    fields = sim.fields
    pool = sim.pool
    mgr = sim.mgr

    ξ = basis.ξ
    dx = grid.dx
    dv = grid.dv
    Nx = size(fields.n, 2)
    Nv_x = maximum(pool.block_coords[2, 1:mgr.n_active])

    # Spatial coordinate array
    x_nodes = Float64[]
    for ix in 1:Nx, ax in 1:4
        push!(x_nodes, grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx)
    end

    # Velocity coordinate array
    vx_nodes = Float64[]
    for ivx in 1:Nv_x, β in 1:4
        push!(vx_nodes, grid.vmin[1] + (ivx - 1) * dv[1] + 0.5 * (ξ[β] + 1.0) * dv[1])
    end

    compute_moments!(fields, pool, basis, grid, mgr.n_active)
    solve_poisson_1d!(fields.Ex, fields.n, grid.dx, basis; q = -1.0, n0 = 1.0)

    times = Float64[sim.t]
    E_history = Float64[maximum(abs, fields.Ex)]
    E_initial = Float64[fields.Ex[ax, ix] for ix in 1:Nx for ax in 1:4]
    E_mid = copy(E_initial)

    for s in 1:n_steps
        step!(sim; dt = dt)
        push!(times, sim.t)
        push!(E_history, maximum(abs, fields.Ex))

        if s == div(n_steps, 2)
            E_mid = Float64[fields.Ex[ax, ix] for ix in 1:Nx for ax in 1:4]
        end
    end

    E_final = Float64[fields.Ex[ax, ix] for ix in 1:Nx for ax in 1:4]

    # Extract 2D reduced phase space f(x, vx) = ∫∫ f(x, vx, vy, vz) dvy dvz
    f_phase = zeros(Float64, length(x_nodes), length(vx_nodes))
    w = basis.w
    for b in 1:mgr.n_active
        ix = pool.block_coords[1, b]
        ivx = pool.block_coords[2, b]
        for ax in 1:4
            idx_x = (ix - 1) * 4 + ax
            for β in 1:4
                idx_vx = (ivx - 1) * 4 + β
                for δ in 1:4, γ in 1:4
                    f_phase[idx_x, idx_vx] += w[γ] * w[δ] * pool.f[β, γ, δ, ax, b] * (dv[2] / 2) * (dv[3] / 2)
                end
            end
        end
    end

    print_timer(stdout, sim.timer)
    println()

    gamma_theory = 0.1533
    omega_theory = 1.4156

    return (
        sim = sim,
        x = x_nodes,
        vx = vx_nodes,
        f_phase = f_phase,
        times = times,
        E_history = E_history,
        E_initial = E_initial,
        E_mid = E_mid,
        E_final = E_final,
        gamma_theory = gamma_theory,
        omega_theory = omega_theory,
        t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Running Kinetic Landau Damping Demonstration...")
    res = run_demo_landau_damping()
    println("Done! Propagated to t = $(round(res.t_final, digits = 3)). Initial |Ex| = $(round(res.E_history[1], digits = 4)), Final |Ex| = $(round(res.E_history[end], digits = 4)).")
end
