# VlasovDG.jl Demonstration 6: Counter-Streaming Beam (Two-Stream) Instability
# Physics: Electrostatic instability driven by counter-streaming electron beams in the
# 1D1V Vlasov-Poisson system, benchmarked against JuliaVlasov/VlasovSolvers.jl.
#
# Observables:
# - Linear exponential growth of electrostatic field energy W_E(t) = 0.5 ∫ Ex^2 dx over 5 orders of magnitude.
# - Nonlinear saturation via particle trapping in the self-consistent potential well.
# - Formation of iconic phase-space vortices (BGK holes) in the kinetic distribution f(x, vx).
# - Strong electron density bunching and solitary wave formation.

using VlasovDG
using KernelAbstractions

"""
    setup_two_stream(; Nx=24, Nv=(48, 1, 1), k=0.5, v0=1.3, vth=0.35, alpha=0.05, stepper=:poisson_rk2, cfl=0.25, FT=Float64)

Configure and initialize a high-level `Simulation` for the counter-streaming beam (two-stream)
instability in the electrostatic Vlasov-Poisson system.
"""
function setup_two_stream(;
        Nx::Integer = 24,
        Nv::NTuple{3, Integer} = (48, 1, 1),
        k::Real = 0.5,
        v0::Real = 1.3,
        vth::Real = 0.35,
        alpha::Real = 0.05,
        stepper::Symbol = :poisson_rk2,
        cfl::Real = 0.25,
        FT::Type = Float64
    )
    backend = CPU()
    L = FT(2π / k)
    x_bounds = (zero(FT), L)
    v_bounds = ((-4.0, 4.0), (-1.0, 1.0), (-1.0, 1.0))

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
    v0_val = FT(v0)
    vth_val = FT(vth)
    norm_vx = FT(0.5 / (sqrt(2π) * vth_val))
    norm_vyz = FT(1.0 / (4.0)) # Normalization for 1D3V grid volume Δvy Δvz = 2 * 2 = 4

    # Initialize two symmetric counter-streaming beams with spatial perturbation
    for b in 1:mgr.n_active
        ix = pool.block_coords[1, b]
        ivx = pool.block_coords[2, b]
        for ax in 1:4
            x = grid.xmin + (ix - 1) * dx + FT(0.5) * (ξ[ax] + one(FT)) * dx
            pert = FT(1.0 + alpha * cos(k * x))
            for β in 1:4
                vx = vmin[1] + (ivx - 1) * dv[1] + FT(0.5) * (ξ[β] + one(FT)) * dv[1]
                f1 = exp(-(vx - v0_val)^2 / (FT(2) * vth_val^2))
                f2 = exp(-(vx + v0_val)^2 / (FT(2) * vth_val^2))
                f_val = norm_vx * (f1 + f2) * pert * norm_vyz
                for δ in 1:4, γ in 1:4
                    pool.f[β, γ, δ, ax, b] = f_val
                end
            end
        end
    end

    compute_moments!(fields, pool, basis, grid, mgr.n_active)
    solve_poisson_1d!(fields.Ex, fields.n, grid.dx, basis; q = -1.0, n0 = 1.0)

    sim.metadata["k"] = FT(k)
    sim.metadata["v0"] = FT(v0)
    sim.metadata["vth"] = FT(vth)
    sim.metadata["alpha"] = FT(alpha)

    return sim
end

"""
    run_demo_two_stream(; n_steps=460, dt=0.03, kwargs...)

Execute the counter-streaming beam demonstration and record phase-space vortex dynamics.
Default parameters advance to t = 13.8, capturing the full exponential growth, nonlinear
saturation, and iconic phase-space vortex roll-up (BGK hole).
"""
function run_demo_two_stream(;
        n_steps::Integer = 460,
        dt::Real = 0.03,
        kwargs...
    )
    sim = setup_two_stream(; kwargs...)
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

    x_nodes = Float64[]
    for ix in 1:Nx, ax in 1:4
        push!(x_nodes, grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx)
    end

    vx_nodes = Float64[]
    for ivx in 1:Nv_x, β in 1:4
        push!(vx_nodes, grid.vmin[1] + (ivx - 1) * dv[1] + 0.5 * (ξ[β] + 1.0) * dv[1])
    end

    compute_moments!(fields, pool, basis, grid, mgr.n_active)
    solve_poisson_1d!(fields.Ex, fields.n, grid.dx, basis; q = -1.0, n0 = 1.0)

    w = basis.w
    compute_WE = () -> 0.5 * sum(w[ax] * 0.5 * grid.dx * fields.Ex[ax, ix]^2 for ix in 1:Nx for ax in 1:4)

    times = Float64[sim.t]
    WE_history = Float64[compute_WE()]

    for s in 1:n_steps
        step!(sim; dt = dt)
        push!(times, sim.t)
        push!(WE_history, compute_WE())
    end

    # Extract 2D reduced phase-space distribution f(x, vx) = ∫∫ f(x, vx, vy, vz) dvy dvz
    f_phase = zeros(Float64, length(x_nodes), length(vx_nodes))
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

    n_final = Float64[fields.n[ax, ix] for ix in 1:Nx for ax in 1:4]

    print_timer(stdout, sim.timer)
    println()

    return (
        sim = sim,
        x = x_nodes,
        vx = vx_nodes,
        f_phase = f_phase,
        times = times,
        WE_history = WE_history,
        n_final = n_final,
        t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Running Counter-Streaming Beam (Two-Stream) Instability Demonstration...")
    res = run_demo_two_stream()
    println("Done! Propagated to t = $(round(res.t_final, digits = 3)). Final energy W_E = $(round(res.WE_history[end], digits = 5)).")
end
