module SciMLInterface

using SciMLBase
using OrdinaryDiffEqLowOrderRK
using KernelAbstractions

using ..BasisGLL: GLLBasis
using ..Grids: PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager
using ..Grids2D: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids3D: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using ..KernelsVlasov: vlasov_dg_rhs!
using ..KernelsVlasov2D: vlasov_dg_rhs_2d!
using ..KernelsVlasov3D: vlasov_dg_rhs_3d!
using ..KernelsMoments: compute_moments!
using ..KernelsMoments2D: compute_moments_2d!
using ..KernelsMoments3D: compute_moments_3d!
using ..FieldSolver: compute_ohm_electric_field!, faraday_rhs!, solve_poisson_1d!
using ..TimeIntegration: compute_vlasov_dt
using ..SimulationModule: Simulation, step!, AbstractCallback
using ..AdaptiveTimeStepping: PIDTimeStepController, compute_pid_dt

export VlasovOperatorSplitting,
    VlasovSciMLIntegrator,
    vlasov_ode_problem,
    unpack_hybrid_ode_state!,
    cfl_stepsize_callback

"""
    VlasovOperatorSplitting(; stepper=:ssprk3, n_sub=5, apply_limiter=true, limiter_mode=:zhang_shu)

SciML algorithm descriptor for the Strang-split hybrid Vlasov–Maxwell time stepper
(`Φ_B(dt/2) ∘ Φ_A(dt) ∘ Φ_B(dt/2)`), usable with `SciMLBase.init`, `SciMLBase.step!`,
and `SciMLBase.solve`.
"""
struct VlasovOperatorSplitting <: SciMLBase.AbstractODEAlgorithm
    stepper::Symbol
    n_sub::Int
    apply_limiter::Bool
    limiter_mode::Symbol
end

function VlasovOperatorSplitting(;
        stepper::Symbol = :ssprk3,
        n_sub::Int = 5,
        apply_limiter::Bool = true,
        limiter_mode::Symbol = :zhang_shu,
        kwargs...
    )
    return VlasovOperatorSplitting(stepper, n_sub, apply_limiter, limiter_mode)
end

function VlasovOperatorSplitting(
        stepper::Symbol;
        n_sub::Int = 5,
        apply_limiter::Bool = true,
        limiter_mode::Symbol = :zhang_shu,
        kwargs...
    )
    return VlasovOperatorSplitting(stepper, n_sub, apply_limiter, limiter_mode)
end

"""
    VlasovSciMLIntegrator{FT, S, A, C} <: SciMLBase.DEIntegrator{A, true, Vector{FT}, FT}

SciML `DEIntegrator` wrapper around a `VlasovDG.Simulation`, enabling standard
`SciMLBase.init`, `SciMLBase.step!`, `SciMLBase.solve!`, `DiscreteCallback`s, and
adaptive CFL/PID step-size control without allocating monolithic 6D state copies.
"""
mutable struct VlasovSciMLIntegrator{FT, S <: Simulation, A <: SciMLBase.AbstractODEAlgorithm, C} <:
               SciMLBase.DEIntegrator{A, true, Vector{FT}, FT}
    sim::S
    u::Vector{FT}
    t::FT
    dt::FT
    t_end::FT
    tdir::FT
    tstops::Vector{FT}
    alg::A
    callback::C
    u_modified::Bool
    iter::Int
    sol_t::Vector{FT}
    kwargs::NamedTuple
end

"""
    SciMLBase.u_modified!(integ::VlasovSciMLIntegrator, bool::Bool)

Mark the integrator state of `integ` as modified by a callback.
"""
function SciMLBase.u_modified!(integ::VlasovSciMLIntegrator, bool::Bool)
    integ.u_modified = bool
    return bool
end

SciMLBase.derivative_discontinuity!(::VlasovSciMLIntegrator, ::Bool) = nothing

"""
    SciMLBase.get_proposed_dt(integ::VlasovSciMLIntegrator)

Return the currently proposed time step `integ.dt`.
"""
SciMLBase.get_proposed_dt(integ::VlasovSciMLIntegrator) = integ.dt

"""
    SciMLBase.set_proposed_dt!(integ::VlasovSciMLIntegrator, dt::Real)

Set the next proposed time step `integ.dt` on `integ`.
"""
function SciMLBase.set_proposed_dt!(integ::VlasovSciMLIntegrator{FT}, dt::Real) where {FT}
    integ.dt = FT(dt)
    return integ.dt
end

function _invoke_sciml_callback!(cb, integ::VlasovSciMLIntegrator; initialize::Bool = false)
    cb === nothing && return nothing
    if cb isa Tuple || cb isa AbstractVector
        for c in cb
            _invoke_sciml_callback!(c, integ; initialize = initialize)
        end
    elseif cb isa SciMLBase.CallbackSet
        for c in cb.continuous_callbacks
            _invoke_sciml_callback!(c, integ; initialize = initialize)
        end
        for c in cb.discrete_callbacks
            _invoke_sciml_callback!(c, integ; initialize = initialize)
        end
    elseif cb isa SciMLBase.DiscreteCallback
        if initialize
            cb.initialize(cb, integ.u, integ.t, integ)
        elseif cb.condition(integ.u, integ.t, integ)
            cb.affect!(integ)
        end
    elseif cb isa AbstractCallback
        cb(integ.sim, integ.t, integ.iter; force = initialize)
    elseif applicable(cb, integ)
        !initialize && cb(integ)
    end
    return nothing
end

"""
    SciMLBase.init(sim::Simulation, tspan::Tuple{Real, Real},
                   alg::VlasovOperatorSplitting = VlasovOperatorSplitting();
                   dt = nothing, callback = nothing, tstops = Float64[], kwargs...)

Initialize a `VlasovSciMLIntegrator` wrapping `sim` over `tspan = (t0, tf)`.
"""
function SciMLBase.init(
        sim::Simulation{FT},
        tspan::Tuple{Real, Real},
        alg::VlasovOperatorSplitting = VlasovOperatorSplitting(
            stepper = sim.stepper,
            limiter_mode = Symbol(get(sim.metadata, "limiter_mode", :zhang_shu))
        );
        dt = nothing,
        callback = nothing,
        tstops = FT[],
        kwargs...
    ) where {FT}
    t0, tf = FT(tspan[1]), FT(tspan[2])
    sim.t = t0
    sim.stepper = alg.stepper
    sim.metadata["limiter_mode"] = alg.limiter_mode
    dt0 = dt === nothing ? compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = sim.cfl) : FT(dt)
    sim.dt = dt0
    tdir = sign(tf - t0)
    stops = sort(unique(FT[FT(x) for x in tstops if t0 < FT(x) <= tf]))
    push!(stops, tf)
    u_dummy = FT[t0]
    integ = VlasovSciMLIntegrator{FT, typeof(sim), typeof(alg), typeof(callback)}(
        sim, u_dummy, t0, dt0, tf, tdir, stops, alg, callback, false, 0, FT[t0], (; kwargs...)
    )
    _invoke_sciml_callback!(callback, integ; initialize = true)
    return integ
end

function SciMLBase.init(
        sim::Simulation,
        alg::VlasovOperatorSplitting;
        tspan::Tuple{Real, Real} = (0.0, 1.0),
        kwargs...
    )
    return SciMLBase.init(sim, tspan, alg; kwargs...)
end

"""
    SciMLBase.step!(integ::VlasovSciMLIntegrator)
    SciMLBase.step!(integ::VlasovSciMLIntegrator, dt::Real, stop_at_tdt::Bool = false)

Advance `integ` by one time step using the configured `VlasovOperatorSplitting` algorithm
and execute any attached SciML or VlasovDG callbacks.
"""
function SciMLBase.step!(integ::VlasovSciMLIntegrator{FT}) where {FT}
    integ.t >= integ.t_end - eps(FT) * 10 && return nothing
    next_stop = integ.t_end
    for ts in integ.tstops
        if ts > integ.t + eps(FT) * 10
            next_stop = min(next_stop, ts)
            break
        end
    end
    dt_step = min(integ.dt, next_stop - integ.t)
    step!(
        integ.sim;
        dt = dt_step,
        n_sub = integ.alg.n_sub,
        apply_limiter = integ.alg.apply_limiter,
        limiter_mode = integ.alg.limiter_mode,
        integ.kwargs...
    )
    integ.t = integ.sim.t
    integ.u[1] = integ.t
    integ.iter += 1
    push!(integ.sol_t, integ.t)
    _invoke_sciml_callback!(integ.callback, integ; initialize = false)
    return nothing
end

function SciMLBase.step!(integ::VlasovSciMLIntegrator{FT}, dt::Real, stop_at_tdt::Bool = false) where {FT}
    t_target = integ.t + FT(dt)
    if stop_at_tdt && !(t_target in integ.tstops)
        push!(integ.tstops, t_target)
        sort!(integ.tstops)
    end
    while integ.t < t_target - eps(FT) * 10 && integ.t < integ.t_end - eps(FT) * 10
        integ.dt = min(integ.dt, t_target - integ.t)
        SciMLBase.step!(integ)
    end
    return nothing
end

"""
    SciMLBase.solve!(integ::VlasovSciMLIntegrator)

Advance `integ` until `integ.t_end` and return `integ`.
"""
function SciMLBase.solve!(integ::VlasovSciMLIntegrator{FT}) where {FT}
    while integ.t < integ.t_end - eps(FT) * 10
        SciMLBase.step!(integ)
    end
    return integ
end

"""
    SciMLBase.solve(sim::Simulation, tspan::Tuple{Real, Real},
                    alg::VlasovOperatorSplitting = VlasovOperatorSplitting(); kwargs...)

Initialize and solve `sim` over `tspan` using the `SciMLBase` integrator interface.
"""
function SciMLBase.solve(
        sim::Simulation,
        tspan::Tuple{Real, Real},
        alg::VlasovOperatorSplitting = VlasovOperatorSplitting(
            stepper = sim.stepper,
            limiter_mode = Symbol(get(sim.metadata, "limiter_mode", :zhang_shu))
        );
        kwargs...
    )
    integ = SciMLBase.init(sim, tspan, alg; kwargs...)
    return SciMLBase.solve!(integ)
end

function SciMLBase.solve(
        sim::Simulation,
        alg::VlasovOperatorSplitting;
        tspan::Tuple{Real, Real} = (0.0, 1.0),
        kwargs...
    )
    integ = SciMLBase.init(sim, tspan, alg; kwargs...)
    return SciMLBase.solve!(integ)
end

"""
    cfl_stepsize_callback(sim::Simulation; cfl=sim.cfl, controller=nothing) -> SciMLBase.DiscreteCallback

Construct a `SciMLBase.DiscreteCallback` that updates `integrator.dt` after every step
using `compute_vlasov_dt` and an optional `PIDTimeStepController` from `AdaptiveTimeStepping`.
"""
function cfl_stepsize_callback(
        sim::Simulation{FT};
        cfl::Real = sim.cfl,
        controller::Union{Nothing, PIDTimeStepController} = nothing
    ) where {FT}
    condition = (u, t, integrator) -> true
    affect! = function (integrator)
        s = integrator.sim
        dt_cfl = compute_vlasov_dt(s.grid, s.fields, s.basis; c_cfl = cfl)
        dt_next = controller === nothing ? FT(dt_cfl) : compute_pid_dt(controller, dt_cfl, integrator.dt)
        SciMLBase.set_proposed_dt!(integrator, dt_next)
        return nothing
    end
    return SciMLBase.DiscreteCallback(condition, affect!; save_positions = (false, false))
end

"""
    vlasov_ode_problem(sim::Simulation, tspan::Tuple{Real, Real};
                       mode::Symbol = :vlasov, periodic::Bool = true) -> SciMLBase.ODEProblem

Construct an in-place `SciMLBase.ODEProblem{true}` from `sim` so it can be solved directly
by `OrdinaryDiffEqLowOrderRK` algorithms such as `SSPRK33()` or `Heun()`.

Supported `mode`s:
- `:vlasov`: pure Vlasov advection in 1D3V, 2D3V, or 3D3V with frozen electromagnetic fields;
- `:poisson`: coupled 1D3V Vlasov–Poisson system;
- `:hybrid_1d`: coupled 1D3V Vlasov–Ohm–Faraday hybrid system packing `(f, By, Bz)` into a
  single state vector `u` (use [`unpack_hybrid_ode_state!`](@ref) to write `sol.u[end]` back).
"""
function vlasov_ode_problem(
        sim::Simulation{FT},
        tspan::Tuple{Real, Real};
        mode::Symbol = :vlasov,
        periodic::Bool = true
    ) where {FT}
    mode in (:vlasov, :poisson, :hybrid_1d) ||
        throw(ArgumentError("unknown vlasov_ode_problem mode = $(repr(mode)); expected :vlasov, :poisson, or :hybrid_1d"))

    n_active = sim.mgr.n_active
    f_active = selectdim(sim.pool.f, ndims(sim.pool.f), 1:n_active)

    if mode === :hybrid_1d
        sim.grid isa PhaseGrid1D3V ||
            throw(ArgumentError("mode = :hybrid_1d requires a 1D3V Simulation"))
        nf = length(f_active)
        nb = length(sim.fields.By)
        u0 = Vector{FT}(undef, nf + 2 * nb)
        copyto!(view(u0, 1:nf), vec(Array(f_active)))
        copyto!(view(u0, (nf + 1):(nf + nb)), vec(Array(sim.fields.By)))
        copyto!(view(u0, (nf + nb + 1):(nf + 2 * nb)), vec(Array(sim.fields.Bz)))

        dBy = similar(sim.fields.By)
        dBz = similar(sim.fields.Bz)
        Te = Float64(get(sim.metadata, "Te", 0.0))
        gamma_e = Float64(get(sim.metadata, "gamma_e", 5 / 3))
        emodel = Symbol(get(sim.metadata, "electron_model", :isothermal))
        emass = Float64(get(sim.metadata, "electron_mass", 0.0))

        function rhs_hybrid_1d!(du, u, p, t)
            copyto!(f_active, reshape(view(u, 1:nf), size(f_active)))
            copyto!(sim.fields.By, reshape(view(u, (nf + 1):(nf + nb)), size(sim.fields.By)))
            copyto!(sim.fields.Bz, reshape(view(u, (nf + nb + 1):(nf + 2 * nb)), size(sim.fields.Bz)))

            compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, n_active)
            compute_ohm_electric_field!(
                sim.fields, sim.basis, sim.grid.dx_inv;
                Te = Te, gamma_e = gamma_e, electron_model = emodel,
                electron_mass = emass, periodic = periodic, work = sim.work
            )
            vlasov_dg_rhs!(sim.pool, sim.fields, sim.basis, sim.grid, n_active)
            faraday_rhs!(dBy, dBz, sim.fields.Ez, sim.fields.Ey, sim.basis, sim.grid.dx_inv; periodic = periodic)

            rhs_active = selectdim(sim.pool.rhs, ndims(sim.pool.rhs), 1:n_active)
            copyto!(view(du, 1:nf), vec(rhs_active))
            copyto!(view(du, (nf + 1):(nf + nb)), vec(dBy))
            copyto!(view(du, (nf + nb + 1):(nf + 2 * nb)), vec(dBz))
            return nothing
        end

        return SciMLBase.ODEProblem{true}(rhs_hybrid_1d!, u0, (FT(tspan[1]), FT(tspan[2])), sim)
    end

    u0 = copy(Array(f_active))
    function rhs_vlasov!(du, u, p, t)
        copyto!(f_active, u)
        if mode === :poisson
            compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, n_active)
            solve_poisson_1d!(sim.fields.Ex, sim.fields.n, sim.grid.dx, sim.basis; q = sim.grid.qm, n0 = 1.0)
        end
        if sim.grid isa PhaseGrid1D3V
            vlasov_dg_rhs!(sim.pool, sim.fields, sim.basis, sim.grid, n_active)
        elseif sim.grid isa PhaseGrid2D3V
            vlasov_dg_rhs_2d!(sim.pool, sim.fields, sim.basis, sim.grid, n_active)
        else
            vlasov_dg_rhs_3d!(sim.pool, sim.fields, sim.basis, sim.grid, n_active)
        end
        rhs_active = selectdim(sim.pool.rhs, ndims(sim.pool.rhs), 1:n_active)
        copyto!(du, rhs_active)
        return nothing
    end

    return SciMLBase.ODEProblem{true}(rhs_vlasov!, u0, (FT(tspan[1]), FT(tspan[2])), sim)
end

function vlasov_ode_problem(
        sim::Simulation;
        tspan::Tuple{Real, Real} = (0.0, 1.0),
        mode::Symbol = :vlasov,
        periodic::Bool = true
    )
    return vlasov_ode_problem(sim, tspan; mode = mode, periodic = periodic)
end

"""
    unpack_hybrid_ode_state!(sim::Simulation, u::AbstractVector)

Copy a packed `:hybrid_1d` ODE state vector `u` back into `sim.pool.f`, `sim.fields.By`,
and `sim.fields.Bz`, and refresh the ion moments and electric field.
"""
function unpack_hybrid_ode_state!(sim::Simulation, u::AbstractVector)
    n_active = sim.mgr.n_active
    f_active = selectdim(sim.pool.f, ndims(sim.pool.f), 1:n_active)
    nf = length(f_active)
    nb = length(sim.fields.By)
    copyto!(f_active, reshape(view(u, 1:nf), size(f_active)))
    copyto!(sim.fields.By, reshape(view(u, (nf + 1):(nf + nb)), size(sim.fields.By)))
    copyto!(sim.fields.Bz, reshape(view(u, (nf + nb + 1):(nf + 2 * nb)), size(sim.fields.Bz)))
    compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, n_active)
    compute_ohm_electric_field!(
        sim.fields, sim.basis, sim.grid.dx_inv;
        Te = Float64(get(sim.metadata, "Te", 0.0)),
        gamma_e = Float64(get(sim.metadata, "gamma_e", 5 / 3)),
        electron_model = Symbol(get(sim.metadata, "electron_model", :isothermal)),
        periodic = true, work = sim.work
    )
    return sim
end

end # module SciMLInterface
