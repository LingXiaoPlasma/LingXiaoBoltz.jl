module AdaptiveTimeStepping

using ..BasisGLL: GLLBasis4
using ..Grids: PhaseGrid1D3V
using ..Grids2D: PhaseGrid2D3V
using ..Grids3D: PhaseGrid3D3V
using ..TimeIntegration: compute_vlasov_dt
using ..SimulationModule: Simulation, step!

export PIDTimeStepController,
    compute_pid_dt,
    reset_controller!,
    step_adaptive!

raw"""
    PIDTimeStepController{FT}

Adaptive PID time-step controller for kinetic-fluid simulations across shocks and reconnection transients.
Adjusts $\Delta t$ according to:
```math
\Delta t_{n+1} = \Delta t_n \cdot \min\left( \text{fac}_{\max}, \max\left( \text{fac}_{\min}, \text{safety} \cdot \left(\frac{1}{e_n}\right)^{k_I} \left(\frac{e_{n-1}}{e_n}\right)^{k_P} \left(\frac{e_{n-1}^2}{e_n e_{n-2}}\right)^{k_D} \right) \right)
```
where $e_n = \Delta t_n / \Delta t_{\text{CFL}, n}$ is the CFL error ratio.
"""
mutable struct PIDTimeStepController{FT}
    cfl::FT
    safety::FT
    fac_min::FT
    fac_max::FT
    kP::FT
    kI::FT
    kD::FT
    dt_min::FT
    dt_max::FT
    e_prev::FT
    e_prev2::FT
    dt_prev::FT
end

function PIDTimeStepController(;
        cfl::Real = 0.3,
        safety::Real = 0.9,
        fac_min::Real = 0.2,
        fac_max::Real = 1.5,
        kP::Real = 0.15,
        kI::Real = 0.35,
        kD::Real = 0.05,
        dt_min::Real = 1.0e-6,
        dt_max::Real = 1.0,
        FT::Type = Float64
    )
    return PIDTimeStepController{FT}(
        FT(cfl),
        FT(safety),
        FT(fac_min),
        FT(fac_max),
        FT(kP),
        FT(kI),
        FT(kD),
        FT(dt_min),
        FT(dt_max),
        FT(-1.0),
        FT(-1.0),
        FT(-1.0)
    )
end

"""
    reset_controller!(controller::PIDTimeStepController{FT}) where FT

Reset history registers of the adaptive PID controller.
"""
function reset_controller!(controller::PIDTimeStepController{FT}) where {FT}
    controller.e_prev = FT(-1.0)
    controller.e_prev2 = FT(-1.0)
    controller.dt_prev = FT(-1.0)
    return controller
end

"""
    compute_pid_dt(controller::PIDTimeStepController{FT}, dt_cfl::Real, dt_current::Real) -> FT

Compute the next optimal time step using PID regulation on CFL ratio `e_n = dt_current / dt_cfl`.
"""
function compute_pid_dt(
        controller::PIDTimeStepController{FT},
        dt_cfl::Real,
        dt_current::Real
    ) where {FT}
    dt_cfl_ft = FT(dt_cfl)
    dt_cur_ft = FT(dt_current)
    e_n = max(FT(1.0e-4), dt_cur_ft / dt_cfl_ft)

    factor = controller.safety * (one(FT) / e_n)^controller.kI

    if controller.e_prev > zero(FT)
        factor *= (controller.e_prev / e_n)^controller.kP
        if controller.e_prev2 > zero(FT)
            factor *= ((controller.e_prev^2) / (e_n * controller.e_prev2))^controller.kD
        end
    end

    clamped_factor = clamp(factor, controller.fac_min, controller.fac_max)
    dt_next = clamp(dt_cur_ft * clamped_factor, controller.dt_min, controller.dt_max)

    # Update history
    controller.e_prev2 = controller.e_prev
    controller.e_prev = e_n
    controller.dt_prev = dt_next

    return dt_next
end

raw"""
    step_adaptive!(sim::Simulation, controller::PIDTimeStepController; kwargs...) -> FT

Perform one coupled simulation step with PID-controlled adaptive time step $\Delta t$.
Automatically evaluates physical CFL constraints across wave and gyration modes.
"""
function step_adaptive!(
        sim::Simulation,
        controller::PIDTimeStepController;
        kwargs...
    )
    FT = eltype(sim.grid.xmin)
    B0x = get(kwargs, :B0x, nothing)
    B0y = get(kwargs, :B0y, nothing)
    B0z = get(kwargs, :B0z, nothing)

    # 1. Compute physical CFL limit for the current state
    dt_cfl = if sim.grid isa PhaseGrid3D3V
        compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = controller.cfl, B0x = B0x, B0y = B0y, B0z = B0z)
    elseif sim.grid isa PhaseGrid2D3V
        compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = controller.cfl, B0x = B0x, B0y = B0y, B0z = B0z)
    else
        compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = controller.cfl)
    end

    # 2. Determine current time step
    dt_step = if controller.dt_prev <= zero(FT)
        clamp(controller.safety * dt_cfl, controller.dt_min, controller.dt_max)
    else
        controller.dt_prev
    end

    # 3. Advance simulation
    step!(sim; dt = dt_step, kwargs...)

    # 4. Predict next time step for subsequent iteration
    compute_pid_dt(controller, dt_cfl, dt_step)

    return dt_step
end

end # module AdaptiveTimeStepping
