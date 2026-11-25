# LingXiaoBoltz.jl Demonstration 1: Velocity Space Rotation & Gyration
# Physics: An off-center Maxwellian ion beam in (vx, vy) gyrates under a uniform perpendicular
# magnetic field B = (0, 0, B0) at cyclotron frequency Ω = qB0/m.
#
# Observables:
# - Rigid circular rotation of the velocity distribution function f(vx, vy) around the origin.
# - Trajectory traces the circle vx(t)^2 + vy(t)^2 = u0^2 with period τ_ci = 2π/Ω.
# - Strict conservation of kinetic energy and phase-space L2 norm.

include(joinpath(@__DIR__, "example_utils.jl"))

using LingXiaoBoltz
using KernelAbstractions

"""
    setup_velocity_rotation(; Nx=4, Nv=(24, 24, 4), u0=1.5, vth=0.5, B0=1.0, stepper=:lowstorage_rk2, cfl=0.35, FT=Float64)

Configure and initialize a high-level `Simulation` for velocity-space ion gyration.
"""
function setup_velocity_rotation(;
        Nx::Integer = 1,
        Nv::NTuple{3, Integer} = (8, 8, 4),
        u0::Real = 1.5,
        vth::Real = 0.6,
        B0::Real = 1.0,
        stepper::Symbol = :vlasov_rk3,
        cfl::Real = 0.35,
        FT::Type = Float64
    )
    backend = CPU()
    sim = Simulation(
        backend;
        dim = 1,
        Nx = Nx,
        Nv = Nv,
        x_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-2.0, 2.0)),
        stepper = stepper,
        cfl = cfl,
        FT = FT,
        FTF = FT,
        qm = 1.0,
        Bx = 0.0,
        periodic_x = true,
        periodic_v = false
    )

    # Initialize off-center Maxwellian beam centered at (u0, 0, 0)
    (; grid, basis, pool, mgr, fields) = sim
    (; ξ) = basis
    (; dv, vmin) = grid

    for b in 1:mgr.n_active
        for δ in 1:4
            vz = vmin[3] + (pool.block_coords[4, b] - 1) * dv[3] + FT(0.5) * (ξ[δ] + one(FT)) * dv[3]
            for γ in 1:4
                vy = vmin[2] + (pool.block_coords[3, b] - 1) * dv[2] + FT(0.5) * (ξ[γ] + one(FT)) * dv[2]
                for β in 1:4
                    vx = vmin[1] + (pool.block_coords[2, b] - 1) * dv[1] + FT(0.5) * (ξ[β] + one(FT)) * dv[1]
                    f_val = exp(-((vx - FT(u0))^2 + vy^2 + vz^2) / (FT(2) * FT(vth)^2))
                    for α in 1:4
                        pool.f[β, γ, δ, α, b] = f_val
                    end
                end
            end
        end
    end

    # Set background perpendicular magnetic field Bz = B0, Ex = Ey = Ez = By = 0
    fields.Bz .= FT(B0)
    fields.By .= zero(FT)
    fields.Ex .= zero(FT)
    fields.Ey .= zero(FT)
    fields.Ez .= zero(FT)

    sim.metadata["u0"] = FT(u0)
    sim.metadata["vth"] = FT(vth)
    sim.metadata["B0"] = FT(B0)
    sim.metadata["omega_ci"] = FT(1.0 * B0)
    sim.metadata["tau_ci"] = FT(2π / (1.0 * B0))

    return sim
end

"""
    run_demo_velocity_rotation(; t_end=2π, kwargs...)

Execute the velocity-space rotation demonstration and return snapshots of the VDF slice.
"""
function run_demo_velocity_rotation(; t_end::Real = 2π, kwargs...)
    sim = setup_velocity_rotation(; kwargs...)
    (; pool, basis, grid, timer) = sim
    snapshots = Dict{Float64, Any}()

    # Stable time step for velocity advection
    dt = 0.01
    t_end = smoke_mode() ? dt * example_steps(3) : t_end

    # Capture initial state
    s0 = extract_vdf_slice_vx_vy(pool, basis, grid, 1)
    snapshots[0.0] = s0

    run_simulation!(sim; tspan = (sim.t, 0.25 * t_end), dt = dt, show_timer = false, verbose = false)
    s1 = extract_vdf_slice_vx_vy(pool, basis, grid, 1)
    snapshots[round(sim.t, digits = 3)] = s1

    run_simulation!(sim; tspan = (sim.t, 0.5 * t_end), dt = dt, show_timer = false, verbose = false)
    s2 = extract_vdf_slice_vx_vy(pool, basis, grid, 1)
    snapshots[round(sim.t, digits = 3)] = s2

    run_simulation!(sim; tspan = (sim.t, t_end), dt = dt, show_timer = false, verbose = false)
    s3 = extract_vdf_slice_vx_vy(pool, basis, grid, 1)
    snapshots[round(sim.t, digits = 3)] = s3

    print_timer(stdout, timer)
    println()
    return (
        sim = sim,
        vx = s0.vx,
        vy = s0.vy,
        f0 = s0.slice,
        f1 = s1.slice,
        f2 = s2.slice,
        f3 = s3.slice,
        snapshots = snapshots,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Running Velocity Space Rotation Demonstration...")
    res = run_demo_velocity_rotation()
    println("Done! Captured $(length(res.snapshots)) snapshots over gyroperiod τ_ci = $(res.sim.metadata["tau_ci"]).")
end
