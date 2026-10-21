# VlasovDG.jl Demonstration: Choosing the Polynomial Degree P
#
# Physics: a 1D3V free-streaming configuration with a uniform distribution
# function. Nothing physical happens -- f must stay exactly constant -- so the
# run isolates *discretisation* cost and conservation instead of physics.
#
# Observables printed for P = 3, 4, 5:
# - degrees of freedom per element, (P^4 for 1D3V: one spatial x three velocity)
# - relative mass drift after the run (should be at round-off)
# - host bytes allocated by one step! after warm-up (grid-size independent)
# - wall-clock milliseconds per step
#
# Run:   julia --project examples/demo_degree.jl
# Smoke: VLASOVDG_EXAMPLE_STEPS=2 julia --project examples/demo_degree.jl

using VlasovDG
using KernelAbstractions

include(joinpath(@__DIR__, "example_utils.jl"))

"""
    setup_degree_run(P; Nx=8, Nv=4, FT=Float64)

Build a periodic 1D3V `Simulation` with `P` GLL nodes per dimension and a uniform,
strictly positive distribution function.
"""
function setup_degree_run(P; Nx::Integer = 8, Nv::Integer = 4, FT::Type = Float64)
    sim = Simulation(
        CPU();
        dim = 1,
        Nx = Nx,
        Nv = Nv,
        x_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        FT = FT,
        FTF = FT,
        P = P,
        cfl = 0.2,
        periodic_x = true,
        periodic_v = true
    )
    fill!(sim.pool.f, FT(1.0e-3))
    return sim
end

"""
    measure_degree(P; nsteps = example_steps(8), dt = 1.0e-4)

Run `nsteps` steps at degree `P` and return a named tuple of the measured
quantities.
"""
function measure_degree(P; nsteps::Integer = example_steps(8), dt::Real = 1.0e-4)
    sim = setup_degree_run(P)
    mass0 = sum(sim.pool.f)

    # One warm-up call so that compile latency and first-touch allocation are out
    # of the measurement; `@allocated` then reports the steady-state cost.
    step!(sim; dt = dt)
    bytes = @allocated step!(sim; dt = dt)

    t0 = time_ns()
    for _ in 1:nsteps
        step!(sim; dt = dt)
    end
    ms_per_step = (time_ns() - t0) / nsteps / 1.0e6

    drift = abs(sum(sim.pool.f) - mass0) / mass0
    dofs = length(sim.pool.f)   # dense pool: P^4 nodes per element
    return (;
        P = P,
        nodes = length(sim.basis.ξ),
        dofs_per_step = dofs,
        mass_drift = drift,
        bytes = bytes,
        ms = ms_per_step,
        finite = all(isfinite, sim.pool.f),
    )
end

function main()
    print_header("Polynomial degree sweep: 1D3V free streaming, uniform f")

    results = [measure_degree(P) for P in (3, 4, 5)]

    println(rpad("P", 4), rpad("p", 4), rpad("DOF/step", 12), rpad("mass drift", 14),
            rpad("bytes/step", 12), rpad("ms/step", 10), "finite")
    for r in results
        println(rpad(r.P, 4), rpad(r.P - 1, 4), rpad(r.dofs_per_step, 12),
                rpad(round(r.mass_drift; sigdigits = 3), 14),
                rpad(r.bytes, 12), rpad(round(r.ms; digits = 2), 10), r.finite)
    end

    # What the reader should take away:
    # 1. mass is conserved to round-off at every degree (the DG weak form is
    #    conservative for a periodic velocity block);
    # 2. the host allocation is independent of P in *structure* -- it is the
    #    KernelAbstractions launch overhead, which grows with the workgroup, not
    #    with the number of elements (see docs/src/performance.md §5.1);
    # 3. the velocity work per element grows as P^3, which is why P = 5 costs
    #    several times P = 4 at the same element count (compare the ms/step
    #    column above; the exact factor is hardware-dependent).
    @assert all(r -> r.mass_drift < 1.0e-12, results) "mass is not conserved at some degree"
    @assert all(r -> r.finite, results) "non-finite state at some degree"

    println()
    println("Mass conserved to round-off at every degree; see")
    println("docs/src/degree_and_basis.md for how to interpret the cost columns.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
