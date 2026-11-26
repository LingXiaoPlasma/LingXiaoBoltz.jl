# Shared helpers for the runnable examples.
#
# Every script in this directory is executed by `docs/run_examples.jl` in CI. A
# full physics run is too slow for that, so the scripts accept a step-count
# override through the environment:
#
#     LINGXIAOBOLTZ_EXAMPLE_STEPS=3 julia --project examples/demo_alfven_wave.jl
#
# With the variable unset the script runs its full default, which is what a user
# reading the documentation gets.

if !@isdefined(_LINGXIAOBOLTZ_EXAMPLE_UTILS_LOADED)
    const _LINGXIAOBOLTZ_EXAMPLE_UTILS_LOADED = true

    """
        example_steps(default::Integer) -> Integer

    Number of time steps to run. Returns `default` unless `LINGXIAOBOLTZ_EXAMPLE_STEPS` is
    set to a positive integer, which is the smoke-mode path used by CI.
    """
    function example_steps(default::Integer)
        default > 0 || throw(ArgumentError("default step count must be positive, got $default"))
        raw = get(ENV, "LINGXIAOBOLTZ_EXAMPLE_STEPS", get(ENV, "LINGXIAODG_EXAMPLE_STEPS", ""))
        isempty(raw) && return Int(default)
        n = tryparse(Int, raw)
        n === nothing &&
            error("LINGXIAOBOLTZ_EXAMPLE_STEPS must be an integer, got \"$raw\"")
        return max(1, n)
    end

    """
        cfl_steps(sim, t_end, dt) -> (n_steps, dt)

    Uniform step count and size reaching `t_end`. `dt = nothing` takes the explicit CFL step
    `compute_vlasov_dt` gives at the initial state; above it the positivity limiter can keep an
    unstable run bounded but wrong. Smoke mode overrides only the count.
    """
    function cfl_steps(sim, t_end, dt)
        n = ceil(Int, t_end / something(dt, compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = sim.cfl)))
        return example_steps(n), t_end / n
    end

    """
        smoke_mode() -> Bool

    `true` when the script is being run by the CI smoke job.
    """
    smoke_mode() = !isempty(get(ENV, "LINGXIAOBOLTZ_EXAMPLE_STEPS", get(ENV, "LINGXIAODG_EXAMPLE_STEPS", "")))

    """
        print_header(title)

    Consistent banner so the smoke job's output is greppable.
    """
    function print_header(title)
        println()
        println("="^72)
        println(title)
        return println("="^72)
    end
end
