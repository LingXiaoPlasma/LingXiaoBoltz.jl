# Shared helpers for the runnable examples.
#
# Every script in this directory is executed by `docs/run_examples.jl` in CI. A
# full physics run is too slow for that, so the scripts accept a step-count
# override through the environment:
#
#     VLASOVDG_EXAMPLE_STEPS=3 julia --project examples/demo_alfven_wave.jl
#
# With the variable unset the script runs its full default, which is what a user
# reading the documentation gets.

"""
    example_steps(default::Integer) -> Integer

Number of time steps to run. Returns `default` unless `VLASOVDG_EXAMPLE_STEPS` is
set to a positive integer, which is the smoke-mode path used by CI.
"""
function example_steps(default::Integer)
    default > 0 || throw(ArgumentError("default step count must be positive, got $default"))
    raw = get(ENV, "VLASOVDG_EXAMPLE_STEPS", "")
    isempty(raw) && return Int(default)
    n = tryparse(Int, raw)
    n === nothing &&
        error("VLASOVDG_EXAMPLE_STEPS must be an integer, got \"$raw\"")
    return max(1, n)
end

"""
    smoke_mode() -> Bool

`true` when the script is being run by the CI smoke job.
"""
smoke_mode() = !isempty(get(ENV, "VLASOVDG_EXAMPLE_STEPS", ""))

"""
    print_header(title)

Consistent banner so the smoke job's output is greppable.
"""
function print_header(title)
    println()
    println("="^72)
    println(title)
    println("="^72)
end
