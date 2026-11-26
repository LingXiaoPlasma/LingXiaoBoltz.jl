#!/usr/bin/env julia
# docs/run_examples.jl — example script smoke runner.
#
# Every script under examples/ is executed once with `LINGXIAOBOLTZ_EXAMPLE_STEPS=2`
# (see examples/example_utils.jl) in a temporary working directory, so that the
# VTK output of a benchmark never lands in the repository.
#
# A script fails the job if it exits non-zero or exceeds its timeout. The timeout
# is generous because the point is "does the documented entry point still work",
# not "how fast is it".
#
# Run:  julia --project=. docs/run_examples.jl
# Exit: 0 = all scripts completed, 1 = at least one failure.

const EXAMPLES_DIR = joinpath(dirname(@__DIR__), "examples")
const REPO_DIR = dirname(@__DIR__)
const PER_SCRIPT_TIMEOUT_S = 240
const WORKLOAD_TIMEOUT_S = 900

"""
    example_scripts() -> Vector{String}

Every runnable script in `examples/`, sorted. `example_utils.jl` is a helper, not a runnable
example.
"""
function example_scripts(dir = EXAMPLES_DIR)
    return sort([f for f in readdir(dir) if endswith(f, ".jl") && f != "example_utils.jl"])
end

"""
    run_with_timeout(cmd, timeout_s; dir, log) -> NamedTuple

Run `cmd` in `dir` with the output redirected to `log`, and kill it if it outlives `timeout_s`.
Redirecting to a file (rather than a `Pipe`) avoids a deadlock when a chatty script fills the pipe
buffer while this loop is polling.
"""
function run_with_timeout(cmd, timeout_s; dir, log)
    runcmd = Cmd(setenv(cmd, "LINGXIAOBOLTZ_EXAMPLE_STEPS" => "2"); dir = dir)
    proc = run(pipeline(runcmd; stdout = log, stderr = log); wait = false)
    t0 = time()
    timed_out = false
    while !process_exited(proc)
        if time() - t0 > timeout_s
            timed_out = true
            kill(proc)
            sleep(0.5)
            break
        end
        sleep(0.2)
    end
    elapsed = time() - t0
    output = isfile(log) ? read(log, String) : ""
    ok = !timed_out && success(proc)
    return (; ok, timed_out, elapsed, output)
end

function main()
    julia = Base.julia_cmd()
    scripts = example_scripts()
    tmp = mktempdir()

    println(
        "Running $(length(scripts)) example scripts in smoke mode" *
            " (LINGXIAOBOLTZ_EXAMPLE_STEPS=2, timeout $(PER_SCRIPT_TIMEOUT_S) s each)"
    )
    println()
    println(rpad("script", 36), rpad("status", 12), "seconds")

    failures = String[]
    t_start = time()
    for script in scripts
        path = joinpath(EXAMPLES_DIR, script)
        cmd = `$julia --project=$(REPO_DIR) $path`
        log = joinpath(tmp, replace(script, ".jl" => ".log"))
        result = run_with_timeout(cmd, PER_SCRIPT_TIMEOUT_S; dir = tmp, log = log)
        status = result.timed_out ? "TIMEOUT" : (result.ok ? "ok" : "FAILED")
        println(rpad(script, 36), rpad(status, 12), round(result.elapsed; digits = 1))
        if !result.ok
            push!(failures, script)
            println("---- output of $script ----")
            println(last(result.output, min(length(result.output), 4000)))
            println("---------------------------")
        end
        if time() - t_start > WORKLOAD_TIMEOUT_S
            println()
            println("workload budget of $(WORKLOAD_TIMEOUT_S) s exceeded after $script")
            append!(failures, setdiff(scripts, vcat(failures, [script])))
            break
        end
    end

    rm(tmp; force = true, recursive = true)
    println()
    return if isempty(failures)
        println(
            "run_examples: OK — $(length(scripts)) scripts completed in ",
            round(time() - t_start; digits = 1), " s"
        )
        exit(0)
    else
        println("run_examples: $(length(failures)) script(s) failed: ", join(failures, ", "))
        exit(1)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
