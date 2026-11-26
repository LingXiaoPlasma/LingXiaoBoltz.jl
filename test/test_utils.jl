if !@isdefined(_LINGXIAOBOLTZ_TEST_UTILS_LOADED)
    const _LINGXIAOBOLTZ_TEST_UTILS_LOADED = true

    """
        test_tier() -> Symbol

    Test-suite thoroughness tier from `LINGXIAOBOLTZ_TEST_TIER` (falling back to
    `LINGXIAODG_PHYSICS_TIER`, default `:ci`). Accepts `"ci"` or `"full"`.
    """
    function test_tier()
        raw = lowercase(
            strip(get(ENV, "LINGXIAOBOLTZ_TEST_TIER", get(ENV, "LINGXIAODG_PHYSICS_TIER", "ci")))
        )
        raw in ("ci", "full") ||
            error("LINGXIAOBOLTZ_TEST_TIER must be `ci` or `full`, got \"$raw\"")
        return Symbol(raw)
    end

    is_full_tier() = test_tier() === :full

    """
        include_example(script::AbstractString) -> Module

    Load an example script from `examples/` into a dedicated cached submodule under `Main`
    so repeated inclusions across test files never redefine `example_utils.jl` helpers in `Main`.
    """
    function include_example(script::AbstractString)
        sym = Symbol("_LXBEx_", replace(basename(script), r"[^A-Za-z0-9_]" => "_"))
        if isdefined(Main, sym)
            return getfield(Main, sym)::Module
        end
        mod = Core.eval(Main, :(module $sym end))
        Base.include(mod, joinpath(@__DIR__, "..", "examples", script))
        return mod
    end

    """
        warm_alloc(f, args...; kwargs...) -> Int

    Warm up `f(args...; kwargs...)` inside a function barrier and return `@allocated` on the
    steady-state call. Using a function barrier prevents `@testset` keyword-dispatch boxing
    overhead when running with `Threads.nthreads() > 1`.
    """
    function warm_alloc(f::F, args...; kwargs...) where {F}
        f(args...; kwargs...)
        f(args...; kwargs...)
        return @allocated f(args...; kwargs...)
    end
end
