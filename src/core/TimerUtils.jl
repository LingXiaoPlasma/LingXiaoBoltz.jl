module TimerUtils

using TimerOutputs: @timeit
using Polyester: Polyester
using FastBroadcast: FastBroadcast
using MuladdMacro: MuladdMacro

export @optional_timeit, @_cpu_batch, @_fast_bcast!, @_fma, _host_array, _IN_CPU_BATCH

@inline _exact_fma(a::Float64, b::Float64, c::Float64) = fma(a, b, c)
@inline _exact_fma(a::Float32, b::Float32, c::Float32) = fma(a, b, c)
@inline _exact_fma(a::Float16, b::Float16, c::Float16) = fma(a, b, c)
@inline _exact_fma(a, b, c) = muladd(a, b, c)

_to_exact_fma(x) = x === Base.muladd ? _exact_fma : x
_to_exact_fma(ex::Expr) = Expr(ex.head, map(_to_exact_fma, ex.args)...)

"""
    @_fma expr

Rewrite `a * b + c` expressions via `MuladdMacro.to_muladd` to an exact hardware FMA
helper (`Base.fma` for standard IEEE floating-point types, `Base.muladd` otherwise),
ensuring deterministic bitwise-reproducible FMA contraction across scalar,
`Polyester.@batch`, and KernelAbstractions kernels.
"""
macro _fma(ex)
    return esc(_to_exact_fma(MuladdMacro.to_muladd(ex)))
end

const _IN_CPU_BATCH = Threads.Atomic{Int}(0)

@inline function _try_enter_cpu_batch()
    Threads.nthreads() <= 1 && return false
    return Threads.atomic_cas!(_IN_CPU_BATCH, 0, 1) == 0
end

@inline function _exit_cpu_batch()
    _IN_CPU_BATCH[] = 0
    return nothing
end

"""
    @optional_timeit(to, label, expr)

Evaluate `expr`, recording elapsed time and allocations under `label` in `to` when
`to !== nothing`.  When `to === nothing` (the default for zero-overhead runs), evaluates
`expr` directly with zero timing instrumentation overhead.
"""
macro optional_timeit(to, label, expr)
    return quote
        local _to = $(esc(to))
        if _to === nothing
            $(esc(expr))
        else
            @timeit _to $(esc(label)) $(esc(expr))
        end
    end
end

"""
    @_cpu_batch for idx in range ... end

Execute a host CPU `for` loop across threads using `Polyester.@batch` with zero heap
allocations.  Falls back to a plain `@inbounds` serial loop when running single-threaded
or when invoked nested inside another `@_cpu_batch` region to prevent deadlocks.
"""
macro _cpu_batch(loop_expr)
    batch_call = Expr(:macrocall, GlobalRef(Polyester, Symbol("@batch")), __source__, loop_expr)
    return quote
        if $_try_enter_cpu_batch()
            try
                $(esc(batch_call))
            finally
                $_exit_cpu_batch()
            end
        else
            @inbounds $(esc(loop_expr))
        end
    end
end

"""
    @_fast_bcast!(dst, assign_expr)

Execute an in-place broadcast assignment `assign_expr` targeting `dst` without heap
allocations.  When `dst` is a host `Array` and we are not already inside a batch region,
dispatches via `FastBroadcast.@.. thread=true`; on single-threaded or nested calls uses
`FastBroadcast.@.. thread=false`; on non-`Array` device buffers falls back to `@.`.
"""
macro _fast_bcast!(dst, assign_expr)
    fb_true = Expr(:macrocall, GlobalRef(FastBroadcast, Symbol("@..")), __source__, :(thread = true), assign_expr)
    fb_false = Expr(:macrocall, GlobalRef(FastBroadcast, Symbol("@..")), __source__, :(thread = false), assign_expr)
    return quote
        if $(esc(dst)) isa Array
            if $_try_enter_cpu_batch()
                try
                    $(esc(fb_true))
                finally
                    $_exit_cpu_batch()
                end
            else
                $(esc(fb_false))
            end
        else
            @. $(esc(assign_expr))
        end
    end
end

"""
    _host_array(A)

Return `A` directly when it is already a host `Array`, avoiding redundant copies, or copy
non-host `AbstractArray`s (such as `CuArray`) to host `Array`.
"""
@inline _host_array(A::Array) = A
@inline _host_array(A::AbstractArray) = Array(A)

end # module TimerUtils
