module TimerUtils

using LingXiaoBase:
    LingXiaoBase,
    @optional_timeit,
    @_cpu_batch,
    @_fast_bcast!,
    @_fma,
    _IN_CPU_BATCH,
    _host_array
import LingXiaoBase: _exit_cpu_batch, _try_enter_cpu_batch

export @optional_timeit, @_cpu_batch, @_fast_bcast!, @_fma, _host_array, _IN_CPU_BATCH

end # module TimerUtils
