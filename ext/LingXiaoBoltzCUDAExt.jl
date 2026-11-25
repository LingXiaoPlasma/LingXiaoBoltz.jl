module LingXiaoBoltzCUDAExt

using LingXiaoBoltz
using CUDA
using KernelAbstractions

import LingXiaoBoltz.BackendServices: device_workspace, pinned_buffer, stage_to_host!,
    device_synchronize, device_kind

# ------------------------------------------------------------------------------
# Real CUDA services. These are deliberately thin wrappers: all numerical
# kernels are written against KernelAbstractions, so the extension only adds
# the backend-specific services that KA does not provide.
# ------------------------------------------------------------------------------

"""
    device_workspace(::CUDABackend, T, dims...)

Allocate device memory for reusable step workspaces (field-solver derivatives,
total-field buffers, collision targets). Uses `CUDA.zeros` so the allocation is
stream-ordered on the current device.
"""
device_workspace(::CUDABackend, ::Type{T}, dims::Integer...) where {T} =
    CUDA.zeros(T, dims...)

"""
    pinned_buffer(::CUDABackend, T, dims...)

Page-locked host memory for VTK/JLD2 export and MPI halo staging. Pinned
buffers make `copyto!` between host and device asynchronous.  (Dispatching on
the backend, rather than redefining the generic method, keeps the extension
precompilable: overwriting a method of the parent package is not allowed.)
"""
pinned_buffer(::CUDABackend, ::Type{T}, dims::Integer...) where {T} = CUDA.pin(zeros(T, dims...))

"""
    stage_to_host!(dst, src)

Synchronously copy a `CuArray` into a host buffer and block until the copy has
landed, so callers can read `dst` immediately.
"""
function stage_to_host!(dst::AbstractArray, src::CuArray)
    copyto!(dst, src)
    CUDA.synchronize()
    return dst
end

device_synchronize(::CUDABackend) = CUDA.synchronize()

device_kind(::CUDABackend) = CUDA.functional() ? "CUDA ($(CUDA.name(CUDA.device())))" : "CUDA (unavailable)"

end # module LingXiaoBoltzCUDAExt
