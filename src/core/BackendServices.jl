module BackendServices

using KernelAbstractions

export device_workspace, pinned_buffer, stage_to_host!, device_synchronize, device_kind

"""
    device_workspace(backend, T, dims...) -> AbstractArray

Allocate a reusable workspace array for `backend`. The generic
KernelAbstractions implementation allocates on the backend directly; the CUDA
extension overrides it with device-side allocation and can add stream-aware
behaviour.
"""
device_workspace(backend, ::Type{T}, dims::Integer...) where {T} =
    KernelAbstractions.zeros(backend, T, dims...)

"""
    pinned_buffer(::Type{T}, dims...) -> AbstractArray
    pinned_buffer(backend, ::Type{T}, dims...) -> AbstractArray

Allocate a host staging buffer. The fallback returns an ordinary `Array`; the
CUDA extension returns page-locked (pinned) memory for `CUDABackend()` to make
device-to-host transfers asynchronous.  The backend-free form is kept for
existing callers and dispatches on `CPU()`.
"""
pinned_buffer(::Type{T}, dims::Integer...) where {T} = pinned_buffer(CPU(), T, dims...)
pinned_buffer(backend, ::Type{T}, dims::Integer...) where {T} = zeros(T, dims...)

"""
    stage_to_host!(dst, src)

Copy `src` (possibly device-resident) into the host buffer `dst` and, for
asynchronous backends, wait for the transfer to complete.
"""
function stage_to_host!(dst::AbstractArray, src::AbstractArray)
    copyto!(dst, src)
    return dst
end

"""
    device_synchronize(backend)

Block until all work queued on `backend` has completed.
"""
device_synchronize(backend) = KernelAbstractions.synchronize(backend)

"""
    device_kind(backend) -> String

Human-readable description of the active backend, used in diagnostics and
benchmark output.
"""
device_kind(backend) = string(typeof(backend))

end # module BackendServices
