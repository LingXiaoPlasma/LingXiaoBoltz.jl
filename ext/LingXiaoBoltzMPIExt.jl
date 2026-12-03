module LingXiaoBoltzMPIExt

using MPI: MPI
using LingXiaoBase: mpi_has_cuda
using LingXiaoBoltz.DistributedDomain:
    GhostExchange,
    pack_ghost_elements!,
    unpack_ghost_elements!
import LingXiaoBoltz.DistributedDomain:
    mpi_ghost_exchange!,
    mpi_ghost_exchange_begin!,
    mpi_ghost_exchange_end!

@inline _peer_tag(i::Int) = i + (isodd(i) ? 1 : -1)
@inline function _use_direct_gpu(ex::GhostExchange, comm::MPI.Comm)::Bool
    ex.dev_send === nothing && return false
    if ex.gpu_aware_mpi === true
        mpi_has_cuda(comm) || throw(
            ArgumentError(
                "gpu_aware_mpi=true requested on a GPU pool, but mpi_has_cuda(comm) is false " *
                    "(set JULIA_MPI_HAS_CUDA=true if your MPI supports CUDA buffers, or use gpu_aware_mpi=:auto / false).",
            ),
        )
        return true
    elseif ex.gpu_aware_mpi === :auto
        return mpi_has_cuda(comm)
    end
    return false
end

const _REQ_CACHE = WeakKeyDict{Any, Vector{MPI.Request}}()
const _REQ_LOCK = ReentrantLock()

@inline function _get_request_buf(ex::GhostExchange)
    return lock(_REQ_LOCK) do
        get!(_REQ_CACHE, ex.send) do
            MPI.Request[]
        end
    end
end

function mpi_ghost_exchange_begin!(
        ex::GhostExchange, pool, _partition, comm::MPI.Comm;
        tag_base::Int = 300,
    )
    direct = _use_direct_gpu(ex, comm)
    pack_ghost_elements!(ex, pool; direct_gpu = direct)
    requests = _get_request_buf(ex)
    empty!(requests)
    send_bufs = direct ? ex.dev_send : ex.send
    recv_bufs = direct ? ex.dev_recv : ex.recv
    for i in 1:(2 * ex.dim)
        nb = ex.nbr[i]
        nb >= 0 || continue
        push!(requests, MPI.Irecv!(recv_bufs[i], comm; source = nb, tag = tag_base + _peer_tag(i)))
        push!(requests, MPI.Isend(send_bufs[i], comm; dest = nb, tag = tag_base + i))
    end
    return requests
end

function mpi_ghost_exchange_end!(
        ex::GhostExchange, pool, comm::MPI.Comm, requests::Vector{MPI.Request}
    )
    isempty(requests) || MPI.Waitall(requests)
    unpack_ghost_elements!(pool, ex; direct_gpu = _use_direct_gpu(ex, comm))
    return nothing
end

function mpi_ghost_exchange!(
        ex::GhostExchange, pool, partition, comm::MPI.Comm;
        tag_base::Int = 300,
    )
    requests = mpi_ghost_exchange_begin!(ex, pool, partition, comm; tag_base = tag_base)
    mpi_ghost_exchange_end!(ex, pool, comm, requests)
    return nothing
end

end # module LingXiaoBoltzMPIExt
