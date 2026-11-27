module LingXiaoBoltzMPIExt

using MPI: MPI
using LingXiaoBoltz.DistributedDomain:
    GhostExchange,
    pack_ghost_elements!,
    unpack_ghost_elements!
import LingXiaoBoltz.DistributedDomain:
    mpi_ghost_exchange!,
    mpi_ghost_exchange_begin!,
    mpi_ghost_exchange_end!

@inline _peer_tag(i::Int) = i + (isodd(i) ? 1 : -1)

function mpi_ghost_exchange_begin!(
        ex::GhostExchange, pool, _partition, comm::MPI.Comm;
        tag_base::Int = 300,
    )
    pack_ghost_elements!(ex, pool)
    requests = MPI.Request[]
    for i in 1:(2 * ex.dim)
        nb = ex.nbr[i]
        nb >= 0 || continue
        push!(requests, MPI.Irecv!(ex.recv[i], comm; source = nb, tag = tag_base + _peer_tag(i)))
        push!(requests, MPI.Isend(ex.send[i], comm; dest = nb, tag = tag_base + i))
    end
    return requests
end

function mpi_ghost_exchange_end!(
        ex::GhostExchange, pool, ::MPI.Comm, requests::Vector{MPI.Request}
    )
    isempty(requests) || MPI.Waitall!(requests)
    unpack_ghost_elements!(pool, ex)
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
