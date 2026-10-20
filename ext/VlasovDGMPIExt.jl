module VlasovDGMPIExt

using MPI
using VlasovDG
using VlasovDG.DistributedDomain: HaloBuffer2D, DomainPartition2D, GhostExchange
import VlasovDG.DistributedDomain: pack_ghost_elements!, unpack_ghost_elements!,
    mpi_exchange_halos!, mpi_waitall!, mpi_ghost_exchange!

# ---------------------------------------------------------------------------
# Tag layout
#
# Face `i` of a rank is sent with tag `base + i`.  The two faces of one axis are
# ordered (low, high), so the peer that receives my low face sends its high face on
# the tag of the *other* side; receive tags are therefore flipped pairwise.
# ---------------------------------------------------------------------------
@inline _peer_tag(i::Int) = i + (isodd(i) ? 1 : -1)

"""
    mpi_ghost_exchange!(exchange, pool, partition, comm; tag_base=300)

Ghost-element exchange of the distribution function over `comm`.

The interior trace planes of the elements touching each interface are packed on the host,
sent with non-blocking `MPI.Isend`/`MPI.Irecv!` and written straight into the `f_bc_*`
ghost planes — the received trace replaces the ghost state, it is never averaged.
"""
function mpi_ghost_exchange!(
        ex::GhostExchange, pool, partition, comm::MPI.Comm;
        tag_base::Int = 300
    )
    pack_ghost_elements!(ex, pool)
    nfaces = 2 * ex.dim
    if nfaces == 0
        return nothing
    end
    requests = MPI.Request[]
    for i in 1:nfaces
        nb = ex.nbr[i]
        nb >= 0 || continue
        push!(requests, MPI.Irecv!(ex.recv[i], comm; source = nb, tag = tag_base + _peer_tag(i)))
        push!(requests, MPI.Isend(ex.send[i], comm; dest = nb, tag = tag_base + i))
    end
    isempty(requests) || MPI.Waitall!(requests)
    unpack_ghost_elements!(pool, ex)
    return nothing
end

"""
    mpi_exchange_halos!(halo, partition, comm; tag_base=100)

Non-blocking exchange of the electromagnetic face values of a 2D3V subdomain.  Returns the
vector of `MPI.Request` handles so the caller can overlap the transfer with interior work.
"""
function mpi_exchange_halos!(
        halo::HaloBuffer2D, partition::DomainPartition2D, comm::MPI.Comm;
        tag_base::Int = 100
    )
    requests = MPI.Request[]
    left, right, bottom, top = partition.neighbors
    if left >= 0
        push!(requests, MPI.Irecv!(halo.recv_left, comm; source = left, tag = tag_base + 2))
        push!(requests, MPI.Isend(halo.send_left, comm; dest = left, tag = tag_base + 1))
    end
    if right >= 0
        push!(requests, MPI.Irecv!(halo.recv_right, comm; source = right, tag = tag_base + 1))
        push!(requests, MPI.Isend(halo.send_right, comm; dest = right, tag = tag_base + 2))
    end
    if bottom >= 0
        push!(requests, MPI.Irecv!(halo.recv_bottom, comm; source = bottom, tag = tag_base + 4))
        push!(requests, MPI.Isend(halo.send_bottom, comm; dest = bottom, tag = tag_base + 3))
    end
    if top >= 0
        push!(requests, MPI.Irecv!(halo.recv_top, comm; source = top, tag = tag_base + 3))
        push!(requests, MPI.Isend(halo.send_top, comm; dest = top, tag = tag_base + 4))
    end
    return requests
end

"""
    mpi_waitall!(requests)

Wait for every pending non-blocking MPI request.
"""
mpi_waitall!(requests::Vector{MPI.Request}) = (MPI.Waitall!(requests); nothing)

end # module VlasovDGMPIExt
