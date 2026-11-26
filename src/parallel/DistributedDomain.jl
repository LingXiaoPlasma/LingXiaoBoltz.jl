module DistributedDomain

using LingXiaoCompute.DistributedDomain:
    DistributedHaloExchange,
    DomainPartition2D,
    DomainPartition3D,
    ElementGhostExchange,
    create_domain_partition_2d,
    create_domain_partition_3d,
    create_ghost_exchange,
    global_reduce,
    halo_exchange!,
    mpi_ghost_exchange!,
    mpi_ghost_exchange_begin!,
    mpi_ghost_exchange_end!,
    pack_ghost_elements!,
    unpack_ghost_elements!

"""
    GhostExchange

Alias for [`LingXiaoCompute.DistributedDomain.ElementGhostExchange`](@ref) representing
ghost-element boundary face exchange buffers for DG Vlasov blocks.
"""
const GhostExchange = ElementGhostExchange

export DomainPartition2D,
    create_domain_partition_2d,
    DomainPartition3D,
    create_domain_partition_3d,
    GhostExchange,
    create_ghost_exchange,
    pack_ghost_elements!,
    unpack_ghost_elements!,
    DistributedHaloExchange,
    halo_exchange!,
    mpi_ghost_exchange!,
    mpi_ghost_exchange_begin!,
    mpi_ghost_exchange_end!,
    global_reduce

end # module DistributedDomain
