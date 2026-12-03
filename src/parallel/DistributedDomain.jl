module DistributedDomain

using KernelAbstractions
using LingXiaoBase: global_reduce, mpi_has_cuda, bind_local_gpu!, _validate_gpu_aware_arg
using ..Grids: ensure_bc_capacity!
using ..KernelsVlasovCPU: _use_native_cpu
using ..TimerUtils: @_cpu_batch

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
    global_reduce,
    bind_local_gpu!

"""
    DomainPartition2D

Static Cartesian decomposition of a 2D spatial domain over `Px * Py` ranks.
`neighbors` is ordered `(x-, x+, y-, y+)`, with `-1` marking a physical face.
"""
struct DomainPartition2D
    rank::Int
    n_ranks::Int
    Px::Int
    Py::Int
    ix_range::UnitRange{Int}
    iy_range::UnitRange{Int}
    neighbors::NTuple{4, Int}
end

"""
    create_domain_partition_2d(rank, Px, Py, Nx, Ny; periodic_x=true, periodic_y=true)

Even static decomposition of an `Nx × Ny` element grid over `rank` of `Px × Py`.
"""
function create_domain_partition_2d(
        rank::Int, Px::Int, Py::Int, Nx::Int, Ny::Int;
        periodic_x::Bool = true, periodic_y::Bool = true
    )
    n_ranks = Px * Py
    rx = rank % Px
    ry = rank ÷ Px

    cx = max(1, Nx ÷ Px)
    cy = max(1, Ny ÷ Py)

    ix_start = rx * cx + 1
    ix_end = (rx == Px - 1) ? Nx : (rx + 1) * cx
    iy_start = ry * cy + 1
    iy_end = (ry == Py - 1) ? Ny : (ry + 1) * cy

    xm = rx == 0 ? (periodic_x ? Px - 1 : -1) : rx - 1
    xp = rx == Px - 1 ? (periodic_x ? 0 : -1) : rx + 1
    ym = ry == 0 ? (periodic_y ? Py - 1 : -1) : ry - 1
    yp = ry == Py - 1 ? (periodic_y ? 0 : -1) : ry + 1

    rank_of(rx_, ry_) = rx_ + Px * ry_
    neighbors = (
        xm < 0 ? -1 : rank_of(xm, ry),
        xp < 0 ? -1 : rank_of(xp, ry),
        ym < 0 ? -1 : rank_of(rx, ym),
        yp < 0 ? -1 : rank_of(rx, yp),
    )
    return DomainPartition2D(
        rank, n_ranks, Px, Py,
        ix_start:ix_end, iy_start:iy_end,
        neighbors
    )
end

"""
    DomainPartition3D

Static Cartesian decomposition of a 3D spatial domain over `Px * Py * Pz` ranks.
`neighbors` is ordered `(x-, x+, y-, y+, z-, z+)`, with `-1` marking a physical face.
"""
struct DomainPartition3D
    rank::Int
    n_ranks::Int
    Px::Int
    Py::Int
    Pz::Int
    ix_range::UnitRange{Int}
    iy_range::UnitRange{Int}
    iz_range::UnitRange{Int}
    neighbors::NTuple{6, Int}
end

"""
    create_domain_partition_3d(rank, Px, Py, Pz, Nx, Ny, Nz; periodic_x=true, periodic_y=true, periodic_z=true)

Even static decomposition of an `Nx × Ny × Nz` element grid over `rank` of `Px × Py × Pz`.
"""
function create_domain_partition_3d(
        rank::Int, Px::Int, Py::Int, Pz::Int, Nx::Int, Ny::Int, Nz::Int;
        periodic_x::Bool = true, periodic_y::Bool = true, periodic_z::Bool = true
    )
    n_ranks = Px * Py * Pz
    rx = rank % Px
    ry = (rank ÷ Px) % Py
    rz = rank ÷ (Px * Py)

    cx = max(1, Nx ÷ Px)
    cy = max(1, Ny ÷ Py)
    cz = max(1, Nz ÷ Pz)

    ix_start = rx * cx + 1
    ix_end = (rx == Px - 1) ? Nx : (rx + 1) * cx
    iy_start = ry * cy + 1
    iy_end = (ry == Py - 1) ? Ny : (ry + 1) * cy
    iz_start = rz * cz + 1
    iz_end = (rz == Pz - 1) ? Nz : (rz + 1) * cz

    xm = rx == 0 ? (periodic_x ? Px - 1 : -1) : rx - 1
    xp = rx == Px - 1 ? (periodic_x ? 0 : -1) : rx + 1
    ym = ry == 0 ? (periodic_y ? Py - 1 : -1) : ry - 1
    yp = ry == Py - 1 ? (periodic_y ? 0 : -1) : ry + 1
    zm = rz == 0 ? (periodic_z ? Pz - 1 : -1) : rz - 1
    zp = rz == Pz - 1 ? (periodic_z ? 0 : -1) : rz + 1

    rank_of(rx_, ry_, rz_) = rx_ + Px * ry_ + Px * Py * rz_
    neighbors = (
        xm < 0 ? -1 : rank_of(xm, ry, rz),
        xp < 0 ? -1 : rank_of(xp, ry, rz),
        ym < 0 ? -1 : rank_of(rx, ym, rz),
        yp < 0 ? -1 : rank_of(rx, yp, rz),
        zm < 0 ? -1 : rank_of(rx, ry, zm),
        zp < 0 ? -1 : rank_of(rx, ry, zp),
    )
    return DomainPartition3D(
        rank, n_ranks, Px, Py, Pz,
        ix_start:ix_end, iy_start:iy_end, iz_start:iz_end,
        neighbors
    )
end

"""
    GhostExchange{A, DA, DB}

Host- or device-staged ghost-element trace exchange buffers for DG Vlasov phase-space pools.
`send[2a-1]`/`send[2a]` hold the low/high interior trace planes of spatial axis `a`
(`1 = x`, `2 = y`, `3 = z`) and `recv` receives the neighbour planes. On GPU pools,
`dev_send`/`dev_recv` and `dev_blocks` stage coalesced device pack/unpack transfers.
"""
struct GhostExchange{A, DA, DB}
    dim::Int
    nbr::NTuple{6, Int}
    send::Vector{A}
    recv::Vector{A}
    blocks::Vector{Vector{Int}}
    dev_send::DA
    dev_recv::DA
    dev_blocks::DB
    gpu_aware_mpi::Union{Bool, Symbol}
end

function GhostExchange(
        dim::Int,
        nbr::NTuple{6, Int},
        send::Vector{A},
        recv::Vector{A},
        blocks::Vector{Vector{Int}}
    ) where {A}
    return GhostExchange{A, Nothing, Nothing}(
        dim, nbr, send, recv, blocks, nothing, nothing, nothing, false
    )
end

@kernel function _pack_ghost_face_ka!(
        dest, @Const(f), @Const(dev_blocks),
        inner::Int, p_ax::Int, outer::Int, n_face::Int, plane::Int
    )
    idx, k = @index(Global, NTuple)
    @inbounds begin
        b = Int(dev_blocks[k])
        idx0 = idx - 1
        i_in = idx0 % inner
        i_out = idx0 ÷ inner
        src_lin = 1 + i_in + inner * ((plane - 1) + p_ax * (i_out + outer * (b - 1)))
        dst_lin = idx + n_face * (k - 1)
        dest[dst_lin] = f[src_lin]
    end
end

@kernel function _unpack_ghost_face_ka!(dst, @Const(src))
    i = @index(Global, Linear)
    @inbounds dst[i] = src[i]
end

function _face_block_lists(pool, dim::Int)
    coords = Array(pool.block_coords)
    nact = size(coords, 2)
    lists = Vector{Vector{Int}}(undef, 2 * dim)
    for ax in 1:dim
        nmax = 0
        for b in 1:nact
            nmax = max(nmax, Int(coords[ax, b]))
        end
        lo = Int[]
        hi = Int[]
        for b in 1:nact
            c = Int(coords[ax, b])
            c == 1 && push!(lo, b)
            c == nmax && push!(hi, b)
        end
        lists[2 * ax - 1] = lo
        lists[2 * ax] = hi
    end
    return lists
end

"""
    create_ghost_exchange(pool; nbr = (-1, -1, -1, -1, -1, -1), gpu_aware_mpi = false) -> GhostExchange

Allocate ghost-element trace buffers for a DG phase-space `pool` (1D3V, 2D3V, or 3D3V).
`nbr` follows `(x-, x+, y-, y+, z-, z+)` (or `(x-, x+, y-, y+)` for 2D3V); `-1` marks an
unexchanged boundary face. On device pools, `gpu_aware_mpi` (`false`, `true`, or `:auto`)
selects whether MPI receives/sends directly from device staging buffers.
"""
function create_ghost_exchange(
        pool;
        nbr::Union{NTuple{4, Int}, NTuple{6, Int}} = (-1, -1, -1, -1, -1, -1),
        gpu_aware_mpi::Union{Bool, Symbol} = false
    )
    _validate_gpu_aware_arg(gpu_aware_mpi)
    nbr6 = nbr isa NTuple{4, Int} ? (nbr[1], nbr[2], nbr[3], nbr[4], -1, -1) : nbr
    f = pool.f
    dim = ndims(f) - 4
    1 <= dim <= 3 || throw(ArgumentError("unsupported pool rank $(ndims(f))"))
    Pv = size(f, 1)
    Px = size(f, 4)
    blocks = _face_block_lists(pool, dim)
    req = ntuple(i -> nbr6[i] >= 0 ? max(1, length(blocks[i])) : 1, Val(2 * dim))
    ensure_bc_capacity!(pool, req)
    neigh_h = Array(pool.neighbors)
    changed = false
    for i in 1:(2 * dim)
        nbr6[i] >= 0 || continue
        dir = isodd(i) ? i + 1 : i - 1
        for (k, b) in enumerate(blocks[i])
            neigh_h[dir, b] = -Int32(k)
            changed = true
        end
    end
    changed && copyto!(pool.neighbors, neigh_h)
    face_dims = dim == 1 ? (Pv, Pv, Pv) :
        dim == 2 ? (Pv, Pv, Pv, Px) :
        (Pv, Pv, Pv, Px, Px)
    FT = eltype(f)
    mk_host(nf) = zeros(FT, face_dims..., nf)
    host_unused = gpu_aware_mpi === true && !_use_native_cpu(f)
    send = [mk_host(host_unused ? 0 : length(blocks[i])) for i in 1:(2 * dim)]
    recv = [mk_host(host_unused ? 0 : length(blocks[i])) for i in 1:(2 * dim)]
    if _use_native_cpu(f)
        return GhostExchange(dim, nbr6, send, recv, blocks, nothing, nothing, nothing, false)
    end
    be = get_backend(f)
    dev_send = [KernelAbstractions.zeros(be, FT, face_dims..., length(blocks[i])) for i in 1:(2 * dim)]
    dev_recv = [KernelAbstractions.zeros(be, FT, face_dims..., length(blocks[i])) for i in 1:(2 * dim)]
    dev_blocks = map(blocks) do blks
        d = similar(pool.block_coords, Int32, length(blks))
        if !isempty(blks)
            copyto!(d, Int32.(blks))
        end
        d
    end
    return GhostExchange(dim, nbr6, send, recv, blocks, dev_send, dev_recv, dev_blocks, gpu_aware_mpi)
end

@inline function _pack_face_1d!(
        dest::Array{FT, 4}, f::Array{FT, 5}, blocks::Vector{Int}, plane::Int
    ) where {FT}
    nf = length(blocks)
    Pv1, Pv2, Pv3 = size(f, 1), size(f, 2), size(f, 3)
    n_vel = Pv1 * Pv2 * Pv3
    @_cpu_batch for k in 1:nf
        @inbounds b = blocks[k]
        src_off = ((b - 1) * size(f, 4) + (plane - 1)) * n_vel
        dst_off = (k - 1) * n_vel
        @inbounds @simd for idx in 1:n_vel
            dest[dst_off + idx] = f[src_off + idx]
        end
    end
    return nothing
end

@inline function _pack_face_2d!(
        dest::Array{FT, 5}, f::Array{FT, 6}, blocks::Vector{Int}, ax::Int, plane::Int
    ) where {FT}
    nf = length(blocks)
    Pv1, Pv2, Pv3, Px, Py = size(f, 1), size(f, 2), size(f, 3), size(f, 4), size(f, 5)
    n_vel = Pv1 * Pv2 * Pv3
    if ax == 2
        n_slice = n_vel * Px
        stride_b = n_slice * Py
        @_cpu_batch for k in 1:nf
            @inbounds b = blocks[k]
            src_off = (b - 1) * stride_b + (plane - 1) * n_slice
            dst_off = (k - 1) * n_slice
            @inbounds @simd for idx in 1:n_slice
                dest[dst_off + idx] = f[src_off + idx]
            end
        end
    else
        stride_y = n_vel * Px
        stride_b = stride_y * Py
        @_cpu_batch for k in 1:nf
            @inbounds b = blocks[k]
            base_src = (b - 1) * stride_b + (plane - 1) * n_vel
            base_dst = (k - 1) * n_vel * Py
            for ay in 0:(Py - 1)
                so = base_src + ay * stride_y
                doff = base_dst + ay * n_vel
                @inbounds @simd for idx in 1:n_vel
                    dest[doff + idx] = f[so + idx]
                end
            end
        end
    end
    return nothing
end

@inline function _pack_face_3d!(
        dest::Array{FT, 6}, f::Array{FT, 7}, blocks::Vector{Int}, ax::Int, plane::Int
    ) where {FT}
    nf = length(blocks)
    Pv1, Pv2, Pv3, Px, Py, Pz = size(f, 1), size(f, 2), size(f, 3), size(f, 4), size(f, 5), size(f, 6)
    n_vel = Pv1 * Pv2 * Pv3
    if ax == 3
        n_plane = n_vel * Px * Py
        stride_b = n_plane * Pz
        @_cpu_batch for k in 1:nf
            @inbounds b = blocks[k]
            src_off = (b - 1) * stride_b + (plane - 1) * n_plane
            dst_off = (k - 1) * n_plane
            @inbounds @simd for idx in 1:n_plane
                dest[dst_off + idx] = f[src_off + idx]
            end
        end
    elseif ax == 2
        n_x = n_vel * Px
        stride_z = n_x * Py
        stride_b = stride_z * Pz
        dst_stride_b = n_x * Pz
        @_cpu_batch for k in 1:nf
            @inbounds b = blocks[k]
            base_src = (b - 1) * stride_b + (plane - 1) * n_x
            base_dst = (k - 1) * dst_stride_b
            for az in 0:(Pz - 1)
                so = base_src + az * stride_z
                doff = base_dst + az * n_x
                @inbounds @simd for idx in 1:n_x
                    dest[doff + idx] = f[so + idx]
                end
            end
        end
    else
        stride_y = n_vel * Px
        stride_z = stride_y * Py
        stride_b = stride_z * Pz
        dst_stride_b = n_vel * Py * Pz
        @_cpu_batch for k in 1:nf
            @inbounds b = blocks[k]
            base_src = (b - 1) * stride_b + (plane - 1) * n_vel
            base_dst = (k - 1) * dst_stride_b
            doff = base_dst
            for az in 0:(Pz - 1)
                so_z = base_src + az * stride_z
                for ay in 0:(Py - 1)
                    so = so_z + ay * stride_y
                    @inbounds @simd for idx in 1:n_vel
                        dest[doff + idx] = f[so + idx]
                    end
                    doff += n_vel
                end
            end
        end
    end
    return nothing
end

"""
    pack_ghost_elements!(ex::GhostExchange, pool)

Copy the interior trace planes of `pool.f` into the send buffers for every active neighbor
face (`ex.nbr[i] >= 0`).
"""
function pack_ghost_elements!(ex::GhostExchange, pool; direct_gpu::Bool = ex.gpu_aware_mpi === true)
    f = pool.f
    nf = ndims(f)
    if _use_native_cpu(f)
        for i in 1:(2 * ex.dim)
            (ex.nbr[i] >= 0 && !isempty(ex.blocks[i])) || continue
            ax = (i + 1) ÷ 2
            pos = 3 + ax
            plane = isodd(i) ? 1 : size(f, pos)
            dest = ex.send[i]
            if ex.dim == 3
                _pack_face_3d!(dest, f, ex.blocks[i], ax, plane)
            elseif ex.dim == 2
                _pack_face_2d!(dest, f, ex.blocks[i], ax, plane)
            else
                _pack_face_1d!(dest, f, ex.blocks[i], plane)
            end
        end
        return nothing
    end

    be = get_backend(f)
    kern = _pack_ghost_face_ka!(be)
    n_vel = size(f, 1) * size(f, 2) * size(f, 3)
    for i in 1:(2 * ex.dim)
        (ex.nbr[i] >= 0 && !isempty(ex.blocks[i])) || continue
        ax = (i + 1) ÷ 2
        pos = 3 + ax
        p_ax = size(f, pos)
        plane = isodd(i) ? 1 : p_ax
        inner = n_vel
        for d in 1:(ax - 1)
            inner *= size(f, 3 + d)
        end
        outer = 1
        for d in (ax + 1):ex.dim
            outer *= size(f, 3 + d)
        end
        n_face = inner * outer
        n_blk = length(ex.blocks[i])
        kern(
            ex.dev_send[i], f, ex.dev_blocks[i], inner, p_ax, outer, n_face, plane;
            ndrange = (n_face, n_blk)
        )
    end
    if direct_gpu
        KernelAbstractions.synchronize(be)
    else
        for i in 1:(2 * ex.dim)
            (ex.nbr[i] >= 0 && !isempty(ex.blocks[i])) || continue
            copyto!(ex.send[i], ex.dev_send[i])
        end
    end
    return nothing
end

@inline function _unpack_blocks_host!(
        dst::Array{FT}, src::Array{FT}, blocks::Vector{Int}
    ) where {FT}
    nf = length(blocks)
    nf == 0 && return nothing
    n_elem_per_block = length(src) ÷ nf
    @_cpu_batch for k in 1:nf
        off = (k - 1) * n_elem_per_block
        @inbounds @simd for idx in 1:n_elem_per_block
            dst[off + idx] = src[off + idx]
        end
    end
    return nothing
end

function _unpack_planes!(planes::Tuple, ex::GhostExchange; direct_gpu::Bool = ex.gpu_aware_mpi === true)
    native = _use_native_cpu(planes[1])
    if native
        for i in 1:length(planes)
            (ex.nbr[i] >= 0 && !isempty(ex.blocks[i])) || continue
            _unpack_blocks_host!(planes[i], ex.recv[i], ex.blocks[i])
        end
        return nothing
    end
    be = get_backend(planes[1])
    kern = _unpack_ghost_face_ka!(be)
    for i in 1:length(planes)
        (ex.nbr[i] >= 0 && !isempty(ex.blocks[i])) || continue
        src_dev = ex.dev_recv[i]
        if !direct_gpu
            copyto!(src_dev, ex.recv[i])
        end
        kern(planes[i], src_dev; ndrange = length(src_dev))
    end
    return nothing
end

"""
    unpack_ghost_elements!(pool, ex::GhostExchange)

Write received neighbour traces into the `f_bc_*` ghost planes of `pool`.
"""
function unpack_ghost_elements!(pool, ex::GhostExchange; direct_gpu::Bool = ex.gpu_aware_mpi === true)
    if ex.dim == 3
        _unpack_planes!(
            (
                pool.f_bc_x_left, pool.f_bc_x_right,
                pool.f_bc_y_left, pool.f_bc_y_right,
                pool.f_bc_z_left, pool.f_bc_z_right,
            ),
            ex;
            direct_gpu = direct_gpu,
        )
    elseif ex.dim == 2
        _unpack_planes!(
            (pool.f_bc_x_left, pool.f_bc_x_right, pool.f_bc_y_left, pool.f_bc_y_right),
            ex;
            direct_gpu = direct_gpu,
        )
    else
        _unpack_planes!((pool.f_bc_left, pool.f_bc_right), ex; direct_gpu = direct_gpu)
    end
    return nothing
end

"""
    DistributedHaloExchange(partition, exchange, comm, pool)

Callback bundle holding a [`GhostExchange`](@ref), partition, communicator, and pool.
"""
struct DistributedHaloExchange{P, E, C, PL}
    partition::P
    exchange::E
    comm::C
    pool::PL
end

"""
    halo_exchange!(halo)

Apply one inter-rank ghost exchange (`nothing` is a zero-cost no-op).
"""
@inline halo_exchange!(::Nothing) = nothing
@inline halo_exchange!(h::DistributedHaloExchange) =
    mpi_ghost_exchange!(h.exchange, h.pool, h.partition, h.comm)

"""
    mpi_ghost_exchange!(exchange::GhostExchange, pool, partition, comm; tag_base=300)

Pack ghost traces, perform non-blocking rank-to-rank exchange over `comm`, and unpack into `pool`.
"""
function mpi_ghost_exchange! end

"""
    mpi_ghost_exchange_begin!(exchange::GhostExchange, pool, partition, comm; tag_base=300)

Pack ghost traces and launch non-blocking receives/sends, returning waitable handles.
"""
function mpi_ghost_exchange_begin! end

"""
    mpi_ghost_exchange_end!(exchange::GhostExchange, pool, comm, requests)

Wait for pending [`mpi_ghost_exchange_begin!`](@ref) handles and unpack received traces.
"""
function mpi_ghost_exchange_end! end

end # module DistributedDomain
