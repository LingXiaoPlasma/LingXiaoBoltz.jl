module DistributedDomain

using ..TimerUtils: @_cpu_batch

export DomainPartition2D, create_domain_partition_2d,
    DomainPartition3D, create_domain_partition_3d,
    GhostExchange, create_ghost_exchange, pack_ghost_elements!, unpack_ghost_elements!,
    DistributedHaloExchange, halo_exchange!, mpi_ghost_exchange!,
    mpi_ghost_exchange_begin!, mpi_ghost_exchange_end!, global_reduce

# ===========================================================================
# Ghost-element exchange of the distribution function
#
# The DG face fluxes only need the *exterior trace*, i.e. the neighbour element's
# interior nodal value on the shared face.  Each rank therefore sends the plane
# `f[:, :, :, face_node, ...]` of the element touching the interface and copies the
# received plane straight into its own `f_bc_*` ghost buffer.  No averaging takes
# place: the ghost state is a genuine element interior trace, which keeps the
# upwind flux single-valued and the scheme conservative.
# ===========================================================================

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
    GhostExchange{A}

Host-staged ghost-element buffers for one phase-space pool.  `send[2a-1]`/`send[2a]`
hold the low/high interior trace planes of spatial axis `a` (1 = x, 2 = y, 3 = z) and
`recv` receives the neighbour planes.
"""
struct GhostExchange{A}
    dim::Int
    nbr::NTuple{6, Int}
    send::Vector{A}
    recv::Vector{A}
    # Blocks touching each face.  Only these carry exchange data; the interior blocks would
    # otherwise be copied into the buffers and shipped as zeros (4x wasted bandwidth on a
    # 4-element-deep decomposition).
    blocks::Vector{Vector{Int}}
end

"""Block indices whose spatial coordinate `ax` equals 1 (low) or the local maximum (high)."""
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
        lists[2ax - 1] = lo
        lists[2ax] = hi
    end
    return lists
end

"""
    create_ghost_exchange(pool; nbr=(-1, -1, -1, -1, -1, -1))

Allocate the ghost-element buffers for `pool` (1D3V, 2D3V or 3D3V).  `nbr` follows the
`(x-, x+, y-, y+, z-, z+)` ordering (or `(x-, x+, y-, y+)` for 2D3V); `-1` marks a face
that is not exchanged.
"""
function create_ghost_exchange(
        pool; nbr::Union{NTuple{4, Int}, NTuple{6, Int}} = (-1, -1, -1, -1, -1, -1)
    )
    nbr6 = nbr isa NTuple{4, Int} ? (nbr[1], nbr[2], nbr[3], nbr[4], -1, -1) : nbr
    f = pool.f
    dim = ndims(f) - 4
    1 <= dim <= 3 || throw(ArgumentError("unsupported pool rank $(ndims(f))"))
    Pv = size(f, 1)
    Px = size(f, 4)
    # The ghost plane keeps the three velocity-node dimensions, the `dim - 1` transverse
    # spatial node dimensions and the block index — the same layout as `f_bc_*`.  Only the
    # blocks touching a face are exchanged, so each buffer is sized by that count rather
    # than by every block in the pool.
    blocks = _face_block_lists(pool, dim)
    if dim == 3
        neigh_h = Array(pool.neighbors)
        changed = false
        for i in 1:6
            nbr6[i] >= 0 || continue
            dir = isodd(i) ? i + 1 : i - 1
            for (k, b) in enumerate(blocks[i])
                neigh_h[dir, b] = -Int32(k)
                changed = true
            end
        end
        changed && copyto!(pool.neighbors, neigh_h)
    elseif dim == 2
        # In 2D3V, kernels read `f_bc_*[..., b]` whenever `neighbors[dir, b] == 0`.
        # Clear any local periodic wrap on active MPI faces so the received ghost trace is used.
        neigh_h = Array(pool.neighbors)
        changed = false
        for i in 1:4
            nbr6[i] >= 0 || continue
            dir = isodd(i) ? i + 1 : i - 1
            for b in blocks[i]
                neigh_h[dir, b] = Int32(0)
                changed = true
            end
        end
        changed && copyto!(pool.neighbors, neigh_h)
    end
    face_dims = dim == 1 ? (Pv, Pv, Pv) :
        dim == 2 ? (Pv, Pv, Pv, Px) :
        (Pv, Pv, Pv, Px, Px)
    mk(nf) = zeros(eltype(f), face_dims..., nf)
    send = [mk(length(blocks[i])) for i in 1:(2 * dim)]
    recv = [mk(length(blocks[i])) for i in 1:(2 * dim)]
    return GhostExchange(dim, nbr6, send, recv, blocks)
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
        # ±y face: (Pv1, Pv2, Pv3, Px) slice is contiguous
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
        # ±x face: contiguous (Pv1, Pv2, Pv3) velocity fibers for each ay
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
        # ±z face: entire (Pv1, Pv2, Pv3, Px, Py) plane is contiguous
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
        # ±y face: for each az, (Pv1, Pv2, Pv3, Px) slice is contiguous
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
        # ±x face: for each (az, ay), (Pv1, Pv2, Pv3) velocity fiber is contiguous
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
    pack_ghost_elements!(ex, pool)

Copy the interior trace planes of `pool.f` into the send buffers for every active neighbor face
(`ex.nbr[i] >= 0`). On host `Array`s, uses threaded contiguous velocity-fiber kernels.
"""
function pack_ghost_elements!(ex::GhostExchange, pool)
    f = pool.f
    nf = ndims(f)
    for i in 1:(2 * ex.dim)
        (ex.nbr[i] >= 0 && !isempty(ex.blocks[i])) || continue
        ax = (i + 1) ÷ 2            # face i belongs to spatial axis ax
        pos = 3 + ax                # node index of axis ax inside f
        plane = isodd(i) ? 1 : size(f, pos)
        dest = ex.send[i]
        if f isa Array && dest isa Array
            if ex.dim == 3
                _pack_face_3d!(dest, f, ex.blocks[i], ax, plane)
            elseif ex.dim == 2
                _pack_face_2d!(dest, f, ex.blocks[i], ax, plane)
            else
                _pack_face_1d!(dest, f, ex.blocks[i], plane)
            end
        else
            nd = ndims(dest)
            for (k, b) in enumerate(ex.blocks[i])
                copyto!(selectdim(dest, nd, k), selectdim(selectdim(f, nf, b), pos, plane))
            end
        end
    end
    return nothing
end

@inline function _unpack_blocks_host!(
        dst::Array{FT}, src::Array{FT}, blocks::Vector{Int}, compact::Bool
    ) where {FT}
    nf = length(blocks)
    nf == 0 && return nothing
    n_elem_per_block = length(src) ÷ nf
    if compact
        # Compact 3D3V ghost buffers share the exact contiguous layout of `src` on 1:nf.
        @_cpu_batch for k in 1:nf
            off = (k - 1) * n_elem_per_block
            @inbounds @simd for idx in 1:n_elem_per_block
                dst[off + idx] = src[off + idx]
            end
        end
    else
        @_cpu_batch for k in 1:nf
            @inbounds b = blocks[k]
            src_off = (k - 1) * n_elem_per_block
            dst_off = (b - 1) * n_elem_per_block
            @inbounds @simd for idx in 1:n_elem_per_block
                dst[dst_off + idx] = src[src_off + idx]
            end
        end
    end
    return nothing
end

function _unpack_planes!(planes::Tuple, ex::GhostExchange, n_pool_blocks::Int)
    for i in 1:length(planes)
        (ex.nbr[i] >= 0 && !isempty(ex.blocks[i])) || continue
        dst = planes[i]
        src = ex.recv[i]
        nd_dst = ndims(dst)
        compact = size(dst, nd_dst) < n_pool_blocks || ex.dim == 3
        if dst isa Array && src isa Array
            _unpack_blocks_host!(dst, src, ex.blocks[i], compact)
        else
            nd_src = ndims(src)
            for (k, b) in enumerate(ex.blocks[i])
                dst_idx = compact ? k : b
                copyto!(selectdim(dst, nd_dst, dst_idx), selectdim(src, nd_src, k))
            end
        end
    end
    return nothing
end

"""
    unpack_ghost_elements!(pool, ex)

Write the received neighbour traces into the ghost planes of `pool`.  A face without a
neighbour (`nbr == -1`) keeps whatever the physical boundary conditions produced.
"""
function unpack_ghost_elements!(pool, ex::GhostExchange)
    n_pool_blocks = size(pool.f, ndims(pool.f))
    if ex.dim == 3
        _unpack_planes!(
            (
                pool.f_bc_x_left, pool.f_bc_x_right,
                pool.f_bc_y_left, pool.f_bc_y_right,
                pool.f_bc_z_left, pool.f_bc_z_right,
            ),
            ex, n_pool_blocks
        )
    elseif ex.dim == 2
        _unpack_planes!(
            (pool.f_bc_x_left, pool.f_bc_x_right, pool.f_bc_y_left, pool.f_bc_y_right),
            ex, n_pool_blocks
        )
    else
        _unpack_planes!((pool.f_bc_left, pool.f_bc_right), ex, n_pool_blocks)
    end
    return nothing
end

"""
    DistributedHaloExchange(partition, exchange, comm)

Callback handed to the time steppers.  `halo_exchange!` packs the ghost elements, runs the
non-blocking MPI exchange and unpacks the received traces; the MPI implementation lives in
`ext/LingXiaoDGMPIExt.jl`.
"""
struct DistributedHaloExchange{P, E, C, PL}
    partition::P
    exchange::E
    comm::C
    pool::PL
end

"""
    halo_exchange!(halo)

Apply one inter-rank ghost exchange.  `nothing` is a no-op, which keeps the serial path
bit-identical.
"""
@inline halo_exchange!(::Nothing) = nothing
@inline halo_exchange!(h::DistributedHaloExchange) =
    mpi_ghost_exchange!(h.exchange, h.pool, h.partition, h.comm)

"""
    mpi_ghost_exchange!(exchange, pool, partition, comm)

Interface function overloaded when `MPI.jl` is loaded: packs the ghost elements, launches
`MPI.Irecv!`/`MPI.Isend` for every active face, waits for completion and unpacks the
received traces into `pool`.
"""
function mpi_ghost_exchange! end

"""
    mpi_ghost_exchange_begin!(exchange, pool, partition, comm)

Interface function overloaded when `MPI.jl` is loaded: packs the ghost elements and posts
`MPI.Irecv!`/`MPI.Isend` for every active face, returning the pending requests **without
waiting**.  The caller performs interior work and then calls [`mpi_ghost_exchange_end!`](@ref),
which is where the transfer overlaps with computation.
"""
function mpi_ghost_exchange_begin! end

"""
    global_reduce(value, comm)

Reduce a scalar diagnostic (mass, momentum, energy) over all ranks.  With `comm === nothing`
the value is returned unchanged, so serial and distributed callers share one code path:

```julia
total_mass = global_reduce(compute_total_mass(sim.pool, ...), comm)
```

The MPI method lives in `ext/LingXiaoDGMPIExt.jl`; without MPI loaded only the `nothing`
method exists, which is exactly the serial behaviour.
"""
global_reduce(value::Real, ::Nothing) = value

# Vectors (momenta) reduce elementwise, so the scalar method is the only place that needs
# to know about the transport.
global_reduce(value::AbstractArray, comm) = map(v -> global_reduce(v, comm), value)

"""
    mpi_ghost_exchange_end!(exchange, pool, comm, requests)

Interface function overloaded when `MPI.jl` is loaded: waits for the posted requests and
unpacks the received traces into the ghost planes.
"""
function mpi_ghost_exchange_end! end

end # module DistributedDomain
