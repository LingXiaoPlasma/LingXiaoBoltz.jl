module BackendServices

using KernelAbstractions
using ..Grids: PhaseSpacePool
using LingXiaoBase:
    device_kind,
    device_workspace,
    pinned_buffer,
    stage_to_host!,
    sync_backend

export device_workspace, pinned_buffer, stage_to_host!, sync_backend, device_kind

@inline _sync_cpu_ka!(::KernelAbstractions.CPU) = KernelAbstractions.synchronize(KernelAbstractions.CPU())
@inline _sync_cpu_ka!(backend) = nothing

mutable struct _DeviceTopologyEntry
    csr_n_active::Int
    csr_epoch::Int
    csr_ncells::NTuple{3, Int}
    csr_offsets::Any
    csr_blocks::Any
    ext_n_active::Int
    ext_epoch::Int
    ext_ncells::NTuple{3, Int}
    ext_nv::NTuple{3, Int}
end

const _TOPOLOGY_LOCK = ReentrantLock()
const _TOPOLOGY_EPOCHS = WeakKeyDict{Any, Int}()
const _TOPOLOGY_CACHE = WeakKeyDict{Any, _DeviceTopologyEntry}()

@inline _pool_cache_key(pool::PhaseSpacePool) = getfield(pool, :f_bc)

"""
    invalidate_device_topology!(pool::PhaseSpacePool)

Invalidate cached GPU spatial-cell CSR and block-extent metadata for `pool`.
"""
function invalidate_device_topology!(pool::PhaseSpacePool)
    key = _pool_cache_key(pool)
    lock(_TOPOLOGY_LOCK) do
        _TOPOLOGY_EPOCHS[key] = get(_TOPOLOGY_EPOCHS, key, 0) + 1
    end
    return nothing
end

@inline function _linear_cell_idx(coords_h::Matrix{Int32}, b::Int, ::NTuple{1, Int})
    return Int(coords_h[1, b])
end
@inline function _linear_cell_idx(coords_h::Matrix{Int32}, b::Int, nc::NTuple{2, Int})
    ix = Int(coords_h[1, b])
    iy = Int(coords_h[2, b])
    (ix < 1 || iy < 1) && return 0
    return ix + nc[1] * (iy - 1)
end
@inline function _linear_cell_idx(coords_h::Matrix{Int32}, b::Int, nc::NTuple{3, Int})
    ix = Int(coords_h[1, b])
    iy = Int(coords_h[2, b])
    iz = Int(coords_h[3, b])
    (ix < 1 || iy < 1 || iz < 1) && return 0
    return ix + nc[1] * ((iy - 1) + nc[2] * (iz - 1))
end

function _compute_coords_extents(coords_h::Matrix{Int32}, n_use::Int, ::Val{ND}) where {ND}
    nc1 = 0; nc2 = ND >= 2 ? 0 : 1; nc3 = ND >= 3 ? 0 : 1
    nvx = 0; nvy = 0; nvz = 0
    @inbounds for b in 1:n_use
        ix = Int(coords_h[1, b])
        ix == 0 && continue
        nc1 = max(nc1, ix)
        if ND >= 2
            nc2 = max(nc2, Int(coords_h[2, b]))
        end
        if ND >= 3
            nc3 = max(nc3, Int(coords_h[3, b]))
        end
        nvx = max(nvx, Int(coords_h[ND + 1, b]))
        nvy = max(nvy, Int(coords_h[ND + 2, b]))
        nvz = max(nvz, Int(coords_h[ND + 3, b]))
    end
    return (max(nc1, 1), max(nc2, 1), max(nc3, 1)), (max(nvx, 1), max(nvy, 1), max(nvz, 1))
end

"""
    device_block_extents(pool::PhaseSpacePool{ND}, n_active::Int, ::Val{ND}) -> (ncells, nv)

Return cached spatial and velocity block grid extents `(ncells::NTuple{ND, Int}, nv::NTuple{3, Int})`
for `pool`, performing at most one D2H read per topology epoch. Pass `n_active <= 0` when
calling from paths without a block count (reuses active extents if already cached for the current epoch).
"""
function device_block_extents(pool::PhaseSpacePool{ND}, n_active::Int, ::Val{ND}) where {ND}
    key = _pool_cache_key(pool)
    return lock(_TOPOLOGY_LOCK) do
        epoch = get(_TOPOLOGY_EPOCHS, key, 0)
        entry = get(_TOPOLOGY_CACHE, key, nothing)
        req_n = n_active > 0 ? n_active : size(pool.block_coords, 2)
        if entry !== nothing && entry.ext_epoch == epoch &&
                (entry.ext_n_active == req_n || (n_active <= 0 && entry.ext_n_active > 0))
            enc = entry.ext_ncells
            return ntuple(d -> enc[d], Val(ND)), entry.ext_nv
        end
        coords_h = Matrix{Int32}(undef, ND + 3, req_n)
        if req_n > 0
            copyto!(coords_h, 1, pool.block_coords, 1, (ND + 3) * req_n)
        end
        nc3, nv3 = _compute_coords_extents(coords_h, req_n, Val(ND))
        if entry === nothing
            _TOPOLOGY_CACHE[key] = _DeviceTopologyEntry(-1, -1, (0, 0, 0), nothing, nothing, req_n, epoch, nc3, nv3)
        else
            entry.ext_n_active = req_n
            entry.ext_epoch = epoch
            entry.ext_ncells = nc3
            entry.ext_nv = nv3
        end
        return ntuple(d -> nc3[d], Val(ND)), nv3
    end
end

"""
    device_spatial_csr(pool::PhaseSpacePool{ND}, n_active::Int, ncells::NTuple{ND, Int})

Return `(offsets_d, blocks_d, nv)` mapping each spatial cell `1:prod(ncells)` to active
block IDs in `1:n_active` on `pool`'s device backend. Zero D2H transfers in steady state.
"""
function device_spatial_csr(
        pool::PhaseSpacePool{ND},
        n_active::Int,
        ncells::NTuple{ND, Int}
    ) where {ND}
    key = _pool_cache_key(pool)
    nc_pad = ntuple(d -> d <= ND ? Int(ncells[d]) : 1, Val(3))
    return lock(_TOPOLOGY_LOCK) do
        epoch = get(_TOPOLOGY_EPOCHS, key, 0)
        entry = get(_TOPOLOGY_CACHE, key, nothing)
        if entry !== nothing && entry.csr_epoch == epoch &&
                entry.csr_n_active == n_active && entry.csr_ncells == nc_pad &&
                entry.csr_offsets !== nothing && entry.csr_blocks !== nothing
            if pool.block_coords isa Matrix{Int32}
                return (entry.csr_offsets::Vector{Int32}, entry.csr_blocks::Vector{Int32}, entry.ext_nv)
            end
            return (entry.csr_offsets, entry.csr_blocks, entry.ext_nv)
        end

        n_cells = prod(ncells)
        offsets_h = fill(Int32(1), n_cells + 1)
        blocks_h = Vector{Int32}(undef, n_active)
        nv3 = (1, 1, 1)
        nc3_est = nc_pad
        n_filled = 0

        if n_active > 0
            coords_h = Matrix{Int32}(undef, ND + 3, n_active)
            copyto!(coords_h, 1, pool.block_coords, 1, (ND + 3) * n_active)
            nc3_est, nv3 = _compute_coords_extents(coords_h, n_active, Val(ND))
            counts = zeros(Int32, n_cells)
            @inbounds for b in 1:n_active
                cell = _linear_cell_idx(coords_h, b, ncells)
                if 1 <= cell <= n_cells
                    counts[cell] += Int32(1)
                end
            end
            @inbounds begin
                offsets_h[1] = Int32(1)
                for c in 1:n_cells
                    offsets_h[c + 1] = offsets_h[c] + counts[c]
                end
                n_filled = Int(offsets_h[n_cells + 1] - Int32(1))
                fill!(counts, Int32(0))
                for b in 1:n_active
                    cell = _linear_cell_idx(coords_h, b, ncells)
                    if 1 <= cell <= n_cells
                        pos = offsets_h[cell] + counts[cell]
                        blocks_h[pos] = Int32(b)
                        counts[cell] += Int32(1)
                    end
                end
            end
        end

        offsets_d = similar(pool.block_coords, Int32, n_cells + 1)
        copyto!(offsets_d, offsets_h)
        blocks_d = similar(pool.block_coords, Int32, n_filled)
        if n_filled > 0
            copyto!(blocks_d, 1, blocks_h, 1, n_filled)
        end

        if entry === nothing
            _TOPOLOGY_CACHE[key] = _DeviceTopologyEntry(n_active, epoch, nc_pad, offsets_d, blocks_d, n_active, epoch, nc3_est, nv3)
        else
            entry.csr_n_active = n_active
            entry.csr_epoch = epoch
            entry.csr_ncells = nc_pad
            entry.csr_offsets = offsets_d
            entry.csr_blocks = blocks_d
            if n_active > 0
                entry.ext_n_active = n_active
                entry.ext_epoch = epoch
                entry.ext_ncells = nc3_est
                entry.ext_nv = nv3
            end
        end
        return offsets_d, blocks_d, nv3
    end
end

end # module BackendServices
