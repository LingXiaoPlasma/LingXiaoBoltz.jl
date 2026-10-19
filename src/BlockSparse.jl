module BlockSparse

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids

export create_sparse_grid_1d3v,
    activate_halo_blocks!,
    prune_empty_blocks!,
    reorder_and_compact_blocks!,
    get_active_block_ratio

"""
    create_sparse_grid_1d3v(backend; Nx, Nv, x_bounds, v_bounds, max_blocks, initial_blocks, FT=Float32, FTF=Float64, Bx=1.0, qm=1.0, periodic_x=true)

Create a dynamically adaptive block-sparse 1D3V phase-space grid.
Allocates a memory pool with capacity `max_blocks`, and initializes only `initial_blocks`.
"""
function create_sparse_grid_1d3v(
        backend;
        Nx::Int,
        Nv::Union{Int, NTuple{3, Int}},
        x_bounds::Tuple{Real, Real},
        v_bounds::Union{Tuple{Real, Real}, NTuple{3, Tuple{Real, Real}}},
        max_blocks::Int,
        initial_blocks::Vector{NTuple{4, Int}} = NTuple{4, Int}[],
        FT::Type{<:AbstractFloat} = Float32,
        FTF::Type{<:AbstractFloat} = Float64,
        Bx::Real = 1.0,
        qm::Real = 1.0,
        periodic_x::Bool = true,
        low_storage::Bool = false
    )
    nvx, nvy, nvz = Nv isa Int ? (Nv, Nv, Nv) : Nv
    vb = v_bounds isa Tuple{Real, Real} ? (v_bounds, v_bounds, v_bounds) : v_bounds

    xmin, xmax = FT(x_bounds[1]), FT(x_bounds[2])
    dx = (xmax - xmin) / Nx
    dx_inv = inv(dx)

    vmin = SVector{3, FT}(FT(vb[1][1]), FT(vb[2][1]), FT(vb[3][1]))
    vmax = SVector{3, FT}(FT(vb[1][2]), FT(vb[2][2]), FT(vb[3][2]))
    dv = SVector{3, FT}((vmax[1] - vmin[1]) / nvx, (vmax[2] - vmin[2]) / nvy, (vmax[3] - vmin[3]) / nvz)
    dv_inv = SVector{3, FT}(inv(dv[1]), inv(dv[2]), inv(dv[3]))

    grid = PhaseGrid1D3V{FT}(xmin, dx, dx_inv, vmin, dv, dv_inv, FT(qm), FT(Bx))

    f = KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, max_blocks)
    f0 = KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, max_blocks)
    rhs = low_storage ? KernelAbstractions.zeros(backend, FT, 0, 0, 0, 0, 0) :
        KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, max_blocks)


    f_bc_left = KernelAbstractions.zeros(backend, FT, 4, 4, 4, max_blocks)
    f_bc_right = KernelAbstractions.zeros(backend, FT, 4, 4, 4, max_blocks)

    block_coords = KernelAbstractions.zeros(backend, Int32, 4, max_blocks)
    neighbors = KernelAbstractions.zeros(backend, Int32, 8, max_blocks)

    pool = PhaseSpacePool1D3V(f, f0, rhs, block_coords, neighbors, f_bc_left, f_bc_right)
    fields = allocate_fields_1d(backend, Nx; FTF = FTF, Bx = Bx)

    n_active = length(initial_blocks)
    @assert n_active <= max_blocks "Initial active blocks ($n_active) exceed max_blocks ($max_blocks)"

    free_list = KernelAbstractions.zeros(backend, Int32, max_blocks - n_active)
    manager = BlockManager(n_active, max_blocks, free_list)

    if n_active > 0
        # Sort initial blocks by (ix, ivx, ivy, ivz)
        sorted_init = sort(initial_blocks, by = b -> (b[1], b[2], b[3], b[4]))
        for (i, b_coord) in enumerate(sorted_init)
            pool.block_coords[:, i] .= Int32.(b_coord)
        end
        reorder_and_compact_blocks!(pool, manager, (nvx, nvy, nvz); periodic_x = periodic_x)
    end

    return grid, pool, fields, manager
end

"""
    reorder_and_compact_blocks!(pool, mgr, Nv; periodic_x=true, keep_indices=nothing)

Compact active blocks to contiguous range `1:mgr.n_active`, sort by spatial cell `ix`
to satisfy the memory ordering invariant (§5.3), and rebuild the 8-direction neighbor table.
"""
function reorder_and_compact_blocks!(
        pool::PhaseSpacePool1D3V,
        mgr::BlockManager,
        Nv::NTuple{3, Int};
        periodic_x::Bool = true,
        keep_indices::Union{Nothing, Vector{Int}} = nothing
    )
    nvx, nvy, nvz = Nv
    active_indices = keep_indices === nothing ? collect(1:mgr.n_active) : keep_indices
    N_new = length(active_indices)
    @assert N_new <= mgr.max_blocks

    if N_new == 0
        mgr.n_active = 0
        pool.block_coords[:, :] .= 0
        pool.neighbors[:, :] .= 0
        return nothing
    end

    # Sort active indices by (ix, ivx, ivy, ivz)
    coords_host = Array(pool.block_coords)
    sort!(active_indices, by = b -> (coords_host[1, b], coords_host[2, b], coords_host[3, b], coords_host[4, b]))

    # Compaction: reorder arrays if active_indices is not already 1:N_new
    if active_indices != 1:N_new
        f_arr = Array(pool.f)
        f0_arr = Array(pool.f0)

        coords_compact = coords_host[:, active_indices]
        f_compact = f_arr[:, :, :, :, active_indices]
        f0_compact = f0_arr[:, :, :, :, active_indices]

        # Copy back to pool
        pool.block_coords[:, 1:N_new] .= coords_compact
        pool.block_coords[:, (N_new + 1):mgr.max_blocks] .= 0

        pool.f[:, :, :, :, 1:N_new] .= f_compact
        pool.f[:, :, :, :, (N_new + 1):mgr.max_blocks] .= 0

        pool.f0[:, :, :, :, 1:N_new] .= f0_compact
        pool.f0[:, :, :, :, (N_new + 1):mgr.max_blocks] .= 0

        pool.rhs[:, :, :, :, :] .= 0
    end

    mgr.n_active = N_new

    # Rebuild 8-direction neighbor table
    pool.neighbors[:, :] .= 0
    coords_current = Array(pool.block_coords)
    Nx = Int(maximum(@view coords_current[1, 1:N_new]))

    # Hash table for O(1) coordinate lookup
    coord_map = Dict{NTuple{4, Int32}, Int32}()
    for b in 1:N_new
        coord_map[(coords_current[1, b], coords_current[2, b], coords_current[3, b], coords_current[4, b])] = Int32(b)
    end

    for b in 1:N_new
        ix = coords_current[1, b]
        ivx = coords_current[2, b]
        ivy = coords_current[3, b]
        ivz = coords_current[4, b]

        # 1: +x
        ix_p = ix < Nx ? ix + 1 : (periodic_x ? 1 : 0)
        if ix_p > 0 && haskey(coord_map, (Int32(ix_p), ivx, ivy, ivz))
            pool.neighbors[1, b] = coord_map[(Int32(ix_p), ivx, ivy, ivz)]
        end

        # 2: -x
        ix_m = ix > 1 ? ix - 1 : (periodic_x ? Nx : 0)
        if ix_m > 0 && haskey(coord_map, (Int32(ix_m), ivx, ivy, ivz))
            pool.neighbors[2, b] = coord_map[(Int32(ix_m), ivx, ivy, ivz)]
        end

        # 3: +vx
        if ivx < nvx && haskey(coord_map, (ix, Int32(ivx + 1), ivy, ivz))
            pool.neighbors[3, b] = coord_map[(ix, Int32(ivx + 1), ivy, ivz)]
        end

        # 4: -vx
        if ivx > 1 && haskey(coord_map, (ix, Int32(ivx - 1), ivy, ivz))
            pool.neighbors[4, b] = coord_map[(ix, Int32(ivx - 1), ivy, ivz)]
        end

        # 5: +vy
        if ivy < nvy && haskey(coord_map, (ix, ivx, Int32(ivy + 1), ivz))
            pool.neighbors[5, b] = coord_map[(ix, ivx, Int32(ivy + 1), ivz)]
        end

        # 6: -vy
        if ivy > 1 && haskey(coord_map, (ix, ivx, Int32(ivy - 1), ivz))
            pool.neighbors[6, b] = coord_map[(ix, ivx, Int32(ivy - 1), ivz)]
        end

        # 7: +vz
        if ivz < nvz && haskey(coord_map, (ix, ivx, ivy, Int32(ivz + 1)))
            pool.neighbors[7, b] = coord_map[(ix, ivx, ivy, Int32(ivz + 1))]
        end

        # 8: -vz
        if ivz > 1 && haskey(coord_map, (ix, ivx, ivy, Int32(ivz - 1)))
            pool.neighbors[8, b] = coord_map[(ix, ivx, ivy, Int32(ivz - 1))]
        end
    end

    return nothing
end

"""
    activate_halo_blocks!(pool, basis, grid, mgr, Nv; f_spawn=1e-7, periodic_x=true)

Inspect boundary GLL faces of active velocity blocks.
If any boundary face node exceeds `f_spawn` and the neighbor is inactive (0),
dynamically activate the adjacent block from the pool and stitch neighbor connections.
"""
function activate_halo_blocks!(
        pool::PhaseSpacePool1D3V,
        basis::GLLBasis4,
        grid::PhaseGrid1D3V,
        mgr::BlockManager,
        Nv::NTuple{3, Int};
        f_spawn::Real = 1.0e-7,
        periodic_x::Bool = true
    )
    nvx, nvy, nvz = Nv
    n_act = mgr.n_active
    f_arr = Array(pool.f)
    coords = Array(pool.block_coords)
    neighbors = Array(pool.neighbors)

    new_requests = Set{NTuple{4, Int32}}()

    # Set of currently active block coordinates for quick containment check
    active_set = Set{NTuple{4, Int32}}()
    for b in 1:n_act
        push!(active_set, (coords[1, b], coords[2, b], coords[3, b], coords[4, b]))
    end

    spawn_val = Float64(f_spawn)

    for b in 1:n_act
        ix = coords[1, b]
        ivx = coords[2, b]
        ivy = coords[3, b]
        ivz = coords[4, b]

        # 1. +vx face (β = 4)
        if neighbors[3, b] == 0 && ivx < nvx
            max_face = maximum(view(f_arr, 4, :, :, :, b))
            if max_face > spawn_val
                target = (ix, Int32(ivx + 1), ivy, ivz)
                if target ∉ active_set
                    push!(new_requests, target)
                end
            end
        end

        # 2. -vx face (β = 1)
        if neighbors[4, b] == 0 && ivx > 1
            max_face = maximum(view(f_arr, 1, :, :, :, b))
            if max_face > spawn_val
                target = (ix, Int32(ivx - 1), ivy, ivz)
                if target ∉ active_set
                    push!(new_requests, target)
                end
            end
        end

        # 3. +vy face (γ = 4)
        if neighbors[5, b] == 0 && ivy < nvy
            max_face = maximum(view(f_arr, :, 4, :, :, b))
            if max_face > spawn_val
                target = (ix, ivx, Int32(ivy + 1), ivz)
                if target ∉ active_set
                    push!(new_requests, target)
                end
            end
        end

        # 4. -vy face (γ = 1)
        if neighbors[6, b] == 0 && ivy > 1
            max_face = maximum(view(f_arr, :, 1, :, :, b))
            if max_face > spawn_val
                target = (ix, ivx, Int32(ivy - 1), ivz)
                if target ∉ active_set
                    push!(new_requests, target)
                end
            end
        end

        # 5. +vz face (δ = 4)
        if neighbors[7, b] == 0 && ivz < nvz
            max_face = maximum(view(f_arr, :, :, 4, :, b))
            if max_face > spawn_val
                target = (ix, ivx, ivy, Int32(ivz + 1))
                if target ∉ active_set
                    push!(new_requests, target)
                end
            end
        end

        # 6. -vz face (δ = 1)
        if neighbors[8, b] == 0 && ivz > 1
            max_face = maximum(view(f_arr, :, :, 1, :, b))
            if max_face > spawn_val
                target = (ix, ivx, ivy, Int32(ivz - 1))
                if target ∉ active_set
                    push!(new_requests, target)
                end
            end
        end
    end

    n_spawned = length(new_requests)
    if n_spawned == 0
        return 0
    end

    if n_act + n_spawned > mgr.max_blocks
        available = mgr.max_blocks - n_act
        if available <= 0
            @warn "Block activation reached max_blocks capacity ($(mgr.max_blocks)); no new blocks activated"
            return 0
        end
        @warn "Block activation requested $n_spawned blocks, but only $available fit in max_blocks ($(mgr.max_blocks))"
        requests_to_activate = collect(new_requests)[1:available]
    else
        requests_to_activate = collect(new_requests)
    end

    # Allocate new blocks at the end of the active list
    for target in requests_to_activate
        mgr.n_active += 1
        b_new = mgr.n_active
        pool.block_coords[:, b_new] .= target
        pool.f[:, :, :, :, b_new] .= 0
        pool.f0[:, :, :, :, b_new] .= 0
        pool.rhs[:, :, :, :, b_new] .= 0
    end

    # Re-sort blocks to restore the ix-ordering invariant (§5.3) and stitch neighbors
    reorder_and_compact_blocks!(pool, mgr, Nv; periodic_x = periodic_x)

    return n_spawned
end

"""
    prune_empty_blocks!(pool, basis, grid, mgr, Nv; f_prune=1e-8, periodic_x=true)

Prune blocks whose content is below `f_prune` and whose neighbors are also below `f_prune`.
Returns `(n_pruned, pruned_mass)`.
"""
function prune_empty_blocks!(
        pool::PhaseSpacePool1D3V,
        basis::GLLBasis4,
        grid::PhaseGrid1D3V,
        mgr::BlockManager,
        Nv::NTuple{3, Int};
        f_prune::Real = 1.0e-8,
        periodic_x::Bool = true
    )
    n_act = mgr.n_active
    f_arr = Array(pool.f)
    neighbors = Array(pool.neighbors)

    prune_val = Float64(f_prune)
    block_peaks = zeros(Float64, n_act)
    for b in 1:n_act
        block_peaks[b] = maximum(view(f_arr, :, :, :, :, b))
    end

    keep_indices = Int[]
    pruned_indices = Int[]

    for b in 1:n_act
        if block_peaks[b] < prune_val
            # Check if all 6 velocity neighbors are also below threshold
            all_empty = true
            for d in 3:8
                nb = neighbors[d, b]
                if nb > 0 && block_peaks[nb] >= prune_val
                    all_empty = false
                    break
                end
            end
            if all_empty
                push!(pruned_indices, b)
            else
                push!(keep_indices, b)
            end
        else
            push!(keep_indices, b)
        end
    end

    n_pruned = length(pruned_indices)
    if n_pruned == 0
        return (n_pruned = 0, pruned_mass = 0.0)
    end

    # Calculate pruned mass for conservation bookkeeping
    w = basis.w
    dx_half = grid.dx * 0.5
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    pruned_mass = 0.0

    for b in pruned_indices
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            weight = w[β] * w[γ] * w[δ] * w[α]
            pruned_mass += f_arr[β, γ, δ, α, b] * weight * vol_factor * dx_half
        end
    end

    # Compact remaining blocks
    reorder_and_compact_blocks!(pool, mgr, Nv; periodic_x = periodic_x, keep_indices = keep_indices)

    return (n_pruned = n_pruned, pruned_mass = pruned_mass)
end

"""
    get_active_block_ratio(mgr, Nx, Nv)

Return the ratio of active velocity blocks to a full dense grid.
"""
function get_active_block_ratio(mgr::BlockManager, Nx::Int, Nv::NTuple{3, Int})
    total_dense = Nx * Nv[1] * Nv[2] * Nv[3]
    return mgr.n_active / total_dense
end

end # module BlockSparse
