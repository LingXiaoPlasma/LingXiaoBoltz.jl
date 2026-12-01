module BlockSparse

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids
using ..Grids: ensure_bc_capacity!
using ..BackendServices: invalidate_device_topology!
using ..TimerUtils: _host_array

export create_sparse_grid_1d3v,
    create_sparse_grid_2d3v,
    create_sparse_grid_3d3v,
    activate_halo_blocks!,
    prune_empty_blocks!,
    reorder_and_compact_blocks!,
    get_active_block_ratio,
    seed_maxwellian_blocks_1d!,
    seed_maxwellian_blocks_2d!,
    seed_maxwellian_blocks_3d!

"""
    create_sparse_grid_1d3v(backend; Nx, Nv, x_bounds, v_bounds, max_blocks, initial_blocks,
        FT=Float32, FTF=Float64, Bx=1.0, qm=1.0, periodic_x=true, periodic_v=false,
        low_storage=false, P=4, electron_model=:isothermal)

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
        periodic_v::Bool = false,
        low_storage::Bool = false,
        P::Int = 4,
        electron_model::Symbol = :isothermal
    )
    P >= 2 || throw(ArgumentError("P must be at least 2, got $P"))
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

    f = KernelAbstractions.zeros(backend, FT, P, P, P, P, max_blocks)
    f0 = KernelAbstractions.zeros(backend, FT, P, P, P, P, max_blocks)
    rhs = low_storage ? KernelAbstractions.zeros(backend, FT, 0, 0, 0, 0, 0) :
        KernelAbstractions.zeros(backend, FT, P, P, P, P, max_blocks)

    n_bc_x = periodic_x ? 1 : max(1, min(nvx * nvy * nvz, max_blocks))
    f_bc_left = KernelAbstractions.zeros(backend, FT, P, P, P, n_bc_x)
    f_bc_right = KernelAbstractions.zeros(backend, FT, P, P, P, n_bc_x)

    block_coords = KernelAbstractions.zeros(backend, Int32, 4, max_blocks)
    neighbors = KernelAbstractions.zeros(backend, Int32, 8, max_blocks)

    pool = PhaseSpacePool1D3V(f, f0, rhs, block_coords, neighbors, f_bc_left, f_bc_right)
    fields = allocate_fields_1d(backend, Nx; FTF = FTF, Bx = Bx, P = P, electron_model = electron_model)

    n_active = length(initial_blocks)
    @assert n_active <= max_blocks "Initial active blocks ($n_active) exceed max_blocks ($max_blocks)"

    free_list = KernelAbstractions.zeros(backend, Int32, max_blocks - n_active)
    manager = BlockManager(n_active, max_blocks, free_list)

    if n_active > 0
        # Sort initial blocks by (ix, ivx, ivy, ivz)
        sorted_init = sort(initial_blocks, by = b -> (b[1], b[2], b[3], b[4]))
        coords_h = zeros(Int32, 4, max_blocks)
        for (i, b_coord) in enumerate(sorted_init)
            coords_h[1, i] = Int32(b_coord[1])
            coords_h[2, i] = Int32(b_coord[2])
            coords_h[3, i] = Int32(b_coord[3])
            coords_h[4, i] = Int32(b_coord[4])
        end
        copyto!(pool.block_coords, coords_h)
        reorder_and_compact_blocks!(
            pool, manager, (nvx, nvy, nvz);
            Nx = Nx, periodic_x = periodic_x, periodic_v = periodic_v
        )
    end

    return grid, pool, fields, manager
end

"""
    reorder_and_compact_blocks!(pool, mgr, Nv; Nx=nothing, periodic_x=true, periodic_v=false, keep_indices=nothing)

Compact active blocks to contiguous range `1:mgr.n_active`, sort by spatial cell `ix`
to satisfy the memory ordering invariant, and rebuild the 8-direction neighbor table.
"""
function reorder_and_compact_blocks!(
        pool::PhaseSpacePool1D3V,
        mgr::BlockManager,
        Nv::NTuple{3, Int};
        Nx::Union{Nothing, Int} = nothing,
        periodic_x::Bool = true,
        periodic_v::Bool = false,
        keep_indices::Union{Nothing, Vector{Int}} = nothing
    )
    nvx, nvy, nvz = Nv
    invalidate_device_topology!(pool)
    active_indices = keep_indices === nothing ? collect(1:mgr.n_active) : copy(keep_indices)
    N_new = length(active_indices)
    @assert N_new <= mgr.max_blocks

    if N_new == 0
        mgr.n_active = 0
        fill!(pool.block_coords, Int32(0))
        fill!(pool.neighbors, Int32(0))
        return nothing
    end

    # Sort active indices by (ix, ivx, ivy, ivz)
    coords_host = Array(pool.block_coords)
    let ch = coords_host
        sort!(active_indices, by = b -> (ch[1, b], ch[2, b], ch[3, b], ch[4, b]))
    end

    # Compaction: reorder arrays if active_indices is not already 1:N_new
    if active_indices != collect(1:N_new)
        f_arr = Array(pool.f)
        f0_arr = Array(pool.f0)

        coords_new = zeros(Int32, 4, mgr.max_blocks)
        coords_new[:, 1:N_new] .= @view coords_host[:, active_indices]
        copyto!(pool.block_coords, coords_new)

        f_new = zero(f_arr)
        f0_new = zero(f0_arr)
        f_new[:, :, :, :, 1:N_new] .= @view f_arr[:, :, :, :, active_indices]
        f0_new[:, :, :, :, 1:N_new] .= @view f0_arr[:, :, :, :, active_indices]
        copyto!(pool.f, f_new)
        copyto!(pool.f0, f0_new)

        if length(pool.rhs) > 0
            fill!(pool.rhs, zero(eltype(pool.rhs)))
        end
        coords_host = coords_new
    end

    mgr.n_active = N_new

    # Rebuild 8-direction neighbor table (signed boundary slots on non-periodic ±x faces)
    actual_Nx = Nx === nothing ? Int(maximum(@view coords_host[1, 1:N_new])) : Nx

    # Hash table for O(1) coordinate lookup
    coord_map = Dict{NTuple{4, Int32}, Int32}()
    sizehint!(coord_map, N_new)
    for b in 1:N_new
        coord_map[(coords_host[1, b], coords_host[2, b], coords_host[3, b], coords_host[4, b])] = Int32(b)
    end

    neighbors_h = zeros(Int32, 8, mgr.max_blocks)
    slot_xr = Int32(0)
    slot_xl = Int32(0)
    for b in 1:N_new
        ix = coords_host[1, b]
        ivx = coords_host[2, b]
        ivy = coords_host[3, b]
        ivz = coords_host[4, b]

        # 1: +x
        if ix == actual_Nx && !periodic_x
            slot_xr += Int32(1)
            neighbors_h[1, b] = -slot_xr
        else
            ix_p = ix == actual_Nx ? Int32(1) : ix + Int32(1)
            neighbors_h[1, b] = get(coord_map, (ix_p, ivx, ivy, ivz), Int32(0))
        end

        # 2: -x
        if ix == 1 && !periodic_x
            slot_xl += Int32(1)
            neighbors_h[2, b] = -slot_xl
        else
            ix_m = ix == 1 ? Int32(actual_Nx) : ix - Int32(1)
            neighbors_h[2, b] = get(coord_map, (ix_m, ivx, ivy, ivz), Int32(0))
        end

        # 3 & 4: ±vx
        ivx_p = ivx < nvx ? ivx + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivx_m = ivx > 1 ? ivx - Int32(1) : (periodic_v ? Int32(nvx) : Int32(0))
        if ivx_p > 0
            neighbors_h[3, b] = get(coord_map, (ix, ivx_p, ivy, ivz), Int32(0))
        end
        if ivx_m > 0
            neighbors_h[4, b] = get(coord_map, (ix, ivx_m, ivy, ivz), Int32(0))
        end

        # 5 & 6: ±vy
        ivy_p = ivy < nvy ? ivy + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivy_m = ivy > 1 ? ivy - Int32(1) : (periodic_v ? Int32(nvy) : Int32(0))
        if ivy_p > 0
            neighbors_h[5, b] = get(coord_map, (ix, ivx, ivy_p, ivz), Int32(0))
        end
        if ivy_m > 0
            neighbors_h[6, b] = get(coord_map, (ix, ivx, ivy_m, ivz), Int32(0))
        end

        # 7 & 8: ±vz
        ivz_p = ivz < nvz ? ivz + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivz_m = ivz > 1 ? ivz - Int32(1) : (periodic_v ? Int32(nvz) : Int32(0))
        if ivz_p > 0
            neighbors_h[7, b] = get(coord_map, (ix, ivx, ivy, ivz_p), Int32(0))
        end
        if ivz_m > 0
            neighbors_h[8, b] = get(coord_map, (ix, ivx, ivy, ivz_m), Int32(0))
        end
    end

    ensure_bc_capacity!(pool, (max(1, Int(slot_xl)), max(1, Int(slot_xr))))
    copyto!(pool.neighbors, neighbors_h)
    if !periodic_x
        fill!(pool.f_bc_left, zero(eltype(pool.f)))
        fill!(pool.f_bc_right, zero(eltype(pool.f)))
    end
    return nothing
end

"""
    activate_halo_blocks!(pool, basis, grid, mgr, Nv; Nx=nothing, f_spawn=1e-7, periodic_x=true, periodic_v=false)

Inspect all 8 boundary GLL faces (`±x, ±vx, ±vy, ±vz`) of active 1D3V blocks.
If any boundary face node exceeds `f_spawn` and the neighbor is inactive (0),
dynamically activate the adjacent block from the pool and stitch neighbor connections.
"""
function activate_halo_blocks!(
        pool::PhaseSpacePool1D3V,
        basis::GLLBasis{P},
        grid::PhaseGrid1D3V,
        mgr::BlockManager,
        Nv::NTuple{3, Int};
        Nx::Union{Nothing, Int} = nothing,
        f_spawn::Real = 1.0e-7,
        periodic_x::Bool = true,
        periodic_v::Bool = false
    ) where {P}
    nvx, nvy, nvz = Nv
    n_act = mgr.n_active
    n_act == 0 && return 0

    f_arr = _host_array(pool.f)
    coords = _host_array(pool.block_coords)
    neighbors = _host_array(pool.neighbors)

    actual_Nx = Nx === nothing ? Int(maximum(@view coords[1, 1:n_act])) : Nx

    new_requests = Set{NTuple{4, Int32}}()

    # Set of currently active block coordinates for quick containment check
    active_set = Set{NTuple{4, Int32}}()
    sizehint!(active_set, n_act)
    for b in 1:n_act
        push!(active_set, (coords[1, b], coords[2, b], coords[3, b], coords[4, b]))
    end

    spawn_val = Float64(f_spawn)

    for b in 1:n_act
        ix = coords[1, b]
        ivx = coords[2, b]
        ivy = coords[3, b]
        ivz = coords[4, b]

        # Spatial ±x faces (1, 2)
        if neighbors[1, b] == 0
            ix_p = ix < actual_Nx ? ix + Int32(1) : (periodic_x ? Int32(1) : Int32(0))
            if ix_p > 0 && maximum(view(f_arr, :, :, :, P, b)) > spawn_val
                t = (ix_p, ivx, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end
        if neighbors[2, b] == 0
            ix_m = ix > 1 ? ix - Int32(1) : (periodic_x ? Int32(actual_Nx) : Int32(0))
            if ix_m > 0 && maximum(view(f_arr, :, :, :, 1, b)) > spawn_val
                t = (ix_m, ivx, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end

        # Velocity ±vx faces (3, 4)
        if neighbors[3, b] == 0
            ivx_p = ivx < nvx ? ivx + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
            if ivx_p > 0 && maximum(view(f_arr, P, :, :, :, b)) > spawn_val
                t = (ix, ivx_p, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end
        if neighbors[4, b] == 0
            ivx_m = ivx > 1 ? ivx - Int32(1) : (periodic_v ? Int32(nvx) : Int32(0))
            if ivx_m > 0 && maximum(view(f_arr, 1, :, :, :, b)) > spawn_val
                t = (ix, ivx_m, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end

        # Velocity ±vy faces (5, 6)
        if neighbors[5, b] == 0
            ivy_p = ivy < nvy ? ivy + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
            if ivy_p > 0 && maximum(view(f_arr, :, P, :, :, b)) > spawn_val
                t = (ix, ivx, ivy_p, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end
        if neighbors[6, b] == 0
            ivy_m = ivy > 1 ? ivy - Int32(1) : (periodic_v ? Int32(nvy) : Int32(0))
            if ivy_m > 0 && maximum(view(f_arr, :, 1, :, :, b)) > spawn_val
                t = (ix, ivx, ivy_m, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end

        # Velocity ±vz faces (7, 8)
        if neighbors[7, b] == 0
            ivz_p = ivz < nvz ? ivz + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
            if ivz_p > 0 && maximum(view(f_arr, :, :, P, :, b)) > spawn_val
                t = (ix, ivx, ivy, ivz_p)
                t ∉ active_set && push!(new_requests, t)
            end
        end
        if neighbors[8, b] == 0
            ivz_m = ivz > 1 ? ivz - Int32(1) : (periodic_v ? Int32(nvz) : Int32(0))
            if ivz_m > 0 && maximum(view(f_arr, :, :, 1, :, b)) > spawn_val
                t = (ix, ivx, ivy, ivz_m)
                t ∉ active_set && push!(new_requests, t)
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
    coords_full = Array(pool.block_coords)
    for target in requests_to_activate
        mgr.n_active += 1
        b_new = mgr.n_active
        coords_full[:, b_new] .= target
    end
    copyto!(pool.block_coords, coords_full)
    selectdim(pool.f, 5, (n_act + 1):mgr.n_active) .= zero(eltype(pool.f))
    selectdim(pool.f0, 5, (n_act + 1):mgr.n_active) .= zero(eltype(pool.f0))
    if length(pool.rhs) > 0
        selectdim(pool.rhs, 5, (n_act + 1):mgr.n_active) .= zero(eltype(pool.rhs))
    end

    # Re-sort blocks to restore the ix-ordering invariant and stitch neighbors
    reorder_and_compact_blocks!(
        pool, mgr, Nv;
        Nx = actual_Nx, periodic_x = periodic_x, periodic_v = periodic_v
    )

    return length(requests_to_activate)
end

"""
    prune_empty_blocks!(pool, basis, grid, mgr, Nv; Nx=nothing, f_prune=1e-8, periodic_x=true, periodic_v=false)

Prune 1D3V blocks whose content and all active neighbor peaks (across all 8 faces)
are below `f_prune`. Returns `(n_pruned, pruned_mass)`.
"""
function prune_empty_blocks!(
        pool::PhaseSpacePool1D3V,
        basis::GLLBasis{P},
        grid::PhaseGrid1D3V,
        mgr::BlockManager,
        Nv::NTuple{3, Int};
        Nx::Union{Nothing, Int} = nothing,
        f_prune::Real = 1.0e-8,
        periodic_x::Bool = true,
        periodic_v::Bool = false
    ) where {P}
    n_act = mgr.n_active
    n_act == 0 && return (n_pruned = 0, pruned_mass = 0.0)

    f_arr = _host_array(pool.f)
    neighbors = _host_array(pool.neighbors)

    prune_val = Float64(f_prune)
    block_peaks = zeros(Float64, n_act)
    for b in 1:n_act
        block_peaks[b] = maximum(view(f_arr, :, :, :, :, b))
    end

    keep_indices = Int[]
    pruned_indices = Int[]

    for b in 1:n_act
        if block_peaks[b] < prune_val
            # Check if all 8 spatial+velocity neighbors are also below threshold
            all_empty = true
            for d in 1:8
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
        for α in 1:P, δ in 1:P, γ in 1:P, β in 1:P
            weight = w[β] * w[γ] * w[δ] * w[α]
            pruned_mass += f_arr[β, γ, δ, α, b] * weight * vol_factor * dx_half
        end
    end

    # Compact remaining blocks
    reorder_and_compact_blocks!(
        pool, mgr, Nv;
        Nx = Nx, periodic_x = periodic_x, periodic_v = periodic_v, keep_indices = keep_indices
    )

    return (n_pruned = n_pruned, pruned_mass = pruned_mass)
end

"""
    seed_maxwellian_blocks_1d!(pool, mgr, basis, grid, Nx, Nv;
        n0=1.0, u0=(0.0,0.0,0.0), vth=1.0, f_thresh=1e-6, include_halo=true,
        periodic_x=true, periodic_v=false)

Populate a sparse 1D3V pool directly with blocks whose shifted Maxwellian average exceeds
`f_thresh` (plus a 1-block velocity halo when `include_halo=true`), without allocating a dense grid.
"""
function seed_maxwellian_blocks_1d!(
        pool::PhaseSpacePool1D3V,
        mgr::BlockManager,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid1D3V{FT},
        Nx::Int,
        Nv::NTuple{3, Int};
        n0::Real = 1.0,
        u0 = (0.0, 0.0, 0.0),
        vth::Real = 1.0,
        f_thresh::Real = 1.0e-6,
        include_halo::Bool = true,
        periodic_x::Bool = true,
        periodic_v::Bool = false
    ) where {P, FT}
    nvx, nvy, nvz = Nv
    ξ = basis.ξ
    w = basis.w
    norm_c = FT(n0 / ((2 * π * vth^2)^1.5))
    inv_2vth2 = FT(1 / (2 * vth^2))
    ux, uy, uz = FT(u0[1]), FT(u0[2]), FT(u0[3])

    core_v = Set{NTuple{3, Int}}()
    for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
        f_avg = zero(FT)
        for δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
            val = norm_c * exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2vth2)
            f_avg += val * (w[β] * w[γ] * w[δ]) * FT(0.125)
        end
        if f_avg >= FT(f_thresh)
            push!(core_v, (ivx, ivy, ivz))
        end
    end

    active_v = copy(core_v)
    if include_halo
        for (ivx, ivy, ivz) in core_v
            ivx < nvx && push!(active_v, (ivx + 1, ivy, ivz))
            ivx > 1   && push!(active_v, (ivx - 1, ivy, ivz))
            ivy < nvy && push!(active_v, (ivx, ivy + 1, ivz))
            ivy > 1   && push!(active_v, (ivx, ivy - 1, ivz))
            ivz < nvz && push!(active_v, (ivx, ivy, ivz + 1))
            ivz > 1   && push!(active_v, (ivx, ivy, ivz - 1))
        end
    end

    v_list = sort!(collect(active_v))
    n_req = Nx * length(v_list)
    @assert n_req <= mgr.max_blocks "seed_maxwellian_blocks_1d! requires $n_req blocks, but max_blocks = $(mgr.max_blocks)"

    coords_h = zeros(Int32, 4, mgr.max_blocks)
    f_h = zeros(FT, P, P, P, P, mgr.max_blocks)
    b = 0
    for ix in 1:Nx, (ivx, ivy, ivz) in v_list
        b += 1
        coords_h[1, b] = Int32(ix)
        coords_h[2, b] = Int32(ivx)
        coords_h[3, b] = Int32(ivy)
        coords_h[4, b] = Int32(ivz)
        for ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
            f_h[β, γ, δ, ax, b] = norm_c * exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2vth2)
        end
    end

    mgr.n_active = b
    copyto!(pool.block_coords, coords_h)
    copyto!(pool.f, f_h)
    copyto!(pool.f0, f_h)
    reorder_and_compact_blocks!(
        pool, mgr, Nv;
        Nx = Nx, periodic_x = periodic_x, periodic_v = periodic_v
    )
    return b
end

"""
    get_active_block_ratio(mgr, Nx, Nv)
    get_active_block_ratio(mgr, Nx, Ny, Nv)
    get_active_block_ratio(mgr, Nx, Ny, Nz, Nv)

Return the ratio of active velocity blocks to a full dense grid in 1D3V, 2D3V, or 3D3V.
"""
function get_active_block_ratio(mgr::BlockManager, Nx::Int, Nv::NTuple{3, Int})
    total_dense = Nx * Nv[1] * Nv[2] * Nv[3]
    return mgr.n_active / total_dense
end

function get_active_block_ratio(mgr::BlockManager, Nx::Int, Ny::Int, Nv::NTuple{3, Int})
    total_dense = Nx * Ny * Nv[1] * Nv[2] * Nv[3]
    return mgr.n_active / total_dense
end

function get_active_block_ratio(mgr::BlockManager, Nx::Int, Ny::Int, Nz::Int, Nv::NTuple{3, Int})
    total_dense = Nx * Ny * Nz * Nv[1] * Nv[2] * Nv[3]
    return mgr.n_active / total_dense
end

# ==============================================================================
# 2D3V Dynamic Block-Sparse Phase-Space Engine
# ==============================================================================

"""
    create_sparse_grid_2d3v(backend; Nx, Ny, Nv, x_bounds, y_bounds, v_bounds,
        max_blocks, initial_blocks=NTuple{5, Int}[], FT=Float32, FTF=Float64,
        qm=1.0, ch=1.0, cp=0.1, periodic_x=true, periodic_y=true, periodic_v=false,
        low_storage=false, P=4, electron_model=:isothermal)

Create a dynamically adaptive block-sparse 2D3V phase-space grid (`x, y, vx, vy, vz`).
Allocates a contiguous memory pool of capacity `max_blocks` and activates `initial_blocks`.
"""
function create_sparse_grid_2d3v(
        backend;
        Nx::Integer = 8,
        Ny::Integer = 8,
        Nv::Union{Integer, NTuple{3, Integer}} = (4, 4, 4),
        x_bounds::NTuple{2, Real} = (0.0, 1.0),
        y_bounds::NTuple{2, Real} = (0.0, 1.0),
        v_bounds::Union{NTuple{2, Real}, NTuple{3, NTuple{2, Real}}} = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        max_blocks::Integer = Nx * Ny * 16,
        initial_blocks::AbstractVector{<:NTuple{5, Integer}} = NTuple{5, Int}[],
        FT::Type{<:AbstractFloat} = Float32,
        FTF::Type{<:AbstractFloat} = Float64,
        qm::Real = 1.0,
        ch::Real = 1.0,
        cp::Real = 0.1,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_v::Bool = false,
        low_storage::Bool = false,
        P::Int = 4,
        Pv::Int = P,
        electron_model::Symbol = :isothermal
    )
    P >= 2 || throw(ArgumentError("P must be at least 2, got $P"))
    Pv >= 2 || throw(ArgumentError("Pv must be at least 2, got $Pv"))
    nvx, nvy, nvz = Nv isa Integer ? (Int(Nv), Int(Nv), Int(Nv)) : (Int(Nv[1]), Int(Nv[2]), Int(Nv[3]))
    vb = v_bounds isa NTuple{2, Real} ? (v_bounds, v_bounds, v_bounds) : v_bounds
    mblocks = Int(max_blocks)

    xmin, xmax = FT(x_bounds[1]), FT(x_bounds[2])
    dx = (xmax - xmin) / Nx
    dx_inv = inv(dx)

    ymin, ymax = FT(y_bounds[1]), FT(y_bounds[2])
    dy = (ymax - ymin) / Ny
    dy_inv = inv(dy)

    vmin = SVector{3, FT}(FT(vb[1][1]), FT(vb[2][1]), FT(vb[3][1]))
    vmax = SVector{3, FT}(FT(vb[1][2]), FT(vb[2][2]), FT(vb[3][2]))
    dv = SVector{3, FT}((vmax[1] - vmin[1]) / nvx, (vmax[2] - vmin[2]) / nvy, (vmax[3] - vmin[3]) / nvz)
    dv_inv = SVector{3, FT}(inv(dv[1]), inv(dv[2]), inv(dv[3]))

    grid = PhaseGrid2D3V{FT}(xmin, dx, dx_inv, ymin, dy, dy_inv, vmin, dv, dv_inv, FT(qm), FT(ch), FT(cp))

    f = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, mblocks)
    f0 = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, mblocks)
    rhs = low_storage ? KernelAbstractions.zeros(backend, FT, 0, 0, 0, 0, 0, 0) :
        KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, mblocks)

    n_bc_x = periodic_x ? 1 : max(1, min(Int(Ny) * nvx * nvy * nvz, mblocks, max(cld(4 * mblocks, max(1, Int(Nx))), 1024)))
    n_bc_y = periodic_y ? 1 : max(1, min(Int(Nx) * nvx * nvy * nvz, mblocks, max(cld(4 * mblocks, max(1, Int(Ny))), 1024)))

    f_bc_x_left = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, n_bc_x)
    f_bc_x_right = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, n_bc_x)
    f_bc_y_left = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, n_bc_y)
    f_bc_y_right = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, n_bc_y)

    block_coords = KernelAbstractions.zeros(backend, Int32, 5, mblocks)
    neighbors = KernelAbstractions.zeros(backend, Int32, 10, mblocks)

    pool = PhaseSpacePool2D3V(
        f, f0, rhs, block_coords, neighbors,
        f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right
    )
    fields = allocate_fields_2d(backend, Int(Nx), Int(Ny); FTF = FTF, P = P, electron_model = electron_model)

    n_active = length(initial_blocks)
    @assert n_active <= mblocks "Initial active blocks ($n_active) exceed max_blocks ($mblocks)"
    free_list = KernelAbstractions.zeros(backend, Int32, mblocks - n_active)
    mgr = BlockManager(n_active, mblocks, free_list)

    if n_active > 0
        sorted_init = sort(collect(initial_blocks), by = b -> (b[1], b[2], b[3], b[4], b[5]))
        coords_h = zeros(Int32, 5, mblocks)
        for (i, bc) in enumerate(sorted_init)
            coords_h[1, i] = Int32(bc[1])
            coords_h[2, i] = Int32(bc[2])
            coords_h[3, i] = Int32(bc[3])
            coords_h[4, i] = Int32(bc[4])
            coords_h[5, i] = Int32(bc[5])
        end
        copyto!(pool.block_coords, coords_h)
        reorder_and_compact_blocks!(
            pool, mgr, (nvx, nvy, nvz);
            Nx = Int(Nx), Ny = Int(Ny),
            periodic_x = periodic_x, periodic_y = periodic_y, periodic_v = periodic_v
        )
    end

    return (grid = grid, pool = pool, fields = fields, mgr = mgr)
end

"""
    reorder_and_compact_blocks!(pool::PhaseSpacePool2D3V, mgr, Nv;
        Nx=nothing, Ny=nothing, periodic_x=true, periodic_y=true, periodic_v=false, keep_indices=nothing)

Compact active 2D3V blocks to `1:mgr.n_active`, sort lexicographically by `(ix, iy, ivx, ivy, ivz)`,
and rebuild the 10-face neighbor table (`±x, ±y, ±vx, ±vy, ±vz`).
"""
function reorder_and_compact_blocks!(
        pool::PhaseSpacePool2D3V,
        mgr::BlockManager,
        Nv::NTuple{3, Int};
        Nx::Union{Nothing, Int} = nothing,
        Ny::Union{Nothing, Int} = nothing,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_v::Bool = false,
        keep_indices::Union{Nothing, Vector{Int}} = nothing
    )
    nvx, nvy, nvz = Nv
    invalidate_device_topology!(pool)
    active_indices = keep_indices === nothing ? collect(1:mgr.n_active) : copy(keep_indices)
    N_new = length(active_indices)
    @assert N_new <= mgr.max_blocks

    if N_new == 0
        mgr.n_active = 0
        fill!(pool.block_coords, Int32(0))
        fill!(pool.neighbors, Int32(0))
        return nothing
    end

    coords_host = Array(pool.block_coords)
    let ch = coords_host
        sort!(
            active_indices, by = b -> (
                ch[1, b], ch[2, b], ch[3, b], ch[4, b], ch[5, b],
            )
        )
    end

    if active_indices != collect(1:N_new)
        f_arr = Array(pool.f)
        f0_arr = Array(pool.f0)

        coords_new = zeros(Int32, 5, mgr.max_blocks)
        coords_new[:, 1:N_new] .= @view coords_host[:, active_indices]
        copyto!(pool.block_coords, coords_new)

        f_new = zero(f_arr)
        f0_new = zero(f0_arr)
        f_new[:, :, :, :, :, 1:N_new] .= @view f_arr[:, :, :, :, :, active_indices]
        f0_new[:, :, :, :, :, 1:N_new] .= @view f0_arr[:, :, :, :, :, active_indices]
        copyto!(pool.f, f_new)
        copyto!(pool.f0, f0_new)
        if length(pool.rhs) > 0
            fill!(pool.rhs, zero(eltype(pool.rhs)))
        end
        coords_host = coords_new
    end

    mgr.n_active = N_new

    actual_Nx = Nx === nothing ? Int(maximum(@view coords_host[1, 1:N_new])) : Nx
    actual_Ny = Ny === nothing ? Int(maximum(@view coords_host[2, 1:N_new])) : Ny

    coord_map = Dict{NTuple{5, Int32}, Int32}()
    sizehint!(coord_map, N_new)
    for b in 1:N_new
        coord_map[(coords_host[1, b], coords_host[2, b], coords_host[3, b], coords_host[4, b], coords_host[5, b])] = Int32(b)
    end

    neighbors_h = zeros(Int32, 10, mgr.max_blocks)
    slot_xr = Int32(0); slot_xl = Int32(0)
    slot_yr = Int32(0); slot_yl = Int32(0)
    for b in 1:N_new
        ix = coords_host[1, b]
        iy = coords_host[2, b]
        ivx = coords_host[3, b]
        ivy = coords_host[4, b]
        ivz = coords_host[5, b]

        # 1 & 2: ±x
        if ix == actual_Nx && !periodic_x
            slot_xr += Int32(1)
            neighbors_h[1, b] = -slot_xr
        else
            ix_p = ix == actual_Nx ? Int32(1) : ix + Int32(1)
            neighbors_h[1, b] = get(coord_map, (ix_p, iy, ivx, ivy, ivz), Int32(0))
        end
        if ix == 1 && !periodic_x
            slot_xl += Int32(1)
            neighbors_h[2, b] = -slot_xl
        else
            ix_m = ix == 1 ? Int32(actual_Nx) : ix - Int32(1)
            neighbors_h[2, b] = get(coord_map, (ix_m, iy, ivx, ivy, ivz), Int32(0))
        end

        # 3 & 4: ±y
        if iy == actual_Ny && !periodic_y
            slot_yr += Int32(1)
            neighbors_h[3, b] = -slot_yr
        else
            iy_p = iy == actual_Ny ? Int32(1) : iy + Int32(1)
            neighbors_h[3, b] = get(coord_map, (ix, iy_p, ivx, ivy, ivz), Int32(0))
        end
        if iy == 1 && !periodic_y
            slot_yl += Int32(1)
            neighbors_h[4, b] = -slot_yl
        else
            iy_m = iy == 1 ? Int32(actual_Ny) : iy - Int32(1)
            neighbors_h[4, b] = get(coord_map, (ix, iy_m, ivx, ivy, ivz), Int32(0))
        end

        # 5 & 6: ±vx
        ivx_p = ivx < nvx ? ivx + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivx_m = ivx > 1 ? ivx - Int32(1) : (periodic_v ? Int32(nvx) : Int32(0))
        if ivx_p > 0
            neighbors_h[5, b] = get(coord_map, (ix, iy, ivx_p, ivy, ivz), Int32(0))
        end
        if ivx_m > 0
            neighbors_h[6, b] = get(coord_map, (ix, iy, ivx_m, ivy, ivz), Int32(0))
        end

        # 7 & 8: ±vy
        ivy_p = ivy < nvy ? ivy + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivy_m = ivy > 1 ? ivy - Int32(1) : (periodic_v ? Int32(nvy) : Int32(0))
        if ivy_p > 0
            neighbors_h[7, b] = get(coord_map, (ix, iy, ivx, ivy_p, ivz), Int32(0))
        end
        if ivy_m > 0
            neighbors_h[8, b] = get(coord_map, (ix, iy, ivx, ivy_m, ivz), Int32(0))
        end

        # 9 & 10: ±vz
        ivz_p = ivz < nvz ? ivz + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivz_m = ivz > 1 ? ivz - Int32(1) : (periodic_v ? Int32(nvz) : Int32(0))
        if ivz_p > 0
            neighbors_h[9, b] = get(coord_map, (ix, iy, ivx, ivy, ivz_p), Int32(0))
        end
        if ivz_m > 0
            neighbors_h[10, b] = get(coord_map, (ix, iy, ivx, ivy, ivz_m), Int32(0))
        end
    end

    ensure_bc_capacity!(pool, (max(1, Int(slot_xl)), max(1, Int(slot_xr)), max(1, Int(slot_yl)), max(1, Int(slot_yr))))
    copyto!(pool.neighbors, neighbors_h)
    if !periodic_x
        fill!(pool.f_bc_x_left, zero(eltype(pool.f)))
        fill!(pool.f_bc_x_right, zero(eltype(pool.f)))
    end
    if !periodic_y
        fill!(pool.f_bc_y_left, zero(eltype(pool.f)))
        fill!(pool.f_bc_y_right, zero(eltype(pool.f)))
    end
    return nothing
end

"""
    activate_halo_blocks!(pool::PhaseSpacePool2D3V, basis, grid, mgr, Nv;
        Nx=nothing, Ny=nothing, f_spawn=1e-7, periodic_x=true, periodic_y=true, periodic_v=false)

Inspect all 10 boundary GLL faces (`±x, ±y, ±vx, ±vy, ±vz`) of active 2D3V blocks.
If any face node exceeds `f_spawn` and the adjacent block is inactive, spawn it into the pool.
"""
function activate_halo_blocks!(
        pool::PhaseSpacePool2D3V,
        basis::GLLBasis{P},
        grid::PhaseGrid2D3V,
        mgr::BlockManager,
        Nv::NTuple{3, Int};
        Nx::Union{Nothing, Int} = nothing,
        Ny::Union{Nothing, Int} = nothing,
        f_spawn::Real = 1.0e-7,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_v::Bool = false
    ) where {P}
    nvx, nvy, nvz = Nv
    n_act = mgr.n_active
    n_act == 0 && return 0

    f_arr = _host_array(pool.f)
    coords = _host_array(pool.block_coords)
    neighbors = _host_array(pool.neighbors)

    actual_Nx = Nx === nothing ? Int(maximum(@view coords[1, 1:n_act])) : Nx
    actual_Ny = Ny === nothing ? Int(maximum(@view coords[2, 1:n_act])) : Ny

    active_set = Set{NTuple{5, Int32}}()
    sizehint!(active_set, n_act)
    for b in 1:n_act
        push!(active_set, (coords[1, b], coords[2, b], coords[3, b], coords[4, b], coords[5, b]))
    end

    new_requests = Set{NTuple{5, Int32}}()
    spawn_val = Float64(f_spawn)
    Pv = size(f_arr, 1)

    for b in 1:n_act
        ix = coords[1, b]
        iy = coords[2, b]
        ivx = coords[3, b]
        ivy = coords[4, b]
        ivz = coords[5, b]

        # Spatial ±x faces (1, 2)
        if neighbors[1, b] == 0
            ix_p = ix < actual_Nx ? ix + Int32(1) : (periodic_x ? Int32(1) : Int32(0))
            if ix_p > 0 && maximum(view(f_arr, :, :, :, P, :, b)) > spawn_val
                t = (ix_p, iy, ivx, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end
        if neighbors[2, b] == 0
            ix_m = ix > 1 ? ix - Int32(1) : (periodic_x ? Int32(actual_Nx) : Int32(0))
            if ix_m > 0 && maximum(view(f_arr, :, :, :, 1, :, b)) > spawn_val
                t = (ix_m, iy, ivx, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end

        # Spatial ±y faces (3, 4)
        if neighbors[3, b] == 0
            iy_p = iy < actual_Ny ? iy + Int32(1) : (periodic_y ? Int32(1) : Int32(0))
            if iy_p > 0 && maximum(view(f_arr, :, :, :, :, P, b)) > spawn_val
                t = (ix, iy_p, ivx, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end
        if neighbors[4, b] == 0
            iy_m = iy > 1 ? iy - Int32(1) : (periodic_y ? Int32(actual_Ny) : Int32(0))
            if iy_m > 0 && maximum(view(f_arr, :, :, :, :, 1, b)) > spawn_val
                t = (ix, iy_m, ivx, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end

        # Velocity ±vx faces (5, 6)
        if neighbors[5, b] == 0 && ivx < nvx && maximum(view(f_arr, Pv, :, :, :, :, b)) > spawn_val
            t = (ix, iy, ivx + Int32(1), ivy, ivz)
            t ∉ active_set && push!(new_requests, t)
        end
        if neighbors[6, b] == 0 && ivx > 1 && maximum(view(f_arr, 1, :, :, :, :, b)) > spawn_val
            t = (ix, iy, ivx - Int32(1), ivy, ivz)
            t ∉ active_set && push!(new_requests, t)
        end

        # Velocity ±vy faces (7, 8)
        if neighbors[7, b] == 0 && ivy < nvy && maximum(view(f_arr, :, Pv, :, :, :, b)) > spawn_val
            t = (ix, iy, ivx, ivy + Int32(1), ivz)
            t ∉ active_set && push!(new_requests, t)
        end
        if neighbors[8, b] == 0 && ivy > 1 && maximum(view(f_arr, :, 1, :, :, :, b)) > spawn_val
            t = (ix, iy, ivx, ivy - Int32(1), ivz)
            t ∉ active_set && push!(new_requests, t)
        end

        # Velocity ±vz faces (9, 10)
        if neighbors[9, b] == 0 && ivz < nvz && maximum(view(f_arr, :, :, Pv, :, :, b)) > spawn_val
            t = (ix, iy, ivx, ivy, ivz + Int32(1))
            t ∉ active_set && push!(new_requests, t)
        end
        if neighbors[10, b] == 0 && ivz > 1 && maximum(view(f_arr, :, :, 1, :, :, b)) > spawn_val
            t = (ix, iy, ivx, ivy, ivz - Int32(1))
            t ∉ active_set && push!(new_requests, t)
        end
    end

    n_spawned = length(new_requests)
    n_spawned == 0 && return 0

    available = mgr.max_blocks - n_act
    if available <= 0
        @warn "2D3V block activation reached max_blocks ($(mgr.max_blocks)); no new blocks activated"
        return 0
    end
    requests_to_activate = n_spawned > available ? collect(new_requests)[1:available] : collect(new_requests)

    coords_full = Array(pool.block_coords)
    for target in requests_to_activate
        mgr.n_active += 1
        b_new = mgr.n_active
        coords_full[:, b_new] .= target
    end
    copyto!(pool.block_coords, coords_full)
    selectdim(pool.f, 6, (n_act + 1):mgr.n_active) .= zero(eltype(pool.f))
    selectdim(pool.f0, 6, (n_act + 1):mgr.n_active) .= zero(eltype(pool.f0))
    if length(pool.rhs) > 0
        selectdim(pool.rhs, 6, (n_act + 1):mgr.n_active) .= zero(eltype(pool.rhs))
    end

    reorder_and_compact_blocks!(
        pool, mgr, Nv;
        Nx = actual_Nx, Ny = actual_Ny,
        periodic_x = periodic_x, periodic_y = periodic_y, periodic_v = periodic_v
    )
    return length(requests_to_activate)
end

"""
    prune_empty_blocks!(pool::PhaseSpacePool2D3V, basis, grid, mgr, Nv;
        Nx=nothing, Ny=nothing, f_prune=1e-8, periodic_x=true, periodic_y=true, periodic_v=false)

Prune 2D3V blocks whose peak value and all active neighbor peaks are below `f_prune`.
Returns `(n_pruned, pruned_mass)`.
"""
function prune_empty_blocks!(
        pool::PhaseSpacePool2D3V,
        basis::GLLBasis{P},
        grid::PhaseGrid2D3V,
        mgr::BlockManager,
        Nv::NTuple{3, Int};
        Nx::Union{Nothing, Int} = nothing,
        Ny::Union{Nothing, Int} = nothing,
        f_prune::Real = 1.0e-8,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_v::Bool = false
    ) where {P}
    n_act = mgr.n_active
    n_act == 0 && return (n_pruned = 0, pruned_mass = 0.0)

    f_arr = _host_array(pool.f)
    neighbors = _host_array(pool.neighbors)

    prune_val = Float64(f_prune)
    block_peaks = zeros(Float64, n_act)
    for b in 1:n_act
        block_peaks[b] = maximum(view(f_arr, :, :, :, :, :, b))
    end

    keep_indices = Int[]
    pruned_indices = Int[]
    for b in 1:n_act
        if block_peaks[b] < prune_val
            all_empty = true
            for d in 1:10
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

    isempty(pruned_indices) && return (n_pruned = 0, pruned_mass = 0.0)

    Pv = size(f_arr, 1)
    FT = eltype(basis.w)
    jac = (grid.dx * 0.5) * (grid.dy * 0.5) * (grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    pruned_mass = if Pv == P
        _pruned_mass_2d(f_arr, pruned_indices, basis.w, basis.w, jac, Val(P), Val(P))
    elseif Pv == 2
        _pruned_mass_2d(f_arr, pruned_indices, basis.w, gll_basis(Val(2), FT).w, jac, Val(P), Val(2))
    elseif Pv == 3
        _pruned_mass_2d(f_arr, pruned_indices, basis.w, gll_basis(Val(3), FT).w, jac, Val(P), Val(3))
    elseif Pv == 4
        _pruned_mass_2d(f_arr, pruned_indices, basis.w, gll_basis(Val(4), FT).w, jac, Val(P), Val(4))
    elseif Pv == 5
        _pruned_mass_2d(f_arr, pruned_indices, basis.w, gll_basis(Val(5), FT).w, jac, Val(P), Val(5))
    else
        throw(ArgumentError("Unsupported velocity polynomial node count Pv = $Pv (expected 2..5)"))
    end

    reorder_and_compact_blocks!(
        pool, mgr, Nv;
        Nx = Nx, Ny = Ny,
        periodic_x = periodic_x, periodic_y = periodic_y, periodic_v = periodic_v,
        keep_indices = keep_indices
    )
    return (n_pruned = length(pruned_indices), pruned_mass = pruned_mass)
end

function _pruned_mass_2d(f_arr, pruned_indices, w, wv, jac::Float64, ::Val{P}, ::Val{Pv}) where {P, Pv}
    pruned_mass = 0.0
    @inbounds for b in pruned_indices
        for ay in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            pruned_mass += Float64(f_arr[β, γ, δ, ax, ay, b]) *
                Float64(wv[β] * wv[γ] * wv[δ] * w[ax] * w[ay]) * jac
        end
    end
    return pruned_mass
end

# ==============================================================================
# 3D3V Dynamic Block-Sparse Phase-Space Engine (Vlasiator-Style)
# ==============================================================================

"""
    create_sparse_grid_3d3v(backend; Nx, Ny, Nz, Nv, x_bounds, y_bounds, z_bounds, v_bounds,
        max_blocks, initial_blocks=NTuple{6, Int}[], FT=Float32, FTF=Float64,
        qm=1.0, ch=1.0, cp=0.1, periodic_x=true, periodic_y=true, periodic_z=true,
        periodic_v=false, low_storage=true, P=4, electron_model=:isothermal)

Create a dynamically adaptive block-sparse 3D3V phase-space grid (`x, y, z, vx, vy, vz`).
Allocates a contiguous memory pool of capacity `max_blocks`, compact boundary-face ghost buffers,
and activates `initial_blocks`.
"""
function create_sparse_grid_3d3v(
        backend;
        Nx::Integer = 4,
        Ny::Integer = 4,
        Nz::Integer = 4,
        Nv::Union{Integer, NTuple{3, Integer}} = (4, 4, 4),
        x_bounds::NTuple{2, Real} = (0.0, 1.0),
        y_bounds::NTuple{2, Real} = (0.0, 1.0),
        z_bounds::NTuple{2, Real} = (0.0, 1.0),
        v_bounds::Union{NTuple{2, Real}, NTuple{3, NTuple{2, Real}}} = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        max_blocks::Integer = Nx * Ny * Nz * 16,
        initial_blocks::AbstractVector{<:NTuple{6, Integer}} = NTuple{6, Int}[],
        FT::Type{<:AbstractFloat} = Float32,
        FTF::Type{<:AbstractFloat} = Float64,
        qm::Real = 1.0,
        ch::Real = 1.0,
        cp::Real = 0.1,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_z::Bool = true,
        periodic_v::Bool = false,
        low_storage::Bool = true,
        P::Int = 4,
        Pv::Int = P,
        electron_model::Symbol = :isothermal
    )
    P >= 2 || throw(ArgumentError("P must be at least 2, got $P"))
    Pv >= 2 || throw(ArgumentError("Pv must be at least 2, got $Pv"))
    nvx, nvy, nvz = Nv isa Integer ? (Int(Nv), Int(Nv), Int(Nv)) : (Int(Nv[1]), Int(Nv[2]), Int(Nv[3]))
    vb = v_bounds isa NTuple{2, Real} ? (v_bounds, v_bounds, v_bounds) : v_bounds
    mblocks = Int(max_blocks)

    xmin, xmax = FT(x_bounds[1]), FT(x_bounds[2])
    dx = (xmax - xmin) / Nx
    dx_inv = inv(dx)

    ymin, ymax = FT(y_bounds[1]), FT(y_bounds[2])
    dy = (ymax - ymin) / Ny
    dy_inv = inv(dy)

    zmin, zmax = FT(z_bounds[1]), FT(z_bounds[2])
    dz = (zmax - zmin) / Nz
    dz_inv = inv(dz)

    vmin = SVector{3, FT}(FT(vb[1][1]), FT(vb[2][1]), FT(vb[3][1]))
    vmax = SVector{3, FT}(FT(vb[1][2]), FT(vb[2][2]), FT(vb[3][2]))
    dv = SVector{3, FT}((vmax[1] - vmin[1]) / nvx, (vmax[2] - vmin[2]) / nvy, (vmax[3] - vmin[3]) / nvz)
    dv_inv = SVector{3, FT}(inv(dv[1]), inv(dv[2]), inv(dv[3]))

    grid = PhaseGrid3D3V{FT}(xmin, dx, dx_inv, ymin, dy, dy_inv, zmin, dz, dz_inv, vmin, dv, dv_inv, FT(qm), FT(ch), FT(cp))

    f = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, P, mblocks)
    f0 = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, P, mblocks)
    rhs = low_storage ? KernelAbstractions.zeros(backend, FT, 0, 0, 0, 0, 0, 0, 0) :
        KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, P, mblocks)

    n_bc_x = periodic_x ? 1 : max(1, min(Int(Ny) * Int(Nz) * nvx * nvy * nvz, mblocks, max(cld(4 * mblocks, max(1, Int(Nx))), 4096)))
    n_bc_y = periodic_y ? 1 : max(1, min(Int(Nx) * Int(Nz) * nvx * nvy * nvz, mblocks, max(cld(4 * mblocks, max(1, Int(Ny))), 4096)))
    n_bc_z = periodic_z ? 1 : max(1, min(Int(Nx) * Int(Ny) * nvx * nvy * nvz, mblocks, max(cld(4 * mblocks, max(1, Int(Nz))), 4096)))

    f_bc_x_left = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, n_bc_x)
    f_bc_x_right = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, n_bc_x)
    f_bc_y_left = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, n_bc_y)
    f_bc_y_right = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, n_bc_y)
    f_bc_z_left = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, n_bc_z)
    f_bc_z_right = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, n_bc_z)

    block_coords = KernelAbstractions.zeros(backend, Int32, 6, mblocks)
    neighbors = KernelAbstractions.zeros(backend, Int32, 12, mblocks)

    pool = PhaseSpacePool3D3V(
        f, f0, rhs, block_coords, neighbors,
        f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, f_bc_z_left, f_bc_z_right
    )
    fields = allocate_fields_3d(backend, Int(Nx), Int(Ny), Int(Nz); FTF = FTF, P = P, electron_model = electron_model)

    n_active = length(initial_blocks)
    @assert n_active <= mblocks "Initial active blocks ($n_active) exceed max_blocks ($mblocks)"
    free_list = KernelAbstractions.zeros(backend, Int32, mblocks - n_active)
    mgr = BlockManager(n_active, mblocks, free_list)

    if n_active > 0
        sorted_init = sort(collect(initial_blocks), by = b -> (b[1], b[2], b[3], b[4], b[5], b[6]))
        coords_h = zeros(Int32, 6, mblocks)
        for (i, bc) in enumerate(sorted_init)
            coords_h[1, i] = Int32(bc[1])
            coords_h[2, i] = Int32(bc[2])
            coords_h[3, i] = Int32(bc[3])
            coords_h[4, i] = Int32(bc[4])
            coords_h[5, i] = Int32(bc[5])
            coords_h[6, i] = Int32(bc[6])
        end
        copyto!(pool.block_coords, coords_h)
        reorder_and_compact_blocks!(
            pool, mgr, (nvx, nvy, nvz);
            Nx = Int(Nx), Ny = Int(Ny), Nz = Int(Nz),
            periodic_x = periodic_x, periodic_y = periodic_y, periodic_z = periodic_z,
            periodic_v = periodic_v
        )
    end

    return (grid = grid, pool = pool, fields = fields, mgr = mgr)
end

"""
    reorder_and_compact_blocks!(pool::PhaseSpacePool3D3V, mgr, Nv;
        Nx=nothing, Ny=nothing, Nz=nothing,
        periodic_x=true, periodic_y=true, periodic_z=true, periodic_v=false,
        keep_indices=nothing)

Compact active 3D3V blocks to `1:mgr.n_active`, sort lexicographically by
`(ix, iy, iz, ivx, ivy, ivz)`, and rebuild the 12-face neighbor table
(`±x, ±y, ±z, ±vx, ±vy, ±vz`) using the signed boundary-slot convention (`nb < 0` on
non-periodic outer spatial faces, `nb == 0` on inactive interior/velocity faces, `nb > 0`
for active neighbor blocks).
"""
function reorder_and_compact_blocks!(
        pool::PhaseSpacePool3D3V,
        mgr::BlockManager,
        Nv::NTuple{3, Int};
        Nx::Union{Nothing, Int} = nothing,
        Ny::Union{Nothing, Int} = nothing,
        Nz::Union{Nothing, Int} = nothing,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_z::Bool = true,
        periodic_v::Bool = false,
        keep_indices::Union{Nothing, Vector{Int}} = nothing
    )
    nvx, nvy, nvz = Nv
    invalidate_device_topology!(pool)
    active_indices = keep_indices === nothing ? collect(1:mgr.n_active) : copy(keep_indices)
    N_new = length(active_indices)
    @assert N_new <= mgr.max_blocks

    if N_new == 0
        mgr.n_active = 0
        fill!(pool.block_coords, Int32(0))
        fill!(pool.neighbors, Int32(0))
        return nothing
    end

    coords_host = Array(pool.block_coords)
    let ch = coords_host
        sort!(
            active_indices, by = b -> (
                ch[1, b], ch[2, b], ch[3, b],
                ch[4, b], ch[5, b], ch[6, b],
            )
        )
    end

    if active_indices != collect(1:N_new)
        f_arr = Array(pool.f)
        f0_arr = Array(pool.f0)

        coords_new = zeros(Int32, 6, mgr.max_blocks)
        coords_new[:, 1:N_new] .= @view coords_host[:, active_indices]
        copyto!(pool.block_coords, coords_new)

        f_new = zero(f_arr)
        f0_new = zero(f0_arr)
        f_new[:, :, :, :, :, :, 1:N_new] .= @view f_arr[:, :, :, :, :, :, active_indices]
        f0_new[:, :, :, :, :, :, 1:N_new] .= @view f0_arr[:, :, :, :, :, :, active_indices]
        copyto!(pool.f, f_new)
        copyto!(pool.f0, f0_new)
        if length(pool.rhs) > 0
            fill!(pool.rhs, zero(eltype(pool.rhs)))
        end
        coords_host = coords_new
    end

    mgr.n_active = N_new

    actual_Nx = Nx === nothing ? Int(maximum(@view coords_host[1, 1:N_new])) : Nx
    actual_Ny = Ny === nothing ? Int(maximum(@view coords_host[2, 1:N_new])) : Ny
    actual_Nz = Nz === nothing ? Int(maximum(@view coords_host[3, 1:N_new])) : Nz

    coord_map = Dict{NTuple{6, Int32}, Int32}()
    sizehint!(coord_map, N_new)
    for b in 1:N_new
        coord_map[
            (
                coords_host[1, b], coords_host[2, b], coords_host[3, b],
                coords_host[4, b], coords_host[5, b], coords_host[6, b],
            ),
        ] = Int32(b)
    end

    neighbors_h = zeros(Int32, 12, mgr.max_blocks)
    slot_xr = Int32(0); slot_xl = Int32(0)
    slot_yr = Int32(0); slot_yl = Int32(0)
    slot_zr = Int32(0); slot_zl = Int32(0)

    for b in 1:N_new
        ix = coords_host[1, b]
        iy = coords_host[2, b]
        iz = coords_host[3, b]
        ivx = coords_host[4, b]
        ivy = coords_host[5, b]
        ivz = coords_host[6, b]

        # 1 & 2: ±x
        if ix == actual_Nx && !periodic_x
            slot_xr += Int32(1)
            neighbors_h[1, b] = -slot_xr
        else
            ix_p = ix == actual_Nx ? Int32(1) : ix + Int32(1)
            neighbors_h[1, b] = get(coord_map, (ix_p, iy, iz, ivx, ivy, ivz), Int32(0))
        end
        if ix == 1 && !periodic_x
            slot_xl += Int32(1)
            neighbors_h[2, b] = -slot_xl
        else
            ix_m = ix == 1 ? Int32(actual_Nx) : ix - Int32(1)
            neighbors_h[2, b] = get(coord_map, (ix_m, iy, iz, ivx, ivy, ivz), Int32(0))
        end

        # 3 & 4: ±y
        if iy == actual_Ny && !periodic_y
            slot_yr += Int32(1)
            neighbors_h[3, b] = -slot_yr
        else
            iy_p = iy == actual_Ny ? Int32(1) : iy + Int32(1)
            neighbors_h[3, b] = get(coord_map, (ix, iy_p, iz, ivx, ivy, ivz), Int32(0))
        end
        if iy == 1 && !periodic_y
            slot_yl += Int32(1)
            neighbors_h[4, b] = -slot_yl
        else
            iy_m = iy == 1 ? Int32(actual_Ny) : iy - Int32(1)
            neighbors_h[4, b] = get(coord_map, (ix, iy_m, iz, ivx, ivy, ivz), Int32(0))
        end

        # 5 & 6: ±z
        if iz == actual_Nz && !periodic_z
            slot_zr += Int32(1)
            neighbors_h[5, b] = -slot_zr
        else
            iz_p = iz == actual_Nz ? Int32(1) : iz + Int32(1)
            neighbors_h[5, b] = get(coord_map, (ix, iy, iz_p, ivx, ivy, ivz), Int32(0))
        end
        if iz == 1 && !periodic_z
            slot_zl += Int32(1)
            neighbors_h[6, b] = -slot_zl
        else
            iz_m = iz == 1 ? Int32(actual_Nz) : iz - Int32(1)
            neighbors_h[6, b] = get(coord_map, (ix, iy, iz_m, ivx, ivy, ivz), Int32(0))
        end

        # 7 & 8: ±vx
        ivx_p = ivx < nvx ? ivx + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivx_m = ivx > 1 ? ivx - Int32(1) : (periodic_v ? Int32(nvx) : Int32(0))
        if ivx_p > 0
            neighbors_h[7, b] = get(coord_map, (ix, iy, iz, ivx_p, ivy, ivz), Int32(0))
        end
        if ivx_m > 0
            neighbors_h[8, b] = get(coord_map, (ix, iy, iz, ivx_m, ivy, ivz), Int32(0))
        end

        # 9 & 10: ±vy
        ivy_p = ivy < nvy ? ivy + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivy_m = ivy > 1 ? ivy - Int32(1) : (periodic_v ? Int32(nvy) : Int32(0))
        if ivy_p > 0
            neighbors_h[9, b] = get(coord_map, (ix, iy, iz, ivx, ivy_p, ivz), Int32(0))
        end
        if ivy_m > 0
            neighbors_h[10, b] = get(coord_map, (ix, iy, iz, ivx, ivy_m, ivz), Int32(0))
        end

        # 11 & 12: ±vz
        ivz_p = ivz < nvz ? ivz + Int32(1) : (periodic_v ? Int32(1) : Int32(0))
        ivz_m = ivz > 1 ? ivz - Int32(1) : (periodic_v ? Int32(nvz) : Int32(0))
        if ivz_p > 0
            neighbors_h[11, b] = get(coord_map, (ix, iy, iz, ivx, ivy, ivz_p), Int32(0))
        end
        if ivz_m > 0
            neighbors_h[12, b] = get(coord_map, (ix, iy, iz, ivx, ivy, ivz_m), Int32(0))
        end
    end

    ensure_bc_capacity!(
        pool,
        (
            max(1, Int(slot_xl)), max(1, Int(slot_xr)),
            max(1, Int(slot_yl)), max(1, Int(slot_yr)),
            max(1, Int(slot_zl)), max(1, Int(slot_zr)),
        )
    )

    copyto!(pool.neighbors, neighbors_h)
    if !periodic_x
        fill!(pool.f_bc_x_left, zero(eltype(pool.f)))
        fill!(pool.f_bc_x_right, zero(eltype(pool.f)))
    end
    if !periodic_y
        fill!(pool.f_bc_y_left, zero(eltype(pool.f)))
        fill!(pool.f_bc_y_right, zero(eltype(pool.f)))
    end
    if !periodic_z
        fill!(pool.f_bc_z_left, zero(eltype(pool.f)))
        fill!(pool.f_bc_z_right, zero(eltype(pool.f)))
    end
    return nothing
end

"""
    activate_halo_blocks!(pool::PhaseSpacePool3D3V, basis, grid, mgr, Nv;
        Nx=nothing, Ny=nothing, Nz=nothing, f_spawn=1e-6,
        periodic_x=true, periodic_y=true, periodic_z=true, periodic_v=false)

Inspect all 12 boundary GLL faces (`±x, ±y, ±z, ±vx, ±vy, ±vz`) of active 3D3V blocks.
If any face node exceeds `f_spawn` and the adjacent block is inactive (`neighbors[d, b] == 0`),
dynamically activate the adjacent block from the pool and stitch neighbor connections.
"""
function activate_halo_blocks!(
        pool::PhaseSpacePool3D3V,
        basis::GLLBasis{P},
        grid::PhaseGrid3D3V,
        mgr::BlockManager,
        Nv::NTuple{3, Int};
        Nx::Union{Nothing, Int} = nothing,
        Ny::Union{Nothing, Int} = nothing,
        Nz::Union{Nothing, Int} = nothing,
        f_spawn::Real = 1.0e-6,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_z::Bool = true,
        periodic_v::Bool = false
    ) where {P}
    nvx, nvy, nvz = Nv
    n_act = mgr.n_active
    n_act == 0 && return 0

    f_arr = _host_array(pool.f)
    coords = _host_array(pool.block_coords)
    neighbors = _host_array(pool.neighbors)

    actual_Nx = Nx === nothing ? Int(maximum(@view coords[1, 1:n_act])) : Nx
    actual_Ny = Ny === nothing ? Int(maximum(@view coords[2, 1:n_act])) : Ny
    actual_Nz = Nz === nothing ? Int(maximum(@view coords[3, 1:n_act])) : Nz

    active_set = Set{NTuple{6, Int32}}()
    sizehint!(active_set, n_act)
    for b in 1:n_act
        push!(
            active_set, (
                coords[1, b], coords[2, b], coords[3, b],
                coords[4, b], coords[5, b], coords[6, b],
            )
        )
    end

    new_requests = Set{NTuple{6, Int32}}()
    spawn_val = Float64(f_spawn)

    for b in 1:n_act
        ix = coords[1, b]
        iy = coords[2, b]
        iz = coords[3, b]
        ivx = coords[4, b]
        ivy = coords[5, b]
        ivz = coords[6, b]

        # 1 & 2: ±x spatial faces
        if neighbors[1, b] == 0
            ix_p = ix < actual_Nx ? ix + Int32(1) : (periodic_x ? Int32(1) : Int32(0))
            if ix_p > 0 && maximum(view(f_arr, :, :, :, P, :, :, b)) > spawn_val
                t = (ix_p, iy, iz, ivx, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end
        if neighbors[2, b] == 0
            ix_m = ix > 1 ? ix - Int32(1) : (periodic_x ? Int32(actual_Nx) : Int32(0))
            if ix_m > 0 && maximum(view(f_arr, :, :, :, 1, :, :, b)) > spawn_val
                t = (ix_m, iy, iz, ivx, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end

        # 3 & 4: ±y spatial faces
        if neighbors[3, b] == 0
            iy_p = iy < actual_Ny ? iy + Int32(1) : (periodic_y ? Int32(1) : Int32(0))
            if iy_p > 0 && maximum(view(f_arr, :, :, :, :, P, :, b)) > spawn_val
                t = (ix, iy_p, iz, ivx, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end
        if neighbors[4, b] == 0
            iy_m = iy > 1 ? iy - Int32(1) : (periodic_y ? Int32(actual_Ny) : Int32(0))
            if iy_m > 0 && maximum(view(f_arr, :, :, :, :, 1, :, b)) > spawn_val
                t = (ix, iy_m, iz, ivx, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end

        # 5 & 6: ±z spatial faces
        if neighbors[5, b] == 0
            iz_p = iz < actual_Nz ? iz + Int32(1) : (periodic_z ? Int32(1) : Int32(0))
            if iz_p > 0 && maximum(view(f_arr, :, :, :, :, :, P, b)) > spawn_val
                t = (ix, iy, iz_p, ivx, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end
        if neighbors[6, b] == 0
            iz_m = iz > 1 ? iz - Int32(1) : (periodic_z ? Int32(actual_Nz) : Int32(0))
            if iz_m > 0 && maximum(view(f_arr, :, :, :, :, :, 1, b)) > spawn_val
                t = (ix, iy, iz_m, ivx, ivy, ivz)
                t ∉ active_set && push!(new_requests, t)
            end
        end

        # 7 & 8: ±vx velocity faces
        Pv = size(f_arr, 1)
        if neighbors[7, b] == 0 && ivx < nvx && maximum(view(f_arr, Pv, :, :, :, :, :, b)) > spawn_val
            t = (ix, iy, iz, ivx + Int32(1), ivy, ivz)
            t ∉ active_set && push!(new_requests, t)
        end
        if neighbors[8, b] == 0 && ivx > 1 && maximum(view(f_arr, 1, :, :, :, :, :, b)) > spawn_val
            t = (ix, iy, iz, ivx - Int32(1), ivy, ivz)
            t ∉ active_set && push!(new_requests, t)
        end

        # 9 & 10: ±vy velocity faces
        if neighbors[9, b] == 0 && ivy < nvy && maximum(view(f_arr, :, Pv, :, :, :, :, b)) > spawn_val
            t = (ix, iy, iz, ivx, ivy + Int32(1), ivz)
            t ∉ active_set && push!(new_requests, t)
        end
        if neighbors[10, b] == 0 && ivy > 1 && maximum(view(f_arr, :, 1, :, :, :, :, b)) > spawn_val
            t = (ix, iy, iz, ivx, ivy - Int32(1), ivz)
            t ∉ active_set && push!(new_requests, t)
        end

        # 11 & 12: ±vz velocity faces
        if neighbors[11, b] == 0 && ivz < nvz && maximum(view(f_arr, :, :, Pv, :, :, :, b)) > spawn_val
            t = (ix, iy, iz, ivx, ivy, ivz + Int32(1))
            t ∉ active_set && push!(new_requests, t)
        end
        if neighbors[12, b] == 0 && ivz > 1 && maximum(view(f_arr, :, :, 1, :, :, :, b)) > spawn_val
            t = (ix, iy, iz, ivx, ivy, ivz - Int32(1))
            t ∉ active_set && push!(new_requests, t)
        end
    end

    n_spawned = length(new_requests)
    n_spawned == 0 && return 0

    available = mgr.max_blocks - n_act
    if available <= 0
        @warn "3D3V block activation reached max_blocks ($(mgr.max_blocks)); no new blocks activated"
        return 0
    end
    requests_to_activate = n_spawned > available ? collect(new_requests)[1:available] : collect(new_requests)

    coords_full = Array(pool.block_coords)
    for target in requests_to_activate
        mgr.n_active += 1
        b_new = mgr.n_active
        coords_full[:, b_new] .= target
    end
    copyto!(pool.block_coords, coords_full)
    selectdim(pool.f, 7, (n_act + 1):mgr.n_active) .= zero(eltype(pool.f))
    selectdim(pool.f0, 7, (n_act + 1):mgr.n_active) .= zero(eltype(pool.f0))
    if length(pool.rhs) > 0
        selectdim(pool.rhs, 7, (n_act + 1):mgr.n_active) .= zero(eltype(pool.rhs))
    end

    reorder_and_compact_blocks!(
        pool, mgr, Nv;
        Nx = actual_Nx, Ny = actual_Ny, Nz = actual_Nz,
        periodic_x = periodic_x, periodic_y = periodic_y, periodic_z = periodic_z,
        periodic_v = periodic_v
    )
    return length(requests_to_activate)
end

"""
    prune_empty_blocks!(pool::PhaseSpacePool3D3V, basis, grid, mgr, Nv;
        Nx=nothing, Ny=nothing, Nz=nothing, f_prune=1e-8,
        periodic_x=true, periodic_y=true, periodic_z=true, periodic_v=false)

Prune 3D3V blocks whose peak value and all active neighbor peaks (across all 12 faces)
are below `f_prune`. Returns `(n_pruned, pruned_mass)`.
"""
function prune_empty_blocks!(
        pool::PhaseSpacePool3D3V,
        basis::GLLBasis{P},
        grid::PhaseGrid3D3V,
        mgr::BlockManager,
        Nv::NTuple{3, Int};
        Nx::Union{Nothing, Int} = nothing,
        Ny::Union{Nothing, Int} = nothing,
        Nz::Union{Nothing, Int} = nothing,
        f_prune::Real = 1.0e-8,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_z::Bool = true,
        periodic_v::Bool = false
    ) where {P}
    n_act = mgr.n_active
    n_act == 0 && return (n_pruned = 0, pruned_mass = 0.0)

    f_arr = _host_array(pool.f)
    neighbors = _host_array(pool.neighbors)

    prune_val = Float64(f_prune)
    block_peaks = zeros(Float64, n_act)
    for b in 1:n_act
        block_peaks[b] = maximum(view(f_arr, :, :, :, :, :, :, b))
    end

    keep_indices = Int[]
    pruned_indices = Int[]
    for b in 1:n_act
        if block_peaks[b] < prune_val
            all_empty = true
            for d in 1:12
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

    isempty(pruned_indices) && return (n_pruned = 0, pruned_mass = 0.0)

    Pv = size(f_arr, 1)
    FT = eltype(basis.w)
    jac = (grid.dx * 0.5) * (grid.dy * 0.5) * (grid.dz * 0.5) * (grid.dv[1] * grid.dv[2] * grid.dv[3] * 0.125)
    pruned_mass = if Pv == P
        _pruned_mass_3d(f_arr, pruned_indices, basis.w, basis.w, jac, Val(P), Val(P))
    elseif Pv == 2
        _pruned_mass_3d(f_arr, pruned_indices, basis.w, gll_basis(Val(2), FT).w, jac, Val(P), Val(2))
    elseif Pv == 3
        _pruned_mass_3d(f_arr, pruned_indices, basis.w, gll_basis(Val(3), FT).w, jac, Val(P), Val(3))
    elseif Pv == 4
        _pruned_mass_3d(f_arr, pruned_indices, basis.w, gll_basis(Val(4), FT).w, jac, Val(P), Val(4))
    elseif Pv == 5
        _pruned_mass_3d(f_arr, pruned_indices, basis.w, gll_basis(Val(5), FT).w, jac, Val(P), Val(5))
    else
        throw(ArgumentError("Unsupported velocity polynomial node count Pv = $Pv (expected 2..5)"))
    end

    reorder_and_compact_blocks!(
        pool, mgr, Nv;
        Nx = Nx, Ny = Ny, Nz = Nz,
        periodic_x = periodic_x, periodic_y = periodic_y, periodic_z = periodic_z,
        periodic_v = periodic_v,
        keep_indices = keep_indices
    )
    return (n_pruned = length(pruned_indices), pruned_mass = pruned_mass)
end

function _pruned_mass_3d(f_arr, pruned_indices, w, wv, jac::Float64, ::Val{P}, ::Val{Pv}) where {P, Pv}
    pruned_mass = 0.0
    @inbounds for b in pruned_indices
        for az in 1:P, ay in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            pruned_mass += Float64(f_arr[β, γ, δ, ax, ay, az, b]) *
                Float64(wv[β] * wv[γ] * wv[δ] * w[ax] * w[ay] * w[az]) * jac
        end
    end
    return pruned_mass
end

"""
    seed_maxwellian_blocks_2d!(pool, mgr, basis, grid, Nx, Ny, Nv;
        n0=1.0, u0=(0.0,0.0,0.0), vth=1.0, f_thresh=1e-6, include_halo=true,
        periodic_x=true, periodic_y=true, periodic_v=false)

Populate a sparse 2D3V pool directly with blocks whose shifted Maxwellian peak exceeds
`f_thresh` (plus a 1-block velocity halo when `include_halo=true`), without allocating a dense grid.
"""
function seed_maxwellian_blocks_2d!(
        pool::PhaseSpacePool2D3V,
        mgr::BlockManager,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT},
        Nx::Int,
        Ny::Int,
        Nv::NTuple{3, Int};
        n0::Real = 1.0,
        u0 = (0.0, 0.0, 0.0),
        vth::Real = 1.0,
        f_thresh::Real = 1.0e-6,
        include_halo::Bool = true,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_v::Bool = false
    ) where {P, FT}
    nvx, nvy, nvz = Nv
    Pv = size(pool.f, 1)
    basis_v = Pv == P ? basis : gll_basis(Val(Pv), FT)
    ξ = basis_v.ξ
    w = basis_v.w
    ξ_ref = basis.ξ
    w_ref = basis.w
    norm_c = FT(n0 / ((2 * π * vth^2)^1.5))
    inv_2vth2 = FT(1 / (2 * vth^2))
    ux, uy, uz = FT(u0[1]), FT(u0[2]), FT(u0[3])

    core_v = Set{NTuple{3, Int}}()
    for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
        f_avg = zero(FT)
        for δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ_ref[β] + one(FT)) * FT(0.5))
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ_ref[γ] + one(FT)) * FT(0.5))
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ_ref[δ] + one(FT)) * FT(0.5))
            val = norm_c * exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2vth2)
            f_avg += val * (w_ref[β] * w_ref[γ] * w_ref[δ]) * FT(0.125)
        end
        if f_avg >= FT(f_thresh)
            push!(core_v, (ivx, ivy, ivz))
        end
    end

    active_v = copy(core_v)
    if include_halo
        for (ivx, ivy, ivz) in core_v
            ivx < nvx && push!(active_v, (ivx + 1, ivy, ivz))
            ivx > 1   && push!(active_v, (ivx - 1, ivy, ivz))
            ivy < nvy && push!(active_v, (ivx, ivy + 1, ivz))
            ivy > 1   && push!(active_v, (ivx, ivy - 1, ivz))
            ivz < nvz && push!(active_v, (ivx, ivy, ivz + 1))
            ivz > 1   && push!(active_v, (ivx, ivy, ivz - 1))
        end
    end

    v_list = sort!(collect(active_v))
    n_req = Nx * Ny * length(v_list)
    @assert n_req <= mgr.max_blocks "seed_maxwellian_blocks_2d! requires $n_req blocks, but max_blocks = $(mgr.max_blocks)"

    coords_h = zeros(Int32, 5, mgr.max_blocks)
    f_h = zeros(FT, Pv, Pv, Pv, P, P, mgr.max_blocks)
    b = 0
    for ix in 1:Nx, iy in 1:Ny, (ivx, ivy, ivz) in v_list
        b += 1
        coords_h[1, b] = Int32(ix)
        coords_h[2, b] = Int32(iy)
        coords_h[3, b] = Int32(ivx)
        coords_h[4, b] = Int32(ivy)
        coords_h[5, b] = Int32(ivz)
        for ay in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
            f_h[β, γ, δ, ax, ay, b] = norm_c * exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2vth2)
        end
    end

    mgr.n_active = b
    copyto!(pool.block_coords, coords_h)
    copyto!(pool.f, f_h)
    copyto!(pool.f0, f_h)
    reorder_and_compact_blocks!(
        pool, mgr, Nv;
        Nx = Nx, Ny = Ny,
        periodic_x = periodic_x, periodic_y = periodic_y, periodic_v = periodic_v
    )
    return b
end

"""
    seed_maxwellian_blocks_3d!(pool, mgr, basis, grid, Nx, Ny, Nz, Nv;
        n0=1.0, u0=(0.0,0.0,0.0), vth=1.0, f_thresh=1e-6, include_halo=true,
        periodic_x=true, periodic_y=true, periodic_z=true, periodic_v=false)

Populate a sparse 3D3V pool directly with blocks whose shifted Maxwellian peak exceeds
`f_thresh` (plus a 1-block velocity halo when `include_halo=true`), without allocating a dense grid.
"""
function seed_maxwellian_blocks_3d!(
        pool::PhaseSpacePool3D3V,
        mgr::BlockManager,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid3D3V{FT},
        Nx::Int,
        Ny::Int,
        Nz::Int,
        Nv::NTuple{3, Int};
        n0::Real = 1.0,
        u0 = (0.0, 0.0, 0.0),
        vth::Real = 1.0,
        f_thresh::Real = 1.0e-6,
        include_halo::Bool = true,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_z::Bool = true,
        periodic_v::Bool = false,
        normalize_density::Bool = true
    ) where {P, FT}
    nvx, nvy, nvz = Nv
    Pv = size(pool.f, 1)
    basis_v = Pv == P ? basis : gll_basis(Val(Pv), FT)
    ξ = basis_v.ξ
    w = basis_v.w
    ξ_ref = basis.ξ
    w_ref = basis.w
    norm_c = FT(n0 / ((2 * π * vth^2)^1.5))
    inv_2vth2 = FT(1 / (2 * vth^2))
    ux, uy, uz = FT(u0[1]), FT(u0[2]), FT(u0[3])

    core_v = Set{NTuple{3, Int}}()
    for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
        f_avg = zero(FT)
        for δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ_ref[β] + one(FT)) * FT(0.5))
            vy = grid.vmin[2] + grid.dv[2] * (ξ_ref[γ] + one(FT)) * FT(0.5) + grid.dv[2] * FT(ivy - 1)
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ_ref[δ] + one(FT)) * FT(0.5))
            val = norm_c * exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2vth2)
            f_avg += val * (w_ref[β] * w_ref[γ] * w_ref[δ]) * FT(0.125)
        end
        if f_avg >= FT(f_thresh)
            push!(core_v, (ivx, ivy, ivz))
        end
    end

    active_v = copy(core_v)
    if include_halo
        for (ivx, ivy, ivz) in core_v
            ivx < nvx && push!(active_v, (ivx + 1, ivy, ivz))
            ivx > 1   && push!(active_v, (ivx - 1, ivy, ivz))
            ivy < nvy && push!(active_v, (ivx, ivy + 1, ivz))
            ivy > 1   && push!(active_v, (ivx, ivy - 1, ivz))
            ivz < nvz && push!(active_v, (ivx, ivy, ivz + 1))
            ivz > 1   && push!(active_v, (ivx, ivy, ivz - 1))
        end
    end

    v_list = sort!(collect(active_v))
    n_req = Nx * Ny * Nz * length(v_list)
    @assert n_req <= mgr.max_blocks "seed_maxwellian_blocks_3d! requires $n_req blocks, but max_blocks = $(mgr.max_blocks)"

    if normalize_density && !isempty(v_list)
        Jv = (grid.dv[1] * FT(0.5)) * (grid.dv[2] * FT(0.5)) * (grid.dv[3] * FT(0.5))
        n_disc = zero(FT)
        for (ivx, ivy, ivz) in v_list
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                n_disc += (w[β] * w[γ] * w[δ]) * Jv * exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2vth2)
            end
        end
        if n_disc > zero(FT)
            norm_c = FT(n0) / n_disc
        end
    end

    coords_h = zeros(Int32, 6, mgr.max_blocks)
    f_h = zeros(FT, Pv, Pv, Pv, P, P, P, mgr.max_blocks)
    b = 0
    for ix in 1:Nx, iy in 1:Ny, iz in 1:Nz, (ivx, ivy, ivz) in v_list
        b += 1
        coords_h[1, b] = Int32(ix)
        coords_h[2, b] = Int32(iy)
        coords_h[3, b] = Int32(iz)
        coords_h[4, b] = Int32(ivx)
        coords_h[5, b] = Int32(ivy)
        coords_h[6, b] = Int32(ivz)
        for az in 1:P, ay in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
            f_h[β, γ, δ, ax, ay, az, b] = norm_c * exp(-((vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2) * inv_2vth2)
        end
    end

    mgr.n_active = b
    copyto!(pool.block_coords, coords_h)
    copyto!(pool.f, f_h)
    copyto!(pool.f0, f_h)
    reorder_and_compact_blocks!(
        pool, mgr, Nv;
        Nx = Nx, Ny = Ny, Nz = Nz,
        periodic_x = periodic_x, periodic_y = periodic_y, periodic_z = periodic_z,
        periodic_v = periodic_v
    )
    return b
end

end # module BlockSparse
