module Grids

using StaticArrays
using KernelAbstractions
using Adapt

export PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager,
    create_dense_grid_1d3v, allocate_fields_1d

"""
    PhaseGrid1D3V{FT}

Spatial and velocity grid metric constants for 1D3V phase space.
Passed by value (isbits) into GPU kernels.
"""
struct PhaseGrid1D3V{FT}
    xmin::FT
    dx::FT
    dx_inv::FT
    vmin::SVector{3, FT}
    dv::SVector{3, FT}
    dv_inv::SVector{3, FT}
    qm::FT      # q_i / m_i ratio (= 1.0 in normalized units)
    Bx::FT      # Constant guide magnetic field
end

"""
    HybridFields1D{FTF, A <: AbstractMatrix{FTF}}

Electromagnetic fields and macroscopic moments on the 1D spatial grid.
Dimension of each matrix is `(4, Nx)`, matching the 4 GLL nodes per spatial element.
"""
struct HybridFields1D{FTF, A <: AbstractMatrix{FTF}}
    Bx::FTF
    By::A
    Bz::A
    Ex::A
    Ey::A
    Ez::A
    n::A
    ux::A
    uy::A
    uz::A
    Pe::A
    Pe_par::Union{Nothing, A}   # CGL parallel electron pressure (nothing = isothermal)
    Pe_perp::Union{Nothing, A}  # CGL perpendicular electron pressure
end
Adapt.@adapt_structure HybridFields1D

# Backwards-compatible constructor: the pre-M44 eleven-argument form leaves the
# anisotropic pressure arrays unallocated (isothermal closure).
HybridFields1D(Bx, By::A, Bz, Ex, Ey, Ez, n, ux, uy, uz, Pe) where {A} =
    HybridFields1D{eltype(Pe), A}(Bx, By, Bz, Ex, Ey, Ez, n, ux, uy, uz, Pe, nothing, nothing)

"""
    PhaseSpacePool1D3V{A5 <: AbstractArray{<:AbstractFloat, 5}, AI <: AbstractMatrix{Int32}}

Contiguous memory pool for 4D phase-space spectral elements.
Memory layout for `f`: `(4, 4, 4, 4, MaxBlocks)`, where the first 4 indices are
`(vx, vy, vz, x)` GLL nodes inside the block, and the 5th index is the active block ID.
"""
struct PhaseSpacePool1D3V{
        A5 <: AbstractArray{<:AbstractFloat, 5},
        AI <: AbstractMatrix{Int32},
        A4 <: AbstractArray{<:AbstractFloat, 4},
    }
    f::A5
    f0::A5
    rhs::A5
    block_coords::AI # (4, MaxBlocks) storing (ix, ivx, ivy, ivz)
    neighbors::AI    # (8, MaxBlocks) storing indices of neighbors
    f_bc_left::A4    # (4, 4, 4, Nv_total) left boundary face buffer
    f_bc_right::A4   # (4, 4, 4, Nv_total) right boundary face buffer
end
Adapt.@adapt_structure PhaseSpacePool1D3V

"""
    BlockManager{AI}

Host-side manager for block allocation and free-list tracking.
"""
mutable struct BlockManager{AI}
    n_active::Int
    max_blocks::Int
    free_list::AI
end

"""
    allocate_fields_1d(backend, Nx::Int; FTF=Float64, Bx=1.0)

Allocate electromagnetic fields and moment arrays for `Nx` spatial elements on `backend`.
"""
function allocate_fields_1d(
        backend, Nx::Int;
        FTF::Type = Float64, Bx::Real = 1.0, P::Int = 4,
        electron_model::Symbol = :isothermal
    )
    anisotropic = electron_model !== :isothermal
    By = KernelAbstractions.zeros(backend, FTF, P, Nx)
    Bz = KernelAbstractions.zeros(backend, FTF, P, Nx)
    Ex = KernelAbstractions.zeros(backend, FTF, P, Nx)
    Ey = KernelAbstractions.zeros(backend, FTF, P, Nx)
    Ez = KernelAbstractions.zeros(backend, FTF, P, Nx)
    n = KernelAbstractions.zeros(backend, FTF, P, Nx)
    ux = KernelAbstractions.zeros(backend, FTF, P, Nx)
    uy = KernelAbstractions.zeros(backend, FTF, P, Nx)
    uz = KernelAbstractions.zeros(backend, FTF, P, Nx)
    Pe = KernelAbstractions.zeros(backend, FTF, P, Nx)
    Pe_par = anisotropic ? KernelAbstractions.zeros(backend, FTF, P, Nx) : nothing
    Pe_perp = anisotropic ? KernelAbstractions.zeros(backend, FTF, P, Nx) : nothing

    return HybridFields1D{FTF, typeof(By)}(FTF(Bx), By, Bz, Ex, Ey, Ez, n, ux, uy, uz, Pe, Pe_par, Pe_perp)
end

"""
    create_dense_grid_1d3v(backend; Nx, Nv, x_bounds, v_bounds, FT=Float32, FTF=Float64, Bx=1.0, periodic_x=true)

Create a uniform dense 1D3V phase-space grid and initialize the block pool and neighbor table.
`Nv` can be an `Int` (same for all 3 velocity dimensions) or a 3-tuple `(Nvx, Nvy, Nvz)`.
`v_bounds` can be a 2-tuple `(vmin, vmax)` or a 3-tuple of 2-tuples.
"""
function create_dense_grid_1d3v(
        backend;
        Nx::Int,
        Nv::Union{Int, NTuple{3, Int}},
        x_bounds::Tuple{Real, Real},
        v_bounds::Union{Tuple{Real, Real}, NTuple{3, Tuple{Real, Real}}},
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

    total_blocks = Nx * nvx * nvy * nvz
    # Build host-side block indexing: ordered by ix to maintain the spatial ordering invariant
    coords_host = Matrix{Int32}(undef, 4, total_blocks)
    neighbors_host = zeros(Int32, 8, total_blocks)

    # 4D coordinate map: linear index helper
    block_index = (ix, ivx, ivy, ivz) -> Int32(ix + Nx * ((ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1))))

    for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx, ix in 1:Nx
        b = block_index(ix, ivx, ivy, ivz)
        coords_host[:, b] .= (Int32(ix), Int32(ivx), Int32(ivy), Int32(ivz))

        # +x neighbor
        if ix < Nx
            neighbors_host[1, b] = block_index(ix + 1, ivx, ivy, ivz)
        elseif periodic_x
            neighbors_host[1, b] = block_index(1, ivx, ivy, ivz)
        else
            neighbors_host[1, b] = 0
        end

        # -x neighbor
        if ix > 1
            neighbors_host[2, b] = block_index(ix - 1, ivx, ivy, ivz)
        elseif periodic_x
            neighbors_host[2, b] = block_index(Nx, ivx, ivy, ivz)
        else
            neighbors_host[2, b] = 0
        end

        # +vx neighbor
        if ivx < nvx
            neighbors_host[3, b] = block_index(ix, ivx + 1, ivy, ivz)
        elseif periodic_v
            neighbors_host[3, b] = block_index(ix, 1, ivy, ivz)
        else
            neighbors_host[3, b] = 0
        end

        # -vx neighbor
        if ivx > 1
            neighbors_host[4, b] = block_index(ix, ivx - 1, ivy, ivz)
        elseif periodic_v
            neighbors_host[4, b] = block_index(ix, nvx, ivy, ivz)
        else
            neighbors_host[4, b] = 0
        end

        # +vy neighbor
        if ivy < nvy
            neighbors_host[5, b] = block_index(ix, ivx, ivy + 1, ivz)
        elseif periodic_v
            neighbors_host[5, b] = block_index(ix, ivx, 1, ivz)
        else
            neighbors_host[5, b] = 0
        end

        # -vy neighbor
        if ivy > 1
            neighbors_host[6, b] = block_index(ix, ivx, ivy - 1, ivz)
        elseif periodic_v
            neighbors_host[6, b] = block_index(ix, ivx, nvy, ivz)
        else
            neighbors_host[6, b] = 0
        end

        # +vz neighbor
        if ivz < nvz
            neighbors_host[7, b] = block_index(ix, ivx, ivy, ivz + 1)
        elseif periodic_v
            neighbors_host[7, b] = block_index(ix, ivx, ivy, 1)
        else
            neighbors_host[7, b] = 0
        end

        # -vz neighbor
        if ivz > 1
            neighbors_host[8, b] = block_index(ix, ivx, ivy, ivz - 1)
        elseif periodic_v
            neighbors_host[8, b] = block_index(ix, ivx, ivy, nvz)
        else
            neighbors_host[8, b] = 0
        end
    end

    # Allocate device memory
    f = KernelAbstractions.zeros(backend, FT, P, P, P, P, total_blocks)
    f0 = KernelAbstractions.zeros(backend, FT, P, P, P, P, total_blocks)
    rhs = low_storage ? KernelAbstractions.zeros(backend, FT, 0, 0, 0, 0, 0) :
        KernelAbstractions.zeros(backend, FT, P, P, P, P, total_blocks)


    f_bc_left = KernelAbstractions.zeros(backend, FT, P, P, P, total_blocks)
    f_bc_right = KernelAbstractions.zeros(backend, FT, P, P, P, total_blocks)

    block_coords = KernelAbstractions.allocate(backend, Int32, 4, total_blocks)
    KernelAbstractions.copyto!(backend, block_coords, coords_host)

    neighbors = KernelAbstractions.allocate(backend, Int32, 8, total_blocks)
    KernelAbstractions.copyto!(backend, neighbors, neighbors_host)

    pool = PhaseSpacePool1D3V(f, f0, rhs, block_coords, neighbors, f_bc_left, f_bc_right)
    fields = allocate_fields_1d(backend, Nx; FTF = FTF, Bx = Bx, P = P, electron_model = electron_model)

    # Empty free list for dense grid
    free_list = KernelAbstractions.zeros(backend, Int32, 0)
    manager = BlockManager(total_blocks, total_blocks, free_list)

    return grid, pool, fields, manager
end

end # module Grids
