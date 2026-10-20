module Grids2D

using StaticArrays
using KernelAbstractions
using Adapt
using ..BasisGLL
using ..Grids: BlockManager

export PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V,
    create_dense_grid_2d3v, allocate_fields_2d

"""
    PhaseGrid2D3V{FT}

Metric and coordinate parameters for 2D3V phase-space grid (x, y, vx, vy, vz).
Passed by value (isbits) into GPU kernels.
"""
struct PhaseGrid2D3V{FT}
    xmin::FT
    dx::FT
    dx_inv::FT
    ymin::FT
    dy::FT
    dy_inv::FT
    vmin::SVector{3, FT}
    dv::SVector{3, FT}
    dv_inv::SVector{3, FT}
    qm::FT          # Ion charge-to-mass ratio
    ch::FT          # Hyperbolic divergence cleaning wave speed
    cp::FT          # Parabolic divergence cleaning damping parameter
end

"""
    HybridFields2D{FTF, A <: AbstractArray{FTF, 4}}

Electromagnetic fields, divergence cleaning scalar potential, and macroscopic ion moments
defined on the 2D spatial grid.
Array dimensions: `(4, 4, Nx, Ny)` matching the (4 × 4) 2D GLL nodes per spatial quadrilateral element.
"""
struct HybridFields2D{FTF, A <: AbstractArray{FTF, 4}}
    Bx::A
    By::A
    Bz::A
    psi::A  # Dedner hyperbolic divergence cleaning scalar potential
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
Adapt.@adapt_structure HybridFields2D

# Backwards-compatible constructor: the pre-M44 twelve-argument form leaves the
# anisotropic pressure arrays unallocated (isothermal closure).
HybridFields2D(Bx, By::A, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe) where {A} =
    HybridFields2D{eltype(Pe), A}(Bx, By, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe, nothing, nothing)

"""
    PhaseSpacePool2D3V

Contiguous memory pool for 5D phase-space spectral elements (x, y, vx, vy, vz).
Memory layout for `f`: `(4, 4, 4, 4, 4, max_blocks)`:
`(vx, vy, vz, x, y)` GLL nodes inside the block, and the 6th index is the active block ID.
"""
struct PhaseSpacePool2D3V{
        A6 <: AbstractArray{<:AbstractFloat, 6},
        AI <: AbstractMatrix{Int32},
        A5 <: AbstractArray{<:AbstractFloat, 5},
    }
    f::A6
    f0::A6
    rhs::A6
    block_coords::AI     # (5, max_blocks): (ix, iy, ivx, ivy, ivz)
    neighbors::AI        # (10, max_blocks): ±x, ±y, ±vx, ±vy, ±vz
    f_bc_x_left::A5      # Boundary flux storage: (4, 4, 4, 4, max_blocks)
    f_bc_x_right::A5
    f_bc_y_left::A5
    f_bc_y_right::A5
end
Adapt.@adapt_structure PhaseSpacePool2D3V

"""
    allocate_fields_2d(backend, Nx, Ny; FTF=Float64, ch=1.0, cp=0.1)

Allocate all macroscopic electromagnetic fields and moments on target backend.
"""
function allocate_fields_2d(
        backend, Nx::Integer, Ny::Integer;
        FTF::Type = Float64, P::Int = 4,
        electron_model::Symbol = :isothermal
    )
    anisotropic = electron_model !== :isothermal
    Bx = KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny)
    By = KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny)
    Bz = KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny)
    psi = KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny)
    Ex = KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny)
    Ey = KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny)
    Ez = KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny)
    n = KernelAbstractions.ones(backend, FTF, P, P, Nx, Ny)
    ux = KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny)
    uy = KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny)
    uz = KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny)
    Pe = KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny)
    Pe_par = anisotropic ? KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny) : nothing
    Pe_perp = anisotropic ? KernelAbstractions.zeros(backend, FTF, P, P, Nx, Ny) : nothing

    return HybridFields2D(Bx, By, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe, Pe_par, Pe_perp)
end

"""
    create_dense_grid_2d3v(backend; Nx, Ny, Nv, x_bounds, y_bounds, v_bounds, FT=Float64, FTF=Float64, qm=1.0, ch=1.0, cp=0.1, low_storage=false)

Create a dense 2D3V phase-space grid and allocate contiguous device memory.
"""
function create_dense_grid_2d3v(
        backend;
        Nx::Integer = 8,
        Ny::Integer = 8,
        Nv::Union{Integer, NTuple{3, Integer}} = (4, 4, 4),
        x_bounds::NTuple{2, Real} = (0.0, 1.0),
        y_bounds::NTuple{2, Real} = (0.0, 1.0),
        v_bounds::Union{NTuple{2, Real}, NTuple{3, NTuple{2, Real}}} = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        FT::Type{<:AbstractFloat} = Float64,
        FTF::Type{<:AbstractFloat} = Float64,
        qm::Real = 1.0,
        ch::Real = 1.0,
        cp::Real = 0.1,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_v::Bool = false,
        low_storage::Bool = false,
        P::Int = 4,
        electron_model::Symbol = :isothermal
    )
    P >= 2 || throw(ArgumentError("P must be at least 2, got $P"))
    nvx, nvy, nvz = Nv isa Integer ? (Nv, Nv, Nv) : Nv
    vb = v_bounds isa NTuple{2, Real} ? (v_bounds, v_bounds, v_bounds) : v_bounds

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

    total_blocks = Nx * Ny * nvx * nvy * nvz

    f = KernelAbstractions.zeros(backend, FT, P, P, P, P, P, total_blocks)
    f0 = KernelAbstractions.zeros(backend, FT, P, P, P, P, P, total_blocks)
    rhs = low_storage ? KernelAbstractions.zeros(backend, FT, 0, 0, 0, 0, 0, 0) :
        KernelAbstractions.zeros(backend, FT, P, P, P, P, P, total_blocks)

    f_bc_x_left = KernelAbstractions.zeros(backend, FT, P, P, P, P, total_blocks)
    f_bc_x_right = KernelAbstractions.zeros(backend, FT, P, P, P, P, total_blocks)
    f_bc_y_left = KernelAbstractions.zeros(backend, FT, P, P, P, P, total_blocks)
    f_bc_y_right = KernelAbstractions.zeros(backend, FT, P, P, P, P, total_blocks)

    block_coords_h = Matrix{Int32}(undef, 5, total_blocks)
    neighbors_h = zeros(Int32, 10, total_blocks)

    # Precompute regular Cartesian indexing: block_idx(ix, iy, ivx, ivy, ivz)
    linear_idx(ix, iy, ivx, ivy, ivz) =
        ix + Nx * (iy - 1) + Nx * Ny * (ivx - 1) + Nx * Ny * nvx * (ivy - 1) + Nx * Ny * nvx * nvy * (ivz - 1)

    b = 1
    for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx, iy in 1:Ny, ix in 1:Nx
        block_coords_h[1, b] = Int32(ix)
        block_coords_h[2, b] = Int32(iy)
        block_coords_h[3, b] = Int32(ivx)
        block_coords_h[4, b] = Int32(ivy)
        block_coords_h[5, b] = Int32(ivz)

        # 1. ±x neighbors (faces 1 & 2)
        ix_p = ix == Nx ? (periodic_x ? 1 : 0) : ix + 1
        ix_m = ix == 1 ? (periodic_x ? Nx : 0) : ix - 1
        neighbors_h[1, b] = ix_p == 0 ? 0 : linear_idx(ix_p, iy, ivx, ivy, ivz)
        neighbors_h[2, b] = ix_m == 0 ? 0 : linear_idx(ix_m, iy, ivx, ivy, ivz)

        # 2. ±y neighbors (faces 3 & 4)
        iy_p = iy == Ny ? (periodic_y ? 1 : 0) : iy + 1
        iy_m = iy == 1 ? (periodic_y ? Ny : 0) : iy - 1
        neighbors_h[3, b] = iy_p == 0 ? 0 : linear_idx(ix, iy_p, ivx, ivy, ivz)
        neighbors_h[4, b] = iy_m == 0 ? 0 : linear_idx(ix, iy_m, ivx, ivy, ivz)

        # 3. ±vx neighbors (faces 5 & 6)
        ivx_p = ivx == nvx ? (periodic_v ? 1 : 0) : ivx + 1
        ivx_m = ivx == 1 ? (periodic_v ? nvx : 0) : ivx - 1
        neighbors_h[5, b] = ivx_p == 0 ? 0 : linear_idx(ix, iy, ivx_p, ivy, ivz)
        neighbors_h[6, b] = ivx_m == 0 ? 0 : linear_idx(ix, iy, ivx_m, ivy, ivz)

        # 4. ±vy neighbors (faces 7 & 8)
        ivy_p = ivy == nvy ? (periodic_v ? 1 : 0) : ivy + 1
        ivy_m = ivy == 1 ? (periodic_v ? nvy : 0) : ivy - 1
        neighbors_h[7, b] = ivy_p == 0 ? 0 : linear_idx(ix, iy, ivx, ivy_p, ivz)
        neighbors_h[8, b] = ivy_m == 0 ? 0 : linear_idx(ix, iy, ivx, ivy_m, ivz)

        # 5. ±vz neighbors (faces 9 & 10)
        ivz_p = ivz == nvz ? (periodic_v ? 1 : 0) : ivz + 1
        ivz_m = ivz == 1 ? (periodic_v ? nvz : 0) : ivz - 1
        neighbors_h[9, b] = ivz_p == 0 ? 0 : linear_idx(ix, iy, ivx, ivy, ivz_p)
        neighbors_h[10, b] = ivz_m == 0 ? 0 : linear_idx(ix, iy, ivx, ivy, ivz_m)

        b += 1
    end

    block_coords = KernelAbstractions.allocate(backend, Int32, 5, total_blocks)
    neighbors = KernelAbstractions.allocate(backend, Int32, 10, total_blocks)
    copyto!(block_coords, block_coords_h)
    copyto!(neighbors, neighbors_h)

    pool = PhaseSpacePool2D3V(
        f, f0, rhs, block_coords, neighbors,
        f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right
    )
    fields = allocate_fields_2d(backend, Nx, Ny; FTF = FTF, P = P, electron_model = electron_model)
    free_list = KernelAbstractions.zeros(backend, Int32, 0)
    mgr = BlockManager(total_blocks, total_blocks, free_list)

    return (grid = grid, pool = pool, fields = fields, mgr = mgr)
end

end # module Grids2D
