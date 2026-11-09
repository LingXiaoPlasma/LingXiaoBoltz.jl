module Grids3D

using StaticArrays
using KernelAbstractions
using Adapt
using ..BasisGLL
using ..Grids: BlockManager

export PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V,
    create_dense_grid_3d3v, allocate_fields_3d

"""
    PhaseGrid3D3V{FT}

Metric and coordinate parameters for full 3D3V phase-space grid:
spatial ``(x, y, z)`` and velocity ``(v_x, v_y, v_z)``.
Passed by value (isbits) into GPU kernels.
"""
struct PhaseGrid3D3V{FT}
    xmin::FT
    dx::FT
    dx_inv::FT
    ymin::FT
    dy::FT
    dy_inv::FT
    zmin::FT
    dz::FT
    dz_inv::FT
    vmin::SVector{3, FT}
    dv::SVector{3, FT}
    dv_inv::SVector{3, FT}
    qm::FT          # Ion charge-to-mass ratio
    ch::FT          # Hyperbolic divergence cleaning wave speed
    cp::FT          # Parabolic divergence cleaning damping parameter
end

"""
    HybridFields3D{FTF, A <: AbstractArray{FTF, 6}}

Electromagnetic fields, divergence cleaning scalar potential, and macroscopic ion moments
defined on the 3D spatial grid.
Array dimensions: `(4, 4, 4, Nx, Ny, Nz)` matching the (4 × 4 × 4 = 64) 3D GLL nodes per spatial hexahedral element.
"""
struct HybridFields3D{FTF, A <: AbstractArray{FTF, 6}}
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
Adapt.@adapt_structure HybridFields3D

# Backwards-compatible constructor: the pre-M44 twelve-argument form leaves the
# anisotropic pressure arrays unallocated (isothermal closure).
HybridFields3D(Bx, By::A, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe) where {A} =
    HybridFields3D{eltype(Pe), A}(Bx, By, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe, nothing, nothing)

"""
    PhaseSpacePool3D3V

Contiguous memory pool for 6D phase-space spectral elements (x, y, z, vx, vy, vz).
Memory layout for `f`: `(4, 4, 4, 4, 4, 4, max_blocks)`:
`(vx, vy, vz, x, y, z)` GLL nodes inside the block, and the 7th index is the active block ID.
"""
struct PhaseSpacePool3D3V{
        A7 <: AbstractArray{<:AbstractFloat, 7},
        AI <: AbstractMatrix{Int32},
        A6 <: AbstractArray{<:AbstractFloat, 6},
    }
    f::A7
    f0::A7
    rhs::A7
    block_coords::AI     # (6, max_blocks): (ix, iy, iz, ivx, ivy, ivz)
    neighbors::AI        # (12, max_blocks): ±x, ±y, ±z, ±vx, ±vy, ±vz
    f_bc_x_left::A6      # Boundary flux storage: (4, 4, 4, 4, 4, max_blocks)
    f_bc_x_right::A6
    f_bc_y_left::A6
    f_bc_y_right::A6
    f_bc_z_left::A6
    f_bc_z_right::A6
end
Adapt.@adapt_structure PhaseSpacePool3D3V

"""
    allocate_fields_3d(backend, Nx, Ny, Nz; FTF=Float64)

Allocate all macroscopic 3D electromagnetic fields and moments on target backend.
"""
function allocate_fields_3d(
        backend, Nx::Integer, Ny::Integer, Nz::Integer;
        FTF::Type = Float64, P::Int = 4,
        electron_model::Symbol = :isothermal
    )
    anisotropic = electron_model !== :isothermal
    Bx = KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz)
    By = KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz)
    Bz = KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz)
    psi = KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz)
    Ex = KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz)
    Ey = KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz)
    Ez = KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz)
    n = KernelAbstractions.ones(backend, FTF, P, P, P, Nx, Ny, Nz)
    ux = KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz)
    uy = KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz)
    uz = KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz)
    Pe = KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz)
    Pe_par = anisotropic ? KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz) : nothing
    Pe_perp = anisotropic ? KernelAbstractions.zeros(backend, FTF, P, P, P, Nx, Ny, Nz) : nothing

    return HybridFields3D(Bx, By, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe, Pe_par, Pe_perp)
end

"""
    create_dense_grid_3d3v(backend; Nx, Ny, Nz, Nv, x_bounds, y_bounds, z_bounds, v_bounds, FT=Float64, FTF=Float64, qm=1.0, ch=1.0, cp=0.1, low_storage=false)

Create a dense 3D3V phase-space grid and allocate contiguous device memory.
"""
function create_dense_grid_3d3v(
        backend;
        Nx::Integer = 4,
        Ny::Integer = 4,
        Nz::Integer = 4,
        Nv::Union{Integer, NTuple{3, Integer}} = (4, 4, 4),
        x_bounds::NTuple{2, Real} = (0.0, 1.0),
        y_bounds::NTuple{2, Real} = (0.0, 1.0),
        z_bounds::NTuple{2, Real} = (0.0, 1.0),
        v_bounds::Union{NTuple{2, Real}, NTuple{3, NTuple{2, Real}}} = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        FT::Type{<:AbstractFloat} = Float64,
        FTF::Type{<:AbstractFloat} = Float64,
        qm::Real = 1.0,
        ch::Real = 1.0,
        cp::Real = 0.1,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_z::Bool = true,
        periodic_v::Bool = false,
        low_storage::Bool = false,
        P::Int = 4,
        Pv::Int = P,
        electron_model::Symbol = :isothermal
    )
    P >= 2 || throw(ArgumentError("P must be at least 2, got $P"))
    Pv >= 2 || throw(ArgumentError("Pv must be at least 2, got $Pv"))
    nvx, nvy, nvz = Nv isa Integer ? (Nv, Nv, Nv) : Nv
    vb = v_bounds isa NTuple{2, Real} ? (v_bounds, v_bounds, v_bounds) : v_bounds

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

    total_blocks = Nx * Ny * Nz * nvx * nvy * nvz
    n_bc_x = Ny * Nz * nvx * nvy * nvz
    n_bc_y = Nx * Nz * nvx * nvy * nvz
    n_bc_z = Nx * Ny * nvx * nvy * nvz

    f = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, P, total_blocks)
    f0 = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, P, total_blocks)
    rhs = low_storage ? KernelAbstractions.zeros(backend, FT, 0, 0, 0, 0, 0, 0, 0) :
        KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, P, total_blocks)

    f_bc_x_left = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, n_bc_x)
    f_bc_x_right = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, n_bc_x)
    f_bc_y_left = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, n_bc_y)
    f_bc_y_right = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, n_bc_y)
    f_bc_z_left = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, n_bc_z)
    f_bc_z_right = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, n_bc_z)

    block_coords_h = Matrix{Int32}(undef, 6, total_blocks)
    neighbors_h = zeros(Int32, 12, total_blocks)

    # 6D linear index helper
    linear_idx(ix, iy, iz, ivx, ivy, ivz) =
        ix + Nx * (iy - 1) + Nx * Ny * (iz - 1) +
        Nx * Ny * Nz * (ivx - 1) + Nx * Ny * Nz * nvx * (ivy - 1) + Nx * Ny * Nz * nvx * nvy * (ivz - 1)

    b = 1
    for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx, iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        block_coords_h[1, b] = Int32(ix)
        block_coords_h[2, b] = Int32(iy)
        block_coords_h[3, b] = Int32(iz)
        block_coords_h[4, b] = Int32(ivx)
        block_coords_h[5, b] = Int32(ivy)
        block_coords_h[6, b] = Int32(ivz)

        v_lin = (ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1))
        slot_x = Int32(iy + Ny * ((iz - 1) + Nz * v_lin))
        slot_y = Int32(ix + Nx * ((iz - 1) + Nz * v_lin))
        slot_z = Int32(ix + Nx * ((iy - 1) + Ny * v_lin))

        # 1. ±x neighbors (faces 1 & 2): nb > 0 interior/periodic, nb < 0 boundary ghost slot -nb
        ix_p = ix == Nx ? (periodic_x ? 1 : 0) : ix + 1
        ix_m = ix == 1 ? (periodic_x ? Nx : 0) : ix - 1
        neighbors_h[1, b] = ix_p == 0 ? -slot_x : Int32(linear_idx(ix_p, iy, iz, ivx, ivy, ivz))
        neighbors_h[2, b] = ix_m == 0 ? -slot_x : Int32(linear_idx(ix_m, iy, iz, ivx, ivy, ivz))

        # 2. ±y neighbors (faces 3 & 4)
        iy_p = iy == Ny ? (periodic_y ? 1 : 0) : iy + 1
        iy_m = iy == 1 ? (periodic_y ? Ny : 0) : iy - 1
        neighbors_h[3, b] = iy_p == 0 ? -slot_y : Int32(linear_idx(ix, iy_p, iz, ivx, ivy, ivz))
        neighbors_h[4, b] = iy_m == 0 ? -slot_y : Int32(linear_idx(ix, iy_m, iz, ivx, ivy, ivz))

        # 3. ±z neighbors (faces 5 & 6)
        iz_p = iz == Nz ? (periodic_z ? 1 : 0) : iz + 1
        iz_m = iz == 1 ? (periodic_z ? Nz : 0) : iz - 1
        neighbors_h[5, b] = iz_p == 0 ? -slot_z : Int32(linear_idx(ix, iy, iz_p, ivx, ivy, ivz))
        neighbors_h[6, b] = iz_m == 0 ? -slot_z : Int32(linear_idx(ix, iy, iz_m, ivx, ivy, ivz))

        # 4. ±vx neighbors (faces 7 & 8)
        ivx_p = ivx == nvx ? (periodic_v ? 1 : 0) : ivx + 1
        ivx_m = ivx == 1 ? (periodic_v ? nvx : 0) : ivx - 1
        neighbors_h[7, b] = ivx_p == 0 ? 0 : linear_idx(ix, iy, iz, ivx_p, ivy, ivz)
        neighbors_h[8, b] = ivx_m == 0 ? 0 : linear_idx(ix, iy, iz, ivx_m, ivy, ivz)

        # 5. ±vy neighbors (faces 9 & 10)
        ivy_p = ivy == nvy ? (periodic_v ? 1 : 0) : ivy + 1
        ivy_m = ivy == 1 ? (periodic_v ? nvy : 0) : ivy - 1
        neighbors_h[9, b] = ivy_p == 0 ? 0 : linear_idx(ix, iy, iz, ivx, ivy_p, ivz)
        neighbors_h[10, b] = ivy_m == 0 ? 0 : linear_idx(ix, iy, iz, ivx, ivy_m, ivz)

        # 6. ±vz neighbors (faces 11 & 12)
        ivz_p = ivz == nvz ? (periodic_v ? 1 : 0) : ivz + 1
        ivz_m = ivz == 1 ? (periodic_v ? nvz : 0) : ivz - 1
        neighbors_h[11, b] = ivz_p == 0 ? 0 : linear_idx(ix, iy, iz, ivx, ivy, ivz_p)
        neighbors_h[12, b] = ivz_m == 0 ? 0 : linear_idx(ix, iy, iz, ivx, ivy, ivz_m)

        b += 1
    end

    block_coords = KernelAbstractions.allocate(backend, Int32, 6, total_blocks)
    neighbors = KernelAbstractions.allocate(backend, Int32, 12, total_blocks)
    copyto!(block_coords, block_coords_h)
    copyto!(neighbors, neighbors_h)

    pool = PhaseSpacePool3D3V(
        f, f0, rhs, block_coords, neighbors,
        f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, f_bc_z_left, f_bc_z_right
    )
    fields = allocate_fields_3d(backend, Nx, Ny, Nz; FTF = FTF, P = P, electron_model = electron_model)
    free_list = KernelAbstractions.zeros(backend, Int32, 0)
    mgr = BlockManager(total_blocks, total_blocks, free_list)

    return (grid = grid, pool = pool, fields = fields, mgr = mgr)
end

end # module Grids3D
