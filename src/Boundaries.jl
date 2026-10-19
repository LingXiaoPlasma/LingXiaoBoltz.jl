module Boundaries

using StaticArrays
using ..BasisGLL
using ..Grids
using ..Grids2D: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids3D: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V

export BoundaryCondition1D, apply_boundary_conditions!,
    AbstractBoundaryCondition,
    PeriodicBoundary,
    OutflowBoundary,
    ConductingWallBoundary,
    InflowBoundary,
    DomainBoundaries2D,
    DomainBoundaries3D,
    apply_domain_boundaries_2d!,
    apply_domain_boundaries_2d_fields!,
    apply_domain_boundaries_3d!

"""
    BoundaryCondition1D

Specification of spatial boundary conditions for the 1D hybrid-Vlasov system.
Options for `left` and `right`:
- `:periodic`
- `:inflow` (requires `n_sw`, `u_sw`, `vth_sw`, `B_sw`)
- `:outflow` (zero-gradient)
- `:reflecting` (specular wall: vx -> -vx)
"""
struct BoundaryCondition1D{FT}
    left::Symbol
    right::Symbol
    # Inflow parameters
    n_sw::FT
    u_sw::SVector{3, FT}
    vth_sw::FT
    B_sw::SVector{2, FT} # (By, Bz) upstream
end

function BoundaryCondition1D(;
        left::Symbol = :periodic,
        right::Symbol = :periodic,
        n_sw::Real = 1.0,
        u_sw = (1.0, 0.0, 0.0),
        vth_sw::Real = 0.5,
        B_sw = (0.0, 0.0),
        FT::Type{<:AbstractFloat} = Float64
    )
    return BoundaryCondition1D{FT}(
        left,
        right,
        FT(n_sw),
        SVector{3, FT}(FT(u_sw[1]), FT(u_sw[2]), FT(u_sw[3])),
        FT(vth_sw),
        SVector{2, FT}(FT(B_sw[1]), FT(B_sw[2]))
    )
end

@inline function lagrange_basis4(xi_val::FT, xi_nodes::NTuple{4, FT}) where {FT}
    l1 = ((xi_val - xi_nodes[2]) * (xi_val - xi_nodes[3]) * (xi_val - xi_nodes[4])) /
        ((xi_nodes[1] - xi_nodes[2]) * (xi_nodes[1] - xi_nodes[3]) * (xi_nodes[1] - xi_nodes[4]))
    l2 = ((xi_val - xi_nodes[1]) * (xi_val - xi_nodes[3]) * (xi_val - xi_nodes[4])) /
        ((xi_nodes[2] - xi_nodes[1]) * (xi_nodes[2] - xi_nodes[3]) * (xi_nodes[2] - xi_nodes[4]))
    l3 = ((xi_val - xi_nodes[1]) * (xi_val - xi_nodes[2]) * (xi_val - xi_nodes[4])) /
        ((xi_nodes[3] - xi_nodes[1]) * (xi_nodes[3] - xi_nodes[2]) * (xi_nodes[3] - xi_nodes[4]))
    l4 = ((xi_val - xi_nodes[1]) * (xi_val - xi_nodes[2]) * (xi_val - xi_nodes[3])) /
        ((xi_nodes[4] - xi_nodes[1]) * (xi_nodes[4] - xi_nodes[2]) * (xi_nodes[4] - xi_nodes[3]))
    return (l1, l2, l3, l4)
end

"""
    apply_boundary_conditions!(fields, pool, basis, grid, bc)

Apply boundary conditions to fields and boundary elements.
Fills `pool.f_bc_left` and `pool.f_bc_right` for boundary faces, and enforces
boundary values on `fields.By` and `fields.Bz`.
"""
function apply_boundary_conditions!(
        fields::HybridFields1D{FTF},
        pool::PhaseSpacePool1D3V,
        basis::GLLBasis4{FT},
        grid::PhaseGrid1D3V{FT},
        bc::BoundaryCondition1D{FT}
    ) where {FTF, FT}
    Nx = size(fields.By, 2)
    total_blocks = size(pool.block_coords, 2)
    coords = pool.block_coords
    ξ = basis.ξ
    ξ_tuple = (ξ[1], ξ[2], ξ[3], ξ[4])

    # 1. Update electromagnetic field boundaries
    if bc.left == :inflow
        fields.By[1, 1] = FTF(bc.B_sw[1])
        fields.Bz[1, 1] = FTF(bc.B_sw[2])
    elseif bc.left == :outflow
        fields.By[1, 1] = fields.By[2, 1]
        fields.Bz[1, 1] = fields.Bz[2, 1]
    end

    if bc.right == :outflow
        fields.By[4, Nx] = fields.By[3, Nx]
        fields.Bz[4, Nx] = fields.Bz[3, Nx]
    elseif bc.right == :reflecting
        # Conducting wall: tangential magnetic field has zero normal gradient
        fields.By[4, Nx] = fields.By[3, Nx]
        fields.Bz[4, Nx] = fields.Bz[3, Nx]
    end

    # 2. Update phase-space boundary buffers
    # Determine nvx, nvy, nvz from block_coords
    nvx = Int(maximum(@view coords[2, :]))
    nvy = Int(maximum(@view coords[3, :]))
    nvz = Int(maximum(@view coords[4, :]))

    # Precalculate inflow constants
    vth2 = FT(2) * bc.vth_sw^2
    norm_const = FT(bc.n_sw / ((2 * π * bc.vth_sw^2)^1.5))
    u_sw = bc.u_sw

    for b in 1:total_blocks
        ix = Int(coords[1, b])
        ivx = Int(coords[2, b])
        ivy = Int(coords[3, b])
        ivz = Int(coords[4, b])

        # Left boundary face (ix == 1)
        if ix == 1 && bc.left != :periodic
            if bc.left == :inflow
                for δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                    if vx > zero(FT)
                        dist2 = (vx - u_sw[1])^2 + (vy - u_sw[2])^2 + (vz - u_sw[3])^2
                        pool.f_bc_left[β, γ, δ, b] = norm_const * exp(-dist2 / vth2)
                    else
                        pool.f_bc_left[β, γ, δ, b] = zero(FT)
                    end
                end
            elseif bc.left == :outflow
                for δ in 1:4, γ in 1:4, β in 1:4
                    pool.f_bc_left[β, γ, δ, b] = pool.f[β, γ, δ, 1, b]
                end
            end
        end

        # Right boundary face (ix == Nx)
        if ix == Nx && bc.right != :periodic
            if bc.right == :outflow
                for δ in 1:4, γ in 1:4, β in 1:4
                    pool.f_bc_right[β, γ, δ, b] = pool.f[β, γ, δ, 4, b]
                end
            elseif bc.right == :reflecting
                for δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    if vx < zero(FT)
                        # Specular reflection: look up f at -vx
                        target_vx = -vx
                        s = (target_vx - grid.vmin[1]) * grid.dv_inv[1]
                        if zero(FT) <= s <= FT(nvx)
                            target_ivx = clamp(floor(Int, s) + 1, 1, nvx)
                            xi_loc = clamp(FT(2) * (s - FT(target_ivx - 1)) - one(FT), -one(FT), one(FT))
                            l1, l2, l3, l4 = lagrange_basis4(xi_loc, ξ_tuple)

                            # Linear block index of the reflected state at ix == Nx
                            b_target = Nx + Nx * ((target_ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1)))
                            f_val = (
                                l1 * pool.f[1, γ, δ, 4, b_target] +
                                    l2 * pool.f[2, γ, δ, 4, b_target] +
                                    l3 * pool.f[3, γ, δ, 4, b_target] +
                                    l4 * pool.f[4, γ, δ, 4, b_target]
                            )
                            pool.f_bc_right[β, γ, δ, b] = max(zero(FT), f_val)
                        else
                            pool.f_bc_right[β, γ, δ, b] = zero(FT)
                        end
                    else
                        pool.f_bc_right[β, γ, δ, b] = pool.f[β, γ, δ, 4, b]
                    end
                end
            end
        end
    end

    return nothing
end

"""
    AbstractBoundaryCondition

Abstract supertype for directional boundary conditions in multi-dimensional domains.
"""
abstract type AbstractBoundaryCondition end

"""
    PeriodicBoundary <: AbstractBoundaryCondition

Periodic wrapping across opposing domain faces.
"""
struct PeriodicBoundary <: AbstractBoundaryCondition end

"""
    OutflowBoundary <: AbstractBoundaryCondition

Outflow / non-reflecting / zero-gradient boundary condition.
"""
struct OutflowBoundary <: AbstractBoundaryCondition end

"""
    ConductingWallBoundary <: AbstractBoundaryCondition

Conducting wall boundary: normal magnetic field perturbation zeroed, tangential electric field zeroed,
and specular reflection of charged particles.
"""
struct ConductingWallBoundary <: AbstractBoundaryCondition end

"""
    InflowBoundary{FT} <: AbstractBoundaryCondition

Super-Alfvénic plasma inflow boundary condition injecting shifted Maxwellian distribution
and external electromagnetic perturbation.
"""
struct InflowBoundary{FT} <: AbstractBoundaryCondition
    n0::FT
    u0::SVector{3, FT}
    T0::FT
    B1_ext::SVector{3, FT}
end

function InflowBoundary(;
        n0::Real = 1.0,
        u0 = (1.0, 0.0, 0.0),
        T0::Real = 0.5,
        B1_ext = (0.0, 0.0, 0.0),
        FT::Type = Float64
    )
    return InflowBoundary{FT}(
        FT(n0),
        SVector{3, FT}(FT(u0[1]), FT(u0[2]), FT(u0[3])),
        FT(T0),
        SVector{3, FT}(FT(B1_ext[1]), FT(B1_ext[2]), FT(B1_ext[3]))
    )
end

"""
    DomainBoundaries2D

Specification of directional boundary conditions on 2D domain faces:
- `x_min`, `x_max`: Boundary conditions on ``x = x_{\\min}`` and ``x = x_{\\max}``
- `y_min`, `y_max`: Boundary conditions on ``y = y_{\\min}`` and ``y = y_{\\max}``
"""
struct DomainBoundaries2D{BxL, BxR, ByL, ByR}
    x_min::BxL
    x_max::BxR
    y_min::ByL
    y_max::ByR
end

DomainBoundaries2D(;
    x_min::AbstractBoundaryCondition = PeriodicBoundary(),
    x_max::AbstractBoundaryCondition = PeriodicBoundary(),
    y_min::AbstractBoundaryCondition = PeriodicBoundary(),
    y_max::AbstractBoundaryCondition = PeriodicBoundary()
) = DomainBoundaries2D(x_min, x_max, y_min, y_max)

"""
    DomainBoundaries3D

Specification of directional boundary conditions on 3D domain faces:
- `x_min`, `x_max`: Faces at ``x = x_{\\min}`` and ``x = x_{\\max}``
- `y_min`, `y_max`: Faces at ``y = y_{\\min}`` and ``y = y_{\\max}``
- `z_min`, `z_max`: Faces at ``z = z_{\\min}`` and ``z = z_{\\max}``
"""
struct DomainBoundaries3D{BxL, BxR, ByL, ByR, BzL, BzR}
    x_min::BxL
    x_max::BxR
    y_min::ByL
    y_max::ByR
    z_min::BzL
    z_max::BzR
end

DomainBoundaries3D(;
    x_min::AbstractBoundaryCondition = PeriodicBoundary(),
    x_max::AbstractBoundaryCondition = PeriodicBoundary(),
    y_min::AbstractBoundaryCondition = PeriodicBoundary(),
    y_max::AbstractBoundaryCondition = PeriodicBoundary(),
    z_min::AbstractBoundaryCondition = PeriodicBoundary(),
    z_max::AbstractBoundaryCondition = PeriodicBoundary()
) = DomainBoundaries3D(x_min, x_max, y_min, y_max, z_min, z_max)

"""
    apply_domain_boundaries_2d_fields!(fields, bcs)

Apply directional domain boundary conditions to 2D electromagnetic fields:
- `x_min`: Inflow pinning to `B1_ext` and `Ez = -u0 × B1`, or Outflow zero-gradient
- `x_max`: Outflow zero-gradient or ConductingWall
- `y_min`, `y_max`: Inflow pinning or Outflow zero-gradient allowing bent field lines to exit freely
"""
function apply_domain_boundaries_2d_fields!(
        fields::HybridFields2D{FTF},
        bcs::DomainBoundaries2D
    ) where {FTF}
    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)

    # 1. X-min boundary
    if bcs.x_min isa InflowBoundary
        b_ext = bcs.x_min.B1_ext
        u0 = bcs.x_min.u0
        ez_inflow = -FTF(u0[1] * b_ext[2] - u0[2] * b_ext[1])
        for iy in 1:Ny, ay in 1:4
            fields.Bx[1, ay, 1, iy] = FTF(b_ext[1])
            fields.By[1, ay, 1, iy] = FTF(b_ext[2])
            fields.Bz[1, ay, 1, iy] = FTF(b_ext[3])
            fields.Ez[1, ay, 1, iy] = ez_inflow
        end
    elseif bcs.x_min isa OutflowBoundary
        for iy in 1:Ny, ay in 1:4
            fields.Bx[1, ay, 1, iy] = fields.Bx[2, ay, 1, iy]
            fields.By[1, ay, 1, iy] = fields.By[2, ay, 1, iy]
            fields.Bz[1, ay, 1, iy] = fields.Bz[2, ay, 1, iy]
        end
    end

    # 2. X-max boundary
    if bcs.x_max isa InflowBoundary
        b_ext = bcs.x_max.B1_ext
        for iy in 1:Ny, ay in 1:4
            fields.Bx[4, ay, Nx, iy] = FTF(b_ext[1])
            fields.By[4, ay, Nx, iy] = FTF(b_ext[2])
            fields.Bz[4, ay, Nx, iy] = FTF(b_ext[3])
        end
    elseif bcs.x_max isa OutflowBoundary
        for iy in 1:Ny, ay in 1:4
            fields.Bx[4, ay, Nx, iy] = fields.Bx[3, ay, Nx, iy]
            fields.By[4, ay, Nx, iy] = fields.By[3, ay, Nx, iy]
            fields.Bz[4, ay, Nx, iy] = fields.Bz[3, ay, Nx, iy]
        end
    elseif bcs.x_max isa ConductingWallBoundary
        for iy in 1:Ny, ay in 1:4
            fields.Bx[4, ay, Nx, iy] = zero(FTF)
            fields.By[4, ay, Nx, iy] = fields.By[3, ay, Nx, iy]
            fields.Bz[4, ay, Nx, iy] = fields.Bz[3, ay, Nx, iy]
            fields.Ey[4, ay, Nx, iy] = zero(FTF)
            fields.Ez[4, ay, Nx, iy] = zero(FTF)
        end
    end

    # 3. Y-min boundary
    if bcs.y_min isa InflowBoundary
        b_ext = bcs.y_min.B1_ext
        for ix in 1:Nx, ax in 1:4
            fields.Bx[ax, 1, ix, 1] = FTF(b_ext[1])
            fields.By[ax, 1, ix, 1] = FTF(b_ext[2])
            fields.Bz[ax, 1, ix, 1] = FTF(b_ext[3])
        end
    elseif bcs.y_min isa OutflowBoundary
        for ix in 1:Nx, ax in 1:4
            fields.Bx[ax, 1, ix, 1] = fields.Bx[ax, 2, ix, 1]
            fields.By[ax, 1, ix, 1] = fields.By[ax, 2, ix, 1]
            fields.Bz[ax, 1, ix, 1] = fields.Bz[ax, 2, ix, 1]
        end
    end

    # 4. Y-max boundary
    if bcs.y_max isa InflowBoundary
        b_ext = bcs.y_max.B1_ext
        for ix in 1:Nx, ax in 1:4
            fields.Bx[ax, 4, ix, Ny] = FTF(b_ext[1])
            fields.By[ax, 4, ix, Ny] = FTF(b_ext[2])
            fields.Bz[ax, 4, ix, Ny] = FTF(b_ext[3])
        end
    elseif bcs.y_max isa OutflowBoundary
        for ix in 1:Nx, ax in 1:4
            fields.Bx[ax, 4, ix, Ny] = fields.Bx[ax, 3, ix, Ny]
            fields.By[ax, 4, ix, Ny] = fields.By[ax, 3, ix, Ny]
            fields.Bz[ax, 4, ix, Ny] = fields.Bz[ax, 3, ix, Ny]
        end
    end

    return nothing
end

"""
    apply_domain_boundaries_2d!(fields, pool, basis, grid, bcs, n_active)

Apply directional domain boundary conditions to 2D hybrid fields and kinetic distribution function buffers.
"""
function apply_domain_boundaries_2d!(
        fields::HybridFields2D{FTF},
        pool::PhaseSpacePool2D3V,
        basis::GLLBasis4{FT},
        grid::PhaseGrid2D3V{FT},
        bcs::DomainBoundaries2D,
        n_active::Integer
    ) where {FTF, FT}
    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    ξ = basis.ξ
    coords = pool.block_coords

    # 1. Update Electromagnetic Field Boundaries
    apply_domain_boundaries_2d_fields!(fields, bcs)

    # 2. Update Kinetic Distribution Function Buffers
    norm_const_xmin = if bcs.x_min isa InflowBoundary
        n0 = bcs.x_min.n0
        u0 = bcs.x_min.u0
        T0 = bcs.x_min.T0
        vth2 = FT(2) * T0
        Nvx = maximum(@view coords[3, 1:n_active])
        Nvy = maximum(@view coords[4, 1:n_active])
        Nvz = maximum(@view coords[5, 1:n_active])
        qx = zero(FT)
        for ivx in 1:Nvx, β in 1:4
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
            qx += basis.w[β] * exp(-(vx - u0[1])^2 / vth2)
        end
        qx *= FT(0.5) * grid.dv[1]
        qy = zero(FT)
        for ivy in 1:Nvy, γ in 1:4
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
            qy += basis.w[γ] * exp(-(vy - u0[2])^2 / vth2)
        end
        qy *= FT(0.5) * grid.dv[2]
        qz = zero(FT)
        for ivz in 1:Nvz, δ in 1:4
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
            qz += basis.w[δ] * exp(-(vz - u0[3])^2 / vth2)
        end
        qz *= FT(0.5) * grid.dv[3]
        q_prod = qx * qy * qz
        q_prod > 1.0e-12 ? FT(n0 / q_prod) : FT(n0 / ((2 * π * T0)^1.5))
    else
        zero(FT)
    end

    norm_const_xmax = if bcs.x_max isa InflowBoundary
        n0 = bcs.x_max.n0
        u0 = bcs.x_max.u0
        T0 = bcs.x_max.T0
        vth2 = FT(2) * T0
        Nvx = maximum(@view coords[3, 1:n_active])
        Nvy = maximum(@view coords[4, 1:n_active])
        Nvz = maximum(@view coords[5, 1:n_active])
        qx = zero(FT)
        for ivx in 1:Nvx, β in 1:4
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
            qx += basis.w[β] * exp(-(vx - u0[1])^2 / vth2)
        end
        qx *= FT(0.5) * grid.dv[1]
        qy = zero(FT)
        for ivy in 1:Nvy, γ in 1:4
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
            qy += basis.w[γ] * exp(-(vy - u0[2])^2 / vth2)
        end
        qy *= FT(0.5) * grid.dv[2]
        qz = zero(FT)
        for ivz in 1:Nvz, δ in 1:4
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
            qz += basis.w[δ] * exp(-(vz - u0[3])^2 / vth2)
        end
        qz *= FT(0.5) * grid.dv[3]
        q_prod = qx * qy * qz
        q_prod > 1.0e-12 ? FT(n0 / q_prod) : FT(n0 / ((2 * π * T0)^1.5))
    else
        zero(FT)
    end

    for b in 1:n_active
        ix = Int(coords[1, b])
        iy = Int(coords[2, b])
        ivx = Int(coords[3, b])
        ivy = Int(coords[4, b])
        ivz = Int(coords[5, b])

        # Left X boundary face (ix == 1)
        if ix == 1 && !(bcs.x_min isa PeriodicBoundary)
            if bcs.x_min isa InflowBoundary
                u0 = bcs.x_min.u0
                T0 = bcs.x_min.T0
                vth2 = FT(2) * T0
                for ay in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    if vx > zero(FT)
                        dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                        pool.f_bc_x_left[β, γ, δ, ay, b] = norm_const_xmin * exp(-dist2 / vth2)
                    else
                        pool.f_bc_x_left[β, γ, δ, ay, b] = zero(FT)
                    end
                end
            elseif bcs.x_min isa OutflowBoundary
                for ay in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                    pool.f_bc_x_left[β, γ, δ, ay, b] = pool.f[β, γ, δ, 1, ay, b]
                end
            end
        end

        # Right X boundary face (ix == Nx)
        if ix == Nx && !(bcs.x_max isa PeriodicBoundary)
            if bcs.x_max isa InflowBoundary
                u0 = bcs.x_max.u0
                T0 = bcs.x_max.T0
                vth2 = FT(2) * T0
                for ay in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    if vx < zero(FT)
                        dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                        pool.f_bc_x_right[β, γ, δ, ay, b] = norm_const_xmax * exp(-dist2 / vth2)
                    else
                        pool.f_bc_x_right[β, γ, δ, ay, b] = zero(FT)
                    end
                end
            elseif bcs.x_max isa OutflowBoundary
                for ay in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                    pool.f_bc_x_right[β, γ, δ, ay, b] = pool.f[β, γ, δ, 4, ay, b]
                end
            end
        end

        # Bottom Y boundary face (iy == 1)
        if iy == 1 && !(bcs.y_min isa PeriodicBoundary)
            if bcs.y_min isa OutflowBoundary
                for ax in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                    pool.f_bc_y_left[β, γ, δ, ax, b] = pool.f[β, γ, δ, ax, 1, b]
                end
            end
        end

        # Top Y boundary face (iy == Ny)
        if iy == Ny && !(bcs.y_max isa PeriodicBoundary)
            if bcs.y_max isa OutflowBoundary
                for ax in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                    pool.f_bc_y_right[β, γ, δ, ax, b] = pool.f[β, γ, δ, ax, 4, b]
                end
            end
        end
    end

    return nothing
end

"""
    apply_domain_boundaries_3d!(Bx, By, Bz, psi, f, block_coords, basis, bcs, n_active; grid=nothing)

Apply directional domain boundary conditions to 3D fields and distribution function.
"""
function apply_domain_boundaries_3d!(
        Bx::AbstractArray{FTF, 6},
        By::AbstractArray{FTF, 6},
        Bz::AbstractArray{FTF, 6},
        psi::AbstractArray{FTF, 6},
        f::AbstractArray{FT, 7},
        block_coords::AbstractMatrix{<:Integer},
        basis::GLLBasis4{FT},
        bcs::DomainBoundaries3D,
        n_active::Integer;
        grid::Union{Nothing, PhaseGrid3D3V{FT}} = nothing
    ) where {FTF, FT}
    Nx, Ny, Nz = size(Bx, 4), size(Bx, 5), size(Bx, 6)

    # 1. Electromagnetic fields on X faces
    if bcs.x_min isa InflowBoundary
        b_ext = bcs.x_min.B1_ext
        for iz in 1:Nz, iy in 1:Ny, az in 1:4, ay in 1:4
            Bx[1, ay, az, 1, iy, iz] = FTF(b_ext[1])
            By[1, ay, az, 1, iy, iz] = FTF(b_ext[2])
            Bz[1, ay, az, 1, iy, iz] = FTF(b_ext[3])
        end
    elseif bcs.x_min isa OutflowBoundary
        for iz in 1:Nz, iy in 1:Ny, az in 1:4, ay in 1:4
            Bx[1, ay, az, 1, iy, iz] = Bx[2, ay, az, 1, iy, iz]
            By[1, ay, az, 1, iy, iz] = By[2, ay, az, 1, iy, iz]
            Bz[1, ay, az, 1, iy, iz] = Bz[2, ay, az, 1, iy, iz]
        end
    end

    if bcs.x_max isa InflowBoundary
        b_ext = bcs.x_max.B1_ext
        for iz in 1:Nz, iy in 1:Ny, az in 1:4, ay in 1:4
            Bx[4, ay, az, Nx, iy, iz] = FTF(b_ext[1])
            By[4, ay, az, Nx, iy, iz] = FTF(b_ext[2])
            Bz[4, ay, az, Nx, iy, iz] = FTF(b_ext[3])
        end
    elseif bcs.x_max isa OutflowBoundary
        for iz in 1:Nz, iy in 1:Ny, az in 1:4, ay in 1:4
            Bx[4, ay, az, Nx, iy, iz] = Bx[3, ay, az, Nx, iy, iz]
            By[4, ay, az, Nx, iy, iz] = By[3, ay, az, Nx, iy, iz]
            Bz[4, ay, az, Nx, iy, iz] = Bz[3, ay, az, Nx, iy, iz]
        end
    end

    # Y faces
    if bcs.y_min isa OutflowBoundary
        for iz in 1:Nz, ix in 1:Nx, az in 1:4, ax in 1:4
            Bx[ax, 1, az, ix, 1, iz] = Bx[ax, 2, az, ix, 1, iz]
            By[ax, 1, az, ix, 1, iz] = By[ax, 2, az, ix, 1, iz]
            Bz[ax, 1, az, ix, 1, iz] = Bz[ax, 2, az, ix, 1, iz]
        end
    end
    if bcs.y_max isa OutflowBoundary
        for iz in 1:Nz, ix in 1:Nx, az in 1:4, ax in 1:4
            Bx[ax, 4, az, ix, Ny, iz] = Bx[ax, 3, az, ix, Ny, iz]
            By[ax, 4, az, ix, Ny, iz] = By[ax, 3, az, ix, Ny, iz]
            Bz[ax, 4, az, ix, Ny, iz] = Bz[ax, 3, az, ix, Ny, iz]
        end
    end

    # Z faces
    if bcs.z_min isa OutflowBoundary
        for iy in 1:Ny, ix in 1:Nx, ay in 1:4, ax in 1:4
            Bx[ax, ay, 1, ix, iy, 1] = Bx[ax, ay, 2, ix, iy, 1]
            By[ax, ay, 1, ix, iy, 1] = By[ax, ay, 2, ix, iy, 1]
            Bz[ax, ay, 1, ix, iy, 1] = Bz[ax, ay, 2, ix, iy, 1]
        end
    end
    if bcs.z_max isa OutflowBoundary
        for iy in 1:Ny, ix in 1:Nx, ay in 1:4, ax in 1:4
            Bx[ax, ay, 4, ix, iy, Nz] = Bx[ax, ay, 3, ix, iy, Nz]
            By[ax, ay, 4, ix, iy, Nz] = By[ax, ay, 3, ix, iy, Nz]
            Bz[ax, ay, 4, ix, iy, Nz] = Bz[ax, ay, 3, ix, iy, Nz]
        end
    end

    # 2. Distribution function boundaries (if grid provided)
    if grid !== nothing
        ξ = basis.ξ
        if bcs.x_min isa InflowBoundary
            n0 = bcs.x_min.n0
            u0 = bcs.x_min.u0
            T0 = bcs.x_min.T0
            vth2 = FT(2) * T0
            Nvx = maximum(@view block_coords[4, 1:n_active])
            Nvy = maximum(@view block_coords[5, 1:n_active])
            Nvz = maximum(@view block_coords[6, 1:n_active])
            qx = zero(FT)
            for ivx in 1:Nvx, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                qx += basis.w[β] * exp(-(vx - u0[1])^2 / vth2)
            end
            qx *= FT(0.5) * grid.dv[1]
            qy = zero(FT)
            for ivy in 1:Nvy, γ in 1:4
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                qy += basis.w[γ] * exp(-(vy - u0[2])^2 / vth2)
            end
            qy *= FT(0.5) * grid.dv[2]
            qz = zero(FT)
            for ivz in 1:Nvz, δ in 1:4
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                qz += basis.w[δ] * exp(-(vz - u0[3])^2 / vth2)
            end
            qz *= FT(0.5) * grid.dv[3]
            q_prod = qx * qy * qz
            norm_const = q_prod > 1.0e-12 ? FT(n0 / q_prod) : FT(n0 / ((2 * π * T0)^1.5))
            for b in 1:n_active
                if block_coords[1, b] == 1
                    ivx = block_coords[4, b]
                    ivy = block_coords[5, b]
                    ivz = block_coords[6, b]
                    for az in 1:4, ay in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        if vx > zero(FT)
                            dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                            f[β, γ, δ, 1, ay, az, b] = norm_const * exp(-dist2 / vth2)
                        end
                    end
                end
            end
        end

        if bcs.x_max isa OutflowBoundary
            for b in 1:n_active
                if block_coords[1, b] == Nx
                    for az in 1:4, ay in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                        f[β, γ, δ, 4, ay, az, b] = f[β, γ, δ, 3, ay, az, b]
                    end
                end
            end
        end
    end

    return nothing
end

"""
    apply_domain_boundaries_3d!(fields, pool, basis, grid, bcs, n_active)

Convenience overload applying directional boundary conditions to 3D fields and pool.
"""
function apply_domain_boundaries_3d!(
        fields::HybridFields3D,
        pool::PhaseSpacePool3D3V,
        basis::GLLBasis4,
        grid::PhaseGrid3D3V,
        bcs::DomainBoundaries3D,
        n_active::Integer = size(pool.block_coords, 2)
    )
    return apply_domain_boundaries_3d!(
        fields.Bx, fields.By, fields.Bz, fields.psi,
        pool.f, pool.block_coords, basis, bcs, n_active;
        grid = grid
    )
end

end # module Boundaries
