module Boundaries

using StaticArrays
using ..BasisGLL
using ..Grids
using ..Grids: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V, ensure_bc_capacity!
using ..Grids: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using KernelAbstractions
using ..KernelsVlasovCPU: _use_native_cpu
using ..BackendServices: device_block_extents

export BoundaryCondition1D, apply_boundary_conditions!, apply_boundary_conditions_fields!,
    AbstractBoundaryCondition,
    PeriodicBoundary,
    OutflowBoundary,
    ConductingWallBoundary,
    InflowBoundary,
    DomainBoundaries2D,
    DomainBoundaries3D,
    apply_domain_boundaries_2d!,
    apply_domain_boundaries_2d_fields!,
    apply_domain_boundaries_3d!,
    apply_domain_boundaries_3d_fields!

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

const _VALID_BC_1D = (:periodic, :inflow, :outflow, :reflecting)

function BoundaryCondition1D(;
        left::Symbol = :periodic,
        right::Symbol = :periodic,
        n_sw::Real = 1.0,
        u_sw = (1.0, 0.0, 0.0),
        vth_sw::Real = 0.5,
        B_sw = (0.0, 0.0),
        FT::Type{<:AbstractFloat} = Float64
    )
    left in _VALID_BC_1D || throw(
        ArgumentError("invalid BoundaryCondition1D left = $(repr(left)); expected one of $_VALID_BC_1D")
    )
    right in _VALID_BC_1D || throw(
        ArgumentError("invalid BoundaryCondition1D right = $(repr(right)); expected one of $_VALID_BC_1D")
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
    apply_boundary_conditions_fields!(fields, bc)

Apply 1D outer electromagnetic field boundary conditions (`:inflow` pinning to `B_sw`,
`:outflow` and `:reflecting` zero-gradient on `By` and `Bz`) on host or device arrays.
Invoked at every Faraday sub-stage via `PostStage1D`, matching 2D/3D field boundary enforcement.
"""
function apply_boundary_conditions_fields!(
        fields::HybridFields1D{FTF},
        bc::BoundaryCondition1D
    ) where {FTF}
    if !_use_native_cpu(fields.By)
        return _bc_1d_fields_device!(fields, bc)
    end
    P, Nx = size(fields.By)
    if bc.left == :inflow
        fields.By[1, 1] = FTF(bc.B_sw[1])
        fields.Bz[1, 1] = FTF(bc.B_sw[2])
    elseif bc.left == :outflow || bc.left == :reflecting
        fields.By[1, 1] = fields.By[2, 1]
        fields.Bz[1, 1] = fields.Bz[2, 1]
    end

    if bc.right == :inflow
        fields.By[P, Nx] = FTF(bc.B_sw[1])
        fields.Bz[P, Nx] = FTF(bc.B_sw[2])
    elseif bc.right == :outflow || bc.right == :reflecting
        fields.By[P, Nx] = fields.By[P - 1, Nx]
        fields.Bz[P, Nx] = fields.Bz[P - 1, Nx]
    end
    return nothing
end

"""
    apply_boundary_conditions!(fields, pool, basis, grid, bc)

Apply boundary conditions to fields and boundary elements.
Fills `pool.f_bc_left` and `pool.f_bc_right` for boundary faces, and enforces
boundary values on `fields.By` and `fields.Bz`.
"""
@inline function _ghost_slot_1d(
        neighbors, dir::Int, b::Int, ivx::Int, ivy::Int, ivz::Int, nvx::Int, nvy::Int
    )
    nb = @inbounds neighbors[dir, b]
    nb < 0 && return Int(-nb)
    return 1 + (ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1))
end

@inline function _ghost_slot_2d(
        neighbors, dir::Int, b::Int, ax::Int,
        ix::Int, iy::Int, ivx::Int, ivy::Int, ivz::Int,
        Nx::Int, Ny::Int, nvx::Int, nvy::Int
    )
    nb = @inbounds neighbors[dir, b]
    nb < 0 && return Int(-nb)
    v_lin = (ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1))
    return ax == 1 ? (iy + Ny * v_lin) : (ix + Nx * v_lin)
end

function apply_boundary_conditions!(
        fields::HybridFields1D{FTF},
        pool::PhaseSpacePool1D3V,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid1D3V{FT},
        bc::BoundaryCondition1D{FT}
    ) where {P, FTF, FT}
    if !_use_native_cpu(pool.f, fields.By)
        return _bc_1d_device!(fields, pool, basis, grid, bc)
    end
    Nx = size(fields.By, 2)
    total_blocks = size(pool.block_coords, 2)
    coords = pool.block_coords
    neighbors = pool.neighbors
    ξ = basis.ξ

    # 1. Update electromagnetic field boundaries
    apply_boundary_conditions_fields!(fields, bc)
    (bc.left == :periodic && bc.right == :periodic) && return nothing

    # 2. Update phase-space boundary buffers
    # Determine nvx, nvy, nvz from block_coords
    nvx = Int(maximum(@view coords[2, :]))
    nvy = Int(maximum(@view coords[3, :]))
    nvz = Int(maximum(@view coords[4, :]))
    nv_tot = nvx * nvy * nvz
    if (bc.left != :periodic && size(pool.f_bc_left, 4) == 1 && nv_tot > 1) ||
            (bc.right != :periodic && size(pool.f_bc_right, 4) == 1 && nv_tot > 1)
        ensure_bc_capacity!(
            pool,
            (bc.left != :periodic ? nv_tot : 1, bc.right != :periodic ? nv_tot : 1)
        )
    end
    f_bc_left = pool.f_bc_left
    f_bc_right = pool.f_bc_right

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
            slot = _ghost_slot_1d(neighbors, 2, b, ivx, ivy, ivz, nvx, nvy)
            if bc.left == :inflow
                for δ in 1:P, γ in 1:P, β in 1:P
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                    if vx > zero(FT)
                        dist2 = (vx - u_sw[1])^2 + (vy - u_sw[2])^2 + (vz - u_sw[3])^2
                        f_bc_left[β, γ, δ, slot] = norm_const * exp(-dist2 / vth2)
                    else
                        f_bc_left[β, γ, δ, slot] = zero(FT)
                    end
                end
            elseif bc.left == :outflow
                for δ in 1:P, γ in 1:P, β in 1:P
                    f_bc_left[β, γ, δ, slot] = pool.f[β, γ, δ, 1, b]
                end
            elseif bc.left == :reflecting
                sym_vx = _is_symmetric_vaxis(grid.vmin[1], grid.dv[1], nvx)
                for δ in 1:P, γ in 1:P, β in 1:P
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    if vx > zero(FT)
                        if sym_vx
                            m_ivx = nvx + 1 - ivx
                            b_target = 1 + Nx * ((m_ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1)))
                            f_bc_left[β, γ, δ, slot] = pool.f[P + 1 - β, γ, δ, 1, b_target]
                        else
                            target_vx = -vx
                            s = (target_vx - grid.vmin[1]) * grid.dv_inv[1]
                            if zero(FT) <= s <= FT(nvx)
                                target_ivx = clamp(floor(Int, s) + 1, 1, nvx)
                                xi_loc = clamp(FT(2) * (s - FT(target_ivx - 1)) - one(FT), -one(FT), one(FT))
                                wts = _lagrange_weights(ξ, xi_loc)

                                b_target = 1 + Nx * ((target_ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1)))
                                f_val = zero(FT)
                                for k in 1:P
                                    f_val += wts[k] * pool.f[k, γ, δ, 1, b_target]
                                end
                                f_bc_left[β, γ, δ, slot] = max(zero(FT), f_val)
                            else
                                f_bc_left[β, γ, δ, slot] = zero(FT)
                            end
                        end
                    else
                        f_bc_left[β, γ, δ, slot] = pool.f[β, γ, δ, 1, b]
                    end
                end
            end
        end

        # Right boundary face (ix == Nx)
        if ix == Nx && bc.right != :periodic
            slot = _ghost_slot_1d(neighbors, 1, b, ivx, ivy, ivz, nvx, nvy)
            if bc.right == :inflow
                for δ in 1:P, γ in 1:P, β in 1:P
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                    if vx < zero(FT)
                        dist2 = (vx - u_sw[1])^2 + (vy - u_sw[2])^2 + (vz - u_sw[3])^2
                        f_bc_right[β, γ, δ, slot] = norm_const * exp(-dist2 / vth2)
                    else
                        f_bc_right[β, γ, δ, slot] = zero(FT)
                    end
                end
            elseif bc.right == :outflow
                for δ in 1:P, γ in 1:P, β in 1:P
                    f_bc_right[β, γ, δ, slot] = pool.f[β, γ, δ, P, b]
                end
            elseif bc.right == :reflecting
                sym_vx = _is_symmetric_vaxis(grid.vmin[1], grid.dv[1], nvx)
                for δ in 1:P, γ in 1:P, β in 1:P
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    if vx < zero(FT)
                        if sym_vx
                            m_ivx = nvx + 1 - ivx
                            b_target = Nx + Nx * ((m_ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1)))
                            f_bc_right[β, γ, δ, slot] = pool.f[P + 1 - β, γ, δ, P, b_target]
                        else
                            # Specular reflection: look up f at -vx
                            target_vx = -vx
                            s = (target_vx - grid.vmin[1]) * grid.dv_inv[1]
                            if zero(FT) <= s <= FT(nvx)
                                target_ivx = clamp(floor(Int, s) + 1, 1, nvx)
                                xi_loc = clamp(FT(2) * (s - FT(target_ivx - 1)) - one(FT), -one(FT), one(FT))
                                wts = _lagrange_weights(ξ, xi_loc)

                                # Linear block index of the reflected state at ix == Nx
                                b_target = Nx + Nx * ((target_ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1)))
                                f_val = zero(FT)
                                for k in 1:P
                                    f_val += wts[k] * pool.f[k, γ, δ, P, b_target]
                                end
                                f_bc_right[β, γ, δ, slot] = max(zero(FT), f_val)
                            else
                                f_bc_right[β, γ, δ, slot] = zero(FT)
                            end
                        end
                    else
                        f_bc_right[β, γ, δ, slot] = pool.f[β, γ, δ, P, b]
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
    shield_B0::Bool
    field_outflow::Bool
end

InflowBoundary{FT}(n0, u0, T0, B1_ext) where {FT} =
    InflowBoundary{FT}(FT(n0), SVector{3, FT}(u0), FT(T0), SVector{3, FT}(B1_ext), false, false)

function InflowBoundary(;
        n0::Real = 1.0,
        u0 = (1.0, 0.0, 0.0),
        T0::Real = 0.5,
        B1_ext = (0.0, 0.0, 0.0),
        shield_B0::Bool = false,
        field_outflow::Bool = false,
        FT::Type = Float64
    )
    return InflowBoundary{FT}(
        FT(n0),
        SVector{3, FT}(FT(u0[1]), FT(u0[2]), FT(u0[3])),
        FT(T0),
        SVector{3, FT}(FT(B1_ext[1]), FT(B1_ext[2]), FT(B1_ext[3])),
        shield_B0,
        field_outflow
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
        bcs::DomainBoundaries2D;
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing
    ) where {FTF}
    if !_use_native_cpu(fields.Bx)
        return _bc_2d_fields_device!(fields, bcs; B0x = B0x, B0y = B0y, B0z = B0z)
    end
    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    # Node count per direction; the arrays carry it, so no basis argument is needed.
    P = size(fields.Bx, 1)
    hi = size(fields.Bx, 2)

    # Run non-inflow faces first so active inflow faces win at corner nodes.
    for inflow_pass in (false, true)
        # 1. X-min boundary
        if !inflow_pass && ((bcs.x_min isa InflowBoundary && bcs.x_min.field_outflow) || bcs.x_min isa OutflowBoundary)
            for iy in 1:Ny, ay in 1:P
                fields.Bx[1, ay, 1, iy] = fields.Bx[2, ay, 1, iy]
                fields.By[1, ay, 1, iy] = fields.By[2, ay, 1, iy]
                fields.Bz[1, ay, 1, iy] = fields.Bz[2, ay, 1, iy]
                fields.psi[1, ay, 1, iy] = fields.psi[2, ay, 1, iy]
            end
        elseif !inflow_pass && bcs.x_min isa ConductingWallBoundary
            for iy in 1:Ny, ay in 1:P
                fields.Bx[1, ay, 1, iy] = zero(FTF)
                fields.By[1, ay, 1, iy] = fields.By[2, ay, 1, iy]
                fields.Bz[1, ay, 1, iy] = fields.Bz[2, ay, 1, iy]
                fields.psi[1, ay, 1, iy] = fields.psi[2, ay, 1, iy]
                fields.Ey[1, ay, 1, iy] = zero(FTF)
                fields.Ez[1, ay, 1, iy] = zero(FTF)
            end
        elseif inflow_pass && bcs.x_min isa InflowBoundary && !bcs.x_min.field_outflow
            bc = bcs.x_min
            b_ext = bc.B1_ext
            u0 = bc.u0
            ez_inflow = -FTF(u0[1] * b_ext[2] - u0[2] * b_ext[1])
            sh = bc.shield_B0
            for iy in 1:Ny, ay in 1:P
                fields.Bx[1, ay, 1, iy] = FTF(b_ext[1]) - (sh && B0x !== nothing ? FTF(B0x[1, ay, 1, iy]) : zero(FTF))
                fields.By[1, ay, 1, iy] = FTF(b_ext[2]) - (sh && B0y !== nothing ? FTF(B0y[1, ay, 1, iy]) : zero(FTF))
                fields.Bz[1, ay, 1, iy] = FTF(b_ext[3]) - (sh && B0z !== nothing ? FTF(B0z[1, ay, 1, iy]) : zero(FTF))
                fields.Ez[1, ay, 1, iy] = ez_inflow
            end
        end

        # 2. X-max boundary
        if !inflow_pass && ((bcs.x_max isa InflowBoundary && bcs.x_max.field_outflow) || bcs.x_max isa OutflowBoundary)
            for iy in 1:Ny, ay in 1:P
                fields.Bx[hi, ay, Nx, iy] = fields.Bx[hi - 1, ay, Nx, iy]
                fields.By[hi, ay, Nx, iy] = fields.By[hi - 1, ay, Nx, iy]
                fields.Bz[hi, ay, Nx, iy] = fields.Bz[hi - 1, ay, Nx, iy]
                fields.psi[hi, ay, Nx, iy] = fields.psi[hi - 1, ay, Nx, iy]
            end
        elseif !inflow_pass && bcs.x_max isa ConductingWallBoundary
            for iy in 1:Ny, ay in 1:P
                fields.Bx[hi, ay, Nx, iy] = zero(FTF)
                fields.By[hi, ay, Nx, iy] = fields.By[hi - 1, ay, Nx, iy]
                fields.Bz[hi, ay, Nx, iy] = fields.Bz[hi - 1, ay, Nx, iy]
                fields.psi[hi, ay, Nx, iy] = fields.psi[hi - 1, ay, Nx, iy]
                fields.Ey[hi, ay, Nx, iy] = zero(FTF)
                fields.Ez[hi, ay, Nx, iy] = zero(FTF)
            end
        elseif inflow_pass && bcs.x_max isa InflowBoundary && !bcs.x_max.field_outflow
            bc = bcs.x_max
            b_ext = bc.B1_ext
            u0 = bc.u0
            ez_inflow = -FTF(u0[1] * b_ext[2] - u0[2] * b_ext[1])
            sh = bc.shield_B0
            for iy in 1:Ny, ay in 1:P
                fields.Bx[hi, ay, Nx, iy] = FTF(b_ext[1]) - (sh && B0x !== nothing ? FTF(B0x[hi, ay, Nx, iy]) : zero(FTF))
                fields.By[hi, ay, Nx, iy] = FTF(b_ext[2]) - (sh && B0y !== nothing ? FTF(B0y[hi, ay, Nx, iy]) : zero(FTF))
                fields.Bz[hi, ay, Nx, iy] = FTF(b_ext[3]) - (sh && B0z !== nothing ? FTF(B0z[hi, ay, Nx, iy]) : zero(FTF))
                fields.Ez[hi, ay, Nx, iy] = ez_inflow
            end
        end

        # 3. Y-min boundary
        if !inflow_pass && ((bcs.y_min isa InflowBoundary && bcs.y_min.field_outflow) || bcs.y_min isa OutflowBoundary)
            for ix in 1:Nx, ax in 1:P
                fields.Bx[ax, 1, ix, 1] = fields.Bx[ax, 2, ix, 1]
                fields.By[ax, 1, ix, 1] = fields.By[ax, 2, ix, 1]
                fields.Bz[ax, 1, ix, 1] = fields.Bz[ax, 2, ix, 1]
                fields.psi[ax, 1, ix, 1] = fields.psi[ax, 2, ix, 1]
            end
        elseif !inflow_pass && bcs.y_min isa ConductingWallBoundary
            for ix in 1:Nx, ax in 1:P
                fields.Bx[ax, 1, ix, 1] = fields.Bx[ax, 2, ix, 1]
                fields.By[ax, 1, ix, 1] = zero(FTF)
                fields.Bz[ax, 1, ix, 1] = fields.Bz[ax, 2, ix, 1]
                fields.psi[ax, 1, ix, 1] = fields.psi[ax, 2, ix, 1]
                fields.Ex[ax, 1, ix, 1] = zero(FTF)
                fields.Ez[ax, 1, ix, 1] = zero(FTF)
            end
        elseif inflow_pass && bcs.y_min isa InflowBoundary && !bcs.y_min.field_outflow
            bc = bcs.y_min
            b_ext = bc.B1_ext
            u0 = bc.u0
            ez_inflow = -FTF(u0[1] * b_ext[2] - u0[2] * b_ext[1])
            sh = bc.shield_B0
            for ix in 1:Nx, ax in 1:P
                fields.Bx[ax, 1, ix, 1] = FTF(b_ext[1]) - (sh && B0x !== nothing ? FTF(B0x[ax, 1, ix, 1]) : zero(FTF))
                fields.By[ax, 1, ix, 1] = FTF(b_ext[2]) - (sh && B0y !== nothing ? FTF(B0y[ax, 1, ix, 1]) : zero(FTF))
                fields.Bz[ax, 1, ix, 1] = FTF(b_ext[3]) - (sh && B0z !== nothing ? FTF(B0z[ax, 1, ix, 1]) : zero(FTF))
                fields.Ez[ax, 1, ix, 1] = ez_inflow
            end
        end

        # 4. Y-max boundary
        if !inflow_pass && ((bcs.y_max isa InflowBoundary && bcs.y_max.field_outflow) || bcs.y_max isa OutflowBoundary)
            for ix in 1:Nx, ax in 1:P
                fields.Bx[ax, hi, ix, Ny] = fields.Bx[ax, hi - 1, ix, Ny]
                fields.By[ax, hi, ix, Ny] = fields.By[ax, hi - 1, ix, Ny]
                fields.Bz[ax, hi, ix, Ny] = fields.Bz[ax, hi - 1, ix, Ny]
                fields.psi[ax, hi, ix, Ny] = fields.psi[ax, hi - 1, ix, Ny]
            end
        elseif !inflow_pass && bcs.y_max isa ConductingWallBoundary
            for ix in 1:Nx, ax in 1:P
                fields.Bx[ax, hi, ix, Ny] = fields.Bx[ax, hi - 1, ix, Ny]
                fields.By[ax, hi, ix, Ny] = zero(FTF)
                fields.Bz[ax, hi, ix, Ny] = fields.Bz[ax, hi - 1, ix, Ny]
                fields.psi[ax, hi, ix, Ny] = fields.psi[ax, hi - 1, ix, Ny]
                fields.Ex[ax, hi, ix, Ny] = zero(FTF)
                fields.Ez[ax, hi, ix, Ny] = zero(FTF)
            end
        elseif inflow_pass && bcs.y_max isa InflowBoundary && !bcs.y_max.field_outflow
            bc = bcs.y_max
            b_ext = bc.B1_ext
            u0 = bc.u0
            ez_inflow = -FTF(u0[1] * b_ext[2] - u0[2] * b_ext[1])
            sh = bc.shield_B0
            for ix in 1:Nx, ax in 1:P
                fields.Bx[ax, hi, ix, Ny] = FTF(b_ext[1]) - (sh && B0x !== nothing ? FTF(B0x[ax, hi, ix, Ny]) : zero(FTF))
                fields.By[ax, hi, ix, Ny] = FTF(b_ext[2]) - (sh && B0y !== nothing ? FTF(B0y[ax, hi, ix, Ny]) : zero(FTF))
                fields.Bz[ax, hi, ix, Ny] = FTF(b_ext[3]) - (sh && B0z !== nothing ? FTF(B0z[ax, hi, ix, Ny]) : zero(FTF))
                fields.Ez[ax, hi, ix, Ny] = ez_inflow
            end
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
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT},
        bcs::DomainBoundaries2D,
        n_active::Integer;
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing
    ) where {P, FTF, FT}
    if !_use_native_cpu(pool.f, fields.Bx)
        return _bc_2d_device!(fields, pool, basis, grid, bcs, n_active; B0x = B0x, B0y = B0y, B0z = B0z)
    end
    Pv = size(pool.f, 1)
    if Pv == P
        return _apply_domain_boundaries_2d_host!(fields, pool, basis, basis, grid, bcs, n_active; B0x = B0x, B0y = B0y, B0z = B0z)
    elseif Pv == 2
        return _apply_domain_boundaries_2d_host!(fields, pool, basis, gll_basis(Val(2), FT), grid, bcs, n_active; B0x = B0x, B0y = B0y, B0z = B0z)
    elseif Pv == 3
        return _apply_domain_boundaries_2d_host!(fields, pool, basis, gll_basis(Val(3), FT), grid, bcs, n_active; B0x = B0x, B0y = B0y, B0z = B0z)
    elseif Pv == 4
        return _apply_domain_boundaries_2d_host!(fields, pool, basis, gll_basis(Val(4), FT), grid, bcs, n_active; B0x = B0x, B0y = B0y, B0z = B0z)
    elseif Pv == 5
        return _apply_domain_boundaries_2d_host!(fields, pool, basis, gll_basis(Val(5), FT), grid, bcs, n_active; B0x = B0x, B0y = B0y, B0z = B0z)
    end
    return _apply_domain_boundaries_2d_host!(fields, pool, basis, gll_basis(Val(Pv), FT), grid, bcs, n_active; B0x = B0x, B0y = B0y, B0z = B0z)
end

function _apply_domain_boundaries_2d_host!(
        fields::HybridFields2D{FTF},
        pool::PhaseSpacePool2D3V,
        basis::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::PhaseGrid2D3V{FT},
        bcs::DomainBoundaries2D,
        n_active::Integer;
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing
    ) where {P, Pv, FTF, FT}
    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    ξ = basis_v.ξ
    wv = basis_v.w
    coords = pool.block_coords

    # 1. Update Electromagnetic Field Boundaries
    apply_domain_boundaries_2d_fields!(fields, bcs; B0x = B0x, B0y = B0y, B0z = B0z)
    if bcs.x_min isa PeriodicBoundary && bcs.x_max isa PeriodicBoundary &&
            bcs.y_min isa PeriodicBoundary && bcs.y_max isa PeriodicBoundary
        return nothing
    end

    Nvx = Int(maximum(@view coords[3, 1:n_active]))
    Nvy = Int(maximum(@view coords[4, 1:n_active]))
    Nvz = Int(maximum(@view coords[5, 1:n_active]))
    nv_tot = Nvx * Nvy * Nvz
    nx_face = Ny * nv_tot
    ny_face = Nx * nv_tot
    if (!(bcs.x_min isa PeriodicBoundary) && size(pool.f_bc_x_left, 5) == 1 && nx_face > 1) ||
            (!(bcs.x_max isa PeriodicBoundary) && size(pool.f_bc_x_right, 5) == 1 && nx_face > 1) ||
            (!(bcs.y_min isa PeriodicBoundary) && size(pool.f_bc_y_left, 5) == 1 && ny_face > 1) ||
            (!(bcs.y_max isa PeriodicBoundary) && size(pool.f_bc_y_right, 5) == 1 && ny_face > 1)
        ensure_bc_capacity!(
            pool,
            (
                !(bcs.x_min isa PeriodicBoundary) ? nx_face : 1,
                !(bcs.x_max isa PeriodicBoundary) ? nx_face : 1,
                !(bcs.y_min isa PeriodicBoundary) ? ny_face : 1,
                !(bcs.y_max isa PeriodicBoundary) ? ny_face : 1,
            )
        )
    end
    neighbors = pool.neighbors
    f_bc_x_left = pool.f_bc_x_left
    f_bc_x_right = pool.f_bc_x_right
    f_bc_y_left = pool.f_bc_y_left
    f_bc_y_right = pool.f_bc_y_right

    # 2. Update Kinetic Distribution Function Buffers
    norm_const_xmin = bcs.x_min isa InflowBoundary ? _inflow_norm_2d(bcs.x_min, grid, basis_v, Nvx, Nvy, Nvz) : zero(FT)
    norm_const_xmax = bcs.x_max isa InflowBoundary ? _inflow_norm_2d(bcs.x_max, grid, basis_v, Nvx, Nvy, Nvz) : zero(FT)
    norm_const_ymin = bcs.y_min isa InflowBoundary ? _inflow_norm_2d(bcs.y_min, grid, basis_v, Nvx, Nvy, Nvz) : zero(FT)
    norm_const_ymax = bcs.y_max isa InflowBoundary ? _inflow_norm_2d(bcs.y_max, grid, basis_v, Nvx, Nvy, Nvz) : zero(FT)

    for b in 1:n_active
        ix = Int(coords[1, b])
        iy = Int(coords[2, b])
        ivx = Int(coords[3, b])
        ivy = Int(coords[4, b])
        ivz = Int(coords[5, b])

        # Left X boundary face (ix == 1)
        if ix == 1 && !(bcs.x_min isa PeriodicBoundary)
            slot = _ghost_slot_2d(neighbors, 2, b, 1, ix, iy, ivx, ivy, ivz, Nx, Ny, Nvx, Nvy)
            if bcs.x_min isa InflowBoundary
                u0 = SVector{3, FT}(bcs.x_min.u0)
                T0 = FT(bcs.x_min.T0)
                vth2 = FT(2) * T0
                for ay in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    if vx > zero(FT)
                        dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                        f_bc_x_left[β, γ, δ, ay, slot] = norm_const_xmin * exp(-dist2 / vth2)
                    else
                        f_bc_x_left[β, γ, δ, ay, slot] = zero(FT)
                    end
                end
            elseif bcs.x_min isa OutflowBoundary
                for ay in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    f_bc_x_left[β, γ, δ, ay, slot] = pool.f[β, γ, δ, 1, ay, b]
                end
            elseif bcs.x_min isa ConductingWallBoundary
                sym_vx = _is_symmetric_vaxis(grid.vmin[1], grid.dv[1], Nvx)
                for ay in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    if vx > zero(FT)
                        if sym_vx
                            m_ivx = Nvx + 1 - ivx
                            b_t = 1 + Nx * ((iy - 1) + Ny * ((m_ivx - 1) + Nvx * ((ivy - 1) + Nvy * (ivz - 1))))
                            f_bc_x_left[β, γ, δ, ay, slot] = pool.f[Pv + 1 - β, γ, δ, 1, ay, b_t]
                        else
                            s = (-vx - grid.vmin[1]) * grid.dv_inv[1]
                            if zero(FT) <= s <= FT(Nvx)
                                t_ivx = clamp(floor(Int, s) + 1, 1, Nvx)
                                xi_loc = clamp(FT(2) * (s - FT(t_ivx - 1)) - one(FT), -one(FT), one(FT))
                                wts = _lagrange_weights(ξ, xi_loc)
                                b_t = 1 + Nx * ((iy - 1) + Ny * ((t_ivx - 1) + Nvx * ((ivy - 1) + Nvy * (ivz - 1))))
                                f_val = zero(FT)
                                for k in 1:Pv
                                    f_val += wts[k] * pool.f[k, γ, δ, 1, ay, b_t]
                                end
                                f_bc_x_left[β, γ, δ, ay, slot] = max(zero(FT), f_val)
                            else
                                f_bc_x_left[β, γ, δ, ay, slot] = zero(FT)
                            end
                        end
                    else
                        f_bc_x_left[β, γ, δ, ay, slot] = pool.f[β, γ, δ, 1, ay, b]
                    end
                end
            end
        end

        # Right X boundary face (ix == Nx)
        if ix == Nx && !(bcs.x_max isa PeriodicBoundary)
            slot = _ghost_slot_2d(neighbors, 1, b, 1, ix, iy, ivx, ivy, ivz, Nx, Ny, Nvx, Nvy)
            if bcs.x_max isa InflowBoundary
                u0 = SVector{3, FT}(bcs.x_max.u0)
                T0 = FT(bcs.x_max.T0)
                vth2 = FT(2) * T0
                for ay in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    if vx < zero(FT)
                        dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                        f_bc_x_right[β, γ, δ, ay, slot] = norm_const_xmax * exp(-dist2 / vth2)
                    else
                        f_bc_x_right[β, γ, δ, ay, slot] = zero(FT)
                    end
                end
            elseif bcs.x_max isa OutflowBoundary
                for ay in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    f_bc_x_right[β, γ, δ, ay, slot] = pool.f[β, γ, δ, P, ay, b]
                end
            elseif bcs.x_max isa ConductingWallBoundary
                sym_vx = _is_symmetric_vaxis(grid.vmin[1], grid.dv[1], Nvx)
                for ay in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    if vx < zero(FT)
                        if sym_vx
                            m_ivx = Nvx + 1 - ivx
                            b_t = Nx + Nx * ((iy - 1) + Ny * ((m_ivx - 1) + Nvx * ((ivy - 1) + Nvy * (ivz - 1))))
                            f_bc_x_right[β, γ, δ, ay, slot] = pool.f[Pv + 1 - β, γ, δ, P, ay, b_t]
                        else
                            s = (-vx - grid.vmin[1]) * grid.dv_inv[1]
                            if zero(FT) <= s <= FT(Nvx)
                                t_ivx = clamp(floor(Int, s) + 1, 1, Nvx)
                                xi_loc = clamp(FT(2) * (s - FT(t_ivx - 1)) - one(FT), -one(FT), one(FT))
                                wts = _lagrange_weights(ξ, xi_loc)
                                b_t = Nx + Nx * ((iy - 1) + Ny * ((t_ivx - 1) + Nvx * ((ivy - 1) + Nvy * (ivz - 1))))
                                f_val = zero(FT)
                                for k in 1:Pv
                                    f_val += wts[k] * pool.f[k, γ, δ, P, ay, b_t]
                                end
                                f_bc_x_right[β, γ, δ, ay, slot] = max(zero(FT), f_val)
                            else
                                f_bc_x_right[β, γ, δ, ay, slot] = zero(FT)
                            end
                        end
                    else
                        f_bc_x_right[β, γ, δ, ay, slot] = pool.f[β, γ, δ, P, ay, b]
                    end
                end
            end
        end

        # Bottom Y boundary face (iy == 1)
        if iy == 1 && !(bcs.y_min isa PeriodicBoundary)
            slot = _ghost_slot_2d(neighbors, 4, b, 2, ix, iy, ivx, ivy, ivz, Nx, Ny, Nvx, Nvy)
            if bcs.y_min isa InflowBoundary
                u0 = SVector{3, FT}(bcs.y_min.u0)
                T0 = FT(bcs.y_min.T0)
                vth2 = FT(2) * T0
                for ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    if vy > zero(FT)
                        dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                        f_bc_y_left[β, γ, δ, ax, slot] = norm_const_ymin * exp(-dist2 / vth2)
                    else
                        f_bc_y_left[β, γ, δ, ax, slot] = pool.f[β, γ, δ, ax, 1, b]
                    end
                end
            elseif bcs.y_min isa OutflowBoundary
                for ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    f_bc_y_left[β, γ, δ, ax, slot] = pool.f[β, γ, δ, ax, 1, b]
                end
            elseif bcs.y_min isa ConductingWallBoundary
                sym_vy = _is_symmetric_vaxis(grid.vmin[2], grid.dv[2], Nvy)
                for ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    if vy > zero(FT)
                        if sym_vy
                            m_ivy = Nvy + 1 - ivy
                            b_t = ix + Nx * (0 + Ny * ((ivx - 1) + Nvx * ((m_ivy - 1) + Nvy * (ivz - 1))))
                            f_bc_y_left[β, γ, δ, ax, slot] = pool.f[β, Pv + 1 - γ, δ, ax, 1, b_t]
                        else
                            s = (-vy - grid.vmin[2]) * grid.dv_inv[2]
                            if zero(FT) <= s <= FT(Nvy)
                                t_ivy = clamp(floor(Int, s) + 1, 1, Nvy)
                                xi_loc = clamp(FT(2) * (s - FT(t_ivy - 1)) - one(FT), -one(FT), one(FT))
                                wts = _lagrange_weights(ξ, xi_loc)
                                b_t = ix + Nx * (0 + Ny * ((ivx - 1) + Nvx * ((t_ivy - 1) + Nvy * (ivz - 1))))
                                f_val = zero(FT)
                                for k in 1:Pv
                                    f_val += wts[k] * pool.f[β, k, δ, ax, 1, b_t]
                                end
                                f_bc_y_left[β, γ, δ, ax, slot] = max(zero(FT), f_val)
                            else
                                f_bc_y_left[β, γ, δ, ax, slot] = zero(FT)
                            end
                        end
                    else
                        f_bc_y_left[β, γ, δ, ax, slot] = pool.f[β, γ, δ, ax, 1, b]
                    end
                end
            end
        end

        # Top Y boundary face (iy == Ny)
        if iy == Ny && !(bcs.y_max isa PeriodicBoundary)
            slot = _ghost_slot_2d(neighbors, 3, b, 2, ix, iy, ivx, ivy, ivz, Nx, Ny, Nvx, Nvy)
            if bcs.y_max isa InflowBoundary
                u0 = SVector{3, FT}(bcs.y_max.u0)
                T0 = FT(bcs.y_max.T0)
                vth2 = FT(2) * T0
                for ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    if vy < zero(FT)
                        dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                        f_bc_y_right[β, γ, δ, ax, slot] = norm_const_ymax * exp(-dist2 / vth2)
                    else
                        f_bc_y_right[β, γ, δ, ax, slot] = pool.f[β, γ, δ, ax, P, b]
                    end
                end
            elseif bcs.y_max isa OutflowBoundary
                for ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    f_bc_y_right[β, γ, δ, ax, slot] = pool.f[β, γ, δ, ax, P, b]
                end
            elseif bcs.y_max isa ConductingWallBoundary
                sym_vy = _is_symmetric_vaxis(grid.vmin[2], grid.dv[2], Nvy)
                for ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    if vy < zero(FT)
                        if sym_vy
                            m_ivy = Nvy + 1 - ivy
                            b_t = ix + Nx * ((Ny - 1) + Ny * ((ivx - 1) + Nvx * ((m_ivy - 1) + Nvy * (ivz - 1))))
                            f_bc_y_right[β, γ, δ, ax, slot] = pool.f[β, Pv + 1 - γ, δ, ax, P, b_t]
                        else
                            s = (-vy - grid.vmin[2]) * grid.dv_inv[2]
                            if zero(FT) <= s <= FT(Nvy)
                                t_ivy = clamp(floor(Int, s) + 1, 1, Nvy)
                                xi_loc = clamp(FT(2) * (s - FT(t_ivy - 1)) - one(FT), -one(FT), one(FT))
                                wts = _lagrange_weights(ξ, xi_loc)
                                b_t = ix + Nx * ((Ny - 1) + Ny * ((ivx - 1) + Nvx * ((t_ivy - 1) + Nvy * (ivz - 1))))
                                f_val = zero(FT)
                                for k in 1:Pv
                                    f_val += wts[k] * pool.f[β, k, δ, ax, P, b_t]
                                end
                                f_bc_y_right[β, γ, δ, ax, slot] = max(zero(FT), f_val)
                            else
                                f_bc_y_right[β, γ, δ, ax, slot] = zero(FT)
                            end
                        end
                    else
                        f_bc_y_right[β, γ, δ, ax, slot] = pool.f[β, γ, δ, ax, P, b]
                    end
                end
            end
        end
    end

    return nothing
end

# ===========================================================================
# 3D domain boundaries: six independently configurable faces
# ===========================================================================

"""
    _inflow_norm(bc, grid, basis, nvx, nvy, nvz)

Quadrature normalisation of the shifted Maxwellian used by 3D inflow ghost states.  The
returned constant makes the discrete velocity-space integral of
`norm * exp(-|v - u0|^2 / (2 T0))` equal to the requested density `n0`, so that the
injected ghost state is consistent with the DG quadrature actually used by the kernels.
"""
function _inflow_norm(
        bc::InflowBoundary, grid::PhaseGrid3D3V{FT}, basis::GLLBasis{P, FT},
        nvx::Integer, nvy::Integer, nvz::Integer
    ) where {P, FT}
    u0 = SVector{3, FT}(bc.u0)
    T0 = FT(bc.T0)
    vth2 = FT(2) * T0
    ξ = basis.ξ
    w = basis.w

    qx = zero(FT)
    for ivx in 1:nvx, β in 1:P
        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
        qx += w[β] * exp(-(vx - u0[1])^2 / vth2)
    end
    qx *= FT(0.5) * grid.dv[1]

    qy = zero(FT)
    for ivy in 1:nvy, γ in 1:P
        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
        qy += w[γ] * exp(-(vy - u0[2])^2 / vth2)
    end
    qy *= FT(0.5) * grid.dv[2]

    qz = zero(FT)
    for ivz in 1:nvz, δ in 1:P
        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
        qz += w[δ] * exp(-(vz - u0[3])^2 / vth2)
    end
    qz *= FT(0.5) * grid.dv[3]

    q_prod = qx * qy * qz
    if q_prod > FT(1.0e-12)
        return FT(bc.n0 / q_prod)
    end
    return FT(bc.n0 / ((2 * π * T0)^1.5))
end

"""
    _lagrange_weights(ξ, x)

Lagrange interpolation weights of the `P` GLL nodes evaluated at `x ∈ [-1, 1]`.
Used to read the distribution function at the specularly reflected velocity node.
"""
@inline _is_symmetric_vaxis(vmin::FT, dv::FT, nv::Int) where {FT} =
    abs(FT(2) * vmin + dv * FT(nv)) <= FT(1.0e-5) * dv

@inline function _lagrange_weights(ξ::SVector{P, FT}, x::FT) where {P, FT}
    return ntuple(Val(P)) do k
        wk = one(FT)
        @inbounds for j in 1:P
            j == k && continue
            wk *= (x - ξ[j]) / (ξ[k] - ξ[j])
        end
        wk
    end
end

"""
    _mirror_cell(vt, vmin, dv_inv, nv)

Map a (reflected) normal velocity `vt` onto `(cell, local coordinate)`.  Returns
`(0, 0)` when `vt` falls outside the velocity domain.
"""
@inline function _mirror_cell(vt::FT, vmin::FT, dv_inv::FT, nv::Int) where {FT}
    s = (vt - vmin) * dv_inv + one(FT)
    if s < one(FT) || s > FT(nv + 1)
        return (0, zero(FT))
    end
    iv = clamp(floor(Int, s), 1, nv)
    xloc = clamp(FT(2) * (s - FT(iv)) - one(FT), -one(FT), one(FT))
    return (iv, xloc)
end

"""
    _block_index(Nx, Ny, Nz, nvx, nvy, nvz, ix, iy, iz, ivx, ivy, ivz)

Linear block index of the dense 3D3V layout produced by [`create_dense_grid_3d3v`](@ref).
"""
@inline function _block_index(
        Nx::Int, Ny::Int, Nz::Int, nvx::Int, nvy::Int, nvz::Int,
        ix::Int, iy::Int, iz::Int, ivx::Int, ivy::Int, ivz::Int
    )
    return ix + Nx * (iy - 1) + Nx * Ny * (iz - 1) +
        Nx * Ny * Nz * (ivx - 1) + Nx * Ny * Nz * nvx * (ivy - 1) +
        Nx * Ny * Nz * nvx * nvy * (ivz - 1)
end

"""
    _lookup_block_3d(coords, nblocks, Nx, Ny, Nz, nvx, nvy, nvz, ix, iy, iz, ivx, ivy, ivz)

Look up active 3D3V block `(ix, iy, iz, ivx, ivy, ivz)` in `1:nblocks`. Checks the O(1)
dense index first, then falls back to an O(log nblocks) binary search over the
lexicographically sorted active coordinates `coords[:, 1:nblocks]`. Returns `0` if inactive.
"""
@inline function _lookup_block_3d(
        coords, nblocks::Int,
        Nx::Int, Ny::Int, Nz::Int, nvx::Int, nvy::Int, nvz::Int,
        ix::Int, iy::Int, iz::Int, ivx::Int, ivy::Int, ivz::Int
    )
    bt = _block_index(Nx, Ny, Nz, nvx, nvy, nvz, ix, iy, iz, ivx, ivy, ivz)
    @inbounds if 1 <= bt <= nblocks &&
            coords[1, bt] == ix && coords[2, bt] == iy && coords[3, bt] == iz &&
            coords[4, bt] == ivx && coords[5, bt] == ivy && coords[6, bt] == ivz
        return bt
    end
    lo = 1
    hi = nblocks
    @inbounds while lo <= hi
        mid = (lo + hi) >>> 1
        c1 = Int(coords[1, mid])
        if c1 == 0
            hi = mid - 1
            continue
        end
        c2 = Int(coords[2, mid]); c3 = Int(coords[3, mid])
        c4 = Int(coords[4, mid]); c5 = Int(coords[5, mid]); c6 = Int(coords[6, mid])
        cmp = c1 != ix ? (c1 - ix) :
            c2 != iy ? (c2 - iy) :
            c3 != iz ? (c3 - iz) :
            c4 != ivx ? (c4 - ivx) :
            c5 != ivy ? (c5 - ivy) : (c6 - ivz)
        if cmp == 0
            return mid
        elseif cmp < 0
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return 0
end

"""
    _ghost_slot_3d(neighbors, dir, b, ax, ix, iy, iz, ivx, ivy, ivz, Nx, Ny, Nz, nvx, nvy)

Return the compact 1-based boundary ghost slot index into `f_bc_{x,y,z}_{left,right}` for
block `b` on face `dir` (`1..6` in `neighbors`). When `neighbors[dir, b] < 0`, returns `-neighbors[dir, b]`;
otherwise computes the 5D dense face index.
"""
@inline function _ghost_slot_3d(
        neighbors, dir::Int, b::Int, ax::Int,
        ix::Int, iy::Int, iz::Int, ivx::Int, ivy::Int, ivz::Int,
        Nx::Int, Ny::Int, Nz::Int, nvx::Int, nvy::Int
    )
    nb = @inbounds neighbors[dir, b]
    nb < 0 && return Int(-nb)
    v_lin = (ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1))
    if ax == 1
        return iy + Ny * ((iz - 1) + Nz * v_lin)
    elseif ax == 2
        return ix + Nx * ((iz - 1) + Nz * v_lin)
    else
        return ix + Nx * ((iy - 1) + Ny * v_lin)
    end
end

"""
    _ghost_plane_outflow!(buf, f, b, P, Val(V), Val(S), slot=b)

Zero-gradient ghost plane: copy the interior node adjacent to the face into the ghost
buffer at `slot`. `V` is the normal velocity axis (1 = vx, 2 = vy, 3 = vz) and `S` the face side
(-1 = low, +1 = high).
"""
@inline function _ghost_plane_outflow!(
        buf, f, b::Int, P::Int, ::Val{V}, ::Val{S}, slot::Int = b, Pv::Int = size(f, 1)
    ) where {V, S}
    face = S < 0 ? 1 : P
    if V === 1
        for az in 1:P, ay in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            buf[β, γ, δ, ay, az, slot] = f[β, γ, δ, face, ay, az, b]
        end
    elseif V === 2
        for az in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            buf[β, γ, δ, ax, az, slot] = f[β, γ, δ, ax, face, az, b]
        end
    else
        for ay in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            buf[β, γ, δ, ax, ay, slot] = f[β, γ, δ, ax, ay, face, b]
        end
    end
    return nothing
end

"""
    _ghost_plane_inflow!(buf, slot, ξ, grid, bc, iv, Val(V), Val(S), norm, P=Pv)

Inflow ghost plane: shifted Maxwellian for the incoming half of velocity space, zero for
the outgoing half (matching the 1D/2D inflow convention).
"""
@inline function _ghost_plane_inflow!(
        buf, slot::Int, ξ::SVector{Pv, FT}, grid::PhaseGrid3D3V{FT},
        bc::InflowBoundary, iv::NTuple{3, Int}, ::Val{V}, ::Val{S}, norm::FT, P::Int = Pv
    ) where {Pv, FT, V, S}
    u0 = SVector{3, FT}(bc.u0)
    inv2T = one(FT) / (FT(2) * FT(bc.T0))
    v0 = (
        grid.vmin[1] + grid.dv[1] * FT(iv[1] - 1),
        grid.vmin[2] + grid.dv[2] * FT(iv[2] - 1),
        grid.vmin[3] + grid.dv[3] * FT(iv[3] - 1),
    )
    h = (FT(0.5) * grid.dv[1], FT(0.5) * grid.dv[2], FT(0.5) * grid.dv[3])

    if V === 1
        for az in 1:P, ay in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            vx = v0[1] + h[1] * (ξ[β] + one(FT))
            if S < 0 ? vx > zero(FT) : vx < zero(FT)
                vy = v0[2] + h[2] * (ξ[γ] + one(FT))
                vz = v0[3] + h[3] * (ξ[δ] + one(FT))
                d2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                buf[β, γ, δ, ay, az, slot] = norm * exp(-d2 * inv2T)
            else
                buf[β, γ, δ, ay, az, slot] = zero(FT)
            end
        end
    elseif V === 2
        for az in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            vy = v0[2] + h[2] * (ξ[γ] + one(FT))
            if S < 0 ? vy > zero(FT) : vy < zero(FT)
                vx = v0[1] + h[1] * (ξ[β] + one(FT))
                vz = v0[3] + h[3] * (ξ[δ] + one(FT))
                d2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                buf[β, γ, δ, ax, az, slot] = norm * exp(-d2 * inv2T)
            else
                buf[β, γ, δ, ax, az, slot] = zero(FT)
            end
        end
    else
        for ay in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            vz = v0[3] + h[3] * (ξ[δ] + one(FT))
            if S < 0 ? vz > zero(FT) : vz < zero(FT)
                vx = v0[1] + h[1] * (ξ[β] + one(FT))
                vy = v0[2] + h[2] * (ξ[γ] + one(FT))
                d2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                buf[β, γ, δ, ax, ay, slot] = norm * exp(-d2 * inv2T)
            else
                buf[β, γ, δ, ax, ay, slot] = zero(FT)
            end
        end
    end
    return nothing
end

"""
    _ghost_plane_wall!(buf, f, coords, basis_v, grid, b, iv, N, nv, nblocks, Val(V), Val(S), slot=b, P=size(f, 4))

Conducting-wall ghost plane: specular reflection of the incoming normal velocity,
`f_ghost(v_n) = f(-v_n)`, evaluated by Lagrange interpolation inside the mirrored velocity
cell; the outgoing half reuses the interior trace. Negative interpolants are clipped to
zero to preserve positivity.
"""
@inline function _ghost_plane_wall!(
        buf, f, coords, basis_v::GLLBasis{Pv, FT}, grid::PhaseGrid3D3V{FT}, b::Int,
        iv::NTuple{3, Int}, N::NTuple{3, Int}, nv::NTuple{3, Int}, nblocks::Int,
        ::Val{V}, ::Val{S}, slot::Int = b, P::Int = size(f, 4)
    ) where {Pv, FT, V, S}
    ξ = basis_v.ξ
    face = S < 0 ? 1 : P
    hi = S > 0
    Nx, Ny, Nz = N
    nvx, nvy, nvz = nv
    ix, iy, iz = Int(coords[1, b]), Int(coords[2, b]), Int(coords[3, b])
    ivx, ivy, ivz = iv

    if V === 1
        v0 = grid.vmin[1] + grid.dv[1] * FT(ivx - 1)
        h = FT(0.5) * grid.dv[1]
        sym_v = _is_symmetric_vaxis(grid.vmin[1], grid.dv[1], nvx)
        for az in 1:P, ay in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            vn = v0 + h * (ξ[β] + one(FT))
            incoming = hi ? vn < zero(FT) : vn > zero(FT)
            if incoming
                if sym_v
                    bt = _lookup_block_3d(coords, nblocks, Nx, Ny, Nz, nvx, nvy, nvz, ix, iy, iz, nvx + 1 - ivx, ivy, ivz)
                    buf[β, γ, δ, ay, az, slot] = bt != 0 ? f[Pv + 1 - β, γ, δ, face, ay, az, bt] : zero(FT)
                else
                    val = zero(FT)
                    ivt, xl = _mirror_cell(-vn, grid.vmin[1], grid.dv_inv[1], nvx)
                    if ivt != 0
                        bt = _lookup_block_3d(coords, nblocks, Nx, Ny, Nz, nvx, nvy, nvz, ix, iy, iz, ivt, ivy, ivz)
                        if bt != 0
                            wts = _lagrange_weights(ξ, xl)
                            for k in 1:Pv
                                val += wts[k] * f[k, γ, δ, face, ay, az, bt]
                            end
                        end
                    end
                    buf[β, γ, δ, ay, az, slot] = max(zero(FT), val)
                end
            else
                buf[β, γ, δ, ay, az, slot] = f[β, γ, δ, face, ay, az, b]
            end
        end
    elseif V === 2
        v0 = grid.vmin[2] + grid.dv[2] * FT(ivy - 1)
        h = FT(0.5) * grid.dv[2]
        sym_v = _is_symmetric_vaxis(grid.vmin[2], grid.dv[2], nvy)
        for az in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            vn = v0 + h * (ξ[γ] + one(FT))
            incoming = hi ? vn < zero(FT) : vn > zero(FT)
            if incoming
                if sym_v
                    bt = _lookup_block_3d(coords, nblocks, Nx, Ny, Nz, nvx, nvy, nvz, ix, iy, iz, ivx, nvy + 1 - ivy, ivz)
                    buf[β, γ, δ, ax, az, slot] = bt != 0 ? f[β, Pv + 1 - γ, δ, ax, face, az, bt] : zero(FT)
                else
                    val = zero(FT)
                    ivt, xl = _mirror_cell(-vn, grid.vmin[2], grid.dv_inv[2], nvy)
                    if ivt != 0
                        bt = _lookup_block_3d(coords, nblocks, Nx, Ny, Nz, nvx, nvy, nvz, ix, iy, iz, ivx, ivt, ivz)
                        if bt != 0
                            wts = _lagrange_weights(ξ, xl)
                            for k in 1:Pv
                                val += wts[k] * f[β, k, δ, ax, face, az, bt]
                            end
                        end
                    end
                    buf[β, γ, δ, ax, az, slot] = max(zero(FT), val)
                end
            else
                buf[β, γ, δ, ax, az, slot] = f[β, γ, δ, ax, face, az, b]
            end
        end
    else
        v0 = grid.vmin[3] + grid.dv[3] * FT(ivz - 1)
        h = FT(0.5) * grid.dv[3]
        sym_v = _is_symmetric_vaxis(grid.vmin[3], grid.dv[3], nvz)
        for ay in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            vn = v0 + h * (ξ[δ] + one(FT))
            incoming = hi ? vn < zero(FT) : vn > zero(FT)
            if incoming
                if sym_v
                    bt = _lookup_block_3d(coords, nblocks, Nx, Ny, Nz, nvx, nvy, nvz, ix, iy, iz, ivx, ivy, nvz + 1 - ivz)
                    buf[β, γ, δ, ax, ay, slot] = bt != 0 ? f[β, γ, Pv + 1 - δ, ax, ay, face, bt] : zero(FT)
                else
                    val = zero(FT)
                    ivt, xl = _mirror_cell(-vn, grid.vmin[3], grid.dv_inv[3], nvz)
                    if ivt != 0
                        bt = _lookup_block_3d(coords, nblocks, Nx, Ny, Nz, nvx, nvy, nvz, ix, iy, iz, ivx, ivy, ivt)
                        if bt != 0
                            wts = _lagrange_weights(ξ, xl)
                            for k in 1:Pv
                                val += wts[k] * f[β, γ, k, ax, ay, face, bt]
                            end
                        end
                    end
                    buf[β, γ, δ, ax, ay, slot] = max(zero(FT), val)
                end
            else
                buf[β, γ, δ, ax, ay, slot] = f[β, γ, δ, ax, ay, face, b]
            end
        end
    end
    return nothing
end

"""
    apply_domain_boundaries_3d_fields!(fields, bcs)

Apply directional boundary conditions to the 3D electromagnetic fields and to the
divergence-cleaning potential.  Each of the six faces accepts

- `PeriodicBoundary`: nothing to do, the neighbour tables already wrap around;
- `InflowBoundary`: pin `B = B1_ext` and the tangential `E = -u0 × B1`, zero-gradient `psi`;
- `OutflowBoundary`: zero-gradient copy of the adjacent interior node;
- `ConductingWallBoundary`: zero normal `B`, zero tangential `E`, zero-gradient tangential
  `B` and `psi`.

Only the outermost node of each face is pinned, matching the nodal-DG convention of the 2D
field boundary routine.
"""
function apply_domain_boundaries_3d_fields!(
        fields::HybridFields3D{FTF},
        bcs::DomainBoundaries3D
    ) where {FTF}
    if !_use_native_cpu(fields.Bx)
        return _bc_3d_fields_device!(fields, bcs)
    end
    Bx, By, Bz, psi = fields.Bx, fields.By, fields.Bz, fields.psi
    Ex, Ey, Ez = fields.Ex, fields.Ey, fields.Ez
    P = size(Bx, 1)
    Nx, Ny, Nz = size(Bx, 4), size(Bx, 5), size(Bx, 6)
    lo = 1
    hi = P
    i_lo = 2
    i_hi = P - 1

    # ---- x faces ---------------------------------------------------------
    if bcs.x_min isa InflowBoundary
        b1 = bcs.x_min.B1_ext
        u0 = bcs.x_min.u0
        ey = -FTF(u0[3] * b1[1] - u0[1] * b1[3])
        ez = -FTF(u0[1] * b1[2] - u0[2] * b1[1])
        for iz in 1:Nz, iy in 1:Ny, az in 1:P, ay in 1:P
            Bx[lo, ay, az, 1, iy, iz] = FTF(b1[1])
            By[lo, ay, az, 1, iy, iz] = FTF(b1[2])
            Bz[lo, ay, az, 1, iy, iz] = FTF(b1[3])
            Ey[lo, ay, az, 1, iy, iz] = ey
            Ez[lo, ay, az, 1, iy, iz] = ez
        end
    elseif bcs.x_min isa Union{OutflowBoundary, ConductingWallBoundary}
        wall = bcs.x_min isa ConductingWallBoundary
        for iz in 1:Nz, iy in 1:Ny, az in 1:P, ay in 1:P
            Bx[lo, ay, az, 1, iy, iz] = wall ? zero(FTF) : Bx[i_lo, ay, az, 1, iy, iz]
            By[lo, ay, az, 1, iy, iz] = By[i_lo, ay, az, 1, iy, iz]
            Bz[lo, ay, az, 1, iy, iz] = Bz[i_lo, ay, az, 1, iy, iz]
            psi[lo, ay, az, 1, iy, iz] = psi[i_lo, ay, az, 1, iy, iz]
            if wall
                Ey[lo, ay, az, 1, iy, iz] = zero(FTF)
                Ez[lo, ay, az, 1, iy, iz] = zero(FTF)
            end
        end
    end

    if bcs.x_max isa InflowBoundary
        b1 = bcs.x_max.B1_ext
        u0 = bcs.x_max.u0
        ey = -FTF(u0[3] * b1[1] - u0[1] * b1[3])
        ez = -FTF(u0[1] * b1[2] - u0[2] * b1[1])
        for iz in 1:Nz, iy in 1:Ny, az in 1:P, ay in 1:P
            Bx[hi, ay, az, Nx, iy, iz] = FTF(b1[1])
            By[hi, ay, az, Nx, iy, iz] = FTF(b1[2])
            Bz[hi, ay, az, Nx, iy, iz] = FTF(b1[3])
            Ey[hi, ay, az, Nx, iy, iz] = ey
            Ez[hi, ay, az, Nx, iy, iz] = ez
        end
    elseif bcs.x_max isa Union{OutflowBoundary, ConductingWallBoundary}
        wall = bcs.x_max isa ConductingWallBoundary
        for iz in 1:Nz, iy in 1:Ny, az in 1:P, ay in 1:P
            Bx[hi, ay, az, Nx, iy, iz] = wall ? zero(FTF) : Bx[i_hi, ay, az, Nx, iy, iz]
            By[hi, ay, az, Nx, iy, iz] = By[i_hi, ay, az, Nx, iy, iz]
            Bz[hi, ay, az, Nx, iy, iz] = Bz[i_hi, ay, az, Nx, iy, iz]
            psi[hi, ay, az, Nx, iy, iz] = psi[i_hi, ay, az, Nx, iy, iz]
            if wall
                Ey[hi, ay, az, Nx, iy, iz] = zero(FTF)
                Ez[hi, ay, az, Nx, iy, iz] = zero(FTF)
            end
        end
    end

    # ---- y faces ---------------------------------------------------------
    if bcs.y_min isa InflowBoundary
        b1 = bcs.y_min.B1_ext
        u0 = bcs.y_min.u0
        ex = -FTF(u0[2] * b1[3] - u0[3] * b1[2])
        ez = -FTF(u0[1] * b1[2] - u0[2] * b1[1])
        for iz in 1:Nz, ix in 1:Nx, az in 1:P, ax in 1:P
            Bx[ax, lo, az, ix, 1, iz] = FTF(b1[1])
            By[ax, lo, az, ix, 1, iz] = FTF(b1[2])
            Bz[ax, lo, az, ix, 1, iz] = FTF(b1[3])
            Ex[ax, lo, az, ix, 1, iz] = ex
            Ez[ax, lo, az, ix, 1, iz] = ez
        end
    elseif bcs.y_min isa Union{OutflowBoundary, ConductingWallBoundary}
        wall = bcs.y_min isa ConductingWallBoundary
        for iz in 1:Nz, ix in 1:Nx, az in 1:P, ax in 1:P
            Bx[ax, lo, az, ix, 1, iz] = Bx[ax, i_lo, az, ix, 1, iz]
            By[ax, lo, az, ix, 1, iz] = wall ? zero(FTF) : By[ax, i_lo, az, ix, 1, iz]
            Bz[ax, lo, az, ix, 1, iz] = Bz[ax, i_lo, az, ix, 1, iz]
            psi[ax, lo, az, ix, 1, iz] = psi[ax, i_lo, az, ix, 1, iz]
            if wall
                Ex[ax, lo, az, ix, 1, iz] = zero(FTF)
                Ez[ax, lo, az, ix, 1, iz] = zero(FTF)
            end
        end
    end

    if bcs.y_max isa InflowBoundary
        b1 = bcs.y_max.B1_ext
        u0 = bcs.y_max.u0
        ex = -FTF(u0[2] * b1[3] - u0[3] * b1[2])
        ez = -FTF(u0[1] * b1[2] - u0[2] * b1[1])
        for iz in 1:Nz, ix in 1:Nx, az in 1:P, ax in 1:P
            Bx[ax, hi, az, ix, Ny, iz] = FTF(b1[1])
            By[ax, hi, az, ix, Ny, iz] = FTF(b1[2])
            Bz[ax, hi, az, ix, Ny, iz] = FTF(b1[3])
            Ex[ax, hi, az, ix, Ny, iz] = ex
            Ez[ax, hi, az, ix, Ny, iz] = ez
        end
    elseif bcs.y_max isa Union{OutflowBoundary, ConductingWallBoundary}
        wall = bcs.y_max isa ConductingWallBoundary
        for iz in 1:Nz, ix in 1:Nx, az in 1:P, ax in 1:P
            Bx[ax, hi, az, ix, Ny, iz] = Bx[ax, i_hi, az, ix, Ny, iz]
            By[ax, hi, az, ix, Ny, iz] = wall ? zero(FTF) : By[ax, i_hi, az, ix, Ny, iz]
            Bz[ax, hi, az, ix, Ny, iz] = Bz[ax, i_hi, az, ix, Ny, iz]
            psi[ax, hi, az, ix, Ny, iz] = psi[ax, i_hi, az, ix, Ny, iz]
            if wall
                Ex[ax, hi, az, ix, Ny, iz] = zero(FTF)
                Ez[ax, hi, az, ix, Ny, iz] = zero(FTF)
            end
        end
    end

    # ---- z faces ---------------------------------------------------------
    if bcs.z_min isa InflowBoundary
        b1 = bcs.z_min.B1_ext
        u0 = bcs.z_min.u0
        ex = -FTF(u0[2] * b1[3] - u0[3] * b1[2])
        ey = -FTF(u0[3] * b1[1] - u0[1] * b1[3])
        for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
            Bx[ax, ay, lo, ix, iy, 1] = FTF(b1[1])
            By[ax, ay, lo, ix, iy, 1] = FTF(b1[2])
            Bz[ax, ay, lo, ix, iy, 1] = FTF(b1[3])
            Ex[ax, ay, lo, ix, iy, 1] = ex
            Ey[ax, ay, lo, ix, iy, 1] = ey
        end
    elseif bcs.z_min isa Union{OutflowBoundary, ConductingWallBoundary}
        wall = bcs.z_min isa ConductingWallBoundary
        for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
            Bx[ax, ay, lo, ix, iy, 1] = Bx[ax, ay, i_lo, ix, iy, 1]
            By[ax, ay, lo, ix, iy, 1] = By[ax, ay, i_lo, ix, iy, 1]
            Bz[ax, ay, lo, ix, iy, 1] = wall ? zero(FTF) : Bz[ax, ay, i_lo, ix, iy, 1]
            psi[ax, ay, lo, ix, iy, 1] = psi[ax, ay, i_lo, ix, iy, 1]
            if wall
                Ex[ax, ay, lo, ix, iy, 1] = zero(FTF)
                Ey[ax, ay, lo, ix, iy, 1] = zero(FTF)
            end
        end
    end

    if bcs.z_max isa InflowBoundary
        b1 = bcs.z_max.B1_ext
        u0 = bcs.z_max.u0
        ex = -FTF(u0[2] * b1[3] - u0[3] * b1[2])
        ey = -FTF(u0[3] * b1[1] - u0[1] * b1[3])
        for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
            Bx[ax, ay, hi, ix, iy, Nz] = FTF(b1[1])
            By[ax, ay, hi, ix, iy, Nz] = FTF(b1[2])
            Bz[ax, ay, hi, ix, iy, Nz] = FTF(b1[3])
            Ex[ax, ay, hi, ix, iy, Nz] = ex
            Ey[ax, ay, hi, ix, iy, Nz] = ey
        end
    elseif bcs.z_max isa Union{OutflowBoundary, ConductingWallBoundary}
        wall = bcs.z_max isa ConductingWallBoundary
        for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
            Bx[ax, ay, hi, ix, iy, Nz] = Bx[ax, ay, i_hi, ix, iy, Nz]
            By[ax, ay, hi, ix, iy, Nz] = By[ax, ay, i_hi, ix, iy, Nz]
            Bz[ax, ay, hi, ix, iy, Nz] = wall ? zero(FTF) : Bz[ax, ay, i_hi, ix, iy, Nz]
            psi[ax, ay, hi, ix, iy, Nz] = psi[ax, ay, i_hi, ix, iy, Nz]
            if wall
                Ex[ax, ay, hi, ix, iy, Nz] = zero(FTF)
                Ey[ax, ay, hi, ix, iy, Nz] = zero(FTF)
            end
        end
    end

    return nothing
end

"""
    _apply_particle_boundaries_3d!(pool, basis, grid, bcs, n_active)

Fill the six distribution-function ghost planes `f_bc_{x,y,z}_{left,right}` for every
element touching a non-periodic domain face.
"""
function _apply_particle_boundaries_3d!(
        pool::PhaseSpacePool3D3V,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid3D3V{FT},
        bcs::DomainBoundaries3D,
        n_active::Integer
    ) where {P, FT}
    if bcs.x_min isa PeriodicBoundary && bcs.x_max isa PeriodicBoundary &&
            bcs.y_min isa PeriodicBoundary && bcs.y_max isa PeriodicBoundary &&
            bcs.z_min isa PeriodicBoundary && bcs.z_max isa PeriodicBoundary
        return nothing
    end
    if !_use_native_cpu(pool.f)
        return _bc_3d_particles_device!(pool, basis, grid, bcs, n_active)
    end
    Pv = size(pool.f, 1)
    if Pv == P
        return _apply_particle_boundaries_3d_host!(pool, basis, basis, grid, bcs, n_active)
    elseif Pv == 2
        return _apply_particle_boundaries_3d_host!(pool, basis, gll_basis(Val(2), FT), grid, bcs, n_active)
    elseif Pv == 3
        return _apply_particle_boundaries_3d_host!(pool, basis, gll_basis(Val(3), FT), grid, bcs, n_active)
    elseif Pv == 4
        return _apply_particle_boundaries_3d_host!(pool, basis, gll_basis(Val(4), FT), grid, bcs, n_active)
    elseif Pv == 5
        return _apply_particle_boundaries_3d_host!(pool, basis, gll_basis(Val(5), FT), grid, bcs, n_active)
    end
    return _apply_particle_boundaries_3d_host!(pool, basis, gll_basis(Val(Pv), FT), grid, bcs, n_active)
end

function _apply_particle_boundaries_3d_host!(
        pool::PhaseSpacePool3D3V,
        basis::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::PhaseGrid3D3V{FT},
        bcs::DomainBoundaries3D,
        n_active::Integer
    ) where {P, Pv, FT}
    f = pool.f
    coords = pool.block_coords
    ξ = basis_v.ξ
    nblocks = Int(n_active)
    Nx = Int(maximum(@view coords[1, 1:n_active]))
    Ny = Int(maximum(@view coords[2, 1:n_active]))
    Nz = Int(maximum(@view coords[3, 1:n_active]))
    nvx = Int(maximum(@view coords[4, 1:n_active]))
    nvy = Int(maximum(@view coords[5, 1:n_active]))
    nvz = Int(maximum(@view coords[6, 1:n_active]))
    N = (Nx, Ny, Nz)
    nv = (nvx, nvy, nvz)
    nv_tot = nvx * nvy * nvz
    nx_face = Ny * Nz * nv_tot
    ny_face = Nx * Nz * nv_tot
    nz_face = Nx * Ny * nv_tot
    if (!(bcs.x_min isa PeriodicBoundary) && size(pool.f_bc_x_left, 6) == 1 && nx_face > 1) ||
            (!(bcs.x_max isa PeriodicBoundary) && size(pool.f_bc_x_right, 6) == 1 && nx_face > 1) ||
            (!(bcs.y_min isa PeriodicBoundary) && size(pool.f_bc_y_left, 6) == 1 && ny_face > 1) ||
            (!(bcs.y_max isa PeriodicBoundary) && size(pool.f_bc_y_right, 6) == 1 && ny_face > 1) ||
            (!(bcs.z_min isa PeriodicBoundary) && size(pool.f_bc_z_left, 6) == 1 && nz_face > 1) ||
            (!(bcs.z_max isa PeriodicBoundary) && size(pool.f_bc_z_right, 6) == 1 && nz_face > 1)
        ensure_bc_capacity!(
            pool,
            (
                !(bcs.x_min isa PeriodicBoundary) ? nx_face : 1,
                !(bcs.x_max isa PeriodicBoundary) ? nx_face : 1,
                !(bcs.y_min isa PeriodicBoundary) ? ny_face : 1,
                !(bcs.y_max isa PeriodicBoundary) ? ny_face : 1,
                !(bcs.z_min isa PeriodicBoundary) ? nz_face : 1,
                !(bcs.z_max isa PeriodicBoundary) ? nz_face : 1,
            )
        )
    end

    norm_xl = bcs.x_min isa InflowBoundary ? _inflow_norm(bcs.x_min, grid, basis_v, nvx, nvy, nvz) : zero(FT)
    norm_xr = bcs.x_max isa InflowBoundary ? _inflow_norm(bcs.x_max, grid, basis_v, nvx, nvy, nvz) : zero(FT)
    norm_yl = bcs.y_min isa InflowBoundary ? _inflow_norm(bcs.y_min, grid, basis_v, nvx, nvy, nvz) : zero(FT)
    norm_yr = bcs.y_max isa InflowBoundary ? _inflow_norm(bcs.y_max, grid, basis_v, nvx, nvy, nvz) : zero(FT)
    norm_zl = bcs.z_min isa InflowBoundary ? _inflow_norm(bcs.z_min, grid, basis_v, nvx, nvy, nvz) : zero(FT)
    norm_zr = bcs.z_max isa InflowBoundary ? _inflow_norm(bcs.z_max, grid, basis_v, nvx, nvy, nvz) : zero(FT)

    neighbors = pool.neighbors
    for b in 1:n_active
        ix = Int(coords[1, b])
        iy = Int(coords[2, b])
        iz = Int(coords[3, b])
        iv = (Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b]))

        # x faces
        if ix == 1 && !(bcs.x_min isa PeriodicBoundary)
            slot = _ghost_slot_3d(neighbors, 2, b, 1, ix, iy, iz, iv[1], iv[2], iv[3], Nx, Ny, Nz, nvx, nvy)
            bc = bcs.x_min
            if bc isa InflowBoundary
                _ghost_plane_inflow!(pool.f_bc_x_left, slot, ξ, grid, bc, iv, Val(1), Val(-1), norm_xl, P)
            elseif bc isa OutflowBoundary
                _ghost_plane_outflow!(pool.f_bc_x_left, f, b, P, Val(1), Val(-1), slot, Pv)
            elseif bc isa ConductingWallBoundary
                _ghost_plane_wall!(pool.f_bc_x_left, f, coords, basis_v, grid, b, iv, N, nv, nblocks, Val(1), Val(-1), slot, P)
            end
        end
        if ix == Nx && !(bcs.x_max isa PeriodicBoundary)
            slot = _ghost_slot_3d(neighbors, 1, b, 1, ix, iy, iz, iv[1], iv[2], iv[3], Nx, Ny, Nz, nvx, nvy)
            bc = bcs.x_max
            if bc isa InflowBoundary
                _ghost_plane_inflow!(pool.f_bc_x_right, slot, ξ, grid, bc, iv, Val(1), Val(1), norm_xr, P)
            elseif bc isa OutflowBoundary
                _ghost_plane_outflow!(pool.f_bc_x_right, f, b, P, Val(1), Val(1), slot, Pv)
            elseif bc isa ConductingWallBoundary
                _ghost_plane_wall!(pool.f_bc_x_right, f, coords, basis_v, grid, b, iv, N, nv, nblocks, Val(1), Val(1), slot, P)
            end
        end

        # y faces
        if iy == 1 && !(bcs.y_min isa PeriodicBoundary)
            slot = _ghost_slot_3d(neighbors, 4, b, 2, ix, iy, iz, iv[1], iv[2], iv[3], Nx, Ny, Nz, nvx, nvy)
            bc = bcs.y_min
            if bc isa InflowBoundary
                _ghost_plane_inflow!(pool.f_bc_y_left, slot, ξ, grid, bc, iv, Val(2), Val(-1), norm_yl, P)
            elseif bc isa OutflowBoundary
                _ghost_plane_outflow!(pool.f_bc_y_left, f, b, P, Val(2), Val(-1), slot, Pv)
            elseif bc isa ConductingWallBoundary
                _ghost_plane_wall!(pool.f_bc_y_left, f, coords, basis_v, grid, b, iv, N, nv, nblocks, Val(2), Val(-1), slot, P)
            end
        end
        if iy == Ny && !(bcs.y_max isa PeriodicBoundary)
            slot = _ghost_slot_3d(neighbors, 3, b, 2, ix, iy, iz, iv[1], iv[2], iv[3], Nx, Ny, Nz, nvx, nvy)
            bc = bcs.y_max
            if bc isa InflowBoundary
                _ghost_plane_inflow!(pool.f_bc_y_right, slot, ξ, grid, bc, iv, Val(2), Val(1), norm_yr, P)
            elseif bc isa OutflowBoundary
                _ghost_plane_outflow!(pool.f_bc_y_right, f, b, P, Val(2), Val(1), slot, Pv)
            elseif bc isa ConductingWallBoundary
                _ghost_plane_wall!(pool.f_bc_y_right, f, coords, basis_v, grid, b, iv, N, nv, nblocks, Val(2), Val(1), slot, P)
            end
        end

        # z faces
        if iz == 1 && !(bcs.z_min isa PeriodicBoundary)
            slot = _ghost_slot_3d(neighbors, 6, b, 3, ix, iy, iz, iv[1], iv[2], iv[3], Nx, Ny, Nz, nvx, nvy)
            bc = bcs.z_min
            if bc isa InflowBoundary
                _ghost_plane_inflow!(pool.f_bc_z_left, slot, ξ, grid, bc, iv, Val(3), Val(-1), norm_zl, P)
            elseif bc isa OutflowBoundary
                _ghost_plane_outflow!(pool.f_bc_z_left, f, b, P, Val(3), Val(-1), slot, Pv)
            elseif bc isa ConductingWallBoundary
                _ghost_plane_wall!(pool.f_bc_z_left, f, coords, basis_v, grid, b, iv, N, nv, nblocks, Val(3), Val(-1), slot, P)
            end
        end
        if iz == Nz && !(bcs.z_max isa PeriodicBoundary)
            slot = _ghost_slot_3d(neighbors, 5, b, 3, ix, iy, iz, iv[1], iv[2], iv[3], Nx, Ny, Nz, nvx, nvy)
            bc = bcs.z_max
            if bc isa InflowBoundary
                _ghost_plane_inflow!(pool.f_bc_z_right, slot, ξ, grid, bc, iv, Val(3), Val(1), norm_zr, P)
            elseif bc isa OutflowBoundary
                _ghost_plane_outflow!(pool.f_bc_z_right, f, b, P, Val(3), Val(1), slot, Pv)
            elseif bc isa ConductingWallBoundary
                _ghost_plane_wall!(pool.f_bc_z_right, f, coords, basis_v, grid, b, iv, N, nv, nblocks, Val(3), Val(1), slot, P)
            end
        end
    end

    return nothing
end

"""
    apply_domain_boundaries_3d!(fields, pool, basis, grid, bcs, n_active)

Apply the six-face directional boundary conditions to a 3D3V hybrid state: pin the field
values on the faces (see [`apply_domain_boundaries_3d_fields!`](@ref)) and fill the
distribution-function ghost buffers `pool.f_bc_{x,y,z}_{left,right}`.

Fixed execution order: outer-boundary ghosts (here), then the immersed-obstacle mask, then
the GLM cleaning performed inside the field sub-cycle.
"""
function apply_domain_boundaries_3d!(
        fields::HybridFields3D,
        pool::PhaseSpacePool3D3V,
        basis::GLLBasis{P},
        grid::PhaseGrid3D3V,
        bcs::DomainBoundaries3D,
        n_active::Integer = size(pool.block_coords, 2)
    ) where {P}
    apply_domain_boundaries_3d_fields!(fields, bcs)
    _apply_particle_boundaries_3d!(pool, basis, grid, bcs, n_active)
    return nothing
end

# ==============================================================================
# Device paths.  The boundary specifications hold `Symbol`s and
# abstract types, so each face is reduced to an isbits code before launch:
#   0 periodic, 1 inflow, 2 outflow, 3 conducting wall  (1D: 3 = reflecting).
# Every kernel reproduces its host loop's expressions node for node; on the KA CPU
# backend the device paths agree with the host loops bitwise (test_cpu_kernels.jl).
# The global reductions the host code performs (inflow normalisation, velocity
# block counts) are computed on the host from a copy of `block_coords`, once per
# call, and passed in as scalars.
# ==============================================================================

_face_code(::PeriodicBoundary) = 0
_face_code(::InflowBoundary) = 1
_face_code(::OutflowBoundary) = 2
_face_code(::ConductingWallBoundary) = 3
_face_code(s::Symbol) = s === :periodic ? 0 : s === :inflow ? 1 : s === :outflow ? 2 : s === :reflecting ? 3 : -1

# Inflow parameters of a face as isbits values (zeros for non-inflow faces).
_inflow_par(bc::InflowBoundary, ::Type{FT}) where {FT} = (FT(bc.n0), SVector{3, FT}(bc.u0), FT(bc.T0), SVector{3, FT}(bc.B1_ext))
_inflow_par(_, ::Type{FT}) where {FT} = (zero(FT), zero(SVector{3, FT}), one(FT), zero(SVector{3, FT}))

# ---- 1D -----------------------------------------------------------------------

@kernel function _bc_1d_fields_kernel!(By, Bz, left::Int, right::Int, B_sw)
    @inbounds begin
        P, Nx = size(By)
        if left == 1
            By[1, 1] = eltype(By)(B_sw[1])
            Bz[1, 1] = eltype(Bz)(B_sw[2])
        elseif left == 2 || left == 3
            By[1, 1] = By[2, 1]
            Bz[1, 1] = Bz[2, 1]
        end
        if right == 1
            By[P, Nx] = eltype(By)(B_sw[1])
            Bz[P, Nx] = eltype(Bz)(B_sw[2])
        elseif right == 2 || right == 3
            By[P, Nx] = By[P - 1, Nx]
            Bz[P, Nx] = Bz[P - 1, Nx]
        end
    end
end

function _bc_1d_fields_device!(fields, bc)
    be = get_backend(fields.By)
    left, right = _face_code(bc.left), _face_code(bc.right)
    (left == 0 && right == 0) && return nothing
    _bc_1d_fields_kernel!(be)(fields.By, fields.Bz, left, right, bc.B_sw; ndrange = 1)
    return nothing
end

@kernel function _bc_1d_ghost_kernel!(
        f_bc_left, f_bc_right, @Const(f), @Const(coords), @Const(neighbors), left::Int, right::Int,
        Nx::Int, nvx::Int, nvy::Int, vmin, dv, dv_inv, u_sw, vth2::FT, norm_const::FT,
        basis::GLLBasis{P, FT}
    ) where {P, FT}
    vn, b = @index(Global, NTuple)
    @inbounds begin
        ξ = basis.ξ
        β = (vn - 1) % P + 1; γ = ((vn - 1) ÷ P) % P + 1; δ = (vn - 1) ÷ (P * P) + 1
        ix = Int(coords[1, b]); ivx = Int(coords[2, b]); ivy = Int(coords[3, b]); ivz = Int(coords[4, b])
        if ix == 1 && left != 0
            slot = _ghost_slot_1d(neighbors, 2, b, ivx, ivy, ivz, nvx, nvy)
            if left == 1
                vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                if vx > zero(FT)
                    dist2 = (vx - u_sw[1])^2 + (vy - u_sw[2])^2 + (vz - u_sw[3])^2
                    f_bc_left[β, γ, δ, slot] = norm_const * exp(-dist2 / vth2)
                else
                    f_bc_left[β, γ, δ, slot] = zero(FT)
                end
            elseif left == 2
                f_bc_left[β, γ, δ, slot] = f[β, γ, δ, 1, b]
            elseif left == 3
                vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                if vx > zero(FT)
                    if _is_symmetric_vaxis(vmin[1], dv[1], nvx)
                        m_ivx = nvx + 1 - ivx
                        b_target = 1 + Nx * ((m_ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1)))
                        f_bc_left[β, γ, δ, slot] = f[P + 1 - β, γ, δ, 1, b_target]
                    else
                        target_vx = -vx
                        s = (target_vx - vmin[1]) * dv_inv[1]
                        if zero(FT) <= s <= FT(nvx)
                            target_ivx = clamp(floor(Int, s) + 1, 1, nvx)
                            xi_loc = clamp(FT(2) * (s - FT(target_ivx - 1)) - one(FT), -one(FT), one(FT))
                            wts = _lagrange_weights(ξ, xi_loc)
                            b_target = 1 + Nx * ((target_ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1)))
                            f_val = zero(FT)
                            for k in 1:P
                                f_val += wts[k] * f[k, γ, δ, 1, b_target]
                            end
                            f_bc_left[β, γ, δ, slot] = max(zero(FT), f_val)
                        else
                            f_bc_left[β, γ, δ, slot] = zero(FT)
                        end
                    end
                else
                    f_bc_left[β, γ, δ, slot] = f[β, γ, δ, 1, b]
                end
            end
        end
        if ix == Nx && right != 0
            slot = _ghost_slot_1d(neighbors, 1, b, ivx, ivy, ivz, nvx, nvy)
            if right == 1
                vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                if vx < zero(FT)
                    dist2 = (vx - u_sw[1])^2 + (vy - u_sw[2])^2 + (vz - u_sw[3])^2
                    f_bc_right[β, γ, δ, slot] = norm_const * exp(-dist2 / vth2)
                else
                    f_bc_right[β, γ, δ, slot] = zero(FT)
                end
            elseif right == 2
                f_bc_right[β, γ, δ, slot] = f[β, γ, δ, P, b]
            elseif right == 3
                vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                if vx < zero(FT)
                    if _is_symmetric_vaxis(vmin[1], dv[1], nvx)
                        m_ivx = nvx + 1 - ivx
                        b_target = Nx + Nx * ((m_ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1)))
                        f_bc_right[β, γ, δ, slot] = f[P + 1 - β, γ, δ, P, b_target]
                    else
                        target_vx = -vx
                        s = (target_vx - vmin[1]) * dv_inv[1]
                        if zero(FT) <= s <= FT(nvx)
                            target_ivx = clamp(floor(Int, s) + 1, 1, nvx)
                            xi_loc = clamp(FT(2) * (s - FT(target_ivx - 1)) - one(FT), -one(FT), one(FT))
                            wts = _lagrange_weights(ξ, xi_loc)
                            b_target = Nx + Nx * ((target_ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1)))
                            f_val = zero(FT)
                            for k in 1:P
                                f_val += wts[k] * f[k, γ, δ, P, b_target]
                            end
                            f_bc_right[β, γ, δ, slot] = max(zero(FT), f_val)
                        else
                            f_bc_right[β, γ, δ, slot] = zero(FT)
                        end
                    end
                else
                    f_bc_right[β, γ, δ, slot] = f[β, γ, δ, P, b]
                end
            end
        end
    end
end

function _bc_1d_device!(fields, pool, basis::GLLBasis{P, FT}, grid, bc) where {P, FT}
    be = get_backend(pool.f)
    left, right = _face_code(bc.left), _face_code(bc.right)
    _bc_1d_fields_kernel!(be)(fields.By, fields.Bz, left, right, bc.B_sw; ndrange = 1)
    (left == 0 && right == 0) && return nothing
    _, (nvx, nvy, nvz) = device_block_extents(pool, -1, Val(1))
    nv_tot = nvx * nvy * nvz
    if (left != 0 && size(pool.f_bc_left, 4) == 1 && nv_tot > 1) ||
            (right != 0 && size(pool.f_bc_right, 4) == 1 && nv_tot > 1)
        ensure_bc_capacity!(pool, (left != 0 ? nv_tot : 1, right != 0 ? nv_tot : 1))
    end
    vth2 = FT(2) * bc.vth_sw^2
    norm_const = FT(bc.n_sw / ((2 * π * bc.vth_sw^2)^1.5))
    _bc_1d_ghost_kernel!(be)(
        pool.f_bc_left, pool.f_bc_right, pool.f, pool.block_coords, pool.neighbors, left, right,
        size(fields.By, 2), nvx, nvy, grid.vmin, grid.dv, grid.dv_inv, bc.u_sw, vth2, norm_const, basis;
        ndrange = (P^3, size(pool.block_coords, 2))
    )
    return nothing
end

# ---- 2D -----------------------------------------------------------------------

@inline _face_code_fields(bc::InflowBoundary) = bc.field_outflow ? 2 : 1
@inline _face_code_fields(bc) = _face_code(bc)

# One work-item per face node: (ay, iy) on x faces, (ax, ix) on y faces.  Non-inflow
# faces run before active inflow faces so corner nodes honor Dirichlet inflow.
@kernel function _bc_2d_face_kernel!(
        Bx, By, Bz, Ex, Ey, Ez, psi, @Const(B0x), @Const(B0y), @Const(B0z),
        code::Int, shield_x::Bool, shield_y::Bool, shield_z::Bool, b1, ez_inflow, ::Val{FACE}
    ) where {FACE}
    a, e = @index(Global, NTuple)
    @inbounds begin
        FTF = eltype(Bx)
        P = size(Bx, 1); hi = size(Bx, 2)
        Nx, Ny = size(Bx, 3), size(Bx, 4)
        if FACE == 1        # x_min: node (1, a, 1, e)
            if code == 1
                Bx[1, a, 1, e] = FTF(b1[1]) - (shield_x ? FTF(B0x[1, a, 1, e]) : zero(FTF))
                By[1, a, 1, e] = FTF(b1[2]) - (shield_y ? FTF(B0y[1, a, 1, e]) : zero(FTF))
                Bz[1, a, 1, e] = FTF(b1[3]) - (shield_z ? FTF(B0z[1, a, 1, e]) : zero(FTF))
                Ez[1, a, 1, e] = ez_inflow
            elseif code == 2
                Bx[1, a, 1, e] = Bx[2, a, 1, e]; By[1, a, 1, e] = By[2, a, 1, e]
                Bz[1, a, 1, e] = Bz[2, a, 1, e]; psi[1, a, 1, e] = psi[2, a, 1, e]
            elseif code == 3
                Bx[1, a, 1, e] = zero(FTF)
                By[1, a, 1, e] = By[2, a, 1, e]
                Bz[1, a, 1, e] = Bz[2, a, 1, e]
                psi[1, a, 1, e] = psi[2, a, 1, e]
                Ey[1, a, 1, e] = zero(FTF)
                Ez[1, a, 1, e] = zero(FTF)
            end
        elseif FACE == 2    # x_max: node (hi, a, Nx, e)
            if code == 1
                Bx[hi, a, Nx, e] = FTF(b1[1]) - (shield_x ? FTF(B0x[hi, a, Nx, e]) : zero(FTF))
                By[hi, a, Nx, e] = FTF(b1[2]) - (shield_y ? FTF(B0y[hi, a, Nx, e]) : zero(FTF))
                Bz[hi, a, Nx, e] = FTF(b1[3]) - (shield_z ? FTF(B0z[hi, a, Nx, e]) : zero(FTF))
                Ez[hi, a, Nx, e] = ez_inflow
            elseif code == 2
                Bx[hi, a, Nx, e] = Bx[hi - 1, a, Nx, e]; By[hi, a, Nx, e] = By[hi - 1, a, Nx, e]
                Bz[hi, a, Nx, e] = Bz[hi - 1, a, Nx, e]; psi[hi, a, Nx, e] = psi[hi - 1, a, Nx, e]
            elseif code == 3
                Bx[hi, a, Nx, e] = zero(FTF)
                By[hi, a, Nx, e] = By[hi - 1, a, Nx, e]
                Bz[hi, a, Nx, e] = Bz[hi - 1, a, Nx, e]
                psi[hi, a, Nx, e] = psi[hi - 1, a, Nx, e]
                Ey[hi, a, Nx, e] = zero(FTF)
                Ez[hi, a, Nx, e] = zero(FTF)
            end
        elseif FACE == 3    # y_min: node (a, 1, e, 1)
            if code == 1
                Bx[a, 1, e, 1] = FTF(b1[1]) - (shield_x ? FTF(B0x[a, 1, e, 1]) : zero(FTF))
                By[a, 1, e, 1] = FTF(b1[2]) - (shield_y ? FTF(B0y[a, 1, e, 1]) : zero(FTF))
                Bz[a, 1, e, 1] = FTF(b1[3]) - (shield_z ? FTF(B0z[a, 1, e, 1]) : zero(FTF))
                Ez[a, 1, e, 1] = ez_inflow
            elseif code == 2
                Bx[a, 1, e, 1] = Bx[a, 2, e, 1]; By[a, 1, e, 1] = By[a, 2, e, 1]
                Bz[a, 1, e, 1] = Bz[a, 2, e, 1]; psi[a, 1, e, 1] = psi[a, 2, e, 1]
            elseif code == 3
                Bx[a, 1, e, 1] = Bx[a, 2, e, 1]
                By[a, 1, e, 1] = zero(FTF)
                Bz[a, 1, e, 1] = Bz[a, 2, e, 1]
                psi[a, 1, e, 1] = psi[a, 2, e, 1]
                Ex[a, 1, e, 1] = zero(FTF)
                Ez[a, 1, e, 1] = zero(FTF)
            end
        else                # y_max: node (a, hi, e, Ny)
            if code == 1
                Bx[a, hi, e, Ny] = FTF(b1[1]) - (shield_x ? FTF(B0x[a, hi, e, Ny]) : zero(FTF))
                By[a, hi, e, Ny] = FTF(b1[2]) - (shield_y ? FTF(B0y[a, hi, e, Ny]) : zero(FTF))
                Bz[a, hi, e, Ny] = FTF(b1[3]) - (shield_z ? FTF(B0z[a, hi, e, Ny]) : zero(FTF))
                Ez[a, hi, e, Ny] = ez_inflow
            elseif code == 2
                Bx[a, hi, e, Ny] = Bx[a, hi - 1, e, Ny]; By[a, hi, e, Ny] = By[a, hi - 1, e, Ny]
                Bz[a, hi, e, Ny] = Bz[a, hi - 1, e, Ny]; psi[a, hi, e, Ny] = psi[a, hi - 1, e, Ny]
            elseif code == 3
                Bx[a, hi, e, Ny] = Bx[a, hi - 1, e, Ny]
                By[a, hi, e, Ny] = zero(FTF)
                Bz[a, hi, e, Ny] = Bz[a, hi - 1, e, Ny]
                psi[a, hi, e, Ny] = psi[a, hi - 1, e, Ny]
                Ex[a, hi, e, Ny] = zero(FTF)
                Ez[a, hi, e, Ny] = zero(FTF)
            end
        end
    end
end

function _bc_2d_fields_device!(
        fields, bcs;
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing
    )
    be = get_backend(fields.Bx)
    FTF = eltype(fields.Bx)
    P = size(fields.Bx, 1); Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    b0x_arr = B0x === nothing ? fields.Bx : B0x
    b0y_arr = B0y === nothing ? fields.By : B0y
    b0z_arr = B0z === nothing ? fields.Bz : B0z
    has_x = B0x !== nothing; has_y = B0y !== nothing; has_z = B0z !== nothing
    for inflow_pass in (false, true)
        for (face, bc, n) in ((1, bcs.x_min, Ny), (2, bcs.x_max, Ny), (3, bcs.y_min, Nx), (4, bcs.y_max, Nx))
            code = _face_code_fields(bc)
            code == 0 && continue
            (code == 1) == inflow_pass || continue
            b1 = code == 1 ? bc.B1_ext : zero(SVector{3, FTF})
            ez = code == 1 ? -FTF(bc.u0[1] * bc.B1_ext[2] - bc.u0[2] * bc.B1_ext[1]) : zero(FTF)
            sh = code == 1 && bc.shield_B0
            _bc_2d_face_kernel!(be)(
                fields.Bx, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez, fields.psi,
                b0x_arr, b0y_arr, b0z_arr, code, sh && has_x, sh && has_y, sh && has_z,
                b1, ez, Val(face); ndrange = (P, n)
            )
        end
    end
    return nothing
end

@kernel function _bc_2d_ghost_kernel!(
        fxl, fxr, fyl, fyr, @Const(f), @Const(coords), @Const(neighbors), codes, Nx::Int, Ny::Int,
        Nvx::Int, Nvy::Int, vmin, dv, dv_inv, par_l, par_r, par_yl, par_yr,
        norm_l::FT, norm_r::FT, norm_yl::FT, norm_yr::FT,
        basis_v::GLLBasis{Pv, FT}, ::Val{P}
    ) where {P, Pv, FT}
    vn, a, b = @index(Global, NTuple)
    @inbounds begin
        ξ = basis_v.ξ
        β = (vn - 1) % Pv + 1; γ = ((vn - 1) ÷ Pv) % Pv + 1; δ = (vn - 1) ÷ (Pv * Pv) + 1
        ix = Int(coords[1, b]); iy = Int(coords[2, b])
        ivx = Int(coords[3, b]); ivy = Int(coords[4, b]); ivz = Int(coords[5, b])
        # x faces (a = ay)
        if ix == 1 && codes[1] != 0
            slot = _ghost_slot_2d(neighbors, 2, b, 1, ix, iy, ivx, ivy, ivz, Nx, Ny, Nvx, Nvy)
            if codes[1] == 1
                u0 = par_l[2]; vth2 = FT(2) * par_l[3]
                vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                if vx > zero(FT)
                    dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                    fxl[β, γ, δ, a, slot] = norm_l * exp(-dist2 / vth2)
                else
                    fxl[β, γ, δ, a, slot] = zero(FT)
                end
            elseif codes[1] == 2
                fxl[β, γ, δ, a, slot] = f[β, γ, δ, 1, a, b]
            elseif codes[1] == 3
                vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                if vx > zero(FT)
                    if _is_symmetric_vaxis(vmin[1], dv[1], Nvx)
                        m_ivx = Nvx + 1 - ivx
                        b_t = 1 + Nx * ((iy - 1) + Ny * ((m_ivx - 1) + Nvx * ((ivy - 1) + Nvy * (ivz - 1))))
                        fxl[β, γ, δ, a, slot] = f[Pv + 1 - β, γ, δ, 1, a, b_t]
                    else
                        s = (-vx - vmin[1]) * dv_inv[1]
                        if zero(FT) <= s <= FT(Nvx)
                            t_ivx = clamp(floor(Int, s) + 1, 1, Nvx)
                            xi_loc = clamp(FT(2) * (s - FT(t_ivx - 1)) - one(FT), -one(FT), one(FT))
                            wts = _lagrange_weights(ξ, xi_loc)
                            b_t = 1 + Nx * ((iy - 1) + Ny * ((t_ivx - 1) + Nvx * ((ivy - 1) + Nvy * (ivz - 1))))
                            f_val = zero(FT)
                            for k in 1:Pv
                                f_val += wts[k] * f[k, γ, δ, 1, a, b_t]
                            end
                            fxl[β, γ, δ, a, slot] = max(zero(FT), f_val)
                        else
                            fxl[β, γ, δ, a, slot] = zero(FT)
                        end
                    end
                else
                    fxl[β, γ, δ, a, slot] = f[β, γ, δ, 1, a, b]
                end
            end
        end
        if ix == Nx && codes[2] != 0
            slot = _ghost_slot_2d(neighbors, 1, b, 1, ix, iy, ivx, ivy, ivz, Nx, Ny, Nvx, Nvy)
            if codes[2] == 1
                u0 = par_r[2]; vth2 = FT(2) * par_r[3]
                vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                if vx < zero(FT)
                    dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                    fxr[β, γ, δ, a, slot] = norm_r * exp(-dist2 / vth2)
                else
                    fxr[β, γ, δ, a, slot] = zero(FT)
                end
            elseif codes[2] == 2
                fxr[β, γ, δ, a, slot] = f[β, γ, δ, P, a, b]
            elseif codes[2] == 3
                vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                if vx < zero(FT)
                    if _is_symmetric_vaxis(vmin[1], dv[1], Nvx)
                        m_ivx = Nvx + 1 - ivx
                        b_t = Nx + Nx * ((iy - 1) + Ny * ((m_ivx - 1) + Nvx * ((ivy - 1) + Nvy * (ivz - 1))))
                        fxr[β, γ, δ, a, slot] = f[Pv + 1 - β, γ, δ, P, a, b_t]
                    else
                        s = (-vx - vmin[1]) * dv_inv[1]
                        if zero(FT) <= s <= FT(Nvx)
                            t_ivx = clamp(floor(Int, s) + 1, 1, Nvx)
                            xi_loc = clamp(FT(2) * (s - FT(t_ivx - 1)) - one(FT), -one(FT), one(FT))
                            wts = _lagrange_weights(ξ, xi_loc)
                            b_t = Nx + Nx * ((iy - 1) + Ny * ((t_ivx - 1) + Nvx * ((ivy - 1) + Nvy * (ivz - 1))))
                            f_val = zero(FT)
                            for k in 1:Pv
                                f_val += wts[k] * f[k, γ, δ, P, a, b_t]
                            end
                            fxr[β, γ, δ, a, slot] = max(zero(FT), f_val)
                        else
                            fxr[β, γ, δ, a, slot] = zero(FT)
                        end
                    end
                else
                    fxr[β, γ, δ, a, slot] = f[β, γ, δ, P, a, b]
                end
            end
        end
        # y faces (a = ax): inflow, outflow, and conducting wall
        if iy == 1 && codes[3] != 0
            slot = _ghost_slot_2d(neighbors, 4, b, 2, ix, iy, ivx, ivy, ivz, Nx, Ny, Nvx, Nvy)
            if codes[3] == 1
                u0 = par_yl[2]; vth2 = FT(2) * par_yl[3]
                vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                if vy > zero(FT)
                    dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                    fyl[β, γ, δ, a, slot] = norm_yl * exp(-dist2 / vth2)
                else
                    fyl[β, γ, δ, a, slot] = f[β, γ, δ, a, 1, b]
                end
            elseif codes[3] == 2
                fyl[β, γ, δ, a, slot] = f[β, γ, δ, a, 1, b]
            elseif codes[3] == 3
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                if vy > zero(FT)
                    if _is_symmetric_vaxis(vmin[2], dv[2], Nvy)
                        m_ivy = Nvy + 1 - ivy
                        b_t = ix + Nx * (0 + Ny * ((ivx - 1) + Nvx * ((m_ivy - 1) + Nvy * (ivz - 1))))
                        fyl[β, γ, δ, a, slot] = f[β, Pv + 1 - γ, δ, a, 1, b_t]
                    else
                        s = (-vy - vmin[2]) * dv_inv[2]
                        if zero(FT) <= s <= FT(Nvy)
                            t_ivy = clamp(floor(Int, s) + 1, 1, Nvy)
                            xi_loc = clamp(FT(2) * (s - FT(t_ivy - 1)) - one(FT), -one(FT), one(FT))
                            wts = _lagrange_weights(ξ, xi_loc)
                            b_t = ix + Nx * (0 + Ny * ((ivx - 1) + Nvx * ((t_ivy - 1) + Nvy * (ivz - 1))))
                            f_val = zero(FT)
                            for k in 1:Pv
                                f_val += wts[k] * f[β, k, δ, a, 1, b_t]
                            end
                            fyl[β, γ, δ, a, slot] = max(zero(FT), f_val)
                        else
                            fyl[β, γ, δ, a, slot] = zero(FT)
                        end
                    end
                else
                    fyl[β, γ, δ, a, slot] = f[β, γ, δ, a, 1, b]
                end
            end
        end
        if iy == Ny && codes[4] != 0
            slot = _ghost_slot_2d(neighbors, 3, b, 2, ix, iy, ivx, ivy, ivz, Nx, Ny, Nvx, Nvy)
            if codes[4] == 1
                u0 = par_yr[2]; vth2 = FT(2) * par_yr[3]
                vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                if vy < zero(FT)
                    dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                    fyr[β, γ, δ, a, slot] = norm_yr * exp(-dist2 / vth2)
                else
                    fyr[β, γ, δ, a, slot] = f[β, γ, δ, a, P, b]
                end
            elseif codes[4] == 2
                fyr[β, γ, δ, a, slot] = f[β, γ, δ, a, P, b]
            elseif codes[4] == 3
                vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                if vy < zero(FT)
                    if _is_symmetric_vaxis(vmin[2], dv[2], Nvy)
                        m_ivy = Nvy + 1 - ivy
                        b_t = ix + Nx * ((Ny - 1) + Ny * ((ivx - 1) + Nvx * ((m_ivy - 1) + Nvy * (ivz - 1))))
                        fyr[β, γ, δ, a, slot] = f[β, Pv + 1 - γ, δ, a, P, b_t]
                    else
                        s = (-vy - vmin[2]) * dv_inv[2]
                        if zero(FT) <= s <= FT(Nvy)
                            t_ivy = clamp(floor(Int, s) + 1, 1, Nvy)
                            xi_loc = clamp(FT(2) * (s - FT(t_ivy - 1)) - one(FT), -one(FT), one(FT))
                            wts = _lagrange_weights(ξ, xi_loc)
                            b_t = ix + Nx * ((Ny - 1) + Ny * ((ivx - 1) + Nvx * ((t_ivy - 1) + Nvy * (ivz - 1))))
                            f_val = zero(FT)
                            for k in 1:Pv
                                f_val += wts[k] * f[β, k, δ, a, P, b_t]
                            end
                            fyr[β, γ, δ, a, slot] = max(zero(FT), f_val)
                        else
                            fyr[β, γ, δ, a, slot] = zero(FT)
                        end
                    end
                else
                    fyr[β, γ, δ, a, slot] = f[β, γ, δ, a, P, b]
                end
            end
        end
    end
end

# Host-side inflow normalisation for the 2D x faces (the host loop's expression).
function _inflow_norm_2d(bc::InflowBoundary, grid, basis::GLLBasis{Pv, FT}, Nvx, Nvy, Nvz) where {Pv, FT}
    ξ = basis.ξ
    n0 = FT(bc.n0); u0 = SVector{3, FT}(bc.u0); T0 = FT(bc.T0); vth2 = FT(2) * T0
    qx = zero(FT)
    for ivx in 1:Nvx, β in 1:Pv
        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
        qx += basis.w[β] * exp(-(vx - u0[1])^2 / vth2)
    end
    qx *= FT(0.5) * grid.dv[1]
    qy = zero(FT)
    for ivy in 1:Nvy, γ in 1:Pv
        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
        qy += basis.w[γ] * exp(-(vy - u0[2])^2 / vth2)
    end
    qy *= FT(0.5) * grid.dv[2]
    qz = zero(FT)
    for ivz in 1:Nvz, δ in 1:Pv
        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
        qz += basis.w[δ] * exp(-(vz - u0[3])^2 / vth2)
    end
    qz *= FT(0.5) * grid.dv[3]
    q_prod = qx * qy * qz
    return q_prod > 1.0e-12 ? FT(n0 / q_prod) : FT(n0 / ((2 * π * T0)^1.5))
end
_inflow_norm_2d(_, grid, basis::GLLBasis{Pv, FT}, args...) where {Pv, FT} = zero(FT)

function _bc_2d_device!(
        fields, pool, basis::GLLBasis{P, FT}, grid, bcs, n_active;
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing
    ) where {P, FT}
    _bc_2d_fields_device!(fields, bcs; B0x = B0x, B0y = B0y, B0z = B0z)
    codes = (_face_code(bcs.x_min), _face_code(bcs.x_max), _face_code(bcs.y_min), _face_code(bcs.y_max))
    all(==(0), codes) && return nothing
    Pv = size(pool.f, 1)
    basis_v = Pv == P ? basis : gll_basis(Val(Pv), FT)
    _, (Nvx, Nvy, Nvz) = device_block_extents(pool, Int(n_active), Val(2))
    norm_l = _inflow_norm_2d(bcs.x_min, grid, basis_v, Nvx, Nvy, Nvz)
    norm_r = _inflow_norm_2d(bcs.x_max, grid, basis_v, Nvx, Nvy, Nvz)
    norm_yl = _inflow_norm_2d(bcs.y_min, grid, basis_v, Nvx, Nvy, Nvz)
    norm_yr = _inflow_norm_2d(bcs.y_max, grid, basis_v, Nvx, Nvy, Nvz)
    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    nv_tot = Nvx * Nvy * Nvz
    nx_face = Ny * nv_tot
    ny_face = Nx * nv_tot
    if (codes[1] != 0 && size(pool.f_bc_x_left, 5) == 1 && nx_face > 1) ||
            (codes[2] != 0 && size(pool.f_bc_x_right, 5) == 1 && nx_face > 1) ||
            (codes[3] != 0 && size(pool.f_bc_y_left, 5) == 1 && ny_face > 1) ||
            (codes[4] != 0 && size(pool.f_bc_y_right, 5) == 1 && ny_face > 1)
        ensure_bc_capacity!(
            pool,
            (
                codes[1] != 0 ? nx_face : 1,
                codes[2] != 0 ? nx_face : 1,
                codes[3] != 0 ? ny_face : 1,
                codes[4] != 0 ? ny_face : 1,
            )
        )
    end
    _bc_2d_ghost_kernel!(get_backend(pool.f))(
        pool.f_bc_x_left, pool.f_bc_x_right, pool.f_bc_y_left, pool.f_bc_y_right,
        pool.f, pool.block_coords, pool.neighbors,
        codes, Nx, Ny, Nvx, Nvy, grid.vmin, grid.dv, grid.dv_inv,
        _inflow_par(bcs.x_min, FT), _inflow_par(bcs.x_max, FT),
        _inflow_par(bcs.y_min, FT), _inflow_par(bcs.y_max, FT),
        norm_l, norm_r, norm_yl, norm_yr, basis_v, Val(P); ndrange = (Pv^3, P, n_active)
    )
    return nothing
end

# ---- 3D -----------------------------------------------------------------------

# Field faces.  AX is the normal axis (1 x, 2 y, 3 z), HI selects the high face.  One
# work-item per face node (two tangential node indices, two tangential element
# indices); the six faces are launched in the host order.
@kernel function _bc_3d_face_kernel!(Bx, By, Bz, Ex, Ey, Ez, psi, code::Int, b1, e1, e2, ::Val{AX}, ::Val{HI}) where {AX, HI}
    a1, a2, e1i, e2i = @index(Global, NTuple)
    @inbounds begin
        FTF = eltype(Bx)
        P = size(Bx, 1)
        Nax = size(Bx, 3 + AX)
        nf = HI ? P : 1                 # face node
        ni = HI ? P - 1 : 2             # adjacent interior node
        ef = HI ? Nax : 1               # face element
        # Build the 6-tuple index with the normal slots set to (node, element).
        tan = AX == 1 ? (0, a1, a2, 0, e1i, e2i) : AX == 2 ? (a1, 0, a2, e1i, 0, e2i) : (a1, a2, 0, e1i, e2i, 0)
        If = CartesianIndex(Base.setindex(Base.setindex(tan, nf, AX), ef, 3 + AX))
        Ii = CartesianIndex(Base.setindex(Base.setindex(tan, ni, AX), ef, 3 + AX))
        Bn = AX == 1 ? Bx : AX == 2 ? By : Bz          # normal B component
        if code == 1
            Bx[If] = FTF(b1[1]); By[If] = FTF(b1[2]); Bz[If] = FTF(b1[3])
            # tangential E pinned to -u0 × B1 (e1, e2 in the host's component order)
            if AX == 1
                Ey[If] = e1; Ez[If] = e2
            elseif AX == 2
                Ex[If] = e1; Ez[If] = e2
            else
                Ex[If] = e1; Ey[If] = e2
            end
        elseif code == 2 || code == 3
            wall = code == 3
            Bx[If] = (wall && AX == 1) ? zero(FTF) : Bx[Ii]
            By[If] = (wall && AX == 2) ? zero(FTF) : By[Ii]
            Bz[If] = (wall && AX == 3) ? zero(FTF) : Bz[Ii]
            psi[If] = psi[Ii]
            if wall
                if AX == 1
                    Ey[If] = zero(FTF); Ez[If] = zero(FTF)
                elseif AX == 2
                    Ex[If] = zero(FTF); Ez[If] = zero(FTF)
                else
                    Ex[If] = zero(FTF); Ey[If] = zero(FTF)
                end
            end
        end
    end
end

function _bc_3d_fields_device!(fields, bcs)
    be = get_backend(fields.Bx)
    FTF = eltype(fields.Bx)
    F = (fields.Bx, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez, fields.psi)
    P = size(fields.Bx, 1); N = (size(fields.Bx, 4), size(fields.Bx, 5), size(fields.Bx, 6))
    for (ax, hi, bc) in (
            (1, false, bcs.x_min), (1, true, bcs.x_max), (2, false, bcs.y_min),
            (2, true, bcs.y_max), (3, false, bcs.z_min), (3, true, bcs.z_max),
        )
        code = _face_code(bc)
        code == 0 && continue
        b1 = code == 1 ? bc.B1_ext : zero(SVector{3, FTF})
        e1, e2 = zero(FTF), zero(FTF)
        if code == 1
            u0 = bc.u0
            ex = -FTF(u0[2] * b1[3] - u0[3] * b1[2])
            ey = -FTF(u0[3] * b1[1] - u0[1] * b1[3])
            ez = -FTF(u0[1] * b1[2] - u0[2] * b1[1])
            e1, e2 = ax == 1 ? (ey, ez) : ax == 2 ? (ex, ez) : (ex, ey)
        end
        tN = ax == 1 ? (N[2], N[3]) : ax == 2 ? (N[1], N[3]) : (N[1], N[2])
        _bc_3d_face_kernel!(be)(F..., code, b1, e1, e2, Val(ax), Val(hi); ndrange = (P, P, tN[1], tN[2]))
    end
    return nothing
end

# Distribution-function ghost planes.  One work-item per (velocity node, face node pair,
# block); each face is handled by the work-items of the blocks touching it, using the
# same per-node expressions as `_ghost_plane_{inflow,outflow,wall}!`.
@kernel function _bc_3d_ghost_kernel!(
        bufs, @Const(f), @Const(coords), @Const(neighbors), codes, N, nv, nblocks::Int, vmin, dv, dv_inv,
        pars, norms, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT}
    ) where {P, Pv, FT}
    vn, t, b = @index(Global, NTuple)
    @inbounds begin
        ξ = basis_v.ξ
        β = (vn - 1) % Pv + 1; γ = ((vn - 1) ÷ Pv) % Pv + 1; δ = (vn - 1) ÷ (Pv * Pv) + 1
        p1 = (t - 1) % P + 1; p2 = (t - 1) ÷ P + 1
        ix = Int(coords[1, b]); iy = Int(coords[2, b]); iz = Int(coords[3, b])
        ivx = Int(coords[4, b]); ivy = Int(coords[5, b]); ivz = Int(coords[6, b])
        iv = (ivx, ivy, ivz)
        el = (ix, iy, iz)
        for k in 1:6
            ax = (k + 1) ÷ 2
            hi = iseven(k)
            code = codes[k]
            (code == 0 || el[ax] != (hi ? N[ax] : 1)) && continue
            dir = isodd(k) ? k + 1 : k - 1
            slot = _ghost_slot_3d(neighbors, dir, b, ax, ix, iy, iz, ivx, ivy, ivz, N[1], N[2], N[3], nv[1], nv[2])
            buf = bufs[k]
            face = hi ? P : 1
            # spatial index with the normal slot = face node
            sp = ax == 1 ? (face, p1, p2) : ax == 2 ? (p1, face, p2) : (p1, p2, face)
            vidx = (β, γ, δ)
            vn_node = vidx[ax]
            v_n = vmin[ax] + dv[ax] * (FT(iv[ax] - 1) + (ξ[vn_node] + one(FT)) * FT(0.5))
            if code == 2
                buf[β, γ, δ, p1, p2, slot] = f[β, γ, δ, sp..., b]
            elseif code == 1
                par = pars[k]; u0 = par[2]; inv2T = one(FT) / (FT(2) * par[3])
                v0 = (vmin[1] + dv[1] * FT(ivx - 1), vmin[2] + dv[2] * FT(ivy - 1), vmin[3] + dv[3] * FT(ivz - 1))
                h = (FT(0.5) * dv[1], FT(0.5) * dv[2], FT(0.5) * dv[3])
                vx = v0[1] + h[1] * (ξ[β] + one(FT))
                vy = v0[2] + h[2] * (ξ[γ] + one(FT))
                vz = v0[3] + h[3] * (ξ[δ] + one(FT))
                vnorm = ax == 1 ? vx : ax == 2 ? vy : vz
                if (hi ? vnorm < zero(FT) : vnorm > zero(FT))
                    d2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                    buf[β, γ, δ, p1, p2, slot] = norms[k] * exp(-d2 * inv2T)
                else
                    buf[β, γ, δ, p1, p2, slot] = zero(FT)
                end
            else    # conducting wall: specular reflection
                v0n = vmin[ax] + dv[ax] * FT(iv[ax] - 1)
                hn = FT(0.5) * dv[ax]
                vnn = v0n + hn * (ξ[vn_node] + one(FT))
                incoming = hi ? vnn < zero(FT) : vnn > zero(FT)
                if incoming
                    if _is_symmetric_vaxis(vmin[ax], dv[ax], nv[ax])
                        ivr = Base.setindex(iv, nv[ax] + 1 - iv[ax], ax)
                        bt = _lookup_block_3d(coords, nblocks, N[1], N[2], N[3], nv[1], nv[2], nv[3], ix, iy, iz, ivr[1], ivr[2], ivr[3])
                        vk = Base.setindex(vidx, Pv + 1 - vn_node, ax)
                        buf[β, γ, δ, p1, p2, slot] = bt != 0 ? f[vk..., sp..., bt] : zero(FT)
                    else
                        val = zero(FT)
                        ivt, xl = _mirror_cell(-vnn, vmin[ax], dv_inv[ax], nv[ax])
                        if ivt != 0
                            ivr = Base.setindex(iv, ivt, ax)
                            bt = _lookup_block_3d(coords, nblocks, N[1], N[2], N[3], nv[1], nv[2], nv[3], ix, iy, iz, ivr[1], ivr[2], ivr[3])
                            if bt != 0
                                wts = _lagrange_weights(ξ, xl)
                                for kk in 1:Pv
                                    vk = Base.setindex(vidx, kk, ax)
                                    val += wts[kk] * f[vk..., sp..., bt]
                                end
                            end
                        end
                        buf[β, γ, δ, p1, p2, slot] = max(zero(FT), val)
                    end
                else
                    buf[β, γ, δ, p1, p2, slot] = f[β, γ, δ, sp..., b]
                end
            end
        end
    end
end

function _bc_3d_particles_device!(pool, basis::GLLBasis{P, FT}, grid, bcs, n_active) where {P, FT}
    faces = (bcs.x_min, bcs.x_max, bcs.y_min, bcs.y_max, bcs.z_min, bcs.z_max)
    codes = map(_face_code, faces)
    Pv = size(pool.f, 1)
    basis_v = Pv == P ? basis : gll_basis(Val(Pv), FT)
    N, nv = device_block_extents(pool, Int(n_active), Val(3))
    nv_tot = nv[1] * nv[2] * nv[3]
    nx_face = N[2] * N[3] * nv_tot
    ny_face = N[1] * N[3] * nv_tot
    nz_face = N[1] * N[2] * nv_tot
    if (codes[1] != 0 && size(pool.f_bc_x_left, 6) == 1 && nx_face > 1) ||
            (codes[2] != 0 && size(pool.f_bc_x_right, 6) == 1 && nx_face > 1) ||
            (codes[3] != 0 && size(pool.f_bc_y_left, 6) == 1 && ny_face > 1) ||
            (codes[4] != 0 && size(pool.f_bc_y_right, 6) == 1 && ny_face > 1) ||
            (codes[5] != 0 && size(pool.f_bc_z_left, 6) == 1 && nz_face > 1) ||
            (codes[6] != 0 && size(pool.f_bc_z_right, 6) == 1 && nz_face > 1)
        ensure_bc_capacity!(
            pool,
            (
                codes[1] != 0 ? nx_face : 1,
                codes[2] != 0 ? nx_face : 1,
                codes[3] != 0 ? ny_face : 1,
                codes[4] != 0 ? ny_face : 1,
                codes[5] != 0 ? nz_face : 1,
                codes[6] != 0 ? nz_face : 1,
            )
        )
    end
    norms = map(bc -> bc isa InflowBoundary ? _inflow_norm(bc, grid, basis_v, nv...) : zero(FT), faces)
    pars = map(bc -> _inflow_par(bc, FT), faces)
    bufs = (pool.f_bc_x_left, pool.f_bc_x_right, pool.f_bc_y_left, pool.f_bc_y_right, pool.f_bc_z_left, pool.f_bc_z_right)
    _bc_3d_ghost_kernel!(get_backend(pool.f))(
        bufs, pool.f, pool.block_coords, pool.neighbors, codes, N, nv, Int(n_active),
        grid.vmin, grid.dv, grid.dv_inv, pars, norms, basis, basis_v; ndrange = (Pv^3, P * P, n_active)
    )
    return nothing
end

end # module Boundaries
