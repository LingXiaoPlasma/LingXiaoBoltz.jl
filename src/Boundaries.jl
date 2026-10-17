module Boundaries

using StaticArrays
using ..BasisGLL
using ..Grids

export BoundaryCondition1D, apply_boundary_conditions!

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
        ix  = Int(coords[1, b])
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

end # module Boundaries
