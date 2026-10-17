module SpatialAMR

using StaticArrays
using ..BasisGLL: GLLBasis4, gll_basis4
using ..CFLAlleviation: lagrange4

export MortarProjection4, compute_mortar_projection,
       project_coarse_to_fine, restrict_fine_to_coarse,
       QuadtreeElement, QuadtreeGrid2D,
       create_quadtree_2d, refine_element!, coarsen_element!,
       evaluate_refinement_criteria, balance_quadtree!

"""
    MortarProjection4{FT}

Precomputed 2:1 non-conforming mortar interface projection and restriction matrices for degree-3 (4-node) GLL elements:
- `P1`: Prolongation matrix from coarse face [-1, 1] to left/bottom fine child face [-1, 0]
- `P2`: Prolongation matrix from coarse face [-1, 1] to right/top fine child face [0, 1]
- `R1`: Conservative restriction matrix from left child back to coarse element
- `R2`: Conservative restriction matrix from right child back to coarse element
"""
struct MortarProjection4{FT}
    P1::SMatrix{4, 4, FT, 16}
    P2::SMatrix{4, 4, FT, 16}
    R1::SMatrix{4, 4, FT, 16}
    R2::SMatrix{4, 4, FT, 16}
end

"""
    compute_mortar_projection(basis::GLLBasis4{FT}) where FT

Construct exact 2:1 mortar prolongation and restriction operators satisfying machine-precision flux conservation.
"""
function compute_mortar_projection(basis::GLLBasis4{FT}) where {FT}
    ξ = basis.ξ
    w = basis.w

    P1_mat = zeros(FT, 4, 4)
    P2_mat = zeros(FT, 4, 4)

    # For child 1 (left/bottom): ξ_fine in [-1, 1] maps to ξ_coarse = (ξ_fine - 1) / 2 in [-1, 0]
    # For child 2 (right/top):   ξ_fine in [-1, 1] maps to ξ_coarse = (ξ_fine + 1) / 2 in [0, 1]
    for i in 1:4
        xi_child1 = (ξ[i] - one(FT)) * FT(0.5)
        xi_child2 = (ξ[i] + one(FT)) * FT(0.5)

        L1 = lagrange4(ξ, xi_child1)
        L2 = lagrange4(ξ, xi_child2)

        for j in 1:4
            P1_mat[i, j] = L1[j]
            P2_mat[i, j] = L2[j]
        end
    end

    # Conservative restriction: R = M_coarse⁻¹ Pᵀ M_fine
    # where M_fine has Jacobian 0.5 relative to coarse element
    R1_mat = zeros(FT, 4, 4)
    R2_mat = zeros(FT, 4, 4)
    for i in 1:4, j in 1:4
        R1_mat[i, j] = (FT(0.5) * w[j] / w[i]) * P1_mat[j, i]
        R2_mat[i, j] = (FT(0.5) * w[j] / w[i]) * P2_mat[j, i]
    end

    P1 = SMatrix{4, 4, FT, 16}(P1_mat)
    P2 = SMatrix{4, 4, FT, 16}(P2_mat)
    R1 = SMatrix{4, 4, FT, 16}(R1_mat)
    R2 = SMatrix{4, 4, FT, 16}(R2_mat)

    return MortarProjection4{FT}(P1, P2, R1, R2)
end

"""
    project_coarse_to_fine(mortar::MortarProjection4, u_coarse)

Prolong coarse face nodal values to the two 2:1 fine child faces.
Returns `(u_fine1, u_fine2)`.
"""
@inline function project_coarse_to_fine(mortar::MortarProjection4{FT}, u_coarse::SVector{4, FT}) where {FT}
    u_fine1 = mortar.P1 * u_coarse
    u_fine2 = mortar.P2 * u_coarse
    return (u_fine1, u_fine2)
end

"""
    restrict_fine_to_coarse(mortar::MortarProjection4, u_fine1, u_fine2)

Conservatively restrict child fluxes back onto the coarse parent face.
"""
@inline function restrict_fine_to_coarse(
    mortar::MortarProjection4{FT},
    u_fine1::SVector{4, FT},
    u_fine2::SVector{4, FT}
) where {FT}
    return mortar.R1 * u_fine1 + mortar.R2 * u_fine2
end

"""
    QuadtreeElement

Hierarchical quadtree node representing a 2D spatial element:
- `id`: Unique element index
- `level`: Refinement level (0 = root)
- `bounds`: (xmin, xmax, ymin, ymax)
- `parent`: Parent element index (0 if root)
- `children`: SVector of 4 child indices (0 if leaf)
- `is_leaf`: Boolean flag indicating active computational cell
"""
mutable struct QuadtreeElement
    id::Int32
    level::Int32
    bounds::NTuple{4, Float64}
    parent::Int32
    children::SVector{4, Int32}
    is_leaf::Bool
end

"""
    QuadtreeGrid2D

Spatial 2D quadtree mesh supporting dynamic AMR and 2:1 balancing.
"""
mutable struct QuadtreeGrid2D
    elements::Vector{QuadtreeElement}
    leaf_ids::Vector{Int32}
    max_level::Int
    mortar::MortarProjection4{Float64}
end

"""
    create_quadtree_2d(Nx, Ny; x_bounds=(0.0, 1.0), y_bounds=(0.0, 1.0), max_level=4)

Initialize a uniform base 2D quadtree grid of Nx × Ny root elements.
"""
function create_quadtree_2d(
    Nx::Int, Ny::Int;
    x_bounds::Tuple{Real, Real} = (0.0, 1.0),
    y_bounds::Tuple{Real, Real} = (0.0, 1.0),
    max_level::Int = 4
)
    basis = gll_basis4(Float64)
    mortar = compute_mortar_projection(basis)

    dx = (x_bounds[2] - x_bounds[1]) / Nx
    dy = (y_bounds[2] - y_bounds[1]) / Ny

    elements = QuadtreeElement[]
    leaf_ids = Int32[]

    id = Int32(1)
    for iy in 1:Ny, ix in 1:Nx
        xmin = x_bounds[1] + (ix - 1) * dx
        xmax = xmin + dx
        ymin = y_bounds[1] + (iy - 1) * dy
        ymax = ymin + dy

        elem = QuadtreeElement(id, Int32(0), (xmin, xmax, ymin, ymax), Int32(0), SVector{4, Int32}(0, 0, 0, 0), true)
        push!(elements, elem)
        push!(leaf_ids, id)
        id += 1
    end

    return QuadtreeGrid2D(elements, leaf_ids, max_level, mortar)
end

"""
    refine_element!(tree::QuadtreeGrid2D, elem_id::Integer)

Refine leaf element `elem_id` into 4 equal quadrants (children).
"""
function refine_element!(tree::QuadtreeGrid2D, elem_id::Integer)
    parent = tree.elements[elem_id]
    (!parent.is_leaf || parent.level >= tree.max_level) && return Int32[]

    xmin, xmax, ymin, ymax = parent.bounds
    xmid = 0.5 * (xmin + xmax)
    ymid = 0.5 * (ymin + ymax)
    new_lvl = parent.level + 1

    # 4 quadrants: SW, SE, NW, NE
    child_bounds = (
        (xmin, xmid, ymin, ymid),
        (xmid, xmax, ymin, ymid),
        (xmin, xmid, ymid, ymax),
        (xmid, xmax, ymid, ymax)
    )

    child_ids = Int32[]
    start_id = Int32(length(tree.elements) + 1)

    for i in 1:4
        cid = start_id + Int32(i - 1)
        celem = QuadtreeElement(cid, new_lvl, child_bounds[i], Int32(elem_id), SVector{4, Int32}(0, 0, 0, 0), true)
        push!(tree.elements, celem)
        push!(child_ids, cid)
    end

    parent.is_leaf = false
    parent.children = SVector{4, Int32}(child_ids...)

    filter!(id -> id != elem_id, tree.leaf_ids)
    append!(tree.leaf_ids, child_ids)

    return child_ids
end

"""
    coarsen_element!(tree::QuadtreeGrid2D, parent_id::Integer)

Coarsen the 4 sibling children of `parent_id` back into a single leaf element.
"""
function coarsen_element!(tree::QuadtreeGrid2D, parent_id::Integer)
    parent = tree.elements[parent_id]
    parent.is_leaf && return false
    for cid in parent.children
        !tree.elements[cid].is_leaf && return false
    end

    for cid in parent.children
        tree.elements[cid].is_leaf = false
        filter!(id -> id != cid, tree.leaf_ids)
    end

    parent.is_leaf = true
    push!(tree.leaf_ids, Int32(parent_id))
    return true
end

"""
    evaluate_refinement_criteria(Jx, Jy, Jz, gradB_x, gradB_y; J_crit=1.0, gradB_crit=0.5)

Physical criteria evaluation for quadtree AMR:
Returns `+1` (refine), `-1` (coarsen), or `0` (keep).
"""
function evaluate_refinement_criteria(
    J_mag::Real,
    gradB_mag::Real;
    J_crit::Real = 1.0,
    gradB_crit::Real = 0.5
)
    if J_mag > J_crit || gradB_mag > gradB_crit
        return 1
    elseif J_mag < 0.2 * J_crit && gradB_mag < 0.2 * gradB_crit
        return -1
    else
        return 0
    end
end

"""
    balance_quadtree!(tree::QuadtreeGrid2D)

Enforce 2:1 balancing so no adjacent leaf elements differ by more than 1 refinement level.
"""
function balance_quadtree!(tree::QuadtreeGrid2D)
    changed = true
    while changed
        changed = false
        leaves = copy(tree.leaf_ids)
        for lid in leaves
            elem = tree.elements[lid]
            # Check level compatibility
            for other_id in leaves
                other_id == lid && continue
                other = tree.elements[other_id]
                if abs(elem.level - other.level) > 1
                    # If neighboring elements differ by > 1 level, refine coarser element
                    # Check geometric adjacency:
                    b1 = elem.bounds
                    b2 = other.bounds
                    x_overlap = max(0.0, min(b1[2], b2[2]) - max(b1[1], b2[1]))
                    y_overlap = max(0.0, min(b1[4], b2[4]) - max(b1[3], b2[3]))
                    if (x_overlap > 0 && (b1[3] == b2[4] || b1[4] == b2[3])) ||
                       (y_overlap > 0 && (b1[1] == b2[2] || b1[2] == b2[1]))
                        target = elem.level < other.level ? elem.id : other.id
                        if tree.elements[target].is_leaf
                            refine_element!(tree, target)
                            changed = true
                            break
                        end
                    end
                end
            end
            changed && break
        end
    end
    return tree
end

end # module SpatialAMR
