module SpatialAMR

using StaticArrays
using ..BasisGLL: GLLBasis4, gll_basis4
using ..CFLAlleviation: lagrange4

export MortarProjection4, compute_mortar_projection,
    project_coarse_to_fine, restrict_fine_to_coarse,
    project_2d_coarse_to_fine, restrict_2d_fine_to_coarse,
    compute_mortar_face_flux,
    QuadtreeElement, QuadtreeGrid2D,
    create_quadtree_2d, refine_element!, coarsen_element!,
    evaluate_refinement_criteria, balance_quadtree!,
    AMRFields2D, allocate_amr_fields_2d,
    refine_amr_element!, coarsen_amr_element!,
    adapt_grid!, step_amr_fields!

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
    project_2d_coarse_to_fine(mortar::MortarProjection4{FT}, u_coarse::AbstractMatrix{FT}) where FT

Prolong a 4×4 coarse element polynomial to its 4 child quadrants (SW, SE, NW, NE).
Returns `(u1, u2, u3, u4)` where each child is an `SMatrix{4, 4, FT, 16}`.
"""
@inline function project_2d_coarse_to_fine(mortar::MortarProjection4{FT}, u_coarse::AbstractMatrix{FT}) where {FT}
    uc = SMatrix{4, 4, FT, 16}(u_coarse)
    P1 = mortar.P1
    P2 = mortar.P2
    u1 = P1 * uc * P1' # SW: x in [-1, 0], y in [-1, 0]
    u2 = P2 * uc * P1' # SE: x in [0, 1],  y in [-1, 0]
    u3 = P1 * uc * P2' # NW: x in [-1, 0], y in [0, 1]
    u4 = P2 * uc * P2' # NE: x in [0, 1],  y in [0, 1]
    return (u1, u2, u3, u4)
end

"""
    restrict_2d_fine_to_coarse(mortar::MortarProjection4{FT}, u1, u2, u3, u4) where FT

Conservatively restrict 4 child quadrant states (SW, SE, NW, NE) to the parent 4×4 coarse element.
Satisfies machine-precision 2D integral conservation.
"""
@inline function restrict_2d_fine_to_coarse(
        mortar::MortarProjection4{FT},
        u1::AbstractMatrix{FT},
        u2::AbstractMatrix{FT},
        u3::AbstractMatrix{FT},
        u4::AbstractMatrix{FT}
    ) where {FT}
    R1 = mortar.R1
    R2 = mortar.R2
    u_c = R1 * u1 * R1' + R2 * u2 * R1' + R1 * u3 * R2' + R2 * u4 * R2'
    return SMatrix{4, 4, FT, 16}(u_c)
end

"""
    compute_mortar_face_flux(mortar::MortarProjection4{FT}, u_coarse, u_fine1, u_fine2, wavespeed::FT) where FT

Compute conservative 2:1 non-conforming interface numerical fluxes:
- Prolongs coarse face state to the two fine child faces using `P1` and `P2`.
- Evaluates Rusanov / Lax-Friedrichs numerical fluxes on the two fine sub-faces.
- Restricts the fine fluxes back to the coarse face using `R1` and `R2`.
Returns `(F_coarse, F_fine1, F_fine2)` satisfying `∫ F_coarse dξ = 0.5 ∫ F_fine1 dξ + 0.5 ∫ F_fine2 dξ`
to machine precision (< 10⁻¹⁴).
"""
@inline function compute_mortar_face_flux(
        mortar::MortarProjection4{FT},
        u_coarse::SVector{4, FT},
        u_fine1::SVector{4, FT},
        u_fine2::SVector{4, FT},
        wavespeed::FT
    ) where {FT}
    u_c1, u_c2 = project_coarse_to_fine(mortar, u_coarse)

    # Numerical fluxes on fine subfaces
    F1 = SVector{4, FT}(ntuple(i -> FT(0.5) * (u_c1[i] + u_fine1[i]) - FT(0.5) * wavespeed * (u_fine1[i] - u_c1[i]), 4))
    F2 = SVector{4, FT}(ntuple(i -> FT(0.5) * (u_c2[i] + u_fine2[i]) - FT(0.5) * wavespeed * (u_fine2[i] - u_c2[i]), 4))

    # Conservative restriction to coarse face
    F_coarse = restrict_fine_to_coarse(mortar, F1, F2)

    return (F_coarse, F1, F2)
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
        (xmid, xmax, ymid, ymax),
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

"""
    AMRFields2D{FT}

2D electromagnetic fields and hydrodynamic moments distributed over active leaves of a `QuadtreeGrid2D`:
- Stored as dictionaries mapping element `id` -> `SMatrix{4, 4, FT, 16}` for Bx, By, Bz, Ex, Ey, Ez, rho, Jx, Jy, Jz.
"""
mutable struct AMRFields2D{FT}
    Bx::Dict{Int32, SMatrix{4, 4, FT, 16}}
    By::Dict{Int32, SMatrix{4, 4, FT, 16}}
    Bz::Dict{Int32, SMatrix{4, 4, FT, 16}}
    Ex::Dict{Int32, SMatrix{4, 4, FT, 16}}
    Ey::Dict{Int32, SMatrix{4, 4, FT, 16}}
    Ez::Dict{Int32, SMatrix{4, 4, FT, 16}}
    rho::Dict{Int32, SMatrix{4, 4, FT, 16}}
    Jx::Dict{Int32, SMatrix{4, 4, FT, 16}}
    Jy::Dict{Int32, SMatrix{4, 4, FT, 16}}
    Jz::Dict{Int32, SMatrix{4, 4, FT, 16}}
end

"""
    allocate_amr_fields_2d(tree::QuadtreeGrid2D, FT::Type = Float64)

Allocate zeroed electromagnetic fields and moment structures for all leaf elements of `tree`.
"""
function allocate_amr_fields_2d(tree::QuadtreeGrid2D, FT::Type = Float64)
    Bx = Dict{Int32, SMatrix{4, 4, FT, 16}}()
    By = Dict{Int32, SMatrix{4, 4, FT, 16}}()
    Bz = Dict{Int32, SMatrix{4, 4, FT, 16}}()
    Ex = Dict{Int32, SMatrix{4, 4, FT, 16}}()
    Ey = Dict{Int32, SMatrix{4, 4, FT, 16}}()
    Ez = Dict{Int32, SMatrix{4, 4, FT, 16}}()
    rho = Dict{Int32, SMatrix{4, 4, FT, 16}}()
    Jx = Dict{Int32, SMatrix{4, 4, FT, 16}}()
    Jy = Dict{Int32, SMatrix{4, 4, FT, 16}}()
    Jz = Dict{Int32, SMatrix{4, 4, FT, 16}}()

    zero_mat = zeros(SMatrix{4, 4, FT, 16})
    for lid in tree.leaf_ids
        Bx[lid] = zero_mat
        By[lid] = zero_mat
        Bz[lid] = zero_mat
        Ex[lid] = zero_mat
        Ey[lid] = zero_mat
        Ez[lid] = zero_mat
        rho[lid] = zero_mat
        Jx[lid] = zero_mat
        Jy[lid] = zero_mat
        Jz[lid] = zero_mat
    end

    return AMRFields2D{FT}(Bx, By, Bz, Ex, Ey, Ez, rho, Jx, Jy, Jz)
end

"""
    refine_amr_element!(tree::QuadtreeGrid2D, fields::AMRFields2D{FT}, elem_id::Integer) where FT

Refine quadtree element `elem_id` into 4 children and prolong all electromagnetic and moment fields.
"""
function refine_amr_element!(tree::QuadtreeGrid2D, fields::AMRFields2D{FT}, elem_id::Integer) where {FT}
    child_ids = refine_element!(tree, elem_id)
    isempty(child_ids) && return child_ids

    # Prolong fields from parent to the 4 children
    for f in (fields.Bx, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez, fields.rho, fields.Jx, fields.Jy, fields.Jz)
        if haskey(f, Int32(elem_id))
            u_c = f[Int32(elem_id)]
            u1, u2, u3, u4 = project_2d_coarse_to_fine(tree.mortar, u_c)
            f[child_ids[1]] = u1
            f[child_ids[2]] = u2
            f[child_ids[3]] = u3
            f[child_ids[4]] = u4
            delete!(f, Int32(elem_id))
        end
    end
    return child_ids
end

"""
    coarsen_amr_element!(tree::QuadtreeGrid2D, fields::AMRFields2D{FT}, parent_id::Integer) where FT

Coarsen the 4 sibling children of `parent_id` back into the parent element, restricting all fields conservatively.
"""
function coarsen_amr_element!(tree::QuadtreeGrid2D, fields::AMRFields2D{FT}, parent_id::Integer) where {FT}
    parent = tree.elements[parent_id]
    parent.is_leaf && return false
    for cid in parent.children
        !tree.elements[cid].is_leaf && return false
    end

    cids = parent.children
    for f in (fields.Bx, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez, fields.rho, fields.Jx, fields.Jy, fields.Jz)
        if all(haskey(f, cid) for cid in cids)
            u_c = restrict_2d_fine_to_coarse(tree.mortar, f[cids[1]], f[cids[2]], f[cids[3]], f[cids[4]])
            f[Int32(parent_id)] = u_c
            for cid in cids
                delete!(f, cid)
            end
        end
    end

    return coarsen_element!(tree, parent_id)
end

"""
    adapt_grid!(tree::QuadtreeGrid2D, fields::AMRFields2D{FT};
                J_crit::Real = 1.0, gradB_crit::Real = 0.5) where FT

Dynamically adapt the quadtree mesh based on physical thresholds:
- Refines elements exceeding `J_crit` or `gradB_crit` (e.g. current sheets or shock fronts)
- Coarsens elements with low activity
- Balances the mesh to maintain 2:1 refinement ratios across element faces.
"""
function adapt_grid!(
        tree::QuadtreeGrid2D,
        fields::AMRFields2D{FT};
        J_crit::Real = 1.0,
        gradB_crit::Real = 0.5
    ) where {FT}
    leaves = copy(tree.leaf_ids)
    for lid in leaves
        !haskey(fields.Jx, lid) && continue

        # Compute max magnitude of J in element
        Jx = fields.Jx[lid]
        Jy = fields.Jy[lid]
        Jz = fields.Jz[lid]
        J_mag = zero(FT)
        for j in 1:4, i in 1:4
            mag = sqrt(Jx[i, j]^2 + Jy[i, j]^2 + Jz[i, j]^2)
            J_mag = max(J_mag, mag)
        end

        # Approximate gradB magnitude from B field difference
        Bx = fields.Bx[lid]
        By = fields.By[lid]
        Bz = fields.Bz[lid]
        dB_dx = (Bx[4, 2] - Bx[1, 2])^2 + (By[4, 2] - By[1, 2])^2 + (Bz[4, 2] - Bz[1, 2])^2
        dB_dy = (Bx[2, 4] - Bx[2, 1])^2 + (By[2, 4] - By[2, 1])^2 + (Bz[2, 4] - Bz[2, 1])^2
        gradB_mag = sqrt(dB_dx + dB_dy)

        criterion = evaluate_refinement_criteria(J_mag, gradB_mag; J_crit = J_crit, gradB_crit = gradB_crit)
        if criterion == 1 && tree.elements[lid].level < tree.max_level
            refine_amr_element!(tree, fields, lid)
        end
    end

    # Check for coarsening opportunity if all 4 sibling children are leaves with low activity
    parent_candidates = Set{Int32}()
    for lid in tree.leaf_ids
        p = tree.elements[lid].parent
        p > 0 && push!(parent_candidates, p)
    end
    for pid in parent_candidates
        parent = tree.elements[pid]
        all_leaves = all(cid -> tree.elements[cid].is_leaf, parent.children)
        if all_leaves
            all_low = true
            for cid in parent.children
                if haskey(fields.Jx, cid)
                    Jx = fields.Jx[cid]
                    Jy = fields.Jy[cid]
                    Jz = fields.Jz[cid]
                    J_mag = maximum(sqrt.(Jx .^ 2 .+ Jy .^ 2 .+ Jz .^ 2))
                    if J_mag >= 0.2 * J_crit
                        all_low = false
                        break
                    end
                end
            end
            if all_low
                coarsen_amr_element!(tree, fields, pid)
            end
        end
    end

    balance_quadtree!(tree)
    # Ensure all newly refined elements after balancing have field values prolonged
    for lid in tree.leaf_ids
        if !haskey(fields.Bx, lid)
            p = tree.elements[lid].parent
            if p > 0 && haskey(fields.Bx, p)
                cids = tree.elements[p].children
                for f in (fields.Bx, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez, fields.rho, fields.Jx, fields.Jy, fields.Jz)
                    u1, u2, u3, u4 = project_2d_coarse_to_fine(tree.mortar, f[p])
                    f[cids[1]] = u1
                    f[cids[2]] = u2
                    f[cids[3]] = u3
                    f[cids[4]] = u4
                    delete!(f, p)
                end
            else
                zero_mat = zeros(SMatrix{4, 4, FT, 16})
                fields.Bx[lid] = zero_mat
                fields.By[lid] = zero_mat
                fields.Bz[lid] = zero_mat
                fields.Ex[lid] = zero_mat
                fields.Ey[lid] = zero_mat
                fields.Ez[lid] = zero_mat
                fields.rho[lid] = zero_mat
                fields.Jx[lid] = zero_mat
                fields.Jy[lid] = zero_mat
                fields.Jz[lid] = zero_mat
            end
        end
    end

    return tree
end

"""
    step_amr_fields!(tree::QuadtreeGrid2D, fields::AMRFields2D{FT}, dt::Real; c_speed::Real = 1.0) where FT

Advance AMR electromagnetic fields across quadtree elements over time step `dt`,
computing interior DG curl derivatives and evaluating conservative 2:1 non-conforming
mortar face fluxes (`compute_mortar_face_flux`) across refined element interfaces.
"""
function step_amr_fields!(
        tree::QuadtreeGrid2D,
        fields::AMRFields2D{FT},
        dt::Real;
        c_speed::Real = 1.0
    ) where {FT}
    dt_ft = FT(dt)
    basis = gll_basis4(FT)
    D = basis.D
    w = basis.w
    wavespeed = FT(c_speed)

    # 1. Advance E from current source and compute interior Faraday curl(-E)
    dBx = Dict{Int32, SMatrix{4, 4, FT, 16}}()
    dBy = Dict{Int32, SMatrix{4, 4, FT, 16}}()
    dBz = Dict{Int32, SMatrix{4, 4, FT, 16}}()

    for lid in tree.leaf_ids
        if haskey(fields.Ex, lid) && haskey(fields.Jx, lid)
            fields.Ex[lid] = fields.Ex[lid] - dt_ft * fields.Jx[lid]
            fields.Ey[lid] = fields.Ey[lid] - dt_ft * fields.Jy[lid]
            fields.Ez[lid] = fields.Ez[lid] - dt_ft * fields.Jz[lid]
        end
        if haskey(fields.Ex, lid) && haskey(fields.Bx, lid)
            elem = tree.elements[lid]
            dx_e = FT(elem.bounds[2] - elem.bounds[1])
            dy_e = FT(elem.bounds[4] - elem.bounds[3])
            jac_x = FT(2.0) / dx_e
            jac_y = FT(2.0) / dy_e

            Ex_e = fields.Ex[lid]
            Ey_e = fields.Ey[lid]
            Ez_e = fields.Ez[lid]

            # Volume curl: dBx/dt = -dEz/dy, dBy/dt = dEz/dx, dBz/dt = -(dEy/dx - dEx/dy)
            dEz_dx = jac_x * (D * Ez_e)
            dEz_dy = jac_y * (Ez_e * D')
            dEy_dx = jac_x * (D * Ey_e)
            dEx_dy = jac_y * (Ex_e * D')

            dBx[lid] = -dEz_dy
            dBy[lid] = dEz_dx
            dBz[lid] = -(dEy_dx - dEx_dy)
        end
    end

    # 2. Evaluate 2:1 mortar and conforming interface fluxes across vertical (x-normal) faces
    leaves = tree.leaf_ids
    tol = 1.0e-12
    for lid in leaves
        !haskey(dBz, lid) && continue
        elem = tree.elements[lid]
        xmin, xmax, ymin, ymax = elem.bounds
        dx_c = FT(xmax - xmin)
        jac_c = FT(2.0) / dx_c

        # Find right neighbors (b2[1] ≈ xmax)
        right_nbs = Int32[]
        for oid in leaves
            oid == lid && continue
            b2 = tree.elements[oid].bounds
            if abs(b2[1] - xmax) < tol && min(ymax, b2[4]) - max(ymin, b2[3]) > tol
                push!(right_nbs, oid)
            end
        end

        if length(right_nbs) == 1 && tree.elements[right_nbs[1]].level == elem.level
            rid = right_nbs[1]
            u_L = SVector{4, FT}(ntuple(j -> fields.Ey[lid][4, j], 4))
            u_R = SVector{4, FT}(ntuple(j -> fields.Ey[rid][1, j], 4))
            F_num = SVector{4, FT}(ntuple(j -> FT(0.5) * (u_L[j] + u_R[j]) - FT(0.5) * wavespeed * (u_R[j] - u_L[j]), 4))

            pen_L = SMatrix{4, 4, FT, 16}(
                ntuple(idx -> begin
                    i = mod1(idx, 4); j = cld(idx, 4)
                    i == 4 ? -(jac_c / w[4]) * (F_num[j] - u_L[j]) : zero(FT)
                end, 16)
            )
            pen_R = SMatrix{4, 4, FT, 16}(
                ntuple(idx -> begin
                    i = mod1(idx, 4); j = cld(idx, 4)
                    i == 1 ? (jac_c / w[1]) * (F_num[j] - u_R[j]) : zero(FT)
                end, 16)
            )
            dBz[lid] = dBz[lid] + pen_L
            dBz[rid] = dBz[rid] + pen_R
        elseif length(right_nbs) == 2
            # Sort fine neighbors by ymin (child 1 = lower, child 2 = upper)
            if tree.elements[right_nbs[1]].bounds[3] > tree.elements[right_nbs[2]].bounds[3]
                right_nbs[1], right_nbs[2] = right_nbs[2], right_nbs[1]
            end
            f1, f2 = right_nbs[1], right_nbs[2]
            if tree.elements[f1].level == elem.level + 1 && tree.elements[f2].level == elem.level + 1
                u_c = SVector{4, FT}(ntuple(j -> fields.Ey[lid][4, j], 4))
                u_f1 = SVector{4, FT}(ntuple(j -> fields.Ey[f1][1, j], 4))
                u_f2 = SVector{4, FT}(ntuple(j -> fields.Ey[f2][1, j], 4))
                F_c, F1, F2 = compute_mortar_face_flux(tree.mortar, u_c, u_f1, u_f2, wavespeed)
                jac_f = FT(2.0) * jac_c

                pen_c = SMatrix{4, 4, FT, 16}(
                    ntuple(idx -> begin
                        i = mod1(idx, 4); j = cld(idx, 4)
                        i == 4 ? -(jac_c / w[4]) * (F_c[j] - u_c[j]) : zero(FT)
                    end, 16)
                )
                pen_f1 = SMatrix{4, 4, FT, 16}(
                    ntuple(idx -> begin
                        i = mod1(idx, 4); j = cld(idx, 4)
                        i == 1 ? (jac_f / w[1]) * (F1[j] - u_f1[j]) : zero(FT)
                    end, 16)
                )
                pen_f2 = SMatrix{4, 4, FT, 16}(
                    ntuple(idx -> begin
                        i = mod1(idx, 4); j = cld(idx, 4)
                        i == 1 ? (jac_f / w[1]) * (F2[j] - u_f2[j]) : zero(FT)
                    end, 16)
                )
                dBz[lid] = dBz[lid] + pen_c
                dBz[f1] = dBz[f1] + pen_f1
                dBz[f2] = dBz[f2] + pen_f2
            end
        end
    end

    for lid in leaves
        if haskey(dBx, lid)
            fields.Bx[lid] = fields.Bx[lid] + dt_ft * dBx[lid]
            fields.By[lid] = fields.By[lid] + dt_ft * dBy[lid]
            fields.Bz[lid] = fields.Bz[lid] + dt_ft * dBz[lid]
        end
    end

    return nothing
end

end # module SpatialAMR
