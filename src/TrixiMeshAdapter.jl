module TrixiMeshAdapter

using StaticArrays
using LinearAlgebra
using Trixi

using ..BasisGLL: GLLBasis
using ..Grids: BlockManager
using ..Grids2D: PhaseGrid2D3V, PhaseSpacePool2D3V
using ..Curvilinear: AbstractCurvilinearMapping2D, AbstractCurvilinearMapping3D,
    CurvilinearMetric2D, CurvilinearMetric3D
using ..SpatialAMR: MortarProjection4, compute_mortar_projection

export TrixiMortarL2Operators,
    build_trixi_mortar_l2,
    build_trixi_structured_metrics_2d,
    build_trixi_structured_metrics_3d,
    curvilinear_vlasov_x_advection_2d!,
    apply_mortar_x_fluxes_2d!

# ==============================================================================
# 1. Trixi StructuredMesh Metric Adapter (2D & 3D)
# ==============================================================================

"""
    build_trixi_structured_metrics_2d(mapping::AbstractCurvilinearMapping2D,
                                      Nx::Int, Ny::Int, basis::GLLBasis;
                                      FT::Type = Float64,
                                      periodicity::NTuple{2, Bool} = (true, true))

Construct a `Trixi.StructuredMesh{2, FT}` from `mapping` and evaluate node coordinates,
contravariant metric vectors `Ja^ξ, Ja^η`, and Jacobian determinants using Trixi's
DGSEM structured-mesh metric kernels (`Trixi.calc_node_coordinates!`,
`Trixi.calc_jacobian_matrix!`, `Trixi.calc_contravariant_vectors!`,
`Trixi.calc_inverse_jacobian!`).

Returns `(metrics::CurvilinearMetric2D{FT}, mesh::Trixi.StructuredMesh{2, FT})`.
"""
function build_trixi_structured_metrics_2d(
        mapping::AbstractCurvilinearMapping2D,
        Nx::Int,
        Ny::Int,
        basis::GLLBasis;
        FT::Type = Float64,
        periodicity::NTuple{2, Bool} = (true, true)
    )
    P = length(basis.ξ)
    trixi_basis = Trixi.LobattoLegendreBasis(FT, P - 1)
    trixi_mapping = (xi, eta) -> begin
        x_val, y_val = mapping(xi, eta)
        return SVector{2, FT}(FT(x_val), FT(y_val))
    end
    mesh = Trixi.StructuredMesh((Nx, Ny), trixi_mapping; RealT = FT, periodicity = periodicity)

    n_elements = Nx * Ny
    node_coordinates = zeros(FT, 2, P, P, n_elements)
    jacobian_matrix = zeros(FT, 2, 2, P, P, n_elements)
    contravariant_vectors = zeros(FT, 2, 2, P, P, n_elements)
    inverse_jacobian = zeros(FT, P, P, n_elements)

    x = zeros(FT, P, P, Nx, Ny)
    y = zeros(FT, P, P, Nx, Ny)
    J = zeros(FT, P, P, Nx, Ny)
    inv_J = zeros(FT, P, P, Nx, Ny)
    Ja_xi_1 = zeros(FT, P, P, Nx, Ny)
    Ja_xi_2 = zeros(FT, P, P, Nx, Ny)
    Ja_eta_1 = zeros(FT, P, P, Nx, Ny)
    Ja_eta_2 = zeros(FT, P, P, Nx, Ny)

    linear_indices = LinearIndices((Nx, Ny))
    for iy in 1:Ny, ix in 1:Nx
        element = linear_indices[ix, iy]
        Trixi.calc_node_coordinates!(
            node_coordinates, element, ix, iy, mesh.mapping, mesh, trixi_basis
        )
        Trixi.calc_jacobian_matrix!(
            jacobian_matrix, element, node_coordinates, trixi_basis
        )
        Trixi.calc_contravariant_vectors!(
            contravariant_vectors, element, jacobian_matrix
        )
        Trixi.calc_inverse_jacobian!(
            inverse_jacobian, element, jacobian_matrix
        )

        for ay in 1:P, ax in 1:P
            x[ax, ay, ix, iy] = node_coordinates[1, ax, ay, element]
            y[ax, ay, ix, iy] = node_coordinates[2, ax, ay, element]
            inv_j = inverse_jacobian[ax, ay, element]
            @assert inv_j > 0 "Non-positive Trixi inverse Jacobian $inv_j at ($ax, $ay, $ix, $iy)"
            inv_J[ax, ay, ix, iy] = inv_j
            J[ax, ay, ix, iy] = one(FT) / inv_j
            Ja_xi_1[ax, ay, ix, iy] = contravariant_vectors[1, 1, ax, ay, element]
            Ja_xi_2[ax, ay, ix, iy] = contravariant_vectors[2, 1, ax, ay, element]
            Ja_eta_1[ax, ay, ix, iy] = contravariant_vectors[1, 2, ax, ay, element]
            Ja_eta_2[ax, ay, ix, iy] = contravariant_vectors[2, 2, ax, ay, element]
        end
    end

    metrics = CurvilinearMetric2D{FT}(
        Nx, Ny, x, y, J, inv_J, Ja_xi_1, Ja_xi_2, Ja_eta_1, Ja_eta_2
    )
    return (metrics, mesh)
end

"""
    build_trixi_structured_metrics_3d(mapping::AbstractCurvilinearMapping3D,
                                      Nx::Int, Ny::Int, Nz::Int, basis::GLLBasis;
                                      FT::Type = Float64,
                                      periodicity::NTuple{3, Bool} = (true, true, true))

Construct a `Trixi.StructuredMesh{3, FT}` from `mapping` and evaluate 3D curvilinear
metrics via Trixi's Kopriva curl-invariant cross-product metric kernels.
Returns `(metrics::CurvilinearMetric3D{FT}, mesh::Trixi.StructuredMesh{3, FT})`.
"""
function build_trixi_structured_metrics_3d(
        mapping::AbstractCurvilinearMapping3D,
        Nx::Int,
        Ny::Int,
        Nz::Int,
        basis::GLLBasis;
        FT::Type = Float64,
        periodicity::NTuple{3, Bool} = (true, true, true)
    )
    P = length(basis.ξ)
    trixi_basis = Trixi.LobattoLegendreBasis(FT, P - 1)
    trixi_mapping = (xi, eta, zeta) -> begin
        xv, yv, zv = mapping(xi, eta, zeta)
        return SVector{3, FT}(FT(xv), FT(yv), FT(zv))
    end
    mesh = Trixi.StructuredMesh((Nx, Ny, Nz), trixi_mapping; RealT = FT, periodicity = periodicity)

    n_elements = Nx * Ny * Nz
    node_coordinates = zeros(FT, 3, P, P, P, n_elements)
    jacobian_matrix = zeros(FT, 3, 3, P, P, P, n_elements)
    contravariant_vectors = zeros(FT, 3, 3, P, P, P, n_elements)
    inverse_jacobian = zeros(FT, P, P, P, n_elements)

    x = zeros(FT, P, P, P, Nx, Ny, Nz)
    y = zeros(FT, P, P, P, Nx, Ny, Nz)
    z = zeros(FT, P, P, P, Nx, Ny, Nz)
    J = zeros(FT, P, P, P, Nx, Ny, Nz)
    inv_J = zeros(FT, P, P, P, Nx, Ny, Nz)
    Ja1_x = zeros(FT, P, P, P, Nx, Ny, Nz)
    Ja1_y = zeros(FT, P, P, P, Nx, Ny, Nz)
    Ja1_z = zeros(FT, P, P, P, Nx, Ny, Nz)
    Ja2_x = zeros(FT, P, P, P, Nx, Ny, Nz)
    Ja2_y = zeros(FT, P, P, P, Nx, Ny, Nz)
    Ja2_z = zeros(FT, P, P, P, Nx, Ny, Nz)
    Ja3_x = zeros(FT, P, P, P, Nx, Ny, Nz)
    Ja3_y = zeros(FT, P, P, P, Nx, Ny, Nz)
    Ja3_z = zeros(FT, P, P, P, Nx, Ny, Nz)

    linear_indices = LinearIndices((Nx, Ny, Nz))
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        element = linear_indices[ix, iy, iz]
        Trixi.calc_node_coordinates!(
            node_coordinates, element, ix, iy, iz, mesh.mapping, mesh, trixi_basis
        )
        Trixi.calc_jacobian_matrix!(
            jacobian_matrix, element, node_coordinates, trixi_basis
        )
        Trixi.calc_contravariant_vectors!(
            contravariant_vectors, element, jacobian_matrix, node_coordinates, trixi_basis
        )
        Trixi.calc_inverse_jacobian!(
            inverse_jacobian, element, jacobian_matrix, trixi_basis
        )

        for az in 1:P, ay in 1:P, ax in 1:P
            x[ax, ay, az, ix, iy, iz] = node_coordinates[1, ax, ay, az, element]
            y[ax, ay, az, ix, iy, iz] = node_coordinates[2, ax, ay, az, element]
            z[ax, ay, az, ix, iy, iz] = node_coordinates[3, ax, ay, az, element]
            inv_j = inverse_jacobian[ax, ay, az, element]
            @assert inv_j > 0 "Non-positive 3D Trixi inverse Jacobian $inv_j at ($ax, $ay, $az, $ix, $iy, $iz)"
            inv_J[ax, ay, az, ix, iy, iz] = inv_j
            J[ax, ay, az, ix, iy, iz] = one(FT) / inv_j

            Ja1_x[ax, ay, az, ix, iy, iz] = contravariant_vectors[1, 1, ax, ay, az, element]
            Ja1_y[ax, ay, az, ix, iy, iz] = contravariant_vectors[2, 1, ax, ay, az, element]
            Ja1_z[ax, ay, az, ix, iy, iz] = contravariant_vectors[3, 1, ax, ay, az, element]

            Ja2_x[ax, ay, az, ix, iy, iz] = contravariant_vectors[1, 2, ax, ay, az, element]
            Ja2_y[ax, ay, az, ix, iy, iz] = contravariant_vectors[2, 2, ax, ay, az, element]
            Ja2_z[ax, ay, az, ix, iy, iz] = contravariant_vectors[3, 2, ax, ay, az, element]

            Ja3_x[ax, ay, az, ix, iy, iz] = contravariant_vectors[1, 3, ax, ay, az, element]
            Ja3_y[ax, ay, az, ix, iy, iz] = contravariant_vectors[2, 3, ax, ay, az, element]
            Ja3_z[ax, ay, az, ix, iy, iz] = contravariant_vectors[3, 3, ax, ay, az, element]
        end
    end

    metrics = CurvilinearMetric3D{FT}(
        Nx, Ny, Nz, x, y, z, J, inv_J,
        Ja1_x, Ja1_y, Ja1_z, Ja2_x, Ja2_y, Ja2_z, Ja3_x, Ja3_y, Ja3_z
    )
    return (metrics, mesh)
end

# ==============================================================================
# 2. Coupled Curvilinear X-Advection with Inter-Element Upwind Surface Fluxes
# ==============================================================================

"""
    curvilinear_vlasov_x_advection_2d!(rhs::AbstractArray{FT, 4}, f_arr::AbstractArray{FT, 4},
                                       vx::Real, vy::Real, metrics::CurvilinearMetric2D{FT},
                                       basis::GLLBasis; periodic::NTuple{2, Bool} = (true, true)) where FT

Evaluate the full 2D curvilinear spatial advection RHS (volume divergence + inter-element
upwind SAT surface fluxes) for a 4D spatial slice `f_arr[ax, ay, ix, iy]` at velocity `(vx, vy)`:
- Preserves uniform free-stream states `f ≡ C` to machine precision (`< 1e-14`) under the
  discrete Geometric Conservation Law (GCL).
- Conserves total Jacobian-weighted mass `∑ w_ax w_ay J f` to machine precision on periodic domains.
- Propagates advected waves across curvilinear element interfaces via upwind numerical fluxes.
"""
function curvilinear_vlasov_x_advection_2d!(
        rhs::AbstractArray{FT, 4},
        f_arr::AbstractArray{FT, 4},
        vx::Real,
        vy::Real,
        metrics::CurvilinearMetric2D{FT},
        basis::GLLBasis;
        periodic::NTuple{2, Bool} = (true, true)
    ) where {FT}
    P = length(basis.ξ)
    Nx, Ny = metrics.Nx, metrics.Ny
    D = basis.D
    w = basis.w
    vx_ft = FT(vx)
    vy_ft = FT(vy)

    F_xi = zeros(FT, P, P)
    F_eta = zeros(FT, P, P)

    @inbounds for iy in 1:Ny, ix in 1:Nx
        # 1. Volume divergence in conservative contravariant form
        for ay in 1:P, ax in 1:P
            ju_xi = metrics.Ja_xi_1[ax, ay, ix, iy] * vx_ft + metrics.Ja_xi_2[ax, ay, ix, iy] * vy_ft
            ju_eta = metrics.Ja_eta_1[ax, ay, ix, iy] * vx_ft + metrics.Ja_eta_2[ax, ay, ix, iy] * vy_ft
            f_val = f_arr[ax, ay, ix, iy]
            F_xi[ax, ay] = ju_xi * f_val
            F_eta[ax, ay] = ju_eta * f_val
        end

        for ay in 1:P, ax in 1:P
            dF_xi = zero(FT)
            dF_eta = zero(FT)
            for m in 1:P
                dF_xi += FT(D[ax, m]) * F_xi[m, ay]
                dF_eta += FT(D[ay, m]) * F_eta[ax, m]
            end
            rhs[ax, ay, ix, iy] = -metrics.inv_J[ax, ay, ix, iy] * (dF_xi + dF_eta)
        end

        # 2. Inter-element upwind SAT surface penalties along xi (ax = 1 and ax = P)
        ix_L = ix > 1 ? ix - 1 : (periodic[1] ? Nx : 0)
        ix_R = ix < Nx ? ix + 1 : (periodic[1] ? 1 : 0)

        for ay in 1:P
            if ix_L > 0
                ju_xi_L = metrics.Ja_xi_1[1, ay, ix, iy] * vx_ft + metrics.Ja_xi_2[1, ay, ix, iy] * vy_ft
                f_minus = f_arr[P, ay, ix_L, iy]
                f_plus = f_arr[1, ay, ix, iy]
                f_int = ju_xi_L * f_plus
                f_star = FT(0.5) * ju_xi_L * (f_minus + f_plus) + FT(0.5) * abs(ju_xi_L) * (f_minus - f_plus)
                rhs[1, ay, ix, iy] += metrics.inv_J[1, ay, ix, iy] * (f_star - f_int) / FT(w[1])
            end

            if ix_R > 0
                ju_xi_R = metrics.Ja_xi_1[P, ay, ix, iy] * vx_ft + metrics.Ja_xi_2[P, ay, ix, iy] * vy_ft
                f_minus = f_arr[P, ay, ix, iy]
                f_plus = f_arr[1, ay, ix_R, iy]
                f_int = ju_xi_R * f_minus
                f_star = FT(0.5) * ju_xi_R * (f_minus + f_plus) + FT(0.5) * abs(ju_xi_R) * (f_minus - f_plus)
                rhs[P, ay, ix, iy] -= metrics.inv_J[P, ay, ix, iy] * (f_star - f_int) / FT(w[P])
            end
        end

        # 3. Inter-element upwind SAT surface penalties along eta (ay = 1 and ay = P)
        iy_D = iy > 1 ? iy - 1 : (periodic[2] ? Ny : 0)
        iy_U = iy < Ny ? iy + 1 : (periodic[2] ? 1 : 0)

        for ax in 1:P
            if iy_D > 0
                ju_eta_D = metrics.Ja_eta_1[ax, 1, ix, iy] * vx_ft + metrics.Ja_eta_2[ax, 1, ix, iy] * vy_ft
                f_minus = f_arr[ax, P, ix, iy_D]
                f_plus = f_arr[ax, 1, ix, iy]
                f_int = ju_eta_D * f_plus
                f_star = FT(0.5) * ju_eta_D * (f_minus + f_plus) + FT(0.5) * abs(ju_eta_D) * (f_minus - f_plus)
                rhs[ax, 1, ix, iy] += metrics.inv_J[ax, 1, ix, iy] * (f_star - f_int) / FT(w[1])
            end

            if iy_U > 0
                ju_eta_U = metrics.Ja_eta_1[ax, P, ix, iy] * vx_ft + metrics.Ja_eta_2[ax, P, ix, iy] * vy_ft
                f_minus = f_arr[ax, P, ix, iy]
                f_plus = f_arr[ax, 1, ix, iy_U]
                f_int = ju_eta_U * f_minus
                f_star = FT(0.5) * ju_eta_U * (f_minus + f_plus) + FT(0.5) * abs(ju_eta_U) * (f_minus - f_plus)
                rhs[ax, P, ix, iy] -= metrics.inv_J[ax, P, ix, iy] * (f_star - f_int) / FT(w[P])
            end
        end
    end

    return rhs
end

"""
    curvilinear_vlasov_x_advection_2d!(rhs::AbstractArray{FT, 6}, f_arr::AbstractArray{FT, 6},
                                       block_coords::AbstractMatrix{<:Integer},
                                       neighbors::AbstractMatrix{<:Integer},
                                       metrics::CurvilinearMetric2D{FT},
                                       basis::GLLBasis, grid::PhaseGrid2D3V{FT},
                                       n_active::Integer) where FT

Evaluate the coupled 2D3V curvilinear spatial advection RHS (volume divergence +
inter-element upwind SAT surface fluxes using `neighbors[1:4, b]` for `x-, x+, y-, y+`)
over active velocity blocks `1:n_active`.
"""
function curvilinear_vlasov_x_advection_2d!(
        rhs::AbstractArray{FT, 6},
        f_arr::AbstractArray{FT, 6},
        block_coords::AbstractMatrix{<:Integer},
        neighbors::AbstractMatrix{<:Integer},
        metrics::CurvilinearMetric2D{FT},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        n_active::Integer
    ) where {FT}
    P = length(basis.ξ)
    D = basis.D
    w = basis.w
    ξ = basis.ξ

    fill!(rhs, zero(FT))

    F_xi = zeros(FT, P, P)
    F_eta = zeros(FT, P, P)

    @inbounds for b in 1:n_active
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        ivx = Int(block_coords[3, b])
        ivy = Int(block_coords[4, b])

        nb_xL = Int(neighbors[1, b])
        nb_xR = Int(neighbors[2, b])
        nb_yD = Int(neighbors[3, b])
        nb_yU = Int(neighbors[4, b])

        for δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))

            for ay in 1:P, ax in 1:P
                ju_xi = metrics.Ja_xi_1[ax, ay, ix, iy] * vx + metrics.Ja_xi_2[ax, ay, ix, iy] * vy
                ju_eta = metrics.Ja_eta_1[ax, ay, ix, iy] * vx + metrics.Ja_eta_2[ax, ay, ix, iy] * vy
                f_val = f_arr[β, γ, δ, ax, ay, b]
                F_xi[ax, ay] = ju_xi * f_val
                F_eta[ax, ay] = ju_eta * f_val
            end

            for ay in 1:P, ax in 1:P
                dF_xi = zero(FT)
                dF_eta = zero(FT)
                for m in 1:P
                    dF_xi += FT(D[ax, m]) * F_xi[m, ay]
                    dF_eta += FT(D[ay, m]) * F_eta[ax, m]
                end
                rhs[β, γ, δ, ax, ay, b] = -metrics.inv_J[ax, ay, ix, iy] * (dF_xi + dF_eta)
            end

            # Inter-element xi faces
            for ay in 1:P
                if nb_xL > 0
                    ju_xi_L = metrics.Ja_xi_1[1, ay, ix, iy] * vx + metrics.Ja_xi_2[1, ay, ix, iy] * vy
                    f_minus = f_arr[β, γ, δ, P, ay, nb_xL]
                    f_plus = f_arr[β, γ, δ, 1, ay, b]
                    f_int = ju_xi_L * f_plus
                    f_star = FT(0.5) * ju_xi_L * (f_minus + f_plus) + FT(0.5) * abs(ju_xi_L) * (f_minus - f_plus)
                    rhs[β, γ, δ, 1, ay, b] += metrics.inv_J[1, ay, ix, iy] * (f_star - f_int) / FT(w[1])
                end

                if nb_xR > 0
                    ju_xi_R = metrics.Ja_xi_1[P, ay, ix, iy] * vx + metrics.Ja_xi_2[P, ay, ix, iy] * vy
                    f_minus = f_arr[β, γ, δ, P, ay, b]
                    f_plus = f_arr[β, γ, δ, 1, ay, nb_xR]
                    f_int = ju_xi_R * f_minus
                    f_star = FT(0.5) * ju_xi_R * (f_minus + f_plus) + FT(0.5) * abs(ju_xi_R) * (f_minus - f_plus)
                    rhs[β, γ, δ, P, ay, b] -= metrics.inv_J[P, ay, ix, iy] * (f_star - f_int) / FT(w[P])
                end
            end

            # Inter-element eta faces
            for ax in 1:P
                if nb_yD > 0
                    ju_eta_D = metrics.Ja_eta_1[ax, 1, ix, iy] * vx + metrics.Ja_eta_2[ax, 1, ix, iy] * vy
                    f_minus = f_arr[β, γ, δ, ax, P, nb_yD]
                    f_plus = f_arr[β, γ, δ, ax, 1, b]
                    f_int = ju_eta_D * f_plus
                    f_star = FT(0.5) * ju_eta_D * (f_minus + f_plus) + FT(0.5) * abs(ju_eta_D) * (f_minus - f_plus)
                    rhs[β, γ, δ, ax, 1, b] += metrics.inv_J[ax, 1, ix, iy] * (f_star - f_int) / FT(w[1])
                end

                if nb_yU > 0
                    ju_eta_U = metrics.Ja_eta_1[ax, P, ix, iy] * vx + metrics.Ja_eta_2[ax, P, ix, iy] * vy
                    f_minus = f_arr[β, γ, δ, ax, P, b]
                    f_plus = f_arr[β, γ, δ, ax, 1, nb_yU]
                    f_int = ju_eta_U * f_minus
                    f_star = FT(0.5) * ju_eta_U * (f_minus + f_plus) + FT(0.5) * abs(ju_eta_U) * (f_minus - f_plus)
                    rhs[β, γ, δ, ax, P, b] -= metrics.inv_J[ax, P, ix, iy] * (f_star - f_int) / FT(w[P])
                end
            end
        end
    end
    return rhs
end

function curvilinear_vlasov_x_advection_2d!(
        pool::PhaseSpacePool2D3V{<:AbstractArray{FT, 6}},
        metrics::CurvilinearMetric2D{FT},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        mgr::BlockManager
    ) where {FT}
    return curvilinear_vlasov_x_advection_2d!(
        pool.rhs, pool.f, pool.block_coords, pool.neighbors, metrics, basis, grid, mgr.n_active
    )
end

# ==============================================================================
# 3. Trixi MortarL2 Adapter & Batched 2:1 Velocity-Block Mortar Fluxes
# ==============================================================================

"""
    TrixiMortarL2Operators{P, FT, P2}

Static-matrix wrapper around `Trixi.LobattoLegendreMortarL2{FT, P}` for arbitrary GLL node
count `P ∈ {2, 3, 4, 5}`:
- `forward_lower` (`P1`): Prolongs coarse `[-1, 1]` face to lower/left fine child `[-1, 0]`
- `forward_upper` (`P2`): Prolongs coarse `[-1, 1]` face to upper/right fine child `[0, 1]`
- `reverse_lower` (`R1`): Conservatively restricts lower/left fine flux to coarse face
- `reverse_upper` (`R2`): Conservatively restricts upper/right fine flux to coarse face
"""
struct TrixiMortarL2Operators{P, FT, P2}
    forward_lower::SMatrix{P, P, FT, P2}
    forward_upper::SMatrix{P, P, FT, P2}
    reverse_lower::SMatrix{P, P, FT, P2}
    reverse_upper::SMatrix{P, P, FT, P2}
    trixi_mortar::Trixi.LobattoLegendreMortarL2{FT, P, Matrix{FT}, Matrix{FT}}
end

"""
    build_trixi_mortar_l2(basis::GLLBasis{P, FT}) where {P, FT}

Construct a [`TrixiMortarL2Operators`](@ref) from `Trixi.MortarL2(Trixi.LobattoLegendreBasis(FT, P - 1))`.
"""
function build_trixi_mortar_l2(basis::GLLBasis{P, FT}) where {P, FT}
    trixi_basis = Trixi.LobattoLegendreBasis(FT, P - 1)
    m = Trixi.MortarL2(trixi_basis)
    P2 = P * P
    P1 = SMatrix{P, P, FT, P2}(m.forward_lower)
    P2_mat = SMatrix{P, P, FT, P2}(m.forward_upper)
    R1 = SMatrix{P, P, FT, P2}(m.reverse_lower)
    R2 = SMatrix{P, P, FT, P2}(m.reverse_upper)
    return TrixiMortarL2Operators{P, FT, P2}(P1, P2_mat, R1, R2, m)
end

"""
    apply_mortar_x_fluxes_2d!(rhs_coarse, rhs_fine1, rhs_fine2,
                              f_coarse, f_fine1, f_fine2,
                              mortar::TrixiMortarL2Operators{P, FT},
                              basis::GLLBasis{P, FT}, grid::PhaseGrid2D3V{FT},
                              ivx::Integer, ivy::Integer, ivz::Integer;
                              normal_dir::Integer = 1,
                              dx_coarse::Real = grid.dx,
                              dy_coarse::Real = grid.dy) where {P, FT}

Evaluate and accumulate conservative 2:1 non-conforming mortar upwind surface fluxes
between a coarse 2D3V velocity block `f_coarse[β, γ, δ, ax, ay]` and two adjacent fine child
velocity blocks `f_fine1`, `f_fine2` at velocity cell `(ivx, ivy, ivz)`:
- Prolongs coarse boundary trace to the two fine child faces via `mortar.forward_lower` and `mortar.forward_upper`.
- Evaluates upwind physical numerical flux `F* = 0.5 v_n (f^- + f^+) + 0.5 |v_n| (f^- - f^+)` on both fine sub-faces.
- Restricts the numerical fluxes back to the coarse face via `mortar.reverse_lower` and `mortar.reverse_upper`.
- Guarantees exact phase-space mass conservation across the 2:1 interface to `< 1e-14`.
"""
function apply_mortar_x_fluxes_2d!(
        rhs_coarse::AbstractArray{FT, 5},
        rhs_fine1::AbstractArray{FT, 5},
        rhs_fine2::AbstractArray{FT, 5},
        f_coarse::AbstractArray{FT, 5},
        f_fine1::AbstractArray{FT, 5},
        f_fine2::AbstractArray{FT, 5},
        mortar::TrixiMortarL2Operators{P, FT},
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT},
        ivx::Integer,
        ivy::Integer,
        ivz::Integer;
        normal_dir::Integer = 1,
        dx_coarse::Real = grid.dx,
        dy_coarse::Real = grid.dy
    ) where {P, FT}
    ξ = basis.ξ
    w = basis.w
    P1 = mortar.forward_lower
    P2 = mortar.forward_upper
    R1 = mortar.reverse_lower
    R2 = mortar.reverse_upper

    if normal_dir == 1
        jac_c = FT(2.0) / FT(dx_coarse)
        jac_f = FT(2.0) / (FT(0.5) * FT(dx_coarse))

        @inbounds for δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
            u_c = SVector{P, FT}(ntuple(ay -> f_coarse[β, γ, δ, P, ay], Val(P)))
            u_f1 = SVector{P, FT}(ntuple(ay -> f_fine1[β, γ, δ, 1, ay], Val(P)))
            u_f2 = SVector{P, FT}(ntuple(ay -> f_fine2[β, γ, δ, 1, ay], Val(P)))

            u_c1 = P1 * u_c
            u_c2 = P2 * u_c

            F1 = SVector{P, FT}(
                ntuple(
                    ay -> FT(0.5) * vx * (u_c1[ay] + u_f1[ay]) + FT(0.5) * abs(vx) * (u_c1[ay] - u_f1[ay]),
                    Val(P)
                )
            )
            F2 = SVector{P, FT}(
                ntuple(
                    ay -> FT(0.5) * vx * (u_c2[ay] + u_f2[ay]) + FT(0.5) * abs(vx) * (u_c2[ay] - u_f2[ay]),
                    Val(P)
                )
            )

            F_c = R1 * F1 + R2 * F2

            for ay in 1:P
                rhs_coarse[β, γ, δ, P, ay] -= (jac_c / FT(w[P])) * (F_c[ay] - vx * u_c[ay])
                rhs_fine1[β, γ, δ, 1, ay] += (jac_f / FT(w[1])) * (F1[ay] - vx * u_f1[ay])
                rhs_fine2[β, γ, δ, 1, ay] += (jac_f / FT(w[1])) * (F2[ay] - vx * u_f2[ay])
            end
        end
    else
        jac_c = FT(2.0) / FT(dy_coarse)
        jac_f = FT(2.0) / (FT(0.5) * FT(dy_coarse))

        @inbounds for δ in 1:P, γ in 1:P, β in 1:P
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
            u_c = SVector{P, FT}(ntuple(ax -> f_coarse[β, γ, δ, ax, P], Val(P)))
            u_f1 = SVector{P, FT}(ntuple(ax -> f_fine1[β, γ, δ, ax, 1], Val(P)))
            u_f2 = SVector{P, FT}(ntuple(ax -> f_fine2[β, γ, δ, ax, 1], Val(P)))

            u_c1 = P1 * u_c
            u_c2 = P2 * u_c

            F1 = SVector{P, FT}(
                ntuple(
                    ax -> FT(0.5) * vy * (u_c1[ax] + u_f1[ax]) + FT(0.5) * abs(vy) * (u_c1[ax] - u_f1[ax]),
                    Val(P)
                )
            )
            F2 = SVector{P, FT}(
                ntuple(
                    ax -> FT(0.5) * vy * (u_c2[ax] + u_f2[ax]) + FT(0.5) * abs(vy) * (u_c2[ax] - u_f2[ax]),
                    Val(P)
                )
            )

            F_c = R1 * F1 + R2 * F2

            for ax in 1:P
                rhs_coarse[β, γ, δ, ax, P] -= (jac_c / FT(w[P])) * (F_c[ax] - vy * u_c[ax])
                rhs_fine1[β, γ, δ, ax, 1] += (jac_f / FT(w[1])) * (F1[ax] - vy * u_f1[ax])
                rhs_fine2[β, γ, δ, ax, 1] += (jac_f / FT(w[1])) * (F2[ax] - vy * u_f2[ax])
            end
        end
    end

    return nothing
end

end # module TrixiMeshAdapter

