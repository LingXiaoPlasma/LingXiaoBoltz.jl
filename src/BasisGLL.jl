module BasisGLL

using StaticArrays
using FastGaussQuadrature
using PolynomialBases

export GLLBasis4, gll_basis4

"""
    GLLBasis4{FT}

Nodal Gauss-Legendre-Lobatto (GLL) basis for polynomial degree `p = 3` (4 nodes per 1D dimension).
Stores coordinates `ξ`, quadrature weights `w`, inverse weights `w_inv`,
the strong differentiation matrix `D`, and the weak differentiation matrix `D_weak = -M⁻¹ Dᵀ M`.
"""
struct GLLBasis4{FT}
    ξ::SVector{4, FT}
    w::SVector{4, FT}
    w_inv::SVector{4, FT}
    D::SMatrix{4, 4, FT, 16}
    D_weak::SMatrix{4, 4, FT, 16}
end

"""
    gll_basis4(::Type{FT}=Float32) where {FT<:AbstractFloat}

Construct a 4-node (`p=3`) GLL basis in type `FT`.
Calculations are carried out in Float64 for high accuracy before converting to `FT`.
"""
function gll_basis4(::Type{FT} = Float32) where {FT <: AbstractFloat}
    nodes_f64, weights_f64 = gausslobatto(4)
    # Ensure boundary nodes are exactly ±1
    nodes_f64[1] = -1.0
    nodes_f64[end] = 1.0

    b = LobattoLegendre(3)
    D_f64 = Matrix(b.D)

    # Weak differentiation matrix: D_weak = -M⁻¹ Dᵀ M
    Dw_f64 = similar(D_f64)
    for n in 1:4, m in 1:4
        Dw_f64[n, m] = -(weights_f64[m] / weights_f64[n]) * D_f64[m, n]
    end

    ξ = SVector{4, FT}(nodes_f64)
    w = SVector{4, FT}(weights_f64)
    w_inv = SVector{4, FT}(inv.(weights_f64))
    D = SMatrix{4, 4, FT, 16}(D_f64)
    D_weak = SMatrix{4, 4, FT, 16}(Dw_f64)

    return GLLBasis4{FT}(ξ, w, w_inv, D, D_weak)
end

end # module BasisGLL
