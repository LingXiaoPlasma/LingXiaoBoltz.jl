module BasisGLL

using StaticArrays
using FastGaussQuadrature
using PolynomialBases

export GLLBasis, GLLBasis4, gll_basis, gll_basis4

"""
    GLLBasis{P, FT}

Nodal Gauss-Legendre-Lobatto (GLL) basis with `P` nodes per dimension
(polynomial degree `p = P - 1`).

Stores the node coordinates `ξ`, the quadrature weights `w` and their inverses,
the strong differentiation matrix `D`, the weak differentiation matrix
`D_weak = -M⁻¹ Dᵀ M`, and the nodal antiderivative matrix
`M_int[α, β] = ∫_{-1}^{ξ_α} ℓ_β(ξ') dξ'` used by the exact 1D Poisson solver.

`GLLBasis4` is kept as an alias for the historical four-node basis
(`P = 4`, degree 3) so all existing call sites keep working unchanged.
"""
struct GLLBasis{P, FT, M <: SMatrix{P, P, FT}}
    ξ::SVector{P, FT}
    w::SVector{P, FT}
    w_inv::SVector{P, FT}
    D::M
    D_weak::M
    M_int::M
    modal_hi::SVector{P, FT}
end

"""
    GLLBasis4{FT}

Alias for the four-node GLL basis (`P = 4`, degree `p = 3`).
"""
const GLLBasis4{FT} = GLLBasis{4, FT}

"""
    _nodal_antiderivative(ξ) -> Matrix{Float64}

Compute `M[α, β] = ∫_{-1}^{ξ_α} ℓ_β(s) ds` exactly by expressing each Lagrange
polynomial `ℓ_β` in the monomial basis. The Vandermonde system is solved once
per basis construction, so the per-solve cost is zero.
"""
function _nodal_antiderivative(ξ::AbstractVector{Float64})
    P = length(ξ)
    V = Matrix{Float64}(undef, P, P)
    for j in 1:P, k in 1:P
        V[j, k] = ξ[j]^(k - 1)
    end
    C = inv(V)

    M = zeros(Float64, P, P)
    for α in 1:P, β in 1:P
        s = 0.0
        for k in 1:P
            s += C[k, β] * (ξ[α]^k - (-1.0)^k) / k
        end
        M[α, β] = s
    end
    return M
end

"""
    _legendre_mode_hi(ξ, w) -> Vector{Float64}

Evaluate the highest-degree Legendre polynomial ``L_{P-1}(\\xi)`` at the `P` GLL nodes and
normalize it in the discrete GLL quadrature norm (``\\sum_\\alpha w_\\alpha q_\\alpha^2 = 1``).
Because GLL quadrature integrates polynomials up to degree ``2P - 3`` exactly, `q` is
discretely mass-orthogonal to every polynomial of degree ``\\le P - 2``.
"""
function _legendre_mode_hi(ξ::AbstractVector{Float64}, w::AbstractVector{Float64})
    P = length(ξ)
    p = P - 1
    v = Vector{Float64}(undef, P)
    for i in 1:P
        x = ξ[i]
        p0 = 1.0
        p1 = x
        if p == 0
            v[i] = p0
        elseif p == 1
            v[i] = p1
        else
            for k in 2:p
                pk = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
                p0, p1 = p1, pk
            end
            v[i] = p1
        end
    end
    nrm2 = 0.0
    for i in 1:P
        nrm2 += w[i] * v[i]^2
    end
    inv_nrm = inv(sqrt(nrm2))
    return v .* inv_nrm
end

function _build_gll_basis(::Val{P}, ::Type{FT}) where {P, FT <: AbstractFloat}
    P >= 2 || throw(ArgumentError("GLLBasis requires at least 2 nodes, got P = $P"))

    nodes_f64, weights_f64 = gausslobatto(P)
    # Ensure boundary nodes are exactly ±1
    nodes_f64[1] = -1.0
    nodes_f64[end] = 1.0

    p = P - 1
    b = LobattoLegendre(p)
    D_f64 = Matrix(b.D)

    # Weak differentiation matrix: D_weak = -M⁻¹ Dᵀ M
    Dw_f64 = Matrix{Float64}(undef, P, P)
    for n in 1:P, m in 1:P
        Dw_f64[n, m] = -(weights_f64[m] / weights_f64[n]) * D_f64[m, n]
    end

    M_int_f64 = _nodal_antiderivative(nodes_f64)
    modal_hi_f64 = _legendre_mode_hi(nodes_f64, weights_f64)

    ξ = SVector{P, FT}(nodes_f64)
    w = SVector{P, FT}(weights_f64)
    w_inv = SVector{P, FT}(inv.(weights_f64))
    D = SMatrix{P, P, FT, P * P}(D_f64)
    D_weak = SMatrix{P, P, FT, P * P}(Dw_f64)
    M_int = SMatrix{P, P, FT, P * P}(M_int_f64)
    modal_hi = SVector{P, FT}(modal_hi_f64)

    return GLLBasis{P, FT, typeof(D)}(ξ, w, w_inv, D, D_weak, M_int, modal_hi)
end

const _GLL_BASIS_2_F64 = _build_gll_basis(Val(2), Float64)
const _GLL_BASIS_3_F64 = _build_gll_basis(Val(3), Float64)
const _GLL_BASIS_4_F64 = _build_gll_basis(Val(4), Float64)
const _GLL_BASIS_5_F64 = _build_gll_basis(Val(5), Float64)
const _GLL_BASIS_6_F64 = _build_gll_basis(Val(6), Float64)

const _GLL_BASIS_2_F32 = _build_gll_basis(Val(2), Float32)
const _GLL_BASIS_3_F32 = _build_gll_basis(Val(3), Float32)
const _GLL_BASIS_4_F32 = _build_gll_basis(Val(4), Float32)
const _GLL_BASIS_5_F32 = _build_gll_basis(Val(5), Float32)
const _GLL_BASIS_6_F32 = _build_gll_basis(Val(6), Float32)

"""
    gll_basis(::Val{P}, ::Type{FT}=Float64) where {P, FT<:AbstractFloat}

Construct (or return the cached immutable) `P`-node GLL basis in type `FT`. All node,
weight and matrix computations are carried out in `Float64` before conversion to `FT`.
"""
@inline function gll_basis(::Val{P}, ::Type{FT} = Float64) where {P, FT <: AbstractFloat}
    P >= 2 || throw(ArgumentError("GLLBasis requires at least 2 nodes, got P = $P"))
    if FT === Float64
        P == 2 && return _GLL_BASIS_2_F64
        P == 3 && return _GLL_BASIS_3_F64
        P == 4 && return _GLL_BASIS_4_F64
        P == 5 && return _GLL_BASIS_5_F64
        P == 6 && return _GLL_BASIS_6_F64
    elseif FT === Float32
        P == 2 && return _GLL_BASIS_2_F32
        P == 3 && return _GLL_BASIS_3_F32
        P == 4 && return _GLL_BASIS_4_F32
        P == 5 && return _GLL_BASIS_5_F32
        P == 6 && return _GLL_BASIS_6_F32
    end
    return _build_gll_basis(Val(P), FT)
end

"""
    gll_basis(degree::Integer, ::Type{FT}=Float64)

Construct a GLL basis of polynomial `degree` (`degree + 1` nodes).
"""
gll_basis(degree::Integer, ::Type{FT} = Float64) where {FT <: AbstractFloat} =
    gll_basis(Val(degree + 1), FT)

"""
    gll_basis4(::Type{FT}=Float32) where {FT<:AbstractFloat}

Construct the historical 4-node (`p = 3`) GLL basis in type `FT`.
"""
gll_basis4(::Type{FT} = Float32) where {FT <: AbstractFloat} = gll_basis(Val(4), FT)

end # module BasisGLL
