module BasisGLL

using StaticArrays: SVector, SMatrix
using LingXiaoBase: LingXiaoBase, GLLBasis, GLLBasis4, gll_basis4

export GLLBasis, GLLBasis4, gll_basis, gll_basis4

@inline _sv_get(v::AbstractVector, i::Integer) = @inbounds v[i]
@inline function _sv_get(v::SVector{2, T}, i::Integer) where {T}
    @inbounds return ifelse(i == 1, v[1], v[2])
end
@inline function _sv_get(v::SVector{3, T}, i::Integer) where {T}
    @inbounds return ifelse(i == 1, v[1], ifelse(i == 2, v[2], v[3]))
end
@inline function _sv_get(v::SVector{4, T}, i::Integer) where {T}
    @inbounds return ifelse(i <= 2, ifelse(i == 1, v[1], v[2]), ifelse(i == 3, v[3], v[4]))
end
@inline function _sv_get(v::SVector{5, T}, i::Integer) where {T}
    @inbounds return ifelse(
        i <= 2,
        ifelse(i == 1, v[1], v[2]),
        ifelse(i == 3, v[3], ifelse(i == 4, v[4], v[5]))
    )
end

@inline _sm_get(M::AbstractMatrix, i::Integer, ::Val{J}) where {J} = @inbounds M[i, J]
@inline function _sm_get(M::SMatrix{2, 2, T}, i::Integer, ::Val{J}) where {T, J}
    @inbounds return ifelse(i == 1, M[1, J], M[2, J])
end
@inline function _sm_get(M::SMatrix{3, 3, T}, i::Integer, ::Val{J}) where {T, J}
    @inbounds return ifelse(i == 1, M[1, J], ifelse(i == 2, M[2, J], M[3, J]))
end
@inline function _sm_get(M::SMatrix{4, 4, T}, i::Integer, ::Val{J}) where {T, J}
    @inbounds return ifelse(i <= 2, ifelse(i == 1, M[1, J], M[2, J]), ifelse(i == 3, M[3, J], M[4, J]))
end
@inline function _sm_get(M::SMatrix{5, 5, T}, i::Integer, ::Val{J}) where {T, J}
    @inbounds return ifelse(
        i <= 2,
        ifelse(i == 1, M[1, J], M[2, J]),
        ifelse(i == 3, M[3, J], ifelse(i == 4, M[4, J], M[5, J]))
    )
end

@inline _sm_get(M::AbstractMatrix, i::Integer, j::Integer) = @inbounds M[i, j]
@inline function _sm_get(M::SMatrix{2, 2, T}, i::Integer, j::Integer) where {T}
    return ifelse(j == 1, _sm_get(M, i, Val(1)), _sm_get(M, i, Val(2)))
end
@inline function _sm_get(M::SMatrix{3, 3, T}, i::Integer, j::Integer) where {T}
    return ifelse(j == 1, _sm_get(M, i, Val(1)), ifelse(j == 2, _sm_get(M, i, Val(2)), _sm_get(M, i, Val(3))))
end
@inline function _sm_get(M::SMatrix{4, 4, T}, i::Integer, j::Integer) where {T}
    return ifelse(
        j <= 2,
        ifelse(j == 1, _sm_get(M, i, Val(1)), _sm_get(M, i, Val(2))),
        ifelse(j == 3, _sm_get(M, i, Val(3)), _sm_get(M, i, Val(4)))
    )
end
@inline function _sm_get(M::SMatrix{5, 5, T}, i::Integer, j::Integer) where {T}
    return ifelse(
        j <= 2,
        ifelse(j == 1, _sm_get(M, i, Val(1)), _sm_get(M, i, Val(2))),
        ifelse(j == 3, _sm_get(M, i, Val(3)), ifelse(j == 4, _sm_get(M, i, Val(4)), _sm_get(M, i, Val(5))))
    )
end

"""
    gll_basis(::Val{P}, ::Type{FT}=Float64) where {P, FT<:AbstractFloat}

Construct (or return the cached immutable) `P`-node GLL basis in type `FT`.
"""
@inline gll_basis(v::Val{P}, ::Type{FT} = Float64) where {P, FT <: AbstractFloat} =
    LingXiaoBase.gll_basis(v, FT)

"""
    gll_basis(degree::Integer, ::Type{FT}=Float64) where {FT<:AbstractFloat}

Construct a GLL basis of polynomial `degree` (`degree + 1` nodes).
"""
Base.@constprop :aggressive @inline gll_basis(
    degree::Integer, ::Type{FT} = Float64
) where {FT <: AbstractFloat} =
    LingXiaoBase.gll_basis_degree(degree, FT)

end # module BasisGLL
