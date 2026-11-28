module BasisGLL

using LingXiaoBase: LingXiaoBase, GLLBasis, GLLBasis4, gll_basis4

export GLLBasis, GLLBasis4, gll_basis, gll_basis4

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
