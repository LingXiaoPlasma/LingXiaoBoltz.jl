module Grids

using Adapt
using KernelAbstractions
import LingXiaoCompute.DistributedDomain: ensure_bc_capacity!
using StaticArrays

export PhaseGrid, HybridFields, PhaseSpacePool,
    PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager,
    create_dense_grid_1d3v, allocate_fields_1d,
    PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V,
    create_dense_grid_2d3v, allocate_fields_2d,
    PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V,
    create_dense_grid_3d3v, allocate_fields_3d

# ==============================================================================
# Unified PhaseGrid{ND, FT} (1D3V, 2D3V, 3D3V)
# ==============================================================================

"""
    PhaseGrid{ND, FT}

Unified spatial and velocity grid metric constants for `ND`-dimensional spatial,
3V velocity (`ND` ∈ `{1, 2, 3}`) phase space. Passed by value (`isbits`) into GPU
kernels. Access legacy dimension fields (`xmin`, `ymin`, `zmin`, `dx`, `dy`, `dz`,
`dx_inv`, `dy_inv`, `dz_inv`) via zero-cost property forwarding.
"""
struct PhaseGrid{ND, FT}
    origin::SVector{ND, FT}
    dx_vec::SVector{ND, FT}
    dx_inv_vec::SVector{ND, FT}
    vmin::SVector{3, FT}
    dv::SVector{3, FT}
    dv_inv::SVector{3, FT}
    qm::FT      # q_i / m_i ratio (= 1.0 in normalized units)
    Bx::FT      # Constant guide magnetic field (used in 1D3V)
    ch::FT      # Hyperbolic divergence cleaning wave speed (2D3V/3D3V)
    cp::FT      # Parabolic divergence cleaning damping parameter (2D3V/3D3V)
end

const PhaseGrid1D3V{FT} = PhaseGrid{1, FT}
const PhaseGrid2D3V{FT} = PhaseGrid{2, FT}
const PhaseGrid3D3V{FT} = PhaseGrid{3, FT}

# Backwards-compatible positional constructors matching legacy 1D/2D/3D field orders
function PhaseGrid{1, FT}(
        xmin::Real, dx::Real, dx_inv::Real,
        vmin::SVector{3}, dv::SVector{3}, dv_inv::SVector{3},
        qm::Real, Bx::Real
    ) where {FT}
    return PhaseGrid{1, FT}(
        SVector{1, FT}(FT(xmin)), SVector{1, FT}(FT(dx)), SVector{1, FT}(FT(dx_inv)),
        SVector{3, FT}(vmin), SVector{3, FT}(dv), SVector{3, FT}(dv_inv),
        FT(qm), FT(Bx), zero(FT), zero(FT)
    )
end

function PhaseGrid{1}(
        xmin::FT, dx::FT, dx_inv::FT,
        vmin::SVector{3, FT}, dv::SVector{3, FT}, dv_inv::SVector{3, FT},
        qm::FT, Bx::FT
    ) where {FT}
    return PhaseGrid{1, FT}(xmin, dx, dx_inv, vmin, dv, dv_inv, qm, Bx)
end

function PhaseGrid{2, FT}(
        xmin::Real, dx::Real, dx_inv::Real,
        ymin::Real, dy::Real, dy_inv::Real,
        vmin::SVector{3}, dv::SVector{3}, dv_inv::SVector{3},
        qm::Real, ch::Real, cp::Real
    ) where {FT}
    return PhaseGrid{2, FT}(
        SVector{2, FT}(FT(xmin), FT(ymin)),
        SVector{2, FT}(FT(dx), FT(dy)),
        SVector{2, FT}(FT(dx_inv), FT(dy_inv)),
        SVector{3, FT}(vmin), SVector{3, FT}(dv), SVector{3, FT}(dv_inv),
        FT(qm), zero(FT), FT(ch), FT(cp)
    )
end

function PhaseGrid{2}(
        xmin::FT, dx::FT, dx_inv::FT,
        ymin::FT, dy::FT, dy_inv::FT,
        vmin::SVector{3, FT}, dv::SVector{3, FT}, dv_inv::SVector{3, FT},
        qm::FT, ch::FT, cp::FT
    ) where {FT}
    return PhaseGrid{2, FT}(xmin, dx, dx_inv, ymin, dy, dy_inv, vmin, dv, dv_inv, qm, ch, cp)
end

function PhaseGrid{3, FT}(
        xmin::Real, dx::Real, dx_inv::Real,
        ymin::Real, dy::Real, dy_inv::Real,
        zmin::Real, dz::Real, dz_inv::Real,
        vmin::SVector{3}, dv::SVector{3}, dv_inv::SVector{3},
        qm::Real, ch::Real, cp::Real
    ) where {FT}
    return PhaseGrid{3, FT}(
        SVector{3, FT}(FT(xmin), FT(ymin), FT(zmin)),
        SVector{3, FT}(FT(dx), FT(dy), FT(dz)),
        SVector{3, FT}(FT(dx_inv), FT(dy_inv), FT(dz_inv)),
        SVector{3, FT}(vmin), SVector{3, FT}(dv), SVector{3, FT}(dv_inv),
        FT(qm), zero(FT), FT(ch), FT(cp)
    )
end

function PhaseGrid{3}(
        xmin::FT, dx::FT, dx_inv::FT,
        ymin::FT, dy::FT, dy_inv::FT,
        zmin::FT, dz::FT, dz_inv::FT,
        vmin::SVector{3, FT}, dv::SVector{3, FT}, dv_inv::SVector{3, FT},
        qm::FT, ch::FT, cp::FT
    ) where {FT}
    return PhaseGrid{3, FT}(
        xmin, dx, dx_inv, ymin, dy, dy_inv, zmin, dz, dz_inv,
        vmin, dv, dv_inv, qm, ch, cp
    )
end

@inline function Base.getproperty(g::PhaseGrid{ND}, s::Symbol) where {ND}
    if s === :xmin
        return getfield(g, :origin)[1]
    elseif s === :dx
        return getfield(g, :dx_vec)[1]
    elseif s === :dx_inv
        return getfield(g, :dx_inv_vec)[1]
    elseif ND >= 2 && s === :ymin
        return getfield(g, :origin)[2]
    elseif ND >= 2 && s === :dy
        return getfield(g, :dx_vec)[2]
    elseif ND >= 2 && s === :dy_inv
        return getfield(g, :dx_inv_vec)[2]
    elseif ND >= 3 && s === :zmin
        return getfield(g, :origin)[3]
    elseif ND >= 3 && s === :dz
        return getfield(g, :dx_vec)[3]
    elseif ND >= 3 && s === :dz_inv
        return getfield(g, :dx_inv_vec)[3]
    else
        return getfield(g, s)
    end
end

@inline function Base.propertynames(::PhaseGrid{ND}, private::Bool = false) where {ND}
    base = if ND == 1
        (:xmin, :dx, :dx_inv, :vmin, :dv, :dv_inv, :qm, :Bx)
    elseif ND == 2
        (:xmin, :dx, :dx_inv, :ymin, :dy, :dy_inv, :vmin, :dv, :dv_inv, :qm, :ch, :cp)
    else
        (:xmin, :dx, :dx_inv, :ymin, :dy, :dy_inv, :zmin, :dz, :dz_inv, :vmin, :dv, :dv_inv, :qm, :ch, :cp)
    end
    return private ? (base..., fieldnames(PhaseGrid)...) : base
end

# ==============================================================================
# Unified HybridFields{ND, FTF, A, B1Type, PsiType} (1D, 2D, 3D)
# ==============================================================================

"""
    HybridFields{ND, FTF, A <: AbstractArray{FTF}, B1Type, PsiType}

Electromagnetic fields, optional Dedner GLM scalar potential (`psi`), and macroscopic
ion/electron moments on an `ND`-dimensional GLL spectral-element grid.
Array dimensions are `ntuple(_ -> P, ND)..., N₁, ..., N_{ND}`.
"""
struct HybridFields{ND, FTF, A <: AbstractArray{FTF}, B1Type, PsiType}
    Bx::B1Type
    By::A
    Bz::A
    psi::PsiType
    Ex::A
    Ey::A
    Ez::A
    n::A
    ux::A
    uy::A
    uz::A
    Pe::A
    Pe_par::Union{Nothing, A}   # CGL parallel electron pressure (nothing = isothermal)
    Pe_perp::Union{Nothing, A}  # CGL perpendicular electron pressure
end

const HybridFields1D{FTF, A <: AbstractMatrix{FTF}} = HybridFields{1, FTF, A, FTF, Nothing}
const HybridFields2D{FTF, A <: AbstractArray{FTF, 4}} = HybridFields{2, FTF, A, A, A}
const HybridFields3D{FTF, A <: AbstractArray{FTF, 6}} = HybridFields{3, FTF, A, A, A}

# 1D constructors (11-arg isothermal & 13-arg general)
function HybridFields{1, FTF, A, FTF, Nothing}(
        Bx, By::A, Bz, Ex, Ey, Ez, n, ux, uy, uz, Pe, Pe_par, Pe_perp
    ) where {FTF, A <: AbstractMatrix{FTF}}
    return HybridFields{1, FTF, A, FTF, Nothing}(
        FTF(Bx), By, Bz, nothing, Ex, Ey, Ez, n, ux, uy, uz, Pe, Pe_par, Pe_perp
    )
end

HybridFields{1, FTF, A, FTF, Nothing}(
    Bx, By::A, Bz, Ex, Ey, Ez, n, ux, uy, uz, Pe
) where {FTF, A <: AbstractMatrix{FTF}} =
    HybridFields{1, FTF, A, FTF, Nothing}(Bx, By, Bz, Ex, Ey, Ez, n, ux, uy, uz, Pe, nothing, nothing)

function HybridFields1D(
        Bx, By::A, Bz, Ex, Ey, Ez, n, ux, uy, uz, Pe, Pe_par, Pe_perp
    ) where {FTF, A <: AbstractMatrix{FTF}}
    return HybridFields{1, FTF, A, FTF, Nothing}(Bx, By, Bz, Ex, Ey, Ez, n, ux, uy, uz, Pe, Pe_par, Pe_perp)
end

HybridFields1D(Bx, By::A, Bz, Ex, Ey, Ez, n, ux, uy, uz, Pe) where {A} =
    HybridFields{1, eltype(Pe), A, eltype(Pe), Nothing}(Bx, By, Bz, Ex, Ey, Ez, n, ux, uy, uz, Pe, nothing, nothing)

# 2D & 3D constructors (12-arg isothermal & 14-arg general)
for (ND, Alias) in ((2, :HybridFields2D), (3, :HybridFields3D))
    NDim = 2 * ND
    @eval begin
        HybridFields{$ND, FTF, A, A, A}(
            Bx::A, By::A, Bz::A, psi::A, Ex::A, Ey::A, Ez::A, n::A, ux::A, uy::A, uz::A, Pe::A
        ) where {FTF, A <: AbstractArray{FTF, $NDim}} =
            HybridFields{$ND, FTF, A, A, A}(Bx, By, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe, nothing, nothing)

        $Alias(
            Bx::A, By::A, Bz::A, psi::A, Ex::A, Ey::A, Ez::A, n::A, ux::A, uy::A, uz::A, Pe::A, Pe_par, Pe_perp
        ) where {FTF, A <: AbstractArray{FTF, $NDim}} =
            HybridFields{$ND, FTF, A, A, A}(Bx, By, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe, Pe_par, Pe_perp)

        $Alias(Bx, By::A, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe) where {A} =
            HybridFields{$ND, eltype(Pe), A, A, A}(Bx, By, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe, nothing, nothing)
    end
end

function Adapt.adapt_structure(to, hf::HybridFields{ND}) where {ND}
    Bx = Adapt.adapt(to, hf.Bx)
    By = Adapt.adapt(to, hf.By)
    Bz = Adapt.adapt(to, hf.Bz)
    psi = Adapt.adapt(to, hf.psi)
    Ex = Adapt.adapt(to, hf.Ex)
    Ey = Adapt.adapt(to, hf.Ey)
    Ez = Adapt.adapt(to, hf.Ez)
    n = Adapt.adapt(to, hf.n)
    ux = Adapt.adapt(to, hf.ux)
    uy = Adapt.adapt(to, hf.uy)
    uz = Adapt.adapt(to, hf.uz)
    Pe = Adapt.adapt(to, hf.Pe)
    Pe_par = Adapt.adapt(to, hf.Pe_par)
    Pe_perp = Adapt.adapt(to, hf.Pe_perp)
    return HybridFields{ND, eltype(Pe), typeof(By), typeof(Bx), typeof(psi)}(
        Bx, By, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe, Pe_par, Pe_perp
    )
end

# ==============================================================================
# Unified PhaseSpacePool{ND, AF, AI, AFace, BCTuple} (1D3V, 2D3V, 3D3V)
# ==============================================================================

"""
    PhaseSpacePool{ND, AF, AI, AFace, BCTuple}

Contiguous memory pool for `(ND + 3)`-dimensional phase-space spectral elements.
Memory layout for `f` is `(vx, vy, vz, x[, y[, z]], block)`. Boundary flux buffers are
stored in `f_bc` and exposed via legacy properties `f_bc_left`, `f_bc_right` (1D) or
`f_bc_x_left`, `f_bc_x_right`, `f_bc_y_left`, `f_bc_y_right`, `f_bc_z_left`, `f_bc_z_right`.
"""
struct PhaseSpacePool{
        ND,
        AF <: AbstractArray{<:AbstractFloat},
        AI <: AbstractMatrix{Int32},
        AFace <: AbstractArray{<:AbstractFloat},
        BCTuple <: Tuple,
    }
    f::AF
    f0::AF
    rhs::AF
    block_coords::AI
    neighbors::AI
    f_bc::Base.RefValue{BCTuple}
    function PhaseSpacePool{ND, AF, AI, AFace, BCTuple}(
            f::AF, f0::AF, rhs::AF, block_coords::AI, neighbors::AI, f_bc::Base.RefValue{BCTuple}
        ) where {
            ND,
            AF <: AbstractArray{<:AbstractFloat},
            AI <: AbstractMatrix{Int32},
            AFace <: AbstractArray{<:AbstractFloat},
            BCTuple <: Tuple,
        }
        return new{ND, AF, AI, AFace, BCTuple}(f, f0, rhs, block_coords, neighbors, f_bc)
    end
    function PhaseSpacePool{ND, AF, AI, AFace, BCTuple}(
            f::AF, f0::AF, rhs::AF, block_coords::AI, neighbors::AI, f_bc::BCTuple
        ) where {
            ND,
            AF <: AbstractArray{<:AbstractFloat},
            AI <: AbstractMatrix{Int32},
            AFace <: AbstractArray{<:AbstractFloat},
            BCTuple <: Tuple,
        }
        return new{ND, AF, AI, AFace, BCTuple}(f, f0, rhs, block_coords, neighbors, Ref(f_bc))
    end
end

const PhaseSpacePool1D3V{A5 <: AbstractArray{<:AbstractFloat, 5}, AI <: AbstractMatrix{Int32}, A4 <: AbstractArray{<:AbstractFloat, 4}} =
    PhaseSpacePool{1, A5, AI, A4, Tuple{A4, A4}}
const PhaseSpacePool2D3V{A6 <: AbstractArray{<:AbstractFloat, 6}, AI <: AbstractMatrix{Int32}, A5 <: AbstractArray{<:AbstractFloat, 5}} =
    PhaseSpacePool{2, A6, AI, A5, NTuple{4, A5}}
const PhaseSpacePool3D3V{A7 <: AbstractArray{<:AbstractFloat, 7}, AI <: AbstractMatrix{Int32}, A6 <: AbstractArray{<:AbstractFloat, 6}} =
    PhaseSpacePool{3, A7, AI, A6, NTuple{6, A6}}

# Positional constructors matching legacy signatures
function PhaseSpacePool{1, A5, AI, A4, Tuple{A4, A4}}(
        f::A5, f0::A5, rhs::A5, block_coords::AI, neighbors::AI, f_bc_left::A4, f_bc_right::A4
    ) where {A5 <: AbstractArray{<:AbstractFloat, 5}, AI <: AbstractMatrix{Int32}, A4 <: AbstractArray{<:AbstractFloat, 4}}
    return PhaseSpacePool{1, A5, AI, A4, Tuple{A4, A4}}(f, f0, rhs, block_coords, neighbors, (f_bc_left, f_bc_right))
end

PhaseSpacePool1D3V(
    f::A5, f0::A5, rhs::A5, block_coords::AI, neighbors::AI, f_bc_left::A4, f_bc_right::A4
) where {A5 <: AbstractArray{<:AbstractFloat, 5}, AI <: AbstractMatrix{Int32}, A4 <: AbstractArray{<:AbstractFloat, 4}} =
    PhaseSpacePool{1, A5, AI, A4, Tuple{A4, A4}}(f, f0, rhs, block_coords, neighbors, f_bc_left, f_bc_right)

function PhaseSpacePool{2, A6, AI, A5, NTuple{4, A5}}(
        f::A6, f0::A6, rhs::A6, block_coords::AI, neighbors::AI,
        f_bc_x_left::A5, f_bc_x_right::A5, f_bc_y_left::A5, f_bc_y_right::A5
    ) where {A6 <: AbstractArray{<:AbstractFloat, 6}, AI <: AbstractMatrix{Int32}, A5 <: AbstractArray{<:AbstractFloat, 5}}
    return PhaseSpacePool{2, A6, AI, A5, NTuple{4, A5}}(
        f, f0, rhs, block_coords, neighbors, (f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right)
    )
end

PhaseSpacePool2D3V(
    f::A6, f0::A6, rhs::A6, block_coords::AI, neighbors::AI,
    f_bc_x_left::A5, f_bc_x_right::A5, f_bc_y_left::A5, f_bc_y_right::A5
) where {A6 <: AbstractArray{<:AbstractFloat, 6}, AI <: AbstractMatrix{Int32}, A5 <: AbstractArray{<:AbstractFloat, 5}} =
    PhaseSpacePool{2, A6, AI, A5, NTuple{4, A5}}(
    f, f0, rhs, block_coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right
)

function PhaseSpacePool{3, A7, AI, A6, NTuple{6, A6}}(
        f::A7, f0::A7, rhs::A7, block_coords::AI, neighbors::AI,
        f_bc_x_left::A6, f_bc_x_right::A6, f_bc_y_left::A6, f_bc_y_right::A6,
        f_bc_z_left::A6, f_bc_z_right::A6
    ) where {A7 <: AbstractArray{<:AbstractFloat, 7}, AI <: AbstractMatrix{Int32}, A6 <: AbstractArray{<:AbstractFloat, 6}}
    return PhaseSpacePool{3, A7, AI, A6, NTuple{6, A6}}(
        f, f0, rhs, block_coords, neighbors,
        (f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, f_bc_z_left, f_bc_z_right)
    )
end

PhaseSpacePool3D3V(
    f::A7, f0::A7, rhs::A7, block_coords::AI, neighbors::AI,
    f_bc_x_left::A6, f_bc_x_right::A6, f_bc_y_left::A6, f_bc_y_right::A6,
    f_bc_z_left::A6, f_bc_z_right::A6
) where {A7 <: AbstractArray{<:AbstractFloat, 7}, AI <: AbstractMatrix{Int32}, A6 <: AbstractArray{<:AbstractFloat, 6}} =
    PhaseSpacePool{3, A7, AI, A6, NTuple{6, A6}}(
    f, f0, rhs, block_coords, neighbors,
    f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, f_bc_z_left, f_bc_z_right
)

@inline function Base.getproperty(p::PhaseSpacePool{ND}, s::Symbol) where {ND}
    if s === :f_bc
        return getfield(p, :f_bc)[]
    elseif ND == 1
        if s === :f_bc_left
            return getfield(p, :f_bc)[][1]
        elseif s === :f_bc_right
            return getfield(p, :f_bc)[][2]
        end
    else
        if s === :f_bc_x_left
            return getfield(p, :f_bc)[][1]
        elseif s === :f_bc_x_right
            return getfield(p, :f_bc)[][2]
        elseif s === :f_bc_y_left
            return getfield(p, :f_bc)[][3]
        elseif s === :f_bc_y_right
            return getfield(p, :f_bc)[][4]
        elseif ND == 3 && s === :f_bc_z_left
            return getfield(p, :f_bc)[][5]
        elseif ND == 3 && s === :f_bc_z_right
            return getfield(p, :f_bc)[][6]
        end
    end
    return getfield(p, s)
end

@inline function Base.propertynames(::PhaseSpacePool{ND}, private::Bool = false) where {ND}
    bcs = if ND == 1
        (:f_bc_left, :f_bc_right)
    elseif ND == 2
        (:f_bc_x_left, :f_bc_x_right, :f_bc_y_left, :f_bc_y_right)
    else
        (:f_bc_x_left, :f_bc_x_right, :f_bc_y_left, :f_bc_y_right, :f_bc_z_left, :f_bc_z_right)
    end
    base = (:f, :f0, :rhs, :block_coords, :neighbors, bcs...)
    return private ? (base..., :f_bc) : base
end

function Adapt.adapt_structure(to, p::PhaseSpacePool{ND}) where {ND}
    f = Adapt.adapt(to, getfield(p, :f))
    f0 = Adapt.adapt(to, getfield(p, :f0))
    rhs = Adapt.adapt(to, getfield(p, :rhs))
    bc = Adapt.adapt(to, getfield(p, :block_coords))
    nb = Adapt.adapt(to, getfield(p, :neighbors))
    f_bc = map(a -> Adapt.adapt(to, a), getfield(p, :f_bc)[])
    return PhaseSpacePool{ND, typeof(f), typeof(bc), eltype(f_bc), typeof(f_bc)}(
        f, f0, rhs, bc, nb, f_bc
    )
end

"""
    ensure_bc_capacity!(pool::PhaseSpacePool{ND}, req::NTuple{M, Int})

Grow any boundary-trace buffer `pool.f_bc[i]` whose trailing face-slot dimension is smaller
than `req[i]` on `pool.f`'s backend. No-op with zero allocations when all buffers already
meet the requested capacities.
"""
function ensure_bc_capacity!(pool::PhaseSpacePool{ND}, req::NTuple{M, Int}) where {ND, M}
    f_bc_ref = getfield(pool, :f_bc)
    f_bc = f_bc_ref[]
    needs_resize = false
    for i in 1:M
        a = f_bc[i]
        if size(a, ndims(a)) < req[i]
            needs_resize = true
            break
        end
    end
    needs_resize || return nothing
    backend = get_backend(pool.f)
    FT = eltype(pool.f)
    new_f_bc = ntuple(Val(M)) do i
        a = f_bc[i]
        nd = ndims(a)
        if size(a, nd) < req[i]
            KernelAbstractions.zeros(backend, FT, size(a)[1:(nd - 1)]..., req[i])
        else
            a
        end
    end
    f_bc_ref[] = new_f_bc
    return nothing
end

# ==============================================================================
# BlockManager
# ==============================================================================

"""
    BlockManager{AI}

Host-side manager for block allocation and free-list tracking.
"""
mutable struct BlockManager{AI}
    n_active::Int
    max_blocks::Int
    free_list::AI
end

# ==============================================================================
# Unified Field Allocation & Dense Grid Construction
# ==============================================================================

function _allocate_fields(
        backend, spatial_dims::NTuple{ND, Int};
        FTF::Type = Float64, Bx::Real = 1.0, P::Int = 4, electron_model::Symbol = :isothermal
    ) where {ND}
    anisotropic = electron_model === :cgl
    dims = (ntuple(_ -> P, Val(ND))..., spatial_dims...)
    By = KernelAbstractions.zeros(backend, FTF, dims...)
    Bz = KernelAbstractions.zeros(backend, FTF, dims...)
    Ex = KernelAbstractions.zeros(backend, FTF, dims...)
    Ey = KernelAbstractions.zeros(backend, FTF, dims...)
    Ez = KernelAbstractions.zeros(backend, FTF, dims...)
    n = ND == 1 ? KernelAbstractions.zeros(backend, FTF, dims...) : KernelAbstractions.ones(backend, FTF, dims...)
    ux = KernelAbstractions.zeros(backend, FTF, dims...)
    uy = KernelAbstractions.zeros(backend, FTF, dims...)
    uz = KernelAbstractions.zeros(backend, FTF, dims...)
    Pe = KernelAbstractions.zeros(backend, FTF, dims...)
    Pe_par = anisotropic ? KernelAbstractions.zeros(backend, FTF, dims...) : nothing
    Pe_perp = anisotropic ? KernelAbstractions.zeros(backend, FTF, dims...) : nothing

    if ND == 1
        return HybridFields1D{FTF, typeof(By)}(
            FTF(Bx), By, Bz, Ex, Ey, Ez, n, ux, uy, uz, Pe, Pe_par, Pe_perp
        )
    else
        Bx_arr = KernelAbstractions.zeros(backend, FTF, dims...)
        psi = KernelAbstractions.zeros(backend, FTF, dims...)
        return HybridFields{ND, FTF, typeof(By), typeof(Bx_arr), typeof(psi)}(
            Bx_arr, By, Bz, psi, Ex, Ey, Ez, n, ux, uy, uz, Pe, Pe_par, Pe_perp
        )
    end
end

"""
    allocate_fields_1d(backend, Nx::Int; FTF=Float64, Bx=1.0, P=4, electron_model=:isothermal)

Allocate electromagnetic fields and moment arrays for `Nx` spatial elements on `backend`.
"""
allocate_fields_1d(
    backend, Nx::Int;
    FTF::Type = Float64, Bx::Real = 1.0, P::Int = 4, electron_model::Symbol = :isothermal
) = _allocate_fields(backend, (Nx,); FTF = FTF, Bx = Bx, P = P, electron_model = electron_model)

"""
    allocate_fields_2d(backend, Nx, Ny; FTF=Float64, P=4, electron_model=:isothermal)

Allocate all 2D macroscopic electromagnetic fields and moments on target backend.
"""
allocate_fields_2d(
    backend, Nx::Integer, Ny::Integer;
    FTF::Type = Float64, P::Int = 4, electron_model::Symbol = :isothermal
) = _allocate_fields(backend, (Int(Nx), Int(Ny)); FTF = FTF, P = P, electron_model = electron_model)

"""
    allocate_fields_3d(backend, Nx, Ny, Nz; FTF=Float64, P=4, electron_model=:isothermal)

Allocate all 3D macroscopic electromagnetic fields and moments on target backend.
"""
allocate_fields_3d(
    backend, Nx::Integer, Ny::Integer, Nz::Integer;
    FTF::Type = Float64, P::Int = 4, electron_model::Symbol = :isothermal
) = _allocate_fields(backend, (Int(Nx), Int(Ny), Int(Nz)); FTF = FTF, P = P, electron_model = electron_model)

function _build_dense_topology(
        spatial_N::NTuple{ND, Int}, nv::NTuple{3, Int},
        periodic_x::NTuple{ND, Bool}, periodic_v::Bool
    ) where {ND}
    all_N = (spatial_N..., nv...)
    strides = ntuple(i -> i == 1 ? 1 : prod(all_N[1:(i - 1)]), Val(ND + 3))
    total_blocks = prod(all_N)
    coords_h = Matrix{Int32}(undef, ND + 3, total_blocks)
    neighbors_h = zeros(Int32, 2 * (ND + 3), total_blocks)

    nvx, nvy, nvz = nv
    Nx = spatial_N[1]
    Ny = ND >= 2 ? spatial_N[2] : 1
    Nz = ND >= 3 ? spatial_N[3] : 1

    b = 1
    for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx,
            iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        c = if ND == 1
            (ix, ivx, ivy, ivz)
        elseif ND == 2
            (ix, iy, ivx, ivy, ivz)
        else
            (ix, iy, iz, ivx, ivy, ivz)
        end

        for d in 1:(ND + 3)
            coords_h[d, b] = Int32(c[d])
            nd = all_N[d]
            per = d <= ND ? periodic_x[d] : periodic_v
            cp = c[d] == nd ? (per ? 1 : 0) : c[d] + 1
            cm = c[d] == 1 ? (per ? nd : 0) : c[d] - 1

            # Spatial non-periodic boundaries in 1D/2D/3D use negative compact ghost slots (-slot)
            if d <= ND && (cp == 0 || cm == 0)
                v_lin = (ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1))
                slot = if ND == 1
                    Int32(v_lin + 1)
                elseif ND == 2
                    d == 1 ? Int32(iy + Ny * v_lin) : Int32(ix + Nx * v_lin)
                else
                    if d == 1
                        Int32(iy + Ny * ((iz - 1) + Nz * v_lin))
                    elseif d == 2
                        Int32(ix + Nx * ((iz - 1) + Nz * v_lin))
                    else
                        Int32(ix + Nx * ((iy - 1) + Ny * v_lin))
                    end
                end
                neighbors_h[2 * d - 1, b] = cp == 0 ? -slot : Int32(b + (cp - c[d]) * strides[d])
                neighbors_h[2 * d, b] = cm == 0 ? -slot : Int32(b + (cm - c[d]) * strides[d])
            else
                neighbors_h[2 * d - 1, b] = cp == 0 ? Int32(0) : Int32(b + (cp - c[d]) * strides[d])
                neighbors_h[2 * d, b] = cm == 0 ? Int32(0) : Int32(b + (cm - c[d]) * strides[d])
            end
        end
        b += 1
    end
    return coords_h, neighbors_h, total_blocks
end

function _create_dense_grid(
        backend,
        spatial_N::NTuple{ND, Int},
        spatial_bounds::NTuple{ND, Tuple{Real, Real}},
        Nv::Union{Integer, NTuple{3, Integer}},
        v_bounds::Union{Tuple{Real, Real}, NTuple{3, Tuple{Real, Real}}},
        FT::Type{<:AbstractFloat},
        FTF::Type{<:AbstractFloat},
        periodic_x::NTuple{ND, Bool},
        periodic_v::Bool,
        low_storage::Bool,
        P::Int,
        Pv::Int,
        qm::Real,
        Bx::Real,
        ch::Real,
        cp::Real,
        electron_model::Symbol
    ) where {ND}
    P >= 2 || throw(ArgumentError("P must be at least 2, got $P"))
    Pv >= 2 || throw(ArgumentError("Pv must be at least 2, got $Pv"))

    nv = Nv isa Integer ? (Int(Nv), Int(Nv), Int(Nv)) : (Int(Nv[1]), Int(Nv[2]), Int(Nv[3]))
    vb = v_bounds isa Tuple{Real, Real} ? (v_bounds, v_bounds, v_bounds) : v_bounds

    origin = SVector{ND, FT}(ntuple(d -> FT(spatial_bounds[d][1]), Val(ND)))
    dx_vec = SVector{ND, FT}(ntuple(d -> (FT(spatial_bounds[d][2]) - FT(spatial_bounds[d][1])) / spatial_N[d], Val(ND)))
    dx_inv_vec = SVector{ND, FT}(ntuple(d -> inv(dx_vec[d]), Val(ND)))

    vmin = SVector{3, FT}(FT(vb[1][1]), FT(vb[2][1]), FT(vb[3][1]))
    vmax = SVector{3, FT}(FT(vb[1][2]), FT(vb[2][2]), FT(vb[3][2]))
    dv = SVector{3, FT}((vmax[1] - vmin[1]) / nv[1], (vmax[2] - vmin[2]) / nv[2], (vmax[3] - vmin[3]) / nv[3])
    dv_inv = SVector{3, FT}(inv(dv[1]), inv(dv[2]), inv(dv[3]))

    grid = PhaseGrid{ND, FT}(
        origin, dx_vec, dx_inv_vec, vmin, dv, dv_inv,
        FT(qm), FT(ND == 1 ? Bx : 0), FT(ND >= 2 ? ch : 0), FT(ND >= 2 ? cp : 0)
    )

    coords_h, neighbors_h, total_blocks = _build_dense_topology(spatial_N, nv, periodic_x, periodic_v)

    node_dims = (Pv, Pv, Pv, ntuple(_ -> P, Val(ND))...)
    f = KernelAbstractions.zeros(backend, FT, node_dims..., total_blocks)
    f0 = KernelAbstractions.zeros(backend, FT, node_dims..., total_blocks)
    rhs = low_storage ? KernelAbstractions.zeros(backend, FT, ntuple(_ -> 0, Val(ND + 4))...) :
        KernelAbstractions.zeros(backend, FT, node_dims..., total_blocks)

    nv_tot = nv[1] * nv[2] * nv[3]
    f_bc = if ND == 1
        nx_c = periodic_x[1] ? 1 : max(1, nv_tot)
        (
            KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, nx_c),
            KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, nx_c),
        )
    elseif ND == 2
        nx_c = periodic_x[1] ? 1 : max(1, spatial_N[2] * nv_tot)
        ny_c = periodic_x[2] ? 1 : max(1, spatial_N[1] * nv_tot)
        (
            KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, nx_c),
            KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, nx_c),
            KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, ny_c),
            KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, ny_c),
        )
    else
        nx_c = periodic_x[1] ? 1 : max(1, spatial_N[2] * spatial_N[3] * nv_tot)
        ny_c = periodic_x[2] ? 1 : max(1, spatial_N[1] * spatial_N[3] * nv_tot)
        nz_c = periodic_x[3] ? 1 : max(1, spatial_N[1] * spatial_N[2] * nv_tot)
        (
            KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, nx_c),
            KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, nx_c),
            KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, ny_c),
            KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, ny_c),
            KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, nz_c),
            KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, P, P, nz_c),
        )
    end

    block_coords = KernelAbstractions.allocate(backend, Int32, ND + 3, total_blocks)
    KernelAbstractions.copyto!(backend, block_coords, coords_h)
    neighbors = KernelAbstractions.allocate(backend, Int32, 2 * (ND + 3), total_blocks)
    KernelAbstractions.copyto!(backend, neighbors, neighbors_h)

    pool = PhaseSpacePool{ND, typeof(f), typeof(block_coords), eltype(f_bc), typeof(f_bc)}(
        f, f0, rhs, block_coords, neighbors, f_bc
    )
    fields = _allocate_fields(backend, spatial_N; FTF = FTF, Bx = Bx, P = P, electron_model = electron_model)
    free_list = KernelAbstractions.zeros(backend, Int32, 0)
    mgr = BlockManager(total_blocks, total_blocks, free_list)

    return grid, pool, fields, mgr
end

"""
    create_dense_grid_1d3v(backend; Nx, Nv, x_bounds, v_bounds, FT=Float32, FTF=Float64, Bx=1.0, periodic_x=true)

Create a uniform dense 1D3V phase-space grid and initialize the block pool and neighbor table.
`Nv` can be an `Int` (same for all 3 velocity dimensions) or a 3-tuple `(Nvx, Nvy, Nvz)`.
`v_bounds` can be a 2-tuple `(vmin, vmax)` or a 3-tuple of 2-tuples.
"""
function create_dense_grid_1d3v(
        backend;
        Nx::Int,
        Nv::Union{Int, NTuple{3, Int}},
        x_bounds::Tuple{Real, Real},
        v_bounds::Union{Tuple{Real, Real}, NTuple{3, Tuple{Real, Real}}},
        FT::Type{<:AbstractFloat} = Float32,
        FTF::Type{<:AbstractFloat} = Float64,
        Bx::Real = 1.0,
        qm::Real = 1.0,
        periodic_x::Bool = true,
        periodic_v::Bool = false,
        low_storage::Bool = false,
        P::Int = 4,
        electron_model::Symbol = :isothermal
    )
    grid, pool, fields, mgr = _create_dense_grid(
        backend, (Nx,), (x_bounds,), Nv, v_bounds, FT, FTF,
        (periodic_x,), periodic_v, low_storage, P, P, qm, Bx, 0.0, 0.0, electron_model
    )
    return grid, pool, fields, mgr
end

"""
    create_dense_grid_2d3v(backend; Nx, Ny, Nv, x_bounds, y_bounds, v_bounds, FT=Float64, FTF=Float64, qm=1.0, ch=1.0, cp=0.1, low_storage=false)

Create a dense 2D3V phase-space grid and allocate contiguous device memory.
"""
function create_dense_grid_2d3v(
        backend;
        Nx::Integer = 8,
        Ny::Integer = 8,
        Nv::Union{Integer, NTuple{3, Integer}} = (4, 4, 4),
        x_bounds::NTuple{2, Real} = (0.0, 1.0),
        y_bounds::NTuple{2, Real} = (0.0, 1.0),
        v_bounds::Union{NTuple{2, Real}, NTuple{3, NTuple{2, Real}}} = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        FT::Type{<:AbstractFloat} = Float64,
        FTF::Type{<:AbstractFloat} = Float64,
        qm::Real = 1.0,
        ch::Real = 1.0,
        cp::Real = 0.1,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_v::Bool = false,
        low_storage::Bool = false,
        P::Int = 4,
        Pv::Int = P,
        electron_model::Symbol = :isothermal
    )
    grid, pool, fields, mgr = _create_dense_grid(
        backend, (Int(Nx), Int(Ny)), (x_bounds, y_bounds), Nv, v_bounds, FT, FTF,
        (periodic_x, periodic_y), periodic_v, low_storage, P, Pv, qm, 0.0, ch, cp, electron_model
    )
    return (grid = grid, pool = pool, fields = fields, mgr = mgr)
end

"""
    create_dense_grid_3d3v(backend; Nx, Ny, Nz, Nv, x_bounds, y_bounds, z_bounds, v_bounds, FT=Float64, FTF=Float64, qm=1.0, ch=1.0, cp=0.1, low_storage=false)

Create a dense 3D3V phase-space grid and allocate contiguous device memory.
"""
function create_dense_grid_3d3v(
        backend;
        Nx::Integer = 4,
        Ny::Integer = 4,
        Nz::Integer = 4,
        Nv::Union{Integer, NTuple{3, Integer}} = (4, 4, 4),
        x_bounds::NTuple{2, Real} = (0.0, 1.0),
        y_bounds::NTuple{2, Real} = (0.0, 1.0),
        z_bounds::NTuple{2, Real} = (0.0, 1.0),
        v_bounds::Union{NTuple{2, Real}, NTuple{3, NTuple{2, Real}}} = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        FT::Type{<:AbstractFloat} = Float64,
        FTF::Type{<:AbstractFloat} = Float64,
        qm::Real = 1.0,
        ch::Real = 1.0,
        cp::Real = 0.1,
        periodic_x::Bool = true,
        periodic_y::Bool = true,
        periodic_z::Bool = true,
        periodic_v::Bool = false,
        low_storage::Bool = false,
        P::Int = 4,
        Pv::Int = P,
        electron_model::Symbol = :isothermal
    )
    grid, pool, fields, mgr = _create_dense_grid(
        backend, (Int(Nx), Int(Ny), Int(Nz)), (x_bounds, y_bounds, z_bounds), Nv, v_bounds,
        FT, FTF, (periodic_x, periodic_y, periodic_z), periodic_v, low_storage,
        P, Pv, qm, 0.0, ch, cp, electron_model
    )
    return (grid = grid, pool = pool, fields = fields, mgr = mgr)
end

end # module Grids
