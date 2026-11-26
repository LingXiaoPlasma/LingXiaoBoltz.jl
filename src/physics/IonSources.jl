module IonSources

using StaticArrays
using ..BasisGLL: GLLBasis, gll_basis
using ..Grids: PhaseGrid, PhaseGrid1D3V, PhaseGrid2D3V, PhaseGrid3D3V,
    PhaseSpacePool, BlockManager
using ..Workspace: StepWorkspace, collision_cell_map!
using ..TimerUtils: @_cpu_batch, @_fma, _host_array

export IonNeutralSource, ExosphereProfile, exosphere_profile, ion_source_step!

"""
    ExosphereProfile(n0, r0, H, center, power)

Concrete, allocation-free radial neutral density / rate profile for planetary exospheres and
cometary comae:

```math
p(\\mathbf{x}) = n_0 \\left(\\frac{r_0}{\\max(r, r_0)}\\right)^{\\text{power}}
  \\exp\\!\\left(-\\frac{\\max(r - r_0, 0)}{H}\\right),
\\qquad r = \\|\\mathbf{x} - \\mathbf{x}_0\\|.
```

Callable on 1D `(x,)`, 2D `(x, y)`, and 3D `(x, y, z)` coordinates.
Construct via [`exosphere_profile`](@ref).
"""
struct ExosphereProfile
    n0::Float64
    r0::Float64
    inv_H::Float64
    center::NTuple{3, Float64}
    power::Float64
end

"""
    exosphere_profile(; n0 = 1.0, r0 = 1.0, H = 0.5, center = (0.0, 0.0, 0.0), power = 0.0) -> ExosphereProfile

Construct a radial neutral envelope profile suitable as `photoionization_rate` or
`charge_exchange_rate` in [`IonNeutralSource`](@ref).
- `power = 0`, `H > 0`: exponential planetary exosphere ``n_0 \\exp(-\\max(r - r_0, 0)/H)``.
- `power = 2`, `H = Inf`: cometary ``1/r^2`` Haser-limit coma.
"""
function exosphere_profile(;
        n0::Real = 1.0,
        r0::Real = 1.0,
        H::Real = 0.5,
        center::NTuple{3, Real} = (0.0, 0.0, 0.0),
        power::Real = 0.0
    )
    n0_f = Float64(n0)
    r0_f = Float64(r0)
    H_f = Float64(H)
    p_f = Float64(power)
    c_f = (Float64(center[1]), Float64(center[2]), Float64(center[3]))
    (isfinite(n0_f) && n0_f >= 0.0) || throw(ArgumentError("exosphere_profile requires finite n0 >= 0 (got $n0)"))
    (isfinite(r0_f) && r0_f > 0.0) || throw(ArgumentError("exosphere_profile requires finite r0 > 0 (got $r0)"))
    (H_f > 0.0) || throw(ArgumentError("exosphere_profile requires H > 0 (got $H)"))
    (isfinite(p_f) && p_f >= 0.0) || throw(ArgumentError("exosphere_profile requires finite power >= 0 (got $power)"))
    all(isfinite, c_f) || throw(ArgumentError("exosphere_profile requires finite center (got $center)"))
    inv_H = isinf(H_f) ? 0.0 : inv(H_f)
    return ExosphereProfile(n0_f, r0_f, inv_H, c_f, p_f)
end

@inline function _eval_exosphere(p::ExosphereProfile, r::Float64)
    val = p.n0
    if p.power > 0.0 && r > p.r0
        val *= (p.r0 / r)^p.power
    end
    if p.inv_H > 0.0 && r > p.r0
        val *= exp(-(r - p.r0) * p.inv_H)
    end
    return val
end

@inline (p::ExosphereProfile)(x::Real) = _eval_exosphere(p, abs(Float64(x) - p.center[1]))
@inline (p::ExosphereProfile)(x::Real, y::Real) =
    _eval_exosphere(p, hypot(Float64(x) - p.center[1], Float64(y) - p.center[2]))
@inline (p::ExosphereProfile)(x::Real, y::Real, z::Real) =
    _eval_exosphere(p, hypot(Float64(x) - p.center[1], Float64(y) - p.center[2], Float64(z) - p.center[3]))

"""
    IonNeutralSource(; photoionization_rate = 0.0, charge_exchange_rate = 0.0,
                       Tn = 0.1, un = (0.0, 0.0, 0.0))

Kinetic ion–neutral source operator combining volumetric photoionization / pickup-ion
production and resonant charge exchange against a neutral background at `(Tn, un)`:

```math
\\left(\\frac{\\partial f}{\\partial t}\\right)_{\\text{src}}
= q(\\mathbf{x})\\,M_n(\\mathbf{v}; T_n, \\mathbf{u}_n)
- \\nu_{\\text{cx}}(\\mathbf{x})\\bigl(f - n_i(\\mathbf{x})\\,M_n(\\mathbf{v}; T_n, \\mathbf{u}_n)\\bigr),
```

where ``M_n`` is normalized by the discrete GLL velocity quadrature so that photoionization
adds exactly ``q(\\mathbf{x})\\Delta t`` to the local density and charge exchange conserves
local ion density to round-off.

Both `photoionization_rate` and `charge_exchange_rate` accept either a non-negative `Real`
(spatially uniform) or a callable `f(x)` (1D), `f(x, y)` (2D), `f(x, y, z)` (3D) such as
[`exosphere_profile`](@ref).
"""
struct IonNeutralSource{QF, CXF}
    photoionization_rate::QF
    charge_exchange_rate::CXF
    Tn::Float64
    un::NTuple{3, Float64}
    function IonNeutralSource(q, nu_cx, Tn::Real, un::NTuple{3, Real})
        qf = q isa Real ? Float64(q) : q
        cxf = nu_cx isa Real ? Float64(nu_cx) : nu_cx
        if qf isa Float64
            (isfinite(qf) && qf >= 0.0) ||
                throw(ArgumentError("photoionization_rate must be finite and >= 0 (got $q)"))
        end
        if cxf isa Float64
            (isfinite(cxf) && cxf >= 0.0) ||
                throw(ArgumentError("charge_exchange_rate must be finite and >= 0 (got $nu_cx)"))
        end
        Tn_f = Float64(Tn)
        un_f = (Float64(un[1]), Float64(un[2]), Float64(un[3]))
        (isfinite(Tn_f) && Tn_f > 0.0) ||
            throw(ArgumentError("IonNeutralSource requires finite Tn > 0 (got $Tn)"))
        all(isfinite, un_f) ||
            throw(ArgumentError("IonNeutralSource requires finite un (got $un)"))
        return new{typeof(qf), typeof(cxf)}(qf, cxf, Tn_f, un_f)
    end
end

IonNeutralSource(;
    photoionization_rate = 0.0,
    charge_exchange_rate = 0.0,
    Tn::Real = 0.1,
    un::NTuple{3, Real} = (0.0, 0.0, 0.0)
) = IonNeutralSource(photoionization_rate, charge_exchange_rate, Tn, un)

@inline _eval_rate(r::Float64, ::Float64) = r
@inline _eval_rate(r::Float64, ::Float64, ::Float64) = r
@inline _eval_rate(r::Float64, ::Float64, ::Float64, ::Float64) = r
@inline _eval_rate(fn, x::Float64) = max(Float64(fn(x)), 0.0)
@inline _eval_rate(fn, x::Float64, y::Float64) = max(Float64(fn(x, y)), 0.0)
@inline _eval_rate(fn, x::Float64, y::Float64, z::Float64) = max(Float64(fn(x, y, z)), 0.0)

@inline _n_active(mgr::BlockManager) = mgr.n_active
@inline _n_active(n::Integer) = Int(n)

@inline function _max_coord(coords::AbstractMatrix{<:Integer}, n_act::Int, row::Int)
    m = 1
    @inbounds for b in 1:n_act
        v = Int(coords[row, b])
        v > m && (m = v)
    end
    return m
end

@inline function _gauss_1d(vmin_d::FT, dv_d::FT, iv::Integer, un_d::FT, inv_2Tn::FT, ξ, ::Val{Pv}) where {FT, Pv}
    half = FT(0.5)
    base = vmin_d + dv_d * FT(iv - 1)
    return SVector{Pv, FT}(
        ntuple(
            k -> begin
                v = base + dv_d * (ξ[k] + one(FT)) * half
                dv_u = v - un_d
                exp(-(dv_u * dv_u) * inv_2Tn)
            end,
            Val(Pv)
        )
    )
end

@inline function _spatial_pos(grid::PhaseGrid1D3V, ξx, cell_idx::Int, sp_idx::Int, ::Val{Px}) where {Px}
    x = Float64(grid.xmin) + Float64(grid.dx) * (cell_idx - 1 + 0.5 * (Float64(ξx[sp_idx]) + 1.0))
    return (x,)
end

@inline function _spatial_pos(grid::PhaseGrid2D3V, ξx, cell_idx::Int, sp_idx::Int, Nx::Int, ::Val{Px}) where {Px}
    ix = (cell_idx - 1) % Nx + 1
    iy = (cell_idx - 1) ÷ Nx + 1
    ax = (sp_idx - 1) % Px + 1
    ay = (sp_idx - 1) ÷ Px + 1
    x = Float64(grid.xmin) + Float64(grid.dx) * (ix - 1 + 0.5 * (Float64(ξx[ax]) + 1.0))
    y = Float64(grid.ymin) + Float64(grid.dy) * (iy - 1 + 0.5 * (Float64(ξx[ay]) + 1.0))
    return (x, y)
end

@inline function _spatial_pos(grid::PhaseGrid3D3V, ξx, cell_idx::Int, sp_idx::Int, Nx::Int, Ny::Int, ::Val{Px}) where {Px}
    ix = (cell_idx - 1) % Nx + 1
    iy = ((cell_idx - 1) ÷ Nx) % Ny + 1
    iz = (cell_idx - 1) ÷ (Nx * Ny) + 1
    ax = (sp_idx - 1) % Px + 1
    ay = ((sp_idx - 1) ÷ Px) % Px + 1
    az = (sp_idx - 1) ÷ (Px * Px) + 1
    x = Float64(grid.xmin) + Float64(grid.dx) * (ix - 1 + 0.5 * (Float64(ξx[ax]) + 1.0))
    y = Float64(grid.ymin) + Float64(grid.dy) * (iy - 1 + 0.5 * (Float64(ξx[ay]) + 1.0))
    z = Float64(grid.zmin) + Float64(grid.dz) * (iz - 1 + 0.5 * (Float64(ξx[az]) + 1.0))
    return (x, y, z)
end

function _apply_ion_source_cell!(
        f_arr::AbstractArray{FT},
        coords::AbstractMatrix{<:Integer},
        offsets::AbstractVector{Int32},
        blocks::AbstractVector{Int32},
        cell::Int,
        ncells::NTuple{ND, Int},
        basis_x::GLLBasis{Px, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::PhaseGrid{ND, FT},
        dt_f::Float64,
        src::IonNeutralSource,
        ::Val{ND},
        ::Val{Px},
        ::Val{Pv}
    ) where {ND, Px, Pv, FT}
    b_start = Int(offsets[cell])
    b_end = Int(offsets[cell + 1]) - 1
    b_start > b_end && return nothing

    n_vel = Pv * Pv * Pv
    n_sp = Px^ND
    stride_b = n_vel * n_sp
    vrow = ND + 1
    vmin = grid.vmin
    dv = grid.dv
    vol_v = Float64(dv[1]) * Float64(dv[2]) * Float64(dv[3]) * 0.125
    ξv = basis_v.ξ
    wv = basis_v.w
    ξx = basis_x.ξ
    un_ft = SVector{3, FT}(FT(src.un[1]), FT(src.un[2]), FT(src.un[3]))
    inv_2Tn = FT(0.5 / src.Tn)

    # 1. Discrete GLL normalization Z_M = ∫ exp(-|v-un|²/(2Tn)) d³v over active blocks in this cell
    Z_M = 0.0
    @inbounds for p in b_start:b_end
        b = Int(blocks[p])
        gx = _gauss_1d(vmin[1], dv[1], coords[vrow, b], un_ft[1], inv_2Tn, ξv, Val(Pv))
        gy = _gauss_1d(vmin[2], dv[2], coords[vrow + 1, b], un_ft[2], inv_2Tn, ξv, Val(Pv))
        gz = _gauss_1d(vmin[3], dv[3], coords[vrow + 2, b], un_ft[3], inv_2Tn, ξv, Val(Pv))
        sx = 0.0; sy = 0.0; sz = 0.0
        for k in 1:Pv
            wk = Float64(wv[k])
            sx += wk * Float64(gx[k])
            sy += wk * Float64(gy[k])
            sz += wk * Float64(gz[k])
        end
        Z_M += sx * sy * sz
    end
    Z_M *= vol_v
    Z_M > 0.0 || return nothing
    inv_ZM = FT(inv(Z_M))

    # 2. Per spatial GLL node in this cell: exact analytical exponential update
    q_rate = src.photoionization_rate
    cx_rate = src.charge_exchange_rate
    @inbounds for sp in 1:n_sp
        q_val, nu_val = if ND == 1
            pos = _spatial_pos(grid, ξx, cell, sp, Val(Px))
            (_eval_rate(q_rate, pos[1]), _eval_rate(cx_rate, pos[1]))
        elseif ND == 2
            pos = _spatial_pos(grid, ξx, cell, sp, ncells[1], Val(Px))
            (_eval_rate(q_rate, pos[1], pos[2]), _eval_rate(cx_rate, pos[1], pos[2]))
        else
            pos = _spatial_pos(grid, ξx, cell, sp, ncells[1], ncells[2], Val(Px))
            (_eval_rate(q_rate, pos[1], pos[2], pos[3]), _eval_rate(cx_rate, pos[1], pos[2], pos[3]))
        end
        (q_val == 0.0 && nu_val == 0.0) && continue

        z = nu_val * dt_f
        ez = FT(exp(-z))
        one_m_ez = -expm1(-z)
        sp_off = (sp - 1) * n_vel

        # Compute local ion density n0 only if charge exchange is active
        n0 = 0.0
        if nu_val > 0.0
            for p in b_start:b_end
                b = Int(blocks[p])
                base = (b - 1) * stride_b + sp_off
                acc = 0.0
                idx = 1
                for δ in 1:Pv
                    wd = Float64(wv[δ])
                    for γ in 1:Pv
                        wgd = Float64(wv[γ]) * wd
                        for β in 1:Pv
                            acc = @_fma(acc + Float64(wv[β]) * wgd * Float64(f_arr[base + idx]))
                            idx += 1
                        end
                    end
                end
                n0 += acc
            end
            n0 *= vol_v
        end

        amp = FT((one_m_ez * n0 + q_val * dt_f)) * inv_ZM
        for p in b_start:b_end
            b = Int(blocks[p])
            base = (b - 1) * stride_b + sp_off
            gx = _gauss_1d(vmin[1], dv[1], coords[vrow, b], un_ft[1], inv_2Tn, ξv, Val(Pv))
            gy = _gauss_1d(vmin[2], dv[2], coords[vrow + 1, b], un_ft[2], inv_2Tn, ξv, Val(Pv))
            gz = _gauss_1d(vmin[3], dv[3], coords[vrow + 2, b], un_ft[3], inv_2Tn, ξv, Val(Pv))
            idx = 1
            for δ in 1:Pv
                az = amp * gz[δ]
                for γ in 1:Pv
                    ayz = az * gy[γ]
                    for β in 1:Pv
                        li = base + idx
                        f_arr[li] = ez * f_arr[li] + ayz * gx[β]
                        idx += 1
                    end
                end
            end
        end
    end
    return nothing
end

function _ion_source_dispatch!(
        f_arr::Array{FT},
        coords::AbstractMatrix{<:Integer},
        offsets::Vector{Int32},
        blocks::Vector{Int32},
        ncells::NTuple{ND, Int},
        basis_x::GLLBasis{Px, FT},
        basis_v::GLLBasis{Pv, FT},
        grid::PhaseGrid{ND, FT},
        dt_f::Float64,
        src::IonNeutralSource,
        nd::Val{ND},
        vpx::Val{Px},
        vpv::Val{Pv}
    ) where {ND, Px, Pv, FT}
    n_cells = prod(ncells)
    @_cpu_batch for cell in 1:n_cells
        _apply_ion_source_cell!(
            f_arr, coords, offsets, blocks, cell, ncells,
            basis_x, basis_v, grid, dt_f, src, nd, vpx, vpv
        )
    end
    return nothing
end

"""
    ion_source_step!(pool, basis, grid, mgr, dt; source::IonNeutralSource, work = nothing)

Advance the kinetic ion distribution `pool.f` over `dt` under photoionization and/or
resonant charge exchange specified by `source` using the exact analytical exponential
solution:

```math
f(\\mathbf{x}, \\mathbf{v}, \\Delta t)
= e^{-\\nu_{\\text{cx}}\\Delta t} f_0
+ \\Bigl[(1 - e^{-\\nu_{\\text{cx}}\\Delta t}) n_0 + q\\,\\Delta t\\Bigr] M_n(\\mathbf{v}).
```

Unconditionally positivity-preserving, stiff-stable for arbitrary ``\\nu_{\\text{cx}}\\Delta t``,
and exact in discrete GLL density balance. Works in 1D3V, 2D3V, and 3D3V across
`P ∈ {2,3,4,5}` and decoupled `(Px, Pv)`.
"""
function ion_source_step!(
        pool::PhaseSpacePool{ND},
        basis::GLLBasis{Px, FT},
        grid::PhaseGrid{ND, FT},
        mgr,
        dt::Real;
        source::IonNeutralSource,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {ND, Px, FT}
    dt_f = Float64(dt)
    dt_f == 0.0 && return nothing
    n_act = _n_active(mgr)
    n_act == 0 && return nothing

    f_host = _host_array(pool.f)
    coords = _host_array(pool.block_coords)
    ncells = ntuple(d -> _max_coord(coords, n_act, d), Val(ND))
    offsets, blocks = if work === nothing
        collision_cell_map!(Vector{Int32}(undef, prod(ncells) + 1), Vector{Int32}(undef, n_act), coords, n_act, ncells)
    else
        collision_cell_map!(work, coords, n_act, ncells)
    end

    Pv = size(f_host, 1)
    if Pv == Px
        _ion_source_dispatch!(f_host, coords, offsets, blocks, ncells, basis, basis, grid, dt_f, source, Val(ND), Val(Px), Val(Px))
    elseif Pv == 2
        _ion_source_dispatch!(f_host, coords, offsets, blocks, ncells, basis, gll_basis(Val(2), FT), grid, dt_f, source, Val(ND), Val(Px), Val(2))
    elseif Pv == 3
        _ion_source_dispatch!(f_host, coords, offsets, blocks, ncells, basis, gll_basis(Val(3), FT), grid, dt_f, source, Val(ND), Val(Px), Val(3))
    elseif Pv == 4
        _ion_source_dispatch!(f_host, coords, offsets, blocks, ncells, basis, gll_basis(Val(4), FT), grid, dt_f, source, Val(ND), Val(Px), Val(4))
    elseif Pv == 5
        _ion_source_dispatch!(f_host, coords, offsets, blocks, ncells, basis, gll_basis(Val(5), FT), grid, dt_f, source, Val(ND), Val(Px), Val(5))
    else
        throw(ArgumentError("Unsupported velocity polynomial node count Pv = $Pv (expected 2..5)"))
    end

    f_host !== pool.f && copyto!(pool.f, f_host)
    return nothing
end

end # module IonSources
