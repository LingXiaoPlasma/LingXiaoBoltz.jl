module IonSources

using Exosphere: ExosphereProfile, exosphere_profile
using KernelAbstractions
using StaticArrays
using ..BasisGLL: GLLBasis, gll_basis, _sv_get
using ..Grids: PhaseGrid, PhaseGrid1D3V, PhaseGrid2D3V, PhaseGrid3D3V,
    PhaseSpacePool, BlockManager
using ..Workspace: StepWorkspace, collision_cell_map!
using ..TimerUtils: @_cpu_batch, @_fma
using ..KernelsVlasovCPU: _use_native_cpu
using ..BackendServices: _sync_cpu_ka!, device_block_extents, device_spatial_csr

export IonNeutralSource, ExosphereProfile, exosphere_profile, ion_source_step!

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
@inline _dev_eval_rate(
    r::Float64, ::Int, ::Int, ::Any, ::Any, ::Int, ::Int, ::Val{ND}, ::Val{Px}
) where {ND, Px} = r

@inline _dev_eval_rate(
    mat::AbstractMatrix{Float64}, s::Int, cell::Int, ::Any, ::Any, ::Int, ::Int, ::Val{ND}, ::Val{Px}
) where {ND, Px} = @inbounds max(mat[s, cell], 0.0)

@inline function _dev_eval_rate(
        prof::ExosphereProfile, s::Int, cell::Int,
        grid::PhaseGrid1D3V, ξx, ::Int, ::Int, ::Val{1}, ::Val{Px}
    ) where {Px}
    x = Float64(grid.xmin) + Float64(grid.dx) * (cell - 1 + 0.5 * (Float64(_sv_get(ξx, s)) + 1.0))
    return max(Float64(prof(x)), 0.0)
end

@inline function _dev_eval_rate(
        prof::ExosphereProfile, s::Int, cell::Int,
        grid::PhaseGrid2D3V, ξx, Nx::Int, ::Int, ::Val{2}, ::Val{Px}
    ) where {Px}
    ix = (cell - 1) % Nx + 1
    iy = (cell - 1) ÷ Nx + 1
    ax = (s - 1) % Px + 1
    ay = (s - 1) ÷ Px + 1
    x = Float64(grid.xmin) + Float64(grid.dx) * (ix - 1 + 0.5 * (Float64(_sv_get(ξx, ax)) + 1.0))
    y = Float64(grid.ymin) + Float64(grid.dy) * (iy - 1 + 0.5 * (Float64(_sv_get(ξx, ay)) + 1.0))
    return max(Float64(prof(x, y)), 0.0)
end

@inline function _dev_eval_rate(
        prof::ExosphereProfile, s::Int, cell::Int,
        grid::PhaseGrid3D3V, ξx, Nx::Int, Ny::Int, ::Val{3}, ::Val{Px}
    ) where {Px}
    ix = (cell - 1) % Nx + 1
    iy = ((cell - 1) ÷ Nx) % Ny + 1
    iz = (cell - 1) ÷ (Nx * Ny) + 1
    ax = (s - 1) % Px + 1
    ay = ((s - 1) ÷ Px) % Px + 1
    az = (s - 1) ÷ (Px * Px) + 1
    x = Float64(grid.xmin) + Float64(grid.dx) * (ix - 1 + 0.5 * (Float64(_sv_get(ξx, ax)) + 1.0))
    y = Float64(grid.ymin) + Float64(grid.dy) * (iy - 1 + 0.5 * (Float64(_sv_get(ξx, ay)) + 1.0))
    z = Float64(grid.zmin) + Float64(grid.dz) * (iz - 1 + 0.5 * (Float64(_sv_get(ξx, az)) + 1.0))
    return max(Float64(prof(x, y, z)), 0.0)
end

function _prepare_dev_rate(
        rate, template, basis_x::GLLBasis{Px}, grid::PhaseGrid{ND}, ncells::NTuple{ND, Int}, ::Val{ND}, ::Val{Px}
    ) where {ND, Px}
    if rate isa Float64 || rate isa ExosphereProfile
        return rate
    end
    n_sp = Px^ND
    n_cells = prod(ncells)
    ξx = basis_x.ξ
    mat_h = Matrix{Float64}(undef, n_sp, n_cells)
    @inbounds for cell in 1:n_cells, s in 1:n_sp
        mat_h[s, cell] = if ND == 1
            pos = _spatial_pos(grid, ξx, cell, s, Val(Px))
            _eval_rate(rate, pos[1])
        elseif ND == 2
            pos = _spatial_pos(grid, ξx, cell, s, ncells[1], Val(Px))
            _eval_rate(rate, pos[1], pos[2])
        else
            pos = _spatial_pos(grid, ξx, cell, s, ncells[1], ncells[2], Val(Px))
            _eval_rate(rate, pos[1], pos[2], pos[3])
        end
    end
    mat_d = similar(template, Float64, n_sp, n_cells)
    copyto!(mat_d, mat_h)
    return mat_d
end

macro _ion_source_csr_kernel(Pv)
    Pv isa Integer || error("@_ion_source_csr_kernel requires an integer literal")
    kname = Symbol("_ion_source_csr_kernel_", Pv)
    nv_nodes = Pv^3
    strides = Int[]
    st = prevpow(2, nv_nodes - 1)
    while st >= 1
        push!(strides, st)
        st >>= 1
    end
    red_exprs = [
        quote
            @inbounds begin
                tid_r = β + $Pv * ((γ - 1) + $Pv * (δ - 1))
                if tid_r <= $s && tid_r + $s <= $nv_nodes
                    sh[tid_r, 1] += sh[tid_r + $s, 1]
                    sh[tid_r, 2] += sh[tid_r + $s, 2]
                end
            end
            @synchronize
        end for s in strides
    ]
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    f_arr, @Const(coords), @Const(offsets), @Const(blocks),
                    basis_x::GLLBasis{Px, FT}, basis_v::GLLBasis{$Pv, FT},
                    grid::PhaseGrid{ND, FT}, Nx::Int, Ny::Int,
                    q_src, cx_src, dt_f::Float64,
                    unx::FT, uny::FT, unz::FT, inv_2Tn::FT, vol_v::Float64,
                    ::Val{ND}, ::Val{Px}
                ) where {FT, ND, Px}
                β, γ, δ = @index(Local, NTuple)
                g = @index(Group, Linear)
                sh = @localmem Float64 ($nv_nodes, 2)
                n_sp = Px^ND

                @inbounds begin
                    tid = β + $Pv * ((γ - 1) + $Pv * (δ - 1))
                    s = (g - 1) % n_sp + 1
                    cell = (g - 1) ÷ n_sp + 1
                    p_start = Int(offsets[cell])
                    p_end = Int(offsets[cell + 1]) - 1
                    q_val = _dev_eval_rate(q_src, s, cell, grid, basis_x.ξ, Nx, Ny, Val(ND), Val(Px))
                    nu_val = _dev_eval_rate(cx_src, s, cell, grid, basis_x.ξ, Nx, Ny, Val(ND), Val(Px))

                    z_loc = 0.0
                    n_loc = 0.0
                    if !(q_val == 0.0 && nu_val == 0.0) && p_start <= p_end
                        ξ = basis_v.ξ
                        w = basis_v.w
                        w_vel = Float64(_sv_get(w, β)) * Float64(_sv_get(w, γ)) * Float64(_sv_get(w, δ))
                        off_vx = (_sv_get(ξ, β) + one(FT)) * FT(0.5)
                        off_vy = (_sv_get(ξ, γ) + one(FT)) * FT(0.5)
                        off_vz = (_sv_get(ξ, δ) + one(FT)) * FT(0.5)
                        vmin = grid.vmin
                        dv = grid.dv
                        for ptr in p_start:p_end
                            b = Int(blocks[ptr])
                            vx = vmin[1] + dv[1] * (FT(coords[ND + 1, b] - 1) + off_vx)
                            vy = vmin[2] + dv[2] * (FT(coords[ND + 2, b] - 1) + off_vy)
                            vz = vmin[3] + dv[3] * (FT(coords[ND + 3, b] - 1) + off_vz)
                            dxv = vx - unx; dyv = vy - uny; dzv = vz - unz
                            g_val = exp(-(dxv * dxv + dyv * dyv + dzv * dzv) * inv_2Tn)
                            z_loc += w_vel * Float64(g_val)
                            if nu_val > 0.0
                                lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s - 1) + n_sp * (b - 1))))
                                n_loc += w_vel * Float64(f_arr[lin])
                            end
                        end
                    end
                    sh[tid, 1] = z_loc * vol_v
                    sh[tid, 2] = n_loc * vol_v
                end
                @synchronize

                $(red_exprs...)

                @inbounds begin
                    g2 = @index(Group, Linear)
                    n_sp2 = Px^ND
                    s2 = (g2 - 1) % n_sp2 + 1
                    cell2 = (g2 - 1) ÷ n_sp2 + 1
                    p_start2 = Int(offsets[cell2])
                    p_end2 = Int(offsets[cell2 + 1]) - 1
                    Z_M = sh[1, 1]
                    n0 = sh[1, 2]
                    q_val2 = _dev_eval_rate(q_src, s2, cell2, grid, basis_x.ξ, Nx, Ny, Val(ND), Val(Px))
                    nu_val2 = _dev_eval_rate(cx_src, s2, cell2, grid, basis_x.ξ, Nx, Ny, Val(ND), Val(Px))
                    if !(q_val2 == 0.0 && nu_val2 == 0.0) && Z_M > 0.0 && p_start2 <= p_end2
                        z_dt = nu_val2 * dt_f
                        ez = FT(exp(-z_dt))
                        one_m_ez = -expm1(-z_dt)
                        amp = FT((one_m_ez * n0 + q_val2 * dt_f) / Z_M)
                        ξ2 = basis_v.ξ
                        off2_vx = (_sv_get(ξ2, β) + one(FT)) * FT(0.5)
                        off2_vy = (_sv_get(ξ2, γ) + one(FT)) * FT(0.5)
                        off2_vz = (_sv_get(ξ2, δ) + one(FT)) * FT(0.5)
                        vmin2 = grid.vmin
                        dv2 = grid.dv
                        for ptr in p_start2:p_end2
                            b = Int(blocks[ptr])
                            vx = vmin2[1] + dv2[1] * (FT(coords[ND + 1, b] - 1) + off2_vx)
                            vy = vmin2[2] + dv2[2] * (FT(coords[ND + 2, b] - 1) + off2_vy)
                            vz = vmin2[3] + dv2[3] * (FT(coords[ND + 3, b] - 1) + off2_vz)
                            dxv = vx - unx; dyv = vy - uny; dzv = vz - unz
                            g_val = exp(-(dxv * dxv + dyv * dyv + dzv * dzv) * inv_2Tn)
                            lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp2 * (b - 1))))
                            f_arr[lin] = ez * f_arr[lin] + amp * g_val
                        end
                    end
                end
            end
        end
    )
end

@_ion_source_csr_kernel 2
@_ion_source_csr_kernel 3
@_ion_source_csr_kernel 4
@_ion_source_csr_kernel 5

function _ion_source_device!(
        pool::PhaseSpacePool{ND},
        basis::GLLBasis{Px, FT},
        grid::PhaseGrid{ND, FT},
        n_act::Int,
        dt_f::Float64,
        src::IonNeutralSource
    ) where {ND, Px, FT}
    ncells, _ = device_block_extents(pool, n_act, Val(ND))
    n_cells = prod(ncells)
    n_cells == 0 && return nothing
    offsets_d, blocks_d, _ = device_spatial_csr(pool, n_act, ncells)
    Pv = size(pool.f, 1)
    basis_v = Pv == Px ? basis :
        Pv == 2 ? gll_basis(Val(2), FT) :
        Pv == 3 ? gll_basis(Val(3), FT) :
        Pv == 4 ? gll_basis(Val(4), FT) :
        Pv == 5 ? gll_basis(Val(5), FT) :
        throw(ArgumentError("Unsupported velocity polynomial node count Pv = $Pv (expected 2..5)"))

    q_dev = _prepare_dev_rate(src.photoionization_rate, pool.f, basis, grid, ncells, Val(ND), Val(Px))
    cx_dev = _prepare_dev_rate(src.charge_exchange_rate, pool.f, basis, grid, ncells, Val(ND), Val(Px))
    Nx = ncells[1]
    Ny = ND >= 2 ? ncells[2] : 1
    n_sp = Px^ND
    vol_v = Float64(grid.dv[1]) * Float64(grid.dv[2]) * Float64(grid.dv[3]) * 0.125
    unx = FT(src.un[1]); uny = FT(src.un[2]); unz = FT(src.un[3])
    inv_2Tn = FT(0.5 / src.Tn)
    be = get_backend(pool.f)
    kfn = Pv == 2 ? _ion_source_csr_kernel_2 :
        Pv == 3 ? _ion_source_csr_kernel_3 :
        Pv == 4 ? _ion_source_csr_kernel_4 : _ion_source_csr_kernel_5
    kern = kfn(be, (Pv, Pv, Pv))
    kern(
        pool.f, pool.block_coords, offsets_d, blocks_d,
        basis, basis_v, grid, Nx, Ny,
        q_dev, cx_dev, dt_f, unx, uny, unz, inv_2Tn, vol_v,
        Val(ND), Val(Px);
        ndrange = (Pv * n_sp, Pv, Pv * n_cells)
    )
    _sync_cpu_ka!(be)
    return nothing
end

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

    if !(_use_native_cpu(pool.f) && pool.block_coords isa Array)
        return _ion_source_device!(pool, basis, grid, n_act, dt_f, source)
    end

    f_host = pool.f
    coords = pool.block_coords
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

    return nothing
end

end # module IonSources
