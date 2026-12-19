module NeutralBGK

using StaticArrays
using KernelAbstractions
using ..BasisGLL: GLLBasis, gll_basis, _sv_get
using ..Grids: PhaseGrid, PhaseSpacePool, BlockManager
using ..Workspace: StepWorkspace, collision_cell_map!
using ..TimerUtils: @_cpu_batch, @_fma
using ..KernelsVlasovCPU: _use_native_cpu, _dispatch_device_or_ka_cpu
using ..BackendServices: _sync_cpu_ka!, device_block_extents, device_spatial_csr

export BGKCollisionOperator, bgk_collision_step!, electron_mobility_tensor

"""
    BGKCollisionOperator(; nu = 1.0, Tn = 1.0, un = (0.0, 0.0, 0.0))

Configuration for the ion–neutral Bhatnagar–Gross–Krook (BGK) collision operator
relaxing the ion distribution toward a fixed neutral Maxwellian:

```math
\\left(\\frac{\\partial f_i}{\\partial t}\\right)_{\\mathrm{BGK}}
= -\\nu_{in}\\bigl(f_i(\\mathbf{x}, \\mathbf{v}, t) - n_i(\\mathbf{x}, t) M_n(\\mathbf{v}; T_n, \\mathbf{u}_n)\\bigr),
```

where ``n_i = \\int f_i\\,d^3\\mathbf{v}`` is the instantaneous local ion density and
``M_n`` is normalized by the discrete Gauss–Lobatto–Legendre velocity quadrature so
that local ion mass is conserved to round-off while ion momentum and temperature relax
toward ``(\\mathbf{u}_n, T_n)``.

Fields:
- `nu::Float64`: Ion–neutral collision frequency ``\\nu_{in} \\ge 0`` (in normalized ``\\Omega_{ci}`` units).
- `Tn::Float64`: Neutral temperature ``T_n > 0`` (in normalized ``m_i v_A^2`` units, ``v_{\\mathrm{th},n}^2 = T_n``).
- `un::NTuple{3, Float64}`: Neutral bulk drift velocity ``\\mathbf{u}_n``.
"""
struct BGKCollisionOperator
    nu::Float64
    Tn::Float64
    un::NTuple{3, Float64}
    function BGKCollisionOperator(nu::Real, Tn::Real, un::NTuple{3, Real})
        nu_f = Float64(nu)
        Tn_f = Float64(Tn)
        un_f = (Float64(un[1]), Float64(un[2]), Float64(un[3]))
        (isfinite(nu_f) && nu_f >= 0.0) ||
            throw(ArgumentError("BGKCollisionOperator requires finite nu >= 0 (got $nu)"))
        (isfinite(Tn_f) && Tn_f > 0.0) ||
            throw(ArgumentError("BGKCollisionOperator requires finite Tn > 0 (got $Tn)"))
        all(isfinite, un_f) ||
            throw(ArgumentError("BGKCollisionOperator requires finite un (got $un)"))
        return new(nu_f, Tn_f, un_f)
    end
end

BGKCollisionOperator(;
    nu::Real = 1.0,
    Tn::Real = 1.0,
    un::NTuple{3, Real} = (0.0, 0.0, 0.0)
) = BGKCollisionOperator(nu, Tn, un)

@noinline _throw_alpha_e() = throw(ArgumentError("electron_mobility_tensor requires alpha_e > 0"))
@noinline _throw_unsupported_pv(pv::Int) =
    throw(ArgumentError("Unsupported velocity polynomial node count Pv = $pv (expected 2..5)"))
@noinline _throw_bgk_underflow(Tn::Float64, un::NTuple{3, Float64}) = throw(
    ArgumentError(
        "neutral Maxwellian underflows velocity grid (Tn=$Tn, un=$un); widen v_bounds or increase Nv"
    )
)

"""
    electron_mobility_tensor(Bx, By, Bz, alpha_e) -> SMatrix{3, 3, FT, 9}

Analytic inverse of the collisional electron drag–Lorentz operator
``\\alpha_e \\mathbf{I} + (\\cdot)\\times\\mathbf{B}``, where
``\\alpha_e = (m_e / m_i) \\nu_{en} > 0``:

```math
\\boldsymbol{\\mu}_e(\\mathbf{B}, \\alpha_e)
= \\frac{1}{\\alpha_e(\\alpha_e^2 + B^2)}
\\begin{pmatrix}
\\alpha_e^2 + B_x^2 & B_x B_y - \\alpha_e B_z & B_x B_z + \\alpha_e B_y \\\\
B_y B_x + \\alpha_e B_z & \\alpha_e^2 + B_y^2 & B_y B_z - \\alpha_e B_x \\\\
B_z B_x - \\alpha_e B_y & B_z B_y + \\alpha_e B_x & \\alpha_e^2 + B_z^2
\\end{pmatrix},
```

so that solving ``\\alpha_e(\\mathbf{u}_e - \\mathbf{u}_n) + (\\mathbf{u}_e - \\mathbf{u}_n)\\times\\mathbf{B} = -\\mathbf{F}``
gives ``\\mathbf{u}_e = \\mathbf{u}_n - \\boldsymbol{\\mu}_e \\mathbf{F}``, encoding
parallel (``1/\\alpha_e``), Pedersen (``\\alpha_e/(\\alpha_e^2 + B^2)``), and Hall
(``B/(\\alpha_e^2 + B^2)``) electron mobilities for arbitrary 3D magnetic geometry.
"""
@inline function electron_mobility_tensor(bx::FT, by::FT, bz::FT, alpha_e::FT) where {FT <: AbstractFloat}
    alpha_e > zero(FT) || _throw_alpha_e()
    a2 = alpha_e * alpha_e
    b2 = bx * bx + by * by + bz * bz
    inv_d = inv(alpha_e * (a2 + b2))
    return SMatrix{3, 3, FT, 9}(
        (a2 + bx * bx) * inv_d,
        (by * bx + alpha_e * bz) * inv_d,
        (bz * bx - alpha_e * by) * inv_d,
        (bx * by - alpha_e * bz) * inv_d,
        (a2 + by * by) * inv_d,
        (bz * by + alpha_e * bx) * inv_d,
        (bx * bz + alpha_e * by) * inv_d,
        (by * bz - alpha_e * bx) * inv_d,
        (a2 + bz * bz) * inv_d
    )
end

function electron_mobility_tensor(Bx::Real, By::Real, Bz::Real, alpha_e::Real)
    FT = float(promote_type(typeof(Bx), typeof(By), typeof(Bz), typeof(alpha_e)))
    return electron_mobility_tensor(FT(Bx), FT(By), FT(Bz), FT(alpha_e))
end

@inline _n_active(mgr::BlockManager) = mgr.n_active
@inline _n_active(n::Integer) = Int(n)

@inline function _max_coord_in_row(coords::AbstractMatrix{<:Integer}, n_act::Int, row::Int)
    m = 1
    @inbounds for b in 1:n_act
        v = Int(coords[row, b])
        v > m && (m = v)
    end
    return m
end

@inline function _etd2rk_coefs(::Type{FT}, z_in::Real) where {FT}
    z = max(Float64(z_in), 0.0)
    z == 0.0 && return one(FT), one(FT), FT(0.5), zero(FT), zero(FT), zero(FT)
    ez = exp(-z)
    one_m_ez = -expm1(-z)
    if z < 1.0e-2
        one_m_phi1 = z * (0.5 - z * (1.0 / 6.0 - z * (1.0 / 24.0 - z * (1.0 / 120.0 - z * (1.0 / 720.0 - z / 5040.0)))))
        phi1 = 1.0 - one_m_phi1
        half_m_phi2 = z * (1.0 / 6.0 - z * (1.0 / 24.0 - z * (1.0 / 120.0 - z * (1.0 / 720.0 - z * (1.0 / 5040.0 - z / 40320.0)))))
        phi2 = 0.5 - half_m_phi2
    else
        phi1 = one_m_ez / z
        one_m_phi1 = 1.0 - phi1
        phi2 = one_m_phi1 / z
        half_m_phi2 = 0.5 - phi2
    end
    return FT(ez), FT(phi1), FT(phi2), FT(one_m_ez), FT(one_m_phi1), FT(half_m_phi2)
end

@inline function _bgk_gaussian_1d(
        vmin_d::FT, dv_d::FT, iv::Integer, un_d::FT, inv_2Tn::FT, ξ, ::Val{Pv}
    ) where {FT, Pv}
    half = FT(0.5)
    base = vmin_d + dv_d * FT(iv - 1)
    return SVector{Pv, FT}(
        ntuple(
            k -> begin
                v = base + dv_d * (ξ[k] + one(FT)) * half
                d = v - un_d
                exp(-(d * d) * inv_2Tn)
            end, Val(Pv)
        )
    )
end

@inline function _bgk_cell_norm(
        b_start::Int,
        b_end::Int,
        coords::AbstractMatrix{<:Integer},
        cell_blocks::AbstractVector{Int32},
        vmin::SVector{3, FT},
        dv::SVector{3, FT},
        vol_factor::FT,
        unx::FT,
        uny::FT,
        unz::FT,
        inv_2Tn::FT,
        ξ,
        w,
        ::Val{ND},
        vpv::Val{Pv}
    ) where {FT, ND, Pv}
    Z_cell = zero(FT)
    @inbounds for ptr in b_start:b_end
        b = Int(cell_blocks[ptr])
        ivx = coords[ND + 1, b]
        ivy = coords[ND + 2, b]
        ivz = coords[ND + 3, b]
        gx = _bgk_gaussian_1d(vmin[1], dv[1], ivx, unx, inv_2Tn, ξ, vpv)
        gy = _bgk_gaussian_1d(vmin[2], dv[2], ivy, uny, inv_2Tn, ξ, vpv)
        gz = _bgk_gaussian_1d(vmin[3], dv[3], ivz, unz, inv_2Tn, ξ, vpv)
        sx = zero(FT); sy = zero(FT); sz = zero(FT)
        for m in 1:Pv
            sx = @_fma(sx + w[m] * gx[m])
            sy = @_fma(sy + w[m] * gy[m])
            sz = @_fma(sz + w[m] * gz[m])
        end
        Z_cell = @_fma(Z_cell + (sx * sy) * sz)
    end
    return Z_cell * vol_factor
end

# Unified 1D3V/2D3V/3D3V BGK cell kernel for:
#   mode == :relax -> f_dst = c1 * f_src + c2 * n[f_src] * M_n
#   mode == :etd1  -> ETD2RK stage 1 (f_dst -> f1, f_src -> f_base^(2)) using f_aux = f^n + dt*N(f^n)
#   mode == :etd2  -> ETD2RK stage 2 (f_dst -> f^{n+1}) from f_src = f_base^(2), f_dst = f1, f_aux = f1 + dt*N(f1)
function _bgk_cell_apply!(
        cell_idx::Int,
        f_dst::AbstractArray{FT, N},
        f_src::AbstractArray{FT, N},
        f_aux::Union{Nothing, AbstractArray{FT, N}},
        coords::AbstractMatrix{<:Integer},
        offsets::AbstractVector{Int32},
        cell_blocks::AbstractVector{Int32},
        grid::PhaseGrid{ND, FT},
        basis_v::GLLBasis{Pv, FT},
        vol_factor::FT,
        c1::FT,
        c2::FT,
        c3::FT,
        c4::FT,
        c5::FT,
        c6::FT,
        unx::FT,
        uny::FT,
        unz::FT,
        inv_2Tn::FT,
        Tn_f64::Float64,
        un_f64::NTuple{3, Float64},
        sn_axes,
        ::Val{ND},
        vpv::Val{Pv},
        ::Val{MODE}
    ) where {FT, N, ND, Pv, MODE}
    b_start = Int(offsets[cell_idx])
    b_end = Int(offsets[cell_idx + 1]) - 1
    b_start > b_end && return nothing

    ξ = basis_v.ξ
    w = basis_v.w
    vmin = grid.vmin
    dv = grid.dv

    Z_cell = _bgk_cell_norm(
        b_start, b_end, coords, cell_blocks, vmin, dv, vol_factor,
        unx, uny, unz, inv_2Tn, ξ, w, Val(ND), vpv
    )
    Z_cell <= floatmin(FT) && _throw_bgk_underflow(Tn_f64, un_f64)
    inv_Z = inv(Z_cell)

    @inbounds for sn in sn_axes
        if MODE === :relax
            s0 = zero(FT)
            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                for δ in 1:Pv, γ in 1:Pv
                    w_yz = w[γ] * w[δ]
                    for β in 1:Pv
                        s0 = @_fma(s0 + (w[β] * w_yz) * f_src[β, γ, δ, sn, b])
                    end
                end
            end
            scale_M = c2 * (s0 * vol_factor) * inv_Z
            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                ivx = coords[ND + 1, b]
                ivy = coords[ND + 2, b]
                ivz = coords[ND + 3, b]
                gx = _bgk_gaussian_1d(vmin[1], dv[1], ivx, unx, inv_2Tn, ξ, vpv)
                gy = _bgk_gaussian_1d(vmin[2], dv[2], ivy, uny, inv_2Tn, ξ, vpv)
                gz = _bgk_gaussian_1d(vmin[3], dv[3], ivz, unz, inv_2Tn, ξ, vpv)
                for δ in 1:Pv, γ in 1:Pv
                    gyz = scale_M * (gy[γ] * gz[δ])
                    for β in 1:Pv
                        f_dst[β, γ, δ, sn, b] = @_fma(c1 * f_src[β, γ, δ, sn, b] + gyz * gx[β])
                    end
                end
            end
        elseif MODE === :etd1
            aux = f_aux::AbstractArray{FT, N}
            s0 = zero(FT)
            sd1 = zero(FT)
            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                for δ in 1:Pv, γ in 1:Pv
                    w_yz = w[γ] * w[δ]
                    for β in 1:Pv
                        wv = w[β] * w_yz
                        fn_val = f_src[β, γ, δ, sn, b]
                        d1_val = aux[β, γ, δ, sn, b] - fn_val
                        s0 = @_fma(s0 + wv * fn_val)
                        sd1 = @_fma(sd1 + wv * d1_val)
                    end
                end
            end
            n0 = s0 * vol_factor
            dn1 = sd1 * vol_factor
            m1 = (c4 * n0 + c5 * dn1) * inv_Z
            m2_delta = c6 * dn1 * inv_Z
            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                ivx = coords[ND + 1, b]
                ivy = coords[ND + 2, b]
                ivz = coords[ND + 3, b]
                gx = _bgk_gaussian_1d(vmin[1], dv[1], ivx, unx, inv_2Tn, ξ, vpv)
                gy = _bgk_gaussian_1d(vmin[2], dv[2], ivy, uny, inv_2Tn, ξ, vpv)
                gz = _bgk_gaussian_1d(vmin[3], dv[3], ivz, unz, inv_2Tn, ξ, vpv)
                for δ in 1:Pv, γ in 1:Pv
                    gyz = gy[γ] * gz[δ]
                    for β in 1:Pv
                        fn_val = f_src[β, γ, δ, sn, b]
                        d1_val = aux[β, γ, δ, sn, b] - fn_val
                        g_val = gyz * gx[β]
                        f1_val = @_fma(c1 * fn_val + c2 * d1_val + m1 * g_val)
                        f_dst[β, γ, δ, sn, b] = f1_val
                        f_src[β, γ, δ, sn, b] = @_fma(f1_val - c3 * d1_val - m2_delta * g_val)
                    end
                end
            end
        else
            aux = f_aux::AbstractArray{FT, N}
            sd2 = zero(FT)
            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                for δ in 1:Pv, γ in 1:Pv
                    w_yz = w[γ] * w[δ]
                    for β in 1:Pv
                        d2_val = aux[β, γ, δ, sn, b] - f_dst[β, γ, δ, sn, b]
                        sd2 = @_fma(sd2 + (w[β] * w_yz) * d2_val)
                    end
                end
            end
            dn2 = sd2 * vol_factor
            m_d2 = c6 * dn2 * inv_Z
            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                ivx = coords[ND + 1, b]
                ivy = coords[ND + 2, b]
                ivz = coords[ND + 3, b]
                gx = _bgk_gaussian_1d(vmin[1], dv[1], ivx, unx, inv_2Tn, ξ, vpv)
                gy = _bgk_gaussian_1d(vmin[2], dv[2], ivy, uny, inv_2Tn, ξ, vpv)
                gz = _bgk_gaussian_1d(vmin[3], dv[3], ivz, unz, inv_2Tn, ξ, vpv)
                for δ in 1:Pv, γ in 1:Pv
                    gyz = gy[γ] * gz[δ]
                    for β in 1:Pv
                        d2_val = aux[β, γ, δ, sn, b] - f_dst[β, γ, δ, sn, b]
                        g_val = gyz * gx[β]
                        f_dst[β, γ, δ, sn, b] = @_fma(f_src[β, γ, δ, sn, b] + c1 * d2_val + m_d2 * g_val)
                    end
                end
            end
        end
    end
    return nothing
end

function _bgk_ncells(coords::AbstractMatrix{<:Integer}, n_act::Int, ::Val{ND}) where {ND}
    return ntuple(d -> _max_coord_in_row(coords, n_act, d), Val(ND))
end

function _bgk_run_host!(
        f_dst::Array{FT, N},
        f_src::Array{FT, N},
        f_aux::Union{Nothing, Array{FT, N}},
        coords::AbstractMatrix{<:Integer},
        grid::PhaseGrid{ND, FT},
        basis_x::GLLBasis{Px, FT},
        basis_v::GLLBasis{Pv, FT},
        n_act::Int,
        c1::FT,
        c2::FT,
        c3::FT,
        c4::FT,
        c5::FT,
        c6::FT,
        op::BGKCollisionOperator,
        work::Union{Nothing, StepWorkspace},
        nd::Val{ND},
        mode::Val{MODE}
    ) where {FT, N, ND, Px, Pv, MODE}
    ncells = _bgk_ncells(coords, n_act, nd)
    n_cells = prod(ncells)
    if work === nothing
        offsets, cell_blocks = collision_cell_map!(
            Vector{Int32}(undef, n_cells + 1), Vector{Int32}(undef, n_act), coords, n_act, ncells
        )
    else
        offsets, cell_blocks = collision_cell_map!(work, coords, n_act, ncells)
    end
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * FT(0.125)
    unx = FT(op.un[1]); uny = FT(op.un[2]); unz = FT(op.un[3])
    inv_2Tn = inv(FT(2) * FT(op.Tn))
    sn_axes = CartesianIndices(ntuple(_ -> Px, Val(ND)))
    vpv = Val(Pv)

    @_cpu_batch for cell_idx in 1:n_cells
        _bgk_cell_apply!(
            cell_idx, f_dst, f_src, f_aux, coords, offsets, cell_blocks,
            grid, basis_v, vol_factor, c1, c2, c3, c4, c5, c6,
            unx, uny, unz, inv_2Tn, op.Tn, op.un, sn_axes, nd, vpv, mode
        )
    end
    return nothing
end

const _BASIS_F64 = (
    gll_basis(Val(2), Float64),
    gll_basis(Val(3), Float64),
    gll_basis(Val(4), Float64),
    gll_basis(Val(5), Float64),
)
const _BASIS_F32 = (
    gll_basis(Val(2), Float32),
    gll_basis(Val(3), Float32),
    gll_basis(Val(4), Float32),
    gll_basis(Val(5), Float32),
)
@inline _cached_basis(::Val{Pv}, ::Type{Float64}) where {Pv} = _BASIS_F64[Pv - 1]
@inline _cached_basis(::Val{Pv}, ::Type{Float32}) where {Pv} = _BASIS_F32[Pv - 1]
@inline _cached_basis(::Val{Pv}, ::Type{FT}) where {Pv, FT} = gll_basis(Val(Pv), FT)

function _bgk_dispatch_pv!(
        f_dst::Array{FT, N},
        f_src::Array{FT, N},
        f_aux::Union{Nothing, Array{FT, N}},
        coords::AbstractMatrix{<:Integer},
        grid::PhaseGrid{ND, FT},
        basis::GLLBasis{Px, FT},
        n_act::Int,
        c1::FT,
        c2::FT,
        c3::FT,
        c4::FT,
        c5::FT,
        c6::FT,
        op::BGKCollisionOperator,
        work::Union{Nothing, StepWorkspace},
        nd::Val{ND},
        mode::Val{MODE}
    ) where {FT, N, ND, Px, MODE}
    pv = size(f_src, 1)
    if pv == Px
        return _bgk_run_host!(
            f_dst, f_src, f_aux, coords, grid, basis, basis, n_act,
            c1, c2, c3, c4, c5, c6, op, work, nd, mode
        )
    elseif pv == 2
        return _bgk_run_host!(
            f_dst, f_src, f_aux, coords, grid, basis, _cached_basis(Val(2), FT), n_act,
            c1, c2, c3, c4, c5, c6, op, work, nd, mode
        )
    elseif pv == 3
        return _bgk_run_host!(
            f_dst, f_src, f_aux, coords, grid, basis, _cached_basis(Val(3), FT), n_act,
            c1, c2, c3, c4, c5, c6, op, work, nd, mode
        )
    elseif pv == 4
        return _bgk_run_host!(
            f_dst, f_src, f_aux, coords, grid, basis, _cached_basis(Val(4), FT), n_act,
            c1, c2, c3, c4, c5, c6, op, work, nd, mode
        )
    elseif pv == 5
        return _bgk_run_host!(
            f_dst, f_src, f_aux, coords, grid, basis, _cached_basis(Val(5), FT), n_act,
            c1, c2, c3, c4, c5, c6, op, work, nd, mode
        )
    end
    return _throw_unsupported_pv(pv)
end

macro _bgk_csr_kernel(Pv)
    Pv isa Integer || error("@_bgk_csr_kernel requires an integer literal")
    kname = Symbol("_bgk_csr_kernel_", Pv)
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
                    sh[tid_r, 3] += sh[tid_r + $s, 3]
                end
            end
            @synchronize
        end for s in strides
    ]
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    f_dst, f_src, @Const(f_aux), @Const(coords),
                    @Const(offsets), @Const(blocks),
                    basis_v::GLLBasis{$Pv, FT}, vmin, dv, vol_factor::FT,
                    c1::FT, c2::FT, c3::FT, c4::FT, c5::FT, c6::FT,
                    unx::FT, uny::FT, unz::FT, inv_2Tn::FT,
                    n_sp::Int, ::Val{ND}, ::Val{MODE}
                ) where {FT, ND, MODE}
                β, γ, δ = @index(Local, NTuple)
                g = @index(Group, Linear)
                sh = @localmem FT ($nv_nodes, 3)

                @inbounds @_fma begin
                    tid = β + $Pv * ((γ - 1) + $Pv * (δ - 1))
                    s = (g - 1) % n_sp + 1
                    cell = (g - 1) ÷ n_sp + 1
                    p_start = Int(offsets[cell])
                    p_end = Int(offsets[cell + 1]) - 1

                    ξ = basis_v.ξ
                    w = basis_v.w
                    w_vel = _sv_get(w, β) * _sv_get(w, γ) * _sv_get(w, δ)
                    off_vx = (_sv_get(ξ, β) + one(FT)) * FT(0.5)
                    off_vy = (_sv_get(ξ, γ) + one(FT)) * FT(0.5)
                    off_vz = (_sv_get(ξ, δ) + one(FT)) * FT(0.5)

                    z_loc = zero(FT)
                    s0_loc = zero(FT)
                    s1_loc = zero(FT)
                    for ptr in p_start:p_end
                        b = Int(blocks[ptr])
                        ivx = coords[ND + 1, b]
                        ivy = coords[ND + 2, b]
                        ivz = coords[ND + 3, b]
                        vx = vmin[1] + dv[1] * (FT(ivx - 1) + off_vx)
                        vy = vmin[2] + dv[2] * (FT(ivy - 1) + off_vy)
                        vz = vmin[3] + dv[3] * (FT(ivz - 1) + off_vz)
                        dxv = vx - unx
                        dyv = vy - uny
                        dzv = vz - unz
                        g_val = exp(-(dxv * dxv + dyv * dyv + dzv * dzv) * inv_2Tn)
                        z_loc = z_loc + w_vel * g_val
                        lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s - 1) + n_sp * (b - 1))))
                        if MODE === :relax
                            s0_loc = s0_loc + w_vel * f_src[lin]
                        elseif MODE === :etd1
                            fn_val = f_src[lin]
                            d1_val = f_aux[lin] - fn_val
                            s0_loc = s0_loc + w_vel * fn_val
                            s1_loc = s1_loc + w_vel * d1_val
                        else
                            d2_val = f_aux[lin] - f_dst[lin]
                            s0_loc = s0_loc + w_vel * d2_val
                        end
                    end
                    sh[tid, 1] = z_loc * vol_factor
                    sh[tid, 2] = s0_loc * vol_factor
                    sh[tid, 3] = s1_loc * vol_factor
                end
                @synchronize

                $(red_exprs...)

                @inbounds @_fma begin
                    g2 = @index(Group, Linear)
                    s2 = (g2 - 1) % n_sp + 1
                    cell2 = (g2 - 1) ÷ n_sp + 1
                    p_start2 = Int(offsets[cell2])
                    p_end2 = Int(offsets[cell2 + 1]) - 1
                    z_cell = sh[1, 1]
                    s0_val = sh[1, 2]
                    s1_val = sh[1, 3]
                    if z_cell > floatmin(FT) && p_start2 <= p_end2
                        inv_Z = inv(z_cell)
                        ξ2 = basis_v.ξ
                        off2_vx = (_sv_get(ξ2, β) + one(FT)) * FT(0.5)
                        off2_vy = (_sv_get(ξ2, γ) + one(FT)) * FT(0.5)
                        off2_vz = (_sv_get(ξ2, δ) + one(FT)) * FT(0.5)
                        if MODE === :relax
                            scale_M = c2 * s0_val * inv_Z
                            for ptr in p_start2:p_end2
                                b = Int(blocks[ptr])
                                vx = vmin[1] + dv[1] * (FT(coords[ND + 1, b] - 1) + off2_vx)
                                vy = vmin[2] + dv[2] * (FT(coords[ND + 2, b] - 1) + off2_vy)
                                vz = vmin[3] + dv[3] * (FT(coords[ND + 3, b] - 1) + off2_vz)
                                dxv = vx - unx; dyv = vy - uny; dzv = vz - unz
                                g_val = exp(-(dxv * dxv + dyv * dyv + dzv * dzv) * inv_2Tn)
                                lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (b - 1))))
                                f_dst[lin] = c1 * f_src[lin] + scale_M * g_val
                            end
                        elseif MODE === :etd1
                            m1 = (c4 * s0_val + c5 * s1_val) * inv_Z
                            m2_delta = c6 * s1_val * inv_Z
                            for ptr in p_start2:p_end2
                                b = Int(blocks[ptr])
                                vx = vmin[1] + dv[1] * (FT(coords[ND + 1, b] - 1) + off2_vx)
                                vy = vmin[2] + dv[2] * (FT(coords[ND + 2, b] - 1) + off2_vy)
                                vz = vmin[3] + dv[3] * (FT(coords[ND + 3, b] - 1) + off2_vz)
                                dxv = vx - unx; dyv = vy - uny; dzv = vz - unz
                                g_val = exp(-(dxv * dxv + dyv * dyv + dzv * dzv) * inv_2Tn)
                                lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (b - 1))))
                                fn_val = f_src[lin]
                                d1_val = f_aux[lin] - fn_val
                                f1_val = c1 * fn_val + c2 * d1_val + m1 * g_val
                                f_dst[lin] = f1_val
                                f_src[lin] = f1_val - c3 * d1_val - m2_delta * g_val
                            end
                        else
                            m_d2 = c6 * s0_val * inv_Z
                            for ptr in p_start2:p_end2
                                b = Int(blocks[ptr])
                                vx = vmin[1] + dv[1] * (FT(coords[ND + 1, b] - 1) + off2_vx)
                                vy = vmin[2] + dv[2] * (FT(coords[ND + 2, b] - 1) + off2_vy)
                                vz = vmin[3] + dv[3] * (FT(coords[ND + 3, b] - 1) + off2_vz)
                                dxv = vx - unx; dyv = vy - uny; dzv = vz - unz
                                g_val = exp(-(dxv * dxv + dyv * dyv + dzv * dzv) * inv_2Tn)
                                lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (b - 1))))
                                d2_val = f_aux[lin] - f_dst[lin]
                                f_dst[lin] = f_src[lin] + c1 * d2_val + m_d2 * g_val
                            end
                        end
                    end
                end
            end
        end
    )
end

@_bgk_csr_kernel 2
@_bgk_csr_kernel 3
@_bgk_csr_kernel 4
@_bgk_csr_kernel 5

function _launch_bgk_csr!(
        kern_fn, Pv::Int, backend, f_dst, f_src, aux_in, coords, offsets_d, blocks_d,
        basis_v, grid, vol_factor::FT, c1::FT, c2::FT, c3::FT, c4::FT, c5::FT, c6::FT,
        unx::FT, uny::FT, unz::FT, inv_2Tn::FT, n_sp::Int, n_cells::Int,
        nd::Val{ND}, mode::Val{MODE}
    ) where {FT, ND, MODE}
    kern = kern_fn(backend, (Pv, Pv, Pv))
    kern(
        f_dst, f_src, aux_in, coords, offsets_d, blocks_d,
        basis_v, grid.vmin, grid.dv, vol_factor, c1, c2, c3, c4, c5, c6,
        unx, uny, unz, inv_2Tn, n_sp, nd, mode;
        ndrange = (Pv * n_sp, Pv, Pv * n_cells)
    )
    _sync_cpu_ka!(backend)
    return nothing
end

function _bgk_run_device!(
        f_dst::AbstractArray{FT, N},
        f_src::AbstractArray{FT, N},
        f_aux::Union{Nothing, AbstractArray{FT, N}},
        pool::PhaseSpacePool{ND},
        grid::PhaseGrid{ND, FT},
        basis_v::GLLBasis{Pv, FT},
        Px::Int,
        n_act::Int,
        c1::FT, c2::FT, c3::FT, c4::FT, c5::FT, c6::FT,
        op::BGKCollisionOperator,
        nd::Val{ND},
        mode::Val{MODE}
    ) where {FT, N, ND, Pv, MODE}
    ncells, _ = device_block_extents(pool, n_act, nd)
    n_cells = prod(ncells)
    n_cells == 0 && return nothing
    offsets_d, blocks_d, _ = device_spatial_csr(pool, n_act, ncells)
    n_sp = Px^ND
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * FT(0.125)
    unx = FT(op.un[1]); uny = FT(op.un[2]); unz = FT(op.un[3])
    inv_2Tn = inv(FT(2) * FT(op.Tn))
    be = get_backend(f_src)
    aux_in = f_aux === nothing ? f_src : f_aux
    kfn = Pv == 2 ? _bgk_csr_kernel_2 :
        Pv == 3 ? _bgk_csr_kernel_3 :
        Pv == 4 ? _bgk_csr_kernel_4 : _bgk_csr_kernel_5
    return _launch_bgk_csr!(
        kfn, Pv, be, f_dst, f_src, aux_in, pool.block_coords, offsets_d, blocks_d,
        basis_v, grid, vol_factor, c1, c2, c3, c4, c5, c6,
        unx, uny, unz, inv_2Tn, n_sp, n_cells, nd, mode
    )
end

function _bgk_apply!(
        f_dst::AbstractArray{FT, N},
        f_src::AbstractArray{FT, N},
        f_aux::Union{Nothing, AbstractArray{FT, N}},
        pool::PhaseSpacePool{ND},
        basis::GLLBasis{Px, FT},
        grid::PhaseGrid{ND, FT},
        n_act::Int,
        c1::FT,
        c2::FT,
        c3::FT,
        c4::FT,
        c5::FT,
        c6::FT,
        op::BGKCollisionOperator,
        work::Union{Nothing, StepWorkspace},
        mode::Val{MODE}
    ) where {FT, N, ND, Px, MODE}
    n_act == 0 && return nothing
    if _use_native_cpu(f_dst, f_src) && pool.block_coords isa Array && (f_aux === nothing || f_aux isa Array)
        return _bgk_dispatch_pv!(
            f_dst, f_src, f_aux, pool.block_coords, grid, basis, n_act,
            c1, c2, c3, c4, c5, c6, op, work, Val(ND), mode
        )
    end
    pv = size(f_src, 1)
    host_tup = f_aux === nothing ? (f_dst, f_src, pool.block_coords) : (f_dst, f_src, f_aux, pool.block_coords)
    if pv == Px
        return _dispatch_device_or_ka_cpu(
            _bgk_run_device!, host_tup,
            f_dst, f_src, f_aux, pool, grid, basis, Px, n_act,
            c1, c2, c3, c4, c5, c6, op, Val(ND), mode
        )
    elseif pv == 2
        return _dispatch_device_or_ka_cpu(
            _bgk_run_device!, host_tup,
            f_dst, f_src, f_aux, pool, grid, _cached_basis(Val(2), FT), Px, n_act,
            c1, c2, c3, c4, c5, c6, op, Val(ND), mode
        )
    elseif pv == 3
        return _dispatch_device_or_ka_cpu(
            _bgk_run_device!, host_tup,
            f_dst, f_src, f_aux, pool, grid, _cached_basis(Val(3), FT), Px, n_act,
            c1, c2, c3, c4, c5, c6, op, Val(ND), mode
        )
    elseif pv == 4
        return _dispatch_device_or_ka_cpu(
            _bgk_run_device!, host_tup,
            f_dst, f_src, f_aux, pool, grid, _cached_basis(Val(4), FT), Px, n_act,
            c1, c2, c3, c4, c5, c6, op, Val(ND), mode
        )
    elseif pv == 5
        return _dispatch_device_or_ka_cpu(
            _bgk_run_device!, host_tup,
            f_dst, f_src, f_aux, pool, grid, _cached_basis(Val(5), FT), Px, n_act,
            c1, c2, c3, c4, c5, c6, op, Val(ND), mode
        )
    end
    return _throw_unsupported_pv(pv)
end

"""
    bgk_collision_step!(pool, basis, grid, mgr, dt; op = BGKCollisionOperator(), work = nothing)

Advance the ion distribution function ``f`` analytically over `dt` under the fixed-neutral
BGK collision operator [`BGKCollisionOperator`](@ref):

```math
f(\\mathbf{x}, \\mathbf{v}, t + \\Delta t)
= e^{-\\nu_{in}\\Delta t} f(\\mathbf{x}, \\mathbf{v}, t)
+ \\bigl(1 - e^{-\\nu_{in}\\Delta t}\\bigr) n_i(\\mathbf{x}, t) M_n(\\mathbf{v}).
```

Unconditionally stable and positivity-preserving for arbitrarily large ``\\nu_{in}\\Delta t``
while conserving local ion density ``n_i`` to machine precision across 1D3V, 2D3V, and 3D3V.
"""
function bgk_collision_step!(
        pool::PhaseSpacePool{ND},
        basis::GLLBasis{Px, FT},
        grid::PhaseGrid{ND, FT},
        mgr::Union{BlockManager, Integer},
        dt::Real;
        op::BGKCollisionOperator = BGKCollisionOperator(),
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {ND, Px, FT}
    dt_f64 = Float64(dt)
    (isfinite(dt_f64) && dt_f64 >= 0.0) ||
        throw(ArgumentError("bgk_collision_step! requires finite dt >= 0 (got $dt)"))
    n_act = _n_active(mgr)
    (n_act == 0 || op.nu == 0.0 || dt_f64 == 0.0) && return nothing

    z_f64 = op.nu * dt_f64
    c_old = FT(exp(-z_f64))
    c_new = FT(-expm1(-z_f64))
    zft = zero(FT)
    return _bgk_apply!(
        pool.f, pool.f, nothing, pool, basis, grid, n_act,
        c_old, c_new, zft, zft, zft, zft, op, work, Val(:relax)
    )
end

@inline function _etd2rk_stage1_zero!(
        f_out::Array{FT, N},
        f_base::Array{FT, N},
        f_euler1::Array{FT, N},
        n_act::Int
    ) where {FT, N}
    n_act <= 0 && return nothing
    stride = length(f_out) ÷ size(f_out, N)
    n_tot = stride * n_act
    half = FT(0.5)
    @_cpu_batch for idx in 1:n_tot
        @inbounds begin
            ft = f_euler1[idx]
            fb = half * (f_base[idx] + ft)
            f_out[idx] = ft
            f_base[idx] = fb
        end
    end
    return nothing
end

@inline function _etd2rk_stage1_zero!(f_out, f_base, f_euler1, n_act::Int)
    n_act <= 0 && return nothing
    b_out = selectdim(f_out, ndims(f_out), 1:n_act)
    b_base = selectdim(f_base, ndims(f_base), 1:n_act)
    b_eu1 = selectdim(f_euler1, ndims(f_euler1), 1:n_act)
    copyto!(b_out, b_eu1)
    @. b_base = eltype(f_out)(0.5) * (b_base + b_eu1)
    return nothing
end

@inline function _etd2rk_stage2_zero!(
        f1::Array{FT, N},
        f_base::Array{FT, N},
        f_euler2::Array{FT, N},
        n_act::Int
    ) where {FT, N}
    n_act <= 0 && return nothing
    stride = length(f1) ÷ size(f1, N)
    n_tot = stride * n_act
    half = FT(0.5)
    @_cpu_batch for idx in 1:n_tot
        @inbounds f1[idx] = @_fma(f_base[idx] + half * (f_euler2[idx] - f1[idx]))
    end
    return nothing
end

@inline function _etd2rk_stage2_zero!(f1, f_base, f_euler2, n_act::Int)
    n_act <= 0 && return nothing
    b_f1 = selectdim(f1, ndims(f1), 1:n_act)
    b_base = selectdim(f_base, ndims(f_base), 1:n_act)
    b_eu2 = selectdim(f_euler2, ndims(f_euler2), 1:n_act)
    @. b_f1 = b_base + eltype(f1)(0.5) * (b_eu2 - b_f1)
    return nothing
end

"""
    bgk_etd2rk_stage1!(f_out, f_base, f_euler1, pool, basis, grid, mgr, z, op, work = nothing)

Execute Stage 1 of Cox–Matthews ETD2RK using the idempotent BGK projection ``C(f) = -\\nu(I - P)f``
and prepare the Stage-2 base state in-place inside `f_base` (which enters holding ``f^n``):
``f^{(1)} = e^{-z} f^n + \\varphi_1(-z) d_1 + \\bigl[(1 - e^{-z}) n[f^n] + (1 - \\varphi_1(-z)) n[d_1]\\bigr] M_n``,
``f_{\\mathrm{base}}^{(2)} = f^{(1)} - \\varphi_2(-z) d_1 - (\\tfrac{1}{2} - \\varphi_2(-z)) n[d_1] M_n``,
where ``d_1 = f_{\\mathrm{euler1}} - f^n = \\Delta t\\,N(f^n)`` and ``z = \\nu_{in} \\Delta t``.
Internal building block of the coupled ETD2RK Vlasov–BGK integrator.
"""
function bgk_etd2rk_stage1!(
        f_out::AbstractArray{FT, N},
        f_base::AbstractArray{FT, N},
        f_euler1::AbstractArray{FT, N},
        pool::PhaseSpacePool{ND},
        basis::GLLBasis{Px, FT},
        grid::PhaseGrid{ND, FT},
        mgr::Union{BlockManager, Integer},
        z::Real,
        op::BGKCollisionOperator,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FT, N, ND, Px}
    n_act = _n_active(mgr)
    n_act == 0 && return nothing
    if Float64(z) <= 0.0
        _etd2rk_stage1_zero!(f_out, f_base, f_euler1, n_act)
        return nothing
    end
    ez, phi1, phi2, one_m_ez, one_m_phi1, half_m_phi2 = _etd2rk_coefs(FT, z)
    return _bgk_apply!(
        f_out, f_base, f_euler1, pool, basis, grid, n_act,
        ez, phi1, phi2, one_m_ez, one_m_phi1, half_m_phi2, op, work, Val(:etd1)
    )
end

"""
    bgk_etd2rk_stage2!(f1, f_base, f_euler2, pool, basis, grid, mgr, z, op, work = nothing)

Execute Stage 2 of Cox–Matthews ETD2RK into `f1` (which enters holding ``f^{(1)}`` and exits
holding ``f^{n+1}``), given ``f_{\\mathrm{base}}^{(2)}`` in `f_base` and
``f_{\\mathrm{euler2}} = f^{(1)} + \\Delta t\\,N(f^{(1)})``:
``f^{n+1} = f_{\\mathrm{base}}^{(2)} + \\varphi_2(-z) d_2 + (\\tfrac{1}{2} - \\varphi_2(-z)) n[d_2] M_n``,
with ``d_2 = f_{\\mathrm{euler2}} - f^{(1)}``.
Internal building block of the coupled ETD2RK Vlasov–BGK integrator.
"""
function bgk_etd2rk_stage2!(
        f1::AbstractArray{FT, N},
        f_base::AbstractArray{FT, N},
        f_euler2::AbstractArray{FT, N},
        pool::PhaseSpacePool{ND},
        basis::GLLBasis{Px, FT},
        grid::PhaseGrid{ND, FT},
        mgr::Union{BlockManager, Integer},
        z::Real,
        op::BGKCollisionOperator,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FT, N, ND, Px}
    n_act = _n_active(mgr)
    n_act == 0 && return nothing
    if Float64(z) <= 0.0
        _etd2rk_stage2_zero!(f1, f_base, f_euler2, n_act)
        return nothing
    end
    _, _, phi2, _, _, half_m_phi2 = _etd2rk_coefs(FT, z)
    zft = zero(FT)
    return _bgk_apply!(
        f1, f_base, f_euler2, pool, basis, grid, n_act,
        phi2, zft, zft, zft, zft, half_m_phi2, op, work, Val(:etd2)
    )
end

end # module NeutralBGK
