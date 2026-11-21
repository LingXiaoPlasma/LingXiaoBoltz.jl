"""
    ElectronClosure

Optional double-adiabatic (Chew–Goldberger–Low, CGL) electron pressure closure.

The default hybrid model closes Ohm's law with an isothermal scalar pressure
``P_e = n T_e``.  When the grid is allocated with `electron_model = :cgl`, the anisotropic
pressures ``P_{e\\parallel}`` and ``P_{e\\perp}`` are stored in the field container and

```math
\\frac{D}{Dt}\\left(\\frac{P_{e\\parallel} B^2}{n^3}\\right) = 0, \\qquad
\\frac{D}{Dt}\\left(\\frac{P_{e\\perp}}{n B}\\right) = 0, \\qquad
\\frac{D}{Dt} = \\partial_t + \\mathbf{u}_e\\cdot\\nabla,
\\qquad \\mathbf{u}_e = \\mathbf{u}_i - \\frac{\\mathbf{J}}{n}
```

are advanced by advecting the two adiabatic invariants with the electron flow.  The
pressure divergence entering Ohm's law is evaluated by `cgl_pressure_divergence_*!` in
`FieldSolver`.
"""
module ElectronClosure

using KernelAbstractions
using MuladdMacro: @muladd
using ..BasisGLL
using ..Grids
using ..FieldSolver: spatial_derivative_gll!,
    spatial_derivative_gll_2d_x!, spatial_derivative_gll_2d_y!,
    spatial_derivative_gll_3d_x!, spatial_derivative_gll_3d_y!, spatial_derivative_gll_3d_z!
using ..FieldKernels: foreach_node!, foreach_linear!, _Conv, _axis_periodic, _norm_periodic
using ..Workspace: StepWorkspace, refresh_adiabatic_pressure!
using ..TimerUtils: @_fast_bcast!

export initialize_electron_pressure!, refresh_adiabatic_pressure!,
    advance_electron_pressure_cgl!, isotropize_cgl_pressure!,
    advance_electron_pressure_pe!, cgl_pressure_available

"""
    cgl_pressure_available(fields) -> Bool

Whether the field container carries the anisotropic pressure arrays.
"""
@inline cgl_pressure_available(fields) = fields.Pe_par !== nothing && fields.Pe_perp !== nothing

"""
    initialize_electron_pressure!(fields, Te; gamma_e = 5/3, electron_model = :isothermal)

Initialise the electron pressure arrays from a scalar temperature:
`Pe = Pe_par = Pe_perp = n Te` (or `Pe = Te * n^gamma_e` when `electron_model === :adiabatic`).
A non-positive `Te` leaves the arrays untouched, which keeps the isothermal default bitwise identical.
"""
function initialize_electron_pressure!(
        fields, Te::Real;
        gamma_e::Real = 5 / 3, electron_model::Symbol = :isothermal
    )
    Te <= 0 && return fields
    if electron_model === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
    else
        fields.Pe .= eltype(fields.Pe)(Te) .* fields.n
    end
    if cgl_pressure_available(fields)
        fields.Pe_par .= eltype(fields.Pe)(Te) .* fields.n
        fields.Pe_perp .= eltype(fields.Pe)(Te) .* fields.n
    end
    return fields
end

function _advect_euler_nd!(Aout, A, dA, ue, basis, grid, dt, periodic, ::Val{1})
    spatial_derivative_gll!(dA, A, basis, grid.dx_inv; periodic = _axis_periodic(periodic, Val(1)))
    ue1 = ue[1]
    @muladd @_fast_bcast!(Aout, Aout = A - dt * ue1 * dA)
    return nothing
end

function _advect_euler_nd!(Aout, A, dA, ue, basis, grid, dt, periodic, ::Val{2})
    ue1, ue2 = ue[1], ue[2]
    spatial_derivative_gll_2d_x!(dA, A, basis, grid.dx_inv; periodic = _axis_periodic(periodic, Val(1)))
    @muladd @_fast_bcast!(Aout, Aout = A - dt * ue1 * dA)
    spatial_derivative_gll_2d_y!(dA, A, basis, grid.dy_inv; periodic = _axis_periodic(periodic, Val(2)))
    @muladd @_fast_bcast!(Aout, Aout = Aout - dt * ue2 * dA)
    return nothing
end

function _advect_euler_nd!(Aout, A, dA, ue, basis, grid, dt, periodic, ::Val{3})
    ue1, ue2, ue3 = ue[1], ue[2], ue[3]
    spatial_derivative_gll_3d_x!(dA, A, basis, grid.dx_inv; periodic = _axis_periodic(periodic, Val(1)))
    @muladd @_fast_bcast!(Aout, Aout = A - dt * ue1 * dA)
    spatial_derivative_gll_3d_y!(dA, A, basis, grid.dy_inv; periodic = _axis_periodic(periodic, Val(2)))
    @muladd @_fast_bcast!(Aout, Aout = Aout - dt * ue2 * dA)
    spatial_derivative_gll_3d_z!(dA, A, basis, grid.dz_inv; periodic = _axis_periodic(periodic, Val(3)))
    @muladd @_fast_bcast!(Aout, Aout = Aout - dt * ue3 * dA)
    return nothing
end

# SSP-RK2 (Heun) for ∂A/∂t = -u_e·∇A at frozen u_e.
function _advect_invariant!(A, dA, A0, A1, ue, basis, grid, dt, periodic, nd::Val)
    copyto!(A0, A)
    _advect_euler_nd!(A1, A0, dA, ue, basis, grid, dt, periodic, nd)
    _advect_euler_nd!(A, A1, dA, ue, basis, grid, dt, periodic, nd)
    half = eltype(A)(0.5)
    @muladd @_fast_bcast!(A, A = half * A0 + half * A)
    return nothing
end

function _advance_cgl_nd!(
        fields::HybridFields{ND},
        basis::GLLBasis,
        grid,
        dt::Real,
        n_sub::Int,
        n_floor::Real,
        periodic::NTuple{ND, Bool},
        B0,
        work::Union{Nothing, StepWorkspace},
        nd::Val{ND}
    ) where {ND}
    Ppar = fields.Pe_par
    Pperp = fields.Pe_perp
    (Ppar === nothing || Pperp === nothing) && throw(
        ArgumentError(
            "advance_electron_pressure_cgl! requires fields.Pe_par/Pe_perp; allocate the grid with electron_model = :cgl"
        )
    )
    FT = eltype(fields.By)
    _FT = _Conv{FT}()
    zFT = zero(FT)
    dt_sub = FT(dt) / FT(n_sub)
    floor = FT(n_floor)

    ref = ND == 1 ? fields.By : fields.Bx
    if work === nothing
        A_par = similar(Ppar); A_perp = similar(Pperp)
        Bmag = similar(Ppar); dA = similar(Ppar)
        A0 = similar(Ppar); A1 = similar(Ppar)
        uex = similar(Ppar); uey = similar(Ppar); uez = similar(Ppar)
        d1 = similar(ref); d2 = similar(ref)
        d3 = ND >= 2 ? similar(ref) : ref
        d4 = ND >= 2 ? similar(ref) : ref
        d5 = ND == 3 ? similar(ref) : ref
        d6 = ND == 3 ? similar(ref) : ref
    else
        # `_hs_cgl!` runs outside subcycling so B_sub/dRHS/d_dx..d_extra[4] are free.
        A_par, A_perp, Bmag, dA = work.B_sub
        A0, A1, uex, uey = work.dRHS
        uez = work.d_dx
        d1 = work.d_dy
        d2 = work.d_dz
        d3 = ND >= 2 ? work.d_extra[1] : ref
        d4 = ND >= 2 ? work.d_extra[2] : ref
        d5 = ND == 3 ? work.d_extra[3] : ref
        d6 = ND == 3 ? work.d_extra[4] : ref
    end

    _f_Bx = fields.Bx; _f_By = fields.By; _f_Bz = fields.Bz
    _f_n = fields.n; _f_ux = fields.ux; _f_uy = fields.uy; _f_uz = fields.uz

    hb0x = ND >= 2 && B0[1] !== nothing
    hb0y = ND >= 2 && B0[2] !== nothing
    hb0z = ND >= 2 && B0[3] !== nothing
    _b0x = hb0x ? B0[1] : ref
    _b0y = hb0y ? B0[2] : ref
    _b0z = hb0z ? B0[3] : ref

    for _ in 1:n_sub
        if ND == 1
            px = _axis_periodic(periodic, Val(1))
            spatial_derivative_gll!(d1, fields.By, basis, grid.dx_inv; periodic = px)
            spatial_derivative_gll!(d2, fields.Bz, basis, grid.dx_inv; periodic = px)
            let A_par = A_par, A_perp = A_perp, B0 = B0, Bmag = Bmag, Ppar = Ppar, Pperp = Pperp,
                    _f_By = _f_By, _f_Bz = _f_Bz, _f_n = _f_n,
                    _f_ux = _f_ux, _f_uy = _f_uy, _f_uz = _f_uz, d1 = d1, d2 = d2,
                    uex = uex, uey = uey, uez = uez, _FT = _FT
                foreach_node!(ref) do α, ix
                    local n_safe, inv_n, b0x, b0y, b0z, bx, by, bz, Bs, jy, jz
                    n_safe = max(_f_n[α, ix], floor)
                    inv_n = inv(n_safe)
                    b0x = B0 === nothing ? zFT : _FT(B0[α, ix, 1])
                    b0y = B0 === nothing ? zFT : _FT(B0[α, ix, 2])
                    b0z = B0 === nothing ? zFT : _FT(B0[α, ix, 3])
                    bx = _f_Bx + b0x
                    by = _f_By[α, ix] + b0y
                    bz = _f_Bz[α, ix] + b0z
                    jy = -d2[α, ix]
                    jz = d1[α, ix]
                    Bs = max(sqrt(bx * bx + by * by + bz * bz), floor)
                    Bmag[α, ix] = Bs
                    uex[α, ix] = _f_ux[α, ix]
                    uey[α, ix] = _f_uy[α, ix] - jy * inv_n
                    uez[α, ix] = _f_uz[α, ix] - jz * inv_n
                    A_par[α, ix] = Ppar[α, ix] * Bs * Bs / (n_safe * n_safe * n_safe)
                    A_perp[α, ix] = Pperp[α, ix] / (n_safe * Bs)
                end
            end
        else
            if ND == 2
                px = _axis_periodic(periodic, Val(1))
                py = _axis_periodic(periodic, Val(2))
                spatial_derivative_gll_2d_x!(d1, fields.By, basis, grid.dx_inv; periodic = px)
                spatial_derivative_gll_2d_y!(d2, fields.Bx, basis, grid.dy_inv; periodic = py)
                spatial_derivative_gll_2d_x!(d3, fields.Bz, basis, grid.dx_inv; periodic = px)
                spatial_derivative_gll_2d_y!(d4, fields.Bz, basis, grid.dy_inv; periodic = py)
            else
                px = _axis_periodic(periodic, Val(1))
                py = _axis_periodic(periodic, Val(2))
                pz = _axis_periodic(periodic, Val(3))
                spatial_derivative_gll_3d_x!(d1, fields.By, basis, grid.dx_inv; periodic = px)
                spatial_derivative_gll_3d_y!(d2, fields.Bx, basis, grid.dy_inv; periodic = py)
                spatial_derivative_gll_3d_z!(d3, fields.Bx, basis, grid.dz_inv; periodic = pz)
                spatial_derivative_gll_3d_x!(d4, fields.Bz, basis, grid.dx_inv; periodic = px)
                spatial_derivative_gll_3d_y!(d5, fields.Bz, basis, grid.dy_inv; periodic = py)
                spatial_derivative_gll_3d_z!(d6, fields.By, basis, grid.dz_inv; periodic = pz)
            end

            let A_par = A_par, A_perp = A_perp, _b0x = _b0x, _b0y = _b0y, _b0z = _b0z,
                    Bmag = Bmag, Ppar = Ppar, Pperp = Pperp,
                    _f_Bx = _f_Bx, _f_By = _f_By, _f_Bz = _f_Bz, _f_n = _f_n,
                    _f_ux = _f_ux, _f_uy = _f_uy, _f_uz = _f_uz,
                    d1 = d1, d2 = d2, d3 = d3, d4 = d4, d5 = d5, d6 = d6,
                    uex = uex, uey = uey, uez = uez, _FT = _FT
                foreach_linear!(ref) do i
                    local n_safe, inv_n, b0x, b0y, b0z, bx, by, bz, Bs, jx, jy, jz
                    n_safe = max(_f_n[i], floor)
                    inv_n = inv(n_safe)
                    b0x = hb0x ? _FT(_b0x[i]) : zFT
                    b0y = hb0y ? _FT(_b0y[i]) : zFT
                    b0z = hb0z ? _FT(_b0z[i]) : zFT
                    bx = _f_Bx[i] + b0x
                    by = _f_By[i] + b0y
                    bz = _f_Bz[i] + b0z
                    if ND == 2
                        jx = d4[i]
                        jy = -d3[i]
                        jz = d1[i] - d2[i]
                    else
                        jx = d5[i] - d6[i]
                        jy = d3[i] - d4[i]
                        jz = d1[i] - d2[i]
                    end
                    Bs = max(sqrt(bx * bx + by * by + bz * bz), floor)
                    Bmag[i] = Bs
                    uex[i] = _f_ux[i] - jx * inv_n
                    uey[i] = _f_uy[i] - jy * inv_n
                    uez[i] = _f_uz[i] - jz * inv_n
                    A_par[i] = Ppar[i] * Bs * Bs / (n_safe * n_safe * n_safe)
                    A_perp[i] = Pperp[i] / (n_safe * Bs)
                end
            end
        end

        ue = (uex, uey, uez)
        _advect_invariant!(A_par, dA, A0, A1, ue, basis, grid, dt_sub, periodic, nd)
        _advect_invariant!(A_perp, dA, A0, A1, ue, basis, grid, dt_sub, periodic, nd)

        let A_par = A_par, A_perp = A_perp, Bmag = Bmag, Ppar = Ppar, Pperp = Pperp, _f_n = _f_n
            foreach_linear!(ref) do i
                local n_val, Bs
                n_val = _f_n[i]
                Bs = Bmag[i]
                Ppar[i] = max(A_par[i] * max(n_val, floor)^3 / (Bs * Bs), zFT)
                Pperp[i] = max(A_perp[i] * max(n_val, floor) * Bs, zFT)
            end
        end
    end
    return nothing
end

@inline function _cgl_marginal_targets(ppar::FT, pperp::FT, B2::FT) where {FT}
    zFT = zero(FT)
    p_iso = (ppar + FT(2) * pperp) / FT(3)
    # 1. Firehose instability threshold: P_par - P_perp > B^2
    if ppar - pperp > B2
        pperp_t = max(p_iso - B2 / FT(3), zFT)
        ppar_t = max(FT(3) * p_iso - FT(2) * pperp_t, zFT)
        return ppar_t, pperp_t, true
    end
    # 2. Mirror instability threshold: 2 P_perp (P_perp - P_par) > B^2 P_par
    if pperp > ppar && FT(2) * pperp * (pperp - ppar) > B2 * ppar
        b = FT(3) * p_iso - B2
        disc = max(b * b + FT(18) * B2 * p_iso, zFT)
        pperp_t = (b + sqrt(disc)) / FT(6)
        ppar_t = max(FT(3) * p_iso - FT(2) * pperp_t, zFT)
        return ppar_t, pperp_t, true
    end
    return ppar, pperp, false
end

function _isotropize_cgl_loop_1d!(
        Ppar, Pperp, Bx_val, By, Bz, B0,
        decay::FT, one_m_decay::FT, is_marginal::Bool
    ) where {FT}
    _FT = _Conv{FT}()
    zFT = zero(FT)
    let Ppar = Ppar, Pperp = Pperp, By = By, Bz = Bz, B0 = B0, _FT = _FT
        foreach_node!(By) do α, ix
            local ppar, pperp, b0x, b0y, b0z, bx, by, bz, B2, pt_par, pt_perp, unstable
            ppar = Ppar[α, ix]
            pperp = Pperp[α, ix]
            if is_marginal
                b0x = B0 === nothing ? zFT : _FT(B0[α, ix, 1])
                b0y = B0 === nothing ? zFT : _FT(B0[α, ix, 2])
                b0z = B0 === nothing ? zFT : _FT(B0[α, ix, 3])
                bx = Bx_val + b0x
                by = By[α, ix] + b0y
                bz = Bz[α, ix] + b0z
                B2 = bx * bx + by * by + bz * bz
                pt_par, pt_perp, unstable = _cgl_marginal_targets(ppar, pperp, B2)
                if unstable
                    Ppar[α, ix] = decay * ppar + one_m_decay * pt_par
                    Pperp[α, ix] = decay * pperp + one_m_decay * pt_perp
                end
            else
                pt_par = (ppar + FT(2) * pperp) / FT(3)
                Ppar[α, ix] = decay * ppar + one_m_decay * pt_par
                Pperp[α, ix] = decay * pperp + one_m_decay * pt_par
            end
        end
    end
    return nothing
end

function _isotropize_cgl_loop_nd!(
        Ppar, Pperp, Bx, By, Bz, b0x, b0y, b0z,
        hb0x::Bool, hb0y::Bool, hb0z::Bool,
        decay::FT, one_m_decay::FT, is_marginal::Bool
    ) where {FT}
    _FT = _Conv{FT}()
    zFT = zero(FT)
    let Ppar = Ppar, Pperp = Pperp, Bx = Bx, By = By, Bz = Bz,
            b0x = b0x, b0y = b0y, b0z = b0z, _FT = _FT
        foreach_linear!(Bx) do i
            local ppar, pperp, b0xv, b0yv, b0zv, bx, by, bz, B2, pt_par, pt_perp, unstable
            ppar = Ppar[i]
            pperp = Pperp[i]
            if is_marginal
                b0xv = hb0x ? _FT(b0x[i]) : zFT
                b0yv = hb0y ? _FT(b0y[i]) : zFT
                b0zv = hb0z ? _FT(b0z[i]) : zFT
                bx = Bx[i] + b0xv
                by = By[i] + b0yv
                bz = Bz[i] + b0zv
                B2 = bx * bx + by * by + bz * bz
                pt_par, pt_perp, unstable = _cgl_marginal_targets(ppar, pperp, B2)
                if unstable
                    Ppar[i] = decay * ppar + one_m_decay * pt_par
                    Pperp[i] = decay * pperp + one_m_decay * pt_perp
                end
            else
                pt_par = (ppar + FT(2) * pperp) / FT(3)
                Ppar[i] = decay * ppar + one_m_decay * pt_par
                Pperp[i] = decay * pperp + one_m_decay * pt_par
            end
        end
    end
    return nothing
end

function _isotropize_cgl_nd!(
        fields::HybridFields{ND},
        dt::Real,
        rate::Real,
        mode::Symbol,
        B0,
        ::Val{ND}
    ) where {ND}
    Ppar = fields.Pe_par
    Pperp = fields.Pe_perp
    (Ppar === nothing || Pperp === nothing) && throw(
        ArgumentError("isotropize_cgl_pressure! requires fields.Pe_par/Pe_perp (electron_model = :cgl)")
    )
    mode in (:marginal, :isotropic) || throw(
        ArgumentError("unknown isotropization mode = $(repr(mode)); expected :marginal or :isotropic")
    )
    rate_f = Float64(rate)
    (rate_f >= 0.0) || throw(ArgumentError("isotropization rate must be >= 0 (got $rate)"))
    (rate_f == 0.0 || dt <= 0.0) && return nothing

    FT = eltype(Ppar)
    decay = isinf(rate_f) ? zero(FT) : FT(exp(-rate_f * Float64(dt)))
    one_m_decay = one(FT) - decay
    is_marginal = mode === :marginal

    if ND == 1
        _isotropize_cgl_loop_1d!(
            Ppar, Pperp, fields.Bx, fields.By, fields.Bz, B0, decay, one_m_decay, is_marginal
        )
    else
        ref = fields.Bx
        hb0x = B0[1] !== nothing; hb0y = B0[2] !== nothing; hb0z = B0[3] !== nothing
        _b0x = hb0x ? B0[1] : ref; _b0y = hb0y ? B0[2] : ref; _b0z = hb0z ? B0[3] : ref
        _isotropize_cgl_loop_nd!(
            Ppar, Pperp, fields.Bx, fields.By, fields.Bz,
            _b0x, _b0y, _b0z, hb0x, hb0y, hb0z, decay, one_m_decay, is_marginal
        )
    end
    return nothing
end

"""
    isotropize_cgl_pressure!(fields, dt; rate = Inf, mode = :marginal, ...)

Apply energy-conserving CGL electron pressure isotropization over `dt`, preserving
``U_e = \\tfrac{1}{2} P_{e\\parallel} + P_{e\\perp}`` to machine precision:
- `mode = :marginal` (default): relaxes only cells violating the firehose
  (``P_{e\\parallel} - P_{e\\perp} > B^2``) or mirror
  (``2 P_{e\\perp}(P_{e\\perp} - P_{e\\parallel}) > B^2 P_{e\\parallel}``) thresholds
  exponentially toward the exact marginal-stability boundary at `rate` (`rate = Inf` gives
  instantaneous clamping).
- `mode = :isotropic`: relaxes all cells toward ``P_{\\text{iso}} = (P_{e\\parallel} + 2 P_{e\\perp})/3``
  at `rate`.
"""
function isotropize_cgl_pressure!(
        fields::HybridFields1D,
        dt::Real;
        rate::Real = Inf,
        mode::Symbol = :marginal,
        B0_arr::Union{Nothing, AbstractArray{<:Real, 3}} = nothing
    )
    return _isotropize_cgl_nd!(fields, dt, rate, mode, B0_arr, Val(1))
end

function isotropize_cgl_pressure!(
        fields::HybridFields2D,
        dt::Real;
        rate::Real = Inf,
        mode::Symbol = :marginal,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing
    )
    return _isotropize_cgl_nd!(fields, dt, rate, mode, (B0x, B0y, B0z), Val(2))
end

function isotropize_cgl_pressure!(
        fields::HybridFields3D,
        dt::Real;
        rate::Real = Inf,
        mode::Symbol = :marginal,
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing
    )
    return _isotropize_cgl_nd!(fields, dt, rate, mode, (B0x, B0y, B0z), Val(3))
end

"""
    advance_electron_pressure_cgl!(fields, basis, grid, dt; n_sub=2, n_floor=1e-4, periodic=true,
                                   isotropization_rate=0.0, isotropization_mode=:marginal, ..., work=nothing)

Advance the CGL electron pressures `(Pe_par, Pe_perp)` over `dt` using `n_sub` SSP-RK2
advection substeps of the Chew–Goldberger–Low adiabatic invariants, optionally followed by
energy-conserving firehose/mirror isotropization ([`isotropize_cgl_pressure!`](@ref)) when
`isotropization_rate > 0`. Reuses `work` buffers when supplied.
"""
function advance_electron_pressure_cgl!(
        fields::HybridFields1D,
        basis::GLLBasis,
        grid,
        dt::Real;
        n_sub::Int = 2,
        n_floor::Real = 1.0e-4,
        periodic = true,
        B0_arr::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
        isotropization_rate::Real = 0.0,
        isotropization_mode::Symbol = :marginal,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    _advance_cgl_nd!(fields, basis, grid, dt, n_sub, n_floor, _norm_periodic(periodic, Val(1)), B0_arr, work, Val(1))
    isotropization_rate > 0.0 && isotropize_cgl_pressure!(
        fields, dt; rate = isotropization_rate, mode = isotropization_mode, B0_arr = B0_arr
    )
    return nothing
end

function advance_electron_pressure_cgl!(
        fields::HybridFields2D,
        basis::GLLBasis,
        grid,
        dt::Real;
        n_sub::Int = 2,
        n_floor::Real = 1.0e-4,
        periodic = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        isotropization_rate::Real = 0.0,
        isotropization_mode::Symbol = :marginal,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    _advance_cgl_nd!(fields, basis, grid, dt, n_sub, n_floor, _norm_periodic(periodic, Val(2)), (B0x, B0y, B0z), work, Val(2))
    isotropization_rate > 0.0 && isotropize_cgl_pressure!(
        fields, dt; rate = isotropization_rate, mode = isotropization_mode, B0x = B0x, B0y = B0y, B0z = B0z
    )
    return nothing
end

function advance_electron_pressure_cgl!(
        fields::HybridFields3D,
        basis::GLLBasis,
        grid,
        dt::Real;
        n_sub::Int = 2,
        n_floor::Real = 1.0e-4,
        periodic = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        isotropization_rate::Real = 0.0,
        isotropization_mode::Symbol = :marginal,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    _advance_cgl_nd!(fields, basis, grid, dt, n_sub, n_floor, _norm_periodic(periodic, Val(3)), (B0x, B0y, B0z), work, Val(3))
    isotropization_rate > 0.0 && isotropize_cgl_pressure!(
        fields, dt; rate = isotropization_rate, mode = isotropization_mode, B0x = B0x, B0y = B0y, B0z = B0z
    )
    return nothing
end

# ==============================================================================
# Dynamic Scalar Electron Pressure Evolution (:pe)
#   ∂Pe/∂t + u_e · ∇Pe + γ_e Pe (∇·u_e) = (γ_e - 1) η |J|²
# ==============================================================================

function _pe_euler_nd!(Pout, P, dP, ue, div_ue, Q_ohm, basis, grid, dt, gamma_e, periodic, ::Val{1})
    spatial_derivative_gll!(dP, P, basis, grid.dx_inv; periodic = _axis_periodic(periodic, Val(1)))
    ue1 = ue[1]
    @muladd @_fast_bcast!(Pout, Pout = P + dt * (-ue1 * dP - gamma_e * P * div_ue + Q_ohm))
    return nothing
end

function _pe_euler_nd!(Pout, P, dP, ue, div_ue, Q_ohm, basis, grid, dt, gamma_e, periodic, ::Val{2})
    ue1, ue2 = ue[1], ue[2]
    spatial_derivative_gll_2d_x!(dP, P, basis, grid.dx_inv; periodic = _axis_periodic(periodic, Val(1)))
    @muladd @_fast_bcast!(Pout, Pout = P + dt * (-ue1 * dP - gamma_e * P * div_ue + Q_ohm))
    spatial_derivative_gll_2d_y!(dP, P, basis, grid.dy_inv; periodic = _axis_periodic(periodic, Val(2)))
    @muladd @_fast_bcast!(Pout, Pout = Pout - dt * ue2 * dP)
    return nothing
end

function _pe_euler_nd!(Pout, P, dP, ue, div_ue, Q_ohm, basis, grid, dt, gamma_e, periodic, ::Val{3})
    ue1, ue2, ue3 = ue[1], ue[2], ue[3]
    spatial_derivative_gll_3d_x!(dP, P, basis, grid.dx_inv; periodic = _axis_periodic(periodic, Val(1)))
    @muladd @_fast_bcast!(Pout, Pout = P + dt * (-ue1 * dP - gamma_e * P * div_ue + Q_ohm))
    spatial_derivative_gll_3d_y!(dP, P, basis, grid.dy_inv; periodic = _axis_periodic(periodic, Val(2)))
    @muladd @_fast_bcast!(Pout, Pout = Pout - dt * ue2 * dP)
    spatial_derivative_gll_3d_z!(dP, P, basis, grid.dz_inv; periodic = _axis_periodic(periodic, Val(3)))
    @muladd @_fast_bcast!(Pout, Pout = Pout - dt * ue3 * dP)
    return nothing
end

function _advance_pe_nd!(
        fields::HybridFields{ND},
        basis::GLLBasis,
        grid,
        dt::Real,
        gamma_e::Real,
        eta::Real,
        n_sub::Int,
        n_floor::Real,
        periodic::NTuple{ND, Bool},
        work::Union{Nothing, StepWorkspace},
        nd::Val{ND}
    ) where {ND}
    Pe = fields.Pe
    FT = eltype(Pe)
    zFT = zero(FT)
    dt_sub = FT(dt) / FT(n_sub)
    ge = FT(gamma_e)
    ohm_coef = FT((gamma_e - 1) * eta)
    floor = FT(n_floor)

    ref = ND == 1 ? fields.By : fields.Bx
    if work === nothing
        P0 = similar(Pe); P1 = similar(Pe); dP = similar(Pe)
        div_ue = similar(Pe); Q_ohm = similar(Pe)
        uex = similar(Pe); uey = similar(Pe); uez = similar(Pe)
        d1 = similar(ref); d2 = similar(ref)
        d3 = ND >= 2 ? similar(ref) : ref
        d4 = ND >= 2 ? similar(ref) : ref
        d5 = ND == 3 ? similar(ref) : ref
        d6 = ND == 3 ? similar(ref) : ref
    else
        # `_hs_pe!` runs outside Faraday subcycling so B_sub/dRHS/d_dx..d_extra are free.
        P0, P1, dP, div_ue = work.B_sub
        Q_ohm, uex, uey, uez = work.dRHS
        d1 = work.d_dx
        d2 = work.d_dy
        d3 = ND >= 2 ? work.d_dz : ref
        d4 = ND >= 2 ? work.d_extra[1] : ref
        d5 = ND == 3 ? work.d_extra[2] : ref
        d6 = ND == 3 ? work.d_extra[3] : ref
    end

    _f_n = fields.n
    _f_ux = fields.ux; _f_uy = fields.uy; _f_uz = fields.uz

    # Compute J = ∇×B, u_e = u_i - J/n, Q_ohm = (γ_e - 1) η |J|², and ∇·u_e once
    # (ion moments and B are frozen during Φ_P).
    if ND == 1
        px = _axis_periodic(periodic, Val(1))
        spatial_derivative_gll!(d1, fields.By, basis, grid.dx_inv; periodic = px)
        spatial_derivative_gll!(d2, fields.Bz, basis, grid.dx_inv; periodic = px)
        let _f_n = _f_n, _f_ux = _f_ux, _f_uy = _f_uy, _f_uz = _f_uz,
                d1 = d1, d2 = d2, uex = uex, uey = uey, uez = uez, Q_ohm = Q_ohm
            foreach_linear!(ref) do i
                local inv_n, jy, jz
                inv_n = inv(max(_f_n[i], floor))
                jy = -d2[i]
                jz = d1[i]
                uex[i] = _f_ux[i]
                uey[i] = _f_uy[i] - jy * inv_n
                uez[i] = _f_uz[i] - jz * inv_n
                Q_ohm[i] = ohm_coef * (jy * jy + jz * jz)
            end
        end
        spatial_derivative_gll!(div_ue, uex, basis, grid.dx_inv; periodic = px)
    elseif ND == 2
        px = _axis_periodic(periodic, Val(1))
        py = _axis_periodic(periodic, Val(2))
        spatial_derivative_gll_2d_x!(d1, fields.By, basis, grid.dx_inv; periodic = px)
        spatial_derivative_gll_2d_y!(d2, fields.Bx, basis, grid.dy_inv; periodic = py)
        spatial_derivative_gll_2d_x!(d3, fields.Bz, basis, grid.dx_inv; periodic = px)
        spatial_derivative_gll_2d_y!(d4, fields.Bz, basis, grid.dy_inv; periodic = py)
        let _f_n = _f_n, _f_ux = _f_ux, _f_uy = _f_uy, _f_uz = _f_uz,
                d1 = d1, d2 = d2, d3 = d3, d4 = d4,
                uex = uex, uey = uey, uez = uez, Q_ohm = Q_ohm
            foreach_linear!(ref) do i
                local inv_n, jx, jy, jz
                inv_n = inv(max(_f_n[i], floor))
                jx = d4[i]
                jy = -d3[i]
                jz = d1[i] - d2[i]
                uex[i] = _f_ux[i] - jx * inv_n
                uey[i] = _f_uy[i] - jy * inv_n
                uez[i] = _f_uz[i] - jz * inv_n
                Q_ohm[i] = ohm_coef * (jx * jx + jy * jy + jz * jz)
            end
        end
        spatial_derivative_gll_2d_x!(div_ue, uex, basis, grid.dx_inv; periodic = px)
        spatial_derivative_gll_2d_y!(d1, uey, basis, grid.dy_inv; periodic = py)
        @_fast_bcast!(div_ue, div_ue = div_ue + d1)
    else
        px = _axis_periodic(periodic, Val(1))
        py = _axis_periodic(periodic, Val(2))
        pz = _axis_periodic(periodic, Val(3))
        spatial_derivative_gll_3d_x!(d1, fields.By, basis, grid.dx_inv; periodic = px)
        spatial_derivative_gll_3d_y!(d2, fields.Bx, basis, grid.dy_inv; periodic = py)
        spatial_derivative_gll_3d_z!(d3, fields.Bx, basis, grid.dz_inv; periodic = pz)
        spatial_derivative_gll_3d_x!(d4, fields.Bz, basis, grid.dx_inv; periodic = px)
        spatial_derivative_gll_3d_y!(d5, fields.Bz, basis, grid.dy_inv; periodic = py)
        spatial_derivative_gll_3d_z!(d6, fields.By, basis, grid.dz_inv; periodic = pz)
        let _f_n = _f_n, _f_ux = _f_ux, _f_uy = _f_uy, _f_uz = _f_uz,
                d1 = d1, d2 = d2, d3 = d3, d4 = d4, d5 = d5, d6 = d6,
                uex = uex, uey = uey, uez = uez, Q_ohm = Q_ohm
            foreach_linear!(ref) do i
                local inv_n, jx, jy, jz
                inv_n = inv(max(_f_n[i], floor))
                jx = d5[i] - d6[i]
                jy = d3[i] - d4[i]
                jz = d1[i] - d2[i]
                uex[i] = _f_ux[i] - jx * inv_n
                uey[i] = _f_uy[i] - jy * inv_n
                uez[i] = _f_uz[i] - jz * inv_n
                Q_ohm[i] = ohm_coef * (jx * jx + jy * jy + jz * jz)
            end
        end
        spatial_derivative_gll_3d_x!(div_ue, uex, basis, grid.dx_inv; periodic = px)
        spatial_derivative_gll_3d_y!(d1, uey, basis, grid.dy_inv; periodic = py)
        spatial_derivative_gll_3d_z!(d2, uez, basis, grid.dz_inv; periodic = pz)
        @_fast_bcast!(div_ue, div_ue = div_ue + d1 + d2)
    end

    ue = (uex, uey, uez)
    half = FT(0.5)
    for _ in 1:n_sub
        copyto!(P0, Pe)
        _pe_euler_nd!(P1, P0, dP, ue, div_ue, Q_ohm, basis, grid, dt_sub, ge, periodic, nd)
        @_fast_bcast!(P1, P1 = max(P1, zFT))
        _pe_euler_nd!(Pe, P1, dP, ue, div_ue, Q_ohm, basis, grid, dt_sub, ge, periodic, nd)
        @muladd @_fast_bcast!(Pe, Pe = max(half * P0 + half * Pe, zFT))
    end
    return nothing
end

"""
    advance_electron_pressure_pe!(fields, basis, grid, dt; gamma_e=5/3, eta=0.0, n_sub=2,
                                  n_floor=1e-4, periodic=true, work=nothing)

Advance the scalar electron pressure `fields.Pe` over `dt` using `n_sub` SSP-RK2 (Heun)
substeps of the fluid-electron pressure equation:

```math
\\frac{\\partial P_e}{\\partial t} + \\mathbf{u}_e\\cdot\\nabla P_e
  + \\gamma_e P_e (\\nabla\\cdot\\mathbf{u}_e) = (\\gamma_e - 1)\\,\\eta\\,|\\mathbf{J}|^2,
```

with ``\\mathbf{u}_e = \\mathbf{u}_i - \\mathbf{J}/n``. Reuses `work` buffers with zero heap
allocation when supplied and runs on both host and device arrays.
"""
function advance_electron_pressure_pe!(
        fields::HybridFields1D,
        basis::GLLBasis,
        grid,
        dt::Real;
        gamma_e::Real = 5 / 3,
        eta::Real = 0.0,
        n_sub::Int = 2,
        n_floor::Real = 1.0e-4,
        periodic = true,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    return _advance_pe_nd!(fields, basis, grid, dt, gamma_e, eta, n_sub, n_floor, _norm_periodic(periodic, Val(1)), work, Val(1))
end

function advance_electron_pressure_pe!(
        fields::HybridFields2D,
        basis::GLLBasis,
        grid,
        dt::Real;
        gamma_e::Real = 5 / 3,
        eta::Real = 0.0,
        n_sub::Int = 2,
        n_floor::Real = 1.0e-4,
        periodic = true,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    return _advance_pe_nd!(fields, basis, grid, dt, gamma_e, eta, n_sub, n_floor, _norm_periodic(periodic, Val(2)), work, Val(2))
end

function advance_electron_pressure_pe!(
        fields::HybridFields3D,
        basis::GLLBasis,
        grid,
        dt::Real;
        gamma_e::Real = 5 / 3,
        eta::Real = 0.0,
        n_sub::Int = 2,
        n_floor::Real = 1.0e-4,
        periodic = true,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    return _advance_pe_nd!(fields, basis, grid, dt, gamma_e, eta, n_sub, n_floor, _norm_periodic(periodic, Val(3)), work, Val(3))
end

end # module
