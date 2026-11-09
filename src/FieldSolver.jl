module FieldSolver

using KernelAbstractions
using ..BasisGLL
using ..Grids
using ..Workspace: StepWorkspace, validate_electron_model, inertia_workspace!,
    refresh_adiabatic_pressure!
using ..FieldKernels: sbp_derivative_device!, ohm_device_1d!, ohm_device_nd!, require_host_closure,
    subcycle_device!, foreach_node!
using ..KernelsVlasovCPU: _use_native_cpu

export solve_fields_subcycled!, compute_ohm_electric_field!, cgl_pressure_divergence_1d!,
    spatial_derivative_gll!, faraday_rhs!,
    solve_poisson_1d!

"""
    spatial_derivative_gll!(dU, U, basis, dx_inv; periodic=true)

Compute the 1D DG-GLL spatial derivative dU/dx of an array `U` of size `(4, Nx)`.
Uses strong DG-GLL form with central interface flux.
"""
function spatial_derivative_gll!(
        dU::AbstractMatrix{FT},
        U::AbstractMatrix{FT},
        basis::GLLBasis,
        dx_inv::Real;
        periodic::Bool = true
    ) where {FT}
    Nx = size(U, 2)
    P = length(basis.ξ)
    D = basis.D
    w_inv = basis.w_inv
    factor = FT(2 * dx_inv)
    if !_use_native_cpu(dU, U)
        sbp_derivative_device!(dU, U, basis, factor, periodic, Val(1), Val(1))
        return nothing
    end

    for ix in 1:Nx
        # Neighbor cell indices
        ix_p = ix < Nx ? ix + 1 : (periodic ? 1 : 0)
        ix_m = ix > 1 ? ix - 1 : (periodic ? Nx : 0)

        # Traces at right face (α = P)
        u_4 = U[P, ix]
        u_R_ext = ix_p > 0 ? U[1, ix_p] : u_4
        # Central flux jump
        flux_jump_R = FT(0.5) * (u_R_ext - u_4)

        # Traces at left face (α = 1)
        u_1 = U[1, ix]
        u_L_ext = ix_m > 0 ? U[P, ix_m] : u_1
        # Central flux jump
        flux_jump_L = FT(0.5) * (u_L_ext - u_1)

        for α in 1:P
            # Volume derivative
            vol = zero(FT)
            for m in 1:P
                vol += D[α, m] * U[m, ix]
            end

            # Boundary SAT penalties
            sat = zero(FT)
            if α == P
                sat += flux_jump_R * w_inv[P]
            elseif α == 1
                sat -= flux_jump_L * w_inv[1]
            end

            dU[α, ix] = factor * (vol + sat)
        end
    end
    return nothing
end

"""
    cgl_pressure_divergence_1d!(Ppx, Ppy, Ppz, fields, basis, dx_inv; B0_arr=nothing, periodic=true, work=nothing)

Discretise `∇·P_e` for the double-adiabatic (CGL) electron pressure tensor

```math
P_e = P_e\\perp I + (P_e\\parallel - P_e\\perp) b\\otimes b, \\qquad b = B/|B|
```

using the existing SBP derivative operators.  The three outputs are the Cartesian components
of `∇·P_e`; `b·(∇·P_e) = ∂_s P_∥ - (P_∥ - P_⊥) b·∇ln B` holds for the continuum expansion
and is verified by `test/test_electron_closure.jl`.
"""
function cgl_pressure_divergence_1d!(
        Ppx, Ppy, Ppz,
        fields::HybridFields1D,
        basis::GLLBasis,
        dx_inv::Real;
        B0_arr::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
        periodic::Bool = true,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    P = length(basis.ξ)
    Nx = size(fields.By, 2)
    Ppar, Pperp = fields.Pe_par, fields.Pe_perp
    Ppar === nothing && throw(ArgumentError(
        "electron_model = :cgl requires fields.Pe_par/Pe_perp; allocate the grid with electron_model = :cgl"
    ))
    if work === nothing
        dPperp = similar(fields.By)
        D = similar(fields.By)
        dD = similar(fields.By)
        dbx = similar(fields.By)
        dby = similar(fields.By)
        dbz = similar(fields.By)
    else
        dPperp = work.d_dx
        D = work.d_dy
        dD = work.d_dz
        dbx = work.d_extra[1]
        dby = work.d_extra[2]
        dbz = work.d_extra[3]
    end

    # Store b in the outputs (scratch) and the pressure anisotropy in D.
    _f_Bx = fields.Bx
    _f_By = fields.By
    _f_Bz = fields.Bz
    let B0_arr = B0_arr, D = D, Ppar = Ppar, Pperp = Pperp, Ppx = Ppx, Ppy = Ppy, Ppz = Ppz, _f_By = _f_By, _f_Bz = _f_Bz
        foreach_node!(fields.By) do α, ix
            local b0x, b0y, b0z, bx, by, bz, Bmag, invB
            b0x = B0_arr === nothing ? zero(eltype(_f_By)) : eltype(_f_By)(B0_arr[α, ix, 1])
            b0y = B0_arr === nothing ? zero(eltype(_f_By)) : eltype(_f_By)(B0_arr[α, ix, 2])
            b0z = B0_arr === nothing ? zero(eltype(_f_By)) : eltype(_f_By)(B0_arr[α, ix, 3])
            bx = _f_Bx + b0x
            by = _f_By[α, ix] + b0y
            bz = _f_Bz[α, ix] + b0z
            Bmag = sqrt(bx * bx + by * by + bz * bz)
            invB = inv(max(Bmag, floatmin(eltype(_f_By))))
            Ppx[α, ix] = bx * invB
            Ppy[α, ix] = by * invB
            Ppz[α, ix] = bz * invB
            D[α, ix] = Ppar[α, ix] - Pperp[α, ix]
        end
    end

    spatial_derivative_gll!(dPperp, Pperp, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(dD, D, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(dbx, Ppx, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(dby, Ppy, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(dbz, Ppz, basis, dx_inv; periodic = periodic)

    let D = D, Ppx = Ppx, Ppy = Ppy, Ppz = Ppz, dD = dD, dPperp = dPperp, dbx = dbx, dby = dby, dbz = dbz
        foreach_node!(fields.By) do α, ix
            local bx, by, bz, Dv, divb, bsD
            bx = Ppx[α, ix]
            by = Ppy[α, ix]
            bz = Ppz[α, ix]
            Dv = D[α, ix]
            divb = dbx[α, ix]                    # variation along x only
            bsD = bx * dD[α, ix]
            Ppx[α, ix] = dPperp[α, ix] + bx * bsD + Dv * (divb * bx + bx * dbx[α, ix])
            Ppy[α, ix] = by * bsD + Dv * (divb * by + bx * dby[α, ix])
            Ppz[α, ix] = bz * bsD + Dv * (divb * bz + bx * dbz[α, ix])
        end
    end
    return nothing
end

"""
    fill_current_density_1d!(Jx, Jy, Jz, Bx, By, Bz, basis, dx_inv; periodic=true)

Compute `J = ∇×B` from explicit field arrays for a 1D configuration (`Bx` is the constant
background component, so `Jx = 0`).
"""
function fill_current_density_1d!(
        Jx, Jy, Jz, Bx::Real, By, Bz,
        basis::GLLBasis, dx_inv::Real;
        periodic::Bool = true
    )
    fill!(Jx, zero(eltype(Jx)))
    spatial_derivative_gll!(Jy, Bz, basis, dx_inv; periodic = periodic)
    @. Jy = -Jy
    spatial_derivative_gll!(Jz, By, basis, dx_inv; periodic = periodic)
    return nothing
end

"""
    compute_ohm_electric_field!(fields, basis, dx_inv; Te=0.0, eta=0.0, n_floor=1e-4, periodic=true)

Compute electric field E = (Ex, Ey, Ez) from Generalized Ohm's Law:
E = -u_i × B + (J × B) / n - ∇Pe / n + η J

`electron_model` selects the electron pressure closure:
- `:isothermal` (default) uses `Pe = n Te`, i.e. `-Te ∇n / n`;
- `:pe` differentiates the `fields.Pe` array directly;
- `:cgl` uses the double-adiabatic tensor `(Pe_par, Pe_perp)`;
- `:inertial` adds the electron-inertia correction `(m_e/n) ∂_t J` on top of the
  isothermal pressure, with `∂_t J` discretised across the Faraday sub-steps
  (`dt_sub`/`J_prev`).  The advective contribution `-m_e u_e·∇u_e` is quadratic in the
  perturbation and is not retained in this sub-cycled formulation.
"""
function compute_ohm_electric_field!(
        fields::HybridFields1D{FTF},
        basis::GLLBasis,
        dx_inv::Real;
        Te::Real = 0.0,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0_arr::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
        electron_model::Symbol = :isothermal,
        gamma_e::Real = 5 / 3,
        electron_mass::Real = 0.0,
        dt_sub::Real = 0.0,
        J_prev::Union{Nothing, Tuple} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        u_bulk = nothing
    ) where {FTF}
    validate_electron_model(electron_model)
    electron_model === :inertial && !(electron_mass > 0.0) && throw(ArgumentError(
        "electron_model = :inertial requires electron_mass > 0"
    ))
    Nx = size(fields.By, 2)
    cgl = electron_model === :cgl
    inertial = electron_model === :inertial && electron_mass > 0.0 && dt_sub > 0.0 && J_prev !== nothing
    if work === nothing || cgl
        dBy_dx = similar(fields.By)
        dBz_dx = similar(fields.Bz)
        dn_dx = similar(fields.n)
    else
        dBy_dx = work.d_dx
        dBz_dx = work.d_dy
        dn_dx = work.d_dz
    end

    # Current density: J = ∇ × B1 = (0, -∂Bz/∂x, ∂By/∂x)
    spatial_derivative_gll!(dBy_dx, fields.By, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(dBz_dx, fields.Bz, basis, dx_inv; periodic = periodic)
    if electron_model === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
        spatial_derivative_gll!(dn_dx, fields.Pe, basis, dx_inv; periodic = periodic)
    elseif electron_model === :isothermal || electron_model === :inertial
        if Te > 0.0
            spatial_derivative_gll!(dn_dx, fields.n, basis, dx_inv; periodic = periodic)
        end
    elseif electron_model === :pe
        spatial_derivative_gll!(dn_dx, fields.Pe, basis, dx_inv; periodic = periodic)
    end

    P = length(basis.ξ)
    floor_val = FTF(n_floor)
    Te_val = FTF(Te)
    eta_val = FTF(eta)

    # The CGL divergence borrows the shared derivative slots, so it is evaluated after
    # the current density and into its own outputs.
    pdiv = cgl ? (similar(fields.n), similar(fields.n), similar(fields.n)) : nothing
    if cgl
        cgl_pressure_divergence_1d!(
            pdiv[1], pdiv[2], pdiv[3], fields, basis, dx_inv;
            B0_arr = B0_arr, periodic = periodic, work = work
        )
    end

    # Motional term: the mass-density-weighted bulk velocity when supplied (multi-species
    # runs), otherwise the single-fluid ion velocity stored in `fields`.
    ubx = u_bulk === nothing ? fields.ux : u_bulk[1]
    uby = u_bulk === nothing ? fields.uy : u_bulk[2]
    ubz = u_bulk === nothing ? fields.uz : u_bulk[3]

    if !_use_native_cpu(fields.Ex, fields.n) && !(cgl || inertial)
        # Device arrays, isothermal/:pe: a dedicated kernel with the same expressions as
        # the loop below.  :cgl and :inertial run the loop itself through `foreach_node!`.
        ohm_device_1d!(
            fields, (ubx, uby, ubz), dBy_dx, dBz_dx, dn_dx, B0_arr,
            floor_val, Te_val, eta_val, electron_model === :pe || electron_model === :adiabatic
        )
        return nothing
    end

    # Closure-captured flag: a Symbol cannot be passed to a device kernel.
    pe_model = electron_model === :pe || electron_model === :adiabatic
    _f_Bx = fields.Bx
    _f_By = fields.By
    _f_Bz = fields.Bz
    _f_Ex = fields.Ex
    _f_Ey = fields.Ey
    _f_Ez = fields.Ez
    _f_n = fields.n
    # Optional arrays enter the closure as concrete arrays (`fields.n` stands in when
    # absent, never read); indexing a `nothing` would not compile for the GPU.
    _Jp = J_prev === nothing ? (fields.n, fields.n, fields.n) : J_prev
    _pd = pdiv === nothing ? (fields.n, fields.n, fields.n) : pdiv
    let B0_arr = B0_arr, _Jp = _Jp, _f_By = _f_By, _f_Bz = _f_Bz, _f_Ex = _f_Ex, _f_Ey = _f_Ey, _f_Ez = _f_Ez, _f_n = _f_n, dBy_dx = dBy_dx, dBz_dx = dBz_dx, dn_dx = dn_dx, _pd = _pd, ubx = ubx, uby = uby, ubz = ubz
        foreach_node!(fields.By) do α, ix
            local n_safe, inv_n, ux, uy, uz, b0x_val, b0y_val, b0z_val, Bx, by, bz, jy, jz, e_in_x, e_in_y, e_in_z, m_e, dtv, vxB_x, vxB_y, vxB_z, hall_x, hall_y, hall_z, pe_x, pe_y, pe_z, res_y, res_z
            n_safe = max(_f_n[α, ix], floor_val)
            inv_n = inv(n_safe)

            ux = ubx[α, ix]
            uy = uby[α, ix]
            uz = ubz[α, ix]

            b0x_val = B0_arr === nothing ? zero(FTF) : FTF(B0_arr[α, ix, 1])
            b0y_val = B0_arr === nothing ? zero(FTF) : FTF(B0_arr[α, ix, 2])
            b0z_val = B0_arr === nothing ? zero(FTF) : FTF(B0_arr[α, ix, 3])

            Bx = _f_Bx + b0x_val
            by = _f_By[α, ix] + b0y_val
            bz = _f_Bz[α, ix] + b0z_val

            # J = (0, -dBz/dx, dBy/dx)
            jy = -dBz_dx[α, ix]
            jz = dBy_dx[α, ix]

            # Electron inertia: E += (m_e / n) ∂_t J, with a backward difference over the
            # current Faraday sub-step.  The buffer is advanced node by node.
            e_in_x = zero(FTF)
            e_in_y = zero(FTF)
            e_in_z = zero(FTF)
            if inertial
                m_e = FTF(electron_mass)
                dtv = FTF(dt_sub)
                e_in_y = m_e * inv_n * (jy - _Jp[2][α, ix]) / dtv
                e_in_z = m_e * inv_n * (jz - _Jp[3][α, ix]) / dtv
                _Jp[2][α, ix] = jy
                _Jp[3][α, ix] = jz
            end

            # -u_i × B_tot
            vxB_x = -(uy * bz - uz * by)
            vxB_y = -(uz * Bx - ux * bz)
            vxB_z = -(ux * by - uy * Bx)

            # Hall term: (J × B_tot) / n
            hall_x = (jy * bz - jz * by) * inv_n
            hall_y = (jz * Bx) * inv_n
            hall_z = (-jy * Bx) * inv_n

            # Electron pressure: - ∇Pe / n = - Te (∇n / n)
            if cgl
                pe_x = -_pd[1][α, ix] * inv_n
                pe_y = -_pd[2][α, ix] * inv_n
                pe_z = -_pd[3][α, ix] * inv_n
            elseif pe_model
                pe_x = -dn_dx[α, ix] * inv_n
                pe_y = zero(FTF)
                pe_z = zero(FTF)
            else
                pe_x = Te_val > 0.0 ? -Te_val * dn_dx[α, ix] * inv_n : zero(FTF)
                pe_y = zero(FTF)
                pe_z = zero(FTF)
            end

            # Resistivity: η J
            res_y = eta_val * jy
            res_z = eta_val * jz

            _f_Ex[α, ix] = vxB_x + hall_x + pe_x + e_in_x
            _f_Ey[α, ix] = vxB_y + hall_y + res_y + pe_y + e_in_y
            _f_Ez[α, ix] = vxB_z + hall_z + res_z + pe_z + e_in_z
        end
    end

    return nothing
end

"""
    faraday_rhs!(dBy, dBz, Ez, Ey, basis, dx_inv; periodic=true)

Evaluate Faraday's law RHS:
∂By/∂t = ∂Ez/∂x
∂Bz/∂t = -∂Ey/∂x
"""
function faraday_rhs!(
        dBy::AbstractMatrix{FTF},
        dBz::AbstractMatrix{FTF},
        Ez::AbstractMatrix{FTF},
        Ey::AbstractMatrix{FTF},
        basis::GLLBasis,
        dx_inv::Real;
        periodic::Bool = true
    ) where {FTF}
    spatial_derivative_gll!(dBy, Ez, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(dBz, Ey, basis, dx_inv; periodic = periodic)
    dBz .= .-dBz
    return nothing
end

function _w_dot_1d(u::AbstractMatrix{FTF}, v::AbstractMatrix{FTF}, w) where {FTF}
    s = zero(FTF)
    @inbounds for ix in axes(u, 2), α in axes(u, 1)
        s += FTF(w[α]) * u[α, ix] * v[α, ix]
    end
    return s
end

"""
    _solve_inertial_helmholtz_1d!(dBy, dBz, fields, basis, dx_inv, electron_mass, n_floor; periodic=true)

Solve the 1D electron-inertia Helmholtz system
    (I - D_x (m_e / n) D_x) dB_⊥ = RHS_0
using W-inner-product Conjugate Gradient (where `W D_x` is skew-symmetric so the
operator is strictly symmetric positive-definite), and update `fields.Ey`,
`fields.Ez` with the inertial contribution `+(m_e / n) ∂_t J`.
"""
function _solve_inertial_helmholtz_1d!(
        dBy::AbstractMatrix{FTF},
        dBz::AbstractMatrix{FTF},
        fields::HybridFields1D{FTF},
        basis::GLLBasis,
        dx_inv::Real,
        electron_mass::Real,
        n_floor::Real;
        periodic::Bool = true
    ) where {FTF}
    me = FTF(electron_mass)
    nf = FTF(n_floor)
    coef = similar(dBy)
    @inbounds for i in eachindex(coef)
        coef[i] = me / max(fields.n[i], nf)
    end
    tmp1 = similar(dBy)
    tmp2 = similar(dBy)
    r = similar(dBy)
    p = similar(dBy)
    Ap = similar(dBy)
    w = basis.w

    function apply_A!(out, u)
        spatial_derivative_gll!(tmp1, u, basis, dx_inv; periodic = periodic)
        @inbounds for i in eachindex(tmp1)
            tmp1[i] *= coef[i]
        end
        spatial_derivative_gll!(tmp2, tmp1, basis, dx_inv; periodic = periodic)
        @inbounds for i in eachindex(out)
            out[i] = u[i] - tmp2[i]
        end
        return nothing
    end

    for rhs_sol in (dBy, dBz)
        # Initial guess u = rhs_sol
        apply_A!(Ap, rhs_sol)
        @. r = rhs_sol - Ap
        copyto!(p, r)
        rsold = _w_dot_1d(r, r, w)
        for _ in 1:64
            rsold <= FTF(1.0e-26) && break
            apply_A!(Ap, p)
            pAp = _w_dot_1d(p, Ap, w)
            pAp <= zero(FTF) && break
            alpha = rsold / pAp
            @. rhs_sol = rhs_sol + alpha * p
            @. r = r - alpha * Ap
            rsnew = _w_dot_1d(r, r, w)
            rsnew <= FTF(1.0e-26) && break
            @. p = r + (rsnew / rsold) * p
            rsold = rsnew
        end
    end

    # Update E_y, E_z with +(m_e / n) ∂_t J where ∂_t J_y = -D_x dBz, ∂_t J_z = +D_x dBy
    spatial_derivative_gll!(tmp1, dBz, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(tmp2, dBy, basis, dx_inv; periodic = periodic)
    @inbounds for i in eachindex(fields.Ey)
        fields.Ey[i] -= coef[i] * tmp1[i]
        fields.Ez[i] += coef[i] * tmp2[i]
    end
    return nothing
end

"""
    solve_fields_subcycled!(fields, basis, dx_inv, dt_macro; n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0_arr=nothing)

Subcycle Faraday's and Generalized Ohm's laws over macro step `dt_macro` using SSP-RK3 with `n_sub` steps.
Ion moments (n, u) remain frozen during the subcycling.
"""
function solve_fields_subcycled!(
        fields::HybridFields1D{FTF},
        basis::GLLBasis,
        dx_inv::Real,
        dt_macro::Real;
        n_sub::Int = 5,
        Te::Real = 0.0,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0_arr::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
        electron_model::Symbol = :isothermal,
        gamma_e::Real = 5 / 3,
        electron_mass::Real = 0.0,
        work::Union{Nothing, StepWorkspace} = nothing,
        u_bulk = nothing
    ) where {FTF}
    dt_sub = FTF(dt_macro / n_sub)

    if work === nothing
        By0 = similar(fields.By)
        Bz0 = similar(fields.Bz)
        dBy = similar(fields.By)
        dBz = similar(fields.Bz)
    else
        By0 = work.B_sub[2]
        Bz0 = work.B_sub[3]
        dBy = work.dRHS[2]
        dBz = work.dRHS[3]
    end

    if electron_model === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
    end
    if !_use_native_cpu(fields.Ex, fields.By) && electron_model in (:isothermal, :pe, :adiabatic)
        # Device arrays: three fused kernels per SSP-RK3 stage instead of ~10 launches
        # (FieldKernels.subcycle_device!); same arithmetic as the loop below.
        subcycle_device!(
            fields, basis, dx_inv, dt_macro, n_sub,
            (; Te, eta, n_floor, periodic, electron_model, B0_arr, u_bulk),
            (By0, By0, Bz0, By0), (dBy, dBy, dBz, dBy), nothing
        )
        return nothing
    end

    inertial = electron_model === :inertial && electron_mass > 0.0
    J_prev = inertial ?
        (work === nothing ?
            (similar(fields.By), similar(fields.Bz), similar(fields.By)) :
            inertia_workspace!(work, fields)) : nothing
    ohm_model = inertial ? :isothermal : electron_model

    for _ in 1:n_sub
        copyto!(By0, fields.By)
        copyto!(Bz0, fields.Bz)
        if inertial
            fill_current_density_1d!(
                J_prev[1], J_prev[2], J_prev[3], fields.Bx, By0, Bz0, basis, dx_inv;
                periodic = periodic
            )
        end

        # SSP-RK3 Stage 1
        compute_ohm_electric_field!(
            fields, basis, dx_inv;
            Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, B0_arr = B0_arr,
            work = work, electron_model = ohm_model, gamma_e = gamma_e,
            electron_mass = electron_mass, dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
        )
        faraday_rhs!(dBy, dBz, fields.Ez, fields.Ey, basis, dx_inv; periodic = periodic)
        inertial && _solve_inertial_helmholtz_1d!(
            dBy, dBz, fields, basis, dx_inv, electron_mass, n_floor; periodic = periodic
        )
        fields.By .= By0 .+ dt_sub .* dBy
        fields.Bz .= Bz0 .+ dt_sub .* dBz

        # SSP-RK3 Stage 2
        compute_ohm_electric_field!(
            fields, basis, dx_inv;
            Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, B0_arr = B0_arr,
            work = work, electron_model = ohm_model, gamma_e = gamma_e,
            electron_mass = electron_mass, dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
        )
        faraday_rhs!(dBy, dBz, fields.Ez, fields.Ey, basis, dx_inv; periodic = periodic)
        inertial && _solve_inertial_helmholtz_1d!(
            dBy, dBz, fields, basis, dx_inv, electron_mass, n_floor; periodic = periodic
        )
        fields.By .= FTF(0.75) .* By0 .+ FTF(0.25) .* (fields.By .+ dt_sub .* dBy)
        fields.Bz .= FTF(0.75) .* Bz0 .+ FTF(0.25) .* (fields.Bz .+ dt_sub .* dBz)

        # SSP-RK3 Stage 3
        compute_ohm_electric_field!(
            fields, basis, dx_inv;
            Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, B0_arr = B0_arr,
            work = work, electron_model = ohm_model, gamma_e = gamma_e,
            electron_mass = electron_mass, dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
        )
        faraday_rhs!(dBy, dBz, fields.Ez, fields.Ey, basis, dx_inv; periodic = periodic)
        inertial && _solve_inertial_helmholtz_1d!(
            dBy, dBz, fields, basis, dx_inv, electron_mass, n_floor; periodic = periodic
        )
        fields.By .= FTF(1 / 3) .* By0 .+ FTF(2 / 3) .* (fields.By .+ dt_sub .* dBy)
        fields.Bz .= FTF(1 / 3) .* Bz0 .+ FTF(2 / 3) .* (fields.Bz .+ dt_sub .* dBz)
    end

    # Update final electric fields after B is updated
    compute_ohm_electric_field!(
        fields, basis, dx_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, B0_arr = B0_arr,
        work = work, electron_model = ohm_model, gamma_e = gamma_e,
        electron_mass = electron_mass, dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
    )
    if inertial
        faraday_rhs!(dBy, dBz, fields.Ez, fields.Ey, basis, dx_inv; periodic = periodic)
        _solve_inertial_helmholtz_1d!(
            dBy, dBz, fields, basis, dx_inv, electron_mass, n_floor; periodic = periodic
        )
    end

    return nothing
end

solve_fields_subcycled!(fields::HybridFields1D, basis::GLLBasis4, grid::PhaseGrid1D3V, dt_macro::Real; kwargs...) =
    solve_fields_subcycled!(fields, basis, grid.dx_inv, dt_macro; kwargs...)

"""
    solve_poisson_1d!(Ex, n, dx, basis; q=-1.0, n0=1.0)

Solve the 1D electrostatic Poisson equation on a periodic DG-GLL grid:
    ∂Ex/∂x = q * (n - n0)
with zero net mean field condition ∫ Ex dx = 0.
Uses exact polynomial antiderivative integration on GLL nodes (the nodal
antiderivative matrix is precomputed for any degree), ensuring C⁰ continuity
and eliminating numerical grid-scale oscillations.
"""
function solve_poisson_1d!(
        Ex::AbstractMatrix{FTF},
        n::AbstractMatrix{FTF},
        dx::Real,
        basis::GLLBasis{P, FTB};
        q::Real = -1.0,
        n0::Real = 1.0
    ) where {FTF, P, FTB}
    Nx = size(n, 2)
    w = basis.w
    M_int = basis.M_int
    half_dx = FTF(0.5 * dx)
    q_val = FTF(q)
    n0_val = FTF(n0)

    # 1. Element integrals of net charge ρ = q * (n - n0)
    total_q = zero(FTF)
    for ix in 1:Nx
        s = zero(FTF)
        for α in 1:P
            s += FTF(w[α]) * (q_val * (n[α, ix] - n0_val))
        end
        total_q += half_dx * s
    end
    mean_corr = total_q / FTF(Nx * dx)

    # 2. Running interface integrals
    I_face = zero(FTF)
    sum_E = zero(FTF)

    for ix in 1:Nx
        # Indefinite integral at nodes within element ix
        for α in 1:P
            local_int = zero(FTF)
            for β in 1:P
                rho_val = q_val * (n[β, ix] - n0_val) - mean_corr
                local_int += FTF(M_int[α, β]) * rho_val
            end
            val = I_face + half_dx * local_int
            Ex[α, ix] = val
            sum_E += FTF(w[α]) * half_dx * val
        end
        # Advance interface accumulator across element ix
        elem_charge = zero(FTF)
        for α in 1:P
            elem_charge += FTF(w[α]) * (q_val * (n[α, ix] - n0_val) - mean_corr)
        end
        I_face += half_dx * elem_charge
    end

    # 3. Remove global mean to guarantee zero net potential drop across periodic domain
    L = FTF(Nx * dx)
    mean_E = sum_E / L
    for ix in 1:Nx, α in 1:P
        Ex[α, ix] -= mean_E
    end
    return nothing
end

end # module FieldSolver
