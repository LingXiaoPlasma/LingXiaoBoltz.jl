module FieldSolver2D

using StaticArrays
using KernelAbstractions
using ..BasisGLL
using ..Grids2D
using ..Workspace: StepWorkspace, validate_electron_model, inertia_workspace!,
    refresh_adiabatic_pressure!
using ..FieldKernels: sbp_derivative_device!, ohm_device_1d!, ohm_device_nd!, require_host_closure,
    subcycle_device!, foreach_node!
using ..KernelsVlasovCPU: _use_native_cpu

export spatial_derivative_gll_2d_x!,
    spatial_derivative_gll_2d_y!,
    fill_current_density_2d!,
    compute_ohm_electric_field_2d!,
    cgl_pressure_divergence_2d!,
    faraday_glm_rhs_2d!,
    solve_fields_subcycled_2d!

"""
    spatial_derivative_gll_2d_x!(du_dx, u, basis, dx_inv; periodic=true)

Compute ∂u/∂x on 2D GLL quadrilateral elements using DG weak formulation with central numerical flux:
du_dx = (2 / Δx) [ Dw_x u + surface_flux_x ]
"""
function spatial_derivative_gll_2d_x!(
        du_dx::AbstractArray{FT, 4},
        u::AbstractArray{FT, 4},
        basis::GLLBasis,
        dx_inv::Real;
        periodic::Bool = true
    ) where {FT}
    Nx, Ny = size(u, 3), size(u, 4)
    P = length(basis.ξ)
    D = basis.D
    w_inv = basis.w_inv
    dx2 = FT(2 * dx_inv)
    if !_use_native_cpu(du_dx, u)
        sbp_derivative_device!(du_dx, u, basis, dx2, periodic, Val(2), Val(1))
        return nothing
    end

    for iy in 1:Ny, ix in 1:Nx, ay in 1:P
        ix_p = ix < Nx ? ix + 1 : (periodic ? 1 : 0)
        ix_m = ix > 1 ? ix - 1 : (periodic ? Nx : 0)

        u_4 = u[P, ay, ix, iy]
        u_R_ext = ix_p > 0 ? u[1, ay, ix_p, iy] : u_4
        flux_jump_R = FT(0.5) * (u_R_ext - u_4)

        u_1 = u[1, ay, ix, iy]
        u_L_ext = ix_m > 0 ? u[P, ay, ix_m, iy] : u_1
        flux_jump_L = FT(0.5) * (u_L_ext - u_1)

        for ax in 1:P
            vol = zero(FT)
            for m in 1:P
                vol += D[ax, m] * u[m, ay, ix, iy]
            end

            sat = zero(FT)
            if ax == P
                sat += flux_jump_R * w_inv[P]
            elseif ax == 1
                sat -= flux_jump_L * w_inv[1]
            end

            du_dx[ax, ay, ix, iy] = dx2 * (vol + sat)
        end
    end
    return nothing
end

"""
    spatial_derivative_gll_2d_y!(du_dy, u, basis, dy_inv; periodic=true)

Compute ∂u/∂y on 2D GLL quadrilateral elements using DG weak formulation with central numerical flux:
du_dy = (2 / Δy) [ D_y u + surface_sat_y ]
"""
function spatial_derivative_gll_2d_y!(
        du_dy::AbstractArray{FT, 4},
        u::AbstractArray{FT, 4},
        basis::GLLBasis,
        dy_inv::Real;
        periodic::Bool = true
    ) where {FT}
    Nx, Ny = size(u, 3), size(u, 4)
    P = length(basis.ξ)
    D = basis.D
    w_inv = basis.w_inv
    dy2 = FT(2 * dy_inv)
    if !_use_native_cpu(du_dy, u)
        sbp_derivative_device!(du_dy, u, basis, dy2, periodic, Val(2), Val(2))
        return nothing
    end

    for iy in 1:Ny, ix in 1:Nx, ax in 1:P
        iy_p = iy < Ny ? iy + 1 : (periodic ? 1 : 0)
        iy_m = iy > 1 ? iy - 1 : (periodic ? Ny : 0)

        u_4 = u[ax, P, ix, iy]
        u_T_ext = iy_p > 0 ? u[ax, 1, ix, iy_p] : u_4
        flux_jump_T = FT(0.5) * (u_T_ext - u_4)

        u_1 = u[ax, 1, ix, iy]
        u_B_ext = iy_m > 0 ? u[ax, P, ix, iy_m] : u_1
        flux_jump_B = FT(0.5) * (u_B_ext - u_1)

        for ay in 1:P
            vol = zero(FT)
            for m in 1:P
                vol += D[ay, m] * u[ax, m, ix, iy]
            end

            sat = zero(FT)
            if ay == P
                sat += flux_jump_T * w_inv[P]
            elseif ay == 1
                sat -= flux_jump_B * w_inv[1]
            end

            du_dy[ax, ay, ix, iy] = dy2 * (vol + sat)
        end
    end
    return nothing
end

"""
    fill_current_density_2d!(Jx, Jy, Jz, Bx, By, Bz, basis, dx_inv, dy_inv; periodic=true, work=nothing)

Compute `J = ∇×B` from explicit field arrays in 2D:
`Jx = ∂y Bz`, `Jy = -∂x Bz`, `Jz = ∂x By - ∂y Bx`.

When `work` is supplied the scratch derivative buffer is taken from the workspace, so the
electron-inertia sub-step performs no allocation.
"""
function fill_current_density_2d!(
        Jx, Jy, Jz, Bx, By, Bz,
        basis::GLLBasis, dx_inv::Real, dy_inv::Real;
        periodic::Bool = true,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    tmp = work === nothing ? similar(Jz) : work.d_extra[4]
    spatial_derivative_gll_2d_y!(Jx, Bz, basis, dy_inv; periodic = periodic)
    spatial_derivative_gll_2d_x!(Jy, Bz, basis, dx_inv; periodic = periodic)
    @. Jy = -Jy
    spatial_derivative_gll_2d_x!(Jz, By, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_2d_y!(tmp, Bx, basis, dy_inv; periodic = periodic)
    @. Jz = Jz - tmp
    return nothing
end

"""
    cgl_pressure_divergence_2d!(Ppx, Ppy, Ppz, fields, basis, dx_inv, dy_inv; B0x=nothing, B0y=nothing, B0z=nothing, periodic=true, work=nothing)

Discretise `∇·P_e` for the CGL pressure tensor in 2D (no z variation).
"""
function cgl_pressure_divergence_2d!(
        Ppx, Ppy, Ppz,
        fields::HybridFields2D,
        basis::GLLBasis,
        dx_inv::Real,
        dy_inv::Real;
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        periodic::Bool = true,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    Ppar, Pperp = fields.Pe_par, fields.Pe_perp
    Ppar === nothing && throw(ArgumentError(
        "electron_model = :cgl requires fields.Pe_par/Pe_perp; allocate the grid with electron_model = :cgl"
    ))
    if work === nothing
        dPperp_x = similar(fields.Bz); dPperp_y = similar(fields.Bz)
        dD_x = similar(fields.Bz); dD_y = similar(fields.Bz)
        dbx_dx = similar(fields.Bz); dbx_dy = similar(fields.Bz)
        dby_dx = similar(fields.Bz); dby_dy = similar(fields.Bz)
        dbz_dx = similar(fields.Bz); dbz_dy = similar(fields.Bz)
        D = similar(fields.Bz)
    else
        dPperp_x = work.d_dx; dPperp_y = work.d_dy
        dD_x = work.d_dz; dD_y = work.d_extra[1]
        dbx_dx = work.d_extra[2]; dbx_dy = work.d_extra[3]
        dby_dx = work.d_extra[4]; dby_dy = work.d_extra[5]
        dbz_dx = work.d_extra[6]; dbz_dy = work.d_extra[7]
        D = work.d_extra[8]
    end

    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    P = length(basis.ξ)

    # b stored in the outputs as scratch; anisotropy in D.
    _f_Bx = fields.Bx
    _f_By = fields.By
    _f_Bz = fields.Bz
    let B0x = B0x, B0y = B0y, B0z = B0z, D = D, Ppar = Ppar, Pperp = Pperp, Ppx = Ppx, Ppy = Ppy, Ppz = Ppz, _f_Bx = _f_Bx, _f_By = _f_By, _f_Bz = _f_Bz
        foreach_node!(fields.Bx) do ax, ay, ix, iy
            local b0x, b0y, b0z, bx, by, bz, invB
            b0x = B0x === nothing ? zero(eltype(_f_Bx)) : eltype(_f_Bx)(B0x[ax, ay, ix, iy])
            b0y = B0y === nothing ? zero(eltype(_f_Bx)) : eltype(_f_Bx)(B0y[ax, ay, ix, iy])
            b0z = B0z === nothing ? zero(eltype(_f_Bx)) : eltype(_f_Bx)(B0z[ax, ay, ix, iy])
            bx = _f_Bx[ax, ay, ix, iy] + b0x
            by = _f_By[ax, ay, ix, iy] + b0y
            bz = _f_Bz[ax, ay, ix, iy] + b0z
            invB = inv(max(sqrt(bx * bx + by * by + bz * bz), floatmin(eltype(_f_Bx))))
            Ppx[ax, ay, ix, iy] = bx * invB
            Ppy[ax, ay, ix, iy] = by * invB
            Ppz[ax, ay, ix, iy] = bz * invB
            D[ax, ay, ix, iy] = Ppar[ax, ay, ix, iy] - Pperp[ax, ay, ix, iy]
        end
    end

    spatial_derivative_gll_2d_x!(dPperp_x, Pperp, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_2d_y!(dPperp_y, Pperp, basis, dy_inv; periodic = periodic)
    spatial_derivative_gll_2d_x!(dD_x, D, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_2d_y!(dD_y, D, basis, dy_inv; periodic = periodic)
    spatial_derivative_gll_2d_x!(dbx_dx, Ppx, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_2d_y!(dbx_dy, Ppx, basis, dy_inv; periodic = periodic)
    spatial_derivative_gll_2d_x!(dby_dx, Ppy, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_2d_y!(dby_dy, Ppy, basis, dy_inv; periodic = periodic)
    spatial_derivative_gll_2d_x!(dbz_dx, Ppz, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_2d_y!(dbz_dy, Ppz, basis, dy_inv; periodic = periodic)

    let D = D, Ppx = Ppx, Ppy = Ppy, Ppz = Ppz, dD_x = dD_x, dD_y = dD_y, dPperp_x = dPperp_x, dPperp_y = dPperp_y, dbx_dx = dbx_dx, dbx_dy = dbx_dy, dby_dx = dby_dx, dby_dy = dby_dy, dbz_dx = dbz_dx, dbz_dy = dbz_dy
        foreach_node!(fields.Bx) do ax, ay, ix, iy
            local bx, by, bz, Dv, divb, bsD, bdbx, bdby, bdbz
            bx = Ppx[ax, ay, ix, iy]
            by = Ppy[ax, ay, ix, iy]
            bz = Ppz[ax, ay, ix, iy]
            Dv = D[ax, ay, ix, iy]
            divb = dbx_dx[ax, ay, ix, iy] + dby_dy[ax, ay, ix, iy]
            bsD = bx * dD_x[ax, ay, ix, iy] + by * dD_y[ax, ay, ix, iy]
            bdbx = bx * dbx_dx[ax, ay, ix, iy] + by * dbx_dy[ax, ay, ix, iy]
            bdby = bx * dby_dx[ax, ay, ix, iy] + by * dby_dy[ax, ay, ix, iy]
            bdbz = bx * dbz_dx[ax, ay, ix, iy] + by * dbz_dy[ax, ay, ix, iy]
            Ppx[ax, ay, ix, iy] = dPperp_x[ax, ay, ix, iy] + bx * bsD + Dv * (divb * bx + bdbx)
            Ppy[ax, ay, ix, iy] = dPperp_y[ax, ay, ix, iy] + by * bsD + Dv * (divb * by + bdby)
            Ppz[ax, ay, ix, iy] = bz * bsD + Dv * (divb * bz + bdbz)
        end
    end
    return nothing
end

"""
    compute_ohm_electric_field_2d!(fields, basis, dx_inv, dy_inv; Te=0.0, eta=0.0, n_floor=1e-4, periodic=true)

Compute 2D Generalized Ohm's Law:
E = - u_i × B + (J × B) / n - ∇P_e / n + η J
with 2D curl: J = ∇ × B = (∂Bz/∂y, -∂Bz/∂x, ∂By/∂x - ∂Bx/∂y).

`electron_model` selects the pressure closure (`:isothermal`, `:pe`, `:cgl`).
"""
function compute_ohm_electric_field_2d!(
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        dx_inv::Real,
        dy_inv::Real;
        Te::Real = 0.0,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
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
    cgl = electron_model === :cgl
    inertial = electron_model === :inertial && electron_mass > 0.0 && dt_sub > 0.0 && J_prev !== nothing
    if work === nothing || cgl
        dBz_dy = similar(fields.Bz)
        dBz_dx = similar(fields.Bz)
        dBy_dx = similar(fields.By)
        dBx_dy = similar(fields.Bx)
        dn_dx = similar(fields.n)
        dn_dy = similar(fields.n)
    else
        dBz_dy = work.d_dx
        dBz_dx = work.d_dy
        dBy_dx = work.d_dz
        dBx_dy = work.d_extra[1]
        dn_dx = work.d_extra[2]
        dn_dy = work.d_extra[3]
    end

    spatial_derivative_gll_2d_y!(dBz_dy, fields.Bz, basis, dy_inv; periodic = periodic)
    spatial_derivative_gll_2d_x!(dBz_dx, fields.Bz, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_2d_x!(dBy_dx, fields.By, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_2d_y!(dBx_dy, fields.Bx, basis, dy_inv; periodic = periodic)

    if electron_model === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
        spatial_derivative_gll_2d_x!(dn_dx, fields.Pe, basis, dx_inv; periodic = periodic)
        spatial_derivative_gll_2d_y!(dn_dy, fields.Pe, basis, dy_inv; periodic = periodic)
    elseif electron_model === :isothermal || electron_model === :inertial
        if Te > 0.0
            spatial_derivative_gll_2d_x!(dn_dx, fields.n, basis, dx_inv; periodic = periodic)
            spatial_derivative_gll_2d_y!(dn_dy, fields.n, basis, dy_inv; periodic = periodic)
        end
    elseif electron_model === :pe
        spatial_derivative_gll_2d_x!(dn_dx, fields.Pe, basis, dx_inv; periodic = periodic)
        spatial_derivative_gll_2d_y!(dn_dy, fields.Pe, basis, dy_inv; periodic = periodic)
    end

    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    floor_val = FTF(n_floor)
    Te_val = FTF(Te)
    eta_val = FTF(eta)

    P = length(basis.ξ)

    pdiv = cgl ? (similar(fields.Bz), similar(fields.Bz), similar(fields.Bz)) : nothing
    if cgl
        cgl_pressure_divergence_2d!(
            pdiv[1], pdiv[2], pdiv[3], fields, basis, dx_inv, dy_inv;
            B0x = B0x, B0y = B0y, B0z = B0z, periodic = periodic, work = work
        )
    end
    # Motional term: mass-density-weighted bulk velocity for multi-species runs.
    ubx = u_bulk === nothing ? fields.ux : u_bulk[1]
    uby = u_bulk === nothing ? fields.uy : u_bulk[2]
    ubz = u_bulk === nothing ? fields.uz : u_bulk[3]

    if !_use_native_cpu(fields.Ex, fields.n) && !(cgl || inertial)
        # Device arrays, isothermal/:pe: a dedicated kernel with the same expressions as
        # the loop below.  :cgl and :inertial run the loop itself through `foreach_node!`.
        ohm_device_nd!(
            fields, (ubx, uby, ubz), (B0x, B0y, B0z),
            (dBz_dy, fields.n, fields.n, dBz_dx, dBy_dx, dBx_dy), (dn_dx, dn_dy, fields.n),
            floor_val, Te_val, eta_val, electron_model === :pe || electron_model === :adiabatic, Val(2)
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
    let B0x = B0x, B0y = B0y, B0z = B0z, _Jp = _Jp, _f_Bx = _f_Bx, _f_By = _f_By, _f_Bz = _f_Bz, _f_Ex = _f_Ex, _f_Ey = _f_Ey, _f_Ez = _f_Ez, _f_n = _f_n, dBx_dy = dBx_dy, dBy_dx = dBy_dx, dBz_dx = dBz_dx, dBz_dy = dBz_dy, dn_dx = dn_dx, dn_dy = dn_dy, _pd = _pd, ubx = ubx, uby = uby, ubz = ubz
        foreach_node!(fields.Bx) do ax, ay, ix, iy
            local n_val, w_hall, ux, uy, uz, b0x_val, b0y_val, b0z_val, bx, by, bz, jx, jy, jz, e_in_x, e_in_y, e_in_z, m_e, dtv, inv_n, vxB_x, vxB_y, vxB_z, hall_x, hall_y, hall_z, pe_x, pe_y, pe_z, res_x, res_y, res_z
            n_val = _f_n[ax, ay, ix, iy]
            w_hall = n_val > zero(FTF) ? FTF(n_val / (n_val^2 + floor_val)) : zero(FTF)

            ux = ubx[ax, ay, ix, iy]
            uy = uby[ax, ay, ix, iy]
            uz = ubz[ax, ay, ix, iy]

            # Total B = B0 + B1 (where fields.B contains B1)
            b0x_val = B0x === nothing ? zero(FTF) : FTF(B0x[ax, ay, ix, iy])
            b0y_val = B0y === nothing ? zero(FTF) : FTF(B0y[ax, ay, ix, iy])
            b0z_val = B0z === nothing ? zero(FTF) : FTF(B0z[ax, ay, ix, iy])

            bx = _f_Bx[ax, ay, ix, iy] + b0x_val
            by = _f_By[ax, ay, ix, iy] + b0y_val
            bz = _f_Bz[ax, ay, ix, iy] + b0z_val

            # Current density: J = ∇ × B1 (since ∇ × B0 = 0)
            jx = dBz_dy[ax, ay, ix, iy]
            jy = -dBz_dx[ax, ay, ix, iy]
            jz = dBy_dx[ax, ay, ix, iy] - dBx_dy[ax, ay, ix, iy]

            # Electron inertia: E += (m_e / n) ∂_t J (backward difference across stages).
            e_in_x = zero(FTF)
            e_in_y = zero(FTF)
            e_in_z = zero(FTF)
            if inertial
                m_e = FTF(electron_mass)
                dtv = FTF(dt_sub)
                inv_n = inv(max(n_val, floor_val))
                e_in_x = m_e * inv_n * (jx - _Jp[1][ax, ay, ix, iy]) / dtv
                e_in_y = m_e * inv_n * (jy - _Jp[2][ax, ay, ix, iy]) / dtv
                e_in_z = m_e * inv_n * (jz - _Jp[3][ax, ay, ix, iy]) / dtv
                _Jp[1][ax, ay, ix, iy] = jx
                _Jp[2][ax, ay, ix, iy] = jy
                _Jp[3][ax, ay, ix, iy] = jz
            end

            # 1. -u × B_tot
            vxB_x = -(uy * bz - uz * by)
            vxB_y = -(uz * bx - ux * bz)
            vxB_z = -(ux * by - uy * bx)

            # 2. Hall term: (J × B_tot) * w_hall
            hall_x = (jy * bz - jz * by) * w_hall
            hall_y = (jz * bx - jx * bz) * w_hall
            hall_z = (jx * by - jy * bx) * w_hall

            # 3. Electron pressure gradient: - ∇Pe / n
            if cgl
                pe_x = -_pd[1][ax, ay, ix, iy] * w_hall
                pe_y = -_pd[2][ax, ay, ix, iy] * w_hall
                pe_z = -_pd[3][ax, ay, ix, iy] * w_hall
            elseif pe_model
                pe_x = -dn_dx[ax, ay, ix, iy] * w_hall
                pe_y = -dn_dy[ax, ay, ix, iy] * w_hall
                pe_z = zero(FTF)
            else
                pe_x = Te_val > 0.0 ? -Te_val * dn_dx[ax, ay, ix, iy] * w_hall : zero(FTF)
                pe_y = Te_val > 0.0 ? -Te_val * dn_dy[ax, ay, ix, iy] * w_hall : zero(FTF)
                pe_z = zero(FTF)
            end

            # 4. Resistive term: η J
            res_x = eta_val * jx
            res_y = eta_val * jy
            res_z = eta_val * jz

            _f_Ex[ax, ay, ix, iy] = vxB_x + hall_x + pe_x + res_x + e_in_x
            _f_Ey[ax, ay, ix, iy] = vxB_y + hall_y + pe_y + res_y + e_in_y
            _f_Ez[ax, ay, ix, iy] = vxB_z + hall_z + res_z + pe_z + e_in_z
        end
    end

    return nothing
end

"""
    faraday_glm_rhs_2d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic=true)

Evaluate 2D Faraday's Law with Hyperbolic Divergence Cleaning (Dedner et al. GLM):
∂Bx/∂t = -∂Ez/∂y - ∂ψ/∂x
∂By/∂t =  ∂Ez/∂x - ∂ψ/∂y
∂Bz/∂t =  ∂Ex/∂y - ∂Ey/∂x
∂ψ/∂t  = -c_h² (∂Bx/∂x + ∂By/∂y) - (c_h² / c_p²) ψ
"""
function faraday_glm_rhs_2d!(
        dBx::AbstractArray{FTF, 4},
        dBy::AbstractArray{FTF, 4},
        dBz::AbstractArray{FTF, 4},
        dpsi::AbstractArray{FTF, 4},
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V;
        periodic::Bool = true,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FTF}
    if work === nothing
        dEz_dy = similar(fields.Ez)
        dEz_dx = similar(fields.Ez)
        dEx_dy = similar(fields.Ex)
        dEy_dx = similar(fields.Ey)
        dpsi_dx = similar(fields.psi)
        dpsi_dy = similar(fields.psi)
        dBx_dx = similar(fields.Bx)
        dBy_dy = similar(fields.By)
    else
        dEz_dy = work.d_dx
        dEz_dx = work.d_dy
        dEx_dy = work.d_dz
        dEy_dx = work.d_extra[1]
        dpsi_dx = work.d_extra[2]
        dpsi_dy = work.d_extra[3]
        dBx_dx = work.d_extra[4]
        dBy_dy = work.d_extra[5]
    end

    spatial_derivative_gll_2d_y!(dEz_dy, fields.Ez, basis, grid.dy_inv; periodic = periodic)
    spatial_derivative_gll_2d_x!(dEz_dx, fields.Ez, basis, grid.dx_inv; periodic = periodic)
    spatial_derivative_gll_2d_y!(dEx_dy, fields.Ex, basis, grid.dy_inv; periodic = periodic)
    spatial_derivative_gll_2d_x!(dEy_dx, fields.Ey, basis, grid.dx_inv; periodic = periodic)

    spatial_derivative_gll_2d_x!(dpsi_dx, fields.psi, basis, grid.dx_inv; periodic = periodic)
    spatial_derivative_gll_2d_y!(dpsi_dy, fields.psi, basis, grid.dy_inv; periodic = periodic)
    spatial_derivative_gll_2d_x!(dBx_dx, fields.Bx, basis, grid.dx_inv; periodic = periodic)
    spatial_derivative_gll_2d_y!(dBy_dy, fields.By, basis, grid.dy_inv; periodic = periodic)

    ch2 = FTF(grid.ch^2)
    damping = FTF(grid.ch^2 / (grid.cp^2 + 1.0e-12))

    @. dBx = -dEz_dy - dpsi_dx
    @. dBy = dEz_dx - dpsi_dy
    @. dBz = dEx_dy - dEy_dx
    @. dpsi = -ch2 * (dBx_dx + dBy_dy) - damping * fields.psi

    return nothing
end

"""
    solve_fields_subcycled_2d!(fields, basis, grid, dt_macro; n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true)

Subcycle 2D Faraday's law + GLM and Generalized Ohm's law over macro time step `dt_macro` using SSP-RK3.
"""
function solve_fields_subcycled_2d!(
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V,
        dt_macro::Real;
        n_sub::Int = 5,
        Te::Real = 0.0,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        post_stage_callback!::F = nothing,
        electron_model::Symbol = :isothermal,
        gamma_e::Real = 5 / 3,
        electron_mass::Real = 0.0,
        work::Union{Nothing, StepWorkspace} = nothing,
        u_bulk = nothing
    ) where {FTF, F}
    dt_sub = FTF(dt_macro / n_sub)

    if work === nothing
        Bx0 = similar(fields.Bx)
        By0 = similar(fields.By)
        Bz0 = similar(fields.Bz)
        psi0 = similar(fields.psi)

        dBx = similar(fields.Bx)
        dBy = similar(fields.By)
        dBz = similar(fields.Bz)
        dpsi = similar(fields.psi)
    else
        Bx0, By0, Bz0, psi0 = work.B_sub
        dBx, dBy, dBz, dpsi = work.dRHS
    end

    if electron_model === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
    end
    if !_use_native_cpu(fields.Ex, fields.Bx) && electron_model in (:isothermal, :pe, :adiabatic)
        # Device arrays: three fused kernels per SSP-RK3 stage instead of ~27 launches
        # (FieldKernels.subcycle_device!); same arithmetic as the loop below.
        subcycle_device!(
            fields, basis, grid, dt_macro, n_sub,
            (; Te, eta, n_floor, periodic, electron_model, B0x, B0y, B0z, u_bulk),
            (Bx0, By0, Bz0, psi0), (dBx, dBy, dBz, dpsi), post_stage_callback!
        )
        return nothing
    end

    inertial = electron_model === :inertial && electron_mass > 0.0
    J_prev = inertial ?
        (work === nothing ?
            (similar(fields.Bz), similar(fields.Bz), similar(fields.Bz)) :
            inertia_workspace!(work, fields)) : nothing

    for _ in 1:n_sub
        copyto!(Bx0, fields.Bx)
        copyto!(By0, fields.By)
        copyto!(Bz0, fields.Bz)
        copyto!(psi0, fields.psi)
        if inertial
            fill_current_density_2d!(
                J_prev[1], J_prev[2], J_prev[3], Bx0, By0, Bz0, basis,
                grid.dx_inv, grid.dy_inv; periodic = periodic, work = work
            )
        end

        # Stage 1
        compute_ohm_electric_field_2d!(
            fields, basis, grid.dx_inv, grid.dy_inv;
            Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
            B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model,
            gamma_e = gamma_e, electron_mass = electron_mass, dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
        )
        if post_stage_callback! !== nothing
            post_stage_callback!(fields)
        end
        faraday_glm_rhs_2d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic = periodic, work = work)
        @. fields.Bx = Bx0 + dt_sub * dBx
        @. fields.By = By0 + dt_sub * dBy
        @. fields.Bz = Bz0 + dt_sub * dBz
        @. fields.psi = psi0 + dt_sub * dpsi
        if post_stage_callback! !== nothing
            post_stage_callback!(fields)
        end

        # Stage 2
        compute_ohm_electric_field_2d!(
            fields, basis, grid.dx_inv, grid.dy_inv;
            Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
            B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model,
            gamma_e = gamma_e, electron_mass = electron_mass, dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
        )
        if post_stage_callback! !== nothing
            post_stage_callback!(fields)
        end
        faraday_glm_rhs_2d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic = periodic, work = work)
        @. fields.Bx = FTF(0.75) * Bx0 + FTF(0.25) * (fields.Bx + dt_sub * dBx)
        @. fields.By = FTF(0.75) * By0 + FTF(0.25) * (fields.By + dt_sub * dBy)
        @. fields.Bz = FTF(0.75) * Bz0 + FTF(0.25) * (fields.Bz + dt_sub * dBz)
        @. fields.psi = FTF(0.75) * psi0 + FTF(0.25) * (fields.psi + dt_sub * dpsi)
        if post_stage_callback! !== nothing
            post_stage_callback!(fields)
        end

        # Stage 3
        compute_ohm_electric_field_2d!(
            fields, basis, grid.dx_inv, grid.dy_inv;
            Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
            B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model,
            gamma_e = gamma_e, electron_mass = electron_mass, dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
        )
        if post_stage_callback! !== nothing
            post_stage_callback!(fields)
        end
        faraday_glm_rhs_2d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic = periodic, work = work)
        @. fields.Bx = FTF(1 / 3) * Bx0 + FTF(2 / 3) * (fields.Bx + dt_sub * dBx)
        @. fields.By = FTF(1 / 3) * By0 + FTF(2 / 3) * (fields.By + dt_sub * dBy)
        @. fields.Bz = FTF(1 / 3) * Bz0 + FTF(2 / 3) * (fields.Bz + dt_sub * dBz)
        @. fields.psi = FTF(1 / 3) * psi0 + FTF(2 / 3) * (fields.psi + dt_sub * dpsi)
        if post_stage_callback! !== nothing
            post_stage_callback!(fields)
        end
    end

    # Final update of electric fields
    compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model,
        gamma_e = gamma_e, electron_mass = electron_mass, dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
    )
    if post_stage_callback! !== nothing
        post_stage_callback!(fields)
    end
    return nothing
end

end # module FieldSolver2D
