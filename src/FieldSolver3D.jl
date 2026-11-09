module FieldSolver3D

using StaticArrays
using KernelAbstractions
using ..BasisGLL
using ..Grids3D
using ..Workspace: StepWorkspace, validate_electron_model, inertia_workspace!,
    refresh_adiabatic_pressure!
using ..FieldKernels: sbp_derivative_device!, ohm_device_1d!, ohm_device_nd!, require_host_closure,
    subcycle_device!, foreach_node!
using ..KernelsVlasovCPU: _use_native_cpu

export spatial_derivative_gll_3d_x!,
    spatial_derivative_gll_3d_y!,
    spatial_derivative_gll_3d_z!,
    fill_current_density_3d!,
    compute_ohm_electric_field_3d!,
    cgl_pressure_divergence_3d!,
    faraday_glm_rhs_3d!,
    solve_fields_subcycled_3d!

"""
    spatial_derivative_gll_3d_x!(du_dx, u, basis, dx_inv; periodic=true)

Compute ∂u/∂x on 3D GLL hexahedral elements using DG weak formulation with central numerical flux:
du_dx = (2 / Δx) [ D_x u + surface_sat_x ]
"""
function spatial_derivative_gll_3d_x!(
        du_dx::AbstractArray{FT, 6},
        u::AbstractArray{FT, 6},
        basis::GLLBasis,
        dx_inv::Real;
        periodic::Bool = true
    ) where {FT}
    Nx, Ny, Nz = size(u, 4), size(u, 5), size(u, 6)
    P = length(basis.ξ)
    D = basis.D
    w_inv = basis.w_inv
    dx2 = FT(2 * dx_inv)
    if !_use_native_cpu(du_dx, u)
        sbp_derivative_device!(du_dx, u, basis, dx2, periodic, Val(3), Val(1))
        return nothing
    end

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, az in 1:P, ay in 1:P
        ix_p = ix < Nx ? ix + 1 : (periodic ? 1 : 0)
        ix_m = ix > 1 ? ix - 1 : (periodic ? Nx : 0)

        u_4 = u[P, ay, az, ix, iy, iz]
        u_R_ext = ix_p > 0 ? u[1, ay, az, ix_p, iy, iz] : u_4
        flux_jump_R = FT(0.5) * (u_R_ext - u_4)

        u_1 = u[1, ay, az, ix, iy, iz]
        u_L_ext = ix_m > 0 ? u[P, ay, az, ix_m, iy, iz] : u_1
        flux_jump_L = FT(0.5) * (u_L_ext - u_1)

        for ax in 1:P
            vol = zero(FT)
            for m in 1:P
                vol += D[ax, m] * u[m, ay, az, ix, iy, iz]
            end

            sat = zero(FT)
            if ax == P
                sat += flux_jump_R * w_inv[P]
            elseif ax == 1
                sat -= flux_jump_L * w_inv[1]
            end

            du_dx[ax, ay, az, ix, iy, iz] = dx2 * (vol + sat)
        end
    end
    return nothing
end

"""
    spatial_derivative_gll_3d_y!(du_dy, u, basis, dy_inv; periodic=true)

Compute ∂u/∂y on 3D GLL hexahedral elements.
"""
function spatial_derivative_gll_3d_y!(
        du_dy::AbstractArray{FT, 6},
        u::AbstractArray{FT, 6},
        basis::GLLBasis,
        dy_inv::Real;
        periodic::Bool = true
    ) where {FT}
    Nx, Ny, Nz = size(u, 4), size(u, 5), size(u, 6)
    P = length(basis.ξ)
    D = basis.D
    w_inv = basis.w_inv
    dy2 = FT(2 * dy_inv)
    if !_use_native_cpu(du_dy, u)
        sbp_derivative_device!(du_dy, u, basis, dy2, periodic, Val(3), Val(2))
        return nothing
    end

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, az in 1:P, ax in 1:P
        iy_p = iy < Ny ? iy + 1 : (periodic ? 1 : 0)
        iy_m = iy > 1 ? iy - 1 : (periodic ? Ny : 0)

        u_4 = u[ax, P, az, ix, iy, iz]
        u_T_ext = iy_p > 0 ? u[ax, 1, az, ix, iy_p, iz] : u_4
        flux_jump_T = FT(0.5) * (u_T_ext - u_4)

        u_1 = u[ax, 1, az, ix, iy, iz]
        u_B_ext = iy_m > 0 ? u[ax, P, az, ix, iy_m, iz] : u_1
        flux_jump_B = FT(0.5) * (u_B_ext - u_1)

        for ay in 1:P
            vol = zero(FT)
            for m in 1:P
                vol += D[ay, m] * u[ax, m, az, ix, iy, iz]
            end

            sat = zero(FT)
            if ay == P
                sat += flux_jump_T * w_inv[P]
            elseif ay == 1
                sat -= flux_jump_B * w_inv[1]
            end

            du_dy[ax, ay, az, ix, iy, iz] = dy2 * (vol + sat)
        end
    end
    return nothing
end

"""
    spatial_derivative_gll_3d_z!(du_dz, u, basis, dz_inv; periodic=true)

Compute ∂u/∂z on 3D GLL hexahedral elements.
"""
function spatial_derivative_gll_3d_z!(
        du_dz::AbstractArray{FT, 6},
        u::AbstractArray{FT, 6},
        basis::GLLBasis,
        dz_inv::Real;
        periodic::Bool = true
    ) where {FT}
    Nx, Ny, Nz = size(u, 4), size(u, 5), size(u, 6)
    P = length(basis.ξ)
    D = basis.D
    w_inv = basis.w_inv
    dz2 = FT(2 * dz_inv)
    if !_use_native_cpu(du_dz, u)
        sbp_derivative_device!(du_dz, u, basis, dz2, periodic, Val(3), Val(3))
        return nothing
    end

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
        iz_p = iz < Nz ? iz + 1 : (periodic ? 1 : 0)
        iz_m = iz > 1 ? iz - 1 : (periodic ? Nz : 0)

        u_4 = u[ax, ay, P, ix, iy, iz]
        u_F_ext = iz_p > 0 ? u[ax, ay, 1, ix, iy, iz_p] : u_4
        flux_jump_F = FT(0.5) * (u_F_ext - u_4)

        u_1 = u[ax, ay, 1, ix, iy, iz]
        u_K_ext = iz_m > 0 ? u[ax, ay, P, ix, iy, iz_m] : u_1
        flux_jump_K = FT(0.5) * (u_K_ext - u_1)

        for az in 1:P
            vol = zero(FT)
            for m in 1:P
                vol += D[az, m] * u[ax, ay, m, ix, iy, iz]
            end

            sat = zero(FT)
            if az == P
                sat += flux_jump_F * w_inv[P]
            elseif az == 1
                sat -= flux_jump_K * w_inv[1]
            end

            du_dz[ax, ay, az, ix, iy, iz] = dz2 * (vol + sat)
        end
    end
    return nothing
end

"""
    fill_current_density_3d!(Jx, Jy, Jz, Bx, By, Bz, basis, grid; periodic=true, work=nothing)

Compute `J = ∇×B` from explicit field arrays in 3D:
`Jx = ∂y Bz - ∂z By`, `Jy = ∂z Bx - ∂x Bz`, `Jz = ∂x By - ∂y Bx`.

When `work` is supplied the scratch derivative buffer is taken from the workspace, so the
electron-inertia sub-step performs no allocation.
"""
function fill_current_density_3d!(
        Jx, Jy, Jz, Bx, By, Bz,
        basis::GLLBasis,
        grid::PhaseGrid3D3V;
        periodic::Bool = true,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    tmp = work === nothing ? similar(Jz) : work.d_extra[7]
    spatial_derivative_gll_3d_y!(Jx, Bz, basis, grid.dy_inv; periodic = periodic)
    spatial_derivative_gll_3d_z!(tmp, By, basis, grid.dz_inv; periodic = periodic)
    @. Jx = Jx - tmp
    spatial_derivative_gll_3d_z!(Jy, Bx, basis, grid.dz_inv; periodic = periodic)
    spatial_derivative_gll_3d_x!(tmp, Bz, basis, grid.dx_inv; periodic = periodic)
    @. Jy = Jy - tmp
    spatial_derivative_gll_3d_x!(Jz, By, basis, grid.dx_inv; periodic = periodic)
    spatial_derivative_gll_3d_y!(tmp, Bx, basis, grid.dy_inv; periodic = periodic)
    @. Jz = Jz - tmp
    return nothing
end

"""
    cgl_pressure_divergence_3d!(Ppx, Ppy, Ppz, fields, basis, dx_inv, dy_inv, dz_inv; B0x=nothing, B0y=nothing, B0z=nothing, periodic=true, work=nothing)

Discretise `∇·P_e` for the CGL pressure tensor in 3D.  Fifteen SBP derivative slots are
required (`work.d_dx/d_dy/d_dz` plus `work.d_extra[1:12]`).
"""
function cgl_pressure_divergence_3d!(
        Ppx, Ppy, Ppz,
        fields::HybridFields3D,
        basis::GLLBasis,
        dx_inv::Real,
        dy_inv::Real,
        dz_inv::Real;
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        periodic::Bool = true,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    Ppar, Pperp = fields.Pe_par, fields.Pe_perp
    Ppar === nothing && throw(ArgumentError(
        "electron_model = :cgl requires fields.Pe_par/Pe_perp; allocate the grid with electron_model = :cgl"
    ))
    if work === nothing
        dPperp_x = similar(fields.Bz); dPperp_y = similar(fields.Bz); dPperp_z = similar(fields.Bz)
        dPpar_x = similar(fields.Bz); dPpar_y = similar(fields.Bz); dPpar_z = similar(fields.Bz)
        dbx_dx = similar(fields.Bz); dbx_dy = similar(fields.Bz); dbx_dz = similar(fields.Bz)
        dby_dx = similar(fields.Bz); dby_dy = similar(fields.Bz); dby_dz = similar(fields.Bz)
        dbz_dx = similar(fields.Bz); dbz_dy = similar(fields.Bz); dbz_dz = similar(fields.Bz)
    else
        dPperp_x = work.d_dx; dPperp_y = work.d_dy; dPperp_z = work.d_dz
        dPpar_x = work.d_extra[1]; dPpar_y = work.d_extra[2]; dPpar_z = work.d_extra[3]
        dbx_dx = work.d_extra[4]; dbx_dy = work.d_extra[5]; dbx_dz = work.d_extra[6]
        dby_dx = work.d_extra[7]; dby_dy = work.d_extra[8]; dby_dz = work.d_extra[9]
        dbz_dx = work.d_extra[10]; dbz_dy = work.d_extra[11]; dbz_dz = work.d_extra[12]
    end

    Nx, Ny, Nz = size(fields.Bx, 4), size(fields.Bx, 5), size(fields.Bx, 6)
    P = length(basis.ξ)

    # b stored in the outputs as scratch.
    _f_Bx = fields.Bx
    _f_By = fields.By
    _f_Bz = fields.Bz
    let B0x = B0x, B0y = B0y, B0z = B0z, Ppx = Ppx, Ppy = Ppy, Ppz = Ppz, _f_Bx = _f_Bx, _f_By = _f_By, _f_Bz = _f_Bz
        foreach_node!(fields.Bx) do ax, ay, az, ix, iy, iz
            local b0x, b0y, b0z, bx, by, bz, invB
            b0x = B0x === nothing ? zero(eltype(_f_Bx)) : eltype(_f_Bx)(B0x[ax, ay, az, ix, iy, iz])
            b0y = B0y === nothing ? zero(eltype(_f_Bx)) : eltype(_f_Bx)(B0y[ax, ay, az, ix, iy, iz])
            b0z = B0z === nothing ? zero(eltype(_f_Bx)) : eltype(_f_Bx)(B0z[ax, ay, az, ix, iy, iz])
            bx = _f_Bx[ax, ay, az, ix, iy, iz] + b0x
            by = _f_By[ax, ay, az, ix, iy, iz] + b0y
            bz = _f_Bz[ax, ay, az, ix, iy, iz] + b0z
            invB = inv(max(sqrt(bx * bx + by * by + bz * bz), floatmin(eltype(_f_Bx))))
            Ppx[ax, ay, az, ix, iy, iz] = bx * invB
            Ppy[ax, ay, az, ix, iy, iz] = by * invB
            Ppz[ax, ay, az, ix, iy, iz] = bz * invB
        end
    end

    spatial_derivative_gll_3d_x!(dPperp_x, Pperp, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_3d_y!(dPperp_y, Pperp, basis, dy_inv; periodic = periodic)
    spatial_derivative_gll_3d_z!(dPperp_z, Pperp, basis, dz_inv; periodic = periodic)
    spatial_derivative_gll_3d_x!(dPpar_x, Ppar, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_3d_y!(dPpar_y, Ppar, basis, dy_inv; periodic = periodic)
    spatial_derivative_gll_3d_z!(dPpar_z, Ppar, basis, dz_inv; periodic = periodic)
    spatial_derivative_gll_3d_x!(dbx_dx, Ppx, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_3d_y!(dbx_dy, Ppx, basis, dy_inv; periodic = periodic)
    spatial_derivative_gll_3d_z!(dbx_dz, Ppx, basis, dz_inv; periodic = periodic)
    spatial_derivative_gll_3d_x!(dby_dx, Ppy, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_3d_y!(dby_dy, Ppy, basis, dy_inv; periodic = periodic)
    spatial_derivative_gll_3d_z!(dby_dz, Ppy, basis, dz_inv; periodic = periodic)
    spatial_derivative_gll_3d_x!(dbz_dx, Ppz, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_3d_y!(dbz_dy, Ppz, basis, dy_inv; periodic = periodic)
    spatial_derivative_gll_3d_z!(dbz_dz, Ppz, basis, dz_inv; periodic = periodic)

    let Ppar = Ppar, Pperp = Pperp, Ppx = Ppx, Ppy = Ppy, Ppz = Ppz, dPpar_x = dPpar_x, dPpar_y = dPpar_y, dPpar_z = dPpar_z, dPperp_x = dPperp_x, dPperp_y = dPperp_y, dPperp_z = dPperp_z, dbx_dx = dbx_dx, dbx_dy = dbx_dy, dbx_dz = dbx_dz, dby_dx = dby_dx, dby_dy = dby_dy, dby_dz = dby_dz, dbz_dx = dbz_dx, dbz_dy = dbz_dy, dbz_dz = dbz_dz
        foreach_node!(fields.Bx) do ax, ay, az, ix, iy, iz
            local bx, by, bz, Dv, divb, dD_x, dD_y, dD_z, bsD, bdbx, bdby, bdbz
            bx = Ppx[ax, ay, az, ix, iy, iz]
            by = Ppy[ax, ay, az, ix, iy, iz]
            bz = Ppz[ax, ay, az, ix, iy, iz]
            Dv = Ppar[ax, ay, az, ix, iy, iz] - Pperp[ax, ay, az, ix, iy, iz]
            divb = dbx_dx[ax, ay, az, ix, iy, iz] + dby_dy[ax, ay, az, ix, iy, iz] + dbz_dz[ax, ay, az, ix, iy, iz]
            dD_x = dPpar_x[ax, ay, az, ix, iy, iz] - dPperp_x[ax, ay, az, ix, iy, iz]
            dD_y = dPpar_y[ax, ay, az, ix, iy, iz] - dPperp_y[ax, ay, az, ix, iy, iz]
            dD_z = dPpar_z[ax, ay, az, ix, iy, iz] - dPperp_z[ax, ay, az, ix, iy, iz]
            bsD = bx * dD_x + by * dD_y + bz * dD_z
            bdbx = bx * dbx_dx[ax, ay, az, ix, iy, iz] + by * dbx_dy[ax, ay, az, ix, iy, iz] + bz * dbx_dz[ax, ay, az, ix, iy, iz]
            bdby = bx * dby_dx[ax, ay, az, ix, iy, iz] + by * dby_dy[ax, ay, az, ix, iy, iz] + bz * dby_dz[ax, ay, az, ix, iy, iz]
            bdbz = bx * dbz_dx[ax, ay, az, ix, iy, iz] + by * dbz_dy[ax, ay, az, ix, iy, iz] + bz * dbz_dz[ax, ay, az, ix, iy, iz]
            Ppx[ax, ay, az, ix, iy, iz] = dPperp_x[ax, ay, az, ix, iy, iz] + bx * bsD + Dv * (divb * bx + bdbx)
            Ppy[ax, ay, az, ix, iy, iz] = dPperp_y[ax, ay, az, ix, iy, iz] + by * bsD + Dv * (divb * by + bdby)
            Ppz[ax, ay, az, ix, iy, iz] = dPperp_z[ax, ay, az, ix, iy, iz] + bz * bsD + Dv * (divb * bz + bdbz)
        end
    end
    return nothing
end

"""
    compute_ohm_electric_field_3d!(fields, basis, dx_inv, dy_inv, dz_inv; Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing)

Compute 3D Generalized Ohm's Law:
E = - u_i × B_tot + (J × B_tot) / n - ∇P_e / n + η J
with 3D curl: J = ∇ × B1 = (∂Bz/∂y - ∂By/∂z, ∂Bx/∂z - ∂Bz/∂x, ∂By/∂x - ∂Bx/∂y).
"""
function compute_ohm_electric_field_3d!(
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        dx_inv::Real,
        dy_inv::Real,
        dz_inv::Real;
        Te::Real = 0.0,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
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
        dBy_dz = similar(fields.By)
        dBx_dz = similar(fields.Bx)
        dBz_dx = similar(fields.Bz)
        dBy_dx = similar(fields.By)
        dBx_dy = similar(fields.Bx)
        dn_dx = similar(fields.n)
        dn_dy = similar(fields.n)
        dn_dz = similar(fields.n)
    else
        dBz_dy = work.d_dx
        dBy_dz = work.d_dy
        dBx_dz = work.d_dz
        dBz_dx = work.d_extra[1]
        dBy_dx = work.d_extra[2]
        dBx_dy = work.d_extra[3]
        dn_dx = work.d_extra[4]
        dn_dy = work.d_extra[5]
        dn_dz = work.d_extra[6]
    end

    spatial_derivative_gll_3d_y!(dBz_dy, fields.Bz, basis, dy_inv; periodic = periodic)
    spatial_derivative_gll_3d_z!(dBy_dz, fields.By, basis, dz_inv; periodic = periodic)
    spatial_derivative_gll_3d_z!(dBx_dz, fields.Bx, basis, dz_inv; periodic = periodic)
    spatial_derivative_gll_3d_x!(dBz_dx, fields.Bz, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_3d_x!(dBy_dx, fields.By, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll_3d_y!(dBx_dy, fields.Bx, basis, dy_inv; periodic = periodic)

    if electron_model === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
        spatial_derivative_gll_3d_x!(dn_dx, fields.Pe, basis, dx_inv; periodic = periodic)
        spatial_derivative_gll_3d_y!(dn_dy, fields.Pe, basis, dy_inv; periodic = periodic)
        spatial_derivative_gll_3d_z!(dn_dz, fields.Pe, basis, dz_inv; periodic = periodic)
    elseif electron_model === :isothermal || electron_model === :inertial
        if Te > 0.0
            spatial_derivative_gll_3d_x!(dn_dx, fields.n, basis, dx_inv; periodic = periodic)
            spatial_derivative_gll_3d_y!(dn_dy, fields.n, basis, dy_inv; periodic = periodic)
            spatial_derivative_gll_3d_z!(dn_dz, fields.n, basis, dz_inv; periodic = periodic)
        end
    elseif electron_model === :pe
        spatial_derivative_gll_3d_x!(dn_dx, fields.Pe, basis, dx_inv; periodic = periodic)
        spatial_derivative_gll_3d_y!(dn_dy, fields.Pe, basis, dy_inv; periodic = periodic)
        spatial_derivative_gll_3d_z!(dn_dz, fields.Pe, basis, dz_inv; periodic = periodic)
    end

    Nx, Ny, Nz = size(fields.Bx, 4), size(fields.Bx, 5), size(fields.Bx, 6)
    floor_val = FTF(n_floor)
    Te_val = FTF(Te)
    eta_val = FTF(eta)

    P = length(basis.ξ)

    pdiv = cgl ? (similar(fields.Bz), similar(fields.Bz), similar(fields.Bz)) : nothing
    if cgl
        cgl_pressure_divergence_3d!(
            pdiv[1], pdiv[2], pdiv[3], fields, basis, dx_inv, dy_inv, dz_inv;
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
            (dBz_dy, dBy_dz, dBx_dz, dBz_dx, dBy_dx, dBx_dy), (dn_dx, dn_dy, dn_dz),
            floor_val, Te_val, eta_val, electron_model === :pe || electron_model === :adiabatic, Val(3)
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
    let B0x = B0x, B0y = B0y, B0z = B0z, _Jp = _Jp, _f_Bx = _f_Bx, _f_By = _f_By, _f_Bz = _f_Bz, _f_Ex = _f_Ex, _f_Ey = _f_Ey, _f_Ez = _f_Ez, _f_n = _f_n, dBx_dy = dBx_dy, dBx_dz = dBx_dz, dBy_dx = dBy_dx, dBy_dz = dBy_dz, dBz_dx = dBz_dx, dBz_dy = dBz_dy, dn_dx = dn_dx, dn_dy = dn_dy, dn_dz = dn_dz, _pd = _pd, ubx = ubx, uby = uby, ubz = ubz
        foreach_node!(fields.Bx) do ax, ay, az, ix, iy, iz
            local n_val, w_hall, ux, uy, uz, b0x_val, b0y_val, b0z_val, bx, by, bz, jx, jy, jz, e_in_x, e_in_y, e_in_z, m_e, dtv, inv_n, vxB_x, vxB_y, vxB_z, hall_x, hall_y, hall_z, pe_x, pe_y, pe_z, res_x, res_y, res_z
            n_val = _f_n[ax, ay, az, ix, iy, iz]
            # Regularized Hall weighting: w_hall = n / (n^2 + n_floor) which behaves as 1/n for n >> n_floor and -> 0 for n -> 0
            w_hall = n_val > zero(FTF) ? FTF(n_val / (n_val^2 + floor_val)) : zero(FTF)

            ux = ubx[ax, ay, az, ix, iy, iz]
            uy = uby[ax, ay, az, ix, iy, iz]
            uz = ubz[ax, ay, az, ix, iy, iz]

            # Total B = B0 + B1
            b0x_val = B0x === nothing ? zero(FTF) : FTF(B0x[ax, ay, az, ix, iy, iz])
            b0y_val = B0y === nothing ? zero(FTF) : FTF(B0y[ax, ay, az, ix, iy, iz])
            b0z_val = B0z === nothing ? zero(FTF) : FTF(B0z[ax, ay, az, ix, iy, iz])

            bx = _f_Bx[ax, ay, az, ix, iy, iz] + b0x_val
            by = _f_By[ax, ay, az, ix, iy, iz] + b0y_val
            bz = _f_Bz[ax, ay, az, ix, iy, iz] + b0z_val

            # Current density: J = ∇ × B1
            jx = dBz_dy[ax, ay, az, ix, iy, iz] - dBy_dz[ax, ay, az, ix, iy, iz]
            jy = dBx_dz[ax, ay, az, ix, iy, iz] - dBz_dx[ax, ay, az, ix, iy, iz]
            jz = dBy_dx[ax, ay, az, ix, iy, iz] - dBx_dy[ax, ay, az, ix, iy, iz]

            # Electron inertia: E += (m_e / n) ∂_t J (backward difference across stages).
            e_in_x = zero(FTF)
            e_in_y = zero(FTF)
            e_in_z = zero(FTF)
            if inertial
                m_e = FTF(electron_mass)
                dtv = FTF(dt_sub)
                inv_n = inv(max(n_val, floor_val))
                e_in_x = m_e * inv_n * (jx - _Jp[1][ax, ay, az, ix, iy, iz]) / dtv
                e_in_y = m_e * inv_n * (jy - _Jp[2][ax, ay, az, ix, iy, iz]) / dtv
                e_in_z = m_e * inv_n * (jz - _Jp[3][ax, ay, az, ix, iy, iz]) / dtv
                _Jp[1][ax, ay, az, ix, iy, iz] = jx
                _Jp[2][ax, ay, az, ix, iy, iz] = jy
                _Jp[3][ax, ay, az, ix, iy, iz] = jz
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
                pe_x = -_pd[1][ax, ay, az, ix, iy, iz] * w_hall
                pe_y = -_pd[2][ax, ay, az, ix, iy, iz] * w_hall
                pe_z = -_pd[3][ax, ay, az, ix, iy, iz] * w_hall
            elseif pe_model
                pe_x = -dn_dx[ax, ay, az, ix, iy, iz] * w_hall
                pe_y = -dn_dy[ax, ay, az, ix, iy, iz] * w_hall
                pe_z = -dn_dz[ax, ay, az, ix, iy, iz] * w_hall
            else
                pe_x = Te_val > 0.0 ? -Te_val * dn_dx[ax, ay, az, ix, iy, iz] * w_hall : zero(FTF)
                pe_y = Te_val > 0.0 ? -Te_val * dn_dy[ax, ay, az, ix, iy, iz] * w_hall : zero(FTF)
                pe_z = Te_val > 0.0 ? -Te_val * dn_dz[ax, ay, az, ix, iy, iz] * w_hall : zero(FTF)
            end

            # 4. Resistive term: η J
            res_x = eta_val * jx
            res_y = eta_val * jy
            res_z = eta_val * jz

            _f_Ex[ax, ay, az, ix, iy, iz] = vxB_x + hall_x + pe_x + res_x + e_in_x
            _f_Ey[ax, ay, az, ix, iy, iz] = vxB_y + hall_y + pe_y + res_y + e_in_y
            _f_Ez[ax, ay, az, ix, iy, iz] = vxB_z + hall_z + pe_z + res_z + e_in_z
        end
    end

    return nothing
end

"""
    faraday_glm_rhs_3d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic=true)

Evaluate 3D Faraday's Law with Hyperbolic Divergence Cleaning (Dedner et al. GLM):
∂Bx/∂t = -(∂Ez/∂y - ∂Ey/∂z) - ∂ψ/∂x
∂By/∂t = -(∂Ex/∂z - ∂Ez/∂x) - ∂ψ/∂y
∂Bz/∂t = -(∂Ey/∂x - ∂Ex/∂y) - ∂ψ/∂z
∂ψ/∂t  = -c_h² (∂Bx/∂x + ∂By/∂y + ∂Bz/∂z) - (c_h² / c_p²) ψ
"""
function faraday_glm_rhs_3d!(
        dBx::AbstractArray{FTF, 6},
        dBy::AbstractArray{FTF, 6},
        dBz::AbstractArray{FTF, 6},
        dpsi::AbstractArray{FTF, 6},
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid3D3V;
        periodic::Bool = true,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FTF}
    if work === nothing
        dEz_dy = similar(fields.Ez)
        dEy_dz = similar(fields.Ey)
        dEx_dz = similar(fields.Ex)
        dEz_dx = similar(fields.Ez)
        dEy_dx = similar(fields.Ey)
        dEx_dy = similar(fields.Ex)
        dpsi_dx = similar(fields.psi)
        dpsi_dy = similar(fields.psi)
        dpsi_dz = similar(fields.psi)
        dBx_dx = similar(fields.Bx)
        dBy_dy = similar(fields.By)
        dBz_dz = similar(fields.Bz)
    else
        dEz_dy = work.d_dx
        dEy_dz = work.d_dy
        dEx_dz = work.d_dz
        dEz_dx = work.d_extra[1]
        dEy_dx = work.d_extra[2]
        dEx_dy = work.d_extra[3]
        dpsi_dx = work.d_extra[4]
        dpsi_dy = work.d_extra[5]
        dpsi_dz = work.d_extra[6]
        dBx_dx = work.d_extra[7]
        dBy_dy = work.d_extra[8]
        dBz_dz = work.d_extra[9]
    end

    spatial_derivative_gll_3d_y!(dEz_dy, fields.Ez, basis, grid.dy_inv; periodic = periodic)
    spatial_derivative_gll_3d_z!(dEy_dz, fields.Ey, basis, grid.dz_inv; periodic = periodic)
    spatial_derivative_gll_3d_z!(dEx_dz, fields.Ex, basis, grid.dz_inv; periodic = periodic)
    spatial_derivative_gll_3d_x!(dEz_dx, fields.Ez, basis, grid.dx_inv; periodic = periodic)
    spatial_derivative_gll_3d_x!(dEy_dx, fields.Ey, basis, grid.dx_inv; periodic = periodic)
    spatial_derivative_gll_3d_y!(dEx_dy, fields.Ex, basis, grid.dy_inv; periodic = periodic)

    spatial_derivative_gll_3d_x!(dpsi_dx, fields.psi, basis, grid.dx_inv; periodic = periodic)
    spatial_derivative_gll_3d_y!(dpsi_dy, fields.psi, basis, grid.dy_inv; periodic = periodic)
    spatial_derivative_gll_3d_z!(dpsi_dz, fields.psi, basis, grid.dz_inv; periodic = periodic)

    spatial_derivative_gll_3d_x!(dBx_dx, fields.Bx, basis, grid.dx_inv; periodic = periodic)
    spatial_derivative_gll_3d_y!(dBy_dy, fields.By, basis, grid.dy_inv; periodic = periodic)
    spatial_derivative_gll_3d_z!(dBz_dz, fields.Bz, basis, grid.dz_inv; periodic = periodic)

    ch2 = FTF(grid.ch^2)
    damping = FTF(grid.ch^2 / (grid.cp^2 + 1.0e-12))

    @. dBx = -(dEz_dy - dEy_dz) - dpsi_dx
    @. dBy = -(dEx_dz - dEz_dx) - dpsi_dy
    @. dBz = -(dEy_dx - dEx_dy) - dpsi_dz
    @. dpsi = -ch2 * (dBx_dx + dBy_dy + dBz_dz) - damping * fields.psi

    return nothing
end

"""
    solve_fields_subcycled_3d!(fields, basis, grid, dt_macro; n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing)

Subcycle 3D Faraday's law + GLM and Generalized Ohm's law over macro time step `dt_macro` using SSP-RK3.
"""
function solve_fields_subcycled_3d!(
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid3D3V,
        dt_macro::Real;
        n_sub::Int = 5,
        Te::Real = 0.0,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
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
            fill_current_density_3d!(
                J_prev[1], J_prev[2], J_prev[3], Bx0, By0, Bz0, basis, grid;
                periodic = periodic, work = work
            )
        end

        # Stage 1
        compute_ohm_electric_field_3d!(
            fields, basis, grid.dx_inv, grid.dy_inv, grid.dz_inv;
            Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
            B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model,
            gamma_e = gamma_e, electron_mass = electron_mass, dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
        )
        if post_stage_callback! !== nothing
            post_stage_callback!(fields)
        end
        faraday_glm_rhs_3d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic = periodic, work = work)
        @. fields.Bx = Bx0 + dt_sub * dBx
        @. fields.By = By0 + dt_sub * dBy
        @. fields.Bz = Bz0 + dt_sub * dBz
        @. fields.psi = psi0 + dt_sub * dpsi
        if post_stage_callback! !== nothing
            post_stage_callback!(fields)
        end

        # Stage 2
        compute_ohm_electric_field_3d!(
            fields, basis, grid.dx_inv, grid.dy_inv, grid.dz_inv;
            Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
            B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model,
            gamma_e = gamma_e, electron_mass = electron_mass, dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
        )
        if post_stage_callback! !== nothing
            post_stage_callback!(fields)
        end
        faraday_glm_rhs_3d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic = periodic, work = work)
        @. fields.Bx = FTF(0.75) * Bx0 + FTF(0.25) * (fields.Bx + dt_sub * dBx)
        @. fields.By = FTF(0.75) * By0 + FTF(0.25) * (fields.By + dt_sub * dBy)
        @. fields.Bz = FTF(0.75) * Bz0 + FTF(0.25) * (fields.Bz + dt_sub * dBz)
        @. fields.psi = FTF(0.75) * psi0 + FTF(0.25) * (fields.psi + dt_sub * dpsi)
        if post_stage_callback! !== nothing
            post_stage_callback!(fields)
        end

        # Stage 3
        compute_ohm_electric_field_3d!(
            fields, basis, grid.dx_inv, grid.dy_inv, grid.dz_inv;
            Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
            B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model,
            gamma_e = gamma_e, electron_mass = electron_mass, dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
        )
        if post_stage_callback! !== nothing
            post_stage_callback!(fields)
        end
        faraday_glm_rhs_3d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic = periodic, work = work)
        @. fields.Bx = FTF(1 / 3) * Bx0 + FTF(2 / 3) * (fields.Bx + dt_sub * dBx)
        @. fields.By = FTF(1 / 3) * By0 + FTF(2 / 3) * (fields.By + dt_sub * dBy)
        @. fields.Bz = FTF(1 / 3) * Bz0 + FTF(2 / 3) * (fields.Bz + dt_sub * dBz)
        @. fields.psi = FTF(1 / 3) * psi0 + FTF(2 / 3) * (fields.psi + dt_sub * dpsi)
        if post_stage_callback! !== nothing
            post_stage_callback!(fields)
        end
    end

    # Final update of electric fields
    compute_ohm_electric_field_3d!(
        fields, basis, grid.dx_inv, grid.dy_inv, grid.dz_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model,
        gamma_e = gamma_e, electron_mass = electron_mass, dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
    )
    if post_stage_callback! !== nothing
        post_stage_callback!(fields)
    end
    return nothing
end

end # module FieldSolver3D
