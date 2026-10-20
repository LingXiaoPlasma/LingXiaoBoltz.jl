module FieldSolver2D

using StaticArrays
using KernelAbstractions
using ..BasisGLL
using ..Grids2D
using ..Workspace: StepWorkspace

export spatial_derivative_gll_2d_x!,
    spatial_derivative_gll_2d_y!,
    compute_ohm_electric_field_2d!,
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
    compute_ohm_electric_field_2d!(fields, basis, dx_inv, dy_inv; Te=0.0, eta=0.0, n_floor=1e-4, periodic=true)

Compute 2D Generalized Ohm's Law:
E = - u_i × B + (J × B) / n - ∇P_e / n + η J
with 2D curl: J = ∇ × B = (∂Bz/∂y, -∂Bz/∂x, ∂By/∂x - ∂Bx/∂y).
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
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FTF}
    if work === nothing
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

    if Te > 0.0
        spatial_derivative_gll_2d_x!(dn_dx, fields.n, basis, dx_inv; periodic = periodic)
        spatial_derivative_gll_2d_y!(dn_dy, fields.n, basis, dy_inv; periodic = periodic)
    end

    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    floor_val = FTF(n_floor)
    Te_val = FTF(Te)
    eta_val = FTF(eta)

    P = length(basis.ξ)
    for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
        n_val = fields.n[ax, ay, ix, iy]
        w_hall = n_val > zero(FTF) ? FTF(n_val / (n_val^2 + floor_val)) : zero(FTF)

        ux = fields.ux[ax, ay, ix, iy]
        uy = fields.uy[ax, ay, ix, iy]
        uz = fields.uz[ax, ay, ix, iy]

        # Total B = B0 + B1 (where fields.B contains B1)
        b0x_val = B0x === nothing ? zero(FTF) : FTF(B0x[ax, ay, ix, iy])
        b0y_val = B0y === nothing ? zero(FTF) : FTF(B0y[ax, ay, ix, iy])
        b0z_val = B0z === nothing ? zero(FTF) : FTF(B0z[ax, ay, ix, iy])

        bx = fields.Bx[ax, ay, ix, iy] + b0x_val
        by = fields.By[ax, ay, ix, iy] + b0y_val
        bz = fields.Bz[ax, ay, ix, iy] + b0z_val

        # Current density: J = ∇ × B1 (since ∇ × B0 = 0)
        jx = dBz_dy[ax, ay, ix, iy]
        jy = -dBz_dx[ax, ay, ix, iy]
        jz = dBy_dx[ax, ay, ix, iy] - dBx_dy[ax, ay, ix, iy]

        # 1. -u × B_tot
        vxB_x = -(uy * bz - uz * by)
        vxB_y = -(uz * bx - ux * bz)
        vxB_z = -(ux * by - uy * bx)

        # 2. Hall term: (J × B_tot) * w_hall
        hall_x = (jy * bz - jz * by) * w_hall
        hall_y = (jz * bx - jx * bz) * w_hall
        hall_z = (jx * by - jy * bx) * w_hall

        # 3. Electron pressure gradient: - ∇Pe / n = - Te ∇n * w_hall
        pe_x = Te_val > 0.0 ? -Te_val * dn_dx[ax, ay, ix, iy] * w_hall : zero(FTF)
        pe_y = Te_val > 0.0 ? -Te_val * dn_dy[ax, ay, ix, iy] * w_hall : zero(FTF)

        # 4. Resistive term: η J
        res_x = eta_val * jx
        res_y = eta_val * jy
        res_z = eta_val * jz

        fields.Ex[ax, ay, ix, iy] = vxB_x + hall_x + pe_x + res_x
        fields.Ey[ax, ay, ix, iy] = vxB_y + hall_y + pe_y + res_y
        fields.Ez[ax, ay, ix, iy] = vxB_z + hall_z + res_z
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
        work::Union{Nothing, StepWorkspace} = nothing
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
        Bx0, By0, Bz0, psi0 = work.B_old
        dBx, dBy, dBz, dpsi = work.dRHS
    end

    for _ in 1:n_sub
        copyto!(Bx0, fields.Bx)
        copyto!(By0, fields.By)
        copyto!(Bz0, fields.Bz)
        copyto!(psi0, fields.psi)

        # Stage 1
        compute_ohm_electric_field_2d!(
            fields, basis, grid.dx_inv, grid.dy_inv;
            Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
            B0x = B0x, B0y = B0y, B0z = B0z, work = work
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
            B0x = B0x, B0y = B0y, B0z = B0z, work = work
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
            B0x = B0x, B0y = B0y, B0z = B0z, work = work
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
        B0x = B0x, B0y = B0y, B0z = B0z, work = work
    )
    if post_stage_callback! !== nothing
        post_stage_callback!(fields)
    end
    return nothing
end

end # module FieldSolver2D
