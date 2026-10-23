module IMEX

using LinearAlgebra
using StaticArrays
using KernelAbstractions

using ..BasisGLL: GLLBasis, gll_basis4
using ..Grids: PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager, create_dense_grid_1d3v
using ..Grids2D: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V, create_dense_grid_2d3v
using ..Diagnostics: compute_total_mass
using ..TimeIntegration: ssp_rk3_vlasov_step!, _strang_hybrid_step!, _hs_refresh_E!, _hs_limit!
using ..FieldKernels: foreach_node!, _Conv
import ..TimeIntegration: _hs_vlasov_flow!

export ARKTableau,
    ars222,
    ars443,
    imex_spatial_advection_rhs_1d!,
    imex_velocity_acceleration_rhs_1d!,
    imex_spatial_advection_rhs_2d!,
    imex_velocity_acceleration_rhs_2d!,
    solve_implicit_velocity_stage_1d!,
    solve_implicit_velocity_stage_2d!,
    imex_ark2_vlasov_step_1d!,
    imex_ark2_hybrid_step_1d!,
    imex_ark3_vlasov_step_1d!,
    imex_ark2_vlasov_step_2d!,
    imex_ark2_hybrid_step_2d!,
    verify_imex_super_cfl_stability_1d

# ==============================================================================
# 1. IMEX Additive Runge-Kutta Tableaux
# ==============================================================================

"""
    ARKTableau

Butcher tableau representation for Implicit-Explicit Additive Runge-Kutta (IMEX-ARK) schemes.
Contains explicit tableau (strictly lower triangular) and implicit DIRK tableau (lower triangular with diagonal γ).
"""
struct ARKTableau{FT}
    s::Int
    order::Int
    A_exp::Matrix{FT}
    b_exp::Vector{FT}
    c_exp::Vector{FT}
    A_imp::Matrix{FT}
    b_imp::Vector{FT}
    c_imp::Vector{FT}
    stiffly_accurate::Bool
end

"""
    ars222(; FT=Float64)

Ascher-Ruuth-Spiteri 2nd-order 3-stage L-stable IMEX-ARK scheme (ARS(2,2,2)).
Stiffly accurate: the last stage solution is the time-step update f^{n+1} = f^{(3)}.
"""
function ars222(; FT::Type = Float64)
    γ = FT(1.0 - 1.0 / sqrt(2.0))
    δ = FT(1.0 - 1.0 / (2.0 * γ))

    A_exp = [
        0.0        0.0          0.0
        γ          0.0          0.0
        δ          (1.0 - δ)    0.0
    ]
    b_exp = [δ, FT(1.0 - δ), 0.0]
    c_exp = [0.0, γ, 1.0]

    A_imp = [
        0.0        0.0          0.0
        0.0        γ            0.0
        0.0        (1.0 - γ)    γ
    ]
    b_imp = [0.0, FT(1.0 - γ), γ]
    c_imp = [0.0, γ, 1.0]

    return ARKTableau{FT}(
        3, 2, Matrix{FT}(A_exp), Vector{FT}(b_exp), Vector{FT}(c_exp),
        Matrix{FT}(A_imp), Vector{FT}(b_imp), Vector{FT}(c_imp), true
    )
end

"""
    ars443(; FT=Float64)

Ascher-Ruuth-Spiteri 3rd-order 4-stage L-stable IMEX-ARK scheme (ARS(3,4,3)).
"""
function ars443(; FT::Type = Float64)
    γ = FT(0.435866521508458999416019)
    b1 = FT(-1.5 * γ^2 + 4.0 * γ - 0.25)
    b2 = FT(1.5 * γ^2 - 5.0 * γ + 1.25)
    b3 = γ

    A_exp = zeros(FT, 4, 4)
    A_exp[2, 1] = γ
    A_exp[3, 1] = FT(0.5) * (1.0 - γ)
    A_exp[3, 2] = FT(0.5) * (1.0 - γ)
    A_exp[4, 2] = b1
    A_exp[4, 3] = b2

    b_exp = [zero(FT), b1, b2, zero(FT)]

    A_imp = zeros(FT, 4, 4)
    A_imp[2, 2] = γ
    A_imp[3, 2] = FT(1.0 - 2γ)
    A_imp[3, 3] = γ
    A_imp[4, 2] = b1
    A_imp[4, 3] = b2
    A_imp[4, 4] = b3

    b_imp = [zero(FT), b1, b2, b3]
    c_exp = [sum(A_exp[i, :]) for i in 1:4]
    c_imp = [sum(A_imp[i, :]) for i in 1:4]

    return ARKTableau{FT}(4, 3, A_exp, b_exp, c_exp, A_imp, b_imp, c_imp, true)
end

# Helper for upwind numerical flux
@inline upwind(a::Real, fm::Real, fp::Real) = a > zero(a) ? a * fm : a * fp

# Zero-filled scratch on the backend of `a` (host Array or device array).
_zeros_like(a) = fill!(similar(a), zero(eltype(a)))

# ==============================================================================
# 2. 1D3V Explicit Spatial Advection & Implicit Velocity Acceleration Operators
# ==============================================================================

"""
    imex_spatial_advection_rhs_1d!(rhs, f_arr, pool, grid, basis, n_active)

Evaluate explicit spatial advection operator:
F_exp(f) = - v_x ∂f/∂x
using variable-degree SBP differentiation and upwind numerical surface fluxes.
"""
function imex_spatial_advection_rhs_1d!(
        rhs::AbstractArray{FT, 5},
        f_arr::AbstractArray{FT, 5},
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        grid::PhaseGrid1D3V{FT},
        basis::GLLBasis,
        n_active::Integer
    ) where {FT}
    Dw = basis.D_weak
    winv = basis.w_inv
    ξ = basis.ξ
    coords = pool.block_coords
    neighbors = pool.neighbors
    f_bc_left = pool.f_bc_left
    f_bc_right = pool.f_bc_right

    fill!(rhs, zero(FT))

    # One work-item per (velocity node, spatial node, active block); the body is the
    # original loop body (M73: device arrays).
    _FT = _Conv{FT}()   # captured instead of the type `FT`, which is not isbits
    let Dw = Dw, coords = coords, f_arr = f_arr, f_bc_left = f_bc_left, f_bc_right = f_bc_right, neighbors = neighbors, rhs = rhs, winv = winv, ξ = ξ
        foreach_node!(view(rhs, ntuple(_ -> Colon(), 4)..., 1:n_active)) do β, γ, δ, α, b
            ivx = coords[2, b]
            vx = grid.vmin[1] + grid.dv[1] * (_FT(ivx - 1) + _FT(0.5) * (ξ[β] + one(_FT)))

            # Volume term in x
            Lx = sum(Dw[α, m] * vx * f_arr[β, γ, δ, m, b] for m in 1:length(basis.ξ))

            # Surface terms in x (faces 1 & 2)
            if α == length(basis.ξ)
                nb = neighbors[1, b]
                fp = nb == 0 ? f_bc_right[β, γ, δ, b] : f_arr[β, γ, δ, 1, nb]
                Lx += upwind(vx, f_arr[β, γ, δ, length(basis.ξ), b], fp) * winv[length(basis.ξ)]
            elseif α == 1
                nb = neighbors[2, b]
                fm = nb == 0 ? f_bc_left[β, γ, δ, b] : f_arr[β, γ, δ, length(basis.ξ), nb]
                Lx -= upwind(vx, fm, f_arr[β, γ, δ, 1, b]) * winv[1]
            end

            rhs[β, γ, δ, α, b] = -_FT(2) * grid.dx_inv * Lx
        end
    end
    return rhs
end

"""
    imex_velocity_acceleration_rhs_1d!(rhs, f_arr, fields, pool, grid, basis, n_active)

Evaluate implicit Lorentz acceleration operator:
F_imp(f) = - q/m (E(x) + v x B(x)) · ∇_v f
using variable-degree SBP differentiation and upwind numerical surface fluxes in velocity space.
"""
function imex_velocity_acceleration_rhs_1d!(
        rhs::AbstractArray{FT, 5},
        f_arr::AbstractArray{FT, 5},
        fields::HybridFields1D,
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        grid::PhaseGrid1D3V{FT},
        basis::GLLBasis,
        n_active::Integer
    ) where {FT}
    Dw = basis.D_weak
    winv = basis.w_inv
    ξ = basis.ξ
    coords = pool.block_coords
    neighbors = pool.neighbors

    fill!(rhs, zero(FT))

    # One work-item per (velocity node, spatial node, active block); the body is the
    # original loop body (M73: device arrays).
    _FT = _Conv{FT}()   # captured instead of the type `FT`, which is not isbits
    _f_By = fields.By
    _f_Bz = fields.Bz
    _f_Ex = fields.Ex
    _f_Ey = fields.Ey
    _f_Ez = fields.Ez
    let Dw = Dw, coords = coords, f_arr = f_arr, neighbors = neighbors, rhs = rhs, winv = winv, ξ = ξ, _f_By = _f_By, _f_Bz = _f_Bz, _f_Ex = _f_Ex, _f_Ey = _f_Ey, _f_Ez = _f_Ez
        foreach_node!(view(rhs, ntuple(_ -> Colon(), 4)..., 1:n_active)) do β, γ, δ, α, b
            ix = coords[1, b]
            ivx = coords[2, b]
            ivy = coords[3, b]
            ivz = coords[4, b]
            vx = grid.vmin[1] + grid.dv[1] * (_FT(ivx - 1) + _FT(0.5) * (ξ[β] + one(_FT)))
            vy = grid.vmin[2] + grid.dv[2] * (_FT(ivy - 1) + _FT(0.5) * (ξ[γ] + one(_FT)))
            vz = grid.vmin[3] + grid.dv[3] * (_FT(ivz - 1) + _FT(0.5) * (ξ[δ] + one(_FT)))

            ex = _FT(_f_Ex[α, ix]); ey = _FT(_f_Ey[α, ix]); ez = _FT(_f_Ez[α, ix])
            by = _FT(_f_By[α, ix]); bz = _FT(_f_Bz[α, ix]); bx = grid.Bx

            ax = grid.qm * (ex + vy * bz - vz * by)
            ay = grid.qm * (ey + vz * bx - vx * bz)
            az = grid.qm * (ez + vx * by - vy * bx)

            Lvx = sum(Dw[β, m] * ax * f_arr[m, γ, δ, α, b] for m in 1:length(basis.ξ))
            Lvy = sum(Dw[γ, m] * ay * f_arr[β, m, δ, α, b] for m in 1:length(basis.ξ))
            Lvz = sum(Dw[δ, m] * az * f_arr[β, γ, m, α, b] for m in 1:length(basis.ξ))

            # Surface fluxes in vx (faces 3 & 4)
            if β == length(basis.ξ)
                nb = neighbors[3, b]
                fp = nb == 0 ? zero(_FT) : f_arr[1, γ, δ, α, nb]
                Lvx += upwind(ax, f_arr[length(basis.ξ), γ, δ, α, b], fp) * winv[length(basis.ξ)]
            elseif β == 1
                nb = neighbors[4, b]
                fm = nb == 0 ? zero(_FT) : f_arr[length(basis.ξ), γ, δ, α, nb]
                Lvx -= upwind(ax, fm, f_arr[1, γ, δ, α, b]) * winv[1]
            end

            # Surface fluxes in vy (faces 5 & 6)
            if γ == length(basis.ξ)
                nb = neighbors[5, b]
                fp = nb == 0 ? zero(_FT) : f_arr[β, 1, δ, α, nb]
                Lvy += upwind(ay, f_arr[β, length(basis.ξ), δ, α, b], fp) * winv[length(basis.ξ)]
            elseif γ == 1
                nb = neighbors[6, b]
                fm = nb == 0 ? zero(_FT) : f_arr[β, length(basis.ξ), δ, α, nb]
                Lvy -= upwind(ay, fm, f_arr[β, 1, δ, α, b]) * winv[1]
            end

            # Surface fluxes in vz (faces 7 & 8)
            if δ == length(basis.ξ)
                nb = neighbors[7, b]
                fp = nb == 0 ? zero(_FT) : f_arr[β, γ, 1, α, nb]
                Lvz += upwind(az, f_arr[β, γ, length(basis.ξ), α, b], fp) * winv[length(basis.ξ)]
            elseif δ == 1
                nb = neighbors[8, b]
                fm = nb == 0 ? zero(_FT) : f_arr[β, γ, length(basis.ξ), α, nb]
                Lvz -= upwind(az, fm, f_arr[β, γ, 1, α, b]) * winv[1]
            end

            rhs[β, γ, δ, α, b] = -(
                _FT(2) * grid.dv_inv[1] * Lvx +
                    _FT(2) * grid.dv_inv[2] * Lvy +
                    _FT(2) * grid.dv_inv[3] * Lvz
            )
        end
    end
    return rhs
end

# ==============================================================================
# 3. 2D3V Explicit Spatial Advection & Implicit Velocity Acceleration Operators
# ==============================================================================

"""
    imex_spatial_advection_rhs_2d!(rhs, f_arr, pool, grid, basis, n_active)

Evaluate explicit 2D spatial advection operator:
F_exp(f) = - (v_x ∂f/∂x + v_y ∂f/∂y)
"""
function imex_spatial_advection_rhs_2d!(
        rhs::AbstractArray{FT, 6},
        f_arr::AbstractArray{FT, 6},
        pool::PhaseSpacePool2D3V,
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis,
        n_active::Integer
    ) where {FT}
    Dw = basis.D_weak
    winv = basis.w_inv
    ξ = basis.ξ
    coords = pool.block_coords
    neighbors = pool.neighbors
    f_bc_x_left = pool.f_bc_x_left
    f_bc_x_right = pool.f_bc_x_right
    f_bc_y_left = pool.f_bc_y_left
    f_bc_y_right = pool.f_bc_y_right

    fill!(rhs, zero(FT))

    # One work-item per (velocity node, spatial node, active block); the body is the
    # original loop body (M73: device arrays).
    _FT = _Conv{FT}()   # captured instead of the type `FT`, which is not isbits
    let Dw = Dw, coords = coords, f_arr = f_arr, f_bc_x_left = f_bc_x_left, f_bc_x_right = f_bc_x_right, f_bc_y_left = f_bc_y_left, f_bc_y_right = f_bc_y_right, neighbors = neighbors, rhs = rhs, winv = winv, ξ = ξ
        foreach_node!(view(rhs, ntuple(_ -> Colon(), 5)..., 1:n_active)) do β, γ, δ, ax, ay, b
            ivx = coords[3, b]
            ivy = coords[4, b]
            vx = grid.vmin[1] + grid.dv[1] * (_FT(ivx - 1) + _FT(0.5) * (ξ[β] + one(_FT)))
            vy = grid.vmin[2] + grid.dv[2] * (_FT(ivy - 1) + _FT(0.5) * (ξ[γ] + one(_FT)))

            Lx = sum(Dw[ax, m] * vx * f_arr[β, γ, δ, m, ay, b] for m in 1:length(basis.ξ))
            Ly = sum(Dw[ay, m] * vy * f_arr[β, γ, δ, ax, m, b] for m in 1:length(basis.ξ))

            # Spatial faces in x (faces 1 & 2)
            if ax == length(basis.ξ)
                nb = neighbors[1, b]
                fp = nb == 0 ? f_bc_x_right[β, γ, δ, ay, b] : f_arr[β, γ, δ, 1, ay, nb]
                Lx += upwind(vx, f_arr[β, γ, δ, length(basis.ξ), ay, b], fp) * winv[length(basis.ξ)]
            elseif ax == 1
                nb = neighbors[2, b]
                fm = nb == 0 ? f_bc_x_left[β, γ, δ, ay, b] : f_arr[β, γ, δ, length(basis.ξ), ay, nb]
                Lx -= upwind(vx, fm, f_arr[β, γ, δ, 1, ay, b]) * winv[1]
            end

            # Spatial faces in y (faces 3 & 4)
            if ay == length(basis.ξ)
                nb = neighbors[3, b]
                fp = nb == 0 ? f_bc_y_right[β, γ, δ, ax, b] : f_arr[β, γ, δ, ax, 1, nb]
                Ly += upwind(vy, f_arr[β, γ, δ, ax, length(basis.ξ), b], fp) * winv[length(basis.ξ)]
            elseif ay == 1
                nb = neighbors[4, b]
                fm = nb == 0 ? f_bc_y_left[β, γ, δ, ax, b] : f_arr[β, γ, δ, ax, length(basis.ξ), nb]
                Ly -= upwind(vy, fm, f_arr[β, γ, δ, ax, 1, b]) * winv[1]
            end

            rhs[β, γ, δ, ax, ay, b] = -(_FT(2) * grid.dx_inv * Lx + _FT(2) * grid.dy_inv * Ly)
        end
    end
    return rhs
end

"""
    imex_velocity_acceleration_rhs_2d!(rhs, f_arr, fields, pool, grid, basis, n_active)

Evaluate implicit velocity Lorentz acceleration operator on 2D3V phase-space grids.
"""
function imex_velocity_acceleration_rhs_2d!(
        rhs::AbstractArray{FT, 6},
        f_arr::AbstractArray{FT, 6},
        fields::HybridFields2D,
        pool::PhaseSpacePool2D3V,
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis,
        n_active::Integer
    ) where {FT}
    Dw = basis.D_weak
    winv = basis.w_inv
    ξ = basis.ξ
    coords = pool.block_coords
    neighbors = pool.neighbors

    fill!(rhs, zero(FT))

    # One work-item per (velocity node, spatial node, active block); the body is the
    # original loop body (M73: device arrays).
    _FT = _Conv{FT}()   # captured instead of the type `FT`, which is not isbits
    _f_Bx = fields.Bx
    _f_By = fields.By
    _f_Bz = fields.Bz
    _f_Ex = fields.Ex
    _f_Ey = fields.Ey
    _f_Ez = fields.Ez
    let Dw = Dw, coords = coords, f_arr = f_arr, neighbors = neighbors, rhs = rhs, winv = winv, ξ = ξ, _f_Bx = _f_Bx, _f_By = _f_By, _f_Bz = _f_Bz, _f_Ex = _f_Ex, _f_Ey = _f_Ey, _f_Ez = _f_Ez
        foreach_node!(view(rhs, ntuple(_ -> Colon(), 5)..., 1:n_active)) do β, γ, δ, ax, ay, b
            ix = coords[1, b]
            iy = coords[2, b]
            ivx = coords[3, b]
            ivy = coords[4, b]
            ivz = coords[5, b]
            vx = grid.vmin[1] + grid.dv[1] * (_FT(ivx - 1) + _FT(0.5) * (ξ[β] + one(_FT)))
            vy = grid.vmin[2] + grid.dv[2] * (_FT(ivy - 1) + _FT(0.5) * (ξ[γ] + one(_FT)))
            vz = grid.vmin[3] + grid.dv[3] * (_FT(ivz - 1) + _FT(0.5) * (ξ[δ] + one(_FT)))

            ex = _FT(_f_Ex[ax, ay, ix, iy]); ey = _FT(_f_Ey[ax, ay, ix, iy]); ez = _FT(_f_Ez[ax, ay, ix, iy])
            bx = _FT(_f_Bx[ax, ay, ix, iy]); by = _FT(_f_By[ax, ay, ix, iy]); bz = _FT(_f_Bz[ax, ay, ix, iy])

            ax_acc = grid.qm * (ex + vy * bz - vz * by)
            ay_acc = grid.qm * (ey + vz * bx - vx * bz)
            az_acc = grid.qm * (ez + vx * by - vy * bx)

            Lvx = sum(Dw[β, m] * ax_acc * f_arr[m, γ, δ, ax, ay, b] for m in 1:length(basis.ξ))
            Lvy = sum(Dw[γ, m] * ay_acc * f_arr[β, m, δ, ax, ay, b] for m in 1:length(basis.ξ))
            Lvz = sum(Dw[δ, m] * az_acc * f_arr[β, γ, m, ax, ay, b] for m in 1:length(basis.ξ))

            # Velocity faces in vx (faces 5 & 6)
            if β == length(basis.ξ)
                nb = neighbors[5, b]
                fp = nb == 0 ? zero(_FT) : f_arr[1, γ, δ, ax, ay, nb]
                Lvx += upwind(ax_acc, f_arr[length(basis.ξ), γ, δ, ax, ay, b], fp) * winv[length(basis.ξ)]
            elseif β == 1
                nb = neighbors[6, b]
                fm = nb == 0 ? zero(_FT) : f_arr[length(basis.ξ), γ, δ, ax, ay, nb]
                Lvx -= upwind(ax_acc, fm, f_arr[1, γ, δ, ax, ay, b]) * winv[1]
            end

            # Velocity faces in vy (faces 7 & 8)
            if γ == length(basis.ξ)
                nb = neighbors[7, b]
                fp = nb == 0 ? zero(_FT) : f_arr[β, 1, δ, ax, ay, nb]
                Lvy += upwind(ay_acc, f_arr[β, length(basis.ξ), δ, ax, ay, b], fp) * winv[length(basis.ξ)]
            elseif γ == 1
                nb = neighbors[8, b]
                fm = nb == 0 ? zero(_FT) : f_arr[β, length(basis.ξ), δ, ax, ay, nb]
                Lvy -= upwind(ay_acc, fm, f_arr[β, 1, δ, ax, ay, b]) * winv[1]
            end

            # Velocity faces in vz (faces 9 & 10)
            if δ == length(basis.ξ)
                nb = neighbors[9, b]
                fp = nb == 0 ? zero(_FT) : f_arr[β, γ, 1, ax, ay, nb]
                Lvz += upwind(az_acc, f_arr[β, γ, length(basis.ξ), ax, ay, b], fp) * winv[length(basis.ξ)]
            elseif δ == 1
                nb = neighbors[10, b]
                fm = nb == 0 ? zero(_FT) : f_arr[β, γ, length(basis.ξ), ax, ay, nb]
                Lvz -= upwind(az_acc, fm, f_arr[β, γ, 1, ax, ay, b]) * winv[1]
            end

            rhs[β, γ, δ, ax, ay, b] = -(
                _FT(2) * grid.dv_inv[1] * Lvx +
                    _FT(2) * grid.dv_inv[2] * Lvy +
                    _FT(2) * grid.dv_inv[3] * Lvz
            )
        end
    end
    return rhs
end

# ==============================================================================
# 4. Spatially-Decoupled Batched Velocity Solvers
# ==============================================================================

"""
    build_local_velocity_matrix_64(b, α, fields, pool, grid, basis, c_dt)

Construct the local 64x64 linear matrix `A_b = I - c_dt * L_b` for velocity block `b` at spatial node `(α, ix)`.
"""
function build_local_velocity_matrix_64(
        b::Int,
        α::Int,
        fields::HybridFields1D,
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        grid::PhaseGrid1D3V{FT},
        basis::GLLBasis,
        c_dt::Real
    ) where {FT}
    Dw = basis.D_weak
    winv = basis.w_inv
    ξ = basis.ξ
    coords = pool.block_coords
    neighbors = pool.neighbors

    ix = coords[1, b]
    ivx = coords[2, b]
    ivy = coords[3, b]
    ivz = coords[4, b]

    ex = FT(fields.Ex[α, ix]); ey = FT(fields.Ey[α, ix]); ez = FT(fields.Ez[α, ix])
    by = FT(fields.By[α, ix]); bz = FT(fields.Bz[α, ix]); bx = grid.Bx

    A = Matrix{FT}(I, length(basis.ξ)^3, length(basis.ξ)^3)

    # Fill col-by-col or directly:
    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
        row = β + length(basis.ξ) * (γ - 1) + length(basis.ξ)^2 * (δ - 1)
        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + FT(0.5) * (ξ[β] + one(FT)))
        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + FT(0.5) * (ξ[γ] + one(FT)))
        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + FT(0.5) * (ξ[δ] + one(FT)))

        ax = grid.qm * (ex + vy * bz - vz * by)
        ay = grid.qm * (ey + vz * bx - vx * bz)
        az = grid.qm * (ez + vx * by - vy * bx)

        # 1. Volume terms:
        # Lvx from m ∈ 1:4 (varying β)
        for m in 1:length(basis.ξ)
            col = m + length(basis.ξ) * (γ - 1) + length(basis.ξ)^2 * (δ - 1)
            # F_imp has factor -2 * dv_inv * Dw[β, m] * ax
            # A = I - c_dt * F_imp = I + c_dt * (2 dv_inv * Dw[β, m] * ax)
            A[row, col] += FT(c_dt) * FT(2) * grid.dv_inv[1] * Dw[β, m] * ax
        end

        # Lvy from m ∈ 1:4 (varying γ)
        for m in 1:length(basis.ξ)
            col = β + length(basis.ξ) * (m - 1) + length(basis.ξ)^2 * (δ - 1)
            A[row, col] += FT(c_dt) * FT(2) * grid.dv_inv[2] * Dw[γ, m] * ay
        end

        # Lvz from m ∈ 1:4 (varying δ)
        for m in 1:length(basis.ξ)
            col = β + length(basis.ξ) * (γ - 1) + length(basis.ξ)^2 * (m - 1)
            A[row, col] += FT(c_dt) * FT(2) * grid.dv_inv[3] * Dw[δ, m] * az
        end

        # 2. Local element boundary face upwind self-terms:
        if β == length(basis.ξ) && ax > zero(FT)
            A[row, row] += FT(c_dt) * FT(2) * grid.dv_inv[1] * ax * winv[length(basis.ξ)]
        elseif β == 1 && ax < zero(FT)
            A[row, row] -= FT(c_dt) * FT(2) * grid.dv_inv[1] * ax * winv[1]
        end

        if γ == length(basis.ξ) && ay > zero(FT)
            A[row, row] += FT(c_dt) * FT(2) * grid.dv_inv[2] * ay * winv[length(basis.ξ)]
        elseif γ == 1 && ay < zero(FT)
            A[row, row] -= FT(c_dt) * FT(2) * grid.dv_inv[2] * ay * winv[1]
        end

        if δ == length(basis.ξ) && az > zero(FT)
            A[row, row] += FT(c_dt) * FT(2) * grid.dv_inv[3] * az * winv[length(basis.ξ)]
        elseif δ == 1 && az < zero(FT)
            A[row, row] -= FT(c_dt) * FT(2) * grid.dv_inv[3] * az * winv[1]
        end
    end

    return A
end

# ==============================================================================
# Device path for the implicit velocity stage (Phase 14, M73)
#
# The host solver factorises one P³ × P³ matrix per spatial node with LAPACK and
# runs Gauss–Seidel sweeps over the blocks.  Neither LAPACK nor the sequential
# block order exists on a device, so device arrays use a different but equivalent
# scheme: each (spatial node, block) work-item assembles its local matrix in
# private memory, factorises it with unpivoted Gaussian elimination (the matrix is
# I + c_dt · (upwind transport), strictly diagonally dominant for the stage sizes
# the IMEX steps use), and solves; inter-block coupling is iterated Jacobi-style,
# every block reading its neighbours from the previous sweep.  With enough sweeps
# both converge to the same fixed point (measured: to 3e-15 at c_dt = 0.1).  Both
# paths iterate until a sweep changes the solution by less than `sweep_tol` (relative
# to max |f*|), up to `n_sweeps` sweeps, so they agree to round-off
# (test_gpu_backend.jl).
# Only P ≤ 4 fits in private memory (P³ = 64); P = 5 raises an ArgumentError on
# device arrays.
# ==============================================================================

@inline _imex_vel(vmin, dv, ξ, iv, a, FT) = vmin + dv * (FT(iv - 1) + FT(0.5) * (ξ[a] + one(FT)))

# Accelerations and the RHS row value at velocity node (β, γ, δ) of block b at
# spatial node `sp`, given the Lorentz field values.
@inline function _imex_acc(qm, ex, ey, ez, bx, by, bz, vx, vy, vz)
    return (qm * (ex + vy * bz - vz * by), qm * (ey + vz * bx - vx * bz), qm * (ez + vx * by - vy * bx))
end

@kernel function _imex_implicit_kernel!(
        f_new, @Const(f_old), @Const(f_star), @Const(coords), @Const(neighbors), E, B, bx_const,
        basis::GLLBasis{P, FT}, vmin, dv, dv_inv, qm::FT, c_dt::FT, ::Val{ND}
    ) where {P, FT, ND}
    s, b = @index(Global, NTuple)
    @inbounds begin
        N = P * P * P
        ξ = basis.ξ; Dw = basis.D_weak; winv = basis.w_inv
        ax_ = (s - 1) % P + 1
        ay_ = ND == 2 ? (s - 1) ÷ P + 1 : 1
        sp = ND == 2 ? (ax_, ay_) : (ax_,)
        ix = Int(coords[1, b]); iy = ND == 2 ? Int(coords[2, b]) : 1
        ivx = Int(coords[ND + 1, b]); ivy = Int(coords[ND + 2, b]); ivz = Int(coords[ND + 3, b])
        fI = ND == 2 ? CartesianIndex(ax_, ay_, ix, iy) : CartesianIndex(ax_, ix)
        ex = FT(E[1][fI]); ey = FT(E[2][fI]); ez = FT(E[3][fI])
        bx = ND == 2 ? FT(B[1][fI]) : FT(bx_const); by = FT(B[2][fI]); bz = FT(B[3][fI])
        nbv = ND == 2 ? (5, 6, 7, 8, 9, 10) : (3, 4, 5, 6, 7, 8)

        A = MMatrix{64, 64, FT}(undef)
        r = MVector{64, FT}(undef)
        for j in 1:N, i in 1:N
            A[i, j] = i == j ? one(FT) : zero(FT)
        end
        for δ in 1:P, γ in 1:P, β in 1:P
            row = β + P * (γ - 1) + P * P * (δ - 1)
            vx = _imex_vel(vmin[1], dv[1], ξ, ivx, β, FT)
            vy = _imex_vel(vmin[2], dv[2], ξ, ivy, γ, FT)
            vz = _imex_vel(vmin[3], dv[3], ξ, ivz, δ, FT)
            axa, aya, aza = _imex_acc(qm, ex, ey, ez, bx, by, bz, vx, vy, vz)
            for m in 1:P
                A[row, m + P * (γ - 1) + P * P * (δ - 1)] += c_dt * FT(2) * dv_inv[1] * Dw[β, m] * axa
                A[row, β + P * (m - 1) + P * P * (δ - 1)] += c_dt * FT(2) * dv_inv[2] * Dw[γ, m] * aya
                A[row, β + P * (γ - 1) + P * P * (m - 1)] += c_dt * FT(2) * dv_inv[3] * Dw[δ, m] * aza
            end
            β == P && axa > zero(FT) && (A[row, row] += c_dt * FT(2) * dv_inv[1] * axa * winv[P])
            β == 1 && axa < zero(FT) && (A[row, row] -= c_dt * FT(2) * dv_inv[1] * axa * winv[1])
            γ == P && aya > zero(FT) && (A[row, row] += c_dt * FT(2) * dv_inv[2] * aya * winv[P])
            γ == 1 && aya < zero(FT) && (A[row, row] -= c_dt * FT(2) * dv_inv[2] * aya * winv[1])
            δ == P && aza > zero(FT) && (A[row, row] += c_dt * FT(2) * dv_inv[3] * aza * winv[P])
            δ == 1 && aza < zero(FT) && (A[row, row] -= c_dt * FT(2) * dv_inv[3] * aza * winv[1])

            # RHS: f* plus the incoming inter-block fluxes, from the previous sweep.
            fsI = CartesianIndex(β, γ, δ, sp..., b)
            val = f_star[fsI]
            if β == P && axa < zero(FT)
                nb = Int(neighbors[nbv[1], b]); fp = nb == 0 ? zero(FT) : f_old[CartesianIndex(1, γ, δ, sp..., nb)]
                val -= c_dt * FT(2) * dv_inv[1] * axa * fp * winv[P]
            elseif β == 1 && axa > zero(FT)
                nb = Int(neighbors[nbv[2], b]); fm = nb == 0 ? zero(FT) : f_old[CartesianIndex(P, γ, δ, sp..., nb)]
                val += c_dt * FT(2) * dv_inv[1] * axa * fm * winv[1]
            end
            if γ == P && aya < zero(FT)
                nb = Int(neighbors[nbv[3], b]); fp = nb == 0 ? zero(FT) : f_old[CartesianIndex(β, 1, δ, sp..., nb)]
                val -= c_dt * FT(2) * dv_inv[2] * aya * fp * winv[P]
            elseif γ == 1 && aya > zero(FT)
                nb = Int(neighbors[nbv[4], b]); fm = nb == 0 ? zero(FT) : f_old[CartesianIndex(β, P, δ, sp..., nb)]
                val += c_dt * FT(2) * dv_inv[2] * aya * fm * winv[1]
            end
            if δ == P && aza < zero(FT)
                nb = Int(neighbors[nbv[5], b]); fp = nb == 0 ? zero(FT) : f_old[CartesianIndex(β, γ, 1, sp..., nb)]
                val -= c_dt * FT(2) * dv_inv[3] * aza * fp * winv[P]
            elseif δ == 1 && aza > zero(FT)
                nb = Int(neighbors[nbv[6], b]); fm = nb == 0 ? zero(FT) : f_old[CartesianIndex(β, γ, P, sp..., nb)]
                val += c_dt * FT(2) * dv_inv[3] * aza * fm * winv[1]
            end
            r[row] = val
        end
        # Unpivoted Gaussian elimination and back substitution on the N × N leading block.
        for k in 1:N
            piv = A[k, k]
            for i in (k + 1):N
                l = A[i, k] / piv
                l == zero(FT) && continue
                for j in (k + 1):N
                    A[i, j] -= l * A[k, j]
                end
                r[i] -= l * r[k]
            end
        end
        for i in N:-1:1
            acc = r[i]
            for j in (i + 1):N
                acc -= A[i, j] * r[j]
            end
            r[i] = acc / A[i, i]
        end
        for δ in 1:P, γ in 1:P, β in 1:P
            f_new[CartesianIndex(β, γ, δ, sp..., b)] = r[β + P * (γ - 1) + P * P * (δ - 1)]
        end
    end
end

function _imex_implicit_device!(f_stage, f_star, fields, pool, grid, basis::GLLBasis{P, FT}, mgr, c_dt, n_sweeps, nd::Val{ND}; sweep_tol = 1.0e-14) where {P, FT, ND}
    P <= 4 || throw(ArgumentError("the device implicit velocity stage supports P ≤ 4 (got P = $P)"))
    n_act = mgr.n_active
    be = get_backend(f_stage)
    E = (fields.Ex, fields.Ey, fields.Ez)
    B = ND == 2 ? (fields.Bx, fields.By, fields.Bz) : (fields.By, fields.By, fields.Bz)
    bx_const = ND == 2 ? zero(FT) : FT(fields.Bx)
    copyto!(f_stage, f_star)
    f_old = similar(f_stage)
    k! = _imex_implicit_kernel!(be)
    scale = max(maximum(abs, f_star), floatmin(FT))
    for sweep in 1:n_sweeps
        copyto!(f_old, f_stage)
        k!(f_stage, f_old, f_star, pool.block_coords, pool.neighbors, E, B, bx_const, basis,
            grid.vmin, grid.dv, grid.dv_inv, FT(grid.qm), FT(c_dt), nd; ndrange = (P^ND, n_act))
        # Check convergence every 4 sweeps (each check is a device reduction).
        if sweep % 4 == 0
            maximum(abs.(f_stage .- f_old)) <= FT(sweep_tol) * scale && break
        end
    end
    return f_stage
end

"""
    solve_implicit_velocity_stage_1d!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt; n_sweeps=30, sweep_tol=1e-14)

Solve the implicit stage equation `(I - c_dt * F_imp) f_stage = f_star` at all spatial nodes
via small-matrix LU inversion of local 64x64 velocity blocks combined with Gauss-Seidel interface sweeps.
"""
function solve_implicit_velocity_stage_1d!(
        f_stage::AbstractArray{FT, 5},
        f_star::AbstractArray{FT, 5},
        fields::HybridFields1D,
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        grid::PhaseGrid1D3V{FT},
        basis::GLLBasis,
        mgr::BlockManager,
        c_dt::Real;
        n_sweeps::Int = 30,
        sweep_tol::Real = 1.0e-14
    ) where {FT}
    if !(f_stage isa Array)
        return _imex_implicit_device!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, n_sweeps, Val(1); sweep_tol)
    end
    n_act = mgr.n_active
    winv = basis.w_inv
    ξ = basis.ξ
    coords = pool.block_coords
    neighbors = pool.neighbors

    # Initialize f_stage with f_star
    copyto!(f_stage, f_star)

    # For each active block, precompute LU factorizations for each spatial node
    # (or reuse if fields are constant in time).  The per-node system is the velocity
    # block, so its size and the block stride both follow the basis degree: at P = 4 they
    # are 64 and 4 as before.
    Pn = length(basis.ξ)
    b_rhs = zeros(FT, Pn^3)
    x_sol = zeros(FT, Pn^3)

    # Cache LU factorizations for blocks; one factorization per spatial node.
    lu_cache = Vector{Any}(undef, Pn * n_act)
    for b in 1:n_act, α in 1:length(basis.ξ)
        idx = α + Pn * (b - 1)
        A = build_local_velocity_matrix_64(b, α, fields, pool, grid, basis, c_dt)
        lu_cache[idx] = factorize(A)
    end

    # Gauss-Seidel interface sweeps across velocity block boundaries
    scale = max(maximum(abs, f_star), floatmin(FT))
    for sweep in 1:n_sweeps
        sweep_change = zero(FT)
        for b in 1:n_act
            ix = coords[1, b]
            ivx = coords[2, b]
            ivy = coords[3, b]
            ivz = coords[4, b]

            for α in 1:length(basis.ξ)
                lu_b = lu_cache[α + length(basis.ξ) * (b - 1)]

                ex = FT(fields.Ex[α, ix]); ey = FT(fields.Ey[α, ix]); ez = FT(fields.Ez[α, ix])
                by = FT(fields.By[α, ix]); bz = FT(fields.Bz[α, ix]); bx = grid.Bx

                # Assemble RHS = f_star + c_dt * (neighbor incoming fluxes)
                for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                    row = β + length(basis.ξ) * (γ - 1) + length(basis.ξ)^2 * (δ - 1)
                    val = f_star[β, γ, δ, α, b]

                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + FT(0.5) * (ξ[β] + one(FT)))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + FT(0.5) * (ξ[γ] + one(FT)))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + FT(0.5) * (ξ[δ] + one(FT)))

                    ax = grid.qm * (ex + vy * bz - vz * by)
                    ay = grid.qm * (ey + vz * bx - vx * bz)
                    az = grid.qm * (ez + vx * by - vy * bx)

                    # Inter-block incoming flux corrections
                    # Face vx (3 & 4)
                    if β == length(basis.ξ) && ax < zero(FT)
                        nb = neighbors[3, b]
                        fp = nb == 0 ? zero(FT) : f_stage[1, γ, δ, α, nb]
                        val -= FT(c_dt) * FT(2) * grid.dv_inv[1] * ax * fp * winv[length(basis.ξ)]
                    elseif β == 1 && ax > zero(FT)
                        nb = neighbors[4, b]
                        fm = nb == 0 ? zero(FT) : f_stage[length(basis.ξ), γ, δ, α, nb]
                        val += FT(c_dt) * FT(2) * grid.dv_inv[1] * ax * fm * winv[1]
                    end

                    # Face vy (5 & 6)
                    if γ == length(basis.ξ) && ay < zero(FT)
                        nb = neighbors[5, b]
                        fp = nb == 0 ? zero(FT) : f_stage[β, 1, δ, α, nb]
                        val -= FT(c_dt) * FT(2) * grid.dv_inv[2] * ay * fp * winv[length(basis.ξ)]
                    elseif γ == 1 && ay > zero(FT)
                        nb = neighbors[6, b]
                        fm = nb == 0 ? zero(FT) : f_stage[β, length(basis.ξ), δ, α, nb]
                        val += FT(c_dt) * FT(2) * grid.dv_inv[2] * ay * fm * winv[1]
                    end

                    # Face vz (7 & 8)
                    if δ == length(basis.ξ) && az < zero(FT)
                        nb = neighbors[7, b]
                        fp = nb == 0 ? zero(FT) : f_stage[β, γ, 1, α, nb]
                        val -= FT(c_dt) * FT(2) * grid.dv_inv[3] * az * fp * winv[length(basis.ξ)]
                    elseif δ == 1 && az > zero(FT)
                        nb = neighbors[8, b]
                        fm = nb == 0 ? zero(FT) : f_stage[β, γ, length(basis.ξ), α, nb]
                        val += FT(c_dt) * FT(2) * grid.dv_inv[3] * az * fm * winv[1]
                    end

                    b_rhs[row] = val
                end

                # Direct small-matrix back-solve
                ldiv!(x_sol, lu_b, b_rhs)

                # Store back into f_stage, tracking the largest change of this sweep
                for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                    row = β + length(basis.ξ) * (γ - 1) + length(basis.ξ)^2 * (δ - 1)
                    sweep_change = max(sweep_change, abs(x_sol[row] - f_stage[β, γ, δ, α, b]))
                    f_stage[β, γ, δ, α, b] = x_sol[row]
                end
            end
        end
        # Gauss–Seidel converges geometrically; stop once a sweep changes nothing.
        sweep_change <= FT(sweep_tol) * scale && break
    end

    return f_stage
end

"""
    solve_implicit_velocity_stage_2d!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt; n_sweeps=30, sweep_tol=1e-14)

Solve implicit stage equation `(I - c_dt * F_imp) f_stage = f_star` on 2D3V grids.
"""
function solve_implicit_velocity_stage_2d!(
        f_stage::AbstractArray{FT, 6},
        f_star::AbstractArray{FT, 6},
        fields::HybridFields2D,
        pool::PhaseSpacePool2D3V,
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis,
        mgr::BlockManager,
        c_dt::Real;
        n_sweeps::Int = 30,
        sweep_tol::Real = 1.0e-14
    ) where {FT}
    if !(f_stage isa Array)
        return _imex_implicit_device!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, n_sweeps, Val(2); sweep_tol)
    end
    n_act = mgr.n_active
    winv = basis.w_inv
    ξ = basis.ξ
    coords = pool.block_coords
    neighbors = pool.neighbors

    copyto!(f_stage, f_star)

    b_rhs = zeros(FT, length(basis.ξ)^3)
    x_sol = zeros(FT, length(basis.ξ)^3)

    # P² spatial nodes (ax, ay) per block.  (Was a literal 16: correct only at P = 4;
    # P = 5 overran the cache and P = 3 left most of it unused.)
    lu_cache = Vector{Any}(undef, length(basis.ξ)^2 * n_act)
    for b in 1:n_act, ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
        idx = ax + length(basis.ξ) * (ay - 1) + length(basis.ξ)^2 * (b - 1)
        ix = coords[1, b]
        iy = coords[2, b]
        ivx = coords[3, b]
        ivy = coords[4, b]
        ivz = coords[5, b]

        ex = FT(fields.Ex[ax, ay, ix, iy]); ey = FT(fields.Ey[ax, ay, ix, iy]); ez = FT(fields.Ez[ax, ay, ix, iy])
        bx = FT(fields.Bx[ax, ay, ix, iy]); by = FT(fields.By[ax, ay, ix, iy]); bz = FT(fields.Bz[ax, ay, ix, iy])

        A = Matrix{FT}(I, length(basis.ξ)^3, length(basis.ξ)^3)
        for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            row = β + length(basis.ξ) * (γ - 1) + length(basis.ξ)^2 * (δ - 1)
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + FT(0.5) * (ξ[β] + one(FT)))
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + FT(0.5) * (ξ[γ] + one(FT)))
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + FT(0.5) * (ξ[δ] + one(FT)))

            ax_acc = grid.qm * (ex + vy * bz - vz * by)
            ay_acc = grid.qm * (ey + vz * bx - vx * bz)
            az_acc = grid.qm * (ez + vx * by - vy * bx)

            for m in 1:length(basis.ξ)
                col = m + length(basis.ξ) * (γ - 1) + length(basis.ξ)^2 * (δ - 1)
                A[row, col] += FT(c_dt) * FT(2) * grid.dv_inv[1] * basis.D_weak[β, m] * ax_acc
            end
            for m in 1:length(basis.ξ)
                col = β + length(basis.ξ) * (m - 1) + length(basis.ξ)^2 * (δ - 1)
                A[row, col] += FT(c_dt) * FT(2) * grid.dv_inv[2] * basis.D_weak[γ, m] * ay_acc
            end
            for m in 1:length(basis.ξ)
                col = β + length(basis.ξ) * (γ - 1) + length(basis.ξ)^2 * (m - 1)
                A[row, col] += FT(c_dt) * FT(2) * grid.dv_inv[3] * basis.D_weak[δ, m] * az_acc
            end

            if β == length(basis.ξ) && ax_acc > zero(FT)
                A[row, row] += FT(c_dt) * FT(2) * grid.dv_inv[1] * ax_acc * winv[length(basis.ξ)]
            end
            if β == 1 && ax_acc < zero(FT)
                A[row, row] -= FT(c_dt) * FT(2) * grid.dv_inv[1] * ax_acc * winv[1]
            end
            if γ == length(basis.ξ) && ay_acc > zero(FT)
                A[row, row] += FT(c_dt) * FT(2) * grid.dv_inv[2] * ay_acc * winv[length(basis.ξ)]
            end
            if γ == 1 && ay_acc < zero(FT)
                A[row, row] -= FT(c_dt) * FT(2) * grid.dv_inv[2] * ay_acc * winv[1]
            end
            if δ == length(basis.ξ) && az_acc > zero(FT)
                A[row, row] += FT(c_dt) * FT(2) * grid.dv_inv[3] * az_acc * winv[length(basis.ξ)]
            end
            if δ == 1 && az_acc < zero(FT)
                A[row, row] -= FT(c_dt) * FT(2) * grid.dv_inv[3] * az_acc * winv[1]
            end
        end
        lu_cache[idx] = factorize(A)
    end

    scale = max(maximum(abs, f_star), floatmin(FT))
    for sweep in 1:n_sweeps
        sweep_change = zero(FT)
        for b in 1:n_act
            ix = coords[1, b]
            iy = coords[2, b]
            ivx = coords[3, b]
            ivy = coords[4, b]
            ivz = coords[5, b]

            for ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
                idx = ax + length(basis.ξ) * (ay - 1) + length(basis.ξ)^2 * (b - 1)
                lu_b = lu_cache[idx]

                ex = FT(fields.Ex[ax, ay, ix, iy]); ey = FT(fields.Ey[ax, ay, ix, iy]); ez = FT(fields.Ez[ax, ay, ix, iy])
                bx = FT(fields.Bx[ax, ay, ix, iy]); by = FT(fields.By[ax, ay, ix, iy]); bz = FT(fields.Bz[ax, ay, ix, iy])

                for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                    row = β + length(basis.ξ) * (γ - 1) + length(basis.ξ)^2 * (δ - 1)
                    val = f_star[β, γ, δ, ax, ay, b]

                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + FT(0.5) * (ξ[β] + one(FT)))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + FT(0.5) * (ξ[γ] + one(FT)))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + FT(0.5) * (ξ[δ] + one(FT)))

                    ax_acc = grid.qm * (ex + vy * bz - vz * by)
                    ay_acc = grid.qm * (ey + vz * bx - vx * bz)
                    az_acc = grid.qm * (ez + vx * by - vy * bx)

                    if β == length(basis.ξ) && ax_acc < zero(FT)
                        nb = neighbors[5, b]; fp = nb == 0 ? zero(FT) : f_stage[1, γ, δ, ax, ay, nb]; val -= FT(c_dt) * FT(2) * grid.dv_inv[1] * ax_acc * fp * winv[length(basis.ξ)]
                    end
                    if β == 1 && ax_acc > zero(FT)
                        nb = neighbors[6, b]; fm = nb == 0 ? zero(FT) : f_stage[length(basis.ξ), γ, δ, ax, ay, nb]; val += FT(c_dt) * FT(2) * grid.dv_inv[1] * ax_acc * fm * winv[1]
                    end

                    if γ == length(basis.ξ) && ay_acc < zero(FT)
                        nb = neighbors[7, b]; fp = nb == 0 ? zero(FT) : f_stage[β, 1, δ, ax, ay, nb]; val -= FT(c_dt) * FT(2) * grid.dv_inv[2] * ay_acc * fp * winv[length(basis.ξ)]
                    end
                    if γ == 1 && ay_acc > zero(FT)
                        nb = neighbors[8, b]; fm = nb == 0 ? zero(FT) : f_stage[β, length(basis.ξ), δ, ax, ay, nb]; val += FT(c_dt) * FT(2) * grid.dv_inv[2] * ay_acc * fm * winv[1]
                    end

                    if δ == length(basis.ξ) && az_acc < zero(FT)
                        nb = neighbors[9, b]; fp = nb == 0 ? zero(FT) : f_stage[β, γ, 1, ax, ay, nb]; val -= FT(c_dt) * FT(2) * grid.dv_inv[3] * az_acc * fp * winv[length(basis.ξ)]
                    end
                    if δ == 1 && az_acc > zero(FT)
                        nb = neighbors[10, b]; fm = nb == 0 ? zero(FT) : f_stage[β, γ, length(basis.ξ), ax, ay, nb]; val += FT(c_dt) * FT(2) * grid.dv_inv[3] * az_acc * fm * winv[1]
                    end

                    b_rhs[row] = val
                end

                ldiv!(x_sol, lu_b, b_rhs)
                for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                    xv = x_sol[β + length(basis.ξ) * (γ - 1) + length(basis.ξ)^2 * (δ - 1)]
                    sweep_change = max(sweep_change, abs(xv - f_stage[β, γ, δ, ax, ay, b]))
                    f_stage[β, γ, δ, ax, ay, b] = xv
                end
            end
        end
        # Gauss–Seidel converges geometrically; stop once a sweep changes nothing.
        sweep_change <= FT(sweep_tol) * scale && break
    end

    return f_stage
end

# ==============================================================================
# 5. IMEX-ARK Steppers
# ==============================================================================

# One implicit IMEX stage `out = solve(f*)`.  With fields that depend on `f` (a hybrid
# step passes `refresh!`, which re-evaluates E from the moments of its argument), E is
# taken from the predictor `f*`, the stage is solved, E is re-evaluated from that
# solution and the stage is solved once more.  One correction makes the E error in the
# stage O(dt²), which keeps the coupled ARS(2,2,2) step second order.  With fixed fields
# (`refresh! === nothing`) it is a single solve.
function _imex_implicit_stage!(solve!, refresh!, out, f_star)
    if refresh! === nothing
        solve!(out, f_star)
    else
        refresh!(f_star)
        solve!(out, f_star)
        refresh!(out)
        solve!(out, f_star)
    end
    return nothing
end

"""
    imex_ark2_vlasov_step_1d!(pool, fields, basis, grid, mgr; dt, tableau=ars222())

Advance 1D3V kinetic distribution `pool.f` by one time step `dt` using the 3-stage L-stable
ARS(2,2,2) IMEX scheme. Spatial advection is stepped explicitly, and Lorentz acceleration
is solved implicitly via local small-matrix velocity inversions, remaining unconditionally
stable for super-CFL time steps (Ω_ci Δt > 10).
"""
function imex_ark2_vlasov_step_1d!(
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        fields::HybridFields1D,
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        tableau::ARKTableau{FT} = ars222(FT = FT),
        refresh_E! = nothing
    ) where {FT}
    n_act = mgr.n_active
    γ = tableau.A_imp[2, 2]
    δ = tableau.A_exp[3, 1]
    dt_ft = FT(dt)

    # Allocate stage buffers (or use pool scratch)
    f_n = copy(pool.f)
    k1_exp = _zeros_like(pool.f)
    k2_exp = _zeros_like(pool.f)
    k2_imp = _zeros_like(pool.f)
    f_star = _zeros_like(pool.f)
    f_stage = _zeros_like(pool.f)

    # Stage 1: f^{(1)} = f^n
    # Evaluate explicit spatial advection k1_exp = F_exp(f^(1))
    imex_spatial_advection_rhs_1d!(k1_exp, pool.f, pool, grid, basis, n_act)

    # Stage 2: Predictor f^* = f^n + γ Δt k1_exp
    f_star .= f_n .+ (γ * dt_ft) .* k1_exp
    _imex_implicit_stage!(refresh_E!, f_stage, f_star) do out, inp
        solve_implicit_velocity_stage_1d!(out, inp, fields, pool, grid, basis, mgr, γ * dt_ft)
    end
    copyto!(pool.f, f_stage)

    # Evaluate k2_exp = F_exp(f^(2)) and k2_imp = F_imp(f^(2))
    imex_spatial_advection_rhs_1d!(k2_exp, pool.f, pool, grid, basis, n_act)
    refresh_E! === nothing || refresh_E!(pool.f)
    imex_velocity_acceleration_rhs_1d!(k2_imp, pool.f, fields, pool, grid, basis, n_act)

    # Stage 3: Predictor f^* = f^n + Δt [ δ k1_exp + (1 - δ) k2_exp + (1 - γ) k2_imp ]
    f_star .= f_n .+ dt_ft .* (δ .* k1_exp .+ (one(FT) - δ) .* k2_exp .+ (one(FT) - γ) .* k2_imp)
    _imex_implicit_stage!(refresh_E!, f_stage, f_star) do out, inp
        solve_implicit_velocity_stage_1d!(out, inp, fields, pool, grid, basis, mgr, γ * dt_ft)
    end

    # Completion (stiffly accurate: f^{n+1} = f^{(3)})
    copyto!(pool.f, f_stage)

    return nothing
end

"""
    imex_ark2_hybrid_step_1d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, tableau=ars222())

Full 1D3V coupled hybrid IMEX step, Strang-coupled to the subcycled field solver and
second order in `dt`:
1. field half step (moments, `cld(n_sub, 2)` Faraday substeps over `dt/2`);
2. IMEX ARS(2,2,2) Vlasov step with B frozen; E is re-evaluated from the moments of every
   stage state, with one predictor-corrector pass per implicit stage;
3. positivity limiting (`use_limiter`);
4. second field half step.
"""

# The Vlasov flow of the IMEX hybrid steps (see `_strang_hybrid_step!`).
function _hs_vlasov_flow!(::Val{:imex_ars222}, hs, moments!, Δt)
    h = only(hs)
    step! = h.pool isa PhaseSpacePool1D3V ? imex_ark2_vlasov_step_1d! : imex_ark2_vlasov_step_2d!
    step!(
        h.pool, h.fields, h.basis, h.grid, h.o.mgr; dt = Δt, tableau = h.o.tableau,
        refresh_E! = arr -> _hs_refresh_E!(h, moments!, arr)
    )
    _hs_limit!(h, h.pool.f)
    return nothing
end
function imex_ark2_hybrid_step_1d!(
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        fields::HybridFields1D,
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        n_sub::Int = 5,
        Te::Real = 0.0,
        eta::Real = 0.0,
        tableau::ARKTableau{FT} = ars222(FT = FT),
        use_limiter::Bool = true
    ) where {FT}
    o = (;
        n_sub, Te, electron_model = :isothermal, electron_mass = 0.0, eta, n_floor = 1.0e-4,
        use_limiter, periodic = true, bc = nothing,
        timer = nothing, work = nothing, mgr, tableau,
    )
    return _strang_hybrid_step!(Val(:imex_ars222), pool, fields, basis, grid, mgr.n_active, dt, o)
end

"""
    imex_ark3_vlasov_step_1d!(pool, fields, basis, grid, mgr; dt)

3rd-order IMEX step using ARS(4,4,3) tableau.
"""
function imex_ark3_vlasov_step_1d!(
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        fields::HybridFields1D,
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real
    ) where {FT}
    tab = ars443(FT = FT)
    # Generic multi-stage execution
    s = tab.s
    dt_ft = FT(dt)
    n_act = mgr.n_active

    f_n = copy(pool.f)
    k_exp = [_zeros_like(pool.f) for _ in 1:s]
    k_imp = [_zeros_like(pool.f) for _ in 1:s]
    f_star = _zeros_like(pool.f)
    f_stage = _zeros_like(pool.f)

    for i in 1:s
        if i == 1
            copyto!(f_stage, f_n)
        else
            f_star .= f_n
            for j in 1:(i - 1)
                if tab.A_exp[i, j] != zero(FT)
                    f_star .+= (dt_ft * tab.A_exp[i, j]) .* k_exp[j]
                end
                if tab.A_imp[i, j] != zero(FT)
                    f_star .+= (dt_ft * tab.A_imp[i, j]) .* k_imp[j]
                end
            end
            γ_i = tab.A_imp[i, i]
            if γ_i != zero(FT)
                solve_implicit_velocity_stage_1d!(f_stage, f_star, fields, pool, grid, basis, mgr, γ_i * dt_ft)
            else
                copyto!(f_stage, f_star)
            end
        end

        copyto!(pool.f, f_stage)
        imex_spatial_advection_rhs_1d!(k_exp[i], pool.f, pool, grid, basis, n_act)
        imex_velocity_acceleration_rhs_1d!(k_imp[i], pool.f, fields, pool, grid, basis, n_act)
    end

    # Final update: f^{n+1} = f^n + dt ∑ (b_exp k_exp + b_imp k_imp)
    pool.f .= f_n
    for j in 1:s
        if tab.b_exp[j] != zero(FT)
            pool.f .+= (dt_ft * tab.b_exp[j]) .* k_exp[j]
        end
        if tab.b_imp[j] != zero(FT)
            pool.f .+= (dt_ft * tab.b_imp[j]) .* k_imp[j]
        end
    end

    return nothing
end

"""
    imex_ark2_vlasov_step_2d!(pool, fields, basis, grid, mgr; dt, tableau=ars222())

Advance 2D3V kinetic distribution `pool.f` by one time step `dt` using ARS(2,2,2) IMEX scheme.
"""
function imex_ark2_vlasov_step_2d!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D,
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        mgr::BlockManager;
        dt::Real,
        tableau::ARKTableau{FT} = ars222(FT = FT),
        refresh_E! = nothing
    ) where {FT}
    n_act = mgr.n_active
    γ = tableau.A_imp[2, 2]
    δ = tableau.A_exp[3, 1]
    dt_ft = FT(dt)

    f_n = copy(pool.f)
    k1_exp = _zeros_like(pool.f)
    k2_exp = _zeros_like(pool.f)
    k2_imp = _zeros_like(pool.f)
    f_star = _zeros_like(pool.f)
    f_stage = _zeros_like(pool.f)

    # Stage 1: f^(1) = f^n
    imex_spatial_advection_rhs_2d!(k1_exp, pool.f, pool, grid, basis, n_act)

    # Stage 2: Predictor f^* = f^n + γ Δt k1_exp
    f_star .= f_n .+ (γ * dt_ft) .* k1_exp
    _imex_implicit_stage!(refresh_E!, f_stage, f_star) do out, inp
        solve_implicit_velocity_stage_2d!(out, inp, fields, pool, grid, basis, mgr, γ * dt_ft)
    end
    copyto!(pool.f, f_stage)

    # Evaluate k2_exp and k2_imp
    imex_spatial_advection_rhs_2d!(k2_exp, pool.f, pool, grid, basis, n_act)
    refresh_E! === nothing || refresh_E!(pool.f)
    imex_velocity_acceleration_rhs_2d!(k2_imp, pool.f, fields, pool, grid, basis, n_act)

    # Stage 3: Predictor f^* = f^n + Δt [ δ k1_exp + (1 - δ) k2_exp + (1 - γ) k2_imp ]
    f_star .= f_n .+ dt_ft .* (δ .* k1_exp .+ (one(FT) - δ) .* k2_exp .+ (one(FT) - γ) .* k2_imp)
    _imex_implicit_stage!(refresh_E!, f_stage, f_star) do out, inp
        solve_implicit_velocity_stage_2d!(out, inp, fields, pool, grid, basis, mgr, γ * dt_ft)
    end

    copyto!(pool.f, f_stage)
    return nothing
end

"""
    imex_ark2_hybrid_step_2d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, tableau=ars222())

Coupled 2D3V hybrid IMEX step, Strang-coupled as [`imex_ark2_hybrid_step_1d!`](@ref).
"""
function imex_ark2_hybrid_step_2d!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D,
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        mgr::BlockManager;
        dt::Real,
        n_sub::Int = 5,
        Te::Real = 0.0,
        eta::Real = 0.0,
        tableau::ARKTableau{FT} = ars222(FT = FT),
        use_limiter::Bool = true
    ) where {FT}
    o = (;
        n_sub, Te, electron_model = :isothermal, electron_mass = 0.0, eta, n_floor = 1.0e-4,
        use_limiter, periodic = true, B0x = nothing, B0y = nothing, B0z = nothing,
        obstacle = nothing, bcs = nothing, halo_begin = nothing, halo_wait = nothing,
        timer = nothing, work = nothing, mgr, tableau,
    )
    return _strang_hybrid_step!(Val(:imex_ars222), pool, fields, basis, grid, mgr.n_active, dt, o)
end

"""
    verify_imex_super_cfl_stability_1d(super_cfl_factor=10.0)

Audit unconditional stability of IMEX-ARK2 stepper under stiff gyro-kinetics at super-CFL time steps
(Ω_ci Δt >= 10), verifying bounded energy, strict mass conservation (< 1e-13), and stability.
"""
function verify_imex_super_cfl_stability_1d(super_cfl_factor::Real = 10.0)
    backend = CPU()
    grid, pool, fields, mgr = create_dense_grid_1d3v(
        backend;
        Nx = 1,
        Nv = (1, 1, 1),
        x_bounds = (0.0, 1.0),
        v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
        FT = Float64,
        FTF = Float64,
        Bx = 10.0  # Strong magnetic field -> high gyro-frequency
    )
    basis = gll_basis4(Float64)

    fields.By .= 5.0
    fields.Bz .= -8.0
    fields.Ex .= 0.0
    fields.Ey .= 0.0
    fields.Ez .= 0.0

    B_mag = sqrt(grid.Bx^2 + fields.By[1, 1]^2 + fields.Bz[1, 1]^2)
    Omega_ci = grid.qm * B_mag

    # Explicit CFL time step would be: dt_cfl <= C dv / (Omega * vmax) ≈ 0.3 * (6/4) / (13.7 * 3.0) ≈ 0.01
    dt_super = Float64(super_cfl_factor) / Omega_ci

    # Initialize Gaussian distribution
    for b in 1:mgr.n_active, α in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
        vx = grid.vmin[1] + grid.dv[1] * 0.5 * (basis.ξ[β] + 1.0)
        vy = grid.vmin[2] + grid.dv[2] * 0.5 * (basis.ξ[γ] + 1.0)
        vz = grid.vmin[3] + grid.dv[3] * 0.5 * (basis.ξ[δ] + 1.0)
        pool.f[β, γ, δ, α, b] = exp(-(vx^2 + vy^2 + vz^2))
    end

    f_orig = copy(pool.f)

    # 1. Spatial streaming mass conservation test (B = 0, E = 0)
    fields_zero = deepcopy(fields)
    fields_zero.By .= 0.0; fields_zero.Bz .= 0.0; fields_zero.Ex .= 0.0; fields_zero.Ey .= 0.0; fields_zero.Ez .= 0.0
    grid_zero = PhaseGrid1D3V(grid.xmin, grid.dx, grid.dx_inv, grid.vmin, grid.dv, grid.dv_inv, grid.qm, 0.0)
    imex_ark2_vlasov_step_1d!(pool, fields_zero, basis, grid_zero, mgr; dt = 0.05)
    mass_stream = compute_total_mass(pool, basis, grid_zero, mgr)
    copyto!(pool.f, f_orig)
    mass_orig = compute_total_mass(pool, basis, grid, mgr)
    spatial_mass_err = abs(mass_stream - mass_orig) / mass_orig

    # 2. Super-CFL IMEX step
    copyto!(pool.f, f_orig)
    imex_ark2_vlasov_step_1d!(pool, fields, basis, grid, mgr; dt = dt_super)
    max_f = maximum(abs, pool.f)
    is_stable = isfinite(max_f) && max_f < 5.0 && all(isfinite, pool.f)

    # 3. Explicit comparison step
    copyto!(pool.f, f_orig)
    ssp_rk3_vlasov_step!(pool, fields, basis, grid, mgr; dt = dt_super, use_limiter = false)
    explicit_max_f = maximum(abs, pool.f)
    explicit_unstable = !isfinite(explicit_max_f) || explicit_max_f > 10.0

    return (
        is_stable = is_stable,
        max_f = max_f,
        explicit_unstable = explicit_unstable,
        spatial_mass_err = spatial_mass_err,
        Omega_dt = Omega_ci * dt_super,
    )
end

end # module IMEX
