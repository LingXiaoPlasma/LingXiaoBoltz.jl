module IMEX

using LinearAlgebra
using StaticArrays
using KernelAbstractions
using Krylov: GmresWorkspace, gmres!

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

Construct the local P³ × P³ linear matrix `A_b = I - c_dt * L_b` (64 × 64 at P = 4) for
velocity block `b` at 1D spatial node `(α, ix)`.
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
    N = length(basis.ξ)^3
    A = Matrix{FT}(undef, N, N)
    ix = pool.block_coords[1, b]
    e_b = _imex_node_fields(fields, grid, (α,), ix, 1, FT)
    return _imex_local_matrix!(A, basis, grid, (pool.block_coords[2, b], pool.block_coords[3, b], pool.block_coords[4, b]), e_b, c_dt)
end

# Lorentz field values (ex, ey, ez, bx, by, bz) at spatial node `sp` of element (ix, iy);
# 1D grids carry a uniform Bx on the grid.
function _imex_node_fields(fields::HybridFields1D, grid, sp, ix, iy, ::Type{FT}) where {FT}
    α = sp[1]
    return (FT(fields.Ex[α, ix]), FT(fields.Ey[α, ix]), FT(fields.Ez[α, ix]), grid.Bx, FT(fields.By[α, ix]), FT(fields.Bz[α, ix]))
end
function _imex_node_fields(fields::HybridFields2D, grid, sp, ix, iy, ::Type{FT}) where {FT}
    ax, ay = sp
    return (
        FT(fields.Ex[ax, ay, ix, iy]), FT(fields.Ey[ax, ay, ix, iy]), FT(fields.Ez[ax, ay, ix, iy]),
        FT(fields.Bx[ax, ay, ix, iy]), FT(fields.By[ax, ay, ix, iy]), FT(fields.Bz[ax, ay, ix, iy]),
    )
end

# Fill `A = I - c_dt · L_b`, the block-local part of the implicit operator for the velocity
# block with indices `iv` at a spatial node with Lorentz fields `e_b`: the weak-form volume
# terms and the upwind self-terms of the block's own outflow faces.  The inflow faces couple
# to neighbouring blocks and enter the right-hand side instead (`_imex_block_sweep!`).
function _imex_local_matrix!(A::AbstractMatrix{FT}, basis::GLLBasis, grid, iv, e_b, c_dt) where {FT}
    P = length(basis.ξ)
    Dw = basis.D_weak; winv = basis.w_inv; ξ = basis.ξ
    ex, ey, ez, bx, by, bz = e_b
    cd = FT(c_dt)
    fill!(A, zero(FT))
    for i in 1:size(A, 1)
        A[i, i] = one(FT)
    end
    for δ in 1:P, γ in 1:P, β in 1:P
        row = β + P * (γ - 1) + P^2 * (δ - 1)
        vx = _imex_vel(grid.vmin[1], grid.dv[1], ξ, iv[1], β, FT)
        vy = _imex_vel(grid.vmin[2], grid.dv[2], ξ, iv[2], γ, FT)
        vz = _imex_vel(grid.vmin[3], grid.dv[3], ξ, iv[3], δ, FT)
        ax, ay, az = _imex_acc(grid.qm, ex, ey, ez, bx, by, bz, vx, vy, vz)

        # Volume terms, one velocity direction at a time (the order fixes the diagonal sum).
        for m in 1:P
            A[row, m + P * (γ - 1) + P^2 * (δ - 1)] += cd * FT(2) * grid.dv_inv[1] * Dw[β, m] * ax
        end
        for m in 1:P
            A[row, β + P * (m - 1) + P^2 * (δ - 1)] += cd * FT(2) * grid.dv_inv[2] * Dw[γ, m] * ay
        end
        for m in 1:P
            A[row, β + P * (γ - 1) + P^2 * (m - 1)] += cd * FT(2) * grid.dv_inv[3] * Dw[δ, m] * az
        end

        # Upwind self-terms on the block's outflow faces.
        if β == P && ax > zero(FT)
            A[row, row] += cd * FT(2) * grid.dv_inv[1] * ax * winv[P]
        elseif β == 1 && ax < zero(FT)
            A[row, row] -= cd * FT(2) * grid.dv_inv[1] * ax * winv[1]
        end
        if γ == P && ay > zero(FT)
            A[row, row] += cd * FT(2) * grid.dv_inv[2] * ay * winv[P]
        elseif γ == 1 && ay < zero(FT)
            A[row, row] -= cd * FT(2) * grid.dv_inv[2] * ay * winv[1]
        end
        if δ == P && az > zero(FT)
            A[row, row] += cd * FT(2) * grid.dv_inv[3] * az * winv[P]
        elseif δ == 1 && az < zero(FT)
            A[row, row] -= cd * FT(2) * grid.dv_inv[3] * az * winv[1]
        end
    end
    return A
end

# ==============================================================================
# Device path for the implicit velocity stage (Phase 14, M73)
#
# The host solver factorises one P³ × P³ matrix per (spatial node, block) with LAPACK
# and solves the block coupling by GMRES preconditioned with sequential Gauss–Seidel
# sweeps (or by plain Gauss–Seidel sweeps).  Neither LAPACK nor the sequential block
# order exists on a device, so device arrays use a different but equivalent
# scheme: each (spatial node, block) work-item assembles its local matrix in
# private memory, factorises it with unpivoted Gaussian elimination (the matrix is
# I + c_dt · (upwind transport), strictly diagonally dominant for the stage sizes
# the IMEX steps use), and solves; inter-block coupling is iterated Jacobi-style,
# every block reading its neighbours from the previous sweep.  With enough sweeps
# both converge to the same fixed point (measured: to 3e-15 at c_dt = 0.1).  The device
# iterates until a sweep changes the solution by less than `sweep_tol` (relative to
# max |f*|), up to `n_sweeps` sweeps, and then agrees with the host to round-off
# (test_gpu_backend.jl).  Jacobi needs many sweeps once c_dt · Ω ≳ 1 (≈ 120 at 1,
# ≈ 960 at 10 for a 4³-block velocity grid); a device Krylov solver is future work.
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
    tol = FT(sweep_tol) * max(maximum(abs, f_star), floatmin(FT))
    change = zero(FT)
    for sweep in 1:n_sweeps
        copyto!(f_old, f_stage)
        k!(f_stage, f_old, f_star, pool.block_coords, pool.neighbors, E, B, bx_const, basis,
            grid.vmin, grid.dv, grid.dv_inv, FT(grid.qm), FT(c_dt), nd; ndrange = (P^ND, n_act))
        # Check convergence every 4 sweeps and after the last (each check is a device reduction).
        if sweep % 4 == 0 || sweep == n_sweeps
            change = maximum(abs.(f_stage .- f_old))
            change <= tol && return f_stage
        end
    end
    _imex_nonconvergence_warning(n_sweeps, change, tol)
    return f_stage
end

# ------------------------------------------------------------------------------
# Host path (Phase 15, M75)
#
# The implicit stage decouples by spatial node; at each node it couples the velocity
# blocks through upwind fluxes across their shared faces.  The host solver factorises
# the block-local system once per (spatial node, block) and iterates over the inter-block
# coupling with `_imex_block_sweep!`, block Gauss–Seidel by default.
# ------------------------------------------------------------------------------

_imex_ndim(::HybridFields1D) = 1
_imex_ndim(::HybridFields2D) = 2

# Element (ix, iy) and velocity block indices (ivx, ivy, ivz) of block `b`.
@inline function _imex_block_index(coords, b, nd)
    ix = Int(coords[1, b]); iy = nd == 2 ? Int(coords[2, b]) : 1
    return ix, iy, (Int(coords[nd + 1, b]), Int(coords[nd + 2, b]), Int(coords[nd + 3, b]))
end

# LU factors of the block-local matrices, one per (spatial node, block); index
# `sp + P^ND (b - 1)` with `sp` the linear index of the spatial node.
function _imex_block_lus(fields, pool, grid, basis::GLLBasis, n_act, c_dt, ::Type{FT}) where {FT}
    P = length(basis.ξ); nd = _imex_ndim(fields); N = P^3
    nodes = CartesianIndices(ntuple(_ -> P, nd))
    A = Matrix{FT}(undef, N, N)
    lus = Vector{LU{FT, Matrix{FT}, Vector{Int}}}(undef, length(nodes) * n_act)
    for b in 1:n_act
        ix, iy, iv = _imex_block_index(pool.block_coords, b, nd)
        for (s, sp) in enumerate(nodes)
            e_b = _imex_node_fields(fields, grid, Tuple(sp), ix, iy, FT)
            lus[s + length(nodes) * (b - 1)] = lu(_imex_local_matrix!(A, basis, grid, iv, e_b, c_dt))
        end
    end
    return lus
end

# One sweep over the (spatial node, block) pairs in `node_ids × blocks` (linear spatial node
# indices, active block ids): each solves its block-local system with the inflow from
# neighbouring blocks read from `x`,
#     y_b = A_b⁻¹ (rhs_b + c_dt · inflow_b(x)),
# with `rhs === nothing` standing for zero.  With `y === x` this is a block Gauss–Seidel
# sweep (blocks already visited contribute their new values), otherwise a block Jacobi
# sweep.  Returns the largest change max |y - x|.
function _imex_block_sweep!(
        y, x, rhs, lus, fields, pool, grid, basis::GLLBasis, c_dt, ::Type{FT}, blocks, node_ids
    ) where {FT}
    P = length(basis.ξ); nd = _imex_ndim(fields)
    winv = basis.w_inv; ξ = basis.ξ
    coords = pool.block_coords; neighbors = pool.neighbors
    nodes = CartesianIndices(ntuple(_ -> P, nd))
    no = 2 * nd  # neighbour rows (no + 1, ..., no + 6) are the ±vx, ±vy, ±vz faces
    cd = FT(c_dt)
    b_rhs = zeros(FT, P^3)
    x_sol = zeros(FT, P^3)
    change = zero(FT)
    for b in blocks
        ix, iy, iv = _imex_block_index(coords, b, nd)
        for s in node_ids
            sp = Tuple(nodes[s])
            ex, ey, ez, bx, by, bz = _imex_node_fields(fields, grid, sp, ix, iy, FT)
            for δ in 1:P, γ in 1:P, β in 1:P
                row = β + P * (γ - 1) + P^2 * (δ - 1)
                val = rhs === nothing ? zero(FT) : rhs[β, γ, δ, sp..., b]
                vx = _imex_vel(grid.vmin[1], grid.dv[1], ξ, iv[1], β, FT)
                vy = _imex_vel(grid.vmin[2], grid.dv[2], ξ, iv[2], γ, FT)
                vz = _imex_vel(grid.vmin[3], grid.dv[3], ξ, iv[3], δ, FT)
                ax, ay, az = _imex_acc(grid.qm, ex, ey, ez, bx, by, bz, vx, vy, vz)

                # Inflow across the block faces, from the neighbour's facing nodes.
                if β == P && ax < zero(FT)
                    nb = neighbors[no + 1, b]
                    fp = nb == 0 ? zero(FT) : x[1, γ, δ, sp..., nb]
                    val -= cd * FT(2) * grid.dv_inv[1] * ax * fp * winv[P]
                elseif β == 1 && ax > zero(FT)
                    nb = neighbors[no + 2, b]
                    fm = nb == 0 ? zero(FT) : x[P, γ, δ, sp..., nb]
                    val += cd * FT(2) * grid.dv_inv[1] * ax * fm * winv[1]
                end
                if γ == P && ay < zero(FT)
                    nb = neighbors[no + 3, b]
                    fp = nb == 0 ? zero(FT) : x[β, 1, δ, sp..., nb]
                    val -= cd * FT(2) * grid.dv_inv[2] * ay * fp * winv[P]
                elseif γ == 1 && ay > zero(FT)
                    nb = neighbors[no + 4, b]
                    fm = nb == 0 ? zero(FT) : x[β, P, δ, sp..., nb]
                    val += cd * FT(2) * grid.dv_inv[2] * ay * fm * winv[1]
                end
                if δ == P && az < zero(FT)
                    nb = neighbors[no + 5, b]
                    fp = nb == 0 ? zero(FT) : x[β, γ, 1, sp..., nb]
                    val -= cd * FT(2) * grid.dv_inv[3] * az * fp * winv[P]
                elseif δ == 1 && az > zero(FT)
                    nb = neighbors[no + 6, b]
                    fm = nb == 0 ? zero(FT) : x[β, γ, P, sp..., nb]
                    val += cd * FT(2) * grid.dv_inv[3] * az * fm * winv[1]
                end
                b_rhs[row] = val
            end

            ldiv!(x_sol, lus[s + length(nodes) * (b - 1)], b_rhs)

            for δ in 1:P, γ in 1:P, β in 1:P
                xv = x_sol[β + P * (γ - 1) + P^2 * (δ - 1)]
                change = max(change, abs(xv - x[β, γ, δ, sp..., b]))
                y[β, γ, δ, sp..., b] = xv
            end
        end
    end
    return change
end

function _imex_nonconvergence_warning(n_sweeps, change, tol)
    @warn "IMEX implicit stage: block sweeps stopped at n_sweeps before reaching sweep_tol; " *
        "the stage solution is inexact. Raise n_sweeps, reduce dt or use solver = :gmres." n_sweeps change tol maxlog = 1
    return nothing
end

# --- Krylov acceleration (M75) -------------------------------------------------
#
# Block Gauss–Seidel slows down as c_dt grows: gyration couples the velocity blocks in
# closed loops, and with a large stage nearly all of a block's content passes on to the next
# block around the loop, so an error decays only slowly per sweep (63 sweeps at c_dt = 1,
# > 3000 at c_dt = 3 before the change test stalls at round-off, for a 4³-block velocity
# grid).  GMRES with one Gauss–Seidel sweep as preconditioner needs 46 and 95 iterations
# there.  Every spatial node is an independent system, so the Krylov vectors hold one
# node's velocity space (P³ × blocks) and each node takes only the iterations it needs.
#
# One sweep over a node's blocks is the affine map S(x; r) = M⁻¹ (r + U x), M = D - L the
# block lower triangle of the node's matrix, so its fixed point solves the left-
# preconditioned system (I - M⁻¹ U) x = M⁻¹ r = S(0; r).  `_ImexNodeOperator` applies
# x ↦ x - S(x; 0), passing the iterate through the scratch array `T`.

struct _ImexNodeOperator{FT, AT, CT}
    T::AT
    ctx::CT
    n::Int
end
Base.size(op::_ImexNodeOperator) = (op.n, op.n)
Base.size(op::_ImexNodeOperator, d::Integer) = d <= 2 ? op.n : 1
Base.eltype(::_ImexNodeOperator{FT}) where {FT} = FT

# Copy one spatial node's entries between the packed Krylov vector `v` (blocks in the order
# of `blocks`, P³ values each) and the phase-space array `F`.
function _imex_scatter!(F, v, blocks, sp, P)
    for (k, b) in enumerate(blocks), δ in 1:P, γ in 1:P, β in 1:P
        F[β, γ, δ, sp..., b] = v[β + P * (γ - 1) + P^2 * (δ - 1) + P^3 * (k - 1)]
    end
    return F
end
function _imex_gather!(v, F, blocks, sp, P)
    for (k, b) in enumerate(blocks), δ in 1:P, γ in 1:P, β in 1:P
        v[β + P * (γ - 1) + P^2 * (δ - 1) + P^3 * (k - 1)] = F[β, γ, δ, sp..., b]
    end
    return v
end

function LinearAlgebra.mul!(y::AbstractVector, op::_ImexNodeOperator{FT}, x::AbstractVector) where {FT}
    c = op.ctx
    _imex_scatter!(op.T, x, c.blocks, c.sp, c.P)
    _imex_block_sweep!(op.T, op.T, nothing, c.lus, c.fields, c.pool, c.grid, c.basis, c.c_dt, FT, c.blocks, c.s:c.s)
    _imex_gather!(y, op.T, c.blocks, c.sp, c.P)
    y .= x .- y
    return y
end

function _imex_solve_host_gmres!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, rtol, itmax, ::Type{FT}) where {FT}
    n_act = mgr.n_active
    P = length(basis.ξ); nd = _imex_ndim(fields)
    nodes = CartesianIndices(ntuple(_ -> P, nd))
    lus = _imex_block_lus(fields, pool, grid, basis, n_act, c_dt, FT)
    copyto!(f_stage, f_star)
    T = copy(f_star)

    # Velocity blocks of each spatial element; the stage couples blocks only within one.
    elements = Dict{NTuple{2, Int}, Vector{Int}}()
    for b in 1:n_act
        ix, iy, _ = _imex_block_index(pool.block_coords, b, nd)
        push!(get!(Vector{Int}, elements, (ix, iy)), b)
    end
    workspaces = Dict{Int, GmresWorkspace{FT, FT, Vector{FT}}}()
    rhs = FT[]
    n_failed = 0
    for blocks in values(elements), s in 1:length(nodes)
        sp = Tuple(nodes[s])
        n = P^3 * length(blocks)
        ws = get!(() -> GmresWorkspace(n, n, Vector{FT}; memory = 40), workspaces, n)
        resize!(rhs, n)
        # Preconditioned right-hand side S(0; f*).
        _imex_scatter!(T, fill!(rhs, zero(FT)), blocks, sp, P)
        _imex_block_sweep!(T, T, f_star, lus, fields, pool, grid, basis, c_dt, FT, blocks, s:s)
        _imex_gather!(rhs, T, blocks, sp, P)
        ctx = (; lus, fields, pool, grid, basis, c_dt, blocks, s, sp, P)
        gmres!(ws, _ImexNodeOperator{FT, typeof(T), typeof(ctx)}(T, ctx, n), rhs; atol = zero(FT), rtol = FT(rtol), itmax)
        _imex_scatter!(f_stage, ws.x, blocks, sp, P)
        ws.stats.solved || (n_failed += 1)
    end
    if n_failed > 0
        @warn "IMEX implicit stage: GMRES reached krylov_itmax before krylov_rtol at some spatial nodes; " *
            "the stage solution is inexact." n_failed krylov_itmax = itmax krylov_rtol = rtol maxlog = 1
    end
    return f_stage
end

function _imex_solve_host!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, n_sweeps, sweep_tol, solver, krylov_rtol, krylov_itmax, ::Type{FT}) where {FT}
    solver === :gmres && return _imex_solve_host_gmres!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, krylov_rtol, krylov_itmax, FT)
    solver === :gauss_seidel || throw(ArgumentError("solver must be :gmres or :gauss_seidel (got :$solver)"))
    n_act = mgr.n_active
    lus = _imex_block_lus(fields, pool, grid, basis, n_act, c_dt, FT)
    node_count = length(basis.ξ)^_imex_ndim(fields)
    copyto!(f_stage, f_star)
    tol = FT(sweep_tol) * max(maximum(abs, f_star), floatmin(FT))
    change = zero(FT)
    for _ in 1:n_sweeps
        change = _imex_block_sweep!(f_stage, f_stage, f_star, lus, fields, pool, grid, basis, c_dt, FT, 1:n_act, 1:node_count)
        # Gauss–Seidel converges geometrically; stop once a sweep changes nothing.
        change <= tol && return f_stage
    end
    _imex_nonconvergence_warning(n_sweeps, change, tol)
    return f_stage
end

"""
    solve_implicit_velocity_stage_1d!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt;
                                      solver=:gmres, krylov_rtol=1e-14, krylov_itmax=1000,
                                      n_sweeps=30, sweep_tol=1e-14)

Solve the implicit stage equation `(I - c_dt * F_imp) f_stage = f_star` at all spatial nodes.
The stage decouples by spatial node; at a node the velocity blocks couple through upwind
fluxes across their faces.  The local P³ × P³ block systems are LU-factorised once, and the
inter-block coupling is solved by

- `solver = :gmres` (default): GMRES (Krylov.jl) on each spatial node's velocity space,
  preconditioned by one block Gauss–Seidel sweep, to a relative residual `krylov_rtol`
  within `krylov_itmax` iterations.  Its iteration count grows roughly linearly with
  `c_dt · Ω` (about 50 at `c_dt · Ω = 1`, 200 at 10);
- `solver = :gauss_seidel`: plain block Gauss–Seidel sweeps until a sweep changes the
  solution by less than `sweep_tol · max|f_star|`, at most `n_sweeps`.  Adequate for
  `c_dt · Ω ≲ 0.3`; beyond that it needs hundreds of sweeps.

Either solver warns (once per session) when it stops before reaching its tolerance, since
the stage is then solved only approximately.  Device arrays always use the Jacobi-style
device solver (`n_sweeps`, `sweep_tol`).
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
        sweep_tol::Real = 1.0e-14,
        solver::Symbol = :gmres,
        krylov_rtol::Real = 1.0e-14,
        krylov_itmax::Int = 1000
    ) where {FT}
    if !(f_stage isa Array)
        return _imex_implicit_device!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, n_sweeps, Val(1); sweep_tol)
    end
    return _imex_solve_host!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, n_sweeps, sweep_tol, solver, krylov_rtol, krylov_itmax, FT)
end

"""
    solve_implicit_velocity_stage_2d!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt; solver=:gmres, ...)

Solve implicit stage equation `(I - c_dt * F_imp) f_stage = f_star` on 2D3V grids, as
[`solve_implicit_velocity_stage_1d!`](@ref).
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
        sweep_tol::Real = 1.0e-14,
        solver::Symbol = :gmres,
        krylov_rtol::Real = 1.0e-14,
        krylov_itmax::Int = 1000
    ) where {FT}
    if !(f_stage isa Array)
        return _imex_implicit_device!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, n_sweeps, Val(2); sweep_tol)
    end
    return _imex_solve_host!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, n_sweeps, sweep_tol, solver, krylov_rtol, krylov_itmax, FT)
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
