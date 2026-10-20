module Collisions

using KernelAbstractions
using StaticArrays
using ..BasisGLL: GLLBasis4
using ..Grids: PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager
using ..Grids2D: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids3D: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using ..TimeIntegration: ssp_rk2_lowstorage_hybrid_step!,
    ssp_rk2_lowstorage_hybrid_step_2d!,
    ssp_rk2_lowstorage_hybrid_step_3d!
using ..Workspace: StepWorkspace, collision_workspace!

export DoughertyCollisionOperator,
    compute_dougherty_collisions!,
    dougherty_collision_step!,
    strang_collision_step_1d!,
    strang_collision_step_2d!,
    strang_collision_step_3d!,
    verify_h_theorem,
    measure_temperature_relaxation

"""
    DoughertyCollisionOperator

Configuration parameters for the Dougherty (Lenard-Bernstein) kinetic collision operator:
∂f/∂t = ν_coll ∑_j ∂/∂v_j [ (v_j - u_j) f + v_th^2 ∂f/∂v_j ]
with discrete conservative projection enforcing exact conservation of mass, momentum, and energy.

Fields:
- `nu::Float64`: Collision frequency ν_coll (default: 0.01)
- `sigma::Float64`: Inter-element jump penalty in velocity space (default: 8.0)
- `floor::Float64`: Density floor below which collisions are deactivated (default: 1e-6)
- `vth_floor::Float64`: Thermal speed floor to avoid singular temperatures (default: 1e-4)
- `conservative::Bool`: Whether to apply the exact 5x5 Lagrange multiplier projection (default: true)
"""
Base.@kwdef struct DoughertyCollisionOperator
    nu::Float64 = 0.01
    sigma::Float64 = 8.0
    floor::Float64 = 1.0e-6
    vth_floor::Float64 = 1.0e-4
    conservative::Bool = true
end

# Helper to extract active block count
@inline _n_active(mgr::BlockManager) = mgr.n_active
@inline _n_active(n::Integer) = Int(n)

# ==============================================================================
# 1. 1D3V Dougherty Collisions Kernel & Driver
# ==============================================================================

"""
    compute_dougherty_collisions!(rhs, pool, basis, grid, mgr; op=DoughertyCollisionOperator())

Compute the Dougherty kinetic collision operator C_D[f] on 1D3V phase-space grid.
Accumulates or sets `rhs[β, γ, δ, α, b]` with exact discrete conservation of mass, momentum, and energy.
"""
function compute_dougherty_collisions!(
        rhs::AbstractArray{FT, 5},
        pool::PhaseSpacePool1D3V,
        basis::GLLBasis4{FT},
        grid::PhaseGrid1D3V{FT},
        mgr::Union{BlockManager, Integer};
        op::DoughertyCollisionOperator = DoughertyCollisionOperator(),
        accumulate::Bool = false,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FT}
    n_act = _n_active(mgr)
    if n_act == 0 || op.nu == 0.0
        if !accumulate
            fill!(rhs, zero(FT))
        end
        return nothing
    end

    f_arr = Array(pool.f)
    coords = Array(pool.block_coords)
    neigh = Array(pool.neighbors)

    w = basis.w
    ξ = basis.ξ
    D = basis.D
    D2 = D * D
    winv = basis.w_inv

    dv = grid.dv
    dv_inv = grid.dv_inv
    vol_factor = (dv[1] * dv[2] * dv[3]) * FT(0.125)

    Nx = Int(maximum(@view coords[1, 1:n_act]))
    nu = FT(op.nu)
    sigma = FT(op.sigma)
    dens_floor = FT(op.floor)
    vth_floor_sq = FT(op.vth_floor)^2

    # Map blocks by spatial cell ix
    blocks_by_ix = [Int[] for _ in 1:Nx]
    for b in 1:n_act
        ix = coords[1, b]
        push!(blocks_by_ix[ix], b)
    end

    # Scratch buffer for unprojected and projected RHS
    if work === nothing
        R_raw = zeros(FT, 4, 4, 4, 4, n_act)
        A_ws = Matrix{Float64}(undef, 5, 5)
    else
        R_raw, _, _, _, A_ws = collision_workspace!(work, pool, n_act)
    end

    # Process each spatial cell ix and local GLL node α
    for ix in 1:Nx
        active_b_ix = blocks_by_ix[ix]
        if isempty(active_b_ix)
            continue
        end

        for α in 1:4
            # 1. Compute macroscopic moments at node (ix, α)
            n_val = zero(FT)
            Px = zero(FT)
            Py = zero(FT)
            Pz = zero(FT)
            E2 = zero(FT)

            for b in active_b_ix
                ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
                for δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    v2 = vx^2 + vy^2 + vz^2

                    wt = w[β] * w[γ] * w[δ] * vol_factor
                    f_val = f_arr[β, γ, δ, α, b]

                    n_val += wt * f_val
                    Px += wt * f_val * vx
                    Py += wt * f_val * vy
                    Pz += wt * f_val * vz
                    E2 += wt * f_val * v2
                end
            end

            if n_val < dens_floor
                continue
            end

            ux = Px / n_val
            uy = Py / n_val
            uz = Pz / n_val
            vth2 = max(vth_floor_sq, (E2 / n_val - (ux^2 + uy^2 + uz^2)) / FT(3.0))

            # 2. Compute unprojected DG collision RHS: R_raw
            for b in active_b_ix
                ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
                nb_px, nb_mx = neigh[3, b], neigh[4, b]
                nb_py, nb_my = neigh[5, b], neigh[6, b]
                nb_pz, nb_mz = neigh[7, b], neigh[8, b]

                for δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                    # Volume derivatives
                    df_dvx = (FT(2) * dv_inv[1]) * sum(D[β, m] * f_arr[m, γ, δ, α, b] for m in 1:4)
                    df_dvy = (FT(2) * dv_inv[2]) * sum(D[γ, m] * f_arr[β, m, δ, α, b] for m in 1:4)
                    df_dvz = (FT(2) * dv_inv[3]) * sum(D[δ, m] * f_arr[β, γ, m, α, b] for m in 1:4)

                    d2f_dvx2 = (FT(2) * dv_inv[1])^2 * sum(D2[β, m] * f_arr[m, γ, δ, α, b] for m in 1:4)
                    d2f_dvy2 = (FT(2) * dv_inv[2])^2 * sum(D2[γ, m] * f_arr[β, m, δ, α, b] for m in 1:4)
                    d2f_dvz2 = (FT(2) * dv_inv[3])^2 * sum(D2[δ, m] * f_arr[β, γ, m, α, b] for m in 1:4)

                    # Divergence of drag + thermal diffusion
                    val_f = f_arr[β, γ, δ, α, b]
                    div_drag = FT(3.0) * val_f + (vx - ux) * df_dvx + (vy - uy) * df_dvy + (vz - uz) * df_dvz
                    lap_diff = vth2 * (d2f_dvx2 + d2f_dvy2 + d2f_dvz2)

                    # Inter-block jump penalties for C0 continuity in velocity space
                    pen_vx = zero(FT)
                    if β == 4 && nb_px > 0
                        jump_r = f_arr[1, γ, δ, α, nb_px] - val_f
                        pen_vx += (sigma * dv_inv[1] * vth2) * jump_r * winv[4]
                    elseif β == 1 && nb_mx > 0
                        jump_l = f_arr[4, γ, δ, α, nb_mx] - val_f
                        pen_vx += (sigma * dv_inv[1] * vth2) * jump_l * winv[1]
                    end

                    pen_vy = zero(FT)
                    if γ == 4 && nb_py > 0
                        jump_r = f_arr[β, 1, δ, α, nb_py] - val_f
                        pen_vy += (sigma * dv_inv[2] * vth2) * jump_r * winv[4]
                    elseif γ == 1 && nb_my > 0
                        jump_l = f_arr[β, 4, δ, α, nb_my] - val_f
                        pen_vy += (sigma * dv_inv[2] * vth2) * jump_l * winv[1]
                    end

                    pen_vz = zero(FT)
                    if δ == 4 && nb_pz > 0
                        jump_r = f_arr[β, γ, 1, α, nb_pz] - val_f
                        pen_vz += (sigma * dv_inv[3] * vth2) * jump_r * winv[4]
                    elseif δ == 1 && nb_mz > 0
                        jump_l = f_arr[β, γ, 4, α, nb_mz] - val_f
                        pen_vz += (sigma * dv_inv[3] * vth2) * jump_l * winv[1]
                    end

                    R_raw[β, γ, δ, α, b] = nu * (div_drag + lap_diff + pen_vx + pen_vy + pen_vz)
                end
            end

            # 3. Exact discrete conservative projection
            if op.conservative
                # Evaluate raw moment errors
                b1 = zero(FT); b2 = zero(FT); b3 = zero(FT); b4 = zero(FT); b5 = zero(FT)

                for b in active_b_ix
                    ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
                    for δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        v2 = vx^2 + vy^2 + vz^2

                        wt = w[β] * w[γ] * w[δ] * vol_factor
                        r_val = R_raw[β, γ, δ, α, b]

                        b1 += wt * r_val
                        b2 += wt * r_val * vx
                        b3 += wt * r_val * vy
                        b4 += wt * r_val * vz
                        b5 += wt * r_val * v2
                    end
                end

                b_vec = SVector{5, Float64}(Float64(b1), Float64(b2), Float64(b3), Float64(b4), Float64(b5))

                # Assemble 5x5 Gram matrix A with local Maxwellian weights
                norm_M = n_val / ((2π * vth2)^1.5)
                A_mat = fill!(A_ws, 0.0)

                for b in active_b_ix
                    ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
                    for δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        v2 = vx^2 + vy^2 + vz^2

                        dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                        f_M = norm_M * exp(-dist2 / (2 * vth2))

                        wt = Float64(w[β] * w[γ] * w[δ] * vol_factor * f_M)
                        phi = SVector{5, Float64}(1.0, Float64(vx), Float64(vy), Float64(vz), Float64(v2))

                        for j in 1:5, i in 1:5
                            A_mat[i, j] += wt * phi[i] * phi[j]
                        end
                    end
                end

                # Regularize diagonal in case of extreme under-resolved velocity grids
                cond_est = op.vth_floor * 1.0e-12
                for i in 1:5
                    A_mat[i, i] += cond_est
                end
                A_static = SMatrix{5, 5, Float64}(A_mat)
                lambda_vec = A_static \ b_vec

                # Subtract conservative projection correction
                for b in active_b_ix
                    ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
                    for δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        v2 = vx^2 + vy^2 + vz^2

                        dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                        f_M = norm_M * exp(-dist2 / (2 * vth2))

                        phi = SVector{5, Float64}(1.0, Float64(vx), Float64(vy), Float64(vz), Float64(v2))
                        corr_dot = lambda_vec[1] * phi[1] + lambda_vec[2] * phi[2] + lambda_vec[3] * phi[3] + lambda_vec[4] * phi[4] + lambda_vec[5] * phi[5]
                        corr = FT(corr_dot * f_M)

                        R_raw[β, γ, δ, α, b] -= corr
                    end
                end
            end
        end
    end

    # Copy / accumulate into device or array buffer
    if accumulate
        rhs .+= R_raw
    else
        copyto!(rhs, R_raw)
    end

    return nothing
end

# ==============================================================================
# 2. 2D3V Dougherty Collisions Kernel & Driver
# ==============================================================================

"""
    compute_dougherty_collisions!(rhs, pool, basis, grid, mgr; op=DoughertyCollisionOperator())

Compute the Dougherty kinetic collision operator C_D[f] on 2D3V phase-space grid.
"""
function compute_dougherty_collisions!(
        rhs::AbstractArray{FT, 6},
        pool::PhaseSpacePool2D3V,
        basis::GLLBasis4{FT},
        grid::PhaseGrid2D3V{FT},
        mgr::Union{BlockManager, Integer};
        op::DoughertyCollisionOperator = DoughertyCollisionOperator(),
        accumulate::Bool = false,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FT}
    n_act = _n_active(mgr)
    if n_act == 0 || op.nu == 0.0
        if !accumulate
            fill!(rhs, zero(FT))
        end
        return nothing
    end

    f_arr = Array(pool.f)
    coords = Array(pool.block_coords)
    neigh = Array(pool.neighbors)

    w = basis.w
    ξ = basis.ξ
    D = basis.D
    D2 = D * D
    winv = basis.w_inv

    dv = grid.dv
    dv_inv = grid.dv_inv
    vol_factor = (dv[1] * dv[2] * dv[3]) * FT(0.125)

    Nx = Int(maximum(@view coords[1, 1:n_act]))
    Ny = Int(maximum(@view coords[2, 1:n_act]))
    nu = FT(op.nu)
    sigma = FT(op.sigma)
    dens_floor = FT(op.floor)
    vth_floor_sq = FT(op.vth_floor)^2

    blocks_by_spatial = [Int[] for _ in 1:Nx, _ in 1:Ny]
    for b in 1:n_act
        ix, iy = coords[1, b], coords[2, b]
        push!(blocks_by_spatial[ix, iy], b)
    end

    if work === nothing
        R_raw = zeros(FT, 4, 4, 4, 4, 4, n_act)
        A_ws = Matrix{Float64}(undef, 5, 5)
    else
        R_raw, _, _, _, A_ws = collision_workspace!(work, pool, n_act)
    end

    for iy in 1:Ny, ix in 1:Nx
        active_b_cell = blocks_by_spatial[ix, iy]
        if isempty(active_b_cell)
            continue
        end

        for αy in 1:4, αx in 1:4
            # 1. Moments at (ix, iy, αx, αy)
            n_val = zero(FT); Px = zero(FT); Py = zero(FT); Pz = zero(FT); E2 = zero(FT)
            for b in active_b_cell
                ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
                for δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    v2 = vx^2 + vy^2 + vz^2

                    wt = w[β] * w[γ] * w[δ] * vol_factor
                    f_val = f_arr[β, γ, δ, αx, αy, b]

                    n_val += wt * f_val
                    Px += wt * f_val * vx
                    Py += wt * f_val * vy
                    Pz += wt * f_val * vz
                    E2 += wt * f_val * v2
                end
            end

            if n_val < dens_floor
                continue
            end

            ux = Px / n_val
            uy = Py / n_val
            uz = Pz / n_val
            vth2 = max(vth_floor_sq, (E2 / n_val - (ux^2 + uy^2 + uz^2)) / FT(3.0))

            # 2. Raw RHS
            for b in active_b_cell
                ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
                nb_px, nb_mx = neigh[5, b], neigh[6, b]
                nb_py, nb_my = neigh[7, b], neigh[8, b]
                nb_pz, nb_mz = neigh[9, b], neigh[10, b]

                for δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                    df_dvx = (FT(2) * dv_inv[1]) * sum(D[β, m] * f_arr[m, γ, δ, αx, αy, b] for m in 1:4)
                    df_dvy = (FT(2) * dv_inv[2]) * sum(D[γ, m] * f_arr[β, m, δ, αx, αy, b] for m in 1:4)
                    df_dvz = (FT(2) * dv_inv[3]) * sum(D[δ, m] * f_arr[β, γ, m, αx, αy, b] for m in 1:4)

                    d2f_dvx2 = (FT(2) * dv_inv[1])^2 * sum(D2[β, m] * f_arr[m, γ, δ, αx, αy, b] for m in 1:4)
                    d2f_dvy2 = (FT(2) * dv_inv[2])^2 * sum(D2[γ, m] * f_arr[β, m, δ, αx, αy, b] for m in 1:4)
                    d2f_dvz2 = (FT(2) * dv_inv[3])^2 * sum(D2[δ, m] * f_arr[β, γ, m, αx, αy, b] for m in 1:4)

                    val_f = f_arr[β, γ, δ, αx, αy, b]
                    div_drag = FT(3.0) * val_f + (vx - ux) * df_dvx + (vy - uy) * df_dvy + (vz - uz) * df_dvz
                    lap_diff = vth2 * (d2f_dvx2 + d2f_dvy2 + d2f_dvz2)

                    pen_vx = zero(FT)
                    if β == 4 && nb_px > 0
                        jump_r = f_arr[1, γ, δ, αx, αy, nb_px] - val_f
                        pen_vx += (sigma * dv_inv[1] * vth2) * jump_r * winv[4]
                    elseif β == 1 && nb_mx > 0
                        jump_l = f_arr[4, γ, δ, αx, αy, nb_mx] - val_f
                        pen_vx += (sigma * dv_inv[1] * vth2) * jump_l * winv[1]
                    end

                    pen_vy = zero(FT)
                    if γ == 4 && nb_py > 0
                        jump_r = f_arr[β, 1, δ, αx, αy, nb_py] - val_f
                        pen_vy += (sigma * dv_inv[2] * vth2) * jump_r * winv[4]
                    elseif γ == 1 && nb_my > 0
                        jump_l = f_arr[β, 4, δ, αx, αy, nb_my] - val_f
                        pen_vy += (sigma * dv_inv[2] * vth2) * jump_l * winv[1]
                    end

                    pen_vz = zero(FT)
                    if δ == 4 && nb_pz > 0
                        jump_r = f_arr[β, γ, 1, αx, αy, nb_pz] - val_f
                        pen_vz += (sigma * dv_inv[3] * vth2) * jump_r * winv[4]
                    elseif δ == 1 && nb_mz > 0
                        jump_l = f_arr[β, γ, 4, αx, αy, nb_mz] - val_f
                        pen_vz += (sigma * dv_inv[3] * vth2) * jump_l * winv[1]
                    end

                    R_raw[β, γ, δ, αx, αy, b] = nu * (div_drag + lap_diff + pen_vx + pen_vy + pen_vz)
                end
            end

            # 3. Conservative projection
            if op.conservative
                b1 = zero(FT); b2 = zero(FT); b3 = zero(FT); b4 = zero(FT); b5 = zero(FT)
                for b in active_b_cell
                    ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
                    for δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        v2 = vx^2 + vy^2 + vz^2

                        wt = w[β] * w[γ] * w[δ] * vol_factor
                        r_val = R_raw[β, γ, δ, αx, αy, b]

                        b1 += wt * r_val
                        b2 += wt * r_val * vx
                        b3 += wt * r_val * vy
                        b4 += wt * r_val * vz
                        b5 += wt * r_val * v2
                    end
                end

                b_vec = SVector{5, Float64}(Float64(b1), Float64(b2), Float64(b3), Float64(b4), Float64(b5))
                norm_M = n_val / ((2π * vth2)^1.5)
                A_mat = fill!(A_ws, 0.0)

                for b in active_b_cell
                    ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
                    for δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        v2 = vx^2 + vy^2 + vz^2

                        dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                        f_M = norm_M * exp(-dist2 / (2 * vth2))

                        wt = Float64(w[β] * w[γ] * w[δ] * vol_factor * f_M)
                        phi = SVector{5, Float64}(1.0, Float64(vx), Float64(vy), Float64(vz), Float64(v2))

                        for j in 1:5, i in 1:5
                            A_mat[i, j] += wt * phi[i] * phi[j]
                        end
                    end
                end

                cond_est = op.vth_floor * 1.0e-12
                for i in 1:5
                    A_mat[i, i] += cond_est
                end
                A_static = SMatrix{5, 5, Float64}(A_mat)
                lambda_vec = A_static \ b_vec

                for b in active_b_cell
                    ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
                    for δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        v2 = vx^2 + vy^2 + vz^2

                        dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                        f_M = norm_M * exp(-dist2 / (2 * vth2))

                        phi = SVector{5, Float64}(1.0, Float64(vx), Float64(vy), Float64(vz), Float64(v2))
                        corr_dot = lambda_vec[1] * phi[1] + lambda_vec[2] * phi[2] + lambda_vec[3] * phi[3] + lambda_vec[4] * phi[4] + lambda_vec[5] * phi[5]
                        corr = FT(corr_dot * f_M)

                        R_raw[β, γ, δ, αx, αy, b] -= corr
                    end
                end
            end
        end
    end

    if accumulate
        rhs .+= R_raw
    else
        copyto!(rhs, R_raw)
    end

    return nothing
end

# ==============================================================================
# 3. 3D3V Dougherty Collisions Kernel & Driver
# ==============================================================================

"""
    compute_dougherty_collisions!(rhs, pool, basis, grid, mgr; op=DoughertyCollisionOperator())

Compute the Dougherty kinetic collision operator C_D[f] on 3D3V phase-space grid.
"""
function compute_dougherty_collisions!(
        rhs::AbstractArray{FT, 7},
        pool::PhaseSpacePool3D3V,
        basis::GLLBasis4{FT},
        grid::PhaseGrid3D3V{FT},
        mgr::Union{BlockManager, Integer};
        op::DoughertyCollisionOperator = DoughertyCollisionOperator(),
        accumulate::Bool = false,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FT}
    n_act = _n_active(mgr)
    if n_act == 0 || op.nu == 0.0
        if !accumulate
            fill!(rhs, zero(FT))
        end
        return nothing
    end

    f_arr = Array(pool.f)
    coords = Array(pool.block_coords)
    neigh = Array(pool.neighbors)

    w = basis.w
    ξ = basis.ξ
    D = basis.D
    D2 = D * D
    winv = basis.w_inv

    dv = grid.dv
    dv_inv = grid.dv_inv
    vol_factor = (dv[1] * dv[2] * dv[3]) * FT(0.125)

    Nx = Int(maximum(@view coords[1, 1:n_act]))
    Ny = Int(maximum(@view coords[2, 1:n_act]))
    Nz = Int(maximum(@view coords[3, 1:n_act]))
    nu = FT(op.nu)
    sigma = FT(op.sigma)
    dens_floor = FT(op.floor)
    vth_floor_sq = FT(op.vth_floor)^2

    blocks_by_spatial = [Int[] for _ in 1:Nx, _ in 1:Ny, _ in 1:Nz]
    for b in 1:n_act
        ix, iy, iz = coords[1, b], coords[2, b], coords[3, b]
        push!(blocks_by_spatial[ix, iy, iz], b)
    end

    if work === nothing
        R_raw = zeros(FT, 4, 4, 4, 4, 4, 4, n_act)
        A_ws = Matrix{Float64}(undef, 5, 5)
    else
        R_raw, _, _, _, A_ws = collision_workspace!(work, pool, n_act)
    end

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        active_b_cell = blocks_by_spatial[ix, iy, iz]
        if isempty(active_b_cell)
            continue
        end

        for αz in 1:4, αy in 1:4, αx in 1:4
            # 1. Moments at (ix, iy, iz, αx, αy, αz)
            n_val = zero(FT); Px = zero(FT); Py = zero(FT); Pz = zero(FT); E2 = zero(FT)
            for b in active_b_cell
                ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                for δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    v2 = vx^2 + vy^2 + vz^2

                    wt = w[β] * w[γ] * w[δ] * vol_factor
                    f_val = f_arr[β, γ, δ, αx, αy, αz, b]

                    n_val += wt * f_val
                    Px += wt * f_val * vx
                    Py += wt * f_val * vy
                    Pz += wt * f_val * vz
                    E2 += wt * f_val * v2
                end
            end

            if n_val < dens_floor
                continue
            end

            ux = Px / n_val
            uy = Py / n_val
            uz = Pz / n_val
            vth2 = max(vth_floor_sq, (E2 / n_val - (ux^2 + uy^2 + uz^2)) / FT(3.0))

            # 2. Raw RHS
            for b in active_b_cell
                ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                nb_px, nb_mx = neigh[7, b], neigh[8, b]
                nb_py, nb_my = neigh[9, b], neigh[10, b]
                nb_pz, nb_mz = neigh[11, b], neigh[12, b]

                for δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                    df_dvx = (FT(2) * dv_inv[1]) * sum(D[β, m] * f_arr[m, γ, δ, αx, αy, αz, b] for m in 1:4)
                    df_dvy = (FT(2) * dv_inv[2]) * sum(D[γ, m] * f_arr[β, m, δ, αx, αy, αz, b] for m in 1:4)
                    df_dvz = (FT(2) * dv_inv[3]) * sum(D[δ, m] * f_arr[β, γ, m, αx, αy, αz, b] for m in 1:4)

                    d2f_dvx2 = (FT(2) * dv_inv[1])^2 * sum(D2[β, m] * f_arr[m, γ, δ, αx, αy, αz, b] for m in 1:4)
                    d2f_dvy2 = (FT(2) * dv_inv[2])^2 * sum(D2[γ, m] * f_arr[β, m, δ, αx, αy, αz, b] for m in 1:4)
                    d2f_dvz2 = (FT(2) * dv_inv[3])^2 * sum(D2[δ, m] * f_arr[β, γ, m, αx, αy, αz, b] for m in 1:4)

                    val_f = f_arr[β, γ, δ, αx, αy, αz, b]
                    div_drag = FT(3.0) * val_f + (vx - ux) * df_dvx + (vy - uy) * df_dvy + (vz - uz) * df_dvz
                    lap_diff = vth2 * (d2f_dvx2 + d2f_dvy2 + d2f_dvz2)

                    pen_vx = zero(FT)
                    if β == 4 && nb_px > 0
                        jump_r = f_arr[1, γ, δ, αx, αy, αz, nb_px] - val_f
                        pen_vx += (sigma * dv_inv[1] * vth2) * jump_r * winv[4]
                    elseif β == 1 && nb_mx > 0
                        jump_l = f_arr[4, γ, δ, αx, αy, αz, nb_mx] - val_f
                        pen_vx += (sigma * dv_inv[1] * vth2) * jump_l * winv[1]
                    end

                    pen_vy = zero(FT)
                    if γ == 4 && nb_py > 0
                        jump_r = f_arr[β, 1, δ, αx, αy, αz, nb_py] - val_f
                        pen_vy += (sigma * dv_inv[2] * vth2) * jump_r * winv[4]
                    elseif γ == 1 && nb_my > 0
                        jump_l = f_arr[β, 4, δ, αx, αy, αz, nb_my] - val_f
                        pen_vy += (sigma * dv_inv[2] * vth2) * jump_l * winv[1]
                    end

                    pen_vz = zero(FT)
                    if δ == 4 && nb_pz > 0
                        jump_r = f_arr[β, γ, 1, αx, αy, αz, nb_pz] - val_f
                        pen_vz += (sigma * dv_inv[3] * vth2) * jump_r * winv[4]
                    elseif δ == 1 && nb_mz > 0
                        jump_l = f_arr[β, γ, 4, αx, αy, αz, nb_mz] - val_f
                        pen_vz += (sigma * dv_inv[3] * vth2) * jump_l * winv[1]
                    end

                    R_raw[β, γ, δ, αx, αy, αz, b] = nu * (div_drag + lap_diff + pen_vx + pen_vy + pen_vz)
                end
            end

            # 3. Conservative projection
            if op.conservative
                b1 = zero(FT); b2 = zero(FT); b3 = zero(FT); b4 = zero(FT); b5 = zero(FT)
                for b in active_b_cell
                    ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                    for δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        v2 = vx^2 + vy^2 + vz^2

                        wt = w[β] * w[γ] * w[δ] * vol_factor
                        r_val = R_raw[β, γ, δ, αx, αy, αz, b]

                        b1 += wt * r_val
                        b2 += wt * r_val * vx
                        b3 += wt * r_val * vy
                        b4 += wt * r_val * vz
                        b5 += wt * r_val * v2
                    end
                end

                b_vec = SVector{5, Float64}(Float64(b1), Float64(b2), Float64(b3), Float64(b4), Float64(b5))
                norm_M = n_val / ((2π * vth2)^1.5)
                A_mat = fill!(A_ws, 0.0)

                for b in active_b_cell
                    ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                    for δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        v2 = vx^2 + vy^2 + vz^2

                        dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                        f_M = norm_M * exp(-dist2 / (2 * vth2))

                        wt = Float64(w[β] * w[γ] * w[δ] * vol_factor * f_M)
                        phi = SVector{5, Float64}(1.0, Float64(vx), Float64(vy), Float64(vz), Float64(v2))

                        for j in 1:5, i in 1:5
                            A_mat[i, j] += wt * phi[i] * phi[j]
                        end
                    end
                end

                cond_est = op.vth_floor * 1.0e-12
                for i in 1:5
                    A_mat[i, i] += cond_est
                end
                A_static = SMatrix{5, 5, Float64}(A_mat)
                lambda_vec = A_static \ b_vec

                for b in active_b_cell
                    ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                    for δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        v2 = vx^2 + vy^2 + vz^2

                        dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                        f_M = norm_M * exp(-dist2 / (2 * vth2))

                        phi = SVector{5, Float64}(1.0, Float64(vx), Float64(vy), Float64(vz), Float64(v2))
                        corr_dot = lambda_vec[1] * phi[1] + lambda_vec[2] * phi[2] + lambda_vec[3] * phi[3] + lambda_vec[4] * phi[4] + lambda_vec[5] * phi[5]
                        corr = FT(corr_dot * f_M)

                        R_raw[β, γ, δ, αx, αy, αz, b] -= corr
                    end
                end
            end
        end
    end

    if accumulate
        rhs .+= R_raw
    else
        copyto!(rhs, R_raw)
    end

    return nothing
end

# ==============================================================================
# 4. Pure Collision Steppers (SSP-RK2)
# ==============================================================================

"""
    dougherty_collision_step!(pool, basis, grid, mgr, dt; op=DoughertyCollisionOperator())

Advance the distribution function f purely under collisions over time step `dt` using SSP-RK2.
Guarantees discrete conservation of mass, momentum, and energy to machine precision.
"""
function dougherty_collision_step!(
        pool::PhaseSpacePool1D3V{A5},
        basis::GLLBasis4{FT},
        grid::PhaseGrid1D3V{FT},
        mgr::Union{BlockManager, Integer},
        dt::Real;
        op::DoughertyCollisionOperator = DoughertyCollisionOperator(),
        n_sub::Int = 1,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {A5, FT}
    sub_dt = FT(dt) / FT(n_sub)
    if work === nothing
        k1 = similar(pool.f)
        k2 = similar(pool.f)
        f_orig = similar(pool.f)
    else
        _, k1, k2, f_orig, _ = collision_workspace!(work, pool, _n_active(mgr))
    end
    for _ in 1:n_sub
        compute_dougherty_collisions!(k1, pool, basis, grid, mgr; op = op, accumulate = false, work = work)
        copyto!(f_orig, pool.f)
        pool.f .+= sub_dt .* k1
        compute_dougherty_collisions!(k2, pool, basis, grid, mgr; op = op, accumulate = false, work = work)
        pool.f .= FT(0.5) .* f_orig .+ FT(0.5) .* (pool.f .+ sub_dt .* k2)
    end
    return nothing
end

function dougherty_collision_step!(
        pool::PhaseSpacePool2D3V,
        basis::GLLBasis4{FT},
        grid::PhaseGrid2D3V{FT},
        mgr::Union{BlockManager, Integer},
        dt::Real;
        op::DoughertyCollisionOperator = DoughertyCollisionOperator(),
        n_sub::Int = 1,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FT}
    sub_dt = FT(dt) / FT(n_sub)
    if work === nothing
        k1 = similar(pool.f)
        k2 = similar(pool.f)
        f_orig = similar(pool.f)
    else
        _, k1, k2, f_orig, _ = collision_workspace!(work, pool, _n_active(mgr))
    end
    for _ in 1:n_sub
        compute_dougherty_collisions!(k1, pool, basis, grid, mgr; op = op, accumulate = false, work = work)
        copyto!(f_orig, pool.f)
        pool.f .+= sub_dt .* k1
        compute_dougherty_collisions!(k2, pool, basis, grid, mgr; op = op, accumulate = false, work = work)
        pool.f .= FT(0.5) .* f_orig .+ FT(0.5) .* (pool.f .+ sub_dt .* k2)
    end
    return nothing
end

function dougherty_collision_step!(
        pool::PhaseSpacePool3D3V,
        basis::GLLBasis4{FT},
        grid::PhaseGrid3D3V{FT},
        mgr::Union{BlockManager, Integer},
        dt::Real;
        op::DoughertyCollisionOperator = DoughertyCollisionOperator(),
        n_sub::Int = 1,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FT}
    sub_dt = FT(dt) / FT(n_sub)
    if work === nothing
        k1 = similar(pool.f)
        k2 = similar(pool.f)
        f_orig = similar(pool.f)
    else
        _, k1, k2, f_orig, _ = collision_workspace!(work, pool, _n_active(mgr))
    end
    for _ in 1:n_sub
        compute_dougherty_collisions!(k1, pool, basis, grid, mgr; op = op, accumulate = false, work = work)
        copyto!(f_orig, pool.f)
        pool.f .+= sub_dt .* k1
        compute_dougherty_collisions!(k2, pool, basis, grid, mgr; op = op, accumulate = false, work = work)
        pool.f .= FT(0.5) .* f_orig .+ FT(0.5) .* (pool.f .+ sub_dt .* k2)
    end
    return nothing
end

# ==============================================================================
# 5. Strang Splitting (Collisions + Vlasov-Hybrid)
# ==============================================================================

"""
    strang_collision_step_1d!(pool, fields, basis, grid, mgr, dt; op=DoughertyCollisionOperator(), kwargs...)

Second-order Strang operator splitting coupling collisionless Vlasov-hybrid kinetics and Dougherty collisions:
1. Half-step collisions: Δt / 2
2. Full-step Vlasov-hybrid: Δt
3. Half-step collisions: Δt / 2
"""
function strang_collision_step_1d!(
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D,
        basis::GLLBasis4,
        grid::PhaseGrid1D3V,
        mgr::BlockManager,
        dt::Real;
        op::DoughertyCollisionOperator = DoughertyCollisionOperator(),
        work::Union{Nothing, StepWorkspace} = nothing,
        kwargs...
    )
    # 1. Half-step collisions
    dougherty_collision_step!(pool, basis, grid, mgr, 0.5 * dt; op = op, work = work)

    # 2. Full-step Vlasov-Hybrid
    ssp_rk2_lowstorage_hybrid_step!(pool, fields, basis, grid, mgr; dt = dt, work = work, kwargs...)

    # 3. Half-step collisions
    dougherty_collision_step!(pool, basis, grid, mgr, 0.5 * dt; op = op, work = work)

    return nothing
end

"""
    strang_collision_step_2d!(pool, fields, basis, grid, mgr, dt; op=DoughertyCollisionOperator(), kwargs...)

Second-order Strang operator splitting for 2D3V Vlasov-hybrid kinetics and Dougherty collisions.
"""
function strang_collision_step_2d!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D,
        basis::GLLBasis4,
        grid::PhaseGrid2D3V,
        mgr::BlockManager,
        dt::Real;
        op::DoughertyCollisionOperator = DoughertyCollisionOperator(),
        work::Union{Nothing, StepWorkspace} = nothing,
        kwargs...
    )
    dougherty_collision_step!(pool, basis, grid, mgr, 0.5 * dt; op = op, work = work)
    ssp_rk2_lowstorage_hybrid_step_2d!(pool, fields, basis, grid, mgr; dt = dt, work = work, kwargs...)
    dougherty_collision_step!(pool, basis, grid, mgr, 0.5 * dt; op = op, work = work)
    return nothing
end

"""
    strang_collision_step_3d!(pool, fields, basis, grid, mgr, dt; op=DoughertyCollisionOperator(), kwargs...)

Second-order Strang operator splitting for 3D3V Vlasov-hybrid kinetics and Dougherty collisions.
"""
function strang_collision_step_3d!(
        pool::PhaseSpacePool3D3V,
        fields::HybridFields3D,
        basis::GLLBasis4,
        grid::PhaseGrid3D3V,
        mgr::BlockManager,
        dt::Real;
        op::DoughertyCollisionOperator = DoughertyCollisionOperator(),
        work::Union{Nothing, StepWorkspace} = nothing,
        kwargs...
    )
    dougherty_collision_step!(pool, basis, grid, mgr, 0.5 * dt; op = op, work = work)
    ssp_rk2_lowstorage_hybrid_step_3d!(pool, fields, basis, grid, mgr; dt = dt, work = work, kwargs...)
    dougherty_collision_step!(pool, basis, grid, mgr, 0.5 * dt; op = op, work = work)
    return nothing
end

# ==============================================================================
# 6. Physical Diagnostics & H-Theorem Auditing
# ==============================================================================

"""
    verify_h_theorem(f_init, f_final, basis, grid, mgr; epsilon=1e-12)

Verify the discrete Boltzmann H-theorem under collisions:
Returns NamedTuple `(S_init, S_final, delta_S, is_monotonic)` where `delta_S = S_final - S_init >= 0`.
"""
function verify_h_theorem(
        f_init::AbstractArray{FT, 5},
        f_final::AbstractArray{FT, 5},
        basis::GLLBasis4{FT},
        grid::PhaseGrid1D3V{FT},
        mgr::Union{BlockManager, Integer};
        epsilon::Real = 1.0e-12
    ) where {FT}
    w = basis.w
    dx_half = grid.dx * FT(0.5)
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * FT(0.125)
    eps_val = FT(epsilon)
    n_act = _n_active(mgr)

    S_init = zero(FT)
    S_final = zero(FT)

    for b in 1:n_act
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            wt = w[β] * w[γ] * w[δ] * w[α] * vol_factor * dx_half
            f0 = f_init[β, γ, δ, α, b]
            f1 = f_final[β, γ, δ, α, b]

            if f0 > zero(FT)
                S_init -= wt * f0 * log(f0 + eps_val)
            end
            if f1 > zero(FT)
                S_final -= wt * f1 * log(f1 + eps_val)
            end
        end
    end

    delta_S = S_final - S_init
    is_monotonic = delta_S >= -FT(1.0e-12)

    return (S_init = S_init, S_final = S_final, delta_S = delta_S, is_monotonic = is_monotonic)
end

"""
    measure_temperature_relaxation(pool, basis, grid, mgr)

Measure direction-dependent temperatures (Tx, Ty, Tz) and isotropic temperature T_iso.
Useful for validating bi-Maxwellian relaxation towards isotropy:
dT_x/dt = -2 ν_coll (T_x - T_iso).
"""
function measure_temperature_relaxation(
        pool::PhaseSpacePool1D3V,
        basis::GLLBasis4{FT},
        grid::PhaseGrid1D3V{FT},
        mgr::Union{BlockManager, Integer}
    ) where {FT}
    f_arr = Array(pool.f)
    coords = Array(pool.block_coords)
    w = basis.w
    ξ = basis.ξ
    dv = grid.dv
    dx_half = grid.dx * FT(0.5)
    vol_factor = (dv[1] * dv[2] * dv[3]) * FT(0.125)
    n_act = _n_active(mgr)

    total_mass = zero(FT)
    Px, Py, Pz = zero(FT), zero(FT), zero(FT)
    v2x, v2y, v2z = zero(FT), zero(FT), zero(FT)

    for b in 1:n_act
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
            vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
            vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

            wt = w[β] * w[γ] * w[δ] * w[α] * vol_factor * dx_half
            val = f_arr[β, γ, δ, α, b]

            total_mass += wt * val
            Px += wt * val * vx
            Py += wt * val * vy
            Pz += wt * val * vz
            v2x += wt * val * vx^2
            v2y += wt * val * vy^2
            v2z += wt * val * vz^2
        end
    end

    if total_mass == zero(FT)
        return (Tx = zero(FT), Ty = zero(FT), Tz = zero(FT), T_iso = zero(FT))
    end

    ux = Px / total_mass
    uy = Py / total_mass
    uz = Pz / total_mass

    Tx = v2x / total_mass - ux^2
    Ty = v2y / total_mass - uy^2
    Tz = v2z / total_mass - uz^2
    T_iso = (Tx + Ty + Tz) / FT(3.0)

    return (Tx = Tx, Ty = Ty, Tz = Tz, T_iso = T_iso)
end

end # module Collisions
