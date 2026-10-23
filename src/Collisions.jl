module Collisions

using KernelAbstractions
using StaticArrays
using ..BasisGLL: GLLBasis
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
    CoulombCollisionOperator,
    CoulombWorkspace,
    create_coulomb_workspace,
    compute_coulomb_collisions!,
    coulomb_collision_step!,
    measure_species_moments,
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
        basis::GLLBasis,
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

        for α in 1:length(basis.ξ)
            # 1. Compute macroscopic moments at node (ix, α)
            n_val = zero(FT)
            Px = zero(FT)
            Py = zero(FT)
            Pz = zero(FT)
            E2 = zero(FT)

            for b in active_b_ix
                ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
                for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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

                for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                    vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                    # Volume derivatives
                    df_dvx = (FT(2) * dv_inv[1]) * sum(D[β, m] * f_arr[m, γ, δ, α, b] for m in 1:length(basis.ξ))
                    df_dvy = (FT(2) * dv_inv[2]) * sum(D[γ, m] * f_arr[β, m, δ, α, b] for m in 1:length(basis.ξ))
                    df_dvz = (FT(2) * dv_inv[3]) * sum(D[δ, m] * f_arr[β, γ, m, α, b] for m in 1:length(basis.ξ))

                    d2f_dvx2 = (FT(2) * dv_inv[1])^2 * sum(D2[β, m] * f_arr[m, γ, δ, α, b] for m in 1:length(basis.ξ))
                    d2f_dvy2 = (FT(2) * dv_inv[2])^2 * sum(D2[γ, m] * f_arr[β, m, δ, α, b] for m in 1:length(basis.ξ))
                    d2f_dvz2 = (FT(2) * dv_inv[3])^2 * sum(D2[δ, m] * f_arr[β, γ, m, α, b] for m in 1:length(basis.ξ))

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
                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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
                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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
                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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
        basis::GLLBasis,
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

        for αy in 1:length(basis.ξ), αx in 1:length(basis.ξ)
            # 1. Moments at (ix, iy, αx, αy)
            n_val = zero(FT); Px = zero(FT); Py = zero(FT); Pz = zero(FT); E2 = zero(FT)
            for b in active_b_cell
                ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
                for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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

                for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                    vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                    df_dvx = (FT(2) * dv_inv[1]) * sum(D[β, m] * f_arr[m, γ, δ, αx, αy, b] for m in 1:length(basis.ξ))
                    df_dvy = (FT(2) * dv_inv[2]) * sum(D[γ, m] * f_arr[β, m, δ, αx, αy, b] for m in 1:length(basis.ξ))
                    df_dvz = (FT(2) * dv_inv[3]) * sum(D[δ, m] * f_arr[β, γ, m, αx, αy, b] for m in 1:length(basis.ξ))

                    d2f_dvx2 = (FT(2) * dv_inv[1])^2 * sum(D2[β, m] * f_arr[m, γ, δ, αx, αy, b] for m in 1:length(basis.ξ))
                    d2f_dvy2 = (FT(2) * dv_inv[2])^2 * sum(D2[γ, m] * f_arr[β, m, δ, αx, αy, b] for m in 1:length(basis.ξ))
                    d2f_dvz2 = (FT(2) * dv_inv[3])^2 * sum(D2[δ, m] * f_arr[β, γ, m, αx, αy, b] for m in 1:length(basis.ξ))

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
                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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
                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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
                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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
        basis::GLLBasis,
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

        for αz in 1:length(basis.ξ), αy in 1:length(basis.ξ), αx in 1:length(basis.ξ)
            # 1. Moments at (ix, iy, iz, αx, αy, αz)
            n_val = zero(FT); Px = zero(FT); Py = zero(FT); Pz = zero(FT); E2 = zero(FT)
            for b in active_b_cell
                ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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

                for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                    vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                    df_dvx = (FT(2) * dv_inv[1]) * sum(D[β, m] * f_arr[m, γ, δ, αx, αy, αz, b] for m in 1:length(basis.ξ))
                    df_dvy = (FT(2) * dv_inv[2]) * sum(D[γ, m] * f_arr[β, m, δ, αx, αy, αz, b] for m in 1:length(basis.ξ))
                    df_dvz = (FT(2) * dv_inv[3]) * sum(D[δ, m] * f_arr[β, γ, m, αx, αy, αz, b] for m in 1:length(basis.ξ))

                    d2f_dvx2 = (FT(2) * dv_inv[1])^2 * sum(D2[β, m] * f_arr[m, γ, δ, αx, αy, αz, b] for m in 1:length(basis.ξ))
                    d2f_dvy2 = (FT(2) * dv_inv[2])^2 * sum(D2[γ, m] * f_arr[β, m, δ, αx, αy, αz, b] for m in 1:length(basis.ξ))
                    d2f_dvz2 = (FT(2) * dv_inv[3])^2 * sum(D2[δ, m] * f_arr[β, γ, m, αx, αy, αz, b] for m in 1:length(basis.ξ))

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
                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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
                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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
                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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
        basis::GLLBasis,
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
        basis::GLLBasis,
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
        basis::GLLBasis,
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
        basis::GLLBasis,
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
        basis::GLLBasis,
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
        basis::GLLBasis,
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
        basis::GLLBasis,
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
        for α in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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
        basis::GLLBasis,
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
        for α in 1:length(basis.ξ), δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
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

# ==============================================================================
# 7. Cross-species Coulomb collisions
# ==============================================================================

"""
    CoulombCollisionOperator{FT}

Configuration for the cross-species Coulomb collision operator.  For every ordered pair
`(α, β)` of distinct species the test-particle friction–diffusion operator

```math
\\partial_t f_\\alpha = \\sum_{\\beta \\neq \\alpha} \\frac{\\partial}{\\partial v_i}
\\left[ \\nu_{\\alpha\\beta}(v) \\left( (v_i - u_{\\beta,i}) f_\\alpha
+ \\frac{T_\\beta}{m_\\alpha} \\frac{\\partial f_\\alpha}{\\partial v_i} \\right) \\right],
```

```math
\\nu_{\\alpha\\beta}(v) = \\nu_0\\, \\frac{n_\\beta\\, Z_\\alpha^2 Z_\\beta^2 \\ln\\Lambda}
{m_\\alpha^2 \\left(\\lvert v - u_\\beta\\rvert^2 + v_{\\mathrm{cut}}^2
+ v_{\\mathrm{th},\\beta}^2\\right)^{3/2}}
```

is applied.  The velocity-dependent frequency is the difference from the Dougherty
operator; the friction–diffusion structure keeps the operator realizable.  `ν` sits inside
the velocity divergence (the self-adjoint Fokker–Planck form), so each pair is dissipative.
Intra-species isotropization remains the job of [`DoughertyCollisionOperator`](@ref); this
operator only couples distinct species.

Fields:

- `species`: optional subset of species names (from `state.species`) to collide; `nothing`
  collides every pair in the state.
- `lnΛ`: Coulomb logarithm.
- `nu_scale`: prefactor `ν₀` absorbing units and the normalization convention.
- `v_cutoff`: floor `v_cut` on `|v - u_β|`, which regularizes the `1/v³` growth at low speed.
- `n_sub`: number of SSP-RK2 sub-steps used by [`coulomb_collision_step!`](@ref).
- `floor`: density floor below which a species is left untouched at a node.
- `vth_floor`: thermal-speed floor for the Maxwellian used in the projection.
- `sigma`: inter-block jump penalty in velocity space (as in the Dougherty operator).
- `conservative`: apply the global mass/momentum/energy projection (default `true`).
"""
struct CoulombCollisionOperator{FT <: AbstractFloat}
    species::Union{Nothing, Vector{Symbol}}
    lnΛ::FT
    nu_scale::FT
    v_cutoff::FT
    n_sub::Int
    floor::FT
    vth_floor::FT
    sigma::FT
    conservative::Bool
end

function CoulombCollisionOperator(;
        species::Union{Nothing, AbstractVector{Symbol}} = nothing,
        lnΛ::Real = 10.0,
        nu_scale::Real = 1.0,
        v_cutoff::Real = 0.0,
        n_sub::Integer = 1,
        floor::Real = 1.0e-6,
        vth_floor::Real = 1.0e-4,
        sigma::Real = 8.0,
        conservative::Bool = true
    )
    FT = float(promote_type(typeof(lnΛ), typeof(nu_scale), typeof(v_cutoff),
        typeof(floor), typeof(vth_floor), typeof(sigma)))
    nu_scale >= 0 || throw(ArgumentError("nu_scale must be non-negative"))
    lnΛ >= 0 || throw(ArgumentError("lnΛ must be non-negative"))
    v_cutoff >= 0 || throw(ArgumentError("v_cutoff must be non-negative"))
    n_sub >= 1 || throw(ArgumentError("n_sub must be at least 1"))
    return CoulombCollisionOperator{FT}(
        species === nothing ? nothing : collect(Symbol, species),
        FT(lnΛ), FT(nu_scale), FT(v_cutoff), Int(n_sub),
        FT(floor), FT(vth_floor), FT(sigma), conservative
    )
end

"""
    CoulombWorkspace{FT, A, R, H}

Pre-allocated scratch storage for the cross-species Coulomb operator: one RHS/stage buffer
per species plus the per-node moment buffers of the conservative projection.  Create it once
with [`create_coulomb_workspace`](@ref) and pass it to every collision evaluation so that a
step performs no allocation proportional to the phase-space size.
"""
struct CoulombWorkspace{FT, A, R, H}
    blocks::Array{Vector{Int}, R}
    charge::Vector{FT}
    mass::Vector{FT}
    active::Vector{Bool}
    n::Vector{FT}
    u::Matrix{FT}
    vth2::Vector{FT}
    M0::Vector{FT}
    M1::Matrix{FT}
    M2::Vector{FT}
    B0::Vector{FT}
    K::Matrix{FT}
    f_all::Vector{H}      # host copies of the species distributions (aliases for host arrays)
    rhs_host::Vector{H}   # host accumulation buffers for the operator
    rhs::Vector{A}
    k2::Vector{A}
    f0::Vector{A}
end


"""
    create_coulomb_workspace(state) -> CoulombWorkspace

Allocate the scratch buffers used by [`compute_coulomb_collisions!`](@ref) and
[`coulomb_collision_step!`](@ref) for the species contained in `state`.
"""
function create_coulomb_workspace(state)
    pools = state.pools
    species = state.species
    S = length(pools)
    S == length(species) ||
        throw(ArgumentError("state holds $(length(pools)) pools but $(length(species)) species"))
    f1 = pools[1].f
    FT = eltype(f1)
    R = ndims(f1) - 4
    1 <= R <= 3 || throw(ArgumentError("unsupported phase-space rank $(R); expected 1D, 2D or 3D"))
    nact = size(f1, ndims(f1))

    coords = Array(pools[1].block_coords)
    ncells = ntuple(d -> Int(maximum(@view coords[d, 1:nact])), R)
    blocks = Array{Vector{Int}}(undef, ncells...)
    for i in eachindex(blocks)
        blocks[i] = Int[]
    end
    for b in 1:nact
        idx = ntuple(d -> Int(coords[d, b]), R)
        push!(blocks[idx...], b)
    end

    A = typeof(f1)
    # Host staging: for host arrays these are placeholders that get aliased to the pool
    # arrays on every call; for device arrays they are real host buffers, allocated once.
    H = Array{FT, ndims(f1)}
    host_buf() = f1 isa Array ? f1 : Array{FT}(undef, size(f1))
    return CoulombWorkspace{FT, A, R, H}(
        blocks,
        zeros(FT, S), zeros(FT, S), fill(false, S),
        zeros(FT, S), zeros(FT, 3, S), zeros(FT, S),
        zeros(FT, S), zeros(FT, 3, S), zeros(FT, S), zeros(FT, S),
        zeros(FT, 4, 4),
        H[host_buf() for _ in 1:S], H[host_buf() for _ in 1:S],
        [similar(f1) for _ in 1:S], [similar(f1) for _ in 1:S],
        [similar(f1) for _ in 1:S]
    )
end

"""
    compute_coulomb_collisions!(rhs, state, basis, grid; op=..., accumulate=false, ws=nothing)

Evaluate the cross-species Coulomb collision operator for every species in `state`,
writing the result into `rhs` (one array per species, in `state.species` order).

The discrete operator is evaluated node by node.  After the raw friction–diffusion terms,
an optional conservative projection removes the residual mass, momentum and energy errors:
mass is conserved per species while total momentum and total energy are conserved only
globally, which is what allows species to exchange energy (temperature equilibration).

The correction is the minimum-norm (in `f_M`-weighted `L2`) field that annihilates the four
global invariants, i.e. `δR_α = (λ_0^α + μ·v + μ_2 v²) f_{M,α}` with species-independent
`(μ, μ_2)`; the four multipliers follow from one `4×4` symmetric Gram solve per node.
"""
function compute_coulomb_collisions!(
        rhs::AbstractVector,
        state,
        basis::GLLBasis,
        grid;
        op::CoulombCollisionOperator = CoulombCollisionOperator(),
        accumulate::Bool = false,
        ws::Union{Nothing, CoulombWorkspace} = nothing
    )
    pools = state.pools
    species = state.species
    S = length(pools)
    S == length(species) ||
        throw(ArgumentError("state holds $(length(pools)) pools but $(length(species)) species"))
    length(rhs) == S ||
        throw(ArgumentError("rhs must hold one array per species ($(S)), got $(length(rhs))"))

    f1 = pools[1].f
    FT = eltype(f1)
    R = ndims(f1) - 4
    fsz = size(f1)
    for s in 2:S
        size(pools[s].f) == fsz || throw(ArgumentError(
            "all species must share one phase-space block layout; species 1 is $(fsz), " *
                "species $s is $(size(pools[s].f))"
        ))
    end

    if !accumulate
        for r in rhs
            fill!(r, zero(FT))
        end
    end
    (S < 2 || op.nu_scale <= 0 || op.lnΛ <= 0) && return nothing

    work = ws === nothing ? create_coulomb_workspace(state) : ws
    nact = size(f1, ndims(f1))
    coords = Array(pools[1].block_coords)
    neigh = Array(pools[1].neighbors)

    # Host staging.  The operator below is a host loop (per-node 4×4 Gram solves of the
    # conservative projection).  Host arrays are used in place; device arrays are copied
    # into the workspace's persistent host buffers and the result copied back.  The
    # operator is field-sized work applied once per collision substep, so the transfer
    # is small next to a Vlasov stage (Phase 14, M74).
    f_all = work.f_all
    rhs_host = work.rhs_host
    for s in 1:S
        if pools[s].f isa Array
            f_all[s] = pools[s].f
            rhs_host[s] = rhs[s]
        else
            copyto!(f_all[s], pools[s].f)
            copyto!(rhs_host[s], rhs[s])
        end
    end

    Z = work.charge
    mass = work.mass
    active = work.active
    for s in 1:S
        Z[s] = FT(species[s].charge)
        mass[s] = FT(species[s].mass)
        active[s] = op.species === nothing || species[s].name in op.species
    end

    w = basis.w
    w_inv = basis.w_inv
    ξ = basis.ξ
    D = basis.D
    Dw = basis.D_weak
    vmin = grid.vmin
    dv = grid.dv
    dv_inv = grid.dv_inv
    dscale = (FT(2) * dv_inv[1], FT(2) * dv_inv[2], FT(2) * dv_inv[3])
    vol = dv[1] * dv[2] * dv[3] * FT(0.125)
    lu = FT(op.lnΛ)
    nu_scale = FT(op.nu_scale)
    vcut2 = FT(op.v_cutoff)^2
    dens_floor = FT(op.floor)
    vth_floor_sq = FT(op.vth_floor)^2
    sigma = FT(op.sigma)

    mom_n = work.n
    mom_u = work.u
    mom_vth2 = work.vth2
    nbr = 2R + 1          # first velocity-neighbour row of `neighbors`
    vrow = R + 1          # first velocity-block row of `block_coords`

    for cell in CartesianIndices(work.blocks)
        blist = work.blocks[cell]
        isempty(blist) && continue

        for nod in CartesianIndices(ntuple(_ -> 4, R))
            nidx = Tuple(nod)

            # ---------------- 1. moments per species at this node ----------------
            for s in 1:S
                ns = zero(FT); px = zero(FT); py = zero(FT); pz = zero(FT); e2 = zero(FT)
                if active[s]
                    fs = f_all[s]
                    for b in blist
                        ivx = coords[vrow, b]; ivy = coords[vrow + 1, b]; ivz = coords[vrow + 2, b]
                        for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                            vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                            vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                            vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                            wt = w[β] * w[γ] * w[δ] * vol
                            fv = fs[β, γ, δ, nidx..., b]
                            ns += wt * fv
                            px += wt * fv * vx
                            py += wt * fv * vy
                            pz += wt * fv * vz
                            e2 += wt * fv * (vx * vx + vy * vy + vz * vz)
                        end
                    end
                end
                mom_n[s] = ns
                if ns >= dens_floor
                    ux = px / ns; uy = py / ns; uz = pz / ns
                    mom_u[1, s] = ux; mom_u[2, s] = uy; mom_u[3, s] = uz
                    mom_vth2[s] = max(vth_floor_sq, (e2 / ns - (ux * ux + uy * uy + uz * uz)) / FT(3))
                else
                    mom_u[1, s] = zero(FT); mom_u[2, s] = zero(FT); mom_u[3, s] = zero(FT)
                    mom_vth2[s] = vth_floor_sq
                end
            end

            # ---------------- 2. raw friction–diffusion RHS ----------------
            any_active = false
            for s in 1:S
                any_active |= active[s] && mom_n[s] >= dens_floor
            end
            any_active || continue

            for α in 1:S
                (active[α] && mom_n[α] >= dens_floor) || continue
                fα = f_all[α]
                Rα = rhs_host[α]
                mα = mass[α]

                for b in blist
                    ivx = coords[vrow, b]; ivy = coords[vrow + 1, b]; ivz = coords[vrow + 2, b]
                    nbp = neigh[nbr, b]; nbm = neigh[nbr + 1, b]
                    nbp_y = neigh[nbr + 2, b]; nbm_y = neigh[nbr + 3, b]
                    nbp_z = neigh[nbr + 4, b]; nbm_z = neigh[nbr + 5, b]

                    vxs = ntuple(m -> vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[m] + one(FT)) * FT(0.5)), 4)
                    vys = ntuple(m -> vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[m] + one(FT)) * FT(0.5)), 4)
                    vzs = ntuple(m -> vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[m] + one(FT)) * FT(0.5)), 4)

                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                        val = fα[β, γ, δ, nidx..., b]
                        fx = (fα[1, γ, δ, nidx..., b], fα[2, γ, δ, nidx..., b],
                            fα[3, γ, δ, nidx..., b], fα[4, γ, δ, nidx..., b])
                        fy = (fα[β, 1, δ, nidx..., b], fα[β, 2, δ, nidx..., b],
                            fα[β, 3, δ, nidx..., b], fα[β, 4, δ, nidx..., b])
                        fz = (fα[β, γ, 1, nidx..., b], fα[β, γ, 2, nidx..., b],
                            fα[β, γ, 3, nidx..., b], fα[β, γ, 4, nidx..., b])

                        acc = zero(FT)
                        for βs in 1:S
                            (βs != α && active[βs] && mom_n[βs] >= dens_floor) || continue
                            uβx = mom_u[1, βs]; uβy = mom_u[2, βs]; uβz = mom_u[3, βs]
                            θβ = mom_vth2[βs]
                            # (T_β / m_α) = (T_β / m_β) * (m_β / m_α)
                            diff = θβ * (mass[βs] / mα)
                            nu0 = nu_scale * mom_n[βs] * Z[α]^2 * Z[βs]^2 * lu / (mα * mα)

                            cx = vxs[β] - uβx
                            cy = vys[γ] - uβy
                            cz = vzs[δ] - uβz

                            # DG weak form of  C = Σ_d ∂_d F_d,
                            #   F_d = ν(|v-u_β|) (c_d f + (T_β/m_α) ∂_d f),
                            # with an BR2/SIPG face flux
                            #   F̂ = {F} - σ ν (T_β/m_α) [f]/Δv.
                            # The volume term telescopes (mass is conserved exactly) and the
                            # face flux supplies both consistency and the jump penalty that
                            # couples neighbouring velocity blocks.
                            sx = zero(FT); sy = zero(FT); sz = zero(FT)
                            FxR = zero(FT); FxL = zero(FT); νxR = zero(FT); νxL = zero(FT)
                            FyR = zero(FT); FyL = zero(FT); νyR = zero(FT); νyL = zero(FT)
                            FzR = zero(FT); FzL = zero(FT); νzR = zero(FT); νzL = zero(FT)
                            for m in 1:length(basis.ξ)
                                dfm = dscale[1] * (D[m, 1] * fx[1] + D[m, 2] * fx[2] +
                                    D[m, 3] * fx[3] + D[m, 4] * fx[4])
                                cxm = vxs[m] - uβx
                                s2 = max(cxm * cxm + cy * cy + cz * cz, vcut2) + θβ
                                νm = nu0 / (s2 * sqrt(s2))
                                Fm = νm * (cxm * fx[m] + diff * dfm)
                                sx += Dw[β, m] * Fm
                                if m == 4
                                    FxR = Fm; νxR = νm
                                elseif m == 1
                                    FxL = Fm; νxL = νm
                                end

                                dfm = dscale[2] * (D[m, 1] * fy[1] + D[m, 2] * fy[2] +
                                    D[m, 3] * fy[3] + D[m, 4] * fy[4])
                                cym = vys[m] - uβy
                                s2 = max(cx * cx + cym * cym + cz * cz, vcut2) + θβ
                                νm = nu0 / (s2 * sqrt(s2))
                                Fm = νm * (cym * fy[m] + diff * dfm)
                                sy += Dw[γ, m] * Fm
                                if m == 4
                                    FyR = Fm; νyR = νm
                                elseif m == 1
                                    FyL = Fm; νyL = νm
                                end

                                dfm = dscale[3] * (D[m, 1] * fz[1] + D[m, 2] * fz[2] +
                                    D[m, 3] * fz[3] + D[m, 4] * fz[4])
                                czm = vzs[m] - uβz
                                s2 = max(cx * cx + cy * cy + czm * czm, vcut2) + θβ
                                νm = nu0 / (s2 * sqrt(s2))
                                Fm = νm * (czm * fz[m] + diff * dfm)
                                sz += Dw[δ, m] * Fm
                                if m == 4
                                    FzR = Fm; νzR = νm
                                elseif m == 1
                                    FzL = Fm; νzL = νm
                                end
                            end

                            acc += dscale[1] * sx + dscale[2] * sy + dscale[3] * sz

                            # Face fluxes; a missing neighbour means the velocity-space
                            # boundary, where the no-flux condition F̂ = 0 is imposed.
                            if β == 4 && nbp > 0
                                fnb = fα[1, γ, δ, nidx..., nbp]
                                dfnb = dscale[1] * (
                                    D[1, 1] * fα[1, γ, δ, nidx..., nbp] +
                                        D[1, 2] * fα[2, γ, δ, nidx..., nbp] +
                                        D[1, 3] * fα[3, γ, δ, nidx..., nbp] +
                                        D[1, 4] * fα[4, γ, δ, nidx..., nbp])
                                Fhat = 0.5 * (FxR + νxR * (cx * fnb + diff * dfnb)) -
                                    sigma * νxR * diff * dv_inv[1] * (fnb - val)
                                acc += dscale[1] * Fhat * w_inv[4]
                            elseif β == 1 && nbm > 0
                                fnb = fα[4, γ, δ, nidx..., nbm]
                                dfnb = dscale[1] * (
                                    D[4, 1] * fα[1, γ, δ, nidx..., nbm] +
                                        D[4, 2] * fα[2, γ, δ, nidx..., nbm] +
                                        D[4, 3] * fα[3, γ, δ, nidx..., nbm] +
                                        D[4, 4] * fα[4, γ, δ, nidx..., nbm])
                                Fhat = 0.5 * (FxL + νxL * (cx * fnb + diff * dfnb)) -
                                    sigma * νxL * diff * dv_inv[1] * (fnb - val)
                                acc -= dscale[1] * Fhat * w_inv[1]
                            end

                            if γ == 4 && nbp_y > 0
                                fnb = fα[β, 1, δ, nidx..., nbp_y]
                                dfnb = dscale[2] * (
                                    D[1, 1] * fα[β, 1, δ, nidx..., nbp_y] +
                                        D[1, 2] * fα[β, 2, δ, nidx..., nbp_y] +
                                        D[1, 3] * fα[β, 3, δ, nidx..., nbp_y] +
                                        D[1, 4] * fα[β, 4, δ, nidx..., nbp_y])
                                Fhat = 0.5 * (FyR + νyR * (cy * fnb + diff * dfnb)) -
                                    sigma * νyR * diff * dv_inv[2] * (fnb - val)
                                acc += dscale[2] * Fhat * w_inv[4]
                            elseif γ == 1 && nbm_y > 0
                                fnb = fα[β, 4, δ, nidx..., nbm_y]
                                dfnb = dscale[2] * (
                                    D[4, 1] * fα[β, 1, δ, nidx..., nbm_y] +
                                        D[4, 2] * fα[β, 2, δ, nidx..., nbm_y] +
                                        D[4, 3] * fα[β, 3, δ, nidx..., nbm_y] +
                                        D[4, 4] * fα[β, 4, δ, nidx..., nbm_y])
                                Fhat = 0.5 * (FyL + νyL * (cy * fnb + diff * dfnb)) -
                                    sigma * νyL * diff * dv_inv[2] * (fnb - val)
                                acc -= dscale[2] * Fhat * w_inv[1]
                            end

                            if δ == 4 && nbp_z > 0
                                fnb = fα[β, γ, 1, nidx..., nbp_z]
                                dfnb = dscale[3] * (
                                    D[1, 1] * fα[β, γ, 1, nidx..., nbp_z] +
                                        D[1, 2] * fα[β, γ, 2, nidx..., nbp_z] +
                                        D[1, 3] * fα[β, γ, 3, nidx..., nbp_z] +
                                        D[1, 4] * fα[β, γ, 4, nidx..., nbp_z])
                                Fhat = 0.5 * (FzR + νzR * (cz * fnb + diff * dfnb)) -
                                    sigma * νzR * diff * dv_inv[3] * (fnb - val)
                                acc += dscale[3] * Fhat * w_inv[4]
                            elseif δ == 1 && nbm_z > 0
                                fnb = fα[β, γ, 4, nidx..., nbm_z]
                                dfnb = dscale[3] * (
                                    D[4, 1] * fα[β, γ, 1, nidx..., nbm_z] +
                                        D[4, 2] * fα[β, γ, 2, nidx..., nbm_z] +
                                        D[4, 3] * fα[β, γ, 3, nidx..., nbm_z] +
                                        D[4, 4] * fα[β, γ, 4, nidx..., nbm_z])
                                Fhat = 0.5 * (FzL + νzL * (cz * fnb + diff * dfnb)) -
                                    sigma * νzL * diff * dv_inv[3] * (fnb - val)
                                acc -= dscale[3] * Fhat * w_inv[1]
                            end
                        end

                        Rα[β, γ, δ, nidx..., b] = acc
                    end
                end
            end

            # ---------------- 3. global conservative projection ----------------
            op.conservative || continue

            bmom = (zero(FT), zero(FT), zero(FT))
            ben = zero(FT)
            B0 = work.B0
            fill!(B0, zero(FT))
            for α in 1:S
                (active[α] && mom_n[α] >= dens_floor) || continue
                mα = mass[α]
                Rα = rhs_host[α]
                b0 = zero(FT)
                for b in blist
                    ivx = coords[vrow, b]; ivy = coords[vrow + 1, b]; ivz = coords[vrow + 2, b]
                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        wt = w[β] * w[γ] * w[δ] * vol
                        rv = Rα[β, γ, δ, nidx..., b]
                        b0 += wt * rv
                        wtm = wt * mα
                        bmom = (bmom[1] + wtm * rv * vx, bmom[2] + wtm * rv * vy, bmom[3] + wtm * rv * vz)
                        ben += FT(0.5) * wtm * rv * (vx * vx + vy * vy + vz * vz)
                    end
                end
                B0[α] = b0
            end

            K = work.K
            fill!(K, zero(FT))
            for α in 1:S
                (active[α] && mom_n[α] >= dens_floor) || continue
                mα = mass[α]
                nα = mom_n[α]
                uαx = mom_u[1, α]; uαy = mom_u[2, α]; uαz = mom_u[3, α]
                θα = mom_vth2[α]
                norm_M = nα / (FT(2π) * θα)^FT(1.5)
                fα = f_all[α]

                M0 = zero(FT)
                M1x = zero(FT); M1y = zero(FT); M1z = zero(FT)
                M2 = zero(FT)
                M11xx = zero(FT); M11xy = zero(FT); M11xz = zero(FT)
                M11yy = zero(FT); M11yz = zero(FT); M11zz = zero(FT)
                M12x = zero(FT); M12y = zero(FT); M12z = zero(FT)
                M22 = zero(FT)

                for b in blist
                    ivx = coords[vrow, b]; ivy = coords[vrow + 1, b]; ivz = coords[vrow + 2, b]
                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        d2 = (vx - uαx)^2 + (vy - uαy)^2 + (vz - uαz)^2
                        g = w[β] * w[γ] * w[δ] * vol * norm_M * exp(-d2 / (2 * θα))
                        v2 = vx * vx + vy * vy + vz * vz
                        M0 += g
                        M1x += g * vx; M1y += g * vy; M1z += g * vz
                        M2 += g * v2
                        M11xx += g * vx * vx; M11xy += g * vx * vy; M11xz += g * vx * vz
                        M11yy += g * vy * vy; M11yz += g * vy * vz; M11zz += g * vz * vz
                        M12x += g * vx * v2; M12y += g * vy * v2; M12z += g * vz * v2
                        M22 += g * v2 * v2
                    end
                end
                (M0 > zero(FT)) || continue

                work.M0[α] = M0
                work.M1[1, α] = M1x; work.M1[2, α] = M1y; work.M1[3, α] = M1z
                work.M2[α] = M2

                axx = M11xx - M1x * M1x / M0
                axy = M11xy - M1x * M1y / M0
                axz = M11xz - M1x * M1z / M0
                ayy = M11yy - M1y * M1y / M0
                ayz = M11yz - M1y * M1z / M0
                azz = M11zz - M1z * M1z / M0
                bx = M12x - M1x * M2 / M0
                by = M12y - M1y * M2 / M0
                bz = M12z - M1z * M2 / M0
                cc = M22 - M2 * M2 / M0

                K[1, 1] += mα * axx; K[1, 2] += mα * axy; K[1, 3] += mα * axz
                K[2, 2] += mα * ayy; K[2, 3] += mα * ayz; K[3, 3] += mα * azz
                K[1, 4] += mα * bx; K[2, 4] += mα * by; K[3, 4] += mα * bz
                K[4, 4] += mα * cc
            end
            K[2, 1] = K[1, 2]; K[3, 1] = K[1, 3]; K[3, 2] = K[2, 3]
            K[4, 1] = K[1, 4]; K[4, 2] = K[2, 4]; K[4, 3] = K[3, 4]

            # Mass is conserved per species, so each λ_0^α absorbs its own raw mass error
            # `B0[α]`; momentum and energy are only constrained globally, which is what lets
            # the species exchange energy.
            rmom1 = -bmom[1]; rmom2 = -bmom[2]; rmom3 = -bmom[3]
            ren = -FT(2) * ben
            for α in 1:S
                M0α = work.M0[α]
                (M0α > zero(FT)) || continue
                b0 = B0[α] * mass[α] / M0α
                rmom1 += b0 * work.M1[1, α]
                rmom2 += b0 * work.M1[2, α]
                rmom3 += b0 * work.M1[3, α]
                ren += b0 * work.M2[α]
            end

            # A degenerate node (e.g. a species whose density dropped below the floor)
            # leaves the Gram matrix singular; there is nothing to project then.
            (K[1, 1] > zero(FT) && K[4, 4] > zero(FT)) || continue

            rhs4 = SVector{4, FT}(rmom1, rmom2, rmom3, ren)
            Amat = SMatrix{4, 4, FT}(K[1, 1], K[2, 1], K[3, 1], K[4, 1],
                K[1, 2], K[2, 2], K[3, 2], K[4, 2],
                K[1, 3], K[2, 3], K[3, 3], K[4, 3],
                K[1, 4], K[2, 4], K[3, 4], K[4, 4])
            λ = Amat \ rhs4
            μx = λ[1]; μy = λ[2]; μz = λ[3]; μ2 = λ[4]

            for α in 1:S
                (active[α] && mom_n[α] >= dens_floor) || continue
                M0 = work.M0[α]
                (M0 > zero(FT)) || continue
                λ0 = -(μx * work.M1[1, α] + μy * work.M1[2, α] + μz * work.M1[3, α] +
                    μ2 * work.M2[α] + B0[α]) / M0

                uαx = mom_u[1, α]; uαy = mom_u[2, α]; uαz = mom_u[3, α]
                θα = mom_vth2[α]
                norm_M = mom_n[α] / (FT(2π) * θα)^FT(1.5)
                Rα = rhs_host[α]

                for b in blist
                    ivx = coords[vrow, b]; ivy = coords[vrow + 1, b]; ivz = coords[vrow + 2, b]
                    for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                        d2 = (vx - uαx)^2 + (vy - uαy)^2 + (vz - uαz)^2
                        fM = norm_M * exp(-d2 / (2 * θα))
                        corr = (λ0 + μx * vx + μy * vy + μz * vz +
                            μ2 * (vx * vx + vy * vy + vz * vz)) * fM
                        Rα[β, γ, δ, nidx..., b] += corr
                    end
                end
            end
        end
    end

    for s in 1:S
        rhs_host[s] === rhs[s] || copyto!(rhs[s], rhs_host[s])
    end
    return nothing
end

"""
    coulomb_collision_step!(state, basis, grid, dt; op=..., n_sub=op.n_sub, ws=nothing)

Advance every species distribution in `state` under cross-species Coulomb collisions only,
using SSP-RK2 with `n_sub` sub-steps of `dt / n_sub`.  Pass a workspace created by
[`create_coulomb_workspace`](@ref) to avoid allocating the stage buffers on every call.
"""
function coulomb_collision_step!(
        state,
        basis::GLLBasis,
        grid,
        dt::Real;
        op::CoulombCollisionOperator = CoulombCollisionOperator(),
        n_sub::Integer = op.n_sub,
        ws::Union{Nothing, CoulombWorkspace} = nothing
    )
    pools = state.pools
    S = length(pools)
    FT = eltype(pools[1].f)
    work = ws === nothing ? create_coulomb_workspace(state) : ws
    nstep = max(1, Int(n_sub))
    sub_dt = FT(dt) / FT(nstep)

    for _ in 1:nstep
        compute_coulomb_collisions!(work.rhs, state, basis, grid; op = op, ws = work)
        for s in 1:S
            copyto!(work.f0[s], pools[s].f)
            @. pools[s].f = pools[s].f + sub_dt * work.rhs[s]
        end
        compute_coulomb_collisions!(work.k2, state, basis, grid; op = op, ws = work)
        for s in 1:S
            @. pools[s].f = FT(0.5) * work.f0[s] + FT(0.5) * (pools[s].f + sub_dt * work.k2[s])
        end
    end
    return nothing
end

"""
    measure_species_moments(state, basis, grid)

Integrate each species' distribution over the whole phase space and return
`(n, ux, uy, uz, vth2)` as vectors indexed like `state.species`.  `vth2` is the
mass-specific temperature `T/m = (⟨v²⟩ - |u|²)/3`, i.e. the quantity the Coulomb operator
relaxes; the kinetic temperature of species `s` is `state.species[s].mass * vth2[s]`.
"""
function measure_species_moments(state, basis::GLLBasis, grid)
    pools = state.pools
    S = length(pools)
    FT = eltype(pools[1].f)
    w = basis.w
    ξ = basis.ξ
    dv = grid.dv
    vol = dv[1] * dv[2] * dv[3] * FT(0.125)

    n = zeros(FT, S); ux = zeros(FT, S); uy = zeros(FT, S); uz = zeros(FT, S)
    vth2 = zeros(FT, S)
    for s in 1:S
        pool = pools[s]
        f = Array(pool.f)
        coords = Array(pool.block_coords)
        R = ndims(f) - 4
        nact = size(f, ndims(f))
        spvol = (grid.dx * FT(0.5),
            R >= 2 ? grid.dy * FT(0.5) : one(FT),
            R >= 3 ? grid.dz * FT(0.5) : one(FT))
        mass_s = zero(FT); px = zero(FT); py = zero(FT); pz = zero(FT); e2 = zero(FT)
        for b in 1:nact
            ivx = coords[R + 1, b]; ivy = coords[R + 2, b]; ivz = coords[R + 3, b]
            for nod in CartesianIndices(ntuple(_ -> 4, R))
                nidx = Tuple(nod)
                wt_s = w[nidx[1]] * spvol[1]
                if R >= 2
                    wt_s *= w[nidx[2]] * spvol[2]
                end
                if R >= 3
                    wt_s *= w[nidx[3]] * spvol[3]
                end
                for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                    vx = grid.vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    wt = w[β] * w[γ] * w[δ] * vol * wt_s
                    fv = f[β, γ, δ, nidx..., b]
                    mass_s += wt * fv
                    px += wt * fv * vx; py += wt * fv * vy; pz += wt * fv * vz
                    e2 += wt * fv * (vx * vx + vy * vy + vz * vz)
                end
            end
        end
        n[s] = mass_s
        if mass_s > zero(FT)
            ux[s] = px / mass_s; uy[s] = py / mass_s; uz[s] = pz / mass_s
            vth2[s] = (e2 / mass_s - (ux[s]^2 + uy[s]^2 + uz[s]^2)) / FT(3)
        end
    end
    return (n = n, ux = ux, uy = uy, uz = uz, vth2 = vth2)
end

end # module Collisions
