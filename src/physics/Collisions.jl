module Collisions

using KernelAbstractions
using StaticArrays
using ..BasisGLL: GLLBasis, _sv_get, _sm_get, gll_basis
using ..Grids: PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager
using ..Grids: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using ..TimeIntegration: ssp_rk2_lowstorage_hybrid_step!,
    ssp_rk2_lowstorage_hybrid_step_2d!,
    ssp_rk2_lowstorage_hybrid_step_3d!
using ..Workspace: StepWorkspace, collision_rhs_buffer!,
    collision_stage_buffer!, collision_cell_map!
using ..TimerUtils: @_cpu_batch, @_fma, _host_array
using ..KernelsVlasovCPU: _use_native_cpu, _dispatch_device_or_ka_cpu
using ..BackendServices: _sync_cpu_ka!, device_block_extents, device_spatial_csr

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

@inline function _max_coord_in_row(coords::AbstractMatrix{<:Integer}, n_act::Int, row::Int)
    m = 1
    @inbounds for b in 1:n_act
        v = Int(coords[row, b])
        v > m && (m = v)
    end
    return m
end

@inline function _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β::Int, γ::Int, δ::Int, ::Type{FT}) where {FT}
    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
    return vx, vy, vz
end

@inline function _apply_collision_rhs!(rhs::Array{FT, N}, R_raw::Array{FT, N}, n_act::Int, accumulate::Bool) where {FT, N}
    n_act <= 0 && return nothing
    stride = length(R_raw) ÷ size(R_raw, N)
    n_tot = stride * n_act
    if accumulate
        @_cpu_batch for idx in 1:n_tot
            @inbounds rhs[idx] += R_raw[idx]
        end
    else
        @_cpu_batch for idx in 1:n_tot
            @inbounds rhs[idx] = R_raw[idx]
        end
    end
    return nothing
end

@inline function _apply_collision_rhs!(rhs::AbstractArray{FT, N}, R_raw::Array{FT, N}, n_act::Int, accumulate::Bool) where {FT, N}
    if size(rhs, N) == n_act
        if accumulate
            rhs .+= R_raw
        else
            copyto!(rhs, R_raw)
        end
    else
        dst_view = selectdim(rhs, N, 1:n_act)
        if accumulate
            dst_view .+= R_raw
        else
            copyto!(dst_view, R_raw)
        end
    end
    return nothing
end

@inline function _copy_active_coll!(dst::Array{FT, N}, src::Array{FT, N}, n_act::Int) where {FT, N}
    n_act <= 0 && return nothing
    stride = length(dst) ÷ size(dst, N)
    n_tot = stride * n_act
    @_cpu_batch for idx in 1:n_tot
        @inbounds dst[idx] = src[idx]
    end
    return nothing
end

@inline function _copy_active_coll!(dst, src, n_act::Int)
    copyto!(dst, src)
    return nothing
end

@inline function _axpy_active_coll!(f::Array{FT, N}, k1::Array{FT, N}, dt::FT, n_act::Int) where {FT, N}
    n_act <= 0 && return nothing
    stride = length(f) ÷ size(f, N)
    n_tot = stride * n_act
    @_cpu_batch for idx in 1:n_tot
        @inbounds f[idx] = @_fma(f[idx] + dt * k1[idx])
    end
    return nothing
end

@inline function _axpy_active_coll!(f, k1, dt, n_act::Int)
    f .+= dt .* k1
    return nothing
end

@inline function _rk2_comb_active_coll!(f::Array{FT, N}, f0::Array{FT, N}, k2::Array{FT, N}, dt::FT, n_act::Int) where {FT, N}
    n_act <= 0 && return nothing
    stride = length(f) ÷ size(f, N)
    n_tot = stride * n_act
    half = FT(0.5)
    @_cpu_batch for idx in 1:n_tot
        @inbounds f[idx] = half * f0[idx] + half * @_fma(f[idx] + dt * k2[idx])
    end
    return nothing
end

@inline function _rk2_comb_active_coll!(f, f0, k2, dt, n_act::Int)
    half = eltype(f)(0.5)
    f .= half .* f0 .+ half .* (f .+ dt .* k2)
    return nothing
end

function _dougherty_cell_1d!(
        ix::Int,
        R_raw::AbstractArray{FT, 5},
        f_arr::AbstractArray{FT, 5},
        coords::AbstractMatrix{<:Integer},
        neigh::AbstractMatrix{<:Integer},
        offsets::AbstractVector{Int32},
        cell_blocks::AbstractVector{Int32},
        D,
        D2,
        w,
        ξ,
        winv,
        grid::PhaseGrid1D3V{FT},
        vol_factor::FT,
        nu::FT,
        sigma::FT,
        dens_floor::FT,
        vth_floor_sq::FT,
        cond_est::Float64,
        conservative::Bool,
        p_nodes::Int
    ) where {FT}
    b_start = Int(offsets[ix])
    b_end = Int(offsets[ix + 1]) - 1
    b_start > b_end && return nothing

    dv = grid.dv
    dv_inv = grid.dv_inv
    s2x = FT(2) * dv_inv[1]
    s2y = FT(2) * dv_inv[2]
    s2z = FT(2) * dv_inv[3]
    s2x2 = s2x * s2x
    s2y2 = s2y * s2y
    s2z2 = s2z * s2z
    inv_sqrt_2pi3 = 1.0 # applied via ((2π * vth2)^1.5) below

    @inbounds for α in 1:p_nodes
        n_val = zero(FT)
        Px = zero(FT)
        Py = zero(FT)
        Pz = zero(FT)
        E2 = zero(FT)

        for ptr in b_start:b_end
            b = Int(cell_blocks[ptr])
            ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
            for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)
                v2 = vx * vx + vy * vy + vz * vz
                wt = w[β] * w[γ] * w[δ] * vol_factor
                f_val = f_arr[β, γ, δ, α, b]
                wf = wt * f_val
                n_val += wf
                Px = @_fma(Px + wf * vx)
                Py = @_fma(Py + wf * vy)
                Pz = @_fma(Pz + wf * vz)
                E2 = @_fma(E2 + wf * v2)
            end
        end

        if n_val < dens_floor
            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                    R_raw[β, γ, δ, α, b] = zero(FT)
                end
            end
            continue
        end

        ux = Px / n_val
        uy = Py / n_val
        uz = Pz / n_val
        vth2 = max(vth_floor_sq, (E2 / n_val - (ux * ux + uy * uy + uz * uz)) / FT(3.0))

        for ptr in b_start:b_end
            b = Int(cell_blocks[ptr])
            ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
            nb_px, nb_mx = neigh[3, b], neigh[4, b]
            nb_py, nb_my = neigh[5, b], neigh[6, b]
            nb_pz, nb_mz = neigh[7, b], neigh[8, b]

            for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)

                s1x = zero(FT); s1y = zero(FT); s1z = zero(FT)
                s2vx = zero(FT); s2vy = zero(FT); s2vz = zero(FT)
                @_fma for m in 1:p_nodes
                    fxm = f_arr[m, γ, δ, α, b]
                    fym = f_arr[β, m, δ, α, b]
                    fzm = f_arr[β, γ, m, α, b]
                    s1x += D[β, m] * fxm
                    s1y += D[γ, m] * fym
                    s1z += D[δ, m] * fzm
                    s2vx += D2[β, m] * fxm
                    s2vy += D2[γ, m] * fym
                    s2vz += D2[δ, m] * fzm
                end

                df_dvx = s2x * s1x
                df_dvy = s2y * s1y
                df_dvz = s2z * s1z
                d2f_dvx2 = s2x2 * s2vx
                d2f_dvy2 = s2y2 * s2vy
                d2f_dvz2 = s2z2 * s2vz

                val_f = f_arr[β, γ, δ, α, b]
                div_drag = FT(3.0) * val_f + (vx - ux) * df_dvx + (vy - uy) * df_dvy + (vz - uz) * df_dvz
                lap_diff = vth2 * (d2f_dvx2 + d2f_dvy2 + d2f_dvz2)

                pen_vx = zero(FT)
                if β == p_nodes && nb_px > 0
                    jump_r = f_arr[1, γ, δ, α, nb_px] - val_f
                    pen_vx = (sigma * dv_inv[1] * vth2) * jump_r * winv[p_nodes]
                elseif β == 1 && nb_mx > 0
                    jump_l = f_arr[p_nodes, γ, δ, α, nb_mx] - val_f
                    pen_vx = (sigma * dv_inv[1] * vth2) * jump_l * winv[1]
                end

                pen_vy = zero(FT)
                if γ == p_nodes && nb_py > 0
                    jump_r = f_arr[β, 1, δ, α, nb_py] - val_f
                    pen_vy = (sigma * dv_inv[2] * vth2) * jump_r * winv[p_nodes]
                elseif γ == 1 && nb_my > 0
                    jump_l = f_arr[β, p_nodes, δ, α, nb_my] - val_f
                    pen_vy = (sigma * dv_inv[2] * vth2) * jump_l * winv[1]
                end

                pen_vz = zero(FT)
                if δ == p_nodes && nb_pz > 0
                    jump_r = f_arr[β, γ, 1, α, nb_pz] - val_f
                    pen_vz = (sigma * dv_inv[3] * vth2) * jump_r * winv[p_nodes]
                elseif δ == 1 && nb_mz > 0
                    jump_l = f_arr[β, γ, p_nodes, α, nb_mz] - val_f
                    pen_vz = (sigma * dv_inv[3] * vth2) * jump_l * winv[1]
                end

                R_raw[β, γ, δ, α, b] = nu * (div_drag + lap_diff + pen_vx + pen_vy + pen_vz)
            end
        end

        if conservative
            b1 = zero(FT); b2 = zero(FT); b3 = zero(FT); b4 = zero(FT); b5 = zero(FT)
            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
                for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                    vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)
                    v2 = vx * vx + vy * vy + vz * vz
                    wt = w[β] * w[γ] * w[δ] * vol_factor
                    r_val = R_raw[β, γ, δ, α, b]
                    wr = wt * r_val
                    b1 += wr
                    b2 = @_fma(b2 + wr * vx)
                    b3 = @_fma(b3 + wr * vy)
                    b4 = @_fma(b4 + wr * vz)
                    b5 = @_fma(b5 + wr * v2)
                end
            end

            b_vec = SVector{5, Float64}(Float64(b1), Float64(b2), Float64(b3), Float64(b4), Float64(b5))
            norm_M = n_val / ((2π * vth2)^1.5)
            A_mat = zero(MMatrix{5, 5, Float64, 25})

            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
                for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                    vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)
                    v2 = vx * vx + vy * vy + vz * vz
                    dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                    f_M = norm_M * exp(-dist2 / (2 * vth2))
                    wt = Float64(w[β] * w[γ] * w[δ] * vol_factor * f_M)
                    phi = SVector{5, Float64}(1.0, Float64(vx), Float64(vy), Float64(vz), Float64(v2))
                    for j in 1:5, i in 1:5
                        A_mat[i, j] = @_fma(A_mat[i, j] + wt * phi[i] * phi[j])
                    end
                end
            end

            for i in 1:5
                A_mat[i, i] += cond_est
            end
            A_static = SMatrix{5, 5, Float64, 25}(A_mat)
            lambda_vec = A_static \ b_vec

            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
                for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                    vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)
                    v2 = vx * vx + vy * vy + vz * vz
                    dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                    f_M = norm_M * exp(-dist2 / (2 * vth2))
                    phi = SVector{5, Float64}(1.0, Float64(vx), Float64(vy), Float64(vz), Float64(v2))
                    corr_dot = @_fma(
                        lambda_vec[1] * phi[1] + lambda_vec[2] * phi[2] +
                            lambda_vec[3] * phi[3] + lambda_vec[4] * phi[4] + lambda_vec[5] * phi[5]
                    )
                    R_raw[β, γ, δ, α, b] -= FT(corr_dot * f_M)
                end
            end
        end
    end
    return nothing
end

function _dougherty_cell_2d!(
        cell_idx::Int,
        Nx::Int,
        R_raw::AbstractArray{FT, 6},
        f_arr::AbstractArray{FT, 6},
        coords::AbstractMatrix{<:Integer},
        neigh::AbstractMatrix{<:Integer},
        offsets::AbstractVector{Int32},
        cell_blocks::AbstractVector{Int32},
        D,
        D2,
        w,
        ξ,
        winv,
        grid::PhaseGrid2D3V{FT},
        vol_factor::FT,
        nu::FT,
        sigma::FT,
        dens_floor::FT,
        vth_floor_sq::FT,
        cond_est::Float64,
        conservative::Bool,
        p_nodes::Int
    ) where {FT}
    b_start = Int(offsets[cell_idx])
    b_end = Int(offsets[cell_idx + 1]) - 1
    b_start > b_end && return nothing

    dv = grid.dv
    dv_inv = grid.dv_inv
    s2x = FT(2) * dv_inv[1]
    s2y = FT(2) * dv_inv[2]
    s2z = FT(2) * dv_inv[3]
    s2x2 = s2x * s2x
    s2y2 = s2y * s2y
    s2z2 = s2z * s2z

    @inbounds for αy in 1:p_nodes, αx in 1:p_nodes
        n_val = zero(FT); Px = zero(FT); Py = zero(FT); Pz = zero(FT); E2 = zero(FT)
        for ptr in b_start:b_end
            b = Int(cell_blocks[ptr])
            ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
            for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)
                v2 = vx * vx + vy * vy + vz * vz
                wt = w[β] * w[γ] * w[δ] * vol_factor
                f_val = f_arr[β, γ, δ, αx, αy, b]
                wf = wt * f_val
                n_val += wf
                Px = @_fma(Px + wf * vx)
                Py = @_fma(Py + wf * vy)
                Pz = @_fma(Pz + wf * vz)
                E2 = @_fma(E2 + wf * v2)
            end
        end

        if n_val < dens_floor
            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                    R_raw[β, γ, δ, αx, αy, b] = zero(FT)
                end
            end
            continue
        end

        ux = Px / n_val
        uy = Py / n_val
        uz = Pz / n_val
        vth2 = max(vth_floor_sq, (E2 / n_val - (ux * ux + uy * uy + uz * uz)) / FT(3.0))

        for ptr in b_start:b_end
            b = Int(cell_blocks[ptr])
            ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
            nb_px, nb_mx = neigh[5, b], neigh[6, b]
            nb_py, nb_my = neigh[7, b], neigh[8, b]
            nb_pz, nb_mz = neigh[9, b], neigh[10, b]

            for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)

                s1x = zero(FT); s1y = zero(FT); s1z = zero(FT)
                s2vx = zero(FT); s2vy = zero(FT); s2vz = zero(FT)
                @_fma for m in 1:p_nodes
                    fxm = f_arr[m, γ, δ, αx, αy, b]
                    fym = f_arr[β, m, δ, αx, αy, b]
                    fzm = f_arr[β, γ, m, αx, αy, b]
                    s1x += D[β, m] * fxm
                    s1y += D[γ, m] * fym
                    s1z += D[δ, m] * fzm
                    s2vx += D2[β, m] * fxm
                    s2vy += D2[γ, m] * fym
                    s2vz += D2[δ, m] * fzm
                end

                df_dvx = s2x * s1x
                df_dvy = s2y * s1y
                df_dvz = s2z * s1z
                d2f_dvx2 = s2x2 * s2vx
                d2f_dvy2 = s2y2 * s2vy
                d2f_dvz2 = s2z2 * s2vz

                val_f = f_arr[β, γ, δ, αx, αy, b]
                div_drag = FT(3.0) * val_f + (vx - ux) * df_dvx + (vy - uy) * df_dvy + (vz - uz) * df_dvz
                lap_diff = vth2 * (d2f_dvx2 + d2f_dvy2 + d2f_dvz2)

                pen_vx = zero(FT)
                if β == p_nodes && nb_px > 0
                    jump_r = f_arr[1, γ, δ, αx, αy, nb_px] - val_f
                    pen_vx = (sigma * dv_inv[1] * vth2) * jump_r * winv[p_nodes]
                elseif β == 1 && nb_mx > 0
                    jump_l = f_arr[p_nodes, γ, δ, αx, αy, nb_mx] - val_f
                    pen_vx = (sigma * dv_inv[1] * vth2) * jump_l * winv[1]
                end

                pen_vy = zero(FT)
                if γ == p_nodes && nb_py > 0
                    jump_r = f_arr[β, 1, δ, αx, αy, nb_py] - val_f
                    pen_vy = (sigma * dv_inv[2] * vth2) * jump_r * winv[p_nodes]
                elseif γ == 1 && nb_my > 0
                    jump_l = f_arr[β, p_nodes, δ, αx, αy, nb_my] - val_f
                    pen_vy = (sigma * dv_inv[2] * vth2) * jump_l * winv[1]
                end

                pen_vz = zero(FT)
                if δ == p_nodes && nb_pz > 0
                    jump_r = f_arr[β, γ, 1, αx, αy, nb_pz] - val_f
                    pen_vz = (sigma * dv_inv[3] * vth2) * jump_r * winv[p_nodes]
                elseif δ == 1 && nb_mz > 0
                    jump_l = f_arr[β, γ, p_nodes, αx, αy, nb_mz] - val_f
                    pen_vz = (sigma * dv_inv[3] * vth2) * jump_l * winv[1]
                end

                R_raw[β, γ, δ, αx, αy, b] = nu * (div_drag + lap_diff + pen_vx + pen_vy + pen_vz)
            end
        end

        if conservative
            b1 = zero(FT); b2 = zero(FT); b3 = zero(FT); b4 = zero(FT); b5 = zero(FT)
            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
                for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                    vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)
                    v2 = vx * vx + vy * vy + vz * vz
                    wt = w[β] * w[γ] * w[δ] * vol_factor
                    r_val = R_raw[β, γ, δ, αx, αy, b]
                    wr = wt * r_val
                    b1 += wr
                    b2 = @_fma(b2 + wr * vx)
                    b3 = @_fma(b3 + wr * vy)
                    b4 = @_fma(b4 + wr * vz)
                    b5 = @_fma(b5 + wr * v2)
                end
            end

            b_vec = SVector{5, Float64}(Float64(b1), Float64(b2), Float64(b3), Float64(b4), Float64(b5))
            norm_M = n_val / ((2π * vth2)^1.5)
            A_mat = zero(MMatrix{5, 5, Float64, 25})

            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
                for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                    vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)
                    v2 = vx * vx + vy * vy + vz * vz
                    dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                    f_M = norm_M * exp(-dist2 / (2 * vth2))
                    wt = Float64(w[β] * w[γ] * w[δ] * vol_factor * f_M)
                    phi = SVector{5, Float64}(1.0, Float64(vx), Float64(vy), Float64(vz), Float64(v2))
                    for j in 1:5, i in 1:5
                        A_mat[i, j] = @_fma(A_mat[i, j] + wt * phi[i] * phi[j])
                    end
                end
            end

            for i in 1:5
                A_mat[i, i] += cond_est
            end
            A_static = SMatrix{5, 5, Float64, 25}(A_mat)
            lambda_vec = A_static \ b_vec

            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
                for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                    vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)
                    v2 = vx * vx + vy * vy + vz * vz
                    dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                    f_M = norm_M * exp(-dist2 / (2 * vth2))
                    phi = SVector{5, Float64}(1.0, Float64(vx), Float64(vy), Float64(vz), Float64(v2))
                    corr_dot = @_fma(
                        lambda_vec[1] * phi[1] + lambda_vec[2] * phi[2] +
                            lambda_vec[3] * phi[3] + lambda_vec[4] * phi[4] + lambda_vec[5] * phi[5]
                    )
                    R_raw[β, γ, δ, αx, αy, b] -= FT(corr_dot * f_M)
                end
            end
        end
    end
    return nothing
end

function _dougherty_cell_3d!(
        cell_idx::Int,
        R_raw::AbstractArray{FT, 7},
        f_arr::AbstractArray{FT, 7},
        coords::AbstractMatrix{<:Integer},
        neigh::AbstractMatrix{<:Integer},
        offsets::AbstractVector{Int32},
        cell_blocks::AbstractVector{Int32},
        D,
        D2,
        w,
        ξ,
        winv,
        grid::PhaseGrid3D3V{FT},
        vol_factor::FT,
        nu::FT,
        sigma::FT,
        dens_floor::FT,
        vth_floor_sq::FT,
        cond_est::Float64,
        conservative::Bool,
        p_nodes::Int
    ) where {FT}
    b_start = Int(offsets[cell_idx])
    b_end = Int(offsets[cell_idx + 1]) - 1
    b_start > b_end && return nothing

    dv = grid.dv
    dv_inv = grid.dv_inv
    s2x = FT(2) * dv_inv[1]
    s2y = FT(2) * dv_inv[2]
    s2z = FT(2) * dv_inv[3]
    s2x2 = s2x * s2x
    s2y2 = s2y * s2y
    s2z2 = s2z * s2z

    @inbounds for αz in 1:p_nodes, αy in 1:p_nodes, αx in 1:p_nodes
        n_val = zero(FT); Px = zero(FT); Py = zero(FT); Pz = zero(FT); E2 = zero(FT)
        for ptr in b_start:b_end
            b = Int(cell_blocks[ptr])
            ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
            for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)
                v2 = vx * vx + vy * vy + vz * vz
                wt = w[β] * w[γ] * w[δ] * vol_factor
                f_val = f_arr[β, γ, δ, αx, αy, αz, b]
                wf = wt * f_val
                n_val += wf
                Px = @_fma(Px + wf * vx)
                Py = @_fma(Py + wf * vy)
                Pz = @_fma(Pz + wf * vz)
                E2 = @_fma(E2 + wf * v2)
            end
        end

        if n_val < dens_floor
            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                    R_raw[β, γ, δ, αx, αy, αz, b] = zero(FT)
                end
            end
            continue
        end

        ux = Px / n_val
        uy = Py / n_val
        uz = Pz / n_val
        vth2 = max(vth_floor_sq, (E2 / n_val - (ux * ux + uy * uy + uz * uz)) / FT(3.0))

        for ptr in b_start:b_end
            b = Int(cell_blocks[ptr])
            ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
            nb_px, nb_mx = neigh[7, b], neigh[8, b]
            nb_py, nb_my = neigh[9, b], neigh[10, b]
            nb_pz, nb_mz = neigh[11, b], neigh[12, b]

            for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)

                s1x = zero(FT); s1y = zero(FT); s1z = zero(FT)
                s2vx = zero(FT); s2vy = zero(FT); s2vz = zero(FT)
                @_fma for m in 1:p_nodes
                    fxm = f_arr[m, γ, δ, αx, αy, αz, b]
                    fym = f_arr[β, m, δ, αx, αy, αz, b]
                    fzm = f_arr[β, γ, m, αx, αy, αz, b]
                    s1x += D[β, m] * fxm
                    s1y += D[γ, m] * fym
                    s1z += D[δ, m] * fzm
                    s2vx += D2[β, m] * fxm
                    s2vy += D2[γ, m] * fym
                    s2vz += D2[δ, m] * fzm
                end

                df_dvx = s2x * s1x
                df_dvy = s2y * s1y
                df_dvz = s2z * s1z
                d2f_dvx2 = s2x2 * s2vx
                d2f_dvy2 = s2y2 * s2vy
                d2f_dvz2 = s2z2 * s2vz

                val_f = f_arr[β, γ, δ, αx, αy, αz, b]
                div_drag = FT(3.0) * val_f + (vx - ux) * df_dvx + (vy - uy) * df_dvy + (vz - uz) * df_dvz
                lap_diff = vth2 * (d2f_dvx2 + d2f_dvy2 + d2f_dvz2)

                pen_vx = zero(FT)
                if β == p_nodes && nb_px > 0
                    jump_r = f_arr[1, γ, δ, αx, αy, αz, nb_px] - val_f
                    pen_vx = (sigma * dv_inv[1] * vth2) * jump_r * winv[p_nodes]
                elseif β == 1 && nb_mx > 0
                    jump_l = f_arr[p_nodes, γ, δ, αx, αy, αz, nb_mx] - val_f
                    pen_vx = (sigma * dv_inv[1] * vth2) * jump_l * winv[1]
                end

                pen_vy = zero(FT)
                if γ == p_nodes && nb_py > 0
                    jump_r = f_arr[β, 1, δ, αx, αy, αz, nb_py] - val_f
                    pen_vy = (sigma * dv_inv[2] * vth2) * jump_r * winv[p_nodes]
                elseif γ == 1 && nb_my > 0
                    jump_l = f_arr[β, p_nodes, δ, αx, αy, αz, nb_my] - val_f
                    pen_vy = (sigma * dv_inv[2] * vth2) * jump_l * winv[1]
                end

                pen_vz = zero(FT)
                if δ == p_nodes && nb_pz > 0
                    jump_r = f_arr[β, γ, 1, αx, αy, αz, nb_pz] - val_f
                    pen_vz = (sigma * dv_inv[3] * vth2) * jump_r * winv[p_nodes]
                elseif δ == 1 && nb_mz > 0
                    jump_l = f_arr[β, γ, p_nodes, αx, αy, αz, nb_mz] - val_f
                    pen_vz = (sigma * dv_inv[3] * vth2) * jump_l * winv[1]
                end

                R_raw[β, γ, δ, αx, αy, αz, b] = nu * (div_drag + lap_diff + pen_vx + pen_vy + pen_vz)
            end
        end

        if conservative
            b1 = zero(FT); b2 = zero(FT); b3 = zero(FT); b4 = zero(FT); b5 = zero(FT)
            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                    vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)
                    v2 = vx * vx + vy * vy + vz * vz
                    wt = w[β] * w[γ] * w[δ] * vol_factor
                    r_val = R_raw[β, γ, δ, αx, αy, αz, b]
                    wr = wt * r_val
                    b1 += wr
                    b2 = @_fma(b2 + wr * vx)
                    b3 = @_fma(b3 + wr * vy)
                    b4 = @_fma(b4 + wr * vz)
                    b5 = @_fma(b5 + wr * v2)
                end
            end

            b_vec = SVector{5, Float64}(Float64(b1), Float64(b2), Float64(b3), Float64(b4), Float64(b5))
            norm_M = n_val / ((2π * vth2)^1.5)
            A_mat = zero(MMatrix{5, 5, Float64, 25})

            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                    vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)
                    v2 = vx * vx + vy * vy + vz * vz
                    dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                    f_M = norm_M * exp(-dist2 / (2 * vth2))
                    wt = Float64(w[β] * w[γ] * w[δ] * vol_factor * f_M)
                    phi = SVector{5, Float64}(1.0, Float64(vx), Float64(vy), Float64(vz), Float64(v2))
                    for j in 1:5, i in 1:5
                        A_mat[i, j] = @_fma(A_mat[i, j] + wt * phi[i] * phi[j])
                    end
                end
            end

            for i in 1:5
                A_mat[i, i] += cond_est
            end
            A_static = SMatrix{5, 5, Float64, 25}(A_mat)
            lambda_vec = A_static \ b_vec

            for ptr in b_start:b_end
                b = Int(cell_blocks[ptr])
                ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                for δ in 1:p_nodes, γ in 1:p_nodes, β in 1:p_nodes
                    vx, vy, vz = _dougherty_vcoords(grid, ξ, ivx, ivy, ivz, β, γ, δ, FT)
                    v2 = vx * vx + vy * vy + vz * vz
                    dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                    f_M = norm_M * exp(-dist2 / (2 * vth2))
                    phi = SVector{5, Float64}(1.0, Float64(vx), Float64(vy), Float64(vz), Float64(v2))
                    corr_dot = @_fma(
                        lambda_vec[1] * phi[1] + lambda_vec[2] * phi[2] +
                            lambda_vec[3] * phi[3] + lambda_vec[4] * phi[4] + lambda_vec[5] * phi[5]
                    )
                    R_raw[β, γ, δ, αx, αy, αz, b] -= FT(corr_dot * f_M)
                end
            end
        end
    end
    return nothing
end

@kernel function _add_active_coll_kernel!(dst, @Const(src))
    idx = @index(Global)
    @inbounds dst[idx] += src[idx]
end

macro _dougherty_csr_kernels(Pv)
    Pv isa Integer || error("@_dougherty_csr_kernels requires an integer literal")
    knc = Symbol("_dougherty_csr_nc_kernel_", Pv)
    kc = Symbol("_dougherty_csr_c_kernel_", Pv)
    nv_nodes = Pv^3
    strides = Int[]
    st = prevpow(2, nv_nodes - 1)
    while st >= 1
        push!(strides, st)
        st >>= 1
    end
    red5_exprs = [
        quote
            @inbounds begin
                tid_r = β + $Pv * ((γ - 1) + $Pv * (δ - 1))
                if tid_r <= $s && tid_r + $s <= $nv_nodes
                    for col in 1:5
                        sh[tid_r, col] += sh[tid_r + $s, col]
                    end
                end
            end
            @synchronize
        end for s in strides
    ]
    red20_exprs = [
        quote
            @inbounds begin
                tid_r = β + $Pv * ((γ - 1) + $Pv * (δ - 1))
                if tid_r <= $s && tid_r + $s <= $nv_nodes
                    for col in 1:20
                        sh[tid_r, col] += sh[tid_r + $s, col]
                    end
                end
            end
            @synchronize
        end for s in strides
    ]

    pass1_block = quote
        tid = β + $Pv * ((γ - 1) + $Pv * (δ - 1))
        g = @index(Group, Linear)
        s = (g - 1) % n_sp + 1
        c = (g - 1) ÷ n_sp + 1
        b_start = Int(offsets[c])
        b_end = Int(offsets[c + 1]) - 1
        ξv = basis_v.ξ
        wv = basis_v.w
        w_vel = Float64(_sv_get(wv, β)) * Float64(_sv_get(wv, γ)) * Float64(_sv_get(wv, δ)) * vol_factor
        off_x = (Float64(_sv_get(ξv, β)) + 1.0) * 0.5
        off_y = (Float64(_sv_get(ξv, γ)) + 1.0) * 0.5
        off_z = (Float64(_sv_get(ξv, δ)) + 1.0) * 0.5

        n_loc = 0.0
        px_loc = 0.0
        py_loc = 0.0
        pz_loc = 0.0
        e2_loc = 0.0
        for ptr in b_start:b_end
            b = Int(cell_blocks[ptr])
            vx = vmin1 + dv1 * (Float64(coords[ND + 1, b] - 1) + off_x)
            vy = vmin2 + dv2 * (Float64(coords[ND + 2, b] - 1) + off_y)
            vz = vmin3 + dv3 * (Float64(coords[ND + 3, b] - 1) + off_z)
            v2 = vx * vx + vy * vy + vz * vz
            lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s - 1) + n_sp * (b - 1))))
            fv = Float64(f_arr[lin])
            wf = w_vel * fv
            n_loc += wf
            px_loc += wf * vx
            py_loc += wf * vy
            pz_loc += wf * vz
            e2_loc += wf * v2
        end
        sh[tid, 1] = n_loc
        sh[tid, 2] = px_loc
        sh[tid, 3] = py_loc
        sh[tid, 4] = pz_loc
        sh[tid, 5] = e2_loc
    end

    return esc(
        quote
            @kernel unsafe_indices = true function $(knc)(
                    R_raw, @Const(f_arr), @Const(coords), @Const(neigh),
                    @Const(offsets), @Const(cell_blocks),
                    basis_v::GLLBasis{$Pv}, D2,
                    vmin1::Float64, vmin2::Float64, vmin3::Float64,
                    dv1::Float64, dv2::Float64, dv3::Float64,
                    inv_dv1::Float64, inv_dv2::Float64, inv_dv3::Float64,
                    vol_factor::Float64, nu::Float64, sigma::Float64,
                    dens_floor::Float64, vth_floor_sq::Float64,
                    n_sp::Int, ::Val{ND}
                ) where {ND}
                β, γ, δ = @index(Local, NTuple)
                sh = @localmem Float64 ($nv_nodes, 5)

                @inbounds begin
                    $pass1_block
                end
                @synchronize

                $(red5_exprs...)

                @inbounds begin
                    FT = eltype(R_raw)
                    g2 = @index(Group, Linear)
                    s2 = (g2 - 1) % n_sp + 1
                    c2 = (g2 - 1) ÷ n_sp + 1
                    b_start2 = Int(offsets[c2])
                    b_end2 = Int(offsets[c2 + 1]) - 1
                    n_val = sh[1, 1]
                    if n_val < dens_floor
                        for ptr in b_start2:b_end2
                            b = Int(cell_blocks[ptr])
                            lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (b - 1))))
                            R_raw[lin] = zero(FT)
                        end
                    else
                        ux = sh[1, 2] / n_val
                        uy = sh[1, 3] / n_val
                        uz = sh[1, 4] / n_val
                        vth2 = max(vth_floor_sq, (sh[1, 5] / n_val - (ux * ux + uy * uy + uz * uz)) / 3.0)
                        s2x = 2.0 * inv_dv1; s2y = 2.0 * inv_dv2; s2z = 2.0 * inv_dv3
                        s2x2 = s2x * s2x; s2y2 = s2y * s2y; s2z2 = s2z * s2z
                        ξv2 = basis_v.ξ
                        winv2 = basis_v.w_inv
                        Dv = basis_v.D
                        off2_x = (Float64(_sv_get(ξv2, β)) + 1.0) * 0.5
                        off2_y = (Float64(_sv_get(ξv2, γ)) + 1.0) * 0.5
                        off2_z = (Float64(_sv_get(ξv2, δ)) + 1.0) * 0.5
                        winv_β = Float64(_sv_get(winv2, β))
                        winv_γ = Float64(_sv_get(winv2, γ))
                        winv_δ = Float64(_sv_get(winv2, δ))

                        for ptr in b_start2:b_end2
                            b = Int(cell_blocks[ptr])
                            vx = vmin1 + dv1 * (Float64(coords[ND + 1, b] - 1) + off2_x)
                            vy = vmin2 + dv2 * (Float64(coords[ND + 2, b] - 1) + off2_y)
                            vz = vmin3 + dv3 * (Float64(coords[ND + 3, b] - 1) + off2_z)

                            nb_px = Int(neigh[2 * ND + 1, b]); nb_mx = Int(neigh[2 * ND + 2, b])
                            nb_py = Int(neigh[2 * ND + 3, b]); nb_my = Int(neigh[2 * ND + 4, b])
                            nb_pz = Int(neigh[2 * ND + 5, b]); nb_mz = Int(neigh[2 * ND + 6, b])

                            s1x = 0.0; s1y = 0.0; s1z = 0.0
                            s2vx = 0.0; s2vy = 0.0; s2vz = 0.0
                            sb_off = $Pv * $Pv * $Pv * ((s2 - 1) + n_sp * (b - 1))
                            @_fma for m in 1:$Pv
                                fxm = Float64(f_arr[m + $Pv * ((γ - 1) + $Pv * (δ - 1)) + sb_off])
                                fym = Float64(f_arr[β + $Pv * ((m - 1) + $Pv * (δ - 1)) + sb_off])
                                fzm = Float64(f_arr[β + $Pv * ((γ - 1) + $Pv * (m - 1)) + sb_off])
                                s1x += Float64(_sm_get(Dv, β, m)) * fxm
                                s1y += Float64(_sm_get(Dv, γ, m)) * fym
                                s1z += Float64(_sm_get(Dv, δ, m)) * fzm
                                s2vx += Float64(_sm_get(D2, β, m)) * fxm
                                s2vy += Float64(_sm_get(D2, γ, m)) * fym
                                s2vz += Float64(_sm_get(D2, δ, m)) * fzm
                            end

                            lin = β + $Pv * ((γ - 1) + $Pv * (δ - 1)) + sb_off
                            val_f = Float64(f_arr[lin])
                            div_drag = 3.0 * val_f + (vx - ux) * (s2x * s1x) + (vy - uy) * (s2y * s1y) + (vz - uz) * (s2z * s1z)
                            lap_diff = vth2 * (s2x2 * s2vx + s2y2 * s2vy + s2z2 * s2vz)

                            pen_vx = 0.0
                            if β == $Pv && nb_px > 0
                                lnb = 1 + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (nb_px - 1))))
                                pen_vx = (sigma * inv_dv1 * vth2) * (Float64(f_arr[lnb]) - val_f) * winv_β
                            elseif β == 1 && nb_mx > 0
                                lnb = $Pv + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (nb_mx - 1))))
                                pen_vx = (sigma * inv_dv1 * vth2) * (Float64(f_arr[lnb]) - val_f) * winv_β
                            end

                            pen_vy = 0.0
                            if γ == $Pv && nb_py > 0
                                lnb = β + $Pv * (0 + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (nb_py - 1))))
                                pen_vy = (sigma * inv_dv2 * vth2) * (Float64(f_arr[lnb]) - val_f) * winv_γ
                            elseif γ == 1 && nb_my > 0
                                lnb = β + $Pv * (($Pv - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (nb_my - 1))))
                                pen_vy = (sigma * inv_dv2 * vth2) * (Float64(f_arr[lnb]) - val_f) * winv_γ
                            end

                            pen_vz = 0.0
                            if δ == $Pv && nb_pz > 0
                                lnb = β + $Pv * ((γ - 1) + $Pv * (0 + $Pv * ((s2 - 1) + n_sp * (nb_pz - 1))))
                                pen_vz = (sigma * inv_dv3 * vth2) * (Float64(f_arr[lnb]) - val_f) * winv_δ
                            elseif δ == 1 && nb_mz > 0
                                lnb = β + $Pv * ((γ - 1) + $Pv * (($Pv - 1) + $Pv * ((s2 - 1) + n_sp * (nb_mz - 1))))
                                pen_vz = (sigma * inv_dv3 * vth2) * (Float64(f_arr[lnb]) - val_f) * winv_δ
                            end

                            R_raw[lin] = FT(nu * (div_drag + lap_diff + pen_vx + pen_vy + pen_vz))
                        end
                    end
                end
            end

            @kernel unsafe_indices = true function $(kc)(
                    R_raw, @Const(f_arr), @Const(coords), @Const(neigh),
                    @Const(offsets), @Const(cell_blocks),
                    basis_v::GLLBasis{$Pv}, D2,
                    vmin1::Float64, vmin2::Float64, vmin3::Float64,
                    dv1::Float64, dv2::Float64, dv3::Float64,
                    inv_dv1::Float64, inv_dv2::Float64, inv_dv3::Float64,
                    vol_factor::Float64, nu::Float64, sigma::Float64,
                    dens_floor::Float64, vth_floor_sq::Float64, cond_est::Float64,
                    n_sp::Int, ::Val{ND}
                ) where {ND}
                β, γ, δ = @index(Local, NTuple)
                sh = @localmem Float64 ($nv_nodes, 20)
                mom = @localmem Float64 5

                @inbounds begin
                    $pass1_block
                end
                @synchronize

                $(red5_exprs...)

                @inbounds begin
                    tid_m = β + $Pv * ((γ - 1) + $Pv * (δ - 1))
                    if tid_m == 1
                        nv = sh[1, 1]
                        mom[1] = nv
                        if nv >= dens_floor
                            uxm = sh[1, 2] / nv
                            uym = sh[1, 3] / nv
                            uzm = sh[1, 4] / nv
                            mom[2] = uxm
                            mom[3] = uym
                            mom[4] = uzm
                            mom[5] = max(vth_floor_sq, (sh[1, 5] / nv - (uxm * uxm + uym * uym + uzm * uzm)) / 3.0)
                        else
                            mom[2] = 0.0; mom[3] = 0.0; mom[4] = 0.0; mom[5] = vth_floor_sq
                        end
                    end
                end
                @synchronize

                @inbounds begin
                    FT = eltype(R_raw)
                    tid2 = β + $Pv * ((γ - 1) + $Pv * (δ - 1))
                    g2 = @index(Group, Linear)
                    s2 = (g2 - 1) % n_sp + 1
                    c2 = (g2 - 1) ÷ n_sp + 1
                    b_start2 = Int(offsets[c2])
                    b_end2 = Int(offsets[c2 + 1]) - 1
                    n_val = mom[1]
                    b1 = 0.0; b2 = 0.0; b3 = 0.0; b4 = 0.0; b5 = 0.0
                    a11 = 0.0; a12 = 0.0; a13 = 0.0; a14 = 0.0; a15 = 0.0
                    a22 = 0.0; a23 = 0.0; a24 = 0.0; a25 = 0.0
                    a33 = 0.0; a34 = 0.0; a35 = 0.0
                    a44 = 0.0; a45 = 0.0; a55 = 0.0

                    if n_val < dens_floor
                        for ptr in b_start2:b_end2
                            b = Int(cell_blocks[ptr])
                            lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (b - 1))))
                            R_raw[lin] = zero(FT)
                        end
                    else
                        ux = mom[2]; uy = mom[3]; uz = mom[4]; vth2 = mom[5]
                        s2x = 2.0 * inv_dv1; s2y = 2.0 * inv_dv2; s2z = 2.0 * inv_dv3
                        s2x2 = s2x * s2x; s2y2 = s2y * s2y; s2z2 = s2z * s2z
                        ξv2 = basis_v.ξ; wv2 = basis_v.w; winv2 = basis_v.w_inv; Dv = basis_v.D
                        w_vel = Float64(_sv_get(wv2, β)) * Float64(_sv_get(wv2, γ)) * Float64(_sv_get(wv2, δ)) * vol_factor
                        off2_x = (Float64(_sv_get(ξv2, β)) + 1.0) * 0.5
                        off2_y = (Float64(_sv_get(ξv2, γ)) + 1.0) * 0.5
                        off2_z = (Float64(_sv_get(ξv2, δ)) + 1.0) * 0.5
                        winv_β = Float64(_sv_get(winv2, β))
                        winv_γ = Float64(_sv_get(winv2, γ))
                        winv_δ = Float64(_sv_get(winv2, δ))
                        norm_M = n_val / ((2.0 * Float64(π) * vth2)^1.5)
                        inv_2vth2 = 0.5 / vth2

                        for ptr in b_start2:b_end2
                            b = Int(cell_blocks[ptr])
                            vx = vmin1 + dv1 * (Float64(coords[ND + 1, b] - 1) + off2_x)
                            vy = vmin2 + dv2 * (Float64(coords[ND + 2, b] - 1) + off2_y)
                            vz = vmin3 + dv3 * (Float64(coords[ND + 3, b] - 1) + off2_z)
                            v2 = vx * vx + vy * vy + vz * vz

                            nb_px = Int(neigh[2 * ND + 1, b]); nb_mx = Int(neigh[2 * ND + 2, b])
                            nb_py = Int(neigh[2 * ND + 3, b]); nb_my = Int(neigh[2 * ND + 4, b])
                            nb_pz = Int(neigh[2 * ND + 5, b]); nb_mz = Int(neigh[2 * ND + 6, b])

                            s1x = 0.0; s1y = 0.0; s1z = 0.0
                            s2vx = 0.0; s2vy = 0.0; s2vz = 0.0
                            sb_off = $Pv * $Pv * $Pv * ((s2 - 1) + n_sp * (b - 1))
                            @_fma for m in 1:$Pv
                                fxm = Float64(f_arr[m + $Pv * ((γ - 1) + $Pv * (δ - 1)) + sb_off])
                                fym = Float64(f_arr[β + $Pv * ((m - 1) + $Pv * (δ - 1)) + sb_off])
                                fzm = Float64(f_arr[β + $Pv * ((γ - 1) + $Pv * (m - 1)) + sb_off])
                                s1x += Float64(_sm_get(Dv, β, m)) * fxm
                                s1y += Float64(_sm_get(Dv, γ, m)) * fym
                                s1z += Float64(_sm_get(Dv, δ, m)) * fzm
                                s2vx += Float64(_sm_get(D2, β, m)) * fxm
                                s2vy += Float64(_sm_get(D2, γ, m)) * fym
                                s2vz += Float64(_sm_get(D2, δ, m)) * fzm
                            end

                            lin = β + $Pv * ((γ - 1) + $Pv * (δ - 1)) + sb_off
                            val_f = Float64(f_arr[lin])
                            div_drag = 3.0 * val_f + (vx - ux) * (s2x * s1x) + (vy - uy) * (s2y * s1y) + (vz - uz) * (s2z * s1z)
                            lap_diff = vth2 * (s2x2 * s2vx + s2y2 * s2vy + s2z2 * s2vz)

                            pen_vx = 0.0
                            if β == $Pv && nb_px > 0
                                lnb = 1 + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (nb_px - 1))))
                                pen_vx = (sigma * inv_dv1 * vth2) * (Float64(f_arr[lnb]) - val_f) * winv_β
                            elseif β == 1 && nb_mx > 0
                                lnb = $Pv + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (nb_mx - 1))))
                                pen_vx = (sigma * inv_dv1 * vth2) * (Float64(f_arr[lnb]) - val_f) * winv_β
                            end

                            pen_vy = 0.0
                            if γ == $Pv && nb_py > 0
                                lnb = β + $Pv * (0 + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (nb_py - 1))))
                                pen_vy = (sigma * inv_dv2 * vth2) * (Float64(f_arr[lnb]) - val_f) * winv_γ
                            elseif γ == 1 && nb_my > 0
                                lnb = β + $Pv * (($Pv - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp * (nb_my - 1))))
                                pen_vy = (sigma * inv_dv2 * vth2) * (Float64(f_arr[lnb]) - val_f) * winv_γ
                            end

                            pen_vz = 0.0
                            if δ == $Pv && nb_pz > 0
                                lnb = β + $Pv * ((γ - 1) + $Pv * (0 + $Pv * ((s2 - 1) + n_sp * (nb_pz - 1))))
                                pen_vz = (sigma * inv_dv3 * vth2) * (Float64(f_arr[lnb]) - val_f) * winv_δ
                            elseif δ == 1 && nb_mz > 0
                                lnb = β + $Pv * ((γ - 1) + $Pv * (($Pv - 1) + $Pv * ((s2 - 1) + n_sp * (nb_mz - 1))))
                                pen_vz = (sigma * inv_dv3 * vth2) * (Float64(f_arr[lnb]) - val_f) * winv_δ
                            end

                            r_val = FT(nu * (div_drag + lap_diff + pen_vx + pen_vy + pen_vz))
                            R_raw[lin] = r_val
                            wr = w_vel * Float64(r_val)
                            b1 += wr; b2 += wr * vx; b3 += wr * vy; b4 += wr * vz; b5 += wr * v2

                            dist2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
                            wtf = w_vel * (norm_M * exp(-dist2 * inv_2vth2))
                            a11 += wtf; a12 += wtf * vx; a13 += wtf * vy; a14 += wtf * vz; a15 += wtf * v2
                            a22 += wtf * vx * vx; a23 += wtf * vx * vy; a24 += wtf * vx * vz; a25 += wtf * vx * v2
                            a33 += wtf * vy * vy; a34 += wtf * vy * vz; a35 += wtf * vy * v2
                            a44 += wtf * vz * vz; a45 += wtf * vz * v2; a55 += wtf * v2 * v2
                        end
                    end

                    sh[tid2, 1] = b1; sh[tid2, 2] = b2; sh[tid2, 3] = b3; sh[tid2, 4] = b4; sh[tid2, 5] = b5
                    sh[tid2, 6] = a11; sh[tid2, 7] = a12; sh[tid2, 8] = a13; sh[tid2, 9] = a14; sh[tid2, 10] = a15
                    sh[tid2, 11] = a22; sh[tid2, 12] = a23; sh[tid2, 13] = a24; sh[tid2, 14] = a25
                    sh[tid2, 15] = a33; sh[tid2, 16] = a34; sh[tid2, 17] = a35
                    sh[tid2, 18] = a44; sh[tid2, 19] = a45; sh[tid2, 20] = a55
                end
                @synchronize

                $(red20_exprs...)

                @inbounds begin
                    FT3 = eltype(R_raw)
                    g3 = @index(Group, Linear)
                    s3 = (g3 - 1) % n_sp + 1
                    c3 = (g3 - 1) ÷ n_sp + 1
                    b_start3 = Int(offsets[c3])
                    b_end3 = Int(offsets[c3 + 1]) - 1
                    n_val3 = mom[1]
                    if n_val3 >= dens_floor
                        ux3 = mom[2]; uy3 = mom[3]; uz3 = mom[4]; vth2_3 = mom[5]
                        b_vec = SVector{5, Float64}(sh[1, 1], sh[1, 2], sh[1, 3], sh[1, 4], sh[1, 5])
                        s11 = sh[1, 6] + cond_est; s12 = sh[1, 7]; s13 = sh[1, 8]; s14 = sh[1, 9]; s15 = sh[1, 10]
                        s22 = sh[1, 11] + cond_est; s23 = sh[1, 12]; s24 = sh[1, 13]; s25 = sh[1, 14]
                        s33 = sh[1, 15] + cond_est; s34 = sh[1, 16]; s35 = sh[1, 17]
                        s44 = sh[1, 18] + cond_est; s45 = sh[1, 19]; s55 = sh[1, 20] + cond_est
                        A_static = SMatrix{5, 5, Float64, 25}(
                            s11, s12, s13, s14, s15,
                            s12, s22, s23, s24, s25,
                            s13, s23, s33, s34, s35,
                            s14, s24, s34, s44, s45,
                            s15, s25, s35, s45, s55
                        )
                        lambda_vec = A_static \ b_vec
                        ξv3 = basis_v.ξ
                        off3_x = (Float64(_sv_get(ξv3, β)) + 1.0) * 0.5
                        off3_y = (Float64(_sv_get(ξv3, γ)) + 1.0) * 0.5
                        off3_z = (Float64(_sv_get(ξv3, δ)) + 1.0) * 0.5
                        norm_M3 = n_val3 / ((2.0 * Float64(π) * vth2_3)^1.5)
                        inv_2vth2_3 = 0.5 / vth2_3

                        for ptr in b_start3:b_end3
                            b = Int(cell_blocks[ptr])
                            vx = vmin1 + dv1 * (Float64(coords[ND + 1, b] - 1) + off3_x)
                            vy = vmin2 + dv2 * (Float64(coords[ND + 2, b] - 1) + off3_y)
                            vz = vmin3 + dv3 * (Float64(coords[ND + 3, b] - 1) + off3_z)
                            v2 = vx * vx + vy * vy + vz * vz
                            dist2 = (vx - ux3)^2 + (vy - uy3)^2 + (vz - uz3)^2
                            f_M = norm_M3 * exp(-dist2 * inv_2vth2_3)
                            corr_dot = @_fma(
                                lambda_vec[1] + lambda_vec[2] * vx +
                                    lambda_vec[3] * vy + lambda_vec[4] * vz + lambda_vec[5] * v2
                            )
                            lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s3 - 1) + n_sp * (b - 1))))
                            R_raw[lin] -= FT3(corr_dot * f_M)
                        end
                    end
                end
            end
        end
    )
end

@_dougherty_csr_kernels 2
@_dougherty_csr_kernels 3
@_dougherty_csr_kernels 4
@_dougherty_csr_kernels 5

function _compute_dougherty_device!(
        rhs::AbstractArray{FT},
        pool,
        basis::GLLBasis,
        grid,
        n_act::Int,
        op::DoughertyCollisionOperator,
        accumulate::Bool,
        ::Val{ND}
    ) where {FT, ND}
    be = get_backend(pool.f)
    Pv = size(pool.f, 1)
    Px = size(pool.f, 4)
    n_sp = Px^ND
    basis_v = Pv == length(basis.ξ) ? basis : gll_basis(Val(Pv), FT)
    D2 = basis_v.D * basis_v.D

    ncells, _ = device_block_extents(pool, n_act, Val(ND))
    n_cells = prod(ncells)
    if n_cells == 0
        if !accumulate
            fill!(rhs, zero(FT))
        end
        return nothing
    end
    offsets_d, blocks_d, _ = device_spatial_csr(pool, n_act, ncells)

    vmin1, vmin2, vmin3 = Float64(grid.vmin[1]), Float64(grid.vmin[2]), Float64(grid.vmin[3])
    dv1, dv2, dv3 = Float64(grid.dv[1]), Float64(grid.dv[2]), Float64(grid.dv[3])
    inv_dv1, inv_dv2, inv_dv3 = Float64(grid.dv_inv[1]), Float64(grid.dv_inv[2]), Float64(grid.dv_inv[3])
    vol_factor = (dv1 * dv2 * dv3) * 0.125
    nu = Float64(op.nu)
    sigma = Float64(op.sigma)
    dens_floor = Float64(op.floor)
    vth_floor_sq = Float64(op.vth_floor)^2
    cond_est = Float64(op.vth_floor) * 1.0e-12

    direct_write = !accumulate && rhs !== pool.f
    R_raw = direct_write ? rhs : similar(rhs)

    if op.conservative
        kern_c = Pv == 2 ? _dougherty_csr_c_kernel_2 :
            Pv == 3 ? _dougherty_csr_c_kernel_3 :
            Pv == 4 ? _dougherty_csr_c_kernel_4 : _dougherty_csr_c_kernel_5
        kern_c(be, (Pv, Pv, Pv))(
            R_raw, pool.f, pool.block_coords, pool.neighbors, offsets_d, blocks_d,
            basis_v, D2,
            vmin1, vmin2, vmin3, dv1, dv2, dv3, inv_dv1, inv_dv2, inv_dv3,
            vol_factor, nu, sigma, dens_floor, vth_floor_sq, cond_est, n_sp, Val(ND);
            ndrange = (Pv * n_sp, Pv, Pv * n_cells)
        )
    else
        kern_nc = Pv == 2 ? _dougherty_csr_nc_kernel_2 :
            Pv == 3 ? _dougherty_csr_nc_kernel_3 :
            Pv == 4 ? _dougherty_csr_nc_kernel_4 : _dougherty_csr_nc_kernel_5
        kern_nc(be, (Pv, Pv, Pv))(
            R_raw, pool.f, pool.block_coords, pool.neighbors, offsets_d, blocks_d,
            basis_v, D2,
            vmin1, vmin2, vmin3, dv1, dv2, dv3, inv_dv1, inv_dv2, inv_dv3,
            vol_factor, nu, sigma, dens_floor, vth_floor_sq, n_sp, Val(ND);
            ndrange = (Pv * n_sp, Pv, Pv * n_cells)
        )
    end
    _sync_cpu_ka!(be)

    if !direct_write
        stride = length(rhs) ÷ size(rhs, ndims(rhs))
        n_tot = stride * n_act
        if accumulate
            _add_active_coll_kernel!(be)(rhs, R_raw; ndrange = n_tot)
            _sync_cpu_ka!(be)
        else
            copyto!(rhs, 1, R_raw, 1, n_tot)
        end
    end
    return nothing
end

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
    if !_use_native_cpu(pool.f, rhs)
        return _dispatch_device_or_ka_cpu(
            _compute_dougherty_device!, (pool.f, rhs),
            rhs, pool, basis, grid, n_act, op, accumulate, Val(1)
        )
    end

    f_arr = _host_array(pool.f)
    coords = _host_array(pool.block_coords)
    neigh = _host_array(pool.neighbors)

    w = basis.w
    ξ = basis.ξ
    D = basis.D
    D2 = D * D
    winv = basis.w_inv
    p_nodes = size(f_arr, 1)

    dv = grid.dv
    vol_factor = (dv[1] * dv[2] * dv[3]) * FT(0.125)

    Nx = _max_coord_in_row(coords, n_act, 1)
    nu = FT(op.nu)
    sigma = FT(op.sigma)
    dens_floor = FT(op.floor)
    vth_floor_sq = FT(op.vth_floor)^2
    cond_est = op.vth_floor * 1.0e-12
    conservative = op.conservative

    direct_write = !accumulate && rhs isa Array && rhs !== f_arr
    if work === nothing
        offsets, cell_blocks = collision_cell_map!(
            Vector{Int32}(undef, Nx + 1), Vector{Int32}(undef, n_act), coords, n_act, (Nx,)
        )
        R_raw = direct_write ? rhs : zeros(FT, size(f_arr, 1), size(f_arr, 2), size(f_arr, 3), size(f_arr, 4), n_act)
    else
        offsets, cell_blocks = collision_cell_map!(work, coords, n_act, (Nx,))
        R_raw = direct_write ? rhs : collision_rhs_buffer!(work, pool, n_act)
    end

    @_cpu_batch for ix in 1:Nx
        _dougherty_cell_1d!(
            ix, R_raw, f_arr, coords, neigh, offsets, cell_blocks,
            D, D2, w, ξ, winv, grid, vol_factor, nu, sigma,
            dens_floor, vth_floor_sq, cond_est, conservative, p_nodes
        )
    end

    direct_write || _apply_collision_rhs!(rhs, R_raw, n_act, accumulate)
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
    if !_use_native_cpu(pool.f, rhs)
        return _dispatch_device_or_ka_cpu(
            _compute_dougherty_device!, (pool.f, rhs),
            rhs, pool, basis, grid, n_act, op, accumulate, Val(2)
        )
    end

    f_arr = _host_array(pool.f)
    coords = _host_array(pool.block_coords)
    neigh = _host_array(pool.neighbors)

    w = basis.w
    ξ = basis.ξ
    D = basis.D
    D2 = D * D
    winv = basis.w_inv
    p_nodes = size(f_arr, 1)

    dv = grid.dv
    vol_factor = (dv[1] * dv[2] * dv[3]) * FT(0.125)

    Nx = _max_coord_in_row(coords, n_act, 1)
    Ny = _max_coord_in_row(coords, n_act, 2)
    n_cells = Nx * Ny
    nu = FT(op.nu)
    sigma = FT(op.sigma)
    dens_floor = FT(op.floor)
    vth_floor_sq = FT(op.vth_floor)^2
    cond_est = op.vth_floor * 1.0e-12
    conservative = op.conservative

    direct_write = !accumulate && rhs isa Array && rhs !== f_arr
    if work === nothing
        offsets, cell_blocks = collision_cell_map!(
            Vector{Int32}(undef, n_cells + 1), Vector{Int32}(undef, n_act), coords, n_act, (Nx, Ny)
        )
        R_raw = direct_write ? rhs : zeros(FT, size(f_arr, 1), size(f_arr, 2), size(f_arr, 3), size(f_arr, 4), size(f_arr, 5), n_act)
    else
        offsets, cell_blocks = collision_cell_map!(work, coords, n_act, (Nx, Ny))
        R_raw = direct_write ? rhs : collision_rhs_buffer!(work, pool, n_act)
    end

    @_cpu_batch for cell_idx in 1:n_cells
        _dougherty_cell_2d!(
            cell_idx, Nx, R_raw, f_arr, coords, neigh, offsets, cell_blocks,
            D, D2, w, ξ, winv, grid, vol_factor, nu, sigma,
            dens_floor, vth_floor_sq, cond_est, conservative, p_nodes
        )
    end

    direct_write || _apply_collision_rhs!(rhs, R_raw, n_act, accumulate)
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
    if !_use_native_cpu(pool.f, rhs)
        return _dispatch_device_or_ka_cpu(
            _compute_dougherty_device!, (pool.f, rhs),
            rhs, pool, basis, grid, n_act, op, accumulate, Val(3)
        )
    end

    f_arr = _host_array(pool.f)
    coords = _host_array(pool.block_coords)
    neigh = _host_array(pool.neighbors)

    w = basis.w
    ξ = basis.ξ
    D = basis.D
    D2 = D * D
    winv = basis.w_inv
    p_nodes = size(f_arr, 1)

    dv = grid.dv
    vol_factor = (dv[1] * dv[2] * dv[3]) * FT(0.125)

    Nx = _max_coord_in_row(coords, n_act, 1)
    Ny = _max_coord_in_row(coords, n_act, 2)
    Nz = _max_coord_in_row(coords, n_act, 3)
    n_cells = Nx * Ny * Nz
    nu = FT(op.nu)
    sigma = FT(op.sigma)
    dens_floor = FT(op.floor)
    vth_floor_sq = FT(op.vth_floor)^2
    cond_est = op.vth_floor * 1.0e-12
    conservative = op.conservative

    direct_write = !accumulate && rhs isa Array && rhs !== f_arr
    if work === nothing
        offsets, cell_blocks = collision_cell_map!(
            Vector{Int32}(undef, n_cells + 1), Vector{Int32}(undef, n_act), coords, n_act, (Nx, Ny, Nz)
        )
        R_raw = direct_write ? rhs : zeros(
                FT, size(f_arr, 1), size(f_arr, 2), size(f_arr, 3),
                size(f_arr, 4), size(f_arr, 5), size(f_arr, 6), n_act
            )
    else
        offsets, cell_blocks = collision_cell_map!(work, coords, n_act, (Nx, Ny, Nz))
        R_raw = direct_write ? rhs : collision_rhs_buffer!(work, pool, n_act)
    end

    @_cpu_batch for cell_idx in 1:n_cells
        _dougherty_cell_3d!(
            cell_idx, R_raw, f_arr, coords, neigh, offsets, cell_blocks,
            D, D2, w, ξ, winv, grid, vol_factor, nu, sigma,
            dens_floor, vth_floor_sq, cond_est, conservative, p_nodes
        )
    end

    direct_write || _apply_collision_rhs!(rhs, R_raw, n_act, accumulate)
    return nothing
end

# ==============================================================================
# 4. Pure Collision Steppers (SSP-RK2)
# ==============================================================================

@inline function _dougherty_stage_k(pool, work::Union{Nothing, StepWorkspace})
    if length(pool.rhs) == length(pool.f)
        return pool.rhs
    elseif work === nothing
        return similar(pool.f)
    else
        return collision_stage_buffer!(work, pool)
    end
end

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
    n_act = _n_active(mgr)
    sub_dt = FT(dt) / FT(n_sub)
    f_orig = pool.f0
    k = _dougherty_stage_k(pool, work)
    for _ in 1:n_sub
        compute_dougherty_collisions!(k, pool, basis, grid, mgr; op = op, accumulate = false, work = work)
        _copy_active_coll!(f_orig, pool.f, n_act)
        _axpy_active_coll!(pool.f, k, sub_dt, n_act)
        compute_dougherty_collisions!(k, pool, basis, grid, mgr; op = op, accumulate = false, work = work)
        _rk2_comb_active_coll!(pool.f, f_orig, k, sub_dt, n_act)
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
    n_act = _n_active(mgr)
    sub_dt = FT(dt) / FT(n_sub)
    f_orig = pool.f0
    k = _dougherty_stage_k(pool, work)
    for _ in 1:n_sub
        compute_dougherty_collisions!(k, pool, basis, grid, mgr; op = op, accumulate = false, work = work)
        _copy_active_coll!(f_orig, pool.f, n_act)
        _axpy_active_coll!(pool.f, k, sub_dt, n_act)
        compute_dougherty_collisions!(k, pool, basis, grid, mgr; op = op, accumulate = false, work = work)
        _rk2_comb_active_coll!(pool.f, f_orig, k, sub_dt, n_act)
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
    n_act = _n_active(mgr)
    sub_dt = FT(dt) / FT(n_sub)
    f_orig = pool.f0
    k = _dougherty_stage_k(pool, work)
    for _ in 1:n_sub
        compute_dougherty_collisions!(k, pool, basis, grid, mgr; op = op, accumulate = false, work = work)
        _copy_active_coll!(f_orig, pool.f, n_act)
        _axpy_active_coll!(pool.f, k, sub_dt, n_act)
        compute_dougherty_collisions!(k, pool, basis, grid, mgr; op = op, accumulate = false, work = work)
        _rk2_comb_active_coll!(pool.f, f_orig, k, sub_dt, n_act)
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
    FT = float(
        promote_type(
            typeof(lnΛ), typeof(nu_scale), typeof(v_cutoff),
            typeof(floor), typeof(vth_floor), typeof(sigma)
        )
    )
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
    rhs::Vector{A}        # reused across SSP-RK2 stages; aliases pool.rhs when available
    f0::Vector{A}         # aliases pool.f0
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
    rhs_bufs = A[length(pools[s].rhs) == length(pools[s].f) ? pools[s].rhs : similar(pools[s].f) for s in 1:S]
    f0_bufs = A[pools[s].f0 for s in 1:S]
    return CoulombWorkspace{FT, A, R, H}(
        blocks,
        zeros(FT, S), zeros(FT, S), fill(false, S),
        zeros(FT, S), zeros(FT, 3, S), zeros(FT, S),
        zeros(FT, S), zeros(FT, 3, S), zeros(FT, S), zeros(FT, S),
        zeros(FT, 4, 4),
        H[host_buf() for _ in 1:S], H[host_buf() for _ in 1:S],
        rhs_bufs, f0_bufs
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
        basis::GLLBasis{P},
        grid;
        op::CoulombCollisionOperator = CoulombCollisionOperator(),
        accumulate::Bool = false,
        ws::Union{Nothing, CoulombWorkspace} = nothing
    ) where {P}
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
        size(pools[s].f) == fsz || throw(
            ArgumentError(
                "all species must share one phase-space block layout; species 1 is $(fsz), " *
                    "species $s is $(size(pools[s].f))"
            )
        )
    end

    if !accumulate
        for r in rhs
            fill!(r, zero(FT))
        end
    end
    (S < 2 || op.nu_scale <= 0 || op.lnΛ <= 0) && return nothing

    work = ws === nothing ? create_coulomb_workspace(state) : ws
    coords = _host_array(pools[1].block_coords)
    neigh = _host_array(pools[1].neighbors)

    # Host staging.  The operator below is a host loop (per-node 4×4 Gram solves of the
    # conservative projection).  Host arrays are used in place; device arrays are copied
    # into the workspace's persistent host buffers and the result copied back.  The
    # operator is field-sized work applied once per collision substep, so the transfer
    # is small next to a Vlasov stage.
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

    if R == 1
        _compute_coulomb_nd!(Val(1), f_all, rhs_host, work, coords, neigh, basis, grid, op, S, FT)
    elseif R == 2
        _compute_coulomb_nd!(Val(2), f_all, rhs_host, work, coords, neigh, basis, grid, op, S, FT)
    elseif R == 3
        _compute_coulomb_nd!(Val(3), f_all, rhs_host, work, coords, neigh, basis, grid, op, S, FT)
    else
        throw(ArgumentError("unsupported phase-space rank $(R); expected 1D, 2D or 3D"))
    end

    for s in 1:S
        rhs_host[s] === rhs[s] || copyto!(rhs[s], rhs_host[s])
    end
    return nothing
end

function _compute_coulomb_nd!(
        ::Val{R},
        f_all,
        rhs_host,
        work::CoulombWorkspace,
        coords,
        neigh,
        basis::GLLBasis{P},
        grid,
        op::CoulombCollisionOperator,
        S::Int,
        ::Type{FT}
    ) where {R, P, FT}
    f1 = f_all[1]
    Z = work.charge
    mass = work.mass
    active = work.active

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
    spatial_dims = ntuple(d -> size(f1, 3 + d), Val(R))
    half = FT(0.5)

    @inbounds for cell in CartesianIndices(work.blocks)
        blist = work.blocks[cell]
        isempty(blist) && continue

        for nod in CartesianIndices(spatial_dims)
            nidx = Tuple(nod)

            # ---------------- 1. moments per species at this node ----------------
            for s in 1:S
                ns = zero(FT); px = zero(FT); py = zero(FT); pz = zero(FT); e2 = zero(FT)
                if active[s]
                    fs = f_all[s]
                    for b in blist
                        ivx = coords[vrow, b]; ivy = coords[vrow + 1, b]; ivz = coords[vrow + 2, b]
                        for δ in 1:P, γ in 1:P, β in 1:P
                            vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                            vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                            vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                            wt = w[β] * w[γ] * w[δ] * vol
                            fv = fs[β, γ, δ, nidx..., b]
                            ns = @_fma(ns + wt * fv)
                            wtfv = wt * fv
                            px = @_fma(px + wtfv * vx)
                            py = @_fma(py + wtfv * vy)
                            pz = @_fma(pz + wtfv * vz)
                            v2 = @_fma(vx * vx + @_fma(vy * vy + vz * vz))
                            e2 = @_fma(e2 + wtfv * v2)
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

                    vxs = ntuple(m -> vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[m] + one(FT)) * half), Val(P))
                    vys = ntuple(m -> vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[m] + one(FT)) * half), Val(P))
                    vzs = ntuple(m -> vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[m] + one(FT)) * half), Val(P))

                    for δ in 1:P, γ in 1:P, β in 1:P
                        val = fα[β, γ, δ, nidx..., b]
                        fx = ntuple(k -> fα[k, γ, δ, nidx..., b], Val(P))
                        fy = ntuple(k -> fα[β, k, δ, nidx..., b], Val(P))
                        fz = ntuple(k -> fα[β, γ, k, nidx..., b], Val(P))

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

                            sx = zero(FT); sy = zero(FT); sz = zero(FT)
                            FxR = zero(FT); FxL = zero(FT); νxR = zero(FT); νxL = zero(FT)
                            FyR = zero(FT); FyL = zero(FT); νyR = zero(FT); νyL = zero(FT)
                            FzR = zero(FT); FzL = zero(FT); νzR = zero(FT); νzL = zero(FT)
                            for m in 1:P
                                dfx_raw = D[m, 1] * fx[1]
                                for k in 2:P
                                    dfx_raw = @_fma(dfx_raw + D[m, k] * fx[k])
                                end
                                dfm = dscale[1] * dfx_raw
                                cxm = vxs[m] - uβx
                                s2 = max(cxm * cxm + cy * cy + cz * cz, vcut2) + θβ
                                νm = nu0 / (s2 * sqrt(s2))
                                Fm = νm * (cxm * fx[m] + diff * dfm)
                                sx = @_fma(sx + Dw[β, m] * Fm)
                                if m == P
                                    FxR = Fm; νxR = νm
                                elseif m == 1
                                    FxL = Fm; νxL = νm
                                end

                                dfy_raw = D[m, 1] * fy[1]
                                for k in 2:P
                                    dfy_raw = @_fma(dfy_raw + D[m, k] * fy[k])
                                end
                                dfm = dscale[2] * dfy_raw
                                cym = vys[m] - uβy
                                s2 = max(cx * cx + cym * cym + cz * cz, vcut2) + θβ
                                νm = nu0 / (s2 * sqrt(s2))
                                Fm = νm * (cym * fy[m] + diff * dfm)
                                sy = @_fma(sy + Dw[γ, m] * Fm)
                                if m == P
                                    FyR = Fm; νyR = νm
                                elseif m == 1
                                    FyL = Fm; νyL = νm
                                end

                                dfz_raw = D[m, 1] * fz[1]
                                for k in 2:P
                                    dfz_raw = @_fma(dfz_raw + D[m, k] * fz[k])
                                end
                                dfm = dscale[3] * dfz_raw
                                czm = vzs[m] - uβz
                                s2 = max(cx * cx + cy * cy + czm * czm, vcut2) + θβ
                                νm = nu0 / (s2 * sqrt(s2))
                                Fm = νm * (czm * fz[m] + diff * dfm)
                                sz = @_fma(sz + Dw[δ, m] * Fm)
                                if m == P
                                    FzR = Fm; νzR = νm
                                elseif m == 1
                                    FzL = Fm; νzL = νm
                                end
                            end

                            acc += dscale[1] * sx + dscale[2] * sy + dscale[3] * sz

                            # Face fluxes; a missing neighbour means the velocity-space
                            # boundary, where the no-flux condition F̂ = 0 is imposed.
                            if β == P && nbp > 0
                                fnb = fα[1, γ, δ, nidx..., nbp]
                                dfnb_raw = D[1, 1] * fnb
                                for k in 2:P
                                    dfnb_raw = @_fma(dfnb_raw + D[1, k] * fα[k, γ, δ, nidx..., nbp])
                                end
                                dfnb = dscale[1] * dfnb_raw
                                Fhat = half * (FxR + νxR * (cx * fnb + diff * dfnb)) -
                                    sigma * νxR * diff * dv_inv[1] * (fnb - val)
                                acc += dscale[1] * Fhat * w_inv[P]
                            elseif β == 1 && nbm > 0
                                fnb = fα[P, γ, δ, nidx..., nbm]
                                dfnb_raw = D[P, 1] * fα[1, γ, δ, nidx..., nbm]
                                for k in 2:P
                                    dfnb_raw = @_fma(dfnb_raw + D[P, k] * fα[k, γ, δ, nidx..., nbm])
                                end
                                dfnb = dscale[1] * dfnb_raw
                                Fhat = half * (FxL + νxL * (cx * fnb + diff * dfnb)) -
                                    sigma * νxL * diff * dv_inv[1] * (fnb - val)
                                acc -= dscale[1] * Fhat * w_inv[1]
                            end

                            if γ == P && nbp_y > 0
                                fnb = fα[β, 1, δ, nidx..., nbp_y]
                                dfnb_raw = D[1, 1] * fnb
                                for k in 2:P
                                    dfnb_raw = @_fma(dfnb_raw + D[1, k] * fα[β, k, δ, nidx..., nbp_y])
                                end
                                dfnb = dscale[2] * dfnb_raw
                                Fhat = half * (FyR + νyR * (cy * fnb + diff * dfnb)) -
                                    sigma * νyR * diff * dv_inv[2] * (fnb - val)
                                acc += dscale[2] * Fhat * w_inv[P]
                            elseif γ == 1 && nbm_y > 0
                                fnb = fα[β, P, δ, nidx..., nbm_y]
                                dfnb_raw = D[P, 1] * fα[β, 1, δ, nidx..., nbm_y]
                                for k in 2:P
                                    dfnb_raw = @_fma(dfnb_raw + D[P, k] * fα[β, k, δ, nidx..., nbm_y])
                                end
                                dfnb = dscale[2] * dfnb_raw
                                Fhat = half * (FyL + νyL * (cy * fnb + diff * dfnb)) -
                                    sigma * νyL * diff * dv_inv[2] * (fnb - val)
                                acc -= dscale[2] * Fhat * w_inv[1]
                            end

                            if δ == P && nbp_z > 0
                                fnb = fα[β, γ, 1, nidx..., nbp_z]
                                dfnb_raw = D[1, 1] * fnb
                                for k in 2:P
                                    dfnb_raw = @_fma(dfnb_raw + D[1, k] * fα[β, γ, k, nidx..., nbp_z])
                                end
                                dfnb = dscale[3] * dfnb_raw
                                Fhat = half * (FzR + νzR * (cz * fnb + diff * dfnb)) -
                                    sigma * νzR * diff * dv_inv[3] * (fnb - val)
                                acc += dscale[3] * Fhat * w_inv[P]
                            elseif δ == 1 && nbm_z > 0
                                fnb = fα[β, γ, P, nidx..., nbm_z]
                                dfnb_raw = D[P, 1] * fα[β, γ, 1, nidx..., nbm_z]
                                for k in 2:P
                                    dfnb_raw = @_fma(dfnb_raw + D[P, k] * fα[β, γ, k, nidx..., nbm_z])
                                end
                                dfnb = dscale[3] * dfnb_raw
                                Fhat = half * (FzL + νzL * (cz * fnb + diff * dfnb)) -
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
                    for δ in 1:P, γ in 1:P, β in 1:P
                        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                        wt = w[β] * w[γ] * w[δ] * vol
                        rv = Rα[β, γ, δ, nidx..., b]
                        b0 = @_fma(b0 + wt * rv)
                        wtm = wt * mα
                        wtmr = wtm * rv
                        bmom = (@_fma(bmom[1] + wtmr * vx), @_fma(bmom[2] + wtmr * vy), @_fma(bmom[3] + wtmr * vz))
                        v2 = @_fma(vx * vx + @_fma(vy * vy + vz * vz))
                        ben = @_fma(ben + half * wtmr * v2)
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

                M0 = zero(FT)
                M1x = zero(FT); M1y = zero(FT); M1z = zero(FT)
                M2 = zero(FT)
                M11xx = zero(FT); M11xy = zero(FT); M11xz = zero(FT)
                M11yy = zero(FT); M11yz = zero(FT); M11zz = zero(FT)
                M12x = zero(FT); M12y = zero(FT); M12z = zero(FT)
                M22 = zero(FT)

                for b in blist
                    ivx = coords[vrow, b]; ivy = coords[vrow + 1, b]; ivz = coords[vrow + 2, b]
                    for δ in 1:P, γ in 1:P, β in 1:P
                        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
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
            Amat = SMatrix{4, 4, FT}(
                K[1, 1], K[2, 1], K[3, 1], K[4, 1],
                K[1, 2], K[2, 2], K[3, 2], K[4, 2],
                K[1, 3], K[2, 3], K[3, 3], K[4, 3],
                K[1, 4], K[2, 4], K[3, 4], K[4, 4]
            )
            λ = Amat \ rhs4
            μx = λ[1]; μy = λ[2]; μz = λ[3]; μ2 = λ[4]

            for α in 1:S
                (active[α] && mom_n[α] >= dens_floor) || continue
                M0 = work.M0[α]
                (M0 > zero(FT)) || continue
                λ0 = -(
                    μx * work.M1[1, α] + μy * work.M1[2, α] + μz * work.M1[3, α] +
                        μ2 * work.M2[α] + B0[α]
                ) / M0

                uαx = mom_u[1, α]; uαy = mom_u[2, α]; uαz = mom_u[3, α]
                θα = mom_vth2[α]
                norm_M = mom_n[α] / (FT(2π) * θα)^FT(1.5)
                Rα = rhs_host[α]

                for b in blist
                    ivx = coords[vrow, b]; ivy = coords[vrow + 1, b]; ivz = coords[vrow + 2, b]
                    for δ in 1:P, γ in 1:P, β in 1:P
                        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                        vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                        vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                        d2 = (vx - uαx)^2 + (vy - uαy)^2 + (vz - uαz)^2
                        fM = norm_M * exp(-d2 / (2 * θα))
                        corr = (
                            λ0 + μx * vx + μy * vy + μz * vz +
                                μ2 * (vx * vx + vy * vy + vz * vz)
                        ) * fM
                        Rα[β, γ, δ, nidx..., b] += corr
                    end
                end
            end
        end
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
            fs = pools[s].f
            nact = size(fs, ndims(fs))
            _copy_active_coll!(work.f0[s], fs, nact)
            _axpy_active_coll!(fs, work.rhs[s], sub_dt, nact)
        end
        compute_coulomb_collisions!(work.rhs, state, basis, grid; op = op, ws = work)
        for s in 1:S
            fs = pools[s].f
            nact = size(fs, ndims(fs))
            _rk2_comb_active_coll!(fs, work.f0[s], work.rhs[s], sub_dt, nact)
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
        spvol = (
            grid.dx * FT(0.5),
            R >= 2 ? grid.dy * FT(0.5) : one(FT),
            R >= 3 ? grid.dz * FT(0.5) : one(FT),
        )
        mass_s = zero(FT); px = zero(FT); py = zero(FT); pz = zero(FT); e2 = zero(FT)
        for b in 1:nact
            ivx = coords[R + 1, b]; ivy = coords[R + 2, b]; ivz = coords[R + 3, b]
            for nod in CartesianIndices(ntuple(d -> size(f, 3 + d), R))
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
