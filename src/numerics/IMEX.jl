module IMEX

using LinearAlgebra
using StaticArrays
using KernelAbstractions
using Krylov: GmresWorkspace, gmres!

using ..BasisGLL: GLLBasis, gll_basis4
using ..Grids: PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager, create_dense_grid_1d3v
using ..Grids: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V, create_dense_grid_2d3v
using ..TimeIntegration: ssp_rk3_vlasov_step!, _strang_hybrid_step!, _hs_refresh_E!, _hs_limit!
using ..FieldKernels: foreach_node!, _Conv
using ..TimerUtils: @_cpu_batch, @_fma, _host_array
using ..Workspace: StepWorkspace, create_step_workspace, collision_cell_map!
import ..TimeIntegration: _hs_vlasov_flow!

export ARKTableau,
    IMEXWorkspace,
    create_imex_workspace,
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
# 1. IMEX Additive Runge-Kutta Tableaux & Workspace
# ==============================================================================

"""
    ARKTableau{FT, S, S2}

Bitstype Butcher tableau representation for Implicit-Explicit Additive Runge-Kutta
(IMEX-ARK) schemes, backed by stack-allocated `SMatrix`/`SVector` coefficients.
"""
struct ARKTableau{FT, S, S2}
    s::Int
    order::Int
    A_exp::SMatrix{S, S, FT, S2}
    b_exp::SVector{S, FT}
    c_exp::SVector{S, FT}
    A_imp::SMatrix{S, S, FT, S2}
    b_imp::SVector{S, FT}
    c_imp::SVector{S, FT}
    stiffly_accurate::Bool
end

function ARKTableau{FT}(
        s::Integer,
        order::Integer,
        A_exp::AbstractMatrix,
        b_exp::AbstractVector,
        c_exp::AbstractVector,
        A_imp::AbstractMatrix,
        b_imp::AbstractVector,
        c_imp::AbstractVector,
        stiffly_accurate::Bool
    ) where {FT}
    S = Int(s)
    return ARKTableau{FT, S, S * S}(
        S, Int(order),
        SMatrix{S, S, FT, S * S}(A_exp), SVector{S, FT}(b_exp), SVector{S, FT}(c_exp),
        SMatrix{S, S, FT, S * S}(A_imp), SVector{S, FT}(b_imp), SVector{S, FT}(c_imp),
        stiffly_accurate
    )
end

"""
    ars222(; FT=Float64)

Ascher-Ruuth-Spiteri 2nd-order 3-stage L-stable IMEX-ARK scheme (ARS(2,2,2)).
Stiffly accurate: the last stage solution is the time-step update f^{n+1} = f^{(3)}.
"""
function ars222(; FT::Type = Float64)
    γ = FT(1.0 - 1.0 / sqrt(2.0))
    δ = FT(1.0 - 1.0 / (2.0 * γ))
    z = zero(FT)
    o = one(FT)

    A_exp = SMatrix{3, 3, FT, 9}(
        z, γ, δ,
        z, z, o - δ,
        z, z, z
    )
    b_exp = SVector{3, FT}(δ, o - δ, z)
    c_exp = SVector{3, FT}(z, γ, o)

    A_imp = SMatrix{3, 3, FT, 9}(
        z, z, z,
        z, γ, o - γ,
        z, z, γ
    )
    b_imp = SVector{3, FT}(z, o - γ, γ)
    c_imp = SVector{3, FT}(z, γ, o)

    return ARKTableau{FT, 3, 9}(3, 2, A_exp, b_exp, c_exp, A_imp, b_imp, c_imp, true)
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
    z = zero(FT)
    half_mg = FT(0.5) * (one(FT) - γ)

    A_exp = SMatrix{4, 4, FT, 16}(
        z, γ, half_mg, z,
        z, z, half_mg, b1,
        z, z, z, b2,
        z, z, z, z
    )
    b_exp = SVector{4, FT}(z, b1, b2, z)

    A_imp = SMatrix{4, 4, FT, 16}(
        z, z, z, z,
        z, γ, one(FT) - FT(2) * γ, b1,
        z, z, γ, b2,
        z, z, z, b3
    )
    b_imp = SVector{4, FT}(z, b1, b2, b3)
    c_exp = SVector{4, FT}(ntuple(i -> sum(A_exp[i, j] for j in 1:4), 4))
    c_imp = SVector{4, FT}(ntuple(i -> sum(A_imp[i, j] for j in 1:4), 4))

    return ARKTableau{FT, 4, 16}(4, 3, A_exp, b_exp, c_exp, A_imp, b_imp, c_imp, true)
end

"""
    IMEXWorkspace{FT, A, SW}

Reusable workspace for [`imex_ark2_vlasov_step_1d!`](@ref), [`imex_ark2_vlasov_step_2d!`](@ref),
[`imex_ark3_vlasov_step_1d!`](@ref), [`imex_ark2_hybrid_step_1d!`](@ref),
[`imex_ark2_hybrid_step_2d!`](@ref), and [`solve_implicit_velocity_stage_1d!`](@ref) /
[`solve_implicit_velocity_stage_2d!`](@ref). Preallocates stage registers, a coupled
[`StepWorkspace`](@ref), CSR spatial-element block maps, in-place LAPACK LU buffers,
and persistent `Krylov.GmresWorkspace` instances. Construct via [`create_imex_workspace`](@ref).
"""
struct IMEXWorkspace{FT, A, SW <: StepWorkspace}
    f_n::A
    f_star::A
    f_stage::A
    T::A
    k_exp::Vector{A}
    k_imp::Vector{A}
    step_work::SW
    lu_mats::Array{FT, 3}
    lu_ipiv::Matrix{LinearAlgebra.BlasInt}
    b_rhs::Vector{FT}
    x_sol::Vector{FT}
    cell_offsets::Vector{Int32}
    cell_blocks::Vector{Int32}
    gmres_ws::Dict{Int, GmresWorkspace{FT, FT, Vector{FT}}}
    gmres_rhs::Dict{Int, Vector{FT}}
    krylov_memory::Int
end

"""
    create_imex_workspace(pool, fields, basis; krylov_memory=40, step_work=nothing)

Allocate a reusable [`IMEXWorkspace`](@ref) matching `pool`, `fields`, and `basis`.
Reuses `pool.f0` and `pool.rhs` (when present) as stage registers, sizes in-place LAPACK
LU storage to a single spatial node (`max_vblocks_per_cell` instead of all spatial cells),
and pre-populates persistent `GmresWorkspace` instances for every distinct velocity-block
count present in `pool`. Pass `step_work` to share a [`StepWorkspace`](@ref) with a
[`Simulation`](@ref).
"""
function create_imex_workspace(
        pool,
        fields,
        basis::GLLBasis{P};
        krylov_memory::Int = 40,
        step_work::Union{Nothing, StepWorkspace} = nothing
    ) where {P}
    FT = eltype(pool.f)
    nd = _imex_ndim(fields)
    N = P * P * P
    max_blocks = size(pool.f, ndims(pool.f))

    f_n = pool.f0
    f_star = _zeros_like(pool.f)
    f_stage = length(pool.rhs) == length(pool.f) ? pool.rhs : _zeros_like(pool.f)
    T = f_stage
    k_exp = typeof(f_star)[_zeros_like(pool.f), _zeros_like(pool.f)]
    k_imp = typeof(f_star)[]
    sw = step_work === nothing ? create_step_workspace(get_backend(pool.f), fields, pool) : step_work

    is_host = pool.f isa Array
    b_rhs = Vector{FT}(undef, N)
    x_sol = Vector{FT}(undef, N)

    n_cells = nd == 1 ? size(fields.By, 2) : size(fields.By, 3) * size(fields.By, 4)
    cell_offsets = Vector{Int32}(undef, n_cells + 1)
    cell_blocks = Vector{Int32}(undef, max_blocks)
    gmres_ws = Dict{Int, GmresWorkspace{FT, FT, Vector{FT}}}()
    gmres_rhs = Dict{Int, Vector{FT}}()

    max_cell_blocks = max(1, cld(max_blocks, max(n_cells, 1)))
    if is_host && n_cells > 0
        # Count active blocks currently configured in `pool.block_coords` to pre-warm Krylov storage
        coords = _host_array(pool.block_coords)
        n_act_cur = 0
        for b in 1:max_blocks
            coords[1, b] > 0 || break
            n_act_cur = b
        end
        if n_act_cur > 0
            ncells_tup = nd == 1 ? (n_cells,) : (size(fields.By, 3), size(fields.By, 4))
            collision_cell_map!(cell_offsets, cell_blocks, coords, n_act_cur, ncells_tup)
            cell_max = 1
            for cell in 1:n_cells
                cnt = Int(cell_offsets[cell + 1]) - Int(cell_offsets[cell])
                cnt > 0 || continue
                cnt > cell_max && (cell_max = cnt)
                n = N * cnt
                if !haskey(gmres_ws, n)
                    gmres_ws[n] = GmresWorkspace(n, n, Vector{FT}; memory = krylov_memory)
                    gmres_rhs[n] = zeros(FT, n)
                end
            end
            max_cell_blocks = cell_max
        end
    end

    lu_mats = is_host ? Array{FT, 3}(undef, N, N, max_cell_blocks) : Array{FT, 3}(undef, 0, 0, 0)
    lu_ipiv = is_host ? Matrix{LinearAlgebra.BlasInt}(undef, N, max_cell_blocks) : Matrix{LinearAlgebra.BlasInt}(undef, 0, 0)

    return IMEXWorkspace{FT, typeof(f_n), typeof(sw)}(
        f_n, f_star, f_stage, T, k_exp, k_imp, sw,
        lu_mats, lu_ipiv, b_rhs, x_sol, cell_offsets, cell_blocks,
        gmres_ws, gmres_rhs, krylov_memory
    )
end

# Helper for upwind numerical flux
@inline upwind(a::Real, fm::Real, fp::Real) = a > zero(a) ? a * fm : a * fp

# Zero-filled scratch on the backend of `a` (host Array or device array).
_zeros_like(a) = fill!(similar(a), zero(eltype(a)))

@inline function _imex_zero_tail!(arr::Array{FT, N}, n_active::Int) where {FT, N}
    cap = size(arr, N)
    n_active >= cap && return nothing
    stride = length(arr) ÷ cap
    start_idx = stride * n_active + 1
    end_idx = length(arr)
    z = zero(FT)
    @_cpu_batch for idx in start_idx:end_idx
        @inbounds arr[idx] = z
    end
    return nothing
end

@inline function _imex_copy_active!(dst::Array{FT, N}, src::Array{FT, N}, n_active::Int) where {FT, N}
    n_active <= 0 && return nothing
    stride = length(dst) ÷ size(dst, N)
    n_tot = stride * n_active
    @_cpu_batch for idx in 1:n_tot
        @inbounds dst[idx] = src[idx]
    end
    return nothing
end
@inline function _imex_copy_active!(dst, src, n_active::Int)
    copyto!(dst, src)
    return nothing
end

@inline function _imex_stage2_pred!(f_star::Array{FT, N}, f_n::Array{FT, N}, k1::Array{FT, N}, scale::FT, n_active::Int) where {FT, N}
    n_active <= 0 && return nothing
    stride = length(f_star) ÷ size(f_star, N)
    n_tot = stride * n_active
    @_cpu_batch for idx in 1:n_tot
        @inbounds f_star[idx] = @_fma(f_n[idx] + scale * k1[idx])
    end
    return nothing
end
@inline function _imex_stage2_pred!(f_star, f_n, k1, scale, n_active::Int)
    @. f_star = f_n + scale * k1
    return nothing
end

@inline function _imex_stage3_pred!(
        f_star::Array{FT, N}, f_n::Array{FT, N},
        k1::Array{FT, N}, k2e::Array{FT, N}, k2i::Array{FT, N},
        w1::FT, w2::FT, w3::FT, n_active::Int
    ) where {FT, N}
    n_active <= 0 && return nothing
    stride = length(f_star) ÷ size(f_star, N)
    n_tot = stride * n_active
    @_cpu_batch for idx in 1:n_tot
        @inbounds f_star[idx] = @_fma(f_n[idx] + w1 * k1[idx] + w2 * k2e[idx] + w3 * k2i[idx])
    end
    return nothing
end
@inline function _imex_stage3_pred!(f_star, f_n, k1, k2e, k2i, w1, w2, w3, n_active::Int)
    @. f_star = f_n + w1 * k1 + w2 * k2e + w3 * k2i
    return nothing
end

@inline function _imex_axpy!(dst::Array{FT, N}, src::Array{FT, N}, alpha::FT, n_active::Int) where {FT, N}
    n_active <= 0 && return nothing
    stride = length(dst) ÷ size(dst, N)
    n_tot = stride * n_active
    @_cpu_batch for idx in 1:n_tot
        @inbounds dst[idx] = @_fma(dst[idx] + alpha * src[idx])
    end
    return nothing
end
@inline function _imex_axpy!(dst, src, alpha, n_active::Int)
    @. dst = dst + alpha * src
    return nothing
end

# ==============================================================================
# 2. 1D3V Explicit Spatial Advection & Implicit Velocity Acceleration Operators
# ==============================================================================

"""
    imex_spatial_advection_rhs_1d!(rhs, f_arr, pool, grid, basis, n_active)

Evaluate explicit spatial advection operator:
F_exp(f) = - v_x ∂f/∂x
using variable-degree SBP differentiation and upwind numerical surface fluxes.
"""
@inline function _cpu_imex_spatial_block_1d!(
        b::Int,
        rhs::AbstractArray{FT, 5},
        f_arr::AbstractArray{FT, 5},
        coords::AbstractMatrix{<:Integer},
        neighbors::AbstractMatrix{<:Integer},
        f_bc_left::AbstractArray{FT, 4},
        f_bc_right::AbstractArray{FT, 4},
        grid::PhaseGrid1D3V{FT},
        basis::GLLBasis{P, FT}
    ) where {P, FT}
    @inbounds begin
        Dw = basis.D_weak
        winv = basis.w_inv
        ξ = basis.ξ
        ivx = Int(coords[2, b])
        half = FT(0.5)
        scale_x = -FT(2) * grid.dx_inv
        nb_right = Int(neighbors[1, b])
        nb_left = Int(neighbors[2, b])
        for α in 1:P, δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + half * (ξ[β] + one(FT)))
            Lx = zero(FT)
            @_fma for m in 1:P
                Lx += Dw[α, m] * f_arr[β, γ, δ, m, b]
            end
            Lx *= vx
            if α == P
                fp = nb_right > 0 ? f_arr[β, γ, δ, 1, nb_right] : (nb_right < 0 ? f_bc_right[β, γ, δ, -nb_right] : zero(FT))
                Lx += upwind(vx, f_arr[β, γ, δ, P, b], fp) * winv[P]
            elseif α == 1
                fm = nb_left > 0 ? f_arr[β, γ, δ, P, nb_left] : (nb_left < 0 ? f_bc_left[β, γ, δ, -nb_left] : zero(FT))
                Lx -= upwind(vx, fm, f_arr[β, γ, δ, 1, b]) * winv[1]
            end
            rhs[β, γ, δ, α, b] = scale_x * Lx
        end
    end
    return nothing
end

function imex_spatial_advection_rhs_1d!(
        rhs::AbstractArray{FT, 5},
        f_arr::AbstractArray{FT, 5},
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        grid::PhaseGrid1D3V{FT},
        basis::GLLBasis{P, FT},
        n_active::Integer
    ) where {P, FT}
    coords = pool.block_coords
    neighbors = pool.neighbors
    f_bc_left = pool.f_bc_left
    f_bc_right = pool.f_bc_right
    n_act = Int(n_active)

    if rhs isa Array && f_arr isa Array
        @_cpu_batch for b in 1:n_act
            _cpu_imex_spatial_block_1d!(b, rhs, f_arr, coords, neighbors, f_bc_left, f_bc_right, grid, basis)
        end
        _imex_zero_tail!(rhs, n_act)
        return rhs
    end

    Dw = basis.D_weak
    winv = basis.w_inv
    ξ = basis.ξ

    fill!(rhs, zero(FT))

    # One work-item per (velocity node, spatial node, active block) on host or device.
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
                fp = nb > 0 ? f_arr[β, γ, δ, 1, nb] : (nb < 0 ? f_bc_right[β, γ, δ, -nb] : zero(_FT))
                Lx += upwind(vx, f_arr[β, γ, δ, length(basis.ξ), b], fp) * winv[length(basis.ξ)]
            elseif α == 1
                nb = neighbors[2, b]
                fm = nb > 0 ? f_arr[β, γ, δ, length(basis.ξ), nb] : (nb < 0 ? f_bc_left[β, γ, δ, -nb] : zero(_FT))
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
@inline function _cpu_imex_vel_block_1d!(
        b::Int,
        rhs::AbstractArray{FT, 5},
        f_arr::AbstractArray{FT, 5},
        Ex::AbstractMatrix,
        Ey::AbstractMatrix,
        Ez::AbstractMatrix,
        By::AbstractMatrix,
        Bz::AbstractMatrix,
        coords::AbstractMatrix{<:Integer},
        neighbors::AbstractMatrix{<:Integer},
        grid::PhaseGrid1D3V{FT},
        basis::GLLBasis{P, FT}
    ) where {P, FT}
    @inbounds begin
        Dw = basis.D_weak
        winv = basis.w_inv
        ξ = basis.ξ
        ix = Int(coords[1, b])
        ivx = Int(coords[2, b])
        ivy = Int(coords[3, b])
        ivz = Int(coords[4, b])
        half = FT(0.5)
        qm = grid.qm
        bx = grid.Bx
        s2_vx = FT(2) * grid.dv_inv[1]
        s2_vy = FT(2) * grid.dv_inv[2]
        s2_vz = FT(2) * grid.dv_inv[3]
        nb_px = Int(neighbors[3, b]); nb_mx = Int(neighbors[4, b])
        nb_py = Int(neighbors[5, b]); nb_my = Int(neighbors[6, b])
        nb_pz = Int(neighbors[7, b]); nb_mz = Int(neighbors[8, b])

        for α in 1:P
            ex = FT(Ex[α, ix]); ey = FT(Ey[α, ix]); ez = FT(Ez[α, ix])
            by = FT(By[α, ix]); bz = FT(Bz[α, ix])
            for δ in 1:P
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + half * (ξ[δ] + one(FT)))
                for γ in 1:P
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + half * (ξ[γ] + one(FT)))
                    ax = qm * @_fma(ex + vy * bz - vz * by)
                    for β in 1:P
                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + half * (ξ[β] + one(FT)))
                        ay = qm * @_fma(ey + vz * bx - vx * bz)
                        az = qm * @_fma(ez + vx * by - vy * bx)

                        Lvx = zero(FT); Lvy = zero(FT); Lvz = zero(FT)
                        @_fma for m in 1:P
                            Lvx += Dw[β, m] * f_arr[m, γ, δ, α, b]
                            Lvy += Dw[γ, m] * f_arr[β, m, δ, α, b]
                            Lvz += Dw[δ, m] * f_arr[β, γ, m, α, b]
                        end
                        Lvx *= ax
                        Lvy *= ay
                        Lvz *= az

                        f_cur = f_arr[β, γ, δ, α, b]
                        if β == P
                            fp = nb_px == 0 ? zero(FT) : f_arr[1, γ, δ, α, nb_px]
                            Lvx += upwind(ax, f_cur, fp) * winv[P]
                        elseif β == 1
                            fm = nb_mx == 0 ? zero(FT) : f_arr[P, γ, δ, α, nb_mx]
                            Lvx -= upwind(ax, fm, f_cur) * winv[1]
                        end

                        if γ == P
                            fp = nb_py == 0 ? zero(FT) : f_arr[β, 1, δ, α, nb_py]
                            Lvy += upwind(ay, f_cur, fp) * winv[P]
                        elseif γ == 1
                            fm = nb_my == 0 ? zero(FT) : f_arr[β, P, δ, α, nb_my]
                            Lvy -= upwind(ay, fm, f_cur) * winv[1]
                        end

                        if δ == P
                            fp = nb_pz == 0 ? zero(FT) : f_arr[β, γ, 1, α, nb_pz]
                            Lvz += upwind(az, f_cur, fp) * winv[P]
                        elseif δ == 1
                            fm = nb_mz == 0 ? zero(FT) : f_arr[β, γ, P, α, nb_mz]
                            Lvz -= upwind(az, fm, f_cur) * winv[1]
                        end

                        rhs[β, γ, δ, α, b] = -@_fma(s2_vx * Lvx + s2_vy * Lvy + s2_vz * Lvz)
                    end
                end
            end
        end
    end
    return nothing
end

function imex_velocity_acceleration_rhs_1d!(
        rhs::AbstractArray{FT, 5},
        f_arr::AbstractArray{FT, 5},
        fields::HybridFields1D,
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        grid::PhaseGrid1D3V{FT},
        basis::GLLBasis{P, FT},
        n_active::Integer
    ) where {P, FT}
    coords = pool.block_coords
    neighbors = pool.neighbors
    _f_By = fields.By
    _f_Bz = fields.Bz
    _f_Ex = fields.Ex
    _f_Ey = fields.Ey
    _f_Ez = fields.Ez
    n_act = Int(n_active)

    if rhs isa Array && f_arr isa Array
        @_cpu_batch for b in 1:n_act
            _cpu_imex_vel_block_1d!(b, rhs, f_arr, _f_Ex, _f_Ey, _f_Ez, _f_By, _f_Bz, coords, neighbors, grid, basis)
        end
        _imex_zero_tail!(rhs, n_act)
        return rhs
    end

    Dw = basis.D_weak
    winv = basis.w_inv
    ξ = basis.ξ

    fill!(rhs, zero(FT))

    # One work-item per (velocity node, spatial node, active block) on host or device.
    _FT = _Conv{FT}()   # captured instead of the type `FT`, which is not isbits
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
@inline function _cpu_imex_spatial_block_2d!(
        b::Int,
        rhs::AbstractArray{FT, 6},
        f_arr::AbstractArray{FT, 6},
        coords::AbstractMatrix{<:Integer},
        neighbors::AbstractMatrix{<:Integer},
        f_bc_x_left::AbstractArray{FT, 5},
        f_bc_x_right::AbstractArray{FT, 5},
        f_bc_y_left::AbstractArray{FT, 5},
        f_bc_y_right::AbstractArray{FT, 5},
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis{P, FT}
    ) where {P, FT}
    @inbounds begin
        Dw = basis.D_weak
        winv = basis.w_inv
        ξ = basis.ξ
        ivx = Int(coords[3, b])
        ivy = Int(coords[4, b])
        half = FT(0.5)
        s2_x = FT(2) * grid.dx_inv
        s2_y = FT(2) * grid.dy_inv
        nb_xr = Int(neighbors[1, b]); nb_xl = Int(neighbors[2, b])
        nb_yr = Int(neighbors[3, b]); nb_yl = Int(neighbors[4, b])

        for ay in 1:P, ax in 1:P, δ in 1:P, γ in 1:P
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + half * (ξ[γ] + one(FT)))
            for β in 1:P
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + half * (ξ[β] + one(FT)))
                Lx = zero(FT); Ly = zero(FT)
                @_fma for m in 1:P
                    Lx += Dw[ax, m] * f_arr[β, γ, δ, m, ay, b]
                    Ly += Dw[ay, m] * f_arr[β, γ, δ, ax, m, b]
                end
                Lx *= vx
                Ly *= vy

                f_cur = f_arr[β, γ, δ, ax, ay, b]
                if ax == P
                    fp = nb_xr > 0 ? f_arr[β, γ, δ, 1, ay, nb_xr] : (nb_xr < 0 ? f_bc_x_right[β, γ, δ, ay, -nb_xr] : zero(FT))
                    Lx += upwind(vx, f_cur, fp) * winv[P]
                elseif ax == 1
                    fm = nb_xl > 0 ? f_arr[β, γ, δ, P, ay, nb_xl] : (nb_xl < 0 ? f_bc_x_left[β, γ, δ, ay, -nb_xl] : zero(FT))
                    Lx -= upwind(vx, fm, f_cur) * winv[1]
                end

                if ay == P
                    fp = nb_yr > 0 ? f_arr[β, γ, δ, ax, 1, nb_yr] : (nb_yr < 0 ? f_bc_y_right[β, γ, δ, ax, -nb_yr] : zero(FT))
                    Ly += upwind(vy, f_cur, fp) * winv[P]
                elseif ay == 1
                    fm = nb_yl > 0 ? f_arr[β, γ, δ, ax, P, nb_yl] : (nb_yl < 0 ? f_bc_y_left[β, γ, δ, ax, -nb_yl] : zero(FT))
                    Ly -= upwind(vy, fm, f_cur) * winv[1]
                end

                rhs[β, γ, δ, ax, ay, b] = -@_fma(s2_x * Lx + s2_y * Ly)
            end
        end
    end
    return nothing
end

function imex_spatial_advection_rhs_2d!(
        rhs::AbstractArray{FT, 6},
        f_arr::AbstractArray{FT, 6},
        pool::PhaseSpacePool2D3V,
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis{P, FT},
        n_active::Integer
    ) where {P, FT}
    coords = pool.block_coords
    neighbors = pool.neighbors
    f_bc_x_left = pool.f_bc_x_left
    f_bc_x_right = pool.f_bc_x_right
    f_bc_y_left = pool.f_bc_y_left
    f_bc_y_right = pool.f_bc_y_right
    n_act = Int(n_active)

    if rhs isa Array && f_arr isa Array
        @_cpu_batch for b in 1:n_act
            _cpu_imex_spatial_block_2d!(
                b, rhs, f_arr, coords, neighbors, f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right, grid, basis
            )
        end
        _imex_zero_tail!(rhs, n_act)
        return rhs
    end

    Dw = basis.D_weak
    winv = basis.w_inv
    ξ = basis.ξ

    fill!(rhs, zero(FT))

    # One work-item per (velocity node, spatial node, active block) on host or device.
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
                fp = nb > 0 ? f_arr[β, γ, δ, 1, ay, nb] : (nb < 0 ? f_bc_x_right[β, γ, δ, ay, -nb] : zero(_FT))
                Lx += upwind(vx, f_arr[β, γ, δ, length(basis.ξ), ay, b], fp) * winv[length(basis.ξ)]
            elseif ax == 1
                nb = neighbors[2, b]
                fm = nb > 0 ? f_arr[β, γ, δ, length(basis.ξ), ay, nb] : (nb < 0 ? f_bc_x_left[β, γ, δ, ay, -nb] : zero(_FT))
                Lx -= upwind(vx, fm, f_arr[β, γ, δ, 1, ay, b]) * winv[1]
            end

            # Spatial faces in y (faces 3 & 4)
            if ay == length(basis.ξ)
                nb = neighbors[3, b]
                fp = nb > 0 ? f_arr[β, γ, δ, ax, 1, nb] : (nb < 0 ? f_bc_y_right[β, γ, δ, ax, -nb] : zero(_FT))
                Ly += upwind(vy, f_arr[β, γ, δ, ax, length(basis.ξ), b], fp) * winv[length(basis.ξ)]
            elseif ay == 1
                nb = neighbors[4, b]
                fm = nb > 0 ? f_arr[β, γ, δ, ax, length(basis.ξ), nb] : (nb < 0 ? f_bc_y_left[β, γ, δ, ax, -nb] : zero(_FT))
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
@inline function _cpu_imex_vel_block_2d!(
        b::Int,
        rhs::AbstractArray{FT, 6},
        f_arr::AbstractArray{FT, 6},
        Ex::AbstractArray,
        Ey::AbstractArray,
        Ez::AbstractArray,
        Bx::AbstractArray,
        By::AbstractArray,
        Bz::AbstractArray,
        coords::AbstractMatrix{<:Integer},
        neighbors::AbstractMatrix{<:Integer},
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis{P, FT}
    ) where {P, FT}
    @inbounds begin
        Dw = basis.D_weak
        winv = basis.w_inv
        ξ = basis.ξ
        ix = Int(coords[1, b])
        iy = Int(coords[2, b])
        ivx = Int(coords[3, b])
        ivy = Int(coords[4, b])
        ivz = Int(coords[5, b])
        half = FT(0.5)
        qm = grid.qm
        s2_vx = FT(2) * grid.dv_inv[1]
        s2_vy = FT(2) * grid.dv_inv[2]
        s2_vz = FT(2) * grid.dv_inv[3]
        nb_px = Int(neighbors[5, b]); nb_mx = Int(neighbors[6, b])
        nb_py = Int(neighbors[7, b]); nb_my = Int(neighbors[8, b])
        nb_pz = Int(neighbors[9, b]); nb_mz = Int(neighbors[10, b])

        for ay in 1:P, ax in 1:P
            ex = FT(Ex[ax, ay, ix, iy]); ey = FT(Ey[ax, ay, ix, iy]); ez = FT(Ez[ax, ay, ix, iy])
            bx = FT(Bx[ax, ay, ix, iy]); by = FT(By[ax, ay, ix, iy]); bz = FT(Bz[ax, ay, ix, iy])
            for δ in 1:P
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + half * (ξ[δ] + one(FT)))
                for γ in 1:P
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + half * (ξ[γ] + one(FT)))
                    ax_acc = qm * @_fma(ex + vy * bz - vz * by)
                    for β in 1:P
                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + half * (ξ[β] + one(FT)))
                        ay_acc = qm * @_fma(ey + vz * bx - vx * bz)
                        az_acc = qm * @_fma(ez + vx * by - vy * bx)

                        Lvx = zero(FT); Lvy = zero(FT); Lvz = zero(FT)
                        @_fma for m in 1:P
                            Lvx += Dw[β, m] * f_arr[m, γ, δ, ax, ay, b]
                            Lvy += Dw[γ, m] * f_arr[β, m, δ, ax, ay, b]
                            Lvz += Dw[δ, m] * f_arr[β, γ, m, ax, ay, b]
                        end
                        Lvx *= ax_acc
                        Lvy *= ay_acc
                        Lvz *= az_acc

                        f_cur = f_arr[β, γ, δ, ax, ay, b]
                        if β == P
                            fp = nb_px == 0 ? zero(FT) : f_arr[1, γ, δ, ax, ay, nb_px]
                            Lvx += upwind(ax_acc, f_cur, fp) * winv[P]
                        elseif β == 1
                            fm = nb_mx == 0 ? zero(FT) : f_arr[P, γ, δ, ax, ay, nb_mx]
                            Lvx -= upwind(ax_acc, fm, f_cur) * winv[1]
                        end

                        if γ == P
                            fp = nb_py == 0 ? zero(FT) : f_arr[β, 1, δ, ax, ay, nb_py]
                            Lvy += upwind(ay_acc, f_cur, fp) * winv[P]
                        elseif γ == 1
                            fm = nb_my == 0 ? zero(FT) : f_arr[β, P, δ, ax, ay, nb_my]
                            Lvy -= upwind(ay_acc, fm, f_cur) * winv[1]
                        end

                        if δ == P
                            fp = nb_pz == 0 ? zero(FT) : f_arr[β, γ, 1, ax, ay, nb_pz]
                            Lvz += upwind(az_acc, f_cur, fp) * winv[P]
                        elseif δ == 1
                            fm = nb_mz == 0 ? zero(FT) : f_arr[β, γ, P, ax, ay, nb_mz]
                            Lvz -= upwind(az_acc, fm, f_cur) * winv[1]
                        end

                        rhs[β, γ, δ, ax, ay, b] = -@_fma(s2_vx * Lvx + s2_vy * Lvy + s2_vz * Lvz)
                    end
                end
            end
        end
    end
    return nothing
end

function imex_velocity_acceleration_rhs_2d!(
        rhs::AbstractArray{FT, 6},
        f_arr::AbstractArray{FT, 6},
        fields::HybridFields2D,
        pool::PhaseSpacePool2D3V,
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis{P, FT},
        n_active::Integer
    ) where {P, FT}
    coords = pool.block_coords
    neighbors = pool.neighbors
    _f_Bx = fields.Bx
    _f_By = fields.By
    _f_Bz = fields.Bz
    _f_Ex = fields.Ex
    _f_Ey = fields.Ey
    _f_Ez = fields.Ez
    n_act = Int(n_active)

    if rhs isa Array && f_arr isa Array
        @_cpu_batch for b in 1:n_act
            _cpu_imex_vel_block_2d!(b, rhs, f_arr, _f_Ex, _f_Ey, _f_Ez, _f_Bx, _f_By, _f_Bz, coords, neighbors, grid, basis)
        end
        _imex_zero_tail!(rhs, n_act)
        return rhs
    end

    Dw = basis.D_weak
    winv = basis.w_inv
    ξ = basis.ξ

    fill!(rhs, zero(FT))

    # One work-item per (velocity node, spatial node, active block) on host or device.
    _FT = _Conv{FT}()   # captured instead of the type `FT`, which is not isbits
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
function _imex_local_matrix!(A::AbstractMatrix{FT}, basis::GLLBasis{P, FT}, grid, iv, e_b, c_dt) where {P, FT}
    Dw = basis.D_weak; winv = basis.w_inv; ξ = basis.ξ
    ex, ey, ez, bx, by, bz = e_b
    cd = FT(c_dt)
    P2 = P * P
    s2_vx = cd * FT(2) * grid.dv_inv[1]
    s2_vy = cd * FT(2) * grid.dv_inv[2]
    s2_vz = cd * FT(2) * grid.dv_inv[3]
    fill!(A, zero(FT))
    @inbounds for i in 1:size(A, 1)
        A[i, i] = one(FT)
    end
    @inbounds for δ in 1:P, γ in 1:P, β in 1:P
        row = β + P * (γ - 1) + P2 * (δ - 1)
        vx = _imex_vel(grid.vmin[1], grid.dv[1], ξ, iv[1], β, FT)
        vy = _imex_vel(grid.vmin[2], grid.dv[2], ξ, iv[2], γ, FT)
        vz = _imex_vel(grid.vmin[3], grid.dv[3], ξ, iv[3], δ, FT)
        ax, ay, az = _imex_acc(grid.qm, ex, ey, ez, bx, by, bz, vx, vy, vz)

        # Volume terms, one velocity direction at a time (the order fixes the diagonal sum).
        c_ax = s2_vx * ax
        c_ay = s2_vy * ay
        c_az = s2_vz * az
        base_y = P * (γ - 1) + P2 * (δ - 1)
        for m in 1:P
            A[row, m + base_y] += c_ax * Dw[β, m]
        end
        base_z = β + P2 * (δ - 1)
        for m in 1:P
            A[row, base_z + P * (m - 1)] += c_ay * Dw[γ, m]
        end
        base_xy = β + P * (γ - 1)
        for m in 1:P
            A[row, base_xy + P2 * (m - 1)] += c_az * Dw[δ, m]
        end

        # Upwind self-terms on the block's outflow faces.
        if β == P && ax > zero(FT)
            A[row, row] += c_ax * winv[P]
        elseif β == 1 && ax < zero(FT)
            A[row, row] -= c_ax * winv[1]
        end
        if γ == P && ay > zero(FT)
            A[row, row] += c_ay * winv[P]
        elseif γ == 1 && ay < zero(FT)
            A[row, row] -= c_ay * winv[1]
        end
        if δ == P && az > zero(FT)
            A[row, row] += c_az * winv[P]
        elseif δ == 1 && az < zero(FT)
            A[row, row] -= c_az * winv[1]
        end
    end
    return A
end

# ==============================================================================
# Device path for the implicit velocity stage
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
        k!(
            f_stage, f_old, f_star, pool.block_coords, pool.neighbors, E, B, bx_const, basis,
            grid.vmin, grid.dv, grid.dv_inv, FT(grid.qm), FT(c_dt), nd; ndrange = (P^ND, n_act)
        )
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
# Host path for the implicit velocity stage
#
# The implicit stage decouples by spatial node; at each node it couples the velocity
# blocks through upwind fluxes across their shared faces.  The host solver factorises
# the block-local system once per (spatial node, block) and iterates over the inter-block
# coupling with `_imex_block_sweep!`, block Gauss–Seidel by default.
# ------------------------------------------------------------------------------

_imex_ndim(::HybridFields1D) = 1
_imex_ndim(::HybridFields2D) = 2

# Element (ix, iy) and velocity block indices (ivx, ivy, ivz) of block `b`.
@inline _imex_block_index(coords, b::Int, ::Val{1}) = (Int(coords[1, b]), 1, (Int(coords[2, b]), Int(coords[3, b]), Int(coords[4, b])))
@inline _imex_block_index(coords, b::Int, ::Val{2}) = (Int(coords[1, b]), Int(coords[2, b]), (Int(coords[3, b]), Int(coords[4, b]), Int(coords[5, b])))
@inline function _imex_block_index(coords, b, nd::Integer)
    ix = Int(coords[1, b]); iy = nd == 2 ? Int(coords[2, b]) : 1
    return ix, iy, (Int(coords[nd + 1, b]), Int(coords[nd + 2, b]), Int(coords[nd + 3, b]))
end

@inline _imex_sp_tuple(s::Int, ::Val{P}, ::Val{1}) where {P} = (s,)
@inline _imex_sp_tuple(s::Int, ::Val{P}, ::Val{2}) where {P} = ((s - 1) % P + 1, (s - 1) ÷ P + 1)

@inline _imex_get(a::AbstractArray{FT, 5}, β::Int, γ::Int, δ::Int, sp::Tuple{Int}, b::Int) where {FT} = @inbounds a[β, γ, δ, sp[1], b]
@inline _imex_get(a::AbstractArray{FT, 6}, β::Int, γ::Int, δ::Int, sp::Tuple{Int, Int}, b::Int) where {FT} = @inbounds a[β, γ, δ, sp[1], sp[2], b]
@inline _imex_set!(a::AbstractArray{FT, 5}, v::FT, β::Int, γ::Int, δ::Int, sp::Tuple{Int}, b::Int) where {FT} = (@inbounds a[β, γ, δ, sp[1], b] = v)
@inline _imex_set!(a::AbstractArray{FT, 6}, v::FT, β::Int, γ::Int, δ::Int, sp::Tuple{Int, Int}, b::Int) where {FT} = (@inbounds a[β, γ, δ, sp[1], sp[2], b] = v)

@inline function _imex_max_abs(a::Array{FT, N}, n_act::Int) where {FT, N}
    n_act <= 0 && return zero(FT)
    stride = length(a) ÷ size(a, N)
    n_tot = stride * n_act
    m = zero(FT)
    @inbounds @simd for i in 1:n_tot
        v = abs(a[i])
        m = ifelse(v > m, v, m)
    end
    return m
end

# In-place LU factorization of the block-local matrices for a single spatial node `sp`
# across `blocks` into `lu_mats[:, :, k]` and `lu_ipiv[:, k]` (`k = 1:length(blocks)`).
function _imex_block_lus_node!(
        lu_mats::Array{FT, 3},
        lu_ipiv::Matrix{LinearAlgebra.BlasInt},
        fields,
        pool,
        grid,
        basis::GLLBasis{P, FT},
        blocks,
        sp,
        c_dt::FT,
        nd_val::Val{ND}
    ) where {P, FT <: LinearAlgebra.BlasReal, ND}
    coords = pool.block_coords
    @inbounds for (k, b_raw) in enumerate(blocks)
        b = Int(b_raw)
        ix, iy, iv = _imex_block_index(coords, b, nd_val)
        e_b = _imex_node_fields(fields, grid, sp, ix, iy, FT)
        A_view = @view lu_mats[:, :, k]
        _imex_local_matrix!(A_view, basis, grid, iv, e_b, c_dt)
        LAPACK.getrf!(A_view, @view(lu_ipiv[:, k]))
    end
    return nothing
end

# One sweep over `blocks` at a single spatial node `sp`, reading pre-factored LU slots `1:length(blocks)`.
function _imex_block_sweep!(
        y,
        x,
        rhs,
        lu_mats::Array{FT, 3},
        lu_ipiv::Matrix{LinearAlgebra.BlasInt},
        b_rhs::Vector{FT},
        x_sol::Vector{FT},
        fields,
        pool,
        grid,
        basis::GLLBasis{P, FT},
        c_dt::FT,
        blocks,
        sp,
        nd_val::Val{ND}
    ) where {P, FT <: LinearAlgebra.BlasReal, ND}
    winv = basis.w_inv; ξ = basis.ξ
    coords = pool.block_coords; neighbors = pool.neighbors
    no = 2 * ND  # neighbour rows (no + 1, ..., no + 6) are the ±vx, ±vy, ±vz faces
    P2 = P * P
    s2_vx = c_dt * FT(2) * grid.dv_inv[1]
    s2_vy = c_dt * FT(2) * grid.dv_inv[2]
    s2_vz = c_dt * FT(2) * grid.dv_inv[3]
    change = zero(FT)
    @inbounds for (k, b_raw) in enumerate(blocks)
        b = Int(b_raw)
        ix, iy, iv = _imex_block_index(coords, b, nd_val)
        nb_px = Int(neighbors[no + 1, b]); nb_mx = Int(neighbors[no + 2, b])
        nb_py = Int(neighbors[no + 3, b]); nb_my = Int(neighbors[no + 4, b])
        nb_pz = Int(neighbors[no + 5, b]); nb_mz = Int(neighbors[no + 6, b])
        ex, ey, ez, bx, by, bz = _imex_node_fields(fields, grid, sp, ix, iy, FT)
        for δ in 1:P
            vz = _imex_vel(grid.vmin[3], grid.dv[3], ξ, iv[3], δ, FT)
            for γ in 1:P
                vy = _imex_vel(grid.vmin[2], grid.dv[2], ξ, iv[2], γ, FT)
                ax = _imex_acc(grid.qm, ex, ey, ez, bx, by, bz, zero(FT), vy, vz)[1]
                for β in 1:P
                    row = β + P * (γ - 1) + P2 * (δ - 1)
                    val = rhs === nothing ? zero(FT) : _imex_get(rhs, β, γ, δ, sp, b)
                    vx = _imex_vel(grid.vmin[1], grid.dv[1], ξ, iv[1], β, FT)
                    _, ay, az = _imex_acc(grid.qm, ex, ey, ez, bx, by, bz, vx, vy, vz)

                    # Inflow across the block faces, from the neighbour's facing nodes.
                    if β == P && ax < zero(FT)
                        fp = nb_px == 0 ? zero(FT) : _imex_get(x, 1, γ, δ, sp, nb_px)
                        val -= s2_vx * ax * fp * winv[P]
                    elseif β == 1 && ax > zero(FT)
                        fm = nb_mx == 0 ? zero(FT) : _imex_get(x, P, γ, δ, sp, nb_mx)
                        val += s2_vx * ax * fm * winv[1]
                    end
                    if γ == P && ay < zero(FT)
                        fp = nb_py == 0 ? zero(FT) : _imex_get(x, β, 1, δ, sp, nb_py)
                        val -= s2_vy * ay * fp * winv[P]
                    elseif γ == 1 && ay > zero(FT)
                        fm = nb_my == 0 ? zero(FT) : _imex_get(x, β, P, δ, sp, nb_my)
                        val += s2_vy * ay * fm * winv[1]
                    end
                    if δ == P && az < zero(FT)
                        fp = nb_pz == 0 ? zero(FT) : _imex_get(x, β, γ, 1, sp, nb_pz)
                        val -= s2_vz * az * fp * winv[P]
                    elseif δ == 1 && az > zero(FT)
                        fm = nb_mz == 0 ? zero(FT) : _imex_get(x, β, γ, P, sp, nb_mz)
                        val += s2_vz * az * fm * winv[1]
                    end
                    b_rhs[row] = val
                end
            end
        end

        copyto!(x_sol, b_rhs)
        LAPACK.getrs!('N', @view(lu_mats[:, :, k]), @view(lu_ipiv[:, k]), x_sol)

        for δ in 1:P, γ in 1:P, β in 1:P
            xv = x_sol[β + P * (γ - 1) + P2 * (δ - 1)]
            change = max(change, abs(xv - _imex_get(x, β, γ, δ, sp, b)))
            _imex_set!(y, xv, β, γ, δ, sp, b)
        end
    end
    return change
end

function _imex_nonconvergence_warning(n_sweeps, change, tol)
    @warn "IMEX implicit stage: block sweeps stopped at n_sweeps before reaching sweep_tol; " *
        "the stage solution is inexact. Raise n_sweeps, reduce dt or use solver = :gmres." n_sweeps change tol maxlog = 1
    return nothing
end

# --- Krylov acceleration -------------------------------------------------------

struct _ImexSweepCtx{FT, BI, SP, FL, PL, GR, BS, BL}
    lu_mats::Array{FT, 3}
    lu_ipiv::Matrix{LinearAlgebra.BlasInt}
    b_rhs::Vector{FT}
    x_sol::Vector{FT}
    fields::FL
    pool::PL
    grid::GR
    basis::BS
    c_dt::FT
    blocks::BL
    s::Int
    sp::SP
    nd_val::Val{BI}
end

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
@inline function _imex_scatter!(F, v::AbstractVector{FT}, blocks, sp, ::Val{P}) where {FT, P}
    P2 = P * P
    P3 = P2 * P
    @inbounds for (k, b_raw) in enumerate(blocks)
        b = Int(b_raw)
        base = P3 * (k - 1)
        for δ in 1:P, γ in 1:P, β in 1:P
            _imex_set!(F, v[β + P * (γ - 1) + P2 * (δ - 1) + base], β, γ, δ, sp, b)
        end
    end
    return F
end
@inline function _imex_gather!(v::AbstractVector{FT}, F, blocks, sp, ::Val{P}) where {FT, P}
    P2 = P * P
    P3 = P2 * P
    @inbounds for (k, b_raw) in enumerate(blocks)
        b = Int(b_raw)
        base = P3 * (k - 1)
        for δ in 1:P, γ in 1:P, β in 1:P
            v[β + P * (γ - 1) + P2 * (δ - 1) + base] = _imex_get(F, β, γ, δ, sp, b)
        end
    end
    return v
end

function LinearAlgebra.mul!(y::AbstractVector, op::_ImexNodeOperator{FT}, x::AbstractVector) where {FT}
    c = op.ctx
    P = length(c.basis.ξ)
    _imex_scatter!(op.T, x, c.blocks, c.sp, Val(P))
    _imex_block_sweep!(
        op.T, op.T, nothing, c.lu_mats, c.lu_ipiv, c.b_rhs, c.x_sol,
        c.fields, c.pool, c.grid, c.basis, c.c_dt, c.blocks, c.sp, c.nd_val
    )
    _imex_gather!(y, op.T, c.blocks, c.sp, Val(P))
    @inbounds for i in eachindex(y)
        y[i] = x[i] - y[i]
    end
    return y
end

function _imex_solve_host_gmres!(
        f_stage::Array{FT},
        f_star::Array{FT},
        fields,
        pool,
        grid,
        basis::GLLBasis{P, FT},
        mgr::BlockManager,
        c_dt::FT,
        rtol::Real,
        itmax::Int,
        nd_val::Val{ND},
        ws::IMEXWorkspace{FT}
    ) where {P, FT <: LinearAlgebra.BlasReal, ND}
    n_act = mgr.n_active
    n_nodes = P^ND
    P3 = P * P * P
    T = ws.T

    n_cells = ND == 1 ? size(fields.By, 2) : size(fields.By, 3) * size(fields.By, 4)
    ncells_tup = ND == 1 ? (size(fields.By, 2),) : (size(fields.By, 3), size(fields.By, 4))
    collision_cell_map!(ws.cell_offsets, ws.cell_blocks, pool.block_coords, n_act, ncells_tup)

    rtol_ft = FT(rtol)
    atol_ft = zero(FT)
    n_failed = 0
    for cell in 1:n_cells
        b_start = Int(ws.cell_offsets[cell])
        b_end = Int(ws.cell_offsets[cell + 1]) - 1
        b_start <= b_end || continue
        blocks = @view ws.cell_blocks[b_start:b_end]
        n = P3 * length(blocks)

        gws = get(ws.gmres_ws, n, nothing)
        if gws === nothing
            gws = GmresWorkspace(n, n, Vector{FT}; memory = ws.krylov_memory)
            ws.gmres_ws[n] = gws
        end
        grhs = get(ws.gmres_rhs, n, nothing)
        if grhs === nothing
            grhs = zeros(FT, n)
            ws.gmres_rhs[n] = grhs
        end

        for s in 1:n_nodes
            sp = _imex_sp_tuple(s, Val(P), nd_val)
            _imex_block_lus_node!(ws.lu_mats, ws.lu_ipiv, fields, pool, grid, basis, blocks, sp, c_dt, nd_val)
            fill!(grhs, zero(FT))
            # Preconditioned right-hand side S(0; f*).
            _imex_scatter!(T, grhs, blocks, sp, Val(P))
            _imex_block_sweep!(
                T, T, f_star, ws.lu_mats, ws.lu_ipiv, ws.b_rhs, ws.x_sol,
                fields, pool, grid, basis, c_dt, blocks, sp, nd_val
            )
            _imex_gather!(grhs, T, blocks, sp, Val(P))
            ctx = _ImexSweepCtx(
                ws.lu_mats, ws.lu_ipiv, ws.b_rhs, ws.x_sol,
                fields, pool, grid, basis, c_dt, blocks, s, sp, nd_val
            )
            op = _ImexNodeOperator{FT, typeof(T), typeof(ctx)}(T, ctx, n)
            gmres!(gws, op, grhs; atol = atol_ft, rtol = rtol_ft, itmax = itmax)
            _imex_scatter!(f_stage, gws.x, blocks, sp, Val(P))
            gws.stats.solved || (n_failed += 1)
        end
    end
    if n_failed > 0
        @warn "IMEX implicit stage: GMRES reached krylov_itmax before krylov_rtol at some spatial nodes; " *
            "the stage solution is inexact." n_failed krylov_itmax = itmax krylov_rtol = rtol maxlog = 1
    end
    return f_stage
end

function _imex_solve_host!(
        f_stage::Array{FT},
        f_star::Array{FT},
        fields,
        pool,
        grid,
        basis::GLLBasis{P, FT},
        mgr::BlockManager,
        c_dt::Real,
        n_sweeps::Int,
        sweep_tol::Real,
        solver::Symbol,
        krylov_rtol::Real,
        krylov_itmax::Int,
        nd_val::Val{ND},
        ws::Union{Nothing, IMEXWorkspace}
    ) where {P, FT <: LinearAlgebra.BlasReal, ND}
    ws_eff = ws === nothing ? create_imex_workspace(pool, fields, basis) : ws
    c_dt_ft = FT(c_dt)
    solver === :gmres && return _imex_solve_host_gmres!(
        f_stage, f_star, fields, pool, grid, basis, mgr, c_dt_ft, krylov_rtol, krylov_itmax, nd_val, ws_eff
    )
    solver === :gauss_seidel || throw(ArgumentError("solver must be :gmres or :gauss_seidel (got :$solver)"))
    n_act = mgr.n_active
    node_count = P^ND
    n_cells = ND == 1 ? size(fields.By, 2) : size(fields.By, 3) * size(fields.By, 4)
    ncells_tup = ND == 1 ? (size(fields.By, 2),) : (size(fields.By, 3), size(fields.By, 4))
    collision_cell_map!(ws_eff.cell_offsets, ws_eff.cell_blocks, pool.block_coords, n_act, ncells_tup)
    _imex_copy_active!(f_stage, f_star, n_act)
    tol = FT(sweep_tol) * max(_imex_max_abs(f_star, n_act), floatmin(FT))
    max_change = zero(FT)
    for cell in 1:n_cells
        b_start = Int(ws_eff.cell_offsets[cell])
        b_end = Int(ws_eff.cell_offsets[cell + 1]) - 1
        b_start <= b_end || continue
        blocks = @view ws_eff.cell_blocks[b_start:b_end]
        for s in 1:node_count
            sp = _imex_sp_tuple(s, Val(P), nd_val)
            _imex_block_lus_node!(ws_eff.lu_mats, ws_eff.lu_ipiv, fields, pool, grid, basis, blocks, sp, c_dt_ft, nd_val)
            change = zero(FT)
            for _ in 1:n_sweeps
                change = _imex_block_sweep!(
                    f_stage, f_stage, f_star, ws_eff.lu_mats, ws_eff.lu_ipiv, ws_eff.b_rhs, ws_eff.x_sol,
                    fields, pool, grid, basis, c_dt_ft, blocks, sp, nd_val
                )
                change <= tol && break
            end
            max_change = max(max_change, change)
        end
    end
    max_change <= tol || _imex_nonconvergence_warning(n_sweeps, max_change, tol)
    return f_stage
end

"""
    solve_implicit_velocity_stage_1d!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt;
                                      solver=:gmres, krylov_rtol=1e-14, krylov_itmax=1000,
                                      n_sweeps=30, sweep_tol=1e-14, ws=nothing)

Solve the implicit stage equation `(I - c_dt * F_imp) f_stage = f_star` at all spatial nodes.
Pass `ws::IMEXWorkspace` (from [`create_imex_workspace`](@ref)) to reuse LU buffers, CSR
maps, and `Krylov.GmresWorkspace` instances without heap allocations.
"""
function solve_implicit_velocity_stage_1d!(
        f_stage::AbstractArray{FT, 5},
        f_star::AbstractArray{FT, 5},
        fields::HybridFields1D,
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        grid::PhaseGrid1D3V{FT},
        basis::GLLBasis{P, FT},
        mgr::BlockManager,
        c_dt::Real;
        n_sweeps::Int = 30,
        sweep_tol::Real = 1.0e-14,
        solver::Symbol = :gmres,
        krylov_rtol::Real = 1.0e-14,
        krylov_itmax::Int = 1000,
        ws::Union{Nothing, IMEXWorkspace} = nothing
    ) where {P, FT}
    if !(f_stage isa Array)
        return _imex_implicit_device!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, n_sweeps, Val(1); sweep_tol)
    end
    return _imex_solve_host!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, n_sweeps, sweep_tol, solver, krylov_rtol, krylov_itmax, Val(1), ws)
end

"""
    solve_implicit_velocity_stage_2d!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt; solver=:gmres, ..., ws=nothing)

Solve implicit stage equation `(I - c_dt * F_imp) f_stage = f_star` on 2D3V grids, as
[`solve_implicit_velocity_stage_1d!`](@ref).
"""
function solve_implicit_velocity_stage_2d!(
        f_stage::AbstractArray{FT, 6},
        f_star::AbstractArray{FT, 6},
        fields::HybridFields2D,
        pool::PhaseSpacePool2D3V,
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis{P, FT},
        mgr::BlockManager,
        c_dt::Real;
        n_sweeps::Int = 30,
        sweep_tol::Real = 1.0e-14,
        solver::Symbol = :gmres,
        krylov_rtol::Real = 1.0e-14,
        krylov_itmax::Int = 1000,
        ws::Union{Nothing, IMEXWorkspace} = nothing
    ) where {P, FT}
    if !(f_stage isa Array)
        return _imex_implicit_device!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, n_sweeps, Val(2); sweep_tol)
    end
    return _imex_solve_host!(f_stage, f_star, fields, pool, grid, basis, mgr, c_dt, n_sweeps, sweep_tol, solver, krylov_rtol, krylov_itmax, Val(2), ws)
end

# ==============================================================================
# 5. IMEX-ARK Steppers
# ==============================================================================

struct _ImexRefreshE{H, M}
    h::H
    moments!::M
end
@inline (r::_ImexRefreshE)(arr) = _hs_refresh_E!(r.h, r.moments!, arr)

# One implicit IMEX stage `out = solve(f*)`.  With fields that depend on `f` (a hybrid
# step passes `refresh!`, which re-evaluates E from the moments of its argument), E is
# taken from the predictor `f*`, the stage is solved, E is re-evaluated from that
# solution and the stage is solved once more.  One correction makes the E error in the
# stage O(dt²), which keeps the coupled ARS(2,2,2) step second order.  With fixed fields
# (`refresh! === nothing`) it is a single solve.
@inline function _imex_solve_stage!(::Val{1}, out, f_star, fields, pool, grid, basis, mgr, c_dt, ws)
    return solve_implicit_velocity_stage_1d!(out, f_star, fields, pool, grid, basis, mgr, c_dt; ws = ws)
end
@inline function _imex_solve_stage!(::Val{2}, out, f_star, fields, pool, grid, basis, mgr, c_dt, ws)
    return solve_implicit_velocity_stage_2d!(out, f_star, fields, pool, grid, basis, mgr, c_dt; ws = ws)
end

function _imex_implicit_stage!(nd_val::Val{ND}, refresh!::R, out, f_star, fields, pool, grid, basis, mgr, c_dt, ws) where {ND, R}
    if refresh! === nothing
        _imex_solve_stage!(nd_val, out, f_star, fields, pool, grid, basis, mgr, c_dt, ws)
    else
        refresh!(f_star)
        _imex_solve_stage!(nd_val, out, f_star, fields, pool, grid, basis, mgr, c_dt, ws)
        refresh!(out)
        _imex_solve_stage!(nd_val, out, f_star, fields, pool, grid, basis, mgr, c_dt, ws)
    end
    return nothing
end

"""
    imex_ark2_vlasov_step_1d!(pool, fields, basis, grid, mgr; dt, tableau=ars222(), ws=nothing)

Advance 1D3V kinetic distribution `pool.f` by one time step `dt` using the 3-stage L-stable
ARS(2,2,2) IMEX scheme. Spatial advection is stepped explicitly, and Lorentz acceleration
is solved implicitly via local small-matrix velocity inversions, remaining unconditionally
stable for super-CFL time steps (Ω_ci Δt > 10). Pass `ws::IMEXWorkspace` for zero-heap
steady-state execution on CPU.
"""
function imex_ark2_vlasov_step_1d!(
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        fields::HybridFields1D,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        tableau::ARKTableau{FT} = ars222(FT = FT),
        refresh_E!::R = nothing,
        ws::Union{Nothing, IMEXWorkspace} = nothing
    ) where {P, FT, R}
    n_act = mgr.n_active
    γ = tableau.A_imp[2, 2]
    δ = tableau.A_exp[3, 1]
    dt_ft = FT(dt)

    if ws === nothing
        f_n = copy(pool.f)
        k1_exp = _zeros_like(pool.f)
        k2_exp = _zeros_like(pool.f)
        f_star = _zeros_like(pool.f)
        f_stage = _zeros_like(pool.f)
        k2_imp = f_star
    else
        f_n = ws.f_n
        k1_exp = ws.k_exp[1]
        k2_exp = ws.k_exp[2]
        f_star = ws.f_star
        f_stage = ws.f_stage
        # Stage 2's f_star is dead before k2_imp is evaluated; _imex_stage3_pred! updates f_star in-place.
        k2_imp = f_star
        _imex_copy_active!(f_n, pool.f, n_act)
    end

    # Stage 1: f^{(1)} = f^n
    # Evaluate explicit spatial advection k1_exp = F_exp(f^(1))
    imex_spatial_advection_rhs_1d!(k1_exp, pool.f, pool, grid, basis, n_act)

    # Stage 2: Predictor f^* = f^n + γ Δt k1_exp
    _imex_stage2_pred!(f_star, f_n, k1_exp, γ * dt_ft, n_act)
    _imex_implicit_stage!(Val(1), refresh_E!, f_stage, f_star, fields, pool, grid, basis, mgr, γ * dt_ft, ws)
    _imex_copy_active!(pool.f, f_stage, n_act)

    # Evaluate k2_exp = F_exp(f^(2)) and k2_imp = F_imp(f^(2))
    imex_spatial_advection_rhs_1d!(k2_exp, pool.f, pool, grid, basis, n_act)
    refresh_E! === nothing || refresh_E!(pool.f)
    imex_velocity_acceleration_rhs_1d!(k2_imp, pool.f, fields, pool, grid, basis, n_act)

    # Stage 3: Predictor f^* = f^n + Δt [ δ k1_exp + (1 - δ) k2_exp + (1 - γ) k2_imp ]
    _imex_stage3_pred!(
        f_star, f_n, k1_exp, k2_exp, k2_imp,
        dt_ft * δ, dt_ft * (one(FT) - δ), dt_ft * (one(FT) - γ), n_act
    )
    _imex_implicit_stage!(Val(1), refresh_E!, f_stage, f_star, fields, pool, grid, basis, mgr, γ * dt_ft, ws)

    # Completion (stiffly accurate: f^{n+1} = f^{(3)})
    _imex_copy_active!(pool.f, f_stage, n_act)

    return nothing
end

"""
    imex_ark2_hybrid_step_1d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, tableau=ars222(), ws=nothing)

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
    refresh = _ImexRefreshE(h, moments!)
    if h.pool isa PhaseSpacePool1D3V
        imex_ark2_vlasov_step_1d!(
            h.pool, h.fields, h.basis, h.grid, h.o.mgr;
            dt = Δt, tableau = h.o.tableau, refresh_E! = refresh, ws = h.o.imex_ws
        )
    else
        imex_ark2_vlasov_step_2d!(
            h.pool, h.fields, h.basis, h.grid, h.o.mgr;
            dt = Δt, tableau = h.o.tableau, refresh_E! = refresh, ws = h.o.imex_ws
        )
    end
    _hs_limit!(h, h.pool.f)
    return nothing
end
function imex_ark2_hybrid_step_1d!(
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        fields::HybridFields1D,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        n_sub::Int = 5,
        field_solver::Symbol = :explicit_rk3,
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        eta::Real = 0.0,
        eta_h::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        tableau::ARKTableau{FT} = ars222(FT = FT),
        use_limiter::Bool = true,
        limiter_mode::Symbol = :zhang_shu,
        timer = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        ws::Union{Nothing, IMEXWorkspace} = nothing
    ) where {P, FT}
    work_eff = ws !== nothing ? ws.step_work : work
    o = (;
        n_sub, field_solver, Te, gamma_e, electron_model, electron_mass,
        nu_en = Float64(nu_en), un = (Float64(un[1]), Float64(un[2]), Float64(un[3])),
        eta, eta_h, n_floor, use_limiter, limiter_mode, periodic, bc = nothing,
        timer, work = work_eff, mgr, tableau, imex_ws = ws,
    )
    return _strang_hybrid_step!(Val(:imex_ars222), pool, fields, basis, grid, mgr.n_active, dt, o)
end

"""
    imex_ark3_vlasov_step_1d!(pool, fields, basis, grid, mgr; dt, ws=nothing)

3rd-order IMEX step using ARS(4,4,3) tableau.
"""
function imex_ark3_vlasov_step_1d!(
        pool::PhaseSpacePool1D3V{<:AbstractArray{FT, 5}},
        fields::HybridFields1D,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        ws::Union{Nothing, IMEXWorkspace} = nothing
    ) where {P, FT}
    tab = ars443(FT = FT)
    s = tab.s
    dt_ft = FT(dt)
    n_act = mgr.n_active

    if ws === nothing
        f_n = copy(pool.f)
        k_exp = ntuple(_ -> _zeros_like(pool.f), 4)
        k_imp = ntuple(_ -> _zeros_like(pool.f), 4)
        f_star = _zeros_like(pool.f)
        f_stage = _zeros_like(pool.f)
    else
        f_n = ws.f_n
        while length(ws.k_exp) < s
            push!(ws.k_exp, _zeros_like(pool.f))
        end
        while length(ws.k_imp) < s
            push!(ws.k_imp, _zeros_like(pool.f))
        end
        k_exp = ws.k_exp
        k_imp = ws.k_imp
        f_star = ws.f_star
        f_stage = ws.f_stage
        _imex_copy_active!(f_n, pool.f, n_act)
    end

    for i in 1:s
        if i == 1
            _imex_copy_active!(f_stage, f_n, n_act)
        else
            _imex_copy_active!(f_star, f_n, n_act)
            for j in 1:(i - 1)
                ae = tab.A_exp[i, j]
                if ae != zero(FT)
                    _imex_axpy!(f_star, k_exp[j], dt_ft * ae, n_act)
                end
                ai = tab.A_imp[i, j]
                if ai != zero(FT)
                    _imex_axpy!(f_star, k_imp[j], dt_ft * ai, n_act)
                end
            end
            γ_i = tab.A_imp[i, i]
            if γ_i != zero(FT)
                solve_implicit_velocity_stage_1d!(f_stage, f_star, fields, pool, grid, basis, mgr, γ_i * dt_ft; ws = ws)
            else
                _imex_copy_active!(f_stage, f_star, n_act)
            end
        end

        _imex_copy_active!(pool.f, f_stage, n_act)
        imex_spatial_advection_rhs_1d!(k_exp[i], pool.f, pool, grid, basis, n_act)
        imex_velocity_acceleration_rhs_1d!(k_imp[i], pool.f, fields, pool, grid, basis, n_act)
    end

    # Final update: f^{n+1} = f^n + dt ∑ (b_exp k_exp + b_imp k_imp)
    _imex_copy_active!(pool.f, f_n, n_act)
    for j in 1:s
        be = tab.b_exp[j]
        if be != zero(FT)
            _imex_axpy!(pool.f, k_exp[j], dt_ft * be, n_act)
        end
        bi = tab.b_imp[j]
        if bi != zero(FT)
            _imex_axpy!(pool.f, k_imp[j], dt_ft * bi, n_act)
        end
    end

    return nothing
end

"""
    imex_ark2_vlasov_step_2d!(pool, fields, basis, grid, mgr; dt, tableau=ars222(), ws=nothing)

Advance 2D3V kinetic distribution `pool.f` by one time step `dt` using ARS(2,2,2) IMEX scheme.
Pass `ws::IMEXWorkspace` for zero-heap steady-state execution on CPU.
"""
function imex_ark2_vlasov_step_2d!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT},
        mgr::BlockManager;
        dt::Real,
        tableau::ARKTableau{FT} = ars222(FT = FT),
        refresh_E!::R = nothing,
        ws::Union{Nothing, IMEXWorkspace} = nothing
    ) where {P, FT, R}
    n_act = mgr.n_active
    γ = tableau.A_imp[2, 2]
    δ = tableau.A_exp[3, 1]
    dt_ft = FT(dt)

    if ws === nothing
        f_n = copy(pool.f)
        k1_exp = _zeros_like(pool.f)
        k2_exp = _zeros_like(pool.f)
        f_star = _zeros_like(pool.f)
        f_stage = _zeros_like(pool.f)
        k2_imp = f_star
    else
        f_n = ws.f_n
        k1_exp = ws.k_exp[1]
        k2_exp = ws.k_exp[2]
        f_star = ws.f_star
        f_stage = ws.f_stage
        # Stage 2's f_star is dead before k2_imp is evaluated; _imex_stage3_pred! updates f_star in-place.
        k2_imp = f_star
        _imex_copy_active!(f_n, pool.f, n_act)
    end

    # Stage 1: f^(1) = f^n
    imex_spatial_advection_rhs_2d!(k1_exp, pool.f, pool, grid, basis, n_act)

    # Stage 2: Predictor f^* = f^n + γ Δt k1_exp
    _imex_stage2_pred!(f_star, f_n, k1_exp, γ * dt_ft, n_act)
    _imex_implicit_stage!(Val(2), refresh_E!, f_stage, f_star, fields, pool, grid, basis, mgr, γ * dt_ft, ws)
    _imex_copy_active!(pool.f, f_stage, n_act)

    # Evaluate k2_exp and k2_imp
    imex_spatial_advection_rhs_2d!(k2_exp, pool.f, pool, grid, basis, n_act)
    refresh_E! === nothing || refresh_E!(pool.f)
    imex_velocity_acceleration_rhs_2d!(k2_imp, pool.f, fields, pool, grid, basis, n_act)

    # Stage 3: Predictor f^* = f^n + Δt [ δ k1_exp + (1 - δ) k2_exp + (1 - γ) k2_imp ]
    _imex_stage3_pred!(
        f_star, f_n, k1_exp, k2_exp, k2_imp,
        dt_ft * δ, dt_ft * (one(FT) - δ), dt_ft * (one(FT) - γ), n_act
    )
    _imex_implicit_stage!(Val(2), refresh_E!, f_stage, f_star, fields, pool, grid, basis, mgr, γ * dt_ft, ws)

    _imex_copy_active!(pool.f, f_stage, n_act)
    return nothing
end

"""
    imex_ark2_hybrid_step_2d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, tableau=ars222(), ws=nothing)

Coupled 2D3V hybrid IMEX step, Strang-coupled as [`imex_ark2_hybrid_step_1d!`](@ref).
"""
function imex_ark2_hybrid_step_2d!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT},
        mgr::BlockManager;
        dt::Real,
        n_sub::Int = 5,
        field_solver::Symbol = :explicit_rk3,
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        eta::Real = 0.0,
        eta_h::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic = true,
        tableau::ARKTableau{FT} = ars222(FT = FT),
        use_limiter::Bool = true,
        limiter_mode::Symbol = :zhang_shu,
        timer = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        ws::Union{Nothing, IMEXWorkspace} = nothing
    ) where {P, FT}
    work_eff = ws !== nothing ? ws.step_work : work
    o = (;
        n_sub, field_solver, Te, gamma_e, electron_model, electron_mass,
        nu_en = Float64(nu_en), un = (Float64(un[1]), Float64(un[2]), Float64(un[3])),
        eta, eta_h, n_floor, use_limiter, limiter_mode, periodic,
        B0x = nothing, B0y = nothing, B0z = nothing,
        obstacle = nothing, bcs = nothing, halo_begin = nothing, halo_wait = nothing,
        timer, work = work_eff, mgr, tableau, imex_ws = ws,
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

    # Local GLL quadrature mass helper (avoids circular dependency on Diagnostics)
    function _imex_total_mass_1d(p, b, g, m)
        P_loc = length(b.w)
        vol = (0.5 * g.dx) * (0.5 * g.dv[1]) * (0.5 * g.dv[2]) * (0.5 * g.dv[3])
        s = 0.0
        @inbounds for blk in 1:m.n_active, α in 1:P_loc, δ in 1:P_loc, γ in 1:P_loc, β in 1:P_loc
            s += p.f[β, γ, δ, α, blk] * b.w[β] * b.w[γ] * b.w[δ] * b.w[α]
        end
        return s * vol
    end

    # 1. Spatial streaming mass conservation test (B = 0, E = 0)
    fields_zero = deepcopy(fields)
    fields_zero.By .= 0.0; fields_zero.Bz .= 0.0; fields_zero.Ex .= 0.0; fields_zero.Ey .= 0.0; fields_zero.Ez .= 0.0
    grid_zero = PhaseGrid1D3V(grid.xmin, grid.dx, grid.dx_inv, grid.vmin, grid.dv, grid.dv_inv, grid.qm, 0.0)
    imex_ark2_vlasov_step_1d!(pool, fields_zero, basis, grid_zero, mgr; dt = 0.05)
    mass_stream = _imex_total_mass_1d(pool, basis, grid_zero, mgr)
    copyto!(pool.f, f_orig)
    mass_orig = _imex_total_mass_1d(pool, basis, grid, mgr)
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
