module CFLAlleviation

using KernelAbstractions
using StaticArrays
using ..BasisGLL: GLLBasis, GLLBasis4, gll_basis
using ..Grids: PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager
using ..Grids: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using ..KernelsVlasov: upwind_flux
using ..KernelsVlasov2D: vlasov_dg_stage_update_2d!
using ..KernelsVlasovCPU: _FORCE_KA_CPU
using ..Obstacles: _get_obstacle_spatial_mask
using ..TimerUtils: _host_array, @_cpu_batch, @_fma, @optional_timeit
using ..Workspace: StepWorkspace
using ..BackendServices: _sync_cpu_ka!
using ..TimeIntegration: ssp_rk2_lowstorage_hybrid_step_2d!, _strang_hybrid_step!,
    _hybrid_step_2d_n!, _hs_refresh_E!, _copy_active!,
    _hs_boundaries!, _hs_ohm!, _hs_post!, _hs_halo_begin, _hs_halo_wait,
    _hs_sync_B_tot!, _hs_limit!, _hs_limit_all!, _hs_copy_all!, _HS1, _HS2,
    _exb_drift_3, _v_abs_max
import ..TimeIntegration: _hs_vlasov_flow!

export VelocityShells, classify_velocity_shells,
    lagrange4, rodrigues_rotate,
    vlasov_dg_stage_update_subset!, vlasov_dg_stage_update_subset_2d!,
    lts_vlasov_step_1d!, lts_hybrid_step_1d!,
    lts_vlasov_step_2d!, lts_hybrid_step_2d!,
    boris_rotation_step_1d!, boris_strang_step_1d!, boris_hybrid_step_1d!,
    boris_rotation_step_2d!, boris_strang_step_2d!, boris_hybrid_step_2d!,
    boris_rotation_step_3d!

"""
    VelocityShells{AI <: AbstractVector{Int32}}

Data structure partitioning phase-space blocks into velocity shells:
- `core_blocks`: Low-velocity thermal core blocks evolved with macro step Δt
- `tail_blocks`: High-velocity tail blocks evolved with subcycled local steps Δt / 2
"""
struct VelocityShells{AI <: AbstractVector{Int32}}
    core_blocks::AI
    tail_blocks::AI
    n_core::Int
    n_tail::Int
    r_core::Float64
end

"""
    classify_velocity_shells(grid::PhaseGrid1D3V, pool::PhaseSpacePool1D3V, mgr::BlockManager; r_core=1.5)

Classify active velocity blocks in 1D3V phase space into core (|v| <= r_core) and tail (|v| > r_core).
"""
function classify_velocity_shells(grid::PhaseGrid1D3V{FT}, pool::PhaseSpacePool1D3V, mgr::BlockManager; r_core::Real = 1.5) where {FT}
    coords_h = _host_array(pool.block_coords)
    n_active = mgr.n_active
    core = Int32[]
    tail = Int32[]
    r_core_sq = FT(r_core)^2

    for b in 1:n_active
        ivx = coords_h[2, b]
        ivy = coords_h[3, b]
        ivz = coords_h[4, b]

        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx) - FT(0.5))
        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy) - FT(0.5))
        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz) - FT(0.5))

        r_sq = vx^2 + vy^2 + vz^2
        if r_sq <= r_core_sq
            push!(core, Int32(b))
        else
            push!(tail, Int32(b))
        end
    end

    backend = get_backend(pool.f)
    if backend isa CPU
        return VelocityShells(core, tail, length(core), length(tail), Float64(r_core))
    end
    core_dev = KernelAbstractions.allocate(backend, Int32, length(core))
    tail_dev = KernelAbstractions.allocate(backend, Int32, length(tail))
    copyto!(core_dev, core)
    copyto!(tail_dev, tail)

    return VelocityShells(core_dev, tail_dev, length(core), length(tail), Float64(r_core))
end

"""
    classify_velocity_shells(grid::PhaseGrid2D3V, pool::PhaseSpacePool2D3V, mgr::BlockManager; r_core=1.5)

Classify active velocity blocks in 2D3V phase space into core (|v| <= r_core) and tail (|v| > r_core).
"""
function classify_velocity_shells(grid::PhaseGrid2D3V{FT}, pool::PhaseSpacePool2D3V, mgr::BlockManager; r_core::Real = 1.5) where {FT}
    coords_h = _host_array(pool.block_coords)
    n_active = mgr.n_active
    core = Int32[]
    tail = Int32[]
    r_core_sq = FT(r_core)^2

    for b in 1:n_active
        ivx = coords_h[3, b]
        ivy = coords_h[4, b]
        ivz = coords_h[5, b]

        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx) - FT(0.5))
        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy) - FT(0.5))
        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz) - FT(0.5))

        r_sq = vx^2 + vy^2 + vz^2
        if r_sq <= r_core_sq
            push!(core, Int32(b))
        else
            push!(tail, Int32(b))
        end
    end

    backend = get_backend(pool.f)
    if backend isa CPU
        return VelocityShells(core, tail, length(core), length(tail), Float64(r_core))
    end
    core_dev = KernelAbstractions.allocate(backend, Int32, length(core))
    tail_dev = KernelAbstractions.allocate(backend, Int32, length(tail))
    copyto!(core_dev, core)
    copyto!(tail_dev, tail)

    return VelocityShells(core_dev, tail_dev, length(core), length(tail), Float64(r_core))
end

# --- Subsection: 1D3V Multi-Rate Subset Stage Update Kernels ---

@inline function _cpu_vlasov_subset_block_1d!(
        b::Int,
        dest::AbstractArray{FT, 5},
        f_src::AbstractArray{FT, 5},
        f_base::AbstractArray{FT, 5},
        c_base::FT,
        c_src::FT,
        c_dt::FT,
        Ex, Ey, Ez, By, Bz,
        block_coords,
        neighbors,
        f_bc_left,
        f_bc_right,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid1D3V{FT}
    ) where {P, FT}
    @inbounds begin
        ix = Int(block_coords[1, b])
        ivx = Int(block_coords[2, b])
        ivy = Int(block_coords[3, b])
        ivz = Int(block_coords[4, b])

        ξ = basis.ξ
        Dw = basis.D_weak
        winv = basis.w_inv
        half = FT(0.5)
        qm = grid.qm
        bx = grid.Bx
        nb_px = Int(neighbors[3, b]); nb_mx = Int(neighbors[4, b])
        nb_py = Int(neighbors[5, b]); nb_my = Int(neighbors[6, b])
        nb_pz = Int(neighbors[7, b]); nb_mz = Int(neighbors[8, b])
        nb_xr = Int(neighbors[1, b]); nb_xl = Int(neighbors[2, b])

        s2_x = FT(2) * grid.dx_inv
        s2_vx = FT(2) * grid.dv_inv[1]
        s2_vy = FT(2) * grid.dv_inv[2]
        s2_vz = FT(2) * grid.dv_inv[3]

        for α in 1:P
            ex = FT(Ex[α, ix]); ey = FT(Ey[α, ix]); ez = FT(Ez[α, ix])
            by = FT(By[α, ix]); bz = FT(Bz[α, ix])
            for δ in 1:P
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                for γ in 1:P
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                    ax = qm * @_fma(ex + vy * bz - vz * by)
                    for β in 1:P
                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                        ay = qm * @_fma(ey + vz * bx - vx * bz)
                        az = qm * @_fma(ez + vx * by - vy * bx)

                        Lvx = zero(FT)
                        Lvy = zero(FT)
                        Lvz = zero(FT)
                        Lx = zero(FT)
                        @_fma for m in 1:P
                            Lvx += Dw[β, m] * ax * f_src[m, γ, δ, α, b]
                            Lvy += Dw[γ, m] * ay * f_src[β, m, δ, α, b]
                            Lvz += Dw[δ, m] * az * f_src[β, γ, m, α, b]
                            Lx += Dw[α, m] * vx * f_src[β, γ, δ, m, b]
                        end

                        f_cur = f_src[β, γ, δ, α, b]
                        if β == P
                            fp = nb_px == 0 ? zero(FT) : f_src[1, γ, δ, α, nb_px]
                            Lvx = @_fma(Lvx + upwind_flux(ax, f_cur, fp) * winv[P])
                        elseif β == 1
                            fm = nb_mx == 0 ? zero(FT) : f_src[P, γ, δ, α, nb_mx]
                            Lvx = @_fma(Lvx - upwind_flux(ax, fm, f_cur) * winv[1])
                        end

                        if γ == P
                            fp = nb_py == 0 ? zero(FT) : f_src[β, 1, δ, α, nb_py]
                            Lvy = @_fma(Lvy + upwind_flux(ay, f_cur, fp) * winv[P])
                        elseif γ == 1
                            fm = nb_my == 0 ? zero(FT) : f_src[β, P, δ, α, nb_my]
                            Lvy = @_fma(Lvy - upwind_flux(ay, fm, f_cur) * winv[1])
                        end

                        if δ == P
                            fp = nb_pz == 0 ? zero(FT) : f_src[β, γ, 1, α, nb_pz]
                            Lvz = @_fma(Lvz + upwind_flux(az, f_cur, fp) * winv[P])
                        elseif δ == 1
                            fm = nb_mz == 0 ? zero(FT) : f_src[β, γ, P, α, nb_mz]
                            Lvz = @_fma(Lvz - upwind_flux(az, fm, f_cur) * winv[1])
                        end

                        if α == P
                            fp = nb_xr > 0 ? f_src[β, γ, δ, 1, nb_xr] : (nb_xr < 0 ? f_bc_right[β, γ, δ, -nb_xr] : zero(FT))
                            Lx = @_fma(Lx + upwind_flux(vx, f_cur, fp) * winv[P])
                        elseif α == 1
                            fm = nb_xl > 0 ? f_src[β, γ, δ, P, nb_xl] : (nb_xl < 0 ? f_bc_left[β, γ, δ, -nb_xl] : zero(FT))
                            Lx = @_fma(Lx - upwind_flux(vx, fm, f_cur) * winv[1])
                        end

                        val_rhs = -@_fma(s2_x * Lx + s2_vx * Lvx + s2_vy * Lvy + s2_vz * Lvz)
                        dest[β, γ, δ, α, b] = @_fma(c_base * f_base[β, γ, δ, α, b] + c_src * f_cur + c_dt * val_rhs)
                    end
                end
            end
        end
    end
    return nothing
end

# Degree-specialized LTS subset-stage kernel.  The launch geometry is a compile-time
# constant, so the degree has to be substituted at parse time.
macro _vlasov_subset_kernels(P)
    P isa Integer || error("@_vlasov_subset_kernels requires an integer literal")
    kname = Symbol("vlasov_dg_stage_subset_kernel_", P)
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    dest,
                    @Const(f_src),
                    @Const(f_base),
                    c_base::FT,
                    c_src::FT,
                    c_dt::FT,
                    @Const(subset_indices),
                    @Const(Ex),
                    @Const(Ey),
                    @Const(Ez),
                    @Const(By),
                    @Const(Bz),
                    @Const(block_coords),
                    @Const(neighbors),
                    @Const(f_bc_left),
                    @Const(f_bc_right),
                    basis::GLLBasis{$P, FT},
                    grid::PhaseGrid1D3V{FT}
                ) where {FT}
                β, γ, δ, α = @index(Local, NTuple)
                subset_idx = @index(Group, Linear)

                sh = @localmem FT ($P, $P, $P, $P)
                @inbounds sh[β, γ, δ, α] = f_src[β, γ, δ, α, subset_indices[subset_idx]]
                @synchronize

                @inbounds begin
                    # Derived after the barrier: KernelAbstractions 0.9's CPU backend does not carry
                    # plain variables across `@synchronize` (indices from `@index` are re-derived).
                    b = subset_indices[subset_idx]
                    ix = block_coords[1, b]
                    ivx = block_coords[2, b]
                    ivy = block_coords[3, b]
                    ivz = block_coords[4, b]

                    ξ = basis.ξ
                    Dw = basis.D_weak
                    winv = basis.w_inv

                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                    ex = FT(Ex[α, ix]); ey = FT(Ey[α, ix]); ez = FT(Ez[α, ix])
                    by = FT(By[α, ix]); bz = FT(Bz[α, ix]); bx = grid.Bx

                    ax = grid.qm * (ex + vy * bz - vz * by)
                    ay = grid.qm * (ey + vz * bx - vx * bz)
                    az = grid.qm * (ez + vx * by - vy * bx)

                    Lvx = zero(FT)
                    for m in 1:$P
                        Lvx += Dw[β, m] * ax * sh[m, γ, δ, α]
                    end

                    Lvy = zero(FT)
                    for m in 1:$P
                        Lvy += Dw[γ, m] * ay * sh[β, m, δ, α]
                    end

                    Lvz = zero(FT)
                    for m in 1:$P
                        Lvz += Dw[δ, m] * az * sh[β, γ, m, α]
                    end

                    Lx = zero(FT)
                    for m in 1:$P
                        Lx += Dw[α, m] * vx * sh[β, γ, δ, m]
                    end

                    if β == $P
                        nb = neighbors[3, b]
                        fp = nb == 0 ? zero(FT) : f_src[1, γ, δ, α, nb]
                        flux_R = upwind_flux(ax, sh[$P, γ, δ, α], fp)
                        Lvx += flux_R * winv[$P]
                    elseif β == 1
                        nb = neighbors[4, b]
                        fm = nb == 0 ? zero(FT) : f_src[$P, γ, δ, α, nb]
                        flux_L = upwind_flux(ax, fm, sh[1, γ, δ, α])
                        Lvx -= flux_L * winv[1]
                    end

                    if γ == $P
                        nb = neighbors[5, b]
                        fp = nb == 0 ? zero(FT) : f_src[β, 1, δ, α, nb]
                        flux_R = upwind_flux(ay, sh[β, $P, δ, α], fp)
                        Lvy += flux_R * winv[$P]
                    elseif γ == 1
                        nb = neighbors[6, b]
                        fm = nb == 0 ? zero(FT) : f_src[β, $P, δ, α, nb]
                        flux_L = upwind_flux(ay, fm, sh[β, 1, δ, α])
                        Lvy -= flux_L * winv[1]
                    end

                    if δ == $P
                        nb = neighbors[7, b]
                        fp = nb == 0 ? zero(FT) : f_src[β, γ, 1, α, nb]
                        flux_R = upwind_flux(az, sh[β, γ, $P, α], fp)
                        Lvz += flux_R * winv[$P]
                    elseif δ == 1
                        nb = neighbors[8, b]
                        fm = nb == 0 ? zero(FT) : f_src[β, γ, $P, α, nb]
                        flux_L = upwind_flux(az, fm, sh[β, γ, 1, α])
                        Lvz -= flux_L * winv[1]
                    end

                    if α == $P
                        nb = neighbors[1, b]
                        fp = nb > 0 ? f_src[β, γ, δ, 1, nb] : (nb < 0 ? f_bc_right[β, γ, δ, -nb] : zero(FT))
                        flux_R = upwind_flux(vx, sh[β, γ, δ, $P], fp)
                        Lx += flux_R * winv[$P]
                    elseif α == 1
                        nb = neighbors[2, b]
                        fm = nb > 0 ? f_src[β, γ, δ, $P, nb] : (nb < 0 ? f_bc_left[β, γ, δ, -nb] : zero(FT))
                        flux_L = upwind_flux(vx, fm, sh[β, γ, δ, 1])
                        Lx -= flux_L * winv[1]
                    end

                    val_rhs = -(
                        FT(2) * grid.dx_inv * Lx +
                            FT(2) * grid.dv_inv[1] * Lvx +
                            FT(2) * grid.dv_inv[2] * Lvy +
                            FT(2) * grid.dv_inv[3] * Lvz
                    )

                    dest[β, γ, δ, α, b] = c_base * f_base[β, γ, δ, α, b] + c_src * f_src[β, γ, δ, α, b] + c_dt * val_rhs
                end
            end

            function vlasov_dg_stage_update_subset!(
                    dest, f_src, f_base, c_base::Real, c_src::Real, c_dt::Real,
                    subset_indices::AbstractVector{Int32}, pool::PhaseSpacePool1D3V,
                    fields::HybridFields1D, basis::GLLBasis{$P, FT}, grid::PhaseGrid1D3V{FT}
                ) where {FT}
                dest === f_src && throw(ArgumentError("fused stage update cannot run in place: `dest` and `f_src` must be distinct arrays"))
                n_sub = length(subset_indices)
                n_sub == 0 && return nothing
                if dest isa Array && !_FORCE_KA_CPU[]
                    c_b = FT(c_base); c_s = FT(c_src); c_d = FT(c_dt)
                    Ex_a = fields.Ex; Ey_a = fields.Ey; Ez_a = fields.Ez
                    By_a = fields.By; Bz_a = fields.Bz
                    bc_coords = pool.block_coords; nbrs = pool.neighbors
                    fbl = pool.f_bc_left; fbr = pool.f_bc_right
                    @_cpu_batch for idx in 1:n_sub
                        @inbounds _cpu_vlasov_subset_block_1d!(
                            Int(subset_indices[idx]), dest, f_src, f_base, c_b, c_s, c_d,
                            Ex_a, Ey_a, Ez_a, By_a, Bz_a, bc_coords, nbrs, fbl, fbr, basis, grid
                        )
                    end
                    return nothing
                end
                backend = get_backend(pool.f)
                kernel! = $(kname)(backend, ($P, $P, $P, $P))
                kernel!(
                    dest, f_src, f_base, FT(c_base), FT(c_src), FT(c_dt), subset_indices,
                    fields.Ex, fields.Ey, fields.Ez, fields.By, fields.Bz,
                    pool.block_coords, pool.neighbors, pool.f_bc_left, pool.f_bc_right,
                    basis, grid; ndrange = ($P, $P, $P, $P * n_sub)
                )
                return nothing
            end
        end
    )
end

@_vlasov_subset_kernels 2
@_vlasov_subset_kernels 3
@_vlasov_subset_kernels 4
@_vlasov_subset_kernels 5

const vlasov_dg_stage_subset_kernel! = vlasov_dg_stage_subset_kernel_4

@noinline _throw_lts_rhs_missing() = throw(ArgumentError("LTS needs `pool.rhs` as a staging register; build the pool with `low_storage = false`"))

function _copy_blocks!(dst::Array{FT, 5}, src::Array{FT, 5}, blocks::AbstractVector{<:Integer}) where {FT}
    nb = length(blocks)
    nb == 0 && return nothing
    length(src) == 0 && _throw_lts_rhs_missing()
    n1, n2, n3, n4, _ = size(dst)
    @_cpu_batch for idx in 1:nb
        @inbounds begin
            blk = Int(blocks[idx])
            for i4 in 1:n4, i3 in 1:n3, i2 in 1:n2, i1 in 1:n1
                dst[i1, i2, i3, i4, blk] = src[i1, i2, i3, i4, blk]
            end
        end
    end
    return nothing
end

function _copy_blocks!(dst::Array{FT, 6}, src::Array{FT, 6}, blocks::AbstractVector{<:Integer}) where {FT}
    nb = length(blocks)
    nb == 0 && return nothing
    length(src) == 0 && _throw_lts_rhs_missing()
    n1, n2, n3, n4, n5, _ = size(dst)
    @_cpu_batch for idx in 1:nb
        @inbounds begin
            blk = Int(blocks[idx])
            for i5 in 1:n5, i4 in 1:n4, i3 in 1:n3, i2 in 1:n2, i1 in 1:n1
                dst[i1, i2, i3, i4, i5, blk] = src[i1, i2, i3, i4, i5, blk]
            end
        end
    end
    return nothing
end

function _copy_blocks!(dst::Array{FT, 7}, src::Array{FT, 7}, blocks::AbstractVector{<:Integer}) where {FT}
    nb = length(blocks)
    nb == 0 && return nothing
    length(src) == 0 && _throw_lts_rhs_missing()
    n1, n2, n3, n4, n5, n6, _ = size(dst)
    @_cpu_batch for idx in 1:nb
        @inbounds begin
            blk = Int(blocks[idx])
            for i6 in 1:n6, i5 in 1:n5, i4 in 1:n4, i3 in 1:n3, i2 in 1:n2, i1 in 1:n1
                dst[i1, i2, i3, i4, i5, i6, blk] = src[i1, i2, i3, i4, i5, i6, blk]
            end
        end
    end
    return nothing
end

@inline function _copy_blocks!(dst, src, blocks)
    isempty(blocks) && return nothing
    length(src) == 0 && throw(ArgumentError("LTS needs `pool.rhs` as a staging register; build the pool with `low_storage = false`"))
    selectdim(dst, ndims(dst), blocks) .= selectdim(src, ndims(src), blocks)
    return nothing
end

# Velocity multi-rate step shared by `lts_vlasov_step_{1d,2d}!` and the LTS hybrid
# steps.  The tail takes two Heun steps of h = dt/2, the
# core one Heun step of dt, and each sees the other at the right time:
#
#   * the core takes its Heun predictor `fc = fⁿ + dt L(fⁿ)` first; the tail stages then
#     see core values linearly interpolated in time (fⁿ at t, (fⁿ + fc)/2 at t + h,
#     fc at t + dt), which are accurate to O(dt²);
#   * the core's corrector sees the tail's final values.
#
# With these neighbour states the shell interface is second order, like the shells.
# `pool.f` and `pool.rhs` swap roles so that every stage reads a register holding the
# state of *both* shells at that stage's time; no fourth register is needed.
#
# `refresh!(arr)` is called before every stage that evaluates the operator at a new
# state, with the register holding it, so a hybrid step can re-evaluate E from that
# state's moments.  The pure Vlasov step passes a no-op.
#
# Earlier versions froze each shell's neighbours at fⁿ (first-order interface), and
# before that used dt/2 then dt in the two tail stages, advancing the tail by (3/4) dt.
_no_refresh(_) = nothing

function _lts_step!(update!::U, pool, fields, basis, grid, shells, Δt::FT, refresh!::R = _no_refresh) where {U, FT, R}
    f, f0, r = pool.f, pool.f0, pool.rhs
    tail, core = shells.tail_blocks, shells.core_blocks
    h = Δt / 2
    _copy_active!(f0, f, size(f, ndims(f)))

    # Core predictor at t + dt (E from fⁿ), and the core midpoint for the tail.
    update!(r, f0, f0, one(FT), zero(FT), Δt, core, pool, fields, basis, grid)            # r[core] = fc
    _mid_blocks!(f, f0, r, core)                                                           # f[core] = (fⁿ + fc)/2

    # Tail, first Heun step: t -> t + h.
    update!(f, f0, f0, one(FT), zero(FT), h, tail, pool, fields, basis, grid)              # f = (tail predictor, core midpoint)
    refresh!(f)
    update!(r, f, f0, FT(0.5), FT(0.5), FT(0.5) * h, tail, pool, fields, basis, grid)      # r[tail] = tail(t + h)
    _copy_blocks!(f, r, tail)                                                              # f = (tail(t + h), core midpoint)

    # Tail, second Heun step: t + h -> t + dt.
    refresh!(f)
    update!(r, f, f, zero(FT), one(FT), h, tail, pool, fields, basis, grid)                # r = (tail predictor, fc)
    refresh!(r)
    update!(f, r, f, FT(0.5), FT(0.5), FT(0.5) * h, tail, pool, fields, basis, grid)       # f[tail] = tail(t + dt)

    # Core corrector, seeing the final tail.
    _copy_blocks!(r, f, tail)                                                              # r = (tail(t + dt), fc)
    refresh!(r)
    update!(f, r, f0, FT(0.5), FT(0.5), FT(0.5) * Δt, core, pool, fields, basis, grid)     # f[core] = core(t + dt)
    return nothing
end

function _mid_blocks!(dst::Array{FT, 5}, a::Array{FT, 5}, b_arr::Array{FT, 5}, blocks::AbstractVector{<:Integer}) where {FT}
    nb = length(blocks)
    nb == 0 && return nothing
    n1, n2, n3, n4, _ = size(dst)
    half = FT(0.5)
    @_cpu_batch for idx in 1:nb
        @inbounds begin
            blk = Int(blocks[idx])
            for i4 in 1:n4, i3 in 1:n3, i2 in 1:n2, i1 in 1:n1
                dst[i1, i2, i3, i4, blk] = half * (a[i1, i2, i3, i4, blk] + b_arr[i1, i2, i3, i4, blk])
            end
        end
    end
    return nothing
end

function _mid_blocks!(dst::Array{FT, 6}, a::Array{FT, 6}, b_arr::Array{FT, 6}, blocks::AbstractVector{<:Integer}) where {FT}
    nb = length(blocks)
    nb == 0 && return nothing
    n1, n2, n3, n4, n5, _ = size(dst)
    half = FT(0.5)
    @_cpu_batch for idx in 1:nb
        @inbounds begin
            blk = Int(blocks[idx])
            for i5 in 1:n5, i4 in 1:n4, i3 in 1:n3, i2 in 1:n2, i1 in 1:n1
                dst[i1, i2, i3, i4, i5, blk] = half * (a[i1, i2, i3, i4, i5, blk] + b_arr[i1, i2, i3, i4, i5, blk])
            end
        end
    end
    return nothing
end

function _mid_blocks!(dst::Array{FT, 7}, a::Array{FT, 7}, b_arr::Array{FT, 7}, blocks::AbstractVector{<:Integer}) where {FT}
    nb = length(blocks)
    nb == 0 && return nothing
    n1, n2, n3, n4, n5, n6, _ = size(dst)
    half = FT(0.5)
    @_cpu_batch for idx in 1:nb
        @inbounds begin
            blk = Int(blocks[idx])
            for i6 in 1:n6, i5 in 1:n5, i4 in 1:n4, i3 in 1:n3, i2 in 1:n2, i1 in 1:n1
                dst[i1, i2, i3, i4, i5, i6, blk] = half * (a[i1, i2, i3, i4, i5, i6, blk] + b_arr[i1, i2, i3, i4, i5, i6, blk])
            end
        end
    end
    return nothing
end

@inline function _mid_blocks!(dst, a, b, blocks)
    isempty(blocks) && return nothing
    selectdim(dst, ndims(dst), blocks) .= (selectdim(a, ndims(a), blocks) .+ selectdim(b, ndims(b), blocks)) ./ 2
    return nothing
end

"""
    lts_vlasov_step_1d!(pool, fields, basis, grid, shells; dt)

Advance 1D3V Vlasov distribution function using Velocity Multi-Rate LTS: two Heun
substeps of `dt/2` on the tail shell, one Heun step of `dt` on the core shell, each seeing
the other shell at the right time (interpolated core, final tail), so the step is second
order including the shell interface.  Needs `pool.rhs`.
"""
function lts_vlasov_step_1d!(
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D,
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        shells::VelocityShells;
        dt::Real
    ) where {FT}
    _lts_step!(vlasov_dg_stage_update_subset!, pool, fields, basis, grid, shells, FT(dt))
    _sync_cpu_ka!(get_backend(pool.f))
    return nothing
end

"""
    lts_hybrid_step_1d!(pool, fields, basis, grid, mgr, shells; dt, n_sub=5, Te=0.0, eta=0.0)

Coupled 1D3V Hybrid step with Multi-Rate LTS in velocity space, Strang-coupled to the
subcycled field solver (field half step, LTS Vlasov step with E re-evaluated from the
moments of every stage's state, field half step).  Second order in `dt`.
"""

struct _LtsRefreshE{H, M}
    h::H
    moments!::M
end
@inline (r::_LtsRefreshE)(arr) = _hs_refresh_E!(r.h, r.moments!, arr)

# The Vlasov flow of the LTS hybrid step (see `_strang_hybrid_step!`).
function _hs_vlasov_flow!(::Val{:lts}, hs, moments!, Δt)
    h = only(hs)
    update! = h.pool isa PhaseSpacePool1D3V ? vlasov_dg_stage_update_subset! : vlasov_dg_stage_update_subset_2d!
    _lts_step!(update!, h.pool, h.fields, h.basis, h.grid, h.o.shells, Δt, _LtsRefreshE(h, moments!))
    return nothing
end
function lts_hybrid_step_1d!(
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D,
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager,
        shells::VelocityShells;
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
        use_limiter::Bool = false,
        limiter_mode::Symbol = :zhang_shu,
        periodic::Bool = true,
        timer = nothing,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FT}
    o = (;
        n_sub, field_solver, Te, gamma_e, electron_model, electron_mass,
        nu_en = Float64(nu_en), un = (Float64(un[1]), Float64(un[2]), Float64(un[3])),
        eta, eta_h, n_floor, use_limiter, limiter_mode, periodic, bc = nothing, timer, work = work, shells,
    )
    return _strang_hybrid_step!(Val(:lts), pool, fields, basis, grid, mgr.n_active, dt, o)
end

# --- Subsection: 2D3V Multi-Rate Subset Stage Update Kernels ---

@inline function _cpu_vlasov_subset_block_2d!(
        b::Int,
        dest::AbstractArray{FT, 6},
        f_src::AbstractArray{FT, 6},
        f_base::AbstractArray{FT, 6},
        c_base::FT,
        c_src::FT,
        c_dt::FT,
        Ex, Ey, Ez, Bx, By, Bz,
        block_coords,
        neighbors,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT}
    ) where {P, FT}
    @inbounds begin
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        ivx = Int(block_coords[3, b])
        ivy = Int(block_coords[4, b])
        ivz = Int(block_coords[5, b])

        ξ = basis.ξ
        Dw = basis.D_weak
        winv = basis.w_inv
        half = FT(0.5)
        qm = grid.qm

        nb_px = Int(neighbors[5, b]); nb_mx = Int(neighbors[6, b])
        nb_py = Int(neighbors[7, b]); nb_my = Int(neighbors[8, b])
        nb_pz = Int(neighbors[9, b]); nb_mz = Int(neighbors[10, b])
        nb_xr = Int(neighbors[1, b]); nb_xl = Int(neighbors[2, b])
        nb_yr = Int(neighbors[3, b]); nb_yl = Int(neighbors[4, b])

        s2_x = FT(2) * grid.dx_inv
        s2_y = FT(2) * grid.dy_inv
        s2_vx = FT(2) * grid.dv_inv[1]
        s2_vy = FT(2) * grid.dv_inv[2]
        s2_vz = FT(2) * grid.dv_inv[3]

        for ay in 1:P, ax in 1:P
            ex = FT(Ex[ax, ay, ix, iy]); ey = FT(Ey[ax, ay, ix, iy]); ez = FT(Ez[ax, ay, ix, iy])
            bx = FT(Bx[ax, ay, ix, iy]); by = FT(By[ax, ay, ix, iy]); bz = FT(Bz[ax, ay, ix, iy])
            for δ in 1:P
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                for γ in 1:P
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                    ax_acc = qm * @_fma(ex + vy * bz - vz * by)
                    for β in 1:P
                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                        ay_acc = qm * @_fma(ey + vz * bx - vx * bz)
                        az_acc = qm * @_fma(ez + vx * by - vy * bx)

                        Lx = zero(FT); Ly = zero(FT)
                        Lvx = zero(FT); Lvy = zero(FT); Lvz = zero(FT)
                        @_fma for m in 1:P
                            Lx += Dw[ax, m] * f_src[β, γ, δ, m, ay, b]
                            Lvx += Dw[β, m] * f_src[m, γ, δ, ax, ay, b]
                            Lvy += Dw[γ, m] * f_src[β, m, δ, ax, ay, b]
                            Lvz += Dw[δ, m] * f_src[β, γ, m, ax, ay, b]
                            Ly += Dw[ay, m] * f_src[β, γ, δ, ax, m, b]
                        end
                        Lx *= vx
                        Lvx *= ax_acc
                        Lvy *= ay_acc
                        Lvz *= az_acc
                        Ly *= vy

                        f_cur = f_src[β, γ, δ, ax, ay, b]
                        if β == P
                            fp = nb_px == 0 ? zero(FT) : f_src[1, γ, δ, ax, ay, nb_px]
                            Lvx = @_fma(Lvx + upwind_flux(ax_acc, f_cur, fp) * winv[P])
                        elseif β == 1
                            fm = nb_mx == 0 ? zero(FT) : f_src[P, γ, δ, ax, ay, nb_mx]
                            Lvx = @_fma(Lvx - upwind_flux(ax_acc, fm, f_cur) * winv[1])
                        end

                        if γ == P
                            fp = nb_py == 0 ? zero(FT) : f_src[β, 1, δ, ax, ay, nb_py]
                            Lvy = @_fma(Lvy + upwind_flux(ay_acc, f_cur, fp) * winv[P])
                        elseif γ == 1
                            fm = nb_my == 0 ? zero(FT) : f_src[β, P, δ, ax, ay, nb_my]
                            Lvy = @_fma(Lvy - upwind_flux(ay_acc, fm, f_cur) * winv[1])
                        end

                        if δ == P
                            fp = nb_pz == 0 ? zero(FT) : f_src[β, γ, 1, ax, ay, nb_pz]
                            Lvz = @_fma(Lvz + upwind_flux(az_acc, f_cur, fp) * winv[P])
                        elseif δ == 1
                            fm = nb_mz == 0 ? zero(FT) : f_src[β, γ, P, ax, ay, nb_mz]
                            Lvz = @_fma(Lvz - upwind_flux(az_acc, fm, f_cur) * winv[1])
                        end

                        if ax == P
                            fp = nb_xr > 0 ? f_src[β, γ, δ, 1, ay, nb_xr] : zero(FT)
                            Lx = @_fma(Lx + upwind_flux(vx, f_cur, fp) * winv[P])
                        elseif ax == 1
                            fm = nb_xl > 0 ? f_src[β, γ, δ, P, ay, nb_xl] : zero(FT)
                            Lx = @_fma(Lx - upwind_flux(vx, fm, f_cur) * winv[1])
                        end

                        if ay == P
                            fp = nb_yr > 0 ? f_src[β, γ, δ, ax, 1, nb_yr] : zero(FT)
                            Ly = @_fma(Ly + upwind_flux(vy, f_cur, fp) * winv[P])
                        elseif ay == 1
                            fm = nb_yl > 0 ? f_src[β, γ, δ, ax, P, nb_yl] : zero(FT)
                            Ly = @_fma(Ly - upwind_flux(vy, fm, f_cur) * winv[1])
                        end

                        val_rhs = -@_fma(s2_x * Lx + s2_y * Ly + s2_vx * Lvx + s2_vy * Lvy + s2_vz * Lvz)
                        dest[β, γ, δ, ax, ay, b] = @_fma(c_base * f_base[β, γ, δ, ax, ay, b] + c_src * f_cur + c_dt * val_rhs)
                    end
                end
            end
        end
    end
    return nothing
end

# Degree-specialized 2D LTS subset-stage kernel.  The launch geometry is a
# compile-time constant, so the degree has to be substituted at parse time.
macro _vlasov_subset_2d_kernels(P)
    P isa Integer || error("@_vlasov_subset_2d_kernels requires an integer literal")
    kname = Symbol("vlasov_dg_stage_subset_2d_kernel_", P)
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    dest,
                    @Const(f_src),
                    @Const(f_base),
                    c_base::FT,
                    c_src::FT,
                    c_dt::FT,
                    @Const(subset_indices),
                    @Const(Ex),
                    @Const(Ey),
                    @Const(Ez),
                    @Const(Bx),
                    @Const(By),
                    @Const(Bz),
                    @Const(block_coords),
                    @Const(neighbors),
                    basis::GLLBasis{$P, FT},
                    grid::PhaseGrid2D3V{FT}
                ) where {FT}
                β, γ, δ, ax = @index(Local, NTuple)
                subset_idx = @index(Group, Linear)
                sh = @localmem FT ($P, $P, $P, $P)

                for ay in 1:$P
                    @inbounds sh[β, γ, δ, ax] = f_src[β, γ, δ, ax, ay, subset_indices[subset_idx]]
                    @synchronize

                    @inbounds begin
                        # Derived after the barrier (KernelAbstractions 0.9 CPU scoping, see above).
                        b = subset_indices[subset_idx]
                        ix = block_coords[1, b]
                        iy = block_coords[2, b]
                        ivx = block_coords[3, b]
                        ivy = block_coords[4, b]
                        ivz = block_coords[5, b]

                        ξ = basis.ξ
                        Dw = basis.D_weak
                        winv = basis.w_inv

                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

                        ex = FT(Ex[ax, ay, ix, iy])
                        ey = FT(Ey[ax, ay, ix, iy])
                        ez = FT(Ez[ax, ay, ix, iy])
                        bx = FT(Bx[ax, ay, ix, iy])
                        by = FT(By[ax, ay, ix, iy])
                        bz = FT(Bz[ax, ay, ix, iy])

                        ax_acc = grid.qm * (ex + vy * bz - vz * by)
                        ay_acc = grid.qm * (ey + vz * bx - vx * bz)
                        az_acc = grid.qm * (ez + vx * by - vy * bx)

                        Lx = zero(FT)
                        Lvx = zero(FT)
                        Lvy = zero(FT)
                        Lvz = zero(FT)

                        for m in 1:$P
                            Lx += Dw[ax, m] * sh[β, γ, δ, m]
                            Lvx += Dw[β, m] * sh[m, γ, δ, ax]
                            Lvy += Dw[γ, m] * sh[β, m, δ, ax]
                            Lvz += Dw[δ, m] * sh[β, γ, m, ax]
                        end

                        Lx *= vx
                        Lvx *= ax_acc
                        Lvy *= ay_acc
                        Lvz *= az_acc

                        Ly = zero(FT)
                        for m in 1:$P
                            Ly += Dw[ay, m] * f_src[β, γ, δ, ax, m, b]
                        end
                        Ly *= vy

                        if β == $P
                            nb = neighbors[5, b]
                            fp = nb == 0 ? zero(FT) : f_src[1, γ, δ, ax, ay, nb]
                            Lvx += upwind_flux(ax_acc, sh[$P, γ, δ, ax], fp) * winv[$P]
                        elseif β == 1
                            nb = neighbors[6, b]
                            fm = nb == 0 ? zero(FT) : f_src[$P, γ, δ, ax, ay, nb]
                            Lvx -= upwind_flux(ax_acc, fm, sh[1, γ, δ, ax]) * winv[1]
                        end

                        if γ == $P
                            nb = neighbors[7, b]
                            fp = nb == 0 ? zero(FT) : f_src[β, 1, δ, ax, ay, nb]
                            Lvy += upwind_flux(ay_acc, sh[β, $P, δ, ax], fp) * winv[$P]
                        elseif γ == 1
                            nb = neighbors[8, b]
                            fm = nb == 0 ? zero(FT) : f_src[β, $P, δ, ax, ay, nb]
                            Lvy -= upwind_flux(ay_acc, fm, sh[β, 1, δ, ax]) * winv[1]
                        end

                        if δ == $P
                            nb = neighbors[9, b]
                            fp = nb == 0 ? zero(FT) : f_src[β, γ, 1, ax, ay, nb]
                            Lvz += upwind_flux(az_acc, sh[β, γ, $P, ax], fp) * winv[$P]
                        elseif δ == 1
                            nb = neighbors[10, b]
                            fm = nb == 0 ? zero(FT) : f_src[β, γ, $P, ax, ay, nb]
                            Lvz -= upwind_flux(az_acc, fm, sh[β, γ, 1, ax]) * winv[1]
                        end

                        if ax == $P
                            nb = neighbors[1, b]
                            fp = nb > 0 ? f_src[β, γ, δ, 1, ay, nb] : zero(FT)
                            Lx += upwind_flux(vx, sh[β, γ, δ, $P], fp) * winv[$P]
                        elseif ax == 1
                            nb = neighbors[2, b]
                            fm = nb > 0 ? f_src[β, γ, δ, $P, ay, nb] : zero(FT)
                            Lx -= upwind_flux(vx, fm, sh[β, γ, δ, 1]) * winv[1]
                        end

                        if ay == $P
                            nb = neighbors[3, b]
                            fp = nb > 0 ? f_src[β, γ, δ, ax, 1, nb] : zero(FT)
                            Ly += upwind_flux(vy, f_src[β, γ, δ, ax, $P, b], fp) * winv[$P]
                        elseif ay == 1
                            nb = neighbors[4, b]
                            fm = nb > 0 ? f_src[β, γ, δ, ax, $P, nb] : zero(FT)
                            Ly -= upwind_flux(vy, fm, f_src[β, γ, δ, ax, 1, b]) * winv[1]
                        end

                        val_rhs = -(
                            FT(2) * grid.dx_inv * Lx +
                                FT(2) * grid.dy_inv * Ly +
                                FT(2) * grid.dv_inv[1] * Lvx +
                                FT(2) * grid.dv_inv[2] * Lvy +
                                FT(2) * grid.dv_inv[3] * Lvz
                        )

                        dest[β, γ, δ, ax, ay, b] = c_base * f_base[β, γ, δ, ax, ay, b] +
                            c_src * f_src[β, γ, δ, ax, ay, b] +
                            c_dt * val_rhs
                    end
                    @synchronize
                end
            end

            function vlasov_dg_stage_update_subset_2d!(
                    dest, f_src, f_base, c_base::Real, c_src::Real, c_dt::Real,
                    subset_indices::AbstractVector{Int32}, pool::PhaseSpacePool2D3V,
                    fields::HybridFields2D, basis::GLLBasis{$P, FT}, grid::PhaseGrid2D3V{FT}
                ) where {FT}
                dest === f_src && throw(ArgumentError("fused stage update cannot run in place: `dest` and `f_src` must be distinct arrays"))
                n_sub = length(subset_indices)
                n_sub == 0 && return nothing
                if dest isa Array && !_FORCE_KA_CPU[]
                    c_b = FT(c_base); c_s = FT(c_src); c_d = FT(c_dt)
                    Ex_a = fields.Ex; Ey_a = fields.Ey; Ez_a = fields.Ez
                    Bx_a = fields.Bx; By_a = fields.By; Bz_a = fields.Bz
                    bc_coords = pool.block_coords; nbrs = pool.neighbors
                    @_cpu_batch for idx in 1:n_sub
                        @inbounds _cpu_vlasov_subset_block_2d!(
                            Int(subset_indices[idx]), dest, f_src, f_base, c_b, c_s, c_d,
                            Ex_a, Ey_a, Ez_a, Bx_a, By_a, Bz_a, bc_coords, nbrs, basis, grid
                        )
                    end
                    return nothing
                end
                backend = get_backend(pool.f)
                kernel! = $(kname)(backend, ($P, $P, $P, $P))
                kernel!(
                    dest, f_src, f_base, FT(c_base), FT(c_src), FT(c_dt), subset_indices,
                    fields.Ex, fields.Ey, fields.Ez, fields.Bx, fields.By, fields.Bz,
                    pool.block_coords, pool.neighbors, basis, grid; ndrange = ($P, $P, $P, $P * n_sub)
                )
                return nothing
            end
        end
    )
end

@_vlasov_subset_2d_kernels 2
@_vlasov_subset_2d_kernels 3
@_vlasov_subset_2d_kernels 4
@_vlasov_subset_2d_kernels 5

const vlasov_dg_stage_subset_2d_kernel! = vlasov_dg_stage_subset_2d_kernel_4

"""
    lts_vlasov_step_2d!(pool, fields, basis, grid, shells; dt)

Advance 2D3V Vlasov distribution function using Velocity Multi-Rate LTS: two Heun
substeps of `dt/2` on the tail shell, one Heun step of `dt` on the core shell, each seeing
the other shell at the right time (interpolated core, final tail), so the step is second
order including the shell interface.  Needs `pool.rhs`.
"""
function lts_vlasov_step_2d!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D,
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        shells::VelocityShells;
        dt::Real
    ) where {FT}
    _lts_step!(vlasov_dg_stage_update_subset_2d!, pool, fields, basis, grid, shells, FT(dt))
    _sync_cpu_ka!(get_backend(pool.f))
    return nothing
end

"""
    lts_hybrid_step_2d!(pool, fields, basis, grid, mgr, shells; dt, n_sub=5, Te=0.0, eta=0.0, periodic=true)

Coupled 2D3V Hybrid step with Multi-Rate LTS in velocity space, Strang-coupled to the
subcycled field solver as in [`lts_hybrid_step_1d!`](@ref).  Second order in `dt`.
"""
function lts_hybrid_step_2d!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D,
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        mgr::BlockManager,
        shells::VelocityShells;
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
        use_limiter::Bool = false,
        limiter_mode::Symbol = :zhang_shu,
        periodic = true,
        timer = nothing,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FT}
    o = (;
        n_sub, field_solver, Te, gamma_e, electron_model, electron_mass,
        nu_en = Float64(nu_en), un = (Float64(un[1]), Float64(un[2]), Float64(un[3])),
        eta, eta_h, n_floor, use_limiter, limiter_mode, periodic,
        B0x = nothing, B0y = nothing, B0z = nothing,
        obstacle = nothing, bcs = nothing, halo_begin = nothing, halo_wait = nothing,
        timer, work = work, shells,
    )
    return _strang_hybrid_step!(Val(:lts), pool, fields, basis, grid, mgr.n_active, dt, o)
end

@inline function _cpu_boris_block_1d!(
        b::Int,
        dest::AbstractArray{FT, 5},
        src::AbstractArray{FT, 5},
        By, Bz,
        block_coords,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid1D3V{FT},
        dt::FT,
        Nx::Int,
        nvx::Int,
        nvy::Int,
        nvz::Int
    ) where {P, FT}
    @inbounds begin
        ix = Int(block_coords[1, b])
        ivx = Int(block_coords[2, b])
        ivy = Int(block_coords[3, b])
        ivz = Int(block_coords[4, b])
        ξ = basis.ξ
        half = FT(0.5)
        bx = grid.Bx

        for α in 1:P
            by = FT(By[α, ix])
            bz = FT(Bz[α, ix])
            B_mag = sqrt(bx * bx + by * by + bz * bz)
            if B_mag > eps(FT)
                b_hat = SVector{3, FT}(bx / B_mag, by / B_mag, bz / B_mag)
                θ = -grid.qm * B_mag * dt
                for δ in 1:P
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                    for γ in 1:P
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                        for β in 1:P
                            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                            v_orig = rodrigues_rotate(SVector{3, FT}(vx, vy, vz), b_hat, -θ)

                            vx_orig = clamp(v_orig[1], grid.vmin[1], grid.vmin[1] + grid.dv[1] * nvx)
                            vy_orig = clamp(v_orig[2], grid.vmin[2], grid.vmin[2] + grid.dv[2] * nvy)
                            vz_orig = clamp(v_orig[3], grid.vmin[3], grid.vmin[3] + grid.dv[3] * nvz)

                            ivx_p = clamp(floor(Int, (vx_orig - grid.vmin[1]) * grid.dv_inv[1]) + 1, 1, nvx)
                            ivy_p = clamp(floor(Int, (vy_orig - grid.vmin[2]) * grid.dv_inv[2]) + 1, 1, nvy)
                            ivz_p = clamp(floor(Int, (vz_orig - grid.vmin[3]) * grid.dv_inv[3]) + 1, 1, nvz)

                            b_orig = _lookup_block_1d(block_coords, Nx, nvx, nvy, ix, ivx_p, ivy_p, ivz_p)

                            xi_x = clamp(FT(2) * (vx_orig - (grid.vmin[1] + grid.dv[1] * FT(ivx_p - 1))) * grid.dv_inv[1] - one(FT), -one(FT), one(FT))
                            xi_y = clamp(FT(2) * (vy_orig - (grid.vmin[2] + grid.dv[2] * FT(ivy_p - 1))) * grid.dv_inv[2] - one(FT), -one(FT), one(FT))
                            xi_z = clamp(FT(2) * (vz_orig - (grid.vmin[3] + grid.dv[3] * FT(ivz_p - 1))) * grid.dv_inv[3] - one(FT), -one(FT), one(FT))

                            Lx = lagrange4(ξ, xi_x)
                            Ly = lagrange4(ξ, xi_y)
                            Lz = lagrange4(ξ, xi_z)

                            f_interp = zero(FT)
                            if b_orig != 0
                                for d in 1:P
                                    w_z = Lz[d]
                                    for g in 1:P
                                        w_yz = Ly[g] * w_z
                                        @_fma for b_idx in 1:P
                                            f_interp += Lx[b_idx] * w_yz * src[b_idx, g, d, α, b_orig]
                                        end
                                    end
                                end
                            end
                            dest[β, γ, δ, α, b] = f_interp
                        end
                    end
                end
            else
                for δ in 1:P, γ in 1:P, β in 1:P
                    dest[β, γ, δ, α, b] = src[β, γ, δ, α, b]
                end
            end
        end
    end
    return nothing
end

# --- Subsection: Exact Boris Rotational Operator Splitting ---

"""
    lagrange4(nodes, x)

Lagrange basis weights of `P` GLL nodes evaluated at `x`, i.e. the coefficients that
reconstruct a polynomial from its nodal values.

Returns an `SVector{P, FT}` for any GLL node count `P`.
"""
@inline function lagrange4(nodes::SVector{P, FT}, x::FT) where {P, FT}
    return SVector{P, FT}(
        ntuple(
            i -> begin
                li = one(FT)
                for j in 1:P
                    j == i && continue
                    li *= (x - nodes[j]) / (nodes[i] - nodes[j])
                end
                li
            end,
            P
        )
    )
end

"""
    rodrigues_rotate(v::SVector{3, FT}, b_hat::SVector{3, FT}, θ::FT)

Rotate 3D velocity vector `v` around unit axis `b_hat` by angle `θ` using Rodrigues' formula.
"""
@inline function rodrigues_rotate(v::SVector{3, FT}, b_hat::SVector{3, FT}, θ::FT) where {FT}
    c = cos(θ)
    s = sin(θ)
    cross_prod = SVector{3, FT}(
        b_hat[2] * v[3] - b_hat[3] * v[2],
        b_hat[3] * v[1] - b_hat[1] * v[3],
        b_hat[1] * v[2] - b_hat[2] * v[1]
    )
    dot_prod = b_hat[1] * v[1] + b_hat[2] * v[2] + b_hat[3] * v[3]
    return @. v * c + cross_prod * s + b_hat * dot_prod * (one(FT) - c)
end

@inline function _lookup_block_1d(coords, Nx::Int, nvx::Int, nvy::Int, ix::Int, ivx::Int, ivy::Int, ivz::Int)
    nblocks = size(coords, 2)
    bt = ix + Nx * (ivx - 1) + Nx * nvx * (ivy - 1) + Nx * nvx * nvy * (ivz - 1)
    @inbounds if 1 <= bt <= nblocks &&
            coords[1, bt] == ix && coords[2, bt] == ivx && coords[3, bt] == ivy && coords[4, bt] == ivz
        return bt
    end
    lo = 1
    hi = nblocks
    @inbounds while lo <= hi
        mid = (lo + hi) >>> 1
        c1 = Int(coords[1, mid])
        if c1 == 0
            hi = mid - 1
            continue
        end
        c2 = Int(coords[2, mid]); c3 = Int(coords[3, mid]); c4 = Int(coords[4, mid])
        cmp = c1 != ix ? (c1 - ix) : c2 != ivx ? (c2 - ivx) : c3 != ivy ? (c3 - ivy) : (c4 - ivz)
        if cmp == 0
            return mid
        elseif cmp < 0
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return 0
end

@inline function _lookup_block_2d(coords, Nx::Int, Ny::Int, nvx::Int, nvy::Int, ix::Int, iy::Int, ivx::Int, ivy::Int, ivz::Int)
    nblocks = size(coords, 2)
    bt = ix + Nx * (iy - 1) + Nx * Ny * (ivx - 1) + Nx * Ny * nvx * (ivy - 1) + Nx * Ny * nvx * nvy * (ivz - 1)
    @inbounds if 1 <= bt <= nblocks &&
            coords[1, bt] == ix && coords[2, bt] == iy &&
            coords[3, bt] == ivx && coords[4, bt] == ivy && coords[5, bt] == ivz
        return bt
    end
    lo = 1
    hi = nblocks
    @inbounds while lo <= hi
        mid = (lo + hi) >>> 1
        c1 = Int(coords[1, mid])
        if c1 == 0
            hi = mid - 1
            continue
        end
        c2 = Int(coords[2, mid]); c3 = Int(coords[3, mid]); c4 = Int(coords[4, mid]); c5 = Int(coords[5, mid])
        cmp = c1 != ix ? (c1 - ix) : c2 != iy ? (c2 - iy) : c3 != ivx ? (c3 - ivx) : c4 != ivy ? (c4 - ivy) : (c5 - ivz)
        if cmp == 0
            return mid
        elseif cmp < 0
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return 0
end

@inline function _lookup_block_3d(coords, Nx::Int, Ny::Int, Nz::Int, nvx::Int, nvy::Int, ix::Int, iy::Int, iz::Int, ivx::Int, ivy::Int, ivz::Int)
    nblocks = size(coords, 2)
    bt = ix + Nx * (iy - 1) + Nx * Ny * (iz - 1) +
        Nx * Ny * Nz * (ivx - 1) + Nx * Ny * Nz * nvx * (ivy - 1) + Nx * Ny * Nz * nvx * nvy * (ivz - 1)
    @inbounds if 1 <= bt <= nblocks &&
            coords[1, bt] == ix && coords[2, bt] == iy && coords[3, bt] == iz &&
            coords[4, bt] == ivx && coords[5, bt] == ivy && coords[6, bt] == ivz
        return bt
    end
    lo = 1
    hi = nblocks
    @inbounds while lo <= hi
        mid = (lo + hi) >>> 1
        c1 = Int(coords[1, mid])
        if c1 == 0
            hi = mid - 1
            continue
        end
        c2 = Int(coords[2, mid]); c3 = Int(coords[3, mid]); c4 = Int(coords[4, mid])
        c5 = Int(coords[5, mid]); c6 = Int(coords[6, mid])
        cmp = c1 != ix ? (c1 - ix) : c2 != iy ? (c2 - iy) : c3 != iz ? (c3 - iz) :
            c4 != ivx ? (c4 - ivx) : c5 != ivy ? (c5 - ivy) : (c6 - ivz)
        if cmp == 0
            return mid
        elseif cmp < 0
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return 0
end

# Degree-specialized Boris kernels.  The launch geometry is a compile-time constant, so
# the degree has to be substituted at parse time; see KernelsVlasov.jl for the rationale.
macro _boris_1d_kernels(P)
    P isa Integer || error("@_boris_1d_kernels requires an integer literal")
    kname = Symbol("boris_rotation_kernel_1d_", P)
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    dest,
                    @Const(src),
                    @Const(By),
                    @Const(Bz),
                    @Const(block_coords),
                    basis::GLLBasis{$P, FT},
                    grid::PhaseGrid1D3V{FT},
                    dt::FT,
                    Nx::Int,
                    nvx::Int,
                    nvy::Int,
                    nvz::Int
                ) where {FT}
                β, γ, δ, α = @index(Local, NTuple)
                b = @index(Group, Linear)

                @inbounds begin
                    ix = block_coords[1, b]
                    ivx = block_coords[2, b]
                    ivy = block_coords[3, b]
                    ivz = block_coords[4, b]

                    ξ = basis.ξ

                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    v = SVector{3, FT}(vx, vy, vz)

                    bx = grid.Bx
                    by = FT(By[α, ix])
                    bz = FT(Bz[α, ix])
                    B_mag = sqrt(bx^2 + by^2 + bz^2)

                    if B_mag > eps(FT)
                        b_hat = SVector{3, FT}(bx / B_mag, by / B_mag, bz / B_mag)
                        θ = -grid.qm * B_mag * dt
                        # Trace backward to find original velocity
                        v_orig = rodrigues_rotate(v, b_hat, -θ)

                        vx_orig = clamp(v_orig[1], grid.vmin[1], grid.vmin[1] + grid.dv[1] * nvx)
                        vy_orig = clamp(v_orig[2], grid.vmin[2], grid.vmin[2] + grid.dv[2] * nvy)
                        vz_orig = clamp(v_orig[3], grid.vmin[3], grid.vmin[3] + grid.dv[3] * nvz)

                        ivx_p = clamp(floor(Int, (vx_orig - grid.vmin[1]) * grid.dv_inv[1]) + 1, 1, nvx)
                        ivy_p = clamp(floor(Int, (vy_orig - grid.vmin[2]) * grid.dv_inv[2]) + 1, 1, nvy)
                        ivz_p = clamp(floor(Int, (vz_orig - grid.vmin[3]) * grid.dv_inv[3]) + 1, 1, nvz)

                        b_orig = _lookup_block_1d(block_coords, Nx, nvx, nvy, Int(ix), ivx_p, ivy_p, ivz_p)

                        xi_x = FT(2) * (vx_orig - (grid.vmin[1] + grid.dv[1] * FT(ivx_p - 1))) * grid.dv_inv[1] - one(FT)
                        xi_y = FT(2) * (vy_orig - (grid.vmin[2] + grid.dv[2] * FT(ivy_p - 1))) * grid.dv_inv[2] - one(FT)
                        xi_z = FT(2) * (vz_orig - (grid.vmin[3] + grid.dv[3] * FT(ivz_p - 1))) * grid.dv_inv[3] - one(FT)

                        xi_x = clamp(xi_x, -one(FT), one(FT))
                        xi_y = clamp(xi_y, -one(FT), one(FT))
                        xi_z = clamp(xi_z, -one(FT), one(FT))

                        Lx = lagrange4(ξ, xi_x)
                        Ly = lagrange4(ξ, xi_y)
                        Lz = lagrange4(ξ, xi_z)

                        f_interp = zero(FT)
                        if b_orig != 0
                            for d in 1:$P
                                w_z = Lz[d]
                                for g in 1:$P
                                    w_yz = Ly[g] * w_z
                                    for b_idx in 1:$P
                                        f_interp += Lx[b_idx] * w_yz * src[b_idx, g, d, α, b_orig]
                                    end
                                end
                            end
                        end
                        dest[β, γ, δ, α, b] = f_interp
                    else
                        dest[β, γ, δ, α, b] = src[β, γ, δ, α, b]
                    end
                end
            end

            # boris_rotation_step_1d!(dest, src, pool, fields, basis, grid, mgr, dt)
            #
            # Exact rigid-body analytical rotation of the 3D velocity coordinates under the
            # magnetic field B in 1D3V.  It is emitted once per degree by the macro around this
            # block; a docstring cannot live inside a `quote` because `@doc` resolves names at
            # parse time.
            function boris_rotation_step_1d!(
                    dest, src, pool::PhaseSpacePool1D3V, fields::HybridFields1D,
                    basis::GLLBasis{$P, FT}, grid::PhaseGrid1D3V{FT},
                    mgr::BlockManager, dt::Real
                ) where {FT}
                n_act = mgr.n_active
                n_act == 0 && return nothing
                Nx = size(fields.By, 2)
                nvx = round(Int, (abs(grid.vmin[1]) * 2) * grid.dv_inv[1])
                nvy = round(Int, (abs(grid.vmin[2]) * 2) * grid.dv_inv[2])
                nvz = round(Int, (abs(grid.vmin[3]) * 2) * grid.dv_inv[3])

                if dest isa Array && !_FORCE_KA_CPU[]
                    dt_ft = FT(dt)
                    By_a = fields.By; Bz_a = fields.Bz
                    bc_coords = pool.block_coords
                    @_cpu_batch for b in 1:n_act
                        @inbounds _cpu_boris_block_1d!(
                            b, dest, src, By_a, Bz_a, bc_coords, basis, grid, dt_ft, Nx, nvx, nvy, nvz
                        )
                    end
                    return nothing
                end

                backend = get_backend(dest)
                kernel! = $(kname)(backend, ($P, $P, $P, $P))
                kernel!(
                    dest, src, fields.By, fields.Bz, pool.block_coords,
                    basis, grid, FT(dt), Nx, nvx, nvy, nvz;
                    ndrange = ($P, $P, $P, $P * n_act)
                )
                _sync_cpu_ka!(backend)
                return nothing
            end
        end
    )
end

@_boris_1d_kernels 2
@_boris_1d_kernels 3
@_boris_1d_kernels 4
@_boris_1d_kernels 5

const boris_rotation_kernel_1d! = boris_rotation_kernel_1d_4

@inline function _cpu_vlasov_es_block_1d!(
        b::Int,
        dest::AbstractArray{FT, 5},
        f_src::AbstractArray{FT, 5},
        f_base::AbstractArray{FT, 5},
        c_base::FT,
        c_src::FT,
        c_dt::FT,
        Ex, Ey, Ez,
        block_coords,
        neighbors,
        f_bc_left,
        f_bc_right,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid1D3V{FT}
    ) where {P, FT}
    @inbounds begin
        ix = Int(block_coords[1, b])
        ivx = Int(block_coords[2, b])
        ξ = basis.ξ
        Dw = basis.D_weak
        winv = basis.w_inv
        half = FT(0.5)
        qm = grid.qm

        nb_px = Int(neighbors[3, b]); nb_mx = Int(neighbors[4, b])
        nb_py = Int(neighbors[5, b]); nb_my = Int(neighbors[6, b])
        nb_pz = Int(neighbors[7, b]); nb_mz = Int(neighbors[8, b])
        nb_xr = Int(neighbors[1, b]); nb_xl = Int(neighbors[2, b])

        s2_x = FT(2) * grid.dx_inv
        s2_vx = FT(2) * grid.dv_inv[1]
        s2_vy = FT(2) * grid.dv_inv[2]
        s2_vz = FT(2) * grid.dv_inv[3]

        for α in 1:P
            ax = qm * FT(Ex[α, ix])
            ay = qm * FT(Ey[α, ix])
            az = qm * FT(Ez[α, ix])
            for δ in 1:P, γ in 1:P, β in 1:P
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)

                Lvx = zero(FT); Lvy = zero(FT); Lvz = zero(FT); Lx = zero(FT)
                @_fma for m in 1:P
                    Lvx += Dw[β, m] * ax * f_src[m, γ, δ, α, b]
                    Lvy += Dw[γ, m] * ay * f_src[β, m, δ, α, b]
                    Lvz += Dw[δ, m] * az * f_src[β, γ, m, α, b]
                    Lx += Dw[α, m] * vx * f_src[β, γ, δ, m, b]
                end

                f_cur = f_src[β, γ, δ, α, b]
                if β == P
                    fp = nb_px == 0 ? zero(FT) : f_src[1, γ, δ, α, nb_px]
                    Lvx = @_fma(Lvx + upwind_flux(ax, f_cur, fp) * winv[P])
                elseif β == 1
                    fm = nb_mx == 0 ? zero(FT) : f_src[P, γ, δ, α, nb_mx]
                    Lvx = @_fma(Lvx - upwind_flux(ax, fm, f_cur) * winv[1])
                end

                if γ == P
                    fp = nb_py == 0 ? zero(FT) : f_src[β, 1, δ, α, nb_py]
                    Lvy = @_fma(Lvy + upwind_flux(ay, f_cur, fp) * winv[P])
                elseif γ == 1
                    fm = nb_my == 0 ? zero(FT) : f_src[β, P, δ, α, nb_my]
                    Lvy = @_fma(Lvy - upwind_flux(ay, fm, f_cur) * winv[1])
                end

                if δ == P
                    fp = nb_pz == 0 ? zero(FT) : f_src[β, γ, 1, α, nb_pz]
                    Lvz = @_fma(Lvz + upwind_flux(az, f_cur, fp) * winv[P])
                elseif δ == 1
                    fm = nb_mz == 0 ? zero(FT) : f_src[β, γ, P, α, nb_mz]
                    Lvz = @_fma(Lvz - upwind_flux(az, fm, f_cur) * winv[1])
                end

                if α == P
                    fp = nb_xr > 0 ? f_src[β, γ, δ, 1, nb_xr] : (nb_xr < 0 ? f_bc_right[β, γ, δ, -nb_xr] : zero(FT))
                    Lx = @_fma(Lx + upwind_flux(vx, f_cur, fp) * winv[P])
                elseif α == 1
                    fm = nb_xl > 0 ? f_src[β, γ, δ, P, nb_xl] : (nb_xl < 0 ? f_bc_left[β, γ, δ, -nb_xl] : zero(FT))
                    Lx = @_fma(Lx - upwind_flux(vx, fm, f_cur) * winv[1])
                end

                val_rhs = -@_fma(s2_x * Lx + s2_vx * Lvx + s2_vy * Lvy + s2_vz * Lvz)
                dest[β, γ, δ, α, b] = @_fma(c_base * f_base[β, γ, δ, α, b] + c_src * f_cur + c_dt * val_rhs)
            end
        end
    end
    return nothing
end

# Degree-specialized electrostatic-advection kernel.  The launch geometry is a
# compile-time constant, so the degree has to be substituted at parse time.
macro _vlasov_es_kernels(P)
    P isa Integer || error("@_vlasov_es_kernels requires an integer literal")
    kname = Symbol("vlasov_dg_advection_es_kernel_", P)
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    dest,
                    @Const(f_src),
                    @Const(f_base),
                    c_base::FT,
                    c_src::FT,
                    c_dt::FT,
                    @Const(Ex),
                    @Const(Ey),
                    @Const(Ez),
                    @Const(block_coords),
                    @Const(neighbors),
                    @Const(f_bc_left),
                    @Const(f_bc_right),
                    basis::GLLBasis{$P, FT},
                    grid::PhaseGrid1D3V{FT}
                ) where {FT}
                β, γ, δ, α = @index(Local, NTuple)
                b = @index(Group, Linear)

                sh = @localmem FT ($P, $P, $P, $P)
                @inbounds sh[β, γ, δ, α] = f_src[β, γ, δ, α, b]
                @synchronize

                @inbounds begin
                    ix = block_coords[1, b]
                    ivx = block_coords[2, b]
                    ivy = block_coords[3, b]
                    ivz = block_coords[4, b]

                    ξ = basis.ξ
                    Dw = basis.D_weak
                    winv = basis.w_inv

                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))

                    ax = grid.qm * FT(Ex[α, ix])
                    ay = grid.qm * FT(Ey[α, ix])
                    az = grid.qm * FT(Ez[α, ix])

                    Lvx = zero(FT)
                    for m in 1:$P
                        Lvx += Dw[β, m] * ax * sh[m, γ, δ, α]
                    end

                    Lvy = zero(FT)
                    for m in 1:$P
                        Lvy += Dw[γ, m] * ay * sh[β, m, δ, α]
                    end

                    Lvz = zero(FT)
                    for m in 1:$P
                        Lvz += Dw[δ, m] * az * sh[β, γ, m, α]
                    end

                    Lx = zero(FT)
                    for m in 1:$P
                        Lx += Dw[α, m] * vx * sh[β, γ, δ, m]
                    end

                    if β == $P
                        nb = neighbors[3, b]
                        fp = nb == 0 ? zero(FT) : f_src[1, γ, δ, α, nb]
                        flux_R = upwind_flux(ax, sh[$P, γ, δ, α], fp)
                        Lvx += flux_R * winv[$P]
                    elseif β == 1
                        nb = neighbors[4, b]
                        fm = nb == 0 ? zero(FT) : f_src[$P, γ, δ, α, nb]
                        flux_L = upwind_flux(ax, fm, sh[1, γ, δ, α])
                        Lvx -= flux_L * winv[1]
                    end

                    if γ == $P
                        nb = neighbors[5, b]
                        fp = nb == 0 ? zero(FT) : f_src[β, 1, δ, α, nb]
                        flux_R = upwind_flux(ay, sh[β, $P, δ, α], fp)
                        Lvy += flux_R * winv[$P]
                    elseif γ == 1
                        nb = neighbors[6, b]
                        fm = nb == 0 ? zero(FT) : f_src[β, $P, δ, α, nb]
                        flux_L = upwind_flux(ay, fm, sh[β, 1, δ, α])
                        Lvy -= flux_L * winv[1]
                    end

                    if δ == $P
                        nb = neighbors[7, b]
                        fp = nb == 0 ? zero(FT) : f_src[β, γ, 1, α, nb]
                        flux_R = upwind_flux(az, sh[β, γ, $P, α], fp)
                        Lvz += flux_R * winv[$P]
                    elseif δ == 1
                        nb = neighbors[8, b]
                        fm = nb == 0 ? zero(FT) : f_src[β, γ, $P, α, nb]
                        flux_L = upwind_flux(az, fm, sh[β, γ, 1, α])
                        Lvz -= flux_L * winv[1]
                    end

                    if α == $P
                        nb = neighbors[1, b]
                        fp = nb > 0 ? f_src[β, γ, δ, 1, nb] : (nb < 0 ? f_bc_right[β, γ, δ, -nb] : zero(FT))
                        flux_R = upwind_flux(vx, sh[β, γ, δ, $P], fp)
                        Lx += flux_R * winv[$P]
                    elseif α == 1
                        nb = neighbors[2, b]
                        fm = nb > 0 ? f_src[β, γ, δ, $P, nb] : (nb < 0 ? f_bc_left[β, γ, δ, -nb] : zero(FT))
                        flux_L = upwind_flux(vx, fm, sh[β, γ, δ, 1])
                        Lx -= flux_L * winv[1]
                    end

                    val_rhs = -(
                        FT(2) * grid.dx_inv * Lx +
                            FT(2) * grid.dv_inv[1] * Lvx +
                            FT(2) * grid.dv_inv[2] * Lvy +
                            FT(2) * grid.dv_inv[3] * Lvz
                    )

                    dest[β, γ, δ, α, b] = c_base * f_base[β, γ, δ, α, b] + c_src * f_src[β, γ, δ, α, b] + c_dt * val_rhs
                end
            end

            function vlasov_dg_advection_es_stage_update!(
                    dest, f_src, f_base, c_base::Real, c_src::Real, c_dt::Real,
                    pool::PhaseSpacePool1D3V, fields::HybridFields1D,
                    basis::GLLBasis{$P, FT}, grid::PhaseGrid1D3V{FT}, n_active::Int
                ) where {FT}
                n_active == 0 && return nothing
                if dest isa Array && !_FORCE_KA_CPU[]
                    c_b = FT(c_base); c_s = FT(c_src); c_d = FT(c_dt)
                    Ex_a = fields.Ex; Ey_a = fields.Ey; Ez_a = fields.Ez
                    bc_coords = pool.block_coords; nbrs = pool.neighbors
                    fbl = pool.f_bc_left; fbr = pool.f_bc_right
                    @_cpu_batch for b in 1:n_active
                        @inbounds _cpu_vlasov_es_block_1d!(
                            b, dest, f_src, f_base, c_b, c_s, c_d,
                            Ex_a, Ey_a, Ez_a, bc_coords, nbrs, fbl, fbr, basis, grid
                        )
                    end
                    return nothing
                end
                backend = get_backend(pool.f)
                kernel! = $(kname)(backend, ($P, $P, $P, $P))
                kernel!(
                    dest, f_src, f_base, FT(c_base), FT(c_src), FT(c_dt),
                    fields.Ex, fields.Ey, fields.Ez,
                    pool.block_coords, pool.neighbors, pool.f_bc_left, pool.f_bc_right,
                    basis, grid; ndrange = ($P, $P, $P, $P * n_active)
                )
                return nothing
            end
        end
    )
end

@_vlasov_es_kernels 2
@_vlasov_es_kernels 3
@_vlasov_es_kernels 4
@_vlasov_es_kernels 5

const vlasov_dg_advection_es_kernel! = vlasov_dg_advection_es_kernel_4

"""
    boris_strang_step_1d!(pool, fields, basis, grid, mgr; dt)

Strang operator-split Boris step in 1D3V:
1. Advection + Electrostatic acceleration: dt / 2
2. Exact Boris magnetic rotation: dt
3. Advection + Electrostatic acceleration: dt / 2
"""
function boris_strang_step_1d!(
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D,
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FT}
    Δt = FT(dt)
    n_act = mgr.n_active

    # 1. Half-step Advection + ES
    _copy_active!(pool.f0, pool.f, n_act)
    vlasov_dg_advection_es_stage_update!(
        pool.f, pool.f0, pool.f0, one(FT), zero(FT), FT(0.5) * Δt,
        pool, fields, basis, grid, n_act
    )

    # 2. Full-step Exact Boris Velocity Rotation
    _copy_active!(pool.f0, pool.f, n_act)
    boris_rotation_step_1d!(pool.f, pool.f0, pool, fields, basis, grid, mgr, Δt)

    # 3. Half-step Advection + ES
    _copy_active!(pool.f0, pool.f, n_act)
    vlasov_dg_advection_es_stage_update!(
        pool.f, pool.f0, pool.f0, one(FT), zero(FT), FT(0.5) * Δt,
        pool, fields, basis, grid, n_act
    )

    return nothing
end

function _hs_vlasov_flow!(::Val{:boris_strang}, hs::Tuple{_HS1, Vararg{_HS1}}, moments!, Δt)
    h = only(hs)
    n_act = h.n_active
    FT = typeof(Δt)
    _copy_active!(h.pool.f0, h.pool.f, n_act)
    vlasov_dg_advection_es_stage_update!(
        h.pool.f, h.pool.f0, h.pool.f0, one(FT), zero(FT), FT(0.5) * Δt,
        h.pool, h.fields, h.basis, h.grid, n_act
    )
    _copy_active!(h.pool.f0, h.pool.f, n_act)
    boris_rotation_step_1d!(h.pool.f, h.pool.f0, h.pool, h.fields, h.basis, h.grid, h.o.mgr, Δt)
    _hs_refresh_E!(h, moments!, h.pool.f)
    _copy_active!(h.pool.f0, h.pool.f, n_act)
    vlasov_dg_advection_es_stage_update!(
        h.pool.f, h.pool.f0, h.pool.f0, one(FT), zero(FT), FT(0.5) * Δt,
        h.pool, h.fields, h.basis, h.grid, n_act
    )
    return nothing
end

@inline function _zero_B_buffers_2d(h::_HS2)
    if h.o.work !== nothing
        d = h.o.work.d_extra
        zx, zy, zz = d[10], d[11], d[12]
        FTF = eltype(zx)
        fill!(zx, zero(FTF))
        fill!(zy, zero(FTF))
        fill!(zz, zero(FTF))
        return (zx, zy, zz)
    end
    return (zero(h.fields.Bx), zero(h.fields.By), zero(h.fields.Bz))
end

function _hs_vE_cap_2d(h1::_HS2)::Float64
    nv = _boris_nv_extents_2d(h1.pool.block_coords, h1.n_active)
    return 0.75 * Float64(_v_abs_max(h1.grid, nv))
end

function _apply_E_rem_2d!(fields::HybridFields2D, B_tot, vE_cap::Float64)
    Ex, Ey, Ez = fields.Ex, fields.Ey, fields.Ez
    Bx_t, By_t, Bz_t = B_tot
    FTF = eltype(Ex)
    @inbounds for idx in eachindex(Ex)
        _, _, _, erx, ery, erz = _exb_drift_3(
            Float64(Ex[idx]), Float64(Ey[idx]), Float64(Ez[idx]),
            Float64(Bx_t[idx]), Float64(By_t[idx]), Float64(Bz_t[idx]),
            vE_cap,
        )
        Ex[idx] = FTF(erx)
        Ey[idx] = FTF(ery)
        Ez[idx] = FTF(erz)
    end
    return nothing
end

function _hs_es_stage_2d!(
        hs::Tuple{Vararg{_HS2}}, moments!, ::Val{D}, ::Val{S}, ::Val{B},
        c_base, c_src, c_dt, zb, vE_cap::Float64; reuse_moments::Bool = false
    ) where {D, S, B}
    h1 = first(hs)
    tok = _hs_halo_begin(h1)
    if !reuse_moments
        foreach(_hs_boundaries!, hs)
        @optional_timeit h1.o.timer "Moment Reductions" moments!(hs)
    end
    @optional_timeit h1.o.timer "Field Solver (Ohm's Law)" _hs_ohm!(h1)
    _hs_halo_wait(h1, tok)
    _hs_post!(h1)
    _hs_sync_B_tot!(h1)
    obs = haskey(h1.o, :obstacle) ? h1.o.obstacle : nothing
    ct = obs === nothing ? nothing : _get_obstacle_spatial_mask(h1.fields, obs, h1.grid, h1.basis, h1.o.work).cell_type
    bx_z, by_z, bz_z = zb

    Ex_saved = copy(h1.fields.Ex)
    Ey_saved = copy(h1.fields.Ey)
    Ez_saved = copy(h1.fields.Ez)
    _apply_E_rem_2d!(h1.fields, h1.B_tot, vE_cap)
    try
        @optional_timeit h1.o.timer "Vlasov DG RHS" for h in hs
            p = h.pool
            vlasov_dg_stage_update_2d!(
                getfield(p, D), getfield(p, S), getfield(p, B), c_base, c_src, c_dt,
                p, h.fields, h.basis, h.grid, h.n_active;
                Bx = bx_z, By = by_z, Bz = bz_z, cell_type = ct
            )
        end
    finally
        copyto!(h1.fields.Ex, Ex_saved)
        copyto!(h1.fields.Ey, Ey_saved)
        copyto!(h1.fields.Ez, Ez_saved)
    end
    return nothing
end

function _hs_es_ssprk2_2d!(
        hs::Tuple{_HS2, Vararg{_HS2}}, moments!, dt_sub::FT, zb, vE_cap::Float64, apply_lim::Bool;
        reuse_first_moments::Bool = false,
    ) where {FT}
    _hs_copy_all!(hs, Val(:f0), Val(:f))
    _hs_es_stage_2d!(hs, moments!, Val(:f), Val(:f0), Val(:f0), one(FT), zero(FT), dt_sub, zb, vE_cap; reuse_moments = reuse_first_moments)
    apply_lim && _hs_limit_all!(hs, Val(:f))
    _hs_es_stage_2d!(hs, moments!, Val(:rhs), Val(:f), Val(:f0), FT(0.5), FT(0.5), FT(0.5) * dt_sub, zb, vE_cap; reuse_moments = false)
    _hs_copy_all!(hs, Val(:f), Val(:rhs))
    apply_lim && _hs_limit_all!(hs, Val(:f))
    return nothing
end

function _hs_vlasov_flow!(::Val{:boris_strang}, hs::Tuple{_HS2, Vararg{_HS2}}, moments!, Δt)
    FT = typeof(Δt)
    h1 = first(hs)
    apply_lim = h1.o.use_limiter && h1.o.limiter_mode !== :none
    zb = _zero_B_buffers_2d(h1)
    vE_cap = _hs_vE_cap_2d(h1)

    _hs_es_ssprk2_2d!(hs, moments!, FT(0.5) * Δt, zb, vE_cap, apply_lim; reuse_first_moments = true)

    _hs_sync_B_tot!(h1)
    _hs_copy_all!(hs, Val(:f0), Val(:f))
    bx_tot, by_tot, bz_tot = h1.B_tot
    @optional_timeit h1.o.timer "Boris Rotation" for h in hs
        boris_rotation_step_2d!(
            h.pool.f, h.pool.f0, h.pool, h.fields, h.basis, h.grid, Δt;
            n_active = h.n_active, Bx = bx_tot, By = by_tot, Bz = bz_tot,
            Ex = h.fields.Ex, Ey = h.fields.Ey, Ez = h.fields.Ez,
            vE_cap = vE_cap, conserve_mass = true,
        )
        apply_lim && _hs_limit!(h, h.pool.f)
    end

    _hs_es_ssprk2_2d!(hs, moments!, FT(0.5) * Δt, zb, vE_cap, apply_lim; reuse_first_moments = false)
    return nothing
end

"""
    boris_hybrid_step_2d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, ...)

Self-consistent 2D3V hybrid step coupling subcycled Faraday/Ohm half-steps around
the Strang-split Boris velocity-rotation Vlasov flow (`Adv+ES(dt/2) → BorisRot(dt) → Adv+ES(dt/2)`),
avoiding `v × B` double counting and supporting background fields `B0`, domain BCs, and obstacles.
"""
@inline boris_hybrid_step_2d!(
    pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V,
    mgr::BlockManager; kwargs...
) = _hybrid_step_2d_n!(Val(:boris_strang), pool, fields, basis, grid, mgr.n_active; kwargs...)

@inline boris_hybrid_step_2d!(
    pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V,
    dt::Real; kwargs...
) = _hybrid_step_2d_n!(Val(:boris_strang), pool, fields, basis, grid, size(pool.f, 6); dt = dt, kwargs...)

"""
    boris_hybrid_step_1d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, ...)

Self-consistent 1D3V hybrid step coupling subcycled Faraday/Ohm half-steps around
the Strang-split Boris velocity-rotation Vlasov flow (`Adv+ES(dt/2) → BorisRot(dt) → Adv+ES(dt/2)`),
avoiding `v × B` double counting and relaxing the gyro-frequency CFL limit.
"""
function boris_hybrid_step_1d!(
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D,
        basis::GLLBasis,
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
        use_limiter::Bool = false,
        limiter_mode::Symbol = :zhang_shu,
        periodic::Bool = true,
        timer = nothing,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FT}
    o = (;
        n_sub, field_solver, Te, gamma_e, electron_model, electron_mass,
        nu_en = Float64(nu_en), un = (Float64(un[1]), Float64(un[2]), Float64(un[3])),
        eta, eta_h, n_floor, use_limiter, limiter_mode, periodic, bc = nothing, timer, work = work, mgr,
    )
    return _strang_hybrid_step!(Val(:boris_strang), pool, fields, basis, grid, mgr.n_active, dt, o)
end

@inline function _cpu_boris_block_2d!(
        b::Int,
        dest::AbstractArray{FT, 6},
        src::AbstractArray{FT, 6},
        Bx, By, Bz,
        Ex, Ey, Ez,
        vE_cap::Float64,
        block_coords,
        P::Int,
        basis_v::GLLBasis{Pv, FT},
        grid::PhaseGrid2D3V{FT},
        dt::FT,
        Nx::Int,
        Ny::Int,
        nvx::Int,
        nvy::Int,
        nvz::Int
    ) where {Pv, FT}
    @inbounds begin
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        ivx = Int(block_coords[3, b])
        ivy = Int(block_coords[4, b])
        ivz = Int(block_coords[5, b])
        ξ = basis_v.ξ
        half = FT(0.5)
        vmax1 = grid.vmin[1] + grid.dv[1] * FT(nvx)
        vmax2 = grid.vmin[2] + grid.dv[2] * FT(nvy)
        vmax3 = grid.vmin[3] + grid.dv[3] * FT(nvz)
        use_exb = Ex !== nothing && Ey !== nothing && Ez !== nothing

        for α_y in 1:P, α_x in 1:P
            bx = FT(Bx[α_x, α_y, ix, iy])
            by = FT(By[α_x, α_y, ix, iy])
            bz = FT(Bz[α_x, α_y, ix, iy])
            B_mag = sqrt(bx * bx + by * by + bz * bz)
            if B_mag > eps(FT)
                b_hat = SVector{3, FT}(bx / B_mag, by / B_mag, bz / B_mag)
                θ = -grid.qm * B_mag * dt
                vEx = 0.0; vEy = 0.0; vEz = 0.0
                if use_exb
                    vEx, vEy, vEz, _, _, _ = _exb_drift_3(
                        Float64(Ex[α_x, α_y, ix, iy]),
                        Float64(Ey[α_x, α_y, ix, iy]),
                        Float64(Ez[α_x, α_y, ix, iy]),
                        Float64(bx), Float64(by), Float64(bz),
                        vE_cap,
                    )
                end
                vEx_ft = FT(vEx); vEy_ft = FT(vEy); vEz_ft = FT(vEz)
                for δ in 1:Pv
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                    for γ in 1:Pv
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                        for β in 1:Pv
                            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                            v_rel = SVector{3, FT}(vx - vEx_ft, vy - vEy_ft, vz - vEz_ft)
                            v_rot = rodrigues_rotate(v_rel, b_hat, -θ)
                            vx_orig = vEx_ft + v_rot[1]
                            vy_orig = vEy_ft + v_rot[2]
                            vz_orig = vEz_ft + v_rot[3]
                            if !(grid.vmin[1] <= vx_orig <= vmax1 && grid.vmin[2] <= vy_orig <= vmax2 && grid.vmin[3] <= vz_orig <= vmax3)
                                dest[β, γ, δ, α_x, α_y, b] = zero(FT)
                                continue
                            end

                            ivx_p = clamp(floor(Int, (vx_orig - grid.vmin[1]) * grid.dv_inv[1]) + 1, 1, nvx)
                            ivy_p = clamp(floor(Int, (vy_orig - grid.vmin[2]) * grid.dv_inv[2]) + 1, 1, nvy)
                            ivz_p = clamp(floor(Int, (vz_orig - grid.vmin[3]) * grid.dv_inv[3]) + 1, 1, nvz)

                            b_orig = _lookup_block_2d(block_coords, Nx, Ny, nvx, nvy, ix, iy, ivx_p, ivy_p, ivz_p)

                            xi_x = clamp(FT(2) * (vx_orig - (grid.vmin[1] + grid.dv[1] * FT(ivx_p - 1))) * grid.dv_inv[1] - one(FT), -one(FT), one(FT))
                            xi_y = clamp(FT(2) * (vy_orig - (grid.vmin[2] + grid.dv[2] * FT(ivy_p - 1))) * grid.dv_inv[2] - one(FT), -one(FT), one(FT))
                            xi_z = clamp(FT(2) * (vz_orig - (grid.vmin[3] + grid.dv[3] * FT(ivz_p - 1))) * grid.dv_inv[3] - one(FT), -one(FT), one(FT))

                            Lx = lagrange4(ξ, xi_x)
                            Ly = lagrange4(ξ, xi_y)
                            Lz = lagrange4(ξ, xi_z)

                            f_interp = zero(FT)
                            if b_orig != 0
                                for d in 1:Pv
                                    w_z = Lz[d]
                                    for g in 1:Pv
                                        w_yz = Ly[g] * w_z
                                        @_fma for b_idx in 1:Pv
                                            f_interp += Lx[b_idx] * w_yz * src[b_idx, g, d, α_x, α_y, b_orig]
                                        end
                                    end
                                end
                            end
                            dest[β, γ, δ, α_x, α_y, b] = f_interp
                        end
                    end
                end
            else
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    dest[β, γ, δ, α_x, α_y, b] = src[β, γ, δ, α_x, α_y, b]
                end
            end
        end
    end
    return nothing
end

macro _boris_2d_kernels(Pv)
    Pv isa Integer || error("@_boris_2d_kernels requires an integer literal")
    kname = Symbol("boris_rotation_kernel_2d_", Pv)
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    dest,
                    @Const(src),
                    @Const(Bx),
                    @Const(By),
                    @Const(Bz),
                    @Const(block_coords),
                    basis_v::GLLBasis{$Pv, FT},
                    grid::PhaseGrid2D3V{FT},
                    dt::FT,
                    Nx::Int,
                    Ny::Int,
                    nvx::Int,
                    nvy::Int,
                    nvz::Int,
                    ::Val{P}
                ) where {FT, P}
                β, γ, δ = @index(Local, NTuple)
                b = @index(Group, Linear)

                @inbounds begin
                    ix = block_coords[1, b]
                    iy = block_coords[2, b]
                    ivx = block_coords[3, b]
                    ivy = block_coords[4, b]
                    ivz = block_coords[5, b]

                    ξ = basis_v.ξ
                    vmax1 = grid.vmin[1] + grid.dv[1] * FT(nvx)
                    vmax2 = grid.vmin[2] + grid.dv[2] * FT(nvy)
                    vmax3 = grid.vmin[3] + grid.dv[3] * FT(nvz)

                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    v = SVector{3, FT}(vx, vy, vz)

                    for α_y in 1:P, α_x in 1:P
                        bx = FT(Bx[α_x, α_y, ix, iy])
                        by = FT(By[α_x, α_y, ix, iy])
                        bz = FT(Bz[α_x, α_y, ix, iy])
                        B_mag = sqrt(bx^2 + by^2 + bz^2)

                        if B_mag > eps(FT)
                            b_hat = SVector{3, FT}(bx / B_mag, by / B_mag, bz / B_mag)
                            θ = -grid.qm * B_mag * dt
                            # Trace backward to find original velocity
                            v_orig = rodrigues_rotate(v, b_hat, -θ)

                            vx_orig = v_orig[1]
                            vy_orig = v_orig[2]
                            vz_orig = v_orig[3]
                            if !(grid.vmin[1] <= vx_orig <= vmax1 && grid.vmin[2] <= vy_orig <= vmax2 && grid.vmin[3] <= vz_orig <= vmax3)
                                dest[β, γ, δ, α_x, α_y, b] = zero(FT)
                                continue
                            end

                            ivx_p = clamp(floor(Int, (vx_orig - grid.vmin[1]) * grid.dv_inv[1]) + 1, 1, nvx)
                            ivy_p = clamp(floor(Int, (vy_orig - grid.vmin[2]) * grid.dv_inv[2]) + 1, 1, nvy)
                            ivz_p = clamp(floor(Int, (vz_orig - grid.vmin[3]) * grid.dv_inv[3]) + 1, 1, nvz)

                            b_orig = _lookup_block_2d(block_coords, Nx, Ny, nvx, nvy, Int(ix), Int(iy), ivx_p, ivy_p, ivz_p)

                            xi_x = clamp(FT(2) * (vx_orig - (grid.vmin[1] + grid.dv[1] * FT(ivx_p - 1))) * grid.dv_inv[1] - one(FT), -one(FT), one(FT))
                            xi_y = clamp(FT(2) * (vy_orig - (grid.vmin[2] + grid.dv[2] * FT(ivy_p - 1))) * grid.dv_inv[2] - one(FT), -one(FT), one(FT))
                            xi_z = clamp(FT(2) * (vz_orig - (grid.vmin[3] + grid.dv[3] * FT(ivz_p - 1))) * grid.dv_inv[3] - one(FT), -one(FT), one(FT))

                            Lx = lagrange4(ξ, xi_x)
                            Ly = lagrange4(ξ, xi_y)
                            Lz = lagrange4(ξ, xi_z)

                            f_interp = zero(FT)
                            if b_orig != 0
                                for d in 1:$Pv
                                    w_z = Lz[d]
                                    for g in 1:$Pv
                                        w_yz = Ly[g] * w_z
                                        for b_idx in 1:$Pv
                                            f_interp += Lx[b_idx] * w_yz * src[b_idx, g, d, α_x, α_y, b_orig]
                                        end
                                    end
                                end
                            end
                            dest[β, γ, δ, α_x, α_y, b] = f_interp
                        else
                            dest[β, γ, δ, α_x, α_y, b] = src[β, γ, δ, α_x, α_y, b]
                        end
                    end
                end
            end

            function _launch_boris_2d!(
                    dest, src, Bx, By, Bz, block_coords,
                    basis_v::GLLBasis{$Pv, FT}, grid::PhaseGrid2D3V{FT},
                    dt::FT, Nx::Int, Ny::Int, nvx::Int, nvy::Int, nvz::Int,
                    n_act::Int, ::Val{P}
                ) where {FT, P}
                backend = get_backend(dest)
                kernel! = $(kname)(backend, ($Pv, $Pv, $Pv))
                kernel!(
                    dest, src, Bx, By, Bz, block_coords,
                    basis_v, grid, dt, Nx, Ny, nvx, nvy, nvz, Val(P);
                    ndrange = ($Pv, $Pv, $Pv * n_act)
                )
                _sync_cpu_ka!(backend)
                return nothing
            end
        end
    )
end

@_boris_2d_kernels 2
@_boris_2d_kernels 3
@_boris_2d_kernels 4
@_boris_2d_kernels 5

@inline function _boris_nv_extents_2d(block_coords, n_act::Int)
    coords_h = _host_array(block_coords)
    nvx = 0; nvy = 0; nvz = 0
    @inbounds for b in 1:n_act
        nvx = max(nvx, Int(coords_h[3, b]))
        nvy = max(nvy, Int(coords_h[4, b]))
        nvz = max(nvz, Int(coords_h[5, b]))
    end
    return nvx, nvy, nvz
end

function _conserve_mass_2d!(
        dest::AbstractArray{FT, 6},
        src::AbstractArray{FT, 6},
        block_coords,
        bv::GLLBasis{Pv, FT},
        Nx::Int, Ny::Int, n_act::Int, P::Int,
    ) where {Pv, FT}
    wv = bv.w
    n_src = zeros(Float64, P, P, Nx, Ny)
    n_dst = zeros(Float64, P, P, Nx, Ny)
    @inbounds for b in 1:n_act
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        for α_y in 1:P, α_x in 1:P
            ss = 0.0; sd = 0.0
            for δ in 1:Pv
                wz = Float64(wv[δ])
                for γ in 1:Pv
                    wyz = Float64(wv[γ]) * wz
                    for β in 1:Pv
                        w = Float64(wv[β]) * wyz
                        ss += w * Float64(src[β, γ, δ, α_x, α_y, b])
                        sd += w * Float64(dest[β, γ, δ, α_x, α_y, b])
                    end
                end
            end
            n_src[α_x, α_y, ix, iy] += ss
            n_dst[α_x, α_y, ix, iy] += sd
        end
    end
    scale = ones(FT, P, P, Nx, Ny)
    @inbounds for iy in 1:Ny, ix in 1:Nx, α_y in 1:P, α_x in 1:P
        ns = n_src[α_x, α_y, ix, iy]
        nd = n_dst[α_x, α_y, ix, iy]
        if nd > 1.0e-12 && ns > 1.0e-12
            scale[α_x, α_y, ix, iy] = FT(clamp(ns / nd, 0.85, 1.15))
        end
    end
    @_cpu_batch for b in 1:n_act
        @inbounds begin
            ix = Int(block_coords[1, b])
            iy = Int(block_coords[2, b])
            for α_y in 1:P, α_x in 1:P
                fac = scale[α_x, α_y, ix, iy]
                fac == one(FT) && continue
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    dest[β, γ, δ, α_x, α_y, b] *= fac
                end
            end
        end
    end
    return nothing
end

@inline function _bspline3_weights(t::FT) where {FT}
    om = one(FT) - t
    t2 = t * t
    t3 = t2 * t
    inv6 = FT(1 / 6)
    return (
        om * om * om * inv6,
        (FT(3) * t3 - FT(6) * t2 + FT(4)) * inv6,
        (-FT(3) * t3 + FT(3) * t2 + FT(3) * t + one(FT)) * inv6,
        t3 * inv6,
    )
end

@inline function _bspline_prefilter_1d!(v::Vector{FT}, wc::Vector{FT}, n::Int) where {FT}
    @inbounds begin
        wc[1] = zero(FT)
        four = FT(4)
        six = FT(6)
        one_ft = one(FT)
        for i in 2:(n - 1)
            denom = four - wc[i - 1]
            wc[i] = one_ft / denom
            v[i] = (six * v[i] - v[i - 1]) / denom
        end
        for i in (n - 1):-1:2
            v[i] -= wc[i] * v[i + 1]
        end
    end
    return nothing
end

function _bspline_prefilter_3d!(c::Array{FT, 3}, line::Vector{FT}, wc::Vector{FT}) where {FT}
    nx, ny, nz = size(c)
    @inbounds for k in 1:nz, j in 1:ny
        for i in 1:nx
            line[i] = c[i, j, k]
        end
        _bspline_prefilter_1d!(line, wc, nx)
        for i in 1:nx
            c[i, j, k] = line[i]
        end
    end
    @inbounds for k in 1:nz, i in 1:nx
        for j in 1:ny
            line[j] = c[i, j, k]
        end
        _bspline_prefilter_1d!(line, wc, ny)
        for j in 1:ny
            c[i, j, k] = line[j]
        end
    end
    @inbounds for j in 1:ny, i in 1:nx
        for k in 1:nz
            line[k] = c[i, j, k]
        end
        _bspline_prefilter_1d!(line, wc, nz)
        for k in 1:nz
            c[i, j, k] = line[k]
        end
    end
    return nothing
end

@inline function _is_canonical_dense_2d(coords, Nx::Int, Ny::Int, nvx::Int, nvy::Int, nvz::Int, n_act::Int)::Bool
    n_act == Nx * Ny * nvx * nvy * nvz || return false
    size(coords, 2) >= n_act || return false
    @inbounds begin
        coords[1, 1] == 1 && coords[2, 1] == 1 && coords[3, 1] == 1 &&
            coords[4, 1] == 1 && coords[5, 1] == 1 || return false
        coords[1, n_act] == Nx && coords[2, n_act] == Ny && coords[3, n_act] == nvx &&
            coords[4, n_act] == nvy && coords[5, n_act] == nvz || return false
        if n_act >= 2
            ex_ix = Nx > 1 ? 2 : 1
            ex_iy = Nx > 1 ? 1 : (Ny > 1 ? 2 : 1)
            coords[1, 2] == ex_ix && coords[2, 2] == ex_iy || return false
        end
    end
    return true
end

function _boris_qmsl_pv2_2d!(
        dest::Array{FT, 6}, src::Array{FT, 6},
        Bx, By, Bz, Ex, Ey, Ez, vE_cap::Float64, conserve_mass::Bool,
        P::Int, grid::PhaseGrid2D3V{FT}, dt_ft::FT,
        Nx::Int, Ny::Int, nvx::Int, nvy::Int, nvz::Int
    ) where {FT}
    nxy = Nx * Ny
    nn = P * P
    use_exb = Ex !== nothing && Ey !== nothing && Ez !== nothing
    vmin1 = Float64(grid.vmin[1])
    vmin2 = Float64(grid.vmin[2])
    vmin3 = Float64(grid.vmin[3])
    dv1 = Float64(grid.dv[1])
    dv2 = Float64(grid.dv[2])
    dv3 = Float64(grid.dv[3])
    dvi1 = Float64(grid.dv_inv[1])
    dvi2 = Float64(grid.dv_inv[2])
    dvi3 = Float64(grid.dv_inv[3])
    qm_dt = Float64(grid.qm) * Float64(dt_ft)
    nmax = max(nvx, nvy, nvz) + 1
    nt = Threads.maxthreadid()
    orig_t = [zeros(FT, nvx + 1, nvy + 1, nvz + 1, nn) for _ in 1:nt]
    nod_t = [zeros(FT, nvx + 1, nvy + 1, nvz + 1) for _ in 1:nt]
    out_t = [zeros(FT, nvx + 1, nvy + 1, nvz + 1, nn) for _ in 1:nt]
    line_t = [zeros(FT, nmax) for _ in 1:nt]
    wc_t = [zeros(FT, nmax) for _ in 1:nt]
    nsrc_t = [zeros(Float64, nn) for _ in 1:nt]
    ndst_t = [zeros(Float64, nn) for _ in 1:nt]
    skip_t = [falses(nn) for _ in 1:nt]
    half_ft = FT(0.5)
    nvx_f = Float64(nvx)
    nvy_f = Float64(nvy)
    nvz_f = Float64(nvz)

    @_cpu_batch for cell_idx in 1:nxy
        tid = Threads.threadid()
        orig = orig_t[tid]
        nod = nod_t[tid]
        out = out_t[tid]
        line = line_t[tid]
        wc = wc_t[tid]
        nsrc = nsrc_t[tid]
        ndst = ndst_t[tid]
        sk = skip_t[tid]
        ix = ((cell_idx - 1) % Nx) + 1
        iy = ((cell_idx - 1) ÷ Nx) + 1
        @inbounds begin
            fill!(orig, zero(FT))
            fill!(nsrc, 0.0)
            fill!(ndst, 0.0)

            for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                b = cell_idx + nxy * ((ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1)))
                sp = 0
                for α_y in 1:P, α_x in 1:P
                    sp += 1
                    s_loc = 0.0
                    for d in 1:2, c in 1:2, a in 1:2
                        fv = src[a, c, d, α_x, α_y, b]
                        s_loc += Float64(fv)
                        orig[ivx + a - 1, ivy + c - 1, ivz + d - 1, sp] += fv
                    end
                    nsrc[sp] += s_loc
                end
            end

            sp = 0
            for α_y in 1:P, α_x in 1:P
                sp += 1
                bx = Float64(Bx[α_x, α_y, ix, iy])
                by = Float64(By[α_x, α_y, ix, iy])
                bz = Float64(Bz[α_x, α_y, ix, iy])
                B_mag = sqrt(bx * bx + by * by + bz * bz)
                if B_mag <= 1.0e-15
                    sk[sp] = true
                    continue
                end
                sk[sp] = false
                b_hat1 = bx / B_mag
                b_hat2 = by / B_mag
                b_hat3 = bz / B_mag
                α = qm_dt * B_mag
                ct = cos(α)
                st = sin(α)
                omc = 1.0 - ct
                vEx = 0.0
                vEy = 0.0
                vEz = 0.0
                if use_exb
                    vEx, vEy, vEz, _, _, _ = _exb_drift_3(
                        Float64(Ex[α_x, α_y, ix, iy]),
                        Float64(Ey[α_x, α_y, ix, iy]),
                        Float64(Ez[α_x, α_y, ix, iy]),
                        bx, by, bz, vE_cap,
                    )
                end

                for K in 1:(nvz + 1)
                    mk = (K == 1 || K == nvz + 1) ? one(FT) : half_ft
                    for J in 1:(nvy + 1)
                        mjk = ((J == 1 || J == nvy + 1) ? one(FT) : half_ft) * mk
                        for I in 1:(nvx + 1)
                            m = ((I == 1 || I == nvx + 1) ? one(FT) : half_ft) * mjk
                            v = orig[I, J, K, sp] * m
                            orig[I, J, K, sp] = v
                            nod[I, J, K] = v
                        end
                    end
                end
                _bspline_prefilter_3d!(nod, line, wc)

                for K in 1:(nvz + 1)
                    vz_r = vmin3 + dv3 * (K - 1) - vEz
                    for J in 1:(nvy + 1)
                        vy_r = vmin2 + dv2 * (J - 1) - vEy
                        for I in 1:(nvx + 1)
                            vx_r = vmin1 + dv1 * (I - 1) - vEx
                            dotbv = b_hat1 * vx_r + b_hat2 * vy_r + b_hat3 * vz_r
                            cx = b_hat2 * vz_r - b_hat3 * vy_r
                            cy = b_hat3 * vx_r - b_hat1 * vz_r
                            cz = b_hat1 * vy_r - b_hat2 * vx_r
                            vx_s = vEx + vx_r * ct + cx * st + b_hat1 * dotbv * omc
                            vy_s = vEy + vy_r * ct + cy * st + b_hat2 * dotbv * omc
                            vz_s = vEz + vz_r * ct + cz * st + b_hat3 * dotbv * omc
                            fx = (vx_s - vmin1) * dvi1
                            fy = (vy_s - vmin2) * dvi2
                            fz = (vz_s - vmin3) * dvi3
                            if !(0.0 <= fx <= nvx_f && 0.0 <= fy <= nvy_f && 0.0 <= fz <= nvz_f)
                                out[I, J, K, sp] = zero(FT)
                                continue
                            end
                            ix_s = clamp(floor(Int, fx) + 1, 1, nvx)
                            iy_s = clamp(floor(Int, fy) + 1, 1, nvy)
                            iz_s = clamp(floor(Int, fz) + 1, 1, nvz)
                            tx = FT(fx - (ix_s - 1))
                            ty = FT(fy - (iy_s - 1))
                            tz = FT(fz - (iz_s - 1))
                            wx = _bspline3_weights(tx)
                            wy = _bspline3_weights(ty)
                            wz = _bspline3_weights(tz)
                            val = zero(FT)
                            for m3 in 1:4
                                kk = clamp(iz_s + m3 - 2, 1, nvz + 1)
                                s2 = zero(FT)
                                for m2 in 1:4
                                    jj = clamp(iy_s + m2 - 2, 1, nvy + 1)
                                    s1 = zero(FT)
                                    for m1 in 1:4
                                        ii = clamp(ix_s + m1 - 2, 1, nvx + 1)
                                        s1 += wx[m1] * nod[ii, jj, kk]
                                    end
                                    s2 += wy[m2] * s1
                                end
                                val += wz[m3] * s2
                            end
                            v00 = orig[ix_s, iy_s, iz_s, sp]
                            lo = v00
                            hi = v00
                            for dk in 0:1, dj in 0:1, di in 0:1
                                v0 = orig[ix_s + di, iy_s + dj, iz_s + dk, sp]
                                lo = min(lo, v0)
                                hi = max(hi, v0)
                            end
                            out[I, J, K, sp] = clamp(val, lo, hi)
                        end
                    end
                end
            end

            if conserve_mass
                for sp in 1:nn
                    sk[sp] && continue
                    s_d = 0.0
                    for K in 1:(nvz + 1)
                        wk = (K == 1 || K == nvz + 1) ? 1.0 : 2.0
                        for J in 1:(nvy + 1)
                            wjk = ((J == 1 || J == nvy + 1) ? 1.0 : 2.0) * wk
                            for I in 1:(nvx + 1)
                                w = ((I == 1 || I == nvx + 1) ? 1.0 : 2.0) * wjk
                                s_d += w * Float64(out[I, J, K, sp])
                            end
                        end
                    end
                    ndst[sp] = s_d
                end
            end

            for ivz in 1:nvz, ivy in 1:nvy, ivx in 1:nvx
                b = cell_idx + nxy * ((ivx - 1) + nvx * ((ivy - 1) + nvy * (ivz - 1)))
                sp = 0
                for α_y in 1:P, α_x in 1:P
                    sp += 1
                    if sk[sp]
                        for d in 1:2, c in 1:2, a in 1:2
                            dest[a, c, d, α_x, α_y, b] = src[a, c, d, α_x, α_y, b]
                        end
                    else
                        fac = (conserve_mass && ndst[sp] > 1.0e-12 && nsrc[sp] > 1.0e-12) ?
                            FT(clamp(nsrc[sp] / ndst[sp], 0.85, 1.15)) : one(FT)
                        for d in 1:2, c in 1:2, a in 1:2
                            dest[a, c, d, α_x, α_y, b] = out[ivx + a - 1, ivy + c - 1, ivz + d - 1, sp] * fac
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function _boris_rotation_2d_dispatch!(
        dest::Dest, src::Src, pool::PhaseSpacePool2D3V,
        Bx::BA, By::BA, Bz::BA,
        Ex, Ey, Ez, vE_cap::Float64, conserve_mass::Bool,
        basis::GLLBasis{P, FT}, bv::GLLBasis{Pv, FT},
        grid::PhaseGrid2D3V{FT}, dt_ft::FT,
        Nx::Int, Ny::Int, nvx::Int, nvy::Int, nvz::Int, n_act::Int,
        interp::Symbol
    ) where {Dest, Src, BA, P, Pv, FT}
    if dest isa Array && src isa Array && !_FORCE_KA_CPU[]
        if Pv == 2 && interp !== :gll && nvx >= 2 && nvy >= 2 && nvz >= 2 &&
                _is_canonical_dense_2d(pool.block_coords, Nx, Ny, nvx, nvy, nvz, n_act)
            return _boris_qmsl_pv2_2d!(
                dest, src, Bx, By, Bz, Ex, Ey, Ez, vE_cap, conserve_mass,
                P, grid, dt_ft, Nx, Ny, nvx, nvy, nvz,
            )
        end
        bc_coords = pool.block_coords
        @_cpu_batch for b in 1:n_act
            @inbounds _cpu_boris_block_2d!(
                b, dest, src, Bx, By, Bz, Ex, Ey, Ez, vE_cap, bc_coords, P, bv, grid, dt_ft, Nx, Ny, nvx, nvy, nvz
            )
        end
        conserve_mass && _conserve_mass_2d!(dest, src, bc_coords, bv, Nx, Ny, n_act, P)
        return nothing
    end
    return _launch_boris_2d!(
        dest, src, Bx, By, Bz, pool.block_coords,
        bv, grid, dt_ft, Nx, Ny, nvx, nvy, nvz, n_act, Val(P)
    )
end

function boris_rotation_step_2d!(
        dest, src, pool::PhaseSpacePool2D3V, fields::HybridFields2D,
        basis::GLLBasis{P, FT}, grid::PhaseGrid2D3V{FT}, dt::Real;
        n_active::Integer = size(pool.f, 6),
        Bx = fields.Bx,
        By = fields.By,
        Bz = fields.Bz,
        Ex = nothing,
        Ey = nothing,
        Ez = nothing,
        vE_cap::Real = Inf,
        conserve_mass::Bool = false,
        Nv::Union{Nothing, NTuple{3, Int}} = nothing,
        basis_v::Union{Nothing, GLLBasis} = nothing,
        interp::Symbol = :auto
    ) where {P, FT}
    interp in (:auto, :qmsl_bspline, :gll) ||
        throw(ArgumentError("unknown interp = $(repr(interp)); expected :auto, :qmsl_bspline, or :gll"))
    n_act = Int(n_active)
    n_act == 0 && return nothing
    Nx = size(fields.By, 3)
    Ny = size(fields.By, 4)
    nvx, nvy, nvz = Nv === nothing ? _boris_nv_extents_2d(pool.block_coords, n_act) : Nv
    Pv = size(src, 1)
    dt_ft = FT(dt)
    vE_c = Float64(vE_cap)
    if basis_v !== nothing
        return _boris_rotation_2d_dispatch!(
            dest, src, pool, Bx, By, Bz, Ex, Ey, Ez, vE_c, conserve_mass, basis, basis_v, grid, dt_ft, Nx, Ny, nvx, nvy, nvz, n_act, interp
        )
    elseif Pv == P
        return _boris_rotation_2d_dispatch!(
            dest, src, pool, Bx, By, Bz, Ex, Ey, Ez, vE_c, conserve_mass, basis, basis, grid, dt_ft, Nx, Ny, nvx, nvy, nvz, n_act, interp
        )
    elseif Pv == 2
        return _boris_rotation_2d_dispatch!(
            dest, src, pool, Bx, By, Bz, Ex, Ey, Ez, vE_c, conserve_mass, basis, gll_basis(Val(2), FT), grid, dt_ft, Nx, Ny, nvx, nvy, nvz, n_act, interp
        )
    elseif Pv == 3
        return _boris_rotation_2d_dispatch!(
            dest, src, pool, Bx, By, Bz, Ex, Ey, Ez, vE_c, conserve_mass, basis, gll_basis(Val(3), FT), grid, dt_ft, Nx, Ny, nvx, nvy, nvz, n_act, interp
        )
    elseif Pv == 4
        return _boris_rotation_2d_dispatch!(
            dest, src, pool, Bx, By, Bz, Ex, Ey, Ez, vE_c, conserve_mass, basis, gll_basis(Val(4), FT), grid, dt_ft, Nx, Ny, nvx, nvy, nvz, n_act, interp
        )
    end
    return _boris_rotation_2d_dispatch!(
        dest, src, pool, Bx, By, Bz, Ex, Ey, Ez, vE_c, conserve_mass, basis, gll_basis(Val(Pv), FT), grid, dt_ft, Nx, Ny, nvx, nvy, nvz, n_act, interp
    )
end

const boris_rotation_kernel_2d! = boris_rotation_kernel_2d_4

"""
    boris_strang_step_2d!(pool, fields, basis, grid; dt, N_sub_fields=4, gamma_e=5/3, T_e=0.5, eta=0.0)

Second-order Strang-split Boris operator in 2D3V:
1. Exact Boris velocity rotation: dt / 2
2. Spatial advection + electrostatic acceleration: dt
3. Subcycled Faraday-GLM field solve
4. Exact Boris velocity rotation: dt / 2
"""
function boris_strang_step_2d!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D,
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT};
        dt::Real,
        N_sub_fields::Int = 4,
        gamma_e::Real = 5 / 3,
        T_e::Real = 0.5,
        eta::Real = 0.0,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FT}
    Δt = FT(dt)
    dt_half = Δt * FT(0.5)
    n_act = size(pool.f, 6)

    # 1. R(dt/2)
    boris_rotation_step_2d!(pool.f0, pool.f, pool, fields, basis, grid, dt_half; n_active = n_act)
    _copy_active!(pool.f, pool.f0, n_act)

    # 2. Advection + Field step: A(dt)
    ssp_rk2_lowstorage_hybrid_step_2d!(
        pool, fields, basis, grid, Δt;
        n_sub = N_sub_fields,
        Te = T_e,
        eta = eta,
        work = work
    )

    # 3. R(dt/2)
    boris_rotation_step_2d!(pool.f0, pool.f, pool, fields, basis, grid, dt_half; n_active = n_act)
    _copy_active!(pool.f, pool.f0, n_act)

    return nothing
end

@inline function _cpu_boris_block_3d!(
        b::Int,
        dest::AbstractArray{FT, 7},
        src::AbstractArray{FT, 7},
        Bx, By, Bz,
        block_coords,
        basis::GLLBasis{P, FT},
        grid::PhaseGrid3D3V{FT},
        dt::FT,
        Nx::Int,
        Ny::Int,
        Nz::Int,
        nvx::Int,
        nvy::Int,
        nvz::Int
    ) where {P, FT}
    @inbounds begin
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        iz = Int(block_coords[3, b])
        ivx = Int(block_coords[4, b])
        ivy = Int(block_coords[5, b])
        ivz = Int(block_coords[6, b])
        ξ = basis.ξ
        half = FT(0.5)

        for α_z in 1:P, α_y in 1:P, α_x in 1:P
            bx = FT(Bx[α_x, α_y, α_z, ix, iy, iz])
            by = FT(By[α_x, α_y, α_z, ix, iy, iz])
            bz = FT(Bz[α_x, α_y, α_z, ix, iy, iz])
            B_mag = sqrt(bx * bx + by * by + bz * bz)
            if B_mag > eps(FT)
                b_hat = SVector{3, FT}(bx / B_mag, by / B_mag, bz / B_mag)
                θ = -grid.qm * B_mag * dt
                for δ in 1:P
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * half)
                    for γ in 1:P
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)
                        for β in 1:P
                            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
                            v_orig = rodrigues_rotate(SVector{3, FT}(vx, vy, vz), b_hat, -θ)

                            vx_orig = clamp(v_orig[1], grid.vmin[1], grid.vmin[1] + grid.dv[1] * nvx)
                            vy_orig = clamp(v_orig[2], grid.vmin[2], grid.vmin[2] + grid.dv[2] * nvy)
                            vz_orig = clamp(v_orig[3], grid.vmin[3], grid.vmin[3] + grid.dv[3] * nvz)

                            ivx_p = clamp(floor(Int, (vx_orig - grid.vmin[1]) * grid.dv_inv[1]) + 1, 1, nvx)
                            ivy_p = clamp(floor(Int, (vy_orig - grid.vmin[2]) * grid.dv_inv[2]) + 1, 1, nvy)
                            ivz_p = clamp(floor(Int, (vz_orig - grid.vmin[3]) * grid.dv_inv[3]) + 1, 1, nvz)

                            b_orig = _lookup_block_3d(block_coords, Nx, Ny, Nz, nvx, nvy, ix, iy, iz, ivx_p, ivy_p, ivz_p)

                            xi_x = clamp(FT(2) * (vx_orig - (grid.vmin[1] + grid.dv[1] * FT(ivx_p - 1))) * grid.dv_inv[1] - one(FT), -one(FT), one(FT))
                            xi_y = clamp(FT(2) * (vy_orig - (grid.vmin[2] + grid.dv[2] * FT(ivy_p - 1))) * grid.dv_inv[2] - one(FT), -one(FT), one(FT))
                            xi_z = clamp(FT(2) * (vz_orig - (grid.vmin[3] + grid.dv[3] * FT(ivz_p - 1))) * grid.dv_inv[3] - one(FT), -one(FT), one(FT))

                            Lx = lagrange4(ξ, xi_x)
                            Ly = lagrange4(ξ, xi_y)
                            Lz = lagrange4(ξ, xi_z)

                            f_interp = zero(FT)
                            if b_orig != 0
                                for d in 1:P
                                    w_z = Lz[d]
                                    for g in 1:P
                                        w_yz = Ly[g] * w_z
                                        @_fma for b_idx in 1:P
                                            f_interp += Lx[b_idx] * w_yz * src[b_idx, g, d, α_x, α_y, α_z, b_orig]
                                        end
                                    end
                                end
                            end
                            dest[β, γ, δ, α_x, α_y, α_z, b] = f_interp
                        end
                    end
                end
            else
                for δ in 1:P, γ in 1:P, β in 1:P
                    dest[β, γ, δ, α_x, α_y, α_z, b] = src[β, γ, δ, α_x, α_y, α_z, b]
                end
            end
        end
    end
    return nothing
end

macro _boris_3d_kernels(P)
    P isa Integer || error("@_boris_3d_kernels requires an integer literal")
    kname = Symbol("boris_rotation_kernel_3d_", P)
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    dest,
                    @Const(src),
                    @Const(Bx),
                    @Const(By),
                    @Const(Bz),
                    @Const(block_coords),
                    basis::GLLBasis{$P, FT},
                    grid::PhaseGrid3D3V{FT},
                    dt::FT,
                    Nx::Int,
                    Ny::Int,
                    Nz::Int,
                    nvx::Int,
                    nvy::Int,
                    nvz::Int
                ) where {FT}
                β, γ, δ, α_x = @index(Local, NTuple)
                b = @index(Group, Linear)

                @inbounds begin
                    ix = block_coords[1, b]
                    iy = block_coords[2, b]
                    iz = block_coords[3, b]
                    ivx = block_coords[4, b]
                    ivy = block_coords[5, b]
                    ivz = block_coords[6, b]

                    ξ = basis.ξ

                    vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
                    vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
                    v = SVector{3, FT}(vx, vy, vz)

                    for α_z in 1:$P, α_y in 1:$P
                        bx = FT(Bx[α_x, α_y, α_z, ix, iy, iz])
                        by = FT(By[α_x, α_y, α_z, ix, iy, iz])
                        bz = FT(Bz[α_x, α_y, α_z, ix, iy, iz])
                        B_mag = sqrt(bx^2 + by^2 + bz^2)

                        if B_mag > eps(FT)
                            b_hat = SVector{3, FT}(bx / B_mag, by / B_mag, bz / B_mag)
                            θ = -grid.qm * B_mag * dt
                            v_orig = rodrigues_rotate(v, b_hat, -θ)

                            vx_orig = clamp(v_orig[1], grid.vmin[1], grid.vmin[1] + grid.dv[1] * nvx)
                            vy_orig = clamp(v_orig[2], grid.vmin[2], grid.vmin[2] + grid.dv[2] * nvy)
                            vz_orig = clamp(v_orig[3], grid.vmin[3], grid.vmin[3] + grid.dv[3] * nvz)

                            ivx_p = clamp(floor(Int, (vx_orig - grid.vmin[1]) * grid.dv_inv[1]) + 1, 1, nvx)
                            ivy_p = clamp(floor(Int, (vy_orig - grid.vmin[2]) * grid.dv_inv[2]) + 1, 1, nvy)
                            ivz_p = clamp(floor(Int, (vz_orig - grid.vmin[3]) * grid.dv_inv[3]) + 1, 1, nvz)

                            b_orig = _lookup_block_3d(block_coords, Nx, Ny, Nz, nvx, nvy, Int(ix), Int(iy), Int(iz), ivx_p, ivy_p, ivz_p)

                            xi_x = FT(2) * (vx_orig - (grid.vmin[1] + grid.dv[1] * FT(ivx_p - 1))) * grid.dv_inv[1] - one(FT)
                            xi_y = FT(2) * (vy_orig - (grid.vmin[2] + grid.dv[2] * FT(ivy_p - 1))) * grid.dv_inv[2] - one(FT)
                            xi_z = FT(2) * (vz_orig - (grid.vmin[3] + grid.dv[3] * FT(ivz_p - 1))) * grid.dv_inv[3] - one(FT)

                            xi_x = clamp(xi_x, -one(FT), one(FT))
                            xi_y = clamp(xi_y, -one(FT), one(FT))
                            xi_z = clamp(xi_z, -one(FT), one(FT))

                            Lx = lagrange4(ξ, xi_x)
                            Ly = lagrange4(ξ, xi_y)
                            Lz = lagrange4(ξ, xi_z)

                            f_interp = zero(FT)
                            if b_orig != 0
                                for d in 1:$P
                                    w_z = Lz[d]
                                    for g in 1:$P
                                        w_yz = Ly[g] * w_z
                                        for b_idx in 1:$P
                                            f_interp += Lx[b_idx] * w_yz * src[b_idx, g, d, α_x, α_y, α_z, b_orig]
                                        end
                                    end
                                end
                            end
                            dest[β, γ, δ, α_x, α_y, α_z, b] = f_interp
                        else
                            dest[β, γ, δ, α_x, α_y, α_z, b] = src[β, γ, δ, α_x, α_y, α_z, b]
                        end
                    end
                end
            end

            # boris_rotation_step_3d!(dest, src, pool, fields, basis, grid, dt; n_active)
            #
            # Exact rigid-body analytical rotation of the 3D velocity coordinates under the
            # magnetic field B in 3D3V.  Emitted once per degree by the macro around this block;
            # a docstring cannot live inside a `quote` because `@doc` resolves names at parse time.
            function boris_rotation_step_3d!(
                    dest, src, pool::PhaseSpacePool3D3V, fields::HybridFields3D,
                    basis::GLLBasis{$P, FT}, grid::PhaseGrid3D3V{FT}, dt::Real;
                    n_active::Integer = size(pool.f, 7)
                ) where {FT}
                n_act = Int(n_active)
                n_act == 0 && return nothing
                Nx = size(fields.By, 4)
                Ny = size(fields.By, 5)
                Nz = size(fields.By, 6)
                nvx = round(Int, (abs(grid.vmin[1]) * 2) * grid.dv_inv[1])
                nvy = round(Int, (abs(grid.vmin[2]) * 2) * grid.dv_inv[2])
                nvz = round(Int, (abs(grid.vmin[3]) * 2) * grid.dv_inv[3])

                if dest isa Array && !_FORCE_KA_CPU[]
                    dt_ft = FT(dt)
                    Bx_a = fields.Bx; By_a = fields.By; Bz_a = fields.Bz
                    bc_coords = pool.block_coords
                    @_cpu_batch for b in 1:n_act
                        @inbounds _cpu_boris_block_3d!(
                            b, dest, src, Bx_a, By_a, Bz_a, bc_coords, basis, grid, dt_ft, Nx, Ny, Nz, nvx, nvy, nvz
                        )
                    end
                    return nothing
                end

                backend = get_backend(dest)
                kernel! = $(kname)(backend, ($P, $P, $P, $P))
                kernel!(
                    dest, src, fields.Bx, fields.By, fields.Bz, pool.block_coords,
                    basis, grid, FT(dt), Nx, Ny, Nz, nvx, nvy, nvz;
                    ndrange = ($P, $P, $P, $P * n_act)
                )
                _sync_cpu_ka!(backend)
                return nothing
            end
        end
    )
end

@_boris_3d_kernels 2
@_boris_3d_kernels 3
@_boris_3d_kernels 4
@_boris_3d_kernels 5

const boris_rotation_kernel_3d! = boris_rotation_kernel_3d_4

end # module CFLAlleviation
