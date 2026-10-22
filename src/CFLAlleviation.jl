module CFLAlleviation

using KernelAbstractions
using StaticArrays
using ..BasisGLL: GLLBasis, GLLBasis4
using ..Grids: PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager
using ..Grids2D: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids3D: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using ..KernelsVlasov: upwind_flux
using ..KernelsMoments: compute_moments!
using ..KernelsMoments2D: compute_moments_2d!
using ..FieldSolver: solve_fields_subcycled!, compute_ohm_electric_field!
using ..FieldSolver2D: solve_fields_subcycled_2d!, compute_ohm_electric_field_2d!
using ..TimeIntegration: ssp_rk2_lowstorage_hybrid_step_2d!

export VelocityShells, classify_velocity_shells,
    lagrange4, rodrigues_rotate,
    vlasov_dg_stage_update_subset!, vlasov_dg_stage_update_subset_2d!,
    lts_vlasov_step_1d!, lts_hybrid_step_1d!,
    lts_vlasov_step_2d!, lts_hybrid_step_2d!,
    boris_rotation_step_1d!, boris_strang_step_1d!,
    boris_rotation_step_2d!, boris_strang_step_2d!,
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
    coords_h = Array(pool.block_coords)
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
    coords_h = Array(pool.block_coords)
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
    core_dev = KernelAbstractions.allocate(backend, Int32, length(core))
    tail_dev = KernelAbstractions.allocate(backend, Int32, length(tail))
    copyto!(core_dev, core)
    copyto!(tail_dev, tail)

    return VelocityShells(core_dev, tail_dev, length(core), length(tail), Float64(r_core))
end

# --- Subsection: 1D3V Multi-Rate Subset Stage Update Kernels ---

# Degree-specialized LTS subset-stage kernel.  The launch geometry is a compile-time
# constant, so the degree has to be substituted at parse time.
macro _vlasov_subset_kernels(P)
    P isa Integer || error("@_vlasov_subset_kernels requires an integer literal")
    kname = Symbol("vlasov_dg_stage_subset_kernel_", P)
    return esc(quote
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
    subset_idx = @index(Group, NTuple)[4]
    b = subset_indices[subset_idx]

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
            fp = nb == 0 ? f_bc_right[β, γ, δ, b] : f_src[β, γ, δ, 1, nb]
            flux_R = upwind_flux(vx, sh[β, γ, δ, $P], fp)
            Lx += flux_R * winv[$P]
        elseif α == 1
            nb = neighbors[2, b]
            fm = nb == 0 ? f_bc_left[β, γ, δ, b] : f_src[β, γ, δ, $P, nb]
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
    end)
end

@_vlasov_subset_kernels 2
@_vlasov_subset_kernels 3
@_vlasov_subset_kernels 4
@_vlasov_subset_kernels 5

const vlasov_dg_stage_subset_kernel! = vlasov_dg_stage_subset_kernel_4

@inline function _copy_blocks!(dst, src, blocks)
    isempty(blocks) && return nothing
    length(src) == 0 && throw(ArgumentError("LTS needs `pool.rhs` as a staging register; build the pool with `low_storage = false`"))
    selectdim(dst, ndims(dst), blocks) .= selectdim(src, ndims(src), blocks)
    return nothing
end

# Velocity multi-rate step shared by `lts_vlasov_step_{1d,2d}!` (rewritten in Phase 14,
# M68).  The tail takes two Heun steps of dt/2 with its core neighbours frozen at fⁿ;
# the core takes one Heun step of dt with its tail neighbours frozen at fⁿ.  Each shell
# is second order internally; the shell interface is coupled at first order and its
# fluxes are not matched, so mass is conserved only to the interface coupling error.
#
# `pool.rhs` is the stage register.  Before each group of stages its untouched blocks
# are set to fⁿ, because the update reads neighbour nodes from its source array.
#
# The previous version used dt/2 in the first tail stage and dt in the second, which
# advanced the tail by (3/4) dt, and advanced the core by a forward-Euler step.
function _lts_step!(update!, pool, fields, basis, grid, shells, Δt::FT) where {FT}
    f, f0, r = pool.f, pool.f0, pool.rhs
    tail, core = shells.tail_blocks, shells.core_blocks
    h = Δt / 2
    copyto!(f0, f)

    # Tail: two Heun steps of length h.
    _copy_blocks!(r, f0, core)
    update!(r, f0, f0, one(FT), zero(FT), h, tail, pool, fields, basis, grid)
    update!(f, r, f0, FT(0.5), FT(0.5), FT(0.5) * h, tail, pool, fields, basis, grid)
    update!(r, f, f, zero(FT), one(FT), h, tail, pool, fields, basis, grid)
    update!(f, r, f, FT(0.5), FT(0.5), FT(0.5) * h, tail, pool, fields, basis, grid)

    # Core: one Heun step of length Δt.
    _copy_blocks!(r, f0, tail)
    update!(r, f0, f0, one(FT), zero(FT), Δt, core, pool, fields, basis, grid)
    update!(f, r, f0, FT(0.5), FT(0.5), FT(0.5) * Δt, core, pool, fields, basis, grid)
    return nothing
end

"""
    lts_vlasov_step_1d!(pool, fields, basis, grid, shells; dt)

Advance 1D3V Vlasov distribution function using Velocity Multi-Rate LTS: two Heun
substeps of `dt/2` on the tail shell, one Heun step of `dt` on the core shell, with each
shell's neighbours in the other shell frozen at the start of the step.  Needs `pool.rhs`.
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
    KernelAbstractions.synchronize(get_backend(pool.f))
    return nothing
end

"""
    lts_hybrid_step_1d!(pool, fields, basis, grid, mgr, shells; dt, n_sub=5, Te=0.0, eta=0.0)

Coupled 1D3V Hybrid step with Multi-Rate LTS in velocity space.
"""
function lts_hybrid_step_1d!(
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D,
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager,
        shells::VelocityShells;
        dt::Real,
        n_sub::Int = 5,
        Te::Real = 0.0,
        eta::Real = 0.0
    ) where {FT}
    compute_moments!(fields, pool, basis, grid, mgr.n_active)
    compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = Te, eta = eta)

    lts_vlasov_step_1d!(pool, fields, basis, grid, shells; dt = dt)

    solve_fields_subcycled!(fields, basis, grid.dx_inv, dt; n_sub = n_sub, Te = Te, eta = eta)

    compute_moments!(fields, pool, basis, grid, mgr.n_active)
    compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = Te, eta = eta)

    return nothing
end

# --- Subsection: 2D3V Multi-Rate Subset Stage Update Kernels ---

# Degree-specialized 2D LTS subset-stage kernel.  The launch geometry is a
# compile-time constant, so the degree has to be substituted at parse time.
macro _vlasov_subset_2d_kernels(P)
    P isa Integer || error("@_vlasov_subset_2d_kernels requires an integer literal")
    kname = Symbol("vlasov_dg_stage_subset_2d_kernel_", P)
    return esc(quote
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
    subset_idx = @index(Group, NTuple)[4]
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

    sh = @localmem FT ($P, $P, $P, $P)

    for ay in 1:$P
        @inbounds sh[β, γ, δ, ax] = f_src[β, γ, δ, ax, ay, b]
        @synchronize

        @inbounds begin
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
                fp = nb == 0 ? zero(FT) : f_src[β, γ, δ, 1, ay, nb]
                Lx += upwind_flux(vx, sh[β, γ, δ, $P], fp) * winv[$P]
            elseif ax == 1
                nb = neighbors[2, b]
                fm = nb == 0 ? zero(FT) : f_src[β, γ, δ, $P, ay, nb]
                Lx -= upwind_flux(vx, fm, sh[β, γ, δ, 1]) * winv[1]
            end

            if ay == $P
                nb = neighbors[3, b]
                fp = nb == 0 ? zero(FT) : f_src[β, γ, δ, ax, 1, nb]
                Ly += upwind_flux(vy, f_src[β, γ, δ, ax, $P, b], fp) * winv[$P]
            elseif ay == 1
                nb = neighbors[4, b]
                fm = nb == 0 ? zero(FT) : f_src[β, γ, δ, ax, $P, nb]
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
    backend = get_backend(pool.f)
    kernel! = $(kname)(backend, ($P, $P, $P, $P))
    kernel!(
        dest, f_src, f_base, FT(c_base), FT(c_src), FT(c_dt), subset_indices,
        fields.Ex, fields.Ey, fields.Ez, fields.Bx, fields.By, fields.Bz,
        pool.block_coords, pool.neighbors, basis, grid; ndrange = ($P, $P, $P, $P * n_sub)
    )
    return nothing
end
    end)
end

@_vlasov_subset_2d_kernels 2
@_vlasov_subset_2d_kernels 3
@_vlasov_subset_2d_kernels 4
@_vlasov_subset_2d_kernels 5

const vlasov_dg_stage_subset_2d_kernel! = vlasov_dg_stage_subset_2d_kernel_4

"""
    lts_vlasov_step_2d!(pool, fields, basis, grid, shells; dt)

Advance 2D3V Vlasov distribution function using Velocity Multi-Rate LTS: two Heun
substeps of `dt/2` on the tail shell, one Heun step of `dt` on the core shell, with each
shell's neighbours in the other shell frozen at the start of the step.  Needs `pool.rhs`.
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
    KernelAbstractions.synchronize(get_backend(pool.f))
    return nothing
end

"""
    lts_hybrid_step_2d!(pool, fields, basis, grid, mgr, shells; dt, n_sub=5, Te=0.0, eta=0.0, periodic=true)

Coupled 2D3V Hybrid step with Multi-Rate LTS in velocity space.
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
        Te::Real = 0.0,
        eta::Real = 0.0,
        periodic::Bool = true
    ) where {FT}
    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv; Te = Te, eta = eta, periodic = periodic)

    lts_vlasov_step_2d!(pool, fields, basis, grid, shells; dt = dt)

    solve_fields_subcycled_2d!(fields, basis, grid, dt; n_sub = n_sub, Te = Te, eta = eta, periodic = periodic)

    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv; Te = Te, eta = eta, periodic = periodic)

    return nothing
end

# --- Subsection: Exact Boris Rotational Operator Splitting ---

"""
    lagrange4(nodes, x)

Lagrange basis weights of `P` GLL nodes evaluated at `x`, i.e. the coefficients that
reconstruct a polynomial from its nodal values.

The historical name is kept because `SpatialAMR` imports it and calls it with a
four-node basis; the signature is now generic and returns `SVector{P, FT}` for any
degree, with the `P = 4` result identical to the old hand-written expression.
"""
@inline function lagrange4(nodes::SVector{P, FT}, x::FT) where {P, FT}
    return SVector{P, FT}(ntuple(
        i -> begin
            li = one(FT)
            for j in 1:P
                j == i && continue
                li *= (x - nodes[j]) / (nodes[i] - nodes[j])
            end
            li
        end,
        P
    ))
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

# Degree-specialized Boris kernels.  The launch geometry is a compile-time constant, so
# the degree has to be substituted at parse time; see KernelsVlasov.jl for the rationale.
macro _boris_1d_kernels(P)
    P isa Integer || error("@_boris_1d_kernels requires an integer literal")
    kname = Symbol("boris_rotation_kernel_1d_", P)
    return esc(quote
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
    b = @index(Group, NTuple)[4]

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

            b_orig = ix + Nx * (ivx_p - 1) + Nx * nvx * (ivy_p - 1) + Nx * nvx * nvy * (ivz_p - 1)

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
            for d in 1:$P
                w_z = Lz[d]
                for g in 1:$P
                    w_yz = Ly[g] * w_z
                    for b_idx in 1:$P
                        f_interp += Lx[b_idx] * w_yz * src[b_idx, g, d, α, b_orig]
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
            backend = get_backend(dest)
            Nx = size(fields.By, 2)
            nvx = round(Int, (abs(grid.vmin[1]) * 2) * grid.dv_inv[1])
            nvy = round(Int, (abs(grid.vmin[2]) * 2) * grid.dv_inv[2])
            nvz = round(Int, (abs(grid.vmin[3]) * 2) * grid.dv_inv[3])

            kernel! = $(kname)(backend, ($P, $P, $P, $P))
            kernel!(
                dest, src, fields.By, fields.Bz, pool.block_coords,
                basis, grid, FT(dt), Nx, nvx, nvy, nvz;
                ndrange = ($P, $P, $P, $P * mgr.n_active)
            )
            KernelAbstractions.synchronize(backend)
            return nothing
        end
    end)
end

@_boris_1d_kernels 2
@_boris_1d_kernels 3
@_boris_1d_kernels 4
@_boris_1d_kernels 5

const boris_rotation_kernel_1d! = boris_rotation_kernel_1d_4

# Degree-specialized electrostatic-advection kernel.  The launch geometry is a
# compile-time constant, so the degree has to be substituted at parse time.
macro _vlasov_es_kernels(P)
    P isa Integer || error("@_vlasov_es_kernels requires an integer literal")
    kname = Symbol("vlasov_dg_advection_es_kernel_", P)
    return esc(quote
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
    b = @index(Group, NTuple)[4]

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
            fp = nb == 0 ? f_bc_right[β, γ, δ, b] : f_src[β, γ, δ, 1, nb]
            flux_R = upwind_flux(vx, sh[β, γ, δ, $P], fp)
            Lx += flux_R * winv[$P]
        elseif α == 1
            nb = neighbors[2, b]
            fm = nb == 0 ? f_bc_left[β, γ, δ, b] : f_src[β, γ, δ, $P, nb]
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
    end)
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
        dt::Real
    ) where {FT}
    Δt = FT(dt)
    n_act = mgr.n_active

    # 1. Half-step Advection + ES
    copyto!(pool.f0, pool.f)
    vlasov_dg_advection_es_stage_update!(
        pool.f, pool.f0, pool.f0, one(FT), zero(FT), FT(0.5) * Δt,
        pool, fields, basis, grid, n_act
    )

    # 2. Full-step Exact Boris Velocity Rotation
    copyto!(pool.f0, pool.f)
    boris_rotation_step_1d!(pool.f, pool.f0, pool, fields, basis, grid, mgr, Δt)

    # 3. Half-step Advection + ES
    copyto!(pool.f0, pool.f)
    vlasov_dg_advection_es_stage_update!(
        pool.f, pool.f0, pool.f0, one(FT), zero(FT), FT(0.5) * Δt,
        pool, fields, basis, grid, n_act
    )

    return nothing
end

macro _boris_2d_kernels(P)
    P isa Integer || error("@_boris_2d_kernels requires an integer literal")
    kname = Symbol("boris_rotation_kernel_2d_", P)
    return esc(quote
        @kernel unsafe_indices = true function $(kname)(
                dest,
                @Const(src),
                @Const(Bx),
                @Const(By),
                @Const(Bz),
                @Const(block_coords),
                basis::GLLBasis{$P, FT},
                grid::PhaseGrid2D3V{FT},
                dt::FT,
                Nx::Int,
                Ny::Int,
                nvx::Int,
                nvy::Int,
                nvz::Int
            ) where {FT}
    β, γ, δ, α_x = @index(Local, NTuple)
    b = @index(Group, NTuple)[4]

    @inbounds begin
        ix = block_coords[1, b]
        iy = block_coords[2, b]
        ivx = block_coords[3, b]
        ivy = block_coords[4, b]
        ivz = block_coords[5, b]

        ξ = basis.ξ

        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
        v = SVector{3, FT}(vx, vy, vz)

        for α_y in 1:$P
            bx = FT(Bx[α_x, α_y, ix, iy])
            by = FT(By[α_x, α_y, ix, iy])
            bz = FT(Bz[α_x, α_y, ix, iy])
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

                b_orig = ix + Nx * (iy - 1) + Nx * Ny * (ivx_p - 1) + Nx * Ny * nvx * (ivy_p - 1) + Nx * Ny * nvx * nvy * (ivz_p - 1)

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
                for d in 1:$P
                    w_z = Lz[d]
                    for g in 1:$P
                        w_yz = Ly[g] * w_z
                        for b_idx in 1:$P
                            f_interp += Lx[b_idx] * w_yz * src[b_idx, g, d, α_x, α_y, b_orig]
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

# boris_rotation_step_2d!(dest, src, pool, fields, basis, grid, dt; n_active)
#
# Exact rigid-body analytical rotation of the 3D velocity coordinates under the
# magnetic field B in 2D3V.  Emitted once per degree by the macro around this block;
# a docstring cannot live inside a `quote` because `@doc` resolves names at parse time.
        function boris_rotation_step_2d!(
                dest, src, pool::PhaseSpacePool2D3V, fields::HybridFields2D,
                basis::GLLBasis{$P, FT}, grid::PhaseGrid2D3V{FT}, dt::Real;
                n_active::Integer = size(pool.f, 6)
            ) where {FT}
            backend = get_backend(dest)
            Nx = size(fields.By, 3)
            Ny = size(fields.By, 4)
            nvx = round(Int, (abs(grid.vmin[1]) * 2) * grid.dv_inv[1])
            nvy = round(Int, (abs(grid.vmin[2]) * 2) * grid.dv_inv[2])
            nvz = round(Int, (abs(grid.vmin[3]) * 2) * grid.dv_inv[3])

            kernel! = $(kname)(backend, ($P, $P, $P, $P))
            kernel!(
                dest, src, fields.Bx, fields.By, fields.Bz, pool.block_coords,
                basis, grid, FT(dt), Nx, Ny, nvx, nvy, nvz;
                ndrange = ($P, $P, $P, $P * n_active)
            )
            KernelAbstractions.synchronize(backend)
            return nothing
        end
    end)
end

@_boris_2d_kernels 2
@_boris_2d_kernels 3
@_boris_2d_kernels 4
@_boris_2d_kernels 5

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
        eta::Real = 0.0
    ) where {FT}
    Δt = FT(dt)
    dt_half = Δt * FT(0.5)
    n_act = size(pool.f, 6)

    # 1. R(dt/2)
    boris_rotation_step_2d!(pool.f0, pool.f, pool, fields, basis, grid, dt_half; n_active = n_act)
    copyto!(pool.f, pool.f0)

    # 2. Advection + Field step: A(dt)
    ssp_rk2_lowstorage_hybrid_step_2d!(
        pool, fields, basis, grid, Δt;
        n_sub = N_sub_fields,
        Te = T_e,
        eta = eta
    )

    # 3. R(dt/2)
    boris_rotation_step_2d!(pool.f0, pool.f, pool, fields, basis, grid, dt_half; n_active = n_act)
    copyto!(pool.f, pool.f0)

    return nothing
end

macro _boris_3d_kernels(P)
    P isa Integer || error("@_boris_3d_kernels requires an integer literal")
    kname = Symbol("boris_rotation_kernel_3d_", P)
    return esc(quote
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
    b = @index(Group, NTuple)[4]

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

                b_orig = ix + Nx * (iy - 1) + Nx * Ny * (iz - 1) +
                    Nx * Ny * Nz * (ivx_p - 1) + Nx * Ny * Nz * nvx * (ivy_p - 1) + Nx * Ny * Nz * nvx * nvy * (ivz_p - 1)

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
                for d in 1:$P
                    w_z = Lz[d]
                    for g in 1:$P
                        w_yz = Ly[g] * w_z
                        for b_idx in 1:$P
                            f_interp += Lx[b_idx] * w_yz * src[b_idx, g, d, α_x, α_y, α_z, b_orig]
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
            backend = get_backend(dest)
            Nx = size(fields.By, 4)
            Ny = size(fields.By, 5)
            Nz = size(fields.By, 6)
            nvx = round(Int, (abs(grid.vmin[1]) * 2) * grid.dv_inv[1])
            nvy = round(Int, (abs(grid.vmin[2]) * 2) * grid.dv_inv[2])
            nvz = round(Int, (abs(grid.vmin[3]) * 2) * grid.dv_inv[3])

            kernel! = $(kname)(backend, ($P, $P, $P, $P))
            kernel!(
                dest, src, fields.Bx, fields.By, fields.Bz, pool.block_coords,
                basis, grid, FT(dt), Nx, Ny, Nz, nvx, nvy, nvz;
                ndrange = ($P, $P, $P, $P * n_active)
            )
            KernelAbstractions.synchronize(backend)
            return nothing
        end
    end)
end

@_boris_3d_kernels 2
@_boris_3d_kernels 3
@_boris_3d_kernels 4
@_boris_3d_kernels 5

const boris_rotation_kernel_3d! = boris_rotation_kernel_3d_4

end # module CFLAlleviation
