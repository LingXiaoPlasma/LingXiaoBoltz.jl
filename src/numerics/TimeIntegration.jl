module TimeIntegration

using KernelAbstractions
using ..BasisGLL
using ..Grids
using ..KernelsVlasov
using ..KernelsLimiter
using ..KernelsMoments
using ..FieldSolver
using ..Boundaries
using ..KernelsVlasov2D
using ..KernelsVlasov3D
using ..Obstacles
using ..IonosphereCoupling: IonosphereCoupler, update_ionosphere!,
    apply_ionosphere_fields_3d!, apply_ionosphere_particles_3d!
using ..Workspace: StepWorkspace, validate_limiter_mode, _unwrap_val
using ..BackendServices: _sync_cpu_ka!
using ..ElectronClosure: advance_electron_pressure_cgl!, advance_electron_pressure_pe!
using ..NeutralBGK: BGKCollisionOperator, bgk_etd2rk_stage1!, bgk_etd2rk_stage2!
using ..PoissonSolvers: QuasineutralSolver2D, QuasineutralSolver3D,
    solve_quasineutral_2d!, solve_quasineutral_3d!

using TimerOutputs: TimerOutputs, TimerOutput
using ..TimerUtils: @optional_timeit

export ssp_rk3_vlasov_step!, ssp_rk3_hybrid_step!, compute_vlasov_dt, compute_boris_dt, compute_faraday_nsub,
    ssp_rk2_lowstorage_vlasov_step!, ssp_rk2_lowstorage_hybrid_step!,
    ssp_rk2_lowstorage_poisson_step!,
    ssp_rk3_hybrid_step_2d!, ssp_rk2_lowstorage_hybrid_step_2d!,
    ssp_rk3_hybrid_step_3d!, ssp_rk2_lowstorage_hybrid_step_3d!,
    quasineutral_step!, quasineutral_step_2d!, quasineutral_step_3d!

# ---------------------------------------------------------------------------
# Allocation-free helpers replacing the per-step closures of the hybrid steppers
# ---------------------------------------------------------------------------

@inline function _update_B_tot!(Bx_tot, By_tot, Bz_tot, fields, B0x, B0y, B0z)
    if B0x === nothing
        copyto!(Bx_tot, fields.Bx)
    else
        @. Bx_tot = fields.Bx + B0x
    end
    if B0y === nothing
        copyto!(By_tot, fields.By)
    else
        @. By_tot = fields.By + B0y
    end
    if B0z === nothing
        copyto!(Bz_tot, fields.Bz)
    else
        @. Bz_tot = fields.Bz + B0z
    end
    return nothing
end

# The fused stage update reads neighbour (and, in 3D3V, own-element) nodes of `f_src`
# from global memory, so it must never write into `f_src`.  SSP-RK3 therefore stages
# through `pool.rhs` and copies the active blocks back, because moments, ghost filling,
# obstacle masks and the limiter all read `pool.f`.
@inline function _copy_active!(dst::Array{FT, N}, src::Array{FT, N}, n_active::Int) where {FT, N}
    n_active <= 0 && return nothing
    stride = length(dst) ÷ size(dst, N)
    copyto!(dst, 1, src, 1, stride * n_active)
    return nothing
end

@inline function _copy_active!(dst, src, n_active)
    selectdim(dst, ndims(dst), 1:n_active) .= selectdim(src, ndims(src), 1:n_active)
    return nothing
end

@inline function _require_rhs(pool)
    length(pool.rhs) == 0 && throw(ArgumentError("SSP-RK3 needs `pool.rhs` as a third register; this pool was built with `low_storage = true` (use the low-storage RK2 stepper instead)"))
    return nothing
end

@inline function _validate_en_params(::Nothing, electron_mass::Real, un::NTuple{3, Real})
    un_f = (Float64(un[1]), Float64(un[2]), Float64(un[3]))
    all(isfinite, un_f) || throw(ArgumentError("un must be finite (got $un)"))
    return nothing, un_f
end

@inline function _validate_en_params(nu_en::Real, electron_mass::Real, un::NTuple{3, Real})
    nu_en_f = Float64(nu_en)
    un_f = (Float64(un[1]), Float64(un[2]), Float64(un[3]))
    (isfinite(nu_en_f) && nu_en_f >= 0.0) ||
        throw(ArgumentError("nu_en must be non-negative (got $nu_en)"))
    nu_en_f > 0.0 && !(electron_mass > 0.0) &&
        throw(ArgumentError("nu_en > 0 requires electron_mass > 0 (m_e / m_i)"))
    all(isfinite, un_f) || throw(ArgumentError("un must be finite (got $un)"))
    return nu_en_f, un_f
end

# Inter-rank ghost exchange hook.  `nothing` compiles to a no-op, so the serial path is
# untouched; a distributed run passes a callable (see `DistributedHaloExchange`).
@inline _apply_halo!(::Nothing) = nothing
@inline _apply_halo!(halo) = halo()
# Token form: `begin` returns the pending-request handle, `wait` consumes it.  Threading the
# handle explicitly is what keeps the two halves from silently drifting out of sync.
@inline _apply_halo!(::Nothing, ::Nothing) = nothing
@inline _apply_halo!(halo, tok) = halo(tok)

@inline function _apply_bc_and_obstacles_2d!(
        fields, pool, basis, grid, n_active, bcs, obstacle, timer,
        halo_begin = nothing, halo_wait = nothing;
        work = nothing,
        B0x = nothing,
        B0y = nothing,
        B0z = nothing
    )
    if bcs !== nothing
        @optional_timeit timer "Boundary Conditions" apply_domain_boundaries_2d!(
            fields, pool, basis, grid, bcs, n_active; B0x = B0x, B0y = B0y, B0z = B0z
        )
    end
    if obstacle !== nothing
        @optional_timeit timer "Obstacle Masking" begin
            apply_obstacle_particles_2d!(pool, obstacle, grid, basis, n_active)
            apply_obstacle_fields_2d!(fields, obstacle, grid, basis; work = work)
        end
    end
    return nothing
end

@inline function _apply_bc_and_obstacles_3d!(
        fields, pool, basis, grid, n_active, bcs, obstacle, timer,
        halo_begin = nothing, halo_wait = nothing;
        work = nothing, ionosphere = nothing
    )
    if bcs !== nothing
        @optional_timeit timer "Boundary Conditions" apply_domain_boundaries_3d!(fields, pool, basis, grid, bcs, n_active)
    end
    if obstacle !== nothing
        @optional_timeit timer "Obstacle Masking" begin
            apply_obstacle_particles_3d!(pool, obstacle, grid, basis, n_active)
            apply_obstacle_fields_3d!(fields, obstacle, grid, basis; work = work)
        end
    end
    if ionosphere !== nothing
        @optional_timeit timer "Ionosphere Coupling" begin
            apply_ionosphere_particles_3d!(pool, ionosphere, grid, basis, n_active)
            apply_ionosphere_fields_3d!(fields, ionosphere, grid, basis; work = work)
        end
    end
    return nothing
end

"""
    PostStage1D / PostStage2D / PostStage3D

Immutable callable post-subcycle structs applying immersed obstacle masks and outer field
boundary conditions without closure heap allocations inside the hybrid time step.
"""
struct PostStage1D{B}
    bc::B
end

function (p::PostStage1D)(fields)
    if p.bc !== nothing
        apply_boundary_conditions_fields!(fields, p.bc)
    end
    return nothing
end

struct PostStage2D{O, B, G, Ba, W, BX, BY, BZ}
    obstacle::O
    bcs::B
    grid::G
    basis::Ba
    work::W
    B0x::BX
    B0y::BY
    B0z::BZ
end
PostStage2D(obstacle, bcs, grid, basis) = PostStage2D(obstacle, bcs, grid, basis, nothing, nothing, nothing, nothing)
PostStage2D(obstacle, bcs, grid, basis, work) = PostStage2D(obstacle, bcs, grid, basis, work, nothing, nothing, nothing)

function (p::PostStage2D)(fields)
    if p.obstacle !== nothing
        apply_obstacle_fields_2d!(fields, p.obstacle, p.grid, p.basis; work = p.work)
    end
    if p.bcs !== nothing
        apply_domain_boundaries_2d_fields!(fields, p.bcs; B0x = p.B0x, B0y = p.B0y, B0z = p.B0z)
    end
    return nothing
end

struct PostStage3D{O, B, G, Ba, W, I}
    obstacle::O
    bcs::B
    grid::G
    basis::Ba
    work::W
    ionosphere::I
end
PostStage3D(obstacle, bcs, grid, basis) = PostStage3D(obstacle, bcs, grid, basis, nothing, nothing)
PostStage3D(obstacle, bcs, grid, basis, work) = PostStage3D(obstacle, bcs, grid, basis, work, nothing)

function (p::PostStage3D)(fields)
    if p.obstacle !== nothing
        apply_obstacle_fields_3d!(fields, p.obstacle, p.grid, p.basis; work = p.work)
    end
    if p.ionosphere !== nothing
        apply_ionosphere_fields_3d!(fields, p.ionosphere, p.grid, p.basis; work = p.work)
    end
    if p.bcs !== nothing
        apply_domain_boundaries_3d_fields!(fields, p.bcs)
    end
    return nothing
end

"""
    compute_vlasov_dt(grid, fields, basis; c_cfl=0.3, p=length(basis.ξ) - 1, E0=(0,0,0))

Compute the stable explicit time step for the 4D unsplit Vlasov solver.
Δt_V = [C_cfl / (2p + 1)] * [ v_max / Δx + ∑ (a_max,d / Δv_d) ]⁻¹
"""
function compute_vlasov_dt(
        grid::PhaseGrid1D3V{FT},
        fields::HybridFields1D,
        basis::GLLBasis;
        c_cfl::Real = 0.3,
        p::Int = length(basis.ξ) - 1,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0)
    ) where {FT}
    v_abs_max = max(abs(grid.vmin[1]), abs(grid.vmin[2]), abs(grid.vmin[3]))
    emax = max(
        maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez),
        FT(abs(E0[1])), FT(abs(E0[2])), FT(abs(E0[3]))
    )
    bmax = max(abs(grid.Bx), maximum(abs, fields.By), maximum(abs, fields.Bz))
    a_max = grid.qm * (emax + v_abs_max * bmax)

    rate_x = v_abs_max * grid.dx_inv
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])

    denom = rate_x + rate_v
    if denom <= zero(FT)
        denom = rate_x + FT(1.0e-4)
    end

    cfl_factor = FT(c_cfl / (2 * p + 1))
    return cfl_factor / denom
end

"""
    compute_vlasov_dt(grid::PhaseGrid2D3V, fields::HybridFields2D, basis::GLLBasis; c_cfl=0.3, p=length(basis.ξ) - 1, B0x=nothing, B0y=nothing, B0z=nothing, E0=(0,0,0))

Compute the stable explicit time step for the 5D (2D3V) unsplit Vlasov solver:
Δt_V = [C_cfl / (2p + 1)] * [ v_max (1/Δx + 1/Δy) + ∑ (a_max,d / Δv_d) ]⁻¹
"""
@inline function _exb_drift_3(
        ex::Float64, ey::Float64, ez::Float64,
        bx::Float64, by::Float64, bz::Float64,
        vE_cap::Float64,
    )
    b2 = bx * bx + by * by + bz * bz
    if b2 > 1.0e-12
        vx = (ey * bz - ez * by) / b2
        vy = (ez * bx - ex * bz) / b2
        vz = (ex * by - ey * bx) / b2
        vn = sqrt(vx * vx + vy * vy + vz * vz)
        if vn > vE_cap
            s = vE_cap / vn
            vx *= s
            vy *= s
            vz *= s
        end
    else
        vx = 0.0
        vy = 0.0
        vz = 0.0
    end
    erx = ex + (vy * bz - vz * by)
    ery = ey + (vz * bx - vx * bz)
    erz = ez + (vx * by - vy * bx)
    return (vx, vy, vz, erx, ery, erz)
end

@inline function _exterior_erem_bound_2d(
        fields::HybridFields2D,
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis,
        obstacle,
        B0x, B0y, B0z,
        vE_cap::Float64,
    ) where {FT}
    P = size(fields.Bx, 1)
    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    ξ = basis.ξ
    dx = grid.dx; dy = grid.dy
    emax = 0.0
    any_ext = false
    @inbounds for iy in 1:Ny
        y0 = grid.ymin + FT(iy - 1) * dy
        for ix in 1:Nx
            x0 = grid.xmin + FT(ix - 1) * dx
            for ay in 1:P
                y = y0 + FT(0.5) * (ξ[ay] + one(FT)) * dy
                for ax in 1:P
                    if obstacle !== nothing
                        x = x0 + FT(0.5) * (ξ[ax] + one(FT)) * dx
                        is_inside_obstacle(obstacle, x, y, zero(FT)) && continue
                    end
                    any_ext = true
                    ex = Float64(fields.Ex[ax, ay, ix, iy])
                    ey = Float64(fields.Ey[ax, ay, ix, iy])
                    ez = Float64(fields.Ez[ax, ay, ix, iy])
                    bx = Float64(fields.Bx[ax, ay, ix, iy]) + (B0x === nothing ? 0.0 : Float64(B0x[ax, ay, ix, iy]))
                    by = Float64(fields.By[ax, ay, ix, iy]) + (B0y === nothing ? 0.0 : Float64(B0y[ax, ay, ix, iy]))
                    bz = Float64(fields.Bz[ax, ay, ix, iy]) + (B0z === nothing ? 0.0 : Float64(B0z[ax, ay, ix, iy]))
                    _, _, _, erx, ery, erz = _exb_drift_3(ex, ey, ez, bx, by, bz, vE_cap)
                    emax = max(emax, abs(erx), abs(ery), abs(erz))
                end
            end
        end
    end
    if !any_ext
        emax = Float64(max(maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez)))
    end
    return emax
end

@inline function _v_abs_max(grid, Nv::NTuple{3, Int})
    FT = typeof(grid.xmin)
    v1 = Nv[1] > 0 ? max(abs(grid.vmin[1]), abs(grid.vmin[1] + grid.dv[1] * FT(Nv[1]))) : abs(grid.vmin[1])
    v2 = Nv[2] > 0 ? max(abs(grid.vmin[2]), abs(grid.vmin[2] + grid.dv[2] * FT(Nv[2]))) : abs(grid.vmin[2])
    v3 = Nv[3] > 0 ? max(abs(grid.vmin[3]), abs(grid.vmin[3] + grid.dv[3] * FT(Nv[3]))) : abs(grid.vmin[3])
    return max(v1, v2, v3)
end

@inline function _exterior_field_bounds_2d(
        fields::HybridFields2D,
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis,
        obstacle::AbstractObstacle,
        B0x, B0y, B0z
    ) where {FT}
    P = size(fields.Bx, 1)
    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    ξ = basis.ξ
    dx = grid.dx; dy = grid.dy
    emax = 0.0
    bx1_m = 0.0; by1_m = 0.0; bz1_m = 0.0
    bx0_m = 0.0; by0_m = 0.0; bz0_m = 0.0
    bxt_m = 0.0; byt_m = 0.0; bzt_m = 0.0
    u_max = 0.0; n_min = Inf; n_max = 0.0
    any_ext = false
    @inbounds for iy in 1:Ny
        y0 = grid.ymin + FT(iy - 1) * dy
        for ix in 1:Nx
            x0 = grid.xmin + FT(ix - 1) * dx
            for ay in 1:P
                y = y0 + FT(0.5) * (ξ[ay] + one(FT)) * dy
                for ax in 1:P
                    x = x0 + FT(0.5) * (ξ[ax] + one(FT)) * dx
                    is_inside_obstacle(obstacle, x, y, zero(FT)) && continue
                    any_ext = true
                    ex = abs(Float64(fields.Ex[ax, ay, ix, iy]))
                    ey = abs(Float64(fields.Ey[ax, ay, ix, iy]))
                    ez = abs(Float64(fields.Ez[ax, ay, ix, iy]))
                    emax = max(emax, ex, ey, ez)
                    bx1 = abs(Float64(fields.Bx[ax, ay, ix, iy]))
                    by1 = abs(Float64(fields.By[ax, ay, ix, iy]))
                    bz1 = abs(Float64(fields.Bz[ax, ay, ix, iy]))
                    bx0 = B0x === nothing ? 0.0 : abs(Float64(B0x[ax, ay, ix, iy]))
                    by0 = B0y === nothing ? 0.0 : abs(Float64(B0y[ax, ay, ix, iy]))
                    bz0 = B0z === nothing ? 0.0 : abs(Float64(B0z[ax, ay, ix, iy]))
                    bx1_m = max(bx1_m, bx1); by1_m = max(by1_m, by1); bz1_m = max(bz1_m, bz1)
                    bx0_m = max(bx0_m, bx0); by0_m = max(by0_m, by0); bz0_m = max(bz0_m, bz0)
                    bxt_m = max(bxt_m, abs(Float64(fields.Bx[ax, ay, ix, iy]) + (B0x === nothing ? 0.0 : Float64(B0x[ax, ay, ix, iy]))))
                    byt_m = max(byt_m, abs(Float64(fields.By[ax, ay, ix, iy]) + (B0y === nothing ? 0.0 : Float64(B0y[ax, ay, ix, iy]))))
                    bzt_m = max(bzt_m, abs(Float64(fields.Bz[ax, ay, ix, iy]) + (B0z === nothing ? 0.0 : Float64(B0z[ax, ay, ix, iy]))))
                    ux = Float64(fields.ux[ax, ay, ix, iy])
                    uy = Float64(fields.uy[ax, ay, ix, iy])
                    uz = Float64(fields.uz[ax, ay, ix, iy])
                    u_max = max(u_max, hypot(ux, uy, uz))
                    nv = Float64(fields.n[ax, ay, ix, iy])
                    n_min = min(n_min, nv)
                    n_max = max(n_max, nv)
                end
            end
        end
    end
    bcomp_bound = max(bx1_m, by1_m, bz1_m) + max(bx0_m, by0_m, bz0_m)
    bmag_tot = hypot(bxt_m, byt_m, bzt_m)
    if !any_ext
        emax = Float64(max(maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez)))
        bx_m = Float64(maximum(abs, fields.Bx)) + (B0x === nothing ? 0.0 : Float64(maximum(abs, B0x)))
        by_m = Float64(maximum(abs, fields.By)) + (B0y === nothing ? 0.0 : Float64(maximum(abs, B0y)))
        bz_m = Float64(maximum(abs, fields.Bz)) + (B0z === nothing ? 0.0 : Float64(maximum(abs, B0z)))
        bcomp_bound = max(bx_m, by_m, bz_m)
        bmag_tot = hypot(bx_m, by_m, bz_m)
        u_max = hypot(Float64(maximum(abs, fields.ux)), Float64(maximum(abs, fields.uy)), Float64(maximum(abs, fields.uz)))
        n_min = Float64(minimum(fields.n))
        n_max = Float64(maximum(fields.n))
    end
    return (emax, bcomp_bound, bmag_tot, u_max, n_min, n_max)
end

function compute_vlasov_dt(
        grid::PhaseGrid2D3V{FT},
        fields::HybridFields2D,
        basis::GLLBasis;
        c_cfl::Real = 0.3,
        p::Int = length(basis.ξ) - 1,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0),
        obstacle::Union{Nothing, AbstractObstacle} = nothing,
        Nv::NTuple{3, Int} = (0, 0, 0)
    ) where {FT}
    v_abs_max = _v_abs_max(grid, Nv)
    if obstacle !== nothing && fields.Ex isa Array
        emax_f, bmax_f, _, _, _, _ = _exterior_field_bounds_2d(fields, grid, basis, obstacle, B0x, B0y, B0z)
        emax = max(FT(emax_f), FT(abs(E0[1])), FT(abs(E0[2])), FT(abs(E0[3])))
        bmax = FT(bmax_f)
    else
        emax = max(
            maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez),
            FT(abs(E0[1])), FT(abs(E0[2])), FT(abs(E0[3]))
        )
        b1max = max(maximum(abs, fields.Bx), maximum(abs, fields.By), maximum(abs, fields.Bz))
        b0max = zero(FT)
        if B0x !== nothing
            b0max = max(b0max, FT(maximum(abs, B0x)))
        end
        if B0y !== nothing
            b0max = max(b0max, FT(maximum(abs, B0y)))
        end
        if B0z !== nothing
            b0max = max(b0max, FT(maximum(abs, B0z)))
        end
        bmax = b1max + b0max
    end
    a_max = grid.qm * (emax + v_abs_max * bmax)

    rate_x = v_abs_max * (grid.dx_inv + grid.dy_inv)
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])

    denom = rate_x + rate_v
    if denom <= zero(FT)
        denom = rate_x + FT(1.0e-4)
    end

    cfl_factor = FT(c_cfl / (2 * p + 1))
    return cfl_factor / denom
end

"""
    compute_boris_dt(grid, fields, basis; c_cfl=0.3, p=length(basis.ξ) - 1, E0=(0,0,0), obstacle=nothing, Nv=(0,0,0))

Compute the stable explicit time step for `:boris_strang`, omitting the `v × B` Lorentz
rotation term (handled analytically by exact Rodrigues rotation) and optionally excluding
solid obstacle interiors.
"""
function compute_boris_dt(
        grid::PhaseGrid1D3V{FT},
        fields::HybridFields1D,
        basis::GLLBasis;
        c_cfl::Real = 0.3,
        p::Int = length(basis.ξ) - 1,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0),
        obstacle::Union{Nothing, AbstractObstacle} = nothing,
        Nv::NTuple{3, Int} = (0, 0, 0)
    ) where {FT}
    v_abs_max = _v_abs_max(grid, Nv)
    emax = max(
        maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez),
        FT(abs(E0[1])), FT(abs(E0[2])), FT(abs(E0[3]))
    )
    a_max = grid.qm * emax
    rate_x = v_abs_max * grid.dx_inv
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])
    denom = rate_x + rate_v
    if denom <= zero(FT)
        denom = rate_x + FT(1.0e-4)
    end
    return FT(c_cfl / (2 * p + 1)) / denom
end

function compute_boris_dt(
        grid::PhaseGrid2D3V{FT},
        fields::HybridFields2D,
        basis::GLLBasis;
        c_cfl::Real = 0.3,
        p::Int = length(basis.ξ) - 1,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0),
        obstacle::Union{Nothing, AbstractObstacle} = nothing,
        Nv::NTuple{3, Int} = (0, 0, 0)
    ) where {FT}
    v_abs_max = _v_abs_max(grid, Nv)
    if fields.Ex isa Array
        vE_cap = 0.75 * Float64(v_abs_max)
        emax_f = _exterior_erem_bound_2d(fields, grid, basis, obstacle, B0x, B0y, B0z, vE_cap)
        emax = max(FT(emax_f), FT(abs(E0[1])), FT(abs(E0[2])), FT(abs(E0[3])))
    else
        emax = max(
            maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez),
            FT(abs(E0[1])), FT(abs(E0[2])), FT(abs(E0[3]))
        )
    end
    a_max = grid.qm * emax
    rate_x = v_abs_max * (grid.dx_inv + grid.dy_inv)
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])
    denom = rate_x + rate_v
    if denom <= zero(FT)
        denom = rate_x + FT(1.0e-4)
    end
    return FT(c_cfl / (2 * p + 1)) / denom
end

"""
    compute_vlasov_dt(grid::PhaseGrid3D3V, fields::HybridFields3D, basis::GLLBasis; c_cfl=0.3, p=length(basis.ξ) - 1, B0x=nothing, B0y=nothing, B0z=nothing, E0=(0,0,0))

Compute the stable explicit time step for the 6D (3D3V) unsplit Vlasov solver:
Δt_V = [C_cfl / (2p + 1)] * [ v_max (1/Δx + 1/Δy + 1/Δz) + ∑ (a_max,d / Δv_d) ]⁻¹
"""
function compute_vlasov_dt(
        grid::PhaseGrid3D3V{FT},
        fields::HybridFields3D,
        basis::GLLBasis;
        c_cfl::Real = 0.3,
        p::Int = length(basis.ξ) - 1,
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0)
    ) where {FT}
    v_abs_max = max(abs(grid.vmin[1]), abs(grid.vmin[2]), abs(grid.vmin[3]))
    emax = max(
        maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez),
        FT(abs(E0[1])), FT(abs(E0[2])), FT(abs(E0[3]))
    )
    b1max = max(maximum(abs, fields.Bx), maximum(abs, fields.By), maximum(abs, fields.Bz))
    b0max = zero(FT)
    if B0x !== nothing
        b0max = max(b0max, FT(maximum(abs, B0x)))
    end
    if B0y !== nothing
        b0max = max(b0max, FT(maximum(abs, B0y)))
    end
    if B0z !== nothing
        b0max = max(b0max, FT(maximum(abs, B0z)))
    end
    bmax = b1max + b0max
    a_max = grid.qm * (emax + v_abs_max * bmax)

    rate_x = v_abs_max * (grid.dx_inv + grid.dy_inv + grid.dz_inv)
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])

    denom = rate_x + rate_v
    if denom <= zero(FT)
        denom = rate_x + FT(1.0e-4)
    end

    cfl_factor = FT(c_cfl / (2 * p + 1))
    return cfl_factor / denom
end

function _faraday_nsub_from_rates(
        nd::Int, dt::Real, bmag_max::Float64, u_max::Float64, n_min_raw::Float64, n_max_raw::Float64,
        k1::Float64, k2::Float64, ch_eff::Float64;
        eta::Real = 0.0, eta_h::Real = 0.0, upwind_fields::Bool = true,
        upwind_alpha_w::Real = 0.0, upwind_iso_alpha::Real = 0.0, n_floor::Real = 1.0e-4,
        electron_model::Symbol = :isothermal, electron_mass::Real = 0.0, nu_en::Real = 0.0,
        c_sub::Real = 0.6, min_nsub::Integer = 2, max_nsub::Integer = 100_000
    )
    (isfinite(dt) && dt >= 0.0) || throw(ArgumentError("dt must be finite and >= 0 (got $dt)"))
    (isfinite(eta) && eta >= 0.0) || throw(ArgumentError("eta must be finite and >= 0 (got $eta)"))
    (isfinite(eta_h) && eta_h >= 0.0) || throw(ArgumentError("eta_h must be finite and >= 0 (got $eta_h)"))
    (isfinite(upwind_alpha_w) && upwind_alpha_w >= 0.0) ||
        throw(ArgumentError("upwind_alpha_w must be finite and >= 0 (got $upwind_alpha_w)"))
    (isfinite(upwind_iso_alpha) && upwind_iso_alpha >= 0.0) ||
        throw(ArgumentError("upwind_iso_alpha must be finite and >= 0 (got $upwind_iso_alpha)"))
    (isfinite(n_floor) && n_floor > 0.0) || throw(ArgumentError("n_floor must be finite and > 0 (got $n_floor)"))
    (isfinite(electron_mass) && electron_mass >= 0.0) ||
        throw(ArgumentError("electron_mass must be finite and >= 0 (got $electron_mass)"))
    (isfinite(nu_en) && nu_en >= 0.0) || throw(ArgumentError("nu_en must be finite and >= 0 (got $nu_en)"))
    (isfinite(c_sub) && c_sub > 0.0) || throw(ArgumentError("c_sub must be finite and > 0 (got $c_sub)"))
    min_nsub >= 1 || throw(ArgumentError("min_nsub must be >= 1 (got $min_nsub)"))
    max_nsub >= min_nsub || throw(ArgumentError("max_nsub ($max_nsub) must be >= min_nsub ($min_nsub)"))

    (isfinite(n_min_raw) && isfinite(n_max_raw)) ||
        throw(DomainError(n_min_raw, "compute_faraday_nsub: non-finite density in fields.n"))
    (isfinite(bmag_max) && isfinite(u_max)) ||
        throw(DomainError(bmag_max, "compute_faraday_nsub: non-finite magnetic field or bulk velocity"))

    nf = Float64(n_floor)
    inv_n_hall = if nd == 1
        # 1D Ohm's law regularizes with `inv(max(n, n_floor))`.
        1.0 / max(n_min_raw, nf)
    else
        # 2D/3D Ohm's law uses Tikhonov regularization `w_hall = n / (n^2 + n_floor)` for `n >= 0`,
        # whose exact maximum on `[a, b]` occurs at `clamp(sqrt(n_floor), a, b)`.
        a = max(n_min_raw, 0.0)
        b = max(n_max_raw, a)
        x_star = clamp(sqrt(nf), a, b)
        x_star / (x_star * x_star + nf)
    end

    # Only 1D inverts the elliptic Helmholtz screening `(1 - (m_e / n) ∂²/∂x²)`;
    # 2D/3D `:inertial` uses explicit backward-differencing without Helmholtz screening.
    denom_iner = (nd == 1 && electron_model === :inertial && electron_mass > 0.0) ?
        (1.0 + (Float64(electron_mass) * inv_n_hall) * k2) : 1.0

    eta_eff = Float64(eta) + Float64(electron_mass) * Float64(nu_en) * inv_n_hall
    # Hyperbolic O(1/Δx) upwind dissipation bound (FLEKS Eq. 13): a_max * k1
    omega_upwind = if upwind_fields && upwind_iso_alpha > 0.0 && nd >= 2
        Float64(upwind_iso_alpha) * k1
    elseif upwind_fields
        v_a_max = sqrt(bmag_max * bmag_max * inv_n_hall)
        (u_max + v_a_max) * k1 + 0.25 * Float64(upwind_alpha_w) * (bmag_max * inv_n_hall) * k2
    else
        0.0
    end
    omega_B = (bmag_max * inv_n_hall) * (k2 / denom_iner) + eta_eff * k2 + Float64(eta_h) * k2 * k2 + (u_max + ch_eff) * k1 + omega_upwind
    isfinite(omega_B) || throw(DomainError(omega_B, "compute_faraday_nsub: non-finite Faraday stiffness rate"))

    dt_f = Float64(dt)
    if dt_f == 0.0 || omega_B <= 0.0
        return Int(min_nsub)
    end

    # Strang half-steps advance τ = dt / 2 with `cld(n_sub, 2)` SSP-RK3 substeps
    # (imaginary-axis stability limit √3). Returning an even count avoids rounding waste.
    req_half = 0.5 * dt_f * omega_B / (Float64(c_sub) * sqrt(3.0))
    2.0 * req_half <= Float64(max_nsub) || throw(
        DomainError(
            2.0 * req_half,
            "compute_faraday_nsub: required subcycle count exceeds max_nsub = $max_nsub (omega_B = $omega_B, dt = $dt)"
        )
    )
    n_half = max(cld(Int(min_nsub), 2), ceil(Int, req_half))
    return max(Int(min_nsub), 2 * n_half)
end

"""
    compute_faraday_nsub(grid, fields, basis, dt; eta=0.0, eta_h=0.0, n_floor=1e-4,
                         electron_model=:isothermal, electron_mass=0.0, nu_en=0.0,
                         c_sub=0.6, min_nsub=2, max_nsub=100_000, ...)

Compute an even SSP-RK3 Faraday subcycle count `n_sub` over macro step `dt` that satisfies the
Hall-whistler, resistive/Pedersen-diffusion, hyper-resistive (`η_H k_max^4`), motional-advection,
and Dedner-GLM CFL limits on `GLLBasis{P}`:

```math
\\omega_B = |\\mathbf{B}|_{\\max}\\,w_{\\mathrm{Hall},\\max}\\,\\frac{k_{\\max}^2}{D_{\\mathrm{iner}}}
+ (\\eta + m_e \\nu_{en} w_{\\mathrm{Hall},\\max})\\,k_{\\max}^2 + \\eta_H\\,k_{\\max}^4 + (|\\mathbf{u}|_{\\max} + c_h)\\,\\sum_d k_{\\max,d},
```

where `w_Hall,max = 1 / max(n_min, n_floor)` in 1D (`n / (n^2 + n_floor)` maximized over `[n_min, n_max]`
in 2D/3D) and `D_iner = 1 + m_e w_Hall,max k_max^2` for 1D `:inertial` (`1` otherwise), choosing `n_sub`
so each Strang half-step substep `Δt_sub = dt / n_sub` obeys `ω_B Δt_sub ≤ c_sub √3`. Throws `DomainError`
if fields/moments are non-finite or require more than `max_nsub` substeps.
"""
function compute_faraday_nsub(
        grid::PhaseGrid1D3V,
        fields::HybridFields1D,
        basis::GLLBasis,
        dt::Real;
        B0_arr::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
        kwargs...
    )
    P = length(basis.ξ)
    k_fac = 0.78 * P * (P - 1) + 0.85
    kx = k_fac * Float64(grid.dx_inv)
    b0_m = B0_arr === nothing ? 0.0 : sqrt(3.0) * Float64(maximum(abs, B0_arr))
    bmag_max = hypot(abs(Float64(grid.Bx)), Float64(maximum(abs, fields.By)), Float64(maximum(abs, fields.Bz))) + b0_m
    u_max = hypot(Float64(maximum(abs, fields.ux)), Float64(maximum(abs, fields.uy)), Float64(maximum(abs, fields.uz)))
    return _faraday_nsub_from_rates(
        1, dt, bmag_max, u_max, Float64(minimum(fields.n)), Float64(maximum(fields.n)),
        kx, kx * kx, 0.0; kwargs...
    )
end

function compute_faraday_nsub(
        grid::PhaseGrid2D3V,
        fields::HybridFields2D,
        basis::GLLBasis,
        dt::Real;
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        obstacle::Union{Nothing, AbstractObstacle} = nothing,
        kwargs...
    )
    P = length(basis.ξ)
    k_fac = 0.78 * P * (P - 1) + 0.85
    kx = k_fac * Float64(grid.dx_inv)
    ky = k_fac * Float64(grid.dy_inv)
    if obstacle !== nothing && fields.Bx isa Array
        _, _, bmag_max, u_max, n_min, n_max = _exterior_field_bounds_2d(fields, grid, basis, obstacle, B0x, B0y, B0z)
    else
        bx_m = Float64(maximum(abs, fields.Bx)) + (B0x === nothing ? 0.0 : Float64(maximum(abs, B0x)))
        by_m = Float64(maximum(abs, fields.By)) + (B0y === nothing ? 0.0 : Float64(maximum(abs, B0y)))
        bz_m = Float64(maximum(abs, fields.Bz)) + (B0z === nothing ? 0.0 : Float64(maximum(abs, B0z)))
        bmag_max = hypot(bx_m, by_m, bz_m)
        u_max = hypot(Float64(maximum(abs, fields.ux)), Float64(maximum(abs, fields.uy)), Float64(maximum(abs, fields.uz)))
        n_min = Float64(minimum(fields.n))
        n_max = Float64(maximum(fields.n))
    end
    return _faraday_nsub_from_rates(
        2, dt, bmag_max, u_max, n_min, n_max,
        kx + ky, kx * kx + ky * ky, abs(Float64(grid.ch)); kwargs...
    )
end

function compute_faraday_nsub(
        grid::PhaseGrid3D3V,
        fields::HybridFields3D,
        basis::GLLBasis,
        dt::Real;
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        kwargs...
    )
    P = length(basis.ξ)
    k_fac = 0.78 * P * (P - 1) + 0.85
    kx = k_fac * Float64(grid.dx_inv)
    ky = k_fac * Float64(grid.dy_inv)
    kz = k_fac * Float64(grid.dz_inv)
    bx_m = Float64(maximum(abs, fields.Bx)) + (B0x === nothing ? 0.0 : Float64(maximum(abs, B0x)))
    by_m = Float64(maximum(abs, fields.By)) + (B0y === nothing ? 0.0 : Float64(maximum(abs, B0y)))
    bz_m = Float64(maximum(abs, fields.Bz)) + (B0z === nothing ? 0.0 : Float64(maximum(abs, B0z)))
    bmag_max = hypot(bx_m, by_m, bz_m)
    u_max = hypot(Float64(maximum(abs, fields.ux)), Float64(maximum(abs, fields.uy)), Float64(maximum(abs, fields.uz)))
    return _faraday_nsub_from_rates(
        3, dt, bmag_max, u_max, Float64(minimum(fields.n)), Float64(maximum(fields.n)),
        kx + ky + kz, kx * kx + ky * ky + kz * kz, abs(Float64(grid.ch)); kwargs...
    )
end

@inline function _apply_1d_limiter!(
        f, basis, grid, n_active::Int, limiter_mode::Union{Symbol, Val},
        basis_v::Union{Nothing, GLLBasis} = nothing
    )
    lm = _unwrap_val(limiter_mode)
    if lm === :moment_preserving
        return basis_v === nothing ?
            moment_preserving_limiter!(f, basis, n_active; dv = grid.dv) :
            moment_preserving_limiter!(f, basis, basis_v, n_active; dv = grid.dv)
    elseif lm === :subcell
        return basis_v === nothing ?
            subcell_limiter!(f, basis, n_active) :
            subcell_limiter!(f, basis, basis_v, n_active)
    end
    return basis_v === nothing ?
        zhang_shu_limiter!(f, basis, n_active) :
        zhang_shu_limiter!(f, basis, basis_v, n_active)
end

"""
    ssp_rk3_vlasov_step!(pool, fields, basis, grid, mgr; dt, use_limiter=true)

Pure Vlasov time step with frozen fields.
"""
function ssp_rk3_vlasov_step!(
        pool::PhaseSpacePool1D3V{A5},
        fields::HybridFields1D,
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        use_limiter::Bool = true,
        limiter_mode::Union{Symbol, Val} = :zhang_shu,
        bc::Union{Nothing, BoundaryCondition1D} = nothing,
        timer::Union{Nothing, TimerOutput} = nothing,
        Te::Real = 0.0,
        electron_model::Union{Symbol, Val} = :isothermal,
        electron_mass::Real = 0.0,
        work::Union{Nothing, StepWorkspace} = nothing,
        collisions::Union{Nothing, BGKCollisionOperator} = nothing,
        kwargs...
    ) where {A5, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)
    validate_limiter_mode(limiter_mode)
    lm = _unwrap_val(limiter_mode)

    if collisions !== nothing && collisions.nu > 0.0
        _require_rhs(pool)
        op = collisions::BGKCollisionOperator
        z = op.nu * Float64(dt)

        copyto!(pool.f0, pool.f)
        if bc !== nothing
            @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
        end
        @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(
            pool.rhs, pool.f, pool.f0, one(FT), zero(FT), Δt, pool, fields, basis, grid, n_active
        )
        @optional_timeit timer "BGK Collisions" bgk_etd2rk_stage1!(
            pool.f, pool.f0, pool.rhs, pool, basis, grid, n_active, z, op, work
        )

        if bc !== nothing
            @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
        end
        @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(
            pool.rhs, pool.f, pool.f, one(FT), zero(FT), Δt, pool, fields, basis, grid, n_active
        )
        @optional_timeit timer "BGK Collisions" bgk_etd2rk_stage2!(
            pool.f, pool.f0, pool.rhs, pool, basis, grid, n_active, z, op, work
        )
        if use_limiter && lm !== :none
            @optional_timeit timer "Positivity Limiter" _apply_1d_limiter!(pool.f, basis, grid, n_active, limiter_mode)
        end

        if bc !== nothing
            @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
        end
        _sync_cpu_ka!(backend)
        return nothing
    end

    _require_rhs(pool)

    # Zero-copy 3-register SSP-RK3: f -> f0 -> rhs -> f (0 full array copies).
    # Stage 1: f0 = f + Δt * L(f)
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(
        pool.f0, pool.f, pool.f, zero(FT), one(FT), Δt, pool, fields, basis, grid, n_active
    )
    if use_limiter && lm !== :none
        @optional_timeit timer "Positivity Limiter" _apply_1d_limiter!(pool.f0, basis, grid, n_active, limiter_mode)
    end

    # Stage 2: rhs = 3/4 f + 1/4 f0 + (Δt/4) L(f0)
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, _pool_with_f(pool, pool.f0), basis, grid, bc)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(
        pool.rhs, pool.f0, pool.f, FT(0.75), FT(0.25), FT(0.25) * Δt, pool, fields, basis, grid, n_active
    )
    if use_limiter && lm !== :none
        @optional_timeit timer "Positivity Limiter" _apply_1d_limiter!(pool.rhs, basis, grid, n_active, limiter_mode)
    end

    # Stage 3: f = 1/3 f + 2/3 rhs + (2Δt/3) L(rhs)
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, _pool_with_f(pool, pool.rhs), basis, grid, bc)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(
        pool.f, pool.rhs, pool.f, FT(1 / 3), FT(2 / 3), FT(2 / 3) * Δt, pool, fields, basis, grid, n_active
    )
    if use_limiter && lm !== :none
        @optional_timeit timer "Positivity Limiter" _apply_1d_limiter!(pool.f, basis, grid, n_active, limiter_mode)
    end

    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    _sync_cpu_ka!(backend)
    return nothing
end

"""
    ssp_rk3_hybrid_step!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, use_limiter=true, periodic=true, bc=nothing, timer=nothing)

Fully self-consistent hybrid-Vlasov time step coupling kinetic ions and fluid electromagnetic fields.
Strang splitting of the field and particle sub-flows, second order in `dt`: a subcycled
Faraday/Ohm half step, an SSP-RK3 Vlasov step with `B` frozen, and a second field half step
(see [`_strang_hybrid_step!`](@ref LingXiaoBoltz.TimeIntegration._strang_hybrid_step!)).
"""
function ssp_rk3_hybrid_step!(
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        n_sub::Int = 5,
        field_solver::Union{Symbol, Val} = :explicit_rk3,
        Te::Real = 0.0,
        electron_model::Union{Symbol, Val} = :isothermal,
        gamma_e::Real = 5 / 3,
        cgl_isotropization_rate::Real = 0.0,
        electron_mass::Real = 0.0,
        nu_en::Union{Nothing, Real} = nothing,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        collisions::Union{Nothing, BGKCollisionOperator} = nothing,
        eta::Real = 0.0,
        eta_h::Union{Nothing, Real} = nothing,
        upwind_fields::Bool = true,
        upwind_floor::Real = 0.1,
        upwind_alpha_w::Real = 0.0,
        upwind_iso_alpha::Real = 0.0,
        n_floor::Real = 1.0e-4,
        use_limiter::Bool = true,
        limiter_mode::Union{Symbol, Val} = :zhang_shu,
        periodic::Bool = true,
        bc::Union{Nothing, BoundaryCondition1D} = nothing,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        basis_v::Union{Nothing, GLLBasis} = nothing
    ) where {FTF, FT}
    nu_en_f, un_f = _validate_en_params(nu_en, electron_mass, un)
    if collisions === nothing
        o = (; n_sub, field_solver, Te, electron_model, gamma_e, cgl_isotropization_rate, electron_mass, nu_en = nu_en_f, un = un_f, collisions = nothing, eta, eta_h, upwind_fields, upwind_floor, upwind_alpha_w, n_floor, use_limiter, limiter_mode, periodic, bc, timer, work, basis_v)
        return _strang_hybrid_step!(Val(:ssprk3), pool, fields, basis, grid, mgr.n_active, dt, o)
    else
        op = collisions::BGKCollisionOperator
        o = (; n_sub, field_solver, Te, electron_model, gamma_e, cgl_isotropization_rate, electron_mass, nu_en = nu_en_f, un = un_f, collisions = op, eta, eta_h, upwind_fields, upwind_floor, upwind_alpha_w, n_floor, use_limiter, limiter_mode, periodic, bc, timer, work, basis_v)
        return _strang_hybrid_step!(Val(:ssprk3), pool, fields, basis, grid, mgr.n_active, dt, o)
    end
end

"""
    ssp_rk2_lowstorage_vlasov_step!(pool, fields, basis, grid, mgr; dt, use_limiter=true, bc=nothing)

Low-storage 2-register SSP-RK2 time step for pure Vlasov advection (zero memory allocation for RHS,
zero full array copies).
Stage 1: f0 = f + dt * L(f)
Stage 2: f = 0.5 * f + 0.5 * f0 + 0.5 * dt * L(f0)
"""
function ssp_rk2_lowstorage_vlasov_step!(
        pool::PhaseSpacePool1D3V{A5},
        fields::HybridFields1D,
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        use_limiter::Bool = true,
        limiter_mode::Union{Symbol, Val} = :zhang_shu,
        bc::Union{Nothing, BoundaryCondition1D} = nothing,
        timer::Union{Nothing, TimerOutput} = nothing,
        Te::Real = 0.0,
        electron_model::Union{Symbol, Val} = :isothermal,
        electron_mass::Real = 0.0,
        work::Union{Nothing, StepWorkspace} = nothing,
        kwargs...
    ) where {A5, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)
    validate_limiter_mode(limiter_mode)
    lm = _unwrap_val(limiter_mode)

    # Zero-copy 2-register SSP-RK2: f -> f0 -> f
    # Stage 1: f0 = f + Δt * L(f)
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(
        pool.f0, pool.f, pool.f, zero(FT), one(FT), Δt, pool, fields, basis, grid, n_active
    )
    if use_limiter && lm !== :none
        @optional_timeit timer "Positivity Limiter" _apply_1d_limiter!(pool.f0, basis, grid, n_active, limiter_mode)
    end

    # Stage 2: f = 0.5 * f + 0.5 * f0 + 0.5 * Δt * L(f0)
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, _pool_with_f(pool, pool.f0), basis, grid, bc)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(
        pool.f, pool.f0, pool.f, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active
    )
    if use_limiter && lm !== :none
        @optional_timeit timer "Positivity Limiter" _apply_1d_limiter!(pool.f, basis, grid, n_active, limiter_mode)
    end

    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    _sync_cpu_ka!(backend)
    return nothing
end

"""
    ssp_rk2_lowstorage_hybrid_step!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, use_limiter=true, periodic=true, bc=nothing, timer=nothing)

Low-storage 2-register SSP-RK2 time step coupling kinetic ions and fluid electromagnetic fields.
Operates with strictly 2 memory registers (pool.f and pool.f0), reducing global device memory by 33%.
The field/particle coupling is the same second-order Strang splitting as [`ssp_rk3_hybrid_step!`](@ref).
"""
function ssp_rk2_lowstorage_hybrid_step!(
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        n_sub::Int = 5,
        field_solver::Union{Symbol, Val} = :explicit_rk3,
        Te::Real = 0.0,
        electron_model::Union{Symbol, Val} = :isothermal,
        gamma_e::Real = 5 / 3,
        cgl_isotropization_rate::Real = 0.0,
        electron_mass::Real = 0.0,
        nu_en::Union{Nothing, Real} = nothing,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        collisions::Union{Nothing, BGKCollisionOperator} = nothing,
        eta::Real = 0.0,
        eta_h::Union{Nothing, Real} = nothing,
        upwind_fields::Bool = true,
        upwind_floor::Real = 0.1,
        upwind_alpha_w::Real = 0.0,
        upwind_iso_alpha::Real = 0.0,
        n_floor::Real = 1.0e-4,
        use_limiter::Bool = true,
        limiter_mode::Union{Symbol, Val} = :zhang_shu,
        periodic::Bool = true,
        bc::Union{Nothing, BoundaryCondition1D} = nothing,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        basis_v::Union{Nothing, GLLBasis} = nothing
    ) where {FTF, FT}
    nu_en_f, un_f = _validate_en_params(nu_en, electron_mass, un)
    if collisions === nothing
        o = (; n_sub, field_solver, Te, electron_model, gamma_e, cgl_isotropization_rate, electron_mass, nu_en = nu_en_f, un = un_f, collisions = nothing, eta, eta_h, upwind_fields, upwind_floor, upwind_alpha_w, n_floor, use_limiter, limiter_mode, periodic, bc, timer, work, basis_v)
        return _strang_hybrid_step!(Val(:lowstorage_rk2), pool, fields, basis, grid, mgr.n_active, dt, o)
    else
        op = collisions::BGKCollisionOperator
        o = (; n_sub, field_solver, Te, electron_model, gamma_e, cgl_isotropization_rate, electron_mass, nu_en = nu_en_f, un = un_f, collisions = op, eta, eta_h, upwind_fields, upwind_floor, upwind_alpha_w, n_floor, use_limiter, limiter_mode, periodic, bc, timer, work, basis_v)
        return _strang_hybrid_step!(Val(:lowstorage_rk2), pool, fields, basis, grid, mgr.n_active, dt, o)
    end
end

"""
    ssp_rk2_lowstorage_poisson_step!(pool, fields, basis, grid, mgr; dt, q=grid.qm, n0=1.0, use_limiter=true, timer=nothing, kwargs...)

Low-storage 2-register SSP-RK2 time step coupling kinetic particles and electrostatic Poisson electric field.
Operates with strictly 2 memory registers (`pool.f` and `pool.f0`) with zero full array copies.
"""
function ssp_rk2_lowstorage_poisson_step!(
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        q::Real = grid.qm,
        n0::Real = 1.0,
        use_limiter::Bool = true,
        limiter_mode::Union{Symbol, Val} = :zhang_shu,
        timer::Union{Nothing, TimerOutput} = nothing,
        Te::Real = 0.0,
        electron_model::Union{Symbol, Val} = :isothermal,
        electron_mass::Real = 0.0,
        work::Union{Nothing, StepWorkspace} = nothing,
        collisions = nothing,
        basis_v::Union{Nothing, GLLBasis} = nothing,
        kwargs...
    ) where {FTF, FT}
    collisions === nothing ||
        throw(ArgumentError("ssp_rk2_lowstorage_poisson_step! uses 2 registers and does not support BGK collisions"))
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)
    validate_limiter_mode(limiter_mode)
    lm = _unwrap_val(limiter_mode)

    # Zero-copy 2-register SSP-RK2: f -> f0 -> f
    # Stage 1:
    @optional_timeit timer "Moment Reductions" compute_moments!(fields, pool, basis, grid, n_active; basis_v = basis_v)
    @optional_timeit timer "Poisson Solver" solve_poisson_1d!(fields.Ex, fields.n, grid.dx, basis; q = q, n0 = n0)

    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(
        pool.f0, pool.f, pool.f, zero(FT), one(FT), Δt, pool, fields, basis, grid, n_active
    )
    if use_limiter && lm !== :none
        @optional_timeit timer "Positivity Limiter" _apply_1d_limiter!(pool.f0, basis, grid, n_active, limiter_mode, basis_v)
    end

    # Stage 2:
    @optional_timeit timer "Moment Reductions" compute_moments!(fields, _pool_with_f(pool, pool.f0), basis, grid, n_active; basis_v = basis_v)
    @optional_timeit timer "Poisson Solver" solve_poisson_1d!(fields.Ex, fields.n, grid.dx, basis; q = q, n0 = n0)

    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(
        pool.f, pool.f0, pool.f, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active
    )
    if use_limiter && lm !== :none
        @optional_timeit timer "Positivity Limiter" _apply_1d_limiter!(pool.f, basis, grid, n_active, limiter_mode, basis_v)
    end

    @optional_timeit timer "Moment Reductions" compute_moments!(fields, pool, basis, grid, n_active; basis_v = basis_v)
    @optional_timeit timer "Poisson Solver" solve_poisson_1d!(fields.Ex, fields.n, grid.dx, basis; q = q, n0 = n0)

    _sync_cpu_ka!(backend)
    return nothing
end


"""
    ssp_rk2_lowstorage_hybrid_step_2d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true)

Low-storage 2-register SSP-RK2 hybrid kinetic-fluid step in 2D3V phase space, with the
second-order Strang field/particle coupling of [`ssp_rk3_hybrid_step!`](@ref).
"""
function _hybrid_step_2d_n!(
        scheme::Val,
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        n_active::Int;
        dt::Real,
        n_sub::Int = 5,
        field_solver::Union{Symbol, Val} = :explicit_rk3,
        Te::Real = 0.0,
        electron_model::Union{Symbol, Val} = :isothermal,
        gamma_e::Real = 5 / 3,
        cgl_isotropization_rate::Real = 0.0,
        electron_mass::Real = 0.0,
        nu_en::Union{Nothing, Real} = nothing,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        collisions::Union{Nothing, BGKCollisionOperator} = nothing,
        eta::Real = 0.0,
        eta_h::Union{Nothing, Real} = nothing,
        upwind_fields::Bool = true,
        upwind_floor::Real = 0.1,
        upwind_alpha_w::Real = 0.0,
        upwind_iso_alpha::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        obstacle::Union{Nothing, AbstractObstacle} = nothing,
        bcs::Union{Nothing, DomainBoundaries2D} = nothing,
        halo_begin = nothing,
        halo_wait = nothing,
        use_limiter::Bool = true,
        limiter_mode::Union{Symbol, Val} = :zhang_shu,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        basis_v::Union{Nothing, GLLBasis} = nothing
    ) where {FTF, FT}
    nu_en_f, un_f = _validate_en_params(nu_en, electron_mass, un)
    per = periodic isa Bool ? (periodic, periodic) : periodic
    if collisions === nothing
        o = (;
            n_sub, field_solver, Te, electron_model, gamma_e, cgl_isotropization_rate, electron_mass, nu_en = nu_en_f, un = un_f, collisions = nothing,
            eta, eta_h, upwind_fields, upwind_floor, upwind_alpha_w, upwind_iso_alpha, n_floor, use_limiter, limiter_mode, periodic = per,
            B0x, B0y, B0z, obstacle, bcs, halo_begin, halo_wait, timer, work, basis_v,
        )
        return _strang_hybrid_step!(scheme, pool, fields, basis, grid, n_active, dt, o)
    else
        op = collisions::BGKCollisionOperator
        o = (;
            n_sub, field_solver, Te, electron_model, gamma_e, cgl_isotropization_rate, electron_mass, nu_en = nu_en_f, un = un_f, collisions = op,
            eta, eta_h, upwind_fields, upwind_floor, upwind_alpha_w, upwind_iso_alpha, n_floor, use_limiter, limiter_mode, periodic = per,
            B0x, B0y, B0z, obstacle, bcs, halo_begin, halo_wait, timer, work, basis_v,
        )
        return _strang_hybrid_step!(scheme, pool, fields, basis, grid, n_active, dt, o)
    end
end

"""
    ssp_rk2_lowstorage_hybrid_step_2d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true)

Low-storage 2-register SSP-RK2 hybrid kinetic-fluid step in 2D3V phase space, with the
second-order Strang field/particle coupling of [`ssp_rk3_hybrid_step!`](@ref).
"""
@inline ssp_rk2_lowstorage_hybrid_step_2d!(
    pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V,
    mgr::BlockManager; kwargs...
) = _hybrid_step_2d_n!(Val(:lowstorage_rk2), pool, fields, basis, grid, mgr.n_active; kwargs...)

"""
    ssp_rk3_hybrid_step_2d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing, obstacle=nothing, bcs=nothing, use_limiter=true, timer=nothing)

Strang-coupled hybrid kinetic-fluid step in 2D3V phase space (SSP-RK3 Vlasov flow between two
subcycled field half steps, second order in `dt`) with support for
background magnetic field splitting, outer domain boundary conditions, and immersed obstacle electrodynamics.
"""
@inline ssp_rk3_hybrid_step_2d!(
    pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V,
    mgr::BlockManager; kwargs...
) = _hybrid_step_2d_n!(Val(:ssprk3), pool, fields, basis, grid, mgr.n_active; kwargs...)

"""
    ssp_rk2_lowstorage_hybrid_step_2d!(pool, fields, basis, grid, dt; kwargs...)

Convenience overload automatically wrapping active elements into a BlockManager.
"""
@inline ssp_rk2_lowstorage_hybrid_step_2d!(
    pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V, dt::Real;
    kwargs...
) = _hybrid_step_2d_n!(Val(:lowstorage_rk2), pool, fields, basis, grid, size(pool.f, 6); dt = dt, kwargs...)

"""
    ssp_rk3_hybrid_step_2d!(pool, fields, basis, grid, dt; kwargs...)

Convenience overload automatically wrapping active elements into a BlockManager.
"""
@inline ssp_rk3_hybrid_step_2d!(
    pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V, dt::Real;
    kwargs...
) = _hybrid_step_2d_n!(Val(:ssprk3), pool, fields, basis, grid, size(pool.f, 6); dt = dt, kwargs...)

function _hybrid_step_3d_n!(
        scheme::Val,
        pool::PhaseSpacePool3D3V,
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid3D3V{FT},
        n_active::Int;
        dt::Real,
        n_sub::Int = 5,
        field_solver::Union{Symbol, Val} = :explicit_rk3,
        Te::Real = 0.0,
        electron_model::Union{Symbol, Val} = :isothermal,
        gamma_e::Real = 5 / 3,
        cgl_isotropization_rate::Real = 0.0,
        electron_mass::Real = 0.0,
        nu_en::Union{Nothing, Real} = nothing,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        collisions::Union{Nothing, BGKCollisionOperator} = nothing,
        eta::Real = 0.0,
        eta_h::Union{Nothing, Real} = nothing,
        upwind_fields::Bool = true,
        upwind_floor::Real = 0.1,
        upwind_alpha_w::Real = 0.0,
        upwind_iso_alpha::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        obstacle::Union{Nothing, AbstractObstacle} = nothing,
        ionosphere::Union{Nothing, IonosphereCoupler} = nothing,
        t::Real = 0.0,
        bcs::Union{Nothing, DomainBoundaries3D} = nothing,
        halo_begin = nothing,
        halo_wait = nothing,
        use_limiter::Bool = true,
        limiter_mode::Union{Symbol, Val} = :zhang_shu,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        basis_v::Union{Nothing, GLLBasis} = nothing
    ) where {FTF, FT}
    (obstacle !== nothing && ionosphere !== nothing) && throw(
        ArgumentError("cannot specify both `obstacle` and `ionosphere` simultaneously")
    )
    nu_en_f, un_f = _validate_en_params(nu_en, electron_mass, un)
    if ionosphere !== nothing
        if !ionosphere.initialized || (ionosphere.step_counter % ionosphere.couple_every == 0)
            @optional_timeit timer "Ionosphere Solve" update_ionosphere!(
                ionosphere, fields, basis, grid;
                B0x = B0x, B0y = B0y, B0z = B0z, t = t, periodic = periodic, work = work
            )
        end
        ionosphere.step_counter += 1
    end
    per = periodic isa Bool ? (periodic, periodic, periodic) : periodic
    if collisions === nothing
        o = (;
            n_sub, field_solver, Te, electron_model, gamma_e, cgl_isotropization_rate, electron_mass, nu_en = nu_en_f, un = un_f, collisions = nothing,
            eta, eta_h, upwind_fields, upwind_floor, upwind_alpha_w, upwind_iso_alpha, n_floor, use_limiter, limiter_mode, periodic = per,
            B0x, B0y, B0z, obstacle, ionosphere, t = Float64(t), bcs, halo_begin, halo_wait, timer, work, basis_v,
        )
        return _strang_hybrid_step!(scheme, pool, fields, basis, grid, n_active, dt, o)
    else
        op = collisions::BGKCollisionOperator
        o = (;
            n_sub, field_solver, Te, electron_model, gamma_e, cgl_isotropization_rate, electron_mass, nu_en = nu_en_f, un = un_f, collisions = op,
            eta, eta_h, upwind_fields, upwind_floor, upwind_alpha_w, upwind_iso_alpha, n_floor, use_limiter, limiter_mode, periodic = per,
            B0x, B0y, B0z, obstacle, ionosphere, t = Float64(t), bcs, halo_begin, halo_wait, timer, work, basis_v,
        )
        return _strang_hybrid_step!(scheme, pool, fields, basis, grid, n_active, dt, o)
    end
end

"""
    ssp_rk3_hybrid_step_3d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing, obstacle=nothing, bcs=nothing, use_limiter=true)

Strang-coupled hybrid kinetic-fluid step in 3D3V phase space (SSP-RK3 Vlasov flow between two
subcycled field half steps, second order in `dt`).
Couples 6D kinetic ions, 3D SBP-SAT Dedner GLM Maxwell-Faraday field solver, generalized Ohm's law,
background magnetic field splitting, outer domain boundary conditions, and immersed obstacle electrodynamics.
"""
@inline ssp_rk3_hybrid_step_3d!(
    pool::PhaseSpacePool3D3V, fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V,
    mgr::BlockManager; kwargs...
) = _hybrid_step_3d_n!(Val(:ssprk3), pool, fields, basis, grid, mgr.n_active; kwargs...)

"""
    ssp_rk2_lowstorage_hybrid_step_3d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing, obstacle=nothing, bcs=nothing, use_limiter=true, timer=nothing)

Low-storage 2-register SSP-RK2 hybrid kinetic-fluid step in 3D3V phase space, Strang-coupled
to the field solver as in [`ssp_rk3_hybrid_step_3d!`](@ref).
Operates with strictly 2 memory registers (`pool.f` and `pool.f0`), saving 33% phase-space device memory.
"""
@inline ssp_rk2_lowstorage_hybrid_step_3d!(
    pool::PhaseSpacePool3D3V, fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V,
    mgr::BlockManager; kwargs...
) = _hybrid_step_3d_n!(Val(:lowstorage_rk2), pool, fields, basis, grid, mgr.n_active; kwargs...)

"""
    ssp_rk2_lowstorage_hybrid_step_3d!(pool, fields, basis, grid, dt; kwargs...)

Convenience overload automatically wrapping active elements into a BlockManager.
"""
@inline ssp_rk2_lowstorage_hybrid_step_3d!(
    pool::PhaseSpacePool3D3V, fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V, dt::Real;
    kwargs...
) = _hybrid_step_3d_n!(Val(:lowstorage_rk2), pool, fields, basis, grid, size(pool.f, 7); dt = dt, kwargs...)

"""
    ssp_rk3_hybrid_step_3d!(pool, fields, basis, grid, dt; kwargs...)

Convenience overload automatically wrapping active elements into a BlockManager.
"""
@inline ssp_rk3_hybrid_step_3d!(
    pool::PhaseSpacePool3D3V, fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V, dt::Real;
    kwargs...
) = _hybrid_step_3d_n!(Val(:ssprk3), pool, fields, basis, grid, size(pool.f, 7); dt = dt, kwargs...)

# ==============================================================================
# Strang-coupled hybrid step
#
# The hybrid state U = (f, B) is advanced as Φ_B(dt/2) ∘ Φ_A(dt) ∘ Φ_B(dt/2):
#
#   Φ_A  Vlasov with B frozen.  E is re-evaluated from the moments of the current f at
#        every RK stage, so the SSP-RK3 / low-storage SSP-RK2 stages are consistent;
#   Φ_B  Faraday/GLM with the moments frozen: the SSP-RK3 subcycler, cld(n_sub, 2)
#        substeps per half step, so a substep never exceeds dt / n_sub.
#
# Strang splitting is second order whenever both sub-flows are integrated to at least
# second order (test/test_temporal_convergence.jl).  When `electron_model === :cgl`,
# symmetric half-steps `Φ_P(dt/2)` of the CGL pressure invariants wrap the step on the
# outside.
#
# The six public hybrid steppers forward here; the dimension-specific calls are the
# `_hs_*` hooks below, dispatched on the pool type.
# ==============================================================================

struct _HybridStep{Po, Fi, Ba, BaV, Gr, O, PS, BT}
    pool::Po
    fields::Fi
    basis::Ba
    basis_v::BaV
    grid::Gr
    n_active::Int
    o::O
    post::PS
    B_tot::BT
end

const _HS1 = _HybridStep{<:PhaseSpacePool1D3V}
const _HS2 = _HybridStep{<:PhaseSpacePool2D3V}
const _HS3 = _HybridStep{<:PhaseSpacePool3D3V}
const _HS23 = Union{_HS2, _HS3}

@inline _has_B0(o) = (o.B0x !== nothing) || (o.B0y !== nothing) || (o.B0z !== nothing)
@inline _opt_basis_v(o) = haskey(o, :basis_v) ? o.basis_v : nothing
# Multi-species runs put the mass-weighted bulk velocity in the motional term of Ohm's law.
@inline _u_bulk(o) = haskey(o, :u_bulk) ? o.u_bulk : nothing
@inline _gamma_e(o) = haskey(o, :gamma_e) ? o.gamma_e : (5 / 3)
@inline _cgl_iso_rate(o) = haskey(o, :cgl_isotropization_rate) ? o.cgl_isotropization_rate : 0.0
@inline _limiter_mode(o) = haskey(o, :limiter_mode) ? o.limiter_mode : :zhang_shu
@inline _nu_en(o) = haskey(o, :nu_en) ? o.nu_en : nothing
@inline _un(o) = haskey(o, :un) ? o.un : (0.0, 0.0, 0.0)
@inline _E0(o) = haskey(o, :E0) ? o.E0 : (0.0, 0.0, 0.0)
@inline _bgk_op(o) = haskey(o, :collisions) ? o.collisions : nothing
@inline _is_quasineutral(o) = haskey(o, :quasineutral) && o.quasineutral
@inline _qn_solver(o) = haskey(o, :qn_solver) ? o.qn_solver : nothing
@inline _qn_itmax(o) = haskey(o, :qn_itmax) ? o.qn_itmax : 0
@inline _B0_arr_1d(o) = haskey(o, :B0_arr) ? o.B0_arr : nothing
@inline _ionosphere(o) = haskey(o, :ionosphere) ? o.ionosphere : nothing
@inline _step_time(o) = haskey(o, :t) ? o.t : 0.0
@inline _eta_h(o) = haskey(o, :eta_h) ? o.eta_h : nothing
@inline _upwind_fields(o) = haskey(o, :upwind_fields) ? o.upwind_fields : true
@inline _upwind_floor(o) = haskey(o, :upwind_floor) ? o.upwind_floor : 0.1
@inline _upwind_alpha_w(o) = haskey(o, :upwind_alpha_w) ? o.upwind_alpha_w : 0.0
@inline _upwind_iso_alpha(o) = haskey(o, :upwind_iso_alpha) ? o.upwind_iso_alpha : 0.0
@inline _field_solver(o) = haskey(o, :field_solver) ? o.field_solver : :explicit_rk3

# Field used by the Vlasov force term: the evolved field itself, or B0 + B1 in a
# scratch triple when a background field is split off.
function _B_tot_buffers(fields, o)
    _has_B0(o) || return (fields.Bx, fields.By, fields.Bz)
    o.work === nothing && return (similar(fields.Bx), similar(fields.By), similar(fields.Bz))
    return o.work.B_tot
end

_hybrid_step(pool::PhaseSpacePool1D3V, fields, basis, grid, n, o) =
    _HybridStep(pool, fields, basis, _opt_basis_v(o) === nothing ? basis : _opt_basis_v(o), grid, n, o, PostStage1D(o.bc), nothing)
_hybrid_step(pool::PhaseSpacePool2D3V, fields, basis, grid, n, o) =
    _HybridStep(pool, fields, basis, _opt_basis_v(o), grid, n, o, PostStage2D(o.obstacle, o.bcs, grid, basis, o.work, o.B0x, o.B0y, o.B0z), _B_tot_buffers(fields, o))
_hybrid_step(pool::PhaseSpacePool3D3V, fields, basis, grid, n, o) =
    _HybridStep(pool, fields, basis, _opt_basis_v(o), grid, n, o, PostStage3D(o.obstacle, o.bcs, grid, basis, o.work, _ionosphere(o)), _B_tot_buffers(fields, o))

# --- boundary conditions, obstacle masks, inter-rank halos --------------------

function _hs_boundaries!(h::_HS1)
    if h.o.bc !== nothing
        @optional_timeit h.o.timer "Boundary Conditions" apply_boundary_conditions!(h.fields, h.pool, h.basis, h.grid, h.o.bc)
    end
    return nothing
end
_hs_boundaries!(h::_HS2) = _apply_bc_and_obstacles_2d!(
    h.fields, h.pool, h.basis, h.grid, h.n_active, h.o.bcs, h.o.obstacle, h.o.timer;
    work = h.o.work, B0x = h.o.B0x, B0y = h.o.B0y, B0z = h.o.B0z
)
_hs_boundaries!(h::_HS3) = _apply_bc_and_obstacles_3d!(h.fields, h.pool, h.basis, h.grid, h.n_active, h.o.bcs, h.o.obstacle, h.o.timer; work = h.o.work, ionosphere = _ionosphere(h.o))

@inline _has_halo(::_HS1) = false
@inline _has_halo(h::_HS23) = !(h.o.halo_begin isa Nothing)

_hs_halo_begin(::_HS1) = nothing
_hs_halo_begin(h::_HS23) = _apply_halo!(h.o.halo_begin)
_hs_halo_wait(::_HS1, tok) = nothing
function _hs_halo_wait(h::_HS23, tok)
    @optional_timeit h.o.timer "Halo Wait" _apply_halo!(h.o.halo_wait, tok)
    return nothing
end

_hs_post!(h::_HS1) = h.post(h.fields)
_hs_post!(h::_HS23) = h.post(h.fields)

function _hs_sync_B_tot!(h::_HS23)
    if _has_B0(h.o)
        _update_B_tot!(h.B_tot..., h.fields, h.o.B0x, h.o.B0y, h.o.B0z)
    end
    return nothing
end
_hs_sync_B_tot!(::_HS1) = nothing

# --- moments, Ohm's law, Faraday subcycling ----------------------------------

_hs_moments!(h::_HS1) = compute_moments!(h.fields, h.pool, h.basis, h.grid, h.n_active; n_floor = h.o.n_floor, basis_v = h.basis_v)
_hs_moments!(h::_HS2) = compute_moments_2d!(h.fields, h.pool, h.basis, h.grid, h.n_active; n_floor = h.o.n_floor, basis_v = h.basis_v)
_hs_moments!(h::_HS3) = compute_moments_3d!(h.fields, h.pool, h.basis, h.grid, h.n_active; n_floor = h.o.n_floor, basis_v = h.basis_v)

function _hs_ohm!(h::_HS1)
    o = h.o
    if _is_quasineutral(o)
        return solve_quasineutral_1d!(
            h.fields, h.basis, h.grid;
            Te = o.Te, gamma_e = _gamma_e(o), electron_model = o.electron_model,
            electron_mass = o.electron_mass, nu_en = _nu_en(o), E0 = _E0(o), un = _un(o),
            n_floor = o.n_floor, periodic = o.periodic, B0_arr = _B0_arr_1d(o),
            work = o.work, u_bulk = _u_bulk(o)
        )
    end
    em = _unwrap_val(o.electron_model)
    if em === :inertial && o.electron_mass > 0.0
        compute_ohm_electric_field!(
            h.fields, h.basis, h.grid.dx_inv;
            Te = o.Te, eta = o.eta, eta_h = _eta_h(o), n_floor = o.n_floor, periodic = o.periodic, work = o.work,
            electron_model = Val(:isothermal), gamma_e = _gamma_e(o),
            electron_mass = o.electron_mass, nu_en = _nu_en(o), un = _un(o),
            u_bulk = _u_bulk(o)
        )
        dBy = o.work === nothing ? similar(h.fields.By) : o.work.dRHS[2]
        dBz = o.work === nothing ? similar(h.fields.Bz) : o.work.dRHS[3]
        faraday_rhs!(dBy, dBz, h.fields.Ez, h.fields.Ey, h.basis, h.grid.dx_inv; periodic = o.periodic)
        FieldSolver._solve_inertial_helmholtz_1d!(
            dBy, dBz, h.fields, h.basis, h.grid.dx_inv, o.electron_mass, o.n_floor; periodic = o.periodic, work = o.work
        )
        return nothing
    end
    return compute_ohm_electric_field!(
        h.fields, h.basis, h.grid.dx_inv;
        Te = o.Te, eta = o.eta, eta_h = _eta_h(o), n_floor = o.n_floor, periodic = o.periodic, work = o.work,
        electron_model = o.electron_model, gamma_e = _gamma_e(o), electron_mass = o.electron_mass,
        nu_en = _nu_en(o), un = _un(o), u_bulk = _u_bulk(o)
    )
end
function _hs_ohm!(h::_HS2)
    o = h.o
    if _is_quasineutral(o)
        return solve_quasineutral_2d!(
            h.fields, _qn_solver(o), h.basis, h.grid;
            Te = o.Te, gamma_e = _gamma_e(o), electron_model = _unwrap_val(o.electron_model),
            electron_mass = o.electron_mass, nu_en = _nu_en(o), E0 = _E0(o), un = _un(o),
            n_floor = o.n_floor, B0x = o.B0x, B0y = o.B0y, B0z = o.B0z,
            u_bulk = _u_bulk(o), itmax = _qn_itmax(o)
        )
    end
    return compute_ohm_electric_field_2d!(
        h.fields, h.basis, h.grid.dx_inv, h.grid.dy_inv;
        Te = o.Te, eta = o.eta, eta_h = _eta_h(o), n_floor = o.n_floor, periodic = o.periodic,
        B0x = o.B0x, B0y = o.B0y, B0z = o.B0z, work = o.work,
        electron_model = o.electron_model, gamma_e = _gamma_e(o), electron_mass = o.electron_mass,
        nu_en = _nu_en(o), un = _un(o), u_bulk = _u_bulk(o)
    )
end
function _hs_ohm!(h::_HS3)
    o = h.o
    if _is_quasineutral(o)
        return solve_quasineutral_3d!(
            h.fields, _qn_solver(o), h.basis, h.grid;
            Te = o.Te, gamma_e = _gamma_e(o), electron_model = _unwrap_val(o.electron_model),
            electron_mass = o.electron_mass, nu_en = _nu_en(o), E0 = _E0(o), un = _un(o),
            n_floor = o.n_floor, B0x = o.B0x, B0y = o.B0y, B0z = o.B0z,
            u_bulk = _u_bulk(o), itmax = _qn_itmax(o)
        )
    end
    return compute_ohm_electric_field_3d!(
        h.fields, h.basis, h.grid.dx_inv, h.grid.dy_inv, h.grid.dz_inv;
        Te = o.Te, eta = o.eta, eta_h = _eta_h(o), n_floor = o.n_floor, periodic = o.periodic,
        B0x = o.B0x, B0y = o.B0y, B0z = o.B0z, work = o.work,
        electron_model = o.electron_model, gamma_e = _gamma_e(o), electron_mass = o.electron_mass,
        nu_en = _nu_en(o), un = _un(o), u_bulk = _u_bulk(o)
    )
end

function _hs_faraday!(h::_HS1, τ, m)
    o = h.o
    return solve_fields_subcycled!(
        h.fields, h.basis, h.grid.dx_inv, τ;
        n_sub = m, field_solver = _field_solver(o), Te = o.Te, eta = o.eta, eta_h = _eta_h(o),
        upwind_fields = _upwind_fields(o), upwind_floor = _upwind_floor(o),
        upwind_alpha_w = _upwind_alpha_w(o), n_floor = o.n_floor, periodic = o.periodic,
        post_stage_callback! = h.post, work = o.work, electron_model = o.electron_model,
        gamma_e = _gamma_e(o), electron_mass = o.electron_mass, nu_en = _nu_en(o),
        un = _un(o), u_bulk = _u_bulk(o)
    )
end
function _hs_faraday!(h::_HS2, τ, m)
    o = h.o
    return solve_fields_subcycled_2d!(
        h.fields, h.basis, h.grid, τ;
        n_sub = m, field_solver = _field_solver(o), Te = o.Te, eta = o.eta, eta_h = _eta_h(o),
        upwind_fields = _upwind_fields(o), upwind_floor = _upwind_floor(o),
        upwind_alpha_w = _upwind_alpha_w(o), upwind_iso_alpha = _upwind_iso_alpha(o),
        n_floor = o.n_floor, periodic = o.periodic,
        B0x = o.B0x, B0y = o.B0y, B0z = o.B0z, post_stage_callback! = h.post, work = o.work,
        electron_model = o.electron_model, gamma_e = _gamma_e(o),
        electron_mass = o.electron_mass, nu_en = _nu_en(o), un = _un(o), u_bulk = _u_bulk(o)
    )
end
function _hs_faraday!(h::_HS3, τ, m)
    o = h.o
    return solve_fields_subcycled_3d!(
        h.fields, h.basis, h.grid, τ;
        n_sub = m, field_solver = _field_solver(o), Te = o.Te, eta = o.eta, eta_h = _eta_h(o),
        upwind_fields = _upwind_fields(o), upwind_floor = _upwind_floor(o),
        upwind_alpha_w = _upwind_alpha_w(o), upwind_iso_alpha = _upwind_iso_alpha(o),
        n_floor = o.n_floor, periodic = o.periodic,
        B0x = o.B0x, B0y = o.B0y, B0z = o.B0z, post_stage_callback! = h.post, work = o.work,
        electron_model = o.electron_model, gamma_e = _gamma_e(o),
        electron_mass = o.electron_mass, nu_en = _nu_en(o), un = _un(o), u_bulk = _u_bulk(o)
    )
end

@noinline _hs_cgl!(h::_HS1, dt) = advance_electron_pressure_cgl!(
    h.fields, h.basis, h.grid, dt;
    n_sub = h.o.n_sub, periodic = h.o.periodic,
    isotropization_rate = _cgl_iso_rate(h.o), work = h.o.work
)
@noinline _hs_cgl!(h::_HS23, dt) = advance_electron_pressure_cgl!(
    h.fields, h.basis, h.grid, dt; n_sub = h.o.n_sub, periodic = h.o.periodic,
    B0x = h.o.B0x, B0y = h.o.B0y, B0z = h.o.B0z,
    isotropization_rate = _cgl_iso_rate(h.o), work = h.o.work
)
@noinline _hs_pe!(h::_HybridStep, dt) = advance_electron_pressure_pe!(
    h.fields, h.basis, h.grid, dt;
    gamma_e = _gamma_e(h.o), eta = h.o.eta, n_sub = h.o.n_sub,
    n_floor = h.o.n_floor, periodic = h.o.periodic, work = h.o.work
)

# --- Vlasov stage update and limiter ------------------------------------------

_hs_update!(h::_HS1, dest, src, base, cb, cs, cdt) =
    vlasov_dg_stage_update!(dest, src, base, cb, cs, cdt, h.pool, h.fields, h.basis, h.grid, h.n_active)
function _hs_update!(h::_HS2, dest, src, base, cb, cs, cdt)
    obs = haskey(h.o, :obstacle) ? h.o.obstacle : nothing
    ct = obs === nothing ? nothing : Obstacles._get_obstacle_spatial_mask(h.fields, obs, h.grid, h.basis, h.o.work).cell_type
    if h.basis_v === nothing
        return vlasov_dg_stage_update_2d!(
            dest, src, base, cb, cs, cdt, h.pool, h.fields, h.basis, h.grid, h.n_active;
            Bx = h.B_tot[1], By = h.B_tot[2], Bz = h.B_tot[3], cell_type = ct
        )
    end
    return vlasov_dg_stage_update_2d!(
        dest, src, base, cb, cs, cdt, h.pool, h.fields, h.basis, h.basis_v, h.grid, h.n_active;
        Bx = h.B_tot[1], By = h.B_tot[2], Bz = h.B_tot[3], cell_type = ct
    )
end
function _hs_update!(h::_HS3, dest, src, base, cb, cs, cdt)
    obs = haskey(h.o, :obstacle) ? h.o.obstacle : nothing
    ct = obs === nothing ? nothing : Obstacles._get_obstacle_spatial_mask(h.fields, obs, h.grid, h.basis, h.o.work).cell_type
    if h.basis_v === nothing
        return vlasov_dg_stage_update_3d!(
            dest, src, base, cb, cs, cdt, h.pool, h.fields, h.basis, h.grid, h.n_active;
            Bx = h.B_tot[1], By = h.B_tot[2], Bz = h.B_tot[3], cell_type = ct
        )
    end
    return vlasov_dg_stage_update_3d!(
        dest, src, base, cb, cs, cdt, h.pool, h.fields, h.basis, h.basis_v, h.grid, h.n_active;
        Bx = h.B_tot[1], By = h.B_tot[2], Bz = h.B_tot[3], cell_type = ct
    )
end

function _hs_limiter!(h::_HS1, f)
    lm = _unwrap_val(_limiter_mode(h.o))
    if lm === :moment_preserving
        return moment_preserving_limiter!(f, h.basis, h.n_active; dv = h.grid.dv)
    elseif lm === :subcell
        return subcell_limiter!(f, h.basis, h.n_active)
    end
    return zhang_shu_limiter!(f, h.basis, h.n_active)
end
@noinline function _hs_alt_limiter_2d!(h, f, lm::Symbol)
    if lm === :moment_preserving
        return h.basis_v === nothing ?
            moment_preserving_limiter_2d!(f, h.basis, h.n_active; dv = h.grid.dv) :
            moment_preserving_limiter_2d!(f, h.basis, h.basis_v, h.n_active; dv = h.grid.dv)
    elseif lm === :subcell
        return h.basis_v === nothing ?
            subcell_limiter_2d!(f, h.basis, h.n_active) :
            subcell_limiter_2d!(f, h.basis, h.basis_v, h.n_active)
    end
    return h.basis_v === nothing ?
        zhang_shu_limiter_2d!(f, h.basis, h.n_active) :
        zhang_shu_limiter_2d!(f, h.basis, h.basis_v, h.n_active)
end
@noinline function _hs_alt_limiter_2d_masked!(h, f, m, lm::Symbol)
    if lm === :moment_preserving
        return h.basis_v === nothing ?
            moment_preserving_limiter_2d!(f, h.basis, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords; dv = h.grid.dv) :
            moment_preserving_limiter_2d!(f, h.basis, h.basis_v, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords; dv = h.grid.dv)
    elseif lm === :subcell
        return h.basis_v === nothing ?
            subcell_limiter_2d!(f, h.basis, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords) :
            subcell_limiter_2d!(f, h.basis, h.basis_v, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords)
    end
    return h.basis_v === nothing ?
        zhang_shu_limiter_2d!(f, h.basis, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords) :
        zhang_shu_limiter_2d!(f, h.basis, h.basis_v, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords)
end
@noinline function _hs_alt_limiter_3d!(h, f, lm::Symbol)
    if lm === :moment_preserving
        return h.basis_v === nothing ?
            moment_preserving_limiter_3d!(f, h.basis, h.n_active; dv = h.grid.dv) :
            moment_preserving_limiter_3d!(f, h.basis, h.basis_v, h.n_active; dv = h.grid.dv)
    elseif lm === :subcell
        return h.basis_v === nothing ?
            subcell_limiter_3d!(f, h.basis, h.n_active) :
            subcell_limiter_3d!(f, h.basis, h.basis_v, h.n_active)
    end
    return h.basis_v === nothing ?
        zhang_shu_limiter_3d!(f, h.basis, h.n_active) :
        zhang_shu_limiter_3d!(f, h.basis, h.basis_v, h.n_active)
end
@noinline function _hs_alt_limiter_3d_masked!(h, f, m, lm::Symbol)
    if lm === :moment_preserving
        return h.basis_v === nothing ?
            moment_preserving_limiter_3d!(f, h.basis, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords; dv = h.grid.dv) :
            moment_preserving_limiter_3d!(f, h.basis, h.basis_v, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords; dv = h.grid.dv)
    elseif lm === :subcell
        return h.basis_v === nothing ?
            subcell_limiter_3d!(f, h.basis, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords) :
            subcell_limiter_3d!(f, h.basis, h.basis_v, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords)
    end
    return h.basis_v === nothing ?
        zhang_shu_limiter_3d!(f, h.basis, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords) :
        zhang_shu_limiter_3d!(f, h.basis, h.basis_v, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords)
end

function _hs_limiter!(h::_HS2, f)
    lm = _unwrap_val(_limiter_mode(h.o))
    obs = haskey(h.o, :obstacle) ? h.o.obstacle : nothing
    if obs === nothing
        if lm === :zhang_shu
            return h.basis_v === nothing ?
                zhang_shu_limiter_2d!(f, h.basis, h.n_active) :
                zhang_shu_limiter_2d!(f, h.basis, h.basis_v, h.n_active)
        elseif lm === :subcell
            return h.basis_v === nothing ?
                subcell_limiter_2d!(f, h.basis, h.n_active) :
                subcell_limiter_2d!(f, h.basis, h.basis_v, h.n_active)
        elseif lm === :moment_preserving
            return h.basis_v === nothing ?
                moment_preserving_limiter_2d!(f, h.basis, h.n_active; dv = h.grid.dv) :
                moment_preserving_limiter_2d!(f, h.basis, h.basis_v, h.n_active; dv = h.grid.dv)
        end
        return _hs_alt_limiter_2d!(h, f, lm)
    end
    m = Obstacles._get_obstacle_spatial_mask(h.fields, obs, h.grid, h.basis, h.o.work)
    if lm === :zhang_shu
        return h.basis_v === nothing ?
            zhang_shu_limiter_2d!(f, h.basis, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords) :
            zhang_shu_limiter_2d!(f, h.basis, h.basis_v, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords)
    end
    return _hs_alt_limiter_2d_masked!(h, f, m, lm)
end
function _hs_limiter!(h::_HS3, f)
    lm = _unwrap_val(_limiter_mode(h.o))
    obs = haskey(h.o, :obstacle) ? h.o.obstacle : nothing
    if obs === nothing
        if lm === :zhang_shu
            return h.basis_v === nothing ?
                zhang_shu_limiter_3d!(f, h.basis, h.n_active) :
                zhang_shu_limiter_3d!(f, h.basis, h.basis_v, h.n_active)
        elseif lm === :subcell
            return h.basis_v === nothing ?
                subcell_limiter_3d!(f, h.basis, h.n_active) :
                subcell_limiter_3d!(f, h.basis, h.basis_v, h.n_active)
        elseif lm === :moment_preserving
            return h.basis_v === nothing ?
                moment_preserving_limiter_3d!(f, h.basis, h.n_active; dv = h.grid.dv) :
                moment_preserving_limiter_3d!(f, h.basis, h.basis_v, h.n_active; dv = h.grid.dv)
        end
        return _hs_alt_limiter_3d!(h, f, lm)
    end
    m = Obstacles._get_obstacle_spatial_mask(h.fields, obs, h.grid, h.basis, h.o.work)
    if lm === :zhang_shu
        return h.basis_v === nothing ?
            zhang_shu_limiter_3d!(f, h.basis, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords) :
            zhang_shu_limiter_3d!(f, h.basis, h.basis_v, h.n_active, m.ext_mask, m.cell_type, h.pool.block_coords)
    end
    return _hs_alt_limiter_3d_masked!(h, f, m, lm)
end

function _hs_limit!(h, f)
    if h.o.use_limiter && _unwrap_val(_limiter_mode(h.o)) !== :none
        @optional_timeit h.o.timer "Positivity Limiter" _hs_limiter!(h, f)
    end
    return nothing
end

# --- the generic step -----------------------------------------------------------

# The same pool with `f` replaced by another register of the same type (no copy), so
# that moment and ghost kernels, which read `pool.f`, can be applied to stage registers.
@inline function _pool_with_f(pool::T, f) where {T}
    return T(ntuple(i -> fieldname(T, i) === :f ? f : getfield(pool, i), fieldcount(T))...)
end

@inline function _h_with_reg(h::_HybridStep, ::Val{R}) where {R}
    R === :f && return h
    return _HybridStep(
        _pool_with_f(h.pool, getfield(h.pool, R)),
        h.fields, h.basis, h.basis_v, h.grid, h.n_active, h.o, h.post, h.B_tot
    )
end
@inline _hs_with_reg(hs::Tuple, r::Val{R}) where {R} = R === :f ? hs : map(h -> _h_with_reg(h, r), hs)

# Re-evaluate E (Ohm's law, then the post-stage field mask) from the moments of the
# register `arr` with B frozen.  Used by Vlasov flows whose stages are not all held in
# `pool.f` (IMEX implicit stages, LTS shell registers).  Single-species steps only.
function _hs_refresh_E!(h::_HybridStep, moments!, arr)
    h2 = arr === h.pool.f ? h :
        _HybridStep(_pool_with_f(h.pool, arr), h.fields, h.basis, h.basis_v, h.grid, h.n_active, h.o, h.post, h.B_tot)
    @optional_timeit h.o.timer "Moment Reductions" moments!((h2,))
    @optional_timeit h.o.timer "Field Solver (Ohm's Law)" _hs_ohm!(h2)
    _hs_post!(h2)
    return nothing
end

struct _OwnMoments end
(::_OwnMoments)(hs) = _hs_moments!(first(hs))

# One Vlasov stage of Φ_A for every species: E from the moments of register `S` (aliased
# into `pool.f` for boundaries/moments when `S !== :f` and no MPI halo callback is bound
# to the original `pool.f`), then `D = c_base * B + c_src * S + c_dt * L(S)`.
function _hs_vlasov_stage!(
        hs, moments!, ::Val{D}, ::Val{S}, ::Val{B}, c_base, c_src, c_dt;
        reuse_moments::Bool = false
    ) where {D, S, B}
    h1 = first(hs)
    tok = _hs_halo_begin(h1)
    if !reuse_moments
        hs_src = (S !== :f && !_has_halo(h1) && hs isa Tuple) ? _hs_with_reg(hs, Val(S)) : hs
        iono = _ionosphere(h1.o)
        if iono !== nothing && iono.update_per_stage
            @optional_timeit h1.o.timer "Ionosphere Solve" update_ionosphere!(
                iono, h1.fields, h1.basis, h1.grid;
                B0x = h1.o.B0x, B0y = h1.o.B0y, B0z = h1.o.B0z,
                t = _step_time(h1.o), periodic = h1.o.periodic, work = h1.o.work
            )
        end
        foreach(_hs_boundaries!, hs_src)
        @optional_timeit h1.o.timer "Moment Reductions" moments!(hs_src)
    end
    @optional_timeit h1.o.timer "Field Solver (Ohm's Law)" _hs_ohm!(h1)
    _hs_halo_wait(h1, tok)
    _hs_post!(h1)
    _hs_sync_B_tot!(h1)
    @optional_timeit h1.o.timer "Vlasov DG RHS" for h in hs
        p = h.pool
        _hs_update!(h, getfield(p, D), getfield(p, S), getfield(p, B), c_base, c_src, c_dt)
    end
    return nothing
end

_hs_limit_all!(hs, ::Val{R}) where {R} = foreach(h -> _hs_limit!(h, getfield(h.pool, R)), hs)
_hs_copy_all!(hs, ::Val{Dst}, ::Val{Src}) where {Dst, Src} =
    foreach(h -> _copy_active!(getfield(h.pool, Dst), getfield(h.pool, Src), h.n_active), hs)

# Shu–Osher SSP-RK3.
# When no inter-rank halo callback binds `pool.f` (and `hs` is a stack tuple), run
# zero-copy across `(f, f0, rhs)`:
#   Stage 1: f0  = f + Δt L(f)                         (f_base = f untouched)
#   Stage 2: rhs = 3/4 f + 1/4 f0 + (Δt/4) L(f0)       (f_base = f untouched)
#   Stage 3: f   = 1/3 f + 2/3 rhs + (2Δt/3) L(rhs)    (pointwise overwrite of f_base)
# When an MPI halo callback is attached (which reads `pool.f`), keep the `pool.f`-staged path.
function _hs_vlasov_flow!(::Val{:ssprk3}, hs, moments!, Δt::FT; reuse_first_moments::Bool = false) where {FT}
    if !_has_halo(first(hs)) && hs isa Tuple
        _hs_vlasov_stage!(hs, moments!, Val(:f0), Val(:f), Val(:f), zero(FT), one(FT), Δt; reuse_moments = reuse_first_moments)
        _hs_limit_all!(hs, Val(:f0))
        _hs_vlasov_stage!(hs, moments!, Val(:rhs), Val(:f0), Val(:f), FT(0.75), FT(0.25), FT(0.25) * Δt)
        _hs_limit_all!(hs, Val(:rhs))
        _hs_vlasov_stage!(hs, moments!, Val(:f), Val(:rhs), Val(:f), FT(1 / 3), FT(2 / 3), FT(2 / 3) * Δt)
        _hs_limit_all!(hs, Val(:f))
        return nothing
    end
    _hs_copy_all!(hs, Val(:f0), Val(:f))
    _hs_vlasov_stage!(hs, moments!, Val(:f), Val(:f0), Val(:f0), one(FT), zero(FT), Δt; reuse_moments = reuse_first_moments)
    _hs_limit_all!(hs, Val(:f))
    _hs_vlasov_stage!(hs, moments!, Val(:rhs), Val(:f), Val(:f0), FT(0.75), FT(0.25), FT(0.25) * Δt)
    _hs_copy_all!(hs, Val(:f), Val(:rhs))
    _hs_limit_all!(hs, Val(:f))
    _hs_vlasov_stage!(hs, moments!, Val(:rhs), Val(:f), Val(:f0), FT(1 / 3), FT(2 / 3), FT(2 / 3) * Δt)
    _hs_copy_all!(hs, Val(:f), Val(:rhs))
    _hs_limit_all!(hs, Val(:f))
    return nothing
end

# Two-register SSP-RK2 (Heun): only `pool.f` and `pool.f0` are touched.
# Zero-copy `(f -> f0 -> f)` when no MPI halo callback binds `pool.f`.
function _hs_vlasov_flow!(::Val{:lowstorage_rk2}, hs, moments!, Δt::FT; reuse_first_moments::Bool = false) where {FT}
    if !_has_halo(first(hs)) && hs isa Tuple
        _hs_vlasov_stage!(hs, moments!, Val(:f0), Val(:f), Val(:f), zero(FT), one(FT), Δt; reuse_moments = reuse_first_moments)
        _hs_limit_all!(hs, Val(:f0))
        _hs_vlasov_stage!(hs, moments!, Val(:f), Val(:f0), Val(:f), FT(0.5), FT(0.5), FT(0.5) * Δt)
        _hs_limit_all!(hs, Val(:f))
        return nothing
    end
    _hs_copy_all!(hs, Val(:f0), Val(:f))
    _hs_vlasov_stage!(hs, moments!, Val(:f), Val(:f0), Val(:f0), one(FT), zero(FT), Δt; reuse_moments = reuse_first_moments)
    _hs_limit_all!(hs, Val(:f))
    _hs_vlasov_stage!(hs, moments!, Val(:f0), Val(:f), Val(:f0), FT(0.5), FT(0.5), FT(0.5) * Δt)
    _hs_limit_all!(hs, Val(:f0))
    _hs_copy_all!(hs, Val(:f), Val(:f0))
    return nothing
end

# 2nd-order projection-exponential ETD2RK Vlasov-BGK flow:
# explicit DG-Vlasov with self-consistent E at each stage, exact exponential BGK projection.
@noinline function _hs_vlasov_bgk_flow!(hs, moments!, dt::Real, op::BGKCollisionOperator; reuse_first_moments::Bool = false)
    h1 = first(hs)
    FT = eltype(h1.pool.f)
    Δt = FT(dt)
    z = op.nu * Float64(dt)

    _hs_copy_all!(hs, Val(:f0), Val(:f))
    _hs_vlasov_stage!(hs, moments!, Val(:rhs), Val(:f), Val(:f0), one(FT), zero(FT), Δt; reuse_moments = reuse_first_moments)
    @optional_timeit h1.o.timer "BGK Collisions" for h in hs
        bgk_etd2rk_stage1!(h.pool.f, h.pool.f0, h.pool.rhs, h.pool, h.basis, h.grid, h.n_active, z, op, h.o.work)
    end

    _hs_vlasov_stage!(hs, moments!, Val(:rhs), Val(:f), Val(:f), one(FT), zero(FT), Δt)
    @optional_timeit h1.o.timer "BGK Collisions" for h in hs
        bgk_etd2rk_stage2!(h.pool.f, h.pool.f0, h.pool.rhs, h.pool, h.basis, h.grid, h.n_active, z, op, h.o.work)
    end
    _hs_limit_all!(hs, Val(:f))
    return nothing
end

# Φ_P(τ): moments of the current f (the electron velocity uses n and u_i), then the
# dynamic electron pressure advance (:cgl double-adiabatic invariants or :pe scalar
# pressure with advection, compression, and Ohmic heating).
@noinline function _hs_pressure_half_step!(hs, moments!, τ)
    h1 = first(hs)
    foreach(_hs_boundaries!, hs)
    @optional_timeit h1.o.timer "Moment Reductions" moments!(hs)
    em = _unwrap_val(h1.o.electron_model)
    if em === :cgl
        @optional_timeit h1.o.timer "CGL Pressure" _hs_cgl!(h1, τ)
    elseif em === :pe
        @optional_timeit h1.o.timer "Electron Pressure" _hs_pe!(h1, τ)
    end
    return nothing
end

# Φ_B(τ): moments of the current f, then `m` subcycled Faraday/GLM substeps.  The
# subcycler leaves E consistent with the updated B.
function _hs_field_half_step!(hs, moments!, τ, m; reuse_moments::Bool = false)
    h1 = first(hs)
    if !reuse_moments
        iono = _ionosphere(h1.o)
        if iono !== nothing && iono.update_per_stage
            @optional_timeit h1.o.timer "Ionosphere Solve" update_ionosphere!(
                iono, h1.fields, h1.basis, h1.grid;
                B0x = h1.o.B0x, B0y = h1.o.B0y, B0z = h1.o.B0z,
                t = _step_time(h1.o), periodic = h1.o.periodic, work = h1.o.work
            )
        end
        foreach(_hs_boundaries!, hs)
        @optional_timeit h1.o.timer "Moment Reductions" moments!(hs)
    end
    @optional_timeit h1.o.timer "Faraday Subcycling" _hs_faraday!(h1, τ, m)
    return nothing
end

"""
    _strang_hybrid_step!(scheme, pool, fields, basis, grid, n_active, dt, o)
    _strang_hybrid_step!(scheme, hs, moments!, dt)

Advance the hybrid state by `dt` as `Φ_B(dt/2) ∘ Φ_A(dt) ∘ Φ_B(dt/2)`, where `Φ_A` is the
Vlasov flow with `B` frozen (`scheme = Val(:ssprk3)` or `Val(:lowstorage_rk2)`) and
`Φ_B` the subcycled Faraday/GLM flow with the ion moments frozen.  Second order in `dt`.
`o` is the named tuple of stepper options assembled by the public steppers.

The second form advances several ion species that share `fields`: `hs` holds one
`_HybridStep` per species (each with its own `qm` in its grid) and `moments!(hs)` fills the
composite moments.  All species take each Vlasov stage together with the same E.
"""
function _strang_hybrid_step!(scheme::Val, pool, fields, basis, grid, n_active::Integer, dt::Real, o)
    return _strang_hybrid_step!(scheme, (_hybrid_step(pool, fields, basis, grid, Int(n_active), o),), _OwnMoments(), dt)
end

function _strang_hybrid_step!(scheme::Val, hs, moments!, dt::Real)
    h1 = first(hs)
    validate_limiter_mode(_limiter_mode(h1.o))
    bgk = _bgk_op(h1.o)
    (scheme isa Val{:ssprk3} || bgk !== nothing) && foreach(h -> _require_rhs(h.pool), hs)
    n_half = max(1, cld(h1.o.n_sub, 2))
    τ = dt / 2

    # Dynamic electron pressure (:cgl or :pe) is a third sub-flow Φ_P. Composing it
    # symmetrically, Φ_P(dt/2) Φ_B(dt/2) Φ_A(dt) Φ_B(dt/2) Φ_P(dt/2), keeps the step
    # second order in time.
    em = _unwrap_val(h1.o.electron_model)
    dyn_pe = em === :cgl || em === :pe
    dyn_pe && _hs_pressure_half_step!(hs, moments!, τ)
    _hs_field_half_step!(hs, moments!, τ, n_half; reuse_moments = dyn_pe)
    if bgk === nothing || bgk.nu == 0.0
        if scheme isa Union{Val{:ssprk3}, Val{:lowstorage_rk2}}
            _hs_vlasov_flow!(scheme, hs, moments!, eltype(h1.pool.f)(dt); reuse_first_moments = true)
        else
            _hs_vlasov_flow!(scheme, hs, moments!, eltype(h1.pool.f)(dt))
        end
    else
        _hs_vlasov_bgk_flow!(hs, moments!, dt, bgk; reuse_first_moments = true)
    end
    _hs_field_half_step!(hs, moments!, τ, n_half)
    dyn_pe && _hs_pressure_half_step!(hs, moments!, τ)
    _sync_cpu_ka!(get_backend(h1.pool.f))
    return nothing
end

# ==============================================================================
# Quasineutral Electrostatic Vlasov(-BGK) Steppers (1D / 2D / 3D)
# ==============================================================================

@inline function _validate_quasineutral_params(
        electron_model::Union{Symbol, Val},
        electron_mass::Real,
        nu_en::Real,
        E0::NTuple{3, Real},
        un::NTuple{3, Real}
    )
    em = _unwrap_val(electron_model)
    em in (:isothermal, :adiabatic, :pe) || throw(
        ArgumentError(
            "quasineutral stepper supports electron_model in (:isothermal, :adiabatic, :pe); got :$em"
        )
    )
    nu_en_f, un_f = _validate_en_params(nu_en, electron_mass, un)
    nu_en_f > 0.0 || throw(ArgumentError("quasineutral stepper requires nu_en > 0 (got $nu_en)"))
    e0_f = (Float64(E0[1]), Float64(E0[2]), Float64(E0[3]))
    all(isfinite, e0_f) || throw(ArgumentError("E0 must be finite (got $E0)"))
    return nu_en_f, e0_f, un_f
end

function _quasineutral_step_impl!(pool, fields, basis, grid, n_active::Int, dt::Real, o)
    validate_limiter_mode(_limiter_mode(o))
    _require_rhs(pool)
    hs = (_hybrid_step(pool, fields, basis, grid, n_active, o),)
    moments! = _OwnMoments()
    h1 = first(hs)
    bgk = _bgk_op(o)
    if bgk === nothing || bgk.nu == 0.0
        _hs_vlasov_flow!(Val(:ssprk3), hs, moments!, eltype(pool.f)(dt))
    else
        _hs_vlasov_bgk_flow!(hs, moments!, dt, bgk)
    end
    tok = _hs_halo_begin(h1)
    foreach(_hs_boundaries!, hs)
    @optional_timeit h1.o.timer "Moment Reductions" moments!(hs)
    @optional_timeit h1.o.timer "Field Solver (Ohm's Law)" _hs_ohm!(h1)
    _hs_halo_wait(h1, tok)
    _hs_post!(h1)
    _sync_cpu_ka!(get_backend(pool.f))
    return nothing
end

function _quasineutral_step_1d_n!(
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        n_active::Int;
        dt::Real,
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Union{Symbol, Val} = :isothermal,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0),
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        collisions::Union{Nothing, BGKCollisionOperator} = nothing,
        n_floor::Real = 1.0e-4,
        use_limiter::Bool = true,
        limiter_mode::Union{Symbol, Val} = :zhang_shu,
        periodic::Bool = true,
        bc::Union{Nothing, BoundaryCondition1D} = nothing,
        qn_itmax::Int = 0,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        basis_v::Union{Nothing, GLLBasis} = nothing
    ) where {FTF, FT}
    nu_en_f, e0_f, un_f = _validate_quasineutral_params(electron_model, electron_mass, nu_en, E0, un)
    periodic || throw(ArgumentError("quasineutral_step! requires periodic = true"))
    bc === nothing || throw(ArgumentError("quasineutral_step! requires periodic boundaries with bc = nothing"))
    qn_itmax >= 0 || throw(ArgumentError("qn_itmax must be >= 0 (got $qn_itmax)"))
    if collisions === nothing
        o = (;
            quasineutral = true, Te, gamma_e, electron_model, electron_mass,
            nu_en = nu_en_f, E0 = e0_f, un = un_f, collisions = nothing,
            n_floor, use_limiter, limiter_mode, periodic, bc, timer, work, basis_v,
        )
        return _quasineutral_step_impl!(pool, fields, basis, grid, n_active, dt, o)
    else
        op = collisions::BGKCollisionOperator
        o = (;
            quasineutral = true, Te, gamma_e, electron_model, electron_mass,
            nu_en = nu_en_f, E0 = e0_f, un = un_f, collisions = op,
            n_floor, use_limiter, limiter_mode, periodic, bc, timer, work, basis_v,
        )
        return _quasineutral_step_impl!(pool, fields, basis, grid, n_active, dt, o)
    end
end

"""
    quasineutral_step!(pool, fields, basis, grid, mgr; dt, Te=0.0, gamma_e=5/3,
                       electron_model=:isothermal, electron_mass, nu_en,
                       E0=(0,0,0), un=(0,0,0), collisions=nothing, n_floor=1e-4,
                       use_limiter=true, limiter_mode=:zhang_shu, periodic=true,
                       bc=nothing, qn_itmax=0, timer=nothing, work=nothing)

Advance 1D3V ions and the electrostatic quasineutral potential field by one step `dt`
with frozen magnetic field and collisional electron Pedersen/Hall mobility
([`solve_quasineutral_1d!`](@ref)). When `collisions::BGKCollisionOperator` is supplied,
advances the stiff ion–neutral BGK operator with the second-order ETD2RK exponential scheme.
"""
@inline quasineutral_step!(
    pool::PhaseSpacePool1D3V, fields::HybridFields1D, basis::GLLBasis, grid::PhaseGrid1D3V,
    mgr::BlockManager; kwargs...
) = _quasineutral_step_1d_n!(pool, fields, basis, grid, mgr.n_active; kwargs...)

@inline quasineutral_step!(
    pool::PhaseSpacePool1D3V, fields::HybridFields1D, basis::GLLBasis, grid::PhaseGrid1D3V, dt::Real;
    kwargs...
) = _quasineutral_step_1d_n!(pool, fields, basis, grid, size(pool.f, 5); dt = dt, kwargs...)

function _quasineutral_step_2d_n!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        n_active::Int,
        solver::QuasineutralSolver2D;
        dt::Real,
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Union{Symbol, Val} = :isothermal,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0),
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        collisions::Union{Nothing, BGKCollisionOperator} = nothing,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        obstacle::Union{Nothing, AbstractObstacle} = nothing,
        bcs::Union{Nothing, DomainBoundaries2D} = nothing,
        halo_begin = nothing,
        halo_wait = nothing,
        use_limiter::Bool = true,
        limiter_mode::Union{Symbol, Val} = :zhang_shu,
        qn_itmax::Int = 0,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        basis_v::Union{Nothing, GLLBasis} = nothing
    ) where {FTF, FT}
    nu_en_f, e0_f, un_f = _validate_quasineutral_params(electron_model, electron_mass, nu_en, E0, un)
    periodic || throw(ArgumentError("quasineutral_step_2d! requires periodic = true"))
    bcs === nothing || throw(ArgumentError("quasineutral_step_2d! requires periodic boundaries with bcs = nothing"))
    obstacle === nothing || throw(ArgumentError("quasineutral_step_2d! does not support immersed obstacles"))
    qn_itmax >= 0 || throw(ArgumentError("qn_itmax must be >= 0 (got $qn_itmax)"))
    if collisions === nothing
        o = (;
            quasineutral = true, qn_solver = solver, Te, gamma_e, electron_model, electron_mass,
            nu_en = nu_en_f, E0 = e0_f, un = un_f, collisions = nothing,
            n_floor, use_limiter, limiter_mode, periodic, qn_itmax,
            B0x, B0y, B0z, obstacle, bcs, halo_begin, halo_wait, timer, work, basis_v,
        )
        return _quasineutral_step_impl!(pool, fields, basis, grid, n_active, dt, o)
    else
        op = collisions::BGKCollisionOperator
        o = (;
            quasineutral = true, qn_solver = solver, Te, gamma_e, electron_model, electron_mass,
            nu_en = nu_en_f, E0 = e0_f, un = un_f, collisions = op,
            n_floor, use_limiter, limiter_mode, periodic, qn_itmax,
            B0x, B0y, B0z, obstacle, bcs, halo_begin, halo_wait, timer, work, basis_v,
        )
        return _quasineutral_step_impl!(pool, fields, basis, grid, n_active, dt, o)
    end
end

"""
    quasineutral_step_2d!(pool, fields, basis, grid, mgr, solver::QuasineutralSolver2D;
                          dt, qn_itmax=0, ...)

Advance 2D3V ions and the electrostatic quasineutral potential field by one step `dt`
using [`solve_quasineutral_2d!`](@ref). Uses SSP-RK3 when `collisions === nothing` or
`collisions.nu == 0.0`, and second-order ETD2RK exponential integration when
`collisions::BGKCollisionOperator` has `nu > 0.0`. `qn_itmax = 0` uses the solver default
GMRES iteration limit (`>= 0` required).
"""
@inline quasineutral_step_2d!(
    pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V,
    mgr::BlockManager, solver::QuasineutralSolver2D; kwargs...
) = _quasineutral_step_2d_n!(pool, fields, basis, grid, mgr.n_active, solver; kwargs...)

@inline quasineutral_step_2d!(
    pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V,
    mgr::BlockManager; periodic::Bool = true, kwargs...
) = _quasineutral_step_2d_n!(
    pool, fields, basis, grid, mgr.n_active,
    QuasineutralSolver2D(fields, grid, basis; periodic = (periodic, periodic));
    periodic = periodic, kwargs...
)

@inline quasineutral_step_2d!(
    pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V, dt::Real;
    periodic::Bool = true, kwargs...
) = _quasineutral_step_2d_n!(
    pool, fields, basis, grid, size(pool.f, 6),
    QuasineutralSolver2D(fields, grid, basis; periodic = (periodic, periodic));
    dt = dt, periodic = periodic, kwargs...
)

function _quasineutral_step_3d_n!(
        pool::PhaseSpacePool3D3V,
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid3D3V{FT},
        n_active::Int,
        solver::QuasineutralSolver3D;
        dt::Real,
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Union{Symbol, Val} = :isothermal,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0),
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        collisions::Union{Nothing, BGKCollisionOperator} = nothing,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        obstacle::Union{Nothing, AbstractObstacle} = nothing,
        bcs::Union{Nothing, DomainBoundaries3D} = nothing,
        halo_begin = nothing,
        halo_wait = nothing,
        use_limiter::Bool = true,
        limiter_mode::Union{Symbol, Val} = :zhang_shu,
        qn_itmax::Int = 0,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        basis_v::Union{Nothing, GLLBasis} = nothing
    ) where {FTF, FT}
    nu_en_f, e0_f, un_f = _validate_quasineutral_params(electron_model, electron_mass, nu_en, E0, un)
    periodic || throw(ArgumentError("quasineutral_step_3d! requires periodic = true"))
    bcs === nothing || throw(ArgumentError("quasineutral_step_3d! requires periodic boundaries with bcs = nothing"))
    obstacle === nothing || throw(ArgumentError("quasineutral_step_3d! does not support immersed obstacles"))
    qn_itmax >= 0 || throw(ArgumentError("qn_itmax must be >= 0 (got $qn_itmax)"))
    if collisions === nothing
        o = (;
            quasineutral = true, qn_solver = solver, Te, gamma_e, electron_model, electron_mass,
            nu_en = nu_en_f, E0 = e0_f, un = un_f, collisions = nothing,
            n_floor, use_limiter, limiter_mode, periodic, qn_itmax,
            B0x, B0y, B0z, obstacle, bcs, halo_begin, halo_wait, timer, work, basis_v,
        )
        return _quasineutral_step_impl!(pool, fields, basis, grid, n_active, dt, o)
    else
        op = collisions::BGKCollisionOperator
        o = (;
            quasineutral = true, qn_solver = solver, Te, gamma_e, electron_model, electron_mass,
            nu_en = nu_en_f, E0 = e0_f, un = un_f, collisions = op,
            n_floor, use_limiter, limiter_mode, periodic, qn_itmax,
            B0x, B0y, B0z, obstacle, bcs, halo_begin, halo_wait, timer, work, basis_v,
        )
        return _quasineutral_step_impl!(pool, fields, basis, grid, n_active, dt, o)
    end
end

"""
    quasineutral_step_3d!(pool, fields, basis, grid, mgr, solver::QuasineutralSolver3D;
                          dt, qn_itmax=0, ...)

Advance 3D3V ions and the electrostatic quasineutral potential field by one step `dt`
using [`solve_quasineutral_3d!`](@ref). Uses SSP-RK3 when `collisions === nothing` or
`collisions.nu == 0.0`, and second-order ETD2RK exponential integration when
`collisions::BGKCollisionOperator` has `nu > 0.0`. `qn_itmax = 0` uses the solver default
GMRES iteration limit (`>= 0` required).
"""
@inline quasineutral_step_3d!(
    pool::PhaseSpacePool3D3V, fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V,
    mgr::BlockManager, solver::QuasineutralSolver3D; kwargs...
) = _quasineutral_step_3d_n!(pool, fields, basis, grid, mgr.n_active, solver; kwargs...)

@inline quasineutral_step_3d!(
    pool::PhaseSpacePool3D3V, fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V,
    mgr::BlockManager; periodic::Bool = true, kwargs...
) = _quasineutral_step_3d_n!(
    pool, fields, basis, grid, mgr.n_active,
    QuasineutralSolver3D(fields, grid, basis; periodic = (periodic, periodic, periodic));
    periodic = periodic, kwargs...
)

@inline quasineutral_step_3d!(
    pool::PhaseSpacePool3D3V, fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V, dt::Real;
    periodic::Bool = true, kwargs...
) = _quasineutral_step_3d_n!(
    pool, fields, basis, grid, size(pool.f, 7),
    QuasineutralSolver3D(fields, grid, basis; periodic = (periodic, periodic, periodic));
    dt = dt, periodic = periodic, kwargs...
)

end # module TimeIntegration
