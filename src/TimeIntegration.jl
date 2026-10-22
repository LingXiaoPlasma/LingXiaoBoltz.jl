module TimeIntegration

using KernelAbstractions
using ..BasisGLL
using ..Grids
using ..KernelsVlasov
using ..KernelsLimiter
using ..KernelsMoments
using ..FieldSolver
using ..Boundaries
using ..Grids2D
using ..KernelsVlasov2D
using ..KernelsMoments2D
using ..FieldSolver2D
using ..Grids3D
using ..KernelsVlasov3D
using ..KernelsMoments3D
using ..FieldSolver3D
using ..Obstacles
using ..Workspace: StepWorkspace, validate_electron_model
using ..ElectronClosure: advance_electron_pressure_cgl!

using TimerOutputs: TimerOutputs, TimerOutput, @timeit

macro optional_timeit(to, label, expr)
    return quote
        local _to = $(esc(to))
        if _to !== nothing
            TimerOutputs.@timeit _to $(esc(label)) $(esc(expr))
        else
            $(esc(expr))
        end
    end
end

export ssp_rk3_vlasov_step!, ssp_rk3_hybrid_step!, compute_vlasov_dt,
    ssp_rk2_lowstorage_vlasov_step!, ssp_rk2_lowstorage_hybrid_step!,
    ssp_rk2_lowstorage_poisson_step!,
    ssp_rk3_hybrid_step_2d!, ssp_rk2_lowstorage_hybrid_step_2d!,
    ssp_rk3_hybrid_step_3d!, ssp_rk2_lowstorage_hybrid_step_3d!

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
@inline function _copy_active!(dst, src, n_active)
    selectdim(dst, ndims(dst), 1:n_active) .= selectdim(src, ndims(src), 1:n_active)
    return nothing
end

@inline function _require_rhs(pool)
    length(pool.rhs) == 0 && throw(ArgumentError("SSP-RK3 needs `pool.rhs` as a third register; this pool was built with `low_storage = true` (use the low-storage RK2 stepper instead)"))
    return nothing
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
        halo_begin = nothing, halo_wait = nothing
    )
    if bcs !== nothing
        @optional_timeit timer "Boundary Conditions" apply_domain_boundaries_2d!(fields, pool, basis, grid, bcs, n_active)
    end
    if obstacle !== nothing
        @optional_timeit timer "Obstacle Masking" begin
            apply_obstacle_particles_2d!(pool, obstacle, grid, basis, n_active)
            apply_obstacle_fields_2d!(fields, obstacle, grid, basis)
        end
    end
    return nothing
end

@inline function _apply_bc_and_obstacles_3d!(
        fields, pool, basis, grid, n_active, bcs, obstacle, timer,
        halo_begin = nothing, halo_wait = nothing
    )
    if bcs !== nothing
        @optional_timeit timer "Boundary Conditions" apply_domain_boundaries_3d!(fields, pool, basis, grid, bcs, n_active)
    end
    if obstacle !== nothing
        @optional_timeit timer "Obstacle Masking" begin
            apply_obstacle_particles_3d!(pool, obstacle, grid, basis, n_active)
            apply_obstacle_fields_3d!(fields, obstacle, grid, basis)
        end
    end
    return nothing
end

"""
    PostStage2D / PostStage3D

Immutable (isbits) post-subcycle callbacks applying the immersed obstacle mask and the
outer field boundary conditions.  They replace the allocating closures previously created
inside every hybrid time step.
"""
struct PostStage2D{O, B, G, Ba}
    obstacle::O
    bcs::B
    grid::G
    basis::Ba
end

function (p::PostStage2D)(fields)
    if p.obstacle !== nothing
        apply_obstacle_fields_2d!(fields, p.obstacle, p.grid, p.basis)
    end
    if p.bcs !== nothing
        apply_domain_boundaries_2d_fields!(fields, p.bcs)
    end
    return nothing
end

struct PostStage3D{O, G, Ba}
    obstacle::O
    grid::G
    basis::Ba
end

function (p::PostStage3D)(fields)
    if p.obstacle !== nothing
        apply_obstacle_fields_3d!(fields, p.obstacle, p.grid, p.basis)
    end
    return nothing
end

"""
    compute_vlasov_dt(grid, fields, basis; c_cfl=0.3, p=3)

Compute the stable explicit time step for the 4D unsplit Vlasov solver.
Δt_V = [C_cfl / (2p + 1)] * [ v_max / Δx + ∑ (a_max,d / Δv_d) ]⁻¹
"""
function compute_vlasov_dt(grid::PhaseGrid1D3V{FT}, fields::HybridFields1D, basis::GLLBasis; c_cfl::Real = 0.3, p::Int = length(basis.ξ) - 1) where {FT}
    v_abs_max = max(abs(grid.vmin[1]), abs(grid.vmin[2]), abs(grid.vmin[3]))
    emax = max(maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez))
    bmax = max(abs(grid.Bx), maximum(abs, fields.By), maximum(abs, fields.Bz))
    a_max = grid.qm * (emax + v_abs_max * bmax)

    rate_x = v_abs_max * grid.dx_inv
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])

    denom = rate_x + rate_v
    if denom <= zero(FT)
        denom = rate_x + 1.0e-4
    end

    cfl_factor = FT(c_cfl / (2 * p + 1))
    return cfl_factor / denom
end

"""
    compute_vlasov_dt(grid::PhaseGrid2D3V, fields::HybridFields2D, basis::GLLBasis; c_cfl=0.3, p=length(basis.ξ) - 1, B0x=nothing, B0y=nothing, B0z=nothing)

Compute the stable explicit time step for the 5D (2D3V) unsplit Vlasov solver:
Δt_V = [C_cfl / (2p + 1)] * [ v_max (1/Δx + 1/Δy) + ∑ (a_max,d / Δv_d) ]⁻¹
"""
function compute_vlasov_dt(
        grid::PhaseGrid2D3V{FT},
        fields::HybridFields2D,
        basis::GLLBasis;
        c_cfl::Real = 0.3,
        p::Int = length(basis.ξ) - 1,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing
    ) where {FT}
    v_abs_max = max(abs(grid.vmin[1]), abs(grid.vmin[2]), abs(grid.vmin[3]))
    emax = max(maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez))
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

    rate_x = v_abs_max * (grid.dx_inv + grid.dy_inv)
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])

    denom = rate_x + rate_v
    if denom <= zero(FT)
        denom = rate_x + 1.0e-4
    end

    cfl_factor = FT(c_cfl / (2 * p + 1))
    return cfl_factor / denom
end

"""
    compute_vlasov_dt(grid::PhaseGrid3D3V, fields::HybridFields3D, basis::GLLBasis; c_cfl=0.3, p=length(basis.ξ) - 1, B0x=nothing, B0y=nothing, B0z=nothing)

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
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing
    ) where {FT}
    v_abs_max = max(abs(grid.vmin[1]), abs(grid.vmin[2]), abs(grid.vmin[3]))
    emax = max(maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez))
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
        denom = rate_x + 1.0e-4
    end

    cfl_factor = FT(c_cfl / (2 * p + 1))
    return cfl_factor / denom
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
        bc::Union{Nothing, BoundaryCondition1D} = nothing,
        timer::Union{Nothing, TimerOutput} = nothing,
        Te::Real = 0.0,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {A5, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)

    # Stage 1
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= pool.f0 .+ Δt .* pool.rhs
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter!(pool, basis, n_active)
    end

    # Stage 2
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= FT(0.75) .* pool.f0 .+ FT(0.25) .* (pool.f .+ Δt .* pool.rhs)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter!(pool, basis, n_active)
    end

    # Stage 3
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= FT(1 / 3) .* pool.f0 .+ FT(2 / 3) .* (pool.f .+ Δt .* pool.rhs)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter!(pool, basis, n_active)
    end

    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk3_hybrid_step!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, use_limiter=true, periodic=true, bc=nothing, timer=nothing)

Fully self-consistent hybrid-Vlasov time step coupling kinetic ions and fluid electromagnetic fields.
Uses SSP-RK3 with subcycled Faraday/Ohm solver.
"""
function ssp_rk3_hybrid_step!(
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        n_sub::Int = 5,
        Te::Real = 0.0,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
        use_limiter::Bool = true,
        periodic::Bool = true,
        bc::Union{Nothing, BoundaryCondition1D} = nothing,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    # Store initial step state for convex combinations
    copyto!(pool.f0, pool.f)
    if work === nothing
        By0 = copy(fields.By)
        Bz0 = copy(fields.Bz)
    else
        By0 = work.B_old[2]
        Bz0 = work.B_old[3]
        copyto!(By0, fields.By)
        copyto!(Bz0, fields.Bz)
    end

    # Stage 1:
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Moment Reductions" compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, work = work, electron_model = electron_model, electron_mass = electron_mass)
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= pool.f0 .+ Δt .* pool.rhs
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter!(pool, basis, n_active)
    end
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled!(fields, basis, grid.dx_inv, dt; n_sub = n_sub, Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, work = work, electron_model = electron_model, electron_mass = electron_mass)

    # Stage 2:
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Moment Reductions" compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, work = work, electron_model = electron_model, electron_mass = electron_mass)
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= FT(0.75) .* pool.f0 .+ FT(0.25) .* (pool.f .+ Δt .* pool.rhs)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter!(pool, basis, n_active)
    end
    fields.By .= FTF(0.75) .* By0 .+ FTF(0.25) .* fields.By
    fields.Bz .= FTF(0.75) .* Bz0 .+ FTF(0.25) .* fields.Bz
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled!(fields, basis, grid.dx_inv, dt * 0.25; n_sub = max(1, round(Int, n_sub / 4)), Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, work = work, electron_model = electron_model, electron_mass = electron_mass)

    # Stage 3:
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Moment Reductions" compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, work = work, electron_model = electron_model, electron_mass = electron_mass)
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= FT(1 / 3) .* pool.f0 .+ FT(2 / 3) .* (pool.f .+ Δt .* pool.rhs)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter!(pool, basis, n_active)
    end
    fields.By .= FTF(1 / 3) .* By0 .+ FTF(2 / 3) .* fields.By
    fields.Bz .= FTF(1 / 3) .* Bz0 .+ FTF(2 / 3) .* fields.Bz
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled!(fields, basis, grid.dx_inv, dt * (2 / 3); n_sub = max(1, round(Int, n_sub * 2 / 3)), Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, work = work, electron_model = electron_model, electron_mass = electron_mass)

    # Final moment update for diagnostics
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Moment Reductions" compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, work = work, electron_model = electron_model, electron_mass = electron_mass)

    if electron_model === :cgl
        advance_electron_pressure_cgl!(fields, basis, grid, dt; n_sub = n_sub, periodic = periodic)
    end

    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk2_lowstorage_vlasov_step!(pool, fields, basis, grid, mgr; dt, use_limiter=true, bc=nothing)

Low-storage 2-register SSP-RK2 time step for pure Vlasov advection (zero memory allocation for RHS).
Stage 1: f = f0 + dt * L(f0)
Stage 2: f0 = 0.5 * f0 + 0.5 * f + 0.5 * dt * L(f); copyto!(f, f0)
"""
function ssp_rk2_lowstorage_vlasov_step!(
        pool::PhaseSpacePool1D3V{A5},
        fields::HybridFields1D,
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        use_limiter::Bool = true,
        bc::Union{Nothing, BoundaryCondition1D} = nothing,
        timer::Union{Nothing, TimerOutput} = nothing,
        Te::Real = 0.0,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {A5, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)

    # Stage 1: read f0, write f
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter!(pool.f, basis, n_active)
    end

    # Stage 2: read f for stencils, read own nodes from f0, write f0
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(pool.f0, pool.f, pool.f0, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter!(pool.f0, basis, n_active)
    end

    # Copy updated solution back to pool.f
    copyto!(pool.f, pool.f0)

    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk2_lowstorage_hybrid_step!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, use_limiter=true, periodic=true, bc=nothing, timer=nothing)

Low-storage 2-register SSP-RK2 time step coupling kinetic ions and fluid electromagnetic fields.
Operates with strictly 2 memory registers (pool.f and pool.f0), reducing global device memory by 33%.
"""
function ssp_rk2_lowstorage_hybrid_step!(
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        mgr::BlockManager;
        dt::Real,
        n_sub::Int = 5,
        Te::Real = 0.0,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
        use_limiter::Bool = true,
        periodic::Bool = true,
        bc::Union{Nothing, BoundaryCondition1D} = nothing,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)
    if work === nothing
        By0 = copy(fields.By)
        Bz0 = copy(fields.Bz)
    else
        By0 = work.B_old[2]
        Bz0 = work.B_old[3]
        copyto!(By0, fields.By)
        copyto!(Bz0, fields.Bz)
    end

    # Stage 1:
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Moment Reductions" compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, work = work, electron_model = electron_model, electron_mass = electron_mass)

    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter!(pool.f, basis, n_active)
    end
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled!(fields, basis, grid.dx_inv, dt; n_sub = n_sub, Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, work = work, electron_model = electron_model, electron_mass = electron_mass)

    # Stage 2:
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Moment Reductions" compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, work = work, electron_model = electron_model, electron_mass = electron_mass)

    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(pool.f0, pool.f, pool.f0, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter!(pool.f0, basis, n_active)
    end

    # Convex combination for magnetic fields
    fields.By .= FTF(0.5) .* By0 .+ FTF(0.5) .* fields.By
    fields.Bz .= FTF(0.5) .* Bz0 .+ FTF(0.5) .* fields.Bz
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled!(fields, basis, grid.dx_inv, dt * 0.5; n_sub = max(1, round(Int, n_sub * 0.5)), Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, work = work, electron_model = electron_model, electron_mass = electron_mass)

    copyto!(pool.f, pool.f0)

    # Final moment update for diagnostics
    if bc !== nothing
        @optional_timeit timer "Boundary Conditions" apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    @optional_timeit timer "Moment Reductions" compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = Te, eta = eta, n_floor = n_floor, periodic = periodic, work = work, electron_model = electron_model, electron_mass = electron_mass)

    if electron_model === :cgl
        advance_electron_pressure_cgl!(fields, basis, grid, dt; n_sub = n_sub, periodic = periodic)
    end

    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk2_lowstorage_poisson_step!(pool, fields, basis, grid, mgr; dt, q=grid.qm, n0=1.0, use_limiter=true, timer=nothing, kwargs...)

Low-storage 2-register SSP-RK2 time step coupling kinetic particles and electrostatic Poisson electric field.
Operates with strictly 2 memory registers (`pool.f` and `pool.f0`).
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
        timer::Union{Nothing, TimerOutput} = nothing,
        Te::Real = 0.0,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        work::Union{Nothing, StepWorkspace} = nothing,
        kwargs...
    ) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)

    # Stage 1:
    @optional_timeit timer "Moment Reductions" compute_moments!(fields, pool, basis, grid, n_active)
    @optional_timeit timer "Poisson Solver" solve_poisson_1d!(fields.Ex, fields.n, grid.dx, basis; q = q, n0 = n0)

    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter!(pool.f, basis, n_active)
    end

    # Stage 2:
    @optional_timeit timer "Moment Reductions" compute_moments!(fields, pool, basis, grid, n_active)
    @optional_timeit timer "Poisson Solver" solve_poisson_1d!(fields.Ex, fields.n, grid.dx, basis; q = q, n0 = n0)

    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update!(pool.f0, pool.f, pool.f0, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter!(pool.f0, basis, n_active)
    end

    copyto!(pool.f, pool.f0)

    @optional_timeit timer "Moment Reductions" compute_moments!(fields, pool, basis, grid, n_active)
    @optional_timeit timer "Poisson Solver" solve_poisson_1d!(fields.Ex, fields.n, grid.dx, basis; q = q, n0 = n0)

    KernelAbstractions.synchronize(backend)
    return nothing
end


"""
    ssp_rk2_lowstorage_hybrid_step_2d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true)

Low-storage 2-register SSP-RK2 hybrid kinetic-fluid step in 2D3V phase space.
"""
function ssp_rk2_lowstorage_hybrid_step_2d!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        mgr::BlockManager;
        dt::Real,
        n_sub::Int = 5,
        Te::Real = 0.0,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        obstacle::Union{Nothing, SphericalObstacle} = nothing,
        bcs::Union{Nothing, DomainBoundaries2D} = nothing,
        halo_begin = nothing,
        halo_wait = nothing,
        use_limiter::Bool = true,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)
    if work === nothing
        Bx0 = copy(fields.Bx)
        By0 = copy(fields.By)
        Bz0 = copy(fields.Bz)
        psi0 = copy(fields.psi)
    else
        Bx0 = work.B_old[1]
        By0 = work.B_old[2]
        Bz0 = work.B_old[3]
        psi0 = work.B_old[4]
        copyto!(Bx0, fields.Bx)
        copyto!(By0, fields.By)
        copyto!(Bz0, fields.Bz)
        copyto!(psi0, fields.psi)
    end

    has_B0 = (B0x !== nothing) || (B0y !== nothing) || (B0z !== nothing)
    if has_B0
        if work === nothing
            Bx_tot = similar(fields.Bx)
            By_tot = similar(fields.By)
            Bz_tot = similar(fields.Bz)
        else
            Bx_tot, By_tot, Bz_tot = work.B_tot
        end
    else
        Bx_tot = fields.Bx
        By_tot = fields.By
        Bz_tot = fields.Bz
    end

    post_stage = PostStage2D(obstacle, bcs, grid, basis)

    # Stage 1:
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_2d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if has_B0
        _update_B_tot!(Bx_tot, By_tot, Bz_tot, fields, B0x, B0y, B0z)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_2d!(
        pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt, pool, fields, basis, grid, n_active;
        Bx = Bx_tot, By = By_tot, Bz = Bz_tot
    )
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_2d!(pool.f, basis, n_active)
    end
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled_2d!(
        fields, basis, grid, dt; n_sub = n_sub, Te = Te, eta = eta, n_floor = n_floor,
        periodic = periodic, B0x = B0x, B0y = B0y, B0z = B0z, post_stage_callback! = post_stage, work = work
    )

    # Stage 2:
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_2d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if has_B0
        _update_B_tot!(Bx_tot, By_tot, Bz_tot, fields, B0x, B0y, B0z)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_2d!(
        pool.f0, pool.f, pool.f0, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active;
        Bx = Bx_tot, By = By_tot, Bz = Bz_tot
    )
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_2d!(pool.f0, basis, n_active)
    end

    # Convex combination for fields
    @. fields.Bx = FTF(0.5) * Bx0 + FTF(0.5) * fields.Bx
    @. fields.By = FTF(0.5) * By0 + FTF(0.5) * fields.By
    @. fields.Bz = FTF(0.5) * Bz0 + FTF(0.5) * fields.Bz
    @. fields.psi = FTF(0.5) * psi0 + FTF(0.5) * fields.psi

    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled_2d!(
        fields, basis, grid, dt * 0.5; n_sub = max(1, round(Int, n_sub * 0.5)),
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, post_stage_callback! = post_stage, work = work,
        electron_model = electron_model, electron_mass = electron_mass
    )

    copyto!(pool.f, pool.f0)

    # Final moment update for diagnostics
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_2d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if electron_model === :cgl
        advance_electron_pressure_cgl!(
            fields, basis, grid, dt; n_sub = n_sub, periodic = periodic,
            B0x = B0x, B0y = B0y, B0z = B0z
        )
    end

    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk3_hybrid_step_2d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing, obstacle=nothing, bcs=nothing, use_limiter=true, timer=nothing)

3-stage Shu-Osher SSP-RK3 hybrid kinetic-fluid step in 2D3V phase space with support for
background magnetic field splitting, outer domain boundary conditions, and immersed obstacle electrodynamics.
"""
function ssp_rk3_hybrid_step_2d!(
        pool::PhaseSpacePool2D3V,
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        mgr::BlockManager;
        dt::Real,
        n_sub::Int = 5,
        Te::Real = 0.0,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        obstacle::Union{Nothing, SphericalObstacle} = nothing,
        bcs::Union{Nothing, DomainBoundaries2D} = nothing,
        halo_begin = nothing,
        halo_wait = nothing,
        use_limiter::Bool = true,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    _require_rhs(pool)
    copyto!(pool.f0, pool.f)
    if work === nothing
        Bx0 = copy(fields.Bx)
        By0 = copy(fields.By)
        Bz0 = copy(fields.Bz)
        psi0 = copy(fields.psi)
    else
        Bx0 = work.B_old[1]
        By0 = work.B_old[2]
        Bz0 = work.B_old[3]
        psi0 = work.B_old[4]
        copyto!(Bx0, fields.Bx)
        copyto!(By0, fields.By)
        copyto!(Bz0, fields.Bz)
        copyto!(psi0, fields.psi)
    end

    has_B0 = (B0x !== nothing) || (B0y !== nothing) || (B0z !== nothing)
    if has_B0
        if work === nothing
            Bx_tot = similar(fields.Bx)
            By_tot = similar(fields.By)
            Bz_tot = similar(fields.Bz)
        else
            Bx_tot, By_tot, Bz_tot = work.B_tot
        end
    else
        Bx_tot = fields.Bx
        By_tot = fields.By
        Bz_tot = fields.Bz
    end

    post_stage = PostStage2D(obstacle, bcs, grid, basis)

    # Stage 1: f^(1) = f^n + dt * L(f^n)
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_2d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if has_B0
        _update_B_tot!(Bx_tot, By_tot, Bz_tot, fields, B0x, B0y, B0z)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_2d!(
        pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt,
        pool, fields, basis, grid, n_active;
        Bx = Bx_tot, By = By_tot, Bz = Bz_tot
    )
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_2d!(pool.f, basis, n_active)
    end
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled_2d!(
        fields, basis, grid, dt;
        n_sub = n_sub, Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, post_stage_callback! = post_stage, work = work,
        electron_model = electron_model, electron_mass = electron_mass
    )

    # Stage 2: f^(2) = 3/4 f^n + 1/4 (f^(1) + dt * L(f^(1)))
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_2d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if has_B0
        _update_B_tot!(Bx_tot, By_tot, Bz_tot, fields, B0x, B0y, B0z)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_2d!(
        pool.rhs, pool.f, pool.f0, FT(0.75), FT(0.25), FT(0.25) * Δt,
        pool, fields, basis, grid, n_active;
        Bx = Bx_tot, By = By_tot, Bz = Bz_tot
    )
    _copy_active!(pool.f, pool.rhs, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_2d!(pool.f, basis, n_active)
    end
    @. fields.Bx = FTF(0.75) * Bx0 + FTF(0.25) * fields.Bx
    @. fields.By = FTF(0.75) * By0 + FTF(0.25) * fields.By
    @. fields.Bz = FTF(0.75) * Bz0 + FTF(0.25) * fields.Bz
    @. fields.psi = FTF(0.75) * psi0 + FTF(0.25) * fields.psi
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled_2d!(
        fields, basis, grid, dt * 0.25;
        n_sub = max(1, round(Int, n_sub * 0.25)),
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, post_stage_callback! = post_stage, work = work,
        electron_model = electron_model, electron_mass = electron_mass
    )

    # Stage 3: f^(n+1) = 1/3 f^n + 2/3 (f^(2) + dt * L(f^(2)))
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_2d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if has_B0
        _update_B_tot!(Bx_tot, By_tot, Bz_tot, fields, B0x, B0y, B0z)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_2d!(
        pool.rhs, pool.f, pool.f0, FT(1 / 3), FT(2 / 3), FT(2 / 3) * Δt,
        pool, fields, basis, grid, n_active;
        Bx = Bx_tot, By = By_tot, Bz = Bz_tot
    )
    _copy_active!(pool.f, pool.rhs, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_2d!(pool.f, basis, n_active)
    end
    @. fields.Bx = FTF(1 / 3) * Bx0 + FTF(2 / 3) * fields.Bx
    @. fields.By = FTF(1 / 3) * By0 + FTF(2 / 3) * fields.By
    @. fields.Bz = FTF(1 / 3) * Bz0 + FTF(2 / 3) * fields.Bz
    @. fields.psi = FTF(1 / 3) * psi0 + FTF(2 / 3) * fields.psi
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled_2d!(
        fields, basis, grid, dt * (2 / 3);
        n_sub = max(1, round(Int, n_sub * (2 / 3))),
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, post_stage_callback! = post_stage, work = work,
        electron_model = electron_model, electron_mass = electron_mass
    )

    # Final moment update for diagnostics
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_2d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if electron_model === :cgl
        advance_electron_pressure_cgl!(
            fields, basis, grid, dt; n_sub = n_sub, periodic = periodic,
            B0x = B0x, B0y = B0y, B0z = B0z
        )
    end

    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk2_lowstorage_hybrid_step_2d!(pool, fields, basis, grid, dt; kwargs...)

Convenience overload automatically wrapping active elements into a BlockManager.
"""
ssp_rk2_lowstorage_hybrid_step_2d!(pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V, dt::Real; kwargs...) =
    ssp_rk2_lowstorage_hybrid_step_2d!(pool, fields, basis, grid, BlockManager(size(pool.f, 6), size(pool.f, 6), Int32[]); dt = dt, kwargs...)

"""
    ssp_rk3_hybrid_step_2d!(pool, fields, basis, grid, dt; kwargs...)

Convenience overload automatically wrapping active elements into a BlockManager.
"""
ssp_rk3_hybrid_step_2d!(pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V, dt::Real; kwargs...) =
    ssp_rk3_hybrid_step_2d!(pool, fields, basis, grid, BlockManager(size(pool.f, 6), size(pool.f, 6), Int32[]); dt = dt, kwargs...)

"""
    ssp_rk3_hybrid_step_3d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing, obstacle=nothing, bcs=nothing, use_limiter=true)

3-stage Shu-Osher SSP-RK3 hybrid kinetic-fluid step in 3D3V phase space.
Couples 6D kinetic ions, 3D SBP-SAT Dedner GLM Maxwell-Faraday field solver, generalized Ohm's law,
background magnetic field splitting, outer domain boundary conditions, and immersed obstacle electrodynamics.
"""
function ssp_rk3_hybrid_step_3d!(
        pool::PhaseSpacePool3D3V,
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid3D3V{FT},
        mgr::BlockManager;
        dt::Real,
        n_sub::Int = 5,
        Te::Real = 0.0,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        obstacle::Union{Nothing, SphericalObstacle} = nothing,
        bcs::Union{Nothing, DomainBoundaries3D} = nothing,
        halo_begin = nothing,
        halo_wait = nothing,
        use_limiter::Bool = true,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    _require_rhs(pool)
    copyto!(pool.f0, pool.f)
    if work === nothing
        Bx0 = copy(fields.Bx)
        By0 = copy(fields.By)
        Bz0 = copy(fields.Bz)
        psi0 = copy(fields.psi)
    else
        Bx0 = work.B_old[1]
        By0 = work.B_old[2]
        Bz0 = work.B_old[3]
        psi0 = work.B_old[4]
        copyto!(Bx0, fields.Bx)
        copyto!(By0, fields.By)
        copyto!(Bz0, fields.Bz)
        copyto!(psi0, fields.psi)
    end

    has_B0 = (B0x !== nothing) || (B0y !== nothing) || (B0z !== nothing)
    if has_B0
        if work === nothing
            Bx_tot = similar(fields.Bx)
            By_tot = similar(fields.By)
            Bz_tot = similar(fields.Bz)
        else
            Bx_tot, By_tot, Bz_tot = work.B_tot
        end
    else
        Bx_tot = fields.Bx
        By_tot = fields.By
        Bz_tot = fields.Bz
    end

    post_stage = PostStage3D(obstacle, grid, basis)

    # Stage 1: f^(1) = f^n + dt * L(f^n)
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_3d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_3d!(
        fields, basis, grid.dx_inv, grid.dy_inv, grid.dz_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if has_B0
        _update_B_tot!(Bx_tot, By_tot, Bz_tot, fields, B0x, B0y, B0z)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_3d!(
        pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt,
        pool, fields, basis, grid, n_active;
        Bx = Bx_tot, By = By_tot, Bz = Bz_tot
    )
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_3d!(pool.f, basis, n_active)
    end
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled_3d!(
        fields, basis, grid, dt;
        n_sub = n_sub, Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, post_stage_callback! = post_stage, work = work,
        electron_model = electron_model, electron_mass = electron_mass
    )

    # Stage 2: f^(2) = 3/4 f^n + 1/4 (f^(1) + dt * L(f^(1)))
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_3d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_3d!(
        fields, basis, grid.dx_inv, grid.dy_inv, grid.dz_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if has_B0
        _update_B_tot!(Bx_tot, By_tot, Bz_tot, fields, B0x, B0y, B0z)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_3d!(
        pool.rhs, pool.f, pool.f0, FT(0.75), FT(0.25), FT(0.25) * Δt,
        pool, fields, basis, grid, n_active;
        Bx = Bx_tot, By = By_tot, Bz = Bz_tot
    )
    _copy_active!(pool.f, pool.rhs, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_3d!(pool.f, basis, n_active)
    end
    @. fields.Bx = FTF(0.75) * Bx0 + FTF(0.25) * fields.Bx
    @. fields.By = FTF(0.75) * By0 + FTF(0.25) * fields.By
    @. fields.Bz = FTF(0.75) * Bz0 + FTF(0.25) * fields.Bz
    @. fields.psi = FTF(0.75) * psi0 + FTF(0.25) * fields.psi
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled_3d!(
        fields, basis, grid, dt * 0.25;
        n_sub = max(1, round(Int, n_sub * 0.25)),
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, post_stage_callback! = post_stage, work = work,
        electron_model = electron_model, electron_mass = electron_mass
    )

    # Stage 3: f^(n+1) = 1/3 f^n + 2/3 (f^(2) + dt * L(f^(2)))
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_3d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_3d!(
        fields, basis, grid.dx_inv, grid.dy_inv, grid.dz_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if has_B0
        _update_B_tot!(Bx_tot, By_tot, Bz_tot, fields, B0x, B0y, B0z)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_3d!(
        pool.rhs, pool.f, pool.f0, FT(1 / 3), FT(2 / 3), FT(2 / 3) * Δt,
        pool, fields, basis, grid, n_active;
        Bx = Bx_tot, By = By_tot, Bz = Bz_tot
    )
    _copy_active!(pool.f, pool.rhs, n_active)
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_3d!(pool.f, basis, n_active)
    end
    @. fields.Bx = FTF(1 / 3) * Bx0 + FTF(2 / 3) * fields.Bx
    @. fields.By = FTF(1 / 3) * By0 + FTF(2 / 3) * fields.By
    @. fields.Bz = FTF(1 / 3) * Bz0 + FTF(2 / 3) * fields.Bz
    @. fields.psi = FTF(1 / 3) * psi0 + FTF(2 / 3) * fields.psi
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled_3d!(
        fields, basis, grid, dt * (2 / 3);
        n_sub = max(1, round(Int, n_sub * (2 / 3))),
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, post_stage_callback! = post_stage, work = work,
        electron_model = electron_model, electron_mass = electron_mass
    )

    # Final boundary + obstacle + moment update for diagnostics
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_3d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_3d!(
        fields, basis, grid.dx_inv, grid.dy_inv, grid.dz_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if electron_model === :cgl
        advance_electron_pressure_cgl!(
            fields, basis, grid, dt; n_sub = n_sub, periodic = periodic,
            B0x = B0x, B0y = B0y, B0z = B0z
        )
    end

    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk2_lowstorage_hybrid_step_3d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing, obstacle=nothing, bcs=nothing, use_limiter=true, timer=nothing)

Low-storage 2-register SSP-RK2 hybrid kinetic-fluid step in 3D3V phase space.
Operates with strictly 2 memory registers (`pool.f` and `pool.f0`), saving 33% phase-space device memory.
"""
function ssp_rk2_lowstorage_hybrid_step_3d!(
        pool::PhaseSpacePool3D3V,
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid3D3V{FT},
        mgr::BlockManager;
        dt::Real,
        n_sub::Int = 5,
        Te::Real = 0.0,
        electron_model::Symbol = :isothermal,
        electron_mass::Real = 0.0,
        eta::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        obstacle::Union{Nothing, SphericalObstacle} = nothing,
        bcs::Union{Nothing, DomainBoundaries3D} = nothing,
        halo_begin = nothing,
        halo_wait = nothing,
        use_limiter::Bool = true,
        timer::Union{Nothing, TimerOutput} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)
    if work === nothing
        Bx0 = copy(fields.Bx)
        By0 = copy(fields.By)
        Bz0 = copy(fields.Bz)
        psi0 = copy(fields.psi)
    else
        Bx0 = work.B_old[1]
        By0 = work.B_old[2]
        Bz0 = work.B_old[3]
        psi0 = work.B_old[4]
        copyto!(Bx0, fields.Bx)
        copyto!(By0, fields.By)
        copyto!(Bz0, fields.Bz)
        copyto!(psi0, fields.psi)
    end

    has_B0 = (B0x !== nothing) || (B0y !== nothing) || (B0z !== nothing)
    if has_B0
        if work === nothing
            Bx_tot = similar(fields.Bx)
            By_tot = similar(fields.By)
            Bz_tot = similar(fields.Bz)
        else
            Bx_tot, By_tot, Bz_tot = work.B_tot
        end
    else
        Bx_tot = fields.Bx
        By_tot = fields.By
        Bz_tot = fields.Bz
    end

    post_stage = PostStage3D(obstacle, grid, basis)

    # Stage 1:
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_3d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_3d!(
        fields, basis, grid.dx_inv, grid.dy_inv, grid.dz_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if has_B0
        _update_B_tot!(Bx_tot, By_tot, Bz_tot, fields, B0x, B0y, B0z)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_3d!(
        pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt,
        pool, fields, basis, grid, n_active;
        Bx = Bx_tot, By = By_tot, Bz = Bz_tot
    )
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_3d!(pool.f, basis, n_active)
    end
    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled_3d!(
        fields, basis, grid, dt;
        n_sub = n_sub, Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, post_stage_callback! = post_stage, work = work,
        electron_model = electron_model, electron_mass = electron_mass
    )

    # Stage 2:
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_3d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_3d!(
        fields, basis, grid.dx_inv, grid.dy_inv, grid.dz_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if has_B0
        _update_B_tot!(Bx_tot, By_tot, Bz_tot, fields, B0x, B0y, B0z)
    end
    @optional_timeit timer "Vlasov DG RHS" vlasov_dg_stage_update_3d!(
        pool.f0, pool.f, pool.f0, FT(0.5), FT(0.5), FT(0.5) * Δt,
        pool, fields, basis, grid, n_active;
        Bx = Bx_tot, By = By_tot, Bz = Bz_tot
    )
    if use_limiter
        @optional_timeit timer "Positivity Limiter" zhang_shu_limiter_3d!(pool.f0, basis, n_active)
    end

    # Convex combination for fields
    @. fields.Bx = FTF(0.5) * Bx0 + FTF(0.5) * fields.Bx
    @. fields.By = FTF(0.5) * By0 + FTF(0.5) * fields.By
    @. fields.Bz = FTF(0.5) * Bz0 + FTF(0.5) * fields.Bz
    @. fields.psi = FTF(0.5) * psi0 + FTF(0.5) * fields.psi

    @optional_timeit timer "Faraday Subcycling" solve_fields_subcycled_3d!(
        fields, basis, grid, dt * 0.5;
        n_sub = max(1, round(Int, n_sub * 0.5)),
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, post_stage_callback! = post_stage, work = work,
        electron_model = electron_model, electron_mass = electron_mass
    )

    copyto!(pool.f, pool.f0)

    # Final moment update for diagnostics
    tok = _apply_halo!(halo_begin)
    _apply_bc_and_obstacles_3d!(fields, pool, basis, grid, n_active, bcs, obstacle, timer)
    @optional_timeit timer "Moment Reductions" compute_moments_3d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    @optional_timeit timer "Field Solver (Ohm's Law)" compute_ohm_electric_field_3d!(
        fields, basis, grid.dx_inv, grid.dy_inv, grid.dz_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = periodic,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = electron_model, electron_mass = electron_mass
    )
    @optional_timeit timer "Halo Wait" _apply_halo!(halo_wait, tok)
    post_stage(fields)
    if electron_model === :cgl
        advance_electron_pressure_cgl!(
            fields, basis, grid, dt; n_sub = n_sub, periodic = periodic,
            B0x = B0x, B0y = B0y, B0z = B0z
        )
    end

    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk2_lowstorage_hybrid_step_3d!(pool, fields, basis, grid, dt; kwargs...)

Convenience overload automatically wrapping active elements into a BlockManager.
"""
ssp_rk2_lowstorage_hybrid_step_3d!(pool::PhaseSpacePool3D3V, fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V, dt::Real; kwargs...) =
    ssp_rk2_lowstorage_hybrid_step_3d!(pool, fields, basis, grid, BlockManager(size(pool.f, 7), size(pool.f, 7), Int32[]); dt = dt, kwargs...)

"""
    ssp_rk3_hybrid_step_3d!(pool, fields, basis, grid, dt; kwargs...)

Convenience overload automatically wrapping active elements into a BlockManager.
"""
ssp_rk3_hybrid_step_3d!(pool::PhaseSpacePool3D3V, fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V, dt::Real; kwargs...) =
    ssp_rk3_hybrid_step_3d!(pool, fields, basis, grid, BlockManager(size(pool.f, 7), size(pool.f, 7), Int32[]); dt = dt, kwargs...)

end # module TimeIntegration
