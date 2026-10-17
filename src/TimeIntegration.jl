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

export ssp_rk3_vlasov_step!, ssp_rk3_hybrid_step!, compute_vlasov_dt,
       ssp_rk2_lowstorage_vlasov_step!, ssp_rk2_lowstorage_hybrid_step!,
       ssp_rk3_hybrid_step_2d!, ssp_rk2_lowstorage_hybrid_step_2d!


"""
    compute_vlasov_dt(grid, fields, basis; c_cfl=0.3, p=3)

Compute the stable explicit time step for the 4D unsplit Vlasov solver.
Δt_V = [C_cfl / (2p + 1)] * [ v_max / Δx + ∑ (a_max,d / Δv_d) ]⁻¹
"""
function compute_vlasov_dt(grid::PhaseGrid1D3V{FT}, fields::HybridFields1D, basis::GLLBasis4{FT}; c_cfl::Real=0.3, p::Int=3) where {FT}
    v_abs_max = max(
        max(abs(grid.vmin[1]), abs(grid.vmin[1] + grid.dv[1] * 100)),
        max(abs(grid.vmin[2]), abs(grid.vmin[2] + grid.dv[2] * 100)),
        max(abs(grid.vmin[3]), abs(grid.vmin[3] + grid.dv[3] * 100))
    )
    emax = max(maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez))
    bmax = max(abs(grid.Bx), maximum(abs, fields.By), maximum(abs, fields.Bz))
    a_max = grid.qm * (emax + 2 * v_abs_max * bmax)

    rate_x = v_abs_max * grid.dx_inv
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])

    denom = rate_x + rate_v
    if denom <= zero(FT)
        denom = rate_x + 1e-4
    end

    cfl_factor = FT(c_cfl / (2 * p + 1))
    return cfl_factor / denom
end

"""
    compute_vlasov_dt(grid::PhaseGrid2D3V, fields::HybridFields2D, basis::GLLBasis4; c_cfl=0.3, p=3)

Compute the stable explicit time step for the 5D (2D3V) unsplit Vlasov solver:
Δt_V = [C_cfl / (2p + 1)] * [ v_max (1/Δx + 1/Δy) + ∑ (a_max,d / Δv_d) ]⁻¹
"""
function compute_vlasov_dt(grid::PhaseGrid2D3V{FT}, fields::HybridFields2D, basis::GLLBasis4{FT}; c_cfl::Real=0.3, p::Int=3) where {FT}
    v_abs_max = max(
        max(abs(grid.vmin[1]), abs(grid.vmin[1] + grid.dv[1] * 100)),
        max(abs(grid.vmin[2]), abs(grid.vmin[2] + grid.dv[2] * 100)),
        max(abs(grid.vmin[3]), abs(grid.vmin[3] + grid.dv[3] * 100))
    )
    emax = max(maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez))
    bmax = max(maximum(abs, fields.Bx), maximum(abs, fields.By), maximum(abs, fields.Bz))
    a_max = grid.qm * (emax + 2 * v_abs_max * bmax)

    rate_x = v_abs_max * (grid.dx_inv + grid.dy_inv)
    rate_v = a_max * (grid.dv_inv[1] + grid.dv_inv[2] + grid.dv_inv[3])

    denom = rate_x + rate_v
    if denom <= zero(FT)
        denom = rate_x + 1e-4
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
    basis::GLLBasis4{FT},
    grid::PhaseGrid1D3V{FT},
    mgr::BlockManager;
    dt::Real,
    use_limiter::Bool = true,
    bc::Union{Nothing, BoundaryCondition1D} = nothing
) where {A5, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)

    # Stage 1
    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= pool.f0 .+ Δt .* pool.rhs
    if use_limiter
        zhang_shu_limiter!(pool, basis, n_active)
    end

    # Stage 2
    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= FT(0.75) .* pool.f0 .+ FT(0.25) .* (pool.f .+ Δt .* pool.rhs)
    if use_limiter
        zhang_shu_limiter!(pool, basis, n_active)
    end

    # Stage 3
    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= FT(1 / 3) .* pool.f0 .+ FT(2 / 3) .* (pool.f .+ Δt .* pool.rhs)
    if use_limiter
        zhang_shu_limiter!(pool, basis, n_active)
    end

    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk3_hybrid_step!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, use_limiter=true, periodic=true, bc=nothing)

Fully self-consistent hybrid-Vlasov time step coupling kinetic ions and fluid electromagnetic fields.
Uses SSP-RK3 with subcycled Faraday/Ohm solver.
"""
function ssp_rk3_hybrid_step!(
    pool::PhaseSpacePool1D3V,
    fields::HybridFields1D{FTF},
    basis::GLLBasis4{FT},
    grid::PhaseGrid1D3V{FT},
    mgr::BlockManager;
    dt::Real,
    n_sub::Int = 5,
    Te::Real = 0.0,
    eta::Real = 0.0,
    n_floor::Real = 1e-4,
    use_limiter::Bool = true,
    periodic::Bool = true,
    bc::Union{Nothing, BoundaryCondition1D} = nothing
) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    # Store initial step state for convex combinations
    copyto!(pool.f0, pool.f)
    By0 = copy(fields.By)
    Bz0 = copy(fields.Bz)

    # Stage 1:
    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    compute_moments!(fields, pool, basis, grid, n_active; n_floor=n_floor)
    compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te=Te, eta=eta, n_floor=n_floor, periodic=periodic)
    vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= pool.f0 .+ Δt .* pool.rhs
    if use_limiter
        zhang_shu_limiter!(pool, basis, n_active)
    end
    solve_fields_subcycled!(fields, basis, grid.dx_inv, dt; n_sub=n_sub, Te=Te, eta=eta, n_floor=n_floor, periodic=periodic)

    # Stage 2:
    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    compute_moments!(fields, pool, basis, grid, n_active; n_floor=n_floor)
    compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te=Te, eta=eta, n_floor=n_floor, periodic=periodic)
    vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= FT(0.75) .* pool.f0 .+ FT(0.25) .* (pool.f .+ Δt .* pool.rhs)
    if use_limiter
        zhang_shu_limiter!(pool, basis, n_active)
    end
    fields.By .= FTF(0.75) .* By0 .+ FTF(0.25) .* fields.By
    fields.Bz .= FTF(0.75) .* Bz0 .+ FTF(0.25) .* fields.Bz
    solve_fields_subcycled!(fields, basis, grid.dx_inv, dt * 0.25; n_sub=max(1, round(Int, n_sub/4)), Te=Te, eta=eta, n_floor=n_floor, periodic=periodic)

    # Stage 3:
    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    compute_moments!(fields, pool, basis, grid, n_active; n_floor=n_floor)
    compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te=Te, eta=eta, n_floor=n_floor, periodic=periodic)
    vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= FT(1 / 3) .* pool.f0 .+ FT(2 / 3) .* (pool.f .+ Δt .* pool.rhs)
    if use_limiter
        zhang_shu_limiter!(pool, basis, n_active)
    end
    fields.By .= FTF(1 / 3) .* By0 .+ FTF(2 / 3) .* fields.By
    fields.Bz .= FTF(1 / 3) .* Bz0 .+ FTF(2 / 3) .* fields.Bz
    solve_fields_subcycled!(fields, basis, grid.dx_inv, dt * (2 / 3); n_sub=max(1, round(Int, n_sub*2/3)), Te=Te, eta=eta, n_floor=n_floor, periodic=periodic)

    # Final moment update for diagnostics
    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    compute_moments!(fields, pool, basis, grid, n_active; n_floor=n_floor)
    compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te=Te, eta=eta, n_floor=n_floor, periodic=periodic)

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
    basis::GLLBasis4{FT},
    grid::PhaseGrid1D3V{FT},
    mgr::BlockManager;
    dt::Real,
    use_limiter::Bool = true,
    bc::Union{Nothing, BoundaryCondition1D} = nothing
) where {A5, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)

    # Stage 1: read f0, write f
    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    vlasov_dg_stage_update!(pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        zhang_shu_limiter!(pool.f, basis, n_active)
    end

    # Stage 2: read f for stencils, read own nodes from f0, write f0
    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    vlasov_dg_stage_update!(pool.f0, pool.f, pool.f0, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        zhang_shu_limiter!(pool.f0, basis, n_active)
    end

    # Copy updated solution back to pool.f
    copyto!(pool.f, pool.f0)

    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk2_lowstorage_hybrid_step!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, use_limiter=true, periodic=true, bc=nothing)

Low-storage 2-register SSP-RK2 time step coupling kinetic ions and fluid electromagnetic fields.
Operates with strictly 2 memory registers (pool.f and pool.f0), reducing global device memory by 33%.
"""
function ssp_rk2_lowstorage_hybrid_step!(
    pool::PhaseSpacePool1D3V,
    fields::HybridFields1D{FTF},
    basis::GLLBasis4{FT},
    grid::PhaseGrid1D3V{FT},
    mgr::BlockManager;
    dt::Real,
    n_sub::Int = 5,
    Te::Real = 0.0,
    eta::Real = 0.0,
    n_floor::Real = 1e-4,
    use_limiter::Bool = true,
    periodic::Bool = true,
    bc::Union{Nothing, BoundaryCondition1D} = nothing
) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)
    By0 = copy(fields.By)
    Bz0 = copy(fields.Bz)

    # Stage 1:
    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)

    vlasov_dg_stage_update!(pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        zhang_shu_limiter!(pool.f, basis, n_active)
    end
    solve_fields_subcycled!(fields, basis, grid.dx_inv, dt; n_sub = n_sub, Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)

    # Stage 2:
    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)

    vlasov_dg_stage_update!(pool.f0, pool.f, pool.f0, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active)
    if use_limiter
        zhang_shu_limiter!(pool.f0, basis, n_active)
    end

    # Convex combination for magnetic fields
    fields.By .= FTF(0.5) .* By0 .+ FTF(0.5) .* fields.By
    fields.Bz .= FTF(0.5) .* Bz0 .+ FTF(0.5) .* fields.Bz
    solve_fields_subcycled!(fields, basis, grid.dx_inv, dt * 0.5; n_sub = max(1, round(Int, n_sub * 0.5)), Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)

    copyto!(pool.f, pool.f0)

    # Final moment update for diagnostics
    if bc !== nothing
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
    end
    compute_moments!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)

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
    basis::GLLBasis4{FT},
    grid::PhaseGrid2D3V{FT},
    mgr::BlockManager;
    dt::Real,
    n_sub::Int = 5,
    Te::Real = 0.0,
    eta::Real = 0.0,
    n_floor::Real = 1e-4,
    periodic::Bool = true
) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)
    Bx0 = copy(fields.Bx)
    By0 = copy(fields.By)
    Bz0 = copy(fields.Bz)
    psi0 = copy(fields.psi)

    # Stage 1:
    compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv;
                                  Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)
    vlasov_dg_stage_update_2d!(pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt, pool, fields, basis, grid, n_active)
    solve_fields_subcycled_2d!(fields, basis, grid, dt; n_sub = n_sub, Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)

    # Stage 2:
    compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv;
                                  Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)
    vlasov_dg_stage_update_2d!(pool.f0, pool.f, pool.f0, FT(0.5), FT(0.5), FT(0.5) * Δt, pool, fields, basis, grid, n_active)

    # Convex combination for fields
    @. fields.Bx  = FTF(0.5) * Bx0  + FTF(0.5) * fields.Bx
    @. fields.By  = FTF(0.5) * By0  + FTF(0.5) * fields.By
    @. fields.Bz  = FTF(0.5) * Bz0  + FTF(0.5) * fields.Bz
    @. fields.psi = FTF(0.5) * psi0 + FTF(0.5) * fields.psi

    solve_fields_subcycled_2d!(fields, basis, grid, dt * 0.5; n_sub = max(1, round(Int, n_sub * 0.5)),
                               Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)

    copyto!(pool.f, pool.f0)

    # Final moment update for diagnostics
    compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv;
                                  Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)

    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk3_hybrid_step_2d!(pool, fields, basis, grid, mgr; dt, n_sub=5, Te=0.0, eta=0.0, n_floor=1e-4, periodic=true)

3-stage Shu-Osher SSP-RK3 hybrid kinetic-fluid step in 2D3V phase space.
"""
function ssp_rk3_hybrid_step_2d!(
    pool::PhaseSpacePool2D3V,
    fields::HybridFields2D{FTF},
    basis::GLLBasis4{FT},
    grid::PhaseGrid2D3V{FT},
    mgr::BlockManager;
    dt::Real,
    n_sub::Int = 5,
    Te::Real = 0.0,
    eta::Real = 0.0,
    n_floor::Real = 1e-4,
    periodic::Bool = true
) where {FTF, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    copyto!(pool.f0, pool.f)
    Bx0 = copy(fields.Bx)
    By0 = copy(fields.By)
    Bz0 = copy(fields.Bz)
    psi0 = copy(fields.psi)

    # Stage 1: f^(1) = f^n + dt * L(f^n)
    compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv;
                                  Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)
    vlasov_dg_stage_update_2d!(pool.f, pool.f0, pool.f0, one(FT), zero(FT), Δt, pool, fields, basis, grid, n_active)
    solve_fields_subcycled_2d!(fields, basis, grid, dt; n_sub = n_sub, Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)

    # Stage 2: f^(2) = 3/4 f^n + 1/4 (f^(1) + dt * L(f^(1)))
    compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv;
                                  Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)
    vlasov_dg_stage_update_2d!(pool.f, pool.f, pool.f0, FT(0.75), FT(0.25), FT(0.25) * Δt, pool, fields, basis, grid, n_active)
    @. fields.Bx  = FTF(0.75) * Bx0  + FTF(0.25) * fields.Bx
    @. fields.By  = FTF(0.75) * By0  + FTF(0.25) * fields.By
    @. fields.Bz  = FTF(0.75) * Bz0  + FTF(0.25) * fields.Bz
    @. fields.psi = FTF(0.75) * psi0 + FTF(0.25) * fields.psi
    solve_fields_subcycled_2d!(fields, basis, grid, dt * 0.25; n_sub = max(1, round(Int, n_sub * 0.25)),
                               Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)

    # Stage 3: f^(n+1) = 1/3 f^n + 2/3 (f^(2) + dt * L(f^(2)))
    compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv;
                                  Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)
    vlasov_dg_stage_update_2d!(pool.f, pool.f, pool.f0, FT(1/3), FT(2/3), FT(2/3) * Δt, pool, fields, basis, grid, n_active)
    @. fields.Bx  = FTF(1/3) * Bx0  + FTF(2/3) * fields.Bx
    @. fields.By  = FTF(1/3) * By0  + FTF(2/3) * fields.By
    @. fields.Bz  = FTF(1/3) * Bz0  + FTF(2/3) * fields.Bz
    @. fields.psi = FTF(1/3) * psi0 + FTF(2/3) * fields.psi
    solve_fields_subcycled_2d!(fields, basis, grid, dt * (2/3); n_sub = max(1, round(Int, n_sub * (2/3))),
                               Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)

    # Final moment update for diagnostics
    compute_moments_2d!(fields, pool, basis, grid, n_active; n_floor = n_floor)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv;
                                  Te = Te, eta = eta, n_floor = n_floor, periodic = periodic)

    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    ssp_rk2_lowstorage_hybrid_step_2d!(pool, fields, basis, grid, dt; kwargs...)

Convenience overload automatically wrapping active elements into a BlockManager.
"""
ssp_rk2_lowstorage_hybrid_step_2d!(pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis4, grid::PhaseGrid2D3V, dt::Real; kwargs...) =
    ssp_rk2_lowstorage_hybrid_step_2d!(pool, fields, basis, grid, BlockManager(size(pool.f, 6), size(pool.f, 6), Int32[]); dt=dt, kwargs...)

"""
    ssp_rk3_hybrid_step_2d!(pool, fields, basis, grid, dt; kwargs...)

Convenience overload automatically wrapping active elements into a BlockManager.
"""
ssp_rk3_hybrid_step_2d!(pool::PhaseSpacePool2D3V, fields::HybridFields2D, basis::GLLBasis4, grid::PhaseGrid2D3V, dt::Real; kwargs...) =
    ssp_rk3_hybrid_step_2d!(pool, fields, basis, grid, BlockManager(size(pool.f, 6), size(pool.f, 6), Int32[]); dt=dt, kwargs...)

end # module TimeIntegration

