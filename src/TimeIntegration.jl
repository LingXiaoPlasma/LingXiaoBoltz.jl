module TimeIntegration

using KernelAbstractions
using ..BasisGLL
using ..Grids
using ..KernelsVlasov
using ..KernelsLimiter

export ssp_rk3_vlasov_step!, compute_vlasov_dt

"""
    compute_vlasov_dt(grid, fields, basis; c_cfl=0.3, p=3)

Compute the stable explicit time step for the 4D unsplit Vlasov solver.
Δt_V = [C_cfl / (2p + 1)] * [ v_max / Δx + ∑ (a_max,d / Δv_d) ]⁻¹
"""
function compute_vlasov_dt(grid::PhaseGrid1D3V{FT}, fields::HybridFields1D, basis::GLLBasis4{FT}; c_cfl::Real=0.3, p::Int=3) where {FT}
    v_max = max(abs(grid.vmin[1]), abs(grid.vmin[1] + grid.dv[1] * 100)) # conservative bound
    # Bound max Lorentz acceleration: a = q/m (E + v × B)
    emax = max(maximum(abs, fields.Ex), maximum(abs, fields.Ey), maximum(abs, fields.Ez))
    bmax = max(abs(grid.Bx), maximum(abs, fields.By), maximum(abs, fields.Bz))
    v_abs_max = max(
        max(abs(grid.vmin[1]), abs(grid.vmin[1] + grid.dv[1] * 100)),
        max(abs(grid.vmin[2]), abs(grid.vmin[2] + grid.dv[2] * 100)),
        max(abs(grid.vmin[3]), abs(grid.vmin[3] + grid.dv[3] * 100))
    )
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
    ssp_rk3_vlasov_step!(pool, fields, basis, grid, mgr; dt, use_limiter=true)

Advance the Vlasov distribution function by one time step `dt` using Strong Stability
Preserving 3rd-order Runge-Kutta (SSP-RK3 / Shu-Osher scheme) with optional Zhang-Shu limiter.
"""
function ssp_rk3_vlasov_step!(
    pool::PhaseSpacePool1D3V{A5},
    fields::HybridFields1D,
    basis::GLLBasis4{FT},
    grid::PhaseGrid1D3V{FT},
    mgr::BlockManager;
    dt::Real,
    use_limiter::Bool = true
) where {A5, FT}
    backend = get_backend(pool.f)
    n_active = mgr.n_active
    Δt = FT(dt)

    # Save f^n into f0
    copyto!(pool.f0, pool.f)

    # Stage 1: f^(1) = f^n + Δt * L(f^n)
    vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= pool.f0 .+ Δt .* pool.rhs
    if use_limiter
        zhang_shu_limiter!(pool, basis, n_active)
    end

    # Stage 2: f^(2) = 3/4 f^n + 1/4 (f^(1) + Δt * L(f^(1)))
    vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= FT(0.75) .* pool.f0 .+ FT(0.25) .* (pool.f .+ Δt .* pool.rhs)
    if use_limiter
        zhang_shu_limiter!(pool, basis, n_active)
    end

    # Stage 3: f^(n+1) = 1/3 f^n + 2/3 (f^(2) + Δt * L(f^(2)))
    vlasov_dg_rhs!(pool, fields, basis, grid, n_active)
    pool.f .= FT(1 / 3) .* pool.f0 .+ FT(2 / 3) .* (pool.f .+ Δt .* pool.rhs)
    if use_limiter
        zhang_shu_limiter!(pool, basis, n_active)
    end

    KernelAbstractions.synchronize(backend)
    return nothing
end

end # module TimeIntegration
