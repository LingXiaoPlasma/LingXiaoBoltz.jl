using Test
using Random
using KernelAbstractions
using VlasovDG
using VlasovDG.CFLAlleviation

# ==============================================================================
# Stepper integrity (Phase 14, M64/M65)
#
# Properties the hybrid steppers must satisfy *exactly*, checked on non-uniform
# random states.  The uniform states used by `reference_fingerprints.jl` make every
# stencil trivially exact, which is why these defects went unnoticed:
#
#   M64  a fused stage update equals `c_base*f_base + c_src*f_src + c_dt*RHS(f_src)`
#        computed through the unfused `rhs` path, and refuses to run in place;
#   M65  the workspace (`work`) path and the allocating (`work = nothing`) path of
#        every hybrid stepper give bitwise identical results.
# ==============================================================================

const _V3 = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))

_sim(dim; kw...) = dim == 1 ?
    Simulation(CPU(); dim = 1, Nx = 6, Nv = 3, x_bounds = (0.0, 1.0), v_bounds = _V3, kw...) :
    dim == 2 ?
    Simulation(CPU(); dim = 2, Nx = 3, Ny = 3, Nv = 2, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = _V3, kw...) :
    Simulation(
        CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2),
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), v_bounds = _V3, kw...
    )

function _randomise!(sim; seed = 7)
    rng = Xoshiro(seed)
    sim.pool.f .= 1 .+ 0.2 .* rand(rng, size(sim.pool.f)...)
    for name in (:Ex, :Ey, :Ez, :By, :Bz)
        a = getfield(sim.fields, name)
        a .= 0.3 .* (rand(rng, size(a)...) .- 0.5)
    end
    return sim
end

_dim(sim) = ndims(sim.pool.f) - 4

_rhs!(sim, n) = _dim(sim) == 1 ? vlasov_dg_rhs!(sim.pool, sim.fields, sim.basis, sim.grid, n) :
    _dim(sim) == 2 ? vlasov_dg_rhs_2d!(sim.pool, sim.fields, sim.basis, sim.grid, n) :
    vlasov_dg_rhs_3d!(sim.pool, sim.fields, sim.basis, sim.grid, n)

_update!(sim, args...) = _dim(sim) == 1 ? vlasov_dg_stage_update!(args..., sim.pool, sim.fields, sim.basis, sim.grid, size(sim.pool.f, 5)) :
    _dim(sim) == 2 ? vlasov_dg_stage_update_2d!(args..., sim.pool, sim.fields, sim.basis, sim.grid, size(sim.pool.f, 6)) :
    vlasov_dg_stage_update_3d!(args..., sim.pool, sim.fields, sim.basis, sim.grid, size(sim.pool.f, 7))

@testset "Stepper integrity (M64: fused stage update)" begin
    for dim in (1, 2, 3)
        sim = _randomise!(_sim(dim))
        p = sim.pool
        n = size(p.f, ndims(p.f))
        base = 1 .+ 0.1 .* rand(Xoshiro(3), size(p.f)...)
        c_base, c_src, c_dt = 0.75, 0.25, 0.25 * 0.01

        _rhs!(sim, n)
        expected = c_base .* base .+ c_src .* p.f .+ c_dt .* p.rhs

        out = similar(p.f)
        _update!(sim, out, p.f, base, c_base, c_src, c_dt)
        @test maximum(abs, out .- expected) < 1.0e-13

        # Running in place used to be silently wrong (stencils read updated nodes).
        @test_throws ArgumentError _update!(sim, p.f, p.f, base, c_base, c_src, c_dt)
    end

    # SSP-RK3 needs `pool.rhs` as a third register.
    sim = _sim(2; stepper = :lowstorage_rk2)
    @test length(sim.pool.rhs) == 0
    @test_throws ArgumentError ssp_rk3_hybrid_step_2d!(
        sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr; dt = 1.0e-3
    )
end

const _HYBRID_STEPPERS = (
    (1, :ssprk3, ssp_rk3_hybrid_step!),
    (1, :lowstorage_rk2, ssp_rk2_lowstorage_hybrid_step!),
    (2, :ssprk3, ssp_rk3_hybrid_step_2d!),
    (2, :lowstorage_rk2, ssp_rk2_lowstorage_hybrid_step_2d!),
    (3, :ssprk3, ssp_rk3_hybrid_step_3d!),
    (3, :lowstorage_rk2, ssp_rk2_lowstorage_hybrid_step_3d!),
)

function _hybrid_state(dim, stepper, step!, use_work; nsteps = 3)
    sim = _randomise!(_sim(dim; stepper = stepper))
    if dim > 1
        sim.fields.Bx .= 1 .+ 0.1 .* (rand(Xoshiro(11), size(sim.fields.Bx)...) .- 0.5)
    end
    work = use_work ? create_step_workspace(CPU(), sim.fields, sim.pool) : nothing
    for _ in 1:nsteps
        step!(sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr; dt = 2.0e-3, n_sub = 3, work = work)
    end
    names = dim == 1 ? (:By, :Bz, :Ex, :Ey, :Ez) : (:Bx, :By, :Bz, :psi, :Ex, :Ey, :Ez)
    return copy(sim.pool.f), map(nm -> copy(getfield(sim.fields, nm)), names)
end

@testset "Stepper integrity (M65: workspace path == allocating path)" begin
    for (dim, stepper, step!) in _HYBRID_STEPPERS
        f_w, F_w = _hybrid_state(dim, stepper, step!, true)
        f_n, F_n = _hybrid_state(dim, stepper, step!, false)
        @testset "$(dim)D $(stepper)" begin
            @test f_w == f_n
            @test all(F_w .== F_n)
        end
    end
end

# D4 (M68): the multi-rate LTS step must advance every shell by the full `dt`, with a
# second-order shell interface.  Before the rewrite the tail moved (3/4) dt and the core
# took a forward-Euler step; an intermediate version froze the interface at fⁿ (order 1).
_lts_sim(dim) = dim == 1 ?
    Simulation(CPU(); dim = 1, Nx = 4, Nv = 4, x_bounds = (0.0, 1.0), v_bounds = _V3) :
    Simulation(CPU(); dim = 2, Nx = 2, Ny = 2, Nv = 4, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = _V3)

function _lts!(sim, r_core, dt; nsteps = 1)
    sh = classify_velocity_shells(sim.grid, sim.pool, sim.mgr; r_core = r_core)
    step! = _dim(sim) == 1 ? lts_vlasov_step_1d! : lts_vlasov_step_2d!
    for _ in 1:nsteps
        step!(sim.pool, sim.fields, sim.basis, sim.grid, sh; dt = dt)
    end
    return sim
end

function _rk2!(sim, dt; nsteps = 1)
    for _ in 1:nsteps
        ssp_rk2_lowstorage_vlasov_step!(sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr; dt = dt, use_limiter = false)
    end
    return sim
end

@testset "Stepper integrity (M68: multi-rate LTS consistency)" begin
    dt = 0.01
    # With Nv = 4 on [-2, 2] no block is centred at v = 0, so r_core = 0 puts every
    # block in the tail and r_core = 10 puts every block in the core.
    @test classify_velocity_shells(_lts_sim(1).grid, _lts_sim(1).pool, _lts_sim(1).mgr; r_core = 0.0).n_core == 0

    # 1D: all tail == two Heun steps of dt/2; all core == one Heun step of dt.
    tail = _lts!(_randomise!(_lts_sim(1)), 0.0, dt)
    @test maximum(abs, tail.pool.f .- _rk2!(_randomise!(_lts_sim(1)), dt / 2; nsteps = 2).pool.f) < 1.0e-13
    core = _lts!(_randomise!(_lts_sim(1)), 10.0, dt)
    @test maximum(abs, core.pool.f .- _rk2!(_randomise!(_lts_sim(1)), dt).pool.f) < 1.0e-13

    # 2D: all tail with dt == all core with two steps of dt/2 (both are two Heun(dt/2)).
    a = _lts!(_randomise!(_lts_sim(2)), 0.0, dt)
    b = _lts!(_randomise!(_lts_sim(2)), 10.0, dt / 2; nsteps = 2)
    @test maximum(abs, a.pool.f .- b.pool.f) < 1.0e-13

    # Mixed shells converge to the single-rate solution as dt -> 0, at second order:
    # the tail sees time-interpolated core values and the core sees the final tail.
    T = 0.04
    ref = _rk2!(_randomise!(_lts_sim(1)), T / 64; nsteps = 64).pool.f
    errs = map((0.02, 0.01, 0.005)) do τ
        s = _lts!(_randomise!(_lts_sim(1)), 1.0, τ; nsteps = round(Int, T / τ))
        maximum(abs, s.pool.f .- ref)
    end
    orders = log2.(errs[1:2] ./ errs[2:3])
    # Shell-interface fluxes are not matched, so mass differs from the single-rate
    # step (which also loses mass through the open velocity boundary) by the interface
    # coupling error.  Recorded, not gated, for docs/src/cfl_alleviation.md.
    m0 = sum(_randomise!(_lts_sim(1)).pool.f)
    m_lts = sum(_lts!(_randomise!(_lts_sim(1)), 1.0, 0.01; nsteps = 4).pool.f)
    m_rk2 = sum(_rk2!(_randomise!(_lts_sim(1)), 0.01; nsteps = 4).pool.f)
    mass_drift = abs(m_lts - m_rk2) / m0
    @info "LTS mixed-shell temporal convergence" errs orders mass_drift
    @test minimum(orders) >= 1.8
end
