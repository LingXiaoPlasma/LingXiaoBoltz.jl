using Test
using KernelAbstractions
using StaticArrays
using LinearAlgebra
using LingXiaoBoltz
using LingXiaoBoltz.Collisions, LingXiaoBoltz.MultiSpecies

# ==============================================================================
# Cross-species Coulomb collisions
#
# The operator relaxes every species against the *other* species' flow and
# temperature, ν_αβ(v) ∝ Z_α² Z_β² n_β lnΛ / (m_α² (|v-u_β|² + v_th,β²)^{3/2}),
# and the conservative projection restores exact mass (per species), total
# momentum and total energy.  The checks below are:
#   1. discrete invariants to round-off on a 3-species mixture;
#   2. H-theorem over 200 steps;
#   3. the instantaneous energy-exchange rate against a quadrature of the
#      analytic formula dθ_α/dt = -(2/3) m_α ⟨ν_αβ c²⟩ (1 - θ_β/θ_α);
#   4. no allocation proportional to the phase-space size with a workspace;
#   5. the Strang-coupled multi-species steps in 1D and 2D.
# ==============================================================================

const FT = Float64
const COUL_BASIS = gll_basis4(FT)

function coul_grid_1d(; Nx = 1, Nv = (6, 6, 6), vmax = 5.0)
    return create_dense_grid_1d3v(
        CPU();
        Nx = Nx, Nv = Nv, x_bounds = (0.0, 1.0),
        v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)), FT = FT, FTF = FT
    )
end

function fill_maxwellian!(pool, grid, basis, n0, u, θ)
    coords = Array(pool.block_coords)
    ξ = basis.ξ
    nact = size(pool.f, ndims(pool.f))
    norm_M = n0 / (2π * θ)^1.5
    for b in 1:nact
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * FT(0.5))
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * FT(0.5))
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * FT(0.5))
            d2 = (vx - u[1])^2 + (vy - u[2])^2 + (vz - u[3])^2
            pool.f[β, γ, δ, α, b] = norm_M * exp(-d2 / (2 * θ))
        end
    end
    return nothing
end

"""Phase-space integrals of a per-species RHS: mass, momentum, energy (mass-weighted)."""
function rhs_moments(rhs, pool, grid, basis, m)
    w = basis.w
    ξ = basis.ξ
    vol = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8
    dxh = grid.dx / 2
    coords = Array(pool.block_coords)
    nact = size(pool.f, ndims(pool.f))
    dm = 0.0
    dpx = 0.0; dpy = 0.0; dpz = 0.0
    de = 0.0
    for b in 1:nact
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for a in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * FT(0.5))
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * FT(0.5))
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * FT(0.5))
            wt = w[β] * w[γ] * w[δ] * w[a] * vol * dxh * m
            r = rhs[β, γ, δ, a, b]
            dm += wt * r
            dpx += wt * r * vx; dpy += wt * r * vy; dpz += wt * r * vz
            de += 0.5 * wt * r * (vx^2 + vy^2 + vz^2)
        end
    end
    return (dm = dm, dp = (dpx, dpy, dpz), de = de)
end

"""Total kinetic entropy `-Σ ∫ f ln f` over all species."""
function kinetic_entropy(state, grid, basis)
    w = basis.w
    vol = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8
    dxh = grid.dx / 2
    S = 0.0
    for pool in state.pools
        f = Array(pool.f)
        coords = Array(pool.block_coords)
        nact = size(pool.f, ndims(pool.f))
        for b in 1:nact, a in 1:4
            for δ in 1:4, γ in 1:4, β in 1:4
                wt = w[β] * w[γ] * w[δ] * w[a] * vol * dxh
                v = f[β, γ, δ, a, b]
                if v > 0
                    S -= wt * v * log(v)
                end
            end
        end
    end
    return S
end

function make_state_1d(specs, θ, n0; Nx = 1, Nv = (6, 6, 6), vmax = 5.0, drift = nothing)
    grid, pool, fields, mgr = coul_grid_1d(; Nx = Nx, Nv = Nv, vmax = vmax)
    pools = [pool]
    mgrs = [mgr]
    for _ in 2:length(specs)
        _, p, _, m = coul_grid_1d(; Nx = Nx, Nv = Nv, vmax = vmax)
        push!(pools, p)
        push!(mgrs, m)
    end
    for s in eachindex(specs)
        u = drift === nothing ? (0.0, 0.0, 0.0) : drift[s]
        fill_maxwellian!(pools[s], grid, COUL_BASIS, n0[s], u, θ[s])
    end
    fl = [allocate_fields_1d(CPU(), Nx; FTF = FT) for _ in specs]
    return grid, MultiSpeciesState1D(
            specs, pools, mgrs,
            [f.n for f in fl], [f.ux for f in fl], [f.uy for f in fl], [f.uz for f in fl]
        )
end

# ------------------------------------------------------------------------------
# 1. Conservation on a 3-species mixture
# ------------------------------------------------------------------------------
@testset "Coulomb: conservation (3 species)" begin
    specs = [Proton(FT), Alpha(FT), Oxygen(FT)]
    n0 = [1.0, 0.4, 0.15]
    θ = [0.5, 1.8, 0.3]
    drift = [(0.2, 0.0, 0.0), (-0.3, 0.15, 0.0), (0.0, 0.0, -0.1)]
    grid, state = make_state_1d(specs, θ, n0; Nx = 2, drift = drift)

    op = CoulombCollisionOperator(lnΛ = 10.0, nu_scale = 1.0)
    rhs = [similar(p.f) for p in state.pools]
    ws = create_coulomb_workspace(state)
    compute_coulomb_collisions!(rhs, state, COUL_BASIS, grid; op = op, ws = ws)

    m = measure_species_moments(state, COUL_BASIS, grid)
    dm = 0.0; dP = zeros(3); dE = 0.0; rawE = 0.0
    for s in eachindex(specs)
        ms = specs[s].mass
        audit = rhs_moments(rhs[s], state.pools[s], grid, COUL_BASIS, ms)
        # 5e-13 covers the round-off of the phase-space quadrature itself.
        @test abs(audit.dm) <= 5.0e-13 * max(m.n[s], 1.0)
        dm += audit.dm
        dP .+= collect(audit.dp)
        dE += audit.de
        rawE += abs(audit.de)
    end
    @test abs(dm) <= 5.0e-13 * sum(m.n)
    @test maximum(abs, dP) <= 1.0e-12 * rawE
    @test abs(dE) <= 1.0e-13 * rawE

    # `accumulate = true` adds to the existing content instead of overwriting.
    fill!(rhs[1], 1.0)
    before = rhs_moments(rhs[1], state.pools[1], grid, COUL_BASIS, 1.0).dm
    compute_coulomb_collisions!(
        rhs, state, COUL_BASIS, grid; op = op, accumulate = true, ws = ws
    )
    after = rhs_moments(rhs[1], state.pools[1], grid, COUL_BASIS, 1.0).dm
    @test after != before

    # A species filter only collides the listed species.
    op1 = CoulombCollisionOperator(lnΛ = 10.0, species = [:proton, :alpha])
    rhs1 = [similar(p.f) for p in state.pools]
    compute_coulomb_collisions!(rhs1, state, COUL_BASIS, grid; op = op1, ws = ws)
    @test maximum(abs, rhs1[3]) == 0.0
    @test maximum(abs, rhs1[1]) > 0.0
end

# ------------------------------------------------------------------------------
# 2. H-theorem: entropy is non-decreasing
# ------------------------------------------------------------------------------
@testset "Coulomb: H-theorem" begin
    specs = [Proton(FT), Alpha(FT)]
    grid, state = make_state_1d(specs, [0.6, 1.6], [1.0, 0.6]; Nv = (4, 4, 4), vmax = 4.0)
    op = CoulombCollisionOperator(lnΛ = 10.0, nu_scale = 1.0, n_sub = 1, sigma = 2.0)
    ws = create_coulomb_workspace(state)

    # The explicit collision step is stiff: the SIPG jump penalty and the velocity
    # blocks limit Δt to roughly Δt ν ≲ 10⁻³ for this configuration.
    S = kinetic_entropy(state, grid, COUL_BASIS)
    S0 = S
    increasing = true
    for _ in 1:200
        coulomb_collision_step!(state, COUL_BASIS, grid, 1.0e-4; op = op, ws = ws)
        Snew = kinetic_entropy(state, grid, COUL_BASIS)
        increasing &= Snew >= S - 1.0e-12 * abs(S0) - 1.0e-14
        S = Snew
    end
    @test increasing
    @test S > S0
    @test all(isfinite, state.pools[1].f)
    @test minimum(state.pools[1].f) > -0.2 * maximum(state.pools[1].f)
end

# ------------------------------------------------------------------------------
# 3. Energy exchange rate against the analytic prediction
# ------------------------------------------------------------------------------
"""θ-weighted average `⟨ν c²⟩` with `ν = ν0/(c²+θ_β)^{3/2}` and a Maxwellian at θ_α."""
function coulomb_rate_integral(ν0, θα, θβ; nq = 200_000)
    cmax = 12 * sqrt(θα)
    hq = cmax / nq
    f(c) = 4π * (2π * θα)^(-1.5) * exp(-c^2 / (2θα)) * c^4 * ν0 / (c^2 + θβ)^1.5
    s = f(0.0) + f(cmax)
    for i in 1:(nq - 1)
        s += (i % 2 == 1 ? 4 : 2) * f(i * hq)
    end
    return s * hq / 3
end

@testset "Coulomb: equipartition rate" begin
    specs = [
        IonSpecies(:a, FT(1.0), FT(1.0), FT(1.0)),
        IonSpecies(:b, FT(1.0), FT(1.0), FT(1.0)),
    ]
    grid, state = make_state_1d(specs, [0.55, 0.45], [1.0, 1.0]; Nv = (6, 6, 6))
    op = CoulombCollisionOperator(lnΛ = 10.0, nu_scale = 1.0)
    ws = create_coulomb_workspace(state)

    rhs = [similar(p.f) for p in state.pools]
    compute_coulomb_collisions!(rhs, state, COUL_BASIS, grid; op = op, ws = ws)
    m = measure_species_moments(state, COUL_BASIS, grid)
    dθ = [
        (2 / 3) * rhs_moments(rhs[s], state.pools[s], grid, COUL_BASIS, specs[s].mass).de /
            (m.n[s] * specs[s].mass) for s in 1:2
    ]

    ν0 = 10.0
    avg1 = coulomb_rate_integral(ν0, m.vth2[1], m.vth2[2])   # species 1 sees θ₂
    avg2 = coulomb_rate_integral(ν0, m.vth2[2], m.vth2[1])
    dθ1_ana = -(2 / 3) * specs[1].mass * avg1 * (1 - m.vth2[2] / m.vth2[1])
    dθ2_ana = -(2 / 3) * specs[2].mass * avg2 * (1 - m.vth2[1] / m.vth2[2])
    @test dθ[1] < 0 && dθ[2] > 0
    # The equilibration rate of the temperature *difference* is the quantity the
    # continuum formula predicts most cleanly (the split between the two species
    # carries the extra discretisation error of each energy moment).
    @test isapprox(dθ[1] - dθ[2], dθ1_ana - dθ2_ana; rtol = 0.06)
    @test isapprox(dθ[1], dθ1_ana; rtol = 0.12)
    @test isapprox(dθ[2], dθ2_ana; rtol = 0.12)

    # Total energy is conserved while the two species equilibrate.
    E0 = sum(specs[s].mass * m.n[s] * m.vth2[s] for s in 1:2)
    E1 = sum(
        rhs_moments(
            rhs[s], state.pools[s], grid, COUL_BASIS,
            specs[s].mass
        ).de for s in 1:2
    )
    @test abs(E1) <= 1.0e-10 * abs(dθ[1])

    for _ in 1:40
        coulomb_collision_step!(state, COUL_BASIS, grid, 1.0e-4; op = op, ws = ws)
    end
    m2 = measure_species_moments(state, COUL_BASIS, grid)
    @test abs(m2.vth2[1] - m2.vth2[2]) < abs(m.vth2[1] - m.vth2[2])
    # Limited by the quadrature of the measured moments, not by the operator.
    @test isapprox(sum(specs[s].mass * m2.n[s] * m2.vth2[s] for s in 1:2), E0; rtol = 1.0e-7)
    @test isapprox(m2.n, m.n; rtol = 1.0e-10)
end

# ------------------------------------------------------------------------------
# 4. Workspace: no phase-space-sized allocation
# ------------------------------------------------------------------------------
@testset "Coulomb: workspace reuse" begin
    specs = [Proton(FT), Alpha(FT)]
    grid, state = make_state_1d(specs, [0.5, 1.0], [1.0, 0.5]; Nv = (3, 3, 3))
    op = CoulombCollisionOperator(lnΛ = 10.0)
    rhs = [similar(p.f) for p in state.pools]
    ws = create_coulomb_workspace(state)

    run() = compute_coulomb_collisions!(rhs, state, COUL_BASIS, grid; op = op, ws = ws)
    run()
    run()
    bytes = @allocated run()
    # A field-sized temporary would be O(10^5) bytes for this grid; only bookkeeping
    # (the per-species host views) may remain.
    @test bytes < 2048

    step!() = coulomb_collision_step!(state, COUL_BASIS, grid, 1.0e-4; op = op, ws = ws)
    step!()
    step!()
    @test (@allocated step!()) < 4096
end

# ------------------------------------------------------------------------------
# 5. Strang-coupled multi-species steps (1D and 2D)
# ------------------------------------------------------------------------------
@testset "Coulomb: Strang coupling" begin
    specs = [Proton(FT), Alpha(FT)]
    grid, state = make_state_1d(specs, [0.5, 1.0], [1.0, 0.5]; Nv = (3, 3, 3))
    fields = allocate_fields_1d(CPU(), 1; FTF = FT)
    n_before = measure_species_moments(state, COUL_BASIS, grid).n
    op = CoulombCollisionOperator(lnΛ = 10.0, nu_scale = 0.5)
    for _ in 1:3
        strang_coulomb_step_1d!(
            state, fields, COUL_BASIS, grid, 1.0e-3;
            op = op, N_sub_fields = 2, T_e = 0.5
        )
    end
    n_after = measure_species_moments(state, COUL_BASIS, grid).n
    # The collision halves conserve mass to round-off (checked above); the tolerance
    # here is set by the velocity-space discretisation of the Vlasov step itself.
    @test isapprox(n_after, n_before; rtol = 1.0e-5)
    @test all(isfinite, fields.n)

    # `step_multispecies_1d!` accepts the operator directly.
    step_multispecies_1d!(
        state, fields, COUL_BASIS, grid, 1.0e-3; coulomb = op, N_sub_fields = 2
    )
    @test all(isfinite, state.pools[1].f)

    # 2D twins
    grid2, pool2, fields2, _ = create_dense_grid_2d3v(
        CPU();
        Nx = 2, Ny = 2, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
        v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)), FT = FT, FTF = FT
    )
    _, pool2b, _, _ = create_dense_grid_2d3v(
        CPU();
        Nx = 2, Ny = 2, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
        v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)), FT = FT, FTF = FT
    )
    ξ = COUL_BASIS.ξ
    for (p, θ) in ((pool2, 0.6), (pool2b, 1.4))
        coords = Array(p.block_coords)
        for b in 1:size(p.f, ndims(p.f))
            ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
            for ax in 1:4, ay in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid2.vmin[1] + grid2.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * FT(0.5))
                vy = grid2.vmin[2] + grid2.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * FT(0.5))
                vz = grid2.vmin[3] + grid2.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * FT(0.5))
                p.f[β, γ, δ, ax, ay, b] =
                    (1.0 / (2π * θ)^1.5) * exp(-(vx^2 + vy^2 + vz^2) / (2θ))
            end
        end
    end
    f1 = allocate_fields_2d(CPU(), 2, 2; FTF = FT)
    f2 = allocate_fields_2d(CPU(), 2, 2; FTF = FT)
    state2 = MultiSpeciesState2D(
        specs, [pool2, pool2b],
        [f1.n, f2.n], [f1.ux, f2.ux], [f1.uy, f2.uy], [f1.uz, f2.uz]
    )
    ws2 = create_coulomb_workspace(state2)
    rhs2 = [similar(pool2.f), similar(pool2b.f)]
    compute_coulomb_collisions!(rhs2, state2, COUL_BASIS, grid2; op = op, ws = ws2)
    @test maximum(abs, rhs2[1]) > 0.0
    @test all(isfinite, rhs2[1])
    n2 = measure_species_moments(state2, COUL_BASIS, grid2).n
    coulomb_collision_step!(state2, COUL_BASIS, grid2, 1.0e-4; op = op, ws = ws2)
    @test isapprox(measure_species_moments(state2, COUL_BASIS, grid2).n, n2; rtol = 1.0e-9)

    for _ in 1:2
        strang_coulomb_step_2d!(
            state2, fields2, COUL_BASIS, grid2, 1.0e-3; op = op, N_sub_fields = 2
        )
    end
    @test all(isfinite, fields2.n)
end

@testset "Collisions Wired into Simulation / step! (Dougherty & Multi-Species Coulomb)" begin
    @testset "Argument Validation" begin
        @test_throws ArgumentError Simulation(
            CPU(); dim = 1, Nx = 2, Nv = 2, collisions = CoulombCollisionOperator()
        )
        @test_throws ArgumentError Simulation(
            CPU(); dim = 1, Nx = 2, Nv = 2,
            species = [Proton(), Alpha()], collisions = DoughertyCollisionOperator()
        )
        @test_throws ArgumentError Simulation(
            CPU(); dim = 1, Nx = 2, Nv = 2,
            stepper = :quasineutral, nu_en = 1.0, electron_mass = 0.01,
            collisions = DoughertyCollisionOperator()
        )
    end

    @testset "Single-Species Dougherty via Simulation / step! (1D3V & 2D3V)" begin
        # 1D3V anisotropic relaxation & fault check (nu > 0 relaxes anisotropy vs nu = 0)
        sim_coll = Simulation(
            CPU(); dim = 1, Nx = 2, Nv = (4, 4, 4),
            x_bounds = (0.0, 2.0), v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
            P = 4, Bx = 0.0, Te = 0.0, stepper = :lowstorage_rk2,
            collisions = DoughertyCollisionOperator(nu = 1.0)
        )
        sim_free = Simulation(
            CPU(); dim = 1, Nx = 2, Nv = (4, 4, 4),
            x_bounds = (0.0, 2.0), v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
            P = 4, Bx = 0.0, Te = 0.0, stepper = :lowstorage_rk2,
            collisions = DoughertyCollisionOperator(nu = 0.0)
        )
        ξ = sim_coll.basis.ξ
        Tx0, Ty0, Tz0 = 1.0, 0.5, 0.5
        nc = 1.0 / ((2π)^1.5 * sqrt(Tx0 * Ty0 * Tz0))
        for b in 1:sim_coll.mgr.n_active
            ivx, ivy, ivz = sim_coll.pool.block_coords[2, b], sim_coll.pool.block_coords[3, b], sim_coll.pool.block_coords[4, b]
            for ax in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = sim_coll.grid.vmin[1] + sim_coll.grid.dv[1] * (ivx - 1 + 0.5 * (ξ[β] + 1))
                vy = sim_coll.grid.vmin[2] + sim_coll.grid.dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1))
                vz = sim_coll.grid.vmin[3] + sim_coll.grid.dv[3] * (ivz - 1 + 0.5 * (ξ[δ] + 1))
                val = nc * exp(-(vx^2 / (2Tx0) + vy^2 / (2Ty0) + vz^2 / (2Tz0)))
                sim_coll.pool.f[β, γ, δ, ax, b] = val
                sim_free.pool.f[β, γ, δ, ax, b] = val
            end
        end
        m0 = compute_total_mass(sim_coll.pool, sim_coll.basis, sim_coll.grid, sim_coll.mgr)
        aniso0 = measure_temperature_relaxation(sim_coll.pool, sim_coll.basis, sim_coll.grid, sim_coll.mgr)
        for _ in 1:10
            step!(sim_coll; dt = 0.005, n_sub = 2, apply_limiter = false)
            step!(sim_free; dt = 0.005, n_sub = 2, apply_limiter = false)
        end
        m1 = compute_total_mass(sim_coll.pool, sim_coll.basis, sim_coll.grid, sim_coll.mgr)
        aniso_coll = measure_temperature_relaxation(sim_coll.pool, sim_coll.basis, sim_coll.grid, sim_coll.mgr)
        aniso_free = measure_temperature_relaxation(sim_free.pool, sim_free.basis, sim_free.grid, sim_free.mgr)
        @test isapprox(m1, m0; rtol = 1.0e-10)
        @test abs(aniso_coll.Tx - aniso_coll.Ty) < 0.95 * abs(aniso0.Tx - aniso0.Ty)
        @test abs(aniso_free.Tx - aniso_free.Ty) > 0.99 * abs(aniso0.Tx - aniso0.Ty)

        # 2D3V smoke + stability
        sim2 = Simulation(
            CPU(); dim = 2, Nx = 2, Ny = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            P = 3, stepper = :lowstorage_rk2,
            collisions = DoughertyCollisionOperator(nu = 0.5)
        )
        sim2.pool.f .= 0.02
        step!(sim2; dt = 1.0e-3, n_sub = 2, apply_limiter = false)
        @test all(isfinite, sim2.pool.f)
    end

    @testset "Multi-Species Coulomb via Simulation / step! (1D3V & 2D3V)" begin
        # 1D3V H+ / He2+ thermal equipartition (T_p = 0.5, T_a = 1.2 => T_p rises, T_a drops)
        op_c = CoulombCollisionOperator(lnΛ = 10.0, nu_scale = 2.0)
        sim_c = Simulation(
            CPU(); dim = 1, Nx = 2, Nv = (3, 3, 3),
            x_bounds = (0.0, 2.0), v_bounds = ((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5)),
            P = 3, Bx = 1.0, Te = 0.2, stepper = :lowstorage_rk2,
            species = [Proton(), Alpha()], collisions = op_c
        )
        @test sim_c.config.coulomb_ws isa CoulombWorkspace
        ms = species_state(sim_c)
        ξ = sim_c.basis.ξ
        for (s_idx, θ) in ((1, 0.5), (2, 1.2))
            pool = ms.pools[s_idx]
            nc = 1.0 / (2π * θ)^1.5
            for b in 1:size(pool.f, 5)
                ivx, ivy, ivz = pool.block_coords[2, b], pool.block_coords[3, b], pool.block_coords[4, b]
                for ax in 1:3, δ in 1:3, γ in 1:3, β in 1:3
                    vx = sim_c.grid.vmin[1] + sim_c.grid.dv[1] * (ivx - 1 + 0.5 * (ξ[β] + 1))
                    vy = sim_c.grid.vmin[2] + sim_c.grid.dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1))
                    vz = sim_c.grid.vmin[3] + sim_c.grid.dv[3] * (ivz - 1 + 0.5 * (ξ[δ] + 1))
                    pool.f[β, γ, δ, ax, b] = nc * exp(-(vx^2 + vy^2 + vz^2) / (2θ))
                end
            end
        end
        mom0 = measure_species_moments(ms, sim_c.basis, sim_c.grid)
        T0_1 = ms.species[1].mass * mom0.vth2[1]
        T0_2 = ms.species[2].mass * mom0.vth2[2]
        dT0 = T0_2 - T0_1
        for _ in 1:4
            step!(sim_c; dt = 2.0e-3, n_sub = 2, apply_limiter = false)
        end
        mom1 = measure_species_moments(ms, sim_c.basis, sim_c.grid)
        T1_1 = ms.species[1].mass * mom1.vth2[1]
        T1_2 = ms.species[2].mass * mom1.vth2[2]
        dT1 = T1_2 - T1_1
        @test isapprox(mom1.n, mom0.n; rtol = 1.0e-5)
        @test dT1 < dT0
        @test T1_1 > T0_1
        @test T1_2 < T0_2

        # 2D3V multi-species Coulomb via Simulation / step!
        sim_c2 = Simulation(
            CPU(); dim = 2, Nx = 2, Ny = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            P = 3, Te = 0.2, stepper = :lowstorage_rk2,
            species = [Proton(), Alpha()], collisions = CoulombCollisionOperator(lnΛ = 10.0, nu_scale = 0.5)
        )
        ms2 = species_state(sim_c2)
        for (s_idx, θ) in ((1, 0.5), (2, 1.1))
            pool = ms2.pools[s_idx]
            nc = 1.0 / (2π * θ)^1.5
            for b in 1:size(pool.f, 6)
                ivx, ivy, ivz = pool.block_coords[3, b], pool.block_coords[4, b], pool.block_coords[5, b]
                for ay in 1:3, ax in 1:3, δ in 1:3, γ in 1:3, β in 1:3
                    vx = sim_c2.grid.vmin[1] + sim_c2.grid.dv[1] * (ivx - 1 + 0.5 * (ξ[β] + 1))
                    vy = sim_c2.grid.vmin[2] + sim_c2.grid.dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1))
                    vz = sim_c2.grid.vmin[3] + sim_c2.grid.dv[3] * (ivz - 1 + 0.5 * (ξ[δ] + 1))
                    pool.f[β, γ, δ, ax, ay, b] = nc * exp(-(vx^2 + vy^2 + vz^2) / (2θ))
                end
            end
        end
        m2_0 = measure_species_moments(ms2, sim_c2.basis, sim_c2.grid)
        step!(sim_c2; dt = 1.0e-3, n_sub = 2, apply_limiter = false)
        m2_1 = measure_species_moments(ms2, sim_c2.basis, sim_c2.grid)
        @test all(isfinite, ms2.pools[1].f)
        @test isapprox(m2_1.n, m2_0.n; rtol = 1.0e-5)
    end
end
