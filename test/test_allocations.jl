using Test
using LingXiaoBoltz
using LingXiaoBoltz.CFLAlleviation, LingXiaoBoltz.Collisions, LingXiaoBoltz.Curvilinear, LingXiaoBoltz.IMEX, LingXiaoBoltz.MultiSpecies
using KernelAbstractions

# ---------------------------------------------------------------------------
# Strict 0 B host steady-state allocation gates.
#
# Native CPU Polyester.@batch loops, FastBroadcast.@.. updates, static
# polynomial/closure dispatch, and preallocated workspaces eliminate all
# steady-state host heap allocations across steppers, field solvers, Poisson,
# multi-species, diagnostics, collisions, CFL alleviation, IMEX, and Curvilinear.
# ---------------------------------------------------------------------------

function warm_and_measure(f, args...; kwargs...)
    f(args...; kwargs...)
    f(args...; kwargs...)
    return @allocated f(args...; kwargs...)
end

@testset "Allocation-free step!" begin
    @testset "1D3V $stepper" for stepper in (:ssprk3, :lowstorage_rk2, :poisson_rk2)
        sim = Simulation(
            CPU(); dim = 1, Nx = 8, Nv = (4, 4, 4),
            x_bounds = (0.0, 1.0), stepper = stepper, FT = Float64, FTF = Float64
        )
        @test warm_and_measure(step!, sim; dt = 1.0e-4) == 0
    end

    @testset "2D3V $stepper" for stepper in (:ssprk3, :lowstorage_rk2, :poisson_rk2)
        sim = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
            stepper = stepper, FT = Float64, FTF = Float64
        )
        @test warm_and_measure(step!, sim; dt = 1.0e-4) == 0
    end

    @testset "3D3V $stepper" for stepper in (:ssprk3, :lowstorage_rk2, :poisson_rk2)
        sim = Simulation(
            CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            stepper = stepper, FT = Float64, FTF = Float64
        )
        @test warm_and_measure(step!, sim; dt = 1.0e-5) == 0
    end

    @testset "grid-size independence" begin
        small = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0)
        )
        big = Simulation(
            CPU(); dim = 2, Nx = 8, Ny = 8, Nv = (6, 6, 6),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0)
        )
        @test warm_and_measure(step!, small; dt = 1.0e-4) == 0
        @test warm_and_measure(step!, big; dt = 1.0e-4) == 0
    end

    @testset "workspace is reused, not reallocated" begin
        sim = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0)
        )
        step!(sim; dt = 1.0e-4)
        d_dx = sim.work.d_dx
        b_old = sim.work.B_old
        step!(sim; dt = 1.0e-4)
        @test sim.work.d_dx === d_dx
        @test sim.work.B_old === b_old
    end
end

@testset "Allocation-free field, moment & limiter kernels" begin
    sim1 = Simulation(CPU(); dim = 1, Nx = 8, Nv = (4, 4, 4), x_bounds = (0.0, 1.0), FT = Float64, FTF = Float64)
    step!(sim1; dt = 1.0e-4)
    moments1() = compute_moments!(sim1.fields, sim1.pool, sim1.basis, sim1.grid, sim1.mgr.n_active)
    lim1() = zhang_shu_limiter!(sim1.pool, sim1.basis, sim1.mgr.n_active)
    ohm1() = compute_ohm_electric_field!(sim1.fields, sim1.basis, sim1.grid.dx_inv; Te = 0.5, work = sim1.work)
    faraday1() = solve_fields_subcycled!(sim1.fields, sim1.basis, sim1.grid.dx_inv, 1.0e-4; n_sub = 2, Te = 0.5, work = sim1.work)
    @test warm_and_measure(moments1) == 0
    @test warm_and_measure(lim1) == 0
    @test warm_and_measure(ohm1) == 0
    @test warm_and_measure(faraday1) == 0

    sim2 = Simulation(CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (4, 4, 4), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), FT = Float64, FTF = Float64)
    step!(sim2; dt = 1.0e-4)
    moments2() = compute_moments_2d!(sim2.fields, sim2.pool, sim2.basis, sim2.grid, sim2.mgr.n_active)
    lim2() = zhang_shu_limiter_2d!(sim2.pool, sim2.basis, sim2.mgr.n_active)
    ohm2() = compute_ohm_electric_field_2d!(sim2.fields, sim2.basis, sim2.grid.dx_inv, sim2.grid.dy_inv; Te = 0.5, work = sim2.work)
    faraday2() = solve_fields_subcycled_2d!(sim2.fields, sim2.basis, sim2.grid, 1.0e-4; n_sub = 2, Te = 0.5, work = sim2.work)
    @test warm_and_measure(moments2) == 0
    @test warm_and_measure(lim2) == 0
    @test warm_and_measure(ohm2) == 0
    @test warm_and_measure(faraday2) == 0

    sim3 = Simulation(CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), FT = Float64, FTF = Float64)
    step!(sim3; dt = 1.0e-5)
    moments3() = compute_moments_3d!(sim3.fields, sim3.pool, sim3.basis, sim3.grid, sim3.mgr.n_active)
    lim3() = zhang_shu_limiter_3d!(sim3.pool, sim3.basis, sim3.mgr.n_active)
    ohm3() = compute_ohm_electric_field_3d!(sim3.fields, sim3.basis, sim3.grid.dx_inv, sim3.grid.dy_inv, sim3.grid.dz_inv; Te = 0.5, work = sim3.work)
    faraday3() = solve_fields_subcycled_3d!(sim3.fields, sim3.basis, sim3.grid, 1.0e-5; n_sub = 2, Te = 0.5, work = sim3.work)
    @test warm_and_measure(moments3) == 0
    @test warm_and_measure(lim3) == 0
    @test warm_and_measure(ohm3) == 0
    @test warm_and_measure(faraday3) == 0
end

@testset "Allocation-free Poisson, MultiSpecies, Diagnostics & Collisions" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    # Poisson 2D & 3D
    sim2 = Simulation(backend; dim = 2, Nx = 4, Ny = 4, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), FT = FT, FTF = FT)
    ps2 = PoissonSolver2D(sim2.fields, sim2.grid, basis)
    @test warm_and_measure(solve_poisson_2d!, sim2.fields, ps2, basis, sim2.grid) == 0

    sim3 = Simulation(backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), FT = FT, FTF = FT)
    ps3 = PoissonSolver3D(sim3.fields, sim3.grid, basis)
    @test warm_and_measure(solve_poisson_3d!, sim3.fields, ps3, basis, sim3.grid) == 0

    # MultiSpecies 1D / 2D / 3D
    Nx = 4
    Nv = (2, 2, 2)
    g1, p1a, f1, m1a = create_dense_grid_1d3v(backend; Nx = Nx, Nv = Nv, x_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), FT = FT, FTF = FT)
    _, p1b, _, m1b = create_dense_grid_1d3v(backend; Nx = Nx, Nv = Nv, x_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), FT = FT, FTF = FT)
    p1a.f .= 0.1; p1b.f .= 0.05
    d1a = allocate_fields_1d(backend, Nx; FTF = FT); d1b = allocate_fields_1d(backend, Nx; FTF = FT)
    ms1 = MultiSpeciesState1D([Proton(FT), Alpha(FT)], [p1a, p1b], [m1a, m1b], [d1a.n, d1b.n], [d1a.ux, d1b.ux], [d1a.uy, d1b.uy], [d1a.uz, d1b.uz])
    mws1 = create_multispecies_workspace(f1)
    @test warm_and_measure(step_multispecies_1d!, ms1, f1, basis, g1, 1.0e-4; ws = mws1, N_sub_fields = 2) == 0

    g2, p2a, f2, _ = create_dense_grid_2d3v(backend; Nx = 2, Ny = 2, Nv = Nv, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), FT = FT, FTF = FT)
    _, p2b, _, _ = create_dense_grid_2d3v(backend; Nx = 2, Ny = 2, Nv = Nv, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), FT = FT, FTF = FT)
    p2a.f .= 0.1; p2b.f .= 0.05
    d2a = allocate_fields_2d(backend, 2, 2; FTF = FT); d2b = allocate_fields_2d(backend, 2, 2; FTF = FT)
    ms2 = MultiSpeciesState2D([Proton(FT), Alpha(FT)], [p2a, p2b], [d2a.n, d2b.n], [d2a.ux, d2b.ux], [d2a.uy, d2b.uy], [d2a.uz, d2b.uz])
    mws2 = create_multispecies_workspace(f2)
    @test warm_and_measure(step_multispecies_2d!, ms2, f2, basis, g2, 1.0e-4; ws = mws2, N_sub_fields = 2) == 0

    g3, p3a, f3, m3a = create_dense_grid_3d3v(backend; Nx = 2, Ny = 2, Nz = 2, Nv = Nv, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), FT = FT, FTF = FT)
    _, p3b, _, m3b = create_dense_grid_3d3v(backend; Nx = 2, Ny = 2, Nz = 2, Nv = Nv, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), FT = FT, FTF = FT)
    p3a.f .= 0.1; p3b.f .= 0.05
    d3a = allocate_fields_3d(backend, 2, 2, 2; FTF = FT); d3b = allocate_fields_3d(backend, 2, 2, 2; FTF = FT)
    ms3 = MultiSpeciesState3D([Proton(FT), Alpha(FT)], [p3a, p3b], [m3a, m3b], [d3a.n, d3b.n], [d3a.ux, d3b.ux], [d3a.uy, d3b.uy], [d3a.uz, d3b.uz])
    mws3 = create_multispecies_workspace(f3)
    @test warm_and_measure(step_multispecies_3d!, ms3, f3, basis, g3, 1.0e-5; ws = mws3, N_sub_fields = 2) == 0

    # Diagnostics ConservationCallback (2D)
    cb = ConservationCallback(interval = 1, verbose = false)
    sizehint!(cb.times, 16)
    sizehint!(cb.mass_history, 16)
    sizehint!(cb.momentum_history, 16)
    sizehint!(cb.energy_history, 16)
    sizehint!(cb.mass_drift, 16)
    sizehint!(cb.energy_drift, 16)
    sim2.pool.f .= 0.1
    compute_moments_2d!(sim2.fields, sim2.pool, basis, sim2.grid, sim2.mgr.n_active)
    @test warm_and_measure(cb, sim2, 0.0, 1) == 0

    # Dougherty & Coulomb Collisions
    sim1_c = Simulation(backend; dim = 1, Nx = 4, Nv = (4, 4, 4), x_bounds = (0.0, 1.0), FT = FT, FTF = FT)
    sim1_c.pool.f .= 0.1
    dop = DoughertyCollisionOperator(nu = 0.5, conservative = true)
    @test warm_and_measure(dougherty_collision_step!, sim1_c.pool, basis, sim1_c.grid, sim1_c.mgr, 1.0e-4; op = dop, work = sim1_c.work) == 0

    cop = CoulombCollisionOperator(lnΛ = 10.0)
    cws = create_coulomb_workspace(ms1)
    @test warm_and_measure(step_multispecies_1d!, ms1, f1, basis, g1, 1.0e-4; coulomb = cop, coulomb_ws = cws, ws = mws1, N_sub_fields = 2) == 0
end

@testset "Allocation-free CFLAlleviation, IMEX & Curvilinear" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    g1, p1, f1, m1 = create_dense_grid_1d3v(backend; Nx = 4, Nv = (4, 4, 4), x_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), FT = FT, FTF = FT, low_storage = false)
    p1.f .= 1.0
    w1 = create_step_workspace(backend, f1, p1)
    sh1 = classify_velocity_shells(g1, p1, m1; r_core = 1.5)
    @test warm_and_measure(lts_vlasov_step_1d!, p1, f1, basis, g1, sh1; dt = 1.0e-4) == 0
    @test warm_and_measure(lts_hybrid_step_1d!, p1, f1, basis, g1, m1, sh1; dt = 1.0e-4, n_sub = 2, work = w1) == 0
    @test warm_and_measure(boris_strang_step_1d!, p1, f1, basis, g1, m1; dt = 1.0e-4, work = w1) == 0

    ws_imex1 = create_imex_workspace(p1, f1, basis)
    @test warm_and_measure(imex_ark2_vlasov_step_1d!, p1, f1, basis, g1, m1; dt = 1.0e-4, ws = ws_imex1) == 0
    @test warm_and_measure(imex_ark2_hybrid_step_1d!, p1, f1, basis, g1, m1; dt = 1.0e-4, n_sub = 2, ws = ws_imex1) == 0

    g2, p2, f2, m2 = create_dense_grid_2d3v(backend; Nx = 2, Ny = 2, Nv = (4, 4, 4), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), FT = FT, FTF = FT, low_storage = false)
    p2.f .= 1.0
    w2 = create_step_workspace(backend, f2, p2)
    sh2 = classify_velocity_shells(g2, p2, m2; r_core = 1.5)
    @test warm_and_measure(lts_vlasov_step_2d!, p2, f2, basis, g2, sh2; dt = 1.0e-4) == 0
    @test warm_and_measure(lts_hybrid_step_2d!, p2, f2, basis, g2, m2, sh2; dt = 1.0e-4, n_sub = 2, work = w2) == 0
    @test warm_and_measure(boris_strang_step_2d!, p2, f2, basis, g2; dt = 1.0e-4, work = w2) == 0

    ws_imex2 = create_imex_workspace(p2, f2, basis)
    @test warm_and_measure(imex_ark2_vlasov_step_2d!, p2, f2, basis, g2, m2; dt = 1.0e-4, ws = ws_imex2) == 0
    @test warm_and_measure(imex_ark2_hybrid_step_2d!, p2, f2, basis, g2, m2; dt = 1.0e-4, n_sub = 2, ws = ws_imex2) == 0

    metrics = compute_curvilinear_metric_2d(AnnularSectorMapping2D(), 2, 2, basis)
    rhs4 = zeros(4, 4, 2, 2); f4 = ones(4, 4, 2, 2)
    @test warm_and_measure(curvilinear_vlasov_x_advection_2d!, rhs4, f4, 1.0, -0.5, metrics, basis) == 0
    @test warm_and_measure(curvilinear_vlasov_x_advection_2d!, p2.rhs, p2.f, p2.block_coords, p2.neighbors, metrics, basis, g2, m2.n_active) == 0
end

@testset "Allocation-free NeutralBGK & Quasineutral (Farley-Buneman)" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)
    op = BGKCollisionOperator(nu = 20.0, Tn = 0.25, un = (0.0, 0.0, 0.0))
    me = 1.0 / 1836.0
    nu_en = 18.36

    function _seed_nonuniform!(sim)
        coords = sim.pool.block_coords
        colons = ntuple(_ -> Colon(), ndims(sim.pool.f) - 1)
        for b in 1:sim.mgr.n_active
            ix = coords[1, b]
            sim.pool.f[colons..., b] .= 0.05 * (1.0 + 0.15 * sin(ix))
        end
        return nothing
    end

    # bgk_collision_step! across 1D/2D/3D and decoupled (P=4, Pv=3)
    s1_bgk = Simulation(backend; dim = 1, Nx = 4, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), FT = FT, FTF = FT)
    s2_bgk = Simulation(backend; dim = 2, Nx = 2, Ny = 2, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), FT = FT, FTF = FT)
    s3_bgk = Simulation(backend; dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), P = 4, Pv = 3, FT = FT, FTF = FT)
    for s in (s1_bgk, s2_bgk, s3_bgk)
        _seed_nonuniform!(s)
        @test warm_and_measure(bgk_collision_step!, s.pool, s.basis, s.grid, s.mgr, 1.0e-3; op = op, work = s.work) == 0
    end

    # Coupled step! with :ssprk3 + BGK + nu_en > 0 across 1D/2D/3D
    for dim in (1, 2, 3)
        kw = dim == 1 ? (; Nx = 4, Nv = (2, 2, 2), x_bounds = (0.0, 1.0)) :
            dim == 2 ? (; Nx = 2, Ny = 2, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0)) :
            (; Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0))
        sim_em = Simulation(
            backend; dim = dim, v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            Te = 0.25, electron_mass = me, nu_en = nu_en,
            collisions = op, stepper = :ssprk3, FT = FT, FTF = FT, kw...
        )
        _seed_nonuniform!(sim_em)
        @test warm_and_measure(step!, sim_em; dt = 1.0e-5) == 0

        sim_qn = Simulation(
            backend; dim = dim, v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            Te = 0.25, electron_mass = me, nu_en = nu_en, E0 = (0.0, 0.5, 0.0),
            collisions = op, stepper = :quasineutral, FT = FT, FTF = FT, kw...
        )
        sim_qn.fields.Bz .= 1.0
        _seed_nonuniform!(sim_qn)
        @test warm_and_measure(step!, sim_qn; dt = 1.0e-5) == 0
    end
end
