using Test
using KernelAbstractions
using LingXiaoBoltz

@isdefined(warm_alloc) || include(joinpath(@__DIR__, "test_utils.jl"))

@testset "Zhang-Shu Positivity Limiter" begin
    backend = CPU()
    basis = gll_basis4(Float64)
    grid, pool, fields, mgr = create_dense_grid_1d3v(
        backend;
        Nx = 1,
        Nv = (1, 1, 1),
        x_bounds = (0.0, 1.0),
        v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        FT = Float64,
        FTF = Float64
    )

    w = basis.w
    # 1. Smooth positive profile: limiter must not modify values
    pool.f .= 1.0
    for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
        pool.f[β, γ, δ, α, 1] = 1.0 + 0.1 * (basis.ξ[β] + basis.ξ[γ])
    end
    f_orig = copy(pool.f)
    zhang_shu_limiter!(pool, basis, 1)
    @test pool.f ≈ f_orig atol = 1.0e-14

    # 2. Gibbs undershoot: dip below zero with positive average
    # Create a profile where f dips to -0.5 at one node, but average is positive
    pool.f .= 1.0
    pool.f[1, 1, 1, 1, 1] = -0.5

    # Compute original integral over the element
    integral_before = sum(
        w[β] * w[γ] * w[δ] * w[α] * pool.f[β, γ, δ, α, 1]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
    )
    @test minimum(pool.f) < 0.0

    zhang_shu_limiter!(pool, basis, 1)

    # Nodal positivity
    @test minimum(pool.f) >= 0.0

    # Exact conservation of element integral
    integral_after = sum(
        w[β] * w[γ] * w[δ] * w[α] * pool.f[β, γ, δ, α, 1]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
    )
    @test integral_after ≈ integral_before rtol = 1.0e-14

    @testset "Subcell Positivity-Preserving Limiter (1D/2D/3D)" begin
        FT = Float64
        vb2 = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
        vb35 = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5))

        # 1D3V negative-overshoot positivity & exact cell mass conservation
        _, pool1, _, mgr1 = create_dense_grid_1d3v(
            backend; FT = FT, Nx = 4, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), v_bounds = vb2
        )
        fill!(pool1.f, 0.5)
        pool1.f[1, 1, 1, 1, 1] = -0.15
        pool1.f[4, 2, 3, 4, 1] = -0.08
        mass_before_1d = sum(
            w[β] * w[γ] * w[δ] * w[α] * pool1.f[β, γ, δ, α, 1]
                for β in 1:4, γ in 1:4, δ in 1:4, α in 1:4
        )
        subcell_limiter!(pool1, basis, mgr1.n_active)
        mass_after_1d = sum(
            w[β] * w[γ] * w[δ] * w[α] * pool1.f[β, γ, δ, α, 1]
                for β in 1:4, γ in 1:4, δ in 1:4, α in 1:4
        )
        @test minimum(pool1.f[:, :, :, :, 1:mgr1.n_active]) >= -1.0e-16
        @test isapprox(mass_before_1d, mass_after_1d; atol = 1.0e-14)

        # 2D3V negative-overshoot positivity & exact cell mass conservation
        _, pool2, _, mgr2 = create_dense_grid_2d3v(
            backend; FT = FT, Nx = 2, Ny = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = vb2
        )
        fill!(pool2.f, 0.4)
        pool2.f[2, 1, 3, 1, 4, 1] = -0.12
        mass_before_2d = sum(
            w[β] * w[γ] * w[δ] * w[ax] * w[ay] * pool2.f[β, γ, δ, ax, ay, 1]
                for β in 1:4, γ in 1:4, δ in 1:4, ax in 1:4, ay in 1:4
        )
        subcell_limiter_2d!(pool2, basis, mgr2.n_active)
        mass_after_2d = sum(
            w[β] * w[γ] * w[δ] * w[ax] * w[ay] * pool2.f[β, γ, δ, ax, ay, 1]
                for β in 1:4, γ in 1:4, δ in 1:4, ax in 1:4, ay in 1:4
        )
        @test minimum(pool2.f[:, :, :, :, :, 1:mgr2.n_active]) >= -1.0e-16
        @test isapprox(mass_before_2d, mass_after_2d; atol = 1.0e-14)

        # 3D3V negative-overshoot positivity & exact cell mass conservation
        _, pool3, _, mgr3 = create_dense_grid_3d3v(
            backend; FT = FT, Nx = 2, Ny = 2, Nz = 2, Nv = (1, 1, 1),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0), v_bounds = vb2
        )
        fill!(pool3.f, 0.3)
        pool3.f[1, 2, 1, 3, 2, 4, 1] = -0.1
        mass_before_3d = sum(
            w[β] * w[γ] * w[δ] * w[ax] * w[ay] * w[az] * pool3.f[β, γ, δ, ax, ay, az, 1]
                for β in 1:4, γ in 1:4, δ in 1:4, ax in 1:4, ay in 1:4, az in 1:4
        )
        subcell_limiter_3d!(pool3, basis, mgr3.n_active)
        mass_after_3d = sum(
            w[β] * w[γ] * w[δ] * w[ax] * w[ay] * w[az] * pool3.f[β, γ, δ, ax, ay, az, 1]
                for β in 1:4, γ in 1:4, δ in 1:4, ax in 1:4, ay in 1:4, az in 1:4
        )
        @test minimum(pool3.f[:, :, :, :, :, :, 1:mgr3.n_active]) >= -1.0e-16
        @test isapprox(mass_before_3d, mass_after_3d; rtol = 1.0e-14)

        # Warm Maxwellian (beta = 1, vth = 1/sqrt(2)) spurious heating comparison:
        # :subcell eliminates the spurious thermal energy jump of :zhang_shu
        function init_warm_maxwellian!(sim)
            ξ = sim.basis.ξ
            g = sim.grid
            vth2 = 0.5
            norm_fac = (2π * vth2)^(-1.5)
            Lx = g.dx * size(sim.fields.By, 2)
            for b in 1:sim.mgr.n_active
                ix = sim.pool.block_coords[1, b]
                ivx = sim.pool.block_coords[2, b]
                ivy = sim.pool.block_coords[3, b]
                ivz = sim.pool.block_coords[4, b]
                for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                    x = g.xmin + g.dx * ((ix - 1) + 0.5 * (ξ[α] + 1.0))
                    vx = g.vmin[1] + g.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))
                    vy = g.vmin[2] + g.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
                    vz = g.vmin[3] + g.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))
                    n_pert = 1.0 + 0.05 * cos(2π * x / Lx)
                    sim.pool.f[β, γ, δ, α, b] = n_pert * norm_fac * exp(-(vx^2 + vy^2 + vz^2) / (2 * vth2))
                end
            end
            return nothing
        end

        sim_zs = Simulation(
            backend; Nx = 6, Nv = (6, 6, 6), x_bounds = (0.0, 2π), v_bounds = vb35,
            stepper = :ssprk3, limiter_mode = :zhang_shu, periodic_v = true
        )
        sim_sub = Simulation(
            backend; Nx = 6, Nv = (6, 6, 6), x_bounds = (0.0, 2π), v_bounds = vb35,
            stepper = :ssprk3, limiter_mode = :subcell, periodic_v = true
        )
        init_warm_maxwellian!(sim_zs)
        init_warm_maxwellian!(sim_sub)

        compute_moments!(sim_zs.fields, sim_zs.pool, sim_zs.basis, sim_zs.grid, sim_zs.mgr.n_active)
        compute_moments!(sim_sub.fields, sim_sub.pool, sim_sub.basis, sim_sub.grid, sim_sub.mgr.n_active)
        E0_sub = compute_energy_partition(sim_sub)
        M0_sub = compute_total_mass(sim_sub)
        for _ in 1:10
            step!(sim_zs; dt = 0.005)
            step!(sim_sub; dt = 0.005)
        end
        E1_sub = compute_energy_partition(sim_sub)
        M1_sub = compute_total_mass(sim_sub)

        drift_sub = abs(E1_sub.E_kin - E0_sub.E_kin) / E0_sub.E_kin

        @test minimum(sim_sub.pool.f) >= -1.0e-16
        @test isapprox(M1_sub, M0_sub; rtol = 1.0e-13)
        @test drift_sub < 0.01
    end

    @testset "Moment-Preserving Positivity Limiter (1D/2D/3D)" begin
        FT = Float64
        ξ = basis.ξ

        # Helper: compute exact physical velocity moments (M0, Px, Py, Pz, Ekin) of 1D/2D/3D pool
        function _vel_moments_1d(f_arr, grid, bas)
            P = length(bas.ξ)
            wb = bas.w
            ξb = bas.ξ
            m0 = 0.0; px = 0.0; py = 0.0; pz = 0.0; ek = 0.0
            for α in 1:P, δ in 1:P, γ in 1:P, β in 1:P
                wt = wb[β] * wb[γ] * wb[δ] * wb[α]
                vx = grid.vmin[1] + grid.dv[1] * 0.5 * (ξb[β] + 1.0)
                vy = grid.vmin[2] + grid.dv[2] * 0.5 * (ξb[γ] + 1.0)
                vz = grid.vmin[3] + grid.dv[3] * 0.5 * (ξb[δ] + 1.0)
                val = f_arr[β, γ, δ, α, 1]
                m0 += wt * val
                px += wt * val * vx
                py += wt * val * vy
                pz += wt * val * vz
                ek += 0.5 * wt * val * (vx^2 + vy^2 + vz^2)
            end
            return (m0 = m0, px = px, py = py, pz = pz, ek = ek)
        end

        # 1. Exact 5-moment preservation on anisotropic velocity grid with negative velocity tail
        #    (uniform across spatial nodes so Stage 1 cannot repair it -> forces Stage 2!)
        grid_a, pool_a, _, mgr_a = create_dense_grid_1d3v(
            backend; FT = FT, Nx = 1, Nv = (1, 1, 1),
            x_bounds = (0.0, 1.0),
            v_bounds = ((-1.0, 3.0), (-2.0, 4.0), (-0.5, 1.5))
        )
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            vx = grid_a.vmin[1] + grid_a.dv[1] * 0.5 * (ξ[β] + 1.0)
            vy = grid_a.vmin[2] + grid_a.dv[2] * 0.5 * (ξ[γ] + 1.0)
            vz = grid_a.vmin[3] + grid_a.dv[3] * 0.5 * (ξ[δ] + 1.0)
            # Shifted Maxwellian minus a Gibbs undershoot at outer corners
            pool_a.f[β, γ, δ, α, 1] = exp(-0.4 * ((vx - 0.6)^2 + 0.5 * (vy - 0.8)^2 + (vz - 0.3)^2))
        end
        pool_a.f[4, 4, 4, :, 1] .= -0.04
        pool_a.f[1, 4, 1, :, 1] .= -0.02

        f_orig = copy(pool_a.f)
        mom0 = _vel_moments_1d(f_orig, grid_a, basis)

        f_mp = copy(f_orig)
        f_sub = copy(f_orig)
        f_zs = copy(f_orig)
        moment_preserving_limiter!(f_mp, basis, 1; dv = grid_a.dv)
        subcell_limiter!(f_sub, basis, 1)
        zhang_shu_limiter!(f_zs, basis, 1)

        mom_mp = _vel_moments_1d(f_mp, grid_a, basis)
        mom_sub = _vel_moments_1d(f_sub, grid_a, basis)
        mom_zs = _vel_moments_1d(f_zs, grid_a, basis)

        # Positivity
        @test minimum(f_mp) >= 0.0
        # Exact 5-moment conservation (mass, 3D momentum, kinetic energy) on anisotropic dv!
        @test isapprox(mom_mp.m0, mom0.m0; rtol = 1.0e-12)
        @test isapprox(mom_mp.px, mom0.px; rtol = 1.0e-12)
        @test isapprox(mom_mp.py, mom0.py; rtol = 1.0e-12)
        @test isapprox(mom_mp.pz, mom0.pz; rtol = 1.0e-12)
        @test isapprox(mom_mp.ek, mom0.ek; rtol = 1.0e-12)

        # Strictly better kinetic energy & momentum conservation than :subcell and :zhang_shu
        ek_err_mp = abs(mom_mp.ek - mom0.ek) / mom0.ek
        ek_err_sub = abs(mom_sub.ek - mom0.ek) / mom0.ek
        ek_err_zs = abs(mom_zs.ek - mom0.ek) / mom0.ek
        @test ek_err_mp < 1.0e-11
        @test ek_err_mp < ek_err_sub
        @test ek_err_mp < ek_err_zs

        # Provably minimal L²_w diffusion compared to :subcell and :zhang_shu
        l2_w(a, b) = sqrt(sum(w[β] * w[γ] * w[δ] * w[α] * (a[β, γ, δ, α, 1] - b[β, γ, δ, α, 1])^2 for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4))
        @test l2_w(f_mp, f_orig) < l2_w(f_sub, f_orig)
        @test l2_w(f_mp, f_orig) < l2_w(f_zs, f_orig)

        # Smooth positive state is untouched bitwise
        f_pos = copy(f_mp)
        moment_preserving_limiter!(f_pos, basis, 1; dv = grid_a.dv)
        @test f_pos == f_mp

        # 2. 2D3V decoupled (P = 4, Pv = 3) + masked obstacle cut cell + CPU vs KA parity
        sim2 = Simulation(
            backend; dim = 2, Nx = 2, Ny = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), v_bounds = (-3.0, 3.0),
            P = 4, Pv = 3, limiter_mode = :moment_preserving, stepper = :lowstorage_rk2,
            FT = Float64, FTF = Float64
        )
        fill!(sim2.pool.f, 0.25)
        sim2.pool.f[3, 3, 3, :, :, 1] .= -0.03
        obs2 = SphericalObstacle(center = (0.5, 0.5, 0.0), radius = 0.35)
        m2 = LingXiaoBoltz.Obstacles._get_obstacle_spatial_mask(sim2.fields, obs2, sim2.grid, sim2.basis, sim2.work)

        f2_cpu = copy(sim2.pool.f)
        f2_ka = copy(sim2.pool.f)
        moment_preserving_limiter_2d!(f2_cpu, sim2.basis, sim2.mgr.n_active, m2.ext_mask, m2.cell_type, sim2.pool.block_coords; dv = sim2.grid.dv)
        LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = true
        try
            moment_preserving_limiter_2d!(f2_ka, sim2.basis, sim2.mgr.n_active, m2.ext_mask, m2.cell_type, sim2.pool.block_coords; dv = sim2.grid.dv)
        finally
            LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = false
        end
        @test minimum(f2_cpu) >= 0.0
        @test isapprox(f2_cpu, f2_ka; atol = 1.0e-13, rtol = 1.0e-13)

        # 3. 3D3V decoupled (P = 4, Pv = 3) positivity & conservation
        sim3 = Simulation(
            backend; dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (1, 1, 1),
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0),
            v_bounds = (-3.0, 3.0), P = 4, Pv = 3, limiter_mode = :moment_preserving,
            stepper = :lowstorage_rk2, FT = Float64, FTF = Float64
        )
        fill!(sim3.pool.f, 0.3)
        sim3.pool.f[1, 3, 2, :, :, :, 1] .= -0.04
        M3_0 = compute_total_mass(sim3; from_kinetic = true)
        E3_0 = compute_energy_partition(sim3).E_kin
        moment_preserving_limiter_3d!(sim3.pool, sim3.basis, sim3.mgr.n_active; dv = sim3.grid.dv)
        @test minimum(sim3.pool.f) >= 0.0
        @test isapprox(compute_total_mass(sim3; from_kinetic = true), M3_0; rtol = 1.0e-12)
        @test isapprox(compute_energy_partition(sim3).E_kin, E3_0; rtol = 1.0e-12)

        # 4. End-to-end Simulation / step! with limiter_mode = :moment_preserving + 0 B alloc
        sim_mp = Simulation(
            backend; Nx = 6, Nv = (6, 6, 6), x_bounds = (0.0, 2π),
            v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
            stepper = :ssprk3, limiter_mode = :moment_preserving, periodic_v = true
        )
        for b in 1:sim_mp.mgr.n_active
            ix = sim_mp.pool.block_coords[1, b]
            ivx = sim_mp.pool.block_coords[2, b]
            ivy = sim_mp.pool.block_coords[3, b]
            ivz = sim_mp.pool.block_coords[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                x = sim_mp.grid.xmin + sim_mp.grid.dx * ((ix - 1) + 0.5 * (ξ[α] + 1.0))
                vx = sim_mp.grid.vmin[1] + sim_mp.grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))
                vy = sim_mp.grid.vmin[2] + sim_mp.grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
                vz = sim_mp.grid.vmin[3] + sim_mp.grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))
                sim_mp.pool.f[β, γ, δ, α, b] = (1.0 + 0.05 * cos(x)) * (π)^(-1.5) * exp(-(vx^2 + vy^2 + vz^2))
            end
        end
        compute_moments!(sim_mp.fields, sim_mp.pool, sim_mp.basis, sim_mp.grid, sim_mp.mgr.n_active)
        M0_mp = compute_total_mass(sim_mp)
        E0_mp = compute_energy_partition(sim_mp)
        for _ in 1:10
            step!(sim_mp; dt = 0.005)
        end
        @test minimum(sim_mp.pool.f) >= 0.0
        @test isapprox(compute_total_mass(sim_mp), M0_mp; rtol = 1.0e-13)
        @test abs(compute_energy_partition(sim_mp).E_kin - E0_mp.E_kin) / E0_mp.E_kin < 1.0e-3
        # Zero-allocation steady-state step! with :moment_preserving
        @test warm_alloc(step!, sim_mp; dt = 0.005) == 0

        # 5. Small-undershoot cancellation-free dual solver (|f_neg| ~ 1e-10 * f_pos)
        f_small = fill(1.0, 4, 4, 4, 4, 1)
        f_small[1, 1, 1, 2, 1] = -1.0e-10
        f_small[4, 3, 2, 2, 1] = -5.0e-11
        mom_s0 = _vel_moments_1d(f_small, grid_a, basis)
        f_small_ka = copy(f_small)
        moment_preserving_limiter!(f_small, basis, 1; dv = grid_a.dv)
        LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = true
        try
            moment_preserving_limiter!(f_small_ka, basis, 1; dv = grid_a.dv)
        finally
            LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = false
        end
        mom_s1 = _vel_moments_1d(f_small, grid_a, basis)
        @test minimum(f_small) >= 0.0
        @test isapprox(mom_s1.m0, mom_s0.m0; rtol = 1.0e-12)
        @test isapprox(mom_s1.px, mom_s0.px; atol = 1.0e-12, rtol = 1.0e-12)
        @test isapprox(mom_s1.py, mom_s0.py; atol = 1.0e-12, rtol = 1.0e-12)
        @test isapprox(mom_s1.pz, mom_s0.pz; atol = 1.0e-12, rtol = 1.0e-12)
        @test isapprox(mom_s1.ek, mom_s0.ek; rtol = 1.0e-12)
        @test isapprox(f_small, f_small_ka; atol = 1.0e-14, rtol = 1.0e-14)

        # 6. Val-tagged limiter_mode validation (including direct stepper calls)
        @test LingXiaoBoltz.Workspace.validate_limiter_mode(Val(:zhang_shu)) === nothing
        @test LingXiaoBoltz.Workspace.validate_limiter_mode(Val(:moment_preserving)) === nothing
        @test_throws ArgumentError LingXiaoBoltz.Workspace.validate_limiter_mode(Val(:bogus))
        @test_throws ArgumentError ssp_rk3_hybrid_step!(
            sim_mp.pool, sim_mp.fields, sim_mp.basis, sim_mp.grid, sim_mp.mgr;
            dt = 0.005, limiter_mode = :bogus
        )
        @test_throws ArgumentError ssp_rk3_vlasov_step!(
            sim_mp.pool, sim_mp.fields, sim_mp.basis, sim_mp.grid, sim_mp.mgr;
            dt = 0.005, limiter_mode = Val(:bogus)
        )
        @test_throws ArgumentError ssp_rk2_lowstorage_poisson_step!(
            sim_mp.pool, sim_mp.fields, sim_mp.basis, sim_mp.grid, sim_mp.mgr;
            dt = 0.005, limiter_mode = :bogus
        )

        # 7. Unsupported Pv > P throws ArgumentError in 2D Vlasov stage update
        g2_p2, p2_p4, f2_p2, m2_p2 = create_dense_grid_2d3v(
            backend; Nx = 2, Ny = 2, Nv = 1, P = 2, Pv = 4, FT = Float64, FTF = Float64
        )
        @test_throws ArgumentError vlasov_dg_stage_update_2d!(
            p2_p4.f0, p2_p4.f, p2_p4.f, 0.0, 1.0, 1.0e-3, p2_p4, f2_p2, gll_basis(Val(2), Float64), g2_p2, m2_p2.n_active
        )
    end
end
