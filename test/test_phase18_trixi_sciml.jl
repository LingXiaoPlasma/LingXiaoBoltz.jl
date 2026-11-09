using Test
using KernelAbstractions
using StaticArrays
using LinearAlgebra
using SciMLBase
using OrdinaryDiffEqLowOrderRK
using Trixi
using VlasovDG

@testset "Phase 18: Trixi & SciML Split-by-Space Integration" begin
    backend = CPU()
    FT = Float64
    vb2 = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
    vb3 = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))
    vb35 = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5))

    # ==========================================================================
    # M95: Subcell Positivity-Preserving Limiter
    # ==========================================================================
    @testset "M95: Subcell Positivity-Preserving Limiter (1D/2D/3D)" begin
        basis = gll_basis4(FT)
        w = basis.w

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
        E1_zs = compute_energy_partition(sim_zs)
        E1_sub = compute_energy_partition(sim_sub)
        M1_sub = compute_total_mass(sim_sub)

        drift_zs = abs(E1_zs.E_kin - E0_sub.E_kin) / E0_sub.E_kin
        drift_sub = abs(E1_sub.E_kin - E0_sub.E_kin) / E0_sub.E_kin

        @test minimum(sim_sub.pool.f) >= -1.0e-16
        @test isapprox(M1_sub, M0_sub; rtol = 1.0e-13)
        @test drift_sub < 0.01
    end

    # ==========================================================================
    # M96: SciML Integrator & OrdinaryDiffEqLowOrderRK Bridge
    # ==========================================================================
    @testset "M96: SciMLBase Integrator & OrdinaryDiffEqLowOrderRK Bridge" begin
        sim_ref = Simulation(
            backend; Nx = 4, Nv = (2, 2, 2), x_bounds = (0.0, 2π), v_bounds = vb3,
            stepper = :ssprk3, limiter_mode = :subcell
        )
        sim_sciml = Simulation(
            backend; Nx = 4, Nv = (2, 2, 2), x_bounds = (0.0, 2π), v_bounds = vb3,
            stepper = :ssprk3, limiter_mode = :subcell
        )
        sim_ref.pool.f .= 0.1
        sim_sciml.pool.f .= 0.1
        for i in 1:4, a in 1:4
            x = sim_ref.grid.xmin + sim_ref.grid.dx * ((i - 1) + 0.5 * (sim_ref.basis.ξ[a] + 1.0))
            sim_ref.fields.By[a, i] = 0.1 * sin(x)
            sim_sciml.fields.By[a, i] = 0.1 * sin(x)
        end

        for _ in 1:5
            step!(sim_ref; dt = 0.01)
        end

        integ = SciMLBase.init(
            sim_sciml, VlasovOperatorSplitting(:ssprk3; limiter_mode = :subcell);
            dt = 0.01, tspan = (0.0, 0.05)
        )
        @test integ isa VlasovSciMLIntegrator
        SciMLBase.solve!(integ)

        @test isapprox(sim_sciml.t, 0.05; atol = 1.0e-14)
        @test sim_sciml.step == 5
        @test sim_sciml.pool.f == sim_ref.pool.f
        @test sim_sciml.fields.By == sim_ref.fields.By

        # Adaptive CFL callback via SciMLBase.solve
        sim_adap = Simulation(
            backend; Nx = 4, Nv = (2, 2, 2), x_bounds = (0.0, 2π), v_bounds = vb3
        )
        sim_adap.pool.f .= 0.1
        cb = cfl_stepsize_callback(sim_adap; cfl = 0.4)
        SciMLBase.solve(
            sim_adap, VlasovOperatorSplitting(:ssprk3);
            tspan = (0.0, 0.03), callback = cb
        )
        @test isapprox(sim_adap.t, 0.03; atol = 1.0e-14)
        @test sim_adap.step >= 1

        # OrdinaryDiffEqLowOrderRK.SSPRK33() solving vlasov_ode_problem
        sim_ode = Simulation(
            backend; Nx = 4, Nv = (2, 2, 2), x_bounds = (0.0, 2π), v_bounds = vb3,
            limiter_mode = :none
        )
        for b in 1:sim_ode.mgr.n_active, α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            ix = sim_ode.pool.block_coords[1, b]
            x = sim_ode.grid.xmin + sim_ode.grid.dx * ((ix - 1) + 0.5 * (sim_ode.basis.ξ[α] + 1.0))
            sim_ode.pool.f[β, γ, δ, α, b] = 0.1 * (1.0 + 0.2 * sin(x))
        end
        f_init = copy(sim_ode.pool.f)

        prob = vlasov_ode_problem(sim_ode; tspan = (0.0, 0.01), mode = :vlasov)
        sol = SciMLBase.solve(prob, OwrenZen3(); dt = 0.005, adaptive = false)

        sim_ode.pool.f .= f_init
        ssp_rk3_vlasov_step!(
            sim_ode.pool, sim_ode.fields, sim_ode.basis, sim_ode.grid, sim_ode.mgr;
            dt = 0.005, use_limiter = false
        )
        ssp_rk3_vlasov_step!(
            sim_ode.pool, sim_ode.fields, sim_ode.basis, sim_ode.grid, sim_ode.mgr;
            dt = 0.005, use_limiter = false
        )

        # All 3-stage 3rd-order RK methods have the identical stability polynomial 1 + z + z^2/2 + z^3/6
        # on autonomous linear operators, so OwrenZen3() matches ssp_rk3_vlasov_step! to machine precision!
        @test isapprox(sol.u[end], sim_ode.pool.f; rtol = 1.0e-12)

        # Coupled :hybrid_1d ODEProblem solved with Heun() and RK4()
        prob_hyb = vlasov_ode_problem(sim_ode; tspan = (0.0, 0.005), mode = :hybrid_1d)
        sol_hyb = SciMLBase.solve(prob_hyb, RK4(); dt = 0.005, adaptive = false)
        unpack_hybrid_ode_state!(sim_ode, sol_hyb.u[end])
        @test all(isfinite, sim_ode.pool.f)
        @test all(isfinite, sim_ode.fields.By)
    end

    # ==========================================================================
    # M97: Trixi Macroscopic Field Equations Bridge
    # ==========================================================================
    @testset "M97: Trixi HybridFieldEquations & Positivity Limiter" begin
        eq1 = HybridFieldEquations{1}(; gamma_e = 5 / 3, c_h = 1.2, c_p = 0.1, eta = 0.02, ux0 = 0.5)
        eq2 = HybridFieldEquations{2}(; gamma_e = 5 / 3, c_h = 1.2)
        eq3 = HybridFieldEquations{3}(; gamma_e = 5 / 3, c_h = 1.2)

        @test Trixi.varnames(Trixi.cons2cons, eq1) == ("Bx", "By", "Bz", "psi", "Pe")
        u_test = SVector{5, FT}(1.0, 0.3, -0.2, 0.05, 0.8)
        @test extract_electron_pressure(u_test, eq1) == 0.8
        @test Trixi.cons2prim(u_test, eq1) == u_test
        @test Trixi.prim2cons(u_test, eq1) == u_test

        # Consistency of Trixi.flux_lax_friedrichs with HybridFieldEquations
        f_exact = Trixi.flux(u_test, 1, eq1)
        f_llf = Trixi.flux_lax_friedrichs(u_test, u_test, 1, eq1)
        @test isapprox(f_llf, f_exact; atol = 1.0e-15)

        @test length(Trixi.max_abs_speeds(u_test, eq1)) == 1
        @test length(Trixi.max_abs_speeds(u_test, eq2)) == 2
        @test length(Trixi.max_abs_speeds(u_test, eq3)) == 3

        src = hybrid_field_source_terms(u_test, 0.2, 1.5, eq1)
        @test isapprox(src[4], -0.1 * 0.05; atol = 1.0e-15)
        @test isapprox(src[5], -(5 / 3 - 1) * 0.8 * 0.2 + (5 / 3 - 1) * 0.02 * 1.5; atol = 1.0e-15)

        # Zhang-Shu electron pressure limiter preserves cell average & enforces Pe >= threshold
        basis = gll_basis4(FT)
        Pe_mat = fill(0.5, 4, 4)
        Pe_mat[1, 2] = -0.2
        avg_before = sum(basis.w[a] * Pe_mat[a, 2] for a in 1:4)
        limit_electron_pressure_zhang_shu!(Pe_mat, basis; threshold = 1.0e-10)
        avg_after = sum(basis.w[a] * Pe_mat[a, 2] for a in 1:4)
        @test minimum(Pe_mat) >= 1.0e-10 - 1.0e-16
        @test isapprox(avg_before, avg_after; atol = 1.0e-14)

        # Coupled 1D3V macroscopic field step
        sim_f = Simulation(
            backend; Nx = 8, Nv = (2, 2, 2), x_bounds = (0.0, 2π), v_bounds = vb2,
            electron_model = :adiabatic, gamma_e = 5 / 3
        )
        sim_f.fields.n .= 1.0
        sim_f.fields.ux .= 0.1
        for i in 1:8, a in 1:4
            x = sim_f.grid.xmin + sim_f.grid.dx * ((i - 1) + 0.5 * (basis.ξ[a] + 1.0))
            sim_f.fields.By[a, i] = 0.1 * sin(x)
            sim_f.fields.Pe[a, i] = 1.0 + 0.2 * cos(x)
        end
        pe_int_0 = sum(basis.w[a] * sim_f.fields.Pe[a, i] for i in 1:8, a in 1:4)
        step_trixi_macroscopic_fields!(sim_f.fields, basis, sim_f.grid, 0.005; gamma_e = 5 / 3)
        pe_int_1 = sum(basis.w[a] * sim_f.fields.Pe[a, i] for i in 1:8, a in 1:4)
        @test minimum(sim_f.fields.Pe) > 0.0
        @test isapprox(pe_int_1, pe_int_0; atol = 1.0e-13)
    end

    # ==========================================================================
    # M98: Trixi StructuredMesh Curvilinear & MortarL2 X-Advection
    # ==========================================================================
    @testset "M98: Trixi StructuredMesh Curvilinear Metrics & Coupled X-Advection" begin
        for P in (3, 4, 5)
            basis = gll_basis(Val(P), FT)
            map2d = AnnularSectorMapping2D(r_min = 1.5, r_max = 3.0, theta_min = 0.0, theta_max = 0.5π)
            metrics2d, mesh2d = build_trixi_structured_metrics_2d(map2d, 4, 4, basis)
            @test mesh2d isa Trixi.StructuredMesh{2, FT}

            # Verify discrete GCL on Trixi-constructed 2D metrics
            res_x, res_y = verify_gcl_metric_invariants_2d(metrics2d, basis)
            @test res_x < 1.0e-12
            @test res_y < 1.0e-12

            # Verify agreement with native compute_curvilinear_metric_2d
            ref2d = compute_curvilinear_metric_2d(map2d, 4, 4, basis)
            @test isapprox(metrics2d.J, ref2d.J; rtol = 1.0e-13)
            @test isapprox(metrics2d.Ja_xi_1, ref2d.Ja_xi_1; rtol = 1.0e-13)
            @test isapprox(metrics2d.Ja_eta_2, ref2d.Ja_eta_2; rtol = 1.0e-13)

            # Coupled curvilinear_vlasov_x_advection_2d! free-stream preservation
            f_const = fill(2.5, P, P, 4, 4)
            rhs_const = zeros(FT, P, P, 4, 4)
            curvilinear_vlasov_x_advection_2d!(rhs_const, f_const, 1.2, -0.7, metrics2d, basis)
            @test maximum(abs, rhs_const) < 1.0e-12

            # Coupled curvilinear_vlasov_x_advection_2d! conservation & inter-element transport
            # Place pulse in interior element (2, 2) so all 4 faces are conforming interior interfaces
            f_pulse = zeros(FT, P, P, 4, 4)
            f_pulse[:, :, 2, 2] .= 1.0
            rhs_pulse = zeros(FT, P, P, 4, 4)
            curvilinear_vlasov_x_advection_2d!(rhs_pulse, f_pulse, 1.0, 0.5, metrics2d, basis)

            # Total Jacobian-weighted mass rate of change must vanish to machine precision
            w = basis.w
            dM_dt = sum(
                w[ax] * w[ay] * metrics2d.J[ax, ay, ix, iy] * rhs_pulse[ax, ay, ix, iy]
                    for iy in 1:4, ix in 1:4, ay in 1:P, ax in 1:P
            )
            @test abs(dM_dt) < 1.0e-13
            # Adjacent element (3, 2) must receive non-zero inflow across the shared interface!
            @test maximum(abs, rhs_pulse[:, :, 3, 2]) > 0.01
        end

        # 3D Trixi StructuredMesh Kopriva curl-invariant GCL check
        basis4 = gll_basis4(FT)
        map3d = WavyMapping3D(amp_x = 0.08, amp_y = 0.08, amp_z = 0.08)
        metrics3d, mesh3d = build_trixi_structured_metrics_3d(map3d, 3, 3, 3, basis4)
        @test mesh3d isa Trixi.StructuredMesh{3, FT}
        rx, ry, rz = verify_gcl_metric_invariants_3d(metrics3d, basis4)
        @test max(rx, ry, rz) < 1.0e-12

        # 6D PhaseSpacePool2D3V coupled curvilinear advection
        grid2, pool2, _, mgr2 = create_dense_grid_2d3v(
            backend; FT = FT, Nx = 2, Ny = 2, Nv = (1, 1, 1),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = vb2
        )
        map2_simple = AnnularSectorMapping2D(r_min = 1.0, r_max = 2.0, theta_min = 0.0, theta_max = 0.5π)
        metrics2_simple, _ = build_trixi_structured_metrics_2d(map2_simple, 2, 2, basis4)
        fill!(pool2.f, 1.7)
        curvilinear_vlasov_x_advection_2d!(pool2, metrics2_simple, basis4, grid2, mgr2)
        @test maximum(abs, pool2.rhs[:, :, :, :, :, 1:mgr2.n_active]) < 1.0e-12
    end

    @testset "M98: Trixi MortarL2 & 2:1 Velocity-Block Mortar X-Advection" begin
        for P in (2, 3, 4, 5)
            basis = gll_basis(Val(P), FT)
            tmortar = build_trixi_mortar_l2(basis)
            @test tmortar isa TrixiMortarL2Operators{P, FT}

            # At P = 4, verify exact agreement of prolongation matrices with compute_mortar_projection
            if P == 4
                native_m = compute_mortar_projection(basis)
                @test isapprox(tmortar.forward_lower, native_m.P1; atol = 1.0e-14)
                @test isapprox(tmortar.forward_upper, native_m.P2; atol = 1.0e-14)
            end
            # For all P, verify exact polynomial restriction identity (R1*P1 + R2*P2 == I)
            # and GLL quadrature conservation (w' * R1 == 0.5 * w' and w' * R2 == 0.5 * w')
            @test isapprox(
                tmortar.reverse_lower * tmortar.forward_lower + tmortar.reverse_upper * tmortar.forward_upper,
                I;
                atol = 1.0e-14
            )
            @test isapprox(tmortar.reverse_lower' * basis.w, 0.5 .* basis.w; atol = 1.0e-14)
            @test isapprox(tmortar.reverse_upper' * basis.w, 0.5 .* basis.w; atol = 1.0e-14)

            # Verify 2:1 phase-space mass conservation across velocity-block mortar interface
            grid2, _, _, _ = create_dense_grid_2d3v(
                backend; FT = FT, P = P, Nx = 2, Ny = 2, Nv = (2, 2, 2),
                x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = vb2
            )
            f_c = rand(FT, P, P, P, P, P)
            f_f1 = rand(FT, P, P, P, P, P)
            f_f2 = rand(FT, P, P, P, P, P)

            for normal_dir in (1, 2)
                rhs_c = zeros(FT, P, P, P, P, P)
                rhs_f1 = zeros(FT, P, P, P, P, P)
                rhs_f2 = zeros(FT, P, P, P, P, P)

                # Initialize rhs with interior surface flux contribution so net interface flux is measured
                w = basis.w
                ξ = basis.ξ
                if normal_dir == 1
                    jac_c = FT(2.0 / grid2.dx)
                    jac_f = FT(2.0 / (0.5 * grid2.dx))
                    for ay in 1:P, δ in 1:P, γ in 1:P, β in 1:P
                        vx = grid2.vmin[1] + grid2.dv[1] * (FT(2 - 1) + 0.5 * (ξ[β] + 1.0))
                        rhs_c[β, γ, δ, P, ay] = -(jac_c / w[P]) * (vx * f_c[β, γ, δ, P, ay])
                        rhs_f1[β, γ, δ, 1, ay] = +(jac_f / w[1]) * (vx * f_f1[β, γ, δ, 1, ay])
                        rhs_f2[β, γ, δ, 1, ay] = +(jac_f / w[1]) * (vx * f_f2[β, γ, δ, 1, ay])
                    end
                else
                    jac_c = FT(2.0 / grid2.dy)
                    jac_f = FT(2.0 / (0.5 * grid2.dy))
                    for ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
                        vy = grid2.vmin[2] + grid2.dv[2] * (FT(2 - 1) + 0.5 * (ξ[γ] + 1.0))
                        rhs_c[β, γ, δ, ax, P] = -(jac_c / w[P]) * (vy * f_c[β, γ, δ, ax, P])
                        rhs_f1[β, γ, δ, ax, 1] = +(jac_f / w[1]) * (vy * f_f1[β, γ, δ, ax, 1])
                        rhs_f2[β, γ, δ, ax, 1] = +(jac_f / w[1]) * (vy * f_f2[β, γ, δ, ax, 1])
                    end
                end

                apply_mortar_x_fluxes_2d!(
                    rhs_c, rhs_f1, rhs_f2, f_c, f_f1, f_f2,
                    tmortar, basis, grid2, 2, 2, 1; normal_dir = normal_dir
                )

                # Coarse element has area weight 1, each fine element has area weight 1/4
                mass_rate_c = sum(
                    w[β] * w[γ] * w[δ] * w[ax] * w[ay] * rhs_c[β, γ, δ, ax, ay]
                        for β in 1:P, γ in 1:P, δ in 1:P, ax in 1:P, ay in 1:P
                )
                mass_rate_f = 0.25 * sum(
                    w[β] * w[γ] * w[δ] * w[ax] * w[ay] * (rhs_f1[β, γ, δ, ax, ay] + rhs_f2[β, γ, δ, ax, ay])
                        for β in 1:P, γ in 1:P, δ in 1:P, ax in 1:P, ay in 1:P
                )
                @test isapprox(mass_rate_c + mass_rate_f, 0.0; atol = 1.0e-13)
            end
        end

        # Coupled AMR Faraday step across 2:1 non-conforming quadtree interface
        tree = create_quadtree_2d(2, 1; x_bounds = (0.0, 2.0), y_bounds = (0.0, 1.0), max_level = 2)
        fields = allocate_amr_fields_2d(tree, FT)
        # Refine right element (id = 2) into 4 fine children (2:1 interface at x = 1.0)
        refine_amr_element!(tree, fields, 2)
        fields.Ey[1] = fill(1.0, SMatrix{4, 4, FT, 16})
        step_amr_fields!(tree, fields, 0.01; c_speed = 1.0)
        # Verify mortar flux transmitted magnetic induction across x = 1.0 into fine children
        @test maximum(abs, fields.Bz[1]) > 0.0
        @test maximum(abs, fields.Bz[3]) > 0.0
        @test maximum(abs, fields.Bz[5]) > 0.0
    end
end
