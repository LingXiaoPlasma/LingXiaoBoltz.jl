# ==============================================================================
# Physics decks (Phase 16).
#
# These are *measurements*, not bands: each deck runs a well-posed linear problem,
# fits the mode frequency and growth rate, and compares them with a reference
# (analytic fluid limit, kinetic frequency shift, PlasmaBO root). The deck
# parameters and tolerances live in `test/physics/manifest.jl`.
#
# M80 provides the harness and the PlasmaBO reference bridge; the decks are added
# in M81 (`iaw`) and M82 (`pcai`).
#
# The Zhang–Shu limiter is off for these decks (`DeckSpec.use_limiter = false`).
# It is a discontinuity device: measured on the isotropic β = 1 equilibrium it
# injects +31 % kinetic energy in 24 Ω⁻¹ at P = 3 (+12 % at P = 4, +4.5 % when
# off), which swamps a few-percent linear damping rate. The limiter-on variant is
# covered by the existing shock/limiter tests.
# ==============================================================================

using Test
using LingXiaoDG
using KernelAbstractions
using LinearAlgebra

const PHYS_DIR = joinpath(@__DIR__, "physics")
include(joinpath(PHYS_DIR, "harness.jl"))
include(joinpath(PHYS_DIR, "manifest.jl"))
include(joinpath(PHYS_DIR, "reference.jl"))
include(joinpath(PHYS_DIR, "deck_iaw.jl"))
include(joinpath(PHYS_DIR, "deck_pcai.jl"))
include(joinpath(PHYS_DIR, "deck_whistler.jl"))
include(joinpath(PHYS_DIR, "deck_resistive.jl"))

@testset "Physics decks (Phase 16)" begin
    @testset "M80 deck harness" begin
        # 1. Growth/phase fit on a synthetic damped mode: exact to round-off.
        t = collect(0.0:0.005:10.0)
        A = @. exp(-0.05 * t) * cis(-0.7 * t)
        fit = fit_mode(t, A)
        @test isapprox(fit.gamma, -0.05; rtol = 1.0e-10)
        @test isapprox(fit.omega, 0.7; rtol = 1.0e-10)
        @test fit.r2_amp > 1 - 1.0e-12

        # 2. Mode projection: exact for a constant, quadrature-accurate for a sine
        #    (8 elements per wavelength; at 2 elements the GLL rule under-integrates
        #    cos² and returns 2/3 of the amplitude — that is the quadrature error,
        #    not a projection bug).
        spec = DeckSpec(;
            name = :harness, Nx = 8, P = 3, Nv = (8, 6, 6),
            x_bounds = (0.0, 16.0),
            v_bounds = ((-3.0, 3.0), (-5.0, 5.0), (-5.0, 5.0)),
            Bx = 1.0, Te = 0.0, T_par = 0.5, T_perp = 1.5
        )
        sim = build_deck(spec)
        k = 2π / (spec.x_bounds[2] - spec.x_bounds[1])
        sim.fields.n .= 1.0
        @test abs(mode_coeff(sim.fields.n, sim.basis, sim.grid, 0.0) - 1.0) < 1.0e-14
        @test abs(mode_coeff(sim.fields.n, sim.basis, sim.grid, k)) < 1.0e-14
        for ix in 1:size(sim.fields.n, 2), α in eachindex(sim.basis.ξ)
            x = sim.grid.xmin + (ix - 1) * sim.grid.dx +
                0.5 * (sim.basis.ξ[α] + 1) * sim.grid.dx
            sim.fields.n[α, ix] = 1 + 0.02 * cos(k * x)
        end
        @test isapprox(abs(mode_coeff(sim.fields.n, sim.basis, sim.grid, k)), 0.01; rtol = 1.0e-6)

        # 3. Bi-Maxwellian initialisation: T_⊥/T_∥ = 3 to the quadrature error
        #    (measured 0.03 %; the Gaussian tails are truncated at the box edge).
        sim2 = build_deck(spec)
        fill_bimaxwellian!(sim2; n0 = 1.0, T_par = 0.5, T_perp = 1.5)
        compute_moments!(sim2.fields, sim2.pool, sim2.basis, sim2.grid, sim2.mgr.n_active)
        d = pressure_anisotropy(sim2)
        box = spec.x_bounds[2] - spec.x_bounds[1]
        @test isapprox(d.T_par, 0.5; rtol = 1.0e-2)
        @test isapprox(d.T_perp / d.T_par, 3.0; rtol = 1.0e-2)
        @test isapprox(d.n / box, 1.0; rtol = 1.0e-3)  # ∫f dV = 1 over the box
    end

    @testset "M80 PlasmaBO reference translation" begin
        # The bridge must reproduce FLEKS's published PCAI value. If this fails,
        # the SI↔hybrid translation is wrong and no deck gate is trustworthy.
        root = plasmabo_pcai(;
            kd = PCAI_DECK.kd, beta_par = PCAI_DECK.beta_par,
            anisotropy = PCAI_DECK.anisotropy
        )
        @test isapprox(root.gamma, PCAI_DECK.reference.gamma_over_omegaci; rtol = 1.0e-2)
        @test isapprox(root.omega, PCAI_DECK.reference.omega_over_omegaci; rtol = 2.0e-2)
        @test isapprox(root.gamma, 0.162; rtol = 0.02)   # FLEKS deck README
    end

    @testset "M81 iaw: ion acoustic wave" begin
        ref = IAW_DECK

        # (a) cold-ion limit: ω → k c_s with c_s = √T_e
        res_cold = run_iaw(; Te = ref.Te, Ti = ref.Ti_cold, t_end = 24.0)
        hc = res_cold.hist
        Ac = [complex(x.n_amp * cos(x.n_phase), x.n_amp * sin(x.n_phase)) for x in hc]
        fc = fit_mode([x.t for x in hc], Ac; t1 = 4.0, t2 = 23.0)
        kcs = ref.kd * sqrt(ref.Te)
        @test isapprox(fc.omega / kcs, 1.0; atol = ref.tol.omega_cold)

        # (b) finite T_i: kinetic frequency upshift, still damped
        res = run_iaw(; Te = ref.Te, Ti = ref.Ti, t_end = 24.0)
        h = res.hist
        A = [complex(x.n_amp * cos(x.n_phase), x.n_amp * sin(x.n_phase)) for x in h]
        f = fit_mode([x.t for x in h], A; t1 = 4.0, t2 = 23.0)
        ratio = f.omega / fc.omega
        @test ref.tol.omega_shift[1] <= ratio <= ref.tol.omega_shift[2]
        @test f.gamma <= 0.02 * f.omega          # no exponential growth
        @test abs(f.gamma) / f.omega <= ref.tol.gamma_max

        # (c) boundedness and conservation
        @test maximum(abs, res.sim.fields.n .- 1.0) <= 3 * ref.amp
        box = res.spec.x_bounds[2] - res.spec.x_bounds[1]
        m1 = compute_total_mass(res.sim.pool, res.sim.basis, res.sim.grid, res.sim.mgr)
        # Measured 2.5e-9 over 1200 steps: the open velocity boundary leaks a
        # little, not round-off. Gate an order of magnitude above it.
        @test abs(m1 / box - 1) < 1.0e-7
        e0 = energy_budget(res_cold.sim)
        e1 = energy_budget(res.sim)
        @test isfinite(e0.E_tot) && isfinite(e1.E_tot)

        println(
            "  iaw: ω_cold/(k c_s) = ", round(fc.omega / kcs, digits = 4),
            "  ω_kin/ω_cold = ", round(ratio, digits = 4),
            "  γ_kin/ω = ", round(f.gamma / f.omega, digits = 5),
        )
    end

    @testset "M82 pcai: proton cyclotron anisotropy instability" begin
        ref = PCAI_DECK
        res = run_pcai(; t_end = 30.0)
        h = res.hist
        ts = [x.t for x in h]
        bperp = [hypot(x.ap, x.am) for x in h]
        aplus = complex.([x.ap_re for x in h], [x.ap_im for x in h])
        f = fit_mode(ts, aplus; t1 = 6.0, t2 = 28.0)

        # (a) growth rate AND oscillation frequency against the PlasmaBO / FLEKS root.
        # Fitting the complex mode (rather than only its magnitude) is important: a
        # magnitude-only fit hides branch mixing and cannot check omega.
        gamma_ref = ref.reference.gamma_over_omegaci
        omega_ref = ref.reference.omega_over_omegaci
        @test isapprox(f.gamma, gamma_ref; rtol = ref.tol.gamma_rel)
        @test isapprox(f.omega, omega_ref; rtol = 0.05)
        @test f.r2_amp >= ref.tol.r2_min
        @test bperp[end] / bperp[1] >= ref.tol.amp_growth_min
        println(
            "  pcai: γ/Ω_ci = ", round(f.gamma, digits = 4), " (ref ",
            round(gamma_ref, digits = 4), "), ω/Ω_ci = ", round(f.omega, digits = 4),
            " (ref ", round(omega_ref, digits = 4), "), r² = ", round(f.r2_amp, digits = 4),
            ", growth ×", round(bperp[end] / bperp[1], digits = 1),
        )

        # (b) left-hand polarisation only
        @test h[end].am / h[end].ap <= ref.tol.helicity_max

        # (c) the wave energy comes out of T_⊥; total energy is conserved
        @test res.diag1.T_perp < res.diag0.T_perp
        @test isapprox(res.diag1.T_par, res.diag0.T_par; rtol = 0.02)
        @test abs(res.budget1.E_tot / res.budget0.E_tot - 1) <= ref.tol.energy_rel
        @test h[end].ap / res.sim.grid.Bx < 0.3   # still linear at the end

        # (d) isotropic control: same seed, no instability
        res_iso = run_pcai(; isotropic = true, t_end = 30.0)
        h_iso = res_iso.hist
        growth_iso = hypot(h_iso[end].ap, h_iso[end].am) /
            hypot(h_iso[1].ap, h_iso[1].am)
        @test growth_iso <= ref.tol.control_growth_max
        println("  pcai isotropic control: growth ×", round(growth_iso, digits = 2))
    end

    @testset "M82 field operator and equilibrium controls" begin
        # A frozen, zero-velocity field test isolates Ohm + Faraday from the Vlasov
        # ions. With u = 0 the operator gives A_+(t) ∝ exp(-iωt), ω = -k²; this is
        # NOT the full Hall-MHD ion-cyclotron branch (which requires evolving ions).
        for Nx in (8, 16)
            k = 2π / 10.5
            grid, pool, fields, mgr = create_dense_grid_1d3v(
                CPU(); Nx = Nx, Nv = (2, 2, 2), x_bounds = (0.0, 10.5),
                v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                Bx = 1.0, FT = Float64, FTF = Float64, P = 3,
                periodic_x = true, periodic_v = false
            )
            basis = gll_basis(Val(3), Float64)
            fields.n .= 1.0
            fields.ux .= 0.0
            fields.uy .= 0.0
            fields.uz .= 0.0
            for ix in 1:Nx, α in 1:3
                x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (basis.ξ[α] + 1) * grid.dx
                fields.By[α, ix] = 1.0e-6 * cos(k * x)
                fields.Bz[α, ix] = 1.0e-6 * sin(k * x)
            end
            ts = Float64[]
            aa = ComplexF64[]
            for s in 0:500
                s > 0 && solve_fields_subcycled!(
                    fields, basis, grid.dx_inv, 0.02;
                    n_sub = 3, periodic = true
                )
                if s % 10 == 0
                    ap, _ = helicity(fields.By, fields.Bz, basis, grid, k)
                    push!(ts, s * 0.02)
                    push!(aa, ap)
                end
            end
            f = fit_mode(ts, aa; t1 = 1.0, t2 = 10.0)
            @test isapprox(f.omega, -k^2; rtol = 0.01)
            @test abs(f.gamma) < 1.0e-6
        end

        # A uniform anisotropic equilibrium is an exact Vlasov equilibrium. At P = 4
        # the discrete system preserves it to sub-percent accuracy, unlike the
        # low-order long-time run; this separates background error from wave physics.
        spec = DeckSpec(;
            name = :pcai_equilibrium, Nx = 4, P = 4, Nv = (12, 8, 8),
            x_bounds = (0.0, 10.5),
            v_bounds = ((-3.0, 3.0), (-5.0, 5.0), (-5.0, 5.0)),
            Bx = 1.0, Te = 0.0, T_par = 0.5, T_perp = 1.5,
            dt = 0.02, t_end = 5.0
        )
        sim = build_deck(spec)
        fill_bimaxwellian!(sim; T_par = 0.5, T_perp = 1.5)
        compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
        compute_ohm_electric_field!(sim.fields, sim.basis, sim.grid.dx_inv; periodic = true)
        e0 = energy_budget(sim)
        for _ in 1:250
            step!(sim; dt = spec.dt, apply_limiter = false)
        end
        d = pressure_anisotropy(sim)
        e1 = energy_budget(sim)
        @test isapprox(d.T_perp / d.T_par, 3.0; atol = 0.01)
        @test abs(e1.E_tot / e0.E_tot - 1) < 0.002
    end

    @testset "M83 whistler: right-hand Hall dispersion & electron inertia" begin
        wspec = WHISTLER_DECK
        kds = physics_tier() === :full ? wspec.kds_full : wspec.kds_ci
        omegas_meas = Float64[]
        for kd in kds
            res = run_whistler(; kd = kd, beta = wspec.beta, amp = wspec.amp)
            @test isapprox(res.fit.omega, res.ref.omega; rtol = wspec.tol.omega_rel)
            @test abs(res.fit.gamma) / res.fit.omega <= wspec.tol.gamma_over_omega_max
            @test res.hist[end].ap / res.hist[end].am <= wspec.tol.helicity_max
            push!(omegas_meas, res.fit.omega)
            println(
                "  whistler (kd = ", round(kd, digits = 3), "): ω/Ω_ci = ",
                round(res.fit.omega, digits = 4), " (ref ",
                round(res.ref.omega, digits = 4), "), γ/ω = ",
                round(res.fit.gamma / res.fit.omega, digits = 5)
            )
        end
        # Quadratic dispersion check: ω/k increases monotonically with k
        @test omegas_meas[end] / kds[end] > omegas_meas[1] / kds[1]

        # Finite electron inertia (electron_model = :inertial): down-shifts ω(k, m_e)
        kd_in = kds[end]
        me_test = wspec.electron_mass_test
        res_in = run_whistler(;
            kd = kd_in, beta = wspec.beta, amp = wspec.amp, electron_mass = me_test
        )
        @test res_in.fit.omega < omegas_meas[end]
        @test isapprox(res_in.fit.omega, res_in.ref.omega; rtol = wspec.tol.omega_rel)
        println(
            "  whistler inertial (kd = ", round(kd_in, digits = 3),
            ", m_e = ", me_test, "): ω/Ω_ci = ",
            round(res_in.fit.omega, digits = 4), " (ref ",
            round(res_in.ref.omega, digits = 4), ")"
        )
    end

    @testset "M84 adiabatic IAW, resistive diffusion, bipolar & zerocurrent" begin
        # 1. Adiabatic electron closure on cold-ion IAW: ω_ad / ω_iso ≈ √γ_e = √(5/3)
        ad_spec = IAW_ADIABATIC_DECK
        res_iso = run_iaw(;
            Te = ad_spec.Te, Ti = ad_spec.Ti_cold, kd = ad_spec.kd,
            electron_model = :isothermal, t_end = 20.0
        )
        hc_iso = res_iso.hist
        A_iso = [complex(x.n_amp * cos(x.n_phase), x.n_amp * sin(x.n_phase)) for x in hc_iso]
        f_iso = fit_mode([x.t for x in hc_iso], A_iso; t1 = 3.0, t2 = 19.0)

        res_ad = run_iaw(;
            Te = ad_spec.Te, Ti = ad_spec.Ti_cold, kd = ad_spec.kd,
            electron_model = :adiabatic, gamma_e = ad_spec.gamma_e, t_end = 20.0
        )
        hc_ad = res_ad.hist
        A_ad = [complex(x.n_amp * cos(x.n_phase), x.n_amp * sin(x.n_phase)) for x in hc_ad]
        f_ad = fit_mode([x.t for x in hc_ad], A_ad; t1 = 3.0, t2 = 19.0)

        kcs_ad = ad_spec.kd * sqrt(ad_spec.gamma_e * ad_spec.Te)
        @test isapprox(f_ad.omega / kcs_ad, 1.0; atol = ad_spec.tol.omega_cold)
        @test isapprox(f_ad.omega / f_iso.omega, sqrt(ad_spec.gamma_e); rtol = ad_spec.tol.ratio_rel)
        println(
            "  iaw_adiabatic: ω_ad/ω_iso = ", round(f_ad.omega / f_iso.omega, digits = 4),
            " (ref √(5/3) = ", round(sqrt(ad_spec.gamma_e), digits = 4), ")"
        )

        # 2. Resistive magnetic diffusion: γ = -η k², ω ≈ 0
        res_r = run_resistive()
        @test isapprox(res_r.fit.gamma, res_r.gamma_ref; rtol = RESISTIVE_DECK.tol.gamma_rel)
        @test abs(res_r.fit.omega) <= RESISTIVE_DECK.tol.omega_max
        println(
            "  resistive: γ = ", round(res_r.fit.gamma, digits = 5),
            " (ref ", round(res_r.gamma_ref, digits = 5), ")"
        )

        # 3. Ambipolar / bipolar electric field E_x = -(T_e / n) ∂_x n
        res_bip = run_bipolar_check()
        @test res_bip.rel_err <= BIPOLAR_DECK.tol.rel_err
        println("  bipolar: rel_err = ", round(res_bip.rel_err, digits = 6))

        # 4. Zerocurrent neutral plasma equilibrium control
        res_zc = run_zerocurrent()
        @test res_zc.B_max <= ZEROCURRENT_DECK.tol.B_max
        @test res_zc.E_max <= ZEROCURRENT_DECK.tol.E_max
        @test res_zc.u_max <= ZEROCURRENT_DECK.tol.u_max
    end
end
