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
using VlasovDG
using KernelAbstractions
using LinearAlgebra

const PHYS_DIR = joinpath(@__DIR__, "physics")
include(joinpath(PHYS_DIR, "harness.jl"))
include(joinpath(PHYS_DIR, "manifest.jl"))
include(joinpath(PHYS_DIR, "reference.jl"))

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
end
