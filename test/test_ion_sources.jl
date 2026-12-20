using Test
using Exosphere: exosphere_profile
using KernelAbstractions
using LingXiaoBoltz
@isdefined(warm_alloc) || include(joinpath(@__DIR__, "test_utils.jl"))

@testset "Ion-Neutral Sources: Photoionization & Charge Exchange" begin
    @testset "Validation & ExosphereProfile" begin
        @test_throws ArgumentError IonNeutralSource(photoionization_rate = -0.1)
        @test_throws ArgumentError IonNeutralSource(charge_exchange_rate = -1.0)
        @test_throws ArgumentError IonNeutralSource(Tn = 0.0)
        @test_throws ArgumentError exosphere_profile(n0 = -1.0)
        @test_throws ArgumentError exosphere_profile(r0 = 0.0)
        @test_throws ArgumentError exosphere_profile(H = 0.0)

        prof = exosphere_profile(n0 = 2.0, r0 = 1.0, H = 0.5, center = (0.0, 0.0, 0.0), power = 2.0)
        @test prof(0.5, 0.0) ≈ 2.0
        @test prof(1.0, 0.0) ≈ 2.0
        @test prof(2.0, 0.0) ≈ 2.0 * (1.0 / 2.0)^2 * exp(-1.0 / 0.5)
        @test prof(2.0, 0.0, 0.0) ≈ prof(2.0, 0.0)
    end

    @testset "Exact Photoionization Mass Production (1D/2D/3D)" begin
        for dim in (1, 2, 3)
            kw = dim == 1 ? (; Nx = 4, x_bounds = (0.0, 2.0)) :
                dim == 2 ? (; Nx = 2, Ny = 2, x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0)) :
                (; Nx = 2, Ny = 2, Nz = 2, x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0))
            q0 = 0.25
            src = IonNeutralSource(photoionization_rate = q0, Tn = 0.5, un = (0.2, -0.1, 0.0))
            sim = Simulation(
                CPU(); dim = dim, Nv = (3, 3, 3),
                v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
                ion_source = src, kw...
            )
            sim.pool.f .= 0.0
            dt = 0.05
            ion_source_step!(sim.pool, sim.basis, sim.grid, sim.mgr, dt; source = src, work = sim.work)
            vol = 2.0^dim
            m_tot = compute_total_mass(sim.pool, sim.basis, sim.grid, sim.mgr)
            @test isapprox(m_tot, q0 * dt * vol; rtol = 1.0e-12)
            @test minimum(sim.pool.f) >= 0.0
        end
    end

    @testset "Exact Charge Exchange Conservation & Stiff Relaxation" begin
        sim = Simulation(
            CPU(); dim = 1, Nx = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 2π), v_bounds = ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)),
            ion_source = IonNeutralSource(charge_exchange_rate = 100.0, Tn = 0.5, un = (0.0, 0.0, 0.0))
        )
        # Seed a drifting beam at vx = 1.5
        c = Array(sim.pool.block_coords)
        for b in 1:sim.mgr.n_active
            ix, ivx, ivy, ivz = c[1, b], c[2, b], c[3, b], c[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                x = sim.grid.xmin + sim.grid.dx * (ix - 1 + 0.5 * (sim.basis.ξ[α] + 1.0))
                vx = sim.grid.vmin[1] + sim.grid.dv[1] * (ivx - 1 + 0.5 * (sim.basis.ξ[β] + 1.0))
                vy = sim.grid.vmin[2] + sim.grid.dv[2] * (ivy - 1 + 0.5 * (sim.basis.ξ[γ] + 1.0))
                vz = sim.grid.vmin[3] + sim.grid.dv[3] * (ivz - 1 + 0.5 * (sim.basis.ξ[δ] + 1.0))
                sim.pool.f[β, γ, δ, α, b] = (1.0 + 0.2 * cos(x)) * exp(-((vx - 1.5)^2 + vy^2 + vz^2))
            end
        end
        m0 = compute_total_mass(sim.pool, sim.basis, sim.grid, sim.mgr)
        p0 = compute_total_momentum(sim.pool, sim.basis, sim.grid, sim.mgr)
        @test p0[1] > 1.0

        # Stiff step (nu_cx * dt = 10.0): mass conserved to machine precision, momentum relaxed by e^-10
        ion_source_step!(sim.pool, sim.basis, sim.grid, sim.mgr, 0.1; source = sim.config.ion_source, work = sim.work)
        m1 = compute_total_mass(sim.pool, sim.basis, sim.grid, sim.mgr)
        p1 = compute_total_momentum(sim.pool, sim.basis, sim.grid, sim.mgr)
        @test isapprox(m1, m0; rtol = 1.0e-12)
        @test abs(p1[1]) < 1.0e-3 * abs(p0[1])
        @test minimum(sim.pool.f) >= 0.0

        # Allocation-free steady-state call
        @test warm_alloc(ion_source_step!, sim.pool, sim.basis, sim.grid, sim.mgr, 0.01; source = sim.config.ion_source, work = sim.work) == 0
    end

    @testset "End-to-End Simulation / step! with Exosphere Pickup Ions (2D3V decoupled Pv)" begin
        prof = exosphere_profile(n0 = 0.5, r0 = 1.0, H = 0.8, center = (2.0, 2.0, 0.0))
        src = IonNeutralSource(
            photoionization_rate = prof,
            charge_exchange_rate = 0.2,
            Tn = 0.4,
            un = (0.0, 0.0, 0.0)
        )
        sim = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (3, 3, 3), P = 4, Pv = 2,
            x_bounds = (0.0, 4.0), y_bounds = (0.0, 4.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            Bx = 0.0, Te = 0.2, ion_source = src
        )
        sim.fields.Bz .= 1.0
        bv = gll_basis(Val(2), Float64)
        c2 = Array(sim.pool.block_coords)
        for b in 1:sim.mgr.n_active
            ivx, ivy, ivz = c2[3, b], c2[4, b], c2[5, b]
            for ay in 1:4, ax in 1:4, δ in 1:2, γ in 1:2, β in 1:2
                vx = sim.grid.vmin[1] + sim.grid.dv[1] * (ivx - 1 + 0.5 * (bv.ξ[β] + 1.0))
                vy = sim.grid.vmin[2] + sim.grid.dv[2] * (ivy - 1 + 0.5 * (bv.ξ[γ] + 1.0))
                vz = sim.grid.vmin[3] + sim.grid.dv[3] * (ivz - 1 + 0.5 * (bv.ξ[δ] + 1.0))
                sim.pool.f[β, γ, δ, ax, ay, b] = 0.05 * exp(-(vx^2 + vy^2 + vz^2))
            end
        end
        m0 = compute_total_mass(sim.pool, sim.basis, sim.grid, sim.mgr)
        for _ in 1:3
            step!(sim; dt = 0.02, n_sub = 2, apply_limiter = false)
        end
        m1 = compute_total_mass(sim.pool, sim.basis, sim.grid, sim.mgr)
        @test all(isfinite, sim.pool.f)
        @test m1 > m0
        @test minimum(sim.pool.f) >= -1.0e-4

        @test_throws ArgumentError Simulation(
            CPU(); dim = 1, Nx = 2, Nv = 2, species = [Proton(), Alpha()],
            ion_source = IonNeutralSource(; photoionization_rate = 0.1, Tn = 0.5)
        )
    end
end
