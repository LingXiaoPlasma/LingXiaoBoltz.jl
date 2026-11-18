using Test
using KernelAbstractions
using LingXiaoDG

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
    @test integral_after ≈ integral_before atol = 1.0e-14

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
end
