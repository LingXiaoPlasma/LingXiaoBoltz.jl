using Test
using KernelAbstractions
using StaticArrays
using LingXiaoDG
using LingXiaoDG.CFLAlleviation, LingXiaoDG.MultiSpecies

@testset "Parity & Multi-Species (Milestone 12)" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    @testset "2D3V Zhang-Shu Positivity Limiter" begin
        grid, pool = create_dense_grid_2d3v(
            backend;
            Nx = 2, Ny = 2, Nv = (4, 4, 4),
            x_bounds = (-1.0, 1.0), y_bounds = (-1.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
        )

        n_active = size(pool.f, 6)
        # Initialize with positive mean but some negative oscillations
        fill!(pool.f, 1.0)
        # Inject negative perturbation in element 1
        pool.f[1, 1, 1, 1, 1, 1] = -0.6
        pool.f[2, 1, 1, 1, 1, 1] = -0.3

        # Compute initial element integral
        w = basis.w
        mass_initial = 0.0
        for ay in 1:4, ax in 1:4, d in 1:4, g in 1:4, b in 1:4
            weight = w[b] * w[g] * w[d] * w[ax] * w[ay]
            mass_initial += pool.f[b, g, d, ax, ay, 1] * weight
        end

        @test minimum(pool.f) < 0.0

        # Apply 2D3V Zhang-Shu Limiter
        zhang_shu_limiter_2d!(pool, basis, n_active; eps_tiny = 1.0e-12)

        # 1. Strictly non-negative
        @test minimum(pool.f) >= 0.0

        # 2. Machine-precision mass conservation
        mass_final = 0.0
        for ay in 1:4, ax in 1:4, d in 1:4, g in 1:4, b in 1:4
            weight = w[b] * w[g] * w[d] * w[ax] * w[ay]
            mass_final += pool.f[b, g, d, ax, ay, 1] * weight
        end

        @test isapprox(mass_final, mass_initial; atol = 1.0e-13)
    end

    @testset "2D3V Boris Rotational Splitting" begin
        grid, pool = create_dense_grid_2d3v(
            backend;
            Nx = 2, Ny = 2, Nv = (4, 4, 4),
            x_bounds = (-1.0, 1.0), y_bounds = (-1.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
        )
        fields = allocate_fields_2d(backend, 2, 2)
        n_active = size(pool.f, 6)

        # Set uniform vertical magnetic field Bz = 1.0
        fill!(fields.Bz, 1.0)
        fill!(fields.Bx, 0.0)
        fill!(fields.By, 0.0)

        # Initialize an off-center distribution in vx with smooth background
        fill!(pool.f, 0.2)
        for b in 1:n_active
            pool.f[4, 2, 2, 2, 2, b] += 1.0
        end
        copyto!(pool.f0, pool.f)

        # Quarter-gyration time step: dt = (π / 2) / (qm * B) = π / 2
        dt_quarter = π / 2

        # Step 1 quarter gyration
        boris_rotation_step_2d!(pool.f, pool.f0, pool, fields, basis, grid, dt_quarter; n_active = n_active)

        @test !all(pool.f .== pool.f0)
        @test maximum(pool.f) > 0.5
        @test !any(isnan, pool.f)

        # Strang split step
        boris_strang_step_2d!(pool, fields, basis, grid; dt = 0.01)
        @test !any(isnan, pool.f)
        @test !any(isnan, fields.Bx)
    end

    @testset "Multi-Ion Species Architecture (1D3V)" begin
        Nx = 4
        x_bounds = (-1.0, 1.0)
        v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))
        Nv = (4, 4, 4)

        grid1, pool_p, fields_p, mgr_p = create_dense_grid_1d3v(
            backend;
            FT = FT, Nx = Nx, Nv = Nv, x_bounds = x_bounds, v_bounds = v_bounds
        )
        grid2, pool_a, fields_a, mgr_a = create_dense_grid_1d3v(
            backend;
            FT = FT, Nx = Nx, Nv = Nv, x_bounds = x_bounds, v_bounds = v_bounds
        )

        fields = allocate_fields_1d(backend, Nx; FTF = FT)

        # Set initial populations:
        # Protons: n_p = 1.0, u_p = (0.5, 0.0, 0.0)
        # Alphas:  n_a = 0.1, u_a = (-0.5, 0.0, 0.0)
        fill!(pool_p.f, 0.1)
        fill!(pool_a.f, 0.05)

        p_species = Proton(FT)
        a_species = Alpha(FT)

        n_s = [allocate_fields_1d(backend, Nx; FTF = FT).n, allocate_fields_1d(backend, Nx; FTF = FT).n]
        ux_s = [allocate_fields_1d(backend, Nx; FTF = FT).ux, allocate_fields_1d(backend, Nx; FTF = FT).ux]
        uy_s = [allocate_fields_1d(backend, Nx; FTF = FT).uy, allocate_fields_1d(backend, Nx; FTF = FT).uy]
        uz_s = [allocate_fields_1d(backend, Nx; FTF = FT).uz, allocate_fields_1d(backend, Nx; FTF = FT).uz]

        state = MultiSpeciesState1D(
            [p_species, a_species],
            [pool_p, pool_a],
            [mgr_p, mgr_a],
            n_s, ux_s, uy_s, uz_s
        )

        compute_multispecies_moments_1d!(fields, state, basis, grid1)

        # Verify quasineutrality: n_e = Z_p * n_p + Z_a * n_a = 1 * n_p + 2 * n_a
        np_avg = mean_val = sum(n_s[1]) / length(n_s[1])
        na_avg = sum(n_s[2]) / length(n_s[2])
        ne_avg = sum(fields.n) / length(fields.n)

        @test isapprox(ne_avg, np_avg + 2.0 * na_avg; rtol = 1.0e-4)

        # Advance multi-species system
        step_multispecies_1d!(state, fields, basis, grid1, 0.01)

        @test !any(isnan, pool_p.f)
        @test !any(isnan, pool_a.f)
        @test !any(isnan, fields.Ex)
    end

    @testset "Multi-Ion Species Architecture (2D3V)" begin
        Nx, Ny = 2, 2
        x_bounds = (-1.0, 1.0)
        y_bounds = (-1.0, 1.0)
        v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
        Nv = (4, 4, 4)

        grid1, pool_p = create_dense_grid_2d3v(
            backend;
            Nx = Nx, Ny = Ny, Nv = Nv, x_bounds = x_bounds, y_bounds = y_bounds, v_bounds = v_bounds
        )
        grid2, pool_a = create_dense_grid_2d3v(
            backend;
            Nx = Nx, Ny = Ny, Nv = Nv, x_bounds = x_bounds, y_bounds = y_bounds, v_bounds = v_bounds
        )

        fields = allocate_fields_2d(backend, Nx, Ny)

        fill!(pool_p.f, 0.2)
        fill!(pool_a.f, 0.05)

        p_species = Proton(FT)
        a_species = Alpha(FT)

        f_dummy1 = allocate_fields_2d(backend, Nx, Ny)
        f_dummy2 = allocate_fields_2d(backend, Nx, Ny)

        state2d = MultiSpeciesState2D(
            [p_species, a_species],
            [pool_p, pool_a],
            [f_dummy1.n, f_dummy2.n],
            [f_dummy1.ux, f_dummy2.ux],
            [f_dummy1.uy, f_dummy2.uy],
            [f_dummy1.uz, f_dummy2.uz]
        )

        compute_multispecies_moments_2d!(fields, state2d, basis, grid1)

        np_avg = sum(f_dummy1.n) / length(f_dummy1.n)
        na_avg = sum(f_dummy2.n) / length(f_dummy2.n)
        ne_avg = sum(fields.n) / length(fields.n)

        @test isapprox(ne_avg, np_avg + 2.0 * na_avg; rtol = 1.0e-4)

        # Advance 2D multi-species system
        step_multispecies_2d!(state2d, fields, basis, grid1, 0.01)

        @test !any(isnan, pool_p.f)
        @test !any(isnan, pool_a.f)
        @test !any(isnan, fields.Ex)
    end
end
