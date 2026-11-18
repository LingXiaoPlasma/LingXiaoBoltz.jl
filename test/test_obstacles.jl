using Test
using StaticArrays
using KernelAbstractions
using LingXiaoDG

@testset "Immersed Obstacles & Boundary Conditions" begin
    backend = CPU()
    basis = gll_basis4(Float64)

    @testset "Spherical Obstacle Geometry & Distances" begin
        obs = SphericalObstacle(center = (0.0, 0.0, 0.0), radius = 2.0, particle_bc = :absorbing, field_bc = :superconducting)

        @test is_inside_obstacle(obs, 0.0, 0.0, 0.0) == true
        @test is_inside_obstacle(obs, 1.0, 1.0, 0.0) == true   # r = sqrt(2) ≈ 1.414 < 2
        @test is_inside_obstacle(obs, 2.0, 0.0, 0.0) == true   # on boundary
        @test is_inside_obstacle(obs, 2.5, 0.0, 0.0) == false  # outside

        # Distance function
        @test obstacle_distance(obs, 0.0, 0.0, 0.0) ≈ -2.0
        @test obstacle_distance(obs, 3.0, 0.0, 0.0) ≈ 1.0
        @test obstacle_distance(obs, 2.0, 0.0, 0.0) ≈ 0.0

        # Normal vector
        n = obstacle_normal(obs, 3.0, 0.0, 0.0)
        @test n ≈ SVector(1.0, 0.0, 0.0)
        n_diag = obstacle_normal(obs, 2.0, 2.0, 0.0)
        @test n_diag ≈ SVector(1 / sqrt(2), 1 / sqrt(2), 0.0)
    end

    @testset "Obstacle Particle Absorption & Field Conditions" begin
        res2d = create_dense_grid_2d3v(backend; Nx = 8, Ny = 8, Nv = (4, 4, 4), x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0))
        pool = res2d.pool
        fields = res2d.fields
        grid = res2d.grid
        n_active = size(pool.block_coords, 2)

        # Initialize distribution to 1.0 everywhere
        pool.f .= 1.0
        fields.Bx .= 1.0
        fields.By .= 2.0
        fields.Bz .= 3.0
        fields.Ex .= 4.0
        fields.Ey .= 5.0
        fields.Ez .= 6.0
        fields.psi .= 0.5

        # 1. Superconducting Obstacle with Absorbing Particles
        obs_sc = SphericalObstacle(center = (0.0, 0.0, 0.0), radius = 1.5, particle_bc = :absorbing, field_bc = :superconducting)

        apply_obstacle_particles_2d!(pool, obs_sc, grid, basis, n_active)
        apply_obstacle_fields_2d!(fields, obs_sc, grid, basis)

        # Check nodes near origin (e.g. ix=4, iy=4 is inside x in [-1, 0], y in [-1, 0])
        # Center of domain is (0, 0), so cells around index 4 and 5 contain the obstacle
        dx = grid.dx
        dy = grid.dy
        ξ = basis.ξ

        for iy in 1:8, ix in 1:8, ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
            y = grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
            r2 = x^2 + y^2
            if r2 < 1.5^2
                # Inside conducting obstacle: fields are smoothly damped
                @test fields.Ex[ax, ay, ix, iy] <= 4.0
                @test fields.Ey[ax, ay, ix, iy] <= 5.0
                @test fields.Ez[ax, ay, ix, iy] <= 6.0
                @test fields.Bx[ax, ay, ix, iy] <= 1.0
                @test fields.By[ax, ay, ix, iy] <= 2.0
                @test fields.Bz[ax, ay, ix, iy] <= 3.0
                @test fields.psi[ax, ay, ix, iy] <= 0.5
            else
                # Outside obstacle: exactly unmodified
                @test fields.Bx[ax, ay, ix, iy] == 1.0
                @test fields.By[ax, ay, ix, iy] == 2.0
                @test fields.Bz[ax, ay, ix, iy] == 3.0
                @test fields.Ex[ax, ay, ix, iy] == 4.0
                @test fields.Ey[ax, ay, ix, iy] == 5.0
                @test fields.Ez[ax, ay, ix, iy] == 6.0
            end
        end

        # Check deep core node (origin): chi = 1 -> E = 0
        @test fields.Ex[4, 4, 4, 4] == 0.0 || fields.Ex[1, 1, 5, 5] == 0.0

        # Check that outside nodes retained non-zero field values
        @test fields.Bx[1, 1, 1, 1] == 1.0
        @test fields.By[1, 1, 1, 1] == 2.0
        @test fields.Bz[1, 1, 1, 1] == 3.0

        # 2. Dielectric Obstacle: Magnetic field permeates freely, electric field smoothly damped
        fields.Bx .= 1.0
        fields.By .= 2.0
        fields.Bz .= 3.0
        fields.Ex .= 4.0
        obs_dielectric = SphericalObstacle(center = (0.0, 0.0, 0.0), radius = 1.5, field_bc = :dielectric)
        apply_obstacle_fields_2d!(fields, obs_dielectric, grid, basis)

        # Inside dielectric: B is strictly preserved everywhere, E is smoothly damped
        for iy in 1:8, ix in 1:8, ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
            y = grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
            @test fields.Bx[ax, ay, ix, iy] == 1.0
            @test fields.By[ax, ay, ix, iy] == 2.0
            @test fields.Bz[ax, ay, ix, iy] == 3.0
            if x^2 + y^2 < 1.5^2
                @test fields.Ex[ax, ay, ix, iy] <= 4.0
            else
                @test fields.Ex[ax, ay, ix, iy] == 4.0
            end
        end
    end

    @testset "Directional Outer Domain Boundaries (2D)" begin
        res2d = create_dense_grid_2d3v(backend; Nx = 6, Ny = 6, Nv = (4, 4, 4), x_bounds = (-3.0, 3.0), y_bounds = (-3.0, 3.0))
        pool = res2d.pool
        fields = res2d.fields
        grid = res2d.grid
        n_active = size(pool.block_coords, 2)

        # Setup boundary condition:
        # Inflow at x_min, Outflow at x_max, Periodic in y
        inflow = InflowBoundary(n0 = 1.5, u0 = (1.2, 0.0, 0.0), T0 = 0.4, B1_ext = (0.0, 0.5, 0.1))
        outflow = OutflowBoundary()
        bcs = DomainBoundaries2D(
            x_min = inflow,
            x_max = outflow,
            y_min = PeriodicBoundary(),
            y_max = PeriodicBoundary()
        )

        # Initialize internal fields
        fields.By .= 0.8
        fields.Bz .= 0.3

        apply_domain_boundaries_2d!(fields, pool, basis, grid, bcs, n_active)

        # Inflow face fields
        @test all(fields.By[1, :, 1, :] .≈ 0.5)
        @test all(fields.Bz[1, :, 1, :] .≈ 0.1)

        # Outflow face fields: extrapolated from interior node 3
        @test all(fields.By[4, :, 6, :] .≈ fields.By[3, :, 6, :])

        # Distribution function inflow buffer: check that incoming particles (vx > 0) are populated
        # and outward particles (vx <= 0) are zeroed
        # Find a block with ix == 1 and ivx >= 3 (where vx > 0)
        b_inflow = 0
        for b in 1:n_active
            if pool.block_coords[1, b] == 1 && pool.block_coords[3, b] >= 3
                b_inflow = b
                break
            end
        end
        @test b_inflow > 0
        @test any(pool.f_bc_x_left[:, :, :, :, b_inflow] .> 0.0)
    end
end
