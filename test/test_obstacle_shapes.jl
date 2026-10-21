using Test
using KernelAbstractions
using VlasovDG

# ==============================================================================
# Obstacle shape fingerprints (Phase 12, Milestone 54)
#
# M54 generalises `SphericalObstacle` into an `AbstractObstacle` hierarchy with
# cylindrical and ellipsoidal shapes.  Its first gate is "sphere bitwise unchanged":
# the refactor must not move a single value of the existing sphere path.
#
# These sums are the baseline, captured from the code *before* any of that work at
# P = 4.  They are checked at rtol = 1e-14, so any change to which nodes are masked,
# or to how the fields are pinned, moves them far beyond round-off.
#
# `sum(pool.f)` is an exact integer: f is seeded to 1.0 everywhere and the absorbing
# boundary zeroes the nodes inside the body, so the sum is a raw count of surviving
# nodes.  It is sensitive to the mask alone, independent of any field arithmetic.
# ==============================================================================

@testset "Obstacle shape fingerprints (P = 4)" begin
    backend = CPU()
    basis = gll_basis(Val(4), Float64)

    function seed_obstacle_state!(pool, fields)
        pool.f .= 1.0
        fields.Bx .= 1.0
        fields.By .= 2.0
        fields.Bz .= 3.0
        fields.Ex .= 4.0
        fields.Ey .= 5.0
        fields.Ez .= 6.0
        fields.psi .= 0.5
        return nothing
    end

    obs = SphericalObstacle(
        center = (0.0, 0.0, 0.0),
        radius = 1.5,
        particle_bc = :absorbing,
        field_bc = :superconducting
    )

    @testset "3D3V sphere" begin
        grid, pool, fields, mgr = create_dense_grid_3d3v(
            backend;
            Nx = 3,
            Ny = 3,
            Nz = 3,
            Nv = (2, 2, 2),
            x_bounds = (-3.0, 3.0),
            y_bounds = (-3.0, 3.0),
            z_bounds = (-3.0, 3.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
        )
        seed_obstacle_state!(pool, fields)
        apply_obstacle_particles_3d!(pool, obs, grid, basis, mgr.n_active)
        apply_obstacle_fields_3d!(fields, obs, grid, basis)

        @test isapprox(sum(pool.f), 806912.0; rtol = 1.0e-14)
        @test isapprox(sum(fields.Bx), 1727.5571566087526; rtol = 1.0e-14)
        @test isapprox(sum(fields.By), 3455.1143132175052; rtol = 1.0e-14)
        @test isapprox(sum(fields.Bz), 5182.6714698262585; rtol = 1.0e-14)
        @test isapprox(sum(fields.psi), 859.5425124072206; rtol = 1.0e-14)
    end

    @testset "2D3V sphere" begin
        grid, pool, fields, mgr = create_dense_grid_2d3v(
            backend;
            Nx = 4,
            Ny = 4,
            Nv = 2,
            x_bounds = (-3.0, 3.0),
            y_bounds = (-3.0, 3.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
        )
        seed_obstacle_state!(pool, fields)
        apply_obstacle_particles_2d!(pool, obs, grid, basis, mgr.n_active)
        apply_obstacle_fields_2d!(fields, obs, grid, basis)

        @test isapprox(sum(pool.f), 106496.0; rtol = 1.0e-14)
        @test isapprox(sum(fields.Bx), 255.2325659157413; rtol = 1.0e-14)
        @test isapprox(sum(fields.By), 510.4651318314826; rtol = 1.0e-14)
        @test isapprox(sum(fields.Bz), 765.6976977472241; rtol = 1.0e-14)
        @test isapprox(sum(fields.psi), 120.1830264957396; rtol = 1.0e-14)
    end

    # Geometry of the two new bodies.  These are pure signed-distance checks: they do
    # not need the apply functions, so they hold before the shape dispatch is wired
    # into the mask and the field pinning.
    @testset "cylinder and ellipsoid geometry" begin
        # A cylinder about z is translationally invariant along z.
        cyl = CylindricalObstacle(center = (0.0, 0.0, 0.0), radius = 1.0, axis = :z)
        @test is_inside_obstacle(cyl, 0.0, 0.0, 0.0)
        @test is_inside_obstacle(cyl, 0.0, 0.0, 10.0)      # far along the axis: still inside
        @test !is_inside_obstacle(cyl, 1.5, 0.0, 0.0)      # outside radially
        @test obstacle_distance(cyl, 0.0, 0.0, 0.0) ≈ -1.0
        @test obstacle_distance(cyl, 2.0, 0.0, 0.0) ≈ 1.0

        # The axis only permutes which coordinate is ignored.
        cylx = CylindricalObstacle(center = (0.0, 0.0, 0.0), radius = 1.0, axis = :x)
        @test is_inside_obstacle(cylx, 10.0, 0.0, 0.0)
        @test !is_inside_obstacle(cylx, 0.0, 1.5, 0.0)

        # Equal semi-axes reproduce the sphere exactly.
        sph = EllipsoidalObstacle(center = (0.0, 0.0, 0.0), semi_axes = (2.0, 2.0, 2.0))
        @test obstacle_distance(sph, 3.0, 0.0, 0.0) ≈ 1.0
        @test obstacle_distance(sph, 0.0, 0.0, 0.0) ≈ -2.0
        @test is_inside_obstacle(sph, 2.0, 0.0, 0.0)

        # Triaxial: stretched along x, so 2.5 is inside on the x axis and outside on y.
        tri = EllipsoidalObstacle(center = (0.0, 0.0, 0.0), semi_axes = (3.0, 1.0, 1.0))
        @test is_inside_obstacle(tri, 2.5, 0.0, 0.0)
        @test !is_inside_obstacle(tri, 0.0, 2.5, 0.0)
        @test all(obstacle_normal(tri, 1.0, 0.0, 0.0) .≈ (1.0, 0.0, 0.0))

        # Reject a bad axis and a degenerate semi-axis rather than dividing by zero.
        @test_throws ArgumentError CylindricalObstacle(axis = :w)
        @test_throws ArgumentError EllipsoidalObstacle(semi_axes = (1.0, 0.0, 1.0))
    end

    # The apply functions were widened to AbstractObstacle and their field-pinning
    # rewritten against the signed distance, so the new bodies must now reach the mask
    # and the field damping.  These are smoke checks: they prove the dispatch lands,
    # not that the physics is right (the 2 % standoff and 99 % shielding gates below
    # need a driven flow and are still outstanding).
    @testset "non-spherical bodies drive the apply path" begin
        for (label, obs) in (
            ("cylinder", CylindricalObstacle(
                center = (0.0, 0.0, 0.0),
                radius = 1.5,
                axis = :z,
                particle_bc = :absorbing,
                field_bc = :superconducting
            )),
            ("ellipsoid", EllipsoidalObstacle(
                center = (0.0, 0.0, 0.0),
                semi_axes = (2.0, 1.0, 1.0),
                particle_bc = :absorbing,
                field_bc = :superconducting
            )),
        )
            grid, pool, fields, mgr = create_dense_grid_3d3v(
                backend;
                Nx = 3,
                Ny = 3,
                Nz = 3,
                Nv = (2, 2, 2),
                x_bounds = (-3.0, 3.0),
                y_bounds = (-3.0, 3.0),
                z_bounds = (-3.0, 3.0),
                v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
            )
            seed_obstacle_state!(pool, fields)
            f0 = sum(pool.f)
            bx0 = sum(fields.Bx)

            apply_obstacle_particles_3d!(pool, obs, grid, basis, mgr.n_active)
            apply_obstacle_fields_3d!(fields, obs, grid, basis)

            @test all(isfinite, pool.f)
            # Some nodes absorbed but not all: a shape that masked everything, or
            # nothing, would mean the dispatch never reached the body.
            @test 0 < sum(pool.f) < f0
            @test sum(fields.Bx) < bx0
            @test all(isfinite, fields.Bx)
        end
    end
end
