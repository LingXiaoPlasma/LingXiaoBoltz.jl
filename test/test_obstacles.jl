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

    @testset "Insulating Obstacle BC (∇²E = 0)" begin
        # 1. Invalid field_bc throws ArgumentError on all three shapes
        @test_throws ArgumentError SphericalObstacle(; field_bc = :invalid_bc)
        @test_throws ArgumentError CylindricalObstacle(; field_bc = :invalid_bc)
        @test_throws ArgumentError EllipsoidalObstacle(; field_bc = :invalid_bc)

        # 2. 2D exact harmonic reproduction across P ∈ (2, 3, 4, 5)
        for P in (2, 3, 4, 5)
            bP = gll_basis(Val(P), Float64)
            res2d = create_dense_grid_2d3v(
                backend; Nx = 8, Ny = 8, Nv = (2, 2, 2),
                x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0), P = P
            )
            fields, grid = res2d.fields, res2d.grid
            obs = SphericalObstacle(; center = (0.15, -0.1, 0.0), radius = 1.6, field_bc = :insulating)
            work = create_step_workspace(backend, fields, res2d.pool)

            # Set exterior to exact harmonic functions; scramble interior to garbage
            # Ex = 1.7 (const), Ey = 0.4 + 0.6x - 0.9y (linear), Ez = x^2 - y^2 (harmonic quadratic)
            ex_exact(x, y) = 1.7
            ey_exact(x, y) = 0.4 + 0.6 * x - 0.9 * y
            ez_exact(x, y) = x^2 - y^2

            fields.Bx .= 0.25
            fields.By .= -0.5
            fields.Bz .= 1.25
            fields.psi .= 0.3
            for iy in 1:8, ix in 1:8, ay in 1:P, ax in 1:P
                x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (bP.ξ[ax] + 1.0) * grid.dx
                y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (bP.ξ[ay] + 1.0) * grid.dy
                if obstacle_distance(obs, x, y, 0.0) < 0.0
                    fields.Ex[ax, ay, ix, iy] = -99.0
                    fields.Ey[ax, ay, ix, iy] = 42.0
                    fields.Ez[ax, ay, ix, iy] = -13.0
                else
                    fields.Ex[ax, ay, ix, iy] = ex_exact(x, y)
                    fields.Ey[ax, ay, ix, iy] = ey_exact(x, y)
                    fields.Ez[ax, ay, ix, iy] = ez_exact(x, y)
                end
            end

            apply_obstacle_fields_2d!(fields, obs, grid, bP; work = work)

            # B and psi must be completely untouched
            @test all(fields.Bx .== 0.25)
            @test all(fields.By .== -0.5)
            @test all(fields.Bz .== 1.25)
            @test all(fields.psi .== 0.3)

            max_err_const = 0.0
            max_err_lin = 0.0
            max_err_quad = 0.0
            for iy in 1:8, ix in 1:8, ay in 1:P, ax in 1:P
                x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (bP.ξ[ax] + 1.0) * grid.dx
                y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (bP.ξ[ay] + 1.0) * grid.dy
                max_err_const = max(max_err_const, abs(fields.Ex[ax, ay, ix, iy] - ex_exact(x, y)))
                max_err_lin = max(max_err_lin, abs(fields.Ey[ax, ay, ix, iy] - ey_exact(x, y)))
                max_err_quad = max(max_err_quad, abs(fields.Ez[ax, ay, ix, iy] - ez_exact(x, y)))
            end
            @test max_err_const < 1.0e-9
            @test max_err_lin < 1.0e-9
            if P >= 3
                @test max_err_quad < 1.0e-8
            end

            # Zero-allocation check on cached work after cache-hit warmup
            apply_obstacle_fields_2d!(fields, obs, grid, bP; work = work)
            allocs = @allocated apply_obstacle_fields_2d!(fields, obs, grid, bP; work = work)
            @test allocs == 0
        end

        # 3. 2D multi-resolution h-convergence on non-polynomial harmonic u = sin(kx)cosh(ky)
        k_harm = 0.7
        u_harm(x, y) = sin(k_harm * x) * cosh(k_harm * y)
        errs_h = Float64[]
        for N in (8, 16)
            res2d = create_dense_grid_2d3v(
                backend; Nx = N, Ny = N, Nv = (2, 2, 2),
                x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0), P = 4
            )
            fields, grid = res2d.fields, res2d.grid
            obs = SphericalObstacle(; center = (0.0, 0.0, 0.0), radius = 1.5, field_bc = :insulating)
            for iy in 1:N, ix in 1:N, ay in 1:4, ax in 1:4
                x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (basis.ξ[ax] + 1.0) * grid.dx
                y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (basis.ξ[ay] + 1.0) * grid.dy
                fields.Ex[ax, ay, ix, iy] = obstacle_distance(obs, x, y, 0.0) < 0.0 ? 0.0 : u_harm(x, y)
            end
            apply_obstacle_fields_2d!(fields, obs, grid, basis)
            e_max = 0.0
            for iy in 1:N, ix in 1:N, ay in 1:4, ax in 1:4
                x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (basis.ξ[ax] + 1.0) * grid.dx
                y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (basis.ξ[ay] + 1.0) * grid.dy
                if obstacle_distance(obs, x, y, 0.0) < 0.0
                    e_max = max(e_max, abs(fields.Ex[ax, ay, ix, iy] - u_harm(x, y)))
                end
            end
            push!(errs_h, e_max)
        end
        @test errs_h[2] < 0.1 * errs_h[1]

        # 4. 3D exact harmonic reproduction across all 3 shapes + Float32 + zero allocations
        for (obs3d, FTF) in (
                (SphericalObstacle(; center = (0.1, -0.1, 0.05), radius = 1.4, field_bc = :insulating), Float64),
                (CylindricalObstacle(; center = (0.0, 0.0, 0.0), radius = 1.3, axis = :y, field_bc = :insulating), Float64),
                (EllipsoidalObstacle(; center = (0.0, 0.0, 0.0), semi_axes = (1.5, 1.2, 1.0), field_bc = :insulating), Float32),
            )
            b3 = gll_basis(Val(3), Float64)
            res3d = create_dense_grid_3d3v(
                backend; Nx = 6, Ny = 6, Nz = 6, Nv = (2, 2, 2),
                x_bounds = (-3.0, 3.0), y_bounds = (-3.0, 3.0), z_bounds = (-3.0, 3.0),
                P = 3, FTF = FTF
            )
            fields, grid = res3d.fields, res3d.grid
            work = create_step_workspace(backend, fields, res3d.pool)
            f_lin(x, y, z) = 0.3 + 0.5 * x - 0.7 * y + 0.4 * z
            f_harm3(x, y, z) = x^2 + y^2 - 2.0 * z^2

            for iz in 1:6, iy in 1:6, ix in 1:6, az in 1:3, ay in 1:3, ax in 1:3
                x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (b3.ξ[ax] + 1.0) * grid.dx
                y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (b3.ξ[ay] + 1.0) * grid.dy
                z = grid.zmin + (iz - 1) * grid.dz + 0.5 * (b3.ξ[az] + 1.0) * grid.dz
                on_dom_bnd = (ix == 1 && ax == 1) || (ix == 6 && ax == 3) ||
                    (iy == 1 && ay == 1) || (iy == 6 && ay == 3) ||
                    (iz == 1 && az == 1) || (iz == 6 && az == 3)
                if !on_dom_bnd && obstacle_distance(obs3d, x, y, z) < 0.0
                    fields.Ex[ax, ay, az, ix, iy, iz] = FTF(-50.0)
                    fields.Ey[ax, ay, az, ix, iy, iz] = FTF(50.0)
                    fields.Ez[ax, ay, az, ix, iy, iz] = FTF(25.0)
                else
                    fields.Ex[ax, ay, az, ix, iy, iz] = FTF(2.2)
                    fields.Ey[ax, ay, az, ix, iy, iz] = FTF(f_lin(x, y, z))
                    fields.Ez[ax, ay, az, ix, iy, iz] = FTF(f_harm3(x, y, z))
                end
            end

            apply_obstacle_fields_3d!(fields, obs3d, grid, b3; work = work)

            tol3 = FTF === Float32 ? 2.0f-3 : 1.0e-8
            err3_c = zero(Float64)
            err3_l = zero(Float64)
            err3_q = zero(Float64)
            for iz in 1:6, iy in 1:6, ix in 1:6, az in 1:3, ay in 1:3, ax in 1:3
                x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (b3.ξ[ax] + 1.0) * grid.dx
                y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (b3.ξ[ay] + 1.0) * grid.dy
                z = grid.zmin + (iz - 1) * grid.dz + 0.5 * (b3.ξ[az] + 1.0) * grid.dz
                err3_c = max(err3_c, abs(Float64(fields.Ex[ax, ay, az, ix, iy, iz]) - 2.2))
                err3_l = max(err3_l, abs(Float64(fields.Ey[ax, ay, az, ix, iy, iz]) - f_lin(x, y, z)))
                err3_q = max(err3_q, abs(Float64(fields.Ez[ax, ay, az, ix, iy, iz]) - f_harm3(x, y, z)))
            end
            @test err3_c < tol3
            @test err3_l < tol3
            @test err3_q < tol3

            apply_obstacle_fields_3d!(fields, obs3d, grid, b3; work = work)
            allocs3 = @allocated apply_obstacle_fields_3d!(fields, obs3d, grid, b3; work = work)
            @test allocs3 == 0
        end

        # 5. End-to-end Simulation / step! physics test (apply_limiter = false):
        #    (a) Uniform convective flow E_sw = -u_sw × B0 passes through :insulating
        #        without the spurious surface ∇×E magnetic pileup caused by :dielectric.
        #    (b) Non-uniform exterior E drives interior ∂_t B1 ≠ 0 in :insulating,
        #        whereas :dielectric holds interior B1 frozen.
        function _run_obstacle_sim(field_bc::Symbol; non_uniform_u::Bool = false)
            sim = Simulation(
                backend; dim = 2, Nx = 8, Ny = 8, Nv = (3, 3, 3),
                x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0),
                v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                P = 3, Pv = 2, Te = 0.0, cfl = 0.3, stepper = :ssprk3
            )
            obs = SphericalObstacle(; center = (0.0, 0.0, 0.0), radius = 1.4, particle_bc = :absorbing, field_bc = field_bc)
            # Uniform background IMF B0 = (0, 0, 1) and drifting Maxwellian ion flow
            B0x = zeros(size(sim.fields.Bx))
            B0y = zeros(size(sim.fields.By))
            B0z = fill(1.0, size(sim.fields.Bz))
            sim.fields.Bx .= 0.0
            sim.fields.By .= 0.0
            sim.fields.Bz .= 0.0
            sim.fields.psi .= 0.0

            grid, basis = sim.grid, sim.basis
            P_x, P_v = length(basis.ξ), size(sim.pool.f, 1)
            b_v = gll_basis(Val(P_v), Float64)
            vth = 0.8
            for b in 1:size(sim.pool.block_coords, 2)
                ix = sim.pool.block_coords[1, b]
                iy = sim.pool.block_coords[2, b]
                ivx = sim.pool.block_coords[3, b]
                ivy = sim.pool.block_coords[4, b]
                ivz = sim.pool.block_coords[5, b]
                for ay in 1:P_x, ax in 1:P_x
                    x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (basis.ξ[ax] + 1.0) * grid.dx
                    y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (basis.ξ[ay] + 1.0) * grid.dy
                    ux0 = non_uniform_u ? (0.5 + 0.25 * sin(0.5 * π * y / 4.0)) : 0.5
                    for azv in 1:P_v, ayv in 1:P_v, axv in 1:P_v
                        vx = grid.vmin[1] + (ivx - 1) * grid.dv[1] + 0.5 * (b_v.ξ[axv] + 1.0) * grid.dv[1]
                        vy = grid.vmin[2] + (ivy - 1) * grid.dv[2] + 0.5 * (b_v.ξ[ayv] + 1.0) * grid.dv[2]
                        vz = grid.vmin[3] + (ivz - 1) * grid.dv[3] + 0.5 * (b_v.ξ[azv] + 1.0) * grid.dv[3]
                        sim.pool.f[axv, ayv, azv, ax, ay, b] =
                            exp(-((vx - ux0)^2 + vy^2 + vz^2) / (2 * vth^2)) / (2π * vth^2)^1.5
                    end
                end
            end

            step!(
                sim; dt = 0.01, obstacle = obs, B0x = B0x, B0y = B0y, B0z = B0z,
                apply_limiter = false, n_sub = 2, n_floor = 1.0e-3
            )
            return sim, obs
        end

        sim_ins, obs_ins = _run_obstacle_sim(:insulating; non_uniform_u = false)
        sim_die, _ = _run_obstacle_sim(:dielectric; non_uniform_u = false)
        # Spurious B1 pileup in uniform convective flow is vastly smaller for :insulating than :dielectric
        b1_ins = maximum(abs, sim_ins.fields.Bz)
        b1_die = maximum(abs, sim_die.fields.Bz)
        @test b1_die > 1.0e-3
        @test b1_ins < 0.05 * b1_die

        # Non-uniform exterior E propagates ∂_t B1 into the interior of :insulating,
        # whereas :dielectric freezes the deep core (r < 0.5) to B1 == 0
        sim_ins_nu, obs_nu = _run_obstacle_sim(:insulating; non_uniform_u = true)
        sim_die_nu, _ = _run_obstacle_sim(:dielectric; non_uniform_u = true)
        core_ins = 0.0
        core_die = 0.0
        g_nu, b_nu = sim_ins_nu.grid, sim_ins_nu.basis
        for iy in 1:8, ix in 1:8, ay in 1:3, ax in 1:3
            x = g_nu.xmin + (ix - 1) * g_nu.dx + 0.5 * (b_nu.ξ[ax] + 1.0) * g_nu.dx
            y = g_nu.ymin + (iy - 1) * g_nu.dy + 0.5 * (b_nu.ξ[ay] + 1.0) * g_nu.dy
            if hypot(x, y) < 0.5
                core_ins = max(core_ins, abs(sim_ins_nu.fields.Bz[ax, ay, ix, iy]))
                core_die = max(core_die, abs(sim_die_nu.fields.Bz[ax, ay, ix, iy]))
            end
        end
        @test core_ins > 1.0e-5
        @test core_die < 1.0e-12
    end
end
