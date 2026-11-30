using Test
using Random: Xoshiro
using StaticArrays
using KernelAbstractions
using LingXiaoBoltz

@isdefined(warm_alloc) || include(joinpath(@__DIR__, "test_utils.jl"))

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

        inside_damped_ok = true
        outside_unmod_ok = true
        for iy in 1:8, ix in 1:8, ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
            y = grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
            r2 = x^2 + y^2
            if r2 < 1.5^2
                inside_damped_ok &=
                    fields.Ex[ax, ay, ix, iy] <= 4.0 &&
                    fields.Ey[ax, ay, ix, iy] <= 5.0 &&
                    fields.Ez[ax, ay, ix, iy] <= 6.0 &&
                    fields.Bx[ax, ay, ix, iy] <= 1.0 &&
                    fields.By[ax, ay, ix, iy] <= 2.0 &&
                    fields.Bz[ax, ay, ix, iy] <= 3.0 &&
                    fields.psi[ax, ay, ix, iy] <= 0.5
            else
                outside_unmod_ok &=
                    fields.Bx[ax, ay, ix, iy] == 1.0 &&
                    fields.By[ax, ay, ix, iy] == 2.0 &&
                    fields.Bz[ax, ay, ix, iy] == 3.0 &&
                    fields.Ex[ax, ay, ix, iy] == 4.0 &&
                    fields.Ey[ax, ay, ix, iy] == 5.0 &&
                    fields.Ez[ax, ay, ix, iy] == 6.0
            end
        end
        @test inside_damped_ok
        @test outside_unmod_ok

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
        @test all(fields.Bx .== 1.0) && all(fields.By .== 2.0) && all(fields.Bz .== 3.0)
        diel_E_ok = true
        for iy in 1:8, ix in 1:8, ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
            y = grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
            diel_E_ok &= (x^2 + y^2 < 1.5^2) ? (fields.Ex[ax, ay, ix, iy] <= 4.0) : (fields.Ex[ax, ay, ix, iy] == 4.0)
        end
        @test diel_E_ok
    end

    @testset "Directional Outer Domain Boundaries (2D)" begin
        res2d = create_dense_grid_2d3v(
            backend; Nx = 6, Ny = 6, Nv = (4, 4, 4),
            x_bounds = (-3.0, 3.0), y_bounds = (-3.0, 3.0),
            periodic_x = false, periodic_y = true
        )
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
        slot_inflow = -Int(pool.neighbors[2, b_inflow])
        @test slot_inflow > 0
        @test any(pool.f_bc_x_left[:, :, :, :, slot_inflow] .> 0.0)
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
            @test warm_alloc(apply_obstacle_fields_2d!, fields, obs, grid, bP; work = work) == 0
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

            @test warm_alloc(apply_obstacle_fields_3d!, fields, obs3d, grid, b3; work = work) == 0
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
        @test b1_ins < 0.06 * b1_die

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

    @testset "Cut-Cell Mask-Aware Positivity Limiter (2D & 3D)" begin
        # 1. Direct exterior mass conservation & interior zeroing across P ∈ (2, 3, 4, 5)
        obs2 = SphericalObstacle(; center = (0.1, -0.05, 0.0), radius = 1.1, field_bc = :insulating)
        for P in (2, 3, 4, 5)
            sim = Simulation(
                backend; dim = 2, Nx = 4, Ny = 4, Nv = (1, 1, 1), P = P,
                x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0),
                v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0))
            )
            rng = Xoshiro(100 + P)
            sim.pool.f .= 1.0 .+ 0.3 .* rand(rng, size(sim.pool.f)...)
            mask = LingXiaoBoltz.Obstacles._get_obstacle_spatial_mask(sim.fields, obs2, sim.grid, sim.basis, sim.work)
            n_act = sim.mgr.n_active
            w = sim.basis.w

            # (a) Undershoot only on interior (d <= 0) nodes must leave all exterior (d > 0) nodes bitwise untouched
            for b in 1:n_act
                ix, iy = Int(sim.pool.block_coords[1, b]), Int(sim.pool.block_coords[2, b])
                for ay in 1:P, ax in 1:P
                    if !mask.ext_mask[ax, ay, ix, iy]
                        sim.pool.f[:, :, :, ax, ay, b] .= -0.25
                    end
                end
            end
            f_ext_ref = copy(sim.pool.f)
            for lim! in (zhang_shu_limiter_2d!, subcell_limiter_2d!)
                f_test = copy(f_ext_ref)
                lim!(f_test, sim.basis, n_act, mask.ext_mask, mask.cell_type, sim.pool.block_coords)
                @test minimum(f_test) >= 0.0
                ext_unchanged = true
                int_zero = true
                for b in 1:n_act
                    ix, iy = Int(sim.pool.block_coords[1, b]), Int(sim.pool.block_coords[2, b])
                    for ay in 1:P, ax in 1:P
                        if mask.ext_mask[ax, ay, ix, iy]
                            ext_unchanged &= @view(f_test[:, :, :, ax, ay, b]) == @view(f_ext_ref[:, :, :, ax, ay, b])
                        else
                            int_zero &= all(iszero, @view(f_test[:, :, :, ax, ay, b]))
                        end
                    end
                end
                @test ext_unchanged
                @test int_zero
            end

            # (b) Undershoot on exterior cut-cell node preserves total exterior cut-cell mass strictly
            f_cut = copy(f_ext_ref)
            for b in 1:n_act
                ix, iy = Int(sim.pool.block_coords[1, b]), Int(sim.pool.block_coords[2, b])
                if mask.cell_type[ix, iy] == Int8(1)
                    for ay in 1:P, ax in 1:P
                        if mask.ext_mask[ax, ay, ix, iy]
                            f_cut[1, 1, 1, ax, ay, b] = -0.35
                            break
                        end
                    end
                end
            end
            function _ext_cut_mass_2d(arr)
                m = 0.0
                for b in 1:n_act
                    ix, iy = Int(sim.pool.block_coords[1, b]), Int(sim.pool.block_coords[2, b])
                    mask.cell_type[ix, iy] == Int8(1) || continue
                    for ay in 1:P, ax in 1:P
                        mask.ext_mask[ax, ay, ix, iy] || continue
                        wsp = w[ax] * w[ay]
                        for δ in 1:P, γ in 1:P, β in 1:P
                            m += arr[β, γ, δ, ax, ay, b] * (w[β] * w[γ] * w[δ] * wsp)
                        end
                    end
                end
                return m
            end
            m_before = _ext_cut_mass_2d(f_cut)
            for lim! in (zhang_shu_limiter_2d!, subcell_limiter_2d!)
                f_test = copy(f_cut)
                lim!(f_test, sim.basis, n_act, mask.ext_mask, mask.cell_type, sim.pool.block_coords)
                @test minimum(f_test) >= 0.0
                @test isapprox(_ext_cut_mass_2d(f_test), m_before; rtol = 1.0e-13)
                int_zero_cut = true
                for b in 1:n_act
                    ix, iy = Int(sim.pool.block_coords[1, b]), Int(sim.pool.block_coords[2, b])
                    for ay in 1:P, ax in 1:P
                        mask.ext_mask[ax, ay, ix, iy] || (int_zero_cut &= all(iszero, @view(f_test[:, :, :, ax, ay, b])))
                    end
                end
                @test int_zero_cut
            end
        end

        # 2. 3D decoupled (P=3, Pv=2) & EllipsoidalObstacle exterior mass conservation
        obs3 = EllipsoidalObstacle(; center = (0.0, 0.0, 0.0), semi_axes = (1.1, 0.9, 1.0), field_bc = :insulating)
        sim3m = Simulation(
            backend; dim = 3, Nx = 3, Ny = 3, Nz = 3, Nv = (1, 1, 1), P = 3, Pv = 2,
            x_bounds = (-1.5, 1.5), y_bounds = (-1.5, 1.5), z_bounds = (-1.5, 1.5),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0))
        )
        sim3m.pool.f .= 1.0 .+ 0.2 .* rand(Xoshiro(205), size(sim3m.pool.f)...)
        mask3 = LingXiaoBoltz.Obstacles._get_obstacle_spatial_mask(sim3m.fields, obs3, sim3m.grid, sim3m.basis, sim3m.work)
        w3 = sim3m.basis.w
        wv3 = gll_basis(Val(2), Float64).w
        for b in 1:sim3m.mgr.n_active
            ix, iy, iz = Int(sim3m.pool.block_coords[1, b]), Int(sim3m.pool.block_coords[2, b]), Int(sim3m.pool.block_coords[3, b])
            if mask3.cell_type[ix, iy, iz] == Int8(1)
                for az in 1:3, ay in 1:3, ax in 1:3
                    if mask3.ext_mask[ax, ay, az, ix, iy, iz]
                        sim3m.pool.f[1, 1, 1, ax, ay, az, b] = -0.25
                        break
                    else
                        sim3m.pool.f[:, :, :, ax, ay, az, b] .= -0.4
                    end
                end
            end
        end
        function _ext_cut_mass_3d(arr)
            m = 0.0
            for b in 1:sim3m.mgr.n_active
                ix, iy, iz = Int(sim3m.pool.block_coords[1, b]), Int(sim3m.pool.block_coords[2, b]), Int(sim3m.pool.block_coords[3, b])
                mask3.cell_type[ix, iy, iz] == Int8(1) || continue
                for az in 1:3, ay in 1:3, ax in 1:3
                    mask3.ext_mask[ax, ay, az, ix, iy, iz] || continue
                    wsp = w3[ax] * w3[ay] * w3[az]
                    for δ in 1:2, γ in 1:2, β in 1:2
                        m += arr[β, γ, δ, ax, ay, az, b] * (wv3[β] * wv3[γ] * wv3[δ] * wsp)
                    end
                end
            end
            return m
        end
        m3_before = _ext_cut_mass_3d(sim3m.pool.f)
        for lim3! in (zhang_shu_limiter_3d!, subcell_limiter_3d!)
            f3 = copy(sim3m.pool.f)
            lim3!(f3, sim3m.basis, sim3m.mgr.n_active, mask3.ext_mask, mask3.cell_type, sim3m.pool.block_coords)
            @test minimum(f3) >= 0.0
            @test isapprox(_ext_cut_mass_3d(f3), m3_before; rtol = 1.0e-13)
        end

        # 3. End-to-end 2D3V flow-past-obstacle Simulation / step! verification
        #    Exercises the full lunar-wake / :insulating setup across (:lowstorage_rk2, :ssprk3)
        #    and (:zhang_shu, :subcell) to verify elimination of cut-cell drainage, [[Ez]] jumps,
        #    and the By vertical strip.
        function _run_2d_wake_test(; stepper::Symbol = :lowstorage_rk2, limiter_mode::Symbol = :zhang_shu, n_steps::Int = 15)
            Nx, Ny = 18, 12
            sim = Simulation(
                backend; dim = 2, Nx = Nx, Ny = Ny, Nv = (2, 2, 2), P = 4,
                x_bounds = (-4.0, 6.0), y_bounds = (-3.0, 3.0),
                v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                stepper = stepper, limiter_mode = limiter_mode,
                cfl = 0.25, qm = 1.0, periodic_x = false, periodic_y = false
            )
            obs = SphericalObstacle(; center = (-1.5, 0.0, 0.0), radius = 0.8, particle_bc = :absorbing, field_bc = :insulating)
            bcs = DomainBoundaries2D(
                x_min = InflowBoundary(n0 = 1.0, u0 = (1.5, 0.0, 0.0), T0 = 0.5, B1_ext = (0.0, 1.0, 0.0)),
                x_max = OutflowBoundary(), y_min = OutflowBoundary(), y_max = OutflowBoundary()
            )
            (; grid, basis, pool, mgr, fields) = sim
            ξ, w = basis.ξ, basis.w
            vth = 0.5; vth2 = 2.0 * vth^2; u_in = 1.5
            qx = sum(w[β] * exp(-((grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))) - u_in)^2 / vth2) for ivx in 1:2, β in 1:4) * 0.5 * grid.dv[1]
            qy = sum(w[γ] * exp(-(grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1)))^2 / vth2) for ivy in 1:2, γ in 1:4) * 0.5 * grid.dv[2]
            qz = sum(w[δ] * exp(-(grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1)))^2 / vth2) for ivz in 1:2, δ in 1:4) * 0.5 * grid.dv[3]
            norm_c = 1.0 / (qx * qy * qz)
            fill!(fields.Bx, 0.0); fill!(fields.By, 1.0); fill!(fields.Bz, 0.0); fill!(fields.psi, 0.0)
            function _fill_2d_wake!(f, By, block_coords, ξ, xmin, dx, ymin, dy, vmin, dv, u_in, norm_c, vth2, n_active)
                @inbounds for b in 1:n_active
                    ix, iy = block_coords[1, b], block_coords[2, b]
                    ivx, ivy, ivz = block_coords[3, b], block_coords[4, b], block_coords[5, b]
                    for ay in 1:4, ax in 1:4
                        x = xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
                        y = ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
                        in_moon = hypot(x + 1.5, y) <= 0.8
                        in_wake = (x > -1.5) && (abs(y) < 0.8 + 0.25 * (x + 1.5))
                        n_loc, ux_loc, uy_loc = 1.0, u_in, 0.0
                        if in_moon
                            n_loc = 0.0
                        elseif in_wake
                            dxw = x + 1.5
                            wf = clamp(abs(y) / (0.8 + 0.22 * dxw), 0.0, 1.0)
                            n_loc = 0.08 + 0.92 * (wf^1.5)
                            uy_loc = -sign(y) * 0.4 * (1.0 - wf) * exp(-dxw / 4.0)
                            ux_loc = u_in * (0.6 + 0.4 * wf)
                        end
                        for δ in 1:4, γ in 1:4, β in 1:4
                            vx = vmin[1] + (ivx - 1) * dv[1] + 0.5 * (ξ[β] + 1.0) * dv[1]
                            vy = vmin[2] + (ivy - 1) * dv[2] + 0.5 * (ξ[γ] + 1.0) * dv[2]
                            vz = vmin[3] + (ivz - 1) * dv[3] + 0.5 * (ξ[δ] + 1.0) * dv[3]
                            f[β, γ, δ, ax, ay, b] = in_moon ? 0.0 :
                                n_loc * norm_c * exp(-((vx - ux_loc)^2 + (vy - uy_loc)^2 + vz^2) / vth2)
                        end
                        if in_wake && !in_moon
                            By[ax, ay, ix, iy] = 1.0 + 0.35 * (1.0 - n_loc)
                        end
                    end
                end
                return nothing
            end
            _fill_2d_wake!(
                pool.f, fields.By, pool.block_coords, ξ,
                grid.xmin, grid.dx, grid.ymin, grid.dy, grid.vmin, grid.dv,
                u_in, norm_c, vth2, mgr.n_active
            )
            apply_obstacle_particles_2d!(pool, obs, grid, basis, mgr.n_active)
            apply_obstacle_fields_2d!(fields, obs, grid, basis; work = sim.work)

            for _ in 1:n_steps
                step!(
                    sim; dt = 0.006, boundary_cond = bcs, obstacle = obs,
                    periodic = false, n_sub = 8, eta = 0.008, upwind_fields = true,
                    n_floor = 0.08, apply_limiter = true, limiter_mode = limiter_mode
                )
            end
            compute_moments_2d!(fields, pool, basis, grid, mgr.n_active; n_floor = 0.08)
            return sim, obs, bcs
        end

        for (st, lm) in ((:lowstorage_rk2, :zhang_shu), (:lowstorage_rk2, :subcell), (:ssprk3, :zhang_shu))
            sim, obs, bcs = _run_2d_wake_test(; stepper = st, limiter_mode = lm, n_steps = 15)
            (; fields, basis, grid, pool, mgr) = sim
            ξ, w, q = basis.ξ, basis.w, basis.modal_hi
            r_near = obs.radius + 2.0 * max(grid.dx, grid.dy)

            # Positivity and strict interior zeroing
            @test minimum(pool.f) >= 0.0
            n_in_obs = 0
            obs_zero_ok = true
            for b in 1:mgr.n_active
                ix, iy = pool.block_coords[1, b], pool.block_coords[2, b]
                for ay in 1:4, ax in 1:4
                    x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[ax] + 1.0) * grid.dx
                    y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (ξ[ay] + 1.0) * grid.dy
                    if is_inside_obstacle(obs, x, y, 0.0)
                        n_in_obs += 1
                        obs_zero_ok &= all(iszero, @view(pool.f[:, :, :, ax, ay, b]))
                    end
                end
            end
            @test n_in_obs > 0 && obs_zero_ok

            # Cut-cell density bounds:
            # 1) No catastrophic leeward exterior drainage (was 0.0035 before mask-aware limiter)
            # 2) No dayside Gibbs pileup (was 1.68) or box-corner dip (was 0.712) on upstream cut face ix=4
            min_n_cut_ext = Inf
            max_n_dayside_cut = -Inf
            min_n_dayside_face = Inf
            for iy in 1:12, ix in 1:18
                has_in = false; has_out = false
                for ay in 1:4, ax in 1:4
                    x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[ax] + 1.0) * grid.dx
                    y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (ξ[ay] + 1.0) * grid.dy
                    d = obstacle_distance(obs, x, y, 0.0)
                    has_in |= (d <= 0.0)
                    has_out |= (d > 0.0)
                end
                (has_in && has_out) || continue
                for ay in 1:4, ax in 1:4
                    x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[ax] + 1.0) * grid.dx
                    y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (ξ[ay] + 1.0) * grid.dy
                    if obstacle_distance(obs, x, y, 0.0) > 0.0
                        nv = fields.n[ax, ay, ix, iy]
                        min_n_cut_ext = min(min_n_cut_ext, nv)
                        if x < obs.center[1]
                            max_n_dayside_cut = max(max_n_dayside_cut, nv)
                            if ix == 4 && ax == 1 && (5 <= iy <= 8)
                                min_n_dayside_face = min(min_n_dayside_face, nv)
                            end
                        end
                    end
                end
            end
            @test min_n_cut_ext >= (lm === :zhang_shu ? 0.07 : 0.05)
            @test max_n_dayside_cut < 1.05
            @test min_n_dayside_face > 0.92

            # Downstream face (6,6)[4,4] vs (7,6)[1,4] velocity and Ez preservation & physical Lorentz/Ohm signs
            @test fields.ux[4, 4, 6, 6] > (lm === :zhang_shu ? 0.5 : 0.35)
            @test fields.Ez[4, 4, 6, 6] < -0.5
            @test fields.uz[2, 4, 10, 6] < (lm === :zhang_shu ? -0.1 : -0.001)
            @test abs(fields.Ez[4, 4, 6, 6] - fields.Ez[1, 4, 7, 6]) < (lm === :zhang_shu ? 0.12 : 0.3)
            # Insulating harmonic E penetrates deep interior core cell (5, 6) rather than collapsing to 0
            @test maximum(abs, view(fields.Ez, :, :, 5, 6)) > 0.5

            # Near-obstacle [[Ez]] face jumps and By vertical strip elimination
            max_jEz_x = maximum(
                abs(fields.Ez[1, ay, ix + 1, iy] - fields.Ez[4, ay, ix, iy])
                    for iy in 1:12, ix in 1:17, ay in 1:4
            )
            max_jEz_y = maximum(
                abs(fields.Ez[ax, 1, ix, iy + 1] - fields.Ez[ax, 4, ix, iy])
                    for iy in 1:11, ix in 1:18, ax in 1:4
            )
            @test max_jEz_x < (lm === :zhang_shu ? 0.2 : 0.35)
            @test max_jEz_y < 0.2

            by_min_near = Inf
            max_mod_x_near = 0.0
            for iy in 1:12, ix in 1:18
                near = false
                for ay in 1:4, ax in 1:4
                    x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[ax] + 1.0) * grid.dx
                    y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (ξ[ay] + 1.0) * grid.dy
                    if hypot(x + 1.5, y) <= r_near
                        near = true
                        by_min_near = min(by_min_near, fields.By[ax, ay, ix, iy])
                    end
                end
                if near
                    e_l2 = sum(
                        0.5 * w[ay] * sum(w[ax] * q[ax] * fields.By[ax, ay, ix, iy] for ax in 1:4)^2
                            for ay in 1:4
                    )
                    max_mod_x_near = max(max_mod_x_near, sqrt(e_l2))
                end
            end
            @test by_min_near > 0.9
            @test max_mod_x_near < 0.04

            # Zero steady-state allocations on obstacle + limiter step!
            _alloc_2d(s, bc, ob, m) = @allocated step!(
                s; dt = 0.006, boundary_cond = bc, obstacle = ob,
                periodic = false, n_sub = 8, eta = 0.008, upwind_fields = true,
                n_floor = 0.08, apply_limiter = true, limiter_mode = m
            )
            _alloc_2d(sim, bcs, obs, lm)
            allocs = _alloc_2d(sim, bcs, obs, lm)
            @test allocs == 0
        end

        # 4. End-to-end 3D3V :insulating + mask-aware limiter Simulation / step! test
        sim3 = Simulation(
            backend; dim = 3, Nx = 6, Ny = 6, Nz = 6, Nv = (2, 2, 2), P = 3, Pv = 2,
            x_bounds = (-3.0, 3.0), y_bounds = (-3.0, 3.0), z_bounds = (-3.0, 3.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            stepper = :lowstorage_rk2, periodic_x = false, periodic_y = false, periodic_z = false
        )
        obs3s = SphericalObstacle(; center = (0.0, 0.0, 0.0), radius = 1.0, particle_bc = :absorbing, field_bc = :insulating)
        bcs3 = DomainBoundaries3D(
            x_min = InflowBoundary(n0 = 1.0, u0 = (1.2, 0.0, 0.0), T0 = 0.5, B1_ext = (0.0, 1.0, 0.0)),
            x_max = OutflowBoundary(), y_min = OutflowBoundary(), y_max = OutflowBoundary(),
            z_min = OutflowBoundary(), z_max = OutflowBoundary()
        )
        g3, b3 = sim3.grid, sim3.basis
        bv3 = gll_basis(Val(2), Float64)
        vth3 = 0.5
        for b in 1:sim3.mgr.n_active
            ix, iy, iz = sim3.pool.block_coords[1, b], sim3.pool.block_coords[2, b], sim3.pool.block_coords[3, b]
            ivx, ivy, ivz = sim3.pool.block_coords[4, b], sim3.pool.block_coords[5, b], sim3.pool.block_coords[6, b]
            for az in 1:3, ay in 1:3, ax in 1:3
                x = g3.xmin + (ix - 1) * g3.dx + 0.5 * (b3.ξ[ax] + 1.0) * g3.dx
                y = g3.ymin + (iy - 1) * g3.dy + 0.5 * (b3.ξ[ay] + 1.0) * g3.dy
                z = g3.zmin + (iz - 1) * g3.dz + 0.5 * (b3.ξ[az] + 1.0) * g3.dz
                in_obs = is_inside_obstacle(obs3s, x, y, z)
                n_loc = in_obs ? 0.0 : (x > 0.0 && hypot(y, z) < 1.0 ? 0.15 : 1.0)
                for δ in 1:2, γ in 1:2, β in 1:2
                    vx = g3.vmin[1] + (ivx - 1) * g3.dv[1] + 0.5 * (bv3.ξ[β] + 1.0) * g3.dv[1]
                    vy = g3.vmin[2] + (ivy - 1) * g3.dv[2] + 0.5 * (bv3.ξ[γ] + 1.0) * g3.dv[2]
                    vz = g3.vmin[3] + (ivz - 1) * g3.dv[3] + 0.5 * (bv3.ξ[δ] + 1.0) * g3.dv[3]
                    sim3.pool.f[β, γ, δ, ax, ay, az, b] = n_loc * exp(-((vx - 1.2)^2 + vy^2 + vz^2) / (2 * vth3^2)) / (2π * vth3^2)^1.5
                end
            end
        end
        fill!(sim3.fields.Bx, 0.0); fill!(sim3.fields.By, 1.0); fill!(sim3.fields.Bz, 0.0); fill!(sim3.fields.psi, 0.0)
        apply_obstacle_particles_3d!(sim3.pool, obs3s, g3, b3, sim3.mgr.n_active)
        apply_obstacle_fields_3d!(sim3.fields, obs3s, g3, b3; work = sim3.work)
        for _ in 1:4
            step!(sim3; dt = 0.005, boundary_cond = bcs3, obstacle = obs3s, periodic = false, n_sub = 4, eta = 0.008, n_floor = 0.05, apply_limiter = true)
        end
        @test minimum(sim3.pool.f) >= 0.0
        obs3_masked = 0
        obs3_zero_ok = true
        for b in 1:sim3.mgr.n_active
            ix, iy, iz = sim3.pool.block_coords[1, b], sim3.pool.block_coords[2, b], sim3.pool.block_coords[3, b]
            for az in 1:3, ay in 1:3, ax in 1:3
                x = g3.xmin + (ix - 1) * g3.dx + 0.5 * (b3.ξ[ax] + 1.0) * g3.dx
                y = g3.ymin + (iy - 1) * g3.dy + 0.5 * (b3.ξ[ay] + 1.0) * g3.dy
                z = g3.zmin + (iz - 1) * g3.dz + 0.5 * (b3.ξ[az] + 1.0) * g3.dz
                if is_inside_obstacle(obs3s, x, y, z)
                    obs3_zero_ok &= all(iszero, view(sim3.pool.f, :, :, :, ax, ay, az, b))
                    obs3_masked += 1
                end
            end
        end
        @test obs3_masked > 0
        @test obs3_zero_ok

        # Zero steady-state allocations on 3D masked limiters (Pv == P and Pv != P)
        _alloc_3d_zs(s, m) = @allocated zhang_shu_limiter_3d!(s.pool.f, s.basis, s.mgr.n_active, m.ext_mask, m.cell_type, s.pool.block_coords)
        _alloc_3d_sc(s, m) = @allocated subcell_limiter_3d!(s.pool.f, s.basis, s.mgr.n_active, m.ext_mask, m.cell_type, s.pool.block_coords)
        _alloc_3d_zs7(s, m) = @allocated zhang_shu_limiter_3d!(s.pool.f, s.basis, s.basis, s.mgr.n_active, m.ext_mask, m.cell_type, s.pool.block_coords)
        _alloc_3d_zs4(s) = @allocated zhang_shu_limiter_3d!(s.pool.f, s.basis, s.basis, s.mgr.n_active)

        sim3_eq = Simulation(
            backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (1, 1, 1), P = 3, Pv = 3,
            x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0), z_bounds = (-2.0, 2.0),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0))
        )
        sim3_eq.pool.f .= 1.0
        m3_eq = LingXiaoBoltz.Obstacles._get_obstacle_spatial_mask(sim3_eq.fields, obs3s, sim3_eq.grid, sim3_eq.basis, sim3_eq.work)
        _alloc_3d_zs(sim3_eq, m3_eq); _alloc_3d_sc(sim3_eq, m3_eq)
        _alloc_3d_zs7(sim3_eq, m3_eq); _alloc_3d_zs4(sim3_eq)
        @test _alloc_3d_zs(sim3_eq, m3_eq) == 0
        @test _alloc_3d_sc(sim3_eq, m3_eq) == 0
        @test _alloc_3d_zs7(sim3_eq, m3_eq) == 0
        @test _alloc_3d_zs4(sim3_eq) == 0

        # Explicit 7-arg / 4-arg P == Pv zhang_shu_limiter_3d! matches 6-arg / 3-arg bitwise on non-uniform cut-cell data
        f_ref_m = copy(sim3_eq.pool.f)
        for b in 1:sim3_eq.mgr.n_active
            f_ref_m[1, 1, 1, 2, 2, 2, b] = -0.25
        end
        f_7arg = copy(f_ref_m)
        zhang_shu_limiter_3d!(f_ref_m, sim3_eq.basis, sim3_eq.mgr.n_active, m3_eq.ext_mask, m3_eq.cell_type, sim3_eq.pool.block_coords)
        zhang_shu_limiter_3d!(f_7arg, sim3_eq.basis, sim3_eq.basis, sim3_eq.mgr.n_active, m3_eq.ext_mask, m3_eq.cell_type, sim3_eq.pool.block_coords)
        @test f_7arg == f_ref_m
        @test minimum(f_7arg) >= 0.0

        # Zero allocations for decoupled 3D Pv != P (including P = 4, Pv = 2) and full step!
        for (P_d, Pv_d) in ((4, 2), (4, 3))
            sim3_pv = Simulation(
                backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (1, 1, 1), P = P_d, Pv = Pv_d,
                x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0), z_bounds = (-2.0, 2.0),
                v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                periodic_x = false, periodic_y = false, periodic_z = false
            )
            sim3_pv.pool.f .= 1.0
            m3_pv = LingXiaoBoltz.Obstacles._get_obstacle_spatial_mask(sim3_pv.fields, obs3s, sim3_pv.grid, sim3_pv.basis, sim3_pv.work)
            _alloc_3d_zs(sim3_pv, m3_pv); _alloc_3d_sc(sim3_pv, m3_pv)
            @test _alloc_3d_zs(sim3_pv, m3_pv) == 0
            @test _alloc_3d_sc(sim3_pv, m3_pv) == 0

            if P_d == 4 && Pv_d == 2
                bcs3_out = DomainBoundaries3D(
                    x_min = OutflowBoundary(), x_max = OutflowBoundary(),
                    y_min = OutflowBoundary(), y_max = OutflowBoundary(),
                    z_min = OutflowBoundary(), z_max = OutflowBoundary()
                )
                sim3_pv.fields.By .= 1.0
                _alloc_step3(s, bc, ob, lm) = @allocated step!(
                    s; dt = 0.005, boundary_cond = bc, obstacle = ob,
                    periodic = false, apply_limiter = true, limiter_mode = lm
                )
                for lm in (:zhang_shu, :subcell)
                    _alloc_step3(sim3_pv, bcs3_out, obs3s, lm)
                    @test _alloc_step3(sim3_pv, bcs3_out, obs3s, lm) == 0
                end
            end
        end

        # Mixed obstacle precision FTO != FT in 2D apply_obstacle_fields_2d! and step!
        sim2_mix = Simulation(
            backend; dim = 2, Nx = 6, Ny = 6, Nv = (1, 1, 1), P = 4,
            x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            periodic_x = false, periodic_y = false
        )
        bcs2_mix = DomainBoundaries2D(
            x_min = OutflowBoundary(), x_max = OutflowBoundary(),
            y_min = OutflowBoundary(), y_max = OutflowBoundary()
        )
        for fbc in (:insulating, :conducting)
            obs2_f32 = SphericalObstacle(; center = (0.0, 0.0, 0.0), radius = 0.8, field_bc = fbc, FT = Float32)
            sim2_mix.pool.f .= 1.0
            fill!(sim2_mix.fields.Bx, 0.0); fill!(sim2_mix.fields.By, 1.0); fill!(sim2_mix.fields.Bz, 0.0)
            fill!(sim2_mix.fields.Ex, 0.0); fill!(sim2_mix.fields.Ey, 0.0); fill!(sim2_mix.fields.Ez, -1.0)
            apply_obstacle_particles_2d!(sim2_mix.pool, obs2_f32, sim2_mix.grid, sim2_mix.basis, sim2_mix.mgr.n_active)
            apply_obstacle_fields_2d!(sim2_mix.fields, obs2_f32, sim2_mix.grid, sim2_mix.basis; work = sim2_mix.work)
            if fbc === :insulating
                # Harmonic interior Ez stays non-zero near -1.0 from exterior boundary
                @test minimum(sim2_mix.fields.Ez) < -0.9
                @test abs(sim2_mix.fields.Ez[4, 4, 3, 3] + 1.0) < 0.05
            else
                # Conducting core smoothly damps Ez and By at the center node (0, 0) = [4, 4, 3, 3]
                @test abs(sim2_mix.fields.Ez[4, 4, 3, 3]) < 1.0e-12
                @test sim2_mix.fields.By[4, 4, 3, 3] < 0.96
            end
            step!(
                sim2_mix; dt = 0.005, boundary_cond = bcs2_mix, obstacle = obs2_f32,
                periodic = false, apply_limiter = true
            )
            @test minimum(sim2_mix.pool.f) >= 0.0
        end
    end

    _measure_obs_field_alloc(fn, fields, obs, g, b, work) = @allocated fn(fields, obs, g, b; work = work)
    _measure_obs_step_alloc(sim, bcs, obs) = @allocated step!(
        sim; dt = 0.005, boundary_cond = bcs, obstacle = obs, periodic = false, apply_limiter = true
    )

    @testset "Float32 Insulating PCG Warm-Start & Mixed-Precision 3D Step" begin
        # (a) Float32 warm-started :insulating E -> 0 drop in 2D & 3D (both uniform -1 -> 0 and non-uniform -> 0)
        for dim in (2, 3), non_uniform_E in (false, true)
            obs_f32 = if dim == 2
                SphericalObstacle(; center = (0.0, 0.0, 0.0), radius = 0.85, field_bc = :insulating, FT = Float64)
            else
                EllipsoidalObstacle(; center = (0.0, 0.0, 0.0), semi_axes = (0.9, 0.75, 0.8), field_bc = :insulating, FT = Float64)
            end
            sim_f32 = if dim == 2
                Simulation(
                    backend; dim = 2, Nx = 6, Ny = 6, Nv = (1, 1, 1), P = 4, Pv = 2,
                    x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0),
                    v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                    FT = Float32, FTF = Float32, periodic_x = false, periodic_y = false
                )
            else
                Simulation(
                    backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (1, 1, 1), P = 4, Pv = 2,
                    x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0), z_bounds = (-2.0, 2.0),
                    v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                    FT = Float32, FTF = Float32, periodic_x = false, periodic_y = false, periodic_z = false
                )
            end
            g, b = sim_f32.grid, sim_f32.basis
            if dim == 2
                for iy in 1:6, ix in 1:6, ay in 1:4, ax in 1:4
                    x = g.xmin + (ix - 1) * g.dx + 0.5 * (b.ξ[ax] + 1.0) * g.dx
                    y = g.ymin + (iy - 1) * g.dy + 0.5 * (b.ξ[ay] + 1.0) * g.dy
                    sim_f32.fields.Ez[ax, ay, ix, iy] = non_uniform_E ?
                        Float32(-(1.0 + 0.25 * sin(x) * cos(y))) : -1.0f0
                end
                apply_obstacle_fields_2d!(sim_f32.fields, obs_f32, g, b; work = sim_f32.work)
                fill!(sim_f32.fields.Ez, 0.0f0)
                apply_obstacle_fields_2d!(sim_f32.fields, obs_f32, g, b; work = sim_f32.work)
                alloc_drop = _measure_obs_field_alloc(apply_obstacle_fields_2d!, sim_f32.fields, obs_f32, g, b, sim_f32.work)
                @test alloc_drop == 0
            else
                for iz in 1:4, iy in 1:4, ix in 1:4, az in 1:4, ay in 1:4, ax in 1:4
                    x = g.xmin + (ix - 1) * g.dx + 0.5 * (b.ξ[ax] + 1.0) * g.dx
                    y = g.ymin + (iy - 1) * g.dy + 0.5 * (b.ξ[ay] + 1.0) * g.dy
                    z = g.zmin + (iz - 1) * g.dz + 0.5 * (b.ξ[az] + 1.0) * g.dz
                    sim_f32.fields.Ez[ax, ay, az, ix, iy, iz] = non_uniform_E ?
                        Float32(-(1.0 + 0.25 * sin(x) * cos(y) * cos(z))) : -1.0f0
                end
                apply_obstacle_fields_3d!(sim_f32.fields, obs_f32, g, b; work = sim_f32.work)
                fill!(sim_f32.fields.Ez, 0.0f0)
                apply_obstacle_fields_3d!(sim_f32.fields, obs_f32, g, b; work = sim_f32.work)
                alloc_drop = _measure_obs_field_alloc(apply_obstacle_fields_3d!, sim_f32.fields, obs_f32, g, b, sim_f32.work)
                @test alloc_drop == 0
            end
            @test all(isfinite, sim_f32.fields.Ez)
            @test maximum(abs, sim_f32.fields.Ez) == 0.0f0
        end

        # (b) Multi-order downward E_ext drops (1 call), oscillating E_ext, and exact harmonic extension
        #     across 2D & 3D, Float32 & Float64, and native CPU & forced KA CPU paths
        for force_ka in (false, true)
            LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = force_ka
            try
                dim_ft_cases = force_ka ?
                    ((2, Float32),) :
                    ((2, Float32), (2, Float64), (3, Float32), (3, Float64))
                for (dim, FT) in dim_ft_cases
                    obs = dim == 2 ?
                        SphericalObstacle(; center = (0.0, 0.0, 0.0), radius = 0.85, field_bc = :insulating, FT = Float64) :
                        EllipsoidalObstacle(; center = (0.0, 0.0, 0.0), semi_axes = (0.9, 0.75, 0.8), field_bc = :insulating, FT = Float64)
                    sim = if dim == 2
                        Simulation(
                            backend; dim = 2, Nx = 6, Ny = 6, Nv = (1, 1, 1), P = 4, Pv = 2,
                            x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0),
                            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                            FT = FT, FTF = FT, periodic_x = false, periodic_y = false
                        )
                    else
                        Simulation(
                            backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (1, 1, 1), P = 4, Pv = 2,
                            x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0), z_bounds = (-2.0, 2.0),
                            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                            FT = FT, FTF = FT, periodic_x = false, periodic_y = false, periodic_z = false
                        )
                    end
                    g, b = sim.grid, sim.basis
                    fn = dim == 2 ? apply_obstacle_fields_2d! : apply_obstacle_fields_3d!
                    tol = FT === Float32 ? 1.0e-4 : 1.0e-10

                    # Non-uniform harmonic polynomial (∇²h_pat ≡ 0) and non-harmonic pat
                    h_pat = similar(sim.fields.Ez)
                    nh_pat = similar(sim.fields.Ez)
                    if dim == 2
                        for iy in 1:6, ix in 1:6, ay in 1:4, ax in 1:4
                            x = g.xmin + (ix - 1) * g.dx + 0.5 * (b.ξ[ax] + 1.0) * g.dx
                            y = g.ymin + (iy - 1) * g.dy + 0.5 * (b.ξ[ay] + 1.0) * g.dy
                            h_pat[ax, ay, ix, iy] = FT(1.0 + 0.2 * (x^2 - y^2) + 0.15 * x - 0.1 * y)
                            nh_pat[ax, ay, ix, iy] = FT(1.0 + 0.25 * sin(x) * cos(y))
                        end
                    else
                        for iz in 1:4, iy in 1:4, ix in 1:4, az in 1:4, ay in 1:4, ax in 1:4
                            x = g.xmin + (ix - 1) * g.dx + 0.5 * (b.ξ[ax] + 1.0) * g.dx
                            y = g.ymin + (iy - 1) * g.dy + 0.5 * (b.ξ[ay] + 1.0) * g.dy
                            z = g.zmin + (iz - 1) * g.dz + 0.5 * (b.ξ[az] + 1.0) * g.dz
                            h_pat[ax, ay, az, ix, iy, iz] = FT(1.0 + 0.1 * (x^2 + y^2 - 2.0 * z^2) + 0.15 * x - 0.1 * y)
                            nh_pat[ax, ay, az, ix, iy, iz] = FT(1.0 + 0.25 * sin(x) * cos(y) * cos(z))
                        end
                    end
                    cold_f = deepcopy(sim.fields)

                    # Warm up both regular PCG and stale-warm-start reset paths before measuring steady-state allocations
                    @. sim.fields.Ez = h_pat
                    fn(sim.fields, obs, g, b; work = sim.work)
                    @. sim.fields.Ez = FT(1.0e-6) * h_pat
                    fn(sim.fields, obs, g, b; work = sim.work)

                    # 1-call multi-order downward drops (both uniform/harmonic and non-harmonic vs cold-start)
                    drops_full = FT === Float32 ?
                        [(FT(1.0), FT(1.0e-6)), (FT(1.0e3), FT(1.0e-10))] :
                        [(FT(1.0), FT(1.0e-9)), (FT(1.0e3), FT(1.0e-12))]
                    drops = force_ka ? drops_full[1:1] : drops_full
                    for (e1, e2) in drops
                        # Harmonic polynomial: verify directly against exact analytical solution
                        @. sim.fields.Ez = e1 * h_pat
                        fn(sim.fields, obs, g, b; work = sim.work)
                        @. sim.fields.Ez = e2 * h_pat
                        alloc_h = _measure_obs_field_alloc(fn, sim.fields, obs, g, b, sim.work)
                        !force_ka && @test alloc_h == 0
                        @test all(isfinite, sim.fields.Ez)
                        rel_err_h = maximum(abs, sim.fields.Ez .- e2 .* h_pat) / maximum(abs, e2 .* h_pat)
                        @test rel_err_h < tol

                        # Non-harmonic boundary: verify 1-call warm start matches cold-start reference
                        @. sim.fields.Ez = e1 * nh_pat
                        fn(sim.fields, obs, g, b; work = sim.work)
                        @. sim.fields.Ez = e2 * nh_pat
                        alloc_nh = _measure_obs_field_alloc(fn, sim.fields, obs, g, b, sim.work)
                        !force_ka && @test alloc_nh == 0
                        @. cold_f.Ez = e2 * nh_pat
                        fn(cold_f, obs, g, b; work = nothing)
                        rel_err_nh = maximum(abs, sim.fields.Ez .- cold_f.Ez) / maximum(abs, cold_f.Ez)
                        @test rel_err_nh < tol
                    end

                    # Oscillating sequence
                    osc_seq = if force_ka
                        (FT(-1.0), FT(0.0))
                    elseif FT === Float32
                        (FT(1.0), FT(-1.0), FT(0.0), FT(-1.0e-6))
                    else
                        (FT(1.0), FT(-1.0), FT(0.0), FT(-1.0e-12))
                    end
                    for ev in osc_seq
                        @. sim.fields.Ez = ev * h_pat
                        alloc_osc = _measure_obs_field_alloc(fn, sim.fields, obs, g, b, sim.work)
                        !force_ka && @test alloc_osc == 0
                        @test all(isfinite, sim.fields.Ez)
                        if ev == zero(FT)
                            @test maximum(abs, sim.fields.Ez) == zero(FT)
                        else
                            rel_err_osc = maximum(abs, sim.fields.Ez .- ev .* h_pat) / maximum(abs, ev .* h_pat)
                            @test rel_err_osc < tol
                        end
                    end

                    # Small-amplitude normal fields (well above floatmin, must solve rather than skip to 0)
                    tiny_e = FT === Float32 ? FT(1.0e-19) : FT(1.0e-154)
                    fill!(sim.work.obstacle_laplace.u_prev[3], zero(FT))
                    @. sim.fields.Ez = tiny_e * h_pat
                    alloc_tiny = _measure_obs_field_alloc(fn, sim.fields, obs, g, b, sim.work)
                    !force_ka && @test alloc_tiny == 0
                    @test all(isfinite, sim.fields.Ez)
                    rel_err_tiny = maximum(abs, sim.fields.Ez .- tiny_e .* h_pat) / maximum(abs, tiny_e .* h_pat)
                    @test rel_err_tiny < tol
                end

                # 3D small-box L = 0.02 Float32 at E = 1e-17f0 (diagonal stiffness scales as O(h) ~ 1e-2)
                if !force_ka
                    obs_small = EllipsoidalObstacle(;
                        center = (0.0, 0.0, 0.0), semi_axes = (0.009, 0.0075, 0.008),
                        field_bc = :insulating, FT = Float64
                    )
                    sim_small = Simulation(
                        backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (1, 1, 1), P = 4, Pv = 2,
                        x_bounds = (-0.02, 0.02), y_bounds = (-0.02, 0.02), z_bounds = (-0.02, 0.02),
                        v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                        FT = Float32, FTF = Float32, periodic_x = false, periodic_y = false, periodic_z = false
                    )
                    gs, bs = sim_small.grid, sim_small.basis
                    h_pat_s = similar(sim_small.fields.Ez)
                    for iz in 1:4, iy in 1:4, ix in 1:4, az in 1:4, ay in 1:4, ax in 1:4
                        x = gs.xmin + (ix - 1) * gs.dx + 0.5 * (bs.ξ[ax] + 1.0) * gs.dx
                        y = gs.ymin + (iy - 1) * gs.dy + 0.5 * (bs.ξ[ay] + 1.0) * gs.dy
                        z = gs.zmin + (iz - 1) * gs.dz + 0.5 * (bs.ξ[az] + 1.0) * gs.dz
                        sx, sy, sz = x / 0.01, y / 0.01, z / 0.01
                        h_pat_s[ax, ay, az, ix, iy, iz] = Float32(1.0 + 0.1 * (sx^2 + sy^2 - 2.0 * sz^2) + 0.15 * sx)
                    end
                    @. sim_small.fields.Ez = 1.0f-17 * h_pat_s
                    apply_obstacle_fields_3d!(sim_small.fields, obs_small, gs, bs; work = sim_small.work)
                    @. sim_small.fields.Ez = 1.0f-17 * h_pat_s
                    apply_obstacle_fields_3d!(sim_small.fields, obs_small, gs, bs; work = sim_small.work)
                    @. sim_small.fields.Ez = 1.0f-17 * h_pat_s
                    alloc_small = _measure_obs_field_alloc(
                        apply_obstacle_fields_3d!, sim_small.fields, obs_small, gs, bs, sim_small.work
                    )
                    @test alloc_small == 0
                    rel_err_small = maximum(abs, sim_small.fields.Ez .- 1.0f-17 .* h_pat_s) /
                        maximum(abs, 1.0f-17 .* h_pat_s)
                    @test rel_err_small < 1.0f-4
                end
            finally
                LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = false
            end
        end

        # (c) 3D mixed-precision (FTO=Float64, FT=Float32) EllipsoidalObstacle :insulating step!
        sim3_f32 = Simulation(
            backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (1, 1, 1), P = 4, Pv = 2,
            x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0), z_bounds = (-2.0, 2.0),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            FT = Float32, FTF = Float32, periodic_x = false, periodic_y = false, periodic_z = false
        )
        bcs3_f32 = DomainBoundaries3D(
            x_min = OutflowBoundary(), x_max = OutflowBoundary(),
            y_min = OutflowBoundary(), y_max = OutflowBoundary(),
            z_min = OutflowBoundary(), z_max = OutflowBoundary()
        )
        obs3_f64 = EllipsoidalObstacle(;
            center = (0.0, 0.0, 0.0), semi_axes = (0.9, 0.75, 0.8),
            field_bc = :insulating, FT = Float64
        )
        g32, b32 = sim3_f32.grid, sim3_f32.basis
        for b_idx in 1:sim3_f32.mgr.n_active
            ix = sim3_f32.pool.block_coords[1, b_idx]
            iy = sim3_f32.pool.block_coords[2, b_idx]
            iz = sim3_f32.pool.block_coords[3, b_idx]
            for az in 1:4, ay in 1:4, ax in 1:4
                x = g32.xmin + (ix - 1) * g32.dx + 0.5 * (b32.ξ[ax] + 1.0) * g32.dx
                y = g32.ymin + (iy - 1) * g32.dy + 0.5 * (b32.ξ[ay] + 1.0) * g32.dy
                sim3_f32.pool.f[:, :, :, ax, ay, az, b_idx] .= Float32(1.0 + 0.2 * sin(x) * cos(y))
                sim3_f32.fields.By[ax, ay, az, ix, iy, iz] = 1.0f0
                sim3_f32.fields.Ez[ax, ay, az, ix, iy, iz] = -1.0f0
            end
        end
        apply_obstacle_particles_3d!(sim3_f32.pool, obs3_f64, g32, b32, sim3_f32.mgr.n_active)
        apply_obstacle_fields_3d!(sim3_f32.fields, obs3_f64, g32, b32; work = sim3_f32.work)
        step!(sim3_f32; dt = 0.005, boundary_cond = bcs3_f32, obstacle = obs3_f64, periodic = false, apply_limiter = true)
        @test all(isfinite, sim3_f32.pool.f)
        @test minimum(sim3_f32.pool.f) >= 0.0f0
        @test all(isfinite, sim3_f32.fields.Ez)
        @test all(isfinite, sim3_f32.fields.By)
        alloc_step3_f32 = _measure_obs_step_alloc(sim3_f32, bcs3_f32, obs3_f64)
        @test alloc_step3_f32 == 0
    end

    @testset "Cut-Cell Sub-Cell Upwind FV Conservation (2D & 3D)" begin
        # Periodic 2D3V and 3D3V with E = B = 0 and a checkerboard of cut (cell_type == 1)
        # and exterior (cell_type == 2) elements: telescoping sub-cell FV fluxes must conserve
        # total phase-space integral to machine precision across DG <-> FV element interfaces.
        for P in (2, 4)
            sim2 = Simulation(
                backend; dim = 2, Nx = 4, Ny = 4, Nv = (2, 2, 1), P = P,
                x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0),
                v_bounds = ((-1.5, 1.5), (-1.5, 1.5), (-1.0, 1.0)),
                periodic_x = true, periodic_y = true
            )
            rng2 = Xoshiro(900 + P)
            sim2.pool.f .= 0.5 .+ rand(rng2, size(sim2.pool.f)...)
            sim2.pool.f0 .= sim2.pool.f
            ct2 = Int8[isodd(ix + iy) ? Int8(1) : Int8(2) for ix in 1:4, iy in 1:4]
            w = sim2.basis.w
            _mass2(arr) = begin
                s = 0.0
                for b in 1:size(arr, 6), ay in 1:P, ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
                    s += w[β] * w[γ] * w[δ] * w[ax] * w[ay] * arr[β, γ, δ, ax, ay, b]
                end
                s
            end
            m0 = _mass2(sim2.pool.f)
            dest2 = similar(sim2.pool.f)
            vlasov_dg_stage_update_2d!(
                dest2, sim2.pool.f, sim2.pool.f0, 1.0, 0.0, 0.005,
                sim2.pool, sim2.fields, sim2.basis, sim2.grid, size(sim2.pool.f, 6);
                cell_type = ct2
            )
            @test isapprox(_mass2(dest2), m0; rtol = 1.0e-13)
        end

        sim3 = Simulation(
            backend; dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (1, 1, 1), P = 3, Pv = 2,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            periodic_x = true, periodic_y = true, periodic_z = true
        )
        rng3 = Xoshiro(933)
        sim3.pool.f .= 0.5 .+ rand(rng3, size(sim3.pool.f)...)
        sim3.pool.f0 .= sim3.pool.f
        ct3 = Int8[isodd(ix + iy + iz) ? Int8(1) : Int8(2) for ix in 1:2, iy in 1:2, iz in 1:2]
        wx = sim3.basis.w
        wv = gll_basis(Val(2), Float64).w
        _mass3(arr) = begin
            s = 0.0
            for b in 1:size(arr, 7), az in 1:3, ay in 1:3, ax in 1:3, δ in 1:2, γ in 1:2, β in 1:2
                s += wv[β] * wv[γ] * wv[δ] * wx[ax] * wx[ay] * wx[az] * arr[β, γ, δ, ax, ay, az, b]
            end
            s
        end
        m0_3 = _mass3(sim3.pool.f)
        dest3 = similar(sim3.pool.f)
        vlasov_dg_stage_update_3d!(
            dest3, sim3.pool.f, sim3.pool.f0, 1.0, 0.0, 0.005,
            sim3.pool, sim3.fields, sim3.basis, sim3.grid, size(sim3.pool.f, 7);
            cell_type = ct3
        )
        @test isapprox(_mass3(dest3), m0_3; rtol = 1.0e-13)
    end

    @testset "Genuine Conservative :specular & :thermal Particle BCs (2D & 3D)" begin
        @test_throws ArgumentError SphericalObstacle(; particle_bc = :bogus)
        @test_throws ArgumentError CylindricalObstacle(; particle_bc = :bogus)
        @test_throws ArgumentError EllipsoidalObstacle(; particle_bc = :bogus)

        b3 = gll_basis(Val(3), Float64)
        wv3 = b3.w

        function _eval_boltz_surface(dim::Int, pbc::Symbol; surface_temp::Float64 = 0.2)
            ctr = dim == 2 ? (5.0, 5.0, 0.0) : (5.0, 5.0, 5.0)
            rad = dim == 2 ? 2.2 : 2.6
            obs = SphericalObstacle(; center = ctr, radius = rad, particle_bc = pbc, surface_temp = surface_temp)
            sim = dim == 2 ?
                Simulation(
                    backend; dim = 2, Nx = 8, Ny = 8, Nv = (4, 4, 2), P = 3,
                    x_bounds = (0.0, 10.0), y_bounds = (0.0, 10.0),
                    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-2.0, 2.0)),
                ) :
                Simulation(
                    backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (4, 4, 2), P = 3,
                    x_bounds = (0.0, 10.0), y_bounds = (0.0, 10.0), z_bounds = (0.0, 10.0),
                    v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-2.0, 2.0)),
                )
            grid = sim.grid
            pool = sim.pool
            n_act = sim.mgr.n_active
            hmax = dim == 2 ? max(grid.dx, grid.dy) : max(grid.dx, grid.dy, grid.dz)
            delta_p = min(rad, 1.5 * hmax)
            Jv = (0.5 * grid.dv[1]) * (0.5 * grid.dv[2]) * (0.5 * grid.dv[3])

            target = nothing
            for b in 1:n_act
                ix = Int(pool.block_coords[1, b]); iy = Int(pool.block_coords[2, b])
                iz = dim == 3 ? Int(pool.block_coords[3, b]) : 1
                xc = grid.xmin + (ix - 1) * grid.dx
                yc = grid.ymin + (iy - 1) * grid.dy
                zc = dim == 3 ? (grid.zmin + (iz - 1) * grid.dz) : 0.0
                if dim == 2
                    for ay in 1:3, ax in 1:3
                        x = xc + 0.5 * (b3.ξ[ax] + 1.0) * grid.dx
                        y = yc + 0.5 * (b3.ξ[ay] + 1.0) * grid.dy
                        d = obstacle_distance(obs, x, y, 0.0)
                        if -0.8 * delta_p < d < -1.0e-3
                            target = (ix, iy, iz, ax, ay, 1, obstacle_normal(obs, x, y, 0.0))
                            break
                        end
                    end
                else
                    for az in 1:3, ay in 1:3, ax in 1:3
                        x = xc + 0.5 * (b3.ξ[ax] + 1.0) * grid.dx
                        y = yc + 0.5 * (b3.ξ[ay] + 1.0) * grid.dy
                        z = zc + 0.5 * (b3.ξ[az] + 1.0) * grid.dz
                        d = obstacle_distance(obs, x, y, z)
                        if -0.8 * delta_p < d < -1.0e-3
                            target = (ix, iy, iz, ax, ay, az, obstacle_normal(obs, x, y, z))
                            break
                        end
                    end
                end
                target !== nothing && break
            end
            ix_t, iy_t, iz_t, ax_t, ay_t, az_t, n_hat = target
            tx, ty, tz = (-n_hat[2], n_hat[1], 0.0)
            tn = hypot(tx, ty)
            if tn < 1.0e-6
                tx, ty, tz = (1.0, 0.0, 0.0)
            else
                tx /= tn; ty /= tn
            end
            ux_seed = -1.2 * n_hat[1] + 0.6 * tx
            uy_seed = -1.2 * n_hat[2] + 0.6 * ty
            uz_seed = -1.2 * n_hat[3] + 0.6 * tz

            fill!(pool.f, 0.0)
            for b in 1:n_act
                Int(pool.block_coords[1, b]) == ix_t || continue
                Int(pool.block_coords[2, b]) == iy_t || continue
                dim == 3 && (Int(pool.block_coords[3, b]) == iz_t || continue)
                ivx = Int(pool.block_coords[dim + 1, b])
                ivy = Int(pool.block_coords[dim + 2, b])
                ivz = Int(pool.block_coords[dim + 3, b])
                for δ in 1:3, γ in 1:3, β in 1:3
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (b3.ξ[β] + 1.0))
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (b3.ξ[γ] + 1.0))
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (b3.ξ[δ] + 1.0))
                    if vx * n_hat[1] + vy * n_hat[2] + vz * n_hat[3] < -0.15
                        val = exp(-((vx - ux_seed)^2 + (vy - uy_seed)^2 + (vz - uz_seed)^2) / 0.35)
                        if dim == 2
                            pool.f[β, γ, δ, ax_t, ay_t, b] = val
                        else
                            pool.f[β, γ, δ, ax_t, ay_t, az_t, b] = val
                        end
                    end
                end
            end

            function _stats()
                n_tot = 0.0; ux_s = 0.0; uy_s = 0.0; uz_s = 0.0; ke_s = 0.0; in_max = 0.0
                for b in 1:n_act
                    Int(pool.block_coords[1, b]) == ix_t || continue
                    Int(pool.block_coords[2, b]) == iy_t || continue
                    dim == 3 && (Int(pool.block_coords[3, b]) == iz_t || continue)
                    ivx = Int(pool.block_coords[dim + 1, b])
                    ivy = Int(pool.block_coords[dim + 2, b])
                    ivz = Int(pool.block_coords[dim + 3, b])
                    for δ in 1:3, γ in 1:3, β in 1:3
                        val = dim == 2 ? pool.f[β, γ, δ, ax_t, ay_t, b] : pool.f[β, γ, δ, ax_t, ay_t, az_t, b]
                        vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (b3.ξ[β] + 1.0))
                        vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (b3.ξ[γ] + 1.0))
                        vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (b3.ξ[δ] + 1.0))
                        vn = vx * n_hat[1] + vy * n_hat[2] + vz * n_hat[3]
                        vn <= 0.0 && (in_max = max(in_max, abs(val)))
                        w = Jv * wv3[β] * wv3[γ] * wv3[δ] * val
                        n_tot += w
                        ux_s += w * vx; uy_s += w * vy; uz_s += w * vz
                        ke_s += 0.5 * w * (vx * vx + vy * vy + vz * vz)
                    end
                end
                inv_n = n_tot > 0.0 ? inv(n_tot) : 0.0
                u_n = (ux_s * n_hat[1] + uy_s * n_hat[2] + uz_s * n_hat[3]) * inv_n
                u_t = (ux_s * tx + uy_s * ty + uz_s * tz) * inv_n
                return (; n = n_tot, u_n, u_t, ke = ke_s, in_max)
            end

            before = _stats()
            if dim == 2
                apply_obstacle_particles_2d!(pool, obs, grid, b3, n_act)
            else
                apply_obstacle_particles_3d!(pool, obs, grid, b3, n_act)
            end
            after = _stats()
            return before, after
        end

        for dim in (2, 3)
            _, a_abs = _eval_boltz_surface(dim, :absorbing)
            @test a_abs.n == 0.0

            b_sp, a_sp = _eval_boltz_surface(dim, :specular)
            @test b_sp.n > 0.0
            @test isapprox(a_sp.n, b_sp.n; rtol = 1.0e-11)
            @test a_sp.in_max == 0.0
            @test b_sp.u_n < 0.0 && a_sp.u_n > 0.0
            @test isapprox(a_sp.u_t, b_sp.u_t; rtol = 0.05)
            @test isapprox(a_sp.ke, b_sp.ke; rtol = 0.05)

            b_th1, a_th1 = _eval_boltz_surface(dim, :thermal; surface_temp = 0.15)
            _, a_th2 = _eval_boltz_surface(dim, :thermal; surface_temp = 0.8)
            @test isapprox(a_th1.n, b_th1.n; rtol = 1.0e-11)
            @test a_th1.in_max == 0.0
            @test a_th1.u_n > 0.0
            @test abs(a_th1.u_t) < 1.0e-10
            @test a_th2.ke > a_th1.ke
        end

        # 1-step step! smoke test in 2D with :specular and :thermal
        for pbc in (:specular, :thermal)
            sim_s = Simulation(
                backend; dim = 2, Nx = 6, Ny = 6, Nv = (2, 2, 2), P = 3,
                x_bounds = (-3.0, 3.0), y_bounds = (-3.0, 3.0),
                v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            )
            sim_s.pool.f .= 0.5
            sim_s.pool.f0 .= 0.5
            obs_s = SphericalObstacle(; center = (0.0, 0.0, 0.0), radius = 1.2, particle_bc = pbc, surface_temp = 0.2)
            step!(sim_s; dt = 0.005, obstacle = obs_s)
            @test all(isfinite, sim_s.pool.f)
            @test minimum(sim_s.pool.f) >= 0.0
        end
    end
end
