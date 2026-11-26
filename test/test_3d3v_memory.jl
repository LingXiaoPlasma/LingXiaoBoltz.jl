using Test
using LingXiaoBoltz
using LingXiaoBoltz.BlockSparse: activate_halo_blocks!, prune_empty_blocks!
using LingXiaoBoltz.CFLAlleviation: boris_rotation_step_3d!
using KernelAbstractions
using LinearAlgebra

@isdefined(is_full_tier) || include(joinpath(@__DIR__, "test_utils.jl"))

@testset "3D3V Memory & Block-Sparse + Decoupled (Px, Pv) Engine" begin
    @testset "Compact 3D Boundary Buffers, Signed Neighbors & Mixed Precision" begin
        Nx, Ny, Nz = 3, 2, 2
        Nv = (2, 2, 2)
        sim = Simulation(
            CPU(); dim = 3, Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
            x_bounds = (0.0, 3.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            periodic_x = false, periodic_y = false, periodic_z = false,
            FT = Float32, FTF = Float64, stepper = :lowstorage_rk2
        )
        n_v = prod(Nv)
        @test eltype(sim.pool.f) == Float32
        @test eltype(sim.fields.Bx) == Float64
        @test length(sim.pool.rhs) == 0
        # Compact face ghost buffers: size(..., 6) equals face block count, not full volume
        @test size(sim.pool.f_bc_x_left) == (4, 4, 4, 4, 4, Ny * Nz * n_v)
        @test size(sim.pool.f_bc_y_left) == (4, 4, 4, 4, 4, Nx * Nz * n_v)
        @test size(sim.pool.f_bc_z_left) == (4, 4, 4, 4, 4, Nx * Ny * n_v)

        # Signed neighbor convention on non-periodic faces
        coords = Array(sim.pool.block_coords)
        neigh = Array(sim.pool.neighbors)
        xmin_ok = true
        xmax_ok = true
        for b in 1:sim.mgr.n_active
            ix, iy, iz = coords[1, b], coords[2, b], coords[3, b]
            if ix == 1
                xmin_ok &= neigh[2, b] < 0 && (1 <= -neigh[2, b] <= Ny * Nz * n_v)
            else
                xmin_ok &= neigh[2, b] > 0
            end
            if ix == Nx
                xmax_ok &= neigh[1, b] < 0 && (1 <= -neigh[1, b] <= Ny * Nz * n_v)
            else
                xmax_ok &= neigh[1, b] > 0
            end
        end
        @test xmin_ok
        @test xmax_ok
    end

    @testset "2D3V & 3D3V Dynamic Block Sparsity, Halo Activation & Pruning" begin
        # 1. 2D3V Block-Sparse Lifecycle
        Nx2, Ny2 = 2, 2
        Nv2 = (6, 6, 6)
        sim2 = Simulation(
            CPU(); dim = 2, Nx = Nx2, Ny = Ny2, Nv = Nv2,
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            sparse = true, max_blocks = 400, FT = Float32, FTF = Float64, stepper = :lowstorage_rk2
        )
        n_seeded2 = seed_maxwellian_blocks_2d!(
            sim2.pool, sim2.mgr, sim2.basis, sim2.grid, Nx2, Ny2, Nv2;
            n0 = 1.0, u0 = (0.0, 0.0, 0.0), vth = 0.4, f_thresh = 1.0e-4
        )
        @test n_seeded2 == sim2.mgr.n_active
        ratio2 = get_active_block_ratio(sim2.mgr, Nx2, Ny2, Nv2)
        @test 0.0 < ratio2 < 0.25

        # Force a high value on a velocity face to trigger 10-face halo activation
        sim2.pool.f[:, :, :, :, :, 1] .= 1.0f-2
        n_act_before2 = sim2.mgr.n_active
        n_spawn2 = activate_halo_blocks!(sim2.pool, sim2.basis, sim2.grid, sim2.mgr, Nv2; Nx = Nx2, Ny = Ny2, f_spawn = 1.0e-5)
        @test sim2.mgr.n_active == n_act_before2 + n_spawn2
        res_prune2 = prune_empty_blocks!(sim2.pool, sim2.basis, sim2.grid, sim2.mgr, Nv2; Nx = Nx2, Ny = Ny2, f_prune = 1.0e-6)
        @test res_prune2.n_pruned >= 0

        # 2. 3D3V Block-Sparse Lifecycle + Specular Wall + Boris Rotation
        Nx3, Ny3, Nz3 = 2, 2, 2
        Nv3 = (6, 6, 6)
        sim3 = Simulation(
            CPU(); dim = 3, Nx = Nx3, Ny = Ny3, Nz = Nz3, Nv = Nv3,
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            periodic_x = false, periodic_y = true, periodic_z = true,
            sparse = true, max_blocks = 600, FT = Float32, FTF = Float64, stepper = :lowstorage_rk2
        )
        n_seeded3 = seed_maxwellian_blocks_3d!(
            sim3.pool, sim3.mgr, sim3.basis, sim3.grid, Nx3, Ny3, Nz3, Nv3;
            n0 = 1.0, u0 = (0.1, 0.0, 0.0), vth = 0.4, f_thresh = 1.0e-4,
            periodic_x = false, periodic_y = true, periodic_z = true
        )
        @test n_seeded3 == sim3.mgr.n_active
        ratio3 = get_active_block_ratio(sim3.mgr, Nx3, Ny3, Nz3, Nv3)
        @test 0.0 < ratio3 < 0.25

        # Test ConductingWallBoundary on sparse 3D3V grid (uses _lookup_block_3d binary search)
        bcs_wall = DomainBoundaries3D(
            x_min = ConductingWallBoundary(), x_max = ConductingWallBoundary(),
            y_min = PeriodicBoundary(), y_max = PeriodicBoundary(),
            z_min = PeriodicBoundary(), z_max = PeriodicBoundary()
        )
        apply_domain_boundaries_3d!(sim3.fields, sim3.pool, sim3.basis, sim3.grid, bcs_wall, sim3.mgr.n_active)
        @test all(isfinite, sim3.pool.f_bc_x_left)
        @test all(isfinite, sim3.pool.f_bc_x_right)

        # Test Boris rotation on sparse 3D3V grid
        fill!(sim3.fields.Bz, 0.5)
        boris_rotation_step_3d!(sim3.pool.f0, sim3.pool.f, sim3.pool, sim3.fields, sim3.basis, sim3.grid, 0.01f0; n_active = sim3.mgr.n_active)
        @test all(isfinite, @view sim3.pool.f0[:, :, :, :, :, :, 1:sim3.mgr.n_active])
        @test norm(@view sim3.pool.f0[:, :, :, :, :, :, 1:sim3.mgr.n_active]) > 0
    end

    @testset "Compact f_bc_* Buffers Across 1D3V/2D3V/3D3V (Periodic & Non-Periodic)" begin
        _pool_bytes(p) = sizeof(p.f) + sizeof(p.f0) + sizeof(p.rhs) +
            sizeof(p.block_coords) + sizeof(p.neighbors) + sum(sizeof, p.f_bc)

        # 1D3V periodic vs non-periodic
        sim1_per = Simulation(
            CPU(); dim = 1, Nx = 8, Nv = (3, 3, 3), P = 3,
            x_bounds = (0.0, 1.0), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            periodic_x = true, stepper = :ssprk3
        )
        @test size(sim1_per.pool.f_bc_left) == (3, 3, 3, 1)
        @test size(sim1_per.pool.f_bc_right) == (3, 3, 3, 1)
        @test _pool_bytes(sim1_per.pool) / sizeof(sim1_per.pool.f) < 3.1

        sim1_open = Simulation(
            CPU(); dim = 1, Nx = 8, Nv = (3, 3, 3), P = 3,
            x_bounds = (0.0, 1.0), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            periodic_x = false, stepper = :lowstorage_rk2
        )
        @test size(sim1_open.pool.f_bc_left) == (3, 3, 3, 27)
        @test size(sim1_open.pool.f_bc_right) == (3, 3, 3, 27)
        @test _pool_bytes(sim1_open.pool) / sizeof(sim1_open.pool.f) < 2.2

        # 2D3V periodic vs mixed periodic/open
        sim2_per = Simulation(
            CPU(); dim = 2, Nx = 8, Ny = 6, Nv = (2, 2, 2), P = 3,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            periodic_x = true, periodic_y = true, stepper = :ssprk3
        )
        @test size(sim2_per.pool.f_bc_x_left) == (3, 3, 3, 3, 1)
        @test size(sim2_per.pool.f_bc_y_right) == (3, 3, 3, 3, 1)
        @test _pool_bytes(sim2_per.pool) / sizeof(sim2_per.pool.f) < 3.1

        sim2_mix = Simulation(
            CPU(); dim = 2, Nx = 8, Ny = 6, Nv = (2, 2, 2), P = 3,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            periodic_x = false, periodic_y = true, stepper = :lowstorage_rk2
        )
        @test size(sim2_mix.pool.f_bc_x_left) == (3, 3, 3, 3, 6 * 8)
        @test size(sim2_mix.pool.f_bc_x_right) == (3, 3, 3, 3, 6 * 8)
        @test size(sim2_mix.pool.f_bc_y_left) == (3, 3, 3, 3, 1)
        @test size(sim2_mix.pool.f_bc_y_right) == (3, 3, 3, 3, 1)
        @test _pool_bytes(sim2_mix.pool) / sizeof(sim2_mix.pool.f) < 2.15

        # 3D3V periodic shrinks all six ghost arrays to trailing dim 1
        sim3_per = Simulation(
            CPU(); dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (2, 2, 2), P = 3,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            periodic_x = true, periodic_y = true, periodic_z = true, stepper = :ssprk3
        )
        for a in sim3_per.pool.f_bc
            @test size(a) == (3, 3, 3, 3, 3, 1)
        end
        @test _pool_bytes(sim3_per.pool) / sizeof(sim3_per.pool.f) < 3.05

        # Fault-sensitive check: non-zero ghost trace on non-periodic 1D & 2D faces drives flux
        sim2_mix.pool.f .= 0.0
        sim2_mix.pool.f0 .= 0.0
        sim2_mix.pool.f_bc_x_left .= 1.0
        dest2 = similar(sim2_mix.pool.f)
        vlasov_dg_stage_update_2d!(
            dest2, sim2_mix.pool.f, sim2_mix.pool.f0, 0.0, 1.0, 1.0e-3,
            sim2_mix.pool, sim2_mix.fields, sim2_mix.basis, sim2_mix.grid, sim2_mix.mgr.n_active
        )
        @test maximum(abs, dest2) > 0.0
    end

    @testset "Decoupled (Px, Pv) Nodal GLL + 3D3V Block Sparsity & CPU/KA Parity" begin
        Nx, Ny, Nz = 2, 2, 2
        Nv = (6, 6, 6)
        vb = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))

        # Reference sparse (Px=4, Pv=4)
        sim44 = Simulation(
            CPU(); dim = 3, Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
            x_bounds = (-1.0, 1.0), y_bounds = (-1.0, 1.0), z_bounds = (-1.0, 1.0),
            v_bounds = vb, periodic_x = false, periodic_y = false, periodic_z = false,
            sparse = true, max_blocks = 600, P = 4, Pv = 4,
            FT = Float32, FTF = Float64, stepper = :lowstorage_rk2
        )
        seed_maxwellian_blocks_3d!(
            sim44.pool, sim44.mgr, sim44.basis, sim44.grid, Nx, Ny, Nz, Nv;
            n0 = 1.0, u0 = (0.3, -0.1, 0.05), vth = 0.45, f_thresh = 1.0e-4,
            periodic_x = false, periodic_y = false, periodic_z = false
        )
        compute_moments_3d!(sim44.fields, sim44.pool, sim44.basis, sim44.grid, sim44.mgr.n_active)

        for Pv in (3, 2)
            sim = Simulation(
                CPU(); dim = 3, Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
                x_bounds = (-1.0, 1.0), y_bounds = (-1.0, 1.0), z_bounds = (-1.0, 1.0),
                v_bounds = vb, periodic_x = false, periodic_y = false, periodic_z = false,
                sparse = true, max_blocks = 600, P = 4, Pv = Pv,
                FT = Float32, FTF = Float64, stepper = :lowstorage_rk2
            )
            @test size(sim.pool.f) == (Pv, Pv, Pv, 4, 4, 4, 600)
            @test size(sim.pool.f0) == (Pv, Pv, Pv, 4, 4, 4, 600)
            @test size(sim.pool.f_bc_x_left, 1) == Pv
            @test size(sim.pool.f_bc_x_left, 4) == 4
            @test sizeof(sim44.pool.f) / sizeof(sim.pool.f) ≈ (4 / Pv)^3

            seed_maxwellian_blocks_3d!(
                sim.pool, sim.mgr, sim.basis, sim.grid, Nx, Ny, Nz, Nv;
                n0 = 1.0, u0 = (0.3, -0.1, 0.05), vth = 0.45, f_thresh = 1.0e-4,
                periodic_x = false, periodic_y = false, periodic_z = false
            )
            @test sim.mgr.n_active > 0

            # Moment accuracy vs (4,4)
            compute_moments_3d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
            @test norm(sim.fields.n .- sim44.fields.n) / norm(sim44.fields.n) < (Pv == 3 ? 2.0e-2 : 5.0e-2)

            # CPU vs KernelAbstractions device path parity for moments, boundaries, stage update, and limiter
            bcs = DomainBoundaries3D(
                x_min = InflowBoundary(n0 = 1.0, u0 = (0.3, -0.1, 0.05), T0 = 0.45^2, B1_ext = (0.0, 0.0, 0.2)),
                x_max = OutflowBoundary(),
                y_min = ConductingWallBoundary(), y_max = OutflowBoundary(),
                z_min = OutflowBoundary(), z_max = OutflowBoundary()
            )
            obs = SphericalObstacle(center = (0.0, 0.0, 0.0), radius = 0.35)
            fill!(sim.fields.Bz, 0.2)
            copyto!(sim.pool.f0, sim.pool.f)

            # Native CPU path
            LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = false
            apply_domain_boundaries_3d!(sim.fields, sim.pool, sim.basis, sim.grid, bcs, sim.mgr.n_active)
            fxl_cpu = copy(sim.pool.f_bc_x_left)
            fyl_cpu = copy(sim.pool.f_bc_y_left)
            dest_cpu = similar(sim.pool.f)
            vlasov_dg_stage_update_3d!(
                dest_cpu, sim.pool.f0, sim.pool.f0, 1.0f0, 0.0f0, 0.005f0,
                sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr.n_active
            )
            zhang_shu_limiter_3d!(dest_cpu, sim.basis, sim.mgr.n_active)
            apply_obstacle_particles_3d!(dest_cpu, sim.pool.block_coords, obs, sim.grid.xmin, sim.grid.ymin, sim.grid.zmin, sim.grid.dx, sim.grid.dy, sim.grid.dz, sim.basis, sim.mgr.n_active)
            n_cpu = copy(sim.fields.n)

            # KernelAbstractions device path on CPU backend
            if is_full_tier() || Pv == 2
                LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = true
                try
                    fill!(sim.pool.f_bc_x_left, 0.0f0)
                    fill!(sim.pool.f_bc_y_left, 0.0f0)
                    apply_domain_boundaries_3d!(sim.fields, sim.pool, sim.basis, sim.grid, bcs, sim.mgr.n_active)
                    KernelAbstractions.synchronize(CPU())
                    @test sim.pool.f_bc_x_left ≈ fxl_cpu rtol = 1.0e-6 atol = 1.0e-7
                    @test sim.pool.f_bc_y_left ≈ fyl_cpu rtol = 1.0e-6 atol = 1.0e-7

                    dest_ka = similar(sim.pool.f)
                    vlasov_dg_stage_update_3d!(
                        dest_ka, sim.pool.f0, sim.pool.f0, 1.0f0, 0.0f0, 0.005f0,
                        sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr.n_active
                    )
                    KernelAbstractions.synchronize(CPU())
                    zhang_shu_limiter_3d!(dest_ka, sim.basis, sim.mgr.n_active)
                    KernelAbstractions.synchronize(CPU())
                    apply_obstacle_particles_3d!(dest_ka, sim.pool.block_coords, obs, sim.grid.xmin, sim.grid.ymin, sim.grid.zmin, sim.grid.dx, sim.grid.dy, sim.grid.dz, sim.basis, sim.mgr.n_active)
                    KernelAbstractions.synchronize(CPU())

                    n_act = sim.mgr.n_active
                    @test view(dest_ka, :, :, :, :, :, :, 1:n_act) ≈ view(dest_cpu, :, :, :, :, :, :, 1:n_act) rtol = 1.0e-5 atol = 1.0e-6

                    compute_moments_3d!(sim.fields, sim.pool, sim.basis, sim.grid, n_act)
                    @test sim.fields.n ≈ n_cpu rtol = 1.0e-5 atol = 1.0e-6
                finally
                    LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = false
                end
            end

            # Full coupled hybrid step! and checkpoint round-trip
            step!(sim; dt = 0.005, n_sub = 2, boundary_cond = bcs, obstacle = obs, periodic = false)
            @test all(isfinite, sim.fields.n)
            @test minimum(@view sim.pool.f[:, :, :, :, :, :, 1:sim.mgr.n_active]) >= 0.0f0

            mktempdir() do tmpdir
                chk = joinpath(tmpdir, "chk_3d_pv$(Pv).jld2")
                save_checkpoint(chk, sim.grid, sim.basis, sim.fields, sim.pool, sim.mgr; step = sim.step, t = sim.t, dt = sim.dt, stepper = sim.stepper)
                loaded = load_checkpoint(chk; backend = CPU(), MaxBlocks = 600)
                @test size(loaded.pool.f, 1) == Pv
                @test size(loaded.pool.f, 4) == 4
                @test loaded.mgr.n_active == sim.mgr.n_active
                @test view(loaded.pool.f, :, :, :, :, :, :, 1:sim.mgr.n_active) == view(sim.pool.f, :, :, :, :, :, :, 1:sim.mgr.n_active)
            end
        end
    end
end
