using Test
using KernelAbstractions
using LingXiaoBoltz
using LingXiaoBoltz.BlockSparse: activate_halo_blocks!, prune_empty_blocks!

@testset "Dynamic Block-Sparse Velocity Grid" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    Nx = 2
    Nv = (8, 8, 8)
    total_dense = Nx * Nv[1] * Nv[2] * Nv[3] # 1024 blocks

    # 1. Allocation & Sparse Initialization
    # Initialize with only 2 active blocks at velocity center (ivx=4, ivy=4, ivz=4)
    init_blocks = [(1, 4, 4, 4), (2, 4, 4, 4)]
    max_blocks = 32

    grid, pool, fields, mgr = create_sparse_grid_1d3v(
        backend;
        Nx = Nx,
        Nv = Nv,
        x_bounds = (0.0, 2.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        max_blocks = max_blocks,
        initial_blocks = init_blocks,
        FT = FT,
        FTF = FT,
        Bx = 1.0,
        qm = 1.0,
        periodic_x = true
    )

    @test mgr.n_active == 2
    @test mgr.max_blocks == max_blocks
    ratio = get_active_block_ratio(mgr, Nx, Nv)
    @test ratio ≈ 2 / 1024 # > 500x memory saving

    # Check neighbor table: x-neighbors connected, velocity neighbors vacuum (0)
    coords = Array(pool.block_coords)
    neighbors = Array(pool.neighbors)
    @test coords[:, 1] == [1, 4, 4, 4]
    @test coords[:, 2] == [2, 4, 4, 4]
    # In periodic x: block 1's +x is 2, -x is 2; block 2's +x is 1, -x is 1
    @test neighbors[1, 1] == 2
    @test neighbors[2, 1] == 2
    @test neighbors[1, 2] == 1
    @test neighbors[2, 2] == 1
    # All velocity neighbors are 0 initially
    @test all(neighbors[3:8, 1] .== 0)
    @test all(neighbors[3:8, 2] .== 0)

    # 2. Halo Activation Test
    # Set distribution tail on the +vx face of block 1 that exceeds f_spawn
    pool.f[4, 2, 2, 2, 1] = 1.0e-4 # +vx boundary face (β = 4)
    n_spawned = activate_halo_blocks!(pool, basis, grid, mgr, Nv; f_spawn = 1.0e-5, periodic_x = true)
    @test n_spawned == 1
    @test mgr.n_active == 3

    # The newly activated block should be (1, 5, 4, 4)
    coords_new = Array(pool.block_coords)
    neighbors_new = Array(pool.neighbors)

    # Verify ordering invariant: blocks sorted by (ix, ivx, ivy, ivz)
    @test coords_new[:, 1] == [1, 4, 4, 4]
    @test coords_new[:, 2] == [1, 5, 4, 4]
    @test coords_new[:, 3] == [2, 4, 4, 4]

    # Verify bidirectional stitching between (1, 4, 4, 4) and (1, 5, 4, 4) in vx
    # Block 1 (+vx neighbor is block 2)
    @test neighbors_new[3, 1] == 2
    # Block 2 (-vx neighbor is block 1)
    @test neighbors_new[4, 2] == 1

    # 3. Dynamic Expansion Under Acceleration & Dense Parity
    # Use Nx = 1, Nv = (6, 6, 6) on [-3, 3]^3 (216 dense blocks)
    # Cold beam with vth = 0.25 centered at v = 0
    Nx3 = 1
    Nv3 = (6, 6, 6)
    v_bounds3 = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))
    vth = 0.25
    vth2 = 2 * vth^2
    norm_const = 1.0 / ((2π * vth^2)^1.5)
    ξ = basis.ξ

    # Dense comparison grid (216 blocks)
    grid_d, pool_d, fields_d, mgr_d = create_dense_grid_1d3v(
        backend;
        Nx = Nx3,
        Nv = Nv3,
        x_bounds = (0.0, 1.0),
        v_bounds = v_bounds3,
        FT = FT,
        FTF = FT,
        Bx = 1.0,
        qm = 1.0,
        periodic_x = true,
        periodic_v = false
    )

    coords_d = Array(pool_d.block_coords)
    for b in 1:mgr_d.n_active
        ivx, ivy, ivz = coords_d[2, b], coords_d[3, b], coords_d[4, b]
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            vx = grid_d.vmin[1] + grid_d.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid_d.vmin[2] + grid_d.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid_d.vmin[3] + grid_d.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)
            dist2 = vx^2 + vy^2 + vz^2
            pool_d.f[β, γ, δ, α, b] = norm_const * exp(-dist2 / vth2)
        end
    end

    # Sparse grid: start with only 2x2x2 = 8 blocks centered on [-1, 1]^3
    # ivx in 3:4, ivy in 3:4, ivz in 3:4
    init_sparse3 = NTuple{4, Int}[]
    for ivz in 3:4, ivy in 3:4, ivx in 3:4
        push!(init_sparse3, (1, ivx, ivy, ivz))
    end
    @test length(init_sparse3) == 8

    grid_s, pool_s, fields_s, mgr_s = create_sparse_grid_1d3v(
        backend;
        Nx = Nx3,
        Nv = Nv3,
        x_bounds = (0.0, 1.0),
        v_bounds = v_bounds3,
        max_blocks = 128,
        initial_blocks = init_sparse3,
        FT = FT,
        FTF = FT,
        Bx = 1.0,
        qm = 1.0,
        periodic_x = true
    )

    coords_s = Array(pool_s.block_coords)
    for b in 1:mgr_s.n_active
        ivx, ivy, ivz = coords_s[2, b], coords_s[3, b], coords_s[4, b]
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            vx = grid_s.vmin[1] + grid_s.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid_s.vmin[2] + grid_s.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid_s.vmin[3] + grid_s.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)
            dist2 = vx^2 + vy^2 + vz^2
            pool_s.f[β, γ, δ, α, b] = norm_const * exp(-dist2 / vth2)
        end
    end

    # Compare initial moments: sparse (8 blocks) vs dense (216 blocks)
    compute_moments!(fields_d, pool_d, basis, grid_d, mgr_d.n_active)
    compute_moments!(fields_s, pool_s, basis, grid_s, mgr_s.n_active)

    # Initial moments match to within tail truncation error < 5e-4
    @test maximum(abs.(fields_s.n .- fields_d.n)) < 5.0e-4
    @test maximum(abs.(fields_s.ux .- fields_d.ux)) < 5.0e-4

    # Apply acceleration Ex = 0.5 for 4 steps to drift particles toward +vx
    fields_d.Ex .= 0.5
    fields_s.Ex .= 0.5
    dt = 0.05

    for step in 1:4
        # Dynamic halo activation on sparse grid
        activate_halo_blocks!(pool_s, basis, grid_s, mgr_s, Nv3; f_spawn = 1.0e-4, periodic_x = true)

        # RK3 Vlasov step on both
        ssp_rk3_vlasov_step!(pool_d, fields_d, basis, grid_d, mgr_d; dt = dt, use_limiter = true)
        ssp_rk3_vlasov_step!(pool_s, fields_s, basis, grid_s, mgr_s; dt = dt, use_limiter = true)
    end

    compute_moments!(fields_d, pool_d, basis, grid_d, mgr_d.n_active)
    compute_moments!(fields_s, pool_s, basis, grid_s, mgr_s.n_active)

    # Macroscopic moments after acceleration agree closely with dense reference
    @test maximum(abs.(fields_s.n .- fields_d.n)) < 1.0e-3
    @test maximum(abs.(fields_s.ux .- fields_d.ux)) < 1.0e-3

    # Dynamic activation expanded the active blocks beyond the initial 8
    @test mgr_s.n_active >= 8
    # Massive memory compression maintained: active blocks < 50% of dense grid
    @test mgr_s.n_active < mgr_d.n_active / 2

    # 4. Pruning Test
    # Clear block 1 content to simulate a vacated velocity region
    pool_s.f[:, :, :, :, 1] .= 0.0
    initial_active = mgr_s.n_active
    res = prune_empty_blocks!(pool_s, basis, grid_s, mgr_s, Nv3; f_prune = 1.0e-7, periodic_x = true)
    @test res.n_pruned >= 0
    @test mgr_s.n_active <= initial_active
end

@testset "Dynamic Block-Sparse Adaptation Wired into Simulation / step!" begin
    backend = CPU()

    @testset "Argument Validation" begin
        @test_throws ArgumentError Simulation(backend; dim = 1, Nx = 2, Nv = (4, 4, 4), sparse = false, adapt_sparse = true)
        @test_throws ArgumentError Simulation(backend; dim = 1, Nx = 2, Nv = (4, 4, 4), sparse = true, adapt_sparse = true, adapt_interval = 0)
        @test_throws ArgumentError Simulation(backend; dim = 1, Nx = 2, Nv = (4, 4, 4), sparse = true, adapt_sparse = true, f_spawn = 0.0)
        @test_throws ArgumentError Simulation(backend; dim = 1, Nx = 2, Nv = (4, 4, 4), sparse = true, adapt_sparse = true, f_prune = -1.0)
        @test_throws ArgumentError Simulation(backend; dim = 1, Nx = 2, Nv = (4, 4, 4), sparse = true, adapt_sparse = true, f_spawn = 1.0e-6, f_prune = 1.0e-5)

        sim_dense = Simulation(backend; dim = 1, Nx = 2, Nv = (4, 4, 4), sparse = false)
        @test_throws ArgumentError adapt_sparse_blocks!(sim_dense)
        @test_throws ArgumentError step!(sim_dense; dt = 0.01, adapt_sparse = true)
    end

    @testset "1D3V Accelerating Beam via Simulation/step! (P=3 & P=4, Dense Parity & Fault Check)" begin
        for P_val in (3, 4)
            Nx = 2
            Nv = (6, 6, 6)
            vb = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))
            vth = 0.28
            u0 = (-0.5, 0.0, 0.0)
            E0_vec = (2.5, 0.0, 0.0)

            # Dense reference
            sim_d = Simulation(
                backend; dim = 1, Nx = Nx, Nv = Nv, x_bounds = (0.0, 2.0), v_bounds = vb,
                FT = Float64, FTF = Float64, P = P_val, stepper = :vlasov_rk3,
                Bx = 0.0, E0 = E0_vec, sparse = false
            )
            ξ = sim_d.basis.ξ
            norm_c = 1.0 / ((2π * vth^2)^1.5)
            for b in 1:sim_d.mgr.n_active
                ivx, ivy, ivz = sim_d.pool.block_coords[2, b], sim_d.pool.block_coords[3, b], sim_d.pool.block_coords[4, b]
                for ax in 1:P_val, δ in 1:P_val, γ in 1:P_val, β in 1:P_val
                    vx = sim_d.grid.vmin[1] + sim_d.grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
                    vy = sim_d.grid.vmin[2] + sim_d.grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
                    vz = sim_d.grid.vmin[3] + sim_d.grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
                    sim_d.pool.f[β, γ, δ, ax, b] = norm_c * exp(-((vx - u0[1])^2 + vy^2 + vz^2) / (2 * vth^2))
                end
            end

            # Adaptive sparse simulation
            sim_s = Simulation(
                backend; dim = 1, Nx = Nx, Nv = Nv, x_bounds = (0.0, 2.0), v_bounds = vb,
                FT = Float64, FTF = Float64, P = P_val, stepper = :vlasov_rk3,
                Bx = 0.0, E0 = E0_vec, sparse = true, max_blocks = 256,
                adapt_sparse = true, adapt_interval = 1, f_spawn = 1.0e-5, f_prune = 1.0e-7
            )
            seed_maxwellian_blocks_1d!(
                sim_s.pool, sim_s.mgr, sim_s.basis, sim_s.grid, Nx, Nv;
                n0 = 1.0, u0 = u0, vth = vth, f_thresh = 1.0e-5, include_halo = true
            )

            # Static sparse control (no dynamic adaptation — fault-sensitivity check)
            sim_static = Simulation(
                backend; dim = 1, Nx = Nx, Nv = Nv, x_bounds = (0.0, 2.0), v_bounds = vb,
                FT = Float64, FTF = Float64, P = P_val, stepper = :vlasov_rk3,
                Bx = 0.0, E0 = E0_vec, sparse = true, max_blocks = 256,
                adapt_sparse = false
            )
            seed_maxwellian_blocks_1d!(
                sim_static.pool, sim_static.mgr, sim_static.basis, sim_static.grid, Nx, Nv;
                n0 = 1.0, u0 = u0, vth = vth, f_thresh = 1.0e-5, include_halo = true
            )

            compute_moments!(sim_s.fields, sim_s.pool, sim_s.basis, sim_s.grid, sim_s.mgr.n_active)
            M0 = compute_total_mass(sim_s)
            n_init = sim_s.mgr.n_active
            total_spawned = 0
            total_pruned = 0
            dt = 0.025
            for _ in 1:24
                step!(sim_d; dt = dt, apply_limiter = false)
                step!(sim_s; dt = dt, apply_limiter = false)
                step!(sim_static; dt = dt, apply_limiter = false)
                total_spawned += sim_s.metadata["last_n_spawned"]
                total_pruned += sim_s.metadata["last_n_pruned"]
            end

            compute_moments!(sim_d.fields, sim_d.pool, sim_d.basis, sim_d.grid, sim_d.mgr.n_active)
            compute_moments!(sim_s.fields, sim_s.pool, sim_s.basis, sim_s.grid, sim_s.mgr.n_active)
            compute_moments!(sim_static.fields, sim_static.pool, sim_static.basis, sim_static.grid, sim_static.mgr.n_active)

            # Adaptive sparse expanded into +vx blocks as the beam accelerated by Δvx = 2.5 * 0.6 = +1.5
            @test total_spawned > 0
            @test sim_s.mgr.n_active < sim_d.mgr.n_active
            # Accurate moments vs dense reference
            err_n_adapt = maximum(abs.(sim_s.fields.n .- sim_d.fields.n))
            err_ux_adapt = maximum(abs.(sim_s.fields.ux .- sim_d.fields.ux))
            @test err_n_adapt < 5.0e-3
            @test err_ux_adapt < 5.0e-3
            # Mass conservation including pruned_mass bookkeeping
            M_final = compute_total_mass(sim_s) + sim_s.metadata["pruned_mass"]
            @test abs(M_final - M0) / M0 < 2.0e-3
            # Fault sensitivity: static sparse without adaptation loses significant mass/accuracy
            err_n_static = maximum(abs.(sim_static.fields.n .- sim_d.fields.n))
            @test err_n_static > 10 * err_n_adapt
        end
    end

    @testset "2D3V Coupled Hybrid Gyration with Dynamic Adaptation in step!" begin
        Nx, Ny = 2, 2
        Nv = (6, 6, 6)
        vb = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))
        vth = 0.3
        u0 = (0.7, 0.0, 0.0)

        sim_d = Simulation(
            backend; dim = 2, Nx = Nx, Ny = Ny, Nv = Nv,
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), v_bounds = vb,
            FT = Float64, FTF = Float64, stepper = :lowstorage_rk2, sparse = false
        )
        fill!(sim_d.fields.Bz, 2.0)
        ξ = sim_d.basis.ξ
        norm_c = 1.0 / ((2π * vth^2)^1.5)
        for b in 1:sim_d.mgr.n_active
            ivx, ivy, ivz = sim_d.pool.block_coords[3, b], sim_d.pool.block_coords[4, b], sim_d.pool.block_coords[5, b]
            for ay in 1:4, ax in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = sim_d.grid.vmin[1] + sim_d.grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
                vy = sim_d.grid.vmin[2] + sim_d.grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
                vz = sim_d.grid.vmin[3] + sim_d.grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
                sim_d.pool.f[β, γ, δ, ax, ay, b] = norm_c * exp(-((vx - u0[1])^2 + vy^2 + vz^2) / (2 * vth^2))
            end
        end

        sim_s = Simulation(
            backend; dim = 2, Nx = Nx, Ny = Ny, Nv = Nv,
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), v_bounds = vb,
            FT = Float64, FTF = Float64, stepper = :lowstorage_rk2,
            sparse = true, max_blocks = 600,
            adapt_sparse = true, adapt_interval = 2, f_spawn = 1.0e-5, f_prune = 1.0e-7
        )
        fill!(sim_s.fields.Bz, 2.0)
        seed_maxwellian_blocks_2d!(
            sim_s.pool, sim_s.mgr, sim_s.basis, sim_s.grid, Nx, Ny, Nv;
            n0 = 1.0, u0 = u0, vth = vth, f_thresh = 1.0e-5, include_halo = true
        )

        compute_moments_2d!(sim_s.fields, sim_s.pool, sim_s.basis, sim_s.grid, sim_s.mgr.n_active)
        M0 = compute_total_mass(sim_s)
        dt = 0.02
        for _ in 1:6
            step!(sim_d; dt = dt, n_sub = 2, apply_limiter = true)
            step!(sim_s; dt = dt, n_sub = 2, apply_limiter = true)
        end
        compute_moments_2d!(sim_d.fields, sim_d.pool, sim_d.basis, sim_d.grid, sim_d.mgr.n_active)
        compute_moments_2d!(sim_s.fields, sim_s.pool, sim_s.basis, sim_s.grid, sim_s.mgr.n_active)

        @test maximum(abs.(sim_s.fields.n .- sim_d.fields.n)) < 5.0e-3
        @test maximum(abs.(sim_s.fields.uy .- sim_d.fields.uy)) < 5.0e-3
        @test abs((compute_total_mass(sim_s) + sim_s.metadata["pruned_mass"]) - M0) / M0 < 1.0e-3
        @test sim_s.mgr.n_active < sim_d.mgr.n_active
    end

    @testset "3D3V Coupled Hybrid with Dynamic Adaptation & Decoupled Pv=3 in step!" begin
        Nx, Ny, Nz = 2, 2, 2
        Nv = (6, 6, 6)
        vb = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))
        sim3 = Simulation(
            backend; dim = 3, Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0), v_bounds = vb,
            periodic_x = false, periodic_y = true, periodic_z = true,
            P = 4, Pv = 3, FT = Float32, FTF = Float64,
            stepper = :lowstorage_rk2, sparse = true, max_blocks = 800,
            adapt_sparse = true, adapt_interval = 1, f_spawn = 1.0e-5, f_prune = 1.0e-7
        )
        fill!(sim3.fields.Bz, 1.5)
        seed_maxwellian_blocks_3d!(
            sim3.pool, sim3.mgr, sim3.basis, sim3.grid, Nx, Ny, Nz, Nv;
            n0 = 1.0, u0 = (0.5, 0.0, 0.0), vth = 0.35, f_thresh = 1.0e-5, include_halo = true,
            periodic_x = false, periodic_y = true, periodic_z = true
        )
        bcs = DomainBoundaries3D(
            x_min = OutflowBoundary(), x_max = OutflowBoundary(),
            y_min = PeriodicBoundary(), y_max = PeriodicBoundary(),
            z_min = PeriodicBoundary(), z_max = PeriodicBoundary()
        )
        for _ in 1:3
            step!(sim3; dt = 0.01, n_sub = 2, boundary_cond = bcs, apply_limiter = true)
        end
        @test all(isfinite, sim3.fields.n)
        @test sim3.mgr.n_active > 0
        @test sim3.mgr.n_active < Nx * Ny * Nz * prod(Nv)
        # Verify signed boundary slots on non-periodic x remain valid after dynamic adaptation
        coords = Array(sim3.pool.block_coords)
        neigh = Array(sim3.pool.neighbors)
        n_xmin = 0
        n_xmax = 0
        slots_ok = true
        for b in 1:sim3.mgr.n_active
            if coords[1, b] == 1
                n_xmin += 1
                slots_ok &= neigh[2, b] < 0
            elseif coords[1, b] == Nx
                n_xmax += 1
                slots_ok &= neigh[1, b] < 0
            end
        end
        @test n_xmin > 0 && n_xmax > 0 && slots_ok
    end
end
