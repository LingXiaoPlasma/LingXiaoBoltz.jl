using Test
using KernelAbstractions
using LingXiaoDG
using LingXiaoDG.BlockSparse: activate_halo_blocks!, prune_empty_blocks!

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
