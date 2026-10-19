using Test
using KernelAbstractions
using VlasovDG

@testset "IO: Checkpointing and VTK Export" begin
    backend = CPU()
    FT = Float64

    # Create a small dense simulation
    sim = Simulation(
        backend;
        Nx = 4,
        Nv = (4, 4, 4),
        x_bounds = (0.0, 10.0),
        v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
        FT = FT,
        FTF = FT,
        Bx = 1.0,
        qm = 1.0,
        cfl = 0.3
    )

    # Initialize a perturbation
    sim.fields.By .= 0.1
    sim.fields.Bz .= 0.05
    sim.pool.f .= 0.01

    # Run for 3 steps
    for _ in 1:3
        step!(sim)
    end
    @test sim.step == 3
    @test sim.t > 0.0

    # Save checkpoint
    chk_file = tempname() * ".jld2"
    save_checkpoint(chk_file, sim; metadata = Dict("run_id" => "test_run"))
    @test isfile(chk_file)

    # Clone state after another 3 steps (step 6)
    sim_uninterrupted = deepcopy(sim)
    for _ in 1:3
        step!(sim_uninterrupted)
    end
    @test sim_uninterrupted.step == 6

    # Load checkpoint
    loaded = load_checkpoint(chk_file; backend = backend)
    @test loaded.step == 3
    @test loaded.t ≈ sim.t
    @test loaded.metadata["run_id"] == "test_run"
    @test Array(loaded.fields.By) ≈ Array(sim.fields.By)
    @test Array(loaded.pool.f) ≈ Array(sim.pool.f)

    # Reconstruct simulation and run 3 steps from checkpoint
    sim_restored = Simulation{
        FT, FT, typeof(loaded.grid), typeof(loaded.basis),
        typeof(loaded.fields), typeof(loaded.pool), typeof(loaded.mgr), typeof(backend),
    }(
        loaded.grid, loaded.basis, loaded.fields, loaded.pool, loaded.mgr, backend,
        loaded.t, loaded.step, loaded.dt, loaded.cfl, loaded.n_subcycles, loaded.metadata
    )

    for _ in 1:3
        step!(sim_restored)
    end
    @test sim_restored.step == 6
    @test sim_restored.t ≈ sim_uninterrupted.t

    # Bitwise/numerical identity between uninterrupted and checkpointed run!
    @test Array(sim_restored.fields.By) ≈ Array(sim_uninterrupted.fields.By) atol = 1.0e-14
    @test Array(sim_restored.fields.Bz) ≈ Array(sim_uninterrupted.fields.Bz) atol = 1.0e-14
    @test Array(sim_restored.pool.f) ≈ Array(sim_uninterrupted.pool.f) atol = 1.0e-14

    # Test VTK field export
    vtk_field_file = tempname()
    out_fields = write_vtk_fields(vtk_field_file, sim)
    @test !isempty(out_fields)
    @test isfile(out_fields[1])

    # Test VTK VDF export
    vtk_vdf_file = tempname()
    out_vdf = write_vtk_vdf(vtk_vdf_file, sim, 1)
    @test !isempty(out_vdf)
    @test isfile(out_vdf[1])

    # Clean up temporary test files
    rm(chk_file, force = true)
    rm(out_fields[1], force = true)
    rm(out_vdf[1], force = true)
end

@testset "IO: Block-Sparse Checkpoint Parity" begin
    backend = CPU()
    FT = Float64

    # Sparse simulation
    sim_sp = Simulation(
        backend;
        Nx = 4,
        Nv = (4, 4, 4),
        x_bounds = (0.0, 10.0),
        v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
        FT = FT,
        FTF = FT,
        sparse = true,
        max_blocks_factor = 2,
        cfl = 0.3
    )

    sim_sp.pool.f .= 0.05
    step!(sim_sp)

    chk_file = tempname() * ".jld2"
    save_checkpoint(chk_file, sim_sp)
    loaded = load_checkpoint(chk_file; backend = backend)

    @test loaded.mgr.n_active == sim_sp.mgr.n_active
    @test Array(loaded.pool.block_coords[:, 1:loaded.mgr.n_active]) ==
        Array(sim_sp.pool.block_coords[:, 1:sim_sp.mgr.n_active])
    @test Array(loaded.pool.neighbors[:, 1:loaded.mgr.n_active]) ==
        Array(sim_sp.pool.neighbors[:, 1:sim_sp.mgr.n_active])

    rm(chk_file, force = true)
end
