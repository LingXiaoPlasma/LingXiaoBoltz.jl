using Test
using KernelAbstractions
using LingXiaoBoltz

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

@testset "General degree P = 3 checkpoint & VTK round-trip" begin
    backend = CPU()
    P = 3
    Nv = (2, 2, 2)
    vb = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))

    # 1D3V
    sim1 = Simulation(backend; dim = 1, Nx = 3, Nv = Nv, x_bounds = (0.0, 3.0), v_bounds = vb, P = P)
    sim1.pool.f .= 0.1
    sim1.fields.By .= 0.25
    step!(sim1; dt = 1.0e-3, apply_limiter = false)
    f1 = tempname() * ".jld2"
    save_checkpoint(f1, sim1)
    l1 = load_checkpoint(f1; backend = backend)
    @test size(l1.pool.f)[1:4] == (P, P, P, P)
    @test size(l1.fields.By) == size(sim1.fields.By)
    @test l1.mgr.n_active == sim1.mgr.n_active
    @test Array(l1.fields.By) ≈ Array(sim1.fields.By)
    @test Array(l1.pool.f[:, :, :, :, 1:l1.mgr.n_active]) ≈ Array(sim1.pool.f[:, :, :, :, 1:sim1.mgr.n_active])
    vtk1f = write_vtk_fields(tempname(), sim1)
    vtk1v = write_vtk_vdf(tempname(), sim1, 1)
    @test isfile(vtk1f[1]) && isfile(vtk1v[1])
    f1d = load_vtk_fields(vtk1f[1])
    @test length(f1d.coords.x) == 1 + (P - 1) * 3
    v1d = load_vtk_vdf(vtk1v[1])
    @test size(v1d.f) == (1 + (P - 1) * Nv[1], 1 + (P - 1) * Nv[2], 1 + (P - 1) * Nv[3])
    foreach(p -> rm(p; force = true), (f1, vtk1f[1], vtk1v[1]))

    # 2D3V
    sim2 = Simulation(
        backend; dim = 2, Nx = 2, Ny = 3, Nv = Nv,
        x_bounds = (0.0, 2.0), y_bounds = (0.0, 3.0), v_bounds = vb, P = P
    )
    sim2.pool.f .= 0.1
    sim2.fields.Bz .= 0.3
    step!(sim2; dt = 1.0e-3, apply_limiter = false)
    f2 = tempname() * ".jld2"
    save_checkpoint(f2, sim2)
    l2 = load_checkpoint(f2; backend = backend)
    @test size(l2.pool.f)[1:5] == (P, P, P, P, P)
    @test size(l2.fields.Bz) == size(sim2.fields.Bz)
    @test l2.mgr.n_active == sim2.mgr.n_active
    @test Array(l2.fields.Bz) ≈ Array(sim2.fields.Bz)
    @test Array(l2.pool.f[:, :, :, :, :, 1:l2.mgr.n_active]) ≈ Array(sim2.pool.f[:, :, :, :, :, 1:sim2.mgr.n_active])
    vtk2f = write_vtk_fields(tempname(), sim2)
    vtk2v = write_vtk_vdf(tempname(), sim2, 1, 1)
    @test isfile(vtk2f[1]) && isfile(vtk2v[1])
    f2d = load_vtk_fields(vtk2f[1])
    @test length(f2d.coords.x) == 1 + (P - 1) * 2
    @test length(f2d.coords.y) == 1 + (P - 1) * 3
    v2d = load_vtk_vdf(vtk2v[1])
    @test size(v2d.f) == (1 + (P - 1) * Nv[1], 1 + (P - 1) * Nv[2], 1 + (P - 1) * Nv[3])
    foreach(p -> rm(p; force = true), (f2, vtk2f[1], vtk2v[1]))

    # 3D3V
    sim3 = Simulation(
        backend; dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = Nv,
        x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0), v_bounds = vb, P = P
    )
    sim3.pool.f .= 0.1
    sim3.fields.Bz .= 0.4
    step!(sim3; dt = 1.0e-3, apply_limiter = false)
    f3 = tempname() * ".jld2"
    save_checkpoint(f3, sim3)
    l3 = load_checkpoint(f3; backend = backend)
    @test size(l3.pool.f) == size(sim3.pool.f)
    @test Array(l3.fields.Bz) ≈ Array(sim3.fields.Bz)
    @test Array(l3.pool.f[:, :, :, :, :, :, 1:l3.mgr.n_active]) ≈ Array(sim3.pool.f[:, :, :, :, :, :, 1:sim3.mgr.n_active])
    vtk3f = write_vtk_fields(tempname(), sim3)
    vtk3v = write_vtk_vdf(tempname(), sim3, 1, 1, 1)
    @test isfile(vtk3f[1]) && isfile(vtk3v[1])
    f3d = load_vtk_fields(vtk3f[1])
    @test length(f3d.coords.x) == 1 + (P - 1) * 2
    v3d = load_vtk_vdf(vtk3v[1])
    @test size(v3d.f) == (1 + (P - 1) * Nv[1], 1 + (P - 1) * Nv[2], 1 + (P - 1) * Nv[3])
    foreach(p -> rm(p; force = true), (f3, vtk3f[1], vtk3v[1]))

    # Checkpoint reload preserves concrete basis_v and Simulation type (equal-degree & decoupled Pv)
    for (P_chk, Pv_chk) in ((4, 4), (4, 2))
        sim_c = Simulation(
            backend; dim = 2, Nx = 2, Ny = 2, Nv = (1, 1, 1),
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), v_bounds = vb,
            P = P_chk, Pv = Pv_chk
        )
        sim_c.pool.f .= 0.1
        sim_c.fields.Bz .= 0.25
        step!(sim_c; dt = 1.0e-3, apply_limiter = false)
        fc = tempname() * ".jld2"
        save_checkpoint(fc, sim_c)
        sim_r = Simulation(load_checkpoint(fc; backend = backend), backend)
        @test typeof(sim_r.config.basis_v) === typeof(sim_c.config.basis_v)
        @test typeof(sim_r) === typeof(sim_c)
        step!(sim_r; dt = 1.0e-3, apply_limiter = false)
        @test all(isfinite, sim_r.pool.f)
        rm(fc; force = true)
    end
end
