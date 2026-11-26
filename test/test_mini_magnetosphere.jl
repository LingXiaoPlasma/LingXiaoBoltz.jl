using Test
using StaticArrays
using KernelAbstractions
using LingXiaoBoltz

@isdefined(include_example) || include(joinpath(@__DIR__, "test_utils.jl"))
const _ExMiniMag = include_example("mini_magnetosphere_3d.jl")
const _ExLunarWake = include_example("lunar_wake_3d.jl")
using ._ExMiniMag: run_mini_magnetosphere_3d
using ._ExLunarWake: run_lunar_wake_3d

@testset "3D Global Mini-Magnetosphere & Obstacle Benchmarks" begin
    backend = CPU()
    basis = gll_basis4(Float64)

    @testset "3D Mini-Magnetosphere Physics & Standoff" begin
        Nx, Ny, Nz = 4, 4, 4
        Nv = (2, 2, 2)
        x_bounds = (-4.0, 4.0)
        y_bounds = (-3.0, 3.0)
        z_bounds = (-3.0, 3.0)
        v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5))

        sim = Simulation(
            backend;
            dim = 3,
            Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
            x_bounds = x_bounds, y_bounds = y_bounds, z_bounds = z_bounds,
            v_bounds = v_bounds,
            cfl = 0.3,
            periodic_x = false, periodic_y = false, periodic_z = false
        )

        grid, pool, fields, mgr = sim.grid, sim.pool, sim.fields, sim.mgr

        # 1. Background Dipole Field
        dipole = DipoleField(
            center = (0.0, 0.0, 0.0),
            moment = (0.0, 0.0, 4.0),
            core_radius = 0.5
        )
        B0x = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        B0y = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        B0z = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        fill_background_field_3d!(
            B0x, B0y, B0z, dipole,
            grid.xmin, grid.xmin + Nx * grid.dx, Nx,
            grid.ymin, grid.ymin + Ny * grid.dy, Ny,
            grid.zmin, grid.zmin + Nz * grid.dz, Nz,
            basis
        )

        # 2. Immersed Obstacle Body
        obs = SphericalObstacle(
            center = (0.0, 0.0, 0.0),
            radius = 1.0,
            particle_bc = :absorbing,
            field_bc = :dielectric
        )

        # 3. Outer Boundaries (Inflow from -X, Outflow on other faces)
        bcs = DomainBoundaries3D(
            x_min = InflowBoundary(n0 = 1.0, u0 = (0.8, 0.0, 0.0), T0 = 0.2, B1_ext = (0.0, 0.0, 0.1)),
            x_max = OutflowBoundary(),
            y_min = OutflowBoundary(),
            y_max = OutflowBoundary(),
            z_min = OutflowBoundary(),
            z_max = OutflowBoundary()
        )

        # Initialize uniform background drift
        fields.Bz .= 0.1
        pool.f .= 0.05
        apply_obstacle_particles_3d!(pool, obs, grid, basis, mgr.n_active)

        # Check particles inside obstacle are zeroed
        core_zero_ok = true
        for b in 1:mgr.n_active
            ix = pool.block_coords[1, b]
            iy = pool.block_coords[2, b]
            iz = pool.block_coords[3, b]
            xc = grid.xmin + (ix - 0.5) * grid.dx
            yc = grid.ymin + (iy - 0.5) * grid.dy
            zc = grid.zmin + (iz - 0.5) * grid.dz
            if xc^2 + yc^2 + zc^2 < 0.8^2
                core_zero_ok &= all(iszero, @view(pool.f[:, :, :, 2:3, 2:3, 2:3, b]))
            end
        end
        @test core_zero_ok

        # Advance 1 step
        dt = step!(sim; dt = 0.005, B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obs, bcs = bcs)
        @test dt > 0.0
        @test sim.step == 1

        # Positivity & non-negativity
        @test all(pool.f .>= 0.0)

        # Magnetic field compression: |B_tot| should exceed IMF (0.1) due to dipole
        B_tot_mag = maximum(hypot.(fields.Bx .+ B0x, fields.By .+ B0y, fields.Bz .+ B0z))
        @test B_tot_mag > 1.0
    end

    @testset "3D Lunar Wake Cavity & Low-Storage Stepper" begin
        Nx, Ny, Nz = 4, 4, 4
        Nv = (2, 2, 2)
        sim = Simulation(
            backend;
            dim = 3,
            Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
            x_bounds = (-4.0, 4.0), y_bounds = (-3.0, 3.0), z_bounds = (-3.0, 3.0),
            v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            stepper = :lowstorage_rk2,
            periodic_x = false, periodic_y = false, periodic_z = false
        )

        grid, pool, fields, mgr = sim.grid, sim.pool, sim.fields, sim.mgr

        # Absorbing Moon
        moon = SphericalObstacle(center = (0.0, 0.0, 0.0), radius = 1.0, particle_bc = :absorbing)
        bcs = DomainBoundaries3D(
            x_min = InflowBoundary(n0 = 1.0, u0 = (1.0, 0.0, 0.0), T0 = 0.2, B1_ext = (0.0, 0.2, 0.0)),
            x_max = OutflowBoundary(),
            y_min = OutflowBoundary(),
            y_max = OutflowBoundary(),
            z_min = OutflowBoundary(),
            z_max = OutflowBoundary()
        )

        pool.f .= 0.1
        apply_obstacle_particles_3d!(pool, moon, grid, basis, mgr.n_active)

        # Advance with low-storage 2-register RK2
        dt = step!(sim; dt = 0.005, obstacle = moon, bcs = bcs)
        @test dt > 0.0
        @test sim.step == 1
        @test all(pool.f .>= 0.0)

        # Verify particles inside core are zero
        wake_zero_ok = true
        for b in 1:mgr.n_active
            ix, iy, iz = pool.block_coords[1, b], pool.block_coords[2, b], pool.block_coords[3, b]
            xc = grid.xmin + (ix - 0.5) * grid.dx
            yc = grid.ymin + (iy - 0.5) * grid.dy
            zc = grid.zmin + (iz - 0.5) * grid.dz
            if xc^2 + yc^2 + zc^2 < 0.7^2
                wake_zero_ok &= all(iszero, @view(pool.f[:, :, :, 2:3, 2:3, 2:3, b]))
            end
        end
        @test wake_zero_ok
    end

    @testset "3D Checkpointing & VTK Export" begin
        sim = Simulation(
            backend;
            dim = 3,
            Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
        )
        sim.fields.Bx .= 1.23
        sim.fields.n .= 2.5
        sim.pool.f .= 0.77

        tmpdir = mktempdir()
        chk_path = joinpath(tmpdir, "checkpoint_3d.jld2")
        saved = save_checkpoint(chk_path, sim; metadata = Dict{String, Any}("author" => "LingXiaoBoltz"))
        @test isfile(saved)

        # Reload
        loaded = load_checkpoint(chk_path)
        sim_loaded = Simulation(loaded)
        @test sim_loaded.grid isa PhaseGrid3D3V
        @test sim_loaded.fields.Bx[1, 1, 1, 1, 1, 1] ≈ 1.23
        @test sim_loaded.fields.n[1, 1, 1, 1, 1, 1] ≈ 2.5
        @test sim_loaded.pool.f[1, 1, 1, 1, 1, 1, 1] ≈ 0.77
        @test sim_loaded.metadata["author"] == "LingXiaoBoltz"

        # VTK field export
        vtk_f = write_vtk_fields(joinpath(tmpdir, "test_fields_3d"), sim)
        @test isfile(vtk_f[1])

        # VTK VDF export
        vtk_v = write_vtk_vdf(joinpath(tmpdir, "test_vdf_3d"), sim, 1, 1, 1)
        @test isfile(vtk_v[1])
    end

    @testset "Memory-Reduced 3D3V Demos & 3D Standoff Diagnostics" begin
        res_mag = run_mini_magnetosphere_3d(n_steps = 2, vtk_interval = 0, verbose = false)
        @test eltype(res_mag.sim.pool.f) == Float32
        @test eltype(res_mag.sim.fields.Bx) == Float64
        @test size(res_mag.sim.pool.f, 1) == 2
        @test size(res_mag.sim.pool.f, 4) == 4
        @test length(res_mag.sim.pool.rhs) == 0
        @test res_mag.active_ratio ≈ 12.5
        @test res_mag.mem_mib < 65.0
        @test 1.5 < res_mag.standoff.standoff_distance < 3.0
        @test res_mag.standoff.x_bs < res_mag.standoff.x_mp < -1.0
        @test res_mag.standoff.jump_ratio > 1.3
        @test res_mag.recon.reconnection_rate > 0.0
        @test all(isfinite, res_mag.sim.fields.n)

        res_wake = run_lunar_wake_3d(n_steps = 2, vtk_interval = 0, verbose = false)
        @test eltype(res_wake.sim.pool.f) == Float32
        @test size(res_wake.sim.pool.f, 1) == 2
        @test res_wake.active_ratio ≈ 12.5
        @test res_wake.mem_mib < 65.0
        @test all(isfinite, res_wake.sim.fields.n)
        @test minimum(res_wake.sim.fields.n) >= 0.0
    end
end
