using Test
using KernelAbstractions
using StaticArrays
using LingXiaoBoltz

@testset "2D3V Multi-Dimensional Architecture" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    @testset "2D Grid & Neighbor Table Topology" begin
        Nx, Ny = 3, 3
        nvx, nvy, nvz = 2, 2, 2
        res = create_dense_grid_2d3v(
            backend;
            Nx = Nx, Ny = Ny, Nv = (nvx, nvy, nvz),
            x_bounds = (0.0, 3.0),
            y_bounds = (0.0, 3.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            periodic_x = true,
            periodic_y = true,
            periodic_v = true
        )

        grid, pool, fields, mgr = res.grid, res.pool, res.fields, res.mgr
        total_blocks = Nx * Ny * nvx * nvy * nvz
        @test mgr.n_active == total_blocks
        @test size(pool.f) == (4, 4, 4, 4, 4, total_blocks)
        @test size(fields.Bx) == (4, 4, Nx, Ny)

        # Check periodic topology
        neighbors_h = Array(pool.neighbors)
        coords_h = Array(pool.block_coords)
        @test all(neighbors_h .> 0) # all neighbors connected under periodic conditions
        @test size(coords_h, 1) == 5
    end

    @testset "2D DG Spatial Derivatives Accuracy" begin
        Nx, Ny = 8, 8
        Lx, Ly = 2π, 2π
        dx_inv = inv(Lx / Nx)
        dy_inv = inv(Ly / Ny)

        u = zeros(FT, 4, 4, Nx, Ny)
        exact_du_dx = zeros(FT, 4, 4, Nx, Ny)
        exact_du_dy = zeros(FT, 4, 4, Nx, Ny)

        dx = Lx / Nx
        dy = Ly / Ny
        ξ = basis.ξ

        for iy in 1:Ny, ix in 1:Nx, ay in 1:4, ax in 1:4
            x = (ix - 1) * dx + (ξ[ax] + 1) * 0.5 * dx
            y = (iy - 1) * dy + (ξ[ay] + 1) * 0.5 * dy

            u[ax, ay, ix, iy] = sin(x + 0.3) * cos(y - 0.4)
            exact_du_dx[ax, ay, ix, iy] = cos(x + 0.3) * cos(y - 0.4)
            exact_du_dy[ax, ay, ix, iy] = -sin(x + 0.3) * sin(y - 0.4)
        end

        num_du_dx = similar(u)
        num_du_dy = similar(u)

        spatial_derivative_gll_2d_x!(num_du_dx, u, basis, dx_inv; periodic = true)
        spatial_derivative_gll_2d_y!(num_du_dy, u, basis, dy_inv; periodic = true)

        # High-order spectral GLL convergence (p=3 on 8 cells per 2π wave has error < 1e-4)
        err_x = maximum(abs.(num_du_dx .- exact_du_dx))
        err_y = maximum(abs.(num_du_dy .- exact_du_dy))

        @test err_x < 5.0e-3
        @test err_y < 5.0e-3
    end

    @testset "2D Faraday + GLM Hyperbolic Divergence Cleaning" begin
        Nx, Ny = 8, 8
        res = create_dense_grid_2d3v(
            backend;
            Nx = Nx, Ny = Ny, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0),
            y_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            ch = 1.0,
            cp = 0.5
        )
        fields = res.fields
        grid = res.grid

        # Create a non-solenoidal field with artificial ∇·B != 0:
        # Bx = sin(2π x), By = 0 => ∇·B = 2π cos(2π x) != 0
        dx = grid.dx
        dy = grid.dy
        ξ = basis.ξ
        for iy in 1:Ny, ix in 1:Nx, ay in 1:4, ax in 1:4
            x = (ix - 1) * dx + (ξ[ax] + 1) * 0.5 * dx
            fields.Bx[ax, ay, ix, iy] = sin(2π * x)
        end

        divB_before = zeros(FT, 4, 4, Nx, Ny)
        dBx_dx = similar(divB_before)
        dBy_dy = similar(divB_before)
        spatial_derivative_gll_2d_x!(dBx_dx, fields.Bx, basis, grid.dx_inv; periodic = true)
        spatial_derivative_gll_2d_y!(dBy_dy, fields.By, basis, grid.dy_inv; periodic = true)
        @. divB_before = dBx_dx + dBy_dy
        max_divB_0 = maximum(abs.(divB_before))
        @test max_divB_0 > 1.0

        # Subcycle fields for several macro steps to let GLM sweep and damp divergence
        dt = 0.0005
        for _ in 1:10
            solve_fields_subcycled_2d!(fields, basis, grid, dt; n_sub = 5, periodic = true)
        end

        @test all(isfinite, fields.Bx)
        @test all(isfinite, fields.By)
        @test all(isfinite, fields.psi)
        # Hyperbolic divergence cleaning transferred ∇·B error into scalar potential ψ
        @test maximum(abs.(fields.psi)) > 0.01
    end

    @testset "2D3V Moment Reductions" begin
        Nx, Ny = 2, 2
        nvx, nvy, nvz = 4, 4, 4
        res = create_dense_grid_2d3v(
            backend;
            Nx = Nx, Ny = Ny, Nv = (nvx, nvy, nvz),
            x_bounds = (0.0, 1.0),
            y_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            periodic_x = true,
            periodic_y = true,
            periodic_v = true
        )
        grid, pool, fields, mgr = res.grid, res.pool, res.fields, res.mgr

        # Uniform distribution f = 1.0
        pool.f .= 1.0
        compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)

        # Total velocity volume = 4 * 4 * 4 = 64
        # Analytical density = 64.0
        @test all(isapprox.(fields.n, 64.0; atol = 1.0e-12))
        @test all(isapprox.(fields.ux, 0.0; atol = 1.0e-12))
        @test all(isapprox.(fields.uy, 0.0; atol = 1.0e-12))
        @test all(isapprox.(fields.uz, 0.0; atol = 1.0e-12))
    end

    @testset "2D3V Decoupled Velocity Degree (Px, Pv)" begin
        # 1. ArgumentError validation
        @test_throws ArgumentError Simulation(backend; dim = 1, Nx = 4, Nv = 2, P = 4, Pv = 3)
        @test_throws ArgumentError Simulation(backend; dim = 2, Nx = 2, Ny = 2, Nv = 2, P = 4, Pv = 5)
        @test_throws ArgumentError Simulation(backend; dim = 2, Nx = 2, Ny = 2, Nv = 2, P = 4, Pv = 1)

        # Helper to fill a non-uniform drifting Maxwellian for any (P, Pv)
        function _fill_2d_maxwell!(sim::Simulation; u0 = (0.3, -0.2, 0.1), vth = 1.0, amp = 0.15)
            P = size(sim.pool.f, 4)
            Pv = size(sim.pool.f, 1)
            FT = eltype(sim.pool.f)
            bv = gll_basis(Val(Pv), FT)
            ξx = sim.basis.ξ
            ξv = bv.ξ
            Lx = sim.grid.dx * size(sim.fields.n, 3)
            Ly = sim.grid.dy * size(sim.fields.n, 4)
            kx = 2π / Lx
            ky = 2π / Ly
            coords = sim.pool.block_coords
            norm_c = 1.0 / (2π * vth^2)^1.5
            for b in 1:sim.mgr.n_active
                ix, iy = Int(coords[1, b]), Int(coords[2, b])
                ivx, ivy, ivz = Int(coords[3, b]), Int(coords[4, b]), Int(coords[5, b])
                for ay in 1:P, ax in 1:P
                    x = sim.grid.xmin + sim.grid.dx * ((ix - 1) + (ξx[ax] + 1) * 0.5)
                    y = sim.grid.ymin + sim.grid.dy * ((iy - 1) + (ξx[ay] + 1) * 0.5)
                    n_loc = 1.0 + amp * sin(kx * x) * cos(ky * y)
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        vx = sim.grid.vmin[1] + sim.grid.dv[1] * ((ivx - 1) + (ξv[β] + 1) * 0.5)
                        vy = sim.grid.vmin[2] + sim.grid.dv[2] * ((ivy - 1) + (ξv[γ] + 1) * 0.5)
                        vz = sim.grid.vmin[3] + sim.grid.dv[3] * ((ivz - 1) + (ξv[δ] + 1) * 0.5)
                        v2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                        sim.pool.f[β, γ, δ, ax, ay, b] = FT(n_loc * norm_c * exp(-v2 / (2 * vth^2)))
                    end
                end
            end
            copyto!(sim.pool.f0, sim.pool.f)
            compute_moments_2d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
            return nothing
        end

        # 2. Memory footprint, moments, diagnostics, and coupled step! for Pv ∈ {3, 2}
        sim_ref = Simulation(
            backend; dim = 2, Nx = 3, Ny = 3, Nv = (6, 6, 6),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = (-4.5, 4.5),
            P = 4, Pv = 4, periodic_v = true, stepper = :ssprk3, FT = Float64, FTF = Float64
        )
        _fill_2d_maxwell!(sim_ref)
        M_ref = compute_total_mass(sim_ref)
        P_ref = compute_total_momentum(sim_ref)
        E_ref = compute_energy_partition(sim_ref)

        for Pv in (3, 2)
            sim = Simulation(
                backend; dim = 2, Nx = 3, Ny = 3, Nv = (6, 6, 6),
                x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = (-4.5, 4.5),
                P = 4, Pv = Pv, periodic_v = true, stepper = :ssprk3, FT = Float64, FTF = Float64
            )
            @test size(sim.pool.f) == (Pv, Pv, Pv, 4, 4, sim.mgr.n_active)
            @test size(sim.pool.f_bc_x_left) == (Pv, Pv, Pv, 4, sim.mgr.n_active)
            @test length(sim.pool.f) / length(sim_ref.pool.f) ≈ (Pv / 4)^3 atol = 1.0e-12

            _fill_2d_maxwell!(sim)
            M_f = compute_total_mass(sim; from_kinetic = false)
            M_k = compute_total_mass(sim; from_kinetic = true)
            @test isapprox(M_f, M_k; rtol = 1.0e-12)
            @test isapprox(M_f, M_ref; rtol = Pv == 3 ? 5.0e-3 : 5.0e-2)

            Pm_f = compute_total_momentum(sim; from_kinetic = false)
            Pm_k = compute_total_momentum(sim; from_kinetic = true)
            @test isapprox(Pm_f, Pm_k; rtol = 1.0e-12)

            E_p = compute_energy_partition(sim)
            @test isfinite(E_p.E_kin) && E_p.E_kin > 0.0
            @test isapprox(E_p.E_kin, E_ref.E_kin; rtol = Pv == 3 ? 5.0e-3 : 8.0e-2)
            cas = compute_casimir_invariants(sim)
            @test isfinite(cas.C2) && cas.C2 > 0.0

            # Coupled step! mass conservation on non-uniform state (limiter off)
            sim.fields.Bx .= 0.8
            sim.fields.By .= 0.2
            sim.fields.Bz .= 0.5
            M0 = compute_total_mass(sim)
            for _ in 1:3
                step!(sim; dt = 0.01, apply_limiter = false)
            end
            @test all(isfinite, sim.pool.f)
            @test abs(compute_total_mass(sim) - M0) / M0 < 1.0e-11
        end

        # 3. Native CPU vs KA-CPU parity for stage update, moments, limiters, BCs, and obstacle
        sim_cpu = Simulation(
            backend; dim = 2, Nx = 3, Ny = 3, Nv = (3, 3, 3),
            x_bounds = (0.0, 4.0), y_bounds = (0.0, 4.0), v_bounds = (-3.5, 3.5),
            P = 4, Pv = 3, periodic_x = false, periodic_y = false, periodic_v = false,
            stepper = :lowstorage_rk2, limiter_mode = :subcell, FT = Float64, FTF = Float64
        )
        _fill_2d_maxwell!(sim_cpu)
        sim_cpu.fields.Bx .= 0.6
        sim_cpu.fields.By .= -0.3
        sim_cpu.fields.Bz .= 0.4
        sim_cpu.fields.Ex .= 0.1
        sim_cpu.fields.Ey .= -0.05
        sim_cpu.fields.Ez .= 0.08
        # Inject one small negative value so limiters actively engage
        sim_cpu.pool.f[1, 1, 1, 1, 1, 1] = -1.0e-4
        copyto!(sim_cpu.pool.f0, sim_cpu.pool.f)

        sim_ka = deepcopy(sim_cpu)
        bcs_2d = DomainBoundaries2D(
            x_min = InflowBoundary(n0 = 1.0, u0 = (0.5, 0.0, 0.0), T0 = 0.5),
            x_max = OutflowBoundary(),
            y_min = ConductingWallBoundary(),
            y_max = ConductingWallBoundary()
        )
        obs_2d = SphericalObstacle(center = (2.0, 2.0, 0.0), radius = 0.6, particle_bc = :absorbing)

        apply_domain_boundaries_2d!(sim_cpu.fields, sim_cpu.pool, sim_cpu.basis, sim_cpu.grid, bcs_2d, sim_cpu.mgr.n_active)
        apply_obstacle_particles_2d!(sim_cpu.pool, obs_2d, sim_cpu.grid, sim_cpu.basis, sim_cpu.mgr.n_active)
        vlasov_dg_stage_update_2d!(
            sim_cpu.pool.f0, sim_cpu.pool.f, sim_cpu.pool.f, 0.0, 1.0, 0.005,
            sim_cpu.pool, sim_cpu.fields, sim_cpu.basis, sim_cpu.grid, sim_cpu.mgr.n_active
        )
        zhang_shu_limiter_2d!(sim_cpu.pool.f0, sim_cpu.basis, sim_cpu.mgr.n_active)
        compute_moments_2d!(sim_cpu.fields, sim_cpu.pool, sim_cpu.basis, sim_cpu.grid, sim_cpu.mgr.n_active)

        LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = true
        try
            apply_domain_boundaries_2d!(sim_ka.fields, sim_ka.pool, sim_ka.basis, sim_ka.grid, bcs_2d, sim_ka.mgr.n_active)
            apply_obstacle_particles_2d!(sim_ka.pool, obs_2d, sim_ka.grid, sim_ka.basis, sim_ka.mgr.n_active)
            vlasov_dg_stage_update_2d!(
                sim_ka.pool.f0, sim_ka.pool.f, sim_ka.pool.f, 0.0, 1.0, 0.005,
                sim_ka.pool, sim_ka.fields, sim_ka.basis, sim_ka.grid, sim_ka.mgr.n_active
            )
            zhang_shu_limiter_2d!(sim_ka.pool.f0, sim_ka.basis, sim_ka.mgr.n_active)
            compute_moments_2d!(sim_ka.fields, sim_ka.pool, sim_ka.basis, sim_ka.grid, sim_ka.mgr.n_active)
        finally
            LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = false
        end

        @test isapprox(sim_cpu.pool.f_bc_x_left, sim_ka.pool.f_bc_x_left; atol = 1.0e-13, rtol = 1.0e-13)
        @test isapprox(sim_cpu.pool.f_bc_y_left, sim_ka.pool.f_bc_y_left; atol = 1.0e-13, rtol = 1.0e-13)
        @test isapprox(sim_cpu.pool.f0, sim_ka.pool.f0; atol = 1.0e-13, rtol = 1.0e-13)
        @test isapprox(sim_cpu.fields.n, sim_ka.fields.n; atol = 1.0e-13, rtol = 1.0e-13)
        @test minimum(sim_cpu.pool.f0) >= 0.0

        # 4. Sparse 2D3V + dynamic adaptation + multi-species + checkpoint round-trip + 0 B alloc
        sim_sp = Simulation(
            backend; dim = 2, Nx = 2, Ny = 2, Nv = (4, 4, 4),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = (-4.0, 4.0),
            P = 4, Pv = 3, sparse = true, adapt_sparse = true, max_blocks = 2 * 2 * 64,
            stepper = :lowstorage_rk2, FT = Float64, FTF = Float64
        )
        n_seeded = seed_maxwellian_blocks_2d!(
            sim_sp.pool, sim_sp.mgr, sim_sp.basis, sim_sp.grid, 2, 2, (4, 4, 4);
            vth = 0.8, f_thresh = 1.0e-4
        )
        @test n_seeded > 0 && n_seeded < 2 * 2 * 64
        compute_moments_2d!(sim_sp.fields, sim_sp.pool, sim_sp.basis, sim_sp.grid, sim_sp.mgr.n_active)
        step!(sim_sp; dt = 0.01, apply_limiter = true)
        @test all(isfinite, sim_sp.pool.f[:, :, :, :, :, 1:sim_sp.mgr.n_active])

        # Multi-species 2D3V with Pv = 3
        sim_ms = Simulation(
            backend; dim = 2, Nx = 2, Ny = 2, Nv = (3, 3, 3),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = (-3.5, 3.5),
            P = 4, Pv = 3, periodic_v = true, stepper = :lowstorage_rk2,
            species = [IonSpecies(:H, 1.0, 1.0, 1.0), IonSpecies(:He, 0.5, 2.0, 4.0)],
            FT = Float64, FTF = Float64
        )
        ms = species_state(sim_ms)
        @test size(ms.pools[1].f) == (3, 3, 3, 4, 4, sim_ms.mgr.n_active)
        @test size(ms.pools[2].f) == (3, 3, 3, 4, 4, sim_ms.mgr.n_active)
        for s in 1:2
            fill!(ms.pools[s].f, 1.0e-3)
            copyto!(ms.pools[s].f0, ms.pools[s].f)
        end
        step!(sim_ms; dt = 0.01, apply_limiter = false)
        @test all(isfinite, sim_ms.fields.n)

        # Zero-allocation steady-state step! with P = 4, Pv = 3
        sim_alloc = Simulation(
            backend; dim = 2, Nx = 2, Ny = 2, Nv = (3, 3, 3),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = (-3.5, 3.5),
            P = 4, Pv = 3, periodic_v = true, stepper = :lowstorage_rk2,
            limiter_mode = :subcell, FT = Float64, FTF = Float64
        )
        _fill_2d_maxwell!(sim_alloc)
        step!(sim_alloc; dt = 0.005, apply_limiter = true)
        @test (@allocated step!(sim_alloc; dt = 0.005, apply_limiter = true)) == 0

        # Checkpoint round-trip
        ckpt = joinpath(mktempdir(), "ckpt_2d_pv3.jld2")
        save_checkpoint(ckpt, sim_alloc)
        loaded = Simulation(load_checkpoint(ckpt), backend)
        @test size(loaded.pool.f) == size(sim_alloc.pool.f)
        @test loaded.pool.f == sim_alloc.pool.f
    end
end
