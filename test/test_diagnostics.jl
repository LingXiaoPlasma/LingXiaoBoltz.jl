using Test
using KernelAbstractions
using StaticArrays
using VlasovDG

@testset "Milestone 24: Exact Discrete Conservation Diagnostics" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    @testset "1D3V Mass, Momentum, Energy & Casimir Conservation" begin
        Nx = 4
        Nv = (8, 8, 8)
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = Nx,
            Nv = Nv,
            x_bounds = (0.0, 4.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            FT = FT,
            FTF = FT,
            Bx = 1.0
        )

        n_exact = 1.2
        u_exact = (0.4, -0.2, 0.1)
        vth = 0.6
        vth2 = 2 * vth^2
        norm_const = n_exact / ((2π * vth^2)^1.5)

        coords = Array(pool.block_coords)
        ξ = basis.ξ

        for b in 1:mgr.n_active
            ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)

                dist2 = (vx - u_exact[1])^2 + (vy - u_exact[2])^2 + (vz - u_exact[3])^2
                pool.f[β, γ, δ, α, b] = norm_const * exp(-dist2 / vth2)
            end
        end

        # Populate moments
        compute_moments!(fields, pool, basis, grid, mgr.n_active)

        # Set some background/perturbed fields
        fields.By .= 0.2
        fields.Bz .= -0.1
        fields.Ex .= 0.05
        fields.Ey .= 0.02
        fields.Ez .= -0.01

        # Test Mass Equivalence: macroscopic vs microscopic
        mass_macro = compute_total_mass(fields, basis, grid)
        mass_micro = compute_total_mass(pool, basis, grid, mgr.n_active)
        @test isapprox(mass_macro, 4.0 * n_exact, rtol = 1.0e-3)
        @test isapprox(mass_macro, mass_micro, rtol = 1.0e-12)

        # Test Momentum Equivalence: macroscopic vs microscopic
        P_macro = compute_total_momentum(fields, basis, grid)
        P_micro = compute_total_momentum(pool, basis, grid, mgr.n_active)
        expected_Px = mass_macro * u_exact[1]
        expected_Py = mass_macro * u_exact[2]
        expected_Pz = mass_macro * u_exact[3]

        @test isapprox(P_macro[1], expected_Px, rtol = 1.0e-3)
        @test isapprox(P_macro[2], expected_Py, rtol = 1.0e-3)
        @test isapprox(P_macro[3], expected_Pz, rtol = 1.0e-3)
        @test isapprox(P_macro, P_micro, rtol = 1.0e-12)

        # Test Energy Partition Breakdown
        E_tot, E_kin, E_mag, E_elec, E_fluid = compute_energy_partition(fields, pool, basis, grid, mgr.n_active)
        @test E_tot > 0.0
        @test E_kin > 0.0
        @test E_mag > 0.0
        @test E_elec > 0.0
        @test isapprox(E_tot, E_kin + E_mag + E_elec + E_fluid, rtol = 1.0e-14)

        # Consistency with compute_total_energy
        E_tot_legacy = compute_total_energy(fields, pool, basis, grid, mgr.n_active)
        @test isapprox(E_tot, E_tot_legacy.E_tot, rtol = 1.0e-14)

        # Test Casimir Invariants (L2 norm and Boltzmann entropy)
        C2, S = compute_casimir_invariants(pool, basis, grid, mgr.n_active)
        @test C2 > 0.0
        @test isfinite(S)

        # Test VDF Slices
        slice_vx_vy = extract_vdf_slice_vx_vy(pool, basis, grid, 2; ivz_probe = 4)
        @test size(slice_vx_vy.slice) == (Nv[1] * 4, Nv[2] * 4)
        @test all(slice_vx_vy.slice .>= 0.0)

        slice_x_vx = extract_vdf_slice_x_vx(pool, basis, grid; ivy_probe = 4, ivz_probe = 4)
        @test size(slice_x_vx.slice) == (Nx * 4, Nv[1] * 4)
        @test all(slice_x_vx.slice .>= 0.0)
    end

    @testset "2D3V Mass, Momentum, Energy & Casimir Conservation" begin
        Nx, Ny = 2, 2
        Nv = (4, 4, 4)
        grid, pool, fields, mgr = create_dense_grid_2d3v(
            backend;
            Nx = Nx,
            Ny = Ny,
            Nv = Nv,
            x_bounds = (0.0, 2.0),
            y_bounds = (0.0, 2.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            FT = FT,
            FTF = FT
        )

        n_exact = 1.0
        u_exact = (0.2, 0.3, -0.1)
        vth = 0.5
        vth2 = 2 * vth^2
        norm_const = n_exact / ((2π * vth^2)^1.5)

        coords = Array(pool.block_coords)
        ξ = basis.ξ

        for b in 1:mgr.n_active
            ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
            for αy in 1:4, αx in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)

                dist2 = (vx - u_exact[1])^2 + (vy - u_exact[2])^2 + (vz - u_exact[3])^2
                pool.f[β, γ, δ, αx, αy, b] = norm_const * exp(-dist2 / vth2)
            end
        end

        compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)

        fields.Bx .= 0.8
        fields.By .= 0.2
        fields.Bz .= 0.1
        fields.Ex .= 0.02
        fields.Ey .= -0.01
        fields.Ez .= 0.03

        # Test Mass
        mass_macro = compute_total_mass(fields, basis, grid)
        mass_micro = compute_total_mass(pool, basis, grid, mgr.n_active)
        @test isapprox(mass_macro, 4.0 * n_exact, rtol = 0.03)
        @test isapprox(mass_macro, mass_micro, rtol = 1.0e-12)

        # Test Momentum
        P_macro = compute_total_momentum(fields, basis, grid)
        P_micro = compute_total_momentum(pool, basis, grid, mgr.n_active)
        @test isapprox(P_macro, P_micro, rtol = 1.0e-12)

        # Test Energy Partition
        E_tot, E_kin, E_mag, E_elec, E_fluid = compute_energy_partition(fields, pool, basis, grid, mgr.n_active)
        @test E_tot > 0.0
        @test isapprox(E_tot, E_kin + E_mag + E_elec + E_fluid, rtol = 1.0e-14)
        @test isapprox(E_tot, compute_total_energy(fields, pool, basis, grid, mgr.n_active).E_tot, rtol = 1.0e-14)

        # Test Casimir
        C2, S = compute_casimir_invariants(pool, basis, grid, mgr.n_active)
        @test C2 > 0.0
        @test isfinite(S)
    end

    @testset "3D3V Mass, Momentum, Energy & Casimir Conservation" begin
        Nx, Ny, Nz = 2, 2, 2
        Nv = (4, 4, 4)
        grid, pool, fields, mgr = create_dense_grid_3d3v(
            backend;
            Nx = Nx,
            Ny = Ny,
            Nz = Nz,
            x_bounds = (0.0, 1.0),
            y_bounds = (0.0, 1.0),
            z_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT
        )

        n_exact = 1.0
        u_exact = (0.1, -0.1, 0.0)
        vth = 0.5
        vth2 = 2 * vth^2
        norm_const = n_exact / ((2π * vth^2)^1.5)

        coords = Array(pool.block_coords)
        ξ = basis.ξ

        for b in 1:mgr.n_active
            ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
            for αz in 1:4, αy in 1:4, αx in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)

                dist2 = (vx - u_exact[1])^2 + (vy - u_exact[2])^2 + (vz - u_exact[3])^2
                pool.f[β, γ, δ, αx, αy, αz, b] = norm_const * exp(-dist2 / vth2)
            end
        end

        compute_moments_3d!(fields, pool, basis, grid, mgr.n_active)

        fields.Bx .= 0.5
        fields.By .= 0.2
        fields.Bz .= -0.3
        fields.Ex .= 0.01
        fields.Ey .= 0.02
        fields.Ez .= -0.01

        # Test Mass
        mass_macro = compute_total_mass(fields, basis, grid)
        mass_micro = compute_total_mass(pool, basis, grid, mgr.n_active)
        @test isapprox(mass_macro, mass_micro, rtol = 1.0e-12)

        # Test Momentum
        P_macro = compute_total_momentum(fields, basis, grid)
        P_micro = compute_total_momentum(pool, basis, grid, mgr.n_active)
        @test isapprox(P_macro, P_micro, rtol = 1.0e-12)

        # Test Energy Partition
        E_tot, E_kin, E_mag, E_elec, E_fluid = compute_energy_partition(fields, pool, basis, grid, mgr.n_active)
        @test E_tot > 0.0
        @test isapprox(E_tot, E_kin + E_mag + E_elec + E_fluid, rtol = 1.0e-14)
        @test isapprox(E_tot, compute_total_energy(fields, pool, basis, grid, mgr.n_active).E_tot, rtol = 1.0e-14)

        # Test Casimir
        C2, S = compute_casimir_invariants(pool, basis, grid, mgr.n_active)
        @test C2 > 0.0
        @test isfinite(S)
    end

    @testset "ConservationCallback & CasimirCallback Execution" begin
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

        sim.fields.By .= 0.05
        sim.fields.Bz .= 0.02
        sim.pool.f .= 0.01
        compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)

        cb_cons = ConservationCallback(interval = 1, verbose = false)
        cb_casimir = CasimirCallback(interval = 1, verbose = false)

        # Run 3 steps with callbacks
        dt = 0.05
        run_simulation!(sim; tspan = (0.0, 3 * dt), dt = dt, callbacks = [cb_cons, cb_casimir], verbose = false)

        @test length(cb_cons.times) >= 3
        @test length(cb_cons.mass_history) >= 3
        @test length(cb_cons.mass_drift) >= 3
        @test length(cb_cons.energy_drift) >= 3
        @test length(cb_cons.momentum_history) >= 3

        @test length(cb_casimir.times) >= 3
        @test length(cb_casimir.C2_history) >= 3
        @test length(cb_casimir.entropy_history) >= 3

        # Test print_conservation_summary doesn't error
        io = IOBuffer()
        print_conservation_summary(io, cb_cons)
        summary_str = String(take!(io))
        @test occursin("Conservation Audit Summary", summary_str)
        @test occursin("Mass Drift", summary_str)
        @test occursin("Energy Drift", summary_str)
    end
end
