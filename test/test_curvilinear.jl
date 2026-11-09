using Test
using LinearAlgebra
using StaticArrays
using KernelAbstractions
using VlasovDG

@testset "Milestone 27: Curvilinear Coordinate Systems & Discrete GCL" begin
    basis64 = gll_basis4(Float64)
    basis32 = gll_basis4(Float32)

    @testset "2D Annular Polar Sector Mapping" begin
        map_polar = AnnularSectorMapping2D(r_min = 1.0, r_max = 4.0, theta_min = 0.0, theta_max = 0.5π)

        # Test boundary points
        x0, y0 = map_polar(-1.0, -1.0)
        @test isapprox(x0, 1.0; atol = 1.0e-14)
        @test isapprox(y0, 0.0; atol = 1.0e-14)

        x1, y1 = map_polar(1.0, 1.0)
        @test isapprox(x1, 0.0; atol = 1.0e-14)
        @test isapprox(y1, 4.0; atol = 1.0e-14)

        # Compute metric
        metric64 = compute_curvilinear_metric_2d(map_polar, 4, 4, basis64)
        @test all(metric64.J .> 0.0)
        @test all(metric64.inv_J .> 0.0)
        @test isapprox(metric64.J .* metric64.inv_J, ones(4, 4, 4, 4); atol = 1.0e-14)

        # GCL satisfaction: D_ξ(J a^ξ) + D_η(J a^η) ≡ 0
        res_x, res_y = verify_gcl_metric_invariants_2d(metric64, basis64)
        @test res_x < 5.0e-14
        @test res_y < 5.0e-14

        # Free-stream preservation: uniform f remains strictly stationary
        fs_leak = verify_freestream_curvilinear_2d(metric64, basis64, 1.5, -2.3)
        @test fs_leak < 5.0e-14

        # Float32 test
        metric32 = compute_curvilinear_metric_2d(map_polar, 4, 4, basis32; FT = Float32)
        @test eltype(metric32.J) === Float32
        res32_x, res32_y = verify_gcl_metric_invariants_2d(metric32, basis32)
        @test res32_x < 2.0e-5
        @test res32_y < 2.0e-5
    end

    @testset "2D Conformal Sheath Clustered Mapping" begin
        # High α concentrates grid resolution near obstacle limb r = R_obs
        map_sheath = ConformalSheathMapping2D(
            R_obs = 1.0,
            R_outer = 5.0,
            alpha = 3.0,
            theta_min = -0.4π,
            theta_max = 0.4π
        )

        # Verify inner boundary matches obstacle limb
        x_inner, y_inner = map_sheath(-1.0, 0.0)
        r_inner = sqrt(x_inner^2 + y_inner^2)
        @test isapprox(r_inner, 1.0; atol = 1.0e-14)

        # Verify outer boundary matches R_outer
        x_outer, y_outer = map_sheath(1.0, 0.0)
        r_outer = sqrt(x_outer^2 + y_outer^2)
        @test isapprox(r_outer, 5.0; atol = 1.0e-14)

        # Verify resolution clustering: dr/dξ at inner boundary is smaller than at outer boundary
        eps = 1.0e-5
        r_inner_p = sqrt(sum(map_sheath(-1.0 + eps, 0.0) .^ 2))
        dr_inner = (r_inner_p - r_inner) / eps

        r_outer_m = sqrt(sum(map_sheath(1.0 - eps, 0.0) .^ 2))
        dr_outer = (r_outer - r_outer_m) / eps

        @test dr_inner < 0.25 * dr_outer

        # Compute metric and verify GCL
        metric = compute_curvilinear_metric_2d(map_sheath, 4, 4, basis64)
        @test all(metric.J .> 0.0)

        res_x, res_y = verify_gcl_metric_invariants_2d(metric, basis64)
        @test res_x < 5.0e-14
        @test res_y < 5.0e-14

        # Free-stream preservation
        fs_leak = verify_freestream_curvilinear_2d(metric, basis64, -0.8, 1.4)
        @test fs_leak < 5.0e-14
    end

    @testset "2D Dipolar Flux-Tube Field-Aligned Mapping" begin
        map_dipole = DipolarFluxTubeMapping2D(
            L_min = 2.0,
            L_max = 6.0,
            chi_min = -0.05,
            chi_max = 0.05,
            Rp = 1.0
        )

        # Equator (chi = 0): r = L * Rp, z = 0, x = L * Rp
        x_eq, z_eq = map_dipole(0.0, 0.0)
        L_mid = 0.5 * (2.0 + 6.0)
        @test isapprox(x_eq, L_mid; atol = 1.0e-12)
        @test isapprox(z_eq, 0.0; atol = 1.0e-12)

        # Field line equation: for any point along a coordinate line xi = const,
        # r = L * Rp * sin²θ, so r / sin²θ must strictly equal L * Rp
        for eta in (-0.8, -0.3, 0.0, 0.3, 0.8)
            x_pt, z_pt = map_dipole(0.2, eta)
            r_pt = sqrt(x_pt^2 + z_pt^2)
            sin_th = x_pt / r_pt
            L_recovered = r_pt / (sin_th^2 * map_dipole.Rp)
            L_expected = 2.0 + 0.5 * (6.0 - 2.0) * (0.2 + 1.0)
            @test isapprox(L_recovered, L_expected; atol = 1.0e-10)
        end

        # Compute metric and verify GCL
        metric = compute_curvilinear_metric_2d(map_dipole, 4, 4, basis64)
        @test all(metric.J .> 0.0)

        res_x, res_y = verify_gcl_metric_invariants_2d(metric, basis64)
        @test res_x < 5.0e-14
        @test res_y < 5.0e-14

        # Free-stream preservation
        fs_leak = verify_freestream_curvilinear_2d(metric, basis64, 0.5, -1.2)
        @test fs_leak < 5.0e-14
    end

    @testset "3D Wavy Deformed Box Mapping & Kopriva Invariants" begin
        map_wavy = WavyMapping3D(
            Lx = 2π,
            Ly = 2π,
            Lz = 2π,
            amp_x = 0.08,
            amp_y = 0.08,
            amp_z = 0.08
        )

        metric3d = compute_curvilinear_metric_3d(map_wavy, 2, 2, 2, basis64)
        @test all(metric3d.J .> 0.0)
        @test all(metric3d.inv_J .> 0.0)

        # 3D GCL audit: D1(J a^1) + D2(J a^2) + D3(J a^3) ≡ 0
        rx, ry, rz = verify_gcl_metric_invariants_3d(metric3d, basis64)
        @test rx < 5.0e-14
        @test ry < 5.0e-14
        @test rz < 5.0e-14
    end

    @testset "3D Spherical Shell Sector Mapping" begin
        map_sphere = SphericalShellMapping3D(
            r_min = 1.0,
            r_max = 3.0,
            th_min = 0.25π,
            th_max = 0.75π,
            ph_min = 0.1π,
            ph_max = 0.9π
        )

        # Test point on sphere
        x, y, z = map_sphere(0.0, 0.0, 0.0)
        r = sqrt(x^2 + y^2 + z^2)
        @test isapprox(r, 2.0; atol = 1.0e-12)

        # Compute 3D metric
        metric_sphere = compute_curvilinear_metric_3d(map_sphere, 2, 2, 2, basis64)
        @test all(metric_sphere.J .> 0.0)

        # 3D GCL audit
        rx, ry, rz = verify_gcl_metric_invariants_3d(metric_sphere, basis64)
        @test rx < 5.0e-14
        @test ry < 5.0e-14
        @test rz < 5.0e-14
    end

    @testset "Curvilinear Spatial Advection RHS & Free-Stream Preservation" begin
        map_annular = AnnularSectorMapping2D(r_min = 1.5, r_max = 3.5, theta_min = 0.1, theta_max = 1.3)
        Nx, Ny = 4, 4
        metric = compute_curvilinear_metric_2d(map_annular, Nx, Ny, basis64)

        # 1. Test 2D spatial field advection with constant state f ≡ 3.7
        f_2d = fill(3.7, 4, 4, Nx, Ny)
        rhs_2d = zeros(4, 4, Nx, Ny)
        curvilinear_spatial_advection_rhs_2d!(rhs_2d, f_2d, 1.8, -2.5, metric, basis64)
        @test maximum(abs, rhs_2d) < 5.0e-12

        # 2. Test phase-space pool advection with constant state f ≡ 2.0
        backend = CPU()
        grid, pool, fields, mgr = create_dense_grid_2d3v(
            backend;
            Nx = Nx,
            Ny = Ny,
            Nv = (2, 2, 2),
            x_bounds = (1.5, 3.5),
            y_bounds = (0.1, 1.3),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = Float64,
            FTF = Float64
        )

        pool.f .= 2.0
        curvilinear_spatial_advection_rhs_2d!(pool, metric, basis64, grid, mgr)
        @test maximum(abs, pool.rhs) < 5.0e-12

        # 3. Non-constant profile produces non-zero physical advection
        for iy in 1:Ny, ix in 1:Nx, ay in 1:4, ax in 1:4
            f_2d[ax, ay, ix, iy] = sin(metric.x[ax, ay, ix, iy]) * cos(metric.y[ax, ay, ix, iy])
        end
        curvilinear_spatial_advection_rhs_2d!(rhs_2d, f_2d, 1.0, 1.0, metric, basis64)
        @test maximum(abs, rhs_2d) > 0.05

        # 4. Coupled curvilinear_vlasov_x_advection_2d! with inter-element upwind SAT fluxes
        for P in (3, 4, 5)
            basis_p = gll_basis(Val(P), Float64)
            metric_p = compute_curvilinear_metric_2d(map_annular, Nx, Ny, basis_p)

            f_const = fill(2.5, P, P, Nx, Ny)
            rhs_const = zeros(Float64, P, P, Nx, Ny)
            curvilinear_vlasov_x_advection_2d!(rhs_const, f_const, 1.2, -0.7, metric_p, basis_p)
            @test maximum(abs, rhs_const) < 5.0e-12

            # Place pulse in interior element (2, 2) so all 4 faces are conforming interior interfaces
            f_pulse = zeros(Float64, P, P, Nx, Ny)
            f_pulse[:, :, 2, 2] .= 1.0
            rhs_pulse = zeros(Float64, P, P, Nx, Ny)
            curvilinear_vlasov_x_advection_2d!(rhs_pulse, f_pulse, 1.0, 0.5, metric_p, basis_p)

            w_p = basis_p.w
            dM_dt = sum(
                w_p[ax] * w_p[ay] * metric_p.J[ax, ay, ix, iy] * rhs_pulse[ax, ay, ix, iy]
                    for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
            )
            @test abs(dM_dt) < 1.0e-13
            @test maximum(abs, rhs_pulse[:, :, 3, 2]) > 0.01
        end

        # 5. Verify 6D PhaseSpacePool2D3V curvilinear_vlasov_x_advection_2d! matches 4D slice
        #    on non-constant f (verifies +x/-x/+y/-y neighbor convention)
        fill!(pool.f, 0.0)
        for b in 1:mgr.n_active
            ix = pool.block_coords[1, b]
            iy = pool.block_coords[2, b]
            if ix == 2 && iy == 2
                pool.f[:, :, :, :, :, b] .= 1.0
            end
        end
        curvilinear_vlasov_x_advection_2d!(pool, metric, basis64, grid, mgr)
        for b in 1:mgr.n_active
            ix = Int(pool.block_coords[1, b])
            iy = Int(pool.block_coords[2, b])
            ivx = Int(pool.block_coords[3, b])
            ivy = Int(pool.block_coords[4, b])
            if ivx == 1 && ivy == 1
                vx_b1 = grid.vmin[1] + grid.dv[1] * (0.0 + (basis64.ξ[1] + 1.0) * 0.5)
                vy_g1 = grid.vmin[2] + grid.dv[2] * (0.0 + (basis64.ξ[1] + 1.0) * 0.5)
                f_slice = zeros(Float64, 4, 4, Nx, Ny)
                f_slice[:, :, 2, 2] .= 1.0
                rhs_slice = zeros(Float64, 4, 4, Nx, Ny)
                curvilinear_vlasov_x_advection_2d!(rhs_slice, f_slice, vx_b1, vy_g1, metric, basis64)
                @test isapprox(pool.rhs[1, 1, 1, :, :, b], rhs_slice[:, :, ix, iy]; atol = 1.0e-13)
            end
        end
    end
end
