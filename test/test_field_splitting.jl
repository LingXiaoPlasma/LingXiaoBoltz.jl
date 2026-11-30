using Test
using StaticArrays
using KernelAbstractions
using MagnetostaticsCore: MagnetostaticsCore
using LingXiaoBoltz

@testset "Magnetic Field Splitting (B0 + B1)" begin
    backend = CPU()
    basis = gll_basis4(Float64)

    @testset "UniformBackgroundField" begin
        b0_uniform = UniformBackgroundField(1.0, -2.0, 3.5)
        @test evaluate_background_field(b0_uniform, 0.0, 0.0, 0.0) == SVector(1.0, -2.0, 3.5)
        @test evaluate_background_field(b0_uniform, 10.0, -5.0, 100.0) == SVector(1.0, -2.0, 3.5)

        # 1D array fill
        grid1d, pool1d, fields1d, mgr1d = create_dense_grid_1d3v(backend; Nx = 4, Nv = (4, 4, 4), x_bounds = (-1.0, 1.0), v_bounds = (-4.0, 4.0), FT = Float64)
        B0_1d = zeros(Float64, 4, 4, 3)
        fill_background_field_1d!(B0_1d, b0_uniform, grid1d, basis)
        @test all(B0_1d[:, :, 1] .≈ 1.0)
        @test all(B0_1d[:, :, 2] .≈ -2.0)
        @test all(B0_1d[:, :, 3] .≈ 3.5)

        # 2D array fill
        res2d = create_dense_grid_2d3v(backend; Nx = 4, Ny = 4, Nv = (4, 4, 4), x_bounds = (-1.0, 1.0), y_bounds = (-1.0, 1.0))
        B0x_2d = zeros(Float64, 4, 4, 4, 4)
        B0y_2d = zeros(Float64, 4, 4, 4, 4)
        B0z_2d = zeros(Float64, 4, 4, 4, 4)
        fill_background_field_2d!(B0x_2d, B0y_2d, B0z_2d, b0_uniform, res2d.grid, basis)
        @test all(B0x_2d .≈ 1.0)
        @test all(B0y_2d .≈ -2.0)
        @test all(B0z_2d .≈ 3.5)
    end

    @testset "DipoleField Analytic Formulation" begin
        # Dipole moment M = (0, 0, -5.0) centered at origin
        dipole = DipoleField(center = (0.0, 0.0, 0.0), moment = (0.0, 0.0, -5.0), core_radius = 1.0)

        # 1. On dipole axis (z-axis, r = (0, 0, z)): B = (0, 0, 2 M_z / z^3)
        z_val = 2.0
        B_axis = evaluate_background_field(dipole, 0.0, 0.0, z_val)
        expected_Bz_axis = 2.0 * (-5.0) / (z_val^3) # -1.25
        @test B_axis[1] ≈ 0.0 atol = 1.0e-14
        @test B_axis[2] ≈ 0.0 atol = 1.0e-14
        @test B_axis[3] ≈ expected_Bz_axis atol = 1.0e-14

        # 2. On magnetic equator (x-axis, r = (x, 0, 0)): B = (0, 0, -M_z / x^3)
        x_val = 2.0
        B_eq = evaluate_background_field(dipole, x_val, 0.0, 0.0)
        expected_Bz_eq = -(-5.0) / (x_val^3) # +0.625
        @test B_eq[1] ≈ 0.0 atol = 1.0e-14
        @test B_eq[2] ≈ 0.0 atol = 1.0e-14
        @test B_eq[3] ≈ expected_Bz_eq atol = 1.0e-14

        # 3. Regularization inside core: no NaNs or Infs at origin
        B_origin = evaluate_background_field(dipole, 0.0, 0.0, 0.0)
        @test isfinite(B_origin[1]) && isfinite(B_origin[2]) && isfinite(B_origin[3])
        @test B_origin[3] ≈ -(-5.0) / (1.0^3) atol = 1.0e-12

        # 4. Analytic divergence-free condition: ∇ · B0 = 0 outside core
        # Use numerical differentiation to verify div(B0) ≈ 0
        h = 1.0e-5
        x0, y0, z0 = 2.5, 3.0, 2.0
        dBx_dx = (evaluate_background_field(dipole, x0 + h, y0, z0)[1] - evaluate_background_field(dipole, x0 - h, y0, z0)[1]) / (2 * h)
        dBy_dy = (evaluate_background_field(dipole, x0, y0 + h, z0)[2] - evaluate_background_field(dipole, x0, y0 - h, z0)[2]) / (2 * h)
        dBz_dz = (evaluate_background_field(dipole, x0, y0, z0 + h)[3] - evaluate_background_field(dipole, x0, y0, z0 - h)[3]) / (2 * h)
        div_B0 = dBx_dx + dBy_dy + dBz_dz
        @test abs(div_B0) < 1.0e-8

        # 5. Analytic curl-free condition: ∇ × B0 = 0 outside core
        dBy_dx = (evaluate_background_field(dipole, x0 + h, y0, z0)[2] - evaluate_background_field(dipole, x0 - h, y0, z0)[2]) / (2 * h)
        dBx_dy = (evaluate_background_field(dipole, x0, y0 + h, z0)[1] - evaluate_background_field(dipole, x0, y0 - h, z0)[1]) / (2 * h)
        curl_z = dBy_dx - dBx_dy
        @test abs(curl_z) < 1.0e-8
    end

    @testset "Ohm's Law with Magnetic Field Splitting" begin
        res2d = create_dense_grid_2d3v(backend; Nx = 8, Ny = 8, Nv = (4, 4, 4), x_bounds = (-5.0, 5.0), y_bounds = (-5.0, 5.0))
        fields = res2d.fields
        grid = res2d.grid

        # Set uniform plasma density and drift
        fields.n .= 1.0
        fields.ux .= 0.5
        fields.uy .= 0.0
        fields.uz .= 0.0

        # Perturbation field B1
        fields.Bx .= 0.0
        fields.By .= 0.0
        fields.Bz .= 0.2

        # Dipole field B0
        dipole = DipoleField(center = (0.0, 0.0, 0.0), moment = (0.0, 0.0, -10.0), core_radius = 1.5)
        B0x = zeros(Float64, 4, 4, 8, 8)
        B0y = zeros(Float64, 4, 4, 8, 8)
        B0z = zeros(Float64, 4, 4, 8, 8)
        fill_background_field_2d!(B0x, B0y, B0z, dipole, grid, basis)

        # Compute Ohm's law with B0
        compute_ohm_electric_field_2d!(
            fields, basis, grid.dx_inv, grid.dy_inv;
            Te = 0.0, eta = 0.0, n_floor = 1.0e-4, periodic = false,
            B0x = B0x, B0y = B0y, B0z = B0z
        )

        # Ey should equal - (uz * Bx - ux * Bz_tot) = + ux * Bz_tot = 0.5 * (0.2 + B0z)
        # Check at a known exterior point (ix=8, iy=8, ax=4, ay=4)
        b0z_sample = B0z[4, 4, 8, 8]
        expected_Ey = 0.5 * (0.2 + b0z_sample)
        @test fields.Ey[4, 4, 8, 8] ≈ expected_Ey atol = 1.0e-12

        # Subcycled solver step with B0
        solve_fields_subcycled_2d!(
            fields, basis, grid, 0.01; n_sub = 3, Te = 0.0, eta = 0.0, periodic = false,
            B0x = B0x, B0y = B0y, B0z = B0z
        )
        @test all(isfinite, fields.Bx)
        @test all(isfinite, fields.By)
        @test all(isfinite, fields.Bz)
        @test all(isfinite, fields.Ex)
        @test all(isfinite, fields.Ey)
        @test all(isfinite, fields.Ez)
    end

    @testset "General polynomial degree P=3 background fields" begin
        basis3 = gll_basis(Val(3))
        dipole = DipoleField(center = (0.0, 0.0, 0.0), moment = (0.0, 0.0, -5.0), core_radius = 1.0)

        g1, _, _, _ = create_dense_grid_1d3v(
            CPU(); Nx = 4, Nv = (2, 2, 2), x_bounds = (-2.0, 2.0),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)), P = 3
        )
        B0_1d = zeros(Float64, 3, 4, 3)
        fill_background_field_1d!(B0_1d, dipole, g1, basis3)
        @test all(isfinite, B0_1d)

        g2, _, _, _ = create_dense_grid_2d3v(
            CPU(); Nx = 4, Ny = 4, Nv = (2, 2, 2), x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)), P = 3
        )
        B0x2 = zeros(Float64, 3, 3, 4, 4); B0y2 = similar(B0x2); B0z2 = similar(B0x2)
        fill_background_field_2d!(B0x2, B0y2, B0z2, dipole, g2, basis3)
        @test all(isfinite, B0z2)

        B0x3 = zeros(Float64, 3, 3, 3, 2, 2, 2); B0y3 = similar(B0x3); B0z3 = similar(B0x3)
        fill_background_field_3d!(B0x3, B0y3, B0z3, dipole, -1.0, 1.0, 2, -1.0, 1.0, 2, -1.0, 1.0, 2, basis3)
        @test all(isfinite, B0z3)
    end

    @testset "M3A: MagnetostaticsCore parity" begin
        dip_legacy = DipoleField(center = (0.0, 0.0, 0.0), moment = (0.0, 0.0, -5.0), core_radius = 1.0)
        dip_core = MagnetostaticsCore.Dipole(SVector(0.0, 0.0, -5.0); r_min = 1.0, k = 1.0)
        @test dip_legacy isa AbstractBackgroundField
        @test dip_core isa AbstractBackgroundField
        @test dip_legacy(1.5, -0.5, 0.7) ≈ evaluate_background_field(dip_core, 1.5, -0.5, 0.7) atol = 1.0e-14

        ld_legacy = LineDipole2D(center = (0.0, 0.0), moment = 1.0, core_radius = 0.5)
        ld_core = MagnetostaticsCore.LineDipole2D(SVector(0.0, -1.0); r_min = 0.5, k = 1.0)
        @test ld_legacy(1.2, -0.7, 0.0) ≈ evaluate_background_field(ld_core, 1.2, -0.7, 0.0) atol = 1.0e-14

        uni_core = MagnetostaticsCore.UniformField(SVector(0.2, -0.3, 0.4))
        basis = gll_basis4(Float64)
        g2, _, _, _ = create_dense_grid_2d3v(
            CPU(); Nx = 4, Ny = 4, Nv = (2, 2, 2), x_bounds = (-1.0, 1.0), y_bounds = (-1.0, 1.0),
        )
        B0x = zeros(Float64, 4, 4, 4, 4); B0y = similar(B0x); B0z = similar(B0x)
        fill_background_field_2d!(B0x, B0y, B0z, uni_core, g2, basis)
        @test all(B0x .≈ 0.2) && all(B0y .≈ -0.3) && all(B0z .≈ 0.4)
    end
end
