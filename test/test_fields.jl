using Test
using KernelAbstractions
using LingXiaoDG

@testset "1D & 2D DG-GLL Field Derivatives, Ohm Solver & Faraday RHS" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    @testset "1D Spatial Derivative, Full Ohm's Law & Faraday RHS" begin
        Nx = 16
        L = 2π
        grid, _, fields, _ = create_dense_grid_1d3v(
            backend;
            Nx = Nx, Nv = (1, 1, 1),
            x_bounds = (0.0, L),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            FT = FT, FTF = FT, Bx = 1.2, periodic_x = true
        )

        dx = grid.dx
        ξ = basis.ξ
        x_nodes = [
            grid.xmin + (ix - 1) * dx + 0.5 * (ξ[α] + 1) * dx
                for α in 1:4, ix in 1:Nx
        ]

        # 1. Asymmetric periodic DG spatial derivative
        u = @. sin(x_nodes + 0.3) + 0.5 * cos(2 * x_nodes - 0.4)
        du_num = similar(u)
        spatial_derivative_gll!(du_num, u, basis, grid.dx_inv; periodic = true)
        du_exact = @. cos(x_nodes + 0.3) - sin(2 * x_nodes - 0.4)
        @test maximum(abs, du_num .- du_exact) < 6.0e-3

        # 2. Full 1D Generalized Ohm's Law with all four terms: -u x B + (J x B)/n - Te ∇n/n + η J
        Te = 0.45
        eta = 0.08
        Bx0 = grid.Bx
        fields.n .= @. 1.5 + 0.3 * sin(x_nodes + 0.2)
        fields.ux .= @. 0.4 * cos(x_nodes - 0.1)
        fields.uy .= @. -0.25 * sin(x_nodes + 0.4)
        fields.uz .= @. 0.3 * cos(x_nodes + 0.5)
        fields.By .= @. 0.6 * sin(x_nodes - 0.3)
        fields.Bz .= @. 0.5 * cos(x_nodes + 0.1)

        compute_ohm_electric_field!(
            fields, basis, grid.dx_inv; Te = Te, eta = eta, n_floor = 1.0e-6, periodic = true
        )

        dn_dx = @. 0.3 * cos(x_nodes + 0.2)
        dBy_dx = @. 0.6 * cos(x_nodes - 0.3)
        dBz_dx = @. -0.5 * sin(x_nodes + 0.1)
        Jy_ex = @. -dBz_dx
        Jz_ex = dBy_dx

        exact_Ex = @. -(fields.uy * fields.Bz - fields.uz * fields.By) +
            (Jy_ex * fields.Bz - Jz_ex * fields.By) / fields.n -
            Te * dn_dx / fields.n
        exact_Ey = @. -(fields.uz * Bx0 - fields.ux * fields.Bz) +
            (Jz_ex * Bx0) / fields.n + eta * Jy_ex
        exact_Ez = @. -(fields.ux * fields.By - fields.uy * Bx0) -
            (Jy_ex * Bx0) / fields.n + eta * Jz_ex

        @test maximum(abs, fields.Ex .- exact_Ex) < 2.0e-3
        @test maximum(abs, fields.Ey .- exact_Ey) < 2.0e-3
        @test maximum(abs, fields.Ez .- exact_Ez) < 2.0e-3

        # 3. 1D Faraday RHS: ∂By/∂t = ∂Ez/∂x, ∂Bz/∂t = -∂Ey/∂x
        Ey_test = @. 0.7 * sin(x_nodes - 0.2)
        Ez_test = @. -0.4 * cos(x_nodes + 0.5)
        dBy_rhs = similar(Ey_test)
        dBz_rhs = similar(Ez_test)
        faraday_rhs!(dBy_rhs, dBz_rhs, Ez_test, Ey_test, basis, grid.dx_inv; periodic = true)

        @test maximum(abs, dBy_rhs .- (@. 0.4 * sin(x_nodes + 0.5))) < 2.0e-3
        @test maximum(abs, dBz_rhs .- (@. -0.7 * cos(x_nodes - 0.2))) < 2.0e-3
    end

    @testset "2D Full Ohm's Law & Faraday-GLM RHS" begin
        Nx, Ny = 8, 8
        res2 = create_dense_grid_2d3v(
            backend;
            Nx = Nx, Ny = Ny, Nv = (1, 1, 1),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            periodic_x = true, periodic_y = true,
            ch = 1.2, cp = 0.8
        )
        grid = res2.grid
        fields = res2.fields
        dx, dy = grid.dx, grid.dy
        ξ = basis.ξ

        Te = 0.35
        eta = 0.06
        exact_Ex = zeros(FT, 4, 4, Nx, Ny)
        exact_Ey = zeros(FT, 4, 4, Nx, Ny)
        exact_Ez = zeros(FT, 4, 4, Nx, Ny)

        for iy in 1:Ny, ix in 1:Nx, ay in 1:4, ax in 1:4
            x = (ix - 1) * dx + 0.5 * (ξ[ax] + 1) * dx
            y = (iy - 1) * dy + 0.5 * (ξ[ay] + 1) * dy

            n = 1.4 + 0.25 * sin(x + 0.2) + 0.2 * cos(y - 0.3)
            dn_dx = 0.25 * cos(x + 0.2)
            dn_dy = -0.2 * sin(y - 0.3)

            ux = 0.3 * sin(x - y + 0.1)
            uy = -0.25 * cos(x + 0.4)
            uz = 0.2 * sin(y + 0.5)

            bx = 0.8 + 0.3 * cos(x - 0.1) * sin(y + 0.2)
            by = -0.5 + 0.25 * sin(x + 0.3) * cos(y - 0.1)
            bz = 0.4 * sin(x + y - 0.2)

            dBx_dy = 0.3 * cos(x - 0.1) * cos(y + 0.2)
            dBy_dx = 0.25 * cos(x + 0.3) * cos(y - 0.1)
            dBz_dx = 0.4 * cos(x + y - 0.2)
            dBz_dy = 0.4 * cos(x + y - 0.2)

            fields.n[ax, ay, ix, iy] = n
            fields.ux[ax, ay, ix, iy] = ux
            fields.uy[ax, ay, ix, iy] = uy
            fields.uz[ax, ay, ix, iy] = uz
            fields.Bx[ax, ay, ix, iy] = bx
            fields.By[ax, ay, ix, iy] = by
            fields.Bz[ax, ay, ix, iy] = bz

            jx = dBz_dy
            jy = -dBz_dx
            jz = dBy_dx - dBx_dy
            exact_Ex[ax, ay, ix, iy] = -(uy * bz - uz * by) + (jy * bz - jz * by) / n - Te * dn_dx / n + eta * jx
            exact_Ey[ax, ay, ix, iy] = -(uz * bx - ux * bz) + (jz * bx - jx * bz) / n - Te * dn_dy / n + eta * jy
            exact_Ez[ax, ay, ix, iy] = -(ux * by - uy * bx) + (jx * by - jy * bx) / n + eta * jz
        end

        compute_ohm_electric_field_2d!(
            fields, basis, grid.dx_inv, grid.dy_inv;
            Te = Te, eta = eta, n_floor = 1.0e-8, periodic = true
        )
        @test maximum(abs, fields.Ex .- exact_Ex) < 5.0e-3
        @test maximum(abs, fields.Ey .- exact_Ey) < 5.0e-3
        @test maximum(abs, fields.Ez .- exact_Ez) < 5.0e-3

        # 2D Faraday-GLM RHS on smooth periodic E, B, psi
        exact_dBx = zeros(FT, 4, 4, Nx, Ny)
        exact_dBy = zeros(FT, 4, 4, Nx, Ny)
        exact_dBz = zeros(FT, 4, 4, Nx, Ny)
        exact_dpsi = zeros(FT, 4, 4, Nx, Ny)
        ch2 = grid.ch^2
        damp = ch2 / (grid.cp^2 + 1.0e-12)

        for iy in 1:Ny, ix in 1:Nx, ay in 1:4, ax in 1:4
            x = (ix - 1) * dx + 0.5 * (ξ[ax] + 1) * dx
            y = (iy - 1) * dy + 0.5 * (ξ[ay] + 1) * dy

            ex = 0.3 * sin(x + 0.1) * cos(y - 0.2)
            ey = -0.25 * cos(x - 0.3) * sin(y + 0.4)
            ez = 0.4 * sin(x - y + 0.3)
            bx = 0.35 * sin(x + 0.2)
            by = -0.2 * cos(y - 0.4)
            psi = 0.15 * cos(x + y - 0.1)

            fields.Ex[ax, ay, ix, iy] = ex
            fields.Ey[ax, ay, ix, iy] = ey
            fields.Ez[ax, ay, ix, iy] = ez
            fields.Bx[ax, ay, ix, iy] = bx
            fields.By[ax, ay, ix, iy] = by
            fields.psi[ax, ay, ix, iy] = psi

            dEz_dx = 0.4 * cos(x - y + 0.3)
            dEz_dy = -0.4 * cos(x - y + 0.3)
            dEx_dy = -0.3 * sin(x + 0.1) * sin(y - 0.2)
            dEy_dx = 0.25 * sin(x - 0.3) * sin(y + 0.4)
            dpsi_dx = -0.15 * sin(x + y - 0.1)
            dpsi_dy = -0.15 * sin(x + y - 0.1)
            dBx_dx = 0.35 * cos(x + 0.2)
            dBy_dy = 0.2 * sin(y - 0.4)

            exact_dBx[ax, ay, ix, iy] = -dEz_dy - dpsi_dx
            exact_dBy[ax, ay, ix, iy] = dEz_dx - dpsi_dy
            exact_dBz[ax, ay, ix, iy] = dEx_dy - dEy_dx
            exact_dpsi[ax, ay, ix, iy] = -ch2 * (dBx_dx + dBy_dy) - damp * psi
        end

        dBx = similar(fields.Bx)
        dBy = similar(fields.By)
        dBz = similar(fields.Bz)
        dpsi = similar(fields.psi)
        faraday_glm_rhs_2d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic = true)

        @test maximum(abs, dBx .- exact_dBx) < 5.0e-3
        @test maximum(abs, dBy .- exact_dBy) < 5.0e-3
        @test maximum(abs, dBz .- exact_dBz) < 5.0e-3
        @test maximum(abs, dpsi .- exact_dpsi) < 5.0e-3
    end

    @testset "Hyper-resistivity (eta_h): Analytical k^4 Decay, Energy Dissipation & step! Wiring" begin
        # 1. Validation: negative or non-finite eta_h throws ArgumentError
        sim1d = Simulation(
            backend; dim = 1, Nx = 8, Nv = 2,
            x_bounds = (0.0, 2π), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT, FTF = FT, Bx = 0.0, periodic_x = true
        )
        @test_throws ArgumentError compute_ohm_electric_field!(sim1d.fields, sim1d.basis, sim1d.grid.dx_inv; eta_h = -1.0e-4)
        @test_throws ArgumentError compute_ohm_electric_field!(sim1d.fields, sim1d.basis, sim1d.grid.dx_inv; eta_h = NaN)
        @test_throws ArgumentError solve_fields_subcycled!(sim1d.fields, sim1d.basis, sim1d.grid.dx_inv, 0.01; eta_h = -1.0e-4)
        @test_throws ArgumentError compute_faraday_nsub(sim1d.grid, sim1d.fields, sim1d.basis, 0.01; eta_h = -1.0e-4)

        # 2. 1D analytical decay: ∂_t By = -eta_h ∂_x^4 By => |By(t)| / |By(0)| = exp(-eta_h k^4 t)
        #    (n = 0 so Hall/motional terms vanish identically; tests exact sign & k^4 scaling)
        Nx = 16
        L = 2π
        grid1, _, f1, _ = create_dense_grid_1d3v(
            backend; Nx = Nx, Nv = (1, 1, 1),
            x_bounds = (0.0, L), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            FT = FT, FTF = FT, Bx = 0.0, periodic_x = true
        )
        x1 = [grid1.xmin + (ix - 1) * grid1.dx + 0.5 * (basis.ξ[α] + 1) * grid1.dx for α in 1:4, ix in 1:Nx]
        eta_h_1d = 2.0e-3
        T_end = 0.05
        for k in (1, 2)
            fill!(f1.n, 0.0); fill!(f1.ux, 0.0); fill!(f1.uy, 0.0); fill!(f1.uz, 0.0)
            @. f1.By = sin(k * x1 + 0.2)
            @. f1.Bz = 0.7 * cos(k * x1 - 0.3)
            init_By = copy(f1.By)
            init_Bz = copy(f1.Bz)
            solve_fields_subcycled!(
                f1, basis, grid1.dx_inv, T_end;
                n_sub = 40, eta = 0.0, eta_h = eta_h_1d, upwind_fields = false, periodic = true
            )
            expected_factor = exp(-eta_h_1d * (k^4) * T_end)
            @test maximum(abs, f1.By .- expected_factor .* init_By) < 5.0e-4
            @test maximum(abs, f1.Bz .- expected_factor .* init_Bz) < 5.0e-4
        end

        # 3. 2D analytical oblique decay: ∂_t Bz = -eta_h (∂_x^2 + ∂_y^2)^2 Bz
        #    with k = (kx, ky) = (1, 2) => γ = eta_h * (1^2 + 2^2)^2 = 25 * eta_h
        #    (catches missing x or y Laplacian term, wrong sign, or swapped axes)
        res2 = create_dense_grid_2d3v(
            backend; Nx = 12, Ny = 12, Nv = (1, 1, 1),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            periodic_x = true, periodic_y = true, ch = 0.0, cp = 1.0
        )
        g2, f2 = res2.grid, res2.fields
        work2 = create_step_workspace(backend, f2, res2.pool)
        fill!(f2.n, 0.0); fill!(f2.ux, 0.0); fill!(f2.uy, 0.0); fill!(f2.uz, 0.0)
        fill!(f2.Bx, 0.0); fill!(f2.By, 0.0); fill!(f2.psi, 0.0)
        kx, ky = 1.0, 2.0
        for iy in 1:12, ix in 1:12, ay in 1:4, ax in 1:4
            x = (ix - 1) * g2.dx + 0.5 * (basis.ξ[ax] + 1) * g2.dx
            y = (iy - 1) * g2.dy + 0.5 * (basis.ξ[ay] + 1) * g2.dy
            f2.Bz[ax, ay, ix, iy] = sin(kx * x + ky * y + 0.15)
        end
        init_Bz2 = copy(f2.Bz)
        eta_h_2d = 5.0e-4
        solve_fields_subcycled_2d!(
            f2, basis, g2, 0.04;
            n_sub = 40, eta = 0.0, eta_h = eta_h_2d, periodic = true, work = work2
        )
        expected_2d = exp(-eta_h_2d * (kx^2 + ky^2)^2 * 0.04)
        @test maximum(abs, f2.Bz .- expected_2d .* init_Bz2) < 5.0e-3

        # Workspace vs allocating path bitwise agreement
        f2_alloc = deepcopy(res2.fields)
        f2_alloc.Bz .= init_Bz2
        solve_fields_subcycled_2d!(
            f2_alloc, basis, g2, 0.04;
            n_sub = 40, eta = 0.0, eta_h = eta_h_2d, periodic = true, work = nothing
        )
        @test f2.Bz == f2_alloc.Bz
        @test f2.Ex == f2_alloc.Ex
        @test f2.Ey == f2_alloc.Ey

        # 4. Auto subcycling accounts for eta_h * k_max^4 and step! wires eta_h end-to-end
        sim2d = Simulation(
            backend; dim = 2, Nx = 6, Ny = 6, Nv = (2, 2, 2),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT, FTF = FT, periodic_x = true, periodic_y = true
        )
        sim2d.fields.n .= 1.0
        sim2d.fields.By .= 1.0
        n_no_h = compute_faraday_nsub(sim2d.grid, sim2d.fields, sim2d.basis, 0.01; eta_h = 0.0)
        n_with_h = compute_faraday_nsub(sim2d.grid, sim2d.fields, sim2d.basis, 0.01; eta_h = 1.0e-2)
        @test n_with_h > n_no_h

        # End-to-end step! with eta_h > 0 and n_sub = :auto
        sim2d.pool.f .= 0.1
        for iy in 1:6, ix in 1:6, ay in 1:4, ax in 1:4
            x = (ix - 1) * sim2d.grid.dx + 0.5 * (basis.ξ[ax] + 1) * sim2d.grid.dx
            y = (iy - 1) * sim2d.grid.dy + 0.5 * (basis.ξ[ay] + 1) * sim2d.grid.dy
            sim2d.fields.Bz[ax, ay, ix, iy] = 0.2 * sin(2x - y)
        end
        step!(sim2d; dt = 0.002, n_sub = :auto, eta_h = 5.0e-4)
        @test all(isfinite, sim2d.fields.Bz)
        @test sim2d.n_subcycles >= 2
    end

    @testset "Scale-Selective DG Upwind Field Dissipation (upwind_fields)" begin
        # 1. Validation: out-of-range upwind_floor or negative upwind_alpha_w throws ArgumentError
        sim1 = Simulation(
            backend; dim = 1, Nx = 8, Nv = 2,
            x_bounds = (0.0, 2π), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT, FTF = FT, Bx = 1.0, periodic_x = true
        )
        @test_throws ArgumentError solve_fields_subcycled!(sim1.fields, sim1.basis, sim1.grid.dx_inv, 0.01; upwind_fields = true, upwind_floor = -0.1)
        @test_throws ArgumentError solve_fields_subcycled!(sim1.fields, sim1.basis, sim1.grid.dx_inv, 0.01; upwind_fields = true, upwind_floor = 1.5)
        @test_throws ArgumentError solve_fields_subcycled!(sim1.fields, sim1.basis, sim1.grid.dx_inv, 0.01; upwind_fields = true, upwind_alpha_w = -0.1)
        @test_throws ArgumentError compute_faraday_nsub(sim1.grid, sim1.fields, sim1.basis, 0.01; upwind_fields = true, upwind_alpha_w = -0.1)

        # 2. Spectral selectivity: strongly damps grid-scale Nyquist mode while preserving resolved k=1 wave
        #    orders of magnitude better than hyper-resistivity (FLEKS Table 3)
        Nx = 16
        L = 2π
        g1, _, f1, _ = create_dense_grid_1d3v(
            backend; Nx = Nx, Nv = (1, 1, 1),
            x_bounds = (0.0, L), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            FT = FT, FTF = FT, Bx = 1.0, periodic_x = true
        )
        f1.n .= 1.0; f1.ux .= 0.0; f1.uy .= 0.0; f1.uz .= 0.0
        en1(f) = sum(basis.w[α] * (f.By[α, ix]^2 + f.Bz[α, ix]^2) for ix in 1:Nx, α in 1:4)

        # Resolved mode k = 1
        for ix in 1:Nx, α in 1:4
            x = (ix - 1) * g1.dx + 0.5 * (basis.ξ[α] + 1) * g1.dx
            f1.By[α, ix] = 0.02 * cos(x)
            f1.Bz[α, ix] = 0.02 * sin(x)
        end
        E0_res = en1(f1)
        solve_fields_subcycled!(f1, basis, g1.dx_inv, 0.25; n_sub = 100, upwind_fields = true, periodic = true)
        gamma_res = -0.5 * log(en1(f1) / E0_res) / 0.25
        @test gamma_res < 1.0e-5

        # Grid-scale Nyquist mode (highest Legendre mode alternating across elements)
        for ix in 1:Nx, α in 1:4
            sgn = isodd(ix) ? 1.0 : -1.0
            f1.By[α, ix] = 0.02 * sgn * basis.modal_hi[α]
            f1.Bz[α, ix] = 0.02 * (-sgn) * basis.modal_hi[α]
        end
        E0_nyq = en1(f1)
        solve_fields_subcycled!(f1, basis, g1.dx_inv, 0.05; n_sub = 50, upwind_fields = true, periodic = true)
        gamma_nyq = -0.5 * log(en1(f1) / E0_nyq) / 0.05
        @test gamma_nyq > 3.0
        @test gamma_nyq / max(gamma_res, 1.0e-12) > 1.0e5

        # 3. 2D conservation (∫ B_1 dV = const), energy dissipation, static B_0 preservation, & CPU/KA parity
        res2 = create_dense_grid_2d3v(
            backend; Nx = 6, Ny = 6, Nv = (1, 1, 1),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            periodic_x = true, periodic_y = true, ch = 0.0, cp = 1.0
        )
        g2, f2 = res2.grid, res2.fields
        work2 = create_step_workspace(backend, f2, res2.pool)
        f2.n .= 1.0; f2.ux .= 0.0; f2.uy .= 0.0; f2.uz .= 0.0

        # Static non-uniform B0 with B1 = 0 must remain strictly zero (no background diffusion)
        B0x = zeros(FT, 4, 4, 6, 6)
        B0y = zeros(FT, 4, 4, 6, 6)
        B0z = zeros(FT, 4, 4, 6, 6)
        for iy in 1:6, ix in 1:6, ay in 1:4, ax in 1:4
            x = (ix - 1) * g2.dx + 0.5 * (basis.ξ[ax] + 1) * g2.dx
            y = (iy - 1) * g2.dy + 0.5 * (basis.ξ[ay] + 1) * g2.dy
            B0x[ax, ay, ix, iy] = 0.5 * cos(x) * sin(y)
            B0y[ax, ay, ix, iy] = 1.0 + 0.3 * sin(2x)
        end
        fill!(f2.Bx, 0.0); fill!(f2.By, 0.0); fill!(f2.Bz, 0.0); fill!(f2.psi, 0.0)
        solve_fields_subcycled_2d!(
            f2, basis, g2, 0.02;
            n_sub = 10, upwind_fields = true, B0x = B0x, B0y = B0y, B0z = B0z,
            periodic = true, work = work2
        )
        @test maximum(abs, f2.Bx) == 0.0
        @test maximum(abs, f2.By) == 0.0
        @test maximum(abs, f2.Bz) == 0.0

        # Non-uniform discontinuous B1: exact integral conservation, strict energy dissipation, bitwise host == KA
        for iy in 1:6, ix in 1:6, ay in 1:4, ax in 1:4
            f2.Bx[ax, ay, ix, iy] = 0.1 * (isodd(iy) ? 1.0 : -1.0) * basis.modal_hi[ay] + 0.2
            f2.By[ax, ay, ix, iy] = 0.15 * (isodd(ix) ? 1.0 : -1.0) * basis.modal_hi[ax] - 0.1
            f2.Bz[ax, ay, ix, iy] = 0.12 * basis.modal_hi[ax] * basis.modal_hi[ay] + 0.05
        end
        int2(A) = sum(basis.w[ax] * basis.w[ay] * A[ax, ay, ix, iy] for iy in 1:6, ix in 1:6, ay in 1:4, ax in 1:4)
        fluct2(f) = sum(
            basis.w[ax] * basis.w[ay] * (
                (f.Bx[ax, ay, ix, iy] - 0.2)^2 + (f.By[ax, ay, ix, iy] + 0.1)^2 + (f.Bz[ax, ay, ix, iy] - 0.05)^2
            ) for iy in 1:6, ix in 1:6, ay in 1:4, ax in 1:4
        )
        I_bx0, I_by0, I_bz0 = int2(f2.Bx), int2(f2.By), int2(f2.Bz)
        E2_0 = fluct2(f2)

        f2_ka = deepcopy(f2)
        solve_fields_subcycled_2d!(f2, basis, g2, 0.05; n_sub = 20, upwind_fields = true, periodic = true, work = work2)
        @test isapprox(int2(f2.Bx), I_bx0; atol = 1.0e-12)
        @test isapprox(int2(f2.By), I_by0; atol = 1.0e-12)
        @test isapprox(int2(f2.Bz), I_bz0; atol = 1.0e-12)
        @test fluct2(f2) < 0.9 * E2_0

        # Host vs KernelAbstractions device kernel parity (bitwise)
        LingXiaoDG.KernelsVlasovCPU._FORCE_KA_CPU[] = true
        try
            solve_fields_subcycled_2d!(f2_ka, basis, g2, 0.05; n_sub = 20, upwind_fields = true, periodic = true, work = nothing)
        finally
            LingXiaoDG.KernelsVlasovCPU._FORCE_KA_CPU[] = false
        end
        @test isapprox(f2.Bx, f2_ka.Bx; rtol = 1.0e-13, atol = 1.0e-14)
        @test isapprox(f2.By, f2_ka.By; rtol = 1.0e-13, atol = 1.0e-14)
        @test isapprox(f2.Bz, f2_ka.Bz; rtol = 1.0e-13, atol = 1.0e-14)

        # 4. Hyperbolic O(1/Δx) subcycling advantage over O(1/Δx^4) hyper-resistivity on fine grids
        g_fine, _, f_fine, _ = create_dense_grid_1d3v(
            backend; Nx = 128, Nv = (1, 1, 1),
            x_bounds = (0.0, 2π), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            FT = FT, FTF = FT, Bx = 1.0, periodic_x = true
        )
        f_fine.n .= 1.0; f_fine.By .= 1.0
        n_hyp_fine = compute_faraday_nsub(g_fine, f_fine, basis, 0.01; eta_h = 5.0e-4)
        n_upw_fine = compute_faraday_nsub(g_fine, f_fine, basis, 0.01; upwind_fields = true)
        @test n_upw_fine * 10 < n_hyp_fine

        # 5. End-to-end Simulation + step! with upwind_fields = true in 2D and 3D (0 B host allocs)
        sim2 = Simulation(
            backend; dim = 2, Nx = 4, Ny = 4, Nv = (2, 2, 2),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT, FTF = FT, periodic_x = true, periodic_y = true
        )
        sim2.pool.f .= 0.1; sim2.fields.By .= 1.0
        step!(sim2; dt = 1.0e-3, n_sub = :auto, upwind_fields = true)
        step!(sim2; dt = 1.0e-3, n_sub = 4, upwind_fields = true)
        step!(sim2; dt = 1.0e-3, n_sub = 4, upwind_fields = true)
        @test (@allocated step!(sim2; dt = 1.0e-3, n_sub = 4, upwind_fields = true)) == 0
        @test all(isfinite, sim2.fields.By)

        sim3 = Simulation(
            backend; dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT, FTF = FT, periodic_x = true, periodic_y = true, periodic_z = true
        )
        sim3.pool.f .= 0.1; sim3.fields.By .= 1.0
        step!(sim3; dt = 1.0e-3, n_sub = :auto, upwind_fields = true)
        @test all(isfinite, sim3.fields.By)
    end
end
