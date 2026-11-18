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
end
