using Test
using StaticArrays
using KernelAbstractions
using LingXiaoBoltz
using LingXiaoBoltz.CFLAlleviation: boris_rotation_step_3d!

function _check_6d_vlasov_rhs_and_stage(backend, basis)
    Nx, Ny, Nz = 3, 3, 3
    Nv = (3, 3, 3)
    res3d = create_dense_grid_3d3v(
        backend;
        Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
        x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π),
        v_bounds = ((-π, π), (-π, π), (-π, π)),
        periodic_x = true, periodic_y = true, periodic_z = true, periodic_v = true
    )
    pool = res3d.pool
    fields = res3d.fields
    grid = res3d.grid
    mgr = res3d.mgr
    total_blocks = mgr.n_active

    ξ = basis.ξ
    w = basis.w
    coords = Array(pool.block_coords)

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, az in 1:4, ay in 1:4, ax in 1:4
        x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[ax] + 1) * grid.dx
        y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (ξ[ay] + 1) * grid.dy
        z = grid.zmin + (iz - 1) * grid.dz + 0.5 * (ξ[az] + 1) * grid.dz
        fields.Ex[ax, ay, az, ix, iy, iz] = 0.25 * cos(x + 0.2)
        fields.Ey[ax, ay, az, ix, iy, iz] = -0.2 * sin(y - 0.3)
        fields.Ez[ax, ay, az, ix, iy, iz] = 0.22 * cos(z + 0.4)
        fields.Bx[ax, ay, az, ix, iy, iz] = 0.5 + 0.15 * sin(y + z)
        fields.By[ax, ay, az, ix, iy, iz] = -0.35 * cos(x - z)
        fields.Bz[ax, ay, az, ix, iy, iz] = 0.4 * sin(x - y + 0.1)
    end

    for b in 1:total_blocks
        ix, iy, iz = coords[1, b], coords[2, b], coords[3, b]
        ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
        for az in 1:4, ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[ax] + 1) * grid.dx
            y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (ξ[ay] + 1) * grid.dy
            z = grid.zmin + (iz - 1) * grid.dz + 0.5 * (ξ[az] + 1) * grid.dz
            g = 1.0 + 0.2 * sin(x + 0.2) + 0.25 * cos(y - 0.3) + 0.18 * sin(z + 0.5)
            for δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (ivx - 1 + 0.5 * (ξ[β] + 1))
                vy = grid.vmin[2] + grid.dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1))
                vz = grid.vmin[3] + grid.dv[3] * (ivz - 1 + 0.5 * (ξ[δ] + 1))
                px = 1.0 + 0.3 * sin(vx + 0.2)
                py = 1.0 + 0.25 * cos(vy - 0.3)
                pz = 1.0 + 0.2 * sin(vz + 0.4)
                pool.f[β, γ, δ, ax, ay, az, b] = g * px * py * pz
            end
        end
    end

    vlasov_dg_rhs_3d!(pool, fields, basis, grid, total_blocks)
    KernelAbstractions.synchronize(backend)

    num2, den2 = 0.0, 0.0
    wv = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8
    for b in 1:total_blocks
        ix, iy, iz = coords[1, b], coords[2, b], coords[3, b]
        ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
        for az in 1:4, ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[ax] + 1) * grid.dx
            y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (ξ[ay] + 1) * grid.dy
            z = grid.zmin + (iz - 1) * grid.dz + 0.5 * (ξ[az] + 1) * grid.dz
            g = 1.0 + 0.2 * sin(x + 0.2) + 0.25 * cos(y - 0.3) + 0.18 * sin(z + 0.5)
            dg_dx = 0.2 * cos(x + 0.2)
            dg_dy = -0.25 * sin(y - 0.3)
            dg_dz = 0.18 * cos(z + 0.5)
            ex = fields.Ex[ax, ay, az, ix, iy, iz]
            ey = fields.Ey[ax, ay, az, ix, iy, iz]
            ez = fields.Ez[ax, ay, az, ix, iy, iz]
            bx = fields.Bx[ax, ay, az, ix, iy, iz]
            by = fields.By[ax, ay, az, ix, iy, iz]
            bz = fields.Bz[ax, ay, az, ix, iy, iz]
            w_xyz = w[ax] * w[ay] * w[az] * (0.125 * grid.dx * grid.dy * grid.dz)
            for δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (ivx - 1 + 0.5 * (ξ[β] + 1))
                vy = grid.vmin[2] + grid.dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1))
                vz = grid.vmin[3] + grid.dv[3] * (ivz - 1 + 0.5 * (ξ[δ] + 1))
                px = 1.0 + 0.3 * sin(vx + 0.2)
                dp_x = 0.3 * cos(vx + 0.2)
                py = 1.0 + 0.25 * cos(vy - 0.3)
                dp_y = -0.25 * sin(vy - 0.3)
                pz = 1.0 + 0.2 * sin(vz + 0.4)
                dp_z = 0.2 * cos(vz + 0.4)
                acc_x = grid.qm * (ex + vy * bz - vz * by)
                acc_y = grid.qm * (ey + vz * bx - vx * bz)
                acc_z = grid.qm * (ez + vx * by - vy * bx)
                exact = -(vx * dg_dx + vy * dg_dy + vz * dg_dz) * (px * py * pz) -
                    g * (acc_x * dp_x * py * pz + acc_y * px * dp_y * pz + acc_z * px * py * dp_z)
                wt = w[β] * w[γ] * w[δ] * wv * w_xyz
                num2 += wt * (pool.rhs[β, γ, δ, ax, ay, az, b] - exact)^2
                den2 += wt * exact^2
            end
        end
    end

    copyto!(pool.f0, pool.f)
    f_base = 0.6 .* pool.f .+ 0.05
    dest = similar(pool.f)
    c_base, c_src, c_dt = 0.4, 0.6, 1.0e-3
    vlasov_dg_stage_update_3d!(
        dest, pool.f0, f_base, c_base, c_src, c_dt,
        pool, fields, basis, grid, total_blocks
    )
    rhs_from_stage = (dest .- (c_base .* f_base .+ c_src .* pool.f0)) ./ c_dt
    return sqrt(num2 / den2), maximum(abs, rhs_from_stage .- pool.rhs)
end

@testset "Full 3D3V Phase-Space Architecture (6D Kinetic DG)" begin
    backend = CPU()
    basis = gll_basis4(Float64)

    @testset "3D3V Grid Creation & Neighbor Table" begin
        Nx, Ny, Nz = 2, 2, 2
        Nv = (4, 4, 4)
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
            x_bounds = (-1.0, 1.0), y_bounds = (-2.0, 2.0), z_bounds = (-3.0, 3.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            periodic_x = true, periodic_y = true, periodic_z = true
        )
        grid = res3d.grid
        fields = res3d.fields
        pool = res3d.pool
        mgr = res3d.mgr

        @test grid.dx ≈ 1.0
        @test grid.dy ≈ 2.0
        @test grid.dz ≈ 3.0
        @test grid.dx_inv ≈ 1.0
        @test grid.dy_inv ≈ 0.5
        @test grid.dz_inv ≈ 1.0 / 3.0

        # Field dimensions (4, 4, 4, Nx, Ny, Nz)
        @test size(fields.Bx) == (4, 4, 4, Nx, Ny, Nz)
        @test size(fields.n) == (4, 4, 4, Nx, Ny, Nz)

        # Pool dimensions (4, 4, 4, 4, 4, 4, total_blocks)
        total_blocks = Nx * Ny * Nz * 4 * 4 * 4
        @test mgr.n_active == total_blocks
        @test size(pool.f) == (4, 4, 4, 4, 4, 4, total_blocks)
        @test size(pool.neighbors) == (12, total_blocks)
        @test size(pool.block_coords) == (6, total_blocks)

        # Periodic wrapping checks in 12-neighbor table
        # Block 1: ix=1, iy=1, iz=1, ivx=1, ivy=1, ivz=1
        # +x neighbor (face 1): ix=2
        @test pool.neighbors[1, 1] > 0
        # -x neighbor (face 2): periodic wrap to ix=Nx=2
        @test pool.neighbors[2, 1] > 0
        # +z neighbor (face 5): iz=2
        @test pool.neighbors[5, 1] > 0
        # -z neighbor (face 6): periodic wrap to iz=Nz=2
        @test pool.neighbors[6, 1] > 0
    end

    @testset "3D SBP-SAT Spatial Derivatives & GLM Divergence Cleaning" begin
        Nx, Ny, Nz = 4, 4, 4
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz,
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π)
        )
        grid = res3d.grid
        fields = res3d.fields
        ξ = basis.ξ

        # Test function u(x, y, z) = sin(x) * cos(y) * sin(z)
        u = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        du_dx = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        du_dy = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        du_dz = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)

        dx = grid.dx
        dy = grid.dy
        dz = grid.dz

        for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, az in 1:4, ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
            y = grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
            z = grid.zmin + (iz - 1) * dz + 0.5 * (ξ[az] + 1.0) * dz
            u[ax, ay, az, ix, iy, iz] = sin(x) * cos(y) * sin(z)
        end

        spatial_derivative_gll_3d_x!(du_dx, u, basis, grid.dx_inv; periodic = true)
        spatial_derivative_gll_3d_y!(du_dy, u, basis, grid.dy_inv; periodic = true)
        spatial_derivative_gll_3d_z!(du_dz, u, basis, grid.dz_inv; periodic = true)

        # Check interior nodes (avoid high-frequency boundary traces in 4th-order GLL)
        err_x = 0.0
        err_y = 0.0
        err_z = 0.0
        for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, az in 2:3, ay in 2:3, ax in 2:3
            x = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
            y = grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
            z = grid.zmin + (iz - 1) * dz + 0.5 * (ξ[az] + 1.0) * dz

            exact_dx = cos(x) * cos(y) * sin(z)
            exact_dy = -sin(x) * sin(y) * sin(z)
            exact_dz = sin(x) * cos(y) * cos(z)

            err_x = max(err_x, abs(du_dx[ax, ay, az, ix, iy, iz] - exact_dx))
            err_y = max(err_y, abs(du_dy[ax, ay, az, ix, iy, iz] - exact_dy))
            err_z = max(err_z, abs(du_dz[ax, ay, az, ix, iy, iz] - exact_dz))
        end

        @test err_x < 0.05
        @test err_y < 0.05
        @test err_z < 0.05

        # 3D Ohm's law (all terms) and Faraday-GLM RHS against analytical formulas
        Nx_f, Ny_f, Nz_f = 6, 6, 6
        res_f = create_dense_grid_3d3v(
            backend;
            Nx = Nx_f, Ny = Ny_f, Nz = Nz_f, Nv = (1, 1, 1),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π),
            ch = 1.1, cp = 0.7
        )
        gf = res_f.grid
        ff = res_f.fields
        Te = 0.35
        eta = 0.06
        ex_Ex = zeros(Float64, 4, 4, 4, Nx_f, Ny_f, Nz_f)
        ex_Ey = similar(ex_Ex)
        ex_Ez = similar(ex_Ex)
        for iz in 1:Nz_f, iy in 1:Ny_f, ix in 1:Nx_f, az in 1:4, ay in 1:4, ax in 1:4
            x = (ix - 1) * gf.dx + 0.5 * (ξ[ax] + 1) * gf.dx
            y = (iy - 1) * gf.dy + 0.5 * (ξ[ay] + 1) * gf.dy
            z = (iz - 1) * gf.dz + 0.5 * (ξ[az] + 1) * gf.dz
            n = 1.5 + 0.2 * sin(x + 0.2) + 0.15 * cos(y - 0.1) + 0.1 * sin(z + 0.4)
            dn_dx = 0.2 * cos(x + 0.2)
            dn_dy = -0.15 * sin(y - 0.1)
            dn_dz = 0.1 * cos(z + 0.4)
            ux = 0.3 * sin(x + 0.1)
            uy = -0.2 * cos(y - 0.3)
            uz = 0.25 * sin(z - 0.2)
            bx = 0.7 + 0.25 * cos(y - z + 0.2)
            by = -0.4 + 0.2 * sin(x + z - 0.1)
            bz = 0.5 + 0.3 * cos(x - y + 0.3)
            dBx_dy = -0.25 * sin(y - z + 0.2); dBx_dz = 0.25 * sin(y - z + 0.2)
            dBy_dx = 0.2 * cos(x + z - 0.1); dBy_dz = 0.2 * cos(x + z - 0.1)
            dBz_dx = -0.3 * sin(x - y + 0.3); dBz_dy = 0.3 * sin(x - y + 0.3)
            ff.n[ax, ay, az, ix, iy, iz] = n
            ff.ux[ax, ay, az, ix, iy, iz] = ux
            ff.uy[ax, ay, az, ix, iy, iz] = uy
            ff.uz[ax, ay, az, ix, iy, iz] = uz
            ff.Bx[ax, ay, az, ix, iy, iz] = bx
            ff.By[ax, ay, az, ix, iy, iz] = by
            ff.Bz[ax, ay, az, ix, iy, iz] = bz
            jx = dBz_dy - dBy_dz
            jy = dBx_dz - dBz_dx
            jz = dBy_dx - dBx_dy
            ex_Ex[ax, ay, az, ix, iy, iz] = -(uy * bz - uz * by) + (jy * bz - jz * by) / n - Te * dn_dx / n + eta * jx
            ex_Ey[ax, ay, az, ix, iy, iz] = -(uz * bx - ux * bz) + (jz * bx - jx * bz) / n - Te * dn_dy / n + eta * jy
            ex_Ez[ax, ay, az, ix, iy, iz] = -(ux * by - uy * bx) + (jx * by - jy * bx) / n - Te * dn_dz / n + eta * jz
        end
        compute_ohm_electric_field_3d!(
            ff, basis, gf.dx_inv, gf.dy_inv, gf.dz_inv;
            Te = Te, eta = eta, n_floor = 1.0e-8, periodic = true
        )
        @test maximum(abs, ff.Ex .- ex_Ex) < 0.02
        @test maximum(abs, ff.Ey .- ex_Ey) < 0.02
        @test maximum(abs, ff.Ez .- ex_Ez) < 0.02

        ex_dBx = similar(ex_Ex); ex_dBy = similar(ex_Ex); ex_dBz = similar(ex_Ex); ex_dpsi = similar(ex_Ex)
        ch2 = gf.ch^2
        damp = ch2 / (gf.cp^2 + 1.0e-12)
        for iz in 1:Nz_f, iy in 1:Ny_f, ix in 1:Nx_f, az in 1:4, ay in 1:4, ax in 1:4
            x = (ix - 1) * gf.dx + 0.5 * (ξ[ax] + 1) * gf.dx
            y = (iy - 1) * gf.dy + 0.5 * (ξ[ay] + 1) * gf.dy
            z = (iz - 1) * gf.dz + 0.5 * (ξ[az] + 1) * gf.dz
            ff.Ex[ax, ay, az, ix, iy, iz] = 0.3 * sin(y + 0.2) * cos(z - 0.1)
            ff.Ey[ax, ay, az, ix, iy, iz] = -0.25 * cos(x - 0.3) * sin(z + 0.2)
            ff.Ez[ax, ay, az, ix, iy, iz] = 0.35 * sin(x - y + 0.4)
            ff.Bx[ax, ay, az, ix, iy, iz] = 0.3 * sin(x + 0.1)
            ff.By[ax, ay, az, ix, iy, iz] = -0.2 * cos(y - 0.2)
            ff.Bz[ax, ay, az, ix, iy, iz] = 0.25 * sin(z + 0.3)
            psi = 0.15 * cos(x + y - z)
            ff.psi[ax, ay, az, ix, iy, iz] = psi
            dEx_dy = 0.3 * cos(y + 0.2) * cos(z - 0.1); dEx_dz = -0.3 * sin(y + 0.2) * sin(z - 0.1)
            dEy_dx = 0.25 * sin(x - 0.3) * sin(z + 0.2); dEy_dz = -0.25 * cos(x - 0.3) * cos(z + 0.2)
            dEz_dx = 0.35 * cos(x - y + 0.4); dEz_dy = -0.35 * cos(x - y + 0.4)
            dpsi_dx = -0.15 * sin(x + y - z); dpsi_dy = -0.15 * sin(x + y - z); dpsi_dz = 0.15 * sin(x + y - z)
            dBx_dx = 0.3 * cos(x + 0.1); dBy_dy = 0.2 * sin(y - 0.2); dBz_dz = 0.25 * cos(z + 0.3)
            ex_dBx[ax, ay, az, ix, iy, iz] = -(dEz_dy - dEy_dz) - dpsi_dx
            ex_dBy[ax, ay, az, ix, iy, iz] = -(dEx_dz - dEz_dx) - dpsi_dy
            ex_dBz[ax, ay, az, ix, iy, iz] = -(dEy_dx - dEx_dy) - dpsi_dz
            ex_dpsi[ax, ay, az, ix, iy, iz] = -ch2 * (dBx_dx + dBy_dy + dBz_dz) - damp * psi
        end
        dBx3 = similar(ff.Bx); dBy3 = similar(ff.By); dBz3 = similar(ff.Bz); dpsi3 = similar(ff.psi)
        faraday_glm_rhs_3d!(dBx3, dBy3, dBz3, dpsi3, ff, basis, gf; periodic = true)
        @test maximum(abs, dBx3 .- ex_dBx) < 0.02
        @test maximum(abs, dBy3 .- ex_dBy) < 0.02
        @test maximum(abs, dBz3 .- ex_dBz) < 0.02
        @test maximum(abs, dpsi3 .- ex_dpsi) < 0.02
    end

    @testset "3D3V Moment Reductions" begin
        Nx, Ny, Nz = 2, 2, 2
        Nv = (4, 4, 4)
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
        )
        grid = res3d.grid
        pool = res3d.pool
        fields = res3d.fields
        mgr = res3d.mgr
        total_blocks = mgr.n_active

        # Initialize with Maxwellian: n0 = 1.0, u0 = (0.5, -0.3, 0.2), vth = 1.0
        n0 = 1.0
        u0 = SVector(0.5, -0.3, 0.2)
        vth2 = 2.0 * 1.0^2
        norm_c = n0 / ((2π * 1.0^2)^1.5)
        ξ = basis.ξ

        for b in 1:total_blocks
            ivx = pool.block_coords[4, b]
            ivy = pool.block_coords[5, b]
            ivz = pool.block_coords[6, b]

            for az in 1:4, ay in 1:4, ax in 1:4
                for δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))

                    dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                    pool.f[β, γ, δ, ax, ay, az, b] = norm_c * exp(-dist2 / vth2)
                end
            end
        end

        compute_moments_3d!(fields, pool, basis, grid, total_blocks)

        # In interior, density should be very close to 1.0 and velocities close to u0
        @test all(x -> isapprox(x, 1.0, atol = 0.05), fields.n)
        @test all(x -> isapprox(x, 0.5, atol = 0.05), fields.ux)
        @test all(x -> isapprox(x, -0.3, atol = 0.05), fields.uy)
        @test all(x -> isapprox(x, 0.2, atol = 0.05), fields.uz)
    end

    @testset "6D DG-GLL Vlasov RHS & Stage Update" begin
        rel_err, stage_diff = _check_6d_vlasov_rhs_and_stage(backend, basis)
        @test rel_err < 0.06
        @test stage_diff < 1.0e-12
    end

    @testset "3D3V Zhang-Shu Positivity Limiter" begin
        Nx, Ny, Nz = 2, 2, 2
        Nv = (4, 4, 4)
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv
        )
        pool = res3d.pool
        mgr = res3d.mgr
        total_blocks = mgr.n_active

        # Initialize positive distribution, then introduce negative undershoots
        pool.f .= 1.0
        pool.f[1, 1, 1, 1, 1, 1, 1] = -0.5
        pool.f[2, 3, 4, 2, 3, 4, 2] = -0.2

        w = basis.w
        w_all = zeros(Float64, 4, 4, 4, 4, 4, 4)
        for az in 1:4, ay in 1:4, ax in 1:4, vz in 1:4, vy in 1:4, vx in 1:4
            w_all[vx, vy, vz, ax, ay, az] = w[vx] * w[vy] * w[vz] * w[ax] * w[ay] * w[az]
        end

        # Cell 1 initial integral
        mass_before = sum(pool.f[:, :, :, :, :, :, 1] .* w_all)

        zhang_shu_limiter_3d!(pool, basis, total_blocks)

        # Verify positivity
        @test minimum(pool.f) >= 0.0

        # Verify mass conservation
        mass_after = sum(pool.f[:, :, :, :, :, :, 1] .* w_all)
        @test mass_after ≈ mass_before atol = 1.0e-13
    end

    @testset "3D3V Boris Rotational Splitting" begin
        Nx, Ny, Nz = 2, 2, 2
        Nv = (4, 4, 4)
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
        )
        pool = res3d.pool
        fields = res3d.fields
        grid = res3d.grid
        mgr = res3d.mgr
        total_blocks = mgr.n_active

        # Set uniform vertical magnetic field Bz = 1.0, Bx = By = 0
        fields.Bx .= 0.0
        fields.By .= 0.0
        fields.Bz .= 1.0

        # Ion gyro-frequency: qm * Bz = 1.0 * 1.0 = 1.0 rad/s
        # Quarter gyration: dt = π / 2 ≈ 1.5707963
        dt_quarter = π / 2.0

        # Initialize distribution centered at vx = 1.0, vy = 0.0, vz = 0.0
        ξ = basis.ξ
        for b in 1:total_blocks
            ivx = pool.block_coords[4, b]
            ivy = pool.block_coords[5, b]
            ivz = pool.block_coords[6, b]

            for az in 1:4, ay in 1:4, ax in 1:4
                for δ in 1:4, γ in 1:4, β in 1:4
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))

                    dist2 = (vx - 1.0)^2 + (vy - 0.0)^2 + (vz - 0.0)^2
                    pool.f[β, γ, δ, ax, ay, az, b] = exp(-dist2 / 0.5)
                end
            end
        end

        copyto!(pool.f0, pool.f)
        boris_rotation_step_3d!(pool.f, pool.f0, pool, fields, basis, grid, dt_quarter; n_active = total_blocks)

        # After π/2 rotation about z-axis, peak should rotate from (vx=1, vy=0) to (vx=0, vy=-1)
        compute_moments_3d!(fields, pool, basis, grid, total_blocks)
        # Average flow velocity should show vy negative and vx near 0
        @test all(fields.uy .< -0.5)
        @test all(abs.(fields.ux) .< 0.4)
    end

    @testset "3D Rectilinear VTK Export" begin
        Nx, Ny, Nz = 2, 2, 2
        res3d = create_dense_grid_3d3v(
            backend;
            Nx = Nx, Ny = Ny, Nz = Nz,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0)
        )
        fields = res3d.fields
        grid = res3d.grid

        fields.Bx .= 1.2
        fields.Ey .= -0.4
        fields.n .= 2.5

        tmp_file = joinpath(tempdir(), "test_fields_3d")
        vtk_path = write_vtk_fields(tmp_file, grid, basis, fields)
        @test isfile(vtk_path[1])
        @test filesize(vtk_path[1]) > 0
        rm(vtk_path[1], force = true)
    end
end
