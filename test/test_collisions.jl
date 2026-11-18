using Test
using KernelAbstractions
using StaticArrays
using LinearAlgebra
using LingXiaoDG
using LingXiaoDG.Collisions

@testset "Milestone 25: Conservative Kinetic Collision Operators" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    @testset "1D3V Dougherty Conservation & Maxwellian Null-Space" begin
        Nx = 2
        Nv = (4, 4, 4)
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = Nx,
            Nv = Nv,
            x_bounds = (0.0, 2.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            FT = FT,
            FTF = FT,
            Bx = 1.0
        )

        # 1. Test Maxwellian equilibrium (C_D[f_M] ≈ 0)
        n0 = 1.0
        u0 = (0.0, 0.0, 0.0)
        vth = 1.0
        vth2 = vth^2
        norm_M = n0 / ((2π * vth2)^1.5)

        coords = Array(pool.block_coords)
        ξ = basis.ξ
        for b in 1:mgr.n_active
            ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)
                dist2 = (vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2
                pool.f[β, γ, δ, α, b] = norm_M * exp(-dist2 / (2 * vth2))
            end
        end

        rhs = similar(pool.f)
        op = DoughertyCollisionOperator(nu = 1.0, conservative = true)
        compute_dougherty_collisions!(rhs, pool, basis, grid, mgr; op = op)

        # RHS on exact Maxwellian should vanish within discretization tolerance
        @test maximum(abs, rhs) < 0.05

        # 2. Test Non-Equilibrium Anisotropic Distribution (Exact Invariant Conservation)
        Tx_init, Ty_init, Tz_init = 0.25, 0.8, 0.8
        norm_aniso = n0 / sqrt((2π)^3 * Tx_init * Ty_init * Tz_init)
        for b in 1:mgr.n_active
            ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)
                pool.f[β, γ, δ, α, b] = norm_aniso * exp(-vx^2 / (2Tx_init) - vy^2 / (2Ty_init) - vz^2 / (2Tz_init))
            end
        end

        compute_dougherty_collisions!(rhs, pool, basis, grid, mgr; op = op)

        # Audit exact discrete conservation across all spatial elements
        w = basis.w
        vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
        dx_half = grid.dx * 0.5

        delta_mass = 0.0
        delta_Px = 0.0
        delta_Py = 0.0
        delta_Pz = 0.0
        delta_Ekin = 0.0

        for b in 1:mgr.n_active
            ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)
                v2 = vx^2 + vy^2 + vz^2

                wt = w[β] * w[γ] * w[δ] * w[α] * vol_factor * dx_half
                r_val = rhs[β, γ, δ, α, b]

                delta_mass += wt * r_val
                delta_Px += wt * r_val * vx
                delta_Py += wt * r_val * vy
                delta_Pz += wt * r_val * vz
                delta_Ekin += 0.5 * wt * r_val * v2
            end
        end

        @test abs(delta_mass) < 1.0e-13
        @test abs(delta_Px) < 1.0e-13
        @test abs(delta_Py) < 1.0e-13
        @test abs(delta_Pz) < 1.0e-13
        @test abs(delta_Ekin) < 1.0e-13
    end

    @testset "Bi-Maxwellian Relaxation & H-Theorem Monotonicity" begin
        Nx = 1
        Nv = (4, 4, 4)
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = Nx,
            Nv = Nv,
            x_bounds = (0.0, 1.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            FT = FT,
            FTF = FT,
            Bx = 1.0
        )

        coords = Array(pool.block_coords)
        ξ = basis.ξ
        Tx_init, Ty_init, Tz_init = 0.25, 0.75, 0.75
        norm_c = 1.0 / sqrt((2π)^3 * Tx_init * Ty_init * Tz_init)

        for b in 1:mgr.n_active
            ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)
                pool.f[β, γ, δ, α, b] = norm_c * exp(-vx^2 / (2Tx_init) - vy^2 / (2Ty_init) - vz^2 / (2Tz_init))
            end
        end

        f_start = copy(pool.f)
        init_temps = measure_temperature_relaxation(pool, basis, grid, mgr)
        init_aniso = abs(init_temps.Tx - init_temps.T_iso)

        op = DoughertyCollisionOperator(nu = 1.0, conservative = true)
        dt = 0.01
        n_steps = 10

        for _ in 1:n_steps
            dougherty_collision_step!(pool, basis, grid, mgr, dt; op = op)
        end

        final_temps = measure_temperature_relaxation(pool, basis, grid, mgr)
        final_aniso = abs(final_temps.Tx - final_temps.T_iso)

        # Temperature anisotropy should decrease monotonically towards 0
        @test final_aniso < init_aniso
        # Isotropic temperature should be conserved
        @test isapprox(final_temps.T_iso, init_temps.T_iso, rtol = 1.0e-12)

        # H-theorem audit: entropy should increase
        h_audit = verify_h_theorem(f_start, pool.f, basis, grid, mgr)
        @test h_audit.is_monotonic
        @test h_audit.delta_S > 0.0
    end

    @testset "2D3V & 3D3V Dougherty Collisions Conservation & SIPG Penalties" begin
        w = basis.w
        ξ = basis.ξ

        # 2D3V with non-uniform drifting anisotropic Maxwellian and asymmetric block jumps
        grid2d, pool2d, _, mgr2d = create_dense_grid_2d3v(
            backend;
            Nx = 2, Ny = 2, Nv = (3, 3, 3),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            FT = FT, FTF = FT
        )
        coords2d = Array(pool2d.block_coords)
        ux0, uy0, uz0 = 0.25, -0.2, 0.15
        Tx0, Ty0, Tz0 = 0.25, 0.7, 0.5
        norm2d = 1.0 / sqrt((2π)^3 * Tx0 * Ty0 * Tz0)
        for b in 1:mgr2d.n_active
            ix, iy = coords2d[1, b], coords2d[2, b]
            ivx, ivy, ivz = coords2d[3, b], coords2d[4, b], coords2d[5, b]
            block_mod = 1.0 + 0.08 * ivx - 0.05 * ivy + 0.03 * ivz + 0.04 * ix - 0.03 * iy
            for αy in 1:4, αx in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid2d.vmin[1] + grid2d.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid2d.vmin[2] + grid2d.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid2d.vmin[3] + grid2d.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)
                M = norm2d * exp(
                    -((vx - ux0)^2 / (2 * Tx0) + (vy - uy0)^2 / (2 * Ty0) + (vz - uz0)^2 / (2 * Tz0))
                )
                pool2d.f[β, γ, δ, αx, αy, b] = block_mod * M
            end
        end

        rhs2d = similar(pool2d.f)
        op = DoughertyCollisionOperator(nu = 0.5, conservative = true)
        compute_dougherty_collisions!(rhs2d, pool2d, basis, grid2d, mgr2d; op = op)
        @test maximum(abs, rhs2d) > 0.05

        vol2d = (grid2d.dv[1] * grid2d.dv[2] * grid2d.dv[3]) * 0.125
        dxy = (grid2d.dx * 0.5) * (grid2d.dy * 0.5)
        dm2 = 0.0; dpx2 = 0.0; dpy2 = 0.0; dpz2 = 0.0; de2 = 0.0
        for b in 1:mgr2d.n_active
            ivx, ivy, ivz = coords2d[3, b], coords2d[4, b], coords2d[5, b]
            for αy in 1:4, αx in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid2d.vmin[1] + grid2d.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid2d.vmin[2] + grid2d.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid2d.vmin[3] + grid2d.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)
                wt = w[β] * w[γ] * w[δ] * w[αx] * w[αy] * vol2d * dxy
                r_val = rhs2d[β, γ, δ, αx, αy, b]
                dm2 += wt * r_val
                dpx2 += wt * r_val * vx
                dpy2 += wt * r_val * vy
                dpz2 += wt * r_val * vz
                de2 += 0.5 * wt * r_val * (vx^2 + vy^2 + vz^2)
            end
        end
        @test abs(dm2) < 1.0e-12
        @test abs(dpx2) < 1.0e-12
        @test abs(dpy2) < 1.0e-12
        @test abs(dpz2) < 1.0e-12
        @test abs(de2) < 1.0e-12

        # 3D3V with drifting anisotropic distribution and asymmetric inter-block jumps
        grid3d, pool3d, _, mgr3d = create_dense_grid_3d3v(
            backend;
            Nx = 1, Ny = 1, Nz = 1, Nv = (3, 3, 3),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            FT = FT, FTF = FT
        )
        coords3d = Array(pool3d.block_coords)
        for b in 1:mgr3d.n_active
            ivx, ivy, ivz = coords3d[4, b], coords3d[5, b], coords3d[6, b]
            block_mod = 1.0 + 0.08 * ivx - 0.05 * ivy + 0.03 * ivz
            for αz in 1:4, αy in 1:4, αx in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid3d.vmin[1] + grid3d.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid3d.vmin[2] + grid3d.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid3d.vmin[3] + grid3d.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)
                M = norm2d * exp(
                    -((vx - ux0)^2 / (2 * Tx0) + (vy - uy0)^2 / (2 * Ty0) + (vz - uz0)^2 / (2 * Tz0))
                )
                pool3d.f[β, γ, δ, αx, αy, αz, b] = block_mod * M
            end
        end

        rhs3d = similar(pool3d.f)
        compute_dougherty_collisions!(rhs3d, pool3d, basis, grid3d, mgr3d; op = op)
        @test maximum(abs, rhs3d) > 0.05

        vol3d = (grid3d.dv[1] * grid3d.dv[2] * grid3d.dv[3]) * 0.125
        dxyz = (grid3d.dx * 0.5) * (grid3d.dy * 0.5) * (grid3d.dz * 0.5)
        dm3 = 0.0; dpx3 = 0.0; dpy3 = 0.0; dpz3 = 0.0; de3 = 0.0
        for b in 1:mgr3d.n_active
            ivx, ivy, ivz = coords3d[4, b], coords3d[5, b], coords3d[6, b]
            for αz in 1:4, αy in 1:4, αx in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid3d.vmin[1] + grid3d.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid3d.vmin[2] + grid3d.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid3d.vmin[3] + grid3d.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)
                wt = w[β] * w[γ] * w[δ] * w[αx] * w[αy] * w[αz] * vol3d * dxyz
                r_val = rhs3d[β, γ, δ, αx, αy, αz, b]
                dm3 += wt * r_val
                dpx3 += wt * r_val * vx
                dpy3 += wt * r_val * vy
                dpz3 += wt * r_val * vz
                de3 += 0.5 * wt * r_val * (vx^2 + vy^2 + vz^2)
            end
        end
        @test abs(dm3) < 1.0e-12
        @test abs(dpx3) < 1.0e-12
        @test abs(dpy3) < 1.0e-12
        @test abs(dpz3) < 1.0e-12
        @test abs(de3) < 1.0e-12

        # Direct 3D3V SIPG velocity-face penalty & neighbor check on interior block (2, 2, 2)
        b_center = findfirst(b -> coords3d[4, b] == 2 && coords3d[5, b] == 2 && coords3d[6, b] == 2, 1:mgr3d.n_active)
        @test b_center !== nothing
        op_s0 = DoughertyCollisionOperator(nu = 1.0, sigma = 0.0, conservative = false)
        op_s8 = DoughertyCollisionOperator(nu = 1.0, sigma = 8.0, conservative = false)
        rhs_s0 = similar(pool3d.f); rhs_s8 = similar(pool3d.f)
        compute_dougherty_collisions!(rhs_s0, pool3d, basis, grid3d, mgr3d; op = op_s0)
        compute_dougherty_collisions!(rhs_s8, pool3d, basis, grid3d, mgr3d; op = op_s8)

        n_c = 0.0; px_c = 0.0; py_c = 0.0; pz_c = 0.0; e2_c = 0.0
        for b in 1:mgr3d.n_active
            ivx, ivy, ivz = coords3d[4, b], coords3d[5, b], coords3d[6, b]
            for δ in 1:4, γ in 1:4, β in 1:4
                vx = grid3d.vmin[1] + grid3d.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid3d.vmin[2] + grid3d.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid3d.vmin[3] + grid3d.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)
                wf = w[β] * w[γ] * w[δ] * vol3d * pool3d.f[β, γ, δ, 1, 1, 1, b]
                n_c += wf; px_c += wf * vx; py_c += wf * vy; pz_c += wf * vz
                e2_c += wf * (vx^2 + vy^2 + vz^2)
            end
        end
        vth2_c = (e2_c / n_c - (px_c^2 + py_c^2 + pz_c^2) / (n_c^2)) / 3.0
        b_px = findfirst(b -> coords3d[4, b] == 3 && coords3d[5, b] == 2 && coords3d[6, b] == 2, 1:mgr3d.n_active)
        b_mx = findfirst(b -> coords3d[4, b] == 1 && coords3d[5, b] == 2 && coords3d[6, b] == 2, 1:mgr3d.n_active)
        b_py = findfirst(b -> coords3d[4, b] == 2 && coords3d[5, b] == 3 && coords3d[6, b] == 2, 1:mgr3d.n_active)
        b_my = findfirst(b -> coords3d[4, b] == 2 && coords3d[5, b] == 1 && coords3d[6, b] == 2, 1:mgr3d.n_active)
        b_pz = findfirst(b -> coords3d[4, b] == 2 && coords3d[5, b] == 2 && coords3d[6, b] == 3, 1:mgr3d.n_active)
        b_mz = findfirst(b -> coords3d[4, b] == 2 && coords3d[5, b] == 2 && coords3d[6, b] == 1, 1:mgr3d.n_active)
        winv = basis.w_inv
        diff_pen = rhs_s8 .- rhs_s0
        @test diff_pen[4, 2, 2, 1, 1, 1, b_center] ≈ (8.0 * grid3d.dv_inv[1] * vth2_c) * (pool3d.f[1, 2, 2, 1, 1, 1, b_px] - pool3d.f[4, 2, 2, 1, 1, 1, b_center]) * winv[4] atol = 1.0e-12
        @test diff_pen[1, 2, 2, 1, 1, 1, b_center] ≈ (8.0 * grid3d.dv_inv[1] * vth2_c) * (pool3d.f[4, 2, 2, 1, 1, 1, b_mx] - pool3d.f[1, 2, 2, 1, 1, 1, b_center]) * winv[1] atol = 1.0e-12
        @test diff_pen[2, 4, 2, 1, 1, 1, b_center] ≈ (8.0 * grid3d.dv_inv[2] * vth2_c) * (pool3d.f[2, 1, 2, 1, 1, 1, b_py] - pool3d.f[2, 4, 2, 1, 1, 1, b_center]) * winv[4] atol = 1.0e-12
        @test diff_pen[2, 1, 2, 1, 1, 1, b_center] ≈ (8.0 * grid3d.dv_inv[2] * vth2_c) * (pool3d.f[2, 4, 2, 1, 1, 1, b_my] - pool3d.f[2, 1, 2, 1, 1, 1, b_center]) * winv[1] atol = 1.0e-12
        @test diff_pen[2, 2, 4, 1, 1, 1, b_center] ≈ (8.0 * grid3d.dv_inv[3] * vth2_c) * (pool3d.f[2, 2, 1, 1, 1, 1, b_pz] - pool3d.f[2, 2, 4, 1, 1, 1, b_center]) * winv[4] atol = 1.0e-12
        @test diff_pen[2, 2, 1, 1, 1, 1, b_center] ≈ (8.0 * grid3d.dv_inv[3] * vth2_c) * (pool3d.f[2, 2, 4, 1, 1, 1, b_mz] - pool3d.f[2, 2, 1, 1, 1, 1, b_center]) * winv[1] atol = 1.0e-12
    end

    @testset "Strang Splitting (Vlasov-Hybrid + Dougherty Collisions)" begin
        function _init_strang_state()
            grid, pool, fields, mgr = create_dense_grid_1d3v(
                backend;
                Nx = 4, Nv = (4, 4, 4),
                x_bounds = (0.0, 2π),
                v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
                FT = FT, FTF = FT, Bx = 1.0, periodic_x = true, periodic_v = true
            )
            coords = Array(pool.block_coords)
            ξ = basis.ξ
            dx = grid.dx
            ux0, uy0, uz0 = 0.15, -0.1, 0.05
            Tx0, Ty0, Tz0 = 0.25, 0.75, 0.75
            norm_a = 1.0 / sqrt((2π)^3 * Tx0 * Ty0 * Tz0)
            for ix in 1:4, α in 1:4
                x = (ix - 1) * dx + (ξ[α] + 1) * 0.5 * dx
                fields.By[α, ix] = 0.15 * sin(x)
                fields.Bz[α, ix] = 0.1 * cos(x)
            end
            for b in 1:mgr.n_active
                ix = coords[1, b]
                ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
                for α in 1:4
                    x = (ix - 1) * dx + (ξ[α] + 1) * 0.5 * dx
                    dens_mod = 1.0 + 0.2 * sin(x + 0.3)
                    for δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)
                        M = norm_a * exp(-((vx - ux0)^2 / (2Tx0) + (vy - uy0)^2 / (2Ty0) + (vz - uz0)^2 / (2Tz0)))
                        pool.f[β, γ, δ, α, b] = dens_mod * M
                    end
                end
            end
            compute_moments!(fields, pool, basis, grid, mgr.n_active)
            return grid, pool, fields, mgr
        end

        grid_c, pool_c, fields_c, mgr_c = _init_strang_state()
        _, pool_nc, fields_nc, mgr_nc = _init_strang_state()
        By_init = copy(fields_c.By)
        mass_init = compute_total_mass(pool_c, basis, grid_c, mgr_c)
        temps_init = measure_temperature_relaxation(pool_c, basis, grid_c, mgr_c)

        op_col = DoughertyCollisionOperator(nu = 1.0, conservative = true)
        op_zero = DoughertyCollisionOperator(nu = 0.0, conservative = true)
        dt = 0.01
        for _ in 1:5
            strang_collision_step_1d!(pool_c, fields_c, basis, grid_c, mgr_c, dt; op = op_col, Te = 0.3, use_limiter = false)
            strang_collision_step_1d!(pool_nc, fields_nc, basis, grid_c, mgr_nc, dt; op = op_zero, Te = 0.3, use_limiter = false)
        end

        mass_final = compute_total_mass(pool_c, basis, grid_c, mgr_c)
        temps_final = measure_temperature_relaxation(pool_c, basis, grid_c, mgr_c)
        @test abs(mass_final - mass_init) / mass_init < 1.0e-11
        @test abs(temps_final.Tx - temps_final.T_iso) < abs(temps_init.Tx - temps_init.T_iso)
        @test maximum(abs, fields_c.By .- By_init) > 1.0e-4
        @test norm(pool_c.f .- pool_nc.f) > 1.0e-3
    end
end
