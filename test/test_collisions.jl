using Test
using KernelAbstractions
using StaticArrays
using LinearAlgebra
using VlasovDG
using VlasovDG.Collisions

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

    @testset "2D3V & 3D3V Dougherty Collisions Conservation" begin
        # 2D3V
        grid2d, pool2d, fields2d, mgr2d = create_dense_grid_2d3v(
            backend;
            Nx = 2,
            Ny = 2,
            Nv = (3, 3, 3),
            x_bounds = (0.0, 1.0),
            y_bounds = (0.0, 1.0),
            v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            FT = FT,
            FTF = FT
        )
        pool2d.f .= 0.05
        # Add a perturbation
        coords2d = Array(pool2d.block_coords)
        for b in 1:mgr2d.n_active
            if coords2d[3, b] == 1
                pool2d.f[:, :, :, :, :, b] .+= 0.02
            end
        end

        rhs2d = similar(pool2d.f)
        op = DoughertyCollisionOperator(nu = 0.5, conservative = true)
        compute_dougherty_collisions!(rhs2d, pool2d, basis, grid2d, mgr2d; op = op)

        w = basis.w
        vol2d = (grid2d.dv[1] * grid2d.dv[2] * grid2d.dv[3]) * 0.125
        dxy = (grid2d.dx * 0.5) * (grid2d.dy * 0.5)

        mass2d_leak = 0.0
        for b in 1:mgr2d.n_active
            for αy in 1:4, αx in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                wt = w[β] * w[γ] * w[δ] * w[αx] * w[αy] * vol2d * dxy
                mass2d_leak += wt * rhs2d[β, γ, δ, αx, αy, b]
            end
        end
        @test abs(mass2d_leak) < 1.0e-13

        # 3D3V
        grid3d, pool3d, fields3d, mgr3d = create_dense_grid_3d3v(
            backend;
            Nx = 1,
            Ny = 1,
            Nz = 1,
            Nv = (3, 3, 3),
            x_bounds = (0.0, 1.0),
            y_bounds = (0.0, 1.0),
            z_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT
        )
        pool3d.f .= 0.03
        rhs3d = similar(pool3d.f)
        compute_dougherty_collisions!(rhs3d, pool3d, basis, grid3d, mgr3d; op = op)

        vol3d = (grid3d.dv[1] * grid3d.dv[2] * grid3d.dv[3]) * 0.125
        dxyz = (grid3d.dx * 0.5) * (grid3d.dy * 0.5) * (grid3d.dz * 0.5)

        mass3d_leak = 0.0
        for b in 1:mgr3d.n_active
            for αz in 1:4, αy in 1:4, αx in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                wt = w[β] * w[γ] * w[δ] * w[αx] * w[αy] * w[αz] * vol3d * dxyz
                mass3d_leak += wt * rhs3d[β, γ, δ, αx, αy, αz, b]
            end
        end
        @test abs(mass3d_leak) < 5.0e-13
    end

    @testset "Strang Splitting (Vlasov-Hybrid + Dougherty Collisions)" begin
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 4,
            Nv = (4, 4, 4),
            x_bounds = (0.0, 4.0),
            v_bounds = ((-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)),
            FT = FT,
            FTF = FT,
            Bx = 1.0
        )
        fields.By .= 0.1
        fields.Bz .= 0.05
        pool.f .= 0.02
        compute_moments!(fields, pool, basis, grid, mgr.n_active)

        op = DoughertyCollisionOperator(nu = 0.1, conservative = true)
        dt = 0.02

        # Step with Strang splitting
        strang_collision_step_1d!(pool, fields, basis, grid, mgr, dt; op = op)

        @test all(isfinite, pool.f)
        @test all(isfinite, fields.By)
        @test all(isfinite, fields.n)
        @test minimum(pool.f) >= 0.0
    end
end
