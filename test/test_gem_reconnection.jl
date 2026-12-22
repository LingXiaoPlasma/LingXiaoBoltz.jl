using Test
using KernelAbstractions
using StaticArrays
using LingXiaoBoltz

@isdefined(include_example) || include(joinpath(@__DIR__, "test_utils.jl"))
const _ExGEM = include_example("gem_reconnection.jl")
using ._ExGEM: gem_boundary_conditions, setup_gem_reconnection,
    compute_gem_reconnection_diagnostics, run_gem_reconnection

@testset "GEM Magnetic Reconnection Benchmark" begin
    backend = CPU()
    FT = Float64

    @testset "Harris Current Sheet Equilibrium & Perturbation Setup" begin
        Nx, Ny = 8, 8
        P = 3
        sim = setup_gem_reconnection(
            backend = backend,
            P = P,
            Nx = Nx,
            Ny = Ny,
            Nv = (4, 4, 4),
            Lx = 25.6,
            Ly = 12.8,
            B0 = 1.0,
            lambda = 0.5,
            psi0 = 0.1
        )

        grid, fields, basis = sim.grid, sim.fields, sim.basis

        # 1. Exact Harris density profile: n(0) = nc + nb = 1.2, n(±Ly/2) ≈ nb = 0.2
        @test isapprox(maximum(fields.n), 1.2; atol = 0.02)
        @test isapprox(minimum(fields.n), 0.2; atol = 0.02)

        # 2. Solenoidal condition: ∇·B ≈ 0 (periodic in x, non-periodic in y)
        dBx_dx = zeros(FT, P, P, Nx, Ny)
        dBy_dy = zeros(FT, P, P, Nx, Ny)
        spatial_derivative_gll_2d_x!(dBx_dx, fields.Bx, basis, grid.dx_inv; periodic = true)
        spatial_derivative_gll_2d_y!(dBy_dy, fields.By, basis, grid.dy_inv; periodic = false)
        divB = @. dBx_dx + dBy_dy
        @test maximum(abs, divB[:, :, :, 2:(Ny - 1)]) < 0.05

        # 3. Initial analytical reconnected flux Δψ(0) = 2 ψ0 = 0.2
        d0 = compute_gem_reconnection_diagnostics(sim; B0 = 1.0, nc = 1.0)
        @test isapprox(d0.dpsi, 0.2; atol = 1.0e-3)
        @test isapprox(d0.dpsi_int, 0.2; atol = 1.0e-3)
    end

    @testset "Per-Axis Periodicity & 2D Conducting Wall Boundaries" begin
        # Verify periodic = (true, false) wraps in x and NOT in y on a non-uniform state
        P = 4
        Nx, Ny = 8, 4
        res = create_dense_grid_2d3v(
            backend; P = P, Nx = Nx, Ny = Ny, Nv = (2, 2, 2),
            x_bounds = (0.0, 2π), y_bounds = (-1.0, 1.0),
            v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
            periodic_x = true, periodic_y = false
        )
        (; grid, fields, pool, mgr) = res
        basis = gll_basis(Val(P), FT)
        (; ξ) = basis

        # Bz(x, y) = cos(x) * y  (periodic in x, linear non-periodic in y)
        for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
            x = grid.xmin + grid.dx * ((ix - 1) + 0.5 * (ξ[ax] + 1.0))
            y = grid.ymin + grid.dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0))
            fields.Bz[ax, ay, ix, iy] = cos(x) * y
        end
        Jx = similar(fields.Bz); Jy = similar(fields.Bz); Jz = similar(fields.Bz)
        fill_current_density_2d!(Jx, Jy, Jz, fields.Bx, fields.By, fields.Bz, basis, grid.dx_inv, grid.dy_inv; periodic = (true, false))
        # Exact: Jx = ∂Bz/∂y = cos(x), Jy = -∂Bz/∂x = sin(x) * y
        err_jx = 0.0; err_jy = 0.0
        for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
            x = grid.xmin + grid.dx * ((ix - 1) + 0.5 * (ξ[ax] + 1.0))
            y = grid.ymin + grid.dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0))
            err_jx = max(err_jx, abs(Jx[ax, ay, ix, iy] - cos(x)))
            err_jy = max(err_jy, abs(Jy[ax, ay, ix, iy] - sin(x) * y))
        end
        @test err_jx < 1.0e-12
        @test err_jy < 5.0e-3

        # Verify 2D ConductingWallBoundary on y_min/y_max pins By=Ex=Ez=0 and reflects vy -> -vy
        fields.Bx .= 1.0; fields.By .= 0.5; fields.Bz .= 0.25
        fields.Ex .= 0.7; fields.Ey .= 0.8; fields.Ez .= 0.9
        coords = Array(pool.block_coords)
        f_test(vx, vy, vz) = 1.5 + 0.4 * vy + 0.1 * vy^2 + 0.05 * vx
        for b in 1:mgr.n_active, ay in 1:P, ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * (coords[3, b] - 1 + 0.5 * (ξ[β] + 1.0))
            vy = grid.vmin[2] + grid.dv[2] * (coords[4, b] - 1 + 0.5 * (ξ[γ] + 1.0))
            vz = grid.vmin[3] + grid.dv[3] * (coords[5, b] - 1 + 0.5 * (ξ[δ] + 1.0))
            pool.f[β, γ, δ, ax, ay, b] = f_test(vx, vy, vz)
        end
        bcs = gem_boundary_conditions()
        apply_domain_boundaries_2d!(fields, pool, basis, grid, bcs, mgr.n_active)
        @test all(iszero, fields.By[:, 1, :, 1])
        @test all(iszero, fields.Ex[:, 1, :, 1])
        @test all(iszero, fields.Ez[:, 1, :, 1])
        @test all(iszero, fields.By[:, P, :, Ny])
        @test all(iszero, fields.Ex[:, P, :, Ny])
        @test all(iszero, fields.Ez[:, P, :, Ny])
        n_yl = 0
        n_yr = 0
        max_err_yl = 0.0
        max_err_yr = 0.0
        for b in 1:mgr.n_active
            iy = coords[2, b]
            for ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
                vx = grid.vmin[1] + grid.dv[1] * (coords[3, b] - 1 + 0.5 * (ξ[β] + 1.0))
                vy = grid.vmin[2] + grid.dv[2] * (coords[4, b] - 1 + 0.5 * (ξ[γ] + 1.0))
                vz = grid.vmin[3] + grid.dv[3] * (coords[5, b] - 1 + 0.5 * (ξ[δ] + 1.0))
                if iy == 1 && vy > 0.0
                    slot_yl = -Int(pool.neighbors[4, b])
                    n_yl += 1
                    max_err_yl = max(max_err_yl, abs(pool.f_bc_y_left[β, γ, δ, ax, slot_yl] - f_test(vx, -vy, vz)))
                elseif iy == Ny && vy < 0.0
                    slot_yr = -Int(pool.neighbors[3, b])
                    n_yr += 1
                    max_err_yr = max(max_err_yr, abs(pool.f_bc_y_right[β, γ, δ, ax, slot_yr] - f_test(vx, -vy, vz)))
                end
            end
        end
        @test n_yl > 0 && max_err_yl < 1.0e-10
        @test n_yr > 0 && max_err_yr < 1.0e-10

        # Exact discontinuous velocity-element mirror fidelity (preserving sign and cell-interface sides)
        Nv_cw = (2, 2, 2)
        for b in 1:mgr.n_active, ay in 1:P, ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
            ivy = Int(coords[4, b])
            # Deliberately discontinuous across velocity-cell boundaries and negative at γ == 1
            val = (ivy <= (Nv_cw[2] ÷ 2) ? -1.0 : 2.0) * (1.0 + 0.1 * γ + 0.01 * ivy)
            pool.f[β, γ, δ, ax, ay, b] = val
        end
        apply_domain_boundaries_2d!(fields, pool, basis, grid, bcs, mgr.n_active)
        max_disc_err_yl = 0.0
        max_disc_err_yr = 0.0
        for b in 1:mgr.n_active
            ix, iy = Int(coords[1, b]), Int(coords[2, b])
            ivx, ivy, ivz = Int(coords[3, b]), Int(coords[4, b]), Int(coords[5, b])
            m_ivy = Nv_cw[2] + 1 - ivy
            for ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
                vy = grid.vmin[2] + grid.dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1.0))
                if iy == 1 && vy > 0.0
                    slot_yl = -Int(pool.neighbors[4, b])
                    b_m = ix + Nx * (0 + Ny * ((ivx - 1) + Nv_cw[1] * ((m_ivy - 1) + Nv_cw[2] * (ivz - 1))))
                    max_disc_err_yl = max(max_disc_err_yl, abs(pool.f_bc_y_left[β, γ, δ, ax, slot_yl] - pool.f[β, P + 1 - γ, δ, ax, 1, b_m]))
                elseif iy == Ny && vy < 0.0
                    slot_yr = -Int(pool.neighbors[3, b])
                    b_m = ix + Nx * ((Ny - 1) + Ny * ((ivx - 1) + Nv_cw[1] * ((m_ivy - 1) + Nv_cw[2] * (ivz - 1))))
                    max_disc_err_yr = max(max_disc_err_yr, abs(pool.f_bc_y_right[β, γ, δ, ax, slot_yr] - pool.f[β, P + 1 - γ, δ, ax, P, b_m]))
                end
            end
        end
        @test max_disc_err_yl == 0.0
        @test max_disc_err_yr == 0.0
    end

    @testset "GEM Coupled step! Advancement, Hall Quadrupole & Reconnection Rate" begin
        temp_dir = mktempdir()
        res = run_gem_reconnection(
            n_steps = 8,
            P = 3,
            Nx = 8,
            Ny = 8,
            Nv = (4, 4, 4),
            diag_interval = 0.01,
            outdir = temp_dir
        )
        sim = res.sim
        @test sim.step == 8
        @test all(isfinite, sim.fields.Bx)
        @test all(isfinite, sim.fields.By)
        @test all(isfinite, sim.fields.Bz)
        @test all(isfinite, sim.fields.Ez)
        @test all(isfinite, sim.pool.f)

        # Hall quadrupole emergence, antisymmetric quadrupole sign, and smooth inter-element Bz
        Bz = sim.fields.Bz
        @test maximum(abs, Bz) > 1.0e-4
        # Upper-right (+x, +y) vs upper-left (-x, +y) and lower-right (+x, -y) have opposite signs
        q_ur = sum(@view Bz[:, :, 5:8, 5:8])
        q_ul = sum(@view Bz[:, :, 1:4, 5:8])
        q_lr = sum(@view Bz[:, :, 5:8, 1:4])
        q_ll = sum(@view Bz[:, :, 1:4, 1:4])
        @test q_ur * q_ul < 0.0
        @test q_ur * q_lr < 0.0
        @test q_ur * q_ll > 0.0

        # Scale-selective DG upwind penalty (upwind_fields = true) damps inter-element y-face Bz jumps
        # compared to central-flux Faraday (upwind_fields = false)
        function y_face_jump_rms(Bz_arr)
            P_bz, _, Nx_bz, Ny_bz = size(Bz_arr)
            jy2 = 0.0
            cnt_y = 0
            for iy in 1:(Ny_bz - 1), ix in 1:Nx_bz, ax in 1:P_bz
                d = Bz_arr[ax, P_bz, ix, iy] - Bz_arr[ax, 1, ix, iy + 1]
                jy2 += d * d
                cnt_y += 1
            end
            return sqrt(jy2 / cnt_y)
        end
        temp_dir_central = mktempdir()
        res_central = run_gem_reconnection(
            n_steps = 8,
            P = 3,
            Nx = 8,
            Ny = 8,
            Nv = (4, 4, 4),
            upwind_fields = false,
            diag_interval = 0.01,
            outdir = temp_dir_central
        )
        @test y_face_jump_rms(Bz) < 0.9 * y_face_jump_rms(res_central.sim.fields.Bz)
        rm(temp_dir_central, recursive = true, force = true)

        # Reconnection rate history populated and finite
        @test length(res.t_hist) >= 2
        @test all(isfinite, res.dpsi_hist)
        @test all(isfinite, res.ER_flux_hist)
        @test all(isfinite, res.ER_Ez_hist)

        # VTK field & VDF exports
        @test !isempty(res.vtk_files)
        @test isfile(res.vtk_files[end])
        rm(temp_dir, recursive = true, force = true)
    end
end
