using Test
using KernelAbstractions
using LingXiaoBoltz

@isdefined(include_example) || include(joinpath(@__DIR__, "test_utils.jl"))
const _ExShockTube = include_example("demo_shock_tube.jl")
using ._ExShockTube: exact_sod_solution, reference_briowu_mhd, setup_briowu_shock_tube,
    run_sod_shock_tube, run_briowu_shock_tube

struct _SpikeCallback <: AbstractCallback end
function (::_SpikeCallback)(sim::Simulation, t::Real, step::Int; force::Bool = false)
    if !force && step == 1
        sim.fields.By .= 1.0e6
    end
    return nothing
end

@testset "1D3V Hybrid Shock Tube & Riemann Benchmarks" begin
    @testset "Driven Inflow–Wall Shock Compression & Diagnostics" begin
        backend = CPU()
        FT = Float64
        basis = gll_basis4(FT)

        Nx = 4
        L = 4.0
        theta_Bn = π / 3
        B0 = 1.0
        Bx = B0 * cos(theta_Bn)
        Bz0 = B0 * sin(theta_Bn)

        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = Nx,
            Nv = (6, 6, 4),
            x_bounds = (0.0, L),
            v_bounds = ((-2.0, 4.0), (-3.0, 3.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT,
            Bx = Bx,
            qm = 1.0,
            periodic_x = false,
            periodic_v = false
        )

        u_flow = 2.0
        vth = 0.5
        vth2 = 2 * vth^2
        norm_const = 1.0 / ((2π * vth^2)^1.5)

        fields.By .= 0.0
        fields.Bz .= Bz0

        coords = Array(pool.block_coords)
        ξ = basis.ξ
        for b in 1:mgr.n_active
            ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)

                dist2 = (vx - u_flow)^2 + vy^2 + vz^2
                pool.f[β, γ, δ, α, b] = norm_const * exp(-dist2 / vth2)
            end
        end

        compute_moments!(fields, pool, basis, grid, mgr.n_active)
        compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = 0.1, eta = 0.01, periodic = false)

        bc = BoundaryCondition1D(
            left = :inflow,
            right = :reflecting,
            n_sw = 1.0,
            u_sw = (u_flow, 0.0, 0.0),
            vth_sw = vth,
            B_sw = (0.0, Bz0),
            FT = FT
        )

        dt = 0.02
        for _ in 1:50
            apply_boundary_conditions!(fields, pool, basis, grid, bc)
            ssp_rk3_hybrid_step!(
                pool, fields, basis, grid, mgr;
                dt = dt,
                n_sub = 4,
                Te = 0.1,
                eta = 0.01,
                use_limiter = true,
                periodic = false,
                bc = bc
            )
        end

        @test minimum(pool.f) >= 0.0
        @test maximum(fields.n) > 1.2
        @test maximum(abs, fields.Bz) > Bz0

        vdf = extract_vdf_slice_vx_vy(pool, basis, grid, 1; nvx = 6, nvy = 6)
        @test size(vdf.slice) == (24, 24)
        @test maximum(vdf.slice) > 0.0

        vdf_x_vx = extract_vdf_slice_x_vx(pool, basis, grid)
        @test size(vdf_x_vx.slice) == (4 * Nx, 24)
        @test maximum(vdf_x_vx.slice) > 0.0

        @test compute_total_mass(fields, basis, grid) > 0.0
        energy = compute_total_energy(fields, pool, basis, grid, mgr)
        @test energy.E_tot > 0.0 && energy.E_mag > 0.0 && energy.E_kin > 0.0
    end

    @testset "run_simulation! non-positive/NaN dt guard & compute_faraday_nsub scaling" begin
        # 1. Inf field -> compute_vlasov_dt == 0 -> must throw DomainError in both step! and run_simulation!
        sim_inf = Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, x_bounds = (0.0, 1.0))
        sim_inf.fields.Ex .= Inf
        @test_throws DomainError step!(sim_inf)
        @test_throws DomainError run_simulation!(sim_inf; tspan = (0.0, 0.1), show_timer = false, verbose = false)

        # 2. NaN field -> compute_vlasov_dt == NaN -> must throw DomainError
        sim_nan = Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, x_bounds = (0.0, 1.0))
        sim_nan.fields.By .= NaN
        @test_throws DomainError step!(sim_nan)
        @test_throws DomainError run_simulation!(sim_nan; tspan = (0.0, 0.1), show_timer = false, verbose = false)

        # 3. Sub-ULP dt stagnation guard at both t_start == 0.0 and large t_start
        sim_ulp0 = Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, x_bounds = (0.0, 1.0))
        sim_ulp0.fields.Ex .= 1.0e300
        @test_throws DomainError run_simulation!(sim_ulp0; tspan = (0.0, 0.1), show_timer = false, verbose = false)

        sim_ulp = Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, x_bounds = (0.0, 1.0))
        sim_ulp.fields.Ex .= 1.0e300
        @test_throws DomainError run_simulation!(sim_ulp; tspan = (100.0, 100.1), show_timer = false, verbose = false)

        # 4. max_steps guard & min_dt_ratio (dt collapse) guard
        sim_ms = Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, x_bounds = (0.0, 1.0))
        sim_ms.pool.f .= 0.1
        @test_throws DomainError run_simulation!(
            sim_ms; tspan = (0.0, 10.0), dt = 0.01, max_steps = 3, show_timer = false, verbose = false
        )

        sim_col = Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, x_bounds = (0.0, 1.0))
        sim_col.pool.f .= 0.1
        @test_throws DomainError run_simulation!(
            sim_col; tspan = (0.0, 1.0), min_dt_ratio = 1.0e-3,
            callbacks = _SpikeCallback(), show_timer = false, verbose = false
        )

        # 5. Whistler/resistive/Pedersen subcycling CFL scaling in 1D, 2D, and 3D
        sim1 = Simulation(CPU(); dim = 1, Nx = 32, Nv = 2, x_bounds = (-8.0, 8.0), Bx = 0.75, periodic_x = false)
        sim1.pool.f .= 1.0e-3
        # Calling compute_faraday_nsub(sim1) before step! auto-refreshes fields.n and computes CFL dt
        @test compute_faraday_nsub(sim1) >= 2
        @test maximum(sim1.fields.n) > 0.0

        sim1.fields.n .= 1.0
        sim1.fields.By .= 1.0
        n_high_dens = compute_faraday_nsub(sim1, 0.01)
        sim1.fields.n .= 0.125 # 8x lower density -> 8x stiffer whistler frequency
        n_low_dens = compute_faraday_nsub(sim1, 0.01)
        @test iseven(n_high_dens) && iseven(n_low_dens)
        @test n_low_dens >= 6 * n_high_dens

        n_res = compute_faraday_nsub(sim1, 0.01; eta = 2.0)
        @test n_res > n_low_dens
        n_ped = compute_faraday_nsub(sim1, 0.01; electron_mass = 0.1, nu_en = 25.0)
        @test n_ped > n_low_dens
        n_iner_1d = compute_faraday_nsub(sim1, 0.01; electron_model = :inertial, electron_mass = 0.2)
        @test n_iner_1d < n_low_dens
        @test_throws DomainError compute_faraday_nsub(sim1, 0.01; max_nsub = 4)
        @test_throws ArgumentError step!(sim1; dt = 1.0e-4, n_sub = :invalid)
        @test step!(sim1; dt = 1.0e-4, n_sub = :auto, c_sub = 0.5, min_nsub = 4) == 1.0e-4
        @test sim1.n_subcycles >= 4

        # 2D & 3D dispatch coverage (including unscreened 2D :inertial and Tikhonov obstacle bound)
        sim2 = Simulation(CPU(); dim = 2, Nx = 8, Ny = 8, Nv = 2, x_bounds = (0.0, 4.0), y_bounds = (0.0, 4.0))
        sim2.fields.n .= 0.2
        sim2.fields.Bz .= 1.0
        n2_iso = compute_faraday_nsub(sim2, 0.01)
        n2_iner = compute_faraday_nsub(sim2, 0.01; electron_model = :inertial, electron_mass = 0.2)
        @test n2_iso >= 4
        @test n2_iner == n2_iso # 2D has no Helmholtz screening -> must not reduce n_sub
        sim2.fields.n[:, :, 1, 1] .= 0.0 # Immersed obstacle zero-density cells use Tikhonov 1/(2√n_floor)
        n2_obs = compute_faraday_nsub(sim2, 0.01; n_floor = 1.0e-4)
        @test n2_obs <= 15 * n2_iso

        sim3 = Simulation(
            CPU(); dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = 2,
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0)
        )
        sim3.fields.n .= 0.25
        sim3.fields.Bz .= 1.0
        @test compute_faraday_nsub(sim3, 0.01) >= 4
    end

    @testset "1D periodic_x = false & PostStage1D fault-sensitive boundary checks" begin
        @test_throws ArgumentError BoundaryCondition1D(left = :bogus, right = :outflow)
        sim_per_err = Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, periodic_x = true)
        @test_throws ArgumentError step!(
            sim_per_err; dt = 1.0e-4, boundary_cond = BoundaryCondition1D(left = :outflow, right = :outflow)
        )

        # Native CPU vs KA device-path parity for symmetric left = :reflecting, right = :inflow
        sim_ka = Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, periodic_x = false)
        sim_ka.pool.f .= reshape(collect(Float64, 1:length(sim_ka.pool.f)), size(sim_ka.pool.f)) .* 1.0e-4
        sim_ka.fields.By .= reshape(collect(Float64, 1:length(sim_ka.fields.By)), size(sim_ka.fields.By)) .* 0.1
        sim_ka.fields.Bz .= -sim_ka.fields.By
        bc_sym = BoundaryCondition1D(
            left = :reflecting, right = :inflow, n_sw = 0.8, u_sw = (-1.0, 0.2, 0.0), vth_sw = 0.5, B_sw = (0.4, -0.3)
        )
        By_ref = copy(sim_ka.fields.By); Bz_ref = copy(sim_ka.fields.Bz)
        apply_boundary_conditions!(sim_ka.fields, sim_ka.pool, sim_ka.basis, sim_ka.grid, bc_sym)
        fl_host = copy(sim_ka.pool.f_bc_left); fr_host = copy(sim_ka.pool.f_bc_right)
        By_host = copy(sim_ka.fields.By); Bz_host = copy(sim_ka.fields.Bz)
        copyto!(sim_ka.fields.By, By_ref); copyto!(sim_ka.fields.Bz, Bz_ref)
        fill!(sim_ka.pool.f_bc_left, 0.0); fill!(sim_ka.pool.f_bc_right, 0.0)
        LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = true
        try
            apply_boundary_conditions_fields!(sim_ka.fields, bc_sym)
            @test sim_ka.fields.By == By_host && sim_ka.fields.Bz == Bz_host
            copyto!(sim_ka.fields.By, By_ref); copyto!(sim_ka.fields.Bz, Bz_ref)
            apply_boundary_conditions!(sim_ka.fields, sim_ka.pool, sim_ka.basis, sim_ka.grid, bc_sym)
        finally
            LingXiaoBoltz.KernelsVlasovCPU._FORCE_KA_CPU[] = false
        end
        @test sim_ka.fields.By == By_host && sim_ka.fields.Bz == Bz_host
        @test isapprox(sim_ka.pool.f_bc_left, fl_host; rtol = 1.0e-13, atol = 1.0e-15)
        @test isapprox(sim_ka.pool.f_bc_right, fr_host; rtol = 1.0e-13, atol = 1.0e-15)
        # 1. Fault-sensitive check for periodic_x = false forwarding:
        # Near x_min = -14 on L = 16, pad_factor = 1.75, By(x) = +1 and Bz = 0, u = 0 are flat to < 1e-10,
        # so open-boundary Ey[1, 1] = Jz * Bx / n ≈ 0 (< 1e-6) and Bz[1, 1] ≈ 0 (< 1e-8).
        # Under periodic = true fault, By(+14) = -1 wraps across x = ±14, spiking |Ey[1, 1]| > 1.0 and |Bz[1, 1]| > 1e-2.
        sim_open = setup_briowu_shock_tube(; L = 16.0, Nx = 16, Nv = (4, 2, 2), stepper = :ssprk3)
        bc = BoundaryCondition1D(left = :outflow, right = :outflow)
        step!(sim_open; dt = 0.005, n_sub = :auto, boundary_cond = bc)
        @test sim_open.n_subcycles >= 2
        @test abs(sim_open.fields.Ey[1, 1]) < 1.0e-6
        @test abs(sim_open.fields.Ey[4, 16]) < 1.0e-6
        @test abs(sim_open.fields.Bz[1, 1]) < 1.0e-8
        @test abs(sim_open.fields.Bz[4, 16]) < 1.0e-8

        # 2. Fault-sensitive check for PostStage1D inside Faraday subcycling:
        # On a narrow domain (L = 3.0, pad_factor = 1.0) where tanh(x / delta) has O(1) gradient right up
        # to x = ±1.5, Faraday subcycling modifies By[1, 1] != By[2, 1] unless PostStage1D pins outflow at
        # the end of every Faraday RK substep.
        sim_post = setup_briowu_shock_tube(; L = 3.0, pad_factor = 1.0, Nx = 8, Nv = (4, 2, 2), stepper = :ssprk3)
        step!(sim_post; dt = 0.005, n_sub = 4, boundary_cond = bc)
        @test sim_post.fields.By[1, 1] == sim_post.fields.By[2, 1]
        @test sim_post.fields.By[4, 8] == sim_post.fields.By[3, 8]
        @test sim_post.fields.Bz[1, 1] == sim_post.fields.Bz[2, 1]
        @test sim_post.fields.Bz[4, 8] == sim_post.fields.Bz[3, 8]
    end

    @testset "Exact Sod (γ = 1.4) & Hybrid Sod Shock Tube Agreement" begin
        x_grid = collect(range(-0.5, 0.5, length = 201))
        ex = exact_sod_solution(x_grid, 0.2; gamma = 1.4)
        # Classical Sod (1978) exact star-state values for γ = 1.4:
        # p* = 0.303130178..., u* = 0.927452620..., rho*L = 0.426319428..., rho*R = 0.265573711...
        @test isapprox(ex.p_star, 0.303130178; atol = 1.0e-6)
        @test isapprox(ex.u_star, 0.92745262; atol = 1.0e-6)
        @test isapprox(ex.rho_star_L, 0.426319428; atol = 1.0e-6)
        @test isapprox(ex.rho_star_R, 0.265573711; atol = 1.0e-6)

        sod_res = run_sod_shock_tube(; Nx = 36, Nv = (10, 2, 2), t_end = 0.2, gamma_e = 1.4, Te0 = 0.85)
        @test all(isfinite, sod_res.n) && minimum(sod_res.n) > 0.1
        @test maximum(abs, sod_res.sim.fields.By) == 0.0
        @test sod_res.l1_n < 0.045
        @test sod_res.l1_ux < 0.13
        @test sod_res.l1_p < 0.075
    end

    @testset "Ideal-MHD Reference (γ = 2.0) & Hybrid Brio–Wu Shock Tube Agreement" begin
        mhd = reference_briowu_mhd(; Nx_ref = 800, t_end = 0.1, gamma = 2.0, Bx = 0.75)
        @test all(isfinite, mhd.rho)
        # Left fast rarefaction leaves leftmost state at 1.0; compound wave & slow shock compress middle
        @test isapprox(mhd.rho[1], 1.0; atol = 1.0e-4)
        @test isapprox(mhd.rho[end], 0.125; atol = 1.0e-4)
        @test maximum(mhd.ux) > 0.55

        bw_res = run_briowu_shock_tube(;
            L = 36.0, pad_factor = 1.75, Nx = 40, Nv = (6, 4, 4),
            t_scaled = 0.1, gamma_e = 2.0, Te0 = 0.5, Nx_ref = 800
        )
        @test all(isfinite, bw_res.n) && minimum(bw_res.n) > 0.09
        @test bw_res.l1_n < 0.06
        @test bw_res.l1_By < 0.1
        @test bw_res.l1_ux < 0.1
        # Magnetized Hall term (J × B)/n with Bx = 0.75 > 0 must excite non-zero out-of-plane Bz
        @test maximum(abs, bw_res.Bz) > 0.02
    end
end
