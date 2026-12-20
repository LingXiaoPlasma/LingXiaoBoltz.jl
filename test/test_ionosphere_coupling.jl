using Test
using LinearAlgebra
using StaticArrays
using KernelAbstractions
using IonosphereElectrodynamics: IonosphereElectrodynamics,
    CustomConductance, IonosphereConfig, SolarEUVConductance,
    UniformConductance, dipole_B0, eval_ionosphere_u_exb,
    ionosphere_field_view, solve_ionosphere!
using LingXiaoBoltz
const _IonoExt = Base.get_extension(LingXiaoBoltz, :LingXiaoBoltzIonosphereExt)

@testset "3D3V Magnetosphere–Ionosphere Coupling" begin
    backend = CPU()

    @testset "Validation & Error Handling" begin
        @test_throws ArgumentError UniformConductance(0.0, 0.0)
        @test_throws ArgumentError UniformConductance(-1.0, 0.0)
        @test_throws ArgumentError UniformConductance(1.0, Inf)
        @test_throws ArgumentError SolarEUVConductance(; sigma_P_night = 0.0)
        @test_throws ArgumentError SolarEUVConductance(; sun_dir = (0.0, 0.0, 0.0))

        @test_throws ArgumentError IonosphereConfig(; r_ib = 0.0)
        @test_throws ArgumentError IonosphereConfig(; r_ib = 1.0, r_iono = 1.5)
        @test_throws ArgumentError IonosphereConfig(; r_ib = 1.0, r_fac = 0.8)
        @test_throws ArgumentError IonosphereConfig(; r_ib = 1.0, r_core = 1.0)
        @test_throws ArgumentError IonosphereConfig(; dipole_moment = (0.0, 0.0, 0.0))
        @test_throws ArgumentError IonosphereConfig(; n_theta_hem = 3)
        @test_throws ArgumentError IonosphereConfig(; n_phi = 9)
        @test_throws ArgumentError IonosphereConfig(; particle_bc = :invalid)
        @test_throws ArgumentError IonosphereConfig(; n_ib = 0.0)
        @test_throws ArgumentError IonosphereConfig(; T_ib = -0.1)
        @test_throws ArgumentError IonosphereConfig(; couple_every = 0)

        cfg = IonosphereConfig(; r_ib = 1.0, r_iono = 0.6, dipole_moment = (0.0, 0.0, -5.0))
        coupler = IonosphereCoupler(cfg)
        @test_throws ArgumentError Simulation(backend; dim = 1, Nx = 4, Nv = (2, 2, 2), ionosphere = coupler)
        @test_throws ArgumentError Simulation(backend; dim = 2, Nx = 4, Ny = 4, Nv = (2, 2, 2), ionosphere = coupler)
        @test_throws ArgumentError Simulation(
            backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (2, 2, 2),
            stepper = :poisson_rk2, ionosphere = coupler
        )
        @test_throws ArgumentError Simulation(
            backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (2, 2, 2),
            stepper = :quasineutral, nu_en = 1.0, electron_mass = 0.01, ionosphere = coupler
        )

        # Direct IonosphereConfig accepted by Simulation
        sim_cfg = Simulation(
            backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (2, 2, 2),
            x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0), z_bounds = (-4.0, 4.0),
            periodic_x = false, periodic_y = false, periodic_z = false,
            ionosphere = cfg
        )
        obs = SphericalObstacle(; radius = 1.0)
        @test_throws ArgumentError step!(sim_cfg; dt = 0.005, obstacle = obs)
    end

    @testset "2D Spherical-Shell Elliptic Solver (2nd-Order MMS Convergence)" begin
        r_iono = 1.0
        r_ib = 2.0
        lat_bnd = 30.0
        th_max = deg2rad(90.0 - lat_bnd)

        function mms_phi(th, ph)
            a = th <= 0.5 * pi ? th : pi - th
            a >= th_max && return 0.0
            return sin(a)^2 * sin(pi * a / th_max) * (cos(ph) + 0.5 * sin(2 * ph))
        end

        function mms_jr(th, ph, cond, dip_sign, use_dip)
            eps_d = 1.0e-5
            function flux(tq, pq)
                rh = SVector(sin(tq) * cos(pq), sin(tq) * sin(pq), cos(tq))
                sp, sh = IonosphereElectrodynamics.evaluate_conductance(cond, tq, pq, rh, 0.0)
                s_tt, s_tp, s_pp = IonosphereElectrodynamics.dipole_conductance_tensor(
                    sp, sh, cos(tq), sin(tq), dip_sign;
                    sigma_0_ratio = 1000.0, use_dip_angle = use_dip,
                )
                dp_dth = (mms_phi(tq + eps_d, pq) - mms_phi(tq - eps_d, pq)) / (2 * eps_d)
                dp_dph = (mms_phi(tq, pq + eps_d) - mms_phi(tq, pq - eps_d)) / (2 * eps_d)
                return (sin(tq) * s_tt * dp_dth + s_tp * dp_dph, -s_tp * dp_dth + (s_pp / sin(tq)) * dp_dph)
            end
            ft_p, _ = flux(th + eps_d, ph)
            ft_m, _ = flux(th - eps_d, ph)
            _, fp_p = flux(th, ph + eps_d)
            _, fp_m = flux(th, ph - eps_d)
            return ((ft_p - ft_m) + (fp_p - fp_m)) / (2 * eps_d * r_iono^2 * sin(th))
        end

        function shell_mms_error(n_theta_hem, n_phi; conductance, use_dip_angle)
            cfg = IonosphereConfig(;
                r_ib = r_ib, r_iono = r_iono, r_fac = r_ib,
                dipole_moment = (0.0, 0.0, -5.0),
                n_theta_hem = n_theta_hem, n_phi = n_phi,
                lat_boundary_deg = lat_bnd,
                conductance = conductance,
                use_dip_angle = use_dip_angle,
                neutralize_fac = false,
                tol = 1.0e-12, max_iter = 2000,
            )
            coupler = IonosphereCoupler(cfg)
            sol = coupler.solver
            phi_exact = zeros(sol.n_theta, sol.n_phi)
            for j in 1:(sol.n_phi)
                for i in (sol.i_min_N):(sol.i_max_N)
                    sol.jr_outward[i, j] = mms_jr(sol.theta[i], sol.phi[j], conductance, -1.0, use_dip_angle)
                    phi_exact[i, j] = mms_phi(sol.theta[i], sol.phi[j])
                end
                for i in (sol.i_min_S):(sol.i_max_S)
                    sol.jr_outward[i, j] = mms_jr(sol.theta[i], sol.phi[j], conductance, -1.0, use_dip_angle)
                    phi_exact[i, j] = mms_phi(sol.theta[i], sol.phi[j])
                end
            end
            solve_ionosphere!(sol)

            err2 = 0.0
            ref2 = 0.0
            for j in 1:(sol.n_phi), i in (sol.i_min_N):(sol.i_max_N)
                w = sol.sin_theta[i] * sol.dtheta * sol.dphi
                err2 += w * (sol.phi_solved[i, j] - phi_exact[i, j])^2
                ref2 += w * phi_exact[i, j]^2
            end
            return sqrt(err2 / ref2)
        end

        resolutions = ((13, 32), (25, 48), (49, 96))

        errs_ped = [shell_mms_error(nh, np; conductance = UniformConductance(5.0, 0.0), use_dip_angle = false) for (nh, np) in resolutions]
        @test errs_ped[3] < 5.0e-3
        @test log2(errs_ped[2] / errs_ped[3]) >= 1.9

        errs_hall = [shell_mms_error(nh, np; conductance = UniformConductance(5.0, 8.0), use_dip_angle = true) for (nh, np) in resolutions]
        @test errs_hall[3] < 5.0e-3
        @test log2(errs_hall[2] / errs_hall[3]) >= 1.85

        euv = SolarEUVConductance(; sigma_P_day = 8.0, sigma_H_day = 12.0, sigma_P_night = 2.0, sigma_H_night = 1.0, sun_dir = (-1.0, 0.0, 0.0))
        errs_euv = [shell_mms_error(nh, np; conductance = euv, use_dip_angle = true) for (nh, np) in resolutions]
        @test errs_euv[3] < 1.0e-2
        @test log2(errs_euv[2] / errs_euv[3]) >= 1.85

        custom = CustomConductance((th, ph, t) -> (3.0 + 1.0 * cos(ph) * sin(th), 2.0 + 0.5 * sin(ph) * sin(th)))
        err_c1 = shell_mms_error(19, 48; conductance = custom, use_dip_angle = true)
        err_c2 = shell_mms_error(37, 72; conductance = custom, use_dip_angle = true)
        @test log2(err_c1 / err_c2) >= 1.85
    end

    @testset "Dipole Mapping, E_IB . B0 == 0, Zero Corotation Spike & r_iono == r_ib" begin
        Nx, Ny, Nz = 4, 4, 4
        sim = Simulation(
            backend; dim = 3, Nx = Nx, Ny = Ny, Nz = Nz, Nv = (2, 2, 2),
            x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0), z_bounds = (-4.0, 4.0),
            periodic_x = false, periodic_y = false, periodic_z = false
        )
        grid, basis, fields = sim.grid, sim.basis, sim.fields

        # 1. R_I = 0.8 < R_IB = 1.6 with planetary corotation (including Earth-like -M0 and reversed +M0)
        omega_rot = 0.25
        M0 = 6.0
        for m_z in (-M0, +M0)
            cfg = IonosphereConfig(;
                r_ib = 1.6, r_iono = 0.8, r_fac = 1.8,
                dipole_moment = (0.0, 0.0, m_z),
                n_theta_hem = 33, n_phi = 64,
                conductance = UniformConductance(5.0, 0.0),
                omega_corot = omega_rot,
                u_max = 10.0,
            )
            coupler = IonosphereCoupler(cfg)
            sol = coupler.solver
            cache = _IonoExt._get_or_build_cache!(coupler, grid, basis, fields)

            # Non-axisymmetric potential check: E . B0 == 0 everywhere (including pole and equatorial gap)
            th_max = sol.theta[sol.i_max_N]
            for j in 1:(sol.n_phi), i in 1:(sol.n_theta)
                a = sol.theta[i] <= 0.5 * pi ? sol.theta[i] : pi - sol.theta[i]
                sol.phi_pot[i, j] = a < th_max ? sin(a)^2 * sin(pi * a / th_max) * (cos(sol.phi[j]) + 0.4 * sin(2 * sol.phi[j])) : 0.0
            end
            IonosphereElectrodynamics._compute_gradients!(sol)
            _IonoExt._map_potential_to_3d!(cache, coupler)

            max_orth_err = 0.0
            n_nonzero = 0
            for idx in eachindex(cache.ib_nodes)
                nd = cache.ib_nodes[idx]
                E = cache.E_ib[idx]
                if norm(E) > 1.0e-12 && norm(nd.B0) > 1.0e-12
                    n_nonzero += 1
                    orth = abs(dot(E, nd.B0)) / (norm(E) * norm(nd.B0))
                    max_orth_err = max(max_orth_err, orth)
                end
            end
            @test n_nonzero > 10
            @test max_orth_err < 1.0e-13

            # Pure corotation check (Phi_conv == 0): ZERO boundary spike across ALL w_core == 1 nodes (even near lat_boundary_rad!)
            reset_ionosphere!(coupler)
            _IonoExt._map_potential_to_3d!(cache, coupler)
            max_corot_err = 0.0
            n_checked = 0
            for idx in eachindex(cache.ib_nodes)
                nd = cache.ib_nodes[idx]
                if nd.w_core == 1.0
                    u_exact = SVector(-omega_rot * nd.pos[2], omega_rot * nd.pos[1], 0.0)
                    err = norm(cache.u_ib[idx] - u_exact) / max(norm(u_exact), 1.0e-12)
                    max_corot_err = max(max_corot_err, err)
                    n_checked += 1
                end
            end
            @test n_checked > 5
            @test max_corot_err < 1.0e-13
        end

        # 2. r_iono == r_ib case: clean mapping across whole hemisphere without singularity or domain error
        cfg_eq = IonosphereConfig(;
            r_ib = 1.4, r_iono = 1.4, r_fac = 1.6,
            dipole_moment = (0.0, 0.0, -5.0),
            n_theta_hem = 25, n_phi = 48,
            omega_corot = 0.2,
            u_max = 10.0,
        )
        c_eq = IonosphereCoupler(cfg_eq)
        @test c_eq.solver.lat_boundary_rad == 0.0
        cache_eq = _IonoExt._get_or_build_cache!(c_eq, grid, basis, fields)
        reset_ionosphere!(c_eq)
        _IonoExt._map_potential_to_3d!(cache_eq, c_eq)
        @test all(v -> all(isfinite, v), cache_eq.E_ib)
        @test all(v -> all(isfinite, v), cache_eq.u_ib)
        max_eq_corot_err = 0.0
        for idx in eachindex(cache_eq.ib_nodes)
            nd = cache_eq.ib_nodes[idx]
            if nd.w_core == 1.0
                u_exact = SVector(-0.2 * nd.pos[2], 0.2 * nd.pos[1], 0.0)
                max_eq_corot_err = max(max_eq_corot_err, norm(cache_eq.u_ib[idx] - u_exact))
            end
        end
        @test max_eq_corot_err < 1.0e-13
    end

    @testset "FAC Extraction (+x Solar Wind Dawn/Dusk & Antisunward ExB), Conductance Scaling & Hall Rotation" begin
        Nx, Ny, Nz = 4, 4, 4
        sim = Simulation(
            backend; dim = 3, Nx = Nx, Ny = Ny, Nz = Nz, Nv = (2, 2, 2),
            x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0), z_bounds = (-4.0, 4.0),
            periodic_x = false, periodic_y = false, periodic_z = false
        )
        grid, basis, fields = sim.grid, sim.basis, sim.fields

        dipole = DipoleField(; center = (0.0, 0.0, 0.0), moment = (0.0, 0.0, -5.0), core_radius = 0.5)
        B0x = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        B0y = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        B0z = zeros(Float64, 4, 4, 4, Nx, Ny, Nz)
        fill_background_field_3d!(
            B0x, B0y, B0z, dipole,
            grid.xmin, grid.xmin + Nx * grid.dx, Nx,
            grid.ymin, grid.ymin + Ny * grid.dy, Ny,
            grid.zmin, grid.zmin + Nz * grid.dz, Nz,
            basis
        )

        # Region-1-like magnetic perturbation for +x solar wind (Dawn = +y, Dusk = -y):
        # B1x = -0.25 * cos(0.7 * y) * env => Jz = -dB1x/dy = -0.175 sin(0.7 * y) * env
        # At Dawn (+y > 0): Jz < 0 -> J_r^outward < 0 (downward FAC into North pole) -> Phi > 0!
        # At Dusk (-y < 0): Jz > 0 -> J_r^outward > 0 (upward FAC out of North pole) -> Phi < 0!
        # Polar-cap E points +y -> -y, so u_E = (E x B0)/B0^2 (B0 = -z) points +x (antisunward)!
        ξ = basis.ξ
        for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, az in 1:4, ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[ax] + 1.0) * grid.dx
            y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (ξ[ay] + 1.0) * grid.dy
            env = exp(-0.12 * (x^2 + y^2))
            fields.Bx[ax, ay, az, ix, iy, iz] = -0.25 * cos(0.7 * y) * env
            fields.By[ax, ay, az, ix, iy, iz] = 0.0
            fields.Bz[ax, ay, az, ix, iy, iz] = 0.0
        end

        # 1. Verify CPCP scales strictly as 1 / Sigma_P
        cpcps = Float64[]
        e_norms = Float64[]
        for sp in (1.0, 5.0, 25.0)
            c = IonosphereCoupler(
                IonosphereConfig(;
                    r_ib = 1.4, r_iono = 0.9, r_fac = 1.6,
                    dipole_moment = (0.0, 0.0, -5.0),
                    n_theta_hem = 21, n_phi = 40,
                    conductance = UniformConductance(sp, 0.0),
                )
            )
            update_ionosphere!(c, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
            res = cross_polar_cap_potential(c)
            push!(cpcps, res.north)
            push!(e_norms, maximum(norm, c.cache.E_ib))
            @test res.north > 0.0
            @test res.south > 0.0
        end
        @test isapprox(cpcps[1] / cpcps[2], 5.0; rtol = 1.0e-6)
        @test isapprox(cpcps[2] / cpcps[3], 5.0; rtol = 1.0e-6)
        @test isapprox(e_norms[1] / e_norms[2], 5.0; rtol = 1.0e-6)

        # 2. High-conductance limit approaches conducting (E_IB -> 0)
        c_hi = IonosphereCoupler(
            IonosphereConfig(;
                r_ib = 1.4, r_iono = 0.9, r_fac = 1.6,
                dipole_moment = (0.0, 0.0, -5.0),
                n_theta_hem = 21, n_phi = 40,
                conductance = UniformConductance(1.0e5, 0.0),
            )
        )
        update_ionosphere!(c_hi, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        @test maximum(norm, c_hi.cache.E_ib) < 1.0e-4 * e_norms[1]

        # 3. Dawn (+y) positive Phi, Dusk (-y) negative Phi, antisunward (+x) convection, and Hall rotation
        c_nohall = IonosphereCoupler(
            IonosphereConfig(;
                r_ib = 1.4, r_iono = 0.9, r_fac = 1.6,
                dipole_moment = (0.0, 0.0, -5.0),
                n_theta_hem = 21, n_phi = 40,
                conductance = UniformConductance(5.0, 0.0),
                use_dip_angle = true,
            )
        )
        c_hall = IonosphereCoupler(
            IonosphereConfig(;
                r_ib = 1.4, r_iono = 0.9, r_fac = 1.6,
                dipole_moment = (0.0, 0.0, -5.0),
                n_theta_hem = 21, n_phi = 40,
                conductance = UniformConductance(5.0, 10.0),
                use_dip_angle = true,
            )
        )
        update_ionosphere!(c_nohall, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        update_ionosphere!(c_hall, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)

        sol0 = c_nohall.solver
        j_dawn = 1 + sol0.n_phi ÷ 4         # phi = pi/2 (+y, Dawn)
        j_dusk = 1 + 3 * (sol0.n_phi ÷ 4)   # phi = 3pi/2 (-y, Dusk)
        @test sum(@view sol0.phi_solved[1:(sol0.i_max_N), j_dawn]) > 0.0
        @test sum(@view sol0.phi_solved[1:(sol0.i_max_N), j_dusk]) < 0.0

        # Polar-cap E x B0 velocity at high northern latitude must flow antisunward (+x)
        x_cap = SVector(0.0, 0.0, 1.3)
        u_cap = eval_ionosphere_u_exb(ionosphere_field_view(sol0), x_cap, dipole_B0(sol0.frame, x_cap); u_max = 10.0)
        @test u_cap[1] > 0.0

        function m1_phase(Phi)
            _, np = size(Phi)
            dph = 2 * pi / np
            c1 = 0.0; s1 = 0.0
            for j in 1:np
                p = (j - 1) * dph
                col = sum(@view Phi[:, j])
                c1 += col * cos(p)
                s1 += col * sin(p)
            end
            return atan(s1, c1)
        end
        phase_0 = m1_phase(sol0.phi_solved[1:(sol0.i_max_N), :])
        phase_h = m1_phase(c_hall.solver.phi_solved[1:(c_hall.solver.i_max_N), :])
        dphase = atan(sin(phase_h - phase_0), cos(phase_h - phase_0))
        @test abs(dphase) > 0.02

        c_hall_neg = IonosphereCoupler(
            IonosphereConfig(;
                r_ib = 1.4, r_iono = 0.9, r_fac = 1.6,
                dipole_moment = (0.0, 0.0, -5.0),
                n_theta_hem = 21, n_phi = 40,
                conductance = UniformConductance(5.0, -10.0),
                use_dip_angle = true,
            )
        )
        update_ionosphere!(c_hall_neg, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        phase_hn = m1_phase(c_hall_neg.solver.phi_solved[1:(c_hall_neg.solver.i_max_N), :])
        dphase_neg = atan(sin(phase_hn - phase_0), cos(phase_hn - phase_0))
        @test sign(dphase) == -sign(dphase_neg)

        # 4. Dipole flux-tube scaling: smaller R_I increases |jr_outward| via B0(R_I)/B0(r_FAC)
        c_gap1 = IonosphereCoupler(
            IonosphereConfig(;
                r_ib = 1.4, r_iono = 1.4, r_fac = 1.6,
                dipole_moment = (0.0, 0.0, -5.0), n_theta_hem = 17, n_phi = 32,
            )
        )
        c_gap2 = IonosphereCoupler(
            IonosphereConfig(;
                r_ib = 1.4, r_iono = 0.7, r_fac = 1.6,
                dipole_moment = (0.0, 0.0, -5.0), n_theta_hem = 17, n_phi = 32,
            )
        )
        update_ionosphere!(c_gap1, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        update_ionosphere!(c_gap2, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        @test maximum(abs, c_gap2.solver.jr_outward) > 4.0 * maximum(abs, c_gap1.solver.jr_outward)

        # 5. Low-latitude band inactive & radial B1 damping
        @test all(iszero, @view sol0.phi_solved[(sol0.i_max_N + 1):(sol0.i_min_S - 1), :])

        fields_b = deepcopy(fields)
        fill!(fields_b.Bx, 1.0); fill!(fields_b.By, 0.0); fill!(fields_b.Bz, 0.0)
        apply_ionosphere_fields_3d!(fields_b, c_nohall, grid, basis; work = sim.work)
        n_core = 0
        max_rad = 0.0
        max_tang_err = 0.0
        for nd in c_nohall.cache.ib_nodes
            if nd.chi >= 0.999
                bvec = SVector(
                    fields_b.Bx[nd.ax, nd.ay, nd.az, nd.ix, nd.iy, nd.iz],
                    fields_b.By[nd.ax, nd.ay, nd.az, nd.ix, nd.iy, nd.iz],
                    fields_b.Bz[nd.ax, nd.ay, nd.az, nd.ix, nd.iy, nd.iz],
                )
                n_core += 1
                max_rad = max(max_rad, abs(dot(bvec, nd.r_hat)))
                b_tang_expected = SVector(1.0, 0.0, 0.0) - dot(SVector(1.0, 0.0, 0.0), nd.r_hat) * nd.r_hat
                max_tang_err = max(max_tang_err, maximum(abs, bvec - b_tang_expected))
            end
        end
        @test n_core > 0
        @test max_rad < 1.0e-12
        @test max_tang_err < 1.0e-12
    end

    @testset "Coupled Ionospheric Particle BC (P ∈ {2,3,4,5}, Dense & Sparse)" begin
        for P in (2, 3, 4, 5)
            Pv = min(P, 2)
            use_sparse = (P == 4)
            Nv_t = use_sparse ? (4, 4, 4) : (2, 2, 2)
            sim = Simulation(
                backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = Nv_t,
                x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0), z_bounds = (-4.0, 4.0),
                v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
                P = P, Pv = Pv, sparse = use_sparse, max_blocks = use_sparse ? 1024 : nothing,
                stepper = :lowstorage_rk2,
                periodic_x = false, periodic_y = false, periodic_z = false
            )
            grid, basis, pool, fields, mgr = sim.grid, sim.basis, sim.pool, sim.fields, sim.mgr
            if use_sparse
                seed_maxwellian_blocks_3d!(
                    pool, mgr, basis, grid, 4, 4, 4, Nv_t;
                    n0 = 1.0, u0 = (0.0, 0.0, 0.0), vth = 0.5, f_thresh = 1.0e-2,
                    include_halo = false, periodic_x = false, periodic_y = false, periodic_z = false
                )
            end

            coupler = IonosphereCoupler(
                IonosphereConfig(;
                    r_ib = 1.5, r_iono = 1.0, r_fac = 1.6,
                    dipole_moment = (0.0, 0.0, -5.0),
                    n_theta_hem = 17, n_phi = 32,
                    particle_bc = :ionosphere, n_ib = 2.5, T_ib = 0.5, u_max = 1.5,
                )
            )
            cache = _IonoExt._get_or_build_cache!(coupler, grid, basis, fields)
            u_target = SVector(0.3, -0.2, 0.15)
            fill!(cache.u_ib, u_target)

            apply_ionosphere_particles_3d!(pool, coupler, grid, basis, mgr.n_active)
            compute_moments_3d!(fields, pool, basis, grid, mgr.n_active; n_floor = 1.0e-6)

            checked = 0
            max_n_rel_err = 0.0
            max_u_err = 0.0
            for nd in cache.ib_nodes
                n_val = fields.n[nd.ax, nd.ay, nd.az, nd.ix, nd.iy, nd.iz]
                max_n_rel_err = max(max_n_rel_err, abs(n_val - 2.5) / 2.5)
                ux_val = fields.ux[nd.ax, nd.ay, nd.az, nd.ix, nd.iy, nd.iz]
                uy_val = fields.uy[nd.ax, nd.ay, nd.az, nd.ix, nd.iy, nd.iz]
                uz_val = fields.uz[nd.ax, nd.ay, nd.az, nd.ix, nd.iy, nd.iz]
                max_u_err = max(
                    max_u_err,
                    abs(ux_val - u_target[1]),
                    abs(uy_val - u_target[2]),
                    abs(uz_val - u_target[3]),
                )
                checked += 1
            end
            @test checked > 0
            @test max_n_rel_err < 1.0e-6
            @test max_u_err < 0.08
            @test all(pool.f .>= 0.0)
        end
    end

    @testset "End-to-End 3D3V Simulation & step! (:ssprk3 and :lowstorage_rk2)" begin
        for stepper in (:ssprk3, :lowstorage_rk2)
            coupler = IonosphereCoupler(
                IonosphereConfig(;
                    r_ib = 1.2, r_iono = 0.8, r_fac = 1.5,
                    dipole_moment = (0.0, 0.0, -5.0),
                    n_theta_hem = 17, n_phi = 32,
                    conductance = SolarEUVConductance(; sigma_P_day = 8.0, sigma_H_day = 10.0, sigma_P_night = 2.0, sigma_H_night = 1.0, sun_dir = (-1.0, 0.0, 0.0)),
                    omega_corot = 0.05,
                    particle_bc = :ionosphere, n_ib = 1.0, T_ib = 0.3,
                    couple_every = 1,
                )
            )
            sim = Simulation(
                backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (2, 2, 2),
                x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0), z_bounds = (-4.0, 4.0),
                v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                stepper = stepper,
                periodic_x = false, periodic_y = false, periodic_z = false,
                ionosphere = coupler
            )
            grid, basis, pool, fields = sim.grid, sim.basis, sim.pool, sim.fields

            dipole = DipoleField(; center = (0.0, 0.0, 0.0), moment = (0.0, 0.0, -5.0), core_radius = 0.5)
            B0x = zeros(Float64, 4, 4, 4, 4, 4, 4)
            B0y = zeros(Float64, 4, 4, 4, 4, 4, 4)
            B0z = zeros(Float64, 4, 4, 4, 4, 4, 4)
            fill_background_field_3d!(
                B0x, B0y, B0z, dipole,
                grid.xmin, grid.xmin + 4 * grid.dx, 4,
                grid.ymin, grid.ymin + 4 * grid.dy, 4,
                grid.zmin, grid.zmin + 4 * grid.dz, 4,
                basis
            )

            bcs = DomainBoundaries3D(;
                x_min = InflowBoundary(; n0 = 1.0, u0 = (0.8, 0.0, 0.0), T0 = 0.3, B1_ext = (0.0, 0.0, -0.2)),
                x_max = OutflowBoundary(),
                y_min = OutflowBoundary(), y_max = OutflowBoundary(),
                z_min = OutflowBoundary(), z_max = OutflowBoundary()
            )

            ξ = basis.ξ
            for iz in 1:4, iy in 1:4, ix in 1:4, az in 1:4, ay in 1:4, ax in 1:4
                y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (ξ[ay] + 1.0) * grid.dy
                fields.Bx[ax, ay, az, ix, iy, iz] = -0.15 * cos(0.7 * y)
                fields.Bz[ax, ay, az, ix, iy, iz] = -0.2
            end
            pool.f .= 0.02

            dt1 = step!(
                sim; dt = 0.005, n_sub = 4, eta = 0.02, n_floor = 0.05, periodic = false,
                apply_limiter = false, B0x = B0x, B0y = B0y, B0z = B0z, boundary_cond = bcs
            )
            phi_step1 = copy(coupler.solver.phi_solved)
            dt2 = step!(
                sim; dt = 0.005, n_sub = 4, eta = 0.02, n_floor = 0.05, periodic = false,
                apply_limiter = false, B0x = B0x, B0y = B0y, B0z = B0z, boundary_cond = bcs
            )

            @test dt1 == 0.005 && dt2 == 0.005
            @test sim.step == 2
            @test coupler.initialized
            @test coupler.step_counter == 2
            @test all(isfinite, fields.Ex) && all(isfinite, fields.Ey) && all(isfinite, fields.Ez)
            @test all(isfinite, fields.Bx) && all(isfinite, fields.By) && all(isfinite, fields.Bz)
            @test all(isfinite, pool.f)
            cpcp = cross_polar_cap_potential(coupler)
            @test cpcp.north > 0.0
            @test cpcp.south > 0.0
            @test maximum(abs, coupler.solver.phi_solved .- phi_step1) > 0.0
        end
    end
end
