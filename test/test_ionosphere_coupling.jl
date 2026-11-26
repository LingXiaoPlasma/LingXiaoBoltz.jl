using Test
using LinearAlgebra
using StaticArrays
using KernelAbstractions
using LingXiaoBoltz

@isdefined(is_full_tier) || include(joinpath(@__DIR__, "test_utils.jl"))

@testset "3D3V Magnetosphere–Ionosphere Coupling" begin
    backend = CPU()

    @testset "Validation & Error Handling" begin
        @test_throws ArgumentError UniformConductance(0.0, 0.0)
        @test_throws ArgumentError UniformConductance(-1.0, 0.0)
        @test_throws ArgumentError UniformConductance(1.0, Inf)
        @test_throws ArgumentError SolarEUVConductance(; sigma_P_night = 0.0)
        @test_throws ArgumentError SolarEUVConductance(; sun_dir = (0.0, 0.0, 0.0))

        @test_throws ArgumentError IonosphereCoupler(; r_ib = 0.0)
        @test_throws ArgumentError IonosphereCoupler(; r_ib = 1.0, r_iono = 1.5)
        @test_throws ArgumentError IonosphereCoupler(; r_ib = 1.0, r_fac = 0.8)
        @test_throws ArgumentError IonosphereCoupler(; r_ib = 1.0, r_core = 1.0)
        @test_throws ArgumentError IonosphereCoupler(; dipole_moment = (0.0, 0.0, 0.0))
        @test_throws ArgumentError IonosphereCoupler(; n_theta = 3)
        @test_throws ArgumentError IonosphereCoupler(; n_phi = 9)
        @test_throws ArgumentError IonosphereCoupler(; particle_bc = :invalid)
        @test_throws ArgumentError IonosphereCoupler(; n_ib = 0.0)
        @test_throws ArgumentError IonosphereCoupler(; T_ib = -0.1)
        @test_throws ArgumentError IonosphereCoupler(; couple_interval = 0)

        coupler = IonosphereCoupler(; r_ib = 1.0, r_iono = 0.6, dipole_moment = (0.0, 0.0, -5.0))
        # Unsupported dimensions and steppers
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

        # Simultaneous obstacle + ionosphere throws ArgumentError on step!
        sim = Simulation(
            backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (2, 2, 2),
            x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0), z_bounds = (-4.0, 4.0),
            periodic_x = false, periodic_y = false, periodic_z = false,
            ionosphere = coupler
        )
        obs = SphericalObstacle(; radius = 1.0)
        @test_throws ArgumentError step!(sim; dt = 0.005, obstacle = obs)
    end

    @testset "2D Spherical-Shell Elliptic Solver (2nd-Order MMS Convergence)" begin
        # Exact non-axisymmetric potential vanishing at pole (α = 0) and boundary (α = θ_max):
        # Φ(α, φ) = sin²(α) * sin(π * α / θ_max) * (cos(φ) + 0.5 * sin(2φ))
        # Compute analytical RHS -∇_s · (Σ · ∇_s Φ) via finite-precision analytical derivatives.
        function mms_phi(a, p, th_max)
            return sin(a)^2 * sin(pi * a / th_max) * (cos(p) + 0.5 * sin(2 * p))
        end

        function mms_rhs(a, p, th_max, r_iono, s_aa_fn, s_ap_fn, s_pp_fn)
            # High-accuracy 4th-order central finite-difference evaluation of the analytical PDE
            # -1/(R^2 sin(a)) [ ∂_a(sin(a) (s_aa ∂_a Φ + (s_ap/sin(a)) ∂_p Φ))
            #                 + ∂_p(-s_ap ∂_a Φ + (s_pp/sin(a)) ∂_p Φ) ]
            eps_d = 1.0e-5
            f_a(aa, pp) = begin
                dphi_da = (mms_phi(aa + eps_d, pp, th_max) - mms_phi(aa - eps_d, pp, th_max)) / (2 * eps_d)
                dphi_dp = (mms_phi(aa, pp + eps_d, th_max) - mms_phi(aa, pp - eps_d, th_max)) / (2 * eps_d)
                sin(aa) * s_aa_fn(aa, pp) * dphi_da + s_ap_fn(aa, pp) * dphi_dp
            end
            f_p(aa, pp) = begin
                dphi_da = (mms_phi(aa + eps_d, pp, th_max) - mms_phi(aa - eps_d, pp, th_max)) / (2 * eps_d)
                dphi_dp = (mms_phi(aa, pp + eps_d, th_max) - mms_phi(aa, pp - eps_d, th_max)) / (2 * eps_d)
                -s_ap_fn(aa, pp) * dphi_da + (s_pp_fn(aa, pp) / sin(aa)) * dphi_dp
            end
            df_a = (f_a(a + eps_d, p) - f_a(a - eps_d, p)) / (2 * eps_d)
            df_p = (f_p(a, p + eps_d) - f_p(a, p - eps_d)) / (2 * eps_d)
            return -(df_a + df_p) / (r_iono^2 * sin(a))
        end

        function shell_mms_error(n_theta, n_phi; conductance, use_dip_angle)
            r_ib = 2.0
            r_iono = 1.0
            coupler = IonosphereCoupler(;
                r_ib = r_ib, r_iono = r_iono, r_fac = r_ib,
                dipole_moment = (0.0, 0.0, -5.0),
                n_theta = n_theta, n_phi = n_phi,
                theta_max = asin(sqrt(r_iono / r_ib)),
                conductance = conductance,
                use_dip_angle = use_dip_angle,
                neutralize_fac = false,
                rtol = 1.0e-12, maxiter = 2000
            )
            op = LingXiaoBoltz.IonosphereCoupling._build_shell_operator(coupler)
            has_hall = LingXiaoBoltz.IonosphereCoupling._fill_conductance_and_tensor!(
                op, coupler.SigmaP_N, coupler.SigmaH_N, coupler, true, 0.0
            )
            th_max = coupler.theta_max
            dth, dph = op.dtheta, op.dphi

            s_aa_fn(a, p) = begin
                r_hat = SVector(sin(a) * cos(p), sin(a) * sin(p), cos(a))
                sp, _ = LingXiaoBoltz.IonosphereCoupling._eval_conductance(conductance, a, p, r_hat, 0.0)
                if use_dip_angle
                    si = abs(LingXiaoBoltz.IonosphereCoupling._dipole_sin_I(cos(a)))
                    s2 = si * si; c2 = max(0.0, 1.0 - s2)
                    s0 = coupler.sigma_0_ratio * sp
                    return (s0 * sp) / (s0 * s2 + sp * c2)
                end
                return sp
            end
            s_ap_fn(a, p) = begin
                r_hat = SVector(sin(a) * cos(p), sin(a) * sin(p), cos(a))
                sp, sh = LingXiaoBoltz.IonosphereCoupling._eval_conductance(conductance, a, p, r_hat, 0.0)
                if use_dip_angle
                    si = abs(LingXiaoBoltz.IonosphereCoupling._dipole_sin_I(cos(a)))
                    s2 = si * si; c2 = max(0.0, 1.0 - s2)
                    s0 = coupler.sigma_0_ratio * sp
                    return (s0 * sh * si) / (s0 * s2 + sp * c2)
                end
                return sh
            end
            s_pp_fn(a, p) = begin
                r_hat = SVector(sin(a) * cos(p), sin(a) * sin(p), cos(a))
                sp, sh = LingXiaoBoltz.IonosphereCoupling._eval_conductance(conductance, a, p, r_hat, 0.0)
                if use_dip_angle
                    si = abs(LingXiaoBoltz.IonosphereCoupling._dipole_sin_I(cos(a)))
                    s2 = si * si; c2 = max(0.0, 1.0 - s2)
                    s0 = coupler.sigma_0_ratio * sp
                    return sp + (sh * sh * c2) / (s0 * s2 + sp * c2)
                end
                return sp
            end

            phi_exact = zeros(n_theta, n_phi)
            for j in 1:n_phi
                p = (j - 1) * dph
                for i in 1:n_theta
                    a = (i - 0.5) * dth
                    coupler.Jr_N[i, j] = mms_rhs(a, p, th_max, r_iono, s_aa_fn, s_ap_fn, s_pp_fn)
                    phi_exact[i, j] = mms_phi(a, p, th_max)
                end
            end

            n_dof = n_theta * n_phi
            precond = LingXiaoBoltz.IonosphereCoupling._DiagPrecond{Float64}(ones(n_dof))
            rhs_vec = zeros(n_dof)
            sol_vec = zeros(n_dof)
            cg_ws = LingXiaoBoltz.IonosphereCoupling.Krylov.CgWorkspace(n_dof, n_dof, Vector{Float64})
            gmres_ws = LingXiaoBoltz.IonosphereCoupling.Krylov.GmresWorkspace(n_dof, n_dof, Vector{Float64}; memory = 30)

            LingXiaoBoltz.IonosphereCoupling._solve_hemisphere_potential!(
                coupler.Phi_N, coupler.Phi_tot_N, coupler.Jr_N,
                op, precond, rhs_vec, sol_vec, cg_ws, gmres_ws, coupler, has_hall
            )

            # Area-weighted L2 error
            err2 = 0.0
            ref2 = 0.0
            for j in 1:n_phi, i in 1:n_theta
                w = op.sin_c[i] * dth * dph
                err2 += w * (coupler.Phi_N[i, j] - phi_exact[i, j])^2
                ref2 += w * phi_exact[i, j]^2
            end
            return sqrt(err2 / ref2)
        end

        resolutions = is_full_tier() ? ((16, 32), (32, 64), (64, 128)) : ((12, 24), (24, 48), (48, 96))

        # 1. Uniform Pedersen-only (CG path, pure spherical Laplacian)
        errs_cg = [shell_mms_error(nt, np; conductance = UniformConductance(5.0, 0.0), use_dip_angle = false) for (nt, np) in resolutions]
        slope_cg = log2(errs_cg[2] / errs_cg[3])
        @test errs_cg[3] < 5.0e-3
        @test slope_cg >= 1.9

        # 2. Uniform Pedersen + Hall with dipole dip angle (GMRES path, spatially varying Σ_αφ)
        errs_hall = [shell_mms_error(nt, np; conductance = UniformConductance(5.0, 8.0), use_dip_angle = true) for (nt, np) in resolutions]
        slope_hall = log2(errs_hall[2] / errs_hall[3])
        @test errs_hall[3] < 5.0e-3
        @test slope_hall >= 1.85

        # 3. Spatially varying SolarEUVConductance (GMRES path)
        euv = SolarEUVConductance(; sigma_P_day = 8.0, sigma_H_day = 12.0, sigma_P_night = 2.0, sigma_H_night = 1.0)
        errs_euv = [shell_mms_error(nt, np; conductance = euv, use_dip_angle = true) for (nt, np) in resolutions]
        slope_euv = log2(errs_euv[2] / errs_euv[3])
        @test errs_euv[3] < 1.0e-2
        @test slope_euv >= 1.85

        # 4. CustomConductance callback
        custom = CustomConductance((th, ph, t) -> (3.0 + 1.0 * cos(ph) * sin(th), 2.0 + 0.5 * sin(ph) * sin(th)))
        err_custom_1 = shell_mms_error(16, 32; conductance = custom, use_dip_angle = true)
        err_custom_2 = shell_mms_error(32, 64; conductance = custom, use_dip_angle = true)
        @test log2(err_custom_1 / err_custom_2) >= 1.85
    end

    @testset "Dipole Mapping, E_IB · B0 ≡ 0 & Corotation" begin
        Nx, Ny, Nz = 4, 4, 4
        sim = Simulation(
            backend; dim = 3, Nx = Nx, Ny = Ny, Nz = Nz, Nv = (2, 2, 2),
            x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0), z_bounds = (-4.0, 4.0),
            periodic_x = false, periodic_y = false, periodic_z = false
        )
        grid, basis, fields = sim.grid, sim.basis, sim.fields

        # R_I = 0.8 < R_IB = 1.6 (non-trivial dipole gap) with corotation
        omega_rot = 0.25
        M0 = 6.0
        coupler = IonosphereCoupler(;
            r_ib = 1.6, r_iono = 0.8, r_fac = 1.8,
            dipole_moment = (0.0, 0.0, -M0),
            n_theta = 32, n_phi = 64,
            conductance = UniformConductance(5.0, 0.0),
            omega_rot = omega_rot,
            u_max = 10.0
        )

        # Populate non-axisymmetric potential on both hemispheres directly and map to 3D
        cache = LingXiaoBoltz.IonosphereCoupling._get_or_build_cache!(coupler, grid, basis, fields)
        dth, dph = cache.op_N.dtheta, cache.op_N.dphi
        for j in 1:coupler.n_phi, i in 1:coupler.n_theta
            a = (i - 0.5) * dth
            p = (j - 1) * dph
            val = sin(a)^2 * sin(pi * a / coupler.theta_max) * (cos(p) + 0.4 * sin(2 * p))
            coupler.Phi_tot_N[i, j] = val
            coupler.Phi_tot_S[i, j] = -0.8 * val
        end
        LingXiaoBoltz.IonosphereCoupling._map_potential_to_3d!(cache, coupler)

        max_orth_err = 0.0
        n_nonzero = 0
        for idx in eachindex(cache.ib_nodes)
            nd = cache.ib_nodes[idx]
            E = cache.E_ib[idx]
            if norm(E) > 1.0e-12
                n_nonzero += 1
                orth = abs(dot(E, nd.B0)) / (norm(E) * norm(nd.B0))
                max_orth_err = max(max_orth_err, orth)
            end
        end
        @test n_nonzero > 10
        @test max_orth_err < 1.0e-13

        # Pure corotation check: J_r = 0 -> Phi = 0 -> Phi_tot = Φ_corot -> u_E = Ω × r
        fill!(coupler.Phi_N, 0.0)
        fill!(coupler.Phi_S, 0.0)
        corot_fac = -omega_rot * M0 / coupler.r_iono
        for j in 1:coupler.n_phi, i in 1:coupler.n_theta
            s = cache.op_N.sin_c[i]
            coupler.Phi_tot_N[i, j] = corot_fac * s * s
            coupler.Phi_tot_S[i, j] = corot_fac * s * s
        end
        LingXiaoBoltz.IonosphereCoupling._map_potential_to_3d!(cache, coupler)

        max_corot_err = 0.0
        n_checked = 0
        for idx in eachindex(cache.ib_nodes)
            nd = cache.ib_nodes[idx]
            # Check interior nodes where core taper is 1 and safely inside polar cap
            if nd.w_core == 1.0 && nd.alpha_iono < 0.85 * coupler.theta_max && nd.alpha_iono > 2 * dth
                u_exact = omega_rot * nd.r * sin(nd.alpha_node) * nd.phi_hat
                err = norm(cache.u_ib[idx] - u_exact) / max(norm(u_exact), 1.0e-12)
                max_corot_err = max(max_corot_err, err)
                n_checked += 1
            end
        end
        @test n_checked > 5
        @test max_corot_err < 5.0e-3
    end

    @testset "FAC Extraction, Conductance Scaling & Hall Rotation" begin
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

        # Region-1-like magnetic perturbation B1 producing non-zero dawn-dusk J_z = ∂_x B1y - ∂_y B1x:
        # B1x = -y * exp(-r²/3) * (x / 2), B1y = x * exp(-r²/3) * (y / 2) -> Jz = (y/2 - (-x/2))...
        # Simpler: B1x = 0.2 * cos(0.7 * y) * exp(-0.15 * (x² + y² + z²)) -> Jz = -∂_y B1x = 0.14 sin(0.7 y) * ...
        # Odd in y => downward FAC on dawn (y < 0) and upward FAC on dusk (y > 0)!
        ξ = basis.ξ
        for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, az in 1:4, ay in 1:4, ax in 1:4
            x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[ax] + 1.0) * grid.dx
            y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (ξ[ay] + 1.0) * grid.dy
            z = grid.zmin + (iz - 1) * grid.dz + 0.5 * (ξ[az] + 1.0) * grid.dz
            env = exp(-0.12 * (x^2 + y^2))
            fields.Bx[ax, ay, az, ix, iy, iz] = 0.25 * cos(0.7 * y) * env
            fields.By[ax, ay, az, ix, iy, iz] = 0.0
            fields.Bz[ax, ay, az, ix, iy, iz] = 0.0
        end

        # 1. Verify CPCP scales strictly as 1 / Σ_P
        cpcps = Float64[]
        e_norms = Float64[]
        for sp in (1.0, 5.0, 25.0)
            c = IonosphereCoupler(;
                r_ib = 1.4, r_iono = 0.9, r_fac = 1.6,
                dipole_moment = (0.0, 0.0, -5.0),
                n_theta = 20, n_phi = 40,
                conductance = UniformConductance(sp, 0.0)
            )
            update_ionosphere!(c, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
            res = cross_polar_cap_potential(c)
            push!(cpcps, res.cpcp_north)
            push!(e_norms, maximum(norm, c.cache.E_ib))
            @test res.cpcp_north > 0.0
            @test res.cpcp_south > 0.0
        end
        @test isapprox(cpcps[1] / cpcps[2], 5.0; rtol = 1.0e-6)
        @test isapprox(cpcps[2] / cpcps[3], 5.0; rtol = 1.0e-6)
        @test isapprox(e_norms[1] / e_norms[2], 5.0; rtol = 1.0e-6)

        # 2. High-conductance limit approaches conducting (E_IB -> 0)
        c_hi = IonosphereCoupler(;
            r_ib = 1.4, r_iono = 0.9, r_fac = 1.6,
            dipole_moment = (0.0, 0.0, -5.0),
            n_theta = 20, n_phi = 40,
            conductance = UniformConductance(1.0e5, 0.0)
        )
        update_ionosphere!(c_hi, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        @test maximum(norm, c_hi.cache.E_ib) < 1.0e-4 * e_norms[1]

        # 3. Nonzero Hall conductance rotates the potential pattern azimuthally
        c_nohall = IonosphereCoupler(;
            r_ib = 1.4, r_iono = 0.9, r_fac = 1.6,
            dipole_moment = (0.0, 0.0, -5.0),
            n_theta = 20, n_phi = 40,
            conductance = UniformConductance(5.0, 0.0),
            use_dip_angle = true
        )
        c_hall = IonosphereCoupler(;
            r_ib = 1.4, r_iono = 0.9, r_fac = 1.6,
            dipole_moment = (0.0, 0.0, -5.0),
            n_theta = 20, n_phi = 40,
            conductance = UniformConductance(5.0, 10.0),
            use_dip_angle = true
        )
        update_ionosphere!(c_nohall, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        update_ionosphere!(c_hall, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        # Measure azimuthal phase angle of m=1 Fourier mode of Phi_N
        function m1_phase(Phi)
            nt, np = size(Phi)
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
        phase_0 = m1_phase(c_nohall.Phi_N)
        phase_h = m1_phase(c_hall.Phi_N)
        # Dawn (y < 0, φ = 3π/2) has downward FAC -> positive Φ_N; dusk (y > 0, φ = π/2) has upward FAC -> negative Φ_N
        j_dusk = 1 + c_nohall.n_phi ÷ 4         # φ = π/2 (y > 0)
        j_dawn = 1 + 3 * (c_nohall.n_phi ÷ 4)   # φ = 3π/2 (y < 0)
        @test sum(@view c_nohall.Phi_N[:, j_dawn]) > 0.0
        @test sum(@view c_nohall.Phi_N[:, j_dusk]) < 0.0
        # Positive Hall conductance rotates the convection pattern in a definite azimuthal sense
        dphase = atan(sin(phase_h - phase_0), cos(phase_h - phase_0))
        @test abs(dphase) > 0.02
        c_hall_neg = IonosphereCoupler(;
            r_ib = 1.4, r_iono = 0.9, r_fac = 1.6,
            dipole_moment = (0.0, 0.0, -5.0),
            n_theta = 20, n_phi = 40,
            conductance = UniformConductance(5.0, -10.0),
            use_dip_angle = true
        )
        update_ionosphere!(c_hall_neg, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        phase_hn = m1_phase(c_hall_neg.Phi_N)
        dphase_neg = atan(sin(phase_hn - phase_0), cos(phase_hn - phase_0))
        @test sign(dphase) == -sign(dphase_neg)

        # 4. Dipole flux-tube scaling: smaller R_I increases |Jpar_I| via B0(R_I)/B0(r_FAC)
        c_gap1 = IonosphereCoupler(;
            r_ib = 1.4, r_iono = 1.4, r_fac = 1.6,
            dipole_moment = (0.0, 0.0, -5.0), n_theta = 16, n_phi = 32
        )
        c_gap2 = IonosphereCoupler(;
            r_ib = 1.4, r_iono = 0.7, r_fac = 1.6,
            dipole_moment = (0.0, 0.0, -5.0), n_theta = 16, n_phi = 32
        )
        update_ionosphere!(c_gap1, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        update_ionosphere!(c_gap2, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        @test maximum(abs, c_gap2.Jpar_N) > 4.0 * maximum(abs, c_gap1.Jpar_N)

        # 5. BATS-R-US/RIM features: low-latitude FAC cutoff, net-current neutralization, radial B1 damping
        # Low-latitude cells equatorward of asin(sqrt(r_iono/r_fac)*sin(fac_theta_max)) must have Jpar == 0
        @test all(iszero, @view c_nohall.Jpar_N[end, :])

        # Net-current neutralization: adding a constant monopole to active Jr leaves Phi unchanged
        c_neut = IonosphereCoupler(;
            r_ib = 1.4, r_iono = 0.9, r_fac = 1.6,
            dipole_moment = (0.0, 0.0, -5.0), n_theta = 16, n_phi = 32,
            conductance = UniformConductance(5.0, 0.0), neutralize_fac = true
        )
        update_ionosphere!(c_neut, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        phi_orig = copy(c_neut.Phi_N)
        for idx in eachindex(c_neut.Jr_N)
            c_neut.Jr_N[idx] != 0.0 && (c_neut.Jr_N[idx] += 0.5)
        end
        LingXiaoBoltz.IonosphereCoupling._solve_hemisphere_potential!(
            c_neut.Phi_N, c_neut.Phi_tot_N, c_neut.Jr_N,
            c_neut.cache.op_N, c_neut.cache.precond_N, c_neut.cache.rhs_vec, c_neut.cache.sol_vec,
            c_neut.cache.cg_ws, c_neut.cache.gmres_ws, c_neut, false
        )
        @test maximum(abs, c_neut.Phi_N .- phi_orig) < 1.0e-7

        # Radial B1 damping: inside core (chi == 1), B1_r is zeroed while tangential B1_t is preserved
        fields_b = deepcopy(fields)
        fill!(fields_b.Bx, 1.0); fill!(fields_b.By, 0.0); fill!(fields_b.Bz, 0.0)
        apply_ionosphere_fields_3d!(fields_b, c_neut, grid, basis; work = sim.work)
        n_core = 0
        max_rad = 0.0
        max_tang_err = 0.0
        for nd in c_neut.cache.ib_nodes
            if nd.chi >= 0.999
                bvec = SVector(
                    fields_b.Bx[nd.ax, nd.ay, nd.az, nd.ix, nd.iy, nd.iz],
                    fields_b.By[nd.ax, nd.ay, nd.az, nd.ix, nd.iy, nd.iz],
                    fields_b.Bz[nd.ax, nd.ay, nd.az, nd.ix, nd.iy, nd.iz]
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
            # Test dense on P ∈ (2, 3, 5) and sparse on P = 4 to cover both layouts with minimal RAM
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

            coupler = IonosphereCoupler(;
                r_ib = 1.5, r_iono = 1.0, r_fac = 1.6,
                dipole_moment = (0.0, 0.0, -5.0),
                n_theta = 16, n_phi = 32,
                particle_bc = :ionosphere, n_ib = 2.5, T_ib = 0.5, u_max = 1.5
            )
            cache = LingXiaoBoltz.IonosphereCoupling._get_or_build_cache!(coupler, grid, basis, fields)
            # Assign a known non-zero drift velocity to all IB nodes
            u_target = SVector(0.3, -0.2, 0.15)
            fill!(cache.u_ib, u_target)

            apply_ionosphere_particles_3d!(pool, coupler, grid, basis, mgr.n_active)
            compute_moments_3d!(fields, pool, basis, grid, mgr.n_active; n_floor = 1.0e-6)

            # Verify density matches n_ib = 2.5 at IB nodes and velocity is close to u_target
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
                    abs(uz_val - u_target[3])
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
            coupler = IonosphereCoupler(;
                r_ib = 1.2, r_iono = 0.8, r_fac = 1.5,
                dipole_moment = (0.0, 0.0, -5.0),
                n_theta = 16, n_phi = 32,
                conductance = SolarEUVConductance(; sigma_P_day = 8.0, sigma_H_day = 10.0, sigma_P_night = 2.0, sigma_H_night = 1.0),
                omega_rot = 0.05,
                particle_bc = :ionosphere, n_ib = 1.0, T_ib = 0.3,
                couple_interval = 1
            )
            sim = Simulation(
                backend; dim = 3, Nx = 4, Ny = 4, Nz = 4, Nv = (2, 2, 2),
                x_bounds = (-4.0, 4.0), y_bounds = (-4.0, 4.0), z_bounds = (-4.0, 4.0),
                v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                stepper = stepper,
                periodic_x = false, periodic_y = false, periodic_z = false,
                ionosphere = coupler
            )
            grid, basis, pool, fields, mgr = sim.grid, sim.basis, sim.pool, sim.fields, sim.mgr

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

            # Seed non-trivial initial perturbation so FAC is nonzero on step 1
            ξ = basis.ξ
            for iz in 1:4, iy in 1:4, ix in 1:4, az in 1:4, ay in 1:4, ax in 1:4
                y = grid.ymin + (iy - 1) * grid.dy + 0.5 * (ξ[ay] + 1.0) * grid.dy
                fields.Bx[ax, ay, az, ix, iy, iz] = 0.15 * cos(0.7 * y)
                fields.Bz[ax, ay, az, ix, iy, iz] = -0.2
            end
            pool.f .= 0.02

            # Advance 2 steps with apply_limiter = false to verify clean M-I dynamics
            dt1 = step!(
                sim; dt = 0.005, n_sub = 4, eta = 0.02, n_floor = 0.05, periodic = false,
                apply_limiter = false, B0x = B0x, B0y = B0y, B0z = B0z, boundary_cond = bcs
            )
            phi_step1 = copy(coupler.Phi_N)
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
            @test cpcp.cpcp_north > 0.0
            @test cpcp.cpcp_south > 0.0
            # Verify potential actually updates across steps (catches frozen-ionosphere bug)
            @test maximum(abs, coupler.Phi_N .- phi_step1) > 0.0
        end
    end
end
