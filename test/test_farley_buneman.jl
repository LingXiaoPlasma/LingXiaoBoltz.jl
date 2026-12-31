using Test
using LingXiaoBase: gll_nodes_weights
using LingXiaoBoltz
using LingXiaoBoltz: electron_mobility_tensor
using KernelAbstractions
using LinearAlgebra

# ---------------------------------------------------------------------------
# Self-contained exact kinetic-BGK + fluid-electron Farley-Buneman dispersion
# solver via shifted-contour integration + Jacobi continued fraction for plasma_Z(ζ).
# ---------------------------------------------------------------------------

function _faddeeva_w_upper(z::ComplexF64)
    # Exact continued fraction for |z| >= 4 and Taylor/Gauss-Hermite shifted contour for Im(z) >= 0:
    # Here we use direct Jacobi continued fraction for Z(z):
    # w(z) = (i / sqrt(pi)) / (z - 0.5 / (z - 1.0 / (z - 1.5 / (z - ...))))
    if imag(z) >= 1.2 || abs(z) >= 4.5
        cf = zero(ComplexF64)
        for k in 80:-1:1
            cf = (0.5 * k) / (z - cf)
        end
        return (im / sqrt(π)) / (z - cf)
    end
    # Shift contour in t to t - i * c where c = 2.0 (> Im(z)), no pole crossed:
    # i * sqrt(pi) * w(z) = (1/sqrt(pi)) * int_{-inf}^{inf} exp(-(t - i c)^2) / ((t - i c) - z) dt
    c = 2.5
    h = 0.25
    acc = zero(ComplexF64)
    for k in -45:45
        u = k * h
        t = u - im * c
        acc += h * exp(-t * t) / (t - z)
    end
    # Return w(z) = Z(z) / (i * sqrt(pi))
    return (acc / sqrt(π)) / (im * sqrt(π))
end

function _faddeeva_w(z::ComplexF64)
    if imag(z) >= 0.0
        return _faddeeva_w_upper(z)
    else
        # Exact reflection identity: w(-z) = 2 exp(-z^2) - w(z), with Im(-z) > 0
        return 2.0 * exp(-z * z) - _faddeeva_w_upper(-z)
    end
end

plasma_Z(z::ComplexF64) = im * sqrt(π) * _faddeeva_w(z)

function _electron_and_ion_drifts(E0::NTuple{3, Float64}, B0z::Float64, nu_in::Float64, alpha_e::Float64, un::NTuple{3, Float64})
    # u_e0 = u_n - μ_e(B, alpha_e) * (E_0 + u_n × B)
    # u_i0: (nu_in I - (.)×B) (u_i0 - u_n) = E_0 + u_n × B
    unx, uny, unz = un
    fx = E0[1] + uny * B0z
    fy = E0[2] - unx * B0z
    fz = E0[3]
    μe = electron_mobility_tensor(0.0, 0.0, B0z, alpha_e)
    ue0 = (
        unx - (μe[1, 1] * fx + μe[1, 2] * fy + μe[1, 3] * fz),
        uny - (μe[2, 1] * fx + μe[2, 2] * fy + μe[2, 3] * fz),
        unz - (μe[3, 1] * fx + μe[3, 2] * fy + μe[3, 3] * fz),
    )
    inv_di = inv(nu_in^2 + B0z^2)
    ui0 = (
        unx + (nu_in * fx + B0z * fy) * inv_di,
        uny + (-B0z * fx + nu_in * fy) * inv_di,
        unz + fz / nu_in,
    )
    return ue0, ui0
end

function _E0_for_relative_drift(Vd_x::Float64, Vd_y::Float64, B0z::Float64, nu_in::Float64, alpha_e::Float64)
    de = inv(alpha_e^2 + B0z^2)
    di = inv(nu_in^2 + B0z^2)
    # (u_e0 - u_i0)_{x,y} = -(M_e + M_i) * E0_{x,y}
    M = [
        alpha_e * de + nu_in * di   -B0z * de + B0z * di;
        B0z * de - B0z * di          alpha_e * de + nu_in * di
    ]
    E2 = -(M \ [Vd_x, Vd_y])
    return (E2[1], E2[2], 0.0)
end

function _fb_fluid_root(k::Float64, Vd_x::Float64, ui0_x::Float64, ue0_x::Float64, B0z::Float64, nu_in::Float64, alpha_e::Float64, Te::Float64, Tn::Float64)
    mu_eP = alpha_e / (alpha_e^2 + B0z^2)
    # Fluid FB from -i(ω - k u_{e0}) δn - k^2 μ_{eP}(δφ - Te δn) = 0:
    # ω'(ω' + i ν_in) - k^2 (Te + Tn) + i (ω - k u_{e0}) / μ_{eP} = 0, ω' = ω - k u_{i0}
    cs2 = Te + Tn
    c2 = 1.0 + 0.0im
    c1 = (-2.0 * k * ui0_x) + im * (nu_in + 1.0 / mu_eP)
    c0 = (k * ui0_x)^2 - im * nu_in * k * ui0_x - k^2 * cs2 - im * (k * ue0_x) / mu_eP
    disc = sqrt(c1^2 - 4.0 * c2 * c0)
    r1 = (-c1 + disc) / (2.0 * c2)
    r2 = (-c1 - disc) / (2.0 * c2)
    return imag(r1) > imag(r2) ? r1 : r2
end

function _fb_kinetic_bgk_root(k::Float64, ui0_x::Float64, ue0_x::Float64, B0z::Float64, nu_in::Float64, alpha_e::Float64, Te::Float64, Tn::Float64; w_init = nothing)
    mu_eP = alpha_e / (alpha_e^2 + B0z^2)
    vti = sqrt(2.0 * Tn)
    D(w) = begin
        zeta = (w - k * ui0_x + im * nu_in) / (k * vti)
        Z = plasma_Z(zeta)
        zp1 = 1.0 + zeta * Z
        e_fac = Te / Tn - im * (w - k * ue0_x) / (k^2 * mu_eP * Tn)
        return 1.0 + im * (nu_in / (k * vti)) * Z + e_fac * zp1
    end
    w = w_init === nothing ? _fb_fluid_root(k, ue0_x - ui0_x, ui0_x, ue0_x, B0z, nu_in, alpha_e, Te, Tn) : ComplexF64(w_init)
    dw = 1.0e-6
    for _ in 1:40
        f = D(w)
        abs(f) < 1.0e-13 && break
        fp = (D(w + dw) - D(w - dw)) / (2.0 * dw)
        w -= f / fp
    end
    return w
end

# Exact steady Vlasov-BGK equilibrium f_{i0}(v_x, v_y, v_z) by history integral along backward orbits:
# f_{i0}(v) = ∫_0^∞ e^{-s} M_n(v_past(s / nu_in)) ds
function _fb_steady_ion_vdf_factory(E0::NTuple{3, Float64}, B0z::Float64, nu_in::Float64, Tn::Float64)
    # Use transformed variable u = exp(-s) ∈ (0, 1], s = -log(u), ds * exp(-s) = du!
    # Wait: even better, composite Gauss-Legendre in s on [0, 12] + tail gives smooth exponential integrand!
    nodes, weights = gll_nodes_weights(32)
    # Wait: rescale 32-pt GLL on [-1, 1] -> u ∈ [0, 1], s = -log(max(u, 1e-15))
    Ec = complex(E0[1], E0[2])
    E_over_iOm = Ec / (im * B0z)
    inv_2Tn = 1.0 / (2.0 * Tn)
    norm_M = (2π * Tn)^(-1.5)
    return (vx, vy, vz) -> begin
        w0 = complex(vx, vy)
        wd = w0 - E_over_iOm
        acc = 0.0
        @inbounds for j in eachindex(nodes)
            u = 0.5 * (nodes[j] + 1.0)
            u <= 1.0e-15 && continue
            s = -log(u)
            τ = s / nu_in
            wp = wd * exp(im * B0z * τ) + E_over_iOm
            vzp = vz - E0[3] * τ
            arg = (abs2(wp) + vzp * vzp) * inv_2Tn
            if arg < 80.0
                acc += 0.5 * weights[j] * norm_M * exp(-arg)
            end
        end
        return acc
    end
end

function _total_mass_1d(sim)
    return sum(sim.basis.w[a] * 0.5 * sim.grid.dx * sim.fields.n[a, ix] for ix in axes(sim.fields.n, 2), a in eachindex(sim.basis.w))
end

function _total_mass_2d(sim)
    w = sim.basis.w
    P = length(w)
    fac = 0.25 * sim.grid.dx * sim.grid.dy
    tot = 0.0
    @inbounds for iy in axes(sim.fields.n, 4), ix in axes(sim.fields.n, 3), ay in 1:P, ax in 1:P
        tot += fac * w[ax] * w[ay] * sim.fields.n[ax, ay, ix, iy]
    end
    return tot
end

function _total_mass_3d(sim)
    w = sim.basis.w
    P = length(w)
    fac = 0.125 * sim.grid.dx * sim.grid.dy * sim.grid.dz
    tot = 0.0
    @inbounds for iz in axes(sim.fields.n, 6), iy in axes(sim.fields.n, 5), ix in axes(sim.fields.n, 4), az in 1:P, ay in 1:P, ax in 1:P
        tot += fac * w[ax] * w[ay] * w[az] * sim.fields.n[ax, ay, az, ix, iy, iz]
    end
    return tot
end

function _fill_maxwellian!(sim, n_fn, u_fn, T_fn)
    grid = sim.grid
    pool = sim.pool
    coords = pool.block_coords
    bx = sim.basis.ξ
    pv = size(pool.f, 1)
    bv = LingXiaoBoltz.BasisGLL.gll_basis(Val(pv), eltype(pool.f)).ξ
    Px = length(bx)
    nd = ndims(pool.f) - 4

    for b in 1:sim.mgr.n_active
        ivx, ivy, ivz = coords[nd + 1, b], coords[nd + 2, b], coords[nd + 3, b]
        if nd == 1
            ix = coords[1, b]
            for α in 1:Px
                x = grid.xmin + grid.dx * ((ix - 1) + 0.5 * (bx[α] + 1))
                n0 = n_fn(x); u0 = u_fn(x); T0 = T_fn(x)
                norm = n0 / ((2π * T0)^1.5)
                for δ in 1:pv, γ in 1:pv, β in 1:pv
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (bv[β] + 1))
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (bv[γ] + 1))
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (bv[δ] + 1))
                    pool.f[β, γ, δ, α, b] = norm * exp(-((vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2) / (2T0))
                end
            end
        elseif nd == 2
            ix, iy = coords[1, b], coords[2, b]
            for ay in 1:Px, ax in 1:Px
                x = grid.xmin + grid.dx * ((ix - 1) + 0.5 * (bx[ax] + 1))
                y = grid.ymin + grid.dy * ((iy - 1) + 0.5 * (bx[ay] + 1))
                n0 = n_fn(x, y); u0 = u_fn(x, y); T0 = T_fn(x, y)
                norm = n0 / ((2π * T0)^1.5)
                for δ in 1:pv, γ in 1:pv, β in 1:pv
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (bv[β] + 1))
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (bv[γ] + 1))
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (bv[δ] + 1))
                    pool.f[β, γ, δ, ax, ay, b] = norm * exp(-((vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2) / (2T0))
                end
            end
        else
            ix, iy, iz = coords[1, b], coords[2, b], coords[3, b]
            for az in 1:Px, ay in 1:Px, ax in 1:Px
                x = grid.xmin + grid.dx * ((ix - 1) + 0.5 * (bx[ax] + 1))
                y = grid.ymin + grid.dy * ((iy - 1) + 0.5 * (bx[ay] + 1))
                z = grid.zmin + grid.dz * ((iz - 1) + 0.5 * (bx[az] + 1))
                n0 = n_fn(x, y, z); u0 = u_fn(x, y, z); T0 = T_fn(x, y, z)
                norm = n0 / ((2π * T0)^1.5)
                for δ in 1:pv, γ in 1:pv, β in 1:pv
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (bv[β] + 1))
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (bv[γ] + 1))
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (bv[δ] + 1))
                    pool.f[β, γ, δ, ax, ay, az, b] = norm * exp(-((vx - u0[1])^2 + (vy - u0[2])^2 + (vz - u0[3])^2) / (2T0))
                end
            end
        end
    end
    return nothing
end

function _ion_temperature_1d(sim, ix_cell::Int, α::Int)
    bv = LingXiaoBoltz.BasisGLL.gll_basis(Val(size(sim.pool.f, 1)), Float64)
    w = bv.w
    ξ = bv.ξ
    grid = sim.grid
    coords = sim.pool.block_coords
    Pv = length(w)
    vol = 0.125 * grid.dv[1] * grid.dv[2] * grid.dv[3]
    n_loc = sim.fields.n[α, ix_cell]
    ux = sim.fields.ux[α, ix_cell]; uy = sim.fields.uy[α, ix_cell]; uz = sim.fields.uz[α, ix_cell]
    ke = 0.0
    for b in 1:sim.mgr.n_active
        coords[1, b] == ix_cell || continue
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
            vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
            dv2 = (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2
            ke += vol * w[β] * w[γ] * w[δ] * sim.pool.f[β, γ, δ, α, b] * dv2
        end
    end
    return ke / (3.0 * n_loc)
end

@testset "Farley-Buneman & Fixed-Neutral BGK" begin
    @testset "1. Fixed-neutral BGK operator: mass, relaxation, stiffness & steady drift" begin
        # 1a. Local mass conservation across 1D/2D/3D and P in 2:5 + decoupled Pv
        un_target = (0.35, -0.2, 0.1)
        Tn_target = 0.3
        op = BGKCollisionOperator(nu = 5.0, Tn = Tn_target, un = un_target)

        for P_deg in (2, 3, 4, 5)
            sim1 = Simulation(
                CPU(); dim = 1, Nx = 4, Nv = (4, 4, 4),
                x_bounds = (0.0, 2π), v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
                P = P_deg, stepper = :ssprk3, collisions = op
            )
            _fill_maxwellian!(
                sim1,
                x -> 1.0 + 0.3 * sin(x),
                x -> (-0.4 + 0.15 * cos(x), 0.25, -0.15),
                x -> 0.55 + 0.1 * cos(x)
            )
            compute_moments!(sim1.fields, sim1.pool, sim1.basis, sim1.grid, sim1.mgr.n_active)
            n_before = copy(sim1.fields.n)
            bgk_collision_step!(sim1.pool, sim1.basis, sim1.grid, sim1.mgr, 0.25; op = op, work = sim1.work)
            compute_moments!(sim1.fields, sim1.pool, sim1.basis, sim1.grid, sim1.mgr.n_active)
            @test maximum(abs.(sim1.fields.n .- n_before)) < 1.0e-13
        end

        for (dim, kw) in (
                (2, (; Nx = 2, Ny = 2, Nv = (3, 3, 3), y_bounds = (0.0, 2π), P = 3, Pv = 3)),
                (3, (; Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π), P = 4, Pv = 3)),
            )
            sim = Simulation(
                CPU(); dim = dim, x_bounds = (0.0, 2π),
                v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
                stepper = :ssprk3, collisions = op, kw...
            )
            if dim == 2
                _fill_maxwellian!(sim, (x, y) -> 1.0 + 0.25 * cos(x) * sin(y), (x, y) -> (-0.3, 0.2, 0.0), (x, y) -> 0.5)
                compute_moments_2d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
            else
                _fill_maxwellian!(sim, (x, y, z) -> 1.0 + 0.2 * sin(x + y - z), (x, y, z) -> (-0.3, 0.2, -0.1), (x, y, z) -> 0.5)
                compute_moments_3d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
            end
            n_before = copy(sim.fields.n)
            bgk_collision_step!(sim.pool, sim.basis, sim.grid, sim.mgr, 0.3; op = op, work = sim.work)
            if dim == 2
                compute_moments_2d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
            else
                compute_moments_3d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
            end
            @test maximum(abs.(sim.fields.n .- n_before)) < 1.0e-13
        end

        # 1b. Relaxation toward fixed neutral (u_n, T_n) (not ion's own u_i(0), T_i(0))
        sim_rel = Simulation(
            CPU(); dim = 1, Nx = 2, Nv = (8, 8, 8),
            x_bounds = (0.0, 2.0), v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
            P = 4, stepper = :ssprk3, collisions = op
        )
        _fill_maxwellian!(sim_rel, x -> 1.0 + 0.2 * sin(π * x), x -> (-0.5, 0.4, -0.25), x -> 0.6)
        compute_moments!(sim_rel.fields, sim_rel.pool, sim_rel.basis, sim_rel.grid, sim_rel.mgr.n_active)
        ux0 = copy(sim_rel.fields.ux); uy0 = copy(sim_rel.fields.uy); uz0 = copy(sim_rel.fields.uz)
        bgk_collision_step!(sim_rel.pool, sim_rel.basis, sim_rel.grid, sim_rel.mgr, 0.5; op = op, work = sim_rel.work)
        compute_moments!(sim_rel.fields, sim_rel.pool, sim_rel.basis, sim_rel.grid, sim_rel.mgr.n_active)
        decay = exp(-op.nu * 0.5)
        @test maximum(abs.(sim_rel.fields.ux .- (decay .* ux0 .+ (1 - decay) * un_target[1]))) < 1.0e-4
        @test maximum(abs.(sim_rel.fields.uy .- (decay .* uy0 .+ (1 - decay) * un_target[2]))) < 1.0e-4
        @test maximum(abs.(sim_rel.fields.uz .- (decay .* uz0 .+ (1 - decay) * un_target[3]))) < 1.0e-4

        # 1c. Extreme stiffness: nu * dt = 1e3 >> 1e-3 explicit limit
        op_stiff = BGKCollisionOperator(nu = 1.0e4, Tn = Tn_target, un = un_target)
        bgk_collision_step!(sim_rel.pool, sim_rel.basis, sim_rel.grid, sim_rel.mgr, 0.1; op = op_stiff, work = sim_rel.work)
        @test all(isfinite, sim_rel.pool.f)
        @test minimum(sim_rel.pool.f) >= -1.0e-15
        compute_moments!(sim_rel.fields, sim_rel.pool, sim_rel.basis, sim_rel.grid, sim_rel.mgr.n_active)
        @test maximum(abs.(sim_rel.fields.ux .- un_target[1])) < 1.0e-4
        @test maximum(abs.(sim_rel.fields.uy .- un_target[2])) < 1.0e-4
        @test abs(_ion_temperature_1d(sim_rel, 1, 2) - Tn_target) < 1.0e-3

        # 1d. Steady ion Pedersen/Hall drift in uniform (E_0, B_0) with non-zero neutral wind u_n
        nu_drift = 20.0
        B0z_val = 1.0
        un_drift = (0.12, -0.08, 0.05)
        E0_drift = (0.3, 0.5, -0.06)
        op_drift = BGKCollisionOperator(nu = nu_drift, Tn = 0.25, un = un_drift)
        sim_drift = Simulation(
            CPU(); dim = 1, Nx = 2, Nv = (8, 8, 8),
            x_bounds = (0.0, 1.0), v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.5, 3.5)),
            Bx = 0.0, E0 = E0_drift, stepper = :vlasov_rk3, collisions = op_drift
        )
        sim_drift.fields.Bz .= B0z_val
        _fill_maxwellian!(sim_drift, x -> 1.0, x -> un_drift, x -> 0.25)
        for _ in 1:50
            step!(sim_drift; dt = 0.01, apply_limiter = false)
        end
        compute_moments!(sim_drift.fields, sim_drift.pool, sim_drift.basis, sim_drift.grid, sim_drift.mgr.n_active)
        inv_d = inv(nu_drift^2 + B0z_val^2)
        E_eff_x = E0_drift[1] + un_drift[2] * B0z_val
        E_eff_y = E0_drift[2] - un_drift[1] * B0z_val
        ux_analytic = un_drift[1] + (nu_drift * E_eff_x + B0z_val * E_eff_y) * inv_d
        uy_analytic = un_drift[2] + (-B0z_val * E_eff_x + nu_drift * E_eff_y) * inv_d
        uz_analytic = un_drift[3] + E0_drift[3] / nu_drift
        @test maximum(abs.(sim_drift.fields.ux .- ux_analytic)) < 2.0e-4
        @test maximum(abs.(sim_drift.fields.uy .- uy_analytic)) < 2.0e-4
        @test maximum(abs.(sim_drift.fields.uz .- uz_analytic)) < 2.0e-4

        # 1e. Stiff coupled ETD2RK step! mass conservation & positivity on bimodal non-Maxwellian state
        function _fill_bimodal_1d!(f, block_coords, xmin, dx, vmin, dv, ξ, n_active, ::Type{FT_s}) where {FT_s}
            @inbounds for b in 1:n_active
                ix = block_coords[1, b]
                ivx = block_coords[2, b]; ivy = block_coords[3, b]; ivz = block_coords[4, b]
                for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
                    x = xmin + (ix - 1) * dx + FT_s(0.5) * dx * (ξ[α] + one(FT_s))
                    vx = vmin[1] + (ivx - 1) * dv[1] + FT_s(0.5) * dv[1] * (ξ[β] + one(FT_s))
                    vy = vmin[2] + (ivy - 1) * dv[2] + FT_s(0.5) * dv[2] * (ξ[γ] + one(FT_s))
                    vz = vmin[3] + (ivz - 1) * dv[3] + FT_s(0.5) * dv[3] * (ξ[δ] + one(FT_s))
                    n_loc = 1.0 + 0.25 * sin(Float64(x))
                    g1 = exp(-((Float64(vx) - 1.3)^2 + Float64(vy)^2 + Float64(vz)^2) / 0.25)
                    g2 = exp(-((Float64(vx) + 1.1)^2 + Float64(vy)^2 + Float64(vz)^2) / 0.3)
                    f[β, γ, δ, α, b] = FT_s(n_loc * 0.5 * (g1 + g2))
                end
            end
            return nothing
        end

        for (FT_s, z_list, tol_m) in (
                (Float64, (0.0, 10.0, 1.0e12), 1.0e-11),
                (Float32, (0.0, 1.0e4), 5.0e-5),
            )
            dt_s = FT_s(1.0e-4)
            for z_val in z_list, lim_flag in (false, true)
                op_s = BGKCollisionOperator(nu = z_val / Float64(dt_s), Tn = 0.1, un = (0.1, -0.05, 0.0))
                sim_s = Simulation(
                    CPU(); FT = FT_s, FTF = FT_s, dim = 1, Nx = 4, Nv = (6, 4, 4),
                    x_bounds = (0.0, 2π), v_bounds = ((-5.0, 5.0), (-4.0, 4.0), (-4.0, 4.0)),
                    Bx = 0.0, Te = 0.25, electron_mass = 0.01, nu_en = 10.0,
                    E0 = (0.0, 0.4, 0.0), collisions = op_s, stepper = :quasineutral
                )
                sim_s.fields.Bz .= one(FT_s)
                p = sim_s.pool; g = sim_s.grid; ξ = sim_s.basis.ξ
                _fill_bimodal_1d!(p.f, p.block_coords, g.xmin, g.dx, g.vmin, g.dv, ξ, sim_s.mgr.n_active, FT_s)
                compute_moments!(sim_s.fields, p, sim_s.basis, g, sim_s.mgr.n_active)
                m0 = _total_mass_1d(sim_s)
                for _ in 1:3
                    step!(sim_s; dt = dt_s, apply_limiter = lim_flag)
                end
                compute_moments!(sim_s.fields, p, sim_s.basis, g, sim_s.mgr.n_active)
                m1 = _total_mass_1d(sim_s)
                @test abs(m1 - m0) / m0 < tol_m
                @test all(isfinite, p.f)
                if lim_flag
                    @test minimum(p.f) >= zero(FT_s)
                end
            end
        end

        # 1f. compute_vlasov_dt(sim) and run_simulation!(sim) end-to-end driver check
        op_drv = BGKCollisionOperator(nu = 15.0, Tn = 0.25, un = (0.05, 0.0, 0.0))
        sim_drv = Simulation(
            CPU(); dim = 1, Nx = 4, Nv = (6, 6, 6),
            x_bounds = (0.0, 2π), v_bounds = ((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5)),
            Bx = 0.0, Te = 0.25, electron_mass = 0.01, nu_en = 10.0,
            E0 = (0.0, 0.4, 0.0), collisions = op_drv, stepper = :quasineutral, periodic_v = true
        )
        sim_drv.fields.Bz .= 1.0
        _fill_maxwellian!(sim_drv, x -> 1.0 + 0.1 * sin(x), x -> (0.05, 0.0, 0.0), x -> 0.25)
        compute_moments!(sim_drv.fields, sim_drv.pool, sim_drv.basis, sim_drv.grid, sim_drv.mgr.n_active)
        dt_drv = compute_vlasov_dt(sim_drv)
        @test dt_drv > 0.0 && isfinite(dt_drv)
        m0_drv = _total_mass_1d(sim_drv)
        run_simulation!(sim_drv; tspan = (0.0, 3 * dt_drv), show_timer = false, verbose = false, apply_limiter = false)
        @test sim_drv.step == 3
        @test isapprox(sim_drv.t, 3 * dt_drv; rtol = 1.0e-12)
        compute_moments!(sim_drv.fields, sim_drv.pool, sim_drv.basis, sim_drv.grid, sim_drv.mgr.n_active)
        @test abs(_total_mass_1d(sim_drv) - m0_drv) / m0_drv < 1.0e-12

        dt_half = compute_vlasov_dt(sim_drv; c_cfl = 0.5 * sim_drv.cfl)
        @test isapprox(dt_half, 0.5 * compute_vlasov_dt(sim_drv); rtol = 1.0e-14)
        sim_cfl = Simulation(
            CPU(); dim = 1, Nx = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 2π), v_bounds = ((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5)),
            Bx = 0.0, Te = 0.25, electron_mass = 0.01, nu_en = 10.0,
            E0 = (0.0, 0.4, 0.0), collisions = op_drv, stepper = :quasineutral, periodic_v = true
        )
        sim_cfl.fields.Bz .= 1.0
        _fill_maxwellian!(sim_cfl, x -> 1.0 + 0.1 * sin(x), x -> (0.05, 0.0, 0.0), x -> 0.25)
        compute_moments!(sim_cfl.fields, sim_cfl.pool, sim_cfl.basis, sim_cfl.grid, sim_cfl.mgr.n_active)
        dt_c0 = compute_vlasov_dt(sim_cfl)
        run_simulation!(sim_cfl; tspan = (0.0, 0.9 * dt_c0), cfl = 0.5 * sim_cfl.cfl, show_timer = false, verbose = false, apply_limiter = false)
        @test sim_cfl.step == 2

        # 1g. Stiff z = 20.0 (nu = 2000, dt = 0.01) 2D3V and 3D3V :quasineutral + BGK step! conservation
        op_stiff_md = BGKCollisionOperator(nu = 2000.0, Tn = 0.25, un = (0.05, -0.04, 0.0))
        for dim in (2, 3)
            kw_s = dim == 2 ?
                (; Nx = 2, Ny = 2, Nv = (2, 2, 2), x_bounds = (0.0, 2π), y_bounds = (0.0, 2π)) :
                (; Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2), x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π))
            sim_md = Simulation(
                CPU(); dim = dim, v_bounds = ((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5)),
                Te = 0.25, electron_mass = 0.01, nu_en = 10.0, E0 = (0.0, 0.4, 0.0),
                collisions = op_stiff_md, stepper = :quasineutral, periodic_v = true, kw_s...
            )
            sim_md.fields.Bz .= 1.0
            if dim == 2
                _fill_maxwellian!(sim_md, (x, y) -> 1.0 + 0.1 * sin(x) * cos(y), (x, y) -> (0.2, -0.1, 0.0), (x, y) -> 0.35)
                compute_moments_2d!(sim_md.fields, sim_md.pool, sim_md.basis, sim_md.grid, sim_md.mgr.n_active)
                m0_md = _total_mass_2d(sim_md)
                step!(sim_md; dt = 0.01, apply_limiter = false)
                compute_moments_2d!(sim_md.fields, sim_md.pool, sim_md.basis, sim_md.grid, sim_md.mgr.n_active)
                @test abs(_total_mass_2d(sim_md) - m0_md) / m0_md < 1.0e-12
            else
                _fill_maxwellian!(sim_md, (x, y, z) -> 1.0 + 0.1 * sin(x) * cos(y) * cos(z), (x, y, z) -> (0.2, -0.1, 0.05), (x, y, z) -> 0.35)
                compute_moments_3d!(sim_md.fields, sim_md.pool, sim_md.basis, sim_md.grid, sim_md.mgr.n_active)
                m0_md = _total_mass_3d(sim_md)
                step!(sim_md; dt = 0.01, apply_limiter = false)
                compute_moments_3d!(sim_md.fields, sim_md.pool, sim_md.basis, sim_md.grid, sim_md.mgr.n_active)
                @test abs(_total_mass_3d(sim_md) - m0_md) / m0_md < 1.0e-12
            end
            @test all(isfinite, sim_md.fields.Ex) && all(isfinite, sim_md.pool.f)
        end

        # 1h. BGKCollisionOperator(nu = 0.0) preserves bitwise SSP-RK3 order; Float32 avoids z overflow
        sim_z0_ref = Simulation(CPU(); dim = 1, Nx = 4, Nv = (3, 3, 3), x_bounds = (0.0, 2π), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)), Te = 0.25)
        sim_z0_bgk = Simulation(CPU(); dim = 1, Nx = 4, Nv = (3, 3, 3), x_bounds = (0.0, 2π), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)), Te = 0.25, collisions = BGKCollisionOperator(nu = 0.0, Tn = 0.25))
        _fill_maxwellian!(sim_z0_ref, x -> 1.0 + 0.15 * sin(x), x -> (0.1, -0.05, 0.0), x -> 0.3)
        copyto!(sim_z0_bgk.pool.f, sim_z0_ref.pool.f)
        step!(sim_z0_ref; dt = 0.01, apply_limiter = false)
        step!(sim_z0_bgk; dt = 0.01, apply_limiter = false)
        @test sim_z0_bgk.pool.f == sim_z0_ref.pool.f

        sim_f32_a = Simulation(CPU(); FT = Float32, FTF = Float32, dim = 1, Nx = 4, Nv = (3, 3, 3), x_bounds = (0.0, 2π), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)), Te = 0.25, collisions = BGKCollisionOperator(nu = 1.0e10, Tn = 0.25))
        sim_f32_b = Simulation(CPU(); FT = Float32, FTF = Float32, dim = 1, Nx = 4, Nv = (3, 3, 3), x_bounds = (0.0, 2π), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)), Te = 0.25, collisions = BGKCollisionOperator(nu = 1.0e39, Tn = 0.25))
        sim_f32_ref = Simulation(CPU(); FT = Float32, FTF = Float32, dim = 1, Nx = 4, Nv = (3, 3, 3), x_bounds = (0.0, 2π), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)), Te = 0.25, collisions = BGKCollisionOperator(nu = 1.0, Tn = 0.25))
        _fill_maxwellian!(sim_f32_a, x -> 1.0 + 0.1 * cos(x), x -> (0.2, 0.0, 0.0), x -> 0.4)
        f_f32_init = copy(sim_f32_a.pool.f)
        copyto!(sim_f32_b.pool.f, f_f32_init)
        copyto!(sim_f32_ref.pool.f, f_f32_init)
        step!(sim_f32_a; dt = 1.0f-10, apply_limiter = false)
        step!(sim_f32_b; dt = 1.0f-39, apply_limiter = false)
        bgk_collision_step!(sim_f32_ref.pool, sim_f32_ref.basis, sim_f32_ref.grid, sim_f32_ref.mgr, 1.0f0; op = sim_f32_ref.metadata["collisions"])
        # With op.nu * Float64(dt) == 1.0, Float32 relaxation matches finite z=1 (no Inf32 snap to M_n)
        @test all(isfinite, sim_f32_b.pool.f)
        @test maximum(abs.(sim_f32_b.pool.f .- sim_f32_a.pool.f)) < 1.0e-5
        @test maximum(abs.(sim_f32_b.pool.f .- sim_f32_ref.pool.f)) < 1.0e-5

        # Sub-Float32-min dt (1e-46) * nu (1e46) == 1.0 must not flush dt to 0.0f0 in step! or bgk_collision_step!
        sim_sub_qn = Simulation(
            CPU(); FT = Float32, FTF = Float32, dim = 1, Nx = 4, Nv = (3, 3, 3),
            x_bounds = (0.0, 2π), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            Te = 0.25, electron_mass = 0.01, nu_en = 5.0, stepper = :quasineutral,
            collisions = BGKCollisionOperator(nu = 1.0e46, Tn = 0.25)
        )
        sim_sub_ss = Simulation(
            CPU(); FT = Float32, FTF = Float32, dim = 1, Nx = 4, Nv = (3, 3, 3),
            x_bounds = (0.0, 2π), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            Te = 0.25, collisions = BGKCollisionOperator(nu = 1.0e46, Tn = 0.25)
        )
        sim_sub_bgk = Simulation(
            CPU(); FT = Float32, FTF = Float32, dim = 1, Nx = 4, Nv = (3, 3, 3),
            x_bounds = (0.0, 2π), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            Te = 0.25, collisions = BGKCollisionOperator(nu = 1.0e46, Tn = 0.25)
        )
        copyto!(sim_sub_qn.pool.f, f_f32_init)
        copyto!(sim_sub_ss.pool.f, f_f32_init)
        copyto!(sim_sub_bgk.pool.f, f_f32_init)
        step!(sim_sub_qn; dt = 1.0e-46, apply_limiter = false)
        step!(sim_sub_ss; dt = 1.0e-46, apply_limiter = false)
        bgk_collision_step!(sim_sub_bgk.pool, sim_sub_bgk.basis, sim_sub_bgk.grid, sim_sub_bgk.mgr, 1.0e-46; op = sim_sub_bgk.metadata["collisions"])
        @test maximum(abs.(sim_sub_qn.pool.f .- sim_f32_ref.pool.f)) < 1.0e-5
        @test maximum(abs.(sim_sub_ss.pool.f .- sim_f32_ref.pool.f)) < 1.0e-5
        @test maximum(abs.(sim_sub_bgk.pool.f .- sim_f32_ref.pool.f)) < 1.0e-5

        # Float32 small-z ETD2RK non-cancellation of (1 - phi1) * dn1 and (0.5 - phi2) * dn1
        z_tiny = 1.0e-8
        op_tiny = BGKCollisionOperator(nu = z_tiny, Tn = 0.25)
        sim_tiny_32 = Simulation(CPU(); FT = Float32, FTF = Float32, dim = 1, Nx = 4, Nv = (3, 3, 3), x_bounds = (0.0, 2π), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)), Te = 0.25, collisions = op_tiny)
        sim_tiny_64 = Simulation(CPU(); FT = Float64, FTF = Float64, dim = 1, Nx = 4, Nv = (3, 3, 3), x_bounds = (0.0, 2π), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)), Te = 0.25, collisions = op_tiny)
        _fill_maxwellian!(sim_tiny_64, x -> 1.0, x -> (0.0, 0.0, 0.0), x -> 0.25)
        sim_tiny_32.pool.f .= Float32.(sim_tiny_64.pool.f)
        f0_32 = copy(sim_tiny_32.pool.f)
        f1_32 = similar(f0_32)
        fe_32 = f0_32 .+ 1.0f4 .* f0_32 # huge d1 so (1 - phi1(1e-8)) * dn1 ~ 5e-5 > eps(Float32)
        f0_64 = copy(sim_tiny_64.pool.f)
        f1_64 = similar(f0_64)
        fe_64 = f0_64 .+ 1.0e4 .* f0_64
        LingXiaoBoltz.NeutralBGK.bgk_etd2rk_stage1!(f1_32, f0_32, fe_32, sim_tiny_32.pool, sim_tiny_32.basis, sim_tiny_32.grid, sim_tiny_32.mgr, z_tiny, op_tiny, sim_tiny_32.work)
        LingXiaoBoltz.NeutralBGK.bgk_etd2rk_stage1!(f1_64, f0_64, fe_64, sim_tiny_64.pool, sim_tiny_64.basis, sim_tiny_64.grid, sim_tiny_64.mgr, z_tiny, op_tiny, sim_tiny_64.work)
        @test maximum(abs.(Float64.(f1_32 .- fe_32) .- (f1_64 .- fe_64))) < 2.0e-6
        @test maximum(abs.(Float64.(f0_32) .- f0_64)) / maximum(abs, f0_64) < 1.0e-6
    end

    @testset "2. Electron mobility tensor, collisional Ohm & validation" begin
        B = (0.3, -0.4, 1.1)
        alpha_e = 0.07
        μ = electron_mobility_tensor(B..., alpha_e)
        A_op = alpha_e * Matrix{Float64}(I, 3, 3) + [0.0 B[3] -B[2]; -B[3] 0.0 B[1]; B[2] -B[1] 0.0]
        # (alpha_e I + (.)×B) * v == [alpha v1 + v2 B3 - v3 B2; ...], so Matrix rows = alpha δ_ij + ε_ikj B_k!
        for k in 1:3
            e_vec = Float64[i == k ? 1.0 : 0.0 for i in 1:3]
            w = μ * e_vec
            F_rec = alpha_e .* w .+ cross(w, collect(B))
            @test maximum(abs.(F_rec .- e_vec)) < 1.0e-14
        end
        # Special case B = (0, 0, B0): parallel = 1/alpha_e, Pedersen = alpha_e/(alpha_e^2 + B0^2), Hall = B0/(alpha_e^2 + B0^2)
        μz = electron_mobility_tensor(0.0, 0.0, 2.0, 0.1)
        @test μz[3, 3] ≈ 1.0 / 0.1 atol = 1.0e-14
        @test μz[1, 1] ≈ 0.1 / (0.01 + 4.0) atol = 1.0e-14
        @test μz[2, 1] ≈ 2.0 / (0.01 + 4.0) atol = 1.0e-14
        @test μz[1, 2] ≈ -μz[2, 1] atol = 1.0e-14

        # Ohm's law round-trip across 1D/2D/3D with nu_en > 0, un != 0
        me = 0.01
        nu_en = 7.5
        αe = me * nu_en
        un_t = (0.2, -0.35, 0.15)
        for dim in (1, 2, 3)
            kw = dim == 1 ? (; Nx = 6, x_bounds = (0.0, 2π)) :
                dim == 2 ? (; Nx = 4, Ny = 4, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π)) :
                (; Nx = 3, Ny = 3, Nz = 3, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π))
            sim = Simulation(
                CPU(); dim = dim, Nv = (2, 2, 2),
                v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                Bx = dim == 1 ? 0.4 : 1.0,
                Te = 0.3, electron_mass = me, nu_en = nu_en, un = un_t,
                stepper = :ssprk3, kw...
            )
            sim.fields.n .= 1.2
            sim.fields.ux .= 0.3; sim.fields.uy .= -0.25; sim.fields.uz .= 0.1
            sim.fields.By .= -0.15; sim.fields.Bz .= 0.9
            if dim == 1
                compute_ohm_electric_field!(
                    sim.fields, sim.basis, sim.grid.dx_inv;
                    Te = 0.3, electron_mass = me, nu_en = nu_en, un = un_t, work = sim.work
                )
            elseif dim == 2
                sim.fields.Bx .= 0.4
                compute_ohm_electric_field_2d!(
                    sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv;
                    Te = 0.3, electron_mass = me, nu_en = nu_en, un = un_t, work = sim.work
                )
            else
                sim.fields.Bx .= 0.4
                compute_ohm_electric_field_3d!(
                    sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv, sim.grid.dz_inv;
                    Te = 0.3, electron_mass = me, nu_en = nu_en, un = un_t, work = sim.work
                )
            end
            # Uniform fields/density -> J = 0 -> u_e = u_i, so E = -u_i × B - α_e * (u_i - u_n)
            u_vec = [0.3, -0.25, 0.1]
            b_vec = [0.4, -0.15, 0.9]
            E_ref = -cross(u_vec, b_vec) .- αe .* (u_vec .- collect(un_t))
            @test maximum(abs.(sim.fields.Ex .- E_ref[1])) < 1.0e-13
            @test maximum(abs.(sim.fields.Ey .- E_ref[2])) < 1.0e-13
            @test maximum(abs.(sim.fields.Ez .- E_ref[3])) < 1.0e-13
        end

        # Non-uniform 1D/2D/3D Ohm's law with J = curl(B) != 0, grad(n) != 0, nu_en > 0, un != 0
        # Catches swapped derivative signs, missing α_e * J/n or ∇Pe/n signs, and Hall terms.
        Te_nu = 0.3
        let me = me, nu_en = nu_en, αe = αe, un_t = un_t
            # 1D non-uniform
            sim1 = Simulation(
                CPU(); dim = 1, Nx = 24, Nv = (2, 2, 2), x_bounds = (0.0, 2π),
                Bx = 0.25, Te = Te_nu, electron_mass = me, nu_en = nu_en, un = un_t
            )
            f1 = sim1.fields
            ex1 = similar(f1.Ex); ey1 = similar(f1.Ey); ez1 = similar(f1.Ez)
            @inbounds for ix in 1:24, ax in 1:4
                x = (ix - 1) * sim1.grid.dx + 0.5 * sim1.grid.dx * (sim1.basis.ξ[ax] + 1)
                nv = 1.0 + 0.25 * cos(x); dnx = -0.25 * sin(x)
                bx = 0.25; by = 0.2 + 0.15 * sin(x); bz = 1.0 + 0.2 * cos(x)
                jx = 0.0; jy = 0.2 * sin(x); jz = 0.15 * cos(x)
                uxv = 0.2 + 0.1 * sin(x); uyv = -0.15 * cos(x); uzv = 0.08 * sin(x)
                f1.n[ax, ix] = nv; f1.By[ax, ix] = by; f1.Bz[ax, ix] = bz
                f1.ux[ax, ix] = uxv; f1.uy[ax, ix] = uyv; f1.uz[ax, ix] = uzv
                ue = [uxv - jx / nv, uyv - jy / nv, uzv - jz / nv]
                Er = -cross(ue, [bx, by, bz]) .- [Te_nu * dnx / nv, 0.0, 0.0] .- αe .* (ue .- collect(un_t))
                ex1[ax, ix] = Er[1]; ey1[ax, ix] = Er[2]; ez1[ax, ix] = Er[3]
            end
            compute_ohm_electric_field!(
                f1, sim1.basis, sim1.grid.dx_inv;
                Te = Te_nu, electron_mass = me, nu_en = nu_en, un = un_t, n_floor = 1.0e-12, work = sim1.work
            )
            @test maximum(abs.(f1.Ex .- ex1)) < 1.0e-4
            @test maximum(abs.(f1.Ey .- ey1)) < 1.0e-4
            @test maximum(abs.(f1.Ez .- ez1)) < 1.0e-4

            # 2D non-uniform
            sim2 = Simulation(
                CPU(); dim = 2, Nx = 16, Ny = 16, Nv = (2, 2, 2),
                x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
                v_bounds = ((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5)),
                Te = Te_nu, electron_mass = me, nu_en = nu_en, un = un_t,
                collisions = BGKCollisionOperator(nu = 12.0, Tn = 0.25, un = un_t)
            )
            f2 = sim2.fields
            ex2 = similar(f2.Ex); ey2 = similar(f2.Ey); ez2 = similar(f2.Ez)
            @inbounds for iy in 1:16, ix in 1:16, ay in 1:4, ax in 1:4
                x = (ix - 1) * sim2.grid.dx + 0.5 * sim2.grid.dx * (sim2.basis.ξ[ax] + 1)
                y = (iy - 1) * sim2.grid.dy + 0.5 * sim2.grid.dy * (sim2.basis.ξ[ay] + 1)
                nv = 1.0 + 0.2 * cos(x) * sin(y)
                dnx = -0.2 * sin(x) * sin(y); dny = 0.2 * cos(x) * cos(y)
                bx = 0.15 * sin(y); by = 0.2 * cos(x); bz = 1.0 + 0.18 * sin(x) * cos(y)
                jx = -0.18 * sin(x) * sin(y); jy = -0.18 * cos(x) * cos(y)
                jz = -0.2 * sin(x) - 0.15 * cos(y)
                uxv = 0.15 * sin(x); uyv = -0.12 * cos(y); uzv = 0.1 * cos(x + y)
                f2.n[ax, ay, ix, iy] = nv
                f2.Bx[ax, ay, ix, iy] = bx; f2.By[ax, ay, ix, iy] = by; f2.Bz[ax, ay, ix, iy] = bz
                f2.ux[ax, ay, ix, iy] = uxv; f2.uy[ax, ay, ix, iy] = uyv; f2.uz[ax, ay, ix, iy] = uzv
                ue = [uxv - jx / nv, uyv - jy / nv, uzv - jz / nv]
                Er = -cross(ue, [bx, by, bz]) .- [Te_nu * dnx / nv, Te_nu * dny / nv, 0.0] .- αe .* (ue .- collect(un_t))
                ex2[ax, ay, ix, iy] = Er[1]; ey2[ax, ay, ix, iy] = Er[2]; ez2[ax, ay, ix, iy] = Er[3]
            end
            compute_ohm_electric_field_2d!(
                f2, sim2.basis, sim2.grid.dx_inv, sim2.grid.dy_inv;
                Te = Te_nu, electron_mass = me, nu_en = nu_en, un = un_t, n_floor = 1.0e-12, work = sim2.work
            )
            @test maximum(abs.(f2.Ex .- ex2)) < 2.0e-4
            @test maximum(abs.(f2.Ey .- ey2)) < 2.0e-4
            @test maximum(abs.(f2.Ez .- ez2)) < 2.0e-4

            # 3D non-uniform + coupled 3D EM :ssprk3 step!
            sim3 = Simulation(
                CPU(); dim = 3, Nx = 6, Ny = 6, Nz = 6, Nv = (2, 2, 2),
                x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π),
                v_bounds = ((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5)),
                Te = Te_nu, electron_mass = me, nu_en = nu_en, un = un_t,
                collisions = BGKCollisionOperator(nu = 12.0, Tn = 0.25, un = un_t)
            )
            f3 = sim3.fields
            ex3 = similar(f3.Ex); ey3 = similar(f3.Ey); ez3 = similar(f3.Ez)
            @inbounds for iz in 1:6, iy in 1:6, ix in 1:6, az in 1:4, ay in 1:4, ax in 1:4
                x = (ix - 1) * sim3.grid.dx + 0.5 * sim3.grid.dx * (sim3.basis.ξ[ax] + 1)
                y = (iy - 1) * sim3.grid.dy + 0.5 * sim3.grid.dy * (sim3.basis.ξ[ay] + 1)
                z = (iz - 1) * sim3.grid.dz + 0.5 * sim3.grid.dz * (sim3.basis.ξ[az] + 1)
                nv = 1.0 + 0.15 * cos(x) * cos(y) * cos(z)
                dnx = -0.15 * sin(x) * cos(y) * cos(z)
                dny = -0.15 * cos(x) * sin(y) * cos(z)
                dnz = -0.15 * cos(x) * cos(y) * sin(z)
                bx = 0.2 + 0.12 * sin(y) * cos(z)
                by = -0.15 + 0.1 * sin(z) * cos(x)
                bz = 1.0 + 0.14 * sin(x) * cos(y)
                jx = -0.14 * sin(x) * sin(y) - 0.1 * cos(z) * cos(x)
                jy = -0.12 * sin(y) * sin(z) - 0.14 * cos(x) * cos(y)
                jz = -0.1 * sin(z) * sin(x) - 0.12 * cos(y) * cos(z)
                uxv = 0.12 * sin(x); uyv = -0.1 * cos(y); uzv = 0.08 * sin(z)
                f3.n[ax, ay, az, ix, iy, iz] = nv
                f3.Bx[ax, ay, az, ix, iy, iz] = bx; f3.By[ax, ay, az, ix, iy, iz] = by; f3.Bz[ax, ay, az, ix, iy, iz] = bz
                f3.ux[ax, ay, az, ix, iy, iz] = uxv; f3.uy[ax, ay, az, ix, iy, iz] = uyv; f3.uz[ax, ay, az, ix, iy, iz] = uzv
                ue = [uxv - jx / nv, uyv - jy / nv, uzv - jz / nv]
                Er = -cross(ue, [bx, by, bz]) .- [Te_nu * dnx / nv, Te_nu * dny / nv, Te_nu * dnz / nv] .- αe .* (ue .- collect(un_t))
                ex3[ax, ay, az, ix, iy, iz] = Er[1]; ey3[ax, ay, az, ix, iy, iz] = Er[2]; ez3[ax, ay, az, ix, iy, iz] = Er[3]
            end
            compute_ohm_electric_field_3d!(
                f3, sim3.basis, sim3.grid.dx_inv, sim3.grid.dy_inv, sim3.grid.dz_inv;
                Te = Te_nu, electron_mass = me, nu_en = nu_en, un = un_t, n_floor = 1.0e-12, work = sim3.work
            )
            @test maximum(abs.(f3.Ex .- ex3)) < 2.0e-3
            @test maximum(abs.(f3.Ey .- ey3)) < 2.0e-3
            @test maximum(abs.(f3.Ez .- ez3)) < 2.0e-3

            # Coupled 3D EM :ssprk3 step! with nu_en > 0, un != 0, and BGK collisions
            sim3s = Simulation(
                CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (3, 3, 3),
                x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π),
                v_bounds = ((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5)),
                Te = Te_nu, electron_mass = me, nu_en = nu_en, un = un_t,
                collisions = BGKCollisionOperator(nu = 12.0, Tn = 0.25, un = un_t),
                periodic_v = true
            )
            sim3s.fields.Bx .= 0.2; sim3s.fields.By .= -0.15; sim3s.fields.Bz .= 1.0
            _fill_maxwellian!(sim3s, (x, y, z) -> 1.0 + 0.1 * sin(x) * cos(y), (x, y, z) -> (0.1, -0.05, 0.0), (x, y, z) -> 0.25)
            compute_moments_3d!(sim3s.fields, sim3s.pool, sim3s.basis, sim3s.grid, sim3s.mgr.n_active)
            m3_0 = _total_mass_3d(sim3s)
            step!(sim3s; dt = 0.005, apply_limiter = false)
            compute_moments_3d!(sim3s.fields, sim3s.pool, sim3s.basis, sim3s.grid, sim3s.mgr.n_active)
            @test abs(_total_mass_3d(sim3s) - m3_0) / m3_0 < 1.0e-12
            @test all(isfinite, sim3s.fields.Ex) && all(isfinite, sim3s.fields.Bz)
        end

        # ArgumentError validation gates
        @test_throws ArgumentError BGKCollisionOperator(nu = -1.0)
        @test_throws ArgumentError BGKCollisionOperator(Tn = 0.0)
        @test_throws ArgumentError BGKCollisionOperator(un = (NaN, 0.0, 0.0))
        @test_throws ArgumentError electron_mobility_tensor(0.0, 0.0, 1.0, 0.0)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, nu_en = 5.0, electron_mass = 0.0)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, collisions = BGKCollisionOperator(), stepper = :lowstorage_rk2)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, collisions = BGKCollisionOperator(), stepper = :poisson_rk2)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, nu_en = 1.0, electron_mass = 0.01, stepper = :poisson_rk2)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, nu_en = 1.0, electron_mass = 0.01, stepper = :vlasov_rk3)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, stepper = :quasineutral, nu_en = 0.0, electron_mass = 0.01)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, stepper = :quasineutral, nu_en = 5.0, electron_mass = 0.01, electron_model = :cgl)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, stepper = :quasineutral, nu_en = 5.0, electron_mass = 0.01, periodic_x = false)
        @test_throws ArgumentError Simulation(CPU(); dim = 2, Nx = 2, Ny = 2, Nv = 2, stepper = :quasineutral, nu_en = 5.0, electron_mass = 0.01, periodic_y = false)
        @test_throws ArgumentError Simulation(CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = 2, stepper = :quasineutral, nu_en = 5.0, electron_mass = 0.01, periodic_z = false)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, stepper = :ssprk3, E0 = (0.1, 0.0, 0.0))
        @test_throws ArgumentError Simulation(CPU(); dim = 2, Nx = 2, Ny = 2, Nv = 2, stepper = :vlasov_rk3)
        @test Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, sparse = true, P = 3).basis isa GLLBasis{3}
        sim_qn_v = Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, Te = 0.2, electron_mass = 0.01, nu_en = 5.0, stepper = :quasineutral)
        @test_throws ArgumentError QuasineutralSolver2D(4, 4, 2π, 2π, sim_qn_v.basis; periodic = (false, true))
        @test_throws ArgumentError solve_quasineutral_1d!(sim_qn_v.fields, sim_qn_v.basis, sim_qn_v.grid; Te = 0.2, electron_mass = 0.01, nu_en = 5.0, periodic = false)
        @test_throws ArgumentError solve_quasineutral_1d!(sim_qn_v.fields, sim_qn_v.basis, sim_qn_v.grid; Te = 0.2, electron_mass = 0.01, nu_en = Inf)
        @test_throws ArgumentError step!(sim_qn_v; dt = 1.0e-4, boundary_cond = BoundaryCondition1D(; left = :outflow, right = :outflow))
        @test step!(sim_qn_v; dt = 1.0e-4, qn_itmax = 500) ≈ 1.0e-4

        sim_em_g = Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, Te = 0.2, stepper = :ssprk3)
        @test_throws ArgumentError step!(sim_em_g; dt = 1.0e-4, E0 = (0.0, 1.0, 0.0))
        sim_prk2_g = Simulation(CPU(); dim = 2, Nx = 2, Ny = 2, Nv = 2, Te = 0.2, stepper = :poisson_rk2, Bx = 0.35)
        @test all(==(0.35), sim_prk2_g.fields.Bx)
        @test_throws ArgumentError step!(sim_prk2_g; dt = 1.0e-4, nu_en = 1.0, electron_mass = 0.01)
        sim_vrk3 = Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, E0 = (0.0, 0.5, 0.0), stepper = :vlasov_rk3)
        step!(sim_vrk3; dt = 1.0e-4, E0 = (0.0, 2.5, 0.0))
        @test all(==(2.5), sim_vrk3.fields.Ey)
        @test sim_vrk3.metadata["E0"] == (0.0, 0.5, 0.0)
        sim_vrk3.fields.Ex[:, 1] .= 1.25
        step!(sim_vrk3; dt = 1.0e-4)
        @test all(==(1.25), @view(sim_vrk3.fields.Ex[:, 1]))

        # Runtime step! / run_simulation! validation gates against post-construction mutation or invalid kwargs
        sim_2d_mut = Simulation(CPU(); dim = 2, Nx = 2, Ny = 2, Nv = 2)
        sim_2d_mut.stepper = :vlasov_rk3
        @test_throws ArgumentError step!(sim_2d_mut; dt = 1.0e-4)
        sim_3d_mut = Simulation(CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = 2)
        sim_3d_mut.stepper = :vlasov_rk3
        @test_throws ArgumentError step!(sim_3d_mut; dt = 1.0e-4)
        sim_1d_mut = Simulation(CPU(); dim = 1, Nx = 4, Nv = 2)
        sim_1d_mut.stepper = :lowstorage_rk2
        @test_throws ArgumentError step!(sim_1d_mut; dt = 1.0e-4, collisions = BGKCollisionOperator())
        @test_throws ArgumentError step!(sim_em_g; dt = 1.0e-4, nu_en = -1.0)
        @test_throws ArgumentError step!(sim_em_g; dt = 1.0e-4, nu_en = NaN)
        @test_throws ArgumentError step!(sim_em_g; dt = 1.0e-4, E0 = (NaN, 0.0, 0.0))
        @test_throws ArgumentError step!(sim_em_g; dt = 1.0e-4, limiter_mode = :bad)
        @test_throws ArgumentError step!(sim_em_g; dt = -1.0)
        @test_throws ArgumentError run_simulation!(sim_em_g; dt = 0.0, tspan = (0.0, 0.1), verbose = false, show_timer = false)
    end

    @testset "3. Quasineutral MMS spatial convergence (1D / 2D / 3D)" begin
        Te = 0.25; me = 0.01; nu_en = 12.0; αe = me * nu_en
        E0 = (0.15, -0.25, 0.05)
        un = (0.1, 0.05, -0.05)

        # 2D MMS with tilted B0, spatially varying density, non-trivial div-free J
        errs_phi_2d = Float64[]
        errs_E_2d = Float64[]
        for N in (4, 8, 16)
            sim = Simulation(
                CPU(); dim = 2, Nx = N, Ny = N, Nv = (2, 2, 2),
                x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
                v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                Te = Te, electron_mass = me, nu_en = nu_en, E0 = E0, un = un,
                stepper = :quasineutral
            )
            f = sim.fields
            solver = sim.work.quasineutral_solver
            ξ = sim.basis.ξ
            w = sim.basis.w
            dx, dy = sim.grid.dx, sim.grid.dy
            bx0, by0, bz0 = 0.2, -0.15, 1.0
            f.Bx .= bx0; f.By .= by0; f.Bz .= bz0
            μ = electron_mobility_tensor(bx0, by0, bz0, αe)

            Phi_ex = similar(solver.poisson.Phi_elem)
            Ex_ex = similar(f.Ex); Ey_ex = similar(f.Ey)
            @inbounds for iy in 1:N, ix in 1:N, ay in 1:4, ax in 1:4
                x = (ix - 1) * dx + 0.5 * dx * (ξ[ax] + 1)
                y = (iy - 1) * dy + 0.5 * dy * (ξ[ay] + 1)
                n_val = 1.0 + 0.25 * cos(x) * sin(y)
                dn_dx = -0.25 * sin(x) * sin(y)
                dn_dy = 0.25 * cos(x) * cos(y)
                phi_val = 0.2 * sin(x) * cos(y)
                Ex_val = E0[1] - 0.2 * cos(x) * cos(y)
                Ey_val = E0[2] + 0.2 * sin(x) * sin(y)
                Phi_ex[ax, ay, ix, iy] = phi_val
                Ex_ex[ax, ay, ix, iy] = Ex_val
                Ey_ex[ax, ay, ix, iy] = Ey_val
                Fx = Ex_val + (un[2] * bz0 - un[3] * by0) + Te * dn_dx / n_val
                Fy = Ey_val + (un[3] * bx0 - un[1] * bz0) + Te * dn_dy / n_val
                Fz = E0[3] + (un[1] * by0 - un[2] * bx0)
                uex = un[1] - (μ[1, 1] * Fx + μ[1, 2] * Fy + μ[1, 3] * Fz)
                uey = un[2] - (μ[2, 1] * Fx + μ[2, 2] * Fy + μ[2, 3] * Fz)
                # Div-free current streamfunction psi = 0.3 * sin(x) * sin(y) -> J = (d_y psi, -d_x psi)
                Jx = 0.3 * sin(x) * cos(y)
                Jy = -0.3 * cos(x) * sin(y)
                f.n[ax, ay, ix, iy] = n_val
                f.ux[ax, ay, ix, iy] = uex + Jx / n_val
                f.uy[ax, ay, ix, iy] = uey + Jy / n_val
            end
            solve_quasineutral_2d!(
                f, solver, sim.basis, sim.grid;
                Te = Te, electron_mass = me, nu_en = nu_en, E0 = E0, un = un
            )
            phi_h = solver.poisson.Phi_elem
            mean_h = sum(w[ax] * w[ay] * 0.25 * dx * dy * phi_h[ax, ay, ix, iy] for iy in 1:N, ix in 1:N, ay in 1:4, ax in 1:4) / (2π * 2π)
            push!(errs_phi_2d, sqrt(sum((phi_h .- mean_h .- Phi_ex) .^ 2) / sum(Phi_ex .^ 2)))
            num = sqrt(sum((f.Ex .- Ex_ex) .^ 2 .+ (f.Ey .- Ey_ex) .^ 2))
            den = sqrt(sum(Ex_ex .^ 2 .+ Ey_ex .^ 2))
            push!(errs_E_2d, num / den)
        end
        ord_phi_2d = log2(errs_phi_2d[1] / errs_phi_2d[2])
        ord_E_2d = log2(errs_E_2d[2] / errs_E_2d[3])
        @test issorted(errs_phi_2d; rev = true) && issorted(errs_E_2d; rev = true)
        @test errs_phi_2d[3] < 2.0e-5
        @test ord_phi_2d >= 3.8
        @test errs_E_2d[3] < 5.0e-4
        @test ord_E_2d >= 2.85

        # 3D MMS
        errs_phi_3d = Float64[]
        errs_E_3d = Float64[]
        for N in (4, 8)
            sim = Simulation(
                CPU(); dim = 3, Nx = N, Ny = N, Nz = N, Nv = (1, 1, 1),
                x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π),
                v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                Te = Te, electron_mass = me, nu_en = nu_en, E0 = E0, un = un,
                stepper = :quasineutral
            )
            f = sim.fields
            solver = sim.work.quasineutral_solver
            ξ = sim.basis.ξ
            w = sim.basis.w
            dx, dy, dz = sim.grid.dx, sim.grid.dy, sim.grid.dz
            bx0, by0, bz0 = 0.2, -0.15, 1.0
            f.Bx .= bx0; f.By .= by0; f.Bz .= bz0
            μ = electron_mobility_tensor(bx0, by0, bz0, αe)

            Phi_ex = similar(solver.poisson.Phi_elem)
            Ex_ex = similar(f.Ex); Ey_ex = similar(f.Ey); Ez_ex = similar(f.Ez)
            @inbounds for iz in 1:N, iy in 1:N, ix in 1:N, az in 1:4, ay in 1:4, ax in 1:4
                x = (ix - 1) * dx + 0.5 * dx * (ξ[ax] + 1)
                y = (iy - 1) * dy + 0.5 * dy * (ξ[ay] + 1)
                z = (iz - 1) * dz + 0.5 * dz * (ξ[az] + 1)
                n_val = 1.0 + 0.2 * cos(x) * cos(y) * cos(z)
                dn_dx = -0.2 * sin(x) * cos(y) * cos(z)
                dn_dy = -0.2 * cos(x) * sin(y) * cos(z)
                dn_dz = -0.2 * cos(x) * cos(y) * sin(z)
                Phi_ex[ax, ay, az, ix, iy, iz] = 0.15 * sin(x) * cos(y) * sin(z)
                Ex_val = E0[1] - 0.15 * cos(x) * cos(y) * sin(z)
                Ey_val = E0[2] + 0.15 * sin(x) * sin(y) * sin(z)
                Ez_val = E0[3] - 0.15 * sin(x) * cos(y) * cos(z)
                Ex_ex[ax, ay, az, ix, iy, iz] = Ex_val
                Ey_ex[ax, ay, az, ix, iy, iz] = Ey_val
                Ez_ex[ax, ay, az, ix, iy, iz] = Ez_val
                Fx = Ex_val + (un[2] * bz0 - un[3] * by0) + Te * dn_dx / n_val
                Fy = Ey_val + (un[3] * bx0 - un[1] * bz0) + Te * dn_dy / n_val
                Fz = Ez_val + (un[1] * by0 - un[2] * bx0) + Te * dn_dz / n_val
                uex = un[1] - (μ[1, 1] * Fx + μ[1, 2] * Fy + μ[1, 3] * Fz)
                uey = un[2] - (μ[2, 1] * Fx + μ[2, 2] * Fy + μ[2, 3] * Fz)
                uez = un[3] - (μ[3, 1] * Fx + μ[3, 2] * Fy + μ[3, 3] * Fz)
                # Div-free 3D current: J = (0.2*cos(y), 0.2*cos(z), 0.2*cos(x))
                f.n[ax, ay, az, ix, iy, iz] = n_val
                f.ux[ax, ay, az, ix, iy, iz] = uex + 0.2 * cos(y) / n_val
                f.uy[ax, ay, az, ix, iy, iz] = uey + 0.2 * cos(z) / n_val
                f.uz[ax, ay, az, ix, iy, iz] = uez + 0.2 * cos(x) / n_val
            end
            solve_quasineutral_3d!(
                f, solver, sim.basis, sim.grid;
                Te = Te, electron_mass = me, nu_en = nu_en, E0 = E0, un = un
            )
            phi_h = solver.poisson.Phi_elem
            mean_h = sum(w[ax] * w[ay] * w[az] * 0.125 * dx * dy * dz * phi_h[ax, ay, az, ix, iy, iz] for iz in 1:N, iy in 1:N, ix in 1:N, az in 1:4, ay in 1:4, ax in 1:4) / (2π)^3
            push!(errs_phi_3d, sqrt(sum((phi_h .- mean_h .- Phi_ex) .^ 2) / sum(Phi_ex .^ 2)))
            num = sqrt(sum((f.Ex .- Ex_ex) .^ 2 .+ (f.Ey .- Ey_ex) .^ 2 .+ (f.Ez .- Ez_ex) .^ 2))
            den = sqrt(sum(Ex_ex .^ 2 .+ Ey_ex .^ 2 .+ Ez_ex .^ 2))
            push!(errs_E_3d, num / den)
        end
        ord_phi_3d = log2(errs_phi_3d[1] / errs_phi_3d[2])
        ord_E_3d = log2(errs_E_3d[1] / errs_E_3d[2])
        @test errs_phi_3d[2] < errs_phi_3d[1] && errs_E_3d[2] < errs_E_3d[1]
        @test ord_phi_3d >= 3.7
        @test errs_E_3d[2] < 3.0e-3
        @test ord_E_3d >= 2.85

        # 1D vs 2D k_y = 0 parity convergence (C^0 GLL E = -grad phi vs exact 1D ODE converges as O(h^3))
        diffs_1d2d = Float64[]
        for Nx in (4, 8, 16)
            sim1 = Simulation(
                CPU(); dim = 1, Nx = Nx, Nv = (2, 2, 2), x_bounds = (0.0, 2π),
                Bx = 0.2, Te = Te, electron_mass = me, nu_en = nu_en, E0 = E0, un = un,
                stepper = :quasineutral
            )
            sim2 = Simulation(
                CPU(); dim = 2, Nx = Nx, Ny = 4, Nv = (2, 2, 2),
                x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
                Te = Te, electron_mass = me, nu_en = nu_en, E0 = E0, un = un,
                stepper = :quasineutral
            )
            sim1.fields.By .= -0.15; sim1.fields.Bz .= 1.0
            sim2.fields.Bx .= 0.2; sim2.fields.By .= -0.15; sim2.fields.Bz .= 1.0
            for ix in 1:Nx, ax in 1:4
                x = (ix - 1) * sim1.grid.dx + 0.5 * sim1.grid.dx * (sim1.basis.ξ[ax] + 1)
                nv = 1.0 + 0.2 * cos(x)
                uxv = 0.25 * sin(x)
                sim1.fields.n[ax, ix] = nv; sim1.fields.ux[ax, ix] = uxv
                for iy in 1:4, ay in 1:4
                    sim2.fields.n[ax, ay, ix, iy] = nv
                    sim2.fields.ux[ax, ay, ix, iy] = uxv
                end
            end
            solve_quasineutral_1d!(sim1.fields, sim1.basis, sim1.grid; Te = Te, electron_mass = me, nu_en = nu_en, E0 = E0, un = un, work = sim1.work)
            solve_quasineutral_2d!(sim2.fields, sim2.work.quasineutral_solver, sim2.basis, sim2.grid; Te = Te, electron_mass = me, nu_en = nu_en, E0 = E0, un = un)
            push!(diffs_1d2d, maximum(abs.(sim2.fields.Ex[:, 1, :, 1] .- sim1.fields.Ex)))
            @test maximum(abs.(sim2.fields.Ey .- E0[2])) < 1.0e-12
            @test maximum(abs.(sim1.fields.Ey .- E0[2])) < 1.0e-14
            @test maximum(abs.(sim1.fields.Ez .- E0[3])) < 1.0e-14
        end
        @test log2(diffs_1d2d[1] / diffs_1d2d[2]) >= 2.85
        @test log2(diffs_1d2d[2] / diffs_1d2d[3]) >= 2.85
        @test diffs_1d2d[3] < 6.0e-4

        # High-magnetization E-region regime (kappa_e = 100 and 1000) with 30% density modulation & varied B
        for (kap, me_k, nu_k) in ((100, 1.0 / 1836.0, 18.36), (1000, 1.0 / 1836.0, 1.836))
            sim_hm = Simulation(
                CPU(); dim = 2, Nx = 10, Ny = 10, Nv = (1, 1, 1),
                x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
                v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                Te = 0.25, electron_mass = me_k, nu_en = nu_k, E0 = (0.0, 0.5, 0.0),
                stepper = :quasineutral
            )
            fh = sim_hm.fields
            ξh = sim_hm.basis.ξ
            @inbounds for iy in 1:10, ix in 1:10, ay in 1:4, ax in 1:4
                x = (ix - 1) * sim_hm.grid.dx + 0.5 * sim_hm.grid.dx * (ξh[ax] + 1)
                y = (iy - 1) * sim_hm.grid.dy + 0.5 * sim_hm.grid.dy * (ξh[ay] + 1)
                fh.n[ax, ay, ix, iy] = 1.0 + 0.3 * cos(x) * (1.0 + 0.5 * sin(y))
                fh.ux[ax, ay, ix, iy] = 0.05 * sin(x + y)
                fh.uy[ax, ay, ix, iy] = -0.05 * cos(x - y)
                fh.Bx[ax, ay, ix, iy] = 0.15 * cos(y)
                fh.By[ax, ay, ix, iy] = -0.1 * sin(x)
                fh.Bz[ax, ay, ix, iy] = 1.0 + 0.2 * cos(x) * cos(y)
            end
            qs_hm = sim_hm.work.quasineutral_solver
            solve_quasineutral_2d!(
                fh, qs_hm, sim_hm.basis, sim_hm.grid;
                Te = 0.25, electron_mass = me_k, nu_en = nu_k, E0 = (0.0, 0.5, 0.0)
            )
            @test qs_hm.gmres_ws.stats.solved
            @test all(isfinite, fh.Ex) && all(isfinite, fh.Ey)
            @test 1 <= qs_hm.gmres_ws.stats.niter <= 500
            @test maximum(abs, fh.Ex) > 0.0
        end

        # Extreme anisotropy / elongated aspect-ratio regression (guards against spectral lam_tol zeroing k_perp):
        # 2D (Nx = 64, Ny = 4, Bx = 5000) and 3D (Nx = 4, Ny = 4, Nz = 32, Bz = 5000) pure perpendicular modes
        sim_2d_ref = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (1, 1, 1),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            Te = 0.25, electron_mass = 1.0, nu_en = 1.0, stepper = :quasineutral
        )
        sim_2d_ref.fields.Bz .= 5000.0
        @inbounds for iy in 1:4, ix in 1:4, ay in 1:4, ax in 1:4
            x = (ix - 1) * sim_2d_ref.grid.dx + 0.5 * sim_2d_ref.grid.dx * (sim_2d_ref.basis.ξ[ax] + 1)
            sim_2d_ref.fields.n[ax, ay, ix, iy] = 1.0 + 0.3 * cos(x)
            sim_2d_ref.fields.ux[ax, ay, ix, iy] = 0.2 * sin(x)
        end
        solve_quasineutral_2d!(
            sim_2d_ref.fields, sim_2d_ref.work.quasineutral_solver, sim_2d_ref.basis, sim_2d_ref.grid;
            Te = 0.25, electron_mass = 1.0, nu_en = 1.0
        )
        sim_2d_aniso = Simulation(
            CPU(); dim = 2, Nx = 64, Ny = 4, Nv = (1, 1, 1),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            Bx = 5000.0, Te = 0.25, electron_mass = 1.0, nu_en = 1.0, stepper = :quasineutral
        )
        @inbounds for iy in 1:4, ix in 1:64, ay in 1:4, ax in 1:4
            y = (iy - 1) * sim_2d_aniso.grid.dy + 0.5 * sim_2d_aniso.grid.dy * (sim_2d_aniso.basis.ξ[ay] + 1)
            sim_2d_aniso.fields.n[ax, ay, ix, iy] = 1.0 + 0.3 * cos(y)
            sim_2d_aniso.fields.uy[ax, ay, ix, iy] = 0.2 * sin(y)
        end
        solve_quasineutral_2d!(
            sim_2d_aniso.fields, sim_2d_aniso.work.quasineutral_solver, sim_2d_aniso.basis, sim_2d_aniso.grid;
            Te = 0.25, electron_mass = 1.0, nu_en = 1.0
        )
        @test maximum(abs.(sim_2d_aniso.fields.Ey[1, :, 1, :] .- sim_2d_ref.fields.Ex[:, 1, :, 1])) / maximum(abs, sim_2d_ref.fields.Ex) < 1.0e-10

        nz_aniso = 16
        sim_3d_aniso = Simulation(
            CPU(); dim = 3, Nx = 4, Ny = 4, Nz = nz_aniso, Nv = (1, 1, 1),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            Te = 0.25, electron_mass = 1.0, nu_en = 1.0, stepper = :quasineutral
        )
        sim_3d_aniso.fields.Bz .= 5000.0
        @inbounds for iz in 1:nz_aniso, iy in 1:4, ix in 1:4, az in 1:4, ay in 1:4, ax in 1:4
            x = (ix - 1) * sim_3d_aniso.grid.dx + 0.5 * sim_3d_aniso.grid.dx * (sim_3d_aniso.basis.ξ[ax] + 1)
            sim_3d_aniso.fields.n[ax, ay, az, ix, iy, iz] = 1.0 + 0.3 * cos(x)
            sim_3d_aniso.fields.ux[ax, ay, az, ix, iy, iz] = 0.2 * sin(x)
        end
        solve_quasineutral_3d!(
            sim_3d_aniso.fields, sim_3d_aniso.work.quasineutral_solver, sim_3d_aniso.basis, sim_3d_aniso.grid;
            Te = 0.25, electron_mass = 1.0, nu_en = 1.0
        )
        @test maximum(abs.(sim_3d_aniso.fields.Ex[:, 1, 1, :, 1, 1] .- sim_2d_ref.fields.Ex[:, 1, :, 1])) / maximum(abs, sim_2d_ref.fields.Ex) < 1.0e-10

        # Unmagnetized B = 0 limit and :adiabatic / :pe closures in 2D
        sim_b0 = Simulation(
            CPU(); dim = 2, Nx = 6, Ny = 6, Nv = (1, 1, 1),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            Bx = 0.0, Te = 0.25, electron_mass = me, nu_en = nu_en,
            E0 = (0.0, 0.2, 0.0), electron_model = :adiabatic, gamma_e = 5 / 3,
            stepper = :quasineutral
        )
        sim_b0.fields.By .= 0.0; sim_b0.fields.Bz .= 0.0
        @inbounds for iy in 1:6, ix in 1:6, ay in 1:4, ax in 1:4
            x = (ix - 1) * sim_b0.grid.dx + 0.5 * sim_b0.grid.dx * (sim_b0.basis.ξ[ax] + 1)
            y = (iy - 1) * sim_b0.grid.dy + 0.5 * sim_b0.grid.dy * (sim_b0.basis.ξ[ay] + 1)
            sim_b0.fields.n[ax, ay, ix, iy] = 1.0 + 0.2 * sin(x) * cos(y)
            sim_b0.fields.ux[ax, ay, ix, iy] = 0.1 * cos(x)
        end
        solve_quasineutral_2d!(
            sim_b0.fields, sim_b0.work.quasineutral_solver, sim_b0.basis, sim_b0.grid;
            Te = 0.25, gamma_e = 5 / 3, electron_model = :adiabatic,
            electron_mass = me, nu_en = nu_en, E0 = (0.0, 0.2, 0.0)
        )
        @test sim_b0.work.quasineutral_solver.gmres_ws.stats.solved
        @test all(isfinite, sim_b0.fields.Ex) && all(isfinite, sim_b0.fields.Ey)
        ex_ad = copy(sim_b0.fields.Ex); ey_ad = copy(sim_b0.fields.Ey)
        solve_quasineutral_2d!(
            sim_b0.fields, sim_b0.work.quasineutral_solver, sim_b0.basis, sim_b0.grid;
            Te = 0.25, electron_model = :pe,
            electron_mass = me, nu_en = nu_en, E0 = (0.0, 0.2, 0.0)
        )
        @test sim_b0.work.quasineutral_solver.gmres_ws.stats.solved
        @test maximum(abs.(sim_b0.fields.Ex .- ex_ad)) < 1.0e-13
        @test maximum(abs.(sim_b0.fields.Ey .- ey_ad)) < 1.0e-13

        # Full GMRES expands past small krylov_memory and enforces itmax/qn_itmax >= 0 in 2D/3D
        sim_rst2 = Simulation(
            CPU(); dim = 2, Nx = 6, Ny = 6, Nv = (1, 1, 1),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            Te = 0.25, electron_mass = 0.01, nu_en = 2.0, stepper = :quasineutral
        )
        @inbounds for iy in 1:6, ix in 1:6, ay in 1:4, ax in 1:4
            x = (ix - 1) * sim_rst2.grid.dx + 0.5 * sim_rst2.grid.dx * (sim_rst2.basis.ξ[ax] + 1)
            y = (iy - 1) * sim_rst2.grid.dy + 0.5 * sim_rst2.grid.dy * (sim_rst2.basis.ξ[ay] + 1)
            sim_rst2.fields.n[ax, ay, ix, iy] = 1.0 + 0.4 * cos(x) * sin(y)
            sim_rst2.fields.ux[ax, ay, ix, iy] = 0.2 * sin(2x) * cos(y)
            sim_rst2.fields.Bz[ax, ay, ix, iy] = 1.0 + 0.5 * cos(x)
        end
        qs2_rst = QuasineutralSolver2D(6, 6, 2π, 2π, sim_rst2.basis; krylov_memory = 4)
        solve_quasineutral_2d!(sim_rst2.fields, qs2_rst, sim_rst2.basis, sim_rst2.grid; Te = 0.25, electron_mass = 0.01, nu_en = 2.0)
        @test qs2_rst.gmres_ws.stats.solved
        @test qs2_rst.gmres_ws.stats.niter > 4
        @test_throws ArgumentError solve_quasineutral_2d!(sim_rst2.fields, qs2_rst, sim_rst2.basis, sim_rst2.grid; Te = 0.25, electron_mass = 0.01, nu_en = 2.0, itmax = -1)
        @test_throws ArgumentError step!(sim_rst2; dt = 1.0e-4, qn_itmax = -1)
        @test step!(sim_rst2; dt = 1.0e-4, qn_itmax = 500) ≈ 1.0e-4

        sim_rst3 = Simulation(
            CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (1, 1, 1),
            x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π),
            v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            Te = 0.25, electron_mass = 0.01, nu_en = 2.0, stepper = :quasineutral
        )
        @inbounds for iz in 1:2, iy in 1:2, ix in 1:2, az in 1:4, ay in 1:4, ax in 1:4
            x = (ix - 1) * sim_rst3.grid.dx + 0.5 * sim_rst3.grid.dx * (sim_rst3.basis.ξ[ax] + 1)
            y = (iy - 1) * sim_rst3.grid.dy + 0.5 * sim_rst3.grid.dy * (sim_rst3.basis.ξ[ay] + 1)
            z = (iz - 1) * sim_rst3.grid.dz + 0.5 * sim_rst3.grid.dz * (sim_rst3.basis.ξ[az] + 1)
            sim_rst3.fields.n[ax, ay, az, ix, iy, iz] = 1.0 + 0.4 * cos(x) * sin(y) * cos(z)
            sim_rst3.fields.ux[ax, ay, az, ix, iy, iz] = 0.2 * sin(x) * cos(y)
            sim_rst3.fields.Bz[ax, ay, az, ix, iy, iz] = 1.0 + 0.5 * cos(x)
        end
        qs3_rst = QuasineutralSolver3D(2, 2, 2, 2π, 2π, 2π, sim_rst3.basis; krylov_memory = 4)
        solve_quasineutral_3d!(sim_rst3.fields, qs3_rst, sim_rst3.basis, sim_rst3.grid; Te = 0.25, electron_mass = 0.01, nu_en = 2.0)
        @test qs3_rst.gmres_ws.stats.solved
        @test qs3_rst.gmres_ws.stats.niter > 4
        @test_throws ArgumentError solve_quasineutral_3d!(sim_rst3.fields, qs3_rst, sim_rst3.basis, sim_rst3.grid; Te = 0.25, electron_mass = 0.01, nu_en = 2.0, itmax = -1)
        @test_throws ArgumentError step!(sim_rst3; dt = 1.0e-4, qn_itmax = -1)
        @test step!(sim_rst3; dt = 1.0e-4, qn_itmax = 500) ≈ 1.0e-4

        # Degree sweep P in 2:5 in 1D and P = 4 in 2D/3D step!(:quasineutral) + BGK
        op_p = BGKCollisionOperator(nu = 10.0, Tn = 0.25, un = (0.0, 0.0, 0.0))
        nv3_deg = (1, 1, 1)
        for P_deg in (2, 3, 4, 5), dim in (1, 2, 3)
            (dim >= 2 && P_deg != 4) && continue
            kw = dim == 1 ? (; Nx = 3, Nv = (2, 2, 2), x_bounds = (0.0, 2π)) :
                dim == 2 ? (; Nx = 2, Ny = 2, Nv = (2, 2, 2), x_bounds = (0.0, 2π), y_bounds = (0.0, 2π)) :
                (; Nx = 2, Ny = 2, Nz = 2, Nv = nv3_deg, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π))
            sim_p = Simulation(
                CPU(); dim = dim, v_bounds = ((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5)),
                P = P_deg, Bx = 0.0, Te = 0.25, electron_mass = 0.01, nu_en = 10.0,
                E0 = (0.0, 0.3, 0.0), collisions = op_p, stepper = :quasineutral, periodic_v = true, kw...
            )
            sim_p.fields.Bz .= 1.0
            if dim == 1
                _fill_maxwellian!(sim_p, x -> 1.0 + 0.1 * sin(x), x -> (0.05, 0.0, 0.0), x -> 0.25)
                compute_moments!(sim_p.fields, sim_p.pool, sim_p.basis, sim_p.grid, sim_p.mgr.n_active)
                m0p = _total_mass_1d(sim_p)
                step!(sim_p; dt = 0.005, apply_limiter = false)
                compute_moments!(sim_p.fields, sim_p.pool, sim_p.basis, sim_p.grid, sim_p.mgr.n_active)
                @test abs(_total_mass_1d(sim_p) - m0p) / m0p < 1.0e-12
            elseif dim == 2
                _fill_maxwellian!(sim_p, (x, y) -> 1.0 + 0.1 * sin(x) * cos(y), (x, y) -> (0.05, 0.0, 0.0), (x, y) -> 0.25)
                compute_moments_2d!(sim_p.fields, sim_p.pool, sim_p.basis, sim_p.grid, sim_p.mgr.n_active)
                m0p = _total_mass_2d(sim_p)
                step!(sim_p; dt = 0.005, apply_limiter = false)
                compute_moments_2d!(sim_p.fields, sim_p.pool, sim_p.basis, sim_p.grid, sim_p.mgr.n_active)
                @test abs(_total_mass_2d(sim_p) - m0p) / m0p < 1.0e-12
            else
                _fill_maxwellian!(sim_p, (x, y, z) -> 1.0 + 0.1 * sin(x) * cos(y) * sin(z), (x, y, z) -> (0.05, 0.0, 0.0), (x, y, z) -> 0.25)
                compute_moments_3d!(sim_p.fields, sim_p.pool, sim_p.basis, sim_p.grid, sim_p.mgr.n_active)
                m0p = _total_mass_3d(sim_p)
                step!(sim_p; dt = 0.005, apply_limiter = false)
                compute_moments_3d!(sim_p.fields, sim_p.pool, sim_p.basis, sim_p.grid, sim_p.mgr.n_active)
                @test abs(_total_mass_3d(sim_p) - m0p) / m0p < 1.0e-12
            end
            @test all(isfinite, sim_p.fields.Ex)
        end
    end

    @testset "4. Coupled 2nd-order temporal convergence (apply_limiter = false)" begin
        op_tc = BGKCollisionOperator(nu = 15.0, Tn = 0.25, un = (0.05, -0.04, 0.0))
        me_tc = 1.0e-2
        nu_en_tc = 10.0

        function run_tc(dim::Int, stepper::Symbol, dt::Real, T_end::Real)
            n_steps = round(Int, T_end / dt)
            kw = dim == 1 ?
                (; Nx = 6, Nv = (4, 4, 4), x_bounds = (0.0, 2π), Bx = stepper === :quasineutral ? 0.0 : 0.3) :
                dim == 2 ?
                (; Nx = 3, Ny = 3, Nv = (3, 3, 3), x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), Bx = stepper === :quasineutral ? 0.0 : 0.3) :
                (; Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2), x_bounds = (0.0, 2π), y_bounds = (0.0, 2π), z_bounds = (0.0, 2π), Bx = stepper === :quasineutral ? 0.0 : 0.3)
            sim = Simulation(
                CPU(); dim = dim, v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                Te = 0.25, electron_mass = me_tc, nu_en = nu_en_tc,
                E0 = stepper === :quasineutral ? (0.0, 0.4, 0.0) : (0.0, 0.0, 0.0),
                collisions = op_tc, stepper = stepper, kw...
            )
            sim.fields.Bz .= 1.0
            if dim == 1
                _fill_maxwellian!(sim, x -> 1.0 + 0.1 * sin(x), x -> (0.2 + 0.08 * cos(x), -0.1, 0.05), x -> 0.3 + 0.04 * cos(x))
            elseif dim == 2
                _fill_maxwellian!(sim, (x, y) -> 1.0 + 0.1 * sin(x) * cos(y), (x, y) -> (0.2 + 0.05 * cos(x), -0.1 * sin(y), 0.0), (x, y) -> 0.3)
            else
                _fill_maxwellian!(sim, (x, y, z) -> 1.0 + 0.1 * sin(x) * cos(y) * cos(z), (x, y, z) -> (0.15 + 0.04 * cos(x), -0.08 * sin(y), 0.04 * sin(z)), (x, y, z) -> 0.3)
            end
            for _ in 1:n_steps
                step!(sim; dt = dt, apply_limiter = false)
            end
            return sim.pool.f, sim.fields.Ex
        end

        for (label, dim, stepper) in (
                ("1D3V quasineutral+BGK", 1, :quasineutral),
                ("2D3V quasineutral+BGK", 2, :quasineutral),
                ("3D3V quasineutral+BGK", 3, :quasineutral),
                ("1D3V EM ssprk3+BGK+nu_en", 1, :ssprk3),
                ("2D3V EM ssprk3+BGK+nu_en", 2, :ssprk3),
                ("3D3V EM ssprk3+BGK+nu_en", 3, :ssprk3),
            )
            T_end, dts, dt_ref = (dim == 1) ?
                (0.04, (0.01, 0.005, 0.0025), 0.000625) :
                (0.02, (0.01, 0.005), 0.00125)
            f_ref, ex_ref = run_tc(dim, stepper, dt_ref, T_end)
            errs_f = Float64[]; errs_E = Float64[]
            for dt in dts
                f_h, ex_h = run_tc(dim, stepper, dt, T_end)
                push!(errs_f, sqrt(sum((f_h .- f_ref) .^ 2) / sum(f_ref .^ 2)))
                push!(errs_E, sqrt(sum((ex_h .- ex_ref) .^ 2) / max(sum(ex_ref .^ 2), 1.0e-30)))
            end
            ord_f = log2(errs_f[end - 1] / errs_f[end])
            ord_E = log2(errs_E[end - 1] / errs_E[end])
            @test issorted(errs_f; rev = true) && issorted(errs_E; rev = true)
            @test ord_f >= 1.85
            @test ord_E >= 1.85
        end
    end

    @testset "5. Rojas & Hysell (2021) Farley-Buneman linear dispersion" begin
        B0z = 1.0
        nu_in = 20.0
        me = 1.0 / 1836.0
        alpha_e = 0.01          # kappa_e = B0 / alpha_e = 100
        nu_en = alpha_e / me    # = 18.36
        Te = 0.25
        Tn = 0.25
        cs = sqrt(Te + Tn)
        kx = 10.0
        Lx = 2π / kx
        amp = 1.0e-4

        function run_fb_1d(Vd_over_cs::Float64; Nx = 6, Nv = (6, 6, 3), T_end = 1.5, cfl = 0.5)
            Vd = Vd_over_cs * cs
            E0 = _E0_for_relative_drift(Vd, 0.0, B0z, nu_in, alpha_e)
            ue0, ui0 = _electron_and_ion_drifts(E0, B0z, nu_in, alpha_e, (0.0, 0.0, 0.0))
            op = BGKCollisionOperator(nu = nu_in, Tn = Tn, un = (0.0, 0.0, 0.0))
            sim = Simulation(
                CPU(); dim = 1, Nx = Nx, Nv = Nv,
                x_bounds = (0.0, Lx), v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.0, 3.0)),
                Bx = 0.0, Te = Te, electron_mass = me, nu_en = nu_en, E0 = E0,
                collisions = op, stepper = :quasineutral, cfl = cfl
            )
            sim.fields.Bz .= B0z
            f_eq = _fb_steady_ion_vdf_factory(E0, B0z, nu_in, Tn)

            coords = sim.pool.block_coords
            bx = sim.basis.ξ
            bv = LingXiaoBoltz.BasisGLL.gll_basis(Val(4), Float64).ξ
            grid = sim.grid
            @inbounds for b in 1:sim.mgr.n_active
                ix, ivx, ivy, ivz = coords[1, b], coords[2, b], coords[3, b], coords[4, b]
                for α in 1:4
                    x = grid.xmin + grid.dx * ((ix - 1) + 0.5 * (bx[α] + 1))
                    mod_x = 1.0 + amp * cos(kx * x)
                    for δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (bv[β] + 1))
                        vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (bv[γ] + 1))
                        vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (bv[δ] + 1))
                        sim.pool.f[β, γ, δ, α, b] = mod_x * f_eq(vx, vy, vz)
                    end
                end
            end

            dt = compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = cfl, E0 = E0)
            w = sim.basis.w
            mode_n() = begin
                acc = zero(ComplexF64)
                for ix in 1:Nx, α in 1:4
                    x = grid.xmin + grid.dx * ((ix - 1) + 0.5 * (bx[α] + 1))
                    wt = w[α] * 0.5 * grid.dx
                    acc += wt * (sim.fields.n[α, ix] - 1.0) * exp(-im * kx * x)
                end
                return 2.0 * acc / Lx
            end

            ts = Float64[]
            ms = ComplexF64[]
            while sim.t < T_end
                step!(sim; dt = dt, apply_limiter = false)
                push!(ts, sim.t)
                push!(ms, mode_n())
            end
            # Fit on asymptotic exponential window t >= 0.3 * T_end
            idx = findall(t -> t >= 0.3 * T_end, ts)
            t_w = ts[idx]
            y_log = log.(abs.(ms[idx]))
            A = [ones(length(t_w)) t_w]
            c = A \ y_log
            γ_meas = c[2]
            y_pred = A * c
            r2_amp = 1.0 - sum((y_log .- y_pred) .^ 2) / sum((y_log .- sum(y_log) / length(y_log)) .^ 2)
            phs = -unwrap(angle.(ms[idx]))
            ω_meas = ([ones(length(t_w)) t_w] \ phs)[2]
            w_fluid = _fb_fluid_root(kx, Vd, ui0[1], ue0[1], B0z, nu_in, alpha_e, Te, Tn)
            w_kin = _fb_kinetic_bgk_root(kx, ui0[1], ue0[1], B0z, nu_in, alpha_e, Te, Tn)
            return (; γ_meas, ω_meas, r2_amp, w_fluid, w_kin, nu_dt = nu_in * dt, dt)
        end

        function unwrap(p::Vector{Float64})
            out = copy(p)
            for i in 2:length(out)
                d = out[i] - out[i - 1]
                while d > π
                    out[i:end] .-= 2π
                    d -= 2π
                end
                while d < -π
                    out[i:end] .+= 2π
                    d += 2π
                end
            end
            return out
        end

        # Case A: Sub-threshold (Vd / cs = 1.05 < 1 + psi ≈ 1.2): damped!
        res_sub = run_fb_1d(1.05; T_end = 1.2)
        @test res_sub.r2_amp > 0.999
        @test res_sub.nu_dt > 0.03
        @test res_sub.ω_meas > 0.0
        @test res_sub.γ_meas < -0.05
        @test abs(res_sub.ω_meas - real(res_sub.w_kin)) / real(res_sub.w_kin) < 0.03
        @test abs(res_sub.γ_meas - imag(res_sub.w_kin)) / abs(imag(res_sub.w_kin)) < 0.05

        # Case B: Super-threshold (Vd / cs = 2.0): growing with kinetic stabilization vs fluid
        res_sup = run_fb_1d(2.0; T_end = 1.5)
        @test res_sup.nu_dt > 0.03
        @test res_sup.ω_meas > 0.0
        @test res_sup.r2_amp > 0.999
        @test res_sup.γ_meas > 0.0
        @test res_sup.γ_meas < imag(res_sup.w_fluid)
        @test abs(res_sup.ω_meas - real(res_sup.w_kin)) / real(res_sup.w_kin) < 0.03
        @test abs(res_sup.γ_meas - imag(res_sup.w_kin)) / imag(res_sup.w_kin) < 0.05

        # Case C: 2D3V flow-angle cone (Vd along +x: k // Vd unstable, k perp Vd damped)
        Vd2 = 2.0 * cs
        E0_2d = _E0_for_relative_drift(Vd2, 0.0, B0z, nu_in, alpha_e)
        op_2d = BGKCollisionOperator(nu = nu_in, Tn = Tn, un = (0.0, 0.0, 0.0))
        f_eq_2d = _fb_steady_ion_vdf_factory(E0_2d, B0z, nu_in, Tn)

        fb2_nv = (5, 5, 1)
        fb2_tend = 0.45
        function run_fb_2d(mode_x::Bool; N = 4, Nv = fb2_nv, T_end = fb2_tend, cfl = 0.5)
            sim = Simulation(
                CPU(); dim = 2, Nx = N, Ny = N, Nv = Nv,
                x_bounds = (0.0, Lx), y_bounds = (0.0, Lx),
                v_bounds = ((-3.5, 3.5), (-3.5, 3.5), (-3.0, 3.0)),
                Te = Te, electron_mass = me, nu_en = nu_en, E0 = E0_2d,
                collisions = op_2d, stepper = :quasineutral, cfl = cfl
            )
            sim.fields.Bz .= B0z
            coords = sim.pool.block_coords
            bx = sim.basis.ξ
            bv = LingXiaoBoltz.BasisGLL.gll_basis(Val(4), Float64).ξ
            grid = sim.grid
            @inbounds for b in 1:sim.mgr.n_active
                ix, iy, ivx, ivy, ivz = coords[1, b], coords[2, b], coords[3, b], coords[4, b], coords[5, b]
                for ay in 1:4, ax in 1:4
                    x = grid.xmin + grid.dx * ((ix - 1) + 0.5 * (bx[ax] + 1))
                    y = grid.ymin + grid.dy * ((iy - 1) + 0.5 * (bx[ay] + 1))
                    mod_xy = 1.0 + amp * (mode_x ? cos(kx * x) : cos(kx * y))
                    for δ in 1:4, γ in 1:4, β in 1:4
                        vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (bv[β] + 1))
                        vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (bv[γ] + 1))
                        vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (bv[δ] + 1))
                        sim.pool.f[β, γ, δ, ax, ay, b] = mod_xy * f_eq_2d(vx, vy, vz)
                    end
                end
            end
            dt = compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = cfl, E0 = E0_2d)
            w = sim.basis.w
            fac = 0.25 * grid.dx * grid.dy
            mode_n() = begin
                acc = zero(ComplexF64)
                for iy in 1:N, ix in 1:N, ay in 1:4, ax in 1:4
                    coord = mode_x ? (grid.xmin + grid.dx * ((ix - 1) + 0.5 * (bx[ax] + 1))) :
                        (grid.ymin + grid.dy * ((iy - 1) + 0.5 * (bx[ay] + 1)))
                    wt = w[ax] * w[ay] * fac
                    acc += wt * (sim.fields.n[ax, ay, ix, iy] - 1.0) * exp(-im * kx * coord)
                end
                return 2.0 * acc / (Lx * Lx)
            end
            ts = Float64[]; amps = Float64[]
            while sim.t < T_end
                step!(sim; dt = dt, apply_limiter = false)
                push!(ts, sim.t); push!(amps, abs(mode_n()))
            end
            idx = findall(t -> t >= 0.3 * T_end, ts)
            c = [ones(length(idx)) ts[idx]] \ log.(amps[idx])
            return c[2]
        end

        γ_par_2d = run_fb_2d(true)
        γ_perp_2d = run_fb_2d(false)
        @test γ_par_2d > 0.2
        @test γ_perp_2d < -0.1
    end
end
