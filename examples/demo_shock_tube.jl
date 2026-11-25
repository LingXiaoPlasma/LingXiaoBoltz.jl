# LingXiaoBoltz.jl Demonstration 3: Canonical 1D Shock Tubes — Sod (HD) & Brio–Wu (MHD)
#
# Compares the 1D3V kinetic-ion / fluid-electron hybrid Vlasov–Maxwell solver against
# two classic Riemann benchmarks using the adiabatic indices of the original papers:
#
#   1. Sod (1978, J. Comput. Phys. 27, 1–31) Hydrodynamic Shock Tube (γ = 1.4, B = 0):
#      Unmagnetized hybrid plasma (Bx = By = Bz = 0) with adiabatic fluid electrons
#      (Pe = Te0 * n^γ, γ = 1.4) compared against the exact analytical 1D Euler HD
#      Riemann solution at t = 0.2 on x ∈ [-0.5, 0.5].
#
#   2. Brio & Wu (1988, J. Comput. Phys. 75, 400–422) Coplanar MHD Shock Tube (γ = 2.0):
#      Magnetized hybrid plasma with Bx = 0.75, ByL = +1.0, ByR = -1.0 and γ = 2.0
#      on macro-scale x ∈ [-L/2, L/2] (L ≫ d_i) evolved to scaled time t / L = 0.1
#      with automatic whistler-CFL Faraday subcycling (`n_sub = :auto`), compared
#      against a converged 1D ideal-MHD Riemann reference. Highlights both macroscopic
#      5-wave MHD agreement (fast rarefactions, slow compound wave, contact, slow shock)
#      and genuine Hall-kinetic out-of-plane Bz / dispersive whistler structure at d_i scales.

include(joinpath(@__DIR__, "example_utils.jl"))

using LingXiaoBoltz
using KernelAbstractions
using StaticArrays

# ==============================================================================
# 1. Analytical & Ideal-Fluid Reference Solvers
# ==============================================================================

"""
    exact_sod_solution(x, t; x0=0.0, rhoL=1.0, uL=0.0, pL=1.0,
                       rhoR=0.125, uR=0.0, pR=0.1, gamma=1.4)

Exact analytical 1D compressible Euler Riemann solver (Sod 1978, `gamma = 1.4`).
Solves the exact Rankine–Hugoniot / isentropic rarefaction star-region pressure
`p_star` via Newton–Raphson to round-off and evaluates `(rho, ux, p, T)` at `(x, t)`.
"""
function exact_sod_solution(
        x::AbstractVector,
        t::Real;
        x0::Real = 0.0,
        rhoL::Real = 1.0,
        uL::Real = 0.0,
        pL::Real = 1.0,
        rhoR::Real = 0.125,
        uR::Real = 0.0,
        pR::Real = 0.1,
        gamma::Real = 1.4
    )
    g = Float64(gamma)
    g > 1.0 || throw(ArgumentError("gamma must be > 1 (got $gamma)"))
    gm1 = g - 1.0
    gp1 = g + 1.0
    cL = sqrt(g * pL / rhoL)
    cR = sqrt(g * pR / rhoR)

    function wave_curve(p, rhoK, pK, cK)
        if p > pK
            AK = 2.0 / (gp1 * rhoK)
            BK = (gm1 / gp1) * pK
            sq = sqrt(AK / (p + BK))
            return (p - pK) * sq, sq * (1.0 - 0.5 * (p - pK) / (p + BK))
        else
            pr = p / pK
            return (2.0 * cK / gm1) * (pr^(gm1 / (2.0 * g)) - 1.0),
                (1.0 / (rhoK * cK)) * pr^(-gp1 / (2.0 * g))
        end
    end

    p_star = max(1.0e-8, 0.5 * (pL + pR) - 0.125 * (uR - uL) * (rhoL + rhoR) * (cL + cR))
    for _ in 1:60
        fL, dfL = wave_curve(p_star, rhoL, pL, cL)
        fR, dfR = wave_curve(p_star, rhoR, pR, cR)
        dp = -(fL + fR + (uR - uL)) / (dfL + dfR)
        p_star = max(1.0e-12, p_star + dp)
        abs(dp) <= 1.0e-14 * p_star && break
    end

    fL, _ = wave_curve(p_star, rhoL, pL, cL)
    fR, _ = wave_curve(p_star, rhoR, pR, cR)
    u_star = 0.5 * (uL + uR) + 0.5 * (fR - fL)

    rho_star_L = p_star > pL ?
        rhoL * ((p_star / pL + gm1 / gp1) / ((gm1 / gp1) * (p_star / pL) + 1.0)) :
        rhoL * (p_star / pL)^(1.0 / g)
    rho_star_R = p_star > pR ?
        rhoR * ((p_star / pR + gm1 / gp1) / ((gm1 / gp1) * (p_star / pR) + 1.0)) :
        rhoR * (p_star / pR)^(1.0 / g)
    shock_speed = p_star > pR ?
        uR + cR * sqrt((gp1 / (2.0 * g)) * (p_star / pR) + gm1 / (2.0 * g)) : NaN

    rho = Vector{Float64}(undef, length(x))
    ux = Vector{Float64}(undef, length(x))
    p = Vector{Float64}(undef, length(x))

    if t <= 0.0
        for i in eachindex(x)
            if x[i] < x0
                rho[i], ux[i], p[i] = rhoL, uL, pL
            else
                rho[i], ux[i], p[i] = rhoR, uR, pR
            end
        end
    else
        for i in eachindex(x)
            S = (Float64(x[i]) - Float64(x0)) / Float64(t)
            if S <= u_star
                if p_star > pL
                    SL = uL - cL * sqrt((gp1 / (2.0 * g)) * (p_star / pL) + gm1 / (2.0 * g))
                    if S <= SL
                        rho[i], ux[i], p[i] = rhoL, uL, pL
                    else
                        rho[i], ux[i], p[i] = rho_star_L, u_star, p_star
                    end
                else
                    c_star_L = cL * (p_star / pL)^(gm1 / (2.0 * g))
                    SHL = uL - cL
                    STL = u_star - c_star_L
                    if S <= SHL
                        rho[i], ux[i], p[i] = rhoL, uL, pL
                    elseif S >= STL
                        rho[i], ux[i], p[i] = rho_star_L, u_star, p_star
                    else
                        ux[i] = (2.0 / gp1) * (cL + 0.5 * gm1 * uL + S)
                        c = (2.0 / gp1) * (cL + 0.5 * gm1 * (uL - S))
                        rho[i] = rhoL * (c / cL)^(2.0 / gm1)
                        p[i] = pL * (c / cL)^((2.0 * g) / gm1)
                    end
                end
            else
                if p_star > pR
                    if S >= shock_speed
                        rho[i], ux[i], p[i] = rhoR, uR, pR
                    else
                        rho[i], ux[i], p[i] = rho_star_R, u_star, p_star
                    end
                else
                    c_star_R = cR * (p_star / pR)^(gm1 / (2.0 * g))
                    SHR = uR + cR
                    STR = u_star + c_star_R
                    if S >= SHR
                        rho[i], ux[i], p[i] = rhoR, uR, pR
                    elseif S <= STR
                        rho[i], ux[i], p[i] = rho_star_R, u_star, p_star
                    else
                        ux[i] = (2.0 / gp1) * (-cR + 0.5 * gm1 * uR + S)
                        c = (2.0 / gp1) * (cR - 0.5 * gm1 * (uR - S))
                        rho[i] = rhoR * (c / cR)^(2.0 / gm1)
                        p[i] = pR * (c / cR)^((2.0 * g) / gm1)
                    end
                end
            end
        end
    end

    T = p ./ rho
    return (;
        x = collect(Float64, x), rho, ux, p, T,
        p_star, u_star, rho_star_L, rho_star_R, shock_speed,
    )
end

@inline function _mc_limiter(a::Float64, b::Float64)
    a * b <= 0.0 && return 0.0
    return copysign(min(2.0 * abs(a), 2.0 * abs(b), 0.5 * abs(a + b)), a)
end

@inline function _mc_sv(a::SVector{7, Float64}, b::SVector{7, Float64})
    return SVector{7, Float64}(ntuple(k -> _mc_limiter(a[k], b[k]), Val(7)))
end

"""
    reference_briowu_mhd(; Nx_ref=2400, x_bounds=(-0.5, 0.5), t_end=0.1, Bx=0.75,
                         gamma=2.0, rhoL=1.0, pL=1.0, ByL=1.0, rhoR=0.125, pR=0.1, ByR=-1.0)

High-resolution 1D ideal-MHD reference solution for the Brio & Wu (1988) coplanar MHD
shock tube (`gamma = 2.0`, `Bx = 0.75`), capturing all five MHD waves including the
non-convex slow compound wave (`By` sign reversal) via 2nd-order TVD MUSCL–HLL integration.
"""
function reference_briowu_mhd(;
        Nx_ref::Integer = 2400,
        x_bounds::Tuple{Real, Real} = (-0.5, 0.5),
        t_end::Real = 0.1,
        Bx::Real = 0.75,
        gamma::Real = 2.0,
        rhoL::Real = 1.0,
        pL::Real = 1.0,
        ByL::Real = 1.0,
        rhoR::Real = 0.125,
        pR::Real = 0.1,
        ByR::Real = -1.0
    )
    dx = (Float64(x_bounds[2]) - Float64(x_bounds[1])) / Nx_ref
    xc = [Float64(x_bounds[1]) + (i - 0.5) * dx for i in 1:Nx_ref]
    g = Float64(gamma)
    gm1 = g - 1.0
    bx = Float64(Bx)

    U = Vector{SVector{7, Float64}}(undef, Nx_ref)
    for i in 1:Nx_ref
        rho = xc[i] < 0.0 ? Float64(rhoL) : Float64(rhoR)
        p = xc[i] < 0.0 ? Float64(pL) : Float64(pR)
        By = xc[i] < 0.0 ? Float64(ByL) : Float64(ByR)
        U[i] = SVector{7, Float64}(rho, 0.0, 0.0, 0.0, By, 0.0, p / gm1 + 0.5 * (bx^2 + By^2))
    end

    @inline function prim_cf(u::SVector{7, Float64})
        rho = u[1]
        inv_r = 1.0 / rho
        ux, uy, uz = u[2] * inv_r, u[3] * inv_r, u[4] * inv_r
        By, Bz = u[5], u[6]
        B2 = bx^2 + By^2 + Bz^2
        p = max(1.0e-12, gm1 * (u[7] - 0.5 * rho * (ux^2 + uy^2 + uz^2) - 0.5 * B2))
        a2 = g * p * inv_r
        va2 = B2 * inv_r
        vax2 = bx^2 * inv_r
        cf = sqrt(0.5 * (a2 + va2 + sqrt(max(0.0, (a2 + va2)^2 - 4.0 * a2 * vax2))))
        return rho, ux, uy, uz, By, Bz, p, B2, cf
    end

    @inline function mhd_flux(u::SVector{7, Float64})
        rho, ux, uy, uz, By, Bz, p, B2, _ = prim_cf(u)
        ptot = p + 0.5 * B2
        vB = ux * bx + uy * By + uz * Bz
        return SVector{7, Float64}(
            rho * ux,
            rho * ux^2 + ptot - bx^2,
            rho * ux * uy - bx * By,
            rho * ux * uz - bx * Bz,
            ux * By - uy * bx,
            ux * Bz - uz * bx,
            (u[7] + ptot) * ux - bx * vB
        )
    end

    UL = similar(U)
    UR = similar(U)
    F = Vector{SVector{7, Float64}}(undef, Nx_ref + 1)
    U0 = similar(U)

    function compute_fluxes!(F_arr, U_arr)
        @inbounds for i in 1:Nx_ref
            s = _mc_sv(U_arr[i] - U_arr[max(1, i - 1)], U_arr[min(Nx_ref, i + 1)] - U_arr[i])
            UL[i] = U_arr[i] - 0.5 * s
            UR[i] = U_arr[i] + 0.5 * s
        end
        @inbounds for i in 1:(Nx_ref + 1)
            ul = i == 1 ? UL[1] : UR[i - 1]
            ur = i == Nx_ref + 1 ? UR[Nx_ref] : UL[i]
            _, uxl, _, _, _, _, _, _, cfl_w = prim_cf(ul)
            _, uxr, _, _, _, _, _, _, cfr_w = prim_cf(ur)
            sl = min(uxl - cfl_w, uxr - cfr_w)
            sr = max(uxl + cfl_w, uxr + cfr_w)
            fl = mhd_flux(ul)
            fr = mhd_flux(ur)
            F_arr[i] = sl >= 0.0 ? fl :
                (sr <= 0.0 ? fr : (sr * fl - sl * fr + sl * sr * (ur - ul)) / (sr - sl))
        end
        return nothing
    end

    t = 0.0
    t_target = Float64(t_end)
    while t < t_target - 1.0e-14
        smax = 0.0
        @inbounds for i in 1:Nx_ref
            _, ux, _, _, _, _, _, _, cf = prim_cf(U[i])
            smax = max(smax, abs(ux) + cf)
        end
        dt = min(0.45 * dx / smax, t_target - t)
        copyto!(U0, U)
        compute_fluxes!(F, U)
        inv_dx_dt = dt / dx
        @inbounds for i in 1:Nx_ref
            U[i] = U0[i] - inv_dx_dt * (F[i + 1] - F[i])
        end
        compute_fluxes!(F, U)
        @inbounds for i in 1:Nx_ref
            U[i] = 0.5 * U0[i] + 0.5 * (U[i] - inv_dx_dt * (F[i + 1] - F[i]))
        end
        t += dt
    end

    return (;
        x = xc,
        rho = [u[1] for u in U],
        ux = [u[2] / u[1] for u in U],
        uy = [u[3] / u[1] for u in U],
        By = [u[5] for u in U],
        p = [prim_cf(u)[7] for u in U],
    )
end

function _interp_uniform(x_ref::AbstractVector, y_ref::AbstractVector, x_query::AbstractVector)
    n = length(x_ref)
    x0 = x_ref[1]
    dx = x_ref[2] - x_ref[1]
    out = Vector{Float64}(undef, length(x_query))
    @inbounds for k in eachindex(x_query)
        pos = clamp((Float64(x_query[k]) - x0) / dx + 1.0, 1.0, Float64(n))
        i0 = clamp(floor(Int, pos), 1, n - 1)
        w = pos - i0
        out[k] = (1.0 - w) * y_ref[i0] + w * y_ref[i0 + 1]
    end
    return out
end

# ==============================================================================
# 2. Hybrid Shock-Tube Initialization & Pressure-Moment Extraction
# ==============================================================================

function _seed_riemann_maxwellian!(
        sim::Simulation,
        nL::Real, pL::Real, ByL::Real,
        nR::Real, pR::Real, ByR::Real;
        Te0::Real, gamma_e::Real, smooth_cells::Real = 0.6
    )
    (; grid, basis, pool, mgr, fields) = sim
    FT = eltype(pool.f)
    FTF = eltype(fields.By)
    P = length(basis.ξ)
    ξ, w = basis.ξ, basis.w
    dx = grid.dx
    Nx = size(fields.By, 2)
    vol_v = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * FT(0.125)
    coords = pool.block_coords
    delta = FT(smooth_cells) * dx

    for ix in 1:Nx, α in 1:P
        x = grid.xmin + (ix - 1) * dx + FT(0.5) * (ξ[α] + one(FT)) * dx
        s = FT(0.5) * (one(FT) - tanh(x / delta))
        fields.By[α, ix] = FTF(ByL) * FTF(s) + FTF(ByR) * (one(FTF) - FTF(s))
        fields.Bz[α, ix] = zero(FTF)
        fields.Ex[α, ix] = zero(FTF)
        fields.Ey[α, ix] = zero(FTF)
        fields.Ez[α, ix] = zero(FTF)
    end

    # Discrete GLL velocity quadrature normalization so ∫ f d³v == n(x, 0) to round-off,
    # with total pressure P_tot(x, 0) = P_e(n) + n * T_i(x, 0) matching (pL, pR).
    for ix in 1:Nx, α in 1:P
        x = grid.xmin + (ix - 1) * dx + FT(0.5) * (ξ[α] + one(FT)) * dx
        s = Float64(FT(0.5) * (one(FT) - tanh(x / delta)))
        n_loc = Float64(nL) * s + Float64(nR) * (1.0 - s)
        p_tot = Float64(pL) * s + Float64(pR) * (1.0 - s)
        pe_loc = Float64(Te0) * n_loc^Float64(gamma_e)
        pi_loc = max(1.0e-4 * n_loc, p_tot - pe_loc)
        Ti_loc = FT(pi_loc / n_loc)
        inv_2Ti = inv(FT(2) * Ti_loc)

        q_sum = zero(FT)
        @inbounds for b in 1:mgr.n_active
            coords[1, b] == ix || continue
            ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
            for δ in 1:P, γ in 1:P, β in 1:P
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + FT(0.5) * (ξ[β] + one(FT)))
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + FT(0.5) * (ξ[γ] + one(FT)))
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + FT(0.5) * (ξ[δ] + one(FT)))
                g_val = exp(-(vx * vx + vy * vy + vz * vz) * inv_2Ti)
                pool.f[β, γ, δ, α, b] = g_val
                q_sum += w[β] * w[γ] * w[δ] * g_val
            end
        end
        scale = FT(n_loc) / (q_sum * vol_v)
        @inbounds for b in 1:mgr.n_active
            coords[1, b] == ix || continue
            for δ in 1:P, γ in 1:P, β in 1:P
                pool.f[β, γ, δ, α, b] *= scale
            end
        end
    end

    compute_moments!(fields, pool, basis, grid, mgr)
    initialize_electron_pressure!(fields, Te0; gamma_e = gamma_e, electron_model = :adiabatic)
    compute_ohm_electric_field!(
        fields, basis, grid.dx_inv;
        Te = Te0, gamma_e = gamma_e, electron_model = :adiabatic, periodic = false
    )
    return sim
end

function _extract_1d_profiles(sim::Simulation; Te0::Real, gamma_e::Real)
    (; grid, basis, pool, mgr, fields) = sim
    compute_moments!(fields, pool, basis, grid, mgr)
    P = length(basis.ξ)
    ξ, w = basis.ξ, basis.w
    dx = grid.dx
    Nx = size(fields.By, 2)
    vol_v = Float64(grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    coords = pool.block_coords

    N_nodes = P * Nx
    x = Vector{Float64}(undef, N_nodes)
    n = Vector{Float64}(undef, N_nodes)
    ux = Vector{Float64}(undef, N_nodes)
    uy = Vector{Float64}(undef, N_nodes)
    By = Vector{Float64}(undef, N_nodes)
    Bz = Vector{Float64}(undef, N_nodes)
    pe = Vector{Float64}(undef, N_nodes)
    pi_xx = zeros(Float64, N_nodes)
    pi_iso = zeros(Float64, N_nodes)

    idx = 0
    for ix in 1:Nx, α in 1:P
        idx += 1
        x[idx] = Float64(grid.xmin + (ix - 1) * dx + 0.5 * (ξ[α] + 1) * dx)
        n_val = Float64(fields.n[α, ix])
        n[idx] = n_val
        ux[idx] = Float64(fields.ux[α, ix])
        uy[idx] = Float64(fields.uy[α, ix])
        By[idx] = Float64(fields.By[α, ix])
        Bz[idx] = Float64(fields.Bz[α, ix])
        pe[idx] = Float64(Te0) * max(n_val, 0.0)^Float64(gamma_e)
    end

    @inbounds for b in 1:mgr.n_active
        ix = Int(coords[1, b])
        ivx, ivy, ivz = Int(coords[2, b]), Int(coords[3, b]), Int(coords[4, b])
        for α in 1:P
            k = (ix - 1) * P + α
            ux_loc = Float64(fields.ux[α, ix])
            uy_loc = Float64(fields.uy[α, ix])
            uz_loc = Float64(fields.uz[α, ix])
            s_xx = 0.0
            s_tr = 0.0
            for δ in 1:P, γ in 1:P, β in 1:P
                vx = Float64(grid.vmin[1]) + Float64(grid.dv[1]) * ((ivx - 1) + 0.5 * (Float64(ξ[β]) + 1.0))
                vy = Float64(grid.vmin[2]) + Float64(grid.dv[2]) * ((ivy - 1) + 0.5 * (Float64(ξ[γ]) + 1.0))
                vz = Float64(grid.vmin[3]) + Float64(grid.dv[3]) * ((ivz - 1) + 0.5 * (Float64(ξ[δ]) + 1.0))
                dvx = vx - ux_loc
                dvy = vy - uy_loc
                dvz = vz - uz_loc
                wf = Float64(w[β] * w[γ] * w[δ]) * vol_v * Float64(pool.f[β, γ, δ, α, b])
                s_xx += wf * dvx * dvx
                s_tr += wf * (dvx * dvx + dvy * dvy + dvz * dvz)
            end
            pi_xx[k] += s_xx
            pi_iso[k] += s_tr / 3.0
        end
    end

    p_xx_tot = pe .+ pi_xx
    p_tot = pe .+ pi_iso
    return (; x, n, ux, uy, By, Bz, pe, pi_xx, pi_iso, p_xx_tot, p = p_tot)
end

# ==============================================================================
# 3. Sod (1978, γ = 1.4) & Brio–Wu (1988, γ = 2.0) Simulation Builders & Runners
# ==============================================================================

"""
    setup_sod_shock_tube(; Nx=48, Nv=(18, 2, 2), gamma_e=1.4, Te0=0.85,
                         stepper=:lowstorage_rk2, limiter_mode=:subcell, cfl=0.4, FT=Float64)

Configure an unmagnetized (`B = 0`) 1D3V `Simulation` for the Sod (1978) hydrodynamic
shock tube (`gamma_e = 1.4`, `(nL, pL) = (1.0, 1.0)`, `(nR, pR) = (0.125, 0.1)` on `[-0.5, 0.5]`).
"""
function setup_sod_shock_tube(;
        Nx::Integer = 48,
        Nv::NTuple{3, Integer} = (18, 2, 2),
        gamma_e::Real = 1.4,
        Te0::Real = 0.85,
        stepper::Symbol = :lowstorage_rk2,
        limiter_mode::Symbol = :subcell,
        cfl::Real = 0.4,
        FT::Type = Float64
    )
    sim = Simulation(
        CPU();
        dim = 1,
        Nx = Nx,
        Nv = Nv,
        x_bounds = (-0.5, 0.5),
        v_bounds = ((-2.5, 3.5), (-2.5, 2.5), (-2.5, 2.5)),
        stepper = stepper,
        limiter_mode = limiter_mode,
        cfl = cfl,
        FT = FT,
        FTF = FT,
        Bx = 0.0,
        qm = 1.0,
        Te = Te0,
        gamma_e = gamma_e,
        electron_model = :adiabatic,
        periodic_x = false
    )
    _seed_riemann_maxwellian!(sim, 1.0, 1.0, 0.0, 0.125, 0.1, 0.0; Te0 = Te0, gamma_e = gamma_e)
    sim.metadata["problem"] = :sod
    sim.metadata["Bx"] = FT(0.0)
    sim.metadata["nL"] = FT(1.0)
    sim.metadata["nR"] = FT(0.125)
    return sim
end

"""
    setup_shock_tube(; L=40.0, pad_factor=1.75, Nx=56, Nv=(6, 5, 5), Bx=0.75, gamma_e=2.0,
                     Te0=0.5, stepper=:lowstorage_rk2, limiter_mode=:subcell, cfl=0.4, FT=Float64)

Configure a magnetized 1D3V `Simulation` for the Brio & Wu (1988) coplanar MHD shock tube
(`gamma_e = 2.0`, `Bx = 0.75`, `(nL, pL, ByL) = (1.0, 1.0, +1.0)`,
`(nR, pR, ByR) = (0.125, 0.1, -1.0)`). `L` is the canonical Brio–Wu reference length (in `d_i`
units, observation window `x / L ∈ [-0.5, 0.5]`), while `pad_factor ≥ 1` extends the outer domain
to `[-0.5 * pad_factor * L, 0.5 * pad_factor * L]` so super-fast dispersive Hall whistler
precursors do not reflect back into `x / L ∈ [-0.5, 0.5]` before `t / L = 0.1`.
"""
function setup_shock_tube(;
        L::Real = 40.0,
        pad_factor::Real = 1.75,
        Nx::Integer = 56,
        Nv::NTuple{3, Integer} = (6, 5, 5),
        Bx::Real = 0.75,
        gamma_e::Real = 2.0,
        Te0::Real = 0.5,
        stepper::Symbol = :lowstorage_rk2,
        limiter_mode::Symbol = :subcell,
        cfl::Real = 0.4,
        FT::Type = Float64
    )
    pad_factor >= 1.0 || throw(ArgumentError("pad_factor must be >= 1.0 (got $pad_factor)"))
    half_dom = 0.5 * Float64(pad_factor) * Float64(L)
    sim = Simulation(
        CPU();
        dim = 1,
        Nx = Nx,
        Nv = Nv,
        x_bounds = (-half_dom, half_dom),
        v_bounds = ((-4.8, 4.8), (-4.8, 4.8), (-4.8, 4.8)),
        stepper = stepper,
        limiter_mode = limiter_mode,
        cfl = cfl,
        FT = FT,
        FTF = FT,
        Bx = Bx,
        qm = 1.0,
        Te = Te0,
        gamma_e = gamma_e,
        electron_model = :adiabatic,
        periodic_x = false
    )
    _seed_riemann_maxwellian!(sim, 1.0, 1.0, 1.0, 0.125, 0.1, -1.0; Te0 = Te0, gamma_e = gamma_e)
    sim.metadata["problem"] = :briowu
    sim.metadata["L"] = Float64(L)
    sim.metadata["pad_factor"] = Float64(pad_factor)
    sim.metadata["Bx"] = FT(Bx)
    sim.metadata["nL"] = FT(1.0)
    sim.metadata["nR"] = FT(0.125)
    return sim
end

const setup_briowu_shock_tube = setup_shock_tube

"""
    run_sod_shock_tube(; t_end=0.2, dt=nothing, Nx=48, Nv=(18, 2, 2), gamma_e=1.4, Te0=0.85, kwargs...)

Run the unmagnetized hybrid Sod shock tube (`γ = 1.4`) to `t_end` and compare against the
exact 1D Euler Riemann solution.
"""
function run_sod_shock_tube(;
        t_end::Real = 0.2,
        dt::Union{Nothing, Real} = nothing,
        Nx::Integer = 48,
        Nv::NTuple{3, Integer} = (18, 2, 2),
        gamma_e::Real = 1.4,
        Te0::Real = 0.85,
        kwargs...
    )
    sim = setup_sod_shock_tube(; Nx = Nx, Nv = Nv, gamma_e = gamma_e, Te0 = Te0, kwargs...)
    bc = BoundaryCondition1D(left = :outflow, right = :outflow)
    init_prof = _extract_1d_profiles(sim; Te0 = Te0, gamma_e = gamma_e)

    actual_t_end = if smoke_mode()
        dt0 = dt === nothing ? compute_vlasov_dt(sim) : Float64(dt)
        dt0 * example_steps(3)
    else
        Float64(t_end)
    end

    run_simulation!(
        sim;
        tspan = (0.0, actual_t_end),
        dt = dt,
        n_sub = :auto,
        boundary_cond = bc,
        show_timer = false,
        verbose = false
    )

    prof = _extract_1d_profiles(sim; Te0 = Te0, gamma_e = gamma_e)
    exact = exact_sod_solution(prof.x, sim.t; gamma = gamma_e)
    l1_n = sum(abs.(prof.n .- exact.rho)) / length(prof.x)
    l1_ux = sum(abs.(prof.ux .- exact.ux)) / length(prof.x)
    l1_p = sum(abs.(prof.p_xx_tot .- exact.p)) / length(prof.x)

    return (;
        sim,
        x = prof.x,
        n0 = init_prof.n,
        n = prof.n,
        ux = prof.ux,
        p = prof.p_xx_tot,
        p_iso = prof.p,
        pe = prof.pe,
        pi_xx = prof.pi_xx,
        exact,
        l1_n,
        l1_ux,
        l1_p,
        gamma = Float64(gamma_e),
        t_final = Float64(sim.t),
    )
end

"""
    run_briowu_shock_tube(; t_scaled=0.1, L=40.0, pad_factor=1.75, dt=nothing, Nx=56, Nv=(6, 5, 5),
                          Bx=0.75, gamma_e=2.0, Te0=0.5, eta=0.015, n_floor=1e-4,
                          Nx_ref=2400, kwargs...)

Run the magnetized hybrid Brio–Wu shock tube (`γ = 2.0`, `Bx = 0.75`) to `t_end = t_scaled * L`
using automatic whistler subcycling (`n_sub = :auto`), and compare on the canonical window
`x / L ∈ [-0.5, 0.5]` against the ideal-MHD reference.
"""
function run_briowu_shock_tube(;
        t_scaled::Real = 0.1,
        L::Real = 40.0,
        pad_factor::Real = 1.75,
        dt::Union{Nothing, Real} = nothing,
        Nx::Integer = 56,
        Nv::NTuple{3, Integer} = (6, 5, 5),
        Bx::Real = 0.75,
        gamma_e::Real = 2.0,
        Te0::Real = 0.5,
        eta::Real = 0.015,
        n_floor::Real = 1.0e-4,
        Nx_ref::Integer = 2400,
        kwargs...
    )
    sim = setup_briowu_shock_tube(;
        L = L, pad_factor = pad_factor, Nx = Nx, Nv = Nv, Bx = Bx, gamma_e = gamma_e, Te0 = Te0, kwargs...
    )
    bc = BoundaryCondition1D(left = :outflow, right = :outflow)
    init_full = _extract_1d_profiles(sim; Te0 = Te0, gamma_e = gamma_e)

    actual_t_end = if smoke_mode()
        dt0 = dt === nothing ? compute_vlasov_dt(sim) : Float64(dt)
        dt0 * example_steps(3)
    else
        Float64(t_scaled) * Float64(L)
    end

    run_simulation!(
        sim;
        tspan = (0.0, actual_t_end),
        dt = dt,
        n_sub = :auto,
        eta = eta,
        n_floor = n_floor,
        boundary_cond = bc,
        show_timer = false,
        verbose = false
    )

    prof_full = _extract_1d_profiles(sim; Te0 = Te0, gamma_e = gamma_e)
    x_scaled_full = prof_full.x ./ Float64(L)
    mask = abs.(x_scaled_full) .<= 0.5 + 1.0e-12

    x = prof_full.x[mask]
    x_scaled = x_scaled_full[mask]
    n0 = init_full.n[mask]
    By0 = init_full.By[mask]
    n = prof_full.n[mask]
    ux = prof_full.ux[mask]
    uy = prof_full.uy[mask]
    By = prof_full.By[mask]
    Bz = prof_full.Bz[mask]
    p = prof_full.p[mask]
    p_xx = prof_full.p_xx_tot[mask]
    pe = prof_full.pe[mask]
    pi_xx = prof_full.pi_xx[mask]

    actual_t_scaled = Float64(sim.t) / Float64(L)
    mhd_ref = reference_briowu_mhd(;
        Nx_ref = smoke_mode() ? 400 : Nx_ref,
        x_bounds = (-0.5, 0.5),
        t_end = max(actual_t_scaled, 1.0e-5),
        Bx = Bx,
        gamma = gamma_e
    )

    n_mhd = _interp_uniform(mhd_ref.x, mhd_ref.rho, x_scaled)
    ux_mhd = _interp_uniform(mhd_ref.x, mhd_ref.ux, x_scaled)
    By_mhd = _interp_uniform(mhd_ref.x, mhd_ref.By, x_scaled)
    p_mhd = _interp_uniform(mhd_ref.x, mhd_ref.p, x_scaled)

    l1_n = sum(abs.(n .- n_mhd)) / length(x_scaled)
    l1_ux = sum(abs.(ux .- ux_mhd)) / length(x_scaled)
    l1_By = sum(abs.(By .- By_mhd)) / length(x_scaled)
    l1_p = sum(abs.(p .- p_mhd)) / length(x_scaled)

    return (;
        sim,
        x,
        x_scaled,
        L = Float64(L),
        n0,
        By0,
        n,
        ux,
        uy,
        By,
        Bz,
        p,
        p_xx,
        pe,
        pi_xx,
        mhd_ref,
        l1_n,
        l1_ux,
        l1_By,
        l1_p,
        gamma = Float64(gamma_e),
        t_final = Float64(sim.t),
        t_scaled = actual_t_scaled,
    )
end

"""
    run_demo_shock_tube(; sod_kwargs=(;), briowu_kwargs=(;))

Execute both canonical 1D shock-tube benchmarks — the Sod (1978, `γ = 1.4`, `B = 0`)
hydrodynamic shock tube and the Brio & Wu (1988, `γ = 2.0`, `Bx = 0.75`) coplanar MHD
shock tube — and return their profiles, reference solutions, and `L¹` comparison metrics.
"""
function run_demo_shock_tube(;
        sod_kwargs = (;),
        briowu_kwargs = (;)
    )
    sod = run_sod_shock_tube(; sod_kwargs...)
    briowu = run_briowu_shock_tube(; briowu_kwargs...)

    print_timer(stdout, briowu.sim.timer)
    println()

    return (;
        sod,
        briowu,
        # Backwards-compatible top-level aliases pointing to the magnetized Brio–Wu run
        sim = briowu.sim,
        x = briowu.x,
        n0 = briowu.n0,
        By0 = briowu.By0,
        n = briowu.n,
        ux = briowu.ux,
        By = briowu.By,
        Bz = briowu.Bz,
        t_final = briowu.t_final,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    print_header("LingXiaoBoltz.jl Demo 3: Sod (HD, γ = 1.4) & Brio–Wu (MHD, γ = 2.0) Shock Tubes")
    res = run_demo_shock_tube()
    println(
        "  [Sod HD, γ = 1.4, t = $(round(res.sod.t_final, digits = 3))] " *
            "L1(n) = $(round(res.sod.l1_n, digits = 4)), " *
            "L1(ux) = $(round(res.sod.l1_ux, digits = 4)), " *
            "L1(P) = $(round(res.sod.l1_p, digits = 4))"
    )
    println(
        "  [Brio–Wu MHD, γ = 2.0, L = $(res.briowu.L) d_i, t/L = $(round(res.briowu.t_scaled, digits = 3))] " *
            "L1(n) = $(round(res.briowu.l1_n, digits = 4)), " *
            "L1(ux) = $(round(res.briowu.l1_ux, digits = 4)), " *
            "L1(By) = $(round(res.briowu.l1_By, digits = 4)), " *
            "max|Bz| = $(round(maximum(abs, res.briowu.Bz), digits = 4))"
    )
end
