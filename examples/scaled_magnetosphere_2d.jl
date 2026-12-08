# Scaled 2D Global Magnetosphere Benchmark (LingXiaoBoltz Hybrid-Vlasov)
#
# Matches the dimensionless geometry, plasma beta, Mach numbers, shielded 2D line dipole,
# inner/outer boundary conditions, and binary snapshot schema of
# `LingXiaoFluid.jl/examples/_magnetosphere_common.jl` and
# `LingXiaoPIC.jl/examples/scaled_magnetosphere_hybrid.jl` using `LingXiaoBoltz`'s
# nodal GLL DG Hybrid-Vlasov solver (kinetic H+ ions, fluid adiabatic electrons, Hall Ohm's law,
# Faraday-GLM, `:reservoir` body boundary, and 2D `:boris_strang` gyro-CFL alleviation).
#
# Run standalone:
#   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia --project=LingXiaoBoltz.jl LingXiaoBoltz.jl/examples/scaled_magnetosphere_2d.jl

using KernelAbstractions
using LingXiaoBoltz
using Printf
using StaticArrays

include(joinpath(@__DIR__, "example_utils.jl"))

function _parse_bool_env(key::String, default::Bool)
    val = lowercase(strip(get(ENV, key, default ? "true" : "false")))
    return val in ("1", "true", "yes", "on")
end

function _shielded_delta_B(
        x::Real, y::Real, z::Real, m_dip::Real, B_imf_vec::NTuple{3, Float64}, r1::Real, r2::Real
    )
    xf = Float64(x)
    yf = Float64(y)
    r = hypot(xf, yf)
    if r <= r1 || r < 1.0e-12
        return B_imf_vec
    end
    r2_inv = 1.0 / (r * r)
    r4_inv = r2_inv * r2_inv
    Az = Float64(m_dip) * xf * r2_inv
    b0x = -2.0 * Float64(m_dip) * xf * yf * r4_inv
    b0y = Float64(m_dip) * (xf * xf - yf * yf) * r4_inv
    if r >= r2
        w = -1.0
        dg_dr = 0.0
    else
        s = (r - r1) / (r2 - r1)
        g = 1.0 - s^3 * (10.0 - 15.0 * s + 6.0 * s^2)
        w = g - 1.0
        dg_dr = -30.0 * s^2 * (1.0 - s)^2 / (r2 - r1)
    end
    coeff = Az * dg_dr / r
    return (
        B_imf_vec[1] + w * b0x + coeff * yf,
        B_imf_vec[2] + w * b0y - coeff * xf,
        B_imf_vec[3],
    )
end

@inline function _sw_taper(x::Float64, y::Float64, R_mp_init::Float64, tanh_width::Float64)
    return 0.5 * (1.0 + tanh((hypot(x, y) - R_mp_init) / tanh_width))
end

function _cell_avg_2d(arr::AbstractArray{<:Real, 4}, w_gll::AbstractVector)
    P, _, nx, ny = size(arr)
    out = Matrix{Float64}(undef, nx, ny)
    @inbounds for j in 1:ny, i in 1:nx
        s = 0.0
        for ay in 1:P
            wy = Float64(w_gll[ay])
            for ax in 1:P
                s += 0.25 * Float64(w_gll[ax]) * wy * Float64(arr[ax, ay, i, j])
            end
        end
        out[i, j] = s
    end
    return out
end

function _compute_subsolar_metrics(
        xr::Vector{Float64}, yr::Vector{Float64},
        ni_norm::Matrix{Float64}, ux_norm::Matrix{Float64}, by_norm::Matrix{Float64},
        R_body::Float64, imf_sign::Float64, u_sw::Float64
    )
    abs_y = abs.(yr)
    min_ay = minimum(abs_y)
    j_rows = findall(v -> abs(v - min_ay) <= 1.0e-9 + 1.0e-6, abs_y)
    nx = length(xr)

    x_bs = NaN
    x_mp = NaN
    prev_by = NaN
    prev_x = NaN

    for i in 1:nx
        x = xr[i]
        x >= -R_body && break
        ni_c = sum(@view ni_norm[i, j_rows]) / length(j_rows)
        ux_c = sum(@view ux_norm[i, j_rows]) / length(j_rows)
        by_c = sum(@view by_norm[i, j_rows]) / length(j_rows)

        if isnan(x_bs) && ni_c >= 1.5
            x_bs = x
        end
        if imf_sign < 0.0
            if !isnan(prev_by) && prev_by <= 0.0 && by_c > 0.0
                alpha = abs(prev_by) / max(1.0e-30, abs(prev_by) + abs(by_c))
                x_mp = prev_x + alpha * (x - prev_x)
            end
        elseif isnan(x_mp) && !isnan(x_bs) && ux_c <= 0.25 * u_sw
            x_mp = x
        end
        prev_by = by_c
        prev_x = x
    end
    return x_bs, x_mp
end

function _write_magnetosphere_snapshot_bin(
        path::String,
        xr::Vector{Float64}, yr::Vector{Float64},
        ni_norm::Matrix{Float64}, ne_norm::Matrix{Float64},
        rhoq_norm::Matrix{Float64}, epar_norm::Matrix{Float64},
        bx::Matrix{Float64}, by::Matrix{Float64}, bz::Matrix{Float64},
        ex::Matrix{Float64}, ey::Matrix{Float64}, ez::Matrix{Float64},
        R_body::Float64, R_collar::Float64
    )
    nx, ny = size(ni_norm)
    open(path, "w") do io
        write(
            io,
            Float64(nx), Float64(ny),
            Float64(first(xr)), Float64(last(xr)),
            Float64(first(yr)), Float64(last(yr)),
            R_body, R_collar,
        )
        write(io, Matrix{Float64}(ni_norm))
        write(io, Matrix{Float64}(ne_norm))
        write(io, Matrix{Float64}(rhoq_norm))
        write(io, Matrix{Float64}(epar_norm))
        write(io, Matrix{Float64}(bx))
        write(io, Matrix{Float64}(by))
        write(io, Matrix{Float64}(bz))
        write(io, Matrix{Float64}(ex))
        write(io, Matrix{Float64}(ey))
        write(io, Matrix{Float64}(ez))
    end
    return path
end

function _compute_boltz_diagnostics(sim, p, b0x_arr, b0y_arr, xr::Vector{Float64}, yr::Vector{Float64})
    w = sim.basis.w
    ni_norm = _cell_avg_2d(sim.fields.n, w)
    ux = _cell_avg_2d(sim.fields.ux, w)
    bx1 = _cell_avg_2d(sim.fields.Bx, w)
    by1 = _cell_avg_2d(sim.fields.By, w)
    bz = _cell_avg_2d(sim.fields.Bz, w)
    ex = _cell_avg_2d(sim.fields.Ex, w)
    ey = _cell_avg_2d(sim.fields.Ey, w)
    ez = _cell_avg_2d(sim.fields.Ez, w)
    bx = bx1 .+ _cell_avg_2d(b0x_arr, w)
    by = by1 .+ _cell_avg_2d(b0y_arr, w)

    nx, ny = size(ni_norm)
    ne_norm = copy(ni_norm)
    rhoq_norm = zeros(Float64, nx, ny)
    epar_norm = zeros(Float64, nx, ny)
    r_shell_hi = p.R_body + 3.0 * p.dx
    inv_E_sw = 1.0 / max(1.0e-30, abs(p.E_sw_z))

    max_ni_norm = 0.0
    epar_shell_sq = 0.0
    epar_shell_max = 0.0
    n_shell = 0
    eb_sum = 0.0
    dx2 = p.dx * p.dx
    @inbounds for j in 1:ny, i in 1:nx
        r = hypot(xr[i], yr[j])
        bmag = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        ep = bmag > 1.0e-12 ? (ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bmag : 0.0
        ep_n = ep * inv_E_sw
        epar_norm[i, j] = ep_n
        if r > p.R_body
            ni_norm[i, j] > max_ni_norm && (max_ni_norm = ni_norm[i, j])
            eb_sum += 0.5 * (bx1[i, j]^2 + by1[i, j]^2 + bz[i, j]^2) * dx2
        end
        if p.R_body < r <= r_shell_hi
            n_shell += 1
            epar_shell_sq += ep_n * ep_n
            abs(ep_n) > epar_shell_max && (epar_shell_max = abs(ep_n))
        end
    end
    rms_Epar_shell = n_shell > 0 ? sqrt(epar_shell_sq / n_shell) : 0.0
    x_bs, x_mp = _compute_subsolar_metrics(
        xr, yr, ni_norm, ux, by, p.R_body, p.imf_sign, p.u_sw,
    )

    return (
        xr = xr, yr = yr,
        ni_norm = ni_norm, ne_norm = ne_norm, rhoq_norm = rhoq_norm,
        epar_norm = epar_norm,
        bx = bx, by = by, bz = bz, ex = ex, ey = ey, ez = ez,
        max_ni_norm = max_ni_norm,
        rms_Epar_shell = rms_Epar_shell,
        max_Epar_shell = epar_shell_max,
        x_bs = x_bs, x_mp = x_mp,
        E_B = eb_sum,
    )
end

function _enable_ftz_all_threads!()
    set_zero_subnormals(true)
    Threads.@threads :static for _ in 1:Threads.nthreads()
        set_zero_subnormals(true)
    end
    return nothing
end

function run_scaled_magnetosphere_2d()
    imf_sign = parse(Float64, get(ENV, "IMF_SIGN", "-1.0"))
    beta_i = parse(Float64, get(ENV, "BETA_I", "0.25"))
    beta_e = parse(Float64, get(ENV, "BETA_E", "0.75"))
    p_i_sw = 0.5 * beta_i
    p_e_sw = 0.5 * beta_e
    vth_i = sqrt(p_i_sw)
    u_sw = 3.5
    B_imf_vec = (0.0, imf_sign, 0.0)
    E_sw_z = -imf_sign * u_sw

    R_mp_init = parse(Float64, get(ENV, "R_MP", "10.0"))
    scale = R_mp_init / 10.0
    R_body = 3.2 * scale
    R_collar = 5.6 * scale
    m_dip = 400.0 * scale * scale
    r_shield_1 = 6.5 * scale
    r_shield_2 = 17.5 * scale
    tanh_width = 1.5 * scale

    dx = parse(Float64, get(ENV, "DX", smoke_mode() ? "3.2" : string(2.0 * scale)))
    x_lo = parse(Float64, get(ENV, "X_LO", string(-36.0 * scale)))
    x_hi = parse(Float64, get(ENV, "X_HI", string(44.0 * scale)))
    y_half = parse(Float64, get(ENV, "Y_HALF", string(32.0 * scale)))
    nx = round(Int, (x_hi - x_lo) / dx)
    ny = round(Int, (2.0 * y_half) / dx)
    dx_eff = (x_hi - x_lo) / nx
    dy_eff = (2.0 * y_half) / ny
    xr = Float64[x_lo + (i - 0.5) * dx_eff for i in 1:nx]
    yr = Float64[-y_half + (j - 0.5) * dy_eff for j in 1:ny]

    y_bc = lowercase(strip(get(ENV, "Y_BC", "open")))
    y_bc in ("open", "outflow", "inflow") ||
        throw(ArgumentError("Unsupported Y_BC=$y_bc (expected open, outflow, or inflow)"))

    P = parse(Int, get(ENV, "P", "2"))
    Pv = parse(Int, get(ENV, "PV", "2"))
    default_nv = smoke_mode() ? (4, 4, 4) : (14, 14, 14)
    Nv = if haskey(ENV, "NV")
        n = parse(Int, ENV["NV"])
        (n, n, n)
    else
        (
            parse(Int, get(ENV, "NVX", string(default_nv[1]))),
            parse(Int, get(ENV, "NVY", string(default_nv[2]))),
            parse(Int, get(ENV, "NVZ", string(default_nv[3]))),
        )
    end
    v_bounds = ((-5.25, 7.00), (-5.25, 5.25), (-5.25, 5.25))
    ft_str = uppercase(strip(get(ENV, "FT", "Float32")))
    FT = ft_str == "FLOAT64" ? Float64 : Float32
    FT === Float32 && _enable_ftz_all_threads!()
    stepper = Symbol(strip(get(ENV, "STEPPER", "boris_strang")))
    field_solver = Symbol(strip(get(ENV, "FIELD_SOLVER", "explicit_rk3")))
    electron_model = Symbol(strip(get(ENV, "ELECTRON_MODEL", "adiabatic")))
    cfl = parse(Float64, get(ENV, "CFL", "0.45"))
    n_sub_env = parse(Int, get(ENV, "N_SUB", "0"))
    n_sub = n_sub_env > 0 ? n_sub_env : :auto
    eta = parse(Float64, get(ENV, "ETA", "0.005"))
    # LingXiaoBoltz 2D Tikhonov Hall denominator uses n / (n^2 + n_floor).
    n_floor = parse(Float64, get(ENV, "N_FLOOR", "0.05"))
    upwind_iso_alpha = parse(Float64, get(ENV, "UPWIND_ISO_ALPHA", "0.5"))
    use_limiter = _parse_bool_env("USE_LIMITER", true)

    t_end = parse(Float64, get(ENV, "T_END", "11.52"))
    diag_every_t = parse(Float64, get(ENV, "DIAG_EVERY_T", "0.36"))
    snap_every_t = parse(Float64, get(ENV, "SNAP_EVERY_T", "0.0"))
    max_steps = smoke_mode() ? example_steps(2) : parse(Int, get(ENV, "MAX_STEPS", "0"))
    rho_body_frac = parse(Float64, get(ENV, "RHO_BODY_FRAC", "0.35"))
    t_body_frac = parse(Float64, get(ENV, "T_BODY_FRAC", "0.5"))
    case_tag = strip(get(ENV, "CASE_TAG", String(stepper)))
    out_dir = get(ENV, "OUT_DIR", joinpath(@__DIR__, "output_magnetosphere"))
    mkpath(out_dir)

    p = (
        imf_sign = imf_sign, u_sw = u_sw, E_sw_z = E_sw_z,
        R_body = R_body, R_collar = R_collar, dx = dx_eff,
    )

    sim = Simulation(
        CPU();
        dim = 2,
        Nx = nx, Ny = ny, Nv = Nv,
        P = P, Pv = Pv, FT = FT, FTF = Float64,
        x_bounds = (x_lo, x_hi),
        y_bounds = (-y_half, y_half),
        v_bounds = v_bounds,
        periodic_x = false,
        periodic_y = false,
        stepper = stepper,
        field_solver = field_solver,
        electron_model = electron_model,
        Te = p_e_sw,
        gamma_e = 5.0 / 3.0,
        cfl = cfl,
        sparse = false,
    )

    dipole = LineDipole2D(; center = (0.0, 0.0), moment = m_dip, core_radius = 0.5 * R_body)
    obs = SphericalObstacle(
        ;
        center = (0.0, 0.0, 0.0),
        radius = R_body,
        particle_bc = :reservoir,
        field_bc = :conducting,
        reservoir_n = rho_body_frac,
        reservoir_T = t_body_frac * p_i_sw,
        reservoir_r_max = 4.8 * scale,
        line_tied_B1 = true,
        FT = FT,
    )

    x_min_bc = InflowBoundary(
        ;
        n0 = 1.0, u0 = (u_sw, 0.0, 0.0), T0 = p_i_sw,
        B1_ext = B_imf_vec, shield_B0 = true, FT = FT,
    )
    x_max_bc = OutflowBoundary()
    y_face_bc = if y_bc == "inflow"
        x_min_bc
    elseif y_bc == "outflow"
        OutflowBoundary()
    else
        InflowBoundary(
            ;
            n0 = 1.0, u0 = (u_sw, 0.0, 0.0), T0 = p_i_sw,
            B1_ext = B_imf_vec, shield_B0 = false, field_outflow = true, FT = FT,
        )
    end
    bcs = DomainBoundaries2D(; x_min = x_min_bc, x_max = x_max_bc, y_min = y_face_bc, y_max = y_face_bc)

    # Background dipole B0 on GLL nodes
    B0x = zeros(Float64, P, P, nx, ny)
    B0y = zeros(Float64, P, P, nx, ny)
    B0z = zeros(Float64, P, P, nx, ny)
    ξ = sim.basis.ξ
    @inbounds for iy in 1:ny
        y_c = sim.grid.ymin + FT(iy - 1) * sim.grid.dy
        for ix in 1:nx
            x_c = sim.grid.xmin + FT(ix - 1) * sim.grid.dx
            for ay in 1:P
                y = Float64(y_c) + 0.5 * (Float64(ξ[ay]) + 1.0) * Float64(sim.grid.dy)
                for ax in 1:P
                    x = Float64(x_c) + 0.5 * (Float64(ξ[ax]) + 1.0) * Float64(sim.grid.dx)
                    b0 = evaluate_background_field(dipole, x, y)
                    B0x[ax, ay, ix, iy] = b0[1]
                    B0y[ax, ay, ix, iy] = b0[2]
                    B0z[ax, ay, ix, iy] = b0[3]
                    b1 = _shielded_delta_B(x, y, 0.0, m_dip, B_imf_vec, r_shield_1, r_shield_2)
                    sim.fields.Bx[ax, ay, ix, iy] = b1[1]
                    sim.fields.By[ax, ay, ix, iy] = b1[2]
                    sim.fields.Bz[ax, ay, ix, iy] = b1[3]
                end
            end
        end
    end

    # Initial kinetic ion distribution with smooth magnetosphere/solar-wind transition
    pool = sim.pool
    coords = pool.block_coords
    basis_v = Pv == P ? sim.basis : LingXiaoBoltz.BasisGLL.gll_basis(Val(Pv), FT)
    ξv = basis_v.ξ
    wv = basis_v.w
    n_act = sim.mgr.n_active
    vth2_i = FT(2) * FT(p_i_sw)
    inv_vth2_i = one(FT) / vth2_i
    dvx, dvy, dvz = sim.grid.dv
    vx_min, vy_min, vz_min = sim.grid.vmin
    # Compute discrete Maxwellian normalisation at any local vx drift (important for coarse smoke Nv)
    qy_0 = zero(FT); qz_0 = zero(FT)
    for ivy in 1:Nv[2], γ in 1:Pv
        vy = vy_min + dvy * (FT(ivy - 1) + (ξv[γ] + one(FT)) * FT(0.5))
        qy_0 += wv[γ] * exp(-vy^2 * inv_vth2_i)
    end
    qy_0 *= FT(0.5) * dvy
    for ivz in 1:Nv[3], δ in 1:Pv
        vz = vz_min + dvz * (FT(ivz - 1) + (ξv[δ] + one(FT)) * FT(0.5))
        qz_0 += wv[δ] * exp(-vz^2 * inv_vth2_i)
    end
    qz_0 *= FT(0.5) * dvz
    qyz_0 = qy_0 * qz_0
    function _norm_for_ux(ux_v)
        ux_ft = FT(ux_v)
        qx = zero(FT)
        for ivx in 1:Nv[1], β in 1:Pv
            vx = vx_min + dvx * (FT(ivx - 1) + (ξv[β] + one(FT)) * FT(0.5))
            qx += wv[β] * exp(-(vx - ux_ft)^2 * inv_vth2_i)
        end
        qx *= FT(0.5) * dvx
        return one(FT) / max(FT(1.0e-12), qx * qyz_0)
    end

    vx_tab = Matrix{FT}(undef, Pv, Nv[1])
    @inbounds for ivx in 1:Nv[1], β in 1:Pv
        vx_tab[β, ivx] = vx_min + dvx * (FT(ivx - 1) + (ξv[β] + one(FT)) * FT(0.5))
    end
    ey_tab = Matrix{FT}(undef, Pv, Nv[2])
    @inbounds for ivy in 1:Nv[2], γ in 1:Pv
        vy = vy_min + dvy * (FT(ivy - 1) + (ξv[γ] + one(FT)) * FT(0.5))
        ey_tab[γ, ivy] = exp(-vy^2 * inv_vth2_i)
    end
    ez_tab = Matrix{FT}(undef, Pv, Nv[3])
    @inbounds for ivz in 1:Nv[3], δ in 1:Pv
        vz = vz_min + dvz * (FT(ivz - 1) + (ξv[δ] + one(FT)) * FT(0.5))
        ez_tab[δ, ivz] = exp(-vz^2 * inv_vth2_i)
    end
    ux_sp = Array{FT, 4}(undef, P, P, nx, ny)
    amp_sp = Array{FT, 4}(undef, P, P, nx, ny)
    @inbounds for iy in 1:ny
        y_c = sim.grid.ymin + FT(iy - 1) * sim.grid.dy
        for ay in 1:P
            y = Float64(y_c) + 0.5 * (Float64(ξ[ay]) + 1.0) * Float64(sim.grid.dy)
            for ix in 1:nx
                x_c = sim.grid.xmin + FT(ix - 1) * sim.grid.dx
                for ax in 1:P
                    x = Float64(x_c) + 0.5 * (Float64(ξ[ax]) + 1.0) * Float64(sim.grid.dx)
                    f_tap = _sw_taper(x, y, R_mp_init, tanh_width)
                    n_loc = FT(rho_body_frac + (1.0 - rho_body_frac) * f_tap)
                    ux_loc = FT(u_sw * f_tap)
                    ux_sp[ax, ay, ix, iy] = ux_loc
                    amp_sp[ax, ay, ix, iy] = n_loc * _norm_for_ux(ux_loc)
                end
            end
        end
    end

    Threads.@threads for b in 1:n_act
        @inbounds begin
            ix = Int(coords[1, b]); iy = Int(coords[2, b])
            ivx = Int(coords[3, b]); ivy = Int(coords[4, b]); ivz = Int(coords[5, b])
            for ay in 1:P, ax in 1:P
                ux_loc = ux_sp[ax, ay, ix, iy]
                amp = amp_sp[ax, ay, ix, iy]
                for β in 1:Pv
                    ex_val = amp * exp(-(vx_tab[β, ivx] - ux_loc)^2 * inv_vth2_i)
                    for δ in 1:Pv
                        exz = ex_val * ez_tab[δ, ivz]
                        for γ in 1:Pv
                            pool.f[β, γ, δ, ax, ay, b] = exz * ey_tab[γ, ivy]
                        end
                    end
                end
            end
        end
    end

    apply_obstacle_particles_2d!(pool, obs, sim.grid, sim.basis, n_act)
    compute_moments_2d!(sim.fields, pool, sim.basis, sim.grid, n_act; n_floor = n_floor)
    apply_domain_boundaries_2d_fields!(sim.fields, bcs; B0x = B0x, B0y = B0y, B0z = B0z)
    compute_ohm_electric_field_2d!(
        sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv;
        Te = p_e_sw, gamma_e = 5.0 / 3.0, electron_model = electron_model,
        eta = eta, n_floor = n_floor, periodic = (false, false),
        B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work,
    )
    apply_domain_boundaries_2d_fields!(sim.fields, bcs; B0x = B0x, B0y = B0y, B0z = B0z)
    apply_obstacle_fields_2d!(sim.fields, obs, sim.grid, sim.basis; work = sim.work)

    print_header("Scaled 2D Global Magnetosphere (LingXiaoBoltz Hybrid-Vlasov)")
    @printf(
        "Grid %dx%d (dx=%.2f, P=%d), Nv=%s (Pv=%d, %s), stepper=%s, field_solver=%s, electron=%s, t_end=%.2f, y_bc=%s\n",
        nx, ny, dx_eff, P, string(Nv), Pv, string(FT), string(stepper), string(field_solver),
        string(electron_model), t_end, y_bc,
    )
    @printf("Output directory: %s\n\n", out_dir)

    tag = "boltz_$(case_tag)"
    csv_path = joinpath(out_dir, "timeseries_$(tag).csv")
    snap_path = joinpath(out_dir, "snapshot_$(tag).bin")
    frame_dir = snap_every_t > 0.0 ? joinpath(out_dir, "frames_$(tag)") : ""
    !isempty(frame_dir) && mkpath(frame_dir)

    io_csv = open(csv_path, "w")
    println(
        io_csv,
        "step,t,dt,max_ni_norm,rms_Epar_shell,max_Epar_shell,x_bs,x_mp,E_B,wall_s",
    )

    step_times = Float64[]
    rows = NamedTuple[]
    last_diag = nothing
    next_diag_t = diag_every_t
    next_snap_t = snap_every_t > 0.0 ? snap_every_t : Inf
    snap_idx = 0

    function _record!(wall_s::Float64)
        diag = _compute_boltz_diagnostics(sim, p, B0x, B0y, xr, yr)
        last_diag = diag
        row = (
            step = sim.step, t = sim.t, dt = sim.dt,
            max_ni_norm = diag.max_ni_norm,
            rms_Epar_shell = diag.rms_Epar_shell,
            max_Epar_shell = diag.max_Epar_shell,
            x_bs = diag.x_bs, x_mp = diag.x_mp,
            E_B = diag.E_B, wall_s = wall_s,
        )
        push!(rows, row)
        @printf(
            io_csv,
            "%d,%.6f,%.6e,%.8e,%.8e,%.8e,%.4f,%.4f,%.8e,%.4f\n",
            row.step, row.t, row.dt, row.max_ni_norm, row.rms_Epar_shell,
            row.max_Epar_shell, row.x_bs, row.x_mp, row.E_B, row.wall_s,
        )
        flush(io_csv)
        return row
    end

    r0 = _record!(0.0)
    if !isempty(frame_dir)
        _write_magnetosphere_snapshot_bin(
            joinpath(frame_dir, @sprintf("snap_%04d.bin", snap_idx)),
            last_diag.xr, last_diag.yr, last_diag.ni_norm, last_diag.ne_norm,
            last_diag.rhoq_norm, last_diag.epar_norm, last_diag.bx, last_diag.by,
            last_diag.bz, last_diag.ex, last_diag.ey, last_diag.ez,
            R_body, R_collar,
        )
        snap_idx += 1
    end
    @printf(
        "[%s] step %4d (t=%.3f): max_ni=%.2f rms_Ep=%.3e x_bs=%.2f x_mp=%.2f\n",
        tag, r0.step, r0.t, r0.max_ni_norm, r0.rms_Epar_shell, r0.x_bs, r0.x_mp,
    )
    flush(stdout)

    while sim.t < t_end - 1.0e-12 && (max_steps <= 0 || sim.step < max_steps)
        dt_auto = stepper === :boris_strang ?
            compute_boris_dt(sim; B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obs) :
            compute_vlasov_dt(sim; B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obs)
        dt_step = min(dt_auto, t_end - sim.t)
        t0 = time()
        step!(
            sim;
            dt = dt_step,
            n_sub = n_sub,
            boundary_cond = bcs,
            obstacle = obs,
            B0x = B0x, B0y = B0y, B0z = B0z,
            eta = eta,
            n_floor = n_floor,
            upwind_fields = true,
            upwind_iso_alpha = upwind_iso_alpha,
            apply_limiter = use_limiter,
            limiter_mode = :zhang_shu,
        )
        dt_wall = time() - t0
        push!(step_times, dt_wall)

        diag_chk = _compute_boltz_diagnostics(sim, p, B0x, B0y, xr, yr)
        if !isfinite(diag_chk.max_ni_norm) || !isfinite(diag_chk.E_B)
            @printf("[%s] ABORTED at step %d: non-finite state\n", tag, sim.step)
            break
        end

        at_end = sim.t >= t_end - 1.0e-12 || (max_steps > 0 && sim.step >= max_steps)
        do_diag = at_end || (sim.t >= next_diag_t - 1.0e-12)
        do_snap = !isempty(frame_dir) && (at_end || sim.t >= next_snap_t - 1.0e-12)

        if do_diag
            last_diag = diag_chk
            rk = (
                step = sim.step, t = sim.t, dt = sim.dt,
                max_ni_norm = diag_chk.max_ni_norm,
                rms_Epar_shell = diag_chk.rms_Epar_shell,
                max_Epar_shell = diag_chk.max_Epar_shell,
                x_bs = diag_chk.x_bs, x_mp = diag_chk.x_mp,
                E_B = diag_chk.E_B, wall_s = dt_wall,
            )
            push!(rows, rk)
            @printf(
                io_csv,
                "%d,%.6f,%.6e,%.8e,%.8e,%.8e,%.4f,%.4f,%.8e,%.4f\n",
                rk.step, rk.t, rk.dt, rk.max_ni_norm, rk.rms_Epar_shell,
                rk.max_Epar_shell, rk.x_bs, rk.x_mp, rk.E_B, rk.wall_s,
            )
            flush(io_csv)
            while next_diag_t <= sim.t + 1.0e-12
                next_diag_t += diag_every_t
            end
            @printf(
                "[%s] step %4d (t=%.3f, dt=%.3e): max_ni=%.2f rms_Ep=%.3e x_bs=%.2f x_mp=%.2f (%.3fs)\n",
                tag, rk.step, rk.t, rk.dt, rk.max_ni_norm, rk.rms_Epar_shell,
                rk.x_bs, rk.x_mp, dt_wall,
            )
            flush(stdout)
        elseif do_snap
            last_diag = diag_chk
        end

        if do_snap
            _write_magnetosphere_snapshot_bin(
                joinpath(frame_dir, @sprintf("snap_%04d.bin", snap_idx)),
                last_diag.xr, last_diag.yr, last_diag.ni_norm, last_diag.ne_norm,
                last_diag.rhoq_norm, last_diag.epar_norm, last_diag.bx, last_diag.by,
                last_diag.bz, last_diag.ex, last_diag.ey, last_diag.ez,
                R_body, R_collar,
            )
            snap_idx += 1
            while next_snap_t <= sim.t + 1.0e-12
                next_snap_t += snap_every_t
            end
        end
    end

    close(io_csv)
    if last_diag !== nothing
        _write_magnetosphere_snapshot_bin(
            snap_path, last_diag.xr, last_diag.yr, last_diag.ni_norm, last_diag.ne_norm,
            last_diag.rhoq_norm, last_diag.epar_norm, last_diag.bx, last_diag.by,
            last_diag.bz, last_diag.ex, last_diag.ey, last_diag.ez,
            R_body, R_collar,
        )
    end
    steady_s = length(step_times) > 1 ?
        sum(@view step_times[2:end]) / (length(step_times) - 1) :
        (isempty(step_times) ? 0.0 : step_times[1])
    @printf(
        "\n=== Summary (%s) ===\nsteps=%d t_end=%.3f steady=%.3fs/step max_ni=%.2f rms_Ep=%.3e x_bs=%.2f x_mp=%.2f\n",
        tag, length(step_times), sim.t, steady_s,
        rows[end].max_ni_norm, rows[end].rms_Epar_shell, rows[end].x_bs, rows[end].x_mp,
    )
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_scaled_magnetosphere_2d()
end
