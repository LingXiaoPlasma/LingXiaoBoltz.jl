# LingXiaoBoltz.jl Demonstration: Proton Cyclotron Anisotropy Instability (PCAI)
#
# Physics: a uniform proton plasma with a Bi-Maxwellian velocity distribution,
# T_perp/T_parallel = 3, beta_parallel = 1, in a guide field B0 x-hat. The
# parallel-propagating electromagnetic ion-cyclotron (left-hand) mode is unstable
# and grows at gamma/Omega_ci = 0.162, converting perpendicular ion thermal
# energy into wave magnetic energy. The electrons are cold and enter only through
# the Ohm law.
#
# Parameters follow the FLEKS deck `tests/pcai` (beta_parallel = 1,
# T_perp/T_parallel = 3, k d_i = 2*pi/10.5), whose reference growth rate comes
# from *Key Notes in Plasma Physics* section 30.8.1 and is reproduced by the
# kinetic dispersion solver PlasmaBO at these parameters.
#
# FLEKS seeds this mode from particle noise; a Vlasov code has none, so both
# counter-propagating (+k and -k) left-hand ion-cyclotron eigenmodes are seeded
# explicitly at total RMS delta-B_perp/B0 = 1e-4 together with their matching
# ideal-Alfven velocity perturbations (delta-u_perp = -/+ delta-B_perp). Seeding
# only +k leaves the v_x > 0 half of the distribution un-scattered and stalls
# the anisotropy relaxation at ~2.6; seeding both +/-k scatters both resonant
# populations (v_res = -/+ (Omega_ci - omega_r)/k) and relaxes T_perp/T_parallel
# down to ~1.85, matching the marginal-stability threshold.
#
# Observables (the four panels of the FLEKS diagnostic figure):
#  (a) u_y(x, t),  (b) |U_i|(t),  (c) P_perp/P_parallel(t),  (d) |B_perp|(t).

include(joinpath(@__DIR__, "example_utils.jl"))

using LingXiaoBoltz
using KernelAbstractions

"""
    setup_pcai_demo(; Nx=8, Nv=(12,8,8), P=4, beta_par=1.0, anisotropy=3.0,
                      kd=2π/10.5, amp=1e-4, handedness=1, counter_propagating=true)

Configure the `Simulation` for the PCAI demo and seed the left-hand ion-cyclotron
mode. By default (`counter_propagating = true`), both `+k` and `-k` left-hand
eigenmodes are superposed at equal amplitude `amp / √2` (preserving total RMS
`δB_⊥ = amp`), which scatters both `v_x < 0` and `v_x > 0` resonant ions and
forms a standing wave at saturation. `P = 4` is the default because it avoids
the late-time low-order DG instability seen in the `P = 3` run while preserving
the measured linear dispersion.
"""
function setup_pcai_demo(;
        Nx::Integer = 8,
        Nv::NTuple{3, Integer} = (12, 8, 8),
        P::Integer = 4,
        Te::Real = 0.0,
        beta_par::Real = 1.0,
        anisotropy::Real = 3.0,
        kd::Real = 2π / 10.5,
        amp::Real = 1.0e-4,
        handedness::Int = 1,
        counter_propagating::Bool = true,
        FT::Type = Float64
    )
    L = 2π / kd
    t_par = Float64(beta_par) / 2
    t_perp = t_par * Float64(anisotropy)

    sim = Simulation(
        CPU();
        dim = 1, Nx = Nx, Nv = Nv,
        x_bounds = (0.0, L),
        v_bounds = ((-3.0, 3.0), (-5.0, 5.0), (-5.0, 5.0)),
        Bx = 1.0, Te = Float64(Te),
        P = P, FT = FT, FTF = FT,
        periodic_x = true, periodic_v = false
    )

    (; grid, basis, pool, mgr) = sim
    ξ = basis.ξ
    P = length(ξ)
    vol = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8
    coords = Array(pool.block_coords)

    shape(vx, vy, vz) = exp(-(vx^2 / (2 * t_par) + (vy^2 + vz^2) / (2 * t_perp)))

    # Normalisation on one spatial element (each element carries a velocity grid).
    norm_v = 0.0
    for b in 1:mgr.n_active
        coords[1, b] == 1 || continue
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
            vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
            norm_v += basis.w[β] * basis.w[γ] * basis.w[δ] * shape(vx, vy, vz)
        end
    end
    norm_v *= vol

    # Bi-Maxwellian with the transverse drift of the seeded eigenmode(s),
    # f = g_par(vx) g_perp(v_y - u_y, v_z - u_z).
    # For counter-propagating (+k and -k) left-hand modes each of amplitude amp/√2:
    #   δB_y = √2 amp cos(kx),  δB_z = 0,
    #   δu_y = 0,               δu_z = -√2 handedness amp sin(kx).
    for b in 1:mgr.n_active
        ix = coords[1, b]
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:P
            x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[α] + 1) * grid.dx
            if counter_propagating
                uy = 0.0
                uz = -sqrt(2.0) * handedness * amp * sin(kd * x)
            else
                uy = -amp * cos(kd * x)
                uz = -handedness * amp * sin(kd * x)
            end
            for δ in 1:P, γ in 1:P, β in 1:P
                vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
                vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
                vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
                pool.f[β, γ, δ, α, b] = 1 / norm_v *
                    exp(-(vx^2 / (2 * t_par) + ((vy - uy)^2 + (vz - uz)^2) / (2 * t_perp)))
            end
        end
    end

    # Transverse magnetic perturbation matching the seeded mode(s).
    for ix in 1:Nx, α in 1:P
        x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[α] + 1) * grid.dx
        if counter_propagating
            sim.fields.By[α, ix] = sqrt(2.0) * amp * cos(kd * x)
            sim.fields.Bz[α, ix] = 0.0
        else
            sim.fields.By[α, ix] = amp * cos(kd * x)
            sim.fields.Bz[α, ix] = handedness * amp * sin(kd * x)
        end
    end

    compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
    compute_ohm_electric_field!(
        sim.fields, sim.basis, sim.grid.dx_inv;
        Te = Float64(Te), periodic = true
    )
    return sim
end

"GLL-weighted spatial mean of a nodal field, `sqrt(<f²>)`."
function _rms(field, basis, grid)
    Nx = size(field, 2)
    acc = 0.0
    for ix in 1:Nx, α in eachindex(basis.ξ)
        acc += 0.5 * grid.dx * basis.w[α] * field[α, ix]^2
    end
    return sqrt(acc / (Nx * grid.dx))
end

"Volume-averaged `(T_parallel, T_perp)` of the ion distribution."
function _temperatures(sim)
    (; grid, basis, pool, fields, mgr) = sim
    ξ = basis.ξ
    P = length(ξ)
    vol = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8
    coords = Array(pool.block_coords)
    m0, qpar, qperp = 0.0, 0.0, 0.0
    for b in 1:mgr.n_active
        ix = coords[1, b]
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:P
            wx = 0.5 * grid.dx * basis.w[α]
            ux, uy, uz = fields.ux[α, ix], fields.uy[α, ix], fields.uz[α, ix]
            for δ in 1:P, γ in 1:P, β in 1:P
                wt = wx * basis.w[β] * basis.w[γ] * basis.w[δ] * vol
                vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
                vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
                vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
                f = pool.f[β, γ, δ, α, b]
                m0 += wt * f
                qpar += wt * f * (vx - ux)^2
                qperp += 0.5 * wt * f * ((vy - uy)^2 + (vz - uz)^2)
            end
        end
    end
    return (; T_par = qpar / m0, T_perp = qperp / m0)
end

"""
    run_demo_pcai(; n_steps=4500, dt=0.02, sample_every=50, kwargs...)

Advance the PCAI and collect the four FLEKS diagnostics. The default `t = 90` covers the
exponential phase, saturation at `t ≈ 50`, and about 40 `Ω_ci^-1` of the saturated state.
"""
function run_demo_pcai(;
        n_steps::Integer = example_steps(4500),
        dt::Real = 0.02,
        sample_every::Integer = 50,
        kwargs...
    )
    sim = setup_pcai_demo(; kwargs...)
    (; grid, basis, fields) = sim
    ξ = basis.ξ
    P = length(ξ)
    Nx = size(fields.n, 2)

    xs = Float64[]
    for ix in 1:Nx, α in 1:P
        push!(xs, grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[α] + 1) * grid.dx)
    end

    sample() = begin
        ux, uy, uz = fields.ux, fields.uy, fields.uz
        uloc = zeros(Float64, Nx * P)
        for ix in 1:Nx, α in 1:P
            uloc[(ix - 1) * P + α] = uy[α, ix]
        end
        dU = sqrt(
            sum(
                0.5 * grid.dx * basis.w[α] *
                    (ux[α, ix]^2 + uy[α, ix]^2 + uz[α, ix]^2)
                    for ix in 1:Nx, α in 1:P
            ) / (Nx * grid.dx)
        )
        t = _temperatures(sim)
        dBy = _rms(fields.By, basis, grid)
        dBz = _rms(fields.Bz, basis, grid)
        dB = hypot(dBy, dBz)  # total transverse magnetic field, not just By
        budget = compute_energy_partition(
            fields, sim.pool, basis, grid, sim.mgr;
            Te = Float64(get(sim.metadata, "Te", 0.0)),
            include_electric = false,  # hybrid-Darwin Hamiltonian
        )
        (;
            uy = uloc, dU = dU, aniso = t.T_perp / t.T_par, dB = dB,
            dBy = dBy, dBz = dBz,
            T_par = t.T_par, T_perp = t.T_perp, E_tot = budget.E_tot,
        )
    end

    times = Float64[0.0]
    uy_profile = Vector{Vector{Float64}}()
    dU_hist = Float64[]
    aniso = Float64[]
    dB_hist = Float64[]
    dBy_hist = Float64[]
    dBz_hist = Float64[]
    Tpar_hist = Float64[]
    Tperp_hist = Float64[]
    Etot_hist = Float64[]

    s0 = sample()
    push!(uy_profile, s0.uy)
    push!(dU_hist, s0.dU)
    push!(aniso, s0.aniso)
    push!(dB_hist, s0.dB)
    push!(dBy_hist, s0.dBy)
    push!(dBz_hist, s0.dBz)
    push!(Tpar_hist, s0.T_par)
    push!(Tperp_hist, s0.T_perp)
    push!(Etot_hist, s0.E_tot)

    for s in 1:n_steps
        step!(sim; dt = dt, apply_limiter = false)
        if s % sample_every == 0
            push!(times, s * dt)
            sm = sample()
            push!(uy_profile, sm.uy)
            push!(dU_hist, sm.dU)
            push!(aniso, sm.aniso)
            push!(dB_hist, sm.dB)
            push!(dBy_hist, sm.dBy)
            push!(dBz_hist, sm.dBz)
            push!(Tpar_hist, sm.T_par)
            push!(Tperp_hist, sm.T_perp)
            push!(Etot_hist, sm.E_tot)
        end
    end

    print_timer(stdout, sim.timer)
    return (;
        sim = sim, x = xs, t = times, uy = uy_profile,
        dU = dU_hist, aniso = aniso, dB = dB_hist,
        dBy = dBy_hist, dBz = dBz_hist,
        T_par = Tpar_hist, T_perp = Tperp_hist, E_tot = Etot_hist,
        gamma_ref = 0.1621, omega_ref = 0.5805,
        t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Running Proton Cyclotron Anisotropy Instability demonstration...")
    res = run_demo_pcai()
    println("Done! Propagated to t = $(round(res.t_final, digits = 2)).")
    println(
        "  |B_perp| grew from $(round(res.dB[1], sigdigits = 3)) ",
        "to $(round(res.dB[end], sigdigits = 3))"
    )
    println(
        "  T_perp/T_parallel relaxed from $(round(res.aniso[1], digits = 3)) ",
        "to $(round(res.aniso[end], digits = 3))"
    )
    println("  theory: gamma/Omega_ci = $(res.gamma_ref)")
end
