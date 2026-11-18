# ==============================================================================
# `whistler` deck — right-hand Hall-whistler dispersion & electron inertia
# (Phase 16, Milestone 83).
#
# Physics: parallel-propagating right-hand circularly polarised electromagnetic
# mode (handedness = -1, A₋(t) ∝ exp(-iωt)) in a cold/low-β uniform proton
# plasma with B₀ = (1, 0, 0). The mode is carried by the Hall term (J × B)/n in
# the generalised Ohm law, with optional electron inertia E_in = +(m_e/n) ∂_t J.
#
# Exact cold-ion Hall-MHD dispersion root (in LingXiaoDG hybrid units, Ω_ci = 1,
# d_i = 1, v_A = 1):
#   ω(1 + k² m_e) = ω / (ω + 1) + k²
#   ⟹ ω²(1 + k² m_e) - k²(1 - m_e)ω - k² = 0
#   ⟹ ω(k, m_e) = [k²(1 - m_e) + √(k⁴(1 - m_e)² + 4k²(1 + k² m_e))] / [2(1 + k² m_e)]
#
# The corresponding ion velocity eigenmode relation from Faraday + Lorentz is
#   u_⊥(x) = -[ω / (k(ω + 1))] B_⊥(x),
# which suppresses excitation of the backward left-hand ion-cyclotron branch.
# ==============================================================================

"""
    whistler_reference(kd; electron_mass=0.0) -> NamedTuple

Exact cold-ion Hall-MHD whistler dispersion root `(; kd, electron_mass, omega,
gamma, u_over_b)` in hybrid units (`Ω_ci = d_i = 1`).
"""
function whistler_reference(kd::Real; electron_mass::Real = 0.0)
    k = Float64(kd)
    me = Float64(electron_mass)
    denom = 2 * (1 + k^2 * me)
    bterm = k^2 * (1 - me)
    omega = (bterm + sqrt(bterm^2 + 4 * k^2 * (1 + k^2 * me))) / denom
    u_over_b = -omega / (k * (omega + 1.0))
    return (; kd = k, electron_mass = me, omega = omega, gamma = 0.0, u_over_b = u_over_b)
end

"""
    setup_whistler(; tier, kd=0.3, beta=0.02, amp=1e-4, electron_mass=0.0, ...)

Build the `whistler` deck at wavenumber `kd` and optional `electron_mass`.
Returns `(sim, spec, ref)`.
"""
function setup_whistler(;
        tier::Symbol = physics_tier(),
        kd::Real = 0.3,
        beta::Real = 0.02,
        amp::Real = 1.0e-4,
        electron_mass::Real = 0.0,
        Nx::Union{Nothing, Integer} = nothing,
        Nv::Union{Nothing, NTuple{3, Integer}} = nothing,
        t_end::Union{Nothing, Real} = nothing,
        dt::Real = 0.02
    )
    k = Float64(kd)
    L = 2π / k
    t_ion = Float64(beta) / 2
    ref = whistler_reference(k; electron_mass = electron_mass)
    nxe = Nx === nothing ? (tier === :full ? 12 : 8) : Int(Nx)
    nv = Nv === nothing ? (tier === :full ? (12, 10, 10) : (8, 8, 8)) : Nv
    # Ensure at least ~1.5 wave periods in the fitting window
    period = 2π / ref.omega
    tend = t_end === nothing ? max(24.0, 1.6 * period) : Float64(t_end)
    emodel = electron_mass > 0 ? :inertial : :isothermal

    spec = DeckSpec(
        name = electron_mass > 0 ? :whistler_inertial : :whistler,
        tier = tier, Nx = nxe, P = 3, Nv = nv,
        x_bounds = (0.0, L),
        v_bounds = ((-1.5, 1.5), (-1.5, 1.5), (-1.5, 1.5)),
        Bx = 1.0, Te = 0.0, T_par = t_ion, T_perp = t_ion,
        dt = dt, t_end = tend,
        electron_model = emodel, electron_mass = electron_mass
    )
    sim = build_deck(spec)
    # Right-hand circularly polarised whistler: B_y = A cos(kx), B_z = -A sin(kx)
    seed_transverse_B!(sim, k, amp; handedness = -1)
    u_amp = ref.u_over_b * Float64(amp)
    fill_bimaxwellian!(
        sim; n0 = 1.0, T_par = t_ion, T_perp = t_ion,
        drift_fn = x -> (0.0, u_amp * cos(k * x), -u_amp * sin(k * x))
    )
    compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
    compute_ohm_electric_field!(
        sim.fields, sim.basis, sim.grid.dx_inv;
        Te = 0.0, periodic = true
    )
    return sim, spec, ref
end

"""
    measure_whistler(sim, t; k) -> NamedTuple

Sample both circular polarisations (`ap`, `am`) of the transverse magnetic field.
For the right-hand whistler (`handedness = -1`), `am` is the primary mode.
"""
function measure_whistler(sim, t; k)
    ap, am = helicity(sim.fields.By, sim.fields.Bz, sim.basis, sim.grid, k)
    return (
        t = Float64(t), ap = abs(ap), am = abs(am),
        ap_re = real(ap), ap_im = imag(ap),
        am_re = real(am), am_im = imag(am),
    )
end

"""
    run_whistler(; kwargs...) -> NamedTuple

Run the whistler deck and fit `(omega, gamma)` on the right-hand mode `A₋(t)`.
"""
function run_whistler(; kwargs...)
    sim, spec, ref = setup_whistler(; kwargs...)
    k = 2π / (spec.x_bounds[2] - spec.x_bounds[1])
    hist = run_deck(sim, spec; measure = (s, t) -> measure_whistler(s, t; k = k))
    ts = [x.t for x in hist]
    aminus = complex.([x.am_re for x in hist], [x.am_im for x in hist])
    fit = fit_mode(ts, aminus; t1 = 0.1 * spec.t_end, t2 = 0.95 * spec.t_end)
    return (; sim, spec, ref, hist, k, fit)
end

