# ==============================================================================
# `iaw` deck — unmagnetised ion acoustic wave (Phase 16, Milestone 81).
#
# Physics: a single sinusoidal ion density perturbation in a uniform, unmagnetised
# (B₀ = 0), Maxwellian proton plasma. The only restoring force is the electron
# pressure gradient in the generalised Ohm law, E = -(T_e/n)∇n, because B = 0
# removes the motional and Hall terms. The wave is therefore a pure test of the
# pressure branch plus kinetic-ion Landau damping.
#
# Reference: ω = k c_s with c_s = √(T_e/m_i) = √T_e in hybrid units. The damping
# rate has no closed form at ζ ≈ 2-3; the deck records it and compares it with
# the weak-damping estimate γ/ω ≈ -√π ζ³ e^{-ζ²} (ζ = √(T_e/2T_i)) as an
# order-of-magnitude check, and gates the *physical* damping against a
# numerical-dissipation floor measured with the same grid at T_e/T_i = 100.
#
# `T_e/T_i = 12.5` puts ζ = 2.5, the smallest ratio at which the mode is still
# oscillatory with a measurable (few-percent) Landau rate. Lower ratios are
# aperiodically damped; higher ratios have a rate below the numerical floor.
# ==============================================================================

"""
    setup_iaw(; tier, Te=1.0, Ti=0.08, kd=2π/16, amp=0.02, t_end, Nv, Nx)

Build the `iaw` deck: one wavelength in the box, `f = n(x) g(v)` with a single
cosine density perturbation. Returns `(sim, spec)`.
"""
function setup_iaw(;
        tier::Symbol = physics_tier(),
        Te::Real = 1.0,
        Ti::Real = 0.08,
        kd::Real = 2π / 16,
        amp::Real = 0.02,
        electron_model::Symbol = :isothermal,
        gamma_e::Real = 5 / 3,
        Nx::Union{Nothing, Integer} = nothing,
        Nv::Union{Nothing, NTuple{3, Integer}} = nothing,
        t_end::Union{Nothing, Real} = nothing,
        dt::Real = 0.02
    )
    k = Float64(kd)          # d_i = 1
    L = 2π / k
    nxe = Nx === nothing ? (tier === :full ? 12 : 8) : Int(Nx)
    nv = Nv === nothing ? (tier === :full ? (24, 10, 10) : (16, 8, 8)) : Nv
    tend = t_end === nothing ? (tier === :full ? 48.0 : 32.0) : Float64(t_end)
    cs = electron_model === :adiabatic ? sqrt(Float64(gamma_e) * Float64(Te)) : sqrt(Float64(Te))

    spec = DeckSpec(
        name = electron_model === :adiabatic ? :iaw_adiabatic : :iaw,
        tier = tier, Nx = nxe, P = 3, Nv = nv,
        x_bounds = (0.0, L),
        v_bounds = ((-2.5, 2.5), (-2.0, 2.0), (-2.0, 2.0)),
        Bx = 0.0, Te = Te, T_par = Ti, T_perp = Ti,
        dt = dt, t_end = tend,
        electron_model = electron_model, gamma_e = gamma_e
    )
    sim = build_deck(spec)
    fill_acoustic_mode!(sim; n0 = 1.0, T = Ti, k = k, amp = amp, cs = cs)
    compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
    compute_ohm_electric_field!(
        sim.fields, sim.basis, sim.grid.dx_inv;
        Te = Float64(Te), gamma_e = Float64(gamma_e),
        electron_model = electron_model, periodic = true
    )
    return sim, spec
end

"""
    measure_iaw(sim, t; k) -> NamedTuple

Sample the complex amplitudes of the density and electric-field modes. Kept
cheap (one quadrature pass per field) because it runs every step; the energy
partition is only evaluated at the endpoints.
"""
function measure_iaw(sim, t; k)
    (; fields, basis, grid) = sim
    an = mode_coeff(fields.n, basis, grid, k)
    ae = mode_coeff(fields.Ex, basis, grid, k)
    return (
        t = Float64(t),
        n_amp = abs(an), n_phase = angle(an),
        e_amp = abs(ae), e_phase = angle(ae),
    )
end

"""
    run_iaw(; kwargs...) -> NamedTuple

Run the deck and return `(; sim, spec, hist, k, omega, gamma, ...)`.
"""
function run_iaw(; kwargs...)
    sim, spec = setup_iaw(; kwargs...)
    k = 2π / (spec.x_bounds[2] - spec.x_bounds[1])
    hist = run_deck(sim, spec; measure = (s, t) -> measure_iaw(s, t; k = k))
    return (; sim, spec, hist, k)
end

"""
    iaw_reference(Te, Ti) -> NamedTuple

Analytic reference for the deck: `(; omega, zeta, gamma_over_omega_weak)`.
`gamma_over_omega_weak` is the weak-damping estimate `-√π ζ³ e^{-ζ²}`, valid for
ζ ≳ 2; it is reported for orientation, not used as a gate.
"""
function iaw_reference(Te, Ti)
    k = 2π / 16
    cs = sqrt(Float64(Te))
    zeta = sqrt(Float64(Te) / (2 * Float64(Ti)))
    gow = -sqrt(π) * zeta^3 * exp(-zeta^2)
    return (; omega = k * cs, cs = cs, zeta = zeta, gamma_over_omega_weak = gow)
end
