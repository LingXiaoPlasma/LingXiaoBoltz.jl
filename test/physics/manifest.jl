# ==============================================================================
# Deck manifest (Phase 16, M80) — the single source of truth for the physics
# decks: parameters, frozen reference values and tolerances.
#
# `measured` fields are the numbers observed at the `ci` tier on the commit that
# introduced the deck. They are printed by the tests and published in
# `docs/src/physics_decks.md`; a change to them is a physics change and must be
# justified in the PR that moves them.
# ==============================================================================

"""
    IAW_DECK

Ion acoustic wave deck. `T_e/T_i = 12.5` puts the ion response at
`ζ = √(T_e/2T_i) = 2.5`: the mode is still oscillatory with a few-percent
Landau rate. `T_i_cold = 0.01` (`T_e/T_i = 100`) is the cold-ion limit, where
the frequency must approach the fluid value `k c_s`.
"""
const IAW_DECK = (
    name = "iaw",
    kd = 2π / 16,
    Te = 1.0,
    Ti = 0.08,            # T_e/T_i = 12.5, ζ = 2.5
    Ti_cold = 0.01,       # T_e/T_i = 100, fluid limit / damping floor
    amp = 0.02,
    measured = (
        omega_over_kcs_cold = 1.02,
        omega_over_kcs = 1.152,
        gamma_over_omega = -0.0088,
        mass_drift = 2.5e-9,
    ),
    tol = (
        omega_cold = 0.06,          # |ω/(k c_s) - 1| in the cold limit
        omega_shift = (1.04, 1.25), # ω(T_i)/ω(T_i→0), the kinetic upshift
        gamma_max = 0.05,           # |γ|/ω must stay a small damping rate
    ),
)

"""
    PCAI_DECK

Proton cyclotron anisotropy instability deck (FLEKS `tests/pcai` parameters).
`gamma_over_omegaci = 0.1621` and `omega_over_omegaci = 0.5805` are the
PlasmaBO roots at the translated SI parameters and reproduce the FLEKS value
0.162 quoted in that deck's README.
"""
const PCAI_DECK = (
    name = "pcai",
    kd = 2π / 10.5,
    beta_par = 1.0,
    anisotropy = 3.0,
    amp = 1.0e-4,
    reference = (; omega_over_omegaci = 0.5805, gamma_over_omegaci = 0.1621),
    measured = (; gamma_over_omegaci = 0.1547, amp_growth = 74.8),
    tol = (
        gamma_rel = 0.2,     # |γ_meas - γ_ref| / γ_ref
        r2_min = 0.99,        # exponential-window quality
        amp_growth_min = 20.0,
        helicity_max = 1.0e-3,
        energy_rel = 0.05,
        control_growth_max = 3.0,
    ),
)
