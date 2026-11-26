module Normalization

using LingXiaoBase: AbstractPlasmaUnits
using LingXiaoPhysics: E_SI, MP_SI, MU0_SI

export HybridUnits, to_normalized_velocity, to_si_velocity,
    to_normalized_length, to_si_length,
    to_normalized_time, to_si_time,
    to_normalized_B, to_si_B,
    to_normalized_E, to_si_E,
    to_normalized_density, to_si_density

"""
    HybridUnits{T<:AbstractFloat} <: AbstractPlasmaUnits

Holds the characteristic reference scales for dimensionless normalization in the hybrid-Vlasov system.

In normalized units:
- `q_i / m_i = 1`
- `μ₀ = 1`
- `e = 1`
- `B₀ = 1`
- `n₀ = 1`
- `v_A = 1`
- `Ω_ci = 1`
- `d_i = 1`
"""
struct HybridUnits{T <: AbstractFloat} <: AbstractPlasmaUnits
    # Primary scales (SI)
    B0::T       # Reference magnetic field [T]
    n0::T       # Reference ion number density [m⁻³]
    m_i::T      # Ion mass [kg]
    q_i::T      # Ion charge [C]

    # Derived scales (SI)
    vA::T       # Alfvén speed: B₀ / √(μ₀ n₀ m_i) [m/s]
    Omega_ci::T # Ion cyclotron frequency: q_i B₀ / m_i [rad/s]
    di::T       # Ion inertial length (skin depth): v_A / Ω_ci [m]
    E0::T       # Reference electric field: v_A B₀ [V/m]
    J0::T       # Reference current density: B₀ / (μ₀ d_i) [A/m²]
    P0::T       # Reference pressure: B₀² / μ₀ [Pa]
end

"""
    HybridUnits(; B0=1e-9, n0=5e6, m_i=MP_SI, q_i=E_SI, mu0=MU0_SI, T=Float64)

Construct a `HybridUnits` struct with default typical solar wind parameters (B₀ = 1 nT, n₀ = 5 cm⁻³).
"""
function HybridUnits(;
        B0::Real = 1.0e-9,
        n0::Real = 5.0e6,
        m_i::Real = MP_SI,
        q_i::Real = E_SI,
        mu0::Real = MU0_SI,
        T::Type{<:AbstractFloat} = Float64
    )
    B0_T = T(B0)
    n0_T = T(n0)
    mi_T = T(m_i)
    qi_T = T(q_i)
    mu0_T = T(mu0)

    vA = B0_T / sqrt(mu0_T * n0_T * mi_T)
    Omega_ci = qi_T * B0_T / mi_T
    di = vA / Omega_ci
    E0 = vA * B0_T
    J0 = B0_T / (mu0_T * di)
    P0 = (B0_T^2) / mu0_T

    return HybridUnits{T}(B0_T, n0_T, mi_T, qi_T, vA, Omega_ci, di, E0, J0, P0)
end

# Unit conversion helpers
to_normalized_velocity(u_si, units::HybridUnits) = u_si / units.vA
to_si_velocity(u_norm, units::HybridUnits) = u_norm * units.vA

to_normalized_length(x_si, units::HybridUnits) = x_si / units.di
to_si_length(x_norm, units::HybridUnits) = x_norm * units.di

to_normalized_time(t_si, units::HybridUnits) = t_si * units.Omega_ci
to_si_time(t_norm, units::HybridUnits) = t_norm / units.Omega_ci

to_normalized_B(B_si, units::HybridUnits) = B_si / units.B0
to_si_B(B_norm, units::HybridUnits) = B_norm * units.B0

to_normalized_E(E_si, units::HybridUnits) = E_si / units.E0
to_si_E(E_norm, units::HybridUnits) = E_norm * units.E0

to_normalized_density(n_si, units::HybridUnits) = n_si / units.n0
to_si_density(n_norm, units::HybridUnits) = n_norm * units.n0

end # module Normalization
