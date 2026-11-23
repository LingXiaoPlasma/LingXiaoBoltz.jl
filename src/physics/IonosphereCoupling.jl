module IonosphereCoupling

using LinearAlgebra: LinearAlgebra, dot, cross, norm, mul!
using StaticArrays
using Krylov
using ..BasisGLL: GLLBasis, gll_basis
using ..Grids: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using ..FieldSolver: fill_current_density_3d!
using ..Workspace: StepWorkspace
using ..KernelsVlasovCPU: _use_native_cpu

export AbstractConductanceModel,
    UniformConductance,
    SolarEUVConductance,
    CustomConductance,
    IonosphereCoupler,
    update_ionosphere!,
    apply_ionosphere_fields_3d!,
    apply_ionosphere_particles_3d!,
    cross_polar_cap_potential

# ==============================================================================
# Ionospheric Conductance Models
# ==============================================================================

"""
    AbstractConductanceModel

Abstract supertype for height-integrated ionospheric Pedersen and Hall conductance
models ``(\\Sigma_P, \\Sigma_H)`` evaluated on the 2D spherical thin-shell ionosphere.
"""
abstract type AbstractConductanceModel end

"""
    UniformConductance(sigma_P, sigma_H = 0.0)

Spatially uniform height-integrated Pedersen conductance `sigma_P > 0` and Hall
conductance `sigma_H` (in normalized hybrid units where ``\\Sigma_A = 1 / v_A``).
"""
struct UniformConductance{FT <: AbstractFloat} <: AbstractConductanceModel
    sigma_P::FT
    sigma_H::FT
    function UniformConductance{FT}(sigma_P::Real, sigma_H::Real) where {FT <: AbstractFloat}
        (isfinite(sigma_P) && sigma_P > 0) ||
            throw(ArgumentError("sigma_P must be finite and strictly positive (got $sigma_P)"))
        isfinite(sigma_H) || throw(ArgumentError("sigma_H must be finite (got $sigma_H)"))
        return new{FT}(FT(sigma_P), FT(sigma_H))
    end
end

UniformConductance(sigma_P::Real, sigma_H::Real = 0.0; FT::Type{<:AbstractFloat} = Float64) =
    UniformConductance{FT}(sigma_P, sigma_H)

"""
    SolarEUVConductance(; sigma_P_day = 10.0, sigma_H_day = 15.0,
                        sigma_P_night = 1.0, sigma_H_night = 0.5,
                        sun_dir = (-1.0, 0.0, 0.0), exponent = 0.5, FT = Float64)

Dayside solar-EUV conductance model parameterized by the solar zenith angle ``\\chi``
(``\\cos\\chi = \\hat{\\mathbf{r}} \\cdot \\hat{\\mathbf{s}}``):
```math
\\Sigma_P(\\chi) = \\sqrt{\\Sigma_{P,\\text{night}}^2 + (\\Sigma_{P,\\text{day}} \\max(0, \\cos\\chi)^\\alpha)^2}, \\quad
\\Sigma_H(\\chi) = \\sqrt{\\Sigma_{H,\\text{night}}^2 + (\\Sigma_{H,\\text{day}} \\max(0, \\cos\\chi)^\\alpha)^2}.
```
Default `sun_dir = (-1, 0, 0)` matches solar wind flowing in the `+x` direction.
"""
struct SolarEUVConductance{FT <: AbstractFloat} <: AbstractConductanceModel
    sigma_P_day::FT
    sigma_H_day::FT
    sigma_P_night::FT
    sigma_H_night::FT
    sun_dir::SVector{3, FT}
    exponent::FT
end

function SolarEUVConductance(;
        sigma_P_day::Real = 10.0,
        sigma_H_day::Real = 15.0,
        sigma_P_night::Real = 1.0,
        sigma_H_night::Real = 0.5,
        sun_dir::Tuple{Real, Real, Real} = (-1.0, 0.0, 0.0),
        exponent::Real = 0.5,
        FT::Type{<:AbstractFloat} = Float64
    )
    (isfinite(sigma_P_day) && sigma_P_day >= 0) ||
        throw(ArgumentError("sigma_P_day must be finite and >= 0 (got $sigma_P_day)"))
    (isfinite(sigma_H_day) && sigma_H_day >= 0) ||
        throw(ArgumentError("sigma_H_day must be finite and >= 0 (got $sigma_H_day)"))
    (isfinite(sigma_P_night) && sigma_P_night > 0) ||
        throw(ArgumentError("sigma_P_night must be finite and strictly positive (got $sigma_P_night)"))
    (isfinite(sigma_H_night) && sigma_H_night >= 0) ||
        throw(ArgumentError("sigma_H_night must be finite and >= 0 (got $sigma_H_night)"))
    (isfinite(exponent) && exponent > 0) ||
        throw(ArgumentError("exponent must be finite and > 0 (got $exponent)"))
    s = SVector{3, FT}(FT(sun_dir[1]), FT(sun_dir[2]), FT(sun_dir[3]))
    sn = norm(s)
    sn > zero(FT) || throw(ArgumentError("sun_dir must be a nonzero vector"))
    return SolarEUVConductance{FT}(
        FT(sigma_P_day), FT(sigma_H_day), FT(sigma_P_night), FT(sigma_H_night),
        s / sn, FT(exponent)
    )
end

"""
    CustomConductance(fn)

User-supplied conductance callback `fn(theta, phi, t) -> (sigma_P, sigma_H)` where
`theta ∈ [0, π]` is dipole colatitude, `phi ∈ [0, 2π)` is dipole longitude, and `t` is
simulation time. `sigma_P` must be strictly positive everywhere.
"""
struct CustomConductance{F} <: AbstractConductanceModel
    fn::F
end

@inline function _eval_conductance(
        m::UniformConductance{FT}, theta::FT, phi::FT, r_hat::SVector{3, FT}, t::FT
    ) where {FT}
    return (m.sigma_P, m.sigma_H)
end

@inline function _eval_conductance(
        m::SolarEUVConductance{FT}, theta::FT, phi::FT, r_hat::SVector{3, FT}, t::FT
    ) where {FT}
    c = max(zero(FT), dot(r_hat, m.sun_dir))
    f = c > zero(FT) ? c^m.exponent : zero(FT)
    sp = hypot(m.sigma_P_night, m.sigma_P_day * f)
    sh = hypot(m.sigma_H_night, m.sigma_H_day * f)
    return (sp, sh)
end

@inline function _eval_conductance(
        m::CustomConductance, theta::FT, phi::FT, r_hat::SVector{3, FT}, t::FT
    ) where {FT}
    sp, sh = m.fn(theta, phi, t)
    sp_f = FT(sp)
    sh_f = FT(sh)
    (isfinite(sp_f) && sp_f > zero(FT)) ||
        throw(ArgumentError("CustomConductance returned invalid sigma_P = $sp (must be finite and > 0)"))
    isfinite(sh_f) ||
        throw(ArgumentError("CustomConductance returned non-finite sigma_H = $sh"))
    return (sp_f, sh_f)
end

# ==============================================================================
# Dipole Orthonormal Frame Helpers
# ==============================================================================

function _dipole_frame(moment::SVector{3, FT}) where {FT}
    m_norm = norm(moment)
    m_norm > zero(FT) || throw(ArgumentError("dipole_moment must be nonzero"))
    # Magnetic north axis e3 = -m_hat (for Earth-like moment = (0, 0, -M0), e3 = +z).
    e3 = -moment / m_norm
    if abs(e3[1]) < FT(1.0e-12) && abs(e3[2]) < FT(1.0e-12) && e3[3] > zero(FT)
        return (
            SVector{3, FT}(one(FT), zero(FT), zero(FT)),
            SVector{3, FT}(zero(FT), one(FT), zero(FT)),
            SVector{3, FT}(zero(FT), zero(FT), one(FT)),
        )
    end
    ref = abs(e3[1]) < FT(0.9) ?
        SVector{3, FT}(one(FT), zero(FT), zero(FT)) :
        SVector{3, FT}(zero(FT), one(FT), zero(FT))
    e2 = cross(e3, ref)
    e2 = e2 / norm(e2)
    e1 = cross(e2, e3)
    e1 = e1 / norm(e1)
    return (e1, e2, e3)
end

@inline function _dipole_B0_at(
        M0::FT, r::FT, theta::FT,
        r_hat::SVector{3, FT}, theta_hat::SVector{3, FT}
    ) where {FT}
    inv_r3 = M0 / (r * r * r)
    return inv_r3 * (-FT(2) * cos(theta) * r_hat - sin(theta) * theta_hat)
end

@inline function _dipole_B0_mag(M0::FT, r::FT, cos_theta::FT) where {FT}
    return (M0 / (r * r * r)) * sqrt(one(FT) + FT(3) * cos_theta * cos_theta)
end

@inline function _dipole_sin_I(cos_theta::FT) where {FT}
    return (FT(2) * cos_theta) / sqrt(one(FT) + FT(3) * cos_theta * cos_theta)
end

# ==============================================================================
# IonosphereCoupler Struct
# ==============================================================================

"""
    IonosphereCoupler(; center = (0.0, 0.0, 0.0), r_ib = 1.0, r_iono = r_ib,
                      r_fac = nothing, r_core = nothing,
                      dipole_moment = (0.0, 0.0, -5.0),
                      n_theta = 24, n_phi = 48,
                      conductance = UniformConductance(5.0, 0.0),
                      omega_rot = 0.0, use_dip_angle = true, sin_I_floor = 0.1,
                      particle_bc = :ionosphere, n_ib = 1.0, T_ib = 0.2, u_max = 2.0,
                      couple_interval = 1, update_per_stage = false,
                      rtol = 1e-8, maxiter = 500, FT = Float64)

3D3V magnetosphere–ionosphere (M-I) inner-boundary coupler.

Extracts field-aligned currents ``J_\\parallel = (\\mathbf{J} \\cdot \\mathbf{B}) / |\\mathbf{B}|``
at `r_fac >= r_ib`, maps them along dipole field lines to a 2D spherical thin-shell ionosphere
at `r_iono <= r_ib`, solves the height-integrated ionospheric Ohm's law
``-\\nabla_s \\cdot (\\mathbf{\\Sigma} \\cdot \\nabla_s \\Phi) = J_{r,I}^{\\text{down}}``
in both hemispheres, maps ``\\Phi + \\Phi_{\\text{corot}}`` back to the 3D inner boundary
(``r \\le r_{\\text{ib}}``) to compute ``\\mathbf{E}_{\\text{IB}}`` (with
``\\mathbf{E}_{\\text{IB}} \\cdot \\mathbf{B}_0 \\equiv 0``) and convection drift
``\\mathbf{u}_E = (\\mathbf{E}_{\\text{IB}} \\times \\mathbf{B}_0) / B_0^2``, and enforces the
coupled electric field and particle boundary conditions inside `step!`.
"""
mutable struct IonosphereCoupler{FT <: AbstractFloat, C <: AbstractConductanceModel}
    center::SVector{3, FT}
    r_ib::FT
    r_iono::FT
    r_fac::FT
    r_core::FT
    dipole_moment::SVector{3, FT}
    M0::FT
    e1::SVector{3, FT}
    e2::SVector{3, FT}
    e3::SVector{3, FT}
    n_theta::Int
    n_phi::Int
    theta_max::FT
    fac_theta_max::FT
    use_dip_angle::Bool
    sigma_0_ratio::FT
    neutralize_fac::Bool
    damp_radial_B1::Bool
    conductance::C
    omega_rot::FT
    particle_bc::Symbol
    n_ib::FT
    T_ib::FT
    u_max::FT
    couple_interval::Int
    update_per_stage::Bool
    rtol::FT
    maxiter::Int
    step_counter::Int
    initialized::Bool
    # Preallocated per-hemisphere shell fields (n_theta x n_phi)
    Jpar_N::Matrix{FT}
    Jpar_S::Matrix{FT}
    Jr_N::Matrix{FT}
    Jr_S::Matrix{FT}
    Phi_N::Matrix{FT}
    Phi_S::Matrix{FT}
    Phi_tot_N::Matrix{FT}
    Phi_tot_S::Matrix{FT}
    SigmaP_N::Matrix{FT}
    SigmaP_S::Matrix{FT}
    SigmaH_N::Matrix{FT}
    SigmaH_S::Matrix{FT}
    cache::Any
end

const _VALID_IONO_PARTICLE_BC = (:ionosphere, :absorbing)

function IonosphereCoupler(;
        center::Tuple{Real, Real, Real} = (0.0, 0.0, 0.0),
        r_ib::Real = 1.0,
        r_iono::Real = r_ib,
        r_fac::Union{Nothing, Real} = nothing,
        r_core::Union{Nothing, Real} = nothing,
        dipole_moment::Tuple{Real, Real, Real} = (0.0, 0.0, -5.0),
        n_theta::Int = 24,
        n_phi::Int = 48,
        theta_max::Real = 0.5 * pi,
        fac_theta_max::Real = deg2rad(70.0),
        conductance::AbstractConductanceModel = UniformConductance(5.0, 0.0),
        omega_rot::Real = 0.0,
        use_dip_angle::Bool = true,
        sigma_0_ratio::Real = 1000.0,
        neutralize_fac::Bool = true,
        damp_radial_B1::Bool = true,
        particle_bc::Symbol = :ionosphere,
        n_ib::Real = 1.0,
        T_ib::Real = 0.2,
        u_max::Real = 2.0,
        couple_interval::Int = 1,
        update_per_stage::Bool = false,
        rtol::Real = 1.0e-8,
        maxiter::Int = 500,
        FT::Type{<:AbstractFloat} = Float64
    )
    (isfinite(r_ib) && r_ib > 0) || throw(ArgumentError("r_ib must be finite and > 0 (got $r_ib)"))
    (isfinite(r_iono) && r_iono > 0 && r_iono <= r_ib) ||
        throw(ArgumentError("r_iono must satisfy 0 < r_iono <= r_ib (got r_iono=$r_iono, r_ib=$r_ib)"))
    r_fac_f = r_fac === nothing ? FT(r_ib) : FT(r_fac)
    (isfinite(r_fac_f) && r_fac_f >= FT(r_ib)) ||
        throw(ArgumentError("r_fac must be finite and >= r_ib (got $r_fac_f < $r_ib)"))
    r_core_f = r_core === nothing ? FT(0.35 * r_ib) : FT(r_core)
    (isfinite(r_core_f) && zero(FT) <= r_core_f < FT(r_ib)) ||
        throw(ArgumentError("r_core must satisfy 0 <= r_core < r_ib (got $r_core_f)"))
    n_theta >= 4 || throw(ArgumentError("n_theta must be >= 4 (got $n_theta)"))
    (n_phi >= 8 && iseven(n_phi)) ||
        throw(ArgumentError("n_phi must be an even integer >= 8 (got $n_phi)"))
    (isfinite(theta_max) && 0 < theta_max <= 0.5 * pi + 1.0e-12) ||
        throw(ArgumentError("theta_max must satisfy 0 < theta_max <= π/2 (got $theta_max)"))
    (isfinite(fac_theta_max) && 0 < fac_theta_max <= 0.5 * pi) ||
        throw(ArgumentError("fac_theta_max must satisfy 0 < fac_theta_max <= π/2 (got $fac_theta_max)"))
    isfinite(omega_rot) || throw(ArgumentError("omega_rot must be finite (got $omega_rot)"))
    (isfinite(sigma_0_ratio) && sigma_0_ratio > 0) ||
        throw(ArgumentError("sigma_0_ratio must be finite and > 0 (got $sigma_0_ratio)"))
    particle_bc in _VALID_IONO_PARTICLE_BC ||
        throw(ArgumentError("invalid particle_bc = $(repr(particle_bc)); expected one of $_VALID_IONO_PARTICLE_BC"))
    (isfinite(n_ib) && n_ib > 0) || throw(ArgumentError("n_ib must be finite and > 0 (got $n_ib)"))
    (isfinite(T_ib) && T_ib > 0) || throw(ArgumentError("T_ib must be finite and > 0 (got $T_ib)"))
    (isfinite(u_max) && u_max > 0) || throw(ArgumentError("u_max must be finite and > 0 (got $u_max)"))
    couple_interval >= 1 || throw(ArgumentError("couple_interval must be >= 1 (got $couple_interval)"))
    (isfinite(rtol) && rtol > 0) || throw(ArgumentError("rtol must be finite and > 0 (got $rtol)"))
    maxiter >= 1 || throw(ArgumentError("maxiter must be >= 1 (got $maxiter)"))

    c = SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3]))
    m = SVector{3, FT}(FT(dipole_moment[1]), FT(dipole_moment[2]), FT(dipole_moment[3]))
    M0 = norm(m)
    e1, e2, e3 = _dipole_frame(m)

    theta_max_f = min(FT(theta_max), FT(0.5 * pi))
    fac_theta_max_f = FT(fac_theta_max)

    return IonosphereCoupler{FT, typeof(conductance)}(
        c, FT(r_ib), FT(r_iono), r_fac_f, r_core_f, m, M0, e1, e2, e3,
        n_theta, n_phi, theta_max_f, fac_theta_max_f, use_dip_angle, FT(sigma_0_ratio),
        neutralize_fac, damp_radial_B1,
        conductance, FT(omega_rot), particle_bc, FT(n_ib), FT(T_ib), FT(u_max),
        couple_interval, update_per_stage, FT(rtol), maxiter, 0, false,
        zeros(FT, n_theta, n_phi), zeros(FT, n_theta, n_phi),
        zeros(FT, n_theta, n_phi), zeros(FT, n_theta, n_phi),
        zeros(FT, n_theta, n_phi), zeros(FT, n_theta, n_phi),
        zeros(FT, n_theta, n_phi), zeros(FT, n_theta, n_phi),
        zeros(FT, n_theta, n_phi), zeros(FT, n_theta, n_phi),
        zeros(FT, n_theta, n_phi), zeros(FT, n_theta, n_phi),
        nothing
    )
end

# ==============================================================================
# 2D Spherical-Shell Conservative Finite-Volume Elliptic Solver
# ==============================================================================

"""
Matrix-free linear operator for the conservative 2D spherical-shell ionospheric
elliptic equation `-∇_s · (Σ · ∇_s Φ) * A_ij = J_r^down * A_ij` in colatitude
`α ∈ (0, θ_max]` and periodic longitude `φ ∈ [0, 2π)`.
"""
struct _IonoShellOperator{FT}
    n_theta::Int
    n_phi::Int
    dtheta::FT
    dphi::FT
    sin_c::Vector{FT}       # sin(α_i) at cell centers i = 1..n_theta
    sin_f::Vector{FT}       # sin(α_{i-1/2}) at faces 1..n_theta+1
    s_aa::Matrix{FT}        # Σ_{αα} at cell centers
    s_ap::Matrix{FT}        # Σ_{αφ} at cell centers
    s_pp::Matrix{FT}        # Σ_{φφ} at cell centers
end

Base.size(op::_IonoShellOperator) = (op.n_theta * op.n_phi, op.n_theta * op.n_phi)
Base.size(op::_IonoShellOperator, d::Int) = d <= 2 ? op.n_theta * op.n_phi : 1
Base.eltype(::_IonoShellOperator{FT}) where {FT} = FT

@inline function _lin_idx(i::Int, j::Int, n_theta::Int)
    return i + n_theta * (j - 1)
end

@inline function _phi_wrap(j::Int, n_phi::Int)
    return j < 1 ? j + n_phi : (j > n_phi ? j - n_phi : j)
end

function LinearAlgebra.mul!(y::AbstractVector{FT}, op::_IonoShellOperator{FT}, x::AbstractVector{FT}) where {FT}
    nt = op.n_theta
    np = op.n_phi
    half_np = np >>> 1
    dth = op.dtheta
    dph = op.dphi
    inv_dth = inv(dth)
    inv_dph = inv(dph)
    inv_2dth = FT(0.5) * inv_dth
    inv_2dph = FT(0.5) * inv_dph
    sin_c = op.sin_c
    sin_f = op.sin_f
    s_aa = op.s_aa
    s_ap = op.s_ap
    s_pp = op.s_pp

    @inbounds for j in 1:np
        jm = _phi_wrap(j - 1, np)
        jp = _phi_wrap(j + 1, np)
        j_opp = _phi_wrap(j + half_np, np)
        j_opp_m = _phi_wrap(jm + half_np, np)
        j_opp_p = _phi_wrap(jp + half_np, np)

        for i in 1:nt
            phi_ij = x[_lin_idx(i, j, nt)]

            # --- South/high-alpha face (i + 1/2) ---
            if i < nt
                s_aa_p = FT(0.5) * (s_aa[i, j] + s_aa[i + 1, j])
                s_ap_p = FT(0.5) * (s_ap[i, j] + s_ap[i + 1, j])
                dphi_dth_p = (x[_lin_idx(i + 1, j, nt)] - phi_ij) * inv_dth
                phi_face_jp = FT(0.5) * (x[_lin_idx(i, jp, nt)] + x[_lin_idx(i + 1, jp, nt)])
                phi_face_jm = FT(0.5) * (x[_lin_idx(i, jm, nt)] + x[_lin_idx(i + 1, jm, nt)])
                dphi_dph_p = (phi_face_jp - phi_face_jm) * inv_2dph
                F_th_p = sin_f[i + 1] * s_aa_p * dphi_dth_p + s_ap_p * dphi_dph_p
            else
                # Homogeneous Dirichlet Φ = 0 at α = θ_max (ghost Φ_{nt+1, j} = -Φ_{nt, j})
                s_aa_p = s_aa[nt, j]
                dphi_dth_p = (-FT(2) * phi_ij) * inv_dth
                F_th_p = sin_f[nt + 1] * s_aa_p * dphi_dth_p
            end

            # --- North/low-alpha face (i - 1/2) ---
            if i > 1
                s_aa_m = FT(0.5) * (s_aa[i - 1, j] + s_aa[i, j])
                s_ap_m = FT(0.5) * (s_ap[i - 1, j] + s_ap[i, j])
                dphi_dth_m = (phi_ij - x[_lin_idx(i - 1, j, nt)]) * inv_dth
                phi_face_jp = FT(0.5) * (x[_lin_idx(i - 1, jp, nt)] + x[_lin_idx(i, jp, nt)])
                phi_face_jm = FT(0.5) * (x[_lin_idx(i - 1, jm, nt)] + x[_lin_idx(i, jm, nt)])
                dphi_dph_m = (phi_face_jp - phi_face_jm) * inv_2dph
                F_th_m = sin_f[i] * s_aa_m * dphi_dth_m + s_ap_m * dphi_dph_m
            else
                # Pole face α = 0: sin(0) = 0 and Φ is single-valued at the pole
                F_th_m = zero(FT)
            end

            # --- East azimuthal face (j + 1/2) ---
            s_pp_e = FT(0.5) * (s_pp[i, j] + s_pp[i, jp])
            s_ap_e = FT(0.5) * (s_ap[i, j] + s_ap[i, jp])
            dphi_dph_e = (x[_lin_idx(i, jp, nt)] - phi_ij) * inv_dph
            phi_im_e = i > 1 ?
                FT(0.5) * (x[_lin_idx(i - 1, j, nt)] + x[_lin_idx(i - 1, jp, nt)]) :
                FT(0.5) * (x[_lin_idx(1, j_opp, nt)] + x[_lin_idx(1, j_opp_p, nt)])
            phi_ip_e = i < nt ?
                FT(0.5) * (x[_lin_idx(i + 1, j, nt)] + x[_lin_idx(i + 1, jp, nt)]) :
                -FT(0.5) * (phi_ij + x[_lin_idx(nt, jp, nt)])
            dphi_dth_e = (phi_ip_e - phi_im_e) * inv_2dth
            F_ph_e = (s_pp_e / sin_c[i]) * dphi_dph_e - s_ap_e * dphi_dth_e

            # --- West azimuthal face (j - 1/2) ---
            s_pp_w = FT(0.5) * (s_pp[i, jm] + s_pp[i, j])
            s_ap_w = FT(0.5) * (s_ap[i, jm] + s_ap[i, j])
            dphi_dph_w = (phi_ij - x[_lin_idx(i, jm, nt)]) * inv_dph
            phi_im_w = i > 1 ?
                FT(0.5) * (x[_lin_idx(i - 1, jm, nt)] + x[_lin_idx(i - 1, j, nt)]) :
                FT(0.5) * (x[_lin_idx(1, j_opp_m, nt)] + x[_lin_idx(1, j_opp, nt)])
            phi_ip_w = i < nt ?
                FT(0.5) * (x[_lin_idx(i + 1, jm, nt)] + x[_lin_idx(i + 1, j, nt)]) :
                -FT(0.5) * (x[_lin_idx(nt, jm, nt)] + phi_ij)
            dphi_dth_w = (phi_ip_w - phi_im_w) * inv_2dth
            F_ph_w = (s_pp_w / sin_c[i]) * dphi_dph_w - s_ap_w * dphi_dth_w

            # Integrated -∇_s · (Σ · ∇_s Φ) * (R_I^2 sin α dα dφ) / R_I^2
            y[_lin_idx(i, j, nt)] = -(dph * (F_th_p - F_th_m) + dth * (F_ph_e - F_ph_w))
        end
    end
    return y
end

struct _DiagPrecond{FT}
    inv_diag::Vector{FT}
end

Base.size(p::_DiagPrecond) = (length(p.inv_diag), length(p.inv_diag))
Base.eltype(::_DiagPrecond{FT}) where {FT} = FT

function LinearAlgebra.mul!(y::AbstractVector{FT}, p::_DiagPrecond{FT}, x::AbstractVector{FT}) where {FT}
    @inbounds @simd for k in eachindex(y, x, p.inv_diag)
        y[k] = p.inv_diag[k] * x[k]
    end
    return y
end

function _update_diag_precond!(inv_diag::Vector{FT}, op::_IonoShellOperator{FT}) where {FT}
    nt = op.n_theta
    np = op.n_phi
    dth = op.dtheta
    dph = op.dphi
    dph_over_dth = dph / dth
    dth_over_dph = dth / dph
    sin_c = op.sin_c
    sin_f = op.sin_f
    s_aa = op.s_aa
    s_pp = op.s_pp

    @inbounds for j in 1:np
        jm = _phi_wrap(j - 1, np)
        jp = _phi_wrap(j + 1, np)
        for i in 1:nt
            c_th_p = i < nt ?
                sin_f[i + 1] * FT(0.5) * (s_aa[i, j] + s_aa[i + 1, j]) :
                FT(2) * sin_f[nt + 1] * s_aa[nt, j]
            c_th_m = i > 1 ?
                sin_f[i] * FT(0.5) * (s_aa[i - 1, j] + s_aa[i, j]) :
                zero(FT)
            c_ph_e = FT(0.5) * (s_pp[i, j] + s_pp[i, jp]) / sin_c[i]
            c_ph_w = FT(0.5) * (s_pp[i, jm] + s_pp[i, j]) / sin_c[i]
            diag_val = dph_over_dth * (c_th_p + c_th_m) + dth_over_dph * (c_ph_e + c_ph_w)
            inv_diag[_lin_idx(i, j, nt)] = diag_val > eps(FT) ? inv(diag_val) : one(FT)
        end
    end
    return inv_diag
end

# ==============================================================================
# Grid-Dependent Cache (FAC Sampling & 3D Inner-Boundary Node Table)
# ==============================================================================

struct _FACSamplePoint{P, FT}
    valid::Bool
    ix::Int
    iy::Int
    iz::Int
    wx::SVector{P, FT}
    wy::SVector{P, FT}
    wz::SVector{P, FT}
    b_scale::FT         # B0(R_I, θ_I) / B0(r_FAC, θ_FAC) * low-latitude taper
    sin_I::FT           # dipole dip factor sin(I) at ionosphere (N > 0, S < 0)
end

struct _IBNode{FT}
    ax::Int
    ay::Int
    az::Int
    ix::Int
    iy::Int
    iz::Int
    chi::FT             # C^1 interior mollifier weight ∈ (0, 1]
    w_core::FT          # smooth core taper ∈ [0, 1]
    is_north::Bool
    r::FT
    alpha_node::FT      # polar angle from magnetic pole ∈ [0, π/2]
    alpha_iono::FT      # dipole-mapped ionospheric colatitude ∈ [0, θ_max]
    phi::FT             # magnetic longitude ∈ [0, 2π)
    r_hat::SVector{3, FT}
    theta_hat::SVector{3, FT}
    phi_hat::SVector{3, FT}
    B0::SVector{3, FT}
    inv_B0_sq::FT
end

mutable struct _IonosphereGridCache{P, FT, FTF}
    lo::NTuple{3, FT}
    h::NTuple{3, FT}
    ncells::NTuple{3, Int}
    # FAC sample tables (n_theta x n_phi per hemisphere)
    fac_N::Matrix{_FACSamplePoint{P, FT}}
    fac_S::Matrix{_FACSamplePoint{P, FT}}
    # 3D inner-boundary node list + computed E_IB and u_E
    ib_nodes::Vector{_IBNode{FT}}
    E_ib::Vector{SVector{3, FT}}
    u_ib::Vector{SVector{3, FT}}
    # Per-cell lookup from (ix, iy, iz) -> range in ib_nodes for particle BC
    cell_ib_ranges::Array{UnitRange{Int}, 3}
    # Shell operator & Krylov workspaces
    op_N::_IonoShellOperator{FT}
    op_S::_IonoShellOperator{FT}
    precond_N::_DiagPrecond{FT}
    precond_S::_DiagPrecond{FT}
    rhs_vec::Vector{FT}
    sol_vec::Vector{FT}
    cg_ws::Krylov.CgWorkspace{FT, FT, Vector{FT}}
    gmres_ws::Krylov.GmresWorkspace{FT, FT, Vector{FT}}
    # Gradient buffers on shell (n_theta x n_phi)
    g_alpha_N::Matrix{FT}
    g_phi_N::Matrix{FT}
    g_alpha_S::Matrix{FT}
    g_phi_S::Matrix{FT}
    # Current-density scratch arrays (sized like fields.Bx)
    Jx::Array{FTF, 6}
    Jy::Array{FTF, 6}
    Jz::Array{FTF, 6}
end

@inline function _lagrange_weights_1d(ξ::SVector{P, FT}, x::FT) where {P, FT}
    return SVector{P, FT}(
        ntuple(Val(P)) do k
            wk = one(FT)
            @inbounds for j in 1:P
                j == k && continue
                wk *= (x - ξ[j]) / (ξ[k] - ξ[j])
            end
            wk
        end
    )
end

function _build_fac_sample_point(
        coupler::IonosphereCoupler{FT},
        alpha_I::FT, phi::FT, is_north::Bool,
        lo::NTuple{3, FT}, h::NTuple{3, FT}, ncells::NTuple{3, Int},
        basis::GLLBasis{P}
    ) where {P, FT}
    θ_I = is_north ? alpha_I : FT(pi) - alpha_I
    sin_aI = sin(alpha_I)
    sin_aF = sqrt(coupler.r_fac / coupler.r_iono) * sin_aI
    sin_fac_max = sin(coupler.fac_theta_max)
    if sin_aF >= sin_fac_max
        z = zero(SVector{P, FT})
        return _FACSamplePoint{P, FT}(false, 1, 1, 1, z, z, z, zero(FT), zero(FT))
    end
    alpha_F = asin(sin_aF)
    # Smooth C¹ taper over the last 5° poleward of fac_theta_max to avoid equatorial grazing artifacts
    taper_width = min(FT(deg2rad(5.0)), FT(0.25) * coupler.fac_theta_max)
    taper_start = coupler.fac_theta_max - taper_width
    w_taper = if alpha_F <= taper_start || taper_width <= eps(FT)
        one(FT)
    else
        s = (alpha_F - taper_start) / taper_width
        FT(0.5) * (one(FT) + cos(FT(pi) * s))
    end
    θ_F = is_north ? alpha_F : FT(pi) - alpha_F
    cos_tF = cos(θ_F)
    sin_tF = sin(θ_F)
    cos_p = cos(phi)
    sin_p = sin(phi)

    r_hat = sin_tF * cos_p * coupler.e1 + sin_tF * sin_p * coupler.e2 + cos_tF * coupler.e3
    pos = coupler.center + coupler.r_fac * r_hat

    # Locate Cartesian element and reference coordinate ξ ∈ [-1, 1]
    sx = (pos[1] - lo[1]) / h[1]
    sy = (pos[2] - lo[2]) / h[2]
    sz = (pos[3] - lo[3]) / h[3]
    if sx < zero(FT) || sx > FT(ncells[1]) ||
            sy < zero(FT) || sy > FT(ncells[2]) ||
            sz < zero(FT) || sz > FT(ncells[3])
        z = zero(SVector{P, FT})
        return _FACSamplePoint{P, FT}(false, 1, 1, 1, z, z, z, zero(FT), zero(FT))
    end

    ix = clamp(floor(Int, sx) + 1, 1, ncells[1])
    iy = clamp(floor(Int, sy) + 1, 1, ncells[2])
    iz = clamp(floor(Int, sz) + 1, 1, ncells[3])
    ξx = clamp(FT(2) * (sx - FT(ix - 1)) - one(FT), -one(FT), one(FT))
    ξy = clamp(FT(2) * (sy - FT(iy - 1)) - one(FT), -one(FT), one(FT))
    ξz = clamp(FT(2) * (sz - FT(iz - 1)) - one(FT), -one(FT), one(FT))

    ξ_ft = SVector{P, FT}(basis.ξ)
    wx = _lagrange_weights_1d(ξ_ft, ξx)
    wy = _lagrange_weights_1d(ξ_ft, ξy)
    wz = _lagrange_weights_1d(ξ_ft, ξz)

    b_I = _dipole_B0_mag(coupler.M0, coupler.r_iono, cos(θ_I))
    b_F = _dipole_B0_mag(coupler.M0, coupler.r_fac, cos_tF)
    b_scale = (b_I / b_F) * w_taper
    sin_I = _dipole_sin_I(cos(θ_I))

    return _FACSamplePoint{P, FT}(true, ix, iy, iz, wx, wy, wz, b_scale, sin_I)
end

function _build_shell_operator(coupler::IonosphereCoupler{FT}) where {FT}
    nt = coupler.n_theta
    np = coupler.n_phi
    dth = coupler.theta_max / FT(nt)
    dph = FT(2 * pi) / FT(np)
    sin_c = [sin((FT(i) - FT(0.5)) * dth) for i in 1:nt]
    sin_f = [sin(FT(i - 1) * dth) for i in 1:(nt + 1)]
    return _IonoShellOperator{FT}(
        nt, np, dth, dph, sin_c, sin_f,
        zeros(FT, nt, np), zeros(FT, nt, np), zeros(FT, nt, np)
    )
end

function _cache_matches(
        c::_IonosphereGridCache{P, FT, FTF},
        lo::NTuple{3, FT}, h::NTuple{3, FT}, ncells::NTuple{3, Int},
        ::GLLBasis{P}, ::Type{FTF}
    ) where {P, FT, FTF}
    return c.lo == lo && c.h == h && c.ncells == ncells
end
_cache_matches(::Any, lo, h, ncells, basis, FTF) = false

function _get_or_build_cache!(
        coupler::IonosphereCoupler{FT},
        grid::PhaseGrid3D3V,
        basis::GLLBasis{P},
        fields::HybridFields3D{FTF}
    ) where {P, FT, FTF}
    Nx, Ny, Nz = size(fields.Bx, 4), size(fields.Bx, 5), size(fields.Bx, 6)
    lo = (FT(grid.xmin), FT(grid.ymin), FT(grid.zmin))
    h = (FT(grid.dx), FT(grid.dy), FT(grid.dz))
    ncells = (Nx, Ny, Nz)

    if _cache_matches(coupler.cache, lo, h, ncells, basis, FTF)
        return coupler.cache::_IonosphereGridCache{P, FT, FTF}
    end

    nt = coupler.n_theta
    np = coupler.n_phi
    dth = coupler.theta_max / FT(nt)
    dph = FT(2 * pi) / FT(np)

    # 1. FAC extraction tables
    fac_N = Matrix{_FACSamplePoint{P, FT}}(undef, nt, np)
    fac_S = Matrix{_FACSamplePoint{P, FT}}(undef, nt, np)
    for j in 1:np
        phi = FT(j - 1) * dph
        for i in 1:nt
            alpha_I = (FT(i) - FT(0.5)) * dth
            fac_N[i, j] = _build_fac_sample_point(coupler, alpha_I, phi, true, lo, h, ncells, basis)
            fac_S[i, j] = _build_fac_sample_point(coupler, alpha_I, phi, false, lo, h, ncells, basis)
        end
    end

    # 2. 3D Inner-Boundary node list (r < r_ib)
    ξ = basis.ξ
    delta = FT(min(coupler.r_ib, FT(1.5) * max(h[1], h[2], h[3])))
    r_taper_hi = min(coupler.r_ib, coupler.r_core + FT(0.25) * coupler.r_ib)
    ib_nodes = _IBNode{FT}[]
    cell_ib_ranges = fill(1:0, Nx, Ny, Nz)

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        # Quick element bounding-box rejection
        x0 = lo[1] + FT(ix - 1) * h[1]
        y0 = lo[2] + FT(iy - 1) * h[2]
        z0 = lo[3] + FT(iz - 1) * h[3]
        cx = clamp(coupler.center[1], x0, x0 + h[1]) - coupler.center[1]
        cy = clamp(coupler.center[2], y0, y0 + h[2]) - coupler.center[2]
        cz = clamp(coupler.center[3], z0, z0 + h[3]) - coupler.center[3]
        (cx * cx + cy * cy + cz * cz) >= coupler.r_ib * coupler.r_ib && continue

        start_idx = length(ib_nodes) + 1
        for az in 1:P
            z = z0 + FT(0.5) * (FT(ξ[az]) + one(FT)) * h[3]
            for ay in 1:P
                y = y0 + FT(0.5) * (FT(ξ[ay]) + one(FT)) * h[2]
                for ax in 1:P
                    x = x0 + FT(0.5) * (FT(ξ[ax]) + one(FT)) * h[1]
                    rv = SVector{3, FT}(x - coupler.center[1], y - coupler.center[2], z - coupler.center[3])
                    r = norm(rv)
                    r >= coupler.r_ib && continue

                    depth = coupler.r_ib - r
                    chi = depth >= delta ? one(FT) :
                        FT(0.5) * (one(FT) + cos(FT(pi) * ((delta - depth) / delta)))

                    w_core = if r <= coupler.r_core
                        zero(FT)
                    elseif r >= r_taper_hi || r_taper_hi <= coupler.r_core
                        one(FT)
                    else
                        s = (r - coupler.r_core) / (r_taper_hi - coupler.r_core)
                        FT(0.5) * (one(FT) - cos(FT(pi) * s))
                    end

                    if r > eps(FT)
                        xd = dot(rv, coupler.e1)
                        yd = dot(rv, coupler.e2)
                        zd = dot(rv, coupler.e3)
                        cos_th = clamp(zd / r, -one(FT), one(FT))
                        th = acos(cos_th)
                        sin_th = sin(th)
                        phi = mod(atan(yd, xd), FT(2 * pi))
                        cos_p = cos(phi)
                        sin_p = sin(phi)
                        r_hat = rv / r
                        theta_hat = cos_th * cos_p * coupler.e1 + cos_th * sin_p * coupler.e2 - sin_th * coupler.e3
                        phi_hat = -sin_p * coupler.e1 + cos_p * coupler.e2
                        is_north = zd >= zero(FT)
                        alpha_node = is_north ? th : FT(pi) - th
                        r_eff = max(r, coupler.r_core, FT(1.0e-6))
                        s_I = sqrt(coupler.r_iono / r_eff) * sin(alpha_node)
                        alpha_iono = s_I < one(FT) ? asin(s_I) : FT(0.5 * pi)
                        B0 = _dipole_B0_at(coupler.M0, r_eff, th, r_hat, theta_hat)
                        b2 = dot(B0, B0)
                        inv_b2 = b2 > eps(FT) ? inv(b2) : zero(FT)
                    else
                        is_north = true
                        alpha_node = zero(FT)
                        alpha_iono = zero(FT)
                        phi = zero(FT)
                        r_hat = coupler.e3
                        theta_hat = coupler.e1
                        phi_hat = coupler.e2
                        B0 = zero(SVector{3, FT})
                        inv_b2 = zero(FT)
                        w_core = zero(FT)
                    end

                    push!(
                        ib_nodes,
                        _IBNode{FT}(
                            ax, ay, az, ix, iy, iz, chi, w_core, is_north,
                            r, alpha_node, alpha_iono, phi,
                            r_hat, theta_hat, phi_hat, B0, inv_b2
                        )
                    )
                end
            end
        end
        end_idx = length(ib_nodes)
        if end_idx >= start_idx
            cell_ib_ranges[ix, iy, iz] = start_idx:end_idx
        end
    end

    n_ib_nodes = length(ib_nodes)
    n_dof = nt * np
    op_N = _build_shell_operator(coupler)
    op_S = _build_shell_operator(coupler)
    precond_N = _DiagPrecond{FT}(ones(FT, n_dof))
    precond_S = _DiagPrecond{FT}(ones(FT, n_dof))
    cg_ws = Krylov.CgWorkspace(n_dof, n_dof, Vector{FT})
    gmres_ws = Krylov.GmresWorkspace(n_dof, n_dof, Vector{FT}; memory = min(30, n_dof))

    cache = _IonosphereGridCache{P, FT, FTF}(
        lo, h, ncells, fac_N, fac_S,
        ib_nodes,
        fill(zero(SVector{3, FT}), n_ib_nodes),
        fill(zero(SVector{3, FT}), n_ib_nodes),
        cell_ib_ranges,
        op_N, op_S, precond_N, precond_S,
        zeros(FT, n_dof), zeros(FT, n_dof),
        cg_ws, gmres_ws,
        zeros(FT, nt, np), zeros(FT, nt, np),
        zeros(FT, nt, np), zeros(FT, nt, np),
        zeros(FTF, P, P, P, Nx, Ny, Nz),
        zeros(FTF, P, P, P, Nx, Ny, Nz),
        zeros(FTF, P, P, P, Nx, Ny, Nz)
    )
    coupler.cache = cache
    return cache
end

# ==============================================================================
# Step 1: Extract FAC at r_FAC & Map to Ionospheric Shell
# ==============================================================================

@inline function _sample_3d_field(
        arr::Array{FTF, 6}, sp::_FACSamplePoint{P, FT}
    ) where {P, FT, FTF}
    val = zero(FT)
    ix, iy, iz = sp.ix, sp.iy, sp.iz
    wx, wy, wz = sp.wx, sp.wy, sp.wz
    @inbounds for az in 1:P
        wz_a = wz[az]
        for ay in 1:P
            wyz = wy[ay] * wz_a
            for ax in 1:P
                val += wx[ax] * wyz * FT(arr[ax, ay, az, ix, iy, iz])
            end
        end
    end
    return val
end

function _extract_fac_hemisphere!(
        Jpar::Matrix{FT}, Jr::Matrix{FT},
        fac_tbl::Matrix{_FACSamplePoint{P, FT}},
        Jx::Array{FTF, 6}, Jy::Array{FTF, 6}, Jz::Array{FTF, 6},
        Bx::Array{FTF, 6}, By::Array{FTF, 6}, Bz::Array{FTF, 6},
        B0x, B0y, B0z
    ) where {P, FT, FTF}
    nt, np = size(Jpar)
    has_B0 = B0x !== nothing && B0y !== nothing && B0z !== nothing
    @inbounds for j in 1:np, i in 1:nt
        sp = fac_tbl[i, j]
        if !sp.valid
            Jpar[i, j] = zero(FT)
            Jr[i, j] = zero(FT)
            continue
        end
        jx = _sample_3d_field(Jx, sp)
        jy = _sample_3d_field(Jy, sp)
        jz = _sample_3d_field(Jz, sp)
        bx = _sample_3d_field(Bx, sp) + (has_B0 ? _sample_3d_field(B0x, sp) : zero(FT))
        by = _sample_3d_field(By, sp) + (has_B0 ? _sample_3d_field(B0y, sp) : zero(FT))
        bz = _sample_3d_field(Bz, sp) + (has_B0 ? _sample_3d_field(B0z, sp) : zero(FT))
        bmag = sqrt(bx * bx + by * by + bz * bz)
        if bmag > eps(FT)
            jpar_fac = (jx * bx + jy * by + jz * bz) / bmag
            jpar_i = jpar_fac * sp.b_scale
            Jpar[i, j] = jpar_i
            Jr[i, j] = jpar_i * sp.sin_I
        else
            Jpar[i, j] = zero(FT)
            Jr[i, j] = zero(FT)
        end
    end
    return nothing
end

# ==============================================================================
# Step 2: Populate Conductance Tensor & Solve 2D Shell Potential
# ==============================================================================

function _fill_conductance_and_tensor!(
        op::_IonoShellOperator{FT},
        SigmaP::Matrix{FT}, SigmaH::Matrix{FT},
        coupler::IonosphereCoupler{FT},
        is_north::Bool, t::FT
    ) where {FT}
    nt = coupler.n_theta
    np = coupler.n_phi
    dth = op.dtheta
    dph = op.dphi
    has_hall = false

    @inbounds for j in 1:np
        phi = FT(j - 1) * dph
        cos_p = cos(phi)
        sin_p = sin(phi)
        for i in 1:nt
            alpha = (FT(i) - FT(0.5)) * dth
            theta = is_north ? alpha : FT(pi) - alpha
            sin_t = sin(theta)
            cos_t = cos(theta)
            r_hat = sin_t * cos_p * coupler.e1 + sin_t * sin_p * coupler.e2 + cos_t * coupler.e3
            sp, sh = _eval_conductance(coupler.conductance, theta, phi, r_hat, t)
            SigmaP[i, j] = sp
            SigmaH[i, j] = sh
            if sh != zero(FT)
                has_hall = true
            end
            if coupler.use_dip_angle
                # Goodman (1995) / Ridley et al. (2004, Eq. 5-9) spherical-shell conductance tensor
                # with finite field-aligned conductance Σ_0 = sigma_0_ratio * Σ_P.
                # Smoothly recovers Σ_P/sin²I, Σ_H/|sin I|, Σ_P at high latitudes and
                # Cowling conductivity Σ_P + Σ_H²/Σ_P at the magnetic equator (sin I → 0).
                abs_sin_I = abs(_dipole_sin_I(cos_t))
                sin2_I = abs_sin_I * abs_sin_I
                cos2_I = max(zero(FT), one(FT) - sin2_I)
                s0 = coupler.sigma_0_ratio * sp
                denom = s0 * sin2_I + sp * cos2_I
                op.s_aa[i, j] = (s0 * sp) / denom
                op.s_ap[i, j] = (s0 * sh * abs_sin_I) / denom
                op.s_pp[i, j] = sp + (sh * sh * cos2_I) / denom
            else
                op.s_aa[i, j] = sp
                op.s_ap[i, j] = sh
                op.s_pp[i, j] = sp
            end
        end
    end
    return has_hall
end

function _solve_hemisphere_potential!(
        Phi::Matrix{FT}, Phi_tot::Matrix{FT},
        Jr::Matrix{FT},
        op::_IonoShellOperator{FT}, precond::_DiagPrecond{FT},
        rhs_vec::Vector{FT}, sol_vec::Vector{FT},
        cg_ws, gmres_ws,
        coupler::IonosphereCoupler{FT}, has_hall::Bool
    ) where {FT}
    nt = op.n_theta
    np = op.n_phi
    r_i2 = coupler.r_iono * coupler.r_iono
    dth = op.dtheta
    dph = op.dphi
    sin_c = op.sin_c

    # Enforce hemispheric net-current neutrality ∫ J_r dA = 0 over active FAC cells
    # (matching BATS-R-US / RIM current closure so net monopole error does not leak to the equator)
    jr_shift = zero(FT)
    if coupler.neutralize_fac
        net_I = zero(FT)
        area_act = zero(FT)
        @inbounds for j in 1:np, i in 1:nt
            if Jr[i, j] != zero(FT)
                a_ij = sin_c[i] * dth * dph
                net_I += a_ij * Jr[i, j]
                area_act += a_ij
            end
        end
        if area_act > floatmin(FT)
            jr_shift = net_I / area_act
        end
    end

    rhs_norm = zero(FT)
    @inbounds for j in 1:np, i in 1:nt
        k = _lin_idx(i, j, nt)
        jr_val = Jr[i, j] != zero(FT) ? (Jr[i, j] - jr_shift) : zero(FT)
        v = r_i2 * sin_c[i] * dth * dph * jr_val
        rhs_vec[k] = v
        rhs_norm += v * v
        sol_vec[k] = Phi[i, j]
    end

    if rhs_norm <= floatmin(FT)
        fill!(Phi, zero(FT))
    else
        _update_diag_precond!(precond.inv_diag, op)
        if !has_hall
            Krylov.cg!(
                cg_ws, op, rhs_vec, sol_vec;
                M = precond, rtol = coupler.rtol, atol = zero(FT), itmax = coupler.maxiter
            )
            x_sol = Krylov.solution(cg_ws)
        else
            Krylov.gmres!(
                gmres_ws, op, rhs_vec, sol_vec;
                M = precond, rtol = coupler.rtol, atol = zero(FT),
                itmax = coupler.maxiter, restart = true
            )
            x_sol = Krylov.solution(gmres_ws)
        end
        @inbounds for j in 1:np, i in 1:nt
            Phi[i, j] = x_sol[_lin_idx(i, j, nt)]
        end
    end

    # Add optional planetary corotation potential Φ_corot(θ_I) = -Ω M_0 sin^2(θ_I) / R_I
    corot_fac = -coupler.omega_rot * coupler.M0 / coupler.r_iono
    @inbounds for j in 1:np, i in 1:nt
        s = sin_c[i]
        Phi_tot[i, j] = Phi[i, j] + corot_fac * s * s
    end
    return nothing
end

# ==============================================================================
# Step 3: Compute Shell Gradients & Map E_IB, u_E to 3D Inner-Boundary Nodes
# ==============================================================================

function _compute_shell_gradients!(
        g_alpha::Matrix{FT}, g_phi::Matrix{FT},
        Phi_tot::Matrix{FT}, op::_IonoShellOperator{FT}
    ) where {FT}
    nt = op.n_theta
    np = op.n_phi
    half_np = np >>> 1
    inv_2dth = inv(FT(2) * op.dtheta)
    inv_2dph = inv(FT(2) * op.dphi)
    sin_c = op.sin_c

    @inbounds for j in 1:np
        jm = _phi_wrap(j - 1, np)
        jp = _phi_wrap(j + 1, np)
        j_opp = _phi_wrap(j + half_np, np)
        for i in 1:nt
            phi_m = i > 1 ? Phi_tot[i - 1, j] : Phi_tot[1, j_opp]
            phi_p = i < nt ? Phi_tot[i + 1, j] : -Phi_tot[nt, j]
            g_alpha[i, j] = (phi_p - phi_m) * inv_2dth
            g_phi[i, j] = (Phi_tot[i, jp] - Phi_tot[i, jm]) * inv_2dph / sin_c[i]
        end
    end
    return nothing
end

@inline function _interp_shell(
        arr::Matrix{FT}, alpha::FT, phi::FT, dth::FT, dph::FT
    ) where {FT}
    nt, np = size(arr)
    # Cell centers are at α_i = (i - 0.5) * dth, φ_j = (j - 1) * dph
    si = alpha / dth + FT(0.5)
    sj = phi / dph + one(FT)

    i0 = clamp(floor(Int, si), 1, nt)
    i1 = min(i0 + 1, nt)
    ti = clamp(si - FT(i0), zero(FT), one(FT))

    j0 = mod1(floor(Int, sj), np)
    j1 = _phi_wrap(j0 + 1, np)
    tj = clamp(sj - floor(sj), zero(FT), one(FT))

    @inbounds begin
        v00 = arr[i0, j0]
        v10 = arr[i1, j0]
        v01 = arr[i0, j1]
        v11 = arr[i1, j1]
    end
    v0 = (one(FT) - ti) * v00 + ti * v10
    v1 = (one(FT) - ti) * v01 + ti * v11
    return (one(FT) - tj) * v0 + tj * v1
end

function _map_potential_to_3d!(
        cache::_IonosphereGridCache{P, FT, FTF},
        coupler::IonosphereCoupler{FT}
    ) where {P, FT, FTF}
    dth = cache.op_N.dtheta
    dph = cache.op_N.dphi
    u_max = coupler.u_max
    r_iono = coupler.r_iono
    th_max = coupler.theta_max

    _compute_shell_gradients!(cache.g_alpha_N, cache.g_phi_N, coupler.Phi_tot_N, cache.op_N)
    _compute_shell_gradients!(cache.g_alpha_S, cache.g_phi_S, coupler.Phi_tot_S, cache.op_S)

    @inbounds for idx in eachindex(cache.ib_nodes)
        nd = cache.ib_nodes[idx]
        if nd.w_core <= zero(FT) || nd.alpha_iono >= th_max
            cache.E_ib[idx] = zero(SVector{3, FT})
            cache.u_ib[idx] = zero(SVector{3, FT})
            continue
        end

        if nd.is_north
            ga = _interp_shell(cache.g_alpha_N, nd.alpha_iono, nd.phi, dth, dph)
            gp = _interp_shell(cache.g_phi_N, nd.alpha_iono, nd.phi, dth, dph)
        else
            ga = _interp_shell(cache.g_alpha_S, nd.alpha_iono, nd.phi, dth, dph)
            gp = _interp_shell(cache.g_phi_S, nd.alpha_iono, nd.phi, dth, dph)
        end

        r = nd.r
        inv_r = inv(r)
        sq = sqrt(r_iono * inv_r)
        cos_aI = max(cos(nd.alpha_iono), FT(1.0e-6))
        tan_aI = sin(nd.alpha_iono) / cos_aI

        # Exact dipole equipotential gradient E = -∇Φ (satisfies E · B0 ≡ 0)
        Er = FT(0.5) * tan_aI * inv_r * ga
        Eth_mag = (sq * cos(nd.alpha_node) / cos_aI) * inv_r * ga
        Eth = nd.is_north ? -Eth_mag : Eth_mag
        Eph = -(sq * inv_r) * gp

        E_vec = nd.w_core * (Er * nd.r_hat + Eth * nd.theta_hat + Eph * nd.phi_hat)
        cache.E_ib[idx] = E_vec

        u_vec = cross(E_vec, nd.B0) * nd.inv_B0_sq
        um = norm(u_vec)
        if um > u_max
            u_vec = u_vec * (u_max / um)
        end
        cache.u_ib[idx] = u_vec
    end
    return nothing
end

# ==============================================================================
# Public Coupling & Boundary Application Entry Points
# ==============================================================================

"""
    update_ionosphere!(coupler::IonosphereCoupler, fields::HybridFields3D,
                       basis::GLLBasis, grid::PhaseGrid3D3V;
                       B0x = nothing, B0y = nothing, B0z = nothing,
                       t = 0.0, periodic = false, work = nothing)

Execute one full magnetosphere–ionosphere coupling update:
1. Compute 3D current density ``\\mathbf{J} = \\nabla \\times \\mathbf{B}_1`` and extract
   field-aligned currents ``J_\\parallel`` on `r = coupler.r_fac`, mapped along dipole
   field lines to the northern and southern ionospheric shells at `r = coupler.r_iono`.
2. Solve the 2D thin-shell ionospheric potential equation
   ``-\\nabla_s \\cdot (\\mathbf{\\Sigma} \\cdot \\nabla_s \\Phi) = J_{r,I}^{\\text{down}}``
   in both hemispheres and add the optional corotation potential.
3. Map ``\\Phi_{\\text{tot}}`` back along dipole field lines to update ``\\mathbf{E}_{\\text{IB}}``
   and ``\\mathbf{u}_E = (\\mathbf{E}_{\\text{IB}} \\times \\mathbf{B}_0) / B_0^2`` on all
   3D inner-boundary GLL nodes.
"""
function update_ionosphere!(
        coupler::IonosphereCoupler{FT},
        fields::HybridFields3D{FTF},
        basis::GLLBasis{P},
        grid::PhaseGrid3D3V;
        B0x = nothing,
        B0y = nothing,
        B0z = nothing,
        t::Real = zero(FT),
        periodic = false,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {P, FT, FTF}
    _use_native_cpu(fields.Bx) ||
        throw(ArgumentError("IonosphereCoupler currently requires CPU host arrays"))

    cache = _get_or_build_cache!(coupler, grid, basis, fields)

    # 1. J = ∇ × B1 and extract J_∥ on r = r_fac
    fill_current_density_3d!(
        cache.Jx, cache.Jy, cache.Jz,
        fields.Bx, fields.By, fields.Bz,
        basis, grid; periodic = periodic, work = work
    )
    _extract_fac_hemisphere!(
        coupler.Jpar_N, coupler.Jr_N, cache.fac_N,
        cache.Jx, cache.Jy, cache.Jz,
        fields.Bx, fields.By, fields.Bz, B0x, B0y, B0z
    )
    _extract_fac_hemisphere!(
        coupler.Jpar_S, coupler.Jr_S, cache.fac_S,
        cache.Jx, cache.Jy, cache.Jz,
        fields.Bx, fields.By, fields.Bz, B0x, B0y, B0z
    )

    # 2. Populate conductance tensor & solve 2D elliptic equation per hemisphere
    t_ft = FT(t)
    has_hall_N = _fill_conductance_and_tensor!(
        cache.op_N, coupler.SigmaP_N, coupler.SigmaH_N, coupler, true, t_ft
    )
    has_hall_S = _fill_conductance_and_tensor!(
        cache.op_S, coupler.SigmaP_S, coupler.SigmaH_S, coupler, false, t_ft
    )
    _solve_hemisphere_potential!(
        coupler.Phi_N, coupler.Phi_tot_N, coupler.Jr_N,
        cache.op_N, cache.precond_N, cache.rhs_vec, cache.sol_vec,
        cache.cg_ws, cache.gmres_ws, coupler, has_hall_N
    )
    _solve_hemisphere_potential!(
        coupler.Phi_S, coupler.Phi_tot_S, coupler.Jr_S,
        cache.op_S, cache.precond_S, cache.rhs_vec, cache.sol_vec,
        cache.cg_ws, cache.gmres_ws, coupler, has_hall_S
    )

    # 3. Map Φ_tot back to 3D inner-boundary E_IB and u_E
    _map_potential_to_3d!(cache, coupler)
    coupler.initialized = true
    return nothing
end

"""
    apply_ionosphere_fields_3d!(fields::HybridFields3D, coupler::IonosphereCoupler,
                                grid::PhaseGrid3D3V, basis::GLLBasis; work = nothing)

Enforce the M-I coupled electric field ``\\mathbf{E}_{\\text{IB}}`` and divergence-cleaning
potential ``\\psi \\to 0`` inside `r < coupler.r_ib` using a smooth ``C^1`` interior mollifier
``\\chi(r) \\in [0, 1]``, leaving ``\\mathbf{B}_1`` un-damped so Faraday's law couples
``\\mathbf{E}_{\\text{IB}}`` self-consistently into ``\\mathbf{B}_1``.
"""
function apply_ionosphere_fields_3d!(
        fields::HybridFields3D{FTF},
        coupler::IonosphereCoupler{FT},
        grid::PhaseGrid3D3V,
        basis::GLLBasis{P};
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {P, FT, FTF}
    _use_native_cpu(fields.Bx) ||
        throw(ArgumentError("IonosphereCoupler currently requires CPU host arrays"))
    cache = _get_or_build_cache!(coupler, grid, basis, fields)

    Ex, Ey, Ez, psi = fields.Ex, fields.Ey, fields.Ez, fields.psi
    Bx, By, Bz = fields.Bx, fields.By, fields.Bz
    damp_br = coupler.damp_radial_B1
    nodes = cache.ib_nodes
    E_ib = cache.E_ib
    @inbounds for idx in eachindex(nodes)
        nd = nodes[idx]
        ax, ay, az, ix, iy, iz = nd.ax, nd.ay, nd.az, nd.ix, nd.iy, nd.iz
        chi = FTF(nd.chi)
        w = one(FTF) - chi
        e = E_ib[idx]
        Ex[ax, ay, az, ix, iy, iz] = w * Ex[ax, ay, az, ix, iy, iz] + chi * FTF(e[1])
        Ey[ax, ay, az, ix, iy, iz] = w * Ey[ax, ay, az, ix, iy, iz] + chi * FTF(e[2])
        Ez[ax, ay, az, ix, iy, iz] = w * Ez[ax, ay, az, ix, iy, iz] + chi * FTF(e[3])
        psi[ax, ay, az, ix, iy, iz] *= w
        if damp_br
            # BATS-R-US inner boundary: damp radial B1_r -> 0 (fixed radial dipole flux)
            # while leaving tangential B1_t floating so FACs close cleanly.
            rh = nd.r_hat
            rx, ry, rz = FTF(rh[1]), FTF(rh[2]), FTF(rh[3])
            br = Bx[ax, ay, az, ix, iy, iz] * rx +
                By[ax, ay, az, ix, iy, iz] * ry +
                Bz[ax, ay, az, ix, iy, iz] * rz
            c_br = chi * br
            Bx[ax, ay, az, ix, iy, iz] -= c_br * rx
            By[ax, ay, az, ix, iy, iz] -= c_br * ry
            Bz[ax, ay, az, ix, iy, iz] -= c_br * rz
        end
    end
    return nothing
end

"""
    apply_ionosphere_particles_3d!(pool::PhaseSpacePool3D3V, coupler::IonosphereCoupler,
                                   grid::PhaseGrid3D3V, basis::GLLBasis, n_active::Integer)

Enforce the ionospheric inner-boundary particle condition inside `r < coupler.r_ib`:
- `:absorbing`: zeroes `pool.f` inside `r < r_ib`.
- `:ionosphere`: sets `pool.f` inside `r < r_ib` to a discrete-quadrature-normalized
  drifting Maxwellian with density `coupler.n_ib`, temperature `coupler.T_ib`, and
  convection drift velocity ``\\mathbf{u}_E = (\\mathbf{E}_{\\text{IB}} \\times \\mathbf{B}_0) / B_0^2``.
"""
function apply_ionosphere_particles_3d!(
        pool::PhaseSpacePool3D3V,
        coupler::IonosphereCoupler{FT},
        grid::PhaseGrid3D3V,
        basis::GLLBasis{P},
        n_active::Integer
    ) where {P, FT}
    _use_native_cpu(pool.f) ||
        throw(ArgumentError("IonosphereCoupler currently requires CPU host arrays"))
    n_active == 0 && return nothing
    cache = coupler.cache
    cache === nothing && return nothing

    f = pool.f
    FT_f = eltype(f)
    Pv = size(f, 1)
    coords = pool.block_coords
    nodes = cache.ib_nodes
    u_ib = cache.u_ib
    cell_ranges = cache.cell_ib_ranges

    if coupler.particle_bc === :absorbing
        @inbounds for b in 1:n_active
            ix = Int(coords[1, b])
            iy = Int(coords[2, b])
            iz = Int(coords[3, b])
            rng = cell_ranges[ix, iy, iz]
            isempty(rng) && continue
            for idx in rng
                nd = nodes[idx]
                ax, ay, az = nd.ax, nd.ay, nd.az
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    f[β, γ, δ, ax, ay, az, b] = zero(FT_f)
                end
            end
        end
        return nothing
    end

    # :ionosphere — discrete-quadrature-normalized drifting Maxwellian at (n_ib, u_E, T_ib)
    basis_v = Pv == P ? basis : gll_basis(Val(Pv), FT)
    ξv = basis_v.ξ
    wv = basis_v.w
    dv1, dv2, dv3 = FT(grid.dv[1]), FT(grid.dv[2]), FT(grid.dv[3])
    vmin1, vmin2, vmin3 = FT(grid.vmin[1]), FT(grid.vmin[2]), FT(grid.vmin[3])
    Jv = (FT(0.5) * dv1) * (FT(0.5) * dv2) * (FT(0.5) * dv3)
    inv_2T = inv(FT(2) * coupler.T_ib)
    n_ib = coupler.n_ib

    # Group active blocks per spatial cell that intersects the inner boundary
    Nx, Ny, Nz = size(cell_ranges)
    # Determine velocity grid counts from active blocks
    nvx = 0; nvy = 0; nvz = 0
    @inbounds for b in 1:n_active
        nvx = max(nvx, Int(coords[4, b]))
        nvy = max(nvy, Int(coords[5, b]))
        nvz = max(nvz, Int(coords[6, b]))
    end

    # Collect active blocks per IB cell (only a small fraction of cells)
    ib_cell_blocks = Dict{NTuple{3, Int}, Vector{Int}}()
    @inbounds for b in 1:n_active
        ix = Int(coords[1, b])
        iy = Int(coords[2, b])
        iz = Int(coords[3, b])
        isempty(cell_ranges[ix, iy, iz]) && continue
        key = (ix, iy, iz)
        vec = get!(ib_cell_blocks, key) do
            Int[]
        end
        push!(vec, b)
    end

    gx = zeros(FT, Pv, max(1, nvx))
    gy = zeros(FT, Pv, max(1, nvy))
    gz = zeros(FT, Pv, max(1, nvz))
    vx_nodes = zeros(FT, Pv, max(1, nvx))
    vy_nodes = zeros(FT, Pv, max(1, nvy))
    vz_nodes = zeros(FT, Pv, max(1, nvz))
    for ivx in 1:nvx, β in 1:Pv
        vx_nodes[β, ivx] = vmin1 + dv1 * (FT(ivx - 1) + FT(0.5) * (FT(ξv[β]) + one(FT)))
    end
    for ivy in 1:nvy, γ in 1:Pv
        vy_nodes[γ, ivy] = vmin2 + dv2 * (FT(ivy - 1) + FT(0.5) * (FT(ξv[γ]) + one(FT)))
    end
    for ivz in 1:nvz, δ in 1:Pv
        vz_nodes[δ, ivz] = vmin3 + dv3 * (FT(ivz - 1) + FT(0.5) * (FT(ξv[δ]) + one(FT)))
    end

    # 1D positive entropic tilt matching exact discrete mean velocity u_d on the active nodes
    function _fill_tilted_1d!(
            g::Matrix{FT}, v_nodes::Matrix{FT}, active_mask::BitVector,
            u_d::FT, dv_d::FT
        )
        # Ensure base width is wide enough relative to node spacing so off-center nodes are non-underflowed
        T_eff = max(coupler.T_ib, FT(0.15) * (dv_d / FT(Pv))^2)
        inv_2Teff = inv(FT(2) * T_eff)
        nv_loc = size(g, 2)
        v_lo = FT(Inf); v_hi = FT(-Inf)
        @inbounds for iv in 1:nv_loc
            active_mask[iv] || continue
            for β in 1:Pv
                v = v_nodes[β, iv]
                v_lo = min(v_lo, v)
                v_hi = max(v_hi, v)
                d = v - u_d
                g[β, iv] = exp(-(d * d) * inv_2Teff)
            end
        end
        # Only tilt if u_d lies strictly inside the active velocity span
        if u_d > v_lo && u_d < v_hi
            max_span = max(abs(v_hi - u_d), abs(u_d - v_lo), eps(FT))
            step_lim = one(FT) / max_span
            λ = zero(FT)
            for _ in 1:30
                m0 = zero(FT); m1 = zero(FT); m2 = zero(FT)
                @inbounds for iv in 1:nv_loc
                    active_mask[iv] || continue
                    for β in 1:Pv
                        dv_k = v_nodes[β, iv] - u_d
                        w = FT(wv[β]) * g[β, iv] * exp(clamp(λ * dv_k, FT(-40), FT(40)))
                        m0 += w
                        m1 += w * dv_k
                        m2 += w * dv_k * dv_k
                    end
                end
                m0 <= floatmin(FT) && break
                mean_err = m1 / m0
                abs(mean_err) <= FT(1.0e-12) && break
                var_v = m2 / m0 - mean_err * mean_err
                var_v <= floatmin(FT) && break
                λ -= clamp(mean_err / var_v, -step_lim, step_lim)
            end
            @inbounds for iv in 1:nv_loc
                active_mask[iv] || continue
                for β in 1:Pv
                    g[β, iv] *= exp(clamp(λ * (v_nodes[β, iv] - u_d), FT(-40), FT(40)))
                end
            end
        end
        return nothing
    end

    act_x = falses(max(1, nvx))
    act_y = falses(max(1, nvy))
    act_z = falses(max(1, nvz))

    @inbounds for ((ix, iy, iz), blks) in ib_cell_blocks
        fill!(act_x, false); fill!(act_y, false); fill!(act_z, false)
        for b in blks
            act_x[Int(coords[4, b])] = true
            act_y[Int(coords[5, b])] = true
            act_z[Int(coords[6, b])] = true
        end
        rng = cell_ranges[ix, iy, iz]
        for idx in rng
            nd = nodes[idx]
            ax, ay, az = nd.ax, nd.ay, nd.az
            u = u_ib[idx]
            ux, uy, uz = u[1], u[2], u[3]

            _fill_tilted_1d!(gx, vx_nodes, act_x, ux, dv1)
            _fill_tilted_1d!(gy, vy_nodes, act_y, uy, dv2)
            _fill_tilted_1d!(gz, vz_nodes, act_z, uz, dv3)

            n_disc = zero(FT)
            for b in blks
                ivx = Int(coords[4, b])
                ivy = Int(coords[5, b])
                ivz = Int(coords[6, b])
                for δ in 1:Pv
                    wzd = FT(wv[δ]) * gz[δ, ivz]
                    for γ in 1:Pv
                        wyz = FT(wv[γ]) * gy[γ, ivy] * wzd
                        for β in 1:Pv
                            n_disc += FT(wv[β]) * gx[β, ivx] * wyz
                        end
                    end
                end
            end
            n_disc *= Jv
            scale = n_disc > FT(1.0e-12) ? (n_ib / n_disc) : zero(FT)

            for b in blks
                ivx = Int(coords[4, b])
                ivy = Int(coords[5, b])
                ivz = Int(coords[6, b])
                for δ in 1:Pv
                    gz_v = gz[δ, ivz] * scale
                    for γ in 1:Pv
                        gyz_v = gy[γ, ivy] * gz_v
                        for β in 1:Pv
                            f[β, γ, δ, ax, ay, az, b] = FT_f(gx[β, ivx] * gyz_v)
                        end
                    end
                end
            end
        end
    end
    return nothing
end

"""
    cross_polar_cap_potential(coupler::IonosphereCoupler) -> (cpcp_north, cpcp_south)

Return the cross-polar-cap potential drop ``\\max(\\Phi) - \\min(\\Phi)`` for the northern
and southern ionospheric hemispheres (excluding corotation potential).
"""
function cross_polar_cap_potential(coupler::IonosphereCoupler{FT}) where {FT}
    n_lo, n_hi = extrema(coupler.Phi_N)
    s_lo, s_hi = extrema(coupler.Phi_S)
    return (cpcp_north = n_hi - n_lo, cpcp_south = s_hi - s_lo)
end

end # module IonosphereCoupling
