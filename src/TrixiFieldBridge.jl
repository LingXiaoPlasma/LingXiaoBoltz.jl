module TrixiFieldBridge

using StaticArrays
using Trixi

using ..BasisGLL: GLLBasis
using ..Grids: PhaseGrid1D3V, HybridFields1D
using ..FieldSolver: fill_current_density_1d!, compute_ohm_electric_field!

export HybridFieldEquations,
    extract_electron_pressure,
    hybrid_field_flux,
    hybrid_field_source_terms,
    limit_electron_pressure_zhang_shu!,
    step_trixi_macroscopic_fields!

"""
    HybridFieldEquations{NDIMS, FT} <: Trixi.AbstractEquations{NDIMS, 5}

Macroscopic hybrid field and fluid-electron equations in the `Trixi.jl` equation hierarchy,
representing the 5-component state vector `u = (Bx, By, Bz, psi, Pe)`:
- `Bx, By, Bz`: Magnetic field components
- `psi`: Dedner GLM divergence-cleaning scalar potential
- `Pe`: Scalar electron pressure (`Pe = n * Te`)

Couples to Vlasov ion moments `(n, ux, uy, uz)` either via background reference values
`(n0, ux0, uy0, uz0)` in standalone `Trixi.flux` calls or nodal ion moments in
[`hybrid_field_flux`](@ref) and [`step_trixi_macroscopic_fields!`](@ref).
"""
struct HybridFieldEquations{NDIMS, FT <: Real} <: Trixi.AbstractEquations{NDIMS, 5}
    gamma_e::FT
    c_h::FT
    c_p::FT
    eta::FT
    n0::FT
    ux0::FT
    uy0::FT
    uz0::FT
end

"""
    HybridFieldEquations{NDIMS}(; gamma_e=5/3, c_h=1.0, c_p=0.0, eta=0.0,
                                n0=1.0, ux0=0.0, uy0=0.0, uz0=0.0, FT=Float64)

Construct a `HybridFieldEquations{NDIMS, FT}` instance for `NDIMS ∈ (1, 2, 3)`.
"""
function HybridFieldEquations{NDIMS}(;
        gamma_e::Real = 5 / 3,
        c_h::Real = 1.0,
        c_p::Real = 0.0,
        eta::Real = 0.0,
        n0::Real = 1.0,
        ux0::Real = 0.0,
        uy0::Real = 0.0,
        uz0::Real = 0.0,
        FT::Type{<:Real} = Float64
    ) where {NDIMS}
    @assert NDIMS in (1, 2, 3) "HybridFieldEquations requires NDIMS in (1, 2, 3)"
    return HybridFieldEquations{NDIMS, FT}(
        FT(gamma_e), FT(c_h), FT(c_p), FT(eta),
        FT(n0), FT(ux0), FT(uy0), FT(uz0)
    )
end

Trixi.varnames(::typeof(Trixi.cons2cons), ::HybridFieldEquations) = ("Bx", "By", "Bz", "psi", "Pe")
Trixi.varnames(::typeof(Trixi.cons2prim), ::HybridFieldEquations) = ("Bx", "By", "Bz", "psi", "Pe")

@inline Trixi.cons2prim(u, ::HybridFieldEquations) = u
@inline Trixi.prim2cons(u, ::HybridFieldEquations) = u

"""
    extract_electron_pressure(u, equations::HybridFieldEquations)

Variable extractor returning scalar electron pressure `Pe = u[5]`, compatible with
`Trixi.PositivityPreservingLimiterZhangShu`.
"""
@inline extract_electron_pressure(u, ::HybridFieldEquations) = u[5]

"""
    hybrid_field_flux(u, ion_state, orientation::Integer, equations::HybridFieldEquations)

Evaluate the macroscopic hyperbolic flux `F_d(u; n, u_i)` in spatial direction
`orientation ∈ (1, 2, 3)` for state `u = (Bx, By, Bz, psi, Pe)` and nodal ion moments
`ion_state = (n, ux, uy, uz)`.
"""
@inline function hybrid_field_flux(
        u::SVector{5, FT},
        ion_state::SVector{4, FT},
        orientation::Integer,
        equations::HybridFieldEquations{NDIMS, FT}
    ) where {NDIMS, FT}
    Bx, By, Bz, psi, Pe = u
    _, ux, uy, uz = ion_state
    c_h = equations.c_h

    if orientation == 1
        f_Bx = c_h * psi
        f_By = ux * By - uy * Bx
        f_Bz = ux * Bz - uz * Bx
        f_psi = c_h * Bx
        f_Pe = ux * Pe
        return SVector{5, FT}(f_Bx, f_By, f_Bz, f_psi, f_Pe)
    elseif orientation == 2
        f_Bx = uy * Bx - ux * By
        f_By = c_h * psi
        f_Bz = uy * Bz - uz * By
        f_psi = c_h * By
        f_Pe = uy * Pe
        return SVector{5, FT}(f_Bx, f_By, f_Bz, f_psi, f_Pe)
    else
        f_Bx = uz * Bx - ux * Bz
        f_By = uz * By - uy * Bz
        f_Bz = c_h * psi
        f_psi = c_h * Bz
        f_Pe = uz * Pe
        return SVector{5, FT}(f_Bx, f_By, f_Bz, f_psi, f_Pe)
    end
end

@inline function Trixi.flux(
        u,
        orientation::Integer,
        equations::HybridFieldEquations{NDIMS, FT}
    ) where {NDIMS, FT}
    ion_state = SVector{4, FT}(equations.n0, equations.ux0, equations.uy0, equations.uz0)
    return hybrid_field_flux(SVector{5, FT}(u), ion_state, orientation, equations)
end

@inline function _fast_wave_speed(u, ion_state::SVector{4, FT}, eq::HybridFieldEquations{NDIMS, FT}) where {NDIMS, FT}
    Bx, By, Bz, _, Pe = u
    n = max(ion_state[1], FT(1.0e-12))
    B2 = Bx * Bx + By * By + Bz * Bz
    vA2 = B2 / n
    cs2 = eq.gamma_e * max(Pe, zero(FT)) / n
    return sqrt(vA2 + cs2)
end

@inline function Trixi.max_abs_speeds(
        u,
        equations::HybridFieldEquations{NDIMS, FT}
    ) where {NDIMS, FT}
    ion_state = SVector{4, FT}(equations.n0, equations.ux0, equations.uy0, equations.uz0)
    cf = _fast_wave_speed(u, ion_state, equations)
    sx = max(abs(equations.ux0) + cf, abs(equations.c_h))
    sy = max(abs(equations.uy0) + cf, abs(equations.c_h))
    sz = max(abs(equations.uz0) + cf, abs(equations.c_h))
    if NDIMS == 1
        return (sx,)
    elseif NDIMS == 2
        return (sx, sy)
    else
        return (sx, sy, sz)
    end
end

@inline function Trixi.max_abs_speed_naive(
        u_ll,
        u_rr,
        orientation::Integer,
        equations::HybridFieldEquations{NDIMS, FT}
    ) where {NDIMS, FT}
    ion_state = SVector{4, FT}(equations.n0, equations.ux0, equations.uy0, equations.uz0)
    cf_ll = _fast_wave_speed(u_ll, ion_state, equations)
    cf_rr = _fast_wave_speed(u_rr, ion_state, equations)
    u_dir = orientation == 1 ? abs(equations.ux0) : (orientation == 2 ? abs(equations.uy0) : abs(equations.uz0))
    return max(u_dir + max(cf_ll, cf_rr), abs(equations.c_h))
end

"""
    hybrid_field_source_terms(u, div_u, J_sq, equations::HybridFieldEquations)

Compute non-conservative and relaxation source terms for `(Bx, By, Bz, psi, Pe)`:
- Dedner GLM parabolic damping `-c_p * psi`
- Compressional electron heating `-(gamma_e - 1) * Pe * div_u`
- Ohmic Joule heating `+(gamma_e - 1) * eta * J_sq`
"""
@inline function hybrid_field_source_terms(
        u::SVector{5, FT},
        div_u::FT,
        J_sq::FT,
        equations::HybridFieldEquations{NDIMS, FT}
    ) where {NDIMS, FT}
    psi = u[4]
    Pe = u[5]
    s_psi = -equations.c_p * psi
    s_Pe = -(equations.gamma_e - one(FT)) * Pe * div_u + (equations.gamma_e - one(FT)) * equations.eta * J_sq
    return SVector{5, FT}(zero(FT), zero(FT), zero(FT), s_psi, s_Pe)
end

"""
    limit_electron_pressure_zhang_shu!(Pe::AbstractMatrix{FT}, basis::GLLBasis;
                                       threshold::Real = 1e-12) where FT

Apply Zhang–Shu cell-average positivity-preserving scaling to the electron pressure `Pe`
on each spatial element `(P, Nx)` using GLL quadrature weights `basis.w`.
Mirrors `Trixi.PositivityPreservingLimiterZhangShu` for scalar pressure fields.
"""
function limit_electron_pressure_zhang_shu!(
        Pe::AbstractMatrix{FT},
        basis::GLLBasis;
        threshold::Real = 1.0e-12
    ) where {FT}
    P, Nx = size(Pe)
    w = basis.w
    eps_ft = FT(threshold)

    @inbounds for i in 1:Nx
        w_sum = zero(FT)
        pe_bar = zero(FT)
        pe_min = typemax(FT)
        for a in 1:P
            wa = FT(w[a])
            val = Pe[a, i]
            w_sum += wa
            pe_bar += wa * val
            pe_min = min(pe_min, val)
        end
        pe_bar /= w_sum

        if pe_bar <= eps_ft
            for a in 1:P
                Pe[a, i] = eps_ft
            end
        elseif pe_min < eps_ft
            theta = min(one(FT), (pe_bar - eps_ft) / (pe_bar - pe_min + eps(FT)))
            for a in 1:P
                Pe[a, i] = theta * (Pe[a, i] - pe_bar) + pe_bar
            end
        end
    end
    return Pe
end

"""
    step_trixi_macroscopic_fields!(fields::HybridFields1D, basis::GLLBasis, grid::PhaseGrid1D3V, dt::Real;
                                   gamma_e::Real = 5/3, c_h::Real = 1.0, c_p::Real = 0.0,
                                   eta::Real = 0.0, Te::Real = 0.0, n_floor::Real = 1e-4,
                                   apply_pe_limiter::Bool = true, pe_threshold::Real = 1e-12)

Advance 1D3V macroscopic fields `(By, Bz, Pe)` and update `(Ex, Ey, Ez)` over time step `dt`
using [`HybridFieldEquations`](@ref) numerical fluxes (`Trixi.flux_lax_friedrichs`),
Hall + ambipolar Ohm's law, and Zhang–Shu electron pressure positivity limiting.
"""
function step_trixi_macroscopic_fields!(
        fields::HybridFields1D,
        basis::GLLBasis,
        grid::PhaseGrid1D3V{FT},
        dt::Real;
        gamma_e::Real = 5 / 3,
        c_h::Real = 1.0,
        c_p::Real = 0.0,
        eta::Real = 0.0,
        Te::Real = 0.0,
        n_floor::Real = 1.0e-4,
        apply_pe_limiter::Bool = true,
        pe_threshold::Real = 1.0e-12
    ) where {FT}
    P, Nx = size(fields.By)
    dx = grid.dx
    dx_inv = grid.dx_inv
    jac = FT(2.0) / dx
    D = basis.D
    w = basis.w
    dt_ft = FT(dt)
    nf_ft = FT(n_floor)

    eq = HybridFieldEquations{1}(;
        gamma_e = gamma_e, c_h = c_h, c_p = c_p, eta = eta, FT = FT
    )

    # 1. Compute J = curl(B) and Ohm's law E including Hall + grad(Pe)/n
    Jx = zeros(FT, P, Nx)
    Jy = zeros(FT, P, Nx)
    Jz = zeros(FT, P, Nx)
    fill_current_density_1d!(Jx, Jy, Jz, fields.Bx, fields.By, fields.Bz, basis, dx_inv; periodic = true)
    compute_ohm_electric_field!(
        fields, basis, dx_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = true,
        electron_model = :pe, gamma_e = gamma_e
    )

    # 2. Assemble DG volume + Rusanov / Lax-Friedrichs surface flux for (By, Bz, Pe)
    rhs_By = similar(fields.By)
    rhs_Bz = similar(fields.Bz)
    rhs_Pe = similar(fields.Pe)

    F_vol = Vector{SVector{5, FT}}(undef, P)
    du_x = Vector{FT}(undef, P)

    @inbounds for i in 1:Nx
        for a in 1:P
            n_val = max(fields.n[a, i], nf_ft)
            ux_val = fields.ux[a, i]
            uy_val = fields.uy[a, i]
            uz_val = fields.uz[a, i]
            du_x[a] = ux_val

            u_node = SVector{5, FT}(
                fields.Bx, fields.By[a, i], fields.Bz[a, i], zero(FT), fields.Pe[a, i]
            )
            ion_node = SVector{4, FT}(n_val, ux_val, uy_val, uz_val)
            fc = hybrid_field_flux(u_node, ion_node, 1, eq)
            # Include full Ohm's law E_y, E_z in magnetic induction flux
            F_vol[a] = SVector{5, FT}(fc[1], -fields.Ez[a, i], fields.Ey[a, i], fc[4], fc[5])
        end

        for a in 1:P
            dF_By = zero(FT)
            dF_Bz = zero(FT)
            dF_Pe = zero(FT)
            div_u = zero(FT)
            for m in 1:P
                Dam = FT(D[a, m])
                dF_By += Dam * F_vol[m][2]
                dF_Bz += Dam * F_vol[m][3]
                dF_Pe += Dam * F_vol[m][5]
                div_u += Dam * du_x[m]
            end
            div_u *= jac
            J_sq = Jx[a, i]^2 + Jy[a, i]^2 + Jz[a, i]^2
            u_node = SVector{5, FT}(
                fields.Bx, fields.By[a, i], fields.Bz[a, i], zero(FT), fields.Pe[a, i]
            )
            src = hybrid_field_source_terms(u_node, div_u, J_sq, eq)

            rhs_By[a, i] = -jac * dF_By
            rhs_Bz[a, i] = -jac * dF_Bz
            rhs_Pe[a, i] = -jac * dF_Pe + src[5]
        end
    end

    # Periodic inter-element surface fluxes using Trixi.flux_lax_friedrichs dissipation
    @inbounds for i in 1:Nx
        iL = i == 1 ? Nx : i - 1
        iR = i == Nx ? 1 : i + 1

        # Left interface (between (P, iL) and (1, i))
        u_minus_L = SVector{5, FT}(fields.Bx, fields.By[P, iL], fields.Bz[P, iL], zero(FT), fields.Pe[P, iL])
        u_plus_L = SVector{5, FT}(fields.Bx, fields.By[1, i], fields.Bz[1, i], zero(FT), fields.Pe[1, i])
        f_num_L = Trixi.flux_lax_friedrichs(u_minus_L, u_plus_L, 1, eq)
        f_int_L = Trixi.flux(u_plus_L, 1, eq)

        # Right interface (between (P, i) and (1, iR))
        u_minus_R = SVector{5, FT}(fields.Bx, fields.By[P, i], fields.Bz[P, i], zero(FT), fields.Pe[P, i])
        u_plus_R = SVector{5, FT}(fields.Bx, fields.By[1, iR], fields.Bz[1, iR], zero(FT), fields.Pe[1, iR])
        f_num_R = Trixi.flux_lax_friedrichs(u_minus_R, u_plus_R, 1, eq)
        f_int_R = Trixi.flux(u_minus_R, 1, eq)

        # SAT penalty: -jac / w_boundary * (F* - F_int) * n_out
        rhs_By[1, i] += (jac / FT(w[1])) * (f_num_L[2] - f_int_L[2])
        rhs_Bz[1, i] += (jac / FT(w[1])) * (f_num_L[3] - f_int_L[3])
        rhs_Pe[1, i] += (jac / FT(w[1])) * (f_num_L[5] - f_int_L[5])

        rhs_By[P, i] -= (jac / FT(w[P])) * (f_num_R[2] - f_int_R[2])
        rhs_Bz[P, i] -= (jac / FT(w[P])) * (f_num_R[3] - f_int_R[3])
        rhs_Pe[P, i] -= (jac / FT(w[P])) * (f_num_R[5] - f_int_R[5])
    end

    @inbounds for i in 1:Nx, a in 1:P
        fields.By[a, i] += dt_ft * rhs_By[a, i]
        fields.Bz[a, i] += dt_ft * rhs_Bz[a, i]
        fields.Pe[a, i] += dt_ft * rhs_Pe[a, i]
    end

    if apply_pe_limiter
        limit_electron_pressure_zhang_shu!(fields.Pe, basis; threshold = pe_threshold)
    end

    # Refresh E at updated state
    compute_ohm_electric_field!(
        fields, basis, dx_inv;
        Te = Te, eta = eta, n_floor = n_floor, periodic = true,
        electron_model = :pe, gamma_e = gamma_e
    )

    return fields
end

end # module TrixiFieldBridge
