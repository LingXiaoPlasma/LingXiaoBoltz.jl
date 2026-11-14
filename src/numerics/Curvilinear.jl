module Curvilinear

using StaticArrays
using LinearAlgebra
using KernelAbstractions

using ..BasisGLL: GLLBasis, GLLBasis4
using ..Grids: PhaseGrid2D3V, PhaseSpacePool2D3V
using ..Grids: PhaseGrid3D3V, PhaseSpacePool3D3V
using ..Grids: BlockManager
using ..TimerUtils: @_cpu_batch, @_fma

export AbstractCurvilinearMapping2D,
    AbstractCurvilinearMapping3D,
    AnnularSectorMapping2D,
    ConformalSheathMapping2D,
    DipolarFluxTubeMapping2D,
    WavyMapping3D,
    SphericalShellMapping3D,
    CurvilinearMetric2D,
    CurvilinearMetric3D,
    compute_curvilinear_metric_2d,
    compute_curvilinear_metric_3d,
    verify_gcl_metric_invariants_2d,
    verify_gcl_metric_invariants_3d,
    curvilinear_spatial_advection_rhs_2d!,
    curvilinear_vlasov_x_advection_2d!,
    verify_freestream_curvilinear_2d

# ==============================================================================
# 1. Abstract Coordinate Mapping Interfaces
# ==============================================================================

abstract type AbstractCurvilinearMapping2D end
abstract type AbstractCurvilinearMapping3D end

"""
    AnnularSectorMapping2D(r_min, r_max, theta_min, theta_max)

Curvilinear mapping from reference square `[-1, 1]²` to an annular polar sector `[r_min, r_max] × [theta_min, theta_max]`.
"""
Base.@kwdef struct AnnularSectorMapping2D <: AbstractCurvilinearMapping2D
    r_min::Float64 = 1.0
    r_max::Float64 = 3.0
    theta_min::Float64 = 0.0
    theta_max::Float64 = 0.5π
end

function (map::AnnularSectorMapping2D)(xi::Real, eta::Real)
    r = map.r_min + 0.5 * (map.r_max - map.r_min) * (xi + 1.0)
    th = map.theta_min + 0.5 * (map.theta_max - map.theta_min) * (eta + 1.0)
    x = r * cos(th)
    y = r * sin(th)
    return (x, y)
end

"""
    ConformalSheathMapping2D(R_obs, R_outer, alpha, theta_min, theta_max)

Hyperbolic sine boundary-layer clustered coordinate mapping around a planetary obstacle:
r(ξ) = R_obs + (R_outer - R_obs) * sinh(α(ξ + 1)/2) / sinh(α).
Smoothly concentrates GLL nodes against the obstacle surface `r = R_obs` to resolve Debye/plasma sheaths.
"""
Base.@kwdef struct ConformalSheathMapping2D <: AbstractCurvilinearMapping2D
    R_obs::Float64 = 1.0
    R_outer::Float64 = 4.0
    alpha::Float64 = 2.5
    theta_min::Float64 = -0.5π
    theta_max::Float64 = 0.5π
end

function (map::ConformalSheathMapping2D)(xi::Real, eta::Real)
    s = 0.5 * (xi + 1.0)
    r = map.R_obs + (map.R_outer - map.R_obs) * (sinh(map.alpha * s) / sinh(map.alpha))
    th = map.theta_min + 0.5 * (map.theta_max - map.theta_min) * (eta + 1.0)
    x = r * cos(th)
    y = r * sin(th)
    return (x, y)
end

"""
    DipolarFluxTubeMapping2D(L_min, L_max, chi_min, chi_max, Rp)

Coordinates aligned with planetary magnetic dipole flux tubes:
L-shell parameter L and conjugate magnetic potential χ:
Field lines follow r = L * Rp * sin²θ, with B₀ strictly parallel to the χ coordinate.
"""
Base.@kwdef struct DipolarFluxTubeMapping2D <: AbstractCurvilinearMapping2D
    L_min::Float64 = 2.0
    L_max::Float64 = 6.0
    chi_min::Float64 = -0.05
    chi_max::Float64 = 0.05
    Rp::Float64 = 1.0
end

function (map::DipolarFluxTubeMapping2D)(xi::Real, eta::Real)
    L = map.L_min + 0.5 * (map.L_max - map.L_min) * (xi + 1.0)
    chi = map.chi_min + 0.5 * (map.chi_max - map.chi_min) * (eta + 1.0)

    # Solve algebraic dipole equation for u = cos(theta):
    # u = (L * Rp)² (1 - u²)² * chi
    # Monotonically increasing function u / (1 - u²)² = C solved via bracketed bisection + Newton
    C = (L * map.Rp)^2 * chi
    if abs(C) < 1.0e-14
        u = 0.0
    else
        u_low = C > 0 ? 0.0 : -0.9999
        u_high = C > 0 ? 0.9999 : 0.0
        for _ in 1:24
            u_mid = 0.5 * (u_low + u_high)
            val = u_mid / (1.0 - u_mid^2)^2
            if val < C
                u_low = u_mid
            else
                u_high = u_mid
            end
        end
        u = 0.5 * (u_low + u_high)
        for _ in 1:4
            f_val = u - C * (1.0 - u^2)^2
            df_val = 1.0 + 4.0 * C * u * (1.0 - u^2)
            u -= f_val / df_val
            u = clamp(u, -0.9999, 0.9999)
        end
    end

    sin_th = sqrt(max(0.0, 1.0 - u^2))
    r = L * map.Rp * sin_th^2
    x = r * sin_th
    z = r * u
    return (x, z)
end

"""
    WavyMapping3D(Lx, Ly, Lz, amp_x, amp_y, amp_z)

3D wavy curvilinear mapped box with smooth internal volume deformation.
"""
Base.@kwdef struct WavyMapping3D <: AbstractCurvilinearMapping3D
    Lx::Float64 = 2π
    Ly::Float64 = 2π
    Lz::Float64 = 2π
    amp_x::Float64 = 0.1
    amp_y::Float64 = 0.1
    amp_z::Float64 = 0.1
end

function (map::WavyMapping3D)(xi::Real, eta::Real, zeta::Real)
    x0 = 0.5 * map.Lx * (xi + 1.0)
    y0 = 0.5 * map.Ly * (eta + 1.0)
    z0 = 0.5 * map.Lz * (zeta + 1.0)

    x = x0 + map.amp_x * sin(y0) * cos(z0)
    y = y0 + map.amp_y * sin(z0) * cos(x0)
    z = z0 + map.amp_z * sin(x0) * cos(y0)
    return (x, y, z)
end

"""
    SphericalShellMapping3D(r_min, r_max, th_min, th_max, ph_min, ph_max)

3D spherical-shell sector mapping: (xi, eta, zeta) -> (r, theta, phi) -> (x, y, z).
"""
Base.@kwdef struct SphericalShellMapping3D <: AbstractCurvilinearMapping3D
    r_min::Float64 = 1.0
    r_max::Float64 = 3.0
    th_min::Float64 = 0.2π
    th_max::Float64 = 0.8π
    ph_min::Float64 = 0.1π
    ph_max::Float64 = 0.9π
end

function (map::SphericalShellMapping3D)(xi::Real, eta::Real, zeta::Real)
    r = map.r_min + 0.5 * (map.r_max - map.r_min) * (xi + 1.0)
    th = map.th_min + 0.5 * (map.th_max - map.th_min) * (eta + 1.0)
    ph = map.ph_min + 0.5 * (map.ph_max - map.ph_min) * (zeta + 1.0)

    x = r * sin(th) * cos(ph)
    y = r * sin(th) * sin(ph)
    z = r * cos(th)
    return (x, y, z)
end

# ==============================================================================
# 2. Metric Storage Structs
# ==============================================================================

struct CurvilinearMetric2D{FT}
    Nx::Int
    Ny::Int
    x::Array{FT, 4}        # Physical x coordinates: (4, 4, Nx, Ny)
    y::Array{FT, 4}        # Physical y coordinates: (4, 4, Nx, Ny)
    J::Array{FT, 4}        # Metric Jacobian det(dx/dxi)
    inv_J::Array{FT, 4}    # Inverse Jacobian 1/J
    Ja_xi_1::Array{FT, 4}  # Contravariant metric vector: (J a^xi)_1 = dy/deta
    Ja_xi_2::Array{FT, 4}  # Contravariant metric vector: (J a^xi)_2 = -dx/deta
    Ja_eta_1::Array{FT, 4} # Contravariant metric vector: (J a^eta)_1 = -dy/dxi
    Ja_eta_2::Array{FT, 4} # Contravariant metric vector: (J a^eta)_2 = dx/dxi
end

struct CurvilinearMetric3D{FT}
    Nx::Int
    Ny::Int
    Nz::Int
    x::Array{FT, 6}
    y::Array{FT, 6}
    z::Array{FT, 6}
    J::Array{FT, 6}
    inv_J::Array{FT, 6}
    Ja1_x::Array{FT, 6}
    Ja1_y::Array{FT, 6}
    Ja1_z::Array{FT, 6}
    Ja2_x::Array{FT, 6}
    Ja2_y::Array{FT, 6}
    Ja2_z::Array{FT, 6}
    Ja3_x::Array{FT, 6}
    Ja3_y::Array{FT, 6}
    Ja3_z::Array{FT, 6}
end

# ==============================================================================
# 3. Metric Evaluation via Invariant Curl Formulation (GCL Preserving)
# ==============================================================================

"""
    compute_curvilinear_metric_2d(mapping, Nx, Ny, basis; FT=Float64)

Compute metric Jacobian and contravariant metric vectors on a 2D curvilinear mesh.
Uses exact SBP differentiation in conservative curl form, guaranteeing discrete
satisfaction of the Geometric Conservation Law (GCL) to machine precision (< 1e-14).
"""
function compute_curvilinear_metric_2d(
        mapping::AbstractCurvilinearMapping2D,
        Nx::Int,
        Ny::Int,
        basis::GLLBasis;
        FT::Type = Float64
    )
    x = zeros(FT, length(basis.ξ), length(basis.ξ), Nx, Ny)
    y = zeros(FT, length(basis.ξ), length(basis.ξ), Nx, Ny)
    J = zeros(FT, length(basis.ξ), length(basis.ξ), Nx, Ny)
    inv_J = zeros(FT, length(basis.ξ), length(basis.ξ), Nx, Ny)
    Ja_xi_1 = zeros(FT, length(basis.ξ), length(basis.ξ), Nx, Ny)
    Ja_xi_2 = zeros(FT, length(basis.ξ), length(basis.ξ), Nx, Ny)
    Ja_eta_1 = zeros(FT, length(basis.ξ), length(basis.ξ), Nx, Ny)
    Ja_eta_2 = zeros(FT, length(basis.ξ), length(basis.ξ), Nx, Ny)

    nodes = basis.ξ
    D = basis.D

    # 1. Evaluate physical coordinates on all elements
    # Map element indices (ix, iy) into local reference domains
    for iy in 1:Ny, ix in 1:Nx
        for ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
            xi_glob = -1.0 + (2.0 / Nx) * ((ix - 1) + 0.5 * (nodes[ax] + 1.0))
            eta_glob = -1.0 + (2.0 / Ny) * ((iy - 1) + 0.5 * (nodes[ay] + 1.0))
            x_val, y_val = mapping(xi_glob, eta_glob)
            x[ax, ay, ix, iy] = FT(x_val)
            y[ax, ay, ix, iy] = FT(y_val)
        end
    end

    # 2. Invariant curl form for metrics on each element:
    # (J a^xi)_1 = dy/deta,   (J a^xi)_2 = -dx/deta
    # (J a^eta)_1 = -dy/dxi,  (J a^eta)_2 = dx/dxi
    for iy in 1:Ny, ix in 1:Nx
        for ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
            # Differentiation along local element reference coordinates xi and eta
            dx_dxi = sum(D[ax, m] * x[m, ay, ix, iy] for m in 1:length(basis.ξ))
            dy_dxi = sum(D[ax, m] * y[m, ay, ix, iy] for m in 1:length(basis.ξ))
            dx_deta = sum(D[ay, m] * x[ax, m, ix, iy] for m in 1:length(basis.ξ))
            dy_deta = sum(D[ay, m] * y[ax, m, ix, iy] for m in 1:length(basis.ξ))

            # Contravariant vectors
            Ja_xi_1[ax, ay, ix, iy] = dy_deta
            Ja_xi_2[ax, ay, ix, iy] = -dx_deta
            Ja_eta_1[ax, ay, ix, iy] = -dy_dxi
            Ja_eta_2[ax, ay, ix, iy] = dx_dxi

            # Jacobian J = x_xi * y_eta - x_eta * y_xi
            det_J = dx_dxi * dy_deta - dx_deta * dy_dxi
            @assert det_J > 0 "Non-positive metric Jacobian det(J) = $det_J at ($ax, $ay, $ix, $iy)"
            J[ax, ay, ix, iy] = FT(det_J)
            inv_J[ax, ay, ix, iy] = FT(1.0 / det_J)
        end
    end

    return CurvilinearMetric2D{FT}(Nx, Ny, x, y, J, inv_J, Ja_xi_1, Ja_xi_2, Ja_eta_1, Ja_eta_2)
end

"""
    compute_curvilinear_metric_3d(mapping, Nx, Ny, Nz, basis; FT=Float64)

Compute metric Jacobian and contravariant metric vectors on a 3D curvilinear mesh using Kopriva's invariant cross-product form.
"""
function compute_curvilinear_metric_3d(
        mapping::AbstractCurvilinearMapping3D,
        Nx::Int,
        Ny::Int,
        Nz::Int,
        basis::GLLBasis;
        FT::Type = Float64
    )
    x = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)
    y = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)
    z = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)
    J = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)
    inv_J = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)

    Ja1_x = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)
    Ja1_y = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)
    Ja1_z = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)
    Ja2_x = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)
    Ja2_y = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)
    Ja2_z = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)
    Ja3_x = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)
    Ja3_y = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)
    Ja3_z = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ), Nx, Ny, Nz)

    nodes = basis.ξ
    D = basis.D

    # 1. Evaluate coordinates
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:length(basis.ξ), ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
            xi_g = -1.0 + (2.0 / Nx) * ((ix - 1) + 0.5 * (nodes[ax] + 1.0))
            eta_g = -1.0 + (2.0 / Ny) * ((iy - 1) + 0.5 * (nodes[ay] + 1.0))
            zeta_g = -1.0 + (2.0 / Nz) * ((iz - 1) + 0.5 * (nodes[az] + 1.0))
            x_val, y_val, z_val = mapping(xi_g, eta_g, zeta_g)
            x[ax, ay, az, ix, iy, iz] = FT(x_val)
            y[ax, ay, az, ix, iy, iz] = FT(y_val)
            z[ax, ay, az, ix, iy, iz] = FT(z_val)
        end
    end

    # 2. Kopriva invariant cross-product form:
    # J a^1 = 0.5 * [ D2(X x dX3) - D3(X x dX2) ]
    # J a^2 = 0.5 * [ D3(X x dX1) - D1(X x dX3) ]
    # J a^3 = 0.5 * [ D1(X x dX2) - D2(X x dX1) ]
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        # Element coordinate views
        xe = @view x[:, :, :, ix, iy, iz]
        ye = @view y[:, :, :, ix, iy, iz]
        ze = @view z[:, :, :, ix, iy, iz]

        # Derivatives along 1, 2, 3
        dx1 = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ)); dy1 = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ)); dz1 = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ))
        dx2 = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ)); dy2 = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ)); dz2 = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ))
        dx3 = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ)); dy3 = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ)); dz3 = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ))

        for az in 1:length(basis.ξ), ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
            dx1[ax, ay, az] = sum(D[ax, m] * xe[m, ay, az] for m in 1:length(basis.ξ))
            dy1[ax, ay, az] = sum(D[ax, m] * ye[m, ay, az] for m in 1:length(basis.ξ))
            dz1[ax, ay, az] = sum(D[ax, m] * ze[m, ay, az] for m in 1:length(basis.ξ))

            dx2[ax, ay, az] = sum(D[ay, m] * xe[ax, m, az] for m in 1:length(basis.ξ))
            dy2[ax, ay, az] = sum(D[ay, m] * ye[ax, m, az] for m in 1:length(basis.ξ))
            dz2[ax, ay, az] = sum(D[ay, m] * ze[ax, m, az] for m in 1:length(basis.ξ))

            dx3[ax, ay, az] = sum(D[az, m] * xe[ax, ay, m] for m in 1:length(basis.ξ))
            dy3[ax, ay, az] = sum(D[az, m] * ye[ax, ay, m] for m in 1:length(basis.ξ))
            dz3[ax, ay, az] = sum(D[az, m] * ze[ax, ay, m] for m in 1:length(basis.ξ))
        end

        # Cross products: X x dX1, X x dX2, X x dX3
        X_dX1_x = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ)); X_dX1_y = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ)); X_dX1_z = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ))
        X_dX2_x = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ)); X_dX2_y = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ)); X_dX2_z = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ))
        X_dX3_x = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ)); X_dX3_y = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ)); X_dX3_z = zeros(FT, length(basis.ξ), length(basis.ξ), length(basis.ξ))

        for az in 1:length(basis.ξ), ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
            X_dX1_x[ax, ay, az] = ye[ax, ay, az] * dz1[ax, ay, az] - ze[ax, ay, az] * dy1[ax, ay, az]
            X_dX1_y[ax, ay, az] = ze[ax, ay, az] * dx1[ax, ay, az] - xe[ax, ay, az] * dz1[ax, ay, az]
            X_dX1_z[ax, ay, az] = xe[ax, ay, az] * dy1[ax, ay, az] - ye[ax, ay, az] * dx1[ax, ay, az]

            X_dX2_x[ax, ay, az] = ye[ax, ay, az] * dz2[ax, ay, az] - ze[ax, ay, az] * dy2[ax, ay, az]
            X_dX2_y[ax, ay, az] = ze[ax, ay, az] * dx2[ax, ay, az] - xe[ax, ay, az] * dz2[ax, ay, az]
            X_dX2_z[ax, ay, az] = xe[ax, ay, az] * dy2[ax, ay, az] - ye[ax, ay, az] * dx2[ax, ay, az]

            X_dX3_x[ax, ay, az] = ye[ax, ay, az] * dz3[ax, ay, az] - ze[ax, ay, az] * dy3[ax, ay, az]
            X_dX3_y[ax, ay, az] = ze[ax, ay, az] * dx3[ax, ay, az] - xe[ax, ay, az] * dz3[ax, ay, az]
            X_dX3_z[ax, ay, az] = xe[ax, ay, az] * dy3[ax, ay, az] - ye[ax, ay, az] * dx3[ax, ay, az]
        end

        for az in 1:length(basis.ξ), ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
            # Ja1 = 0.5 * [ D2(X x dX3) - D3(X x dX2) ]
            d2_X_dX3_x = sum(D[ay, m] * X_dX3_x[ax, m, az] for m in 1:length(basis.ξ))
            d2_X_dX3_y = sum(D[ay, m] * X_dX3_y[ax, m, az] for m in 1:length(basis.ξ))
            d2_X_dX3_z = sum(D[ay, m] * X_dX3_z[ax, m, az] for m in 1:length(basis.ξ))

            d3_X_dX2_x = sum(D[az, m] * X_dX2_x[ax, ay, m] for m in 1:length(basis.ξ))
            d3_X_dX2_y = sum(D[az, m] * X_dX2_y[ax, ay, m] for m in 1:length(basis.ξ))
            d3_X_dX2_z = sum(D[az, m] * X_dX2_z[ax, ay, m] for m in 1:length(basis.ξ))

            Ja1_x[ax, ay, az, ix, iy, iz] = FT(0.5) * (d2_X_dX3_x - d3_X_dX2_x)
            Ja1_y[ax, ay, az, ix, iy, iz] = FT(0.5) * (d2_X_dX3_y - d3_X_dX2_y)
            Ja1_z[ax, ay, az, ix, iy, iz] = FT(0.5) * (d2_X_dX3_z - d3_X_dX2_z)

            # Ja2 = 0.5 * [ D3(X x dX1) - D1(X x dX3) ]
            d3_X_dX1_x = sum(D[az, m] * X_dX1_x[ax, ay, m] for m in 1:length(basis.ξ))
            d3_X_dX1_y = sum(D[az, m] * X_dX1_y[ax, ay, m] for m in 1:length(basis.ξ))
            d3_X_dX1_z = sum(D[az, m] * X_dX1_z[ax, ay, m] for m in 1:length(basis.ξ))

            d1_X_dX3_x = sum(D[ax, m] * X_dX3_x[m, ay, az] for m in 1:length(basis.ξ))
            d1_X_dX3_y = sum(D[ax, m] * X_dX3_y[m, ay, az] for m in 1:length(basis.ξ))
            d1_X_dX3_z = sum(D[ax, m] * X_dX3_z[m, ay, az] for m in 1:length(basis.ξ))

            Ja2_x[ax, ay, az, ix, iy, iz] = FT(0.5) * (d3_X_dX1_x - d1_X_dX3_x)
            Ja2_y[ax, ay, az, ix, iy, iz] = FT(0.5) * (d3_X_dX1_y - d1_X_dX3_y)
            Ja2_z[ax, ay, az, ix, iy, iz] = FT(0.5) * (d3_X_dX1_z - d1_X_dX3_z)

            # Ja3 = 0.5 * [ D1(X x dX2) - D2(X x dX1) ]
            d1_X_dX2_x = sum(D[ax, m] * X_dX2_x[m, ay, az] for m in 1:length(basis.ξ))
            d1_X_dX2_y = sum(D[ax, m] * X_dX2_y[m, ay, az] for m in 1:length(basis.ξ))
            d1_X_dX2_z = sum(D[ax, m] * X_dX2_z[m, ay, az] for m in 1:length(basis.ξ))

            d2_X_dX1_x = sum(D[ay, m] * X_dX1_x[ax, m, az] for m in 1:length(basis.ξ))
            d2_X_dX1_y = sum(D[ay, m] * X_dX1_y[ax, m, az] for m in 1:length(basis.ξ))
            d2_X_dX1_z = sum(D[ay, m] * X_dX1_z[ax, m, az] for m in 1:length(basis.ξ))

            Ja3_x[ax, ay, az, ix, iy, iz] = FT(0.5) * (d1_X_dX2_x - d2_X_dX1_x)
            Ja3_y[ax, ay, az, ix, iy, iz] = FT(0.5) * (d1_X_dX2_y - d2_X_dX1_y)
            Ja3_z[ax, ay, az, ix, iy, iz] = FT(0.5) * (d1_X_dX2_z - d2_X_dX1_z)

            # Standard Jacobian J = dX1 · (dX2 x dX3)
            det_J = dx1[ax, ay, az] * (dy2[ax, ay, az] * dz3[ax, ay, az] - dz2[ax, ay, az] * dy3[ax, ay, az]) -
                dy1[ax, ay, az] * (dx2[ax, ay, az] * dz3[ax, ay, az] - dz2[ax, ay, az] * dx3[ax, ay, az]) +
                dz1[ax, ay, az] * (dx2[ax, ay, az] * dy3[ax, ay, az] - dy2[ax, ay, az] * dx3[ax, ay, az])

            @assert det_J > 0 "Non-positive 3D Jacobian det(J) = $det_J at ($ax, $ay, $az, $ix, $iy, $iz)"
            J[ax, ay, az, ix, iy, iz] = FT(det_J)
            inv_J[ax, ay, az, ix, iy, iz] = FT(1.0 / det_J)
        end
    end

    return CurvilinearMetric3D{FT}(Nx, Ny, Nz, x, y, z, J, inv_J, Ja1_x, Ja1_y, Ja1_z, Ja2_x, Ja2_y, Ja2_z, Ja3_x, Ja3_y, Ja3_z)
end

# ==============================================================================
# 4. Discrete Geometric Conservation Law (GCL) Verification
# ==============================================================================

"""
    verify_gcl_metric_invariants_2d(metrics, basis)

Audit discrete satisfaction of the Geometric Conservation Law (GCL) on each element:
    D_xi (J a^xi) + D_eta (J a^eta) ≡ 0.
Returns maximum residual across all elements and components.
"""
function verify_gcl_metric_invariants_2d(metrics::CurvilinearMetric2D{FT}, basis::GLLBasis) where {FT}
    Nx, Ny = metrics.Nx, metrics.Ny
    D = basis.D

    max_res_x = zero(FT)
    max_res_y = zero(FT)

    for iy in 1:Ny, ix in 1:Nx
        for ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
            d_Jaxi_1 = sum(D[ax, m] * metrics.Ja_xi_1[m, ay, ix, iy] for m in 1:length(basis.ξ))
            d_Jaeta_1 = sum(D[ay, m] * metrics.Ja_eta_1[ax, m, ix, iy] for m in 1:length(basis.ξ))
            res_x = abs(d_Jaxi_1 + d_Jaeta_1)

            d_Jaxi_2 = sum(D[ax, m] * metrics.Ja_xi_2[m, ay, ix, iy] for m in 1:length(basis.ξ))
            d_Jaeta_2 = sum(D[ay, m] * metrics.Ja_eta_2[ax, m, ix, iy] for m in 1:length(basis.ξ))
            res_y = abs(d_Jaxi_2 + d_Jaeta_2)

            max_res_x = max(max_res_x, res_x)
            max_res_y = max(max_res_y, res_y)
        end
    end
    return (max_res_x, max_res_y)
end

"""
    verify_gcl_metric_invariants_3d(metrics, basis)

Audit discrete satisfaction of 3D Geometric Conservation Law:
    D1(J a^1) + D2(J a^2) + D3(J a^3) ≡ 0.
"""
function verify_gcl_metric_invariants_3d(metrics::CurvilinearMetric3D{FT}, basis::GLLBasis) where {FT}
    Nx, Ny, Nz = metrics.Nx, metrics.Ny, metrics.Nz
    D = basis.D

    max_res_x = zero(FT)
    max_res_y = zero(FT)
    max_res_z = zero(FT)

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:length(basis.ξ), ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
            rx = abs(
                sum(D[ax, m] * metrics.Ja1_x[m, ay, az, ix, iy, iz] for m in 1:length(basis.ξ)) +
                    sum(D[ay, m] * metrics.Ja2_x[ax, m, az, ix, iy, iz] for m in 1:length(basis.ξ)) +
                    sum(D[az, m] * metrics.Ja3_x[ax, ay, m, ix, iy, iz] for m in 1:length(basis.ξ))
            )
            ry = abs(
                sum(D[ax, m] * metrics.Ja1_y[m, ay, az, ix, iy, iz] for m in 1:length(basis.ξ)) +
                    sum(D[ay, m] * metrics.Ja2_y[ax, m, az, ix, iy, iz] for m in 1:length(basis.ξ)) +
                    sum(D[az, m] * metrics.Ja3_y[ax, ay, m, ix, iy, iz] for m in 1:length(basis.ξ))
            )
            rz = abs(
                sum(D[ax, m] * metrics.Ja1_z[m, ay, az, ix, iy, iz] for m in 1:length(basis.ξ)) +
                    sum(D[ay, m] * metrics.Ja2_z[ax, m, az, ix, iy, iz] for m in 1:length(basis.ξ)) +
                    sum(D[az, m] * metrics.Ja3_z[ax, ay, m, ix, iy, iz] for m in 1:length(basis.ξ))
            )
            max_res_x = max(max_res_x, rx)
            max_res_y = max(max_res_y, ry)
            max_res_z = max(max_res_z, rz)
        end
    end
    return (max_res_x, max_res_y, max_res_z)
end

# ==============================================================================
# 5. Curvilinear Kinetic Streaming & Free-Stream Preservation
# ==============================================================================

"""
    curvilinear_spatial_advection_rhs_2d!(rhs, f_arr, vx, vy, metrics, basis)

Compute spatial streaming RHS on 2D spatial GLL elements for velocity `(vx, vy)`:
`rhs[ax, ay, ix, iy] = - (1 / J) * [ ∂/∂ξ (J U^ξ f) + ∂/∂η (J U^η f) ]`
where contravariant streaming fluxes are:
`J U^ξ = (J a^ξ)_1 vx + (J a^ξ)_2 vy`
`J U^η = (J a^η)_1 vx + (J a^η)_2 vy`.
Exact SBP differentiation preserves discrete GCL and constant states f ≡ C to machine precision (< 1e-14).
"""
@inline function _curv_zero_tail_6d!(arr::AbstractArray{FT, 6}, n_act::Int) where {FT}
    cap = size(arr, 6)
    n_act >= cap && return nothing
    stride = length(arr) ÷ cap
    start_idx = stride * n_act + 1
    end_idx = length(arr)
    z = zero(FT)
    if arr isa Array
        @_cpu_batch for idx in start_idx:end_idx
            @inbounds arr[idx] = z
        end
    else
        @inbounds for idx in start_idx:end_idx
            arr[idx] = z
        end
    end
    return nothing
end

@inline function _curv_spatial_cell_2d!(
        c::Int,
        rhs::AbstractArray{FT, 4},
        f_arr::AbstractArray{FT, 4},
        vx_ft::FT,
        vy_ft::FT,
        ja_xi1::AbstractArray{FT, 4},
        ja_xi2::AbstractArray{FT, 4},
        ja_eta1::AbstractArray{FT, 4},
        ja_eta2::AbstractArray{FT, 4},
        inv_J::AbstractArray{FT, 4},
        basis::GLLBasis{P, FT},
        Nx::Int
    ) where {P, FT}
    D = basis.D
    ix = (c - 1) % Nx + 1
    iy = (c - 1) ÷ Nx + 1
    @inbounds for ay in 1:P, ax in 1:P
        dF_xi = zero(FT)
        dF_eta = zero(FT)
        for m in 1:P
            ju_xi_m = @_fma ja_xi1[m, ay, ix, iy] * vx_ft + ja_xi2[m, ay, ix, iy] * vy_ft
            dF_xi = @_fma D[ax, m] * (ju_xi_m * f_arr[m, ay, ix, iy]) + dF_xi
            ju_eta_m = @_fma ja_eta1[ax, m, ix, iy] * vx_ft + ja_eta2[ax, m, ix, iy] * vy_ft
            dF_eta = @_fma D[ay, m] * (ju_eta_m * f_arr[ax, m, ix, iy]) + dF_eta
        end
        rhs[ax, ay, ix, iy] = -inv_J[ax, ay, ix, iy] * (dF_xi + dF_eta)
    end
    return nothing
end

function curvilinear_spatial_advection_rhs_2d!(
        rhs::AbstractArray{FT, 4},
        f_arr::AbstractArray{FT, 4},
        vx::Real,
        vy::Real,
        metrics::CurvilinearMetric2D{FT},
        basis::GLLBasis{P, FT}
    ) where {P, FT}
    Nx, Ny = metrics.Nx, metrics.Ny
    ja_xi1 = metrics.Ja_xi_1
    ja_xi2 = metrics.Ja_xi_2
    ja_eta1 = metrics.Ja_eta_1
    ja_eta2 = metrics.Ja_eta_2
    inv_J = metrics.inv_J
    vx_ft = FT(vx)
    vy_ft = FT(vy)
    n_cells = Nx * Ny
    if rhs isa Array && f_arr isa Array
        @_cpu_batch for c in 1:n_cells
            _curv_spatial_cell_2d!(c, rhs, f_arr, vx_ft, vy_ft, ja_xi1, ja_xi2, ja_eta1, ja_eta2, inv_J, basis, Nx)
        end
    else
        for c in 1:n_cells
            _curv_spatial_cell_2d!(c, rhs, f_arr, vx_ft, vy_ft, ja_xi1, ja_xi2, ja_eta1, ja_eta2, inv_J, basis, Nx)
        end
    end
    return rhs
end

"""
    curvilinear_spatial_advection_rhs_2d!(rhs, f_arr, block_coords, metrics, basis, grid, n_active)

Compute spatial streaming RHS on 5D/6D phase space arrays `rhs` and `f_arr` of shape `(4, 4, 4, 4, 4, max_blocks)`
over active blocks `1:n_active`.
"""
@inline function _curv_spatial_block_2d!(
        b::Int,
        rhs::AbstractArray{FT, 6},
        f_arr::AbstractArray{FT, 6},
        block_coords::AbstractMatrix{<:Integer},
        ja_xi1::AbstractArray{FT, 4},
        ja_xi2::AbstractArray{FT, 4},
        ja_eta1::AbstractArray{FT, 4},
        ja_eta2::AbstractArray{FT, 4},
        inv_J::AbstractArray{FT, 4},
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT}
    ) where {P, FT}
    D = basis.D
    ξ = basis.ξ
    half = FT(0.5)
    @inbounds begin
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        ivx = Int(block_coords[3, b])
        ivy = Int(block_coords[4, b])

        for δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)

            for ay in 1:P, ax in 1:P
                dF_xi = zero(FT)
                dF_eta = zero(FT)
                for m in 1:P
                    ju_xi_m = @_fma ja_xi1[m, ay, ix, iy] * vx + ja_xi2[m, ay, ix, iy] * vy
                    dF_xi = @_fma D[ax, m] * (ju_xi_m * f_arr[β, γ, δ, m, ay, b]) + dF_xi
                    ju_eta_m = @_fma ja_eta1[ax, m, ix, iy] * vx + ja_eta2[ax, m, ix, iy] * vy
                    dF_eta = @_fma D[ay, m] * (ju_eta_m * f_arr[β, γ, δ, ax, m, b]) + dF_eta
                end
                rhs[β, γ, δ, ax, ay, b] = -inv_J[ax, ay, ix, iy] * (dF_xi + dF_eta)
            end
        end
    end
    return nothing
end

function curvilinear_spatial_advection_rhs_2d!(
        rhs::AbstractArray{FT, 6},
        f_arr::AbstractArray{FT, 6},
        block_coords::AbstractMatrix{<:Integer},
        metrics::CurvilinearMetric2D{FT},
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT},
        n_active::Integer
    ) where {P, FT}
    n_act = Int(n_active)
    ja_xi1 = metrics.Ja_xi_1
    ja_xi2 = metrics.Ja_xi_2
    ja_eta1 = metrics.Ja_eta_1
    ja_eta2 = metrics.Ja_eta_2
    inv_J = metrics.inv_J
    if rhs isa Array && f_arr isa Array
        @_cpu_batch for b in 1:n_act
            _curv_spatial_block_2d!(b, rhs, f_arr, block_coords, ja_xi1, ja_xi2, ja_eta1, ja_eta2, inv_J, basis, grid)
        end
    else
        for b in 1:n_act
            _curv_spatial_block_2d!(b, rhs, f_arr, block_coords, ja_xi1, ja_xi2, ja_eta1, ja_eta2, inv_J, basis, grid)
        end
    end
    _curv_zero_tail_6d!(rhs, n_act)
    return rhs
end

"""
    curvilinear_spatial_advection_rhs_2d!(pool, metrics, basis, grid, n_active)
    curvilinear_spatial_advection_rhs_2d!(pool, metrics, basis, grid, mgr)

Compute spatial streaming RHS on `pool.rhs` from `pool.f` for active blocks.
"""
function curvilinear_spatial_advection_rhs_2d!(
        pool::PhaseSpacePool2D3V{<:AbstractArray{FT, 6}},
        metrics::CurvilinearMetric2D{FT},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        n_active::Integer
    ) where {FT}
    return curvilinear_spatial_advection_rhs_2d!(pool.rhs, pool.f, pool.block_coords, metrics, basis, grid, n_active)
end

function curvilinear_spatial_advection_rhs_2d!(
        pool::PhaseSpacePool2D3V{<:AbstractArray{FT, 6}},
        metrics::CurvilinearMetric2D{FT},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        mgr::BlockManager
    ) where {FT}
    return curvilinear_spatial_advection_rhs_2d!(pool, metrics, basis, grid, mgr.n_active)
end

"""
    curvilinear_vlasov_x_advection_2d!(rhs::AbstractArray{FT, 4}, f_arr::AbstractArray{FT, 4},
                                       vx::Real, vy::Real, metrics::CurvilinearMetric2D{FT},
                                       basis::GLLBasis; periodic::NTuple{2, Bool} = (true, true)) where FT

Evaluate the full 2D curvilinear spatial advection RHS (volume divergence + inter-element
upwind SAT surface fluxes) for a 4D spatial slice `f_arr[ax, ay, ix, iy]` at velocity `(vx, vy)`:
- Preserves uniform free-stream states `f ≡ C` to machine precision (`< 1e-14`) under the
  discrete Geometric Conservation Law (GCL).
- Conserves total Jacobian-weighted mass `∑ w_ax w_ay J f` to machine precision on periodic domains.
- Propagates advected waves across curvilinear element interfaces via upwind numerical fluxes.
"""
@inline function _curv_vlasov_cell_2d!(
        c::Int,
        rhs::AbstractArray{FT, 4},
        f_arr::AbstractArray{FT, 4},
        vx_ft::FT,
        vy_ft::FT,
        ja_xi1::AbstractArray{FT, 4},
        ja_xi2::AbstractArray{FT, 4},
        ja_eta1::AbstractArray{FT, 4},
        ja_eta2::AbstractArray{FT, 4},
        inv_J::AbstractArray{FT, 4},
        Nx::Int,
        Ny::Int,
        basis::GLLBasis{P, FT},
        periodic_x::Bool,
        periodic_y::Bool
    ) where {P, FT}
    D = basis.D
    w = basis.w
    ix = (c - 1) % Nx + 1
    iy = (c - 1) ÷ Nx + 1
    half = FT(0.5)
    inv_w1 = one(FT) / FT(w[1])
    inv_wP = one(FT) / FT(w[P])

    @inbounds begin
        # 1. Volume divergence in conservative contravariant form
        for ay in 1:P, ax in 1:P
            dF_xi = zero(FT)
            dF_eta = zero(FT)
            for m in 1:P
                ju_xi_m = @_fma ja_xi1[m, ay, ix, iy] * vx_ft + ja_xi2[m, ay, ix, iy] * vy_ft
                dF_xi = @_fma FT(D[ax, m]) * (ju_xi_m * f_arr[m, ay, ix, iy]) + dF_xi
                ju_eta_m = @_fma ja_eta1[ax, m, ix, iy] * vx_ft + ja_eta2[ax, m, ix, iy] * vy_ft
                dF_eta = @_fma FT(D[ay, m]) * (ju_eta_m * f_arr[ax, m, ix, iy]) + dF_eta
            end
            rhs[ax, ay, ix, iy] = -inv_J[ax, ay, ix, iy] * (dF_xi + dF_eta)
        end

        # 2. Inter-element upwind SAT surface penalties along xi (ax = 1 and ax = P)
        ix_L = ix > 1 ? ix - 1 : (periodic_x ? Nx : 0)
        ix_R = ix < Nx ? ix + 1 : (periodic_x ? 1 : 0)

        for ay in 1:P
            if ix_L > 0
                ju_xi_L = @_fma ja_xi1[1, ay, ix, iy] * vx_ft + ja_xi2[1, ay, ix, iy] * vy_ft
                f_minus = f_arr[P, ay, ix_L, iy]
                f_plus = f_arr[1, ay, ix, iy]
                f_int = ju_xi_L * f_plus
                f_star = half * ju_xi_L * (f_minus + f_plus) + half * abs(ju_xi_L) * (f_minus - f_plus)
                rhs[1, ay, ix, iy] = @_fma inv_J[1, ay, ix, iy] * (f_star - f_int) * inv_w1 + rhs[1, ay, ix, iy]
            end

            if ix_R > 0
                ju_xi_R = @_fma ja_xi1[P, ay, ix, iy] * vx_ft + ja_xi2[P, ay, ix, iy] * vy_ft
                f_minus = f_arr[P, ay, ix, iy]
                f_plus = f_arr[1, ay, ix_R, iy]
                f_int = ju_xi_R * f_minus
                f_star = half * ju_xi_R * (f_minus + f_plus) + half * abs(ju_xi_R) * (f_minus - f_plus)
                rhs[P, ay, ix, iy] -= inv_J[P, ay, ix, iy] * (f_star - f_int) * inv_wP
            end
        end

        # 3. Inter-element upwind SAT surface penalties along eta (ay = 1 and ay = P)
        iy_D = iy > 1 ? iy - 1 : (periodic_y ? Ny : 0)
        iy_U = iy < Ny ? iy + 1 : (periodic_y ? 1 : 0)

        for ax in 1:P
            if iy_D > 0
                ju_eta_D = @_fma ja_eta1[ax, 1, ix, iy] * vx_ft + ja_eta2[ax, 1, ix, iy] * vy_ft
                f_minus = f_arr[ax, P, ix, iy_D]
                f_plus = f_arr[ax, 1, ix, iy]
                f_int = ju_eta_D * f_plus
                f_star = half * ju_eta_D * (f_minus + f_plus) + half * abs(ju_eta_D) * (f_minus - f_plus)
                rhs[ax, 1, ix, iy] = @_fma inv_J[ax, 1, ix, iy] * (f_star - f_int) * inv_w1 + rhs[ax, 1, ix, iy]
            end

            if iy_U > 0
                ju_eta_U = @_fma ja_eta1[ax, P, ix, iy] * vx_ft + ja_eta2[ax, P, ix, iy] * vy_ft
                f_minus = f_arr[ax, P, ix, iy]
                f_plus = f_arr[ax, 1, ix, iy_U]
                f_int = ju_eta_U * f_minus
                f_star = half * ju_eta_U * (f_minus + f_plus) + half * abs(ju_eta_U) * (f_minus - f_plus)
                rhs[ax, P, ix, iy] -= inv_J[ax, P, ix, iy] * (f_star - f_int) * inv_wP
            end
        end
    end
    return nothing
end

function curvilinear_vlasov_x_advection_2d!(
        rhs::AbstractArray{FT, 4},
        f_arr::AbstractArray{FT, 4},
        vx::Real,
        vy::Real,
        metrics::CurvilinearMetric2D{FT},
        basis::GLLBasis{P, FT};
        periodic::NTuple{2, Bool} = (true, true)
    ) where {P, FT}
    vx_ft = FT(vx)
    vy_ft = FT(vy)
    Nx, Ny = metrics.Nx, metrics.Ny
    ja_xi1 = metrics.Ja_xi_1
    ja_xi2 = metrics.Ja_xi_2
    ja_eta1 = metrics.Ja_eta_1
    ja_eta2 = metrics.Ja_eta_2
    inv_J = metrics.inv_J
    n_cells = Nx * Ny
    px = periodic[1]
    py = periodic[2]
    if rhs isa Array && f_arr isa Array
        @_cpu_batch for c in 1:n_cells
            _curv_vlasov_cell_2d!(c, rhs, f_arr, vx_ft, vy_ft, ja_xi1, ja_xi2, ja_eta1, ja_eta2, inv_J, Nx, Ny, basis, px, py)
        end
    else
        for c in 1:n_cells
            _curv_vlasov_cell_2d!(c, rhs, f_arr, vx_ft, vy_ft, ja_xi1, ja_xi2, ja_eta1, ja_eta2, inv_J, Nx, Ny, basis, px, py)
        end
    end
    return rhs
end

"""
    curvilinear_vlasov_x_advection_2d!(rhs::AbstractArray{FT, 6}, f_arr::AbstractArray{FT, 6},
                                       block_coords::AbstractMatrix{<:Integer},
                                       neighbors::AbstractMatrix{<:Integer},
                                       metrics::CurvilinearMetric2D{FT},
                                       basis::GLLBasis, grid::PhaseGrid2D3V{FT},
                                       n_active::Integer) where FT

Evaluate the coupled 2D3V curvilinear spatial advection RHS (volume divergence +
inter-element upwind SAT surface fluxes using `neighbors[1:4, b]` for `+x, -x, +y, -y`)
over active velocity blocks `1:n_active`.
"""
@inline function _curv_vlasov_block_2d!(
        b::Int,
        rhs::AbstractArray{FT, 6},
        f_arr::AbstractArray{FT, 6},
        block_coords::AbstractMatrix{<:Integer},
        neighbors::AbstractMatrix{<:Integer},
        ja_xi1::AbstractArray{FT, 4},
        ja_xi2::AbstractArray{FT, 4},
        ja_eta1::AbstractArray{FT, 4},
        ja_eta2::AbstractArray{FT, 4},
        inv_J::AbstractArray{FT, 4},
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT}
    ) where {P, FT}
    D = basis.D
    w = basis.w
    ξ = basis.ξ
    half = FT(0.5)
    inv_w1 = one(FT) / FT(w[1])
    inv_wP = one(FT) / FT(w[P])

    @inbounds begin
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        ivx = Int(block_coords[3, b])
        ivy = Int(block_coords[4, b])

        # Grids2D stores +x in row 1, -x in row 2, +y in row 3, -y in row 4
        nb_xR = Int(neighbors[1, b])
        nb_xL = Int(neighbors[2, b])
        nb_yU = Int(neighbors[3, b])
        nb_yD = Int(neighbors[4, b])

        for δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * half)
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * half)

            for ay in 1:P, ax in 1:P
                dF_xi = zero(FT)
                dF_eta = zero(FT)
                for m in 1:P
                    ju_xi_m = @_fma ja_xi1[m, ay, ix, iy] * vx + ja_xi2[m, ay, ix, iy] * vy
                    dF_xi = @_fma FT(D[ax, m]) * (ju_xi_m * f_arr[β, γ, δ, m, ay, b]) + dF_xi
                    ju_eta_m = @_fma ja_eta1[ax, m, ix, iy] * vx + ja_eta2[ax, m, ix, iy] * vy
                    dF_eta = @_fma FT(D[ay, m]) * (ju_eta_m * f_arr[β, γ, δ, ax, m, b]) + dF_eta
                end
                rhs[β, γ, δ, ax, ay, b] = -inv_J[ax, ay, ix, iy] * (dF_xi + dF_eta)
            end

            # Inter-element xi faces
            for ay in 1:P
                if nb_xL > 0
                    ju_xi_L = @_fma ja_xi1[1, ay, ix, iy] * vx + ja_xi2[1, ay, ix, iy] * vy
                    f_minus = f_arr[β, γ, δ, P, ay, nb_xL]
                    f_plus = f_arr[β, γ, δ, 1, ay, b]
                    f_int = ju_xi_L * f_plus
                    f_star = half * ju_xi_L * (f_minus + f_plus) + half * abs(ju_xi_L) * (f_minus - f_plus)
                    rhs[β, γ, δ, 1, ay, b] = @_fma inv_J[1, ay, ix, iy] * (f_star - f_int) * inv_w1 + rhs[β, γ, δ, 1, ay, b]
                end

                if nb_xR > 0
                    ju_xi_R = @_fma ja_xi1[P, ay, ix, iy] * vx + ja_xi2[P, ay, ix, iy] * vy
                    f_minus = f_arr[β, γ, δ, P, ay, b]
                    f_plus = f_arr[β, γ, δ, 1, ay, nb_xR]
                    f_int = ju_xi_R * f_minus
                    f_star = half * ju_xi_R * (f_minus + f_plus) + half * abs(ju_xi_R) * (f_minus - f_plus)
                    rhs[β, γ, δ, P, ay, b] -= inv_J[P, ay, ix, iy] * (f_star - f_int) * inv_wP
                end
            end

            # Inter-element eta faces
            for ax in 1:P
                if nb_yD > 0
                    ju_eta_D = @_fma ja_eta1[ax, 1, ix, iy] * vx + ja_eta2[ax, 1, ix, iy] * vy
                    f_minus = f_arr[β, γ, δ, ax, P, nb_yD]
                    f_plus = f_arr[β, γ, δ, ax, 1, b]
                    f_int = ju_eta_D * f_plus
                    f_star = half * ju_eta_D * (f_minus + f_plus) + half * abs(ju_eta_D) * (f_minus - f_plus)
                    rhs[β, γ, δ, ax, 1, b] = @_fma inv_J[ax, 1, ix, iy] * (f_star - f_int) * inv_w1 + rhs[β, γ, δ, ax, 1, b]
                end

                if nb_yU > 0
                    ju_eta_U = @_fma ja_eta1[ax, P, ix, iy] * vx + ja_eta2[ax, P, ix, iy] * vy
                    f_minus = f_arr[β, γ, δ, ax, P, b]
                    f_plus = f_arr[β, γ, δ, ax, 1, nb_yU]
                    f_int = ju_eta_U * f_minus
                    f_star = half * ju_eta_U * (f_minus + f_plus) + half * abs(ju_eta_U) * (f_minus - f_plus)
                    rhs[β, γ, δ, ax, P, b] -= inv_J[ax, P, ix, iy] * (f_star - f_int) * inv_wP
                end
            end
        end
    end
    return nothing
end

function curvilinear_vlasov_x_advection_2d!(
        rhs::AbstractArray{FT, 6},
        f_arr::AbstractArray{FT, 6},
        block_coords::AbstractMatrix{<:Integer},
        neighbors::AbstractMatrix{<:Integer},
        metrics::CurvilinearMetric2D{FT},
        basis::GLLBasis{P, FT},
        grid::PhaseGrid2D3V{FT},
        n_active::Integer
    ) where {P, FT}
    n_act = Int(n_active)
    ja_xi1 = metrics.Ja_xi_1
    ja_xi2 = metrics.Ja_xi_2
    ja_eta1 = metrics.Ja_eta_1
    ja_eta2 = metrics.Ja_eta_2
    inv_J = metrics.inv_J
    if rhs isa Array && f_arr isa Array
        @_cpu_batch for b in 1:n_act
            _curv_vlasov_block_2d!(b, rhs, f_arr, block_coords, neighbors, ja_xi1, ja_xi2, ja_eta1, ja_eta2, inv_J, basis, grid)
        end
    else
        for b in 1:n_act
            _curv_vlasov_block_2d!(b, rhs, f_arr, block_coords, neighbors, ja_xi1, ja_xi2, ja_eta1, ja_eta2, inv_J, basis, grid)
        end
    end
    _curv_zero_tail_6d!(rhs, n_act)
    return rhs
end

function curvilinear_vlasov_x_advection_2d!(
        pool::PhaseSpacePool2D3V{<:AbstractArray{FT, 6}},
        metrics::CurvilinearMetric2D{FT},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        n_active::Integer
    ) where {FT}
    return curvilinear_vlasov_x_advection_2d!(
        pool.rhs, pool.f, pool.block_coords, pool.neighbors, metrics, basis, grid, n_active
    )
end

function curvilinear_vlasov_x_advection_2d!(
        pool::PhaseSpacePool2D3V{<:AbstractArray{FT, 6}},
        metrics::CurvilinearMetric2D{FT},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        mgr::BlockManager
    ) where {FT}
    return curvilinear_vlasov_x_advection_2d!(pool, metrics, basis, grid, mgr.n_active)
end

"""
    verify_freestream_curvilinear_2d(metrics, basis, grid)

Verify that spatial streaming on an arbitrary curvilinear mesh produces strictly zero residual (< 1e-14)
for a uniform distribution f ≡ const, proving exact numerical free-stream preservation under GCL.
"""
function verify_freestream_curvilinear_2d(
        metrics::CurvilinearMetric2D{FT},
        basis::GLLBasis{P, FT},
        vx::Real,
        vy::Real
    ) where {P, FT}
    Nx, Ny = metrics.Nx, metrics.Ny
    D = basis.D
    vx_ft = FT(vx)
    vy_ft = FT(vy)

    max_leak = zero(FT)

    @inbounds for iy in 1:Ny, ix in 1:Nx
        for ay in 1:P, ax in 1:P
            d_Fxi = zero(FT)
            d_Feta = zero(FT)
            for m in 1:P
                d_Fxi += D[ax, m] * (metrics.Ja_xi_1[m, ay, ix, iy] * vx_ft + metrics.Ja_xi_2[m, ay, ix, iy] * vy_ft)
                d_Feta += D[ay, m] * (metrics.Ja_eta_1[ax, m, ix, iy] * vx_ft + metrics.Ja_eta_2[ax, m, ix, iy] * vy_ft)
            end
            leak = abs(d_Fxi + d_Feta)
            max_leak = max(max_leak, leak)
        end
    end
    return max_leak
end

end # module Curvilinear
