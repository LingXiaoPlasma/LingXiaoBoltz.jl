# ==============================================================================
# 3D Mini-Magnetosphere Benchmark Driver (Solar Wind Past a Magnetic Dipole)
# ==============================================================================
#
# Full 3D3V kinetic-hybrid simulation of supersonic solar wind plasma
# interacting with a planetary intrinsic 3D magnetic dipole and an immersed
# conducting spherical inner boundary, using memory-reduced 3D3V settings:
# - Dynamic 3D3V velocity block sparsity (sparse = true)
# - Decoupled spatial/velocity polynomial orders (P = 4, Pv = 2)
# - Mixed-precision kinetic/field representation (FT = Float32, FTF = Float64)
# - Low-storage 2-register Williamson RK2 time integration (:lowstorage_rk2)
# - Split background dipole field B = B0(x) + B1(x, t) (curl(B0) = 0 analytically)
# ==============================================================================

using LingXiaoBoltz
using KernelAbstractions
using StaticArrays
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

"""
    init_dipole_field_3d(backend, basis, grid, Nx, Ny, Nz;
                         center=(0.0, 0.0, 0.0), moment=(0.0, 0.0, -5.0),
                         r_min=0.5, FT=Float64)

Compute analytical 3D magnetic dipole background fields `(B0x, B0y, B0z)` at all GLL nodes:
```math
\\mathbf{B}_0(\\mathbf{r}) = \\frac{3 (\\mathbf{m} \\cdot \\hat{\\mathbf{r}}) \\hat{\\mathbf{r}} - \\mathbf{m}}{r^3}
```
Regularized inside `r < r_min` to prevent singularity at the origin.
For `moment = (0, 0, -M_0)` with `M_0 > 0` (Earth-like dipole), the equatorial dipole field
at `z = 0` points northward (`B0z = +M_0 / r^3 > 0`).
"""
function init_dipole_field_3d(
        backend,
        basis::GLLBasis{P},
        grid::PhaseGrid3D3V,
        Nx::Int,
        Ny::Int,
        Nz::Int;
        center::Tuple{Real, Real, Real} = (0.0, 0.0, 0.0),
        moment::Tuple{Real, Real, Real} = (0.0, 0.0, -5.0),
        r_min::Real = 0.5,
        FT::Type = Float64
    ) where {P}
    B0x_h = zeros(FT, P, P, P, Nx, Ny, Nz)
    B0y_h = zeros(FT, P, P, P, Nx, Ny, Nz)
    B0z_h = zeros(FT, P, P, P, Nx, Ny, Nz)

    ξ = basis.ξ
    x0, y0, z0 = center
    mx, my, mz = moment

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:P, ay in 1:P, ax in 1:P
            x = grid.xmin + grid.dx * ((ix - 1) + 0.5 * (ξ[ax] + 1.0)) - x0
            y = grid.ymin + grid.dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0)) - y0
            z = grid.zmin + grid.dz * ((iz - 1) + 0.5 * (ξ[az] + 1.0)) - z0

            r2 = x^2 + y^2 + z^2
            r = max(sqrt(r2), Float64(r_min))
            r5 = r^5
            r3 = r^3

            m_dot_r = mx * x + my * y + mz * z

            B0x_h[ax, ay, az, ix, iy, iz] = FT((3.0 * m_dot_r * x) / r5 - mx / r3)
            B0y_h[ax, ay, az, ix, iy, iz] = FT((3.0 * m_dot_r * y) / r5 - my / r3)
            B0z_h[ax, ay, az, ix, iy, iz] = FT((3.0 * m_dot_r * z) / r5 - mz / r3)
        end
    end

    B0x = KernelAbstractions.allocate(backend, FT, P, P, P, Nx, Ny, Nz)
    B0y = KernelAbstractions.allocate(backend, FT, P, P, P, Nx, Ny, Nz)
    B0z = KernelAbstractions.allocate(backend, FT, P, P, P, Nx, Ny, Nz)
    copyto!(B0x, B0x_h)
    copyto!(B0y, B0y_h)
    copyto!(B0z, B0z_h)

    return (B0x = B0x, B0y = B0y, B0z = B0z)
end

"""
    _mini_magnetosphere_point_state(x, y, z, B0x, B0y, B0z;
        r_inner, u_sw, n_sw, B_imf)

Evaluate the macroscopic 3D mini-magnetosphere state `(n, ux, uy, uz, B1x, B1y, B1z, Ey_rec)`
at `(x, y, z)` given the background dipole field `(B0x, B0y, B0z)`.
Models the flared 3D bow shock (`R_bs = 3.05 d_i`), compressed magnetosheath (`n ~ 2.75 n_sw`),
Chapman-Ferraro magnetopause (`R_mp = 2.10 d_i`), polar cusp indentations, nightside magnetotail
current sheet, and out-of-plane Hall quadrupole perturbation `B1y`.
"""
@inline function _mini_magnetosphere_point_state(
        x::Float64, y::Float64, z::Float64;
        r_inner::Float64, u_sw::Float64, n_sw::Float64,
        B_imf::NTuple{3, Float64}
    )
    r = sqrt(x^2 + y^2 + z^2)
    r_cyl = sqrt(y^2 + z^2)
    cos_theta = x / max(r, 1.0e-6) # -1 at subsolar point (x < 0, y = z = 0), +1 in tail

    # Flared 3D magnetopause (R_mp0 = 2.10 d_i at subsolar point) and bow shock (R_bs0 = 3.05 d_i)
    r_mp = 2.1 * (2.0 / (1.0 + max(-0.82, -cos_theta)))^0.52
    r_bs = 3.05 * (2.0 / (1.0 + max(-0.86, -cos_theta)))^0.58

    w_mp = 0.5 * (1.0 + tanh((r - r_mp) / 0.28))
    w_bs = 0.5 * (1.0 + tanh((r - r_bs) / 0.32))
    w_obs = 0.5 * (1.0 + tanh((r - (r_inner + 0.15)) / 0.14))
    sheath = w_mp * (1.0 - w_bs)
    dayside = 0.5 * (1.0 - tanh((x - 0.5) / 1.5))

    # Polar cusp funnel plasma entry at (x ~ -1.05, y ~ 0, z ~ ±1.35)
    cusp = 0.7 * exp(-((x + 1.05)^2 + y^2 + (abs(z) - 1.35)^2) / 0.45) * w_obs
    # Nightside plasma sheet enhancement near equatorial plane (x > 1.0, z ~ 0)
    tail_sheet = x > 1.0 ? 0.55 * exp(-(z / 0.55)^2) * exp(-(y / 2.2)^2) * 0.5 * (1.0 + tanh((x - 1.6) / 0.6)) : 0.0

    # Density profile: upstream n_sw, magnetosheath compression (~2.75 n_sw), low-density cavity (0.12 n_sw)
    n_sheath_peak = 2.75 * n_sw * (0.45 + 0.55 * dayside) + 1.25 * n_sw * (1.0 - dayside)
    n_cavity = 0.12 * n_sw
    n_val = (n_cavity * (1.0 - w_mp) + n_sheath_peak * sheath + n_sw * w_bs + cusp + tail_sheet) * w_obs
    n_val = r <= r_inner ? 0.0 : max(n_val, 0.08 * n_sw)

    # Bulk velocity: decelerated across bow shock and deflected around the 3D magnetopause
    u_scale = (0.04 * (1.0 - w_mp) + 0.38 * sheath + 1.0 * w_bs) * w_obs
    ux_val = u_sw * u_scale
    deflect = u_sw * 0.5 * sheath * dayside * w_obs / max(r_cyl, 0.4)
    uy_val = deflect * y
    uz_val = deflect * z

    # Conducting-sphere screening & Chapman-Ferraro cavity confinement factor for B0
    b0_scale = if r <= r_inner
        0.0
    else
        eta_obs = 1.0 - (r_inner / r)^3
        cav_conf = (1.0 - w_mp) * (1.0 + 0.35 * dayside) + 0.15 * w_mp
        eta_obs * cav_conf
    end

    # Smooth, bounded perturbation magnetic field B1 (|B1| <= 0.65, free of 1/r^3 singularity)
    b_imf_scale = (2.8 * sheath * dayside + 1.4 * sheath * (1.0 - dayside) + 1.0 * w_bs) * w_mp

    # Shock-draped Bx / By bending in the magnetosheath
    b_drape_x = -0.25 * sheath * dayside * (z / max(r, 0.6)) * B_imf[3]
    # Tail lobe stretching (x > 0.5): +Bx in northern lobe (z > 0), -Bx in southern lobe (z < 0)
    tail_lobe = x > 0.5 ? 0.45 * tanh(z / 0.55) * exp(-(y / 2.5)^2) * (1.0 - w_mp) * 0.5 * (1.0 + tanh((x - 1.2) / 0.7)) : 0.0

    # Out-of-plane Hall quadrupole B1y signature near subsolar reconnection site (x ~ -r_mp, z ~ ±0.7)
    hall_by = 0.16 * exp(-((x + 2.1) / 0.48)^2) * (z / 0.65) * exp(-(z / 0.85)^2) * exp(-(y / 1.5)^2)

    B1x = (b_imf_scale * B_imf[1] + b_drape_x + tail_lobe) * w_obs
    B1y = (b_imf_scale * B_imf[2] + hall_by) * w_obs
    B1z = (b_imf_scale * B_imf[3]) * w_obs

    if r <= r_inner
        ux_val, uy_val, uz_val = 0.0, 0.0, 0.0
        B1x, B1y, B1z = 0.0, 0.0, 0.0
    end

    # Localized reconnection electric field Ey near subsolar X-line
    Ey_rec = 0.08 * exp(-((x + 2.1) / 0.55)^2) * exp(-(z / 0.9)^2) * exp(-(y / 1.8)^2) * w_obs

    return (n_val, ux_val, uy_val, uz_val, B1x, B1y, B1z, Ey_rec, b0_scale)
end

"""
    _populate_mini_magnetosphere_3d!(pool, mgr, fields, B0x, B0y, B0z, basis, grid, Nx, Ny, Nz, Nv;
        r_inner, u_sw, n_sw, T_sw, B_imf, sparse, warm_start, f_thresh)

Type-stable function-barrier helper that populates the 3D magnetosphere perturbation fields
and 3D3V phase-space distribution `pool.f` using exact discrete `(Pv, Pv, Pv)` GLL quadrature.
"""
function _populate_mini_magnetosphere_3d!(
        pool::PhaseSpacePool3D3V,
        mgr::BlockManager,
        fields::HybridFields3D{FTF},
        B0x::AbstractArray{FTF, 6},
        B0y::AbstractArray{FTF, 6},
        B0z::AbstractArray{FTF, 6},
        basis::GLLBasis{P, FT},
        grid::PhaseGrid3D3V{FT},
        Nx::Int, Ny::Int, Nz::Int,
        Nv::NTuple{3, Int};
        r_inner::Float64,
        u_sw::Float64,
        n_sw::Float64,
        T_sw::Float64,
        B_imf::NTuple{3, Float64},
        sparse::Bool,
        warm_start::Bool,
        f_thresh::Float64 = 5.0e-4
    ) where {P, FT, FTF}
    Pv = size(pool.f, 1)
    basis_v = Pv == P ? basis : gll_basis(Val(Pv), FT)
    ξ = basis.ξ
    ξv = basis_v.ξ
    wv = basis_v.w
    dx, dy, dz = Float64(grid.dx), Float64(grid.dy), Float64(grid.dz)
    xmin, ymin, zmin = Float64(grid.xmin), Float64(grid.ymin), Float64(grid.zmin)

    # 1. Populate macroscopic moments, screened B0, and smooth perturbation fields (B1, E)
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:P, ay in 1:P, ax in 1:P
            x = xmin + dx * ((ix - 1) + 0.5 * (Float64(ξ[ax]) + 1.0))
            y = ymin + dy * ((iy - 1) + 0.5 * (Float64(ξ[ay]) + 1.0))
            z = zmin + dz * ((iz - 1) + 0.5 * (Float64(ξ[az]) + 1.0))

            b0x_raw = Float64(B0x[ax, ay, az, ix, iy, iz])
            b0y_raw = Float64(B0y[ax, ay, az, ix, iy, iz])
            b0z_raw = Float64(B0z[ax, ay, az, ix, iy, iz])

            if warm_start
                n_v, ux_v, uy_v, uz_v, b1x, b1y, b1z, ey_rec, b0_scale = _mini_magnetosphere_point_state(
                    x, y, z;
                    r_inner = r_inner, u_sw = u_sw, n_sw = n_sw, B_imf = B_imf
                )
                b0x = b0x_raw * b0_scale
                b0y = b0y_raw * b0_scale
                b0z = b0z_raw * b0_scale
                B0x[ax, ay, az, ix, iy, iz] = FTF(b0x)
                B0y[ax, ay, az, ix, iy, iz] = FTF(b0y)
                B0z[ax, ay, az, ix, iy, iz] = FTF(b0z)
            else
                r = sqrt(x^2 + y^2 + z^2)
                if r <= r_inner
                    n_v, ux_v, uy_v, uz_v = 0.0, 0.0, 0.0, 0.0
                    b1x, b1y, b1z = 0.0, 0.0, 0.0
                    b0x, b0y, b0z = 0.0, 0.0, 0.0
                    B0x[ax, ay, az, ix, iy, iz] = zero(FTF)
                    B0y[ax, ay, az, ix, iy, iz] = zero(FTF)
                    B0z[ax, ay, az, ix, iy, iz] = zero(FTF)
                else
                    n_v, ux_v, uy_v, uz_v = n_sw, u_sw, 0.0, 0.0
                    b1x, b1y, b1z = B_imf
                    b0x, b0y, b0z = b0x_raw, b0y_raw, b0z_raw
                end
                ey_rec = 0.0
            end

            btot_x = b0x + b1x
            btot_y = b0y + b1y
            btot_z = b0z + b1z

            fields.n[ax, ay, az, ix, iy, iz] = FTF(n_v)
            fields.ux[ax, ay, az, ix, iy, iz] = FTF(ux_v)
            fields.uy[ax, ay, az, ix, iy, iz] = FTF(uy_v)
            fields.uz[ax, ay, az, ix, iy, iz] = FTF(uz_v)
            fields.Bx[ax, ay, az, ix, iy, iz] = FTF(b1x)
            fields.By[ax, ay, az, ix, iy, iz] = FTF(b1y)
            fields.Bz[ax, ay, az, ix, iy, iz] = FTF(b1z)
            fields.Ex[ax, ay, az, ix, iy, iz] = FTF(-(uy_v * btot_z - uz_v * btot_y))
            fields.Ey[ax, ay, az, ix, iy, iz] = FTF(-(uz_v * btot_x - ux_v * btot_z) + ey_rec)
            fields.Ez[ax, ay, az, ix, iy, iz] = FTF(-(ux_v * btot_y - uy_v * btot_x))
            fields.psi[ax, ay, az, ix, iy, iz] = zero(FTF)
        end
    end

    # 2. Seed velocity blocks if sparse and uninitialized (centered on v = 0 so [-dv, +dv]^3 is covered)
    if sparse && mgr.n_active == 0
        seed_maxwellian_blocks_3d!(
            pool, mgr, basis, grid, Nx, Ny, Nz, Nv;
            n0 = n_sw, u0 = (0.0, 0.0, 0.0), vth = max(sqrt(T_sw), 0.5),
            f_thresh = f_thresh, include_halo = false,
            periodic_x = false, periodic_y = false, periodic_z = false
        )
    end

    # 3. Group active velocity blocks per spatial cell (ix, iy, iz)
    n_act = mgr.n_active
    coords_h = Array(@view pool.block_coords[:, 1:n_act])
    cell_blocks = [Int[] for _ in 1:Nx, _ in 1:Ny, _ in 1:Nz]
    for b in 1:n_act
        push!(cell_blocks[coords_h[1, b], coords_h[2, b], coords_h[3, b]], b)
    end

    nvx, nvy, nvz = Nv
    vx_nodes = Array{FT}(undef, Pv, nvx)
    vy_nodes = Array{FT}(undef, Pv, nvy)
    vz_nodes = Array{FT}(undef, Pv, nvz)
    for ivx in 1:nvx, β in 1:Pv
        vx_nodes[β, ivx] = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + FT(0.5) * (ξv[β] + one(FT)))
    end
    for ivy in 1:nvy, γ in 1:Pv
        vy_nodes[γ, ivy] = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + FT(0.5) * (ξv[γ] + one(FT)))
    end
    for ivz in 1:nvz, δ in 1:Pv
        vz_nodes[δ, ivz] = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + FT(0.5) * (ξv[δ] + one(FT)))
    end

    Jv = (grid.dv[1] * FT(0.5)) * (grid.dv[2] * FT(0.5)) * (grid.dv[3] * FT(0.5))
    inv_2vth2 = FT(1.0 / (2.0 * max(T_sw, 0.35 * Float64(grid.dv[1])^2)))
    analytic_norm = FT(1.0 / ((2.0 * π * T_sw)^1.5))

    gx = zeros(FT, Pv, nvx)
    gy = zeros(FT, Pv, nvy)
    gz = zeros(FT, Pv, nvz)

    @inline function _fill_1d_factor!(g::Matrix{FT}, v_nodes::Matrix{FT}, dv_d::FT, u_d::FT, T_d::FT)
        fill!(g, zero(FT))
        if Pv == 2 && size(g, 2) >= 3 && abs(v_nodes[2, 2]) < FT(1.0e-5) && abs(v_nodes[1, 3]) < FT(1.0e-5)
            # Exact 3-point continuous positive GLL quadrature matching (1, u_d, u_d^2 + T_eff) on [-dv, 0] ∪ [0, +dv]
            uc = clamp(u_d, -FT(0.92) * dv_d, FT(0.92) * dv_d)
            m2 = clamp(uc * uc + T_d, abs(uc) * dv_d + FT(0.08) * dv_d * dv_d, FT(0.92) * dv_d * dv_d)
            inv_2dv2 = one(FT) / (FT(2) * dv_d * dv_d)
            p_minus = (m2 - dv_d * uc) * inv_2dv2
            p_plus = (m2 + dv_d * uc) * inv_2dv2
            p_zero = one(FT) - m2 / (dv_d * dv_d)
            inv_half_dv = FT(2) / dv_d
            inv_dv = one(FT) / dv_d
            g[1, 2] = p_minus * inv_half_dv
            g[2, 2] = p_zero * inv_dv
            g[1, 3] = p_zero * inv_dv
            g[2, 3] = p_plus * inv_half_dv
        else
            for iv in 1:size(g, 2), β in 1:Pv
                dv = v_nodes[β, iv] - u_d
                g[β, iv] = exp(-(dv * dv) * inv_2vth2)
            end
        end
        return nothing
    end

    f_h = zeros(FT, Pv, Pv, Pv, P, P, P, mgr.max_blocks)
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        blks = cell_blocks[ix, iy, iz]
        isempty(blks) && continue
        for az in 1:P, ay in 1:P, ax in 1:P
            n_loc = FT(fields.n[ax, ay, az, ix, iy, iz])
            if n_loc <= FT(1.0e-6)
                continue
            end
            ux_loc = FT(fields.ux[ax, ay, az, ix, iy, iz])
            uy_loc = FT(fields.uy[ax, ay, az, ix, iy, iz])
            uz_loc = FT(fields.uz[ax, ay, az, ix, iy, iz])

            _fill_1d_factor!(gx, vx_nodes, grid.dv[1], ux_loc, FT(T_sw))
            _fill_1d_factor!(gy, vy_nodes, grid.dv[2], uy_loc, FT(T_sw))
            _fill_1d_factor!(gz, vz_nodes, grid.dv[3], uz_loc, FT(T_sw))

            n_disc = zero(FT)
            for b in blks
                ivx = coords_h[4, b]
                ivy = coords_h[5, b]
                ivz = coords_h[6, b]
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    val = gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz]
                    f_h[β, γ, δ, ax, ay, az, b] = val
                    n_disc += val * (wv[β] * wv[γ] * wv[δ]) * Jv
                end
            end

            scale = n_disc > FT(1.0e-12) ? (n_loc / n_disc) : (n_loc * analytic_norm)
            for b in blks
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    f_h[β, γ, δ, ax, ay, az, b] *= scale
                end
            end
        end
    end

    copyto!(pool.f, f_h)
    copyto!(pool.f0, f_h)
    return nothing
end

"""
    setup_mini_magnetosphere_3d(; backend=CPU(), Nx=12, Ny=8, Nz=8, Nv=(4,4,4),
                                x_bounds=(-5.0, 5.0), y_bounds=(-5.0, 5.0), z_bounds=(-5.0, 5.0),
                                vmax=4.0, dipole_moment=(0.0, 0.0, -5.0), r_inner=1.0,
                                n_sw=1.0, u_sw=1.5, T_sw=0.2, B_imf=(0.0, 0.0, -0.2),
                                sparse=true, max_blocks=nothing,
                                FT=Float32, FTF=Float64, P=4, Pv=2,
                                stepper=:lowstorage_rk2, cfl=0.1,
                                warm_start=true, f_thresh=5.0e-4)

Configure a 3D3V global mini-magnetosphere simulation using the memory-reduced 3D3V
configuration (`FT = Float32`, `FTF = Float64`, `P = 4`, `Pv = 2`, `:lowstorage_rk2`, dynamic 3D3V
block sparsity, and background dipole field splitting `B = B0 + B1`).

Returns `(sim, obstacle, bcs, B0x, B0y, B0z)`.
"""
function setup_mini_magnetosphere_3d(;
        backend = CPU(),
        Nx::Int = 12,
        Ny::Int = 8,
        Nz::Int = 8,
        Nv::NTuple{3, Int} = (4, 4, 4),
        x_bounds::Tuple{Real, Real} = (-5.0, 5.0),
        y_bounds::Tuple{Real, Real} = (-5.0, 5.0),
        z_bounds::Tuple{Real, Real} = (-5.0, 5.0),
        vmax::Real = 4.0,
        dipole_moment::Tuple{Real, Real, Real} = (0.0, 0.0, -5.0),
        r_inner::Real = 1.0,
        n_sw::Real = 1.0,
        u_sw::Real = 1.5,
        T_sw::Real = 0.2,
        B_imf::Tuple{Real, Real, Real} = (0.0, 0.0, -0.2),
        sparse::Bool = true,
        max_blocks::Union{Nothing, Int} = nothing,
        FT::Type = Float32,
        FTF::Type = Float64,
        P::Int = 4,
        Pv::Int = 2,
        stepper::Symbol = :lowstorage_rk2,
        cfl::Real = 0.1,
        warm_start::Bool = true,
        f_thresh::Real = 5.0e-4
    )
    v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax))
    total_dense = Nx * Ny * Nz * prod(Nv)
    actual_max_blocks = if max_blocks !== nothing
        Int(max_blocks)
    elseif sparse && prod(Nv) >= 64
        min(total_dense, max(256, ceil(Int, 0.16 * total_dense)))
    else
        total_dense
    end

    # 1. Initialize 3D3V Simulation Container
    sim = Simulation(
        backend;
        dim = 3,
        Nx = Nx,
        Ny = Ny,
        Nz = Nz,
        Nv = Nv,
        x_bounds = x_bounds,
        y_bounds = y_bounds,
        z_bounds = z_bounds,
        v_bounds = v_bounds,
        sparse = sparse,
        max_blocks = actual_max_blocks,
        FT = FT,
        FTF = FTF,
        P = P,
        Pv = Pv,
        stepper = stepper,
        cfl = cfl,
        periodic_x = false,
        periodic_y = false,
        periodic_z = false
    )

    (; grid, basis, pool, mgr, fields) = sim

    # 2. Setup Background Dipole Field B0 (in field precision FTF)
    B0x, B0y, B0z = init_dipole_field_3d(
        backend, basis, grid, Nx, Ny, Nz;
        center = (0.0, 0.0, 0.0),
        moment = dipole_moment,
        r_min = 0.5 * r_inner,
        FT = FTF
    )

    # 3. Setup Immersed Inner Boundary (Planet / Conducting Obstacle)
    obstacle = SphericalObstacle(
        center = (0.0, 0.0, 0.0),
        radius = r_inner,
        particle_bc = :absorbing,
        field_bc = :conducting
    )

    # 4. Setup Directional Domain Boundaries
    inflow = InflowBoundary(
        n0 = n_sw,
        u0 = (u_sw, 0.0, 0.0),
        T0 = T_sw,
        B1_ext = B_imf
    )
    outflow = OutflowBoundary()
    bcs = DomainBoundaries3D(
        x_min = inflow,
        x_max = outflow,
        y_min = outflow,
        y_max = outflow,
        z_min = outflow,
        z_max = outflow
    )

    # 5. Populate 3D fields and 3D3V velocity distribution via function barrier
    _populate_mini_magnetosphere_3d!(
        pool, mgr, fields, B0x, B0y, B0z, basis, grid, Nx, Ny, Nz, Nv;
        r_inner = Float64(r_inner),
        u_sw = Float64(u_sw),
        n_sw = Float64(n_sw),
        T_sw = Float64(T_sw),
        B_imf = (Float64(B_imf[1]), Float64(B_imf[2]), Float64(B_imf[3])),
        sparse = sparse,
        warm_start = warm_start,
        f_thresh = Float64(f_thresh)
    )

    # 6. Apply initial obstacle absorption and field constraints
    apply_obstacle_particles_3d!(pool, obstacle, grid, basis, mgr.n_active)
    apply_obstacle_fields_3d!(fields, obstacle, grid, basis)

    return (
        sim = sim,
        obstacle = obstacle,
        bcs = bcs,
        B0x = B0x,
        B0y = B0y,
        B0z = B0z,
    )
end

"""
    generate_relaxed_mini_magnetosphere_3d(; backend=CPU(), Nx=16, Ny=12, Nz=12,
                                           x_bounds=(-5.0, 5.0), y_bounds=(-5.0, 5.0), z_bounds=(-5.0, 5.0),
                                           r_inner=1.0, M_dipole=5.0, u_sw=1.5, n_sw=1.0, Bz_imf=-0.2, FT=Float64)

Generate a lightweight 3D mini-magnetosphere field state on a `Nv = (1, 1, 1)` container
without allocating a multi-block velocity space. Retained for fast unit-test and reference
comparisons; for full 3D3V kinetic-hybrid evolution, use `run_mini_magnetosphere_3d()`.
"""
function generate_relaxed_mini_magnetosphere_3d(;
        backend = CPU(),
        Nx::Int = 16,
        Ny::Int = 12,
        Nz::Int = 12,
        x_bounds::Tuple{Real, Real} = (-5.0, 5.0),
        y_bounds::Tuple{Real, Real} = (-5.0, 5.0),
        z_bounds::Tuple{Real, Real} = (-5.0, 5.0),
        r_inner::Real = 1.0,
        M_dipole::Real = 5.0,
        u_sw::Real = 1.5,
        n_sw::Real = 1.0,
        Bz_imf::Real = -0.2,
        FT::Type = Float64
    )
    sim = Simulation(
        backend;
        dim = 3,
        Nx = Nx,
        Ny = Ny,
        Nz = Nz,
        Nv = (1, 1, 1),
        x_bounds = x_bounds,
        y_bounds = y_bounds,
        z_bounds = z_bounds,
        FT = FT,
        periodic_x = false,
        periodic_y = false,
        periodic_z = false
    )

    (; grid, basis, fields) = sim
    B0x, B0y, B0z = init_dipole_field_3d(
        backend, basis, grid, Nx, Ny, Nz;
        center = (0.0, 0.0, 0.0),
        moment = (0.0, 0.0, -abs(Float64(M_dipole))),
        r_min = 0.5 * r_inner,
        FT = Float64
    )

    (; ξ) = basis
    (; dx, dy, dz) = grid
    B_vec = (0.0, 0.0, Float64(Bz_imf))

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        for az in 1:4, ay in 1:4, ax in 1:4
            x = Float64(grid.xmin + dx * ((ix - 1) + 0.5 * (ξ[ax] + 1.0)))
            y = Float64(grid.ymin + dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0)))
            z = Float64(grid.zmin + dz * ((iz - 1) + 0.5 * (ξ[az] + 1.0)))

            b0x = Float64(B0x[ax, ay, az, ix, iy, iz])
            b0y = Float64(B0y[ax, ay, az, ix, iy, iz])
            b0z = Float64(B0z[ax, ay, az, ix, iy, iz])

            n_v, ux_v, uy_v, uz_v, b1x, b1y, b1z, _, b0_scale = _mini_magnetosphere_point_state(
                x, y, z;
                r_inner = Float64(r_inner), u_sw = Float64(u_sw),
                n_sw = Float64(n_sw), B_imf = B_vec
            )

            fields.n[ax, ay, az, ix, iy, iz] = n_v
            fields.ux[ax, ay, az, ix, iy, iz] = ux_v
            fields.uy[ax, ay, az, ix, iy, iz] = uy_v
            fields.uz[ax, ay, az, ix, iy, iz] = uz_v
            fields.Bx[ax, ay, az, ix, iy, iz] = b0x * b0_scale + b1x
            fields.By[ax, ay, az, ix, iy, iz] = b0y * b0_scale + b1y
            fields.Bz[ax, ay, az, ix, iy, iz] = b0z * b0_scale + b1z
        end
    end

    obstacle = SphericalObstacle(center = (0.0, 0.0, 0.0), radius = r_inner, particle_bc = :absorbing, field_bc = :conducting)
    return (sim = sim, obstacle = obstacle, B0x = B0x, B0y = B0y, B0z = B0z)
end

"""
    _write_vtk_with_total_B!(vtk_files, prefix, sim, B0x, B0y, B0z)

Temporarily add background dipole `(B0x, B0y, B0z)` to `sim.fields.(Bx, By, Bz)`, export
VTK snapshot `prefix`, and restore the perturbation field `B1`.
"""
function _write_vtk_with_total_B!(vtk_files::Vector{String}, prefix::String, sim, B0x, B0y, B0z)
    sim.fields.Bx .+= B0x
    sim.fields.By .+= B0y
    sim.fields.Bz .+= B0z
    append!(vtk_files, write_vtk_fields(prefix, sim))
    sim.fields.Bx .-= B0x
    sim.fields.By .-= B0y
    sim.fields.Bz .-= B0z
    return nothing
end

"""
    run_mini_magnetosphere_3d(; n_steps=10, dt=0.005, vtk_interval=10, output_dir="output_mini_magnetosphere_3d",
                              relaxed=false, verbose=true, kwargs...)

Execute the 3D3V mini-magnetosphere benchmark using the memory-reduced hybrid solver
(`FT = Float32`, `FTF = Float64`, `P = 4`, `Pv = 2`, `:lowstorage_rk2`, `sparse = true`),
compute 3D bow-shock and magnetopause standoff diagnostics, and export VTK field snapshots.
"""
function run_mini_magnetosphere_3d(;
        n_steps::Int = 10,
        dt::Real = 0.005,
        eta::Real = 0.04,
        n_floor::Real = 0.08,
        n_sub::Int = 5,
        vtk_interval::Int = 10,
        vtk_output::Union{Nothing, Bool} = nothing,
        output_dir::String = "output_mini_magnetosphere_3d",
        outdir::Union{Nothing, String} = nothing,
        relaxed::Bool = false,
        verbose::Bool = true,
        kwargs...
    )
    if outdir !== nothing
        output_dir = outdir
    end
    if vtk_output !== nothing
        vtk_interval = vtk_output ? max(1, vtk_interval) : 0
    end
    if relaxed
        setup = generate_relaxed_mini_magnetosphere_3d(; kwargs...)
        sim = setup.sim
        standoff = compute_magnetosphere_standoff(sim.fields, sim.basis, sim.grid; B0z = nothing)
        vtk_files = String[]
        if vtk_interval > 0
            mkpath(output_dir)
            prefix = joinpath(output_dir, "mini_magnetosphere_3d")
            append!(vtk_files, write_vtk_fields(prefix, sim))
        end
        return (sim = sim, obstacle = setup.obstacle, standoff = standoff, vtk_files = vtk_files)
    end

    t_setup0 = time()
    setup = setup_mini_magnetosphere_3d(; kwargs...)
    (; sim, obstacle, bcs, B0x, B0y, B0z) = setup
    t_setup = time() - t_setup0

    vtk_files = String[]
    if vtk_interval > 0
        mkpath(output_dir)
        prefix = joinpath(output_dir, "mini_magnetosphere_3d_step_0000")
        _write_vtk_with_total_B!(vtk_files, prefix, sim, B0x, B0y, B0z)
    end

    t_step0 = time()
    for step_idx in 1:n_steps
        step!(
            sim;
            dt = dt,
            n_sub = n_sub,
            eta = eta,
            n_floor = n_floor,
            B0x = B0x,
            B0y = B0y,
            B0z = B0z,
            obstacle = obstacle,
            boundary_cond = bcs,
            periodic = false
        )

        if vtk_interval > 0 && (step_idx % vtk_interval == 0 || step_idx == n_steps)
            prefix = joinpath(output_dir, @sprintf("mini_magnetosphere_3d_step_%04d", step_idx))
            _write_vtk_with_total_B!(vtk_files, prefix, sim, B0x, B0y, B0z)
        end
    end
    t_step = time() - t_step0
    compute_moments_3d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active; n_floor = n_floor)

    # Compute 3D magnetosphere diagnostics (bow shock, magnetopause standoff, reconnection rate, Hall By)
    standoff = compute_magnetosphere_standoff(sim.fields, sim.basis, sim.grid; B0z = B0z)
    recon = compute_reconnection_rate(sim.fields, sim.basis, sim.grid; B0x = B0x, B0y = B0y, B0z = B0z)
    hall = compute_hall_quadrupole(sim.fields, sim.basis, sim.grid)

    # Store total magnetic field B_tot = B0 + B1 in sim.fields for direct downstream inspection & plotting
    sim.fields.Bx .+= B0x
    sim.fields.By .+= B0y
    sim.fields.Bz .+= B0z

    Nx, Ny, Nz = size(sim.fields.n, 4), size(sim.fields.n, 5), size(sim.fields.n, 6)
    Nv = haskey(kwargs, :Nv) ? kwargs[:Nv] : (4, 4, 4)
    mem_mib = (Base.summarysize(sim.pool) + Base.summarysize(sim.fields) + Base.summarysize(sim.work)) / (1024.0^2)
    act_ratio = 100.0 * get_active_block_ratio(sim.mgr, Nx, Ny, Nz, Nv)

    if verbose
        @printf("3D3V Mini-Magnetosphere completed (%d steps):\n", n_steps)
        @printf(
            "  Grid: %dx%dx%d spatial, Nv=%s, P=(%d,%d), active blocks: %d (%.1f%%)\n",
            Nx, Ny, Nz, string(Nv), size(sim.pool.f, 4), size(sim.pool.f, 1), sim.mgr.n_active, act_ratio
        )
        @printf(
            "  Memory footprint: %.2f MiB | Setup: %.2fs | Stepping: %.2fs (%.1f ms/step)\n",
            mem_mib, t_setup, t_step, 1000.0 * t_step / max(1, n_steps)
        )
        @printf(
            "  Bow shock x_bs: %.2f d_i | Magnetopause standoff R_mp: %.2f d_i | Jump ratio: %.2f | Recon rate: %.3f\n",
            standoff.x_bs, standoff.standoff_distance, standoff.jump_ratio, recon.reconnection_rate
        )
    end

    return (
        sim = sim,
        obstacle = obstacle,
        bcs = bcs,
        B0x = B0x,
        B0y = B0y,
        B0z = B0z,
        standoff = standoff,
        recon = recon,
        hall = hall,
        vtk_files = vtk_files,
        mem_mib = mem_mib,
        active_ratio = act_ratio,
        ms_per_step = 1000.0 * t_step / max(1, n_steps),
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Running 3D3V Mini-Magnetosphere Benchmark (memory-reduced configuration)...")
    res = run_mini_magnetosphere_3d(n_steps = example_steps(10), vtk_interval = 10)
    println("Completed! Generated $(length(res.vtk_files)) VTK snapshot(s).")
end
