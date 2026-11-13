module FieldKernels

# ==============================================================================
# Device kernels for the field-side operators (Phase 14, M72).
#
# The field solvers were written as host loops, which is right for `Array`s but
# fails on device arrays (scalar indexing).  The kernels here evaluate the same
# expressions in the same order, one work-item per output node, so the operator
# is unchanged; host `Array`s keep the original loops (see `_use_native_cpu`), and
# forcing the KA path on the host (`_FORCE_KA_CPU[] = true`) runs these kernels
# on the KA CPU backend, which is how they are tested without a GPU.
#
# No kernel here uses `@synchronize`, so they behave identically under
# KernelAbstractions 0.9 (required by CUDA.jl 6) and 0.10.
# ==============================================================================

using KernelAbstractions
using Atomix
using ..BasisGLL: GLLBasis, gll_basis

export sbp_derivative_device!, ohm_device_1d!, ohm_device_nd!, require_host_closure,
    require_host_arrays, moments_device!, subcycle_device!, subcycle_host!, foreach_node!,
    foreach_linear!

# SBP-SAT derivative along spatial axis `A` of an array laid out as `ND` node
# dimensions followed by `ND` element dimensions, central interface flux.  Same
# arithmetic as `spatial_derivative_gll!` and its 2D/3D variants.
# SBP-SAT derivative at one node `t` (all `2ND` indices) along axis `A`.  Shared by the
# derivative kernel and the fused field kernels, so every path does identical arithmetic.
@inline function _sbp_at(u, t, basis::GLLBasis{P}, factor::FT, periodic::Bool, ::Val{ND}, ::Val{A}) where {P, FT, ND, A}
    @inbounds begin
        a = t[A]
        e = t[ND + A]
        Ne = size(u, ND + A)
        ep = e < Ne ? e + 1 : (periodic ? 1 : 0)
        em = e > 1 ? e - 1 : (periodic ? Ne : 0)

        u_P = u[CartesianIndex(Base.setindex(t, P, A))]
        u_R_ext = ep > 0 ? u[CartesianIndex(Base.setindex(Base.setindex(t, 1, A), ep, ND + A))] : u_P
        flux_jump_R = FT(0.5) * (u_R_ext - u_P)

        u_1 = u[CartesianIndex(Base.setindex(t, 1, A))]
        u_L_ext = em > 0 ? u[CartesianIndex(Base.setindex(Base.setindex(t, P, A), em, ND + A))] : u_1
        flux_jump_L = FT(0.5) * (u_L_ext - u_1)

        D = basis.D
        vol = zero(FT)
        for m in 1:P
            vol += FT(D[a, m]) * u[CartesianIndex(Base.setindex(t, m, A))]
        end

        sat = zero(FT)
        if a == P
            sat += flux_jump_R * FT(basis.w_inv[P])
        elseif a == 1
            sat -= flux_jump_L * FT(basis.w_inv[1])
        end
        return factor * (vol + sat)
    end
end

@kernel function _sbp_derivative_kernel!(
        du, @Const(u), basis::GLLBasis{P, FT}, factor::FT, periodic::Bool, nd::Val{ND}, ax::Val{A}
    ) where {P, FT, ND, A}
    I = @index(Global, Cartesian)
    @inbounds du[I] = _sbp_at(u, Tuple(I), basis, factor, periodic, nd, ax)
end

"""
    sbp_derivative_device!(du, u, basis, factor, periodic, Val(ND), Val(A))

Launch the SBP-SAT derivative along axis `A` (1-based among the `ND` spatial axes) on
the backend of `u`.  `factor` is `2/Δ` for that axis.
"""
function sbp_derivative_device!(du, u, basis::GLLBasis{P, FT}, factor, periodic::Bool, nd::Val, ax::Val) where {P, FT}
    backend = get_backend(u)
    _sbp_derivative_kernel!(backend)(du, u, basis, FT(factor), periodic, nd, ax; ndrange = size(u))
    return nothing
end

"""
    require_host_closure(electron_model, arrays...)

The `:cgl` and `:inertial` electron closures are host-only so far; raise a clear error
instead of a scalar-indexing failure when they are used with device arrays.
"""
function require_host_closure(electron_model::Symbol, arrays...)
    electron_model in (:cgl, :inertial) || return nothing
    all(a -> a isa Array, arrays) && return nothing
    throw(ArgumentError("electron_model = :$electron_model is not implemented for device arrays yet; use :isothermal or :pe on the GPU"))
end

"""
    require_host_arrays(feature, arrays...)

Features whose code is still written as host loops (domain boundary conditions,
obstacle masks) call this first, so device arrays get a clear `ArgumentError` instead
of a scalar-indexing failure deep inside the loop.
"""
function require_host_arrays(feature::AbstractString, arrays...)
    all(a -> a isa Array, arrays) && return nothing
    throw(ArgumentError("$feature is not implemented for device arrays yet (host loops); run it with CPU() arrays"))
end

# --- Generalized Ohm's law, isothermal / :pe closures --------------------------
# Same expressions, in the same order, as the host loops of
# `compute_ohm_electric_field{,_2d,_3d}!`.  `Bnone`/`Unone` mark absent background
# field and bulk velocity (passed as the corresponding field array, unused).

@kernel function _ohm_1d_kernel!(
        Ex, Ey, Ez, @Const(n), @Const(ubx), @Const(uby), @Const(ubz), @Const(By), @Const(Bz),
        @Const(dBy_dx), @Const(dBz_dx), @Const(dn_dx), @Const(B0),
        Bx_const::FTF, floor_val::FTF, Te_val::FTF, eta_val::FTF, ::Val{HB0}, ::Val{PE}
    ) where {FTF, HB0, PE}
    α, ix = @index(Global, NTuple)
    @inbounds begin
        n_safe = max(n[α, ix], floor_val)
        inv_n = inv(n_safe)
        ux = ubx[α, ix]; uy = uby[α, ix]; uz = ubz[α, ix]
        b0x_val = HB0 ? FTF(B0[α, ix, 1]) : zero(FTF)
        b0y_val = HB0 ? FTF(B0[α, ix, 2]) : zero(FTF)
        b0z_val = HB0 ? FTF(B0[α, ix, 3]) : zero(FTF)
        bx = Bx_const + b0x_val
        by = By[α, ix] + b0y_val
        bz = Bz[α, ix] + b0z_val
        jy = -dBz_dx[α, ix]
        jz = dBy_dx[α, ix]
        vxB_x = -(uy * bz - uz * by)
        vxB_y = -(uz * bx - ux * bz)
        vxB_z = -(ux * by - uy * bx)
        hall_x = (jy * bz - jz * by) * inv_n
        hall_y = (jz * bx) * inv_n
        hall_z = (-jy * bx) * inv_n
        if PE
            pe_x = -dn_dx[α, ix] * inv_n
        else
            pe_x = Te_val > 0.0 ? -Te_val * dn_dx[α, ix] * inv_n : zero(FTF)
        end
        pe_y = zero(FTF); pe_z = zero(FTF)
        res_y = eta_val * jy
        res_z = eta_val * jz
        e_in = zero(FTF)
        Ex[α, ix] = vxB_x + hall_x + pe_x + e_in
        Ey[α, ix] = vxB_y + hall_y + res_y + pe_y + e_in
        Ez[α, ix] = vxB_z + hall_z + res_z + pe_z + e_in
    end
end

"""
    ohm_device_1d!(fields, ub, dBy_dx, dBz_dx, dn_dx, B0_arr, floor_val, Te_val, eta_val, pe)

Device evaluation of the 1D generalized Ohm's law (isothermal or `:pe` closure).
"""
function ohm_device_1d!(fields, ub, dBy_dx, dBz_dx, dn_dx, B0_arr, floor_val::FTF, Te_val::FTF, eta_val::FTF, pe::Bool) where {FTF}
    backend = get_backend(fields.Ex)
    B0 = B0_arr === nothing ? fields.n : B0_arr
    _ohm_1d_kernel!(backend)(
        fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3], fields.By, fields.Bz,
        dBy_dx, dBz_dx, dn_dx, B0, FTF(fields.Bx), floor_val, Te_val, eta_val,
        Val(B0_arr !== nothing), Val(pe); ndrange = size(fields.Ex)
    )
    return nothing
end

# 2D and 3D share one kernel: the curl components come in as precomputed arrays
# (jx, jy, jz assembled from the derivative slots by the caller's expressions below).
@kernel function _ohm_nd_kernel!(
        Ex, Ey, Ez, @Const(n), @Const(ubx), @Const(uby), @Const(ubz),
        @Const(Bx), @Const(By), @Const(Bz), @Const(B0x), @Const(B0y), @Const(B0z),
        @Const(dzy), @Const(dyz), @Const(dxz), @Const(dzx), @Const(dyx), @Const(dxy),
        @Const(dnx), @Const(dny), @Const(dnz),
        floor_val::FTF, Te_val::FTF, eta_val::FTF, ::Val{HB0}, ::Val{PE}, ::Val{ND}
    ) where {FTF, HB0, PE, ND}
    I = @index(Global, Cartesian)
    @inbounds begin
        n_val = n[I]
        w_hall = n_val > zero(FTF) ? FTF(n_val / (n_val^2 + floor_val)) : zero(FTF)
        ux = ubx[I]; uy = uby[I]; uz = ubz[I]
        b0x_val = HB0 ? FTF(B0x[I]) : zero(FTF)
        b0y_val = HB0 ? FTF(B0y[I]) : zero(FTF)
        b0z_val = HB0 ? FTF(B0z[I]) : zero(FTF)
        bx = Bx[I] + b0x_val
        by = By[I] + b0y_val
        bz = Bz[I] + b0z_val
        if ND == 3
            jx = dzy[I] - dyz[I]
            jy = dxz[I] - dzx[I]
            jz = dyx[I] - dxy[I]
        else
            jx = dzy[I]
            jy = -dzx[I]
            jz = dyx[I] - dxy[I]
        end
        e_in_x = zero(FTF); e_in_y = zero(FTF); e_in_z = zero(FTF)
        vxB_x = -(uy * bz - uz * by)
        vxB_y = -(uz * bx - ux * bz)
        vxB_z = -(ux * by - uy * bx)
        hall_x = (jy * bz - jz * by) * w_hall
        hall_y = (jz * bx - jx * bz) * w_hall
        hall_z = (jx * by - jy * bx) * w_hall
        if PE
            pe_x = -dnx[I] * w_hall
            pe_y = -dny[I] * w_hall
            pe_z = ND == 3 ? -dnz[I] * w_hall : zero(FTF)
        else
            pe_x = Te_val > 0.0 ? -Te_val * dnx[I] * w_hall : zero(FTF)
            pe_y = Te_val > 0.0 ? -Te_val * dny[I] * w_hall : zero(FTF)
            pe_z = ND == 3 ? (Te_val > 0.0 ? -Te_val * dnz[I] * w_hall : zero(FTF)) : zero(FTF)
        end
        res_x = eta_val * jx
        res_y = eta_val * jy
        res_z = eta_val * jz
        if ND == 3
            Ex[I] = vxB_x + hall_x + pe_x + res_x + e_in_x
            Ey[I] = vxB_y + hall_y + pe_y + res_y + e_in_y
            Ez[I] = vxB_z + hall_z + pe_z + res_z + e_in_z
        else
            Ex[I] = vxB_x + hall_x + pe_x + res_x + e_in_x
            Ey[I] = vxB_y + hall_y + pe_y + res_y + e_in_y
            Ez[I] = vxB_z + hall_z + res_z + pe_z + e_in_z
        end
    end
end

"""
    ohm_device_nd!(fields, ub, B0, d, dn, floor_val, Te_val, eta_val, pe, Val(ND))

Device evaluation of the 2D/3D generalized Ohm's law (isothermal or `:pe` closure).
`d = (dBz_dy, dBy_dz, dBx_dz, dBz_dx, dBy_dx, dBx_dy)` (2D passes `fields.n` for the
`z`-derivative slots, which are not read), `dn = (dn_dx, dn_dy, dn_dz)`.
"""
function ohm_device_nd!(fields, ub, B0, d, dn, floor_val::FTF, Te_val::FTF, eta_val::FTF, pe::Bool, nd::Val{ND}) where {FTF, ND}
    backend = get_backend(fields.Ex)
    hb0 = B0[1] !== nothing || B0[2] !== nothing || B0[3] !== nothing
    z = fields.n
    b0(i) = B0[i] === nothing ? z : B0[i]
    _ohm_nd_kernel!(backend)(
        fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3],
        fields.Bx, fields.By, fields.Bz, b0(1), b0(2), b0(3),
        d[1], d[2], d[3], d[4], d[5], d[6], dn[1], dn[2], dn[3],
        floor_val, Te_val, eta_val, Val(hb0), Val(pe), nd; ndrange = size(fields.Ex)
    )
    return nothing
end

# --- Moment reduction ----------------------------------------------------------
# One work-item per (spatial node, block): it sums the P³ velocity nodes itself, in
# the (δ, γ, β) order of the original kernel, then adds to the field with atomics.
# The original kernel let a single work-item per node do the same sum between two
# barriers while the other P³ - 1 work-items idled; on an RTX 5070 that was 60 % of
# a 3D3V step.  Per-block partial sums are unchanged; the atomic accumulation order
# across blocks is backend-dependent, as before.

@kernel function _moments_kernel!(
        n, nux, nuy, nuz, @Const(f), @Const(block_coords),
        basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT}, vmin, dv, vol_factor::FT, ::Val{ND}
    ) where {P, Pv, FT, ND}
    s, b = @index(Global, NTuple)
    @inbounds begin
        FTF = eltype(n)
        sn = ntuple(d -> ((s - 1) ÷ P^(d - 1)) % P + 1, Val(ND))       # spatial node
        se = ntuple(d -> Int(block_coords[d, b]), Val(ND))            # spatial element
        ivx = block_coords[ND + 1, b]; ivy = block_coords[ND + 2, b]; ivz = block_coords[ND + 3, b]
        ξ = basis_v.ξ; w = basis_v.w
        s0 = zero(FT); s1x = zero(FT); s1y = zero(FT); s1z = zero(FT)
        for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
            vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
            vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
            m0 = f[CartesianIndex(β, γ, δ, sn..., b)] * (w[β] * w[γ] * w[δ])
            s0 += m0; s1x += vx * m0; s1y += vy * m0; s1z += vz * m0
        end
        dst = CartesianIndex(sn..., se...)
        Atomix.@atomic n[dst] += FTF(s0 * vol_factor)
        Atomix.@atomic nux[dst] += FTF(s1x * vol_factor)
        Atomix.@atomic nuy[dst] += FTF(s1y * vol_factor)
        Atomix.@atomic nuz[dst] += FTF(s1z * vol_factor)
    end
end

"""
    moments_device!(n, nux, nuy, nuz, f, block_coords, basis, grid, vol_factor, n_active, Val(ND))

Accumulate the zeroth and first velocity moments of the first `n_active` blocks of an
`ND`-dimensional phase-space pool into the (zeroed) field arrays, on the backend of `f`.
"""
function moments_device!(n, nux, nuy, nuz, f, block_coords, basis::GLLBasis{P, FT}, grid, vol_factor, n_active::Int, nd::Val{ND}) where {P, FT, ND}
    n_active == 0 && return nothing
    backend = get_backend(f)
    Pv = size(f, 1)
    basis_v = Pv == P ? basis : gll_basis(Val(Pv), FT)
    _moments_kernel!(backend)(
        n, nux, nuy, nuz, f, block_coords, basis, basis_v, grid.vmin, grid.dv, FT(vol_factor), nd;
        ndrange = (P^ND, n_active)
    )
    return nothing
end

# ==============================================================================
# Fused Faraday subcycling (M72, launch fusion)
#
# The host subcyclers call ~27 small operations per SSP-RK3 stage (separate
# derivative passes, broadcasts).  On a device each is a kernel launch, and a 3D
# step spent most of its time launching.  Here one stage is three kernels:
#
#   _ohm_fused_*      E from Ohm's law, with the B and n derivatives evaluated
#                     in-kernel by `_sbp_at` (the same arithmetic as the
#                     derivative passes, so values are identical);
#   _faraday_rhs_*    (dB, dψ) from Faraday–GLM, derivatives in-kernel;
#   _rk_update_*      the SSP-RK3 combination, written exactly as the host's
#                     broadcast for that stage.
#
# The RHS cannot be fused with the update: it reads B and ψ at neighbouring nodes,
# which the update overwrites.  The result is bitwise identical to the host loops
# (test/test_cpu_kernels.jl runs this path on the KA CPU backend).
# ==============================================================================

@inline function _ohm_fused_1d_at!(
        Ex, Ey, Ez, n, ubx, uby, ubz, By, Bz, Pe, B0, basis::GLLBasis{P}, fx::FTF, periodic::Bool,
        Bx_const::FTF, floor_val::FTF, Te_val::FTF, eta_val::FTF, ::Val{HB0}, ::Val{CL}, α, ix
    ) where {P, FTF, HB0, CL}
    @inbounds begin
        t = (α, ix)
        v1 = Val(1)
        dBy_dx = _sbp_at(By, t, basis, fx, periodic, v1, v1)
        dBz_dx = _sbp_at(Bz, t, basis, fx, periodic, v1, v1)
        n_safe = max(n[α, ix], floor_val)
        inv_n = inv(n_safe)
        ux = ubx[α, ix]; uy = uby[α, ix]; uz = ubz[α, ix]
        b0x_val = HB0 ? FTF(B0[α, ix, 1]) : zero(FTF)
        b0y_val = HB0 ? FTF(B0[α, ix, 2]) : zero(FTF)
        b0z_val = HB0 ? FTF(B0[α, ix, 3]) : zero(FTF)
        bx = Bx_const + b0x_val
        by = By[α, ix] + b0y_val
        bz = Bz[α, ix] + b0z_val
        jy = -dBz_dx
        jz = dBy_dx
        vxB_x = -(uy * bz - uz * by)
        vxB_y = -(uz * bx - ux * bz)
        vxB_z = -(ux * by - uy * bx)
        hall_x = (jy * bz - jz * by) * inv_n
        hall_y = (jz * bx) * inv_n
        hall_z = (-jy * bx) * inv_n
        if CL === :pe
            pe_x = -_sbp_at(Pe, t, basis, fx, periodic, v1, v1) * inv_n
        elseif CL === :te
            pe_x = -Te_val * _sbp_at(n, t, basis, fx, periodic, v1, v1) * inv_n
        else
            pe_x = zero(FTF)
        end
        pe_y = zero(FTF); pe_z = zero(FTF)
        res_y = eta_val * jy
        res_z = eta_val * jz
        e_in = zero(FTF)
        Ex[α, ix] = vxB_x + hall_x + pe_x + e_in
        Ey[α, ix] = vxB_y + hall_y + res_y + pe_y + e_in
        Ez[α, ix] = vxB_z + hall_z + res_z + pe_z + e_in
    end
    return nothing
end

@kernel function _ohm_fused_1d!(
        Ex, Ey, Ez, @Const(n), @Const(ubx), @Const(uby), @Const(ubz), @Const(By), @Const(Bz),
        @Const(Pe), @Const(B0), basis::GLLBasis{P}, fx::FTF, periodic::Bool,
        Bx_const::FTF, floor_val::FTF, Te_val::FTF, eta_val::FTF, ::Val{HB0}, ::Val{CL}
    ) where {P, FTF, HB0, CL}
    α, ix = @index(Global, NTuple)
    _ohm_fused_1d_at!(
        Ex, Ey, Ez, n, ubx, uby, ubz, By, Bz, Pe, B0, basis, fx, periodic,
        Bx_const, floor_val, Te_val, eta_val, Val(HB0), Val(CL), α, ix
    )
end

@inline function _ohm_fused_nd_at!(
        Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
        basis::GLLBasis{P}, fac, periodic::Bool,
        floor_val::FTF, Te_val::FTF, eta_val::FTF, ::Val{HB0}, ::Val{CL}, nd::Val{ND}, I
    ) where {P, FTF, HB0, CL, ND}
    @inbounds begin
        t = Tuple(I)
        vx, vy = Val(1), Val(2)
        if ND == 3
            vz = Val(3)
            jx = _sbp_at(Bz, t, basis, fac[2], periodic, nd, vy) - _sbp_at(By, t, basis, fac[3], periodic, nd, vz)
            jy = _sbp_at(Bx, t, basis, fac[3], periodic, nd, vz) - _sbp_at(Bz, t, basis, fac[1], periodic, nd, vx)
            jz = _sbp_at(By, t, basis, fac[1], periodic, nd, vx) - _sbp_at(Bx, t, basis, fac[2], periodic, nd, vy)
        else
            jx = _sbp_at(Bz, t, basis, fac[2], periodic, nd, vy)
            jy = -_sbp_at(Bz, t, basis, fac[1], periodic, nd, vx)
            jz = _sbp_at(By, t, basis, fac[1], periodic, nd, vx) - _sbp_at(Bx, t, basis, fac[2], periodic, nd, vy)
        end
        n_val = n[I]
        w_hall = n_val > zero(FTF) ? FTF(n_val / (n_val^2 + floor_val)) : zero(FTF)
        ux = ubx[I]; uy = uby[I]; uz = ubz[I]
        b0x_val = HB0 ? FTF(B0x[I]) : zero(FTF)
        b0y_val = HB0 ? FTF(B0y[I]) : zero(FTF)
        b0z_val = HB0 ? FTF(B0z[I]) : zero(FTF)
        bx = Bx[I] + b0x_val
        by = By[I] + b0y_val
        bz = Bz[I] + b0z_val
        e_in_x = zero(FTF); e_in_y = zero(FTF); e_in_z = zero(FTF)
        vxB_x = -(uy * bz - uz * by)
        vxB_y = -(uz * bx - ux * bz)
        vxB_z = -(ux * by - uy * bx)
        hall_x = (jy * bz - jz * by) * w_hall
        hall_y = (jz * bx - jx * bz) * w_hall
        hall_z = (jx * by - jy * bx) * w_hall
        if CL === :pe
            pe_x = -_sbp_at(Pe, t, basis, fac[1], periodic, nd, vx) * w_hall
            pe_y = -_sbp_at(Pe, t, basis, fac[2], periodic, nd, vy) * w_hall
            pe_z = ND == 3 ? -_sbp_at(Pe, t, basis, fac[3], periodic, nd, Val(3)) * w_hall : zero(FTF)
        elseif CL === :te
            pe_x = -Te_val * _sbp_at(n, t, basis, fac[1], periodic, nd, vx) * w_hall
            pe_y = -Te_val * _sbp_at(n, t, basis, fac[2], periodic, nd, vy) * w_hall
            pe_z = ND == 3 ? -Te_val * _sbp_at(n, t, basis, fac[3], periodic, nd, Val(3)) * w_hall : zero(FTF)
        else
            pe_x = zero(FTF); pe_y = zero(FTF); pe_z = zero(FTF)
        end
        res_x = eta_val * jx
        res_y = eta_val * jy
        res_z = eta_val * jz
        if ND == 3
            Ex[I] = vxB_x + hall_x + pe_x + res_x + e_in_x
            Ey[I] = vxB_y + hall_y + pe_y + res_y + e_in_y
            Ez[I] = vxB_z + hall_z + pe_z + res_z + e_in_z
        else
            Ex[I] = vxB_x + hall_x + pe_x + res_x + e_in_x
            Ey[I] = vxB_y + hall_y + pe_y + res_y + e_in_y
            Ez[I] = vxB_z + hall_z + res_z + pe_z + e_in_z
        end
    end
    return nothing
end

@kernel function _ohm_fused_nd!(
        Ex, Ey, Ez, @Const(n), @Const(ubx), @Const(uby), @Const(ubz),
        @Const(Bx), @Const(By), @Const(Bz), @Const(B0x), @Const(B0y), @Const(B0z), @Const(Pe),
        basis::GLLBasis{P}, fac, periodic::Bool,
        floor_val::FTF, Te_val::FTF, eta_val::FTF, ::Val{HB0}, ::Val{CL}, nd::Val{ND}
    ) where {P, FTF, HB0, CL, ND}
    I = @index(Global, Cartesian)
    _ohm_fused_nd_at!(
        Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
        basis, fac, periodic, floor_val, Te_val, eta_val, Val(HB0), Val(CL), nd, I
    )
end

# Faraday (1D: By, Bz only) and Faraday–GLM (2D/3D) right-hand sides.
@inline function _faraday_rhs_1d_at!(dBy, dBz, Ez, Ey, basis::GLLBasis{P}, fx::FTF, periodic::Bool, α, ix) where {P, FTF}
    @inbounds begin
        t = (α, ix); v1 = Val(1)
        dBy[α, ix] = _sbp_at(Ez, t, basis, fx, periodic, v1, v1)
        dBz[α, ix] = -_sbp_at(Ey, t, basis, fx, periodic, v1, v1)
    end
    return nothing
end

@kernel function _faraday_rhs_1d!(dBy, dBz, @Const(Ez), @Const(Ey), basis::GLLBasis{P}, fx::FTF, periodic::Bool) where {P, FTF}
    α, ix = @index(Global, NTuple)
    _faraday_rhs_1d_at!(dBy, dBz, Ez, Ey, basis, fx, periodic, α, ix)
end

@inline function _faraday_glm_rhs_nd_at!(
        dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis::GLLBasis{P}, fac, periodic::Bool,
        ch2::FTF, damping::FTF, nd::Val{ND}, I
    ) where {P, FTF, ND}
    @inbounds begin
        t = Tuple(I); vx, vy = Val(1), Val(2)
        if ND == 3
            vz = Val(3)
            dEz_dy = _sbp_at(Ez, t, basis, fac[2], periodic, nd, vy)
            dEy_dz = _sbp_at(Ey, t, basis, fac[3], periodic, nd, vz)
            dEx_dz = _sbp_at(Ex, t, basis, fac[3], periodic, nd, vz)
            dEz_dx = _sbp_at(Ez, t, basis, fac[1], periodic, nd, vx)
            dEy_dx = _sbp_at(Ey, t, basis, fac[1], periodic, nd, vx)
            dEx_dy = _sbp_at(Ex, t, basis, fac[2], periodic, nd, vy)
            dpsi_dx = _sbp_at(psi, t, basis, fac[1], periodic, nd, vx)
            dpsi_dy = _sbp_at(psi, t, basis, fac[2], periodic, nd, vy)
            dpsi_dz = _sbp_at(psi, t, basis, fac[3], periodic, nd, vz)
            dBx_dx = _sbp_at(Bx, t, basis, fac[1], periodic, nd, vx)
            dBy_dy = _sbp_at(By, t, basis, fac[2], periodic, nd, vy)
            dBz_dz = _sbp_at(Bz, t, basis, fac[3], periodic, nd, vz)
            dBx[I] = -(dEz_dy - dEy_dz) - dpsi_dx
            dBy[I] = -(dEx_dz - dEz_dx) - dpsi_dy
            dBz[I] = -(dEy_dx - dEx_dy) - dpsi_dz
            dpsi[I] = -ch2 * (dBx_dx + dBy_dy + dBz_dz) - damping * psi[I]
        else
            dEz_dy = _sbp_at(Ez, t, basis, fac[2], periodic, nd, vy)
            dEz_dx = _sbp_at(Ez, t, basis, fac[1], periodic, nd, vx)
            dEx_dy = _sbp_at(Ex, t, basis, fac[2], periodic, nd, vy)
            dEy_dx = _sbp_at(Ey, t, basis, fac[1], periodic, nd, vx)
            dpsi_dx = _sbp_at(psi, t, basis, fac[1], periodic, nd, vx)
            dpsi_dy = _sbp_at(psi, t, basis, fac[2], periodic, nd, vy)
            dBx_dx = _sbp_at(Bx, t, basis, fac[1], periodic, nd, vx)
            dBy_dy = _sbp_at(By, t, basis, fac[2], periodic, nd, vy)
            dBx[I] = -dEz_dy - dpsi_dx
            dBy[I] = dEz_dx - dpsi_dy
            dBz[I] = dEx_dy - dEy_dx
            dpsi[I] = -ch2 * (dBx_dx + dBy_dy) - damping * psi[I]
        end
    end
    return nothing
end

@kernel function _faraday_glm_rhs_nd!(
        dBx, dBy, dBz, dpsi, @Const(Ex), @Const(Ey), @Const(Ez), @Const(psi),
        @Const(Bx), @Const(By), @Const(Bz), basis::GLLBasis{P}, fac, periodic::Bool,
        ch2::FTF, damping::FTF, nd::Val{ND}
    ) where {P, FTF, ND}
    I = @index(Global, Cartesian)
    _faraday_glm_rhs_nd_at!(
        dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis, fac, periodic,
        ch2, damping, nd, I
    )
end

@inline function _rk_update_at!(X1, X2, X3, X4, Y1, Y2, Y3, Y4, D1, D2, D3, D4, dt::FTF, ::Val{S}, ::Val{NF}, I) where {FTF, S, NF}
    @inbounds begin
        if S == 1
            X1[I] = Y1[I] + dt * D1[I]
            X2[I] = Y2[I] + dt * D2[I]
            NF >= 3 && (X3[I] = Y3[I] + dt * D3[I])
            NF >= 4 && (X4[I] = Y4[I] + dt * D4[I])
        elseif S == 2
            X1[I] = FTF(0.75) * Y1[I] + FTF(0.25) * (X1[I] + dt * D1[I])
            X2[I] = FTF(0.75) * Y2[I] + FTF(0.25) * (X2[I] + dt * D2[I])
            NF >= 3 && (X3[I] = FTF(0.75) * Y3[I] + FTF(0.25) * (X3[I] + dt * D3[I]))
            NF >= 4 && (X4[I] = FTF(0.75) * Y4[I] + FTF(0.25) * (X4[I] + dt * D4[I]))
        else
            X1[I] = FTF(1 / 3) * Y1[I] + FTF(2 / 3) * (X1[I] + dt * D1[I])
            X2[I] = FTF(1 / 3) * Y2[I] + FTF(2 / 3) * (X2[I] + dt * D2[I])
            NF >= 3 && (X3[I] = FTF(1 / 3) * Y3[I] + FTF(2 / 3) * (X3[I] + dt * D3[I]))
            NF >= 4 && (X4[I] = FTF(1 / 3) * Y4[I] + FTF(2 / 3) * (X4[I] + dt * D4[I]))
        end
    end
    return nothing
end

# SSP-RK3 stage combination for up to four fields, in the host broadcasts' exact form:
#   stage 1:  X = X0 + dt dX
#   stage 2:  X = 3/4 X0 + 1/4 (X + dt dX)
#   stage 3:  X = 1/3 X0 + 2/3 (X + dt dX)
@kernel function _rk_update!(X1, X2, X3, X4, @Const(Y1), @Const(Y2), @Const(Y3), @Const(Y4),
        @Const(D1), @Const(D2), @Const(D3), @Const(D4), dt::FTF, ::Val{S}, ::Val{NF}) where {FTF, S, NF}
    I = @index(Global, Linear)
    _rk_update_at!(X1, X2, X3, X4, Y1, Y2, Y3, Y4, D1, D2, D3, D4, dt, Val(S), Val(NF), I)
end

@kernel function _copy4!(Y1, Y2, Y3, Y4, @Const(X1), @Const(X2), @Const(X3), @Const(X4), ::Val{NF}) where {NF}
    I = @index(Global, Linear)
    @inbounds begin
        Y1[I] = X1[I]; Y2[I] = X2[I]
        NF >= 3 && (Y3[I] = X3[I])
        NF >= 4 && (Y4[I] = X4[I])
    end
end

_closure_tag(electron_model, Te) = (electron_model === :pe || electron_model === :adiabatic) ? :pe : (Te > 0.0 ? :te : :none)

@inline function _host_copy4!(Y1, Y2, Y3, Y4, X1, X2, X3, X4, ::Val{NF}) where {NF}
    @inbounds @simd for i in eachindex(Y1)
        Y1[i] = X1[i]
        Y2[i] = X2[i]
        NF >= 3 && (Y3[i] = X3[i])
        NF >= 4 && (Y4[i] = X4[i])
    end
    return nothing
end

@inline function _host_rk_update!(X1, X2, X3, X4, Y1, Y2, Y3, Y4, D1, D2, D3, D4, dt::FTF, s::Val{S}, nf::Val{NF}) where {FTF, S, NF}
    @inbounds @simd for i in eachindex(X1)
        _rk_update_at!(X1, X2, X3, X4, Y1, Y2, Y3, Y4, D1, D2, D3, D4, dt, s, nf, i)
    end
    return nothing
end

function _host_ohm_1d!(
        Ex, Ey, Ez, n, ubx, uby, ubz, By, Bz, Pe, B0, basis::GLLBasis{P}, fx::FTF, periodic::Bool,
        Bx_const::FTF, floor_val::FTF, Te_val::FTF, eta_val::FTF, hb0::Val{HB0}, cl::Val{CL}
    ) where {P, FTF, HB0, CL}
    @inbounds for ix in axes(Ex, 2), α in 1:P
        _ohm_fused_1d_at!(
            Ex, Ey, Ez, n, ubx, uby, ubz, By, Bz, Pe, B0, basis, fx, periodic,
            Bx_const, floor_val, Te_val, eta_val, hb0, cl, α, ix
        )
    end
    return nothing
end

function _host_faraday_1d!(dBy, dBz, Ez, Ey, basis::GLLBasis{P}, fx::FTF, periodic::Bool) where {P, FTF}
    @inbounds for ix in axes(Ez, 2), α in 1:P
        _faraday_rhs_1d_at!(dBy, dBz, Ez, Ey, basis, fx, periodic, α, ix)
    end
    return nothing
end

function _host_ohm_nd!(
        Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
        basis::GLLBasis{P}, fac, periodic::Bool,
        floor_val::FTF, Te_val::FTF, eta_val::FTF, hb0::Val{HB0}, cl::Val{CL}, nd::Val{ND}
    ) where {P, FTF, HB0, CL, ND}
    @inbounds for I in CartesianIndices(Ex)
        _ohm_fused_nd_at!(
            Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
            basis, fac, periodic, floor_val, Te_val, eta_val, hb0, cl, nd, I
        )
    end
    return nothing
end

function _host_faraday_glm_nd!(
        dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis::GLLBasis{P}, fac, periodic::Bool,
        ch2::FTF, damping::FTF, nd::Val{ND}
    ) where {P, FTF, ND}
    @inbounds for I in CartesianIndices(Ex)
        _faraday_glm_rhs_nd_at!(
            dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis, fac, periodic,
            ch2, damping, nd, I
        )
    end
    return nothing
end

"""
    subcycle_host!(fields, basis, grid_or_dxinv, dt_macro, n_sub, opts, snapshots, rhs, post!)

Zero-allocation host counterpart of [`subcycle_device!`](@ref) for `:isothermal`, `:pe`,
and `:adiabatic` closures. Evaluates the fused Ohm and Faraday-GLM operators in plain loops
without intermediate derivative buffers, matching `subcycle_device!` bitwise.
"""
function subcycle_host!(fields, basis::GLLBasis{P}, geom, dt_macro, n_sub::Int, o, snap, rhs, post!) where {P}
    FTF = eltype(fields.Ex)
    nd = ndims(fields.Ex) ÷ 2
    dt_sub = FTF(dt_macro / n_sub)
    floor_val = FTF(o.n_floor); Te_val = FTF(o.Te); eta_val = FTF(o.eta)
    cl = Val(_closure_tag(o.electron_model, o.Te))
    ub = o.u_bulk === nothing ? (fields.ux, fields.uy, fields.uz) : o.u_bulk
    Pe = (o.electron_model === :pe || o.electron_model === :adiabatic) ? fields.Pe : fields.n

    if nd == 1
        fx = FTF(2 * geom)
        B0 = o.B0_arr === nothing ? fields.n : o.B0_arr
        hb0 = Val(o.B0_arr !== nothing)
        Bx_c = FTF(fields.Bx)
        for _ in 1:n_sub
            _host_copy4!(snap[2], snap[3], snap[2], snap[2], fields.By, fields.Bz, fields.By, fields.By, Val(2))
            for s in 1:3
                _host_ohm_1d!(
                    fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3],
                    fields.By, fields.Bz, Pe, B0, basis, fx, o.periodic, Bx_c, floor_val, Te_val, eta_val, hb0, cl
                )
                post! === nothing || post!(fields)
                _host_faraday_1d!(rhs[2], rhs[3], fields.Ez, fields.Ey, basis, fx, o.periodic)
                sv = s == 1 ? Val(1) : (s == 2 ? Val(2) : Val(3))
                _host_rk_update!(
                    fields.By, fields.Bz, fields.By, fields.By,
                    snap[2], snap[3], snap[2], snap[2],
                    rhs[2], rhs[3], rhs[2], rhs[2], dt_sub, sv, Val(2)
                )
                post! === nothing || post!(fields)
            end
        end
        _host_ohm_1d!(
            fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3],
            fields.By, fields.Bz, Pe, B0, basis, fx, o.periodic, Bx_c, floor_val, Te_val, eta_val, hb0, cl
        )
        post! === nothing || post!(fields)
    else
        g = geom
        fac = nd == 3 ? (FTF(2 * g.dx_inv), FTF(2 * g.dy_inv), FTF(2 * g.dz_inv)) : (FTF(2 * g.dx_inv), FTF(2 * g.dy_inv))
        hb0 = Val(o.B0x !== nothing || o.B0y !== nothing || o.B0z !== nothing)
        b0x = o.B0x === nothing ? fields.n : o.B0x
        b0y = o.B0y === nothing ? fields.n : o.B0y
        b0z = o.B0z === nothing ? fields.n : o.B0z
        ch2 = FTF(g.ch^2); damping = FTF(g.ch^2 / (g.cp^2 + 1.0e-12))
        vnd = Val(nd)
        for _ in 1:n_sub
            _host_copy4!(snap[1], snap[2], snap[3], snap[4], fields.Bx, fields.By, fields.Bz, fields.psi, Val(4))
            for s in 1:3
                _host_ohm_nd!(
                    fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3],
                    fields.Bx, fields.By, fields.Bz, b0x, b0y, b0z, Pe,
                    basis, fac, o.periodic, floor_val, Te_val, eta_val, hb0, cl, vnd
                )
                post! === nothing || post!(fields)
                _host_faraday_glm_nd!(
                    rhs[1], rhs[2], rhs[3], rhs[4], fields.Ex, fields.Ey, fields.Ez, fields.psi,
                    fields.Bx, fields.By, fields.Bz, basis, fac, o.periodic, ch2, damping, vnd
                )
                sv = s == 1 ? Val(1) : (s == 2 ? Val(2) : Val(3))
                _host_rk_update!(
                    fields.Bx, fields.By, fields.Bz, fields.psi,
                    snap[1], snap[2], snap[3], snap[4],
                    rhs[1], rhs[2], rhs[3], rhs[4], dt_sub, sv, Val(4)
                )
                post! === nothing || post!(fields)
            end
        end
        _host_ohm_nd!(
            fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3],
            fields.Bx, fields.By, fields.Bz, b0x, b0y, b0z, Pe,
            basis, fac, o.periodic, floor_val, Te_val, eta_val, hb0, cl, vnd
        )
        post! === nothing || post!(fields)
    end
    return nothing
end

"""
    subcycle_device!(fields, basis, grid_or_dxinv, dt_macro, n_sub, opts, snapshots, rhs, post!)

Device implementation of `solve_fields_subcycled{,_2d,_3d}!` (isothermal and `:pe`
closures): `n_sub` SSP-RK3 substeps of Faraday(–GLM) with Ohm's law, then a final Ohm
evaluation, using three fused kernels per stage.  `opts` carries `Te`, `eta`, `n_floor`,
`periodic`, the background field and the bulk velocity; `post!` is the post-stage
field callback (or `nothing`).
"""
function subcycle_device!(fields, basis::GLLBasis{P}, geom, dt_macro, n_sub::Int, o, snap, rhs, post!) where {P}
    FTF = eltype(fields.Ex)
    be = get_backend(fields.Ex)
    nd = ndims(fields.Ex) ÷ 2
    dt_sub = FTF(dt_macro / n_sub)
    floor_val = FTF(o.n_floor); Te_val = FTF(o.Te); eta_val = FTF(o.eta)
    cl = Val(_closure_tag(o.electron_model, o.Te))
    ub = o.u_bulk === nothing ? (fields.ux, fields.uy, fields.uz) : o.u_bulk
    Pe = (o.electron_model === :pe || o.electron_model === :adiabatic) ? fields.Pe : fields.n
    N = length(fields.Ex)

    if nd == 1
        fx = FTF(2 * geom)                                  # geom = dx_inv
        B0 = o.B0_arr === nothing ? fields.n : o.B0_arr
        hb0 = Val(o.B0_arr !== nothing)
        ohm! = () -> _ohm_fused_1d!(be)(
            fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3], fields.By, fields.Bz, Pe, B0,
            basis, fx, o.periodic, FTF(fields.Bx), floor_val, Te_val, eta_val, hb0, cl; ndrange = size(fields.Ex)
        )
        rhs! = () -> _faraday_rhs_1d!(be)(rhs[2], rhs[3], fields.Ez, fields.Ey, basis, fx, o.periodic; ndrange = size(fields.Ex))
        X = (fields.By, fields.Bz, fields.By, fields.By); Y = (snap[2], snap[3], snap[2], snap[2])
        D = (rhs[2], rhs[3], rhs[2], rhs[2]); nf = Val(2)
    else
        g = geom
        fac = nd == 3 ? (FTF(2 * g.dx_inv), FTF(2 * g.dy_inv), FTF(2 * g.dz_inv)) : (FTF(2 * g.dx_inv), FTF(2 * g.dy_inv))
        hb = o.B0x !== nothing || o.B0y !== nothing || o.B0z !== nothing
        b0(a) = a === nothing ? fields.n : a
        ohm! = () -> _ohm_fused_nd!(be)(
            fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3], fields.Bx, fields.By, fields.Bz,
            b0(o.B0x), b0(o.B0y), b0(o.B0z), Pe, basis, fac, o.periodic, floor_val, Te_val, eta_val,
            Val(hb), cl, Val(nd); ndrange = size(fields.Ex)
        )
        ch2 = FTF(g.ch^2); damping = FTF(g.ch^2 / (g.cp^2 + 1.0e-12))
        rhs! = () -> _faraday_glm_rhs_nd!(be)(
            rhs[1], rhs[2], rhs[3], rhs[4], fields.Ex, fields.Ey, fields.Ez, fields.psi,
            fields.Bx, fields.By, fields.Bz, basis, fac, o.periodic, ch2, damping, Val(nd); ndrange = size(fields.Ex)
        )
        X = (fields.Bx, fields.By, fields.Bz, fields.psi); Y = snap; D = rhs; nf = Val(4)
    end
    upd! = s -> _rk_update!(be)(X..., Y..., D..., dt_sub, Val(s), nf; ndrange = N)
    post = () -> (post! === nothing || post!(fields); nothing)

    for _ in 1:n_sub
        _copy4!(be)(Y..., X..., nf; ndrange = N)
        for s in 1:3
            ohm!(); post()
            rhs!(); upd!(s); post()
        end
    end
    ohm!(); post()
    return nothing
end

# ==============================================================================
# Generic per-node launch (M73)
#
# `foreach_node!(f, A)` calls `f(i...)` once per index of `A`: on the device as one
# work-item per node, on host `Array`s (or views of them) as the plain nested loop
# (column-major order).
# Point-wise host loops whose iterations are independent (no reduction, no write to
# a neighbour) become device code by wrapping their unchanged body in a `do` block;
# the closure captures the arrays and scalars it uses.  Call it inside a function:
# a closure over global variables does not compile for the GPU.
# ==============================================================================

# Zero-size converter: `_Conv{T}()(x) == T(x)`.  Device closures capture this instead of
# the type `T`, since a `Type` value is not isbits.
struct _Conv{T} end
@inline (::_Conv{T})(x) where {T} = T(x)
@inline Base.zero(::_Conv{T}) where {T} = zero(T)
@inline Base.one(::_Conv{T}) where {T} = one(T)

@kernel function _foreach_node_kernel!(f)
    I = @index(Global, Cartesian)
    f(Tuple(I)...)
end

function foreach_node!(f::F, A::AbstractArray) where {F}
    if parent(A) isa Array
        @inbounds for I in CartesianIndices(A)
            f(Tuple(I)...)
        end
    else
        _foreach_node_kernel!(get_backend(A))(f; ndrange = size(A))
    end
    return nothing
end

@kernel function _foreach_linear_kernel!(f)
    i = @index(Global, Linear)
    f(i)
end

function foreach_linear!(f::F, A::AbstractArray) where {F}
    if parent(A) isa Array
        @inbounds for i in eachindex(A)
            f(i)
        end
    else
        _foreach_linear_kernel!(get_backend(A))(f; ndrange = length(A))
    end
    return nothing
end

end # module FieldKernels
