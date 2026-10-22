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
using ..BasisGLL: GLLBasis

export sbp_derivative_device!, ohm_device_1d!, ohm_device_nd!, require_host_closure,
    require_host_arrays, moments_device!

# SBP-SAT derivative along spatial axis `A` of an array laid out as `ND` node
# dimensions followed by `ND` element dimensions, central interface flux.  Same
# arithmetic as `spatial_derivative_gll!` and its 2D/3D variants.
@kernel function _sbp_derivative_kernel!(
        du, @Const(u), basis::GLLBasis{P, FT}, factor::FT, periodic::Bool, ::Val{ND}, ::Val{A}
    ) where {P, FT, ND, A}
    I = @index(Global, Cartesian)
    @inbounds begin
        t = Tuple(I)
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
            vol += D[a, m] * u[CartesianIndex(Base.setindex(t, m, A))]
        end

        sat = zero(FT)
        if a == P
            sat += flux_jump_R * basis.w_inv[P]
        elseif a == 1
            sat -= flux_jump_L * basis.w_inv[1]
        end

        du[I] = factor * (vol + sat)
    end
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
        basis::GLLBasis{P, FT}, vmin, dv, vol_factor::FT, ::Val{ND}
    ) where {P, FT, ND}
    s, b = @index(Global, NTuple)
    @inbounds begin
        FTF = eltype(n)
        sn = ntuple(d -> ((s - 1) ÷ P^(d - 1)) % P + 1, Val(ND))       # spatial node
        se = ntuple(d -> Int(block_coords[d, b]), Val(ND))            # spatial element
        ivx = block_coords[ND + 1, b]; ivy = block_coords[ND + 2, b]; ivz = block_coords[ND + 3, b]
        ξ = basis.ξ; w = basis.w
        s0 = zero(FT); s1x = zero(FT); s1y = zero(FT); s1z = zero(FT)
        for δ in 1:P, γ in 1:P, β in 1:P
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
    _moments_kernel!(backend)(
        n, nux, nuy, nuz, f, block_coords, basis, grid.vmin, grid.dv, FT(vol_factor), nd;
        ndrange = (P^ND, n_active)
    )
    return nothing
end

end # module FieldKernels
