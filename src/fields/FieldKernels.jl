module FieldKernels

# ==============================================================================
# Device kernels for the field-side operators.
#
# Host `Array`s run native loops (see `_use_native_cpu`); device arrays cannot use
# scalar indexing, so the kernels here evaluate the same expressions in the same
# order, one work-item per output node.  Forcing the KA path on the host
# (`_FORCE_KA_CPU[] = true`) runs these kernels on the KA CPU backend for testing
# without a GPU.
#
# No kernel here uses `@synchronize`, so they behave identically under
# KernelAbstractions 0.9 (required by CUDA.jl 6) and 0.10.
# ==============================================================================

using KernelAbstractions
using Atomix
using StaticArrays: MVector, MMatrix
using ..BasisGLL: GLLBasis, gll_basis, _sv_get
using ..Grids: HybridFields, PhaseSpacePool
using ..BackendServices: device_spatial_csr
using ..KernelsVlasovCPU: _dispatch_device_or_ka_cpu
using ..TimerUtils: @_cpu_batch, @_fma

export sbp_derivative_device!, ohm_device_1d!, ohm_device_nd!,
    require_host_arrays, moments_device!, subcycle_device!, subcycle_host!, foreach_node!,
    foreach_linear!, add_upwind_faraday_1d!, add_upwind_faraday_nd!, _axis_periodic, _norm_periodic

@inline _axis_periodic(p::Bool, ::Val{A}) where {A} = p
@inline _axis_periodic(p::Tuple, ::Val{A}) where {A} = p[A]
@inline _norm_periodic(p::Bool, ::Val{ND}) where {ND} = ntuple(_ -> p, Val(ND))
@inline _norm_periodic(p::NTuple{ND, Bool}, ::Val{ND}) where {ND} = p

# SBP-SAT derivative along spatial axis `A` of an array laid out as `ND` node
# dimensions followed by `ND` element dimensions, central interface flux.  Same
# arithmetic as `spatial_derivative_gll!` and its 2D/3D variants.
# SBP-SAT derivative at one node `t` (all `2ND` indices) along axis `A`.  Shared by the
# derivative kernel and the fused field kernels, so every path does identical arithmetic.
@inline function _sbp_at(u, t, basis::GLLBasis{P}, factor::FT, periodic::Bool, ::Val{ND}, ::Val{A}) where {P, FT, ND, A}
    @inbounds begin
        a = t[A]
        D = basis.D
        vol = zero(FT)
        for m in 1:P
            vol += FT(D[a, m]) * u[CartesianIndex(Base.setindex(t, m, A))]
        end

        sat = zero(FT)
        if a == P
            e = t[ND + A]
            Ne = size(u, ND + A)
            ep = e < Ne ? e + 1 : (periodic ? 1 : 0)
            u_P = u[CartesianIndex(Base.setindex(t, P, A))]
            u_R_ext = ep > 0 ? u[CartesianIndex(Base.setindex(Base.setindex(t, 1, A), ep, ND + A))] : u_P
            flux_jump_R = FT(0.5) * (u_R_ext - u_P)
            sat += flux_jump_R * FT(basis.w_inv[P])
        elseif a == 1
            e = t[ND + A]
            Ne = size(u, ND + A)
            em = e > 1 ? e - 1 : (periodic ? Ne : 0)
            u_1 = u[CartesianIndex(Base.setindex(t, 1, A))]
            u_L_ext = em > 0 ? u[CartesianIndex(Base.setindex(Base.setindex(t, P, A), em, ND + A))] : u_1
            flux_jump_L = FT(0.5) * (u_L_ext - u_1)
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
function _sbp_derivative_device_impl!(du, u, basis::GLLBasis{P, FT}, factor::FT, periodic::Bool, nd::Val, ax::Val) where {P, FT}
    backend = get_backend(u)
    _sbp_derivative_kernel!(backend)(du, u, basis, factor, periodic, nd, ax; ndrange = size(u))
    return nothing
end

function sbp_derivative_device!(du, u, basis::GLLBasis{P, FT}, factor, periodic::Bool, nd::Val, ax::Val) where {P, FT}
    return _dispatch_device_or_ka_cpu(
        _sbp_derivative_device_impl!, (du, u),
        du, u, basis, FT(factor), periodic, nd, ax
    )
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
function _ohm_device_1d_impl!(fields, ub, dBy_dx, dBz_dx, dn_dx, B0_arr, floor_val::FTF, Te_val::FTF, eta_val::FTF, pe::Bool) where {FTF}
    backend = get_backend(fields.Ex)
    B0 = B0_arr === nothing ? fields.n : B0_arr
    hb0 = B0_arr === nothing ? Val(false) : Val(true)
    if pe
        _ohm_1d_kernel!(backend)(
            fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3], fields.By, fields.Bz,
            dBy_dx, dBz_dx, dn_dx, B0, FTF(fields.Bx), floor_val, Te_val, eta_val,
            hb0, Val(true); ndrange = size(fields.Ex)
        )
    else
        _ohm_1d_kernel!(backend)(
            fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3], fields.By, fields.Bz,
            dBy_dx, dBz_dx, dn_dx, B0, FTF(fields.Bx), floor_val, Te_val, eta_val,
            hb0, Val(false); ndrange = size(fields.Ex)
        )
    end
    return nothing
end

function ohm_device_1d!(fields, ub, dBy_dx, dBz_dx, dn_dx, B0_arr, floor_val::FTF, Te_val::FTF, eta_val::FTF, pe::Bool) where {FTF}
    return _dispatch_device_or_ka_cpu(
        _ohm_device_1d_impl!, (fields.Ex, fields.n),
        fields, ub, dBy_dx, dBz_dx, dn_dx, B0_arr, floor_val, Te_val, eta_val, pe
    )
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
function _ohm_device_nd_impl!(fields, ub, B0, d, dn, floor_val::FTF, Te_val::FTF, eta_val::FTF, pe::Bool, nd::Val{ND}) where {FTF, ND}
    backend = get_backend(fields.Ex)
    z = fields.n
    b0_1 = B0[1] === nothing ? z : B0[1]
    b0_2 = B0[2] === nothing ? z : B0[2]
    b0_3 = B0[3] === nothing ? z : B0[3]
    hb0 = (B0[1] === nothing && B0[2] === nothing && B0[3] === nothing) ? Val(false) : Val(true)
    if pe
        _ohm_nd_kernel!(backend)(
            fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3],
            fields.Bx, fields.By, fields.Bz, b0_1, b0_2, b0_3,
            d[1], d[2], d[3], d[4], d[5], d[6], dn[1], dn[2], dn[3],
            floor_val, Te_val, eta_val, hb0, Val(true), nd; ndrange = size(fields.Ex)
        )
    else
        _ohm_nd_kernel!(backend)(
            fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3],
            fields.Bx, fields.By, fields.Bz, b0_1, b0_2, b0_3,
            d[1], d[2], d[3], d[4], d[5], d[6], dn[1], dn[2], dn[3],
            floor_val, Te_val, eta_val, hb0, Val(false), nd; ndrange = size(fields.Ex)
        )
    end
    return nothing
end

function ohm_device_nd!(fields, ub, B0, d, dn, floor_val::FTF, Te_val::FTF, eta_val::FTF, pe::Bool, nd::Val{ND}) where {FTF, ND}
    return _dispatch_device_or_ka_cpu(
        _ohm_device_nd_impl!, (fields.Ex, fields.n),
        fields, ub, B0, d, dn, floor_val, Te_val, eta_val, pe, nd
    )
end

# --- Moment reduction ----------------------------------------------------------
# Coalesced, atomic-free workgroup CSR moment reduction for GPU/KA backends.
# Each workgroup (Pv, Pv, Pv) computes all 4 moments (n, ux, uy, uz) at one
# (spatial_node, spatial_cell) across all velocity blocks mapped to that cell.

macro _moments_csr_kernel(Pv)
    Pv isa Integer || error("@_moments_csr_kernel requires an integer literal")
    kname = Symbol("_moments_csr_kernel_", Pv)
    nv_nodes = Pv^3
    strides = Int[]
    st = prevpow(2, nv_nodes - 1)
    while st >= 1
        push!(strides, st)
        st >>= 1
    end
    red_exprs = [
        quote
            @inbounds begin
                tid_r = β + $Pv * ((γ - 1) + $Pv * (δ - 1))
                if tid_r <= $s && tid_r + $s <= $nv_nodes
                    sh[tid_r, 1] += sh[tid_r + $s, 1]
                    sh[tid_r, 2] += sh[tid_r + $s, 2]
                    sh[tid_r, 3] += sh[tid_r + $s, 3]
                    sh[tid_r, 4] += sh[tid_r + $s, 4]
                end
            end
            @synchronize
        end for s in strides
    ]
    return esc(
        quote
            @kernel unsafe_indices = true function $(kname)(
                    n, ux, uy, uz,
                    @Const(f), @Const(block_coords),
                    @Const(offsets), @Const(blocks),
                    basis_v::GLLBasis{$Pv, FT}, vmin, dv, vol_factor::FT,
                    floor_val::FTF, ::Val{P}, ::Val{ND}, ::Val{NORMALIZE}
                ) where {FT, FTF, P, ND, NORMALIZE}
                β, γ, δ = @index(Local, NTuple)
                g = @index(Group, Linear)
                sh = @localmem FTF ($nv_nodes, 4)
                n_sp_nodes = P^ND

                @inbounds @_fma begin
                    tid = β + $Pv * ((γ - 1) + $Pv * (δ - 1))
                    s = (g - 1) % n_sp_nodes + 1
                    cell = (g - 1) ÷ n_sp_nodes + 1
                    sn = ntuple(d -> ((s - 1) ÷ P^(d - 1)) % P + 1, Val(ND))

                    ξ = basis_v.ξ
                    w = basis_v.w
                    w_vel = _sv_get(w, β) * _sv_get(w, γ) * _sv_get(w, δ)
                    off_vx = (_sv_get(ξ, β) + one(FT)) * FT(0.5)
                    off_vy = (_sv_get(ξ, γ) + one(FT)) * FT(0.5)
                    off_vz = (_sv_get(ξ, δ) + one(FT)) * FT(0.5)

                    s0 = zero(FTF)
                    s1x = zero(FTF)
                    s1y = zero(FTF)
                    s1z = zero(FTF)
                    p_start = Int(offsets[cell])
                    p_end = Int(offsets[cell + 1]) - 1
                    for ptr in p_start:p_end
                        b = Int(blocks[ptr])
                        ivx = block_coords[ND + 1, b]
                        ivy = block_coords[ND + 2, b]
                        ivz = block_coords[ND + 3, b]
                        vx = vmin[1] + dv[1] * (FT(ivx - 1) + off_vx)
                        vy = vmin[2] + dv[2] * (FT(ivy - 1) + off_vy)
                        vz = vmin[3] + dv[3] * (FT(ivz - 1) + off_vz)
                        m0 = FTF(f[CartesianIndex(β, γ, δ, sn..., b)] * w_vel)
                        s0 = s0 + m0
                        s1x = s1x + FTF(vx) * m0
                        s1y = s1y + FTF(vy) * m0
                        s1z = s1z + FTF(vz) * m0
                    end
                    vf = FTF(vol_factor)
                    sh[tid, 1] = s0 * vf
                    sh[tid, 2] = s1x * vf
                    sh[tid, 3] = s1y * vf
                    sh[tid, 4] = s1z * vf
                end
                @synchronize

                $(red_exprs...)

                if β == 1 && γ == 1 && δ == 1
                    @inbounds begin
                        g_out = @index(Group, Linear)
                        n_sp_out = P^ND
                        s_out = (g_out - 1) % n_sp_out + 1
                        c_out = (g_out - 1) ÷ n_sp_out + 1
                        dst_lin = s_out + n_sp_out * (c_out - 1)
                        n_val = sh[1, 1]
                        jx = sh[1, 2]
                        jy = sh[1, 3]
                        jz = sh[1, 4]
                        n[dst_lin] = n_val
                        if NORMALIZE
                            inv_d = inv(max(n_val, floor_val))
                            ux[dst_lin] = jx * inv_d
                            uy[dst_lin] = jy * inv_d
                            uz[dst_lin] = jz * inv_d
                        else
                            ux[dst_lin] = jx
                            uy[dst_lin] = jy
                            uz[dst_lin] = jz
                        end
                    end
                end
            end
        end
    )
end

@_moments_csr_kernel 2
@_moments_csr_kernel 3
@_moments_csr_kernel 4
@_moments_csr_kernel 5

@kernel function _moments_kernel!(
        n, nux, nuy, nuz, @Const(f), @Const(block_coords),
        basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT}, vmin, dv, vol_factor::FT, ::Val{ND}
    ) where {P, Pv, FT, ND}
    s, b = @index(Global, NTuple)
    @inbounds @_fma begin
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
            s0 = s0 + m0; s1x = s1x + vx * m0; s1y = s1y + vy * m0; s1z = s1z + vz * m0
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
function moments_device!(n, nux, nuy, nuz, f::AbstractArray, block_coords::AbstractMatrix, basis::GLLBasis{P, FT}, grid, vol_factor, n_active::Int, nd::Val{ND}) where {P, FT, ND}
    n_active == 0 && return nothing
    backend = get_backend(f)
    Pv = size(f, 1)
    kern = _moments_kernel!(backend)
    vf = FT(vol_factor)
    ndrng = (P^ND, n_active)
    if Pv == P
        kern(n, nux, nuy, nuz, f, block_coords, basis, basis, grid.vmin, grid.dv, vf, nd; ndrange = ndrng)
    elseif Pv == 2
        kern(n, nux, nuy, nuz, f, block_coords, basis, gll_basis(Val(2), FT), grid.vmin, grid.dv, vf, nd; ndrange = ndrng)
    elseif Pv == 3
        kern(n, nux, nuy, nuz, f, block_coords, basis, gll_basis(Val(3), FT), grid.vmin, grid.dv, vf, nd; ndrange = ndrng)
    elseif Pv == 4
        kern(n, nux, nuy, nuz, f, block_coords, basis, gll_basis(Val(4), FT), grid.vmin, grid.dv, vf, nd; ndrange = ndrng)
    elseif Pv == 5
        kern(n, nux, nuy, nuz, f, block_coords, basis, gll_basis(Val(5), FT), grid.vmin, grid.dv, vf, nd; ndrange = ndrng)
    else
        throw(ArgumentError("Unsupported velocity polynomial node count Pv = $Pv (expected 2..5)"))
    end
    return nothing
end

function _launch_moments_csr!(
        kern_fn::F, ::Val{Pv}, backend, n, ux, uy, uz, f, block_coords, offsets, blocks,
        basis_v, vmin, dv, vf, floor_val, n_sp_nodes::Int, n_cells::Int,
        vp::Val{P}, nd::Val{ND}, vnorm::Val{NORMALIZE}
    ) where {F, Pv, P, ND, NORMALIZE}
    kern = kern_fn(
        backend,
        KernelAbstractions.NDIteration.StaticSize{(Pv, Pv, Pv)}(),
        KernelAbstractions.NDIteration.DynamicSize(),
    )
    kern(
        n, ux, uy, uz, f, block_coords, offsets, blocks,
        basis_v, vmin, dv, vf, floor_val, vp, nd, vnorm;
        ndrange = (Pv, Pv, Pv * n_sp_nodes * n_cells)
    )
    return nothing
end

function _moments_device_core!(
        n, ux, uy, uz, pool::PhaseSpacePool{ND}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
        grid, vol_factor, n_active::Int, floor_val::FTF, nd::Val{ND}, vnorm::Val{NORMALIZE}
    ) where {P, Pv, FT, FTF, ND, NORMALIZE}
    if n_active == 0
        z = zero(FTF)
        fill!(n, z); fill!(ux, z); fill!(uy, z); fill!(uz, z)
        return nothing
    end
    ncells = ntuple(d -> size(n, ND + d), Val(ND))
    offsets, blocks, _ = device_spatial_csr(pool, n_active, ncells)
    backend = get_backend(pool.f)
    vf = FT(vol_factor)
    n_sp_nodes = P^ND
    n_cells = prod(ncells)
    if Pv == 2
        _launch_moments_csr!(_moments_csr_kernel_2, Val(2), backend, n, ux, uy, uz, pool.f, pool.block_coords, offsets, blocks, basis_v, grid.vmin, grid.dv, vf, floor_val, n_sp_nodes, n_cells, Val(P), nd, vnorm)
    elseif Pv == 3
        _launch_moments_csr!(_moments_csr_kernel_3, Val(3), backend, n, ux, uy, uz, pool.f, pool.block_coords, offsets, blocks, basis_v, grid.vmin, grid.dv, vf, floor_val, n_sp_nodes, n_cells, Val(P), nd, vnorm)
    elseif Pv == 4
        _launch_moments_csr!(_moments_csr_kernel_4, Val(4), backend, n, ux, uy, uz, pool.f, pool.block_coords, offsets, blocks, basis_v, grid.vmin, grid.dv, vf, floor_val, n_sp_nodes, n_cells, Val(P), nd, vnorm)
    elseif Pv == 5
        _launch_moments_csr!(_moments_csr_kernel_5, Val(5), backend, n, ux, uy, uz, pool.f, pool.block_coords, offsets, blocks, basis_v, grid.vmin, grid.dv, vf, floor_val, n_sp_nodes, n_cells, Val(P), nd, vnorm)
    else
        throw(ArgumentError("Unsupported velocity polynomial node count Pv = $Pv (expected 2..5)"))
    end
    return nothing
end

function moments_device!(
        n, ux, uy, uz, pool::PhaseSpacePool{ND}, basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT},
        grid, vol_factor, n_active::Int, floor_val::FTF, nd::Val{ND};
        normalize::Bool = true
    ) where {P, Pv, FT, FTF, ND}
    if normalize
        return _moments_device_core!(n, ux, uy, uz, pool, basis, basis_v, grid, vol_factor, n_active, floor_val, nd, Val(true))
    else
        return _moments_device_core!(n, ux, uy, uz, pool, basis, basis_v, grid, vol_factor, n_active, floor_val, nd, Val(false))
    end
end

@noinline function _moments_device_fallback!(
        n, ux, uy, uz, pool::PhaseSpacePool{ND}, basis::GLLBasis{P, FT}, grid,
        vol_factor, n_active::Int, floor_val::FTF, nd::Val{ND}, vnorm::Val{NORMALIZE}
    ) where {P, FT, FTF, ND, NORMALIZE}
    Pv = size(pool.f, 1)
    if Pv == P
        return _moments_device_core!(n, ux, uy, uz, pool, basis, basis, grid, vol_factor, n_active, floor_val, nd, vnorm)
    elseif Pv == 2
        return _moments_device_core!(n, ux, uy, uz, pool, basis, gll_basis(Val(2), FT), grid, vol_factor, n_active, floor_val, nd, vnorm)
    elseif Pv == 3
        return _moments_device_core!(n, ux, uy, uz, pool, basis, gll_basis(Val(3), FT), grid, vol_factor, n_active, floor_val, nd, vnorm)
    elseif Pv == 4
        return _moments_device_core!(n, ux, uy, uz, pool, basis, gll_basis(Val(4), FT), grid, vol_factor, n_active, floor_val, nd, vnorm)
    elseif Pv == 5
        return _moments_device_core!(n, ux, uy, uz, pool, basis, gll_basis(Val(5), FT), grid, vol_factor, n_active, floor_val, nd, vnorm)
    else
        throw(ArgumentError("Unsupported velocity polynomial node count Pv = $Pv (expected 2..5)"))
    end
end

function moments_device!(
        n, ux, uy, uz, pool::PhaseSpacePool{ND}, basis::GLLBasis{P, FT}, grid,
        vol_factor, n_active::Int, floor_val::FTF, nd::Val{ND};
        normalize::Bool = true
    ) where {P, FT, FTF, ND}
    if normalize
        return _moments_device_fallback!(n, ux, uy, uz, pool, basis, grid, vol_factor, n_active, floor_val, nd, Val(true))
    else
        return _moments_device_fallback!(n, ux, uy, uz, pool, basis, grid, vol_factor, n_active, floor_val, nd, Val(false))
    end
end

# ==============================================================================
# Fused Faraday subcycling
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

@_fma @inline function _ohm_fused_1d_at!(
        Ex, Ey, Ez, n, ubx, uby, ubz, By, Bz, Pe, B0, basis::GLLBasis{P}, fx::FTF, periodic::Bool,
        Bx_const::FTF, floor_val::FTF, Te_val::FTF, eta_val::FTF, ::Val{HB0}, ::Val{PE}, α, ix
    ) where {P, FTF, HB0, PE}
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
        if PE
            pe_x = -_sbp_at(Pe, t, basis, fx, periodic, v1, v1) * inv_n
        else
            pe_x = Te_val > zero(FTF) ? -Te_val * _sbp_at(n, t, basis, fx, periodic, v1, v1) * inv_n : zero(FTF)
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
        Bx_const::FTF, floor_val::FTF, Te_val::FTF, eta_val::FTF, ::Val{HB0}, ::Val{PE}
    ) where {P, FTF, HB0, PE}
    α, ix = @index(Global, NTuple)
    _ohm_fused_1d_at!(
        Ex, Ey, Ez, n, ubx, uby, ubz, By, Bz, Pe, B0, basis, fx, periodic,
        Bx_const, floor_val, Te_val, eta_val, Val(HB0), Val(PE), α, ix
    )
end

@_fma @inline function _ohm_fused_nd_at!(
        Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
        basis::GLLBasis{P}, fac, periodic::NTuple{ND, Bool},
        floor_val::FTF, Te_val::FTF, eta_val::FTF, ::Val{HB0}, ::Val{PE}, nd::Val{ND}, I
    ) where {P, FTF, HB0, PE, ND}
    @inbounds begin
        t = Tuple(I)
        vx, vy = Val(1), Val(2)
        px = _axis_periodic(periodic, vx)
        py = _axis_periodic(periodic, vy)
        if ND == 3
            vz = Val(3)
            pz = _axis_periodic(periodic, vz)
            jx = _sbp_at(Bz, t, basis, fac[2], py, nd, vy) - _sbp_at(By, t, basis, fac[3], pz, nd, vz)
            jy = _sbp_at(Bx, t, basis, fac[3], pz, nd, vz) - _sbp_at(Bz, t, basis, fac[1], px, nd, vx)
            jz = _sbp_at(By, t, basis, fac[1], px, nd, vx) - _sbp_at(Bx, t, basis, fac[2], py, nd, vy)
        else
            jx = _sbp_at(Bz, t, basis, fac[2], py, nd, vy)
            jy = -_sbp_at(Bz, t, basis, fac[1], px, nd, vx)
            jz = _sbp_at(By, t, basis, fac[1], px, nd, vx) - _sbp_at(Bx, t, basis, fac[2], py, nd, vy)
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
        if PE
            pe_x = -_sbp_at(Pe, t, basis, fac[1], px, nd, vx) * w_hall
            pe_y = -_sbp_at(Pe, t, basis, fac[2], py, nd, vy) * w_hall
            pe_z = ND == 3 ? -_sbp_at(Pe, t, basis, fac[3], _axis_periodic(periodic, Val(3)), nd, Val(3)) * w_hall : zero(FTF)
        elseif Te_val > zero(FTF)
            pe_x = -Te_val * _sbp_at(n, t, basis, fac[1], px, nd, vx) * w_hall
            pe_y = -Te_val * _sbp_at(n, t, basis, fac[2], py, nd, vy) * w_hall
            pe_z = ND == 3 ? -Te_val * _sbp_at(n, t, basis, fac[3], _axis_periodic(periodic, Val(3)), nd, Val(3)) * w_hall : zero(FTF)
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
        basis::GLLBasis{P}, fac, periodic::NTuple{ND, Bool},
        floor_val::FTF, Te_val::FTF, eta_val::FTF, ::Val{HB0}, ::Val{PE}, nd::Val{ND}
    ) where {P, FTF, HB0, PE, ND}
    I = @index(Global, Cartesian)
    _ohm_fused_nd_at!(
        Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
        basis, fac, periodic, floor_val, Te_val, eta_val, Val(HB0), Val(PE), nd, I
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

@_fma @inline function _faraday_glm_rhs_nd_at!(
        dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis::GLLBasis{P}, fac, periodic::NTuple{ND, Bool},
        ch2::FTF, damping::FTF, nd::Val{ND}, I
    ) where {P, FTF, ND}
    @inbounds begin
        t = Tuple(I); vx, vy = Val(1), Val(2)
        px = _axis_periodic(periodic, vx)
        py = _axis_periodic(periodic, vy)
        if ND == 3
            vz = Val(3)
            pz = _axis_periodic(periodic, vz)
            dEz_dy = _sbp_at(Ez, t, basis, fac[2], py, nd, vy)
            dEy_dz = _sbp_at(Ey, t, basis, fac[3], pz, nd, vz)
            dEx_dz = _sbp_at(Ex, t, basis, fac[3], pz, nd, vz)
            dEz_dx = _sbp_at(Ez, t, basis, fac[1], px, nd, vx)
            dEy_dx = _sbp_at(Ey, t, basis, fac[1], px, nd, vx)
            dEx_dy = _sbp_at(Ex, t, basis, fac[2], py, nd, vy)
            dpsi_dx = _sbp_at(psi, t, basis, fac[1], px, nd, vx)
            dpsi_dy = _sbp_at(psi, t, basis, fac[2], py, nd, vy)
            dpsi_dz = _sbp_at(psi, t, basis, fac[3], pz, nd, vz)
            dBx_dx = _sbp_at(Bx, t, basis, fac[1], px, nd, vx)
            dBy_dy = _sbp_at(By, t, basis, fac[2], py, nd, vy)
            dBz_dz = _sbp_at(Bz, t, basis, fac[3], pz, nd, vz)
            dBx[I] = -(dEz_dy - dEy_dz) - dpsi_dx
            dBy[I] = -(dEx_dz - dEz_dx) - dpsi_dy
            dBz[I] = -(dEy_dx - dEx_dy) - dpsi_dz
            dpsi[I] = -ch2 * (dBx_dx + dBy_dy + dBz_dz) - damping * psi[I]
        else
            dEz_dy = _sbp_at(Ez, t, basis, fac[2], py, nd, vy)
            dEz_dx = _sbp_at(Ez, t, basis, fac[1], px, nd, vx)
            dEx_dy = _sbp_at(Ex, t, basis, fac[2], py, nd, vy)
            dEy_dx = _sbp_at(Ey, t, basis, fac[1], px, nd, vx)
            dpsi_dx = _sbp_at(psi, t, basis, fac[1], px, nd, vx)
            dpsi_dy = _sbp_at(psi, t, basis, fac[2], py, nd, vy)
            dBx_dx = _sbp_at(Bx, t, basis, fac[1], px, nd, vx)
            dBy_dy = _sbp_at(By, t, basis, fac[2], py, nd, vy)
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
        @Const(Bx), @Const(By), @Const(Bz), basis::GLLBasis{P}, fac, periodic::NTuple{ND, Bool},
        ch2::FTF, damping::FTF, nd::Val{ND}
    ) where {P, FTF, ND}
    I = @index(Global, Cartesian)
    _faraday_glm_rhs_nd_at!(
        dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis, fac, periodic,
        ch2, damping, nd, I
    )
end

@_fma @inline function _rk_update_at!(X1, X2, X3, X4, Y1, Y2, Y3, Y4, D1, D2, D3, D4, dt::FTF, ::Val{S}, ::Val{NF}, I) where {FTF, S, NF}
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
@kernel function _rk_update!(
        X1, X2, X3, X4, @Const(Y1), @Const(Y2), @Const(Y3), @Const(Y4),
        @Const(D1), @Const(D2), @Const(D3), @Const(D4), dt::FTF, ::Val{S}, ::Val{NF}
    ) where {FTF, S, NF}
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

@inline _is_pe_closure(::Val{M}) where {M} = (M === :pe || M === :adiabatic)
@inline _is_pe_closure(m::Symbol) = (m === :pe || m === :adiabatic)

const _MIN_FIELD_BATCH = 4096

@inline function _host_copy4!(Y1, Y2, Y3, Y4, X1, X2, X3, X4, ::Val{NF}) where {NF}
    nf3 = NF >= 3
    nf4 = NF >= 4
    if length(Y1) >= _MIN_FIELD_BATCH
        @_cpu_batch for i in eachindex(Y1)
            @inbounds begin
                Y1[i] = X1[i]
                Y2[i] = X2[i]
                nf3 && (Y3[i] = X3[i])
                nf4 && (Y4[i] = X4[i])
            end
        end
    else
        @inbounds for i in eachindex(Y1)
            Y1[i] = X1[i]
            Y2[i] = X2[i]
            nf3 && (Y3[i] = X3[i])
            nf4 && (Y4[i] = X4[i])
        end
    end
    return nothing
end

@noinline function _host_rk_update!(X1, X2, X3, X4, Y1, Y2, Y3, Y4, D1, D2, D3, D4, dt::FTF, s::Int, nf::Val{NF}) where {FTF, NF}
    if s == 1
        if length(X1) >= _MIN_FIELD_BATCH
            @_cpu_batch for i in eachindex(X1)
                @inbounds _rk_update_at!(X1, X2, X3, X4, Y1, Y2, Y3, Y4, D1, D2, D3, D4, dt, Val(1), nf, i)
            end
        else
            @inbounds for i in eachindex(X1)
                _rk_update_at!(X1, X2, X3, X4, Y1, Y2, Y3, Y4, D1, D2, D3, D4, dt, Val(1), nf, i)
            end
        end
    elseif s == 2
        if length(X1) >= _MIN_FIELD_BATCH
            @_cpu_batch for i in eachindex(X1)
                @inbounds _rk_update_at!(X1, X2, X3, X4, Y1, Y2, Y3, Y4, D1, D2, D3, D4, dt, Val(2), nf, i)
            end
        else
            @inbounds for i in eachindex(X1)
                _rk_update_at!(X1, X2, X3, X4, Y1, Y2, Y3, Y4, D1, D2, D3, D4, dt, Val(2), nf, i)
            end
        end
    else
        if length(X1) >= _MIN_FIELD_BATCH
            @_cpu_batch for i in eachindex(X1)
                @inbounds _rk_update_at!(X1, X2, X3, X4, Y1, Y2, Y3, Y4, D1, D2, D3, D4, dt, Val(3), nf, i)
            end
        else
            @inbounds for i in eachindex(X1)
                _rk_update_at!(X1, X2, X3, X4, Y1, Y2, Y3, Y4, D1, D2, D3, D4, dt, Val(3), nf, i)
            end
        end
    end
    return nothing
end

function _host_ohm_1d!(
        Ex, Ey, Ez, n, ubx, uby, ubz, By, Bz, Pe, B0, basis::GLLBasis{P}, fx::FTF, periodic::Bool,
        Bx_const::FTF, floor_val::FTF, Te_val::FTF, eta_val::FTF, hb0::Val{HB0}, cl::Val{CL}
    ) where {P, FTF, HB0, CL}
    p_nodes = P
    if length(Ex) >= _MIN_FIELD_BATCH
        @_cpu_batch for ix in axes(Ex, 2)
            @inbounds for α in 1:p_nodes
                _ohm_fused_1d_at!(
                    Ex, Ey, Ez, n, ubx, uby, ubz, By, Bz, Pe, B0, basis, fx, periodic,
                    Bx_const, floor_val, Te_val, eta_val, hb0, cl, α, ix
                )
            end
        end
    else
        @inbounds for ix in axes(Ex, 2), α in 1:p_nodes
            _ohm_fused_1d_at!(
                Ex, Ey, Ez, n, ubx, uby, ubz, By, Bz, Pe, B0, basis, fx, periodic,
                Bx_const, floor_val, Te_val, eta_val, hb0, cl, α, ix
            )
        end
    end
    return nothing
end

function _host_faraday_1d!(dBy, dBz, Ez, Ey, basis::GLLBasis{P}, fx::FTF, periodic::Bool) where {P, FTF}
    p_nodes = P
    if length(Ez) >= _MIN_FIELD_BATCH
        @_cpu_batch for ix in axes(Ez, 2)
            @inbounds for α in 1:p_nodes
                _faraday_rhs_1d_at!(dBy, dBz, Ez, Ey, basis, fx, periodic, α, ix)
            end
        end
    else
        @inbounds for ix in axes(Ez, 2), α in 1:p_nodes
            _faraday_rhs_1d_at!(dBy, dBz, Ez, Ey, basis, fx, periodic, α, ix)
        end
    end
    return nothing
end

@noinline function _host_ohm_elem!(
        Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
        basis::GLLBasis{P}, fac, periodic::NTuple{2, Bool},
        floor_val::FTF, Te_val::FTF, eta_val::FTF, hb0::Val{HB0}, cl::Val{CL}, nd::Val{2},
        e::Int, Nx::Int
    ) where {P, FTF, HB0, CL}
    ex = (e - 1) % Nx + 1
    ey = (e - 1) ÷ Nx + 1
    @inbounds for ay in 1:P, ax in 1:P
        _ohm_fused_nd_at!(
            Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
            basis, fac, periodic, floor_val, Te_val, eta_val, hb0, cl, nd,
            CartesianIndex(ax, ay, ex, ey)
        )
    end
    return nothing
end

@noinline function _host_ohm_elem!(
        Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
        basis::GLLBasis{P}, fac, periodic::NTuple{3, Bool},
        floor_val::FTF, Te_val::FTF, eta_val::FTF, hb0::Val{HB0}, cl::Val{CL}, nd::Val{3},
        e::Int, Nx::Int, Nxy::Int
    ) where {P, FTF, HB0, CL}
    ez = (e - 1) ÷ Nxy + 1
    rem = (e - 1) % Nxy
    ex = rem % Nx + 1
    ey = rem ÷ Nx + 1
    @inbounds for az in 1:P, ay in 1:P, ax in 1:P
        _ohm_fused_nd_at!(
            Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
            basis, fac, periodic, floor_val, Te_val, eta_val, hb0, cl, nd,
            CartesianIndex(ax, ay, az, ex, ey, ez)
        )
    end
    return nothing
end

@noinline function _host_ohm_nd!(
        Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
        basis::GLLBasis{P}, fac, periodic::NTuple{ND, Bool},
        floor_val::FTF, Te_val::FTF, eta_val::FTF, hb0::Val{HB0}, cl::Val{CL}, nd::Val{ND}
    ) where {P, FTF, HB0, CL, ND}
    len = length(Ex)
    if ND == 2
        Nx = size(Ex, 3)
        Ne_tot = Nx * size(Ex, 4)
        if len >= _MIN_FIELD_BATCH
            @_cpu_batch for e in 1:Ne_tot
                _host_ohm_elem!(Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic, floor_val, Te_val, eta_val, hb0, cl, nd, e, Nx)
            end
        else
            for e in 1:Ne_tot
                _host_ohm_elem!(Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic, floor_val, Te_val, eta_val, hb0, cl, nd, e, Nx)
            end
        end
    else
        Nx = size(Ex, 4)
        Nxy = Nx * size(Ex, 5)
        Ne_tot = Nxy * size(Ex, 6)
        if len >= _MIN_FIELD_BATCH
            @_cpu_batch for e in 1:Ne_tot
                _host_ohm_elem!(Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic, floor_val, Te_val, eta_val, hb0, cl, nd, e, Nx, Nxy)
            end
        else
            for e in 1:Ne_tot
                _host_ohm_elem!(Ex, Ey, Ez, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic, floor_val, Te_val, eta_val, hb0, cl, nd, e, Nx, Nxy)
            end
        end
    end
    return nothing
end

@noinline function _host_faraday_glm_elem!(
        dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis::GLLBasis{P}, fac, periodic::NTuple{2, Bool},
        ch2::FTF, damping::FTF, nd::Val{2}, e::Int, Nx::Int
    ) where {P, FTF}
    ex = (e - 1) % Nx + 1
    ey = (e - 1) ÷ Nx + 1
    @inbounds for ay in 1:P, ax in 1:P
        _faraday_glm_rhs_nd_at!(
            dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis, fac, periodic,
            ch2, damping, nd, CartesianIndex(ax, ay, ex, ey)
        )
    end
    return nothing
end

@noinline function _host_faraday_glm_elem!(
        dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis::GLLBasis{P}, fac, periodic::NTuple{3, Bool},
        ch2::FTF, damping::FTF, nd::Val{3}, e::Int, Nx::Int, Nxy::Int
    ) where {P, FTF}
    ez = (e - 1) ÷ Nxy + 1
    rem = (e - 1) % Nxy
    ex = rem % Nx + 1
    ey = rem ÷ Nx + 1
    @inbounds for az in 1:P, ay in 1:P, ax in 1:P
        _faraday_glm_rhs_nd_at!(
            dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis, fac, periodic,
            ch2, damping, nd, CartesianIndex(ax, ay, az, ex, ey, ez)
        )
    end
    return nothing
end

@noinline function _host_faraday_glm_nd!(
        dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis::GLLBasis{P}, fac, periodic::NTuple{ND, Bool},
        ch2::FTF, damping::FTF, nd::Val{ND}
    ) where {P, FTF, ND}
    len = length(Ex)
    if ND == 2
        Nx = size(Ex, 3)
        Ne_tot = Nx * size(Ex, 4)
        if len >= _MIN_FIELD_BATCH
            @_cpu_batch for e in 1:Ne_tot
                _host_faraday_glm_elem!(dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis, fac, periodic, ch2, damping, nd, e, Nx)
            end
        else
            for e in 1:Ne_tot
                _host_faraday_glm_elem!(dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis, fac, periodic, ch2, damping, nd, e, Nx)
            end
        end
    else
        Nx = size(Ex, 4)
        Nxy = Nx * size(Ex, 5)
        Ne_tot = Nxy * size(Ex, 6)
        if len >= _MIN_FIELD_BATCH
            @_cpu_batch for e in 1:Ne_tot
                _host_faraday_glm_elem!(dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis, fac, periodic, ch2, damping, nd, e, Nx, Nxy)
            end
        else
            for e in 1:Ne_tot
                _host_faraday_glm_elem!(dBx, dBy, dBz, dpsi, Ex, Ey, Ez, psi, Bx, By, Bz, basis, fac, periodic, ch2, damping, nd, e, Nx, Nxy)
            end
        end
    end
    return nothing
end

@noinline function _subcycle_stage_1d!(
        fields, basis, fx::FTF, dxi::FTF, o, floor_val::FTF, Te_val::FTF, eta_val::FTF,
        ub, Pe, B0, Bx_c::FTF, dt_sub::FTF, snap, rhs, post!,
        hb0::Val{HB0}, pe::Val{PE}, s::Int
    ) where {FTF, HB0, PE}
    _host_ohm_1d!(
        fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3],
        fields.By, fields.Bz, Pe, B0, basis, fx, o.periodic, Bx_c, floor_val, Te_val, eta_val, hb0, pe
    )
    post! === nothing || post!(fields)
    _host_faraday_1d!(rhs[2], rhs[3], fields.Ez, fields.Ey, basis, fx, o.periodic)
    if hasproperty(o, :upwind_fields) && o.upwind_fields
        _run_upwind_faraday_1d_host!(
            rhs[2], rhs[3], fields.By, fields.Bz, fields.n, ub[1], Pe, B0, basis, fx, dxi,
            o.periodic, Bx_c, floor_val, Te_val, FTF(o.gamma_e), FTF(o.upwind_floor), FTF(o.upwind_alpha_w),
            hb0, pe
        )
    end
    _host_rk_update!(
        fields.By, fields.Bz, fields.By, fields.By,
        snap[2], snap[3], snap[2], snap[2],
        rhs[2], rhs[3], rhs[2], rhs[2], dt_sub, s, Val(2)
    )
    post! === nothing || post!(fields)
    return nothing
end

@noinline function _subcycle_host_1d_impl!(
        fields, basis::GLLBasis{P}, dx_inv, dt_sub::FTF, n_sub::Int, o, snap, rhs, post!,
        floor_val::FTF, Te_val::FTF, eta_val::FTF, hb0::Val{HB0}, pe::Val{PE}
    ) where {P, FTF, HB0, PE}
    ub = o.u_bulk === nothing ? (fields.ux, fields.uy, fields.uz) : o.u_bulk
    Pe = PE ? fields.Pe : fields.n
    dxi = FTF(dx_inv)
    fx = FTF(2 * dx_inv)
    B0 = o.B0_arr === nothing ? fields.n : o.B0_arr
    Bx_c = FTF(fields.Bx)
    for _ in 1:n_sub
        _host_copy4!(snap[2], snap[3], snap[2], snap[2], fields.By, fields.Bz, fields.By, fields.By, Val(2))
        _subcycle_stage_1d!(fields, basis, fx, dxi, o, floor_val, Te_val, eta_val, ub, Pe, B0, Bx_c, dt_sub, snap, rhs, post!, hb0, pe, 1)
        _subcycle_stage_1d!(fields, basis, fx, dxi, o, floor_val, Te_val, eta_val, ub, Pe, B0, Bx_c, dt_sub, snap, rhs, post!, hb0, pe, 2)
        _subcycle_stage_1d!(fields, basis, fx, dxi, o, floor_val, Te_val, eta_val, ub, Pe, B0, Bx_c, dt_sub, snap, rhs, post!, hb0, pe, 3)
    end
    _host_ohm_1d!(
        fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3],
        fields.By, fields.Bz, Pe, B0, basis, fx, o.periodic, Bx_c, floor_val, Te_val, eta_val, hb0, pe
    )
    post! === nothing || post!(fields)
    return nothing
end

@noinline function _subcycle_stage_nd!(
        fields, basis, fac, invs, o, floor_val::FTF, Te_val::FTF, eta_val::FTF,
        ub, Pe, b0x, b0y, b0z, ch2::FTF, damping::FTF, dt_sub::FTF, snap, rhs, post!,
        hb0::Val{HB0}, pe::Val{PE}, vnd::Val{ND}, s::Int
    ) where {FTF, HB0, PE, ND}
    _host_ohm_nd!(
        fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3],
        fields.Bx, fields.By, fields.Bz, b0x, b0y, b0z, Pe,
        basis, fac, o.periodic, floor_val, Te_val, eta_val, hb0, pe, vnd
    )
    post! === nothing || post!(fields)
    _host_faraday_glm_nd!(
        rhs[1], rhs[2], rhs[3], rhs[4], fields.Ex, fields.Ey, fields.Ez, fields.psi,
        fields.Bx, fields.By, fields.Bz, basis, fac, o.periodic, ch2, damping, vnd
    )
    if hasproperty(o, :upwind_fields) && o.upwind_fields
        iso_a = hasproperty(o, :upwind_iso_alpha) ? FTF(o.upwind_iso_alpha) : zero(FTF)
        if iso_a > zero(FTF)
            _run_iso_upwind_faraday_nd_host!(
                rhs[1], rhs[2], rhs[3], fields.Bx, fields.By, fields.Bz,
                basis, invs, o.periodic, iso_a, vnd
            )
        else
            _run_upwind_faraday_nd_host!(
                rhs[1], rhs[2], rhs[3], fields.Bx, fields.By, fields.Bz, fields.n,
                ub[1], ub[2], ub[3], b0x, b0y, b0z, Pe, basis, fac, invs, o.periodic,
                floor_val, Te_val, FTF(o.gamma_e), FTF(o.upwind_floor), FTF(o.upwind_alpha_w),
                hb0, pe, vnd
            )
        end
    end
    _host_rk_update!(
        fields.Bx, fields.By, fields.Bz, fields.psi,
        snap[1], snap[2], snap[3], snap[4],
        rhs[1], rhs[2], rhs[3], rhs[4], dt_sub, s, Val(4)
    )
    post! === nothing || post!(fields)
    return nothing
end

@noinline function _subcycle_host_nd_impl!(
        fields, basis::GLLBasis{P}, g, dt_sub::FTF, n_sub::Int, o, snap, rhs, post!,
        floor_val::FTF, Te_val::FTF, eta_val::FTF, hb0::Val{HB0}, pe::Val{PE}, vnd::Val{ND}
    ) where {P, FTF, HB0, PE, ND}
    ub = o.u_bulk === nothing ? (fields.ux, fields.uy, fields.uz) : o.u_bulk
    Pe = PE ? fields.Pe : fields.n
    invs = ND == 3 ? (FTF(g.dx_inv), FTF(g.dy_inv), FTF(g.dz_inv)) : (FTF(g.dx_inv), FTF(g.dy_inv))
    fac = ND == 3 ? (FTF(2 * g.dx_inv), FTF(2 * g.dy_inv), FTF(2 * g.dz_inv)) : (FTF(2 * g.dx_inv), FTF(2 * g.dy_inv))
    b0x = o.B0x === nothing ? fields.n : o.B0x
    b0y = o.B0y === nothing ? fields.n : o.B0y
    b0z = o.B0z === nothing ? fields.n : o.B0z
    ch2 = FTF(g.ch^2); damping = FTF(g.ch^2 / (g.cp^2 + 1.0e-12))
    for _ in 1:n_sub
        _host_copy4!(snap[1], snap[2], snap[3], snap[4], fields.Bx, fields.By, fields.Bz, fields.psi, Val(4))
        _subcycle_stage_nd!(fields, basis, fac, invs, o, floor_val, Te_val, eta_val, ub, Pe, b0x, b0y, b0z, ch2, damping, dt_sub, snap, rhs, post!, hb0, pe, vnd, 1)
        _subcycle_stage_nd!(fields, basis, fac, invs, o, floor_val, Te_val, eta_val, ub, Pe, b0x, b0y, b0z, ch2, damping, dt_sub, snap, rhs, post!, hb0, pe, vnd, 2)
        _subcycle_stage_nd!(fields, basis, fac, invs, o, floor_val, Te_val, eta_val, ub, Pe, b0x, b0y, b0z, ch2, damping, dt_sub, snap, rhs, post!, hb0, pe, vnd, 3)
    end
    _host_ohm_nd!(
        fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3],
        fields.Bx, fields.By, fields.Bz, b0x, b0y, b0z, Pe,
        basis, fac, o.periodic, floor_val, Te_val, eta_val, hb0, pe, vnd
    )
    post! === nothing || post!(fields)
    return nothing
end

@inline function _subcycle_host_1d_dispatch!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, fl, te, eta, has_b0::Bool, pe::Val{PE}) where {PE}
    if has_b0
        _subcycle_host_1d_impl!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, fl, te, eta, Val(true), pe)
    else
        _subcycle_host_1d_impl!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, fl, te, eta, Val(false), pe)
    end
    return nothing
end

@inline function _subcycle_host_nd_dispatch!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, fl, te, eta, has_b0::Bool, pe::Val{PE}, vnd::Val{ND}) where {PE, ND}
    if has_b0
        _subcycle_host_nd_impl!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, fl, te, eta, Val(true), pe, vnd)
    else
        _subcycle_host_nd_impl!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, fl, te, eta, Val(false), pe, vnd)
    end
    return nothing
end

"""
    subcycle_host!(fields, basis, grid_or_dxinv, dt_macro, n_sub, opts, snapshots, rhs, post!)

Zero-allocation host counterpart of [`subcycle_device!`](@ref) for `:isothermal`, `:pe`,
and `:adiabatic` closures. Evaluates the fused Ohm and Faraday-GLM operators in plain loops
without intermediate derivative buffers, matching `subcycle_device!` bitwise.
"""
function subcycle_host!(fields::HybridFields{ND}, basis::GLLBasis{P}, geom, dt_macro, n_sub::Int, o, snap, rhs, post!) where {ND, P}
    FTF = eltype(fields.Ex)
    dt_sub = FTF(dt_macro / n_sub)
    floor_val = FTF(o.n_floor); Te_val = FTF(o.Te); eta_val = FTF(o.eta)
    is_pe = _is_pe_closure(o.electron_model)

    if ND == 1
        has_b0 = !(o.B0_arr isa Nothing)
        if is_pe
            _subcycle_host_1d_dispatch!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, floor_val, Te_val, eta_val, has_b0, Val(true))
        else
            _subcycle_host_1d_dispatch!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, floor_val, Te_val, eta_val, has_b0, Val(false))
        end
    else
        has_b0 = !(o.B0x isa Nothing && o.B0y isa Nothing && o.B0z isa Nothing)
        if is_pe
            _subcycle_host_nd_dispatch!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, floor_val, Te_val, eta_val, has_b0, Val(true), Val(ND))
        else
            _subcycle_host_nd_dispatch!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, floor_val, Te_val, eta_val, has_b0, Val(false), Val(ND))
        end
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
@inline _device_post!(::Nothing, _) = nothing
@inline function _device_post!(post!, fields)
    post!(fields)
    return nothing
end

@inline function _subcycle_device_stage_1d!(
        ohm_k!, rhs_k!, upd_k!, up_k!, use_upwind::Bool,
        fields, basis, fx, dxi, o, bx0, floor_val, Te_val, eta_val, ge, pf, aw,
        ub, Pe, B0, dt_sub, X, Y, D, rhs, post!, hb0::Val{HB0}, pe::Val{PE}, sv::Val{S}, sz, N
    ) where {HB0, PE, S}
    ohm_k!(fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3], fields.By, fields.Bz, Pe, B0, basis, fx, o.periodic, bx0, floor_val, Te_val, eta_val, hb0, pe; ndrange = sz)
    _device_post!(post!, fields)
    rhs_k!(rhs[2], rhs[3], fields.Ez, fields.Ey, basis, fx, o.periodic; ndrange = sz)
    if use_upwind
        up_k!(rhs[2], rhs[3], fields.By, fields.Bz, fields.n, ub[1], Pe, B0, basis, fx, dxi, o.periodic, bx0, floor_val, Te_val, ge, pf, aw, hb0, pe; ndrange = sz)
    end
    upd_k!(X..., Y..., D..., dt_sub, sv, Val(2); ndrange = N)
    _device_post!(post!, fields)
    return nothing
end

@noinline function _subcycle_device_1d!(
        fields, basis::GLLBasis{P}, geom, dt_sub, n_sub::Int, o, snap, rhs, post!,
        floor_val, Te_val, eta_val, hb0::Val{HB0}, pe::Val{PE}
    ) where {P, HB0, PE}
    FTF = eltype(fields.Ex)
    be = get_backend(fields.Ex)
    N = length(fields.Ex)
    sz = size(fields.Ex)
    dxi = FTF(geom)
    fx = FTF(2 * geom)
    B0 = o.B0_arr === nothing ? fields.n : o.B0_arr
    Pe = PE ? fields.Pe : fields.n
    ub = o.u_bulk === nothing ? (fields.ux, fields.uy, fields.uz) : o.u_bulk
    bx0 = FTF(fields.Bx)
    ohm_k! = _ohm_fused_1d!(be)
    rhs_k! = _faraday_rhs_1d!(be)
    upd_k! = _rk_update!(be)
    copy_k! = _copy4!(be)
    use_upwind = hasproperty(o, :upwind_fields) && o.upwind_fields
    up_k! = use_upwind ? _upwind_faraday_1d_kernel!(be) : nothing
    ge = use_upwind ? FTF(o.gamma_e) : zero(FTF)
    pf = use_upwind ? FTF(o.upwind_floor) : zero(FTF)
    aw = use_upwind ? FTF(o.upwind_alpha_w) : zero(FTF)
    X = (fields.By, fields.Bz, fields.By, fields.By)
    Y = (snap[2], snap[3], snap[2], snap[2])
    D = (rhs[2], rhs[3], rhs[2], rhs[2])

    for _ in 1:n_sub
        copy_k!(Y..., X..., Val(2); ndrange = N)
        _subcycle_device_stage_1d!(ohm_k!, rhs_k!, upd_k!, up_k!, use_upwind, fields, basis, fx, dxi, o, bx0, floor_val, Te_val, eta_val, ge, pf, aw, ub, Pe, B0, dt_sub, X, Y, D, rhs, post!, hb0, pe, Val(1), sz, N)
        _subcycle_device_stage_1d!(ohm_k!, rhs_k!, upd_k!, up_k!, use_upwind, fields, basis, fx, dxi, o, bx0, floor_val, Te_val, eta_val, ge, pf, aw, ub, Pe, B0, dt_sub, X, Y, D, rhs, post!, hb0, pe, Val(2), sz, N)
        _subcycle_device_stage_1d!(ohm_k!, rhs_k!, upd_k!, up_k!, use_upwind, fields, basis, fx, dxi, o, bx0, floor_val, Te_val, eta_val, ge, pf, aw, ub, Pe, B0, dt_sub, X, Y, D, rhs, post!, hb0, pe, Val(3), sz, N)
    end
    ohm_k!(fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3], fields.By, fields.Bz, Pe, B0, basis, fx, o.periodic, bx0, floor_val, Te_val, eta_val, hb0, pe; ndrange = sz)
    _device_post!(post!, fields)
    return nothing
end

@inline function _subcycle_device_stage_nd!(
        ohm_k!, rhs_k!, upd_k!, up_k!, iso_k!, use_upwind::Bool, use_iso::Bool, iso_a,
        fields, basis, fac, invs, o, floor_val, Te_val, eta_val, ge, pf, aw,
        ub, Pe, b0x, b0y, b0z, ch2, damping, dt_sub, X, snap, rhs, post!,
        hb::Val{HB0}, pe::Val{PE}, vnd::Val{ND}, sv::Val{S}, sz, N
    ) where {HB0, PE, ND, S}
    ohm_k!(fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3], fields.Bx, fields.By, fields.Bz, b0x, b0y, b0z, Pe, basis, fac, o.periodic, floor_val, Te_val, eta_val, hb, pe, vnd; ndrange = sz)
    _device_post!(post!, fields)
    rhs_k!(rhs[1], rhs[2], rhs[3], rhs[4], fields.Ex, fields.Ey, fields.Ez, fields.psi, fields.Bx, fields.By, fields.Bz, basis, fac, o.periodic, ch2, damping, vnd; ndrange = sz)
    if use_iso
        iso_k!(rhs[1], rhs[2], rhs[3], fields.Bx, fields.By, fields.Bz, basis, invs, o.periodic, iso_a, vnd; ndrange = sz)
    elseif use_upwind
        up_k!(rhs[1], rhs[2], rhs[3], fields.Bx, fields.By, fields.Bz, fields.n, ub[1], ub[2], ub[3], b0x, b0y, b0z, Pe, basis, fac, invs, o.periodic, floor_val, Te_val, ge, pf, aw, hb, pe, vnd; ndrange = sz)
    end
    upd_k!(X..., snap..., rhs..., dt_sub, sv, Val(4); ndrange = N)
    _device_post!(post!, fields)
    return nothing
end

@noinline function _subcycle_device_nd!(
        fields, basis::GLLBasis{P}, geom, dt_sub, n_sub::Int, o, snap, rhs, post!,
        floor_val, Te_val, eta_val, hb::Val{HB0}, pe::Val{PE}, vnd::Val{ND}
    ) where {P, HB0, PE, ND}
    FTF = eltype(fields.Ex)
    be = get_backend(fields.Ex)
    N = length(fields.Ex)
    sz = size(fields.Ex)
    invs = ND == 3 ? (FTF(geom.dx_inv), FTF(geom.dy_inv), FTF(geom.dz_inv)) : (FTF(geom.dx_inv), FTF(geom.dy_inv))
    fac = ND == 3 ? (FTF(2 * geom.dx_inv), FTF(2 * geom.dy_inv), FTF(2 * geom.dz_inv)) : (FTF(2 * geom.dx_inv), FTF(2 * geom.dy_inv))
    ch2 = FTF(geom.ch^2)
    damping = FTF(geom.ch^2 / (geom.cp^2 + 1.0e-12))
    b0x = o.B0x === nothing ? fields.n : o.B0x
    b0y = o.B0y === nothing ? fields.n : o.B0y
    b0z = o.B0z === nothing ? fields.n : o.B0z
    Pe = PE ? fields.Pe : fields.n
    ub = o.u_bulk === nothing ? (fields.ux, fields.uy, fields.uz) : o.u_bulk
    ohm_k! = _ohm_fused_nd!(be)
    rhs_k! = _faraday_glm_rhs_nd!(be)
    upd_k! = _rk_update!(be)
    copy_k! = _copy4!(be)
    use_upwind = hasproperty(o, :upwind_fields) && o.upwind_fields
    iso_a = (use_upwind && hasproperty(o, :upwind_iso_alpha)) ? FTF(o.upwind_iso_alpha) : zero(FTF)
    use_iso = use_upwind && iso_a > zero(FTF)
    up_k! = (use_upwind && !use_iso) ? _upwind_faraday_nd_kernel!(be) : nothing
    iso_k! = use_iso ? _iso_upwind_faraday_nd_kernel!(be) : nothing
    ge = (use_upwind && !use_iso) ? FTF(o.gamma_e) : zero(FTF)
    pf = (use_upwind && !use_iso) ? FTF(o.upwind_floor) : zero(FTF)
    aw = (use_upwind && !use_iso) ? FTF(o.upwind_alpha_w) : zero(FTF)
    X = (fields.Bx, fields.By, fields.Bz, fields.psi)

    for _ in 1:n_sub
        copy_k!(snap..., X..., Val(4); ndrange = N)
        _subcycle_device_stage_nd!(ohm_k!, rhs_k!, upd_k!, up_k!, iso_k!, use_upwind, use_iso, iso_a, fields, basis, fac, invs, o, floor_val, Te_val, eta_val, ge, pf, aw, ub, Pe, b0x, b0y, b0z, ch2, damping, dt_sub, X, snap, rhs, post!, hb, pe, vnd, Val(1), sz, N)
        _subcycle_device_stage_nd!(ohm_k!, rhs_k!, upd_k!, up_k!, iso_k!, use_upwind, use_iso, iso_a, fields, basis, fac, invs, o, floor_val, Te_val, eta_val, ge, pf, aw, ub, Pe, b0x, b0y, b0z, ch2, damping, dt_sub, X, snap, rhs, post!, hb, pe, vnd, Val(2), sz, N)
        _subcycle_device_stage_nd!(ohm_k!, rhs_k!, upd_k!, up_k!, iso_k!, use_upwind, use_iso, iso_a, fields, basis, fac, invs, o, floor_val, Te_val, eta_val, ge, pf, aw, ub, Pe, b0x, b0y, b0z, ch2, damping, dt_sub, X, snap, rhs, post!, hb, pe, vnd, Val(3), sz, N)
    end
    ohm_k!(fields.Ex, fields.Ey, fields.Ez, fields.n, ub[1], ub[2], ub[3], fields.Bx, fields.By, fields.Bz, b0x, b0y, b0z, Pe, basis, fac, o.periodic, floor_val, Te_val, eta_val, hb, pe, vnd; ndrange = sz)
    _device_post!(post!, fields)
    return nothing
end

@inline function _subcycle_device_1d_dispatch!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, fl, te, eta, has_b0::Bool, pe::Val{PE}) where {PE}
    if has_b0
        _subcycle_device_1d!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, fl, te, eta, Val(true), pe)
    else
        _subcycle_device_1d!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, fl, te, eta, Val(false), pe)
    end
    return nothing
end

@inline function _subcycle_device_nd_dispatch!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, fl, te, eta, has_b0::Bool, pe::Val{PE}, vnd::Val{ND}) where {PE, ND}
    if has_b0
        _subcycle_device_nd!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, fl, te, eta, Val(true), pe, vnd)
    else
        _subcycle_device_nd!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, fl, te, eta, Val(false), pe, vnd)
    end
    return nothing
end

@noinline function _subcycle_device_impl!(fields::HybridFields{ND}, basis::GLLBasis{P}, geom, dt_macro, n_sub::Int, o, snap, rhs, post!) where {ND, P}
    FTF = eltype(fields.Ex)
    dt_sub = FTF(dt_macro / n_sub)
    floor_val = FTF(o.n_floor)
    Te_val = FTF(o.Te)
    eta_val = FTF(o.eta)
    is_pe = _is_pe_closure(o.electron_model)
    if ND == 1
        has_b0 = !(o.B0_arr isa Nothing)
        if is_pe
            _subcycle_device_1d_dispatch!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, floor_val, Te_val, eta_val, has_b0, Val(true))
        else
            _subcycle_device_1d_dispatch!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, floor_val, Te_val, eta_val, has_b0, Val(false))
        end
    else
        has_b0 = !(o.B0x isa Nothing && o.B0y isa Nothing && o.B0z isa Nothing)
        if is_pe
            _subcycle_device_nd_dispatch!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, floor_val, Te_val, eta_val, has_b0, Val(true), Val(ND))
        else
            _subcycle_device_nd_dispatch!(fields, basis, geom, dt_sub, n_sub, o, snap, rhs, post!, floor_val, Te_val, eta_val, has_b0, Val(false), Val(ND))
        end
    end
    return nothing
end

@inline function subcycle_device!(fields::HybridFields{ND}, basis::GLLBasis{P}, geom, dt_macro, n_sub::Int, o, snap, rhs, post!) where {ND, P}
    return _dispatch_device_or_ka_cpu(
        _subcycle_device_impl!, (fields.Ex, fields.By),
        fields, basis, geom, dt_macro, n_sub, o, snap, rhs, post!
    )
end

# ==============================================================================
# Generic per-node launch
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

# ==============================================================================
# Scale-Selective DG Upwind Faraday Dissipation (1D / 2D / 3D)
#
# Combines:
#   1. Transverse-only DG interface Rusanov flux `(a_face / 2) * phi_face * [[B_1,⊥]]`
#      (acting strictly on dynamic B_1, leaving longitudinal B_1,d and static B_0 untouched),
#   2. Element-local Legendre highest-mode dissipation `-factor * a_d * phi * (c_p * q_p)`
#      for `P >= 3`, modulated by the Persson-Peraire modal smoothness sensor `phi ∈ [phi_floor, 1]`.
#
# Both terms are strictly conservative (`∫ dB_1 dV = 0`), discretely energy-dissipative in
# the GLL mass norm, zero-allocation, and scale hyperbolically as `O(a_d / Δx_d)`.
# ==============================================================================

@inline function _modal_hi_and_sensor(
        U, t, basis::GLLBasis{P}, ::Val{A}, phi_floor::FTF
    ) where {P, FTF, A}
    @inbounds begin
        if P <= 2
            return zero(FTF), one(FTF)
        end
        w = basis.w
        q = basis.modal_hi
        u_mean = zero(FTF)
        for m in 1:P
            u_mean += FTF(w[m]) * U[CartesianIndex(Base.setindex(t, m, A))]
        end
        u_mean *= FTF(0.5)

        c_p = zero(FTF)
        e_tot = zero(FTF)
        for m in 1:P
            um = U[CartesianIndex(Base.setindex(t, m, A))]
            wm = FTF(w[m])
            c_p += wm * FTF(q[m]) * um
            du = um - u_mean
            e_tot += wm * du * du
        end

        s_e = (c_p * c_p) / (e_tot + FTF(1.0e-30))
        p = P - 1
        s_ref = FTF(0.5 / (p * p * p * p))
        phi = clamp(s_e / s_ref, phi_floor, one(FTF))
        return c_p, phi
    end
end

@inline function _upwind_speed_1d_at(
        n, ubx, By, Bz, Pe, B0, Bx_const::FTF, floor_val::FTF, Te_val::FTF, gamma_e::FTF,
        dx_inv::FTF, alpha_w::FTF, ::Val{HB0}, ::Val{PE}, α, ix
    ) where {FTF, HB0, PE}
    @inbounds begin
        n_safe = max(n[α, ix], floor_val)
        inv_n = inv(n_safe)
        b0x = HB0 ? FTF(B0[α, ix, 1]) : zero(FTF)
        b0y = HB0 ? FTF(B0[α, ix, 2]) : zero(FTF)
        b0z = HB0 ? FTF(B0[α, ix, 3]) : zero(FTF)
        bx = Bx_const + b0x
        by = By[α, ix] + b0y
        bz = Bz[α, ix] + b0z
        b2 = bx * bx + by * by + bz * bz
        va2 = b2 * inv_n
        cse2 = PE ? max(gamma_e * Pe[α, ix] * inv_n, zero(FTF)) : max(Te_val, zero(FTF))
        c_fast = sqrt(va2 + cse2)
        w_term = alpha_w > zero(FTF) ? alpha_w * sqrt(b2) * inv_n * FTF(0.25) * dx_inv : zero(FTF)
        return abs(ubx[α, ix]) + c_fast + w_term
    end
end

@inline function _upwind_faraday_1d_at!(
        dBy, dBz, By, Bz, n, ubx, Pe, B0, basis::GLLBasis{P}, fx::FTF, dx_inv::FTF,
        periodic::Bool, Bx_const::FTF, floor_val::FTF, Te_val::FTF, gamma_e::FTF,
        phi_floor::FTF, alpha_w::FTF, hb0::Val{HB0}, cl::Val{CL}, α, ix
    ) where {P, FTF, HB0, CL}
    @inbounds begin
        t = (α, ix)
        Nx = size(By, 2)
        ep = ix < Nx ? ix + 1 : (periodic ? 1 : 0)
        em = ix > 1 ? ix - 1 : (periodic ? Nx : 0)

        # Element-constant characteristic speed at center node (guarantees exact ∫ dB_1 dV = 0
        # and strict discrete energy dissipation for spatially varying speeds)
        a_mid = (P + 1) ÷ 2
        a_elem = _upwind_speed_1d_at(
            n, ubx, By, Bz, Pe, B0, Bx_const, floor_val, Te_val, gamma_e, dx_inv, alpha_w, hb0, cl, a_mid, ix
        )
        c_py, phi_y = _modal_hi_and_sensor(By, t, basis, Val(1), phi_floor)
        c_pz, phi_z = _modal_hi_and_sensor(Bz, t, basis, Val(1), phi_floor)

        # Intra-element highest-mode damping (P >= 3)
        q_a = FTF(basis.modal_hi[α])
        dy_add = -(fx * a_elem * phi_y) * (c_py * q_a)
        dz_add = -(fx * a_elem * phi_z) * (c_pz * q_a)

        # Inter-element Rusanov jump flux on transverse components (By, Bz)
        if α == P && ep > 0
            a_loc = _upwind_speed_1d_at(
                n, ubx, By, Bz, Pe, B0, Bx_const, floor_val, Te_val, gamma_e, dx_inv, alpha_w, hb0, cl, α, ix
            )
            a_ext = _upwind_speed_1d_at(
                n, ubx, By, Bz, Pe, B0, Bx_const, floor_val, Te_val, gamma_e, dx_inv, alpha_w, hb0, cl, 1, ep
            )
            a_face = max(a_loc, a_ext)
            _, phi_y_ext = _modal_hi_and_sensor(By, (1, ep), basis, Val(1), phi_floor)
            _, phi_z_ext = _modal_hi_and_sensor(Bz, (1, ep), basis, Val(1), phi_floor)
            w_fac = fx * FTF(basis.w_inv[P]) * FTF(0.5) * a_face
            dy_add += w_fac * max(phi_y, phi_y_ext) * (By[1, ep] - By[P, ix])
            dz_add += w_fac * max(phi_z, phi_z_ext) * (Bz[1, ep] - Bz[P, ix])
        elseif α == 1 && em > 0
            a_loc = _upwind_speed_1d_at(
                n, ubx, By, Bz, Pe, B0, Bx_const, floor_val, Te_val, gamma_e, dx_inv, alpha_w, hb0, cl, α, ix
            )
            a_ext = _upwind_speed_1d_at(
                n, ubx, By, Bz, Pe, B0, Bx_const, floor_val, Te_val, gamma_e, dx_inv, alpha_w, hb0, cl, P, em
            )
            a_face = max(a_loc, a_ext)
            _, phi_y_ext = _modal_hi_and_sensor(By, (P, em), basis, Val(1), phi_floor)
            _, phi_z_ext = _modal_hi_and_sensor(Bz, (P, em), basis, Val(1), phi_floor)
            w_fac = fx * FTF(basis.w_inv[1]) * FTF(0.5) * a_face
            dy_add += w_fac * max(phi_y, phi_y_ext) * (By[P, em] - By[1, ix])
            dz_add += w_fac * max(phi_z, phi_z_ext) * (Bz[P, em] - Bz[1, ix])
        end

        dBy[α, ix] += dy_add
        dBz[α, ix] += dz_add
    end
    return nothing
end

@kernel function _upwind_faraday_1d_kernel!(
        dBy, dBz, @Const(By), @Const(Bz), @Const(n), @Const(ubx), @Const(Pe), @Const(B0),
        basis::GLLBasis{P}, fx::FTF, dx_inv::FTF, periodic::Bool, Bx_const::FTF,
        floor_val::FTF, Te_val::FTF, gamma_e::FTF, phi_floor::FTF, alpha_w::FTF,
        hb0::Val{HB0}, cl::Val{CL}
    ) where {P, FTF, HB0, CL}
    α, ix = @index(Global, NTuple)
    _upwind_faraday_1d_at!(
        dBy, dBz, By, Bz, n, ubx, Pe, B0, basis, fx, dx_inv, periodic, Bx_const,
        floor_val, Te_val, gamma_e, phi_floor, alpha_w, hb0, cl, α, ix
    )
end

@inline function _upwind_faraday_1d_elem!(
        dBy, dBz, By, Bz, n, ubx, Pe, B0, basis::GLLBasis{P}, fx::FTF, dxi::FTF,
        periodic::Bool, bx0::FTF, fl::FTF, te::FTF, ge::FTF, pf::FTF, aw::FTF,
        hb0::Val{HB0}, cl::Val{CL}, ix::Int, Nx::Int
    ) where {P, FTF, HB0, CL}
    @inbounds begin
        ep = ix < Nx ? ix + 1 : (periodic ? 1 : 0)
        em = ix > 1 ? ix - 1 : (periodic ? Nx : 0)
        a_mid = (P + 1) ÷ 2
        a_elem = _upwind_speed_1d_at(
            n, ubx, By, Bz, Pe, B0, bx0, fl, te, ge, dxi, aw, hb0, cl, a_mid, ix
        )
        c_py, phi_y = _modal_hi_and_sensor(By, (1, ix), basis, Val(1), pf)
        c_pz, phi_z = _modal_hi_and_sensor(Bz, (1, ix), basis, Val(1), pf)

        for α in 1:P
            q_a = FTF(basis.modal_hi[α])
            dy_add = -(fx * a_elem * phi_y) * (c_py * q_a)
            dz_add = -(fx * a_elem * phi_z) * (c_pz * q_a)
            if α == P && ep > 0
                a_loc = _upwind_speed_1d_at(
                    n, ubx, By, Bz, Pe, B0, bx0, fl, te, ge, dxi, aw, hb0, cl, α, ix
                )
                a_ext = _upwind_speed_1d_at(
                    n, ubx, By, Bz, Pe, B0, bx0, fl, te, ge, dxi, aw, hb0, cl, 1, ep
                )
                a_face = max(a_loc, a_ext)
                _, phi_y_ext = _modal_hi_and_sensor(By, (1, ep), basis, Val(1), pf)
                _, phi_z_ext = _modal_hi_and_sensor(Bz, (1, ep), basis, Val(1), pf)
                w_fac = fx * FTF(basis.w_inv[P]) * FTF(0.5) * a_face
                dy_add += w_fac * max(phi_y, phi_y_ext) * (By[1, ep] - By[P, ix])
                dz_add += w_fac * max(phi_z, phi_z_ext) * (Bz[1, ep] - Bz[P, ix])
            elseif α == 1 && em > 0
                a_loc = _upwind_speed_1d_at(
                    n, ubx, By, Bz, Pe, B0, bx0, fl, te, ge, dxi, aw, hb0, cl, α, ix
                )
                a_ext = _upwind_speed_1d_at(
                    n, ubx, By, Bz, Pe, B0, bx0, fl, te, ge, dxi, aw, hb0, cl, P, em
                )
                a_face = max(a_loc, a_ext)
                _, phi_y_ext = _modal_hi_and_sensor(By, (P, em), basis, Val(1), pf)
                _, phi_z_ext = _modal_hi_and_sensor(Bz, (P, em), basis, Val(1), pf)
                w_fac = fx * FTF(basis.w_inv[1]) * FTF(0.5) * a_face
                dy_add += w_fac * max(phi_y, phi_y_ext) * (By[P, em] - By[1, ix])
                dz_add += w_fac * max(phi_z, phi_z_ext) * (Bz[P, em] - Bz[1, ix])
            end
            dBy[α, ix] += dy_add
            dBz[α, ix] += dz_add
        end
    end
    return nothing
end

@noinline function _run_upwind_faraday_1d_host!(
        dBy, dBz, By, Bz, n, ubx, Pe, B0, basis::GLLBasis{P}, fx::FTF, dxi::FTF,
        periodic::Bool, bx0::FTF, fl::FTF, te::FTF, ge::FTF, pf::FTF, aw::FTF,
        hb0::Val{HB0}, cl::Val{CL}
    ) where {P, FTF, HB0, CL}
    Nx = size(By, 2)
    if length(dBy) >= _MIN_FIELD_BATCH
        @_cpu_batch for ix in 1:Nx
            _upwind_faraday_1d_elem!(dBy, dBz, By, Bz, n, ubx, Pe, B0, basis, fx, dxi, periodic, bx0, fl, te, ge, pf, aw, hb0, cl, ix, Nx)
        end
    else
        for ix in 1:Nx
            _upwind_faraday_1d_elem!(dBy, dBz, By, Bz, n, ubx, Pe, B0, basis, fx, dxi, periodic, bx0, fl, te, ge, pf, aw, hb0, cl, ix, Nx)
        end
    end
    return nothing
end

@noinline function _run_upwind_faraday_1d_device!(
        dBy, dBz, By, Bz, n, ubx, Pe, B0, basis::GLLBasis{P}, fx::FTF, dxi::FTF,
        periodic::Bool, bx0::FTF, fl::FTF, te::FTF, ge::FTF, pf::FTF, aw::FTF,
        hb0::Val{HB0}, cl::Val{CL}
    ) where {P, FTF, HB0, CL}
    _upwind_faraday_1d_kernel!(get_backend(dBy))(
        dBy, dBz, By, Bz, n, ubx, Pe, B0, basis, fx, dxi,
        periodic, bx0, fl, te, ge, pf, aw, hb0, cl; ndrange = size(dBy)
    )
    return nothing
end

@inline function _run_upwind_faraday_1d!(
        dBy, dBz, By, Bz, n, ubx, Pe, B0, basis::GLLBasis{P}, fx::FTF, dxi::FTF,
        periodic::Bool, bx0::FTF, fl::FTF, te::FTF, ge::FTF, pf::FTF, aw::FTF,
        hb0::Val{HB0}, cl::Val{CL}, use_host::Bool
    ) where {P, FTF, HB0, CL}
    if use_host
        return _run_upwind_faraday_1d_host!(dBy, dBz, By, Bz, n, ubx, Pe, B0, basis, fx, dxi, periodic, bx0, fl, te, ge, pf, aw, hb0, cl)
    else
        return _dispatch_device_or_ka_cpu(
            _run_upwind_faraday_1d_device!, (dBy, By),
            dBy, dBz, By, Bz, n, ubx, Pe, B0, basis, fx, dxi, periodic, bx0, fl, te, ge, pf, aw, hb0, cl
        )
    end
end

function add_upwind_faraday_1d!(
        dBy, dBz, fields, basis::GLLBasis{P}, dx_inv::Real;
        periodic::Bool = true, Te::Real = 0.0, gamma_e::Real = 5 / 3, n_floor::Real = 1.0e-4,
        electron_model::Union{Symbol, Val} = :isothermal, B0_arr = nothing, u_bulk = nothing,
        phi_floor::Real = 0.1, alpha_w::Real = 0.0, use_host::Bool = parent(dBy) isa Array
    ) where {P}
    FTF = eltype(dBy)
    fx = FTF(2 * dx_inv)
    dxi = FTF(dx_inv)
    bx0 = FTF(fields.Bx)
    fl = FTF(n_floor)
    te = FTF(Te)
    ge = FTF(gamma_e)
    pf = FTF(phi_floor)
    aw = FTF(alpha_w)
    ubx = u_bulk === nothing ? fields.ux : u_bulk[1]
    is_pe = _is_pe_closure(electron_model)
    Pe = is_pe ? fields.Pe : fields.n
    B0 = B0_arr === nothing ? fields.n : B0_arr
    has_b0 = !(B0_arr isa Nothing)

    if has_b0
        if is_pe
            _run_upwind_faraday_1d!(dBy, dBz, fields.By, fields.Bz, fields.n, ubx, Pe, B0, basis, fx, dxi, periodic, bx0, fl, te, ge, pf, aw, Val(true), Val(true), use_host)
        else
            _run_upwind_faraday_1d!(dBy, dBz, fields.By, fields.Bz, fields.n, ubx, Pe, B0, basis, fx, dxi, periodic, bx0, fl, te, ge, pf, aw, Val(true), Val(false), use_host)
        end
    else
        if is_pe
            _run_upwind_faraday_1d!(dBy, dBz, fields.By, fields.Bz, fields.n, ubx, Pe, B0, basis, fx, dxi, periodic, bx0, fl, te, ge, pf, aw, Val(false), Val(true), use_host)
        else
            _run_upwind_faraday_1d!(dBy, dBz, fields.By, fields.Bz, fields.n, ubx, Pe, B0, basis, fx, dxi, periodic, bx0, fl, te, ge, pf, aw, Val(false), Val(false), use_host)
        end
    end
    return nothing
end

@inline function _upwind_speed_nd_at(
        n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
        basis::GLLBasis{P}, fac, periodic::NTuple{ND, Bool},
        floor_val::FTF, Te_val::FTF, gamma_e::FTF, inv_hd::FTF, alpha_w::FTF,
        ::Val{HB0}, ::Val{PE}, nd::Val{ND}, ::Val{A}, t
    ) where {P, FTF, HB0, PE, ND, A}
    @inbounds begin
        I = CartesianIndex(t)
        n_val = n[I]
        w_hall = n_val > zero(FTF) ? FTF(n_val / (n_val * n_val + floor_val)) : zero(FTF)
        b0x = HB0 ? FTF(B0x[I]) : zero(FTF)
        b0y = HB0 ? FTF(B0y[I]) : zero(FTF)
        b0z = HB0 ? FTF(B0z[I]) : zero(FTF)
        bx = Bx[I] + b0x
        by = By[I] + b0y
        bz = Bz[I] + b0z
        b2 = bx * bx + by * by + bz * bz
        va2 = b2 * w_hall
        cse2 = PE ? max(gamma_e * Pe[I] * w_hall, zero(FTF)) : max(Te_val, zero(FTF))
        c_fast = sqrt(va2 + cse2)

        # Electron bulk speed along axis A: u_{e,A} = u_{i,A} - J_A * w_hall
        px = _axis_periodic(periodic, Val(1))
        py = _axis_periodic(periodic, Val(2))
        if A == 1
            j_d = ND == 3 ?
                (_sbp_at(Bz, t, basis, fac[2], py, nd, Val(2)) - _sbp_at(By, t, basis, fac[3], _axis_periodic(periodic, Val(3)), nd, Val(3))) :
                _sbp_at(Bz, t, basis, fac[2], py, nd, Val(2))
            u_e = ubx[I] - j_d * w_hall
        elseif A == 2
            j_d = ND == 3 ?
                (_sbp_at(Bx, t, basis, fac[3], _axis_periodic(periodic, Val(3)), nd, Val(3)) - _sbp_at(Bz, t, basis, fac[1], px, nd, Val(1))) :
                -_sbp_at(Bz, t, basis, fac[1], px, nd, Val(1))
            u_e = uby[I] - j_d * w_hall
        else
            j_d = _sbp_at(By, t, basis, fac[1], px, nd, Val(1)) - _sbp_at(Bx, t, basis, fac[2], py, nd, Val(2))
            u_e = ubz[I] - j_d * w_hall
        end

        w_term = alpha_w > zero(FTF) ? alpha_w * sqrt(b2) * w_hall * FTF(0.25) * inv_hd : zero(FTF)
        return abs(u_e) + c_fast + w_term
    end
end

@inline function _upwind_axis_speeds(
        t, basis::GLLBasis{P}, periodic::NTuple{ND, Bool},
        n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
        fac, floor_val::FTF, Te_val::FTF, gamma_e::FTF, inv_hd::FTF, alpha_w::FTF,
        hb0::Val{HB0}, cl::Val{CL}, nd::Val{ND}, ax::Val{A}, Ne::Int
    ) where {P, FTF, HB0, CL, ND, A}
    a = t[A]
    e = t[ND + A]
    per_ax = _axis_periodic(periodic, ax)
    ep = e < Ne ? e + 1 : (per_ax ? 1 : 0)
    em = e > 1 ? e - 1 : (per_ax ? Ne : 0)

    a_mid = (P + 1) ÷ 2
    t_mid = Base.setindex(t, a_mid, A)
    a_elem = _upwind_speed_nd_at(
        n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic,
        floor_val, Te_val, gamma_e, inv_hd, alpha_w, hb0, cl, nd, ax, t_mid
    )

    if a == P && ep > 0
        a_loc = _upwind_speed_nd_at(
            n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic,
            floor_val, Te_val, gamma_e, inv_hd, alpha_w, hb0, cl, nd, ax, t
        )
        t_ext = Base.setindex(Base.setindex(t, 1, A), ep, ND + A)
        a_ext = _upwind_speed_nd_at(
            n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic,
            floor_val, Te_val, gamma_e, inv_hd, alpha_w, hb0, cl, nd, ax, t_ext
        )
        return a_elem, max(a_loc, a_ext), t_ext, true, false
    elseif a == 1 && em > 0
        a_loc = _upwind_speed_nd_at(
            n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic,
            floor_val, Te_val, gamma_e, inv_hd, alpha_w, hb0, cl, nd, ax, t
        )
        t_ext = Base.setindex(Base.setindex(t, P, A), em, ND + A)
        a_ext = _upwind_speed_nd_at(
            n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic,
            floor_val, Te_val, gamma_e, inv_hd, alpha_w, hb0, cl, nd, ax, t_ext
        )
        return a_elem, max(a_loc, a_ext), t_ext, false, true
    end
    return a_elem, zero(FTF), t, false, false
end

@inline function _upwind_axis_diff(
        U, t, t_ext, has_p::Bool, has_m::Bool, a_elem::FTF, a_face::FTF,
        basis::GLLBasis{P}, factor::FTF, phi_floor::FTF, ax::Val{A}
    ) where {P, FTF, A}
    @inbounds begin
        a = t[A]
        c_p, phi_int = _modal_hi_and_sensor(U, t, basis, ax, phi_floor)
        du = -(factor * a_elem * phi_int) * (c_p * FTF(basis.modal_hi[a]))
        if has_p
            _, phi_ext = _modal_hi_and_sensor(U, t_ext, basis, ax, phi_floor)
            du += factor * FTF(basis.w_inv[P]) * FTF(0.5) * a_face * max(phi_int, phi_ext) *
                (U[CartesianIndex(t_ext)] - U[CartesianIndex(t)])
        elseif has_m
            _, phi_ext = _modal_hi_and_sensor(U, t_ext, basis, ax, phi_floor)
            du += factor * FTF(basis.w_inv[1]) * FTF(0.5) * a_face * max(phi_int, phi_ext) *
                (U[CartesianIndex(t_ext)] - U[CartesianIndex(t)])
        end
        return du
    end
end

@inline function _upwind_faraday_nd_at!(
        dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, B0x, B0y, B0z, Pe,
        basis::GLLBasis{P}, fac, invs, periodic::NTuple{ND, Bool},
        floor_val::FTF, Te_val::FTF, gamma_e::FTF, phi_floor::FTF, alpha_w::FTF,
        hb0::Val{HB0}, cl::Val{CL}, nd::Val{ND}, I
    ) where {P, FTF, HB0, CL, ND}
    @inbounds begin
        t = Tuple(I)
        vx, vy = Val(1), Val(2)

        # Axis x: evaluate speeds once, apply to transverse (By, Bz)
        ax_elem, ax_face, tx_ext, x_hp, x_hm = _upwind_axis_speeds(
            t, basis, periodic, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
            fac, floor_val, Te_val, gamma_e, invs[1], alpha_w, hb0, cl, nd, vx, size(By, ND + 1)
        )
        dby_x = _upwind_axis_diff(By, t, tx_ext, x_hp, x_hm, ax_elem, ax_face, basis, fac[1], phi_floor, vx)
        dbz_x = _upwind_axis_diff(Bz, t, tx_ext, x_hp, x_hm, ax_elem, ax_face, basis, fac[1], phi_floor, vx)

        # Axis y: evaluate speeds once, apply to transverse (Bx, Bz)
        ay_elem, ay_face, ty_ext, y_hp, y_hm = _upwind_axis_speeds(
            t, basis, periodic, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
            fac, floor_val, Te_val, gamma_e, invs[2], alpha_w, hb0, cl, nd, vy, size(Bx, ND + 2)
        )
        dbx_y = _upwind_axis_diff(Bx, t, ty_ext, y_hp, y_hm, ay_elem, ay_face, basis, fac[2], phi_floor, vy)
        dbz_y = _upwind_axis_diff(Bz, t, ty_ext, y_hp, y_hm, ay_elem, ay_face, basis, fac[2], phi_floor, vy)

        if ND == 3
            vz = Val(3)
            az_elem, az_face, tz_ext, z_hp, z_hm = _upwind_axis_speeds(
                t, basis, periodic, n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
                fac, floor_val, Te_val, gamma_e, invs[3], alpha_w, hb0, cl, nd, vz, size(Bx, ND + 3)
            )
            dbx_z = _upwind_axis_diff(Bx, t, tz_ext, z_hp, z_hm, az_elem, az_face, basis, fac[3], phi_floor, vz)
            dby_z = _upwind_axis_diff(By, t, tz_ext, z_hp, z_hm, az_elem, az_face, basis, fac[3], phi_floor, vz)
            dBx[I] += dbx_y + dbx_z
            dBy[I] += dby_x + dby_z
            dBz[I] += dbz_x + dbz_y
        else
            dBx[I] += dbx_y
            dBy[I] += dby_x
            dBz[I] += dbz_x + dbz_y
        end
    end
    return nothing
end

@kernel function _upwind_faraday_nd_kernel!(
        dBx, dBy, dBz, @Const(Bx), @Const(By), @Const(Bz), @Const(n),
        @Const(ubx), @Const(uby), @Const(ubz), @Const(B0x), @Const(B0y), @Const(B0z), @Const(Pe),
        basis::GLLBasis{P}, fac, invs, periodic::NTuple{ND, Bool},
        floor_val::FTF, Te_val::FTF, gamma_e::FTF, phi_floor::FTF, alpha_w::FTF,
        hb0::Val{HB0}, cl::Val{CL}, nd::Val{ND}
    ) where {P, FTF, HB0, CL, ND}
    I = @index(Global, Cartesian)
    _upwind_faraday_nd_at!(
        dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, B0x, B0y, B0z, Pe,
        basis, fac, invs, periodic, floor_val, Te_val, gamma_e, phi_floor, alpha_w, hb0, cl, nd, I
    )
end

@inline function _upwind_face_nd(
        t, a::Int, e::Int, Ne::Int, per_ax::Bool,
        basis::GLLBasis{P}, periodic::NTuple{ND, Bool},
        n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe,
        fac, floor_val::FTF, Te_val::FTF, gamma_e::FTF, inv_hd::FTF, alpha_w::FTF,
        hb0::Val{HB0}, cl::Val{CL}, nd::Val{ND}, ax::Val{A}
    ) where {P, FTF, HB0, CL, ND, A}
    ep = e < Ne ? e + 1 : (per_ax ? 1 : 0)
    em = e > 1 ? e - 1 : (per_ax ? Ne : 0)
    if a == P && ep > 0
        a_loc = _upwind_speed_nd_at(
            n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic,
            floor_val, Te_val, gamma_e, inv_hd, alpha_w, hb0, cl, nd, ax, t
        )
        t_ext = Base.setindex(Base.setindex(t, 1, A), ep, ND + A)
        a_ext = _upwind_speed_nd_at(
            n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic,
            floor_val, Te_val, gamma_e, inv_hd, alpha_w, hb0, cl, nd, ax, t_ext
        )
        return max(a_loc, a_ext), t_ext, true, false
    elseif a == 1 && em > 0
        a_loc = _upwind_speed_nd_at(
            n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic,
            floor_val, Te_val, gamma_e, inv_hd, alpha_w, hb0, cl, nd, ax, t
        )
        t_ext = Base.setindex(Base.setindex(t, P, A), em, ND + A)
        a_ext = _upwind_speed_nd_at(
            n, ubx, uby, ubz, Bx, By, Bz, B0x, B0y, B0z, Pe, basis, fac, periodic,
            floor_val, Te_val, gamma_e, inv_hd, alpha_w, hb0, cl, nd, ax, t_ext
        )
        return max(a_loc, a_ext), t_ext, false, true
    end
    return zero(FTF), t, false, false
end

@inline function _upwind_axis_diff_pre(
        U, t, t_ext, has_p::Bool, has_m::Bool, a_elem::FTF, a_face::FTF,
        c_p::FTF, phi_int::FTF, basis::GLLBasis{P}, factor::FTF, phi_floor::FTF, ax::Val{A}
    ) where {P, FTF, A}
    @inbounds begin
        a = t[A]
        du = -(factor * a_elem * phi_int) * (c_p * FTF(basis.modal_hi[a]))
        if has_p
            _, phi_ext = _modal_hi_and_sensor(U, t_ext, basis, ax, phi_floor)
            du += factor * FTF(basis.w_inv[P]) * FTF(0.5) * a_face * max(phi_int, phi_ext) *
                (U[CartesianIndex(t_ext)] - U[CartesianIndex(t)])
        elseif has_m
            _, phi_ext = _modal_hi_and_sensor(U, t_ext, basis, ax, phi_floor)
            du += factor * FTF(basis.w_inv[1]) * FTF(0.5) * a_face * max(phi_int, phi_ext) *
                (U[CartesianIndex(t_ext)] - U[CartesianIndex(t)])
        end
        return du
    end
end

@noinline function _upwind_faraday_2d_elem!(
        dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe,
        basis::GLLBasis{P}, fac, invs, periodic::NTuple{2, Bool},
        fl::FTF, te::FTF, ge::FTF, pf::FTF, aw::FTF,
        hb0::Val{HB0}, cl::Val{CL}, e::Int, Nx::Int, Ny::Int
    ) where {P, FTF, HB0, CL}
    @inbounds begin
        ex = (e - 1) % Nx + 1
        ey = (e - 1) ÷ Nx + 1
        vx, vy = Val(1), Val(2)
        nd = Val(2)
        a_mid = (P + 1) ÷ 2
        px = periodic[1]
        py = periodic[2]

        ax_e = MVector{P, FTF}(undef)
        cpy_x = MVector{P, FTF}(undef); phiy_x = MVector{P, FTF}(undef)
        cpz_x = MVector{P, FTF}(undef); phiz_x = MVector{P, FTF}(undef)
        for ay in 1:P
            t_mid = (a_mid, ay, ex, ey)
            ax_e[ay] = _upwind_speed_nd_at(n, ubx, uby, ubz, Bx, By, Bz, b0x, b0y, b0z, Pe, basis, fac, periodic, fl, te, ge, invs[1], aw, hb0, cl, nd, vx, t_mid)
            cpy_x[ay], phiy_x[ay] = _modal_hi_and_sensor(By, t_mid, basis, vx, pf)
            cpz_x[ay], phiz_x[ay] = _modal_hi_and_sensor(Bz, t_mid, basis, vx, pf)
        end

        ay_e = MVector{P, FTF}(undef)
        cpx_y = MVector{P, FTF}(undef); phix_y = MVector{P, FTF}(undef)
        cpz_y = MVector{P, FTF}(undef); phiz_y = MVector{P, FTF}(undef)
        for ax in 1:P
            t_mid = (ax, a_mid, ex, ey)
            ay_e[ax] = _upwind_speed_nd_at(n, ubx, uby, ubz, Bx, By, Bz, b0x, b0y, b0z, Pe, basis, fac, periodic, fl, te, ge, invs[2], aw, hb0, cl, nd, vy, t_mid)
            cpx_y[ax], phix_y[ax] = _modal_hi_and_sensor(Bx, t_mid, basis, vy, pf)
            cpz_y[ax], phiz_y[ax] = _modal_hi_and_sensor(Bz, t_mid, basis, vy, pf)
        end

        for ay in 1:P, ax in 1:P
            t = (ax, ay, ex, ey)
            I = CartesianIndex(t)
            ax_face, tx_ext, x_hp, x_hm = _upwind_face_nd(
                t, ax, ex, Nx, px, basis, periodic, n, ubx, uby, ubz, Bx, By, Bz, b0x, b0y, b0z, Pe,
                fac, fl, te, ge, invs[1], aw, hb0, cl, nd, vx
            )
            dby_x = _upwind_axis_diff_pre(By, t, tx_ext, x_hp, x_hm, ax_e[ay], ax_face, cpy_x[ay], phiy_x[ay], basis, fac[1], pf, vx)
            dbz_x = _upwind_axis_diff_pre(Bz, t, tx_ext, x_hp, x_hm, ax_e[ay], ax_face, cpz_x[ay], phiz_x[ay], basis, fac[1], pf, vx)

            ay_face, ty_ext, y_hp, y_hm = _upwind_face_nd(
                t, ay, ey, Ny, py, basis, periodic, n, ubx, uby, ubz, Bx, By, Bz, b0x, b0y, b0z, Pe,
                fac, fl, te, ge, invs[2], aw, hb0, cl, nd, vy
            )
            dbx_y = _upwind_axis_diff_pre(Bx, t, ty_ext, y_hp, y_hm, ay_e[ax], ay_face, cpx_y[ax], phix_y[ax], basis, fac[2], pf, vy)
            dbz_y = _upwind_axis_diff_pre(Bz, t, ty_ext, y_hp, y_hm, ay_e[ax], ay_face, cpz_y[ax], phiz_y[ax], basis, fac[2], pf, vy)

            dBx[I] += dbx_y
            dBy[I] += dby_x
            dBz[I] += dbz_x + dbz_y
        end
    end
    return nothing
end

@noinline function _upwind_faraday_3d_elem!(
        dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe,
        basis::GLLBasis{P}, fac, invs, periodic::NTuple{3, Bool},
        fl::FTF, te::FTF, ge::FTF, pf::FTF, aw::FTF,
        hb0::Val{HB0}, cl::Val{CL}, e::Int, Nx::Int, Ny::Int, Nz::Int, Nxy::Int
    ) where {P, FTF, HB0, CL}
    @inbounds begin
        ez = (e - 1) ÷ Nxy + 1
        rem = (e - 1) % Nxy
        ex = rem % Nx + 1
        ey = rem ÷ Nx + 1
        vx, vy, vz = Val(1), Val(2), Val(3)
        nd = Val(3)
        a_mid = (P + 1) ÷ 2
        px, py, pz = periodic

        ax_e = MMatrix{P, P, FTF}(undef)
        cpy_x = MMatrix{P, P, FTF}(undef); phiy_x = MMatrix{P, P, FTF}(undef)
        cpz_x = MMatrix{P, P, FTF}(undef); phiz_x = MMatrix{P, P, FTF}(undef)
        for az in 1:P, ay in 1:P
            t_mid = (a_mid, ay, az, ex, ey, ez)
            ax_e[ay, az] = _upwind_speed_nd_at(n, ubx, uby, ubz, Bx, By, Bz, b0x, b0y, b0z, Pe, basis, fac, periodic, fl, te, ge, invs[1], aw, hb0, cl, nd, vx, t_mid)
            cpy_x[ay, az], phiy_x[ay, az] = _modal_hi_and_sensor(By, t_mid, basis, vx, pf)
            cpz_x[ay, az], phiz_x[ay, az] = _modal_hi_and_sensor(Bz, t_mid, basis, vx, pf)
        end

        ay_e = MMatrix{P, P, FTF}(undef)
        cpx_y = MMatrix{P, P, FTF}(undef); phix_y = MMatrix{P, P, FTF}(undef)
        cpz_y = MMatrix{P, P, FTF}(undef); phiz_y = MMatrix{P, P, FTF}(undef)
        for az in 1:P, ax in 1:P
            t_mid = (ax, a_mid, az, ex, ey, ez)
            ay_e[ax, az] = _upwind_speed_nd_at(n, ubx, uby, ubz, Bx, By, Bz, b0x, b0y, b0z, Pe, basis, fac, periodic, fl, te, ge, invs[2], aw, hb0, cl, nd, vy, t_mid)
            cpx_y[ax, az], phix_y[ax, az] = _modal_hi_and_sensor(Bx, t_mid, basis, vy, pf)
            cpz_y[ax, az], phiz_y[ax, az] = _modal_hi_and_sensor(Bz, t_mid, basis, vy, pf)
        end

        az_e = MMatrix{P, P, FTF}(undef)
        cpx_z = MMatrix{P, P, FTF}(undef); phix_z = MMatrix{P, P, FTF}(undef)
        cpy_z = MMatrix{P, P, FTF}(undef); phiy_z = MMatrix{P, P, FTF}(undef)
        for ay in 1:P, ax in 1:P
            t_mid = (ax, ay, a_mid, ex, ey, ez)
            az_e[ax, ay] = _upwind_speed_nd_at(n, ubx, uby, ubz, Bx, By, Bz, b0x, b0y, b0z, Pe, basis, fac, periodic, fl, te, ge, invs[3], aw, hb0, cl, nd, vz, t_mid)
            cpx_z[ax, ay], phix_z[ax, ay] = _modal_hi_and_sensor(Bx, t_mid, basis, vz, pf)
            cpy_z[ax, ay], phiy_z[ax, ay] = _modal_hi_and_sensor(By, t_mid, basis, vz, pf)
        end

        for az in 1:P, ay in 1:P, ax in 1:P
            t = (ax, ay, az, ex, ey, ez)
            I = CartesianIndex(t)
            ax_face, tx_ext, x_hp, x_hm = _upwind_face_nd(
                t, ax, ex, Nx, px, basis, periodic, n, ubx, uby, ubz, Bx, By, Bz, b0x, b0y, b0z, Pe,
                fac, fl, te, ge, invs[1], aw, hb0, cl, nd, vx
            )
            dby_x = _upwind_axis_diff_pre(By, t, tx_ext, x_hp, x_hm, ax_e[ay, az], ax_face, cpy_x[ay, az], phiy_x[ay, az], basis, fac[1], pf, vx)
            dbz_x = _upwind_axis_diff_pre(Bz, t, tx_ext, x_hp, x_hm, ax_e[ay, az], ax_face, cpz_x[ay, az], phiz_x[ay, az], basis, fac[1], pf, vx)

            ay_face, ty_ext, y_hp, y_hm = _upwind_face_nd(
                t, ay, ey, Ny, py, basis, periodic, n, ubx, uby, ubz, Bx, By, Bz, b0x, b0y, b0z, Pe,
                fac, fl, te, ge, invs[2], aw, hb0, cl, nd, vy
            )
            dbx_y = _upwind_axis_diff_pre(Bx, t, ty_ext, y_hp, y_hm, ay_e[ax, az], ay_face, cpx_y[ax, az], phix_y[ax, az], basis, fac[2], pf, vy)
            dbz_y = _upwind_axis_diff_pre(Bz, t, ty_ext, y_hp, y_hm, ay_e[ax, az], ay_face, cpz_y[ax, az], phiz_y[ax, az], basis, fac[2], pf, vy)

            az_face, tz_ext, z_hp, z_hm = _upwind_face_nd(
                t, az, ez, Nz, pz, basis, periodic, n, ubx, uby, ubz, Bx, By, Bz, b0x, b0y, b0z, Pe,
                fac, fl, te, ge, invs[3], aw, hb0, cl, nd, vz
            )
            dbx_z = _upwind_axis_diff_pre(Bx, t, tz_ext, z_hp, z_hm, az_e[ax, ay], az_face, cpx_z[ax, ay], phix_z[ax, ay], basis, fac[3], pf, vz)
            dby_z = _upwind_axis_diff_pre(By, t, tz_ext, z_hp, z_hm, az_e[ax, ay], az_face, cpy_z[ax, ay], phiy_z[ax, ay], basis, fac[3], pf, vz)

            dBx[I] += dbx_y + dbx_z
            dBy[I] += dby_x + dby_z
            dBz[I] += dbz_x + dbz_y
        end
    end
    return nothing
end

@inline function _upwind_faraday_2d_elem_packed!(
        dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe, p, e::Int
    )
    basis, fac, invs, periodic, fl, te, ge, pf, aw, hb0, cl, Nx, Ny = p
    return _upwind_faraday_2d_elem!(
        dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe,
        basis, fac, invs, periodic, fl, te, ge, pf, aw, hb0, cl, e, Nx, Ny
    )
end

@inline function _upwind_faraday_3d_elem_packed!(
        dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe, p, e::Int
    )
    basis, fac, invs, periodic, fl, te, ge, pf, aw, hb0, cl, Nx, Ny, Nz, Nxy = p
    return _upwind_faraday_3d_elem!(
        dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe,
        basis, fac, invs, periodic, fl, te, ge, pf, aw, hb0, cl, e, Nx, Ny, Nz, Nxy
    )
end

@noinline function _run_upwind_faraday_nd_host!(
        dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe,
        basis::GLLBasis{P}, fac, invs, periodic::NTuple{ND, Bool},
        fl::FTF, te::FTF, ge::FTF, pf::FTF, aw::FTF,
        hb0::Val{HB0}, cl::Val{CL}, nd::Val{ND}
    ) where {P, FTF, HB0, CL, ND}
    len = length(dBx)
    if ND == 2
        Nx = size(dBx, 3); Ny = size(dBx, 4)
        Ne_tot = Nx * Ny
        if len >= _MIN_FIELD_BATCH
            p2 = (basis, fac, invs, periodic, fl, te, ge, pf, aw, hb0, cl, Nx, Ny)
            @_cpu_batch for e in 1:Ne_tot
                _upwind_faraday_2d_elem_packed!(dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe, p2, e)
            end
        else
            for e in 1:Ne_tot
                _upwind_faraday_2d_elem!(dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe, basis, fac, invs, periodic, fl, te, ge, pf, aw, hb0, cl, e, Nx, Ny)
            end
        end
    else
        Nx = size(dBx, 4); Ny = size(dBx, 5); Nz = size(dBx, 6)
        Nxy = Nx * Ny
        Ne_tot = Nxy * Nz
        if len >= _MIN_FIELD_BATCH
            p3 = (basis, fac, invs, periodic, fl, te, ge, pf, aw, hb0, cl, Nx, Ny, Nz, Nxy)
            @_cpu_batch for e in 1:Ne_tot
                _upwind_faraday_3d_elem_packed!(dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe, p3, e)
            end
        else
            for e in 1:Ne_tot
                _upwind_faraday_3d_elem!(dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe, basis, fac, invs, periodic, fl, te, ge, pf, aw, hb0, cl, e, Nx, Ny, Nz, Nxy)
            end
        end
    end
    return nothing
end

@noinline function _run_upwind_faraday_nd_device!(
        dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe,
        basis::GLLBasis{P}, fac, invs, periodic::NTuple{ND, Bool},
        fl::FTF, te::FTF, ge::FTF, pf::FTF, aw::FTF,
        hb0::Val{HB0}, cl::Val{CL}, nd::Val{ND}
    ) where {P, FTF, HB0, CL, ND}
    _upwind_faraday_nd_kernel!(get_backend(dBx))(
        dBx, dBy, dBz, Bx, By, Bz, n,
        ubx, uby, ubz, b0x, b0y, b0z, Pe, basis, fac, invs, periodic,
        fl, te, ge, pf, aw, hb0, cl, nd; ndrange = size(dBx)
    )
    return nothing
end

@inline function _run_upwind_faraday_nd!(
        dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe,
        basis::GLLBasis{P}, fac, invs, periodic::NTuple{ND, Bool},
        fl::FTF, te::FTF, ge::FTF, pf::FTF, aw::FTF,
        hb0::Val{HB0}, cl::Val{CL}, nd::Val{ND}, use_host::Bool
    ) where {P, FTF, HB0, CL, ND}
    if use_host
        return _run_upwind_faraday_nd_host!(
            dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe,
            basis, fac, invs, periodic, fl, te, ge, pf, aw, hb0, cl, nd
        )
    else
        return _dispatch_device_or_ka_cpu(
            _run_upwind_faraday_nd_device!, (dBx, Bx),
            dBx, dBy, dBz, Bx, By, Bz, n, ubx, uby, ubz, b0x, b0y, b0z, Pe,
            basis, fac, invs, periodic, fl, te, ge, pf, aw, hb0, cl, nd
        )
    end
end

@inline function _iso_upwind_axis_at(
        U, t, basis::GLLBasis{P}, inv_h::FTF, alpha::FTF, periodic::Bool, ::Val{ND}, ::Val{A}
    ) where {P, FTF, ND, A}
    @inbounds begin
        a = t[A]
        e = t[ND + A]
        Ne = size(U, ND + A)
        du = zero(FTF)
        if a == P
            ep = e < Ne ? e + 1 : (periodic ? 1 : 0)
            if ep > 0
                t_ext = Base.setindex(Base.setindex(t, 1, A), ep, ND + A)
                du += alpha * inv_h * FTF(basis.w_inv[P]) * (U[CartesianIndex(t_ext)] - U[CartesianIndex(t)])
            end
        end
        if a == 1
            em = e > 1 ? e - 1 : (periodic ? Ne : 0)
            if em > 0
                t_ext = Base.setindex(Base.setindex(t, P, A), em, ND + A)
                du += alpha * inv_h * FTF(basis.w_inv[1]) * (U[CartesianIndex(t_ext)] - U[CartesianIndex(t)])
            end
        end
        return du
    end
end

@inline function _iso_upwind_faraday_nd_at!(
        dBx, dBy, dBz, Bx, By, Bz,
        basis::GLLBasis{P}, invs, periodic::NTuple{ND, Bool}, alpha::FTF, nd::Val{ND}, I
    ) where {P, FTF, ND}
    @inbounds begin
        t = Tuple(I)
        vx, vy = Val(1), Val(2)
        px = _axis_periodic(periodic, vx)
        py = _axis_periodic(periodic, vy)
        dbx = _iso_upwind_axis_at(Bx, t, basis, invs[1], alpha, px, nd, vx) +
            _iso_upwind_axis_at(Bx, t, basis, invs[2], alpha, py, nd, vy)
        dby = _iso_upwind_axis_at(By, t, basis, invs[1], alpha, px, nd, vx) +
            _iso_upwind_axis_at(By, t, basis, invs[2], alpha, py, nd, vy)
        dbz = _iso_upwind_axis_at(Bz, t, basis, invs[1], alpha, px, nd, vx) +
            _iso_upwind_axis_at(Bz, t, basis, invs[2], alpha, py, nd, vy)
        if ND == 3
            vz = Val(3)
            pz = _axis_periodic(periodic, vz)
            dbx += _iso_upwind_axis_at(Bx, t, basis, invs[3], alpha, pz, nd, vz)
            dby += _iso_upwind_axis_at(By, t, basis, invs[3], alpha, pz, nd, vz)
            dbz += _iso_upwind_axis_at(Bz, t, basis, invs[3], alpha, pz, nd, vz)
        end
        dBx[I] += dbx
        dBy[I] += dby
        dBz[I] += dbz
    end
    return nothing
end

@kernel function _iso_upwind_faraday_nd_kernel!(
        dBx, dBy, dBz, @Const(Bx), @Const(By), @Const(Bz),
        basis::GLLBasis{P}, invs, periodic::NTuple{ND, Bool}, alpha::FTF, nd::Val{ND}
    ) where {P, FTF, ND}
    I = @index(Global, Cartesian)
    _iso_upwind_faraday_nd_at!(dBx, dBy, dBz, Bx, By, Bz, basis, invs, periodic, alpha, nd, I)
end

@noinline function _iso_upwind_faraday_elem!(
        dBx, dBy, dBz, Bx, By, Bz,
        basis::GLLBasis{P}, invs, periodic::NTuple{2, Bool}, alpha::FTF, nd::Val{2},
        e::Int, Nx::Int
    ) where {P, FTF}
    ex = (e - 1) % Nx + 1
    ey = (e - 1) ÷ Nx + 1
    @inbounds for ay in 1:P, ax in 1:P
        _iso_upwind_faraday_nd_at!(
            dBx, dBy, dBz, Bx, By, Bz, basis, invs, periodic, alpha, nd,
            CartesianIndex(ax, ay, ex, ey)
        )
    end
    return nothing
end

@noinline function _iso_upwind_faraday_elem!(
        dBx, dBy, dBz, Bx, By, Bz,
        basis::GLLBasis{P}, invs, periodic::NTuple{3, Bool}, alpha::FTF, nd::Val{3},
        e::Int, Nx::Int, Nxy::Int
    ) where {P, FTF}
    ez = (e - 1) ÷ Nxy + 1
    rem = (e - 1) % Nxy
    ex = rem % Nx + 1
    ey = rem ÷ Nx + 1
    @inbounds for az in 1:P, ay in 1:P, ax in 1:P
        _iso_upwind_faraday_nd_at!(
            dBx, dBy, dBz, Bx, By, Bz, basis, invs, periodic, alpha, nd,
            CartesianIndex(ax, ay, az, ex, ey, ez)
        )
    end
    return nothing
end

@noinline function _run_iso_upwind_faraday_nd_host!(
        dBx, dBy, dBz, Bx, By, Bz,
        basis::GLLBasis{P}, invs, periodic::NTuple{ND, Bool}, alpha::FTF, nd::Val{ND}
    ) where {P, FTF, ND}
    len = length(dBx)
    if ND == 2
        Nx = size(dBx, 3)
        Ne_tot = Nx * size(dBx, 4)
        if len >= _MIN_FIELD_BATCH
            @_cpu_batch for e in 1:Ne_tot
                _iso_upwind_faraday_elem!(dBx, dBy, dBz, Bx, By, Bz, basis, invs, periodic, alpha, nd, e, Nx)
            end
        else
            for e in 1:Ne_tot
                _iso_upwind_faraday_elem!(dBx, dBy, dBz, Bx, By, Bz, basis, invs, periodic, alpha, nd, e, Nx)
            end
        end
    else
        Nx = size(dBx, 4)
        Nxy = Nx * size(dBx, 5)
        Ne_tot = Nxy * size(dBx, 6)
        if len >= _MIN_FIELD_BATCH
            @_cpu_batch for e in 1:Ne_tot
                _iso_upwind_faraday_elem!(dBx, dBy, dBz, Bx, By, Bz, basis, invs, periodic, alpha, nd, e, Nx, Nxy)
            end
        else
            for e in 1:Ne_tot
                _iso_upwind_faraday_elem!(dBx, dBy, dBz, Bx, By, Bz, basis, invs, periodic, alpha, nd, e, Nx, Nxy)
            end
        end
    end
    return nothing
end

@noinline function _run_iso_upwind_faraday_nd_device!(
        dBx, dBy, dBz, Bx, By, Bz,
        basis::GLLBasis{P}, invs, periodic::NTuple{ND, Bool}, alpha::FTF, nd::Val{ND}
    ) where {P, FTF, ND}
    _iso_upwind_faraday_nd_kernel!(get_backend(dBx))(
        dBx, dBy, dBz, Bx, By, Bz, basis, invs, periodic, alpha, nd; ndrange = size(dBx)
    )
    return nothing
end

@inline function _run_iso_upwind_faraday_nd!(
        dBx, dBy, dBz, Bx, By, Bz,
        basis::GLLBasis{P}, invs, periodic::NTuple{ND, Bool}, alpha::FTF, nd::Val{ND}, use_host::Bool
    ) where {P, FTF, ND}
    if use_host
        return _run_iso_upwind_faraday_nd_host!(dBx, dBy, dBz, Bx, By, Bz, basis, invs, periodic, alpha, nd)
    else
        return _dispatch_device_or_ka_cpu(
            _run_iso_upwind_faraday_nd_device!, (dBx, Bx),
            dBx, dBy, dBz, Bx, By, Bz, basis, invs, periodic, alpha, nd
        )
    end
end

function add_upwind_faraday_nd!(
        dBx, dBy, dBz, fields::HybridFields{ND, FTF}, basis::GLLBasis{P}, grid;
        periodic = true, Te::Real = 0.0, gamma_e::Real = 5 / 3, n_floor::Real = 1.0e-4,
        electron_model::Union{Symbol, Val} = :isothermal, B0x = nothing, B0y = nothing, B0z = nothing,
        u_bulk = nothing, phi_floor::Real = 0.1, alpha_w::Real = 0.0, iso_alpha::Real = 0.0,
        use_host::Bool = parent(dBx) isa Array
    ) where {ND, FTF, P}
    invs = ND == 3 ? (FTF(grid.dx_inv), FTF(grid.dy_inv), FTF(grid.dz_inv)) : (FTF(grid.dx_inv), FTF(grid.dy_inv))
    nd = Val(ND)
    per = _norm_periodic(periodic, nd)
    if iso_alpha > 0.0
        return _run_iso_upwind_faraday_nd!(
            dBx, dBy, dBz, fields.Bx, fields.By, fields.Bz, basis, invs, per, FTF(iso_alpha), nd, use_host
        )
    end
    fac = ND == 3 ? (FTF(2 * grid.dx_inv), FTF(2 * grid.dy_inv), FTF(2 * grid.dz_inv)) : (FTF(2 * grid.dx_inv), FTF(2 * grid.dy_inv))
    fl = FTF(n_floor)
    te = FTF(Te)
    ge = FTF(gamma_e)
    pf = FTF(phi_floor)
    aw = FTF(alpha_w)
    ubx = u_bulk === nothing ? fields.ux : u_bulk[1]
    uby = u_bulk === nothing ? fields.uy : u_bulk[2]
    ubz = u_bulk === nothing ? fields.uz : u_bulk[3]
    has_b0 = !(B0x isa Nothing && B0y isa Nothing && B0z isa Nothing)
    b0x = B0x === nothing ? fields.n : B0x
    b0y = B0y === nothing ? fields.n : B0y
    b0z = B0z === nothing ? fields.n : B0z
    is_pe = _is_pe_closure(electron_model)
    Pe = is_pe ? fields.Pe : fields.n

    if has_b0
        if is_pe
            _run_upwind_faraday_nd!(dBx, dBy, dBz, fields.Bx, fields.By, fields.Bz, fields.n, ubx, uby, ubz, b0x, b0y, b0z, Pe, basis, fac, invs, per, fl, te, ge, pf, aw, Val(true), Val(true), nd, use_host)
        else
            _run_upwind_faraday_nd!(dBx, dBy, dBz, fields.Bx, fields.By, fields.Bz, fields.n, ubx, uby, ubz, b0x, b0y, b0z, Pe, basis, fac, invs, per, fl, te, ge, pf, aw, Val(true), Val(false), nd, use_host)
        end
    else
        if is_pe
            _run_upwind_faraday_nd!(dBx, dBy, dBz, fields.Bx, fields.By, fields.Bz, fields.n, ubx, uby, ubz, b0x, b0y, b0z, Pe, basis, fac, invs, per, fl, te, ge, pf, aw, Val(false), Val(true), nd, use_host)
        else
            _run_upwind_faraday_nd!(dBx, dBy, dBz, fields.Bx, fields.By, fields.Bz, fields.n, ubx, uby, ubz, b0x, b0y, b0z, Pe, basis, fac, invs, per, fl, te, ge, pf, aw, Val(false), Val(false), nd, use_host)
        end
    end
    return nothing
end

end # module FieldKernels
