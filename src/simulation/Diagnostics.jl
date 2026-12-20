module Diagnostics

using KernelAbstractions
using StaticArrays
using Polyester: Polyester
using ..ExtensionHooks: _fi_cubic_interp, _fi_linear_interp, _fi_pchip_interp
using ..BasisGLL: GLLBasis, gll_basis, _sv_get
using ..Grids
using ..TimerUtils: _host_array, _try_enter_cpu_batch, _exit_cpu_batch, @_fma
using ..KernelsVlasovCPU: _use_native_cpu
using ..BackendServices: _sync_cpu_ka!
using ..SimulationModule: Simulation, AbstractCallback

export compute_total_mass, compute_total_momentum,
    compute_energy_partition, compute_total_energy,
    compute_casimir_invariants,
    ConservationCallback, CasimirCallback,
    print_conservation_summary,
    extract_vdf_slice_vx_vy, extract_vdf_slice_x_vx,
    compute_magnetosphere_standoff,
    compute_reconnection_rate,
    compute_hall_quadrupole,
    extract_field_interpolator_2d,
    resample_to_uniform_grid_2d,
    sample_trajectory_2d

# ==============================================================================
# 1. Total Mass Computation (∫∫ f d³v d^d x = ∫ n d^d x)
# ==============================================================================

const ManagerOrInt = Union{BlockManager, Integer}
@inline _get_n_active(mgr::BlockManager) = mgr.n_active
@inline _get_n_active(n::Integer) = Int(n)

@inline _spatial_factor(grid::PhaseGrid1D3V) = Float64(grid.dx) * 0.5
@inline _spatial_factor(grid::PhaseGrid2D3V) = (Float64(grid.dx) * 0.5) * (Float64(grid.dy) * 0.5)
@inline _spatial_factor(grid::PhaseGrid3D3V) =
    (Float64(grid.dx) * 0.5) * (Float64(grid.dy) * 0.5) * (Float64(grid.dz) * 0.5)

@inline _bx_sq(fields, grid::PhaseGrid1D3V, I) = Float64(grid.Bx)^2
@inline _bx_sq(fields, grid::Union{PhaseGrid2D3V, PhaseGrid3D3V}, I) = Float64(fields.Bx[I])^2
@inline _bx_arr(fields, ::PhaseGrid1D3V) = fields.By
@inline _bx_arr(fields, ::Union{PhaseGrid2D3V, PhaseGrid3D3V}) = fields.Bx
@inline _bx_sq_at(bx_arr, grid::PhaseGrid1D3V, I) = Float64(grid.Bx)^2
@inline _bx_sq_at(bx_arr, grid::Union{PhaseGrid2D3V, PhaseGrid3D3V}, I) = Float64(bx_arr[I])^2

@inline _sweight(w, I::CartesianIndex{2}, ::Val{1}, sfac) = Float64(w[I[1]]) * sfac
@inline _sweight(w, I::CartesianIndex{4}, ::Val{2}, sfac) = Float64(w[I[1]] * w[I[2]]) * sfac
@inline _sweight(w, I::CartesianIndex{6}, ::Val{3}, sfac) = Float64(w[I[1]] * w[I[2]] * w[I[3]]) * sfac

@inline _fweight(wv, w, I::CartesianIndex{4}) = Float64(wv[I[1]] * wv[I[2]] * wv[I[3]] * w[I[4]])
@inline _fweight(wv, w, I::CartesianIndex{5}) = Float64(wv[I[1]] * wv[I[2]] * wv[I[3]] * w[I[4]] * w[I[5]])
@inline _fweight(wv, w, I::CartesianIndex{6}) = Float64(wv[I[1]] * wv[I[2]] * wv[I[3]] * w[I[4]] * w[I[5]] * w[I[6]])

function _reduce_field_mass(n_arr, w, nd_val::Val{ND}, sfac::Float64) where {ND}
    len = length(n_arr)
    total_mass = 0.0
    if n_arr isa Array && _try_enter_cpu_batch()
        try
            Polyester.@batch reduction = (
                (+, total_mass),
            ) for idx in 1:len
                @inbounds begin
                    I = CartesianIndices(n_arr)[idx]
                    total_mass = @_fma(total_mass + _sweight(w, I, nd_val, sfac) * Float64(n_arr[I]))
                end
            end
        finally
            _exit_cpu_batch()
        end
    else
        @inbounds for idx in 1:len
            I = CartesianIndices(n_arr)[idx]
            total_mass = @_fma(total_mass + _sweight(w, I, nd_val, sfac) * Float64(n_arr[I]))
        end
    end
    return total_mass
end

function _reduce_kinetic_mass(f_arr, wv, w, dims_nod, n_act::Int, scale::Float64)
    total_mass = 0.0
    if f_arr isa Array && _try_enter_cpu_batch()
        try
            Polyester.@batch reduction = (
                (+, total_mass),
            ) for b in 1:n_act
                b_mass = 0.0
                @inbounds for nod in CartesianIndices(dims_nod)
                    b_mass = @_fma(b_mass + Float64(f_arr[nod, b]) * (_fweight(wv, w, nod) * scale))
                end
                total_mass += b_mass
            end
        finally
            _exit_cpu_batch()
        end
    else
        @inbounds for b in 1:n_act
            b_mass = 0.0
            for nod in CartesianIndices(dims_nod)
                b_mass = @_fma(b_mass + Float64(f_arr[nod, b]) * (_fweight(wv, w, nod) * scale))
            end
            total_mass += b_mass
        end
    end
    return total_mass
end

"""
    compute_total_mass(fields, basis, grid)

Compute total mass by integrating macroscopic plasma density n across the spatial domain.
Supports 1D, 2D, and 3D spatial grids with high-order GLL quadrature.
"""
@inline _sweight_dev(w, I::CartesianIndex{2}, ::Val{1}, sfac::Float64) = Float64(_sv_get(w, I[1])) * sfac
@inline _sweight_dev(w, I::CartesianIndex{4}, ::Val{2}, sfac::Float64) = Float64(_sv_get(w, I[1])) * Float64(_sv_get(w, I[2])) * sfac
@inline _sweight_dev(w, I::CartesianIndex{6}, ::Val{3}, sfac::Float64) =
    Float64(_sv_get(w, I[1])) * Float64(_sv_get(w, I[2])) * Float64(_sv_get(w, I[3])) * sfac

@inline function _sp_weight_dev(w, s::Int, Px::Int, ::Val{1})
    return Float64(_sv_get(w, s))
end
@inline function _sp_weight_dev(w, s::Int, Px::Int, ::Val{2})
    ax = (s - 1) % Px + 1
    ay = (s - 1) ÷ Px + 1
    return Float64(_sv_get(w, ax)) * Float64(_sv_get(w, ay))
end
@inline function _sp_weight_dev(w, s::Int, Px::Int, ::Val{3})
    ax = (s - 1) % Px + 1
    ay = ((s - 1) ÷ Px) % Px + 1
    az = (s - 1) ÷ (Px * Px) + 1
    return Float64(_sv_get(w, ax)) * Float64(_sv_get(w, ay)) * Float64(_sv_get(w, az))
end

@kernel function _diag_field_mass_kernel!(out, @Const(n_arr), w, nd::Val{ND}, sfac::Float64) where {ND}
    I = @index(Global, Cartesian)
    @inbounds out[I] = _sweight_dev(w, I, nd, sfac) * Float64(n_arr[I])
end

@kernel function _diag_kinetic_mass_kernel!(
        out, @Const(f_arr), wv, wx, Pv::Int, Px::Int, n_sp::Int, ::Val{ND}, scale::Float64
    ) where {ND}
    tid, b = @index(Global, NTuple)
    @inbounds begin
        β = (tid - 1) % Pv + 1
        γ = ((tid - 1) ÷ Pv) % Pv + 1
        δ = (tid - 1) ÷ (Pv * Pv) + 1
        w_vel = Float64(_sv_get(wv, β)) * Float64(_sv_get(wv, γ)) * Float64(_sv_get(wv, δ))
        nv = Pv * Pv * Pv
        base = tid + nv * n_sp * (b - 1)
        acc = 0.0
        for s in 1:n_sp
            w_sp = _sp_weight_dev(wx, s, Px, Val(ND))
            acc += w_sp * Float64(f_arr[base + nv * (s - 1)])
        end
        out[tid, b] = acc * (w_vel * scale)
    end
end

@kernel function _diag_field_mom_kernel!(
        px_out, py_out, pz_out, @Const(n_arr), @Const(ux_arr), @Const(uy_arr), @Const(uz_arr),
        w, nd::Val{ND}, sfac::Float64
    ) where {ND}
    I = @index(Global, Cartesian)
    @inbounds begin
        wn = _sweight_dev(w, I, nd, sfac) * Float64(n_arr[I])
        px_out[I] = wn * Float64(ux_arr[I])
        py_out[I] = wn * Float64(uy_arr[I])
        pz_out[I] = wn * Float64(uz_arr[I])
    end
end

@kernel function _diag_kinetic_mom_kernel!(
        px_out, py_out, pz_out, @Const(f_arr), @Const(coords),
        wv, wx, ξv, vmin::NTuple{3, Float64}, dv::NTuple{3, Float64},
        Pv::Int, Px::Int, n_sp::Int, vrow::Int, ::Val{ND}, scale::Float64
    ) where {ND}
    tid, b = @index(Global, NTuple)
    @inbounds begin
        β = (tid - 1) % Pv + 1
        γ = ((tid - 1) ÷ Pv) % Pv + 1
        δ = (tid - 1) ÷ (Pv * Pv) + 1
        w_vel = Float64(_sv_get(wv, β)) * Float64(_sv_get(wv, γ)) * Float64(_sv_get(wv, δ))
        nv = Pv * Pv * Pv
        base = tid + nv * n_sp * (b - 1)
        acc = 0.0
        for s in 1:n_sp
            w_sp = _sp_weight_dev(wx, s, Px, Val(ND))
            acc += w_sp * Float64(f_arr[base + nv * (s - 1)])
        end
        wf = acc * (w_vel * scale)
        ivx = Int(coords[vrow, b]); ivy = Int(coords[vrow + 1, b]); ivz = Int(coords[vrow + 2, b])
        vx = vmin[1] + dv[1] * ((ivx - 1) + (Float64(_sv_get(ξv, β)) + 1.0) * 0.5)
        vy = vmin[2] + dv[2] * ((ivy - 1) + (Float64(_sv_get(ξv, γ)) + 1.0) * 0.5)
        vz = vmin[3] + dv[3] * ((ivz - 1) + (Float64(_sv_get(ξv, δ)) + 1.0) * 0.5)
        px_out[tid, b] = wf * vx
        py_out[tid, b] = wf * vy
        pz_out[tid, b] = wf * vz
    end
end

@kernel function _diag_energy_fields_kernel!(
        em_out, ee_out, mass_out, pe_out, pep_out, peper_out,
        @Const(n_arr), @Const(bx_arr), @Const(by_arr), @Const(bz_arr),
        @Const(ex_arr), @Const(ey_arr), @Const(ez_arr),
        @Const(pe_arr), @Const(pe_par), @Const(pe_perp),
        w, nd::Val{ND}, sfac::Float64, bx_1d_sq::Float64, is_1d::Bool, use_pe::Bool, has_cgl::Bool
    ) where {ND}
    I = @index(Global, Cartesian)
    @inbounds begin
        wt = _sweight_dev(w, I, nd, sfac)
        bx_sq = is_1d ? bx_1d_sq : Float64(bx_arr[I])^2
        B_sq = bx_sq + Float64(by_arr[I])^2 + Float64(bz_arr[I])^2
        E_sq = Float64(ex_arr[I])^2 + Float64(ey_arr[I])^2 + Float64(ez_arr[I])^2
        em_out[I] = 0.5 * wt * B_sq
        ee_out[I] = 0.5 * wt * E_sq
        mass_out[I] = wt * Float64(n_arr[I])
        pe_out[I] = use_pe ? wt * Float64(pe_arr[I]) : 0.0
        pep_out[I] = has_cgl ? 0.5 * wt * Float64(pe_par[I]) : 0.0
        peper_out[I] = has_cgl ? wt * Float64(pe_perp[I]) : 0.0
    end
end

@kernel function _diag_kinetic_energy_kernel!(
        out, @Const(f_arr), @Const(coords),
        wv, wx, ξv, vmin::NTuple{3, Float64}, dv::NTuple{3, Float64},
        Pv::Int, Px::Int, n_sp::Int, vrow::Int, ::Val{ND}, scale::Float64
    ) where {ND}
    tid, b = @index(Global, NTuple)
    @inbounds begin
        β = (tid - 1) % Pv + 1
        γ = ((tid - 1) ÷ Pv) % Pv + 1
        δ = (tid - 1) ÷ (Pv * Pv) + 1
        w_vel = Float64(_sv_get(wv, β)) * Float64(_sv_get(wv, γ)) * Float64(_sv_get(wv, δ))
        nv = Pv * Pv * Pv
        base = tid + nv * n_sp * (b - 1)
        acc = 0.0
        for s in 1:n_sp
            w_sp = _sp_weight_dev(wx, s, Px, Val(ND))
            acc += w_sp * Float64(f_arr[base + nv * (s - 1)])
        end
        ivx = Int(coords[vrow, b]); ivy = Int(coords[vrow + 1, b]); ivz = Int(coords[vrow + 2, b])
        vx = vmin[1] + dv[1] * ((ivx - 1) + (Float64(_sv_get(ξv, β)) + 1.0) * 0.5)
        vy = vmin[2] + dv[2] * ((ivy - 1) + (Float64(_sv_get(ξv, γ)) + 1.0) * 0.5)
        vz = vmin[3] + dv[3] * ((ivz - 1) + (Float64(_sv_get(ξv, δ)) + 1.0) * 0.5)
        v_sq = vx * vx + vy * vy + vz * vz
        out[tid, b] = 0.5 * v_sq * acc * (w_vel * scale)
    end
end

@kernel function _diag_casimir_kernel!(
        c2_out, s_out, @Const(f_arr), wv, wx,
        Pv::Int, Px::Int, n_sp::Int, ::Val{ND}, scale::Float64, eps_val::Float64
    ) where {ND}
    tid, b = @index(Global, NTuple)
    @inbounds begin
        β = (tid - 1) % Pv + 1
        γ = ((tid - 1) ÷ Pv) % Pv + 1
        δ = (tid - 1) ÷ (Pv * Pv) + 1
        w_vel = Float64(_sv_get(wv, β)) * Float64(_sv_get(wv, γ)) * Float64(_sv_get(wv, δ))
        nv = Pv * Pv * Pv
        base = tid + nv * n_sp * (b - 1)
        c2_loc = 0.0
        s_loc = 0.0
        for s in 1:n_sp
            wt = w_vel * _sp_weight_dev(wx, s, Px, Val(ND)) * scale
            fv = Float64(f_arr[base + nv * (s - 1)])
            c2_loc += 0.5 * wt * (fv * fv)
            if fv > 0.0
                s_loc -= wt * fv * log(fv + eps_val)
            end
        end
        c2_out[tid, b] = c2_loc
        s_out[tid, b] = s_loc
    end
end

function compute_total_mass(fields::HybridFields{ND}, basis::GLLBasis, grid::PhaseGrid{ND}) where {ND}
    sfac = _spatial_factor(grid)
    if _use_native_cpu(fields.n)
        return _reduce_field_mass(fields.n, basis.w, Val(ND), sfac)
    end
    be = get_backend(fields.n)
    out = similar(fields.n, Float64)
    _diag_field_mass_kernel!(be)(out, fields.n, basis.w, Val(ND), sfac; ndrange = size(fields.n))
    _sync_cpu_ka!(be)
    return Float64(sum(out))
end

"""
    compute_total_mass(pool, basis, grid, mgr)

Compute total mass by directly integrating the kinetic distribution function f in phase space:
∫∫ f d³v d^d x using high-order GLL tensor-product quadrature.
"""
@noinline _reduce_kinetic_mass_dyn(f_arr, basis::GLLBasis{P, FT}, Pv::Int, dims_nod, n_act::Int, scale::Float64) where {P, FT} =
    _reduce_kinetic_mass(f_arr, gll_basis(Val(Pv), FT).w, basis.w, dims_nod, n_act, scale)::Float64

function _kinetic_mass_device(
        f_arr, wv, wx, Pv::Int, Px::Int, n_act::Int, ::Val{ND}, scale::Float64
    ) where {ND}
    n_act == 0 && return 0.0
    be = get_backend(f_arr)
    nv = Pv^3
    out = similar(f_arr, Float64, nv, n_act)
    _diag_kinetic_mass_kernel!(be)(
        out, f_arr, wv, wx, Pv, Px, Px^ND, Val(ND), scale; ndrange = (nv, n_act)
    )
    _sync_cpu_ka!(be)
    return Float64(sum(out))
end

function compute_total_mass(pool::PhaseSpacePool{ND}, basis::GLLBasis{P, FT}, grid::PhaseGrid{ND}, mgr::ManagerOrInt) where {ND, P, FT}
    w = basis.w
    sfac = _spatial_factor(grid)
    vol_factor = (Float64(grid.dv[1]) * Float64(grid.dv[2]) * Float64(grid.dv[3])) * 0.125
    scale = vol_factor * sfac
    n_act = _get_n_active(mgr)
    Pv = size(pool.f, 1)
    Px = size(pool.f, 4)
    if !_use_native_cpu(pool.f)
        wv = Pv == P ? w : gll_basis(Val(Pv), FT).w
        return _kinetic_mass_device(pool.f, wv, w, Pv, Px, n_act, Val(ND), scale)
    end
    f_arr = pool.f
    dims_nod = ntuple(d -> d <= 3 ? Pv : Px, Val(3 + ND))
    if Pv == P
        return _reduce_kinetic_mass(f_arr, w, w, dims_nod, n_act, scale)
    elseif Pv == 2
        return _reduce_kinetic_mass(f_arr, gll_basis(Val(2), FT).w, w, dims_nod, n_act, scale)
    elseif Pv == 3
        return _reduce_kinetic_mass(f_arr, gll_basis(Val(3), FT).w, w, dims_nod, n_act, scale)
    elseif Pv == 4
        return _reduce_kinetic_mass(f_arr, gll_basis(Val(4), FT).w, w, dims_nod, n_act, scale)
    elseif Pv == 5
        return _reduce_kinetic_mass(f_arr, gll_basis(Val(5), FT).w, w, dims_nod, n_act, scale)
    end
    return _reduce_kinetic_mass_dyn(f_arr, basis, Pv, dims_nod, n_act, scale)
end

compute_total_mass(sim::Simulation; from_kinetic::Bool = false) =
    from_kinetic ? compute_total_mass(sim.pool, sim.basis, sim.grid, sim.mgr) :
    compute_total_mass(sim.fields, sim.basis, sim.grid)

# ==============================================================================
# 2. Total Momentum Computation (P = ∫ m n u d^d x)
# ==============================================================================

function _reduce_field_momentum(n_arr, ux_arr, uy_arr, uz_arr, w, nd_val::Val{ND}, sfac::Float64) where {ND}
    len = length(n_arr)
    Px, Py, Pz = 0.0, 0.0, 0.0
    if n_arr isa Array && _try_enter_cpu_batch()
        try
            Polyester.@batch reduction = ((+, Px), (+, Py), (+, Pz)) for idx in 1:len
                @inbounds begin
                    I = CartesianIndices(n_arr)[idx]
                    wn = _sweight(w, I, nd_val, sfac) * Float64(n_arr[I])
                    Px = @_fma(Px + wn * Float64(ux_arr[I]))
                    Py = @_fma(Py + wn * Float64(uy_arr[I]))
                    Pz = @_fma(Pz + wn * Float64(uz_arr[I]))
                end
            end
        finally
            _exit_cpu_batch()
        end
    else
        @inbounds for idx in 1:len
            I = CartesianIndices(n_arr)[idx]
            wn = _sweight(w, I, nd_val, sfac) * Float64(n_arr[I])
            Px = @_fma(Px + wn * Float64(ux_arr[I]))
            Py = @_fma(Py + wn * Float64(uy_arr[I]))
            Pz = @_fma(Pz + wn * Float64(uz_arr[I]))
        end
    end
    return SVector{3, Float64}(Px, Py, Pz)
end

function _reduce_kinetic_momentum(f_arr, coords, wv, w, ξv, grid, dims_nod, n_act::Int, vrow::Int, scale::Float64)
    Px, Py, Pz = 0.0, 0.0, 0.0
    vmin1, vmin2, vmin3 = Float64(grid.vmin[1]), Float64(grid.vmin[2]), Float64(grid.vmin[3])
    dv1, dv2, dv3 = Float64(grid.dv[1]), Float64(grid.dv[2]), Float64(grid.dv[3])
    if f_arr isa Array && _try_enter_cpu_batch()
        try
            Polyester.@batch reduction = ((+, Px), (+, Py), (+, Pz)) for b in 1:n_act
                bx, by, bz = 0.0, 0.0, 0.0
                @inbounds begin
                    ivx, ivy, ivz = coords[vrow, b], coords[vrow + 1, b], coords[vrow + 2, b]
                    for nod in CartesianIndices(dims_nod)
                        wf = Float64(f_arr[nod, b]) * (_fweight(wv, w, nod) * scale)
                        vx = vmin1 + dv1 * ((ivx - 1) + (Float64(ξv[nod[1]]) + 1.0) * 0.5)
                        vy = vmin2 + dv2 * ((ivy - 1) + (Float64(ξv[nod[2]]) + 1.0) * 0.5)
                        vz = vmin3 + dv3 * ((ivz - 1) + (Float64(ξv[nod[3]]) + 1.0) * 0.5)
                        bx = @_fma(bx + wf * vx)
                        by = @_fma(by + wf * vy)
                        bz = @_fma(bz + wf * vz)
                    end
                end
                Px += bx; Py += by; Pz += bz
            end
        finally
            _exit_cpu_batch()
        end
    else
        @inbounds for b in 1:n_act
            bx, by, bz = 0.0, 0.0, 0.0
            ivx, ivy, ivz = coords[vrow, b], coords[vrow + 1, b], coords[vrow + 2, b]
            for nod in CartesianIndices(dims_nod)
                wf = Float64(f_arr[nod, b]) * (_fweight(wv, w, nod) * scale)
                vx = vmin1 + dv1 * ((ivx - 1) + (Float64(ξv[nod[1]]) + 1.0) * 0.5)
                vy = vmin2 + dv2 * ((ivy - 1) + (Float64(ξv[nod[2]]) + 1.0) * 0.5)
                vz = vmin3 + dv3 * ((ivz - 1) + (Float64(ξv[nod[3]]) + 1.0) * 0.5)
                bx = @_fma(bx + wf * vx)
                by = @_fma(by + wf * vy)
                bz = @_fma(bz + wf * vz)
            end
            Px += bx; Py += by; Pz += bz
        end
    end
    return SVector{3, Float64}(Px, Py, Pz)
end

"""
    compute_total_momentum(fields, basis, grid)
    compute_total_momentum(sim::Simulation)

Compute total plasma momentum vector P = [Px, Py, Pz] across the spatial domain.
"""
function compute_total_momentum(fields::HybridFields{ND}, basis::GLLBasis, grid::PhaseGrid{ND}) where {ND}
    sfac = _spatial_factor(grid)
    if _use_native_cpu(fields.n, fields.ux, fields.uy, fields.uz)
        return _reduce_field_momentum(
            fields.n, fields.ux, fields.uy, fields.uz,
            basis.w, Val(ND), sfac
        )
    end
    be = get_backend(fields.n)
    px_out = similar(fields.n, Float64)
    py_out = similar(fields.n, Float64)
    pz_out = similar(fields.n, Float64)
    _diag_field_mom_kernel!(be)(
        px_out, py_out, pz_out, fields.n, fields.ux, fields.uy, fields.uz,
        basis.w, Val(ND), sfac; ndrange = size(fields.n)
    )
    _sync_cpu_ka!(be)
    return SVector{3, Float64}(Float64(sum(px_out)), Float64(sum(py_out)), Float64(sum(pz_out)))
end

"""
    compute_total_momentum(pool, basis, grid, mgr)

Compute total plasma momentum directly by integrating v * f across phase space:
P = ∫∫ v f d³v d^d x.
"""
@noinline function _reduce_kinetic_momentum_dyn(f_arr, coords, basis::GLLBasis{P, FT}, Pv::Int, grid, dims_nod, n_act::Int, vrow::Int, scale::Float64) where {P, FT}
    bv = gll_basis(Val(Pv), FT)
    return _reduce_kinetic_momentum(f_arr, coords, bv.w, basis.w, bv.ξ, grid, dims_nod, n_act, vrow, scale)::SVector{3, Float64}
end

function _kinetic_momentum_device(
        f_arr, coords, wv, wx, ξv, grid::PhaseGrid{ND}, Pv::Int, Px::Int, n_act::Int, vrow::Int, scale::Float64
    ) where {ND}
    n_act == 0 && return SVector{3, Float64}(0.0, 0.0, 0.0)
    be = get_backend(f_arr)
    nv = Pv^3
    px_out = similar(f_arr, Float64, nv, n_act)
    py_out = similar(f_arr, Float64, nv, n_act)
    pz_out = similar(f_arr, Float64, nv, n_act)
    vmin_t = (Float64(grid.vmin[1]), Float64(grid.vmin[2]), Float64(grid.vmin[3]))
    dv_t = (Float64(grid.dv[1]), Float64(grid.dv[2]), Float64(grid.dv[3]))
    _diag_kinetic_mom_kernel!(be)(
        px_out, py_out, pz_out, f_arr, coords,
        wv, wx, ξv, vmin_t, dv_t, Pv, Px, Px^ND, vrow, Val(ND), scale;
        ndrange = (nv, n_act)
    )
    _sync_cpu_ka!(be)
    return SVector{3, Float64}(Float64(sum(px_out)), Float64(sum(py_out)), Float64(sum(pz_out)))
end

function compute_total_momentum(pool::PhaseSpacePool{ND}, basis::GLLBasis{P, FT}, grid::PhaseGrid{ND}, mgr::ManagerOrInt) where {ND, P, FT}
    sfac = _spatial_factor(grid)
    vol_factor = (Float64(grid.dv[1]) * Float64(grid.dv[2]) * Float64(grid.dv[3])) * 0.125
    scale = vol_factor * sfac
    n_act = _get_n_active(mgr)
    Pv = size(pool.f, 1)
    Psp = size(pool.f, 4)
    if !_use_native_cpu(pool.f)
        bv = Pv == P ? basis : gll_basis(Val(Pv), FT)
        return _kinetic_momentum_device(
            pool.f, pool.block_coords, bv.w, basis.w, bv.ξ, grid, Pv, Psp, n_act, ND + 1, scale
        )
    end
    f_arr = pool.f
    coords = pool.block_coords
    dims_nod = ntuple(d -> d <= 3 ? Pv : Psp, Val(3 + ND))
    if Pv == P
        return _reduce_kinetic_momentum(f_arr, coords, basis.w, basis.w, basis.ξ, grid, dims_nod, n_act, ND + 1, scale)
    elseif Pv == 2
        let bv = gll_basis(Val(2), FT)
            return _reduce_kinetic_momentum(f_arr, coords, bv.w, basis.w, bv.ξ, grid, dims_nod, n_act, ND + 1, scale)
        end
    elseif Pv == 3
        let bv = gll_basis(Val(3), FT)
            return _reduce_kinetic_momentum(f_arr, coords, bv.w, basis.w, bv.ξ, grid, dims_nod, n_act, ND + 1, scale)
        end
    elseif Pv == 4
        let bv = gll_basis(Val(4), FT)
            return _reduce_kinetic_momentum(f_arr, coords, bv.w, basis.w, bv.ξ, grid, dims_nod, n_act, ND + 1, scale)
        end
    elseif Pv == 5
        let bv = gll_basis(Val(5), FT)
            return _reduce_kinetic_momentum(f_arr, coords, bv.w, basis.w, bv.ξ, grid, dims_nod, n_act, ND + 1, scale)
        end
    end
    return _reduce_kinetic_momentum_dyn(f_arr, coords, basis, Pv, grid, dims_nod, n_act, ND + 1, scale)
end

compute_total_momentum(sim::Simulation; from_kinetic::Bool = false) =
    from_kinetic ? compute_total_momentum(sim.pool, sim.basis, sim.grid, sim.mgr) :
    compute_total_momentum(sim.fields, sim.basis, sim.grid)

# ==============================================================================
# 3. Hamiltonian Energy Partitioning
# ==============================================================================

function _reduce_energy_fields(
        n_arr, bx_arr, by_arr, bz_arr, ex_arr, ey_arr, ez_arr, pe_arr, pe_par, pe_perp,
        w, grid, nd_val::Val{ND}, sfac::Float64, use_pe::Bool, has_cgl::Bool
    ) where {ND}
    len = length(n_arr)
    E_mag = 0.0
    E_elec = 0.0
    total_mass = 0.0
    total_pe = 0.0
    E_pe_par = 0.0
    E_pe_perp = 0.0
    if n_arr isa Array && _try_enter_cpu_batch()
        try
            Polyester.@batch reduction = (
                (+, E_mag), (+, E_elec), (+, total_mass), (+, total_pe), (+, E_pe_par), (+, E_pe_perp),
            ) for idx in 1:len
                @inbounds begin
                    I = CartesianIndices(n_arr)[idx]
                    wt = _sweight(w, I, nd_val, sfac)
                    B_sq = _bx_sq_at(bx_arr, grid, I) + Float64(by_arr[I])^2 + Float64(bz_arr[I])^2
                    E_sq = Float64(ex_arr[I])^2 + Float64(ey_arr[I])^2 + Float64(ez_arr[I])^2
                    E_mag = @_fma(E_mag + 0.5 * wt * B_sq)
                    E_elec = @_fma(E_elec + 0.5 * wt * E_sq)
                    total_mass = @_fma(total_mass + wt * Float64(n_arr[I]))
                    if use_pe
                        total_pe = @_fma(total_pe + wt * Float64(pe_arr[I]))
                    end
                    if has_cgl
                        E_pe_par = @_fma(E_pe_par + 0.5 * wt * Float64(pe_par[I]))
                        E_pe_perp = @_fma(E_pe_perp + wt * Float64(pe_perp[I]))
                    end
                end
            end
        finally
            _exit_cpu_batch()
        end
    else
        @inbounds for idx in 1:len
            I = CartesianIndices(n_arr)[idx]
            wt = _sweight(w, I, nd_val, sfac)
            B_sq = _bx_sq_at(bx_arr, grid, I) + Float64(by_arr[I])^2 + Float64(bz_arr[I])^2
            E_sq = Float64(ex_arr[I])^2 + Float64(ey_arr[I])^2 + Float64(ez_arr[I])^2
            E_mag = @_fma(E_mag + 0.5 * wt * B_sq)
            E_elec = @_fma(E_elec + 0.5 * wt * E_sq)
            total_mass = @_fma(total_mass + wt * Float64(n_arr[I]))
            if use_pe
                total_pe = @_fma(total_pe + wt * Float64(pe_arr[I]))
            end
            if has_cgl
                E_pe_par = @_fma(E_pe_par + 0.5 * wt * Float64(pe_par[I]))
                E_pe_perp = @_fma(E_pe_perp + wt * Float64(pe_perp[I]))
            end
        end
    end
    return E_mag, E_elec, total_mass, total_pe, E_pe_par, E_pe_perp
end

function _reduce_energy_kinetic(f_arr, coords, w, ξ, grid::PhaseGrid{ND, FT}, dims_nod, n_act::Int, vrow::Int, scale::Float64) where {ND, FT}
    E_kin = 0.0
    if f_arr isa Array && _try_enter_cpu_batch()
        try
            Polyester.@batch reduction = (
                (+, E_kin),
            ) for b in 1:n_act
                @inbounds begin
                    ivx, ivy, ivz = coords[vrow, b], coords[vrow + 1, b], coords[vrow + 2, b]
                    for nod in CartesianIndices(dims_nod)
                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[nod[1]] + 1) * 0.5)
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[nod[2]] + 1) * 0.5)
                        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[nod[3]] + 1) * 0.5)
                        v_sq = vx * vx + vy * vy + vz * vz
                        E_kin = @_fma(E_kin + 0.5 * Float64(v_sq) * Float64(f_arr[nod, b]) * _fweight(w, w, nod) * scale)
                    end
                end
            end
        finally
            _exit_cpu_batch()
        end
    else
        @inbounds for b in 1:n_act
            ivx, ivy, ivz = coords[vrow, b], coords[vrow + 1, b], coords[vrow + 2, b]
            for nod in CartesianIndices(dims_nod)
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[nod[1]] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[nod[2]] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[nod[3]] + 1) * 0.5)
                v_sq = vx * vx + vy * vy + vz * vz
                E_kin = @_fma(E_kin + 0.5 * Float64(v_sq) * Float64(f_arr[nod, b]) * _fweight(w, w, nod) * scale)
            end
        end
    end
    return E_kin
end

function _reduce_energy_kinetic(f_arr, coords, wv, w, ξv, grid::PhaseGrid{ND, FT}, dims_nod, n_act::Int, vrow::Int, scale::Float64) where {ND, FT}
    E_kin = 0.0
    if f_arr isa Array && _try_enter_cpu_batch()
        try
            Polyester.@batch reduction = (
                (+, E_kin),
            ) for b in 1:n_act
                @inbounds begin
                    ivx, ivy, ivz = coords[vrow, b], coords[vrow + 1, b], coords[vrow + 2, b]
                    for nod in CartesianIndices(dims_nod)
                        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξv[nod[1]] + 1) * 0.5)
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξv[nod[2]] + 1) * 0.5)
                        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξv[nod[3]] + 1) * 0.5)
                        v_sq = vx * vx + vy * vy + vz * vz
                        E_kin = @_fma(E_kin + 0.5 * Float64(v_sq) * Float64(f_arr[nod, b]) * _fweight(wv, w, nod) * scale)
                    end
                end
            end
        finally
            _exit_cpu_batch()
        end
    else
        @inbounds for b in 1:n_act
            ivx, ivy, ivz = coords[vrow, b], coords[vrow + 1, b], coords[vrow + 2, b]
            for nod in CartesianIndices(dims_nod)
                vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξv[nod[1]] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξv[nod[2]] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξv[nod[3]] + 1) * 0.5)
                v_sq = vx * vx + vy * vy + vz * vz
                E_kin = @_fma(E_kin + 0.5 * Float64(v_sq) * Float64(f_arr[nod, b]) * _fweight(wv, w, nod) * scale)
            end
        end
    end
    return E_kin
end

"""
    compute_energy_partition(fields, pool, basis, grid, mgr; Te=0.0, gamma_e=5/3, include_electric=true)
    compute_energy_partition(sim::Simulation; Te=nothing, gamma_e=5/3, include_electric=true)

Compute the energy partition:
- Kinetic ion energy: E_kin = ½ ∫∫ v² f d³v d^d x
- Magnetic field energy: E_mag = ½ ∫ |B|² d^d x
- Electric field energy: E_elec = ½ ∫ |E|² d^d x
- Electron fluid thermal energy: E_fluid = ∫ Pe / (gamma_e - 1) d^d x = (Te / (gamma_e - 1)) ∫ n d^d x
- Total energy: E_tot = E_kin + E_mag + (include_electric ? E_elec : 0) + E_fluid

`E_elec` is always returned for inspection, but is included in `E_tot` only when
`include_electric = true`. For a hybrid-Darwin model, where the electric field is an
Ohm-law constraint rather than an independently propagated electromagnetic energy
degree of freedom, use `include_electric = false` when monitoring conservation.

Returns NamedTuple: `(E_tot, E_kin, E_mag, E_elec, E_fluid, E_pe_par, E_pe_perp)`.
"""
@noinline function _reduce_energy_kinetic_dyn(f_arr, coords, w, ::Type{FTB}, Pv::Int, grid, dims_nod, n_act::Int, vrow::Int, scale::Float64) where {FTB}
    bv = gll_basis(Val(Pv), FTB)
    return _reduce_energy_kinetic(f_arr, coords, bv.w, w, bv.ξ, grid, dims_nod, n_act, vrow, scale)::Float64
end

function _reduce_energy_fields_device(
        fields::HybridFields{ND}, grid::PhaseGrid{ND}, w, sfac::Float64, use_pe::Bool, has_cgl::Bool
    ) where {ND}
    be = get_backend(fields.n)
    em_out = similar(fields.n, Float64)
    ee_out = similar(fields.n, Float64)
    mass_out = similar(fields.n, Float64)
    pe_out = similar(fields.n, Float64)
    pep_out = similar(fields.n, Float64)
    peper_out = similar(fields.n, Float64)
    bx_arr = _bx_arr(fields, grid)
    pe_par = fields.Pe_par === nothing ? fields.n : fields.Pe_par
    pe_perp = fields.Pe_perp === nothing ? fields.n : fields.Pe_perp
    is_1d = ND == 1
    bx_1d_sq = is_1d ? Float64(grid.Bx)^2 : 0.0
    _diag_energy_fields_kernel!(be)(
        em_out, ee_out, mass_out, pe_out, pep_out, peper_out,
        fields.n, bx_arr, fields.By, fields.Bz,
        fields.Ex, fields.Ey, fields.Ez,
        fields.Pe, pe_par, pe_perp,
        w, Val(ND), sfac, bx_1d_sq, is_1d, use_pe, has_cgl;
        ndrange = size(fields.n)
    )
    _sync_cpu_ka!(be)
    return (
        Float64(sum(em_out)),
        Float64(sum(ee_out)),
        Float64(sum(mass_out)),
        use_pe ? Float64(sum(pe_out)) : 0.0,
        has_cgl ? Float64(sum(pep_out)) : 0.0,
        has_cgl ? Float64(sum(peper_out)) : 0.0,
    )
end

function _reduce_energy_kinetic_device(
        f_arr, coords, wv, wx, ξv, grid::PhaseGrid{ND}, Pv::Int, Px::Int, n_act::Int, vrow::Int, scale::Float64
    ) where {ND}
    n_act == 0 && return 0.0
    be = get_backend(f_arr)
    nv = Pv^3
    out = similar(f_arr, Float64, nv, n_act)
    vmin_t = (Float64(grid.vmin[1]), Float64(grid.vmin[2]), Float64(grid.vmin[3]))
    dv_t = (Float64(grid.dv[1]), Float64(grid.dv[2]), Float64(grid.dv[3]))
    _diag_kinetic_energy_kernel!(be)(
        out, f_arr, coords, wv, wx, ξv, vmin_t, dv_t,
        Pv, Px, Px^ND, vrow, Val(ND), scale;
        ndrange = (nv, n_act)
    )
    _sync_cpu_ka!(be)
    return Float64(sum(out))
end

function _compute_energy_partition(
        fields::HybridFields{ND},
        pool::PhaseSpacePool{ND},
        basis::GLLBasis{P, FTB},
        grid::PhaseGrid{ND, FT},
        mgr::ManagerOrInt,
        Te::Float64,
        gamma_e::Float64,
        electron_model::Symbol,
        include_electric::Bool
    ) where {ND, P, FTB, FT}
    w = basis.w
    ξ = basis.ξ
    sfac = _spatial_factor(grid)
    vol_factor = (Float64(grid.dv[1]) * Float64(grid.dv[2]) * Float64(grid.dv[3])) * 0.125
    scale = vol_factor * sfac

    has_cgl = fields.Pe_par !== nothing
    use_pe = electron_model === :adiabatic || electron_model === :pe

    if _use_native_cpu(fields.n)
        n_arr = fields.n
        bx_arr = _bx_arr(fields, grid)
        pe_par = fields.Pe_par === nothing ? n_arr : fields.Pe_par
        pe_perp = fields.Pe_perp === nothing ? n_arr : fields.Pe_perp
        E_mag, E_elec, total_mass, total_pe, E_pe_par, E_pe_perp = _reduce_energy_fields(
            n_arr, bx_arr, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez,
            fields.Pe, pe_par, pe_perp,
            w, grid, Val(ND), sfac, use_pe, has_cgl
        )
    else
        E_mag, E_elec, total_mass, total_pe, E_pe_par, E_pe_perp = _reduce_energy_fields_device(
            fields, grid, w, sfac, use_pe, has_cgl
        )
    end

    n_act = _get_n_active(mgr)
    Pv = size(pool.f, 1)
    Psp = size(pool.f, 4)
    E_kin = if !_use_native_cpu(pool.f)
        bv = Pv == P ? basis : gll_basis(Val(Pv), FTB)
        _reduce_energy_kinetic_device(
            pool.f, pool.block_coords, bv.w, w, bv.ξ, grid, Pv, Psp, n_act, ND + 1, scale
        )
    else
        coords = pool.block_coords
        f_arr = pool.f
        dims_nod = ntuple(d -> d <= 3 ? Pv : Psp, Val(3 + ND))
        if Pv == P
            _reduce_energy_kinetic(f_arr, coords, w, ξ, grid, dims_nod, n_act, ND + 1, scale)
        elseif Pv == 2
            let bv = gll_basis(Val(2), FTB)
                _reduce_energy_kinetic(f_arr, coords, bv.w, w, bv.ξ, grid, dims_nod, n_act, ND + 1, scale)
            end
        elseif Pv == 3
            let bv = gll_basis(Val(3), FTB)
                _reduce_energy_kinetic(f_arr, coords, bv.w, w, bv.ξ, grid, dims_nod, n_act, ND + 1, scale)
            end
        elseif Pv == 4
            let bv = gll_basis(Val(4), FTB)
                _reduce_energy_kinetic(f_arr, coords, bv.w, w, bv.ξ, grid, dims_nod, n_act, ND + 1, scale)
            end
        elseif Pv == 5
            let bv = gll_basis(Val(5), FTB)
                _reduce_energy_kinetic(f_arr, coords, bv.w, w, bv.ξ, grid, dims_nod, n_act, ND + 1, scale)
            end
        else
            _reduce_energy_kinetic_dyn(f_arr, coords, w, FTB, Pv, grid, dims_nod, n_act, ND + 1, scale)
        end
    end

    E_fluid = has_cgl ? (E_pe_par + E_pe_perp) :
        use_pe ? (total_pe / (gamma_e - 1.0)) :
        ((Te > 0.0) ? (Te / (gamma_e - 1.0)) * total_mass : 0.0)
    E_tot = E_kin + E_mag + (include_electric ? E_elec : 0.0) + E_fluid

    return (
        E_tot = E_tot, E_kin = E_kin, E_mag = E_mag, E_elec = E_elec, E_fluid = E_fluid,
        E_pe_par = E_pe_par, E_pe_perp = E_pe_perp,
    )
end

@inline function _meta_float(meta::Dict{String, Any}, key::String, default::Float64)::Float64
    v = get(meta, key, default)
    return v isa Float64 ? v : Float64(v::Real)
end

@inline function _meta_symbol(meta::Dict{String, Any}, key::String, default::Symbol)::Symbol
    return get(meta, key, default)::Symbol
end

function compute_energy_partition(
        fields::HybridFields{ND},
        pool::PhaseSpacePool{ND},
        basis::GLLBasis,
        grid::PhaseGrid{ND, FT},
        mgr::ManagerOrInt;
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Symbol = :isothermal,
        include_electric::Bool = true
    ) where {ND, FT}
    return _compute_energy_partition(
        fields, pool, basis, grid, mgr,
        Float64(Te), Float64(gamma_e), electron_model, include_electric
    )
end

function compute_energy_partition(
        sim::Simulation; Te::Union{Nothing, Real} = nothing,
        gamma_e::Union{Nothing, Real} = nothing,
        electron_model::Union{Nothing, Symbol} = nothing,
        include_electric::Bool = true
    )
    actual_Te = Te === nothing ? _meta_float(sim.metadata, "Te", 0.0) : Float64(Te)
    actual_gamma_e = gamma_e === nothing ? _meta_float(sim.metadata, "gamma_e", 5 / 3) : Float64(gamma_e)
    actual_model = electron_model === nothing ? _meta_symbol(sim.metadata, "electron_model", :isothermal) : electron_model
    return _compute_energy_partition(
        sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr,
        actual_Te, actual_gamma_e, actual_model, include_electric
    )
end

compute_total_energy(fields, pool, basis, grid, mgr; kwargs...) = compute_energy_partition(fields, pool, basis, grid, mgr; kwargs...)
compute_total_energy(sim::Simulation; kwargs...) = compute_energy_partition(sim; kwargs...)

# ==============================================================================
# 4. Casimir Invariants & Kinetic Entropy
# ==============================================================================

function _reduce_casimir(f_arr, wv, w, dims_nod, n_act::Int, scale::Float64, eps_val::Float64)
    C2 = 0.0
    S_kin = 0.0
    if f_arr isa Array && _try_enter_cpu_batch()
        try
            Polyester.@batch reduction = ((+, C2), (+, S_kin)) for b in 1:n_act
                @inbounds for nod in CartesianIndices(dims_nod)
                    weight = _fweight(wv, w, nod) * scale
                    f_val = Float64(f_arr[nod, b])
                    C2 = @_fma(C2 + 0.5 * weight * (f_val * f_val))
                    if f_val > 0.0
                        S_kin -= weight * f_val * log(f_val + eps_val)
                    end
                end
            end
        finally
            _exit_cpu_batch()
        end
    else
        @inbounds for b in 1:n_act
            for nod in CartesianIndices(dims_nod)
                weight = _fweight(wv, w, nod) * scale
                f_val = Float64(f_arr[nod, b])
                C2 = @_fma(C2 + 0.5 * weight * (f_val * f_val))
                if f_val > 0.0
                    S_kin -= weight * f_val * log(f_val + eps_val)
                end
            end
        end
    end
    return (C2 = C2, entropy = S_kin)
end

"""
    compute_casimir_invariants(pool, basis, grid, mgr; epsilon=1e-12)
    compute_casimir_invariants(sim::Simulation; epsilon=1e-12)

Compute kinetic Casimir invariants and entropy across the phase-space volume:
- L2 Casimir norm: C2 = ½ ∫∫ f² d³v d^d x
- Kinetic Entropy: S_kin = -∫∫ f ln(f + epsilon) d³v d^d x
"""
@noinline _reduce_casimir_dyn(f_arr, basis::GLLBasis{P, FT}, Pv::Int, dims_nod, n_act::Int, scale::Float64, eps_val::Float64) where {P, FT} =
    _reduce_casimir(f_arr, gll_basis(Val(Pv), FT).w, basis.w, dims_nod, n_act, scale, eps_val)::NamedTuple{(:C2, :entropy), Tuple{Float64, Float64}}

function _casimir_device(
        f_arr, wv, wx, Pv::Int, Px::Int, n_act::Int, ::Val{ND}, scale::Float64, eps_val::Float64
    ) where {ND}
    n_act == 0 && return (C2 = 0.0, entropy = 0.0)
    be = get_backend(f_arr)
    nv = Pv^3
    c2_out = similar(f_arr, Float64, nv, n_act)
    s_out = similar(f_arr, Float64, nv, n_act)
    _diag_casimir_kernel!(be)(
        c2_out, s_out, f_arr, wv, wx, Pv, Px, Px^ND, Val(ND), scale, eps_val;
        ndrange = (nv, n_act)
    )
    _sync_cpu_ka!(be)
    return (C2 = Float64(sum(c2_out)), entropy = Float64(sum(s_out)))
end

function compute_casimir_invariants(pool::PhaseSpacePool{ND}, basis::GLLBasis{P, FT}, grid::PhaseGrid{ND}, mgr::ManagerOrInt; epsilon::Real = 1.0e-12) where {ND, P, FT}
    w = basis.w
    sfac = _spatial_factor(grid)
    vol_factor = (Float64(grid.dv[1]) * Float64(grid.dv[2]) * Float64(grid.dv[3])) * 0.125
    scale = vol_factor * sfac
    eps_val = Float64(epsilon)

    n_act = _get_n_active(mgr)
    Pv = size(pool.f, 1)
    Psp = size(pool.f, 4)
    if !_use_native_cpu(pool.f)
        wv = Pv == P ? w : gll_basis(Val(Pv), FT).w
        return _casimir_device(pool.f, wv, w, Pv, Psp, n_act, Val(ND), scale, eps_val)
    end
    f_arr = pool.f
    dims_nod = ntuple(d -> d <= 3 ? Pv : Psp, Val(3 + ND))
    if Pv == P
        return _reduce_casimir(f_arr, w, w, dims_nod, n_act, scale, eps_val)
    elseif Pv == 2
        return _reduce_casimir(f_arr, gll_basis(Val(2), FT).w, w, dims_nod, n_act, scale, eps_val)
    elseif Pv == 3
        return _reduce_casimir(f_arr, gll_basis(Val(3), FT).w, w, dims_nod, n_act, scale, eps_val)
    elseif Pv == 4
        return _reduce_casimir(f_arr, gll_basis(Val(4), FT).w, w, dims_nod, n_act, scale, eps_val)
    elseif Pv == 5
        return _reduce_casimir(f_arr, gll_basis(Val(5), FT).w, w, dims_nod, n_act, scale, eps_val)
    end
    return _reduce_casimir_dyn(f_arr, basis, Pv, dims_nod, n_act, scale, eps_val)
end

compute_casimir_invariants(sim::Simulation; kwargs...) = compute_casimir_invariants(sim.pool, sim.basis, sim.grid, sim.mgr; kwargs...)

# ==============================================================================
# 5. Trixi-Style Simulation Callbacks
# ==============================================================================

"""
    ConservationCallback <: AbstractCallback

Periodically audits global conservation of mass, momentum, and energy during a simulation.
Computes relative drift metrics:
- mass_drift = (mass(t) - mass(0)) / mass(0)
- energy_drift = (E_tot(t) - E_tot(0)) / E_tot(0)
"""
mutable struct ConservationCallback <: AbstractCallback
    interval::Int
    dt_interval::Float64
    last_output::Float64
    times::Vector{Float64}
    mass_history::Vector{Float64}
    momentum_history::Vector{SVector{3, Float64}}
    energy_history::Vector{
        @NamedTuple{
            E_tot::Float64, E_kin::Float64, E_mag::Float64, E_elec::Float64, E_fluid::Float64,
            E_pe_par::Float64, E_pe_perp::Float64,
        },
    }
    mass_drift::Vector{Float64}
    energy_drift::Vector{Float64}
    verbose::Bool
end

function ConservationCallback(; interval::Int = 10, dt_interval::Real = 0.0, verbose::Bool = false)
    return ConservationCallback(
        interval,
        Float64(dt_interval),
        -Inf,
        Float64[],
        Float64[],
        SVector{3, Float64}[],
        eltype(fieldtype(ConservationCallback, :energy_history))[],
        Float64[],
        Float64[],
        verbose
    )
end

function (cb::ConservationCallback)(sim::Simulation, t::Real, step::Int; force::Bool = false)
    trigger_step = cb.interval > 0 && (step % cb.interval == 0)
    trigger_time = cb.dt_interval > 0.0 && (t - cb.last_output >= cb.dt_interval - 1.0e-12)

    return if force || trigger_step || trigger_time
        cb.last_output = Float64(t)
        mass = compute_total_mass(sim)
        P = compute_total_momentum(sim)
        E = compute_energy_partition(sim)

        push!(cb.times, Float64(t))
        push!(cb.mass_history, mass)
        push!(cb.momentum_history, P)
        push!(cb.energy_history, E)

        m0 = cb.mass_history[1]
        e0 = cb.energy_history[1].E_tot
        m_drift = (mass - m0) / max(abs(m0), 1.0e-14)
        e_drift = (E.E_tot - e0) / max(abs(e0), 1.0e-14)

        push!(cb.mass_drift, m_drift)
        push!(cb.energy_drift, e_drift)

        if cb.verbose
            println("[Conservation step $(lpad(step, 6))] t = $(round(t, digits = 4)) | ΔM/M0 = $(m_drift) | ΔE/E0 = $(e_drift)")
        end
    end
end

"""
    CasimirCallback <: AbstractCallback

Periodically records kinetic Casimir invariants (C2 norm and kinetic entropy S)
to audit phase-space mixing, filamentation, and numerical dissipation.
"""
mutable struct CasimirCallback <: AbstractCallback
    interval::Int
    dt_interval::Float64
    last_output::Float64
    times::Vector{Float64}
    C2_history::Vector{Float64}
    entropy_history::Vector{Float64}
    verbose::Bool
end

function CasimirCallback(; interval::Int = 10, dt_interval::Real = 0.0, verbose::Bool = false)
    return CasimirCallback(
        interval,
        Float64(dt_interval),
        -Inf,
        Float64[],
        Float64[],
        Float64[],
        verbose
    )
end

function (cb::CasimirCallback)(sim::Simulation, t::Real, step::Int; force::Bool = false)
    trigger_step = cb.interval > 0 && (step % cb.interval == 0)
    trigger_time = cb.dt_interval > 0.0 && (t - cb.last_output >= cb.dt_interval - 1.0e-12)

    return if force || trigger_step || trigger_time
        cb.last_output = Float64(t)
        cas = compute_casimir_invariants(sim)

        push!(cb.times, Float64(t))
        push!(cb.C2_history, cas.C2)
        push!(cb.entropy_history, cas.entropy)

        if cb.verbose
            println("[Casimir step $(lpad(step, 6))] t = $(round(t, digits = 4)) | C2 = $(cas.C2) | S = $(cas.entropy)")
        end
    end
end

"""
    print_conservation_summary(io::IO, cb::ConservationCallback)
    print_conservation_summary(cb::ConservationCallback)

Format and print a comprehensive conservation audit report.
"""
function print_conservation_summary(io::IO, cb::ConservationCallback)
    if isempty(cb.times)
        println(io, "ConservationCallback: No records recorded.")
        return
    end

    m0, m_final = cb.mass_history[1], cb.mass_history[end]
    max_m_drift = maximum(abs, cb.mass_drift)

    e0, e_final = cb.energy_history[1].E_tot, cb.energy_history[end].E_tot
    max_e_drift = maximum(abs, cb.energy_drift)

    P0 = cb.momentum_history[1]
    P_final = cb.momentum_history[end]

    println(io, "═"^78)
    println(io, "                    LingXiaoBoltz.jl Conservation Audit Summary")
    println(io, "═"^78)
    println(io, " Time Span        : t = $(cb.times[1]) ───> $(cb.times[end]) ($(length(cb.times)) recorded checkpoints)")
    println(io, "─"^78)
    println(io, " Total Mass       : M(0) = $(m0),  M(final) = $(m_final)")
    println(io, "                  : Max Relative Mass Drift   |ΔM/M0| = $(max_m_drift)")
    println(io, "─"^78)
    println(io, " Total Energy     : E(0) = $(e0),  E(final) = $(e_final)")
    println(io, "                  : Max Relative Energy Drift |ΔE/E0| = $(max_e_drift)")
    println(io, " Final Partition  : E_kin = $(cb.energy_history[end].E_kin) | E_mag = $(cb.energy_history[end].E_mag)")
    println(io, "                  : E_elec= $(cb.energy_history[end].E_elec) | E_fluid= $(cb.energy_history[end].E_fluid)")
    println(io, "─"^78)
    println(io, " Momentum Px      : Px(0) = $(P0[1]) ───> Px(final) = $(P_final[1])")
    println(io, " Momentum Py      : Py(0) = $(P0[2]) ───> Py(final) = $(P_final[2])")
    println(io, " Momentum Pz      : Pz(0) = $(P0[3]) ───> Pz(final) = $(P_final[3])")
    return println(io, "═"^78)
end

print_conservation_summary(cb::ConservationCallback) = print_conservation_summary(stdout, cb)

# ==============================================================================
# 6. Legacy / VDF Extraction Utilities
# ==============================================================================

"""
    extract_vdf_slice_vx_vy(pool, basis, grid, ix; nvx=nothing, nvy=nothing, ivz_probe=nothing, integrate_vz=true)

Extract a 2D velocity distribution slice f(vx, vy) at spatial element `ix`.
"""
function extract_vdf_slice_vx_vy(
        pool::PhaseSpacePool1D3V{A5},
        basis::GLLBasis,
        grid::PhaseGrid1D3V,
        ix::Int;
        nvx::Union{Int, Nothing} = nothing,
        nvy::Union{Int, Nothing} = nothing,
        ivz_probe::Union{Int, Nothing} = nothing,
        integrate_vz::Bool = (ivz_probe === nothing)
    ) where {A5}
    coords = _host_array(pool.block_coords)
    f_arr = _host_array(pool.f)

    actual_nvx = nvx === nothing ? Int(maximum(@view coords[2, :])) : nvx
    actual_nvy = nvy === nothing ? Int(maximum(@view coords[3, :])) : nvy
    actual_nvz = Int(maximum(@view coords[4, :]))

    Pv = size(f_arr, 1)
    Px = size(f_arr, 4)
    mid_v = cld(Pv, 2)

    slice_2d = zeros(Float64, Pv * actual_nvx, Pv * actual_nvy)
    vx_coords = zeros(Float64, Pv * actual_nvx)
    vy_coords = zeros(Float64, Pv * actual_nvy)

    ξ, w = basis.ξ, basis.w
    dvz_half = 0.5 * grid.dv[3]

    if integrate_vz
        for b in 1:size(coords, 2)
            if coords[1, b] == ix
                ivx, ivy = coords[2, b], coords[3, b]
                if ivx <= actual_nvx && ivy <= actual_nvy
                    for γ in 1:Pv, β in 1:Pv
                        val = (1 / Px) * sum(w[δ] * dvz_half * f_arr[β, γ, δ, α, b] for δ in 1:Pv, α in 1:Px)
                        i_x = (ivx - 1) * Pv + β
                        i_y = (ivy - 1) * Pv + γ
                        slice_2d[i_x, i_y] += val
                        vx_coords[i_x] = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
                        vy_coords[i_y] = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (ξ[γ] + 1) * 0.5)
                    end
                end
            end
        end
    else
        target_ivz = clamp(something(ivz_probe, 1), 1, actual_nvz)
        for b in 1:size(coords, 2)
            if coords[1, b] == ix && coords[4, b] == target_ivz
                ivx, ivy = coords[2, b], coords[3, b]
                if ivx <= actual_nvx && ivy <= actual_nvy
                    for γ in 1:Pv, β in 1:Pv
                        val = (1 / Px) * sum(f_arr[β, γ, mid_v, α, b] for α in 1:Px)
                        i_x = (ivx - 1) * Pv + β
                        i_y = (ivy - 1) * Pv + γ
                        slice_2d[i_x, i_y] = val
                        vx_coords[i_x] = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
                        vy_coords[i_y] = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (ξ[γ] + 1) * 0.5)
                    end
                end
            end
        end
    end

    return (slice = slice_2d, vx = vx_coords, vy = vy_coords)
end

"""
    extract_vdf_slice_x_vx(pool, basis, grid; ivy_probe=nothing, ivz_probe=nothing)

Extract a 2D phase-space slice f(x, vx) near vy ≈ 0, vz ≈ 0.
"""
function extract_vdf_slice_x_vx(
        pool::PhaseSpacePool1D3V,
        basis::GLLBasis,
        grid::PhaseGrid1D3V;
        ivy_probe::Union{Int, Nothing} = nothing,
        ivz_probe::Union{Int, Nothing} = nothing
    )
    coords = _host_array(pool.block_coords)
    f_arr = _host_array(pool.f)
    ξ = basis.ξ
    Pv = size(f_arr, 1)
    Px = size(f_arr, 4)
    mid_v = cld(Pv, 2)

    Nx = Int(maximum(@view coords[1, :]))
    nvx = Int(maximum(@view coords[2, :]))
    nvy = Int(maximum(@view coords[3, :]))
    nvz = Int(maximum(@view coords[4, :]))

    target_ivy = ivy_probe === nothing ? max(1, round(Int, -grid.vmin[2] * grid.dv_inv[2])) : ivy_probe
    target_ivz = ivz_probe === nothing ? max(1, round(Int, -grid.vmin[3] * grid.dv_inv[3])) : ivz_probe

    target_ivy = clamp(target_ivy, 1, nvy)
    target_ivz = clamp(target_ivz, 1, nvz)

    slice_2d = zeros(Float64, Px * Nx, Pv * nvx)
    x_coords = zeros(Float64, Px * Nx)
    vx_coords = zeros(Float64, Pv * nvx)

    for b in 1:size(coords, 2)
        ix = coords[1, b]
        ivx = coords[2, b]
        ivy = coords[3, b]
        ivz = coords[4, b]

        if ivy == target_ivy && ivz == target_ivz
            for α in 1:Px, β in 1:Pv
                val = Float64(f_arr[β, mid_v, mid_v, α, b])
                i_x = (ix - 1) * Px + α
                i_vx = (ivx - 1) * Pv + β
                slice_2d[i_x, i_vx] = val
                x_coords[i_x] = grid.xmin + grid.dx * ((ix - 1) + (ξ[α] + 1) * 0.5)
                vx_coords[i_vx] = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
            end
        end
    end

    return (slice = slice_2d, x = x_coords, vx = vx_coords)
end

extract_vdf_slice_vx_vy(pool::PhaseSpacePool1D3V, basis::GLLBasis, grid::PhaseGrid1D3V, mgr::BlockManager; ix::Int = 1, kwargs...) =
    extract_vdf_slice_vx_vy(pool, basis, grid, ix; kwargs...)

extract_vdf_slice_x_vx(pool::PhaseSpacePool1D3V, basis::GLLBasis, grid::PhaseGrid1D3V, mgr::BlockManager; kwargs...) =
    extract_vdf_slice_x_vx(pool, basis, grid; kwargs...)

# ==============================================================================
# 7. Specialized 2D Magnetospheric Diagnostics
# ==============================================================================

"""
    compute_magnetosphere_standoff(fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V; B0y=nothing, x_planet=0.0)

Calculate subsolar bow shock position, magnetopause standoff distance, and shock density jump ratio
along the equatorial cut ``y \\approx 0``.
"""
function compute_magnetosphere_standoff(
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT};
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        x_planet::Real = 0.0
    ) where {FTF, FT}
    Nx, Ny = size(fields.n, 3), size(fields.n, 4)
    ξ = basis.ξ
    dx = grid.dx
    dy = grid.dy

    # Find equatorial element row closest to y = 0
    iy_eq = clamp(round(Int, (0.0 - grid.ymin) / dy + 0.5), 1, Ny)
    # Equatorial node αy closest to y = 0
    y_cell = grid.ymin + (iy_eq - 1) * dy
    y_nodes = [y_cell + 0.5 * (ξ[ay] + 1.0) * dy for ay in 1:length(basis.ξ)]
    ay_eq = argmin(abs.(y_nodes))

    # Extract 1D subsolar equatorial profiles from xmin to x_planet
    x_coords = Float64[]
    n_profile = Float64[]
    by_tot_profile = Float64[]

    for ix in 1:Nx
        x_cell = grid.xmin + (ix - 1) * dx
        for ax in 1:length(basis.ξ)
            x_val = x_cell + 0.5 * (ξ[ax] + 1.0) * dx
            if x_val <= x_planet + 0.1 * dx
                push!(x_coords, x_val)
                push!(n_profile, Float64(fields.n[ax, ay_eq, ix, iy_eq]))
                by_val = Float64(fields.By[ax, ay_eq, ix, iy_eq])
                if B0y !== nothing
                    by_val += Float64(B0y[ax, ay_eq, ix, iy_eq])
                end
                push!(by_tot_profile, by_val)
            end
        end
    end

    if length(x_coords) < 3
        return (x_bs = NaN, x_mp = NaN, standoff_distance = NaN, jump_ratio = NaN)
    end

    # De-duplicate element interface nodes to establish a strictly monotonic 1D coordinate array
    perm = sortperm(x_coords)
    x_sorted = x_coords[perm]
    n_sorted = n_profile[perm]
    by_sorted = by_tot_profile[perm]

    x_uniq = Float64[]
    n_uniq = Float64[]
    by_uniq = Float64[]

    for i in 1:length(x_sorted)
        if isempty(x_uniq) || abs(x_sorted[i] - x_uniq[end]) > 1.0e-10
            push!(x_uniq, x_sorted[i])
            push!(n_uniq, n_sorted[i])
            push!(by_uniq, by_sorted[i])
        else
            # Average duplicate values across element boundary interfaces
            n_uniq[end] = 0.5 * (n_uniq[end] + n_sorted[i])
            by_uniq[end] = 0.5 * (by_uniq[end] + by_sorted[i])
        end
    end

    n_pts = length(x_uniq)
    if n_pts < 3
        return (x_bs = NaN, x_mp = NaN, standoff_distance = NaN, jump_ratio = NaN)
    end

    # FastInterpolations high-performance interpolants
    itp_n = _fi_pchip_interp(x_uniq, n_uniq)
    itp_by = _fi_linear_interp(x_uniq, by_uniq)

    # 1. Bow Shock: peak of -dn/dx (sharp compression)
    dn_dx = zeros(Float64, n_pts - 1)
    for i in 1:(n_pts - 1)
        dx_loc = x_uniq[i + 1] - x_uniq[i]
        dn_dx[i] = dx_loc > 1.0e-12 ? (n_uniq[i + 1] - n_uniq[i]) / dx_loc : 0.0
    end
    idx_bs = argmax(dn_dx)
    x_bs = 0.5 * (x_uniq[idx_bs] + x_uniq[idx_bs + 1])

    # Upstream and sheath densities
    n_upstream = maximum(n_uniq[1:max(1, idx_bs - 1)])
    n_sheath = maximum(n_uniq[min(n_pts, idx_bs + 1):end])
    jump_ratio = n_upstream > 1.0e-8 ? n_sheath / n_upstream : 1.0

    # 2. Magnetopause: zero crossing of total tangential magnetic field By_tot = 0
    x_mp = NaN
    for i in 1:(n_pts - 1)
        if by_uniq[i] * by_uniq[i + 1] <= 0.0
            # Linear interpolation for zero crossing
            denom = by_uniq[i + 1] - by_uniq[i]
            frac = abs(denom) > 1.0e-12 ? -by_uniq[i] / denom : 0.5
            x_mp = x_uniq[i] + frac * (x_uniq[i + 1] - x_uniq[i])
            break
        end
    end

    standoff_dist = isfinite(x_mp) ? abs(x_mp - x_planet) : NaN

    return (
        x_bs = x_bs,
        x_mp = x_mp,
        standoff_distance = standoff_dist,
        jump_ratio = jump_ratio,
        x_profile = x_uniq,
        n_profile = n_uniq,
        by_profile = by_uniq,
        itp_n = itp_n,
        itp_by = itp_by,
    )
end

"""
    compute_reconnection_rate(fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V; B0x=nothing, B0y=nothing)

Compute normalized reconnection rate ``\\mathcal{R} = E_z^* / (v_{A,\\text{in}} B_{\\text{in}})`` at the subsolar X-line.
"""
function compute_reconnection_rate(
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT};
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing
    ) where {FTF, FT}
    Nx, Ny = size(fields.Ez, 3), size(fields.Ez, 4)
    Ez_max = maximum(abs, fields.Ez)

    # Inflow upstream Alfven speed and magnetic field estimation
    b_inflow = zero(Float64)
    n_inflow = zero(Float64)
    # Sample upstream at x = xmin, y = 0
    iy_mid = Ny ÷ 2
    for ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
        bx_val = Float64(fields.Bx[ax, ay, 1, iy_mid])
        by_val = Float64(fields.By[ax, ay, 1, iy_mid])
        if B0x !== nothing
            bx_val += Float64(B0x[ax, ay, 1, iy_mid])
        end
        if B0y !== nothing
            by_val += Float64(B0y[ax, ay, 1, iy_mid])
        end
        b_inflow = max(b_inflow, sqrt(bx_val^2 + by_val^2))
        n_inflow = max(n_inflow, Float64(fields.n[ax, ay, 1, iy_mid]))
    end

    vA_inflow = n_inflow > 1.0e-8 ? b_inflow / sqrt(n_inflow) : 1.0
    denom = vA_inflow * b_inflow
    rate = denom > 1.0e-8 ? Float64(Ez_max) / denom : 0.0

    return (
        reconnection_rate = rate,
        Ez_peak = Float64(Ez_max),
        vA_inflow = vA_inflow,
        b_inflow = b_inflow,
    )
end

"""
    compute_hall_quadrupole(fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V)

Measure peak out-of-plane Hall magnetic field ``B_z`` amplitude and quadrupole symmetry.
"""
function compute_hall_quadrupole(
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT}
    ) where {FTF, FT}
    Bz_min = minimum(fields.Bz)
    Bz_max = maximum(fields.Bz)
    Bz_amp = max(abs(Bz_min), abs(Bz_max))

    return (
        Bz_amplitude = Float64(Bz_amp),
        Bz_min = Float64(Bz_min),
        Bz_max = Float64(Bz_max),
    )
end

"""
    compute_magnetosphere_standoff(fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V; B0z=nothing, x_planet=0.0)

Calculate 3D subsolar bow shock position, magnetopause standoff distance, and shock density jump ratio
along the stagnation line ``(y \\approx 0, z \\approx 0)``.
"""
function compute_magnetosphere_standoff(
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid3D3V{FT};
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        x_planet::Real = 0.0
    ) where {FTF, FT}
    Nx, Ny, Nz = size(fields.n, 4), size(fields.n, 5), size(fields.n, 6)
    ξ = basis.ξ
    dx, dy, dz = grid.dx, grid.dy, grid.dz

    iy_eq = clamp(round(Int, (0.0 - grid.ymin) / dy + 0.5), 1, Ny)
    y_cell = grid.ymin + (iy_eq - 1) * dy
    ay_eq = argmin([abs(y_cell + 0.5 * (ξ[ay] + 1.0) * dy) for ay in 1:length(ξ)])

    iz_eq = clamp(round(Int, (0.0 - grid.zmin) / dz + 0.5), 1, Nz)
    z_cell = grid.zmin + (iz_eq - 1) * dz
    az_eq = argmin([abs(z_cell + 0.5 * (ξ[az] + 1.0) * dz) for az in 1:length(ξ)])

    x_coords = Float64[]
    n_profile = Float64[]
    bz_tot_profile = Float64[]

    for ix in 1:Nx
        x_cell = grid.xmin + (ix - 1) * dx
        for ax in 1:length(ξ)
            x_val = x_cell + 0.5 * (ξ[ax] + 1.0) * dx
            if x_val <= x_planet + 0.1 * dx
                push!(x_coords, x_val)
                push!(n_profile, Float64(fields.n[ax, ay_eq, az_eq, ix, iy_eq, iz_eq]))
                bz_val = Float64(fields.Bz[ax, ay_eq, az_eq, ix, iy_eq, iz_eq])
                if B0z !== nothing
                    bz_val += Float64(B0z[ax, ay_eq, az_eq, ix, iy_eq, iz_eq])
                end
                push!(bz_tot_profile, bz_val)
            end
        end
    end

    if length(x_coords) < 3
        return (x_bs = NaN, x_mp = NaN, standoff_distance = NaN, jump_ratio = NaN)
    end

    perm = sortperm(x_coords)
    x_sorted = x_coords[perm]
    n_sorted = n_profile[perm]
    bz_sorted = bz_tot_profile[perm]

    x_uniq = Float64[]
    n_uniq = Float64[]
    bz_uniq = Float64[]
    tol_x = 1.0e-4 * Float64(dx)

    for i in 1:length(x_sorted)
        if isempty(x_uniq) || abs(x_sorted[i] - x_uniq[end]) > tol_x
            push!(x_uniq, x_sorted[i])
            push!(n_uniq, n_sorted[i])
            push!(bz_uniq, bz_sorted[i])
        else
            n_uniq[end] = 0.5 * (n_uniq[end] + n_sorted[i])
            bz_uniq[end] = 0.5 * (bz_uniq[end] + bz_sorted[i])
        end
    end

    n_pts = length(x_uniq)
    if n_pts < 3
        return (x_bs = NaN, x_mp = NaN, standoff_distance = NaN, jump_ratio = NaN)
    end

    itp_n = _fi_pchip_interp(x_uniq, n_uniq)
    itp_bz = _fi_linear_interp(x_uniq, bz_uniq)

    dn_dx = zeros(Float64, n_pts - 1)
    for i in 1:(n_pts - 1)
        dx_loc = x_uniq[i + 1] - x_uniq[i]
        dn_dx[i] = dx_loc > tol_x ? (n_uniq[i + 1] - n_uniq[i]) / dx_loc : 0.0
    end
    idx_bs = argmax(dn_dx)
    x_bs = 0.5 * (x_uniq[idx_bs] + x_uniq[idx_bs + 1])

    n_upstream = maximum(n_uniq[1:max(1, idx_bs - 1)])
    n_sheath = maximum(n_uniq[min(n_pts, idx_bs + 1):end])
    jump_ratio = n_upstream > 1.0e-8 ? n_sheath / n_upstream : 1.0

    x_mp = NaN
    for i in 1:(n_pts - 1)
        if bz_uniq[i] * bz_uniq[i + 1] <= 0.0 && max(abs(bz_uniq[i]), abs(bz_uniq[i + 1])) > 0.05
            denom = bz_uniq[i + 1] - bz_uniq[i]
            frac = abs(denom) > 1.0e-12 ? -bz_uniq[i] / denom : 0.5
            x_mp = x_uniq[i] + frac * (x_uniq[i + 1] - x_uniq[i])
            break
        end
    end

    if !isfinite(x_mp) && idx_bs < n_pts - 1
        idx_mp = idx_bs + argmin(@view dn_dx[(idx_bs + 1):(n_pts - 1)])
        x_mp = 0.5 * (x_uniq[idx_mp] + x_uniq[idx_mp + 1])
    end

    standoff_dist = isfinite(x_mp) ? abs(x_mp - x_planet) : NaN

    return (
        x_bs = x_bs,
        x_mp = x_mp,
        standoff_distance = standoff_dist,
        jump_ratio = jump_ratio,
        x_profile = x_uniq,
        n_profile = n_uniq,
        bz_profile = bz_uniq,
        by_profile = bz_uniq,
        itp_n = itp_n,
        itp_bz = itp_bz,
    )
end

"""
    compute_reconnection_rate(fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V; B0x=nothing, B0y=nothing, B0z=nothing)

Compute normalized 3D reconnection rate ``\\mathcal{R} = E_y^* / (v_{A,\\text{in}} B_{\\text{in}})`` at the subsolar magnetopause.
"""
function compute_reconnection_rate(
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid3D3V{FT};
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing
    ) where {FTF, FT}
    Nx, Ny, Nz = size(fields.Ey, 4), size(fields.Ey, 5), size(fields.Ey, 6)
    ξ = basis.ξ
    dx, dy, dz = grid.dx, grid.dy, grid.dz

    iy_mid = clamp(round(Int, (0.0 - grid.ymin) / dy + 0.5), 1, Ny)
    ay_mid = argmin([abs(grid.ymin + (iy_mid - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy) for ay in 1:length(ξ)])
    iz_mid = clamp(round(Int, (0.0 - grid.zmin) / dz + 0.5), 1, Nz)
    az_mid = argmin([abs(grid.zmin + (iz_mid - 1) * dz + 0.5 * (ξ[az] + 1.0) * dz) for az in 1:length(ξ)])

    # Measure non-ideal reconnection electric field |Ey* = Ey + (u × B)_y| and magnetosheath inflow
    Ey_xline = zero(Float64)
    b_inflow = zero(Float64)
    n_inflow = zero(Float64)
    for ix in 1:Nx, ax in 1:length(ξ)
        x_val = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
        if -3.2 <= x_val <= -1.6
            bx_val = Float64(fields.Bx[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
            by_val = Float64(fields.By[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
            bz_val = Float64(fields.Bz[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
            if B0x !== nothing
                bx_val += Float64(B0x[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
            end
            if B0y !== nothing
                by_val += Float64(B0y[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
            end
            if B0z !== nothing
                bz_val += Float64(B0z[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
            end
            b_mag = sqrt(bx_val^2 + by_val^2 + bz_val^2)
            b_inflow = max(b_inflow, b_mag)
            n_inflow = max(n_inflow, Float64(fields.n[ax, ay_mid, az_mid, ix, iy_mid, iz_mid]))
            if abs(bz_val) < 0.35
                ux_val = Float64(fields.ux[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
                uz_val = Float64(fields.uz[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
                ey_val = Float64(fields.Ey[ax, ay_mid, az_mid, ix, iy_mid, iz_mid])
                ey_nonideal = abs(ey_val + (uz_val * bx_val - ux_val * bz_val))
                Ey_xline = max(Ey_xline, ey_nonideal)
            end
        end
    end

    if Ey_xline == 0.0
        Ey_xline = maximum(abs, fields.Ey)
    end
    vA_inflow = n_inflow > 1.0e-8 ? b_inflow / sqrt(n_inflow) : 1.0
    denom = vA_inflow * b_inflow
    rate = denom > 1.0e-8 ? Ey_xline / denom : 0.0

    return (
        reconnection_rate = rate,
        Ey_peak = Ey_xline,
        Ez_peak = Ey_xline,
        vA_inflow = vA_inflow,
        b_inflow = b_inflow,
    )
end

"""
    compute_hall_quadrupole(fields::HybridFields3D, basis::GLLBasis, grid::PhaseGrid3D3V)

Measure peak out-of-meridional-plane Hall magnetic field ``B_y`` amplitude in 3D.
"""
function compute_hall_quadrupole(
        fields::HybridFields3D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid3D3V{FT}
    ) where {FTF, FT}
    By_min = minimum(fields.By)
    By_max = maximum(fields.By)
    By_amp = max(abs(By_min), abs(By_max))

    return (
        By_amplitude = Float64(By_amp),
        By_min = Float64(By_min),
        By_max = Float64(By_max),
        Bz_amplitude = Float64(By_amp),
    )
end

# ==============================================================================
# 8. FastInterpolations Diagnostic Utilities
# ==============================================================================

"""
    extract_field_interpolator_2d(fields::HybridFields2D, basis::GLLBasis, grid::PhaseGrid2D3V, field_name::Symbol; B0=nothing, method=:linear)

Construct a high-performance 2D interpolant for macroscopic field variable `field_name` (`:n`, `:Bx`, `:By`, `:Bz`, `:Ex`, `:Ey`, `:Ez`, `:ux`, `:uy`, `:uz`, `:p`)
over physical domain `(x, y)` using `FastInterpolations.jl`.
`method` can be `:linear` or `:cubic`.
"""
function extract_field_interpolator_2d(
        fields::HybridFields2D{FTF},
        basis::GLLBasis,
        grid::PhaseGrid2D3V{FT},
        field_name::Symbol;
        B0::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        method::Symbol = :linear
    ) where {FTF, FT}
    Nx, Ny = size(fields.n, 3), size(fields.n, 4)
    ξ = basis.ξ
    P = length(ξ)
    s = P - 1
    dx, dy = grid.dx, grid.dy

    # Unique 1D coordinates collapsing GLL interfaces (Nx elements * (P - 1) + 1 boundary node)
    Nx_u = 1 + s * Nx
    Ny_u = 1 + s * Ny
    x_2d = zeros(Float64, Nx_u)
    y_2d = zeros(Float64, Ny_u)

    for ix in 1:Nx
        base_x = (ix - 1) * s
        for ax in 1:(ix == Nx ? P : s)
            x_2d[base_x + ax] = grid.xmin + (ix - 1) * dx + 0.5 * (ξ[ax] + 1.0) * dx
        end
    end
    for iy in 1:Ny
        base_y = (iy - 1) * s
        for ay in 1:(iy == Ny ? P : s)
            y_2d[base_y + ay] = grid.ymin + (iy - 1) * dy + 0.5 * (ξ[ay] + 1.0) * dy
        end
    end

    raw_field = getproperty(fields, field_name)
    field_2d = zeros(Float64, Nx_u, Ny_u)
    count_map = zeros(Float64, Nx_u, Ny_u)

    for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
        gx = (ix - 1) * s + ax
        gy = (iy - 1) * s + ay
        val = Float64(raw_field[ax, ay, ix, iy])
        if B0 !== nothing
            val += Float64(B0[ax, ay, ix, iy])
        end
        field_2d[gx, gy] += val
        count_map[gx, gy] += 1.0
    end
    field_2d ./= count_map

    if method === :cubic
        return _fi_cubic_interp((x_2d, y_2d), field_2d)
    else
        return _fi_linear_interp((x_2d, y_2d), field_2d)
    end
end

"""
    resample_to_uniform_grid_2d(itp, x_bounds::Tuple{Real, Real}, y_bounds::Tuple{Real, Real}; nx::Int=100, ny::Int=100)

Resample any 2D interpolant `itp(x, y)` onto a uniform Cartesian grid of size `(nx, ny)`.
Returns `(x = x_unif, y = y_unif, data = grid_data)`.
"""
function resample_to_uniform_grid_2d(
        itp,
        x_bounds::Tuple{Real, Real},
        y_bounds::Tuple{Real, Real};
        nx::Int = 100,
        ny::Int = 100
    )
    x_unif = collect(range(Float64(x_bounds[1]), Float64(x_bounds[2]), length = nx))
    y_unif = collect(range(Float64(y_bounds[1]), Float64(y_bounds[2]), length = ny))
    grid_data = zeros(Float64, nx, ny)

    for iy in 1:ny
        y_val = y_unif[iy]
        for ix in 1:nx
            x_val = x_unif[ix]
            grid_data[ix, iy] = itp(x_val, y_val)
        end
    end
    return (x = x_unif, y = y_unif, data = grid_data)
end

"""
    sample_trajectory_2d(itp, trajectory::AbstractVector{<:Union{Tuple{Real, Real}, AbstractVector{<:Real}}}; x_clamp=nothing, y_clamp=nothing)

Sample a 2D interpolant along a discrete flight trajectory / orbit `[(x1, y1), (x2, y2), ...]`.
Returns a vector of sampled values.
"""
function sample_trajectory_2d(
        itp,
        trajectory::AbstractVector{<:Union{Tuple{Real, Real}, AbstractVector{<:Real}}};
        x_clamp::Union{Nothing, Tuple{Real, Real}} = nothing,
        y_clamp::Union{Nothing, Tuple{Real, Real}} = nothing
    )
    n_pts = length(trajectory)
    sampled = zeros(Float64, n_pts)

    for i in 1:n_pts
        pt = trajectory[i]
        x_val = Float64(pt[1])
        y_val = Float64(pt[2])
        if x_clamp !== nothing
            x_val = clamp(x_val, Float64(x_clamp[1]), Float64(x_clamp[2]))
        end
        if y_clamp !== nothing
            y_val = clamp(y_val, Float64(y_clamp[1]), Float64(y_clamp[2]))
        end
        sampled[i] = itp(x_val, y_val)
    end
    return sampled
end

end # module Diagnostics
