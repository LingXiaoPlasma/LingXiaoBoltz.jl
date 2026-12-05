module Obstacles

using LinearAlgebra: dot, norm
using LingXiaoBase: LingXiaoBase, CylinderShape, EllipsoidShape, SphereShape, contains_point,
    geo_shape, signed_distance, surface_normal
using StaticArrays
using ..BasisGLL: GLLBasis, gll_basis, _sv_get
using ..Grids: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using ..Workspace: StepWorkspace
using KernelAbstractions
using ..BackendServices: _sync_cpu_ka!
using ..KernelsVlasovCPU: _use_native_cpu

export AbstractObstacle,
    SphericalObstacle,
    CylindricalObstacle,
    EllipsoidalObstacle,
    is_inside_obstacle,
    obstacle_distance,
    obstacle_normal,
    apply_obstacle_particles_2d!,
    apply_obstacle_fields_2d!,
    apply_obstacle_particles_3d!,
    apply_obstacle_fields_3d!

"""
    SphericalObstacle{FT}

Immersed spherical body (e.g. planet, moon, spacecraft) placed within the computational domain.

# Fields
- `center::SVector{3, FT}`: Obstacle center position ``(x_B, y_B, z_B)``
- `radius::FT`: Physical obstacle radius ``R_B``
- `particle_bc::Symbol`: Particle surface interaction (`:absorbing`, `:specular`, `:thermal`)
- `field_bc::Symbol`: Electromagnetic core boundary condition (`:conducting`, `:superconducting`, `:dielectric`, `:insulating`)
- `core_resistivity::FT`: Core plasma resistivity ``\eta_{\text{core}}``
- `surface_temp::FT`: Surface temperature for thermal emission / neutralization
- `penalization_rate::FT`: Volume penalization damping rate for conducting boundary (default 0.05)
"""
abstract type AbstractObstacle{FT} <: LingXiaoBase.AbstractObstacle end

const _VALID_FIELD_BC = (:conducting, :superconducting, :dielectric, :insulating)
const _VALID_PARTICLE_BC = (:absorbing, :specular, :thermal, :reservoir)

@inline function _validate_field_bc(field_bc::Symbol)
    field_bc in _VALID_FIELD_BC || throw(
        ArgumentError("invalid field_bc = $(repr(field_bc)); expected one of $_VALID_FIELD_BC")
    )
    return field_bc
end

@inline function _validate_particle_bc(particle_bc::Symbol)
    particle_bc in _VALID_PARTICLE_BC || throw(
        ArgumentError("invalid particle_bc = $(repr(particle_bc)); expected one of $_VALID_PARTICLE_BC")
    )
    return particle_bc
end

struct SphericalObstacle{FT} <: AbstractObstacle{FT}
    shape::SphereShape{FT}
    particle_bc::Symbol
    field_bc::Symbol
    core_resistivity::FT
    surface_temp::FT
    penalization_rate::FT
    reservoir_n::FT
    reservoir_T::FT
    reservoir_r_max::FT
    reservoir_taper::FT
    line_tied_B1::Bool
end

SphericalObstacle{FT}(
    shape::SphereShape{FT},
    particle_bc::Symbol,
    field_bc::Symbol,
    core_resistivity,
    surface_temp,
    penalization_rate,
) where {FT} = SphericalObstacle{FT}(
    shape, particle_bc, field_bc,
    FT(core_resistivity), FT(surface_temp), FT(penalization_rate),
    FT(0.35), FT(surface_temp), shape.radius, FT(0.5), false
)

@inline function Base.getproperty(o::SphericalObstacle, s::Symbol)
    s === :center && return getfield(o, :shape).center
    s === :radius && return getfield(o, :shape).radius
    return getfield(o, s)
end

Base.propertynames(::SphericalObstacle) = (
    :center, :radius, :shape, :particle_bc, :field_bc,
    :core_resistivity, :surface_temp, :penalization_rate,
    :reservoir_n, :reservoir_T, :reservoir_r_max, :reservoir_taper, :line_tied_B1,
)

function SphericalObstacle(;
        center::Tuple{Real, Real, Real} = (0.0, 0.0, 0.0),
        radius::Real = 1.0,
        particle_bc::Symbol = :absorbing,
        field_bc::Symbol = :conducting,
        core_resistivity::Real = 0.0,
        surface_temp::Real = 0.1,
        penalization_rate::Real = 0.05,
        reservoir_n::Real = 0.35,
        reservoir_T::Real = surface_temp,
        reservoir_r_max::Real = radius,
        reservoir_taper::Real = 0.5,
        line_tied_B1::Bool = false,
        FT::Type = Float64
    )
    _validate_particle_bc(particle_bc)
    _validate_field_bc(field_bc)
    shape = SphereShape{FT}(SVector{3, FT}(center[1], center[2], center[3]), FT(radius))
    return SphericalObstacle{FT}(
        shape,
        particle_bc,
        field_bc,
        FT(core_resistivity),
        FT(surface_temp),
        FT(penalization_rate),
        FT(reservoir_n),
        FT(reservoir_T),
        FT(reservoir_r_max),
        FT(reservoir_taper),
        line_tied_B1
    )
end

# ------------------------------------------------------------------------------
# Non-spherical bodies
# ------------------------------------------------------------------------------

"""
    CylindricalObstacle(; center, radius, axis = :z, ...)

An infinitely long circular cylinder of `radius` about `center`, with its axis along
`axis` (`:x`, `:y` or `:z`).  The mask is translationally invariant along the axis;
finite-length bodies are not modelled.
"""
struct CylindricalObstacle{FT} <: AbstractObstacle{FT}
    shape::CylinderShape{FT}
    axis::Symbol
    particle_bc::Symbol
    field_bc::Symbol
    core_resistivity::FT
    surface_temp::FT
    penalization_rate::FT
    reservoir_n::FT
    reservoir_T::FT
    reservoir_r_max::FT
    reservoir_taper::FT
    line_tied_B1::Bool
end

CylindricalObstacle{FT}(
    shape::CylinderShape{FT},
    axis::Symbol,
    particle_bc::Symbol,
    field_bc::Symbol,
    core_resistivity,
    surface_temp,
    penalization_rate,
) where {FT} = CylindricalObstacle{FT}(
    shape, axis, particle_bc, field_bc,
    FT(core_resistivity), FT(surface_temp), FT(penalization_rate),
    FT(0.35), FT(surface_temp), shape.radius, FT(0.5), false
)

@inline function Base.getproperty(o::CylindricalObstacle, s::Symbol)
    s === :center && return getfield(o, :shape).center
    s === :radius && return getfield(o, :shape).radius
    return getfield(o, s)
end

Base.propertynames(::CylindricalObstacle) = (
    :center, :radius, :axis, :shape, :particle_bc, :field_bc,
    :core_resistivity, :surface_temp, :penalization_rate,
    :reservoir_n, :reservoir_T, :reservoir_r_max, :reservoir_taper, :line_tied_B1,
)

function CylindricalObstacle(;
        center::Tuple{Real, Real, Real} = (0.0, 0.0, 0.0),
        radius::Real = 1.0,
        axis::Symbol = :z,
        particle_bc::Symbol = :absorbing,
        field_bc::Symbol = :conducting,
        core_resistivity::Real = 0.0,
        surface_temp::Real = 0.1,
        penalization_rate::Real = 0.05,
        reservoir_n::Real = 0.35,
        reservoir_T::Real = surface_temp,
        reservoir_r_max::Real = radius,
        reservoir_taper::Real = 0.5,
        line_tied_B1::Bool = false,
        FT::Type = Float64
    )
    axis in (:x, :y, :z) ||
        throw(ArgumentError("axis must be :x, :y or :z, got $(repr(axis))"))
    _validate_particle_bc(particle_bc)
    _validate_field_bc(field_bc)
    shape = CylinderShape(
        SVector{3, FT}(center[1], center[2], center[3]),
        FT(radius),
        Inf;
        axis = axis,
    )
    return CylindricalObstacle{FT}(
        shape,
        axis,
        particle_bc,
        field_bc,
        FT(core_resistivity),
        FT(surface_temp),
        FT(penalization_rate),
        FT(reservoir_n),
        FT(reservoir_T),
        FT(reservoir_r_max),
        FT(reservoir_taper),
        line_tied_B1
    )
end

"""
    EllipsoidalObstacle(; center, semi_axes, ...)

A triaxial ellipsoid centred at `center` with principal semi-axes `semi_axes`.
A sphere is recovered by `semi_axes = (R, R, R)`.
"""
struct EllipsoidalObstacle{FT} <: AbstractObstacle{FT}
    shape::EllipsoidShape{FT}
    particle_bc::Symbol
    field_bc::Symbol
    core_resistivity::FT
    surface_temp::FT
    penalization_rate::FT
end

@inline function Base.getproperty(o::EllipsoidalObstacle, s::Symbol)
    s === :center && return getfield(o, :shape).center
    s === :semi_axes && return getfield(o, :shape).radii
    return getfield(o, s)
end

Base.propertynames(::EllipsoidalObstacle) = (
    :center, :semi_axes, :shape, :particle_bc, :field_bc,
    :core_resistivity, :surface_temp, :penalization_rate,
)

function EllipsoidalObstacle(;
        center::Tuple{Real, Real, Real} = (0.0, 0.0, 0.0),
        semi_axes::Tuple{Real, Real, Real} = (1.0, 1.0, 1.0),
        particle_bc::Symbol = :absorbing,
        field_bc::Symbol = :conducting,
        core_resistivity::Real = 0.0,
        surface_temp::Real = 0.1,
        penalization_rate::Real = 0.05,
        FT::Type = Float64
    )
    any(a -> a <= 0, semi_axes) &&
        throw(ArgumentError("semi_axes must be strictly positive, got $semi_axes"))
    _validate_particle_bc(particle_bc)
    _validate_field_bc(field_bc)
    shape = EllipsoidShape{FT}(
        SVector{3, FT}(center[1], center[2], center[3]),
        SVector{3, FT}(semi_axes[1], semi_axes[2], semi_axes[3]),
    )
    return EllipsoidalObstacle{FT}(
        shape,
        particle_bc,
        field_bc,
        FT(core_resistivity),
        FT(surface_temp),
        FT(penalization_rate)
    )
end

@inline LingXiaoBase.geo_shape(obs::Union{SphericalObstacle, CylindricalObstacle, EllipsoidalObstacle}) =
    getfield(obs, :shape)

# A length scale for the smooth ramp that pins the fields.  For the sphere and the
# cylinder this is the radius; for the ellipsoid it is the shortest semi-axis, the
# direction the ramp has to fit inside.
@inline characteristic_length(obs::SphericalObstacle) = obs.radius
@inline characteristic_length(obs::CylindricalObstacle) = obs.radius
@inline characteristic_length(obs::EllipsoidalObstacle) = minimum(obs.semi_axes)

"""
    is_inside_obstacle(obs::AbstractObstacle, x, y, z=0.0) -> Bool

Return `true` if position ``(x, y, z)`` lies strictly on or inside the obstacle body.
"""
@inline function is_inside_obstacle(obs::AbstractObstacle{FTO}, x::Real, y::Real, z::Real = zero(FTO)) where {FTO}
    return contains_point(geo_shape(obs), x, y, z)
end

"""
    obstacle_distance(obs::AbstractObstacle, x, y, z=0.0) -> Real

Signed distance function ``\\phi(\\mathbf{x})`` (negative inside the body, positive in the plasma domain).
"""
@inline function obstacle_distance(obs::AbstractObstacle{FTO}, x::Real, y::Real, z::Real = zero(FTO)) where {FTO}
    return signed_distance(geo_shape(obs), x, y, z)
end

"""
    obstacle_normal(obs::AbstractObstacle, x, y, z=0.0) -> SVector{3}

Compute outward unit normal vector pointing away from the obstacle surface.
"""
@inline function obstacle_normal(obs::AbstractObstacle{FTO}, x::Real, y::Real, z::Real = zero(FTO)) where {FTO}
    return surface_normal(geo_shape(obs), x, y, z)
end

@inline function _obs_lagrange_1d(ξ::SVector{Pv, Float64}, x::Float64) where {Pv}
    return SVector{Pv, Float64}(
        ntuple(Val(Pv)) do k
            wk = 1.0
            @inbounds for j in 1:Pv
                j == k && continue
                wk *= (x - ξ[j]) / (ξ[k] - ξ[j])
            end
            wk
        end
    )
end

@inline function _obs_interp_3d(
        f4::Array{Float64, 4}, k::Int,
        wx::SVector{Pv, Float64}, wy::SVector{Pv, Float64}, wz::SVector{Pv, Float64},
    )::Float64 where {Pv}
    val = 0.0
    @inbounds for δ in 1:Pv
        wz_d = wz[δ]
        for γ in 1:Pv
            wyz = wy[γ] * wz_d
            for β in 1:Pv
                val += wx[β] * wyz * f4[β, γ, δ, k]
            end
        end
    end
    return val
end

function _apply_obstacle_particles_reflect_nd!(
        f::AbstractArray{FT},
        block_coords::AbstractMatrix{<:Integer},
        obs::AbstractObstacle{FTO},
        lo::Tuple{Real, Real, Real},
        h::Tuple{Real, Real, Real},
        vmin::AbstractVector{<:Real},
        dv::AbstractVector{<:Real},
        basis_x::GLLBasis{P},
        basis_v::GLLBasis{Pv},
        n_active::Integer,
        ::Val{ND},
    ) where {FT, FTO, P, Pv, ND}
    n_act = Int(n_active)
    n_act == 0 && return nothing
    ξx = basis_x.ξ
    ξv = SVector{Pv, Float64}(basis_v.ξ)
    wv = SVector{Pv, Float64}(basis_v.w)

    lo1, lo2, lo3 = Float64(lo[1]), Float64(lo[2]), Float64(lo[3])
    h1, h2, h3 = Float64(h[1]), Float64(h[2]), Float64(h[3])
    max_h = ND == 2 ? max(h1, h2) : max(h1, h2, h3)
    delta_p = min(Float64(characteristic_length(obs)), 1.5 * max_h)

    vmin1, vmin2, vmin3 = Float64(vmin[1]), Float64(vmin[2]), Float64(vmin[3])
    dv1, dv2, dv3 = Float64(dv[1]), Float64(dv[2]), Float64(dv[3])
    inv_dv1, inv_dv2, inv_dv3 = 1.0 / dv1, 1.0 / dv2, 1.0 / dv3
    vn_tol = 1.0e-12 * max(dv1, dv2, dv3)
    Jv = (0.5 * dv1) * (0.5 * dv2) * (0.5 * dv3)
    is_specular = (obs.particle_bc === :specular)
    T_eff = max(Float64(obs.surface_temp), 0.15 * (min(dv1, dv2, dv3) / Pv)^2)
    inv_2T = 0.5 / T_eff

    nvx = 1; nvy = 1; nvz = 1
    @inbounds for b in 1:n_act
        ivx = Int(block_coords[ND + 1, b])
        ivy = Int(block_coords[ND + 2, b])
        ivz = Int(block_coords[ND + 3, b])
        ivx > nvx && (nvx = ivx)
        ivy > nvy && (nvy = ivy)
        ivz > nvz && (nvz = ivz)
    end

    # Group only cells that touch the obstacle (signed_distance <= 0 at >= 1 node)
    obs_cells = Dict{NTuple{3, Int}, Vector{Int}}()
    cell_has_obs = Dict{NTuple{3, Int}, Bool}()
    @inbounds for b in 1:n_act
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        iz = ND == 3 ? Int(block_coords[3, b]) : 1
        key = (ix, iy, iz)
        hit = get(cell_has_obs, key, nothing)
        if hit === nothing
            xc = lo1 + (ix - 1) * h1
            yc = lo2 + (iy - 1) * h2
            zc = ND == 3 ? (lo3 + (iz - 1) * h3) : 0.0
            found = false
            if ND == 2
                for ay in 1:P
                    y = yc + 0.5 * (Float64(ξx[ay]) + 1.0) * h2
                    for ax in 1:P
                        x = xc + 0.5 * (Float64(ξx[ax]) + 1.0) * h1
                        if obstacle_distance(obs, x, y, 0.0) <= 0.0
                            found = true; break
                        end
                    end
                    found && break
                end
            else
                for az in 1:P
                    z = zc + 0.5 * (Float64(ξx[az]) + 1.0) * h3
                    for ay in 1:P
                        y = yc + 0.5 * (Float64(ξx[ay]) + 1.0) * h2
                        for ax in 1:P
                            x = xc + 0.5 * (Float64(ξx[ax]) + 1.0) * h1
                            if obstacle_distance(obs, x, y, z) <= 0.0
                                found = true; break
                            end
                        end
                        found && break
                    end
                    found && break
                end
            end
            cell_has_obs[key] = found
            hit = found
        end
        hit || continue
        vec = get!(obs_cells, key) do
            Int[]
        end
        push!(vec, b)
    end
    isempty(obs_cells) && return nothing

    vx_tbl = Matrix{Float64}(undef, Pv, nvx)
    vy_tbl = Matrix{Float64}(undef, Pv, nvy)
    vz_tbl = Matrix{Float64}(undef, Pv, nvz)
    @inbounds for ivx in 1:nvx, β in 1:Pv
        vx_tbl[β, ivx] = vmin1 + dv1 * ((ivx - 1) + (ξv[β] + 1.0) * 0.5)
    end
    @inbounds for ivy in 1:nvy, γ in 1:Pv
        vy_tbl[γ, ivy] = vmin2 + dv2 * ((ivy - 1) + (ξv[γ] + 1.0) * 0.5)
    end
    @inbounds for ivz in 1:nvz, δ in 1:Pv
        vz_tbl[δ, ivz] = vmin3 + dv3 * ((ivz - 1) + (ξv[δ] + 1.0) * 0.5)
    end

    max_cell = maximum(length, values(obs_cells))
    v_to_b = zeros(Int, nvx, nvy, nvz)
    f_snap = Array{Float64, 4}(undef, Pv, Pv, Pv, max_cell)
    f_delta = Array{Float64, 4}(undef, Pv, Pv, Pv, max_cell)

    @inline function _process_node!(blks::Vector{Int}, n_cell::Int, ax::Int, ay::Int, az::Int, x::Float64, y::Float64, z::Float64)
        d = Float64(obstacle_distance(obs, x, y, z))
        d > 0.0 && return
        @inbounds if d < -delta_p
            for k in 1:n_cell
                b = blks[k]
                for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                    if ND == 2
                        f[β, γ, δ, ax, ay, b] = zero(FT)
                    else
                        f[β, γ, δ, ax, ay, az, b] = zero(FT)
                    end
                end
            end
            return
        end

        n_hat = obstacle_normal(obs, x, y, z)
        nx_h, ny_h, nz_h = Float64(n_hat[1]), Float64(n_hat[2]), Float64(n_hat[3])

        @inbounds if is_specular
            n_in = 0.0
            for k in 1:n_cell
                b = blks[k]
                ivx = Int(block_coords[ND + 1, b])
                ivy = Int(block_coords[ND + 2, b])
                ivz = Int(block_coords[ND + 3, b])
                for δ in 1:Pv
                    vz = vz_tbl[δ, ivz]; wz = wv[δ]
                    for γ in 1:Pv
                        vy = vy_tbl[γ, ivy]; wyz = wv[γ] * wz
                        for β in 1:Pv
                            val = ND == 2 ? Float64(f[β, γ, δ, ax, ay, b]) : Float64(f[β, γ, δ, ax, ay, az, b])
                            f_snap[β, γ, δ, k] = val
                            vn = vx_tbl[β, ivx] * nx_h + vy * ny_h + vz * nz_h
                            if vn < -vn_tol && val > 0.0
                                n_in += (wv[β] * wyz) * val
                            end
                        end
                    end
                end
            end
            if n_in <= 1.0e-30
                for k in 1:n_cell
                    b = blks[k]
                    ivx = Int(block_coords[ND + 1, b])
                    ivy = Int(block_coords[ND + 2, b])
                    ivz = Int(block_coords[ND + 3, b])
                    for δ in 1:Pv
                        vz = vz_tbl[δ, ivz]
                        for γ in 1:Pv
                            vy = vy_tbl[γ, ivy]
                            for β in 1:Pv
                                vn = vx_tbl[β, ivx] * nx_h + vy * ny_h + vz * nz_h
                                if vn <= vn_tol
                                    if ND == 2
                                        f[β, γ, δ, ax, ay, b] = zero(FT)
                                    else
                                        f[β, γ, δ, ax, ay, az, b] = zero(FT)
                                    end
                                end
                            end
                        end
                    end
                end
            else
                n_ref = 0.0
                for k in 1:n_cell
                    b = blks[k]
                    ivx = Int(block_coords[ND + 1, b])
                    ivy = Int(block_coords[ND + 2, b])
                    ivz = Int(block_coords[ND + 3, b])
                    for δ in 1:Pv
                        vz = vz_tbl[δ, ivz]; wz = wv[δ]
                        for γ in 1:Pv
                            vy = vy_tbl[γ, ivy]; wyz = wv[γ] * wz
                            for β in 1:Pv
                                vx = vx_tbl[β, ivx]
                                vn = vx * nx_h + vy * ny_h + vz * nz_h
                                if vn > vn_tol
                                    v_rx = vx - 2.0 * vn * nx_h
                                    v_ry = vy - 2.0 * vn * ny_h
                                    v_rz = vz - 2.0 * vn * nz_h
                                    sx = (v_rx - vmin1) * inv_dv1
                                    sy = (v_ry - vmin2) * inv_dv2
                                    sz = (v_rz - vmin3) * inv_dv3
                                    val_r = 0.0
                                    if -1.0e-12 <= sx <= nvx + 1.0e-12 && -1.0e-12 <= sy <= nvy + 1.0e-12 && -1.0e-12 <= sz <= nvz + 1.0e-12
                                        ix_r = clamp(floor(Int, sx) + 1, 1, nvx)
                                        iy_r = clamp(floor(Int, sy) + 1, 1, nvy)
                                        iz_r = clamp(floor(Int, sz) + 1, 1, nvz)
                                        kr = v_to_b[ix_r, iy_r, iz_r]
                                        if kr > 0
                                            ξ1 = clamp(2.0 * (sx - (ix_r - 1)) - 1.0, -1.0, 1.0)
                                            ξ2 = clamp(2.0 * (sy - (iy_r - 1)) - 1.0, -1.0, 1.0)
                                            ξ3 = clamp(2.0 * (sz - (iz_r - 1)) - 1.0, -1.0, 1.0)
                                            val_r = max(
                                                0.0,
                                                _obs_interp_3d(
                                                    f_snap, kr,
                                                    _obs_lagrange_1d(ξv, ξ1),
                                                    _obs_lagrange_1d(ξv, ξ2),
                                                    _obs_lagrange_1d(ξv, ξ3),
                                                ),
                                            )
                                        end
                                    end
                                    f_delta[β, γ, δ, k] = val_r
                                    n_ref += (wv[β] * wyz) * val_r
                                end
                            end
                        end
                    end
                end
                n_ref *= Jv
                n_in_phys = n_in * Jv
                scale = n_ref > 1.0e-30 ? (n_in_phys / n_ref) : 0.0
                for k in 1:n_cell
                    b = blks[k]
                    ivx = Int(block_coords[ND + 1, b])
                    ivy = Int(block_coords[ND + 2, b])
                    ivz = Int(block_coords[ND + 3, b])
                    for δ in 1:Pv
                        vz = vz_tbl[δ, ivz]
                        for γ in 1:Pv
                            vy = vy_tbl[γ, ivy]
                            for β in 1:Pv
                                vn = vx_tbl[β, ivx] * nx_h + vy * ny_h + vz * nz_h
                                if vn > vn_tol
                                    if ND == 2
                                        f[β, γ, δ, ax, ay, b] += FT(scale * f_delta[β, γ, δ, k])
                                    else
                                        f[β, γ, δ, ax, ay, az, b] += FT(scale * f_delta[β, γ, δ, k])
                                    end
                                else
                                    if ND == 2
                                        f[β, γ, δ, ax, ay, b] = zero(FT)
                                    else
                                        f[β, γ, δ, ax, ay, az, b] = zero(FT)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        else # :thermal
            n_in = 0.0
            for k in 1:n_cell
                b = blks[k]
                ivx = Int(block_coords[ND + 1, b])
                ivy = Int(block_coords[ND + 2, b])
                ivz = Int(block_coords[ND + 3, b])
                for δ in 1:Pv
                    vz = vz_tbl[δ, ivz]; wz = wv[δ]
                    for γ in 1:Pv
                        vy = vy_tbl[γ, ivy]; wyz = wv[γ] * wz
                        for β in 1:Pv
                            vn = vx_tbl[β, ivx] * nx_h + vy * ny_h + vz * nz_h
                            if vn < -vn_tol
                                val = ND == 2 ? Float64(f[β, γ, δ, ax, ay, b]) : Float64(f[β, γ, δ, ax, ay, az, b])
                                val > 0.0 && (n_in += (wv[β] * wyz) * val)
                            end
                        end
                    end
                end
            end
            n_in *= Jv
            if n_in <= 1.0e-30
                for k in 1:n_cell
                    b = blks[k]
                    ivx = Int(block_coords[ND + 1, b])
                    ivy = Int(block_coords[ND + 2, b])
                    ivz = Int(block_coords[ND + 3, b])
                    for δ in 1:Pv
                        vz = vz_tbl[δ, ivz]
                        for γ in 1:Pv
                            vy = vy_tbl[γ, ivy]
                            for β in 1:Pv
                                vn = vx_tbl[β, ivx] * nx_h + vy * ny_h + vz * nz_h
                                if vn <= vn_tol
                                    if ND == 2
                                        f[β, γ, δ, ax, ay, b] = zero(FT)
                                    else
                                        f[β, γ, δ, ax, ay, az, b] = zero(FT)
                                    end
                                end
                            end
                        end
                    end
                end
            else
                N_g = 0.0
                for k in 1:n_cell
                    b = blks[k]
                    ivx = Int(block_coords[ND + 1, b])
                    ivy = Int(block_coords[ND + 2, b])
                    ivz = Int(block_coords[ND + 3, b])
                    for δ in 1:Pv
                        vz = vz_tbl[δ, ivz]; wz = wv[δ]; vz2 = vz * vz
                        for γ in 1:Pv
                            vy = vy_tbl[γ, ivy]; wyz = wv[γ] * wz; vyz2 = vy * vy + vz2
                            for β in 1:Pv
                                vx = vx_tbl[β, ivx]
                                vn = vx * nx_h + vy * ny_h + vz * nz_h
                                if vn > vn_tol
                                    g_v = vn * exp(-(vx * vx + vyz2) * inv_2T)
                                    f_delta[β, γ, δ, k] = g_v
                                    N_g += (wv[β] * wyz) * g_v
                                end
                            end
                        end
                    end
                end
                N_g *= Jv
                alpha = N_g > 1.0e-30 ? (n_in / N_g) : 0.0
                for k in 1:n_cell
                    b = blks[k]
                    ivx = Int(block_coords[ND + 1, b])
                    ivy = Int(block_coords[ND + 2, b])
                    ivz = Int(block_coords[ND + 3, b])
                    for δ in 1:Pv
                        vz = vz_tbl[δ, ivz]
                        for γ in 1:Pv
                            vy = vy_tbl[γ, ivy]
                            for β in 1:Pv
                                vn = vx_tbl[β, ivx] * nx_h + vy * ny_h + vz * nz_h
                                if vn > vn_tol
                                    if ND == 2
                                        f[β, γ, δ, ax, ay, b] += FT(alpha * f_delta[β, γ, δ, k])
                                    else
                                        f[β, γ, δ, ax, ay, az, b] += FT(alpha * f_delta[β, γ, δ, k])
                                    end
                                else
                                    if ND == 2
                                        f[β, γ, δ, ax, ay, b] = zero(FT)
                                    else
                                        f[β, γ, δ, ax, ay, az, b] = zero(FT)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return nothing
    end

    @inbounds for ((ix, iy, iz), blks) in obs_cells
        n_cell = length(blks)
        if is_specular
            for k in 1:n_cell
                b = blks[k]
                v_to_b[Int(block_coords[ND + 1, b]), Int(block_coords[ND + 2, b]), Int(block_coords[ND + 3, b])] = k
            end
        end
        xc = lo1 + (ix - 1) * h1
        yc = lo2 + (iy - 1) * h2
        if ND == 2
            for ay in 1:P
                y = yc + 0.5 * (Float64(ξx[ay]) + 1.0) * h2
                for ax in 1:P
                    x = xc + 0.5 * (Float64(ξx[ax]) + 1.0) * h1
                    _process_node!(blks, n_cell, ax, ay, 1, x, y, 0.0)
                end
            end
        else
            zc = lo3 + (iz - 1) * h3
            for az in 1:P
                z = zc + 0.5 * (Float64(ξx[az]) + 1.0) * h3
                for ay in 1:P
                    y = yc + 0.5 * (Float64(ξx[ay]) + 1.0) * h2
                    for ax in 1:P
                        x = xc + 0.5 * (Float64(ξx[ax]) + 1.0) * h1
                        _process_node!(blks, n_cell, ax, ay, az, x, y, z)
                    end
                end
            end
        end
        if is_specular
            for k in 1:n_cell
                b = blks[k]
                v_to_b[Int(block_coords[ND + 1, b]), Int(block_coords[ND + 2, b]), Int(block_coords[ND + 3, b])] = 0
            end
        end
    end
    return nothing
end

"""
    apply_obstacle_particles_2d!(pool, obs, grid, basis, n_active)

Apply obstacle particle boundary conditions (`:absorbing`, `:specular`, `:thermal`)
to the 2D3V distribution function.
"""
function _reservoir_norm_2d(n0::FT, T0::FT, grid, basis_v::GLLBasis{Pv, FT}, Nvx::Int, Nvy::Int, Nvz::Int) where {Pv, FT}
    ξ = basis_v.ξ
    wv = basis_v.w
    vth2 = FT(2) * T0
    qx = zero(FT)
    for ivx in 1:Nvx, β in 1:Pv
        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
        qx += wv[β] * exp(-(vx * vx) / vth2)
    end
    qx *= FT(0.5) * grid.dv[1]
    qy = zero(FT)
    for ivy in 1:Nvy, γ in 1:Pv
        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
        qy += wv[γ] * exp(-(vy * vy) / vth2)
    end
    qy *= FT(0.5) * grid.dv[2]
    qz = zero(FT)
    for ivz in 1:Nvz, δ in 1:Pv
        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))
        qz += wv[δ] * exp(-(vz * vz) / vth2)
    end
    qz *= FT(0.5) * grid.dv[3]
    q_prod = qx * qy * qz
    return q_prod > FT(1.0e-12) ? FT(n0 / q_prod) : FT(n0 / ((2 * FT(π) * T0)^FT(1.5)))
end

function _apply_obstacle_reservoir_2d!(
        f::AbstractArray{FT, 6},
        block_coords::AbstractMatrix{<:Integer},
        obs::AbstractObstacle,
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis{P, FT},
        basis_v::GLLBasis{Pv, FT},
        n_active::Integer
    ) where {P, Pv, FT}
    n_act = Int(n_active)
    n_act == 0 && return nothing
    nvx = 0; nvy = 0; nvz = 0
    @inbounds for b in 1:n_act
        nvx = max(nvx, Int(block_coords[3, b]))
        nvy = max(nvy, Int(block_coords[4, b]))
        nvz = max(nvz, Int(block_coords[5, b]))
    end
    n0 = FT(obs.reservoir_n)
    T0 = FT(obs.reservoir_T)
    norm_c = _reservoir_norm_2d(n0, T0, grid, basis_v, nvx, nvy, nvz)
    inv_vth2 = one(FT) / (FT(2) * T0)
    r_collar = max(zero(FT), FT(obs.reservoir_r_max) - FT(characteristic_length(obs)))
    inv_collar = r_collar > zero(FT) ? one(FT) / r_collar : zero(FT)
    ξx = basis.ξ
    ξv = basis_v.ξ
    dx = grid.dx
    dy = grid.dy

    @inbounds for b in 1:n_act
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        ivx = Int(block_coords[3, b])
        ivy = Int(block_coords[4, b])
        ivz = Int(block_coords[5, b])
        x_cell = grid.xmin + (ix - 1) * dx
        y_cell = grid.ymin + (iy - 1) * dy

        for ay in 1:P
            y = y_cell + FT(0.5) * (ξx[ay] + one(FT)) * dy
            for ax in 1:P
                x = x_cell + FT(0.5) * (ξx[ax] + one(FT)) * dx
                d = FT(obstacle_distance(obs, x, y, zero(FT)))
                if d <= zero(FT)
                    w = one(FT)
                elseif r_collar > zero(FT) && d < r_collar
                    w = FT(0.5) * (one(FT) + cos(FT(π) * (d * inv_collar)))
                else
                    continue
                end
                omw = one(FT) - w
                for δ in 1:Pv
                    vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξv[δ] + one(FT)) * FT(0.5))
                    vz2 = vz * vz
                    for γ in 1:Pv
                        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξv[γ] + one(FT)) * FT(0.5))
                        vyz2 = vy * vy + vz2
                        for β in 1:Pv
                            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξv[β] + one(FT)) * FT(0.5))
                            f_res = norm_c * exp(-(vx * vx + vyz2) * inv_vth2)
                            f[β, γ, δ, ax, ay, b] = omw * f[β, γ, δ, ax, ay, b] + w * f_res
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function apply_obstacle_particles_2d!(
        pool::PhaseSpacePool2D3V,
        obs::AbstractObstacle{FTO},
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis,
        n_active::Integer
    ) where {FTO, FT}
    if obs.particle_bc === :reservoir
        Pv = size(pool.f, 1)
        basis_v = Pv == length(basis.ξ) ? basis : gll_basis(Val(Pv), FT)
        if _use_native_cpu(pool.f)
            return _apply_obstacle_reservoir_2d!(
                pool.f, pool.block_coords, obs, grid, basis, basis_v, n_active
            )
        end
        return _obstacle_reservoir_device!(pool, obs, grid, basis, basis_v, n_active)
    elseif obs.particle_bc !== :absorbing
        Pv = size(pool.f, 1)
        basis_v = Pv == length(basis.ξ) ? basis : gll_basis(Val(Pv), FT)
        if _use_native_cpu(pool.f)
            return _apply_obstacle_particles_reflect_nd!(
                pool.f, pool.block_coords, obs,
                (grid.xmin, grid.ymin, zero(FT)), (grid.dx, grid.dy, one(FT)),
                grid.vmin, grid.dv, basis, basis_v, n_active, Val(2),
            )
        end
        return _apply_obstacle_particles_reflect_device!(
            pool.f, pool.block_coords, obs,
            (grid.xmin, grid.ymin, zero(FT)), (grid.dx, grid.dy, one(FT)),
            grid.vmin, grid.dv, basis, basis_v, n_active, Val(2),
        )
    end
    if !_use_native_cpu(pool.f)
        return _obstacle_particles_device!(pool.f, pool.block_coords, obs, (grid.xmin, grid.ymin, zero(FT)), (grid.dx, grid.dy, zero(FT)), basis, n_active, Val(2))
    end
    block_coords = pool.block_coords
    f = pool.f
    ξ = basis.ξ
    Pv = size(f, 1)
    dx = (grid.dx)
    dy = (grid.dy)

    for b in 1:n_active
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])

        x_cell = grid.xmin + (ix - 1) * dx
        y_cell = grid.ymin + (iy - 1) * dy

        for ay in 1:length(basis.ξ)
            y = y_cell + FT(0.5) * (ξ[ay] + one(FT)) * dy
            for ax in 1:length(basis.ξ)
                x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * dx

                if is_inside_obstacle(obs, x, y, zero(FT))
                    for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                        f[β, γ, δ, ax, ay, b] = zero(FT)
                    end
                end
            end
        end
    end
    return nothing
end

"""
    apply_obstacle_fields_2d!(fields, obs, grid, basis; work = nothing, rtol = nothing, maxiter = 500)

Apply obstacle electrodynamic boundary conditions to 2D hybrid fields:
- `:conducting` (or `:superconducting`): Smooth Brinkman Volume Penalization.
  Electric fields and potential ψ are smoothly damped to 0 inside the obstacle body using
  a C¹ interior mollifier χ(r) ∈ [0, 1] over transition width δ = min(R_B, 1.5 max(Δx, Δy)).
  Perturbation magnetic fields B₁ are exponentially damped in the core with rate `obs.penalization_rate`,
  ensuring >99.8% magnetic shielding with zero Gibbs ringing and no whistler grid-scale patches.
- `:dielectric`: Frozen-flux core. Electric fields and potential ψ are smoothly damped to 0 inside
  the obstacle body via mollifier χ(r), while magnetic fields B₁ are left un-damped.
- `:insulating`: Ideal-insulator core (σ = 0, J = 0). Solves ∇²E = 0 inside the obstacle with
  Dirichlet boundary values from the exterior plasma E via matrix-free GLL spectral-element PCG,
  leaving B₁ and ψ un-damped so external magnetic perturbations diffuse/propagate cleanly.
"""
function apply_obstacle_fields_2d!(
        fields::HybridFields2D{FTF},
        obs::AbstractObstacle,
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis;
        work::Union{Nothing, StepWorkspace} = nothing,
        rtol::Union{Nothing, Real} = nothing,
        maxiter::Int = 500
    ) where {FTF, FT}
    if obs.field_bc === :insulating
        Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
        return _apply_insulating_fields_nd!(
            fields.Ex, fields.Ey, fields.Ez, obs,
            (grid.xmin, grid.ymin, zero(FT)), (grid.dx, grid.dy, one(FT)), (Nx, Ny, 1),
            basis, work, rtol, maxiter, Val(2)
        )
    end
    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    dx = grid.dx
    dy = grid.dy
    ξ = basis.ξ
    delta = FT(min(characteristic_length(obs), 1.5 * max(dx, dy)))
    is_conducting = (obs.field_bc == :conducting || obs.field_bc == :superconducting)
    line_tied = hasproperty(obs, :line_tied_B1) && Bool(obs.line_tied_B1)
    decay_rate = FTF(obs.penalization_rate)
    if !_use_native_cpu(fields.Bx)
        return _obstacle_fields_device!(
            (fields.Bx, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez, fields.psi), obs,
            (grid.xmin, grid.ymin, zero(FT)), (dx, dy, zero(FT)), basis, delta, is_conducting, line_tied, decay_rate, Val(2)
        )
    end

    for iy in 1:Ny
        y_cell = grid.ymin + (iy - 1) * dy
        for ix in 1:Nx
            x_cell = grid.xmin + (ix - 1) * dx
            for ay in 1:length(basis.ξ)
                y = y_cell + FT(0.5) * (ξ[ay] + one(FT)) * dy
                for ax in 1:length(basis.ξ)
                    x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * dx
                    # Signed distance, negative inside.  For a sphere this is
                    # sqrt(rx^2 + ry^2) - R, so `depth` below is R - r and the ramp is
                    # the same function of position it always was; every other shape
                    # gets that same ramp measured along its own distance field.
                    d = obstacle_distance(obs, x, y, zero(FT))

                    if d < zero(FT)
                        depth = -d
                        chi = depth >= delta ? one(FTF) :
                            FTF(0.5) * (one(FTF) + cos(FTF(pi) * ((delta - depth) / delta)))

                        w = one(FTF) - chi
                        fields.Ex[ax, ay, ix, iy] *= w
                        fields.Ey[ax, ay, ix, iy] *= w
                        fields.Ez[ax, ay, ix, iy] *= w
                        fields.psi[ax, ay, ix, iy] *= w

                        if is_conducting
                            b_decay = line_tied ? w : exp(-decay_rate * chi)
                            fields.Bx[ax, ay, ix, iy] *= b_decay
                            fields.By[ax, ay, ix, iy] *= b_decay
                            fields.Bz[ax, ay, ix, iy] *= b_decay
                        end
                    end
                end
            end
        end
    end
    return nothing
end

"""
    apply_obstacle_particles_3d!(f, block_coords, obs, xmin, ymin, zmin, dx, dy, dz, basis, n_active)

Apply obstacle particle absorption to 3D3V distribution function.
"""
function apply_obstacle_particles_3d!(
        f::AbstractArray{FT, 7},
        block_coords::AbstractMatrix{<:Integer},
        obs::AbstractObstacle{FTO},
        xmin::Real, ymin::Real, zmin::Real,
        dx::Real, dy::Real, dz::Real,
        basis::GLLBasis,
        n_active::Integer;
        vmin = nothing,
        dv = nothing,
    ) where {FT, FTO}
    if obs.particle_bc !== :absorbing
        (vmin !== nothing && dv !== nothing) || throw(
            ArgumentError("vmin and dv keyword arguments are required for :$(obs.particle_bc) particle BC in apply_obstacle_particles_3d!")
        )
        Pv = size(f, 1)
        basis_v = Pv == length(basis.ξ) ? basis : gll_basis(Val(Pv), FT)
        if _use_native_cpu(f)
            return _apply_obstacle_particles_reflect_nd!(
                f, block_coords, obs,
                (FT(xmin), FT(ymin), FT(zmin)), (FT(dx), FT(dy), FT(dz)),
                vmin, dv, basis, basis_v, n_active, Val(3),
            )
        end
        return _apply_obstacle_particles_reflect_device!(
            f, block_coords, obs,
            (FT(xmin), FT(ymin), FT(zmin)), (FT(dx), FT(dy), FT(dz)),
            vmin, dv, basis, basis_v, n_active, Val(3),
        )
    end
    if !_use_native_cpu(f)
        return _obstacle_particles_device!(f, block_coords, obs, (FT(xmin), FT(ymin), FT(zmin)), (FT(dx), FT(dy), FT(dz)), basis, n_active, Val(3))
    end
    ξ = basis.ξ

    for b in 1:n_active
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        iz = Int(block_coords[3, b])

        x_cell = FT(xmin) + (ix - 1) * FT(dx)
        y_cell = FT(ymin) + (iy - 1) * FT(dy)
        z_cell = FT(zmin) + (iz - 1) * FT(dz)

        for az in 1:length(basis.ξ)
            z = z_cell + FT(0.5) * (ξ[az] + one(FT)) * FT(dz)
            for ay in 1:length(basis.ξ)
                y = y_cell + FT(0.5) * (ξ[ay] + one(FT)) * FT(dy)
                for ax in 1:length(basis.ξ)
                    x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * FT(dx)

                    if is_inside_obstacle(obs, x, y, z)
                        Pv = size(f, 1)
                        for vz_idx in 1:Pv, vy_idx in 1:Pv, vx_idx in 1:Pv
                            f[vx_idx, vy_idx, vz_idx, ax, ay, az, b] = zero(FT)
                        end
                    end
                end
            end
        end
    end
    return nothing
end

"""
    apply_obstacle_fields_3d!(Bx, By, Bz, Ex, Ey, Ez, psi, obs, xmin, ymin, zmin, dx, dy, dz, basis; work = nothing, rtol = nothing, maxiter = 500)

Apply obstacle electrodynamic boundary conditions to 3D hybrid fields:
- `:conducting` (or `:superconducting`): Smooth Brinkman Volume Penalization with interior mollifier.
- `:dielectric`: Frozen-flux core with smooth damping of electric fields and ψ to 0.
- `:insulating`: Ideal-insulator core solving ∇²E = 0 inside the obstacle with exterior plasma Dirichlet E.
"""
function apply_obstacle_fields_3d!(
        Bx::AbstractArray{FTF, 6},
        By::AbstractArray{FTF, 6},
        Bz::AbstractArray{FTF, 6},
        Ex::AbstractArray{FTF, 6},
        Ey::AbstractArray{FTF, 6},
        Ez::AbstractArray{FTF, 6},
        psi::AbstractArray{FTF, 6},
        obs::AbstractObstacle,
        xmin::Real, ymin::Real, zmin::Real,
        dx::Real, dy::Real, dz::Real,
        basis::GLLBasis;
        work::Union{Nothing, StepWorkspace} = nothing,
        rtol::Union{Nothing, Real} = nothing,
        maxiter::Int = 500
    ) where {FTF}
    FT = promote_type(
        typeof(float(xmin)), typeof(float(ymin)), typeof(float(zmin)),
        typeof(float(dx)), typeof(float(dy)), typeof(float(dz))
    )
    Nx = size(Bx, 4)
    Ny = size(Bx, 5)
    Nz = size(Bx, 6)
    if obs.field_bc === :insulating
        return _apply_insulating_fields_nd!(
            Ex, Ey, Ez, obs,
            (FT(xmin), FT(ymin), FT(zmin)), (FT(dx), FT(dy), FT(dz)), (Nx, Ny, Nz),
            basis, work, rtol, maxiter, Val(3)
        )
    end
    ξ = basis.ξ
    delta = FT(min(characteristic_length(obs), 1.5 * max(dx, dy, dz)))
    is_conducting = (obs.field_bc == :conducting || obs.field_bc == :superconducting)
    line_tied = hasproperty(obs, :line_tied_B1) && Bool(obs.line_tied_B1)
    decay_rate = FTF(obs.penalization_rate)
    if !_use_native_cpu(Bx)
        return _obstacle_fields_device!(
            (Bx, By, Bz, Ex, Ey, Ez, psi), obs, (FT(xmin), FT(ymin), FT(zmin)), (FT(dx), FT(dy), FT(dz)),
            basis, delta, is_conducting, line_tied, decay_rate, Val(3)
        )
    end

    for iz in 1:Nz
        z_cell = FT(zmin) + (iz - 1) * FT(dz)
        for iy in 1:Ny
            y_cell = FT(ymin) + (iy - 1) * FT(dy)
            for ix in 1:Nx
                x_cell = FT(xmin) + (ix - 1) * FT(dx)
                for az in 1:length(basis.ξ)
                    z = z_cell + FT(0.5) * (ξ[az] + one(FT)) * FT(dz)
                    for ay in 1:length(basis.ξ)
                        y = y_cell + FT(0.5) * (ξ[ay] + one(FT)) * FT(dy)
                        for ax in 1:length(basis.ξ)
                            x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * FT(dx)
                            # Signed distance, negative inside.  For a sphere this is
                            # sqrt(rx^2 + ry^2 + rz^2) - R, so `depth` below is R - r
                            # and the ramp is unchanged; every other shape reuses it
                            # along its own distance field.
                            d = obstacle_distance(obs, x, y, z)

                            if d < zero(FT)
                                depth = -d
                                chi = depth >= delta ? one(FTF) :
                                    FTF(0.5) * (one(FTF) + cos(FTF(pi) * ((delta - depth) / delta)))

                                w = one(FTF) - chi
                                Ex[ax, ay, az, ix, iy, iz] *= w
                                Ey[ax, ay, az, ix, iy, iz] *= w
                                Ez[ax, ay, az, ix, iy, iz] *= w
                                psi[ax, ay, az, ix, iy, iz] *= w

                                if is_conducting
                                    b_decay = line_tied ? w : exp(-decay_rate * chi)
                                    Bx[ax, ay, az, ix, iy, iz] *= b_decay
                                    By[ax, ay, az, ix, iy, iz] *= b_decay
                                    Bz[ax, ay, az, ix, iy, iz] *= b_decay
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

"""
    apply_obstacle_particles_3d!(pool, obs, grid, basis, n_active)

Apply obstacle particle absorption to 3D3V phase-space pool.
"""
function apply_obstacle_particles_3d!(
        pool::PhaseSpacePool3D3V,
        obs::AbstractObstacle,
        grid::PhaseGrid3D3V,
        basis::GLLBasis,
        n_active::Integer = size(pool.block_coords, 2)
    )
    return apply_obstacle_particles_3d!(
        pool.f, pool.block_coords, obs, grid.xmin, grid.ymin, grid.zmin,
        grid.dx, grid.dy, grid.dz, basis, n_active;
        vmin = grid.vmin, dv = grid.dv,
    )
end

"""
    apply_obstacle_fields_3d!(fields, obs, grid, basis; work = nothing, rtol = nothing, maxiter = 500)

Apply obstacle electrodynamic boundary conditions to 3D hybrid fields.
"""
function apply_obstacle_fields_3d!(
        fields::HybridFields3D,
        obs::AbstractObstacle,
        grid::PhaseGrid3D3V,
        basis::GLLBasis;
        work::Union{Nothing, StepWorkspace} = nothing,
        rtol::Union{Nothing, Real} = nothing,
        maxiter::Int = 500
    )
    return apply_obstacle_fields_3d!(
        fields.Bx, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez, fields.psi,
        obs, grid.xmin, grid.ymin, grid.zmin, grid.dx, grid.dy, grid.dz, basis;
        work = work, rtol = rtol, maxiter = maxiter
    )
end

# ==============================================================================
# Device path.  The obstacle structs hold `Symbol`s, which cannot be
# passed to a GPU kernel, so we pass their `isbits` LingXiaoBase shape directly.
# Host and device execute the exact same `LingXiaoBase.contains_point` and
# `LingXiaoBase.signed_distance` routines (bitwise identical on KA CPU).
# ==============================================================================

_device_shape(s::SphereShape, ::Type{FT}) where {FT} =
    SphereShape{FT}(SVector{3, FT}(s.center), FT(s.radius))
_device_shape(s::CylinderShape, ::Type{FT}) where {FT} =
    CylinderShape{FT}(SVector{3, FT}(s.center), SVector{3, FT}(s.axis), FT(s.radius), FT(s.half_height))
_device_shape(s::EllipsoidShape, ::Type{FT}) where {FT} =
    EllipsoidShape{FT}(SVector{3, FT}(s.center), SVector{3, FT}(s.radii))
_device_shape(obs::AbstractObstacle, ::Type{FT}) where {FT} = _device_shape(geo_shape(obs), FT)

@inline _node_coord(lo::FT, h::FT, ξ, e, a) where {FT} = (lo + (e - 1) * h) + FT(0.5) * (ξ[a] + one(FT)) * h

@kernel function _obstacle_particles_kernel!(
        f, @Const(block_coords), shape, lo, h, basis::GLLBasis{P}, zero_inside::Bool, ::Val{ND}
    ) where {P, ND}
    s, b = @index(Global, NTuple)
    @inbounds begin
        FT = eltype(lo)
        ξ = basis.ξ
        ax = (s - 1) % P + 1
        ay = ND >= 2 ? ((s - 1) ÷ P) % P + 1 : 1
        az = ND == 3 ? ((s - 1) ÷ (P * P)) % P + 1 : 1
        x = _node_coord(lo[1], h[1], ξ, Int(block_coords[1, b]), ax)
        y = _node_coord(lo[2], h[2], ξ, Int(block_coords[2, b]), ay)
        z = ND == 3 ? _node_coord(lo[3], h[3], ξ, Int(block_coords[3, b]), az) : zero(FT)
        if zero_inside && contains_point(shape, x, y, z)
            Pv = size(f, 1)
            for δ in 1:Pv, γ in 1:Pv, β in 1:Pv
                if ND == 3
                    f[β, γ, δ, ax, ay, az, b] = zero(FT)
                else
                    f[β, γ, δ, ax, ay, b] = zero(FT)
                end
            end
        end
    end
end

function _obstacle_particles_device!(f, block_coords, obs, lo, h, basis::GLLBasis{P}, n_active, nd::Val{ND}) where {P, ND}
    n_active == 0 && return nothing
    FT = eltype(lo)
    # 2D zeroes only for the three particle models it knows, 3D unconditionally,
    # as the host loops do.
    zero_inside = ND == 3 || obs.particle_bc in (:absorbing, :specular, :thermal)
    _obstacle_particles_kernel!(get_backend(f))(
        f, block_coords, _device_shape(obs, FT), lo, h, basis, zero_inside, nd; ndrange = (P^ND, Int(n_active))
    )
    return nothing
end

@kernel function _obstacle_reservoir_kernel!(
        f, @Const(block_coords), shape, lo, h,
        vmin, dv, norm_c::FT, inv_vth2::FT, r_collar::FT, inv_collar::FT,
        basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT}
    ) where {P, Pv, FT}
    s, b = @index(Global, NTuple)
    @inbounds begin
        ξx = basis.ξ
        ξv = basis_v.ξ
        ax = (s - 1) % P + 1
        ay = (s - 1) ÷ P + 1
        x = _node_coord(lo[1], h[1], ξx, Int(block_coords[1, b]), ax)
        y = _node_coord(lo[2], h[2], ξx, Int(block_coords[2, b]), ay)
        d = FT(signed_distance(shape, x, y, zero(FT)))
        if d <= zero(FT) || (r_collar > zero(FT) && d < r_collar)
            w = d <= zero(FT) ? one(FT) : FT(0.5) * (one(FT) + cos(FT(π) * (d * inv_collar)))
            omw = one(FT) - w
            ivx = Int(block_coords[3, b])
            ivy = Int(block_coords[4, b])
            ivz = Int(block_coords[5, b])
            for δ in 1:Pv
                vz = vmin[3] + dv[3] * (FT(ivz - 1) + (ξv[δ] + one(FT)) * FT(0.5))
                vz2 = vz * vz
                for γ in 1:Pv
                    vy = vmin[2] + dv[2] * (FT(ivy - 1) + (ξv[γ] + one(FT)) * FT(0.5))
                    vyz2 = vy * vy + vz2
                    for β in 1:Pv
                        vx = vmin[1] + dv[1] * (FT(ivx - 1) + (ξv[β] + one(FT)) * FT(0.5))
                        f_res = norm_c * exp(-(vx * vx + vyz2) * inv_vth2)
                        f[β, γ, δ, ax, ay, b] = omw * f[β, γ, δ, ax, ay, b] + w * f_res
                    end
                end
            end
        end
    end
end

function _obstacle_reservoir_device!(
        pool::PhaseSpacePool2D3V, obs, grid::PhaseGrid2D3V{FT},
        basis::GLLBasis{P, FT}, basis_v::GLLBasis{Pv, FT}, n_active
    ) where {P, Pv, FT}
    n_act = Int(n_active)
    n_act == 0 && return nothing
    _, (nvx, nvy, nvz) = device_block_extents(pool, n_act, Val(2))
    n0 = FT(obs.reservoir_n)
    T0 = FT(obs.reservoir_T)
    norm_c = _reservoir_norm_2d(n0, T0, grid, basis_v, nvx, nvy, nvz)
    inv_vth2 = one(FT) / (FT(2) * T0)
    r_collar = max(zero(FT), FT(obs.reservoir_r_max) - FT(characteristic_length(obs)))
    inv_collar = r_collar > zero(FT) ? one(FT) / r_collar : zero(FT)
    lo = (grid.xmin, grid.ymin, zero(FT))
    h = (grid.dx, grid.dy, one(FT))
    _obstacle_reservoir_kernel!(get_backend(pool.f))(
        pool.f, pool.block_coords, _device_shape(obs, FT), lo, h,
        grid.vmin, grid.dv, norm_c, inv_vth2, r_collar, inv_collar,
        basis, basis_v; ndrange = (P * P, n_act)
    )
    return nothing
end

@kernel function _obstacle_fields_kernel!(
        Bx, By, Bz, Ex, Ey, Ez, psi, shape, lo, h, basis::GLLBasis{P},
        delta::FT, is_conducting::Bool, line_tied::Bool, decay_rate::FTF, ::Val{ND}
    ) where {FT, P, FTF, ND}
    I = @index(Global, Cartesian)
    @inbounds begin
        t = Tuple(I)
        ξ = basis.ξ
        x = _node_coord(lo[1], h[1], ξ, t[ND + 1], t[1])
        y = _node_coord(lo[2], h[2], ξ, t[ND + 2], t[2])
        z = ND == 3 ? _node_coord(lo[3], h[3], ξ, t[ND + 3], t[3]) : zero(FT)
        d = signed_distance(shape, x, y, z)
        if d < zero(FT)
            depth = -d
            chi = depth >= delta ? one(FTF) :
                FTF(0.5) * (one(FTF) + cos(FTF(pi) * ((delta - depth) / delta)))
            w = one(FTF) - chi
            Ex[I] *= w
            Ey[I] *= w
            Ez[I] *= w
            psi[I] *= w
            if is_conducting
                b_decay = line_tied ? w : exp(-decay_rate * chi)
                Bx[I] *= b_decay
                By[I] *= b_decay
                Bz[I] *= b_decay
            end
        end
    end
end

function _obstacle_fields_device!(F, obs, lo, h, basis, delta, is_conducting, line_tied, decay_rate, nd)
    FT = eltype(lo)
    _obstacle_fields_kernel!(get_backend(F[1]))(
        F..., _device_shape(obs, FT), lo, h, basis, delta, is_conducting, line_tied, decay_rate, nd; ndrange = size(F[1])
    )
    return nothing
end

@inline function _obs_node_pos(
        lo1::Float64, lo2::Float64, lo3::Float64,
        h1::Float64, h2::Float64, h3::Float64,
        ξx, ix::Int, iy::Int, iz::Int, s::Int, ::Val{P}, ::Val{ND}
    ) where {P, ND}
    ax = (s - 1) % P + 1
    ay = ND >= 2 ? ((s - 1) ÷ P) % P + 1 : 1
    az = ND == 3 ? (s - 1) ÷ (P * P) + 1 : 1
    x = (lo1 + (ix - 1) * h1) + 0.5 * (Float64(_sv_get(ξx, ax)) + 1.0) * h1
    y = (lo2 + (iy - 1) * h2) + 0.5 * (Float64(_sv_get(ξx, ay)) + 1.0) * h2
    z = ND == 3 ? ((lo3 + (iz - 1) * h3) + 0.5 * (Float64(_sv_get(ξx, az)) + 1.0) * h3) : 0.0
    return x, y, z
end

@inline function _obs_lagrange_weight(ξ, x::Float64, k::Int, ::Val{Pv}) where {Pv}
    xk = Float64(_sv_get(ξ, k))
    wk = 1.0
    @inbounds for j in 1:Pv
        if j != k
            xj = Float64(_sv_get(ξ, j))
            wk *= (x - xj) / (xk - xj)
        end
    end
    return wk
end

@inline function _obs_interp_3d_dev(
        f_snap, s::Int, kr::Int, ξv,
        ξ1::Float64, ξ2::Float64, ξ3::Float64, ::Val{Pv}
    )::Float64 where {Pv}
    val = 0.0
    @inbounds for δ in 1:Pv
        wz_d = _obs_lagrange_weight(ξv, ξ3, δ, Val(Pv))
        for γ in 1:Pv
            wyz = _obs_lagrange_weight(ξv, ξ2, γ, Val(Pv)) * wz_d
            for β in 1:Pv
                val += _obs_lagrange_weight(ξv, ξ1, β, Val(Pv)) * wyz * Float64(f_snap[β, γ, δ, s, kr])
            end
        end
    end
    return val
end

@kernel function _obs_snap_kernel!(
        f_snap, @Const(f), @Const(obs_blocks), n_per_blk::Int
    )
    i_lin, ptr = @index(Global, NTuple)
    @inbounds begin
        b = Int(obs_blocks[ptr])
        f_snap[i_lin + n_per_blk * (ptr - 1)] = f[i_lin + n_per_blk * (b - 1)]
    end
end

macro _obs_reflect_kernels(Pv)
    Pv isa Integer || error("@_obs_reflect_kernels requires an integer literal")
    ktherm = Symbol("_obs_thermal_kernel_", Pv)
    kspec = Symbol("_obs_specular_kernel_", Pv)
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
                end
            end
            @synchronize
        end for s in strides
    ]
    return esc(
        quote
            @kernel unsafe_indices = true function $(ktherm)(
                    f, @Const(coords), @Const(obs_cells), @Const(obs_offsets), @Const(obs_blocks),
                    shape, basis_x::GLLBasis{P}, basis_v::GLLBasis{$Pv},
                    lo1::Float64, lo2::Float64, lo3::Float64,
                    h1::Float64, h2::Float64, h3::Float64,
                    vmin1::Float64, vmin2::Float64, vmin3::Float64,
                    dv1::Float64, dv2::Float64, dv3::Float64,
                    delta_p::Float64, inv_2T::Float64, Jv::Float64, vn_tol::Float64,
                    ::Val{ND}
                ) where {P, ND}
                β, γ, δ = @index(Local, NTuple)
                g = @index(Group, Linear)
                sh = @localmem Float64 ($nv_nodes, 2)
                n_sp = P^ND
                FT = eltype(f)

                @inbounds begin
                    tid = β + $Pv * ((γ - 1) + $Pv * (δ - 1))
                    s = (g - 1) % n_sp + 1
                    c = (g - 1) ÷ n_sp + 1
                    ix = Int(obs_cells[1, c]); iy = Int(obs_cells[2, c]); iz = Int(obs_cells[3, c])
                    x, y, z = _obs_node_pos(lo1, lo2, lo3, h1, h2, h3, basis_x.ξ, ix, iy, iz, s, Val(P), Val(ND))
                    d = Float64(signed_distance(shape, x, y, z))

                    n_in_loc = 0.0
                    ng_loc = 0.0
                    if -delta_p <= d <= 0.0
                        n_hat = surface_normal(shape, x, y, z)
                        nx_h = Float64(n_hat[1]); ny_h = Float64(n_hat[2]); nz_h = Float64(n_hat[3])
                        ξv = basis_v.ξ; wv = basis_v.w
                        w_vel = Float64(_sv_get(wv, β)) * Float64(_sv_get(wv, γ)) * Float64(_sv_get(wv, δ))
                        off_x = (Float64(_sv_get(ξv, β)) + 1.0) * 0.5
                        off_y = (Float64(_sv_get(ξv, γ)) + 1.0) * 0.5
                        off_z = (Float64(_sv_get(ξv, δ)) + 1.0) * 0.5
                        p_start = Int(obs_offsets[c])
                        p_end = Int(obs_offsets[c + 1]) - 1
                        for ptr in p_start:p_end
                            b = Int(obs_blocks[ptr])
                            vx = vmin1 + dv1 * (Float64(coords[ND + 1, b] - 1) + off_x)
                            vy = vmin2 + dv2 * (Float64(coords[ND + 2, b] - 1) + off_y)
                            vz = vmin3 + dv3 * (Float64(coords[ND + 3, b] - 1) + off_z)
                            vn = vx * nx_h + vy * ny_h + vz * nz_h
                            if vn < -vn_tol
                                lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s - 1) + n_sp * (b - 1))))
                                val = Float64(f[lin])
                                val > 0.0 && (n_in_loc += w_vel * val)
                            elseif vn > vn_tol
                                g_v = vn * exp(-(vx * vx + vy * vy + vz * vz) * inv_2T)
                                ng_loc += w_vel * g_v
                            end
                        end
                    end
                    sh[tid, 1] = n_in_loc
                    sh[tid, 2] = ng_loc
                end
                @synchronize

                $(red_exprs...)

                @inbounds begin
                    FT2 = eltype(f)
                    g2 = @index(Group, Linear)
                    n_sp2 = P^ND
                    s2 = (g2 - 1) % n_sp2 + 1
                    c2 = (g2 - 1) ÷ n_sp2 + 1
                    ix2 = Int(obs_cells[1, c2]); iy2 = Int(obs_cells[2, c2]); iz2 = Int(obs_cells[3, c2])
                    x2, y2, z2 = _obs_node_pos(lo1, lo2, lo3, h1, h2, h3, basis_x.ξ, ix2, iy2, iz2, s2, Val(P), Val(ND))
                    d2 = Float64(signed_distance(shape, x2, y2, z2))
                    if d2 <= 0.0
                        p_start2 = Int(obs_offsets[c2])
                        p_end2 = Int(obs_offsets[c2 + 1]) - 1
                        if d2 < -delta_p
                            for ptr in p_start2:p_end2
                                b = Int(obs_blocks[ptr])
                                lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp2 * (b - 1))))
                                f[lin] = zero(FT2)
                            end
                        else
                            n_in = sh[1, 1] * Jv
                            N_g = sh[1, 2] * Jv
                            alpha = (n_in > 1.0e-30 && N_g > 1.0e-30) ? (n_in / N_g) : 0.0
                            n_hat2 = surface_normal(shape, x2, y2, z2)
                            nx_h2 = Float64(n_hat2[1]); ny_h2 = Float64(n_hat2[2]); nz_h2 = Float64(n_hat2[3])
                            ξv2 = basis_v.ξ
                            off2_x = (Float64(_sv_get(ξv2, β)) + 1.0) * 0.5
                            off2_y = (Float64(_sv_get(ξv2, γ)) + 1.0) * 0.5
                            off2_z = (Float64(_sv_get(ξv2, δ)) + 1.0) * 0.5
                            for ptr in p_start2:p_end2
                                b = Int(obs_blocks[ptr])
                                vx = vmin1 + dv1 * (Float64(coords[ND + 1, b] - 1) + off2_x)
                                vy = vmin2 + dv2 * (Float64(coords[ND + 2, b] - 1) + off2_y)
                                vz = vmin3 + dv3 * (Float64(coords[ND + 3, b] - 1) + off2_z)
                                vn = vx * nx_h2 + vy * ny_h2 + vz * nz_h2
                                lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp2 * (b - 1))))
                                if vn > vn_tol
                                    if alpha > 0.0
                                        g_v = vn * exp(-(vx * vx + vy * vy + vz * vz) * inv_2T)
                                        f[lin] += FT2(alpha * g_v)
                                    end
                                else
                                    f[lin] = zero(FT2)
                                end
                            end
                        end
                    end
                end
            end

            @kernel unsafe_indices = true function $(kspec)(
                    f, @Const(f_snap), f_delta, @Const(coords),
                    @Const(obs_cells), @Const(obs_offsets), @Const(obs_blocks), @Const(v_to_ptr),
                    shape, basis_x::GLLBasis{P}, basis_v::GLLBasis{$Pv},
                    lo1::Float64, lo2::Float64, lo3::Float64,
                    h1::Float64, h2::Float64, h3::Float64,
                    vmin1::Float64, vmin2::Float64, vmin3::Float64,
                    dv1::Float64, dv2::Float64, dv3::Float64,
                    inv_dv1::Float64, inv_dv2::Float64, inv_dv3::Float64,
                    nvx::Int, nvy::Int, nvz::Int, delta_p::Float64, Jv::Float64, vn_tol::Float64,
                    ::Val{ND}
                ) where {P, ND}
                β, γ, δ = @index(Local, NTuple)
                g = @index(Group, Linear)
                sh = @localmem Float64 ($nv_nodes, 2)
                n_sp = P^ND
                FT = eltype(f)

                @inbounds begin
                    tid = β + $Pv * ((γ - 1) + $Pv * (δ - 1))
                    s = (g - 1) % n_sp + 1
                    c = (g - 1) ÷ n_sp + 1
                    ix = Int(obs_cells[1, c]); iy = Int(obs_cells[2, c]); iz = Int(obs_cells[3, c])
                    x, y, z = _obs_node_pos(lo1, lo2, lo3, h1, h2, h3, basis_x.ξ, ix, iy, iz, s, Val(P), Val(ND))
                    d = Float64(signed_distance(shape, x, y, z))

                    n_in_loc = 0.0
                    n_ref_loc = 0.0
                    if -delta_p <= d <= 0.0
                        n_hat = surface_normal(shape, x, y, z)
                        nx_h = Float64(n_hat[1]); ny_h = Float64(n_hat[2]); nz_h = Float64(n_hat[3])
                        ξv = basis_v.ξ; wv = basis_v.w
                        w_vel = Float64(_sv_get(wv, β)) * Float64(_sv_get(wv, γ)) * Float64(_sv_get(wv, δ))
                        off_x = (Float64(_sv_get(ξv, β)) + 1.0) * 0.5
                        off_y = (Float64(_sv_get(ξv, γ)) + 1.0) * 0.5
                        off_z = (Float64(_sv_get(ξv, δ)) + 1.0) * 0.5
                        p_start = Int(obs_offsets[c])
                        p_end = Int(obs_offsets[c + 1]) - 1
                        for ptr in p_start:p_end
                            b = Int(obs_blocks[ptr])
                            vx = vmin1 + dv1 * (Float64(coords[ND + 1, b] - 1) + off_x)
                            vy = vmin2 + dv2 * (Float64(coords[ND + 2, b] - 1) + off_y)
                            vz = vmin3 + dv3 * (Float64(coords[ND + 3, b] - 1) + off_z)
                            vn = vx * nx_h + vy * ny_h + vz * nz_h
                            val = Float64(f_snap[β, γ, δ, s, ptr])
                            if vn < -vn_tol && val > 0.0
                                n_in_loc += w_vel * val
                            end
                            if vn > vn_tol
                                v_rx = vx - 2.0 * vn * nx_h
                                v_ry = vy - 2.0 * vn * ny_h
                                v_rz = vz - 2.0 * vn * nz_h
                                sx = (v_rx - vmin1) * inv_dv1
                                sy = (v_ry - vmin2) * inv_dv2
                                sz = (v_rz - vmin3) * inv_dv3
                                val_r = 0.0
                                if -1.0e-12 <= sx <= nvx + 1.0e-12 && -1.0e-12 <= sy <= nvy + 1.0e-12 && -1.0e-12 <= sz <= nvz + 1.0e-12
                                    ix_r = clamp(floor(Int, sx) + 1, 1, nvx)
                                    iy_r = clamp(floor(Int, sy) + 1, 1, nvy)
                                    iz_r = clamp(floor(Int, sz) + 1, 1, nvz)
                                    kr = Int(v_to_ptr[ix_r, iy_r, iz_r, c])
                                    if kr > 0
                                        ξ1 = clamp(2.0 * (sx - (ix_r - 1)) - 1.0, -1.0, 1.0)
                                        ξ2 = clamp(2.0 * (sy - (iy_r - 1)) - 1.0, -1.0, 1.0)
                                        ξ3 = clamp(2.0 * (sz - (iz_r - 1)) - 1.0, -1.0, 1.0)
                                        val_r = max(0.0, _obs_interp_3d_dev(f_snap, s, kr, ξv, ξ1, ξ2, ξ3, Val($Pv)))
                                    end
                                end
                                f_delta[β, γ, δ, s, ptr] = val_r
                                n_ref_loc += w_vel * val_r
                            else
                                f_delta[β, γ, δ, s, ptr] = 0.0
                            end
                        end
                    end
                    sh[tid, 1] = n_in_loc
                    sh[tid, 2] = n_ref_loc
                end
                @synchronize

                $(red_exprs...)

                @inbounds begin
                    FT2 = eltype(f)
                    g2 = @index(Group, Linear)
                    n_sp2 = P^ND
                    s2 = (g2 - 1) % n_sp2 + 1
                    c2 = (g2 - 1) ÷ n_sp2 + 1
                    ix2 = Int(obs_cells[1, c2]); iy2 = Int(obs_cells[2, c2]); iz2 = Int(obs_cells[3, c2])
                    x2, y2, z2 = _obs_node_pos(lo1, lo2, lo3, h1, h2, h3, basis_x.ξ, ix2, iy2, iz2, s2, Val(P), Val(ND))
                    d2 = Float64(signed_distance(shape, x2, y2, z2))
                    if d2 <= 0.0
                        p_start2 = Int(obs_offsets[c2])
                        p_end2 = Int(obs_offsets[c2 + 1]) - 1
                        if d2 < -delta_p
                            for ptr in p_start2:p_end2
                                b = Int(obs_blocks[ptr])
                                lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp2 * (b - 1))))
                                f[lin] = zero(FT2)
                            end
                        else
                            n_in = sh[1, 1] * Jv
                            n_ref = sh[1, 2] * Jv
                            scale = (n_in > 1.0e-30 && n_ref > 1.0e-30) ? (n_in / n_ref) : 0.0
                            n_hat2 = surface_normal(shape, x2, y2, z2)
                            nx_h2 = Float64(n_hat2[1]); ny_h2 = Float64(n_hat2[2]); nz_h2 = Float64(n_hat2[3])
                            ξv2 = basis_v.ξ
                            off2_x = (Float64(_sv_get(ξv2, β)) + 1.0) * 0.5
                            off2_y = (Float64(_sv_get(ξv2, γ)) + 1.0) * 0.5
                            off2_z = (Float64(_sv_get(ξv2, δ)) + 1.0) * 0.5
                            for ptr in p_start2:p_end2
                                b = Int(obs_blocks[ptr])
                                vx = vmin1 + dv1 * (Float64(coords[ND + 1, b] - 1) + off2_x)
                                vy = vmin2 + dv2 * (Float64(coords[ND + 2, b] - 1) + off2_y)
                                vz = vmin3 + dv3 * (Float64(coords[ND + 3, b] - 1) + off2_z)
                                vn = vx * nx_h2 + vy * ny_h2 + vz * nz_h2
                                lin = β + $Pv * ((γ - 1) + $Pv * ((δ - 1) + $Pv * ((s2 - 1) + n_sp2 * (b - 1))))
                                if vn > vn_tol
                                    if scale > 0.0
                                        f[lin] += FT2(scale * f_delta[β, γ, δ, s2, ptr])
                                    end
                                else
                                    f[lin] = zero(FT2)
                                end
                            end
                        end
                    end
                end
            end
        end
    )
end

@_obs_reflect_kernels 2
@_obs_reflect_kernels 3
@_obs_reflect_kernels 4
@_obs_reflect_kernels 5

function _apply_obstacle_particles_reflect_device!(
        f::AbstractArray{FT},
        block_coords::AbstractMatrix{<:Integer},
        obs::AbstractObstacle{FTO},
        lo::Tuple{Real, Real, Real},
        h::Tuple{Real, Real, Real},
        vmin::AbstractVector{<:Real},
        dv::AbstractVector{<:Real},
        basis_x::GLLBasis{P},
        basis_v::GLLBasis{Pv},
        n_active::Integer,
        ::Val{ND},
    ) where {FT, FTO, P, Pv, ND}
    n_act = Int(n_active)
    n_act == 0 && return nothing
    ξx = basis_x.ξ
    lo1, lo2, lo3 = Float64(lo[1]), Float64(lo[2]), Float64(lo[3])
    h1, h2, h3 = Float64(h[1]), Float64(h[2]), Float64(h[3])
    max_h = ND == 2 ? max(h1, h2) : max(h1, h2, h3)
    delta_p = min(Float64(characteristic_length(obs)), 1.5 * max_h)

    vmin1, vmin2, vmin3 = Float64(vmin[1]), Float64(vmin[2]), Float64(vmin[3])
    dv1, dv2, dv3 = Float64(dv[1]), Float64(dv[2]), Float64(dv[3])
    inv_dv1, inv_dv2, inv_dv3 = 1.0 / dv1, 1.0 / dv2, 1.0 / dv3
    vn_tol = 1.0e-12 * max(dv1, dv2, dv3)
    Jv = (0.5 * dv1) * (0.5 * dv2) * (0.5 * dv3)
    is_specular = (obs.particle_bc === :specular)
    T_eff = max(Float64(obs.surface_temp), 0.15 * (min(dv1, dv2, dv3) / Pv)^2)
    inv_2T = 0.5 / T_eff

    coords_h = Matrix{Int32}(undef, ND + 3, n_act)
    copyto!(coords_h, 1, block_coords, 1, (ND + 3) * n_act)

    nvx = 1; nvy = 1; nvz = 1
    @inbounds for b in 1:n_act
        ivx = Int(coords_h[ND + 1, b]); ivy = Int(coords_h[ND + 2, b]); ivz = Int(coords_h[ND + 3, b])
        ivx > nvx && (nvx = ivx)
        ivy > nvy && (nvy = ivy)
        ivz > nvz && (nvz = ivz)
    end

    obs_cells = Dict{NTuple{3, Int}, Vector{Int32}}()
    cell_has_obs = Dict{NTuple{3, Int}, Bool}()
    @inbounds for b in 1:n_act
        ix = Int(coords_h[1, b]); iy = Int(coords_h[2, b]); iz = ND == 3 ? Int(coords_h[3, b]) : 1
        key = (ix, iy, iz)
        hit = get(cell_has_obs, key, nothing)
        if hit === nothing
            xc = lo1 + (ix - 1) * h1; yc = lo2 + (iy - 1) * h2
            zc = ND == 3 ? (lo3 + (iz - 1) * h3) : 0.0
            found = false
            if ND == 2
                for ay in 1:P
                    y = yc + 0.5 * (Float64(ξx[ay]) + 1.0) * h2
                    for ax in 1:P
                        x = xc + 0.5 * (Float64(ξx[ax]) + 1.0) * h1
                        if obstacle_distance(obs, x, y, 0.0) <= 0.0
                            found = true; break
                        end
                    end
                    found && break
                end
            else
                for az in 1:P
                    z = zc + 0.5 * (Float64(ξx[az]) + 1.0) * h3
                    for ay in 1:P
                        y = yc + 0.5 * (Float64(ξx[ay]) + 1.0) * h2
                        for ax in 1:P
                            x = xc + 0.5 * (Float64(ξx[ax]) + 1.0) * h1
                            if obstacle_distance(obs, x, y, z) <= 0.0
                                found = true; break
                            end
                        end
                        found && break
                    end
                    found && break
                end
            end
            cell_has_obs[key] = found
            hit = found
        end
        hit || continue
        vec = get!(obs_cells, key) do
            Int32[]
        end
        push!(vec, Int32(b))
    end
    isempty(obs_cells) && return nothing

    n_obs = length(obs_cells)
    obs_cells_h = Matrix{Int32}(undef, 3, n_obs)
    obs_offsets_h = Vector{Int32}(undef, n_obs + 1)
    total_obs_blocks = 0
    for vec in values(obs_cells)
        total_obs_blocks += length(vec)
    end
    obs_blocks_h = Vector{Int32}(undef, total_obs_blocks)
    v_to_ptr_h = is_specular ? zeros(Int32, nvx, nvy, nvz, n_obs) : Array{Int32, 4}(undef, 0, 0, 0, 0)

    c_idx = 0
    ptr_idx = 1
    @inbounds for ((ix, iy, iz), blks) in obs_cells
        c_idx += 1
        obs_cells_h[1, c_idx] = Int32(ix)
        obs_cells_h[2, c_idx] = Int32(iy)
        obs_cells_h[3, c_idx] = Int32(iz)
        obs_offsets_h[c_idx] = Int32(ptr_idx)
        for b in blks
            obs_blocks_h[ptr_idx] = b
            if is_specular
                bi = Int(b)
                v_to_ptr_h[Int(coords_h[ND + 1, bi]), Int(coords_h[ND + 2, bi]), Int(coords_h[ND + 3, bi]), c_idx] = Int32(ptr_idx)
            end
            ptr_idx += 1
        end
    end
    obs_offsets_h[n_obs + 1] = Int32(ptr_idx)

    be = get_backend(f)
    obs_cells_d = similar(block_coords, Int32, 3, n_obs); copyto!(obs_cells_d, obs_cells_h)
    obs_offsets_d = similar(block_coords, Int32, n_obs + 1); copyto!(obs_offsets_d, obs_offsets_h)
    obs_blocks_d = similar(block_coords, Int32, total_obs_blocks); copyto!(obs_blocks_d, obs_blocks_h)
    n_sp = P^ND
    shape = _device_shape(obs, Float64)

    if is_specular
        v_to_ptr_d = similar(block_coords, Int32, nvx, nvy, nvz, n_obs); copyto!(v_to_ptr_d, v_to_ptr_h)
        f_snap = similar(f, FT, Pv, Pv, Pv, n_sp, total_obs_blocks)
        f_delta = similar(f, Float64, Pv, Pv, Pv, n_sp, total_obs_blocks)
        n_per_blk = Pv * Pv * Pv * n_sp
        _obs_snap_kernel!(be)(f_snap, f, obs_blocks_d, n_per_blk; ndrange = (n_per_blk, total_obs_blocks))
        _sync_cpu_ka!(be)
        kspec_fn = Pv == 2 ? _obs_specular_kernel_2 :
            Pv == 3 ? _obs_specular_kernel_3 :
            Pv == 4 ? _obs_specular_kernel_4 : _obs_specular_kernel_5
        kspec_fn(be, (Pv, Pv, Pv))(
            f, f_snap, f_delta, block_coords,
            obs_cells_d, obs_offsets_d, obs_blocks_d, v_to_ptr_d,
            shape, basis_x, basis_v,
            lo1, lo2, lo3, h1, h2, h3,
            vmin1, vmin2, vmin3, dv1, dv2, dv3, inv_dv1, inv_dv2, inv_dv3,
            nvx, nvy, nvz, delta_p, Jv, vn_tol, Val(ND);
            ndrange = (Pv * n_sp, Pv, Pv * n_obs)
        )
        _sync_cpu_ka!(be)
    else
        ktherm_fn = Pv == 2 ? _obs_thermal_kernel_2 :
            Pv == 3 ? _obs_thermal_kernel_3 :
            Pv == 4 ? _obs_thermal_kernel_4 : _obs_thermal_kernel_5
        ktherm_fn(be, (Pv, Pv, Pv))(
            f, block_coords, obs_cells_d, obs_offsets_d, obs_blocks_d,
            shape, basis_x, basis_v,
            lo1, lo2, lo3, h1, h2, h3,
            vmin1, vmin2, vmin3, dv1, dv2, dv3,
            delta_p, inv_2T, Jv, vn_tol, Val(ND);
            ndrange = (Pv * n_sp, Pv, Pv * n_obs)
        )
        _sync_cpu_ka!(be)
    end
    return nothing
end

# ==============================================================================
# Insulating obstacle boundary condition: solve ∇²E = 0 inside the obstacle
# using a matrix-free continuous GLL spectral-element stiffness operator on the
# minimal element bounding box, solved with warm-started Jacobi-PCG.
# ==============================================================================

struct InsulatingObstacleCache{ND, P, FTF, FT, Obs, KMat, MaskArr, FieldArr, VecArr}
    obs::Obs
    lo::NTuple{3, FT}
    h::NTuple{3, FT}
    ncells::NTuple{3, Int}
    box_min::NTuple{3, Int}
    box_n::NTuple{3, Int}
    n_inside::Int
    K1D::KMat
    inv_half_h::NTuple{3, FTF}
    Mx::VecArr
    My::VecArr
    Mz::VecArr
    inside::MaskArr
    diag_buf::FieldArr
    u::FieldArr
    r::FieldArr
    z::FieldArr
    p::FieldArr
    Ap::FieldArr
    u_prev::NTuple{3, FieldArr}
end

function _cache_matches(
        c::InsulatingObstacleCache{ND, P, FTF, FT},
        obs, lo::NTuple{3, FT}, h::NTuple{3, FT}, ncells::NTuple{3, Int},
        ::GLLBasis{P}, ::Type{FTF}, ::Val{ND}, arr_proto
    ) where {ND, P, FTF, FT}
    return c.obs == obs && c.lo == lo && c.h == h && c.ncells == ncells &&
        typeof(get_backend(c.u)) == typeof(get_backend(arr_proto))
end
_cache_matches(::Any, obs, lo, h, ncells, basis, FTF, nd, arr_proto) = false

@inline function _dg_axis_pair(g::Int, q::Int, i_min::Int, N::Int)
    m = (g - 1) % q
    e = (g - 1) ÷ q + 1
    if m != 0
        return (1, i_min + e - 1, m + 1, 1, 1)
    end
    ix_L = i_min + e - 2
    ix_R = i_min + e - 1
    has_L = ix_L >= 1
    has_R = ix_R <= N
    if has_L && has_R
        return (2, ix_L, q + 1, ix_R, 1)
    elseif has_L
        return (1, ix_L, q + 1, 1, 1)
    else
        return (1, ix_R, 1, 1, 1)
    end
end

function _build_1d_mass_and_kdiag(
        n_box::Int, h::Real, basis::GLLBasis{P}, K1D::SMatrix{P, P, FTF}
    ) where {P, FTF}
    q = P - 1
    N_cg = q * n_box + 1
    M = zeros(FTF, N_cg)
    Kdiag = zeros(FTF, N_cg)
    half_h = FTF(0.5 * h)
    inv_half_h = FTF(2.0 / h)
    for g in 1:N_cg
        m = (g - 1) % q
        if m != 0
            a = m + 1
            M[g] = half_h * FTF(basis.w[a])
            Kdiag[g] = inv_half_h * K1D[a, a]
        else
            m_val = zero(FTF)
            k_val = zero(FTF)
            if g > 1
                m_val += half_h * FTF(basis.w[P])
                k_val += inv_half_h * K1D[P, P]
            end
            if g < N_cg
                m_val += half_h * FTF(basis.w[1])
                k_val += inv_half_h * K1D[1, 1]
            end
            M[g] = m_val
            Kdiag[g] = k_val
        end
    end
    return M, Kdiag
end

function _build_insulating_cache(
        arr_proto::AbstractArray{FTF},
        obs::AbstractObstacle,
        lo::NTuple{3, FT},
        h::NTuple{3, FT},
        ncells::NTuple{3, Int},
        basis::GLLBasis{P},
        ::Val{ND}
    ) where {ND, P, FTF, FT}
    backend = get_backend(arr_proto)
    ξ = basis.ξ
    q = P - 1
    Nx, Ny, Nz = ncells

    # Reference 1D GLL stiffness matrix K_ref = D' * diag(w) * D
    K_mat = zeros(FTF, P, P)
    for j in 1:P, i in 1:P
        s = zero(Float64)
        for k in 1:P
            s += Float64(basis.D[k, i]) * Float64(basis.w[k]) * Float64(basis.D[k, j])
        end
        K_mat[i, j] = FTF(s)
    end
    K1D = SMatrix{P, P, FTF, P * P}(K_mat)

    # Scan for minimal element bounding box containing at least one interior node
    ix_min, ix_max = Nx + 1, 0
    iy_min, iy_max = Ny + 1, 0
    iz_min, iz_max = Nz + 1, 0
    for iz in 1:Nz
        z_cell = lo[3] + (iz - 1) * h[3]
        for iy in 1:Ny
            y_cell = lo[2] + (iy - 1) * h[2]
            for ix in 1:Nx
                x_cell = lo[1] + (ix - 1) * h[1]
                hit = false
                if ND == 2
                    for ay in 1:P, ax in 1:P
                        x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * h[1]
                        y = y_cell + FT(0.5) * (ξ[ay] + one(FT)) * h[2]
                        if obstacle_distance(obs, x, y, zero(FT)) < zero(FT)
                            hit = true
                            break
                        end
                    end
                else
                    for az in 1:P, ay in 1:P, ax in 1:P
                        x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * h[1]
                        y = y_cell + FT(0.5) * (ξ[ay] + one(FT)) * h[2]
                        z = z_cell + FT(0.5) * (ξ[az] + one(FT)) * h[3]
                        if obstacle_distance(obs, x, y, z) < zero(FT)
                            hit = true
                            break
                        end
                    end
                end
                if hit
                    ix < ix_min && (ix_min = ix)
                    ix > ix_max && (ix_max = ix)
                    iy < iy_min && (iy_min = iy)
                    iy > iy_max && (iy_max = iy)
                    iz < iz_min && (iz_min = iz)
                    iz > iz_max && (iz_max = iz)
                end
            end
        end
    end

    if ix_max < ix_min
        # Obstacle has no interior nodes in the domain
        empty_shape = ND == 2 ? (1, 1) : (1, 1, 1)
        inside_d = KernelAbstractions.zeros(backend, Bool, empty_shape...)
        ebuf = () -> KernelAbstractions.zeros(backend, FTF, empty_shape...)
        v1 = () -> KernelAbstractions.zeros(backend, FTF, 1)
        return InsulatingObstacleCache{ND, P, FTF, FT, typeof(obs), typeof(K1D), typeof(inside_d), typeof(ebuf()), typeof(v1())}(
            obs, lo, h, ncells, (1, 1, 1), (0, 0, 0), 0, K1D,
            (FTF(2 / h[1]), FTF(2 / h[2]), FTF(2 / h[3])),
            v1(), v1(), v1(), inside_d, ebuf(), ebuf(), ebuf(), ebuf(), ebuf(), ebuf(),
            (ebuf(), ebuf(), ebuf())
        )
    end

    nx_box = ix_max - ix_min + 1
    ny_box = iy_max - iy_min + 1
    nz_box = ND == 3 ? (iz_max - iz_min + 1) : 1

    Mx_h, Kdx_h = _build_1d_mass_and_kdiag(nx_box, h[1], basis, K1D)
    My_h, Kdy_h = _build_1d_mass_and_kdiag(ny_box, h[2], basis, K1D)
    Mz_h, Kdz_h = ND == 3 ? _build_1d_mass_and_kdiag(nz_box, h[3], basis, K1D) : (ones(FTF, 1), zeros(FTF, 1))

    Nx_cg = length(Mx_h)
    Ny_cg = length(My_h)
    Nz_cg = ND == 3 ? length(Mz_h) : 1

    cg_shape = ND == 2 ? (Nx_cg, Ny_cg) : (Nx_cg, Ny_cg, Nz_cg)
    inside_h = falses(cg_shape...)
    diag_h = zeros(FTF, cg_shape...)
    n_inside = 0

    @inline cg_coord(g, i_min, lo_d, h_d) = begin
        e = (g - 1) ÷ q
        m = (g - 1) % q
        if g == q * ((g - 1) ÷ q) + 1 && e > 0
            # shared face: right end of previous element == left end of element e
            return lo_d + (i_min + e - 1) * h_d
        end
        return lo_d + (i_min + e - 1) * h_d + FT(0.5) * (ξ[m + 1] + one(FT)) * h_d
    end

    if ND == 2
        for gy in 1:Ny_cg
            y = cg_coord(gy, iy_min, lo[2], h[2])
            on_y_bnd = (gy == 1 || gy == Ny_cg)
            for gx in 1:Nx_cg
                x = cg_coord(gx, ix_min, lo[1], h[1])
                on_x_bnd = (gx == 1 || gx == Nx_cg)
                d_val = My_h[gy] * Kdx_h[gx] + Mx_h[gx] * Kdy_h[gy]
                is_in = !(on_x_bnd || on_y_bnd) && (obstacle_distance(obs, x, y, zero(FT)) < zero(FT))
                inside_h[gx, gy] = is_in
                if is_in
                    n_inside += 1
                    diag_h[gx, gy] = one(FTF) / d_val
                else
                    diag_h[gx, gy] = d_val
                end
            end
        end
    else
        for gz in 1:Nz_cg
            z = cg_coord(gz, iz_min, lo[3], h[3])
            on_z_bnd = (gz == 1 || gz == Nz_cg)
            for gy in 1:Ny_cg
                y = cg_coord(gy, iy_min, lo[2], h[2])
                on_y_bnd = (gy == 1 || gy == Ny_cg)
                for gx in 1:Nx_cg
                    x = cg_coord(gx, ix_min, lo[1], h[1])
                    on_x_bnd = (gx == 1 || gx == Nx_cg)
                    d_val = My_h[gy] * Mz_h[gz] * Kdx_h[gx] +
                        Mx_h[gx] * Mz_h[gz] * Kdy_h[gy] +
                        Mx_h[gx] * My_h[gy] * Kdz_h[gz]
                    is_in = !(on_x_bnd || on_y_bnd || on_z_bnd) && (obstacle_distance(obs, x, y, z) < zero(FT))
                    inside_h[gx, gy, gz] = is_in
                    if is_in
                        n_inside += 1
                        diag_h[gx, gy, gz] = one(FTF) / d_val
                    else
                        diag_h[gx, gy, gz] = d_val
                    end
                end
            end
        end
    end

    to_dev(A::AbstractArray{T}) where {T} = begin
        if backend isa CPU
            return Array{T}(A)
        end
        d = KernelAbstractions.allocate(backend, T, size(A)...)
        copyto!(d, Array{T}(A))
        return d
    end

    Mx_d = to_dev(Mx_h)
    My_d = to_dev(My_h)
    Mz_d = to_dev(Mz_h)
    inside_d = to_dev(Array{Bool}(inside_h))
    diag_d = to_dev(diag_h)
    zbuf = () -> KernelAbstractions.zeros(backend, FTF, cg_shape...)

    return InsulatingObstacleCache{ND, P, FTF, FT, typeof(obs), typeof(K1D), typeof(inside_d), typeof(diag_d), typeof(Mx_d)}(
        obs, lo, h, ncells, (ix_min, iy_min, iz_min), (nx_box, ny_box, nz_box),
        n_inside, K1D,
        (FTF(2 / h[1]), FTF(2 / h[2]), FTF(2 / h[3])),
        Mx_d, My_d, Mz_d, inside_d, diag_d,
        zbuf(), zbuf(), zbuf(), zbuf(), zbuf(),
        (zbuf(), zbuf(), zbuf())
    )
end

function _get_insulating_cache(
        arr_proto::AbstractArray{FTF},
        obs::AbstractObstacle,
        lo::NTuple{3, FT},
        h::NTuple{3, FT},
        ncells::NTuple{3, Int},
        basis::GLLBasis{P},
        work::Union{Nothing, StepWorkspace},
        nd::Val{ND}
    ) where {ND, P, FTF, FT}
    if work !== nothing
        c = work.obstacle_laplace
        if _cache_matches(c, obs, lo, h, ncells, basis, FTF, nd, arr_proto)
            return c
        end
        c_new = _build_insulating_cache(arr_proto, obs, lo, h, ncells, basis, nd)
        work.obstacle_laplace = c_new
        return c_new
    end
    return _build_insulating_cache(arr_proto, obs, lo, h, ncells, basis, nd)
end

# --- 1D stiffness action along one axis at a single CG node (zero atomics) ---

@inline function _k1d_x_2d(u, K1D::SMatrix{P, P, FTF}, inv_hx::FTF, gx::Int, gy::Int, Nx_cg::Int) where {P, FTF}
    q = P - 1
    m = (gx - 1) % q
    s = zero(FTF)
    @inbounds if m != 0
        a = m + 1
        g0 = gx - a
        for k in 1:P
            s += K1D[a, k] * u[g0 + k, gy]
        end
    else
        if gx > 1
            g0 = gx - P
            for k in 1:P
                s += K1D[P, k] * u[g0 + k, gy]
            end
        end
        if gx < Nx_cg
            g0 = gx - 1
            for k in 1:P
                s += K1D[1, k] * u[g0 + k, gy]
            end
        end
    end
    return inv_hx * s
end

@inline function _k1d_y_2d(u, K1D::SMatrix{P, P, FTF}, inv_hy::FTF, gx::Int, gy::Int, Ny_cg::Int) where {P, FTF}
    q = P - 1
    m = (gy - 1) % q
    s = zero(FTF)
    @inbounds if m != 0
        a = m + 1
        g0 = gy - a
        for k in 1:P
            s += K1D[a, k] * u[gx, g0 + k]
        end
    else
        if gy > 1
            g0 = gy - P
            for k in 1:P
                s += K1D[P, k] * u[gx, g0 + k]
            end
        end
        if gy < Ny_cg
            g0 = gy - 1
            for k in 1:P
                s += K1D[1, k] * u[gx, g0 + k]
            end
        end
    end
    return inv_hy * s
end

@inline function _k1d_x_3d(u, K1D::SMatrix{P, P, FTF}, inv_hx::FTF, gx::Int, gy::Int, gz::Int, Nx_cg::Int) where {P, FTF}
    q = P - 1
    m = (gx - 1) % q
    s = zero(FTF)
    @inbounds if m != 0
        a = m + 1
        g0 = gx - a
        for k in 1:P
            s += K1D[a, k] * u[g0 + k, gy, gz]
        end
    else
        if gx > 1
            g0 = gx - P
            for k in 1:P
                s += K1D[P, k] * u[g0 + k, gy, gz]
            end
        end
        if gx < Nx_cg
            g0 = gx - 1
            for k in 1:P
                s += K1D[1, k] * u[g0 + k, gy, gz]
            end
        end
    end
    return inv_hx * s
end

@inline function _k1d_y_3d(u, K1D::SMatrix{P, P, FTF}, inv_hy::FTF, gx::Int, gy::Int, gz::Int, Ny_cg::Int) where {P, FTF}
    q = P - 1
    m = (gy - 1) % q
    s = zero(FTF)
    @inbounds if m != 0
        a = m + 1
        g0 = gy - a
        for k in 1:P
            s += K1D[a, k] * u[gx, g0 + k, gz]
        end
    else
        if gy > 1
            g0 = gy - P
            for k in 1:P
                s += K1D[P, k] * u[gx, g0 + k, gz]
            end
        end
        if gy < Ny_cg
            g0 = gy - 1
            for k in 1:P
                s += K1D[1, k] * u[gx, g0 + k, gz]
            end
        end
    end
    return inv_hy * s
end

@inline function _k1d_z_3d(u, K1D::SMatrix{P, P, FTF}, inv_hz::FTF, gx::Int, gy::Int, gz::Int, Nz_cg::Int) where {P, FTF}
    q = P - 1
    m = (gz - 1) % q
    s = zero(FTF)
    @inbounds if m != 0
        a = m + 1
        g0 = gz - a
        for k in 1:P
            s += K1D[a, k] * u[gx, gy, g0 + k]
        end
    else
        if gz > 1
            g0 = gz - P
            for k in 1:P
                s += K1D[P, k] * u[gx, gy, g0 + k]
            end
        end
        if gz < Nz_cg
            g0 = gz - 1
            for k in 1:P
                s += K1D[1, k] * u[gx, gy, g0 + k]
            end
        end
    end
    return inv_hz * s
end

# --- Gather DG -> CG (exterior Dirichlet average + interior warm start) ---

@inline function _gather_node_2d(Ec, inside, u_prev, gx::Int, gy::Int, q::Int, box_min::NTuple{3, Int}, ncells::NTuple{3, Int})
    @inbounds if inside[gx, gy]
        return u_prev[gx, gy]
    end
    nx, ix1, ax1, ix2, ax2 = _dg_axis_pair(gx, q, box_min[1], ncells[1])
    ny, iy1, ay1, iy2, ay2 = _dg_axis_pair(gy, q, box_min[2], ncells[2])
    FTF = eltype(Ec)
    @inbounds begin
        s = Ec[ax1, ay1, ix1, iy1]
        if nx == 2
            s += Ec[ax2, ay1, ix2, iy1]
        end
        if ny == 2
            s += Ec[ax1, ay2, ix1, iy2]
            if nx == 2
                s += Ec[ax2, ay2, ix2, iy2]
            end
        end
    end
    return s / FTF(nx * ny)
end

@inline function _gather_node_3d(Ec, inside, u_prev, gx::Int, gy::Int, gz::Int, q::Int, box_min::NTuple{3, Int}, ncells::NTuple{3, Int})
    @inbounds if inside[gx, gy, gz]
        return u_prev[gx, gy, gz]
    end
    nx, ix1, ax1, ix2, ax2 = _dg_axis_pair(gx, q, box_min[1], ncells[1])
    ny, iy1, ay1, iy2, ay2 = _dg_axis_pair(gy, q, box_min[2], ncells[2])
    nz, iz1, az1, iz2, az2 = _dg_axis_pair(gz, q, box_min[3], ncells[3])
    FTF = eltype(Ec)
    @inbounds begin
        s = Ec[ax1, ay1, az1, ix1, iy1, iz1]
        if nx == 2
            s += Ec[ax2, ay1, az1, ix2, iy1, iz1]
        end
        if ny == 2
            s += Ec[ax1, ay2, az1, ix1, iy2, iz1]
            if nx == 2
                s += Ec[ax2, ay2, az1, ix2, iy2, iz1]
            end
        end
        if nz == 2
            s += Ec[ax1, ay1, az2, ix1, iy1, iz2]
            if nx == 2
                s += Ec[ax2, ay1, az2, ix2, iy1, iz2]
            end
            if ny == 2
                s += Ec[ax1, ay2, az2, ix1, iy2, iz2]
                if nx == 2
                    s += Ec[ax2, ay2, az2, ix2, iy2, iz2]
                end
            end
        end
    end
    return s / FTF(nx * ny * nz)
end

@kernel function _gather_dg_to_cg_kernel!(u, Ec, inside, u_prev, q::Int, box_min::NTuple{3, Int}, ncells::NTuple{3, Int}, ::Val{ND}) where {ND}
    I = @index(Global, Cartesian)
    @inbounds if ND == 2
        u[I] = _gather_node_2d(Ec, inside, u_prev, I[1], I[2], q, box_min, ncells)
    else
        u[I] = _gather_node_3d(Ec, inside, u_prev, I[1], I[2], I[3], q, box_min, ncells)
    end
end

function _gather_dg_to_cg!(u, Ec, u_prev, c::InsulatingObstacleCache{ND, P}, ::Val{ND}) where {ND, P}
    q = P - 1
    if _use_native_cpu(u, Ec)
        if ND == 2
            Nx_cg, Ny_cg = size(u)
            @inbounds for gy in 1:Ny_cg, gx in 1:Nx_cg
                u[gx, gy] = _gather_node_2d(Ec, c.inside, u_prev, gx, gy, q, c.box_min, c.ncells)
            end
        else
            Nx_cg, Ny_cg, Nz_cg = size(u)
            @inbounds for gz in 1:Nz_cg, gy in 1:Ny_cg, gx in 1:Nx_cg
                u[gx, gy, gz] = _gather_node_3d(Ec, c.inside, u_prev, gx, gy, gz, q, c.box_min, c.ncells)
            end
        end
    else
        _gather_dg_to_cg_kernel!(get_backend(u))(u, Ec, c.inside, u_prev, q, c.box_min, c.ncells, Val(ND); ndrange = size(u))
    end
    return nothing
end

# --- Scatter CG -> DG (interior nodes only) + save warm start ---

@inline function _scatter_node_2d!(Ec, u, inside, u_prev, gx::Int, gy::Int, q::Int, box_min::NTuple{3, Int}, ncells::NTuple{3, Int})
    @inbounds begin
        val = u[gx, gy]
        u_prev[gx, gy] = val
        if inside[gx, gy]
            nx, ix1, ax1, ix2, ax2 = _dg_axis_pair(gx, q, box_min[1], ncells[1])
            ny, iy1, ay1, iy2, ay2 = _dg_axis_pair(gy, q, box_min[2], ncells[2])
            Ec[ax1, ay1, ix1, iy1] = val
            if nx == 2
                Ec[ax2, ay1, ix2, iy1] = val
            end
            if ny == 2
                Ec[ax1, ay2, ix1, iy2] = val
                if nx == 2
                    Ec[ax2, ay2, ix2, iy2] = val
                end
            end
        end
    end
    return nothing
end

@inline function _scatter_node_3d!(Ec, u, inside, u_prev, gx::Int, gy::Int, gz::Int, q::Int, box_min::NTuple{3, Int}, ncells::NTuple{3, Int})
    @inbounds begin
        val = u[gx, gy, gz]
        u_prev[gx, gy, gz] = val
        if inside[gx, gy, gz]
            nx, ix1, ax1, ix2, ax2 = _dg_axis_pair(gx, q, box_min[1], ncells[1])
            ny, iy1, ay1, iy2, ay2 = _dg_axis_pair(gy, q, box_min[2], ncells[2])
            nz, iz1, az1, iz2, az2 = _dg_axis_pair(gz, q, box_min[3], ncells[3])
            Ec[ax1, ay1, az1, ix1, iy1, iz1] = val
            if nx == 2
                Ec[ax2, ay1, az1, ix2, iy1, iz1] = val
            end
            if ny == 2
                Ec[ax1, ay2, az1, ix1, iy2, iz1] = val
                if nx == 2
                    Ec[ax2, ay2, az1, ix2, iy2, iz1] = val
                end
            end
            if nz == 2
                Ec[ax1, ay1, az2, ix1, iy1, iz2] = val
                if nx == 2
                    Ec[ax2, ay1, az2, ix2, iy1, iz2] = val
                end
                if ny == 2
                    Ec[ax1, ay2, az2, ix1, iy2, iz2] = val
                    if nx == 2
                        Ec[ax2, ay2, az2, ix2, iy2, iz2] = val
                    end
                end
            end
        end
    end
    return nothing
end

@kernel function _scatter_cg_to_dg_kernel!(Ec, u, inside, u_prev, q::Int, box_min::NTuple{3, Int}, ncells::NTuple{3, Int}, ::Val{ND}) where {ND}
    I = @index(Global, Cartesian)
    if ND == 2
        _scatter_node_2d!(Ec, u, inside, u_prev, I[1], I[2], q, box_min, ncells)
    else
        _scatter_node_3d!(Ec, u, inside, u_prev, I[1], I[2], I[3], q, box_min, ncells)
    end
end

function _scatter_cg_to_dg!(Ec, u, u_prev, c::InsulatingObstacleCache{ND, P}, ::Val{ND}) where {ND, P}
    q = P - 1
    if _use_native_cpu(u, Ec)
        if ND == 2
            Nx_cg, Ny_cg = size(u)
            @inbounds for gy in 1:Ny_cg, gx in 1:Nx_cg
                _scatter_node_2d!(Ec, u, c.inside, u_prev, gx, gy, q, c.box_min, c.ncells)
            end
        else
            Nx_cg, Ny_cg, Nz_cg = size(u)
            @inbounds for gz in 1:Nz_cg, gy in 1:Ny_cg, gx in 1:Nx_cg
                _scatter_node_3d!(Ec, u, c.inside, u_prev, gx, gy, gz, q, c.box_min, c.ncells)
            end
        end
    else
        _scatter_cg_to_dg_kernel!(get_backend(u))(Ec, u, c.inside, u_prev, q, c.box_min, c.ncells, Val(ND); ndrange = size(u))
    end
    return nothing
end

# --- Stiffness matvec & PCG kernels ---

@kernel function _stiffness_cg_kernel!(
        y, x, inside, Mx, My, Mz, K1D::SMatrix{P, P, FTF}, inv_h::NTuple{3, FTF}, sign_scale::FTF, ::Val{ND}
    ) where {ND, P, FTF}
    I = @index(Global, Cartesian)
    @inbounds if inside[I]
        if ND == 2
            gx, gy = I[1], I[2]
            val = My[gy] * _k1d_x_2d(x, K1D, inv_h[1], gx, gy, size(x, 1)) +
                Mx[gx] * _k1d_y_2d(x, K1D, inv_h[2], gx, gy, size(x, 2))
            y[I] = sign_scale * val
        else
            gx, gy, gz = I[1], I[2], I[3]
            val = My[gy] * Mz[gz] * _k1d_x_3d(x, K1D, inv_h[1], gx, gy, gz, size(x, 1)) +
                Mx[gx] * Mz[gz] * _k1d_y_3d(x, K1D, inv_h[2], gx, gy, gz, size(x, 2)) +
                Mx[gx] * My[gy] * _k1d_z_3d(x, K1D, inv_h[3], gx, gy, gz, size(x, 3))
            y[I] = sign_scale * val
        end
    else
        y[I] = zero(FTF)
    end
end

function _apply_stiffness_cg!(y, x, c::InsulatingObstacleCache{ND, P, FTF}, sign_scale::FTF, ::Val{ND}) where {ND, P, FTF}
    if _use_native_cpu(y, x)
        K1D = c.K1D
        inv_h = c.inv_half_h
        Mx, My, Mz = c.Mx, c.My, c.Mz
        inside = c.inside
        if ND == 2
            Nx_cg, Ny_cg = size(x)
            @inbounds for gy in 1:Ny_cg, gx in 1:Nx_cg
                if inside[gx, gy]
                    val = My[gy] * _k1d_x_2d(x, K1D, inv_h[1], gx, gy, Nx_cg) +
                        Mx[gx] * _k1d_y_2d(x, K1D, inv_h[2], gx, gy, Ny_cg)
                    y[gx, gy] = sign_scale * val
                else
                    y[gx, gy] = zero(FTF)
                end
            end
        else
            Nx_cg, Ny_cg, Nz_cg = size(x)
            @inbounds for gz in 1:Nz_cg, gy in 1:Ny_cg, gx in 1:Nx_cg
                if inside[gx, gy, gz]
                    val = My[gy] * Mz[gz] * _k1d_x_3d(x, K1D, inv_h[1], gx, gy, gz, Nx_cg) +
                        Mx[gx] * Mz[gz] * _k1d_y_3d(x, K1D, inv_h[2], gx, gy, gz, Ny_cg) +
                        Mx[gx] * My[gy] * _k1d_z_3d(x, K1D, inv_h[3], gx, gy, gz, Nz_cg)
                    y[gx, gy, gz] = sign_scale * val
                else
                    y[gx, gy, gz] = zero(FTF)
                end
            end
        end
    else
        _stiffness_cg_kernel!(get_backend(y))(
            y, x, c.inside, c.Mx, c.My, c.Mz, c.K1D, c.inv_half_h, sign_scale, Val(ND); ndrange = size(y)
        )
    end
    return nothing
end

@kernel function _pcg_scale_init_kernel!(z, r, p, u, inside, diag_buf)
    I = @index(Global, Linear)
    @inbounds begin
        ui = u[I]
        aui = abs(ui)
        if inside[I]
            z[I] = zero(eltype(z))
            r[I] = aui
            p[I] = zero(eltype(p))
        else
            z[I] = diag_buf[I] * ui
            r[I] = zero(eltype(r))
            p[I] = aui
        end
    end
end

@kernel function _pcg_zero_inside_kernel!(u, inside)
    I = @index(Global, Linear)
    @inbounds if inside[I]
        u[I] = zero(eltype(u))
    end
end

@kernel function _pcg_precond_init_kernel!(r, z, p, inside, diag_buf, inv_s)
    I = @index(Global, Linear)
    @inbounds if inside[I]
        ri = inv_s * r[I]
        r[I] = ri
        zi = diag_buf[I] * ri
        z[I] = zi
        p[I] = zi
    else
        z[I] = zero(eltype(z))
        p[I] = zero(eltype(p))
    end
end

@kernel function _pcg_update_urz_kernel!(u, r, z, p, Ap, inside, diag_buf, u_step, alpha)
    I = @index(Global, Linear)
    @inbounds if inside[I]
        u[I] += u_step * p[I]
        ri = r[I] - alpha * Ap[I]
        r[I] = ri
        z[I] = diag_buf[I] * ri
    end
end

@kernel function _pcg_update_p_kernel!(p, z, inside, beta)
    I = @index(Global, Linear)
    @inbounds if inside[I]
        p[I] = z[I] + beta * p[I]
    end
end

function _solve_insulating_component!(
        Ec, u_prev_c, c::InsulatingObstacleCache{ND, P, FTF}, rtol::FTF, maxiter::Int, nd::Val{ND}
    ) where {ND, P, FTF}
    u, r, z, p, Ap = c.u, c.r, c.z, c.p, c.Ap
    inside, diag_buf = c.inside, c.diag_buf
    native = _use_native_cpu(u)
    n_tot = length(u)

    # 1. Gather exterior Dirichlet data & interior warm start
    _gather_dg_to_cg!(u, Ec, u_prev_c, c, nd)

    # Boundary-data scale b_scale = ||diag_buf * u_B||_2 and L_inf scales for warm-start check
    u_in_max = zero(FTF)
    u_bnd_max = zero(FTF)
    if native
        @inbounds for i in 1:n_tot
            ui = u[i]
            aui = abs(ui)
            if inside[i]
                z[i] = zero(FTF)
                if aui > u_in_max || !isfinite(aui)
                    u_in_max = aui
                end
            else
                z[i] = diag_buf[i] * ui
                if aui > u_bnd_max || !isfinite(aui)
                    u_bnd_max = aui
                end
            end
        end
    else
        _pcg_scale_init_kernel!(get_backend(u))(z, r, p, u, inside, diag_buf; ndrange = n_tot)
        u_in_max = maximum(r)
        u_bnd_max = maximum(p)
    end
    b_scale = norm(z)

    # Zero boundary data => exact harmonic extension is identically zero inside
    if b_scale == zero(FTF)
        if native
            @inbounds for i in 1:n_tot
                if inside[i]
                    u[i] = zero(FTF)
                end
            end
        else
            _pcg_zero_inside_kernel!(get_backend(u))(u, inside; ndrange = n_tot)
        end
        _scatter_cg_to_dg!(Ec, u, u_prev_c, c, nd)
        return nothing
    end

    # 2. Initial residual r = -K u on interior (0 outside)
    _apply_stiffness_cg!(r, u, c, -one(FTF), nd)
    r_norm = norm(r)
    tol_abs = rtol * b_scale

    if r_norm > tol_abs || !isfinite(r_norm) || !isfinite(u_in_max)
        # Discard stale warm start if worse than zero interior or if it would suffer
        # O(eps * ||u_prev||) mantissa cancellation relative to tol_abs
        if r_norm > FTF(2) * b_scale || u_in_max > FTF(2) * u_bnd_max ||
                tol_abs <= FTF(16) * eps(FTF) * r_norm || !isfinite(r_norm) || !isfinite(u_in_max)
            if native
                @inbounds for i in 1:n_tot
                    if inside[i]
                        u[i] = zero(FTF)
                    end
                end
            else
                _pcg_zero_inside_kernel!(get_backend(u))(u, inside; ndrange = n_tot)
            end
            _apply_stiffness_cg!(r, u, c, -one(FTF), nd)
            r_norm = norm(r)
        end

        if r_norm > tol_abs
            # Scale-normalize residual & search vectors by inv_s = inv(s) so PCG inner products
            # stay O(1) regardless of physical field magnitude E_ext (prevents O(E^2) underflow)
            s = max(r_norm, floatmin(FTF))
            inv_s = inv(s)
            tol_rel = tol_abs * inv_s

            if native
                @inbounds for i in 1:n_tot
                    if inside[i]
                        ri = inv_s * r[i]
                        r[i] = ri
                        zi = diag_buf[i] * ri
                        z[i] = zi
                        p[i] = zi
                    else
                        z[i] = zero(FTF)
                        p[i] = zero(FTF)
                    end
                end
            else
                _pcg_precond_init_kernel!(get_backend(u))(r, z, p, inside, diag_buf, inv_s; ndrange = n_tot)
            end
            rz = dot(r, z)

            if rz > floatmin(FTF) && isfinite(rz)
                for _ in 1:maxiter
                    _apply_stiffness_cg!(Ap, p, c, one(FTF), nd)
                    pAp = dot(p, Ap)
                    (!(pAp > floatmin(FTF)) || !isfinite(pAp)) && break
                    alpha = rz / pAp
                    u_step = alpha * s

                    if native
                        @inbounds for i in 1:n_tot
                            if inside[i]
                                u[i] += u_step * p[i]
                                ri = r[i] - alpha * Ap[i]
                                r[i] = ri
                                z[i] = diag_buf[i] * ri
                            end
                        end
                    else
                        _pcg_update_urz_kernel!(get_backend(u))(
                            u, r, z, p, Ap, inside, diag_buf, u_step, alpha; ndrange = n_tot
                        )
                    end

                    norm(r) <= tol_rel && break

                    rz_new = dot(r, z)
                    (!(rz_new > floatmin(FTF)) || !isfinite(rz_new)) && break
                    beta = rz_new / rz
                    if native
                        @inbounds for i in 1:n_tot
                            if inside[i]
                                p[i] = z[i] + beta * p[i]
                            end
                        end
                    else
                        _pcg_update_p_kernel!(get_backend(u))(p, z, inside, beta; ndrange = n_tot)
                    end
                    rz = rz_new
                end
            end
        end
    end

    # 3. Scatter interior solution back to DG array and save warm start
    _scatter_cg_to_dg!(Ec, u, u_prev_c, c, nd)
    return nothing
end

function _solve_insulating_with_cache!(
        Ex, Ey, Ez, c::InsulatingObstacleCache{ND, P, FTF}, rtol_val::FTF, maxiter::Int, nd::Val{ND}
    ) where {ND, P, FTF}
    c.n_inside == 0 && return nothing
    _solve_insulating_component!(Ex, c.u_prev[1], c, rtol_val, maxiter, nd)
    _solve_insulating_component!(Ey, c.u_prev[2], c, rtol_val, maxiter, nd)
    _solve_insulating_component!(Ez, c.u_prev[3], c, rtol_val, maxiter, nd)
    return nothing
end

@inline function _cpu_cache_type(
        ::Type{FTF}, ::Type{Obs}, ::Type{FT}, ::Val{P}, ::Val{ND}
    ) where {FTF, Obs, FT, P, ND}
    return InsulatingObstacleCache{
        ND, P, FTF, FT, Obs, SMatrix{P, P, FTF, P * P},
        Array{Bool, ND}, Array{FTF, ND}, Vector{FTF},
    }
end

function _apply_insulating_fields_nd!(
        Ex::AbstractArray{FTF},
        Ey::AbstractArray{FTF},
        Ez::AbstractArray{FTF},
        obs::AbstractObstacle,
        lo::NTuple{3, FT},
        h::NTuple{3, FT},
        ncells::NTuple{3, Int},
        basis::GLLBasis{P},
        work::Union{Nothing, StepWorkspace},
        rtol::Union{Nothing, Real},
        maxiter::Int,
        nd::Val{ND}
    ) where {ND, P, FTF, FT}
    size(Ex, 1) == P || throw(DimensionMismatch("field GLL size $(size(Ex, 1)) does not match basis P = $P"))
    rtol_val = rtol === nothing ? (FTF === Float32 ? FTF(1.0e-5) : FTF(1.0e-11)) : FTF(rtol)
    if work !== nothing && Ex isa Array
        C = _cpu_cache_type(FTF, typeof(obs), FT, Val(P), nd)
        raw = work.obstacle_laplace
        if raw isa C && raw.obs == obs && raw.lo == lo && raw.h == h && raw.ncells == ncells
            return _solve_insulating_with_cache!(Ex, Ey, Ez, raw, rtol_val, maxiter, nd)
        end
    end
    c = _get_insulating_cache(Ex, obs, lo, h, ncells, basis, work, nd)
    _solve_insulating_with_cache!(Ex, Ey, Ez, c, rtol_val, maxiter, nd)
    return nothing
end

# ==============================================================================
# Cached spatial exterior / cut-cell mask for mask-aware positivity limiters
# ==============================================================================

struct ObstacleSpatialMask{ND, P, FT, Obs, MaskArr, TypeArr}
    obs::Obs
    lo::NTuple{3, FT}
    h::NTuple{3, FT}
    ncells::NTuple{3, Int}
    ext_mask::MaskArr
    cell_type::TypeArr
end

@inline function _cpu_mask_type(::Type{Obs}, ::Type{FT}, ::Val{P}, ::Val{ND}) where {Obs, FT, P, ND}
    return ObstacleSpatialMask{ND, P, FT, Obs, Array{Bool, 2 * ND}, Array{Int8, ND}}
end

function _mask_matches(
        m::ObstacleSpatialMask{ND, P, FT},
        obs, lo::NTuple{3, FT}, h::NTuple{3, FT}, ncells::NTuple{3, Int},
        ::GLLBasis{P}, ::Val{ND}, arr_proto
    ) where {ND, P, FT}
    return m.obs == obs && m.lo == lo && m.h == h && m.ncells == ncells &&
        typeof(get_backend(m.ext_mask)) == typeof(get_backend(arr_proto))
end
_mask_matches(::Any, obs, lo, h, ncells, basis, nd, arr_proto) = false

function _build_obstacle_spatial_mask(
        arr_proto::AbstractArray,
        obs::AbstractObstacle{FTO},
        lo::NTuple{3, FT},
        h::NTuple{3, FT},
        ncells::NTuple{3, Int},
        basis::GLLBasis{P},
        ::Val{ND}
    ) where {ND, P, FTO, FT}
    backend = get_backend(arr_proto)
    ξ = basis.ξ
    Nx, Ny, Nz = ncells
    if ND == 2
        ext_h = Array{Bool, 4}(undef, P, P, Nx, Ny)
        ct_h = Array{Int8, 2}(undef, Nx, Ny)
        @inbounds for iy in 1:Ny
            yc = lo[2] + (iy - 1) * h[2]
            for ix in 1:Nx
                xc = lo[1] + (ix - 1) * h[1]
                n_ext = 0
                for ay in 1:P
                    y = yc + FT(0.5) * (ξ[ay] + one(FT)) * h[2]
                    for ax in 1:P
                        x = xc + FT(0.5) * (ξ[ax] + one(FT)) * h[1]
                        is_ext = !is_inside_obstacle(obs, x, y, zero(FT))
                        ext_h[ax, ay, ix, iy] = is_ext
                        n_ext += is_ext ? 1 : 0
                    end
                end
                ct_h[ix, iy] = n_ext == 0 ? Int8(0) : (n_ext == P * P ? Int8(2) : Int8(1))
            end
        end
    else
        ext_h = Array{Bool, 6}(undef, P, P, P, Nx, Ny, Nz)
        ct_h = Array{Int8, 3}(undef, Nx, Ny, Nz)
        @inbounds for iz in 1:Nz
            zc = lo[3] + (iz - 1) * h[3]
            for iy in 1:Ny
                yc = lo[2] + (iy - 1) * h[2]
                for ix in 1:Nx
                    xc = lo[1] + (ix - 1) * h[1]
                    n_ext = 0
                    for az in 1:P
                        z = zc + FT(0.5) * (ξ[az] + one(FT)) * h[3]
                        for ay in 1:P
                            y = yc + FT(0.5) * (ξ[ay] + one(FT)) * h[2]
                            for ax in 1:P
                                x = xc + FT(0.5) * (ξ[ax] + one(FT)) * h[1]
                                is_ext = !is_inside_obstacle(obs, x, y, z)
                                ext_h[ax, ay, az, ix, iy, iz] = is_ext
                                n_ext += is_ext ? 1 : 0
                            end
                        end
                    end
                    ct_h[ix, iy, iz] = n_ext == 0 ? Int8(0) : (n_ext == P * P * P ? Int8(2) : Int8(1))
                end
            end
        end
    end

    if backend isa CPU
        return ObstacleSpatialMask{ND, P, FT, typeof(obs), typeof(ext_h), typeof(ct_h)}(
            obs, lo, h, ncells, ext_h, ct_h
        )
    end
    ext_d = KernelAbstractions.allocate(backend, Bool, size(ext_h)...)
    copyto!(ext_d, ext_h)
    ct_d = KernelAbstractions.allocate(backend, Int8, size(ct_h)...)
    copyto!(ct_d, ct_h)
    return ObstacleSpatialMask{ND, P, FT, typeof(obs), typeof(ext_d), typeof(ct_d)}(
        obs, lo, h, ncells, ext_d, ct_d
    )
end

function _get_obstacle_spatial_mask(
        fields::HybridFields2D, obs::AbstractObstacle, grid::PhaseGrid2D3V{FT},
        basis::GLLBasis{P}, work::Union{Nothing, StepWorkspace}
    ) where {P, FT}
    lo = (grid.xmin, grid.ymin, zero(FT))
    h = (grid.dx, grid.dy, one(FT))
    ncells = (size(fields.Bx, 3), size(fields.Bx, 4), 1)
    proto = fields.Bx
    if work !== nothing
        if proto isa Array
            M = _cpu_mask_type(typeof(obs), FT, Val(P), Val(2))
            raw = work.obstacle_mask
            if raw isa M && raw.obs == obs && raw.lo == lo && raw.h == h && raw.ncells == ncells
                return raw
            end
        else
            raw = work.obstacle_mask
            if _mask_matches(raw, obs, lo, h, ncells, basis, Val(2), proto)
                return raw
            end
        end
        m_new = _build_obstacle_spatial_mask(proto, obs, lo, h, ncells, basis, Val(2))
        work.obstacle_mask = m_new
        return m_new
    end
    return _build_obstacle_spatial_mask(proto, obs, lo, h, ncells, basis, Val(2))
end

function _get_obstacle_spatial_mask(
        fields::HybridFields3D, obs::AbstractObstacle, grid::PhaseGrid3D3V{FT},
        basis::GLLBasis{P}, work::Union{Nothing, StepWorkspace}
    ) where {P, FT}
    lo = (grid.xmin, grid.ymin, grid.zmin)
    h = (grid.dx, grid.dy, grid.dz)
    ncells = (size(fields.Bx, 4), size(fields.Bx, 5), size(fields.Bx, 6))
    proto = fields.Bx
    if work !== nothing
        if proto isa Array
            M = _cpu_mask_type(typeof(obs), FT, Val(P), Val(3))
            raw = work.obstacle_mask
            if raw isa M && raw.obs == obs && raw.lo == lo && raw.h == h && raw.ncells == ncells
                return raw
            end
        else
            raw = work.obstacle_mask
            if _mask_matches(raw, obs, lo, h, ncells, basis, Val(3), proto)
                return raw
            end
        end
        m_new = _build_obstacle_spatial_mask(proto, obs, lo, h, ncells, basis, Val(3))
        work.obstacle_mask = m_new
        return m_new
    end
    return _build_obstacle_spatial_mask(proto, obs, lo, h, ncells, basis, Val(3))
end

end # module Obstacles
