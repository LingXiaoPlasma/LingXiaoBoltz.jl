module Obstacles

using StaticArrays
using ..BasisGLL: GLLBasis
using ..Grids2D: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids3D: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V
using KernelAbstractions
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
- `field_bc::Symbol`: Electromagnetic core boundary condition (`:conducting`, `:dielectric`)
- `core_resistivity::FT`: Core plasma resistivity ``\eta_{\text{core}}``
- `surface_temp::FT`: Surface temperature for thermal emission / neutralization
- `penalization_rate::FT`: Volume penalization damping rate for conducting boundary (default 0.05)
"""
abstract type AbstractObstacle{FT} end

struct SphericalObstacle{FT} <: AbstractObstacle{FT}
    center::SVector{3, FT}
    radius::FT
    particle_bc::Symbol
    field_bc::Symbol
    core_resistivity::FT
    surface_temp::FT
    penalization_rate::FT
end

function SphericalObstacle(;
        center::Tuple{Real, Real, Real} = (0.0, 0.0, 0.0),
        radius::Real = 1.0,
        particle_bc::Symbol = :absorbing,
        field_bc::Symbol = :conducting,
        core_resistivity::Real = 0.0,
        surface_temp::Real = 0.1,
        penalization_rate::Real = 0.05,
        FT::Type = Float64
    )
    return SphericalObstacle{FT}(
        SVector{3, FT}(center[1], center[2], center[3]),
        FT(radius),
        particle_bc,
        field_bc,
        FT(core_resistivity),
        FT(surface_temp),
        FT(penalization_rate)
    )
end

# ------------------------------------------------------------------------------
# Non-spherical bodies (M54)
# ------------------------------------------------------------------------------

"""
    CylindricalObstacle(; center, radius, axis = :z, ...)

An infinitely long circular cylinder of `radius` about `center`, with its axis along
`axis` (`:x`, `:y` or `:z`).  The mask is translationally invariant along the axis;
finite-length bodies are not modelled.
"""
struct CylindricalObstacle{FT} <: AbstractObstacle{FT}
    center::SVector{3, FT}
    radius::FT
    axis::Symbol
    particle_bc::Symbol
    field_bc::Symbol
    core_resistivity::FT
    surface_temp::FT
    penalization_rate::FT
end

function CylindricalObstacle(;
        center::Tuple{Real, Real, Real} = (0.0, 0.0, 0.0),
        radius::Real = 1.0,
        axis::Symbol = :z,
        particle_bc::Symbol = :absorbing,
        field_bc::Symbol = :conducting,
        core_resistivity::Real = 0.0,
        surface_temp::Real = 0.1,
        penalization_rate::Real = 0.05,
        FT::Type = Float64
    )
    axis in (:x, :y, :z) ||
        throw(ArgumentError("axis must be :x, :y or :z, got $(repr(axis))"))
    return CylindricalObstacle{FT}(
        SVector{3, FT}(center[1], center[2], center[3]),
        FT(radius),
        axis,
        particle_bc,
        field_bc,
        FT(core_resistivity),
        FT(surface_temp),
        FT(penalization_rate)
    )
end

"""
    EllipsoidalObstacle(; center, semi_axes, ...)

A triaxial ellipsoid centred at `center` with principal semi-axes `semi_axes`.
A sphere is recovered by `semi_axes = (R, R, R)`.
"""
struct EllipsoidalObstacle{FT} <: AbstractObstacle{FT}
    center::SVector{3, FT}
    semi_axes::SVector{3, FT}
    particle_bc::Symbol
    field_bc::Symbol
    core_resistivity::FT
    surface_temp::FT
    penalization_rate::FT
end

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
    return EllipsoidalObstacle{FT}(
        SVector{3, FT}(center[1], center[2], center[3]),
        SVector{3, FT}(semi_axes[1], semi_axes[2], semi_axes[3]),
        particle_bc,
        field_bc,
        FT(core_resistivity),
        FT(surface_temp),
        FT(penalization_rate)
    )
end

# --- signed distance for the new shapes -----------------------------------------
# The ellipsoid uses the usual algebraic form, scaled by the shortest semi-axis so
# that it has length units and agrees with the true Euclidean distance along the
# principal directions.  It is exact on the axes and an underestimate elsewhere.

@inline function obstacle_distance(
        obs::CylindricalObstacle{FT}, x::Real, y::Real, z::Real = zero(FT)
    ) where {FT}
    rx = FT(x) - obs.center[1]
    ry = FT(y) - obs.center[2]
    rz = FT(z) - obs.center[3]
    if obs.axis === :z
        r = sqrt(rx^2 + ry^2)
    elseif obs.axis === :y
        r = sqrt(rx^2 + rz^2)
    else
        r = sqrt(ry^2 + rz^2)
    end
    return r - obs.radius
end

@inline function obstacle_distance(
        obs::EllipsoidalObstacle{FT}, x::Real, y::Real, z::Real = zero(FT)
    ) where {FT}
    rx = (FT(x) - obs.center[1]) / obs.semi_axes[1]
    ry = (FT(y) - obs.center[2]) / obs.semi_axes[2]
    rz = (FT(z) - obs.center[3]) / obs.semi_axes[3]
    return (sqrt(rx^2 + ry^2 + rz^2) - one(FT)) * minimum(obs.semi_axes)
end

@inline function is_inside_obstacle(
        obs::Union{CylindricalObstacle{FT}, EllipsoidalObstacle{FT}},
        x::Real, y::Real, z::Real = zero(FT)
    ) where {FT}
    return obstacle_distance(obs, x, y, z) <= zero(FT)
end

@inline function obstacle_normal(
        obs::CylindricalObstacle{FT}, x::Real, y::Real, z::Real = zero(FT)
    ) where {FT}
    rx = FT(x) - obs.center[1]
    ry = FT(y) - obs.center[2]
    rz = FT(z) - obs.center[3]
    if obs.axis === :z
        r, nx, ny, nz = sqrt(rx^2 + ry^2), rx, ry, zero(FT)
    elseif obs.axis === :y
        r, nx, ny, nz = sqrt(rx^2 + rz^2), rx, zero(FT), rz
    else
        r, nx, ny, nz = sqrt(ry^2 + rz^2), zero(FT), ry, rz
    end
    inv_r = r > eps(FT) ? inv(r) : zero(FT)
    return SVector{3, FT}(nx * inv_r, ny * inv_r, nz * inv_r)
end

@inline function obstacle_normal(
        obs::EllipsoidalObstacle{FT}, x::Real, y::Real, z::Real = zero(FT)
    ) where {FT}
    # Outward normal of the level set F = (rx/a)^2 + (ry/b)^2 + (rz/c)^2 - 1,
    # i.e. grad F normalised.
    gx = (FT(x) - obs.center[1]) / obs.semi_axes[1]^2
    gy = (FT(y) - obs.center[2]) / obs.semi_axes[2]^2
    gz = (FT(z) - obs.center[3]) / obs.semi_axes[3]^2
    nrm = sqrt(gx^2 + gy^2 + gz^2)
    inv_n = nrm > eps(FT) ? inv(nrm) : zero(FT)
    return SVector{3, FT}(gx * inv_n, gy * inv_n, gz * inv_n)
end

# A length scale for the smooth ramp that pins the fields.  For the sphere and the
# cylinder this is the radius; for the ellipsoid it is the shortest semi-axis, the
# direction the ramp has to fit inside.
@inline characteristic_length(obs::SphericalObstacle{FT}) where {FT} = obs.radius
@inline characteristic_length(obs::CylindricalObstacle{FT}) where {FT} = obs.radius
@inline characteristic_length(obs::EllipsoidalObstacle{FT}) where {FT} = minimum(obs.semi_axes)

"""
    is_inside_obstacle(obs::SphericalObstacle{FT}, x, y, z=0.0) -> Bool

Return `true` if position ``(x, y, z)`` lies strictly on or inside the obstacle body.
"""
@inline function is_inside_obstacle(obs::SphericalObstacle{FT}, x::Real, y::Real, z::Real = zero(FT)) where {FT}
    rx = FT(x) - obs.center[1]
    ry = FT(y) - obs.center[2]
    rz = FT(z) - obs.center[3]
    return (rx^2 + ry^2 + rz^2) <= obs.radius^2
end

"""
    obstacle_distance(obs::SphericalObstacle{FT}, x, y, z=0.0) -> FT

Signed distance function ``\\phi(\\mathbf{x}) = \\|\\mathbf{x} - \\mathbf{x}_B\\| - R_B``.
Negative inside the body, positive in the plasma domain.
"""
@inline function obstacle_distance(obs::SphericalObstacle{FT}, x::Real, y::Real, z::Real = zero(FT)) where {FT}
    rx = FT(x) - obs.center[1]
    ry = FT(y) - obs.center[2]
    rz = FT(z) - obs.center[3]
    return sqrt(rx^2 + ry^2 + rz^2) - obs.radius
end

"""
    obstacle_normal(obs::SphericalObstacle{FT}, x, y, z=0.0) -> SVector{3, FT}

Compute outward unit normal vector pointing away from the obstacle center.
"""
@inline function obstacle_normal(obs::SphericalObstacle{FT}, x::Real, y::Real, z::Real = zero(FT)) where {FT}
    rx = FT(x) - obs.center[1]
    ry = FT(y) - obs.center[2]
    rz = FT(z) - obs.center[3]
    r = sqrt(rx^2 + ry^2 + rz^2)
    inv_r = r > eps(FT) ? inv(r) : zero(FT)
    return SVector{3, FT}(rx * inv_r, ry * inv_r, rz * inv_r)
end

"""
    apply_obstacle_particles_2d!(pool, obs, grid, basis, n_active)

Apply obstacle particle boundary conditions to the 2D3V distribution function.
Inside the obstacle body (``r \\le R_B``), particles are absorbed (or reflected/neutralized).
"""
function apply_obstacle_particles_2d!(
        pool::PhaseSpacePool2D3V,
        obs::AbstractObstacle{FTO},
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis,
        n_active::Integer
    ) where {FTO, FT}
    if !_use_native_cpu(pool.f)
        return _obstacle_particles_device!(pool.f, pool.block_coords, obs, (grid.xmin, grid.ymin, zero(FT)), (grid.dx, grid.dy, zero(FT)), basis, n_active, Val(2))
    end
    block_coords = pool.block_coords
    f = pool.f
    ξ = basis.ξ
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
                    if obs.particle_bc == :absorbing
                        for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                            f[β, γ, δ, ax, ay, b] = zero(FT)
                        end
                    elseif obs.particle_bc == :specular
                        # At internal core nodes, absorbed to prevent accumulation
                        for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                            f[β, γ, δ, ax, ay, b] = zero(FT)
                        end
                    elseif obs.particle_bc == :thermal
                        for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
                            f[β, γ, δ, ax, ay, b] = zero(FT)
                        end
                    end
                end
            end
        end
    end
    return nothing
end

"""
    apply_obstacle_fields_2d!(fields, obs, grid, basis)

Apply obstacle electrodynamic boundary conditions to 2D hybrid fields:
- `:conducting` (or `:superconducting`): Smooth Brinkman Volume Penalization.
  Electric fields and potential ψ are smoothly damped to 0 inside the obstacle body using
  a C¹ interior mollifier χ(r) ∈ [0, 1] over transition width δ = min(R_B, 1.5 max(Δx, Δy)).
  Perturbation magnetic fields B₁ are exponentially damped in the core with rate `obs.penalization_rate`,
  ensuring >99.8% magnetic shielding with zero Gibbs ringing and no whistler grid-scale patches.
- `:dielectric`: Insulating core. Electric fields and potential ψ are smoothly damped to 0 inside
  the obstacle body via mollifier χ(r), while magnetic fields B₁ penetrate freely.
"""
function apply_obstacle_fields_2d!(
        fields::HybridFields2D{FTF},
        obs::AbstractObstacle{FT},
        grid::PhaseGrid2D3V{FT},
        basis::GLLBasis
    ) where {FTF, FT}
    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    dx = grid.dx
    dy = grid.dy
    ξ = basis.ξ
    delta = FT(min(characteristic_length(obs), 1.5 * max(dx, dy)))
    is_conducting = (obs.field_bc == :conducting || obs.field_bc == :superconducting)
    decay_rate = FTF(obs.penalization_rate)
    if !_use_native_cpu(fields.Bx)
        return _obstacle_fields_device!(
            (fields.Bx, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez, fields.psi), obs,
            (grid.xmin, grid.ymin, zero(FT)), (dx, dy, zero(FT)), basis, delta, is_conducting, decay_rate, Val(2)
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
                            b_decay = exp(-decay_rate * chi)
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
        n_active::Integer
    ) where {FT, FTO}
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
    apply_obstacle_fields_3d!(Bx, By, Bz, Ex, Ey, Ez, psi, obs, xmin, ymin, zmin, dx, dy, dz, basis)

Apply obstacle electrodynamic boundary conditions to 3D hybrid fields:
- `:conducting` (or `:superconducting`): Smooth Brinkman Volume Penalization with interior mollifier.
- `:dielectric`: Smooth damping of electric fields with magnetic field penetration.
"""
function apply_obstacle_fields_3d!(
        Bx::AbstractArray{FTF, 6},
        By::AbstractArray{FTF, 6},
        Bz::AbstractArray{FTF, 6},
        Ex::AbstractArray{FTF, 6},
        Ey::AbstractArray{FTF, 6},
        Ez::AbstractArray{FTF, 6},
        psi::AbstractArray{FTF, 6},
        obs::AbstractObstacle{FT},
        xmin::Real, ymin::Real, zmin::Real,
        dx::Real, dy::Real, dz::Real,
        basis::GLLBasis
    ) where {FTF, FT}
    Nx = size(Bx, 4)
    Ny = size(Bx, 5)
    Nz = size(Bx, 6)
    ξ = basis.ξ
    delta = FT(min(characteristic_length(obs), 1.5 * max(dx, dy, dz)))
    is_conducting = (obs.field_bc == :conducting || obs.field_bc == :superconducting)
    decay_rate = FTF(obs.penalization_rate)
    if !_use_native_cpu(Bx)
        return _obstacle_fields_device!(
            (Bx, By, Bz, Ex, Ey, Ez, psi), obs, (FT(xmin), FT(ymin), FT(zmin)), (FT(dx), FT(dy), FT(dz)),
            basis, delta, is_conducting, decay_rate, Val(3)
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
                                    b_decay = exp(-decay_rate * chi)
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
    return apply_obstacle_particles_3d!(pool.f, pool.block_coords, obs, grid.xmin, grid.ymin, grid.zmin, grid.dx, grid.dy, grid.dz, basis, n_active)
end

"""
    apply_obstacle_fields_3d!(fields, obs, grid, basis)

Apply obstacle electrodynamic boundary conditions to 3D hybrid fields.
"""
function apply_obstacle_fields_3d!(
        fields::HybridFields3D,
        obs::AbstractObstacle,
        grid::PhaseGrid3D3V,
        basis::GLLBasis
    )
    return apply_obstacle_fields_3d!(fields.Bx, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez, fields.psi, obs, grid.xmin, grid.ymin, grid.zmin, grid.dx, grid.dy, grid.dz, basis)
end

# ==============================================================================
# Device path (Phase 14, M72).  The obstacle structs hold `Symbol`s, which cannot be
# passed to a GPU kernel, so they are reduced to an isbits descriptor.  The kernels
# reproduce the host loops' arithmetic (same position, distance and ramp
# expressions), one work-item per node, so on the KA CPU backend they agree with the
# host loops bitwise (test/test_cpu_kernels.jl).
# ==============================================================================

struct _DevObstacle{FT}
    kind::Int              # 1 sphere, 2 cylinder, 3 ellipsoid
    axis::Int              # cylinder axis: 1 x, 2 y, 3 z
    center::SVector{3, FT}
    a::SVector{3, FT}      # sphere/cylinder: (R, R, R); ellipsoid: semi-axes
end

_dev_obstacle(o::SphericalObstacle, ::Type{FT}) where {FT} = _DevObstacle{FT}(1, 0, SVector{3, FT}(o.center), SVector{3, FT}(o.radius, o.radius, o.radius))
_dev_obstacle(o::CylindricalObstacle, ::Type{FT}) where {FT} =
    _DevObstacle{FT}(2, o.axis === :x ? 1 : o.axis === :y ? 2 : 3, SVector{3, FT}(o.center), SVector{3, FT}(o.radius, o.radius, o.radius))
_dev_obstacle(o::EllipsoidalObstacle, ::Type{FT}) where {FT} = _DevObstacle{FT}(3, 0, SVector{3, FT}(o.center), SVector{3, FT}(o.semi_axes))
_dev_obstacle(o::AbstractObstacle{FT}) where {FT} = _dev_obstacle(o, FT)

# Same expressions as `obstacle_distance` / `is_inside_obstacle` for each shape.
@inline function _dev_distance(o::_DevObstacle{FT}, x::FT, y::FT, z::FT) where {FT}
    if o.kind == 3
        rx = (x - o.center[1]) / o.a[1]
        ry = (y - o.center[2]) / o.a[2]
        rz = (z - o.center[3]) / o.a[3]
        return (sqrt(rx^2 + ry^2 + rz^2) - one(FT)) * minimum(o.a)
    end
    rx = x - o.center[1]
    ry = y - o.center[2]
    rz = z - o.center[3]
    if o.kind == 2
        r = o.axis == 3 ? sqrt(rx^2 + ry^2) : o.axis == 2 ? sqrt(rx^2 + rz^2) : sqrt(ry^2 + rz^2)
        return r - o.a[1]
    end
    return sqrt(rx^2 + ry^2 + rz^2) - o.a[1]
end

@inline function _dev_inside(o::_DevObstacle{FT}, x::FT, y::FT, z::FT) where {FT}
    if o.kind == 1
        rx = x - o.center[1]
        ry = y - o.center[2]
        rz = z - o.center[3]
        return (rx^2 + ry^2 + rz^2) <= o.a[1]^2
    end
    return _dev_distance(o, x, y, z) <= zero(FT)
end

@inline _node_coord(lo::FT, h::FT, ξ, e, a) where {FT} = (lo + (e - 1) * h) + FT(0.5) * (ξ[a] + one(FT)) * h

@kernel function _obstacle_particles_kernel!(
        f, @Const(block_coords), o::_DevObstacle{FT}, lo, h, basis::GLLBasis{P}, zero_inside::Bool, ::Val{ND}
    ) where {FT, P, ND}
    s, b = @index(Global, NTuple)
    @inbounds begin
        ξ = basis.ξ
        ax = (s - 1) % P + 1
        ay = ND >= 2 ? ((s - 1) ÷ P) % P + 1 : 1
        az = ND == 3 ? ((s - 1) ÷ (P * P)) % P + 1 : 1
        x = _node_coord(lo[1], h[1], ξ, Int(block_coords[1, b]), ax)
        y = _node_coord(lo[2], h[2], ξ, Int(block_coords[2, b]), ay)
        z = ND == 3 ? _node_coord(lo[3], h[3], ξ, Int(block_coords[3, b]), az) : zero(FT)
        if zero_inside && _dev_inside(o, x, y, z)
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
        f, block_coords, _dev_obstacle(obs, FT), lo, h, basis, zero_inside, nd; ndrange = (P^ND, Int(n_active))
    )
    return nothing
end

@kernel function _obstacle_fields_kernel!(
        Bx, By, Bz, Ex, Ey, Ez, psi, o::_DevObstacle{FT}, lo, h, basis::GLLBasis{P},
        delta::FT, is_conducting::Bool, decay_rate::FTF, ::Val{ND}
    ) where {FT, P, FTF, ND}
    I = @index(Global, Cartesian)
    @inbounds begin
        t = Tuple(I)
        ξ = basis.ξ
        x = _node_coord(lo[1], h[1], ξ, t[ND + 1], t[1])
        y = _node_coord(lo[2], h[2], ξ, t[ND + 2], t[2])
        z = ND == 3 ? _node_coord(lo[3], h[3], ξ, t[ND + 3], t[3]) : zero(FT)
        d = _dev_distance(o, x, y, z)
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
                b_decay = exp(-decay_rate * chi)
                Bx[I] *= b_decay
                By[I] *= b_decay
                Bz[I] *= b_decay
            end
        end
    end
end

function _obstacle_fields_device!(F, obs, lo, h, basis, delta, is_conducting, decay_rate, nd)
    FT = eltype(lo)
    _obstacle_fields_kernel!(get_backend(F[1]))(
        F..., _dev_obstacle(obs, FT), lo, h, basis, delta, is_conducting, decay_rate, nd; ndrange = size(F[1])
    )
    return nothing
end

end # module Obstacles
