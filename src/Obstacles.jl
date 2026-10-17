module Obstacles

using StaticArrays
using ..BasisGLL: GLLBasis4
using ..Grids2D: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V
using ..Grids3D: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V

export SphericalObstacle,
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
- `field_bc::Symbol`: Electromagnetic core boundary condition (`:superconducting`, `:dielectric`, `:resistive`)
- `core_resistivity::FT`: Core plasma resistivity ``\\eta_{\\text{core}}``
- `surface_temp::FT`: Surface temperature for thermal emission / neutralization
"""
struct SphericalObstacle{FT}
    center::SVector{3, FT}
    radius::FT
    particle_bc::Symbol
    field_bc::Symbol
    core_resistivity::FT
    surface_temp::FT
end

function SphericalObstacle(;
    center::Tuple{Real, Real, Real} = (0.0, 0.0, 0.0),
    radius::Real = 1.0,
    particle_bc::Symbol = :absorbing,
    field_bc::Symbol = :superconducting,
    core_resistivity::Real = 0.0,
    surface_temp::Real = 0.1,
    FT::Type = Float64
)
    return SphericalObstacle{FT}(
        SVector{3, FT}(center[1], center[2], center[3]),
        FT(radius),
        particle_bc,
        field_bc,
        FT(core_resistivity),
        FT(surface_temp)
    )
end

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
    obs::SphericalObstacle{FT},
    grid::PhaseGrid2D3V{FT},
    basis::GLLBasis4{FT},
    n_active::Integer
) where {FT}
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

        for ay in 1:4
            y = y_cell + FT(0.5) * (ξ[ay] + one(FT)) * dy
            for ax in 1:4
                x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * dx

                if is_inside_obstacle(obs, x, y, zero(FT))
                    if obs.particle_bc == :absorbing
                        for δ in 1:4, γ in 1:4, β in 1:4
                            f[β, γ, δ, ax, ay, b] = zero(FT)
                        end
                    elseif obs.particle_bc == :specular
                        # At internal core nodes, absorbed to prevent accumulation
                        for δ in 1:4, γ in 1:4, β in 1:4
                            f[β, γ, δ, ax, ay, b] = zero(FT)
                        end
                    elseif obs.particle_bc == :thermal
                        for δ in 1:4, γ in 1:4, β in 1:4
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
- `:superconducting`: Inside core ``r \\le R_B``, ``\\mathbf{E} = 0``, ``\\mathbf{B}_1 = 0``, ``\\psi = 0``.
- `:dielectric`: Inside insulating core, ``\\mathbf{E} = 0``, ``\\psi = 0``, while ``\\mathbf{B}_1`` penetrates freely.
"""
function apply_obstacle_fields_2d!(
    fields::HybridFields2D{FTF},
    obs::SphericalObstacle{FT},
    grid::PhaseGrid2D3V{FT},
    basis::GLLBasis4{FT}
) where {FTF, FT}
    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    dx = grid.dx
    dy = grid.dy
    ξ = basis.ξ

    for iy in 1:Ny
        y_cell = grid.ymin + (iy - 1) * dy
        for ix in 1:Nx
            x_cell = grid.xmin + (ix - 1) * dx
            for ay in 1:4
                y = y_cell + FT(0.5) * (ξ[ay] + one(FT)) * dy
                for ax in 1:4
                    x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * dx

                    if is_inside_obstacle(obs, x, y, zero(FT))
                        fields.Ex[ax, ay, ix, iy] = zero(FTF)
                        fields.Ey[ax, ay, ix, iy] = zero(FTF)
                        fields.Ez[ax, ay, ix, iy] = zero(FTF)
                        fields.psi[ax, ay, ix, iy] = zero(FTF)

                        if obs.field_bc == :superconducting
                            fields.Bx[ax, ay, ix, iy] = zero(FTF)
                            fields.By[ax, ay, ix, iy] = zero(FTF)
                            fields.Bz[ax, ay, ix, iy] = zero(FTF)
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
    obs::SphericalObstacle{FT},
    xmin::Real, ymin::Real, zmin::Real,
    dx::Real, dy::Real, dz::Real,
    basis::GLLBasis4{FT},
    n_active::Integer
) where {FT}
    ξ = basis.ξ

    for b in 1:n_active
        ix = Int(block_coords[1, b])
        iy = Int(block_coords[2, b])
        iz = Int(block_coords[3, b])

        x_cell = FT(xmin) + (ix - 1) * FT(dx)
        y_cell = FT(ymin) + (iy - 1) * FT(dy)
        z_cell = FT(zmin) + (iz - 1) * FT(dz)

        for az in 1:4
            z = z_cell + FT(0.5) * (ξ[az] + one(FT)) * FT(dz)
            for ay in 1:4
                y = y_cell + FT(0.5) * (ξ[ay] + one(FT)) * FT(dy)
                for ax in 1:4
                    x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * FT(dx)

                    if is_inside_obstacle(obs, x, y, z)
                        for vz_idx in 1:4, vy_idx in 1:4, vx_idx in 1:4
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

Apply obstacle electrodynamic boundary conditions to 3D hybrid fields.
"""
function apply_obstacle_fields_3d!(
    Bx::AbstractArray{FTF, 6},
    By::AbstractArray{FTF, 6},
    Bz::AbstractArray{FTF, 6},
    Ex::AbstractArray{FTF, 6},
    Ey::AbstractArray{FTF, 6},
    Ez::AbstractArray{FTF, 6},
    psi::AbstractArray{FTF, 6},
    obs::SphericalObstacle{FT},
    xmin::Real, ymin::Real, zmin::Real,
    dx::Real, dy::Real, dz::Real,
    basis::GLLBasis4{FT}
) where {FTF, FT}
    Nx = size(Bx, 4)
    Ny = size(Bx, 5)
    Nz = size(Bx, 6)
    ξ = basis.ξ

    for iz in 1:Nz
        z_cell = FT(zmin) + (iz - 1) * FT(dz)
        for iy in 1:Ny
            y_cell = FT(ymin) + (iy - 1) * FT(dy)
            for ix in 1:Nx
                x_cell = FT(xmin) + (ix - 1) * FT(dx)
                for az in 1:4
                    z = z_cell + FT(0.5) * (ξ[az] + one(FT)) * FT(dz)
                    for ay in 1:4
                        y = y_cell + FT(0.5) * (ξ[ay] + one(FT)) * FT(dy)
                        for ax in 1:4
                            x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * FT(dx)

                            if is_inside_obstacle(obs, x, y, z)
                                Ex[ax, ay, az, ix, iy, iz] = zero(FTF)
                                Ey[ax, ay, az, ix, iy, iz] = zero(FTF)
                                Ez[ax, ay, az, ix, iy, iz] = zero(FTF)
                                psi[ax, ay, az, ix, iy, iz] = zero(FTF)

                                if obs.field_bc == :superconducting
                                    Bx[ax, ay, az, ix, iy, iz] = zero(FTF)
                                    By[ax, ay, az, ix, iy, iz] = zero(FTF)
                                    Bz[ax, ay, az, ix, iy, iz] = zero(FTF)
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
    obs::SphericalObstacle,
    grid::PhaseGrid3D3V,
    basis::GLLBasis4,
    n_active::Integer = size(pool.block_coords, 2)
)
    apply_obstacle_particles_3d!(pool.f, pool.block_coords, obs, grid.xmin, grid.ymin, grid.zmin, grid.dx, grid.dy, grid.dz, basis, n_active)
end

"""
    apply_obstacle_fields_3d!(fields, obs, grid, basis)

Apply obstacle electrodynamic boundary conditions to 3D hybrid fields.
"""
function apply_obstacle_fields_3d!(
    fields::HybridFields3D,
    obs::SphericalObstacle,
    grid::PhaseGrid3D3V,
    basis::GLLBasis4
)
    apply_obstacle_fields_3d!(fields.Bx, fields.By, fields.Bz, fields.Ex, fields.Ey, fields.Ez, fields.psi, obs, grid.xmin, grid.ymin, grid.zmin, grid.dx, grid.dy, grid.dz, basis)
end

end # module Obstacles
