module FieldSplitting

using KernelAbstractions
using MagnetostaticsCore: AbstractMagneticField
using StaticArrays
using ..BasisGLL: GLLBasis
using ..Grids: PhaseGrid1D3V
using ..Grids: PhaseGrid2D3V

"""
    AbstractBackgroundField

Alias for `MagnetostaticsCore.AbstractMagneticField` representing static background
magnetic field models `B₀(x, y, z)`.
"""
const AbstractBackgroundField = AbstractMagneticField

"""
    UniformBackgroundField{FT<:AbstractFloat} <: AbstractBackgroundField

Spatially uniform static background magnetic field `B0::SVector{3, FT}`.
"""
struct UniformBackgroundField{FT <: AbstractFloat} <: AbstractBackgroundField
    B0::SVector{3, FT}
end

UniformBackgroundField(bx::Real, by::Real, bz::Real) =
    UniformBackgroundField{Float64}(SVector{3, Float64}(bx, by, bz))

export AbstractBackgroundField,
    UniformBackgroundField,
    DipoleField,
    LineDipole2D,
    evaluate_background_field,
    fill_background_field_1d!,
    fill_background_field_2d!,
    fill_background_field_3d!

raw"""
    DipoleField{FT} <: AbstractBackgroundField

Planetary magnetic dipole field centered at `center` with magnetic dipole moment vector `moment`:
```math
\mathbf{B}_0(\mathbf{x}) = \frac{3 (\mathbf{M} \cdot \mathbf{r}) \mathbf{r}}{r^5} - \frac{\mathbf{M}}{r^3}
```
where ``\mathbf{r} = \mathbf{x} - \mathbf{x}_D`` and ``r = \max(\|\mathbf{r}\|, R_c)`` with core regularization radius `core_radius`.
"""
struct DipoleField{FT} <: AbstractBackgroundField
    center::SVector{3, FT}
    moment::SVector{3, FT}
    core_radius::FT
end

function DipoleField(;
        center::Union{Tuple{Real, Real, Real}, AbstractVector{<:Real}} = (0.0, 0.0, 0.0),
        moment::Union{Tuple{Real, Real, Real}, AbstractVector{<:Real}} = (0.0, 0.0, -1.0),
        core_radius::Real = 1.0,
        FT::Type = Float64
    )
    return DipoleField{FT}(
        SVector{3, FT}(center[1], center[2], center[3]),
        SVector{3, FT}(moment[1], moment[2], moment[3]),
        FT(core_radius)
    )
end

raw"""
    LineDipole2D{FT} <: AbstractBackgroundField

2D in-plane line dipole with exact zero 2D divergence (∇_2D ⋅ B0 ≡ 0):
```math
B_x = - \frac{2 M (x - x_0)(y - y_0)}{r^4}, \quad B_y = \frac{M ((x - x_0)^2 - (y - y_0)^2)}{r^4}, \quad B_z = 0
```
where ``r = \max(\sqrt{(x - x_0)^2 + (y - y_0)^2}, R_c)`` with core regularization radius `core_radius`.
"""
struct LineDipole2D{FT} <: AbstractBackgroundField
    center::SVector{2, FT}
    moment::FT
    core_radius::FT
end

function LineDipole2D(;
        center::Union{Tuple{Real, Real}, AbstractVector{<:Real}} = (0.0, 0.0),
        moment::Real = 1.0,
        core_radius::Real = 0.5,
        FT::Type = Float64
    )
    return LineDipole2D{FT}(
        SVector{2, FT}(center[1], center[2]),
        FT(moment),
        FT(core_radius)
    )
end

"""
    evaluate_background_field(field::UniformBackgroundField{FT}, x, y, z=0.0) where FT

Evaluate uniform background field at point `(x, y, z)`.
"""
@inline function evaluate_background_field(field::UniformBackgroundField{FT}, x::Real, y::Real, z::Real = zero(FT)) where {FT}
    return field.B0
end

"""
    evaluate_background_field(field::DipoleField{FT}, x, y, z=0.0) where FT

Evaluate regularized dipole magnetic field at coordinate `(x, y, z)`.
"""
@inline function evaluate_background_field(field::DipoleField{FT}, x::Real, y::Real, z::Real = zero(FT)) where {FT}
    rx = FT(x) - field.center[1]
    ry = FT(y) - field.center[2]
    rz = FT(z) - field.center[3]

    r_raw = sqrt(rx^2 + ry^2 + rz^2)
    r = max(r_raw, field.core_radius)
    r3 = r^3
    r5 = r^5

    m = field.moment
    m_dot_r = m[1] * rx + m[2] * ry + m[3] * rz

    Bx = (FT(3.0) * m_dot_r * rx) / r5 - m[1] / r3
    By = (FT(3.0) * m_dot_r * ry) / r5 - m[2] / r3
    Bz = (FT(3.0) * m_dot_r * rz) / r5 - m[3] / r3

    return SVector{3, FT}(Bx, By, Bz)
end

"""
    evaluate_background_field(field::LineDipole2D{FT}, x, y, z=0.0) where FT

Evaluate 2D line dipole magnetic field at coordinate `(x, y)`.
"""
@inline function evaluate_background_field(field::LineDipole2D{FT}, x::Real, y::Real, z::Real = zero(FT)) where {FT}
    rx = FT(x) - field.center[1]
    ry = FT(y) - field.center[2]

    r = max(sqrt(rx^2 + ry^2), field.core_radius)
    r4 = r^4

    Bx = -FT(2.0) * field.moment * rx * ry / r4
    By = field.moment * (rx^2 - ry^2) / r4

    return SVector{3, FT}(Bx, By, zero(FT))
end

@inline (field::UniformBackgroundField)(x::Real, y::Real = 0.0, z::Real = 0.0) =
    evaluate_background_field(field, x, y, z)
@inline (field::DipoleField)(x::Real, y::Real = 0.0, z::Real = 0.0) =
    evaluate_background_field(field, x, y, z)
@inline (field::LineDipole2D)(x::Real, y::Real = 0.0, z::Real = 0.0) =
    evaluate_background_field(field, x, y, z)

"""
    evaluate_background_field(field::AbstractBackgroundField, x, y=0.0, z=0.0) -> SVector{3, Float64}

Evaluate any `MagnetostaticsCore.AbstractMagneticField` at `(x, y, z)`.
"""
@inline function evaluate_background_field(field::AbstractBackgroundField, x::Real, y::Real = 0.0, z::Real = 0.0)
    b = field(Float64(x), Float64(y), Float64(z))
    return SVector{3, Float64}(Float64(b[1]), Float64(b[2]), Float64(b[3]))
end

"""
    fill_background_field_1d!(B0_arr, field::AbstractBackgroundField, grid::PhaseGrid1D3V{FT}, basis::GLLBasis{P})

Populate 1D GLL nodal array of size `(P, Nx, 3)` with background magnetic field ``\\mathbf{B}_0(x)``.
"""
function fill_background_field_1d!(
        B0_arr::AbstractArray{FT, 3},
        field::AbstractBackgroundField,
        grid::PhaseGrid1D3V,
        basis::GLLBasis{P}
    ) where {FT, P}
    Nx = size(B0_arr, 2)
    dx = FT(grid.dx)
    ξ = basis.ξ

    for ix in 1:Nx
        x_cell = FT(grid.xmin) + (ix - 1) * dx
        for ax in 1:P
            x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * dx
            B0 = evaluate_background_field(field, x, zero(FT), zero(FT))
            B0_arr[ax, ix, 1] = FT(B0[1])
            B0_arr[ax, ix, 2] = FT(B0[2])
            B0_arr[ax, ix, 3] = FT(B0[3])
        end
    end
    return nothing
end

"""
    fill_background_field_2d!(B0x, B0y, B0z, field::AbstractBackgroundField, grid::PhaseGrid2D3V, basis::GLLBasis{P})

Populate 2D GLL nodal arrays of size `(P, P, Nx, Ny)` with background magnetic field ``\\mathbf{B}_0(x, y)``.
"""
function fill_background_field_2d!(
        B0x::AbstractArray{FT, 4},
        B0y::AbstractArray{FT, 4},
        B0z::AbstractArray{FT, 4},
        field::AbstractBackgroundField,
        grid::PhaseGrid2D3V,
        basis::GLLBasis{P}
    ) where {FT, P}
    Nx, Ny = size(B0x, 3), size(B0x, 4)
    dx = FT(grid.dx)
    dy = FT(grid.dy)
    ξ = basis.ξ

    for iy in 1:Ny, ix in 1:Nx
        x_cell = FT(grid.xmin) + (ix - 1) * dx
        y_cell = FT(grid.ymin) + (iy - 1) * dy
        for ay in 1:P, ax in 1:P
            x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * dx
            y = y_cell + FT(0.5) * (ξ[ay] + one(FT)) * dy
            B0 = evaluate_background_field(field, x, y, zero(FT))
            B0x[ax, ay, ix, iy] = FT(B0[1])
            B0y[ax, ay, ix, iy] = FT(B0[2])
            B0z[ax, ay, ix, iy] = FT(B0[3])
        end
    end
    return nothing
end

"""
    fill_background_field_3d!(B0x, B0y, B0z, field::AbstractBackgroundField, xmin, xmax, Nx, ymin, ymax, Ny, zmin, zmax, Nz, basis::GLLBasis{P})

Populate 3D GLL nodal arrays of size `(P, P, P, Nx, Ny, Nz)` with background magnetic field ``\\mathbf{B}_0(x, y, z)``.
"""
function fill_background_field_3d!(
        B0x::AbstractArray{FT, 6},
        B0y::AbstractArray{FT, 6},
        B0z::AbstractArray{FT, 6},
        field::AbstractBackgroundField,
        xmin::Real, xmax::Real, Nx::Integer,
        ymin::Real, ymax::Real, Ny::Integer,
        zmin::Real, zmax::Real, Nz::Integer,
        basis::GLLBasis{P}
    ) where {FT, P}
    dx = (FT(xmax) - FT(xmin)) / Nx
    dy = (FT(ymax) - FT(ymin)) / Ny
    dz = (FT(zmax) - FT(zmin)) / Nz
    ξ = basis.ξ

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        x_cell = FT(xmin) + (ix - 1) * dx
        y_cell = FT(ymin) + (iy - 1) * dy
        z_cell = FT(zmin) + (iz - 1) * dz
        for az in 1:P, ay in 1:P, ax in 1:P
            x = x_cell + FT(0.5) * (ξ[ax] + one(FT)) * dx
            y = y_cell + FT(0.5) * (ξ[ay] + one(FT)) * dy
            z = z_cell + FT(0.5) * (ξ[az] + one(FT)) * dz
            B0 = evaluate_background_field(field, x, y, z)
            B0x[ax, ay, az, ix, iy, iz] = B0[1]
            B0y[ax, ay, az, ix, iy, iz] = B0[2]
            B0z[ax, ay, az, ix, iy, iz] = B0[3]
        end
    end
    return nothing
end

end # module FieldSplitting
