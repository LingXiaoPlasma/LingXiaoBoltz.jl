"""
    ElectronClosure

Optional double-adiabatic (Chew–Goldberger–Low, CGL) electron pressure closure.

The default hybrid model closes Ohm's law with an isothermal scalar pressure
``P_e = n T_e``.  When the grid is allocated with `electron_model = :cgl`, the anisotropic
pressures ``P_{e\\parallel}`` and ``P_{e\\perp}`` are stored in the field container and

```math
\\frac{D}{Dt}\\left(\\frac{P_{e\\parallel} B^2}{n^3}\\right) = 0, \\qquad
\\frac{D}{Dt}\\left(\\frac{P_{e\\perp}}{n B}\\right) = 0, \\qquad
\\frac{D}{Dt} = \\partial_t + \\mathbf{u}_e\\cdot\\nabla,
\\qquad \\mathbf{u}_e = \\mathbf{u}_i - \\frac{\\mathbf{J}}{n}
```

are advanced by advecting the two adiabatic invariants with the electron flow.  The
pressure divergence entering Ohm's law is evaluated by `cgl_pressure_divergence_*!` in the
dimension-specific field-solver modules.
"""
module ElectronClosure

using KernelAbstractions
using ..BasisGLL
using ..Grids
using ..Grids2D
using ..Grids3D
using ..FieldSolver: spatial_derivative_gll!
using ..FieldKernels: foreach_node!, _Conv
using ..FieldSolver2D: spatial_derivative_gll_2d_x!, spatial_derivative_gll_2d_y!
using ..FieldSolver3D: spatial_derivative_gll_3d_x!, spatial_derivative_gll_3d_y!,
    spatial_derivative_gll_3d_z!
using ..Workspace: refresh_adiabatic_pressure!

export initialize_electron_pressure!, refresh_adiabatic_pressure!,
    advance_electron_pressure_cgl!, cgl_pressure_available

"""
    cgl_pressure_available(fields) -> Bool

Whether the field container carries the anisotropic pressure arrays.
"""
@inline cgl_pressure_available(fields) = fields.Pe_par !== nothing && fields.Pe_perp !== nothing

"""
    initialize_electron_pressure!(fields, Te; gamma_e = 5/3, electron_model = :isothermal)

Initialise the electron pressure arrays from a scalar temperature:
`Pe = Pe_par = Pe_perp = n Te` (or `Pe = Te * n^gamma_e` when `electron_model === :adiabatic`).
A non-positive `Te` leaves the arrays untouched, which keeps the isothermal default bitwise identical.
"""
function initialize_electron_pressure!(
        fields, Te::Real;
        gamma_e::Real = 5 / 3, electron_model::Symbol = :isothermal
    )
    Te <= 0 && return fields
    if electron_model === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
    else
        fields.Pe .= eltype(fields.Pe)(Te) .* fields.n
    end
    if cgl_pressure_available(fields)
        fields.Pe_par .= eltype(fields.Pe)(Te) .* fields.n
        fields.Pe_perp .= eltype(fields.Pe)(Te) .* fields.n
    end
    return fields
end

@inline _safe_inv(x, floor_val) = inv(max(x, floor_val))

# ---------------------------------------------------------------------------
# 1D3V: variation along x only
# ---------------------------------------------------------------------------
function advance_electron_pressure_cgl!(
        fields::HybridFields1D,
        basis::GLLBasis,
        grid,
        dt::Real;
        n_sub::Int = 2,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0_arr::Union{Nothing, AbstractArray{<:Real, 3}} = nothing
    )
    cgl_pressure_available(fields) || throw(ArgumentError(
        "advance_electron_pressure_cgl! requires fields.Pe_par/Pe_perp; allocate the grid with electron_model = :cgl"
    ))
    P = length(basis.ξ)
    Nx = size(fields.By, 2)
    FT = eltype(fields.By)
    _FT = _Conv{FT}()     # captured instead of the type `FT`, which is not isbits
    Ppar, Pperp = fields.Pe_par, fields.Pe_perp
    dt_sub = FT(dt) / FT(n_sub)
    floor = FT(n_floor)

    dBy = similar(fields.By)
    dBz = similar(fields.By)
    A_par = similar(Ppar)
    A_perp = similar(Pperp)
    dA = similar(Ppar)
    Bmag = similar(Ppar)
    uex = similar(Ppar)
    uey = similar(Ppar)
    uez = similar(Ppar)

    for _ in 1:n_sub
        spatial_derivative_gll!(dBy, fields.By, basis, grid.dx_inv; periodic = periodic)
        spatial_derivative_gll!(dBz, fields.Bz, basis, grid.dx_inv; periodic = periodic)
        _f_Bx = fields.Bx
        _f_By = fields.By
        _f_Bz = fields.Bz
        _f_n = fields.n
        _f_ux = fields.ux
        _f_uy = fields.uy
        _f_uz = fields.uz
        let A_par = A_par, A_perp = A_perp, B0_arr = B0_arr, Bmag = Bmag, Ppar = Ppar, Pperp = Pperp, _f_By = _f_By, _f_Bz = _f_Bz, _f_n = _f_n, _f_ux = _f_ux, _f_uy = _f_uy, _f_uz = _f_uz, dBy = dBy, dBz = dBz, uex = uex, uey = uey, uez = uez
            foreach_node!(fields.By) do α, ix
                local n_val, n_safe, inv_n, b0x, b0y, b0z, bx, by, bz, Bm, Bs, jy, jz
                n_val = _f_n[α, ix]
                n_safe = max(n_val, floor)
                inv_n = inv(n_safe)
                b0x = B0_arr === nothing ? zero(_FT) : _FT(B0_arr[α, ix, 1])
                b0y = B0_arr === nothing ? zero(_FT) : _FT(B0_arr[α, ix, 2])
                b0z = B0_arr === nothing ? zero(_FT) : _FT(B0_arr[α, ix, 3])
                bx = _f_Bx + b0x
                by = _f_By[α, ix] + b0y
                bz = _f_Bz[α, ix] + b0z
                Bm = sqrt(bx * bx + by * by + bz * bz)
                Bs = max(Bm, floor)
                Bmag[α, ix] = Bs
                jy = -dBz[α, ix]
                jz = dBy[α, ix]
                uex[α, ix] = _f_ux[α, ix]
                uey[α, ix] = _f_uy[α, ix] - jy * inv_n
                uez[α, ix] = _f_uz[α, ix] - jz * inv_n
                A_par[α, ix] = Ppar[α, ix] * Bs * Bs / (n_safe * n_safe * n_safe)
                A_perp[α, ix] = Pperp[α, ix] / (n_safe * Bs)
            end
        end
        # Advect both invariants with u_e.
        _advect_1d!(dA, A_par, uex, basis, grid.dx_inv, dt_sub, periodic)
        _advect_1d!(dA, A_perp, uex, basis, grid.dx_inv, dt_sub, periodic)
        _f_n = fields.n
        let A_par = A_par, A_perp = A_perp, Bmag = Bmag, Ppar = Ppar, Pperp = Pperp, _f_n = _f_n
            foreach_node!(fields.By) do α, ix
                local n_val, Bs
                n_val = _f_n[α, ix]
                Bs = Bmag[α, ix]
                Ppar[α, ix] = max(A_par[α, ix] * max(n_val, floor)^3 / (Bs * Bs), zero(_FT))
                Pperp[α, ix] = max(A_perp[α, ix] * max(n_val, floor) * Bs, zero(_FT))
            end
        end
    end
    return nothing
end

# Advect `A` in place: A -= dt * ue_x * ∂x A
# SSP-RK2 (Heun) for ∂A/∂t = -u_e·∇A at frozen u_e (Phase 14, M74).  `A0` holds the
# initial state.  Forward Euler here made the CGL pressures first order in time.
function _advect_1d!(dA, A, uex, basis, dx_inv, dt, periodic, A0 = similar(A))
    copyto!(A0, A)
    spatial_derivative_gll!(dA, A, basis, dx_inv; periodic = periodic)
    @. A = A - dt * uex * dA
    spatial_derivative_gll!(dA, A, basis, dx_inv; periodic = periodic)
    @. A = 0.5 * A0 + 0.5 * (A - dt * uex * dA)
    return nothing
end

# ---------------------------------------------------------------------------
# 2D3V
# ---------------------------------------------------------------------------
function advance_electron_pressure_cgl!(
        fields::HybridFields2D,
        basis::GLLBasis,
        grid,
        dt::Real;
        n_sub::Int = 2,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing
    )
    cgl_pressure_available(fields) || throw(ArgumentError(
        "advance_electron_pressure_cgl! requires fields.Pe_par/Pe_perp; allocate the grid with electron_model = :cgl"
    ))
    P = length(basis.ξ)
    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    FT = eltype(fields.Bx)
    _FT = _Conv{FT}()     # captured instead of the type `FT`, which is not isbits
    Ppar, Pperp = fields.Pe_par, fields.Pe_perp
    dt_sub = FT(dt) / FT(n_sub)
    floor = FT(n_floor)

    dBy_dx = similar(fields.Bx); dBx_dy = similar(fields.Bx)
    dBz_dx = similar(fields.Bx); dBz_dy = similar(fields.Bx)
    A_par = similar(Ppar); A_perp = similar(Pperp)
    dA = similar(Ppar); Bmag = similar(Ppar)
    uex = similar(Ppar); uey = similar(Ppar); uez = similar(Ppar)

    for _ in 1:n_sub
        spatial_derivative_gll_2d_x!(dBy_dx, fields.By, basis, grid.dx_inv; periodic = periodic)
        spatial_derivative_gll_2d_y!(dBx_dy, fields.Bx, basis, grid.dy_inv; periodic = periodic)
        spatial_derivative_gll_2d_x!(dBz_dx, fields.Bz, basis, grid.dx_inv; periodic = periodic)
        spatial_derivative_gll_2d_y!(dBz_dy, fields.Bz, basis, grid.dy_inv; periodic = periodic)
        _f_Bx = fields.Bx
        _f_By = fields.By
        _f_Bz = fields.Bz
        _f_n = fields.n
        _f_ux = fields.ux
        _f_uy = fields.uy
        _f_uz = fields.uz
        let A_par = A_par, A_perp = A_perp, B0x = B0x, B0y = B0y, B0z = B0z, Bmag = Bmag, Ppar = Ppar, Pperp = Pperp, _f_Bx = _f_Bx, _f_By = _f_By, _f_Bz = _f_Bz, _f_n = _f_n, _f_ux = _f_ux, _f_uy = _f_uy, _f_uz = _f_uz, dBx_dy = dBx_dy, dBy_dx = dBy_dx, dBz_dx = dBz_dx, dBz_dy = dBz_dy, uex = uex, uey = uey, uez = uez
            foreach_node!(fields.Bx) do ax, ay, ix, iy
                local n_val, n_safe, inv_n, b0x, b0y, b0z, bx, by, bz, Bs, jx, jy, jz
                n_val = _f_n[ax, ay, ix, iy]
                n_safe = max(n_val, floor)
                inv_n = inv(n_safe)
                b0x = B0x === nothing ? zero(_FT) : _FT(B0x[ax, ay, ix, iy])
                b0y = B0y === nothing ? zero(_FT) : _FT(B0y[ax, ay, ix, iy])
                b0z = B0z === nothing ? zero(_FT) : _FT(B0z[ax, ay, ix, iy])
                bx = _f_Bx[ax, ay, ix, iy] + b0x
                by = _f_By[ax, ay, ix, iy] + b0y
                bz = _f_Bz[ax, ay, ix, iy] + b0z
                Bs = max(sqrt(bx * bx + by * by + bz * bz), floor)
                Bmag[ax, ay, ix, iy] = Bs
                jx = dBz_dy[ax, ay, ix, iy]
                jy = -dBz_dx[ax, ay, ix, iy]
                jz = dBy_dx[ax, ay, ix, iy] - dBx_dy[ax, ay, ix, iy]
                uex[ax, ay, ix, iy] = _f_ux[ax, ay, ix, iy] - jx * inv_n
                uey[ax, ay, ix, iy] = _f_uy[ax, ay, ix, iy] - jy * inv_n
                uez[ax, ay, ix, iy] = _f_uz[ax, ay, ix, iy] - jz * inv_n
                A_par[ax, ay, ix, iy] = Ppar[ax, ay, ix, iy] * Bs * Bs / (n_safe * n_safe * n_safe)
                A_perp[ax, ay, ix, iy] = Pperp[ax, ay, ix, iy] / (n_safe * Bs)
            end
        end
        _advect_2d!(dA, A_par, uex, uey, basis, grid, dt_sub, periodic)
        _advect_2d!(dA, A_perp, uex, uey, basis, grid, dt_sub, periodic)
        _f_n = fields.n
        let A_par = A_par, A_perp = A_perp, Bmag = Bmag, Ppar = Ppar, Pperp = Pperp, _f_n = _f_n
            foreach_node!(fields.Bx) do ax, ay, ix, iy
                local n_val, Bs
                n_val = _f_n[ax, ay, ix, iy]
                Bs = Bmag[ax, ay, ix, iy]
                Ppar[ax, ay, ix, iy] = max(A_par[ax, ay, ix, iy] * max(n_val, floor)^3 / (Bs * Bs), zero(_FT))
                Pperp[ax, ay, ix, iy] = max(A_perp[ax, ay, ix, iy] * max(n_val, floor) * Bs, zero(_FT))
            end
        end
    end
    return nothing
end

# One forward-Euler step of the full operator u_e·∇ (both directions from the same state;
# the previous version applied the x and y updates sequentially, i.e. dimensional
# splitting inside a first-order step).
function _advect_euler_2d!(Aout, A, dA, uex, uey, basis, grid, dt, periodic)
    spatial_derivative_gll_2d_x!(dA, A, basis, grid.dx_inv; periodic = periodic)
    @. Aout = A - dt * uex * dA
    spatial_derivative_gll_2d_y!(dA, A, basis, grid.dy_inv; periodic = periodic)
    @. Aout = Aout - dt * uey * dA
    return nothing
end
function _advect_2d!(dA, A, uex, uey, basis, grid, dt, periodic, A0 = similar(A), A1 = similar(A))
    copyto!(A0, A)
    _advect_euler_2d!(A1, A0, dA, uex, uey, basis, grid, dt, periodic)
    _advect_euler_2d!(A, A1, dA, uex, uey, basis, grid, dt, periodic)
    @. A = 0.5 * A0 + 0.5 * A
    return nothing
end

# ---------------------------------------------------------------------------
# 3D3V
# ---------------------------------------------------------------------------
function advance_electron_pressure_cgl!(
        fields::HybridFields3D,
        basis::GLLBasis,
        grid,
        dt::Real;
        n_sub::Int = 2,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing
    )
    cgl_pressure_available(fields) || throw(ArgumentError(
        "advance_electron_pressure_cgl! requires fields.Pe_par/Pe_perp; allocate the grid with electron_model = :cgl"
    ))
    P = length(basis.ξ)
    Nx, Ny, Nz = size(fields.Bx, 4), size(fields.Bx, 5), size(fields.Bx, 6)
    FT = eltype(fields.Bx)
    _FT = _Conv{FT}()     # captured instead of the type `FT`, which is not isbits
    Ppar, Pperp = fields.Pe_par, fields.Pe_perp
    dt_sub = FT(dt) / FT(n_sub)
    floor = FT(n_floor)

    dBy_dx = similar(fields.Bx); dBx_dy = similar(fields.Bx)
    dBx_dz = similar(fields.Bx); dBz_dx = similar(fields.Bx)
    dBz_dy = similar(fields.Bx); dBy_dz = similar(fields.Bx)
    A_par = similar(Ppar); A_perp = similar(Pperp)
    dA = similar(Ppar); Bmag = similar(Ppar)
    uex = similar(Ppar); uey = similar(Ppar); uez = similar(Ppar)

    for _ in 1:n_sub
        spatial_derivative_gll_3d_x!(dBy_dx, fields.By, basis, grid.dx_inv; periodic = periodic)
        spatial_derivative_gll_3d_y!(dBx_dy, fields.Bx, basis, grid.dy_inv; periodic = periodic)
        spatial_derivative_gll_3d_z!(dBx_dz, fields.Bx, basis, grid.dz_inv; periodic = periodic)
        spatial_derivative_gll_3d_x!(dBz_dx, fields.Bz, basis, grid.dx_inv; periodic = periodic)
        spatial_derivative_gll_3d_y!(dBz_dy, fields.Bz, basis, grid.dy_inv; periodic = periodic)
        spatial_derivative_gll_3d_z!(dBy_dz, fields.By, basis, grid.dz_inv; periodic = periodic)
        _f_Bx = fields.Bx
        _f_By = fields.By
        _f_Bz = fields.Bz
        _f_n = fields.n
        _f_ux = fields.ux
        _f_uy = fields.uy
        _f_uz = fields.uz
        let A_par = A_par, A_perp = A_perp, B0x = B0x, B0y = B0y, B0z = B0z, Bmag = Bmag, Ppar = Ppar, Pperp = Pperp, _f_Bx = _f_Bx, _f_By = _f_By, _f_Bz = _f_Bz, _f_n = _f_n, _f_ux = _f_ux, _f_uy = _f_uy, _f_uz = _f_uz, dBx_dy = dBx_dy, dBx_dz = dBx_dz, dBy_dx = dBy_dx, dBy_dz = dBy_dz, dBz_dx = dBz_dx, dBz_dy = dBz_dy, uex = uex, uey = uey, uez = uez
            foreach_node!(fields.Bx) do ax, ay, az, ix, iy, iz
                local n_val, n_safe, inv_n, b0x, b0y, b0z, bx, by, bz, Bs, jx, jy, jz
                n_val = _f_n[ax, ay, az, ix, iy, iz]
                n_safe = max(n_val, floor)
                inv_n = inv(n_safe)
                b0x = B0x === nothing ? zero(_FT) : _FT(B0x[ax, ay, az, ix, iy, iz])
                b0y = B0y === nothing ? zero(_FT) : _FT(B0y[ax, ay, az, ix, iy, iz])
                b0z = B0z === nothing ? zero(_FT) : _FT(B0z[ax, ay, az, ix, iy, iz])
                bx = _f_Bx[ax, ay, az, ix, iy, iz] + b0x
                by = _f_By[ax, ay, az, ix, iy, iz] + b0y
                bz = _f_Bz[ax, ay, az, ix, iy, iz] + b0z
                Bs = max(sqrt(bx * bx + by * by + bz * bz), floor)
                Bmag[ax, ay, az, ix, iy, iz] = Bs
                jx = dBz_dy[ax, ay, az, ix, iy, iz] - dBy_dz[ax, ay, az, ix, iy, iz]
                jy = dBx_dz[ax, ay, az, ix, iy, iz] - dBz_dx[ax, ay, az, ix, iy, iz]
                jz = dBy_dx[ax, ay, az, ix, iy, iz] - dBx_dy[ax, ay, az, ix, iy, iz]
                uex[ax, ay, az, ix, iy, iz] = _f_ux[ax, ay, az, ix, iy, iz] - jx * inv_n
                uey[ax, ay, az, ix, iy, iz] = _f_uy[ax, ay, az, ix, iy, iz] - jy * inv_n
                uez[ax, ay, az, ix, iy, iz] = _f_uz[ax, ay, az, ix, iy, iz] - jz * inv_n
                A_par[ax, ay, az, ix, iy, iz] = Ppar[ax, ay, az, ix, iy, iz] * Bs * Bs / (n_safe * n_safe * n_safe)
                A_perp[ax, ay, az, ix, iy, iz] = Pperp[ax, ay, az, ix, iy, iz] / (n_safe * Bs)
            end
        end
        _advect_3d!(dA, A_par, uex, uey, uez, basis, grid, dt_sub, periodic)
        _advect_3d!(dA, A_perp, uex, uey, uez, basis, grid, dt_sub, periodic)
        _f_n = fields.n
        let A_par = A_par, A_perp = A_perp, Bmag = Bmag, Ppar = Ppar, Pperp = Pperp, _f_n = _f_n
            foreach_node!(fields.Bx) do ax, ay, az, ix, iy, iz
                local n_val, Bs
                n_val = _f_n[ax, ay, az, ix, iy, iz]
                Bs = Bmag[ax, ay, az, ix, iy, iz]
                Ppar[ax, ay, az, ix, iy, iz] = max(A_par[ax, ay, az, ix, iy, iz] * max(n_val, floor)^3 / (Bs * Bs), zero(_FT))
                Pperp[ax, ay, az, ix, iy, iz] = max(A_perp[ax, ay, az, ix, iy, iz] * max(n_val, floor) * Bs, zero(_FT))
            end
        end
    end
    return nothing
end

function _advect_euler_3d!(Aout, A, dA, uex, uey, uez, basis, grid, dt, periodic)
    spatial_derivative_gll_3d_x!(dA, A, basis, grid.dx_inv; periodic = periodic)
    @. Aout = A - dt * uex * dA
    spatial_derivative_gll_3d_y!(dA, A, basis, grid.dy_inv; periodic = periodic)
    @. Aout = Aout - dt * uey * dA
    spatial_derivative_gll_3d_z!(dA, A, basis, grid.dz_inv; periodic = periodic)
    @. Aout = Aout - dt * uez * dA
    return nothing
end
function _advect_3d!(dA, A, uex, uey, uez, basis, grid, dt, periodic, A0 = similar(A), A1 = similar(A))
    copyto!(A0, A)
    _advect_euler_3d!(A1, A0, dA, uex, uey, uez, basis, grid, dt, periodic)
    _advect_euler_3d!(A, A1, dA, uex, uey, uez, basis, grid, dt, periodic)
    @. A = 0.5 * A0 + 0.5 * A
    return nothing
end

end # module
