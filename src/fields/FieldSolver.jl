module FieldSolver

using KernelAbstractions
using ..ExtensionHooks: _krylov_gmres
using LinearAlgebra: LinearAlgebra, norm
using MuladdMacro: @muladd
using ..BasisGLL: BasisGLL, GLLBasis, _sv_get
using ..BackendServices: _sync_cpu_ka!
using ..Grids
using ..Workspace: StepWorkspace, validate_electron_model, validate_field_solver,
    _unwrap_val, inertia_workspace!, cgl_workspace!, refresh_adiabatic_pressure!
using ..FieldKernels: _sbp_at, sbp_derivative_device!, ohm_device_1d!, ohm_device_nd!,
    subcycle_device!, subcycle_host!, foreach_node!,
    foreach_linear!, _Conv, add_upwind_faraday_1d!, add_upwind_faraday_nd!, _axis_periodic, _norm_periodic
using ..KernelsVlasovCPU: _use_native_cpu
using ..NeutralBGK: electron_mobility_tensor

export solve_fields_subcycled!, compute_ohm_electric_field!, cgl_pressure_divergence_1d!,
    spatial_derivative_gll!, faraday_rhs!,
    solve_poisson_1d!, solve_quasineutral_1d!,
    spatial_derivative_gll_2d_x!, spatial_derivative_gll_2d_y!,
    fill_current_density_2d!,
    compute_ohm_electric_field_2d!, cgl_pressure_divergence_2d!,
    faraday_glm_rhs_2d!, solve_fields_subcycled_2d!,
    spatial_derivative_gll_3d_x!, spatial_derivative_gll_3d_y!, spatial_derivative_gll_3d_z!,
    fill_current_density_3d!,
    compute_ohm_electric_field_3d!, cgl_pressure_divergence_3d!,
    faraday_glm_rhs_3d!, solve_fields_subcycled_3d!

# ==============================================================================
# Spatial SBP-SAT GLL Derivatives (1D / 2D / 3D)
# ==============================================================================

function _spatial_derivative_gll_nd!(
        dU::AbstractArray{FT},
        U::AbstractArray{FT},
        basis::GLLBasis,
        inv_h::Real,
        periodic::Bool,
        nd::Val{ND},
        ax::Val{A}
    ) where {FT, ND, A}
    factor = FT(2 * inv_h)
    if !_use_native_cpu(dU, U)
        sbp_derivative_device!(dU, U, basis, factor, periodic, nd, ax)
        return nothing
    end
    @inbounds for I in CartesianIndices(U)
        dU[I] = _sbp_at(U, Tuple(I), basis, factor, periodic, nd, ax)
    end
    return nothing
end

"""
    spatial_derivative_gll!(dU, U, basis, dx_inv; periodic=true)

Compute the 1D DG-GLL spatial derivative `dU/dx` of an array `U` of size `(P, Nx)`.
Uses strong DG-GLL form with central interface flux.
"""
spatial_derivative_gll!(
    dU::AbstractMatrix{FT}, U::AbstractMatrix{FT}, basis::GLLBasis, dx_inv::Real;
    periodic::Bool = true
) where {FT} = _spatial_derivative_gll_nd!(dU, U, basis, dx_inv, periodic, Val(1), Val(1))

"""
    spatial_derivative_gll_2d_x!(du, u, basis, dx_inv; periodic=true)

Compute `∂u/∂x` on a 2D DG-GLL grid of size `(P, P, Nx, Ny)` using strong-form SBP-SAT with central interface flux.
"""
spatial_derivative_gll_2d_x!(
    du::AbstractArray{FT, 4}, u::AbstractArray{FT, 4}, basis::GLLBasis, dx_inv::Real;
    periodic::Bool = true
) where {FT} = _spatial_derivative_gll_nd!(du, u, basis, dx_inv, periodic, Val(2), Val(1))

"""
    spatial_derivative_gll_2d_y!(du, u, basis, dy_inv; periodic=true)

Compute `∂u/∂y` on a 2D DG-GLL grid of size `(P, P, Nx, Ny)` using strong-form SBP-SAT with central interface flux.
"""
spatial_derivative_gll_2d_y!(
    du::AbstractArray{FT, 4}, u::AbstractArray{FT, 4}, basis::GLLBasis, dy_inv::Real;
    periodic::Bool = true
) where {FT} = _spatial_derivative_gll_nd!(du, u, basis, dy_inv, periodic, Val(2), Val(2))

"""
    spatial_derivative_gll_3d_x!(du, u, basis, dx_inv; periodic=true)

Compute `∂u/∂x` on a 3D DG-GLL grid of size `(P, P, P, Nx, Ny, Nz)` using strong-form SBP-SAT with central interface flux.
"""
spatial_derivative_gll_3d_x!(
    du::AbstractArray{FT, 6}, u::AbstractArray{FT, 6}, basis::GLLBasis, dx_inv::Real;
    periodic::Bool = true
) where {FT} = _spatial_derivative_gll_nd!(du, u, basis, dx_inv, periodic, Val(3), Val(1))

"""
    spatial_derivative_gll_3d_y!(du, u, basis, dy_inv; periodic=true)

Compute `∂u/∂y` on a 3D DG-GLL grid of size `(P, P, P, Nx, Ny, Nz)` using strong-form SBP-SAT with central interface flux.
"""
spatial_derivative_gll_3d_y!(
    du::AbstractArray{FT, 6}, u::AbstractArray{FT, 6}, basis::GLLBasis, dy_inv::Real;
    periodic::Bool = true
) where {FT} = _spatial_derivative_gll_nd!(du, u, basis, dy_inv, periodic, Val(3), Val(2))

"""
    spatial_derivative_gll_3d_z!(du, u, basis, dz_inv; periodic=true)

Compute `∂u/∂z` on a 3D DG-GLL grid of size `(P, P, P, Nx, Ny, Nz)` using strong-form SBP-SAT with central interface flux.
"""
spatial_derivative_gll_3d_z!(
    du::AbstractArray{FT, 6}, u::AbstractArray{FT, 6}, basis::GLLBasis, dz_inv::Real;
    periodic::Bool = true
) where {FT} = _spatial_derivative_gll_nd!(du, u, basis, dz_inv, periodic, Val(3), Val(3))

# ==============================================================================
# Current Density J = ∇ × B (1D / 2D / 3D)
# ==============================================================================

"""
    fill_current_density_1d!(Jx, Jy, Jz, Bx, By, Bz, basis, dx_inv; periodic=true)

Compute `J = ∇×B` from explicit field arrays for a 1D configuration (`Bx` is the constant
background component, so `Jx = 0`).
"""
function fill_current_density_1d!(
        Jx, Jy, Jz, Bx::Real, By, Bz,
        basis::GLLBasis, dx_inv::Real;
        periodic::Bool = true
    )
    fill!(Jx, zero(eltype(Jx)))
    spatial_derivative_gll!(Jy, Bz, basis, dx_inv; periodic = periodic)
    @. Jy = -Jy
    spatial_derivative_gll!(Jz, By, basis, dx_inv; periodic = periodic)
    return nothing
end

"""
    fill_current_density_2d!(Jx, Jy, Jz, Bx, By, Bz, basis, dx_inv, dy_inv; periodic=true, work=nothing)

Compute `J = ∇×B` from explicit field arrays in 2D (`∂/∂z = 0`).
"""
function fill_current_density_2d!(
        Jx, Jy, Jz, Bx, By, Bz,
        basis::GLLBasis, dx_inv::Real, dy_inv::Real;
        periodic::Union{Bool, NTuple{2, Bool}} = true, work::Union{Nothing, StepWorkspace} = nothing
    )
    px = _axis_periodic(periodic, Val(1))
    py = _axis_periodic(periodic, Val(2))
    dBy_dx = work === nothing ? similar(By) : work.d_dx
    dBx_dy = work === nothing ? similar(Bx) : work.d_dy
    spatial_derivative_gll_2d_x!(dBy_dx, By, basis, dx_inv; periodic = px)
    spatial_derivative_gll_2d_y!(dBx_dy, Bx, basis, dy_inv; periodic = py)
    spatial_derivative_gll_2d_y!(Jx, Bz, basis, dy_inv; periodic = py)
    spatial_derivative_gll_2d_x!(Jy, Bz, basis, dx_inv; periodic = px)
    @. Jy = -Jy
    @. Jz = dBy_dx - dBx_dy
    return nothing
end

"""
    fill_current_density_3d!(Jx, Jy, Jz, Bx, By, Bz, basis, grid; periodic=true, work=nothing)

Compute `J = ∇×B` from explicit field arrays in 3D.
"""
function fill_current_density_3d!(
        Jx, Jy, Jz, Bx, By, Bz,
        basis::GLLBasis, grid::PhaseGrid3D3V;
        periodic::Union{Bool, NTuple{3, Bool}} = true, work::Union{Nothing, StepWorkspace} = nothing
    )
    px = _axis_periodic(periodic, Val(1))
    py = _axis_periodic(periodic, Val(2))
    pz = _axis_periodic(periodic, Val(3))
    dBz_dy = work === nothing ? similar(Bz) : work.d_dx
    dBy_dz = work === nothing ? similar(By) : work.d_dy
    dBx_dz = work === nothing ? similar(Bx) : work.d_dz
    dBz_dx = work === nothing ? similar(Bz) : work.d_extra[1]
    dBy_dx = work === nothing ? similar(By) : work.d_extra[2]
    dBx_dy = work === nothing ? similar(Bx) : work.d_extra[3]
    spatial_derivative_gll_3d_y!(dBz_dy, Bz, basis, grid.dy_inv; periodic = py)
    spatial_derivative_gll_3d_z!(dBy_dz, By, basis, grid.dz_inv; periodic = pz)
    spatial_derivative_gll_3d_z!(dBx_dz, Bx, basis, grid.dz_inv; periodic = pz)
    spatial_derivative_gll_3d_x!(dBz_dx, Bz, basis, grid.dx_inv; periodic = px)
    spatial_derivative_gll_3d_x!(dBy_dx, By, basis, grid.dx_inv; periodic = px)
    spatial_derivative_gll_3d_y!(dBx_dy, Bx, basis, grid.dy_inv; periodic = py)
    @. Jx = dBz_dy - dBy_dz
    @. Jy = dBx_dz - dBz_dx
    @. Jz = dBy_dx - dBx_dy
    return nothing
end

# ==============================================================================
# CGL Pressure Tensor Divergence ∇·P_e (1D / 2D / 3D)
# ==============================================================================

function _require_cgl_pressures(fields)
    Ppar, Pperp = fields.Pe_par, fields.Pe_perp
    (Ppar === nothing || Pperp === nothing) && throw(
        ArgumentError(
            "electron_model = :cgl requires fields.Pe_par/Pe_perp; allocate the grid with electron_model = :cgl"
        )
    )
    return Ppar, Pperp
end

function _fill_cgl_unit_b!(Ppx, Ppy, Ppz, Bx_f, By_f, Bz_f, B0x, B0y, B0z)
    FTF = eltype(Bx_f)
    _FT = _Conv{FTF}()
    zFT = zero(FTF)
    fmin = floatmin(FTF)
    hb0x = B0x !== nothing
    hb0y = B0y !== nothing
    hb0z = B0z !== nothing
    _b0x = hb0x ? B0x : Bx_f
    _b0y = hb0y ? B0y : Bx_f
    _b0z = hb0z ? B0z : Bx_f
    let Ppx = Ppx, Ppy = Ppy, Ppz = Ppz, Bx_f = Bx_f, By_f = By_f, Bz_f = Bz_f,
            _b0x = _b0x, _b0y = _b0y, _b0z = _b0z, _FT = _FT
        foreach_linear!(Bx_f) do i
            local b0x, b0y, b0z, bx, by, bz, invB
            b0x = hb0x ? _FT(_b0x[i]) : zFT
            b0y = hb0y ? _FT(_b0y[i]) : zFT
            b0z = hb0z ? _FT(_b0z[i]) : zFT
            bx = Bx_f[i] + b0x
            by = By_f[i] + b0y
            bz = Bz_f[i] + b0z
            invB = inv(max(sqrt(bx * bx + by * by + bz * bz), fmin))
            Ppx[i] = bx * invB
            Ppy[i] = by * invB
            Ppz[i] = bz * invB
        end
    end
    return nothing
end

"""
    cgl_pressure_divergence_1d!(Ppx, Ppy, Ppz, fields, basis, dx_inv; B0_arr=nothing, periodic=true, work=nothing)

Discretise `∇·P_e` for the double-adiabatic (CGL) electron pressure tensor

```math
P_e = P_e\\perp I + (P_e\\parallel - P_e\\perp) b\\otimes b, \\qquad b = B/|B|
```

using the existing SBP derivative operators.  The three outputs are the Cartesian components
of `∇·P_e`; `b·(∇·P_e) = ∂_s P_∥ - (P_∥ - P_⊥) b·∇ln B` holds for the continuum expansion
and is verified by `test/test_electron_closure.jl`.
"""
function cgl_pressure_divergence_1d!(
        Ppx, Ppy, Ppz,
        fields::HybridFields1D,
        basis::GLLBasis,
        dx_inv::Real;
        B0_arr::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
        periodic::Bool = true,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    Ppar, Pperp = _require_cgl_pressures(fields)
    if work === nothing
        dPperp = similar(fields.By)
        D = similar(fields.By)
        dD = similar(fields.By)
        dbx = similar(fields.By)
        dby = similar(fields.By)
        dbz = similar(fields.By)
    else
        dPperp = work.d_dx
        D = work.d_dy
        dD = work.d_dz
        dbx = work.d_extra[1]
        dby = work.d_extra[2]
        dbz = work.d_extra[3]
    end

    FTF = eltype(fields.By)
    _FT = _Conv{FTF}()
    zFT = zero(FTF)
    fmin = floatmin(FTF)
    _f_Bx = fields.Bx
    _f_By = fields.By
    _f_Bz = fields.Bz
    let B0_arr = B0_arr, D = D, Ppar = Ppar, Pperp = Pperp, Ppx = Ppx, Ppy = Ppy, Ppz = Ppz,
            _f_By = _f_By, _f_Bz = _f_Bz, _FT = _FT
        foreach_node!(fields.By) do α, ix
            local b0x, b0y, b0z, bx, by, bz, Bmag, invB
            b0x = B0_arr === nothing ? zFT : _FT(B0_arr[α, ix, 1])
            b0y = B0_arr === nothing ? zFT : _FT(B0_arr[α, ix, 2])
            b0z = B0_arr === nothing ? zFT : _FT(B0_arr[α, ix, 3])
            bx = _f_Bx + b0x
            by = _f_By[α, ix] + b0y
            bz = _f_Bz[α, ix] + b0z
            Bmag = sqrt(bx * bx + by * by + bz * bz)
            invB = inv(max(Bmag, fmin))
            Ppx[α, ix] = bx * invB
            Ppy[α, ix] = by * invB
            Ppz[α, ix] = bz * invB
            D[α, ix] = Ppar[α, ix] - Pperp[α, ix]
        end
    end

    spatial_derivative_gll!(dPperp, Pperp, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(dD, D, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(dbx, Ppx, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(dby, Ppy, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(dbz, Ppz, basis, dx_inv; periodic = periodic)

    let D = D, Ppx = Ppx, Ppy = Ppy, Ppz = Ppz, dD = dD, dPperp = dPperp, dbx = dbx, dby = dby, dbz = dbz
        foreach_linear!(fields.By) do i
            @muladd begin
                local bx, by, bz, Dv, divb, bsD
                bx = Ppx[i]
                by = Ppy[i]
                bz = Ppz[i]
                Dv = D[i]
                divb = dbx[i]
                bsD = bx * dD[i]
                Ppx[i] = dPperp[i] + bx * bsD + Dv * (divb * bx + bx * dbx[i])
                Ppy[i] = by * bsD + Dv * (divb * by + bx * dby[i])
                Ppz[i] = bz * bsD + Dv * (divb * bz + bx * dbz[i])
            end
        end
    end
    return nothing
end

"""
    cgl_pressure_divergence_2d!(Ppx, Ppy, Ppz, fields, basis, dx_inv, dy_inv; B0x=nothing, B0y=nothing, B0z=nothing, periodic=true, work=nothing)

2D SBP-SAT discretisation of `∇·P_e` for the CGL electron pressure tensor (`∂/∂z = 0`).
"""
function cgl_pressure_divergence_2d!(
        Ppx, Ppy, Ppz,
        fields::HybridFields2D,
        basis::GLLBasis,
        dx_inv::Real,
        dy_inv::Real;
        B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
        periodic::Union{Bool, NTuple{2, Bool}} = true,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    px = _axis_periodic(periodic, Val(1))
    py = _axis_periodic(periodic, Val(2))
    Ppar, Pperp = _require_cgl_pressures(fields)
    if work === nothing
        dPperp_x = similar(fields.Bz); dPperp_y = similar(fields.Bz)
        dD_x = similar(fields.Bz); dD_y = similar(fields.Bz)
        dbx_dx = similar(fields.Bz); dbx_dy = similar(fields.Bz)
        dby_dx = similar(fields.Bz); dby_dy = similar(fields.Bz)
        dbz_dx = similar(fields.Bz); dbz_dy = similar(fields.Bz)
        D = similar(fields.Bz)
    else
        dPperp_x = work.d_dx; dPperp_y = work.d_dy
        dD_x = work.d_dz; dD_y = work.d_extra[1]
        dbx_dx = work.d_extra[2]; dbx_dy = work.d_extra[3]
        dby_dx = work.d_extra[4]; dby_dy = work.d_extra[5]
        dbz_dx = work.d_extra[6]; dbz_dy = work.d_extra[7]
        D = work.d_extra[8]
    end

    _fill_cgl_unit_b!(Ppx, Ppy, Ppz, fields.Bx, fields.By, fields.Bz, B0x, B0y, B0z)
    let D = D, Ppar = Ppar, Pperp = Pperp
        foreach_linear!(fields.Bx) do i
            D[i] = Ppar[i] - Pperp[i]
        end
    end

    spatial_derivative_gll_2d_x!(dPperp_x, Pperp, basis, dx_inv; periodic = px)
    spatial_derivative_gll_2d_y!(dPperp_y, Pperp, basis, dy_inv; periodic = py)
    spatial_derivative_gll_2d_x!(dD_x, D, basis, dx_inv; periodic = px)
    spatial_derivative_gll_2d_y!(dD_y, D, basis, dy_inv; periodic = py)
    spatial_derivative_gll_2d_x!(dbx_dx, Ppx, basis, dx_inv; periodic = px)
    spatial_derivative_gll_2d_y!(dbx_dy, Ppx, basis, dy_inv; periodic = py)
    spatial_derivative_gll_2d_x!(dby_dx, Ppy, basis, dx_inv; periodic = px)
    spatial_derivative_gll_2d_y!(dby_dy, Ppy, basis, dy_inv; periodic = py)
    spatial_derivative_gll_2d_x!(dbz_dx, Ppz, basis, dx_inv; periodic = px)
    spatial_derivative_gll_2d_y!(dbz_dy, Ppz, basis, dy_inv; periodic = py)

    let D = D, Ppx = Ppx, Ppy = Ppy, Ppz = Ppz, dD_x = dD_x, dD_y = dD_y, dPperp_x = dPperp_x, dPperp_y = dPperp_y, dbx_dx = dbx_dx, dbx_dy = dbx_dy, dby_dx = dby_dx, dby_dy = dby_dy, dbz_dx = dbz_dx, dbz_dy = dbz_dy
        foreach_linear!(fields.Bx) do i
            local bx, by, bz, Dv, divb, bsD, bdbx, bdby, bdbz
            bx = Ppx[i]
            by = Ppy[i]
            bz = Ppz[i]
            Dv = D[i]
            divb = dbx_dx[i] + dby_dy[i]
            bsD = bx * dD_x[i] + by * dD_y[i]
            bdbx = bx * dbx_dx[i] + by * dbx_dy[i]
            bdby = bx * dby_dx[i] + by * dby_dy[i]
            bdbz = bx * dbz_dx[i] + by * dbz_dy[i]
            Ppx[i] = dPperp_x[i] + bx * bsD + Dv * (divb * bx + bdbx)
            Ppy[i] = dPperp_y[i] + by * bsD + Dv * (divb * by + bdby)
            Ppz[i] = bz * bsD + Dv * (divb * bz + bdbz)
        end
    end
    return nothing
end

"""
    cgl_pressure_divergence_3d!(Ppx, Ppy, Ppz, fields, basis, dx_inv, dy_inv, dz_inv; B0x=nothing, B0y=nothing, B0z=nothing, periodic=true, work=nothing)

3D SBP-SAT discretisation of `∇·P_e` for the CGL electron pressure tensor.
"""
function cgl_pressure_divergence_3d!(
        Ppx, Ppy, Ppz,
        fields::HybridFields3D,
        basis::GLLBasis,
        dx_inv::Real,
        dy_inv::Real,
        dz_inv::Real;
        B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
        periodic::Union{Bool, NTuple{3, Bool}} = true,
        work::Union{Nothing, StepWorkspace} = nothing
    )
    px = _axis_periodic(periodic, Val(1))
    py = _axis_periodic(periodic, Val(2))
    pz = _axis_periodic(periodic, Val(3))
    Ppar, Pperp = _require_cgl_pressures(fields)
    if work === nothing
        dPperp_x = similar(fields.Bz); dPperp_y = similar(fields.Bz); dPperp_z = similar(fields.Bz)
        dPpar_x = similar(fields.Bz); dPpar_y = similar(fields.Bz); dPpar_z = similar(fields.Bz)
        dbx_dx = similar(fields.Bz); dbx_dy = similar(fields.Bz); dbx_dz = similar(fields.Bz)
        dby_dx = similar(fields.Bz); dby_dy = similar(fields.Bz); dby_dz = similar(fields.Bz)
        dbz_dx = similar(fields.Bz); dbz_dy = similar(fields.Bz); dbz_dz = similar(fields.Bz)
    else
        dPperp_x = work.d_dx; dPperp_y = work.d_dy; dPperp_z = work.d_dz
        dPpar_x = work.d_extra[1]; dPpar_y = work.d_extra[2]; dPpar_z = work.d_extra[3]
        dbx_dx = work.d_extra[4]; dbx_dy = work.d_extra[5]; dbx_dz = work.d_extra[6]
        dby_dx = work.d_extra[7]; dby_dy = work.d_extra[8]; dby_dz = work.d_extra[9]
        dbz_dx = work.d_extra[10]; dbz_dy = work.d_extra[11]; dbz_dz = work.d_extra[12]
    end

    _fill_cgl_unit_b!(Ppx, Ppy, Ppz, fields.Bx, fields.By, fields.Bz, B0x, B0y, B0z)

    spatial_derivative_gll_3d_x!(dPperp_x, Pperp, basis, dx_inv; periodic = px)
    spatial_derivative_gll_3d_y!(dPperp_y, Pperp, basis, dy_inv; periodic = py)
    spatial_derivative_gll_3d_z!(dPperp_z, Pperp, basis, dz_inv; periodic = pz)
    spatial_derivative_gll_3d_x!(dPpar_x, Ppar, basis, dx_inv; periodic = px)
    spatial_derivative_gll_3d_y!(dPpar_y, Ppar, basis, dy_inv; periodic = py)
    spatial_derivative_gll_3d_z!(dPpar_z, Ppar, basis, dz_inv; periodic = pz)
    spatial_derivative_gll_3d_x!(dbx_dx, Ppx, basis, dx_inv; periodic = px)
    spatial_derivative_gll_3d_y!(dbx_dy, Ppx, basis, dy_inv; periodic = py)
    spatial_derivative_gll_3d_z!(dbx_dz, Ppx, basis, dz_inv; periodic = pz)
    spatial_derivative_gll_3d_x!(dby_dx, Ppy, basis, dx_inv; periodic = px)
    spatial_derivative_gll_3d_y!(dby_dy, Ppy, basis, dy_inv; periodic = py)
    spatial_derivative_gll_3d_z!(dby_dz, Ppy, basis, dz_inv; periodic = pz)
    spatial_derivative_gll_3d_x!(dbz_dx, Ppz, basis, dx_inv; periodic = px)
    spatial_derivative_gll_3d_y!(dbz_dy, Ppz, basis, dy_inv; periodic = py)
    spatial_derivative_gll_3d_z!(dbz_dz, Ppz, basis, dz_inv; periodic = pz)

    let Ppar = Ppar, Pperp = Pperp, Ppx = Ppx, Ppy = Ppy, Ppz = Ppz, dPpar_x = dPpar_x, dPpar_y = dPpar_y, dPpar_z = dPpar_z, dPperp_x = dPperp_x, dPperp_y = dPperp_y, dPperp_z = dPperp_z, dbx_dx = dbx_dx, dbx_dy = dbx_dy, dbx_dz = dbx_dz, dby_dx = dby_dx, dby_dy = dby_dy, dby_dz = dby_dz, dbz_dx = dbz_dx, dbz_dy = dbz_dy, dbz_dz = dbz_dz
        foreach_linear!(fields.Bx) do i
            local bx, by, bz, Dv, divb, dD_x, dD_y, dD_z, bsD, bdbx, bdby, bdbz
            bx = Ppx[i]
            by = Ppy[i]
            bz = Ppz[i]
            Dv = Ppar[i] - Pperp[i]
            divb = dbx_dx[i] + dby_dy[i] + dbz_dz[i]
            dD_x = dPpar_x[i] - dPperp_x[i]
            dD_y = dPpar_y[i] - dPperp_y[i]
            dD_z = dPpar_z[i] - dPperp_z[i]
            bsD = bx * dD_x + by * dD_y + bz * dD_z
            bdbx = bx * dbx_dx[i] + by * dbx_dy[i] + bz * dbx_dz[i]
            bdby = bx * dby_dx[i] + by * dby_dy[i] + bz * dby_dz[i]
            bdbz = bx * dbz_dx[i] + by * dbz_dy[i] + bz * dbz_dz[i]
            Ppx[i] = dPperp_x[i] + bx * bsD + Dv * (divb * bx + bdbx)
            Ppy[i] = dPperp_y[i] + by * bsD + Dv * (divb * by + bdby)
            Ppz[i] = dPperp_z[i] + bz * bsD + Dv * (divb * bz + bdbz)
        end
    end
    return nothing
end

# ==============================================================================
# Generalized Ohm's Law (1D / 2D / 3D)
# ==============================================================================

function _add_hyperresistivity_1d!(
        Ey::AbstractMatrix{FTF},
        Ez::AbstractMatrix{FTF},
        dBy_dx::AbstractMatrix{FTF},
        dBz_dx::AbstractMatrix{FTF},
        basis::GLLBasis,
        dx_inv::Real,
        eta_h::Real;
        periodic::Bool = true,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FTF}
    eta_h_val = FTF(eta_h)
    tmp = work === nothing ? similar(dBy_dx) : work.d_extra[1]
    lap = work === nothing ? similar(dBy_dx) : work.d_extra[2]

    # Jy = -dBz_dx => E_hyper,y = -eta_h * ∂²Jy/∂x² = +eta_h * ∂²(dBz_dx)/∂x²
    spatial_derivative_gll!(tmp, dBz_dx, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(lap, tmp, basis, dx_inv; periodic = periodic)
    @. Ey += eta_h_val * lap

    # Jz = dBy_dx => E_hyper,z = -eta_h * ∂²Jz/∂x² = -eta_h * ∂²(dBy_dx)/∂x²
    spatial_derivative_gll!(tmp, dBy_dx, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(lap, tmp, basis, dx_inv; periodic = periodic)
    @. Ez -= eta_h_val * lap
    return nothing
end

function _add_hyperresistivity_nd!(
        fields::HybridFields{ND, FTF},
        dBz_dy, dBy_dz, dBx_dz, dBz_dx, dBy_dx, dBx_dy,
        basis::GLLBasis,
        invs,
        eta_h::Real,
        periodic::Union{Bool, NTuple{ND, Bool}},
        nd::Val{ND},
        work::Union{Nothing, StepWorkspace}
    ) where {ND, FTF}
    px = _axis_periodic(periodic, Val(1))
    py = _axis_periodic(periodic, Val(2))
    eta_h_val = FTF(eta_h)
    if work === nothing
        Jx = similar(fields.Ex)
        Jy = similar(fields.Ey)
        Jz = similar(fields.Ez)
        tmp = similar(fields.Ex)
        lap = similar(fields.Ex)
    else
        Jx = work.d_extra[7]
        Jy = work.d_extra[8]
        Jz = work.d_extra[9]
        tmp = work.d_extra[10]
        lap = work.d_extra[11]
    end

    if ND == 3
        @. Jx = dBz_dy - dBy_dz
        @. Jy = dBx_dz - dBz_dx
    else
        copyto!(Jx, dBz_dy)
        @. Jy = -dBz_dx
    end
    @. Jz = dBy_dx - dBx_dy

    for (Ec, Jc) in ((fields.Ex, Jx), (fields.Ey, Jy), (fields.Ez, Jz))
        _spatial_derivative_gll_nd!(tmp, Jc, basis, invs[1], px, nd, Val(1))
        _spatial_derivative_gll_nd!(lap, tmp, basis, invs[1], px, nd, Val(1))
        @. Ec -= eta_h_val * lap

        _spatial_derivative_gll_nd!(tmp, Jc, basis, invs[2], py, nd, Val(2))
        _spatial_derivative_gll_nd!(lap, tmp, basis, invs[2], py, nd, Val(2))
        @. Ec -= eta_h_val * lap

        if ND == 3
            pz = _axis_periodic(periodic, Val(3))
            _spatial_derivative_gll_nd!(tmp, Jc, basis, invs[3], pz, nd, Val(3))
            _spatial_derivative_gll_nd!(lap, tmp, basis, invs[3], pz, nd, Val(3))
            @. Ec -= eta_h_val * lap
        end
    end
    return nothing
end

"""
    compute_ohm_electric_field!(fields, basis, dx_inv; Te=0.0, eta=0.0, eta_h=0.0, n_floor=1e-4, periodic=true)

Compute electric field E = (Ex, Ey, Ez) from Generalized Ohm's Law:
`E = -u_i × B + (J × B) / n - ∇Pe / n + η J - η_H ∇²J`
where `η_H >= 0` is optional hyper-resistivity damping grid-scale whistlers as `-η_H ∇⁴B`.

`electron_model` selects the electron pressure closure:
- `:isothermal` (default) uses `Pe = n Te`, i.e. `-Te ∇n / n`;
- `:pe` differentiates the `fields.Pe` array directly;
- `:adiabatic` refreshes `fields.Pe` and differentiates it;
- `:cgl` uses the double-adiabatic tensor `(Pe_par, Pe_perp)`;
- `:inertial` adds the electron-inertia correction `(m_e/n) ∂_t J` on top of the
  isothermal pressure, with `∂_t J` discretised across the Faraday sub-steps
  (`dt_sub`/`J_prev`).
"""
function compute_ohm_electric_field!(
        fields::HybridFields1D{FTF},
        basis::GLLBasis,
        dx_inv::Real;
        Te::Real = 0.0,
        eta::Real = 0.0,
        eta_h::Union{Nothing, Real} = nothing,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0_arr::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
        electron_model::Union{Symbol, Val} = :isothermal,
        gamma_e::Real = 5 / 3,
        electron_mass::Real = 0.0,
        nu_en::Union{Nothing, Real} = nothing,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        dt_sub::Real = 0.0,
        J_prev = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        u_bulk = nothing
    ) where {FTF}
    validate_electron_model(electron_model)
    em = _unwrap_val(electron_model)
    if eta_h !== nothing
        (isfinite(eta_h) && eta_h >= 0) || throw(
            ArgumentError("eta_h must be finite and non-negative (got $eta_h)")
        )
    end
    (isfinite(electron_mass) && electron_mass >= 0) || throw(
        ArgumentError("electron_mass must be finite and non-negative (got $electron_mass)")
    )
    em === :inertial && !(electron_mass > 0.0) && throw(
        ArgumentError(
            "electron_model = :inertial requires electron_mass > 0"
        )
    )
    if nu_en !== nothing
        (isfinite(nu_en) && nu_en >= 0) || throw(
            ArgumentError("nu_en must be finite and non-negative (got $nu_en)")
        )
        nu_en > 0 && !(electron_mass > 0.0) && throw(
            ArgumentError(
                "nu_en > 0 requires electron_mass > 0 (m_e / m_i)"
            )
        )
    end
    all(isfinite, un) || throw(ArgumentError("un must be finite (got $un)"))
    cgl = em === :cgl
    inertial = em === :inertial && electron_mass > 0.0 && dt_sub > 0.0 && J_prev !== nothing
    en_coll = nu_en !== nothing && nu_en > 0.0
    has_eta_h = eta_h !== nothing && eta_h > 0.0

    # Evaluate CGL divergence into work.cgl_pdiv FIRST while d_dx..d_extra are free.
    pdiv = if cgl
        pd = work === nothing ? (similar(fields.n), similar(fields.n), similar(fields.n)) : cgl_workspace!(work, fields)
        cgl_pressure_divergence_1d!(
            pd[1], pd[2], pd[3], fields, basis, dx_inv;
            B0_arr = B0_arr, periodic = periodic, work = work
        )
        pd
    else
        nothing
    end

    if work === nothing
        dBy_dx = similar(fields.By)
        dBz_dx = similar(fields.Bz)
        dn_dx = similar(fields.n)
    else
        dBy_dx = work.d_dx
        dBz_dx = work.d_dy
        dn_dx = work.d_dz
    end

    # Current density: J = ∇ × B1 = (0, -∂Bz/∂x, ∂By/∂x)
    spatial_derivative_gll!(dBy_dx, fields.By, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(dBz_dx, fields.Bz, basis, dx_inv; periodic = periodic)
    if em === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
        spatial_derivative_gll!(dn_dx, fields.Pe, basis, dx_inv; periodic = periodic)
    elseif em === :isothermal || em === :inertial
        if Te > 0.0
            spatial_derivative_gll!(dn_dx, fields.n, basis, dx_inv; periodic = periodic)
        end
    elseif em === :pe
        spatial_derivative_gll!(dn_dx, fields.Pe, basis, dx_inv; periodic = periodic)
    end

    floor_val = FTF(n_floor)
    Te_val = FTF(Te)
    eta_val = FTF(eta)

    ubx = u_bulk === nothing ? fields.ux : u_bulk[1]
    uby = u_bulk === nothing ? fields.uy : u_bulk[2]
    ubz = u_bulk === nothing ? fields.uz : u_bulk[3]

    pe_model = em === :pe || em === :adiabatic
    if !_use_native_cpu(fields.Ex, fields.n) && !(cgl || inertial || en_coll)
        ohm_device_1d!(
            fields, (ubx, uby, ubz), dBy_dx, dBz_dx, dn_dx, B0_arr,
            floor_val, Te_val, eta_val, pe_model
        )
        has_eta_h && _add_hyperresistivity_1d!(
            fields.Ey, fields.Ez, dBy_dx, dBz_dx, basis, dx_inv, eta_h;
            periodic = periodic, work = work
        )
        return nothing
    end
    _f_Bx = fields.Bx
    _f_By = fields.By
    _f_Bz = fields.Bz
    _f_Ex = fields.Ex
    _f_Ey = fields.Ey
    _f_Ez = fields.Ez
    _f_n = fields.n
    _FT = _Conv{FTF}()
    zFT = zero(FTF)
    m_e = FTF(electron_mass)
    alpha_e = en_coll ? FTF(electron_mass * nu_en) : zFT
    unx = FTF(un[1]); uny = FTF(un[2]); unz = FTF(un[3])
    dtv = FTF(dt_sub)
    jpy = J_prev === nothing ? _f_n : J_prev[2]
    jpz = J_prev === nothing ? _f_n : J_prev[3]
    pdx = pdiv === nothing ? _f_n : pdiv[1]
    pdy = pdiv === nothing ? _f_n : pdiv[2]
    pdz = pdiv === nothing ? _f_n : pdiv[3]
    let B0_arr = B0_arr, jpy = jpy, jpz = jpz, _f_By = _f_By, _f_Bz = _f_Bz, _f_Ex = _f_Ex, _f_Ey = _f_Ey, _f_Ez = _f_Ez, _f_n = _f_n, dBy_dx = dBy_dx, dBz_dx = dBz_dx, dn_dx = dn_dx, pdx = pdx, pdy = pdy, pdz = pdz, ubx = ubx, uby = uby, ubz = ubz, _FT = _FT
        foreach_node!(fields.By) do α, ix
            local n_safe, inv_n, ux, uy, uz, b0x_val, b0y_val, b0z_val, Bx, by, bz, jy, jz, e_in_x, e_in_y, e_in_z, vxB_x, vxB_y, vxB_z, hall_x, hall_y, hall_z, pe_x, pe_y, pe_z, res_y, res_z
            n_safe = max(_f_n[α, ix], floor_val)
            inv_n = inv(n_safe)

            ux = ubx[α, ix]; uy = uby[α, ix]; uz = ubz[α, ix]

            b0x_val = B0_arr === nothing ? zFT : _FT(B0_arr[α, ix, 1])
            b0y_val = B0_arr === nothing ? zFT : _FT(B0_arr[α, ix, 2])
            b0z_val = B0_arr === nothing ? zFT : _FT(B0_arr[α, ix, 3])

            Bx = _f_Bx + b0x_val
            by = _f_By[α, ix] + b0y_val
            bz = _f_Bz[α, ix] + b0z_val

            jy = -dBz_dx[α, ix]
            jz = dBy_dx[α, ix]

            e_in_x = zFT; e_in_y = zFT; e_in_z = zFT
            if inertial
                e_in_y = m_e * inv_n * (jy - jpy[α, ix]) / dtv
                e_in_z = m_e * inv_n * (jz - jpz[α, ix]) / dtv
                jpy[α, ix] = jy; jpz[α, ix] = jz
            end

            vxB_x = -(uy * bz - uz * by)
            vxB_y = -(uz * Bx - ux * bz)
            vxB_z = -(ux * by - uy * Bx)

            hall_x = (jy * bz - jz * by) * inv_n
            hall_y = (jz * Bx) * inv_n
            hall_z = (-jy * Bx) * inv_n

            if cgl
                pe_x = -pdx[α, ix] * inv_n
                pe_y = -pdy[α, ix] * inv_n
                pe_z = -pdz[α, ix] * inv_n
            elseif pe_model
                pe_x = -dn_dx[α, ix] * inv_n
                pe_y = zFT; pe_z = zFT
            else
                pe_x = Te_val > zFT ? -Te_val * dn_dx[α, ix] * inv_n : zFT
                pe_y = zFT; pe_z = zFT
            end

            res_y = eta_val * jy
            res_z = eta_val * jz

            if en_coll
                _f_Ex[α, ix] = vxB_x + hall_x + pe_x + e_in_x - alpha_e * (ux - unx)
                _f_Ey[α, ix] = vxB_y + hall_y + res_y + pe_y + e_in_y - alpha_e * ((uy - jy * inv_n) - uny)
                _f_Ez[α, ix] = vxB_z + hall_z + res_z + pe_z + e_in_z - alpha_e * ((uz - jz * inv_n) - unz)
            else
                _f_Ex[α, ix] = vxB_x + hall_x + pe_x + e_in_x
                _f_Ey[α, ix] = vxB_y + hall_y + res_y + pe_y + e_in_y
                _f_Ez[α, ix] = vxB_z + hall_z + res_z + pe_z + e_in_z
            end
        end
    end
    if has_eta_h
        _add_hyperresistivity_1d!(
            fields.Ey, fields.Ez, dBy_dx, dBz_dx, basis, dx_inv, eta_h;
            periodic = periodic, work = work
        )
    end
    return nothing
end

function _compute_ohm_nd!(
        fields::HybridFields{ND, FTF},
        basis::GLLBasis,
        invs,
        nd::Val{ND};
        Te::Real = 0.0,
        eta::Real = 0.0,
        eta_h::Union{Nothing, Real} = nothing,
        n_floor::Real = 1.0e-4,
        periodic = true,
        B0x = nothing,
        B0y = nothing,
        B0z = nothing,
        electron_model::Union{Symbol, Val} = :isothermal,
        gamma_e::Real = 5 / 3,
        electron_mass::Real = 0.0,
        nu_en::Union{Nothing, Real} = nothing,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        dt_sub::Real = 0.0,
        J_prev = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        u_bulk = nothing
    ) where {ND, FTF}
    validate_electron_model(electron_model)
    em = _unwrap_val(electron_model)
    if eta_h !== nothing
        (isfinite(eta_h) && eta_h >= 0) || throw(
            ArgumentError("eta_h must be finite and non-negative (got $eta_h)")
        )
    end
    (isfinite(electron_mass) && electron_mass >= 0) || throw(
        ArgumentError("electron_mass must be finite and non-negative (got $electron_mass)")
    )
    em === :inertial && !(electron_mass > 0.0) && throw(
        ArgumentError(
            "electron_model = :inertial requires electron_mass > 0"
        )
    )
    if nu_en !== nothing
        (isfinite(nu_en) && nu_en >= 0) || throw(
            ArgumentError("nu_en must be finite and non-negative (got $nu_en)")
        )
        nu_en > 0 && !(electron_mass > 0.0) && throw(
            ArgumentError(
                "nu_en > 0 requires electron_mass > 0 (m_e / m_i)"
            )
        )
    end
    all(isfinite, un) || throw(ArgumentError("un must be finite (got $un)"))
    cgl = em === :cgl
    inertial = em === :inertial && electron_mass > 0.0 && dt_sub > 0.0 && J_prev !== nothing
    en_coll = nu_en !== nothing && nu_en > 0.0
    has_eta_h = eta_h !== nothing && eta_h > 0.0

    # Evaluate CGL divergence into work.cgl_pdiv FIRST while d_dx..d_extra[12] are free.
    pdiv = if cgl
        pd = work === nothing ? (similar(fields.Bz), similar(fields.Bz), similar(fields.Bz)) : cgl_workspace!(work, fields)
        if ND == 2
            cgl_pressure_divergence_2d!(
                pd[1], pd[2], pd[3], fields, basis, invs[1], invs[2];
                B0x = B0x, B0y = B0y, B0z = B0z, periodic = periodic, work = work
            )
        else
            cgl_pressure_divergence_3d!(
                pd[1], pd[2], pd[3], fields, basis, invs[1], invs[2], invs[3];
                B0x = B0x, B0y = B0y, B0z = B0z, periodic = periodic, work = work
            )
        end
        pd
    else
        nothing
    end

    if work === nothing
        dBz_dy = similar(fields.Bz)
        dBy_dz = ND == 3 ? similar(fields.By) : fields.n
        dBx_dz = ND == 3 ? similar(fields.Bx) : fields.n
        dBz_dx = similar(fields.Bz)
        dBy_dx = similar(fields.By)
        dBx_dy = similar(fields.Bx)
        dn_dx = similar(fields.n)
        dn_dy = similar(fields.n)
        dn_dz = ND == 3 ? similar(fields.n) : fields.n
    elseif ND == 2
        dBz_dy = work.d_dx
        dBy_dz = fields.n
        dBx_dz = fields.n
        dBz_dx = work.d_dy
        dBy_dx = work.d_dz
        dBx_dy = work.d_extra[1]
        dn_dx = work.d_extra[2]
        dn_dy = work.d_extra[3]
        dn_dz = fields.n
    else
        dBz_dy = work.d_dx
        dBy_dz = work.d_dy
        dBx_dz = work.d_dz
        dBz_dx = work.d_extra[1]
        dBy_dx = work.d_extra[2]
        dBx_dy = work.d_extra[3]
        dn_dx = work.d_extra[4]
        dn_dy = work.d_extra[5]
        dn_dz = work.d_extra[6]
    end

    px = _axis_periodic(periodic, Val(1))
    py = _axis_periodic(periodic, Val(2))
    pz = ND == 3 ? _axis_periodic(periodic, Val(3)) : true

    _spatial_derivative_gll_nd!(dBz_dy, fields.Bz, basis, invs[2], py, nd, Val(2))
    ND == 3 && _spatial_derivative_gll_nd!(dBy_dz, fields.By, basis, invs[3], pz, nd, Val(3))
    ND == 3 && _spatial_derivative_gll_nd!(dBx_dz, fields.Bx, basis, invs[3], pz, nd, Val(3))
    _spatial_derivative_gll_nd!(dBz_dx, fields.Bz, basis, invs[1], px, nd, Val(1))
    _spatial_derivative_gll_nd!(dBy_dx, fields.By, basis, invs[1], px, nd, Val(1))
    _spatial_derivative_gll_nd!(dBx_dy, fields.Bx, basis, invs[2], py, nd, Val(2))

    need_grad = if em === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
        true
    elseif em === :pe
        true
    elseif em === :isothermal || em === :inertial
        Te > 0.0
    else
        false
    end
    pe_model = em === :pe || em === :adiabatic
    if need_grad
        src = pe_model ? fields.Pe : fields.n
        _spatial_derivative_gll_nd!(dn_dx, src, basis, invs[1], px, nd, Val(1))
        _spatial_derivative_gll_nd!(dn_dy, src, basis, invs[2], py, nd, Val(2))
        ND == 3 && _spatial_derivative_gll_nd!(dn_dz, src, basis, invs[3], pz, nd, Val(3))
    end

    floor_val = FTF(n_floor)
    Te_val = FTF(Te)
    eta_val = FTF(eta)
    ubx = u_bulk === nothing ? fields.ux : u_bulk[1]
    uby = u_bulk === nothing ? fields.uy : u_bulk[2]
    ubz = u_bulk === nothing ? fields.uz : u_bulk[3]

    if !_use_native_cpu(fields.Ex, fields.n) && !(cgl || inertial || en_coll)
        ohm_device_nd!(
            fields, (ubx, uby, ubz), (B0x, B0y, B0z),
            (dBz_dy, dBy_dz, dBx_dz, dBz_dx, dBy_dx, dBx_dy), (dn_dx, dn_dy, dn_dz),
            floor_val, Te_val, eta_val, pe_model, nd
        )
        has_eta_h && _add_hyperresistivity_nd!(
            fields, dBz_dy, dBy_dz, dBx_dz, dBz_dx, dBy_dx, dBx_dy,
            basis, invs, eta_h, periodic, nd, work
        )
        return nothing
    end
    _f_Bx = fields.Bx; _f_By = fields.By; _f_Bz = fields.Bz
    _f_Ex = fields.Ex; _f_Ey = fields.Ey; _f_Ez = fields.Ez
    _f_n = fields.n
    _FT = _Conv{FTF}()
    zFT = zero(FTF)
    m_e = FTF(electron_mass)
    alpha_e = en_coll ? FTF(electron_mass * nu_en) : zFT
    unx = FTF(un[1]); uny = FTF(un[2]); unz = FTF(un[3])
    dtv = FTF(dt_sub)
    hb0x = B0x !== nothing
    hb0y = B0y !== nothing
    hb0z = B0z !== nothing
    _b0x = hb0x ? B0x : _f_n
    _b0y = hb0y ? B0y : _f_n
    _b0z = hb0z ? B0z : _f_n
    jpx = J_prev === nothing ? _f_n : J_prev[1]
    jpy = J_prev === nothing ? _f_n : J_prev[2]
    jpz = J_prev === nothing ? _f_n : J_prev[3]
    pdx = pdiv === nothing ? _f_n : pdiv[1]
    pdy = pdiv === nothing ? _f_n : pdiv[2]
    pdz = pdiv === nothing ? _f_n : pdiv[3]
    let _b0x = _b0x, _b0y = _b0y, _b0z = _b0z, jpx = jpx, jpy = jpy, jpz = jpz,
            _f_Bx = _f_Bx, _f_By = _f_By, _f_Bz = _f_Bz, _f_Ex = _f_Ex, _f_Ey = _f_Ey, _f_Ez = _f_Ez, _f_n = _f_n,
            dBx_dy = dBx_dy, dBx_dz = dBx_dz, dBy_dx = dBy_dx, dBy_dz = dBy_dz, dBz_dx = dBz_dx, dBz_dy = dBz_dy,
            dn_dx = dn_dx, dn_dy = dn_dy, dn_dz = dn_dz, pdx = pdx, pdy = pdy, pdz = pdz,
            ubx = ubx, uby = uby, ubz = ubz, _FT = _FT
        foreach_linear!(fields.Bx) do i
            local n_val, w_hall, ux, uy, uz, b0x_val, b0y_val, b0z_val, bx, by, bz, jx, jy, jz, e_in_x, e_in_y, e_in_z, inv_n, vxB_x, vxB_y, vxB_z, hall_x, hall_y, hall_z, pe_x, pe_y, pe_z, res_x, res_y, res_z
            n_val = _f_n[i]
            w_hall = n_val > zFT ? _FT(n_val / (n_val * n_val + floor_val)) : zFT

            ux = ubx[i]; uy = uby[i]; uz = ubz[i]

            b0x_val = hb0x ? _FT(_b0x[i]) : zFT
            b0y_val = hb0y ? _FT(_b0y[i]) : zFT
            b0z_val = hb0z ? _FT(_b0z[i]) : zFT

            bx = _f_Bx[i] + b0x_val
            by = _f_By[i] + b0y_val
            bz = _f_Bz[i] + b0z_val

            jx = ND == 3 ? (dBz_dy[i] - dBy_dz[i]) : dBz_dy[i]
            jy = ND == 3 ? (dBx_dz[i] - dBz_dx[i]) : -dBz_dx[i]
            jz = dBy_dx[i] - dBx_dy[i]

            e_in_x = zFT; e_in_y = zFT; e_in_z = zFT
            if inertial
                inv_n = inv(max(n_val, floor_val))
                e_in_x = m_e * inv_n * (jx - jpx[i]) / dtv
                e_in_y = m_e * inv_n * (jy - jpy[i]) / dtv
                e_in_z = m_e * inv_n * (jz - jpz[i]) / dtv
                jpx[i] = jx; jpy[i] = jy; jpz[i] = jz
            end

            vxB_x = -(uy * bz - uz * by)
            vxB_y = -(uz * bx - ux * bz)
            vxB_z = -(ux * by - uy * bx)

            hall_x = (jy * bz - jz * by) * w_hall
            hall_y = (jz * bx - jx * bz) * w_hall
            hall_z = (jx * by - jy * bx) * w_hall

            if cgl
                pe_x = -pdx[i] * w_hall
                pe_y = -pdy[i] * w_hall
                pe_z = -pdz[i] * w_hall
            elseif pe_model
                pe_x = -dn_dx[i] * w_hall
                pe_y = -dn_dy[i] * w_hall
                pe_z = ND == 3 ? -dn_dz[i] * w_hall : zFT
            else
                pe_x = Te_val > zFT ? -Te_val * dn_dx[i] * w_hall : zFT
                pe_y = Te_val > zFT ? -Te_val * dn_dy[i] * w_hall : zFT
                pe_z = (ND == 3 && Te_val > zFT) ? -Te_val * dn_dz[i] * w_hall : zFT
            end

            res_x = eta_val * jx
            res_y = eta_val * jy
            res_z = eta_val * jz

            if en_coll
                _f_Ex[i] = vxB_x + hall_x + pe_x + res_x + e_in_x - alpha_e * ((ux - jx * w_hall) - unx)
                _f_Ey[i] = vxB_y + hall_y + pe_y + res_y + e_in_y - alpha_e * ((uy - jy * w_hall) - uny)
                _f_Ez[i] = vxB_z + hall_z + pe_z + res_z + e_in_z - alpha_e * ((uz - jz * w_hall) - unz)
            else
                _f_Ex[i] = vxB_x + hall_x + pe_x + res_x + e_in_x
                _f_Ey[i] = vxB_y + hall_y + pe_y + res_y + e_in_y
                _f_Ez[i] = vxB_z + hall_z + pe_z + res_z + e_in_z
            end
        end
    end
    if has_eta_h
        _add_hyperresistivity_nd!(
            fields, dBz_dy, dBy_dz, dBx_dz, dBz_dx, dBy_dx, dBx_dy,
            basis, invs, eta_h, periodic, nd, work
        )
    end
    return nothing
end

"""
    compute_ohm_electric_field_2d!(fields, basis, dx_inv, dy_inv; Te=0.0, gamma_e=5/3,
                                   eta=0.0, eta_h=0.0, n_floor=1e-4, periodic=true,
                                   electron_model=:isothermal, electron_mass=0.0, nu_en=0.0,
                                   un=(0,0,0), work=nothing)

Compute 2D Generalized Ohm's Law:
`E = - u_i × B + (J × B) / n - ∇P_e / n + η J - η_H ∇²J - α_e (u_e - u_n)`
with 2D curl `J = (∂Bz/∂y, -∂Bz/∂x, ∂By/∂x - ∂Bx/∂y)`, `α_e = m_e ν_en`, optional
hyper-resistivity `η_H >= 0` (damping grid-scale whistlers as `-η_H ∇⁴B`), and smooth vacuum
regularization `w_hall = n / (n^2 + n_floor)` on Hall, pressure, and drag terms.
"""
compute_ohm_electric_field_2d!(
    fields::HybridFields2D{FTF}, basis::GLLBasis, dx_inv::Real, dy_inv::Real; kwargs...
) where {FTF} = _compute_ohm_nd!(fields, basis, (dx_inv, dy_inv), Val(2); kwargs...)

"""
    compute_ohm_electric_field_3d!(fields, basis, dx_inv, dy_inv, dz_inv; Te=0.0, gamma_e=5/3,
                                   eta=0.0, eta_h=0.0, n_floor=1e-4, periodic=true, B0x=nothing,
                                   B0y=nothing, B0z=nothing, electron_model=:isothermal,
                                   electron_mass=0.0, nu_en=0.0, un=(0,0,0), work=nothing)

Compute 3D Generalized Ohm's Law:
`E = - u_i × B_tot + (J × B_tot) / n - ∇P_e / n + η J - η_H ∇²J - α_e (u_e - u_n)`
with 3D curl `J = (∂Bz/∂y - ∂By/∂z, ∂Bx/∂z - ∂Bz/∂x, ∂By/∂x - ∂Bx/∂y)`, `α_e = m_e ν_en`,
optional hyper-resistivity `η_H >= 0`, and smooth vacuum regularization
`w_hall = n / (n^2 + n_floor)` on Hall, pressure, and drag terms.
"""
compute_ohm_electric_field_3d!(
    fields::HybridFields3D{FTF}, basis::GLLBasis, dx_inv::Real, dy_inv::Real, dz_inv::Real; kwargs...
) where {FTF} = _compute_ohm_nd!(fields, basis, (dx_inv, dy_inv, dz_inv), Val(3); kwargs...)

# ==============================================================================
# Faraday(-GLM) RHS & Electron Inertia Helmholtz (1D / 2D / 3D)
# ==============================================================================

"""
    faraday_rhs!(dBy, dBz, Ez, Ey, basis, dx_inv; periodic=true)

Evaluate Faraday's law RHS:
`∂By/∂t = ∂Ez/∂x`, `∂Bz/∂t = -∂Ey/∂x`.
"""
function faraday_rhs!(
        dBy::AbstractMatrix{FTF},
        dBz::AbstractMatrix{FTF},
        Ez::AbstractMatrix{FTF},
        Ey::AbstractMatrix{FTF},
        basis::GLLBasis,
        dx_inv::Real;
        periodic::Bool = true
    ) where {FTF}
    spatial_derivative_gll!(dBy, Ez, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(dBz, Ey, basis, dx_inv; periodic = periodic)
    dBz .= .-dBz
    return nothing
end

function _faraday_glm_rhs_nd!(
        dBx::AbstractArray{FTF},
        dBy::AbstractArray{FTF},
        dBz::AbstractArray{FTF},
        dpsi::AbstractArray{FTF},
        fields::HybridFields{ND, FTF},
        basis::GLLBasis,
        grid::PhaseGrid{ND},
        periodic::NTuple{ND, Bool},
        work::Union{Nothing, StepWorkspace}
    ) where {ND, FTF}
    nd = Val(ND)
    px = _axis_periodic(periodic, Val(1))
    py = _axis_periodic(periodic, Val(2))
    pz = ND == 3 ? _axis_periodic(periodic, Val(3)) : true
    if work === nothing
        dEz_dy = similar(fields.Ez)
        dEy_dz = ND == 3 ? similar(fields.Ey) : fields.Ey
        dEx_dz = ND == 3 ? similar(fields.Ex) : fields.Ex
        dEz_dx = similar(fields.Ez)
        dEy_dx = similar(fields.Ey)
        dEx_dy = similar(fields.Ex)
        dpsi_dx = similar(fields.psi)
        dpsi_dy = similar(fields.psi)
        dpsi_dz = ND == 3 ? similar(fields.psi) : fields.psi
        dBx_dx = similar(fields.Bx)
        dBy_dy = similar(fields.By)
        dBz_dz = ND == 3 ? similar(fields.Bz) : fields.Bz
    elseif ND == 2
        dEz_dy = work.d_dx; dEz_dx = work.d_dy; dEx_dy = work.d_dz
        dEy_dx = work.d_extra[1]; dpsi_dx = work.d_extra[2]; dpsi_dy = work.d_extra[3]
        dBx_dx = work.d_extra[4]; dBy_dy = work.d_extra[5]
        dEy_dz = fields.Ey; dEx_dz = fields.Ex; dpsi_dz = fields.psi; dBz_dz = fields.Bz
    else
        dEz_dy = work.d_dx; dEy_dz = work.d_dy; dEx_dz = work.d_dz
        dEz_dx = work.d_extra[1]; dEy_dx = work.d_extra[2]; dEx_dy = work.d_extra[3]
        dpsi_dx = work.d_extra[4]; dpsi_dy = work.d_extra[5]; dpsi_dz = work.d_extra[6]
        dBx_dx = work.d_extra[7]; dBy_dy = work.d_extra[8]; dBz_dz = work.d_extra[9]
    end

    _spatial_derivative_gll_nd!(dEz_dy, fields.Ez, basis, grid.dy_inv, py, nd, Val(2))
    ND == 3 && _spatial_derivative_gll_nd!(dEy_dz, fields.Ey, basis, grid.dz_inv, pz, nd, Val(3))
    ND == 3 && _spatial_derivative_gll_nd!(dEx_dz, fields.Ex, basis, grid.dz_inv, pz, nd, Val(3))
    _spatial_derivative_gll_nd!(dEz_dx, fields.Ez, basis, grid.dx_inv, px, nd, Val(1))
    _spatial_derivative_gll_nd!(dEx_dy, fields.Ex, basis, grid.dy_inv, py, nd, Val(2))
    _spatial_derivative_gll_nd!(dEy_dx, fields.Ey, basis, grid.dx_inv, px, nd, Val(1))

    _spatial_derivative_gll_nd!(dpsi_dx, fields.psi, basis, grid.dx_inv, px, nd, Val(1))
    _spatial_derivative_gll_nd!(dpsi_dy, fields.psi, basis, grid.dy_inv, py, nd, Val(2))
    ND == 3 && _spatial_derivative_gll_nd!(dpsi_dz, fields.psi, basis, grid.dz_inv, pz, nd, Val(3))

    _spatial_derivative_gll_nd!(dBx_dx, fields.Bx, basis, grid.dx_inv, px, nd, Val(1))
    _spatial_derivative_gll_nd!(dBy_dy, fields.By, basis, grid.dy_inv, py, nd, Val(2))
    ND == 3 && _spatial_derivative_gll_nd!(dBz_dz, fields.Bz, basis, grid.dz_inv, pz, nd, Val(3))

    ch2 = FTF(grid.ch^2)
    damping = FTF(grid.ch^2 / (grid.cp^2 + 1.0e-12))

    if ND == 2
        @. dBx = -dEz_dy - dpsi_dx
        @. dBy = dEz_dx - dpsi_dy
        @. dBz = dEx_dy - dEy_dx
        @. dpsi = -ch2 * (dBx_dx + dBy_dy) - damping * fields.psi
    else
        @. dBx = -(dEz_dy - dEy_dz) - dpsi_dx
        @. dBy = -(dEx_dz - dEz_dx) - dpsi_dy
        @. dBz = -(dEy_dx - dEx_dy) - dpsi_dz
        @. dpsi = -ch2 * (dBx_dx + dBy_dy + dBz_dz) - damping * fields.psi
    end
    return nothing
end

"""
    faraday_glm_rhs_2d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic=true)

Evaluate 2D Faraday's Law with Hyperbolic Divergence Cleaning (Dedner et al. GLM):
`∂Bx/∂t = -∂Ez/∂y - ∂ψ/∂x`, `∂By/∂t = ∂Ez/∂x - ∂ψ/∂y`, `∂Bz/∂t = ∂Ex/∂y - ∂Ey/∂x`,
`∂ψ/∂t = -c_h² (∂Bx/∂x + ∂By/∂y) - (c_h² / c_p²) ψ`.
"""
faraday_glm_rhs_2d!(
    dBx::AbstractArray{FTF, 4}, dBy::AbstractArray{FTF, 4},
    dBz::AbstractArray{FTF, 4}, dpsi::AbstractArray{FTF, 4},
    fields::HybridFields2D{FTF}, basis::GLLBasis, grid::PhaseGrid2D3V;
    periodic = true, work::Union{Nothing, StepWorkspace} = nothing
) where {FTF} = _faraday_glm_rhs_nd!(dBx, dBy, dBz, dpsi, fields, basis, grid, _norm_periodic(periodic, Val(2)), work)

"""
    faraday_glm_rhs_3d!(dBx, dBy, dBz, dpsi, fields, basis, grid; periodic=true)

Evaluate 3D Faraday's Law with Hyperbolic Divergence Cleaning (Dedner et al. GLM).
"""
faraday_glm_rhs_3d!(
    dBx::AbstractArray{FTF, 6}, dBy::AbstractArray{FTF, 6},
    dBz::AbstractArray{FTF, 6}, dpsi::AbstractArray{FTF, 6},
    fields::HybridFields3D{FTF}, basis::GLLBasis, grid::PhaseGrid3D3V;
    periodic = true, work::Union{Nothing, StepWorkspace} = nothing
) where {FTF} = _faraday_glm_rhs_nd!(dBx, dBy, dBz, dpsi, fields, basis, grid, _norm_periodic(periodic, Val(3)), work)

function _w_dot_1d(u::AbstractMatrix{FTF}, v::AbstractMatrix{FTF}, w) where {FTF}
    if !_use_native_cpu(u, v)
        P = size(u, 1)
        wt = similar(u, P, 1)
        copyto!(wt, reshape(FTF[FTF(w[α]) for α in 1:P], P, 1))
        return FTF(sum(wt .* u .* v))
    end
    s = zero(FTF)
    @inbounds for ix in axes(u, 2), α in axes(u, 1)
        s += FTF(w[α]) * u[α, ix] * v[α, ix]
    end
    return s
end

"""
    _solve_inertial_helmholtz_1d!(dBy, dBz, fields, basis, dx_inv, electron_mass, n_floor; periodic=true)

Solve the 1D electron-inertia Helmholtz system
    (I - D_x (m_e / n) D_x) dB_⊥ = RHS_0
using W-inner-product Conjugate Gradient, and update `fields.Ey`, `fields.Ez`
with the inertial contribution `+(m_e / n) ∂_t J`.
"""
@noinline function _solve_inertial_helmholtz_1d!(
        dBy::AbstractMatrix{FTF},
        dBz::AbstractMatrix{FTF},
        fields::HybridFields1D{FTF},
        basis::GLLBasis,
        dx_inv::Real,
        electron_mass::Real,
        n_floor::Real;
        periodic::Bool = true,
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {FTF}
    me = FTF(electron_mass)
    nf = FTF(n_floor)
    coef, tmp1, tmp2, r, p, Ap = work === nothing ?
        (similar(dBy), similar(dBy), similar(dBy), similar(dBy), similar(dBy), similar(dBy)) :
        (work.d_dx, work.d_dy, work.d_dz, work.d_extra[1], work.d_extra[2], work.d_extra[3])
    @. coef = me / max(fields.n, nf)
    w = basis.w

    function apply_A!(out, u)
        spatial_derivative_gll!(tmp1, u, basis, dx_inv; periodic = periodic)
        @. tmp1 *= coef
        spatial_derivative_gll!(tmp2, tmp1, basis, dx_inv; periodic = periodic)
        @. out = u - tmp2
        return nothing
    end

    for rhs_sol in (dBy, dBz)
        apply_A!(Ap, rhs_sol)
        @. r = rhs_sol - Ap
        copyto!(p, r)
        rsold = _w_dot_1d(r, r, w)
        for _ in 1:64
            rsold <= FTF(1.0e-26) && break
            apply_A!(Ap, p)
            pAp = _w_dot_1d(p, Ap, w)
            pAp <= zero(FTF) && break
            alpha = rsold / pAp
            @. rhs_sol = rhs_sol + alpha * p
            @. r = r - alpha * Ap
            rsnew = _w_dot_1d(r, r, w)
            rsnew <= FTF(1.0e-26) && break
            @. p = r + (rsnew / rsold) * p
            rsold = rsnew
        end
    end

    spatial_derivative_gll!(tmp1, dBz, basis, dx_inv; periodic = periodic)
    spatial_derivative_gll!(tmp2, dBy, basis, dx_inv; periodic = periodic)
    @. fields.Ey -= coef * tmp1
    @. fields.Ez += coef * tmp2
    return nothing
end

function _w_dot_nd(
        ux::AbstractArray{FTF, 4}, uy::AbstractArray{FTF, 4}, uz::AbstractArray{FTF, 4},
        vx::AbstractArray{FTF, 4}, vy::AbstractArray{FTF, 4}, vz::AbstractArray{FTF, 4},
        w, ::Val{2}
    ) where {FTF}
    if !_use_native_cpu(ux, vx)
        P = size(ux, 1)
        wt_host = FTF[FTF(w[ax]) * FTF(w[ay]) for ax in 1:P, ay in 1:P]
        wt = similar(ux, P, P, 1, 1)
        copyto!(wt, reshape(wt_host, P, P, 1, 1))
        return FTF(sum(wt .* (ux .* vx .+ uy .* vy .+ uz .* vz)))
    end
    s = zero(FTF)
    @inbounds for iy in axes(ux, 4), ix in axes(ux, 3), ay in axes(ux, 2)
        wy = FTF(w[ay])
        for ax in axes(ux, 1)
            wt = FTF(w[ax]) * wy
            s += wt * (
                ux[ax, ay, ix, iy] * vx[ax, ay, ix, iy] +
                    uy[ax, ay, ix, iy] * vy[ax, ay, ix, iy] +
                    uz[ax, ay, ix, iy] * vz[ax, ay, ix, iy]
            )
        end
    end
    return s
end

function _w_dot_nd(
        ux::AbstractArray{FTF, 6}, uy::AbstractArray{FTF, 6}, uz::AbstractArray{FTF, 6},
        vx::AbstractArray{FTF, 6}, vy::AbstractArray{FTF, 6}, vz::AbstractArray{FTF, 6},
        w, ::Val{3}
    ) where {FTF}
    if !_use_native_cpu(ux, vx)
        P = size(ux, 1)
        wt_host = FTF[FTF(w[ax]) * FTF(w[ay]) * FTF(w[az]) for ax in 1:P, ay in 1:P, az in 1:P]
        wt = similar(ux, P, P, P, 1, 1, 1)
        copyto!(wt, reshape(wt_host, P, P, P, 1, 1, 1))
        return FTF(sum(wt .* (ux .* vx .+ uy .* vy .+ uz .* vz)))
    end
    s = zero(FTF)
    @inbounds for iz in axes(ux, 6), iy in axes(ux, 5), ix in axes(ux, 4), az in axes(ux, 3)
        wz = FTF(w[az])
        for ay in axes(ux, 2)
            wyz = FTF(w[ay]) * wz
            for ax in axes(ux, 1)
                wt = FTF(w[ax]) * wyz
                s += wt * (
                    ux[ax, ay, az, ix, iy, iz] * vx[ax, ay, az, ix, iy, iz] +
                        uy[ax, ay, az, ix, iy, iz] * vy[ax, ay, az, ix, iy, iz] +
                        uz[ax, ay, az, ix, iy, iz] * vz[ax, ay, az, ix, iy, iz]
                )
            end
        end
    end
    return s
end

function _curl_nd!(
        cx, cy, cz, ux, uy, uz,
        d1, d2, d3, d4, d5, d6,
        basis::GLLBasis, invs, per, nd::Val{ND}
    ) where {ND}
    px = _axis_periodic(per, Val(1))
    py = _axis_periodic(per, Val(2))
    if ND == 2
        _spatial_derivative_gll_nd!(cx, uz, basis, invs[2], py, nd, Val(2))
        _spatial_derivative_gll_nd!(cy, uz, basis, invs[1], px, nd, Val(1))
        _spatial_derivative_gll_nd!(d1, uy, basis, invs[1], px, nd, Val(1))
        _spatial_derivative_gll_nd!(d2, ux, basis, invs[2], py, nd, Val(2))
        let cy = cy, cz = cz, d1 = d1, d2 = d2
            foreach_linear!(cx) do i
                cy[i] = -cy[i]
                cz[i] = d1[i] - d2[i]
            end
        end
    else
        pz = _axis_periodic(per, Val(3))
        _spatial_derivative_gll_nd!(d1, uz, basis, invs[2], py, nd, Val(2))
        _spatial_derivative_gll_nd!(d2, uy, basis, invs[3], pz, nd, Val(3))
        _spatial_derivative_gll_nd!(d3, ux, basis, invs[3], pz, nd, Val(3))
        _spatial_derivative_gll_nd!(d4, uz, basis, invs[1], px, nd, Val(1))
        _spatial_derivative_gll_nd!(d5, uy, basis, invs[1], px, nd, Val(1))
        _spatial_derivative_gll_nd!(d6, ux, basis, invs[2], py, nd, Val(2))
        let cx = cx, cy = cy, cz = cz, d1 = d1, d2 = d2, d3 = d3, d4 = d4, d5 = d5, d6 = d6
            foreach_linear!(cx) do i
                cx[i] = d1[i] - d2[i]
                cy[i] = d3[i] - d4[i]
                cz[i] = d5[i] - d6[i]
            end
        end
    end
    return nothing
end

function _apply_helmholtz_A_nd!(
        ox, oy, oz, ux, uy, uz,
        cx, cy, cz, d1, d2, d3, d4, d5, d6,
        n_arr, me::FTF, nf::FTF, basis::GLLBasis, invs, per, nd::Val{ND}
    ) where {ND, FTF}
    _curl_nd!(cx, cy, cz, ux, uy, uz, d1, d2, d3, d4, d5, d6, basis, invs, per, nd)
    let cx = cx, cy = cy, cz = cz, n_arr = n_arr
        foreach_linear!(cx) do i
            local c
            c = me / max(n_arr[i], nf)
            cx[i] *= c
            cy[i] *= c
            cz[i] *= c
        end
    end
    _curl_nd!(ox, oy, oz, cx, cy, cz, d1, d2, d3, d4, d5, d6, basis, invs, per, nd)
    let ox = ox, oy = oy, oz = oz, ux = ux, uy = uy, uz = uz
        foreach_linear!(ox) do i
            ox[i] += ux[i]
            oy[i] += uy[i]
            oz[i] += uz[i]
        end
    end
    return nothing
end

function _cg_inertial_helmholtz_nd!(
        dBx, dBy, dBz, fields, basis, invs, me::FTF, nf::FTF, per, nd::Val{ND},
        rx, ry, rz, px, py, pz, Apx, Apy, Apz, cx, cy, cz, d1, d2, d3, d4, d5, d6
    ) where {ND, FTF}
    n_arr = fields.n
    w = basis.w

    # Initial guess x0 = RHS_0 (stored in dBx, dBy, dBz)
    _apply_helmholtz_A_nd!(
        Apx, Apy, Apz, dBx, dBy, dBz,
        cx, cy, cz, d1, d2, d3, d4, d5, d6, n_arr, me, nf, basis, invs, per, nd
    )
    let rx = rx, ry = ry, rz = rz, px = px, py = py, pz = pz,
            dBx = dBx, dBy = dBy, dBz = dBz, Apx = Apx, Apy = Apy, Apz = Apz
        foreach_linear!(rx) do i
            rx[i] = dBx[i] - Apx[i]
            ry[i] = dBy[i] - Apy[i]
            rz[i] = dBz[i] - Apz[i]
            px[i] = rx[i]
            py[i] = ry[i]
            pz[i] = rz[i]
        end
    end
    rsold = _w_dot_nd(rx, ry, rz, rx, ry, rz, w, nd)
    tol_sq = FTF(1.0e-26) * max(one(FTF), _w_dot_nd(dBx, dBy, dBz, dBx, dBy, dBz, w, nd))
    for _ in 1:128
        rsold <= tol_sq && break
        _apply_helmholtz_A_nd!(
            Apx, Apy, Apz, px, py, pz,
            cx, cy, cz, d1, d2, d3, d4, d5, d6, n_arr, me, nf, basis, invs, per, nd
        )
        pAp = _w_dot_nd(px, py, pz, Apx, Apy, Apz, w, nd)
        pAp <= zero(FTF) && break
        alpha = rsold / pAp
        let dBx = dBx, dBy = dBy, dBz = dBz, rx = rx, ry = ry, rz = rz,
                px = px, py = py, pz = pz, Apx = Apx, Apy = Apy, Apz = Apz
            foreach_linear!(dBx) do i
                dBx[i] += alpha * px[i]
                dBy[i] += alpha * py[i]
                dBz[i] += alpha * pz[i]
                rx[i] -= alpha * Apx[i]
                ry[i] -= alpha * Apy[i]
                rz[i] -= alpha * Apz[i]
            end
        end
        rsnew = _w_dot_nd(rx, ry, rz, rx, ry, rz, w, nd)
        rsnew <= tol_sq && break
        beta = rsnew / rsold
        let px = px, py = py, pz = pz, rx = rx, ry = ry, rz = rz
            foreach_linear!(px) do i
                px[i] = rx[i] + beta * px[i]
                py[i] = ry[i] + beta * py[i]
                pz[i] = rz[i] + beta * pz[i]
            end
        end
        rsold = rsnew
    end

    # Update E += (m_e / n) * (∇ × dB)
    _curl_nd!(cx, cy, cz, dBx, dBy, dBz, d1, d2, d3, d4, d5, d6, basis, invs, per, nd)
    Ex, Ey, Ez = fields.Ex, fields.Ey, fields.Ez
    let Ex = Ex, Ey = Ey, Ez = Ez, cx = cx, cy = cy, cz = cz, n_arr = n_arr
        foreach_linear!(Ex) do i
            local c
            c = me / max(n_arr[i], nf)
            Ex[i] += c * cx[i]
            Ey[i] += c * cy[i]
            Ez[i] += c * cz[i]
        end
    end
    return nothing
end

"""
    _solve_inertial_helmholtz_nd!(dBx, dBy, dBz, fields, basis, invs, electron_mass, n_floor, per, Val(ND); work=nothing)

Solve the 2D/3D vector electron-inertia Helmholtz system
    (I + ∇ × ((m_e / n) ∇ ×)) dB = RHS_0
using W-inner-product Conjugate Gradient (strictly SPD for periodic SBP-SAT curl),
and update `fields.Ex, Ey, Ez` with the inertial contribution `+(m_e / n) (∇ × dB)`.
"""
@noinline function _solve_inertial_helmholtz_nd!(
        dBx::AbstractArray{FTF},
        dBy::AbstractArray{FTF},
        dBz::AbstractArray{FTF},
        fields::HybridFields{ND, FTF},
        basis::GLLBasis,
        invs,
        electron_mass::Real,
        n_floor::Real,
        per,
        nd::Val{ND};
        work::Union{Nothing, StepWorkspace} = nothing
    ) where {ND, FTF}
    me = FTF(electron_mass)
    nf = FTF(n_floor)

    if work === nothing
        rx = similar(dBx); ry = similar(dBy); rz = similar(dBz)
        px = similar(dBx); py = similar(dBy); pz = similar(dBz)
        Apx = similar(dBx); Apy = similar(dBy); Apz = similar(dBz)
        cx = similar(dBx); cy = similar(dBy); cz = similar(dBz)
        d1 = similar(dBx); d2 = similar(dBy)
        d3 = ND == 3 ? similar(dBx) : d1
        d4 = ND == 3 ? similar(dBx) : d2
        d5 = ND == 3 ? similar(dBx) : d1
        d6 = ND == 3 ? similar(dBx) : d2
        return _cg_inertial_helmholtz_nd!(
            dBx, dBy, dBz, fields, basis, invs, me, nf, per, nd,
            rx, ry, rz, px, py, pz, Apx, Apy, Apz, cx, cy, cz, d1, d2, d3, d4, d5, d6
        )
    end

    # 18 scratch slots: work.d_dx, d_dy, d_dz, d_extra[1..12] (15) + work.J_prev[1..3] (3)
    jws = inertia_workspace!(work, fields)
    d1, d2 = work.d_extra[7], work.d_extra[8]
    return _cg_inertial_helmholtz_nd!(
        dBx, dBy, dBz, fields, basis, invs, me, nf, per, nd,
        jws[1], jws[2], jws[3],
        work.d_dx, work.d_dy, work.d_dz,
        work.d_extra[1], work.d_extra[2], work.d_extra[3],
        work.d_extra[4], work.d_extra[5], work.d_extra[6],
        d1, d2,
        ND == 3 ? work.d_extra[9] : d1,
        ND == 3 ? work.d_extra[10] : d2,
        ND == 3 ? work.d_extra[11] : d1,
        ND == 3 ? work.d_extra[12] : d2
    )
end

# ==============================================================================
# Subcycled Faraday + Ohm Time Advancement (1D / 2D / 3D)
# ==============================================================================

# ==============================================================================
# Matrix-Free Newton–Krylov Implicit Midpoint Hall–Faraday–GLM Solver
# ==============================================================================

struct _FaradayJFNKOp{F, FT, V <: AbstractVector{FT}}
    n::Int
    eval_rhs!::F
    y_mid::V
    r_mid::V
    y_pert::V
    r_pert::V
    half_dt::FT
    norm_y::FT
end

Base.size(op::_FaradayJFNKOp) = (op.n, op.n)
Base.size(op::_FaradayJFNKOp, d::Int) = (d == 1 || d == 2) ? op.n : 1
Base.eltype(::_FaradayJFNKOp{F, FT}) where {F, FT} = FT

function LinearAlgebra.mul!(w::AbstractVector{FT}, op::_FaradayJFNKOp{F, FT}, v::AbstractVector{FT}) where {F, FT}
    nv = norm(v)
    if nv == zero(FT)
        fill!(w, zero(FT))
        return w
    end
    eps_fd = sqrt(eps(FT)) * (one(FT) + op.norm_y) / nv
    inv_eps = op.half_dt / eps_fd
    y_mid = op.y_mid
    y_pert = op.y_pert
    @. y_pert = y_mid + eps_fd * v
    op.eval_rhs!(op.r_pert, y_pert)
    r_mid = op.r_mid
    r_pert = op.r_pert
    @. w = v - inv_eps * (r_pert - r_mid)
    return w
end

function _implicit_midpoint_jfnk!(
        eval_rhs!, y0::AbstractVector{FT}, dt_sub::FT;
        newton_max::Int = 8,
        newton_rtol::Real = 1.0e-10,
        newton_atol::Real = 1.0e-12,
        gmres_rtol::Real = 1.0e-8
    ) where {FT}
    n = length(y0)
    half_dt = FT(0.5) * dt_sub
    y_mid = copy(y0)
    r_mid = similar(y0)
    y_pert = similar(y0)
    r_pert = similar(y0)
    neg_g = similar(y0)

    norm_y0 = norm(y0)
    g0_norm = zero(FT)
    rtol_f = FT(newton_rtol)
    atol_f = FT(newton_atol)
    g_rtol_f = FT(gmres_rtol)
    itmax_gmres = min(n, 200)
    mem_gmres = min(n, 40)

    for iter in 1:newton_max
        eval_rhs!(r_mid, y_mid)
        @. neg_g = -(y_mid - y0 - half_dt * r_mid)
        gnorm = norm(neg_g)
        if iter == 1
            g0_norm = gnorm
        end
        tol = atol_f + rtol_f * max(norm_y0, g0_norm, one(FT))
        if gnorm <= tol
            break
        end
        op = _FaradayJFNKOp(n, eval_rhs!, y_mid, r_mid, y_pert, r_pert, half_dt, norm(y_mid))
        dy, _ = _krylov_gmres(op, neg_g; atol = FT(1.0e-14), rtol = g_rtol_f, itmax = itmax_gmres, memory = mem_gmres)
        @. y_mid += dy
    end

    # y_new = 2 * y_mid - y0 (overwrite y0 in-place)
    @. y0 = FT(2) * y_mid - y0
    return y0
end

@noinline function _solve_fields_implicit_1d!(
        fields::HybridFields1D{FTF}, basis::GLLBasis, dx_inv::Real, dt_macro::Real,
        n_sub::Int, dBy, dBz;
        Te, eta, eta_h, upwind_fields, upwind_floor, upwind_alpha_w, n_floor, periodic,
        B0_arr, post_stage_callback!, electron_model, gamma_e, electron_mass, nu_en, un,
        work, u_bulk
    ) where {FTF}
    dt_sub = FTF(dt_macro / n_sub)
    inertial = electron_model === :inertial && electron_mass > 0.0
    ohm_model = inertial ? :isothermal : electron_model
    n1 = length(fields.By)
    y0 = similar(fields.By, FTF, 2 * n1)
    use_host = _use_native_cpu(fields.By, fields.Bz, fields.Ex)

    eval_rhs! = function (r::AbstractVector{FTF}, y::AbstractVector{FTF})
        copyto!(fields.By, 1, y, 1, n1)
        copyto!(fields.Bz, 1, y, n1 + 1, n1)
        compute_ohm_electric_field!(
            fields, basis, dx_inv;
            Te = Te, eta = eta, eta_h = eta_h, n_floor = n_floor, periodic = periodic, B0_arr = B0_arr,
            work = work, electron_model = ohm_model, gamma_e = gamma_e,
            electron_mass = electron_mass, nu_en = nu_en, un = un,
            dt_sub = dt_sub, J_prev = nothing, u_bulk = u_bulk
        )
        post_stage_callback! === nothing || post_stage_callback!(fields)
        faraday_rhs!(dBy, dBz, fields.Ez, fields.Ey, basis, dx_inv; periodic = periodic)
        if upwind_fields
            add_upwind_faraday_1d!(
                dBy, dBz, fields, basis, dx_inv;
                periodic = periodic, Te = Te, gamma_e = gamma_e, n_floor = n_floor,
                electron_model = ohm_model, B0_arr = B0_arr, u_bulk = u_bulk,
                phi_floor = upwind_floor, alpha_w = upwind_alpha_w, use_host = use_host
            )
        end
        inertial && _solve_inertial_helmholtz_1d!(
            dBy, dBz, fields, basis, dx_inv, electron_mass, n_floor; periodic = periodic, work = work
        )
        copyto!(r, 1, dBy, 1, n1)
        copyto!(r, n1 + 1, dBz, 1, n1)
        return r
    end

    for _ in 1:n_sub
        copyto!(y0, 1, fields.By, 1, n1)
        copyto!(y0, n1 + 1, fields.Bz, 1, n1)
        _implicit_midpoint_jfnk!(eval_rhs!, y0, dt_sub)
        copyto!(fields.By, 1, y0, 1, n1)
        copyto!(fields.Bz, 1, y0, n1 + 1, n1)
        post_stage_callback! === nothing || post_stage_callback!(fields)
    end

    compute_ohm_electric_field!(
        fields, basis, dx_inv;
        Te = Te, eta = eta, eta_h = eta_h, n_floor = n_floor, periodic = periodic, B0_arr = B0_arr,
        work = work, electron_model = ohm_model, gamma_e = gamma_e,
        electron_mass = electron_mass, nu_en = nu_en, un = un,
        dt_sub = dt_sub, J_prev = nothing, u_bulk = u_bulk
    )
    if inertial
        faraday_rhs!(dBy, dBz, fields.Ez, fields.Ey, basis, dx_inv; periodic = periodic)
        _solve_inertial_helmholtz_1d!(
            dBy, dBz, fields, basis, dx_inv, electron_mass, n_floor; periodic = periodic, work = work
        )
    end
    post_stage_callback! === nothing || post_stage_callback!(fields)
    return nothing
end

@noinline function _solve_fields_implicit_nd!(
        fields::HybridFields{ND, FTF}, basis::GLLBasis, grid::PhaseGrid{ND}, dt_macro::Real,
        n_sub::Int, dBx, dBy, dBz, dpsi, per;
        Te, eta, eta_h, upwind_fields, upwind_floor, upwind_alpha_w, upwind_iso_alpha, n_floor,
        B0x, B0y, B0z, post_stage_callback!, electron_model, gamma_e, electron_mass, nu_en, un,
        work, u_bulk
    ) where {ND, FTF}
    dt_sub = FTF(dt_macro / n_sub)
    inertial = electron_model === :inertial && electron_mass > 0.0
    ohm_model = inertial ? :isothermal : electron_model
    invs = ND == 3 ? (grid.dx_inv, grid.dy_inv, grid.dz_inv) : (grid.dx_inv, grid.dy_inv)
    n1 = length(fields.Bx)
    y0 = similar(fields.Bx, FTF, 4 * n1)
    use_host = _use_native_cpu(fields.Bx, fields.By, fields.Bz, fields.psi)

    eval_rhs! = function (r::AbstractVector{FTF}, y::AbstractVector{FTF})
        copyto!(fields.Bx, 1, y, 1, n1)
        copyto!(fields.By, 1, y, n1 + 1, n1)
        copyto!(fields.Bz, 1, y, 2 * n1 + 1, n1)
        copyto!(fields.psi, 1, y, 3 * n1 + 1, n1)
        _compute_ohm_nd!(
            fields, basis, invs, Val(ND);
            Te = Te, eta = eta, eta_h = eta_h, n_floor = n_floor, periodic = per,
            B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = ohm_model,
            gamma_e = gamma_e, electron_mass = electron_mass, nu_en = nu_en, un = un,
            dt_sub = dt_sub, J_prev = nothing, u_bulk = u_bulk
        )
        post_stage_callback! === nothing || post_stage_callback!(fields)
        _faraday_glm_rhs_nd!(dBx, dBy, dBz, dpsi, fields, basis, grid, per, work)
        if upwind_fields
            add_upwind_faraday_nd!(
                dBx, dBy, dBz, fields, basis, grid;
                periodic = per, Te = Te, gamma_e = gamma_e, n_floor = n_floor,
                electron_model = ohm_model, B0x = B0x, B0y = B0y, B0z = B0z,
                u_bulk = u_bulk, phi_floor = upwind_floor, alpha_w = upwind_alpha_w,
                iso_alpha = upwind_iso_alpha, use_host = use_host
            )
        end
        inertial && _solve_inertial_helmholtz_nd!(
            dBx, dBy, dBz, fields, basis, invs, electron_mass, n_floor, per, Val(ND); work = work
        )
        copyto!(r, 1, dBx, 1, n1)
        copyto!(r, n1 + 1, dBy, 1, n1)
        copyto!(r, 2 * n1 + 1, dBz, 1, n1)
        copyto!(r, 3 * n1 + 1, dpsi, 1, n1)
        return r
    end

    for _ in 1:n_sub
        copyto!(y0, 1, fields.Bx, 1, n1)
        copyto!(y0, n1 + 1, fields.By, 1, n1)
        copyto!(y0, 2 * n1 + 1, fields.Bz, 1, n1)
        copyto!(y0, 3 * n1 + 1, fields.psi, 1, n1)
        _implicit_midpoint_jfnk!(eval_rhs!, y0, dt_sub)
        copyto!(fields.Bx, 1, y0, 1, n1)
        copyto!(fields.By, 1, y0, n1 + 1, n1)
        copyto!(fields.Bz, 1, y0, 2 * n1 + 1, n1)
        copyto!(fields.psi, 1, y0, 3 * n1 + 1, n1)
        post_stage_callback! === nothing || post_stage_callback!(fields)
    end

    _compute_ohm_nd!(
        fields, basis, invs, Val(ND);
        Te = Te, eta = eta, eta_h = eta_h, n_floor = n_floor, periodic = per,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = ohm_model,
        gamma_e = gamma_e, electron_mass = electron_mass, nu_en = nu_en, un = un,
        dt_sub = dt_sub, J_prev = nothing, u_bulk = u_bulk
    )
    if inertial
        _faraday_glm_rhs_nd!(dBx, dBy, dBz, dpsi, fields, basis, grid, per, work)
        _solve_inertial_helmholtz_nd!(
            dBx, dBy, dBz, fields, basis, invs, electron_mass, n_floor, per, Val(ND); work = work
        )
    end
    post_stage_callback! === nothing || post_stage_callback!(fields)
    return nothing
end

"""
    solve_fields_subcycled!(fields, basis, dx_inv, dt_macro; n_sub=5, field_solver=:explicit_rk3,
                            Te=0.0, eta=0.0, eta_h=0.0,
                            upwind_fields=true, upwind_floor=0.1, upwind_alpha_w=0.0,
                            n_floor=1e-4, periodic=true, B0_arr=nothing)

Subcycle Faraday's and Generalized Ohm's laws over macro step `dt_macro` using either explicit
SSP-RK3 (`field_solver = :explicit_rk3`, default) or A-stable 2nd-order matrix-free Newton–Krylov
implicit midpoint (`field_solver = :implicit_midpoint`) with `n_sub` steps.
Ion moments (n, u) remain frozen during the subcycling.
When `upwind_fields = true` (default), applies scale-selective DG upwind dissipation (transverse Rusanov
interface jump + element-local Legendre highest-mode damping modulated by a Persson–Peraire
smoothness sensor with floor `upwind_floor`, whistler-decoupled by default `upwind_alpha_w = 0`).
"""
@noinline function _solve_fields_explicit_general_1d!(
        fields::HybridFields1D{FTF}, basis::GLLBasis, dx_inv::Real, dt_sub::FTF, n_sub::Int,
        By0, Bz0, dBy, dBz;
        Te, eta, eta_h, upwind_fields, upwind_floor, upwind_alpha_w, n_floor, periodic,
        B0_arr, post_stage_callback!, electron_model, gamma_e, electron_mass, nu_en, un,
        work, u_bulk
    ) where {FTF}
    em = _unwrap_val(electron_model)
    inertial = em === :inertial
    J_prev = inertial ?
        (
            work === nothing ?
            (similar(fields.By), similar(fields.Bz), similar(fields.By)) :
            inertia_workspace!(work, fields)
        ) : nothing
    ohm_model = electron_model isa Val ?
        (inertial ? Val(:isothermal) : electron_model) :
        (inertial ? :isothermal : electron_model)

    for _ in 1:n_sub
        copyto!(By0, fields.By)
        copyto!(Bz0, fields.Bz)
        if inertial
            fill_current_density_1d!(
                J_prev[1], J_prev[2], J_prev[3], fields.Bx, By0, Bz0, basis, dx_inv;
                periodic = periodic
            )
        end

        for s in 1:3
            compute_ohm_electric_field!(
                fields, basis, dx_inv;
                Te = Te, eta = eta, eta_h = eta_h, n_floor = n_floor, periodic = periodic, B0_arr = B0_arr,
                work = work, electron_model = ohm_model, gamma_e = gamma_e,
                electron_mass = electron_mass, nu_en = nu_en, un = un,
                dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
            )
            post_stage_callback! === nothing || post_stage_callback!(fields)
            faraday_rhs!(dBy, dBz, fields.Ez, fields.Ey, basis, dx_inv; periodic = periodic)
            if upwind_fields
                add_upwind_faraday_1d!(
                    dBy, dBz, fields, basis, dx_inv;
                    periodic = periodic, Te = Te, gamma_e = gamma_e, n_floor = n_floor,
                    electron_model = ohm_model, B0_arr = B0_arr, u_bulk = u_bulk,
                    phi_floor = upwind_floor, alpha_w = upwind_alpha_w,
                    use_host = _use_native_cpu(dBy, fields.By)
                )
            end
            inertial && _solve_inertial_helmholtz_1d!(
                dBy, dBz, fields, basis, dx_inv, electron_mass, n_floor; periodic = periodic, work = work
            )
            if s == 1
                @. fields.By = By0 + dt_sub * dBy
                @. fields.Bz = Bz0 + dt_sub * dBz
            elseif s == 2
                @. fields.By = FTF(0.75) * By0 + FTF(0.25) * (fields.By + dt_sub * dBy)
                @. fields.Bz = FTF(0.75) * Bz0 + FTF(0.25) * (fields.Bz + dt_sub * dBz)
            else
                @. fields.By = FTF(1 / 3) * By0 + FTF(2 / 3) * (fields.By + dt_sub * dBy)
                @. fields.Bz = FTF(1 / 3) * Bz0 + FTF(2 / 3) * (fields.Bz + dt_sub * dBz)
            end
            post_stage_callback! === nothing || post_stage_callback!(fields)
        end
    end

    compute_ohm_electric_field!(
        fields, basis, dx_inv;
        Te = Te, eta = eta, eta_h = eta_h, n_floor = n_floor, periodic = periodic, B0_arr = B0_arr,
        work = work, electron_model = ohm_model, gamma_e = gamma_e,
        electron_mass = electron_mass, nu_en = nu_en, un = un,
        dt_sub = dt_sub, J_prev = J_prev, u_bulk = u_bulk
    )
    if inertial
        faraday_rhs!(dBy, dBz, fields.Ez, fields.Ey, basis, dx_inv; periodic = periodic)
        _solve_inertial_helmholtz_1d!(
            dBy, dBz, fields, basis, dx_inv, electron_mass, n_floor; periodic = periodic, work = work
        )
    end
    post_stage_callback! === nothing || post_stage_callback!(fields)
    return nothing
end

function solve_fields_subcycled!(
        fields::HybridFields1D{FTF},
        basis::GLLBasis,
        dx_inv::Real,
        dt_macro::Real;
        n_sub::Int = 5,
        field_solver::Union{Symbol, Val} = :explicit_rk3,
        Te::Real = 0.0,
        eta::Real = 0.0,
        eta_h::Union{Nothing, Real} = nothing,
        upwind_fields::Bool = true,
        upwind_floor::Real = 0.1,
        upwind_alpha_w::Real = 0.0,
        upwind_iso_alpha::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0_arr::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
        post_stage_callback!::F = nothing,
        electron_model::Union{Symbol, Val} = :isothermal,
        gamma_e::Real = 5 / 3,
        electron_mass::Real = 0.0,
        nu_en::Union{Nothing, Real} = nothing,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        work::Union{Nothing, StepWorkspace} = nothing,
        u_bulk = nothing
    ) where {FTF, F}
    validate_field_solver(field_solver)
    validate_electron_model(electron_model)
    fs = _unwrap_val(field_solver)
    em = _unwrap_val(electron_model)
    em === :inertial && !(electron_mass > 0.0) && throw(
        ArgumentError("electron_model = :inertial requires electron_mass > 0")
    )
    if eta_h !== nothing
        (isfinite(eta_h) && eta_h >= 0) || throw(ArgumentError("eta_h must be finite and non-negative (got $eta_h)"))
    end
    (isfinite(upwind_floor) && 0.0 <= upwind_floor <= 1.0) ||
        throw(ArgumentError("upwind_floor must be finite and in [0, 1] (got $upwind_floor)"))
    (isfinite(upwind_alpha_w) && upwind_alpha_w >= 0.0) ||
        throw(ArgumentError("upwind_alpha_w must be finite and >= 0 (got $upwind_alpha_w)"))
    (isfinite(upwind_iso_alpha) && upwind_iso_alpha >= 0.0) ||
        throw(ArgumentError("upwind_iso_alpha must be finite and >= 0 (got $upwind_iso_alpha)"))
    if nu_en !== nothing
        nu_en >= 0 || throw(ArgumentError("nu_en must be non-negative (got $nu_en)"))
        nu_en > 0 && !(electron_mass > 0.0) && throw(
            ArgumentError(
                "nu_en > 0 requires electron_mass > 0 (m_e / m_i)"
            )
        )
    end
    has_eta_h = eta_h !== nothing && eta_h > 0.0
    has_en = nu_en !== nothing && nu_en > 0.0
    dt_sub = FTF(dt_macro / n_sub)

    if work === nothing
        By0 = similar(fields.By)
        Bz0 = similar(fields.Bz)
        dBy = similar(fields.By)
        dBz = similar(fields.Bz)
    else
        By0 = work.B_sub[2]
        Bz0 = work.B_sub[3]
        dBy = work.dRHS[2]
        dBz = work.dRHS[3]
    end

    if em === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
    end
    if fs === :implicit_midpoint
        return _solve_fields_implicit_1d!(
            fields, basis, dx_inv, dt_macro, n_sub, dBy, dBz;
            Te = Te, eta = eta, eta_h = eta_h, upwind_fields = upwind_fields,
            upwind_floor = upwind_floor, upwind_alpha_w = upwind_alpha_w,
            n_floor = n_floor, periodic = periodic, B0_arr = B0_arr,
            post_stage_callback! = post_stage_callback!,
            electron_model = em, gamma_e = gamma_e,
            electron_mass = electron_mass, nu_en = nu_en, un = un,
            work = work, u_bulk = u_bulk
        )
    end
    if (em === :isothermal || em === :pe || em === :adiabatic) && !has_en && !has_eta_h
        opts = (;
            Te, eta, n_floor, periodic, electron_model, B0_arr, u_bulk,
            upwind_fields, upwind_floor, upwind_alpha_w, gamma_e,
        )
        snap = (By0, By0, Bz0, By0)
        rhs = (dBy, dBy, dBz, dBy)
        if _use_native_cpu(fields.Ex, fields.By)
            subcycle_host!(fields, basis, dx_inv, dt_macro, n_sub, opts, snap, rhs, post_stage_callback!)
        else
            subcycle_device!(fields, basis, dx_inv, dt_macro, n_sub, opts, snap, rhs, post_stage_callback!)
        end
        return nothing
    end

    return _solve_fields_explicit_general_1d!(
        fields, basis, dx_inv, dt_sub, n_sub, By0, Bz0, dBy, dBz;
        Te = Te, eta = eta, eta_h = eta_h, upwind_fields = upwind_fields,
        upwind_floor = upwind_floor, upwind_alpha_w = upwind_alpha_w,
        n_floor = n_floor, periodic = periodic, B0_arr = B0_arr,
        post_stage_callback! = post_stage_callback!,
        electron_model = electron_model, gamma_e = gamma_e,
        electron_mass = electron_mass, nu_en = nu_en, un = un,
        work = work, u_bulk = u_bulk
    )
end

solve_fields_subcycled!(fields::HybridFields1D, basis::GLLBasis, grid::PhaseGrid1D3V, dt_macro::Real; kwargs...) =
    solve_fields_subcycled!(fields, basis, grid.dx_inv, dt_macro; kwargs...)

@noinline function _solve_fields_explicit_general_nd!(
        fields::HybridFields{ND, FTF}, basis::GLLBasis, grid::PhaseGrid{ND},
        dt_sub::FTF, n_sub::Int, Bx0, By0, Bz0, psi0, dBx, dBy, dBz, dpsi, per;
        Te, eta, eta_h, upwind_fields, upwind_floor, upwind_alpha_w, upwind_iso_alpha,
        n_floor, B0x, B0y, B0z, post_stage_callback!, electron_model, gamma_e,
        electron_mass, nu_en, un, work, u_bulk
    ) where {ND, FTF}
    em = _unwrap_val(electron_model)
    inertial = em === :inertial
    if inertial && work !== nothing
        inertia_workspace!(work, fields)
    end
    ohm_model = electron_model isa Val ?
        (inertial ? Val(:isothermal) : electron_model) :
        (inertial ? :isothermal : electron_model)
    invs = ND == 3 ? (grid.dx_inv, grid.dy_inv, grid.dz_inv) : (grid.dx_inv, grid.dy_inv)

    for _ in 1:n_sub
        copyto!(Bx0, fields.Bx); copyto!(By0, fields.By)
        copyto!(Bz0, fields.Bz); copyto!(psi0, fields.psi)

        for s in 1:3
            _compute_ohm_nd!(
                fields, basis, invs, Val(ND);
                Te = Te, eta = eta, eta_h = eta_h, n_floor = n_floor, periodic = per,
                B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = ohm_model,
                gamma_e = gamma_e, electron_mass = electron_mass, nu_en = nu_en, un = un,
                dt_sub = dt_sub, J_prev = nothing, u_bulk = u_bulk
            )
            post_stage_callback! === nothing || post_stage_callback!(fields)
            _faraday_glm_rhs_nd!(dBx, dBy, dBz, dpsi, fields, basis, grid, per, work)
            if upwind_fields
                add_upwind_faraday_nd!(
                    dBx, dBy, dBz, fields, basis, grid;
                    periodic = per, Te = Te, gamma_e = gamma_e, n_floor = n_floor,
                    electron_model = ohm_model, B0x = B0x, B0y = B0y, B0z = B0z,
                    u_bulk = u_bulk, phi_floor = upwind_floor, alpha_w = upwind_alpha_w,
                    iso_alpha = upwind_iso_alpha, use_host = _use_native_cpu(dBx, fields.Bx)
                )
            end
            inertial && _solve_inertial_helmholtz_nd!(
                dBx, dBy, dBz, fields, basis, invs, electron_mass, n_floor, per, Val(ND); work = work
            )
            if s == 1
                @. fields.Bx = Bx0 + dt_sub * dBx
                @. fields.By = By0 + dt_sub * dBy
                @. fields.Bz = Bz0 + dt_sub * dBz
                @. fields.psi = psi0 + dt_sub * dpsi
            elseif s == 2
                @. fields.Bx = FTF(0.75) * Bx0 + FTF(0.25) * (fields.Bx + dt_sub * dBx)
                @. fields.By = FTF(0.75) * By0 + FTF(0.25) * (fields.By + dt_sub * dBy)
                @. fields.Bz = FTF(0.75) * Bz0 + FTF(0.25) * (fields.Bz + dt_sub * dBz)
                @. fields.psi = FTF(0.75) * psi0 + FTF(0.25) * (fields.psi + dt_sub * dpsi)
            else
                @. fields.Bx = FTF(1 / 3) * Bx0 + FTF(2 / 3) * (fields.Bx + dt_sub * dBx)
                @. fields.By = FTF(1 / 3) * By0 + FTF(2 / 3) * (fields.By + dt_sub * dBy)
                @. fields.Bz = FTF(1 / 3) * Bz0 + FTF(2 / 3) * (fields.Bz + dt_sub * dBz)
                @. fields.psi = FTF(1 / 3) * psi0 + FTF(2 / 3) * (fields.psi + dt_sub * dpsi)
            end
            post_stage_callback! === nothing || post_stage_callback!(fields)
        end
    end

    _compute_ohm_nd!(
        fields, basis, invs, Val(ND);
        Te = Te, eta = eta, eta_h = eta_h, n_floor = n_floor, periodic = per,
        B0x = B0x, B0y = B0y, B0z = B0z, work = work, electron_model = ohm_model,
        gamma_e = gamma_e, electron_mass = electron_mass, nu_en = nu_en, un = un,
        dt_sub = dt_sub, J_prev = nothing, u_bulk = u_bulk
    )
    if inertial
        _faraday_glm_rhs_nd!(dBx, dBy, dBz, dpsi, fields, basis, grid, per, work)
        _solve_inertial_helmholtz_nd!(
            dBx, dBy, dBz, fields, basis, invs, electron_mass, n_floor, per, Val(ND); work = work
        )
    end
    post_stage_callback! === nothing || post_stage_callback!(fields)
    return nothing
end

function _solve_fields_subcycled_nd!(
        fields::HybridFields{ND, FTF},
        basis::GLLBasis,
        grid::PhaseGrid{ND},
        dt_macro::Real;
        n_sub::Int = 5,
        field_solver::Union{Symbol, Val} = :explicit_rk3,
        Te::Real = 0.0,
        eta::Real = 0.0,
        eta_h::Union{Nothing, Real} = nothing,
        upwind_fields::Bool = true,
        upwind_floor::Real = 0.1,
        upwind_alpha_w::Real = 0.0,
        upwind_iso_alpha::Real = 0.0,
        n_floor::Real = 1.0e-4,
        periodic = true,
        B0x = nothing,
        B0y = nothing,
        B0z = nothing,
        post_stage_callback!::F = nothing,
        electron_model::Union{Symbol, Val} = :isothermal,
        gamma_e::Real = 5 / 3,
        electron_mass::Real = 0.0,
        nu_en::Union{Nothing, Real} = nothing,
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        work::Union{Nothing, StepWorkspace} = nothing,
        u_bulk = nothing
    ) where {ND, FTF, F}
    validate_field_solver(field_solver)
    validate_electron_model(electron_model)
    fs = _unwrap_val(field_solver)
    em = _unwrap_val(electron_model)
    em === :inertial && !(electron_mass > 0.0) && throw(
        ArgumentError("electron_model = :inertial requires electron_mass > 0")
    )
    if eta_h !== nothing
        (isfinite(eta_h) && eta_h >= 0) || throw(ArgumentError("eta_h must be finite and non-negative (got $eta_h)"))
    end
    (isfinite(upwind_floor) && 0.0 <= upwind_floor <= 1.0) ||
        throw(ArgumentError("upwind_floor must be finite and in [0, 1] (got $upwind_floor)"))
    (isfinite(upwind_alpha_w) && upwind_alpha_w >= 0.0) ||
        throw(ArgumentError("upwind_alpha_w must be finite and >= 0 (got $upwind_alpha_w)"))
    (isfinite(upwind_iso_alpha) && upwind_iso_alpha >= 0.0) ||
        throw(ArgumentError("upwind_iso_alpha must be finite and >= 0 (got $upwind_iso_alpha)"))
    if nu_en !== nothing
        nu_en >= 0 || throw(ArgumentError("nu_en must be non-negative (got $nu_en)"))
        nu_en > 0 && !(electron_mass > 0.0) && throw(
            ArgumentError(
                "nu_en > 0 requires electron_mass > 0 (m_e / m_i)"
            )
        )
    end
    has_eta_h = eta_h !== nothing && eta_h > 0.0
    has_en = nu_en !== nothing && nu_en > 0.0
    dt_sub = FTF(dt_macro / n_sub)

    if work === nothing
        Bx0 = similar(fields.Bx); By0 = similar(fields.By)
        Bz0 = similar(fields.Bz); psi0 = similar(fields.psi)
        dBx = similar(fields.Bx); dBy = similar(fields.By)
        dBz = similar(fields.Bz); dpsi = similar(fields.psi)
    else
        Bx0, By0, Bz0, psi0 = work.B_sub
        dBx, dBy, dBz, dpsi = work.dRHS
    end

    if em === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
    end
    per = _norm_periodic(periodic, Val(ND))
    if fs === :implicit_midpoint
        return _solve_fields_implicit_nd!(
            fields, basis, grid, dt_macro, n_sub, dBx, dBy, dBz, dpsi, per;
            Te = Te, eta = eta, eta_h = eta_h, upwind_fields = upwind_fields,
            upwind_floor = upwind_floor, upwind_alpha_w = upwind_alpha_w,
            upwind_iso_alpha = upwind_iso_alpha,
            n_floor = n_floor, B0x = B0x, B0y = B0y, B0z = B0z,
            post_stage_callback! = post_stage_callback!,
            electron_model = em, gamma_e = gamma_e,
            electron_mass = electron_mass, nu_en = nu_en, un = un,
            work = work, u_bulk = u_bulk
        )
    end
    if (em === :isothermal || em === :pe || em === :adiabatic) && !has_en && !has_eta_h
        opts = (;
            Te, eta, n_floor, periodic = per, electron_model, B0x, B0y, B0z, u_bulk,
            upwind_fields, upwind_floor, upwind_alpha_w, upwind_iso_alpha, gamma_e,
        )
        snap = (Bx0, By0, Bz0, psi0)
        rhs = (dBx, dBy, dBz, dpsi)
        if _use_native_cpu(fields.Ex, fields.Bx)
            subcycle_host!(fields, basis, grid, dt_macro, n_sub, opts, snap, rhs, post_stage_callback!)
        else
            subcycle_device!(fields, basis, grid, dt_macro, n_sub, opts, snap, rhs, post_stage_callback!)
        end
        return nothing
    end

    return _solve_fields_explicit_general_nd!(
        fields, basis, grid, dt_sub, n_sub, Bx0, By0, Bz0, psi0, dBx, dBy, dBz, dpsi, per;
        Te = Te, eta = eta, eta_h = eta_h, upwind_fields = upwind_fields,
        upwind_floor = upwind_floor, upwind_alpha_w = upwind_alpha_w,
        upwind_iso_alpha = upwind_iso_alpha, n_floor = n_floor,
        B0x = B0x, B0y = B0y, B0z = B0z,
        post_stage_callback! = post_stage_callback!,
        electron_model = electron_model, gamma_e = gamma_e,
        electron_mass = electron_mass, nu_en = nu_en, un = un,
        work = work, u_bulk = u_bulk
    )
end

"""
    solve_fields_subcycled_2d!(fields, basis, grid, dt_macro; n_sub=5, Te=0.0, eta=0.0, eta_h=0.0,
                               upwind_fields=true, upwind_floor=0.1, upwind_alpha_w=0.0, upwind_iso_alpha=0.0,
                               n_floor=1e-4, periodic=true)

Subcycle 2D Faraday's law + GLM and Generalized Ohm's law over macro time step `dt_macro` using SSP-RK3.
When `upwind_fields = true` (default) and `upwind_iso_alpha == 0`, applies scale-selective DG upwind dissipation
acting strictly on dynamic transverse magnetic components (preserving static `B0` and longitudinal components).
When `upwind_fields = true` and `upwind_iso_alpha > 0`, applies bounded isotropic Rusanov interface jump
dissipation on all `B1` components with characteristic speed `upwind_iso_alpha`.
"""
solve_fields_subcycled_2d!(
    fields::HybridFields2D{FTF}, basis::GLLBasis, grid::PhaseGrid2D3V, dt_macro::Real;
    B0x::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
    B0y::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
    B0z::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
    kwargs...
) where {FTF} = _solve_fields_subcycled_nd!(fields, basis, grid, dt_macro; B0x = B0x, B0y = B0y, B0z = B0z, kwargs...)

"""
    solve_fields_subcycled_3d!(fields, basis, grid, dt_macro; n_sub=5, Te=0.0, eta=0.0, eta_h=0.0,
                               upwind_fields=true, upwind_floor=0.1, upwind_alpha_w=0.0, upwind_iso_alpha=0.0,
                               n_floor=1e-4, periodic=true, B0x=nothing, B0y=nothing, B0z=nothing)

Subcycle 3D Faraday's law + GLM and Generalized Ohm's law over macro time step `dt_macro` using SSP-RK3.
When `upwind_fields = true` (default) and `upwind_iso_alpha == 0`, applies scale-selective DG upwind dissipation
acting strictly on dynamic transverse magnetic components (preserving static `B0` and longitudinal components).
When `upwind_fields = true` and `upwind_iso_alpha > 0`, applies bounded isotropic Rusanov interface jump
dissipation on all `B1` components with characteristic speed `upwind_iso_alpha`.
"""
solve_fields_subcycled_3d!(
    fields::HybridFields3D{FTF}, basis::GLLBasis, grid::PhaseGrid3D3V, dt_macro::Real;
    B0x::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
    B0y::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
    B0z::Union{Nothing, AbstractArray{<:Real, 6}} = nothing,
    kwargs...
) where {FTF} = _solve_fields_subcycled_nd!(fields, basis, grid, dt_macro; B0x = B0x, B0y = B0y, B0z = B0z, kwargs...)

# ==============================================================================
# 1D Electrostatic Poisson Solver
# ==============================================================================

"""
    solve_poisson_1d!(Ex, n, dx, basis; q=-1.0, n0=1.0)

Solve the 1D electrostatic Poisson equation on a periodic DG-GLL grid:
    ∂Ex/∂x = q * (n - n0)
with zero net mean field condition ∫ Ex dx = 0.
Uses exact polynomial antiderivative integration on GLL nodes (the nodal
antiderivative matrix is precomputed for any degree), ensuring C⁰ continuity
and eliminating numerical grid-scale oscillations.
"""
@kernel function _poisson_1d_elem_q_kernel!(
        elem_q, @Const(n), w, half_dx::FTF, q_val::FTF, n0_val::FTF, ::Val{P}
    ) where {FTF, P}
    ix = @index(Global, Linear)
    @inbounds begin
        s = zero(FTF)
        for α in 1:P
            s += FTF(_sv_get(w, α)) * (q_val * (n[α, ix] - n0_val))
        end
        elem_q[ix] = half_dx * s
    end
end

@kernel function _poisson_1d_eval_kernel!(
        Ex, elem_E, @Const(n), @Const(iface_cum), w, @Const(M_int_dev),
        half_dx::FTF, q_val::FTF, n0_val::FTF, mean_corr::FTF, ::Val{P}
    ) where {FTF, P}
    ix = @index(Global, Linear)
    @inbounds begin
        iface = ix == 1 ? zero(FTF) : iface_cum[ix - 1]
        se = zero(FTF)
        for α in 1:P
            local_int = zero(FTF)
            for β in 1:P
                rho_val = q_val * (n[β, ix] - n0_val) - mean_corr
                local_int += M_int_dev[α, β] * rho_val
            end
            val = iface + half_dx * local_int
            Ex[α, ix] = val
            se += FTF(_sv_get(w, α)) * half_dx * val
        end
        elem_E[ix] = se
    end
end

function _solve_poisson_1d_device!(
        Ex::AbstractMatrix{FTF},
        n::AbstractMatrix{FTF},
        dx::Real,
        basis::GLLBasis{P, FTB},
        q_val::FTF,
        n0_val::FTF
    ) where {FTF, P, FTB}
    Nx = size(n, 2)
    half_dx = FTF(0.5 * dx)
    dx_ft = FTF(dx)
    L = FTF(Nx * dx)
    be = get_backend(Ex)
    elem_q = similar(Ex, FTF, Nx)
    _poisson_1d_elem_q_kernel!(be)(elem_q, n, basis.w, half_dx, q_val, n0_val, Val(P); ndrange = Nx)
    _sync_cpu_ka!(be)
    total_q = FTF(sum(elem_q))
    mean_corr = total_q / L

    elem_net = similar(elem_q)
    @. elem_net = elem_q - dx_ft * mean_corr
    iface_cum = similar(elem_q)
    cumsum!(iface_cum, elem_net)

    M_int_dev = similar(Ex, FTF, P, P)
    copyto!(M_int_dev, FTF.(Matrix(basis.M_int)))
    elem_E = similar(elem_q)
    _poisson_1d_eval_kernel!(be)(
        Ex, elem_E, n, iface_cum, basis.w, M_int_dev,
        half_dx, q_val, n0_val, mean_corr, Val(P); ndrange = Nx
    )
    _sync_cpu_ka!(be)
    mean_E = FTF(sum(elem_E)) / L
    @. Ex -= mean_E
    return nothing
end

@muladd function solve_poisson_1d!(
        Ex::AbstractMatrix{FTF},
        n::AbstractMatrix{FTF},
        dx::Real,
        basis::GLLBasis{P, FTB};
        q::Real = -1.0,
        n0::Real = 1.0
    ) where {FTF, P, FTB}
    q_val = FTF(q)
    n0_val = FTF(n0)
    if !_use_native_cpu(Ex, n)
        return _solve_poisson_1d_device!(Ex, n, dx, basis, q_val, n0_val)
    end
    Nx = size(n, 2)
    w = basis.w
    M_int = basis.M_int
    half_dx = FTF(0.5 * dx)

    total_q = zero(FTF)
    @inbounds for ix in 1:Nx
        s = zero(FTF)
        for α in 1:P
            s = s + FTF(w[α]) * (q_val * (n[α, ix] - n0_val))
        end
        total_q = total_q + half_dx * s
    end
    mean_corr = total_q / FTF(Nx * dx)

    I_face = zero(FTF)
    sum_E = zero(FTF)

    @inbounds for ix in 1:Nx
        for α in 1:P
            local_int = zero(FTF)
            for β in 1:P
                rho_val = q_val * (n[β, ix] - n0_val) - mean_corr
                local_int = local_int + FTF(M_int[α, β]) * rho_val
            end
            val = I_face + half_dx * local_int
            Ex[α, ix] = val
            sum_E = sum_E + FTF(w[α]) * half_dx * val
        end
        elem_charge = zero(FTF)
        for α in 1:P
            elem_charge = elem_charge + FTF(w[α]) * (q_val * (n[α, ix] - n0_val) - mean_corr)
        end
        I_face = I_face + half_dx * elem_charge
    end

    L = FTF(Nx * dx)
    mean_E = sum_E / L
    @inbounds for ix in 1:Nx, α in 1:P
        Ex[α, ix] -= mean_E
    end
    return nothing
end

"""
    solve_quasineutral_1d!(fields, basis, grid; Te=0.0, gamma_e=5/3, electron_model=:isothermal,
                           electron_mass=0.0, nu_en=0.0, E0=(0,0,0), un=(0,0,0),
                           n_floor=1e-4, periodic=true, B0_arr=nothing, work=nothing, u_bulk=nothing)

Solve the 1D electrostatic quasineutral current-continuity equation ``\\partial_x J_x = 0``
with collisional electron Pedersen/Hall mobility ``\\boldsymbol{\\mu}_e(\\mathbf{B}, \\alpha_e)``
(``\\alpha_e = m_e \\nu_{en}``) and background electric field ``\\mathbf{E}_0``:

```math
\\mathbf{u}_e = \\mathbf{u}_n - \\boldsymbol{\\mu}_e\\left(\\mathbf{E}_0 + \\mathbf{E}_1 + \\mathbf{u}_n\\times\\mathbf{B} + \\frac{\\nabla P_e}{n}\\right),
\\qquad \\mathbf{E}_1 = (E_{1x}, 0, 0),
```

imposing zero net periodic potential drop ``\\int_0^{L_x} E_{1x}\\,dx = 0``
on periodic domains (`periodic = true`) and updating `fields.Ex`, `fields.Ey`, `fields.Ez`.
"""
@kernel function _qn_1d_pass1_kernel!(
        I_num_arr, I_den_arr, ue0x_arr, inv_muxx_arr, n_safe_arr,
        @Const(n_arr), @Const(By_arr), @Const(Bz_arr), @Const(ubx), @Const(dn_dx), @Const(B0),
        w, Bx_const::Float64, half_dx::Float64, floor_val::Float64, alpha_e::Float64,
        Te_val::Float64, e0x::Float64, e0y::Float64, e0z::Float64,
        unx::Float64, uny::Float64, unz::Float64,
        has_B0::Bool, has_grad::Bool, pe_model::Bool
    )
    α, ix = @index(Global, NTuple)
    @inbounds begin
        wt = Float64(_sv_get(w, α)) * half_dx
        n_safe = max(Float64(n_arr[α, ix]), floor_val)
        bx = Bx_const + (has_B0 ? Float64(B0[α, ix, 1]) : 0.0)
        by = Float64(By_arr[α, ix]) + (has_B0 ? Float64(B0[α, ix, 2]) : 0.0)
        bz = Float64(Bz_arr[α, ix]) + (has_B0 ? Float64(B0[α, ix, 3]) : 0.0)
        μ = electron_mobility_tensor(bx, by, bz, alpha_e)
        gp_x = if has_grad
            pe_model ? (Float64(dn_dx[α, ix]) / n_safe) : (Te_val * Float64(dn_dx[α, ix]) / n_safe)
        else
            0.0
        end
        f0x = e0x + (uny * bz - unz * by) + gp_x
        f0y = e0y + (unz * bx - unx * bz)
        f0z = e0z + (unx * by - uny * bx)
        ue0x = unx - (μ[1, 1] * f0x + μ[1, 2] * f0y + μ[1, 3] * f0z)
        inv_muxx = inv(μ[1, 1])
        I_num_arr[α, ix] = wt * (Float64(ubx[α, ix]) - ue0x) * inv_muxx
        I_den_arr[α, ix] = wt * inv_muxx / n_safe
        ue0x_arr[α, ix] = ue0x
        inv_muxx_arr[α, ix] = inv_muxx
        n_safe_arr[α, ix] = n_safe
    end
end

@kernel function _qn_1d_pass2_kernel!(
        Ex_arr, Ey_arr, Ez_arr,
        @Const(ue0x_arr), @Const(inv_muxx_arr), @Const(n_safe_arr), @Const(ubx),
        J0x::Float64, e0x::Float64, e0y::Float64, e0z::Float64
    )
    α, ix = @index(Global, NTuple)
    @inbounds begin
        FTF = eltype(Ex_arr)
        n_safe = n_safe_arr[α, ix]
        ue0x = ue0x_arr[α, ix]
        inv_muxx = inv_muxx_arr[α, ix]
        Ex_arr[α, ix] = FTF(e0x + (J0x / n_safe - (Float64(ubx[α, ix]) - ue0x)) * inv_muxx)
        Ey_arr[α, ix] = FTF(e0y)
        Ez_arr[α, ix] = FTF(e0z)
    end
end

function solve_quasineutral_1d!(
        fields::HybridFields1D{FTF},
        basis::GLLBasis{P},
        grid::PhaseGrid1D3V;
        Te::Real = 0.0,
        gamma_e::Real = 5 / 3,
        electron_model::Union{Symbol, Val} = :isothermal,
        electron_mass::Real = 0.0,
        nu_en::Real = 0.0,
        E0::NTuple{3, Real} = (0.0, 0.0, 0.0),
        un::NTuple{3, Real} = (0.0, 0.0, 0.0),
        n_floor::Real = 1.0e-4,
        periodic::Bool = true,
        B0_arr::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
        work::Union{Nothing, StepWorkspace} = nothing,
        u_bulk = nothing
    ) where {FTF, P}
    em = _unwrap_val(electron_model)
    em in (:isothermal, :adiabatic, :pe) || throw(
        ArgumentError(
            "solve_quasineutral_1d! supports electron_model in (:isothermal, :adiabatic, :pe); got :$em"
        )
    )
    (isfinite(nu_en) && nu_en > 0.0 && isfinite(electron_mass) && electron_mass > 0.0) || throw(
        ArgumentError(
            "solve_quasineutral_1d! requires finite nu_en > 0 and electron_mass > 0 (got nu_en=$nu_en, electron_mass=$electron_mass)"
        )
    )
    all(isfinite, E0) || throw(ArgumentError("E0 must be finite (got $E0)"))
    all(isfinite, un) || throw(ArgumentError("un must be finite (got $un)"))
    periodic || throw(ArgumentError("solve_quasineutral_1d! requires periodic = true"))
    B0_arr === nothing || size(B0_arr) == (P, size(fields.n, 2), 3) || throw(
        ArgumentError(
            "solve_quasineutral_1d! expects B0_arr of size ($P, $(size(fields.n, 2)), 3); got $(size(B0_arr))"
        )
    )

    ubx = u_bulk === nothing ? fields.ux : u_bulk[1]

    dn_dx = work === nothing ? similar(fields.n) : work.d_dz
    pe_model = em === :pe || em === :adiabatic
    has_grad = if em === :adiabatic
        refresh_adiabatic_pressure!(fields, Te, gamma_e)
        spatial_derivative_gll!(dn_dx, fields.Pe, basis, grid.dx_inv; periodic = periodic)
        true
    elseif em === :pe
        spatial_derivative_gll!(dn_dx, fields.Pe, basis, grid.dx_inv; periodic = periodic)
        true
    elseif Te > 0.0
        spatial_derivative_gll!(dn_dx, fields.n, basis, grid.dx_inv; periodic = periodic)
        true
    else
        false
    end

    Nx = size(fields.n, 2)
    alpha_e = Float64(electron_mass) * Float64(nu_en)
    floor_val = Float64(n_floor)
    Te_val = Float64(Te)
    e0x = Float64(E0[1]); e0y = Float64(E0[2]); e0z = Float64(E0[3])
    unx = Float64(un[1]); uny = Float64(un[2]); unz = Float64(un[3])
    half_dx = 0.5 * Float64(grid.dx)
    w = basis.w
    Bx_const = Float64(fields.Bx)
    By_arr = fields.By
    Bz_arr = fields.Bz
    n_arr = fields.n
    Ex_arr = fields.Ex
    Ey_arr = fields.Ey
    Ez_arr = fields.Ez

    if !_use_native_cpu(Ex_arr, n_arr, ubx)
        be = get_backend(Ex_arr)
        I_num_arr = similar(n_arr, Float64)
        I_den_arr = similar(n_arr, Float64)
        ue0x_arr = similar(n_arr, Float64)
        inv_muxx_arr = similar(n_arr, Float64)
        n_safe_arr = similar(n_arr, Float64)
        has_B0 = B0_arr !== nothing
        b0_dev = if !has_B0
            n_arr
        elseif B0_arr isa Array
            tmp_b0 = similar(n_arr, eltype(B0_arr), size(B0_arr))
            copyto!(tmp_b0, B0_arr)
            tmp_b0
        else
            B0_arr
        end
        _qn_1d_pass1_kernel!(be)(
            I_num_arr, I_den_arr, ue0x_arr, inv_muxx_arr, n_safe_arr,
            n_arr, By_arr, Bz_arr, ubx, dn_dx, b0_dev,
            w, Bx_const, half_dx, floor_val, alpha_e,
            Te_val, e0x, e0y, e0z, unx, uny, unz,
            has_B0, has_grad, pe_model;
            ndrange = (P, Nx)
        )
        _sync_cpu_ka!(be)
        J0x = Float64(sum(I_num_arr)) / Float64(sum(I_den_arr))
        _qn_1d_pass2_kernel!(be)(
            Ex_arr, Ey_arr, Ez_arr,
            ue0x_arr, inv_muxx_arr, n_safe_arr, ubx,
            J0x, e0x, e0y, e0z;
            ndrange = (P, Nx)
        )
        _sync_cpu_ka!(be)
        return nothing
    end

    I_num = 0.0
    I_den = 0.0
    @inbounds for ix in 1:Nx, α in 1:P
        wt = Float64(w[α]) * half_dx
        n_safe = max(Float64(n_arr[α, ix]), floor_val)
        bx = Bx_const + (B0_arr === nothing ? 0.0 : Float64(B0_arr[α, ix, 1]))
        by = Float64(By_arr[α, ix]) + (B0_arr === nothing ? 0.0 : Float64(B0_arr[α, ix, 2]))
        bz = Float64(Bz_arr[α, ix]) + (B0_arr === nothing ? 0.0 : Float64(B0_arr[α, ix, 3]))
        μ = electron_mobility_tensor(bx, by, bz, alpha_e)
        gp_x = if has_grad
            pe_model ? (Float64(dn_dx[α, ix]) / n_safe) : (Te_val * Float64(dn_dx[α, ix]) / n_safe)
        else
            0.0
        end
        f0x = e0x + (uny * bz - unz * by) + gp_x
        f0y = e0y + (unz * bx - unx * bz)
        f0z = e0z + (unx * by - uny * bx)
        ue0x = unx - (μ[1, 1] * f0x + μ[1, 2] * f0y + μ[1, 3] * f0z)
        inv_muxx = inv(μ[1, 1])
        I_num += wt * (Float64(ubx[α, ix]) - ue0x) * inv_muxx
        I_den += wt * inv_muxx / n_safe
    end

    J0x = I_num / I_den
    @inbounds for ix in 1:Nx, α in 1:P
        n_safe = max(Float64(n_arr[α, ix]), floor_val)
        bx = Bx_const + (B0_arr === nothing ? 0.0 : Float64(B0_arr[α, ix, 1]))
        by = Float64(By_arr[α, ix]) + (B0_arr === nothing ? 0.0 : Float64(B0_arr[α, ix, 2]))
        bz = Float64(Bz_arr[α, ix]) + (B0_arr === nothing ? 0.0 : Float64(B0_arr[α, ix, 3]))
        μ = electron_mobility_tensor(bx, by, bz, alpha_e)
        gp_x = if has_grad
            pe_model ? (Float64(dn_dx[α, ix]) / n_safe) : (Te_val * Float64(dn_dx[α, ix]) / n_safe)
        else
            0.0
        end
        f0x = e0x + (uny * bz - unz * by) + gp_x
        f0y = e0y + (unz * bx - unx * bz)
        f0z = e0z + (unx * by - uny * bx)
        ue0x = unx - (μ[1, 1] * f0x + μ[1, 2] * f0y + μ[1, 3] * f0z)
        Ex_arr[α, ix] = FTF(e0x + (J0x / n_safe - (Float64(ubx[α, ix]) - ue0x)) / μ[1, 1])
        Ey_arr[α, ix] = FTF(e0y)
        Ez_arr[α, ix] = FTF(e0z)
    end
    return nothing
end

end # module FieldSolver
