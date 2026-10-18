module Diagnostics

using StaticArrays
using ..BasisGLL
using ..Grids

export compute_total_energy, compute_total_mass,
       extract_vdf_slice_vx_vy, extract_vdf_slice_x_vx

"""
    compute_total_mass(fields, basis, grid)

Compute the total ion mass in the 1D domain: ∫ n(x) dx.
"""
function compute_total_mass(fields::HybridFields1D, basis::GLLBasis4, grid::PhaseGrid1D3V)
    Nx = size(fields.n, 2)
    w = basis.w
    dx_half = grid.dx * 0.5
    total_mass = 0.0

    for ix in 1:Nx, α in 1:4
        total_mass += w[α] * fields.n[α, ix] * dx_half
    end
    return total_mass
end

"""
    compute_total_mass(pool, basis, grid, mgr)

Compute the total ion mass directly from the phase-space distribution: ∫∫ f d³v dx.
"""
function compute_total_mass(
    pool::PhaseSpacePool1D3V,
    basis::GLLBasis4,
    grid::PhaseGrid1D3V,
    mgr::BlockManager
)
    w = basis.w
    dx_half = grid.dx * 0.5
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125
    total_mass = 0.0

    f_arr = Array(pool.f)
    for b in 1:mgr.n_active
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            weight_4d = w[β] * w[γ] * w[δ] * w[α]
            total_mass += f_arr[β, γ, δ, α, b] * weight_4d * vol_factor * dx_half
        end
    end
    return total_mass
end


"""
    compute_total_energy(fields, pool, basis, grid, mgr)

Compute total energy partition:
- Magnetic energy: ∫ ½ (By² + Bz²) dx
- Ion kinetic energy: ½ ∫∫ v² f d³v dx
- Total energy = E_mag + E_kin
"""
function compute_total_energy(
    fields::HybridFields1D,
    pool::PhaseSpacePool1D3V,
    basis::GLLBasis4{FT},
    grid::PhaseGrid1D3V{FT},
    mgr::BlockManager
) where {FT}
    Nx = size(fields.By, 2)
    w = basis.w
    ξ = basis.ξ
    dx_half = grid.dx * 0.5
    vol_factor = (grid.dv[1] * grid.dv[2] * grid.dv[3]) * 0.125

    # 1. Magnetic field energy
    E_mag = 0.0
    for ix in 1:Nx, α in 1:4
        B_sq = fields.By[α, ix]^2 + fields.Bz[α, ix]^2
        E_mag += 0.5 * w[α] * B_sq * dx_half
    end

    # 2. Ion kinetic energy: ½ ∫ v² f d³v dx
    E_kin = 0.0
    coords = Array(pool.block_coords)
    f_arr = Array(pool.f)

    for b in 1:mgr.n_active
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)

            v_sq = vx^2 + vy^2 + vz^2
            f_val = f_arr[β, γ, δ, α, b]
            weight_4d = w[β] * w[γ] * w[δ] * w[α]

            dE = 0.5 * v_sq * f_val * weight_4d * vol_factor * dx_half
            E_kin += dE
        end
    end

    return (E_tot = E_mag + E_kin, E_mag = E_mag, E_kin = E_kin)
end

"""
    extract_vdf_slice_vx_vy(pool, basis, grid, ix; nvx=8, nvy=8, ivz_probe=nothing)

Extract a 2D velocity distribution slice f(vx, vy) at spatial element `ix` near vz ≈ 0.
"""
function extract_vdf_slice_vx_vy(
    pool::PhaseSpacePool1D3V{A5},
    basis::GLLBasis4,
    grid::PhaseGrid1D3V,
    ix::Int;
    nvx::Union{Int, Nothing} = nothing,
    nvy::Union{Int, Nothing} = nothing,
    ivz_probe::Union{Int, Nothing} = nothing,
    integrate_vz::Bool = (ivz_probe === nothing)
) where {A5}
    coords = Array(pool.block_coords)
    f_arr = Array(pool.f)

    actual_nvx = nvx === nothing ? Int(maximum(@view coords[2, :])) : nvx
    actual_nvy = nvy === nothing ? Int(maximum(@view coords[3, :])) : nvy
    actual_nvz = Int(maximum(@view coords[4, :]))

    slice_2d = zeros(Float64, 4 * actual_nvx, 4 * actual_nvy)
    vx_coords = zeros(Float64, 4 * actual_nvx)
    vy_coords = zeros(Float64, 4 * actual_nvy)

    ξ, w = basis.ξ, basis.w
    dvz_half = 0.5 * grid.dv[3]

    if integrate_vz
        for b in 1:size(coords, 2)
            if coords[1, b] == ix
                ivx, ivy = coords[2, b], coords[3, b]
                if ivx <= actual_nvx && ivy <= actual_nvy
                    for γ in 1:4, β in 1:4
                        val = 0.25 * sum(w[δ] * dvz_half * f_arr[β, γ, δ, α, b] for δ in 1:4, α in 1:4)
                        i_x = (ivx - 1) * 4 + β
                        i_y = (ivy - 1) * 4 + γ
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
                    for γ in 1:4, β in 1:4
                        val = 0.25 * sum(f_arr[β, γ, 2, α, b] for α in 1:4)
                        i_x = (ivx - 1) * 4 + β
                        i_y = (ivy - 1) * 4 + γ
                        slice_2d[i_x, i_y] = val
                        vx_coords[i_x] = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
                        vy_coords[i_y] = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + (ξ[γ] + 1) * 0.5)
                    end
                end
            end
        end
    end

    return (slice=slice_2d, vx=vx_coords, vy=vy_coords)
end

"""
    extract_vdf_slice_x_vx(pool, basis, grid; ivy_probe=nothing, ivz_probe=nothing)

Extract a 2D phase-space slice f(x, vx) near vy ≈ 0, vz ≈ 0.
"""
function extract_vdf_slice_x_vx(
    pool::PhaseSpacePool1D3V,
    basis::GLLBasis4,
    grid::PhaseGrid1D3V;
    ivy_probe::Union{Int, Nothing} = nothing,
    ivz_probe::Union{Int, Nothing} = nothing
)
    coords = Array(pool.block_coords)
    f_arr = Array(pool.f)
    ξ = basis.ξ

    Nx = Int(maximum(@view coords[1, :]))
    nvx = Int(maximum(@view coords[2, :]))
    nvy = Int(maximum(@view coords[3, :]))
    nvz = Int(maximum(@view coords[4, :]))

    target_ivy = ivy_probe === nothing ? max(1, round(Int, -grid.vmin[2] * grid.dv_inv[2])) : ivy_probe
    target_ivz = ivz_probe === nothing ? max(1, round(Int, -grid.vmin[3] * grid.dv_inv[3])) : ivz_probe

    target_ivy = clamp(target_ivy, 1, nvy)
    target_ivz = clamp(target_ivz, 1, nvz)

    slice_2d = zeros(Float64, 4 * Nx, 4 * nvx)
    x_coords = zeros(Float64, 4 * Nx)
    vx_coords = zeros(Float64, 4 * nvx)

    for b in 1:size(coords, 2)
        ix  = coords[1, b]
        ivx = coords[2, b]
        ivy = coords[3, b]
        ivz = coords[4, b]

        if ivy == target_ivy && ivz == target_ivz
            for α in 1:4, β in 1:4
                val = Float64(f_arr[β, 2, 2, α, b])
                i_x  = (ix - 1) * 4 + α
                i_vx = (ivx - 1) * 4 + β
                slice_2d[i_x, i_vx] = val
                x_coords[i_x]  = grid.xmin + grid.dx * ((ix - 1) + (ξ[α] + 1) * 0.5)
                vx_coords[i_vx] = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + (ξ[β] + 1) * 0.5)
            end
        end
    end

    return (slice=slice_2d, x=x_coords, vx=vx_coords)
end

end # module Diagnostics
