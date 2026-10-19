module KernelsVlasov

using KernelAbstractions
using StaticArrays
using ..BasisGLL
using ..Grids

export vlasov_dg_rhs!, vlasov_dg_rhs_kernel!,
    vlasov_dg_stage_update!, vlasov_dg_stage_update_kernel!


@inline upwind_flux(a::FT, fm::FT, fp::FT) where {FT} = ifelse(a > zero(FT), a * fm, a * fp)

@kernel unsafe_indices = true function vlasov_dg_rhs_kernel!(
        rhs,
        @Const(f),
        @Const(Ex),
        @Const(Ey),
        @Const(Ez),
        @Const(By),
        @Const(Bz),
        @Const(block_coords),
        @Const(neighbors),
        @Const(f_bc_left),
        @Const(f_bc_right),
        basis::GLLBasis4{FT},
        grid::PhaseGrid1D3V{FT}
    ) where {FT}
    # Local coordinates inside the 4D spectral element
    β, γ, δ, α = @index(Local, NTuple)
    # 4D element (block) index
    b = @index(Group, NTuple)[4]

    # Shared memory tile for the 256-node 4D element
    sh = @localmem FT (4, 4, 4, 4)
    @inbounds sh[β, γ, δ, α] = f[β, γ, δ, α, b]
    @synchronize

    @inbounds begin
        ix = block_coords[1, b]
        ivx = block_coords[2, b]
        ivy = block_coords[3, b]
        ivz = block_coords[4, b]

        ξ = basis.ξ
        Dw = basis.D_weak
        winv = basis.w_inv

        # Physical velocity coordinates at GLL nodes (β, γ, δ)
        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

        # Local electromagnetic fields at spatial node (α, ix)
        ex = FT(Ex[α, ix]); ey = FT(Ey[α, ix]); ez = FT(Ez[α, ix])
        by = FT(By[α, ix]); bz = FT(Bz[α, ix]); bx = grid.Bx

        # Lorentz acceleration components
        ax = grid.qm * (ex + vy * bz - vz * by)
        ay = grid.qm * (ey + vz * bx - vx * bz)
        az = grid.qm * (ez + vx * by - vy * bx)

        # 1. Volume terms: sum-factorized contractions from shared memory
        Lx = zero(FT)
        Lvx = zero(FT)
        Lvy = zero(FT)
        Lvz = zero(FT)

        for m in 1:4
            Lx += Dw[α, m] * sh[β, γ, δ, m]
            Lvx += Dw[β, m] * sh[m, γ, δ, α]
            Lvy += Dw[γ, m] * sh[β, m, δ, α]
            Lvz += Dw[δ, m] * sh[β, γ, m, α]
        end

        Lx *= vx
        Lvx *= ax
        Lvy *= ay
        Lvz *= az

        # 2. Surface terms (evaluated only by boundary face nodes)

        # Direction vx (index β)
        if β == 4
            nb = neighbors[3, b]
            fp = nb == 0 ? zero(FT) : f[1, γ, δ, α, nb]
            flux_R = upwind_flux(ax, sh[4, γ, δ, α], fp)
            Lvx += flux_R * winv[4]
        elseif β == 1
            nb = neighbors[4, b]
            fm = nb == 0 ? zero(FT) : f[4, γ, δ, α, nb]
            flux_L = upwind_flux(ax, fm, sh[1, γ, δ, α])
            Lvx -= flux_L * winv[1]
        end

        # Direction vy (index γ)
        if γ == 4
            nb = neighbors[5, b]
            fp = nb == 0 ? zero(FT) : f[β, 1, δ, α, nb]
            flux_R = upwind_flux(ay, sh[β, 4, δ, α], fp)
            Lvy += flux_R * winv[4]
        elseif γ == 1
            nb = neighbors[6, b]
            fm = nb == 0 ? zero(FT) : f[β, 4, δ, α, nb]
            flux_L = upwind_flux(ay, fm, sh[β, 1, δ, α])
            Lvy -= flux_L * winv[1]
        end

        # Direction vz (index δ)
        if δ == 4
            nb = neighbors[7, b]
            fp = nb == 0 ? zero(FT) : f[β, γ, 1, α, nb]
            flux_R = upwind_flux(az, sh[β, γ, 4, α], fp)
            Lvz += flux_R * winv[4]
        elseif δ == 1
            nb = neighbors[8, b]
            fm = nb == 0 ? zero(FT) : f[β, γ, 4, α, nb]
            flux_L = upwind_flux(az, fm, sh[β, γ, 1, α])
            Lvz -= flux_L * winv[1]
        end

        # Direction x (index α)
        if α == 4
            nb = neighbors[1, b]
            fp = nb == 0 ? f_bc_right[β, γ, δ, b] : f[β, γ, δ, 1, nb]
            flux_R = upwind_flux(vx, sh[β, γ, δ, 4], fp)
            Lx += flux_R * winv[4]
        elseif α == 1
            nb = neighbors[2, b]
            fm = nb == 0 ? f_bc_left[β, γ, δ, b] : f[β, γ, δ, 4, nb]
            flux_L = upwind_flux(vx, fm, sh[β, γ, δ, 1])
            Lx -= flux_L * winv[1]
        end

        # Assemble full semi-discrete RHS: -2 [ (1/Δx) Lx + ∑ (1/Δvd) Lvd ]
        rhs[β, γ, δ, α, b] = -(
            FT(2) * grid.dx_inv * Lx +
                FT(2) * grid.dv_inv[1] * Lvx +
                FT(2) * grid.dv_inv[2] * Lvy +
                FT(2) * grid.dv_inv[3] * Lvz
        )
    end
end

"""
    vlasov_dg_rhs!(pool, fields, basis, grid, n_active)

Launch the 4D DG-GLL Vlasov RHS kernel across all `n_active` blocks.
"""
function vlasov_dg_rhs!(pool::PhaseSpacePool1D3V, fields::HybridFields1D, basis::GLLBasis4, grid::PhaseGrid1D3V, n_active::Int)
    backend = get_backend(pool.f)
    kernel! = vlasov_dg_rhs_kernel!(backend, (4, 4, 4, 4))
    kernel!(
        pool.rhs,
        pool.f,
        fields.Ex,
        fields.Ey,
        fields.Ez,
        fields.By,
        fields.Bz,
        pool.block_coords,
        pool.neighbors,
        pool.f_bc_left,
        pool.f_bc_right,
        basis,
        grid;
        ndrange = (4, 4, 4, 4 * n_active)
    )
    return nothing
end

"""
    vlasov_dg_stage_update_kernel!

Fused 4D DG-GLL Vlasov kernel that computes the RHS and updates the destination array in a single pass:
    dest = c_base * f_base + c_src * f_src + c_dt * RHS(f_src)
Eliminates DRAM round-trip memory traffic and allows 2-register low-storage time integration.
"""
@kernel unsafe_indices = true function vlasov_dg_stage_update_kernel!(
        dest,
        @Const(f_src),
        @Const(f_base),
        c_base::FT,
        c_src::FT,
        c_dt::FT,
        @Const(Ex),
        @Const(Ey),
        @Const(Ez),
        @Const(By),
        @Const(Bz),
        @Const(block_coords),
        @Const(neighbors),
        @Const(f_bc_left),
        @Const(f_bc_right),
        basis::GLLBasis4{FT},
        grid::PhaseGrid1D3V{FT}
    ) where {FT}
    β, γ, δ, α = @index(Local, NTuple)
    b = @index(Group, NTuple)[4]

    # Shared memory tile for the 256-node 4D element
    sh = @localmem FT (4, 4, 4, 4)
    @inbounds sh[β, γ, δ, α] = f_src[β, γ, δ, α, b]
    @synchronize

    @inbounds begin
        ix = block_coords[1, b]
        ivx = block_coords[2, b]
        ivy = block_coords[3, b]
        ivz = block_coords[4, b]

        ξ = basis.ξ
        Dw = basis.D_weak
        winv = basis.w_inv

        # Physical velocity coordinates
        vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + one(FT)) * FT(0.5))
        vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + one(FT)) * FT(0.5))
        vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + one(FT)) * FT(0.5))

        # Local fields
        ex = FT(Ex[α, ix]); ey = FT(Ey[α, ix]); ez = FT(Ez[α, ix])
        by = FT(By[α, ix]); bz = FT(Bz[α, ix]); bx = grid.Bx

        # Acceleration
        ax = grid.qm * (ex + vy * bz - vz * by)
        ay = grid.qm * (ey + vz * bx - vx * bz)
        az = grid.qm * (ez + vx * by - vy * bx)

        # 1. Volume contractions
        Lx = zero(FT)
        Lvx = zero(FT)
        Lvy = zero(FT)
        Lvz = zero(FT)

        for m in 1:4
            Lx += Dw[α, m] * sh[β, γ, δ, m]
            Lvx += Dw[β, m] * sh[m, γ, δ, α]
            Lvy += Dw[γ, m] * sh[β, m, δ, α]
            Lvz += Dw[δ, m] * sh[β, γ, m, α]
        end

        Lx *= vx
        Lvx *= ax
        Lvy *= ay
        Lvz *= az

        # 2. Surface fluxes
        if β == 4
            nb = neighbors[3, b]
            fp = nb == 0 ? zero(FT) : f_src[1, γ, δ, α, nb]
            flux_R = upwind_flux(ax, sh[4, γ, δ, α], fp)
            Lvx += flux_R * winv[4]
        elseif β == 1
            nb = neighbors[4, b]
            fm = nb == 0 ? zero(FT) : f_src[4, γ, δ, α, nb]
            flux_L = upwind_flux(ax, fm, sh[1, γ, δ, α])
            Lvx -= flux_L * winv[1]
        end

        if γ == 4
            nb = neighbors[5, b]
            fp = nb == 0 ? zero(FT) : f_src[β, 1, δ, α, nb]
            flux_R = upwind_flux(ay, sh[β, 4, δ, α], fp)
            Lvy += flux_R * winv[4]
        elseif γ == 1
            nb = neighbors[6, b]
            fm = nb == 0 ? zero(FT) : f_src[β, 4, δ, α, nb]
            flux_L = upwind_flux(ay, fm, sh[β, 1, δ, α])
            Lvy -= flux_L * winv[1]
        end

        if δ == 4
            nb = neighbors[7, b]
            fp = nb == 0 ? zero(FT) : f_src[β, γ, 1, α, nb]
            flux_R = upwind_flux(az, sh[β, γ, 4, α], fp)
            Lvz += flux_R * winv[4]
        elseif δ == 1
            nb = neighbors[8, b]
            fm = nb == 0 ? zero(FT) : f_src[β, γ, 4, α, nb]
            flux_L = upwind_flux(az, fm, sh[β, γ, 1, α])
            Lvz -= flux_L * winv[1]
        end

        if α == 4
            nb = neighbors[1, b]
            fp = nb == 0 ? f_bc_right[β, γ, δ, b] : f_src[β, γ, δ, 1, nb]
            flux_R = upwind_flux(vx, sh[β, γ, δ, 4], fp)
            Lx += flux_R * winv[4]
        elseif α == 1
            nb = neighbors[2, b]
            fm = nb == 0 ? f_bc_left[β, γ, δ, b] : f_src[β, γ, δ, 4, nb]
            flux_L = upwind_flux(vx, fm, sh[β, γ, δ, 1])
            Lx -= flux_L * winv[1]
        end

        val_rhs = -(
            FT(2) * grid.dx_inv * Lx +
                FT(2) * grid.dv_inv[1] * Lvx +
                FT(2) * grid.dv_inv[2] * Lvy +
                FT(2) * grid.dv_inv[3] * Lvz
        )

        dest[β, γ, δ, α, b] = c_base * f_base[β, γ, δ, α, b] + c_src * f_src[β, γ, δ, α, b] + c_dt * val_rhs
    end
end

"""
    vlasov_dg_stage_update!(dest, f_src, f_base, c_base, c_src, c_dt, pool, fields, basis, grid, n_active)

Execute the fused 4D DG-GLL stage update directly into `dest`:
dest = c_base * f_base + c_src * f_src + c_dt * RHS(f_src).
"""
function vlasov_dg_stage_update!(
        dest,
        f_src,
        f_base,
        c_base::Real,
        c_src::Real,
        c_dt::Real,
        pool::PhaseSpacePool1D3V,
        fields::HybridFields1D,
        basis::GLLBasis4{FT},
        grid::PhaseGrid1D3V{FT},
        n_active::Int
    ) where {FT}
    backend = get_backend(pool.f)
    kernel! = vlasov_dg_stage_update_kernel!(backend, (4, 4, 4, 4))
    kernel!(
        dest,
        f_src,
        f_base,
        FT(c_base),
        FT(c_src),
        FT(c_dt),
        fields.Ex,
        fields.Ey,
        fields.Ez,
        fields.By,
        fields.Bz,
        pool.block_coords,
        pool.neighbors,
        pool.f_bc_left,
        pool.f_bc_right,
        basis,
        grid;
        ndrange = (4, 4, 4, 4 * n_active)
    )
    return nothing
end

end # module KernelsVlasov
