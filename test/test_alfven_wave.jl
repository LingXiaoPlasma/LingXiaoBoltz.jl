using Test
using KernelAbstractions
using LingXiaoBoltz

@testset "Circularly Polarized Alfvén Wave (Self-Consistent Hybrid)" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    Nx = 8
    L = 10.0
    k = 2π / L
    grid, pool, fields, mgr = create_dense_grid_1d3v(
        backend;
        Nx = Nx,
        Nv = (4, 6, 6),
        x_bounds = (0.0, L),
        v_bounds = ((-2.0, 2.0), (-3.0, 3.0), (-3.0, 3.0)),
        FT = FT,
        FTF = FT,
        Bx = 1.0,
        qm = 1.0,
        periodic_x = true,
        periodic_v = false
    )

    dx = L / Nx
    ξ = basis.ξ
    x_nodes = zeros(4, Nx)
    for ix in 1:Nx, α in 1:4
        x_nodes[α, ix] = (ix - 1) * dx + (ξ[α] + 1) * 0.5 * dx
    end

    # Perturbation amplitude
    dB = 0.1
    fields.By .= dB .* cos.(k .* x_nodes)
    fields.Bz .= dB .* sin.(k .* x_nodes)

    # Initial ion velocity drift for forward-propagating Alfvén wave:
    # u_y = -By / sqrt(n0) = -dB cos(kx)
    # u_z = -Bz / sqrt(n0) = -dB sin(kx)
    uy_init = -dB .* cos.(k .* x_nodes)
    uz_init = -dB .* sin.(k .* x_nodes)

    vth = 0.5
    vth2 = 2 * vth^2
    norm_const = 1.0 / ((2π * vth^2)^1.5)

    coords = Array(pool.block_coords)
    for b in 1:mgr.n_active
        ix = coords[1, b]
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)

            dist2 = vx^2 + (vy - uy_init[α, ix])^2 + (vz - uz_init[α, ix])^2
            pool.f[β, γ, δ, α, b] = norm_const * exp(-dist2 / vth2)
        end
    end

    compute_moments!(fields, pool, basis, grid, mgr.n_active)
    compute_ohm_electric_field!(fields, basis, grid.dx_inv; periodic = true)

    # Compute initial total magnetic energy
    initial_B_energy = sum(fields.By .^ 2 .+ fields.Bz .^ 2)

    # Evolve for t = 1.0 (~0.1 wave period)
    t_end = 1.0
    dt = 0.02
    n_steps = round(Int, t_end / dt)
    actual_dt = t_end / n_steps

    for step in 1:n_steps
        ssp_rk3_hybrid_step!(
            pool, fields, basis, grid, mgr;
            dt = actual_dt,
            n_sub = 4,
            use_limiter = true,
            periodic = true
        )
    end

    final_B_energy = sum(fields.By .^ 2 .+ fields.Bz .^ 2)

    # 1. Alfvén wave stability: Magnetic energy remains stable and bounded within kinetic dispersion limits
    energy_ratio = final_B_energy / initial_B_energy
    @test 0.7 < energy_ratio < 1.05

    # 2. Wave propagation check: Check that wave has translated downstream
    # At t = 1.0 with vp ≈ 1.0, phase shift Δϕ = k * vp * t = (2π/10) * 1.0 ≈ 0.628 rad
    expected_By = dB .* cos.(k .* (x_nodes .- 1.0))
    # Waveform correlation / max error
    by_diff = maximum(abs, fields.By .- expected_By)
    @test by_diff < 0.05
end
