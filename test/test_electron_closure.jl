using Test
using VlasovDG
using KernelAbstractions

# ==============================================================================
# Phase 11, Milestone 44: anisotropic (CGL) electron closure
#
# Acceptance checks
#   1. mirror-force identity `b·(∇·P_e) = ∂_s P_∥ - (P_∥ - P_⊥) b·∇ln B` ≤ 2% at N = 32,
#      improving under refinement;
#   2. `:pe` (array pressure) reproduces the isothermal closure for `Pe = n Te`;
#   3. the isothermal default is untouched (no anisotropic arrays, no energy terms);
#   4. CGL pressures stay positive and the energy partition closes;
#   5. `:inertial` fails loudly instead of silently degrading.
# ==============================================================================

"""
    mirror_force_relative_error(N; P = 4, B0 = 1.0, B1 = 0.4, L = 1.0, Ppar = 1.0, Pperp = 0.5)

Static 2D field `B = (B0, B1 cos(2πx/L), 0)` (so `∇·B = 0` and `b` varies with `x`), with
uniform `(P_∥, P_⊥)`.  The parallel projection of the discrete `∇·P_e` is compared with the
analytic mirror force `-(P_∥ - P_⊥) b·∇ln B`.
"""
function mirror_force_relative_error(N; P = 4, B0 = 1.0, B1 = 0.4, L = 1.0, Ppar = 1.0, Pperp = 0.5)
    sim = Simulation(
        CPU(); dim = 2, Nx = N, Ny = 1, Nv = (2, 2, 2),
        x_bounds = (0.0, L), y_bounds = (0.0, 1.0),
        electron_model = :cgl, P = P
    )
    fields, basis, grid = sim.fields, sim.basis, sim.grid
    FT = eltype(fields.Bx)
    k = FT(2π / L)

    fields.Bx .= FT(B0)
    fields.n .= FT(1)
    fields.ux .= 0
    fields.uy .= 0
    fields.uz .= 0
    fields.Pe_par .= FT(Ppar)
    fields.Pe_perp .= FT(Pperp)

    Ny = size(fields.Bx, 4)
    ξ = basis.ξ
    for iy in 1:Ny, ix in 1:N, ay in 1:P, ax in 1:P
        x = grid.xmin + grid.dx * (FT(ix - 1) + (ξ[ax] + 1) * FT(0.5))
        fields.By[ax, ay, ix, iy] = FT(B1) * cos(k * x)
        fields.Bz[ax, ay, ix, iy] = 0
    end

    Ppx = similar(fields.Bx)
    Ppy = similar(fields.Bx)
    Ppz = similar(fields.Bx)
    VlasovDG.cgl_pressure_divergence_2d!(
        Ppx, Ppy, Ppz, fields, basis, grid.dx_inv, grid.dy_inv;
        periodic = true, work = sim.work
    )

    num_sq = 0.0
    ref_sq = 0.0
    for iy in 1:Ny, ix in 1:N, ay in 1:P, ax in 1:P
        x = grid.xmin + grid.dx * (FT(ix - 1) + (ξ[ax] + 1) * FT(0.5))
        by = FT(B1) * cos(k * x)
        Bmag2 = FT(B0)^2 + by^2
        Bmag = sqrt(Bmag2)
        bx = FT(B0) / Bmag
        b = (bx, by / Bmag, zero(FT))
        divP = (Ppx[ax, ay, ix, iy], Ppy[ax, ay, ix, iy], Ppz[ax, ay, ix, iy])
        num = b[1] * divP[1] + b[2] * divP[2] + b[3] * divP[3]
        dlnB_dx = (by * (-k * FT(B1) * sin(k * x))) / Bmag2
        ref = -FT(Ppar - Pperp) * bx * dlnB_dx
        num_sq += (num - ref)^2
        ref_sq += ref^2
    end
    return sqrt(num_sq / ref_sq)
end

@testset "Electron closure (CGL)" begin
    @testset "isothermal default is untouched" begin
        sim = Simulation(CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0))
        @test sim.fields.Pe_par === nothing
        @test sim.fields.Pe_perp === nothing
        @test sim.metadata["electron_model"] === :isothermal
        @test all(iszero, sim.fields.Pe)
        step!(sim; dt = 1.0e-4)
        @test isfinite(sum(sim.fields.Ex))
        # No anisotropic contribution was introduced.
        E = compute_energy_partition(sim)
        @test E.E_pe_par == 0.0
        @test E.E_pe_perp == 0.0
    end

    @testset "allocation follows electron_model" begin
        sim = Simulation(
            CPU(); dim = 1, Nx = 4, Nv = (2, 2, 2), x_bounds = (0.0, 1.0),
            Te = 0.5, electron_model = :cgl
        )
        @test sim.fields.Pe_par !== nothing
        @test size(sim.fields.Pe_par) == size(sim.fields.n)
        @test all(sim.fields.Pe_par .≈ 0.5 .* sim.fields.n)
        @test cgl_pressure_available(sim.fields)
    end

    @testset "unknown / unimplemented models fail loudly" begin
        sim = Simulation(CPU(); dim = 2, Nx = 3, Ny = 3, Nv = (2, 2, 2), x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0))
        @test_throws ArgumentError Simulation(
            CPU(); dim = 2, Nx = 3, Ny = 3, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), electron_model = :bogus
        )
        # `:inertial` is reserved but not implemented.
        @test_throws ArgumentError compute_ohm_electric_field_2d!(
            sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv; electron_model = :inertial
        )
        # CGL Ohm's law needs the anisotropic arrays.
        @test_throws ArgumentError compute_ohm_electric_field_2d!(
            sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv; electron_model = :cgl
        )
    end

    @testset ":pe reproduces :isothermal for Pe = n Te" begin
        sim = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (3, 3, 3),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), Te = 0.5
        )
        step!(sim; dt = 1.0e-4)
        sim.fields.Pe .= 0.5 .* sim.fields.n

        compute_ohm_electric_field_2d!(
            sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv;
            Te = 0.5, electron_model = :isothermal
        )
        E_iso = copy(sim.fields.Ex)
        compute_ohm_electric_field_2d!(
            sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv;
            Te = 0.5, electron_model = :pe
        )
        @test maximum(abs, sim.fields.Ex .- E_iso) <= 1.0e-12 * max(1.0, maximum(abs, E_iso))
    end

    @testset "mirror-force identity" begin
        err32 = mirror_force_relative_error(32)
        err16 = mirror_force_relative_error(16)
        @info "CGL mirror force" err16 err32
        @test err32 <= 0.02
        @test err32 <= err16
    end

    @testset "CGL positivity and energy partition" begin
        sim = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (3, 3, 3),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
            Te = 0.5, electron_model = :cgl
        )
        # Seed a non-trivial density and pressure anisotropy.
        for iy in 1:4, ix in 1:4, ay in 1:4, ax in 1:4
            x = (ix - 1 + (sim.basis.ξ[ax] + 1) / 2) / 4
            sim.fields.n[ax, ay, ix, iy] = 1.0 + 0.2 * cos(2π * x)
            sim.fields.Pe_par[ax, ay, ix, iy] = 0.6 * sim.fields.n[ax, ay, ix, iy]
            sim.fields.Pe_perp[ax, ay, ix, iy] = 0.4 * sim.fields.n[ax, ay, ix, iy]
            sim.fields.ux[ax, ay, ix, iy] = 0.1
        end

        for _ in 1:50
            step!(sim; dt = 1.0e-4)
        end
        @test minimum(sim.fields.Pe_par) >= 0.0
        @test minimum(sim.fields.Pe_perp) >= 0.0
        @test all(isfinite, sim.fields.Pe_par)
        @test all(isfinite, sim.fields.Pe_perp)

        E = compute_energy_partition(sim)
        @test E.E_pe_par > 0.0
        @test E.E_pe_perp > 0.0
        @test E.E_fluid ≈ E.E_pe_par + E.E_pe_perp
        @test E.E_tot ≈ E.E_kin + E.E_mag + E.E_elec + E.E_fluid rtol = 1.0e-12
    end

    @testset "CGL state survives a checkpoint round-trip" begin
        sim = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
            Te = 0.5, electron_model = :cgl
        )
        for iy in 1:4, ix in 1:4, ay in 1:4, ax in 1:4
            sim.fields.Pe_par[ax, ay, ix, iy] = 0.6
            sim.fields.Pe_perp[ax, ay, ix, iy] = 0.4
        end
        path = joinpath(mktempdir(), "cgl_checkpoint.jld2")
        save_checkpoint(
            path, sim.grid, sim.basis, sim.fields, sim.pool, sim.mgr;
            t = sim.t, step = sim.step, dt = 1.0e-4, cfl = 0.4,
            n_subcycles = 5, stepper = :ssprk3, metadata = sim.metadata
        )
        loaded = load_checkpoint(path)
        @test loaded.fields.Pe_par !== nothing
        @test loaded.fields.Pe_par ≈ Array(sim.fields.Pe_par)
        @test loaded.fields.Pe_perp ≈ Array(sim.fields.Pe_perp)
    end

    @testset "1D and 3D CGL Ohm solvers run" begin
        sim1 = Simulation(
            CPU(); dim = 1, Nx = 8, Nv = (2, 2, 2), x_bounds = (0.0, 1.0),
            Te = 0.5, electron_model = :cgl
        )
        step!(sim1; dt = 1.0e-4)
        @test all(isfinite, sim1.fields.Ex)

        sim3 = Simulation(
            CPU(); dim = 3, Nx = 3, Ny = 3, Nz = 3, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            Te = 0.5, electron_model = :cgl
        )
        step!(sim3; dt = 1.0e-5)
        @test all(isfinite, sim3.fields.Pe_par)
        @test minimum(sim3.fields.Pe_par) >= 0.0
    end
end
