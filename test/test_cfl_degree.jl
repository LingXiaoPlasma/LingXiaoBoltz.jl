using Test
using KernelAbstractions
using LingXiaoDG
using LingXiaoDG.CFLAlleviation

# ==============================================================================
# Degree-parametrized CFL alleviation (Phase 12, M48) — criterion only
#
# Written BEFORE the code is converted, following the lesson of the IMEX pass: a
# pattern sweep that returns no hits does not prove a file degree-clean; only a
# P != 4 run does.
#
# Criterion: `classify_velocity_shells` partitions velocity *blocks* into core and
# tail shells by block speed.  That is a block-level property, so the partition must
# be identical at every degree — the nodal count inside a block cannot change which
# block it is.  Any residual literal-4 loop inside the classifier shows up here as a
# P-dependent shell count.
#
# NOT covered by this file: the six `@kernel`/`@localmem (4,4,4,4)` pairs and
# `lagrange4(::SVector{4})`.  They still require a parse-time macro instantiation
# (`@_cfl_kernels P`, P in 2..5) and are the remaining half of M48.
# ==============================================================================

"""Block-level shell partition, independent of the fields the struct may carry."""
function shell_partition(grid, pool, mgr)
    s = classify_velocity_shells(grid, pool, mgr; r_core = 1.5)
    # VelocityShells(core_dev, tail_dev, length(core), length(tail), r_core)
    return (getfield(s, 3), getfield(s, 4))
end

@testset "CFL shell classification is degree-independent" begin
    @testset "1D3V" begin
        parts = Dict{Int, Tuple{Int, Int}}()
        for P in (3, 4, 5)
            backend = CPU()
            grid, pool, fields, mgr = create_dense_grid_1d3v(
                backend;
                Nx = 2,
                Nv = (4, 4, 4),
                x_bounds = (0.0, 2.0),
                v_bounds = ((-6.0, 6.0), (-6.0, 6.0), (-6.0, 6.0)),
                FT = Float64,
                FTF = Float64,
                P = P
            )
            @test size(pool.f, 1) == P
            parts[P] = shell_partition(grid, pool, mgr)
            @test sum(parts[P]) == mgr.n_active
        end
        @test parts[3] == parts[4] == parts[5]
    end

    @testset "2D3V" begin
        parts = Dict{Int, Tuple{Int, Int}}()
        for P in (3, 4, 5)
            backend = CPU()
            grid, pool, fields, mgr = create_dense_grid_2d3v(
                backend;
                Nx = 2,
                Ny = 2,
                Nv = (4, 4, 4),
                x_bounds = (0.0, 2.0),
                y_bounds = (0.0, 2.0),
                v_bounds = ((-6.0, 6.0), (-6.0, 6.0), (-6.0, 6.0)),
                FT = Float64,
                FTF = Float64,
                P = P
            )
            @test size(pool.f, 1) == P
            parts[P] = shell_partition(grid, pool, mgr)
            @test sum(parts[P]) == mgr.n_active
        end
        @test parts[3] == parts[4] == parts[5]
    end

    # Criterion for the *kernel* half of M48, which is still degree-bound.
    #
    # A Boris rotation rotates the velocity vector about B, so a distribution that
    # depends on |v| alone must come back unchanged; the residual is pure interpolation
    # error.  A wrong node count in the kernel does not give a small error — it gives an
    # O(1) difference or an out-of-bounds access — so this separates "correct" from
    # "wrong degree" cleanly.
    #
    # Parametrized over P = 3, 4, 5 now that the Boris 1D kernel and launcher sit behind
    # the `@_boris_1d_kernels P` macro and `lagrange4` is generic in the node count.  The
    # 2D and 3D Boris kernels are still degree-bound and are not covered here.
    #
    # Do not widen the tolerance to make a degree pass: a wrong node count produces an
    # O(1) difference (or an out-of-bounds access), not a slightly larger residual.
    @testset "Boris rotation leaves an isotropic state invariant (P = $P)" for P in (3, 4, 5)
        backend = CPU()
        Pn = P
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 1,
            Nv = (4, 4, 4),
            x_bounds = (0.0, 2.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            FT = Float64,
            FTF = Float64,
            P = Pn
        )
        basis = gll_basis(Val(Pn), Float64)
        coords = Array(pool.block_coords)
        for b in 1:mgr.n_active, α in 1:Pn, δ in 1:Pn, γ in 1:Pn, β in 1:Pn
            vx = grid.vmin[1] + grid.dv[1] * ((coords[2, b] - 1) + 0.5 * (basis.ξ[β] + 1))
            vy = grid.vmin[2] + grid.dv[2] * ((coords[3, b] - 1) + 0.5 * (basis.ξ[γ] + 1))
            vz = grid.vmin[3] + grid.dv[3] * ((coords[4, b] - 1) + 0.5 * (basis.ξ[δ] + 1))
            pool.f[β, γ, δ, α, b] = exp(-(vx^2 + vy^2 + vz^2))
        end

        fields.By .= 0.5
        fields.Bz .= -0.3

        dest = similar(pool.f)
        boris_rotation_step_1d!(dest, pool.f, pool, fields, basis, grid, mgr, 0.005)

        @test all(isfinite, dest)
        # Finer velocity blocks and a small rotation angle keep the interpolation error
        # well inside this bound; a coarse setup was measured at 1.9e-2, which is why the
        # grid here is 8 blocks per direction over (-4, 4) rather than 4 over (-6, 6).
        @test maximum(abs, dest .- pool.f) < 1.0e-2
    end

    @testset "2D3V Boris (P = $P)" for P in (3, 4, 5)
        backend = CPU()
        Pn = P
        grid, pool, fields, mgr = create_dense_grid_2d3v(
            backend;
            Nx = 1,
            Ny = 1,
            Nv = (4, 4, 4),
            x_bounds = (0.0, 2.0),
            y_bounds = (0.0, 2.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            FT = Float64,
            FTF = Float64,
            P = Pn
        )
        basis = gll_basis(Val(Pn), Float64)
        coords = Array(pool.block_coords)
        for b in 1:mgr.n_active, ay in 1:Pn, ax in 1:Pn, δ in 1:Pn, γ in 1:Pn, β in 1:Pn
            vx = grid.vmin[1] + grid.dv[1] * ((coords[3, b] - 1) + 0.5 * (basis.ξ[β] + 1))
            vy = grid.vmin[2] + grid.dv[2] * ((coords[4, b] - 1) + 0.5 * (basis.ξ[γ] + 1))
            vz = grid.vmin[3] + grid.dv[3] * ((coords[5, b] - 1) + 0.5 * (basis.ξ[δ] + 1))
            pool.f[β, γ, δ, ax, ay, b] = exp(-(vx^2 + vy^2 + vz^2))
        end

        fields.Bx .= 1.0
        fields.By .= 0.5
        fields.Bz .= -0.3

        dest = similar(pool.f)
        boris_rotation_step_2d!(
            dest, pool.f, pool, fields, basis, grid, 0.005; n_active = mgr.n_active
        )

        @test all(isfinite, dest)
        @test maximum(abs, dest .- pool.f) < 1.0e-2
    end

    @testset "3D3V Boris (P = $P)" for P in (3, 4, 5)
        backend = CPU()
        Pn = P
        grid, pool, fields, mgr = create_dense_grid_3d3v(
            backend;
            Nx = 1,
            Ny = 1,
            Nz = 1,
            Nv = (4, 4, 4),
            x_bounds = (0.0, 2.0),
            y_bounds = (0.0, 2.0),
            z_bounds = (0.0, 2.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            FT = Float64,
            FTF = Float64,
            P = Pn
        )
        basis = gll_basis(Val(Pn), Float64)
        coords = Array(pool.block_coords)
        for b in 1:mgr.n_active, az in 1:Pn, ay in 1:Pn, ax in 1:Pn,
                δ in 1:Pn, γ in 1:Pn, β in 1:Pn
            vx = grid.vmin[1] + grid.dv[1] * ((coords[4, b] - 1) + 0.5 * (basis.ξ[β] + 1))
            vy = grid.vmin[2] + grid.dv[2] * ((coords[5, b] - 1) + 0.5 * (basis.ξ[γ] + 1))
            vz = grid.vmin[3] + grid.dv[3] * ((coords[6, b] - 1) + 0.5 * (basis.ξ[δ] + 1))
            pool.f[β, γ, δ, ax, ay, az, b] = exp(-(vx^2 + vy^2 + vz^2))
        end

        fields.Bx .= 1.0
        fields.By .= 0.5
        fields.Bz .= -0.3

        dest = similar(pool.f)
        boris_rotation_step_3d!(
            dest, pool.f, pool, fields, basis, grid, 0.005; n_active = mgr.n_active
        )

        @test all(isfinite, dest)
        @test maximum(abs, dest .- pool.f) < 1.0e-2
    end

    # `vlasov_dg_advection_es_stage_update!` computes
    #   dest = c_base * f_base + c_src * f_src + c_dt * L(f_src)
    # with L the spatial advection plus the electrostatic velocity acceleration.  With no
    # electric field the velocity term vanishes, and for a state that is uniform in x with
    # ghost planes carrying the same trace the spatial flux difference vanishes as well,
    # so L is identically zero and the stage update degenerates to its linear combination.
    # That is exact, hence identical at every degree.
    #
    # Parametrized over P = 3, 4, 5 after the kernel moved behind `@_vlasov_es_kernels P`.
    # Its four derivative sums had been written out for exactly four nodes, so they were
    # turned into real loops first; a plain 4 -> P substitution inside them would have
    # kept summing four terms and overrun the shared-memory tile at P = 3.
    @testset "ES advection stage on a uniform state (P = $P)" for P in (3, 4, 5)
        backend = CPU()
        Pn = P
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 2,
            Nv = (2, 2, 2),
            x_bounds = (0.0, 2.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            FT = Float64,
            FTF = Float64,
            P = Pn
        )
        basis = gll_basis(Val(Pn), Float64)
        coords = Array(pool.block_coords)

        fields.Ex .= 0.0
        fields.Ey .= 0.0
        fields.Ez .= 0.0

        f_base = similar(pool.f)
        f_src = similar(pool.f)
        f_base .= 2.0
        f_src .= 3.0
        pool.f_bc_left .= 3.0
        pool.f_bc_right .= 3.0

        dest = similar(pool.f)
        LingXiaoDG.CFLAlleviation.vlasov_dg_advection_es_stage_update!(
            dest, f_src, f_base, 0.5, 0.5, 1.0,
            pool, fields, basis, grid, mgr.n_active
        )
        @test all(isfinite, dest)
        @test all(dest .≈ 2.5)

        # Guard against the case above passing because everything is zero: a state that
        # varies in x must make the RHS contribute.
        for b in 1:mgr.n_active
            f_src[:, :, :, :, b] .= Float64(coords[1, b])
        end
        pool.f_bc_left .= 1.0
        pool.f_bc_right .= 2.0
        dest2 = similar(pool.f)
        LingXiaoDG.CFLAlleviation.vlasov_dg_advection_es_stage_update!(
            dest2, f_src, f_base, 0.5, 0.5, 1.0,
            pool, fields, basis, grid, mgr.n_active
        )
        @test all(isfinite, dest2)
        @test !all(dest2 .≈ 2.5)
    end

    # `vlasov_dg_stage_update_subset!` has the same stage-update form,
    #   dest = c_base * f_base + c_src * f_src + c_dt * L(f_src)
    # but L also carries the magnetic acceleration, ax = qm*(ex + vy*bz - vz*by).  So the
    # electric field, the transverse magnetic field AND the grid's constant Bx must all be
    # zero for L to vanish identically; with a uniform state and matching ghost traces the
    # spatial term vanishes too.  What remains is the linear combination, exact at every
    # degree.
    #
    # Parametrized over P = 3, 4, 5 after the kernel moved behind `@_vlasov_subset_kernels P`.
    # Its four derivative sums had been written out for exactly four nodes, so they became
    # real loops first; a plain 4 -> P substitution inside them would have kept summing four
    # terms and overrun the shared-memory tile at P = 3.
    @testset "LTS subset stage on a uniform state (P = $P)" for P in (3, 4, 5)
        backend = CPU()
        Pn = P
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 2,
            Nv = (2, 2, 2),
            x_bounds = (0.0, 2.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            FT = Float64,
            FTF = Float64,
            Bx = 0.0,
            P = Pn
        )
        basis = gll_basis(Val(Pn), Float64)

        fields.Ex .= 0.0
        fields.Ey .= 0.0
        fields.Ez .= 0.0
        fields.By .= 0.0
        fields.Bz .= 0.0

        f_base = similar(pool.f)
        f_src = similar(pool.f)
        f_base .= 2.0
        f_src .= 3.0
        pool.f_bc_left .= 3.0
        pool.f_bc_right .= 3.0

        subset = Int32[k for k in 1:mgr.n_active]
        dest = similar(pool.f)
        LingXiaoDG.CFLAlleviation.vlasov_dg_stage_update_subset!(
            dest, f_src, f_base, 0.5, 0.5, 1.0, subset,
            pool, fields, basis, grid
        )
        @test all(isfinite, dest)
        @test all(dest .≈ 2.5)
    end

    # `vlasov_dg_stage_update_subset_2d!` has the same stage-update form.  Its four velocity
    # derivatives are fused into one loop and Ly has its own, so - unlike the 1D kernels -
    # nothing is written out for exactly four nodes here.
    #
    # L vanishes when the fields are zero (zero acceleration) and the state is uniform (both
    # spatial derivatives vanish).  The spatial face terms still need a real neighbour
    # carrying the same value, and this launcher receives no ghost planes, so a block on the
    # domain edge has no neighbour and gets a zero inflow ghost - a non-zero flux.  The
    # assertion therefore targets interior blocks only.
    #
    # Parametrized over P = 3, 4, 5 after the kernel moved behind
    # `@_vlasov_subset_2d_kernels P`.
    @testset "LTS 2D subset stage on a uniform state (P = $P)" for P in (3, 4, 5)
        backend = CPU()
        Pn = P
        grid, pool, fields, mgr = create_dense_grid_2d3v(
            backend;
            Nx = 3,
            Ny = 3,
            Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0),
            y_bounds = (0.0, 1.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            FT = Float64,
            FTF = Float64,
            P = Pn
        )
        basis = gll_basis(Val(Pn), Float64)
        coords = Array(pool.block_coords)

        fields.Ex .= 0.0
        fields.Ey .= 0.0
        fields.Ez .= 0.0
        fields.Bx .= 0.0
        fields.By .= 0.0
        fields.Bz .= 0.0

        f_base = similar(pool.f)
        f_src = similar(pool.f)
        f_base .= 2.0
        f_src .= 3.0

        subset = Int32[k for k in 1:mgr.n_active]
        dest = similar(pool.f)
        LingXiaoDG.CFLAlleviation.vlasov_dg_stage_update_subset_2d!(
            dest, f_src, f_base, 0.5, 0.5, 1.0, subset,
            pool, fields, basis, grid
        )
        @test all(isfinite, dest)

        interior = [
            b for b in 1:mgr.n_active
                if coords[1, b] == 2 && coords[2, b] == 2
        ]
        @test !isempty(interior)
        for b in interior
            @test all(dest[:, :, :, :, :, b] .≈ 2.5)
        end
    end

    # The LTS and Strang drivers were typed `basis::GLLBasis4{FT}`, so even with every kernel
    # macro-instantiated, P != 4 was reachable only by calling the stage-update launchers
    # directly - which is what the tests above do.  With those signatures generic the drivers
    # themselves must run at every degree.  They are time steppers with no closed form, so the
    # gate is that they complete and stay finite: a wrong node count shows up as a BoundsError
    # or NaN rather than a small residual.
    @testset "LTS and Strang drivers run at P = $P" for P in (3, 4, 5)
        backend = CPU()
        Pn = P
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 2,
            Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            FT = Float64,
            FTF = Float64,
            P = Pn
        )
        basis = gll_basis(Val(Pn), Float64)
        coords = Array(pool.block_coords)
        for b in 1:mgr.n_active, α in 1:Pn, δ in 1:Pn, γ in 1:Pn, β in 1:Pn
            vx = grid.vmin[1] + grid.dv[1] * ((coords[2, b] - 1) + 0.5 * (basis.ξ[β] + 1))
            vy = grid.vmin[2] + grid.dv[2] * ((coords[3, b] - 1) + 0.5 * (basis.ξ[γ] + 1))
            vz = grid.vmin[3] + grid.dv[3] * ((coords[4, b] - 1) + 0.5 * (basis.ξ[δ] + 1))
            pool.f[β, γ, δ, α, b] = exp(-(vx^2 + vy^2 + vz^2))
        end

        shells = classify_velocity_shells(grid, pool, mgr; r_core = 1.5)
        LingXiaoDG.CFLAlleviation.lts_vlasov_step_1d!(
            pool, fields, basis, grid, shells; dt = 1.0e-4
        )
        @test all(isfinite, pool.f)

        LingXiaoDG.CFLAlleviation.boris_strang_step_1d!(
            pool, fields, basis, grid, mgr; dt = 1.0e-4
        )
        @test all(isfinite, pool.f)
    end
end
