using Test
using KernelAbstractions
using StaticArrays
using LingXiaoBoltz

@isdefined(warm_alloc) || include(joinpath(@__DIR__, "test_utils.jl"))

# ==============================================================================
# Ghost-element halos for distributed runs
#
# The exchange hands the neighbour element's *interior trace* to the ghost plane, so no
# averaging takes place and the upwind flux stays single-valued.  Checks:
#   1. buffer shapes per phase-space dimension;
#   2. ghost-element packing/unpacking for 1D3V and 3D3V pools (exact copy, no 0.5 blend);
#   3. the 3D static partition (ranges and six-face neighbour table);
#   4. a real MPI exchange when MPI.jl is available (single-process self-exchange);
#   5. `step!` accepts the halo callback and leaves the serial result unchanged.
# ==============================================================================

const GHOST_BASIS = gll_basis4(Float64)

# MPI detection happens once at top level so the testsets can reference `MPI` through a
# global lookup; when the package is absent the ghost exchange is exercised on the host.
const GHOST_HAS_MPI = let
    ok = false
    try
        @eval using MPI
        if !MPI.Initialized()
            MPI.Init()
        end
        ok = true
    catch
        ok = false
    end
    ok
end
const GHOST_COMM = GHOST_HAS_MPI ? MPI.COMM_WORLD : nothing
const GHOST_RANK = GHOST_HAS_MPI ? MPI.Comm_rank(GHOST_COMM) : 0
const GHOST_NRANKS = GHOST_HAS_MPI ? MPI.Comm_size(GHOST_COMM) : 1

@testset "MPI ghosts: buffer shapes" begin
    _, pool1, _, _ = create_dense_grid_1d3v(
        CPU(); Nx = 2, Nv = 3, x_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
    )
    ex1 = create_ghost_exchange(pool1; nbr = (0, 1, -1, -1, -1, -1))
    @test ex1.dim == 1
    @test length(ex1.send) == 2 && length(ex1.recv) == 2
    @test size(ex1.send[1]) == (4, 4, 4, length(ex1.blocks[1]))

    _, pool2, _, _ = create_dense_grid_2d3v(
        CPU(); Nx = 2, Ny = 2, Nv = 2, x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0)
    )
    ex2 = create_ghost_exchange(pool2; nbr = (0, 1, 0, 1, -1, -1))
    @test ex2.dim == 2
    @test length(ex2.send) == 4
    @test size(ex2.send[1]) == (4, 4, 4, 4, length(ex2.blocks[1]))

    _, pool3, _, _ = create_dense_grid_3d3v(
        CPU(); Nx = 2, Ny = 2, Nz = 2, Nv = 2,
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0)
    )
    ex3 = create_ghost_exchange(pool3; nbr = (0, 1, 0, 1, 0, 1))
    @test ex3.dim == 3
    @test length(ex3.send) == 6
    @test size(ex3.send[5]) == (4, 4, 4, 4, 4, length(ex3.blocks[5]))
end

@testset "MPI ghosts: 1D3V ghost element is the neighbour trace" begin
    _, poola, _, _ = create_dense_grid_1d3v(
        CPU(); Nx = 2, Nv = 2, x_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
    )
    _, poolb, _, _ = create_dense_grid_1d3v(
        CPU(); Nx = 2, Nv = 2, x_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
    )

    poola.f .= 1.0
    poolb.f .= 3.0
    # Distinguish the interior nodes so a trace is recognisable.
    for b in 1:size(poola.f, 5), β in 1:4, γ in 1:4, δ in 1:4, ax in 1:4
        poolb.f[β, γ, δ, ax, b] = 10.0 + ax
    end

    exa = create_ghost_exchange(poola; nbr = (0, 1, -1, -1, -1, -1))
    exb = create_ghost_exchange(poolb; nbr = (0, 1, -1, -1, -1, -1))

    pack_ghost_elements!(exa, poola)
    pack_ghost_elements!(exb, poolb)
    # What MPI would do: A's high face goes to B's low ghost and vice versa.
    copyto!(exb.recv[1], exa.send[2])
    copyto!(exa.recv[2], exb.send[1])
    unpack_ghost_elements!(poola, exa)
    unpack_ghost_elements!(poolb, exb)

    # Exact copy of the neighbour trace: no 0.5 averaging.  Only the blocks a rank actually
    # packs carry exchange data; the interior entries of the ghost planes are never read by
    # the DG fluxes and are therefore not part of the contract.
    @test !isempty(exa.blocks[2])
    @test all(eachindex(exb.blocks[1])) do k
        b = exb.blocks[1][k]
        poolb.neighbors[2, b] == -Int32(k) && all(@view(poolb.f_bc_left[:, :, :, k]) .== 1.0)
    end
    @test all(eachindex(exa.blocks[2])) do k
        b = exa.blocks[2][k]
        poola.neighbors[1, b] == -Int32(k) &&
            @view(poola.f_bc_right[:, :, :, k]) == @view(poolb.f[:, :, :, 1, exb.blocks[1][k]])
    end
    @test !any(poola.f_bc_right .== 5.5)
end

# A subdomain thicker than one element along the decomposed axis is currently mishandled:
# the buffer stores planes by *absolute block index*, so the sender's last column and the
# receiver's first column land in different slots.  Every existing test uses a one-element
# subdomain, where the indices coincide, which is why this went unnoticed.
#
# Regression guard for multi-element subdomain slot mapping across compressed face buffers.
@testset "MPI ghosts: thick-subdomain slot mapping" begin
    _, poola, _, _ = create_dense_grid_1d3v(
        CPU(); Nx = 2, Nv = 2, x_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
    )
    _, poolb, _, _ = create_dense_grid_1d3v(
        CPU(); Nx = 2, Nv = 2, x_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
    )
    ca = Array(poola.block_coords)
    cb = Array(poolb.block_coords)
    # A's first column is 1.0, its last column 5.0; B is uniform.
    for b in 1:size(ca, 2), β in 1:4, γ in 1:4, δ in 1:4, ax in 1:4
        poola.f[β, γ, δ, ax, b] = ca[1, b] == 1 ? 1.0 : 5.0
        poolb.f[β, γ, δ, ax, b] = 2.0
    end

    exa = create_ghost_exchange(poola; nbr = (0, 1, -1, -1, -1, -1))
    exb = create_ghost_exchange(poolb; nbr = (0, 1, -1, -1, -1, -1))
    pack_ghost_elements!(exa, poola)
    copyto!(exb.recv[1], exa.send[2])     # A's x-high plane -> B's x-low ghost
    unpack_ghost_elements!(poolb, exb)

    @test begin
        ok = true
        for b in 1:size(cb, 2)
            cb[1, b] == 1 || continue          # B's low-face blocks
            slot = -Int(poolb.neighbors[2, b])
            ok &= slot > 0 && all(poolb.f_bc_left[:, :, :, slot] .== 5.0)
        end
        ok
    end
end

@testset "MPI ghosts: 3D3V ghost planes on all three axes" begin
    _, poola, _, _ = create_dense_grid_3d3v(
        CPU(); Nx = 2, Ny = 2, Nz = 2, Nv = 2,
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0)
    )
    _, poolb, _, _ = create_dense_grid_3d3v(
        CPU(); Nx = 2, Ny = 2, Nz = 2, Nv = 2,
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0)
    )
    na = size(poola.f, 7)
    # Rank A owns the low half, rank B the high half of every axis.
    for b in 1:na, β in 1:4, γ in 1:4, δ in 1:4
        for az in 1:4, ay in 1:4, ax in 1:4
            poola.f[β, γ, δ, ax, ay, az, b] = 1.0 + ax + 10ay + 100az
            poolb.f[β, γ, δ, ax, ay, az, b] = 2.0 + ax + 10ay + 100az
        end
    end

    exa = create_ghost_exchange(poola; nbr = (0, 1, 0, 1, 0, 1))
    exb = create_ghost_exchange(poolb; nbr = (0, 1, 0, 1, 0, 1))
    pack_ghost_elements!(exa, poola)
    pack_ghost_elements!(exb, poolb)

    for ax in 1:3       # x, y, z: (low, high) face pairs
        copyto!(exb.recv[2ax - 1], exa.send[2ax])
        copyto!(exa.recv[2ax], exb.send[2ax - 1])
    end
    unpack_ghost_elements!(poola, exa)
    unpack_ghost_elements!(poolb, exb)

    # Only the packed (boundary) slots carry data: A's high face lands at slot `k` of B's
    # compact low-face buffer, and B's low face at slot `k` of A's compact high-face buffer.
    @test all(eachindex(exb.blocks[1])) do k
        @view(poolb.f_bc_x_left[:, :, :, :, :, k]) == @view(poola.f[:, :, :, 4, :, :, exa.blocks[2][k]])
    end
    @test all(eachindex(exa.blocks[2])) do k
        @view(poola.f_bc_x_right[:, :, :, :, :, k]) == @view(poolb.f[:, :, :, 1, :, :, exb.blocks[1][k]])
    end
    @test all(eachindex(exb.blocks[3])) do k
        @view(poolb.f_bc_y_left[:, :, :, :, :, k]) == @view(poola.f[:, :, :, :, 4, :, exa.blocks[4][k]])
    end
    @test all(eachindex(exa.blocks[4])) do k
        @view(poola.f_bc_y_right[:, :, :, :, :, k]) == @view(poolb.f[:, :, :, :, 1, :, exb.blocks[3][k]])
    end
    @test all(eachindex(exb.blocks[5])) do k
        @view(poolb.f_bc_z_left[:, :, :, :, :, k]) == @view(poola.f[:, :, :, :, :, 4, exa.blocks[6][k]])
    end
    @test all(eachindex(exa.blocks[6])) do k
        @view(poola.f_bc_z_right[:, :, :, :, :, k]) == @view(poolb.f[:, :, :, :, :, 1, exb.blocks[5][k]])
    end
end

@testset "MPI ghosts: 3D static partition" begin
    p0 = create_domain_partition_3d(0, 2, 1, 1, 4, 2, 2)
    p1 = create_domain_partition_3d(1, 2, 1, 1, 4, 2, 2)
    @test p0.ix_range == 1:2
    @test p1.ix_range == 3:4
    @test p0.iy_range == 1:2 && p0.iz_range == 1:2
    # With Py = Pz = 1 and periodic defaults, the y/z faces are the rank's own faces.
    @test p0.neighbors == (1, 1, 0, 0, 0, 0)
    @test p1.neighbors == (0, 0, 1, 1, 1, 1)

    p = create_domain_partition_3d(3, 2, 2, 1, 4, 4, 2)
    @test p.ix_range == 3:4
    @test p.iy_range == 3:4
    @test p.neighbors == (2, 2, 1, 1, 3, 3)    # everything wraps onto the partner rank

    q = create_domain_partition_3d(
        1, 2, 2, 1, 4, 4, 2; periodic_x = true, periodic_y = false, periodic_z = false
    )
    @test q.neighbors == (0, 0, -1, 3, -1, -1)
end

@testset "MPI ghosts: real MPI self-exchange" begin
    if GHOST_HAS_MPI && GHOST_NRANKS == 1
        # A 1×1×1 decomposition makes every face its own peer: the exchange still has to
        # complete and must deliver the opposite trace.
        _, pool, _, _ = create_dense_grid_3d3v(
            CPU(); Nx = 2, Ny = 2, Nz = 2, Nv = 2,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0)
        )
        nb = size(pool.f, 7)
        for b in 1:nb, β in 1:4, γ in 1:4, δ in 1:4
            for az in 1:4, ay in 1:4, ax in 1:4
                pool.f[β, γ, δ, ax, ay, az, b] = ax + 10ay + 100az
            end
        end
        part = create_domain_partition_3d(0, 1, 1, 1, 2, 2, 2)
        @test all(n -> n == 0, part.neighbors)
        ex = create_ghost_exchange(pool; nbr = part.neighbors)
        LingXiaoBoltz.mpi_ghost_exchange!(ex, pool, part, GHOST_COMM)
        # Slot k of the buffer carries the sender's k-th boundary block and is written into
        # this rank's k-th boundary block.  With a 1x1x1 partition the sender *is* this rank,
        # so the low-x blocks receive the high-x blocks' trace.  Interior blocks are never
        # written and are not part of the contract.
        @test all(eachindex(ex.blocks[1])) do k
            @view(pool.f_bc_x_left[:, :, :, :, :, k]) == @view(pool.f[:, :, :, 4, :, :, ex.blocks[2][k]])
        end
    elseif GHOST_HAS_MPI && GHOST_NRANKS in (2, 4)
        # One element per rank on a periodic Wx×Wy×1 grid.  Rank `r` fills its pool with
        # the constant `r + 1`, so every ghost plane must equal `neighbour + 1` — a
        # genuine cross-rank check of both the tag pairing and the periodic wrap.
        Px, Py, Pz = GHOST_NRANKS == 4 ? (2, 2, 1) : (2, 1, 1)
        _, pool, _, _ = create_dense_grid_3d3v(
            CPU(); Nx = 1, Ny = 1, Nz = 1, Nv = 2,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0)
        )
        pool.f .= Float64(GHOST_RANK + 1)
        part = create_domain_partition_3d(GHOST_RANK, Px, Py, Pz, Px, Py, Pz)
        @test part.n_ranks == GHOST_NRANKS
        ex = create_ghost_exchange(pool; nbr = part.neighbors)
        LingXiaoBoltz.mpi_ghost_exchange!(ex, pool, part, GHOST_COMM)

        planes = (
            pool.f_bc_x_left, pool.f_bc_x_right,
            pool.f_bc_y_left, pool.f_bc_y_right,
            pool.f_bc_z_left, pool.f_bc_z_right,
        )
        for i in 1:6
            nb = part.neighbors[i]
            nb >= 0 || continue
            @test all(planes[i] .== Float64(nb + 1))
        end

        # Token path end to end: `begin` returns the request vector, `wait` consumes it.
        # A skipped or mis-threaded wait would leave the ghost planes stale and show up as a
        # global mass drift.
        sim = Simulation(
            CPU(); dim = 3, Nx = Px, Ny = Py, Nz = Pz, Nv = 2,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            partition = part
        )
        @test size(sim.pool.f, 4) == 4          # one element per rank along x
        sim.pool.f .= 0.1 * (GHOST_RANK + 1)
        ex2 = create_ghost_exchange(sim.pool; nbr = part.neighbors)
        begin_fn = () -> LingXiaoBoltz.mpi_ghost_exchange_begin!(ex2, sim.pool, part, GHOST_COMM)
        wait_fn = tok -> LingXiaoBoltz.mpi_ghost_exchange_end!(ex2, sim.pool, GHOST_COMM, tok)

        m0 = global_reduce(sum(sim.pool.f), GHOST_COMM)
        for _ in 1:3
            step!(sim; dt = 1.0e-5, halo_begin = begin_fn, halo_wait = wait_fn)
        end
        @test all(isfinite, sim.pool.f)
        m1 = global_reduce(sum(sim.pool.f), GHOST_COMM)
        @test isapprox(m1, m0; rtol = 1.0e-10)
        # Every rank must see the same global total, not its local one.
        @test m1 > 0.0
        @test isapprox(m1, m0; rtol = 1.0e-10)

        # Vector form (momenta) reduces elementwise through the scalar method.
        pv = global_reduce([1.0, 2.0, 3.0], GHOST_COMM)
        @test pv ≈ [GHOST_NRANKS * 1.0, GHOST_NRANKS * 2.0, GHOST_NRANKS * 3.0]

        # Slice 3: domain totals must be conserved, not just the local sums.  The local
        # mass moves between ranks through the inter-rank face, so only the reduced value
        # is meaningful.
        sim.pool.f .= 0.1 * (GHOST_RANK + 1)
        mass_a = global_reduce(
            compute_total_mass(sim.pool, sim.basis, sim.grid, sim.mgr), GHOST_COMM
        )
        mom_a = global_reduce(
            compute_total_momentum(sim.pool, sim.basis, sim.grid, sim.mgr), GHOST_COMM
        )
        for _ in 1:3
            step!(sim; dt = 1.0e-5, halo_begin = begin_fn, halo_wait = wait_fn)
        end
        mass_b = global_reduce(
            compute_total_mass(sim.pool, sim.basis, sim.grid, sim.mgr), GHOST_COMM
        )
        mom_b = global_reduce(
            compute_total_momentum(sim.pool, sim.basis, sim.grid, sim.mgr), GHOST_COMM
        )
        @test isapprox(mass_b, mass_a; rtol = 1.0e-12)
        @test isapprox(mom_b, mom_a; rtol = 1.0e-10, atol = 1.0e-10)

        # Total energy: the hybrid scheme is not exactly conservative (sub-cycled Faraday
        # update, Ohm's law), so this is a pilot gate — loose enough not to encode the
        # current dissipation constant, tight enough to catch a missing halo (which shows
        # up as an O(1) drift).
        sim.pool.f .= 0.1 * (GHOST_RANK + 1)
        E0 = global_reduce(compute_energy_partition(sim).E_tot, GHOST_COMM)
        for _ in 1:3
            step!(sim; dt = 1.0e-5, halo_begin = begin_fn, halo_wait = wait_fn)
        end
        E1 = global_reduce(compute_energy_partition(sim).E_tot, GHOST_COMM)
        @test abs(E1 - E0) / abs(E0) < 1.0e-6
    end
end

@testset "MPI ghosts: halo callback is a no-op when absent" begin
    function make_sim()
        sim = Simulation(
            CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
        )
        sim.pool.f .= 0.1
        return sim
    end

    sim1 = make_sim()
    dt1 = step!(sim1; dt = 1.0e-3, halo_begin = nothing, halo_wait = nothing)
    @test dt1 > 0.0
    sim2 = make_sim()
    dt2 = step!(sim2; dt = 1.0e-3)
    @test dt2 == dt1
    @test all(sim1.pool.f .== sim2.pool.f)
    @test all(sim1.fields.Bx .== sim2.fields.Bx)
end

@testset "MPI ghosts: decoupled (Px, Pv) pack/unpack & 0-B host allocation" begin
    _, poola, _, _ = create_dense_grid_3d3v(
        CPU(); Nx = 2, Ny = 2, Nz = 2, Nv = 2, P = 4, Pv = 3,
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0)
    )
    _, poolb, _, _ = create_dense_grid_3d3v(
        CPU(); Nx = 2, Ny = 2, Nz = 2, Nv = 2, P = 4, Pv = 3,
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0)
    )
    for b in 1:size(poola.f, 7), az in 1:4, ay in 1:4, ax in 1:4, δ in 1:3, γ in 1:3, β in 1:3
        poola.f[β, γ, δ, ax, ay, az, b] = β + 10γ + 100δ + 1000ax + 10000ay + 100000az + 0.01 * b
    end
    exa = create_ghost_exchange(poola; nbr = (0, 1, 0, 1, 0, 1))
    exb = create_ghost_exchange(poolb; nbr = (0, 1, 0, 1, 0, 1))
    @test size(exa.send[1]) == (3, 3, 3, 4, 4, length(exa.blocks[1]))

    # Warm up and verify allocation-free host pack/unpack
    for ax in 1:3
        pack_ghost_elements!(exa, poola)
        copyto!(exb.recv[2ax - 1], exa.send[2ax])
    end

    @test warm_alloc(pack_ghost_elements!, exa, poola) == 0
    @test warm_alloc(unpack_ghost_elements!, poolb, exb) == 0

    @test all(eachindex(exb.blocks[1])) do k
        @view(poolb.f_bc_x_left[:, :, :, :, :, k]) == @view(poola.f[:, :, :, 4, :, :, exa.blocks[2][k]])
    end
    @test all(eachindex(exb.blocks[3])) do k
        @view(poolb.f_bc_y_left[:, :, :, :, :, k]) == @view(poola.f[:, :, :, :, 4, :, exa.blocks[4][k]])
    end
    @test all(eachindex(exb.blocks[5])) do k
        @view(poolb.f_bc_z_left[:, :, :, :, :, k]) == @view(poola.f[:, :, :, :, :, 4, exa.blocks[6][k]])
    end
end

@testset "Parallel VTK (.pvtr) collection export" begin
    mktempdir() do tmpdir
        Nx_g, Ny_g, Nz_g = 4, 2, 2
        Px, Py, Pz = 2, 1, 1
        outbase = joinpath(tmpdir, "dist_fields")
        pvtr_file = ""
        piece_files = String[]
        for r in 0:(Px * Py * Pz - 1)
            part = create_domain_partition_3d(r, Px, Py, Pz, Nx_g, Ny_g, Nz_g)
            sim = Simulation(
                CPU(); dim = 3, Nx = Nx_g, Ny = Ny_g, Nz = Nz_g, Nv = (2, 2, 2),
                x_bounds = (0.0, 4.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0),
                v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
                P = 3, partition = part
            )
            fill!(sim.fields.n, 1.0 + r)
            saved = write_vtk_fields(outbase, sim)
            if r == 0
                @test any(endswith(".pvtr"), saved)
                pvtr_file = first(filter(endswith(".pvtr"), saved))
            end
            append!(piece_files, filter(endswith(".vtr"), saved))
        end

        @test isfile(pvtr_file)
        @test length(piece_files) == 2
        @test all(isfile, piece_files)

        xml = read(pvtr_file, String)
        @test occursin("PRectilinearGrid", xml)
        # P = 3 => s = 2; global 4x2x2 elements => WholeExtent 0..8, 0..4, 0..4
        @test occursin("WholeExtent=\"0 8 0 4 0 4\"", xml)
        @test occursin("Extent=\"0 4 0 4 0 4\"", xml)
        @test occursin("Extent=\"4 8 0 4 0 4\"", xml)
    end
end

@testset "2D MPI: DomainPartition2D, ghost exchange, decoupled (Px, Pv), and .pvtr" begin
    # 1. Partition geometry & 4-face neighbor table
    p0 = create_domain_partition_2d(0, 2, 2, 4, 4)
    p3 = create_domain_partition_2d(3, 2, 2, 4, 4)
    @test p0.ix_range == 1:2 && p0.iy_range == 1:2
    @test p3.ix_range == 3:4 && p3.iy_range == 3:4
    @test p0.neighbors == (1, 1, 2, 2)
    @test p3.neighbors == (2, 2, 1, 1)

    q = create_domain_partition_2d(1, 2, 2, 4, 4; periodic_x = true, periodic_y = false)
    @test q.neighbors == (0, 0, -1, 3)

    # 2. ArgumentError validation for partition / dim mismatch
    p3d = create_domain_partition_3d(0, 2, 1, 1, 4, 2, 2)
    @test_throws ArgumentError Simulation(CPU(); dim = 2, Nx = 4, Ny = 2, Nv = 2, partition = p3d)
    @test_throws ArgumentError Simulation(CPU(); dim = 3, Nx = 4, Ny = 2, Nz = 2, Nv = 2, partition = p0)
    @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, partition = p0)

    # 3. 2D3V ghost pack/unpack with decoupled (Px = 4, Pv = 2), 0-B host alloc, and cleared local periodic wrap
    _, poola, _, _ = create_dense_grid_2d3v(
        CPU(); Nx = 2, Ny = 2, Nv = 2, P = 4, Pv = 2,
        x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0)
    )
    _, poolb, _, _ = create_dense_grid_2d3v(
        CPU(); Nx = 2, Ny = 2, Nv = 2, P = 4, Pv = 2,
        x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0)
    )
    for b in 1:size(poola.f, 6), ay in 1:4, ax in 1:4, δ in 1:2, γ in 1:2, β in 1:2
        poola.f[β, γ, δ, ax, ay, b] = β + 10γ + 100δ + 1000ax + 10000ay + 0.01 * b
    end
    exa = create_ghost_exchange(poola; nbr = (0, 1, 0, 1))
    exb = create_ghost_exchange(poolb; nbr = (0, 1, 0, 1))
    @test exa.dim == 2
    @test size(exa.send[1]) == (2, 2, 2, 4, length(exa.blocks[1]))
    # Local periodic wrap must be replaced with compact negative slots on active MPI faces
    @test all(poolb.neighbors[2, b] == -Int32(k) for (k, b) in enumerate(exb.blocks[1]))
    @test all(poola.neighbors[1, b] == -Int32(k) for (k, b) in enumerate(exa.blocks[2]))
    @test all(poolb.neighbors[4, b] == -Int32(k) for (k, b) in enumerate(exb.blocks[3]))
    @test all(poola.neighbors[3, b] == -Int32(k) for (k, b) in enumerate(exa.blocks[4]))

    pack_ghost_elements!(exa, poola)
    copyto!(exb.recv[1], exa.send[2])
    copyto!(exb.recv[3], exa.send[4])

    @test warm_alloc(pack_ghost_elements!, exa, poola) == 0
    @test warm_alloc(unpack_ghost_elements!, poolb, exb) == 0

    @test all(eachindex(exb.blocks[1])) do k
        @view(poolb.f_bc_x_left[:, :, :, :, k]) == @view(poola.f[:, :, :, 4, :, exa.blocks[2][k]])
    end
    @test all(eachindex(exb.blocks[3])) do k
        @view(poolb.f_bc_y_left[:, :, :, :, k]) == @view(poola.f[:, :, :, :, 4, exa.blocks[4][k]])
    end

    # 4. 2D3V partitioned Simulation + step! + .pvtr export
    mktempdir() do tmpdir
        Nx_g, Ny_g = 4, 2
        Px, Py = 2, 1
        outbase = joinpath(tmpdir, "dist_fields_2d")
        pvtr_file = ""
        piece_files = String[]
        for r in 0:(Px * Py - 1)
            part = create_domain_partition_2d(r, Px, Py, Nx_g, Ny_g)
            sim = Simulation(
                CPU(); dim = 2, Nx = Nx_g, Ny = Ny_g, Nv = (2, 2, 2),
                x_bounds = (0.0, 4.0), y_bounds = (0.0, 2.0),
                v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
                P = 3, partition = part
            )
            @test size(sim.fields.n, 3) == 2 && size(sim.fields.n, 4) == 2
            @test sim.grid.xmin ≈ 2.0 * r
            sim.pool.f .= 0.1 * (r + 1)
            step!(sim; dt = 1.0e-4, apply_limiter = false)
            @test all(isfinite, sim.pool.f)
            fill!(sim.fields.n, 1.0 + r)
            saved = write_vtk_fields(outbase, sim)
            if r == 0
                @test any(endswith(".pvtr"), saved)
                pvtr_file = first(filter(endswith(".pvtr"), saved))
            end
            append!(piece_files, filter(endswith(".vtr"), saved))
        end
        @test isfile(pvtr_file)
        @test length(piece_files) == 2
        @test all(isfile, piece_files)
        xml = read(pvtr_file, String)
        @test occursin("PRectilinearGrid", xml)
        # P = 3 => s = 2; global 4x2 elements => WholeExtent 0..8, 0..4, 0..0
        @test occursin("WholeExtent=\"0 8 0 4 0 0\"", xml)
        @test occursin("Extent=\"0 4 0 4 0 0\"", xml)
        @test occursin("Extent=\"4 8 0 4 0 0\"", xml)
    end
end

function _init_cosine_f!(sim, ix_off::Int, dx::Float64, Lx::Float64)
    s = size(sim.pool.f, 4)
    coords = Array(sim.pool.block_coords)
    f_host = Array(sim.pool.f)
    for b in 1:size(coords, 2)
        ix_glob = coords[1, b] + ix_off
        xmid = (ix_glob - 0.5) * dx
        amp = 1.0 + 0.25 * cos(2π * xmid / Lx)
        @inbounds for az in axes(f_host, 6), ay in axes(f_host, 5), ax in 1:s, δ in 1:s, γ in 1:s, β in 1:s
            f_host[β, γ, δ, ax, ay, az, b] = 0.05 * amp
        end
    end
    copyto!(sim.pool.f, f_host)
    return nothing
end

@testset "M2D: 2-Rank vs 1-Rank Distributed Simulation Parity (3D3V)" begin
    Nx_g, Ny_g, Nz_g = 4, 2, 2
    Lx, Ly, Lz = 4.0, 2.0, 2.0
    dx = Lx / Nx_g
    v_b = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
    dt = 1.0e-5
    nsteps = 3

    # Deterministic 1-rank global reference
    sim_ref = Simulation(
        CPU(); dim = 3, Nx = Nx_g, Ny = Ny_g, Nz = Nz_g, Nv = 2,
        x_bounds = (0.0, Lx), y_bounds = (0.0, Ly), z_bounds = (0.0, Lz),
        v_bounds = v_b, partition = nothing,
    )
    _init_cosine_f!(sim_ref, 0, dx, Lx)
    for _ in 1:nsteps
        step!(sim_ref; dt = dt, apply_limiter = false)
    end
    mass_ref = compute_total_mass(sim_ref.pool, sim_ref.basis, sim_ref.grid, sim_ref.mgr)
    mom_ref = compute_total_momentum(sim_ref.pool, sim_ref.basis, sim_ref.grid, sim_ref.mgr)
    E_ref = compute_energy_partition(sim_ref).E_tot

    if GHOST_HAS_MPI && GHOST_NRANKS == 2
        Px, Py, Pz = 2, 1, 1
        part = create_domain_partition_3d(GHOST_RANK, Px, Py, Pz, Nx_g, Ny_g, Nz_g)
        sim_mpi = Simulation(
            CPU(); dim = 3, Nx = Nx_g, Ny = Ny_g, Nz = Nz_g, Nv = 2,
            x_bounds = (0.0, Lx), y_bounds = (0.0, Ly), z_bounds = (0.0, Lz),
            v_bounds = v_b, partition = part,
        )
        _init_cosine_f!(sim_mpi, first(part.ix_range) - 1, dx, Lx)
        ex = create_ghost_exchange(sim_mpi.pool; nbr = part.neighbors)
        begin_fn = () -> LingXiaoBoltz.mpi_ghost_exchange_begin!(ex, sim_mpi.pool, part, GHOST_COMM)
        wait_fn = tok -> LingXiaoBoltz.mpi_ghost_exchange_end!(ex, sim_mpi.pool, GHOST_COMM, tok)

        for _ in 1:nsteps
            step!(sim_mpi; dt = dt, apply_limiter = false, halo_begin = begin_fn, halo_wait = wait_fn)
        end

        mass_mpi = global_reduce(
            compute_total_mass(sim_mpi.pool, sim_mpi.basis, sim_mpi.grid, sim_mpi.mgr), GHOST_COMM,
        )
        mom_mpi = global_reduce(
            compute_total_momentum(sim_mpi.pool, sim_mpi.basis, sim_mpi.grid, sim_mpi.mgr), GHOST_COMM,
        )
        E_mpi = global_reduce(compute_energy_partition(sim_mpi).E_tot, GHOST_COMM)

        @test isapprox(mass_mpi, mass_ref; rtol = 1.0e-12)
        @test isapprox(mom_mpi, mom_ref; atol = 1.0e-12, rtol = 1.0e-12)
        @test isapprox(E_mpi, E_ref; rtol = 1.0e-12)

        # Verify local subdomain per-block f matches corresponding global block slice on 1-rank ref
        c_ref = Array(sim_ref.pool.block_coords)
        c_loc = Array(sim_mpi.pool.block_coords)
        f_ref = Array(sim_ref.pool.f)
        f_loc = Array(sim_mpi.pool.f)
        ref_map = Dict{NTuple{6, Int}, Int}()
        for b in 1:size(c_ref, 2)
            ref_map[(c_ref[1, b], c_ref[2, b], c_ref[3, b], c_ref[4, b], c_ref[5, b], c_ref[6, b])] = b
        end
        ix_off = first(part.ix_range) - 1
        max_block_diff = 0.0
        for b in 1:size(c_loc, 2)
            key = (c_loc[1, b] + ix_off, c_loc[2, b], c_loc[3, b], c_loc[4, b], c_loc[5, b], c_loc[6, b])
            b_ref = ref_map[key]
            d = maximum(abs, @view(f_loc[:, :, :, :, :, :, b]) .- @view(f_ref[:, :, :, :, :, :, b_ref]))
            d > max_block_diff && (max_block_diff = d)
        end
        max_global_diff = global_reduce(max_block_diff, GHOST_COMM)
        @test max_global_diff < 1.0e-12
    else
        @test isfinite(mass_ref) && isfinite(E_ref)
    end
end
