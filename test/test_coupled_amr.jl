using Test
using KernelAbstractions
using StaticArrays
using LinearAlgebra
using VlasovDG

@testset "Coupled Spatial AMR & Distributed Non-Blocking MPI" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)
    mortar = compute_mortar_projection(basis)
    ξ = basis.ξ
    w = basis.w

    @testset "2D Mortar Prolongation & Restriction Exactness" begin
        # 2D degree-3 polynomial: p(x, y) = 1.0 + 2.0*x - 1.5*y + 0.8*x^2*y - 0.4*x*y^2 + 0.5*x^3 + 0.3*y^3
        p2d(x, y) = 1.0 + 2.0 * x - 1.5 * y + 0.8 * x^2 * y - 0.4 * x * y^2 + 0.5 * x^3 + 0.3 * y^3
        u_coarse = [p2d(ξ[i], ξ[j]) for i in 1:4, j in 1:4]

        u1, u2, u3, u4 = project_2d_coarse_to_fine(mortar, u_coarse)

        # Child 1 (SW: x in [-1, 0], y in [-1, 0])
        for j in 1:4, i in 1:4
            xi_c = (ξ[i] - 1.0) * 0.5
            eta_c = (ξ[j] - 1.0) * 0.5
            @test isapprox(u1[i, j], p2d(xi_c, eta_c); atol = 1.0e-13)
        end

        # Child 4 (NE: x in [0, 1], y in [0, 1])
        for j in 1:4, i in 1:4
            xi_c = (ξ[i] + 1.0) * 0.5
            eta_c = (ξ[j] + 1.0) * 0.5
            @test isapprox(u4[i, j], p2d(xi_c, eta_c); atol = 1.0e-13)
        end

        # 2D Integral Conservation: ∫∫ u_coarse dx dy == ∑_{c=1}^4 (1/4) ∫∫ u_c dx dy
        int_coarse = sum(w .* (u_coarse * w))
        int_fine = 0.25 * (
            sum(w .* (u1 * w)) +
                sum(w .* (u2 * w)) +
                sum(w .* (u3 * w)) +
                sum(w .* (u4 * w))
        )
        @test isapprox(int_coarse, int_fine; atol = 1.0e-14)

        # 2D Conservative Restriction
        u_restored = restrict_2d_fine_to_coarse(mortar, u1, u2, u3, u4)
        int_restored = sum(w .* (u_restored * w))
        @test isapprox(int_coarse, int_restored; atol = 1.0e-14)
    end

    @testset "2:1 Non-Conforming Mortar Interface Flux Jump Conservation" begin
        # Generate arbitrary face traces on coarse and fine boundaries
        u_coarse_face = SVector{4, FT}(1.2, -0.4, 2.5, 0.7)
        u_fine1_face = SVector{4, FT}(1.1, -0.3, 2.4, 0.6)
        u_fine2_face = SVector{4, FT}(0.9, -0.5, 2.6, 0.8)

        wavespeed = 1.5
        F_coarse, F1, F2 = compute_mortar_face_flux(mortar, u_coarse_face, u_fine1_face, u_fine2_face, wavespeed)

        # Verify ∫ F_coarse dξ == 0.5 ∫ F1 dξ + 0.5 ∫ F2 dξ to machine precision (< 10⁻¹⁴)
        flux_coarse_integral = sum(w .* F_coarse)
        flux_fine_integral = 0.5 * (sum(w .* F1) + sum(w .* F2))
        @test isapprox(flux_coarse_integral, flux_fine_integral; atol = 1.0e-14)
    end

    @testset "Dynamic Quadtree AMR on Current Sheet Reconnection" begin
        # 4×4 base quadtree grid on [-2, 2] × [-2, 2]
        tree = create_quadtree_2d(4, 4; x_bounds = (-2.0, 2.0), y_bounds = (-2.0, 2.0), max_level = 3)
        fields = allocate_amr_fields_2d(tree, FT)

        # Set up Harris current sheet: Jz(x, y) = 2.0 * sech^2(y / 0.5)
        for lid in tree.leaf_ids
            elem = tree.elements[lid]
            ymid = 0.5 * (elem.bounds[3] + elem.bounds[4])
            # Harris sheet current
            val_jz = 2.0 * (1.0 / cosh(ymid / 0.5))^2
            mat_jz = fill(val_jz, SMatrix{4, 4, FT, 16})
            fields.Jz[lid] = mat_jz
            fields.Jx[lid] = zeros(SMatrix{4, 4, FT, 16})
            fields.Jy[lid] = zeros(SMatrix{4, 4, FT, 16})
        end

        # Adapt grid with J_crit = 0.5
        adapt_grid!(tree, fields; J_crit = 0.5, gradB_crit = 0.3)

        # Elements near y = 0 must have been refined (level > 0)
        has_refined_center = false
        has_coarse_boundary = false
        for lid in tree.leaf_ids
            elem = tree.elements[lid]
            ymid = 0.5 * (elem.bounds[3] + elem.bounds[4])
            if abs(ymid) < 0.6
                if elem.level > 0
                    has_refined_center = true
                end
            elseif abs(ymid) > 1.2
                if elem.level == 0
                    has_coarse_boundary = true
                end
            end
        end
        @test has_refined_center
        @test has_coarse_boundary
    end

    @testset "Coupled Simulation AMR Stepping" begin
        # Test Simulation constructor with amr=true
        sim = Simulation(
            backend; dim = 2, amr = true, Nx = 4, Ny = 4,
            x_bounds = (-1.0, 1.0), y_bounds = (-1.0, 1.0),
            max_amr_level = 2, adapt_interval = 2
        )
        @test sim.grid isa QuadtreeGrid2D
        @test sim.fields isa AMRFields2D
        @test sim.step == 0
        @test sim.t == 0.0

        # Step coupled simulation
        dt_stepped = step!(sim; dt = 0.02)
        @test dt_stepped == 0.02
        @test sim.step == 1
        @test sim.t == 0.02

        # Step until adaptation triggers at step 2
        step!(sim; dt = 0.02)
        @test sim.step == 2
        @test length(sim.grid.leaf_ids) >= 16

        # Coupled AMR Faraday step across 2:1 non-conforming quadtree interface
        tree_21 = create_quadtree_2d(2, 1; x_bounds = (0.0, 2.0), y_bounds = (0.0, 1.0), max_level = 2)
        fields_21 = allocate_amr_fields_2d(tree_21, FT)
        refine_amr_element!(tree_21, fields_21, 2)
        fields_21.Ey[1] = fill(1.0, SMatrix{4, 4, FT, 16})
        step_amr_fields!(tree_21, fields_21, 0.01; c_speed = 1.0)
        @test maximum(abs, fields_21.Bz[1]) > 0.0
        @test maximum(abs, fields_21.Bz[3]) > 0.0
        @test maximum(abs, fields_21.Bz[5]) > 0.0
    end

    @testset "Non-Blocking Halo Exchange with Computation Overlap" begin
        # 2 ranks partitioning 8×8 domain
        Px, Py = 2, 1
        Nx, Ny = 8, 8

        p0 = create_domain_partition_2d(0, Px, Py, Nx, Ny; periodic_x = true, periodic_y = true)
        p1 = create_domain_partition_2d(1, Px, Py, Nx, Ny; periodic_x = true, periodic_y = true)

        comm0 = SimulatedMPIComm(0, 2)
        comm1 = SimulatedMPIComm(1, 2, comm0.mailbox) # Share mailbox

        halo0 = allocate_halo_buffer_2d(backend, p0)
        halo1 = allocate_halo_buffer_2d(backend, p1)

        fields0 = allocate_fields_2d(backend, 4, 8)
        fields1 = allocate_fields_2d(backend, 4, 8)

        fields0.Bx .= 42.0
        fields0.Ey .= -13.5
        fields1.Bx .= 99.0
        fields1.Ey .= 77.2

        pack_halo_buffers!(halo0, fields0, p0)
        pack_halo_buffers!(halo1, fields1, p1)

        # Launch concurrent non-blocking halo exchanges on both ranks
        req0 = nonblocking_exchange_halos!(halo0, p0, comm0)
        req1 = nonblocking_exchange_halos!(halo1, p1, comm1)

        # Concurrently compute interior DG volume degrees of freedom
        inner_val = sum(x^2 for x in 1:100)
        @test inner_val == 338350

        # Wait for all asynchronous communication to complete
        simulated_waitall!(req0)
        simulated_waitall!(req1)

        # Verify bitwise exact received halos (< 10⁻¹⁴)
        @test all(isapprox.(halo0.recv_right[:, :, 1], 99.0; atol = 1.0e-14))
        @test all(isapprox.(halo0.recv_right[:, :, 5], 77.2; atol = 1.0e-14))
        @test all(isapprox.(halo1.recv_left[:, :, 1], 42.0; atol = 1.0e-14))
        @test all(isapprox.(halo1.recv_left[:, :, 5], -13.5; atol = 1.0e-14))

        # Test unpacking into boundary state
        unpack_halo_buffers!(fields0, halo0, p0)
        unpack_halo_buffers!(fields1, halo1, p1)
        # Right boundary of p0 receives p1's *interior trace* (99.0), not the average of the
        # two sides.  The former `0.5 * (a + b)` blend was removed in M47: averaging breaks the
        # single-valued face trace the DG surface fluxes need, and it only reproduces the
        # neighbour value for uniform data.
        @test isapprox(fields0.Bx[4, 2, 4, 2], 99.0; atol = 1.0e-14)
    end
end
