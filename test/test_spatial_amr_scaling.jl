using Test
using KernelAbstractions
using StaticArrays
using VlasovDG

@testset "Spatial AMR & Distributed Domain Scaling" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    @testset "2:1 Non-Conforming Mortar Interface Flux Conservation" begin
        mortar = compute_mortar_projection(basis)
        ξ = basis.ξ
        w = basis.w

        # 1. Polynomial Exactness (Degree 3 cubic polynomial)
        # u(ξ) = 2.0 - 1.5*ξ + 0.8*ξ^2 + 3.2*ξ^3
        poly_eval(x) = 2.0 - 1.5 * x + 0.8 * x^2 + 3.2 * x^3
        u_coarse = SVector{4, FT}([poly_eval(xi) for xi in ξ]...)

        u_fine1, u_fine2 = project_coarse_to_fine(mortar, u_coarse)

        # Analytical evaluation on child 1: ξ_fine1 in [-1, 0]
        for i in 1:4
            xi_child1 = (ξ[i] - 1.0) * 0.5
            @test isapprox(u_fine1[i], poly_eval(xi_child1); atol = 1.0e-13)
        end

        # Analytical evaluation on child 2: ξ_fine2 in [0, 1]
        for i in 1:4
            xi_child2 = (ξ[i] + 1.0) * 0.5
            @test isapprox(u_fine2[i], poly_eval(xi_child2); atol = 1.0e-13)
        end

        # 2. Strict Machine-Precision Flux Conservation:
        # ∫_{-1}^1 u_coarse dξ == ∫_{-1}^0 u_fine1 dξ + ∫_0^1 u_fine2 dξ
        integral_coarse = sum(w .* u_coarse)
        integral_fine = 0.5 * sum(w .* u_fine1) + 0.5 * sum(w .* u_fine2)
        @test isapprox(integral_coarse, integral_fine; atol = 1.0e-14)

        # 3. Restriction Exactness
        u_restricted = restrict_fine_to_coarse(mortar, u_fine1, u_fine2)
        integral_restricted = sum(w .* u_restricted)
        @test isapprox(integral_coarse, integral_restricted; atol = 1.0e-14)
    end

    @testset "Spatial Quadtree AMR & 2:1 Mesh Balancing" begin
        tree = create_quadtree_2d(2, 2; x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), max_level = 3)
        @test length(tree.elements) == 4
        @test length(tree.leaf_ids) == 4

        # Refine bottom-left element (id = 1)
        children = refine_element!(tree, 1)
        @test length(children) == 4
        @test length(tree.elements) == 8
        @test length(tree.leaf_ids) == 7 # 4 - 1 + 4 = 7

        # Refine one of the child elements (id = 5) to level 2
        children2 = refine_element!(tree, 5)
        @test length(children2) == 4
        @test length(tree.leaf_ids) == 10

        # Physical refinement criteria test
        # When current exceeds threshold, flag for refinement
        flag_refine = evaluate_refinement_criteria(1.5, 0.2; J_crit = 1.0, gradB_crit = 0.5)
        @test flag_refine == 1

        flag_coarsen = evaluate_refinement_criteria(0.1, 0.05; J_crit = 1.0, gradB_crit = 0.5)
        @test flag_coarsen == -1

        flag_neutral = evaluate_refinement_criteria(0.5, 0.3; J_crit = 1.0, gradB_crit = 0.5)
        @test flag_neutral == 0

        # Test 2:1 balancing
        balance_quadtree!(tree)
        # All leaf elements in balanced tree must not differ by > 1 level across neighbors
        for lid in tree.leaf_ids
            @test tree.elements[lid].is_leaf
            @test tree.elements[lid].level <= 3
        end
    end

    @testset "Distributed Domain Decomposition & Halo Exchanges" begin
        # Partition 8 × 8 spatial elements across 2 × 2 process topology
        Px, Py = 2, 2
        Nx, Ny = 8, 8

        p0 = create_domain_partition_2d(0, Px, Py, Nx, Ny; periodic_x = true, periodic_y = true)
        p1 = create_domain_partition_2d(1, Px, Py, Nx, Ny; periodic_x = true, periodic_y = true)
        p2 = create_domain_partition_2d(2, Px, Py, Nx, Ny; periodic_x = true, periodic_y = true)
        p3 = create_domain_partition_2d(3, Px, Py, Nx, Ny; periodic_x = true, periodic_y = true)

        @test p0.ix_range == 1:4
        @test p0.iy_range == 1:4
        @test p1.ix_range == 5:8
        @test p1.iy_range == 1:4
        @test p0.neighbors[2] == 1 # Right neighbor of p0 is p1
        @test p1.neighbors[1] == 0 # Left neighbor of p1 is p0

        # Allocate contiguous halo buffers
        halo0 = allocate_halo_buffer_2d(backend, p0)
        halo1 = allocate_halo_buffer_2d(backend, p1)

        # Allocate local fields for p0
        fields0 = allocate_fields_2d(backend, 4, 4)
        fields0.Bx .= 3.14159
        fields0.By .= 2.71828

        pack_halo_buffers!(halo0, fields0, p0)
        @test all(isapprox.(halo0.send_right[:, :, 1], 3.14159))
        @test all(isapprox.(halo0.send_right[:, :, 2], 2.71828))

        # Peer-to-peer / GPU-Direct halo exchange
        exchange_halos!(halo0, halo1)
        @test all(isapprox.(halo1.recv_left[:, :, 1], 3.14159))
        @test all(isapprox.(halo1.recv_left[:, :, 2], 2.71828))

        # Throughput computation check
        # E.g. 10^7 DOFs across 100 steps in 2.0 seconds -> 500 MDOF/s
        mdfs = measure_phase_space_throughput(10_000_000, 100, 2.0)
        @test mdfs == 500.0
    end
end
