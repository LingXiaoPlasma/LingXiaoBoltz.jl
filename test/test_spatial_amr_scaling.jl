using Test
using KernelAbstractions
using VlasovDG

@testset "Distributed Domain Scaling" begin
    backend = CPU()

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
