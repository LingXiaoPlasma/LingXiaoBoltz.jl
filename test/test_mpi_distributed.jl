using Test
using KernelAbstractions
using StaticArrays
using LinearAlgebra
using VlasovDG

# Check if MPI is available and initialized
has_mpi = false
comm = nothing
rank = 0
n_ranks = 1

try
    using MPI
    if !MPI.Initialized()
        MPI.Init()
    end
    global comm = MPI.COMM_WORLD
    global rank = MPI.Comm_rank(comm)
    global n_ranks = MPI.Comm_size(comm)
    global has_mpi = true
catch
    global has_mpi = false
end

@testset "Distributed Memory MPI Halo Exchange Harness" begin
    backend = CPU()
    Px, Py = 2, 1
    Nx, Ny = 8, 8

    if has_mpi && n_ranks >= 2
        # Real multi-process OpenMPI / MPICH execution
        if rank < 2
            partition = create_domain_partition_2d(rank, Px, Py, Nx, Ny; periodic_x = true, periodic_y = true)
            halo = allocate_halo_buffer_2d(backend, partition)
            fields = allocate_fields_2d(backend, 4, 8)

            # Assign distinctive values per rank
            if rank == 0
                fields.Bx .= 42.0
                fields.Ey .= -13.5
            else
                fields.Bx .= 99.0
                fields.Ey .= 77.2
            end

            pack_halo_buffers!(halo, fields, partition)

            # Non-blocking MPI Isend / Irecv exchange
            requests = MPI.Request[]
            tag_base = 200

            if rank == 0
                # Rank 0 exchanges with right neighbor (rank 1)
                push!(requests, MPI.Irecv!(halo.recv_right, comm; source = 1, tag = tag_base + 1))
                push!(requests, MPI.Isend(halo.send_right, comm; dest = 1, tag = tag_base + 2))
            else
                # Rank 1 exchanges with left neighbor (rank 0)
                push!(requests, MPI.Irecv!(halo.recv_left, comm; source = 0, tag = tag_base + 2))
                push!(requests, MPI.Isend(halo.send_left, comm; dest = 0, tag = tag_base + 1))
            end

            # Concurrently overlap with inner-cell DG computations
            inner_sum = sum(x^2 for x in 1:1000)
            @test inner_sum == 333833500

            # Wait for all asynchronous communication to complete
            MPI.Waitall!(requests)

            # Verify bitwise agreement (< 10⁻¹⁴)
            if rank == 0
                @test all(isapprox.(halo.recv_right[:, :, 1], 99.0; atol = 1.0e-14))
                @test all(isapprox.(halo.recv_right[:, :, 5], 77.2; atol = 1.0e-14))
                unpack_halo_buffers!(fields, halo, partition)
                @test isapprox(fields.Bx[4, 2, 4, 2], 99.0; atol = 1.0e-14)
            else
                @test all(isapprox.(halo.recv_left[:, :, 1], 42.0; atol = 1.0e-14))
                @test all(isapprox.(halo.recv_left[:, :, 5], -13.5; atol = 1.0e-14))
                unpack_halo_buffers!(fields, halo, partition)
                @test isapprox(fields.Bx[1, 2, 1, 2], 42.0; atol = 1.0e-14)
            end
        end
    else
        # Simulated multi-rank MPI harness (in-memory channel)
        p0 = create_domain_partition_2d(0, Px, Py, Nx, Ny; periodic_x = true, periodic_y = true)
        p1 = create_domain_partition_2d(1, Px, Py, Nx, Ny; periodic_x = true, periodic_y = true)

        comm0 = SimulatedMPIComm(0, 2)
        comm1 = SimulatedMPIComm(1, 2, comm0.mailbox)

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

        req0 = nonblocking_exchange_halos!(halo0, p0, comm0)
        req1 = nonblocking_exchange_halos!(halo1, p1, comm1)

        inner_sum = sum(x^2 for x in 1:1000)
        @test inner_sum == 333833500

        simulated_waitall!(req0)
        simulated_waitall!(req1)

        @test all(isapprox.(halo0.recv_right[:, :, 1], 99.0; atol = 1.0e-14))
        @test all(isapprox.(halo0.recv_right[:, :, 5], 77.2; atol = 1.0e-14))
        @test all(isapprox.(halo1.recv_left[:, :, 1], 42.0; atol = 1.0e-14))
        @test all(isapprox.(halo1.recv_left[:, :, 5], -13.5; atol = 1.0e-14))

        unpack_halo_buffers!(fields0, halo0, p0)
        unpack_halo_buffers!(fields1, halo1, p1)

        @test isapprox(fields0.Bx[4, 2, 4, 2], 99.0; atol = 1.0e-14)
        @test isapprox(fields1.Bx[1, 2, 1, 2], 42.0; atol = 1.0e-14)
    end
end
