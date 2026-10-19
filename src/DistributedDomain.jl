module DistributedDomain

using KernelAbstractions
using StaticArrays
using ..Grids2D: PhaseGrid2D3V, HybridFields2D

export DomainPartition2D, HaloBuffer2D,
    create_domain_partition_2d, allocate_halo_buffer_2d,
    pack_halo_buffers!, unpack_halo_buffers!, exchange_halos!,
    measure_phase_space_throughput,
    SimulatedMPIComm, SimulatedMPIRequest, simulated_waitall!,
    nonblocking_exchange_halos!, overlap_halo_exchange!,
    mpi_exchange_halos!, mpi_waitall!

"""
    DomainPartition2D

Distributed spatial domain decomposition for 2D3V hybrid Vlasov-Maxwell systems:
- `rank`: Current partition rank (0-indexed)
- `n_ranks`: Total number of partitions (Px × Py)
- `Px, Py`: Process topology grid dimensions
- `ix_range, iy_range`: Global spatial index ranges owned by this rank
- `neighbors`: (left, right, bottom, top) neighbor rank IDs (-1 if non-periodic boundary)
"""
struct DomainPartition2D
    rank::Int
    n_ranks::Int
    Px::Int
    Py::Int
    ix_range::UnitRange{Int}
    iy_range::UnitRange{Int}
    neighbors::NTuple{4, Int} # (left, right, bottom, top)
end

"""
    HaloBuffer2D{A <: AbstractArray}

Contiguous halo exchange buffers for non-blocking inter-rank transfers and GPU-Direct RDMA:
- Stores 4-node GLL face values for electromagnetic fields and moments
"""
struct HaloBuffer2D{A <: AbstractArray{Float64, 3}}
    send_left::A
    recv_left::A
    send_right::A
    recv_right::A
    send_bottom::A
    recv_bottom::A
    send_top::A
    recv_top::A
end

"""
    create_domain_partition_2d(rank, Px, Py, Nx, Ny; periodic_x=true, periodic_y=true)

Create a 2D Cartesian spatial partition for rank `rank` (0 to Px*Py - 1).
"""
function create_domain_partition_2d(
        rank::Int, Px::Int, Py::Int, Nx::Int, Ny::Int;
        periodic_x::Bool = true, periodic_y::Bool = true
    )
    n_ranks = Px * Py
    rx = rank % Px
    ry = rank ÷ Px

    # Compute even chunk distribution
    chunk_x = Nx ÷ Px
    chunk_y = Ny ÷ Py

    ix_start = rx * chunk_x + 1
    ix_end = (rx == Px - 1) ? Nx : (rx + 1) * chunk_x

    iy_start = ry * chunk_y + 1
    iy_end = (ry == Py - 1) ? Ny : (ry + 1) * chunk_y

    # Determine neighbor ranks
    left_rx = rx == 0 ? (periodic_x ? Px - 1 : -1) : rx - 1
    right_rx = rx == Px - 1 ? (periodic_x ? 0 : -1) : rx + 1
    bot_ry = ry == 0 ? (periodic_y ? Py - 1 : -1) : ry - 1
    top_ry = ry == Py - 1 ? (periodic_y ? 0 : -1) : ry + 1

    left_rank = left_rx == -1 ? -1 : left_rx + ry * Px
    right_rank = right_rx == -1 ? -1 : right_rx + ry * Px
    bot_rank = bot_ry == -1 ? -1 : rx + bot_ry * Px
    top_rank = top_ry == -1 ? -1 : rx + top_ry * Px

    neighbors = (left_rank, right_rank, bot_rank, top_rank)

    return DomainPartition2D(
        rank, n_ranks, Px, Py,
        ix_start:ix_end, iy_start:iy_end,
        neighbors
    )
end

"""
    allocate_halo_buffer_2d(backend, partition::DomainPartition2D; n_fields=6)

Allocate contiguous device memory for spatial halo communication.
"""
function allocate_halo_buffer_2d(backend, partition::DomainPartition2D; n_fields::Int = 6)
    Ny_loc = length(partition.iy_range)
    Nx_loc = length(partition.ix_range)

    # Left / Right boundaries: 4 GLL nodes in y, Ny_loc elements, n_fields
    s_left = KernelAbstractions.zeros(backend, Float64, 4, Ny_loc, n_fields)
    r_left = KernelAbstractions.zeros(backend, Float64, 4, Ny_loc, n_fields)
    s_right = KernelAbstractions.zeros(backend, Float64, 4, Ny_loc, n_fields)
    r_right = KernelAbstractions.zeros(backend, Float64, 4, Ny_loc, n_fields)

    # Bottom / Top boundaries: 4 GLL nodes in x, Nx_loc elements, n_fields
    s_bot = KernelAbstractions.zeros(backend, Float64, 4, Nx_loc, n_fields)
    r_bot = KernelAbstractions.zeros(backend, Float64, 4, Nx_loc, n_fields)
    s_top = KernelAbstractions.zeros(backend, Float64, 4, Nx_loc, n_fields)
    r_top = KernelAbstractions.zeros(backend, Float64, 4, Nx_loc, n_fields)

    return HaloBuffer2D(s_left, r_left, s_right, r_right, s_bot, r_bot, s_top, r_top)
end

"""
    pack_halo_buffers!(halo::HaloBuffer2D, fields::HybridFields2D, partition::DomainPartition2D)

Pack spatial boundary nodal values into contiguous halo send buffers.
"""
function pack_halo_buffers!(halo::HaloBuffer2D, fields::HybridFields2D, partition::DomainPartition2D)
    Ny_loc = length(partition.iy_range)
    Nx_loc = length(partition.ix_range)

    # Pack Left Face (ix = 1, ax = 1)
    for f_idx in 1:6
        arr = f_idx == 1 ? fields.Bx :
            f_idx == 2 ? fields.By :
            f_idx == 3 ? fields.Bz :
            f_idx == 4 ? fields.Ex :
            f_idx == 5 ? fields.Ey : fields.Ez

        for iy in 1:Ny_loc, ay in 1:4
            halo.send_left[ay, iy, f_idx] = arr[1, ay, 1, iy]
            halo.send_right[ay, iy, f_idx] = arr[4, ay, Nx_loc, iy]
        end

        for ix in 1:Nx_loc, ax in 1:4
            halo.send_bottom[ax, ix, f_idx] = arr[ax, 1, ix, 1]
            halo.send_top[ax, ix, f_idx] = arr[ax, 4, ix, Ny_loc]
        end
    end
    return nothing
end

"""
    exchange_halos!(halo_p1::HaloBuffer2D, halo_p2::HaloBuffer2D)

Direct memory peer-to-peer halo exchange between two adjacent subdomains (simulating GPU-Direct RDMA / MPI).
"""
function exchange_halos!(left_halo::HaloBuffer2D, right_halo::HaloBuffer2D)
    copyto!(right_halo.recv_left, left_halo.send_right)
    copyto!(left_halo.recv_right, right_halo.send_left)
    return nothing
end

"""
    unpack_halo_buffers!(fields::HybridFields2D, halo::HaloBuffer2D, partition::DomainPartition2D)

Unpack received halo values from boundary buffers into ghost nodes or boundary state.
"""
function unpack_halo_buffers!(fields::HybridFields2D, halo::HaloBuffer2D, partition::DomainPartition2D)
    Ny_loc = length(partition.iy_range)
    Nx_loc = length(partition.ix_range)

    for f_idx in 1:6
        arr = f_idx == 1 ? fields.Bx :
            f_idx == 2 ? fields.By :
            f_idx == 3 ? fields.Bz :
            f_idx == 4 ? fields.Ex :
            f_idx == 5 ? fields.Ey : fields.Ez

        if partition.neighbors[1] != -1
            for iy in 1:Ny_loc, ay in 1:4
                arr[1, ay, 1, iy] = 0.5 * (arr[1, ay, 1, iy] + halo.recv_left[ay, iy, f_idx])
            end
        end

        if partition.neighbors[2] != -1
            for iy in 1:Ny_loc, ay in 1:4
                arr[4, ay, Nx_loc, iy] = 0.5 * (arr[4, ay, Nx_loc, iy] + halo.recv_right[ay, iy, f_idx])
            end
        end

        if partition.neighbors[3] != -1
            for ix in 1:Nx_loc, ax in 1:4
                arr[ax, 1, ix, 1] = 0.5 * (arr[ax, 1, ix, 1] + halo.recv_bottom[ax, ix, f_idx])
            end
        end

        if partition.neighbors[4] != -1
            for ix in 1:Nx_loc, ax in 1:4
                arr[ax, 4, ix, Ny_loc] = 0.5 * (arr[ax, 4, ix, Ny_loc] + halo.recv_top[ax, ix, f_idx])
            end
        end
    end
    return nothing
end

"""
    measure_phase_space_throughput(n_dofs::Integer, n_steps::Integer, elapsed_seconds::Real)

Compute sustained phase-space simulation throughput in Million Degrees of Freedom per second (MDOF/s).
"""
function measure_phase_space_throughput(n_dofs::Integer, n_steps::Integer, elapsed_seconds::Real)
    elapsed_seconds <= 0.0 && return 0.0
    return (Float64(n_dofs) * Float64(n_steps)) / (elapsed_seconds * 1.0e6)
end

"""
    SimulatedMPIComm

In-memory communication channel simulating non-blocking MPI point-to-point exchanges across ranks:
- `rank`: Current rank ID (0-indexed)
- `size`: Total number of ranks
- `mailbox`: Shared dictionary mapping `(dest, tag)` -> message data
"""
struct SimulatedMPIComm
    rank::Int
    size::Int
    mailbox::Dict{Tuple{Int, Int}, Any}
end

SimulatedMPIComm(rank::Int, size::Int) = SimulatedMPIComm(rank, size, Dict{Tuple{Int, Int}, Any}())

"""
    SimulatedMPIRequest

Asynchronous request handle tracking in-flight simulated non-blocking sends and receives.
"""
mutable struct SimulatedMPIRequest
    completed::Bool
    action::Function
end

"""
    simulated_waitall!(requests::Vector{SimulatedMPIRequest})

Wait for all pending simulated non-blocking communication requests to complete.
"""
@inline function simulated_waitall!(requests::Vector{SimulatedMPIRequest})
    for req in requests
        if !req.completed
            req.action()
            req.completed = true
        end
    end
    return nothing
end

"""
    nonblocking_exchange_halos!(halo::HaloBuffer2D, partition::DomainPartition2D, comm::SimulatedMPIComm; tag_base::Int = 100)

Initiate non-blocking halo exchange across subdomain boundaries using `SimulatedMPIComm`.
Returns a vector of `SimulatedMPIRequest` handles allowing concurrent overlapping with interior DG volume evaluations.
"""
function nonblocking_exchange_halos!(
        halo::HaloBuffer2D,
        partition::DomainPartition2D,
        comm::SimulatedMPIComm;
        tag_base::Int = 100
    )
    requests = SimulatedMPIRequest[]
    left_r, right_r, bot_r, top_r = partition.neighbors
    my_rank = partition.rank

    # Left neighbor
    if left_r >= 0
        tag_send = tag_base + my_rank * 10 + 1
        let tag_recv = tag_base + left_r * 10 + 2
            comm.mailbox[(left_r, tag_send)] = copy(halo.send_left)
            req_recv = SimulatedMPIRequest(
                false, () -> begin
                    if haskey(comm.mailbox, (my_rank, tag_recv))
                        copyto!(halo.recv_left, comm.mailbox[(my_rank, tag_recv)])
                    end
                end
            )
            push!(requests, req_recv)
        end
    end

    # Right neighbor
    if right_r >= 0
        tag_send = tag_base + my_rank * 10 + 2
        let tag_recv = tag_base + right_r * 10 + 1
            comm.mailbox[(right_r, tag_send)] = copy(halo.send_right)
            req_recv = SimulatedMPIRequest(
                false, () -> begin
                    if haskey(comm.mailbox, (my_rank, tag_recv))
                        copyto!(halo.recv_right, comm.mailbox[(my_rank, tag_recv)])
                    end
                end
            )
            push!(requests, req_recv)
        end
    end

    # Bottom neighbor
    if bot_r >= 0
        tag_send = tag_base + my_rank * 10 + 3
        let tag_recv = tag_base + bot_r * 10 + 4
            comm.mailbox[(bot_r, tag_send)] = copy(halo.send_bottom)
            req_recv = SimulatedMPIRequest(
                false, () -> begin
                    if haskey(comm.mailbox, (my_rank, tag_recv))
                        copyto!(halo.recv_bottom, comm.mailbox[(my_rank, tag_recv)])
                    end
                end
            )
            push!(requests, req_recv)
        end
    end

    # Top neighbor
    if top_r >= 0
        tag_send = tag_base + my_rank * 10 + 4
        let tag_recv = tag_base + top_r * 10 + 3
            comm.mailbox[(top_r, tag_send)] = copy(halo.send_top)
            req_recv = SimulatedMPIRequest(
                false, () -> begin
                    if haskey(comm.mailbox, (my_rank, tag_recv))
                        copyto!(halo.recv_top, comm.mailbox[(my_rank, tag_recv)])
                    end
                end
            )
            push!(requests, req_recv)
        end
    end

    return requests
end

"""
    overlap_halo_exchange!(halo::HaloBuffer2D, partition::DomainPartition2D, comm::SimulatedMPIComm, inner_work_fn::Function)

Execute communication-computation overlap:
1. Initiates non-blocking halo exchanges across subdomain boundaries
2. Concurrently computes `inner_work_fn()` for inner-domain DG degrees of freedom
3. Waits for all boundary transfers to complete (`simulated_waitall!`)
"""
function overlap_halo_exchange!(
        halo::HaloBuffer2D,
        partition::DomainPartition2D,
        comm::SimulatedMPIComm,
        inner_work_fn::Function
    )
    requests = nonblocking_exchange_halos!(halo, partition, comm)
    inner_result = inner_work_fn()
    simulated_waitall!(requests)
    return inner_result
end

# Generic fallback stubs for MPI.jl extensions
"""
    mpi_exchange_halos!(halo::HaloBuffer2D, partition::DomainPartition2D, comm; tag_base=100)

Interface function overloaded when `MPI.jl` is loaded to launch non-blocking `MPI_Isend` and `MPI_Irecv!`.
"""
function mpi_exchange_halos! end

"""
    mpi_waitall!(requests)

Interface function overloaded when `MPI.jl` is loaded to call `MPI.Waitall!`.
"""
function mpi_waitall! end

# Default fallback for SimulatedMPIComm
mpi_exchange_halos!(halo::HaloBuffer2D, partition::DomainPartition2D, comm::SimulatedMPIComm; tag_base::Int = 100) =
    nonblocking_exchange_halos!(halo, partition, comm; tag_base = tag_base)

mpi_waitall!(requests::Vector{SimulatedMPIRequest}) = simulated_waitall!(requests)

end # module DistributedDomain
