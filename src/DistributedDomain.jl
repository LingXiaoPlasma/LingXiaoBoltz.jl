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
    HaloBuffer{FT, A <: AbstractArray{FT, 3}}

Contiguous halo exchange buffers for non-blocking inter-rank transfers and GPU-Direct RDMA:
- Stores `P`-node GLL face values for electromagnetic fields and moments

`HaloBuffer2D` is kept as an alias for the element-type-parametric buffer.
"""
struct HaloBuffer{FT, A <: AbstractArray{FT, 3}}
    send_left::A
    recv_left::A
    send_right::A
    recv_right::A
    send_bottom::A
    recv_bottom::A
    send_top::A
    recv_top::A
end

const HaloBuffer2D = HaloBuffer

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
function allocate_halo_buffer_2d(backend, partition::DomainPartition2D; n_fields::Int = 6, FT::Type = Float64, P::Int = 4)
    Ny_loc = length(partition.iy_range)
    Nx_loc = length(partition.ix_range)

    # Left / Right boundaries: P GLL nodes in y, Ny_loc elements, n_fields
    s_left = KernelAbstractions.zeros(backend, FT, P, Ny_loc, n_fields)
    r_left = KernelAbstractions.zeros(backend, FT, P, Ny_loc, n_fields)
    s_right = KernelAbstractions.zeros(backend, FT, P, Ny_loc, n_fields)
    r_right = KernelAbstractions.zeros(backend, FT, P, Ny_loc, n_fields)

    # Bottom / Top boundaries: P GLL nodes in x, Nx_loc elements, n_fields
    s_bot = KernelAbstractions.zeros(backend, FT, P, Nx_loc, n_fields)
    r_bot = KernelAbstractions.zeros(backend, FT, P, Nx_loc, n_fields)
    s_top = KernelAbstractions.zeros(backend, FT, P, Nx_loc, n_fields)
    r_top = KernelAbstractions.zeros(backend, FT, P, Nx_loc, n_fields)

    return HaloBuffer(s_left, r_left, s_right, r_right, s_bot, r_bot, s_top, r_top)
end

# Backend-agnostic packing of the x- and y-normal faces of one field array.
@kernel function _pack_x_faces_kernel!(send_left, send_right, @Const(arr), f_idx)
    ay, iy = @index(Global, NTuple)
    P = size(arr, 1)
    send_left[ay, iy, f_idx] = arr[1, ay, 1, iy]
    send_right[ay, iy, f_idx] = arr[P, ay, size(arr, 3), iy]
end

@kernel function _pack_y_faces_kernel!(send_bottom, send_top, @Const(arr), f_idx)
    ax, ix = @index(Global, NTuple)
    P = size(arr, 2)
    send_bottom[ax, ix, f_idx] = arr[ax, 1, ix, 1]
    send_top[ax, ix, f_idx] = arr[ax, P, ix, size(arr, 4)]
end

# Unpack the received neighbour faces back into the boundary nodes of one field array.
@kernel function _unpack_x_faces_kernel!(arr, @Const(recv_left), @Const(recv_right), f_idx, has_left::Bool, has_right::Bool)
    ay, iy = @index(Global, NTuple)
    P = size(arr, 1)
    ix = size(arr, 3)
    if has_left
        arr[1, ay, 1, iy] = arr[1, ay, 1, iy] + 0.5 * (recv_left[ay, iy, f_idx] - arr[1, ay, 1, iy])
    end
    if has_right
        arr[P, ay, ix, iy] = arr[P, ay, ix, iy] + 0.5 * (recv_right[ay, iy, f_idx] - arr[P, ay, ix, iy])
    end
end

@kernel function _unpack_y_faces_kernel!(arr, @Const(recv_bottom), @Const(recv_top), f_idx, has_bottom::Bool, has_top::Bool)
    ax, ix = @index(Global, NTuple)
    P = size(arr, 2)
    iy = size(arr, 4)
    if has_bottom
        arr[ax, 1, ix, 1] = arr[ax, 1, ix, 1] + 0.5 * (recv_bottom[ax, ix, f_idx] - arr[ax, 1, ix, 1])
    end
    if has_top
        arr[ax, P, ix, iy] = arr[ax, P, ix, iy] + 0.5 * (recv_top[ax, ix, f_idx] - arr[ax, P, ix, iy])
    end
end

@inline function _field_array_2d(fields::HybridFields2D, f_idx::Int)
    return f_idx == 1 ? fields.Bx :
        f_idx == 2 ? fields.By :
        f_idx == 3 ? fields.Bz :
        f_idx == 4 ? fields.Ex :
        f_idx == 5 ? fields.Ey : fields.Ez
end

"""
    pack_halo_buffers!(halo::HaloBuffer2D, fields::HybridFields2D, partition::DomainPartition2D)

Pack spatial boundary nodal values into contiguous halo send buffers using KernelAbstractions
kernels, so the same code runs on host and device arrays.
"""
function pack_halo_buffers!(halo::HaloBuffer2D, fields::HybridFields2D, partition::DomainPartition2D)
    backend = get_backend(halo.send_left)
    Ny_loc = length(partition.iy_range)
    Nx_loc = length(partition.ix_range)

    pack_x! = _pack_x_faces_kernel!(backend, (4, 8))
    pack_y! = _pack_y_faces_kernel!(backend, (4, 8))

    for f_idx in 1:6
        arr = _field_array_2d(fields, f_idx)
        pack_x!(halo.send_left, halo.send_right, arr, f_idx; ndrange = (4, Ny_loc))
        pack_y!(halo.send_bottom, halo.send_top, arr, f_idx; ndrange = (4, Nx_loc))
    end
    KernelAbstractions.synchronize(backend)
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
    backend = get_backend(halo.recv_left)
    Ny_loc = length(partition.iy_range)
    Nx_loc = length(partition.ix_range)

    has_left = partition.neighbors[1] != -1
    has_right = partition.neighbors[2] != -1
    has_bottom = partition.neighbors[3] != -1
    has_top = partition.neighbors[4] != -1

    unpack_x! = _unpack_x_faces_kernel!(backend, (4, 8))
    unpack_y! = _unpack_y_faces_kernel!(backend, (4, 8))

    for f_idx in 1:6
        arr = _field_array_2d(fields, f_idx)
        unpack_x!(arr, halo.recv_left, halo.recv_right, f_idx, has_left, has_right; ndrange = (size(arr, 1), Ny_loc))
        unpack_y!(arr, halo.recv_bottom, halo.recv_top, f_idx, has_bottom, has_top; ndrange = (size(arr, 2), Nx_loc))
    end
    KernelAbstractions.synchronize(backend)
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
