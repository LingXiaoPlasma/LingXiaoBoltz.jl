module IO

using JLD2
using WriteVTK
using ReadVTK
using KernelAbstractions
using StaticArrays

using ..BasisGLL: GLLBasis, gll_basis4
using ..Grids: PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager,
    allocate_fields_1d
using ..Grids2D: PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V, allocate_fields_2d
using ..Grids3D: PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V, allocate_fields_3d

export save_checkpoint, load_checkpoint, write_vtk_fields, write_vtk_vdf,
    load_vtk_fields, load_vtk_vdf, VTKFieldData, VTKVDFData

"""
    save_checkpoint(filepath::AbstractString, grid, basis, fields, pool, mgr;
                    t=0.0, step=0, dt=0.0, cfl=0.0, n_subcycles=0, metadata=Dict{String,Any}())

Save full simulation state into a portable, device-independent JLD2 checkpoint file.
Arrays on GPU/device are automatically staged to host before writing.
"""
function save_checkpoint(
        filepath::AbstractString,
        grid::PhaseGrid1D3V,
        basis::GLLBasis,
        fields::HybridFields1D,
        pool::PhaseSpacePool1D3V,
        mgr::BlockManager;
        t::Real = 0.0,
        step::Integer = 0,
        dt::Real = 0.0,
        cfl::Real = 0.0,
        n_subcycles::Integer = 0,
        stepper::Symbol = :ssprk3,
        metadata::AbstractDict = Dict{String, Any}()
    )
    n_active = mgr.n_active

    fields_dict = Dict{String, Any}(
        "Bx" => fields.Bx,
        "By" => Array(fields.By),
        "Bz" => Array(fields.Bz),
        "Ex" => Array(fields.Ex),
        "Ey" => Array(fields.Ey),
        "Ez" => Array(fields.Ez),
        "n" => Array(fields.n),
        "ux" => Array(fields.ux),
        "uy" => Array(fields.uy),
        "uz" => Array(fields.uz),
        "Pe" => Array(fields.Pe)
    )
    if fields.Pe_par !== nothing
        fields_dict["Pe_par"] = Array(fields.Pe_par)
        fields_dict["Pe_perp"] = Array(fields.Pe_perp)
    end

    pool_dict = Dict{String, Any}(
        "n_active" => n_active,
        "block_coords" => Array(pool.block_coords[:, 1:n_active]),
        "neighbors" => Array(pool.neighbors[:, 1:n_active]),
        "f" => Array(pool.f[:, :, :, :, 1:n_active]),
        "f0" => Array(pool.f0[:, :, :, :, 1:n_active]),
        "free_list" => Array(mgr.free_list)
    )

    scalars = Dict{String, Any}(
        "t" => Float64(t),
        "step" => Int(step),
        "dt" => Float64(dt),
        "cfl" => Float64(cfl),
        "n_subcycles" => Int(n_subcycles),
        "stepper" => String(stepper)
    )

    jldsave(filepath; grid, basis, fields_dict, pool_dict, scalars, metadata)
    return filepath
end

function save_checkpoint(
        filepath::AbstractString,
        grid::PhaseGrid2D3V,
        basis::GLLBasis,
        fields::HybridFields2D,
        pool::PhaseSpacePool2D3V,
        mgr::BlockManager;
        t::Real = 0.0,
        step::Integer = 0,
        dt::Real = 0.0,
        cfl::Real = 0.0,
        n_subcycles::Integer = 0,
        stepper::Symbol = :ssprk3,
        metadata::AbstractDict = Dict{String, Any}()
    )
    n_active = mgr.n_active

    fields_dict = Dict{String, Any}(
        "Bx" => Array(fields.Bx),
        "By" => Array(fields.By),
        "Bz" => Array(fields.Bz),
        "psi" => Array(fields.psi),
        "Ex" => Array(fields.Ex),
        "Ey" => Array(fields.Ey),
        "Ez" => Array(fields.Ez),
        "n" => Array(fields.n),
        "ux" => Array(fields.ux),
        "uy" => Array(fields.uy),
        "uz" => Array(fields.uz),
        "Pe" => Array(fields.Pe)
    )
    if fields.Pe_par !== nothing
        fields_dict["Pe_par"] = Array(fields.Pe_par)
        fields_dict["Pe_perp"] = Array(fields.Pe_perp)
    end

    pool_dict = Dict{String, Any}(
        "n_active" => n_active,
        "block_coords" => Array(pool.block_coords[:, 1:n_active]),
        "neighbors" => Array(pool.neighbors[:, 1:n_active]),
        "f" => Array(pool.f[:, :, :, :, :, 1:n_active]),
        "f0" => Array(pool.f0[:, :, :, :, :, 1:n_active]),
        "free_list" => Array(mgr.free_list)
    )

    scalars = Dict{String, Any}(
        "t" => Float64(t),
        "step" => Int(step),
        "dt" => Float64(dt),
        "cfl" => Float64(cfl),
        "n_subcycles" => Int(n_subcycles),
        "stepper" => String(stepper)
    )

    jldsave(filepath; grid, basis, fields_dict, pool_dict, scalars, metadata)
    return filepath
end

"""
    load_checkpoint(filepath::AbstractString; backend=CPU(), MaxBlocks=nothing)

Load a simulation state from a JLD2 checkpoint file onto the target `backend`.
Returns a NamedTuple: `(grid, basis, fields, pool, mgr, t, step, dt, cfl, n_subcycles, metadata)`.
"""
function load_checkpoint(filepath::AbstractString; backend = CPU(), MaxBlocks = nothing)
    file_data = jldopen(filepath, "r") do f
        Dict(
            "grid" => f["grid"],
            "basis" => f["basis"],
            "fields_dict" => f["fields_dict"],
            "pool_dict" => f["pool_dict"],
            "scalars" => f["scalars"],
            "metadata" => f["metadata"]
        )
    end

    grid = file_data["grid"]
    basis = file_data["basis"]
    fields_dict = file_data["fields_dict"]
    pool_dict = file_data["pool_dict"]
    scalars = file_data["scalars"]
    metadata = file_data["metadata"]

    FT = eltype(grid.xmin)
    n_active = pool_dict["n_active"]
    capacity = MaxBlocks === nothing ? max(n_active, 64) : max(MaxBlocks, n_active)

    if grid isa PhaseGrid3D3V
        Nx = size(fields_dict["Bx"], 4)
        Ny = size(fields_dict["Bx"], 5)
        Nz = size(fields_dict["Bx"], 6)
        FTF = eltype(fields_dict["Bx"])
        f_saved = pool_dict["f"]
        Pv = size(f_saved, 1)
        Px = size(f_saved, 4)

        fields = allocate_fields_3d(
            backend, Nx, Ny, Nz; FTF = FTF, P = Px,
            electron_model = haskey(fields_dict, "Pe_par") ? :cgl : :isothermal
        )
        copyto!(fields.Bx, fields_dict["Bx"])
        copyto!(fields.By, fields_dict["By"])
        copyto!(fields.Bz, fields_dict["Bz"])
        copyto!(fields.psi, fields_dict["psi"])
        copyto!(fields.Ex, fields_dict["Ex"])
        copyto!(fields.Ey, fields_dict["Ey"])
        copyto!(fields.Ez, fields_dict["Ez"])
        copyto!(fields.n, fields_dict["n"])
        copyto!(fields.ux, fields_dict["ux"])
        copyto!(fields.uy, fields_dict["uy"])
        copyto!(fields.uz, fields_dict["uz"])
        copyto!(fields.Pe, fields_dict["Pe"])
        if fields.Pe_par !== nothing && haskey(fields_dict, "Pe_par")
            copyto!(fields.Pe_par, fields_dict["Pe_par"])
            copyto!(fields.Pe_perp, fields_dict["Pe_perp"])
        end

        f_dev = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, Px, Px, Px, capacity)
        f0_dev = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, Px, Px, Px, capacity)
        rhs_dev = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, Px, Px, Px, capacity)
        bcoords_dev = KernelAbstractions.zeros(backend, Int32, 6, capacity)
        neigh_dev = KernelAbstractions.zeros(backend, Int32, 12, capacity)
        neigh_h = pool_dict["neighbors"]
        n_bc_x = max(cld(capacity, max(1, Nx)), Int(maximum(-@view(neigh_h[1:2, :]); init = Int32(0))))
        n_bc_y = max(cld(capacity, max(1, Ny)), Int(maximum(-@view(neigh_h[3:4, :]); init = Int32(0))))
        n_bc_z = max(cld(capacity, max(1, Nz)), Int(maximum(-@view(neigh_h[5:6, :]); init = Int32(0))))
        f_bc_x_left = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, Px, Px, n_bc_x)
        f_bc_x_right = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, Px, Px, n_bc_x)
        f_bc_y_left = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, Px, Px, n_bc_y)
        f_bc_y_right = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, Px, Px, n_bc_y)
        f_bc_z_left = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, Px, Px, n_bc_z)
        f_bc_z_right = KernelAbstractions.zeros(backend, FT, Pv, Pv, Pv, Px, Px, n_bc_z)

        copyto!(view(f_dev, :, :, :, :, :, :, 1:n_active), pool_dict["f"])
        copyto!(view(f0_dev, :, :, :, :, :, :, 1:n_active), pool_dict["f0"])
        copyto!(view(bcoords_dev, :, 1:n_active), pool_dict["block_coords"])
        copyto!(view(neigh_dev, :, 1:n_active), pool_dict["neighbors"])

        pool = PhaseSpacePool3D3V(
            f_dev, f0_dev, rhs_dev, bcoords_dev, neigh_dev,
            f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right,
            f_bc_z_left, f_bc_z_right
        )
    elseif grid isa PhaseGrid2D3V
        Nx = size(fields_dict["Bx"], 3)
        Ny = size(fields_dict["Bx"], 4)
        FTF = eltype(fields_dict["Bx"])

        fields = allocate_fields_2d(
            backend, Nx, Ny; FTF = FTF,
            electron_model = haskey(fields_dict, "Pe_par") ? :cgl : :isothermal
        )
        copyto!(fields.Bx, fields_dict["Bx"])
        copyto!(fields.By, fields_dict["By"])
        copyto!(fields.Bz, fields_dict["Bz"])
        copyto!(fields.psi, fields_dict["psi"])
        copyto!(fields.Ex, fields_dict["Ex"])
        copyto!(fields.Ey, fields_dict["Ey"])
        copyto!(fields.Ez, fields_dict["Ez"])
        copyto!(fields.n, fields_dict["n"])
        copyto!(fields.ux, fields_dict["ux"])
        copyto!(fields.uy, fields_dict["uy"])
        copyto!(fields.uz, fields_dict["uz"])
        copyto!(fields.Pe, fields_dict["Pe"])
        if fields.Pe_par !== nothing && haskey(fields_dict, "Pe_par")
            copyto!(fields.Pe_par, fields_dict["Pe_par"])
            copyto!(fields.Pe_perp, fields_dict["Pe_perp"])
        end

        f_dev = KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, 4, capacity)
        f0_dev = KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, 4, capacity)
        rhs_dev = KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, 4, capacity)
        bcoords_dev = KernelAbstractions.zeros(backend, Int32, 5, capacity)
        neigh_dev = KernelAbstractions.zeros(backend, Int32, 10, capacity)
        f_bc_x_left = KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, capacity)
        f_bc_x_right = KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, capacity)
        f_bc_y_left = KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, capacity)
        f_bc_y_right = KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, capacity)

        copyto!(view(f_dev, :, :, :, :, :, 1:n_active), pool_dict["f"])
        copyto!(view(f0_dev, :, :, :, :, :, 1:n_active), pool_dict["f0"])
        copyto!(view(bcoords_dev, :, 1:n_active), pool_dict["block_coords"])
        copyto!(view(neigh_dev, :, 1:n_active), pool_dict["neighbors"])

        pool = PhaseSpacePool2D3V(
            f_dev, f0_dev, rhs_dev, bcoords_dev, neigh_dev,
            f_bc_x_left, f_bc_x_right, f_bc_y_left, f_bc_y_right
        )
    else
        Nx = size(fields_dict["By"], 2)
        FTF = eltype(fields_dict["By"])

        fields = allocate_fields_1d(
            backend, Nx; FTF = FTF, Bx = FTF(fields_dict["Bx"]),
            electron_model = haskey(fields_dict, "Pe_par") ? :cgl : :isothermal
        )
        copyto!(fields.By, fields_dict["By"])
        copyto!(fields.Bz, fields_dict["Bz"])
        copyto!(fields.Ex, fields_dict["Ex"])
        copyto!(fields.Ey, fields_dict["Ey"])
        copyto!(fields.Ez, fields_dict["Ez"])
        copyto!(fields.n, fields_dict["n"])
        copyto!(fields.ux, fields_dict["ux"])
        copyto!(fields.uy, fields_dict["uy"])
        copyto!(fields.uz, fields_dict["uz"])
        copyto!(fields.Pe, fields_dict["Pe"])
        if fields.Pe_par !== nothing && haskey(fields_dict, "Pe_par")
            copyto!(fields.Pe_par, fields_dict["Pe_par"])
            copyto!(fields.Pe_perp, fields_dict["Pe_perp"])
        end

        f_dev = KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, capacity)
        f0_dev = KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, capacity)
        rhs_dev = KernelAbstractions.zeros(backend, FT, 4, 4, 4, 4, capacity)
        bcoords_dev = KernelAbstractions.zeros(backend, Int32, 4, capacity)
        neigh_dev = KernelAbstractions.zeros(backend, Int32, 8, capacity)
        f_bc_left = KernelAbstractions.zeros(backend, FT, 4, 4, 4, capacity)
        f_bc_right = KernelAbstractions.zeros(backend, FT, 4, 4, 4, capacity)

        copyto!(view(f_dev, :, :, :, :, 1:n_active), pool_dict["f"])
        copyto!(view(f0_dev, :, :, :, :, 1:n_active), pool_dict["f0"])
        copyto!(view(bcoords_dev, :, 1:n_active), pool_dict["block_coords"])
        copyto!(view(neigh_dev, :, 1:n_active), pool_dict["neighbors"])

        pool = PhaseSpacePool1D3V(f_dev, f0_dev, rhs_dev, bcoords_dev, neigh_dev, f_bc_left, f_bc_right)
    end

    free_list_host = pool_dict["free_list"]
    free_list_dev = KernelAbstractions.allocate(backend, Int32, length(free_list_host))
    copyto!(free_list_dev, free_list_host)
    mgr = BlockManager(n_active, capacity, free_list_dev)


    return (
        grid = grid,
        basis = basis,
        fields = fields,
        pool = pool,
        mgr = mgr,
        t = scalars["t"],
        step = scalars["step"],
        dt = scalars["dt"],
        cfl = scalars["cfl"],
        n_subcycles = scalars["n_subcycles"],
        stepper = Symbol(get(scalars, "stepper", "ssprk3")),
        metadata = metadata,
    )
end

"""
    write_vtk_fields(filepath::AbstractString, grid::PhaseGrid1D3V, basis::GLLBasis, fields::HybridFields1D)

Export 1D macroscopic fields along physical coordinate x at unique GLL nodes to a `.vtr` rectilinear VTK file.
"""
function write_vtk_fields(
        filepath::AbstractString,
        grid::PhaseGrid1D3V,
        basis::GLLBasis,
        fields::HybridFields1D
    )
    By_host = Array(fields.By)
    Bz_host = Array(fields.Bz)
    Ex_host = Array(fields.Ex)
    Ey_host = Array(fields.Ey)
    Ez_host = Array(fields.Ez)
    n_host = Array(fields.n)
    ux_host = Array(fields.ux)
    uy_host = Array(fields.uy)
    uz_host = Array(fields.uz)
    Pe_host = Array(fields.Pe)

    Nx = size(By_host, 2)
    dx = 1.0 / grid.dx_inv
    ξ = basis.ξ

    # Unique nodal x points (4 nodes per cell, endpoints shared across cells)
    N_pts = 1 + 3 * Nx
    x_pts = zeros(Float64, N_pts)
    By_pts = zeros(Float64, N_pts)
    Bz_pts = zeros(Float64, N_pts)
    Ex_pts = zeros(Float64, N_pts)
    Ey_pts = zeros(Float64, N_pts)
    Ez_pts = zeros(Float64, N_pts)
    n_pts = zeros(Float64, N_pts)
    ux_pts = zeros(Float64, N_pts)
    uy_pts = zeros(Float64, N_pts)
    uz_pts = zeros(Float64, N_pts)
    Pe_pts = zeros(Float64, N_pts)

    idx = 1
    for ix in 1:Nx
        for α in 1:length(basis.ξ)
            x_coord = grid.xmin + dx * ((ix - 1) + 0.5 * (ξ[α] + 1.0))
            if α == 1 && ix > 1
                # Average shared boundary node
                prev_idx = idx - 1
                By_pts[prev_idx] = 0.5 * (By_pts[prev_idx] + By_host[α, ix])
                Bz_pts[prev_idx] = 0.5 * (Bz_pts[prev_idx] + Bz_host[α, ix])
                Ex_pts[prev_idx] = 0.5 * (Ex_pts[prev_idx] + Ex_host[α, ix])
                Ey_pts[prev_idx] = 0.5 * (Ey_pts[prev_idx] + Ey_host[α, ix])
                Ez_pts[prev_idx] = 0.5 * (Ez_pts[prev_idx] + Ez_host[α, ix])
                n_pts[prev_idx] = 0.5 * (n_pts[prev_idx] + n_host[α, ix])
                ux_pts[prev_idx] = 0.5 * (ux_pts[prev_idx] + ux_host[α, ix])
                uy_pts[prev_idx] = 0.5 * (uy_pts[prev_idx] + uy_host[α, ix])
                uz_pts[prev_idx] = 0.5 * (uz_pts[prev_idx] + uz_host[α, ix])
                Pe_pts[prev_idx] = 0.5 * (Pe_pts[prev_idx] + Pe_host[α, ix])
            else
                x_pts[idx] = x_coord
                By_pts[idx] = By_host[α, ix]
                Bz_pts[idx] = Bz_host[α, ix]
                Ex_pts[idx] = Ex_host[α, ix]
                Ey_pts[idx] = Ey_host[α, ix]
                Ez_pts[idx] = Ez_host[α, ix]
                n_pts[idx] = n_host[α, ix]
                ux_pts[idx] = ux_host[α, ix]
                uy_pts[idx] = uy_host[α, ix]
                uz_pts[idx] = uz_host[α, ix]
                Pe_pts[idx] = Pe_host[α, ix]
                idx += 1
            end
        end
    end

    # Reshape arrays for 1D rectilinear VTK grid (N_pts × 1 × 1)
    Bx_arr = fill(Float64(fields.Bx), N_pts, 1, 1)
    By_arr = reshape(By_pts, N_pts, 1, 1)
    Bz_arr = reshape(Bz_pts, N_pts, 1, 1)
    Ex_arr = reshape(Ex_pts, N_pts, 1, 1)
    Ey_arr = reshape(Ey_pts, N_pts, 1, 1)
    Ez_arr = reshape(Ez_pts, N_pts, 1, 1)
    n_arr = reshape(n_pts, N_pts, 1, 1)
    ux_arr = reshape(ux_pts, N_pts, 1, 1)
    uy_arr = reshape(uy_pts, N_pts, 1, 1)
    uz_arr = reshape(uz_pts, N_pts, 1, 1)
    Pe_arr = reshape(Pe_pts, N_pts, 1, 1)

    # Write 1D rectilinear grid
    vtk = vtk_grid(filepath, x_pts, [0.0], [0.0])

    vtk["B"] = (Bx_arr, By_arr, Bz_arr)

    vtk["E"] = (Ex_arr, Ey_arr, Ez_arr)
    vtk["n"] = n_arr
    vtk["u"] = (ux_arr, uy_arr, uz_arr)
    vtk["Pe"] = Pe_arr

    # Derived physical quantities
    B_mag = @. sqrt(Bx_arr^2 + By_arr^2 + Bz_arr^2)
    vtk["B_mag"] = B_mag
    vtk["P_mag"] = @. 0.5 * B_mag^2

    return vtk_save(vtk)
end

"""
    write_vtk_vdf(filepath::AbstractString, grid::PhaseGrid1D3V, basis::GLLBasis,
                  pool::PhaseSpacePool1D3V, mgr::BlockManager, ix::Int; α_spatial::Int=0)

Export 3D velocity distribution function f(vx, vy, vz) at spatial element `ix` to a `.vtr` rectilinear VTK file.
If `α_spatial == 0`, average over all 4 GLL spatial nodes; otherwise use the specific spatial node `α_spatial`.
"""
function write_vtk_vdf(
        filepath::AbstractString,
        grid::PhaseGrid1D3V,
        basis::GLLBasis,
        pool::PhaseSpacePool1D3V,
        mgr::BlockManager,
        ix::Int;
        α_spatial::Int = 0
    )
    coords = Array(pool.block_coords)
    active_b = [b for b in 1:mgr.n_active if coords[1, b] == ix]
    isempty(active_b) && return String[]

    ivx_min = minimum(coords[2, b] for b in active_b)
    ivx_max = maximum(coords[2, b] for b in active_b)
    ivy_min = minimum(coords[3, b] for b in active_b)
    ivy_max = maximum(coords[3, b] for b in active_b)
    ivz_min = minimum(coords[4, b] for b in active_b)
    ivz_max = maximum(coords[4, b] for b in active_b)

    Nbx = ivx_max - ivx_min + 1
    Nby = ivy_max - ivy_min + 1
    Nbz = ivz_max - ivz_min + 1

    ξ = basis.ξ
    # Construct unique velocity coordinate arrays
    Nvx_pts = 1 + 3 * Nbx
    Nvy_pts = 1 + 3 * Nby
    Nvz_pts = 1 + 3 * Nbz

    vx_pts = zeros(Float64, Nvx_pts)
    vy_pts = zeros(Float64, Nvy_pts)
    vz_pts = zeros(Float64, Nvz_pts)

    for (k, ivx) in enumerate(ivx_min:ivx_max)
        for β in 1:length(basis.ξ)
            v_val = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))
            idx = (k == 1) ? β : 4 + 3 * (k - 2) + (β - 1)
            vx_pts[idx] = v_val
        end
    end
    for (k, ivy) in enumerate(ivy_min:ivy_max)
        for γ in 1:length(basis.ξ)
            v_val = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
            idx = (k == 1) ? γ : 4 + 3 * (k - 2) + (γ - 1)
            vy_pts[idx] = v_val
        end
    end
    for (k, ivz) in enumerate(ivz_min:ivz_max)
        for δ in 1:length(basis.ξ)
            v_val = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))
            idx = (k == 1) ? δ : 4 + 3 * (k - 2) + (δ - 1)
            vz_pts[idx] = v_val
        end
    end

    # Populate 3D rectilinear distribution function array
    f_3d = zeros(Float64, Nvx_pts, Nvy_pts, Nvz_pts)
    f_host = Array(pool.f)

    for b in active_b
        ivx = coords[2, b]
        ivy = coords[3, b]
        ivz = coords[4, b]

        kx = ivx - ivx_min + 1
        ky = ivy - ivy_min + 1
        kz = ivz - ivz_min + 1

        for δ in 1:length(basis.ξ)
            z_idx = (kz == 1) ? δ : length(basis.ξ) + (length(basis.ξ) - 1) * (kz - 2) + (δ - 1)
            for γ in 1:length(basis.ξ)
                y_idx = (ky == 1) ? γ : length(basis.ξ) + (length(basis.ξ) - 1) * (ky - 2) + (γ - 1)
                for β in 1:length(basis.ξ)
                    x_idx = (kx == 1) ? β : length(basis.ξ) + (length(basis.ξ) - 1) * (kx - 2) + (β - 1)

                    if α_spatial == 0
                        val = 0.25 * (
                            f_host[β, γ, δ, 1, b] +
                                f_host[β, γ, δ, 2, b] +
                                f_host[β, γ, δ, 3, b] +
                                f_host[β, γ, δ, 4, b]
                        )
                    else
                        val = f_host[β, γ, δ, α_spatial, b]
                    end
                    # Max in case of shared face nodes across adjacent active blocks
                    f_3d[x_idx, y_idx, z_idx] = max(f_3d[x_idx, y_idx, z_idx], Float64(val))
                end
            end
        end
    end

    vtk = vtk_grid(filepath, vx_pts, vy_pts, vz_pts)
    vtk["f"] = f_3d
    return vtk_save(vtk)
end

"""
    write_vtk_fields(filepath::AbstractString, grid::PhaseGrid2D3V, basis::GLLBasis, fields::HybridFields2D)

Export 2D macroscopic fields along physical coordinates (x, y) at unique GLL nodes to a 2D `.vtr` rectilinear VTK file.
"""
function write_vtk_fields(
        filepath::AbstractString,
        grid::PhaseGrid2D3V,
        basis::GLLBasis,
        fields::HybridFields2D
    )
    Bx_host = Array(fields.Bx)
    By_host = Array(fields.By)
    Bz_host = Array(fields.Bz)
    psi_host = Array(fields.psi)
    Ex_host = Array(fields.Ex)
    Ey_host = Array(fields.Ey)
    Ez_host = Array(fields.Ez)
    n_host = Array(fields.n)
    ux_host = Array(fields.ux)
    uy_host = Array(fields.uy)
    uz_host = Array(fields.uz)
    Pe_host = Array(fields.Pe)

    Nx = size(Bx_host, 3)
    Ny = size(Bx_host, 4)
    dx = grid.dx
    dy = grid.dy
    ξ = basis.ξ

    N_xpts = 1 + 3 * Nx
    N_ypts = 1 + 3 * Ny

    x_pts = zeros(Float64, N_xpts)
    y_pts = zeros(Float64, N_ypts)

    for ix in 1:Nx, ax in 1:length(basis.ξ)
        idx = (ix == 1) ? ax : 4 + 3 * (ix - 2) + (ax - 1)
        x_pts[idx] = grid.xmin + dx * ((ix - 1) + 0.5 * (ξ[ax] + 1.0))
    end
    for iy in 1:Ny, ay in 1:length(basis.ξ)
        idy = (iy == 1) ? ay : 4 + 3 * (iy - 2) + (ay - 1)
        y_pts[idy] = grid.ymin + dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0))
    end

    # 2D point arrays
    Bx_pts = zeros(Float64, N_xpts, N_ypts)
    By_pts = zeros(Float64, N_xpts, N_ypts)
    Bz_pts = zeros(Float64, N_xpts, N_ypts)
    psi_pts = zeros(Float64, N_xpts, N_ypts)
    Ex_pts = zeros(Float64, N_xpts, N_ypts)
    Ey_pts = zeros(Float64, N_xpts, N_ypts)
    Ez_pts = zeros(Float64, N_xpts, N_ypts)
    n_pts = zeros(Float64, N_xpts, N_ypts)
    ux_pts = zeros(Float64, N_xpts, N_ypts)
    uy_pts = zeros(Float64, N_xpts, N_ypts)
    uz_pts = zeros(Float64, N_xpts, N_ypts)
    Pe_pts = zeros(Float64, N_xpts, N_ypts)

    for iy in 1:Ny, ix in 1:Nx, ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
        idx = (ix == 1) ? ax : 4 + 3 * (ix - 2) + (ax - 1)
        idy = (iy == 1) ? ay : 4 + 3 * (iy - 2) + (ay - 1)

        Bx_pts[idx, idy] = Bx_host[ax, ay, ix, iy]
        By_pts[idx, idy] = By_host[ax, ay, ix, iy]
        Bz_pts[idx, idy] = Bz_host[ax, ay, ix, iy]
        psi_pts[idx, idy] = psi_host[ax, ay, ix, iy]
        Ex_pts[idx, idy] = Ex_host[ax, ay, ix, iy]
        Ey_pts[idx, idy] = Ey_host[ax, ay, ix, iy]
        Ez_pts[idx, idy] = Ez_host[ax, ay, ix, iy]
        n_pts[idx, idy] = n_host[ax, ay, ix, iy]
        ux_pts[idx, idy] = ux_host[ax, ay, ix, iy]
        uy_pts[idx, idy] = uy_host[ax, ay, ix, iy]
        uz_pts[idx, idy] = uz_host[ax, ay, ix, iy]
        Pe_pts[idx, idy] = Pe_host[ax, ay, ix, iy]
    end

    vtk = vtk_grid(filepath, x_pts, y_pts)

    # 3-component vector fields
    B_vec = Array{Float64, 3}(undef, 3, N_xpts, N_ypts)
    E_vec = Array{Float64, 3}(undef, 3, N_xpts, N_ypts)
    u_vec = Array{Float64, 3}(undef, 3, N_xpts, N_ypts)

    B_vec[1, :, :] = Bx_pts; B_vec[2, :, :] = By_pts; B_vec[3, :, :] = Bz_pts
    E_vec[1, :, :] = Ex_pts; E_vec[2, :, :] = Ey_pts; E_vec[3, :, :] = Ez_pts
    u_vec[1, :, :] = ux_pts; u_vec[2, :, :] = uy_pts; u_vec[3, :, :] = uz_pts

    vtk["B"] = B_vec
    vtk["E"] = E_vec
    vtk["u"] = u_vec

    vtk["Bx"] = Bx_pts
    vtk["By"] = By_pts
    vtk["Bz"] = Bz_pts
    vtk["psi"] = psi_pts
    vtk["Ex"] = Ex_pts
    vtk["Ey"] = Ey_pts
    vtk["Ez"] = Ez_pts
    vtk["n"] = n_pts
    vtk["Pe"] = Pe_pts

    B_mag = @. sqrt(Bx_pts^2 + By_pts^2 + Bz_pts^2)
    vtk["B_mag"] = B_mag
    vtk["P_mag"] = @. 0.5 * B_mag^2

    return vtk_save(vtk)
end

"""
    write_vtk_vdf(filepath::AbstractString, grid::PhaseGrid2D3V, basis::GLLBasis,
                  pool::PhaseSpacePool2D3V, mgr::BlockManager, ix::Int, iy::Int)

Export 3D velocity distribution function f(vx, vy, vz) at 2D spatial element (ix, iy) to a `.vtr` file.
"""
function write_vtk_vdf(
        filepath::AbstractString,
        grid::PhaseGrid2D3V,
        basis::GLLBasis,
        pool::PhaseSpacePool2D3V,
        mgr::BlockManager,
        ix::Int,
        iy::Int
    )
    coords = Array(pool.block_coords)
    active_b = [b for b in 1:mgr.n_active if coords[1, b] == ix && coords[2, b] == iy]
    isempty(active_b) && return String[]

    ivx_min = minimum(coords[3, b] for b in active_b)
    ivx_max = maximum(coords[3, b] for b in active_b)
    ivy_min = minimum(coords[4, b] for b in active_b)
    ivy_max = maximum(coords[4, b] for b in active_b)
    ivz_min = minimum(coords[5, b] for b in active_b)
    ivz_max = maximum(coords[5, b] for b in active_b)

    Nbx = ivx_max - ivx_min + 1
    Nby = ivy_max - ivy_min + 1
    Nbz = ivz_max - ivz_min + 1

    ξ = basis.ξ
    Nvx_pts = 1 + 3 * Nbx
    Nvy_pts = 1 + 3 * Nby
    Nvz_pts = 1 + 3 * Nbz

    vx_pts = zeros(Float64, Nvx_pts)
    vy_pts = zeros(Float64, Nvy_pts)
    vz_pts = zeros(Float64, Nvz_pts)

    for (k, ivx) in enumerate(ivx_min:ivx_max), β in 1:length(basis.ξ)
        idx = (k == 1) ? β : 4 + 3 * (k - 2) + (β - 1)
        vx_pts[idx] = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))
    end
    for (k, ivy) in enumerate(ivy_min:ivy_max), γ in 1:length(basis.ξ)
        idx = (k == 1) ? γ : 4 + 3 * (k - 2) + (γ - 1)
        vy_pts[idx] = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
    end
    for (k, ivz) in enumerate(ivz_min:ivz_max), δ in 1:length(basis.ξ)
        idx = (k == 1) ? δ : 4 + 3 * (k - 2) + (δ - 1)
        vz_pts[idx] = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))
    end

    f_3d = zeros(Float64, Nvx_pts, Nvy_pts, Nvz_pts)
    f_host = Array(pool.f)

    for b in active_b
        ivx = coords[3, b]
        ivy = coords[4, b]
        ivz = coords[5, b]

        kx = ivx - ivx_min + 1
        ky = ivy - ivy_min + 1
        kz = ivz - ivz_min + 1

        for δ in 1:length(basis.ξ)
            z_idx = (kz == 1) ? δ : length(basis.ξ) + (length(basis.ξ) - 1) * (kz - 2) + (δ - 1)
            for γ in 1:length(basis.ξ)
                y_idx = (ky == 1) ? γ : length(basis.ξ) + (length(basis.ξ) - 1) * (ky - 2) + (γ - 1)
                for β in 1:length(basis.ξ)
                    x_idx = (kx == 1) ? β : length(basis.ξ) + (length(basis.ξ) - 1) * (kx - 2) + (β - 1)
                    # Average over 16 spatial nodes
                    val = sum(f_host[β, γ, δ, ax, ay, b] for ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)) * (1 / length(basis.ξ)^2)
                    f_3d[x_idx, y_idx, z_idx] = max(f_3d[x_idx, y_idx, z_idx], Float64(val))
                end
            end
        end
    end

    vtk = vtk_grid(filepath, vx_pts, vy_pts, vz_pts)
    vtk["f"] = f_3d
    return vtk_save(vtk)
end

"""
    write_vtk_fields(filepath::AbstractString, grid::PhaseGrid3D3V, basis::GLLBasis, fields::HybridFields3D)

Export 3D macroscopic fields along physical coordinates (x, y, z) at unique GLL nodes to a 3D `.vtr` rectilinear VTK file.
"""
function write_vtk_fields(
        filepath::AbstractString,
        grid::PhaseGrid3D3V,
        basis::GLLBasis,
        fields::HybridFields3D
    )
    Bx_host = Array(fields.Bx)
    By_host = Array(fields.By)
    Bz_host = Array(fields.Bz)
    psi_host = Array(fields.psi)
    Ex_host = Array(fields.Ex)
    Ey_host = Array(fields.Ey)
    Ez_host = Array(fields.Ez)
    n_host = Array(fields.n)
    ux_host = Array(fields.ux)
    uy_host = Array(fields.uy)
    uz_host = Array(fields.uz)
    Pe_host = Array(fields.Pe)

    Nx = size(Bx_host, 4)
    Ny = size(Bx_host, 5)
    Nz = size(Bx_host, 6)
    dx = grid.dx
    dy = grid.dy
    dz = grid.dz
    ξ = basis.ξ

    N_xpts = 1 + 3 * Nx
    N_ypts = 1 + 3 * Ny
    N_zpts = 1 + 3 * Nz

    x_pts = zeros(Float64, N_xpts)
    y_pts = zeros(Float64, N_ypts)
    z_pts = zeros(Float64, N_zpts)

    for ix in 1:Nx, ax in 1:length(basis.ξ)
        idx = (ix == 1) ? ax : 4 + 3 * (ix - 2) + (ax - 1)
        x_pts[idx] = grid.xmin + dx * ((ix - 1) + 0.5 * (ξ[ax] + 1.0))
    end
    for iy in 1:Ny, ay in 1:length(basis.ξ)
        idy = (iy == 1) ? ay : 4 + 3 * (iy - 2) + (ay - 1)
        y_pts[idy] = grid.ymin + dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0))
    end
    for iz in 1:Nz, az in 1:length(basis.ξ)
        idz = (iz == 1) ? az : 4 + 3 * (iz - 2) + (az - 1)
        z_pts[idz] = grid.zmin + dz * ((iz - 1) + 0.5 * (ξ[az] + 1.0))
    end

    Bx_pts = zeros(Float64, N_xpts, N_ypts, N_zpts)
    By_pts = zeros(Float64, N_xpts, N_ypts, N_zpts)
    Bz_pts = zeros(Float64, N_xpts, N_ypts, N_zpts)
    psi_pts = zeros(Float64, N_xpts, N_ypts, N_zpts)
    Ex_pts = zeros(Float64, N_xpts, N_ypts, N_zpts)
    Ey_pts = zeros(Float64, N_xpts, N_ypts, N_zpts)
    Ez_pts = zeros(Float64, N_xpts, N_ypts, N_zpts)
    n_pts = zeros(Float64, N_xpts, N_ypts, N_zpts)
    ux_pts = zeros(Float64, N_xpts, N_ypts, N_zpts)
    uy_pts = zeros(Float64, N_xpts, N_ypts, N_zpts)
    uz_pts = zeros(Float64, N_xpts, N_ypts, N_zpts)
    Pe_pts = zeros(Float64, N_xpts, N_ypts, N_zpts)

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, az in 1:length(basis.ξ), ay in 1:length(basis.ξ), ax in 1:length(basis.ξ)
        idx = (ix == 1) ? ax : 4 + 3 * (ix - 2) + (ax - 1)
        idy = (iy == 1) ? ay : 4 + 3 * (iy - 2) + (ay - 1)
        idz = (iz == 1) ? az : 4 + 3 * (iz - 2) + (az - 1)

        Bx_pts[idx, idy, idz] = Bx_host[ax, ay, az, ix, iy, iz]
        By_pts[idx, idy, idz] = By_host[ax, ay, az, ix, iy, iz]
        Bz_pts[idx, idy, idz] = Bz_host[ax, ay, az, ix, iy, iz]
        psi_pts[idx, idy, idz] = psi_host[ax, ay, az, ix, iy, iz]
        Ex_pts[idx, idy, idz] = Ex_host[ax, ay, az, ix, iy, iz]
        Ey_pts[idx, idy, idz] = Ey_host[ax, ay, az, ix, iy, iz]
        Ez_pts[idx, idy, idz] = Ez_host[ax, ay, az, ix, iy, iz]
        n_pts[idx, idy, idz] = n_host[ax, ay, az, ix, iy, iz]
        ux_pts[idx, idy, idz] = ux_host[ax, ay, az, ix, iy, iz]
        uy_pts[idx, idy, idz] = uy_host[ax, ay, az, ix, iy, iz]
        uz_pts[idx, idy, idz] = uz_host[ax, ay, az, ix, iy, iz]
        Pe_pts[idx, idy, idz] = Pe_host[ax, ay, az, ix, iy, iz]
    end

    vtk = vtk_grid(filepath, x_pts, y_pts, z_pts)

    B_vec = Array{Float64, 4}(undef, 3, N_xpts, N_ypts, N_zpts)
    E_vec = Array{Float64, 4}(undef, 3, N_xpts, N_ypts, N_zpts)
    u_vec = Array{Float64, 4}(undef, 3, N_xpts, N_ypts, N_zpts)

    B_vec[1, :, :, :] = Bx_pts; B_vec[2, :, :, :] = By_pts; B_vec[3, :, :, :] = Bz_pts
    E_vec[1, :, :, :] = Ex_pts; E_vec[2, :, :, :] = Ey_pts; E_vec[3, :, :, :] = Ez_pts
    u_vec[1, :, :, :] = ux_pts; u_vec[2, :, :, :] = uy_pts; u_vec[3, :, :, :] = uz_pts

    vtk["B"] = B_vec
    vtk["E"] = E_vec
    vtk["u"] = u_vec

    vtk["Bx"] = Bx_pts
    vtk["By"] = By_pts
    vtk["Bz"] = Bz_pts
    vtk["psi"] = psi_pts
    vtk["Ex"] = Ex_pts
    vtk["Ey"] = Ey_pts
    vtk["Ez"] = Ez_pts
    vtk["n"] = n_pts
    vtk["Pe"] = Pe_pts

    B_mag = @. sqrt(Bx_pts^2 + By_pts^2 + Bz_pts^2)
    vtk["B_mag"] = B_mag
    vtk["P_mag"] = @. 0.5 * B_mag^2

    return vtk_save(vtk)
end

"""
    write_vtk_fields(filepath::AbstractString, x::AbstractVector, y::AbstractVector,
                     fields::AbstractDict{<:AbstractString, <:AbstractArray})

Export arbitrary 2D gridded fields to a `.vtr` rectilinear VTK file.
"""
function write_vtk_fields(
        filepath::AbstractString,
        x::AbstractVector{<:Real},
        y::AbstractVector{<:Real},
        fields::AbstractDict{<:AbstractString, <:AbstractArray}
    )
    clean_path = endswith(filepath, ".vtr") ? filepath[1:(end - 4)] : filepath
    vtk = vtk_grid(clean_path, Float64.(x), Float64.(y))
    for (name, val) in fields
        vtk[name] = Float64.(val)
    end
    return vtk_save(vtk)
end

"""
    write_vtk_fields(filepath::AbstractString, x::AbstractVector, y::AbstractVector, z::AbstractVector,
                     fields::AbstractDict{<:AbstractString, <:AbstractArray})

Export arbitrary 3D gridded fields to a `.vtr` rectilinear VTK file.
"""
function write_vtk_fields(
        filepath::AbstractString,
        x::AbstractVector{<:Real},
        y::AbstractVector{<:Real},
        z::AbstractVector{<:Real},
        fields::AbstractDict{<:AbstractString, <:AbstractArray}
    )
    clean_path = endswith(filepath, ".vtr") ? filepath[1:(end - 4)] : filepath
    vtk = vtk_grid(clean_path, Float64.(x), Float64.(y), Float64.(z))
    for (name, val) in fields
        vtk[name] = Float64.(val)
    end
    return vtk_save(vtk)
end

"""
    write_vtk_vdf(filepath::AbstractString, grid::PhaseGrid3D3V, basis::GLLBasis,
                  pool::PhaseSpacePool3D3V, mgr::BlockManager, ix::Int, iy::Int, iz::Int)

Export 3D velocity distribution function f(vx, vy, vz) at 3D spatial element (ix, iy, iz) to a `.vtr` file.
"""
function write_vtk_vdf(
        filepath::AbstractString,
        grid::PhaseGrid3D3V,
        basis::GLLBasis,
        pool::PhaseSpacePool3D3V,
        mgr::BlockManager,
        ix::Int,
        iy::Int,
        iz::Int
    )
    coords = Array(pool.block_coords)
    active_b = [b for b in 1:mgr.n_active if coords[1, b] == ix && coords[2, b] == iy && coords[3, b] == iz]
    isempty(active_b) && return String[]

    ivx_min = minimum(coords[4, b] for b in active_b)
    ivx_max = maximum(coords[4, b] for b in active_b)
    ivy_min = minimum(coords[5, b] for b in active_b)
    ivy_max = maximum(coords[5, b] for b in active_b)
    ivz_min = minimum(coords[6, b] for b in active_b)
    ivz_max = maximum(coords[6, b] for b in active_b)

    Nbx = ivx_max - ivx_min + 1
    Nby = ivy_max - ivy_min + 1
    Nbz = ivz_max - ivz_min + 1

    ξ = basis.ξ
    Nvx_pts = 1 + 3 * Nbx
    Nvy_pts = 1 + 3 * Nby
    Nvz_pts = 1 + 3 * Nbz

    vx_pts = zeros(Float64, Nvx_pts)
    vy_pts = zeros(Float64, Nvy_pts)
    vz_pts = zeros(Float64, Nvz_pts)

    for (k, ivx) in enumerate(ivx_min:ivx_max), β in 1:length(basis.ξ)
        idx = (k == 1) ? β : 4 + 3 * (k - 2) + (β - 1)
        vx_pts[idx] = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))
    end
    for (k, ivy) in enumerate(ivy_min:ivy_max), γ in 1:length(basis.ξ)
        idx = (k == 1) ? γ : 4 + 3 * (k - 2) + (γ - 1)
        vy_pts[idx] = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
    end
    for (k, ivz) in enumerate(ivz_min:ivz_max), δ in 1:length(basis.ξ)
        idx = (k == 1) ? δ : 4 + 3 * (k - 2) + (δ - 1)
        vz_pts[idx] = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))
    end

    f_data = zeros(Float64, Nvx_pts, Nvy_pts, Nvz_pts)
    f_arr = Array(pool.f)

    for b in active_b
        ivx = coords[4, b]
        ivy = coords[5, b]
        ivz = coords[6, b]
        kx = ivx - ivx_min + 1
        ky = ivy - ivy_min + 1
        kz = ivz - ivz_min + 1

        for δ in 1:length(basis.ξ), γ in 1:length(basis.ξ), β in 1:length(basis.ξ)
            idx_x = (kx == 1) ? β : 4 + 3 * (kx - 2) + (β - 1)
            idx_y = (ky == 1) ? γ : 4 + 3 * (ky - 2) + (γ - 1)
            idx_z = (kz == 1) ? δ : 4 + 3 * (kz - 2) + (δ - 1)
            f_data[idx_x, idx_y, idx_z] = f_arr[β, γ, δ, 1, 1, 1, b]
        end
    end

    out_file = filepath * ".vtr"
    vtk_grid(filepath, vx_pts, vy_pts, vz_pts) do vtk
        vtk["f"] = f_data
    end
    return [out_file]
end

function save_checkpoint(
        filepath::AbstractString,
        grid::PhaseGrid3D3V,
        basis::GLLBasis,
        fields::HybridFields3D,
        pool::PhaseSpacePool3D3V,
        mgr::BlockManager;
        t::Real = 0.0,
        step::Integer = 0,
        dt::Real = 0.0,
        cfl::Real = 0.0,
        n_subcycles::Integer = 0,
        stepper::Symbol = :ssprk3,
        metadata::AbstractDict = Dict{String, Any}()
    )
    n_active = mgr.n_active

    fields_dict = Dict{String, Any}(
        "Bx" => Array(fields.Bx),
        "By" => Array(fields.By),
        "Bz" => Array(fields.Bz),
        "psi" => Array(fields.psi),
        "Ex" => Array(fields.Ex),
        "Ey" => Array(fields.Ey),
        "Ez" => Array(fields.Ez),
        "n" => Array(fields.n),
        "ux" => Array(fields.ux),
        "uy" => Array(fields.uy),
        "uz" => Array(fields.uz),
        "Pe" => Array(fields.Pe)
    )
    if fields.Pe_par !== nothing
        fields_dict["Pe_par"] = Array(fields.Pe_par)
        fields_dict["Pe_perp"] = Array(fields.Pe_perp)
    end

    pool_dict = Dict{String, Any}(
        "n_active" => n_active,
        "block_coords" => Array(pool.block_coords[:, 1:n_active]),
        "neighbors" => Array(pool.neighbors[:, 1:n_active]),
        "f" => Array(pool.f[:, :, :, :, :, :, 1:n_active]),
        "f0" => Array(pool.f0[:, :, :, :, :, :, 1:n_active]),
        "free_list" => Array(mgr.free_list)
    )

    scalars = Dict{String, Any}(
        "t" => Float64(t),
        "step" => Int(step),
        "dt" => Float64(dt),
        "cfl" => Float64(cfl),
        "n_subcycles" => Int(n_subcycles),
        "stepper" => String(stepper)
    )

    jldsave(filepath; grid, basis, fields_dict, pool_dict, scalars, metadata)
    return filepath
end

"""
    VTKFieldData

Container holding ingested VTK rectilinear grid coordinates and simulation fields.
Supports both property access (`data.coords.x`, `data.fields["n"]`, `data.x`, `data.n`)
and dictionary-style indexing (`data[:x]`, `data["n"]`).
"""
struct VTKFieldData
    coords::NamedTuple{(:x, :y, :z), Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}}}
    fields::Dict{String, Array{Float64}}
end

function Base.getproperty(d::VTKFieldData, s::Symbol)
    if s === :coords
        return getfield(d, :coords)
    elseif s === :fields
        return getfield(d, :fields)
    elseif s in (:x, :y, :z)
        return getproperty(getfield(d, :coords), s)
    elseif string(s) in keys(getfield(d, :fields))
        return getfield(d, :fields)[string(s)]
    else
        return getfield(d, s)
    end
end

function Base.getindex(d::VTKFieldData, key::Symbol)
    if key in (:x, :y, :z)
        return getproperty(getfield(d, :coords), key)
    elseif string(key) in keys(getfield(d, :fields))
        return getfield(d, :fields)[string(key)]
    else
        throw(KeyError(key))
    end
end

function Base.getindex(d::VTKFieldData, key::AbstractString)
    skey = Symbol(key)
    if skey in (:x, :y, :z)
        return getproperty(getfield(d, :coords), skey)
    elseif haskey(getfield(d, :fields), key)
        return getfield(d, :fields)[key]
    else
        throw(KeyError(key))
    end
end

Base.haskey(d::VTKFieldData, key::Symbol) = key in (:x, :y, :z) || string(key) in keys(getfield(d, :fields))
Base.haskey(d::VTKFieldData, key::AbstractString) = key in ("x", "y", "z") || haskey(getfield(d, :fields), key)
Base.keys(d::VTKFieldData) = [keys(getfield(d, :fields))...; "x"; "y"; "z"]

"""
    VTKVDFData

Container holding ingested 3D velocity distribution function volume and velocity coordinates.
Supports both property access (`vdf.vcoords.vx`, `vdf.vx`, `vdf.f`) and indexing (`vdf[:vx]`, `vdf["f"]`).
"""
struct VTKVDFData
    vcoords::NamedTuple{(:vx, :vy, :vz), Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}}}
    f::Array{Float64, 3}
end

function Base.getproperty(d::VTKVDFData, s::Symbol)
    if s === :vcoords
        return getfield(d, :vcoords)
    elseif s === :f
        return getfield(d, :f)
    elseif s in (:vx, :vy, :vz)
        return getproperty(getfield(d, :vcoords), s)
    else
        return getfield(d, s)
    end
end

function Base.getindex(d::VTKVDFData, key::Symbol)
    if key in (:vx, :vy, :vz)
        return getproperty(getfield(d, :vcoords), key)
    elseif key === :f
        return getfield(d, :f)
    else
        throw(KeyError(key))
    end
end

function Base.getindex(d::VTKVDFData, key::AbstractString)
    if key in ("vx", "vy", "vz")
        return getproperty(getfield(d, :vcoords), Symbol(key))
    elseif key == "f"
        return getfield(d, :f)
    else
        throw(KeyError(key))
    end
end

Base.haskey(d::VTKVDFData, key::Symbol) = key in (:vx, :vy, :vz, :f)
Base.haskey(d::VTKVDFData, key::AbstractString) = key in ("vx", "vy", "vz", "f")
Base.keys(d::VTKVDFData) = ["vx", "vy", "vz", "f"]

"""
    load_vtk_fields(filepath::AbstractString)

Load macroscopic simulation fields and spatial grid coordinates from a VTK XML Rectilinear Grid (`.vtr`) file.
Returns a `VTKFieldData` container supporting property access (`data.x`, `data.n`, `data.coords`, `data.fields`)
and indexing (`data[:x]`, `data["n"]`).
"""
function load_vtk_fields(filepath::AbstractString)
    clean_path = endswith(filepath, ".vtr") ? filepath : filepath * ".vtr"
    !isfile(clean_path) && Base.systemerror(:open, true; extrainfo = "VTK file not found: $clean_path")

    vtk = VTKFile(clean_path)
    raw_coords = get_coordinates(vtk)
    x = Float64.(raw_coords[1])
    y = Float64.(raw_coords[2])
    z = Float64.(raw_coords[3])

    dims = (length(x), length(y), length(z))

    pd = get_point_data(vtk)
    fields = Dict{String, Array{Float64}}()

    for name in keys(pd)
        raw_data = Float64.(get_data(pd[name]))
        if ndims(raw_data) == 1
            if dims[3] == 1 && dims[2] == 1
                fields[name] = raw_data
            elseif dims[3] == 1
                fields[name] = reshape(raw_data, dims[1], dims[2])
            else
                fields[name] = reshape(raw_data, dims[1], dims[2], dims[3])
            end
        elseif ndims(raw_data) == 2 && size(raw_data, 1) == 3
            if dims[3] == 1 && dims[2] == 1
                fields[name] = raw_data
            elseif dims[3] == 1
                fields[name] = reshape(raw_data, 3, dims[1], dims[2])
            else
                fields[name] = reshape(raw_data, 3, dims[1], dims[2], dims[3])
            end
        else
            fields[name] = raw_data
        end
    end

    # Also synthesize combined vector field 'B' if components exist but 'B' is not in pd
    if !("B" in keys(fields)) && haskey(fields, "B_x") && haskey(fields, "B_y") && haskey(fields, "B_z")
        Bx = fields["B_x"]
        By = fields["B_y"]
        Bz = fields["B_z"]
        if ndims(Bx) == 1
            fields["B"] = hcat(Bx, By, Bz)
        elseif ndims(Bx) == 2
            B_comb = zeros(Float64, size(Bx, 1), size(Bx, 2), 3)
            B_comb[:, :, 1] = Bx
            B_comb[:, :, 2] = By
            B_comb[:, :, 3] = Bz
            fields["B"] = B_comb
        elseif ndims(Bx) == 3
            B_comb = zeros(Float64, size(Bx, 1), size(Bx, 2), size(Bx, 3), 3)
            B_comb[:, :, :, 1] = Bx
            B_comb[:, :, :, 2] = By
            B_comb[:, :, :, 3] = Bz
            fields["B"] = B_comb
        end
    end

    # Unpack vector components for B, E, u if present
    for vec_name in ("B", "E", "u")
        if haskey(fields, vec_name)
            arr = fields[vec_name]
            if ndims(arr) == 2 && size(arr, 1) == 3
                !haskey(fields, "$(vec_name)_x") && (fields["$(vec_name)_x"] = arr[1, :])
                !haskey(fields, "$(vec_name)_y") && (fields["$(vec_name)_y"] = arr[2, :])
                !haskey(fields, "$(vec_name)_z") && (fields["$(vec_name)_z"] = arr[3, :])
            elseif ndims(arr) == 3 && size(arr, 3) == 3
                !haskey(fields, "$(vec_name)_x") && (fields["$(vec_name)_x"] = arr[:, :, 1])
                !haskey(fields, "$(vec_name)_y") && (fields["$(vec_name)_y"] = arr[:, :, 2])
                !haskey(fields, "$(vec_name)_z") && (fields["$(vec_name)_z"] = arr[:, :, 3])
            elseif ndims(arr) == 3 && size(arr, 1) == 3
                !haskey(fields, "$(vec_name)_x") && (fields["$(vec_name)_x"] = arr[1, :, :])
                !haskey(fields, "$(vec_name)_y") && (fields["$(vec_name)_y"] = arr[2, :, :])
                !haskey(fields, "$(vec_name)_z") && (fields["$(vec_name)_z"] = arr[3, :, :])
            elseif ndims(arr) == 4 && size(arr, 4) == 3
                !haskey(fields, "$(vec_name)_x") && (fields["$(vec_name)_x"] = arr[:, :, :, 1])
                !haskey(fields, "$(vec_name)_y") && (fields["$(vec_name)_y"] = arr[:, :, :, 2])
                !haskey(fields, "$(vec_name)_z") && (fields["$(vec_name)_z"] = arr[:, :, :, 3])
            elseif ndims(arr) == 4 && size(arr, 1) == 3
                !haskey(fields, "$(vec_name)_x") && (fields["$(vec_name)_x"] = arr[1, :, :, :])
                !haskey(fields, "$(vec_name)_y") && (fields["$(vec_name)_y"] = arr[2, :, :, :])
                !haskey(fields, "$(vec_name)_z") && (fields["$(vec_name)_z"] = arr[3, :, :, :])
            end
        end
    end

    return VTKFieldData((x = x, y = y, z = z), fields)
end

"""
    load_vtk_vdf(filepath::AbstractString)

Load 3D velocity distribution function volume and velocity coordinates from a `.vtr` file.
Returns a `VTKVDFData` container supporting property access (`vdf.vx`, `vdf.f`, `vdf.vcoords`)
and indexing (`vdf[:vx]`, `vdf["f"]`).
"""
function load_vtk_vdf(filepath::AbstractString)
    clean_path = endswith(filepath, ".vtr") ? filepath : filepath * ".vtr"
    !isfile(clean_path) && Base.systemerror(:open, true; extrainfo = "VDF VTK file not found: $clean_path")

    vtk = VTKFile(clean_path)
    raw_coords = get_coordinates(vtk)
    vx = Float64.(raw_coords[1])
    vy = Float64.(raw_coords[2])
    vz = Float64.(raw_coords[3])

    pd = get_point_data(vtk)
    !("f" in keys(pd)) && error("VTK file does not contain 'f' distribution data")

    raw_f = Float64.(get_data(pd["f"]))
    f = reshape(raw_f, length(vx), length(vy), length(vz))

    return VTKVDFData((vx = vx, vy = vy, vz = vz), f)
end

end # module IO
