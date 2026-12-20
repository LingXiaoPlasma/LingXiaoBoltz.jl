module LingXiaoBoltzReadVTKExt

using LingXiaoBoltz.IO: IO, VTKFieldData, VTKVDFData
using LingXiaoIO: LingXiaoIO
using ReadVTK: get_coordinates, get_data, get_point_data

"""
    load_vtk_fields(filepath::AbstractString)

Load macroscopic simulation fields and spatial grid coordinates from a VTK XML Rectilinear Grid (`.vtr`) file.
Returns a `VTKFieldData` container supporting property access (`data.x`, `data.n`, `data.coords`, `data.fields`)
and indexing (`data[:x]`, `data["n"]`).
"""
function IO._load_vtk_fields_impl(filepath::String)
    clean_path = endswith(filepath, ".vtr") ? filepath : filepath * ".vtr"
    !isfile(clean_path) && Base.systemerror(:open, true; extrainfo = "VTK file not found: $clean_path")

    vtk = LingXiaoIO.read_vtk_rectilinear(clean_path)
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
function IO._load_vtk_vdf_impl(filepath::String)
    clean_path = endswith(filepath, ".vtr") ? filepath : filepath * ".vtr"
    !isfile(clean_path) && Base.systemerror(:open, true; extrainfo = "VDF VTK file not found: $clean_path")

    vtk = LingXiaoIO.read_vtk_rectilinear(clean_path)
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



end # module LingXiaoBoltzReadVTKExt
