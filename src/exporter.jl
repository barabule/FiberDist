




@inline function _write_fot6_col!(out::Matrix{Float32}, row_offset::Int, col::Int, a::FOT5)
    @inbounds begin
        out[row_offset + 1, col] = Float32(get_a11(a))
        out[row_offset + 2, col] = Float32(get_a22(a))
        out[row_offset + 3, col] = Float32(get_a33(a))
        out[row_offset + 4, col] = Float32(get_a12(a))
        out[row_offset + 5, col] = Float32(get_a23(a))
        out[row_offset + 6, col] = Float32(get_a13(a))
    end
end

function _pack_fot6_matrix(fots::AbstractVector{<:FOT5})::Matrix{Float32}
    n = length(fots)
    out = Matrix{Float32}(undef, 6, n)
    @inbounds for i in 1:n
        _write_fot6_col!(out, 0, i, fots[i])
    end
    return out
end

function _pack_layered_fot6_matrix(lfot::LayeredFOT)::Matrix{Float32}
    n_l = nlayers(lfot)
    n_i = nitems(lfot)
    out = Matrix{Float32}(undef, 6 * n_l, n_i)
    @inbounds for i in 1:n_i, l in 1:n_l
        _write_fot6_col!(out, 6 * (l - 1), i, lfot[l, i])
    end
    return out
end

_pack_vec3_matrix(vecs::AbstractVector)::Matrix{Float32} = _pack_mat3(Float32, vecs)

function _write_vtu_fot!(
    vtk,
    loc,
    lfot::LayeredFOT,
    expected_n::Int,
    label::AbstractString,
    include_per_layer_arrays::Bool,
    include_packed_layered::Bool,
)
    @assert nitems(lfot) == expected_n "$label item count ($(nitems(lfot))) != $expected_n"
    vtk["FOT_ShellAvg", loc] = _pack_fot6_matrix(lfot.shell_avg)

    if include_per_layer_arrays
        for l in 1:nlayers(lfot)
            vtk[@sprintf("FOT_Layer_%02d", l), loc] = _pack_fot6_matrix(@view lfot.layers[l, :])
        end
    end

    if include_packed_layered
        vtk["FOT_Layered", loc] = _pack_layered_fot6_matrix(lfot)
    end
end

"""
    export_surface_vtu(
        filepath::AbstractString,
        src;
        include_per_layer_arrays::Bool = true,
        include_packed_layered::Bool = true,
        compress::Bool = true
    ) -> String

Exports surface mesh geometry and surface-projected face (`VTKCellData`) and vertex
(`VTKPointData`) fields to a VTK XML Unstructured Grid (`.vtu`) file without touching
any voxel grid data.
"""
function export_surface_vtu(
    filepath::AbstractString,
    src;
    include_per_layer_arrays::Bool = true,
    include_packed_layered::Bool = true,
    compress::Bool = true
)::String
    md    = _read_field(src.meshdata)
    verts = GeometryBasics.coordinates(md.mesh)
    faces = GeometryBasics.faces(md.mesh)

    n_verts = length(verts)
    n_tris  = length(faces)

    pts = _pack_vec3_matrix(verts)

    cells = [
        MeshCell(
            VTKCellTypes.VTK_TRIANGLE,
            Int[
                GeometryBasics.value(f[1]),
                GeometryBasics.value(f[2]),
                GeometryBasics.value(f[3]),
            ],
        )
        for f in faces
    ]

    base_path = lowercase(splitext(filepath)[2]) == ".vtu" ? splitext(filepath)[1] : String(filepath)

    out_files = vtk_grid(base_path, pts, cells; compress = compress) do vtk
        # ---------------------------------------------------------------------
        # 1. Global Metadata (VTKFieldData)
        # ---------------------------------------------------------------------
        fot_meta = _has_field(src, :tri_fot) ? _read_field(src.tri_fot) :
                   _has_field(src, :vertex_fot) ? _read_field(src.vertex_fot) : nothing
        if fot_meta !== nothing
            vtk["Zeta", VTKFieldData()] = Float32.(fot_meta.zeta)
            vtk["NumHalfThicknessLayers", VTKFieldData()] = Int32[nlayers(fot_meta)]
        end

        _has_field(src, :polymer) && (vtk["Polymer", VTKFieldData()] = [String(_read_field(src.polymer))])
        _has_field(src, :fiber)   && (vtk["Fiber", VTKFieldData()]   = [String(_read_field(src.fiber))])
        if _has_field(src, :fiber_wt_fraction)
            vtk["FiberWtFraction", VTKFieldData()] = Float32[Float32(_read_field(src.fiber_wt_fraction))]
        end

        # ---------------------------------------------------------------------
        # 2. Per-Face Data (VTKCellData)
        # ---------------------------------------------------------------------
        if _has_field(src, :tri_fot)
            _write_vtu_fot!(
                vtk, VTKCellData(), _read_field(src.tri_fot), n_tris, "tri_fot",
                include_per_layer_arrays, include_packed_layered,
            )
        end

        if _has_field(src, :stats)
            st = _read_field(src.stats)
            if hasproperty(st, :fill_time) && length(st.fill_time) == n_tris
                vtk["FillTime", VTKCellData()] = Float32.(st.fill_time)
            end
            if hasproperty(st, :flow_dir) && length(st.flow_dir) == n_tris
                vtk["FlowDirection", VTKCellData()] = _pack_vec3_matrix(st.flow_dir)
            end
            if hasproperty(st, :normals) && length(st.normals) == n_tris
                vtk["Normals", VTKCellData()] = _pack_vec3_matrix(st.normals)
            end
            if hasproperty(st, :divergence) && length(st.divergence) == n_tris
                vtk["Divergence", VTKCellData()] = Float32.(st.divergence)
            end
            if hasproperty(st, :thickness) && length(st.thickness) == n_tris
                vtk["Thickness", VTKCellData()] = Float32.(st.thickness)
            end
            if hasproperty(st, :masks)
                for (mask_sym, vtu_name) in ((:weld_lines, "WeldLines"), (:air_traps, "AirTraps"))
                    hasproperty(st.masks, mask_sym) || continue
                    raw = getproperty(st.masks, mask_sym)
                    vtk[vtu_name, VTKCellData()] = UInt8.(_to_face_mask(raw, n_tris))
                end
            end
        end

        # ---------------------------------------------------------------------
        # 3. Per-Vertex Data (VTKPointData)
        # ---------------------------------------------------------------------
        if _has_field(src, :vertex_fot)
            _write_vtu_fot!(
                vtk, VTKPointData(), _read_field(src.vertex_fot), n_verts, "vertex_fot",
                include_per_layer_arrays, include_packed_layered,
            )
        end

        if _has_field(src, :fill_time)
            ft = _read_field(src.fill_time)
            if length(ft) == n_verts
                vtk["FillTime", VTKPointData()] = Float32.(ft)
            end
        end

        if _has_field(src, :vertex_flow_dir)
            vfd = _read_field(src.vertex_flow_dir)
            if length(vfd) == n_verts
                vtk["FlowDirection", VTKPointData()] = _pack_vec3_matrix(vfd)
            end
        elseif _has_field(src, :vertex_itp_f32) && _has_field(src, :stats)
            itp = _read_field(src.vertex_itp_f32)
            st  = _read_field(src.stats)
            if hasproperty(st, :flow_dir) && length(st.flow_dir) == n_tris && size(itp.W) == (n_verts, n_tris)
                vfd = itp.W * st.flow_dir
                @inbounds for i in 1:n_verts
                    nrm = norm(vfd[i])
                    vfd[i] = nrm > 1f-6 ? (vfd[i] / nrm) : zero(eltype(vfd))
                end
                vtk["FlowDirection", VTKPointData()] = _pack_vec3_matrix(vfd)
            end
        end

        if _has_field(src, :stats)
            st = _read_field(src.stats)
            if hasproperty(st, :masks)
                for (mask_sym, vtu_name) in ((:weld_lines, "WeldLines"), (:air_traps, "AirTraps"))
                    hasproperty(st.masks, mask_sym) || continue
                    raw = getproperty(st.masks, mask_sym)
                    f_inds = raw isa AbstractVector{Bool} ? findall(raw) : raw
                    v_inds = project_defects_to_vertices(md.mesh, f_inds)
                    vtk[vtu_name, VTKPointData()] = UInt8.(_to_face_mask(v_inds, n_verts))
                end
            end
        end
    end

    return first(out_files)
end



### CSV File


"""
    export_surface_csv(filepath::AbstractString,
                            src;
                            per_face = true,
                            include_all_fot_layers = true,
                            )

Writes a csv text file with per face layer data:
-coordinates of layer centroid 
-followed by full fiber orientation tensor (a11, a22, a33, a12, a23, a31)
"""
function export_surface_csv(filepath::AbstractString,
                            src;
                            include_all_fot_layers = true,
                            )

    md = _read_field(src.meshdata)

    stats = _read_field(src.stats)
    thickness = stats.thickness

    tri_fot = _read_field(src.tri_fot)

    faces = md.mesh.faces
    verts = md.mesh.position

    # LayeredFOT{T}(zeta, layers, shell_avg)
    @assert length(faces) == size(tri_fot.layers)[2]
    @assert length(faces) == length(stats.centroids)
    

    zeta = tri_fot.zeta #normalized coords
    layers = tri_fot.layers
    shell_avg = tri_fot.shell_avg


    open(filepath, "w+") do io
    
        println(io, join(["X", "Y", "Z", "a11", "a22", "a33", "a12", "a23", "a31"], ","))
        
        for idx in eachindex(faces)
             
            C = stats.centroids[idx]
            N = stats.normals[idx]

            if include_all_fot_layers
                for j in eachindex(zeta)
                    P = C - (1 - zeta[j]) * N * thickness[idx]
                    
                    a = layers[j, idx]
                    __write_line(io, P, a)
                    # return nothing
                end
            else #averaged
                
                a = shell_avg[idx]
                __write_line(io, C, a)
            end
            
        end
    end
    return nothing
end


function __write_line(io::IO, P, a)
    X, Y, Z = P
    a11 = get_a11(a)
    a22 = get_a22(a)
    a33 = get_a33(a)
    a12 = get_a12(a)
    a23 = get_a23(a)
    a31 = get_a13(a)
    line = [X, Y, Z, a11, a22, a33, a12, a23, a31] |> 
                 (v)-> round.(v, digits = 8) .|> 
                string |>
                s -> join(s, ",")
    # @info "line", line
    println(io, line
            )
    nothing
end


#### Moldflow 


function _xml_escape(s::AbstractString)::String
    s = replace(s, "&" => "&amp;")
    s = replace(s, "<" => "&lt;")
    s = replace(s, ">" => "&gt;")
    s = replace(s, "\"" => "&quot;")
    return replace(s, "'" => "&apos;")
end

function _format_fot6_line(a::FOT5, moldflow_voigt_order::Bool)::String
    a11 = Float32(get_a11(a))
    a22 = Float32(get_a22(a))
    a33 = Float32(get_a33(a))
    a12 = Float32(get_a12(a))
    a23 = Float32(get_a23(a))
    a13 = Float32(get_a13(a))
    if moldflow_voigt_order
        # Standard Moldflow XML order: a11 a22 a33 a12 a13 a23
        return @sprintf("%.6e %.6e %.6e %.6e %.6e %.6e", a11, a22, a33, a12, a13, a23)
    else
        # Matches _pack_fot6_matrix order: a11 a22 a33 a12 a23 a13
        return @sprintf("%.6e %.6e %.6e %.6e %.6e %.6e", a11, a22, a33, a12, a23, a13)
    end
end

function _full_thickness_layers(lfot::LayeredFOT, mirror_half_thickness::Bool)
    n_half = nlayers(lfot)
    zeta = Float32.(lfot.zeta)
    if mirror_half_thickness
        # Map core-to-wall zeta in [0, 1] onto full-thickness xi in [-1, 1]
        # Bottom half (wall -> core): -zeta[n_half:-1:1], Top half (core -> wall): +zeta[1:n_half]
        xi = Vector{Float32}(undef, 2 * n_half)
        layer_map = Vector{Int}(undef, 2 * n_half)
        @inbounds for k in 1:n_half
            src_idx = n_half - k + 1
            xi[k] = -zeta[src_idx]
            layer_map[k] = src_idx
        end
        @inbounds for k in 1:n_half
            xi[n_half + k] = zeta[k]
            layer_map[n_half + k] = k
        end
        return xi, layer_map
    else
        return zeta, collect(1:n_half)
    end
end

function _write_xml_dataset(
    f::Function,
    io::IO,
    id::AbstractString,
    name::AbstractString,
    dtype::AbstractString,
    components::Int,
    n_items::Int;
    units::AbstractString = "",
    indep_time::Union{Nothing, Float32} = nothing,
)
    println(io, "  <Dataset id=\"$id\" name=\"$name\" type=\"$dtype\" components=\"$components\" units=\"$units\">")
    if indep_time !== nothing
        @printf(io, "    <IndependentVariable name=\"Time\" units=\"s\" value=\"%.6e\"/>\n", indep_time)
    end
    println(io, "    <Data>")
    @inbounds for i in 1:n_items
        f(i)
    end
    println(io, "    </Data>")
    println(io, "  </Dataset>")
end
