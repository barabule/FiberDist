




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

# """
#     export_surface_moldflow(
#         filepath::AbstractString,
#         src;
#         mirror_half_thickness::Bool = true,
#         moldflow_voigt_order::Bool = true,
#         include_shell_avg::Bool = true,
#         fot_location::Symbol = :elemental,
#     ) -> Tuple{String, String}

# Exports surface mesh geometry, part thickness, and valve gate locations to an Autodesk
# Moldflow ASCII `.udm` file, and exports fill time, flow direction, defect masks, and
# through-thickness Fiber Orientation Tensors (FOT) to a companion Moldflow results `.xml`
# file.

# Returns `(udm_path, xml_path)`.
# """
# function export_surface_moldflow(
#     filepath::AbstractString,
#     src;
#     mirror_half_thickness::Bool = true,
#     moldflow_voigt_order::Bool = true,
#     include_shell_avg::Bool = true,
#     fot_location::Symbol = :elemental,
# )::Tuple{String, String}
#     fot_location in (:elemental, :nodal) ||
#         throw(ArgumentError("fot_location must be :elemental or :nodal, got :$fot_location"))

#     md    = _read_field(src.meshdata)
#     verts = GeometryBasics.coordinates(md.mesh)
#     faces = GeometryBasics.faces(md.mesh)

#     n_verts = length(verts)
#     n_tris  = length(faces)

#     ext = lowercase(splitext(filepath)[2])
#     base_path = (ext == ".udm" || ext == ".xml") ? splitext(filepath)[1] : String(filepath)
#     udm_path  = base_path * ".udm"
#     xml_path  = base_path * ".xml"
#     study_name = basename(base_path)

#     st = _has_field(src, :stats) ? _read_field(src.stats) : nothing
#     has_tri_thickness = st !== nothing && hasproperty(st, :thickness) && length(st.thickness) == n_tris

#     # -------------------------------------------------------------------------
#     # 1. Write Moldflow ASCII .udm (Nodes, Triangles, Thickness, Valve Gates)
#     # -------------------------------------------------------------------------
#     open(udm_path, "w") do io
#         println(io, "VERSION 2.0")
#         println(io, "UNITS MM")
#         println(io)

#         # Nodes (1-based IDs)
#         println(io, "BEGIN NODE")
#         @inbounds for (i, p) in enumerate(verts)
#             @printf(io, "  %d  %.6e  %.6e  %.6e\n", i, Float32(p[1]), Float32(p[2]), Float32(p[3]))
#         end
#         println(io, "END NODE")
#         println(io)

#         # Triangles (ElemID, PropertyID, N1, N2, N3)
#         # If per-triangle thickness is available, assign PropertyID = ElemID; otherwise PropertyID = 1
#         println(io, "BEGIN TRIANGLE")
#         @inbounds for (i, f) in enumerate(faces)
#             prop_id = has_tri_thickness ? i : 1
#             n1 = Int(GeometryBasics.value(f[1]))
#             n2 = Int(GeometryBasics.value(f[2]))
#             n3 = Int(GeometryBasics.value(f[3]))
#             @printf(io, "  %d  %d  %d  %d  %d\n", i, prop_id, n1, n2, n3)
#         end
#         println(io, "END TRIANGLE")
#         println(io)

#         # Part Thickness Properties
#         println(io, "BEGIN PROPERTY")
#         if has_tri_thickness
#             @inbounds for i in 1:n_tris
#                 h_val = max(Float32(st.thickness[i]), 1f-4)
#                 @printf(io, "  %d  PART_SURFACE  %.6e\n", i, h_val)
#             end
#         else
#             println(io, "  1  PART_SURFACE  2.000000e+00")
#         end
#         println(io, "END PROPERTY")
#         println(io)

#         # Valve Gates / Injection Locations snapped to nearest mesh vertex
#         gates = if _has_field(src, :solver_gates)
#             _read_field(src.solver_gates)
#         elseif _has_field(src, :gates)
#             _read_field(src.gates)
#         else
#             nothing
#         end

#         if gates !== nothing && !isempty(gates) && n_verts > 0
#             println(io, "BEGIN INJECTION_LOCATION")
#             for (g_idx, g) in enumerate(gates)
#                 gp = g.position
#                 best_v = 1
#                 best_d2 = Inf32
#                 @inbounds for v in 1:n_verts
#                     vp = verts[v]
#                     dx = Float32(vp[1]) - Float32(gp[1])
#                     dy = Float32(vp[2]) - Float32(gp[2])
#                     dz = Float32(vp[3]) - Float32(gp[3])
#                     d2 = dx * dx + dy * dy + dz * dz
#                     if d2 < best_d2
#                         best_d2 = d2
#                         best_v = v
#                     end
#                 end
#                 t_open = hasproperty(g, :open_time) ? Float32(g.open_time) : 0.0f0
#                 @printf(io, "  %d  %d  VALVE_GATE  %.6e\n", g_idx, best_v, t_open)
#             end
#             println(io, "END INJECTION_LOCATION")
#             println(io)
#         end
#     end

#     # -------------------------------------------------------------------------
#     # 2. Write Moldflow Results .xml (Fill Time, Thickness, Defects, Layered FOT)
#     # -------------------------------------------------------------------------
#     open(xml_path, "w") do io
#         println(io, "<?xml version=\"1.0\" encoding=\"utf-8\"?>")
#         println(io, "<MoldflowResults version=\"1.0\">")
#         println(io, "  <Header>")
#         println(io, "    <StudyName>$(_xml_escape(study_name))</StudyName>")
#         println(io, "    <MeshFile>$(_xml_escape(basename(udm_path)))</MeshFile>")
#         println(io, "    <AnalysisType>Fill</AnalysisType>")
#         println(io, "    <LengthUnits>mm</LengthUnits>")
#         if _has_field(src, :polymer)
#             println(io, "    <Polymer>$(_xml_escape(String(_read_field(src.polymer))))</Polymer>")
#         end
#         if _has_field(src, :fiber)
#             println(io, "    <Fiber>$(_xml_escape(String(_read_field(src.fiber))))</Fiber>")
#         end
#         if _has_field(src, :fiber_wt_fraction)
#             @printf(io, "    <FiberWtFraction>%.6f</FiberWtFraction>\n", Float32(_read_field(src.fiber_wt_fraction)))
#         end
#         println(io, "  </Header>")

#         # 2a. Nodal Fill Time (Dataset 1610)
#         if _has_field(src, :fill_time)
#             ft = _read_field(src.fill_time)
#             if length(ft) == n_verts
#                 max_ft = maximum(x -> isfinite(x) ? Float32(x) : 0.0f0, ft; init = 0.0f0)
#                 _write_xml_dataset(io, "1610", "Fill time", "Nodal", 1, n_verts; units = "s", indep_time = max_ft) do i
#                     val = isfinite(ft[i]) ? Float32(ft[i]) : 0.0f0
#                     @printf(io, "      <Item id=\"%d\">%.6e</Item>\n", i, val)
#                 end
#             end
#         end

#         # 2b. Elemental Fields from stats (Fill Time, Thickness, Flow Direction, Weld Lines, Air Traps)
#         if st !== nothing
#             if hasproperty(st, :fill_time) && length(st.fill_time) == n_tris
#                 max_ft = maximum(x -> isfinite(x) ? Float32(x) : 0.0f0, st.fill_time; init = 0.0f0)
#                 _write_xml_dataset(io, "1611", "Fill time (elemental)", "Elemental", 1, n_tris; units = "s", indep_time = max_ft) do i
#                     val = isfinite(st.fill_time[i]) ? Float32(st.fill_time[i]) : 0.0f0
#                     @printf(io, "      <Item id=\"%d\">%.6e</Item>\n", i, val)
#                 end
#             end

#             if has_tri_thickness
#                 _write_xml_dataset(io, "1600", "Part thickness", "Elemental", 1, n_tris; units = "mm") do i
#                     @printf(io, "      <Item id=\"%d\">%.6e</Item>\n", i, Float32(st.thickness[i]))
#                 end
#             end

#             if hasproperty(st, :flow_dir) && length(st.flow_dir) == n_tris
#                 _write_xml_dataset(io, "1620", "Flow direction", "Elemental", 3, n_tris) do i
#                     v = st.flow_dir[i]
#                     @printf(io, "      <Item id=\"%d\">%.6e %.6e %.6e</Item>\n", i, Float32(v[1]), Float32(v[2]), Float32(v[3]))
#                 end
#             end

#             if hasproperty(st, :masks)
#                 for (mask_sym, ds_id, ds_name) in (
#                     (:weld_lines, "1650", "Weld lines"),
#                     (:air_traps,  "1660", "Air traps"),
#                 )
#                     hasproperty(st.masks, mask_sym) || continue
#                     mask_bool = _to_face_mask(getproperty(st.masks, mask_sym), n_tris)
#                     _write_xml_dataset(io, ds_id, ds_name, "Elemental", 1, n_tris) do i
#                         println(io, "      <Item id=\"$i\">$(mask_bool[i] ? 1 : 0)</Item>")
#                     end
#                 end
#             end
#         end

#         # 2c. Fiber Orientation Tensor Datasets (Shell-Averaged + Layered)
#         use_elemental_fot = (fot_location == :elemental && _has_field(src, :tri_fot)) || !_has_field(src, :vertex_fot)
#         fot_field_sym = use_elemental_fot ? :tri_fot : :vertex_fot
#         fot_type_str  = use_elemental_fot ? "Elemental" : "Nodal"
#         expected_n    = use_elemental_fot ? n_tris : n_verts

#         if _has_field(src, fot_field_sym)
#             lfot = _read_field(getproperty(src, fot_field_sym))
#             @assert nitems(lfot) == expected_n "$(fot_field_sym) item count ($(nitems(lfot))) != $expected_n"

#             if include_shell_avg
#                 println(io, "  <Dataset id=\"4000\" name=\"Fiber orientation tensor (shell average)\" type=\"$fot_type_str\" components=\"6\" units=\"\">")
#                 println(io, "    <Data>")
#                 @inbounds for i in 1:expected_n
#                     println(io, "      <Item id=\"$i\">$(_format_fot6_line(lfot.shell_avg[i], moldflow_voigt_order))</Item>")
#                 end
#                 println(io, "    </Data>")
#                 println(io, "  </Dataset>")
#             end

#             xi_coords, layer_map = _full_thickness_layers(lfot, mirror_half_thickness)
#             n_out_layers = length(layer_map)

#             println(io, "  <Dataset id=\"4010\" name=\"Fiber orientation tensor\" type=\"$fot_type_str\" components=\"6\" layers=\"$n_out_layers\" units=\"\">")
#             println(io, "    <LayerInfo>")
#             for l in 1:n_out_layers
#                 @printf(io, "      <Layer index=\"%d\" normalizedThickness=\"%.6f\"/>\n", l, xi_coords[l])
#             end
#             println(io, "    </LayerInfo>")
#             println(io, "    <Data>")
#             @inbounds for i in 1:expected_n
#                 println(io, "      <Item id=\"$i\">")
#                 for l in 1:n_out_layers
#                     a = lfot[layer_map[l], i]
#                     println(io, "        <Layer index=\"$l\">$(_format_fot6_line(a, moldflow_voigt_order))</Layer>")
#                 end
#                 println(io, "      </Item>")
#             end
#             println(io, "    </Data>")
#             println(io, "  </Dataset>")
#         end

#         println(io, "</MoldflowResults>")
#     end

#     return (udm_path, xml_path)
# end