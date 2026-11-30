




function _pack_fot6_matrix(fots::AbstractVector{<:FOT5})::Matrix{Float32}
    n = length(fots)
    out = Matrix{Float32}(undef, 6, n)
    @inbounds for i in 1:n
        a = fots[i]
        out[1, i] = Float32(get_a11(a))
        out[2, i] = Float32(get_a22(a))
        out[3, i] = Float32(get_a33(a))
        out[4, i] = Float32(get_a12(a))
        out[5, i] = Float32(get_a23(a))
        out[6, i] = Float32(get_a13(a))
    end
    return out
end

function _pack_layered_fot6_matrix(lfot::LayeredFOT)::Matrix{Float32}
    n_l = nlayers(lfot)
    n_i = nitems(lfot)
    out = Matrix{Float32}(undef, 6 * n_l, n_i)
    @inbounds for i in 1:n_i, l in 1:n_l
        a = lfot[l, i]
        base = 6 * (l - 1)
        out[base + 1, i] = Float32(get_a11(a))
        out[base + 2, i] = Float32(get_a22(a))
        out[base + 3, i] = Float32(get_a33(a))
        out[base + 4, i] = Float32(get_a12(a))
        out[base + 5, i] = Float32(get_a23(a))
        out[base + 6, i] = Float32(get_a13(a))
    end
    return out
end

function _pack_vec3_matrix(vecs::AbstractVector)::Matrix{Float32}
    n = length(vecs)
    out = Matrix{Float32}(undef, 3, n)
    @inbounds for i in 1:n
        v = vecs[i]
        out[1, i] = Float32(v[1])
        out[2, i] = Float32(v[2])
        out[3, i] = Float32(v[3])
    end
    return out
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

    pts = Matrix{Float32}(undef, 3, n_verts)
    @inbounds for (i, p) in enumerate(verts)
        pts[1, i] = Float32(p[1])
        pts[2, i] = Float32(p[2])
        pts[3, i] = Float32(p[3])
    end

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
        if _has_field(src, :tri_fot)
            tfot = _read_field(src.tri_fot)
            vtk["Zeta", VTKFieldData()] = Float32.(tfot.zeta)
            vtk["NumHalfThicknessLayers", VTKFieldData()] = Int32[nlayers(tfot)]
        elseif _has_field(src, :vertex_fot)
            vfot = _read_field(src.vertex_fot)
            vtk["Zeta", VTKFieldData()] = Float32.(vfot.zeta)
            vtk["NumHalfThicknessLayers", VTKFieldData()] = Int32[nlayers(vfot)]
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
            tfot = _read_field(src.tri_fot)
            @assert nitems(tfot) == n_tris "tri_fot item count ($(nitems(tfot))) != n_tris ($n_tris)"

            vtk["FOT_ShellAvg", VTKCellData()] = _pack_fot6_matrix(tfot.shell_avg)

            if include_per_layer_arrays
                for l in 1:nlayers(tfot)
                    layer_vec = @view tfot.layers[l, :]
                    vtk[@sprintf("FOT_Layer_%02d", l), VTKCellData()] = _pack_fot6_matrix(layer_vec)
                end
            end

            if include_packed_layered
                vtk["FOT_Layered", VTKCellData()] = _pack_layered_fot6_matrix(tfot)
            end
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
                if hasproperty(st.masks, :weld_lines) && length(st.masks.weld_lines) == n_tris
                    vtk["WeldLines", VTKCellData()] = UInt8.(Bool.(st.masks.weld_lines))
                end
                if hasproperty(st.masks, :air_traps) && length(st.masks.air_traps) == n_tris
                    vtk["AirTraps", VTKCellData()] = UInt8.(Bool.(st.masks.air_traps))
                end
            end
        end

        # ---------------------------------------------------------------------
        # 3. Per-Vertex Data (VTKPointData)
        # ---------------------------------------------------------------------
        if _has_field(src, :vertex_fot)
            vfot = _read_field(src.vertex_fot)
            @assert nitems(vfot) == n_verts "vertex_fot item count ($(nitems(vfot))) != n_verts ($n_verts)"

            vtk["FOT_ShellAvg", VTKPointData()] = _pack_fot6_matrix(vfot.shell_avg)

            if include_per_layer_arrays
                for l in 1:nlayers(vfot)
                    layer_vec = @view vfot.layers[l, :]
                    vtk[@sprintf("FOT_Layer_%02d", l), VTKPointData()] = _pack_fot6_matrix(layer_vec)
                end
            end

            if include_packed_layered
                vtk["FOT_Layered", VTKPointData()] = _pack_layered_fot6_matrix(vfot)
            end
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

function _mask_to_bool_vector(mask_or_indices, n_tris::Int)::Vector{Bool}
    out = falses(n_tris)
    if mask_or_indices isa AbstractVector{Bool}
        len = min(length(mask_or_indices), n_tris)
        @inbounds for i in 1:len
            out[i] = mask_or_indices[i]
        end
    elseif mask_or_indices isa AbstractVector{<:Integer}
        @inbounds for idx in mask_or_indices
            1 <= idx <= n_tris && (out[idx] = true)
        end
    end
    return out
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

"""
    export_surface_moldflow(
        filepath::AbstractString,
        src;
        mirror_half_thickness::Bool = true,
        moldflow_voigt_order::Bool = true,
        include_shell_avg::Bool = true,
        fot_location::Symbol = :elemental,
    ) -> Tuple{String, String}

Exports surface mesh geometry, part thickness, and valve gate locations to an Autodesk
Moldflow ASCII `.udm` file, and exports fill time, flow direction, defect masks, and
through-thickness Fiber Orientation Tensors (FOT) to a companion Moldflow results `.xml`
file.

Returns `(udm_path, xml_path)`.
"""
function export_surface_moldflow(
    filepath::AbstractString,
    src;
    mirror_half_thickness::Bool = true,
    moldflow_voigt_order::Bool = true,
    include_shell_avg::Bool = true,
    fot_location::Symbol = :elemental,
)::Tuple{String, String}
    fot_location in (:elemental, :nodal) ||
        throw(ArgumentError("fot_location must be :elemental or :nodal, got :$fot_location"))

    md    = _read_field(src.meshdata)
    verts = GeometryBasics.coordinates(md.mesh)
    faces = GeometryBasics.faces(md.mesh)

    n_verts = length(verts)
    n_tris  = length(faces)

    ext = lowercase(splitext(filepath)[2])
    base_path = (ext == ".udm" || ext == ".xml") ? splitext(filepath)[1] : String(filepath)
    udm_path  = base_path * ".udm"
    xml_path  = base_path * ".xml"
    study_name = basename(base_path)

    st = _has_field(src, :stats) ? _read_field(src.stats) : nothing
    has_tri_thickness = st !== nothing && hasproperty(st, :thickness) && length(st.thickness) == n_tris

    # -------------------------------------------------------------------------
    # 1. Write Moldflow ASCII .udm (Nodes, Triangles, Thickness, Valve Gates)
    # -------------------------------------------------------------------------
    open(udm_path, "w") do io
        println(io, "VERSION 2.0")
        println(io, "UNITS MM")
        println(io)

        # Nodes (1-based IDs)
        println(io, "BEGIN NODE")
        @inbounds for (i, p) in enumerate(verts)
            @printf(io, "  %d  %.6e  %.6e  %.6e\n", i, Float32(p[1]), Float32(p[2]), Float32(p[3]))
        end
        println(io, "END NODE")
        println(io)

        # Triangles (ElemID, PropertyID, N1, N2, N3)
        # If per-triangle thickness is available, assign PropertyID = ElemID; otherwise PropertyID = 1
        println(io, "BEGIN TRIANGLE")
        @inbounds for (i, f) in enumerate(faces)
            prop_id = has_tri_thickness ? i : 1
            n1 = Int(GeometryBasics.value(f[1]))
            n2 = Int(GeometryBasics.value(f[2]))
            n3 = Int(GeometryBasics.value(f[3]))
            @printf(io, "  %d  %d  %d  %d  %d\n", i, prop_id, n1, n2, n3)
        end
        println(io, "END TRIANGLE")
        println(io)

        # Part Thickness Properties
        println(io, "BEGIN PROPERTY")
        if has_tri_thickness
            @inbounds for i in 1:n_tris
                h_val = max(Float32(st.thickness[i]), 1f-4)
                @printf(io, "  %d  PART_SURFACE  %.6e\n", i, h_val)
            end
        else
            println(io, "  1  PART_SURFACE  2.000000e+00")
        end
        println(io, "END PROPERTY")
        println(io)

        # Valve Gates / Injection Locations snapped to nearest mesh vertex
        gates = if _has_field(src, :solver_gates)
            _read_field(src.solver_gates)
        elseif _has_field(src, :gates)
            _read_field(src.gates)
        else
            nothing
        end

        if gates !== nothing && !isempty(gates) && n_verts > 0
            println(io, "BEGIN INJECTION_LOCATION")
            for (g_idx, g) in enumerate(gates)
                gp = g.position
                best_v = 1
                best_d2 = Inf32
                @inbounds for v in 1:n_verts
                    vp = verts[v]
                    dx = Float32(vp[1]) - Float32(gp[1])
                    dy = Float32(vp[2]) - Float32(gp[2])
                    dz = Float32(vp[3]) - Float32(gp[3])
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 < best_d2
                        best_d2 = d2
                        best_v = v
                    end
                end
                t_open = hasproperty(g, :open_time) ? Float32(g.open_time) : 0.0f0
                @printf(io, "  %d  %d  VALVE_GATE  %.6e\n", g_idx, best_v, t_open)
            end
            println(io, "END INJECTION_LOCATION")
            println(io)
        end
    end

    # -------------------------------------------------------------------------
    # 2. Write Moldflow Results .xml (Fill Time, Thickness, Defects, Layered FOT)
    # -------------------------------------------------------------------------
    open(xml_path, "w") do io
        println(io, "<?xml version=\"1.0\" encoding=\"utf-8\"?>")
        println(io, "<MoldflowResults version=\"1.0\">")
        println(io, "  <Header>")
        println(io, "    <StudyName>$(_xml_escape(study_name))</StudyName>")
        println(io, "    <MeshFile>$(_xml_escape(basename(udm_path)))</MeshFile>")
        println(io, "    <AnalysisType>Fill</AnalysisType>")
        println(io, "    <LengthUnits>mm</LengthUnits>")
        if _has_field(src, :polymer)
            println(io, "    <Polymer>$(_xml_escape(String(_read_field(src.polymer))))</Polymer>")
        end
        if _has_field(src, :fiber)
            println(io, "    <Fiber>$(_xml_escape(String(_read_field(src.fiber))))</Fiber>")
        end
        if _has_field(src, :fiber_wt_fraction)
            @printf(io, "    <FiberWtFraction>%.6f</FiberWtFraction>\n", Float32(_read_field(src.fiber_wt_fraction)))
        end
        println(io, "  </Header>")

        # 2a. Nodal Fill Time (Dataset 1610)
        if _has_field(src, :fill_time)
            ft = _read_field(src.fill_time)
            if length(ft) == n_verts
                max_ft = maximum(x -> isfinite(x) ? Float32(x) : 0.0f0, ft; init = 0.0f0)
                println(io, "  <Dataset id=\"1610\" name=\"Fill time\" type=\"Nodal\" components=\"1\" units=\"s\">")
                @printf(io, "    <IndependentVariable name=\"Time\" units=\"s\" value=\"%.6e\"/>\n", max_ft)
                println(io, "    <Data>")
                @inbounds for i in 1:n_verts
                    val = isfinite(ft[i]) ? Float32(ft[i]) : 0.0f0
                    @printf(io, "      <Item id=\"%d\">%.6e</Item>\n", i, val)
                end
                println(io, "    </Data>")
                println(io, "  </Dataset>")
            end
        end

        # 2b. Elemental Fields from stats (Fill Time, Thickness, Flow Direction, Weld Lines, Air Traps)
        if st !== nothing
            if hasproperty(st, :fill_time) && length(st.fill_time) == n_tris
                max_ft = maximum(x -> isfinite(x) ? Float32(x) : 0.0f0, st.fill_time; init = 0.0f0)
                println(io, "  <Dataset id=\"1611\" name=\"Fill time (elemental)\" type=\"Elemental\" components=\"1\" units=\"s\">")
                @printf(io, "    <IndependentVariable name=\"Time\" units=\"s\" value=\"%.6e\"/>\n", max_ft)
                println(io, "    <Data>")
                @inbounds for i in 1:n_tris
                    val = isfinite(st.fill_time[i]) ? Float32(st.fill_time[i]) : 0.0f0
                    @printf(io, "      <Item id=\"%d\">%.6e</Item>\n", i, val)
                end
                println(io, "    </Data>")
                println(io, "  </Dataset>")
            end

            if has_tri_thickness
                println(io, "  <Dataset id=\"1600\" name=\"Part thickness\" type=\"Elemental\" components=\"1\" units=\"mm\">")
                println(io, "    <Data>")
                @inbounds for i in 1:n_tris
                    @printf(io, "      <Item id=\"%d\">%.6e</Item>\n", i, Float32(st.thickness[i]))
                end
                println(io, "    </Data>")
                println(io, "  </Dataset>")
            end

            if hasproperty(st, :flow_dir) && length(st.flow_dir) == n_tris
                println(io, "  <Dataset id=\"1620\" name=\"Flow direction\" type=\"Elemental\" components=\"3\" units=\"\">")
                println(io, "    <Data>")
                @inbounds for i in 1:n_tris
                    v = st.flow_dir[i]
                    @printf(io, "      <Item id=\"%d\">%.6e %.6e %.6e</Item>\n", i, Float32(v[1]), Float32(v[2]), Float32(v[3]))
                end
                println(io, "    </Data>")
                println(io, "  </Dataset>")
            end

            if hasproperty(st, :masks)
                if hasproperty(st.masks, :weld_lines)
                    weld_bool = _mask_to_bool_vector(st.masks.weld_lines, n_tris)
                    println(io, "  <Dataset id=\"1650\" name=\"Weld lines\" type=\"Elemental\" components=\"1\" units=\"\">")
                    println(io, "    <Data>")
                    @inbounds for i in 1:n_tris
                        println(io, "      <Item id=\"$i\">$(weld_bool[i] ? 1 : 0)</Item>")
                    end
                    println(io, "    </Data>")
                    println(io, "  </Dataset>")
                end

                if hasproperty(st.masks, :air_traps)
                    trap_bool = _mask_to_bool_vector(st.masks.air_traps, n_tris)
                    println(io, "  <Dataset id=\"1660\" name=\"Air traps\" type=\"Elemental\" components=\"1\" units=\"\">")
                    println(io, "    <Data>")
                    @inbounds for i in 1:n_tris
                        println(io, "      <Item id=\"$i\">$(trap_bool[i] ? 1 : 0)</Item>")
                    end
                    println(io, "    </Data>")
                    println(io, "  </Dataset>")
                end
            end
        end

        # 2c. Fiber Orientation Tensor Datasets (Shell-Averaged + Layered)
        use_elemental_fot = (fot_location == :elemental && _has_field(src, :tri_fot)) || !_has_field(src, :vertex_fot)
        fot_field_sym = use_elemental_fot ? :tri_fot : :vertex_fot
        fot_type_str  = use_elemental_fot ? "Elemental" : "Nodal"
        expected_n    = use_elemental_fot ? n_tris : n_verts

        if _has_field(src, fot_field_sym)
            lfot = _read_field(getproperty(src, fot_field_sym))
            @assert nitems(lfot) == expected_n "$(fot_field_sym) item count ($(nitems(lfot))) != $expected_n"

            if include_shell_avg
                println(io, "  <Dataset id=\"4000\" name=\"Fiber orientation tensor (shell average)\" type=\"$fot_type_str\" components=\"6\" units=\"\">")
                println(io, "    <Data>")
                @inbounds for i in 1:expected_n
                    println(io, "      <Item id=\"$i\">$(_format_fot6_line(lfot.shell_avg[i], moldflow_voigt_order))</Item>")
                end
                println(io, "    </Data>")
                println(io, "  </Dataset>")
            end

            xi_coords, layer_map = _full_thickness_layers(lfot, mirror_half_thickness)
            n_out_layers = length(layer_map)

            println(io, "  <Dataset id=\"4010\" name=\"Fiber orientation tensor\" type=\"$fot_type_str\" components=\"6\" layers=\"$n_out_layers\" units=\"\">")
            println(io, "    <LayerInfo>")
            for l in 1:n_out_layers
                @printf(io, "      <Layer index=\"%d\" normalizedThickness=\"%.6f\"/>\n", l, xi_coords[l])
            end
            println(io, "    </LayerInfo>")
            println(io, "    <Data>")
            @inbounds for i in 1:expected_n
                println(io, "      <Item id=\"$i\">")
                for l in 1:n_out_layers
                    a = lfot[layer_map[l], i]
                    println(io, "        <Layer index=\"$l\">$(_format_fot6_line(a, moldflow_voigt_order))</Layer>")
                end
                println(io, "      </Item>")
            end
            println(io, "    </Data>")
            println(io, "  </Dataset>")
        end

        println(io, "</MoldflowResults>")
    end

    return (udm_path, xml_path)
end