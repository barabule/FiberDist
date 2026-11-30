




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
function export_surface_to_csv(filepath::AbstractString,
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
                    P = C - zeta[j] * N * thickness[idx]
                    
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