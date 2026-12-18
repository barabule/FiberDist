


"""
    load_step_mesh_as_surface(filepath::AbstractString;
            target_element_size = 2.0,
            min_curvature_size = 1.0,
            min_circle_points = 15,
            )

Loads the BREP geometry at the filepath into gmsh and meshes it with given parameters.
"""
function load_step_mesh_as_surface(filepath::AbstractString;
            target_element_size = 2.0,
            min_curvature_size = 1.0,
            min_circle_points = 15,
            )

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.importShapes(filepath)
    gmsh.model.occ.synchronize()
    
    # --- CONTROL MESH SIZE HERE ---
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", target_element_size)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", min_curvature_size)
    gmsh.option.setNumber("Mesh.MinimumCirclePoints", min_circle_points)

    # Generate 2D surface mesh
    gmsh.model.mesh.generate(2)
    
    node_tags, coord_coords, _ = gmsh.model.mesh.getNodes()
    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(2)
    
    gmsh.finalize()
    
    pointmatrix = reshape(coord_coords, 3, :)
    # Extract triangles (element type 2 in Gmsh)
    tri_node_tags = elem_node_tags[findfirst(elem_types .== 2)]
    trimatrix = reshape(tri_node_tags, 3, :)

    nodes = [Point3f(pointmatrix[1, i], pointmatrix[2, i], pointmatrix[3, i]) for i in axes(pointmatrix, 2)]
    
    tag_to_idx = Dict{eltype(node_tags), UInt32}(
        tag => UInt32(i) for (i, tag) in enumerate(node_tags)
    )
    elements = map(1:size(trimatrix, 2)) do i
        GeometryBasics.TriangleFace{UInt32}(
            tag_to_idx[trimatrix[1, i]],
            tag_to_idx[trimatrix[2, i]],
            tag_to_idx[trimatrix[3, i]]
        )
    end
    
    return (;nodes,
            elements) |> build_scene_bvh
end


"""
    estimate_cad_mesh_sizes(
        filepath::AbstractString;
        diag_divisor::Real = 100.0,
        curv_ratio::Real = 0.35,
    ) -> NamedTuple

Imports the CAD B-Rep via Gmsh OpenCASCADE without generating a mesh, computes the
3D bounding-box diagonal, exact solid volume (`cad_volume`), bounding-box occupancy
(`cad_volume / bbox_volume`), and clean rounded sizing parameters
(`target_element_size = diag / diag_divisor`, `min_curvature_size = curv_ratio * target_element_size`).
"""
function estimate_cad_mesh_sizes(
    filepath::AbstractString;
    diag_divisor::Real = 100.0,
    curv_ratio::Real = 0.35,
)
    was_initialized = gmsh.isInitialized() == 1
    was_initialized || gmsh.initialize()
    try
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("cad_bbox_probe")
        gmsh.model.occ.importShapes(String(filepath))
        gmsh.model.occ.synchronize()

        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
        diag = hypot(xmax - xmin, ymax - ymin, zmax - zmin)
        bounds = (; xmin, xmax, ymin, ymax, zmin, zmax)

        # Sum exact B-Rep volume across all 3D solid entities (returns 0.0 for surface-only CAD)
        vol_entities = gmsh.model.getEntities(3)
        cad_volume = 0.0
        for (dim, tag) in vol_entities
            v = gmsh.model.occ.getMass(dim, tag)
            if isfinite(v) && v > 0.0
                cad_volume += v
            end
        end

        bbox_volume = (xmax - xmin) * (ymax - ymin) * (zmax - zmin)
        occupancy = (isfinite(bbox_volume) && bbox_volume > 0.0) ? (cad_volume / bbox_volume) : 0.0

        if isfinite(diag) && diag > 0.0
            elem_sz = round(diag / Float64(diag_divisor); sigdigits = 2)
            min_sz  = round(Float64(curv_ratio) * elem_sz; sigdigits = 2)
            return (
                target_element_size = elem_sz,
                min_curvature_size  = min_sz,
                bbox_diag           = diag,
                bounds              = bounds,
                cad_volume          = cad_volume,
                occupancy           = occupancy,
            )
        else
            return (
                target_element_size = 1.0,
                min_curvature_size  = 1.0,
                bbox_diag           = 0.0,
                bounds              = bounds,
                cad_volume          = cad_volume,
                occupancy           = occupancy,
            )
        end
    finally
        try
            gmsh.model.remove()
        catch
        end
        was_initialized || gmsh.finalize()
    end
end


"""
    estimate_mesh_target_size(md::MeshData; diag_divisor::Real = 100.0) -> Float64

Computes a bounding-box-relative element size (`diag / diag_divisor`) for an existing
discrete surface `MeshData`.
"""
function estimate_mesh_target_size(md::MeshData; diag_divisor::Real = 100.0)::Float64
    verts = GeometryBasics.coordinates(md.mesh)
    isempty(verts) && return 1.0

    pmin = SVector{3, Float64}(Inf, Inf, Inf)
    pmax = SVector{3, Float64}(-Inf, -Inf, -Inf)
    @inbounds for v in verts
        p = SVector{3, Float64}(v[1], v[2], v[3])
        pmin = min.(pmin, p)
        pmax = max.(pmax, p)
    end
    diag = norm(pmax - pmin)
    return (isfinite(diag) && diag > 0.0) ? round(diag / Float64(diag_divisor); sigdigits = 2) : 1.0
end







# 2. Build Raycore BVH Acceleration Structure from Mesh
function build_scene_bvh(data)
    nodes, elements = data
   
    mesh = GeometryBasics.mesh(nodes, elements) #we don't need vertex normals
    # @info typeof(mesh)
    # @info supertype(typeof(mesh))

    # tlas = TLAS([mesh], (mi, ti) -> UInt32(mi))
    return MeshData(mesh)
end



"""
    MeshData(fn::AbstractString)

TBW
"""
function MeshData(fn::AbstractString)
    isfile(fn) || throw(ArgumentError("File does not exist: $fn"))

    raw_mesh = load(fn)
    if !(raw_mesh isa GeometryBasics.AbstractMesh)
        error("Loaded file is not a mesh file (got $(typeof(raw_mesh)))")
    end

    tri_faces = GeometryBasics.decompose(TriangleFace{UInt32}, raw_mesh)
    vertices  = GeometryBasics.coordinates(raw_mesh)

    bb = GeometryBasics.Rect3(vertices)
    diag = norm(bb.widths)
    weld_tol = max(1e-5, 1e-6 * Float64(diag))

    welded = weld_vertices(vertices, tri_faces; tol = weld_tol)
    oriented_faces = flip_normals_outward(welded.nodes, welded.elements)

    if !is_valid(welded.nodes, oriented_faces)
        half_edges = Dict{Tuple{Int, Int}, Int}()
        for f in oriented_faces, (u, v) in ((Int(f[1]), Int(f[2])), (Int(f[2]), Int(f[3])), (Int(f[3]), Int(f[1])))
            half_edges[(u, v)] = get(half_edges, (u, v), 0) + 1
        end
        n_open = count(((u, v), c) -> c == 1 && get(half_edges, (v, u), 0) == 0, half_edges)
        n_nonmanifold = count(((_, _), c) -> c > 1, half_edges)
        error("Mesh is not watertight (open boundary edges: $n_open, non-manifold/flipped edges: $n_nonmanifold).")
    end

    mesh = GeometryBasics.Mesh(welded.nodes, oriented_faces)
    return MeshData(mesh)
end






"""
    weld_vertices(pts::AbstractVector{PT}, tris::AbstractVector{<:TriangleFace};
                  tol::Real = 1f-5) where PT <: StaticVector{3, T} where T <: Real

Merges duplicate vertex positions within `tol` using 27-neighbor spatial hashing
and removes zero-area degenerate triangles collapsed by welding.
"""
function weld_vertices(
    pts::AbstractVector{PT},
    tris::AbstractVector{<:TriangleFace};
    tol::Real = 1f-5
) where PT <: StaticVector{3, T} where T <: Real
    unique_pts = PT[]
    remap = Vector{Int}(undef, length(pts))
    tol_f = Float64(tol)
    tol2  = tol_f * tol_f
    inv_tol = inv(tol_f)

    grid = Dict{NTuple{3, Int}, Vector{Int}}()
    sizehint!(grid, length(pts))

    @inbounds for (i, p) in enumerate(pts)
        px, py, pz = Float64(p[1]), Float64(p[2]), Float64(p[3])
        cx = floor(Int, px * inv_tol)
        cy = floor(Int, py * inv_tol)
        cz = floor(Int, pz * inv_tol)

        found_idx = 0
        for dz in -1:1, dy in -1:1, dx in -1:1
            bucket = get(grid, (cx + dx, cy + dy, cz + dz), nothing)
            bucket === nothing && continue
            for cand in bucket
                q = unique_pts[cand]
                ddx = px - Float64(q[1])
                ddy = py - Float64(q[2])
                ddz = pz - Float64(q[3])
                if (ddx * ddx + ddy * ddy + ddz * ddz) <= tol2
                    found_idx = cand
                    break
                end
            end
            found_idx != 0 && break
        end

        if found_idx == 0
            push!(unique_pts, p)
            found_idx = length(unique_pts)
            bucket = get!(Vector{Int}, grid, (cx, cy, cz))
            push!(bucket, found_idx)
        end
        remap[i] = found_idx
    end

    welded_tris = TriangleFace{UInt32}[]
    sizehint!(welded_tris, length(tris))
    @inbounds for f in tris
        v1 = UInt32(remap[f[1]])
        v2 = UInt32(remap[f[2]])
        v3 = UInt32(remap[f[3]])
        if v1 != v2 && v2 != v3 && v3 != v1
            push!(welded_tris, TriangleFace{UInt32}(v1, v2, v3))
        end
    end

    return (; nodes = unique_pts, elements = welded_tris)
end


function signed_volume_6(
    pts::AbstractVector{<:StaticVector{3}},
    tris::AbstractVector{<:GeometryBasics.TriangleFace}
)::Float64
    isempty(tris) && return 0.0
    p0 = SVector{3, Float64}(pts[1])
    vol6 = 0.0
    @inbounds for f in tris
        p1 = SVector{3, Float64}(pts[f[1]]) - p0
        p2 = SVector{3, Float64}(pts[f[2]]) - p0
        p3 = SVector{3, Float64}(pts[f[3]]) - p0
        vol6 += dot(p1, cross(p2, p3))
    end
    return vol6
end

"""
    harmonize_winding(tris) -> Vector{TriangleFace{UInt32}}

Propagates consistent triangle orientation across shared manifold edges via BFS
so adjacent triangles always traverse shared edges in opposite directions.
"""
function harmonize_winding(tris::AbstractVector{<:GeometryBasics.TriangleFace})
    n = length(tris)
    out = [TriangleFace{UInt32}(UInt32(f[1]), UInt32(f[2]), UInt32(f[3])) for f in tris]
    n == 0 && return out

    # Map undirected edge (min, max) -> list of incident triangle indices
    edge_tris = Dict{Tuple{UInt32, UInt32}, Vector{Int}}()
    sizehint!(edge_tris, 3n ÷ 2)
    @inbounds for (ti, f) in enumerate(out)
        for (u, v) in ((f[1], f[2]), (f[2], f[3]), (f[3], f[1]))
            key = u < v ? (u, v) : (v, u)
            push!(get!(Vector{Int}, edge_tris, key), ti)
        end
    end

    visited = falses(n)
    queue = Int[]
    sizehint!(queue, n)

    @inbounds for seed in 1:n
        visited[seed] && continue
        visited[seed] = true
        push!(queue, seed)

        while !isempty(queue)
            t = popfirst!(queue)
            ft = out[t]
            for (u, v) in ((ft[1], ft[2]), (ft[2], ft[3]), (ft[3], ft[1]))
                key = u < v ? (u, v) : (v, u)
                inc = edge_tris[key]
                length(inc) == 2 || continue # only propagate across 2-manifold edges
                nb = inc[1] == t ? inc[2] : inc[1]
                visited[nb] && continue

                fnb = out[nb]
                # Neighbor must contain directed edge (v, u); if it has (u, v), flip it
                same_dir = (fnb[1] == u && fnb[2] == v) ||
                           (fnb[2] == u && fnb[3] == v) ||
                           (fnb[3] == u && fnb[1] == v)
                if same_dir
                    out[nb] = TriangleFace{UInt32}(fnb[1], fnb[3], fnb[2])
                end
                visited[nb] = true
                push!(queue, nb)
            end
        end
    end

    return out
end

function flip_normals_outward(
    pts::AbstractVector{<:StaticVector{3}},
    tris::AbstractVector{<:GeometryBasics.TriangleFace}
)
    consistent = harmonize_winding(tris)
    if signed_volume_6(pts, consistent) < 0.0
        return [TriangleFace{UInt32}(f[1], f[3], f[2]) for f in consistent]
    end
    return consistent
end

function is_valid(
    pts::AbstractVector{<:StaticVector{3}},
    tris::AbstractVector{<:GeometryBasics.TriangleFace}
)
    isempty(tris) && return false

    half_edges = Dict{Tuple{Int, Int}, Int}()
    sizehint!(half_edges, 3 * length(tris))

    @inbounds for f in tris
        v1, v2, v3 = convert(Int, f[1]), convert(Int, f[2]), convert(Int, f[3])
        (v1 == v2 || v2 == v3 || v3 == v1) && return false

        for (u, v) in ((v1, v2), (v2, v3), (v3, v1))
            half_edges[(u, v)] = get(half_edges, (u, v), 0) + 1
        end
    end

    for ((u, v), count) in half_edges
        count != 1 && return false
        get(half_edges, (v, u), 0) != 1 && return false
    end

    return signed_volume_6(pts, tris) > 0.0
end

function is_valid(mesh::GeometryBasics.AbstractMesh)
    pts  = GeometryBasics.coordinates(mesh)
    tris = GeometryBasics.decompose(TriangleFace{Int}, mesh)
    return is_valid(pts, tris)
end




function MeshAdjacency(mesh::GeometryBasics.AbstractMesh)
    tris = mesh.faces
    n_tris = length(tris)

    edges = Vector{Tuple{Int32, Int32, Int32}}(undef, 3 * n_tris)
    @inbounds for idx in 1:n_tris
        v1, v2, v3 = tris[idx]
        t = Int32(idx)
        edges[3idx - 2] = (min(v1, v2), max(v1, v2), t)
        edges[3idx - 1] = (min(v2, v3), max(v2, v3), t)
        edges[3idx]     = (min(v3, v1), max(v3, v1), t)
    end

    sort!(edges)

    counts = zeros(Int32, n_tris)
    @inbounds for e in 1:(length(edges) - 1)
        if edges[e][1] == edges[e + 1][1] && edges[e][2] == edges[e + 1][2]
            counts[edges[e][3]]     += Int32(1)
            counts[edges[e + 1][3]] += Int32(1)
        end
    end

    offsets = Vector{Int32}(undef, n_tris + 1)
    offsets[1] = Int32(1)
    @inbounds for i in 1:n_tris
        offsets[i + 1] = offsets[i] + counts[i]
    end

    neighbors = Vector{Int32}(undef, offsets[end] - 1)
    cursor = copy(offsets)

    @inbounds for e in 1:(length(edges) - 1)
        if edges[e][1] == edges[e + 1][1] && edges[e][2] == edges[e + 1][2]
            t1, t2 = edges[e][3], edges[e + 1][3]
            neighbors[cursor[t1]] = t2; cursor[t1] += Int32(1)
            neighbors[cursor[t2]] = t1; cursor[t2] += Int32(1)
        end
    end

    return MeshAdjacency(offsets, neighbors)
end

@inline tri_neighbors(adj::MeshAdjacency, idx::Int) =
    @view adj.neighbors[adj.offsets[idx]:(adj.offsets[idx + 1] - 1)]



function remesh_surface_gmsh(
    mesh::GeometryBasics.Mesh;
    target_size::Real,
    feature_angle_deg::Real = 40.0,
    curve_angle_deg::Real = 180.0,
    algorithm::Int = 5, # 5 = Delaunay, 1 = MeshAdapt (both avoid Frontal-Delaunay stalls on discrete patches)
)
    # Initialize once per Julia session; never call gmsh.finalize() mid-session
    if gmsh.isInitialized() == 0
        gmsh.initialize()
    end

    # Use a unique model name so stale models never collide
    model_name = "discrete_remesh_" * string(time_ns())
    gmsh.model.add(model_name)

    try
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)

        verts = GeometryBasics.coordinates(mesh)
        faces = GeometryBasics.faces(mesh)

        n_verts = length(verts)
        n_faces = length(faces)

        node_tags = collect(Csize_t, 1:n_verts)
        coords = Vector{Cdouble}(undef, 3 * n_verts)
        @inbounds for i in 1:n_verts
            p = verts[i]
            coords[3i - 2] = Cdouble(p[1])
            coords[3i - 1] = Cdouble(p[2])
            coords[3i]     = Cdouble(p[3])
        end

        tri_tags = collect(Csize_t, 1:n_faces)
        tri_conn = Vector{Csize_t}(undef, 3 * n_faces)
        @inbounds for i in 1:n_faces
            f = faces[i]
            tri_conn[3i - 2] = Csize_t(GeometryBasics.value(f[1]))
            tri_conn[3i - 1] = Csize_t(GeometryBasics.value(f[2]))
            tri_conn[3i]     = Csize_t(GeometryBasics.value(f[3]))
        end

        surf_tag = gmsh.model.addDiscreteEntity(2)
        gmsh.model.mesh.addNodes(2, surf_tag, node_tags, coords)
        gmsh.model.mesh.addElementsByType(surf_tag, 2, tri_tags, tri_conn)

        gmsh.model.mesh.removeDuplicateNodes()

        # Give coarse flat faces at least 1 interior/midpoint subdivision before
        # harmonic parametrization so single-triangle faces don't degenerate
        if n_faces < 32
            gmsh.model.mesh.refine()
        end

        gmsh.model.mesh.classifySurfaces(
            deg2rad(feature_angle_deg),
            true,
            true,
            deg2rad(curve_angle_deg),
        )
        gmsh.model.mesh.createGeometry()

        h = Cdouble(target_size)
        gmsh.option.setNumber("Mesh.Algorithm", algorithm)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)

        gmsh.model.mesh.generate(2)

        out_tags, out_coords, _ = gmsh.model.mesh.getNodes()
        tag_to_idx = Dict{Csize_t, Int}(tag => i for (i, tag) in enumerate(out_tags))

        new_verts = Vector{Point3f}(undef, length(out_tags))
        @inbounds for i in eachindex(out_tags)
            new_verts[i] = Point3f(
                Float32(out_coords[3i - 2]),
                Float32(out_coords[3i - 1]),
                Float32(out_coords[3i]),
            )
        end

        new_faces = GeometryBasics.TriangleFace{Int}[]
        for (_, stag) in gmsh.model.getEntities(2)
            _, elem_nodes = gmsh.model.mesh.getElementsByType(2, stag)
            n_el = length(elem_nodes) ÷ 3
            sizehint!(new_faces, length(new_faces) + n_el)
            @inbounds for e in 1:n_el
                v1 = tag_to_idx[elem_nodes[3e - 2]]
                v2 = tag_to_idx[elem_nodes[3e - 1]]
                v3 = tag_to_idx[elem_nodes[3e]]
                push!(new_faces, GeometryBasics.TriangleFace{Int}(v1, v2, v3))
            end
        end

        return GeometryBasics.mesh(new_verts, new_faces)
    finally
        gmsh.model.remove()
    end
end