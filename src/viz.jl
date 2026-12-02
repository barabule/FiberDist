
"""
    AngleWeightInterpolator(mesh::AbstractMesh, ::Type{T}=Float64)

Precompute normalized tip-angle weights for a `GeometryBasics` triangle mesh.
"""
function AngleWeightInterpolator(mesh::AbstractMesh, ::Type{T}=Float64) where {T<:AbstractFloat}
    positions = mesh.position 
    tri_faces = mesh.faces      
    
    n_verts = length(positions)
    n_faces = length(tri_faces)
    
    # Pre-allocate COO triplets (3 vertices per triangle)
    I = Vector{Int}(undef, 3 * n_faces)
    J = Vector{Int}(undef, 3 * n_faces)
    V = Vector{T}(undef, 3 * n_faces)
    
    vertex_weight_sums = zeros(T, n_verts)
    
    idx = 1
    for (f_idx, f) in enumerate(tri_faces)
        
        v1, v2, v3 = f
        
        p1, p2, p3 = positions[v1], positions[v2], positions[v3]
        
        # Unit edge vectors
        e12 = normalize(p2 - p1)
        e13 = normalize(p3 - p1)
        e23 = normalize(p3 - p2)
        
        # Interior tip angles
        a1 = acos(clamp(dot(e12, e13), -one(T), one(T)))
        a2 = acos(clamp(dot(-e12, e23), -one(T), one(T)))
        a3 = T(π) - a1 - a2
        
        # Accumulate total angle around each vertex for normalization
        vertex_weight_sums[v1] += a1
        vertex_weight_sums[v2] += a2
        vertex_weight_sums[v3] += a3
        
        # Store unnormalized triplets
        I[idx] = v1; J[idx] = f_idx; V[idx] = a1
        I[idx+1] = v2; J[idx+1] = f_idx; V[idx+1] = a2
        I[idx+2] = v3; J[idx+2] = f_idx; V[idx+2] = a3
        idx += 3
    end
    
    # Normalize weights so each row sums to 1
    @inbounds for k in eachindex(V)
        V[k] /= vertex_weight_sums[I[k]]
    end
    
    W = sparse(I, J, V, n_verts, n_faces)
    return AngleWeightInterpolator{T}(W)
end

function AngleWeightInterpolator(meshdata::MeshData, FT::Type{T}=Float64) where {T<:AbstractFloat}
    return AngleWeightInterpolator(meshdata.mesh, FT)
end


"""
    extrapolate_to_vertices!(out::AbstractVector, interp::AngleWeightInterpolator, face_data::AbstractVector)

In-place extrapolation of `face_data` into the pre-allocated vertex buffer `out`.
Works for scalars, `Vec`, `Point`, `SVector`, `SMatrix`, etc.
"""
function extrapolate_to_vertices!(out::AbstractVector, interp::AngleWeightInterpolator, face_data::AbstractVector)
    ET = eltype(face_data)
    @assert applicable(zero, ET) "Unsupported element type $ET: `zero($ET)` must be defined (use scalars, SVector, SMatrix, Vec, or Point rather than dynamically sized Vector/Matrix)."
    @assert length(out) == size(interp.W, 1) "Output buffer length must match vertex count."
    @assert length(face_data) == size(interp.W, 2) "Input data length must match face count."

    fill!(out, zero(eltype(out)))
    mul!(out, interp.W, face_data)
    return out
end

"""
    extrapolate_to_vertices(interp::AngleWeightInterpolator, face_data::AbstractVector)

Allocating convenience method that creates an output buffer matching `eltype(face_data)`.
"""
function extrapolate_to_vertices(interp::AngleWeightInterpolator, face_data::AbstractVector)
    out = Vector{eltype(face_data)}(undef, size(interp.W, 1))
    return extrapolate_to_vertices!(out, interp, face_data)
end

# Functor syntax so you can call `interp(face_data)` or `interp(out, face_data)` directly
(interp::AngleWeightInterpolator)(face_data::AbstractVector) = extrapolate_to_vertices(interp, face_data)
(interp::AngleWeightInterpolator)(out::AbstractVector, face_data::AbstractVector) = extrapolate_to_vertices!(out, interp, face_data)


"""
    align_flow_segments!(pts::Vector{Point3f}, st, dx::Float32; n_iters::Int = 2)

In-place post-processing filter for `flow_segments` (`[p1_start, p1_end, p2_start, p2_end, ...]`).
Smooths tangent directions and laterally aligns upstream/downstream dashes onto coherent curves
while keeping points offset along surface normals without BVH raycasts.
"""
function align_flow_segments!(pts::Vector{Point3f}, st, dx::Float32; n_iters::Int = 2)
    n_iters <=0 && return nothing 
    n_segs = length(pts) ÷ 2
    n_segs == 0 && return pts

    centroids = st.centroids
    normals   = st.normals
    flow_dirs = st.flow_dir

    active_tris = Vector{Int}(undef, n_segs)
    k = 0
    @inbounds for i in eachindex(centroids)
        if sum(abs2, flow_dirs[i]) > 1f-6
            k += 1
            k <= n_segs && (active_tris[k] = i)
        end
    end
    k == n_segs || return pts

    cell_size = 1.6f0 * dx
    inv_cell  = 1.0f0 / cell_size
    search_r2 = (1.6f0 * dx)^2

    grid = Dict{NTuple{3, Int}, Vector{Int}}()
    sizehint!(grid, n_segs)

    mids = Vector{Point3f}(undef, n_segs)
    dirs = Vector{Vec3f}(undef, n_segs)
    half_lens = Vector{Float32}(undef, n_segs)

    @inbounds for s in 1:n_segs
        p0 = pts[2s - 1]
        p1 = pts[2s]
        mid = 0.5f0 * (p0 + p1)
        seg = p1 - p0
        len = norm(seg)

        mids[s] = mid
        half_lens[s] = 0.5f0 * len
        dirs[s] = len > 1f-6 ? (seg / len) : Vec3f(1, 0, 0)

        ck = (floor(Int, mid[1] * inv_cell), floor(Int, mid[2] * inv_cell), floor(Int, mid[3] * inv_cell))
        bucket = get!(Vector{Int}, grid, ck)
        push!(bucket, s)
    end

    anchors = copy(mids)
    max_nudge = 0.48f0 * dx

    for _ in 1:n_iters
        new_mids = copy(mids)
        new_dirs = copy(dirs)

        @inbounds for s in 1:n_segs
            tri_i = active_tris[s]
            n = Vec3f(normals[tri_i])
            u = dirs[s]
            p = mids[s]

            t_perp_raw = cross(n, u)
            tp_len = norm(t_perp_raw)
            tp_len > 1f-5 || continue
            t_perp = t_perp_raw / tp_len

            ck = (floor(Int, p[1] * inv_cell), floor(Int, p[2] * inv_cell), floor(Int, p[3] * inv_cell))

            u_accum = 2.0f0 * u
            lat_shift_sum = 0.0f0
            w_lat_sum = 0.0f0

            for dz in -1:1, dy in -1:1, dx_i in -1:1
                bucket = get(grid, (ck[1] + dx_i, ck[2] + dy, ck[3] + dz), nothing)
                bucket === nothing && continue

                for nb in bucket
                    nb == s && continue
                    tri_nb = active_tris[nb]

                    dot(n, Vec3f(normals[tri_nb])) > 0.75f0 || continue

                    delta = mids[nb] - p
                    d2 = sum(abs2, delta)
                    (1f-8 < d2 <= search_r2) || continue

                    u_nb = dirs[nb]
                    cos_u = dot(u, u_nb)
                    cos_u > 0.5f0 || continue

                    d = sqrt(d2)
                    w_dist = 1.0f0 - d / (1.6f0 * dx)

                    u_accum += w_dist * u_nb

                    along = abs(dot(delta, u)) / d
                    w_align = w_dist * (along^2)
                    if w_align > 1f-4
                        lat_offset = dot(delta, t_perp)
                        lat_shift_sum += w_align * lat_offset
                        w_lat_sum += w_align
                    end
                end
            end

            u_tan = u_accum - dot(u_accum, n) * n
            ut_len = norm(u_tan)
            u_smooth = ut_len > 1f-5 ? (u_tan / ut_len) : u
            new_dirs[s] = u_smooth

            if w_lat_sum > 1f-4
                p_candidate = p + (lat_shift_sum / w_lat_sum) * t_perp
                total_offset = p_candidate - anchors[s]
                tan_offset = total_offset - dot(total_offset, n) * n
                off_len = norm(tan_offset)
                if off_len > max_nudge
                    tan_offset *= (max_nudge / off_len)
                end
                new_mids[s] = anchors[s] + tan_offset
            end
        end

        mids .= new_mids
        dirs .= new_dirs
    end

    @inbounds for s in 1:n_segs
        step_vec = half_lens[s] * dirs[s]
        pts[2s - 1] = mids[s] - step_vec
        pts[2s]     = mids[s] + step_vec
    end

    return nothing
end

"""
    compute_flow_line_len(md::MeshData)

Compute the average max edge length of the triangles in md.mesh
"""
function compute_flow_line_len(md::MeshData)
    pts, tris = md.mesh.position, md.mesh.faces
    isempty(tris) && return 1.0

    len = 0.0
    for tri in tris
        i1, i2, i3 = tri
        e12 = pts[i1] - pts[i2]
        e13 = pts[i1] - pts[i3]
        e23 = pts[i2] - pts[i3]
        lmax = max(dot(e12, e12), max(dot(e13, e13), dot(e23, e23)))
        len += sqrt(lmax)
    end
    return len / length(tris)
end

function first_triangle_centroid(md::MeshData)
    verts = md.mesh.position
    faces = md.mesh.faces
    isempty(faces) && return Point3f(0, 0, 0)
    f1 = first(faces)
    return Point3f((verts[f1[1]] + verts[f1[2]] + verts[f1[3]]) / 3.0f0)
end


"""
    build_surface_streamlines(
                md::MeshData,
                st,
                itp,
                dx::Float32;
                sep_dist::Float32 = 2.2f0 * dx,
                step_size::Float32 = 0.45f0 * dx,
                max_steps_per_dir::Int = 160,
                smooth_iters::Int = 3,
            )::Vector{Point3f}

Traces evenly-spaced, non-overlapping surface streamlines across `md.mesh` using
`md.adj` (CSR triangle adjacency) and a vertex-smoothed tangent flow field.
Returns interleaved segment endpoints `[p0, p1, p2, p3, ...]` for `linesegments!`.
"""
function build_surface_streamlines(
                md::MeshData,
                st,
                itp,
                dx::Float32;
                sep_dist::Float32 = 2.2f0 * dx,
                step_size::Float32 = 0.45f0 * dx,
                max_steps_per_dir::Int = 160,
                smooth_iters::Int = 3,
            )::Vector{Point3f}
    pts = Point3f[]
    m = md.mesh
    coords = GeometryBasics.coordinates(m)
    faces  = GeometryBasics.faces(m)
    n_verts = length(coords)
    n_tris  = length(faces)
    (n_verts == 0 || n_tris == 0 || length(st.flow_dir) != n_tris) && return pts
    size(itp.W, 1) == n_verts && size(itp.W, 2) == n_tris || return pts

    # 1. Compute unit vertex normals and interpolate `flow_dir` onto vertices
    v_norm = zeros(Vec3f, n_verts)
    @inbounds for i in 1:n_tris
        f = faces[i]
        i1, i2, i3 = f
        p1, p2, p3 = Vec3f(coords[i1]), Vec3f(coords[i2]), Vec3f(coords[i3])
        fn = cross(p2 - p1, p3 - p1)
        v_norm[i1] += fn
        v_norm[i2] += fn
        v_norm[i3] += fn
    end
    @inbounds for v in 1:n_verts
        nl = norm(v_norm[v])
        v_norm[v] = nl > 1f-6 ? (v_norm[v] / nl) : Vec3f(0, 0, 1)
    end

    fx = itp(zeros(Float32, n_verts), Float32[u[1] for u in st.flow_dir])
    fy = itp(zeros(Float32, n_verts), Float32[u[2] for u in st.flow_dir])
    fz = itp(zeros(Float32, n_verts), Float32[u[3] for u in st.flow_dir])

    v_dir = Vector{Vec3f}(undef, n_verts)
    @inbounds for v in 1:n_verts
        n = v_norm[v]
        u = Vec3f(fx[v], fy[v], fz[v])
        u_tan = u - dot(u, n) * n
        ul = norm(u_tan)
        v_dir[v] = ul > 1f-5 ? (u_tan / ul) : Vec3f(0, 0, 0)
    end

    # Graph-smooth vertex tangent vectors to remove voxel-staircase jitter
    if smooth_iters > 0
        v_buf = similar(v_dir)
        for _ in 1:smooth_iters
            fill!(v_buf, Vec3f(0, 0, 0))
            @inbounds for i in 1:n_tris
                
                i1, i2, i3 = faces[i]
                u1, u2, u3 = v_dir[i1], v_dir[i2], v_dir[i3]
                v_buf[i1] += u2 + u3
                v_buf[i2] += u1 + u3
                v_buf[i3] += u1 + u2
            end
            @inbounds for v in 1:n_verts
                n = v_norm[v]
                u = 2.0f0 * v_dir[v] + v_buf[v]
                u_tan = u - dot(u, n) * n
                ul = norm(u_tan)
                v_dir[v] = ul > 1f-5 ? (u_tan / ul) : v_dir[v]
            end
        end
    end

    # 2. Spatial occupancy grid enforcing even `sep_dist` spacing
    inv_cell = 1.0f0 / sep_dist
    seed_r2  = (0.95f0 * sep_dist)^2
    stop_r2  = (0.55f0 * sep_dist)^2
    normal_offset = 0.08f0 * dx

    occ_grid = Dict{NTuple{3, Int}, Vector{Tuple{Point3f, Vec3f, Int}}}()
    sizehint!(occ_grid, n_tris ÷ 2)

    @inline function cell_key(p::Point3f)
        (floor(Int, p[1] * inv_cell), floor(Int, p[2] * inv_cell), floor(Int, p[3] * inv_cell))
    end

    @inline function is_too_close(p::Point3f, n::Vec3f, r2::Float32, ignore_line::Int)
        ck = cell_key(p)
        for dz in -1:1, dy in -1:1, dx_i in -1:1
            bucket = get(occ_grid, (ck[1] + dx_i, ck[2] + dy, ck[3] + dz), nothing)
            bucket === nothing && continue
            @inbounds for (q, nq, lid) in bucket
                lid == ignore_line && continue
                dot(n, nq) > 0.65f0 || continue
                sum(abs2, p - q) < r2 && return true
            end
        end
        return false
    end

    @inline function register_point!(p::Point3f, n::Vec3f, line_id::Int)
        ck = cell_key(p)
        bucket = get!(Vector{Tuple{Point3f, Vec3f, Int}}, occ_grid, ck)
        push!(bucket, (p, n, line_id))
    end

    offsets   = md.adj.offsets
    neighbors = md.adj.neighbors
    centroids = st.centroids
    normals   = st.normals
    weld_mask = _to_face_mask(st.masks.weld_lines, n_tris)
    air_mask  = _to_face_mask(st.masks.air_traps, n_tris)

    # Helper: find adjacent triangle across opposite edge (va, vb) using `md.adj`
    @inline function step_across_edge(tri_idx, va, vb)::Int
        @inbounds for ptr in offsets[tri_idx]:(offsets[tri_idx + 1] - Int32(1))
            nb = Int(neighbors[ptr])
            f_nb = faces[nb]
            n1, n2, n3 = f_nb
            has_a = (n1 == va) || (n2 == va) || (n3 == va)
            has_b = (n1 == vb) || (n2 == vb) || (n3 == vb)
            (has_a && has_b) && return nb
        end
        return 0
    end

    # Helper: Cartesian -> Barycentric coordinates in triangle `tri_idx`
    @inline function barycentric_coords(tri_idx::Int, p::Vec3f)::Vec3f
        f = faces[tri_idx]
        p1 = Vec3f(coords[f[1]])
        p2 = Vec3f(coords[f[2]])
        p3 = Vec3f(coords[f[3]])
        v0 = p2 - p1
        v1 = p3 - p1
        v2 = p - p1
        d00 = dot(v0, v0)
        d01 = dot(v0, v1)
        d11 = dot(v1, v1)
        d20 = dot(v2, v0)
        d21 = dot(v2, v1)
        denom = d00 * d11 - d01 * d01
        abs(denom) > 1f-12 || return Vec3f(1f0/3f0, 1f0/3f0, 1f0/3f0)
        v = (d11 * d20 - d01 * d21) / denom
        w = (d00 * d21 - d01 * d20) / denom
        u = 1.0f0 - v - w
        return Vec3f(u, v, w)
    end

    # Trace one streamline arm (+1.0f0 downstream or -1.0f0 upstream)
    function trace_arm!(arm_pts::Vector{Point3f}, start_tri::Int, start_p::Vec3f, sign_dir::Float32, line_id::Int)
        tri = start_tri
        p   = start_p
        n_cur = Vec3f(normals[tri])
        push!(arm_pts, Point3f(p + normal_offset * n_cur))

        for step in 1:max_steps_per_dir
            (weld_mask[tri] || air_mask[tri]) && break

            f = faces[tri]
            i1, i2, i3 = f
            p1, p2, p3 = Vec3f(coords[i1]), Vec3f(coords[i2]), Vec3f(coords[i3])
            n_cur = Vec3f(normals[tri])

            lam = barycentric_coords(tri, p)
            u_raw = lam[1] * v_dir[i1] + lam[2] * v_dir[i2] + lam[3] * v_dir[i3]
            u_tan = u_raw - dot(u_raw, n_cur) * n_cur
            ul = norm(u_tan)
            ul > 1f-4 || break
            dir = (sign_dir / ul) * u_tan

            # Advance up to `step_size`, crossing triangle edges if needed
            rem_dist = step_size
            crossed_ok = true
            sub_guard = 0

            while rem_dist > 1f-6 && sub_guard < 8
                sub_guard += 1
                f = faces[tri]
                i1, i2, i3 = f
                p1, p2, p3 = Vec3f(coords[i1]), Vec3f(coords[i2]), Vec3f(coords[i3])
                n_cur = Vec3f(normals[tri])

                dir_tan = dir - dot(dir, n_cur) * n_cur
                dl = norm(dir_tan)
                if dl <= 1f-5
                    crossed_ok = false
                    break
                end
                dir = dir_tan / dl

                p_next = p + rem_dist * dir
                lam_next = barycentric_coords(tri, p_next)

                # Check if `p_next` stays inside `tri`
                min_lam = min(lam_next[1], lam_next[2], lam_next[3])
                if min_lam >= -1f-4
                    # Project onto triangle plane to eliminate drift
                    p = p_next - dot(p_next - p1, n_cur) * n_cur
                    rem_dist = 0.0f0
                else
                    # Find first exited edge (most negative barycentric coordinate)
                    lam_cur = barycentric_coords(tri, p)
                    best_t = 1.0f0
                    exit_edge = 0
                    for e in 1:3
                        d_lam = lam_next[e] - lam_cur[e]
                        if d_lam < -1f-6
                            t_edge = clamp(-lam_cur[e] / d_lam, 0.0f0, 1.0f0)
                            if t_edge < best_t
                                best_t = t_edge
                                exit_edge = e
                            end
                        end
                    end

                    p_edge = p + best_t * rem_dist * dir
                    rem_dist *= (1.0f0 - best_t)

                    va, vb = if exit_edge == 1
                        (i2, i3)
                    elseif exit_edge == 2
                        (i3, i1)
                    else
                        (i1, i2)
                    end
                    # @info "tri, $tri", "va, $va", "vb $vb"
                    nb_tri = step_across_edge(tri, va, vb)
                    if nb_tri == 0
                        p = p_edge
                        crossed_ok = false
                        break
                    end
                    tri = nb_tri
                    p = p_edge
                end
            end

            n_cur = Vec3f(normals[tri])
            p_vis = Point3f(p + normal_offset * n_cur)

            # Stop if approaching another existing streamline (allow initial steps near seed)
            if step > 2 && is_too_close(p_vis, n_cur, stop_r2, line_id)
                break
            end

            push!(arm_pts, p_vis)
            register_point!(p_vis, n_cur, line_id)
            crossed_ok || break
        end
    end

    # 3. Order seed candidates from earliest fill time to latest so streamlines originate cleanly from gates
    seed_order = sortperm(st.fill_time)
    fwd_pts = Point3f[]
    bwd_pts = Point3f[]
    line_id = 0

    @inbounds for tri in seed_order
        sum(abs2, st.flow_dir[tri]) > 1f-6 || continue
        (weld_mask[tri] || air_mask[tri]) && continue

        n0 = Vec3f(normals[tri])
        c0 = Vec3f(centroids[tri])
        p0_vis = Point3f(c0 + normal_offset * n0)

        is_too_close(p0_vis, n0, seed_r2, 0) && continue

        line_id += 1
        register_point!(p0_vis, n0, line_id)

        empty!(fwd_pts)
        empty!(bwd_pts)
        trace_arm!(fwd_pts, tri, c0,  1.0f0, line_id)
        trace_arm!(bwd_pts, tri, c0, -1.0f0, line_id)

        # Emit backward arm (reversed) + forward arm as `linesegments!` pairs
        for k in length(bwd_pts):-1:2
            push!(pts, bwd_pts[k])
            push!(pts, bwd_pts[k - 1])
        end
        for k in 1:(length(fwd_pts) - 1)
            push!(pts, fwd_pts[k])
            push!(pts, fwd_pts[k + 1])
        end
    end

    return pts
end