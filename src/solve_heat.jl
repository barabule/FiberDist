# =============================================================================
# 2.5D Coupled Dual-Skin Heat Method Eikonal Solver (Geodesics in Heat)
# =============================================================================

struct _VertexTriCSR
    offsets::Vector{Int32}
    tris::Vector{Int32}
    opp1::Vector{Int32}
    opp2::Vector{Int32}
end

function _build_vertex_tri_csr(faces::AbstractVector, n_verts::Int)::_VertexTriCSR
    counts = zeros(Int32, n_verts)
    @inbounds for f in faces
        counts[f[1]] += Int32(1)
        counts[f[2]] += Int32(1)
        counts[f[3]] += Int32(1)
    end

    offsets = Vector{Int32}(undef, n_verts + 1)
    offsets[1] = Int32(1)
    @inbounds for v in 1:n_verts
        offsets[v + 1] = offsets[v] + counts[v]
    end

    n_inc = Int(offsets[end] - 1)
    tris = Vector{Int32}(undef, n_inc)
    opp1 = Vector{Int32}(undef, n_inc)
    opp2 = Vector{Int32}(undef, n_inc)
    cursor = copy(offsets)

    @inbounds for (ti, f) in enumerate(faces)
        v1 = Int32(convert(Int, f[1]))
        v2 = Int32(convert(Int, f[2]))
        v3 = Int32(convert(Int, f[3]))
        t32 = Int32(ti)

        p1 = cursor[v1]; tris[p1] = t32; opp1[p1] = v2; opp2[p1] = v3; cursor[v1] = p1 + Int32(1)
        p2 = cursor[v2]; tris[p2] = t32; opp1[p2] = v3; opp2[p2] = v1; cursor[v2] = p2 + Int32(1)
        p3 = cursor[v3]; tris[p3] = t32; opp1[p3] = v1; opp2[p3] = v2; cursor[v3] = p3 + Int32(1)
    end

    return _VertexTriCSR(offsets, tris, opp1, opp2)
end

function _build_vertex_partners(
    coords::AbstractVector,
    faces::AbstractVector,
    vcsr::_VertexTriCSR,
    sdata::SurfaceFlowData{T},
) where {T<:AbstractFloat}
    n_verts = length(coords)
    partner_v = zeros(Int32, n_verts)
    dt_gap    = zeros(Float32, n_verts)
    through   = (sdata.coupling_mode === :through_thickness)

    @inbounds for v in 1:n_verts
        pv = SVector{3, Float32}(coords[v])
        best_vp = Int32(0)
        best_d2 = Inf32
        best_h  = 0.0f0

        for k in vcsr.offsets[v]:(vcsr.offsets[v + 1] - 1)
            t = Int(vcsr.tris[k])
            pt = Int(sdata.partner_idx[t])
            pt > 0 || continue

            pf = faces[pt]
            for u in (
                Int32(convert(Int, pf[1])),
                Int32(convert(Int, pf[2])),
                Int32(convert(Int, pf[3])),
            )
                u == v && continue
                d2 = sum(abs2, SVector{3, Float32}(coords[u]) - pv)
                if d2 < best_d2
                    best_d2 = d2
                    best_vp = u
                    best_h  = Float32(sdata.thickness[t])
                end
            end
        end

        partner_v[v] = best_vp
        if best_vp > 0 && through
            h = max(best_h, 1.0f-3)
            dt_gap[v] = 1.0f0 / h
        end
    end

    return partner_v, dt_gap
end

struct HeatSolverCache{F1<:Factorization{Float64}, F2<:Factorization{Float64}}
    heat_factor::F1
    poisson_factor::F2
    mass::Vector{Float64}
    partner_v::Vector{Int32}
    dt_gap::Vector{Float32}
    vert_thickness::Vector{Float32}
    inv_F::Vector{Float64}
    tri_normals::Vector{SVector{3, Float64}}
end

function build_heat_cache(md::MeshData, sdata::SurfaceFlowData)::HeatSolverCache
    coords = GeometryBasics.coordinates(md.mesh)
    faces  = GeometryBasics.faces(md.mesh)
    n_verts = length(coords)
    n_tris  = length(faces)

    vcsr = _build_vertex_tri_csr(faces, n_verts)
    partner_v, dt_gap = _build_vertex_partners(coords, faces, vcsr, sdata)

    vert_thickness = zeros(Float32, n_verts)
    @inbounds for v in 1:n_verts
        k0, k1 = vcsr.offsets[v], vcsr.offsets[v + 1] - 1
        if k1 >= k0
            h_acc = 0.0f0
            for k in k0:k1
                h_acc += Float32(sdata.thickness[Int(vcsr.tris[k])])
            end
            vert_thickness[v] = h_acc / Float32(k1 - k0 + 1)
        end
    end

    mass = zeros(Float64, n_verts)
    inv_F = Vector{Float64}(undef, n_tris)
    tri_normals = Vector{SVector{3, Float64}}(undef, n_tris)

    # Assemble unweighted cotangent Laplacian L_c and F²-weighted L_F
    est_nnz = 9 * n_tris + 2 * n_verts
    rows_c = Vector{Int}(undef, 0); sizehint!(rows_c, est_nnz)
    cols_c = Vector{Int}(undef, 0); sizehint!(cols_c, est_nnz)
    vals_c = Vector{Float64}(undef, 0); sizehint!(vals_c, est_nnz)
    vals_F = Vector{Float64}(undef, 0); sizehint!(vals_F, est_nnz)

    F2_sum = 0.0
    @inbounds for ti in 1:n_tris
        f = faces[ti]
        i1 = convert(Int, f[1])
        i2 = convert(Int, f[2])
        i3 = convert(Int, f[3])

        p1 = SVector{3, Float64}(coords[i1])
        p2 = SVector{3, Float64}(coords[i2])
        p3 = SVector{3, Float64}(coords[i3])

        e12 = p2 - p1
        e23 = p3 - p2
        e31 = p1 - p3

        cr = cross(e12, -e31)
        dbl_area = norm(cr)
        tri_normals[ti] = dbl_area > 1e-12 ? (cr / dbl_area) : SVector{3, Float64}(0.0, 0.0, 1.0)

        h = max(Float64(sdata.thickness[ti]), 1e-4)
        F = h * h
        inv_F[ti] = 1.0 / F
        F2 = F * F
        F2_sum += F2

        dbl_area > 1e-14 || continue
        area = 0.5 * dbl_area
        mass[i1] += area / 3.0
        mass[i2] += area / 3.0
        mass[i3] += area / 3.0

        # Exact cotangents for Poisson stiffness L_c; non-negative clamped for heat L_F
        c23 = 0.5 * dot(e12, -e31) / dbl_area
        c31 = 0.5 * dot(e23, -e12) / dbl_area
        c12 = 0.5 * dot(e31, -e23) / dbl_area

        for (a, b, wc) in ((i2, i3, c23), (i3, i1, c31), (i1, i2, c12))
            abs(wc) > 0.0 || continue
            wF = max(0.0, wc) * F2
            push!(rows_c, a); push!(cols_c, b); push!(vals_c, -wc); push!(vals_F, -wF)
            push!(rows_c, b); push!(cols_c, a); push!(vals_c, -wc); push!(vals_F, -wF)
            push!(rows_c, a); push!(cols_c, a); push!(vals_c,  wc); push!(vals_F,  wF)
            push!(rows_c, b); push!(cols_c, b); push!(vals_c,  wc); push!(vals_F,  wF)
        end
    end

    mean_F2 = n_tris > 0 ? max(F2_sum / n_tris, 1e-12) : 1.0
    char_dx = max(Float64(sdata.char_dx), 1e-4)
    bbox = GeometryBasics.Rect3(md.mesh)
    min_b, max_b = extrema(bbox)
    bbox_diag = max(Float64(norm(max_b - min_b)), char_dx)
    # Ensure heat reaches across the entire part without Float64 underflow
    dt_heat = max(8.0 * char_dx * char_dx, 0.015 * bbox_diag * bbox_diag) / mean_F2

    # Opposite-skin coupling penalty edges (keeps both matrices SPD)
    k_c = 10.0
    k_F = 10.0 * mean_F2
    @inbounds for v in 1:n_verts
        vp = Int(partner_v[v])
        (vp > v) || continue
        push!(rows_c, v);  push!(cols_c, vp); push!(vals_c, -k_c); push!(vals_F, -k_F)
        push!(rows_c, vp); push!(cols_c, v);  push!(vals_c, -k_c); push!(vals_F, -k_F)
        push!(rows_c, v);  push!(cols_c, v);  push!(vals_c,  k_c); push!(vals_F,  k_F)
        push!(rows_c, vp); push!(cols_c, vp); push!(vals_c,  k_c); push!(vals_F,  k_F)
    end

    L_c = sparse(rows_c, cols_c, vals_c, n_verts, n_verts)
    L_F = sparse(rows_c, cols_c, vals_F, n_verts, n_verts)

    mean_m = n_verts > 0 ? max(sum(mass) / n_verts, 1e-12) : 1.0
    @inbounds for v in 1:n_verts
        mass[v] = max(mass[v], 1e-6 * mean_m)
    end

    A_heat = spdiagm(0 => mass) + dt_heat * L_F
    A_pois = L_c + spdiagm(0 => fill(1e-8, n_verts))

    heat_factor    = cholesky(Symmetric(A_heat))
    poisson_factor = cholesky(Symmetric(A_pois))

    return HeatSolverCache(heat_factor, poisson_factor, mass, partner_v, dt_gap, vert_thickness, inv_F, tri_normals)
end

function get_heat_cache(md::MeshData, sdata::SurfaceFlowData)::HeatSolverCache
    c = sdata.heat_cache[]
    if c isa HeatSolverCache
        return c
    end
    c = build_heat_cache(md, sdata)
    sdata.heat_cache[] = c
    return c
end

function _collect_gate_groups(
    coords::AbstractVector,
    partner_v::Vector{Int32},
    vert_thickness::Vector{Float32},
    char_dx::Float32,
    gates::AbstractVector{ValveGate},
)
    n_verts = length(coords)
    groups = Dict{Float32, Vector{Int}}()

    for g in gates
        gp = SVector{3, Float32}(g.position)
        t0 = Float32(g.open_time)
        verts = get!(Vector{Int}, groups, t0)
        n_verts == 0 && continue

        # Find nearest vertex to sample local wall thickness at the gate
        best_v = 1
        best_d2 = Inf32
        @inbounds for v in 1:n_verts
            d2 = sum(abs2, SVector{3, Float32}(coords[v]) - gp)
            if d2 < best_d2
                best_d2 = d2
                best_v = v
            end
        end

        h_gate = vert_thickness[best_v]
        # Seed over a spherical ball of at least gate radius, wall thickness, or 1.5*char_dx
        # so contours radiate smoothly and spherically from the gate without point singularities.
        r_seed = max(Float32(g.radius), h_gate, 1.5f0 * char_dx)
        r2 = r_seed * r_seed
        found = false

        @inbounds for v in 1:n_verts
            if sum(abs2, SVector{3, Float32}(coords[v]) - gp) <= r2
                push!(verts, v)
                vp = Int(partner_v[v])
                vp > 0 && push!(verts, vp)
                found = true
            end
        end

        if !found
            push!(verts, best_v)
            vp = Int(partner_v[best_v])
            vp > 0 && push!(verts, vp)
        end
    end

    for (_, vs) in groups
        unique!(vs)
    end
    return groups
end

"""
    solve_eikonal_surface_heat(md::MeshData, sdata::SurfaceFlowData,
                               gates::AbstractVector{ValveGate}) -> Vector{Float32}

Solves the Hele-Shaw Eikonal equation `|∇_S T| = 1 / h²` on `md.mesh` using the
Geodesics-in-Heat method with a one-time Cholesky factorization cached on `sdata`
and opposite-skin `partner_idx` coupling.
"""
function solve_eikonal_surface_heat(
    md::MeshData,
    sdata::SurfaceFlowData,
    gates::AbstractVector{ValveGate},
)::Vector{Float32}
    coords = GeometryBasics.coordinates(md.mesh)
    faces  = GeometryBasics.faces(md.mesh)
    n_verts = length(coords)
    n_tris  = length(faces)

    (n_verts == 0 || n_tris == 0 || isempty(gates)) && return fill(Inf32, n_verts)

    cache = get_heat_cache(md, sdata)
    groups = _collect_gate_groups(
        coords, cache.partner_v, cache.vert_thickness, Float32(sdata.char_dx), gates
    )

    T_out = fill(Inf32, n_verts)
    u0 = zeros(Float64, n_verts)
    b  = zeros(Float64, n_verts)

    for (t0, g_verts) in groups
        isempty(g_verts) && continue
        fill!(u0, 0.0)
        @inbounds for v in g_verts
            u0[v] = 1.0
        end

        # Step 1: Heat diffusion
        u = cache.heat_factor \ u0

        # Step 2 & 3: Normalize -∇u / (F |∇u|) and integrate divergence
        fill!(b, 0.0)
        @inbounds for ti in 1:n_tris
            f = faces[ti]
            i1 = convert(Int, f[1])
            i2 = convert(Int, f[2])
            i3 = convert(Int, f[3])

            p1 = SVector{3, Float64}(coords[i1])
            p2 = SVector{3, Float64}(coords[i2])
            p3 = SVector{3, Float64}(coords[i3])

            u1, u2, u3 = u[i1], u[i2], u[i3]
            n_hat = cache.tri_normals[ti]

            grad_u = (u2 - u1) * cross(p3 - p1, n_hat) + (u3 - u1) * cross(p1 - p2, n_hat)
            gn = norm(grad_u)
            gn > 1e-250 || continue

            X = -(cache.inv_F[ti] / gn) * grad_u

            # Integrated divergence b_k = A_t (∇φ_k ⋅ X) = 0.5 * (n_hat × e_opp_k) ⋅ X
            b[i1] += 0.5 * dot(cross(n_hat, p3 - p2), X)
            b[i2] += 0.5 * dot(cross(n_hat, p1 - p3), X)
            b[i3] += 0.5 * dot(cross(n_hat, p2 - p1), X)
        end

        # Step 4: Poisson solve
        phi = cache.poisson_factor \ b

        phi_min = Inf
        @inbounds for v in g_verts
            phi[v] < phi_min && (phi_min = phi[v])
        end
        isfinite(phi_min) || (phi_min = minimum(phi))

        @inbounds for v in 1:n_verts
            tv = t0 + max(0.0f0, Float32(phi[v] - phi_min))
            tv < T_out[v] && (T_out[v] = tv)
        end
        @inbounds for v in g_verts
            T_out[v] = min(T_out[v], t0)
        end
    end

    return T_out
end

"""
    compute_surface_flow_stats(md::MeshData, sdata::SurfaceFlowData,
                               vertex_fill_time::AbstractVector{<:Real};
                               weld_dot_thresh::Real = -0.35,
                               meld_dot_thresh::Real = 0.25,
                               div_thresh::Real = 0.15) -> NamedTuple

Computes per-triangle `fill_time`, tangential `flow_dir` (`∇_S T / |∇_S T|`),
`divergence`, and surface-mesh `weld_lines`, `meld_lines`, `air_traps`, and
`diverging_flow` masks matching the downstream `stats` contract.
"""
function compute_surface_flow_stats(
    md::MeshData,
    sdata::SurfaceFlowData,
    vertex_fill_time::AbstractVector{<:Real};
    weld_dot_thresh::Real = -0.35,
    meld_dot_thresh::Real = 0.25,
    div_thresh::Real = 0.15,
)
    coords = GeometryBasics.coordinates(md.mesh)
    faces  = GeometryBasics.faces(md.mesh)
    adj    = md.adj
    n_tris = length(faces)

    tri_time     = Vector{Float32}(undef, n_tris)
    tri_flow_dir = Vector{SVector{3, Float32}}(undef, n_tris)
    tri_div      = zeros(Float32, n_tris)

    # Pass 1: Triangle fill time (vertex average) and exact tangential gradient ∇_S T
    Threads.@threads for idx in 1:n_tris
        @inbounds begin
            f = faces[idx]
            p1 = SVector{3, Float32}(coords[f[1]])
            p2 = SVector{3, Float32}(coords[f[2]])
            p3 = SVector{3, Float32}(coords[f[3]])

            t1 = Float32(vertex_fill_time[f[1]])
            t2 = Float32(vertex_fill_time[f[2]])
            t3 = Float32(vertex_fill_time[f[3]])

            if isfinite(t1) && isfinite(t2) && isfinite(t3)
                tri_time[idx] = (t1 + t2 + t3) / 3.0f0
                n_hat = sdata.normals[idx]
                grad_raw = (t2 - t1) * cross(p3 - p1, n_hat) + (t3 - t1) * cross(p1 - p2, n_hat)
                g_norm = norm(grad_raw)
                tri_flow_dir[idx] = g_norm > 1f-12 ? (grad_raw / g_norm) : SVector{3, Float32}(0, 0, 0)
            else
                tri_time[idx] = Inf32
                tri_flow_dir[idx] = SVector{3, Float32}(0, 0, 0)
            end
        end
    end

    # Pass 2: Divergence, meld lines, weld lines, and air traps over md.adj
    meld_vec = falses(n_tris)
    div_vec  = falses(n_tris)
    weld_vec = falses(n_tris)
    air_vec  = falses(n_tris)

    w_thresh = Float32(weld_dot_thresh)
    m_thresh = Float32(meld_dot_thresh)
    d_thresh = Float32(div_thresh)
    centroids = sdata.centroids

    Threads.@threads for idx in 1:n_tris
        @inbounds begin
            ti = tri_time[idx]
            isfinite(ti) || continue

            ui = tri_flow_dir[idx]
            ci = centroids[idx]
            has_u = sum(abs2, ui) > 0.5f0

            div_acc = 0.0f0
            n_nbrs  = 0
            is_meld = false
            is_weld = false
            is_local_max = ti > 0.0f0

            for j in tri_neighbors(adj, idx)
                tj = tri_time[j]
                if isfinite(tj) && tj > ti
                    is_local_max = false
                end

                has_u || continue
                uj = tri_flow_dir[j]
                sum(abs2, uj) > 0.5f0 || continue

                d_ij = centroids[j] - ci
                dist = norm(d_ij)
                dist > 1f-9 || continue

                dp = dot(ui, uj)
                if dp < m_thresh
                    is_meld = true
                end
                if dp < w_thresh &&
                   dot(sdata.normals[idx], sdata.normals[j]) > 0.3f0 &&
                   min(ti, tj) > 0.0f0 &&
                   dot(d_ij, ui) > 0.25f0 * dist &&
                   dot(d_ij, uj) < -0.25f0 * dist
                    is_weld = true
                end

                div_acc += dot(uj - ui, d_ij) / (dist * dist)
                n_nbrs  += 1
            end

            meld_vec[idx] = is_meld
            weld_vec[idx] = is_weld
            air_vec[idx]  = is_local_max

            if n_nbrs > 0
                d_val = div_acc / Float32(n_nbrs)
                tri_div[idx] = d_val
                div_vec[idx] = has_u && (d_val > d_thresh)
            end
        end
    end

    weld_faces     = findall(weld_vec)
    air_trap_faces = findall(air_vec)

    masks = (;
        weld_lines     = weld_faces,
        meld_lines     = BitVector(meld_vec),
        air_traps      = air_trap_faces,
        diverging_flow = BitVector(div_vec),
    )

    return (;
        centroids     = sdata.centroids,
        normals       = sdata.normals,
        fill_time     = tri_time,
        flow_dir      = tri_flow_dir,
        thickness     = sdata.thickness,
        divergence    = tri_div,
        voxel_defects = nothing,
        masks,
    )
end
