# =============================================================================
# 2.5D Coupled Dual-Skin Surface Fast Iterative Method (FIM) Eikonal Solver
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
            dt_gap[v] = 1.0f0 / h # h / F = h / h^2 = 1 / h
        end
    end

    return partner_v, dt_gap
end

@inline function _kimmel_sethian_tri_update(
    pv::SVector{3, Float32},
    pa::SVector{3, Float32},
    pb::SVector{3, Float32},
    ta::Float32,
    tb::Float32,
    inv_F2::Float32,
)::Float32
    e1 = pa - pv
    e2 = pb - pv
    g11 = dot(e1, e1)
    g12 = dot(e1, e2)
    g22 = dot(e2, e2)

    t_edge = min(
        isfinite(ta) ? (ta + sqrt(g11 * inv_F2)) : Inf32,
        isfinite(tb) ? (tb + sqrt(g22 * inv_F2)) : Inf32,
    )

    (isfinite(ta) && isfinite(tb)) || return t_edge

    det = g11 * g22 - g12 * g12
    det > 1f-12 * g11 * g22 || return t_edge

    u = tb - ta
    A = g22 - 2.0f0 * g12 + g11
    A > 1f-12 || return t_edge

    B = (g11 - g12) * u
    C = g11 * u * u - det * inv_F2
    disc = B * B - A * C
    disc >= 0.0f0 || return t_edge

    tau = (B + sqrt(disc)) / A
    ca = g22 * tau - g12 * (tau - u)
    cb = -g12 * tau + g11 * (tau - u)
    if ca > 0.0f0 && cb > 0.0f0
        return min(ta + tau, t_edge)
    end
    return t_edge
end

function _seed_surface_gates!(
    T_cur::Vector{Float32},
    fixed_gate::Vector{UInt8},
    coords::AbstractVector,
    partner_v::Vector{Int32},
    dt_gap::Vector{Float32},
    gates::AbstractVector{ValveGate},
)
    n_verts = length(coords)
    seeded = Int32[]
    isempty(gates) && return seeded

    for g in gates
        gp = SVector{3, Float32}(g.position)
        r2 = Float32(g.radius)^2
        t0 = Float32(g.open_time)
        found = false

        if r2 > 0.0f0
            @inbounds for v in 1:n_verts
                d2 = sum(abs2, SVector{3, Float32}(coords[v]) - gp)
                if d2 <= r2
                    if t0 < T_cur[v]
                        T_cur[v] = t0
                        push!(seeded, Int32(v))
                    end
                    t0 == 0.0f0 && (fixed_gate[v] = 0x01)
                    vp = partner_v[v]
                    if vp > 0
                        tp = t0 + dt_gap[v]
                        if tp < T_cur[vp]
                            T_cur[vp] = tp
                            push!(seeded, vp)
                        end
                        tp == 0.0f0 && (fixed_gate[vp] = 0x01)
                    end
                    found = true
                end
            end
        end

        if !found && n_verts > 0
            best_v = 1
            best_d2 = Inf32
            @inbounds for v in 1:n_verts
                d2 = sum(abs2, SVector{3, Float32}(coords[v]) - gp)
                if d2 < best_d2
                    best_d2 = d2
                    best_v = v
                end
            end
            if t0 < T_cur[best_v]
                T_cur[best_v] = t0
                push!(seeded, Int32(best_v))
            end
            t0 == 0.0f0 && (fixed_gate[best_v] = 0x01)
            vp = partner_v[best_v]
            if vp > 0
                tp = t0 + dt_gap[best_v]
                if tp < T_cur[vp]
                    T_cur[vp] = tp
                    push!(seeded, vp)
                end
                tp == 0.0f0 && (fixed_gate[vp] = 0x01)
            end
        end
    end

    return unique!(seeded)
end

"""
    solve_eikonal_surface_fim(md::MeshData, sdata::SurfaceFlowData,
                              gates::AbstractVector{ValveGate};
                              tol::Float32 = 1f-5,
                              max_iters::Int = 10_000) -> Vector{Float32}

Solves the Hele-Shaw Eikonal equation `|∇_S T| = 1 / h²` on the closed triangle mesh
`md.mesh` using a parallel active-list Kimmel–Sethian Fast Iterative Method (FIM) with
opposite-skin `partner_idx` coupling from `sdata`. Returns per-vertex arrival times.
"""
function solve_eikonal_surface_fim(
    md::MeshData,
    sdata::SurfaceFlowData,
    gates::AbstractVector{ValveGate};
    tol::Float32 = 1f-5,
    max_iters::Int = 10_000,
)::Vector{Float32}
    coords = GeometryBasics.coordinates(md.mesh)
    faces  = GeometryBasics.faces(md.mesh)
    n_verts = length(coords)
    n_tris  = length(faces)

    (n_verts == 0 || n_tris == 0 || isempty(gates)) && return fill(Inf32, n_verts)

    vcsr = _build_vertex_tri_csr(faces, n_verts)
    partner_v, dt_gap = _build_vertex_partners(coords, faces, vcsr, sdata)

    inv_F2 = Vector{Float32}(undef, n_tris)
    @inbounds for t in 1:n_tris
        h = max(Float32(sdata.thickness[t]), 1.0f-4)
        inv_F2[t] = 1.0f0 / (h * h * h * h) # F = h^2 => F^-2 = h^-4
    end

    T_cur      = fill(Inf32, n_verts)
    T_next     = fill(Inf32, n_verts)
    fixed_gate = zeros(UInt8, n_verts)

    seeded = _seed_surface_gates!(T_cur, fixed_gate, coords, partner_v, dt_gap, gates)
    copyto!(T_next, T_cur)

    updated = zeros(UInt8, n_verts)
    in_next = zeros(UInt8, n_verts)
    active  = Int32[]

    @inbounds for v in seeded
        for k in vcsr.offsets[v]:(vcsr.offsets[v + 1] - 1)
            for u in (vcsr.opp1[k], vcsr.opp2[k])
                if fixed_gate[u] == 0x00 && in_next[u] == 0x00
                    in_next[u] = 0x01
                    push!(active, u)
                end
            end
        end
        vp = partner_v[v]
        if vp > 0 && fixed_gate[vp] == 0x00 && in_next[vp] == 0x00
            in_next[vp] = 0x01
            push!(active, vp)
        end
    end
    @inbounds for v in active
        in_next[v] = 0x00
    end

    changed_verts = Int32[]
    next_active   = Int32[]

    for _ in 1:max_iters
        isempty(active) && break

        Threads.@threads for idx in eachindex(active)
            @inbounds begin
                v = active[idx]
                fixed_gate[v] == 0x01 && continue

                t_old = T_cur[v]
                t_best = t_old
                pv = SVector{3, Float32}(coords[v])

                for k in vcsr.offsets[v]:(vcsr.offsets[v + 1] - 1)
                    t  = Int(vcsr.tris[k])
                    va = Int(vcsr.opp1[k])
                    vb = Int(vcsr.opp2[k])
                    ta = T_cur[va]
                    tb = T_cur[vb]
                    (isfinite(ta) || isfinite(tb)) || continue

                    t_cand = _kimmel_sethian_tri_update(
                        pv,
                        SVector{3, Float32}(coords[va]),
                        SVector{3, Float32}(coords[vb]),
                        ta, tb, inv_F2[t],
                    )
                    t_cand < t_best && (t_best = t_cand)
                end

                vp = partner_v[v]
                if vp > 0
                    tp = T_cur[vp]
                    if isfinite(tp)
                        t_jump = tp + dt_gap[v]
                        t_jump < t_best && (t_best = t_jump)
                    end
                end

                if t_best + tol < t_old
                    T_next[v] = t_best
                    updated[v] = 0x01
                end
            end
        end

        empty!(changed_verts)
        @inbounds for v in active
            if updated[v] == 0x01
                updated[v] = 0x00
                T_cur[v] = T_next[v]
                push!(changed_verts, v)
            end
        end
        isempty(changed_verts) && break

        empty!(next_active)
        @inbounds for v in changed_verts
            for k in vcsr.offsets[v]:(vcsr.offsets[v + 1] - 1)
                for u in (vcsr.opp1[k], vcsr.opp2[k])
                    if fixed_gate[u] == 0x00 && in_next[u] == 0x00
                        in_next[u] = 0x01
                        push!(next_active, u)
                    end
                end
            end
            vp = partner_v[v]
            if vp > 0 && fixed_gate[vp] == 0x00 && in_next[vp] == 0x00
                in_next[vp] = 0x01
                push!(next_active, vp)
            end
        end
        @inbounds for v in next_active
            in_next[v] = 0x00
        end

        active, next_active = next_active, active
    end

    return T_cur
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
                # Converging opposing fronts on a shared surface: u_i points toward j and u_j points toward i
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
