


"""
    ValveGate

Represents an injection gate at 3D world coordinates `position` with orifice `radius`
and optional `open_time` (default `0.0f0` for simultaneous gates, or `> 0` for sequential
cascade valve gating).
"""
Base.@kwdef struct ValveGate
    position::SVector{3, Float32}
    radius::Float32 = 0.0f0
    open_time::Float32 = 0.0f0
end


"""
    MeshAdjacency

Thread-safe Compressed Sparse Row (CSR) triangle-to-triangle edge adjacency.
Build once per `MeshData` and pass into `project_voxel_to_mesh_triangles` across gate runs.
"""
struct MeshAdjacency
    offsets::Vector{Int32}
    neighbors::Vector{Int32}
end



struct MeshData{T<:Real} #Struct contains a mesh and its acceleration struct
    mesh::GeometryBasics.AbstractMesh{3, T}
    tlas::Raycore.AbstractAdaptedAccel
    adj::MeshAdjacency
end



function MeshData(mesh::GeometryBasics.AbstractMesh{3, T}) where T<:Real
    faces=  mesh.faces
    if eltype(faces) <: TriangleFace
        trimesh =  mesh
    end
    tri_faces = decompose(TriangleFace, faces)
    trimesh = GeometryBasics.Mesh(vertex_attributes(mesh), tri_faces)

    tlas = TLAS([mesh], (mi, ti) -> UInt32(ti))

    adj  = MeshAdjacency(trimesh)

    return MeshData{T}(trimesh, tlas, adj)
end


"""
    HalfResThickness{A<:AbstractArray{UInt16, 3}} <: AbstractArray{UInt16, 3}

Stores squared voxel thickness at 1/2 resolution per axis (1/8 total elements) and
transparently reconstructs full-resolution values on `getindex` via exact dyadic
`{3/4, 1/4}` integer trilinear interpolation (`>> 6`), clamped to a minimum of `1`
so 1-voxel-thick ribs or boundary neighbors never return `0` in Eikonal stencils.
"""
struct HalfResThickness{A<:AbstractArray{UInt16, 3}} <: AbstractArray{UInt16, 3}
    data::A
    dims::NTuple{3, Int}
end

Base.size(A::HalfResThickness) = A.dims
Base.IndexStyle(::Type{<:HalfResThickness}) = IndexCartesian()

# Keep HalfResThickness compact when adapting to CPU() or GPU backends and preserve backend inference
Adapt.adapt_structure(to, A::HalfResThickness) = HalfResThickness(Adapt.adapt(to, A.data), A.dims)
KernelAbstractions.get_backend(A::HalfResThickness) = KernelAbstractions.get_backend(A.data)

@inline function Base.getindex(A::HalfResThickness, i::Int, j::Int, k::Int)::UInt16
    @boundscheck checkbounds(A, i, j, k)
    nx, ny, nz = size(A.data)

    @inbounds begin
        ic = (i + 1) >> 1
        jc = (j + 1) >> 1
        kc = (k + 1) >> 1

        inbr = clamp(ic + ifelse(isodd(i), -1, 1), 1, nx)
        jnbr = clamp(jc + ifelse(isodd(j), -1, 1), 1, ny)
        knbr = clamp(kc + ifelse(isodd(k), -1, 1), 1, nz)

        v000 = UInt32(A.data[ic,   jc,   kc])
        v100 = UInt32(A.data[inbr, jc,   kc])
        v010 = UInt32(A.data[ic,   jnbr, kc])
        v001 = UInt32(A.data[ic,   jc,   knbr])
        v110 = UInt32(A.data[inbr, jnbr, kc])
        v101 = UInt32(A.data[inbr, jc,   knbr])
        v011 = UInt32(A.data[ic,   jnbr, knbr])
        v111 = UInt32(A.data[inbr, jnbr, knbr])

        acc = UInt32(27) * v000 +
              UInt32(9)  * (v100 + v010 + v001) +
              UInt32(3)  * (v110 + v101 + v011) +
              v111 + UInt32(32)

        return max(UInt16(1), UInt16(acc >> 6))
    end
end

"""
    HalfResThickness(full_thick::AbstractArray{UInt16, 3})

Downsamples a full-resolution `thick_r_sq` array into a `HalfResThickness` field using
the maximum value in each 2×2×2 block (preventing air zeros from eroding wall thickness).
"""
function HalfResThickness(full_thick::AbstractArray{UInt16, 3})
    nx, ny, nz = size(full_thick)
    cnx, cny, cnz = cld(nx, 2), cld(ny, 2), cld(nz, 2)
    coarse = zeros(UInt16, cnx, cny, cnz)

    @inbounds for ck in 1:cnz, cj in 1:cny, ci in 1:cnx
        i0, i1 = 2ci - 1, min(2ci, nx)
        j0, j1 = 2cj - 1, min(2cj, ny)
        k0, k1 = 2ck - 1, min(2ck, nz)

        m = UInt16(0)
        for k in k0:k1, j in j0:j1, i in i0:i1
            v = full_thick[i, j, k]
            if v > m
                m = v
            end
        end
        coarse[ci, cj, ck] = m
    end

    return HalfResThickness(coarse, (nx, ny, nz))
end



struct VoxelData{T<:Real, A<:AbstractArray{<:Real, 3}}
    grid::BitArray{3}
    thickness::A # supports Array{Float32, 3}, Array{UInt16, 3}, or HalfResThickness
    voxel_spacing::Tuple{T, T, T}
    corner::StaticVector{3, T}

    function VoxelData(
        g::BitArray{3},
        thickness::A,
        vs::Tuple{T, T, T},
        CP::StaticVector{3, T}
    ) where {T<:Real, A<:AbstractArray{<:Real, 3}}
        size(g) == size(thickness) || error("grid and thickness arrays must have the same size")
        return new{T, A}(g, thickness, vs, CP)
    end
end



function wallthickness(VD::VoxelData, I::Vararg{Int})
    if VD.grid[I...]
        return 2 * sqrt(VD.thickness[I...]) * VD.voxel_spacing[1]
    else
        return 0.0
    end
end

#Eikonal Hele-Shaw speed F = h² needs NO sqrt() at all!
# Since h = 2 * sqrt(r_sq) * dx,  h² = 4 * r_sq * dx²
function flowvelocity(VD::VoxelData, I::Vararg{Int})
    if VD.grid[I...]
        dx = VD.voxel_spacing[1]
        return 4 * VD.thickness[I...] * dx * dx
    else
        return 0.0
    end
end



"""
    SparseVoxelMask <: AbstractArray{Bool, 3}

Memory-compact 3D boolean mask storing sorted `Int32` linear indices of `true` voxels
(4 bytes per active voxel). Supports O(log k) random indexing `mask[i, j, k]` and O(k)
iteration over active voxels via `active_indices(mask)`.
"""
struct SparseVoxelMask <: AbstractArray{Bool, 3}
    dims::NTuple{3, Int}
    nz_inds::Vector{Int32} # strictly sorted linear indices
end

function SparseVoxelMask(bitmask::BitArray{3})
    inds = Int32.(vec(findall(vec(bitmask))))
    return SparseVoxelMask(size(bitmask), inds)
end

Base.size(m::SparseVoxelMask) = m.dims
Base.count(m::SparseVoxelMask) = length(m.nz_inds)
active_indices(m::SparseVoxelMask) = m.nz_inds

@inline function Base.getindex(m::SparseVoxelMask, i::Int, j::Int, k::Int)
    @boundscheck checkbounds(m, i, j, k)
    lin = Int32(LinearIndices(m.dims)[i, j, k])
    idx = searchsortedfirst(m.nz_inds, lin)
    return idx <= length(m.nz_inds) && @inbounds(m.nz_inds[idx]) == lin
end

# Fast O(k) coordinate extraction for GLMakie scatter!
function coordinates(m::SparseVoxelMask, spacing, corner)
    cart = CartesianIndices(m.dims)
    pts = Vector{Point3f}(undef, length(m.nz_inds))
    @inbounds for (idx, lin) in enumerate(m.nz_inds)
        c = cart[Int(lin)]
        pts[idx] = Point3f(
            corner[1] + (c[1] - 0.5f0) * spacing[1],
            corner[2] + (c[2] - 0.5f0) * spacing[2],
            corner[3] + (c[3] - 0.5f0) * spacing[3]
        )
    end
    return pts
end


function coordinates(m::SparseVoxelMask, voxeldata::VoxelData)
    return coordinates(m, voxeldata.voxel_spacing, voxeldata.corner)
end



"""
    AngleWeightInterpolator{T}

Precomputed sparse interpolation matrix mapping per-face values to per-vertex
values using tip-angle weights.
"""
struct AngleWeightInterpolator{T<:AbstractFloat}
    W::SparseMatrixCSC{T, Int}
end


"""
 FiberMaterialParams

Struct holding filling material params

"""
Base.@kwdef struct FiberMaterialParams{T<:AbstractFloat}
    s_flow::T         = T(0.84)   # Peak shear-zone flow alignment
    s_trans::T        = T(0.12)   # Peak shear-zone transverse component
    c_flow_plug::T    = T(0.72)   # Core flow alignment at zero divergence
    c_flow_div::T     = T(0.18)   # Core flow alignment at strong divergence
    c_norm::T         = T(0.08)   # Core out-of-plane component
    core_exponent::T  = T(2.0)    # Core width exponent (higher = wider core)
    skin_drop::T      = T(0.06)   # Fountain-flow alignment drop at mold wall (ζ -> 1)
    div_scale::T      = T(5.0)    # Sensitivity to flow divergence
    max_shear_tilt::T = T(0.08)   # Peak out-of-plane shear tilt λ13
    weld_flow::T      = T(0.15)   # Weld-line flow-parallel component
end

"""
    fiber_material_preset(::Type{T} = Float32;
                           polymer::Symbol = :pa66,
                           fiber::Symbol = :gf,
                           wt_frac::Real = 0.30) -> FiberMaterialParams{T}

Builds physically calibrated `FiberMaterialParams` from polymer morphology
(`:pa66`, `:pa6`, `:pbt`, `:pp`, `:pps`, `:pc`, `:abs`, `:peek`),
fiber type (`:gf` or `:cf`), and fiber weight fraction `wt_frac ∈ [0.0, 0.65]`.
"""
function fiber_material_preset(
    ::Type{T} = Float32;
    polymer::Symbol = :pa66,
    fiber::Symbol   = :gf,
    wt_frac::Real   = 0.30
) where {T<:AbstractFloat}
    wf = clamp(T(wt_frac), zero(T), T(0.65))
    is_cf = (fiber === :cf)
    is_amorphous = check_is_amorphous(polymer)

    # Effective crowding factor (CF has higher aspect ratio & interaction at same wt%)
    crowd = clamp(wf * (is_cf ? T(2.1) : T(1.5)), zero(T), one(T))

    s_flow      = T(0.90) - T(0.20) * crowd
    s_norm      = T(0.03) + T(0.05) * crowd
    s_trans     = one(T) - s_flow - s_norm

    c_flow_plug = T(0.76) - T(0.26) * crowd
    c_flow_div  = T(0.16) + T(0.10) * crowd
    c_norm      = T(0.05) + T(0.08) * crowd

    # Semi-crystalline matrices freeze faster -> thicker shear layer (lower core_exponent)
    base_exp      = is_amorphous ? T(2.5) : T(1.7)
    core_exponent = base_exp + T(0.4) * crowd
    skin_drop     = is_amorphous ? T(0.04) : T(0.10)

    max_shear_tilt = T(0.10) * (one(T) - T(0.55) * crowd)
    weld_flow      = is_cf ? T(0.20) : (T(0.12) + T(0.08) * wf)

    return FiberMaterialParams{T}(;
        s_flow, 
        s_trans, 
        c_flow_plug, 
        c_flow_div, 
        c_norm,
        core_exponent, 
        skin_drop,
        div_scale = T(5.0),
        max_shear_tilt,
        weld_flow,
    )
end



function make_polymer_db()
    fn_polymers = joinpath(pkgdir(@__MODULE__), "assets", "polymers.txt")
    polydb = Dict{Symbol, Tuple{String, Bool}}()

    lines = readlines(fn_polymers)
    for line in lines
        startswith(line, "#") && continue
        toks = split(line, ',') .|> strip
        length(toks)<=2 && continue
        k = Symbol(toks[1])
        n = toks[2]
        b = contains("true", toks[3]) ? true : false
        push!(polydb, k => (n, b))
    end
    polydb
end

const DB_POLYMER = make_polymer_db()

function check_is_amorphous(polymer::Symbol)
    return last(DB_POLYMER[polymer])
end


"""
    FOT5{T}

Compact 5-component symmetric 2nd-order Fiber Orientation Tensor `(a11, a22, a12, a13, a23)`.
Reconstruct `a33 = max(zero(T), one(T) - a[1] - a[2])`.
"""
const FOT5{T} = SVector{5, T}

@inline get_a11(a::FOT5) = a[1]
@inline get_a22(a::FOT5) = a[2]
@inline get_a33(a::FOT5{T}) where {T} = max(zero(T), one(T) - a[1] - a[2])
@inline get_a12(a::FOT5) = a[3]
@inline get_a13(a::FOT5) = a[4]
@inline get_a23(a::FOT5) = a[5]

"""
    LayeredFOT{T<:AbstractFloat}

Through-thickness Fiber Orientation Tensor field stored in layer-major order
`(n_layers × n_items)` so that querying the full through-thickness profile at any
triangle or vertex `i` (`fot[i]`) is a contiguous, zero-allocation memory slice.
"""
struct LayeredFOT{T<:AbstractFloat}
    zeta::Vector{T}              # Normalized depth stations ζ ∈ [0, 1] (core = 0, skin = 1)
    layers::Matrix{FOT5{T}}      # (n_layers × n_items) contiguous SVector{5, T}
    shell_avg::Vector{FOT5{T}}   # (n_items,) thickness-averaged FOT
end

Base.size(f::LayeredFOT) = size(f.layers)
nlayers(f::LayeredFOT) = length(f.zeta)
nitems(f::LayeredFOT)  = length(f.shell_avg)

# Zero-allocation through-thickness profile at element/vertex `i`
@inline Base.getindex(f::LayeredFOT, i::Int) = @view f.layers[:, i]
@inline Base.getindex(f::LayeredFOT, l::Int, i::Int) = f.layers[l, i]


# =============================================================================
# 2.5D Coupled Dual-Skin Surface FIM Types
# =============================================================================

const SOLVER_MODES      = (:voxel_3d, :surface_2_5d)
const THICKNESS_METHODS = (:shrinking_ball, :tiled_edt)
const COUPLING_MODES    = (:instant, :through_thickness)

"""
    SurfaceFlowData{T<:AbstractFloat}

Geometry-only precomputed data for the 2.5D Coupled Dual-Skin Surface FIM solver.
Stores per-triangle local wall thickness `thickness` (`h` in mesh units), opposite-skin
coupling links `partner_idx` (`0` for uncoupled free edges/fillets), triangle geometry
(`centroids`, `normals`), characteristic element size `char_dx`, and solver options.
"""
struct SurfaceFlowData{T<:AbstractFloat}
    thickness::Vector{T}
    partner_idx::Vector{Int32}
    centroids::Vector{SVector{3, T}}
    normals::Vector{SVector{3, T}}
    char_dx::T
    thickness_method::Symbol
    coupling_mode::Symbol
    heat_cache::Base.RefValue{Any}
end



#### POLYMERS



