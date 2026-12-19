module FiberDist

using LinearAlgebra
using SparseArrays
using Gmsh
using Raycore
using FileIO
using MeshIO
using GeometryBasics
using StaticArrays
using KernelAbstractions
using GLMakie
using DistanceTransforms
using Interpolations
using DataStructures
using Printf
using Random
using Adapt
using NativeFileDialog
using JLD2
using WriteVTK
using NearestNeighbors

include("typedefs.jl") #types

include("import_mesh.jl") #stage I - load CAD, mesh and return MeshData struct

include("voxelize.jl") #stage II voxelization - in/out, local thickness -> VoxelData

include("solve_eikonal_parallel.jl") # stage III - parallel voxel eikonal
# include("solve_fim.jl") # stage III (alt) - 2.5D coupled dual-skin surface FIM (disabled; using Heat Method)
include("solve_heat.jl") # stage III (alt) - 2.5D coupled dual-skin heat method

include("tangent_projection.jl") # stage IV project to surface mesh per triangle and compute 2.5d local FOT per half thickness layer



# include("sparse_bricks.jl")
# using .SparseBrick


include("savefile.jl") #save / load functionality
include("exporter.jl") #stage V - export to different formats

include("viz.jl") #extra viz
include("gui.jl")

function (@main)(ARGS)
    @info "Starting FiberDist with $(Threads.nthreads()) threads"

    fig = main()
    display(fig)

    # Keep the process alive until the user closes the GLMakie window
    while isopen(fig.scene)
        sleep(0.05)
    end
    return 0
end



end # module FiberDist
