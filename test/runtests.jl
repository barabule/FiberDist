

using Test
using BenchmarkTools
using Statistics

import FiberDist as FD
const GeometryBasics = FD.GeometryBasics
const StaticArrays   = FD.StaticArrays
using .GeometryBasics
using .StaticArrays
import .FD.LinearAlgebra:norm, cross, dot

@testset "Mesh" verbose = true begin
include("testset_import.jl")
include("benchmark_test.jl")
end

