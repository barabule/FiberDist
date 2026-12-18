using FiberDist
using GeometryBasics
using StaticArrays

include("..//src/sparse_bricks.jl")
SB = SparseBrick


function test_sparse_bricks(;density = 500)
# density = 500

fn_mesh = "assets/plate_with_ribs_2.step"
# fn_mesh = joinpath(pkgdir(@__MODULE__), "assets", "plate_with_ribs_2.step")
sizes = FiberDist.estimate_cad_mesh_sizes(fn_mesh; diag_divisor = 100.0)
xmin, xmax, ymin, ymax, zmin, zmax = sizes.bounds
origin = Point3f(xmin, ymin, zmin)


SX, SY, SZ = abs(xmax- xmin), abs(ymax - ymin), abs(zmax - zmin)
dx = hypot(SX, SY, SZ) / density
grid = ceil.(Int, (SX, SY, SZ)./dx)

md = FiberDist.load_step_mesh_as_surface(
    fn_mesh;
    target_element_size = sizes.target_element_size,
    min_curvature_size = sizes.min_curvature_size,
    min_circle_points = 12,
)

brick = SB.build_sparse_bricks(
    md,
    origin,
    dx,
    grid
)


return (;mesh = md,
        brick,
        sizes,)


end