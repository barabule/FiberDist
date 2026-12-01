# Intro
Mold filling approximation tool, useful to quickly estimate fiber orientations, weld lines etc. from a CAD or surface mesh (eg stl, obj) file.
It is not a substitute for a "proper" mold filling simulation (Cadmould, Moldflow etc), the usecase is for fast and interactive studies in the (pre-)design phase.

# Installation
The program can be installed as a Julia app via: "import Pgk; Pgk.Apps.add(path = "https://github.com/barabule/FiberDist.git")". Then you can launch it in the shell with "fiberdist". Make sure ~/.julia/bin is on your path.

# Method
Based on a Eikonal equation solver on a voxelization of the geometry, followed by a projection of the results (filltime + wallthickness) on the surface triangle centroids (2.5d semi-analytic approach). The filling time is proportional to the geodesic distance to the gates, hence the Eikonal equation. Local wall thickness is estimated on the voxel grid and influences the flow speed due to Hele-Shaw assumption v~ 4* t^2, where t is the local thickness.

Gates can be dragged over the mesh geometry(drag after gate highlights) and resized (drag up/down with Shift pressed).
Add / delete gates with 'a' and 'd' (last gate cannot be deleted).
After each drag the system is solved and the colormap of the fill time updates. This can also be animated with the bottom slider and play / pause button.

Geometry can be imported as CAD files (and surface meshed by Gmsh) or directly in a polygonal format (stl, ply, obj etc).
Both CAD and mesh geometries can be remeshed to obtain a better surface mesh. For optimal results the triangles should be fairly uniform (avoid skinny or excessively large tris). To keep processing times and memory usage in check also avoid excessively small triangles. For reference, approximately 5 triangles per rib heigth should be sufficient for reasonable results.

Voxelization resolution along the longest axis can be changed and inspeted in the voxelization panel. Aim to have at least 2-3 filled voxels on every rib, this is previewed in X/Y/Z directions in the interface.
In tests the voxel resolution could be increased over 1000 with some slowdowns (and increased memory usage).
There are 2 main drivers for performance:
    -voxel grid size
    -surface mesh size

The user can select the polymer, fiber type (GF or CF) and fiber weight fraction. This will influence the FOT distribution per thickness somewhat.

There is also a sampling sphere (pink color) that can be dragged across the mesh to view the FOT distribution over the complete thickness.

# Overlays
You can visualize the fill time, flow directions, weld lines and airtraps.
Wireframe is mainly for meshing / inspection purposes.

# IO
The user can at anytime save ad load a result set. This contains the mesh, mesh settings, voxel setting and gate placement. When loading the system is re-solved again.
For exporting there are mainly 2 ways:
    -VTU (Paraview) - preffered. This export pretty much everything needed for FEA mapping, with both per face and per vertex data. This dataset can be viewed in Paraview.
    -CSV text. This one is just a CSV list of centroid points and full fiber orientation tensor for each face and layer (wall to core)


Coded with the help of Gemini
