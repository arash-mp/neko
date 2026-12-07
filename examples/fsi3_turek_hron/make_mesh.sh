python3 th_mesh_structured.py 1.0        # writes th_fluid.msh and th_solid.msh
gmsh2nmsh th_fluid.msh --periodic=6:7
gmsh2nmsh th_solid.msh
