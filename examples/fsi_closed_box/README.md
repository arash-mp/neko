# fsi_closed_box: closed fluid box with a flexible lid

Exact test of `fluid.fsi.volume_constraint` for a fluid that nothing enters
or leaves.

A box of fluid at rest (2 x 2 x 2, periodic in x and z, rigid bottom) is
closed by a linear elastic layer of thickness 0.2, clamped on its upper
side. At t = 0 a body force in the solid pushes the layer toward the fluid.

Exact solution: the fluid is incompressible, so the interface does not
move. The layer is a bar fixed at both ends under a sudden load (period
2 h / c = 0.488), and the pressure on it is uniform, a triangle wave between
0 and 0.02 with mean rho b h / 2 = 0.01. Neko's pressure has zero mean, so
the whole pressure is the `uniform_pressure` p0. The formulas are in
`validate.py`.

## Run

    ./make_mesh.sh                        # optional, the meshes are included
    mpirun -np 4 neko closed_box.case
    python3 validate.py                   # reads FSI_flexible_results.csv

`validate.py` prints the errors against the exact solution with a pass
limit for each, the difference to the reference run, and writes
`closed_box.png`.

## Reference (4 ranks, CPU, 400 steps, 2.8 sub-iterations per step)

| quantity | exact | with the constraint | without |
|---|---|---|---|
| interface displacement, max | 0 | 7e-11 | 5.6e-4 |
| mid-layer displacement, max error | (max 1.49e-4) | 2.8e-6 | 3.8e-4 |
| mean pressure on the lid | 0.0100 | 0.0098 | 0 |
| fluid volume, relative error | 0 | 7e-15 | 3.0e-4 |

The remaining error with the constraint comes from the sudden load (kinks
in the exact solution). `fsi_inflow_box` has a smooth load and is the
sharper test. Set `volume_constraint` to false to see the failure (Neko
then writes a warning at start-up).

Files in `reference/`: results with and without the constraint, and the
plot of the reference run.

## Reference

U. Kuettler, C. Foerster, W. A. Wall, A solution for the incompressibility
dilemma in partitioned fluid-structure interaction with pure Dirichlet fluid
domains, Computational Mechanics 38 (2006) 417-429.
