# fsi_inflow_box: box with a prescribed inflow and a flexible lid

Exact test of `fluid.fsi.volume_constraint` for a fluid with an inflow and
no outflow (the "balloon" situation of Kuettler, Foerster and Wall).

Same box as `fsi_closed_box` (2 x 2 x 2, periodic in x and z, linear elastic
lid of thickness 0.2 clamped on its upper side), but the bottom is an inlet
with the uniform velocity V(t) = 0.001 (1 - cos(2 pi t / 0.8)). There is no
body force.

Exact solution: all the fluid that enters has to be taken up by the lid, so
the interface moves with g(t) = int V dt and the fluid volume is
8 + 4 g(t). The layer is a bar with a prescribed end displacement. The
formulas, also for p0, are in `validate.py`. The code is not told the inflow
rate: it integrates the boundary velocity itself.

## Run

    ./make_mesh.sh                        # optional, the meshes are included
    mpirun -np 4 neko inflow_box.case
    python3 validate.py                   # reads FSI_flexible_results.csv

`validate.py` prints the errors against the exact solution with a pass
limit for each, the difference to the reference run, and writes
`inflow_box.png`.

## Reference (4 ranks, CPU, 400 steps, 4.3 sub-iterations per step)

| quantity | largest exact value | error with the constraint | without |
|---|---|---|---|
| interface displacement | 8.73e-4 | 4.3e-9 | 8.1e-4 |
| mid-layer displacement | 4.53e-4 | 8.0e-8 | 4.7e-4 |
| uniform pressure p0 | 4.34e-2 | 8.6e-5 | (p0 = 0) |
| fluid volume (growth 3.49e-3) | | 1.6e-8 | 3.2e-3 |

With twice the time step (0.005) the interface and volume errors are four
times larger (1.7e-8 and 6.5e-8): second order in time.

Files in `reference/`: results with and without the constraint, and the
plot of the reference run.

## Reference

U. Kuettler, C. Foerster, W. A. Wall, A solution for the incompressibility
dilemma in partitioned fluid-structure interaction with pure Dirichlet fluid
domains, Computational Mechanics 38 (2006) 417-429.
