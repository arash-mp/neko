# fsi_closed_channel: periodic channel with a compliant wall

Test of `fluid.fsi.volume_constraint` in a flow: a small version of the
turbulent channel over a hyperelastic wall of Xu and Peet (Section 6).
Fluid 4 pi x 2 x 2 pi, periodic in x and z, rigid lower wall, compliant
upper wall (St. Venant-Kirchhoff layer of thickness 0.2, clamped on top),
constant flow rate, Re = 2800. Mesh 12 x 10 x 6 fluid and 12 x 2 x 6 solid
elements, polynomial order 4.

Nothing enters or leaves the fluid, so its volume cannot change. There is
no exact solution for the flow. The check is the volume, and the
comparison with the reference run.

## Run

    ./make_mesh.sh        # optional, the meshes are included
    ./run.sh              # rigid precursor to t = 2, then 400 coupled steps
    python3 validate.py   # reads FSI_flexible_results.csv

`run.sh` uses 4 ranks. The rigid run writes `rigid/field0.f00001`, which is
the initial condition of `channel_fsi.case`. `validate.py` checks the
volume and the convergence, prints the difference to the reference run and
writes `closed_channel.png`.

## Reference (4 ranks, CPU, 400 coupled steps)

| quantity | with the constraint | without |
|---|---|---|
| fluid volume, max relative error | 5.4e-9 | 7.1e-4 |
| sub-iterations per step | 13.0 | 13.0 |
| p0 | -0.046 to 0.007 | not used |

Without the constraint the volume follows the mean pressure on the wall,
which Neko leaves undetermined. With it, p0 takes the place of that mean.
The flow is in transition, so a run on another machine or with other
solver settings differs slowly from the reference. That difference is
printed but is not a pass criterion.

Files in `reference/`: results with and without the constraint, and the
plot of the reference run.

## References

U. Kuettler, C. Foerster, W. A. Wall, A solution for the incompressibility
dilemma in partitioned fluid-structure interaction with pure Dirichlet fluid
domains, Computational Mechanics 38 (2006) 417-429.

Y. Xu, Y. T. Peet, Verification and convergence study of a spectral-element
numerical methodology for fluid-structure interaction, Journal of
Computational Physics: X 10 (2021).
