#!/bin/sh
# Fluid box 2 x 2 x 2 and solid lid 2 x 0.2 x 2 on top, periodic in x and z.
# Zones: 3 = lower y face, 4 = upper y face.
set -e
genmeshbox 0 2 -1 1 0 2 4 4 4 .true. .false. .true.
mv box.nmsh fluid.nmsh
genmeshbox 0 2 1 1.2 0 2 4 2 4 .true. .false. .true.
mv box.nmsh solid.nmsh
