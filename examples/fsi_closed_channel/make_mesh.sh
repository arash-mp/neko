#!/bin/sh
# Small version of the Xu-Peet Section 6 channel: fluid 4pi x 2 x 2pi with
# 12 x 10 x 6 elements, solid layer 4pi x 0.2 x 2pi with 12 x 2 x 6 on top.
# Periodic in x and z. Zones: 3 = lower y face, 4 = upper y face.
set -e
LX=12.566370614359172
LZ=6.283185307179586
genmeshbox 0 $LX -1 1 0 $LZ 12 10 6 .true. .false. .true. uniform y_dist.csv uniform
mv box.nmsh fluid.nmsh
genmeshbox 0 $LX 1 1.2 0 $LZ 12 2 6 .true. .false. .true.
mv box.nmsh solid.nmsh
