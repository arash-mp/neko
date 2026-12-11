#!/bin/sh
# Rigid-wall precursor to t = 2 (writes rigid/field0.f00001), then the
# coupled run started from it.
set -e
mkdir -p rigid
mpirun -np 4 neko channel_rigid.case > rigid.log
mpirun -np 4 neko channel_fsi.case > fsi.log
