#!/bin/bash
# Fluid + compliant-layer meshes for the turbulent channel (Re_tau 180, 395).
# Layout as in esteghamatian_channel/make_mesh.sh: fluid y in [-1, 1],
# compliant layer on TOP, y in [1, 1 + LE]. Periodic in x and z.
# Zones (genmeshbox): 1 x-, 2 x+, 3 y-, 4 y+, 5 z-, 6 z+, so the interface is
# zone 4 of the fluid and zone 3 of the solid; the rigid backing of the layer
# is zone 4 of the solid.
# x and z: uniform elements, solid uses the fluid's NX and NZ (matching
# interface nodes).
# Fluid y element boundaries (tanh mapping), s uniform in [0, 1]:
#   y = tanh(BETA (2 s - 1)) / tanh(BETA)
# Solid y element boundaries: NYS elements, geometric with ratio RATIO,
# finest at the interface (y = 1), coarsest at the backing (y = 1 + LE).
# All arguments are required, no defaults.
# Usage: ./make_channel_mesh.sh NAME LX LZ NX NY NZ BETA LE NYS RATIO
set -e

GENMESHBOX_PATH="../../../bin/genmeshbox"

if [ $# -ne 10 ]; then
  echo "usage: $0 NAME LX LZ NX NY NZ BETA LE NYS RATIO"; exit 1
fi
NAME=$1; LX=$2; LZ=$3; NX=$4; NY=$5; NZ=$6; BETA=$7; LE=$8; NYS=$9; RATIO=${10}
if [ $((NY % 2)) -ne 0 ]; then echo "NY must be even (element face on the centreline)"; exit 1; fi

awk -v n=$NY -v b=$BETA 'function tanh(a){return (exp(2*a)-1)/(exp(2*a)+1)}
BEGIN{if(b<=0){print "BETA must be > 0" > "/dev/stderr"; exit 1}
  for(i=0;i<=n;i++){v=tanh(b*(2*i/n-1))/tanh(b);
  if(i==0)v=-1; if(i==n)v=1; if(2*i==n)v=0;
  printf("%s%.15f",(i?", ":""),v)}; printf("\n")}' > y_fluid_$NAME.csv

awk -v n=$NYS -v r=$RATIO -v le=$LE 'BEGIN{
  if(r<=1 || le<=0){print "RATIO must be > 1 and LE > 0" > "/dev/stderr"; exit 1}
  h=le*(r-1)/(r^n-1); y=1; printf("%.15f",y);
  for(i=1;i<=n;i++){y+=h; h*=r; if(i==n)y=1+le; printf(", %.15f",y)}; printf("\n")}' > y_solid_$NAME.csv

YTOP=$(awk -v le=$LE 'BEGIN{printf("%.15f",1+le)}')
${GENMESHBOX_PATH} 0 $LX -1 1 0 $LZ $NX $NY $NZ .true. .false. .true. uniform y_fluid_$NAME.csv uniform
mv box.nmsh fluid_$NAME.nmsh
${GENMESHBOX_PATH} 0 $LX 1 $YTOP 0 $LZ $NX $NYS $NZ .true. .false. .true. uniform y_solid_$NAME.csv uniform
mv box.nmsh solid_$NAME.nmsh
echo "fluid_$NAME.nmsh: $((NX * NY * NZ)) elements, solid_$NAME.nmsh: $((NX * NYS * NZ)) elements"

