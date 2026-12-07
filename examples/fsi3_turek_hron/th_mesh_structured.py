"""Block-structured fluid and solid meshes for the Turek-Hron channel
(cylinder + flag), with the same grid nodes on the flag surface.

Writes two Gmsh MSH 2.2 files, Nz elements thick in z. The z planes of the
element vertices are z_k = k*DZ/Nz (z_0 = 0 and z_Nz = DZ exactly); every
node on a plane is written with the same z value, in both meshes.

th_fluid.msh  20-node hexahedra. The cylinder is surrounded by an O-grid
              inside the square box [0.1, 0.3] x [0.1, 0.3]; everything else
              is a Cartesian grid. All grid lines that reach a wall end there
              (no irregular points on a wall), and the element sides on the
              cylinder are curved (second order), so the cylinder is not a
              polygon.
              Tags: 1 inlet, 2 outlet, 3 channel walls, 4 cylinder, 5 flag,
              6 back (z = 0), 7 front (z = DZ).
th_solid.msh  8-node hexahedra, the flag. Its grid lines are the ones of the
              fluid mesh on the flag surface, so with the same polynomial
              order the interface nodes of the two meshes coincide.
              Tags: 1 clamped end, 2 tip, 3 bottom, 4 top, 5 back, 6 front.

Usage:  python3 th_mesh_structured.py [refine] [Nz] [picture]
        refine (default 1.0) scales all cell counts in x and y,
        Nz (default 1) number of elements in z (spanwise),
        picture: base name of png pictures of the fluid grid (optional).
Then:   gmsh2nmsh th_fluid.msh --periodic=6:7
        gmsh2nmsh th_solid.msh
"""
import sys
import numpy as np

refine = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
NZ = int(sys.argv[2]) if len(sys.argv) > 2 else 1
if refine <= 0.0:
    sys.exit('refine must be positive, got %g' % refine)
if NZ < 1:
    sys.exit('Nz must be at least 1, got %d' % NZ)
out = 'th_fluid.msh'
out_solid = 'th_solid.msh'

# ---- geometry ------------------------------------------------------------
L, H = 2.5, 0.41            # channel
XC, YC, R = 0.2, 0.2, 0.05  # cylinder
YF0, YF1 = 0.19, 0.21       # flag bottom and top
XF = 0.6                    # flag tip
XB0, XB1 = 0.1, 0.3         # box of the O-grid, x
YB0, YB1 = 0.1, 0.3         # box of the O-grid, y
DZ = 0.02                   # thickness in z

# z of the element vertex planes and of the mid-height planes, computed once
# and written as they are, so all nodes on one plane share one z value
ZP = [k * DZ / NZ for k in range(NZ + 1)]
ZP[0], ZP[NZ] = 0.0, DZ
ZM = [0.5 * (ZP[l] + ZP[l + 1]) for l in range(NZ)]

# ---- resolution (number of cells; the element order comes from Neko) ------
def n(k):
    return max(1, int(round(k * refine)))

N_IN = n(4)     # x: inlet to box
N_BOX = n(8)    # x: across the box, also the arcs facing the channel walls
N_FLAG = n(12)  # x: flag between the box and the tip
N_WAKE = n(26)  # x: tip to outlet
N_LOW = n(4)    # y: lower wall to box
N_SIDE = n(5)   # y: box edge to flag surface, also half of the front arc
N_THICK = n(2)  # y: across the flag thickness
N_UP = n(4)     # y: box to upper wall
N_RAD = n(5)    # radial: cylinder to box

# Size ratio last cell / first cell of the graded directions
G_WALL = 2.5    # channel walls
G_FLAG = 2.5    # normal to the flag
G_RAD = 3.0     # normal to the cylinder
G_TIP = 2.0     # along the flag towards the tip
G_WAKE = 8.0    # wake, towards the outlet


def graded(a, b, ncell, ratio):
    """ncell cells from a to b, the last one `ratio` times the first."""
    if ncell == 1 or abs(ratio - 1.0) < 1e-12:
        return np.linspace(a, b, ncell + 1)
    q = ratio ** (1.0 / (ncell - 1))
    w = q ** np.arange(ncell)
    return a + (b - a) * np.concatenate(([0.0], np.cumsum(w))) / w.sum()


# ---- Cartesian grid lines ---------------------------------------------------
xs = np.concatenate((
    graded(0.0, XB0, N_IN, 1.0)[:-1],
    np.linspace(XB0, XB1, N_BOX + 1)[:-1],
    graded(XB1, XF, N_FLAG, 1.0 / G_TIP)[:-1],
    graded(XF, L, N_WAKE, G_WAKE)))
ys = np.concatenate((
    graded(0.0, YB0, N_LOW, G_WALL)[:-1],
    graded(YB0, YF0, N_SIDE, 1.0 / G_FLAG)[:-1],
    np.linspace(YF0, YF1, N_THICK + 1)[:-1],
    graded(YF1, YB1, N_SIDE, G_FLAG)[:-1],
    graded(YB1, H, N_UP, 1.0 / G_WALL)))

quads = []   # each: 8 points, 4 corners counter-clockwise then 4 mid-sides


def add_quad(c, m):
    quads.append(np.array(list(c) + list(m)))


for i in range(len(xs) - 1):
    for j in range(len(ys) - 1):
        x0, x1, y0, y1 = xs[i], xs[i + 1], ys[j], ys[j + 1]
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if XB0 < xm < XB1 and YB0 < ym < YB1:
            continue                      # O-grid region
        if XB1 < xm < XF and YF0 < ym < YF1:
            continue                      # flag
        add_quad([(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
                 [(xm, y0), (x1, ym), (xm, y1), (x0, ym)])

# ---- O-grid ---------------------------------------------------------------
TF = np.arcsin((YF1 - YC) / R)            # half angle of the flag root
QUART = 0.25 * np.pi
yb = ys[(ys > YB0 - 1e-12) & (ys < YB1 + 1e-12)]
xb = xs[(xs > XB0 - 1e-12) & (xs < XB1 + 1e-12)]


def front_angle(y):
    """Angle on the cylinder of the grid line that ends at height y on the
    box side: the flag root maps to the flag surfaces, the rest keeps the
    grading of y."""
    if y <= YF0:
        return -QUART + (y - YB0) / (YF0 - YB0) * (QUART - TF)
    if y >= YF1:
        return TF + (y - YF1) / (YB1 - YF1) * (QUART - TF)
    return (y - YC) / (YF1 - YC) * TF


# Box side points, counter-clockwise, with the angle of their grid line
sides = {
    'east': [((XB1, y), front_angle(y)) for y in yb],
    'north': [((x, YB1), QUART + (XB1 - x) / (XB1 - XB0) * 2 * QUART)
              for x in xb[::-1]],
    'west': [((XB0, y), np.pi - front_angle(y)) for y in yb[::-1]],
    'south': [((x, YB0), 5 * QUART + (x - XB0) / (XB1 - XB0) * 2 * QUART)
              for x in xb],
}
s_rad = graded(0.0, 1.0, N_RAD, G_RAD)


def ogrid_point(side_pt, theta, s):
    a = np.array([XC + R * np.cos(theta), YC + R * np.sin(theta)])
    return (1.0 - s) * a + s * np.array(side_pt)


for name, pts in sides.items():
    for k in range(len(pts) - 1):
        (b0, t0), (b1, t1) = pts[k], pts[k + 1]
        bm, tm = 0.5 * (np.array(b0) + np.array(b1)), 0.5 * (t0 + t1)
        if name == 'east' and YF0 - 1e-12 < bm[1] < YF1 + 1e-12:
            continue                      # flag root
        for r in range(N_RAD):
            s0, s1 = s_rad[r], s_rad[r + 1]
            sm = 0.5 * (s0 + s1)
            # corners counter-clockwise: inner t0, outer t0, outer t1, inner t1
            add_quad([ogrid_point(b0, t0, s0), ogrid_point(b0, t0, s1),
                      ogrid_point(b1, t1, s1), ogrid_point(b1, t1, s0)],
                     [ogrid_point(b0, t0, sm), ogrid_point(bm, tm, s1),
                      ogrid_point(b1, t1, sm), ogrid_point(bm, tm, s0)])

# ---- unique nodes, boundary edges -----------------------------------------
node_id, coords = {}, []


def nid(p):
    key = (round(float(p[0]), 9), round(float(p[1]), 9))
    if key not in node_id:
        node_id[key] = len(coords)
        coords.append((float(p[0]), float(p[1])))
    return node_id[key]


conn = [[nid(p) for p in q] for q in quads]
for c in conn:                            # counter-clockwise check
    p = [coords[i] for i in c[:4]]
    area = 0.5 * sum(p[i][0] * p[(i + 1) % 4][1] - p[(i + 1) % 4][0] * p[i][1]
                     for i in range(4))
    if area <= 0.0:
        sys.exit('element with non-positive area')

edge_count = {}
for c in conn:
    for e in range(4):
        key = c[4 + e]                    # a mid-side node identifies an edge
        edge_count.setdefault(key, []).append((c[e], c[(e + 1) % 4], key))


def boundary_tag(p):
    x, y = p
    tol = 1e-8
    if abs(x) < tol:
        return 1
    if abs(x - L) < tol:
        return 2
    if abs(y) < tol or abs(y - H) < tol:
        return 3
    if abs(np.hypot(x - XC, y - YC) - R) < tol:
        return 4
    on_flag = (abs(y - YF0) < tol or abs(y - YF1) < tol or abs(x - XF) < tol)
    if on_flag and x < XF + tol and YF0 - tol < y < YF1 + tol:
        return 5
    sys.exit('boundary edge at %g %g belongs to no boundary' % (x, y))


bnd = [(boundary_tag(coords[v[0][2]]), v[0]) for v in edge_count.values()
       if len(v) == 1]
if any(len(v) > 2 for v in edge_count.values()):
    sys.exit('an edge is shared by more than two elements')

# ---- extrude to Nz layers of 20-node hexahedra and write -------------------
N2 = len(coords)
corner = sorted({i for c in conn for i in c[:4]})
NC = len(corner)
# node numbers: planes z_0 .. z_Nz (N2 nodes each), then for each layer the
# mid-height nodes at the corners
cidx = {c: k for k, c in enumerate(corner)}


def pnode(i, k):                          # 2D node i on plane z_k
    return i + k * N2


def mnode(c, l):                          # corner c at mid-height of layer l
    return (NZ + 1) * N2 + l * NC + cidx[c]


nn = (NZ + 1) * N2 + NZ * NC

els = []
for l in range(NZ):
    for tag, (a, b, m) in bnd:
        # 8-node quad: corners, then mid-sides (0-1, 1-2, 2-3, 3-0)
        els.append((16, tag, [pnode(a, l), pnode(b, l), pnode(b, l + 1),
                              pnode(a, l + 1), pnode(m, l), mnode(b, l),
                              pnode(m, l + 1), mnode(a, l)]))
for l in range(NZ):
    for c in conn:
        c0, m0 = [pnode(i, l) for i in c[:4]], [pnode(i, l) for i in c[4:]]
        c1 = [pnode(i, l + 1) for i in c[:4]]
        m1 = [pnode(i, l + 1) for i in c[4:]]
        if l == 0:
            els.append((16, 6, c0[::-1] + [m0[2], m0[1], m0[0], m0[3]]))
        if l == NZ - 1:
            els.append((16, 7, c1 + m1))
        mz = [mnode(i, l) for i in c[:4]]
        # Gmsh 20-node hexahedron: 8 corners, then the mid-edge nodes in the
        # order 0-1, 0-3, 0-4, 1-2, 1-5, 2-3, 2-6, 3-7, 4-5, 4-7, 5-6, 6-7
        els.append((17, 1, c0 + c1 + [m0[0], m0[3], mz[0], m0[1], mz[1],
                                      m0[2], mz[2], mz[3], m1[0], m1[3],
                                      m1[1], m1[2]]))

with open(out, 'w') as f:
    f.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n%d\n' % nn)
    for k in range(NZ + 1):
        for i, (x, y) in enumerate(coords):
            f.write('%d %.16g %.16g %.16g\n' % (pnode(i, k) + 1, x, y,
                                                ZP[k]))
    for l in range(NZ):
        for c in corner:
            f.write('%d %.16g %.16g %.16g\n' % (mnode(c, l) + 1, *coords[c],
                                                ZM[l]))
    f.write('$EndNodes\n$Elements\n%d\n' % len(els))
    for k, (etype, tag, c) in enumerate(els):
        f.write('%d %d 2 %d %d %s\n' % (k + 1, etype, tag, tag,
                                        ' '.join(str(i + 1) for i in c)))
    f.write('$EndElements\n')

print('fluid elements %d x %d layers (O-grid %d per layer), nodes %d' %
      (len(conn), NZ, sum(len(p) - 1 for p in sides.values()) * N_RAD
       - N_THICK * N_RAD, nn))

# ---- solid: the flag, with the fluid grid lines on its surface -------------
XR = XC + R * np.cos(TF)                  # flag root on the cylinder
sx = np.concatenate((XR + s_rad * (XB1 - XR),
                     xs[(xs > XB1 + 1e-12) & (xs < XF + 1e-12)]))
sy = ys[(ys > YF0 - 1e-12) & (ys < YF1 + 1e-12)]
nsx, nsy = len(sx), len(sy)


def snode(i, j, k):
    return 1 + i + nsx * (j + nsy * k)


with open(out_solid, 'w') as f:
    f.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n%d\n'
            % ((NZ + 1) * nsx * nsy))
    for k in range(NZ + 1):               # same z planes as the fluid mesh
        for j in range(nsy):
            for i in range(nsx):
                f.write('%d %.16g %.16g %.16g\n' % (snode(i, j, k), sx[i],
                                                    sy[j], ZP[k]))
    sels = []
    for l in range(NZ):
        u = l + 1
        for j in range(nsy - 1):          # x faces, normals pointing outwards
            sels.append((3, 1, [snode(0, j, l), snode(0, j, u),
                                snode(0, j + 1, u), snode(0, j + 1, l)]))
            sels.append((3, 2, [snode(nsx - 1, j, l), snode(nsx - 1, j + 1, l),
                                snode(nsx - 1, j + 1, u),
                                snode(nsx - 1, j, u)]))
        for i in range(nsx - 1):
            sels.append((3, 3, [snode(i, 0, l), snode(i + 1, 0, l),
                                snode(i + 1, 0, u), snode(i, 0, u)]))
            sels.append((3, 4, [snode(i, nsy - 1, l), snode(i, nsy - 1, u),
                                snode(i + 1, nsy - 1, u),
                                snode(i + 1, nsy - 1, l)]))
            for j in range(nsy - 1):
                b = [snode(i, j, l), snode(i + 1, j, l),
                     snode(i + 1, j + 1, l), snode(i, j + 1, l)]
                t = [snode(i, j, u), snode(i + 1, j, u),
                     snode(i + 1, j + 1, u), snode(i, j + 1, u)]
                if l == 0:
                    sels.append((3, 5, b[::-1]))
                if l == NZ - 1:
                    sels.append((3, 6, t))
                sels.append((5, 1, b + t))
    f.write('$EndNodes\n$Elements\n%d\n' % len(sels))
    for k, (etype, tag, c) in enumerate(sels):
        f.write('%d %d 2 %d %d %s\n' % (k + 1, etype, tag, tag,
                                        ' '.join(str(i) for i in c)))
    f.write('$EndElements\n')
print('solid elements %d x %d x %d' % (nsx - 1, nsy - 1, NZ))

if len(sys.argv) > 3:                     # optional picture of the 2D grid
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def draw(ax):
        t = np.linspace(0.0, 1.0, 9)
        for c in conn:
            for e in range(4):
                p0, p1, pm = (np.array(coords[c[e]]),
                              np.array(coords[c[(e + 1) % 4]]),
                              np.array(coords[c[4 + e]]))
                # quadratic edge through the mid-side node
                xy = (np.outer((1 - t) * (1 - 2 * t), p0)
                      + np.outer(4 * t * (1 - t), pm)
                      + np.outer(t * (2 * t - 1), p1))
                ax.plot(xy[:, 0], xy[:, 1], color='#1f3b57', lw=0.5)
        ax.set_aspect('equal')

    base = sys.argv[3]
    for name, lim, size in (('full', (0, L, 0, H), (16, 3.4)),
                            ('body', (0.0, 0.8, 0, H), (13, 7)),
                            ('cylinder', (0.1, 0.36, 0.1, 0.3), (12, 9.5))):
        fig, ax = plt.subplots(figsize=size)
        draw(ax)
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        fig.tight_layout()
        fig.savefig('%s_%s.png' % (base, name), dpi=130)
        plt.close(fig)
