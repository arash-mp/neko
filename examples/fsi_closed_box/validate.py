#!/usr/bin/env python3
"""Closed box with a flexible lid under a sudden body force.

Compares a Neko run (FSI_flexible_results.csv) with the exact solution and
with the reference run, prints the errors and writes closed_box.png.

Usage: python3 validate.py [FSI_flexible_results.csv]

Exact solution: the fluid is incompressible and closed, so the interface
cannot move. The lid (thickness h, P-wave modulus M, density rho, clamped on
top) is then a bar fixed at both ends under the step load rho * b:
  u(s, t) = -sum_{n odd} 4 b / (n pi w_n^2) (1 - cos(w_n t)) sin(n pi s / h),
  w_n = n pi c / h,  c = sqrt(M / rho),  s = distance from the interface.
The pressure on the lid is uniform, p(t) = -M du/ds(0, t): a triangle wave
between 0 and 2 * (rho b h / 2) with period 2 h / c.
"""
import sys
import numpy as np

rho, E, nu, h, b = 10.0, 5.0, 0.3, 0.2, 0.01
M = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
c = np.sqrt(M / rho)
V0 = 8.0


def exact(t, s, nmax=4001):
    u = np.zeros_like(t)
    p = np.zeros_like(t)
    for n in range(1, nmax, 2):
        w = n * np.pi * c / h
        q = 4 * b / (n * np.pi) / w**2 * (1 - np.cos(w * t))
        u -= q * np.sin(n * np.pi * s / h)
        p += M * q * n * np.pi / h
    return u, p


def read(name):
    return np.genfromtxt(name, delimiter=',', names=True)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'FSI_flexible_results.csv'
    a = read(name)
    ref = read('reference/FSI_flexible_results.csv')
    t = a['time']
    um, p = exact(t, 0.1)
    checks = [
        ('interface displacement, max |u_y| (exact 0)',
         np.abs(a['disp_y_1']).max(), 1e-8),
        ('mid-layer displacement, max error',
         np.abs(a['disp_y_2'] - um).max(), 5e-6),
        ('uniform pressure p0, max error',
         np.abs(a['uniform_pressure'] - p).max(), 2e-3),
        ('fluid volume, max relative error',
         np.abs(a['fluid_volume'] - V0).max() / V0, 1e-10),
        ('steps not converged', float((a['converged'] != 1).sum()), 0.5),
    ]
    print('%-46s %11s %11s' % ('quantity', 'value', 'limit'))
    ok = True
    for text, value, limit in checks:
        good = value <= limit
        ok = ok and good
        print('%-46s %11.3e %11.3e  %s' % (text, value, limit,
                                           'ok' if good else 'FAIL'))
    print('largest exact values: mid-layer %.3e, pressure %.3e' %
          (np.abs(um).max(), p.max()))
    if len(ref) == len(a):
        print('difference to the reference run: mid-layer %.2e, p0 %.2e' %
              (np.abs(a['disp_y_2'] - ref['disp_y_2']).max(),
               np.abs(a['uniform_pressure'] - ref['uniform_pressure']).max()))
    print('RESULT:', 'PASS' if ok else 'FAIL')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    off = read('reference/FSI_flexible_results_no_constraint.csv')
    te = np.linspace(0, t.max(), 2001)
    ce, cr, co = '#222222', '#257de0', '#f47230'
    fig, ax = plt.subplots(3, 1, figsize=(8, 9.5), sharex=True)
    for axis, s, col, title in (
            (ax[0], 0.0, 'disp_y_1', 'Displacement of the interface'),
            (ax[1], 0.1, 'disp_y_2',
             'Displacement in the middle of the solid layer')):
        axis.plot(te, exact(te, s)[0], color=ce, lw=1.2, label='exact')
        axis.plot(off['time'], off[col], color=co, lw=2,
                  label='reference run without the constraint')
        axis.plot(t[::8], a[col][::8], 'o', color=cr, ms=4, label='this run')
        axis.set_ylabel('u_y')
        axis.set_title(title, loc='left')
    ax[0].legend(frameon=False, loc='lower left')
    ax[2].plot(te, exact(te, 0.0)[1], color=ce, lw=1.2, label='exact')
    ax[2].plot(t[::4], a['uniform_pressure'][::4], 'o', color=cr, ms=4,
               label='this run, p0')
    ax[2].set_ylabel('pressure')
    ax[2].set_xlabel('time')
    ax[2].set_title('Uniform pressure on the lid', loc='left')
    ax[2].legend(frameon=False, loc='upper right')
    for axis in ax:
        axis.grid(color='#e5e5e5', lw=0.8)
        axis.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig('closed_box.png', dpi=130)
    print('plot written to closed_box.png')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
