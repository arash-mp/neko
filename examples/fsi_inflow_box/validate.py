#!/usr/bin/env python3
"""Box with a prescribed inflow and a flexible lid, no outflow.

Compares a Neko run (FSI_flexible_results.csv) with the exact solution and
with the reference run, prints the errors and writes inflow_box.png.

Usage: python3 validate.py [FSI_flexible_results.csv]

Exact solution: the inflow velocity at the bottom is uniform,
V(t) = V0 (1 - cos(Om t)). The fluid is incompressible, so the interface
moves with g(t) = int V dt = V0 (t - sin(Om t) / Om) and the fluid volume is
V0_fluid + area * g(t). The lid (thickness h, P-wave modulus M, density rho,
clamped on top) is a bar with a prescribed end displacement:
  u(s, t) = g(t) (1 - s / h) + sum_n q_n(t) sin(n pi s / h),
  q_n = -(2 / (n pi)) V0 Om (sin(Om t) - Om / w_n sin(w_n t)) / (w_n^2 - Om^2),
  w_n = n pi c / h,  c = sqrt(M / rho),  s = distance from the interface.
The pressure on the lid is -M du/ds(0, t). The fluid pressure of Neko has
zero mean and is -rho_f V'(t) H / 2 at the lid (uniform acceleration of the
fluid column of height H), so p0 = -M du/ds(0, t) + rho_f V'(t) H / 2.
"""
import sys
import numpy as np

rho, E, nu, h = 10.0, 5.0, 0.3, 0.2
rho_f, H, area = 1.0, 2.0, 4.0
V0, Om = 1.0e-3, 2 * np.pi / 0.8
M = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
c = np.sqrt(M / rho)


def exact(t, s, nmax=20000):
    g = V0 * (t - np.sin(Om * t) / Om)
    u = g * (1 - s / h)
    dus = -g / h
    for n in range(1, nmax):
        w = n * np.pi * c / h
        q = -(2 / (n * np.pi)) * V0 * Om * \
            (np.sin(Om * t) - Om / w * np.sin(w * t)) / (w**2 - Om**2)
        u = u + q * np.sin(n * np.pi * s / h)
        dus = dus + q * n * np.pi / h
    p0 = -M * dus + rho_f * V0 * Om * np.sin(Om * t) * H / 2
    return u, p0, H * area + area * g


def read(name):
    return np.genfromtxt(name, delimiter=',', names=True)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'FSI_flexible_results.csv'
    a = read(name)
    ref = read('reference/FSI_flexible_results.csv')
    t = a['time']
    ui, p0, vol = exact(t, 0.0)
    um = exact(t, 0.1)[0]
    checks = [
        ('interface displacement, max error',
         np.abs(a['disp_y_1'] - ui).max(), 1e-7),
        ('mid-layer displacement, max error',
         np.abs(a['disp_y_2'] - um).max(), 5e-7),
        ('uniform pressure p0, max error',
         np.abs(a['uniform_pressure'] - p0).max(), 5e-4),
        ('fluid volume, max error',
         np.abs(a['fluid_volume'] - vol).max(), 1e-6),
        ('steps not converged', float((a['converged'] != 1).sum()), 0.5),
    ]
    print('%-46s %11s %11s' % ('quantity', 'value', 'limit'))
    ok = True
    for text, value, limit in checks:
        good = value <= limit
        ok = ok and good
        print('%-46s %11.3e %11.3e  %s' % (text, value, limit,
                                           'ok' if good else 'FAIL'))
    print('largest exact values: interface %.3e, mid-layer %.3e, p0 %.3e, '
          'volume growth %.3e' % (np.abs(ui).max(), np.abs(um).max(),
                                  np.abs(p0).max(), vol.max() - H * area))
    if len(ref) == len(a):
        print('difference to the reference run: interface %.2e, p0 %.2e' %
              (np.abs(a['disp_y_1'] - ref['disp_y_1']).max(),
               np.abs(a['uniform_pressure'] - ref['uniform_pressure']).max()))
    print('RESULT:', 'PASS' if ok else 'FAIL')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    off = read('reference/FSI_flexible_results_no_constraint.csv')
    te = np.linspace(0, t.max(), 801)
    ue, pe, ve = exact(te, 0.0)
    ce, cr, co = '#222222', '#257de0', '#f47230'
    fig, ax = plt.subplots(3, 1, figsize=(8, 9.5), sharex=True)
    ax[0].plot(te, ue, color=ce, lw=1.2, label='exact')
    ax[0].plot(off['time'], off['disp_y_1'], color=co, lw=2,
               label='reference run without the constraint')
    ax[0].plot(t[::8], a['disp_y_1'][::8], 'o', color=cr, ms=4,
               label='this run')
    ax[0].set_ylabel('u_y')
    ax[0].set_title('Displacement of the interface', loc='left')
    ax[0].legend(frameon=False, loc='upper left')
    ax[1].plot(te, ve, color=ce, lw=1.2)
    ax[1].plot(off['time'], off['fluid_volume'], color=co, lw=2)
    ax[1].plot(t[::8], a['fluid_volume'][::8], 'o', color=cr, ms=4)
    ax[1].ticklabel_format(useOffset=False)
    ax[1].set_ylabel('volume')
    ax[1].set_title('Fluid volume', loc='left')
    ax[2].plot(te, pe, color=ce, lw=1.2, label='exact')
    ax[2].plot(t[::4], a['uniform_pressure'][::4], 'o', color=cr, ms=4,
               label='this run, p0')
    ax[2].set_ylabel('pressure')
    ax[2].set_xlabel('time')
    ax[2].set_title('Uniform pressure p0', loc='left')
    ax[2].legend(frameon=False, loc='upper left')
    for axis in ax:
        axis.grid(color='#e5e5e5', lw=0.8)
        axis.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig('inflow_box.png', dpi=130)
    print('plot written to inflow_box.png')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
