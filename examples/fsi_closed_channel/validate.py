#!/usr/bin/env python3
"""Periodic channel with a compliant upper wall (no inflow, no outflow).

There is no exact solution for the flow. The exact statement is that the
fluid volume cannot change. The script checks that, compares the run with
the reference run, and writes closed_channel.png.

Usage: python3 validate.py [FSI_flexible_results.csv]
"""
import sys
import numpy as np

V0 = 2.0 * 12.566370614359172 * 6.283185307179586


def read(name):
    return np.genfromtxt(name, delimiter=',', names=True)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'FSI_flexible_results.csv'
    a = read(name)
    ref = read('reference/FSI_flexible_results.csv')
    off = read('reference/FSI_flexible_results_no_constraint.csv')
    dv = (a['fluid_volume'] - V0) / V0
    checks = [
        ('fluid volume, max relative error', np.abs(dv).max(), 1e-7),
        ('steps not converged', float((a['converged'] != 1).sum()), 0.5),
    ]
    print('%-46s %11s %11s' % ('quantity', 'value', 'limit'))
    ok = True
    for text, value, limit in checks:
        good = value <= limit
        ok = ok and good
        print('%-46s %11.3e %11.3e  %s' % (text, value, limit,
                                           'ok' if good else 'FAIL'))
    print('reference run without the constraint: volume error %.3e' %
          np.abs((off['fluid_volume'] - V0) / V0).max())
    print('sub-iterations per step: %.2f (reference %.2f)' %
          (a['sub_iterations'].mean(), ref['sub_iterations'].mean()))
    n = min(len(a), len(ref))
    print('difference to the reference run over %d steps (not a pass '
          'criterion, the flow is in transition): wall displacement %.2e '
          'of range %.2e, p0 %.2e of range %.2e' %
          (n, np.abs(a['disp_y_1'][:n] - ref['disp_y_1'][:n]).max(),
           np.ptp(ref['disp_y_1']),
           np.abs(a['uniform_pressure'][:n] -
                  ref['uniform_pressure'][:n]).max(),
           np.ptp(ref['uniform_pressure'])))
    print('RESULT:', 'PASS' if ok else 'FAIL')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cr, co, cg = '#257de0', '#f47230', '#222222'
    fig, ax = plt.subplots(3, 1, figsize=(8, 9.5), sharex=True)
    ax[0].plot(off['time'], (off['fluid_volume'] - V0) / V0, color=co, lw=2,
               label='reference run without the constraint')
    ax[0].plot(a['time'], dv, color=cr, lw=2, label='this run')
    ax[0].set_ylabel('(V - V0) / V0')
    ax[0].set_title('Fluid volume error', loc='left')
    ax[0].legend(frameon=False, loc='upper left')
    ax[1].plot(ref['time'], ref['disp_y_1'], color=cg, lw=1.2,
               label='reference run with the constraint')
    ax[1].plot(off['time'], off['disp_y_1'], color=co, lw=2,
               label='reference run without the constraint')
    ax[1].plot(a['time'][::8], a['disp_y_1'][::8], 'o', color=cr, ms=3,
               label='this run')
    ax[1].set_ylabel('u_y')
    ax[1].set_title('Wall displacement at the monitor point', loc='left')
    ax[1].legend(frameon=False, loc='upper left')
    ax[2].plot(ref['time'], ref['uniform_pressure'], color=cg, lw=1.2,
               label='reference run with the constraint')
    ax[2].plot(a['time'][::8], a['uniform_pressure'][::8], 'o', color=cr,
               ms=3, label='this run')
    ax[2].set_ylabel('p0')
    ax[2].set_xlabel('time after the start of the coupling')
    ax[2].set_title('Uniform pressure p0', loc='left')
    ax[2].legend(frameon=False, loc='lower left')
    for axis in ax:
        axis.grid(color='#e5e5e5', lw=0.8)
        axis.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig('closed_channel.png', dpi=130)
    print('plot written to closed_channel.png')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
