
#!/usr/bin/env python3
"""Run beside Model/ on trusted simulation folders. Imports saved Python models."""
import csv
import os
import re
import runpy
import sys
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
REVERSE_PHOTONS = True  # Original split_op_Saeed estimator used fft for photons.
THRESHOLD = 0.02
FIT = (0.05, 0.80)


def settings(folder):
    result = {}
    source = folder / 'input.txt'
    if source.exists():
        for line in source.read_text().splitlines():
            key, sep, value = line.partition('#')[0].partition('=')
            if sep:
                result[key.strip().lstrip('$')] = value.strip()
    return result


def parameters(path, cfg):
    # Match the model in the actual filename, including optional worker IDs.
    models = {p.stem: p for base in (ROOT/'Model', path.parent)
              for p in base.glob('*.py')}
    stem = re.sub(r'-[0-9]+$', '', path.stem)
    name = max((m for m in models if stem.endswith('-'+m)), key=len,
               default=cfg.get('Model', 'polaritonmod'))
    source = models.get(name)
    if source is None:
        raise ValueError(f'Missing {name}.py')
    if source.parent != path.parent:
        print(f'WARNING {path.name}: using current Model/{name}.py, verify spacing.')
    # The model plots Systemsetup.png when imported. Isolate that side effect.
    cwd, oldpath = Path.cwd(), sys.path[:]
    with tempfile.TemporaryDirectory() as tmp:
        try:
            sys.path[:0] = [str(source.parent), str(ROOT/'Model')]
            os.chdir(tmp)
            p = runpy.run_path(str(source))['parameters']()
        finally:
            os.chdir(cwd)
            sys.path[:] = oldpath
            plt.close('all')
    n = int(cfg.get('Nsite', p.Nsite))
    if int(cfg.get('Nlayer', getattr(p, 'Nlayer', 1))) != 1:
        raise ValueError('Expected one layer')
    # Numeric input overrides use model units (atomic units).
    spacing = float(cfg.get('a', p.a)) / float(cfg.get('Å', p.Å)) / 1e4
    return n, spacing, float(cfg.get('ps', p.ps)), source.relative_to(ROOT)


def analyze(path, cfg):
    n, dx, ps, model = parameters(path, cfg)
    raw = np.loadtxt(path, dtype=complex, ndmin=2)
    if raw.shape[0] == 2*n+1:
        raw = raw.T
    if raw.shape[1] != 2*n+1 or not raw.size:
        raise ValueError(f'Expected time and {2*n} populations, got {raw.shape}')
    time = raw[:, 0].real / ps
    if np.any(np.diff(time) <= 0):
        raise ValueError('Expected increasing times')
    pos = np.empty(len(time))
    reverse = (-np.arange(n)) % n
    for i, row in enumerate(raw):
        if not np.isfinite(row).all() or np.max(abs(row.imag)) > 1e-10:
            raise ValueError(f'Invalid populations or time at sample {i}')
        ex, ph = row.real[1:n+1], row.real[n+1:]
        if REVERSE_PHOTONS:
            ph = ph[reverse]
        hits = np.flatnonzero(np.cumsum(ex + ph) >= THRESHOLD)
        if not hits.size:
            raise ValueError(f'Below threshold at sample {i}')
        pos[i] = hits[0] * dx
    fit = slice(*(int(f*len(time)) for f in FIT))
    t, y = time[fit], pos[fit]
    if len(t) < 2:
        raise ValueError('Too few fit samples')
    slope, b = np.polyfit(t, y, 1) if np.ptp(y) else (0., y[0])
    pred = b + slope*t
    nz = t != 0
    err = np.mean(abs((pred-y)[nz]/t[nz]))/abs(slope) if slope else np.nan
    info = [str(path.relative_to(ROOT)), str(model), n, dx, t[0], t[-1],
            slope, abs(slope), b, err]
    return info, time.copy(), pos, t.copy(), pred


def main():
    runs = []
    folders = sorted((p for p in ROOT.glob('output*') if p.is_dir()
                      and (p.name == 'output' or p.name.startswith('output_'))),
                     key=lambda p: re.sub(r'\d+', lambda m: m[0].zfill(12), p.name))
    for folder in folders:
        cfg = settings(folder)
        for path in sorted(folder.glob('*.txt')):
            name = path.stem.lower()
            if name == 'input' or name.startswith('kspace') or name.endswith('-k'):
                continue
            try:
                runs.append(analyze(path, cfg))
            except Exception as e:
                print(f'SKIPPED {folder.name}/{path.name}: {e}', file=sys.stderr)
    if not runs:
        raise SystemExit('No usable real-space files in output or output_* folders.')
    with (ROOT/'wavefront_slopes.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['file','model','sites','spacing_um','fit_start_ps','fit_end_ps',
                         'slope_um_per_ps','speed_um_per_ps','intercept_um','relative_error'])
        writer.writerows(r[0] for r in runs)
    fig, ax = plt.subplots(figsize=(9, max(5, .28*len(runs)+1)))
    colors = plt.get_cmap('tab10' if len(runs)<=10 else 'turbo')
    for i, (info, time, pos, t, pred) in enumerate(runs):
        color = colors(i if len(runs)<=10 else i/(len(runs)-1))
        label = f'{info[0][:-4]}  {info[6]:+.5g} µm/ps'
        print(label)
        ax.plot(time, pos, color=color, alpha=.60, lw=1.3)
        ax.plot(t, pred, '--', color=color, lw=2, label=label)
    ax.set(xlabel='Time (ps)', ylabel='Left wavefront position (µm)',
           title=f'{THRESHOLD:.0%} wavefront (solid) and linear fits (dashed)')
    ax.grid(alpha=.18)
    ax.legend(title='File and signed slope', loc='center left',
              bbox_to_anchor=(1, .5), fontsize=8, frameon=False)
    fig.savefig(ROOT/'wavefront_comparison.png', dpi=220, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    main()
