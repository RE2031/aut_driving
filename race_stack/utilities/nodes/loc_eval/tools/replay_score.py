"""Score replay runs from loc_eval's sample CSV (aligned errors of the 'pf' stream).

usage: python3 replay_score.py /tmp/replay/<run> [/tmp/replay/<run> ...]
Prints per run: samples, heading / lateral / position error (p50, p95, max) and the share
of samples more than 0.5 m off ("lost"), plus when the PF was first lost.
"""
import csv
import glob
import json
import os
import sys

import numpy as np


def score(d):
    f = sorted(x for x in glob.glob(os.path.join(d, 'loc_eval_*.csv')) if not x.endswith('_phantoms.csv'))
    if not f:
        return None
    rows = [r for r in csv.DictReader(open(f[-1])) if r['stream'] == 'pf' and r['pos_al']]
    if not rows:
        return None
    t = np.array([float(r['t']) for r in rows]); t -= t[0]
    h = np.abs([float(r['head_al_deg']) for r in rows])
    lat = np.abs([float(r['lat_al']) for r in rows])
    pos = np.array([float(r['pos_al']) for r in rows])
    lost = np.flatnonzero(pos > 0.5)
    meta = {}
    if os.path.exists(os.path.join(d, 'meta.json')):
        meta = json.load(open(os.path.join(d, 'meta.json')))
    return {'run': os.path.basename(d), 'noise': meta.get('noise'), 'pf': meta.get('pf_overrides'),
            'n': len(rows), 'dur': float(t[-1]),
            'head50': float(np.median(h)), 'head95': float(np.percentile(h, 95)),
            'lat95': float(np.percentile(lat, 95)), 'pos95': float(np.percentile(pos, 95)),
            'posmax': float(pos.max()), 'lost': float(np.mean(pos > 0.5)),
            'first_lost': float(t[lost[0]]) if lost.size else None}


def main():
    for d in sys.argv[1:]:
        s = score(d)
        if s is None:
            print(f'{os.path.basename(d)}: no PF samples'); continue
        fl = f"first lost at {s['first_lost']:.1f} s" if s['first_lost'] is not None else 'never lost'
        print(f"{s['run']:22s} noise {s['noise'] or '-':6s} {s['pf'] or '':26s} | {s['dur']:5.1f} s | "
              f"head p50 {s['head50']:5.2f} p95 {s['head95']:6.2f} deg | lat p95 {s['lat95']:.3f} m | "
              f"pos p95 {s['pos95']:.3f} max {s['posmax']:.2f} m | lost {100 * s['lost']:3.0f}% ({fl})")


if __name__ == '__main__':
    main()
