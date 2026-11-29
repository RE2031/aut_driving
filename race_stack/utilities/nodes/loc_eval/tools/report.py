"""Summarise a batch of run_trial.sh runs as one markdown report.

usage: python3 report.py /tmp/trials/<batch>            (every run dir under it)
       python3 report.py /tmp/trials/<batch> --csv out.csv

Per run: laps, best lap, collisions, phantom / stale obstacle share, detection of real
obstacles (detected / late / missed, closest first sighting), pose error the controller
saw, control loop health. Then one line per obstacle count, which is how the evaluation
ranks teams (lap count first, best lap as tie-break).
"""
import csv
import glob
import json
import os
import statistics as st
import sys


def load(path, pattern):
    files = sorted(glob.glob(os.path.join(path, pattern)))
    if not files:
        return None
    try:
        with open(files[-1]) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def run_row(d):
    meta = load(d, 'meta.json') or {}
    race = load(d, 'race_result_*.json') or {}
    ev = load(d, 'loc_eval_*[0-9].json') or load(d, 'loc_eval_*.json') or {}
    rtf = load(d, 'rtf.json') or []
    det = ev.get('detection') or {}
    ctl = ev.get('control') or {}
    drv = ev.get('drive') or {}
    coll = race.get('collisions') or {}
    ev_kind = [e.get('kind') or e.get('type') for e in race.get('collision_events', [])]
    return {
        'run': os.path.basename(d),
        'pose': meta.get('pose_source'), 'obs': meta.get('num_obstacles'), 'seed': meta.get('seed'),
        'commit': (meta.get('commit') or '') + ('*' if meta.get('dirty') not in (None, '0') else ''),
        'laps': race.get('laps_completed'), 'best': race.get('best_lap'),
        'coll': coll.get('total'), 'coll_kind': ','.join(k for k in ev_kind if k) or
        ('obstacle' if coll.get('obstacle') else 'wall' if coll.get('wall') else ''),
        'phantom_pct': None if ev.get('phantom_frac') is None else 100 * ev['phantom_frac'],
        'stale_pct': None if ev.get('stale_frac') is None else 100 * ev['stale_frac'],
        'passes': det.get('passes'), 'detected': det.get('detected'),
        'late': det.get('late'), 'missed': det.get('missed'),
        'first_seen_min': det.get('first_seen_min_m'),
        'head_p95': (drv.get('head_eff') or {}).get('p95'),
        'lat_p95': (drv.get('lat_eff') or {}).get('p95'),
        'drive_hz': ctl.get('drive_hz'), 'gap_p99_ms': ctl.get('gap_ms_p99'),
        'wiggle_deg': ctl.get('steer_wiggle_rms_deg'), 'reversals': ctl.get('steer_reversals_per_s'),
        'd_true_rms': ctl.get('d_true_rms'),
        'rtf_min': min((x['rtf'] for x in rtf), default=None),
        'drive_hz_min': min((x['drive_hz'] for x in rtf), default=None),
    }


def f(v, fmt='{:.2f}'):
    if v is None:
        return '-'
    return fmt.format(v) if isinstance(v, float) else str(v)


COLS = [('run', '{}'), ('pose', '{}'), ('obs', '{}'), ('seed', '{}'), ('laps', '{}'),
        ('best', '{:.2f}'), ('coll', '{}'), ('coll_kind', '{}'),
        ('phantom_pct', '{:.0f}'), ('stale_pct', '{:.0f}'),
        ('detected', '{}'), ('late', '{}'), ('missed', '{}'), ('first_seen_min', '{:.1f}'),
        ('head_p95', '{:.1f}'), ('lat_p95', '{:.2f}'),
        ('drive_hz', '{:.0f}'), ('drive_hz_min', '{}'), ('wiggle_deg', '{:.1f}'),
        ('reversals', '{:.0f}'), ('rtf_min', '{:.2f}'), ('commit', '{}')]


def main():
    root = sys.argv[1]
    dirs = sorted(d for d in glob.glob(os.path.join(root, '*')) if os.path.isdir(d))
    if not dirs and os.path.exists(os.path.join(root, 'meta.json')):
        dirs = [root]
    rows = [run_row(d) for d in dirs]

    print(f'# Batch report: {os.path.basename(os.path.abspath(root))}\n')
    print('| ' + ' | '.join(c for c, _ in COLS) + ' |')
    print('|' + '---|' * len(COLS))
    for r in rows:
        print('| ' + ' | '.join(f(r[c], fmt) for c, fmt in COLS) + ' |')

    print('\n## By obstacle count (evaluation view: lap count, then best lap)\n')
    print('| obs | runs | crashed | laps mean | laps min | best lap (best / median) '
          '| phantom % mean | missed | late |')
    print('|---|---|---|---|---|---|---|---|---|')
    for n in sorted({r['obs'] for r in rows if r['obs'] is not None}):
        g = [r for r in rows if r['obs'] == n]
        laps = [r['laps'] or 0 for r in g]
        bests = [r['best'] for r in g if r['best']]
        ph = [r['phantom_pct'] for r in g if r['phantom_pct'] is not None]
        print(f"| {n} | {len(g)} | {sum(1 for r in g if r['coll'])} | {st.mean(laps):.1f} | {min(laps)} | "
              f"{f(min(bests) if bests else None)} / {f(st.median(bests) if bests else None)} | "
              f"{f(st.mean(ph) if ph else None, '{:.0f}')} | "
              f"{sum(r['missed'] or 0 for r in g)} | {sum(r['late'] or 0 for r in g)} |")

    print('\ncolumns: phantom_pct = share of TSPC cycles (car moving) with an obstacle point '
          'away from every real obstacle; stale_pct = points of the previous lap\'s layout '
          'still in memory; detected/late/missed = real obstacles first seen >= 2 m ahead / '
          'closer / never before passing; head_p95, lat_p95 = pose error the controller saw '
          '(deg, m); rtf_min = slowest simulator second vs real time; commit * = uncommitted '
          'changes present.')

    if '--csv' in sys.argv:
        out = sys.argv[sys.argv.index('--csv') + 1]
        with open(out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
