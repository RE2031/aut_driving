#!/usr/bin/env python3
"""Cut each chosen run at the end of its scored session and join them into final_demo.mp4.

usage: concat.py OUT.mp4 RUN_DIR [RUN_DIR ...]   (in order: 1, 3, 5 obstacles)
Each RUN_DIR holds demo.mp4, rec.log (start_epoch) and race_result/race_result_*.json.
Score per run (evaluation rule): highest lap count = laps of the longest crash-free session
(at most session_max_laps), best lap = best lap inside that session.
A clip ends 3 s after that session's last lap, or at the race time limit, whichever is first.
Before each clip a 2 s title card. Prints the numbers for the README / slides.
"""
import sys, glob, json
import numpy as np, cv2

FPS = 10.0
W, H = 1920, 1080


def score(r):
    best = None
    for s in r['sessions']:
        key = (min(s['lap_count'], r['session_max_laps']), -(s['best_lap'] or 1e9))
        if best is None or key > best[0]:
            best = (key, s)
    return best[1] if best else None


def card(lines):
    f = np.full((H, W, 3), 24, np.uint8)
    y = H // 2 - 60 * len(lines) // 2
    for i, (t, sc) in enumerate(lines):
        size, _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, sc, 3)
        cv2.putText(f, t, ((W - size[0]) // 2, y + i * 90), cv2.FONT_HERSHEY_SIMPLEX, sc,
                    (255, 255, 255), 3, cv2.LINE_AA)
    return f


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    rows = []
    for d in runs:
        r = json.load(open(sorted(glob.glob(d + '/race_result/race_result_*.json'))[0]))
        meta = json.load(open(d + '/meta.json'))
        start = float(open(d + '/rec.log').read().split('start_epoch')[1].split()[0])
        s = score(r)
        laps = [l for l in r['laps'] if l.get('session') == s['id'] and not l['partial']] if s else []
        # lap end times: race timing starts at timing_started_epoch, laps follow back to back
        # inside session 1; for a later session use the cumulative time of all laps before it
        t_end_race = r['timing_started_epoch'] - start + r['time_limit_s']
        if s:
            upto = [l for l in r['laps'] if l['lap'] <= s['last_lap']]
            t_end = r['timing_started_epoch'] - start + sum(l['time'] for l in upto) + 3.0
        else:
            t_end = t_end_race
        t_end = min(t_end, t_end_race + 1.0)
        n_obs = meta['num_obstacles']
        lap_count = min(s['lap_count'], r['session_max_laps']) if s else 0
        best = s['best_lap'] if s else None
        rows.append((n_obs, meta['seed'], lap_count, best, d, round(t_end, 1)))
        for _ in range(int(2 * FPS)):
            vw.write(card([(f'Obstacles {n_obs}   (seed {meta["seed"]})', 2.4),
                           (f'lap count {lap_count}   best lap {best:.2f} s' if best else 'lap count 0', 1.6)]))
        c = cv2.VideoCapture(d + '/demo.mp4')
        n = 0
        while n < t_end * FPS:
            ok, f = c.read()
            if not ok:
                break
            vw.write(f); n += 1
        c.release()
    vw.release()
    for n_obs, seed, lc, best, d, te in rows:
        print(f'obs{n_obs}  seed {seed}  highest_lap_count {lc}  best_lap_time {best}  clip {te}s  {d}')


if __name__ == '__main__':
    main()
