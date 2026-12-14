#!/usr/bin/env python3
"""Record the RViz window and the race_manager report window side by side into an mp4.

usage: rec.py OUT.mp4 SECONDS CAPTION [--fps 10]
Grabs each X window directly (XGetImage on the window, works under WSLg where the
root window cannot be grabbed). Frames are placed on wall-clock time, so the video
plays at real speed even if a grab is late. Stops after SECONDS or on SIGINT/SIGTERM.
"""
import argparse, signal, time
import numpy as np, cv2
from Xlib import display, X
import socket
from Xlib import xauth as _xa
# 2026-12-14: in a container the hostname differs from the one in the host's Xauthority,
# so python-xlib finds no cookie. Use the host name stored in the Xauthority file.
try:
    _local = [e[1] for e in _xa.Xauthority().entries if e[0] == _xa.FamilyLocal]
    if _local:
        socket.gethostname = lambda: _local[0].decode()
except Exception:
    pass

W, H = 1920, 1080
LEFT_W = 1180          # RViz column
RIGHT_X = LEFT_W + 10  # report column
RIGHT_W = W - RIGHT_X - 10

stop = False
def _stop(*_):
    global stop
    stop = True
signal.signal(signal.SIGINT, _stop)
signal.signal(signal.SIGTERM, _stop)


def find(d, pred):
    out = []
    def walk(w):
        try:
            name = w.get_wm_name()
            if isinstance(name, bytes):
                name = name.decode(errors='ignore')
        except Exception:
            name = None
        if name and pred(name):
            try:
                g = w.get_geometry()
                if g.width > 50 and g.height > 50:
                    out.append((g.width * g.height, w))
            except Exception:
                pass
        try:
            for c in w.query_tree().children:
                walk(c)
        except Exception:
            pass
    walk(d.screen().root)
    return max(out, key=lambda t: t[0])[1] if out else None


def grab(w):
    try:
        g = w.get_geometry()
        img = w.get_image(0, 0, g.width, g.height, X.ZPixmap, 0xffffffff)
        a = np.frombuffer(img.data, np.uint8)
        bpp = len(a) // (g.width * g.height)
        a = a[: g.width * g.height * bpp].reshape(g.height, g.width, bpp)
        return a[:, :, :3].copy()
    except Exception:
        return None


def fit(img, w, h):
    s = min(w / img.shape[1], h / img.shape[0])
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                      interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('seconds', type=float); ap.add_argument('caption')
    ap.add_argument('--fps', type=float, default=10.0)
    a = ap.parse_args()
    d = display.Display()
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (W, H))
    rviz = report = None
    last_r = last_p = None
    t0 = time.monotonic(); n = 0; last_find = -10
    print(f'start_epoch {time.time():.3f}', flush=True)
    while not stop and time.monotonic() - t0 < a.seconds:
        now = time.monotonic() - t0
        if (rviz is None or report is None) and now - last_find > 1.0:
            last_find = now
            rviz = rviz or find(d, lambda s: 'RViz' in s)
            report = report or find(d, lambda s: s.startswith('Figure') or 'race' in s.lower() and 'report' in s.lower())
        if rviz is not None:
            g = grab(rviz)
            last_r = g if g is not None else last_r
        if report is not None:
            g = grab(report)
            last_p = g if g is not None else last_p
        f = np.full((H, W, 3), 24, np.uint8)
        if last_r is not None:
            r = fit(last_r, LEFT_W, H)
            y = (H - r.shape[0]) // 2
            f[y:y + r.shape[0], :r.shape[1]] = r
        top = 70
        cv2.putText(f, a.caption, (RIGHT_X, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        if last_p is not None:
            p = fit(last_p, RIGHT_W, H - top - 10)
            f[top:top + p.shape[0], RIGHT_X:RIGHT_X + p.shape[1]] = p
        # place on wall-clock time: repeat the frame if we fell behind
        due = int((time.monotonic() - t0) * a.fps) + 1
        while n < due:
            vw.write(f); n += 1
        sleep = n / a.fps - (time.monotonic() - t0)
        if sleep > 0:
            time.sleep(sleep)
    vw.release()
    print(f'wrote {a.out}: {n} frames, {n / a.fps:.1f} s, rviz={rviz is not None} report={report is not None}')


if __name__ == '__main__':
    main()
