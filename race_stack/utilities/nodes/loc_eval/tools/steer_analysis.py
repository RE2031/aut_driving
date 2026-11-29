"""Where does the steering oscillation come from?

Reads a bag recorded with BAG=1 (needs /tspc/debug_steer, /car_state/odom_GT) and
breaks the command down along TSPC's steering chain:

    Stanley terms (ff, us, head_term, lat_term) -> path_steer
      -> safety layer (keep path steer / candidate 0 / other fan candidate) -> steer_mpc
      -> low-pass -> rate limit -> steer_cmd (sent)

For every signal it reports how often its direction reverses per second and the rms of
its high-frequency part (signal minus a 0.5 s moving average). The stage where the
reversals first appear is where the oscillation is made. It also reports how often the
rate limit clips the command, how often the safety branch changes, the dominant
frequency of steer_cmd, and whether the CAR wobbles (high-pass of GT yaw rate) or
only the command does.

usage (in the container):
    source /opt/ros/humble/setup.bash
    python3 steer_analysis.py /tmp/trials/<run>/bag [--mode follow|avoid|all]
"""
import math
import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

FIELDS_V1 = ('v', 'mode', 'tracker', 'safety', 'path_steer', 'steer_mpc', 'steer_lpf', 'steer_cmd',
             'rate_limited', 'dt', 'ff', 'us', 'head_term', 'lat_term', 'e', 'head_err', 'k_ff')
FIELDS_V2 = FIELDS_V1 + ('psi_path', 'j', 'r_pred', 'yaw', 'yaw_rate_meas')
FIELDS = FIELDS_V2 + ('compute_ms', 'pose_age_ms')


def read(uri):
    rd = rosbag2_py.SequentialReader()
    rd.open(rosbag2_py.StorageOptions(uri=uri, storage_id='sqlite3'),
            rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in rd.get_all_topics_and_types()}
    dbg, gt = [], []
    while rd.has_next():
        topic, data, t = rd.read_next()
        if topic not in ('/tspc/debug_steer', '/car_state/odom_GT'):
            continue
        m = deserialize_message(data, get_message(types[topic]))
        if topic == '/tspc/debug_steer':
            row = list(m.data)
            if len(row) in (len(FIELDS_V1), len(FIELDS_V2)):   # bags from older versions
                row += [float('nan')] * (len(FIELDS) - len(row))
            if len(row) == len(FIELDS):
                dbg.append([t * 1e-9] + row)
        else:
            gt.append((t * 1e-9, m.twist.twist.angular.z,
                       math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)))
    D = np.array(dbg)
    cols = {name: D[:, i + 1] for i, name in enumerate(FIELDS)}
    cols['t'] = D[:, 0]
    return cols, np.array(gt)


def reversals_per_s(x, t, eps=1e-4):
    d = np.diff(x)
    d = d[np.abs(d) > eps]
    if d.size < 2:
        return 0.0
    return float(np.sum(np.diff(np.sign(d)) != 0) / max(t[-1] - t[0], 1e-3))


def highpass_rms(x, hz, window_s=0.5):
    n = max(int(round(window_s * hz)), 3)
    smooth = np.convolve(x, np.ones(n) / n, mode='same')
    return float(np.sqrt(np.mean((x - smooth)[n:-n] ** 2))) if x.size > 2 * n else float('nan')


def dominant_hz(x, hz):
    x = x - np.mean(x)
    if x.size < 64:
        return float('nan')
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    f = np.fft.rfftfreq(x.size, 1.0 / hz)
    m = f > 0.5
    return float(f[m][np.argmax(spec[m])])


def main():
    uri = sys.argv[1]
    which = sys.argv[sys.argv.index('--mode') + 1] if '--mode' in sys.argv else 'follow'
    c, G = read(uri)
    sel = c['v'] > 1.0
    if which == 'follow':
        sel &= c['mode'] == 0
    elif which == 'avoid':
        sel &= c['mode'] == 1
    t = c['t'][sel]
    if t.size < 50:
        print('not enough samples'); return
    hz = 1.0 / np.median(np.diff(t))
    print(f'{t.size} control cycles ({which}, v > 1 m/s), {hz:.0f} Hz, '
          f'dt median {1e3 * np.median(c["dt"][sel]):.0f} ms p99 {1e3 * np.percentile(c["dt"][sel], 99):.0f} ms')
    print(f'speed mean {np.mean(c["v"][sel]):.1f} m/s, Stanley share {100 * np.mean(c["tracker"][sel] == 0):.0f}%\n')

    print(f'{"signal":12s} {"reversals/s":>12s} {"hf rms [deg]":>13s} {"std [deg]":>10s}')
    for name in ('ff', 'us', 'head_term', 'lat_term', 'path_steer', 'steer_mpc', 'steer_lpf', 'steer_cmd'):
        x = c[name][sel]
        print(f'{name:12s} {reversals_per_s(x, t):12.1f} {math.degrees(highpass_rms(x, hz)):13.2f} '
              f'{math.degrees(np.std(x)):10.2f}')
    for name, unit, k in (('e', 'm', 1.0), ('head_err', 'deg', math.degrees(1)),
                          ('psi_path', 'deg', math.degrees(1)), ('yaw', 'deg', math.degrees(1)),
                          ('r_pred', 'rad/s', 1.0)):
        x = c[name][sel]
        if np.all(np.isnan(x)):
            continue
        if name in ('psi_path', 'yaw'):
            x = np.unwrap(x)
        print(f'{name:12s} {reversals_per_s(x, t):12.1f} {k * highpass_rms(x, hz):13.3f} {k * np.std(x):10.3f}  [{unit}]')

    # how much of the heading-error jitter does the delay compensation itself inject?
    if not np.all(np.isnan(c['r_pred'][sel])):
        he, rp = c['head_err'][sel], c['r_pred'][sel]
        dt_pred = 0.04
        print(f'delay-compensation share of head_err hf: '
              f'{math.degrees(highpass_rms(rp * dt_pred, hz)):.2f} of {math.degrees(highpass_rms(he, hz)):.2f} deg')
    lim = c['rate_limited'][sel] > 0.5
    saf = c['safety'][sel]
    print(f'\nrate limit clips the command in {100 * np.mean(lim):.0f}% of cycles')
    print('safety branch share: ' + ', '.join(
        f'{lbl} {100 * np.mean(saf == k):.0f}%' for k, lbl in
        ((0, 'path clear'), (1, 'cand0 ok'), (2, 'other candidate'), (3, 'blocked'))))
    print(f'safety branch changes {np.sum(np.diff(saf) != 0) / max(t[-1] - t[0], 1e-3):.1f}/s; '
          f'steer_mpc != path_steer in {100 * np.mean(np.abs(c["steer_mpc"][sel] - c["path_steer"][sel]) > 1e-4):.0f}% of cycles')
    print(f'dominant frequency of steer_cmd: {dominant_hz(c["steer_cmd"][sel], hz):.1f} Hz '
          f'(Nyquist {hz / 2:.0f} Hz)')

    if G.size:
        gm = (G[:, 0] >= t[0]) & (G[:, 0] <= t[-1]) & (G[:, 2] > 1.0)
        if np.sum(gm) > 50:
            ghz = 1.0 / np.median(np.diff(G[gm, 0]))
            w = G[gm, 1]
            print(f'\nCAR (GT yaw rate): reversals {reversals_per_s(w, G[gm, 0], 1e-3):.1f}/s, '
                  f'hf rms {highpass_rms(w, ghz):.3f} rad/s, dominant {dominant_hz(w, ghz):.1f} Hz')


if __name__ == '__main__':
    main()
