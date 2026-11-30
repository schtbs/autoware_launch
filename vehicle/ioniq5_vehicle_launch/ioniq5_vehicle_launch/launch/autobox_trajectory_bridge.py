#!/usr/bin/env python3
# Copyright 2026 Tobias Schulz
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import array
import math
import sys
import time

import numpy as np
from scipy.linalg import solveh_banded

TWO_PI = 2.0 * math.pi
MIN_SEGMENT = 1e-3  # [m] shorter steps are repeated points (e.g. after the stop point)
PENALTY_ORDER = 3   # penalize the change of curvature: straights and constant curvature stay exact
FIELDS = ("t", "x", "y", "yaw", "v", "a", "s", "kappa")


def wrap_0_2pi(angle):
    wrapped = np.mod(angle, TWO_PI)
    wrapped[wrapped >= TWO_PI] = 0.0  # np.mod(-1e-17, 2pi) rounds to exactly 2pi
    return wrapped


def yaw_from_quaternion(qx, qy, qz, qw):
    return np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def arc_length(x, y):
    return np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))


def kinematic_time(s, v, v_min):
    v_mean = np.maximum(0.5 * (np.abs(v[:-1]) + np.abs(v[1:])), v_min)
    return np.concatenate(([0.0], np.cumsum(np.diff(s) / v_mean)))


def first_direction_change(v, eps=1e-3):
    """Index of the first point driving in the opposite direction (len(v) if there is none)."""
    moving = np.flatnonzero(np.abs(v) > eps)
    if moving.size == 0:
        return len(v)
    flips = moving[np.sign(v[moving]) != np.sign(v[moving[0]])]
    return int(flips[0]) if flips.size else len(v)


def whittaker_matrix(n, lam, order=PENALTY_ORDER):
    """I + lam * D^T D (D: order-th differences) in upper banded form for solveh_banded."""
    c = np.array([(-1.0) ** (order - k) * math.comb(order, k) for k in range(order + 1)])
    rows = n - order
    ab = np.zeros((order + 1, n))
    for m in range(order + 1):
        diag = np.zeros(n - m)
        for p in range(order + 1 - m):
            diag[p:p + rows] += c[p] * c[p + m]
        ab[order - m, m:] = lam * diag
    ab[order] += 1.0
    return ab


def smooth_xy(xy, h, length):
    """Whittaker smoother on a uniform grid; shapes with wavelength 'length' [m] are damped to half."""
    lam = (length / (TWO_PI * h)) ** (2 * PENALTY_ORDER)
    return solveh_banded(whittaker_matrix(len(xy), lam), xy)


def process(x, y, yaw_planner, v, a, ds, smoothing_length, max_deviation, v_min, max_length):
    """Smooth the trajectory and resample it at uniform arc length. Returns (fields, info) or None.
    max_deviation is only reported (info), the smoothing length is fixed."""
    n = first_direction_change(v)
    x, y, yaw_planner, v, a = x[:n], y[:n], yaw_planner[:n], v[:n], a[:n]

    s = arc_length(x, y)
    # only smooth what is sent: the output ends at max_length, the smoother's end effects stay within two
    # smoothing lengths of the cut
    n = int(np.searchsorted(s, max_length + 2.0 * smoothing_length, side="right")) + 1
    s, x, y, yaw_planner, v, a = s[:n], x[:n], y[:n], yaw_planner[:n], v[:n], a[:n]
    last = np.concatenate((np.diff(s) > MIN_SEGMENT, [True]))  # last point of each group of repeated points
    s, x, y, yaw_planner, v, a = s[last] - s[last][0], x[last], y[last], yaw_planner[last], v[last], a[last]
    if len(s) < 2:
        return None

    # planner yaw is the vehicle heading; opposite to the point order when reversing
    reverse = bool(np.mean(np.cos(yaw_planner[:-1] - np.arctan2(np.diff(y), np.diff(x)))) < 0.0)
    flip = math.pi if reverse else 0.0

    s_end = s[-1]
    n_u = int(math.ceil(s_end / ds)) + 1
    if n_u < 4 * PENALTY_ORDER:
        # too short to smooth (right before the goal): straight segments, curvature 0
        heading = np.arctan2(np.diff(y), np.diff(x))
        fields = {"t": kinematic_time(s, v, v_min), "x": x, "y": y,
                  "yaw": wrap_0_2pi(np.append(heading, heading[-1]) + flip),
                  "v": v, "a": a, "s": s, "kappa": np.zeros_like(s)}
        return fields, {"deviation": 0.0, "reverse": reverse}

    s_u = np.linspace(0.0, s_end, n_u)
    h = s_u[1]
    xy_ref = np.column_stack((np.interp(s_u, s, x), np.interp(s_u, s, y)))

    xy = smooth_xy(xy_ref, h, smoothing_length)
    deviation = float(np.max(np.hypot(xy[:, 0] - xy_ref[:, 0], xy[:, 1] - xy_ref[:, 1])))

    dx = np.gradient(xy[:, 0], h, edge_order=2)
    dy = np.gradient(xy[:, 1], h, edge_order=2)
    ddx = np.gradient(dx, h, edge_order=2)
    ddy = np.gradient(dy, h, edge_order=2)
    kappa = (dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-9)
    if reverse:
        kappa = -kappa  # steering curvature needs same sign for the same steering direction (in reverse the orders of points and with it the sign are reversed)

    s_out = arc_length(xy[:, 0], xy[:, 1])
    v_u = np.interp(s_u, s, v)
    fields = {"t": kinematic_time(s_out, v_u, v_min), "x": xy[:, 0], "y": xy[:, 1],
              "yaw": wrap_0_2pi(np.arctan2(dy, dx) + flip), "v": v_u,
              "a": np.interp(s_u, s, a), "s": s_out, "kappa": kappa}

    keep = s_out <= max_length
    keep[:2] = True
    fields = {name: val[keep] for name, val in fields.items()}
    return fields, {"deviation": deviation, "reverse": reverse}


def smoothstep5(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def project_polyline(px, py, x, y):
    """Segment index, segment parameter and distance of the point (x, y) projected onto the polyline."""
    dx, dy = np.diff(px), np.diff(py)
    l2 = dx * dx + dy * dy + 1e-12
    u = np.clip(((x - px[:-1]) * dx + (y - py[:-1]) * dy) / l2, 0.0, 1.0)
    d = np.hypot(x - (px[:-1] + u * dx), y - (py[:-1] + u * dy))
    i = int(np.argmin(d))
    return i, float(u[i]), float(d[i])


# blend 4 s / >= 16 m: closed-loop sweep with the MABX tracking controller and the 6 DoF model (ad-hil tools/smooth):
# 2 -> 3 -> 4 s halve the high-frequency steering again, longer blends add little; avoidance clearance unchanged
STITCH_DEFAULTS = {"keep_time_s": 0.5, "keep_min_m": 2.0, "blend_time_s": 4.0, "blend_min_m": 16.0,
                   "reset_offset_m": 1.5, "reset_heading_deg": 30.0, "reset_gap_s": 1.0}


class Stitcher:
    """Temporal consistency of the output path ("stitching").

    Autoware replans every cycle and its path near the car moves by mm to dm from one plan to the next (path
    optimizer, smoother end effects). The tracking controller on the MABX reacts to every such change at the car with
    a step of the steering angle (lateral error gain, heading error, curvature feed-forward). Here the path of the
    previous output is kept near the car (same geometry in the map frame) and a new path only enters ahead of it:
      keep  = max(keep_min_m, |v| * keep_time_s) ahead of the ego projection: previous path (weight 1)
      blend = max(blend_min_m, |v| * blend_time_s) after that: weight of the previous path 1 -> 0 (quintic)
    The output is the new path plus d = w * D along its normal (D: lateral offset of the previous path); heading and
    curvature of that offset curve are computed exactly, the speed profile (v, a) is the new one, t follows from s.
    Reset to the new path: first path, gap > reset_gap_s, reverse driving, ego farther than reset_offset_m from the
    previous path or heading difference > reset_heading_deg, no overlap near the car."""

    def __init__(self, cfg=None, v_min=0.1):
        self.c = dict(STITCH_DEFAULTS, **(cfg or {}))
        self.v_min = v_min
        self.prev, self.prev_t = None, None
        self.last_reset = ""

    def reset(self, f, t, why):
        self.prev, self.prev_t, self.last_reset = f, t, why
        return f

    def step(self, f, ego):
        """f: output fields of process(); ego = (x, y, yaw, v, t). Returns the stitched fields (last_reset = reason
        when the new path was taken as it is, "" when stitched)."""
        x, y, yaw, v, t = ego
        c = self.c
        n = len(f["s"])
        if self.prev is None:
            return self.reset(f, t, "first")
        if t - self.prev_t > c["reset_gap_s"] or t < self.prev_t:
            return self.reset(f, t, "gap")
        if n < 5 or len(self.prev["s"]) < 5 or np.any(f["v"] < -1e-3) or np.any(self.prev["v"] < -1e-3):
            return self.reset(f, t, "short/reverse")
        P = self.prev
        xn, yn, sn, kn = f["x"], f["y"], f["s"], f["kappa"]
        psi_new = np.unwrap(np.arctan2(np.gradient(yn), np.gradient(xn)))
        ip, up, dp = project_polyline(P["x"], P["y"], x, y)
        i_new, u_new, _ = project_polyline(xn, yn, x, y)
        psi_prev = np.unwrap(P["yaw"])
        if dp > c["reset_offset_m"]:
            return self.reset(f, t, f"ego {dp:.2f} m off")
        if abs(math.remainder(psi_prev[ip] - yaw, TWO_PI)) > math.radians(c["reset_heading_deg"]):
            return self.reset(f, t, "heading")
        s_en = sn[i_new] + u_new * (sn[i_new + 1] - sn[i_new])
        s_ep = P["s"][ip] + up * (P["s"][ip + 1] - P["s"][ip])
        sig = sn - s_en
        # D: offset of the previous path along the new normal (normal line intersected with the previous polyline,
        # chord sag corrected with the previous curvature: second-order accurate, no noise in the curvature)
        T = np.column_stack((np.cos(psi_new), np.sin(psi_new)))
        N = np.column_stack((-np.sin(psi_new), np.cos(psi_new)))
        Px, Py, Pk, Ps = P["x"], P["y"], P["kappa"], P["s"]
        D = np.full(n, np.nan)
        for i in range(n):
            g = int(np.searchsorted(Ps, s_ep + sig[i]))
            lo, hi = max(g - 20, 0), min(g + 20, len(Px))
            if hi - lo < 2:
                continue
            fj = (Px[lo:hi] - xn[i]) * T[i, 0] + (Py[lo:hi] - yn[i]) * T[i, 1]
            ch = np.nonzero((fj[:-1] <= 0.0) & (fj[1:] > 0.0))[0]
            if ch.size == 0:
                continue
            j = lo + int(ch[np.argmin(np.abs(ch - (g - lo)))])
            u = fj[j - lo] / (fj[j - lo] - fj[j - lo + 1])
            ph = math.atan2(Py[j + 1] - Py[j], Px[j + 1] - Px[j])
            sag = 0.5 * (Pk[j] + u * (Pk[j + 1] - Pk[j])) * u * (1.0 - u) * ((Px[j + 1] - Px[j]) ** 2 + (Py[j + 1] - Py[j]) ** 2)
            qx = Px[j] + u * (Px[j + 1] - Px[j]) - math.sin(ph) * sag
            qy = Py[j] + u * (Py[j + 1] - Py[j]) + math.cos(ph) * sag
            D[i] = (qx - xn[i]) * N[i, 0] + (qy - yn[i]) * N[i, 1]
        ok = np.isfinite(D)
        keep = max(c["keep_min_m"], abs(v) * c["keep_time_s"])
        blend = max(c["blend_min_m"], abs(v) * c["blend_time_s"])
        w = 1.0 - smoothstep5((sig - keep) / blend)
        covered = sig <= Ps[-1] - s_ep - 0.5            # beyond the end of the previous path (goal): offset held
        if not np.any(ok) or not np.all(ok[(w > 1e-9) & (sig >= 0.0) & (sig <= keep + 1.0) & covered]):
            return self.reset(f, t, "no overlap")
        idx = np.arange(n)
        d = w * np.interp(idx, idx[ok], D[ok])
        d1 = np.gradient(d, sn, edge_order=2)
        d2 = np.gradient(d1, sn, edge_order=2)
        k1 = np.gradient(kn, sn, edge_order=2)
        a1, b1 = 1.0 - kn * d, d1                                   # r'  = a1 T + b1 N
        a2, b2 = -k1 * d - 2.0 * kn * d1, kn * (1.0 - kn * d) + d2  # r'' = a2 T + b2 N
        speed = np.hypot(a1, b1)
        out = dict(f)
        so = np.concatenate(([0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(sn))))
        out.update(x=xn + d * N[:, 0], y=yn + d * N[:, 1], s=so,
                   kappa=(a1 * b2 - b1 * a2) / np.maximum(speed ** 3, 1e-9),
                   yaw=wrap_0_2pi(psi_new + np.arctan2(b1, a1)), t=kinematic_time(so, f["v"], self.v_min))
        self.prev, self.prev_t, self.last_reset = out, t, ""
        return out


def selftest():
    rng = np.random.default_rng(0)
    cfg = {"ds": 0.2, "smoothing_length": 8.0, "max_deviation": 0.10, "v_min": 0.1, "max_length": 1e9}
    results = []

    def check(name, passed, detail):
        results.append(bool(passed))
        print(f"[{'PASS' if passed else 'FAIL'}] {name:32s} {detail}")

    def run(x, y, v=5.0, yaw=None):
        x, y = np.asarray(x, float), np.asarray(y, float)
        n = len(x)
        v = np.broadcast_to(np.asarray(v, float), (n,)).copy()
        if yaw is None:
            yaw = np.arctan2(np.gradient(y), np.gradient(x))
        return process(x, y, np.asarray(yaw, float), v, np.zeros(n), **cfg)

    def invariants(f):
        return bool(np.all(np.diff(f["s"]) > 0) and np.all(np.diff(f["t"]) > 0)
                    and np.all((f["yaw"] >= 0) & (f["yaw"] < TWO_PI))
                    and all(np.all(np.isfinite(val)) for val in f.values()))

    th = np.arange(0.0, math.pi / 2, 0.5 / 20.0)
    noise = rng.normal(0.0, 0.01, (2, th.size))
    f, info = run(20 * np.cos(th) + noise[0], 20 * np.sin(th) + noise[1])
    inner = (f["s"] > 5.0) & (f["s"] < f["s"][-1] - 5.0)
    e_in, e_all = np.abs(f["kappa"][inner] - 0.05).max(), np.abs(f["kappa"] - 0.05).max()
    check("circle R=20, 0.5 m, 1 cm noise", e_in < 0.01 and e_all < 0.03 and invariants(f),
          f"kappa error interior {e_in:.4f}, incl. ends {e_all:.4f}, deviation {info['deviation']:.3f} m")

    f, _ = run(20 * np.cos(-th), 20 * np.sin(-th))
    e_in = np.abs(f["kappa"][(f["s"] > 5.0) & (f["s"] < f["s"][-1] - 5.0)] + 0.05).max()
    e_all = np.abs(f["kappa"] + 0.05).max()
    check("clockwise circle R=20", e_in < 0.002 and e_all < 0.02 and invariants(f),
          f"kappa error interior {e_in:.4f}, incl. ends {e_all:.4f}")

    xs = np.concatenate((np.arange(0.0, 30.0 + 1e-9, 0.5), np.full(5, 30.0)))
    vs = np.concatenate((np.linspace(5.0, 0.0, 61), np.zeros(5)))
    f, _ = run(xs, np.zeros_like(xs), v=vs)
    check("straight + repeated stop point",
          np.abs(f["kappa"]).max() < 1e-9 and abs(f["s"][-1] - 30.0) < 1e-6 and f["v"][-1] == 0.0
          and invariants(f), f"length {f['s'][-1]:.3f} m, v_end {f['v'][-1]}, t_end {f['t'][-1]:.1f} s")

    phi = np.arange(0.0, 2.5, 0.05)
    s1 = np.arange(0.0, 20.0, 0.5)
    f, info = run(np.concatenate((s1, 20.0 + 10.0 * np.sin(phi))),
                  np.concatenate((np.zeros_like(s1), 10.0 - 10.0 * np.cos(phi))))
    k_straight = np.abs(f["kappa"][f["s"] < 10.0]).max()
    k_arc = np.abs(f["kappa"][(f["s"] > 28.0) & (f["s"] < f["s"][-1] - 5.0)] - 0.1).max()
    check("straight -> R=10 arc", k_straight < 0.005 and k_arc < 0.01 and invariants(f),
          f"deviation {info['deviation']:.3f} m (info only), "
          f"kappa error straight {k_straight:.4f}, arc {k_arc:.4f}")

    xr = np.arange(0.0, 10.0 + 1e-9, 0.5)
    f, info = run(xr, np.zeros_like(xr), v=-1.0, yaw=np.full(xr.size, math.pi))
    check("reverse: yaw = vehicle heading", info["reverse"] and np.abs(f["yaw"] - math.pi).max() < 1e-9
          and invariants(f), f"yaw {f['yaw'][0]:.4f} rad")


    th = np.arange(0.0, math.pi / 2, 0.5 / 20.0)
    xr, yr = 20 * np.cos(-th), 20 * np.sin(-th)          # driven clockwise (backwards, steering left)
    heading = np.arctan2(np.gradient(yr), np.gradient(xr)) + math.pi
    f, info = run(xr, yr, v=-1.0, yaw=heading)
    inner = (f["s"] > 5.0) & (f["s"] < f["s"][-1] - 5.0)
    dyaw_ds = np.gradient(np.unwrap(f["yaw"]), f["s"])
    e_k = np.abs(f["kappa"][inner] - 0.05).max()
    e_rate = np.abs(dyaw_ds[inner] - np.sign(f["v"][inner]) * f["kappa"][inner]).max()
    check("reverse, steering left: kappa > 0", info["reverse"] and e_k < 0.002 and e_rate < 0.002
          and np.all(f["v"] < 0) and invariants(f),
          f"kappa error {e_k:.4f}, yaw-rate consistency {e_rate:.4f}")
    

    xd = np.concatenate((np.arange(0.0, 10.0 + 1e-9, 0.5), np.arange(9.5, -1e-9, -0.5)))
    vd = np.concatenate((np.full(21, 1.0), np.full(20, -1.0)))
    f, _ = run(xd, np.zeros_like(xd), v=vd, yaw=np.zeros(xd.size))
    check("cut at direction change", abs(f["s"][-1] - 10.0) < 1e-6 and invariants(f),
          f"length {f['s'][-1]:.3f} m (expected 10)")

    sw = np.arange(0.0, 20.0 + 1e-9, 0.5)
    f, _ = run(sw * math.cos(-0.01), sw * math.sin(-0.01))
    check("yaw just below 2pi", np.abs(f["yaw"] - (TWO_PI - 0.01)).max() < 1e-6 and invariants(f),
          f"yaw {f['yaw'][0]:.4f} rad")


    # ---- stitching (temporal consistency near the car) ----
    def path(xs, ys, v=5.0):
        f, _ = run(xs, ys, v=v)
        return f

    xs = np.arange(-5.0, 60.0 + 1e-9, 0.5)
    base = path(xs, np.zeros_like(xs))
    st = Stitcher()
    st.step(base, (0.0, 0.0, 0.0, 5.0, 0.0))
    same = st.step(base, (0.5, 0.0, 0.0, 5.0, 0.1))
    check("stitch: identical path unchanged", st.last_reset == "" and np.abs(same["y"]).max() < 1e-9
          and np.abs(same["kappa"]).max() < 1e-9 and invariants(same), f"max |y| {np.abs(same['y']).max():.1e} m")

    st = Stitcher()
    st.step(base, (0.0, 0.0, 0.0, 5.0, 0.0))
    jump = st.step(path(xs, np.full_like(xs, 0.2)), (0.0, 0.0, 0.0, 5.0, 0.1))
    keep_m = max(st.c["keep_min_m"], 5.0 * st.c["keep_time_s"])
    blend_m = max(st.c["blend_min_m"], 5.0 * st.c["blend_time_s"])
    near = (jump["x"] > -3.0) & (jump["x"] < keep_m)
    far = jump["x"] > keep_m + blend_m + 0.5
    kmax = np.abs(jump["kappa"]).max()
    hx, hy = np.diff(jump["x"]), np.diff(jump["y"])
    dyaw = np.abs(np.angle(np.exp(1j * (jump["yaw"][1:] - np.arctan2(hy, hx))))).max()   # point heading vs chord: < kappa * ds
    check("stitch: 0.2 m jump kept out near car", st.last_reset == "" and np.abs(jump["y"][near]).max() < 1e-6
          and np.abs(jump["y"][far] - 0.2).max() < 1e-6 and kmax < 1.05 * 5.78 * 0.2 / blend_m ** 2 and dyaw < 0.6 * kmax * 0.2 + 1e-6
          and invariants(jump),
          f"near car {1e3 * np.abs(jump['y'][near]).max():.4f} mm, ahead {np.abs(jump['y'][far] - 0.2).max():.1e} m, "
          f"max kappa {kmax:.5f} 1/m (bound {5.78 * 0.2 / blend_m ** 2:.5f}), yaw vs chord {dyaw:.1e} rad")

    th = np.arange(-0.3, 2.0, 0.5 / 20.0)
    c0 = path(20 * np.sin(th), 20 - 20 * np.cos(th))
    st = Stitcher()
    st.step(c0, (0.0, 0.0, 0.0, 5.0, 0.0))
    c1 = st.step(path(20.05 * np.sin(th), 20 - 20.05 * np.cos(th) - 0.0), (0.0, 0.0, 0.0, 5.0, 0.1))
    # near the car (ego at s = 6 m, keep 2.5 m): the previous output exactly (position and curvature)
    near = (c1["s"] > 4.0) & (c1["s"] < 8.0)
    i0, _, _ = project_polyline(c0["x"], c0["y"], 0.0, 0.0)
    dist = np.array([project_polyline(c0["x"], c0["y"], px, py)[2] for px, py in zip(c1["x"][near], c1["y"][near])])
    k_prev = np.interp(c1["s"][near] - c1["s"][near][0], c0["s"] - c0["s"][0], c0["kappa"])
    sp0 = c0["s"][np.argmin(np.hypot(c0["x"] - c1["x"][near][0], c0["y"] - c1["y"][near][0]))]
    k_prev = np.interp(sp0 + c1["s"][near] - c1["s"][near][0], c0["s"], c0["kappa"])
    # (the distance to the previous polyline includes its chord sag, kappa * 0.2^2 / 8 = 0.25 mm)
    check("stitch: circle R=20, 5 cm replanned", st.last_reset == "" and dist.max() < 3e-4
          and np.abs(c1["kappa"][near] - k_prev).max() < 2e-4 and invariants(c1),
          f"distance to the previous output near the car {1e3 * dist.max():.4f} mm, "
          f"curvature difference {np.abs(c1['kappa'][near] - k_prev).max():.1e} 1/m")

    st = Stitcher()
    steps_raw, steps_out = [], []
    prev_out, prev_raw = None, None
    for k in range(40):
        ex = 0.5 * k
        off = rng.normal(0.0, 0.02)
        raw = path(xs + ex, np.full_like(xs, off))
        out = st.step(raw, (ex, 0.0, 0.0, 5.0, 0.1 * k))
        if prev_out is not None:
            steps_out.append(abs(np.interp(ex, out["x"], out["y"]) - np.interp(ex, prev_out["x"], prev_out["y"])))
            steps_raw.append(abs(np.interp(ex, raw["x"], raw["y"]) - np.interp(ex, prev_raw["x"], prev_raw["y"])))
        prev_out, prev_raw = out, raw
    check("stitch: 2 cm replanning jitter", max(steps_out) < 2e-4 and max(abs(np.interp(0.5 * 39, out["x"], out["y"])), 0) < 0.05,
          f"step at the car: raw max {1e3 * max(steps_raw):.1f} mm -> stitched max {1e3 * max(steps_out):.3f} mm")

    st = Stitcher()
    st.step(base, (0.0, 0.0, 0.0, 5.0, 0.0))
    far_off = st.step(path(xs, np.full_like(xs, 2.0)), (0.0, 2.0, 0.0, 5.0, 0.1))
    check("stitch: reset when the car is 2 m off", st.last_reset.startswith("ego") and np.allclose(far_off["y"], 2.0),
          f"reason '{st.last_reset}'")
    st.step(base, (0.0, 0.0, 0.0, 5.0, 0.2))
    st.step(base, (0.0, 0.0, 0.0, 5.0, 2.0))
    check("stitch: reset after a gap", st.last_reset == "gap", f"reason '{st.last_reset}'")

    t0 = time.perf_counter()
    for k in range(10):
        st.step(path(xs, np.full_like(xs, 0.01 * k)), (0.0, 0.0, 0.0, 5.0, 2.0 + 0.1 * k))
    print(f"[INFO] stitching {xs.size * 0.5 / 0.2:.0f} points: {1e3 * (time.perf_counter() - t0) / 10:.1f} ms per path (incl. process)")

    th = np.arange(0.0, 6.0, 0.2 / 50.0)
    t0 = time.perf_counter()
    run(50 * np.cos(th), 50 * np.sin(th), v=10.0)
    print(f"[INFO] {th.size} points processed in {1e3 * (time.perf_counter() - t0):.1f} ms")

    print(f"{sum(results)}/{len(results)} checks passed")
    return all(results)


def main():
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from autoware_planning_msgs.msg import Trajectory
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from ioniq5_vehicle_launch.msg import ControllerTrajectory

    class TrajectoryBridge(Node):
        def __init__(self):
            super().__init__("autobox_trajectory_bridge")
            p = self.declare_parameter
            in_topic = p("input_topic", "/planning/trajectory").value
            out_topic = p("output_topic", "/HI5/autoware_controller_trajectory").value
            self.cfg = {
                "ds": float(p("resample_ds", 0.2).value),
                "smoothing_length": float(p("smoothing_length_m", 8.0).value),
                "max_deviation": float(p("max_deviation_m", 0.10).value),
                "v_min": float(p("time_min_velocity", 0.1).value),
                "max_length": float(p("max_output_length_m", 200.0).value),
            }
            if min(self.cfg.values()) <= 0.0:
                raise ValueError(f"all parameters must be > 0: {self.cfg}")
            # temporal consistency near the car (Stitcher); needs the ego pose
            self.stitch = bool(p("stitch_enable", False).value)
            stitch_cfg = {k: float(p("stitch_" + k, v).value) for k, v in STITCH_DEFAULTS.items()}
            self.stitcher = Stitcher(stitch_cfg, self.cfg["v_min"])
            self.ego = None
            self.ego_time = None
            self.max_odom_age = float(p("stitch_max_odom_age_s", 0.5).value)
            if self.stitch:
                self.create_subscription(Odometry, p("odometry_topic", "/localization/kinematic_state").value,
                                         self.on_odom, qos_profile_sensor_data)

            qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                             reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
            self.pub = self.create_publisher(ControllerTrajectory, out_topic, qos)
            self.create_subscription(Trajectory, in_topic, self.on_trajectory, qos)
            self.get_logger().info(f"{in_topic} -> {out_topic}, {self.cfg}, stitching "
                                   f"{stitch_cfg if self.stitch else 'off'}")

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def on_odom(self, msg):
            q = msg.pose.pose.orientation
            self.ego = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                        math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)),
                        msg.twist.twist.linear.x)
            self.ego_time = self.now()

        def on_trajectory(self, msg):
            t0 = time.perf_counter()
            if len(msg.points) < 2:
                self.get_logger().warn("trajectory has fewer than 2 points, skipped", throttle_duration_sec=1.0)
                return
            raw = np.array(
                [(pt.pose.position.x, pt.pose.position.y, pt.pose.orientation.x, pt.pose.orientation.y,
                  pt.pose.orientation.z, pt.pose.orientation.w, pt.longitudinal_velocity_mps, pt.acceleration_mps2)
                 for pt in msg.points],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(raw)):
                self.get_logger().warn("trajectory contains NaN/inf, skipped", throttle_duration_sec=1.0)
                return

            x, y, qx, qy, qz, qw, v, a = raw.T
            result = process(x, y, yaw_from_quaternion(qx, qy, qz, qw), v, a, **self.cfg)
            if result is None:
                self.get_logger().warn("all trajectory points at one position, skipped", throttle_duration_sec=1.0)
                return
            fields, info = result
            if self.stitch:
                if self.ego is not None and self.now() - self.ego_time <= self.max_odom_age:
                    fields = self.stitcher.step(fields, (*self.ego, self.now()))
                    if self.stitcher.last_reset not in ("", "first"):
                        self.get_logger().info(f"stitching reset: {self.stitcher.last_reset}", throttle_duration_sec=1.0)
                else:
                    self.stitcher.reset(fields, self.now(), "no odometry")
                    self.get_logger().warn("stitching: no recent odometry, path not stitched", throttle_duration_sec=2.0)

            out = ControllerTrajectory()
            out.header = msg.header
            for name in FIELDS:
                setattr(out, name, array.array("d", np.ascontiguousarray(fields[name], dtype=np.float64).tobytes()))
            self.pub.publish(out)

            if info["deviation"] > self.cfg["max_deviation"]:
                self.get_logger().warn(
                    f"smoothed path deviates {info['deviation']:.2f} m from Autoware "
                    f"(warning threshold {self.cfg['max_deviation']} m)", throttle_duration_sec=2.0)
            dt_ms = 1e3 * (time.perf_counter() - t0)
            if dt_ms > 30.0:
                self.get_logger().warn(f"{len(msg.points)} points took {dt_ms:.1f} ms", throttle_duration_sec=2.0)

    rclpy.init()
    node = TrajectoryBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()