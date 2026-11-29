"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from
$MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to $MAKEFUN_OUTPUT_DIR (default /output)
with the same stem. Python 3.13, standard library only, deterministic.

Method (all work in log10 space, where the noise is multiplicative):
  1. Peel low inactive (floor) readings: repeatedly split the log values at
     their largest gap; a low cluster is floor when it is wide, internally
     split, or interleaved in time with the readings above it. A tight low
     cluster that is a clean time prefix is a plateau of a step/rise, not
     floor, and a low cluster surrounding the high one is the baseline of a
     spike, so both stop the peeling.
  2. Drop isolated single-reading glitches (far from both neighbours).
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data whatever the shape.
  4. Smooth with a rolling median (+-3.5 days) and scan every candidate
     onset with flat-then-flat (step) and flat-then-linear (rise) fits,
     using prefix sums. A change needs a real level shift, a clearly
     better fit, and the confirmed-change counts/spans.
  5. A spike is a sustained bump that returns to the early baseline.
  6. Rule C: a clear tail departure of 2-5 elevated readings, with the
     midpoint time condition, is insufficient_data.
  7. Onsets are refined on the raw readings: the split that maximises the
     before/after median gap for steps and spikes, a walk-back to the
     baseline band for rises.
"""

import json
import math
import os
from bisect import bisect_left, bisect_right
from statistics import median

GAP = 0.15        # log10 gap that can separate floor readings from active ones
SPREAD = 0.50     # log10 spread above which a low cluster is floor, not a plateau
SHIFT = 0.065     # log10 level shift that counts as a real change
BUMP = 0.10       # log10 bump height that counts as a spike
GLITCH = 0.50     # log10 deviation that marks an isolated glitch
WIN = 3.5         # days, half-width of the smoothing window
MIN_PRE = 6       # readings strictly before a confirmed onset
MIN_POST = 7      # readings at or after a confirmed onset
MIN_PRE_SPAN = 10.0
MIN_POST_SPAN = 14.0
ELEV = 0.12       # log10 elevation that counts as "elevated" for rule C
DEBUG = bool(os.environ.get("MAKEFUN_DEBUG"))


def log(*a):
    if DEBUG:
        print(*a)


def peel_floor(t, y):
    """Indices of active readings; low inactive (floor) readings removed."""
    idx = list(range(len(t)))
    while len(idx) >= 3:
        ys = sorted(y[i] for i in idx)
        g, gi = 0.0, -1
        for k in range(len(ys) - 1):
            d = ys[k + 1] - ys[k]
            if d > g:
                g, gi = d, k
        if g < GAP:
            break
        thr = 0.5 * (ys[gi] + ys[gi + 1])
        low = [i for i in idx if y[i] <= thr]
        high = [i for i in idx if y[i] > thr]
        if not low or not high:
            break
        tlo, thi = t[high[0]], t[high[-1]]
        # Low readings on both sides of the high ones: low is the baseline
        # and high is a bump (spike), not a floor split.
        if (any(t[i] < tlo - 1.0 for i in low)
                and any(t[i] > thi + 1.0 for i in low)):
            break
        yl = sorted(y[i] for i in low)
        gl, gli = 0.0, -1
        for k in range(len(yl) - 1):
            d = yl[k + 1] - yl[k]
            if d > gl:
                gl, gli = d, k
        if gl >= GAP:
            # Low cluster is a mixture: peel only its bottom part.
            thr2 = 0.5 * (yl[gli] + yl[gli + 1])
            idx = [i for i in idx if y[i] > thr2]
            continue
        if yl[-1] - yl[0] >= SPREAD:
            idx = high
            continue
        inter = sum(1 for i in low if tlo < t[i] < thi) / len(low)
        if inter >= 0.25:
            idx = high
            continue
        break
    return idx


def despike(t, y):
    """Keep mask with isolated single-reading glitches removed."""
    n = len(t)
    keep = [True] * n
    for i in range(n):
        left = y[max(0, i - 3):i]
        right = y[i + 1:min(n, i + 4)]
        if left and right:
            ml, mr = median(left), median(right)
            if (abs(ml - mr) < 0.3 and abs(y[i] - ml) > GLITCH
                    and abs(y[i] - mr) > GLITCH):
                keep[i] = False
        elif left:
            if abs(y[i] - median(left)) > 0.7:
                keep[i] = False
        elif right:
            if abs(y[i] - median(right)) > 0.7:
                keep[i] = False
    return keep


def smooth_series(t, y):
    """(times, values) of a robust smoothed series for change-point scans."""
    n = len(t)
    if n > 800:
        g = max(1, n // 400)
        ts, ys = [], []
        for a in range(0, n, g):
            ts.append(median(t[a:a + g]))
            ys.append(median(y[a:a + g]))
        return ts, ys
    s = []
    for i in range(n):
        lo = bisect_left(t, t[i] - WIN)
        hi = bisect_right(t, t[i] + WIN)
        if hi - lo > 25:
            a = max(lo, i - 12)
            b = min(hi, i + 13)
            w = y[a:b]
        else:
            w = y[lo:hi]
        s.append(median(w))
    return list(t), s


def noise_scale(y):
    """Robust point-noise scale (log10) from first differences of the
    active log values; the smoothed series' noise is ~2.5x smaller."""
    if len(y) < 3:
        return 0.02
    d = sorted(abs(y[i + 1] - y[i]) for i in range(len(y) - 1))
    pt = 1.4826 * d[len(d) // 2] / 1.4142
    return max(0.005, pt / 2.5)


def scan(ts, s):
    """Best flat-then-flat, flat-then-linear and broken-line (two lines)
    fits over candidate onsets.

    Returns (sse_flat_all, (sse_step, j_step), (sse_rise, j_rise),
    (sse_broken, j_broken)). Prefix sums make every candidate O(1).
    """
    m = len(s)
    u = [x - ts[0] for x in ts]
    P = [0.0] * (m + 1)
    Q = [0.0] * (m + 1)
    T = [0.0] * (m + 1)
    U = [0.0] * (m + 1)
    V = [0.0] * (m + 1)
    for i in range(m):
        P[i + 1] = P[i] + s[i]
        Q[i + 1] = Q[i] + s[i] * s[i]
        T[i + 1] = T[i] + u[i]
        U[i + 1] = U[i] + u[i] * u[i]
        V[i + 1] = V[i] + u[i] * s[i]

    def sse_flat(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        ss = Q[b] - Q[a]
        sm = P[b] - P[a]
        return ss - sm * sm / n

    def sse_lin(a, b):
        n = b - a
        if n <= 1:
            return 0.0
        st = T[b] - T[a]
        ss = P[b] - P[a]
        stt = U[b] - U[a]
        sts = V[b] - V[a]
        sss = Q[b] - Q[a]
        den = n * stt - st * st
        if den <= 0:
            return sse_flat(a, b)
        slope = (n * sts - st * ss) / den
        inter = (ss - slope * st) / n
        return sss - inter * ss - slope * sts

    sse0 = sse_flat(0, m)
    best_step = (float("inf"), -1)
    best_rise = (float("inf"), -1)
    best_broken = (float("inf"), -1)
    for j in range(1, m):
        e = sse_flat(0, j) + sse_flat(j, m)
        if e < best_step[0]:
            best_step = (e, j)
        e = sse_flat(0, j) + sse_lin(j, m)
        if e < best_rise[0]:
            best_rise = (e, j)
        e = sse_lin(0, j) + sse_lin(j, m)
        if e < best_broken[0]:
            best_broken = (e, j)
    return sse0, best_step, best_rise, best_broken


def valid_onset(o, tb):
    """Confirmed-change counts/spans for a candidate onset time."""
    pc = bisect_left(tb, o)
    if pc < MIN_PRE or len(tb) - pc < MIN_POST:
        return False
    if tb[pc - 1] - tb[0] < MIN_PRE_SPAN:
        return False
    if tb[-1] - tb[pc] < MIN_POST_SPAN:
        return False
    return True


def refine_split(tb, yb, centre, half_days=10.0):
    """Split maximising the before/after median gap near `centre`.

    Returns the onset as the midpoint of the bracketing readings.
    """
    lo = bisect_left(tb, centre - half_days)
    hi = bisect_right(tb, centre + half_days)
    best, bestk = -1.0, -1
    for k in range(max(lo + 1, 1), min(hi, len(tb))):
        a = yb[max(0, k - 6):k]
        b = yb[k:min(len(tb), k + 6)]
        if len(a) < 2 or len(b) < 2:
            continue
        d = median(b) - median(a)
        if d > best:
            best, bestk = d, k
    if bestk < 0:
        return centre
    return 0.5 * (tb[bestk - 1] + tb[bestk])


def walk_back(ts, s, j0, base, band):
    """Walk back from index j0 to where the series re-enters the base band."""
    i = j0
    while i > 0:
        if s[i] <= base + band and s[i - 1] <= base + band:
            return ts[i]
        i -= 1
    return ts[0]


def rule_c(ta, ya, t_last, base):
    """True when the tail is a rule-C insufficient pattern.

    A clear upward departure only at the very end, 2-5 elevated active
    readings, with the midpoint time condition under 7 days.
    """
    n = len(ta)
    if n < 2:
        return False
    # Walk back from the end over elevated readings (one dip allowed).
    cnt = 0
    dips = 0
    j = n - 1
    while j >= 0:
        if ya[j] > base + ELEV:
            cnt += 1
            j -= 1
        elif dips == 0 and cnt >= 1:
            dips += 1
            j -= 1
        else:
            break
    if cnt < 2 or cnt > 5:
        return False
    first = j + 1 + dips  # first elevated tail reading (skip the dip)
    if first >= n:
        return False
    # Median tail level must be clearly elevated, not a decay back down.
    tail = [ya[k] for k in range(first, n) if ya[k] > base + ELEV]
    if not tail or median(tail) < base + 0.15:
        return False
    if tail[-1] < tail[0] - 0.10:
        return False  # decaying: a restart transient, not a departure
    # A return to an earlier high regime is not a new departure.
    early = ya[:max(1, n // 4)]
    if median(early) > base + ELEV and abs(median(tail) - median(early)) < 0.12:
        return False
    t_pre = ta[j] if j >= 0 else ta[0]
    t_first = ta[first]
    mid = 0.5 * (t_pre + t_first)
    return (t_last - mid) < 7.0


def classify(ta, va):
    y = [math.log10(max(x, 1e-300)) for x in va]
    n = len(ta)
    # Rules A/B on the active set (glitches still count there).
    if n < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    t_last = ta[-1]
    keep = despike(ta, y)
    tb = [ta[i] for i in range(n) if keep[i]]
    yb = [y[i] for i in range(n) if keep[i]]
    if len(tb) < 15:
        return "insufficient_data", None
    ts, s = smooth_series(tb, yb)
    m = len(ts)
    sig = noise_scale(yb)
    shift = max(SHIFT, 3.0 * sig)
    k = max(8, min(15, m // 5))
    # Early level: the minimum of the medians of the first three 10-point
    # groups is immune to a start transient/overshoot; the plain median of
    # the early segment is the reference for rise-onset crossings.
    g3 = min(30, m)
    L0 = min(median(s[i:i + 10]) for i in range(0, g3, 10))
    L0med = median(s[:k])
    Lend = median(s[-k:])
    log("L0=%.3f L0med=%.3f Lend=%.3f sig=%.4f shift=%.3f"
        % (L0, L0med, Lend, sig, shift))

    sse0, (sse_step, j_step), (sse_rise, j_rise), (sse_brk, j_brk) = scan(ts, s)
    log("sse0=%.4f step=%.4f@%d rise=%.4f@%d broken=%.4f@%d"
        % (sse0, sse_step, j_step, sse_rise, j_rise, sse_brk, j_brk))
    # Spike first: a sustained bump that returns to the early baseline.
    g = [median(yb[i:i + 3]) for i in range(len(yb) - 2)] or [yb[0]]
    tg = [tb[i + 1] for i in range(len(yb) - 2)] or [tb[0]]
    peak = max(g)
    bump = peak - max(L0med, Lend)
    if bump > max(BUMP, 3.0 * sig):
        thr = L0med + 0.5 * bump
        p = g.index(peak)
        # Contiguous run around the peak; a long time gap breaks it.
        l = p
        while l > 0 and g[l - 1] > thr and tg[l] - tg[l - 1] <= 7.0:
            l -= 1
        r = p
        while r < len(g) - 1 and g[r + 1] > thr and tg[r + 1] - tg[r] <= 7.0:
            r += 1
        span = tb[min(r + 2, len(tb) - 1)] - tb[l]
        if r - l + 1 >= 4 and span >= 2.5:
            coarse = tg[l]
            # Recovery: the level after the bump must return close to the
            # level just before it (a slow drift of ~0.1 dex is tolerated).
            pre = [yb[i] for i in range(len(yb))
                   if coarse - 15.0 <= tb[i] < coarse]
            post = yb[-10:]
            if len(pre) >= 3 and len(post) >= 3:
                pre_l, post_l = median(pre), median(post)
                if abs(post_l - pre_l) < 0.15 and valid_onset(coarse, tb):
                    onset = refine_split(tb, yb, coarse)
                    log("spike bump=%.3f onset=%.2f" % (bump, onset))
                    return "spike_recovery", round(onset, 4)
    # Step / rise: real level shift, clearly better fit, valid onset.
    d_end = Lend - L0
    if d_end > shift:
        step_ok = (j_step >= 0 and sse_step < 0.8 * sse0
                   and valid_onset(ts[j_step], tb))
        rise_ok = (j_rise >= 0 and sse_rise < 0.8 * sse0
                   and valid_onset(ts[j_rise], tb))
        if step_ok or rise_ok:
            # The step breakpoint is the reliable change-point locator
            # (the rise fit's breakpoint wanders on a slow creep).
            coarse = ts[j_step] if step_ok else ts[j_rise]
            # Step vs rise: does the level keep rising in the second half
            # of the post-onset segment? A step (even with a ramp or an
            # overshoot) is flat there; a rise is not.
            post = [i for i in range(m) if ts[i] >= coarse]
            is_rise = False
            if len(post) >= 4:
                span = ts[-1] - coarse
                mid = [s[i] for i in post
                       if coarse + 0.40 * span <= ts[i] <= coarse + 0.65 * span]
                late = [s[i] for i in post if ts[i] >= coarse + 0.75 * span]
                if mid and late:
                    is_rise = median(late) - median(mid) > 0.05
                log("post mid-late rise=%s" % is_rise)
            if is_rise:
                # Onset = first sustained crossing of the early level + 0.12
                # dex near the fit breakpoint. A flat-then-line fit lands
                # early when the pre-onset baseline wanders; the crossing
                # waits until the rise is clearly above that wander.
                onset = ts[j_brk] if j_brk >= 0 else coarse
                thr = L0med + 0.12
                lo_t = (ts[j_brk] - 10.0) if j_brk >= 0 else coarse - 10.0
                hi_t = (ts[j_brk] + 25.0) if j_brk >= 0 else coarse + 25.0
                for i in range(m):
                    if ts[i] < lo_t or ts[i] > hi_t:
                        continue
                    if s[i] > thr and all(s[j] > thr for j in range(
                            i, min(m, i + 5))):
                        onset = ts[i]
                        break
                if not valid_onset(onset, tb):
                    onset = coarse
                log("rise onset=%.2f (broken %.2f, flatlin %.2f)"
                    % (onset, ts[j_brk] if j_brk >= 0 else -1,
                       ts[j_rise] if j_rise >= 0 else -1))
                return "sustained_rise", round(onset, 4)
            onset = refine_split(tb, yb, coarse)
            log("step onset=%.2f" % onset)
            return "step_stable", round(onset, 4)
    # Rule C tail check, then no change.
    if rule_c(tb, yb, t_last, L0):
        log("rule C")
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            data = json.load(fh)
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
        idx = peel_floor(t, [math.log10(max(x, 1e-300)) for x in v])
        ta = [t[i] for i in idx]
        va = [v[i] for i in idx]
        label, onset = classify(ta, va)
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
