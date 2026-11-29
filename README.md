[![make.fun](https://make.fun/badge/competition/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun rank](https://make.fun/badge/rank/oxrhein/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun reward](https://make.fun/badge/reward/oxrhein/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classifier — log-space change-point detection, 5 labels, onset within days

`main.py` reads one JSON line `{"timestamps": [...], "values": [...]}` from
`$MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line
`{"label": ..., "onset_time": ...}` to `$MAKEFUN_OUTPUT_DIR` (default
`/output`) with the same stem. Python 3.13, standard library only,
deterministic.

Method (all work in log10 space, where the noise is multiplicative):

1. Peel low inactive (floor) readings: repeatedly split the log values at
   their largest gap; a low cluster is floor when it is wide, internally
   split, or interleaved in time with the readings above it.
2. Drop isolated single-reading glitches (far from both neighbours).
3. Rules A/B: fewer than 15 active readings, or an active span under 14
   days, is `insufficient_data` whatever the shape.
4. Smooth with a rolling median (±3.5 days) and scan every candidate onset
   with flat-then-flat (step) and flat-then-linear (rise) fits, using
   prefix sums. A change needs a real level shift, a clearly better fit,
   and the confirmed-change counts/spans.
5. A spike is a sustained bump that returns to the early baseline.
6. Rule C: a clear tail departure of 2–5 elevated readings, with the
   midpoint time condition, is `insufficient_data`.
7. Onsets are refined on the raw readings: the split that maximises the
   before/after median gap for steps and spikes, a walk-back to the
   baseline band for rises.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

Local verification on the 8 public examples: all 8 labels correct;
onsets within tolerance of the reference (dev-1 40.52 vs 42.09,
dev-4 74.088 exact, dev-6 50.825 vs 50.99, dev-7 38.71 vs 38.99).

## Run

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=/tmp/vib-out python3 main.py
```
