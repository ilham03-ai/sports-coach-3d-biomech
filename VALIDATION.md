# Validation

What was actually checked, and how. Three levels: **automated tests** (the pytest suite),
**real-video validation** (manual, with numbers), and **synthetic only** (logic is correct
but not exercised on real data).

## Automated tests — `pytest` (34 tests)

These cover the pure logic on synthetic `Keypoints`, without MediaPipe:

- joint angles (known values), valgus ratio (knees-in/out, depth independence), asymmetry,
  trunk lean, `detect_view` front vs side;
- squat scoring (valgus flagged, deep not penalized, view gating);
- **regressions for the fixed bugs**: running dynamic valgus is actually produced; angular
  velocity alignment with a missing frame; "unknown" findings excluded from the mean;
- phase detection (squat rep count, foot-strikes + cadence);
- stereo triangulation (3D recovery < 1e-2), auto-sync (exact offsets), PDF generation;
- consistency checks (deadlift segments match reps, view-label mapping, shared valgus cutoff).

## Real-video validation

Test set: 7 amateur videos (squat, deadlift, bench), 480×848 @ 30 fps.

### Squat — `DeepSquat.mp4` (120 s, 14 reps)

- Detection: 3433 poses over 3610 frames; 14 reps found correctly by phase detection.
- **Bugs found and fixed thanks to this video**:
  1. Valgus as an angle → false "RISK HIGH 87/100" with impossible values (22°); replaced
     with the knee/ankle width ratio → "LOW", optimal depth 51°.
  2. Depth threshold too strict (a 50° deep squat penalized) → thresholds corrected.
  3. Occluded leg (vis 0.80) emitting a fake 80% asymmetry → visibility gating.
- Final result is coherent: reps 1–12 clean (risk 0), last 2 partial (re-rack) marked moderate.
- **Confirmed limit**: from a near-frontal camera the rear leg stays ~0.80, so valgus is often
  "not assessable". That's why stereo exists.

### Deadlift — `BackDeadlift.mp4`, `RollingDeadlift.mp4`

- Body tracking is good (18/20, joint visibility 0.90+).
- The form metrics **don't discriminate** on the available footage: the view rotates between
  near-frontal and side and the movement isn't cyclic (walking, setup), so hip/shoulder sync
  and bar tilt get confused. Rep detection fixed (32 phantom → 16 real).
- Conclusion: deadlift stays **experimental**; it needs a stable side view and clean reps.

### Bench — `*Bench.mp4`

- Detection 10–11/20, wrists ~0.5, legs ~0.15 (supine, limbs off-frame). **Unsupported**:
  the joints that matter don't track reliably.

## Synthetic only (logic verified, not on real data)

- **Stereo**: calibration, triangulation and auto-sync are verified on synthetic
  scenes/checkerboards with controlled noise (triangulation exact up to noise; with 2 px of
  jitter, ~2–5 cm error at 2 m). **Not** tested with two physical calibrated cameras.
- **Running**: scoring and phase detection verified on realistic synthetic signals; **not**
  yet validated on real running video.

## Environment

- Tested on macOS, Python 3.9, in a dedicated virtualenv (`numpy<2`, mediapipe 0.10.35).
- The `base` environment had a native TensorFlow that wouldn't load — the reason MediaPipe is
  imported lazily (DECISIONS.md #1), which keeps the core and tests runnable regardless.
