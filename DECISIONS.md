# Technical decisions

Notes on the non-obvious choices and their trade-offs. Most came out of problems hit while
testing on real video, not from up-front design.

## 1. MediaPipe Tasks API, imported lazily

MediaPipe ≥ 0.10.35 dropped `mp.solutions.pose`; we use the Tasks API (`PoseLandmarker`),
which needs a `.task` model file downloaded separately. The `import mediapipe` lives inside
`PoseExtractor.__init__`, not at module level.

- **Why**: the MediaPipe native binary may fail to load (e.g. a broken TensorFlow in the
  environment). With the lazy import, the rest of the core and the whole test suite stay
  usable anyway.
- **Cost**: a ~9 MB model file has to be shipped; the first `PoseExtractor` pays the model load.

## 2. Monocular by default, stereo optional

- **Why**: monocular runs off one phone with zero setup. Stereo measures depth by
  triangulation but needs checkerboard calibration and sync.
- **Cost**: in monocular, depth is *inferred* by the model, so metrics living in the plane
  not facing the camera are unreliable (see #4, #5).

## 3. Valgus as knee/ankle width ratio, not the hip-knee-ankle angle

Found while testing `DeepSquat.mp4`: the hip-knee-ankle angle in the frontal plane **closes
up with squat depth**, flagging "valgus" even on a perfectly aligned leg. The knee-width /
ankle-width ratio measures only mediolateral deviation and is depth-independent.

- **Cost**: it's bilateral, needs both legs visible, and can't isolate a single leg.

## 4. Visibility gating at 0.85 (no made-up numbers)

Bilateral metrics are only emitted if every landmark involved clears 0.85 visibility;
otherwise the finding becomes "not assessable".

- **Why**: with the rear leg at ~0.80 (occluded), MediaPipe returned plausible but wrong
  angles (one knee at 31° while the other was 59°).
- **Cost**: in a deep front squat the rear leg is nearly always ~0.80, so from a single
  camera valgus often comes back not-assessable. Honest, but it limits the single-camera
  case and is the reason stereo exists.

## 5. `frontality` ≈ cos(yaw) as a view proxy

Orientation is estimated from projected vs real shoulder width, normalized by torso height.
Simple, no extra model.

- **Known failure**: gear that widens the shoulder line (a barbell in the rack) can fool it —
  measured "frontal 1.00" on a near-side deadlift. The visibility gate (#4) is the backstop,
  so the two checks complement each other.

## 6. Score = mean of assessable findings ("unknown" excluded)

- **Why**: simple and transparent; a coach still reads the per-finding detail.
- **Cost**: a single severe fault gets diluted (valgus 50 + three zeros → ~12 overall).
  The per-finding detail and the per-rep analysis make up for it. A weighted mean or a max
  would punish a single fault harder but read less clearly.

## 7. Rep detection with amplitude-based prominence, not std

`find_peaks` with prominence = 40% of the signal's real range (5th–95th percentile).

- **Why**: with std as the threshold, the deadlift counted 32 phantom reps (micro-oscillations);
  with amplitude it drops to 16 real ones.
- **Cost**: it assumes reasonably clean, cyclic reps; on demonstration footage (walking,
  setup) segmentation stays rough.

## 8. Deadlift experimental, bench unsupported

- **Why**: only built what the data supports. Deadlifts track well but the form metrics
  (sync, bar tilt) weren't validated on real footage; bench from supine has wrists (~0.5)
  and legs (~0.15) that don't track.
- **Cost**: fewer sports covered, but no metric passed off as reliable.

## 9. PDF with matplotlib, not reportlab

- **Why**: matplotlib is already present (MediaPipe dependency); one figure with chart +
  image + text, no new dependency.
- **Cost**: layout is fiddlier than a dedicated PDF library for multi-page reports.

## 10. Tests on synthetic `Keypoints`, no MediaPipe

- **Why**: fast, portable, runnable even where the native binary won't load.
- **Cost**: they don't cover MediaPipe extraction itself, which is validated by hand on real
  video (see VALIDATION.md).
