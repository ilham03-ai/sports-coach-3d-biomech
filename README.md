# Sports Coach 3D

Biomechanical analysis from phone or webcam video: pose estimation, joint angles and
symmetry, and a risk score with text feedback for squats and running. Deadlift is included
but experimental; bench isn't supported (see [VALIDATION.md](VALIDATION.md)).

The risk thresholds are practical heuristics, not clinically validated. This is a training
aid, not a substitute for a medical assessment.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Pose model (Tasks API). Variants: lite | full | heavy
curl -L -o models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

MediaPipe ≥ 0.10.x dropped `mp.solutions.pose`, so this uses the Tasks API
(`PoseLandmarker`), which needs the `.task` file above.

## Usage

```bash
# Monocular video
python analyze.py --video squat.mp4 --sport squat --output annotated.mp4

# Live from webcam or phone (DroidCam/Iriun/OBS virtual cam)
python analyze.py --camera 0 --sport running

# PDF report for the coach
python analyze.py --video squat.mp4 --sport squat --pdf report.pdf --athlete "Athlete Name"

# Stereo (metric 3D from two calibrated cameras)
python calibrate.py --left calib/left --right calib/right --pattern 9x6 --square 25 --out calib.json
python analyze.py --stereo left.mp4 right.mp4 --calib calib.json --sport squat
```

Sports: `squat`, `running`, `deadlift` (experimental).

## How it works

```
camera → PoseExtractor → BiomechanicsAnalyzer → RiskScorer → Visualizer / PDF
         (33 landmarks)   (angles, valgus,        (0–100 +
                           view, phases)           feedback)
```

| Module | Role |
|--------|------|
| `core/pose_extractor.py` | MediaPipe Tasks → world + image landmarks (lazy import) |
| `core/biomechanics.py` | angles, valgus, trunk lean, asymmetry, velocity, `detect_view` |
| `core/risk_scorer.py` | per-sport scoring, gated by view and visibility |
| `core/phase_detector.py` | squat/deadlift reps, foot-strikes and cadence in running |
| `core/session_analyzer.py` | per-rep scoring and the trend across reps |
| `core/report_pdf.py` | A4 PDF report (matplotlib only) |
| `core/stereo_*.py` | calibration, triangulation, sync, stereo pipeline |
| `ui/visualizer.py` | skeleton/metrics/badge overlay |

### View detection

Each metric is only valid in the plane the camera actually sees:

| Plane | Metrics | View |
|-------|---------|------|
| Coronal | valgus, bilateral asymmetry | front / back |
| Sagittal | joint flexion, fore/aft trunk lean | side |

`detect_view()` estimates orientation from the ratio of projected to real shoulder width
(roughly the cosine of torso yaw, exposed as `frontality`). Metrics outside the visible
plane are marked "not assessable" and dropped from the score instead of producing false
positives. Thresholds: `frontality ≥ 0.80` front, `≤ 0.50` side.

### Valgus and visibility gating

Valgus is the knee-width / ankle-width ratio in the frontal plane, not the
hip-knee-ankle angle (which closes up with squat depth and would flag healthy deep squats —
see [DECISIONS.md](DECISIONS.md)). Bilateral metrics are only emitted when both legs clear
0.85 visibility; otherwise the finding is "not assessable".

### Per-rep analysis

`session_analyzer` scores each rep on its own and reports the trend. A steady decline
(fatigue) is called out explicitly.

```
=== SESSIONE SQUAT — 14 fasi ===
  fase  1 @  6.21s : rischio  0/100 [BASSO]
  ...
  fase 13 @ 113.0s : rischio 50/100 [MODERATO]
  trend: +2.6 punti/fase
```

### Stereo

Monocular depth is inferred by the model. With two calibrated cameras it's measured by
triangulation (`cv2.triangulatePoints`) and covers all planes at once. On synthetic scenes
with 2 px of jitter the 3D error is ~2–5 cm at 2 m, dropping as the baseline widens (30–50 cm
is a good compromise). Not yet tested with two physical cameras — see [VALIDATION.md](VALIDATION.md).

## Tests

```bash
pip install pytest
pytest -q          # 34 tests, ~1.5s
```

Tests build synthetic `Keypoints` and don't need MediaPipe (lazy import), so they run even
where the native binary won't load. They include regressions for the three known bugs
(running valgus, velocity alignment, excluding "unknown" from the mean).

## Limitations

- A single view can't cover every metric (front: no fore/aft trunk lean; side: no valgus).
  In a deep front squat the rear leg is often occluded (~0.8), so bilateral valgus comes back
  not-assessable from one camera — that's the stereo use case.
- Thresholds are generic heuristics, not personalized per athlete.
- Deadlift is experimental (needs a stable side view); bench isn't supported.

## Not done yet

- Athlete profiles with personalized thresholds (age, level, injury history).
- Validation on real running footage and on a physical stereo pair.
- Key-frame overlay in the annotated video.

See [DECISIONS.md](DECISIONS.md) for the technical choices and trade-offs, and
[VALIDATION.md](VALIDATION.md) for what's been verified and how.
