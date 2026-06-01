#!/usr/bin/env python3
"""
Main entry point. CLI output is Italian (coach-facing); code/comments are English.

    python analyze.py --video squat.mp4 --sport squat
    python analyze.py --camera 0 --sport running
    python analyze.py --video run.mp4 --sport running --output report.mp4
    # stereo (metric 3D, two calibrated cameras):
    python analyze.py --stereo left.mp4 right.mp4 --calib calib.json --sport squat
"""
from __future__ import annotations

import argparse
import sys
import os
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from core.pose_extractor import PoseExtractor
from core.biomechanics import BiomechanicsAnalyzer
from core.risk_scorer import score_movement
from core.phase_detector import detect_gait_events, estimate_cadence
from core.session_analyzer import analyze_session
from ui.visualizer import draw_skeleton, draw_metrics, draw_risk_badge


def print_phases(keypoints_seq, metrics_seq, sport):
    """Print cadence (running) and the per-phase analysis with the fatigue trend."""
    if sport == "running":
        events = detect_gait_events(keypoints_seq)
        cad = estimate_cadence(events)
        nl = sum(1 for e in events if e.side == "left")
        nr = sum(1 for e in events if e.side == "right")
        line = f"\n[•] Foot-strike: {nl} sx / {nr} dx"
        if cad:
            line += f" — cadenza ~{cad:.0f} passi/min"
        print(line)

    session = analyze_session(keypoints_seq, metrics_seq, sport)
    if session.reps:
        print("\n" + session.summary())


def _key_frame_index(keypoints_seq, metrics_seq, sport):
    """Frame to show in the report (squat bottom / first foot-strike / setup)."""
    from core.phase_detector import detect_squat_reps, detect_gait_events, detect_deadlift_reps
    try:
        if sport == "squat":
            reps = detect_squat_reps(keypoints_seq, metrics_seq)
            if reps:
                return reps[len(reps) // 2].bottom_idx   # a middle rep, not setup/final
        elif sport == "running":
            ev = detect_gait_events(keypoints_seq)
            if ev:
                return ev[len(ev) // 2].idx
        elif sport == "deadlift":
            reps = detect_deadlift_reps(keypoints_seq, metrics_seq)
            if reps:
                return reps[len(reps) // 2].setup_idx
    except Exception:
        pass
    knee = [m.get("knee_flexion", 180) for m in metrics_seq]  # fallback: deepest frame
    return int(np.argmin(knee)) if knee else 0


def _build_key_frame(frames, keypoints_seq, metrics_seq, sport, report):
    """Annotated key frame (skeleton + metrics + badge) for the PDF."""
    if not frames:
        return None
    i = min(_key_frame_index(keypoints_seq, metrics_seq, sport), len(frames) - 1)
    out = draw_skeleton(frames[i], keypoints_seq[i])
    out = draw_metrics(out, metrics_seq[i])
    out = draw_risk_badge(out, report)
    return out


def analyze_file(video_path: str, sport: str, output_path: str | None = None,
                 pdf_path: str | None = None, athlete: str = ""):
    extractor = PoseExtractor(running_mode="video")
    analyzer = BiomechanicsAnalyzer()

    print(f"[•] Estrazione pose da: {video_path}")
    frames, keypoints_seq = extractor.extract_video(video_path, fps_sample=30)
    extractor.close()

    if not keypoints_seq:
        print("[✗] Nessun soggetto rilevato nel video.")
        return

    print(f"[•] {len(keypoints_seq)} frame analizzati")

    metrics_seq = analyzer.analyze_sequence(keypoints_seq)
    report = score_movement(sport, metrics_seq)
    print("\n" + report.summary())
    print_phases(keypoints_seq, metrics_seq, sport)

    if output_path:
        _write_annotated_video(video_path, frames, keypoints_seq, metrics_seq, report, output_path)
        print(f"\n[✓] Video annotato salvato: {output_path}")

    if pdf_path:
        _export_pdf(pdf_path, sport, report, keypoints_seq, metrics_seq, frames, athlete)


def _export_pdf(pdf_path, sport, report, keypoints_seq, metrics_seq, frames, athlete):
    from core.session_analyzer import analyze_session
    from core.report_pdf import generate_pdf_report
    session = None
    try:
        session = analyze_session(keypoints_seq, metrics_seq, sport)
    except ValueError:
        pass
    key_frame = _build_key_frame(frames, keypoints_seq, metrics_seq, sport, report)
    generate_pdf_report(pdf_path, sport, report, session=session,
                        annotated_image=key_frame, athlete=athlete)
    print(f"[✓] Report PDF salvato: {pdf_path}")


def analyze_live(camera_id: int, sport: str):
    extractor = PoseExtractor(running_mode="video")  # camera supplies timestamps
    analyzer = BiomechanicsAnalyzer()
    cap = cv2.VideoCapture(camera_id)

    buffer_kp, buffer_frames = [], []
    frame_idx = 0

    print(f"[•] Avvio analisi live — camera {camera_id} — sport: {sport}")
    print("    Premi 'q' per uscire, 's' per salvare report")

    current_report = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ts = cap.get(cv2.CAP_PROP_POS_MSEC)
        kp = extractor.extract(frame, timestamp_ms=ts)
        display = frame.copy()

        if kp:
            buffer_kp.append(kp)
            buffer_frames.append(frame)
            if len(buffer_kp) > 90:  # 3s sliding window @ 30fps
                buffer_kp.pop(0)
                buffer_frames.pop(0)

            metrics = analyzer.analyze_frame(kp)
            display = draw_skeleton(display, kp)
            display = draw_metrics(display, metrics)

            # recompute the report every 30 frames
            if frame_idx % 30 == 0 and len(buffer_kp) >= 10:
                metrics_seq = analyzer.analyze_sequence(buffer_kp)
                current_report = score_movement(sport, metrics_seq)

        if current_report:
            display = draw_risk_badge(display, current_report)

        cv2.imshow(f"Sports Coach 3D — {sport}", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s') and current_report:
            print("\n" + current_report.summary())

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()


def _write_annotated_video(src_path, frames, keypoints_seq, metrics_seq, report, out_path):
    if not frames:
        return
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, 30, (w, h))
    analyzer_ref = BiomechanicsAnalyzer()
    for frame, kp, metrics in zip(frames, keypoints_seq, metrics_seq):
        out = draw_skeleton(frame, kp)
        out = draw_metrics(out, metrics)
        out = draw_risk_badge(out, report)
        writer.write(out)
    writer.release()


def analyze_stereo(left_path: str, right_path: str, calib_path: str, sport: str,
                   output_path: str | None = None, pdf_path: str | None = None,
                   athlete: str = ""):
    from core.stereo_calibration import StereoCalibration
    from core.stereo_pipeline import StereoPoseExtractor

    calib = StereoCalibration.load(calib_path)
    print(f"[•] Calibrazione caricata (RMS {calib.rms:.3f}px, baseline "
          f"{np.linalg.norm(calib.T):.0f} unità)")
    stereo = StereoPoseExtractor(calib, running_mode="video")
    print(f"[•] Triangolazione 3D da: {left_path} + {right_path}")
    frames, keypoints_seq = stereo.extract_videos(left_path, right_path, fps_sample=30)
    off, corr = stereo.last_sync
    print(f"[•] Auto-sync: offset {off:+d} frame (correlazione {corr:.2f})")
    stereo.close()

    if not keypoints_seq:
        print("[✗] Nessun soggetto rilevato/triangolato.")
        return

    print(f"[•] {len(keypoints_seq)} frame 3D metrici ricostruiti")
    analyzer = BiomechanicsAnalyzer()
    metrics_seq = analyzer.analyze_sequence(keypoints_seq)
    report = score_movement(sport, metrics_seq)
    print("\n" + report.summary())
    print_phases(keypoints_seq, metrics_seq, sport)

    if output_path:
        _write_annotated_video(left_path, frames, keypoints_seq, metrics_seq, report, output_path)
        print(f"\n[✓] Video annotato salvato: {output_path}")

    if pdf_path:
        _export_pdf(pdf_path, sport, report, keypoints_seq, metrics_seq, frames, athlete)


def main():
    parser = argparse.ArgumentParser(description="Sports Biomechanics Analyzer")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="Percorso file video (monoculare)")
    src.add_argument("--camera", type=int, help="ID camera (es. 0)")
    src.add_argument("--stereo", nargs=2, metavar=("LEFT", "RIGHT"),
                     help="Due video sincronizzati per analisi 3D stereo")
    parser.add_argument("--calib", help="File calibrazione stereo (.json), richiesto con --stereo")
    parser.add_argument("--sport", required=True, choices=["squat", "running", "deadlift"],
                        help="Sport da analizzare")
    parser.add_argument("--output", help="Percorso video output annotato")
    parser.add_argument("--pdf", help="Percorso report PDF per l'allenatore")
    parser.add_argument("--athlete", default="", help="Nome atleta (opzionale, nel report)")
    args = parser.parse_args()

    if args.stereo:
        if not args.calib:
            parser.error("--stereo richiede --calib calib.json")
        analyze_stereo(args.stereo[0], args.stereo[1], args.calib, args.sport,
                       args.output, args.pdf, args.athlete)
    elif args.video:
        analyze_file(args.video, args.sport, args.output, args.pdf, args.athlete)
    else:
        analyze_live(args.camera, args.sport)


if __name__ == "__main__":
    main()
