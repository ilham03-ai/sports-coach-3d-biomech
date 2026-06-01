"""
Session-level analysis: score each rep/stride separately at its phase key-frame, then look
at the trend across reps. A steady decline (fatigue) is a strong injury predictor, so it's
called out explicitly. User-facing strings stay Italian (coach-facing copy).
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List
from .pose_extractor import Keypoints
from .risk_scorer import RiskReport, SquatRiskScorer, RunningRiskScorer, DeadliftRiskScorer
from .phase_detector import detect_squat_reps, detect_gait_events, detect_deadlift_reps


@dataclass
class RepScore:
    index: int
    time_ms: float
    overall_score: float
    report: RiskReport


@dataclass
class SessionReport:
    sport: str
    reps: List[RepScore] = field(default_factory=list)
    trend_slope: float = 0.0       # risk points per rep
    fatigue_flag: bool = False
    side_asymmetry: float = 0.0    # running only: L/R risk gap

    def summary(self) -> str:
        lines = [f"=== SESSIONE {self.sport.upper()} — {len(self.reps)} fasi ==="]
        for r in self.reps:
            lines.append(f"  fase {r.index:>2} @ {r.time_ms/1000:5.2f}s : "
                         f"rischio {r.overall_score:4.0f}/100 [{r.report.level}]")
        if len(self.reps) >= 3:
            arrow = "↑" if self.trend_slope > 0 else "↓"
            lines.append(f"  trend: {arrow} {self.trend_slope:+.1f} punti/fase")
            if self.fatigue_flag:
                lines.append("  ⚠ AFFATICAMENTO: la tecnica peggiora nelle fasi finali — "
                             "rischio infortunio crescente. Ridurre volume o recuperare.")
        if self.side_asymmetry > 0:
            lines.append(f"  asimmetria sx/dx: {self.side_asymmetry:.0f} punti di rischio")
        return "\n".join(lines)


def _trend(scores: List[float]) -> float:
    """Slope (risk points per rep) by linear fit; 0 if too few reps."""
    if len(scores) < 3:
        return 0.0
    return float(np.polyfit(np.arange(len(scores)), scores, 1)[0])


def analyze_squat_session(keypoints_seq: List[Keypoints], metrics_seq: List[dict]) -> SessionReport:
    reps = detect_squat_reps(keypoints_seq, metrics_seq)
    scorer = SquatRiskScorer()
    rep_scores: List[RepScore] = []
    for i, rep in enumerate(reps, 1):
        rep_report = scorer.score([metrics_seq[rep.bottom_idx]])
        rep_scores.append(RepScore(i, rep.bottom_time_ms, rep_report.overall_score, rep_report))

    scores = [r.overall_score for r in rep_scores]
    slope = _trend(scores)
    # fatigue: rising trend ≥ 5 pts/rep AND last rep clearly worse than the first
    fatigue = (slope >= 5.0 and len(scores) >= 3 and scores[-1] > scores[0] + 10)
    return SessionReport(sport="squat", reps=rep_scores,
                         trend_slope=slope, fatigue_flag=fatigue)


def analyze_running_session(keypoints_seq: List[Keypoints], metrics_seq: List[dict],
                            window: int = 3) -> SessionReport:
    events = detect_gait_events(keypoints_seq)
    scorer = RunningRiskScorer()
    rep_scores: List[RepScore] = []
    side_scores = {"left": [], "right": []}

    for i, ev in enumerate(events, 1):
        lo = max(0, ev.idx - window)
        hi = min(len(metrics_seq), ev.idx + window + 1)
        rep_report = scorer.score(metrics_seq[lo:hi])
        rep_scores.append(RepScore(i, ev.time_ms, rep_report.overall_score, rep_report))
        side_scores[ev.side].append(rep_report.overall_score)

    scores = [r.overall_score for r in rep_scores]
    slope = _trend(scores)
    fatigue = (slope >= 4.0 and len(scores) >= 4 and scores[-1] > scores[0] + 8)

    asym = 0.0
    if side_scores["left"] and side_scores["right"]:
        asym = abs(np.mean(side_scores["left"]) - np.mean(side_scores["right"]))

    return SessionReport(sport="running", reps=rep_scores, trend_slope=slope,
                         fatigue_flag=fatigue, side_asymmetry=float(asym))


def analyze_deadlift_session(keypoints_seq: List[Keypoints], metrics_seq: List[dict]) -> SessionReport:
    reps = detect_deadlift_reps(keypoints_seq, metrics_seq)
    scorer = DeadliftRiskScorer()
    rep_scores: List[RepScore] = []
    for i, rep in enumerate(reps, 1):
        # score each pull over its setup→lockout span (+ a little margin)
        lo = max(0, rep.setup_idx - 2)
        hi = min(len(metrics_seq), rep.lockout_idx + 3)
        rep_report = scorer.score(metrics_seq[lo:hi])
        rep_scores.append(RepScore(i, rep.setup_time_ms, rep_report.overall_score, rep_report))

    scores = [r.overall_score for r in rep_scores]
    slope = _trend(scores)
    fatigue = (slope >= 5.0 and len(scores) >= 3 and scores[-1] > scores[0] + 10)
    return SessionReport(sport="deadlift", reps=rep_scores,
                         trend_slope=slope, fatigue_flag=fatigue)


def analyze_session(keypoints_seq: List[Keypoints], metrics_seq: List[dict], sport: str) -> SessionReport:
    if sport == "squat":
        return analyze_squat_session(keypoints_seq, metrics_seq)
    if sport == "running":
        return analyze_running_session(keypoints_seq, metrics_seq)
    if sport == "deadlift":
        return analyze_deadlift_session(keypoints_seq, metrics_seq)
    raise ValueError(f"Sport non supportato: {sport}")  # matches risk_scorer's wording
