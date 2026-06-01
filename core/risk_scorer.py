"""
Injury-risk score (0-100) and text feedback per movement.

The thresholds below are practical heuristics tuned to give sensible feedback on the test
videos. They are not clinically validated or fitted to a labelled dataset; treat them as
reasonable defaults. The rationale for the main calls (valgus as a ratio, view/visibility
gating, score aggregation) is in DECISIONS.md.

Note: comments and docstrings are English; the user-facing strings (labels, feedback,
corrections) are Italian on purpose — that's the coach-facing product copy.
"""
from dataclasses import dataclass, field
from typing import List
import numpy as np

# Per-finding severity bands (on the 0-100 score)
SEVERITY_WARNING, SEVERITY_DANGER = 30, 65
# Overall risk-level bands
LEVEL_MODERATE, LEVEL_HIGH = 25, 55
# Knee/ankle width ratio below which we flag the knees caving in.
# 1.0 = knees over ankles; <0.9 = knees collapsing inward.
VALGUS_RATIO_CUTOFF = 0.9

_VIEW_LABELS = {"frontal": "frontale", "sagittal": "laterale",
                "oblique": "obliqua", "unknown": "n/d"}


def _view_label(view: str) -> str:
    return _VIEW_LABELS.get(view, view)


@dataclass
class RiskFinding:
    label: str
    score: float          # 0-100, higher = worse
    severity: str         # ok | warning | danger | unknown
    feedback: str
    correction: str


@dataclass
class RiskReport:
    overall_score: float
    findings: List[RiskFinding] = field(default_factory=list)
    sport: str = ""
    view: str = ""
    frontality: float = 0.0

    @property
    def level(self) -> str:
        if self.overall_score < LEVEL_MODERATE:
            return "BASSO"
        if self.overall_score < LEVEL_HIGH:
            return "MODERATO"
        return "ALTO"

    def summary(self) -> str:
        lines = [
            f"=== RISCHIO {self.level} ({self.overall_score:.0f}/100) — {self.sport.upper()} ===",
            f"    Vista: {_view_label(self.view)} (frontality {self.frontality:.2f})",
        ]
        icons = {"ok": "✓", "warning": "⚠", "danger": "✗", "unknown": "?"}
        # unknown findings last, then worst score first
        for f in sorted(self.findings, key=lambda x: (x.severity == "unknown", -x.score)):
            if f.severity == "unknown":
                lines.append(f"  ? [--] {f.label}: {f.feedback}")
            else:
                lines.append(f"  {icons[f.severity]} [{f.score:.0f}] {f.label}: {f.feedback}")
                if f.severity != "ok":
                    lines.append(f"       → {f.correction}")
        return "\n".join(lines)


def _build_report(findings, sport, view, frontality) -> RiskReport:
    """Overall score = mean of the assessable findings (unknown ones excluded)."""
    scored = [f.score for f in findings if f.severity != "unknown"]
    overall = float(np.mean(scored)) if scored else 0.0
    return RiskReport(overall, findings, sport, view, frontality)


def _seq_view(metrics_seq: List[dict]):
    """Dominant view and median frontality over the sequence."""
    views = [m.get("view", "unknown") for m in metrics_seq]
    fronts = [m.get("frontality", 0.0) for m in metrics_seq]
    view = max(set(views), key=views.count) if views else "unknown"
    return view, (float(np.median(fronts)) if fronts else 0.0)


def _not_assessable(label: str, plane: str, view_label: str) -> RiskFinding:
    return RiskFinding(label, 0.0, "unknown",
                       f"non valutabile da vista {view_label} — richiede piano {plane}", "")


def _severity(score: float) -> str:
    if score < SEVERITY_WARNING:
        return "ok"
    if score < SEVERITY_DANGER:
        return "warning"
    return "danger"


class SquatRiskScorer:
    """Depth, valgus (ratio), trunk lean, bilateral asymmetry."""
    def score(self, metrics_seq: List[dict]) -> RiskReport:
        findings = []
        view, frontality = _seq_view(metrics_seq)
        is_frontal = view == "frontal"
        is_sagittal = view in ("sagittal", "oblique")
        view_label = _view_label(view)

        # score the deepest frame (min knee_flexion)
        m = metrics_seq[int(np.argmin([m.get("knee_flexion", 180) for m in metrics_seq]))]

        # knee angle: standing ~175°, parallel ~90°, deep ~40-60° (deep is fine)
        knee_min = m.get("knee_flexion", 180)
        if knee_min > 110:
            depth_score = 50.0
            fb = f"Squat troppo superficiale ({knee_min:.0f}°) — non raggiunge il parallelo"
            corr = "Scendere fino a cosce almeno parallele al suolo (≈ 90°)"
        elif knee_min < 30:
            depth_score = 25.0
            fb = f"Profondità estrema ({knee_min:.0f}°) — attenzione al butt-wink lombare"
            corr = "OK se la mobilità lo consente; sorvegliare la curva lombare sotto carico"
        else:
            depth_score = 0.0
            fb = f"Profondità ottimale ({knee_min:.0f}°)"
            corr = ""
        findings.append(RiskFinding("Profondità squat", depth_score, _severity(depth_score), fb, corr))

        if not is_frontal:
            findings.append(_not_assessable("Valgismo ginocchio", "coronale (frontale)", view_label))
        elif "knee_valgus_ratio" not in m:
            findings.append(_not_assessable("Valgismo ginocchio",
                                            "coronale (gambe poco visibili)", view_label))
        else:
            ratio = m["knee_valgus_ratio"]
            if ratio < VALGUS_RATIO_CUTOFF:
                valgus_score = min(95, (VALGUS_RATIO_CUTOFF - ratio) * 250)
                fb = f"Ginocchia in valgo (ratio {ratio:.2f} < {VALGUS_RATIO_CUTOFF}) — rischio LCA/menisco"
                corr = "Rinforzo gluteo medio; cue 'ginocchia in fuori, spingi il pavimento'"
            else:
                valgus_score = 0.0
                fb = f"Tracking ginocchia corretto (ratio {ratio:.2f})"
                corr = ""
            findings.append(RiskFinding("Valgismo ginocchio", valgus_score, _severity(valgus_score), fb, corr))

        # fore/aft trunk lean only reads from the side
        if not is_sagittal:
            findings.append(_not_assessable("Inclinazione tronco", "sagittale (laterale)", view_label))
        else:
            trunk = m.get("trunk_lean", 0)
            if trunk > 45:
                t_score = min(90, (trunk - 30) * 2)
                fb = f"Tronco troppo inclinato ({trunk:.0f}°) — sovraccarico lombare"
                corr = "Rinforzare core; alzare lo sguardo; scaricare bilanciere se presente"
            elif trunk < 5:
                t_score = 30.0
                fb = f"Tronco troppo verticale ({trunk:.0f}°) — compensazione tibiale"
                corr = "Lavorare su mobilità dell'anca"
            else:
                t_score = 0.0
                fb = f"Inclinazione tronco nella norma ({trunk:.0f}°)"
                corr = ""
            findings.append(RiskFinding("Inclinazione tronco", t_score, _severity(t_score), fb, corr))

        if not is_frontal:
            findings.append(_not_assessable("Simmetria carico", "coronale (frontale)", view_label))
        elif "knee_asymmetry" not in m:
            findings.append(_not_assessable("Simmetria carico",
                                            "coronale (gambe poco visibili)", view_label))
        else:
            asym = m.get("knee_asymmetry", 0)
            if asym > 15:
                a_score = min(85, asym * 2)
                fb = f"Asimmetria carico ginocchia ({asym:.0f}%) — rischio overuse monolaterale"
                corr = "Esercizi monopodalici; valutare LLD (discrepanza arti)"
            else:
                a_score = 0.0
                fb = f"Carico simmetrico ({asym:.0f}%)"
                corr = ""
            findings.append(RiskFinding("Simmetria carico", a_score, _severity(a_score), fb, corr))

        return _build_report(findings, "squat", view, frontality)


class RunningRiskScorer:
    """Trunk posture, dynamic valgus (ratio), overstriding."""
    def score(self, metrics_seq: List[dict]) -> RiskReport:
        findings = []
        view, frontality = _seq_view(metrics_seq)
        is_frontal = view == "frontal"
        is_sagittal = view in ("sagittal", "oblique")
        view_label = _view_label(view)

        trunk_vals = [m["trunk_lean"] for m in metrics_seq if "trunk_lean" in m]
        valgus_ratios = [m["knee_valgus_ratio"] for m in metrics_seq if "knee_valgus_ratio" in m]
        knee_l = [m["knee_angle_left"] for m in metrics_seq if "knee_angle_left" in m]
        knee_r = [m["knee_angle_right"] for m in metrics_seq if "knee_angle_right" in m]

        # trunk lean ~5-10° forward is ideal; side view only
        if not is_sagittal:
            findings.append(_not_assessable("Postura tronco", "sagittale (laterale)", view_label))
        elif trunk_vals:
            mean_trunk = float(np.mean(trunk_vals))
            if mean_trunk < 3:
                ts = 40.0
                fb = f"Postura troppo eretta ({mean_trunk:.0f}°) — ridotta propulsione"
                corr = "Inclinare leggermente il tronco in avanti"
            elif mean_trunk > 15:
                ts = 60.0
                fb = f"Eccessiva inclinazione ({mean_trunk:.0f}°) — compressione lombare"
                corr = "Attivare core; ridurre stanchezza o peso del carico dorsale"
            else:
                ts = 0.0
                fb = f"Postura corsa corretta ({mean_trunk:.0f}°)"
                corr = ""
            findings.append(RiskFinding("Postura tronco", ts, _severity(ts), fb, corr))

        # worst stance frame = 10th percentile of the ratio
        if not is_frontal:
            findings.append(_not_assessable("Valgismo dinamico", "coronale (frontale/posteriore)", view_label))
        elif not valgus_ratios:
            findings.append(_not_assessable("Valgismo dinamico", "coronale (gambe poco visibili)", view_label))
        else:
            worst = float(np.percentile(valgus_ratios, 10))
            if worst < VALGUS_RATIO_CUTOFF:
                vs = min(95, (VALGUS_RATIO_CUTOFF - worst) * 250)
                fb = f"Valgismo dinamico in appoggio (ratio {worst:.2f} < {VALGUS_RATIO_CUTOFF})"
                corr = "Rinforzo hip abduction (gluteo medio); ridurre passo; scarpe stabili"
            else:
                vs = 0.0
                fb = f"Allineamento arto inferiore corretto (ratio {worst:.2f})"
                corr = ""
            findings.append(RiskFinding("Valgismo dinamico", vs, _severity(vs), fb, corr))

        # overstriding: knee nearly extended at footstrike
        if not is_sagittal:
            findings.append(_not_assessable("Overstriding", "sagittale (laterale)", view_label))
        elif knee_l and knee_r:
            max_knee = float(np.percentile(knee_l + knee_r, 90))
            if max_knee > 160:
                os_score = min(80, (max_knee - 155) * 4)
                fb = f"Overstriding rilevato (ginocchio {max_knee:.0f}° all'appoggio)"
                corr = "Accorciare il passo del 5–10%; aumentare cadenza a ≥ 170 passi/min"
            else:
                os_score = 0.0
                fb = "Lunghezza falcata adeguata"
                corr = ""
            findings.append(RiskFinding("Overstriding", os_score, _severity(os_score), fb, corr))

        return _build_report(findings, "running", view, frontality)


class DeadliftRiskScorer:
    """
    Experimental. From a near-frontal view only the vertical/symmetry signals are reliable;
    lumbar rounding (the main risk) needs a side view and is reported as not-assessable here.
    See DECISIONS.md and the README limitations.

    - hip/shoulder sync: if the hips rise well before the shoulders the lift turns into a
      good-morning (rolling/stripper deadlift) → lumbar overload.
    - bar tilt: wrist height difference → asymmetric pull.
    """
    def score(self, metrics_seq: List[dict]) -> RiskReport:
        from .phase_detector import deadlift_segments
        findings = []
        view, frontality = _seq_view(metrics_seq)
        view_label = _view_label(view)

        # rolling: compare hip vs shoulder rise over the first 40% of each pull
        hip_y = np.array([m.get("hip_center_y", np.nan) for m in metrics_seq], dtype=float)
        sh_y = np.array([m.get("shoulder_center_y", np.nan) for m in metrics_seq], dtype=float)
        ratios = []
        if not np.isnan(hip_y).all():
            hy = np.nan_to_num(hip_y, nan=np.nanmedian(hip_y))
            sy = np.nan_to_num(sh_y, nan=np.nanmedian(sh_y))
            for s, lo in deadlift_segments(metrics_seq):
                early_end = s + max(1, int((lo - s) * 0.4))
                hip_rise = hy[s] - hy[early_end]   # y decreases going up → positive
                sh_rise = sy[s] - sy[early_end]
                if hip_rise > 1e-4:
                    ratios.append(hip_rise / (sh_rise + 1e-4))

        if ratios:
            med = float(np.median(ratios))
            if med < 0.5:   # implausible (shoulders rising more than hips) → noisy segmentation
                findings.append(_not_assessable("Sincronia anca/spalle",
                                                "movimento non ciclico/stabile", view_label))
            elif med > 1.6:   # hips clearly outrunning the shoulders
                r_score = min(90, (med - 1.0) * 60)
                fb = f"Anche salgono prima delle spalle (ratio {med:.1f}) — rolling deadlift"
                corr = "Spingi col petto in alto; anche e spalle salgono INSIEME; ingaggia i dorsali"
                findings.append(RiskFinding("Sincronia anca/spalle", r_score, _severity(r_score), fb, corr))
            else:
                fb = f"Salita sincrona anca/spalle (ratio {med:.1f})"
                findings.append(RiskFinding("Sincronia anca/spalle", 0.0, "ok", fb, ""))

        tilts = [m["bar_tilt"] for m in metrics_seq if "bar_tilt" in m]
        if tilts:
            med_tilt = float(np.median(tilts))
            if med_tilt > 0.12:
                t_score = min(80, (med_tilt - 0.05) * 400)
                fb = f"Barra non livellata (tilt {med_tilt:.2f}) — tiro asimmetrico"
                corr = "Presa simmetrica; spingi i piedi in modo uguale; controlla il setup"
            else:
                t_score = 0.0
                fb = f"Barra livellata (tilt {med_tilt:.2f})"
                corr = ""
            findings.append(RiskFinding("Livellamento barra", t_score, _severity(t_score), fb, corr))

        findings.append(_not_assessable("Schiena neutra (rounding)", "sagittale (laterale)",
                                        "frontale" if view == "frontal" else view))
        return _build_report(findings, "deadlift", view, frontality)


SCORERS = {
    "squat": SquatRiskScorer(),
    "running": RunningRiskScorer(),
    "deadlift": DeadliftRiskScorer(),
}


def score_movement(sport: str, metrics_seq: List[dict]) -> RiskReport:
    scorer = SCORERS.get(sport)
    if not scorer:
        raise ValueError(f"Sport non supportato: {sport}. Disponibili: {list(SCORERS)}")
    return scorer.score(metrics_seq)
