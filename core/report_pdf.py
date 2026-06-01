"""
Coach/physio PDF report from an analysis. matplotlib only — no extra dependency.

A4 layout: header (sport, date, risk level), overall score + findings table (with
corrections), the annotated key frame, and the per-rep risk chart with the fatigue trend.
The rendered text is Italian (coach-facing); code/comments are English.
"""
import datetime
import textwrap
from typing import Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import cv2

from .risk_scorer import RiskReport

_LEVEL_COLOR = {"BASSO": "#2e7d32", "MODERATO": "#ef6c00", "ALTO": "#c62828"}
_SEV_COLOR = {"ok": "#2e7d32", "warning": "#ef6c00", "danger": "#c62828", "unknown": "#9e9e9e"}
_SEV_ICON = {"ok": "OK", "warning": "!", "danger": "X", "unknown": "?"}
_SPORT_IT = {"squat": "Squat", "running": "Corsa", "deadlift": "Stacco"}


def _draw_header(ax, sport, report: RiskReport, athlete, date_str):
    ax.axis("off")
    color = _LEVEL_COLOR.get(report.level, "#555")
    ax.add_patch(FancyBboxPatch((0, 0.62), 1, 0.38, boxstyle="round,pad=0.01",
                                linewidth=0, facecolor=color, transform=ax.transAxes))
    ax.text(0.02, 0.80, "REPORT BIOMECCANICO", color="white", fontsize=15,
            fontweight="bold", transform=ax.transAxes, va="center")
    ax.text(0.02, 0.69, f"{_SPORT_IT.get(sport, sport.title())}  •  {date_str}"
            + (f"  •  {athlete}" if athlete else ""),
            color="white", fontsize=10, transform=ax.transAxes, va="center")
    # score gauge
    ax.text(0.98, 0.80, f"{report.overall_score:.0f}", color="white", fontsize=30,
            fontweight="bold", transform=ax.transAxes, va="center", ha="right")
    ax.text(0.98, 0.66, f"/100  RISCHIO {report.level}", color="white", fontsize=10,
            transform=ax.transAxes, va="center", ha="right")
    view_lbl = {"frontal": "frontale", "sagittal": "laterale", "oblique": "obliqua",
                "unknown": "n/d"}.get(report.view, report.view)
    ax.text(0.02, 0.50, f"Vista rilevata: {view_lbl}  (frontality {report.frontality:.2f})",
            fontsize=9, color="#444", transform=ax.transAxes, va="center")


def _draw_findings(ax, report: RiskReport):
    ax.axis("off")
    ax.text(0.0, 1.0, "Valutazione tecnica", fontsize=12, fontweight="bold",
            transform=ax.transAxes, va="top")
    y = 0.95
    LINE = 0.030          # line height
    WRAP_FB, WRAP_CORR = 46, 44
    ordered = sorted(report.findings, key=lambda f: (f.severity == "unknown", -f.score))
    for f in ordered:
        col = _SEV_COLOR.get(f.severity, "#555")
        ax.add_patch(plt.Rectangle((0.0, y - 0.028), 0.022, 0.026, color=col,
                                   transform=ax.transAxes, clip_on=False))
        score_txt = "--" if f.severity == "unknown" else f"{f.score:.0f}"
        ax.text(0.04, y, f"[{score_txt}] {f.label}", fontsize=10, fontweight="bold",
                color=col, transform=ax.transAxes, va="top")
        y -= LINE
        for line in textwrap.wrap(f.feedback, WRAP_FB):
            ax.text(0.04, y, line, fontsize=8.3, color="#222",
                    transform=ax.transAxes, va="top")
            y -= LINE * 0.92
        if f.correction:
            for j, line in enumerate(textwrap.wrap(f.correction, WRAP_CORR)):
                prefix = "→ " if j == 0 else "   "
                ax.text(0.05, y, prefix + line, fontsize=8, color="#1565c0",
                        style="italic", transform=ax.transAxes, va="top")
                y -= LINE * 0.92
        y -= LINE * 0.5   # gap between findings


def _draw_keyframe(ax, image_bgr):
    ax.axis("off")
    if image_bgr is None:
        ax.text(0.5, 0.5, "(nessun frame chiave)", ha="center", va="center",
                fontsize=9, color="#999", transform=ax.transAxes)
        return
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    ax.imshow(rgb)
    ax.set_title("Frame chiave (fase critica)", fontsize=10)


def _draw_session(ax, session):
    if session is None or not session.reps:
        ax.axis("off")
        ax.text(0.5, 0.5, "(analisi per-ripetizione non disponibile)", ha="center",
                va="center", fontsize=9, color="#999", transform=ax.transAxes)
        return
    scores = [r.overall_score for r in session.reps]
    x = np.arange(1, len(scores) + 1)
    colors = [_LEVEL_COLOR.get(r.report.level, "#999") for r in session.reps]
    ax.bar(x, scores, color=colors, width=0.7)
    # trend line
    if len(scores) >= 2:
        z = np.polyfit(x, scores, 1)
        ax.plot(x, np.poly1d(z)(x), "--", color="#333", linewidth=1.2,
                label=f"trend {z[0]:+.1f}/fase")
        ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"Rischio per fase ({len(scores)} ripetizioni/falcate)", fontsize=11)
    ax.set_xlabel("fase", fontsize=9)
    ax.set_ylabel("rischio /100", fontsize=9)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    if session.fatigue_flag:
        ax.text(0.5, 0.93, "AFFATICAMENTO: tecnica in peggioramento — rischio crescente",
                transform=ax.transAxes, ha="center", fontsize=9, color="#c62828",
                fontweight="bold")


def generate_pdf_report(output_path: str, sport: str, report: RiskReport,
                        session=None, annotated_image=None, athlete: str = "",
                        date: Optional[datetime.date] = None):
    date_str = (date or datetime.date.today()).strftime("%d/%m/%Y")

    with PdfPages(output_path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
        gs = fig.add_gridspec(3, 2, height_ratios=[0.5, 1.7, 1.3],
                              hspace=0.25, wspace=0.18,
                              left=0.07, right=0.95, top=0.96, bottom=0.07)

        _draw_header(fig.add_subplot(gs[0, :]), sport, report, athlete, date_str)
        _draw_findings(fig.add_subplot(gs[1, 0]), report)
        _draw_keyframe(fig.add_subplot(gs[1, 1]), annotated_image)
        _draw_session(fig.add_subplot(gs[2, :]), session)

        fig.text(0.07, 0.025,
                 "Sports Coach 3D. Soglie euristiche, non validate clinicamente — "
                 "supporto all'allenamento, non una diagnosi medica.",
                 fontsize=7, color="#888")
        pdf.savefig(fig)
        plt.close(fig)

    return output_path
