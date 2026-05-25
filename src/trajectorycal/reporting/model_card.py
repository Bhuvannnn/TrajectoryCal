"""Model card rendering (Markdown + HTML).

See docs/PROMPTS.md Phase 7.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast


@dataclass
class ModelCardContext:
    """Inputs for model card generation."""

    metrics: dict[str, Any]
    ood_metrics: dict[str, Any] | None = None
    feature_importance: list[tuple[str, float]] = field(default_factory=list)
    cluster_summary: dict[str, Any] | None = None
    figure_paths: list[str] = field(default_factory=list)
    drift_html_path: str | None = None
    limitations: list[str] = field(default_factory=list)


def _scorer_by_name(metrics: dict[str, Any], name: str) -> dict[str, Any] | None:
    for scorer in metrics.get("scorers", []):
        if scorer.get("name") == name:
            return cast(dict[str, Any], scorer)
    return None


def _format_metrics_table(metrics: dict[str, Any]) -> str:
    lines = ["| Scorer | ECE | Brier | AUROC |", "|--------|-----|-------|-------|"]
    for scorer in metrics.get("scorers", []):
        lines.append(
            f"| {scorer['name']} | {scorer['ece']:.4f} | {scorer['brier']:.4f} | "
            f"{scorer['auroc']:.4f} |"
        )
    return "\n".join(lines)


def render_model_card_md(ctx: ModelCardContext) -> str:
    """Render model card as Markdown."""
    cal = _scorer_by_name(ctx.metrics, "logistic_calibrator") or {}
    improvement = ctx.metrics.get("ece_improvement_vs_last_step_pct")

    lines = [
        "# TrajectoryCal Model Card",
        "",
        "## Intended use",
        "",
        "Trajectory-level confidence calibration for AI agent runs. The GAC bundle",
        "standardizes HTC-inspired features and outputs a calibrated P(success) used",
        "by the runtime policy engine (continue, verifier, escalate, stop).",
        "",
        "**In scope:** offline evaluation on synthetic multi-domain trajectories; online",
        "scoring via FastAPI for demo LangGraph agents.",
        "",
        "**Out of scope:** production safety guarantees, PII handling, or paid LLM APIs",
        "(demo defaults to mock LLM).",
        "",
        "## Metrics (validation)",
        "",
        _format_metrics_table(ctx.metrics),
        "",
    ]

    if improvement is not None:
        lines.extend(
            [
                f"ECE improvement vs last-step baseline: **{improvement:.1f}%** "
                "(from `reports/metrics.json`).",
                "",
            ]
        )

    if cal:
        lines.extend(
            [
                "Primary calibrator (`logistic_calibrator`):",
                f"- ECE: **{cal.get('ece', 0):.4f}**",
                f"- Brier: **{cal.get('brier', 0):.4f}**",
                f"- AUROC: **{cal.get('auroc', 0):.4f}**",
                "",
            ]
        )

    lines.extend(["## Baselines", ""])
    for scorer in ctx.metrics.get("scorers", []):
        if scorer["name"] == "logistic_calibrator":
            continue
        lines.append(
            f"- **{scorer['name']}**: ECE={scorer['ece']:.4f}, "
            f"Brier={scorer['brier']:.4f}, AUROC={scorer['auroc']:.4f}"
        )
    lines.append("")

    if ctx.ood_metrics:
        ood = ctx.ood_metrics.get("metrics", {})
        lines.extend(
            [
                "## OOD transfer",
                "",
                f"- OOD domain: `{ctx.ood_metrics.get('ood_domain', 'unknown')}`",
                f"- Train domains: `{ctx.ood_metrics.get('train_domains', [])}`",
                f"- Protocol: {ctx.ood_metrics.get('transfer_protocol', 'n/a')}",
                f"- OOD ECE: **{ood.get('ece', 0):.4f}**",
                f"- OOD Brier: **{ood.get('brier', 0):.4f}**",
                f"- OOD AUROC: **{ood.get('auroc', 0):.4f}**",
                "",
            ]
        )

    if ctx.feature_importance:
        lines.extend(["## Feature importance (top 10)", ""])
        for name, value in ctx.feature_importance[:10]:
            lines.append(f"- `{name}`: {value:.4f}")
        lines.append("")

    if ctx.cluster_summary:
        lines.extend(["## Failure-mode clusters (k-means, k=5)", ""])
        for cluster_id, size in sorted(ctx.cluster_summary.get("cluster_sizes", {}).items()):
            fail_rate = ctx.cluster_summary.get("failure_rate_by_cluster", {}).get(cluster_id, 0)
            lines.append(f"- Cluster {cluster_id}: n={size}, failure_rate={fail_rate:.2%}")
        lines.append("")

    lines.extend(["## Figures", ""])
    for path in ctx.figure_paths:
        lines.append(f"![figure]({path})")
    lines.append("")

    if ctx.drift_html_path:
        lines.append(f"Drift report: `{ctx.drift_html_path}`")
        lines.append("")

    lines.extend(["## Limitations", ""])
    default_limits = [
        "Metrics are computed on synthetic trajectories unless you supply real labeled data.",
        "Contradiction and confidence features use heuristics when logprobs are absent.",
        "Policy thresholds are configuration defaults, not tuned per deployment.",
        "OOD evaluation uses a single held-out domain; real transfer may differ.",
    ]
    for item in ctx.limitations or default_limits:
        lines.append(f"- {item}")
    lines.append("")

    lines.extend(
        [
            "## Artifact",
            "",
            "Bundle: `artifacts/gac_calibrator.joblib` (GAC standardizer + L1 logistic).",
            "",
            "_Generated from reports/metrics.json and reports/ood_metrics.json._",
        ]
    )
    return "\n".join(lines)


def render_model_card_html(ctx: ModelCardContext) -> str:
    """Wrap Markdown content in minimal HTML with embedded figures."""
    md = render_model_card_md(ctx)
    body = "\n".join(f"<p>{html.escape(line)}</p>" if line else "<br/>" for line in md.splitlines())

    figures_html = ""
    for path in ctx.figure_paths:
        figures_html += f'<figure><img src="{html.escape(path)}" alt="figure"/></figure>\n'

    drift_section = ""
    if ctx.drift_html_path and Path(ctx.drift_html_path).exists():
        from trajectorycal.reporting.drift import drift_html_snippet

        snippet = drift_html_snippet(Path(ctx.drift_html_path))
        drift_section = f"<section><h2>Feature drift (Evidently)</h2>{snippet}</section>"

    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'/>"
        "<title>TrajectoryCal Model Card</title>"
        "<style>body{font-family:sans-serif;max-width:900px;margin:2rem auto;}"
        "img{max-width:100%;}</style></head><body>"
        f"<article>{body}</article>"
        f"<section>{figures_html}</section>"
        f"{drift_section}"
        "</body></html>"
    )


def write_model_card(
    ctx: ModelCardContext,
    *,
    md_path: Path,
    html_path: Path,
) -> tuple[Path, Path]:
    """Write Markdown and HTML model cards."""
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_model_card_md(ctx) + "\n", encoding="utf-8")
    html_path.write_text(render_model_card_html(ctx), encoding="utf-8")
    return md_path, html_path


def load_metrics_json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
