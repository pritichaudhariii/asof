"""Render an experiment result as Markdown and as an SVG chart."""

from __future__ import annotations

from typing import Any

LABELS = {
    "correct": "point-in-time (event time and availability)",
    "event_time": "event time only",
    "snapshot": "snapshot join on the key",
}
SHORT = {"correct": "point-in-time", "event_time": "event time only", "snapshot": "snapshot join"}


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def render_markdown(result: dict[str, Any], chart: str | None = None) -> str:
    meta, production = result["meta"], result["production"]
    split = meta["split"]
    out = [
        "# Results",
        "",
        "Produced by `asof experiment` and `asof report`. One simulated payments world, one "
        "model class and one set of feature definitions; the only thing that changes between "
        "rows is the rule that joins features onto training rows.",
        "",
        f"- {meta['transactions']:,} transactions over {meta['days']} days, "
        f"{meta['cards']:,} cards, {meta['merchants']} merchants, fraud rate "
        f"{_pct(meta['fraud_rate'])}, {meta['chargebacks']:,} chargebacks.",
        f"- Days 0-{split['warmup']} warm-up, then {split['train']} days of training "
        f"({meta['rows_train']:,} rows), {split['validation']} days of validation "
        f"({meta['rows_validation']:,} rows), and the rest served in production "
        f"({meta['rows_production']:,} rows).",
        "- Validation features are built the same way as training features. Production "
        "features are read from the online store while history is replayed in arrival order.",
        "- AP is average precision. Recall is the share of fraud caught when the "
        f"highest-scored {_pct(meta['review_share'])} of transactions is reviewed.",
        "",
    ]
    if chart:
        out += [f"![Validation and production average precision by join rule]({chart})", ""]
    out += [
        "## What the join rule costs",
        "",
        "| Join rule | Training rows with a leaked value | Validation AP | Production AP | "
        "Change | Validation recall | Production recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in result["modes"]:
        audit = m["audit"]
        change = m["production_ap"] - m["validation_ap"]
        out.append(
            f"| {LABELS[m['mode']]} | {_pct(audit['rows_wrong'] / audit['rows'])} | "
            f"{m['validation_ap']:.3f} | {m['production_ap']:.3f} | {change:+.3f} | "
            f"{_pct(m['validation_recall'])} | {_pct(m['production_recall'])} |"
        )
    out += [
        "",
    ]
    if result.get("other_seeds"):
        out += [
            "The same comparison in other simulated worlds (validation AP → production AP):",
            "",
            "| Seed | " + " | ".join(SHORT[m["mode"]] for m in result["modes"]) + " |",
            "|---|" + "---|" * len(result["modes"]),
        ]
        for run in [{"seed": meta["seed"], "modes": result["modes"]}, *result["other_seeds"]]:
            cells = " | ".join(
                f"{m['validation_ap']:.3f} → {m['production_ap']:.3f}" for m in run["modes"]
            )
            out.append(f"| {run['seed']} | {cells} |")
        out.append("")
    out += [
        "## Why: the feature the leaky model learned to trust",
        "",
        "Share of fraudulent rows where `card_chargebacks_30d` is above zero, that is, where "
        "the features say this card already has a known fraud dispute.",
        "",
        "| Where | Share of fraud rows |",
        "|---|---|",
    ]
    for m in result["modes"]:
        out.append(
            f"| training set, {SHORT[m['mode']]} | "
            f"{_pct(m['fraud_rows_with_known_chargeback_training'])} |"
        )
    out += [
        f"| production, as served | {_pct(production['fraud_rows_with_known_chargeback'])} |",
        "",
        "## What the audit reports",
        "",
        "`asof audit` recomputes every feature under the point-in-time rule. *Not yet known* "
        "means the value matches a join on event time alone: it used events that had happened "
        "but that the system had not received. *Unexplained* means the value is not a "
        "point-in-time value under either rule. *Lead* is the median time after the prediction "
        "at which the value would first have been knowable.",
        "",
    ]
    for m in result["modes"]:
        audit = m["audit"]
        out += [
            f"### {LABELS[m['mode']]}",
            "",
            f"{audit['rows_wrong']:,} of {audit['rows']:,} rows carry at least one leaked value.",
            "",
        ]
        wrong = [f for f in audit["features"] if f["rows_wrong"]]
        if not wrong:
            out += ["Every value is point-in-time correct.", ""]
            continue
        out += [
            "| Feature | Rows wrong | Not yet known | Unexplained | Lead (days) |",
            "|---|---|---|---|---|",
        ]
        for f in wrong:
            lead = f"{f['median_lead_days']:.1f}" if f["median_lead_days"] else ""
            out.append(
                f"| `{f['name']}` | {f['rows_wrong']:,} | {f['not_yet_known']:,} | "
                f"{f['unexplained']:,} | {lead} |"
            )
        out.append("")
    skew = production["skew"]
    out += [
        "## Train/serve skew",
        "",
        f"All {skew['rows']:,} production rows were served from the online store and compared, "
        f"feature by feature, with the point-in-time training values for the same rows: "
        f"**{skew['rows_mismatched']} rows differ**.",
        "",
        "The same comparison with a serving bug injected, on every fifth production row. "
        "*Guard on* is the store as shipped under that fault; *guard off* removes the property "
        "that protects against it.",
        "",
        "| Fault | Guard | Rows compared | Mismatched, guard on | Mismatched, guard off |",
        "|---|---|---|---|---|",
    ]
    for f in result["skew_faults"]:
        on = "n/a" if f["guard_on"] is None else f"{f['guard_on']['rows_mismatched']:,}"
        out.append(
            f"| {f['fault']} | {f['guard']} | {f['rows']:,} | {on} | "
            f"{f['guard_off']['rows_mismatched']:,} |"
        )
    return "\n".join(out)


def render_chart(result: dict[str, Any]) -> str:
    """Grouped bars: validation and production AP for each join rule."""
    modes = result["modes"]
    width, height, left, bottom, top = 720, 380, 64, 64, 56
    plot_h = height - top - bottom
    group_w = (width - left - 24) / len(modes)
    bar_w = 84
    blue, orange, ink, muted, grid = "#0072B2", "#D55E00", "#1f2328", "#57606a", "#d0d7de"

    def y(value: float) -> float:
        return top + plot_h * (1 - value)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" aria-label="Validation and production average precision '
        'for three ways of joining features onto training rows">',
        "<style>text{font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;"
        f"fill:{ink}}}.s{{font-size:12px;fill:{muted}}}.v{{font-size:13px;font-weight:600}}"
        ".t{font-size:15px;font-weight:600}.g{font-size:13px;font-weight:600}</style>",
        f'<rect width="{width}" height="{height}" rx="10" fill="#ffffff"/>',
        f'<text x="{left}" y="26" class="t">Average precision before launch and in production</text>',
        f'<rect x="{width - 250}" y="14" width="12" height="12" rx="2" fill="{blue}"/>',
        f'<text x="{width - 232}" y="25" class="s">validation</text>',
        f'<rect x="{width - 150}" y="14" width="12" height="12" rx="2" fill="{orange}"/>',
        f'<text x="{width - 132}" y="25" class="s">production</text>',
    ]
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        parts.append(
            f'<line x1="{left}" y1="{y(tick):.1f}" x2="{width - 24}" y2="{y(tick):.1f}" '
            f'stroke="{grid}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y(tick) + 4:.1f}" class="s" text-anchor="end">{tick:.1f}</text>'
        )
    for i, m in enumerate(modes):
        centre = left + group_w * (i + 0.5)
        for offset, key, colour in (
            (-bar_w / 2 - 3, "validation_ap", blue),
            (bar_w / 2 + 3, "production_ap", orange),
        ):
            value = m[key]
            x = centre + offset - bar_w / 2
            parts.append(
                f'<rect x="{x:.1f}" y="{y(value):.1f}" width="{bar_w}" '
                f'height="{plot_h * value:.1f}" rx="3" fill="{colour}"/>'
            )
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{y(value) - 7:.1f}" class="v" '
                f'text-anchor="middle">{value:.2f}</text>'
            )
        parts.append(
            f'<text x="{centre:.1f}" y="{height - bottom + 24}" class="g" text-anchor="middle">'
            f"{SHORT[m['mode']]}</text>"
        )
        leaked = m["audit"]["rows_wrong"] / m["audit"]["rows"]
        parts.append(
            f'<text x="{centre:.1f}" y="{height - bottom + 42}" class="s" text-anchor="middle">'
            f"{_pct(leaked)} of training rows leaked</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts)
