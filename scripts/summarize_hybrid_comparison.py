#!/usr/bin/env python3
"""Summarize seeded Isaac hybrid-method evaluations without promoting a policy.

The input directory may contain both raw evaluation JSON files and previously
generated summaries.  Only JSON objects with ``method``, ``successes`` and
``episodes`` fields are treated as evaluations.  The output is deterministic:
reports are ordered by their relative source path and no wall-clock timestamp
is embedded.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "g1-hybrid-comparison-v1"
Z_95 = 1.959963984540054
EMPTY_CUP_MASS_KG = 0.1547
FILLED_CUP_MASS_KG = 0.4491
MASS_MATCH_TOLERANCE_KG = 5.0e-4


def wilson_interval(
    successes: int, episodes: int, *, z: float = Z_95
) -> tuple[float, float]:
    """Return the two-sided Wilson score interval for a binomial proportion."""

    if isinstance(successes, bool) or isinstance(episodes, bool):
        raise ValueError("successes and episodes must be integer counts")
    if int(successes) != successes or int(episodes) != episodes:
        raise ValueError("successes and episodes must be integer counts")
    successes = int(successes)
    episodes = int(episodes)
    if episodes <= 0 or successes < 0 or successes > episodes:
        raise ValueError(
            f"invalid binomial counts: successes={successes}, episodes={episodes}"
        )
    if not math.isfinite(z) or z <= 0.0:
        raise ValueError("z must be finite and positive")
    proportion = successes / episodes
    z_squared = z * z
    denominator = 1.0 + z_squared / episodes
    center = (proportion + z_squared / (2.0 * episodes)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / episodes
            + z_squared / (4.0 * episodes * episodes)
        )
        / denominator
    )
    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)
    # Avoid tiny floating residues such as 2.8e-17 at the exact boundaries.
    if successes == 0:
        lower = 0.0
    if successes == episodes:
        upper = 1.0
    return lower, upper


def controller_role(report: Mapping[str, Any]) -> str:
    """Classify the controller without conflating learned and residual forms."""

    method = str(report.get("method", "unknown")).strip().lower()
    has_reference = bool(report.get("reference_plan"))
    if method in {"bc", "dagger"}:
        return "bounded_residual" if has_reference else "standalone_learned"
    if method == "dmp-ik":
        return "deterministic_reference"
    if method == "expert-prior":
        return "historic_reference"
    return "other"


def mass_variant(mass_kg: Any) -> str:
    """Name measured cup variants while retaining unknown future masses."""

    try:
        mass = float(mass_kg)
    except (TypeError, ValueError):
        return "unspecified"
    if not math.isfinite(mass):
        return "unspecified"
    if abs(mass - EMPTY_CUP_MASS_KG) <= MASS_MATCH_TOLERANCE_KG:
        return "empty"
    if abs(mass - FILLED_CUP_MASS_KG) <= MASS_MATCH_TOLERANCE_KG:
        return "filled"
    return f"custom-{mass:.4f}kg"


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"expected a finite number, got {value!r}")
    return number


def _normalize_report(
    report: Mapping[str, Any], source_report: str
) -> dict[str, Any]:
    successes = report["successes"]
    episodes = report["episodes"]
    if isinstance(successes, bool) or isinstance(episodes, bool):
        raise ValueError(f"{source_report}: counts cannot be booleans")
    if int(successes) != successes or int(episodes) != episodes:
        raise ValueError(f"{source_report}: counts must be integers")
    successes = int(successes)
    episodes = int(episodes)
    lower, upper = wilson_interval(successes, episodes)
    computed_rate = successes / episodes
    reported_rate = _optional_float(report.get("success_rate"))
    scene_raw = report.get("scene", {})
    if scene_raw is None:
        scene_raw = {}
    if not isinstance(scene_raw, Mapping):
        raise ValueError(f"{source_report}: scene must be a JSON object")
    mass_kg = _optional_float(scene_raw.get("cup_mass_kg"))
    source_approval = bool(report.get("deployment_approved", False))
    role = controller_role(report)

    normalized: dict[str, Any] = {
        "source_report": source_report,
        "method": str(report["method"]),
        "controller_role": role,
        "controller_label": {
            "bounded_residual": f"{report['method']} + bounded DMP-IK residual",
            "standalone_learned": f"standalone {report['method']}",
            "deterministic_reference": "DMP-IK deterministic reference",
            "historic_reference": "historic expert prior",
            "other": str(report["method"]),
        }[role],
        "successes": successes,
        "episodes": episodes,
        "success_rate": computed_rate,
        "wilson_95_interval": {"lower": lower, "upper": upper},
        "reported_success_rate": reported_rate,
        "reported_rate_matches_counts": (
            None
            if reported_rate is None
            else math.isclose(reported_rate, computed_rate, abs_tol=1.0e-12)
        ),
        "deployment_approved": False,
        "source_report_deployment_approved": source_approval,
        "scene": dict(scene_raw),
        "cup_mass_variant": mass_variant(mass_kg),
        "task": report.get("task"),
        "seed": report.get("seed"),
        "action_contract": report.get("action_contract"),
        "scene_feature_contract": report.get("scene_feature_contract"),
        "plan": report.get("plan"),
        "policy": report.get("policy"),
        "reference_plan": report.get("reference_plan"),
        "learned_blend": report.get("learned_blend"),
        "max_reference_residual_rad": report.get(
            "max_reference_residual_rad"
        ),
        "last_terminal_metrics": report.get("last_terminal_metrics", {}),
    }
    return normalized


def _evaluation_paths(input_dir: Path) -> Iterable[Path]:
    return sorted(
        (path for path in input_dir.rglob("*.json") if path.is_file()),
        key=lambda path: path.relative_to(input_dir).as_posix(),
    )


def summarize_reports(input_dir: str | Path) -> dict[str, Any]:
    """Load raw evaluation reports and build a deployment-safe summary."""

    directory = Path(input_dir).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"evaluation report directory not found: {directory}")
    evaluations: list[dict[str, Any]] = []
    ignored_json: list[str] = []
    for path in _evaluation_paths(directory):
        relative = path.relative_to(directory).as_posix()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON report {relative}: {error}") from error
        # Make writing the default summary inside the input directory
        # idempotent: a prior output is neither an evaluation nor an ignored
        # source artifact.
        if (
            isinstance(payload, Mapping)
            and payload.get("schema_version") == SCHEMA_VERSION
        ):
            continue
        if not isinstance(payload, Mapping) or not {
            "method",
            "successes",
            "episodes",
        }.issubset(payload):
            ignored_json.append(relative)
            continue
        evaluations.append(_normalize_report(payload, relative))
    if not evaluations:
        raise ValueError(f"no raw hybrid evaluation reports found in {directory}")

    return {
        "schema_version": SCHEMA_VERSION,
        "deployment_approved": False,
        "evaluation_count": len(evaluations),
        "evaluations": evaluations,
        "ignored_non_evaluation_json": ignored_json,
        "interpretation": {
            "interval": (
                "Each interval is a two-sided 95% Wilson score interval for "
                "that report's binomial success rate."
            ),
            "comparison_limit": (
                "Observed rates and marginal intervals are descriptive. Shared "
                "seeds, unequal episode counts, and absent paired outcome IDs mean "
                "they do not establish statistical superiority."
            ),
            "safety_limit": (
                "Standalone learned policies are separate controllers from learned "
                "corrections bounded around DMP-IK. No result approves physical "
                "robot deployment."
            ),
        },
    }


def _percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown(summary: Mapping[str, Any]) -> str:
    """Render the normalized JSON summary as a compact audit table."""

    lines = [
        "# Generated hybrid-method evaluation summary",
        "",
        "**Physical deployment approved: no.**",
        "",
        "| Source | Controller | Role | Cup | Success | Wilson 95% CI | Seed |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for item in summary["evaluations"]:
        interval = item["wilson_95_interval"]
        success = f"{item['successes']}/{item['episodes']} ({_percent(item['success_rate'])})"
        confidence = (
            f"{_percent(interval['lower'])}–{_percent(interval['upper'])}"
        )
        lines.append(
            "| "
            + " | ".join(
                _markdown_cell(value)
                for value in (
                    item["source_report"],
                    item["controller_label"],
                    item["controller_role"].replace("_", " "),
                    item["cup_mass_variant"],
                    success,
                    confidence,
                    item.get("seed"),
                )
            )
            + " |"
        )
    interpretation = summary["interpretation"]
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            f"- {interpretation['interval']}",
            f"- {interpretation['comparison_limit']}",
            f"- {interpretation['safety_limit']}",
            "",
        ]
    )
    return "\n".join(lines)


def write_summary(
    summary: Mapping[str, Any], json_path: str | Path, markdown_path: str | Path
) -> tuple[Path, Path]:
    destination_json = Path(json_path).expanduser()
    destination_markdown = Path(markdown_path).expanduser()
    destination_json.parent.mkdir(parents=True, exist_ok=True)
    destination_markdown.parent.mkdir(parents=True, exist_ok=True)
    destination_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    destination_markdown.write_text(render_markdown(summary), encoding="utf-8")
    return destination_json, destination_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "logs/hybrid_compare",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT_ROOT / "logs/hybrid_compare/comparison_summary.json",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=PROJECT_ROOT / "logs/hybrid_compare/comparison_summary.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = summarize_reports(args.input_dir)
    json_path, markdown_path = write_summary(
        summary, args.output_json, args.output_markdown
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"SUMMARY_JSON={json_path}")
    print(f"SUMMARY_MARKDOWN={markdown_path}")


if __name__ == "__main__":
    main()
