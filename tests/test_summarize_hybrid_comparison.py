from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.summarize_hybrid_comparison import (
    controller_role,
    render_markdown,
    summarize_reports,
    wilson_interval,
    write_summary,
)


def _write_report(
    path: Path,
    *,
    method: str,
    successes: int,
    episodes: int,
    mass_kg: float = 0.1547,
    reference_plan: str | None = None,
    deployment_approved: bool = False,
) -> None:
    payload = {
        "method": method,
        "successes": successes,
        "episodes": episodes,
        "success_rate": successes / episodes,
        "deployment_approved": deployment_approved,
        "seed": 73,
        "reference_plan": reference_plan,
        "scene": {
            "cup_mass_kg": mass_kg,
            "cup_x_m": 0.430,
            "cup_y_m": 0.0275,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_wilson_interval_known_limits_and_validation():
    lower, upper = wilson_interval(0, 64)
    assert lower == 0.0
    assert upper == pytest.approx(0.056624, abs=1.0e-6)
    lower, upper = wilson_interval(64, 64)
    assert lower == pytest.approx(0.943376, abs=1.0e-6)
    assert upper == 1.0
    with pytest.raises(ValueError):
        wilson_interval(5, 4)
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_controller_roles_keep_standalone_and_residual_separate():
    assert controller_role({"method": "bc"}) == "standalone_learned"
    assert (
        controller_role({"method": "bc", "reference_plan": "plan.npz"})
        == "bounded_residual"
    )
    assert controller_role({"method": "dagger"}) == "standalone_learned"
    assert controller_role({"method": "dmp-ik"}) == "deterministic_reference"
    assert controller_role({"method": "expert-prior"}) == "historic_reference"


def test_summary_is_deterministic_safe_and_mass_aware(tmp_path: Path):
    _write_report(
        tmp_path / "z_filled_residual.json",
        method="dagger",
        successes=9,
        episodes=10,
        mass_kg=0.4491,
        reference_plan="plan.npz",
        deployment_approved=True,
    )
    _write_report(
        tmp_path / "a_empty_standalone.json",
        method="bc",
        successes=0,
        episodes=10,
    )
    # A generated or unrelated JSON object is intentionally ignored.
    (tmp_path / "comparison_summary.json").write_text(
        json.dumps({"schema_version": "old-summary"}), encoding="utf-8"
    )

    summary = summarize_reports(tmp_path)
    assert summary["deployment_approved"] is False
    assert [item["source_report"] for item in summary["evaluations"]] == [
        "a_empty_standalone.json",
        "z_filled_residual.json",
    ]
    standalone, residual = summary["evaluations"]
    assert standalone["controller_role"] == "standalone_learned"
    assert standalone["cup_mass_variant"] == "empty"
    assert residual["controller_role"] == "bounded_residual"
    assert residual["cup_mass_variant"] == "filled"
    assert residual["deployment_approved"] is False
    assert residual["source_report_deployment_approved"] is True
    assert summary["ignored_non_evaluation_json"] == ["comparison_summary.json"]

    repeated = summarize_reports(tmp_path)
    assert json.dumps(summary, sort_keys=True) == json.dumps(repeated, sort_keys=True)


def test_write_json_and_markdown_report(tmp_path: Path):
    _write_report(
        tmp_path / "dmp.json",
        method="dmp-ik",
        successes=63,
        episodes=64,
    )
    summary = summarize_reports(tmp_path)
    markdown = render_markdown(summary)
    assert "Physical deployment approved: no" in markdown
    assert "DMP-IK deterministic reference" in markdown
    assert "do not establish statistical superiority" in markdown

    json_path, markdown_path = write_summary(
        summary, tmp_path / "out/summary.json", tmp_path / "out/summary.md"
    )
    restored = json.loads(json_path.read_text(encoding="utf-8"))
    assert restored["deployment_approved"] is False
    assert markdown_path.read_text(encoding="utf-8") == markdown

    # A generated summary inside the scan tree must not change the next result.
    repeated = summarize_reports(tmp_path)
    assert repeated == summary
