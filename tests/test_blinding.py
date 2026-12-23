from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_text(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8")


def test_workspace_structure_and_git_repo() -> None:
    expected_paths = [
        ".git",
        ".gitignore",
        "README.md",
        "GEMINI.md",
        "AGENTS.md",
        "FLOW.md",
        "DECISIONS.md",
        ".agents/skills/blind-researcher/SKILL.md",
        "brief/research_questions.md",
        "brief/allowed_methods.md",
        "brief/condition_minimal.md",
        "brief/condition_constrained.md",
        "data/data_pvt.csv",
        "runs/minimal",
        "runs/constrained",
    ]
    for rel in expected_paths:
        assert (REPO_ROOT / rel).exists(), f"Missing required workspace path: {rel}"

    assert not (REPO_ROOT / "brief" / "conditions.md").exists(), (
        "Combined brief/conditions.md must be split into condition_minimal.md and condition_constrained.md"
    )

    # Ensure no thesis PDFs, Excel workbooks, or Mendeley READMEs exist inside the workspace.
    for p in REPO_ROOT.rglob("*"):
        if any(part in {".git", ".pytest_cache", "__pycache__", ".venv"} for part in p.parts):
            continue
        suffix = p.suffix.lower()
        assert suffix not in {".pdf", ".xlsx", ".xls", ".docx"}, f"Forbidden source/thesis artifact in repo: {p}"
        if (
            p.is_file()
            and "readme" in p.name.lower()
            and p.resolve() != (REPO_ROOT / "README.md").resolve()
        ):
            raise AssertionError(f"Mendeley/external README must not be inside workspace: {p}")


def test_zero_leak_terms_across_agent_visible_files() -> None:
    agent_files = [
        "README.md",
        "GEMINI.md",
        "AGENTS.md",
        "FLOW.md",
        "DECISIONS.md",
        ".agents/skills/blind-researcher/SKILL.md",
        "brief/research_questions.md",
        "brief/allowed_methods.md",
        "brief/condition_minimal.md",
        "brief/condition_constrained.md",
    ]
    forbidden_substrings = [
        "reference sensor",
        "reference module",
        "physical proxy",
        "proxy sensor",
        "reference signal",
        "physical reference",
        "sharadhi",
        "krishnaraj",
        "chadaga",
        "chadega",
        "manipal",
        "xwcyp5j9pz",
        "mendeley",
        "mdpi",
        "qlattice",
        "feyn",
        "alibi",
        "anchor rule",
        "75.2%",
        "85.6%",
        "42.1%",
        "11.25",
        "6.55",
        "6.96",
        "7.16",
        "45.42",
        "45.94",
        "50.43",
        "14.35",
        "12.05%",
        "87.95%",
        "0.9882",
        "0.9955",
        "0.9952",
        "0.9941",
        "7.85",
        "4.78",
        "4.41",
        "8.55",
        "9.93",
        "9.65",
        "0.860",
        "0.929",
        "0.863",
        "0.939",
        "7.44",
        "-127",
        "ds18b20",
        "power-on reset",
        "linear interpolation",
        "29 august",
        "15,000",
        "15000",
        "downloads",
        "desktop",
        "documents",
        "pvt_mtech_paper",
        "c:\\users",
        "c:/users",
    ]
    forbidden_regexes = [
        r"\b85\b",
        r"https?://",
        r"10\.17632/",
    ]

    for rel in agent_files:
        text = _read_text(rel)
        lowered = text.lower()
        for term in forbidden_substrings:
            assert term not in lowered, f"Leak term '{term}' found in {rel}"
        for pattern in forbidden_regexes:
            assert not re.search(pattern, lowered), f"Forbidden pattern '{pattern}' matched in {rel}"


def test_minimal_condition_is_unspoiled_by_constrained_protocol() -> None:
    minimal_text = _read_text("brief/condition_minimal.md")
    constrained_text = _read_text("brief/condition_constrained.md")

    constrained_only_markers = [
        "g >= 20",
        "2024-09-30",
        "2024-10-01",
        "2024-10-12",
        "2024-10-13",
        "2024-10-15",
        "2024-10-16",
        "2024-10-19",
        "2024-10-20",
        "rolling 5-split",
        "10-day",
        "3-day",
    ]
    files_without_constrained_hints = {
        "README.md": _read_text("README.md"),
        "GEMINI.md": _read_text("GEMINI.md"),
        "AGENTS.md": _read_text("AGENTS.md"),
        "FLOW.md": _read_text("FLOW.md"),
        "DECISIONS.md": _read_text("DECISIONS.md"),
        "SKILL.md": _read_text(".agents/skills/blind-researcher/SKILL.md"),
        "research_questions.md": _read_text("brief/research_questions.md"),
        "allowed_methods.md": _read_text("brief/allowed_methods.md"),
        "condition_minimal.md": minimal_text,
    }
    for name, content in files_without_constrained_hints.items():
        lowered = content.lower()
        for marker_str in constrained_only_markers:
            assert marker_str not in lowered, f"Constrained-only hint '{marker_str}' leaked into {name}"

    for required in ["g >= 20", "2024-09-30", "2024-10-16", "2024-10-20"]:
        assert required in constrained_text.lower()


def test_raw_csv_schema_count_and_untouched_values() -> None:
    csv_path = REPO_ROOT / "data" / "data_pvt.csv"
    header_line = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert "reference" not in header_line.lower()

    df = pd.read_csv(csv_path)
    expected_cols = [
        "Day", "Time", "I1", "I2", "I3", "I4", "V1", "V2", "V3", "V4",
        "PPV1", "PPV2", "PPVT1", "PPVT2", "Tamb", "Tboiler", "To", "Tres",
        "Ti", "G", "#VALUE!", "Vwind",
    ]
    assert df.shape == (30297, 22)
    assert list(df.columns) == expected_cols
    assert int(df.isna().sum().sum()) == 0

    # Confirm raw dataset was neither filtered nor repaired beforehand.
    assert int((df["G"] == 0).sum()) > 10000
    assert int((df["Tres"] == -127).sum()) == 6
    assert int((df["To"] == 85).sum() + (df["Tres"] == 85).sum()) == 2


def test_rules_and_skill_contracts() -> None:
    gemini = _read_text("GEMINI.md").lower()
    agents = _read_text("AGENTS.md").lower()
    skill = _read_text(".agents/skills/blind-researcher/SKILL.md")
    skill_lower = skill.lower()

    assert "search_web" in gemini
    assert "blind-researcher" in gemini
    assert "brainstorming" in gemini and "stages `0` through `4`" in gemini
    assert "blind-researcher" in agents
    assert "brief/condition_<condition>.md" in agents
    assert "runs/<condition>/" in agents
    assert "decisions.md" in agents and "decisions.md" in gemini

    for rel in [
        "README.md",
        "GEMINI.md",
        "AGENTS.md",
        "FLOW.md",
        "DECISIONS.md",
        ".agents/skills/blind-researcher/SKILL.md",
        "brief/research_questions.md",
        "brief/allowed_methods.md",
        "brief/condition_minimal.md",
        "brief/condition_constrained.md",
    ]:
        assert "conditions.md" not in _read_text(rel).lower(), f"Stale reference to conditions.md in {rel}"

    assert skill.startswith("---\nname: blind-researcher\ndescription: Use when ")
    for artifact in ["plan.md", "notes.md", "decisions.md", "metrics.json", "report.md"]:
        assert artifact in skill_lower, f"SKILL.md must require {artifact}"
    assert "anti-loop" in skill_lower or "never re-run" in agents


def test_run_artifact_validation_isolated_to_tmp_path(tmp_path: Path) -> None:
    def snapshot_runs() -> dict[str, list[str]]:
        return {
            cond: sorted(p.name for p in (REPO_ROOT / "runs" / cond).rglob("*"))
            for cond in ("minimal", "constrained")
        }

    before = snapshot_runs()

    # Simulate writing and validating required run outputs in tmp_path only.
    sim_run = tmp_path / "runs" / "minimal"
    (sim_run / "src").mkdir(parents=True)
    for name in ("plan.md", "notes.md", "decisions.md", "report.md"):
        (sim_run / name).write_text(f"# {name}\n", encoding="utf-8")
    (sim_run / "metrics.json").write_text(
        json.dumps({"condition": "minimal", "models": {}}), encoding="utf-8"
    )
    loaded = json.loads((sim_run / "metrics.json").read_text(encoding="utf-8"))
    assert loaded["condition"] == "minimal"

    after = snapshot_runs()
    assert before == after, "Tests must never write into real workspace runs/ directories"
