import sys
from pathlib import Path

import pytest

from powerdesk import pipeline
from powerdesk.publish import END, START, publish
from powerdesk.report import findings, load_run


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory):
    """One short offline run in a temporary folder (linear models only, to stay fast)."""
    root = tmp_path_factory.mktemp("repo")
    old_cwd, old_argv = Path.cwd(), sys.argv
    try:
        import os
        os.chdir(root)
        sys.argv = ["pipeline", "--demo", "--no-lgbm"]
        pipeline.main()
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
    run = next(root.glob("results/SYNTHETIC/*/*"))
    return root, run


def test_figures_written(demo_run):
    _, run = demo_run
    for name in ["market", "capture", "errors_by_hour", "value", "example_day"]:
        assert (run/f"{name}.png").stat().st_size > 10_000


def test_findings_are_computed(demo_run):
    _, run = demo_run
    text = " ".join(findings(load_run(run)))
    assert "Most accurate forecast" in text and "perfect foresight" in text
    assert "no fees" in text


def test_synthetic_refused(demo_run, tmp_path):
    _, run = demo_run
    readme = tmp_path/"README.md"
    readme.write_text(f"intro\n{START}\nOLD_BLOCK_42\n{END}\noutro\n")
    with pytest.raises(SystemExit):
        publish(run, readme, tmp_path/"docs")
    assert "OLD_BLOCK_42" in readme.read_text()


def test_publish_replaces_only_the_block(demo_run, tmp_path):
    _, run = demo_run
    readme = tmp_path/"README.md"
    readme.write_text(f"intro\n{START}\nOLD_BLOCK_42\n{END}\noutro\n")
    for _ in range(2):  # publishing twice must not duplicate anything
        publish(run, readme, tmp_path/"docs", allow_synthetic=True)
    text = readme.read_text()
    assert text.startswith("intro\n") and text.endswith("\noutro\n")
    assert text.count(START) == 1 and "OLD_BLOCK_42" not in text
    assert "SYNTHETIC DEMO DATA" in text
    assert (tmp_path/"docs/figures/value.png").exists()
    assert (tmp_path/"docs/results/forecast_value.csv").exists()
    assert "Diebold-Mariano" in (tmp_path/"docs/RESULTS.md").read_text()
