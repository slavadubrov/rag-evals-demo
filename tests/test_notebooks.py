"""The notebooks are the output of notebooks/_build.py, and three of them need no model."""

import runpy

import pytest

from rag_evals.config import ROOT

BUILD = runpy.run_path(str(ROOT / "notebooks" / "_build.py"))


@pytest.mark.parametrize("name", BUILD["NOTEBOOKS"])
def test_the_file_is_up_to_date(name):
    written = (ROOT / "notebooks" / f"{name}.ipynb").read_text()
    assert written == BUILD["notebook"](BUILD["NOTEBOOKS"][name]) + "\n"


@pytest.mark.parametrize(
    ("name", "output"),
    [
        ("05_faithfulness", "faithfulness = 0.50"),
        ("06_lost_in_the_middle", "middle: 0% correct"),
        ("07_llm_as_judge", "AlwaysFirst: position bias +0.50, same winner after the swap in 0%"),
    ],
)
def test_it_runs_without_a_model(name, output, tmp_path, capsys):
    cells = [c["source"] for c in BUILD["NOTEBOOKS"][name] if c["cell_type"] == "code"]
    script = tmp_path / "notebook.py"
    script.write_text("\n".join("".join(source) for source in cells))
    runpy.run_path(str(script))
    assert output in capsys.readouterr().out
