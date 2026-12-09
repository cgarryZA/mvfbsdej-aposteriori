"""python -m plotting redraws every paper figure from the saved results, and the package depends on nothing private."""
import re
from pathlib import Path

import pytest

from tests.helpers import files_under

pytest.importorskip("matplotlib")

from plotting.__main__ import ROOT, draw_all  # noqa: E402

FIGURES = ["fig_deepsolver_lqinventory.pdf", "fig_deepsolver_lsmc.pdf", "fig_inventory_control.pdf",
           "fig_matched_channels.pdf", "fig_nonlinear_mean.pdf", "fig_state_nonlinear.pdf",
           "fig_tau_continuous.pdf", "fig_twosided_grid.pdf"]


def test_every_paper_figure_is_drawn_from_the_saved_results(tmp_path):
    assert draw_all(ROOT / "results", tmp_path / "figs") == FIGURES
    assert files_under(tmp_path / "figs") == FIGURES


def test_the_plotting_package_imports_nothing_from_the_manuscript_or_development_tree():
    for source in (ROOT / "plotting").glob("*.py"):
        assert not re.search(r"^\s*(from|import)\s+(paper|dev)\b", source.read_text(encoding="utf-8"), re.M), source


def test_the_inventory_control_figure_needs_only_the_cells_it_draws(tmp_path):
    """The drawn cells, budgets, B and C_inv are enough: the selection, refinement, frozen-pilot and identity-recheck
    sections are not read."""
    from experiments.common import results_io
    from experiments.lqinventory.control import RESULT
    from plotting import inventory_control

    payload = results_io.read_json(ROOT / "results" / RESULT)
    for part in ("selection", "refinement", "frozen_pilot", "identity_recheck"):
        del payload[part]
    results_io.write_json(str(tmp_path / "results" / RESULT), payload)
    (path,) = inventory_control.draw(tmp_path / "results", tmp_path / "figs")
    assert path.read_bytes().startswith(b"%PDF")
