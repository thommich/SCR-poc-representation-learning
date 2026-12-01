"""Combine the three maintained experiment notebooks into one linear notebook."""

from __future__ import annotations

import re
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
SOURCES = (
    "00_extract_and_month_vectors.ipynb",
    "01_temporal_models.ipynb",
    "02_geometry_and_lgbm.ipynb",
)
OUTPUT = ROOT / "full_scr_experiment.ipynb"


def main() -> None:
    cells = [nbf.v4.new_markdown_cell(
        "# SCR representation learning — complete experiment\n\n"
        "Run this notebook from top to bottom. It combines extraction and learned "
        "monthly vectors, temporal ablations, frozen application embeddings, "
        "invariant geometry, trajectory features and the B0–B6 LightGBM ladder. "
        "All pipeline functions come from the single `scr_pipeline_single.py` file.\n\n"
        "The default synthetic mode tests execution only. For bank data, edit "
        "`DEMO` and `REAL` in the first setup cell; the same `WORK` directory is "
        "then used throughout the notebook."
    )]
    for number, name in enumerate(SOURCES):
        notebook = nbf.read(ROOT / name, as_version=4)
        cells.append(nbf.v4.new_markdown_cell(
            f"---\n\n## Part {number + 1}: {name.removesuffix('.ipynb').replace('_', ' ')}"
        ))
        for cell in notebook.cells:
            fresh = nbf.v4.new_markdown_cell(cell.source) if cell.cell_type == "markdown" else nbf.v4.new_code_cell(cell.source)
            if fresh.cell_type == "code":
                source = re.sub(r"from scr_features\.[a-z_]+ import ",
                                "from scr_pipeline_single import ", fresh.source)
                source = source.replace("(REPO / 'scr_features').exists()",
                                        "(REPO / 'scr_pipeline_single.py').exists()")
                if number > 0:
                    source = "\n".join(line for line in source.split("\n")
                                       if "WORK = REPO / 'notebook_runs' / 'demo'" not in line)
                fresh.source = source
            cells.append(fresh)
    result = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    nbf.validate(result)
    nbf.write(result, OUTPUT)
    print("Wrote", OUTPUT, "with", len(cells), "cells")


if __name__ == "__main__":
    main()
