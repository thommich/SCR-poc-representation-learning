"""Build the portable, single-file version from the maintained SCR modules."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "sql", "features", "hierarchy", "geometry", "stability",
    "evaluation", "demo", "io", "athena", "cli",
)


def _section(name: str) -> str:
    source = (ROOT / "scr_features" / f"{name}.py").read_text(encoding="utf-8")
    source = source.replace("from __future__ import annotations\n", "")
    if name == "features":
        source = re.sub(r"\bMETA\b", "RAW_META", source)
    elif name == "hierarchy":
        source = source.replace("from .features import META, _assert_raw, _read\n", "")
        source = re.sub(r"\bMETA\b", "RAW_META", source)
        source = re.sub(r"\b_load\b", "_load_history_model", source)
    elif name == "geometry":
        source = re.sub(r"\b_load\b", "_load_geometry", source)
    elif name == "evaluation":
        source = re.sub(r"\bMETA\b", "EVAL_META", source)
    elif name == "cli":
        source = source.replace("from .features import audit, fit, score\n", "")
        source = source.replace("from .sql import load_config, render_anchor_sql, render_fit_sql, render_sql\n", "")
    if "from ." in source:
        raise ValueError(f"Unresolved package import in {name}")
    return f"\n\n# {'=' * 20} {name}.py {'=' * 20}\n\n{source.rstrip()}\n"


def build() -> str:
    parts = [
        '"""Single-file SCR representation pipeline, generated from scr_features.\n\n'
        'This file contains the SQL adapter, encoder, geometry, evaluation, demo,\n'
        'I/O and Athena functions used by notebooks/full_scr_experiment.ipynb.\n'
        'Edit the modular sources and run tools/build_single_file.py to refresh it.\n'
        '"""\n',
        "from __future__ import annotations\n",
    ]
    parts.extend(_section(name) for name in MODULES)
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if generated file is stale")
    args = parser.parse_args()
    out = ROOT / "scr_pipeline_single.py"
    content = build()
    if args.check:
        if not out.exists() or out.read_text(encoding="utf-8") != content:
            raise SystemExit("scr_pipeline_single.py is stale; rebuild it")
        print("Single-file pipeline is current:", hashlib.sha256(content.encode()).hexdigest()[:16])
    else:
        out.write_text(content, encoding="utf-8")
        print("Wrote", out, "from", len(MODULES), "modules")


if __name__ == "__main__":
    main()
