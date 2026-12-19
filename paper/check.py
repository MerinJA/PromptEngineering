"""Vérifie la cohérence entre paper/main.tex, paper/refs.bib et outputs/."""

from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
ROOT_DIR = PAPER_DIR.parent
TEX_PATH = PAPER_DIR / "main.tex"
BIB_PATH = PAPER_DIR / "refs.bib"
OUT_DIR = ROOT_DIR / "outputs"


def check_citations(tex: str, bib: str) -> list[str]:
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cite_groups = re.findall(r"\\cite\{([^}]+)\}", tex)
    used_keys = set()
    for group in cite_groups:
        for k in group.split(","):
            used_keys.add(k.strip())
    missing = sorted(used_keys - bib_keys)
    unused = sorted(bib_keys - used_keys)
    errors = []
    if missing:
        errors.append(f"Missing BibTeX keys: {missing}")
    if unused:
        errors.append(f"Unused BibTeX keys: {unused}")
    return errors


def check_figures(tex: str) -> list[str]:
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    errors = []
    for fig in figs:
        path = (PAPER_DIR / fig).resolve()
        if not path.exists():
            errors.append(f"Missing figure: {fig} -> {path}")
    return errors


def check_numbers(tex: str) -> list[str]:
    errors = []
    # Check deterministic metrics.csv
    with open(OUT_DIR / "metrics.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t_str = f"{float(row['time_s']):.2f}"
            d_str = f"{float(row['distance_m']):.2f}"
            c_str = f"{float(row['min_clearance_m']):.3f}"
            for label, val in [("time_s", t_str), ("distance_m", d_str), ("min_clearance_m", c_str)]:
                if val not in tex:
                    errors.append(f"Value {val} ({row['scenario']}, {row['method']}, {label}) not found in main.tex")

    # Check random_metrics.csv
    by_method: dict[str, list[dict[str, str]]] = {"Reactive": [], "DOA-PVO": []}
    with open(OUT_DIR / "random_metrics.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_method[row["method"]].append(row)

    for method, rows in by_method.items():
        n = len(rows)
        succ = sum(1 for r in rows if r["success"] == "True") / n * 100.0
        coll = sum(1 for r in rows if r["collision"] == "True") / n * 100.0
        clear_mean = statistics.mean(float(r["min_clearance_m"]) for r in rows)
        dist_mean = statistics.mean(float(r["distance_m"]) for r in rows)
        for val in [f"{succ:.2f}", f"{coll:.2f}", f"{clear_mean:.3f}", f"{dist_mean:.3f}"]:
            if val not in tex:
                errors.append(f"Random value {val} ({method}) not found in main.tex")
    return errors


def main() -> int:
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")
    errors = check_citations(tex, bib) + check_figures(tex) + check_numbers(tex)
    if errors:
        for err in errors:
            print("ERROR:", err)
        return 1
    print("ALL CHECKS PASSED: citations, figures, and CSV numbers match main.tex.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
