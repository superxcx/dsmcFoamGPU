"""Replot Table 2 of Gladkov et al. (2012), DOI 10.1177/0037549711418787.

Reported values, not new benchmark measurements. All four configurations are
retained. Repeat counts and timing variability are not reported in the paper.
The dashed line is a proportional reference, not a CPU measurement or fit.

Run from any directory: python notes/scripts/build_gladkov_2012_performance.py
Dependencies: matplotlib, numpy. Optional --audit-script-dir supplies the
directory containing audit_panel_alignment.py for additional layout QA.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-script-dir", type=Path)
    args = parser.parse_args()
    notes = Path(__file__).resolve().parents[1]
    data_path = notes / "data" / "gladkov_2012_table2.csv"
    asset_dir = notes / "assets" / "gladkov-2012"
    asset_dir.mkdir(parents=True, exist_ok=True)
    with data_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: int(row["particles"]))
    assert len(rows) == 4, "Expected all four published configurations."
    counts = np.array([int(row["particles"]) for row in rows], dtype=float)
    times_s = np.array([float(row["runtime_ms"]) / 1000 for row in rows])
    steps = np.array([int(row["simulation_steps"]) for row in rows])
    assert np.all(np.diff(counts) > 0) and np.all(times_s > 0)
    assert np.all(steps == 200000)
    assert all(int(row["simulation_cells"]) == 32768 for row in rows)

    derived = notes / "data" / "gladkov_2012_performance_derived.csv"
    fields = ["particles", "particles_per_cell", "runtime_s", "runtime_min",
              "mean_step_ms", "steps_per_s", "million_particle_steps_per_s"]
    with derived.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, n, seconds, n_steps in zip(rows, counts, times_s, steps):
            writer.writerow({
                "particles": int(n),
                "particles_per_cell": row["particles_per_cell"],
                "runtime_s": f"{seconds:.6f}",
                "runtime_min": f"{seconds / 60:.6f}",
                "mean_step_ms": f"{seconds * 1000 / n_steps:.6f}",
                "steps_per_s": f"{n_steps / seconds:.6f}",
                "million_particle_steps_per_s": f"{n * n_steps / seconds / 1e6:.6f}",
            })

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    })
    # Single-panel quantitative comparison: runtime growth versus problem size.
    # No error bars: the source does not report repetitions or variability.
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.20, top=0.87)
    x_millions = counts / 1e6
    ref_x = np.array([0.0, x_millions[-1]])
    ref_y = ref_x * 1e6 * times_s[0] / counts[0]
    ax.plot(x_millions, times_s, "o-", color="#2166A5", linewidth=2,
            markersize=6, label="Reported GPU runtime", zorder=3)
    ax.plot(ref_x, ref_y, "--", color="#90969C", linewidth=1.3,
            label="Proportional reference (smallest case)", zorder=2)
    ax.set(xlim=(0, 1.12), ylim=(0, 1350),
           xlabel="Simulated particles (million)", ylabel="Total runtime (s)")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 300, 600, 900, 1200])
    ax.tick_params(direction="out", length=4)
    ax.legend(loc="upper left")
    ax.annotate(f"{times_s[0]:.1f} s", (x_millions[0], times_s[0]),
                xytext=(12, -4), textcoords="offset points", ha="left",
                va="top", color="#2166A5", fontsize=9)
    ax.annotate(f"{times_s[-1]:.1f} s", (x_millions[-1], times_s[-1]),
                xytext=(-3, -16), textcoords="offset points", ha="right",
                va="top", color="#2166A5", fontsize=9)
    ax.set_title("Single-GPU runtime: 200,000 steps, 32,768 cells", pad=13)
    fig.text(0.13, 0.055, "Source: Gladkov et al. (2012), Table 2. Timing variability not reported.",
             fontsize=8, color="#555D66")
    fig.canvas.draw()
    stem = asset_dir / "performance_runtime"
    if args.audit_script_dir:
        module_path = args.audit_script_dir / "audit_panel_alignment.py"
        spec = importlib.util.spec_from_file_location("audit_panel_alignment", module_path)
        module = importlib.util.module_from_spec(spec)
        import sys
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.require_matplotlib_panel_alignment(
            fig, json_out=str(stem.with_suffix(".alignment.json")),
            tolerance_pt=1.5, strict=True,
        )
    else:
        stem.with_suffix(".alignment.json").write_text(json.dumps({
            "status": "NOT APPLICABLE", "reason": "One rendered plot area; no comparable panels.",
            "axes_count": len(fig.axes),
            "axes_bounds_figure_fraction": list(ax.get_position().bounds),
            "bounds_unit": "figure fraction",
        }, indent=2) + "\n", encoding="utf-8")
    for suffix in ["svg", "pdf"]:
        fig.savefig(stem.with_suffix("." + suffix), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Runtime ratio: {times_s[-1] / times_s[0]:.6f}")
    print(f"Normalized throughput gain: {(counts[-1] / counts[0]) / (times_s[-1] / times_s[0]) - 1:.6%}")
    print(f"Wrote {derived.name} and performance_runtime.svg/.pdf/.png")


if __name__ == "__main__":
    main()
