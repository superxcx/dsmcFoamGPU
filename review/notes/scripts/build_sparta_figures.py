"""Rebuild the SPARTA Fig. 5 reading chart from the accompanying CSV.

Usage: python notes/scripts/build_sparta_figures.py
Optional: --paper PAPER.pdf to regenerate the source crops and digitized CSV.
Requires matplotlib and numpy; --paper additionally requires pymupdf.
The plotted values are image-derived approximations, not raw benchmark data.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NOTES = Path(__file__).resolve().parents[1]
ASSETS = NOTES / "assets" / "sparta-2019"
DATA = NOTES / "data" / "sparta_2019_fig5_digitized.csv"
DOI = "https://doi.org/10.1063/1.5108534"


def extract_paper(paper):
    import pymupdf

    document = pymupdf.open(paper)
    # PDF points, origin at the top left. Only margins/captions are cropped.
    crops = [
        ("paper_fig05_single_device.png", 15, [110, 108, 480, 392]),
        ("paper_fig06_strong_scaling.png", 16, [82, 109, 511, 454]),
    ]
    records = []
    for filename, page_number, rectangle in crops:
        pix = document[page_number - 1].get_pixmap(
            matrix=pymupdf.Matrix(3, 3), clip=pymupdf.Rect(rectangle)
        )
        pix.save(ASSETS / filename)
        records.append({"file": filename, "pdf_page": page_number,
                        "crop_pdf_points": rectangle, "render_scale": 3})

    # Calibration of the cropped Fig. 5 image: x centers 210..1047 px;
    # y=723 is zero and y=43 is 700 million particle-steps/s.
    # A narrow column through each marker estimates its vertical center.
    pix = document[14].get_pixmap(
        matrix=pymupdf.Matrix(3, 3), clip=pymupdf.Rect(crops[0][2])
    )
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    r, g, b = (rgb[:, :, i].astype(int) for i in range(3))
    masks = {
        "Haswell": (r > 160) & (g < 110) & (b < 110),
        "KNL": (b > 160) & (r < 110) & (g < 110),
        "V100": (g > 55) & (g > r + 35) & (g > b + 35),
    }
    # Approximate y windows isolate the curve from same-color legend symbols.
    windows = {
        "Haswell": [(40, 315)] * 5 + [(420, 650)] * 8,
        "KNL": [(380, 565)] * 13,
        "V100": [(380, 710)] * 5 + [(45, 385)] * 6,
    }
    rows = []
    for hardware, ranges in windows.items():
        for index, (low, high) in enumerate(ranges):
            x = round(210 + index * (1047 - 210) / 12)
            ys = np.where(masks[hardware][low:high, x-2:x+3].any(axis=1))[0] + low
            if not len(ys):
                raise ValueError(f"No marker pixels: {hardware}, index {index}")
            # Keep the top cluster for V100 when a legend segment also appears.
            clusters = np.split(ys, np.where(np.diff(ys) > 2)[0] + 1)
            ys = clusters[0] if hardware == "V100" else max(clusters, key=len)
            center = float(np.median(ys))
            value = round(((723 - center) / 680 * 700) / 5) * 5
            rows.append({"hardware": hardware, "particles": 32000 * 2**index,
                         "million_particle_steps_per_second_approx": value,
                         "marker_x_px": x, "marker_y_px": center,
                         "source_figure": "5", "source_pdf_page": 15,
                         "method": "image_digitized_rounded_to_nearest_5"})
    with DATA.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "source_title": "Direct simulation Monte Carlo on petaflop supercomputers and beyond",
        "doi": DOI, "source_pdf_sha256": hashlib.sha256(Path(paper).read_bytes()).hexdigest(),
        "source_version": "27-page supplied author manuscript, SAND2019-9819J",
        "crops": records,
        "image_changes": "Crop and uniform rendering only; no recoloring or contrast adjustment.",
        "digitization": {
            "figure": 5, "x_min_px": 210, "x_max_px": 1047,
            "y_zero_px": 723, "y_700_px": 43, "rounding_million_steps_per_s": 5,
            "counts": {"Haswell": 13, "KNL": 13, "V100": 11},
            "omissions": "None. V100 has no plotted data at 64M and 128M in the source.",
            "uncertainty": "Image-derived approximation; no replicate data or timing error bars supplied.",
        },
    }
    (ASSETS / "figure_sources.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def plot(qa_scripts=None):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#25364A", "text.color": "#25364A",
        "xtick.color": "#435469", "ytick.color": "#435469",
        "axes.edgecolor": "#A5AFBC", "axes.linewidth": 0.8,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    with DATA.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.19, top=0.74)
    styles = {
        "Haswell": ("#677488", "s", "--", "Haswell: 1 dual-socket node"),
        "KNL": ("#288C86", "^", "-.", "KNL: 1 node (64 cores used)"),
        "V100": ("#285CD7", "o", "-", "V100: 1 GPU"),
    }
    for name, (color, marker, linestyle, label) in styles.items():
        series = [row for row in rows if row["hardware"] == name]
        x = np.array([int(row["particles"]) for row in series])
        y = np.array([float(row["million_particle_steps_per_second_approx"]) for row in series])
        assert (x > 0).all() and (np.diff(x) > 0).all()
        ax.plot(x, y, color=color, marker=marker, linestyle=linestyle,
                linewidth=2.2, markersize=5.8, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xlim(24000, 175000000)
    ax.set_ylim(0, 720)
    ax.set_xticks([32000 * 2**i for i in range(0, 13, 2)],
                  ["32K", "128K", "512K", "2M", "8M", "32M", "128M"])
    ax.set_yticks(range(0, 701, 100))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5EAF0", linewidth=0.8)
    ax.tick_params(length=0, pad=8)
    ax.set_xlabel("Total simulation particles (log scale; labels follow the paper)", labelpad=13)
    ax.set_ylabel("Throughput (million particle-steps/s)", labelpad=13)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.005, 1.025), ncol=3,
              frameon=False, fontsize=9.5, columnspacing=1.8, handlelength=2.5)
    fig.text(0.10, 0.935, "SPARTA | single-node / single-GPU performance", fontsize=18, weight="bold")
    fig.text(0.10, 0.88, "Larger workloads favor V100; small CPU workloads benefit from cache.", fontsize=12)
    fig.text(0.10, 0.071, "Source: Plimpton et al. (2019), Fig. 5 | Approximate image digitization, rounded to 5 M steps/s.", fontsize=9)
    fig.text(0.10, 0.039, "Uniform argon benchmark, 10 particles/cell. The source does not report timing uncertainty.", fontsize=9)
    fig.canvas.draw()
    if qa_scripts:
        sys.path.insert(0, str(qa_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, json_out=str(ASSETS / "performance_fig5.alignment.json"), strict=True
        )
    fig.savefig(ASSETS / "performance_fig5.svg", facecolor="white")
    fig.savefig(ASSETS / "performance_fig5.pdf", facecolor="white")
    fig.savefig(ASSETS / "performance_fig5.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--qa-scripts", type=Path)
    args = parser.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    if args.paper:
        extract_paper(args.paper)
    plot(args.qa_scripts)
    print("Created SPARTA Fig. 5 chart and source data.")
