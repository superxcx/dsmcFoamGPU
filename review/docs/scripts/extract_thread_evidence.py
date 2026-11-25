"""Render unmodified source excerpts used in THREAD_MAPPING_EVIDENCE.md.

Run from any directory: python docs/scripts/extract_thread_evidence.py
Requires PyMuPDF. Page numbers below are one-based PDF page numbers.
Rectangles are PDF points (72 points per inch), not image pixel coordinates.
"""
from pathlib import Path
import hashlib
import json
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/assets/thread-evidence"
SOURCES = {r["source_id"]: r for r in json.loads(
    (ROOT / "papers/manifest.json").read_text(encoding="utf-8"))["papers"]}

# filename, source id, page, crop rectangle, source locator, evidence type
CROPS = [
    ("chaos2017_appendix_a_movement.png", "C17", 16, (30, 58, 568, 505), "Appendix A", "original_code"),
    ("chaos2017_algorithm1_mapping.png", "C17", 6, (39, 424, 301, 744), "Algorithm 1", "original_pseudocode"),
    ("chaos2017_collision_statement.png", "C17", 7, (29, 375, 292, 522), "Section 2.4", "original_prose"),
    ("comet2024_listing1_movement.png", "P1", 4, (58, 73, 547, 333), "Listing 1 and preceding paragraph", "original_code_and_prose"),
    ("comet2024_listing2_begin.png", "P1", 6, (58, 505, 547, 726), "Section III.D / Listing 2, lines 1-7", "original_code_and_prose"),
    ("comet2024_listing2_continue.png", "P1", 7, (58, 72, 547, 627), "Listing 2, lines 8-62 and caption", "original_code"),
    ("gladkov2012_algorithm2_collision.png", "G12", 4, (315, 65, 558, 328), "Algorithm 2", "original_pseudocode"),
    ("gladkov2012_movement_statement.png", "G12", 7, (54, 157, 298, 250), "Section 5.5", "original_prose"),
    ("gladkov2012_collision_mapping.png", "G12", 10, (67, 176.5, 310, 287), "Section 5.9 continued", "original_prose"),
    ("goldsworthy2014_cell_algorithm.png", "G14", 3, (29, 211, 557, 760), "Section 3 steps 1-4 / Figure 2", "original_algorithm_steps_and_figure"),
    ("goldsworthy2014_movement_step8.png", "G14", 4, (54, 411, 298, 508), "Section 3 steps 8-9", "original_algorithm_steps"),
    ("sparta2019_thread_mapping.png", "S19", 13, (60, 458.5, 537, 626.1), "Section 2.8", "original_prose"),
    ("lo2014_thread_mapping.png", "L14", 2, (308, 169, 567, 445), "Section 2.2", "original_prose"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, sid, page_number, box, locator, kind in CROPS:
        source = SOURCES[sid]
        pdf = ROOT / "papers" / source["file"]
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if digest != source["sha256"]:
            raise ValueError(f"Source PDF changed: {pdf}; review the crop and manifest first")
        with pymupdf.open(pdf) as document:
            page = document[page_number - 1]
            rect = pymupdf.Rect(box)
            if not page.rect.contains(rect):
                raise ValueError(f"Crop outside page: {name}")
            pix = page.get_pixmap(matrix=pymupdf.Matrix(2.5, 2.5), clip=rect, alpha=False)
            pix.save(OUT / name)
            entries.append({
                "image": name, "source_id": sid, "source_pdf": "papers/" + source["file"],
                "source_sha256": digest, "doi": source["doi"], "pdf_page_1based": page_number,
                "locator": locator, "evidence_type": kind, "crop_pdf_points": list(box),
                "pixel_size": [pix.width, pix.height], "render_dpi": 180,
                "edits": "Rectangular crop and rasterization only; no highlighting or content changes",
            })
    (OUT / "sources.json").write_text(json.dumps({
        "created_on": "2026-11-25", "page_numbering": "one-based PDF page order",
        "images": entries,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Rendered {len(entries)} source excerpts to {OUT}")


if __name__ == "__main__":
    main()
