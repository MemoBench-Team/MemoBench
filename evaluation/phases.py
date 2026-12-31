"""Time bases and generated-frame boundaries for the MemoBench v7 protocol."""

import csv
from pathlib import Path


def _read_reference_counts():
    # These are the annotation time bases (synthetic MP4 lengths and real
    # timestamp counts). Released RGB folders and real MP4s can differ.
    path = Path(__file__).with_name("phase_reference_counts.csv")
    counts = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            clip_id = row["clip_id"]
            count = int(row["reference_frames"])
            if clip_id in counts or count <= 0:
                raise ValueError(f"Invalid phase reference for {clip_id} in {path}")
            counts[clip_id] = count
    return counts


REFERENCE_FRAMES = _read_reference_counts()


def map_keyframes(h_gt: int, r_gt: int, gt_total: int, gen_total: int) -> tuple[int, int]:
    """Map zero-based exit and return indices following Appendix A.10."""
    if gt_total <= 0 or gen_total < 6:
        raise ValueError("Need a positive reference count and at least 6 generated frames")
    # Divide before multiplying: the order can affect rounding at half frames.
    h = round(h_gt / gt_total * gen_total)
    r = round(r_gt / gt_total * gen_total)
    h = max(2, min(h, gen_total - 4))
    r = max(h + 2, min(r, gen_total - 1))
    return int(h), int(r)
