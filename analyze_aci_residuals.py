#!/usr/bin/env python3
# analyze_aci_residuals.py

import argparse
import csv
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


PERCENTILES = [0, 1, 5, 10, 25, 50, 75, 80, 90, 92, 95, 97, 98, 99, 100]


def safe_float(x):
    if x is None:
        return None
    return float(x)


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "percentiles": {},
        }

    return {
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "percentiles": {
            f"q{p}": float(np.percentile(values, p))
            for p in PERCENTILES
        },
    }


def parse_mixed_log_file(path):
    """
    Parse a mixed file containing:
    1. [ACI] residual=..., ema_residual=..., residual_log=...
    2. {"frame_st_id": ..., "residual": ..., "ema_residual": ...}

    To avoid duplication, this function only treats JSON lines as data records.
    The [ACI] log line is used to infer episode/residual_log for following JSON lines.
    """
    path = Path(path)
    records = []

    current_residual_log = None
    current_episode = None

    residual_log_pat = re.compile(r"residual_log=([^\s]+)")
    aci_pat = re.compile(
        r"\[ACI\]\s+residual=([0-9eE+\-.]+),\s*ema_residual=([0-9eE+\-.]+)"
    )

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue

            # Track current episode path from log line.
            m_log = residual_log_pat.search(s)
            if m_log:
                current_residual_log = m_log.group(1)
                current_episode = Path(current_residual_log).parent.name

            # Prefer JSONL records.
            if s.startswith("{") and s.endswith("}"):
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue

                if "residual" not in obj or "ema_residual" not in obj:
                    continue

                records.append({
                    "source_file": str(path),
                    "line_no": line_no,
                    "episode": current_episode,
                    "residual_log": current_residual_log,
                    "frame_st_id": int(obj.get("frame_st_id", -1)),
                    "residual": safe_float(obj.get("residual")),
                    "ema_residual": safe_float(obj.get("ema_residual")),
                    "from_json": True,
                })

    # Fallback: if no JSON records exist, parse [ACI] lines as records.
    if not records:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line_no, line in enumerate(f, start=1):
                s = line.strip()
                m_log = residual_log_pat.search(s)
                if m_log:
                    current_residual_log = m_log.group(1)
                    current_episode = Path(current_residual_log).parent.name

                m = aci_pat.search(s)
                if m:
                    records.append({
                        "source_file": str(path),
                        "line_no": line_no,
                        "episode": current_episode,
                        "residual_log": current_residual_log,
                        "frame_st_id": -1,
                        "residual": float(m.group(1)),
                        "ema_residual": float(m.group(2)),
                        "from_json": False,
                    })

    return records


def parse_jsonl_file(path):
    """
    Parse a clean aci_residuals.jsonl file.
    """
    path = Path(path)
    records = []
    episode = path.parent.name

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue

            if "residual" not in obj or "ema_residual" not in obj:
                continue

            records.append({
                "source_file": str(path),
                "line_no": line_no,
                "episode": episode,
                "residual_log": str(path),
                "frame_st_id": int(obj.get("frame_st_id", -1)),
                "residual": safe_float(obj.get("residual")),
                "ema_residual": safe_float(obj.get("ema_residual")),
                "from_json": True,
            })

    return records


def load_records(inputs=None, root=None):
    records = []

    if inputs:
        for p in inputs:
            p = Path(p)
            if not p.exists():
                print(f"[WARN] input not found: {p}")
                continue

            if p.name.endswith(".jsonl"):
                records.extend(parse_jsonl_file(p))
            else:
                records.extend(parse_mixed_log_file(p))

    if root:
        pattern = str(Path(root) / "**" / "aci_residuals.jsonl")
        for p in glob.glob(pattern, recursive=True):
            records.extend(parse_jsonl_file(p))

    return records


def write_csv(records, out_csv):
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "episode",
        "frame_st_id",
        "residual",
        "ema_residual",
        "source_file",
        "line_no",
        "residual_log",
        "from_json",
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k) for k in fields})


def group_by(records, key):
    groups = {}
    for r in records:
        v = r.get(key)
        groups.setdefault(v, []).append(r)
    return groups


def make_summary(records):
    all_res = [r["residual"] for r in records if r["residual"] is not None]
    all_ema = [r["ema_residual"] for r in records if r["ema_residual"] is not None]

    no_zero = [r for r in records if r.get("frame_st_id", -1) != 0]
    no_zero_res = [r["residual"] for r in no_zero if r["residual"] is not None]
    no_zero_ema = [r["ema_residual"] for r in no_zero if r["ema_residual"] is not None]

    summary = {
        "overall": {
            "residual": summarize(all_res),
            "ema_residual": summarize(all_ema),
        },
        "exclude_frame_st_id_0": {
            "residual": summarize(no_zero_res),
            "ema_residual": summarize(no_zero_ema),
        },
        "by_frame_st_id": {},
        "by_episode": {},
    }

    for frame_id, rs in sorted(group_by(records, "frame_st_id").items(), key=lambda x: x[0]):
        summary["by_frame_st_id"][str(frame_id)] = {
            "residual": summarize([r["residual"] for r in rs if r["residual"] is not None]),
            "ema_residual": summarize([r["ema_residual"] for r in rs if r["ema_residual"] is not None]),
        }

    for ep, rs in group_by(records, "episode").items():
        ep_name = ep if ep is not None else "unknown"
        rs_sorted = sorted(rs, key=lambda r: r.get("frame_st_id", -1))

        summary["by_episode"][ep_name] = {
            "n": len(rs_sorted),
            "frame_st_id_min": int(min([r["frame_st_id"] for r in rs_sorted])),
            "frame_st_id_max": int(max([r["frame_st_id"] for r in rs_sorted])),
            "residual": summarize([r["residual"] for r in rs_sorted if r["residual"] is not None]),
            "ema_residual": summarize([r["ema_residual"] for r in rs_sorted if r["ema_residual"] is not None]),
            "final_ema_residual": float(rs_sorted[-1]["ema_residual"]) if rs_sorted[-1]["ema_residual"] is not None else None,
            "max_ema_residual": float(max([r["ema_residual"] for r in rs_sorted if r["ema_residual"] is not None])),
            "max_residual": float(max([r["residual"] for r in rs_sorted if r["residual"] is not None])),
        }

    return summary


def save_hist(values, title, xlabel, out_path):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.hist(values, bins=30)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_distribution_plots(records, out_dir):
    out_dir = Path(out_dir)
    all_res = [r["residual"] for r in records if r["residual"] is not None]
    all_ema = [r["ema_residual"] for r in records if r["ema_residual"] is not None]

    no_zero = [r for r in records if r.get("frame_st_id", -1) != 0]
    no_zero_res = [r["residual"] for r in no_zero if r["residual"] is not None]
    no_zero_ema = [r["ema_residual"] for r in no_zero if r["ema_residual"] is not None]

    save_hist(all_res, "Residual Distribution - All Frames", "residual", out_dir / "hist_residual_all.png")
    save_hist(all_ema, "EMA Residual Distribution - All Frames", "ema_residual", out_dir / "hist_ema_all.png")
    save_hist(no_zero_res, "Residual Distribution - Exclude frame_st_id=0", "residual", out_dir / "hist_residual_exclude_f0.png")
    save_hist(no_zero_ema, "EMA Residual Distribution - Exclude frame_st_id=0", "ema_residual", out_dir / "hist_ema_exclude_f0.png")


def print_key_results(summary):
    def pblock(name, block):
        print(f"\n[{name}]")
        for metric in ["residual", "ema_residual"]:
            s = block[metric]
            print(f"  {metric}:")
            print(f"    n    = {s['n']}")
            print(f"    mean = {s['mean']}")
            print(f"    std  = {s['std']}")
            print(f"    min  = {s['min']}")
            print(f"    max  = {s['max']}")
            qs = s["percentiles"]
            for q in ["q50", "q75", "q80", "q90", "q92", "q95", "q97", "q98", "q99"]:
                print(f"    {q:>3} = {qs.get(q)}")

    pblock("overall", summary["overall"])
    pblock("exclude_frame_st_id_0", summary["exclude_frame_st_id_0"])

    # Recommended threshold from EMA excluding frame 0.
    ema_no0 = summary["exclude_frame_st_id_0"]["ema_residual"]["percentiles"]
    if ema_no0:
        print("\n[Recommended initial ACI thresholds]")
        print("  Use EMA residual excluding frame_st_id=0:")
        print(f"  aci_res_q75 = {ema_no0.get('q80')}")
        print(f"  aci_res_q90 = {ema_no0.get('q92')}")
        print(f"  aci_res_q97 = {ema_no0.get('q98')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        nargs="*",
        default=None,
        help="Input mixed log/txt files or aci_residuals.jsonl files.",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Root directory to recursively search for aci_residuals.jsonl.",
    )
    parser.add_argument(
        "--out",
        default="aci_residual_analysis",
        help="Output directory.",
    )
    args = parser.parse_args()

    records = load_records(inputs=args.input, root=args.root)

    if not records:
        raise RuntimeError("No residual records found. Check --input or --root.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_csv(records, out_dir / "residual_records.csv")

    summary = make_summary(records)
    with open(out_dir / "residual_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    save_distribution_plots(records, out_dir)

    print(f"Loaded records: {len(records)}")
    print(f"Output directory: {out_dir}")
    print_key_results(summary)


if __name__ == "__main__":
    main()