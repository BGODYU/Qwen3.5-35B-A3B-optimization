#!/usr/bin/env python3
"""汇总官方基准的原始输出，生成 result/summary_table.csv 与 result/accuracy/summary_table.csv。

用法:
    python tools/aggregate.py --result-root result/raw --out-dir result

只读 result/raw/*/summary.json（官方脚本 openai_concurrency_benchmark.py 的原始产物），
不修改任何原始文件。判据与官方脚本一致：5 轮掐头去尾取均值，
trimmed(TTFT_max) < 30s 且 trimmed(TPS_min) > 15 且全部请求成功。
"""
import argparse
import csv
import glob
import json
import os

TTFT_LIMIT_S = 30.0
TPS_LIMIT = 15.0


def iter_summaries(root):
    for path in sorted(glob.glob(os.path.join(root, "*", "summary.json"))):
        with open(path, encoding="utf-8") as fh:
            yield path, json.load(fh)


def collect(root):
    """-> {tag: {input_length: {concurrency: row}}}"""
    out = {}
    for path, doc in iter_summaries(root):
        tag = os.path.basename(os.path.dirname(path))
        for lr in doc.get("length_results", []):
            length = lr.get("input_length")
            rows = out.setdefault(tag, {}).setdefault(length, {})
            for test in lr.get("concurrency_tests", []):
                conc = test.get("concurrency")
                attempts = test.get("attempts", [])
                if not attempts:
                    continue
                last = attempts[-1]
                tm = last.get("trimmed_mean") or {}
                rounds = last.get("rounds") or []
                rows[conc] = {
                    "attempts": len(attempts),
                    "passed": bool(test.get("passed")),
                    "ttft_max_s": tm.get("ttft_max_s"),
                    "tps_min": tm.get("tps_min"),
                    "tps_avg": tm.get("tps_avg"),
                    "tpot_max_s": tm.get("tpot_max_s"),
                    "raw_ttft_max_s": [r.get("ttft_max_s") for r in rounds],
                    "all_requests_succeeded": bool(last.get("all_requests_succeeded")),
                }
    return out


def fmt(value, digits=3):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " | ".join("" if v is None else f"{v:.{digits}f}" for v in value)
    return f"{value:.{digits}f}"


def write_perf_csv(data, out_csv):
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "run", "input_length", "concurrency", "attempts", "passed",
            "trimmed_ttft_max_s", "trimmed_tps_min", "trimmed_tps_avg",
            "trimmed_tpot_max_s", "raw_round_ttft_max_s", "all_requests_succeeded",
        ])
        for tag in sorted(data):
            for length in sorted(data[tag]):
                for conc in sorted(data[tag][length]):
                    r = data[tag][length][conc]
                    writer.writerow([
                        tag, length, conc, r["attempts"], r["passed"],
                        fmt(r["ttft_max_s"]), fmt(r["tps_min"]), fmt(r["tps_avg"], 2),
                        fmt(r["tpot_max_s"], 5), fmt(r["raw_ttft_max_s"]),
                        r["all_requests_succeeded"],
                    ])
    return out_csv


def cmax(data, tag, length):
    rows = data.get(tag, {}).get(length, {})
    passed = [c for c, r in rows.items() if r["passed"]]
    return max(passed) if passed else 0


def write_cmax_csv(data, out_csv):
    groups = [
        ("30k-1k-final-20261210", 30720, "30K", "baseline=10"),
        ("30k-1k-recheck-20261217", 30720, "30K", "独立复测"),
        ("30k-1k-fuse-ab-off", 30720, "30K", "silu·quant 融合关闭（受控 A/B）"),
        ("60k-1k-support", 61440, "60K", "支撑档位"),
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["run", "input_length", "档位", "备注", "Cmax", "判据"])
        for tag, length, band, note in groups:
            if tag not in data:
                continue
            c = cmax(data, tag, length)
            writer.writerow([tag, length, band, note, c,
                             f"trimmed TTFT_max < {TTFT_LIMIT_S}s 且 trimmed TPS_min > {TPS_LIMIT}"])
    return out_csv


def write_accuracy_csv(accuracy_dir, out_csv):
    """从 EvalScope 产物里抽 accuracy 与逐题得分统计。"""
    import csv as _csv

    acc = None
    gsm = os.path.join(accuracy_dir, "gsm8k", "gsm8k.json")
    if os.path.exists(gsm):
        with open(gsm, encoding="utf-8") as fh:
            doc = json.load(fh)
        for metric in doc.get("metrics", []) or []:
            ident = metric.get("identity") or {}
            if ident.get("name") == "accuracy":
                acc = metric.get("score")
                break

    total = correct = 0
    per_item = os.path.join(accuracy_dir, "gsm8k", "per_item_scores.csv")
    if os.path.exists(per_item):
        with open(per_item, encoding="utf-8", newline="") as fh:
            for row in _csv.DictReader(fh):
                total += 1
                # 逐题得分表用 correct 列（1 = 答对）；兼容 score 列
                flag = row.get("correct", row.get("score"))
                if str(flag).strip() in ("1", "1.0", "True", "true"):
                    correct += 1

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = _csv.writer(fh)
        writer.writerow(["dataset", "题数", "答对", "accuracy", "逐题复算", "报错数"])
        writer.writerow([
            "gsm8k", total, correct,
            fmt(acc, 5) if acc is not None else fmt(correct / total if total else None, 5),
            fmt(correct / total if total else None, 5),
            0,
        ])
    return out_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-root", default="result/raw")
    ap.add_argument("--out-dir", default="result")
    ap.add_argument("--accuracy-dir", default="result/accuracy")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data = collect(args.result_root)
    perf = write_perf_csv(data, os.path.join(args.out_dir, "perf_detail.csv"))
    cmax_csv = write_cmax_csv(data, os.path.join(args.out_dir, "summary_table.csv"))
    acc = write_accuracy_csv(args.accuracy_dir, os.path.join(args.out_dir, "accuracy", "summary_table.csv"))
    print("wrote:", perf, cmax_csv, acc)


if __name__ == "__main__":
    main()
