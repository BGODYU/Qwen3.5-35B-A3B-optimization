#!/usr/bin/env python3
"""从 evalscope 的评测产物里抽 gsm8k 准确率。

产物结构（evalscope 1.14.1，实测）：
  <work_dir>/<ts>/reports/<model>/gsm8k.json
      {"metrics": [{"identity": {"name": "accuracy"}, "num": N, "score": 0.93,
                    "categories": [{"name": ["default"], "num": N, "score": ...,
                                    "subsets": [{"name": "main", "score": ..., "num": N}]}]}],
       "execution_summary": {"requested": N, "succeeded": N, "errored": 0}}
  <work_dir>/<ts>/reviews/<model>/gsm8k_main.jsonl            正常题目的逐题明细
  <work_dir>/<ts>/reviews/<model>/gsm8k_main.jsonl.rerun-<hash>  evalscope 对失败题重跑后的明细

逐题明细里每行的分数在 sample_score.score.value.accuracy（1.0/0.0）。

用法: collect_accuracy.py <work_dir> [--out <json>]
"""
import glob
import json
import os
import sys


def report_paths(work):
    return sorted(glob.glob(os.path.join(work, "**", "reports", "*", "gsm8k.json"), recursive=True))


def review_paths(work):
    out = []
    for p in glob.glob(os.path.join(work, "**", "reviews", "*", "gsm8k*.jsonl*"), recursive=True):
        if os.path.isfile(p):
            out.append(p)
    return sorted(out)


def read_report(path):
    with open(path, encoding="utf-8") as f:
        rep = json.load(f)
    acc = None
    n = None
    for m in rep.get("metrics", []) or []:
        ident = (m.get("identity") or {}).get("name") or m.get("legacy_name")
        if ident == "accuracy":
            acc = m.get("score")
            n = m.get("num")
            break
    if acc is None:
        for m in rep.get("metrics", []) or []:
            if isinstance(m.get("score"), (int, float)):
                acc = m["score"]
                n = m.get("num")
                break
    ex = rep.get("execution_summary") or {}
    return {
        "accuracy": acc,
        "num": n,
        "requested": ex.get("requested"),
        "succeeded": ex.get("succeeded"),
        "errored": ex.get("errored"),
        "model_name": rep.get("model_name"),
        "dataset_name": rep.get("dataset_name"),
    }


def read_reviews(paths):
    total = 0
    correct = 0
    per_file = {}
    for p in paths:
        t = c = 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                val = None
                try:
                    val = rec["sample_score"]["score"]["value"]["accuracy"]
                except Exception:
                    try:
                        val = rec["score"]["value"]["accuracy"]
                    except Exception:
                        val = None
                if val is None:
                    continue
                t += 1
                if val:
                    c += 1
        per_file[p] = {"n": t, "correct": c}
        total += t
        correct += c
    return {"n": total, "correct": correct, "per_file": per_file}


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    work = sys.argv[1]
    out_path = None
    if "--out" in sys.argv:
        out_path = sys.argv[sys.argv.index("--out") + 1]

    result = {"work_dir": work}
    reps = report_paths(work)
    result["report_file"] = reps[-1] if reps else None
    if reps:
        result["report"] = read_report(reps[-1])
        if result["report"].get("accuracy") is not None:
            result["accuracy"] = result["report"]["accuracy"]
            result["n"] = result["report"].get("num")

    rvs = review_paths(work)
    result["review_files"] = rvs
    if rvs:
        rv = read_reviews(rvs)
        result["reviews"] = rv
        if rv["n"]:
            result["accuracy_from_reviews"] = rv["correct"] / rv["n"]
            if "report" not in result:
                result["accuracy"] = result["accuracy_from_reviews"]
                result["n"] = rv["n"]

    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)

    acc = (result.get("report") or {}).get("accuracy")
    if acc is None:
        acc = result.get("accuracy_from_reviews")
    return 0 if acc is not None else 1


if __name__ == "__main__":
    sys.exit(main())
