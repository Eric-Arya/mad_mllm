"""Select AVHBench routing variants on the small split and evaluate paired predictions."""
import argparse
from collections import Counter
import hashlib
from html import escape
import json
from math import comb
from pathlib import Path
from statistics import median
import sys

from run_small_eval import SUBSET, UPSTREAM, read_json, score_run

sys.path.insert(0, str(UPSTREAM))
from score import extract_answer, normalize_answer

REFERENCE = Path(__file__).resolve().parent / "runs/2026-11-29_videollama2_av_small"
HOLDOUT = Path("/workspace/xcy/dataset/MAD/routing_holdout")
METHODS = ["single", "prior_contrast", "opposite_contrast", "route", "relative"]
NAMES = dict(single="只用目标模态", prior_contrast="联合 + γ × (目标 − 文本)",
             opposite_contrast="联合 + γ × (目标 − 另一模态)", route="题面路由 + MAD 融合",
             relative="相对注意力 + MAD 融合", head="单个注意力头 + MAD 融合")


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def records_for(folder, source):
    files = sorted(folder.glob("avh_weights_rank*.jsonl"))
    records = [None] * len(source)
    for rank, path in enumerate(files):
        for i, line in enumerate(path.read_text().splitlines()):
            index = i * len(files) + rank
            records[index] = json.loads(line)
            assert records[index]["question"] == source[index]["text"]
    if not all(records):
        raise ValueError(f"Incomplete routing records in {folder}")
    return records


def materialize(folder, source, records, choices, subset=SUBSET, timings=None):
    folder.mkdir(parents=True, exist_ok=True)
    rows = [dict(video_id=r["video_id"], task=r["task"], ground_truth=r["label"],
                 question=r["text"] + " Answer yes or no.", prediction=rec["answers"][method])
            for r, rec, method in zip(source, records, choices, strict=True)]
    if timings is not None:
        for row in rows:
            key = (row["video_id"], row["question"])
            row["inference_time"] = timings[key]
    save(folder / "avh_mad_av_2.5.json", rows)
    metrics, _, _ = score_run("avh", "mad", folder, subset)
    return metrics["overall"]["correct_predictions"]


def screen(root):
    src = read_json(SUBSET / "AVHBench/QA.json")
    records = records_for(root / "screen", src)
    totals = {m: materialize(root / "candidates" / m, src, records, [m] * len(src)) for m in METHODS}
    winner = max(METHODS, key=totals.get)
    save(root / "selection.json", dict(method=winner, correct=totals))
    print(winner, totals)


def route_as_video(rule, features):
    return rule["sign"] * (features[rule["head"]] - rule["threshold"]) > 0


def fit_rule(features, targets, training):
    counts = Counter(targets[i] for i in training)
    best_score = -1
    for head in range(len(features[0])):
        centers = [median(features[i][head] for i in training if targets[i] == video)
                   for video in (False, True)]
        rule = dict(head=head, sign=1 if centers[1] >= centers[0] else -1,
                    threshold=sum(centers) / 2)
        hits = Counter(targets[i] for i in training if route_as_video(rule, features[i]) == targets[i])
        balanced = sum(hits[target] / n for target, n in counts.items()) / 2
        if balanced > best_score:
            best_score, best = balanced, rule
    return best


def fit_head(root):
    src = read_json(SUBSET / "AVHBench/QA.json")
    records = records_for(root / "head_dev", src)
    features = [r["head_scores"] for r in records]
    targets = [r["task"] == "Audio-driven Video Hallucination" for r in src]
    ids = range(len(src))
    fold = [int(hashlib.sha256(r["video_id"].encode()).hexdigest(), 16) % 5 for r in src]
    cv = [None] * len(src)
    for held in range(5):
        rule = fit_rule(features, targets, [i for i in ids if fold[i] != held])
        for i in ids:
            if fold[i] == held:
                cv[i] = route_as_video(rule, features[i])
    assert None not in cv
    rule = fit_rule(features, targets, ids)
    answer_counts = {}
    for name, routes in (("head_cv", cv), ("head", [route_as_video(rule, f) for f in features])):
        choices = ["force_v" if v else "force_a" for v in routes]
        answer_counts[name + "_correct"] = materialize(root / "candidates" / name, src, records, choices)
        answer_counts[name + "_direction"] = sum(a == b for a, b in zip(routes, targets))
    save(root / "head_rule.json", dict(**rule, **answer_counts))
    print(rule, answer_counts)


def score_head_holdout(root):
    rule = read_json(root / "head_rule.json")
    src = read_json(HOLDOUT / "AVHBench/QA.json")
    raw = root / "head_holdout_cache"
    records = records_for(raw, src)
    forced = aligned(raw, HOLDOUT)
    times = {k: r["inference_time"] for k, r in forced.items()}
    choices = []
    for row, rec in zip(src, records, strict=True):
        key = (row["video_id"], row["text"] + " Answer yes or no.")
        assert forced[key]["prediction"] == rec["answers"]["force_v"]
        choices.append("force_v" if route_as_video(rule, rec["head_scores"]) else "force_a")
    materialize(root / "holdout_head", src, records, choices, HOLDOUT, times)
    return sum((choice == "force_v") == (row["task"] == "Audio-driven Video Hallucination")
               for choice, row in zip(choices, src, strict=True))


def table(headers, rows):
    def row(tag, values):
        return "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values) + "</tr>"
    return "<table>" + row("th", headers) + "".join(row("td", r) for r in rows) + "</table>"


def aligned(folder, subset):
    metrics, pred, _ = score_run("avh", "mad", folder, subset)
    data = read_json(pred)
    aligned_rows = {(r["video_id"], r["question"]): r for r in data}
    assert len(aligned_rows) == len(data)
    assert sum(correct(r) for r in data) == metrics["overall"]["correct_predictions"]
    return aligned_rows


def correct(r):
    return normalize_answer(extract_answer(r["prediction"])) == r["ground_truth"].lower()


def paired(root, key, left, right):
    assert left.keys() == right.keys()
    pairs = []
    for k, orig in left.items():
        new = right[k]
        assert orig["ground_truth"] == new["ground_truth"] and orig["task"] == new["task"]
        pairs.append(dict(video_id=k[0], question=k[1], task=orig["task"], label=orig["ground_truth"],
                          mad=orig["prediction"], candidate=new["prediction"],
                          mad_correct=correct(orig), candidate_correct=correct(new)))
    save(root / f"{key}_paired.json", pairs)
    results = []
    for task in ("总体", "Video-driven Audio Hallucination", "Audio-driven Video Hallucination"):
        rows = [row for row in pairs if task == "总体" or row["task"] == task]
        up = sum(r["candidate_correct"] and not r["mad_correct"] for r in rows)
        down = sum(r["mad_correct"] and not r["candidate_correct"] for r in rows)
        n = up + down
        p = min(1., 2 * sum(comb(n, i) for i in range(min(up, down) + 1)) / 2**n)
        results.append([task, len(rows), sum(r["mad_correct"] for r in rows),
                        sum(r["candidate_correct"] for r in rows), up, down, round(p, 4)])
    print(key, results)
    return table(["任务", "题数", "MAD 答对", "候选答对", "错→对", "对→错", "配对精确检验 p"], results)


def report(root):
    selection = read_json(root / "selection.json")
    method = selection["method"]
    rule = read_json(root / "head_rule.json")
    holdout_direction = score_head_holdout(root)
    original_small = aligned(REFERENCE, SUBSET)
    original_hold = aligned(root / "holdout_mad", HOLDOUT)
    assert not {k[0] for k in original_small}.intersection(k[0] for k in original_hold)
    splits = [("dev", original_small, SUBSET), ("holdout", original_hold, HOLDOUT)]
    for _, preds, _ in splits:
        assert len(preds) == 200
    assert Counter((r["task"], r["ground_truth"]) for r in original_small.values()) == Counter(
        (r["task"], r["ground_truth"]) for r in original_hold.values())
    doc = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>AVHBench 模态路由</title>
<style>body{max-width:65rem;margin:2rem auto;padding:1rem;font:16px/1.6 system-ui;color:#243140}td,th{padding:.3rem .7rem;border-bottom:1px solid #bcc8d4;text-align:right}td:first-child,th:first-child{text-align:left}table{border-collapse:collapse}</style><main>
<h1>AVHBench 模态路由实验</h1>
<p>VideoLLaMA2.1-7B-AV，γ=2.5，贪心解码 1 token，使用 Chung 的 AVHBench 评分脚本。开发集和复核集各 200 题，视频 ID 无交集；每组含视频诱发音频幻觉 134 题、音频诱发视频幻觉 66 题，两个方向内各有一半 Yes 和一半 No。配对精确检验按题计算，部分视频有多题。</p>''']
    doc.append("<h2>开发集筛选</h2>" + table(["方法", "答对 / 200"],
               [["原始 baseline", read_json(REFERENCE / "avh_baseline_scores.json")["overall"]["correct_predictions"]],
                ["原始 MAD", sum(correct(r) for r in original_small.values())],
                ["直接使用总注意力交集", read_json(root.parent / "attention_overlap_small/avh_mad_scores.json")["overall"]["correct_predictions"]],
                *[[NAMES[m], selection["correct"][m]] for m in METHODS],
                ["单头路由（按视频五折交叉验证）", rule["head_cv_correct"]]]))
    doc.append(f"<p>五种候选共享每题四个分支的首步 logits。在开发集上选出「{NAMES[method]}」。题面规则用英文视听词决定目标，冲突或均未出现时使用联合模态；相对注意力规则将问题对每个模态的注意力总和除以问题前一个 token 对该模态的注意力总和，再分配交集。</p>")
    doc.append(f"<p>单头规则使用联合分支最后一层中一个头。以问题各 token 对视觉、音频的平均注意力质量计算对数比，再减去问题前一个 token 的对数比。用开发集的目标模态监督，选择平衡方向准确率最高的头；阈值取两类中位数的中点。按视频五折交叉验证识别目标方向 {rule['head_cv_direction']}/200；独立视频复核 {holdout_direction}/200。最终头编号 {rule['head']}（从 0 起），阈值 {rule['threshold']:.4f}，方向系数 {rule['sign']}。推理阶段只用题面和媒体。</p>")
    timing = []
    holdout_counts = {}
    for split, original, subset in splits:
        candidates = [(method, root / ("candidates/" + method if split == "dev" else "holdout_selected")),
                      ("head", root / ("candidates/head_cv" if split == "dev" else "holdout_head"))]
        for name, path in candidates:
            new = aligned(path, subset)
            key = f"{split}_{name}"
            title = "开发集" if split == "dev" else "独立视频复核"
            doc.append(f"<h2>{title} · {NAMES[name]}</h2>" + paired(root, key, original, new))
            doc.append(f'<p><a href="{key}_paired.json">逐题配对预测</a></p>')
            if split == "holdout":
                holdout_counts[name] = sum(correct(r) for r in new.values())
                if not timing:
                    timing.append(["原始 MAD", sum(r["inference_time"] for r in original.values()) / len(original)])
                timing.append([NAMES[name], sum(r["inference_time"] for r in new.values()) / len(new)])
    doc.append("<h2>独立复核耗时</h2>" + table(["方法", "平均秒/题"], [[m, f"{t:.2f}"] for m, t in timing]))
    doc.append("<p>每个正式作业用两张 H100，batch size 为 1。计时含预处理和解码，排除加载模型。改法省去模态询问和生成最后一个 token 后的缓存更新。为加快复核，单头方法共享四个分支的前向，缓存两个可能路由各自的首 token，使用开发集固定的头和阈值选取答案。单头耗时含两种融合和权重记录，其他作业的并发负载也会影响计时。</p></main></html>")
    original_n = sum(correct(r) for r in original_hold.values())
    doc.insert(1, f"<p><strong>独立复核</strong>　原始 MAD 答对 {original_n}/200，题面路由答对 {holdout_counts[method]}/200，单头注意力路由答对 {holdout_counts['head']}/200。开发集筛选出的题面路由优势未在独立视频上复现。</p>")
    print("seconds", timing)
    (root / "results.html").write_text("".join(doc), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("screen", "fit-head", "report"))
    parser.add_argument("--root", type=Path, default=Path("runs/routing_iteration"))
    args = parser.parse_args()
    {"screen": screen, "fit-head": fit_head, "report": report}[args.phase](args.root.resolve())
