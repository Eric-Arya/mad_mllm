"""Select AVHBench routing variants on the small split and evaluate paired predictions."""
import argparse
from collections import Counter
import hashlib
from html import escape
from importlib.metadata import version
import json
from math import comb, isfinite
from pathlib import Path
import re
from statistics import median
import sys

from run_small_eval import SUBSET, UPSTREAM, read_fusion_config, read_json, score_run, target_modality

sys.path.insert(0, str(UPSTREAM))
from score import evaluate_by_task, extract_answer, normalize_answer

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


def fusion_records(folder, subset, config):
    log = (folder / "avh_mad.log").read_text(encoding="utf-8")
    recorded = next(line for line in log.splitlines() if line.startswith("MAD_FUSION_COMPARISON="))
    actual_config = json.loads(recorded.split("=", 1)[1])
    actual_config.setdefault("max_new_tokens", 1)
    if actual_config != config:
        raise ValueError(f"{folder} used a different fusion configuration")
    packed = read_json(folder / f"avh_mad_av_{config['gamma']}.json")
    records = []
    for row in packed:
        if row["prediction"].startswith("ERROR:"):
            raise ValueError(f"{folder} inference error: {row['prediction']}")
        metadata = {key: value for key, value in row.items() if key != "prediction"}
        records.append(dict(metadata, **json.loads(row["prediction"])))
    expected = Counter(
        (row["video_id"], row["task"], row["text"] + " Answer yes or no.", row["label"].lower())
        for row in read_json(subset / "AVHBench/QA.json")
    )
    actual = Counter(
        (row["video_id"], row["task"], row["question"], row["ground_truth"].lower())
        for row in records
    )
    if actual != expected:
        raise ValueError(f"{folder} does not contain exactly the configured AVHBench split")
    return records


def fusion_report(root, config):
    gamma = config["gamma"]
    filename = f"avh_mad_av_{gamma}.json"
    source_names = {"original": "原始模态询问", "attention": "末层注意力交集"}
    fusion_names = {"mad": "原始 MAD 融合", "full_branch": "Full-Branch", "simplified": "Simplified"}
    summary = []
    sections = []
    count_discrepancies = []
    for split, title, subset in (("dev", "开发集", SUBSET), ("holdout", "独立视频复核集", HOLDOUT)):
        folder = root / split
        records = fusion_records(folder, subset, config)
        save(folder / "predictions.json", records)
        for source in config["weight_sources"]:
            scored = {}
            nonbinary = {}
            links = []
            for fusion in config["fusions"]:
                key = f"{source}_{fusion}"
                candidate = folder / key
                candidate.mkdir(exist_ok=True)
                rows = [dict(video_id=row["video_id"], task=row["task"], question=row["question"],
                             ground_truth=row["ground_truth"], prediction=row["answers"][key]) for row in records]
                save(candidate / filename, rows)
                metrics, _, score = score_run("avh", "mad", candidate, subset, gamma=gamma)
                scored[fusion] = [correct(row) for row in rows]
                nonbinary[fusion] = [
                    normalize_answer(extract_answer(row["prediction"])) not in {"yes", "no"} for row in rows
                ]
                correct_count = sum(scored[fusion])
                official_count = metrics["overall"]["correct_predictions"]
                if correct_count != official_count:
                    count_discrepancies.append([title, source_names[source], fusion_names[fusion],
                                                correct_count, official_count])
                links.append(f'<a href="{escape(str(score.relative_to(root)))}">{fusion_names[fusion]}官方评分</a>')
                summary.append([title, source_names[source], fusion_names[fusion],
                                f"{correct_count}/{len(rows)}", f"{correct_count / len(rows):.1%}",
                                str(sum(nonbinary[fusion]))])
            groups = {
                "总体": list(range(len(records))),
                "视频诱发音频幻觉": [i for i, r in enumerate(records) if r["task"] == "Video-driven Audio Hallucination"],
                "音频诱发视频幻觉": [i for i, r in enumerate(records) if r["task"] == "Audio-driven Video Hallucination"],
            }
            comparisons = []
            for group, indices in groups.items():
                for fusion, predictions in scored.items():
                    baseline = scored.get("mad")
                    up = sum(predictions[i] and not baseline[i] for i in indices) if baseline is not None else "—"
                    down = sum(baseline[i] and not predictions[i] for i in indices) if baseline is not None else "—"
                    comparisons.append([group, fusion_names[fusion], len(indices), sum(predictions[i] for i in indices),
                                        up, down, sum(nonbinary[fusion][i] for i in indices)])
            sections.append(f"<h2>{title} · {source_names[source]}</h2>" + table(
                ["任务", "融合公式", "题数", "答对", "错→对", "对→错", "其他输出"], comparisons,
            ) + f"<p><a href='{split}/predictions.json'>逐题答案和权重</a> · " + " · ".join(links) + "</p>")

    rounding_note = ""
    if count_discrepancies:
        rounding_note = (
            "<h2>计数核对</h2><p>准确率按官方答案归一化规则逐题计数。"
            "上游脚本将分任务准确率乘回题数再截断为整数，以下条件少计了答对题数。</p>"
            + table(["数据", "权重", "融合公式", "逐题计数", "官方脚本计数"], count_discrepancies)
        )
    document = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Full-Branch Weighted MAD</title>
<style>body{{max-width:66rem;margin:2rem auto;padding:0 1rem;font:16px/1.6 system-ui;color:#243140}}
th,td{{padding:.4rem .65rem;border-bottom:1px solid #bcc8d4;text-align:right}}
th:first-child,td:first-child{{text-align:left}}table{{border-collapse:collapse}}a{{color:#155a8a}}</style>
<main><h1>Full-Branch Weighted MAD</h1>
<p>沿用此前 attention 路由实验的 AVHBench 开发集和独立视频复核集，各 200 题。
每套包含视频诱发音频幻觉 134 题、音频诱发视频幻觉 66 题。两套数据的视频 ID 无交集。</p>
<p>VideoLLaMA2.1-7B-AV，γ={gamma}，贪心解码 1 token，batch size 1，DataLoader worker 0，种子 42。
每套数据使用两张 H100，两套并行。PyTorch {escape(version('torch'))}，
Transformers {escape(version('transformers'))}，Accelerate {escape(version('accelerate'))}。</p>
{table(["数据", "权重", "融合公式", "答对", "准确率", "其他输出"], summary)}
<p>同一道题的所有条件共用 AV、V、A、question-only 四组首步 logits。模态询问使用原始 MAD 的 audio、video、both 三项 softmax。
attention 权重沿用最后一层各头的注意力交集，模态内采用 {escape(config["attention_reduction"])} 归约。
Full-Branch 的联合分支用音频和视频 logits 作对照，即使对应的单模态权重为零。
Simplified 统一用 question-only 作对照，权重为零的模态 logits 系数为零。</p>
<p>错→对和对→错均与同一权重来源的原始 MAD 融合做逐题比较。
其他输出计入错误，指按上游 AVHBench 规则归一化后仍在 Yes/No 之外的首 token。</p>
{"".join(sections)}{rounding_note}</main></html>
"""
    (root / "results.html").write_text(document, encoding="utf-8")
    for row in summary:
        print(" | ".join(row))


def direct_polarity(response):
    match = re.fullmatch(r"[\W_]*(yes|no)[\W_]*", response, re.IGNORECASE)
    return match[1].lower() if match else None


def semantic_cases(records):
    cases = {
        (row["question"].removesuffix(" Answer yes or no."), response)
        for row in records for response in row["answers"].values()
        if direct_polarity(response) is None
    }
    return {
        str(index): dict(question=question, response=response)
        for index, (question, response) in enumerate(sorted(cases), start=1)
    }


def copula_audit(cases, judgments):
    copula = r"is(?:n't|\s+not)?"
    patterns = {
        "整句是 is / isn't / is not": re.compile(rf"^[\W_]*({copula})[\W_]*$"),
        "完整省略句，如 it is / it isn't": re.compile(rf"^[\W_]*(?:it|he|she|that|there)\s+({copula})[\W_]*$"),
        "句中任意位置出现 is / isn't / is not": re.compile(rf"\b({copula})\b"),
    }
    rows = []
    conflicts = []
    for rule, pattern in patterns.items():
        outcomes = Counter()
        for key, case in cases.items():
            if not case["question"].casefold().startswith("is "):
                continue
            text = case["response"].casefold().replace("’", "'")
            match = pattern.search(text)
            if not match:
                continue
            inferred = "yes" if match[1] == "is" else "no"
            judged = judgments[key]
            status = "equal" if inferred == judged else "unclear" if judged == "unclear" else "opposite"
            outcomes[status] += 1
            if status != "equal":
                conflicts.append([rule, key, case["question"], case["response"], inferred, judged])
        rows.append([rule, outcomes.total(), outcomes["equal"], outcomes["opposite"], outcomes["unclear"]])
    return rows, conflicts


def evaluation_identity(row):
    return (row["video_id"], row["task"], row["question"], row["ground_truth"].lower())


def paired_records(records, others):
    indexed = {evaluation_identity(row): row for row in others}
    if len(indexed) != len(records) or len(indexed) != len(others) or (
        indexed.keys() != {evaluation_identity(row) for row in records}
    ):
        raise ValueError("Runs must match question for question")
    return ((row, indexed[evaluation_identity(row)]) for row in records)


def attach_original_fusions(records, originals, methods):
    for row, other in paired_records(records, originals):
        row["weights"]["original"] = other["weights"]["original"]
        for key in methods:
            row["answers"][key] = other["answers"][key]
            row["generation"][key] = other["generation"][key]
            if "first_step_logits" in other:
                scores = other["first_step_logits"][key]
            else:
                cached = other["first_step"][key]
                scores = {"Yes": cached["yes_logit"], "No": cached["no_logit"]}
            row["first_step_logits"][key] = scores


def attach_first_step(records, probe_records):
    max_weight_difference = 0.0
    for row, other in paired_records(records, probe_records):
        max_weight_difference = max(max_weight_difference, *(
            abs(value - other["weights"][source][key])
            for source, weights in row["weights"].items() for key, value in weights.items()
        ))
        logits = other["first_step_logits"]
        if logits.keys() != row["answers"].keys():
            raise ValueError(f"First-step methods differ for {row['video_id']}")
        row["first_step"] = {}
        for key, scores in logits.items():
            yes, no = scores["Yes"], scores["No"]
            if not (isfinite(yes) and isfinite(no)):
                raise ValueError(f"Nonfinite first-step scores for {row['video_id']} and {key}")
            answer = "yes" if yes > no else "no" if no > yes else "unclear"
            row["first_step"][key] = dict(yes_logit=yes, no_logit=no, answer=answer)
    return max_weight_difference


def official_correct_count(records, method):
    rows = [dict(task=row["task"], ground_truth=row["ground_truth"], prediction=row["answers"][method])
            for row in records]
    scores = evaluate_by_task(rows)
    if sum(task["total_samples"] for task in scores.values()) != len(records):
        raise ValueError(f"The official scorer omitted responses for {method}")
    return sum(task["correct_predictions"] for task in scores.values())


def paired_accuracy(records, reference, candidate, judge):
    outcomes = Counter(
        (judge(row, reference) == row["ground_truth"].lower(),
         judge(row, candidate) == row["ground_truth"].lower())
        for row in records
    )
    return (outcomes[True, True] + outcomes[True, False], outcomes[True, True] + outcomes[False, True],
            outcomes[False, True], outcomes[True, False])


def first_step_report(records, names, semantic_metrics, max_weight_difference=None):
    metrics = {}
    summary = []
    agreement_metrics = {}
    agreement_rows = []
    for key, name in names.items():
        answers = Counter(row["first_step"][key]["answer"] for row in records)
        correct = sum(row["first_step"][key]["answer"] == row["ground_truth"].lower() for row in records)
        n = len(records)
        metrics[key] = dict(correct=correct, total=n, yes=answers["yes"], no=answers["no"],
                            tied=answers["unclear"])
        counts = (semantic_metrics[key]["official_correct"], semantic_metrics[key]["correct"], correct)
        summary.append([name, *[f"{count}/{n}（{count / n:.1%}）" for count in counts], answers["unclear"]])
        judgments = Counter(
            (row["semantic"][key], row["first_step"][key]["answer"]) for row in records
        )
        same = judgments["yes", "yes"] + judgments["no", "no"]
        yes_no, no_yes = judgments["yes", "no"], judgments["no", "yes"]
        decided = same + yes_no + no_yes
        agreement_metrics[key] = dict(same=same, total=n, both_decided=decided,
                                      semantic_yes_first_step_no=yes_no, semantic_no_first_step_yes=no_yes,
                                      unresolved=n - decided)
        agreement_rows.append([name, f"{same}/{n}（{same / n:.1%}）",
                               f"{same}/{decided}（{same / decided:.1%}）" if decided else "—",
                               yes_no, no_yes, n - decided])
    reference, *candidates = names
    paired = {}
    for key in candidates:
        _, _, up, down = paired_accuracy(records, reference, key, lambda row, method: row["first_step"][method]["answer"])
        paired[key] = dict(wrong_to_right=up, right_to_wrong=down)
    common = [row for row in records if all(row["first_step"][key]["answer"] != "unclear" for key in names)]
    common_correct = {
        key: sum(row["first_step"][key]["answer"] == row["ground_truth"].lower() for row in common)
        for key in names
    }
    fallback_examples = []
    for row in records:
        for key in row["missing_target_defaulted_to_no"]:
            score = row["first_step"][key]
            fallback_examples.append([
                names[key], row["question"].removesuffix(" Answer yes or no."), row["answers"][key],
                row["ground_truth"], score["answer"], f"{score['no_logit'] - score['yes_logit']:+.3f}",
            ])
    weight_note = (f"两次运行的模态权重最大绝对差为 {max_weight_difference:.3g}。"
                   if max_weight_difference is not None else "")
    pair_rows = [[names[key], scores["wrong_to_right"], scores["right_to_wrong"]] for key, scores in paired.items()]
    common_note = ""
    if common and len(common) != len(records):
        common_note = "<p>双方首步均未平分的题目中，" + "，".join(
            f"{escape(name)} 答对 {common_correct[key]}/{len(common)} 题" for key, name in names.items()
        ) + "。</p>"
    doc = f"""
<h2>评分结果</h2>
{table(["方法", "原始官方评分", "语义评分", "首步 Yes/No 二选一", "首步平分"], summary)}
<p>原始官方评分复用上游 AVHBench <code>score.py</code> 的答案提取和计数，输入为同一批完整生成回答。</p>
<p>首步评分在原 prompt 上计算融合后的 logits，在单 token 的 <code>Yes</code> 和 <code>No</code>
之间取分数较高的一项。平分计为无法判定。它衡量首步二选一偏好，完整生成回答另按语义评分。</p>
<h2>语义评分与首步二选一的一致性</h2>
{table(["方法", "全部题一致率", "双方均明确时一致率", "语义 Yes／首步 No",
        "语义 No／首步 Yes", "任一方无法判定"], agreement_rows)}
<p>首步逐题比较以 {escape(names[reference])} 为对照。{weight_note}</p>
{table(["方法", "错→对", "对→错"], pair_rows)}
{common_note}
<details><summary>查看因未提到对象而补判 No 的回答及首步分数</summary>
{table(["方法", "题目", "完整回答", "标签", "首步二选一", "No − Yes logit"], fallback_examples)}</details>
"""
    return doc, dict(methods=metrics, **paired[candidates[0]], paired_comparisons=paired,
                     max_weight_difference=max_weight_difference, agreement_with_semantic=agreement_metrics,
                     common_decided=dict(total=len(common), correct=common_correct))


def semantic_report(root, config, records, cases, probe_records=None, split_records=None):
    if read_json(root / "semantic_review.json") != cases:
        raise ValueError("Blinded cases do not match this run")
    judgments = read_json(root / "semantic_judgments.json")
    if judgments.keys() != cases.keys() or any(
        result not in ("yes", "no", "unclear") for result in judgments.values()
    ):
        raise ValueError("All blinded cases need exactly one yes/no/unclear judgment")
    mention_path = root / "target_mentions.json"
    target_mentions = read_json(mention_path) if mention_path.is_file() else None
    if target_mentions is not None and (
        target_mentions.keys() != {key for key in judgments if judgments[key] == "unclear"}
        or any(type(value) is not bool for value in target_mentions.values())
    ):
        raise ValueError("Target mentions must be reviewed for exactly the unclear cases")
    missing_targets = {key for key, mentioned in (target_mentions or {}).items() if not mentioned}
    case_ids = {(item["question"], item["response"]): key for key, item in cases.items()}
    if config.get("include_baseline"):
        names = {"baseline": "原始 Baseline"}
        setup = ("Baseline 使用原答题指令 <code>Answer only 'Yes' or 'No'.</code> 和原生生成器。"
                 "平均注意力交集把末层问题到模态的注意力总量除以该模态的 token 数，"
                 f"再用交集权重做原始 MAD 融合，γ={config['gamma']}。"
                 "它使用原 MAD 指令 <code>Answer yes or no.</code>")
        if "original_mad" in records[0]["answers"]:
            names["original_mad"] = "原始 MAD"
            setup += (" 原始 MAD 使用模态询问权重和相同的 MAD 答题指令。"
                      "开发集沿用已有 64-token 回答与首步 logits，验证集在同一配置下补跑。")
        if "original_full_branch" in records[0]["answers"]:
            names["original_full_branch"] = "Full-Branch"
            setup += " Full-Branch 也使用原始模态询问权重，开发集沿用已有结果，验证集单独补跑。"
        names["attention_mad"] = "平均注意力交集 + MAD"
    else:
        names = {"original_mad": "原始 MAD", "original_full_branch": "Full-Branch"}
        setup = f"两种融合保留原答题 prompt，使用原始模态询问权重，γ={config['gamma']}。"
    cap = config["max_new_tokens"]
    for row in records:
        question = row["question"].removesuffix(" Answer yes or no.")
        row["semantic"] = {}
        row["missing_target_defaulted_to_no"] = []
        for key, response in row["answers"].items():
            polarity = direct_polarity(response)
            if polarity is None:
                case_id = case_ids[question, response]
                polarity = judgments[case_id]
                if case_id in missing_targets:
                    polarity = "no"
                    row["missing_target_defaulted_to_no"].append(key)
            row["semantic"][key] = polarity
            gen = row["generation"][key]
            if not (1 <= gen["token_count"] <= cap):
                raise ValueError(f"Invalid generation length for {row['video_id']} and {key}")
            if key != "baseline" and not gen["eos"] and gen["token_count"] != cap:
                raise ValueError(f"Invalid generation record for {row['video_id']} and {key}")
    metrics = {}
    summary = []
    supplement_rows = []
    for key, name in names.items():
        correct_count = sum(row["semantic"][key] == row["ground_truth"].lower() for row in records)
        unclear_count = sum(row["semantic"][key] == "unclear" for row in records)
        lengths = [row["generation"][key]["token_count"] for row in records]
        reached_cap = sum(length == cap for length in lengths)
        truncated = sum(row["generation"][key]["token_count"] == cap and not row["generation"][key]["eos"]
                        for row in records)
        amended = [row for row in records if key in row["missing_target_defaulted_to_no"]]
        recovered = sum(row["ground_truth"].lower() == "no" for row in amended)
        n = len(records)
        official_count = official_correct_count(records, key)
        metrics[key] = dict(correct=correct_count, total=n, unclear=unclear_count,
                            official_correct=official_count,
                            reached_cap=reached_cap, truncated=truncated, median_tokens=median(lengths),
                            missing_target_defaulted_to_no=len(amended), correct_added=recovered)
        supplement_rows.append([name, len(amended), recovered])
        summary.append([name, f"{official_count}/{n}（{official_count / n:.1%}）",
                        f"{correct_count}/{n}（{correct_count / n:.1%}）", unclear_count,
                        f"{reached_cap}/{n}（{reached_cap / n:.1%}）", truncated, median(lengths)])
    by_task = []
    reference, *candidates = names
    for task, group in (
        ("总体", records),
        ("视频诱发音频幻觉", [row for row in records if row["task"] == "Video-driven Audio Hallucination"]),
        ("音频诱发视频幻觉", [row for row in records if row["task"] == "Audio-driven Video Hallucination"]),
    ):
        for key in candidates:
            pair = paired_accuracy(group, reference, key, lambda row, method: row["semantic"][method])
            labels = [task, len(group)]
            if len(candidates) > 1:
                labels.append(names[key])
            by_task.append([*labels, *pair])
    paired_headers = ["任务", "题数"]
    if len(candidates) > 1:
        paired_headers += ["对比方法", names[reference] + " 答对", "对比方法答对"]
    else:
        paired_headers.extend(name + " 答对" for name in names.values())
    paired_headers.extend(["错→对", "对→错"])
    audit_rows, audit_conflicts = copula_audit(cases, judgments)
    all_metrics = dict(methods=metrics, paired=by_task, copula_audit=audit_rows, copula_conflicts=audit_conflicts)
    first_step = ""
    weight_difference = None
    if probe_records is not None:
        weight_difference = attach_first_step(records, probe_records)
    elif config.get("first_step_binary_scores"):
        attach_first_step(records, records)
    if probe_records is not None or config.get("first_step_binary_scores"):
        first_step, all_metrics["first_step"] = first_step_report(records, names, metrics, weight_difference)
    split_section = ""
    if split_records:
        split_table = []
        all_metrics["splits"] = {}
        for split, title in (("dev", "开发集"), ("holdout", "验证集")):
            group = split_records[split]
            n = len(group)
            split_metrics = {}
            for key, name in names.items():
                correct = sum(row["semantic"][key] == row["ground_truth"].lower() for row in group)
                forced = sum(row["first_step"][key]["answer"] == row["ground_truth"].lower() for row in group)
                unclear = sum(row["semantic"][key] == "unclear" for row in group)
                tied = sum(row["first_step"][key]["answer"] == "unclear" for row in group)
                official_count = official_correct_count(group, key)
                split_metrics[key] = dict(total=n, semantic_correct=correct, first_step_correct=forced,
                                          semantic_unclear=unclear, first_step_tied=tied, official_correct=official_count)
                split_table.append([title, name, f"{official_count}/{n}（{official_count / n:.1%}）",
                                    f"{correct}/{n}（{correct / n:.1%}）",
                                    f"{forced}/{n}（{forced / n:.1%}）", unclear, tied])
            all_metrics["splits"][split] = split_metrics
            save(root / split / "predictions.json", group)
        split_section = "<h2>开发集与验证集</h2>" + table(
            ["数据", "方法", "原始官方评分", "语义评分", "首步 Yes/No 二选一", "语义无法判定", "首步平分"],
            split_table,
        )
        dataset_setup = "开发集与验证集各 200 题，按视频隔离。各次推理使用两张 H100，每张卡处理 100 题。"
        prediction_links = ('<a href="dev/predictions.json">开发集逐题结果</a> · '
                            '<a href="holdout/predictions.json">验证集逐题结果</a>')
    else:
        save(root / "dev" / "predictions.json", records)
        dataset_setup = f"开发集 {len(records)} 题。两张 H100 各处理 100 道题。"
        prediction_links = '<a href="dev/predictions.json">逐题原始输出、权重与评分</a>'
    save(root / "metrics.json", all_metrics)

    examples = [
        [names[key], row["question"].removesuffix(" Answer yes or no."), row["ground_truth"],
         row["answers"][key], row["semantic"][key]]
        for row in records for key in names
        if direct_polarity(row["answers"][key]) is None
    ]
    supplement = ""
    if target_mentions is not None:
        supplement = (
            "<h2>目标对象缺失的补充规则</h2><p>先按完整回答判断语义。"
            "仅当语义无法判定且没有明确提到问题中的对象时，将回答判为 No。"
            "对象判定基于题目和回答。<a href='target_mentions.json'>逐条对象判定</a></p>"
            + table(["方法", "改判为 No", "新增答对"], supplement_rows)
        )
    doc = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AVHBench 64-token 语义重评</title>
<style>body{{max-width:68rem;margin:2rem auto;padding:0 1rem;font:16px/1.6 system-ui;color:#243140}}
th,td{{padding:.4rem .65rem;border-bottom:1px solid #bcc8d4;text-align:left;vertical-align:top}}
table{{border-collapse:collapse}}details td{{white-space:pre-wrap;overflow-wrap:anywhere}}a{{color:#155a8a}}</style>
<main><h1>AVHBench 64-token 语义重评</h1>
<p>VideoLLaMA2.1-7B-AV。{dataset_setup} 每题评测 {len(names)} 种方法，生成上限为 {cap} token。</p>
<p>{setup}</p>
{first_step}
{split_section}
{table(["方法", "原始官方评分", "语义答对", "语义无法判定", "达到上限", "达到上限且未结束", "生成 token 中位数"], summary)}
<p>直接 Yes/No 忽略大小写、空白和标点。其他回答按题目和完整回答判断语义，复核时隐藏方法和标签。
无法判定的答复计入分母。生成长度包含 EOS。</p>
{supplement}
<h2>逐题配对</h2>
{table(paired_headers, by_task)}
<h2>is / isn't / is not 评分规则核对</h2>
<p>在非直接 Yes/No 的去重回答中，对比候选规则和初始语义判定。</p>
{table(["规则", "触发", "一致", "相反", "语义无法判定"], audit_rows)}
<details><summary>查看规则失效的回答</summary>
{table(["规则", "盲评编号", "题目", "回答", "规则判定", "语义判定"], audit_conflicts)}</details>
<p>{prediction_links} ·
<a href="semantic_review.json">盲评题目和回答</a> ·
<a href="semantic_judgments.json">语义判定</a> · <a href="metrics.json">汇总数据</a></p>
<details><summary>查看需要语义判断的原始回答</summary>
{table(["方法", "题目", "标签", "回答", "语义判定"], examples)}</details>
</main></html>
"""
    (root / "results.html").write_text(doc, encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))
    if first_step:
        print(json.dumps(all_metrics["first_step"], ensure_ascii=False))
    if split_records:
        print(json.dumps(all_metrics["splits"], ensure_ascii=False))


def cached_binary_records(source, split, runs):
    """Replay the stopping rule from recorded tokens, without reconstructing token boundaries."""
    from tokenizers import Tokenizer
    from run_small_eval import MODEL

    records = read_json(source / "semantic_predictions.json")
    first_words = read_json(runs / "2026-12-02_full_branch_weighted" / split / "predictions.json")
    decoder = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    for row, probe in paired_records(records, first_words):
        row.pop("semantic", None)
        for method, answer in row["answers"].items():
            stop = row["generation"][method]
            if "first_token_id" in stop:
                word = decoder.decode([stop["first_token_id"]])
            else:
                word = probe["answers"][method]
            if not answer.startswith(word):
                raise ValueError(f"Recorded first token mismatch: {word!r} / {answer!r}")
            if word.strip().lower() in ("yes", "no"):
                row["answers"][method] = word
                stop.update(token_count=1, eos=False, binary_stop=True)
            else:
                prefix = word.lstrip().lower()
                if any(label.startswith(prefix) for label in ("yes", "no")):
                    raise ValueError("More recorded tokens needed for possible early stop")
                stop["binary_stop"] = False
    if split == "holdout" and all(r["generation"]["original_mad"]["binary_stop"] for r in records):
        # Both algorithms have identical first-token logits and all reference sequences already stopped.
        key = "original_joint_continuation"
        for row in records:
            for field in ("answers", "generation", "first_step_logits"):
                row[field][key] = row[field]["original_mad"]
            row["reused_first_step_methods"] = [key]
    return records


def candidate_stage(folder, split, config_path, profile, ledger_path, reference_only=False, reuse_full=None):
    """Audit cached/paired 64-token outputs without using logit values for scoring."""
    runs = Path(__file__).parent / "runs"
    cached_dev = runs / "2026-12-02_full_branch_64"
    cached_holdout = runs / "2026-12-02_mean_attention_baseline_64"
    config = read_fusion_config(config_path, profile)
    if reuse_full is not None:
        records = cached_binary_records(reuse_full, split, runs)
    elif split == "cmm":
        log = (folder / "cmm_mad.log").read_text().splitlines()
        recorded = next(line.partition("=")[2] for line in log if line.startswith("MAD_FUSION_COMPARISON="))
        if json.loads(recorded) != config:
            raise ValueError("CMM fusion configuration mismatch")
        path = folder / f"cmm_mad_av_{config['gamma']}.json"
        packed = [json.loads(line) for line in path.read_text().splitlines()]
        expected = read_json(SUBSET / "CMM/all_data_final_reorg.json")
        identity = lambda r: (r["video_path"], r["question"], r["answer"], r["sub_category"])
        if Counter(map(identity, packed)) != Counter(map(identity, expected)) or len(packed) != 240:
            raise ValueError("CMM sample mismatch")
        records = [dict(video_id=r["video_path"], task=r["sub_category"], question=r["question"],
                        ground_truth=r["answer"], **json.loads(r["pred"])) for r in packed]
        if config.get("stop_on_binary") and "original_mad" not in records[0]["answers"]:
            cached = read_json(folder.parent / "cmm" / "semantic_predictions.json")
            for row, other in paired_records(records, cached):
                for field in ("answers", "first_step_logits", "generation"):
                    row[field]["original_mad"] = other[field]["original_mad"]
                row["reference_source"] = "../cmm/semantic_predictions.json"
        if config.get("stop_on_binary"):
            previous = [json.loads(line) for line in (REFERENCE / "cmm_mad_av_2.5.json").read_text().splitlines()]
            if Counter(map(identity, previous)) != Counter(map(identity, packed)):
                raise ValueError("Cached CMM reference coverage mismatch")
            previous_answers = {identity(r): r["pred"] for r in previous}
            for row, raw in zip(records, packed):
                first_word = previous_answers[identity(raw)]
                if first_word.strip().lower() not in {"yes", "no"}:
                    raise ValueError("Cached CMM MAD output needs continuation")
                # Keep both observations. Use the same-forward reference for the paired comparison.
                row["reference_replay_match"] = first_word == row["answers"]["original_mad"]
                row["live_reference_answer"] = row["answers"]["original_mad"]
                row["archived_reference_answer"] = first_word
    else:
        if split == "dev":
            originals = read_json(cached_dev / "dev/predictions.json")
        else:
            originals = fusion_records(cached_holdout / "original_mad_holdout", HOLDOUT,
                                       read_fusion_config(config_path, "original_mad_64"))
        if reference_only:
            records = [dict(r, answers={"original_mad": r["answers"]["original_mad"]}) for r in originals]
        else:
            records = fusion_records(folder, SUBSET if split == "dev" else HOLDOUT, config)
            if config.get("stop_on_binary"):
                cache = read_json(folder.parent / f"cached_{split}" / "semantic_predictions.json")
                for row, ref in paired_records(records, cache):
                    for key in ref["answers"]:
                        if key in row["answers"] and row["answers"][key] != ref["answers"][key]:
                            raise ValueError(f"Early-stop replay mismatch at {evaluation_identity(row)} / {key}")
                    for key in ("answers", "first_step_logits", "generation"):
                        row[key].update(ref[key])
            elif "original_mad" in records[0]["answers"]:
                for current, previous in paired_records(records, originals):
                    if current["answers"]["original_mad"] != previous["answers"]["original_mad"]:
                        raise ValueError(f"Original MAD text differs from cached reference at {evaluation_identity(current)}")
            else:
                attach_original_fusions(records, originals, ["original_mad"])
    # A standalone binary token is already the complete generation under this stopping rule.
    for branch in ("joint", "audio"):
        name = f"original_{branch}_only"
        if not (config.get("record_branch_tokens") and config.get("stop_on_binary")):
            continue
        if not all(row.get("branch_first_step", {}).get(branch, {}).get("text", "").strip().lower()
                   in {"yes", "no"} for row in records):
            continue
        for row in records:
            token = row["branch_first_step"][branch]
            if name in row["answers"] and row["answers"][name] != token["text"]:
                raise ValueError("Recorded branch token disagrees with direct greedy decoding")
            row["answers"][name] = token["text"]
            row["first_step_logits"][name] = token["binary_logits"]
            row["generation"][name] = dict(first_token_id=token["token_id"], first_token_logit=token["token_logit"],
                                           token_count=1, eos=False, binary_stop=True)
            row.setdefault("replayed_methods", {})[name] = f"{branch} branch, recorded standalone binary token"
    for row in records:
        for prefix in ("original_", "grounded_"):
            if all(prefix + key in row["answers"] for key in ("joint_only", "target_only")):
                src = prefix + ("target_only" if target_modality(row["question"]) == "audio" else "joint_only")
                key = prefix + "listen_audio_else_joint"
                for field in ("answers", "generation", "first_step_logits"):
                    row[field][key] = row[field][src]
                row.setdefault("replayed_methods", {})[key] = src
        branches = row.get("branch_first_step", {})
        target = target_modality(row["question"])
        if "joint" in branches and target in branches and not config.get("evidence_instruction"):
            joint = branches["joint"]
            token = joint["text"].strip().lower()
            early = (target != "joint" and token in ("yes", "no")
                     and token == branches[target]["text"].strip().lower())
            key = "original_agree_then_mad"
            row["agreement_early_exit"] = early
            if early:
                row["answers"][key] = joint["text"]
                row["first_step_logits"][key] = joint["binary_logits"]
                row["generation"][key] = dict(first_token_id=joint["token_id"], first_token_logit=joint["token_logit"],
                                              token_count=1, binary_stop=True, eos=False)
            else:
                for field in ("answers", "first_step_logits", "generation"):
                    row[field][key] = row[field]["original_mad"]
    folder.mkdir(parents=True, exist_ok=True)
    reviews = read_json(ledger_path) if ledger_path.exists() else {}
    prior = {}
    for source in [cached_dev, cached_holdout]:
        cases = read_json(source / "semantic_review.json")
        judgments = read_json(source / "semantic_judgments.json")
        mentions = read_json(source / "target_mentions.json")
        for i, case in cases.items():
            prior[(case["question"], case["response"])] = (judgments[i], mentions.get(i))
    pending = {}
    for r in records:
        question = r["question"].removesuffix(" Answer yes or no.")
        r["semantic"] = {}
        for method, answer in r["answers"].items():
            result = direct_polarity(answer)
            if result is None:
                pair = (question, answer)
                code = hashlib.sha256(json.dumps(pair, ensure_ascii=False).encode()).hexdigest()[:16]
                decision = prior.get(pair, reviews.get(code))
                if decision is None:
                    pending[code] = dict(question=question, response=answer)
                    continue
                result, mention = decision
                if result not in ("yes", "no", "unclear") or (result == "unclear") != isinstance(mention, bool):
                    raise ValueError(f"Invalid semantic decision: {code}")
                if result == "unclear" and not mention:
                    result = "no"
            r["semantic"][method] = result
    save(folder / "pending.json", dict(sorted(pending.items())))
    if pending:
        print(json.dumps(pending, ensure_ascii=False, indent=1))
        return
    metrics = {}
    methods = list(records[0]["answers"])
    for method in methods:
        tally = Counter()
        for r in records:
            if set(r["answers"]) != set(methods):
                raise ValueError("Incomplete method coverage")
            if not reference_only:
                if set(r["first_step_logits"][method]) != {"Yes", "No"}:
                    raise ValueError("Missing first-step logits")
                gen = r["generation"][method]
                if gen.get("binary_stop") and (not config.get("stop_on_binary") or r["answers"][method].strip().lower() not in {"yes", "no"}):
                    raise ValueError("Invalid binary stopping state")
                if not (1 <= gen["token_count"] <= config["max_new_tokens"]) or (
                    not gen["eos"] and not gen.get("binary_stop") and gen["token_count"] != config["max_new_tokens"]
                ):
                    raise ValueError("Invalid generation length")
            gold = r["ground_truth"].lower()
            right = r["semantic"][method] == gold
            base = r["semantic"]["original_mad"] == gold
            tally.update(dict(correct=int(right), total=1, gain=int(right and not base),
                              loss=int(base and not right), unclear=int(r["semantic"][method] == "unclear")))
        metrics[method] = dict(tally)
    save(folder / "semantic_scores.json", metrics)
    save(folder / "semantic_predictions.json", records)
    save(folder / "stage.json", dict(split=split, reference_only=reference_only, profile=profile,
                                        stop_on_binary=config.get("stop_on_binary", False)))
    print(json.dumps(metrics))


def candidate_summary(root):
    titles = {"original_mad": "原始 MAD", "original_entropy_mad": "熵调节 γ",
              "original_conditional_mad": "移除目标模态", "cosine_mad": "投影后余弦匹配",
              "text_router_mad": "仅用问题询问模态", "original_shapley_mad": "两种边际贡献平均",
              "original_joint_continuation": "MAD 首 token 决策、联合分支续写",
              "channel_joint_only": "联合单分支＋视听分工指令",
              "original_listen_audio_else_joint": "听觉题仅音频，其余用联合输入",
              "grounded_listen_audio_else_joint": "听觉题仅音频，其余联合＋直接证据指令",
              "grounded_joint_only": "联合单分支＋直接证据指令", "grounded_target_only": "目标单分支＋直接证据指令",
              "grounded_joint_target_sum": "联合与目标相加＋直接证据指令",
              "original_agree_then_mad": "联合与目标一致即停，否则沿用 MAD（缓存回放）",
              "original_equal_media_budget": "联合单分支，视听 token 数等长",
              "original_joint_audio_sum": "联合与音频固定相加", "original_joint_video_sum": "联合与视频固定相加",
              "original_media_base": "三媒体分支投票（γ=0）",
              "original_audio_only": "固定仅音频（缓存回放）",
              "original_joint_only": "仅联合分支（相同提示）", "original_target_only": "仅题面指定模态",
              "original_joint_target_sum": "联合与目标模态相加", "original_joint_minus_distractor": "联合减去干扰模态（2:1）",
              "original_target_prior": "目标模态减去文本先验（2:1）", "original_joint_prior": "联合减去文本先验（2:1）", "original_unimodal_sum": "音频与视觉单支相加",
              "original_simplified": "统一 question-only 参照（Simplified Variant）",
              "original_interaction_only": "仅联合交互项",
              "original_arithmetic_reference": "单模态概率算术平均参照",
              "original_strongest_reference": "最强单模态参照",
              "original_dual_reference": "问题与单模态双参照",
              "original_js_disagreement": "按音视频 JS 散度调节 γ"}
    scores = {}
    links = []
    stop_modes = set()
    listening_cues = {}
    group_results = {}
    group_methods = ("original_mad", "original_listen_audio_else_joint", "grounded_target_only",
                     "original_joint_target_sum", "original_joint_audio_sum")
    examples = {}
    reference_note = ""
    for path in sorted(root.glob("*/stage.json")):
        meta = read_json(path)
        if meta["reference_only"]:
            continue
        folder = path.parent
        stop_modes.add(meta.get("stop_on_binary", False))
        records = read_json(folder / "semantic_predictions.json")
        if meta["split"] == "cmm" and all("archived_reference_answer" in row for row in records):
            matches = sum(row["reference_replay_match"] for row in records)
            old_correct = sum(row["archived_reference_answer"].strip().lower() == row["ground_truth"].lower() for row in records)
            new_correct = sum(row["semantic"]["original_mad"] == row["ground_truth"].lower() for row in records)
            reference_note = (f"<p>CMM 历史 MAD 缓存答对 {old_correct}/{len(records)}，同期共享前向的 MAD 答对 "
                              f"{new_correct}/{len(records)}，二者在 {matches}/{len(records)} 题输出一致。"
                              "表中各候选复用同一组经核对的 MAD 回答。历史回答见逐题文件的 archived_reference_answer 字段。</p>")
        for record in records:
            if "original_listen_audio_else_joint" in record["semantic"]:
                question = record["question"]
                listening_cues[(meta["split"], record["video_id"], question)] = (
                    ("in the audio" in question.casefold()) == (target_modality(question) == "audio"))
            for method in group_methods:
                if method in record["semantic"]:
                    benchmark = "CMM" if meta["split"] == "cmm" else "AVHBench"
                    key = (benchmark, record["task"], method)
                    group_results.setdefault(key, {})[(record["video_id"], record["question"])] = (
                        record["semantic"][method] == record["ground_truth"].lower())
            baseline = record["semantic"]["original_mad"]
            for method, answer in record["semantic"].items():
                if answer != baseline:
                    identity = (method, meta["split"], record["video_id"], record["question"])
                    examples[identity] = [titles.get(method, method), meta["split"], record["question"],
                                          record["ground_truth"], record["answers"]["original_mad"],
                                          record["answers"][method]]
        rel = escape(folder.name)
        links.append(f'<li>{rel} · <a href="{rel}/semantic_predictions.json">完整回答与语义判定</a>'
                     f' · <a href="{rel}/semantic_scores.json">计数</a></li>')
        for method, result in read_json(folder / "semantic_scores.json").items():
            slot = scores.setdefault(method, {})
            if meta["split"] in slot and slot[meta["split"]] != result:
                raise ValueError("Inconsistent repeated evaluation")
            slot[meta["split"]] = result
    if len(stop_modes) > 1:
        raise ValueError("Mismatched stop rules across stages")
    stop_description = "输出恰为独立 Yes/No（忽略首尾空白和大小写）即早停，其他回答保留到 EOS 或上限。" if True in stop_modes else ""
    rows = []
    aggregate = {}
    for method, splits in sorted(scores.items(), key=lambda x: x[0] != "original_mad"):
        totals = {}
        if all(part in splits for part in ("dev", "holdout")):
            totals = dict(Counter(splits["dev"]) + Counter(splits["holdout"]))
        aggregate[method] = dict(splits=splits, avh400=totals or None)
        def accuracy(group):
            return f'{group["correct"]}/{group["total"]} ({group["correct"]/group["total"]:.2%})' if group else "—"
        rows.append([titles.get(method, method), accuracy(totals), accuracy(splits.get("dev")),
                     accuracy(splits.get("holdout")), accuracy(splits.get("cmm"))])
    simple_methods = {"original_" + name for name in ("agree_then_mad", "equal_media_budget", "joint_audio_sum", "joint_video_sum", "audio_only", "media_base", "simplified", "listen_audio_else_joint", "joint_only", "target_only",
                      "joint_target_sum", "joint_minus_distractor", "target_prior", "joint_prior", "unimodal_sum")}
    simple_methods.add("channel_joint_only")
    ref = aggregate["original_mad"]
    paired_rows = []
    for method, result in aggregate.items():
        if method == "original_mad":
            continue
        pooled, cmm = result["avh400"], result["splits"].get("cmm")
        status = "开发集未晋级" if result["splits"]["dev"]["correct"] < ref["splits"]["dev"]["correct"] - 5 else "待补验证集"
        margin_avh, margin_cmm = (4, 2) if method in simple_methods or method.startswith("grounded_") else (0, 0)
        if pooled:
            status = "待测 CMM" if pooled["correct"] >= ref["avh400"]["correct"] - margin_avh else "400 题未晋级"
        if cmm:
            status = "通过" if cmm["correct"] >= ref["splits"]["cmm"]["correct"] - margin_cmm and pooled["correct"] >= ref["avh400"]["correct"] - margin_avh else "未通过"
        paired_rows.append([titles.get(method, method), status,
                            f"{pooled.get('gain', 0)} / {pooled.get('loss', 0)}" if pooled else "—",
                            f"{cmm['gain']} / {cmm['loss']}" if cmm else "—"])
    formula_prefixes = ("media_base", "simplified", "interaction_only", "arithmetic_reference", "js_disagreement",
                        "strongest_reference", "dual_reference")
    formula_methods = [f"original_{name}" for name in formula_prefixes if f"original_{name}" in aggregate]
    formula_section = ""
    if formula_methods:
        formula_names = {titles[key] for key in ["original_mad", *formula_methods]}
        formula_section = ('<h2 id="formula">融合公式对照</h2>'
                           '<p>三媒体分支投票仅用 2L_av + L_a + L_v。Simplified Variant 使用原始权重及 (1 + γ)ΣwL − γL_0。除三媒体投票外本组 γ=2.5。开发集与验证集各 200 题，CMM 为 240 题。</p>'
                           + table(["方法", "AVHBench 合计", "开发集", "验证集", "CMM"],
                                   [row for row in rows if row[0] in formula_names])
                           + '<h2>全部候选</h2>')
    simple_names = {titles[k] for k in aggregate if k in simple_methods or k.startswith("grounded_") or k == "original_mad"}
    simple_section = ""
    if len(simple_names) > 1:
        simple_section = ('<h2 id="simple">简化方法</h2>'
                          '<p>目标模态由问题中的听觉或视觉用词确定。单分支规则直接选择本题输入，无额外模型路由。'
                          '等长单分支用平均池化将较长的投影后模态序列压到较短序列的长度，再由模型联合回答。'
                          '联合与目标相加使用 L_av + L_target。2:1 对比使用 2L_primary − L_reference。'
                          '固定仅音频和仅联合的完整计数可从三批已保存的全词表贪心输出复核，遇到独立 Yes/No 时即为完整回答。'
                          '直接证据指令为“Answer Yes only if you can directly see or hear the evidence asked about. Otherwise answer No.”</p>'
                          + table(["方法", "AVHBench 合计", "开发集", "验证集", "CMM"],
                                  [row for row in rows if row[0] in simple_names]))
    fixed_branch_counts = {
        "joint_only": 1, "equal_media_budget": 1, "audio_only": 1, "target_only": 1, "listen_audio_else_joint": 1,
        "joint_target_sum": 2, "joint_minus_distractor": 2, "joint_prior": 2, "target_prior": 2,
        "joint_audio_sum": 2, "joint_video_sum": 2, "unimodal_sum": 2, "media_base": 3,
    }
    passed = []
    for method, result in aggregate.items():
        name = method.partition("_")[2]
        count = fixed_branch_counts.get(name)
        pooled, cmm = result["avh400"], result["splits"].get("cmm")
        if count and pooled and cmm and pooled["correct"] >= ref["avh400"]["correct"] - 4 and cmm["correct"] >= ref["splits"]["cmm"]["correct"] - 2:
            passed.append((count, -pooled["correct"], -cmm["correct"], titles[method]))
    if passed:
        cue_note = ""
        if listening_cues and all(listening_cues.values()):
            cue_note = (f'<p>听觉题仅音频这条规则由开发集提出。在已核对的 {len(listening_cues)} 道题上，'
                        '只检查题面是否包含“in the audio”就能重现该方法的每一次分支选择。'
                        '这项等价性仅在这些题型上核对过。</p>')
        simple_section = ('<h2>两项评测均达标的固定分支简化</h2>'
                          + table(["方法", "每题解码分支数", "AVHBench 400", "CMM 240"],
                                  [[title, count, f"{-avh}/400", f"{-cmm}/240"]
                                   for count, avh, cmm, title in sorted(passed)])
                          + '<p>原始 MAD 使用四个答题分支并额外预测模态权重。分支数指每道题参与解码的模型输入数。'
                            '这些题均含明确的听觉或视觉措辞。只用目标模态的规则遇到双模态或未指定模态的问题会保留联合输入，该回退未在此样本上验证。</p>'
                          + cue_note + simple_section)
    group_rows = []
    for bench, task in sorted({(bench, task) for bench, task, _ in group_results}):
        row = [bench, task]
        for method in group_methods:
            decisions = group_results.get((bench, task, method), {})
            complete = aggregate.get(method, {}).get("avh400") if bench == "AVHBench" else aggregate.get(method, {}).get("splits", {}).get("cmm")
            row.append(f"{sum(decisions.values())}/{len(decisions)}" if decisions and complete else "—")
        group_rows.append(row)
    if group_rows and simple_section:
        simple_section += ("<details><summary>按题型查看主要方法</summary>"
                           + table(["数据集", "题型", *[titles[k] for k in group_methods]], group_rows)
                           + "</details>")
    baseline_note = ""
    baseline_path = root / "native_baseline_comparison.json"
    if baseline_path.exists():
        baseline = read_json(baseline_path)
        baseline_note = (f'<p>原始模型 baseline（原生答题提示）完整语义评分为 AVHBench {baseline["avh_correct"]}/400，'
                         f'CMM {baseline["cmm_correct"]}/240。<a href="native_baseline_comparison.json">缓存与非二元回答复核</a></p>')
    save(root / "summary.json", aggregate)
    (root / "results.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>MAD 候选方法语义评测</title>'
        '<style>body{max-width:66em;margin:3em auto;padding:0 1em;font:16px/1.6 system-ui}'
        'td,th{border-bottom:1px solid #ccc;text-align:left;padding:.4em .8em}table{border-collapse:collapse}</style>'
        '<h1>MAD 候选方法语义评测</h1><p>VideoLLaMA2.1-7B-AV，贪心生成，上限 64 token。'
        + stop_description
        + '直接 Yes/No 自动识别，其他回答按题目与完整回答盲判。语义不明确且未提到目标时补判 No。'
        '其余未决计为未答对。所有晋级判断只使用语义答对数。首步 logits 随原始输出保存。</p>'
        + baseline_note + simple_section + formula_section
        + table(["方法", "AVHBench 合计", "开发集", "验证集", "CMM"], rows)
        + '<p>开发集落后 MAD 至多 5 题即可补跑验证集，通过 400 题门槛后测试 CMM。CMM 三个子类各 80 题。'
        '较早的融合候选要求两个 benchmark 均达到 MAD。此次简化实验允许低 1 个百分点，即 AVHBench 至少 307/400、CMM 至少 190/240。</p>'
        + '<p>熵调节使用 γ = 2.5 × (1 − H(w)/ln 3)。移除目标模态使用联合与仅保留另一模态的 logits 差。'
        '余弦法比较投影后媒体向量与问题正文，softmax 后按交集分配权重。两种边际贡献平均法对空输入和另一模态两个参考等权。'
        '仅用问题询问模态使用正文预测 audio/video/both。联合续写仅在首 token 使用 MAD，其后用联合分支贪心生成，保留完整回答。</p>'
        + '<p>三种公式沿用原始模态权重及基础 logits。仅联合交互项用 L_av − L_a − L_v + L_0 替换原联合对比；'
        '算术平均参照使用 2 log[p_av / ((p_a + p_v)/2)]；'
        'JS 方法每一步将 γ 乘以完整词表的 JS(p_a, p_v)/ln 2。</p>'
        + '<p>最强单模态参照将算术平均改为每个 token 的最大单模态概率。双参照的联合对比为 '
        'log(p_av/p_0) + log[p_av / ((p_a + p_v)/2)]。</p>'
        + reference_note
        + table(["方法", "筛选进度", "AVH 400 纠正 / 改错", "CMM 240 纠正 / 改错"], paired_rows)
        + '<p>AVHBench 缓存按实际首 token 回放早停。联合续写与原始 MAD 的首步相同，验证集所有样本均于首步停止。'
        'CMM 的 240 条原始 MAD 回答也都在首步停止。二分类首步 logits 仅归档。</p>'
        + '<details><summary>展开逐题语义分歧</summary>'
        + table(["方法", "数据集", "问题", "标签", "MAD 回答", "候选回答"], list(examples.values())) + '</details>'
        + '<h2>逐题数据</h2><ul>' + ''.join(links) + '</ul></html>', encoding="utf-8")
    print(json.dumps(aggregate, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("screen", "fit-head", "report", "fusion-report",
                                         "semantic-review", "semantic-report", "candidate-stage", "candidate-summary"))
    parser.add_argument("--root", type=Path, default=Path("runs/routing_iteration"))
    parser.add_argument("--fusion-config", type=Path, default=Path(__file__).with_name("mad_fusion.yaml"))
    parser.add_argument("--fusion-profile")
    parser.add_argument("--first-step-profile", help="Include the first-step run from the first_step subdirectory")
    parser.add_argument("--split", choices=("dev", "both"), default="dev")
    parser.add_argument("--original-mad-dev-run", type=Path,
                        help="Reuse original MAD dev predictions and add the original_mad_holdout run")
    parser.add_argument("--include-full-branch", action="store_true",
                        help="Also reuse Full-Branch on dev and include the full_branch_holdout run")
    parser.add_argument("--stage", choices=("dev", "holdout", "cmm"))
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--reuse-full", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.phase == "candidate-summary":
        candidate_summary(root)
    elif args.phase == "candidate-stage":
        candidate_stage(root, args.stage, args.fusion_config, args.fusion_profile, args.ledger, args.reference_only, args.reuse_full)
    elif args.phase == "fusion-report":
        fusion_report(root, read_fusion_config(args.fusion_config, args.fusion_profile))
    elif args.phase in {"semantic-review", "semantic-report"}:
        config = read_fusion_config(args.fusion_config, args.fusion_profile)
        split_records = {"dev": fusion_records(root / "dev", SUBSET, config)}
        if args.split == "both":
            split_records["holdout"] = fusion_records(root / "holdout", HOLDOUT, config)
        if args.include_full_branch and not args.original_mad_dev_run:
            raise ValueError("Including Full-Branch requires --original-mad-dev-run")
        if args.original_mad_dev_run:
            if args.split != "both" or not config.get("include_baseline"):
                raise ValueError("Adding original MAD requires both splits and the baseline comparison")
            additional = {"original_mad": ("original_mad_64", "original_mad_holdout")}
            if args.include_full_branch:
                additional["original_full_branch"] = ("full_branch_64", "full_branch_holdout")
            attach_original_fusions(split_records["dev"],
                                    read_json(args.original_mad_dev_run / "dev" / "predictions.json"), additional)
            for key, (profile, folder) in additional.items():
                mad_config = read_fusion_config(args.fusion_config, profile)
                if any(mad_config[field] != config[field] for field in ("gamma", "max_new_tokens")):
                    raise ValueError(f"{profile} must use the same generation limit and gamma")
                attach_original_fusions(split_records["holdout"],
                                        fusion_records(root / folder, HOLDOUT, mad_config), (key,))
        records = [row for group in split_records.values() for row in group]
        cases = semantic_cases(records)
        if args.phase == "semantic-review":
            save(root / "semantic_review.json", cases)
            print(f"{len(cases)} distinct responses to review")
        else:
            probe = None
            if args.first_step_profile:
                probe_config = read_fusion_config(args.fusion_config, args.first_step_profile)
                expected = dict(config, max_new_tokens=1, first_step_binary_scores=True)
                if probe_config != expected:
                    raise ValueError("The first-step run must use the same weights, fusions, and gamma")
                probe = fusion_records(root / "first_step", SUBSET, probe_config)
            semantic_report(root, config, records, cases, probe, split_records if args.split == "both" else None)
    else:
        {"screen": screen, "fit-head": fit_head, "report": report}[args.phase](root)
