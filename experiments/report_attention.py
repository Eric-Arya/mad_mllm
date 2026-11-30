"""Verify paired predictions, modality weights, and timings for the two overlap variants."""
import argparse
import json
import math
import re
import statistics
import sys
from html import escape
from pathlib import Path

from run_small_eval import SUBSET, UPSTREAM, read_json, score_run

sys.path.insert(0, str(UPSTREAM))
from score import extract_answer, normalize_answer


def read_weights(directory, dataset, rows, reduction):
    weights = [None] * len(rows)
    paths = sorted(directory.glob(f"{dataset}_weights_rank*.jsonl"))
    if not paths:
        raise ValueError(f"Missing attention records in {directory}")
    for rank, path in enumerate(paths):
        for i, line in enumerate(path.read_text().splitlines()):
            idx = i * len(paths) + rank
            w = json.loads(line)
            row = rows[idx]
            assert w["question"] == row.get("text", row.get("question"))
            v, a = w["mass_v"], w["mass_a"]
            if reduction == "mean":
                v /= w["vision_tokens"]
                a /= w["audio_tokens"]
            av, aa = v / (v+a), a / (v+a)
            m = min(av, aa)
            for field, value in zip(("a_v","a_a","w_v","w_a","w_av"), (av, aa, av-m, aa-m, 2*m)):
                assert math.isclose(w[field], value, abs_tol=1e-6)
            weights[idx] = w
    assert all(weights)
    return weights


def table(headers, rows):
    def cells(values, tag):
        return "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)
    return "<table><thead><tr>" + cells(headers, "th") + "</tr></thead><tbody>" + "".join(
        "<tr>" + cells(row, "td") + "</tr>" for row in rows
    ) + "</tbody></table>"


def report(directory, reference):
    sections = []
    names = ["Baseline", "原始 MAD", "总和交集", "均值交集"]
    for dataset, title, annotation, group_key in (
        ("avh","AVHBench",SUBSET/"AVHBench/QA.json","task"),
        ("cmm","CMM",SUBSET/"CMM/all_data_final_reorg.json","sub_category"),
    ):
        rows = read_json(annotation)
        paired = [{"group":r[group_key], "question":r.get("text",r.get("question")),
                   "id":r.get("video_id",r.get("video_path")), "label":r.get("label",r.get("answer")).lower()} for r in rows]
        timing = []
        for name, method, where in zip(names, ("baseline","mad","mad","mad"),
                                       (reference,directory/"prompt_control",directory,directory/"mean")):
            scores, raw, _ = score_run(dataset,method,where,SUBSET)
            data = read_json(raw) if dataset == "avh" else [json.loads(l) for l in raw.read_text().splitlines()]
            suffix = " Answer only 'Yes' or 'No'." if method == "baseline" else " Answer yes or no."
            pred = {(r.get("video_id",r.get("video_path")),
                     r["question"].removesuffix(suffix) if dataset=="avh" else r["question"]):
                    r.get("prediction",r.get("pred")) for r in data}
            if name in names[2:]:
                weights = read_weights(where,dataset,rows,"sum" if name == names[2] else "mean")
            for i, row in enumerate(paired):
                answer = pred[row["id"],row["question"]]
                row[name] = {"prediction":answer,"correct":normalize_answer(extract_answer(answer)) == row["label"]}
                if name in names[2:]:
                    row[name]["weights"] = weights[i]
            correct = sum(row[name]["correct"] for row in paired)
            reported = scores["overall"]["accuracy"]
            if not math.isclose(correct/len(rows),reported):
                print("Official integer rounding", dataset,name,reported,correct/len(rows))
            log = (where/f"{dataset}_{method}.log").read_text()
            timing.append(re.search(r"Average inference time per sample: ([\d.]+)s",log)[1])
        group_rows,diagnostics=[],[]
        for group in ["总体",*dict.fromkeys(r["group"] for r in paired)]:
            group_data = [r for r in paired if group=="总体" or r["group"]==group]
            counts = [sum(r[n]["correct"] for r in group_data) for n in names]
            gained = sum(not r[names[2]]["correct"] and r[names[3]]["correct"] for r in group_data)
            lost = sum(r[names[2]]["correct"] and not r[names[3]]["correct"] for r in group_data)
            assert gained-lost == counts[3]-counts[2]
            group_rows.append([group,len(group_data),*[f"{c/len(group_data):.2%} ({c})" for c in counts],gained,lost])
            for name in names[2:]:
                weights = [r[name]["weights"] for r in group_data]
                diagnostics.append([group,name,*[f"{statistics.mean(w[k] for w in weights):.3f}" for k in ("a_v","w_v","w_a","w_av")]])
        artifact = directory/f"{dataset}_paired.jsonl"
        artifact.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in paired))
        sections.extend([f"<h2>{title}</h2>",table(["任务","题数",*names,"总和错→均值对","总和对→均值错"],group_rows),
                         table(["每题秒数",*names],[["含预处理",*timing]]),
                         table(["任务","方法","平均 aᵥ","平均 wᵥ","平均 wₐ","平均 wₐᵥ"],diagnostics),
                         f'<p><a href="{artifact.name}">逐题预测与权重</a></p>'])
        print(title,group_rows[0],timing,diagnostics[:2])
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>模态注意力交集实验</title>
<style>body{font:16px/1.6 system-ui;max-width:76rem;margin:2rem auto;padding:0 1rem;color:#23303c}table{border-collapse:collapse;margin:1rem 0}th,td{border-bottom:1px solid #d9e1e8;padding:.4rem .65rem;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef3f6}</style>
<main><h1>模态注意力交集实验</h1><p>VideoLLaMA2.1-7B-AV，γ = 2.5，固定小档 440 题。读取联合分支最后一层全部头，从原始问题 token 累加到视觉与音频 token 的因果自注意力。均值版将两项各除以本模态 token 数再归一化。两版均取 m = min(aᵥ, aₐ)，联合权重为 2m，两个单模态权重各减去 m。解码器执行四次分支预填充，原始 MAD 另有一次模态询问。读取所需注意力行仍有计算开销。</p>
<p>三组 MAD 各用两张 H100 进行数据并行。耗时为作者代码报告的单题平均推理时间，包含预处理，排除加载。不同作业的主机并发负载可能有差异。Baseline 复用此前结果。准确率使用官方答案解析，括号中是逐题计数。</p>"""
    (directory/"results.html").write_text(html+"".join(sections)+"</main></html>")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("reference",type=Path)
    args=parser.parse_args()
    report(args.directory.resolve(),args.reference.resolve())
