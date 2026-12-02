"""Measure four independent CMM pipelines on paired inputs with synchronized timing."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from run_small_eval import EXPERIMENTS, GAMMA, MODEL, UPSTREAM, read_fusion_config, read_json


def prepare(directory, config):
    source = Path(config["source"])
    samples = read_json(source / "all_data_final_reorg.json")
    rng = random.Random(config["seed"])
    selected = []
    for group, counts in config["strata"].items():
        for label, number in zip(("yes", "no"), counts, strict=True):
            pool = [s for s in samples if s["sub_category"] == group and s["answer"].lower() == label]
            selected.extend(rng.sample(pool, number))
    rng.shuffle(selected)
    assert len(selected) == len({(s["video_path"], s["question"]) for s in selected}) == 100
    (directory / "samples.json").write_text(json.dumps(selected, indent=2) + "\n")


def worker(directory, config, rank):
    sys.path.insert(0, str(UPSTREAM))
    import torch
    from accelerate.utils import set_seed
    import videollama2
    from videollama2 import mm_utils
    import eval_batch_cmm as base
    import eval_batch_cmm_mad as mad
    import attention_overlap as fusion

    set_seed(config["seed"])
    source = Path(config["source"])
    load_audio = mm_utils.load_audio_from_video
    mm_utils.load_audio_from_video = lambda video, sr=16000: load_audio(str(Path(video).with_suffix(".wav")), sr=sr)
    device = torch.device("cuda:0")
    accelerator = SimpleNamespace(device=device, is_main_process=True)
    model, processor, tokenizer = videollama2.model_init(
        model_path=str(MODEL), device_map=device, use_flash_attn=True, torch_dtype=torch.bfloat16)
    model.eval()
    mad.args = SimpleNamespace(gamma=GAMMA)
    decoders = {"baseline": base.mm_infer, "mad": mad.mm_contrast_decode}
    for method, profile in config["profiles"].items():
        if profile is not None:
            spec = read_fusion_config(EXPERIMENTS / "mad_fusion.yaml", profile)
            assert len(spec["fusions"]) == 1
            os.environ["MAD_FUSION_COMPARISON"] = json.dumps(spec)
            fusion.install("cmm", directory)
            decoders[method] = videollama2.mm_contrast_decode

    methods = list(config["profiles"])
    samples = read_json(directory / "samples.json")
    argmax = torch.argmax
    fused_argmax = fusion.fused_argmax

    def measure(sample, method):
        evaluator, attr = (base, "mm_infer") if method == "baseline" else (mad, "mm_contrast_decode")
        clocks = {}
        generated = 0
        first_id = None

        def mark(token):
            nonlocal generated, first_id
            generated += 1
            if generated == 1:
                torch.cuda.synchronize()
                clocks["first"] = perf_counter()
                first_id = int(token)

        def native_argmax(values, *args, **kwargs):
            token = argmax(values, *args, **kwargs)
            if values.shape[-1:] == (model.config.vocab_size,) and token.numel() == 1:
                mark(token)
            return token

        def timed_fused(*args, **kwargs):
            token = fused_argmax(*args, **kwargs)
            mark(token)
            return token

        def timed_decode(*args, **kwargs):
            torch.cuda.synchronize()
            clocks["ready"] = perf_counter()
            return decoders[method](*args, **kwargs)

        with ExitStack() as hooks:
            hooks.enter_context(patch.object(evaluator, attr, timed_decode))
            if method in ("baseline", "mad"):
                hooks.enter_context(patch.object(torch, "argmax", native_argmax))
            else:
                hooks.enter_context(patch.object(fusion, "fused_argmax", timed_fused))
            torch.cuda.synchronize()
            start = perf_counter()
            result = evaluator.run_inference(model, processor, tokenizer, sample, "av", accelerator)
            torch.cuda.synchronize()
            end = perf_counter()
        answer = result["pred"]
        if answer.startswith("ERROR:") or not (start <= clocks.get("ready", 0) <= clocks.get("first", 0) <= end):
            raise RuntimeError(f"Timing failed for {method}: {answer[:100]}")
        if method not in ("baseline", "mad"):
            packed = json.loads(answer)
            assert packed["generation"][method]["token_count"] == generated
            assert packed["generation"][method]["first_token_id"] == first_id
            answer = packed["answers"][method]
        return dict(method=method, answer=answer, first_token_id=first_id, generated_steps=generated,
                    end_to_end_s=end-start, media_preprocessing_s=clocks["ready"]-start,
                    post_preprocessing_to_first_s=clocks["first"]-clocks["ready"])

    workers = config["workers"]
    indices = list(range(rank, len(samples), workers))
    with (directory / f"timings_{rank}.jsonl").open("x", buffering=1) as output:
        for position, idx in enumerate([indices[0], *indices]):
            sample = dict(samples[idx], full_video_path=str(source / samples[idx]["video_path"]))
            offset = (idx // workers + rank) % len(methods)
            order = methods[offset:] + methods[:offset]
            for slot, method in enumerate(order):
                result = measure(sample, method)
                if position:
                    result.update(index=idx, gpu=os.environ["CUDA_VISIBLE_DEVICES"], slot=slot,
                                  video_path=sample["video_path"], question=sample["question"])
                    print(json.dumps(result), file=output)
            if position % 5 == 0:
                print(f"GPU {rank}: {position}/{len(indices)}", flush=True)


def report(directory, config):
    import numpy as np
    from avh_routing_results import table
    from html import escape

    methods = list(config["profiles"])
    names = dict(zip(methods, ("原始 baseline", "原始 MAD", "单分支：听觉题仅音频，其余 AV", "双分支：联合与目标等权相加"), strict=True))
    fields = ("end_to_end_s", "post_preprocessing_to_first_s", "media_preprocessing_s")
    samples = read_json(directory / "samples.json")
    records = {}
    for rank in range(config["workers"]):
        for line in (directory / f"timings_{rank}.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = row["index"], row["method"]
            assert key not in records and row["gpu"] == str(rank) and row["index"] % config["workers"] == rank
            assert samples[row["index"]]["video_path"] == row["video_path"] and samples[row["index"]]["question"] == row["question"]
            assert all(np.isfinite(row[field]) and row[field] > 0 for field in fields)
            assert row[fields[1]] + row[fields[2]] <= row[fields[0]] + 1e-8
            records[key] = row
    assert len(records) == len(samples) * len(methods) == 400
    assert all({records[i,m]["slot"] for m in methods} == {0,1,2,3} for i in range(len(samples)))
    summary = {}
    rows = []
    details = []
    for m in methods:
        group = [records[i, m] for i in range(len(samples))]
        values = {f: np.array([x[f] for x in group]) for f in fields}
        stats = {f: {"mean": float(v.mean()), "p50": float(np.median(v)), "p95": float(np.percentile(v,95))} for f,v in values.items()}
        ref = directory.parent / '2026-12-02_cmm_large_simplifications' / 'official' / (m + '.jsonl')
        refs = [json.loads(line) for line in ref.read_text().splitlines()]
        by_id = {(x['video_path'],x['question']): x['pred'] for x in refs}
        stats['text_matches_prior'] = sum(x['answer']==by_id[x['video_path'],x['question']] for x in group)
        stats['generated_steps_mean'] = float(np.mean([x['generated_steps'] for x in group]))
        summary[m] = stats
        details.append([names[m], *[f"{stats[f]['p50']:.3f} / {stats[f]['p95']:.3f}" for f in fields[:2]],f"{stats['generated_steps_mean']:.2f}",f"{stats['text_matches_prior']}/100"])
    for m in methods:
        stats = summary[m]
        rows.append([names[m], *[f"{stats[f]['mean']:.3f}" for f in fields], *[f"{summary['mad'][f]['mean']/stats[f]['mean']:.2f}×" for f in fields[:2]]])
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    description = ('从既定 CMM 600 题按子类与标签分层抽取 100 题，三个子类分别有 34、33、33 题，Yes/No 各 50 题。'
                   '四张 H100 80GB 并行，每卡处理 25 题，每题的四种方法在同一张卡独立运行，按轮换顺序执行。'
                   '各卡在正式计时前用本卡首题预热四种方法。batch size 为 1，使用 BF16 和 Flash Attention。')
    definitions = ('端到端从媒体预处理开始，到完整回答返回；首 token 一列从媒体预处理结束，到首次贪心选出答案 token，经 CUDA 同步。'
                   '模型加载与预热不计时。四种方法沿用 CMM 600 题评测时各自的提示与停止规则，原始模型按原生入口解码，'
                   '两种简化最多 64 token，遇独立 Yes/No 早停。当前简化方法沿用 MAD 输入流水线，调用联合、视频、音频三次预处理。')
    per_gpu = ' · '.join(f'<a href="timings_{i}.jsonl">GPU {i} 逐题计时</a>' for i in range(config['workers']))
    html = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CMM 100 题速度对照</title>'
            '<style>body{max-width:78rem;margin:2.5rem auto;padding:0 1rem;color:#17383e;font:17px/1.65 system-ui}th,td{text-align:left;padding:9px 16px;border-bottom:1px solid #b5cbc7}table{border-collapse:collapse}h1,h2{color:#005f60}</style>'
            '<h1>CMM 100 题：四种方法的独立耗时</h1><p>'+escape(description)+'</p><h2>平均延迟（秒/题）</h2>'
            +table(['方法','端到端','预处理后至首 token','媒体预处理','端到端相对 MAD 加速','首 token 相对 MAD 加速'], rows)
            +'<p>'+escape(definitions)+'</p><h2>延迟分布及输出核对</h2>'
            +table(['方法','端到端 P50 / P95（秒）','预处理后首 token P50 / P95（秒）','平均选取 token 数（含 EOS）','与原评测输出完全一致'],details)
            +'<p><a href="samples.json">样本清单</a> · <a href="config.yaml">配置</a> · <a href="summary.json">汇总</a> · '+per_gpu+'</p></html>')
    (directory/'results.html').write_text(html)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--worker", type=int)
    phase.add_argument("--report", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load((args.directory / "config.yaml").read_text())
    if args.report:
        report(args.directory, cfg)
    elif args.worker is None:
        prepare(args.directory, cfg)
    else:
        worker(args.directory.resolve(), cfg, args.worker)
