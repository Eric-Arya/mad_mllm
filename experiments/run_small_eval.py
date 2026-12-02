"""Run Chung's VideoLLaMA2 evaluation entry points on the MAD small subset."""

import argparse
from collections import Counter, defaultdict
from html import escape
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys


EXPERIMENTS = Path(__file__).resolve().parent
UPSTREAM = EXPERIMENTS.parent / "upstream" / "MAD" / "VideoLLaMA2"
SUBSET = Path("/workspace/xcy/dataset/MAD/small")
MODEL = Path("/workspace/models/VideoLLaMA2.1-7B-AV")
HUB_CACHE = Path("/workspace/models/.cache/huggingface/hub")
SEED = 42
GAMMA = 2.5
BATCH_SIZE = 1
NUM_WORKERS = 0

SCRIPTS = {
    ("avh", "baseline"): "eval_batch.py",
    ("avh", "mad"): "eval_batch_mad.py",
    ("cmm", "baseline"): "eval_batch_cmm.py",
    ("cmm", "mad"): "eval_batch_cmm_mad.py",
}


def target_modality(question):
    asks_video = bool(re.search(r"\b(see|seen|visible|visually|video)\b", question, re.I))
    asks_audio = bool(re.search(r"\b(hear|heard|audible|sound|audio)\b", question, re.I))
    if asks_audio and not asks_video:
        return "audio"
    if asks_video and not asks_audio:
        return "video"
    return "joint"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_fusion_config(path, profile=None):
    import yaml

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    profiles = config.pop("profiles", {})
    if profile:
        config.update(profiles[profile])
    gamma = float(config.get("gamma", GAMMA))
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be finite and nonnegative")
    for key, choices in (
        ("weight_sources", {"original", "attention", "cosine", "text_router"}),
        ("fusions", {"equal_media_budget", "joint_audio_sum", "joint_video_sum", "listen_audio_else_joint", "joint_only", "target_only", "joint_target_sum", "joint_minus_distractor", "target_prior", "joint_prior", "unimodal_sum", "media_base", "mad", "full_branch", "simplified", "entropy_mad", "conditional_mad", "shapley_mad", "joint_continuation",
                    "interaction_only", "arithmetic_reference", "strongest_reference", "dual_reference", "js_disagreement"}),
    ):
        values = config[key]
        if not isinstance(values, list) or not values or len(set(values)) != len(values) or not set(values) <= choices:
            raise ValueError(f"{key} must be a nonempty list of distinct values from {sorted(choices)}")
    if "equal_media_budget" in config["fusions"] and (config["fusions"] != ["equal_media_budget"] or config["weight_sources"] != ["original"]):
        raise ValueError("Equal-budget pooling requires its own joint-input prefill")
    if config.get("evidence_instruction") and ("methods" in config or config["weight_sources"] != ["original"]):
        raise ValueError("An evidence-instruction profile uses one fixed method group")
    if "methods" in config:
        methods = config["methods"]
        allowed = {f"{source}_{fusion}" for source in config["weight_sources"] for fusion in config["fusions"]}
        if not methods or not set(methods) <= allowed or len(set(methods)) != len(methods):
            raise ValueError("methods must be a distinct subset of the configured sources and fusions")
    reduction = config.get("attention_reduction", "sum")
    if reduction not in ("sum", "mean"):
        raise ValueError("attention_reduction must be sum or mean")
    token_cap = config.get("max_new_tokens", 1)
    if type(token_cap) is not int or token_cap < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if {"cosine", "attention"} <= set(config["weight_sources"]):
        raise ValueError("Use separate profiles for cosine and attention weights")
    query = config.get("attention_query", "question")
    if query not in ("question", "first_prediction"):
        raise ValueError("attention_query must be question or first_prediction")
    if query == "first_prediction" and ("attention" not in config["weight_sources"] or not config.get("first_step_only")):
        raise ValueError("first_prediction requires attention weights and first-step-only scoring")
    return dict(config, gamma=gamma, attention_reduction=reduction, max_new_tokens=token_cap)


def evaluate_worker(dataset, script_args):
    from accelerate.utils import set_seed

    set_seed(SEED)
    sys.path.insert(0, str(UPSTREAM))
    if dataset == "cmm":
        from videollama2 import mm_utils

        decode_audio = mm_utils.load_audio_from_video

        def load_paired_audio(video, sr=16000):
            # The CMM release provides the audio stream as a sidecar WAV.
            return decode_audio(str(Path(video).with_suffix(".wav")), sr=sr)

        mm_utils.load_audio_from_video = load_paired_audio

    if (os.environ.get("MAD_ATTENTION_OVERLAP") == "1" or os.environ.get("MAD_FUSION_COMPARISON")) and script_args[0].endswith("_mad.py"):
        from attention_overlap import install
        install(dataset, Path(script_args[script_args.index("--output-path") + 1]).parent)
    script = UPSTREAM / script_args[0]
    sys.argv = [str(script), *script_args[1:]]
    runpy.run_path(str(script), run_name="__main__")


def make_pilot(subset, directory):
    directory.mkdir(parents=True, exist_ok=True)
    avh = subset / "AVHBench"
    cmm = subset / "CMM"
    for name in ("videos", "audios"):
        link = directory / name
        if not link.is_symlink():
            link.symlink_to(avh / name, target_is_directory=True)
    for source, path, group_key, label_key in (
        (avh / "QA.json", directory / "QA.json", "task", "label"),
        (cmm / "all_data_final_reorg.json", directory / "CMM.json", "sub_category", "answer"),
    ):
        groups = defaultdict(list)
        for row in read_json(source):
            groups[row[group_key], row[label_key].lower()].append(row)
        rows = [row for group in groups.values() for row in group[:2]]
        path.write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")


def launch(args):
    if args.fusion_profile and not args.fusion_config:
        raise ValueError("--fusion-profile requires --fusion-config")
    comparison = read_fusion_config(args.fusion_config, args.fusion_profile) if args.fusion_config else None
    if comparison and (args.method != "mad" or args.benchmark or args.attention_overlap):
        raise ValueError("--fusion-config requires MAD without a benchmark or separate attention override")
    gamma = comparison["gamma"] if comparison else GAMMA
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    avh = args.subset / "AVHBench"
    cmm = args.subset / "CMM"
    if args.benchmark:
        pilot = directory / "pilot"
        make_pilot(args.subset, pilot)
        dataset_path = pilot if args.dataset == "avh" else pilot / "CMM.json"
        key = f"{args.dataset}_{args.method}_b{args.batch_size}_w{args.num_workers}"
    else:
        dataset_path = avh if args.dataset == "avh" else cmm / "all_data_final_reorg.json"
        key = f"{args.dataset}_{args.method}"

    gpus = args.gpus.split(",")
    if len(gpus) > 1:
        command = [
            sys.executable, "-m", "accelerate.commands.launch", "--multi_gpu",
            "--num_processes", str(len(gpus)), "--num_machines", "1",
            "--main_process_port", str(args.port), "--mixed_precision", "no",
            "--num_cpu_threads_per_process", "2",
        ]
    else:
        command = [sys.executable]
    command.extend([
        str(Path(__file__).resolve()), "worker", args.dataset, SCRIPTS[args.dataset, args.method],
        "--model-path", str(args.model), "--modal-type", "av", "--dataset-path", str(dataset_path),
        "--output-path", str(directory / f"{key}.json"),
        "--batch-size", str(args.batch_size), "--num-workers", str(args.num_workers),
    ])
    if args.dataset == "cmm":
        command.extend([
            "--video-base-dir", str(cmm), "--category", "over-reliance_unimodal_priors",
        ])
    if args.method == "mad":
        command.extend(["--gamma", str(gamma)])

    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": args.gpus,
        "HF_HUB_CACHE": str(HUB_CACHE),
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}",
    })
    if args.attention_overlap:
        if args.method != "mad" or len(gpus) > 4:
            raise ValueError("Attention overlap requires MAD and at most four GPUs")
        if env.get("MAD_HEAD_RULE"):
            env["MAD_HEAD_RULE"] = str(Path(env["MAD_HEAD_RULE"]).resolve(strict=True))
        env["MAD_ATTENTION_OVERLAP"] = "1"
        env["MAD_ATTENTION_REDUCTION"] = args.attention_reduction
    if comparison:
        env["MAD_FUSION_COMPARISON"] = json.dumps(comparison)
        env["MAD_ROUTING_VARIANT"] = "overlap"
    with (directory / f"{key}.log").open("w", encoding="utf-8") as log:
        print(json.dumps(command), file=log, flush=True)
        print(f"CUDA_VISIBLE_DEVICES={args.gpus}", file=log, flush=True)
        if comparison:
            print(f"MAD_FUSION_COMPARISON={env['MAD_FUSION_COMPARISON']}", file=log, flush=True)
        subprocess.run(command, env=env, cwd=UPSTREAM, stdout=log, stderr=subprocess.STDOUT, check=True)


def score_run(dataset, method, directory, subset, gamma=GAMMA):
    key = f"{dataset}_{method}"
    suffix = f"_av_{gamma}" if method == "mad" else "_av"
    predictions = directory / f"{key}{suffix}.json"
    scores = directory / f"{key}_scores.json"
    if dataset == "avh":
        source = read_json(subset / "AVHBench" / "QA.json")
        results = read_json(predictions)
        instruction = " Answer yes or no." if method == "mad" else " Answer only 'Yes' or 'No'."
        expected = Counter(
            (row["video_id"], row["task"], row["text"], row["label"].lower()) for row in source
        )
        actual = Counter(
            (row["video_id"], row["task"], row["question"].removesuffix(instruction), row["ground_truth"].lower())
            for row in results
        )
        response_key = "prediction"
        command = ["score.py", "--f", str(predictions), "--output-path", str(scores)]
    else:
        source = read_json(subset / "CMM" / "all_data_final_reorg.json")
        results = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines() if line]
        identity = ("video_path", "sub_category", "question", "answer")
        expected = Counter(tuple(row[field] for field in identity) for row in source)
        actual = Counter(tuple(row[field] for field in identity) for row in results)
        response_key = "pred"
        command = ["score_cmm.py", "--input", str(predictions), "--output", str(scores)]

    if actual != expected:
        raise ValueError(f"{key}: {sum((expected - actual).values())} missing and "
                         f"{sum((actual - expected).values())} unexpected results")
    errors = [row for row in results if row[response_key].startswith("ERROR:")]
    if errors:
        raise ValueError(f"{key}: {len(errors)} inference errors, first: {errors[0][response_key]}")
    with (directory / f"{key}_score.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, *command], cwd=UPSTREAM, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    metrics = read_json(scores)
    total_key = "total_samples" if dataset == "avh" else "total"
    if metrics["overall"][total_key] != len(source):
        raise ValueError(f"{key}: official scorer saw {metrics['overall'][total_key]} of {len(source)} questions")
    return metrics, predictions, scores


def write_report(directory, subset):
    directory = directory.resolve()
    outcomes = {
        (dataset, method): score_run(dataset, method, directory, subset)
        for dataset, method in SCRIPTS
    }
    timings = {}
    runtime_settings = set()
    for dataset, method in SCRIPTS:
        log = (directory / f"{dataset}_{method}.log").read_text(encoding="utf-8")
        command = json.loads(log.splitlines()[0])
        runtime_settings.add(tuple(command[command.index(name) + 1]
                                   for name in ("--batch-size", "--num-workers")))
        timing = re.search(r"Average inference time per sample: (\d+(?:\.\d+)?)s", log)
        if timing is None:
            raise ValueError(f"Missing timing in {dataset}_{method}.log")
        timings[dataset, method] = timing.group(1)
    settings = "，".join(
        f"批大小 {batch}、DataLoader worker 数 {workers}" for batch, workers in sorted(runtime_settings)
    )

    def line(label, count, baseline, mad):
        return (
            f"<tr><th scope='row'>{escape(label)}</th><td>{count}</td>"
            f"<td>{baseline:.2%}</td><td>{mad:.2%}</td><td>{100 * (mad - baseline):+.2f}</td></tr>"
        )

    details = []
    for dataset, title, group_key, total_key, groups in (
        ("avh", "AVHBench", "task_scores", "total_samples", {
            "Video-driven Audio Hallucination": "视频诱导音频幻觉",
            "Audio-driven Video Hallucination": "音频诱导视频幻觉",
        }),
        ("cmm", "CMM", "per_subcategory", "total", {
            "overrely_visual_ignore_audio": "视觉主导",
            "overrely_audio_ignore_visual": "音频主导",
            "overrely_language_ignore_visual": "语言主导",
        }),
    ):
        base, base_raw, base_scores = outcomes[dataset, "baseline"]
        mad, mad_raw, mad_scores = outcomes[dataset, "mad"]
        count = base["overall"][total_key]
        rows = [
            line(label, base[group_key][group][total_key],
                 base[group_key][group]["accuracy"], mad[group_key][group]["accuracy"])
            for group, label in groups.items()
        ]
        rows.append(line("官方评分脚本总体准确率", count, base["overall"]["accuracy"], mad["overall"]["accuracy"]))
        if dataset == "avh":
            macro = [
                sum(method[group_key][group]["accuracy"] for group in groups) / len(groups)
                for method in (base, mad)
            ]
            rows.append(line("两个方向等权平均", count, *macro))
        details.append(
            f"<section><h2>{title}</h2><table><thead><tr><th scope='col'>任务</th><th scope='col'>题数</th>"
            "<th scope='col'>Baseline</th><th scope='col'>MAD</th><th scope='col'>差值（百分点）</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
            f"<p>平均每题耗时为 baseline {timings[dataset, 'baseline']} 秒，MAD {timings[dataset, 'mad']} 秒。"
            "耗时包含音视频预处理。</p>"
            f"<p>Baseline <a href='{base_raw.name}'>原始预测</a> · <a href='{base_scores.name}'>官方评分</a>"
            f"　MAD <a href='{mad_raw.name}'>原始预测</a> · <a href='{mad_scores.name}'>官方评分</a></p></section>"
        )

    report = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MAD 小子集复现</title><style>
body {{font: 16px/1.6 system-ui, sans-serif; margin: 3rem auto; padding: 0 1.25rem; max-width: 64rem; color: #202832}}
section {{margin: 2rem 0}} h1,h2 {{line-height: 1.2}} table {{border-collapse: collapse; width: 100%}}
th,td {{padding: .45rem .6rem; border-bottom: 1px solid #d4dce5; text-align: right}}
th:first-child {{text-align: left}} thead {{background: #ebf2f7}} a {{color: #155a8a}}
</style></head><body><main>
<h1>MAD 小子集复现</h1>
<p>VideoLLaMA2.1-7B-AV，确定性解码，温度 0，MAD γ = {GAMMA}，种子 {SEED}。
两种方法均完成同一批 440 道题。使用 Chung 官方推理和评分脚本。</p>
{''.join(details)}
<h2>运行设置</h2>
<p>使用原代码的提示词和生成上限。Baseline 最多 2,048 个 token，AVHBench MAD 最多 1 个，
CMM MAD 最多 256 个。CMM 联合分支从配套 WAV 读取原始音频。语言主导样本的 WAV 来自原视频音轨。</p>
<p>{escape(settings)}。
PyTorch {escape(version('torch'))}，Transformers {escape(version('transformers'))}，
Accelerate {escape(version('accelerate'))}。
<a href="https://github.com/top-yun/MAD/tree/e6f5072/VideoLLaMA2">上游评测代码</a> ·
<a href="https://arxiv.org/html/2601.21181v2#S4">论文表 1</a></p>
</main></body></html>
"""
    path = directory / "results.html"
    path.write_text(report, encoding="utf-8")
    print(path)


def main():
    if sys.argv[1:2] == ["worker"]:
        evaluate_worker(sys.argv[2], sys.argv[3:])
        return
    if sys.argv[1:2] == ["report"]:
        parser = argparse.ArgumentParser(description="Score and report the completed evaluation")
        parser.add_argument("--run-dir", type=Path, required=True)
        parser.add_argument("--subset", type=Path, default=SUBSET)
        args = parser.parse_args(sys.argv[2:])
        write_report(args.run_dir, args.subset)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("avh", "cmm"), required=True)
    parser.add_argument("--method", choices=("baseline", "mad"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--subset", type=Path, default=SUBSET)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--gpus", required=True, help="Comma-separated physical GPU indices")
    parser.add_argument("--port", type=int, default=29610)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--attention-overlap", action="store_true", help="Use final-layer modality attention in the joint MAD prefill")
    parser.add_argument("--attention-reduction", choices=("sum", "mean"), default="sum")
    parser.add_argument("--fusion-config", type=Path, help="YAML for the shared-prefill AVHBench MAD fusion comparison")
    parser.add_argument("--fusion-profile", help="Named override in the fusion YAML")
    launch(parser.parse_args())


if __name__ == "__main__":
    main()
