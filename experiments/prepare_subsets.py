"""Prepare the nested MAD subsets and the video-disjoint AVHBench routing holdout."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory


AVH_TASKS = (
    "Video-driven Audio Hallucination",
    "Audio-driven Video Hallucination",
)
CMM_CATEGORY = "over-reliance_unimodal_priors"
CMM_TASKS = (
    "overrely_visual_ignore_audio",
    "overrely_audio_ignore_visual",
    "overrely_language_ignore_visual",
)


def avh_quotas(rows, total):
    counts = Counter(row["task"] for row in rows)
    video_driven, audio_driven = AVH_TASKS
    task_total = counts[video_driven] + counts[audio_driven]
    video_total = round(Fraction(total * counts[video_driven], task_total))
    video_yes = (video_total + 1) // 2
    video_no = video_total // 2
    return {
        (video_driven, "yes"): video_yes,
        (video_driven, "no"): video_no,
        (audio_driven, "yes"): total // 2 - video_yes,
        (audio_driven, "no"): total // 2 - video_no,
    }


def select_subsets(rows, task_key, label_key, *, large, small, seed):
    strata = defaultdict(list)
    for index, row in enumerate(rows):
        strata[row[task_key], row[label_key].lower()].append(index)

    rng = random.Random(seed)
    large_indices = []
    small_indices = []
    for (task, label), large_count in large.items():
        pool = strata[task, label]
        if len(pool) < large_count:
            raise ValueError(f"{task} / {label} has {len(pool)} rows, needs {large_count}")
        selected = rng.sample(pool, large_count)
        large_indices.extend(selected)
        small_indices.extend(selected[:small[task, label]])
    return {
        "large": [rows[index] for index in sorted(large_indices)],
        "small": [rows[index] for index in sorted(small_indices)],
    }


def routing_holdout(large, small, seed):
    excluded_videos = {row["video_id"] for row in small}
    quotas = Counter((r["task"], r["label"].lower()) for r in small)
    candidates = defaultdict(list)
    for i, row in enumerate(large):
        if row["video_id"] not in excluded_videos:
            candidates[row["task"], row["label"].lower()].append(i)
    rng = random.Random(seed)
    indices = [i for key in sorted(quotas) for i in rng.sample(candidates[key], quotas[key])]
    return [large[i] for i in sorted(indices)]


def extract_audio(video, wav, ffmpeg):
    if wav.is_file() and wav.stat().st_size > 44:
        return
    wav.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=wav.parent, suffix=".wav", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        subprocess.run(
            [
                ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(video),
                "-map", "0:a:0", "-vn", "-c:a", "pcm_s16le", str(temporary),
            ],
            check=True,
        )
        if temporary.stat().st_size <= 44:
            raise ValueError(f"Extracted audio is empty for {video}")
        temporary.chmod(0o644)
        temporary.replace(wav)
    finally:
        temporary.unlink(missing_ok=True)


def write_view(destination, source, json_name, rows, media, derived_media=None):
    destination.mkdir(parents=True)
    for relative in sorted(set(media)):
        original = source / (derived_media or {}).get(relative, relative)
        if not original.is_file() or original.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty media: {original}")
        link = destination / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(original, link.parent))
    (destination / json_name).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("/workspace/xcy/dataset"))
    parser.add_argument("--output", type=Path, help="Default: MAD under the dataset root")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-seed", type=int, default=1729)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="Used to extract AVHBench WAV files")
    parser.add_argument("--audio-workers", type=int, default=8)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    output = args.output or root / "MAD"
    if os.path.lexists(output):
        parser.error(f"Output already exists: {output}")
    avh = root / "AVHBench"
    cmm = root / "CMM"
    avh_rows = json.loads((avh / "QA.json").read_text(encoding="utf-8"))
    cmm_rows = json.loads((cmm / "all_data_final_reorg.json").read_text(encoding="utf-8"))
    avh_pool = [
        row for row in avh_rows
        if row["task"] in AVH_TASKS and (avh / "videos" / f'{row["video_id"]}.mp4').is_file()
    ]
    cmm_pool = [
        row for row in cmm_rows
        if row["category"] == CMM_CATEGORY and row["sub_category"] in CMM_TASKS
        and (cmm / row["video_path"]).is_file()
    ]
    print(f"Eligible questions with video: AVHBench {len(avh_pool)}, CMM {len(cmm_pool)}", flush=True)
    avh_splits = select_subsets(
        avh_pool, "task", "label",
        large=avh_quotas(avh_rows, 800), small=avh_quotas(avh_rows, 200), seed=args.seed,
    )
    avh_splits["routing_holdout"] = routing_holdout(avh_splits["large"], avh_splits["small"], args.holdout_seed)
    cmm_strata = [(task, label) for task in CMM_TASKS for label in ("yes", "no")]
    cmm_splits = select_subsets(
        cmm_pool, "sub_category", "answer",
        large=dict.fromkeys(cmm_strata, 100), small=dict.fromkeys(cmm_strata, 40), seed=args.seed,
    )

    video_ids = sorted({row["video_id"] for row in avh_splits["large"]})
    avh_tracks = [
        (avh / "videos" / f"{video_id}.mp4", avh / "audios" / f"{video_id}.wav")
        for video_id in video_ids
    ]
    cmm_videos_with_embedded_audio = [
        Path(row["video_path"]) for row in cmm_splits["large"] if not row.get("audio_path")
    ]
    # MAD also opens a sibling WAV for the language-dominance videos.
    cmm_derived = {
        video.with_suffix(".wav"): Path("derived_audio") / video.with_suffix(".wav")
        for video in cmm_videos_with_embedded_audio
    }
    cmm_tracks = [
        (cmm / video, cmm / cmm_derived[video.with_suffix(".wav")])
        for video in cmm_videos_with_embedded_audio
    ]
    print(f"Preparing WAV tracks from {len(avh_tracks)} AVHBench and {len(cmm_tracks)} CMM videos", flush=True)
    with ThreadPoolExecutor(max_workers=args.audio_workers) as pool:
        futures = [
            pool.submit(extract_audio, video, wav, args.ffmpeg)
            for video, wav in avh_tracks + cmm_tracks
        ]
        for future in futures:
            future.result()

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mad-subsets-", dir=output.parent) as staging:
        prepared = Path(staging)
        for name, rows in avh_splits.items():
            ids = {row["video_id"] for row in rows}
            avh_media = [
                path for video_id in ids
                for path in (f"videos/{video_id}.mp4", f"audios/{video_id}.wav")
            ]
            write_view(prepared / name / "AVHBench", avh, "QA.json", rows, avh_media)
            if name not in cmm_splits:
                continue
            cmm_rows = cmm_splits[name]
            cmm_media = []
            for row in cmm_rows:
                video = Path(row["video_path"])
                audio = Path(row["audio_path"]) if row.get("audio_path") else video.with_suffix(".wav")
                cmm_media.extend((video, audio))
            write_view(
                prepared / name / "CMM", cmm, "all_data_final_reorg.json",
                cmm_rows, cmm_media, derived_media=cmm_derived,
            )
        prepared.chmod(0o755)
        prepared.rename(output)
    print(f"Subsets saved to {output}")


if __name__ == "__main__":
    main()
