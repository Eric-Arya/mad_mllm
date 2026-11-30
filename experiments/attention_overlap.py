"""Question-to-modality attention in the existing joint prefill of VideoLLaMA2."""
import json
import math
import os
import re
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers.models.qwen2.modeling_qwen2 import repeat_kv, rotate_half
from videollama2.constants import DEFAULT_AUDIO_TOKEN, DEFAULT_VIDEO_TOKEN, MODAL_INDEX_MAP
from videollama2.mm_utils import tokenizer_multimodal_token


def joint_prefill(model, ids, mask, images, tokenizer, question, reduction, selected_head=None):
    decoder = model.get_model()
    layer = decoder.layers[-1].self_attn
    captured = {}

    def save(name):
        def capture(module, args, output):
            captured[name] = output
        return capture

    with ExitStack() as hooks:
        for name, module in (("q", layer.q_proj), ("rotary", layer.rotary_emb), ("audio", decoder.mm_projector_a)):
            hooks.enter_context(module.register_forward_hook(save(name)))
        out = model(ids, attention_mask=mask, images=images, use_cache=True, pad_token_id=tokenizer.eos_token_id)

    raw_ids = ids[0].tolist()
    marker = raw_ids.index(MODAL_INDEX_MAP[DEFAULT_VIDEO_TOKEN])
    question_ids = tokenizer.encode(question, add_special_tokens=False)
    starts = [i for i in range(marker + 1, len(raw_ids)) if raw_ids[i:i+len(question_ids)] == question_ids]
    if len(starts) != 1 or not mask.all() or model.config.use_sliding_window:
        raise ValueError(f"Unsupported question span or mask for {question!r}")

    key = out.past_key_values[-1][0]
    length = key.shape[-2]
    media = length - len(raw_ids) + 1
    audio = captured["audio"]
    audio_len = audio.numel() // audio.shape[-1]
    vision_len = media - audio_len
    assert vision_len > 0 and audio_len > 0
    start = starts[0] + media - 1
    pos = torch.arange(start - 1, start + len(question_ids), device=ids.device)
    query = captured["q"].view(1, length, layer.num_heads, layer.head_dim).transpose(1, 2)[:, :, pos]
    if selected_head is None:
        key = repeat_kv(key, layer.num_key_value_groups)
    else:
        query = query[:, selected_head:selected_head + 1]
        kv_head = selected_head // layer.num_key_value_groups
        key = key[:, kv_head:kv_head + 1]
    cos, sin = captured["rotary"]
    query = query * cos[pos] + rotate_half(query) * sin[pos]
    scores = query.float() @ key.float().transpose(-1, -2)
    scores /= math.sqrt(layer.head_dim)
    scores.masked_fill_(torch.arange(length, device=ids.device) > pos[:, None], -torch.inf)
    probs = scores.softmax(dim=-1)
    v_rows = probs[..., marker:marker+vision_len].sum(-1)
    a_rows = probs[..., marker+vision_len:marker+media].sum(-1)
    extra = {}
    if os.environ.get("MAD_ROUTING_VARIANT") in {"head_screen", "head"}:
        # Per-head shift in visual/audio odds from the pre-question token.
        def log_ratio(x, y):
            return x.clamp_min(1e-12).log() - y.clamp_min(1e-12).log()
        odds = log_ratio(v_rows[..., 1:].mean(-1), a_rows[..., 1:].mean(-1))
        prior = log_ratio(v_rows[..., 0], a_rows[..., 0])
        extra["head_scores"] = (odds - prior)[0].tolist()
        if selected_head is not None:
            return out, dict(question=question, **extra)
    v, a, prior_v, prior_a = torch.stack((v_rows[..., 1:].mean(), a_rows[..., 1:].mean(),
                                           v_rows[..., 0].mean(), a_rows[..., 0].mean())).tolist()
    score_v, score_a = (v / vision_len, a / audio_len) if reduction == 'mean' else (v, a)
    av, aa = score_v / (score_v + score_a), score_a / (score_v + score_a)
    overlap = min(av, aa)
    weights = (av - overlap, aa - overlap, 2 * overlap)
    return out, dict(**extra, question=question, vision_tokens=vision_len, audio_tokens=audio_len,
                     question_tokens=len(question_ids), prior_v=prior_v, prior_a=prior_a, mass_v=v, mass_a=a, a_v=av, a_a=aa,
                     w_v=weights[0], w_a=weights[1], w_av=weights[2])


def routing_coefficients(method, question, gamma, stats):
    if method in {"force_v", "force_a"}:
        v, a, b = float(method == "force_v"), float(method == "force_a"), 0.
        method = "route"
    elif method == "relative":
        rv = stats["mass_v"] / max(stats["prior_v"], 1e-12)
        ra = stats["mass_a"] / max(stats["prior_a"], 1e-12)
        v, a = rv / (rv + ra), ra / (rv + ra)
        overlap = min(v, a)
        v, a, b = v - overlap, a - overlap, 2 * overlap
    else:
        asks_video = bool(re.search(r"\b(see|seen|visible|visually|video)\b", question, re.I))
        asks_audio = bool(re.search(r"\b(hear|heard|audible|sound|audio)\b", question, re.I))
        v = float(asks_video and not asks_audio)
        a = float(asks_audio and not asks_video)
        b = 1 - v - a
    if method == "single":
        return (b, v, a, 0)
    if method == "prior_contrast":
        return (1, gamma*v, gamma*a, -gamma*(v+a))
    if method == "opposite_contrast":
        return (1, gamma*(v-a), gamma*(a-v), 0)
    if method not in {"relative", "route"}:
        raise ValueError(method)
    return (2 + 2*b*gamma, 1-(b-v)*gamma, 1-(b-a)*gamma, -(v+a)*gamma)


def fused_argmax(logits, coefficients):
    return int(torch.stack([c*x.squeeze(0) for c,x in zip(coefficients, logits) if c]).sum(0).argmax())


def install(dataset, directory):
    import videollama2

    suffix = " Answer yes or no." if dataset == "avh" else " Answer only 'Yes' or 'No'. Do not include any explanation."
    reduction = os.environ.get("MAD_ATTENTION_REDUCTION", "sum")
    if reduction not in {"sum", "mean"}:
        raise ValueError(reduction)
    variant = os.environ.get("MAD_ROUTING_VARIANT", "overlap")
    rule = json.loads(Path(os.environ["MAD_HEAD_RULE"]).read_text()) if variant == "head" else None
    rank = int(os.environ.get("RANK", 0))
    path = Path(directory) / f"{dataset}_weights_rank{rank}.jsonl"
    stream = path.open("w", encoding="utf-8", buffering=1)

    @torch.inference_mode()
    def decode(image_or_videos, instruct, model, tokenizer, gamma, max_new_tokens=256, **kwargs):
        assert instruct.endswith(suffix)
        question = instruct.removesuffix(suffix)
        coeffs_known = variant not in {"screen", "relative", "overlap", "head_screen", "head"}
        preset = routing_coefficients(variant, question, gamma, {}) if coeffs_known else None
        stats = {"question": question}
        logits, caches = [], []
        for i, (data, modal, token) in enumerate(zip(image_or_videos,
                ("video", "video", "audio", "text"), (DEFAULT_VIDEO_TOKEN, DEFAULT_VIDEO_TOKEN, DEFAULT_AUDIO_TOKEN, None))):
            if preset is not None and preset[i] == 0:
                logits.append(None)
                caches.append(None)
                continue
            content = token + "\n" + instruct if token else instruct
            prompt = tokenizer.apply_chat_template([dict(role="user", content=content)], tokenize=False, add_generation_prompt=True)
            ids = tokenizer_multimodal_token(prompt, tokenizer, token, return_tensors="pt")[None].cuda()
            mask = ids.ne(tokenizer.pad_token_id).long()
            images = None
            if data is not None:
                if isinstance(data, dict):
                    data = {k: value.to(device=ids.device, dtype=torch.bfloat16) for k, value in data.items()}
                else:
                    data = data.to(device=ids.device, dtype=torch.bfloat16)
                images = [(data, modal)]
            if i == 0 and variant in {"overlap", "screen", "relative", "head_screen", "head"}:
                out, stats = joint_prefill(model, ids, mask, images, tokenizer, question, reduction,
                                           selected_head=rule["head"] if rule else None)
            else:
                out = model(ids, attention_mask=mask, images=images, use_cache=True, pad_token_id=tokenizer.eos_token_id)
            logits.append(out.logits[:, -1, :])
            caches.append(out.past_key_values)

        if variant in {"screen", "head_screen"}:
            answers = {}
            methods = ("force_v", "force_a") if variant == "head_screen" else (
                "relative", "route", "single", "prior_contrast", "opposite_contrast")
            for method in methods:
                coeffs = routing_coefficients(method, question, gamma, stats)
                answers[method] = tokenizer.decode([fused_argmax(logits, coeffs)], skip_special_tokens=True)
            print(json.dumps(dict(stats, answers=answers)), file=stream)
            return answers[methods[0]] if variant == "head_screen" else answers["route"]
        if variant == "head":
            score = stats["head_scores"][0]
            stats["routed_video"] = rule["sign"] * (score - rule["threshold"]) > 0
            method = "force_v" if stats["routed_video"] else "force_a"
            coefficients = routing_coefficients(method, question, gamma, stats)
        elif variant == "overlap":
            v, a, b = stats["w_v"], stats["w_a"], stats["w_av"]
            coefficients = (2 + 2*b*gamma, 1-(b-v)*gamma, 1-(b-a)*gamma, -(v+a)*gamma)
        else:
            coefficients = routing_coefficients(variant, question, gamma, stats)
        generated = []
        for _ in range(max_new_tokens):
            next_id = fused_argmax(logits, coefficients)
            generated.append(next_id)
            if next_id == tokenizer.eos_token_id or len(generated) == max_new_tokens:
                break
            next_token = ids.new_tensor([[next_id]])
            for i, cache in enumerate(caches):
                if cache is None:
                    continue
                out = model(next_token, attention_mask=None, images=None, past_key_values=cache,
                            use_cache=True, pad_token_id=tokenizer.eos_token_id)
                caches[i] = out.past_key_values
                logits[i] = out.logits[:, -1, :]
        print(json.dumps(dict(stats, generated_tokens=len(generated))), file=stream)
        return tokenizer.decode(generated, skip_special_tokens=True)

    videollama2.mm_contrast_decode = decode
