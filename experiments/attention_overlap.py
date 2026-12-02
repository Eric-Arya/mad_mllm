"""Question-to-modality attention in the existing joint prefill of VideoLLaMA2."""
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path
from functools import partial

import torch
from transformers.models.qwen2.modeling_qwen2 import repeat_kv, rotate_half
from videollama2.constants import DEFAULT_AUDIO_TOKEN, DEFAULT_VIDEO_TOKEN, MODAL_INDEX_MAP
from videollama2.mm_utils import KeywordsStoppingCriteria, tokenizer_multimodal_token

from run_small_eval import target_modality


def overlap_weights(vision_mass, audio_mass, vision_len, audio_len, reduction):
    if reduction == "mean":
        vision_mass /= vision_len
        audio_mass /= audio_len
    total = vision_mass + audio_mass
    av, aa = vision_mass / total, audio_mass / total
    overlap = min(av, aa)
    return dict(a_v=av, a_a=aa, w_v=av - overlap, w_a=aa - overlap, w_av=2 * overlap)


def joint_prefill(model, ids, mask, images, tokenizer, question, reduction, selected_head=None,
                  first_prediction=False):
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
    if not mask.all() or model.config.use_sliding_window:
        raise ValueError(f"Unsupported mask for {question!r}")

    key = out.past_key_values[-1][0]
    length = key.shape[-2]
    media = length - len(raw_ids) + 1
    audio = captured["audio"]
    audio_len = audio.numel() // audio.shape[-1]
    vision_len = media - audio_len
    assert vision_len > 0 and audio_len > 0
    if first_prediction:
        # The last prefill token produces the logits for the first answer token.
        pos = torch.tensor([length - 1], device=ids.device)
    else:
        question_ids = tokenizer.encode(question, add_special_tokens=False)
        starts = [i for i in range(marker + 1, len(raw_ids)) if raw_ids[i:i+len(question_ids)] == question_ids]
        if len(starts) != 1:
            raise ValueError(f"Unsupported question span for {question!r}")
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
    if first_prediction:
        v, a = torch.stack((v_rows.mean(), a_rows.mean())).tolist()
        weights = overlap_weights(v, a, vision_len, audio_len, reduction)
        return out, dict(**weights, question=question, query_position=length - 1,
                         vision_tokens=vision_len, audio_tokens=audio_len, mass_v=v, mass_a=a)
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
    weights = overlap_weights(v, a, vision_len, audio_len, reduction)
    return out, dict(**extra, **weights, question=question, vision_tokens=vision_len, audio_tokens=audio_len,
                     question_tokens=len(question_ids), prior_v=prior_v, prior_a=prior_a, mass_v=v, mass_a=a)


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
        target = target_modality(question)
        v, a, b = float(target == "video"), float(target == "audio"), float(target == "joint")
    if method == "single":
        return (b, v, a, 0)
    if method == "prior_contrast":
        return (1, gamma*v, gamma*a, -gamma*(v+a))
    if method == "opposite_contrast":
        return (1, gamma*(v-a), gamma*(a-v), 0)
    if method not in {"relative", "route"}:
        raise ValueError(method)
    return (2 + 2*b*gamma, 1-(b-v)*gamma, 1-(b-a)*gamma, -(v+a)*gamma)


def simple_branch_coefficients(question):
    # Same cue rule as the earlier routing baseline. Mixed or absent cues select the joint input.
    both, video, audio, _ = routing_coefficients("single", question, 0, {})
    return {
        "media_base": (2, 1, 1, 0),
        "joint_only": (1, 0, 0, 0),
        "equal_media_budget": (1, 0, 0, 0),
        "listen_audio_else_joint": (1 - audio, 0, audio, 0),
        "target_only": (both, video, audio, 0),
        "joint_target_sum": (1 + both, video, audio, 0),
        "joint_minus_distractor": (2, -audio, -video, -both),
        "target_prior": (2 * both, 2 * video, 2 * audio, -1),
        "joint_prior": (2, 0, 0, -1),
        "unimodal_sum": (0, 1, 1, 0),
        "joint_audio_sum": (1, 0, 1, 0),
        "joint_video_sum": (1, 1, 0, 0),
    }


def fuse_logits(logits, coefficients):
    if callable(coefficients):
        return coefficients(logits)
    return torch.stack([c*x.squeeze(0) for c,x in zip(coefficients, logits) if c]).sum(0)


def fused_argmax(logits, coefficients):
    return int(fuse_logits(logits, coefficients).argmax())


def greedy_many(model, tokenizer, ids, logits, caches, coefficients, max_new_tokens, joint_continuations=(), counters=None, stop_on_binary=False):
    """Share branch states only while methods have exactly the same generated token history."""
    generated = {method: [] for method in coefficients}
    pending = [(logits, caches, list(coefficients))]
    while pending:
        branch_logits, branch_caches, methods = pending.pop()
        children = {}
        for method in methods:
            use_joint = method in joint_continuations and generated[method]
            coeffs = (1, 0, 0, 0) if use_joint else coefficients[method]
            token = fused_argmax(branch_logits, coeffs)
            generated[method].append(token)
            if stop_on_binary and tokenizer.decode(generated[method], skip_special_tokens=True).strip().lower() in {"yes", "no"}:
                continue
            if token != tokenizer.eos_token_id and len(generated[method]) < max_new_tokens:
                children.setdefault(token, []).append(method)
        for token, group in children.items():
            next_token = ids.new_tensor([[token]])
            next_logits, next_caches = branch_logits.copy(), branch_caches.copy()
            # After the shared prefix, evaluate only branches used by the remaining methods.
            active = [(1, 0, 0, 0) if method in joint_continuations else coefficients[method] for method in group]
            for i, cache in enumerate(branch_caches):
                if cache is None or not any(callable(c) or c[i] != 0 for c in active):
                    continue
                if counters is not None:
                    counters["shared_forwards"] += 1
                    counters["independent_forwards"] += sum(callable(c) or c[i] != 0 for c in active)
                out = model(next_token, attention_mask=None, images=None, past_key_values=cache,
                            use_cache=True, pad_token_id=tokenizer.eos_token_id)
                next_caches[i] = out.past_key_values
                next_logits[i] = out.logits[:, -1, :]
            pending.append((next_logits, next_caches, group))
    return generated


def greedy_decode(model, tokenizer, ids, logits, caches, coefficients, max_new_tokens):
    return greedy_many(model, tokenizer, ids, logits, caches, {"output": coefficients}, max_new_tokens)["output"]


def distribution_fusion(logits, *, fusion, gamma, w_a, w_v, w_av):
    av, video, audio, text = (value.squeeze(0).float() for value in logits)
    log_v, log_a = video.log_softmax(0), audio.log_softmax(0)
    log_mix = torch.logaddexp(log_v, log_a) - math.log(2)
    base = 2 * av + video + audio
    unimodal = w_a * (audio - text) + w_v * (video - text)
    if fusion == "arithmetic_reference":
        joint = 2 * (av.log_softmax(0) - log_mix)
    elif fusion == "strongest_reference":
        joint = 2 * (av.log_softmax(0) - torch.maximum(log_v, log_a))
    elif fusion == "dual_reference":
        joint = 2 * av.log_softmax(0) - text.log_softmax(0) - log_mix
    elif fusion == "js_disagreement":
        joint = 2 * av - video - audio
        js = ((log_v.exp() * (log_v - log_mix)).sum() + (log_a.exp() * (log_a - log_mix)).sum()) / 2
        gamma = gamma * (js / math.log(2)).clamp(0, 1)
    else:
        raise ValueError(f"Unknown distribution fusion: {fusion}")
    return base + gamma * (unimodal + w_av * joint)


def fusion_coefficients(fusion, gamma, *, w_a, w_v, w_av):
    """Return coefficients in the decoder's (AV, V, A, question-only) order."""
    if fusion in {"arithmetic_reference", "strongest_reference", "dual_reference", "js_disagreement"}:
        return partial(distribution_fusion, fusion=fusion, gamma=gamma, w_a=w_a, w_v=w_v, w_av=w_av)
    if fusion == "interaction_only":
        return (2 + gamma * w_av, 1 + gamma * (w_v - w_av),
                1 + gamma * (w_a - w_av), gamma * (w_av - w_a - w_v))
    if fusion == "entropy_mad":
        entropy = -sum(w * math.log(w) for w in (w_a, w_v, w_av) if w > 0)
        gamma *= max(0.0, 1 - entropy / math.log(3))
        fusion = "mad"
    if fusion == "shapley_mad":
        # Each modality gains half its standalone effect and half its conditional effect.
        return (2 + gamma * (2*w_av + (w_a + w_v)/2),
                1 + gamma * ((w_v - w_a)/2 - w_av),
                1 + gamma * ((w_a - w_v)/2 - w_av), -gamma * (w_v + w_a)/2)
    if fusion == "joint_continuation":
        fusion = "mad"
    if fusion == "conditional_mad":
        return (2 + gamma * (2 * w_av + w_a + w_v),
                1 - gamma * (w_av + w_a), 1 - gamma * (w_av + w_v), 0)
    if fusion == "mad":
        return (2 + 2 * gamma * w_av, 1 - (w_av - w_v) * gamma,
                1 - (w_av - w_a) * gamma, -gamma * (w_v + w_a))
    strength = 1 + gamma
    if fusion == "full_branch":
        reference = gamma * w_av / 2
        return (strength * w_av, strength * w_v - reference,
                strength * w_a - reference, -gamma * (w_v + w_a))
    if fusion == "simplified":
        return (strength * w_av, strength * w_v, strength * w_a, -gamma)
    raise ValueError(f"Unknown MAD fusion: {fusion}")


def equal_budget_prefill(model, tokenizer, ids, mask, images):
    """Mean-pool the longer projected sequence to the length of the shorter one."""
    audio_lengths = []
    def audio_length(module, args, output):
        audio_lengths.append(output.numel() // output.shape[-1])
    with model.get_model().mm_projector_a.register_forward_hook(audio_length):
        _, _, _, embeddings, _ = model.prepare_inputs_labels_for_multimodal(ids, mask, None, None, images)
    markers = (ids[0] == MODAL_INDEX_MAP[DEFAULT_VIDEO_TOKEN]).nonzero().flatten()
    if len(markers) != 1 or len(audio_lengths) != 1 or not mask.all():
        raise ValueError("Expected one unpadded audiovisual input")
    start = int(markers[0])
    audio_len = audio_lengths[0]
    video_len = embeddings.size(1) - ids.size(1) + 1 - audio_len
    budget = min(video_len, audio_len)
    if budget < 1:
        raise ValueError("Both media streams must contain projected tokens")
    before, video, audio, after = embeddings.split(
        [start, video_len, audio_len, ids.size(1) - start - 1], dim=1)
    def pool(stream):
        if stream.size(1) == budget:
            return stream
        pooled = torch.nn.functional.adaptive_avg_pool1d(stream.transpose(1, 2).float(), budget)
        return pooled.transpose(1, 2).to(stream.dtype)
    compact = torch.cat((before, pool(video), pool(audio), after), dim=1)
    out = model(inputs_embeds=compact, use_cache=True, pad_token_id=tokenizer.eos_token_id)
    return out, dict(video=video_len, audio=audio_len, per_stream_after=budget)


def cosine_prefill(model, tokenizer, question, ids, mask, images):
    """Measure pooled projected media and raw question embeddings in the LLM input space."""
    decoder = model.get_model()
    media = {}
    def capture(name):
        def hook(module, args, output):
            media[name] = output.reshape(-1, output.shape[-1]).float().mean(0)
        return hook
    with ExitStack() as hooks:
        for name, projector in (("audio", decoder.mm_projector_a), ("video", decoder.mm_projector)):
            hooks.enter_context(projector.register_forward_hook(capture(name)))
        out = model(ids, attention_mask=mask, images=images, use_cache=True, pad_token_id=tokenizer.eos_token_id)
    tokens = tokenizer.encode(question, add_special_tokens=False)
    text = model.get_input_embeddings()(ids.new_tensor(tokens)).float().mean(0)
    scores = torch.stack([torch.nn.functional.cosine_similarity(media[name], text, dim=0)
                          for name in ("video", "audio")])
    video, audio = scores.softmax(0).tolist()
    weights = overlap_weights(video, audio, 1, 1, "sum")
    return out, {k: weights[k] for k in ("w_a", "w_v", "w_av")}, scores.tolist()


def modality_query_weights(model, tokenizer, instruct, add_prompt, images, answer_ids):
    """Reproduce the VideoLLaMA2 MAD modality-query forward pass."""
    media_prefix = f"{DEFAULT_VIDEO_TOKEN}\n" if images is not None else ""
    prompt = tokenizer.apply_chat_template(
        [dict(role="user", content=f"{media_prefix}Question: {instruct}\n{add_prompt}")],
        tokenize=False, add_generation_prompt=True,
    )
    ids = tokenizer_multimodal_token(
        prompt, tokenizer, DEFAULT_VIDEO_TOKEN, return_tensors="pt",
    )[None].to(device=answer_ids.device, dtype=torch.long)
    out = model(
        ids, attention_mask=ids.ne(tokenizer.pad_token_id).long(), images=images,
        do_sample=False, temperature=0.0, max_new_tokens=1, top_p=0.9, use_cache=True,
        stopping_criteria=[KeywordsStoppingCriteria([tokenizer.eos_token], tokenizer, answer_ids)],
        pad_token_id=tokenizer.eos_token_id,
    )
    names = ("audio", "video", "both")
    modality_ids = [tokenizer.encode(name)[0] for name in names]
    probs = out.logits[0, -1, modality_ids].float().cpu().softmax(dim=0).tolist()
    return dict(zip(("w_a", "w_v", "w_av"), probs, strict=True))


def baseline_with_scores(model, tokenizer, question, images, device, token_cap, token_ids):
    """Use the VideoLLaMA2 Qwen2 baseline prompt and native generation."""
    content = f"{DEFAULT_VIDEO_TOKEN}\n{question} Answer only 'Yes' or 'No'."
    prompt = tokenizer.apply_chat_template(
        [dict(role="user", content=content)], tokenize=False, add_generation_prompt=True,
    )
    ids = tokenizer_multimodal_token(
        prompt, tokenizer, DEFAULT_VIDEO_TOKEN, return_tensors="pt",
    )[None].to(device=device, dtype=torch.long)
    output = model.generate(
        ids, attention_mask=ids.ne(tokenizer.pad_token_id).long(), images=images,
        do_sample=False, temperature=0.0, max_new_tokens=token_cap, top_p=0.9, use_cache=True,
        stopping_criteria=[KeywordsStoppingCriteria([tokenizer.eos_token], tokenizer, ids)],
        pad_token_id=tokenizer.eos_token_id, output_logits=True, return_dict_in_generate=True,
    )
    tokens = output.sequences[0]
    eos_ids = model.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    return (
        tokenizer.decode(tokens, skip_special_tokens=True).strip(),
        dict(token_count=len(tokens), eos=int(tokens[-1]) in (eos_ids or [tokenizer.eos_token_id])),
        output.logits[0][0, token_ids].float().tolist(),
    )


def install(dataset, directory):
    import videollama2

    suffix = " Answer yes or no." if dataset == "avh" else " Answer only 'Yes' or 'No'. Do not include any explanation."
    comparison = json.loads(os.environ.get("MAD_FUSION_COMPARISON", "null"))
    reduction = comparison["attention_reduction"] if comparison else os.environ.get("MAD_ATTENTION_REDUCTION", "sum")
    if reduction not in {"sum", "mean"}:
        raise ValueError(reduction)
    variant = os.environ.get("MAD_ROUTING_VARIANT", "overlap")
    rule = json.loads(Path(os.environ["MAD_HEAD_RULE"]).read_text()) if variant == "head" else None
    rank = int(os.environ.get("RANK", 0))
    path = Path(directory) / f"{dataset}_weights_rank{rank}.jsonl"
    stream = None if comparison else path.open("w", encoding="utf-8", buffering=1)

    @torch.inference_mode()
    def decode(image_or_videos, instruct, model, tokenizer, gamma, max_new_tokens=256, add_prompt="", **kwargs):
        assert instruct.endswith(suffix)
        question = instruct.removesuffix(suffix)
        if comparison and comparison.get("evidence_instruction"):
            instruct = question + " " + comparison["evidence_instruction"] + suffix
        sources = comparison["weight_sources"] if comparison else ()
        first_prediction = comparison and comparison.get("attention_query") == "first_prediction"
        coeffs_known = not comparison and variant not in {"screen", "relative", "overlap", "head_screen", "head"}
        preset = routing_coefficients(variant, question, gamma, {}) if coeffs_known else None
        simple = simple_branch_coefficients(question) if comparison else {}
        fixed_only = comparison and all(f in simple for f in comparison["fusions"])
        if fixed_only:
            preset = tuple(any(simple[f][i] for f in comparison["fusions"]) for i in range(4))
        stats = {"question": question}
        weights = {}
        logits, caches = [], []
        joint_images = None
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
            if i == 0:
                joint_images = images
            if i == 0 and "original" in sources and not fixed_only:
                weights["original"] = modality_query_weights(model, tokenizer, instruct, add_prompt, images, ids)
            if i == 0 and "text_router" in sources:
                weights["text_router"] = modality_query_weights(model, tokenizer, question, add_prompt, None, ids)
            if i == 0 and ("attention" in sources or
                           not comparison and variant in {"overlap", "screen", "relative", "head_screen", "head"}):
                out, stats = joint_prefill(model, ids, mask, images, tokenizer, question, reduction,
                                           selected_head=rule["head"] if rule else None,
                                           first_prediction=first_prediction)
            elif i == 0 and comparison and comparison["fusions"] == ["equal_media_budget"]:
                out, media_lengths = equal_budget_prefill(model, tokenizer, ids, mask, images)
            elif i == 0 and "cosine" in sources:
                out, weights["cosine"], cosine_scores = cosine_prefill(model, tokenizer, question, ids, mask, images)
            else:
                out = model(ids, attention_mask=mask, images=images, use_cache=True, pad_token_id=tokenizer.eos_token_id)
            logits.append(out.logits[:, -1, :])
            caches.append(out.past_key_values)

        if comparison:
            token_cap = comparison.get("max_new_tokens", max_new_tokens)
            if token_cap > 1:
                caches = [cache if cache is None or isinstance(cache, tuple) else cache.to_legacy_cache() for cache in caches]
            if "attention" in sources:
                weights["attention"] = {name: stats[name] for name in ("w_a", "w_v", "w_av")}
            answers = {}
            generation = {}
            first_step = {}
            include_baseline = comparison.get("include_baseline", False)
            first_step_only = comparison.get("first_step_only", False)
            score_binary = include_baseline or first_step_only or comparison.get("first_step_binary_scores", False)
            if score_binary:
                labels = ("Yes", "No")
                token_ids = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
                if any(len(tokens) != 1 for tokens in token_ids) or token_ids[0] == token_ids[1]:
                    raise ValueError("Yes and No must be distinct single tokens")
                token_ids = [tokens[0] for tokens in token_ids]
            if include_baseline:
                answer, stop, scores = baseline_with_scores(
                    model, tokenizer, question, joint_images, ids.device, token_cap, token_ids,
                )
                answers["baseline"] = answer
                generation["baseline"] = stop
                first_step["baseline"] = dict(zip(labels, scores, strict=True))
            method_coefficients = {}
            joint_continuations = set()
            for source in sources:
                for fusion in comparison["fusions"]:
                    method_source = comparison.get("instruction_name", "grounded") if comparison.get("evidence_instruction") else source
                    key = f"{method_source}_{fusion}"
                    if "methods" in comparison and key not in comparison["methods"]:
                        continue
                    if fusion in simple:
                        coeffs = simple[fusion]
                    else:
                        coeffs = fusion_coefficients(fusion, gamma, **weights[source])
                    if score_binary:
                        scores = fuse_logits(logits, coeffs)[token_ids].float().tolist()
                        first_step[key] = dict(zip(labels, scores, strict=True))
                    if first_step_only:
                        continue
                    method_coefficients[key] = coeffs
                    if fusion == "joint_continuation":
                        joint_continuations.add(key)
            counters = dict(shared_forwards=0, independent_forwards=0)
            decoded = greedy_many(model, tokenizer, ids, logits, caches, method_coefficients, token_cap,
                                  joint_continuations, counters, comparison.get("stop_on_binary", False)) if method_coefficients else {}
            for key, generated in decoded.items():
                answers[key] = tokenizer.decode(generated, skip_special_tokens=True)
                generation[key] = {
                    "binary_stop": bool(comparison.get("stop_on_binary") and answers[key].strip().lower() in {"yes", "no"}),
                    "first_token_id": generated[0],
                    "first_token_logit": float(fuse_logits(logits, method_coefficients[key])[generated[0]]),
                    "token_count": len(generated),
                    "eos": generated[-1] == tokenizer.eos_token_id,
                }
            # The upstream evaluator gathers each packed prediction with its sample identity.
            packed = dict(answers=answers, weights=weights, generation=generation)
            if score_binary:
                packed["first_step_logits"] = first_step
            if comparison["fusions"] == ["equal_media_budget"]:
                packed["media_lengths"] = media_lengths
            if comparison.get("record_branch_tokens"):
                packed["branch_first_step"] = {}
                for branch, values in zip(("joint", "video", "audio", "question"), logits):
                    if values is None:
                        continue
                    values = values.squeeze(0)
                    first = int(values.argmax())
                    packed["branch_first_step"][branch] = {
                        "token_id": first, "text": tokenizer.decode([first], skip_special_tokens=True),
                        "token_logit": float(values[first]),
                        "binary_logits": dict(zip(labels, values[token_ids].float().tolist())),
                    }
            if len(method_coefficients) > 1:
                packed["continuation_compute"] = counters
            if "cosine" in sources:
                packed["cosine_similarities"] = dict(zip(("video", "audio"), cosine_scores))
            if first_prediction:
                packed["prediction_attention"] = stats
            return json.dumps(packed, ensure_ascii=False)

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
            coefficients = fusion_coefficients("mad", gamma, **{
                name: stats[name] for name in ("w_a", "w_v", "w_av")
            })
        else:
            coefficients = routing_coefficients(variant, question, gamma, stats)
        generated = greedy_decode(model, tokenizer, ids, logits, caches, coefficients, max_new_tokens)
        print(json.dumps(dict(stats, generated_tokens=len(generated))), file=stream)
        return tokenizer.decode(generated, skip_special_tokens=True)

    videollama2.mm_contrast_decode = decode
