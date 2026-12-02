# MAD 多模态幻觉复现

使用 VideoLLaMA2.1-7B-AV 复现 Chung 等人的 Modality-Adaptive Decoding。原始推理入口和评分脚本固定在上游提交 `e6f5072`。克隆时使用 `git clone --recurse-submodules https://github.com/Eric-Arya/mad_mllm.git`。[论文](https://arxiv.org/abs/2601.21181) · [上游代码](https://github.com/top-yun/MAD/tree/e6f5072)

| 评测集 | 题数 | Baseline | 原始 MAD |
|---|---:|---:|---:|
| AVHBench 小档 | 200 | 145/200（72.5%） | 149/200（74.5%） |
| CMM 小档 | 240 | 169/240（70.4%） | 191/240（79.6%） |

另在 AVHBench 上尝试用题面或内部注意力代替模态询问。独立视频复核中，原始 MAD、题面路由和单头注意力路由分别答对 160、154 和 150 题，共 200 题。[复现报告](experiments/runs/2026-11-29_videollama2_av_small/results.html) · [路由实验与配对结果](experiments/runs/routing_iteration/results.html)

## 数据集如何划分

按题抽样。原始标注的顺序决定随机抽样的索引，候选题必须有对应视频。AVHBench 仅取两种幻觉检测任务，按官方标注题数 2290 ∶ 1136 分配两个方向。CMM 仅取 `over-reliance_unimodal_priors` 下表中三个子类。下表每格按 **Yes / No** 给出实际题数。

| 数据集与方向 | 大档 | 小档（开发集） | 独立复核集 |
|---|---:|---:|---:|
| AVHBench · 视频诱发音频幻觉 | 268 / 267 | 67 / 67 | 67 / 67 |
| AVHBench · 音频诱发视频幻觉 | 132 / 133 | 33 / 33 | 33 / 33 |
| CMM · overrely_visual_ignore_audio | 100 / 100 | 40 / 40 | — |
| CMM · overrely_audio_ignore_visual | 100 / 100 | 40 / 40 | — |
| CMM · overrely_language_ignore_visual | 100 / 100 | 40 / 40 | — |

大、小档使用种子 42。两个数据集各自初始化 Python 随机数生成器，按“任务 × 答案”分层无放回抽出大档，再取各层抽样序列的前若干题组成小档，最后恢复原始标注顺序。因此，小档完全包含在大档中。[大档清单](splits/large) · [小档清单](splits/small)

AVHBench 独立复核从大档排除小档的全部 186 个视频 ID，再用种子 1729 分层无放回抽样，各层题数与小档相同。复核集覆盖 182 个视频，与开发集的视频交集为零。[独立复核清单](splits/routing_holdout/AVHBench/QA.json)

## 复建数据与运行评测

将官方解压数据放在同一目录下的 `AVHBench/` 和 `CMM/`。划分脚本使用 Python 标准库，并通过 FFmpeg 提取评测所需的 WAV。指定一个尚未创建的输出目录。

```bash
python experiments/prepare_subsets.py --dataset-root /workspace/xcy/dataset \
  --output /workspace/xcy/dataset/MAD --seed 42 --holdout-seed 1729
```

按上游 VideoLLaMA2 环境安装推理依赖，准备模型和配套编码器。下面以 AVHBench 的原始 MAD 为例，GPU 编号按运行时空闲设备填写。Baseline 使用 `--method baseline`，CMM 使用 `--dataset cmm`。实验采用 batch size 1、0 个数据加载 worker 和 MAD γ=2.5。[评测入口](experiments/run_small_eval.py) · [路由实现](experiments/attention_overlap.py) · [划分脚本](experiments/prepare_subsets.py)

```bash
python experiments/run_small_eval.py --dataset avh --method mad \
  --model /workspace/models/VideoLLaMA2.1-7B-AV --subset /workspace/xcy/dataset/MAD/small \
  --run-dir experiments/runs/new_small --gpus 0,1
```

## 单分支与双分支简化

单分支在听觉题只使用音频，其余题使用完整音视频。双分支把完整音视频的 logits 与目标模态的 logits 等权相加。两个模型共用题面关键词规则。

### VideoLLaMA2.1-7B-AV

`two_simplifications` 在同一批题上评测两种方法。使用 `single_listening` 或 `joint_plus_target` 可分别运行。以下命令跑 AVHBench 开发集。将 `small` 换成 `routing_holdout` 可跑验证集。用 `--dataset cmm --subset /workspace/xcy/dataset/MAD/large` 可跑 CMM 600 题。每次指定独立的输出目录，GPU 编号按空闲设备填写。

```bash
python experiments/run_small_eval.py --dataset avh --method mad \
  --subset /workspace/xcy/dataset/MAD/small --gpus 0,1 \
  --fusion-config experiments/mad_fusion.yaml --fusion-profile two_simplifications \
  --run-dir experiments/runs/videollama_simplifications/dev
```

AVHBench 的 `prediction` 字段和 CMM 的 `pred` 字段保存两种方法的完整回答及首步 Yes/No logits。CMM 原评分使用上游评分脚本，分别取 `answers` 中的 `original_listen_audio_else_joint` 和 `original_joint_target_sum`。

### Qwen2.5-Omni-7B

按[配置](experiments/runs/qwen25_omni_7b/config.yaml)准备权重与依赖。以下以 GPU 0、1 空闲为例。两路分别处理偶数和奇数索引，`accuracy` 合并评测 AVHBench 400 题和 CMM 600 题。计时也可在相同设置下补跑，每种方法在同一批 CMM 100 题上独立计时。

```bash
python experiments/cmm_speed.py experiments/runs/cmm_speed_100
for phase in accuracy speed; do
  CUDA_VISIBLE_DEVICES=0 python experiments/qwen_omni_eval.py "$phase" --rank 0 &
  rank0_pid=$!
  CUDA_VISIBLE_DEVICES=1 python experiments/qwen_omni_eval.py "$phase" --rank 1
  wait "$rank0_pid"
done
python experiments/qwen_omni_eval.py report
```
