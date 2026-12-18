# ConversationAwareASR · SmoothConv 双通道语音识别与话轮分类

给定一段时间对齐的双人音频，模型输出**目标说话人的转写**和**这句话的 Turn 类型**。每条样本只有一个目标说话人。另一路提供同一时间窗口内的对话信息。要分别识别两个人，需要交换目标通道，再推理一次。

本文覆盖 [数据构建](#数据构建)、[模型架构](#模型架构)、[训练流程](#训练流程) 和 [解码与评估](#解码与评估)。已有配对清单、特征和词表时，可直接从训练开始。

## 快速开始

以下命令在项目根目录运行。Windows 示例使用 PowerShell，跨行符是反引号。训练和解码均使用 `icefall` 环境。

```powershell
conda activate icefall
Set-Location D:\Program_moris\ASR\ConversationAwareASR
python -c "import torch, k2, lhotse, sentencepiece; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

已有数据时，用下面的命令启动单进程基线实验。这里选用预计算 Fbank、Zipformer、原生相对位置编码和 RNN-T + Turn 双任务。首次运行请使用新的实验目录。

```powershell
python dual_channel_asr_train.py `
  --smoothconv-fbank-dir dataprocessing/smoothconv_cuts/fbank `
  --lang dataprocessing/bpe --lang-type bpe `
  --encoder-type zipformer --positional-embedding relative `
  --use-raw-wav false --causal false `
  --world-size 1 --num-epochs 30 --start-epoch 1 `
  --base-lr 3e-4 --max-duration 60 --use-fp16 false `
  --exp-dir zipformer/exp
```

这里的 `60` 是每批音频的时长预算，单位为秒。根据显存调整。先验证代码而不启动训练，可运行文末的[测试命令](#测试与排查)。

## 数据构建

### v2 双轨连续会话

使用 `--cut-mode session` 为每个 WAV 保存一个完整会话。下面的命令复用本机旧清单中的数据根目录。请将输出放在原始语料目录外。

```powershell
$root = (Get-Content dataprocessing/smoothconv_cuts/prepare_summary.json -Raw | ConvertFrom-Json).data_dir
python -m dataprocessing.preparedata --data-dir $root --output-dir dataprocessing/floor_v2 --cut-mode session --delay-ms 160
python -m dataprocessing.train_bpe_model --lang-dir dataprocessing/bpe_v2 --transcript dataprocessing/floor_v2/session_train.txt --model-type bpe --vocab-size 5000 --floor-symbols
```

- 输入为同名 JSON/WAV 对，支持 SmoothConv 的 `instances` 和解包后的 DuplexConv `wavInfo` 或顶层 `asr`。先按文件名去掉 `_seg数字...` 后的会话 ID 划分，再筛选。路径中带 Bench 或 Benchmark 标识的评测集会跳过。使用前仍需隔离改名的评测样本并排查跨库重复音频。增删源文件可能改变划分，请保存 `session_summary.json` 中的分组。
- `sessions_{train,dev,test}.jsonl.gz` 每行包含可由 `lhotse.Recording.from_dict` 读取的 recording、按 A/B 排列的 tracks 和 asr_targets，以及按结束时间归约的参考 events。区间为左闭右开的整数毫秒。训练词表只读取训练集逐句文本。旧版单句训练器仍使用下方流程。
- `boundary`、`turn_ids`、`vad` 均为 [完整帧数, 2]，`vap` 为 [完整帧数]。步长 40 ms，-100 表示忽略。延迟只影响边界和 Turn 帧位置，默认 0 ms。无可靠 VAD 时屏蔽活动和未来标签。所有监督字段仅供计算目标或评估。
- 含脱敏区间的录音整条排除。SmoothConv 每轨需有一位已知说话人且两轨不同，未知说话人不计入身份集合。DuplexConv 排除句内明确标注多人的录音，句内身份无法确认整轨身份。汇总文件记录各场景统计、原始类别和筛除原因。

### 1. 从原始标注生成 Lhotse 清单

```mermaid
flowchart LR
    A["同名 JSON 与多通道 WAV"] --> B["按 conversation_id 划分数据"]
    B --> C["每条有效标注生成一个多通道 Cut"]
    C --> D["逐通道提取 80 维 Fbank"]
    D --> E["按 Cut ID 配对并筛选双人录音"]
    E --> F["训练集有效文本 → BPE 与 tokens"]
    E --> G["按目标方、对话方排列输入"]
    F --> H["ASR 与 Turn 联合训练"]
    G --> H
```

[preparedata.py](dataprocessing/preparedata.py) 递归查找 JSON，读取同目录、同文件名的 WAV。当前快照中可用 `edu_10_2ch/1765584008_IyT5DW2WMP_seg9_active.json` 对照原始标注。

以下是**从零构建**的命令。当前工作区已经有对应产物。要做第二套数据，请更换 `$Cuts` 和 `$Lang`，并在后续训练时传入新目录。

```powershell
$Data = Join-Path $HOME '.cache\huggingface\hub\datasets--qualialabsAI--SmoothConv\snapshots\cd74b4fca285a66d6ac8c16228d0953ff1e0cda2'
$Cuts = 'dataprocessing/smoothconv_cuts'
$Lang = 'dataprocessing/bpe'

python -m dataprocessing.preparedata `
  --data-dir $Data --output-dir $Cuts `
  --cut-mode multichannel --sampling-rate 16000 --text-mode raw `
  --dev-ratio 0.1 --test-ratio 0.1 --seed 42
```

- **数据划分**。从文件名中取第一个 `_seg数字` 之前的部分作为会话 ID。同一会话的不同片段始终进入同一个 split。约 8∶1∶1 的比例针对会话数，录音数和句子数会有所不同。
- **切分**。读取 `instances`，跳过 `sensitiveRedacted=true` 的区间。根据 `start`、`end` 和 `channelIndex` 建立监督，边界对齐到采样点。Recording 记录原始音频和延迟重采样操作。Cut 保留这段时间内的所有通道，监督只属于标注通道。
- **文本**。`raw` 保留原始标记。判断 `asr_valid` 时会先移除尖括号标签并清理首尾空白。因此只含 `<pause>` 的句子没有有效 ASR 监督，仍可贡献 Turn 损失。`plain` 会直接去掉标记，无法再从这些文本学习带停顿的转写。

### 2. 按物理通道提取 Fbank

```powershell
python -m dataprocessing.compute_fbank --manifest-dir $Cuts --splits train dev test
```

[compute_fbank.py](dataprocessing/compute_fbank.py) 对每个 Cut 解码一次音频，每个物理通道单独保存一份 `[T,80]` 特征和 MonoCut。各通道沿用相同的 Cut ID、起点和时长。仅目标通道保留 supervision。

```text
dataprocessing/
├── smoothconv_cuts/
│   ├── recordings_{train,dev,test}.jsonl.gz
│   ├── supervisions_{train,dev,test}.jsonl.gz
│   ├── smoothconv_cuts_{train,dev,test}.jsonl.gz
│   ├── speech_event_labels.json
│   ├── turn_labels.json
│   ├── prepare_summary.json
│   └── fbank/{train,dev,test}/
│       ├── channel_0.jsonl.gz
│       ├── channel_1.jsonl.gz
│       ├── channel_2.jsonl.gz、channel_3.jsonl.gz（有对应通道时）
│       └── feats…（实际特征存储）
└── bpe/
    ├── train_text.txt
    ├── bpe_5000.model、bpe_5000.vocab
    ├── bpe.model
    └── tokens.txt
```

只检查特征提取时，可额外指定 `--limit 100 --output-dir "$Cuts/fbank_smoke"`。截断的数据可能缺少某一方的说话人标注，无法保证通过后续双人筛选。特征脚本拒绝覆盖已有 split 目录。清单保存了音频和特征路径，迁移机器后需检查这些路径。

### 3. 双人筛选与标签

[load_smoothconv_dyads 和 SmoothConvDyadicDataset](data/dual_channel_datamodule.py) 负责配对。录音必须恰好有两个物理通道，每个通道各有一个已知说话人，两人的身份不同。统计时忽略空值和 `unknown`。配对时检查录音 ID、起始时间、时长、帧数和特征维度。

假设某句的 `target_channel=1`，物理通道 1 是目标方，物理通道 0 是对话方。DataModule 会将输入重排为 `[通道 1, 通道 0]`。**输入索引 0 始终代表当前目标方**。下一句若由另一人发言，输入顺序随之交换。

以下是字段示例，文本和标签用于说明数据格式。

```json
{
  "target_channel": 1,
  "raw_text": "我想<pause>再确认一下",
  "asr_valid": true,
  "turn": "complete",
  "turn_label_id": 1,
  "turn_labels": [0, 1, 0, 0],
  "turn_label_present": true,
  "speech_events": ["laugh"],
  "speech_event_labels": [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}
```

| 监督 | 训练时读取 | 缺失时的处理 |
|---|---|---|
| ASR | 目标 supervision 的文本及 `asr_valid` | 跳过该句的 ASR 损失 |
| Turn | `turn_label_id`，每句一个类别 | ID 为 `-100`，交叉熵忽略，`turn_labels` 全零 |
| Speech Event | 18 维 multi-hot，可同时标记多个事件 | `event_labels_present` 区分字段缺失与空列表 |

本次数据的 Turn 映射为 `backchannel=0`、`complete=1`、`incomplete=2`、`wait=3`。类别顺序以实际生成的两个标签 JSON 为准。**当前训练只优化 ASR 和 Turn**，Speech Event 向量保留在数据中。

### 4. 从训练集构建 BPE

```powershell
python -m dataprocessing.bpe_training_text `
  --fbank-dir "$Cuts/fbank" --output "$Lang/train_text.txt"

python -m dataprocessing.train_bpe_model `
  --lang-dir $Lang --transcript "$Lang/train_text.txt" `
  --model-type bpe --vocab-size 5000 --user-defined-symbol '<pause>'
```

[bpe_training_text.py](dataprocessing/bpe_training_text.py) 只导出双人训练集里 `asr_valid=true` 且非空的文本，每句一行。[train_bpe_model.py](dataprocessing/train_bpe_model.py) 默认训练 unigram，因此复现当前 BPE 时要显式指定 `--model-type bpe`。脚本同时生成 `bpe.model` 和 `tokens.txt`。当前训练和贪心解码无需额外构建词典或 LG 图。

| 特殊符号 | 当前 ID | 用途 |
|---|---:|---|
| `<blk>` | 0 | RNN-T / CTC 空白符 |
| `<sos/eos>` | 1 | 序列边界 |
| `<unk>` | 2 | 未知符号 |
| `<pause>` | 3 | 句内停顿，保留为一个独立 token |

导出脚本要求目标文本文件不存在。若同名 `bpe_5000.model` 已存在，训练脚本会跳过整个生成步骤。重新训练词表时请用新目录，并保存与每个实验配套的原始词表。即使两个词表大小相同，token ID 也可能不同。

### 5. 当前数据规模

下表依据本地 `prepare_summary.json`、`verification_report.json` 和三个 split 的 Cut 清单统计。全量共有 2,503 条录音、129,798 个 Cut，其中双通道录音 1,638 条、三通道 626 条、四通道 239 条。

| 阶段 | train | dev | test |
|---|---:|---:|---:|
| 全量录音 | 2,000 | 259 | 244 |
| 全量 Cut | 103,269 | 13,088 | 13,441 |
| 符合双人条件的录音 | 854 | 109 | 103 |
| 配对后的目标句 | 36,334 | 4,790 | 4,800 |
| 其中 ASR 有效 | 30,156 | 3,962 | 3,986 |
| 应用训练时长和标签过滤后 | 31,239 | 4,125 | — |

最后一行使用 `duration <= 30` 且至少一项监督有效的条件。训练和验证会应用该过滤，解码默认保留整个双人测试集。BPE 语料共 30,156 行。实际进入 ASR 损失的样本还需通过编码长度检查。

| 双人子集的 Turn 分布（时长过滤前） | train | dev | test |
|---|---:|---:|---:|
| backchannel | 3,149 | 389 | 424 |
| complete | 23,931 | 3,106 | 3,275 |
| incomplete | 4,010 | 612 | 500 |
| wait | 1 | 1 | 0 |
| 缺少 Turn | 5,243 | 682 | 601 |

`complete` 占多数，建议同时检查混淆矩阵中 `backchannel` 和 `incomplete` 的召回情况。测试集没有 `wait` 真值，无法据此估计该类召回率。

## 模型架构

```mermaid
flowchart TD
    FB["Fbank · B × 2 × T × 80"] --> CAT["按帧拼接为 160 维"] --> CONV["Conv2dSubsampling"]
    WAV["波形 · B × 2 × S"] --> CNN["共享七层 Conv1d + LayerNorm"] --> PROJ["拼接两路 512 维表示并线性投影"]
    CONV --> ENC["Zipformer2 或 Zapformer"]
    PROJ --> ENC
    ENC --> H["联合声学表示 H · B × T' × D"]
    H --> EXP["两个独立 MLP Expert"]
    H --> SEL["逐帧 Softmax 选择器"]
    EXP --> MIX["加权求和 + 残差归一化"]
    SEL --> MIX
    EXP --> CROSS["双向 Cross Attention"]
    H --> FUSE["三路拼接 → MLP → 残差归一化"]
    MIX --> FUSE
    CROSS --> FUSE
    FUSE --> ASR["RNN-T 或 CTC → 目标文本"]
    FUSE --> POOL["有效帧均值池化 → MLP → Turn"]
```

### 前端与 Encoder

`B` 是批大小，`S` 是采样点数，`T` 是 Fbank 帧数，`T'` 是最终编码帧数。两个前端都在 Encoder 前融合双方信息。

| 输入 | 前端处理 | 默认时间分辨率 |
|---|---|---|
| [Fbank](model/dual_model.py) | 两路沿特征维拼接，卷积下采样。少于 9 帧时补齐 | 前端约 50 帧/秒，Encoder 输出约 25 帧/秒 |
| [WAV](model/dual_model_wav.py) | 共享卷积提取器，每通道 512 维，按目标方在前拼成 1024 维后投影 | 16 kHz 下感受野 400 个采样点、步长 320，Encoder 输出约 25 帧/秒 |

WAV 模式仍读取配对清单中的录音路径、边界和标签，直接从原始音频切片。它跳过预计算特征值与 SpecAugment。卷积提取器从头训练，默认梯度倍率为 0.1。Fbank 模式训练时默认对拼接后的特征做 SpecAugment，使两路共享时间变换。

[Encoder 工厂](model/encoders/factory.py) 根据[配置](model/encoders/config.py) 同时建立前端、Encoder 并确定任务头的输入维度。

| 配置 | [Zipformer2](model/encoders/zipformer/zipformer.py) | [Zapformer](model/encoders/zapformer/zapformer.py) |
|---|---|---|
| 每个 stack 的层数 | 2, 2, 3, 4, 3, 2 | 6, 8, 20, 8 |
| 内部下采样因子 | 1, 2, 4, 8, 4, 2 | 1, 2, 4, 2 |
| 各 stack 宽度 | 192, 256, 384, 512, 384, 256 | 320, 512, 768, 512 |
| 默认输出宽度 D | 512 | 768 |
| Fbank 基线整模参数量，约 | 8,053 万 | 2.44 亿 |

参数量对应原生相对位置编码、5,000 词表、RNN-T 和四类 Turn。改变宽度、前端或任务头会影响参数量。Zapformer 的输出宽度为 `2 × base_dim × embed_multiple`，默认 `2 × 64 × 6`。

### 位置编码与对话融合

`--positional-embedding` 从三种互斥方案中选择一种。新方案调用 [position_embedding.py](model/position_embedding.py) 并关闭原生相对位置打分。

| 选项 | 加入位置 |
|---|---|
| `relative` | 默认，保留各 Encoder 自带的相对位置分数 |
| `rope` | 每层自注意力计算点积前旋转 Q/K，V 保持原样 |
| `absolute` | 前端输出进入第一层 Encoder 前加一次正弦余弦编码 |

新方案的 `--position-base` 默认为 10000。RoPE 的 `--partial-rotary-factor` 默认为 1，设为 0.5 时旋转每个 Q/K 头的前一半维度，向下取偶数。

[dual_model.py](model/dual_model.py) 的 `fuse_encoder_outputs` 负责以下步骤，WAV 模型继承同一实现。

1. **逐帧选择**。两个 MLP 分别从 H 生成 E₀ 和 E₁。线性层与 Softmax 为每一帧生成权重。选择结果为 `LayerNorm(H + w₀E₀ + w₁E₁)`。
2. **交互建模**。E₀ 查询 E₁，再由 E₁ 查询 E₀。两个方向的结果拼接、投影，并与两个 Expert 的均值做残差融合。**两个 Expert 都来自 H，没有直接绑定两个物理说话人**。目标身份由输入顺序和监督指定。
3. **联合表示**。将 H、选择结果和交互结果拼接为 `3D`，经 MLP 压回 `D`，与 H 残差相加并归一化，屏蔽补齐帧。
4. **两个任务头**。ASR 默认读取融合后的整个序列。Turn 只对有效帧求均值，经过 MLP 输出每句一个 `[4]` logits 向量。分类只使用声学表示，无需先生成转写。

## 训练流程

### 启动与切换实验

[dual_channel_asr_train.py](dual_channel_asr_train.py) 是双通道训练入口。[scripts/dual_channel_asr_train.sh](scripts/dual_channel_asr_train.sh) 当前配置为 4 卡、30 轮、FP16、非因果 Zipformer，学习率 `3e-4`，每批时长预算 1,000 秒。多进程训练使用 NCCL。Windows 本地或单设备调试可用顶部的单进程命令。

以下 Bash 命令会覆盖脚本中的同名参数。每个实验显式使用独立 `--exp-dir`，避免覆盖已有权重。

```bash
# 当前脚本配置，运行前确认可见 GPU 数量与显存
bash scripts/dual_channel_asr_train.sh

# 单卡，Zapformer + Fbank + 部分 RoPE
bash scripts/dual_channel_asr_train.sh \
  --world-size 1 --max-duration 40 \
  --encoder-type zapformer --positional-embedding rope \
  --partial-rotary-factor 0.5 --exp-dir exp/zap_fbank_rope

# 单卡，Zipformer + WAV + 绝对位置编码
bash scripts/dual_channel_asr_train.sh \
  --world-size 1 --max-duration 30 --use-raw-wav true \
  --positional-embedding absolute --exp-dir exp/zip_wav_absolute

# 单卡，因果 Fbank Encoder，供缓存式分块解码
bash scripts/dual_channel_asr_train.sh \
  --world-size 1 --max-duration 60 --causal true \
  --chunk-size 32 --left-context-frames 256 --exp-dir exp/zip_causal
```

脚本显式指定 `--exp-dir zipformer/exp`。直接运行 Python 并省略 `--exp-dir` 时，默认目录从 `exp_smoothconv_dual` 开始，按配置追加 Encoder、WAV 和位置编码后缀。Python 入口的默认学习率是 `0.015`，复现实验时应显式传入脚本的 `--base-lr 3e-4`。

### 一次训练迭代

1. 加载配对清单，筛掉超过 `--max-cut-duration`（默认 30 秒）或两个任务都没有监督的句子。保留短附和。按时长动态分桶采样，通过 Cut ID 取另一通道。
2. 将有效转写编码为 BPE ID，构造 k2 RaggedTensor。一次前向传播得到联合序列和每句的 Turn logits。
3. Turn 对整批计算交叉熵，忽略 `-100`。ASR 单独筛选有效、非空且编码帧数足够的目标。开启 CTC 时，相邻重复 token 每对还需一个额外帧。因此没有有效转写的句子仍可训练分类器。
4. 按权重合并损失，反向传播，使用 AdamW 更新参数，Eden 调整学习率。支持 CUDA 混合精度。验证时关闭数据增强，按有效 Turn 数统计准确率。

总损失按以下形式组合，未开启的项省略。

```text
L = w_simple × L_simple_RNNT + w_pruned × L_pruned_RNNT
  + w_ctc × L_CTC + w_turn × L_Turn
```

| 任务 | 控制参数 | 默认行为 |
|---|---|---|
| RNN-T | `--use-transducer true` | 前 2,000 步 simple 权重从 1 降至 0.5，pruned 权重从 0.1 升至 1 |
| CTC | `--use-ctc true` | 默认关闭。联合训练权重 0.2。若同时指定 `--use-transducer false`，CTC 权重为 1 |
| Turn | `--turn-loss-scale 1.0` | 单标签交叉熵求和，要求权重大于 0 |
| Zapformer 内部辅助梯度 | `--aux-loss-scale 0.05` | 在反向传播中注入，超过 2,000 步后倍率降至原来的四分之一 |

### 保存与恢复

实验目录下的 `epoch-N.pt` 保存模型、训练配置、优化器和调度器等状态。训练循环会在验证间隔或轮末验证，并维护 `best-train-loss.pt` 和 `best-valid-loss.pt`。最佳验证损失与最低 WER 或最高 Turn 准确率可能对应不同轮次。

```bash
# 从 zipformer/exp/epoch-10.pt 恢复，继续到第 30 轮
bash scripts/dual_channel_asr_train.sh --exp-dir zipformer/exp --start-epoch 11 --num-epochs 30
```

续训需保留原实验的模型、位置编码、词表和输入配置。当前配对采样器只支持按轮恢复，不能使用 `--start-batch` 精确恢复到轮内某一批。

## 解码与评估

[离线解码](dual_decode.py) 和 [流式解码](dual_streaming_decode.py) 都从双通道训练检查点恢复配置。以下命令要求对应实验已生成检查点。省略 `--epoch` 时自动选择目录中编号最大的轮次。

```powershell
# 先检查 dev 前 10 条
python dual_decode.py --exp-dir zipformer/exp --split dev --limit 10

# 测试集，平均第 26 至 30 轮的模型参数
python dual_decode.py --exp-dir zipformer/exp --epoch 30 --avg 5 --split test

# 单段双声道文件，识别物理通道 1
python dual_decode.py --checkpoint zipformer/exp/best-valid-loss.pt --wav example.wav --target-channel 1

# 因果 Fbank 模型，缓存分块推理
python dual_streaming_decode.py --exp-dir exp/zip_causal --split test `
  --stream-mode cached --chunk-size 32 --left-context-frames 256
```

RNN-T 支持 `greedy_search` 和 `modified_beam_search`，训练过 CTC 头时也可用 `--decoding-method ctc`。单文件模式将整段视作一个标注区间，输出一个 Turn 预测。长对话需要先确定目标说话人及句子边界。

流式脚本按输入前缀模拟数据到达。`auto` 对因果 Fbank 模型复用前端和 Encoder 缓存，对 WAV 或非因果模型重算当前前缀。默认前端约 50 帧/秒，32 帧约为 640 毫秒，算法还有前端上下文和计算开销。双向 Cross Attention 会重新融合已收到的历史，Turn 也按当前前缀池化，因此中间结果可以修订。只需要最终结果时加 `--final-only`。

默认结果位于检查点所在目录的 `offline/` 或 `streaming/` 子目录。也可用 `--output-dir` 指定独立路径。

| 文件 | 如何读取 |
|---|---|
| `predictions.jsonl` | 每行含 `id`、`target_channel`、`text`、`turn`、`turn_probabilities` 和 `final`。流式统计只使用 `final=true` |
| `metrics.json` | `wer_percent` 为百分数，`turn_accuracy` 为 0 到 1 的比例。混淆矩阵外层是真值，内层是预测。无参考标签时对应指标为 null |

**中文评估注意事项**。当前 WER 使用空白切词。无空格的中文整句可能只计为一个词，因此该数值不能解释为字错误率 CER。比较中文 ASR 实验前，应统一分词、标点和 `<pause>` 的计分规则。

## 测试与排查

```powershell
python -m unittest model.test_position_embedding
python -m model.encoders.test_dual_encoders
python -m unittest test_dual_decode
```

这些测试覆盖位置编码、两种前端与 Encoder 的联合训练、短句、缓存及解码文件输出。使用小模型验证计算流程，识别效果需要用正式训练权重评估。

| 现象 | 优先检查 |
|---|---|
| 找不到配对通道或样本数过少 | 确认使用 `multichannel`，检查两个通道清单是否来自同一轮构建，是否只生成了少量试跑样本 |
| WAV 模式仍要求 Fbank 目录 | 该目录提供通道清单。继续检查清单中的原始 WAV 路径和采样率 |
| 显存不足 | 先降低 `--max-duration`，再检查最长句、Encoder 规模和输入模式。切换到 Zapformer 时重新测量 |
| 恢复权重时报维度不匹配 | 核对词表、Encoder、前端、位置编码和 Turn 类别映射，确认实验目录正确 |
| 缓存解码无法启动 | 仅因果 Fbank 模型支持 `cached`。其他配置使用 `auto` 或 `prefix` |
