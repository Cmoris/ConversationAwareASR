# ConversationAwareASR · 双通道语音识别与话轮分类

双通道 v3 使用共享的 Zipformer 或 Zapformer 编码器，两轨各自保留声学表示和 RNN-T 解码前缀。交互分支负责事件门控、四类 Turn 和事件级 Floor。训练继续使用现有双轨清单、Fbank 和词表。

本文覆盖 [数据构建](#数据构建)、[模型架构](#模型架构)、[训练流程](#训练流程) 和 [解码与评估](#解码与评估)。已有整段 Fbank、VAD 清单和词表时，可直接从训练开始。

## 快速开始

以下命令在项目根目录运行。Windows 示例使用 PowerShell，跨行符是反引号。训练和解码均使用 `icefall` 环境。

```powershell
conda activate icefall
Set-Location D:\Program_moris\ASR\ConversationAwareASR
python -c "import torch, k2, lhotse, sentencepiece; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

已有数据时，用下面的命令启动单进程基线实验。这里选用预计算 Fbank、Zipformer、原生相对位置编码，联合训练带标记的 RNN-T 和 Floor。首次运行请使用新的实验目录。数据或词表重建后，旧检查点不再兼容。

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

### 1. 从原始标注生成 Lhotse 清单

```mermaid
flowchart LR
    A["同名 JSON 与多通道 WAV"] --> B["按 conversation_id 划分数据"]
    B --> C["Recording、Supervision 与录音级 VAD 清单"]
    C --> D["每条录音逐通道提取整段 80 维 Fbank"]
    D --> E["筛选双人录音，加载时滑窗切分"]
    D --> F["训练集逐段文本 + 话轮标记 → BPE"]
    E --> G["两轨拼接转写、Floor"]
    F --> H["联合训练"]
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

- **数据划分**。从文件名中取第一个 `_seg数字` 之前的部分作为 SmoothConv 会话 ID。同一会话的不同片段始终进入同一个 split。划分按会话数计算。会话数足够时，为每个比例为正的 split 至少分配一个会话，三个会话按默认比例各分到一个 split。
- **切分**。读取 `instances`，跳过 `sensitiveRedacted=true` 的区间。根据 `start`、`end` 和 `channelIndex` 建立监督，边界对齐到采样点。Recording 记录原始音频和延迟重采样操作。Cut 保留这段时间内的所有通道，监督只属于标注通道。
- **文本**。`raw` 保留原始标记。判断 `asr_valid` 时会先移除尖括号标签并清理首尾空白。只含 `<pause>` 的段没有有效文本，但有 Turn 时仍以标记进入转写。`plain` 会直接去掉标记，无法再从这些文本学习带停顿的转写。
- **双轨活动标注**。SmoothConv 和 DuplexConv 的物理双轨录音生成 `vad_{train,dev,test}.jsonl.gz`，按 `recording_id` 保存 `vad_100hz`，形状 `[T,2]`，未知区间为 `-100`。模型不预测 VAD 或 VAP。窗口加载器只用这份清单定位未标注的语音，据此屏蔽 ASR 目标并选择窗口边界，单段加载器（`--sample-unit segment`）不读取它。

没有任何可用片段的录音会记录警告并跳过。默认用人工片段生成粗粒度 VAD，未覆盖和脱敏区间记为 `-100`。确认语音标注完整时可加 `--assume-annotated-gaps-silent`。安装 `silero-vad` 后可用 `--refine-vad-with-silero` 逐轨细化，两种选项互斥。也可以用 [annotate_vad_vap.py](dataprocessing/annotate_vad_vap.py) 单独查看一对 WAV/JSON 的标注。

```powershell
python -m dataprocessing.annotate_vad_vap --annotation example.json --output activity.json
```

DuplexConv 从 `json/` 和 `audios/` 下的同名文件构建双轨数据。Turn 来自 `state`，录音级说话人优先取 `speakerGlobal.byChannel`。活动标签优先使用原始帧级 VAD，缺失时使用逐轨说话人时间段，并补入未覆盖的 ASR 发声与附和。[数据构造脚本](scripts/prepare_duplexconv_data.sh) 支持通过环境变量设置 `DATA_DIR`、`CUTS_DIR` 和 `LANG_DIR`。设置 `SMOOTHCONV_CUTS_DIR` 可把 SmoothConv 的训练文本加入共享 BPE。DuplexConv 与 SmoothConv 共用特征和 BPE 导出脚本，切换到窗口数据后两者都需要重建。

### 2. 按物理通道提取整段 Fbank

```powershell
python -m dataprocessing.compute_fbank --manifest-dir $Cuts --splits train dev test
```

[compute_fbank.py](dataprocessing/compute_fbank.py) 从 `recordings_{split}` 和 `supervisions_{split}` 为每条录音建立一个覆盖全长的多通道 Cut，解码一次音频，每个物理通道单独保存一份整段 `[T,80]` 特征和 MonoCut。各通道沿用相同的 Cut ID，并带上本通道的全部 supervision。窗口在训练加载时再切分，不会重复提取特征。

```text
dataprocessing/
├── smoothconv_cuts/
│   ├── recordings_{train,dev,test}.jsonl.gz
│   ├── supervisions_{train,dev,test}.jsonl.gz
│   ├── vad_{train,dev,test}.jsonl.gz
│   ├── smoothconv_cuts_{train,dev,test}.jsonl.gz（句级 Cut，训练不再使用）
│   ├── speech_event_labels.json
│   ├── turn_labels.json
│   ├── prepare_summary.json
│   └── fbank/{train,dev,test}/
│       ├── channel_0.jsonl.gz（每条录音一个整段 Cut）
│       ├── channel_1.jsonl.gz
│       ├── channel_2.jsonl.gz、channel_3.jsonl.gz（有对应通道时）
│       └── feats…（实际特征存储）
└── bpe/
    ├── train_text.txt
    ├── bpe_5000.model、bpe_5000.vocab
    ├── bpe.model
    └── tokens.txt
```

只检查特征提取时，可额外指定 `--limit 20 --output-dir /tmp/fbank_smoke`。截断的数据可能缺少某一方的说话人标注，无法保证通过后续双人筛选。特征脚本拒绝覆盖已有输出目录，重建前需先移走旧的 `fbank/`。清单保存了音频和特征路径，迁移机器后需检查这些路径。

### 3. 双人筛选与滑窗

[load_smoothconv_windows](data/dual_channel_datamodule.py) 读取两个通道的整段 Cut，并由 `SmoothConvWindowDataset` 组批。录音必须恰好有两个物理通道，每个通道各有一个已知说话人，两人的身份不同。统计时忽略空值和 `unknown`。两通道的帧数必须一致。

每条录音按 `--window-duration 20` 秒、`--window-hop 10` 秒滑窗。窗口边界若落在任一轨的发声段（含脱敏或未标注的语音）内，会在 `--window-snap 2` 秒范围内移到相邻静音处，因此窗口实际时长约 18 到 22 秒，录音末尾的窗口可能更短。窗口 ID 形如 `{recording_id}/{start:.2f}-{end:.2f}`。

每轨的转写目标由完整落在窗口内的段按时间顺序拼接而成，每段之后接一个标记：

```text
这个<incomplete>B C 是多少<complete>人家说了 B C 是多少你就不要说 B C 了<complete>
```

| 标记 | 含义 |
|---|---|
| `<backchannel>`、`<complete>`、`<incomplete>`、`<wait>` | 该段的 Turn 类别 |
| `<seg>` | 段有有效文本但缺少 Turn |
| `<pause>` | 段内停顿，来自原始文本 |

既无有效文本也无 Turn 的段不进入转写。窗口内没有段时转写为空串，仍作为有效目标训练。

| 监督 | 训练时读取 | 失效时的处理 |
|---|---|---|
| ASR | 两轨各自的 `lane_text`，`asr_valid[B,2]` | 若有段跨越窗口边界，或窗口内存在本轨段无法解释的 `-100` 区间（如脱敏语音），该轨在此窗口的 ASR 损失被屏蔽 |
| Floor | `floor_labels[B,2,U]` | 非事件帧、未知持有者、冲突和补齐帧使用 `-100` |

DataModule 始终按 `[通道 0, 通道 1]` 排列输入，`lane_text` 按 `b0c0, b0c1, b1c0, …` 排列。`floor_labels` 保持两轨的物理顺序，0 表示本轨，1 表示对方。

Turn 类别在 [preparedata.py](dataprocessing/preparedata.py) 的 `TURN_CLASSES` 中写死为 `backchannel`、`complete`、`incomplete`、`wait`，`LANE_TAGS` 由此生成，SmoothConv 与 DuplexConv 共用。遇到未知类别时构建直接报错。

查看实际窗口和标签：

```bash
python -m data.test_dual_channel_datamodule --smoothconv-fbank-dir dataprocessing/smoothconv_cuts/fbank \
  --split dev --num-batches 1 --max-samples 2 --max-duration 60 --num-workers 0 \
  --return-cuts true --with-activity true
```

### 4. 从训练集构建 BPE

```powershell
python -m dataprocessing.bpe_training_text `
  --fbank-dir "$Cuts/fbank" --output "$Lang/train_text.txt"

python -m dataprocessing.train_bpe_model `
  --lang-dir $Lang --transcript "$Lang/train_text.txt" `
  --model-type bpe --vocab-size 5000 `
  --user-defined-symbol '<pause>' --user-defined-symbol '<backchannel>' `
  --user-defined-symbol '<complete>' --user-defined-symbol '<incomplete>' `
  --user-defined-symbol '<wait>' --user-defined-symbol '<seg>'
```

[bpe_training_text.py](dataprocessing/bpe_training_text.py) 从整段 Fbank 清单中导出双人训练集的每个段，格式与训练转写一致（文本加标记），每段一行。所有标记都须作为 `--user-defined-symbol` 传入，保证各自是一个独立 token。[train_bpe_model.py](dataprocessing/train_bpe_model.py) 默认训练 unigram，因此复现当前 BPE 时要显式指定 `--model-type bpe`。脚本同时生成 `bpe.model` 和 `tokens.txt`。当前训练和贪心解码无需额外构建词典或 LG 图。

| 特殊符号 | 当前 ID | 用途 |
|---|---:|---|
| `<blk>` | 0 | RNN-T / CTC 空白符 |
| `<sos/eos>` | 1 | 序列边界 |
| `<unk>` | 2 | 未知符号 |
| `<pause>` | 3 | 段内停顿 |
| `<backchannel>` … `<seg>` | 4–8 | 段尾话轮标记，按传参顺序分配 |

导出脚本要求目标文本文件不存在。若同名 `bpe_5000.model` 已存在，训练脚本会跳过整个生成步骤。重新训练词表时请用新目录，并保存与每个实验配套的原始词表。即使两个词表大小相同，token ID 也可能不同。

### 5. 当前数据规模

下表为 SmoothConv 改用窗口数据之前的句级历史统计，依据本地 `prepare_summary.json`、`verification_report.json` 和三个 split 的 Cut 清单统计。全量共有 2,503 条录音、129,798 个 Cut，其中双通道录音 1,638 条、三通道 626 条、四通道 239 条。录音数和段数仍可参考；窗口数和被屏蔽的轨数在加载时打印到日志（`SmoothConv {split}: N two-speaker recordings, M windows, ASR masked lanes [a, b]`）。

| 阶段 | train | dev | test |
|---|---:|---:|---:|
| 全量录音 | 2,000 | 259 | 244 |
| 全量 Cut | 103,269 | 13,088 | 13,441 |
| 符合双人条件的录音 | 854 | 109 | 103 |
| 配对后的目标句 | 36,334 | 4,790 | 4,800 |
| 其中 ASR 有效 | 30,156 | 3,962 | 3,986 |

| 双人子集的段级 Turn 分布 | train | dev | test |
|---|---:|---:|---:|
| backchannel | 3,149 | 389 | 424 |
| complete | 23,931 | 3,106 | 3,275 |
| incomplete | 4,010 | 612 | 500 |
| wait | 1 | 1 | 0 |
| 缺少 Turn（`<seg>` 或不进入转写） | 5,243 | 682 | 601 |

`complete` 占多数，标记错误率之外建议人工检查 `backchannel` 和 `incomplete` 标记的漏检情况。`wait` 几乎没有样本。

## 模型架构

```mermaid
flowchart TD
    FB["Fbank · B × 2 × T × 80"] --> LANE["两通道展开为 2B 条"] --> CONV["Conv2dSubsampling"]
    WAV["波形 · B × 2 × S"] --> CNN["共享七层 Conv1d + LayerNorm"] --> PROJ["每通道线性投影"]
    CONV --> ENC["共享 Zipformer2 或 Zapformer"]
    PROJ --> ENC
    ENC --> H["声学表示 H · B × 2 × U × D（25 Hz）"]
    H --> LOC["CrossChannelInteraction：因果自注意力 + 对方轨交叉注意力，左上下文 200 帧"]
    LOC --> Z["LayerNorm → 交互表示 Z · B × 2 × U × D"]
    H --> TEXT["RNN-T Joiner 或 CTC 头：文字与 blank 分布"]
    PRED["预测网络：本轨已输出的 Token"] --> TEXT
    H --> EVT["事件表示：Linear(本轨 H ⊕ 本轨 Z)"]
    Z --> EVT
    PRED -->|"仅 RNN-T"| EVT
    EVT --> GATE["事件门控 g · 1 维"]
    EVT --> TURN["Turn 头 · 4 类"]
    TEXT -->|"× (1 − g)"| OUT["逐轨 Token 分布：文字、blank、四类 Turn"]
    GATE --> OUT
    TURN -->|"× g"| OUT
    Z --> FLOOR["Floor 头：Linear(本轨 Z ⊕ 对方 Z) · B × 2 × U × 2"]
```

两轨共享全部权重。各输出的输入和监督方式如下。

| 输出 | 读取的表示 | 监督 |
|---|---|---|
| 文字、blank | 本轨 H，RNN-T 另读预测网络 | RNN-T 和/或 CTC |
| 事件门控 g、四类 Turn | 本轨 H 和 Z，RNN-T 另读预测网络投影 | 没有单独损失。Turn 标记在转写序列中，随 pruned RNN-T 和 CTC 训练 |
| Floor（自己 / 对方） | 本轨 Z 和对方 Z | 有标注事件帧上的交叉熵 |

### 前端与 Encoder

`B` 是批大小，`S` 是采样点数，`T` 是 Fbank 帧数，`U` 是最终编码帧数。两个通道作为 2B 条序列分别编码，在 Encoder 之后才融合。

| 输入 | 前端处理 | 默认时间分辨率 |
|---|---|---|
| [Fbank](model/dual_model.py) | 每通道 80 维，卷积下采样。少于 9 帧时补齐 | 前端约 50 帧/秒，Encoder 输出约 25 帧/秒 |
| [WAV](model/dual_model_wav.py) | 共享卷积提取器，每通道 512 维，逐通道投影 | 16 kHz 下感受野 400 个采样点、步长 320，Encoder 输出约 25 帧/秒 |

WAV 模式仍读取窗口清单中的录音路径、窗口边界和标签，直接从原始音频切片。它跳过预计算特征值与 SpecAugment。卷积提取器从头训练，默认梯度倍率为 0.1。Fbank 模式训练时默认对拼接后的特征做 SpecAugment，使两路共享时间变换。

[Encoder 工厂](model/encoders/factory.py) 根据[配置](model/encoders/config.py) 同时建立前端、Encoder 并确定任务头的输入维度。

| 配置 | Zipformer2 代码默认（M） | Zipformer2 参考配置（L） | [Zapformer](model/encoders/zapformer/zapformer.py) 默认 |
|---|---|---|---|
| 每个 stack 的层数 `--num-encoder-layers` | 2, 2, 3, 4, 3, 2 | 2, 2, 4, 5, 4, 2 | 6, 8, 20, 8 |
| 内部下采样因子 `--downsampling-factor` | 1, 2, 4, 8, 4, 2 | 同左 | 1, 2, 4, 2 |
| 各 stack 宽度 `--encoder-dim` | 192, 256, 384, 512, 384, 256 | 192, 256, 512, 768, 512, 256 | 320, 512, 768, 512 |
| 前馈宽度 `--feedforward-dim` | 512, 768, 1024, 1536, 1024, 768 | 512, 768, 1536, 2048, 1536, 768 | 由 `--feedforward-multiple` 决定 |
| `--encoder-unmasked-dim` | 192, 192, 256, 256, 256, 192 | 192, 192, 256, 320, 256, 192 | — |
| 输出宽度 D（各 stack 宽度最大值） | 512 | 768 | 768 |
| 前端 + Encoder 参数量，约 | 6,460 万 | 1.48 亿 | 2.19 亿 |

[Zipformer2](model/encoders/zipformer/zipformer.py) 的 M 配置是代码中的默认值，L 配置见上表。[Zipformer 训练脚本](scripts/dual_channel_asr_train_zipformer.sh) 使用 M 的层数和宽度，严格流式下采样因子为 `1,2,2,2,2,2`。各列表长度须与 `--downsampling-factor` 的 stack 数一致。表中参数量不含跨轨交互和任务头。Zapformer 的输出宽度为 `2 × base_dim × embed_multiple`，默认 `2 × 64 × 6`。[Zapformer 训练脚本](scripts/dual_channel_asr_train.sh) 使用较小的配置：层数 `3,3,3,3`、下采样因子 `1,2,2,2`、`--base-dim 32`。

### 位置编码与对话融合

`--positional-embedding` 从三种互斥方案中选择一种。新方案调用 [position_embedding.py](model/position_embedding.py) 并关闭原生相对位置打分。

| 选项 | 加入位置 |
|---|---|
| `relative` | 默认，保留各 Encoder 自带的相对位置分数 |
| `rope` | 每层自注意力计算点积前旋转 Q/K，V 保持原样 |
| `absolute` | 前端输出进入第一层 Encoder 前加一次正弦余弦编码 |

新方案的 `--position-base` 默认为 10000。RoPE 的 `--partial-rotary-factor` 默认为 1，设为 0.5 时旋转每个 Q/K 头的前一半维度，向下取偶数。

[双轨模型](model/dual_model.py) 对两轨使用同一个 Encoder，再用跨轨交互更新各轨表示。交互是因果的，权重由两轨共享，交换物理通道即交换输出。

| 模块 | 作用 | 控制参数 |
|---|---|---|
| `CrossChannelInteraction` | 25 Hz 下每帧读取两轨 `[t − L, t]` 的历史 | `--use-local-context`、`--interaction-layers 4`、`--interaction-heads 4`、`--interaction-left-context 200`（8 秒） |

文字和 blank 使用本轨 H 与原始 Transducer 前缀计算。事件分支读取 H、交互表示 Z 和当前预测网络投影，让 RNN-T 在同一时刻发射 Turn 后可以转向 blank。普通 Token 的条件分布乘以 1−g，四类 Turn 的条件分布乘以 g。门控偏置按词表大小初始化。默认训练脚本保留原始 Transducer。若需按 v3 文档使用纯 CTC，可追加 `--use-transducer false --use-ctc true`。原始 simple RNN-T 仍用于剪枝与辅助训练，门控用于 pruned RNN-T、可选 CTC 和推理。CTC 分支不读取前缀。

数据清单中的 `<seg>` 表示缺少 Turn。v3 保留这类片段的文字，从训练和评测目标去掉占位符，并禁止解码输出它。Floor 以事件轨为第一输入预测自己和对方，再映射回 A、B。

## 训练流程

### 启动与切换实验

[训练脚本](scripts/dual_channel_asr_train.sh) 默认使用严格流式 Zapformer、RNN-T、20 秒窗口、每批 200 秒预算和 60 轮训练。运行 `bash scripts/dual_channel_asr_train.sh`，附加参数可覆盖脚本默认值。输出目录为 `zapformer_smooth/exp_v3`。训练和解码仅支持带事件门控与 Floor 头的 v3 检查点。升级旧实验时请使用新目录从第 1 轮训练。验证时会打印一条有标注声道的参考和预测。

| 实验 | 修改的参数 |
|---|---|
| Zipformer | `bash scripts/dual_channel_asr_train_zipformer.sh`，用 `--num-encoder-layers 2,2,4,5,4,2` 调整六个阶段的层数 |
| WAV 输入 + 绝对位置编码 | `--strict-streaming false --use-raw-wav true --positional-embedding absolute`，适当降低 `--max-duration` |
| 非因果 Encoder | `--strict-streaming false --causal false` |
| 多卡 | `--world-size N`，需要足够的可见 GPU 和 NCCL |

每个实验使用独立 `--exp-dir`，避免覆盖已有权重。

使用 DuplexConv 时传入 `--smoothconv-fbank-dir dataprocessing/duplexconv_cuts/fbank` 和 `--lang dataprocessing/shared_bpe`。录音级 VAD 默认从 Fbank 目录的上一级读取。如果特征单独存放，可以用 `--activity-manifest-dir` 指定 VAD 清单目录。

### 一次训练迭代

1. 启动时把每条双人录音切成窗口，按时长动态分桶采样，两通道使用同一窗口 ID 对齐。
2. 将 2B 条带标记的转写编码为 BPE ID，构造 k2 RaggedTensor。训练使用 Floor 标签时，SpecAugment 保留时间和频率遮盖，关闭会移动标签位置的时间扭曲。
3. ASR 只在 `asr_valid` 为真的轨上计算，空转写也是合法目标（模型需学会在该窗口不输出）。开启 CTC 时还要求编码帧数足够。Floor 只在有标注的事件帧上监督。
4. 按权重合并损失，反向传播，使用 ScaledAdam 更新参数，Eden 调整学习率。支持 CUDA 混合精度。验证时关闭数据增强。

总损失按以下形式组合，未开启的项省略。

```text
L = w_simple × L_simple_RNNT + w_pruned × L_pruned_RNNT + w_ctc × L_CTC + w_cr × L_CR
  + B × w_floor × L_Floor
```

`B` 是窗口数。Floor 的平均损失乘以 `B`，默认权重为 0.2。训练按标注结束点映射到首个可用编码帧监督 Floor。未知持有者、冲突和同轨同帧碰撞忽略。

| 任务 | 控制参数 | 默认行为 |
|---|---|---|
| RNN-T | `--use-transducer true` | 前 2,000 步（`--warm-step` 可调，设 0 直接使用最终权重） simple 权重从 1 降至 0.5，pruned 权重从 0.1 升至 1 |
| CTC | `--use-ctc true` | 默认关闭。联合训练权重 0.2。若同时指定 `--use-transducer false`，CTC 权重为 1 |
| CR-CTC | `--use-cr-ctc true --cr-loss-scale 0.2` | 仅训练时开启，自动启用 CTC。两份增强视图共享同一时间轴，同轨有效帧做双向 KL |
| Floor | `--floor-loss-scale 0.2` | 仅在有效事件位置计算相对归属交叉熵 |
| 窗口 | `--window-duration 20`、`--window-hop 10`、`--window-snap 2` | 见[双人筛选与滑窗](#3-双人筛选与滑窗) |
| Zapformer 内部辅助梯度 | `--aux-loss-scale 0.05` | 在反向传播中注入，超过 2,000 步后倍率降至原来的四分之一 |

开启 CR-CTC 联合训练可运行 `bash scripts/dual_channel_asr_train.sh --use-cr-ctc true --exp-dir zapformer_smooth/exp_v3_cr`。两份视图分别对双轨 Fbank 做 SpecAugment，关闭时间扭曲。原始波形或关闭 SpecAugment 时依靠模型内部的随机扰动。序列损失按两份视图取平均，帧标签损失按有效位置取平均。验证与解码使用单份输入。双份前向会增加显存占用，可通过 `--max-duration` 调整批次预算。

### 保存与恢复

实验目录下的 `epoch-N.pt` 保存模型、训练配置、优化器和调度器等状态。训练循环按间隔和轮末执行验证。训练损失使用全轮累计值，验证采用预热结束后的固定 RNN-T 权重。只用轮末验证结果选择最佳模型，并维护 `best-train-loss.pt` 和 `best-valid-loss.pt`。从旧统计口径的检查点续训时，保留训练步数和优化器状态，重新记录最佳损失。最佳验证损失与最低 CER 或最低标记错误率可能对应不同轮次。

续训时把脚本中的 `--start-epoch` 改为已有最大轮次加 1，其余参数保持不变。续训需保留原实验的模型、位置编码、词表、窗口和输入配置。当前配对采样器只支持按轮恢复，轮内检查点可用于推理。

## 解码与评估

[离线解码](dual_decode.py) 和 [流式解码](dual_streaming_decode.py) 都从双通道训练检查点恢复配置。以下命令要求对应实验已生成检查点。省略 `--epoch` 时自动选择目录中编号最大的轮次。

```powershell
# 先检查 dev 前 10 个窗口
python dual_decode.py --exp-dir zipformer/exp --split dev --limit 10

# 测试集，平均第 26 至 30 轮的模型参数
python dual_decode.py --exp-dir zipformer/exp --epoch 30 --avg 5 --split test

# 单段双声道文件，将物理通道 1 排在输入首位
python dual_decode.py --checkpoint zipformer/exp/best-valid-loss.pt --wav example.wav

# v3，按完整会话增量确认事件
python dual_streaming_decode.py --exp-dir zapformer_smooth/exp_v3 --split test --decoding-method greedy_search
```

换机器后可以给 Bash 启动脚本传入本机的检查点、词表和 Fbank 路径。脚本会将每条录音的最终 JSON 打印到终端，逐轨文本在 `lanes[0].text` 和 `lanes[1].text`，正式提交的正文在 `asr_delta`。

```bash
bash scripts/dual_streaming_decode.sh --checkpoint /path/to/best-valid-loss.pt \
  --lang dataprocessing/shared_bpe --smoothconv-fbank-dir dataprocessing/duplexconv_cuts/fbank \
  --split test --limit 1 --final-only
```

RNN-T 支持 `greedy_search` 和 `modified_beam_search`，训练过 CTC 头时也可用 `--decoding-method ctc`。两轨分别解码，`lanes` 按物理通道给出每轨带标记的转写，并拆出去掉标记的文本和标记序列。

离线解码按窗口进行。流式解码默认连续回放每条完整录音，`--no-continuous` 可改用窗口。Fbank 路径默认读取检查点中的配置，可通过 `--smoothconv-fbank-dir` 覆盖，VAD 清单目录可用 `--activity-manifest-dir` 指定。

两份 v3 训练脚本均使用严格因果的 Fbank 前端、RNN-T、`--chunk-size 2` 和 `--left-context-frames 256`。流式解码使用 `--stream-mode auto`，默认用 greedy search。每次声学更新消耗两个 50 Hz 帧，整个声学块在同一个 40 ms 决策点结束。单文件模式以 80 ms 读取 16 kHz 双轨 WAV，首个模型决策的声学观察点为 117.5 ms。前端、声学编码器、跨轨交互和 RNN-T 解码器按会话保留状态。CTC 仍可显式启用。严格流式检查点可用 greedy search 或已训练的 CTC 头。Beam 预览仅适用于非严格流式检查点。

新 Zipformer 的 ConvNeXt 按时间仅做左填充，训练与流式缓存使用相同的 6 帧历史。新实验写入 `zipformer_smooth/exp_v3_strict`，从第 1 轮开始。旧 Zipformer 检查点仍按原有对称前端和缓存块大小解码。两份解码脚本逐行列出参数，默认读取各自的 `best-valid-loss.pt`，在 test 集按完整会话解码。需要中间结果时加 `--no-final-only`。

```bash
bash scripts/dual_streaming_decode_zipformer.sh
bash scripts/dual_streaming_decode_zapformer.sh

# 对比同一轮的前 10 条完整录音
bash scripts/dual_streaming_decode_zipformer.sh --epoch 30 --limit 10 --final-only
bash scripts/dual_streaming_decode_zapformer.sh --epoch 30 --limit 10 --final-only
```

流式结果的 `events` 只包含本次确认的事件。稳定前缀出现 Turn 时闭合本轨片段，另一轨继续积累。事件包含 `speaker`、`turn_state`、`segment_text`、`floor_probs`、`floor_holder` 和 `asr_delta`。实质发言提交正文并更新持有者，附和保留片段、沿用原持有者，首次附和的持有者为空。同帧双方实质发言时标记冲突，持有者未知。未闭合文本仍保留在 `lanes`。Floor 概率只供参考。

`end_ms` 和 `tag_frame_ms` 使用 Turn 发射帧，`tag_emitted_ms` 和 `emitted_ms` 记录包可用和事件发布时刻。`--final-only` 在最后一行汇总事件。重算前缀的预览模式仅在最终结果提交事件。

默认结果位于检查点所在目录的 `offline/` 或 `streaming/` 子目录。也可用 `--output-dir` 指定独立路径。

| 文件 | 如何读取 |
|---|---|
| `predictions.jsonl` | 每行含 `id`、`lanes` 和 `final`。每轨含带标记转写、纯文字和标记序列。严格流式的中间行以 `lanes_are_deltas` 标记本包新增的逐轨转写，末行提供完整逐轨转写。流式每行的 `lanes[c].reference` 是该轨完整参考文本。单 WAV 或被屏蔽的轨道为 `null`，CER 和 Turn 标记错误率只在末行计分。支持事件的流式路径还提供 `events` 和 `asr_delta` |
| `metrics.json` | `windows`、`lanes_scored`；`cer_percent` 在去掉话轮标记的文本上计算，`I`/`D`/`S` 分别为插入、删除、替换字符数；`tag_error_percent` 为标记序列的编辑距离除以参考标记数。无参考时对应指标为 null |

[双轨评测模块](dual_metrics.py) 在离线和流式解码时自动写入同一个 `metrics.json`。下表中的百分数取值为 0–100，分母为零时写入 `null`。单个无标注 WAV 仅统计解码条数和非空轨数。为便于比较完整录音，使用同一 split 和相同窗口配置，重叠窗口中的帧会按窗口分别计分。

| 字段 | 计分方式 |
|---|---|
| `turn` | 每轨按 Turn 序列做最小编辑距离对齐，统计四类的 Precision、Recall、F1 和整体 Micro/Macro F1。混淆矩阵的行是真值、列是预测，顺序见 `labels`。`gap` 行对应插入，列对应删除。该指标只衡量标签顺序和类别，不衡量时间偏差 |
| `floor` | 在有标注的事件帧上评估 Floor 头的自己/对方分类，`events` 为有效监督位置数。提交规则产生的 `floor_holder` 独立于该分类指标 |

流式评测在模型前向时收集所有新增帧，跳过填充和未知标签。历史重算模式只计最终前缀。`--final-only` 只控制输出行数。`predictions.jsonl` 不保存逐帧结果，补算帧指标需要重新解码。

**中文评估注意事项**。CER 按字符逐一计分，并忽略普通空格和全角空格；`<pause>` 不算话轮标记，会按字符计入 CER；标点与其他字符保留。若需要统一标点、数字或特殊标签，请在计算前对参考文本和预测文本进行相同的规范化。

## 测试与排查

```powershell
python -m unittest model.test_position_embedding
python -m model.encoders.test_dual_encoders
python -m unittest dataprocessing.test_preparedata test_dual_decode test_dual_stream test_dual_v3
```

这些测试覆盖位置编码、两种前端与 Encoder 的联合训练、短句、缓存及解码文件输出。使用小模型验证计算流程，识别效果需要用正式训练权重评估。

| 现象 | 优先检查 |
|---|---|
| 找不到配对通道或样本数过少 | 确认使用 `multichannel`，检查两个通道清单是否来自同一轮构建，是否只生成了少量试跑样本 |
| 报错 `must hold full recordings; rerun compute_fbank` | `fbank/` 仍是旧的句级特征，移走后重新提取 |
| 某轨被屏蔽的窗口过多 | 检查 `--window-snap` 是否太小，或该轨是否有大量脱敏、未标注区间 |
| WAV 模式仍要求 Fbank 目录 | 该目录提供通道清单。继续检查清单中的原始 WAV 路径和采样率 |
| 显存不足 | 先降低 `--max-duration`，再检查最长句、Encoder 规模和输入模式。切换到 Zapformer 时重新测量 |
| 恢复权重时报维度不匹配 | 核对词表、Encoder、前端和位置编码，确认实验目录正确。旧版带 Turn/Boundary 头、VAD/VAP 头或 LongContextBranch 的检查点不兼容 |
| 缓存解码无法启动 | 仅因果 Fbank 模型支持 `cached`。其他配置使用 `auto` 或 `prefix` |
