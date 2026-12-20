# ConversationAwareASR · 双轨对话语音识别

输入是两条同步音轨，A、B 各对应一位固定参与者。模型分别识别两路文字，在片段末尾输出话轮状态（Turn）标记，同时预测片段边界、当前语音活动（VAD）和未来两秒的双轨活动（VAP）。

当前训练入口实现了 [v2 设计文档](Streaming-Floor-Aware-ASR-v2.md) 的**方案 C**。默认配置为 80 维 Fbank、因果 Zipformer、双轨交互和共享 CTC。也可以使用原始波形、Zapformer 和 RNN-T。下文以 [双轨训练脚本](scripts/dual_channel_asr_train.sh) 的实际配置为准。

## 1. 从原始录音开始训练

在仓库根目录执行以下命令。环境需要相互兼容的 PyTorch、torchaudio、k2，以及 Lhotse、SentencePiece 和 NumPy。多卡训练需要 CUDA。可先检查训练入口能否导入依赖。

```bash
python dual_channel_asr_train.py --help
```

### 1.1 生成会话清单

使用 SmoothConv 时，可在 Bash 中一并生成会话清单和 BPE 词表。脚本的输出目录与默认训练脚本一致。小语料可在数据路径后传入词表大小，例如 `1000`。

```bash
bash scripts/prepare_smoothconv.sh /path/to/SmoothConv
```

使用该脚本后可直接跳到第 1.3 节。以下命令也可以分步执行，便于单独调整数据划分和词表参数。

使用分步命令时，下面以 SmoothConv 为例。默认模式会递归查找 JSON，并与同目录下的同名双声道 WAV 配对，例如 `scene/call_seg1.json` 和 `scene/call_seg1.wav`。输出目录应放在语料目录之外。

```bash
python -m dataprocessing.preparedata \
  --data-dir /path/to/recordings \
  --output-dir dataprocessing/floor_v2 \
  --cut-mode session \
  --sampling-rate 16000 \
  --dev-ratio 0.1 \
  --test-ratio 0.1 \
  --seed 42 \
  --delay-ms 0
```

每个 WAV 生成一条会话记录。清单引用原音频路径，训练期间需保持 WAV 可访问。会话模式直接从音频提取特征，无需预先运行 `compute_fbank.py`。

| 生成文件 | 用途 |
|---|---|
| `sessions_train.jsonl.gz` | 训练会话，每行一个 JSON 对象 |
| `sessions_dev.jsonl.gz` | 验证会话，用于选择最佳检查点 |
| `sessions_test.jsonl.gz` | 留作独立评估，训练入口不读取 |
| `session_train.txt` | 仅来自训练集，每行一段清洗后的文字及其可用标记 |
| `session_summary.json` | 会话划分、原始状态、排除原因、边界冲突及各场景监督覆盖率 |

**先检查训练集和验证集都非空。** 划分按会话组数向下取整。默认比例下，少于 10 个组时验证集为空，过滤录音后也可能出现空集。小样本调试时可调整划分比例。重新生成清单可换输出目录，确认需要覆盖原文件时再加 `--overwrite`。

### 1.2 训练带 Turn 标记的 BPE

```bash
python -m dataprocessing.train_bpe_model \
  --lang-dir dataprocessing/bpe_v2 \
  --transcript dataprocessing/floor_v2/session_train.txt \
  --model-type bpe \
  --vocab-size 5000 \
  --floor-symbols
```

训练入口从 `--lang` 目录加载 `bpe.model`。脚本还会生成 `tokens.txt`。启动时会检查 `<blk>` 的 ID 为 0，且 `<complete>`、`<incomplete>`、`<wait>`、`<backchannel>`、`<seg>` 各自是独立词元。小语料可调低词表大小。重新训练词表时建议使用新目录，续训需沿用原词表。

### 1.3 启动训练

有 Bash 时直接运行脚本，附加在命令末尾的参数会覆盖脚本中的同名参数。

```bash
bash scripts/dual_channel_asr_train.sh
```

在 Windows PowerShell 中可以直接运行 Python。以下命令先跑一轮，检查训练、验证和保存流程。

```powershell
python dual_channel_asr_train.py --session-dir dataprocessing/floor_v2 --lang dataprocessing/bpe_v2 --lang-type bpe --floor-scheme C --exp-dir zipformer/exp_floor_v2 --num-epochs 1 --base-lr 1e-4 --use-fp16 true
```

### 1.4 构建 DuplexConv

直接传入本地 DuplexConv 根目录。脚本从 `Edu`、`edu`、`none_Edu` 等子目录读取现有 JSON 和 `audios/`。[DuplexConv 官方文件目录](https://huggingface.co/datasets/qualialabsAI/DuplexConv/tree/main)

```text
DuplexConv/
└── none_Edu/                     # Edu 和 edu 同样处理
    ├── audios/
    │   └── none_Edu_0001.tar
    └── jsons/
        └── .../*.json
```

脚本在同一数据子目录内按文件名主体匹配 JSON 与 WAV。`audios` 可存放官方未压缩 TAR 分片，也可存放已解压的 WAV。TAR 清单通过 Lhotse 的 `shar_ptr` 按字节范围读取音频，训练时需保持分片路径和内容可用。缺失音频的标注记录在 `session_summary.json` 的 `excluded.missing_audio`。在大小写不敏感的文件系统上，可以将 `Edu` 和 `edu` 保存在不同名称的子目录中，各自保留自己的 `audios` 与 JSON。

```bash
bash scripts/prepare_duplexconv.sh /path/to/DuplexConv

bash scripts/dual_channel_asr_train.sh \
  --session-dir dataprocessing/duplexconv_floor_v2 \
  --lang dataprocessing/duplexconv_bpe_v2 \
  --exp-dir zipformer/exp_floor_duplexconv
```

构建脚本的第二个参数可调整 BPE 词表大小，默认 5000。

## 2. 一条会话如何变成训练目标

[preparedata.py](dataprocessing/preparedata.py) 负责扫描、分组和划分数据。[floor_sessions.py](dataprocessing/floor_sessions.py) 统一两种语料的标注，生成双路文本、帧级监督和参考事件。

| 字段 | SmoothConv | DuplexConv |
|---|---|---|
| 音轨与片段 | `instances[].channelIndex` | `wavInfo.asr[track]` |
| 时间 | `start / end`，秒 | `startInMs / endInMs`，毫秒 |
| 文字 | `text` | `txt` 或 `labels.txt` |
| Turn | `attributes.turn` | `state` |
| 说话人检查 | 每轨恰有一位已知说话人，两轨身份不同 | 排除片段明确标注多人的录音，仍需核实整轨身份 |

文件名中从 `_seg` 加数字开始的后缀会被去掉，同一源会话的多个片段进入同一集合。会话模式跳过路径匹配 Bench 或 Benchmark 的标注，排除非双声道、含脱敏片段、时间异常等不合格录音。该分组无法保证跨语料、跨文件的说话人完全隔离。

### 2.1 双路文字和 Floor Holder

每轨按起止时间排序，清除原文中的尖括号标签，再把标准化的 Turn 标记追加到对应片段末尾。例子中的两条 `asr_targets` 为

```text
A  我觉得这个事情<incomplete>还需要再考虑一下<complete>
B  嗯嗯<backchannel>那就明天吧<complete>
```

即使 B 的“嗯嗯”不进入主转写，也参与 ASR 训练。边界可靠但类别未知时用 `<seg>`；边界不可靠、片尾被裁剪或正文为空时不加标记。两路序列独立拼接，允许发声重叠。

Floor Holder 表示截至当前事件最近结束实质发言的通道，初始为空。清单中的 `events` 按结束时间归约，仅供参考和评估。训练没有独立的 Floor 或 Shift 损失。

| 事件 | 更新后的 Floor Holder | 主转写 |
|---|---|---|
| `complete`、`incomplete`、`wait` | 本次说话人 | 追加本段文字 |
| `backchannel` | 保持原值 | 只记录反馈事件 |
| 未知类别 | 保持原值 | 标记未决 |
| 两路实质发言同时结束 | 置空，记录冲突 | 保留两段正文 |

### 2.2 边界、VAD 和 VAP

每个完整的 40 ms 对应一个输出帧，帧号从 0 开始。下表中 `T` 是单条会话的有效帧数，`-100` 表示忽略监督。

| 清单字段 | 形状 | 生成规则 |
|---|---|---|
| `boundary` | `[T,2]` | 可靠结束点为 1，常规帧为 0，不可靠或同轨同帧冲突的位置忽略 |
| `turn_ids` | `[T,2]` | 记录可信结束点类别，方案 C 从文本标记学习 Turn，不读取该字段 |
| `vad` | `[T,2]` | 按源 VAD 与 40 ms 区间的实际交集计算每轨活动占比 |
| `vap` | `[T]` | 从下一帧起统计未来 50 帧，编码为 0 至 255 的联合活动类别 |

结束点帧号为 `(end_ms + delay_ms - 1) // 40`。例如 2,000 ms 结束的片段在零延迟时落到第 49 帧，设置 `--delay-ms 160` 后落到第 53 帧。延迟仅移动边界和帧级 Turn 监督。越界事件计入 `out_of_range`，不会强行放在尾帧。

VAP 将未来两秒分成 0–200、200–600、600–1200、1200–2000 ms 四段。每轨每段活动占比严格大于 50% 时记为 1。A 占高四位，B 占低四位，每轨从近到远排列。未来不足两秒或窗口内存在缺失标签时忽略该位置。缺少可靠源 VAD 时，VAD 和 VAP 均被屏蔽，文字与边界仍可训练。

## 3. 模型架构

**两路先独立编码，再交换上下文，最后各自识别。** [v2 设计第 4 节](Streaming-Floor-Aware-ASR-v2.md) 将声学建模和对话交互分开。当前实现保留项目原有的 Zipformer / Zapformer 与可选的 RNN-T Decoder、Joiner，在声学编码器之后堆叠共享参数的因果跨轨注意力层。

以 A 说「我觉得这个事情……」、B 同时说「嗯嗯」为例。B 的声学编码器负责保留“嗯嗯”的发音信息。交互层允许 B 读取 A 截至当前时刻的表达，帮助区分附和与实质回答。若模型输出 `嗯嗯<backchannel>`，这段文字仍在 B 的识别结果中。只有后续应用第 2.1 节的事件规则时，才决定是否写入主转写。

```mermaid
flowchart TD
    subgraph acoustic["声学层 · 两轨共享权重，分别编码"]
        XA["音轨 A"] --> EA["前端 + Encoder"] --> HA["A 的声学特征"]
        XB["音轨 B"] --> EB["前端 + Encoder"] --> HB["B 的声学特征"]
    end
    subgraph interaction["25 Hz 局部交互 · 默认 4 层"]
        HA --> SA["A 因果自注意力"]
        HB --> SB["B 因果自注意力"]
        SA -->|"Query 和残差"| CA["A 读取 B + FFN"]
        SB -->|"Key / Value"| CA
        SB -->|"Query 和残差"| CB["B 读取 A + FFN"]
        SA -->|"Key / Value"| CB
    end
    subgraph slow["5 Hz 长时分支 · 1 层"]
        CA --> PA["A 每 5 帧均值池化"]
        CB --> PB["B 每 5 帧均值池化"]
        PA --> LC["逐轨自注意力 + 跨轨注意力 + FFN"]
        PB --> LC
    end
    CA --> ZA["A 逐帧门控残差"]
    CB --> ZB["B 逐帧门控残差"]
    LC -->|"A 最近完成块"| ZA
    LC -->|"B 最近完成块"| ZB
    subgraph heads["输出层 · 使用最后一层的双轨表示"]
        ZA --> DA["A 文字与 Turn 标记"]
        ZB --> DB["B 文字与 Turn 标记"]
        ZA --> F["逐轨 Boundary 和 VAD"]
        ZB --> F
        ZA --> P["双轨联合 VAP"]
        ZB --> P
    end
```

图中分开绘制 A、B 是为了标明数据来源。代码将两轨合并到批次维度，用一次前向计算同时处理两个方向。每层都保留两条输出序列，不会在交互后把音轨合并成一条转写。

### 3.1 声学层如何保留通道身份

[DualAsrModelFbank.encode_dual](model/dual_model.py) 串联 `_prepare_lanes → forward_encoder → interact`。[DualAsrModelWav](model/dual_model_wav.py) 覆盖前端处理，复用后续编码、交互和损失计算。用 $B$ 表示会话数，$F$ 表示每轨 Fbank 帧数，$N$ 表示每轨采样点数，$T$ 表示输出帧数，$D$ 表示声学编码器输出维度。

设 $E_\theta$ 包括前端和声学编码器。两轨使用同一组参数，分别计算

$$
H^A = E_\theta(X^A), \qquad H^B = E_\theta(X^B).
$$

以两条会话为例，批次按 `A0, B0, A1, B1` 排列。每对音轨同步，所以 `x_lens = [L0, L1]` 展开为 `[L0, L0, L1, L1]`。编码器沿时间轴建模每一行的历史。直到调用 `interact`，A、B 才开始交换特征。训练用的文本目标也按同一顺序排列，避免将一条音轨的输出与另一条音轨的标注配对。

| 处理阶段 | Fbank 路径 | WAV 路径 |
|---|---|---|
| 双轨输入 | `[B,2,F,80]` | `[B,2,N]` |
| 按轨展开 | `[2B,F,80]` | `[2B,N]` |
| 前端输出，完成时间对齐后 | `[2B,2T,D_in]` | `[2B,2T,D_in]` |
| 共享 Encoder 输出 | `[2B,T,D]` | `[2B,T,D]` |
| 恢复会话与通道维度 | `[B,2,T,D]` | `[B,2,T,D]` |

表中省略了内部历史补帧。$D_{in}$ 是前端投影宽度。按[默认编码器配置](model/encoders/config.py)和[模型工厂](model/encoders/factory.py)，Zipformer 的 $D=512$，Zapformer 的 $D=768$。交互层使用工厂返回的实际维度，修改编码器配置时需确保 $D$ 能被交互头数整除。

### 3.2 两种前端如何对齐到 40 ms

[数据加载器](data/dual_channel_datamodule.py) 只保留完整的 40 ms 区间。按 16 kHz 采样，每个区间有 640 个采样点，对应 4 帧 Fbank、2 帧 50 Hz 声学输入和 1 帧 25 Hz 输出。第 0 帧对应截至 40 ms 的音频，第 49 帧对应截至 2,000 ms 的音频。这个约定与第 2.2 节的结束点标签一致。

**Fbank 路径**

1. 在波形左侧补 240 个采样点，让首个 25 ms 分析窗在 10 ms 结束。后续每 10 ms 提取一帧 80 维 Fbank，关闭抖动和整句均值归一化。
2. 两种卷积下采样前端的基础输出长度为 `(F - 7) // 2`。模型在左侧补 `7 + 2r` 帧历史，$r$ 为前端时间卷积需要的右侧帧数，单位为 50 Hz 帧。整段路径在前端输出末尾去掉额外的 $r$ 帧。
3. 默认 Zipformer 的 ConvNeXt 需要 $r=3$，因此左补 13 帧、输出端去掉 3 帧。因果 Zapformer 使用 $r=0$，左补 7 帧。两者最终都把 4 帧 Fbank 对齐到 2 帧声学输入。

**WAV 路径**

默认 7 层一维卷积的步幅为 `5, 2, 2, 2, 2, 2, 2`，总步幅 320 个采样点，感受野 400 个采样点。左侧补 80 个采样点后，前两个输出分别在 20 ms 和 40 ms 结束。卷积采用逐帧 LayerNorm。当前线性投影保留了双倍输入宽度，每轨特征在末维补零，另一轨的声音不会填入该位置。

**共同的声学编码器**

训练入口固定 `--causal true --chunk-size 2`。这里的 2 指两个 50 Hz 帧，合计 40 ms。各编码器栈的下采样因子限制为 1 或 2，最终输出频率为 25 Hz。声学块内部可以共同使用这 40 ms 的音频，因此因果性应在每个块的结束时刻检查。

例如，单条 10 秒双声道录音有每轨 160,000 个采样点。按默认 Zipformer 配置，两条路径最终都得到 `[1,2,250,512]` 的声学特征。后续交互不再改变帧率。

### 3.3 交互层如何同时更新 A 和 B

[CausalInteraction.forward](model/dual_model.py) 在两种时间尺度上使用同一种层结构。25 Hz 局部路径默认堆叠 4 层，5 Hz 长时分支另用 1 层。各层参数独立，每层内 A、B 共享参数。自注意力和跨轨注意力分别使用自己的归一化与投影，默认各有 4 个头，Dropout 为 0.1。

1. **逐轨 Self Attention**。A 从自己的可见历史和当前帧取 Key、Value，B 同理。输出加回各自输入，得到本轨的上下文表示。
2. **跨轨 Cross Attention**。两个方向都读取刚完成自注意力的表示。A 用自己的 Query 关注 B，B 同时用自己的 Query 关注 A。通过 `unflatten(0, (-1, 2)).flip(1).flatten(0, 1)` 仅交换同一会话内的 Key、Value 来源。
3. **逐帧 FFN**。对跨轨更新后的表示执行 LayerNorm 和 `Linear(D,4D) → SiLU → Dropout → Linear(4D,D) → Dropout`，保留第三条残差连接。

设 $c$ 为当前轨，$\bar c$ 为另一轨，$I_t$ 是第 3.4 节定义的可见区间。用 $A_s(q,m)$ 和 $A_c(q,m)$ 分别表示自注意力和跨轨注意力，第二个参数同时提供 Key 和 Value。省略 Dropout，一层的计算为

$$
\begin{aligned}
U^c &= \operatorname{LN}_1(X^c), \\
S_t^c &= X_t^c + A_s(U_t^c, U_{I_t}^c), \\
V^c &= \operatorname{LN}_2(S^c), \\
R_t^c &= S_t^c + A_c(V_t^c,V_{I_t}^{\bar c}), \\
Y_t^c &= R_t^c + \operatorname{FFN}(\operatorname{LN}_3(R_t^c)).
\end{aligned}
$$

**5 Hz 长时分支如何与 25 Hz 局部路径融合**

[LongContext](model/dual_model.py) 对最后一层的 25 Hz 局部特征逐轨做无重叠均值池化，每收齐 5 帧产生一个 200 ms 块。低频交互层只处理完整块。每个 40 ms 时刻，模型取最近一个已完成块的输出作为长时上下文。第一块完成前用零向量。下表从第 1 帧开始计数。

| 当前局部帧 | 已到达的音频 | 可读取的长时表示 |
|---|---|---|
| 1–4 | 40–160 ms | 无，输出只来自局部路径 |
| 5 | 200 ms | 首次使用第 1 块（帧 1–5） |
| 6–9 | 240–360 ms | 继续使用第 1 块，帧 6–9 暂存 |
| 10 | 400 ms | 首次使用第 2 块（帧 6–10） |
| 11–14 | 440–560 ms | 继续使用第 2 块 |

若上包留下 $r$ 个待池化帧，本包内第 $i$ 帧（从 1 开始）可见的新块数为 $\lfloor(r+i)/5\rfloor$。结果为 0 时沿用上包最近的完整块。即使整段并行训练，也按这个索引逐帧读取，绝不把首块结果回填到第 1–4 帧。尾包不足 5 帧时仍逐帧输出，不为产生低频块而补齐未来。

设 $L_t$ 为局部表示，$C_t$ 为可见的长时表示。每轨共享一个逐维门控线性层，融合结果为

$$
g_t=\sigma(W_g[L_t;C_t]+b_g),\qquad Z_t=L_t+g_t\odot C_t.
$$

局部特征通过残差直接进入四个任务头。即使“嗯”只持续 80 ms，对应的两个局部时间步也会分别参与边界、VAD 和 ASR 预测，无需等到 200 ms 池化块结束。

### 3.4 因果掩码如何限制可见范围

`DualAsrModelFbank.interact` 为整段训练和分包推理使用相同的时间约束。设缓存已有 $P$ 帧，新包有 $L$ 帧，查询在包内的下标为 $i$，键在“历史＋新包”中的下标为 $j$。代码计算两帧的距离

$$
\operatorname{age}(i,j)=P+i-j,\qquad
\operatorname{visible}(i,j)\iff 0\leq P+i-j\leq W.
$$

距离为负表示未来，距离大于 $W$ 表示超出历史窗口。传给 PyTorch 的布尔 `attn_mask` 在这两种位置取 `True`，表示禁止访问。整段训练时 $P=0$。分包推理时，掩码还要防止包内前面的帧看到后面的帧。

例如缓存里有第 0、1、2 帧，本次同时输入第 3、4 帧。为便于展示，假设只保留 3 帧历史。

| A 的查询帧 | B₀ | B₁ | B₂ | B₃ | B₄ |
|---|---|---|---|---|---|
| A₃ | 可见 | 可见 | 可见 | 可见 | 未来 |
| A₄ | 超窗 | 可见 | 可见 | 可见 | 可见 |

同一时间尺度内，两个方向的自注意力和跨轨注意力遵守相同约束。局部路径的 $W=100$，即当前帧和最多 4 秒历史。长时分支的 $W=150$，即当前完成块和最多 30 秒历史。可通过 `--long-history-steps 100` 改用 20 秒。窗口描述单层的直接注意力范围，多层表示还可能携带更早的信息。

### 3.5 声学缓存和交互缓存

| 缓存 | 默认配置 | 保存的内容 |
|---|---|---|
| 声学前端与 Encoder | `--left-context-frames 300`，按 50 Hz 折算约 6 秒声学左上下文 | 前端卷积状态和编码器各层历史，A、B 分别占据批次中的一行 |
| 局部交互 | `--history-frames 100`，25 Hz | 每层分别缓存自注意力和跨轨注意力的归一化输入，各为 `[2B,P,D]`，其中 `P ≤ 100` |
| 长时交互 | `--long-history-steps 150`，5 Hz | 两份最多 150 步的历史、0–4 帧未完成的局部特征和最近一个完整块的输出 |
| Fbank 缓存模式的识别历史 | 按解码方式维护 | CTC 保留每轨上一帧的原始符号和已输出词元，RNN-T 保留双轨交互特征以重新搜索前缀 |

[流式脚本](dual_streaming_decode.py) 的 Fbank 路径每次新增 4 帧 Fbank，使用左侧历史和前端缓存产生 2 帧声学输入，再由 Encoder 产生 1 帧双轨特征。交互层把新特征接在各层历史后面，仅用新帧发起查询，更新后保留最近 $W$ 帧。缓存保存的是归一化特征，注意力模块每次调用仍要计算 Key、Value 投影。

下面只展示交互层的增量接口。假定 `encoder_chunks` 逐包提供**尚未交互**的双轨 Encoder 输出及该包有效长度。输入包需同步，右侧填充只应出现在最后一包。

```python
model.eval()
cache = None  # 每个新会话单独初始化
with torch.inference_mode():
    for states, lengths in encoder_chunks:
        # states: [B, 2, L, D]，lengths: [B]
        out, cache = model.interact(states, lengths, cache)
        features = out["encoder_out"]       # [B, 2, L, D]
        boundary = out["boundary_logits"].sigmoid()
        if model.use_ctc:
            log_probs = model.ctc_output(features)
```

每个会话还需分别管理前端、Encoder 和识别前缀。切换会话时应一并重置。整段调用 `encode_dual` 已经执行过交互，无需再次把返回值传入 `interact`。

**计算与内存开销。** 默认 Zipformer 在单会话、512 维、FP32 下，自注意力和跨轨注意力历史合计约占 `(4 × 100 + 150) × 2 × 2 × 512 × 4` 字节，即 4.30 MiB，另有最多 5 帧的待池化特征和最近输出。交互层每次最多处理 128 个查询，只取对应窗口的键，避免为整段交互创建方形掩码。声学编码器、训练反向传播和解码脚本的累计前缀仍需额外内存。

### 3.6 交互后的特征如何用于四项任务

两种时间尺度融合后的输出记为 $Z^A,Z^B$。四项任务共享这对表示，序列损失和帧级损失都能反向更新交互层和声学编码器。调用 `model.eval()` 后，可用 `model.encode_for_inference(x, x_lens)` 获取下表中的输出。`x_lens` 为每对输入的有效 Fbank 帧数或采样点数，形状为 `[B]`。

| 返回字段 | 形状 | 含义 |
|---|---|---|
| `encoder_out` | `[B,2,T,D]` | 交互后的逐轨特征 |
| `lengths`、`valid` | `[B]`、`[B,T]` | 有效输出长度与帧掩码，统计或解码时需排除填充位置 |
| `ctc_log_probs` | `[B,2,T,V]` | 启用 CTC 时返回，$V$ 包含文字、Turn 标记和 blank |
| `boundary_logits`、`vad_logits` | 各为 `[B,T,2]` | 末维依次为 A、B，每个值独立应用 sigmoid |
| `vap_logits` | `[B,T,256]` | 对类别维应用 softmax 得到双轨联合活动分布 |

**ASR + Turn。** 默认 CTC 对 $Z^A,Z^B$ 使用同一个 `Dropout → Linear(D,V) → LogSoftmax` 投影，两轨独立对齐。Turn 标记和文字一起参与序列训练。启用 RNN-T 后，[Decoder](model/decoder.py) 根据本轨已发射的词元生成预测表示，[Joiner](model/joiner.py) 将其与对应声学特征结合。共享解码器参数时，两路仍分别维护自己的识别前缀。

**Boundary 与 VAD。** `frame_head` 对每轨每帧应用同一个 `Linear(D,2)`，两个输出分别表示片段结束和当前活动。拆分前形状为 `[B,T,2,2]`，倒数第二维是通道，最后一维是任务。两轨同时发声时，两个 VAD 概率都可以很高。边界峰用于估计结束时间，Turn 标记给出类别。两者在训练中有不同的对齐机制，发射时刻可能不同。

**VAP。** 将同一帧的特征按 $[Z^A;Z^B]$ 和 $[Z^B;Z^A]$ 两种顺序拼接，送入同一个 `Linear(2D,D) → SiLU → Linear(D,256)`。把每组 256 个分数看成 $16\times16$ 矩阵，行和列分别对应第一轨、第二轨的四位活动码。交换第二组的行列，再对两组 logits 取平均。

$$
S_t(a,b)=\tfrac{1}{2}\left(S_t^{AB}(a,b)+S_t^{BA}(b,a)\right),
\qquad k=16a+b.
$$

例如 A 的四段活动码为 `1010`，B 为 `0011`，对应类别 `0xA3 = 163`。交换音轨后类别变为 `0x3A = 58`。数据加载器也会同步交换标签的高低四位。VAP 预测未来的活动模式，在线输入只包含截至当前的声学特征，Floor Holder 仍由确认后的事件决定。

### 3.7 与 v2 设计的对应关系

| [v2 设计](Streaming-Floor-Aware-ASR-v2.md) | 当前代码的选择 |
|---|---|
| §4.1 独立编码与因果交互 | 共享声学 Encoder，每层先逐轨自注意力，再并行跨轨注意力 |
| §4.1 多时间尺度历史 | 25 Hz 局部特征和 5 Hz 已完成块通过门控残差融合，保留逐帧时间分辨率 |
| §4.2 Turn 建模 | 采用方案 C。没有方案 A 的独立四类 Turn 头或方案 B 的五类事件头 |
| §4.3 骨干和调用周期 | 沿用项目的 Zipformer / Zapformer。默认每 40 ms 推进一步，文档建议的 80 ms 调度对应两个输出步 |
| §5 多任务监督 | 双轨 ASR + Turn、Boundary、VAD 和 VAP 联合训练，缺失监督按任务屏蔽，权重见第 4.1 节 |
| §6 事件提交 | 已有逐轨标记、边界预测和事件归约规则。解码脚本输出识别前缀，尚未把稳定标记和边界峰配对为去重后的正式提交事件 |

40 ms 是模型的输出时间间隔。片段结束前的等待、标记发射偏差、边界确认和实际计算时间都影响用户看到主转写的时刻，不能从帧移推算端到端提交延迟。

### 3.8 双轨解码

以下命令默认加载实验目录中最新的轮次检查点。用 `--wav /path/to/stereo.wav` 替代 `--split dev` 可识别单条双声道录音。

```bash
python dual_decode.py --exp-dir zipformer/exp_floor_v2 --split dev --limit 5
python dual_streaming_decode.py --exp-dir zipformer/exp_floor_v2 --split dev --limit 5
```

`predictions.jsonl` 按会话记录 `tracks.A` 和 `tracks.B`。每轨包含纯文字 `text`、含标记的 `marked_text` 和按发射顺序提取的 `turns`。`seg` 是中性分段标记。清单评估的 `metrics.json` 汇总两轨去除标记和空白字符后的 CER。

流式脚本默认对 Fbank 缓存声学编码器和交互层状态，对 WAV 重算已到达的前缀。Fbank 缓存模式下，CTC 只投影新增帧。跨包连续的相同符号只输出一次，中间出现 blank 后允许再次输出。RNN-T 重新搜索当前前缀时可能修订识别结果。`--final-only` 只输出最终结果。稳定标记与边界配对、超时、去重和主转写提交仍需在解码端接入。

## 4. 训练流程

[训练入口](dual_channel_asr_train.py) 用 `--session-dir` 选择会话模式。[FloorSessions](data/dual_channel_datamodule.py) 每个进程每步读一条完整会话，训练集按轮次打乱，验证集不做随机交换。

1. 加载同步双轨音频，保留完整的 40 ms 区间。训练时以 50% 概率交换两轨，同步交换文本、边界、VAD 和 VAP 的高低四位。
2. BPE 编码两路文字与标记，按 `A0, B0, A1, B1, ...` 构造 `2B` 行的 k2 RaggedTensor。模型只从音频计算特征，未来活动标签仅用于损失。
3. 共享编码器和交互层产生两路特征。模型前向传入 `return_aux_outputs=True` 时同时返回辅助任务输出。启用 CTC 时，检查目标长度和连续重复词元所需的额外帧，无法对齐的通道跳过 ASR 损失并计入 `skipped_lanes`。
4. 计算识别损失和三项辅助损失，再用 AdamW 更新参数，Eden 按批次和轮次调节学习率。脚本默认学习率 `1e-4`，训练 30 轮，CUDA 上启用 FP16，CPU 上自动关闭。
5. 每 3,000 个训练批次验证一次，轮末未刚好验证时再验证一次。多卡验证时排除分布式采样器为对齐批次而重复的会话。若最佳验证结果出现在轮次中途，`best-valid-loss.pt` 保存该批次的权重。

### 4.1 默认损失

```text
L = (CTC_A + CTC_B) / 2 + 0.2 × Boundary_BCE + 0.2 × VAD_BCE + 0.3 × VAP_CE
```

CTC 对有效通道求和后乘 0.5。三项辅助损失各自按有效标签数归一化，整项缺标时贡献为 0。对应参数为 `--boundary-loss-scale`、`--vad-loss-scale`、`--vap-loss-scale`，可用 `--boundary-pos-weight` 调整边界正例权重。

仅使用 CTC 时其权重固定为 1。联合启用 RNN-T 时，CTC 权重默认 0.2，前 2,000 步内 simple loss 权重从 1 降至 0.5，pruned loss 权重从 0.1 升至 1。

### 4.2 常用实验

```bash
# 四卡训练
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/dual_channel_asr_train.sh --world-size 4

# WAV + Zapformer
bash scripts/dual_channel_asr_train.sh \
  --use-raw-wav true --encoder-type zapformer --exp-dir zapformer/exp_floor_wav

# 保留 CTC，同时训练 RNN-T
bash scripts/dual_channel_asr_train.sh \
  --use-transducer true --use-ctc true --exp-dir zipformer/exp_floor_joint

# 更换会话清单和词表
bash scripts/dual_channel_asr_train.sh \
  --session-dir /path/to/sessions --lang /path/to/bpe --exp-dir exp_floor_custom
```

会话模式固定使用 `--causal true --chunk-size 2`。每步处理整条录音，不自动切窗。交互层使用局部窗口，整段声学编码和训练激活仍随会话长度增长。显存不足时可先用较短的完整会话验证配置。

### 4.3 保存与续训

脚本默认将训练日志和检查点写到 `zipformer/exp_floor_v2`。每轮保存 `epoch-N.pt`，并维护 `best-train-loss.pt` 和 `best-valid-loss.pt`。默认每 200 步更新平均模型，每 4,000 步额外保存批次检查点。可追加 `--tensorboard true` 写入 TensorBoard 指标。

本次新增自注意力、长时分支和门控参数，旧结构检查点无法直接续训，请使用新实验目录。当前入口只支持按轮次恢复。下例从 `epoch-10.pt` 加载参数、优化器和调度器状态，从第 11 轮继续训练至第 30 轮。续训时保持实验目录、网络配置和词表一致。新检查点保存 `bpe.model` 的 SHA-256 摘要，续训和推理时会核对词表文件内容。

```bash
bash scripts/dual_channel_asr_train.sh --start-epoch 11 --num-epochs 30
```

## 5. 检查与排查

运行会话数据构造测试，检查标记归一化、边界冲突、事件归约和未来活动标签。

```bash
python -m unittest dataprocessing.test_floor_sessions test_dual_decode
```

| 现象 | 检查项 |
|---|---|
| `Empty dev session manifest` | 查看 `session_summary.json` 的划分和过滤原因，确认保留了验证会话 |
| 缺少 Turn 词元 | 确认使用 `--floor-symbols` 训练了新词表，且 `--lang` 指向包含 `bpe.model` 的目录 |
| VAD、VAP 损失持续为 0 | 检查汇总文件中 `vad_valid`、`vap_valid` 和源标注的 VAD 字段，缺标时这两项会被屏蔽 |
| `skipped_lanes` 持续非零 | 检查音频与标注时长、文本重复、BPE 切分和下采样后的有效帧数 |
