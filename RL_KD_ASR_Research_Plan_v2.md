# 基于强化学习的自适应知识蒸馏：ASR 研究方案

**暂定题目：Gradient-aware Counterfactual Reinforcement Learning for Adaptive Knowledge Distillation in ASR**

> **v2 阅读指引**　四种 Linear 输入见 §3.4，池化与奖励归因见 §3.5，PyTorch 示例见 §3.6。§8 将同一模块接入反事实训练，§9 给出消融顺序。

## 1. 研究目标与动机

保留原有核心思想：通过强化学习学习蒸馏权重，动态控制 Teacher 对 Student 的知识迁移强度，而不是使用固定 KD 权重。

原有 Q-Former + token-level Beta distribution 架构面临的问题：

- 每个 token 对应一个 action，搜索空间过大。
- 每隔多个 Student 更新步骤才更新 Policy，reward 难以归因到具体 action。
- WER 改善可能来自 CE 本身，而非蒸馏策略。
- Student 持续变化，Policy 面临非平稳环境。
- 复杂 Policy 增加训练成本，但未必增加有效信息。

现有实验中，固定 Forward KD（λ=0.5）表现较好，On-policy KD 未稳定超过 Forward KD。因此第一阶段优先使用 Forward KD，控制变量，不同时改变蒸馏目标和 RL 机制。

核心研究问题：**能否通过观察不同蒸馏权重对 Student 参数更新的实际影响，学习知识迁移的效用，而非仅根据 Teacher 的置信度决定权重？**

## 2. 候选架构

| 方案 | 决策粒度 | 学习方法 | 特点 |
|---|---|---|---|
| Utterance-level KD | 每条语音一个权重 | Contextual Bandit / REINFORCE | 简单、低维、优先验证 |
| Counterfactual KD | 同一状态下比较不同权重 | Full-information Bandit / GRPO-style | 改善奖励归因 |
| Group-level KD | 每类 token 一个权重 | REINFORCE / PPO | 保留 token 差异，降低维度 |
| Training-aware KD | 每个训练阶段或更新周期 | Actor-Critic / PPO | 优化长期训练收益 |

推荐先组合前两种，再引入梯度特征和 group-level 扩展。

## 3. 从双模型输出到蒸馏权重

### 3.1 Student 蒸馏目标

设 Teacher 参数固定，Student 参数为 θ，Policy 参数为 φ。对样本 i：

$$
L_i=(1-\lambda_i)L_{CE,i}+\lambda_i L_{KD,i}
$$

$$
L_{KD,i}=\frac{T^2}{N_i}\sum_{j=1}^{N_i}D_{KL}(p_{T,j}^{(T)}\Vert p_{S,j}^{(T)})
$$

Teacher 和 Student 均以 ground-truth prefix 计算分布（Forward KD），忽略 padding token。CE 同样按有效 token 归一化。需明确 batch 内采用样本平均还是 token 平均，并在全部 baseline 中保持一致。

补充消融：使用 $L_{CE}+\alpha L_{KD}$，保持 CE 系数固定，区分增加 KD 与减弱 CE 的影响；两种参数化不能直接视为等价训练设置。

### 3.2 State

使用训练时已有信息，无需 Q-Former 或完整序列 embedding。

| 特征 | 含义 |
|---|---|
| Teacher / Student entropy | 预测不确定性 |
| Teacher / Student CE | 与正确标签的差距 |
| KL divergence | 师生分布差异 |
| GT probability | 正确 token 的置信度 |
| Top-1 agreement | 师生预测一致程度 |
| Audio / token length | 样本规模 |
| Training progress | 当前训练阶段 |

对 token-level 特征进行 mean、std、max 等聚合，标准化后输入 Policy。特征应 detach，避免 Student loss 通过 Policy 意外反向传播。

### 3.3 Action

第一阶段使用离散权重：

$$
\lambda\in\{0,0.25,0.5,0.75,1.0\}
$$

$$
\lambda_i\sim\pi_\phi(\cdot\mid s_i)
$$

```python
policy = nn.Sequential(
    nn.Linear(state_dim, 128),
    nn.GELU(),
    nn.Linear(128, 64),
    nn.GELU(),
    nn.Linear(64, 5),
)
dist = torch.distributions.Categorical(logits=policy(state))
```

初期使用 categorical action，验证有效后再考虑 Beta distribution。

### 3.4 四种 Linear Policy 输入方案

**先比较 A 和 D。** 两者都能看到 Teacher 与 Student 对同一个目标 token 的预测。D 额外读取两个 decoder 的最后一层 hidden states。固定奖励、动作集合和决策粒度后，D 相对 A 的增益可以帮助判断内部表征是否值得额外的显存开销。

这里将输入表征和决策粒度分开设计。四种方案都先生成 `[B,L,128]` 的 token 特征，第 3.5 节再决定多少个位置共享一个蒸馏权重。

| 方案 | 每个位置的输入 | 进入 Linear 的维度 | 主要取舍 |
|---|---|---|---|
| A · 统计特征 | 两个完整分布的统计量及 GT 信息 | 10 → 64 → 128 | 成本低，丢失候选词之间的具体关系 |
| B · 对齐 Top-K | 两个模型对相同候选词的打分 | 每个候选 6 → 64 → 128 | 保留候选间分歧，忽略部分长尾 |
| C · Hidden States | 两个 decoder 的最后一层输出 | 各自投影到 128，再将 512 压到 128 | 可学习上下文表征间的关系，不显式提供预测概率 |
| D · 双分支 | C 与 A 的输出，或 C 与 B 的输出 | 256 → 128 → 128 | 联合使用内部表征和预测信息，需控制参数量差异 |

#### 输入如何对齐

以多语种 Whisper large-v2 和 small 为例，记 batch 大小为 $B$，目标序列长度为 $L$，词表大小为 $V$。下表为示例，实际维度从模型配置和输出读取。

| 张量 | 形状 | 来源 |
|---|---|---|
| $Z_T,Z_S$ | 各为 `[B,L,V]` | 两个模型的 `outputs.logits` |
| $H_T$ | `[B,L,1280]` | Teacher 的 `decoder_hidden_states[-1]` |
| $H_S$ | `[B,L,768]` | Student 的 `decoder_hidden_states[-1]` |
| $Y$ | `[B,L]` | 与 logits 对齐的目标 ID，忽略位置为 `-100` |

使用相同的 tokenizer、词表 ID、语言和任务前缀，以及相同的 GT 历史。检查第 $i$ 个 logits 对应的标签确实为 $y_i$。若模型已从 labels 生成右移后的 decoder 输入，不能再次错位。C 和 D 需开启 `output_hidden_states=True`。独立自由解码的两条序列可能存在插入和删除，不能直接沿位置拼接。

#### A · 从两个分布提取 10 个数

令 $p=\mathrm{softmax}(Z_T)$，$q=\mathrm{softmax}(Z_S)$。这里用温度 1 表示模型原始置信度，KD loss 的温度 $T$ 单独设置。每个位置按下列顺序输入 MLP。

| 索引 | 数值 | 观察的问题 |
|---|---|---|
| 0–1 | $H(p),H(q)$ | 两个预测各有多分散？ |
| 2–3 | $\max p,\max q$ | 两者各自有多相信首选词？ |
| 4–5 | $p(y),q(y)$ | 对正确词的支持程度如何？ |
| 6–7 | $D_{KL}(p\Vert q),D_{KL}(q\Vert p)$ | 两个方向上的分布差异有多大？ |
| 8 | 两个 argmax 是否相等 | 首选词是否一致？ |
| 9 | $p(y)-q(y)$ | Teacher 对正确词多给了多少概率？ |

第 10 个数可由第 5、6 个数推导，显式输入便于浅层网络利用。第 3.2 节的长度、训练进度等上下文变量可以在池化后另行加入，下面的示例保持 10 维输入。

#### B · 按 token ID 对齐 Top-K

假设正确词是 apple。Teacher 的前两名是 apple 和 apply，概率为 0.60、0.25。Student 的前两名是 apply 和 apple，概率为 0.50、0.35。只按排名拼接会把不同词放在同一列。按 ID 对齐后，Policy 能看到 Student 对 apple 少给了 0.25 的概率，同时对 apply 多给了 0.25。

每个位置取两边 Top-K 的并集并强制加入 GT。对每个唯一候选 $v$ 构造

$$
x_v=[p(v),q(v),p(v)-q(v),\log p(v),\log q(v),\mathbf 1(v=y)].
$$

当 $K=16$ 时，最多有 33 个候选。共享 MLP 处理 `[B,L,33,6]`，对候选轴去重并做 masked mean，得到 `[B,L,128]`。概率来自完整词表归一化。这里 ID 只用于对齐，若需要模型识别具体词义，可另加共享 token embedding。

#### C · 两个独立的投影层

分别使用 LayerNorm、Linear 和 GELU 得到 $u=f_T(H_T)$ 和 $v=f_S(H_S)$。拼接 $[u,v,|u-v|,u\odot v]$ 后进入 Linear。前两项保留各自的信息，后两项让 Policy 学习两者的交互。投影后的坐标未必语义对齐，建议增加仅拼接 $[u,v]$ 的对照实验。

#### D · 联合使用两个分支

默认用 D 表示 C+A，另用 D-topk 表示 C+B。先在同一 token 上融合特征，再跨位置池化，避免在比较两个模型之前就平均掉局部分歧。

```mermaid
flowchart TD
    T[Teacher] --> HT[Teacher 投影]
    S[Student] --> HS[Student 投影]
    T --> P[两组 logits 与 GT]
    S --> P
    HT --> C[隐藏层特征融合]
    HS --> C
    P --> A[统计量或对齐 Top-K]
    C --> F[逐位置拼接与 MLP]
    A --> F
    F --> M[按决策粒度池化]
    M --> O[五个权重的动作分布]
```

### 3.5 决策粒度与奖励归因

| 决策粒度 | 池化方式 | 动作 logits | 如何评估 |
|---|---|---|---|
| Batch | 先逐句平均，再对有效样本平均 | `[5]` | 与第 8 节一致，五次更新覆盖全部动作 |
| Utterance | 每句只平均有效 token | `[B,5]` | 固定其他句权重，只改变选中句，或采样联合动作 |
| Group | 每句按组分别平均 | `[B,G,5]` | 逐组比较，空组跳过，详见第 6 节 |
| Token | 保留位置轴 | `[B,L,5]` | 排除忽略位置，使用联合动作或局部反事实 |

**五次反事实更新只能完整覆盖单个五选一动作。** 例如两句话分别选择权重时，共有 25 种组合。让两句话同时取 0、0.25、0.5、0.75、1 只测到了其中 5 种，无法判断第一句适合 0.25、第二句适合 0.75 的情况。

### 3.6 PyTorch 参考实现

下面的模块实现 A、B、C、D 和 D-topk，支持 batch、utterance、token 三种输出。Group 版本可使用 `encode` 返回的特征和分组掩码单独聚合。模块默认使用 FP32 参数，输入为未做解码限制的有限 logits。训练数据应提前去掉全为忽略标签的样本。

```python
import torch
from torch import nn
from torch.distributions import Categorical


def mlp(d, h, out=128):
    return nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, out))


def masked_mean(x, valid, dim):
    m = valid.unsqueeze(-1)
    return x.masked_fill(~m, 0).sum(dim) / m.sum(dim).clamp_min(1)


@torch.no_grad()
def prediction_features(zt, zs, labels, topk=False, k=16):
    a = zt.float().log_softmax(-1)
    b = zs.float().log_softmax(-1)
    y = labels.masked_fill(labels == -100, 0).unsqueeze(-1)
    if topk:
        k = min(k, a.size(-1))
        ids = torch.cat([a.topk(k).indices, b.topk(k).indices, y], -1)
        ids = ids.sort(-1).values
        keep = torch.ones_like(ids, dtype=torch.bool)
        keep[..., 1:] = ids[..., 1:] != ids[..., :-1]
        la, lb = a.gather(-1, ids), b.gather(-1, ids)
        p, q = la.exp(), lb.exp()
        x = torch.stack([p, q, p-q, la, lb, (ids == y).float()], -1)
        return x, keep

    p, q = a.exp(), b.exp()
    pt, it = p.max(-1)
    ps, js = q.max(-1)
    gt = p.gather(-1, y).squeeze(-1)
    gs = q.gather(-1, y).squeeze(-1)
    x = torch.stack([
        -(p*a).sum(-1), -(q*b).sum(-1), pt, ps, gt, gs,
        (p*(a-b)).sum(-1), (q*(b-a)).sum(-1),
        (it == js).float(), gt-gs
    ], -1)
    return x, None


class KDPolicy(nn.Module):
    def __init__(self, mode="D", dt=1280, ds=768, k=16):
        super().__init__()
        if mode not in ("A", "B", "C", "D", "D-topk"):
            raise ValueError(mode)
        self.mode, self.k = mode, k
        self.topk = mode in ("B", "D-topk")
        if mode != "C":
            self.pred = mlp(6 if self.topk else 10, 64)
        if mode != "A" and mode != "B":
            def proj(d):
                return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128),
                                     nn.GELU())
            self.t, self.s = proj(dt), proj(ds)
            self.hidden = nn.Sequential(nn.Linear(512, 128), nn.GELU())
        if mode.startswith("D"):
            self.fuse = mlp(256, 128)
        self.head = mlp(128, 64, 5)
        self.register_buffer("weights", torch.linspace(0, 1, 5))

    def encode(self, labels, zt=None, zs=None, ht=None, hs=None):
        parts = []
        if self.mode != "C":
            x, keep = prediction_features(zt, zs, labels, self.topk, self.k)
            x = self.pred(x)
            parts.append(x if keep is None else masked_mean(x, keep, 2))
        if self.mode not in ("A", "B"):
            u = self.t(ht.detach().float())
            v = self.s(hs.detach().float())
            parts.append(self.hidden(torch.cat([u, v, (u-v).abs(), u*v], -1)))
        return parts[0] if len(parts) == 1 else self.fuse(torch.cat(parts, -1))

    def forward(self, labels, level="batch", **inputs):
        x = self.encode(labels, **inputs)
        valid = labels != -100
        if level in ("batch", "utterance"):
            x = masked_mean(x, valid, 1)
            if level == "batch":
                x = masked_mean(x, valid.any(1), 0)
        elif level != "token":
            raise ValueError(level)
        return Categorical(logits=self.head(x))
```

Policy 输入与 ASR 计算图断开，两个投影层和 MLP 仍通过 Policy loss 学习。真实 Student 的 CE 和 KL 要用保留梯度的 Student logits 计算。显存紧张时，沿 $L$ 分块调用 `prediction_features`，每块保留完整词表，拼回小维度特征后再池化。B 节省投影参数，示例仍会计算全词表 log-softmax。

## 4. Counterfactual Reward：核心方案

### 4.1 基本原理

从同一个 Student checkpoint 出发，在相同训练 batch 上尝试多个候选权重，并在独立 reward batch 上评估更新效果。

```mermaid
flowchart TD
    A[Teacher + Student predictions] --> B[State feature extraction]
    B --> C[Lightweight Policy]
    C --> D1[Candidate weight 1]
    C --> D2[Candidate weight 2]
    C --> D3[Candidate weight 3]
    D1 --> E1[Virtual Student update]
    D2 --> E2[Virtual Student update]
    D3 --> E3[Virtual Student update]
    E1 --> F[Independent reward batch]
    E2 --> F
    E3 --> F
    F --> G[Relative rewards]
    G --> H[Policy update]
    H --> I[Sample weight for actual Student update]
```

对候选 action k，使用一阶 SGD 表示临时更新：

$$
\theta'_k=\theta-\eta\nabla_\theta L(\theta,\lambda_k;B_{train})
$$

Reward 定义：

$$
R_k=-L_{CE}(\theta'_k;B_{reward})
$$

也可以使用负 WER，但单步更新后 WER 可能没有变化，因此推荐 CE 作为 dense reward，并定期用 WER 验证其相关性。

### 4.2 相对固定 KD 的奖励

$$
R_k^{rel}=L_{CE}(\theta'_{0.5};B_{reward})-L_{CE}(\theta'_k;B_{reward})
$$

正 reward 表示该 action 优于固定权重 0.5 的临时更新。固定 baseline 不改变期望奖励的最优策略，作用主要是减少无关波动、改善比较。

### 4.3 Policy 优化

如果枚举所有五个 action，直接使用 full-information 期望奖励目标：

$$
L_{policy}=-\sum_k\pi_\phi(\lambda_k\mid s)\operatorname{stopgrad}(R_k)+\beta\sum_k\pi_k\log\pi_k
$$

如果从 Policy 采样多个 action，可使用 REINFORCE，或者比较同组相对奖励：

$$
A_k=\frac{R_k-\overline R}{\operatorname{std}(R)+\epsilon}
$$

$$
L_{policy}=-\frac1K\sum_k\log\pi_\phi(\lambda_k\mid s)\operatorname{stopgrad}(A_k)
$$

这是 GRPO-style 相对奖励思路，并非完整 GRPO。小样本组归一化可能增加偏差；可优先使用固定 KD 作为 action-independent baseline。若所有 reward 一致，则没有有效区分信号。

### 4.4 必须解决的粒度问题

第一版建议采用 **batch-level 单一权重**，因为一个 batch 的 Student 更新只有一个整体结果，不能直接把 batch reward 当作每条语音独立的因果收益。

进一步实现 utterance-level 决策时，可以：

- 对每条语音进行独立 virtual update（成本较高）；
- 保持其他样本权重固定，仅改变目标样本权重，比较 marginal reward；
- 采样整组样本权重向量，以 joint action 的 log probability 和 batch reward 更新 Policy，但 credit assignment 更困难。

### 4.5 计算优化

- 复用冻结 Teacher 的 logits。
- 优先只对 LoRA 或部分 Student 参数执行 virtual update。
- 每轮只评估 2–3 个候选 action，必要时加入固定 KD baseline。
- 所有分支从相同参数、optimizer state、随机状态开始，避免真实 Student 被临时更新污染。
- 若真实优化器是 AdamW，优先复制或函数式模拟其状态；SGD virtual update 是近似，需要验证与真实更新的相关性。

## 5. Gradient-aware Policy

Teacher 预测置信度高，不代表 KD 梯度一定有利于 Student。

$$
g_{CE}=\nabla_\theta L_{CE},\qquad g_{KD}=\nabla_\theta L_{KD}
$$

$$
c=\frac{g_{CE}^\top g_{KD}}{\|g_{CE}\|\|g_{KD}\|+\epsilon}
$$

将梯度 norm、cosine similarity、norm ratio 加入 state。可仅计算最后一层或 LoRA 参数的梯度。

- 梯度一致：局部更新方向相近。
- 梯度冲突：KD 可能影响 CE 优化，但不代表长期有害。
- 梯度正交：两个目标的局部更新方向不同，不保证存在额外有效知识。

对于 SGD，可以复用梯度组合候选更新：

$$
g_\lambda=(1-\lambda)g_{CE}+\lambda g_{KD}
$$

还可使用独立 reward batch 梯度 $g_r$ 进行一阶效用估计：

$$
R_\lambda\approx\eta g_r^\top g_\lambda
$$

但该近似对 λ 是线性的，可能偏好边界权重，无法充分反映非线性更新效应。适合作为候选筛选或低成本 baseline，而不是未经验证替代真实 virtual update。

## 6. Group-level KD 扩展

按照 Teacher / Student 对 GT 的置信度划分 token：

| Group | Teacher | Student | 研究假设 |
|---|---|---|---|
| 1 | 高 | 低 | Teacher 可能有较大帮助 |
| 2 | 低 | 低 | 可能需要更多 GT 监督 |
| 3 | 低 | 高 | 可能需要降低 KD 强度 |
| 4 | 高 | 高 | KD 的边际收益可能较小 |

以上只是研究假设，权重由 Policy 学习。

$$
L=\frac1N\sum_j[(1-\lambda_{g(j)})L_{CE,j}+\lambda_{g(j)}L_{KD,j}]
$$

也可根据低频词、专有名词、师生预测正确性划分 group。四组各五个权重构成 625 种联合 action，应使用 factorized policy 或逐组反事实比较，不建议全部枚举。

## 7. Training-aware RL：长期目标扩展

将 Student 训练过程建模为 MDP：

$$
s_t=\operatorname{features}(\theta_t,B_t,t),\quad a_t=\lambda_t
$$

$$
\theta_{t+1}=\operatorname{OptimizerStep}(\theta_t,a_t,B_t)
$$

$$
J(\phi)=\mathbb E_{\pi_\phi}\left[\sum_t\gamma^tR_t\right]
$$

可将独立 reward 数据上的 loss 改善作为即时 reward，最终 WER 作为长期评价。Value model 预测未来累计收益，PPO 用于多步决策。

只有在多步决策能够提供超越单步 bandit / meta-learning 的收益时，才有必要引入复杂 Actor-Critic 架构。Student 参数和 optimizer state 持续变化，统计特征只是部分可观测状态，不能保证满足严格 Markov 性。

## 8. 推荐训练流程（第一版）

第一版先用 A 或 D 做 batch-level 决策。五个候选分支在独立的同一份 reward batch 上比较。下面是第 3.6 节的接入伪代码，虚拟更新和评估函数需要由训练框架提供。

```python
policy = KDPolicy(mode="D").to(device)
policy_optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)
teacher.eval()
for train_batch, reward_batch in loader:
    labels = train_batch["labels"]
    with torch.no_grad():
        t = teacher(**train_batch, output_hidden_states=True)
        s = student(**train_batch, output_hidden_states=True)
    inputs = dict(labels=labels, zt=t.logits, zs=s.logits,
                  ht=t.decoder_hidden_states[-1],
                  hs=s.decoder_hidden_states[-1])
    dist = policy(level="batch", **inputs)
    rewards = []
    for weight in policy.weights.tolist():
        # 每次从同一初始状态出发，重新前向以计算 Student 梯度。
        tmp = virtual_update(student, optimizer, train_batch, t.logits, weight)
        with torch.no_grad():
            rewards.append(-evaluate_ce(tmp, reward_batch).item())
        del tmp
    r = dist.probs.new_tensor(rewards)
    policy_loss = -(dist.probs * (r - r[2])).sum()
    policy_optimizer.zero_grad()
    policy_loss.backward()
    policy_optimizer.step()

    with torch.no_grad():
        action = policy(level="batch", **inputs).sample()
        weight = policy.weights[action].item()
    update_student(student, optimizer, train_batch, t.logits, weight)
```

示例学习率是起点。首次 Student 前向只提取状态，真实更新须重新前向。若启用 dropout，需控制各候选的随机状态。若改为逐句采样，先得到形状为 `[B]` 的 CE、KD 和权重，再按句计算加权损失。沿用单个 batch 奖励时，联合动作的 log probability 为各句 log probability 之和，不能复用上面五项期望奖励公式。

Policy 只在训练阶段使用，ASR 推理阶段无需 Policy 或 Teacher。

## 9. 实验计划

### Stage 0：Oracle / 可行性验证

在多个 Student checkpoint 上，比较不同权重对相同训练 batch 的临时更新收益。使用多个独立 reward batch 检验结果稳定性，避免把随机评估噪声误认为权重差异。

观察：最优权重分布、相对固定 KD 的收益、reward ranking 稳定性、CE 与 WER 改善的相关性。Oracle 是局部收益参考，不是最终 WER 的严格上界。

### Stage 1–5

| 阶段 | 内容 |
|---|---|
| 1 | Batch-level MLP + discrete action + bandit |
| 2 | Counterfactual reward 与普通 before/after reward 对比 |
| 3 | 增加 gradient-aware state，进行消融 |
| 4 | 扩展到 utterance-level / group-level |
| 5 | 跨数据集、Student checkpoint / model 泛化实验 |

### Linear 输入消融顺序

| 顺序 | 对照 | 要回答的问题 |
|---|---|---|
| 1 | 固定 0.5、A、D | 自适应策略有无收益？加入 hidden states 是否进一步改善？ |
| 2 | C、D | 直接提供预测统计量能否补充内部表征？ |
| 3 | A、B，随后 D、D-topk | 对齐候选词的细粒度信息是否有用？ |
| 4 | D 仅拼接、D 完整交互、D 加梯度特征 | 增益来自哪一类信息？ |
| 5 | 最佳输入下比较 batch 和 utterance | 更细的决策是否值得额外反事实计算？ |

在 dev 上选择配置，保留 test 作最终评估。先固定决策粒度与奖励口径，再比较不同输入。记录 WER、选中各权重的比例、参数量、峰值显存和每千步耗时。若 D 明显优于 A，补一个参数量接近 D 的加宽版 A，检查增益是否只来自网络容量。

### Baselines

| 方法 | 目的 |
|---|---|
| CE only | 无蒸馏基线 |
| Fixed KD（多个 λ，含 0.5） | 最重要的蒸馏基线 |
| Random KD | 排除随机扰动收益 |
| Confidence-based KD | 与人工规则比较 |
| Scheduled KD | 与训练阶段调度比较 |
| Oracle KD | 局部自适应收益参考 |
| Supervised reward / action predictor | 验证 RL 是否必要 |
| Differentiable meta-weighting | 与可微双层优化比较 |
| Original Q-Former Policy | 与旧架构比较 |
| Counterfactual RL KD | 新核心方法 |
| Gradient-aware RL KD | 完整方法 |

建议模型：Whisper small（Student）与 Whisper large-v2（Teacher）。数据：LibriSpeech、Common Voice English。控制 Student 初始化、训练数据、LR、optimizer、训练步数；额外报告计算预算匹配的对照、训练耗时和显存。Reward 数据不得使用最终 test set；最好与最终模型选择用的 dev set 分开。报告多随机种子 WER、权重分布及分组结果。

## 10. 创新性与风险

动态 KD 权重本身不是充分的创新点。潜在贡献在于：

1. 以反事实 Student optimization 衡量 Teacher knowledge 的实际效用。
2. 使用梯度信息描述师生知识迁移的优化状态。
3. 通过低维 action 改善 ASR 蒸馏中的 reward credit assignment。
4. 探究不同样本、词类、训练阶段的蒸馏需求及跨数据集泛化。

关键风险：单步代理 reward 不代表长期 WER；Oracle 权重差异可能来自噪声；简单监督学习或 meta-learning 可能优于 RL；virtual update 的额外成本可能抵消收益。如果枚举全部 action 即可得到稳定 reward，full-information bandit 或直接 reward regression 可能更合适。必须用实验论证 RL 的必要性，不预设其一定更优。

## 11. 相关研究线索（待核验）

以下链接来自前一轮讨论，仅作为后续检索入口，尚未逐篇核验算法、书目信息或创新性重叠程度：

- [AdaKD: Dynamic Knowledge Distillation of ASR Models](https://arxiv.org/abs/2405.08019)
- [Self-Adaptive Distillation for Multilingual Speech Recognition](https://research.google/pubs/self-adaptive-distillation-for-multilingual-speech-recognition-leveraging-student-independence/)
- [Sample-wise loss reweighting](https://aclanthology.org/2021.findings-emnlp.270/)
- [Dynamic Knowledge Distillation](https://aclanthology.org/2021.emnlp-main.31/)
- 后续重点检索：RL-based KD、learning to reweight examples、bilevel optimization、gradient alignment、contextual bandits for loss weighting。

## 12. 最终建议

先不使用 Q-Former、token-level Beta distribution 和复杂 PPO 联合训练。采用轻量 MLP 与离散权重，优先做 Oracle 实验，确定动态蒸馏确实存在可利用的收益，再逐步增加反事实奖励、梯度特征和决策粒度。

**把 Policy Network 做简单，把 Reward 和学习机制做扎实。**

本方案属于研究设计，尚未通过实验验证，不保证超过固定 KD 或具备独立论文创新性。
