# SubspaceNet 阵列失配实验复现指导

> 论文: D. H. Shmuel, J. P. Merkofer, G. Revach, R. J. G. van Sloun, N. Shlezinger,
> *"SubspaceNet: Deep Learning-Aided Subspace Methods for DoA Estimation"*
> 对应章节: **Section IV-B-4 "Array Miscalibration" + Fig. 9**（另见 Sec. IV-A 实验设置）
>
> 目标仓库: `D:\SubspaceNet`（shmueldo/SubspaceNet 官方实现 + 本地 CUDA 适配）
> 复现位置: **不本机执行**，本文档提供规格与脚本，实际实验在 SSH 专用服务器上跑。
>
> **文档导航**：§1–§3 是"必须先搞清的规格与陷阱"（读这三节就能避开 90% 的坑）；§4–§6 是数据/训练/资源的具体配置；§7–§9 是可直接执行的脚本与部署命令；**§10.5 说明本文档为何不依赖 Appendix，以及 Sec. IV-C 为什么必读**；§11–§12 是检查清单与总结。

---

## 1. 实验规格：论文到底做了什么

### 1.1 共同设置（Sec. IV-A + IV-B-4）

| 项目 | 取值 | 出处 |
|---|---|---|
| 阵元数 N | 8（半波长均匀线阵 ULA） | Sec. IV-A-1 |
| 信源数 M | **2**（失配实验专用） | Sec. IV-B-4 首段 |
| 信源性质 | **non-coherent**（非相干） | Sec. IV-B-4 首段 |
| 信号类型 | NarrowBand（窄带，式 (1)） | Sec. IV-A-1 |
| DoA 生成 | 在 $[-\pi/2,\pi/2]$ 上均匀随机 | Sec. IV-A-1 |
| SNR | $10\log_{10}\sigma_S^2/\sigma_V^2$，失配实验为 **10 dB** | Sec. IV-A-1/2 |
| 快拍数 T | 论文失配节未明写（推荐 T=100） | 推断 |
| 评估指标 | RMSPE（式 (16)） | Sec. IV-A-3 |
| Monte Carlo | **5000 次平均** | Sec. IV-B 首段 |
| $\hat M$ | 评估时**固定为真实 M**（对消"数源不准"的影响） | Sec. IV-B 首段 |
| 每个失配水平训练一个模型 | 是——"trained ... for a given array" | Sec. III-E |

### 1.2 场景一：阵元间距失配（Fig. 9(a)）

相邻阵元间距 = 标称半波长 $d$ + 随机扰动 $\delta_m \sim U(-\eta,\eta)$，导向矢量变为论文式 (21)：

$$[\boldsymbol a(\theta)]_m = e^{-2\pi j\frac{(d+\delta_m)(m-1)}{c}\sin\theta},\quad m\in\{1,\dots,N\}$$

- **扫描变量**：$\eta$，Fig. 9(a) 横轴为 **0.025 / 0.05 / 0.10 / 0.15**
- **论文原话**："for different values of $\eta\in[0.025d,0.15d]$, i.e., a maximum deviation of 30% from the calibrated spacing"
- 结论：经典子空间方法随 $\eta$ 增大而明显劣化，SubspaceNet 增强后曲线基本平坦

### 1.3 场景二：导向矢量加噪（Fig. 9(b)）

不扰动几何，直接给每个阵元导向矢量分量叠加零均值复高斯噪声，方差 $\sigma_{sv}^2$：

$$[\boldsymbol a(\theta)]_m \leftarrow [\boldsymbol a(\theta)]_m + \mathcal{CN}(0,\sigma_{sv}^2)$$

- **扫描变量**：$\sigma_{sv}^2$，Fig. 9(b) 横轴为 **0 / 0.25 / 0.5 / 0.75**
- **论文原话**："for both $\sigma_{sv}^2=0.75$ and $\eta=0.075d$"（说明两个场景的"最难点"分别是这两个值）
- 结论：经典方法对导向矢量污染**极其敏感**，随方差增大迅速崩坏；SubspaceNet 差距随污染程度拉大

### 1.4 论文明确写了的量 vs 必须自己定的量

**论文写了的（Sec. IV-A-2 末段，原文）**：

> "All data-driven DoA estimators are trained on the same data, comprised of $J = 45000$ samples corresponding to SNR of 10 dB (unless stated otherwise). When evaluating the data-driven estimators with varying number of sources, the data is comprised of all considered values of $M$, and training is followed by **adaption to the considered value of $M$ using 8000 samples with $M$ sources**."

即：**训练集 45000 样本、SNR=10 dB**，并且**对每个 M 各有一个 8000 样本的适配集**。所以"每个失配水平/每个 M 训练一个模型"是有论文依据的，不是我们的臆测。

**论文没写的（必须自己定）**：

| 未明确项 | 本文建议 | 理由 |
|---|---|---|
| 失配实验训练时用多大的失配 | **逐点匹配**（每个失配水平用它自己的失配训练一个模型，脚本默认 `--train_levels matched`），另补 `--train_levels single --train_at 0.0` 与 `--train_at 0.15` 两组消融（见 §8） | `IV-B-4` 完全没写训练协议；论文其它实验凡是"训练条件≠评估条件"都明说了（宽带、低 SNR），失配这一节什么都没说，故取"训练=评估"作为主口径；论文 Sec. III-E 只说 "trained in a supervised manner with sufficient data **for a given array**" |
| 快拍数 T | 100 | 论文失配节未写；取充裕快拍以隔离失配这一单一变量（失配实验不考察 AS4） |
| 训练样本量 | 45000（脚本默认，与论文一致） | 论文 Sec. IV-A-3 原文 $J=45000$；显存/时间不够时再下调，见 §6 与 §16 |

> ⚠️ **"逐点匹配"的代价**：4 个失配水平就是 4 个模型、4 份训练数据，训练时间是单模型的 4 倍。这是忠实复现 Fig. 9 的必要代价——用单一失配训练的模型去评估其它失配水平，衡量的是另一件事（那正是 §8 的消融 E3）。

> ⚠️ **代码不支持"混合 M 训练"**：`src/system_model.py:43` 的 `SystemModelParams.M` 是**单个整数**（`set_parameter("M", 2)`），数据集与模型都绑定单一 M。因此论文那套"用所有 M 的混合数据预训练 + 每个 M 用 8000 样本适配"的流程**在本仓库里无法直接照搬**。
> 好消息：失配实验固定 M=2，本来就是单 M 场景，**直接用一个 M=2 的数据集训练即可**，不构成阻塞。只是不要误以为可以复用 Table I 那套混合 M 的数据集。

---

## 2. ⚠️ 第一号陷阱：论文的 $\eta$ 与代码的 `eta` 不是同一个东西

`src/system_model.py:161-188` 里失配是这么加的：

```python
uniform_bias = np.random.uniform(-bias, bias, size=1)          # 所有阵元共享 (!)
mis_distance = np.random.uniform(-eta, eta, size=N)            # 每个阵元独立
mis_geometry_noise = np.sqrt(sv_noise_var) * np.random.randn(N)
return np.exp(-2j*np.pi*f_sv*(uniform_bias + mis_distance + self.dist[...])*self.array*np.sin(theta)) + mis_geometry_noise
```

其中 `self.dist["NarrowBand"] = 1/2`，`self.array = [0,1,...,N-1]`。于是：

$$\text{实际间距} = \underbrace{0.5}_{\text{半波长}} + \underbrace{\delta_m}_{\sim U(-\eta,\eta)} \quad\Longrightarrow\quad \text{相对偏离} = \frac{\eta}{0.5} = 2\eta$$

| 代码 `eta` | 实际间距范围 | 相对标称间距的最大偏离 |
|---|---|---|
| 0.025 | 0.475 ~ 0.525 | 5% |
| 0.05 | 0.45 ~ 0.55 | 10% |
| 0.10 | 0.40 ~ 0.60 | 20% |
| **0.15** | **0.35 ~ 0.65** | **30%** ← 论文说的就是这一行 |

**结论与操作**：

1. **直接把 0.025/0.05/0.10/0.15 填进 `eta` 即可**，与论文数值一致，不要再去乘 0.5 或除 0.5。
2. **论文自身就自相矛盾，而且矛盾的一方正好证明了本节的映射**。原文两句紧挨着的话：
   - 式(21) 之前："$\delta_m\sim U(-\eta,\eta)$) where **$\eta$ is the percentage of deviation from the nominal spacing**"（说 η 是百分比）
   - 式(21) 之后："for different values of $\eta\in[0.025d,0.15d]$, i.e., **a maximum deviation of 30% from the calibrated spacing**"（说 η 是长度量，带单位 $d$，且 0.15 = 30%）

   后一句只有在 $\eta$ 是**绝对偏移量**（相对 $d=0.5$ 归一化后 $0.15/0.5=30\%$）时才自洽。所以"η 是百分比"是论文措辞失误，**以式(21) 的记号和数值陈述为准**。写作时用"$\eta$ 为相对半波长的绝对偏移量，最大偏离标称间距 30%"来表述最安全。
2b. **代码的 docstring 也是这个意思**：`src/system_model.py:35` 把 `eta` 注释为 `Level of deviation from sensor location`（"传感器位置的偏离**量**"），而不是"偏离百分比"。三处证据（式(21) 记号、"30%"那句、代码 docstring）互相印证。
3. `bias` 是**所有阵元共用的一个**位置偏置（`size=1`），物理上是随机阵列相位中心平移，与论文描述的失配机制无关（代码 docstring 亦区分：`eta` = "Sensor location deviation"，`bias` = "Sensor bias deviation"，见 `src/system_model.py:35-36`）。**必须显式 `bias=0`**，否则会额外引入最多 $0.05\times2\pi\times7=1.26\pi$ 的相位误差（0.05 是 `main.py` 里的历史默认值），把失配曲线整体压低、结论失真。
4. `sv_noise_var` 就是论文的 $\sigma_{sv}^2$，**语义完全一致**，可直接填 0/0.25/0.5/0.75。
5. 注意式 (21) 的**累加**语义：论文写 $(d+\delta_m)(m-1)$，代码写 $(\text{bias}+\delta_m+d)\cdot m_{\text{index}}$，二者都等价于"第 $m$ 段间距独立扰动"，一致。

---

## 3. ⚠️ 第二号陷阱：RMSPE 的度/弧度缩放 bug（决定你能否对齐论文数字）

`src/criterions.py:190-214` 的最终评估指标：

```python
error = (((p - doa) * np.pi / 180) + np.pi / 2) % np.pi - np.pi / 2
rmspe_val = (1 / np.sqrt(len(p))) * np.linalg.norm(error)
```

`doa` 与 `p` 都是**度**（调用处 `evaluate_model_based` 传的是 `doa * R2D`、`predictions` 也是度）。代码想把度转弧度，于是乘了 `np.pi/180`，但**环绕区间仍然用的 `np.pi/2`（度为量纲）**。结果是：

- 数值上等价于"把角度误差先除以 $180/\pi$，再无意义地 mod 一次"
- **输出值 = 真实角度误差(度) × π/180 ≈ 真实值 ÷ 57.2958**

我实测验证过（`pred=[1,3], doa=[0,0]`）：

```
RMSPE 参考实现输出 = 0.03902674850578186
真实 RMSE (度)     = 2.23606797749979
比值               = 0.0174532925199433 = π/180
```

**这意味着**：论文 Table I/II/III 与 Fig. 9 纵轴的**绝对数字都被压缩了 57.3 倍**，它们不是"度"。例如 Table II 里 `Root-MUSIC = 26.3560`，换算成真实角度误差是约 $26.36\times57.2958\approx1510°$ —— 这显然不是角度，而是"完全失效"的数值表现。

### 3.1 好消息：归一化方式其实是对的（顺手排除一个嫌疑点）

论文式(16) 为 $l = \min_{\boldsymbol P}\big(\frac{1}{M}\|\mathrm{mod}_\pi(\boldsymbol\theta - \boldsymbol P\hat{\boldsymbol\theta})\|^2\big)^{1/2}$，即 $1/\sqrt{M}$ 倍的误差范数。代码 `rmspe_val = (1/np.sqrt(len(p))) * np.linalg.norm(error)` 中 `p` 是**过滤掉 0 之后的预测数组**，在 $\hat M = M$ 时 $1/\sqrt{M}$ 与论文的 $1/\sqrt M$ **完全等价**（$\frac{1}{\sqrt M}\|\boldsymbol e\|_2 = \sqrt{\frac1M\|\boldsymbol e\|_2^2}$）。

- **失配实验按论文固定 $\hat M = M = 2$，这一项完全对齐**，不用改 ✅
- 仅在 $\hat M < M$ 时有细微差别：论文恒除以 $M$，代码除以 $\hat M$（相差 $\sqrt{M/\hat M}$）。做 §8 的"估计 $\hat M$"补充实验时需要注意这一点
- 论文 reference `[41]` 确实是 RMSPE 的出处（Routtenberg & Tabrikian, *Bayesian parameter estimation using periodic cost functions*, IEEE TSP 2012，论文 .md 第 544 行），与之相符

也就是说：**式(16) 的归一化和置换不变性在代码里都实现对了，出问题的只有度/弧度这一个点** —— 这反而让 57.3 倍的结论更干净（不是多个 bug 叠加出来的）。

**你应该怎么做（二选一，并在文中说明）**：

| 目的 | 做法 |
|---|---|
| **对齐论文曲线形状与数字** | 复用 `src/criterions.RMSPE` 原样，纵轴标注"参考实现 RMSPE（含 π/180 缩放）"。所有方法受到同一缩放，**相对比较与曲线形状完全有效** |
| 得到**有物理意义**的角度误差 | 用下面这段修正版（全程度域 mod 180），或把现有输出乘 $180/\pi$ 作为"角度 RMSPE [°]" |

```python
def rmspe_degrees(predictions, doa):
    """物理意义正确的 RMSPE，单位: 度。与原实现恒差 180/pi。"""
    pred = np.asarray(predictions, float).ravel()
    pred = pred[pred != 0.0]                      # 式 (16): M_hat < M 时补零
    doa = np.asarray(doa, float).ravel()
    best = np.inf
    for p in permutations(pred, len(pred)):
        err = (((np.asarray(p) - doa) + 90.0) % 180.0) - 90.0   # 度域 mod 180
        best = min(best, np.linalg.norm(err) / np.sqrt(len(pred)))
    return best
```

> 推荐做法：**两套都算并都报**（`reproduce_array_mismatch.py` 已同时输出 `rmspe_ref` / `rmspe_deg` / `rmspe_fixed` 三个口径），
> 对齐论文用前者，讨论物理精度用后者，避免审稿人质疑。

---

## 4. 数据管线：怎么把失配灌进数据里

### 4.1 关键事实

- 失配在 `Samples.samples_creation()` → `self.steering_vec(theta)` 生成观测矩阵 $X=A(\theta)S+V$（`src/signal_creation.py:125`）时注入
- `create_dataset()`（`src/data_handler.py:101-110`）在 **10000 次循环里每次重新调用** `samples_creation`，所以**每个样本的阵列几何都是独立新抽的**，模型看到的是失配的分布而不是某个固定阵列 ✅ 这正是复现需要的
- 算法一侧（MUSIC / Root-MUSIC / MVDR）在做谱搜索时用 `nominal=True` 拿**标称理想**导向矢量（`src/methods.py:270`、`src/methods.py:641`），与数据生成端不一致 —— 这个不一致**就是失配**，也是经典方法性能下降的根源 ✅ 逻辑正确

### 4.2 测试集构建要求

| 要求 | 做法 | 原因 |
|---|---|---|
| 每个失配水平一个测试集 | 独立目录 `data/datasets/array_mismatch_{scenario}/test/` | 文件名只含 `eta/sv_noise_var/bias`，同名会互相覆盖 |
| 各水平**共享同一批 DoA 与噪声** | 生成每个测试集前调用同一个 `set_unified_seed(1234)` | 保证曲线差异只来自失配，而非不同的随机角度；否则 5000 次 MC 也压不住组间差异 |
| 测试样本数 = 5000 | `n_test = 5000` | 对齐论文的 5000 次 Monte Carlo |
| 评估用该系统模型对象 | `SystemModel(make_params(eta=该水平))` | Root-MUSIC/ESPRIT 的 `steering_vec` 与频率依赖它 |

> ⚠️ `set_unified_seed()` 会同时重置 `random`/`numpy`/`torch`，因此**在两次 `create_dataset` 之间不要插入其它随机操作**（含 `model.eval()` 之外的任何采样），否则共享样本的保证会被破坏。

### 4.3 直接改 `main.py` 的最简路径（想快速出单点结果时用）

`main.py:78-89` 就是失配参数的注入口，改这三行即可：

```python
system_model_params = (
    SystemModelParams()
    .set_parameter("N", 8).set_parameter("M", 2)      # 2 个数源
    .set_parameter("T", 100).set_parameter("snr", 10)
    .set_parameter("signal_type", "NarrowBand")
    .set_parameter("signal_nature", "non-coherent")
    .set_parameter("eta", 0.15)          # ← 场景一扫描这个
    .set_parameter("bias", 0.0)          # ← 必须置 0
    .set_parameter("sv_noise_var", 0.0)  # ← 场景二扫描这个
)
```

并将 `scenario_data_path = "array_mismatch_spacing"`（`main.py:46`）以免和已有数据混在一起。
**缺点**：一条命令只能跑一个失配水平，扫描要多跑十几次；建议用 §7 的脚本。

---

## 5. 训练配置：怎么对齐论文

论文 Sec. IV-A-2 给出的**架构与优化器**（必须照抄的部分）：

| 项目 | 论文值 | 代码位置 |
|---|---|---|
| 编码器 3 层 CNN 输出通道 | 16, 32, 64 | `src/models.py:296-298` ✅ 已一致 |
| 解码器 3 层 DCNN 输出通道 | 32, 16, 1 | `src/models.py:299-301` ✅ 已一致 |
| 卷积核 | 2×2（所有层） | 同上 ✅ |
| 激活函数 | AReLU（正负部分拼接） | `src/models.py:328-340` ✅ |
| 后处理 | $\hat R = KK^H+\epsilon I_N$，$\epsilon=1$ | `src/models.py:387-389` |
| 可训练参数量 | 41,761 | 可直接 `sum(p.numel() for p in model.parameters())` 验证 |
| 优化器 / 学习率 | Adam，$\mu=0.001$ | `main.py:166` 当前是 `1e-5` ⚠️ **建议改回 1e-3** |
| 训练用可微子空间方法 | Root-MUSIC | `set_diff_method("root_music")` ✅ |
| 每 epoch | 打乱后分 B 个 batch | `src/training.py:281-283` |

**需要注意的代码行为**：

1. `TrainingParams.set_training_dataset()`（`src/training.py:262-287`）内部会再做一次 `train_test_split(test_size=0.1)`，而训练时**只用切出来的 90%**，剩下的 10% 仅用于验证。所以 `n_train=10000` 实际只有 9000 参与梯度更新。
2. `train_model` 用 `batch_size=1` 跑验证集、逐样本求 loss（`src/training.py:284-286`）非常慢；脚本里可把验证集降到 500 条。
3. `train()` 里的 `tensorboard`-style 逐 epoch checkpoint 没必要，直接调 `train_model` 更干净（`reproduce_array_mismatch.py` 就是这么做的）。
4. 损失 `RMSPELoss`（`src/criterions.py:87-125`）是**累加求和**而非求平均（`result = torch.sum(...)`），所以打印出来的训练 loss 会随 batch 内容波动很大，**看趋势不看绝对值**。

---

## 6. 服务器资源与耗时估算

**先看结论**：数据生成在自动相关张量向量化之后**已经不是瓶颈**（实测提速约 180 倍），真正的瓶颈是训练，而训练的热点又集中在 `root_music`（已批量向量化，见 §16）。所以排期时按"训练时间 × 失配水平数"估算即可。

本机已有实测基准：`10000` 样本、`T=200`、`tau=8` 生成耗时约 5 分钟，落盘 47 MB（`SubspaceNet_DataSet_*_10000_*.h5` = 47.41 MB）。注意这是**向量化前**的数字。

| 阶段 | 规模 | 磁盘 | 时间（参考） |
|---|---|---|---|
| 单个训练集生成 | 45000 样本, T=100 | ~105 MB | 向量化后约 1–3 min（取决于 CPU/IO） |
| 单个测试集生成 | 5000 样本, T=100 | ~12 MB + Generic ~30 MB | 同上，约 1 min |
| 训练（单模型） | 40500 训练样本 × 80 epoch，batch 1024 | 权重 0.17 MB | 见 §16 的吞吐实测换算 |
| 评估（单失配水平） | 5000 样本 × (1 增强 + 2 基线) | — | ~2–5 min |

**场景一总预算**（4 个失配水平，逐点匹配）：数据 ~10 min + 训练 4 个模型 + 评估 20 min。
**场景二总预算**：同上。

**显存与 batch**（重要）：

- 输入张量 $[B, \tau, 2N, N]$ 是主要占用：$B=2048,\tau=8,N=8$ 时 float32 约 16 MB，不是瓶颈
- 真正吃显存的是对 $B$ 个 $8\times8$ 复矩阵做 `torch.linalg.eig` 并**反传**（`src/models.py:744` `root_music`）
- **建议从 `batch_size=1024` 起测**；OOM 就降到 512/256。实测 batch 1024 时峰值显存仅约 244 MiB（RTX 4060 Laptop 8 GiB），所以显存不是限制项
- 训练集用论文的 45000 样本时，单个文件约 105 MB，数据集目录预留 1–2 GB

---

## 7. 直接可用的脚本

仓库里已放好 `reproduce_array_mismatch.py`，把 §1–§5 的所有规格固化成命令行参数：

```bash
# 0) 先冒烟测试（极小数据量，1~2 分钟，只为确认链路通）
#    默认 --smoke 是 2000 样本/3 epoch，仍要几分钟；想更快就直接给小数
python reproduce_array_mismatch.py all --scenario spacing \
    --n_train 40 --n_test 20 --epochs 1 --batch_size 8 --limit 20

# 1) 场景一：间距失配。默认 --train_levels matched，网格上每个 eta 各训一个模型
#    （--n_train 默认已是 45000，与论文 Sec. IV-A-3 一致，这里显式写出以便看清）
python reproduce_array_mismatch.py all --scenario spacing \
    --n_train 45000 --n_test 5000 --epochs 80 --batch_size 1024 \
    --algorithms r-music esprit music

# 2) 场景二：导向矢量加噪
python reproduce_array_mismatch.py all --scenario sv_noise \
    --algorithms r-music esprit music

# 3) ⚠️ data / train / eval / all 四个模式跑的是**同一套流程**（同一处 run()），
#    "只生成数据 / 只训练 / 只评估"只是历史命名。真正的"只评估"靠缓存命中：
#    第二次跑同一条命令会跳过已存在的数据集与权重；唯一只读的模式是 plot（只出图）。
python reproduce_array_mismatch.py all --scenario spacing   # 想继续上一次就跑同一条命令
python reproduce_array_mismatch.py plot                     # 只读已有 JSON 出图

# 4) 鲁棒性消融（E3）：只训一个模型，在整个网格上评估
#    注意这与论文 Fig.9 的曲线口径不同，别混画
python reproduce_array_mismatch.py all --scenario spacing \
    --train_levels single --train_at 0.0

# 5) 评估侧先用少量样本试跑（--limit 只截断评估样本数，不影响生成与训练）
python reproduce_array_mismatch.py all --scenario spacing --limit 200
```

脚本参数一览：`--scenario spacing|sv_noise`、`--n_train`、`--n_test`、`--epochs`、`--batch_size`、
`--train_levels matched|single`（**默认 matched = 逐点匹配训练，忠实复现 Fig.9**；single 见上）、
`--train_at`（仅 `--train_levels single` 时生效）、`--grid`（评估网格，逗号分隔）、
`--algorithms r-music esprit music`（默认三个都给）、`--limit`（评估样本上限，0=全部）、
`--force_data`（强制重新生成数据集）、`--smoke`（2000 样本/3 epoch 的小规模冒烟；且未显式给 `--grid` 时只跑首尾两个失配水平）、
`--device default|cpu|cuda|cuda:2|2`（用哪块卡跑，见 §16.12；默认 `default` = 按 `CUDA_VISIBLE_DEVICES` 重编号后的 `cuda:0`）、
`--eval_batch`（评估时一个 batch 前向一次、三个算法共享 `Rz`；默认 `1` = 逐样本、与旧结果逐位一致，见 §16.16；正式跑建议给 512）。

出图相关参数（详见 **§14**）：子命令 `plot`（从已有 JSON 重画曲线图，不重跑实验）、
`--json`（`plot` 用，可给多个结果 JSON）、`--metrics deg ref`、`--fig_dir`（PNG 输出目录）、
`--capture`（评估时顺带抓 MUSIC 谱 / Root-MUSIC 根 / 两套协方差特征值）、
`--capture_index`（用第几个测试样本出体检图，默认 0，-1=最后一个）、
`--capture_dir`（npz 落盘目录）、`--no_plot`（只要数字不要图）。

**产物根目录**：默认 `<仓库>/data`，可用环境变量覆盖（服务器想放数据集到大盘、或 `data/` 不可写时用）：

```bash
SUBSPACENET_DATA_ROOT=/data/subspacenet python reproduce_array_mismatch.py all --scenario spacing
```

### 7.1 上全量之前先跑环境自检

同目录下的 `preflight_check.py` 用 **~1 分钟、只读、不留垃圾**的方式验证 27 项前置条件，
任何 `[FAIL]` 都意味着全量跑（数小时）会失败或结论无效：

```bash
python preflight_check.py          # 26 项静态+轻量检查（跳过真实训练冒烟）
python preflight_check.py --full   # 27 项，额外做一次真实训练冒烟（约 1 分钟）
```

覆盖内容：Python/依赖版本、**CUDA 可用性**（`src/utils.py:32` 的 `device` 在 import 时定型，
import 前就必须可见 CUDA）、**GPU 上真的能算**（跑一次复数 `matmul` + `linalg.eig` 并 `synchronize`，
这是唯一能识破"装了不含本机 sm 的 wheel"的检查，详见 §15）、关键文件在位、产物目录可写、
**参数量 == 41761**、**RMSPE 缩放因子 == π/180**、**`nominal=True` 不再崩且 MUSIC 真能出数**、
`create_dataset` 的二元组结构与张量形状、**失配真的进入数据**、**各失配水平共享同一批 DoA**、
**`root_music` / `gram_diagonal_overload` / `esprit` / `RMSPELoss` 的批量实现与逐样本原始实现等价**、
**判据函数跟随预测张量的设备**（换卡跑不会 cuda:0/cuda:1 冲突，见 §16.15）、**通道幅相误差 Γ 的零随机消耗 / 统计量 / 跨信源共享**（见 §17.6）。
退出码 0 = 全部通过。自检也顺手充当了"论文数字 vs 本仓库行为"的回归测试——
如果你改了源码导致参数量或 RMSPE 口径变了，它会立刻报出来。

输出：`$DATA_ROOT/simulations/results/array_mismatch_{scenario}_{时间戳}.json`，每行同时给出三个 RMSPE 口径
（`rmspe_ref` 对齐论文 / `rmspe_deg` = ref×57.2958 / `rmspe_fixed` 物理正确）与**估计失败率** `fail_rate`
（Root-MUSIC 返回根数不足 M 而需要补随机猜测的比例——论文曲线在高失配处的"地板"就来自这里）。
每行还记录了 `train_at` 与 `matched`，便于回头检查这条曲线是不是按论文口径跑的。

---

## 8. 实验矩阵与消融设计（给出可信结论的推荐组合）

| 编号 | 场景 | 训练用失配 | 评估网格 | 回答的问题 |
|---|---|---|---|---|
| E1 | spacing | **逐点匹配**（每个水平各训一个，脚本默认 `--train_levels matched`） | 0.025/0.05/0.10/0.15 | 主结果，对齐 Fig. 9(a) |
| E2 | sv_noise | **逐点匹配** | 0/0.25/0.5/0.75 | 主结果，对齐 Fig. 9(b) |
| E3 | spacing | $\eta=0$（理想阵列），`--train_levels single --train_at 0.0` | 0.025/0.05/0.10/0.15 | **关键消融**：不做失配数据增强能否泛化？论文强调"learn from data to handle miscalibration"，E3 是其直接证据 |
| E4 | spacing | $\eta=0.15$（最差情形），`--train_at 0.15` | 同上 | 训练在最坏情形的代价（轻度失配下是否反而变差） |
| E5 | sv_noise | $\sigma_{sv}^2=0.75$，`--train_at 0.75` | 同上 | 同上 |

> E3–E5 都属于 `--train_levels single`，衡量的是"用**一个**失配水平训练的模型能否泛化到整个网格"，与 E1/E2 的口径**不同**，报告里必须分开画、并标注 `matched=false`（结果 JSON 的每行都带这个字段）。

另外三个**低成本必做项**：

1. **`bias=0` 校验**：故意跑一次 `bias=0.05`，看曲线整体是否被压低。若压低明显，说明你的主实验必须坚持 `bias=0`，并在文档中写明"已关闭参考实现的历史默认偏置"。
2. **`M_hat` vs `M`**：评估阶段按论文固定 $\hat M=M$；再补一组"用特征值间隙估 $\hat M$"的结果，可呼应 Sec. IV-C-1 的可解释性结论（本文档不展开）。
3. **参数对照（已离线验证过，可直接当自检用）**：按论文 Sec. IV-A-2 的架构逐层手算，在 $\tau=8$、AReLU 使通道数翻倍的前提下：

   | 层 | 输入通道 | 参数量 |
   |---|---|---|
   | conv1 | $\tau=8$ | $(8\cdot4+1)\times16 = 528$ |
   | conv2 | $16\times2=32$（AReLU 翻倍） | $(32\cdot4+1)\times32 = 4128$ |
   | conv3 | $32\times2=64$ | $(64\cdot4+1)\times64 = 16448$ |
   | deconv2 | 64 | $(64\cdot4+1)\times32 = 16416$ |
   | deconv3 | $32\times2=64$ | $(64\cdot4+1)\times16 = 4112$ |
   | deconv4 | $16\times2=32$ | $(32\cdot4+1)\times1 = 129$ |
   | **合计** | | **41761** ✅ |

   > 层名以代码为准（`src/models.py:296-301`）：SubspaceNet 用的是 `conv1/conv2/conv3` + `deconv2/deconv3/deconv4`，**没有 `deconv1`**（论文正文说的"3 层 DCNN"对应代码里的 deconv2/3/4）。注意别和同文件里另一个模型 `DeepRootMUSIC`（`src/models.py:196-201`，有 `deconv1`、且 `conv2` 是 `Conv2d(16,32,2)`）混淆，两者行号相邻但层定义不同。

   **手算结果与论文的 41,761 完全一致**（已核对）。这条自检很有价值，因为它一次性验证了三件事：
   ① 通道数 16/32/64 → 32/16/1 与 2×2 核的描述正确；② AReLU 的通道翻倍语义正确；③ **$\tau=8$ 确实是论文所用的滞后阶数**。
   若你在服务器上 `sum(p.numel() for p in model.parameters())` 得到的不是 41761，说明 `tau` 或通道数被改动过（常见错误是忘掉 AReLU 的翻倍），**先修再跑**。

   > **顺带解决一个论文明的空白**：论文 Sec. IV-A-2 只说"the lag $\tau$ ... **is a hyper-parameter (set via manual tuning in our experiments)**"，**全篇没有给出 $\tau$ 的具体数值**。但既然只有 $\tau=8$ 能复现出 41,761 这个数，论文所用的就是 $\tau=8$ —— 这也与本仓库所有历史权重文件名（`..._tau=8_...`）一致。所以 `--tau 8` / `main.py` 里的 `tau=8` 是有据可依的，不是我们猜的。

---

## 9. 远端服务器部署与运行（本机不执行实验）

### 9.1 同步代码（本机 PowerShell）

```powershell
# 首次：整仓上传（排除本地数据与虚拟环境）
scp -r D:\SubspaceNet user@server:/home/user/SubspaceNet

# 之后：只同步改动过的源码与脚本
scp D:\SubspaceNet\reproduce_array_mismatch.py user@server:/home/user/SubspaceNet/
scp -r D:\SubspaceNet\src user@server:/home/user/SubspaceNet/
```

> 注意：本仓库现有的 `data/datasets/*`（含 130 MB 的 Generic 数据集）与 `data/weights/*` 都是**本机历史产物**，不要上传，服务器会自己生成。

### 9.2 服务器环境（Linux，conda 或 uv）

```bash
# 方案 A：conda（推荐，仓库自带 pyEnv/SubspaceNetEnv.yaml）
conda env create -f pyEnv/SubspaceNetEnv.yaml && conda activate SubspaceNetEnv

# 方案 B：uv
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install -r pyEnv/requirements.txt
# GPU 版 torch（仓库 requirements.txt 锁定的是 CPU/旧版，按服务器 CUDA 版本装）
uv pip install torch --index-url https://download.pytorch.org/whl/cu121   # 按实际 CUDA 调整
```

验证（务必先跑，`src/utils.py:32` 的 `device` 是模块级常量，**import 时就定型**）：

```bash
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

必须打印 `True`。若为 `False`，说明装成了 CPU 版 torch，训练会慢 50–100 倍。

### 9.3 运行（建议 tmux，全程几小时）

```bash
cd /home/user/SubspaceNet
tmux new -s subn
python reproduce_array_mismatch.py all --scenario spacing --smoke   # 先冒烟
python reproduce_array_mismatch.py all --scenario spacing > log_spacing.txt 2>&1
# Ctrl-B D 脱离；tmux attach -t subn 回来
```

### 9.4 取回结果

```powershell
scp -r user@server:/home/user/SubspaceNet/data/simulations/results/array_mismatch_*.json D:\SubspaceNet\data\simulations\results\
```

---

## 10. 画图：对齐 Fig. 9 的形式

> **本节讲"图应该长什么样"；具体怎么一键出图（PNG）见 §14。**

- **横轴**：场景一为 $\eta$（0.025→0.15），场景二为 $\sigma_{sv}^2$（0→0.75），线性坐标
- **纵轴**：RMSPE，**建议线性坐标**（Fig. 9 不像是对数轴）。若要压缩动态范围可用 dB：$10\log_{10}(\text{MSPE})$
- **曲线**：每个失配水平上画两条 —— 经典方法（经验协方差）与 SubspaceNet 增强，同色不同 marker
- **图例**：SubspaceNet 用论文的缩写 `SubNet`（Sec. IV-A-2 明说）
- **理想做法**：同时对 `r-music` 与 `esprit` 画两张子图；`music` 网格 0.01° 需要 18000 次导向矢量计算（`src/methods.py:246`），在 5000 样本上非常慢，**先别把它放进主网格扫描**
- 复现预期形状（供你判断是否跑通）：
  - 场景一：经典方法从 $\eta=0.025$ 起就开始劣化，$\eta=0.15$ 时误差约为理想情形的数倍；SubNet 曲线基本平坦
  - 场景二：经典方法随 $\sigma_{sv}^2$ 增大**急剧**崩坏，SubspaceNet 的**相对优势随污染程度单调扩大**（论文 Sec. IV-B-4 结尾的原话）

---

### 10.5 关于"Appendix"：这篇论文没有 Appendix，但 Sec. IV-C 是必读的

#### 10.5.1 先澄清一件事

**2025 年的 IEEE TSP 版本没有 Appendix**。我核对了从 PDF 提取的全文，章节结构是：

```
I. INTRODUCTION
II. SYSTEM MODEL AND PRELIMINARIES   (A/B/C)
III. SUBSPACENET                      (A. High-Level Rationale / B. Architecture
                                       / C. Training / D. Inference / E. Discussion)
IV. NUMERICAL EVALUATION              (A. Experimental Setup / B. DoA Recovery Performance
                                       / C. Interpretability)
V. CONCLUSION
REFERENCES                            ← 直接结束，无附录
```

即所有超参数（$\mu=0.001$、$\epsilon=1$、41761 参数、45,000 样本等）都写在 **Sec. IV-A-2** 正文里，没有一个"Appendix 补充材料"可以查。如果你手头某个版本提到 Appendix，那多半是 arXiv 早期版本或会议版的编号差异——**复现时以本文档 §1/§5 汇总的 Sec. IV-A-2 数值为准**。

#### 10.5.2 真正应该替代"找 Appendix"去读的：Sec. IV-C Interpretability

失配实验只给了 RMSPE 曲线，而**RMSPE 曲线本身无法证明 SubspaceNet 学到了正确的子空间**——它可能只是过拟合出一个"碰巧算出接近角度"的矩阵。Sec. IV-C 提供的正是这个**内部正确性判据**，强烈建议复现时一并做，成本很低：

| Sec. IV-C 小节 | 图 | 复现做法 | 判据（做对了应该看到） |
|---|---|---|---|
| 1) Subspace Separation | Fig. 10 | 对同一批观测分别算：经验协方差、SubspaceNet 协方差的**归一化特征值** | SubspaceNet 的 $M$ 个主特征值与噪声特征值**清晰分离**；经验协方差在相干源下只能分出 1 个、SPS 只能分出 2 个 |
| 2) Spectrum Presentation | Fig. 11–13 | 画 MUSIC 谱 + Root-MUSIC 单位圆极点图 | SubspaceNet+Root-MUSIC 的**非 DoA 根被推离单位圆**（论文举例：某非 DoA 根被推到 $|\text{root}|>8$），从而可分辨 |
| 3) Beamforming Pattern | Fig. 14 | 用 SubspaceNet 协方差跑 MVDR 波束图 | 主瓣对准真实 DoA、旁瓣被压低；宽带场景下经验协方差的波束图会严重偏离真实 DoA |

论文里给出的**固定 DoA 测试点**（可直接借来画谱，比随机 DoA 更利于和论文图对照）：

- Fig. 11：$M=3$ 窄带相干源，$\theta=[-12.34°, 34.56°, 65.78°]$，$T=100$，SNR=10 dB
- Fig. 12：$M=2$ 窄带相干源，$\theta=[23.45°, 56.78°]$（与 Table II 同设置，少快拍+中等 SNR）
- Fig. 13：$M=3$ 宽带相干源，$\theta=[-45.67°, -23.45°]$，$T=50$

> 说明一下这些点的正确用法：它们是**相干源**场景（违反 AS2），不是失配场景。所以**不要**拿它们当失配实验的数据点；正确的用法是——在你的失配模型训练好之后，把它们喂进去当"体检"：
> **如果 SubspaceNet+Root-MUSIC 在这些相干源上仍能把非 DoA 根推离单位圆，说明模型学到的是真正的子空间结构；如果谱完全混乱，那即使 §7 的 RMSPE 曲线"看起来像 Fig. 9"，也应视为复现失败。**

#### 10.5.3 与本仓库的对应关系

- 特征值分离：`SubspaceMethod.calculate_covariance(X, mode, model)` 已支持三种协方差来源（`sample` / `spatial_smoothing` / `SubspaceNet`，见 `src/methods.py`），**同一份数据可以一次算出三者对比**，这就是 Fig. 10 的现成实现路径
- MUSIC 谱：`src/methods.py:246` 的 18000 点网格本来就会返回整条谱（Root-MUSIC 则返回 `roots` 与 `roots_angels_all` 两个中间量），画谱不需要额外改动
- MVDR：`src/methods.py:641` 附近的 MVDR 实现同样支持 `model=` 参数，可直接换成 SubspaceNet 协方差

---

## 11. 复现检查清单

**跑之前**

- [ ] `bias` 显式设为 `0`（不是留空依赖默认值 0.05）
- [ ] `M=2`、`signal_nature="non-coherent"`、`N=8`、`SNR=10`
- [ ] `set_diff_method("root_music")`，`tau=8`
- [ ] `sv_noise_var` 与 `eta` **不要同时非零**（否则两个失配源耦合，无法归因）
- [ ] 每个失配水平独立数据目录，避免文件名冲撞
- [ ] `torch.cuda.is_available()` 为 `True`

**跑之后**

- [ ] RMSPE 口径已声明（参考实现 / 乘 180/π / 度域修正），曲线与论文形状一致
- [ ] 报告了每个点的估计失败率（根数不足 M 的比例）
- [ ] 训练/测试失配水平记录在案（文件名与 JSON 都有）
- [ ] 参数总量 41,761 复核通过
- [ ] 附上"训练用失配水平"的消融（E3 最关键）
- [ ] **做了 §10.5.2 的特征值分离体检**（见 §12 第 4 条；这是"曲线对"和"模型对"的分水岭）
- [ ] 确认没有把论文的 45,000 样本 / 混合 M 流程误当成 SubspaceNet 的配置（§1.4）
- [ ] 若要用 MUSIC 基线，确认已打上 §13.1 的 `uniform_bias` 补丁（否则一跑就崩；**本仓库已修**）
- [ ] 训练/评估协议已声明：是逐点匹配（默认，对齐论文）还是单一模型（E3 消融），见 §13.3

**环境自检（1–2 分钟，建议正式跑之前先过一遍）**

- [ ] 用极小数据跑通一次并得到四行结果：`--n_train 40 --n_test 20 --epochs 1 --batch_size 8 --limit 20`（§13.5 有预期形状）
- [ ] 评估侧给了 `--eval_batch 512`（否则 SubspaceNet 前向会按算法重算 3 遍；经典 MUSIC 的 18000 点网格不受它影响，见 §16.16）
- [ ] `python preflight_check.py` 全绿（26 项：依赖/CUDA 真算一次/参数量 41761/RMSPE 口径 π/180/nominal 导向矢量/MUSIC 出数/数据管线/失配注入/DoA 可比性/六处批量实现的等价性/判据函数的设备跟随/评估分批一致性/Γ 的零消耗与跨信源共享/Γ 的相位规范/组合失配的两个旋钮同时生效）
- [ ] 需要连训练路径一起验时加 `--full`（27 项，约 1 分钟）

**出图（PNG，见 §14）**

- [ ] 曲线图两种口径都出：`plot --metrics deg ref`（`ref` 对齐论文数字，`deg` 是物理角度）
- [ ] 体检图已出齐：每个失配水平一张 `eigsep_*.png`（对应 Fig. 10）、一张 MUSIC 谱、一张 Root-MUSIC 根图
- [ ] 已**目视检查**体检图：SubspaceNet 预测协方差的噪声特征值不应比经验协方差高出一两个数量级（否则模型没学到噪声子空间，见 §14.4）
- [ ] 谱图**不止看一张**（8 阵元 ULA 在 θ≈0 附近分辨力最差，单张谱有偶然性），用换 `--capture_index` 多采几个样本
- [ ] 记住两个仓库绘图缺陷：真值红 × 只画一个（`src/plotting.py:137`）、半径 >1.2 的根被裁掉（`set_ylim`）——别把它当成"根没被推离单位圆"的证据

---

## 12. 一句话总结

复现这个实验的真正难点**不在模型，而在三个隐性约定**：
(1) 代码里的 `eta` 是"相对半波长的绝对偏移"，论文正文说成百分比，最大偏离标称间距 30%；
(2) `bias` 是历史遗留的共享位置偏置，必须置 0；
(3) 评估用的 `RMSPE` 有度/弧度缩放 bug，论文所有数字被压缩了 57.3 倍。
把这三点固定下来，再用 §4.2 的"各失配水平共享同一随机种子"保证曲线可比，Fig. 9 的形状是可以复现出来的。

**还有三条容易被忽略的**：

4. **别只看 RMSPE 曲线就宣布成功**。论文没有 Appendix，但 Sec. IV-C 的**特征值分离**（Fig. 10）才是"模型真的学到了子空间"的证据，成本很低，务必做（§10.5）；脚本已能一键出这套体检图（**§14**）。
5. **训练配置别照搬论文那句 45,000 样本**：那句话描述的是**所有数据驱动方法（含 CNN、DA-MUSIC）共用的数据集**，且代码 `SystemModelParams.M` 是单值、不支持混合 M 训练；失配实验固定 M=2，用一个 M=2 的数据集直接训即可（§1.4）。
6. **式(16) 本身是对的**——$1/\sqrt M$ 归一化与置换不变性代码都实现正确，唯一的错是度/弧度。所以 57.3 倍这个结论是干净的，不是多个 bug 的叠加结果（§3.1）。

**最后，两个会影响结论的工程决定**（§13）：

7. **仓库的经典 MUSIC 基线原本是坏的**：`src/system_model.py` 的 `nominal=True` 分支漏给 `uniform_bias` 赋值，导致 MUSIC/MVDR 一调用就抛 `UnboundLocalError`。**已修**（一行）。不修的话，Fig. 9 里那条 MUSIC 曲线根本产不出来。
8. **"训练时用多大失配"是个必须显式选择的协议**：论文没把它写成独立变量。忠实复现 Fig. 9 要用**逐点匹配**（每个 η 各训一个模型，脚本默认），代价是训练时间成倍；"训一个再跨网格评估"是鲁棒性消融，可以报告，但不能和论文曲线混画。这个选择对最终曲线的解释**影响极大**，务必在报告里写清楚。

---

## 13. 实现层面：本仓库的一个真实 bug 与已做的本地修改

这一节记录**实测发现的代码缺陷**以及为跑通实验对仓库做的改动。它与失配机制本身无关，但会直接决定"经典基线能不能跑"，所以务必知悉。

### 13.1 `steering_vec(nominal=True)` 崩溃（已修）

`src/system_model.py:141-193` 的 `steering_vec(..., nominal=True)` 用于取"理想（无失配）导向矢量"。`nominal=True` 时走 `:175-176` 分支，原代码只赋值了两个变量：

```python
else:
    mis_distance, mis_geometry_noise = 0, 0      # ← 漏了 uniform_bias
```

而 `:184` 无条件使用三者之和：

```python
* (uniform_bias + mis_distance + self.dist[self.params.signal_type])
```

于是 `nominal=True` 必然抛：

```
UnboundLocalError: local variable 'uniform_bias' referenced before assignment
```

**受影响范围**（实测确认）：

| 调用点 | 结果 |
|---|---|
| `src/methods.py:270`（MUSIC 的 `spectrum_calculation`，传 `nominal=True`） | ❌ 崩 |
| `src/methods.py:641`（MVDR，传 `nominal=True`） | ❌ 崩 |
| Root-MUSIC / ESPRIT（走求根路径，不调用 nominal 网格） | ✅ 正常 |

也就是说：**在修之前，经典 MUSIC 基线开箱即崩**。而论文 Fig. 9 的经典基线里就有 MUSIC，所以不修就跑不出对照曲线。

**已做的修改**（用户确认后应用，一行）：

```python
# src/system_model.py:175-176
else:
    uniform_bias, mis_distance, mis_geometry_noise = 0, 0, 0
```

修改后实测：`nominal=True` 的导向矢量恒为理想 ULA 形式（模全为 1），且**与 `bias`/`eta`/`sv_noise_var` 取值无关**——正是"标称阵列流形"的定义，语义正确。

> 若你不想改仓库源码：`reproduce_array_mismatch.py` 内的 `enable_nominal_steering_without_repo_edit()` 提供了等价的用户态补丁，且会自动检测源码是否已修好而跳过。两种方式选其一即可。
> **当前状态：仓库源码已经修好**（§13.5），所以脚本运行时会直接跳过补丁——日志里出现 `[fix]` 那一行说明源码还没修。

### 13.2 MVDR 不是 DoA 估计器（无需修改，但别误用）

`src/methods.py:582-658` 的 `MVDR` 继承自 `MUSIC`，其 `narrowband` 末尾是：

```python
predictions = None
return predictions, response_curve     # src/methods.py:657-658
```

即它**只返回波束形成响应曲线，不返回 DoA 估计**。论文用 MVDR 只是为了画 Fig. 14 的波束图（§10.5.2），它**不能**作为 Fig. 9 的 RMSPE 基线。看到的 `nan` 是"拿了 `None` 去算指标"造成的，不是数值 bug：numpy 1.x 下 `np.asarray(None, dtype=float)` 会**静默**变成 `array([nan])`，numpy 2.x 则抛 `TypeError`，两种都不易察觉，脚本里用 `as_pred_array()` 统一显式处理。

### 13.3 训练/评估协议：逐点匹配（已改脚本默认）

论文没有把"训练时用多大失配"写成独立变量，只说被比较的方法训练数据相同。结合 Sec. IV-B 的组织方式，忠实复现 Fig. 9 应采用**逐点匹配**：网格上每个 $\eta$（或 $\sigma^2_{\mathrm{sv}}$）都用**同一水平训练**的模型去评估。

因此脚本默认 `--train_levels matched`：在 `{0.025, 0.05, 0.10, 0.15}` 上各训一个模型。这会**成倍增加训练时间**（4 个网格点 = 4 次训练），但它是唯一与论文曲线读法一致的口径。

之前"只训一个模型（如 $\eta=0.10$）再在整个网格上评估"的做法，衡量的是**训练/评估失配不匹配时的鲁棒性**，属于额外消融（§8 的 E3）。它仍然有价值，但**不要与论文曲线混画**，脚本用 `--train_levels single --train_at <值>` 触发，并在输出 JSON 里用 `matched` 字段标记每条曲线的口径。

### 13.4 其他实测结论（用于排除嫌疑，不必再查）

- **参数量 41,761 与论文完全一致**（`ModelGenerator` + `SubspaceNet(tau=8)` 实测），间接证实 $\tau=8$ 与论文架构逐层吻合（§5）
- **各失配水平共享同一批 DoA** 已验证成立（固定 `set_unified_seed(1234)` 后，$\eta=0$ 与 $\eta=0.15$ 抽到完全相同的 DoA），曲线可比性成立
- **失配确实进入观测数据**（$\eta=0$ 与 $\eta=0.15$ 的 `mean|X|` 不同）
- **`train_model` 在真实 API 下可正常训练**（2 epoch 实测 loss 下降），训练/验证切分、scheduler、checkpoint 均工作
- 训练/评估的**设备处理**沿用官方约定：`src/training.py:371` 与 `src/evaluation.py:80` 都显式 `.to(device)`。自行写评估循环时必须同样处理，否则会撞 `Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same`
- `create_dataset` 返回 `(model_dataset, generic_dataset, samples_model)`；前两者元素为 `(X, Y)` **二元组**（与 `src/training.py:373` 的 `Rx, DOA = data` 一致）。若你自行组装数据集，别把三元组塞进 DataLoader
- `numpy 2.x` 下 `np.asarray(None, dtype=float)` 会抛 `TypeError`（1.x 静默变 `nan`）。脚本用 `as_pred_array()` 统一处理，自行写指标代码时注意同样问题

### 13.5 端到端验证结果（已完成，可作为环境自检基线）

上机实测跑通了完整链路（极小数据量配置：`--n_train 40 --n_test 20 --epochs 1 --batch_size 8 --limit 20`，逐点匹配，4 个 η 各训一个模型）。下表取自结果 JSON 的 `*_deg` 字段（单位：度）：

| η | SubNet+r-music | r-music | SubNet+esprit | esprit | SubNet+music | music |
|---|---|---|---|---|---|---|
| 0.025 | 25.28 | **4.07** | 25.34 | 5.02 | 26.47 | 8.55 |
| 0.05 | 26.64 | 13.18 | 26.44 | 10.47 | 27.95 | 12.26 |
| 0.10 | 33.08 | 21.92 | 30.14 | 25.31 | 31.47 | 24.58 |
| 0.15 | 39.68 | 26.48 | 38.22 | 28.32 | 38.59 | 29.17 |

四个失配水平上 `fail_rate` 全为 **0.0**（Root-MUSIC 每次都取到 M 个根），说明这些数字不是"补随机猜测"造成的地板值。

**怎么读这张表**：它证明的是**链路通**，不是复现成功。经典基线随 η 单调劣化（4.07° → 26.48°）正是论文描述的物理趋势；而 SubspaceNet 在这里反而更差，纯粹因为这是 40 样本 / 1 epoch 的冒烟配置——模型根本没学到东西。**不要把这个结果当作复现结论**，正式跑必须回到 `--n_train 45000 --epochs 80` 起步。

顺带确认了三件实现细节：`SubspaceNet.forward(batch=1)` 输出 `Rz` 形状 `(1, 8, 8)`、`dtype=torch.complex64`；三种算法的返回元数分别为 RootMUSIC=5、Esprit=2、MUSIC=3（`MUSIC.narrowband` 返回 `(predictions, spectrum, M)`）；`_deg` 与 `_ref` 两列的比值在每行都是 57.2958（例：η=0.15 的 r-music：`0.4622 × 57.2958 = 26.48`），再次印证 §3 的口径结论。

### 13.6 出图链路也已实测跑通（§14 的实现验证）

同一批冒烟数据上加 `--capture --grid 0.025,0.15`，exit 0，产出 **14 张 PNG**（4 个失配水平 × {MUSIC 谱, Root-MUSIC 根图, 特征值分离图} + 2 张曲线图），落在 `data/simulations/figures/`，逐水平的谱/根/特征值原始数据落在 `data/simulations/spectra/*.npz`。

出图**没有扰动数值**：加图后各水平的 `*_deg` 与上表逐格一致。目视核验了四类图（`fig9_spacing_deg.png` / `spectrum_*_music.png` / `spectrum_*_r-music.png` / `eigsep_*.png`），确认：曲线图 6 条线、线型与图例正确、标题无中文方框（matplotlib 默认字体没有中文字形，所以图内文字一律用英文）；MUSIC 谱峰值归一化到 1.0、横轴为度；Root-MUSIC 根图在 `_polar_degree_shim` 生效后预测/真值标记位置正确；特征值分离图为 semilogy、signal|noise 分界线在 `M+0.5` 处。

另外两个在加图过程中修掉的真实缺陷，与失配机制无关但会影响出图，记录在此：
- `--capture` 存 `params` 时若直接 `np.savez(dict)`，读回会撞 `ValueError: Object arrays cannot be loaded when allow_pickle=False`。**注意 `np.load` 是惰性的**——错误要到你真正取那个数组时才抛，所以 `try/except` 包住 `np.load` 本身没用，必须把数组全部取出来。现在存的是 JSON 字符串，并且 `_load_capture` 会为旧 npz 回退到 `allow_pickle=True`。
- `RootMUSIC.narrowband` 返回的 `roots`（`src/methods.py:475-486`）是**全部 N 个根**（按到单位圆的距离排序），而 `doa_predictions` 只取单位圆内的前 M 个（`roots_inside = [root for root in roots if ((abs(root)-1) < 0)][:M]`）。画根图若按 `roots[:len(predictions)]` 取，会拿到半径 >1 的根。

> 自检小抄：`python preflight_check.py` 全绿（26 项，见 §7.1），或 `python reproduce_array_mismatch.py all --scenario spacing --n_train 40 --n_test 20 --epochs 1 --batch_size 8 --limit 20` 能在 1–2 分钟内跑出上面这种形状的四行输出，说明**环境、依赖、CUDA、数据管线、三算法、指标口径**全部就绪，可以放心上全量了。

---

## 14. 出图（PNG）：曲线图 + 体检图

脚本能出四类图，**全部是 PNG**，默认落在 `<产物根目录>/simulations/figures/`（`--fig_dir` 可改）。

### 14.1 四类图分别是什么

| 图 | 文件名 | 对应论文 | 怎么产生 |
|---|---|---|---|
| **RMSPE 曲线图** | `fig9_{scenario}_{metric}.png` | Fig. 9(a)/(b) | `plot` 子命令，读结果 JSON |
| **MUSIC 谱图** | `spectrum_{scenario}_{level}_music.png` | Fig. 11–13（谱那一半） | 评估时 `--capture` 抓数据 → 自动出图 |
| **Root-MUSIC 根图** | `spectrum_{scenario}_{level}_r-music.png` | Fig. 11–13（单位圆根那一半） | 同上 |
| **特征值分离图** | `eigsep_{scenario}_{level}.png` | **Fig. 10** | 同上 |

`{level}` 是失配水平标签（`eta=0.025` → `eta0p025`，与训练集文件名同风格）。
曲线图给两种口径（`--metrics` 可改）：`deg`（×180/π 的物理角度）与 `ref`（仓库原始 RMSPE，保留 §3 的度/弧度 bug）。

### 14.2 命令

```bash
# 只要曲线图（从已有的结果 JSON 重画，不重跑实验）
python reproduce_array_mismatch.py plot \
    --json data/simulations/results/array_mismatch_spacing_20261009_195849.json \
    --metrics deg ref

# 评估时顺带抓谱/根/协方差，并出体检图 + 曲线图
python reproduce_array_mismatch.py all --scenario spacing \
    --capture --capture_index 0 \
    --algorithms r-music esprit music

# 只要数字、不要图
python reproduce_array_mismatch.py all --scenario spacing --no_plot
```

`--capture_index` 决定"用测试集里第几个样本出体检图"（默认 0，`-1` 表示最后一个）。想多看几个样本就换值重跑 `plot`。

### 14.3 两个必须知道的坑（都已在本脚本里绕开）

**(1) 仓库的 Root-MUSIC 根图把角度当弧度用。** `src/plotting.py:164-171` 写的是：

```python
ax.plot([0, angle * np.pi / 180], [0, r])       # 预测值：传度、自己转弧度 -> 投影再×180/π -> 落回度，正确
ax.plot([doa * np.pi / 180], [1], marker='x')   # 真值：也自己转了弧度 -> 被投影再乘一次 180/π -> 刻度变成 θ·π/180
```

matplotlib 极坐标投影的 `Theta` **本身就按弧度解释**，所以第二行多转了一次。实测：真值 `[-0.969°, 0.384°]` 在图上分别落在 **-0.97°** 和 **约 0°**——**两个真实 DoA 都塌在 0° 附近，图上位置不可信**。

脚本**不改仓库源码**，而是用 `_polar_degree_shim` 在用户态包一层 Axes，把角度统一按度传入再换算。修后实测：预测 `[-0.9775, 23.40]` 的橙点落在约 23°、真值红 × 落在近 0°，位置正确。

附带两个仓库缺陷（未修，看图时注意）：
- `src/plotting.py:137` 的 `for doa in true_DOA[0]` 对一维数组只取第一个元素，所以**真值红 × 只画一个**；
- `set_ylim([0,1.2])` + `set_yticks([0,1])` 会把半径 >1.2 的根裁掉——而论文 Fig. 11–13 想展示的恰恰是"非 DoA 根被推离单位圆"（论文举过 `|root| > 8` 的例子），画面上看不到。

**(2) 仓库绘图函数把输出路径硬编码成 PDF。** `src/plotting.py:174` 写死 `data/spectrums/{algorithm}_spectrum.pdf`。脚本用 `_savefig_redirect` 上下文管理器临时替换 `plt.savefig` 来改写到 `--fig_dir` 的 PNG（注意它必须 `pop` 掉 `format` 与 `bbox_inches`，否则会撞重复关键字）。

### 14.4 怎么用这些图判断"是不是真复现了"

`fig9_*.png` 只能说明**角度误差**这个结果，说明不了模型学到了子空间。判据在体检图里（对应 §10.5.2）：

- **特征值分离图**：SubspaceNet 预测协方差的噪声特征值应当**贴近经验协方差**的量级。反例（本机 40 样本 / 1 epoch 冒烟）：经验协方差 `[1054, 428, 1.34, 1.05, 0.97, 0.95, 0.72, 0.58]`（M=2 分离干净），SubspaceNet 预测 `[6340, 677, 191, 103, 26, 13.5, 3.0, 1.16]`——**噪声特征值高出一两个数量级**，说明模型没学到噪声子空间。这种模型即使 RMSPE 看着还行，也是错的。
- **MUSIC 谱 / Root-MUSIC 根图**：谱峰应落在真实 DoA 上、非 DoA 根应被推离单位圆。注意**单张谱有偶然性**：8 阵元半波长 ULA 在 θ≈0 附近分辨力最差，实测 `eta=0.15` 时谱上只剩一个宽钝峰。报告里请多采几个样本（换 `--capture_index`），并用谱峰/根的位置做判据，而不是只看一张图。

### 14.5 已实测跑通（本机冒烟基线）

```bash
python reproduce_array_mismatch.py all --scenario spacing \
    --n_train 40 --n_test 20 --epochs 1 --batch_size 8 --limit 20 \
    --capture --grid 0.025,0.15
```

exit 0，产出 14 张 PNG（4 个失配水平 × 3 类体检图 + 2 张曲线图），且各水平的 `*_deg` 数值与 §13.5 表完全一致——说明加图**没有改动数值链路**。

---

## 15. 服务器 GPU 是 Blackwell（sm_120）时的 torch 版本问题

### 15.1 症状与根因

在 RTX PRO 6000 Blackwell（compute capability 12.0）服务器上跑 `preflight_check.py`，会看到这样的组合：

```
  [PASS] CUDA 可用
           NVIDIA RTX PRO 6000 Blackwell Server Edition, 95.0 GiB, compute capability (12, 0)
  [FAIL] MUSIC.narrowband 能真正出数（不只是不崩）
           RuntimeError: CUDA error: no kernel image is available for execution on the device
```

同时前面还有一条容易被划过去的警告：

```
NVIDIA RTX PRO 6000 Blackwell Server Edition with CUDA capability sm_120 is not compatible
with the current PyTorch installation.
The current PyTorch install supports CUDA capabilities sm_37 sm_50 sm_60 sm_70 sm_75 sm_80 sm_86.
```

**根因**：仓库 `pyEnv/requirements.txt:23` 锁的是 `torch==2.0.1`。这个版本的官方 wheel **只编译到 sm_86**（`torch.cuda.get_arch_list()` 里最高是 `sm_86`/`compute_37`），而 Blackwell 是 **sm_120**。wheel 里没有 sm_120 的 SASS，且 CUDA 12.8 起已不再为 sm_120 做老 PTX 的 JIT 兼容，于是**任何真实计算**都抛 `no kernel image is available`。

**为什么前面 6 项还能 PASS**：`torch.cuda.is_available()` 只问"驱动看得见卡吗"，**它不检查这个构建里有没有对应架构的 kernel**。所以 `is_available()` 返回 `True`、`get_device_name()` 也能拿到名字，但第一次真正算东西就炸。

**为什么错误看起来"位置随机"**：CUDA 的 kernel 错误是**异步**上报的。真正失败的可能是好几行之前的某个算子，直到某次同步才抛出来。所以你在 `[3]` MUSIC 那里看到的报错，不代表 MUSIC 有问题——**它只是第一个触发同步的地方**。

> 实测旁证：这条报错本身与环境无关。本机 RTX 4060 Laptop（sm_89）跑 `torch 2.0.1+cu118`（同样没有 sm_89 SASS）却一切正常，因为它能靠 wheel 里的 **PTX JIT** 回退编译。Blackwell 上这条回退路径断了，于是暴露出来。这也说明"能不能跑"必须实测，不能只看 arch 列表。

### 15.2 解决：换装带 sm_120 的 torch（PyTorch ≥ 2.7 的 cu128 wheel）

Blackwell 支持从 **PyTorch 2.7** 起进入官方稳定 wheel（cu128 构建）。推荐 **2.7.x / 2.8.x**（不要用太新的版本，见 §15.5 的兼容性提醒）。

**先确认驱动够新**（cu128 wheel 需要驱动支持 CUDA 12.8，即 Linux ≥ 570）：

```bash
nvidia-smi        # 看右上角 "CUDA Version: 12.x"，>= 12.8 即可
```

**方案 A（推荐，不改动现有环境，风险最低）**——新建一个环境：

```bash
conda create -n subn_sm120 python=3.10 -y
conda activate subn_sm120

# 1) torch 和它的 CUDA 运行时一起装（会自动带 nvidia-* 依赖，别单独装 cu117 那套）
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128

# 2) 其余依赖（注意 requirements.txt 里锁了 torch==2.0.1，**不要直接 pip install -r**，
#    否则会把刚装好的 torch 降级回去）
pip install numpy==1.24.3 scipy==1.10.1 matplotlib==3.7.1 scikit-learn==1.2.2 \
            tqdm==4.65.0 h5py pandas seaborn
```

**方案 B（就地升级，省空间，但要先记录当前版本以便回滚）**：

```bash
conda activate SubspaceNet_original
pip freeze > ~/pip_freeze_before_sm120.txt          # ★回滚依据，务必先做
pip install --upgrade torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

> 若 pip 因为"已安装 torch 2.0.1"而不肯换，用
> `pip install --force-reinstall --no-deps torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128`
> 再补齐 `nvidia-*` 依赖（它们会随 torch 一起装，`--no-deps` 会漏掉，所以更推荐不加 `--no-deps`）。

**方案 C（内网/无法直连 pypi 的场景）**：在能联网的机器上
`pip download torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128 -d ./wheels`
（大约 800 MB~1 GB，含 `nvidia-*` 依赖），scp 上去后 `pip install --no-index --find-links ./wheels torch==2.7.0`。

**不要尝试的三条路**（都会浪费时间）：

1. 在服务器上装 `cudatoolkit=11.7/11.8`——问题不在 CUDA 工具链，在 wheel 里缺 sm_120 kernel；
2. 用 `CUDA_LAUNCH_BLOCKING=1` 让它"跑起来"——它只是让报错同步，不产生缺失的 kernel；
3. 改 `src/utils.py:32` 强制 CPU——全量 10000 样本 / 80 epoch 在 CPU 上是不可接受的。

### 15.3 验证（换完必须做，两条命令）

```bash
# ① 一行确认 kernel 真的能跑（关键是 synchronize，否则错误会异步溜走）
python -c "import torch; d='cuda'; a=torch.randn(64,64,dtype=torch.complex64,device=d); \
b=torch.randn(64,64,dtype=torch.complex64,device=d); (a@b).sum().real.item(); \
torch.linalg.eig(a+a.conj().T); torch.cuda.synchronize(); \
print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"

# ② 跑完整自检（这一步会真的训 2 个 epoch，是最终判据）
python preflight_check.py --full
```

`①` 应当打印出 `2.7.0+cu128` 和一张含 `sm_120` 的 arch 列表；`②` 应当 `FAIL=0` 且 exit 0。
**只要 `②` 里有任何一项 FAIL，就先别上全量**——正式跑是几小时，自检是 1 分钟。

### 15.4 preflight_check.py 已增强（本机 v2）

原先的自检漏掉了这个问题（它只查 `is_available()`），现在 `[1] 依赖与 CUDA` 里改成三项、并且**第一个真正的 kernel 测试放在最前面**：

| 项 | 判据 | 失败时会说什么 |
|---|---|---|
| `cuda.is_available()` | 驱动能看见卡 | 提示 `src/utils.py:32` 的 `device` 在 import 时定型 |
| **`GPU 上真的能算（复数 matmul + linalg.eig，带同步）`** | **跑真实 kernel + `torch.cuda.synchronize()`** | 直接说出"本机是 sm_xxx，这个构建只编译了 [...]，请换 cu128 wheel"，并指向本节 |
| `（提示）GPU 架构是否在 torch 编译目标里` | 仅提示，不算失败 | 说明"缺 SASS 可能靠 PTX JIT 跑起来"，并指明唯一判据是上一项 |

这么改的用意：把这类错误**从"跑到第 3 项才炸、且报错位置随机"提前到第 1 组、并且直接给出结论**。第 1 组还会先做复数 `matmul` 与 `linalg.eig`——这正是 SubspaceNet 推理最依赖、也最容易撞 sm 问题的两个算子。

（自检本身也在长：最近几轮陆续加了四处批量实现的等价性回归、以及判据函数的设备跟随检查，现在 `--full` 是 **27 项 / 0 FAIL**，见 §7.1。）

### 15.5 换 torch 版本的兼容性提醒（本项目特有）

torch 从 2.0.1 跳到 2.7/2.8 跨了 7 个 minor，跑之前留意这几点：

- **`torch.load` 的默认值变了**：torch 2.6 起 `weights_only` 默认为 `True`。仓库用 `state_dict` 级别的保存/加载不需要改；但如果你自己 `torch.save` 过**自定义对象**（不是 `state_dict`），加载会报 `UnpicklingError`，那时显式传 `weights_only=False`。
- **`root_music(Rz, M, batch_size)` 是显存/算力热点**（`src/models.py:744`，其两个批量辅助函数在 `src/models.py:693` 与 `src/models.py:720`）：它对 batch 内每个 8×8 复矩阵做 `torch.linalg.eig` 并反传。换版本后如果遇到 `linalg.eig` 的 backward 报错或变慢，先确认 `--batch_size` 不是罪魁；论文设置里评估是逐样本（batch=1），训练时才用大 batch。该函数已做批量向量化，详见 §16。
- **复现口径不受影响**：参数量 41761、RMSPE 的 π/180 缩放、`nominal=True` 补丁、`bias=0` 这些都与 torch 版本无关。`preflight_check.py` 里的第 [2][3] 组会在换版本后**重新替你验一遍**，所以"换了 torch 会不会偏离论文"这个问题不用自己推理——跑一次自检即可。
- **不要顺手升 numpy/python**：仓库锁 `numpy==1.24.3`，脚本里 `as_pred_array()` 就是为了兼容 numpy 1.x 对 `None` 的静默行为（见 §13.4）。换 torch 时保持其余版本不动，能把变量控制到最少。

---

## 16. 训练速度：热点定位与三处逐样本循环的消除

这一节只讲**性能**，不改任何复现口径。如果你觉得训练太慢（例如一个 epoch 要几十分钟），先读这里再动手。
**最快的自查方式**是在服务器上跑 `python bench_train.py`，它会逐段计时并与本机参考值并列，一眼看出是哪一段慢了几倍（§16.6）。

### 16.1 热点在 `root_music`，占了前向的 90% 以上

把 `SubspaceNet.forward` 拆成三段实测（T=100、N=8、τ=8，RTX 4060 Laptop）：

| batch | backbone | gram | `root_music` | `root_music` 占比 |
|---|---|---|---|---|
| 1 | 0.81 ms | 0.16 ms | 2.71 ms | 73.6% |
| 32 | 0.77 ms | 3.81 ms | 43.6 ms | 90.5% |
| 1024 | 5.28 ms | 123.9 ms | 1565.7 ms | **92.4%** |

**CNN 主干只占 0.3%**——所以换更大网络、调 batch、加 `num_workers` 都不会有实质改善，唯一的杠杆是 `root_music` 自己。

原因：`root_music` 原本是**逐样本的 Python 循环**（`for iter in range(batch_size)`），每个样本都独立启动一整套 kernel（EVD → argsort → gather → 矩阵乘 → 15 次对角线求和 → 多项式求根 → 排序取根）。batch=1024 就是 1024 轮。单样本的算子合计只有 0.889 ms，而整段实测 1.44 ms/sample——**多出来的 0.55 ms 全是解释器与 kernel 启动开销**。

### 16.2 顺带发现的 device 陷阱：多项式求根被静默丢到 CPU

`src/utils.py:147` 的 `find_roots_torch`：

```python
A = torch.diag(torch.ones(len(coefficients) - 2, dtype=coefficients.dtype), -1)   # ← 没给 device
```

伴随矩阵建在 CPU 上。往这个 CPU 矩阵里赋值 CUDA 张量时 PyTorch **不报错、而是静默拷回 CPU**，于是 `torch.linalg.eigvals` 每个样本都在 CPU 上跑一次，并返回 CPU 张量——**每个样本一次 GPU↔CPU 往返**。

这里有个反直觉的结论，我实测过：

| batch | 原样（求根落 CPU） | 只把 device 补上（求根上 GPU） |
|---|---|---|
| 256 | 1255 ms/step | **2072 ms/step**（更慢） |
| 1024 | 5177 ms/step | **8475 ms/step**（更慢） |

因为 14×14 矩阵的 `eigvals` 在 CPU 上本来就快，搬到 GPU 反而多了 kernel 启动与每步同步。**所以千万不要单独给那一行加 `.to(device)`**——那会让训练更慢。正确做法是连同循环一起批量化（下面），批量化之后求根需要多快有多快（一次算 256 个样本的 8×8 特征分解只要 0.369 ms）。

这个陷阱也是"服务器比我本机还慢"的原因：本机 GPU 慢，CPU 往返被计算掩住了；高端卡上 GPU 早早算完，只能干等 CPU 往返，比例反而放大。

### 16.3 改动一：`root_music` 批量向量化（`src/models.py:698-800`）

三个函数：

| 函数 | 位置 | 作用 |
|---|---|---|
| `sum_of_diags_batched(matrix)` | `src/models.py:698` | `(B,N,N) → (B,2N-1)`，一次算完所有对角线（原版是 15 次独立 kernel） |
| `find_roots_batched(coefficients)` | `src/models.py:725` | `(B,L) → (B,L-1)`，伴随矩阵**显式建在系数所在设备**上 |
| `root_music(Rz, M, batch_size)` | `src/models.py:749` | 全 batch 向量化：一次 EVD + gather + 噪声子空间投影 + **根的选择也用张量完成** |

**为什么结果不变**：`F = U_n U_n^H` 对 `U_n` 的每一列尺度不变，所以批量 EVD 与逐样本 EVD 在特征向量归一化上的差异不影响 `F`；列顺序由 `argsort` 保证一致。返回值三元组的语义也保持一致（第三个仍是"最后一个样本的根"，与原实现的既有行为相同）。

**根的选择**（最后一步）是最容易漏掉的一处：原实现是 `for i in range(batch_size)` 逐样本切片，看起来"不涉及算子所以不要紧"，实际上它每样本一次 `.item()`/索引操作，在 batch 1024 时让这一步独占 **172 ms**。现在用 `torch.where(outside, _SORT_SENTINEL, distance_to_circle)` 把所有"圆外的根"推到排序末尾，再 `argsort` + 切片，整段无 Python 循环。

### 16.4 改动二：验证集 DataLoader 的 batch（`src/training.py:284-286`）

原代码把验证集 batch 写死为 1，4500 个验证样本就是 4500 次逐样本前向。改为 `batch_size=self.batch_size`。**数值不变**：`src/evaluation.py:117-118` 是 `overall_loss += eval_loss.item()` 再除以按样本数累加的 `test_length`，与 batch 无关。
`reproduce_array_mismatch.py:672-675` 里也有同样的一处（脚本会覆盖 `tparams.valid_dataset`），已一并改为 `BATCH_SIZE`。

### 16.5 实测提速（RTX 4060 Laptop，T=100/N=8/τ=8）

`root_music` 本身：

| batch | 原始 ms | 批量 ms | 加速 | samples/s |
|---|---|---|---|---|
| 8 | 11.5 | 2.9 | 4.0× | 693 → 2739 |
| 32 | 41.4 | 7.4 | 5.6× | 774 → 4318 |
| 256 | 337.3 | 54.2 | 6.2× | 759 → 4726 |
| 1024 | 1485.1 | 223.0 | 6.7× | 690 → 4592 |

上面的"批量 ms"是**只做循环批量化**的结果；再把最后那个逐样本的根选择也向量化（§16.3 末段）之后：

| batch | 原始 ms | 批量+根选择向量化 ms | 加速 |
|---|---|---|---|
| 32 | 52.4 | 3.2 | 16.5× |
| 256 | 373.3 | 14.0 | 26.7× |
| 1024 | 1559.7 | 49.3 | **31.7×** |

整步训练（forward + RMSPELoss + backward + Adam）：

| batch | 原始 | 批量 | 再向量化根选择 |
|---|---|---|---|
| 256 | 1255 ms/step（204 samples/s） | 497 ms/step（516 samples/s） | **353 ms/step（725 samples/s）** |
| 1024 | 5177 ms/step（198 samples/s） | 1900 ms/step（539 samples/s） | **1287 ms/step（796 samples/s）** |

峰值显存不变（batch 256 时 75 MiB、batch 1024 时 244 MiB）。换算到论文规模（40500 训练 + 4500 验证），**每 epoch 约 61–64 秒**（batch 512 与 1024 差别很小，见 §16.6），80 epoch 单模型约 **1.4 小时**。

**batch 怎么选**：从 2 到 1024 的实测看，batch ≥ 512 之后每样本成本已经平台化（0.205 → 0.202 ms/样本），batch=2 则要 6.3 ms/样本（**31 倍**）。所以**不要用小 batch 训练**——`--smoke` 的 512 是合适的，全量用 1024。

### 16.6 怎么验证它没改坏数值 / 怎么定位服务器上的慢

仓库根目录的 `verify_root_music_batch.py` 内联保留了改写前的**逐样本原始实现**，在同一批输入上逐项对比：

```bash
python verify_root_music_batch.py           # 等价性 + 提速
python verify_root_music_batch.py --quick   # 只做等价性
```

它检查三件事并给出退出码（0 = 通过）：

- **前向**：M 个 doa 逐样本一致、全部根的 doa **集合**一致（容差 1e-4 rad）。实测最大偏差 **1.6e-6 rad**。
  （只比较集合是因为 `doa_all_batches` 由全部 2N-2 个根导出，批量 EVD 与逐样本 EVD 的**根排列**可能不同；它只被 `src/evaluation.py:121-129` 的 `plot_spec=True` 分支用于画谱图，不进入任何指标。）
- **反向**：对 `Rz` 的梯度相对偏差（容差 1e-2）。实测 **1.3e-5**。
- **提速**：上面两张表。

**定位"训练慢"该跑哪个**：用 `bench_train.py`，它逐段计时并给出本机参考值，一眼就能看出是哪一段慢了几倍：

```bash
python bench_train.py                       # --smoke 的配置 (batch=512)
python bench_train.py --batch 2 256 1024    # 对比不同 batch 的每样本成本
python bench_train.py --device cpu          # 排除"其实跑在 CPU 上"
```

本机（4060）参考输出（eigh + 全部批量化**之后**）：

```
数据生成  2000 样本 1.84 s  (0.920 ms/样本)
batch=2     forward   2.3 ms/step   step    9.6 ms/step   吞吐  206.9 样本/s
batch=512   forward  21.7 ms/step   step  488.8 ms/step   吞吐 1047.0 样本/s
batch=1024  forward  41.0 ms/step   step  968.8 ms/step   吞吐 1056.5 样本/s
```

判读方法：如果 `forward ÷ step`、或者每样本成本与上表的比例关系明显不对（例如 batch=512 的 step 超过 3 秒，或 batch=2 与 batch=512 的每样本成本差不多），说明瓶颈**不在** `root_music`，而在别处（数据搬运、验证集、或落到了 CPU）——把这三种 batch 的完整输出发回来即可定位。

改动梯度路径意味着**最终 RMSPE 会有微小偏移**，所以换用这个版本后请重跑一次 `--smoke --force_data`，对照 §13.5 的表确认量级没变（η=0.025 时 SubNet+r-music ≈ 25.28°、r-music ≈ 4.07°）。已生成的数据集与权重格式不变，可以继续复用。

### 16.7 改动三：`gram_diagonal_overload` 也是逐样本循环（`src/utils.py:247-279`）

这一处最容易被忽略：它**不在** `src/models.py` 里，而在 `src/utils.py`，从 `SubspaceNet.forward` 的最后一步调用。原实现：

```python
for iter in range(batch_size):
    K = bs_kx[iter]
    Kx_garm = torch.matmul(torch.t(torch.conj(K)), K).to(device)   # 每样本一次 matmul
    eps_addition = (eps * torch.diag(torch.ones(Kx_garm.shape[0]))).to(device)
    Rz = Kx_garm + eps_addition
    Kx_list.append(Rz)
```

batch=512 就是 512 次 `conj`+`transpose`+`matmul`+`diag`+`matmul`+`stack`，每次都 `.to(device)`。现在：

```python
Kx_gram = torch.matmul(Kx.conj().transpose(-2, -1), Kx).to(device)
eye = torch.eye(Kx_gram.shape[-1], device=device, dtype=Kx_gram.dtype)
return Kx_gram + eps * eye
```

**注意这里是 `K^H K`（共轭转置在左）**，不是 `K K^H`，改写时别顺手"纠正"。实测：batch 512 时 **57.21 ms → 0.093 ms（612 倍）**，完整 forward **96.5 ms → 28.9 ms（3.3 倍）**。等价性见 §16.6 的 `verify_batched_ops.py`（batch 1/8/512 最大差 3.8e-6）。

**教训（值得记）**：这个仓库的"逐样本 Python 循环"不止一处，而且分布在不同文件里。批量化的顺序应该是**从 profiler 的头号算子往下查**，而不是从自己以为的热点开始——`root_music` 看起来最可疑（又是求根又是 EVD），但 `gram_diagonal_overload` 才是第一个该动的（它只占 2 个 matmul，容易被当成"已经很便宜了"）。用 `python profile_forward.py` 一次就能看到。

**顺带修掉的一个死代码 bug**：`gram_diagonal_overload` 的签名要求 `batch_size`，但 `DeepRootMUSIC.forward`（`src/models.py:255`，改写前）调用它时**没传**，且同一个 `forward` 还在读一个从未赋值的 `self.M`（`src/models.py:258`）。也就是说 **`DeepRootMUSIC` 这个模型从来没能跑过一次**——两次调用都会抛异常。已修：`batch_size` 改为可选（默认从 `Kx.shape[0]` 推断），`DeepRootMUSIC.__init__` 增加 `M: int = 2` 参数。它与本复现无关（`ModelGenerator` 构造不出这个模型），但既然在同一行上，就一并修掉并记在这里。


### 16.8 改动四：`eig` → `eigh`（`src/models.py` 的 `root_music`）

**这一节纠正了本文档早先自己的一个判断。** 早先这里写的是"不要换 `eigh`，因为特征值简并时噪声子空间会旋转"——那时只看到"`F` 会变"就下了结论，**没有去查变得对不对**。补做的三项测量把结论推翻了：

| 测量（batch 512，本机） | `eig` | `eigh` |
|---|---|---|
| 8×8 特征分解耗时 | 7.40 ms | **0.24 ms（31×）** |
| 特征向量正交性 `‖V^H V − I‖` | 3.8e-04 | **1.8e-06** |
| 噪声投影 `F = U_n U_n^H` 的幂等偏差 `‖F² − F‖` | 1.4e-04 | **1.1e-06** |

也就是说：`eig` 在 float32 下返回的特征向量**根本不正交**，`F` 本来就不是一个合法的投影矩阵。`U_n` 的"旋转"不是 `eigh` 引入的问题，而是 `eig` 把它算错了。`eigh` 走 Hermitian 专用例程，两个精度指标都好了三个数量级，顺带还快 31 倍（通用求解器在小批量 8×8 上的 CUDA 路径本来就是 CPU-bound，见 §16.1）。

改动很小：

```python
eigenvalues, eigenvectors = torch.linalg.eigh(Rz)
eigenvalues = torch.flip(eigenvalues, dims=[-1])       # eigh 返回升序
eigenvectors = torch.flip(eigenvectors, dims=[-1])
n = Rz.shape[-1]
Un = eigenvectors[:, :, M:]
```

**前提在数值上成立**：`eigh` 要求 Hermitian，而 `Rz` 并不严格是。但实测 `‖Rz − Rz^H‖_max = 2.4e-07`（相对 `‖Rz‖` 是 float32 舍入量级），即"它是 Hermitian"这件事不是假设。`torch.linalg.eigh` 只读下三角，等于隐式对称化。`preflight_check.py` 已加一项断言（§16.10）。

**DoA 不变**：单元级 `max|ΔDoA| = 1.1e-03` 度；端到端跑 `--smoke --force_data` 后六个 RMSPE 与 §13.5 **逐位相同**（25.282 / 4.069 / 25.341 / 5.019 / 26.471 / 8.554 与 39.679 / 26.480 / 38.216 / 28.325 / 38.591 / 29.172）。原因是 DoA 只经由 `F` 进入多项式，非简并时 `eigh` 与 `eig` 的特征向量相同；只有近似简并（实测 `|λ₁|−|λ₂|` 最小 4.6e-5）时两者才在简并子空间内选不同的基，而这时 `eigh` 选的基让 `F` 仍然是**合法投影**——这正是我们想要的。

**已生成的数据集与权重不受影响**：`Rz` 完全由模型权重与输入决定，改的只是"怎么分解它"，所以旧 `.pt` 与旧权重可以继续用。

### 16.9 改动五：ESPRIT 也批量化（`src/models.py` 的 `esprit`）

只有 `--diff_method esprit`（`SubspaceNetEsprit`）走这条路。原实现与 `root_music` 同样的毛病：`for iter in range(batch_size)` 逐样本、每样本两次 `torch.linalg.eig`。实测 batch 512 原实现 **664 ms**，批量版 **2.3 ms（288×）**。改写要点：

- 两次分解都批量做：第一次 `eigh`（协方差 Hermitian），`phi`（M×M）用 `eigvals`；
- `Us_upper` 是**方阵**，原代码本来就调 `pinv`，批量 `pinv` 值一致（最小二乘解，不是"逆"）；
- 换 `eigh` 后**不再需要 `argsort(|λ|)`**：Hermitian 矩阵的特征值已按升序返回，`flip` 后即降序。

```python
eigenvalues, eigenvectors = torch.linalg.eigh(Rz)
eigenvectors = torch.flip(eigenvectors, dims=[-1])
Us = eigenvectors[:, :, :M]                        # [B, N, M]
Us_upper, Us_lower = Us[:, :-1, :], Us[:, 1:, :]   # [B, N-1, M]
phi = torch.linalg.pinv(Us_upper) @ Us_lower       # [B, M, M]
phi_eigenvalues = torch.linalg.eigvals(phi)
doa_batches = -1 * torch.arcsin((1 / np.pi) * torch.angle(phi_eigenvalues))
```

**验证**：`python verify_esprit_batch.py`（仓库根，内联保留原逐样本实现）→ exit 0。前向 max 偏差 batch 1/2/8/32/256/512/1024 = 1.9e-06 / 3.2e-06 / 2.5e-05 / 9.3e-05 / 4.9e-04 / 5.9e-04 / 2.9e-04 rad（容差 1e-3）；梯度相对差 ≤ 3.8e-04。**误差随 batch 变大是"取 batch 内最大值"的极值统计**，不是实现有问题；`arcsin` 的自变量接近 ±1 时也会放大误差——这是容差取 1e-3 而非 1e-4 的原因。

**对本复现无影响**：`reproduce_array_mismatch.py` 用 `diff_method="root_music"`，不经过 `esprit`；已训练的 root_music 权重也不受影响。这处改动只帮助想用 `--diff_method esprit` 训练的人。

### 16.10 完整的提速账（RTX 4060 Laptop，batch 512）

| 阶段 | 最初 | 现在 | 倍数 |
|---|---|---|---|
| `gram_diagonal_overload` | 57.21 ms | 0.093 ms | 612× |
| 8×8 特征分解（`eig`→`eigh`） | 7.40 ms | 0.24 ms | 31× |
| `root_music`（合计） | ≈ 1670 ms（按 16 样本外推） | 20.1 ms | ≈ 83× |
| `esprit`（仅 esprit 分支） | 664 ms | 2.31 ms | 288× |
| 完整 forward | 96.5 ms | 21.7 ms | 4.4× |
| **整步训练** | 1112 ms/step | **488.8 ms/step** | **2.3×** |
| 吞吐 | 663 样本/s | **1047 样本/s** | 1.6× |
| 推算论文规模每 epoch | ≈ 64 s | **≈ 41 s** | 1.6× |

（这张表是**改动六之前**的状态。加上 §16.13 的 `RMSPELoss` 批量化之后，整步从 488.8 ms 降到 **36.0 ms**、吞吐到 **14227 样本/s**、每 epoch **≈2.8 s**。）

**当时以为瓶颈换人了**：那会儿看整步 489 ms 里 forward 只占 21.7 ms，于是判断"96% 在反向传播，再想提速得换思路"。**这个判断是错的** —— 反向那 96% 并不是"反向传播本身贵"，而是 `RMSPELoss` 的逐样本循环（§16.13）。教训：`forward(/no_grad/)` 与 `完整 step` 之间的差额**不等于**"反向传播的固有成本"，必须再用 `torch.profiler` 的设备侧时间表看一眼是谁在里面。


### 16.11 还没做的项（按性价比排序）

1. **`src/utils.py:128` `find_roots_torch`**：伴随矩阵建在 CPU 上（§16.2 的陷阱）。`root_music` 用 `find_roots_batched`、`esprit` 已批量化，所以现在基本没有生产路径走它。
2. 两个评估用 DataLoader 加 `num_workers=4, pin_memory=True`（`reproduce_array_mismatch.py:710-711`）。注意数据是**内存里的张量列表**，不是磁盘 I/O，收益有限。
3. `src/training.py:437` 每个 best epoch 都会 `copy.deepcopy(model.state_dict())`；改成存盘 + 结束回读可省一份拷贝峰值。模型只有 0.17 MB，收益很小。
4. **反向传播**：`RMSPELoss` 那部分已由 §16.13 解决。剩下的反向主要是 `SliceBackward0` / `DiagonalBackward0` 这类按根逐样本展开的小算子，收益递减。
5. **`find_roots_batched` 里的 `torch.linalg.eigvals`**：见 §16.14。改动六之后它已经重新变成前向里最大的一项（本机 batch 512：`linalg_eig` + `linalg_eigvals` 合计占设备侧时间 37%），是服务器上**最后**一个大头。

### 16.12 指定 CUDA 设备（多卡 / 多人共用机器）

本仓库所有代码把设备写死成模块级常量（`src/utils.py:32`、`src/data_handler.py:40`、`src/criterions.py:35` 都是 `cuda:0`），**业务脚本里没有 `--device` 之类的参数**。要换卡有两种做法，推荐第一种：

**做法一（推荐，零代码改动）：`CUDA_VISIBLE_DEVICES`**

```bash
# 只用物理 3 号卡。进程内 cuda:0 就是物理 GPU 3
CUDA_VISIBLE_DEVICES=3 python -u reproduce_array_mismatch.py all --scenario spacing --n_train 45000

# 两张卡各跑一半失配水平（注意 DATA_ROOT 必须不同，否则数据集/npz 互相覆盖）
CUDA_VISIBLE_DEVICES=0 SUBSPACENET_DATA_ROOT=/data2/cyf/subn_a \
  python -u reproduce_array_mismatch.py all --scenario spacing --grid 0.025,0.05  > log_a.txt 2>&1 &
CUDA_VISIBLE_DEVICES=1 SUBSPACENET_DATA_ROOT=/data2/cyf/subn_b \
  python -u reproduce_array_mismatch.py all --scenario spacing --grid 0.10,0.15   > log_b.txt 2>&1 &
```

关键点：`CUDA_VISIBLE_DEVICES` **会把可见卡重新编号**，所以代码里的 `cuda:0` 自动映射到你选的那张，不需要改任何源码。多进程训练时 `torchrun` 的 `local_rank` 同理（它是可见卡的序号，不是物理号）。

**做法二：`--device`（**所有脚本都已支持**，包括正式的复现脚本）**

`reproduce_array_mismatch.py`、`bench_step_split.py`、`bench_train.py`、`probe_forward_detail.py` 都支持 `--device default|cpu|cuda|cuda:2|2`（`profile_forward.py` 没加，用它时请走 `CUDA_VISIBLE_DEVICES`）。正式跑实验时可以这样直接指定：

```bash
python -u reproduce_array_mismatch.py all --scenario spacing \
    --n_train 45000 --n_test 5000 --epochs 80 --batch_size 1024 \
    --device 1 > run.log 2>&1 &
```

启动时会先打印一行设备确认，免得"以为在卡 1 上跑"结果落在别人占用的卡 0 上：

```
[设备] cuda:1  NVIDIA RTX PRO 6000 Blackwell Server Edition  (CUDA_VISIBLE_DEVICES=未设置)
```

实现方式是在**导入 `src` 之前**从 `sys.argv` 里取出该参数并改写 `src.utils.device`。这里有一个容易漏的细节：`src.training` / `src.evaluation` / `src.models` 用的是 `from src.utils import device`（`import *` 同理），那是**值绑定**——它们各自持有一份拷贝，所以脚本必须把这几份**逐份改写**，只改 `src.utils.device` 不够。`_early_device()` 已经这么做了。

`--device 2` 的 `2` 是**可见卡**里的序号，不是物理号：如果同时设了 `CUDA_VISIBLE_DEVICES=5,6`，那 `--device 1` 指的是物理 6 号卡。`main.py` 仍没加（它是官方 demo，改源码或直接用环境变量即可）。

**怎么确认卡有没有被别人占：**

```bash
nvidia-smi                                                    # 当前占用与利用率
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
watch -n 5 nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv   # 跑的时候盯着
```

**★ 但不要拿"卡被占用"去解释服务器的慢。** 两条硬证据把它排除了：

1. `torch.linalg.eigvals` 在**本机 CPU 上 15.9 ms / 512 矩阵，在 GPU 上也是 15.9 ms** —— 完全一样。既然 CPU 上同样慢，就不可能是 GPU 争用；这是 cuSolver 小批量非对称特征值求解的**每矩阵固定开销**（8×8 与 14×14 同价：5.7 ms vs 16.4 ms）。
2. 服务器上耗时的算子换成 `eigh` 之后立刻从 11.99 s 掉到 2.19 ms。如果是卡被占，`eigh` 会一起变慢；而同一台机器上 `eigvals`（14×14）仍要 7.7 s，`eigvalsh` 只要 2.28 ms，**差 3400×**。

GPU 争用会造成的是**几倍以内**的抖动：本机同一段代码、同一台机器先后跑出 514 ms/step 与 660 ms/step（28% 差），当时另一个任务正在共用这张 4060（`nvidia-smi` 显示 33% 利用率）。所以：

- 看到的劣化在**几倍以内** ⇒ 值得查占用、用上面的环境变量换一张空闲卡。
- 看到的劣化是**几百倍**（服务器的 `eigvals` 对比本机是 430×）⇒ 换卡没用，原因在算子本身（§16.14 的 `eigvals` 一节）。

**★ 用做法二时踩过的一个坑（已修）**：`--device` 只改写了 `src.utils.device`，而 `src/criterions.py:35` 有**另一个**同名的导入期常量（`cuda:0`）。于是 `python bench_step_split.py --batch 2 512 --device 1` 在算 loss 时把预测搬到 `cuda:0`、目标却还在 `cuda:1`，报：

```
RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cuda:1!
```

修法见 §16.14 末尾：判据函数不再看那个导入期常量，而是**跟随传进来的预测张量所在的设备**。`CUDA_VISIBLE_DEVICES`（做法一）本来就把可见卡重编号成 `cuda:0`，所以从来没暴露这个问题。

### 16.13 改动六：`RMSPELoss` 也是逐样本循环 —— 这次是**反向**的大头

这是服务器 `bench_step_split.py` 的结果把方向扭转过来之后才找到的。在指定空闲卡之后，服务器上 batch=512 的拆分成：

```
forward (no_grad)     365 ms   (713 us/样本)
forward (带计算图)     422 ms
backward only        5411 ms   <-- 93.8% 在这一行
完整 step (含 Adam)   5849 ms   (11.4 ms/样本)   => 吞吐 87.5 样本/s
```

本机同一脚本是 forward 21 ms / backward 488 ms。**两台机器的前向差了 17 倍，反向只差 11 倍** —— 但真正反常的不是倍数，而是 `backward` 比 `forward` 大了 12.8 倍。前向里最大的单项是 `eigvals`，它本身只占 `forward` 的 4.8%，所以"反向那么贵"不可能来自某一两个算子，只能是**算子数量**。

用 `torch.profiler` 看**设备侧**时间（`device_time_total`；用 `cpu_time_total` 看会得到近似为零的假象，因为 CUDA 异步），排第一的是：

```
autograd::engine::evaluate_function: MinBackward1   484 ms/call   1536 calls
MinBackward1                                        460 ms/call   1536 calls
```

1536 = 3 步 × 512 样本，即**每样本一次**。来源是 `src/criterions.py` 的 `RMSPELoss.forward`：

```python
for iter in range(doa_predictions.shape[0]):        # 512 次
    ...
    prediction_perm = permute_prediction(batch_predictions)
    for prediction in prediction_perm:               # M! 次
        error = (((prediction - targets) + (np.pi / 2)) % np.pi) - np.pi / 2
        rmspe_list.append((1 / np.sqrt(len(targets))) * torch.linalg.norm(error))
    rmspe.append(torch.min(torch.stack(rmspe_list, dim=0)))   # <-- 隐式同步
return torch.sum(torch.stack(rmspe, dim=0))
```

即 `batch × M!` 次微小的归约，每次前面还有一次 `torch.min` 带来的**主机/设备同步**。GPU 算得再快也没用：它每算一个 2 元素的 min 就要等一次 CPU。

**改法**（`src/criterions.py`，同时把 `MSPELoss` 一起改，两者结构相同；新增 `permute_prediction_batched` 作为 `permute_prediction` 的批量版）：

```python
prediction_perm = permute_prediction_batched(doa_predictions).to(device)  # [B, M!, M]
error = (((prediction_perm - doa.unsqueeze(1)) + (np.pi / 2)) % np.pi) - np.pi / 2
rmspe_val = (1 / np.sqrt(doa.shape[-1])) * torch.linalg.norm(error, dim=-1)  # [B, M!]
return torch.min(rmspe_val, dim=1).values.sum()
```

注意三处**不能改**的语义：① 最后是 `sum` 不是 `mean`（所以打印出的 loss 随 batch 线性增长，这是原样保留的）；② 归一化是 `1/sqrt(M)`、且 `torch.linalg.norm(error)` 取的是**整个 [M] 向量的 L2**，不是按元素；③ 每个样本内部那 M! 次计算的顺序**逐位不变**，因此结果不是"近似相同"。

**实测等价性（`verify_batched_ops.py` 的 `check_loss`，M=2/3 × batch 1/8/512）**：

| 量 | 结果 |
|---|---|
| loss 差 | **0.000e+00**（逐位相同） |
| 梯度相对差 | **0.000e+00**（逐位相同） |

**实测提速（本机 RTX 4060 Laptop，batch 512，`bench_step_split.py`）**：

| 阶段 | 改前 | 改后 | 倍数 |
|---|---|---|---|
| forward（带计算图） | 29.4 ms | 28.7 ms | — |
| **backward only** | **487.5 ms** | **7.4 ms** | **66×** |
| **完整 step（含 Adam）** | **514.4 ms** | **36.0 ms** | **14.3×** |
| 吞吐 | 1047 样本/s | **14227 样本/s** | 13.6× |
| 推算论文规模每 epoch | 40.8 s | **2.8 s** | 14.6× |

batch=2 同时从 13.7 ms/step 降到 10.0 ms/step（小 batch 下反向本来就没多少活，收益自然小）。

**服务器上实测（`bench_step_split.py --batch 2 512 --device 1`，RTX PRO 6000 Blackwell / torch 2.10.0+cu128）**：`forward (no_grad)` 365.08 ms、`forward (带计算图)` 422.49 ms、`backward only` 5410.67 ms、`完整 step` 5848.86 ms（11423.556 µs/样本）、吞吐 87.5 样本/s。即 **前向只占整步 6.2%，反向 + Adam 占 93.8%** —— 与"逐样本循环的主体在反向"完全吻合。

**同一批数据里 `root_music` 的内部拆分（batch=512）**：`sum_of_diags_batched` 0.146 ms、构造伴随矩阵 0.033 ms、**`linalg.eigvals(8x8) complex64 = 283.088 ms`（552.45 µs/矩阵）**、`linalg.eigh(8x8)` 对照仅 0.127 ms。所以前向的每样本固定成本几乎全部是 `eigvals`（283 ms / 365 ms = 78%），它是前向里最后一个大头，见 §16.14。

**改完之后瓶颈又换人了**（本机 batch 512，设备侧时间）：`aten::linalg_eig` 与 `aten::linalg_eigvals` 合计占 37%，`Optimizer.step#Adam.step` 占 2%，其余是 `SliceBackward0` / `DiagonalBackward0` / `copy_` / `zeros` 这类分散的小算子。**现在反向已经比前向便宜了（7.4 ms vs 28.7 ms），前向重新成为大头**，而前向里能动的就是最后那一项 `eigvals` —— 见 §16.14。

### 16.14 `find_roots_batched` 的 `eigvals`：为什么它慢，以及这条路已被判死

**它慢在哪**（全部本机实测，batch 512 的 14×14 复矩阵）：

```
eigvals complex64 (现状)   15.90 ms     eigvals float32          7.53 ms
eigvals complex128         21.62 ms     eigvals float64         10.29 ms
eigvals complex64 在 CPU   15.92 ms  <-- 与 GPU 完全相同
eigvalsh 14x14 complex64    0.38 ms  <-- 快 42x
n=8 5.673 | n=14 16.411 | n=16 21.435 | n=32 88.594 ms       (eigvals)
n=8 0.375 | n=14  0.424 | n=16  0.446 | n=32  2.981 ms       (eigvalsh)
分块 32/64/128/256: 19.5 / 16.6 / 16.0 / 16.6 ms（分块无益）
torch.set_num_threads(1/2/4/8): 16.26 / 14.12 / 15.02 / 16.06 ms（无影响）
preferred_linalg_library cusolver/magma: 15.82 / 16.59 ms（无影响）
```

⇒ 成本由**每矩阵固定开销**主导（8×8 与 14×14 只差 2.9×，远低于 O(n³) 的 5.4×），且**与设备无关**（CPU 上一样慢）。所以降次、换 dtype、换 device、换 linalg 后端都救不了；唯一出路是**别用非对称求解器**。

> 顺带一条与"换卡/多进程并行"有关的实践建议：这台服务器 `torch.get_num_threads() = 192`，而这几个 linalg 调用在 CPU 侧串行等待。如果你按 §16.12 的做法一开**两个进程各占一张卡**，两边都会各自起满线程池、互相抢 CPU，实测可能比单进程还慢。此时显式限一下：`OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -u ...`（真实业务脚本里 linalg 是主机侧等待，8 个线程足够；留出余量给 GPU 调度）。

**已确认的数学结构**：那个 15 系数多项式是**自逆（self-inversive）**的，`a_k = conj(a_{2m-k})`（实测残差 2.98e-08，float32 舍入量级；用 `R(z) = z^{2m} conj(p(1/conj z)) / p(z)` 判据得 `|R| = 1.000000 ± 3e-6`）。它的 14 个根**成"同角度、模互为倒数"的 7 对**：

```
sample 0: (-119.906,1.3992) (-119.906,0.7147)   <- 1/1.3992 = 0.7147
          (-75.114,13.8636) (-75.114,0.0721)
          ...
|z| 分位数 0.356 / 0.541 / 1.001 / 1.849 / 2.809   (min 0.0721, max 13.86)
```

**注意根离单位圆非常远**。这直接判了另一条路的死刑：曾试过"在单位圆上粗扫 `|p(e^{iω})|`、取 M 个极小值当种子再做 Newton 复根"，实测 **29.3% 的样本误差超过 1 度、最大 77.7 度，且比它要替代的 `eigvals` 还慢 35 倍**。原因是前提就不成立 —— 极小值位置不对应根的角度，"离圆最近的根"排序里 rank 1 与 rank 2 平均隔 0.285，第 2 个源的角度在圆上根本找不到对应极小值。**这条路的失败是方法性的，不是调参问题。**

**关于降次的那条路（已实测判定：走不通）**：同角度成对曾让人以为 `p(z) = z^7 P(z + 1/z)` 成立、7 个 `w = z + 1/z` 是实数（`1.3992 + 1/1.3992 = 2.1139` …），从而变成"7 次实系数多项式在 `[-2,2]` 上的实根问题"，可用**对称三对角 + 秩一**的 Chebyshev 伴随矩阵走 `eigvalsh`（同规模是 `eigvals` 的 **40 倍**）。

**实测结论：这个降次不成立。** `.scratch_probe.py` 的输出：

```
max|a_k - conj(a_14-k)| / max|a| = 1.987e-08      <- 自逆成立（这才是同角度成对的来源）
max|a_k - a_14-k|       / max|a| = 2.395e-01      <- palindromic 不成立
max|Im a| / max|a|               = 1.198e-01      <- 系数本质上是复数

[1] identity  p(z)/z^7 =?= P(w),  w = z + 1/z
    残差（实系数 deg-7 P，只取 Re a）  : 3.051e-01
    残差（复系数 deg-7 P，朴素做法）    : 6.101e-01
    精确分解 A(w) + i(z-1/z)B̃(w) 的残差 : 1.069e-07   <- 这才是真正的恒等式
    || i(z-1/z)B̃ || / ||A||（能量占比） : 0.2722

[3] deg-7 P(w) 的根 vs 参考角度
    实 P：frac real = 0.1473，frac(|w|<=2 且 real) = 0.0000
          与参考角度的最大差 29.47 度、平均 7.37 度
```

⇒ **自逆只保证"根成同角度、倒数模的对"，并不保证能写成 `w = z + 1/z` 的 7 次多项式。** 那需要 `a_k` 全为实数（即同时是 palindromic），而实测虚部占比 12%、逐对 `|Im a_j|/|a_j|` 高达 0.47~0.69。真正的恒等式带一个 `i(z - 1/z) B̃(w)` 修正项，能量占比 27%，丢掉它残差就是 0.3 量级。所以这条路**不是"还没走完"，而是走不通**；`eigvals` 在这个结构下没有便宜的替代。

**本文件曾写错、现已更正的两处**：① "降次后 `P(w)` 的根是复的、57% 不满足 `|Re(w)| ≤ 2`、不可用" —— 结论碰巧对，但当时给的理由（递推选错基）不完整，真正原因是上面这条；② "反向传播占 96%、是固有成本" —— 见 §16.10 的更正。

### 16.15 改动七：判据函数跟随预测张量的设备（修 `--device N` 上的 cuda:0/cuda:1 冲突）

`src/criterions.py` 顶部和另外两个模块一样，有**导入期定死**的设备常量：

```python
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
```

`RMSPELoss.forward` / `MSPELoss.forward` 原来用它把预测搬到"默认卡"，于是 `--device 1`（或任何把工作卡设成非 0 的方式）下，预测被搬去 `cuda:0`、目标却还在 `cuda:1`：

```
RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cuda:1!
```

注意 `CUDA_VISIBLE_DEVICES=1` **不会**暴露这个问题 —— 它把可见卡重编号，进程里的 `cuda:0` 就是你要的那张；只有做法二（`--device`）会。

**改法**：不再看那个导入期常量，改为**跟随传进来的预测张量**。新增一个模块级小工具，并在两个判据的 `forward` 开头取一次：

```python
def trainable_device(module, reference: torch.Tensor) -> torch.device:
    """判据里临时张量该放哪：跟着预测张量走，而不是跟着导入期常量走。"""
    cached = getattr(module, "_followed_device", None)
    if cached is not None and cached == reference.device:
        return cached
    module._followed_device = reference.device
    return reference.device


        target_device = trainable_device(self, doa_predictions)
        prediction_perm = permute_prediction_batched(doa_predictions).to(target_device)
        error = (((prediction_perm - doa.to(target_device).unsqueeze(1)) + (np.pi / 2)) % np.pi) - np.pi / 2
```

三个细节：① 缓存放在**普通属性** `_followed_device` 上，不用 `register_buffer`（后者会进 `state_dict`，而且往里写 `torch.device` 会报类型错）；② `doa.to(target_device)` 让异卡时目标也能被显式搬过去，`requires_grad` 的目标仍然可导；③ 普通运行（预测本来就在 `src.utils.device` 上）行为完全不变，`new_device == predictions.device` 是恒等映射。

**验证**：`verify_batched_ops.py` 新增的 `check_loss_device_pinning()`（`[3/4]`）把 `src.criterions.device` **故意指到 `cpu`**，预测与目标都在 GPU 上，断言两个判据的 loss 不变：

```
[3/4] 判据函数的设备跟随（回归：--device 1 时的 cuda:0/cuda:1 冲突）
  RMSPELoss: 模块常量故意指错后 loss 差 0.000e+00  [OK]
  MSPELoss:  模块常量故意指错后 loss 差 0.000e+00  [OK]
```

本机没有第二张卡，所以用"把模块常量指到 `cpu`"复现同一类错配；同时也用 `bench_step_split.py --batch 8 --device cpu` 跑通了非默认设备的完整路径（含 `forward`/`backward`/Adam，参数量 41761 校验通过）。

> **换卡跑之前先 `git pull`**，否则 `--device N` 会在算 loss 时崩。


### 16.16 评估阶段为什么慢：大头是经典 MUSIC 的网格扫描，不是 SubspaceNet

这个结论来自一次实测分解（本机 RTX 4060 Laptop / torch 2.0.1+cu118，200 个测试样本；下表是**网格向量化之前**的状态，向量化见 §16.17）：

| 项目 | 每样本耗时 | 说明 |
|---|---|---|
| `r-music`（经典） | 0.286 ms | 求根，本来就快 |
| `esprit`（经典） | 0.140 ms | 求根，本来就快 |
| **`music`（经典）** | **157.707 ms** | **占经典三算法的 99%（已在 §16.17 向量化到 10.6 ms）** |
| SubspaceNet 前向 batch=1 | 3.572 ms | 旧评估路径 |
| SubspaceNet 前向 batch=32 | 0.179 ms | 批量化后 |
| SubspaceNet 前向 batch=200 | 0.059 ms | |

两条结论：

1. **感觉到的"test 慢"主要来自经典 MUSIC**。它每次预测都在 18000 点网格上逐角度重算一遍二次型（`src/methods.py` 的 `spectrum_calculation`），而 Root-MUSIC / ESPRIT 只要 0.14～0.29 ms。三个经典算法合计 **173 ms/样本**，SubspaceNet 三个算法合计只有 **11.1 ms/样本**。按论文规模（5000 次 Monte Carlo × 4 个失配水平）算，经典 MUSIC 一项就要吃掉约 58 分钟，SubspaceNet 全部只要约 4 分钟。
2. SubspaceNet 侧原来还有 **3× 冗余前向**：`eval_on_test` 的外层是 `for algo in algorithms:`，三个算法各把整份测试集前向重算一遍，而 `Rz` 与用哪个算法无关。

**已落地的改法**：新增 `--eval_batch`（默认 `1`），把评估改成"**一个 batch 只前向一次，Rz 共享给三个算法**"：

```bash
python reproduce_array_mismatch.py eval --eval_batch 512 --device 0     # 正式跑用它
```

- `--eval_batch 1` 时走的仍是逐样本路径，**与改动前的数字逐位一致**（实测 25.610 / 25.513 / 25.619 / 3.933 / 5.693 / 8.859）。
- `--eval_batch 4` 与 `--eval_batch 12` 给出**完全相同**的结果 ⇒ 分批不改变数值。
- 批量化后 SubspaceNet 侧从 11.133 ms/样本降到 **0.464 ms/样本（24×）**。

**改这个函数时踩到的两个坑（都会让结果静默变差，不会报错）**：

1. **DoA 是逐样本随机的**，不是"一批共享一个真值"。`signal_creation.set_doa` 对每个样本重抽一次 DoA，所以批次里第 0 个样本的 DoA **不能**当整批的真值。写错时 `SubNet+r-music` 从 25.6083 变成 **28.7764**（差 3.17 度）—— 看起来"结果差点但不离谱"，很容易蒙混过去。批内共享的只有"同一失配水平"这件事。
2. **`evecs[:, :, idx]` 在 3-D 下是错的**。`idx` 形状是 `(B, N)`，这种高级索引会按**前导轴**广播、把 batch 打乱，随后 `Un @ np.conj(Un).T` 抛 `matmul` 的核心维不匹配。必须用 `np.take_along_axis(evecs, order[:, None, :], axis=2)`。

另外，SubNet 分支里的 MUSIC 用 `np.linalg.eig`（**不是** `eigh`）是为了与 `src/methods.py` 的 `subspace_separation` 逐位对齐：在简并子空间里 `eigh` 会旋转特征向量，实测某样本 `|λ1| - |λ2|` 小到 4.6e-5。

**回归覆盖**：`preflight_check.py` 新增两项 —— `steering_vec_batch 与逐角度 steering_vec 一致`、`评估路径分批与逐样本给出同一组数字（--eval_batch 不改变结果）`。后者不训练模型，直接比较 `batch=1` 与 `batch=6` 的 RMSPE，容差取 `1e-4 × RMSPE`（未训练模型的特征值可能近乎简并，逐点预测可以差到 1e-4 度，但 RMSPE 这种**系统性**错误一定看得出来）。写这个检查时连续踩了三次形状错，最后固定为："`root_music` 返回三元组、`esprit` 直接返回张量" —— 混用 `[0]` 会串位。

### 16.17 改动八：MUSIC 谱与 MVDR 响应的 18000 点网格也向量化了

§16.16 指出经典 MUSIC 的网格扫描是评估阶段的大头，这一节把它做掉。

**改法**：`SystemModel` 新增 `steering_vec_batch(theta, f=1, array_form="ULA", nominal=False)`（`src/system_model.py`，只在 `nominal=True` 下工作，见下），随后

- `MUSIC.spectrum_calculation`（`src/methods.py`）：`core_equation = np.real(np.einsum("gn,nm,gm->g", conj(A), Un_UnH, A))`，一次取二次型的**对角元**；
- `MVDR.narrowband`：`response_curve = 1.0 / np.real(np.einsum("gn,gn->g", conj(A), A @ inv_covariance))`。

**实测（`verify_music_batch.py`，18000 点网格）**：

| 项目 | 逐角度循环 | 批量 | 倍数 |
|---|---|---|---|
| MUSIC 谱 | 173.97 ms/样本 | **10.647 ms/样本** | 16.3× |
| MVDR 响应曲线 | 226.51 ms/样本 | **6.828 ms/样本** | 33.2× |
| 参照：Root-MUSIC | — | 0.276 ms/样本 | — |

等价性（同一个 `Un`、同一张网格）：`core_equation` 最大差 `8.006e-15`（相对 `1.001e-15`）、谱峰值位置一致（6707）、端到端预测角度差 `0.000e+00` rad；MVDR 响应最大差 `4.444e-15`（相对 `7.160e-16`）、峰值位置一致（6704）。⇒ **是纯提速，不是近似**。

**MVDR 这一项踩了两个坑，都值得记**：

1. **共轭方向**。原循环里 `a` 是**列向量**且 `a[m] = exp(+j·2π·d·m·sinθ)`，而 `steering_vec_batch` 返回的行是 `exp(-j·2π·d·m·sinθ) = conj(a[m])`。因 `invC` Hermitian 有 `a^T @ invC = (invC @ conj(a))^T`，行向量必须取 `np.conj(A)`；直接用 `A` 算的是"共轭导向矢量"的响应，各角度相对缩放不同，相对偏差 **3.581e-01**。
2. **必须用化简式，不能照抄 `num/d²`**。按推导 `response_g = a^H invC C_loaded invC a / d_g²`（`d_g = a_g^H invC a_g`），但先形成 `invC @ dl @ invC` 会经过一个 `cond ~ 1.3e3` 的中间量：矩阵层面残差只有 `1.39e-17`，作用到 `a` 上却放大到 **1.7e-4**，被 `d² ≈ 0.0603` 一除到 `4e-3`，再被 `argmax` 放大成错误峰值。改用恒等式 `invC C_loaded invC = invC`（`C_loaded` 可逆且 `invC` 是它的逆）后 `response_g = 1/d_g`，与循环版相差 `7.2e-16`。**定位方法**：把"向量化式"与"循环式"的中间量逐项并列打印，发现 `num/d²` 与循环版**完全相等**、而 `||v − c·a|| = 0.00599`（`v` 与 `a` 不平行）—— 两条一起把"共轭方向"和"必须除 `d²`"钉死，才敢去查条件数。

**为什么 `steering_vec_batch` 拒绝 `nominal=False`**：带失配的流形每个样本都不同，本身不构成"网格"，没有批量意义；更重要的是 `nominal=False` 会**抽取失配参数**，那会扰动全局随机流、破坏数据生成的可复现性。所以直接抛 `ValueError`（回归见 §16.16 提到的 preflight 新增项）。

### 16.18 评估阶段还没做的项

1. 两个评估用 DataLoader 加 `num_workers` / `pin_memory`：数据是**内存里的张量列表**，不是磁盘 I/O，收益有限。
2. 若要再省，可让评估**只跑需要的算法**（`--algorithms`），经典 MUSIC 现在已不是大头。


## 17. 通道幅相误差 Γ：把实验从"间距 / 加噪"扩到"幅相"

> 本节记录的是**新增**的能力，不在论文 Fig. 9 里。任务书在 `docs/TASK_gain_phase_errors.md`
> （该目录被 `.gitignore` 的 `docs/*` 忽略，只在本地保留），本节是它的落地说明与实测记录。

### 17.1 模型：Γ 是一个对角阵

论文式 (21) 只描述**位置**失配（阵元间距 δ_m 偏离半波长）。真实阵列还有**通道**失配——
每个阵元的复数响应（幅度 + 相位）各自偏离标称值，写成矩阵就是一个对角阵乘在流形左边：

```
Γ = diag{g_1, ..., g_N},     g_m = (1 + δg_m) · exp(j·δφ_m)
```

抽样方式（`√12` 不是随手写的）：

```
δg_m  = √12 · σ_g  · ξ_m,    ξ_m ~ U[-1/2, 1/2]
δφ_m  = √12 · σ_φ  · ς_m,    ς_m ~ U[-1/2, 1/2]
```

均匀分布 `U[-1/2,1/2]` 的标准差是 `1/√12`，乘 `√12` 刚好把 `g_m` 的标准差标定成 **σ_g**
本身（而不是 `σ_g/√12`）；取值范围因此是 `1 ± √3·σ_g`（峰值为标准差的 `√3` 倍，不是 3 倍）。
这样 `σ_g` 才有"线性比值"的物理含义：`σ_g = 0.05` 就是"5% 的 1σ 幅度误差"。

三个新参数（`src/system_model.py` 的 `SystemModelParams`）：

| 参数 | 含义 | 默认 |
|---|---|---|
| `gain_err_std` | 幅度误差标准差 σ_g（线性比值，0.05 = 5%） | 0.0 |
| `phase_err_std_deg` | 相位误差标准差 σ_φ（**度**） | 0.0 |
| `shared_array_mismatch` | 见 §17.2 | False |

### 17.2 Step A / Step B：Γ 属于阵列，不属于信源

这是这一块唯一容易做错的设计点。`frames` 里每个样本有 M=2 个信源，而**一副阵列只有一套
通道响应**——同一个样本里两个信源必须乘**同一个** Γ。原来 `steering_vec` 被每个信源各调
一次，如果 Γ 就在里面抽，得到的会是"每个信源各有一套随机增益"，那不是阵列失配，而是让
问题本身不可解。

- **Step A（默认，`shared_array_mismatch=False`）**：Γ 在 `samples_creation` 里每样本抽
  **一次**，两个信源共用；`bias` / `eta`（位置）的抽样位置**不动**，仍在 `steering_vec`
  里逐信源抽。改动面最小，旧行为完全保留。
- **Step B（`shared_array_mismatch=True`）**：`bias` / `eta` 也提升到每样本抽一次，与 Γ
  一起打包成 `ArrayMismatchState(bias, dist_offset, gamma)` 传给 `steering_vec`。物理上
  更自洽（位置与幅相同属阵列属性），但**会让现有 η 场景的数据变掉**，所以默认关闭。

`state` 分支是**零随机消耗**的：所有抽样都发生过，`steering_vec(state=...)` 只做算术。
唯一的例外是 steering-vector 加噪（`sv_noise_var`），它是**信源级**的流形扰动、不是阵列
属性，所以仍逐信源各抽一次、由 `_build_manifold` 显式算好再传进去。

抽样顺序也有讲究：`_draw_gamma()` / `_draw_mismatch_state()` 必须放在 signal 与 noise
**之后**。这样同一个 seed 下，"开 Γ 的 run"与"σ=0 的 run"共享**逐位相同**的信号与噪声，
两条曲线的差异只来自 Γ 本身。

### 17.3 代码在哪

| 位置 | 内容 |
|---|---|
| `src/system_model.py` `SystemModelParams` | 三个新参数 + 互耦占位注释 |
| `src/system_model.py` `@dataclass ArrayMismatchState` | `bias` / `dist_offset` / `gamma` |
| `src/system_model.py` `_draw_gamma()` | σ=0 时直接 `np.ones` 返回，**不消耗随机数** |
| `src/system_model.py` `_draw_mismatch_state()` | 位置 + Γ 一起抽（Step B） |
| `src/system_model.py` `_num_tag()` / `mismatch_suffix()` | 文件名后缀，两处文件名函数共用 |
| `src/system_model.py` `steering_vec(...)` | 签名加 `gamma=` / `state=` / `sv_noise=` |
| `src/system_model.py` `steering_vec_batch(...)` | 签名加 `gamma=`（MUSIC/MVDR 网格用） |
| `src/signal_creation.py` `samples_creation` | 按 `shared_array_mismatch` 二选一 |
| `src/signal_creation.py` `_build_manifold()` | 把 M 个导向矢量拼成 `(N, M)`，Γ 共用 |

`steering_vec` 的返回值在两条路径上都是

```
(nominal_steering + sv_noise) * gamma
```

即 Γ 乘在**整个**流形外面（也乘在加噪项上，这是任务书的选择；`sv_noise_var=0` 时无差别）。

**`nominal=True` 与 `gamma` 互斥**，同时给会抛 `ValueError`——nominal 的语义就是"无失配的
理想流形"，乘一个 Γ 进去语义自相矛盾。`steering_vec_batch` 同理：`nominal=False` 但
**不给** `gamma` 也抛错，因为"谁来抽 Γ"是不明确的，而偷偷抽会扰动全局随机流。

一个容易踩的维度坑：`steering_vec_batch` 返回的是 `(G, N)`（G 个角度、N 个阵元），
乘 Γ 只能写 `vectors * gamma[None, :]`；写成 `vec[:, None] * gamma[:, None]` 会广播成
`(G, N, N)` 直接炸。任务书 §3.1(d) 在这处写错了，以代码为准。

### 17.4 缓存与权重文件名：**条件**追加

数据集文件名（`src/data_handler.py` `set_dataset_filename`）与权重文件名
（`src/training.py` `get_simulation_filename`）都改成调同一个 `mismatch_suffix()`：

- 三个参数**全是默认值**（0 / 0 / False）→ 后缀为空，文件名与以前**一字不差**；
- 任意一个非默认 → 追加 `_sg=0p05_sphi=5p0_share=0`。

实测：

```
全默认   _NarrowBand_non-coherent_2000_M=2_N=8_T=100_SNR=10_eta=0.05_sv_noise_var0_bias=0_.h5
开 Γ    ... _bias=0_sg=0p1_sphi=10p0_share=1_.h5
权重      SubspaceNet_..._sv_noise=0_sg=0p1_sphi=10p0_share=1
```

**为什么是"条件"而不是"无条件"**：σ=0 的数据与改动前**逐位相同**（§17.6 有哈希为证），
所以沿用旧缓存、旧权重是安全的；无条件追加会让现有的 24 个权重文件全部失配，下次跑
spacing 要重训 4 × 45 min。

**为什么 `share` 也必须进名字**（哪怕两个 σ 都是 0）：零宽度的 `np.random.uniform(0, 0)`
**照样消耗随机数**（实测 `uniform(0,0,size=1)`、`uniform(0,0,size=8)` 都消耗，
只有 `np.ones` 不消耗）。现有代码在 η=bias=sv=0 时每信源仍烧 `1+N+N=17` 个随机数；
Step B 把这三处抽样挪到样本级，抽样**次数**变了 ⇒ 后续所有数值整体平移 ⇒ 数据不同。
只有 `_draw_gamma` 用 `np.ones` 提前返回，所以"σ=0 + Step A"才是真正的零消耗。

### 17.5 新场景与网格

`reproduce_array_mismatch.py` 的 `SCENARIOS` 新增两项，都跑 Step B：

| scenario | `sweep_param` | grid | `train_at` |
|---|---|---|---|
| `gain` | `gain_err_std` | 0.0 / 0.03 / 0.06 / 0.1 / 0.2 / 0.3 | 0.1 |
| `phase` | `phase_err_std_deg` | 0.0 / 2 / 4 / 10 / 20 / 40 | 10.0 |

网格点的选取对着 `ARRAY_MISMATCH_BANDS.md`（仓库根）的三档真实校准值：

- **C 档**（逐通道校准后）0.2–0.5 dB / 2–3° → σ_g ≈ 0.023–0.059、σ_φ ≈ 2–3°；
- **B 档**（有源阵、未逐通道校准）0.5 dB / 4° → σ_g ≈ 0.059；
- **A 档**（宽公差）5% / ±20°；
- 文献重度档：Guo σ_g = 0.1 / σ_φ = 15°，Fang σ_ρ = 0.2 / σ_φ = 40°。

所以 grid 是"0 → 校准后 → 未校准 → 宽公差 → 重度"一路排上去，而不是等距取点：
0.03/0.06 落在 C 档内、0.1/15° 对上 Guo、0.3 已经超过 Fang。`train_at` 取网格中段而非
端点，是沿用 spacing 场景的"逐点匹配"协议。

横轴标签不再写裸变量名，改由 `SWEEP_LABELS` 映射：

```
eta              -> array mismatch level (η)
sv_noise_var     -> steering-vector noise variance (σ²_sv)
gain_err_std     -> channel gain error std (σ_g, linear)
phase_err_std_deg-> channel phase error std (σ_φ, deg)
```

JSON 的 `config` 里同时记录 `sweep_param` 与 `shared_array_mismatch`，否则以后回看看不出
这张图是用哪条路径生成的。

### 17.6 怎么验证没改坏

**第一层：σ=0 的逐位一致（硬指标）。** 在动 `src/` **之前**用 `probe_sigma0_baseline.py capture`
把 5 个样本存下来，改完再 `verify` 用 `np.array_equal` 比。四组参数覆盖三条不同的随机消耗
路径（只关、全开、只 η、Broadband），四个哈希在两次改动后各复验一次都**逐位相同**：

```
all_off   2d16da3bd9767e4f...      all_on    0eac9890ae413167...
eta_only  09b647adcb8cc2b9...      broadband fa35800a1e63cb87...
```

**第二层：`tests/` 的 pytest 回归**（15 条，4 s 跑完）：

```
python -m pytest tests -q     ->  15 passed in 4.40s
```

覆盖：σ=0 零随机消耗且 Γ 全 1、生成器统计量与 `√3·σ` 硬边界、Γ 跨信源共享且与来向无关、
缓存/权重文件名的条件追加、`steering_vec_batch` 与逐角度一致、两种 `ValueError`、
Step B 的 `state` 路径零消耗、`samples_creation` 在 Step B 下跨信源共用同一组位置误差、
`shared_array_mismatch=False` 时仍逐调用各抽一套、Γ 乘在 `(nominal + sv_noise)` 外面。

一条测试写错过：σ_g=0 但 σ_φ=5° 时 `|Γ|` 是 1 只到 1e-16，用 `== 1.0` 会挂，必须
`np.allclose(..., atol=1e-15)`。

**第三层：`preflight_check.py` 加了两项。**

```
[PASS] 通道幅相误差 Γ：σ=0 时全 1，且不扰动随机流
       |Γ-1| max = 0.0e+00；_draw_gamma / nominal 均零消耗
[PASS] 通道幅相误差 Γ：标准差等于 σg，且同一 Γ 跨信源共享、与来向无关
       σg=0.1 σφ=5.0°: std|g|=0.1000 stdφ=5.000° |g-1|≤0.1732；跨信源 Γ 差 0.0e+00
```

⇒ `python preflight_check.py` 现在是 **PASS=26 FAIL=0 SKIP=1**（`--full` 再加一条训练冒烟，
约 1 分钟）。

一处容差踩坑：`mean φ` 的标准误是 `σ_φ/√n = 5/179 ≈ 0.03°`，所以它的容差必须是 0.2°
量级；一开始四个统计量共用 0.02，`mean φ = 0.052` 就被判成失败——那是正常涨落，不是 bug。

**第四层：端到端冒烟。** `all --scenario gain --smoke --device 0` 与
`--scenario phase --smoke` 都能跑通（建数据集 → 训练 → 评估 → JSON → 两张 PNG）。
spacing 场景的回归也核过：`--limit 12 --grid 0.025` 得
`SubNet+r-music=25.608° | +esprit=25.513° | +music=25.619° | r-music=3.933° | esprit=5.693° | music=8.859°`，
经典三列与 §16.16 记录的基线**逐位相同**，连跑两次结果一致。

> 冒烟只是流程验证，**数字没有意义**：3 epoch / 1620 个训练样本的网络当然打不过经典
> 基线（冒烟里 SubNet 反而更差）。要看精度必须按 §7 的命令跑全量。

### 17.7 实测：单点性能（本机 RTX 4060 Laptop）

按"本地只跑一个点，用来估代码性能"的要求，在 `gain_err_std=0.1`（Step B）上测：

| 项目 | 实测 | 外推到论文规模 |
|---|---|---|
| 数据生成 | **1.10 ms/样本**（8000 样本 8.82 s） | 45000 样本 ≈ **50 s** |
| 训练 | **0.58 s/epoch**（7200 训练样本，batch 512） | 45000 样本 ≈ 3.6 s/epoch，80 epoch ≈ **5 min/模型** |

训练那行要看清：`epochs=1` 测得 2.57 s/epoch、`epochs=4` 测得 0.58 s/epoch——差别是**首次
迭代的 kernel 预热**（cudnn autotune + 首块显存分配），只有把 epoch 数拉到 4 才摊掉。
这正好是 §16.13 那条教训的另一个版本：**单次计时不可信，必须摊掉预热**。

外推到服务器要打折：服务器上 `linalg.eigvals` 是 552 µs/矩阵，本机 34 µs（16×），而前向
的大头就是它；再叠上反向与 Adam，整步成本大约是**本机的 13–16 倍**。按 13× 算，
80 epoch × 3.6 s × 13 ≈ **1 h/模型**。逐点匹配协议下 4–6 个网格点各训一个模型，
就是 4–6 h —— 这才是服务器该干的活，本机只用来验证代码。

### 17.8 顺手拆掉的一颗地雷

`reproduce_array_mismatch.py` 里原来有个 `enable_nominal_steering_without_repo_edit()`，
用 `inspect.getsource` 字符串匹配判断"源码是否还缺 `uniform_bias` 赋值"，缺就 monkeypatch
一个只认 `(self, theta, f, array_form, nominal)` 的 `steering_vec`。

`src/system_model.py:176` 早就修成 `uniform_bias, mis_distance, mis_geometry_noise = 0, 0, 0`
了，但那个字符串匹配找的是 `"uniform_bias = 0"`（带等号），修好之后的写法里没有这个子串
⇒ **补丁一直会被装上**。加上本周新增的 `gamma` / `state` / `sv_noise` 三个参数后，包装器
把它们全吞掉，`shared_array_mismatch=True` 的数据生成直接炸：

```
TypeError: enable_nominal_steering_without_repo_edit.<locals>.patched()
           got an unexpected keyword argument 'state'
```

改法：这个函数现在**只做检查、不再打补丁**——真调用一次 `steering_vec(nominal=True)`，
抛 `UnboundLocalError` 就报一条明确的中文错误让人去改源码。留一个自带签名的影子实现比
不修更危险：它会在签名演进时静默错位。

### 17.9 还没做的

1. **`sv_noise_var` 与 Γ 的耦合实验**没做。加噪项现在在 Γ 的内侧（`(nominal+n)·g`），若
   改成外侧（`nominal·g + n`）语义是"噪声在通道之后注入"，两者在 `sv_noise_var=0` 时等价。
2. **互耦**只留了占位注释（`mc_coeff`），没实现。真要加，是与 Γ 并列的另一个 mutiplicative
   矩阵（带状 Toeplitz），落在 `samples_creation` 的同一处。
3. **`train_levels=single` 与 gain/phase 的组合**没验证过（默认用 `matched`）。
4. 全网格没跑（按约定本地不跑）。

### 17.10 相位规范：把不可辨识的线性斜坡去掉

**问题**。把失配写成 `y = Γ A s + n` 之后，Γ 是**过定**的：均匀线阵的导向矢量是
Vandermonde 的，对任意斜率 `δ` 有

```
diag{exp(-j·2π·(d/λ)·m·δ)} · a(θ) = a(θ'),    sin θ' = sin θ + δ          (18)
```

实测残差 `1.144e-15`（δ = 0.02 rad/阵元，θ = 30° 时折合 Δθ = 1.332°）。也就是说
"逐阵元一条线性相位斜坡"与"所有来向整体平移"产生**完全相同**的协方差：
`(Γ, θ)` 与 `(Γ·D(-δ), θ⊕δ)` 是同一份数据。这段相位从数据里无法辨识，任何估计器
（包括贝叶斯最优的）都只能挑一个代表元。不约束掉，它就会以"与算法无关的固定误差"
混进 RMSPE —— 实测（600 次抽样、30° 来向）：

| σ_φ | 折合 DoA 平移 rms | p90 |
|---|---|---|
| 4° | 0.218° | 0.336° |
| 10° | 0.544° | 0.842° |
| 20° | 1.088° | 1.712° |
| 40° | **2.180°** | 3.694° |

σ_φ = 40° 那一档的 RMSPE 里约 2.2° 是模型自带的地板，无论网络多好都压不掉。

**"照着文献把参考阵元相位锚成 0"为什么不够**。只令 `φ_0 = 0` 等于给 Γ 乘一个全局
相位 `exp(-jφ_0)`，那是标量，会被源信号吸收：协方差不变、斜坡照旧。必须真的把整条
直线投影掉。Fang 那篇之所以能这么锚，是因为它的阵是稀布的虚拟阵、且只用未校准的
M−4 个元素算误差；在 ULA 上这个锚定对协方差没有任何影响。

**做法**（`src/system_model.py:apply_phase_gauge`）：对每个相位向量做最小二乘直线
拟合，截距 + 斜率整条减掉，只留零均值、零斜率的残差。

```python
idx = np.arange(n, dtype=float)
centered = idx - idx.mean()
slope = (values @ centered) / (centered @ centered)
fitted = values.mean(axis=-1, keepdims=True) + slope[..., None] * centered
return values - fitted
```

`_draw_gamma_raw` 保持 Fang Eq.(63)(64) 原样（`ρ = 1 + √12 σ_ρ ε`、`φ = √12 σ_φ τ`），
`_draw_gamma` 在外面套一层规范。这样"生成式与文献逐字一致"和"参数化不过定"两件事
同时成立，也便于分别单测。

**代价与口径**。减掉一条直线会让残余相位的标准差从 `σ_φ` 降到
`sqrt((N-2)/N)·σ_φ`（N=8 时 **0.8657**）。这只影响"Γ 实际有多强"的直觉，不影响横轴
标签：横轴上的 σ_φ 仍然是文献里那个 σ_φ，**没有重标定**（重标定会让 `σ_φ=40°` 变成
46°，就不再是文献同一个量了）。文档与图注里按 0.8657 倍解读即可。

**另一个坑：不要"顺手再把 φ_0 锚成 0"**。那样会往每一行加一个随机常数（全局相位，
不可观测），存下来的 `angle(Γ)` 就多了一份噪声：实测 σ_φ=15° 时，原始 15.009° →
只去斜坡 12.993° → 再锚 φ₀ 17.317°，标准差从 0.8657σ **虚高到 1.1538σ**，均值也不再
为 0。任何基于 `angle(Γ)` 的统计检查都会读出假数，所以规范后保持零均值零斜率。

**缓存怎么处理**。文件名**没改**（`mismatch_suffix` 只拼 σ_g / σ_φ / share 三个开关，
不含规范版本）。这是有意为之：`σ_φ = 0` 时规范是**恒等变换**，gain 场景的历史数据集
与权重全部仍然有效；只有 `σ_φ > 0` 的点数据会变。代价是**必须人工删掉服务器上
phase 场景的旧数据与旧权重**（`data/datasets/array_mismatch_phase/`、
`data/weights/array_mismatch/phase_*`），否则新旧混在一条曲线上。脚本启动时会对
phase 场景打印一次提醒，结果 JSON 里也记了 `"phase_gauge": "ramp"` 便于事后分辨。

**验证**（`python -m pytest tests -q` → 22 passed；`python preflight_check.py` → PASS=26
FAIL=0 SKIP=1）：

- 规范后残余斜率 < 1e-9°、截距 < 1e-9°；
- `std φ/σ_φ ≈ sqrt((N-2)/N)`（容差 0.02）；
- 幅度逐位不变（`|Γ|` 与相位规范无关，实测最大差 2.2e-16，来自复增益重建的 1 ulp 舍入）；
- 同一个物理阵列加不同斜坡，规范后落回同一个 Γ（最大差 < 1e-12）；
- `σ_φ = 0` 时 `_draw_gamma` 与 `_draw_gamma_raw` **逐位相同**（gain 历史缓存有效的前提）。

**结论该下在哪**。规范之后，σ_φ 的"红线"回到文献量级：Swindlehurst 1992 的有限样本
门槛是 `σ_a² > 1/(N·SNR)`，T=100、SNR=10 dB 时即 RGEA 3.2% / PEA 1.8°，再往上才是
真正的失配效应；Fang 用的 σ_ρ=0.2、σ_φ=40° 是稀疏阵 + 3 源的极端档。本实验的结论区间
建议落在 **σ_g ≤ 0.1、σ_φ ≤ 20°**，grid 右端保留 0.3 / 40° 只作为"两边一起崩"的边界参考。

### 17.11 组合场景：幅度与相位同时错

**为什么加这个场景**。论文 Fig. 9 把失配拆成两个单独的场景（间距、导向矢量加噪），
§17 又按同一逻辑拆出增益、相位两张图。但实际阵列上这两类误差是**同时**存在的：
校准之后仍然会剩下一点幅度残差和一点相位残差。分开测只能回答"各自有多糟"，回答不了
"两个叠加是不是更糟"。这个场景补的就是这一格。

**设计：一条对角线，不是整个平面**。二维网格（σ_g × σ_φ 各 5–6 档 = 25–36 个点）
信息最全，但每点一个模型就是 25 个模型、4 小时以上，而且现有的
`plot_curve_figures` 只画一维曲线，还得另写热图。所以这里把两个旋钮按固定比例绑成
一条对角线，横轴取归一化严重度 `u ∈ [0, 1]`：

```
sigma_g  = 0.3  * u          (线性比值, 0.3 = 30%)
sigma_phi = 40.0 * u         (度)
```

比例不是拍脑袋：**两个端点正好是两个单独场景各自网格的失效端**（gain 到 0.3、
phase 到 40°）。这样"只增益 / 只相位 / 两者同时"三条曲线能落在同一个横轴上比较 ——
这才是加这个场景的意义。代价是横轴变成无量纲的 u，物理量得靠刻度标签读，
所以图上每个刻度都标了配对 `(σ_g, σ_φ)`。

网格（7 个点，`matched` 协议 = 7 个模型）：

| u | σ_g | σ_φ | 对应档位 |
|---|---|---|---|
| 0.00 | 0 | 0° | 完全校准（与 gain/phase 的 0 点是同一套参数）|
| 0.10 | 3% | 4° | B 档（未逐通道校准，0.5 dB / 4°）|
| 0.20 | 6% | 8° | B 档偏重 |
| 0.35 | 10.5% | 14° | A 档（宽公差）|
| 0.50 | 15% | 20° | A 档上限 |
| 0.75 | 22.5% | 30° | 重度（Guo 2022 量级）|
| 1.00 | 30% | 40° | 两边一起崩（Fang 2026 的重度档）|

**实现**。`sweep_param` 是**虚拟**的 `severity_u`（`SystemModelParams` 里没有这个
字段），场景字典里多一个 `pair_scale: (0.3, 40.0)`：

```python
def pair_for(scenario, value):          # 网格点 -> (gain_err_std, phase_err_std_deg)
    scale = SCENARIOS[scenario].get("pair_scale")
    if scale is None:
        return None                     # 非组合场景：横轴就是一个真实参数
    return (scale[0] * value, scale[1] * value)

def params_for(scenario, value):
    pair = pair_for(scenario, value)
    kwargs = {cfg["sweep_param"]: value} if pair is None else {
        "gain_err_std": pair[0], "phase_err_std_deg": pair[1]}
    ...
```

`params_for` 仍然是**唯一**的收口点（5 处调用一处没动），所以组合场景不需要在训练、
评估、`samples_model` 任何一处加分支。结果行里同时记 `severity_u`、
`gain_err_std`、`phase_err_std_deg` 三列 —— JSON 自描述，以后翻数据不必回去查
`pair_scale` 才能复原两个物理量。日志与图里的标签走 `level_label()`，会渲染成
`severity_u=0.35 (σ_g=10.5%, σ_φ=14.0°)`。

**缓存**。`gain_phase` 的 u=0 与 gain@0、phase@0 是**同一套失配参数**
（σ_g=0、σ_φ=0、share=1），数据逐位相同，`mismatch_suffix` 也给出同一个
`_sg=0p0_sphi=0p0_share=1`。但**脚本自己的 `.pt` 缓存名带场景名与虚拟轴名**
（`SubspaceNet_DataSet_gain_phase_severity_u=0p0_n45000.pt`），所以它**不会**自动
命中那两个场景已经生成好的文件，会重新生成一份（约 50 s + 10 s）。这是名字分层的
结果，不是 bug；真要省这 1 分钟，把那份文件复制改名即可，但没必要。

**出图**。只出组合场景自己的 6 线图（`fig9_gain_phase_deg.png` /
`fig9_gain_phase_ref.png`），横轴 u、刻度标配对、标题为
"combined gain + phase"。**没做**跨 JSON 的合并对比图（把三条曲线按 u 叠在一起）：
那需要另写一个读多份 JSON 的绘图函数，而单看这张图已经能回答"组合之后掉到哪"。
如果以后要做，把 gain 的 `σ_g/0.3`、phase 的 `σ_φ/40`、组合的 `u` 各自归一化即可，
三条 `SubNet+r-music` 曲线能直接叠。

**怎么读这张图**。看两条线的间距随 u 怎么变：若组合曲线与两个单误差曲线几乎重合，
说明误差在效果上**可加**（各自的损伤互不相干）；若组合明显更差，说明两者**互相放大**
（例如幅度误差压低了有效 SNR、相位误差又破坏了子空间正交性）。同时盯住
`SubNet+music` 那一条 —— 它在前两个场景里都表现为"与失配强度几乎无关的常数偏差"，
如果组合场景里仍然如此，那更能确认问题出在评估路径而不是失配建模。

**验证**。`python -m pytest tests -q` → **22 passed**（新增
`tests/test_scenarios.py` 五条：逐点的 u→(σ_g,σ_φ) 映射、原有四场景不受影响、
u=0 与 gain/phase 的零点是同一套参数、每个网格点的 `mismatch_suffix` 互不相同、
`level_label` 渲染出物理配对）；`python preflight_check.py` → **PASS=26 FAIL=0 SKIP=1**，
其中新增的"组合失配：幅度与相位误差同时进到数据里，且相位已去斜坡"用真实
`samples_creation()` 把 Γ 从流形里除出来，断言 `|Γ|-1` 与 `∠Γ` 都显著非零、且相位
仍然零均值零斜率（防止组合场景把 §17.10 修掉的那段不可辨认相位又放回来）。

**怎么跑**。服务器上（单卡约 1 小时）：

```bash
python reproduce_array_mismatch.py all --scenario gain_phase --device 1
```

想先 10 分钟看形状就用单一模型协议（`train_at` 默认 0.35，即 σ_g=10.5% / σ_φ=14°）：

```bash
python reproduce_array_mismatch.py all --scenario gain_phase --train_levels single --device 1
```

## 18. 残差臂：两条加法恒等跳连（`--arch res`）

> 任务书在 `docs/plan_residual_network_2026-11-15.md`（`docs/*` 被忽略，只在本地）。
> 本节记录：加什么、为什么这么加、怎么证明"只加了拓扑"，以及单一颗种子的实测。

### 18.1 加什么

基线的编码器与解码器其实是对称的（`conv1/2/3` 把 8×16×8 压到 128×13×5，`deconv2/3/4`
再放回去），但编码器的特征到不了解码器。补两条 strict ResNet 的加法恒等跳连：

```
x1 = AReLU(conv1(Rx_tau))        (B, 32, 15, 7)
x2 = AReLU(conv2(x1))            (B, 64, 14, 6)
x3 = AReLU(conv3(x2))            (B,128, 13, 5)
y2 = AReLU(deconv2(x3)) + x2     (B, 64, 14, 6)   <- 跳连 1
y1 = AReLU(deconv3(y2)) + x1     (B, 32, 15, 7)   <- 跳连 2
Rx = deconv4(DropOut(y1))        (B,  1, 16, 8)
```

两个接缝的通道与尺寸天然相等（`kernel_size=2`、stride 1，反卷积正好 +1），所以改动的
性质很干净：

- **零新增参数**：两臂都是 41761；
- **不改层形状**：12 个 `state_dict` 键同名同形，11-02 的旧权重可以 `strict=True` 直接
  加载进残差臂，`skip_scale=0` 时输出逐位相同；
- **不新增权重**：`skip_scale` 是类属性（默认 1.0），不进 `state_dict`。"拓扑"与"是否启用
  跳连"因此是两个独立开关，消融不需要重训。

### 18.2 代码在哪

| 文件 | 改动 |
|---|---|
| `src/models_residual.py` | 新增 `SubspaceNetResidual(SubspaceNet)`；只重写 `forward`，尾段（复数重建 + Gram + 对角加载 + 可微 Root-MUSIC）**逐字复制** |
| `src/models.py` | `ModelGenerator.set_model` 加 9 行 `elif startswith("SubspaceNetResidual")`，函数内懒加载 import，分支排在 `SubspaceNet` 之前 |
| `tests/test_residual_arch.py` | 新增 4 条 |
| `preflight_check.py` | 新增 1 条体检 |

尾段复制而不抽公共函数，是刻意的：`skip_scale=0` 的逐位等价测试要证明"两份独立实现给出
同一结果"。若两边共用尾段，测试退化成自证——尾段改坏时两边一起坏，测试反而测不出来。

分派必须用 `startswith("SubspaceNetResidual")` 且排在 `SubspaceNet` 之前，否则会被前缀
吃掉。类名保留 `SubspaceNet` 前缀是刚需：`src/data_handler.py:111` 与
`src/evaluation.py:104` 都靠这个前缀分流模型类型。

### 18.3 顺手修掉的种子问题（计划 §5.2 的前提不成立）

计划说"两臂同 seed 同初始化"，但 `train_one` 从不设种子：`set_unified_seed` 只在数据
生成路径上（`reproduce_array_mismatch.py:779` seed 42、`:810` seed 1234），缓存命中时
根本不执行。于是两臂的初始权重取决于进程启动时的 RNG 状态——A/B 实际是"两个随机种子"
的对比，会混进计划自己在 §5.2 量到的 21% 噪声。

现在 `train_one` 在建模型之前先 `set_unified_seed(INIT_SEED=1234)`：初始权重、dropout
掩码、DataLoader 的洗牌顺序一起锁死（`torch.manual_seed` 对 CPU 与 CUDA 生成器都生效，
实测 `cuda randn` 与 `cuda dropout mask` 逐位一致）。`init_seed` 写进结果 JSON 的
`config`。这只消掉"初始化"一项随机性：两臂损失面不同，训练轨迹从第一步就分叉，所以仍然
不是配对检验。

### 18.4 怎么证明"只加了拓扑"

四条测试加一条体检，核心是第 3、4 条：

1. 两臂参数量都是 **41761**；
2. 两臂 `state_dict` 键名/形状逐字相同，且 `skip_scale` 不在键里；
3. `skip_scale=0` 时，`Rz`、`doa_prediction`、`doa_all_predictions`、`roots` 与基线
   **逐位相等**（复数先 `view_as_real`，再用 `view(torch.int32)` 比较）；
4. 同一个逐位比较在 `skip_scale=1` 时必须**不相等**，否则说明跳连根本没接上；
5. 工厂分派：`set_model_type("SubspaceNetResidual")` 拿到残差类，`"SubspaceNet"` 仍拿到
   基线。

当前：`python -m pytest tests -q` → **26 passed**；`python preflight_check.py --full` →
**PASS=28 FAIL=0**（含一次 2 epoch 的真实训练冒烟）。

### 18.5 实测（80 epoch，种子 1234）

> 40 epoch、三种子的那一组另见 §18.8（种子 1234 已完成，2024/3407 待补）。

协议与 11-02 的 matched 跑法一致：45000 训练 / 5000 测试 / 80 epoch / batch 1024 /
单种子 1234，gain_phase 的 7 个网格点逐点各训一个模型。本机 RTX 4060 Laptop，单臂约
75 分钟。

| u | 配对 (σ_g, σ_φ) | base | res | 提升 | Root-MUSIC |
|---:|---|---:|---:|---:|---:|
| 0.0 | 0%, 0° | 0.3243 | 0.3502 | -8.0% | 0.1235 |
| 0.1 | 3%, 4° | 0.4412 | 0.4579 | -3.8% | 0.4226 |
| 0.2 | 6%, 8° | 0.5054 | 0.4703 | +6.9% | 0.7507 |
| 0.35 | 10.5%, 14° | 0.6358 | 0.6180 | +2.8% | 1.2067 |
| 0.5 | 15%, 20° | 0.9340 | 1.0903 | -16.7% | 1.6499 |
| 0.75 | 22.5%, 30° | 2.1106 | 2.2595 | -7.1% | 2.4470 |
| 1.0 | 30%, 40° | 4.8463 | 4.9910 | -3.0% | 4.7681 |
| **均值** | | **1.3997** | **1.4625** | **-4.5%** | **1.6241** |

`提升 = (base - res) / base`，正数表示残差臂更好；均值按网格点算术平均。经典算法
（Root-MUSIC 那一列）两次评估逐位相同，说明两条臂用的是同一份测试集。

三个算子的均值：

| 算子 | base | res | 相对 |
|---|---:|---:|---:|
| SubspaceNet + Root-MUSIC | 1.3997 | 1.4625 | -4.5% |
| SubspaceNet + ESPRIT | 2.9340 | 2.9328 | +0.0% |
| SubspaceNet + MUSIC | 3.9551 | 3.5975 | +9.0% |

**读法**。残差臂在 u=0.2 / 0.35 好 7% / 3%，在 u=0.5 差 17%，其余点差 3–8%，均值 -4.5%。
这个量级落在种子噪声里，能说的只有"**没有可分辨的收益，也没有灾难性退化**"。更敏感的
`+MUSIC` 分支反而好了 9%，同样没有多种子支撑，不能当成结论。

对照组：今天重训的 base 臂与 11-02 的旧结果（`array_mismatch_gain_phase_20261102_124143.json`）比：

| u | 11-02 | 今天 | 比值 |
|---:|---:|---:|---:|
| 0.0 | 0.6063 | 0.3243 | 0.53 |
| 0.1 | 0.5389 | 0.4412 | 0.82 |
| 0.2 | 0.5311 | 0.5054 | 0.95 |
| 0.35 | 0.7456 | 0.6358 | 0.85 |
| 0.5 | 0.8691 | 0.9340 | 1.07 |
| 0.75 | 1.6400 | 2.1106 | 1.29 |
| 1.0 | 4.4538 | 4.8463 | 1.09 |
| **均值** | **1.3407** | **1.3997** | **1.04** |

逐点 0.53–1.29 倍，均值 1.04 倍。计划 §5.2 记录的同条件三次训练是 0.4067 / 0.4923 /
0.3481（1.41 倍），今天的漂移在同一个量级——所以 base 臂没有坏；这也再次说明单种子 A/B
分辨不了 5% 的差异。

图与表（`tools/analysis/plot_residual_comparison.py` 生成，刻意与 fig9 图放在一起）：

```
data/simulations/figures/residual_ab_gain_phase_deg.png
data/simulations/figures/residual_ab_gain_phase_deg.md
```

### 18.6 怎么跑

```bash
python reproduce_array_mismatch.py all --scenario gain_phase --arch base --device 0 --eval_batch 512 --no_plot
python reproduce_array_mismatch.py all --scenario gain_phase --arch res  --device 0 --eval_batch 512 --no_plot
python tools/analysis/plot_residual_comparison.py \
    --base data/simulations/results/array_mismatch_gain_phase_20261115_143155.json \
    --res  data/simulations/results/array_mismatch_gain_phase_20261115_154904.json
```

多种子时再加 `--init_seed <N>`（默认 1234）和 `--epochs`，聚合用
`tools/analysis/plot_residual_seeds.py`，见 §18.8。

权重名带臂后缀与种子（`..._base_s1234.pt` / `..._res_s1234.pt`），两臂、各种子都不会
互相覆盖；`--smoke` 的权重再多一层 `_smoke`——`train_one` 对已存在的 ckpt 会直接跳过，
不加这层后缀，冒烟写出的 3 epoch 权重会被后面的全量训练当成"训练好了"复用。

### 18.7 还没做的

- **单种子**。要回答"残差到底有没有用"至少需要 3 个种子，并沿用同一 `init_seed` 设计，
  让不同种子之间的方差可比。40 epoch 的三种子实验已经起了头（种子 1234 完成，2024/3407
  留待手动跑），见 §18.8；现在这组 80 epoch 的数只能当"管线通了、没崩"的证据。
- 只跑了 `gain_phase`。`spacing` 与 `sv_noise_var` 没跑，残差臂在别的失配类型下未必同样
  中性。
- 计划决策 #8 写的"StepLR 30 epoch × 0.5"与代码不符：实际 `SCHED_STEP=80`、
  `SCHED_GAMMA=0.2`（`reproduce_array_mismatch.py:141-142`），80 epoch 内一次都不衰减。
  这次没改——改了就跟 11-02 不可比；以后要调，两臂必须同时调。
- `skip_scale` 只做类属性，没有 CLI。消融用测试里的 `skip_scale=0` 即可，不需要重训。

### 18.8 40 epoch 的三种子实验（1/3 完成）

用户判断 80 epoch 可能过拟合，所以另开一组 40 epoch、三颗种子（1234 / 2024 / 3407）、
两臂各 7 点的实验。先把证据摆出来：验证 loss 没有"训到后面持续回升"的形态——base 第 1 点
第 20/40/80 轮是 0.0140 / 0.0201 / 0.0073，res 第 1 点是 0.0085 / 0.0067 / 0.0122，都不
是"越训越差"。所以 40 epoch 是协议选择，不是纠错。

关于 best-val（早先这里写反了，2026-11-16 核对后更正）：`train_model` 在验证 loss 创新低
时存 `out_dir/<tag>`（无扩展名），并在函数末尾把 `best_model_wts` 载回 `model`
（`src/training.py:448-452`）；`train_one` 随后存的 `<tag>.pt` 因此与那个无扩展名文件
**逐字节相同**（`md5sum` 核对过），评估用的**就是** best-val 权重。要注意的是 u=1 这类
点的 best epoch 很早（base 40 epoch 那次是第 10 轮），所以"训 80 轮"对最难的点实际等于
用一个很浅的模型，这一点在解释 40/80 轮差异时不能忽略。

为了多种子，`train_one` 现在接受 `--init_seed`，权重名与 JSON 都带种子
（`..._base_s1234.pt`），不同种子不会互相覆盖——`train_one` 对已存在的 ckpt 是跳过而不是
覆盖，名字里不带种子会让第二次跑直接复用第一次的权重。

种子 1234、40 epoch 这一对（2026-11-15 21:34 完成，单臂约 52 分钟）：

| u | base | res | 提升 |
|---:|---:|---:|---:|
| 0.0 | 0.3185 | 0.4668 | -46.6% |
| 0.1 | 0.5308 | 0.4645 | +12.5% |
| 0.2 | 0.5528 | 0.5010 | +9.4% |
| 0.35 | 0.9031 | 0.7335 | +18.8% |
| 0.5 | 0.9102 | 1.1786 | -29.5% |
| 0.75 | 2.4053 | 2.2619 | +6.0% |
| 1.0 | 5.3588 | 5.2742 | +1.6% |
| **均值** | **1.5685** | **1.5544** | **+0.9%** |

u=0 与 u=0.5 两个点的大幅反向（-47% / -30%）说明单点差异仍以噪声为主；均值 +0.9% 与
80 epoch 的 -4.5% 也不能混着读——epoch 与种子同时变了。剩下两颗种子跑完后用：

```bash
for seed in 2024 3407; do for arch in base res; do
  python reproduce_array_mismatch.py all --scenario gain_phase --arch "$arch" \
      --init_seed "$seed" --epochs 40 --device 0 --eval_batch 512 --no_plot
done; done
python tools/analysis/plot_residual_seeds.py --epochs 40 --seeds 1234 2024 3407
```

第二条命令出 `data/simulations/figures/residual_seeds_gain_phase_deg.{png,md}`：左图是
两臂的均值曲线 ±1 sd（经典 Root-MUSIC 作灰参考），右图是逐点、逐种子的配对提升。三颗
种子齐了以后先看符号是否一致（每个点上几颗种子偏向同一侧），n=3 时这比 p 值诚实。
