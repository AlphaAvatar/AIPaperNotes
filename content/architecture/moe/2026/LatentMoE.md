# LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts

论文链接：https://arxiv.org/pdf/2601.18089

代码链接：

## 摘要

Mixture of Experts（MoE）架构已成为许多前沿开源及专有大语言模型的核心组成部分。尽管 MoE 已得到广泛应用，但从推理成本（以单位浮点运算和单位参数所能实现的准确率为衡量指标）的角度来看，现有的 MoE 架构距离最优水平究竟还有多远，目前尚不明确。本文基于经验与理论考量，从软硬件协同设计的视角重新审视了 MoE 的设计。我们分析了在不同部署场景下（涵盖高吞吐量的离线执行以及对延迟要求极高的在线推理）的关键性能瓶颈。基于这些洞察，我们提出了 **LatentMoE**——一种通过系统化设计探索而构建的新型模型架构，旨在实现单位计算量下的准确率最大化。我们在高达 95B 参数规模和超过 1T token 训练量级下进行了实证设计空间探索，并辅以理论分析；结果表明，在单位浮点运算（FLOP）和单位参数所对应的准确率方面，LatentMoE 始终优于标准的 MoE 架构。凭借其卓越的性能，LatentMoE 架构已被应用于 NVIDIA 的旗舰级模型 Nemotron-3 Super 和 Ultra 中，并成功扩展至更大规模的场景——包括更长的训练 token 序列和更大的模型参数量（详见 NVIDIA et al. (2025) 的研究报告）。

## 1.Introduction

<img
  src="https://i-blog.csdnimg.cn/direct/30713ed797ae41e9844ea67ee62ed1c9.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

基于 Transformer 架构的大语言模型是各类现代人工智能系统的基石，应用范围涵盖对话智能体、代码生成以及科学推理等多个领域。随着这些模型规模的不断扩大，其在实际部署中日益受到推理成本（包括计算和内存开销）的制约。因此，现代模型设计的核心目标之一，便是在固定的推理成本限制下，实现尽可能高的准确率。

“混合专家”（Mixture-of-Experts，简称 MoE）架构已成为实现这一目标的一种颇具前景的方法；它允许模型在增加参数规模的同时，保持每个 Token 所需的浮点运算次数（FLOPs）不变。尽管 MoE 在实践中取得了成功，但人们对其设计空间仍缺乏深入了解。现有的 MoE 架构大多基于宏观层面的稀疏性理念，且主要针对离线、以吞吐量为导向的场景进行了优化；而对于在线部署场景——其中往往存在严格的延迟、内存带宽及通信限制——则考虑得相对较少。

我们认为，**有效的混合专家模型（MoE）设计必须从两个互补的维度进行评估**：单位浮点运算（FLOP）的准确率和单位参数的准确率。其中，单位 FLOP 的准确率反映了计算效率；而单位参数的准确率则体现了内存占用、内存带宽需求、由路由机制引发的通信开销以及模型分片（sharding）带来的额外负担——在交互式、低延迟的推理场景中，这些因素往往正是制约性能的主要瓶颈。若忽视这些因素，所设计的架构虽然在总计算量上看似高效，但在实际部署中却可能面临严重的效率低下问题。

在本研究中，我们从软硬件协同设计的视角重新审视了混合专家模型（MoE）的架构设计。通过对现有 MoE 系统在“吞吐量-延迟”帕累托前沿（Pareto frontier）上的系统性分析，我们确定了若干关键的结构性瓶颈，这些瓶颈源于专家参数化方式、由路由机制引发的“全对全”（all-to-all）通信，以及内存访问模式。结合详尽的精度评估与理论分析，本研究揭示了当前主流 MoE 设计中存在的结构性低效问题——这些问题限制了在单位推理成本下所能达到的模型精度。

基于这些见解，我们提出了 **LatentMoE**——一种全新的“专家混合”（Mixture-of-Experts, MoE）架构。该架构经过专门优化，旨在同时提升“单位浮点运算量（FLOP）下的准确率”和“单位参数量下的准确率”。LatentMoE 通过在专家处理之前将输入激活值映射到一个共享的低维潜在空间（Latent Space），实现了专家路由与计算过程同模型隐藏维度（Hidden Dimension）的解耦（见图 1）。这一潜在维度可作为直接调节计算成本、通信量以及专家参数规模的“控制旋钮”。在保持总浮点运算量（FLOP）和总参数量不变的前提下，将输入激活值映射至更低维的潜在空间，能够在维持推理成本不变的同时，按比例增加专家数量以及路由过程中的 Top-k 选择数。

理论与实证研究均表明，同时增加专家数量与组合稀疏性的多样性，能够提升模型的有效表达能力，从而实现更高的准确率。至关重要的是，这种性能提升无需增加内存带宽需求或通信开销，使得 LatentMoE 非常适合对延迟敏感以及侧重吞吐量的部署场景。我们通过预训练实验验证了 LatentMoE 的理念，实验规模涵盖高达 95B 参数和超过 1T token 的数据量。在所有评估场景下，LatentMoE 的表现均优于标准的 MoE 架构：在推理成本相同的情况下，它能实现更高的准确率；而在准确率相同的情况下，则能显著降低推理成本。凭借其卓越的性能，LatentMoE 架构已被应用于旗舰级模型 Nemotron-3 Super 和 Ultra 中，并成功扩展至更大规模的场景，包括支持更长的 token 序列以及更大的模型参数量。

## 2.LatentMoE Core Design Principles

在深入探讨 LatentMoE 的具体细节之前，我们先从系统层面审视一下：若要部署既准确又具成本效益的 MoE 模型，需要具备哪些条件。

在本节中，我们以 Qwen3-235B-A22B 模型为例进行说明，该模型包含 $N = 128$ 个专家，每个 Token 激活 $K = 8$ 个专家；其隐藏层维度 $d = 4096$，中间前馈层维度 $m = 1536$。具体而言，我们考虑将其部署在通过高带宽 NVLink 网络互连的 NVIDIA GB200 GPU 集群上；该网络可为每个 GPU 提供约 1800 GB/s 的双向带宽（即单向带宽 $BW_{NVL} = 900$ GB/s）。为确保专家间的通信保持在同一个 NVLink 域内，我们采用“专家并行”（Expert Parallelism, EP）策略，将专家分布在 64 个 GPU 上。注意力层则在同一组 GPU 上通过“数据并行”（Data Parallelism）方式执行。每个 GB200 GPU 的峰值 FP4 Tensor Core 算力 $F = 10$ PFLOPs，HBM 内存带宽 $BW_{HBM} = 8$ TB/s。

### 2.1 Memory Bandwidth Bottleneck

<img
  src="https://i-blog.csdnimg.cn/direct/1223bbe1d551428c9b3e4c1861f01e50.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

**在通常采用小批次（small batch size）的高度交互式（即低延迟）场景中，MoE 计算的瓶颈主要在于内存带宽**。图 2 展示了性能与算术强度（arithmetic intensity）之间关系的概括性“屋顶线”（roof-line）分析。

对于 GB200 系统，只有当计算的算术强度（即每字节对应的浮点运算次数，FLOPs）超过以下数值时，该计算才会变为“计算受限”（compute-bound）状态：

```math
\frac{F}{BW_{HBM}}=\frac{10\times 10^{15}}{8\times 10^{12}}=1250~FLOPs/byte.
```

设 $t_{\text{total}}$ 为在 MoE 路由（routing）之前，分布在各 EP（专家并行）GPU 上的 Token 总数。假设 Token 在各个专家（expert）之间均匀分布，则分配给单个专家的 Token 数量为：$t_{\text{exp}} := \frac{t_{\text{total}} \cdot K}{N}$。以 Qwen3-235B-A22B 为例，其中 $N = 128$，EP = 64，每个 GPU 承载 $N/\text{EP} = 2$ 个专家；因此，在每个 MoE 层中，每个 GPU 大约处理 $2 \cdot t_{\text{exp}}$ 个专家 Token。

在 FP4 精度下，单个专家的计算开销为 $C_{\text{exp}} = 2 \cdot t_{\text{exp}} \cdot d \cdot m$；相应的内存流量（涵盖权重、输入及中间激活值）则为 $M_{\text{exp}} = d \cdot m + t_{\text{exp}} \cdot (d + m)$。由于在我们的示例中，每个 GPU 负责处理两个专家，因此算术强度 $I$ 可通过总计算量与总内存流量之比得出：

```math
I=\frac{2\cdot C_{exp}}{2\cdot M_{exp}}=\frac{2\cdot t_{exp}\cdot d\cdot m}{d\cdot m+t_{exp}\cdot (d+m)}.
```

若要处于计算密集型区间，需满足 $I \ge 1250$。代入 Qwen3-235B-A22B 的参数，可得出以下条件：

```math
\frac{2\cdot t_{exp}\cdot d\cdot m}{d\cdot m+ t_{exp}\cdot (d+m)}\ge 1250⇒ t_{exp}\ge 1418
```

在典型的对延迟敏感的部署场景中，有效批次大小（batch size）较小，导致 $t_{\text{exp}}$ 处于数百个 token 的量级——远低于 1418 这一阈值。因此，MoE 专家模型在“屋顶线”（roofline）曲线（图 2）的“内存受限”（memory-bound）区域内运行；在此区域，性能瓶颈在于权重加载，而非计算能力。

> **Design Principle I**
> 在低延迟服务场景中，MoE 推理的开销通常主要源于加载模型权重所需的内存带宽。因此，对于交互性要求极高的应用而言，最大限度地提升“单位参数的准确率”至关重要。

### 2.2 Communication Bottleneck

**在以吞吐量为导向的场景中，一旦“专家”（expert）单元达到计算瓶颈，在分布式环境下，通信便会成为影响端到端执行时间的重要因素**。专家并行（expert parallelism）机制要求在不同设备间进行“全对全”（all-to-all）的 Token 路由，这会带来额外的开销，进而可能主导端到端的执行时间。回想一下我们之前的配置示例：每个 GPU 上部署了两个“专家”单元。若用 $t_{\text{exp}}$ 表示每个“专家”单元所处理的 Token 数量，那么在每个 MoE 层中，每个 GPU 上的所有“专家”单元总共会处理 $2t_{\text{exp}}$ 个 Token。

假设 Token 呈均匀分布，则每个 MoE 层中，每个 GPU 的全对全（all-to-all）通信量为：

```math
M_{comm}=2.5\cdot\left(\frac{N}{EP}\cdot t_{exp}\cdot d\right)=5\cdot t_{exp}\cdot d.
```

此处，系数 2.5 涵盖了混合精度通信流量（FP4 分发占用 0.5 字节，BF16 聚合占用 2 字节）。在计算方面，两个本地专家（local experts）的总浮点运算次数（FLOP count）为：

```math
C_{comp}=2\cdot\left(\frac{N}{EP}\cdot t_{exp}\cdot d\cdot m\right)=4\cdot t_{exp}\cdot d\cdot m.
```

相应的计算时间为：$t_{\text{comp}} = \frac{C_{\text{comp}}}{F} = \frac{4 \cdot t_{\text{exp}} \cdot d \cdot m}{F}$。同理，全对全（all-to-all）通信时间为：$t_{\text{comm}} = \frac{M_{\text{comm}}}{BW_{\text{NVL}}} = \frac{5 \cdot t_{\text{exp}} \cdot d}{BW_{\text{NVL}}}$，其中 $BW_{\text{NVL}} = 900 \text{ GB/s}$ 为有效的单向 NVLink 带宽。因此，通信时间与计算时间的比值为：

```math
\frac{t_{comm}}{t_{comp}}=\frac{5\cdot t_{exp}\cdot d/BW_{NVL}}{4\cdot t_{exp}\cdot d\cdot m/F}=\frac{5\cdot F}{5\cdot m\cdot BW_{NVL}}.
```

代入 GB200 NVL72 和 Qwen3-235B-A22B 的相关参数，可得出约为 9 的比值。这表明在以吞吐量为导向的场景下，MoE 层中的通信开销主要由“全对全”（all-to-all）通信所主导。

> **Design Principle II**
> 在以吞吐量为导向的 MoE 部署中，若要提升性能，就需要尽可能减小“全对全”（all-to-all）操作的数据量。该数据量与以下因素成正比：
> ```math
> M_{comm}∝\frac{N}{EP}\cdot t_{exp}\cdot d=\frac{t_{totlal}\cdot K\cdot d}{EP}.
> ```
> 因此，通过减小路由后的隐藏维度 $d$ 或活跃专家数量 $K$，可以降低通信开销。需要注意的是，调整中间维度 $m$ 并不会改变 Token 的大小，因此无法带来直接的改善。

### 2.3 Model Quality

在优化推理速度之外，保持模型质量至关重要。为此，我们借鉴了关于神经网络表达能力和组合稀疏性的理论见解。**关于 Barron 函数的经典研究结果表明，一个包含 $u$ 个非线性单元的单隐层网络，其均方误差可达到 $\mathcal{O}(1/u)$，且该误差与输入维度 $d$ 无关**。在混合专家（MoE）层中，每个 token 所对应的有效非线性资源量，与所选专家总宽度成正比：

```math
U_{eff}∝ K\cdot m.
```

这意味着减少活跃专家数 $K$ 或中间维度 $m$ 会直接削弱有效容量 ($U_{\text{eff}}$)，从而带来模型质量下降的风险。

> **Design Principle III**
> 要维持模型质量，就必须保持有效的非线性预算 $K \cdot m$ 不变。因此，为了在不牺牲模型质量的前提下缓解内存和通信瓶颈，我们应保持活跃专家数量及中间维度不变。

**每一项推理任务都具有一个固有的特征秩 $r_{\text{eff}}$，它对应于保留任务相关信息所需的最小自由度**。若将隐藏维度 $d$ 降至该阈值以下，必然会造成相关信息的丢失，进而导致准确率下降。因此，$r_{\text{eff}}$ 可视为 $d$ 的一个依赖于具体任务的下界。

> **Design Principle IV**
> 存在一个与任务相关的特征秩 $r_{\text{eff}}$，它为 $d$ 的缩减设定了下限。若将 $d$ 缩减至该下限以下，会导致模型质量急剧崩塌。

此外，MoE 架构得益于组合稀疏性，每个 Token 都有 $\binom{N}{K}$ 种可能的专家组合方式。增加专家总数 $N$ 可扩大这种专业化空间。进一步地，若将 $N$ 和 $K$ 同时扩大 $\alpha$ 倍，专家组合的多样性便会呈指数级增长：

```math
\binom{\alpha N}{\alpha K} \geq \left(\binom{N}{K}\right)^{\alpha}.
```

> **Design Principle V**
> 同时增加专家数量 $N$ 和每个 Token 对应的 Top-k 数量 $K$，能够通过指数级扩大专家组合空间来提升模型质量。

**Putting it all together**。设计原则 I 和 II 指出，要提升推理速度，必须降低内存带宽开销和通信开销。内存带宽开销与 $d$ 和 $m$ 相关，而通信开销则与 $K$ 和 $d$ 相关。然而，原则 III 提醒我们不应随意缩减 $K$ 或 $m$，因为这样做很可能会导致模型质量下降。因此，$d$ 便成了最适合缩减的维度；通过调整它，我们能够在不显著损失准确率的前提下，提升面向吞吐量和面向延迟这两种场景下的性能。原则 IV 进一步为 $d$ 设定了一个下界（即 $r_{\text{eff}}$），以防止模型质量崩塌。此外，原则 V 指出，增加 $N$ 和 $K$ 有助于提升模型质量。由于内存带宽开销和通信开销均与 $K$ 呈线性关系，我们可以将 $K$ 扩大为原来的 $\alpha$ 倍，同时将 $d$ 缩小为原来的 $1/\alpha$（前提是满足 $d/\alpha \ge r_{\text{eff}}$）。我们提出一个假设——并将在后续章节中通过实验进行验证——即这种变换（如图 1b 所示）在保持内存带宽开销和通信开销不变的同时，能够增强网络的表达能力和组合稀疏性，从而在单位浮点运算量（FLOP）和单位参数量下实现更高的准确率。

## 3.LatentMoE Architecture

遵循第 2 节中概述的设计原则，我们提出了 LatentMoE——一种专为高效扩展而设计的新型混合专家（MoE）架构。LatentMoE 首先利用一个可学习的降维投影矩阵 $W_{\downarrow} \in \mathbb{R}^{\ell \times d}$，将每个输入 token $x \in \mathbb{R}^d$ 映射到一个低维潜在空间 $\mathbb{R}^{\ell}$ 中。随后，所得的压缩表示会被分发（路由）至选定的专家模块。每个专家 $E_i(\cdot; \ell)$ 均完全在潜在空间内进行运算，其参数包括权重矩阵 $W^{(i)}_{\text{FC1}}, W^{(i)}_{\text{gate}} \in \mathbb{R}^{m \times \ell}$ 以及 $W^{(i)}_{\text{FC2}} \in \mathbb{R}^{\ell \times m}$。在专家计算完成后，各输出结果会被聚合，并通过一个可学习的升维投影矩阵 $W_{\uparrow} \in \mathbb{R}^{d \times \ell}$ 映射回原始输入维度。

由于我们仅将输入维度 $d$ 压缩至 $\ell$，同时保持中间维度 $m$ 不变，因此有效的非线性预算 $U_{\text{eff}}$ 保持不变。尽管根据设计原则 III，理论上这应能维持模型精度，**但在实际应用中，规模较大的模型往往更容易训练，且对超参数的变化也更具鲁棒性**。为了避免针对压缩后的模型进行大量的超参数调优，我们利用设计原则 V，将专家总数 $N$ 扩大为原来的 $\alpha = d/\ell$ 倍，从而扩展了组合专业化空间。至关重要的是，由于内存带宽开销（在面向延迟的场景中）和通信开销（在面向吞吐量的场景中）均与 $N$ 无关，这种扩展方式符合设计原则 I 和 II，且不会引入额外的推理开销。此后，我们将这种架构修改称为 $\ell\text{-MoE}_{\text{eff}}$，其正式定义如下：

```math
\ell\text{-MoE}_{\text{eff}}(x):=W_{\uparrow}\cdot\left(\sum_{i\in\mathcal T_{K,N'}}p'_iE_i(W_{\downarrow}\cdot x;\ell)\right)+\sum^{N'+S}_{j=N'+1}E_j(x;d).\tag{1}
```

其中，$N' = \alpha \cdot N$ 表示扩展后的路由专家集合。路由专家 $E_i(\cdot; \ell)$ 在隐空间（latent space）内发挥作用，而共享专家 $E_j(\cdot; d)$ 则在原始输入空间内运作。路由权重 $p' = \text{Softmax}(W'_r \cdot x)$ 是基于原始 token $x \in \mathbb{R}^d$，利用可学习的权重矩阵 $W'_r \in \mathbb{R}^{N' \times d}$ 计算得出的；$\mathcal{T}_{K, N'}$ 则表示根据路由得分选出的前 $K$ 个专家（在总共 $N'$ 个专家中）的索引。**为简化起见，路由专家之外的所有操作——包括 MoE 路由机制和共享专家——均保持在原始隐藏维度 $d$ 下运行，因为它们并非导致所识别出的内存和通信瓶颈的主要因素**。

在执行降维投影 $W_\downarrow$ 之后，Token 的分发与聚合操作在潜在空间 $\mathbb{R}^\ell$ 中进行。与标准的混合专家模型（MoE）相比，这种方式将通信量降低了 $\alpha$ 倍。同样地，由于专家权重位于潜在空间（即 $\mathbb{R}^{m \times \ell}$ 和 $\mathbb{R}^{\ell \times m}$），加载权重所需的内存带宽开销也相应降低了 $\alpha$ 倍。

设计原则 V 进一步指出，将 $N$ 和 $K$ 同时扩大 $\alpha$ 倍，可使专家多样性呈指数级增长，进而提升模型质量。遵循这一原则，LatentMoE 的默认配置（即 $\ell\text{-MoE}_{\text{acc}}$）定义如下：

```math
\ell\text{-MoE}_{acc}(x):=W_{\uparrow}\cdot\left(\sum_{i\in\mathcal T_{K',N'}}p'_iE_i(W_{\downarrow}\cdot x;\ell)\right)+\sum^{N'+S}_{j=N'+1}E_j(x;d).\tag{2}
```

其中 $K' = \alpha \cdot K$。该表述与 $\ell\text{-MoE}_{\text{eff}}$ 的唯一区别在于活跃专家的数量，它采用了 Top-$K'$ 选择函数 $\mathcal{T}_{K', N'}$。

由于 $K$ 扩大了 $\alpha = d/\ell$ 倍，与标准 MoE 相比，该变体在保持通信成本和内存带宽需求不变的同时，提升了每个 token 所对应的专家多样性和非线性程度。这使得模型在推理成本相同的情况下，能够获得更高的准确率，从而将模型的帕累托前沿（Pareto frontier）推向了新的高度。表 1 总结了两种配置（$\ell\text{-MoE}_{\text{eff}}$ 和 $\ell\text{-MoE}_{\text{acc}}$）的成本与收益。为确保完整性，我们在第 4 节中对这两种配置进行了评估。

## 4.Evaluation
