# MemT-1.0: Towards Memory-Native Evolution

论文链接：https://arxiv.org/pdf/2610.26825

代码链接：https://github.com/MemTensor/MemT-1.0

## 摘要

原生记忆（Memory-native）演进旨在将记忆构建为基础模型的一种内在能力，使其能够持续积累并利用信息。为此，我们提出了 **MemT-1.0**——一种全新的记忆基础模型架构，将记忆整合为模型计算过程的有机组成部分。MemT-1.0 基于 Metis 架构，在每一轮交互中采用 Gated DeltaNet-2，并结合了稳定的 Token 级记忆更新机制。此外，我们引入了“混合存储”（Mixture-of-Storage）机制，以扩展原生记忆的容量。在精心准备骨干模型的基础上，我们构建了一个包含“持续预训练”和“后训练”两个阶段的训练流程，并依托 34B Token 的训练数据以及高效的训练与推理基础设施完成了模型训练。我们发布了 MemT-1.0 系列模型（包括 **MemT-1.0-Nano**、**MemT-1.0-Flash** 和 **MemT-1.0-Pro**），并对其记忆能力及通用能力进行了全面评估。结果显示，该系列模型在平均表现上优于基于参数化记忆的基线模型，且与检索增强（RAG）类方法相比也极具竞争力，同时在很大程度上保留了原有的通用能力。在处理 128K Token 长度的历史上下文时，与全上下文 KV 缓存（Full-context KV cache）方案相比，MemT-1.0-Nano 的端到端推理速度提升了约 1.86 倍，持久化存储需求则降低了 66 倍。通过将检索到的过程性经验内化，MemT-1.0 提升了智能体（Agent）任务的成功率，为实现“原生记忆”演进迈出了切实的一步。

## 1.Introduction

<img
  src="https://i-blog.csdnimg.cn/direct/72bb70a13c4f483590ac5a72407b76a4.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

<img
  src="https://i-blog.csdnimg.cn/direct/b0a73609cfcb4743bb316c3fd70e04a3.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

基础模型的快速演进，正在不断拓展单一模型所能原生习得与执行的能力边界。诸如推理和多模态等多种能力，正逐渐从外部系统被内化至模型自身之中。记忆则是另一项基础能力，它使模型能够在长期的交互过程中积累经验并进行自我调整。我们此前的研究成果 Metis 率先提出了“记忆型基础模型”（memory foundation models）的概念，将记忆内化为基础模型的一项原生能力。这一路径超越了对外部上下文的依赖，使模型能够持续积累信息与经验，标志着迈向“原生记忆”演进的重要一步。

为了提升记忆能力，我们推出了 **MemT-1.0**。该架构在保留“动态局部记忆”与“可训练超记忆”结构的基础上，较 Metis 进行了重大升级；它以一种基于 Gated DeltaNet-2 (GDN-2) 的稳定 **Token 级更新机制**取代了原有的 **Token 选择**方式。此外，为进一步扩展原生记忆能力，我们引入了“混合存储”（Mixture-of-Storage, MoS）机制。我们此次发布了一系列模型，包括：拥有 36B 参数（3B 激活参数，10M 动态记忆单元）的 **MemT-1.0-Nano**、拥有 288B 参数（17B 激活参数，336M 动态记忆单元）的 **MemT-1.0-Flash**，以及拥有 554B 参数（59B 激活参数，13M 动态记忆单元）的 **MemT-1.0-Pro**。

在精心构建基础架构之后，我们为 MemT-1.0 设计了一套两阶段训练流程。第一阶段通过**持续预训练**（CPT），使模型具备基于“原生记忆”（native memory）的语言建模能力；**后训练**阶段则进一步让模型适配下游的记忆相关任务，同时保留其通用能力。为支持这一训练流程，我们构建了一个包含 34B token 的大规模数据集。在 11 项记忆基准测试中，我们的模型平均表现优于基于参数化记忆的基线模型；在推理阶段，无需访问原始上下文即可有效利用历史信息。此外，即便在存在噪声的环境下，模型也能在很大程度上保持其通用能力。评估结果显示，随着历史信息长度的增加，与使用完整上下文的方法相比，我们的模型在端到端推理延迟和存储开销方面的优势愈发显著。

为支持训练与部署，我们开发了一种分布式基础设施，**能够在各独立轨迹之间保持记忆隔离**。我们围绕独立的记忆存储与使用流程来构建有状态推理机制，其中模型参数由各轨迹共享，而记忆状态则针对特定轨迹进行维护。在记忆配置固定的情况下，随着交互次数的累积，持久化状态的大小保持不变。此外，我们还探讨了 MemT-1.0 的扩展特性。**与通用基础模型不同，记忆基础模型将“记忆容量”引入为关键的扩展维度**；因此，我们针对记忆容量和训练数据规模开展了扩展性研究。这些研究发现为构建更强大的记忆基础模型提供了宝贵的指导。

我们进一步将 MemT-1.0 应用于“**基于经验引导的编程智能体**”中；在此框架下，检索到的程序性经验被内化至原生记忆，进而指导智能体后续的行动。在 SWE-bench Verified 和 SWE-bench Multilingual 基准测试中，与不具备经验的智能体相比，我们的方法不仅提升了平均任务成功率及多次运行的一致性，还达到了与使用显式文本经验相当的性能水平。这些研究发现将原生记忆的作用从单纯的信息回溯扩展到了多步执行过程中的程序性指导。

我们的主要贡献总结如下：
- 我们推出了 MemT-1.0，这是一种记忆基础模型架构，具备改进的记忆存储与利用机制，并结合了 MoS 技术，以实现可扩展的记忆容量。
- 在精心准备基础模型（backbone）的基础上，我们设计了一套包含持续预训练（CPT）和后续训练阶段的两阶段训练流程，并构建了相应的配套基础设施。我们整理了一个包含 34B token 的训练语料库，并在记忆能力和通用能力基准测试中对 MemT-1.0 进行了系统评估。结果表明，MemT-1.0 在实现卓越记忆性能的同时，也较好地保留了其通用能力。
- 我们探讨了 MemT-1.0 中记忆能力的扩展特性。此外，我们将 MemT-1.0 应用于实际的智能体编程任务中，以展示其有效性，及其在实现“原生记忆”演进方面的潜力。我们还讨论了该系统当前的局限性，以及未来值得探索的发展方向。

## 2.Model Architecture

### 2.1 Overview

<img
  src="https://i-blog.csdnimg.cn/direct/4e1bd169ac704e25ba25bf2ca50fdc2f.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

MemT-1.0 是在具有离散步骤 $t ∈ \{1, 2, · · · , T\}$ 的多步骤场景下构建的，如图 4 所示。在步骤 $t$，令 $\theta_t$ 表示当前模型参数。给定输入 $X_t$，自回归生成过程可以表示为

```math
y_{t,k}\sim P(\cdot|X_t,Y_{t,\lt k};\theta_t),
```

其中 $Y_{t,<k}$ 表示在 $y_{t,k}$ 之前生成的 token。同时，有状态模型参数通过以下方式更新：

```math
\theta_{t+1}\sim P(\cdot|X_t,Y_t;\theta_t),
```

其中 $Y_t$ 表示在第 $t$ 步生成的所有 token。MemT-1.0 基于通用的因果语言模型构建。我们将输入序列记作 $S_{t,k} = X_t || Y_{t,<k} = (x_{t,1}, \dots, y_{t,1}, \dots, y_{t,k-1})$，其长度为 $L_{t,k}$。首先，通过嵌入层（embedding layer）将输入映射为初始隐藏状态 $\textbf H^{(0)}_{t,k} \in \mathbb{R}^{L_{t,k} \times d}$，其中 $d$ 为隐藏状态的维度。随后，该序列由 $L$ 个堆叠的 Transformer 模块依次处理，具体过程如下：

```math
\textbf H^{(l)}_{t,k}=TransformerBlock\left(\textbf H^{(l-1)}_{t,k}\right),\quad for~l=1,2,...,L.
```

之后，将最后一个隐藏状态 $\textbf H^{(L)}_{t,k}$ 归一化，并通过语言建模头 $\textbf W_{LM} ∈ \mathbb R^{d×|\mathcal V|}$ 投影到词汇空间，然后应用 softmax 函数来获得概率分布。

```math
P(\cdot|X_t,Y_{t,<k};\theta_t)=Softmax\left(Norm\left(\textbf h^{(L)}_{t,k}\right)\textbf W_{LM}\right),
```

其中 $|\mathcal V|$ 为词表大小，$\textbf h^{(L)}_{t,k}$ 为 $\textbf H^{(L)}_{t,k}$ 的最后一个位置。

MemT-1.0 为每个选定的标准 Transformer 模块添加一个原生记忆模块，该模块负责维护先前信息的记忆。对于第 $l$ 个 Transformer 模块，我们将注意力输出的计算表示为

```math
\textbf A^{(l)}_{ori,t,k}=Attention\left(\tilde{\textbf H}^{(l)}_{t,k}\right),\quad\tilde{\textbf H}^{(l)}_{t,k}=\text{Pre-Attention}\left(\textbf H^{(l-1)}_{t,k}\right)
```

其中 $Attention(·)$ 表示骨干注意力，$\tilde{\textbf H}^{(l)}$ 表示经过 Pre-Attention 操作（例如预归一化）后的隐藏状态。MemT-1.0 引入了一种并行记忆注意力机制，利用先前步骤中积累的参数记忆来控制目标层。

```math
\textbf A^{(l)}_{t,k}=\textbf A^{(l)}_{ori,t,k}+\textbf A^{(l)}_{mem,t,k},\quad\textbf A^{(l)}_{mem,t,k}=MemoryAttention\left(\tilde{\textbf H}^{(l)}_{t,k};\cdot\right),
```

其中 $\textbf A^{(l)}_{mem,t,k}$ 表示记忆注意力的输出。之后，组合注意力输出 $\textbf A^{(l)}_{t,k}$ 将用于后续计算。

```math
\textbf H^{(l)}_{t,k}=\text{Post-Attention}\left(\textbf A^{(l)}_{t,k},\textbf H^{(l-1)}_{t,k}\right).
```

针对不同的主干模型，我们保留其原有的 Pre-Attention(·)、Attention(·) 和 Post-Attention(·) 模块，以维持主干模型自身的能力；同时，通过 MemoryAttention(·) 机制为各类主干模型引入记忆功能。具体而言，MemT-1.0-Nano 采用官方发布的 Qwen3.6-35B-A3B 作为主干模型；MemT-1.0-Flash 采用经过进一步后训练的 DeepSeek-V4-Flash（见第 3.1 节）作为主干模型；此外，MemT-1.0-Pro 则采用 NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 作为主干模型。

### 2.2 Native Memory Block

#### 2.2.1 Native Memory State

继我们之前的工作 Metis 之后，MemT-1.0 中的一个原生记忆块由局部记忆块和超记忆块组成。前者用于存储在线信息，而后者则通过训练，以数据驱动的方式赋予通用基础模型记忆能力。

**Local Memory Block**。在 MemT-1.0 中，第 $t$ 步、第 $l$ 层的动态记忆状态可表示为 $\textbf M^{(l)}_t \in \mathbb{R}^{H_{kv} \times d_k \times d_v}$，其中 $d_k$ 和 $d_v$ 分别代表内存键（key）和值（value）的维度，$H_{kv}$ 则表示记忆通道的数量。与 Metis 相比，我们移除了查询-键（query-key）归一化向量，并将记忆状态扩展为多个通道。在新的轨迹开始时，我们将 $\textbf M^{(l)}_t$ 初始化为 0。

**Hyper Memory Block**。在超记忆模块（hyper memory block）中，对于每一层 $l$，记忆查询（query）、键（key）和值（value）的多通道投影分别表示为 $\tilde{\textbf W}^{(l)}_Q \in \mathbb{R}^{H_q \times d \times d_k}$、$\tilde{\textbf W}^{(l)}_K \in \mathbb{R}^{H_{kv} \times d \times d_k}$ 和 $\tilde{\textbf W}^{(l)}_V \in \mathbb{R}^{H_{kv} \times d \times d_v}$。除了这些核心记忆投影外，该模块还包含用于记忆处理的所有其他可训练参数。首先，门控投影包括擦除门（erase gate）$\textbf W^{(l)}_\beta \in \mathbb{R}^{d \times H_{kv} \times d_k}$ 和写入门（write gate）$\textbf W^{(l)}_\omega \in \mathbb{R}^{d \times H_{kv} \times d_v}$；此外还有遗忘门（forget gate）组件，具体包括 $\textbf W^{(l)}_f \in \mathbb{R}^{d \times d_{gate}}$、$\textbf W^{(l)}_\lambda \in \mathbb{R}^{d_{gate} \times H_{kv} \times d_k}$、$\textbf b^{(l)}_\lambda \in \mathbb{R}^{H_{kv} \times d_k}$，以及一个可学习向量 $\textbf s^{(l)} \in \mathbb{R}^{H_{kv}}$。最后，记忆输出门控由一个共享的降维投影 $\textbf W^{(l)}_{g/d} \in \mathbb{R}^{d \times d_{g/d}}$ 和一个多通道升维投影 $\textbf W^{(l)}_{g/u} \in \mathbb{R}^{H_q \times d_{g/d} \times d_v}$ 进行参数化。通常情况下，令 $H_q = H_{kv}$，以实现查询通道与键值通道的对齐。这些可训练参数统称为 $\phi$；它们可在训练阶段进行优化，而在在线交互过程中保持固定。

总之，在第 $t$ 步，模型参数 $\theta_t$ 包含主干网络参数 $\theta_b$、静态但可训练的参数 $\phi$，以及动态记忆状态 $\{\textbf M_t^{(l)}\}_{l=1}^L$。在在线推理过程中，这些动态记忆状态负责存储在线信息，并会随着交互过程不断演变。

#### 2.2.2 Native Memory Procedures

<img
  src="https://i-blog.csdnimg.cn/direct/93ec3b97c8654441802275b2c350dfc3.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

MemT-1.0 包含两个并行的原生流程：记忆存储与记忆利用。记忆存储流程负责更新动态记忆状态，以保存当前交互中的信息；而记忆利用流程则从先前积累的记忆状态中提取信息，从而支持自回归生成。

**Native Memory Storage Procedure**。MemT-1.0 使用基于 GDN-2 的稳定 token 级更新机制取代了 token 选择，以在每个回合更新动态记忆状态。由于记忆存储过程在 turn 级别触发，我们将隐藏状态表示为 $\textbf H^{(l)}_t$，其中 $S_t = X_t||Y_t$。对于预注意力输入 $\tilde{\textbf H}^{(l)}_t$，我们通过以下方式计算第 $h$ 个通道的记忆键和值：

```math
\textbf K^{(l)}_{t,h}=L2Norm\left(\tilde{\textbf H}^{(l)}_{t}\tilde{\textbf W}^{(l)}_{K,h}\right),\quad\textbf V^{(l)}_{t,h}=\tilde{\textbf H}^{(l)}_{t}\tilde{\textbf W}^{(l)}_{V,h},
```

其中 $\tilde{\textbf W}^{(l)}_{K,h}$ 和 $\tilde{\textbf W}^{(l)}_{V,h}$ 分别是第 $h$ 个存储通道的键投影矩阵和值投影矩阵。然后，擦除门和写入门可以通过以下方式获得：

```math
\beta^{(l)}_t=\sigma\left(\tilde{\textbf H}^{(l)}_t\textbf W^{(l)}_{\beta}\right),\quad\omega^{(l)}_t=\sigma\left(\tilde{\textbf H}^{(l)}_t\textbf W^{(l)}_{\omega}\right),
```

其中 $\textbf W^{(l)}_{\beta}$ 和 $\textbf W^{(l)}_{\omega}$ 是门控投影矩阵。此外，遗忘门由下式计算：

```math
\textbf λ^{(l)}_{t,h}=-exp\left(\textbf s^{(l)}_h\right)\odot Softplus\left(\textbf F^{(l)}_t\textbf W^{(l)}_{\lambda,h}+\textbf b^{(l)}_{\lambda,h}\right),\quad\textbf F^{(l)}_t=\tilde{\textbf H}^{(l)}_t\textbf W^{(l)}_f,
```

其中 $\textbf W^{(l)}_f$、$\textbf W^{(l)}_{\lambda}$、$\textbf b^{(l)}_{\lambda}$、$\textbf s^{(l)}_h$ 是遗忘门参数。为了防止更新过程中状态发散，我们引入了一种稳定的 token 级更新机制，该机制首先计算

```math
\textbf U^{(l)}_{t,i}=\sqrt{\beta^{(l)}_{t,i}}\odot\textbf K^{(l)}_{t,i}.
```

然后，可以通过以下方式更新记忆状态：

```math
\tilde{\textbf M}^{(l)}_{t,i,h}=\left[\textbf I-\textbf U^{(l)}_{t,i,h}\textbf U^{(l)}_{t,i,h}\right]\cdot\textbf D^{(l)}_{t,i,h}\tilde{\textbf M}^{(l)}_{t,i-1,h}+\textbf U^{(l)\top}_{t,i,h}\left(\omega^{(l)}_{t,i,h}\odot\textbf V^{(l)}_{t,i,h}\right),
```

其中初始化由 $\tilde{\textbf M}^{(l)}_{t,0,h} = \textbf M^{(l)}_{t,h}$ 给出，状态转移定义为 $\textbf M^{(l)}_{t+1,h} = \tilde{\textbf M}^{(l)}_{t,L_t,h}$，且有

```math
\textbf D^{(l)}_{t,i,h}=Diag\left[exp(\textbf λ^{(l)}_{t,i,h})\right].
```

关于我们在 GDN-2 上所采用的稳定机制的详细分析，请见附录 C。

**Native Memory Utilization Procedure**。在 MemT-1.0 中，我们从 Metis 中移除了键值归一化。由于记忆利用率是在 token 级别并行运行的，为了简化起见，我们省略了解码索引 $k$。对于步骤 $t$，我们从当前记忆状态 $\textbf M^{(𝑙)}_{t,h}$ 中读取信息。

```math
\textbf R^{(l)}_{t,h}=\frac{\textbf Q^{(l)}_{t,h}\textbf M^{(l)}_{t,h}}{\sqrt{d_k}},\quad\textbf Q^{(l)}_{t,h}=L2Norm\left(\tilde{\textbf H}^{(l)}_t\tilde{\textbf W}^{(l)}_{Q,h}\right),
```

其中 $\tilde{\textbf W}^{(l)}_{Q,h}$ 是记忆查询投影矩阵。之后，我们通过以下方式计算记忆输出门：

```math
\textbf G^{(l)}_{t,h}=\tilde{\textbf H}^{(l)}_t\textbf W^{(l)}_{g/d}\textbf W^{(l)}_{g/u,h},
```

其中 $\textbf W^{(l)}_{g/d}$、$\textbf W^{(l)}_{g/u}$、$h$ 是读出门的参数。最后，记忆注意力通过以下方式计算：

```math
\textbf A^{(l)}_{mem,t}=MemoryAttention\left(\tilde{\textbf H}^{(l)}_{t,k};\textbf M^{(l)}_t\right)\\
=Concat^{H_q}_{h=1}\left[RMSNorm\left(\textbf R^{(l)}_{t,h}\right)\odot SoftCapSiLU\left(\textbf G^{(l)}_{t,h}\right)\right],
```

其中

```math
SoftCapSiLU(x)=\tau tanh\left(\frac{SiLU(x)}{\tau}\right),\quad SiLU(x)=x\sigma(x),
```

其中 $\tau > 0$ 用于控制软上限（soft-cap）阈值，默认值为 $\tau = 2$。针对不同的主干网络（backbone），目标层、投影策略及其他设置会略有差异；更多详细信息请参阅附录 B。

## 2.3 Scaling Native Memory Capacity

<img
  src="https://i-blog.csdnimg.cn/direct/e62e50496ca044808e528d5bc7c2047d.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

为了协同扩展在线存储容量与可训练的存储参数，我们引入了“存储混合”（Mixture-of-Storage，简称 MoS，如图 5 所示）。该方法将一个原始存储块扩展为 $E$ 个并行的“存储专家”。与传统的稀疏“专家混合”（Mixture-of-Experts，简称 MoE）不同，MoS 采用针对所有存储专家的稠密路由机制；这意味着每个存储专家都参与存储计算，而路由概率则决定了如何从不同的存储专家中读取信息。

**Memory Expert Expansion**。对于第 $l$ 层 MoS，我们通过增加一个专家维度来扩展局部记忆状态。

```math
\textbf M^{(l)}_{t,MoS}=\left\{\textbf M^{(l)}_{t,e}\right\}^E_{e=1}\in\mathbb R^{E\times H_{kv}\times d_k\times d_v},
```

其中 $\textbf M^{(l)}_{t,e} ∈ \mathbb R^{H_{kv}×d_k×d_v}$ 是第 $e$ 个专家的动态记忆状态，每个专家都有独立的超记忆参数。所有专家和利用路由器都接收相同的预注意力隐藏状态 $\tilde{\textbf H}^{(l)}_t$。

**Dense Storage and Weighted Utilization**。MoS 结合了密集记忆存储和加权记忆利用。在记忆存储阶段，所有 $E$ 位专家处理输入 token，并使用专家特定的参数更新各自的记忆状态。在记忆利用阶段，密集路由器计算与 token 相关的权重，以组合专家的读取结果。具体来说，我们引入了一个可训练的路由器投影 $\textbf W^{(l)}_{route/u} ∈ \mathbb R^{d×E}$，它将隐藏表示映射到专家逻辑值。路由权重计算如下：

```math
\alpha^{(l)}_{u,t}=Softmax\left(\tilde{\textbf H}^{(l)}_t\textbf W^{(l)}_{route/u}\right)\in\mathbb R^{L_t\times E},
```

其中，softmax 操作是在专家维度上进行的。随后，利用 $\alpha^{(l)}_{u,t}$ 对来自所有 $E$ 个专家的记忆读取结果进行加权求和，从而使每个 token 能够自适应地利用存储在各专家中的信息。

**Mixture-of-Storage Fusion**。在记忆利用方面，每个专家独立遵循上文所述的原生记忆利用流程。我们将第 $e$ 个记忆专家的记忆注意力输出记为

```math
\mathbf{A}_{\mathrm{mem},t,e}^{(l)}=
\operatorname{MemoryAttention}_{e}
\left(\tilde{\mathbf{H}}_{t}^{(l)};\mathbf{M}_{t,e}^{(l)}\right).
```

序列 $S_t$ 中第 $i$ 个词元处的最终记忆注意力由下式得到

```math
\mathbf{A}_{\mathrm{mem},t,i}^{(l)}=
\sum_{e=1}^{E}
\alpha_{\mathrm{u},t,i,e}^{(l)}
\mathbf{A}_{\mathrm{mem},t,i,e}^{(l)}.
```

在记忆存储方面，所有专家均处理输入词元，并更新各自的记忆状态。每个专家使用其专属参数，独立计算记忆键、值、擦除门、写入门以及对数衰减。

对于第 $e$ 个专家，我们定义

```math
\mathbf{U}_{t,e}^{(l)}=
\sqrt{\beta_{t,e}^{(l)}}\odot\mathbf{K}_{t,e}^{(l)}.
```

随后，记忆状态按下式更新

```math
\tilde{\mathbf{M}}_{t,i,e,h}^{(l)}=
\left[
\mathbf{I}-
\mathbf{U}_{t,i,e,h}^{(l)\top}
\mathbf{U}_{t,i,e,h}^{(l)}
\right]
\mathbf{D}_{t,i,e,h}^{(l)}
\tilde{\mathbf{M}}_{t,i-1,e,h}^{(l)}
+
\mathbf{U}_{t,i,e,h}^{(l)\top}
\left(
\boldsymbol{\omega}_{t,i,e,h}^{(l)}
\odot
\mathbf{V}_{t,i,e,h}^{(l)}
\right),
```

其中，递推的初始状态为 $\tilde{\mathbf{M}}_{t,0,e,h}^{(l)}=\mathbf{M}_{t,e,h}^{(l)}$，更新后的记忆状态为 $\mathbf{M}_{t+1,e,h}^{(l)}=\tilde{\mathbf{M}}_{t,L_t,e,h}^{(l)}$。衰减矩阵定义为

```math
\mathbf{D}_{t,i,e,h}^{(l)}=
\operatorname{Diag}
\left[
\exp\left(\boldsymbol{\lambda}_{t,i,e,h}^{(l)}\right)
\right].
```

## 3.Training

### 3.1 Backbone Preparation

“记忆型基础模型”（memory foundation model）从其主干模型（backbone）中继承了两方面特质：一是预训练阶段固化的知识，二是将这些知识转化为实际行为的可靠性。在后训练（post-training）阶段，这二者被区别对待。利用主干模型自身经核实（verified）的样本进行训练，实际上是在“核实者认可”这一条件下，对模型的数据分布进行拟合：它通过重新加权主干模型既有的输出，来提升其表现；但对于那些主干模型几乎从未解决过的任务，这种方法本身并无助益。我们针对单个样本的分析证实了这一点。模型性能的提升主要集中在那些主干模型偶尔能解决的任务上；而对于那些在八次尝试中从未解决过的任务，即便经过下文所述的准备流程，在四个基准测试集上的准确率也仅达到 1.6%–4.0%——这一结果与强化学习（RL）领域的相关观察一致。相比之下，在另一组包含高难度知识问题的测试集上，若在上下文中提供相关事实，准确率可从 27% 跃升至 91%，**这表明模型表现尚存的差距，很大程度上源于信息缺失。因此，在我们所设定的框架下，后训练阶段主要旨在提升“可靠性”，而“原生记忆”（native memory）则负责提供所需的新信息**。

因此，在为 MemT-1.0-Flash 挂载原生记忆（native memory）之前，我们先对 DeepSeek-V4-Flash 进行后训练。该过程采用三步流水线，涵盖三个维度：通用能力（指令遵循、知识、数学和长上下文推理）、智能体编程（agentic coding）以及智能体作业（agentic working，涉及工具使用和工作流自动化）。**第一步是能力画像（capability profiling）**：对每项任务进行多次尝试，并将其归类为“稳定解决”、“偶尔解决”或“无法解决”；这种画像在一定程度上替代了我们无法直接获取的预训练数据。**第二步是通过干预进行归因（attribution by intervention）**：针对失败案例，我们在上下文中引入疑似缺失的要素——例如某种约定（convention）、程序性提示或事实信息——并观察失败是否消除。通过这种方式，可以区分出是“约定或程序缺失”还是“知识缺失”导致了失败；若在各种干预下问题依然存在，则该失败案例会被排除在后续数据合成之外。**第三步是基于能力的合成（capability-conditioned synthesis），即为不同类别的任务分配相应的数据源**。“稳定解决”的任务用于数据回放（replay）；“偶尔解决”的任务则采用模型自身的尝试结果，前提是这些结果必须通过程序化验证（如约束检查、单元测试或沙盒环境下的智能体运行），从而确保大部分数据仍符合模型自身的分布特征。对于归因于“约定或程序缺失”的失败案例，我们通过“引导式采样”（即在采样上下文中提供引导，但在目标输出中不包含该引导）或由更强模型提供的、风格一致的演示示例来进行学习。至于知识缺口——目前合成方法只能逐项填补——主要则留待检索机制（retrieval）来解决，而在 MemT-1.0 中，则由原生记忆（native memory）负责处理。我们会在未参与训练的任务族（held-out task families）上验证模型的能力迁移效果。

该配方是在五轮全混合训练及总计五十多次训练运行后最终确定的。最终的混合数据集包含 12.65 万条轨迹（共 2.4 B Token，其中 1.1B 参与损失计算）；按数量统计，其中 56.4% 为通用数据，18.0% 为智能体编程数据，25.3% 为智能体任务执行数据。智能体轨迹贡献了约 90% 参与损失计算的 Token——通用数据用于稳固模型主干（backbone）的既有能力，而长序列的智能体轨迹则承载了多轮交互行为，这正是构建记忆任务的基础。经此训练的主干模型在所监测的三个方向、共六项基准测试中均有所提升，平均分较公开版本提高了 6.3 分（见图 2）。在 SWE-bench Multilingual 和 IFBench v2 测试中，该模型（总参数量 284 B，激活参数量 13 B）的表现甚至超过了若干规模更大的开源模型，包括 GLM-5.3 Flash（总参数量 320 B，激活参数量 18 B）以及规模更为庞大的 DeepSeek-V4 Pro（总参数量 1.6 T，激活参数量 49 B）。

随后，将主干网络（backbone）进行冻结，使其既充当宿主模型，又作为第 3.3 节所述“全上下文蒸馏”过程中的教师模型。主干网络的构建与“原生记忆”（native memory）是经验塑造模型后续行为的两种途径——前者通过部署前的权重参数发挥作用，后者则通过交互过程中的记忆状态产生影响；如何将这两者有机结合、形成闭环，则留待未来研究探讨。

### 3.2 Data Construction

为支持 MemT-1.0 的训练，我们构建了一个包含 34B token 的大规模训练语料库，该语料库由持续预训练（CPT）数据和后训练（post-training）数据组成。其中，持续预训练数据规模达 20B token，主要涵盖大规模通用语言建模语料。这些数据包含长篇及序列化文本，旨在让模型接触到多样化的语言模式和广泛的上下文依赖关系。

**在后训练阶段，我们将 14B token 的数据整理为三大类**。首先，我们构建了“原生记忆语言建模”数据。这类数据旨在引导 MemT-1.0 在通过原生记忆获取信息时，依然能够保持语言连贯性、风格一致性以及指令遵循能力。其次，我们构建了用于原生记忆存储与利用的数据，涵盖摘要生成、续写和压缩等任务。这些数据为“将特定信息存入原生记忆”提供了明确的监督信号，并训练模型在后续生成过程中提取并利用这些已存储的信息。第三，我们引入了“记忆任务”数据，以进一步增强模型的长程记忆能力。这有助于提升模型选择性保留关键信息及处理长程依赖的能力，从而在响应下游查询时更有效地利用记忆。部分训练语料源自 MemOS 内部经过脱敏处理的真实交互模式。

这三类任务均采用统一的“**上下文-查询-答案**”格式进行表述。首先，通过原生记忆机制对上下文进行处理并存储；随后，模型接收相应的查询，并基于所形成的记忆状态，经训练生成目标答案。这种统一的表述方式使得各类不同的记忆相关任务能够被纳入同一套后训练流程中。

### 3.3 Training Objectives

MemT-1.0 的核心训练目标是使其能力与在完整上下文下的主干模型（backbone）保持一致，从而让模型能够在无需保留上下文信息的情况下，实现对历史信息的留存与利用。为此，我们引入了一种用于训练原生记忆模型的“离线策略蒸馏”（off-policy distillation）框架，其中主干模型充当教师模型，以帮助模型习得记忆能力。

令 $\theta_b$ 表示冻结的主干网络参数，$\phi$ 表示可训练的记忆参数（包括超记忆模块以及 MoS 的额外参数）。对于训练轨迹 $\{(X_t, Y_t)\}_{t=1}^T$，我们将之前的文本历史定义为 $C_{<t} = S_1 \parallel \cdots \parallel S_{t-1}$，其中 $S_t = X_t \parallel Y_t$。我们采用不含额外记忆模块的原始主干网络作为教师模型，其 next-token 的分布为

```math
q_{t,k}(v)=P(v|C_{\lt t},X_t,Y_{t,\lt k};\theta_b),\quad v\in\mathcal V.
```

MemT-1.0 学生接收当前输入和相同的响应前缀，先前的步骤由传入的本地记忆状态 $\textbf M_t$ 表示，其中

```math
p_{t,k}(v)=P(v|X_t,Y_{t,\lt k};\theta_b,\phi,\textbf M_t).
```

在此，$\textbf M_t$ 表示涵盖所有记忆层和专家（experts）的动态状态集合。对于每条独立的轨迹，该状态均初始化为零，并在每一步执行完毕后，通过固有的存储流程进行更新。模型评估采用 eacher forcing 机制，基于由教师模型生成的固定轨迹（而非学生模型在交互过程中生成的轨迹）进行；这意味着对于学生策略而言，该蒸馏目标属于“离线策略”（off-policy）范畴。为了减小教师目标（teacher targets）的规模，我们在每个受监督的位置仅保留其概率最高的 $K$ 个（Top-$K$）token。设 $\mathcal K_{t,k} \subseteq V$ 为该 token 集合，$T_d > 0$ 为蒸馏温度。令 $q^{T_d}$ 和 $p^{T_d}$ 分别表示在进行 Softmax 归一化之前，将各自的对数几率（logits）除以 $T_d$ 后所得到的分布；据此，我们定义：

```math
\hat q_{t,k}(v)=\frac{q^{T_d}_{t,k}(v)}{\sum_{u\in\mathcal K_{t,k}}q^{T_d}_{t,k}(u)},\quad v\in\mathcal K_{t,k},
```

并令位于该集合之外的 $\hat q_{t,k}(v) = 0$。每个 token 的蒸馏损失是从该截断的教师分布到学生分布的前向 KL 散度。

```math
\ell^{KL}_{t,k}=T^2_d\sum_{v\in\mathcal K_{t,k}}\hat q_{t,k}(v)log\frac{\hat q_{t,k}(v)}{p^{T^d}_{t,k}(v)}.
```

**教师模型在其选定的支撑集（support）上进行重归一化，而学生模型则在整个词表上保持归一化。因此，损失函数也会对学生模型分配给“教师模型所选 token 之外”的概率质量进行惩罚**。此外，我们还利用观测到的目标 token $y_{t,k}$ 来进行“下一个 token”的交叉熵监督。

```math
\ell^{CE}_{t,k}=-log~p_{t,k}(y_t,k).
```

对于训练批次 $\mathcal B$，令 $m^{(b)}_{t,k} ∈ \{0, 1\}$ 表示轨迹 $b$ 中的位置是否受监督。训练损失为

```math
\mathcal L(\phi)=\frac{1}{N_{spt}}\sum_{b\in\mathcal B}\sum_{t,k}m^{(b)}_{t,k}[\lambda_{KD}\ell^{KL,(b)}_{t,k}+\lambda_{CE}\ell^{CE,(b)}_{t,k}],
```

其中 $N_{\text{spt}} = \sum_{b \in \mathcal B} \sum_{t,k} m^{(b)}_{t,k}$ 为监督 token 的总数；$\lambda_{\text{KD}}$ 和 $\lambda_{\text{CE}}$ 为非负权重，且至少有一个不为零。交叉熵（Cross-entropy）计算采用的是未经温度缩放（untempered）的学生模型分布。掩码（mask）机制用于筛选各训练阶段对应的预测目标，并排除填充（padding）部分。历史 token 可参与记忆构建，但不直接参与损失计算。归一化操作针对优化批次（batch）内的所有监督 token 执行，涵盖了跨工作节点（worker）及累积步数（accumulation steps）分布的所有 token。**具体而言，我们在持续预训练（CPT）阶段采用交叉熵（CE）监督，而在后训练（post-training）阶段则采用基于 KL 散度的蒸馏**。对于 MoS 架构，我们并未额外引入 MoE 风格的负载均衡辅助损失。在消融实验中，当专家路由权重（expert routing weights）用于调节记忆更新门控（memory-update gates）时，我们观察到专家负载呈现出一种自平衡趋势，这与自发的负反馈效应相一致。在全写入存储（full-write storage）模式下，所有专家处理相同的标记集合，从而在结构上实现了写入负载的均衡。基于这些观察，我们在训练 MoS 时无需设置额外的负载均衡辅助目标。对于 MemT-1.0-Flash，在进行原生记忆训练（native-memory training）期间，第 3.1 节中构建的主干网络（backbone）保持冻结状态。

### 3.4 Continued Pre-Training

我们首先进行 CPT（Continual Language Modeling），旨在利用“原生记忆”（native memory）建立语言建模的基本能力。在这一阶段，MemT-1.0 通过结合当前的文本上下文以及从先前片段中积累的信息，来学习预测后续的 Token。对于每个训练序列，我们将 Token 划分为若干连续且互不重叠的片段，并将每个片段视为一个步骤 $t$。模型在当前片段内执行因果语言建模（causal language modeling），其中先前的历史信息 $C_{<t}$ 由输入的记忆状态 $\textbf M_t$ 来表征。由于模型的基础上下文仅限于当前片段，因此来自更早片段的信息必须通过原生内存来获取。在处理完一个片段后，原生存储机制会执行 Token 级别的更新，从而生成用于下一个片段的记忆状态 $\textbf M_{t+1}$。即使最后一个片段的长度短于设定的片段长度，它也会被保留下来。记忆状态会在同一序列内的各个片段间进行传递，而在每个独立序列的起始处，记忆状态会被初始化为零。

在持续预训练（CPT）过程中，我们采用交叉熵（CE）损失，并以真实的 next token 作为监督目标。学生模型在当前片段内执行因果语言建模，同时借助原生记忆（native memory）来获取先前片段中的信息。这种方式促使模型在原生记忆的基础上建立语言建模能力，而无需将完整的历史上下文作为文本输入。

### 3.5 Post-Training

### 3.6 Training Setups

## 4.System and Infrastructure

## 5.Memory Scaling Behavior

## 6.Evaluation
