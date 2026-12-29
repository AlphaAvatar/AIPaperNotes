# Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models

论文链接：https://arxiv.org/pdf/2601.07372

代码链接：

## 摘要

尽管“混合专家”（MoE）模型通过条件计算扩展了容量，**但 Transformer 架构缺乏原生的知识检索机制，导致其不得不通过计算来低效地模拟检索过程**。为解决这一问题，我们引入了“条件记忆”（conditional memory）作为一种互补的稀疏性维度，并提出了 **Engram** 模块——该模块对经典的 N-gram 嵌入技术进行了现代化改造，实现了 O(1) 复杂度的查找功能。通过构建“稀疏性分配”问题模型，我们发现了一条 **U 型扩展**定律，该定律揭示了如何在神经计算（MoE）与静态记忆（Engram）之间实现最优权衡。基于此定律，我们将 Engram 扩展至 270 亿（27B）参数规模，在参数量和计算量（FLOPs）均相当的 MoE 基线模型之上取得了更优性能。值得注意的是，尽管该记忆模块旨在辅助知识检索（例如 MMLU 提升 3.4 分，CMMLU 提升 4.0 分），但我们在通用推理（例如 BBH 提升 5.0 分，ARC-Challenge 提升 3.7 分）以及代码与数学领域（HumanEval 提升 3.0 分，MATH 提升 2.4 分）也观察到了更为显著的性能提升。机理分析表明，**Engram 减轻了主干网络浅层在静态信息重构方面的负担，从而有效地加深了网络深度，有利于复杂推理任务的执行**。此外，通过将局部依赖关系的处理转移至查找操作，它释放了注意力机制的容量以专注于全局上下文，从而大幅提升了长上下文检索能力（例如 MultiQuery NIAH 准确率从 84.2% 提升至 97.0%）。最后，Engram 实现了对底层基础设施友好的高效性：其确定性的寻址机制支持从宿主机内存进行运行时预取，且仅带来极低的额外开销。我们认为，条件记忆将成为下一代稀疏模型中不可或缺的建模基元。代码开源地址：https://github.com/deepseek-ai/Engram。

## 1.Introduction

**稀疏性**是智能系统（从生物神经回路到现代大语言模型）中一个反复出现的设计原则。目前，这一原则主要通过“混合专家模型”（MoE）来实现，该架构利用条件计算来扩展模型容量。由于 MoE 能够在不按比例增加计算量的情况下大幅提升模型规模，它已成为前沿模型的实际标准。

尽管这种条件计算范式取得了成功，但语言信号固有的异质性表明，其结构仍有巨大的优化空间。具体而言，**语言建模包含两个性质迥异的子任务：组合推理与知识检索**。前者需要深度且动态的计算，而相当一部分文本内容——例如命名实体和固定表达模式——则具有局部性、静态性和高度程式化的特征。**经典 N-gram 模型在捕捉此类局部依赖关系方面的有效性表明，这些规律本质上可以通过低计算成本的查表操作来表示**。由于标准 Transformer 架构缺乏原生的知识查找机制，现有的大语言模型（LLM）不得不通过计算来模拟检索过程。例如，解析一个由多个 Token 组成的常见实体，往往需要消耗模型浅层的多个注意力层和前馈网络资源（见表 3）。这一过程实质上相当于在运行时对静态查找表进行“昂贵”的重建，从而将宝贵的序列深度浪费在琐碎的操作上——而这些资源本可用于更高层次的推理任务。

为了使模型架构与这种语言二元性相契合，我们提出了一种互补的稀疏性维度：条件化记忆（conditional memory）。**条件化计算**通过稀疏激活参数来处理动态逻辑，而**条件化记忆**则依赖稀疏查找操作，针对固定知识检索静态嵌入（embeddings）。作为对这一范式的初步探索，我们重新审视了 N-gram 嵌入这一经典实例：即利用局部上下文作为键（key），通过常数时间 O(1) 查找来索引海量嵌入表。研究发现，令人惊讶的是，这种静态检索机制可以成为现代 MoE 架构的理想补充——前提是设计得当。本文提出了 **Engram**，这是一个基于经典 N-gram 结构构建的条件化记忆模块，并结合了多种现代改进技术，包括分词器压缩（tokenizer compression）、多头哈希（multi-head hashing）、上下文门控（contextualized gating）以及多分支集成（multi-branch integration）（详见第 2 节）。

为了量化这两种基本构建模块之间的协同效应，我们提出了“稀疏性分配”（Sparsity Allocation）问题：在总参数预算固定的情况下，**应如何在 MoE 专家网络与 Engram 记忆模块之间分配容量**？实验揭示了一条独特的 U 型缩放规律，表明即使是简单的查找机制，一旦被视为核心建模组件，也能成为神经计算的重要补充。遵循这一分配规律，我们将 Engram 扩展为拥有 270 亿（27B）参数的模型。与参数量和计算量（FLOPs）完全相同的 MoE-27B 基线模型相比，Engram-27B 在多个领域均展现出更优的效率。至关重要的是，性能提升不仅限于记忆容量具有直观优势的知识密集型任务（如 MMLU：+3.4；CMMLU：+4.0；MMLU-Pro：+1.8）；我们在通用推理（如 BBH：+5.0；ARC-Challenge：+3.7；DROP：+3.3）以及代码与数学领域（如 HumanEval：+3.0；MATH：+2.4；GSM8K：+2.2）也观察到了更为显著的性能提升。

最后，我们将“感知基础设施的效率”确立为一项核心原则。与 MoE 的动态路由机制不同，Engram 采用确定性 ID 来实现运行时预取，从而使通信与计算能够重叠进行。实验结果表明，将包含 1000 亿（100B）个参数的表卸载至主机内存所带来的开销微乎其微（低于 3%）。这证明了 Engram 能够有效突破 GPU 显存限制，从而支持更大规模的参数扩展。

## 2.Architecture

### 2.1 Overview

<img
  src="https://i-blog.csdnimg.cn/direct/a49322bc11304ac1bcaec4156bf6f97f.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

如图1所示，Engram 是一种条件记忆模块，旨在通过在结构上将静态模式存储与动态计算相分离，来增强 Transformer 主干网络。具体而言，给定输入序列 $X = (x_1, \dots, x_T)$ 以及第 $\ell$ 层的隐藏状态 $H^{(\ell)} \in \mathbb{R}^{T \times d}$，该模块分两个功能阶段处理每个位置 $t$：检索与融合。首先，如第 2.2 节所述，我们提取并压缩后缀 N-gram，通过哈希操作确定性地检索静态嵌入向量。随后，在第 2.3 节中，这些检索到的嵌入向量会根据当前隐藏状态进行动态调制，并通过轻量级卷积进行精细化处理。最后，我们在第 2.4 节讨论其与多分支架构的集成，并在第 2.5 节探讨​​系统级设计。

### 2.2 Sparse Retrieval via Hashed 𝑁-grams

第一阶段将局部上下文映射到静态记忆条目，涉及 tokenizer 压缩以及通过确定性哈希检索嵌入向量。

**Tokenizer Compression**。尽管 $N$-gram 模型通常直接基于 tokenizer 的输出进行操作，但标准的子词分词器侧重于无损重构，往往会为语义相同的词项分配不同的 ID（例如 `Apple` 与 `␣apple`）。为了最大化语义密度，我们引入了一个词表映射层。具体而言，我们预先计算一个满射函数 $\mathcal P : V \to V'$，该函数基于归一化后的文本等价性（采用 NFKC、转为小写等方式），将原始 Token ID 归并为规范标识符。在实际应用中，对于 128k 规模的词表，该过程可将有效词表大小降低 23%（参见附录 C）。形式化地，对于位置 $t$ 处的 Token，我们将其原始 ID $x_t$ 映射为规范 ID $x'_t = \mathcal P(x_t)$，从而构成后缀 $N$-gram $g_{t,n} = (x'_{t-n+1}, \dots, x'_t)$。

**Multi-Head Hashing**。直接对所有可能的 $N$-gram 构成的组合空间进行参数化是不可行的。参考 Tito Svenstrup 等人（2017）的做法，我们采用一种基于哈希的方法。为了减少哈希冲突，针对每一个 $N$-gram 阶数 $n$，我们使用 $K$ 个不同的哈希头（hash heads）。每个哈希头 $k$ 通过确定性函数 $\varphi_{n,k}$，将压缩后的上下文映射到嵌入表 $\textbf E_{n,k}$（其大小 $M_{n,k}$ 为质数）中的某个索引：

```math
z_{t,n,k}≜\varphi_{n,k}(g_{t,n}),\quad\textbf e_{t,n,k}=\textbf E_{n,k}[z_{t,n,k}].\tag{1}
```

实际上，$𝜑_{𝑛,𝑘}$ 被实现为一个轻量级的乘法异或哈希函数。我们通过连接所有检索到的嵌入向量来构建最终的记忆向量 $\textbf e_t ∈ \mathbb R^{d_{mem}}$：

```math
\mathbf{e}_t \triangleq \mathop{\Vert}\limits_{n=2}^{N}\,\mathop{\Vert}\limits_{k=1}^{K}\,\mathbf{e}_{t,n,k}.
```

### 2.3 Context-aware Gating

检索到的嵌入向量 $\textbf e_t$ 充当了与上下文无关的先验信息。然而，由于其静态特性，它们天生缺乏上下文适应性，并可能因哈希冲突或多义性问题而受到噪声干扰。为了增强表达能力并消除这种歧义，我们采用了一种受注意力机制启发的上下文感知门控机制。具体而言，我们利用当前隐藏状态 $\textbf h_t$（该状态已通过先前的注意力层整合了全局上下文信息）作为动态 Query，同时将检索到的记忆 $\textbf e_t$ 用作 Key 和 Value 投影源：

```math
\textbf k_t=\textbf W_K\textbf e_t,\quad\textbf v_t=\textbf W_V\textbf e_t\tag{3}
```

其中 $\textbf W_K$ 和 $\textbf W_V$ 是可学习的投影矩阵。为了确保梯度的稳定性，我们在计算标量门控值 $\alpha_t \in (0, 1)$ 之前，对 Query 和 Key 应用 RMSNorm：

```math
\alpha_t=\sigma\left(\frac{RMSNorm(\textbf h_t)^TRMSNorm(\textbf k_t)}{\sqrt{d}}\right ).\tag{4}
```

门控输出定义为 $\tilde{\textbf v}_t = \alpha_t \cdot \textbf v_t$。这种设计强制实现了语义对齐：如果检索到的记忆 $\textbf e_t$ 与当前上下文 $\textbf h_t$ 相矛盾，门控值 $\alpha_t$ 便会趋近于零，从而有效地抑制噪声。

最后，为了扩大感受野并增强模型的非线性，我们引入了一个短的深度可分离因果卷积。设 $\tilde{\textbf V} \in \mathbb{R}^{T \times d}$ 表示门控值序列。利用核大小 $w$（设为 4）、膨胀率 $\delta$（设为最大 N-gram 阶数）以及 SiLU 激活函数，最终输出 $\textbf Y$ 的计算方式如下：

```math
\textbf Y=SiLU(Conv1D(RMSNorm(\tilde{\textbf v})))+\tilde{\textbf v},\tag{5}
```

Engram 模块通过残差连接（$\textbf H^{(ℓ)} ← \textbf H^{(ℓ)} + \textbf Y$）集成到主干网络中，随后是标准的注意力机制（Attention）和混合专家模型（MoE）层。关键在于，**Engram 并非应用于每一层；其具体部署位置经过优化**，旨在平衡建模效果与第 2.5 节所述的系统级延迟约束。

### 2.4 Integration with Multi-branch Architecture

在本研究中，我们摒弃了标准的单流连接方式，转而采用先进的多分支架构作为默认主干网络，这主要归功于其卓越的建模能力。该架构的一个显著特征是将残差流扩展为 $M$ 个并行分支，其中信息流由可学习的连接权重进行调节。

尽管 Engram 模块本质上与拓扑结构无关，但将其适配到这种多分支框架中时，需要进行结构优化以平衡效率与表达能力。具体而言，我们采用了一种参数共享策略：所有 $M$ 个分支共享同一个稀疏嵌入表和一个 Value 投影矩阵 $\textbf W_V$，同时使用 $M$ 个不同的 Key 投影矩阵 $\{\textbf W_K^{(m)}\}_{m=1}^M$ 来实现各分支特有的门控行为。对于具有隐藏状态 $\textbf h_t^{(m)}$ 的第 $m$ 个分支，其分支特有的门控信号计算如下：

```math
\alpha^{(m)}_t=\sigma\left(\frac{RMSNorm(\textbf h^{(m)}_t)^TRMSNorm(\textbf W^{(m)}_k\textbf e_t)}{\sqrt{d}}\right).\tag{6}
```

随后，提取出的记忆由作用于共享 value 向量的独立门控机制进行调制：$\textbf u^{(𝑚)}_t = \alpha^{(m)}_t· (\textbf W_V\textbf e_t)$。这种设计使得线性投影（一个 $\textbf W_V$ 矩阵和 $M$ 个不同的 $\textbf W^{(𝑚)}_K$ 矩阵）能够融合为单一的密集 FP8 矩阵乘法运算，从而最大化现代 GPU 的计算利用率。除非另有说明，所有实验均采用了这种结合了流形约束超连接（Manifold-Constrained Hyper-Connections，$M = 4$）的方案。

### 2.5 System Efficiency: Decoupling Compute and Memory

<img
  src="https://i-blog.csdnimg.cn/direct/6d9f5e0e18f7434483523ae25127f956.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

扩展模型参数往往受限于 GPU 高带宽内存（HBM）的有限容量。然而，与依赖运行时隐藏状态进行动态路由的 MoE 不同，Engram 采用了一种仅基于输入 Token ID 的确定性检索机制，从而在本质上实现了参数存储与计算的解耦。如图 2 所示，这种可预测性为训练和推理阶段的针对性优化策略提供了便利。

在**训练过程**中，为了支持大规模嵌入表（embedding tables），我们采用标准的模型并行策略，将这些表分片存储在可用的 GPU 上。我们利用 **All-to-All** 通信原语在前向传播阶段收集活跃行，并在反向传播阶段分发梯度，从而实现总内存容量随加速器数量线性扩展。

在**推理过程**中，这种确定性特征使得采用“预取与重叠”（prefetch-and-overlap）策略成为可能。由于内存索引在执行前向传播之前即已知，系统能够通过 PCIe 总线，从容量充裕的主机内存中异步获取嵌入向量（embeddings）。为了有效掩盖通信延迟，Engram 模块被部署在骨干网络（backbone）的特定层级，利用前序层的计算过程作为缓冲，从而避免 GPU 出现停顿。这要求采取软硬件协同设计策略：尽管将 Engram 部署在更深层级能延长用于掩盖延迟的计算窗口，但第 6.2 节的消融实验表明，**从模型性能角度看，尽早介入以卸载局部模式重构任务更为有利**。因此，最佳部署位置必须同时满足模型性能与系统延迟方面的约束条件。

此外，**自然语言中的 N-gram 本身遵循齐夫分布**，即少数几种模式占据了绝大部分的内存访问量。这一统计特性促成了多级缓存架构的设计：频繁访问的嵌入（embeddings）可缓存在速度较快的存储层级（如 GPU HBM 或主机 DRAM）中，而那些属于“长尾”部分的稀有模式则存储在速度较慢但容量更大的介质（如 NVMe SSD）上。这种分层策略使得 Engram 能够在极小程度影响有效延迟的前提下，扩展至海量的内存容量。

## 3.Scaling Laws and Sparsity Allocation

<img
  src="https://i-blog.csdnimg.cn/direct/97dcaf2ffd48443486423e9007da2838.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

作为条件记忆的一种实例化形式，Engram 在结构上与由 MoE 专家提供的条件计算相辅相成。本节探讨了这种对偶性的扩展特性，以及如何最优地分配稀疏容量​​。具体而言，我们的研究由以下两个关键问题驱动：
1. **Allocation under Finite Constraints**。在总参数量和训练计算量固定的情况下（即保持参数量和 FLOPs 不变），应如何在 MoE 专家与 Engram 嵌入之间分配稀疏容量​​？
2. **Infinite Memory Regime**。考虑到 Engram 具有不随规模变化的 $O(1)$ 开销，如果放宽内存预算或进行大幅度扩展，Engram 自身会表现出怎样的扩展特性？

### 3.1 Optimal Allocation Ratio Between MoE and Engram

**Compute-matched formulation**。我们利用三个参数指标来分析这种权衡：
- $P_{tot}$：总可训练参数量，不包括词表嵌入（vocabulary embedding）和语言模型头（LM head）。
- $P_{act}$：每个 Token 激活的参数量。该数值决定了训练成本（FLOPs）。
- $P_{\mathrm{sparse}} \triangleq P_{\mathrm{tot}} - P_{\mathrm{act}}$：非激活参数，代表了可在不增加计算成本的情况下用于扩展模型规模的“空闲”参数预算（例如，未被选中的专家或未被检索的嵌入）。

在每个 FLOPs 预算范围内，我们保持 $P_{\text{tot}}$ 和 $P_{\text{act}}$ 不变，从而确保模型具有相同的参数量和相同的单 Token FLOPs。对于 MoE 模型，$P_{\text{act}}$ 由选定的 Top-$k$ 个专家决定，而未被选中专家的参数则计入 $P_{\text{sparse}}$。对于 Engram 模型，每个 Token 仅检索固定数量的槽位（slots），因此增加嵌入槽位的数量会增大 $P_{\text{tot}}$，却不会增加单 Token FLOPs。

**Allocation ratio**。我们将分配比例 $\rho \in [0, 1]$ 定义为分配给 MoE 专家容量的非激活参数预算份额：

```math
P_{\mathrm{MoE}}^{(\mathrm{sparse})} = \rho\,P_{\mathrm{sparse}},
\qquad
P_{\mathrm{Engram}} = (1 - \rho)\,P_{\mathrm{sparse}}.\tag{7}
```

直觉上：
- $𝜌 = 1$ 对应于纯 MoE 模型（所有非活跃参数均为路由专家）。
- 当 $𝜌 < 1$ 时，路由专家（routed experts）的数量减少，释放出的参数被重新分配给 Engram 嵌入槽位。

**Experimental protocol**。我们在两种计算预算下评估这一权衡，并在两种设置中均保持恒定的稀疏比 $P_{\mathrm{tot}}/P_{\mathrm{act}} \approx 10$：

- $C = 2 \times 10^{20}$ FLOPs：$P_{\mathrm{tot}} \approx 5.7\mathrm{B}$，$P_{\mathrm{act}} = 568\mathrm{M}$。基线模型（$\rho = 1$）共有 106 个专家。
- $C = 6 \times 10^{20}$ FLOPs：$P_{\mathrm{tot}} \approx 9.9\mathrm{B}$，$P_{\mathrm{act}} = 993\mathrm{M}$。基线模型（$\rho = 1$）共有 99 个专家。

对于不同的 $\rho$，我们仅通过调整路由专家的数量和 Engram 嵌入槽位的数量来构建相应模型。所有实验均使用相同的训练流程和优化超参数。

**Results and Analysis**。图 3（左）显示，验证损失与分配比例 $\rho$ 之间呈现一致的 U 形关系。值得注意的是，即使 MoE 的分配比例降至仅 $\rho \approx 40\%$（即 5.7B 模型共有 46 个专家，9.9B 模型共有 43 个专家），Engram 模型仍能达到与纯 MoE 基线（$\rho = 100\%$）相当的性能。此外，纯 MoE 基线并非最优：将约 20%–25% 的稀疏参数预算重新分配给 Engram，可获得最佳性能。从定量结果来看，在 10B 设置（$C = 6 \times 10^{20}$）下，验证损失从 1.7248（$\rho = 100\%$ 时）降至最优点 $\rho \approx 80\%$ 附近的 1.7109（$\Delta = 0.0139$）。关键在于，这一最优点的位置在不同设置下保持稳定（$\rho \approx 75\%\text{–}80\%$），表明在所考察的模型规模下（稀疏比固定时），存在稳定的分配偏好。观察到的这一 U 形关系证实了两个模块在结构上的互补性：

- **MoE 主导（$\rho \to 100\%$）：** 模型缺乏用于存储静态模式的专用记忆，因而不得不依靠模型深度和计算来低效地重建这些模式。
- **Engram 主导（$\rho \to 0\%$）：** 模型的条件计算能力下降，损害了需要动态、依赖上下文的推理任务；在这种设置下，记忆无法替代计算。

### 3.2  Engram under Infinite Memory Regime

## 4.Large Scale Pre-training
