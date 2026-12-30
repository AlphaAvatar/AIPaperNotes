# Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention

论文链接：https://arxiv.org/pdf/2605.22791

代码链接：https://github.com/NVlabs/GatedDeltaNet-2

## 摘要

线性注意力机制（Linear Attention）用固定大小的循环状态（recurrent state）取代了 Softmax 注意力中无界（unbounded）的缓存，从而将序列混合（sequence mixing）的复杂度降至线性时间，并将解码过程的内存需求降至常数级别。其难点不仅在于“遗忘什么”，更在于如何在不破坏现有关联的前提下，对这种压缩后的记忆进行修改。**增量更新规则（Delta-rule）类模型在写入新值之前会先减去当前的读取值**；而 Kimi Delta Attention (KDA) 则通过“通道级衰减”（channel-wise decay）机制，实现了更精准的遗忘。**然而，这类模型中的主动修改机制通常仅使用一个标量门控（scalar gate）来同时控制两项操作：在 Key（键）侧擦除旧内容，以及在 Value（值）侧写入新内容**。为此，我们提出了 **Gated DeltaNet-2**。该模型在继承了 Gated DeltaNet 和 KDA 的“自适应遗忘”与“通道级衰减”特性的基础上，进一步克服了它们共同的局限性——即擦除与写入操作之间存在的标量耦合（scalar tie）。Gated DeltaNet-2 通过引入通道级的擦除门（erase gate）$\textbf b_t$ 和写入门（write gate）$\textbf w_t$，将这两项功能分离开来；当这两个门控退化为同一个标量时，模型即等同于 KDA；若衰减机制也退化为标量，则模型等同于 Gated DeltaNet。我们推导出了“快速权重更新”（fast-weight update）视角，提出了一种分块式 WY 算法（其中通道级衰减被整合进了非对称的擦除因子中），并设计了一种门控感知的反向传播机制，从而在保持高效并行训练的同时实现了上述功能。在基于 100B 规模 FineWeb-Edu Token 训练、参数量为 1.3B 的条件下，Gated DeltaNet-2 在语言建模、常识推理和信息检索任务中，均展现出了优于 Mamba-2、Gated DeltaNet、KDA 以及 Mamba-3 变体的综合性能。其优势在长上下文“大海捞针”（needle-in-a-haystack）基准测试（RULER）中尤为显著——不仅提升了多键检索（multi-key retrieval）场景下的表现，而且在循环（recurrent）和混合（hybrid）架构模式下均保持了强劲的性能。

## 1.Introduction

Transformer 架构已成为大语言模型的主流骨干架构，原因在于“自注意力”机制使每个 token 都能直接获取其历史信息，且该机制能自然地适配现代加速器上的并行训练。然而，其计算成本仍会随序列长度的增加呈二次方增长。这一成本已成为长上下文训练及高吞吐推理的主要障碍——在这些场景下，模型必须反复处理远超单个注意力头维度（dimension）的历史信息。

线性循环注意力机制（Linear recurrent attention）走出了另一条路径。它用固定大小的循环状态（recurrent state）取代了显式的注意力矩阵，将序列混合过程转化为线性时间的循环计算，其内存占用不会随上下文长度的增加而增长。这种方法的优势显而易见，但其局限性也同样突出：**该状态本质上是一种压缩后的键值（key-value）存储，当上下文很长时，大量关联信息被迫共享同一有限空间，导致精确检索变得困难**。近期的研究通过赋予循环机制更强的控制力（即决定哪些信息得以保留），改进了这种存储方式。Mamba-2 引入了“数据依赖型衰减”（data-dependent decay）来调节内存的有效范围；DeltaNet 则用“增量规则”（delta rule）取代了累加式写入，实现了对当前键（key）所对应关联信息的定向覆盖；Gated DeltaNet 进一步将增量规则与可学习的“衰减门控”（decay gate）相结合，使状态既具备全局遗忘能力，又能进行定向编辑；Kimi Delta Attention (KDA) 则在衰减机制上进行了细化，在键维度（key dimension）上实现了“通道级遗忘”（channel-wise forgetting）。与此同时，Mamba-3 通过指数梯形离散化（exponential-trapezoidal discretization）、复数状态转换（complex-valued state transitions）以及多输入多输出（MIMO）架构，进一步推动了状态空间模型（state-space models）的发展，实现了更强大、更高效的循环计算。这些进展推动了线性循环模型的前行，同时也让基于增量更新规则的存储机制中依然存在的瓶颈变得更加凸显——即在主动编辑过程中，仍仅使用单一标量门控来同时控制旧内容的擦除与新内容的写入。

我们提出了 **Gated DeltaNet-2**，这是一种循环注意力层，它在“增量更新规则”（delta rule）中实现了“擦除”（erase）与“写入”（write）操作的解耦。原有的标量绑定（scalar tie）是一种建模限制，因为擦除和写入操作实际上作用于状态的不同维度。擦除属于“键”（key）侧操作，决定了旧读取状态中哪些坐标分量应被移除；而写入属于“值”（value）侧操作，决定了输入值中哪些坐标分量应被保留并存入状态。Gated DeltaNet-2 保留了 KDA（Key-Decay Attention）中按通道（channel-wise）进行的衰减机制，但将原本绑定的标量增量门（scalar delta gate）替换为两个独立的门控机制：**作用于“键”维度的按通道擦除门，以及作用于“值”维度的按通道写入门**。该模型能够通过衰减机制清除大范围的上下文信息，通过擦除操作移除特定的过时关联，并仅将需要保留的值通道通过写入操作存入状态。当擦除门和写入门绑定为同一个标量时，Gated DeltaNet-2 便等同于 KDA；若衰减机制也绑定为同一个标量，则它进一步退化为 Gated DeltaNet。

这一改动保留了高效的训练路径。通过将累积的通道维度衰减（channel-wise decay）吸收到秩一擦除因子（rank-one erase factors）中，该递归过程可呈现为紧凑的 WY 形式，并具备与高效“增量更新规则”（delta-rule）算子（kernel）相同的高层分块结构。正文中给出了建模方程及分块算法，而算子层面的具体细节则置于补充材料中。

从经验上看，Gated DeltaNet-2 提升了循环注意力机制的前沿水平，在长上下文检索任务中表现尤为突出。在表 3 所示的 RULER“大海捞针”（needle-in-a-haystack）任务中，该模型在上下文长度增加时依然保持稳健；特别是在涉及多键（multi-key）的评估场景中——即模型必须在固定大小的状态空间内区分多个相互竞争的关联信息时——它展现出了极佳的效果。这种优势同样体现在实际应用场景的检索任务中：无论是在纯循环架构还是混合架构下，Gated DeltaNet-2 均呈现出最优的整体检索性能。结合其在语言建模、常识推理及上下文内检索方面的提升，这些结果表明，将“主动记忆编辑”过程进行解耦，能够直接针对固定状态循环机制中的核心瓶颈——即多个压缩关联信息之间的相互干扰——进行有效解决。

## 2.Preliminary

### 2.1 Linear attention as a recurrent state

我们使用一个注意力头，并省略层索引。令 $\textbf q_t,\textbf k_t ∈ \mathbb R^{d_k}$ 和 $\textbf v_t ∈ \mathbb R^{d_v}$ 分别表示位置 $t$ 处的查询、键和值。循环线性注意力层存储一个状态矩阵 $\textbf S_t ∈ \mathbb R^{d_k×d_v}$，并使用查询读取该状态矩阵。

```math
\textbf S_t=\textbf S_{t-1}+\textbf k_t\textbf v^{\top}_t,\quad\textbf o_t=\textbf S^{\top}_t\textbf q_t.\tag{1}
```

这是线性注意力机制的循环形式。将这种循环在长度为 $L$ 的序列上展开，便可得到我们所熟知的因果矩阵形式。

```math
\textbf O=(\textbf Q\textbf K^{\top}\odot\textbf M)\textbf V,\tag{2}
```

其中 $\textbf M$ 为因果掩码（causal mask）。该状态在长度 $L$ 上具有固定大小；并行形式则以矩阵乘法取代了逐个 token 的递归过程。其局限性也同样显而易见：每一次外积运算都会被累加至状态中，且没有任何内容会被移除；因此，旧有的关联会一直保留，直到被后续叠加的内容间接覆盖为止。

**Chunkwise form**。高效的线性循环层在训练过程中采用分块调度。将序列分割成大小为 $C$ 的块。对于第 $n$ 个块，令 $\textbf Q_{[n]}$、$\textbf K_{[n]}$ 和 $\textbf V_{[n]}$ 分别表示查询块、键块和值块，$\textbf S_{[n]}$ 表示该块开始时的状态。部分展开式为：

```math
\textbf S_{[n+1]}=\textbf S_{[n]}+\textbf K^{\top}_{[n]}\textbf V_{[n]},\quad\textbf O_{[n]}=\textbf Q_{[n]}\textbf S_{[n]}+(\textbf Q_{[n]}\textbf K^{\top}_{[n]}\odot\textbf M_C)\textbf V_{[n]}.\tag{3}
```

循环仅在数据块（chunk）之间存在，而数据块内部所有 token 之间的交互均表示为稠密矩阵乘法。在固定 $C$ 值的情况下，这使得计算复杂度随序列长度呈线性增长，且能很好地适配张量核心（tensor cores）。

### 2.2 Forgetting and overwriting

Mamba-2 在每次写入之前都会增加一个与数据相关的标量衰减，

```math
\textbf S_t=\alpha\textbf S_{t-1}+\textbf k_t\textbf v_t^{\top},\quad\alpha_t\in (0,1].\tag{4}
```

这种衰减机制为模型引入了一种全局遗忘操作。若令 $\gamma_t = \prod_{i=1}^t \alpha_i$，则在时刻 $t$ 读取早期的写入内容时，会包含一个 $\gamma_t/\gamma_i$ 的因子。由此可得到一种感知衰减的注意力掩码（attention mask），并能保持公式 3 中所体现的分块结构。

DeltaNet 则赋予状态一个主动编辑操作。在写入 $\textbf v_t$ 之前，模型会读取当前与 $\textbf k_t$ 关联的值，并将其从状态中减去。使用标量步长 $β_t ∈ [0, 1]$，更新过程如下：

```math
\textbf S_t=\textbf S_{t-1}+\beta_t\textbf k_t(\textbf v_t - \textbf S^{\top}_{t-1}\textbf k_t)^{\top}=(\textbf I-\beta_t\textbf k_t\textbf k_t^{\top})\textbf S_{t-1}+\beta_t\textbf k_t\textbf v^{\top}_t.\tag{5}
```

当 $∥\textbf k_t∥_2 = 1$ 时，矩阵 $\textbf k_t\textbf k^⊤_t$ 是一个投影算子；因此，$β_t = 1$ 会覆盖键 $\textbf k_t$ 处的关联，而 $β_t = 0$ 则使其保持不变。在“快速权重”（fast-weight）视角下，公式 5 可被视为针对局部回归损失 $\frac{1}{2}∥\textbf S^⊤\textbf k_t − \textbf v_t∥^2_2$ 所执行的一次在线梯度更新步骤。

Gated DeltaNet 将这两种操作结合​​起来，

```math
\textbf S_t=\alpha_t(\textbf I-\beta_t\textbf k_t\textbf k^{\top}_t)\textbf S_{t-1}+\beta_t\textbf k_t\textbf v^{\top}_t.\tag{6}
```

衰减机制会统一清除状态，而增量规则（delta rule）则用于修改特定的关联。这种分工非常有效；此外，这两种机制在每个注意力头（head）中均表现为标量形式。

KDA 通过将标量 $α_t$ 替换为通道向量 $\textbf α_t ∈ (0, 1]^{d_k}$ 来改进衰减侧。令 $\textbf D_t = Diag(\textbf α_t)$，其更新可以写成如下形式：

```math
\textbf S_t=(\textbf I-\beta_t\textbf k_t\textbf k_t^{\top})\textbf D_t\textbf S_{t-1}+\beta_t\textbf k_t\textbf v_t^{\top}.\tag{7}
```

KDA 允许每个关键通道以各自的速率进行衰减，并保留了 DeltaNet 中基于 WY 形式的高效分块算法。然而，其中的激活门 $\beta_t$ 仍为一个标量；它既控制从读取方向擦除旧内容的程度，也控制写入新数值的量。Gated DeltaNet-2 正是基于这一尚存的局限性而提出的。

## 3.Gated DeltaNet-2

### 3.1  Decoupling erase and write

KDA 通过将衰减机制设为“按通道（channel-wise）”​​的方式，对 Gated DeltaNet 进行了改进；然而，公式 7 中的标量 $\beta_t$ 实际上包含了两个无需保持一致的决策：其中一个决策位于“键（key）”侧，决定了当前读取结果中哪些坐标需要被擦除；另一个决策位于“值（value）”侧，决定了候选值中哪些坐标需要被写入。将这两个决策合并为一个标量，实际上是对更新过程的一种限制，而非 Delta 规则本身所必需的要求。

Gated DeltaNet-2 通过 Gated Delta Rule-2 将两个决策分开。

```math
\textbf e_t=\textbf b_t\odot\textbf k_t,\quad\textbf z_t=\textbf w_t\odot\textbf v_t,\tag{8}
```

其中 $\textbf b_t ∈ [0, 1]^{d_k}$ 为擦除门，$\textbf w_t ∈ [0, 1]^{d_v}$ 为写入门。擦除门对用于读取旧内容的键坐标进行加权，而写入门对要插入的值坐标进行加权。令 $\textbf D_t = Diag(\textbf α_t)$。在进行活动编辑之前应用衰减，得到

```math
\bar{\textbf S}_t=\textbf D_t\textbf S_{t-1},\quad\textbf r_t=\bar{\textbf S}^{\top}_t\textbf e_t,\quad\textbf S_t=\bar{\textbf S}_t+\textbf k_t(\textbf z_t-\textbf r_t)^{\top}.\tag{9}
```

等价地，

```math
\textbf S_t=(\textbf I-\textbf k_t(\textbf b_t\odot\textbf k_t)^{\top})\textbf D_t\textbf S_{t-1}+\textbf k_t(\textbf w_t\odot\textbf v_t)^{\top}.\tag{10}
```

我们将公式 10 称为“门控增量规则-2”（Gated Delta Rule-2）。其输出为 $\textbf o_t = \textbf S_t^\top \textbf q_t$。擦除矩阵的左侧因子仍为 $\textbf k_t$，这保留了增量规则中的写入方向；右侧因子变为 $\textbf b_t \odot \textbf k_t$，使得读取方向具有通道选择性。写入项则变为 $\textbf k_t\textbf z_t^\top$，从而使数值更新也具备了通道选择性。

当 $\textbf b_t = \beta_t\textbf 1_{d_k}$ 且 $\textbf w_t = \beta_t\textbf 1_{d_v}$ 时，Gated Delta Rule-2 可精确还原为 KDA；若进一步令 $\textbf α_t = \alpha_t\textbf 1_{d_k}$，则可还原为 Gated DeltaNet。因此，该模型既保留了已知的标量门控更新形式（将其视为关联子空间），又能在“擦除”与“写入”操作需要不同通道结构时，在这些子空间之外进行学习。

该层生成两个具有独立 token 表示投影的门，

```math
\textbf b_t=\sigma(\textbf W_b\textbf x_t),\quad\textbf w_t=\sigma(\textbf W_w\textbf x_t).\tag{11}
```

对数衰减遵循 Gated DeltaNet 参数化方法，

```math
\textbf g_t=-exp(\textbf a)\odot softplus(\textbf W_f\textbf x_t+\textbf{δ}),\quad\textbf α_t=exp(\textbf g_t).\tag{12}
```

### 3.2 Fast-weight update perspective

<img
  src="https://i-blog.csdnimg.cn/direct/5bdd2ad926554c88a5cd6520dc87f40a.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

我们可以将“门控增量规则-2”（Gated Delta Rule-2）理解为一种针对“快速权重记忆”状态的在线更新机制。该状态 $\textbf S_t$ 存储着瞬时的键值关联。在处理每个 token 时，模型首先构建一个经过衰减的状态 $\bar{\textbf S}_t = \textbf D_t \textbf S_{t-1}$；随后，通过门控擦除方向 $\textbf e_t$ 读取原有内容，并向门控值目标 $\textbf z_t$ 的方向写入修正信息。

更正式地说，式 (9) 是局部在线问题的解。

```math
\textbf S_t=\mathop{argmin}\limits_{\textbf S}\textbf L_t(\textbf S),\quad\textbf L_t(\textbf S)=||\textbf S-\bar{\textbf S}_t||^2_F-2\langle\textbf S^{\top}\textbf k_t,\textbf z_t-\bar{\textbf S}^{\top}_t\textbf e_t\rangle.\tag{13}
```

第一项使新状态接近已衰减的记忆。第二项应用关联编辑，其残差将门控写入目标 $\textbf z_t$ 与沿 $\textbf e_t$ 线从 $\bar{\textbf S}_t$ 读取的内容进行比较。由于

```math
\nabla_{\textbf S}\textbf L_t(\textbf S)=2(\textbf S-\bar{\textbf S})-2\textbf k_t(\textbf z_t-\bar{\textbf S}^{\top}_t\textbf e_t)^{\top},\tag{14}
```

极小化是

```math
\textbf S_t=\bar{\textbf S}_t+\textbf k_t(\textbf z_t-\bar{\textbf S}^{\top}_t\textbf e_t)^{\top},\tag{15}
```

这正是等式 9。

表 1 将此观点与 Mamba-2、Gated DeltaNet、KDA 和 Mamba-3 进行了对比。我们将所有更新统一表述为本文所采用的状态形式，即 $\textbf o_t = \textbf S_t^\top \textbf q_t$。为便于阅读，文中省略了归一化项、核映射、输出门以及值投影门。

对于 Mamba-3 行，我们使用 SISO 指数梯形递推公式。

```math
\tilde{\textbf k}_s=\textbf R^{\top}_{1:s}\textbf k_s,\quad η_t=(1-\lambda_t)\Delta_t\alpha_t,\quad\xi_t=\lambda_t\Delta_t.\tag{16}
```

其中，$\textbf R_{1:s}$ 表示源自复杂 SSM 视角的、与数据相关的累积旋转；在序列起始处，省略了“前一 token”（previous token）项。MIMO 版本将每一次“秩为 1”（rank-one）的写入操作替换为针对 MIMO 秩的求和，同时保持原有的在线（online）形式不变。

比较结果区分了两个系列。Mamba-2 和 Mamba-3 将相关性写入衰减状态。Mamba-3 通过指数梯形输入规则和数据相关的旋转使写入更具表现力，但它不会从状态中减去当前读取值。门控 DeltaNet 和 KDA 则执行残差增量编辑。KDA 将衰减从标量衰减改为通道衰减，同时保持标量残差 $β_t(\textbf v_t − \bar{\textbf S}^⊤_t\textbf k_t)$。门控 DeltaNet-2 则将残差本身更改为

```math
\textbf z_t-\bar{\textbf S}^{\top}\textbf e_t=\textbf w_t\odot\textbf v_t-(\textbf D_t\textbf S_{t-1})^{\top}(\textbf b_t\odot\textbf k_t),\tag{17}
```

这使得用于擦除的坐标与用于写入的坐标相互解耦。

### 3.3 Chunkwise parallel training

现在我们证明门控 Delta 规则-2 与 KDA 保持相同的分块结构。考虑一个分块，并省略分块索引。令

```math
\textbf G_r=\sum^r_{i=1}\textbf g_i,\quad\gamma_r=exp(\textbf G_r),\quad\gamma_0=\textbf 1_{d_k}.\tag{18}
```


通过 $\mathbf{S}_r=\operatorname{Diag}(\boldsymbol{\gamma}_r)\hat{\mathbf{S}}_r$ 定义衰减归一化状态 $\hat{\mathbf{S}}_r$。令 $\hat{\mathbf{S}}_0=\mathbf{S}_{[n]}$，公式 (10) 变为纯非对称 Delta 递归：

```math
\hat{\mathbf{S}}_r=
(\mathbf{I}-\bar{\mathbf{k}}_r\bar{\mathbf{e}}_r^\top)
\hat{\mathbf{S}}_{r-1}
+
\bar{\mathbf{k}}_r\mathbf{z}_r^\top,
\qquad
\bar{\mathbf{k}}_r=\boldsymbol{\gamma}_r^{-1}\odot\mathbf{k}_r,
\qquad
\bar{\mathbf{e}}_r=\boldsymbol{\gamma}_r\odot\mathbf{e}_r.
\tag{19}
```

这种归一化是实现高效形式的关键。逐通道衰减被吸收到每个秩一擦除操作的两个因子中，同时更新仍保持为形如 $\mathbf{I}-\bar{\mathbf{k}}_r\bar{\mathbf{e}}_r^\top$ 的矩阵的乘积。

令 $\mathbf{B}\in\mathbb{R}^{C\times d_k}$ 和 $\mathbf{W}\in\mathbb{R}^{C\times d_v}$ 的各行分别为 $\mathbf{b}_r^\top$ 和 $\mathbf{w}_r^\top$。为了采用紧凑的矩阵表示，令 $\boldsymbol{\gamma}\in\mathbb{R}^{C\times d_k}$ 的各行为 $\boldsymbol{\gamma}_r^\top$。令 $\bar{\mathbf{K}}\in\mathbb{R}^{C\times d_k}$、$\bar{\mathbf{E}}\in\mathbb{R}^{C\times d_k}$ 和 $\mathbf{Z}\in\mathbb{R}^{C\times d_v}$ 的各行分别为 $\bar{\mathbf{k}}_r^\top$、$\bar{\mathbf{e}}_r^\top$ 和 $\mathbf{z}_r^\top$。等价地，

```math
\bar{\mathbf{E}}=
\boldsymbol{\gamma}\odot(\mathbf{B}\odot\mathbf{K}),
\qquad
\mathbf{Z}=\mathbf{W}\odot\mathbf{V}.
\tag{20}
```

定义严格下三角矩阵

```math
\mathbf{T}=
\operatorname{tril}
(\bar{\mathbf{E}}\bar{\mathbf{K}}^\top,-1),
\qquad
\mathbf{A}=(\mathbf{I}+\mathbf{T})^{-1}.
\tag{21}
```math

WY 辅助矩阵为

```math
\mathbf{Y}=\mathbf{A}\bar{\mathbf{E}},
\qquad
\mathbf{U}=\mathbf{A}\mathbf{Z}.
\tag{22}
```

其中，$\mathbf{Y}$ 是擦除侧辅助矩阵，$\mathbf{U}$ 是写入侧辅助矩阵。由于 $\mathbf{T}$ 是对角线为零的三角矩阵，因此可以通过每个分块内部的小规模前向代入求解得到 $\mathbf{A}$。

于是，分块末尾的状态为

```math
\mathbf{S}_{[n+1]}=
\operatorname{Diag}(\boldsymbol{\gamma}_C)\mathbf{S}_{[n]}
+
\mathbf{K}_{\mathrm{tail}}^\top
(\mathbf{U}-\mathbf{Y}\mathbf{S}_{[n]}),
\tag{23}
```

其中，$\mathbf{K}_{\mathrm{tail}}$ 的第 $r$ 行为 $(\boldsymbol{\gamma}_C/\boldsymbol{\gamma}_r)\odot\mathbf{k}_r$。输出分块为

```math
\mathbf{O}_{[n]}
=\mathbf{Q}_{\gamma}\mathbf{S}_{[n]}
+
\mathbf{A}_{qk}
(\mathbf{U}-\mathbf{Y}\mathbf{S}_{[n]}),
\tag{24}
```

其中，$\mathbf{Q}_{\gamma}$ 的第 $r$ 行为 $\boldsymbol{\gamma}_r\odot\mathbf{q}_r$，并且

```math
(\mathbf{A}_{qk})_{rs}=
\mathbf{1}_{r\geq s}
\mathbf{q}_r^\top
\operatorname{Diag}(\boldsymbol{\gamma}_r/\boldsymbol{\gamma}_s)
\mathbf{k}_s.
\tag{25}
```

公式 (23) 和 (24) 与 KDA 的分块公式具有相同的形式。唯一的区别在于 $\mathbf{Y}$ 和 $\mathbf{U}$ 的构造方式。擦除门控通过 $\bar{\mathbf{E}}$ 的第 $r$ 行引入，形式为 $\boldsymbol{\gamma}_r\odot(\mathbf{b}_r\odot\mathbf{k}_r)$。写入门控通过 $\mathbf{Z}$ 的第 $r$ 行引入，形式为 $\mathbf{w}_r\odot\mathbf{v}_r$。其余计算均为固定大小分块上的三角方程求解和稠密矩阵乘法。我们使用 UT 变换 [22]，并通过融合的 Triton kernel [23] 实现这些公式。Kernel 的调度策略和精度选择将在补充材料中介绍。

### 3.4 门控感知反向传播（Gate-aware backward）

反向传播遵循与前向传播相同的分解方式。梯度首先通过输出公式和分块间的状态递归传播，两者均仅涉及 $\mathbf{A}_{qk}$、$\mathbf{K}_{\mathrm{tail}}$、$\mathbf{Y}$ 和 $\mathbf{U}$。唯一新增的梯度计算是通过公式 (22) 和公式 (21) 的向量-雅可比积（Vector-Jacobian Product）。

对于标量门控的 Delta 规则，因子 $\beta_r$ 可以被移到用于累积 $\mathbf{A}$ 梯度的点积之外。然而，这种简化方法对于 Gated Delta Rule-2 不再适用。写入侧包含作用于 Value 通道的独立对角门控，而擦除侧包含作用于 Key 通道的独立对角门控。因此，门控因子必须直接参与梯度累积。令 $\mathbf{B}$ 和 $\mathbf{W}$ 的各行分别为 $\mathbf{b}_r^\top$ 和 $\mathbf{w}_r^\top$，并令 $\boldsymbol{\gamma}$ 表示按行堆叠的累积衰减向量。于是

```math
\mathrm{d}\mathbf{A}
\mathrel{+}=
\mathrm{d}\mathbf{U}\mathbf{Z}^\top,
\qquad
\mathbf{Z}=\mathbf{W}\odot\mathbf{V},
\tag{26}
```

```math
\mathrm{d}\mathbf{A}
\mathrel{+}=
\mathrm{d}\mathbf{Y}\bar{\mathbf{E}}^\top,
\qquad
\bar{\mathbf{E}}=
\boldsymbol{\gamma}\odot(\mathbf{B}\odot\mathbf{K}).
\tag{27}
```

矩阵求逆操作本身具有标准的三角矩阵向量-雅可比积

```math
\mathrm{d}\mathbf{T}=
-\operatorname{tril}
(\mathbf{A}^\top\mathrm{d}\mathbf{A}\mathbf{A}^\top,-1).
\tag{28}
```

在此基础上，$\mathbf{B}$、$\mathbf{W}$、$\mathbf{K}$、$\mathbf{V}$ 以及累积衰减的梯度，可以通过普通的逐元素乘法和反向累积求和得到。这种门控感知的梯度累积是训练 Gated Delta Rule-2 所需的主要数学变化。其余反向传播 kernel 保持与 KDA 相同的矩阵形状，并且可以复用相同的状态和输出向量-雅可比积结构。

### 3.5 Block design and hybrid models

<img
  src="https://i-blog.csdnimg.cn/direct/cc3c144cd90f4656ab7e9bc8cde627a8.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

**Gated DeltaNet-2 token mixer**。Gated DeltaNet-2 在标准的 Transformer 架构模块中被用作循环式 Token 混合器（recurrent token mixer）。图 1（右侧）展示了其模块设计。对于公式 10 中的 Gated Delta Rule-2，$\{\textbf q_t, \textbf k_t, \textbf v_t\}$ 是通过线性投影、短因果卷积（short causal convolution）以及 SiLU 激活函数生成的；其中，$\textbf q_t$ 和 $\textbf k_t$ 经过了 L2 归一化处理，以确保稳定性。另外的分支分别生成了通道维度的衰减系数 $\textbf α_t$、擦除门（erase gate）$\textbf b_t$ 以及写入门（write gate）$\textbf w_t$。循环输出经过 RMS 归一化，与一个独立的 SiLU 输出门相乘，最后被投影回模型维度。在本文中，符号 $\textbf g$ 指代公式 12 中的对数衰减张量（log-decay tensor），而非输出门。在采用分组值头（grouped value heads）的情况下，$\textbf q$、$\textbf k$、对数衰减张量 $\textbf g$ 以及 $\textbf b$ 会在各个值头组（value-head groups）中进行复制，而 $\textbf v$ 和 $\textbf w$ 则保留在值头维度上。

**Model families**。我们训练了循环模型和混合模型。循环模型在标准残差块（residual block）架构下，堆叠了门控 DeltaNet-2（Gated DeltaNet-2）Token 混合器（token mixer）和多层感知机（MLP），从而将公式 10 中定义的固定状态记忆独立出来。混合模型则在循环混合器之后引入了滑动窗口注意力机制（Sliding-Window Attention, SWA），如图 1（左）所示。其重复单元包含门控 DeltaNet-2、MLP、SWA 以及另一个 MLP。门控 DeltaNet-2 负责将长历史信息压缩为固定大小的记忆，而 SWA 则处理精确的局部交互，例如短距离位移、比较和局部检索。得益于固定窗口的设计，该混合模型既保持了序列长度的线性扩展特性，又将注意力缓存（attention cache）限制在一定范围内，遵循了“循环-注意力混合”的设计范式。

## 4.Experiments

<img
  src="https://i-blog.csdnimg.cn/direct/bc93982e0adc483bbbb2b7ddff75b753.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>
