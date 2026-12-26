# Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals

论文链接：https://arxiv.org/pdf/2611.31094

代码链接：https://github.com/NUS-HPC-AI-Lab/LoopRes

## 摘要

 Looped Transformers 通过重复使用同一组层来增加计算量，且无需额外增加参数，从而实现了更强的性能和推理阶段的扩展能力。然而，以往要发挥这种潜力，往往需要从头开始训练，且对于大语言模型（LLM）而言，其带来的性能提升也较为有限。若通过微调（SFT）将现有模型改造为循环结构，成本虽大幅降低，但相比常规 SFT，性能提升依然微乎其微。为此，我们提出了 **LoopRes**——一种高效、可扩展且简洁的方法，能够让循环结构为预训练大语言模型带来显著且稳定的性能提升。**LoopRes 基于“注意力残差”（Attention Residuals）机制，允许每一层在循环过程中直接关注（attend to）先前循环阶段的输出**。由于这些输出均来自同一组层，彼此难以区分，我们为每个循环阶段引入了一个可训练的“循环感知键”（loop-aware key），用于编码其结构身份。为了避免层与层之间产生过于复杂的依赖，**我们限制每一层仅能关注最近的 $W$ 个循环阶段（即“残差窗口”）**，从而强制每个循环阶段都基于近期的循环结果进行增量构建。我们在 3 个模型系列、共 6 款预训练大语言模型以及 9 个基准测试集上进行了验证，结果显示 LoopRes 能够带来显著且稳定的性能提升：在计算量增加至 2 倍的情况下，Qwen3-1.7B-Base 模型的性能较常规 SFT 提升了 29.1%，这一增幅是当前最优基线（state-of-the-art baseline）的两倍以上。这种性能提升在参数量高达 30B 的模型中依然稳健，且在所有测试的模型系列中均表现一致。更重要的是，在 1.7B 到 8B 参数规模下，随着计算量的增加，LoopRes 的性能提升幅度远超常规 SFT；它不仅能达到更高的性能上限，在处理长文本输出时，所需的计算量也更少。这些结果表明，LoopRes 是一种行之有效的循环架构方案，既能实现更强的性能，又能提供更优的推理阶段扩展能力。

## 1.Introduction

<img
  src="https://i-blog.csdnimg.cn/direct/0433f0d4c3e64228aa24d32d3e666c48.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

Looped Transformers 在单次前向传播中多次复用同一组层，从而在不增加参数量的情况下实现了更深层的计算。模型深度取决于循环次数而非层数，这使得“循环”成为一种简便的手段，既能提升模型性能，又能实现推理阶段计算量的扩展。然而，如何将这一潜力转化为大语言模型（LLM）性能的显著且稳定的提升，仍是一个亟待解决的挑战。

一个研究方向是从零开始预训练循环式大语言模型（looped LLMs）。然而，在成本相当的情况下，其带来的收益并不显著，甚至可能产生负面效果。鉴于预训练的高昂成本，这一方向的回报十分有限。

一种更有前景的方法是将预训练大语言模型（LLM）微调为循环结构，从而以远低于预训练的成本，复用模型已习得的能力。如图 2a 所示，尽管这些设计在循环模式上各不相同，但它们都有一个共同点：**将早期循环的输出压缩至一条狭窄的通道中。这限制了后续循环可利用的信息基础，导致性能提升十分有限，未能充分发挥循环结构的潜力**。

一种自然的解决方案是，让每一循环层直接关注（attend to）先前各循环层的输出。注意力残差（Attention Residuals，简称 AttnRes）正是基于这一思路：每一层通过关注之前所有层的输出，来构建自身的输入。然而，AttnRes 最初是为标准 Transformer 架构设计的；在标准架构中，各输入源的内容各不相同，且数量固定。我们的核心洞察在于，循环机制打破了上述两个假设：由于各输入源均来自同一组层的迭代，它们在内容上变得愈发相似，且数量也会随之增加。

这引发了三个问题。(i) **迭代结果相似**。各输出均为同一层级的迭代产物，随着循环层数的加深，它们变得愈发难以区分。(ii) **过早收敛**。在微调过程中，AttnRes 权重会过早收敛；由于键（keys）源自相似的输出，模型在模式固定之前，无法学会区分不同的来源。(iii) **来源不断增加**。每一轮循环都会向完整的注意力窗口中引入新的来源，使得各层级能够通过“捷径”直接关联到更早期的循环，从而跳过中间的循环步骤。

基于上述观察，我们提出了 **Loop Residuals (LoopRes）**。这是一种高效、可扩展且简洁的方法，能够将“循环”（loops）转化为预训练大语言模型（LLM）性能的显著且稳定的提升。LoopRes 在 AttnRes 的基础上进行了两项改进：(i) 为每个源（source）除了原有的内容键（content key）之外，额外分配一个可训练的、感知循环的键（loop-aware key），从而对循环与层之间的结构关系进行编码。由于这些键可以直接参与优化，模型能够在权重收敛之前就学会区分不同的源。(ii) 将每一层的残差范围限制在最近的 $W$ 个循环内。这一机制消除了通往早期循环的“捷径”，强制每个循环都基于近期的循环进行增量构建，同时也限制了计算开销。

在涵盖 3 个模型系列、6 个预训练大语言模型（LLM）以及 9 个数学和代码基准测试中，LoopRes 均实现了显著且稳健的性能提升。以 Qwen3-1.7B-Base 模型为例，在 2 倍计算量下，LoopRes 的平均得分较 SFT（监督微调）提升了 29.1%，这一增幅是当前最优（SOTA）基准方案的两倍以上；且随着循环（loop）层级的加深，性能增益持续增长。这种提升效果具有普适性：在 Qwen3 系列的更大规模模型（4B、8B、30B-A3B）以及来自不同模型系列的 Qwen3.5 和 Llama3.2 上，LoopRes 均带来了 10.0% 至 37.8% 的性能提升。值得注意的是，基于 4B 规模底座模型的 LoopRes，其表现甚至超过了基于 8B 规模底座模型的 SFT，这表明“循环”机制能够有效弥补模型规模上的差距，使较小模型达到更大模型的性能水平。

更重要的是，LoopRes 在推理阶段展现出更优的扩展性：随着计算资源的增加，其性能得分的提升斜率比 SFT（有监督微调）更为陡峭（模型规模从 17 亿参数扩展至 80 亿参数时尤为明显）。因此，它能够达到更高的性能上限，显著超越了 SFT 所能取得的最佳成绩。同时，在处理长文本输出时，LoopRes 表现得更为高效，能够以更低的计算成本达到同样的性能水平。这些结果共同表明，“循环深度”（loop depth）可作为推理阶段扩展大语言模型（LLM）的一个维度，从而在模型推理及训练后阶段的部署中带来助益。我们希望 LoopRes 能成为一个简单且有效的基石，助力大语言模型沿这一维度实现扩展。

<img
  src="https://i-blog.csdnimg.cn/direct/eec624aadddc40b68f4015d11f8bdedb.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

## 2.Realizing the Promise of Looping

### 2.1 Preliminaries

<img
  src="https://i-blog.csdnimg.cn/direct/1cf51c8384e24c5994a3995b038178d4.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

**Looped language models**。我们采用了 Huginn 的循环架构（如图 4 所示），并基于预训练大语言模型（LLM）构建该架构，具体做法是将模型的各层划分为三个连续的部分：前奏（prelude）、核心（core）和尾声（coda）。前奏部分在词嵌入（token embeddings）上运行一次，生成 $\textbf p$；随后，核心部分运行 $L$ 次——我们将每一次运行称为一个“循环”，并用索引 $t \in \{1, \dots, L\}$ 来标识；尾声部分则在第 $L$ 次循环的输出基础上运行一次，用于预测下一个 token。模型通过在这一预测结果上计算交叉熵损失（cross-entropy loss）进行微调。

**Attention Residuals**。标准的 Transformer 模型将残差流输入到每个子层。注意力残差（AttnRes）则用学习到的输入替换残差流。在块式架构中，各层被分组为块，每个子层接收一组源变量 $\mathcal S$ 作为输入：嵌入向量、所有已完成块的输出之和以及当前块的部分和。AttnRes使用 softmax 注意力机制对这些源变量进行加权，子层的输入被表示为：

```math
\textbf x=\sum_{s\in\mathcal S}\alpha_s\textbf v_s,\quad\alpha_s=\frac{exp(\textbf q^{\top}\textbf k_s)}{\sum_{s'\in\mathcal S}exp(\textbf q^{\top}\textbf k_{s'})},\tag{1}
```

其中 $\textbf q$ 是子层中一个可学习的查询向量（初始化为零），$\textbf v_s$ 是源向量，而 $\textbf k_s = \text{RMSNorm}(\textbf v_s)$ 则是其对应的键向量。我们将 $\textbf k_s$ 称为“内容键”，因为它由源向量导出，并使得权重能够依赖于具体内容。

## 2.2  Applying Attention Residuals to Loops

我们仅在循环模型的核心部分应用 AttnRes，而前奏和尾声部分则保留标准的残差流。在核心部分内，我们将各层划分为 $B$ 个模块。我们用 $\textbf b^{(t)}_i$ 表示第 $t$ 次循环中第 $i$ 个模块的输出，并用 $\textbf u^{(t)}_i$ 表示第 $i$ 个模块内的累积部分和。那么，第 $t$ 次循环中第 $i$ 个模块内的一个子层，其输入为：

```math
\mathcal S^{(t)}_i=\{\textbf p,\underbrace{\textbf b^{(1)}_B,...,\textbf b^{(t-1)}_B}_{\text{previous loops}},\underbrace{\textbf b^{(t)}_1,...,\textbf b^{(t)}_{i-1},\textbf u^{(t)}_i}_{loop~t}\},\tag{2}
```

其中 $\textbf p$ 为前置处理（prelude）的输出。每个子层均根据公式 1，利用各自的查询（query）从这些来源构建其输入；在每一轮循环中，该子层都会使用其专属的查询。第 t 轮循环的输出也是以同样方式构建的，同样使用了其专属的查询。

### 2.3 Challenges of Looping with Attention Residuals

<img
  src="https://i-blog.csdnimg.cn/direct/9b0e2fa229dd48b8b57f412ea26c398c.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

**Similar iterates**。如图 3a 所示，同一数据块所产生的各次迭代结果彼此之间非常相似，而与来自其他数据块的结果则差异显著。由于内容键（content keys）源自这些数据，相似的迭代结果会获得相近的评分。在经过三次循环后，图 3b 中的输出查询能够清晰地将两个数据块区分开来，但同一数据块内部的各次迭代结果却难以分辨。当循环次数增加到七次时（如图 3d 所示），情况进一步恶化，许多迭代结果的评分趋于一致，几乎无法区分。

**Early convergence**。如图 3c 所示，查询范数（query norm）在微调的前三分之一阶段内便已达到其最终值的大部分，随后趋于平稳。我们推测，这使得模型在很大程度上固定了其早期的连接模式，因为内容键（content keys）仅能通过隐状态（hidden states）发生间接改变。

**Growing sources**。源集合会随着每一轮循环而扩大，AttnRes 能够关注到其中所有的元素，因此各层可以跳过中间的循环。如图 3e 所示，经过各轮循环的路径权重从三轮循环时的 33.7% 降至七轮循环时的 0.05%；此外，概率最高的路径从未触及后续的循环，这表明更深层的循环并未带来多少有效的深度。

### 2.4 LoopRes

基于上述分析，我们提出了 **LoopRes**——一种高效、可扩展且简洁的方法，能够通过“循环”（loop）机制，为预训练大语言模型（LLM）带来显著且稳定的性能提升。如图 2c 所示，LoopRes 在保留 AttnRes 中“依赖于输入”的机制基础上，引入了两项改进：(i) 为每个源（source）分配一个“循环感知键”（loop-aware key）以及原有的内容键（content key），从而明确了每次迭代的身份标识；(ii) 将每一层的残差窗口限制在最近的 $W$ 次循环内，从而在循环不断深入的过程中，有效控制了源的数量。图 9 给出了 PyTorch 风格的伪代码。

**Loop-aware keys**。我们为每个源分配一个循环感知键 $\textbf k^{loop}_s$，以及其内容键 $\textbf k_s = RMSNorm(\textbf v_s)$：每个循环的每个块都是一个可训练向量，初始值为 $\mathcal N(0, \textbf I)$。每个子层使用这两个键进行两次查询，公式 1 中的输入权重变为：

```math
\alpha_s=\frac{exp(\textbf q^{loop\top}\textbf k^{loop}_s+\textbf q^{\top}\textbf k_s)}{\sum_{s'\in\mathcal S}exp(\textbf q^{loop\top}\textbf k^{loop}_{s'}+\textbf q^{\top}\textbf k_{s'})},\tag{3}
```

其中 $\textbf q^{loop}$ 为循环感知的查询（loop-aware query），$\textbf q$ 为内容查询（content query）；两者初始值均设为零，从而使每个子层在处理其来源时，最初赋予各来源的权重是均匀的。

内容键（content key）决定了各源信息与当前 token 的相关程度，而循环感知键（loop-aware key）则带来了两方面益处：(i) 它对循环结构进行了编码，通过坐标区分同一层中的不同迭代步骤；(ii) 它可被直接优化，从而使得连接模式不再仅仅依赖于隐状态（hidden states）来进行调整。

**Residual window**。LoopRes 将残差来源限定在最近的 $W$ 个循环所构成的窗口内。这样做有三点益处：(i) 它防止各层跳跃至较早的循环，强制每个循环都基于最近的循环进行构建。(ii) 它避免了在残差来源不断累积的过程中，softmax 机制导致当前循环的权重被过度压缩。(iii) 它将每个输入的残差来源数量限制在 $(W + 1)B + 1$ 个以内，从而将计算、内存和通信开销控制在 $W$ 个循环的范围内。

**Efficiency**。对公式 3 的一种简单实现方式是：先加载所有的查询（query）和键（key），再为每个子层计算并写入加权和。借鉴 FlashAttention 的设计，我们将这些步骤融合为一个单一的 Triton kernel；在该实现中，每个源数据仅需从高带宽内存（HBM）加载一次，且最终仅将计算结果写回内存，从而显著降低了 I/O 开销和峰值内存占用。

## 3.Experiments
