# KIMI K3: OPEN FRONTIER INTELLIGENCE

论文链接：https://arxiv.org/pdf/2607.24653

代码链接：

## 摘要

我们推出了 Kimi K3，这是一款拥有 2.8T 参数的“混合专家模型”（MoE），其激活参数量为 104B，具备原生视觉能力，并支持 100 万 token 的上下文窗口。Kimi K3 基于 **Kimi Delta Attention** 和 **Attention Residuals** 构建，有效改善了信息在序列长度和模型深度上的流动。结合 **Stable LatentMoE** ——该机制能针对每个 token 从 896 个专家中精准激活 16 个——以及经过优化的训练策略与数据配方，Kimi K3 的整体扩展效率较 Kimi K2 提升了约 2.5 倍。在后训练（post-training）阶段，模型强化了在通用任务、智能体（agentic）任务、编程任务以及不同推理深度需求下的表现，从而实现了组合泛化能力和稳健的长程执行能力。在 2.8T 参数规模下，Kimi K3 得益于多项基础设施创新：针对 Kimi Delta 注意力的算法与系统协同设计、实现完美负载均衡的专家并行训练（配合高效内存管理）、支持持久化 rollout 和沙箱状态的百万 token 级智能体强化学习，以及部署层面的创新。广泛的评估表明，Kimi K3 在长程编程、智能体任务、知识储备、逻辑推理及视觉任务等方面均达到了前沿水平。尽管其整体性能相较于 Claude Fable 5 和 GPT-5.6 Sol 等顶尖闭源模型仍有差距，但在我们评估体系所涵盖的其他开源及闭源模型中，Kimi K3 的表现始终处于领先地位。我们现已公开 Kimi K3 的完整模型权重，旨在促进后续研究，并加速前沿智能技术的广泛部署与应用。

## 1.介绍

<img
  src="https://i-blog.csdnimg.cn/direct/6d5cc1f159ad474f8af2089638664aa6.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

在大语言模型（LLM）的发展历程中，长期以来，“扩展”（scaling）主要指在模型部署前投入更多的计算资源，即利用更多数据训练规模更大的模型。随着推理模型的兴起，“推理时计算”（test-time computation）已成为扩展的第二个维度：OpenAI 的 o 系列模型通过强化学习和推理时计算来实现扩展；Anthropic 的“扩展思维”（extended-thinking）模型则分配自适应的思维预算，并将推理过程与工具使用相结合；DeepSeek-R1 和 Kimi K1.5 的实践表明，大规模强化学习能够激发强预训练模型展现出复杂的推理行为；而 Kimi K2.5 Agent Swarm 则进一步将推理时扩展从“序列式推理”拓展到了“并行智能体协作”。这些进展使“推理时扩展”成为前沿研究的核心焦点。然而，尽管开源模型生态在第二个扩展维度上发展迅速，但在第一个维度（预训练规模）上的进展却相对缓慢：近期许多模型仍处于 1T 参数量级或仅略高于此。随着愈发复杂的推理方法和基于智能体的强化学习技术被应用于规模相近的预训练基座，开源领域的发展面临着“趋同”的风险，而与最顶尖的闭源系统之间的差距却在不断拉大。在 Kimi K3 中，我们致力于在上述两个扩展维度上同时向最前沿迈进：一方面，将预训练基座扩展至前所未有的 3T 参数量级；另一方面，在 100 万（1M）上下文长度下，全面强化学习、推理深度以及长程交互能力。

我们推出了 **Kimi K3**——一款原生多模态“专家混合”（Mixture-of-Experts, MoE）模型。该模型总参数量达 2.8T，激活参数量为 104B，支持高达 100 万 token 的上下文窗口。其架构实现了信息流在序列长度、网络深度和模型宽度三个维度上的扩展。Kimi Delta Attention (KDA) 机制实现了高效的长序列信息融合，并通过周期性交替嵌入的门控 MLA（Gated MLA）层，确保了全局交互能力。Attention Residuals (AttnRes) 机制则允许每一层选择性地关注之前所有层的表征。Stable LatentMoE 将路由专家空间扩展至 896 个专家（每个 token 激活其中 16 个），同时结合归一化（Normalization）、SiTU-GLU 以及分位数平衡（Quantile Balancing）技术，确保了模型在极高稀疏度下的优化稳定性。得益于这些架构创新，配合精细化的数据处理与训练策略，Kimi K3 的整体扩展效率较 Kimi K2 提升了约 2.5 倍。

我们将这一预训练基础与专门针对“100万上下文规模下的推理时扩展（test-time scaling）”而设计的后训练阶段相结合。Kimi K3 经历了强化学习训练，涵盖了长程编程、通用智能体、通用推理及知识类任务，且每一类任务都涉及不同难度的推理深度。训练环境包括：可验证的搜索与专业知识工作、软件工程与内核优化、结合视觉感知与工具调用的多模态推理、持续型智能体工作流、Web 开发，以及自主执行任务。这些环境旨在训练模型形成一套“推理—行动—观察—验证—调整”的通用循环；在此过程中，模型往往需要进行成百上千次工具调用，并处理累计达数百万个 Token 的上下文信息。通过“多教师在线策略蒸馏（multi-teacher on-policy distillation）”技术，针对特定领域和不同推理深度而优化的策略被整合进了一个统一的模型之中。

实现这一范式需要一套能够随架构复杂度、模型规模及轨迹长度同步扩展的基础设施。针对 KDA 的系统协同设计，我们开发了融合算子（fused kernels）、KDA 上下文并行（Context Parallelism）以及感知状态的前缀缓存（state-aware prefix caching）技术，从而在单设备内、多设备间以及跨请求层面实现 KDA 的高效运行。在 2.8T 参数规模的混合专家模型（MoE）预训练中，MoonEP 框架通过静态计算形态和零拷贝通信，实现了专家执行的完美负载均衡；同时，内存高效训练技术与多模态编码器优化，确保了在有限内存约束下维持高资源利用率。针对百万级 Token 规模的智能体强化学习（Agentic RL），我们的一体化系统结合了部分轨迹回放（partial rollouts）、外部 KV 缓存保留、自适应限流以及支持断点恢复的微型虚拟机（microVM）沙箱，有效维护了模型与环境的长期状态。最后，通过专用算子以及感知缓存与资源预算的集群调度机制，我们将上述创新成果转化为可预测的生产级服务能力。

由此构建的模型开辟了开放领域的新前沿。在涵盖长周期编程、智能体（Agent）、知识、推理及视觉任务的各项基准测试中，Kimi K3 总体上仅次于最强的闭源系统——Claude Fable 5 和 GPT-5.6 Sol——但在我们评估体系中的其他所有开源及闭源模型面前，它均保持领先，如图 1 所示。

我们的贡献总结如下：
- **Pre-training at the open frontier**。我们训练了一个参数量达 2.8T 的原生多模态 MoE 模型，该模型在运行时激活参数量为 104B，并支持 100 万 token 的上下文窗口。通过 KDA、AttnRes、Stable LatentMoE 以及经过优化的数据和训练方案，该模型整体扩展效率较 Kimi K2 提升了约 2.5 倍。
- **Reinforcement learning for multi-effort test-time scaling**。我们在通用、智能体及编程等领域，针对不同推理投入程度开展强化学习，随后将由此获得的能力整合至一个统一模型中。
-  **Infrastructure for multi-trillion-parameter, million-token intelligence**。我们介绍了 KDA 系统协同设计；面向 2.8 万亿参数 MoE 预训练的 MoonEP 及内存高效型基础设施；一种支持“可恢复沙盒”的协同部署强化学习（RL）系统，适用于包含百万级 Token 的智能体轨迹；以及更多基础设施方面的创新。
- **An open frontier mode**。我们发布了 Kimi K3 模型的完整权重，旨在让前沿智能可用于研究、部署及进一步的创新。

## 2.Model Architecture

<img
  src="https://i-blog.csdnimg.cn/direct/468dad31782044b48d6e4c7240dd91d0.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

Kimi K3 架构旨在从三个互补的维度——序列长度、网络深度和模型宽度——来扩展信息流。在序列维度上，混合注意力机制（Hybrid Attention）在每个模块中结合了三层 Kimi Delta Attention (KDA) 和一层门控 MLA（Gated MLA），在实现长上下文 Token 融合的同时，保留了具有高容量的选择性注意力机制（§2.1）。在深度维度上，注意力残差（Attention Residuals，简称 AttnRes）使每个模块能够从嵌入层、当前模块以及之前的模块中选择性地提取表征，从而将信息访问范围扩展到了传统的顺序残差累积之外（§2.2）。在宽度维度上，每个注意力层之后都衔接了一个“稳定潜在混合专家模型”（Stable LatentMoE）层，用于执行稀疏通道混合；对于每个 Token，该机制会从 896 个专家中动态路由并激活其中的 16 个（§2.3）。在原生视觉处理方面，MoonViT-V2 负责对图像和视频进行编码，并通过一个轻量级投影器（Projector）将生成的视觉特征映射到共享的嵌入空间中，供后续主干网络处理（§2.4）。结合“逐头 Muon”（Per-Head Muon，§2.5），这些组件共同构成了一个统一的架构，实现了跨 Token、跨层和跨通道的信息流扩展。配合精细化的训练策略与数据方案，该架构的整体扩展效率较 Kimi K2 提升了约 2.5 倍。图 2 展示了该架构的概览。

### 2.1 Hybrid Attention

Kimi K3 采用了一种分层混合的注意力机制，结合了 KDA 与门控 MLA（Gated MLA）。每个模块包含 3 层 KDA 和 1 层门控 MLA，混合比例为 3:1。这种结构在整个主干网络中重复出现。下文将分别介绍这两种注意力机制。此外，在主干网络的末端还额外设置了一层门控 MLA，以确保最后一层始终执行全局注意力操作。

#### 2.1.1 Kimi Delta Attention

<img
  src="https://i-blog.csdnimg.cn/direct/603ce50a93424e30a0dc2386624435ad.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

**KDA 在“增量规则”（delta-rule）递归的基础上，引入了“通道级遗忘门”**。设隐藏状态序列为 $\textbf x_t \in \mathbb{R}^d$，其中 $t$ 表示 token 的位置，$d$ 为模型的隐藏维度。为清晰起见，我们首先以单个注意力头为例进行说明：设 query 向量和 key 向量为 $\textbf q_t, \textbf k_t \in \mathbb{R}^{d_k}$，value 向量为 $\textbf v_t \in \mathbb{R}^{d_v}$，递归状态为 $\textbf S_t \in \mathbb{R}^{d_k \times d_v}$。KDA 在执行“增量规则”更新之前，先应用了通道级的衰减（decay）：

```math
\textbf S_t=(\textbf I-\beta_t\textbf k_t\textbf k^{\top}_t)Diag(\textbf{α}_t)\textbf S_{t-1}+\beta_t\textbf k_t\textbf v^{\top}_t,\quad\tilde{\textbf o}_t=\textbf S^{\top}_t\textbf q_t.\tag{1}
```

其中，$\textbf α_t ∈ (0, 1)^{d_k}$ 是通道级单步保留因子，$β_t ∈ (0, 1)$ 控制增量规则写入强度。与 Kimi Linear 类似，KDA 将每个注意力头参数化为

```math
\begin{array}{cc}
\textbf q^h_t,\textbf k^h_t=L_2Norm\left(Swish\left(ShortConv\left(\textbf W^h_{q/k}\textbf x_t\right)\right)\right)\in\mathbb R^{d_k},\\
\textbf v^h_t=Swish\left(ShortConv\left(\textbf W^h_v\textbf x_t\right)\right)\in\mathbb R^{d_v},\\
\beta^h_t=Sigmoid(\textbf W^h_{\beta}\textbf x_t)\in(0,1),\\
\textbf z^{h}_t=\textbf W^{↑}_{\alpha}\textbf W^↓_{\alpha}\textbf x_t+\textbf b^h_{\alpha}\in\mathbb R^{d_k}.
\end{array}\tag{2}
```

查询（query）、键（key）和值（value）的投影过程采用短卷积（ShortConv）并随后施加 Swish 激活函数；其中，查询和键还会通过 L2 范数归一化（L2Norm）进行进一步处理。低秩投影与各头特定的偏置项 $\textbf b^h_{\alpha} \in \mathbb{R}^{d_k}$ 相结合，为每个键通道生成细粒度的衰减对数几率（decay logit）$\textbf z^h_{t}$。在下文所述的分块（chunkwise）形式之后，引入了从 $\textbf z^h_{t}$ 到 $\textbf α^h_{t}$ 的下界映射。

**Chunkwise parallel form**。继 Kimi Linear 之后，KDA 在分块（chunk）之间采用循环（recurrent）机制，而在每个分块内部则采用并行（parallel）机制。对于分块大小 $C$，令 $\textbf X_{[t]}$ 表示第 $t$ 个分块中各 Token 向量的堆叠（其中 $\textbf X ∈ \{\textbf Q, \textbf K, \textbf V, \textbf O, \textbf U, \textbf W\}$）。矩阵 $\textbf S_{[t]} ∈ \mathbb R^{d_k×d_v}$ 表示进入第 $t$ 个分块的循环状态。对于位置 $1 ≤ i ≤ j ≤ C$，定义通道维度的累积衰减（channel-wise cumulative decay）如下：

```math
\gamma^{i\rightarrow j}_{[t]}:=\prod^j_{r=i}\alpha^r_{[t]},\quad\gamma^t_{[t]}:=\gamma^{1\rightarrow r}_{[t]}.\tag{3}
```

与 Kimi Linear 类似，$\mathbf\Gamma^{1→C}_{[t]} ∈ \mathbb R^{C×d_k}$ 将 $γ^1_{[t]}, . . . , γ^C_{[t]}$ 按行堆叠。UT 变换生成 $\textbf U_{[t]}$ 和 $\textbf W_{[t]}$，由此我们定义伪值项 $\tilde{\textbf V}_{[t]}:= \textbf U_{[t]} − \textbf W_{[t]}\textbf S_{[t]}$。给定输入状态 $\textbf S_{[t]}$，块 $t$ 中的所有输出并行计算如下：

```math
\begin{array}{cc}
\textbf A_{[t]}=Tril\left[(\textbf Q_{[t]}\odot\mathbf\Gamma^{1\rightarrow C}_{[t]})(\textbf K_{[t]}/\mathbf\Gamma^{1\rightarrow C}_{[t]})^{\top}\right]\\
\textbf O_{[t]}=\underbrace{(\mathbf\Gamma^{1\rightarrow C}_{[t]}\odot\textbf Q_{[t]})\textbf S_{[t]}}_{inter-chunk}+\underbrace{\textbf A_{[t]}\tilde{\textbf V}_{[t]}}_{intra-chunk}.
\end{array}\tag{4}
```

对于矩阵 $\textbf M$，$\text{Tril}(\textbf M)$ 将所有严格上三角部分的元素置零，并保留下三角部分的元素（包括对角线）。这种掩码机制在数据块（chunk）内部强制实现了因果交互；保留对角线的原因在于，每个输出都需要读取当前词元（token）更新后的状态。$\textbf O_{[t]}$ 中的第一项包含了来自先前数据块的信息，而第二项则涵盖了当前数据块内部的交互。关于 UT 变换以及分块形式（chunkwise form）的完整推导，请参阅 Kimi Linear 相关资料。

**Lower-bounded decay**。公式 4 通过累积衰减的倒数 $1/\mathbf{\Gamma}^{1 \to C}_{[t]}$，对每个分块（chunk）中的键（keys）进行重缩放。由于 $\mathbf{\Gamma}^{1 \to C}_{[t]}$ 是多个取值于 $(0, 1)$ 之间的保留因子（retention factors）的乘积，其倒数可能会无限增长，从而在有限精度计算中引发数值溢出。Kimi Linear 通过在对数空间内计算相对衰减，并将每个分块进一步划分为 16 个 token 大小的“子块”（tiles），从而有效控制了数值范围。在此基础上，非对角线位置的子块可以直接通过 Tensor Core 上的稠密矩阵乘法进行计算。相比之下，对角线位置的子块仍需进行显式的位置对（position-pair）计算，这构成了分块内部的主要计算瓶颈。

Kimi K3 通过改变从衰减对数几率（decay logits）$\textbf z^h_{t}$ 到逐步对数衰减（per-step log-decay）$\textbf g^h_{t}$ 的映射方式，解决了这一瓶颈。参考 GDN 和 Mamba-2 的做法，Kimi Linear 采用负 Softplus 映射，即 $\textbf g^h_{t} = -e^{A_h} \text{Softplus}(\textbf z^h_{t}) \in (-\infty, 0)^{d_k}$；而 Kimi K3 则改用一种经过缩放的 Sigmoid 函数，从而为对数衰减设定了下界：

```math
\begin{array}{cc}
\textbf g^h_t=g_{min}Sigmoid(e^{A_h}\textbf z^h_t)\in(g_{min},0)^{d_k},\\
\mathbf{\alpha}^h_t=exp(\textbf g^h_t)\in(e^{g_{min}},1)^{d_k},
\end{array}\tag{5}
```

其中 $A_h$ 是每个注意力头（head）可学习的对数尺度（log-scale）参数，而 $g_{\min} = -5$ 为固定值。我们将 $A_h$ 初始化为 0，并将每个偏置项 $\textbf b^h_{\alpha}$ 的初始化方式设为与文献 [64, 24, 140] 一致。在 $g_{\min} = -5$ 的设定下，每个保留因子（retention factor）均满足 $\alpha^h_{t,j} > e^{-5} \approx 6.7 \times 10^{-3}$；同时，在 16 个 token 组成的区块（tile）内，累积对数衰减值处于 $(-80, 0)$ 区间内。因此，相应的倒数重缩放因子（reciprocal rescaling factor）小于 $e^{80}$，仍处于 BF16 格式的动态范围内。这一有限的取值范围使得对角区块和非对角区块均可采用稠密（dense）的 Tensor Core 矩阵乘法进行计算，从而消除了针对位置对（position-pair）的特殊对角路径处理。这种参数化方式与先前研究 [98, 27, 92] 中提出的“具有下界的循环门控”（lower-bounded recurrence gates）密切相关。图 3 展示了衰减参数化的变化及其对计算的影响。

**Full-rank gate**。最后，Kimi K3 将 KDA 的输出门（output gate）从 Kimi Linear 中所采用的低秩参数化形式，更改为一种依赖于输入的满秩投影。在对循环输出应用逐头（head-wise）RMSNorm 之后，KDA 引入了依赖于数据的输出门控机制：

```math
\textbf y_t=\textbf W_o[Sigmoid(\textbf W_g\textbf x_t)\odot RMSNorm(\tilde{\textbf o}_t)]\tag{6}
```

#### 2.1.2 Gated MLA

DeepSeek-V2 中引入的多头潜在注意力（Multi-head Latent Attention，简称 MLA）将每个 Token 的键值（Key-Value）表示压缩为一个低维潜在向量 $\textbf c_t = \textbf W_c\textbf x_t$。MLA 不再缓存完整的、针对各个注意力头的键和值，而是仅缓存 $\textbf c_t$，并在注意力计算过程中通过学习到的“上投影”（up-projection）操作来重构出内容键和值。这种分解方式在减少 KV 缓存占用空间的同时，依然保留了全局的 Token 间注意力机制。MLA 随后被 Kimi K2 和 Kimi K2.5 采用；而在 Kimi K3 中，该机制也被保留在周期性的全局注意力层里。

与 Kimi K2 和 Kimi K2.5 不同，Kimi K3 采用了 Kimi Linear 的混合架构设计，并在所有 MLA 层中应用了“无位置编码”（NoPE）机制。因此，其 Query（查询）和 Key（键）向量中不再包含显式的位置编码。**架构中的 KDA 层负责执行对位置敏感且具备“近因感知”（recency-aware）能力的序列混合，而 MLA 层则实现无约束的全局内容交互**。这种分离设计还带来了一个优势：在扩展上下文长度时，无需修改位置编码参数（例如，无需重新调整 RoPE 的频率基数或应用 YaRN 等技术）。

此外，Kimi K3 在 MLA 的基础上增加了一个输入相关的、通道级满秩的输出门。令 $\tilde{\textbf o}_t$ 表示位置 $t$ 处的未门控 MLA 输出；门控输出为：

```math
\textbf y_t=\textbf W_o[Sigmoid(\textbf W_g\textbf x_t)\odot\tilde{\textbf o}_t].\tag{7}
```

门控投影 $\textbf W_g$ 满秩，这与 KDA 在 Kimi K3 中所采用的新参数化方式相契合。该门控机制允许每个 Token 对从全局注意力机制中读取的通道进行调节。

**为了修正 [99] 中指出的 Flash Attention 存在的偏差舍入误差，我们在训练过程中将注意力输出保持为 FP32 格式**。这一做法使输出分块（output tile）在片上的占用空间增加了一倍；因此，我们重新设计了训练算子（kernel），使其与 KV 暂存缓冲区（KV staging buffers）而非查询分块（query tile）在执行上重叠。此举释放了共享内存（shared memory），从而支持更深度的 KV 流水线，并提升了训练吞吐量。

### 2.2 Attention Residuals

标准的残差连接将之前的所有信息压缩至深度方向上的单一状态 $\textbf h_l$ 中——这种“瓶颈”结构与循环神经网络（RNN）在时间维度上的处理方式如出一辙。在序列建模领域，Transformer 用注意力机制取代了循环结构，使得每个位置都能根据数据本身，以特定的权重有选择地访问之前的所有位置。注意力残差（AttnRes）将这一思路应用于深度维度：每一层不再是均匀地累积之前各层的信息，而是有选择地从之前的所有层中提取表征。

**Full Attention Residuals**。对于每一层 $l$，我们定义一个该层特有的、可学习的伪查询（pseudo-query）$\textbf q_l = \textbf w_l \in \mathbb{R}^d$，以及键（keys）和值（values）

```math
\textbf k_i=\textbf v_i =\begin{cases}
\textbf h_1, & i=0\\
f_i(\textbf h_i) & 1\le i\le l-1
\end{cases}\tag{8}
```

其中 $f_i(\textbf h_i)$ 是第 $i$ 层的输出，$\textbf h_1$ 为词嵌入（token embedding）。注意力权重基于 softmax 核 $\phi(\textbf q, \textbf k) = \exp(\textbf q^\top \text{RMSNorm}(\textbf k))$ 计算；其中，RMSNorm 的作用是防止输出数值较大的层在权重分配中占据主导地位。

```math
\alpha_{i\to l}=\frac{\phi(\textbf q_l,\textbf k_i)}{\sum^{l-1}_{j=0}\phi(\textbf q_l,\textbf k_j)},\quad\textbf h_l=\sum^{l-1}_{i=0}\alpha_{i\to l}\odot\textbf v_i.\tag{9}
```

由于网络深度适中（L < 100），这种完整形式所涉及的 $O(L^2d)$ 算术运算量是可以接受的；其主要实际开销在于 $O(Ld)$ 的内存占用（若采用流水线并行，还包括各阶段间的通信开销），即需要保留所有层的输出结果。

**Block Attention Residuals**。为了降低这种开销，我们将 $L$ 层划分为 $N$ 个块，每个块包含 $S = L/N$ 层。在块 $n$（层索引为 $\mathcal B_n$）内，层输出通过求和简化为单个表示，即 $\textbf b_n = \sum_{j∈\mathcal B_n}f_j(\textbf h_j)$，其中 $\textbf b^i_n$ 表示该块前 $i$ 层的部分和；我们设置 $\textbf b_0 = \textbf h_1$，以便始终将词嵌入作为源包含。跨块，仅对 $N$ 个块级表示应用完全注意力机制：对于块 $n$ 中的第 $i$ 层，值矩阵为

```math
\textbf V=\begin{cases}
[\textbf b_0,\textbf b_1,...,\textbf b_{n-1}]^{\top} & if~i=1~\text{(first layer of block n)}\\
[\textbf b_0,\textbf b_1,...,\textbf b_{n-1},\textbf b^{i-1}_n]^{\top} & if~i\ge 2~\text{(subsequent layers)}
\end{cases}\tag{10}
```

其中键（keys）和注意力权重（attention weights）遵循公式 8 和公式 9。最终输出层会对所有 $N$ 个块（block）的表征进行聚合。在“块注意力残差”（Block AttnRes）机制下，内存和通信开销从 $O(Ld)$ 降至 $O(Nd)$；同时，这种块结构还限定了推理阶段的状态，使得块间的并行计算结果能够通过在线 Softmax 与块内的序列化部分和（partial sums）进行更有效的融合，从而显著降低了推理耗时。

根据经验，取 $N \approx 8$ 即可在不同模型规模下获得大部分收益；以 Kimi K3 为例，我们将模型层划分为 8 个区块（每个区块包含 12 层），若计入嵌入层（embedding layer），则最终会形成一个不完整的区块，总计 9 个区块。

### 2.3 Stable LatentMoE

扩大专家库规模并增加活跃专家数量，能够拓展专家专业化的覆盖范围；但在传统的混合专家模型（MoE）中，每个被选中的专家都会接收完整的 $d$ 维 Token 表示，导致通信量和专家权重相关的数据流量随路由数量的增加而增长。**LatentMoE 通过将“完整模型宽度”与“路由专家宽度”解耦**，使得这种扩展变得切实可行：共享专家保留全宽度路径以执行通用变换，而专门的路由专家则在维度为 $\ell$ 的紧凑潜在空间（latent space）中进行运算。得益于此，Kimi K3 能够将通道混合（channel mixing）扩展至 896 个路由专家，且每个 Token 对应 16 个活跃专家，实现了 56 倍的稀疏度。

这种极端的稀疏性加剧了原始设计中存在的两种失效模式。首先，路由路径将 $\textbf W^\downarrow$（一个带门控的多分支专家前馈网络）与 $\textbf W^\uparrow$ 组合在一起，形成了相当于近四个连续矩阵乘法的链式结构。这种病态结构，叠加 2.8T 参数的规模，导致路由分支内的激活值发生“爆炸”。其次，对近 $10^3$ 个专家进行负载均衡，已超出了现有“无需辅助损失（auxiliary-loss-free）”的偏置更新机制所能保持稳定的适用范围。**Stable LatentMoE 通过三个组件解决了上述两种失效模式**：（1）在向上投影（up-projection）之前引入 RMSNorm，（2）采用 Sigmoid Tanh 单元 GLU（SiTU-GLU）来抑制激活值爆炸，以及（3）利用分位数平衡（Quantile Balancing, QB）来实现负载均衡。

如图 2 所示，该层遵循 DeepSeekMoE 的共享专家和路由专家组织结构。对于 $\textbf x ∈ \mathbb R^d$，共享专家直接处理 $\textbf x$，而路由路径将其投影到 $\textbf z = \textbf W^↓\textbf x ∈ \mathbb R^ℓ$，将 $\textbf z$ 分发给选定的专家，并通过 $\textbf W^↑$ 将它们的加权聚合映射回 $\mathbb R^d$：

```math
\begin{array}{cc}
\textbf u=\sum_{i\in\mathcal T_k(\textbf x)}p_iE^{routed}_i(\textbf W^↓\textbf x),\\
\textbf y=\sum^{N_s}_{j=1}E^{shared}_j(\textbf x)+\textbf W^↑RMSNorm(\textbf u).
\end{array}\tag{11}
```

其中，$\textbf u ∈\mathbb R^ℓ$ 是聚合后的路由表征；$E^{shared}_j: \mathbb R^d → \mathbb R^d$ 和 $E^{routed}_i: \mathbb R^ℓ → \mathbb R^ℓ$ 分别是共享专家前馈网络和路由专家前馈网络；$p_i$ 是由下文“分位数平衡”（Quantile Balancing）规则所定义的路由权重。Kimi K3 在每一层中均将全宽度共享专家的数量固定为 $N_s = 2$。

#### 2.3.1 Normalized LatentMoE

原始的 LatentMoE 直接将 $\textbf W^\uparrow$ 作用于聚合后的路由表征 $\textbf u$；由于所选专家及其路由权重的不同，$\textbf u$ 的尺度可能会发生变化。如公式 11 所示，Kimi K3 在专家聚合与上投影（up-projection）之间引入了 RMSNorm。这种归一化处理降低了路由分支对尺度变化的敏感度，使其在与全维度共享分支合并前更加稳定。除了稳定训练过程外，这一额外的 RMSNorm 还能持续改善验证损失（validation loss）并在下游基准测试中取得更好的表现。

#### 2.3.2 Sigmoid Tanh Unit GLU

<img
  src="https://i-blog.csdnimg.cn/direct/7ff630b86eec4631ac0b3dcb34eb903c.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

门控线性单元（Gated Linear Units，简称 GLU）通过一个经 Sigmoid 激活的“门”来调节线性数值分支，其计算方式为 $\text{Sigmoid}(\textbf W_g\textbf x) \odot\textbf W_u\textbf x$。SwiGLU 将其中的 Sigmoid 门替换为 $\text{Swish}(\textbf x) = \textbf x \cdot \text{Sigmoid}(\textbf x)$，在 Transformer 模型中展现出了优异的实证表现。此后，SwiGLU 成为大语言模型中广泛采用的前馈网络（FFN）设计，但对其为何如此有效的全面解释目前尚无定论。

然而，SwiGLU 中的两个相乘因子均无上界，因此当坐标值同时较大时，可能会产生异常的激活值，并增加在低精度运算中发生溢出的风险。原始 GLU 中的 Sigmoid 门控机制虽然避免了门控值的无界增长，却未能保留 Swish 激活函数在正值区间所呈现出的近似线性特性。这促使人们寻求一种既能抑制大数值增长，又能保持 SwiGLU 在局部及正值区间响应特征的激活函数。近期也有其他研究探讨了针对这一权衡问题的不同参数化方案。

为满足这些要求，我们提出了 Sigmoid Tanh 单元 GLU（SiTU-GLU）。SiTU-GLU 将平滑截断函数 $\text{softcap}(x, \beta) = \beta \tanh(x/\beta)$ 应用于 Swish 门控机制中的线性因子，并独立地应用于上分支（up branch）：

```math
SiTU-GLU(\textbf x)=\left[\beta_1tanh\left(\frac{\textbf W_g\textbf x}{\beta_1}\right)\odot Sigmoid(\textbf W_g\textbf x)\right]\odot\left[\beta_2tanh\left(\frac{\textbf W_u\textbf x}{\beta_2}\right)\right],\tag{12}
```

对于 Kimi K3，我们将“软上限”（soft-cap）超参数设置为：门控分支（gate branch）的 $\beta_1 = 4$，上行分支（up branch）的 $\beta_2 = 25$。经过缩放的 $\tanh$ 函数在原点附近近似呈线性，而在数值较大时则受到边界限制；这使得 SiTU-GLU 既能保留 SwiGLU 的局部响应特性，又能对乘积中的各项因素进行有效控制。图 4 展示了 GLU、SwiGLU 和 SiTU-GLU 在同一截面上的分支定义及标量响应对比。

§ B 给出了局部展开、极限情形、形式化输出界限，以及与硬截断（hard clamping）的对比。

#### 2.3.3 Quantile Balancing

<img
  src="https://i-blog.csdnimg.cn/direct/1c714d405fbc4a9da8f85f35099cf64e.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

与 auxiliary-loss-based 的路由不同，Kimi K3 采用 auxiliary-loss-free 的路由。负载均衡是通过在用于 Top-k 选择的路由器得分中添加专家特定的偏差 $b_j$ 来实现的。对于 token $\textbf x_i$，路由器计算 $\textbf s_i = Sigmoid(\textbf W_r\textbf x_i)$ 并应用

```math
\mathcal T_i=argtop_k(\textbf s_i+\textbf b),\quad p_{i,j}=\frac{s_{i,j}}{\sum_{r\in\mathcal T_i}s_{i,r}},\quad j\in\mathcal T_i.\tag{13}
```

由于在 $p_{i,j}$ 中省略了 $\textbf b$，它能够在不改变混合权重或路由模块基于梯度的优化过程的前提下，对任务分发进行调节。原始方法采用固定步长规则 $b_{j}^{(t+1)} = b_{j}^{(t)} + \gamma\text{sign}(\bar{\ell} - \ell_{j}^{(t)})$ 来更新 $\textbf b$；其中，参数 $\gamma$ 在“缓慢适应”与“负载震荡”之间起到了权衡作用。随着 LatentMoE 将每层的路由专家池规模扩大至 896 个，保持负载均衡变得更具挑战性。负载不均衡会拖慢专家并行训练的速度，并可能导致部分专家无法得到充分训练。

**为解决这一局限性，我们引入了“分位数平衡”（Quantile Balancing，简称 QB）方法**。该方法根据与目标负载相对应的路由分数分位数来设定每个专家的偏置（bias）。假设在一个训练批次中，共有 $m$ 个 Token 通过 Top-k 选择机制被分配给 $n$ 个专家，那么每个专家的目标负载即为 $q := mk/n$ 个 Token。QB 方法仅需一次前向传播（forward pass）即可推导出下一时刻的偏置。在路由过程中，将原本的 Top-k 选择替换为基于“偏置后分数” $\textbf s_i + \textbf b^{(t)}$ 的 Top-(k+1) 选择：其中前 $k$ 项对应实际的路由分配结果，而第 $k+1$ 项则构成了阈值 $\alpha^{(t)}_i$——即某个专家若要进入 Token $i$ 的 Top-k 集合，其分数必须超过该阈值。通过直接从 Top-(k+1) 路由过程中获取该阈值，我们无需再额外计算 Token 维度的分位数。随后，我们设定每个专家的偏置，以确保专家 $j$ 能够获得其目标负载：在阈值固定的前提下，若采用候选偏置 $\hat b^{(t+1)}_j$，则分配给专家 $j$ 的 Token 数量为

```math
\sum^m_{i=1}\textbf 1\left[s_{i+j}+\hat b^{(t+1)}_j>\alpha^{(t)}_i\right],
```

该量关于阈值 $-b_j^{(t+1)}$ 单调递减。假设不存在相等值，将此计数设为 $q$，则 $-b_j^{(t+1)}$ 即为第 $(q+1)$ 大的间隔 $s_{i,j} - \alpha_i^{(t)}$，从而使得恰好有 $q$ 个间隔高于该阈值。由于 $q/m = k/n$，这对应于所有 token 上间隔分布的 $(1 - k/n)$ 分位数，由此导出了 QB 更新规则。

```math
\begin{array}{cc}
\hat b^{(t+1)}_j\leftarrow - quantile_{1-k/n}\left(\textbf s_{:,j}-\textbf{α}^{(t)}\right),\\
\textbf b^{(t+1)}\leftarrow\hat{\textbf b}^{(t+1)}-mean\left(\hat{\textbf b}^{(t+1)}\right)\textbf 1.
\end{array}\tag{14}
```

通过从原始得分 $s_{i,j}$ 中减去带有偏置的阈值 $\alpha^{(t)}_i$，旧的偏置仅通过这些阈值影响更新过程；公式的第二行则剔除了一项公共偏移量，该操作不会改变“Top-k”选择的结果。为确保因果性，更新仅在下一步生效——即某个批次（batch）在进行路由分配时，所依据的偏置绝不会来自该批次自身。图 5 展示了 $m=8$、$n=4$ 且 $k=1$ 的情形，其中每个专家（expert）分配到的目标负载均为 $q=2$。在推理阶段，最终偏置会被固定。关于均衡分配的推导过程，请参阅附录 C。

**Histogram estimation**。在大规模训练场景下，公式 (14) 中的分位数涉及整个全局批次（global batch）；由于其中的“边际值”（margins）数量可达数百万，且分布在不同的计算节点（ranks）和梯度累积步骤（accumulation steps）中，因此在训练过程中收集所有这些值以计算精确分位数是不可行的。我们转而采用另一种方法：通过每个专家（expert）对应的边际值直方图来获取其分位数——即通过一次“全归约”（all-reduce）操作，将各计算节点上的直方图分桶计数（bin counts）进行汇总，进而从汇总后的计数中还原出分位数。由于计数具有可加性，无论 Token 如何切分，该直方图都能准确反映整个全局批次的分布情况；因此，该估计值能够近似代表整个批次的分位数（误差取决于分桶的宽度），且每个专家仅需通信几百个分桶的计数数据。我们在实际应用中正是采用了这种直方图估计方法；关于该方法及其误差界限的详细说明，请参阅附录 D。

### 2.4 Native Vision

<img
  src="https://i-blog.csdnimg.cn/direct/8387dfcff1614b37bb8077949bb3e851.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

Kimi K3 具备原生多模态能力：文本、图像和视频均由统一的共享主干网络在同一上下文内进行处理，无需后续的模态对齐阶段。这种设计构成了第 1 节所述“长周期、视觉闭环行为”的架构基础。渲染输出结果及其对应的生成代码共存于同一个 Token 序列中；模型既能编写代码，又能查看运行结果的截图或视频帧，并据此对视觉产物（如用户界面、图形、视频等）进行迭代优化，整个过程无需在不同模型间进行任务交接。

**MoonViT-V2**。与 Kimi K2.5 的一个关键区别在于，我们通过“预测下一个词”（next-token prediction）任务，从零开始训练了 Kimi K3 的视觉编码器——MoonViT-V2。以往的做法（包括 Kimi K2.5）通常会利用对比学习预训练模型（如 SigLIP）来初始化视觉编码器，其前提是预训练的视觉知识能为模型提供一个良好的起点。我们之所以摒弃这一做法，主要是为了确保训练的稳定性。当将预训练的编码器接入大语言模型（LLM）进行联合优化时，训练过程往往变得不稳定：使用 SigLIP 初始化的 MoonViT-3D 在训练中表现出持续偏高的梯度范数，且频繁出现梯度激增；而 MoonViT-V2 在整个训练过程中则始终保持稳定（见图 6）。此外，采用“预测下一个词”任务进行训练，使得编码器的表征能够直接由语言建模目标来塑造，而非受限于对比损失函数——对比损失往往更侧重于全局语义，却容易忽略细粒度的文本及结构线索。值得注意的是，我们发现 MoonViT-V2 在各项视觉评估指标上均能与基于 SigLIP 初始化的基线模型持平；这表明，对于大规模多模态语言模型而言，对比预训练并非初始化视觉编码器的必要条件。

**Architecture**。该训练方案基于一套视觉通路，其设计遵循了 Kimi K2.5 的整体架构：视觉输入首先由 MoonViT-V2 进行编码，随后通过一个轻量级的多层感知机（MLP）投影模块映射至大语言模型（LLM）中。MoonViT-V2 是一个包含 27 层结构的视觉 Transformer（Vision Transformer），参数量约为 0.4B；它采用了 RMSNorm 归一化技术，并移除了线性投影和注意力投影中的所有偏置项（bias terms）——这种设计进一步增强了上述“从零开始”（from-scratch）优化过程的稳定性。参考 MoonViT-3D 的设计，该模型对图像和视频采用完全共享参数的处理方式：注意力机制被分解为帧内空间维度和帧间时间维度两个部分，同时通过时间维度池化（temporal pooling）进一步压缩了时间轴上的 Token。在投影之前，模型执行了一次 2×2 下采样的“像素重排”（pixel-shuffle）操作，将视觉 Token 的数量减少至原来的四分之一；这使得模型能够在 100 万（1M）Token 的上下文窗口内，处理分辨率高达 3584×3584 像素的输入数据。

### 2.5 Per-Head Muon

继 Kimi K2 之后，Kimi K3 采用 Muon 作为其矩阵参数的优化器。针对注意力投影（attention projections），我们将其进一步细化为“逐头”（per-head）变体：我们不再对完整的 Q、K 和 V 投影矩阵应用 Newton–Schulz 正交化，而是沿“头”（head）维度对它们的动量矩阵进行划分，并对每个“头”对应的分块分别进行正交化。其核心直觉在于：全矩阵正交化将所有“头”视为一个耦合的整体，这会导致梯度或动量尺度较大的“头”主导共享的更新方向，而尺度较小的“头”则无法获得充分归一化的更新；相比之下，“逐头”正交化能够使各“头”之间的更新尺度趋于​​均衡。在实践中，这种设计实现了各“头”之间更平衡的学习动态，并在更大规模的训练中提升了稳定性。此外，它还略微降低了优化器的开销，因为对较小的“逐头”分块执行 Newton–Schulz 迭代，其计算成本低于对完整的投影矩阵进行迭代。

## 3.Pre-Training

### 3.1 Pre-Training Data

Kimi K3 在经过精心筛选的语料库上进行预训练，该语料库涵盖了网络文本、代码、数学和知识这四大核心文本领域，并结合了大规模视觉语料库。视觉数据涵盖了图像描述、图文混排文档、OCR（光学字符识别）、感知数据、视频数据以及视觉编码数据。我们的数据处理流程是在 Kimi K2 所用流程的基础上构建，并经由 Kimi K2.5 进一步优化完善而成。

**Text data**。我们通过基于规则的启发式方法、基于分类器的质量评分以及去重处理，对各个领域的数据进行筛选；各领域的采样率则由针对较小模型开展的消融实验确定。参考 Kimi K2 的改写方案，我们对知识类和数学类语料进行了改写：采用风格与视角多样化的提示词，进行分块自回归生成，并对照源文档对生成内容进行保真度验证。

**Vision data**。该视觉语料库遵循 Kimi K2.5 的分类体系，整合了开源数据集与自研的数据处理流程，涵盖了筛选、合成及去重等环节。在训练过程中，系统采用绝对坐标与归一化坐标（[0, 1] 区间）双重监督机制，从而实现精确且对分辨率具有鲁棒性的定位能力。除了传统的“文本-图像”配对数据外，我们还大幅扩展了程序化多模态数据，将代码片段与其对应的渲染视觉内容进行关联，覆盖了 SVG、3D 资产、网页、游戏以及 CAD 图纸等多个特定领域。

### 3.2 Scaling Law

<img
  src="https://i-blog.csdnimg.cn/direct/904d2c22629748608de2790627a6051d.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

<img
  src="https://i-blog.csdnimg.cn/direct/1fce7deaec94457cb46507212cd7f459.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

综上所述，前文所述的架构、数据及训练方面的改进，共同构成了我们全新的模型系列。由于这些调整改变了最优训练方案，我们开展了专门的“缩放定律”（scaling-law）研究，旨在重新调优关键超参数，包括批次大小（batch size）、学习率、每个参数对应的 Token 数量（TPP）以及模型形态。在独立的分布外（OOD）验证集上的评估结果显示（见图 7），这些改进综合起来，使整体缩放效率较 Kimi K2 提升了约 2.5 倍。表 1 详细对比了 Kimi K2 与 Kimi K3 的架构，重点展示了促成这一提升的结构性变化。

我们的缩放定律（scaling-law）研究结果始终表明，**余弦衰减（cosine decay）优于“预热-稳定-衰减”（Warmup Stable Decay，简称 WSD）策略**；因此，我们将余弦衰减选定为默认的学习率调度方案。我们在固定最小学习率的前提下，对余弦衰减和 WSD 进行了对比。尽管既往研究指出 WSD 的表现可以与余弦衰减持平甚至更胜一筹，但我们发现，这两种调度方案在各自的最优超参数上存在显著差异。即便在模型规模和训练 Token 总量完全相同的情况下，它们的最优峰值学习率和批次大小（batch size）也大相径庭。因此，若使用同一套超参数来比较这两种方案，可能会导致结果产生偏差——即偏向于那些与该超参数集更为契合的方案。为确保比较的公平性，我们针对每种调度方案分别进行了独立的缩放定律搜索。结果显示，在各自的最优超参数配置下，余弦衰减始终能实现比 WSD 更低的最终损失（loss）。

### 3.3 Training Recipe

Kimi K3 采用了一种原生多模态训练策略：从训练伊始，语言与视觉模态便进行联合优化，而非通过后续的对齐阶段将视觉编码器“嫁接”到预训练语言模型上。在这种范式下，视觉 Token 与文本 Token 在统一的“预测下一个 Token”目标中交错排列，使得共享的主干网络从一开始就能学习到统一的多模态表征。

我们使用 Per-Head Muon 优化器（见第 2.5 节）并结合 Kimi K2 中引入的权重裁剪（weight-clipping）机制来优化模型，同时采用 QB（见第 2.3.3 节）来实现 MoE 的负载均衡。我们使用余弦学习率调度策略，并包含 1% 的线性预热（linear warmup）阶段。整个训练过程中，权重衰减（weight decay）均设为 0.1。

我们的预训练始于 8k token 的上下文长度，随后在后续训练阶段将其扩展至 64k token。

### 3.4 Long-Context Extension

**Positional encoding**。Kimi K3 采用“无显式位置编码”（NoPE）方案，通过 KDA 的循环门控与衰减机制，以隐式方式对位置信息进行编码。因此，该模型无需对位置编码进行任何调整（如 RoPE 的重缩放或插值），即可直接外推至 1M token 的上下文长度。

**Long-context data**。源自自然环境的长篇文档和视频中，往往包含大量低质量内容，例如近乎重复的数据、二进制数据块、截断的文件、视频片段，以及无效的机器生成日志。因此，我们通过一套专门的数据清洗流程进行处理：该流程结合了精确去重与模糊去重，针对视频内容辅以基于帧的感知哈希（perceptual hashing），并辅以启发式规则、基于分类器的质量过滤以及结构有效性验证。由于真正长且连贯的文档和视频相较于短文本更为稀缺，我们对其进行了上采样（upsampling）处理，以确保在模型训练的后续阶段（cooldown phase），长上下文分布不会被大量的短序列所淹没。然而，仅凭长度本身并不能赋予模型处理长距离依赖的能力。为解决这一问题，我们通过对多模态文档及子任务进行精心的重排与拼接，合成出额外的长上下文数据；在这些数据中，模型必须关注分布在整个 1M token 上下文中的分散信息，才能完成其中嵌入的任务。这种方法能够使注意力机制在预期的尺度上得到有效训练，并防止其退化为仅关注局部模式。

**Progressive context extension**。Kimi K3 支持高达 100 万 token 的上下文窗口。我们通过在训练过程中循序渐进地扩展上下文窗口来实现这一目标，具体采用了四个阶段的训练方案：在预训练阶段，窗口从 8K token 扩展至 64K token；在收尾（cooldown）阶段，则从 256K token 扩展至 100 万 token。通过将高昂的长序列计算集中在总训练预算的一小部分内，我们既保证了训练方案的经济性，又使模型能够逐步适应日益增长的长程依赖关系。第 5.1.2 节介绍了针对 KDA 层所采用的序列维度划分方法，该方法使得百万 token 规模的训练变得切实可行。

## 4.Post-Training

### 4.1 Method

我们的训练后流程遵循三阶段范式：首先通过监督微调（SFT）初始化智能体的基准能力；接着利用强化学习（RL）培养在推理投入程度各异的特定领域专家；最后，通过“多教师在线策略蒸馏”（MOPD）技术，将这些特定领域的策略整合进单一模型中。

#### 4.1.1 Supervised Fine-Tuning

SFT（有监督微调）阶段为后续的 RL（强化学习）阶段构建了高质量的“冷启动”策略。在既往 Kimi 模型 SFT 流程的基础上，我们进一步扩展了 Kimi K3 的 SFT 数据集，显著拓宽了其对复杂智能体（Agent）任务的覆盖范围。具体而言，我们利用此前 Kimi 系列中针对特定领域优化的模型来合成数据轨迹，并辅以多阶段验证及“人在回路”（human-in-the-loop）的标注流程。为了以统一的方式表征这些复杂的智能体轨迹，我们采用基于 XTML（可扩展标记语言，eXtensible Token Markup Language；详见附录F）的对话模板对所有数据进行了序列化处理。通过上述步骤，我们构建了一个大规模指令数据集，使 Kimi K3 在长程智能体任务场景中具备了自适应推理、精准工具调用以及稳健执行的能力。此外，**我们从 SFT 阶段开始引入了量化感知训练（QAT），其中权重采用 MXFP4 格式，激活值则采用MXFP8格式**（详见第4.1.4节）。

#### 4.1.2 Reinforcement Learning

<img
  src="https://i-blog.csdnimg.cn/direct/a10ef134db4446e48da4a4577a933117.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

虽然有监督微调（SFT）为“冷启动”奠定了坚实基础，但强化学习（RL）对于释放更高阶的推理与执行能力至关重要。我们并未针对特定任务训练专门的强化学习模型，而是将强化学习扩展至三大广泛领域——每个领域都涵盖了多种子任务——并针对每个领域，在不同的“推理 effort 水平”下分别训练出一个专家模型。这三大领域包括：(i) **通用任务**，涵盖通用经验、视觉、推理、忠实度、搜索能力以及知识型工作任务；(ii) **通用智能体**，涵盖长周期辅助任务、深度研究以及段落级写作；(iii) **编程智能体**，涵盖软件工程（SWE）、编程经验、核心系统任务及Web开发。如图 8 所示，增加强化学习的计算量（FLOPs）能够持续提升模型在知识、推理、视觉、通用智能体及编程等方面的各项能力。通过将这三大领域专家与三种推理投入水平（低、高、最大）进行组合，我们最终得到了总计九个专家模型。

**Algorithm**。为了缓解长周期任务中愈发严重的长尾延迟问题，我们扩展了同步强化学习（RL）框架中的“部分采样”（partial rollout）机制。在每次迭代的采样阶段，我们针对 $N$ 个提示词（prompt）分别采样 $K$ 个生成结果，从而维持 $N × K$ 条轨迹的活跃工作负载。我们无需等待所有采样轨迹全部结束，而是在完成比例为 $λ ∈ (0, 1)$ 的轨迹（即 $λNK$ 条）时，便暂停当前的生成阶段；这使得策略优化过程无需受限于执行缓慢的“拖后腿”任务（stragglers）即可启动。被暂停的采样轨迹会被加入队列，并在下一次迭代开始时优先恢复执行——这一过程由我们的沙箱基础设施（见第 5.3.2 节）提供支持。一旦某个提示词对应的全部 $K$ 个响应生成完毕，它们便会立即被送入策略优化环节，该环节遵循 Kimi K2.5 所采用的算法。在这种部分采样机制下，单条长周期轨迹自然会跨越多个迭代周期，从而引入数据滞后（data staleness）问题，这可能会威胁到训练的稳定性。我们的策略优化算法通过一种“逐 Token 正则化”（per-token regularization）手段，从本质上容忍了这种极端的“离线策略”（off-policy）环境。通过将策略更新限制在局部邻域内，这种正则化机制使算法能够稳健地处理高度滞后的数据，并维持训练的稳定性。

**Reasoning Effort RL**。为了在最大化 Token 使用效率的同时精细调节推理投入，我们在强化学习（RL）过程中引入了一种针对单个问题的预算控制机制。我们为每个问题 $x$ 设定一个初始 Token 预算 $b_0(x)$（该值基于冷启动模型估算得出）；若某条轨迹的总 Token 消耗量 $T(y)$ 超过了设定的阈值 $\tau \cdot b_0(x)$，则将该轨迹的任务奖赏重置为 $-1$。对于通用任务，$T(y)$ 指的是“思考”阶段所消耗的 Token 数量；而对于智能体（Agent）任务，$T(y)$ 则涵盖了累计输出的 Token 总量，包括推理过程记录以及工具调用参数。训练过程采用基于预算乘数 $\tau$ 的分阶段课程学习策略：首先，我们设定一个较大的 $\tau$ 来训练“最大预算”版本模型，同时仍保留预算上限，以防止模型过度思考；随后，通过逐步减小 $\tau$ 的值，训练出分别对应高 effort 和低 effort 的专家模型。$\tau$ 的具体调整由人工参与指导，并根据不同领域进行配置。最终，我们将这些不同推理 effort 水平的专家模型所生成的轨迹汇总起来，用于有监督微调（SFT）以及多教师在线策略蒸馏（multi-teacher on-policy distillation）。

**Agentic Generative Reward Model**。针对无法直接验证的通用任务，我们采用了一种“智能体生成式奖赏模型”（Agentic Generative Reward Model, GRM），并沿用了 Kimi K2.5 中所采用的、基于二元比较的“锦标赛式”群体奖赏机制。除了具备增强判断能力的通用智能体特性外，该“智能体裁判”还必须遵循一套强制性流程：(1) 阅读任务结果、产出物或文本输出；(2) 制定评分标准（rubric）；(3) 依据该标准对各候选输出进行评分；(4) 将评分结果记录在评分表中。为缓解因追求更长输出而导致的“奖励作弊”（reward hacking）现象，我们引入了基于“预算”的输出长度控制机制（类似于前述针对推理投入的控制方式）：设定一个由冷启动模型估算出的初始长度 $\ell_0$ 以及一个乘数 $\sigma$；若候选输出的长度超过了 $\sigma \cdot \ell_0$，则该候选输出在二元比较中将自动被判定为失败。

#### 4.1.3 Multi-Teacher On-Policy Distillation

我们采用“多教师在线策略蒸馏”（Multi-Teacher On-Policy Distillation，简称 MOPD）方法，将这些针对特定领域且对应不同推理 effort 程度的能力整合到一个统一的模型中。在训练过程中，对于给定的领域 $d$ 以及采样得到的推理 effort 程度 $e ∈ \{low, high, max\}$，优化过程由九个专家模型中对应的教师模型 $π^{(d,e)}_{teacher}$ 进行引导。给定输入查询 $x$ 和前缀回复 $y_{<t}$，教师模型 $π^{(d,e)}_{teacher}$ 与学生模型 $π_θ$ 之间在 token $y_t$ 上的 OPD 奖赏定义如下：

```math
r^d_{opd}(y_t|e,x,y_{\lt t})=clip\left(sg\left(log\frac{\pi^{(d,e)}_{teacher}(y_t|x,y_{\lt t})}{\pi_{\theta}(y_t|e,x,y_{\lt t})}\right),-R_{max},R_{max}\right),\tag{15}
```

其中，$\text{sg}(\cdot)$ 表示停止梯度（stop-gradient）算子，$R_{\max} > 0$ 是一个截断阈值，用于限制极端优势（advantage）信号，从而稳定强化学习（RL）训练。这种稠密奖赏信号能够无缝集成到我们的强化学习框架中，并自然地支持基础设施层面的优化，例如针对长时程任务的“部分展开”（partial rollout）训练。尽管我们也尝试过更细粒度的 Top-k 蒸馏目标，但在我们的实验设定下，并未观察到其在收敛速度或最终性能方面有明显优势。

#### 4.1.4 Deployment-Aware Post-Training

**MXFP4 Quantization-Aware Post-Training**。为了在部署阶段降低内存占用和推理成本，我们将 MoE 专家权重（它们占据了模型参数内存的主要部分）量化为 MXFP4 格式，并将激活值的计算设为 MXFP8 精度；而所有非专家组件（包括注意力投影、潜在 MoE 投影、共享专家以及 MoE 路由模块）则保持在更高精度。我们在整个后训练阶段（涵盖有监督微调 SFT 和强化学习 RL）均采用量化感知训练（QAT），使模型能够适应由量化带来的精度损失。在强化学习阶段，采样（rollout）与训练过程采用相同的量化方案，从而消除了训练与推理之间的不一致性。

**Draft Model Fine-Tuning**。对于部署复杂的、具备长程规划能力的智能体模型而言，优化推理效率至关重要。Kimi K3 在预训练阶段引入了一个多 token 预测（Multi-Token Prediction, MTP）层，该层结构与模型的主干模块（backbone block）相呼应。由于 EAGLE-3 的草稿模型（draft model）由单个解码器层构成，且其结构与上述 MTP 层相匹配，因此我们通过微调预训练好的 MTP 层，将其转化为 EAGLE-3 风格的草稿模型。在此过程中，目标模型（target model）保持冻结，仅对草稿层及其特征融合投影（feature-fusion projection）进行更新。遵循 EAGLE-3 的训练测试协议，在训练阶段，草稿模型会进行七步展开（unrolled for seven steps）；除第一步外（此时尚无法获取最新位置的目标侧特征），后续步骤均使用草稿模型自身在先前步骤中的输出作为输入，这与推理阶段的循环草稿生成过程（recurrent drafting procedure）完全一致。

该输入草稿融合了目标模型中低、中、高三个层级的特征，这些特征分别取自第 1 个、第 4 个以及最后一个 AttnRes 模块的输出（见第 2.2 节）。这些特征被拼接在一起，并通过一个无偏置矩阵 $\textbf W_{E3}$ 映射至隐藏层维度。该矩阵初始化为 $[\textbf 0 \ \textbf 0 \ \textbf I]$，从而确保在初始化阶段，融合后的表征与高层特征 $\textbf h_h$（即 MTP 层预训练时所用的输入）保持一致；而在微调过程中，模型会逐渐学会将低层和中层特征纳入其中。

投机解码的加速效果取决于“无损投机采样”下每个 token 的接受率，即 $\sum_{x \in\mathcal V} \min(p(x), q(x))$，其中 $p$ 和 $q$ 分别代表目标模型和草稿模型对下一个 token 的概率分布。由于在草稿模型容量有限的情况下，最小化传统的 KL 散度代理目标并不能保证该接受率达到最大，因此我们直接优化基于似然的 LK 损失（即接受率的负对数）。

```math
\mathcal L_{LK}=-log\sum_{v\in\mathcal V}min(p(x),q(x)),\tag{16}
```

其中 $p$ 和 $q$ 在温度参数为 1 时进行计算，且不包含辅助性的真实标签（ground-truth）交叉熵项。草稿模型（draft model）的微调过程遵循训练后量化感知训练（QAT）的配置（见第 4.1.4 节）：MoE 专家权重采用 MXFP4 精度，其输入激活值采用 MXFP8 精度，而其他非专家模块则保持在更高精度。

### 4.2 RL Task Synthesis and Agentic Environments

我们强化学习（RL）框架的有效性，在很大程度上依赖于丰富、多样且可稳健验证的环境。为了支持针对复杂长程任务的可扩展训练，我们设计了一系列专门的“白盒”环境以及任务合成范式。

#### 4.2.1  Unified White-Box RL Environment

使用单一固定的智能体框架（agent harness）进行训练，可能会导致模型过度拟合于特定的工具模式、系统提示词、上下文管理机制或交互协议。为解决这一问题，我们开发了一种统一的“白盒”强化学习（RL）环境。在该环境中，智能体框架被抽象为一组可配置、可组合的模块，涵盖了工具接口、系统提示词、上下文管理策略、技能、记忆、子智能体及其他组件。通过对这些模块进行灵活配置与组合，该环境既能实例化 Kimi Code、Claude Code、Codex、OpenClaw 和 Hermes 等主流智能体框架，也能构建出全新的框架。在强化学习训练过程中，我们针对不同的任务组动态构建各类框架配置，使 Kimi K3 能够接触到这些模块的多样化组合，而非局限于某一种特定框架的既定范式。这种抽象方式同样能够轻松支持跨多种任务领域的强化学习，为训练更具通用性的智能体奠定了可扩展的基础。

#### 4.2.2 Knowledge-Graph-Guided Task Synthesis

<img
  src="https://i-blog.csdnimg.cn/direct/0a69801a3ae349fb81c0665204ada368.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

**Motivation and overview**。后训练任务的质量与多样性，在很大程度上取决于其所依据的原始素材。基于细粒度概念的检索能够挖掘出专业性较强且覆盖不足的知识，而跨越多种概念的采样则有助于扩大领域覆盖范围。为了在大规模尺度下实现对任务粒度与覆盖范围的有效管控，我们构建了一个具备自我演进能力且呈层级组织的知识图谱；智能体通过在知识密集型领域及编程领域进行全网规模的探索，不断对该图谱进行扩展。图 9 展示了任务合成流程。

**Agentic knowledge graph construction**。我们通过递归且由智能体（agent）驱动的扩展方式，构建出一个有向无环图形式的知识图谱。扩展过程始于一组预定义的粗粒度种子节点。系统会为每个节点分配一个智能体实例，由其执行多次网络搜索，以深入探究对应的概念。在添加新节点之前，智能体会先在现有图谱中进行探索，识别出等价或相关的概念；若已有合适的节点，则直接复用，从而最大限度地减少重复。图中的边始终由较粗粒度的概念指向较细粒度的概念，无论智能体是先发现哪一端的节点，皆是如此。新添加的节点随后会被分配给智能体，以进行进一步的探索。当负责某个分支的智能体判定当前概念已足够“原子化”（即足够细化且不可再分）时，该分支的扩展便会停止。

**Material retrieval and task synthesis**。为了在不同领域和任务类型间实现预期的分布，系统会以多种粒度级别对节点进行采样——既可单独采样，也可按关联组合进行采样。系统从这些采样节点中提取关键词，并结合知识图谱中其祖先节点所提供的上下文信息，构建出网络查询指令。随后，系统将检索到的真实世界素材进行整合，由综合处理智能体（synthesis agent）据此生成多种任务类型的训练任务。

#### 4.2.3  Verifiable Problems in Agentic Environments

我们在智能体（Agent）环境中，利用可验证的问题对 Kimi K3 进行训练。这些任务涵盖了多种典型场景：例如多步骤的复杂信息检索——模型需规划研究路径，分步从网络搜集证据，并最终给出可验证的答案；又如投资银行、数据分析及法律实务等专业领域中的日常工作——模型需将复杂需求拆解，在沙箱环境中调用专业工具，经过数十至数百个步骤完成最终交付成果；此外还包括针对 STEM 问题、视觉谜题及图表理解的多步骤可验证视觉推理。在视觉推理过程中，每一个推理轨迹均在配备 Python 解释器的隔离沙箱环境中生成：模型通过反复编写并执行代码，对输入图像进行裁剪、缩放或变换，执行精确计算，或验证中间结果；在多次交互步骤中，模型将代码执行的输出（包括生成的图像）​​作为新的观测信息。随着模型学会执行更多图像操作并获取更多观测信息，其在复杂视觉推理任务上的表现也随之稳步提升。

#### 4.2.4  Kernel Optimization Tasks

#### 4.2.5 Personal Assistant Tasks

#### 4.2.6 Autonomous Execution Tasks

#### 4.2.7 Web Development Tasks

## 5.Infrastructure

## 6.Evaluations
