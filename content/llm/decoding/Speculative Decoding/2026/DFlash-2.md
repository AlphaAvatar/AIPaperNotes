# DFlash 2: Keep drafting parallel

论文链接：https://inco.ai/blog/dflash2/

代码链接：https://z-lab.ai/projects/dflash

## 摘要

推理是智能体（Agent）时代的瓶颈。智能体需要进行阅读、规划和调用工具等操作，这些过程往往持续数小时甚至数天。它们消耗 Token 的速度远超传统的聊天应用。每一个 Token 的生成，都需要模型完成一次完整的前向传播（Forward Pass）。在 Inco AI，我们正在构建一套能够适应未来“Token 经济学”需求的推理技术栈。本文将为您提前揭秘。

我们的团队于 1 月发布了 DFlash；目前，它已集成在 SGLang、vLLM、TensorRT-LLM 和 llama.cpp 中。NVIDIA 的测试显示，在 Blackwell GPU 上，DFlash 可将吞吐量提升至原来的 15 倍；Google 报告称，在 TPU 上，每秒生成的 Token 数量提升了 3 倍；CoreWeave 生产环境中的 Kimi K2.7 Code 端点（该模型在 Artificial Analysis 评测中最快）也默认启用了 DFlash。如今，整个生态系统都在其基础上构建：NVIDIA、Red Hat 和 Modal 均已发布了基于 DFlash 的“草稿生成器”（Drafter）；Meta (Muse Glimmer)、Poolside (Laguna)、小米 (MiMo-V2.5-Pro) 和 NVIDIA (Nemotron 3.5 Lightning) 也在各自的模型中官方集成了此类草稿生成器。截至 2026 年 8 月，Hugging Face 平台上 DFlash 相关模型的下载量已超过 350 万次。

“推测解码”（Speculative decoding）是现代推理技术栈中的核心组件。其基本流程是：由一个小型“草稿模型”（draft model）预先生成一组 Token，再由“目标模型”（target model）通过一次前向传播对这组 Token 进行统一验证。如果草稿模型预测准确，一次前向传播即可输出多个 Token；若预测不准，则舍弃这些错误的预测结果。长期以来，草稿模型的生成过程本身仍是自回归式的，即一次只能生成一个 Token。**DFlash 实现了草稿生成阶段的“单次前向传播”——即并行预测整个 Token 序列中的每一个位置**。

DFlash 2 进一步优化了并行草稿生成机制：在仅增加约 1% 计算延迟的情况下，使每次验证过程的输出量提升了 20% 以上，且能确保输出结果完全一致。在各项基准测试中，性能提升幅度达到 16%–25%。随着今日发布的 Qwen3.8-27B 草稿模型上线，SGLang 在 Batch Size 为 1 的场景下，其吞吐量可达到传统自回归解码的 2.7–3.4 倍。**由于每个位置都是独立预测的，这往往会带来两个挑战：如何选出最合适的 Token，以及如何确保整个序列末尾的预测准确性**。DFlash 2 在保持“单次前向传播”设计的同时，有效解决了这两个问题。

## Run it now

DFlash 2 现已可在主流推理引擎中运行：

SGLang

```bash
pip install -U "sglang[all]"
 
python -m sglang.launch_server \
  --model-path Qwen/Qwen3.8-27B \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 \
  --speculative-num-draft-tokens 8
```

vLLM

```bash
pip install -U vllm
 
vllm serve Qwen/Qwen3.8-27B \
  --speculative-config '{
    "method": "dflash",
    "model": "incoai/Qwen3.8-27B-DFlash2",
    "num_speculative_tokens": 7
  }'
```

## The right tokens are already there

<img
  src="https://i-blog.csdnimg.cn/direct/014d2e8c115241868f4ba2a90b7f72fc.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

DFlash 独立且并行地预测每个位置。虽然每个预测结果本身都言之有理，但它们之间缺乏内在关联，导致生成的序列在验证阶段因逻辑不连贯而被迫中断。**Domino 和 DSpark 等近期方法通过引入“序列化头”（sequential heads）来确保连贯性——即在每个位置对全词表分布进行重写**。然而，这种代价高昂的自回归修正真的有必要吗？

不。证据就在 DFlash 自身的候选列表中。以第一顺位为例：DFlash 的首选结果准确率为 85.4%，而正确 token 出现在其前 16 个候选结果中的概率高达 99.5%。即便首选结果有误，正确 token 也通常包含在列表中。

如果有一个“预言者”总能从前 16 个候选者中挑出最合适的那一个，那么“接受长度”（acceptance length）就能从 4.27 提升至 6.79。这一差距纯粹属于“筛选提升空间”——我们只需在候选者中选出那条正确的路径即可。

### A lightweight path selector

<img
  src="https://i-blog.csdnimg.cn/direct/e6f4d28d203549abbc428dd6591c0bd8.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

一致性主要体现在局部：候选词 token 匹配度主要取决于它前面的 token，因此对相邻 token 对进行评分就足够了。DFlash 2 保留每个位置的前 16 个候选 token，并对每个相邻 token 对进行评分：例如，对于前驱 token $a$ 和当前候选 token $b$，

```math
S_t(a,b)=U_t(b)+⟨A(a)\odot H(h_t),B(b)⟩.
```

该评分包含两部分。第一部分 $U_t(b)$ 是 DFlash 自身的 Logit 值，反映了生成模型在不考虑其他因素的情况下，对候选内容 $b$ 本身的偏好程度。第二部分则衡量了 $b$ 与 $a$ 之间的衔接紧密度：模型 A 和 B 会为每个 Token 生成一个 256 维的紧凑嵌入向量，并通过一个上下文门控机制 $H(h_t)$ 对这两个嵌入向量进行匹配，该机制决定了匹配过程中哪些部分应被纳入考量。本质上，这可以看作是对相邻候选内容所进行的一种低秩双线性注意力机制。

评分过程保持完全并行。在每个位置，所有相邻的成对元素均可一次性完成评分，无需额外的骨干网络（backbone）或语言模型头（LM-head）前向计算。仅在最后阶段需要进行序列化操作，即基于预先计算好的评分进行遍历：采用贪婪策略时，从最后一个已确认的 token 出发，每一步都选择最优的后续项；采用采样策略时，则根据相同的评分进行抽取；而拒绝采样（rejection sampling）则能还原出精确的目标分布。

该选择器使 DFlash 的性能分别在 $T=0$ 和 $T=1$ 时提升了 0.34 个 token 和 0.47 个 token。在上述两种设定下，它的表现均优于 DSpark 校正方法，且参数量减少了约 40 倍，延迟开销也降低了 16 倍。相比于“预测”，“选择”的成本更低。此外，该方案仍有提升空间：理想情况（oracle）下可达到 6.79。成对评分（pairwise scoring）是我们所能想到的最简单的选择器，我们相信这一方向仍有广阔的探索空间。

<img
  src="https://i-blog.csdnimg.cn/direct/dde993d779fe4903834a1d6bdd7efa52.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

## Suffix decay is a local problem

<img
  src="https://i-blog.csdnimg.cn/direct/8dcbd96541174743910d3dc709d500dc.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

我们还注意到，上述两行“召回”指标在序列末尾均出现了下降。即便是“理想选择器”（oracle）也难逃这种衰减：即便能够做出完美选择，准确率仍会从第一个位置的 99.5% 降至最后一个位置的 87.8%。任何选择器都无法解决这一问题，因为候选对象本身已经所剩无几了。我们将这种现象称为**后缀衰减**（suffix decay），这是一个核心问题。

一个可能的因素是模型容量：五层的主干网络（backbone）或许不足以保留整个模块内的依赖关系。如果这一推断成立，那么增加深度应主要在靠后的位置发挥作用。事实也确实如此！3 层、5 层和 15 层的 DFlash 模型在起始位置的表现几乎完全一致，但随着在模块内向后推进，它们的表现便开始出现分化。然而，增加深度并不具备选择性：额外添加的十个注意力模块会全面提升模型容量——即便是在那些本已无需更多容量提升的早期位置也是如此——这反而抵消了 DFlash 原本所具备的、使其颇具吸引力的高效性。

我们希望实现一种针对性的优化，而 DFlash 的注意力机制揭示了优化的切入点。该机制承担着两项任务：读取数据块（block）之前的上下文，以及对数据块内部的依赖关系进行建模。然而，它在第二项任务上投入的注意力却越来越少——数据块所占的注意力比例从第 1 层的 30% 降至第 5 层的 8%，且剩余的注意力还进一步集中在极少数的“注意力头”（heads）上。因此，我们将这两项任务拆分开来：由一个专门的模块负责处理数据块内部的逻辑，而注意力机制则继续专注于读取上下文。

<img
  src="https://i-blog.csdnimg.cn/direct/ca4e915eee0f400998f672654830ed1e.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

### A lightweight local convolution

<img
  src="https://i-blog.csdnimg.cn/direct/fe5258fea40440d8bc460a09a560a2d5.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

块内（within-block）操作本质上属于短程范畴：每个块仅包含 4 到 16 个 Token，且最紧密的依赖关系存在于相邻元素之间。其自然的实现方式是短程卷积——即一种包含两个 tap 的卷积：一个对应当前位置，另一个对应前一个位置，**且卷积权重会根据内容进行自适应调整**。参考“Canon Layers”、“动态短程卷积”（Dynamic Short Convolutions）以及“面向大语言模型的卷积”（Convolution for Large Language Models）等相关研究，我们在每个注意力（attention）子层和前馈（feed-forward）子层的前后，分别插入了这种双 tap 动态深度卷积（dynamic depthwise convolution）：

```math
Conv_k(x)_t=k_{t,0}\odot x_t+k_{t,1}\odot x_{t-1}.
```

每个系数都结合了一个已学习的基础核（base kernel）以及根据当前隐藏状态计算出的微小修正量；每 16 个通道共用一个修正量。第一个位置读取的是上一个已验证 token 的表征，而后续的每个位置则读取其前一个位置的表征。在所有位置仍并行计算的同时，信息得以在整个模块内进行传递。

该卷积操作是块局部（block-local）且无状态的，因此可直接集成至 DFlash 中，而无需改动注意力机制、语言模型头（LM head）或验证环节。

在仅增加 16.5M 参数（即 3% 的增量）的情况下，包含卷积操作的五层 DFlash 性能已接近 15 层 DFlash，并显著缓解了“后缀衰减”（suffix decay）现象。卷积操作仅使“草稿-验证”（draft–verify）循环的延迟增加了 0.7%，而若要达到同等效果，增加 10 层 Transformer 层则会带来 15.2% 的延迟增长。此外，第 4 层和第 5 层中，块内注意力（within-block attention）的平均占比从 9.4% 降至 0.5%；这表明卷积承担了局部处理任务，使注意力机制能够回归到对上下文的读取上。仅需一个覆盖前一位置的卷积核，便能实现增加 10 层 Transformer 所带来的大部分收益——这说明“后缀衰减”本质上主要是一个局部问题。

## Putting it together

<img
  src="https://i-blog.csdnimg.cn/direct/f3cc361a83a64f1a9b2da635992d9ae0.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

目前为止，选择器（selector）和卷积（convolution）是分开进行测量的；下文中的全面对比将二者结合在一起。我们在相同的实验配置下自行训练了 DFlash 和 DSpark 生成器（drafter），而 MTP 则随模型一同提供。

DFlash 2 在各项基准测试中均处于领先地位。综合各项测试结果来看，它比 DFlash 多生成了 1.05 个 Token（提升 21%），比 DSpark 则多生成了 0.48 个 Token。此次升级的成本依然很低：选择器（selector）与卷积（convolution）模块的加入，仅使五层 DFlash“草稿-验证”（draft-verify）循环的延迟增加了 1.3%。

在 MATH-500 测试集上，这种优势在每个位置上都清晰可见：DFlash 2 在整个生成过程中始终保持在 86% 左右的水平，而其他基准模型在结束时，其表现均比 DFlash 2 低出 6 到 9 个百分点。

<img
  src="https://i-blog.csdnimg.cn/direct/33133dcc4e0a486b8a887bd682f1bdea.png"
  alt=""
  referrerpolicy="no-referrer"
  style="max-width: 100%; height: auto;"
/>

## Two drafters, out today

## The bottom line
