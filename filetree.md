# 目录与阶段进度

## 目录阶段与当前完成情况

下表对应现有目录。P0、P1、P2 是 MiniLM 内部阶段；P1 下的三个编号目录是其学习单元，与总路线中的四个项目阶段分开编号。代码存在仅说明已有实现，不能单独证明测试通过或独立掌握。

| 阶段或单元 | 对应目录 | 主要任务 | 当前完成情况与依据 | 下一步 |
| --- | --- | --- | --- | --- |
| P0：PyTorch 基础 | [P0](P0/) | Tensor、autograd、训练与评估、dtype/device、数据加载 | 待验收（历史学习已基本完成）；已有笔记和二分类训练示例，本次迁移未运行或重新验收 | 仅在后续遇到阻塞时回补 |
| P1：Transformer 基础 | [P1](P1/) | 从模型组件到完整 Decoder-only LM | 待验收；已有组件、Block、模型整合代码及学习者提供的小 batch 过拟合日志，整体验收未完成 | 补充关键数值、因果性、长度边界与理解证据，不重复已掌握内容 |
| P2：Tokenizer 与数据处理 | [P2](P2/) | Tokenizer/BPE、JSONL 读取及后续训练数据准备 | 学习中；已有笔记和 before_BPE.py 接口/TODO 模板，不能据此认定 BPE 实现完成 | 学习者独立实现并提交编码、解码、数据边界及保存加载证据 |

## 现有文件索引与简介

<table>
  <thead>
    <tr>
      <th>阶段</th>
      <th>学习单元</th>
      <th>文件</th>
      <th>作用</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2">P0</td>
      <td rowspan="2">PyTorch 基础</td>
      <td><a href="P0/before_P0.md">before_P0.md</a></td>
      <td>PyTorch 基础笔记，覆盖 Tensor API、shape/内存布局、autograd、loss、优化器、训练评估模式、dtype/device 和 DataLoader。</td>
    </tr>
    <tr>
      <td><a href="P0/P0.py">P0.py</a></td>
      <td>人工二分类训练示例，串起数据加载、含 BatchNorm 的网络、反向传播、参数更新和推理，并观察 BatchNorm 状态变化。</td>
    </tr>
    <tr>
      <td rowspan="9">P1：Transformer 基础</td>
      <td>阶段笔记</td>
      <td><a href="P1/before_P1.md">before_P1.md</a></td>
      <td>Transformer 学习笔记，涵盖 Embedding、位置编码、单头与多头注意力、RoPE、Norm、残差、SwiGLU 和 token 到 logits 的前向流程。</td>
    </tr>
    <tr>
      <td rowspan="2">P1.1：组件练习</td>
      <td><a href="P1/01_components/embedding_Labs.py">embedding_Labs.py</a></td>
      <td>Embedding 练习题，要求检查查表、one-hot 对照、padding 梯度和内存占用；当前内容为题目，没有练习实现。</td>
    </tr>
    <tr>
      <td><a href="P1/01_components/MHA.py">MHA.py</a></td>
      <td>显式计算多头因果注意力的演示，展示投影、拆头、mask、softmax、合头和输出 shape，适合追踪 attention 数据流。</td>
    </tr>
    <tr>
      <td rowspan="3">P1.2：RoPE 与 Transformer Block</td>
      <td><a href="P1/02_block/RotaryEmbedding.py">RotaryEmbedding.py</a></td>
      <td>RoPE 实现，构建旋转缓存并按起始位置旋转 Q/K；包含独立运行时的 shape 演示。</td>
    </tr>
    <tr>
      <td><a href="P1/02_block/Tiny_transformer.py">Tiny_transformer.py</a></td>
      <td>TransformerBlock 当前实现，连接两个 RMSNorm、Attention/FFN 和残差分支；文件本身不是完整语言模型。</td>
    </tr>
    <tr>
      <td><a href="P1/02_block/before_Tiny_transformer.py">before_Tiny_transformer.py</a></td>
      <td>TransformerBlock 练习模板，保留接口、TODO 和占位异常，用于独立复习与重写。</td>
    </tr>
    <tr>
      <td rowspan="3">P1.3：完整模型与单步训练</td>
      <td><a href="P1/03_assembly/assembly_lab.md">assembly_lab.md</a></td>
      <td>整合练习指南，说明模块关系、接口、A–F 任务及验收边界；部分任务描述尚未随实现更新，不能单凭指南判断代码进度。</td>
    </tr>
    <tr>
      <td><a href="P1/03_assembly/assembly_lab.py">assembly_lab.py</a></td>
      <td>当前整合实现，包含配置、SwiGLU、带 RoPE 的 Attention、TinyDecoderLM、标签错位和 train_step；尚未包含完整训练循环、checkpoint 或生成入口。</td>
    </tr>
    <tr>
      <td><a href="P1/03_assembly/before_assembly_lab.py">before_assembly_lab.py</a></td>
      <td>按当前接口整理的整合复习模板，保留配置、TODO 和提示，用于独立复做；不是最初实现的逐字历史备份。</td>
    </tr>
    <tr>
      <td rowspan="2">P2</td>
      <td rowspan="2">Tokenizer 与数据处理</td>
      <td><a href="P2/before_P2.md">before_P2.md</a></td>
      <td>当前 P2 学习笔记；内容与理解仍待后续 review。</td>
    </tr>
    <tr>
      <td><a href="P2/before_BPE.py">before_BPE.py</a></td>
      <td>字节级 BPE 独立实现模板，包含 JSONL 读取、训练、编码、解码、保存与加载的接口、TODO 和提示；不计为已完成实现。</td>
    </tr>
    <tr>
      <td rowspan="2">项目文档</td>
      <td rowspan="2">学习路线与指导规约</td>
      <td><a href="docs/learning-roadmap.md">learning-roadmap.md</a></td>
      <td>四阶段学习路线、各阶段目标和资料入口。</td>
    </tr>
    <tr>
      <td><a href="AGENTS.md">AGENTS.md</a></td>
      <td>Agent 指导边界、教学方式、各阶段学习目标与完成标准。</td>
    </tr>
  </tbody>
</table>

### 已有实验依据与边界

学习者此前提供的服务器日志显示：固定 batch 的输入与目标 shape 均为 `[2, 8]`，第 25 步 `batch_loss=0.0021`、`accuracy=100.00%`，预测与目标一致。这是已有实验记录的引用，本次迁移没有重新运行训练。

该结果支持模型、loss 与参数更新能在这组数据上配合工作；不能单独证明所有 attention/RoPE 边界正确、模型使用了上下文，或具备真实文本泛化能力。

数据与训练底座、正式预训练、后训练按 [README 学习顺序](README.md#学习顺序) 推进。P2 目录现已存在；尚未建立的后续阶段不添加无效目录链接，也不提前标记验收通过。
