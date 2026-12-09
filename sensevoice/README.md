# SenseVoice：先探测，再准备，最后 ATC 编译

日常使用统一入口：`bash onnx_to_om.sh /path/to/model.onnx`。下文的 Python 子命令供单步诊断和开发使用，用户不必逐项执行。

以现有 ONNX 为起点，默认 batch=1、256 特征帧、Ascend310B1、ND。`--probe` 不限定接口；处理入口识别三类已知接口：

| 接口 | 输入 |
| --- | --- |
| sherpa 通常导出 | `x, x_length, language, text_norm` |
| FunASR 导出 | `speech, speech_lengths, language, textnorm` |
| sherpa Ascend 专用导出 | `x, prompt` |

特征宽度、prompt 宽度和输入类型读取实际 ONNX；已固定维度与所选档位冲突时停止。不同微调权重、词表和语言 metadata 不要求固定值。其他接口可画像，但需要增加有依据的适配，不能仅凭文件名判定模型兼容。

## 来源和处理方式

新版 `adapt.py` 泛化了仓库中用户提供且有板端成功记录的 [`sensevoice-310b1/export.py`](../sensevoice-310b1/export.py)。这部分是项目适配代码，**不是华为发布的通用反量化工具**。最终编译仍使用华为 ATC；基础图操作使用 ONNX 官方 API。

对于板端成功案例中 SHA256 为 `c71f0ce0…a2cd51` 的**同一份** INT8 ONNX，选择 256 帧时直接调用原 `export.py` 的核心逻辑。它输出内嵌权重的 `model.dequantized.onnx`，不改用泛化适配生成的外部权重图。默认 ATC 参数与旧 `compile.sh` 一致，且首次失败后不会自动简化；显式设置 `AUTO_FALLBACK=1` 才探索通用重试。其他版本仍走下面的泛化规则。

- 量化图：按实际连接匹配 `DynamicQuantizeLinear → MatMulInteger → Cast → Mul` 及 scale 支路；逐个核对激活零点、常量权重、scale 和广播维度。恢复 `(q-zero)*scale` 权重并删除动态激活量化。数量自动统计，可用 `--expect-matmuls N` 加一道核对。未知或残留量化计算会停止，不输出成功报告。
- 模型含 ONNX 本地函数时，先用 ONNX 官方 inliner 展开函数，再检查剩余算子；展开后若仍有未识别的自定义算子，会明确停止。
- 浮点图：没有需要修复的 mask 时直接使用源文件。
- domain：复用 ModelZoo 清理思路，仅删除确定未被节点引用的额外 opset 域声明；不会把真正的自定义算子改名成标准算子。此类清理同样生成副本。
- mask：仅匹配 `length + 常量 → ReduceMax → Cast → Range` 的已知结构，将 Range 上限改为实际 padded 特征长度加图内常量；不会改变真正的 length 比较。节点名和 prompt 帧数不写死。没有该结构时不强行寻找或添加 ReduceMax；结构部分匹配但不符合预期时停止。
- metadata 原样保存为 `frontend.json`，不会虚构缺失的 CMVN、语言 ID、tokenizer 或前处理参数。文件不代表已完成音频前处理。

量化权重已损失的信息无法恢复，移除激活量化也会改变数值；生成的是浮点近似图。若有匹配的原始 FP32 ONNX，可直接传入它。部署前仍需按真实音频检查识别精度。

对照的官方资料：

- [ONNX MatMulInteger 定义](https://onnx.ai/onnx/operators/onnx__MatMulInteger.html)
- [ONNX DynamicQuantizeLinear 定义](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html)
- [昇腾 ModelZoo SenseVoice 指南](https://gitee.com/ascend/ModelZoo-PyTorch/blob/master/ACL_PyTorch/built-in/audio/SenseVoice/README_onnx.md)：其专用修改清理 domain，不能对任意自定义算子盲目照搬。
- [sherpa Ascend 导出脚本](https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/sense-voice/ascend-npu/export_onnx.py)：两输入图的来源；其官方发布矩阵未证明所有图在 310B1 上可用。

## 使用

先按照根 README 选择已安装 ONNX 的解释器，所有命令在仓库根目录执行。检查和预览不运行 ATC：

```bash
"$ONNX_PYTHON" sensevoice/compile.py --probe /path/to/model.onnx \
  --profile-output model-profile.json
"$ONNX_PYTHON" sensevoice/compile.py --check /path/to/model.onnx
"$ONNX_PYTHON" sensevoice/compile.py --plan /path/to/model.onnx
```

只准备模型，不编译：

```bash
"$ONNX_PYTHON" sensevoice/compile.py --prepare /path/to/model.int8.onnx \
  --work-dir ./prepared-sensevoice
```

显式请求准备并编译（每次使用新的输出前缀/工作目录）：

```bash
"$ONNX_PYTHON" sensevoice/compile.py --compile /path/to/model.int8.onnx \
  --output ./output/sensevoice_256
# 第二档：--frames 512 --output ./output/sensevoice_512
```

默认工作目录为 `<输出前缀>.sensevoice/`，保存画像、前端 metadata、provenance 和必要的候选 ONNX/外部权重。复制候选模型时一起复制 `weights.bin`。源文件不覆盖；准备失败保留画像供诊断，重试使用新目录。`--plan` 只展示选择和入口命令，不能保证子图全部匹配，实际匹配在 `--prepare` 执行。

编译采用成功案例的 `--precision_mode=allow_fp32_to_fp16`，默认 `OMP_NUM_THREADS=2`、`TE_PARALLEL_COMPILER=2`（已有环境值优先）。GCC 11 头文件目录仅在板上存在时加入环境。准备好的图交给根目录包装器：历史源图的 256 帧路径默认只编译一次；其他图首次 ATC 失败后尝试函数展开、简化和形状推断，opset 与融合重试仅在配置后执行。`ATC_PRECISION_MODE` 会保留到每次 ATC 重试。

## 验证范围

| 图 | 本次验证 |
| --- | --- |
| 官方通用 INT8，源 SHA256 `c71f0ce0…a2cd51` | 与上传板端案例同源；281 个矩阵乘全部转换，自动推断 mask 的 4 帧 offset；ONNX checker 通过 |
| 项目微调 INT8，SHA256 `90787ae7…98bfc` | 281 个矩阵乘转换，图中无该 ReduceMax，未改 mask；ONNX checker 通过 |
| 项目 FP32 | 已核对输入；无量化、无该 mask 时使用原图 |
| FunASR 别名 / `x + prompt` | 接口支持；不是所有对应真实模型均已板端验证 |

对同源通用模型，使用一份固定随机特征（16 帧 padded、真实长度 9）比较新版与原始 `sensevoice-310b1/export.py` 输出，CPU logits 最大差异为 0、逐帧 argmax 一致率 1。这证明该输入上两份适配实现一致，不代替真实音频精度或 NPU 验证。

原始案例的板端编译和数值记录在 `sensevoice-310b1/reference/`。本机用同一源 ONNX 经过新入口的准备阶段，得到与旧脚本本机重新生成的候选图相同的 SHA256 `4021d9a4…cd54b6d1112`，大小均为 937,634,389 字节。这是图准备回归结果，**不是新版入口的板端 ATC 成功记录**。未知导出结构、量化格式、控制流、自定义算子、CANN 不支持的算子/类型仍可能失败；没有证据支持“任意 SenseVoice ONNX 必定编译成功”。
