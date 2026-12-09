# 复现已有双语 Matcha 组件

本流程复用本机旧实验的准备脚本，恢复已记录的双语 Matcha 组件，再交给通用入口。它是已知案例的恢复工具，不是从任意 Matcha／TTS ONNX 自动拆图的通用适配器。恢复过程不运行 ATC，不覆盖现有模型或 OM。

## 旧流程的依据

旧实验位于 `/root/pipecat/test/orangepi_pinyin_test`，以下文件是本流程的来源：

| 文件 | 用途 |
| --- | --- |
| `prepare_matcha_npu.py` | 将特定的一维转置卷积改为等价的补零、padding 和卷积 |
| `npu/export_matcha_split.py` | 拆出 CPU prefix、时间／Mel 常量和单步 estimator |
| `npu/export_matcha_bucket.py` | 添加容量与 extent，处理 padding 对归一化和注意力的影响 |
| `npu/optimize_matcha_bucket.py` | 使用指定的 CPU ONNX Runtime 做 BASIC 优化 |
| `npu/export_bilingual_precision.py` | 显式设置卷积、矩阵计算为 FP16，其余浮点计算保留 FP32 |
| `npu/compile_bilingual_matcha.sh` | 记录成功编译使用的精度和融合参数；恢复工具不执行它 |
| `npu/bilingual_fusion_switch.json` | 关闭 `SoftplusTanhMulPass` |
| `results/matcha_bilingual_npu/export.log`、`precision_layout.json` | 原模型及中间图哈希、混合精度布局 |
| `results/matcha_bilingual_npu/npu_precision_gate.json`、`MATCHA_BILINGUAL_NPU_REPORT.md` | 实际 OM 哈希、硬件数值验收和失败分析 |

旧报告记录了两种精度问题：自动 FP16 导致声学偏差；Mish 融合又改变了局部输出。成功配置使用已改写的混合精度图、`must_keep_origin_dtype` 和指定融合开关。仅恢复其中一个参数不足以复现该流程。

## 恢复已记录的源图

需要已有完整双语 ONNX、旧实验脚本及记录、现用 prefix／常量／OM。转换仓库不包含这些大模型，也不会下载它们。使用已安装依赖的 Python；优化解释器必须能复现历史混合精度布局，工具不会安装或升级它的包。

```bash
export ONNX_PYTHON=/实际转换环境/bin/python
LEGACY=/root/pipecat/test/orangepi_pinyin_test
RECOVERED=/root/pipecat/test/onnx_om_trials/matcha-reference-new

"$ONNX_PYTHON" scripts/recover_matcha_reference.py \
  --source /root/models/matcha-icefall-zh-en/model-steps-3.onnx \
  --legacy-root "$LEGACY" \
  --history-log "$LEGACY/results/matcha_bilingual_npu/export.log" \
  --reference-runtime /root/models/matcha-acoustic-split-ascend310b1 \
  --optimization-python /实际项目环境/bin/python \
  --output "$RECOVERED"
```

输出目录必须不存在。工具核对源图和历史记录、恢复中间图、对照常量数组，检查混合精度布局，并记录 `recovery.json`、各步骤日志和源文件指纹。历史记录旁必须有对应的 `precision_layout.json`。现用 OM 仅用于来源完整性保护，不会被加载或执行。

ONNX Runtime 版本可能改变 MatMul／Add 融合及节点名，从而改变后续显式混合精度的边界；工具遇到布局不符会停止。2026-11-20 的本机恢复使用现有项目 ONNX Runtime 1.24.4，无需安装进转换环境。

## 交给通用脚本准备

```bash
ATC_PRECISION_MODE=must_keep_origin_dtype \
ATC_FUSION_SWITCH_FILE="$RECOVERED/fusion-switches.json" \
bash onnx_to_om.sh --prepare "$RECOVERED/estimator_bucket_1024_mixed.onnx" \
  --group flow-estimator --feature-input state --primary-output velocity \
  --output ./output/matcha-check
```

此命令只准备 ONNX。`plan.json` 记录精度、融合配置指纹和带环境参数的转换命令；`result.json` 的 `prepared` 不能视为编译成功。

`ATC_FUSION_SWITCH_FILE` 从首次编译生效，并保留到函数展开、简化和形状推断后的提交。编译后端保存配置快照和 SHA256；分组入口发现配置在规划后变化会停止。`FALLBACK_FUSION_SWITCH_FILE` 是独立的最后一次融合重试配置，只有显式启用相应重试时才替换初始配置。

CPU 文本前端、prefix、随机噪声、Euler 调度、Mel 缩放和逆 STFT 仍在 OM 外。恢复源图不表示获得与旧 OM 字节相同的新产物；重新编译后的数值、音频和性能仍须单独验收。

## 完整图自动准备

统一入口可对已记录的完整源图自动执行本页流程：

```bash
bash onnx_to_om.sh --recognize /path/to/model-steps-3.onnx
bash onnx_to_om.sh --plan /path/to/model-steps-3.onnx --output ./output/full-check
bash onnx_to_om.sh --prepare /path/to/model-steps-3.onnx --output ./output/full-check
```

识别依赖 Matcha metadata 与完整文本到 Mel 接口，自动适配还要求源图摘要与历史导出记录一致。`--plan` 不创建文件，`--prepare` 才调用旧案例工具。产物位于 `<前缀>.group/adapter/` 和 `<前缀>.group/estimator.group/`，外层 `result.json` 记录恢复记录、子组件结果和准备状态。完整源图不能使用单步组件的形状／角色覆盖参数。

本机默认旧实验目录为转换仓库的同级 `orangepi_pinyin_test`，参考运行资产为 `/root/models/matcha-acoustic-split-ascend310b1`，优化解释器为项目 `.venv/bin/python`。可分别用 `--matcha-legacy-root`、`--matcha-reference-runtime`、`--matcha-optimization-python` 覆盖，选择结果会写入计划及重放命令。自动识别不是任意 Matcha 自动拆图：其他源图版本停止并报告 `ADAPTER_SOURCE`。

只有 `--compile` 会继续编译 estimator，并将其 OM 放到用户输出前缀；prefix、常量和 CPU 调度仍需运行时组合。自动编译分支尚未执行真实 ATC 验证。准备流程不会读取用户精度配置来替代历史案例的混合精度和融合设置。

自动识别版本的无 ATC 回归为 97 项测试全部通过；新下载的完整双语源图从统一 `--prepare` 自动完成案例准备，9 次真实缓存输入的组件 CPU 对照逐元素一致。日志位于本机 `test/onnx_om_trials/20261120-official-download/auto-matcha.log`、`auto-cpu.log` 和 `recognition-tests.log`。该结果不包含真实 ATC 或完整自动 OM 运行。
