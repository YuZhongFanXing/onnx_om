# 在香橙派上将 ONNX 转为 OM

目标环境：**Orange Pi AI Pro 20T / Ascend310B1 / CANN 8.0.0**。

统一入口是 **`onnx_to_om.sh`**。它调用华为官方 ATC；模型识别、固定输入、组件拆分、图准备、已知失败的重试和结果记录由本仓库实现。本项目的目标是让**新 ONNX 的适配工作建立在同一套流程上**，逐步扩大可编译结构，而不是要求每份新图只改文件路径就必然成功。原有 SenseVoice 专用适配和位置参数用法仍保留。

工作过程、各轮编译数字的口径、典型失败及板端验证边界见[ONNX 转 OM 工作记录](docs/compiler-work-review.md)。

## 新 ONNX 的适配承诺

对下表所列计算类别的新 ONNX，先用 `--auto-plan` 查看接口、固定形状和候选路径，再用 `--auto-compile` 实际运行。若失败，按日志确认是输入配置、模型边界、图表达、ATC 算子／内核，还是工具链环境问题。**能以固定输入表示、能保留计算语义地准备或拆分，并能由目标 CANN 算子和内核承载的图，适配工作的验收结果必须是实际生成非空 OM**；仅修改脚本、通过 `--plan` 或生成候选 ONNX 都不算编译成功。组件 OM 的范围必须写明，不能冒充完整模型。

```bash
bash onnx_to_om.sh --auto-plan /path/to/new-model.onnx
# 核对规划中的输入形状与路径，并按下文设置 CANN 环境后执行：
bash onnx_to_om.sh --auto-compile /path/to/new-model.onnx --output ./output/new-model
```

动态尺寸不适合默认档位时，用 `--input-shape` 或有效输入 NPZ；完整参数见[自动选择编译路径](#自动选择编译路径)。

新图需要扩展规则时，优先改下面的共用部位，让同类结构的后续导出复用；确需手工确认的完整图边界则记录在清单中。如果已确认满足上述编译条件，却因脚本漏判或共用规则错误而失败，应修复共用实现直到该固定配置实际编译成功，并补同类回归，不能简单把模型移出适用范围。新增改写须用原图与候选图的有效输入做 CPU 数值对照，再交给 ATC。每次新增规则后复测受影响模型和既有成功配置，保留命令、日志、输入形状、产物与失败原因。这是减少重复排查和模型专用脚本的具体方式。

| 新图的差异或失败 | 首先复用或修改的部位 | 验收要点 |
| --- | --- | --- |
| 输入名、动态维度、帧数或 token 长度不同 | `scripts/auto_compile.py` 的选档；必要时显式给 `--input-shape`／样本 NPZ | 所选固定尺寸符合原图接口和实际调用需求 |
| 接口符合类别但未被识别，或中间形状推不出 | `model_recognition.py`、`group_policies.py`、`graph_preparation.py`；允许时交 ATC 验证形状 | 不凭模型名放行；准备图通过检查或受控 ATC 后备 |
| 完整图含时长展开、采样循环等宿主步骤 | `scripts/auto_parallel_boundaries.py`、`scripts/auto_flow_step.py` 或 `scripts/extract_subgraph.py` | 图节点覆盖、组件边界和至少两组有效输入的 CPU 对照；列明宿主工作 |
| ATC 报可定位的算子、opset 或内核错误 | `compile_with_fallback.py` 和对应的 `scripts/` 图改写器 | 只在匹配的错误上触发；改写前后 CPU 对照通过，ATC 产出非空 OM |
| CANN、Python、共享库或目标 SoC 配置错误 | 编译环境及调用参数 | 先修环境再重编，不能当作 ONNX 不受支持 |

上述条件不等于“属于某个模型类别就一定有可用 OM”。若某计算缺少目标芯片可用的算子、合法固定尺寸超过内核资源限制，或无法找到保留语义的拆分／改写，就不能承诺该配置编译成功；应保留可复现的失败证据并说明需要更换导出、尺寸、工具链或运行端方案。服务器 ATC 成功也不代替香橙派上的加载、数值和业务效果验证。

## 适用于哪些模型类别

| 部分 | 适用的类别 | 适用范围 | 成功数量 |
| --- | --- | --- | ---: |
| ASR | CTC | 浮点特征或二维原始波形到 CTC logits；可走 `ctc`／`ctc-waveform` 或原图直编，SenseVoice INT8 使用专用适配；特征前处理和 CTC 解码须按具体图衔接 | 5/5 |
| TTS 声学生成 | 时长预测式并行模型 | 已准备的 Mel decoder，或可识别文本及时长、声学 decoder、波形生成边界的完整图；时长展开和组件串接留在宿主端 | 4/5（组件） |
| TTS 声学生成 | 流／扩散估计 | 确定性单步 estimator，或可识别固定状态更新链的完整图；噪声、条件构造及其他采样步骤须按组件边界处理 | 5/5（组件） |
| TTS 波形生成 | GAN／并行卷积声码器 | 以标准 ONNX 算子导出的生成器；可对已知转置卷积错误做数值对照后的改写，输入帧数仍受目标内核限制 | 5/5 |
| TTS 波形生成 | 频谱预测和波形后处理 | 三输出频谱组件，或可识别的单输出波形图；逆 STFT、分块拼接或 INT16 PCM 后处理按产物约定留在运行端 | 5/5（部分需后处理） |
| 文本决策的骨干组件 | 固定长度 token 编码 | 整数 token 到浮点隐藏状态的编码图；分词、有效位置选择、评分及校准不在 OM 内 | 5/5（骨干组件） |

成功数量按[冻结的 30 份实验清单](scripts/experiment-catalog.json)中**不同 ONNX 源文件**统计：先前完整回归成功 18 份，随后对另外 11 份分别完成服务器 ATC 编译，累计 **29/30**；Clarvia 尚未生成 OM。`（组件）` 表示从完整源图提取的组件成功编译，不表示原完整模型端到端可用。各项使用记录中的固定输入和不同批次的适配流程，累计数不是一次统一运行的成功率，也不是对任意同类 ONNX 的成功率；服务器编译成功不等于板端加载、数值或音质通过。

**已复编范围：**在这台服务器的 CANN 8.0.0／`Ascend310B1` 配置下，冻结清单里历史成功的 18 份 ONNX 按原固定配置重新编译均成功，共 20 份非空 OM。该证据支持这些固定配置的可重复编译；新模型按上面的适配与验收流程处理，不借用旧模型的结果作成功证明。

类别级编译认证另使用 `--profile ID` 选择固定的导出结构、尺寸和 CANN 目标配置；不传 `--profile` 的原有分组命令仍只做通用契约检查。一个认证配置不能代表同类别的其他导出结构。认证范围和验收规则见[认证配置说明](docs/model-groups.md#类别级编译认证)，模型获取和派生步骤见[认证资产复现](docs/certification-assets.md)。

通用入口按版本化的导出契约处理模型，显式分组不要求登记模型名或计算图指纹。契约要求 batch 1、受支持的输入输出类型和完整固定输入。对 CTC、并行声学、波形生成和文本编码器，仅因中间或输出形状无法静态证明而被拒绝时，`--plan`／`--compile` 会尝试让 ATC 验证原图。标量 8 位动态量化的文本编码器可走受限的浮点算子展开；CPU 对照通过后才编译。单声道波形图若只在末端将浮点波形缩放并转成 INT16 PCM，脚本可提取浮点组件，记录必须在运行端执行的后处理，并在 CPU 对照通过后编译。ATC 因高版本 opset 无法解析时，脚本可尝试受限的 opset 17 规范化，并在 CPU 对照通过后重编译；已知的转置卷积错误还可触发二次改写与对照。其他量化、控制流和接口不符不会被这些后备路径放行。SenseVoice INT8 单独使用量化与 mask 适配。参考登记用于补充分组、尺寸和角色默认值。完整范围见[导出契约说明](docs/model-groups.md#按导出契约复用)，各类别比较和证据见[选型调研](docs/speech-research.md)。

## 检查、准备与编译

```bash
bash onnx_to_om.sh --recognize /path/to/model.onnx
bash onnx_to_om.sh --list-groups
bash onnx_to_om.sh --describe-contract ctc

# Inspect only: no candidate files and no ATC.
bash onnx_to_om.sh --plan /path/to/model.onnx --group ctc \
  --input-shape 'features:1,256,80;lengths:1'

# Save a prepared ONNX, without ATC.
bash onnx_to_om.sh --prepare /path/to/model.onnx --group ctc \
  --input-shape 'features:1,256,80;lengths:1' --output ./output/check

# Compile explicitly, using a new output prefix.
bash onnx_to_om.sh --compile /path/to/model.onnx --group ctc \
  --input-shape 'features:1,256,80;lengths:1' --output ./output/build
```

示例输入名和尺寸必须替换为模型的实际接口，静态输入可省略 `--input-shape`。存在多个候选主输入／输出时，用 `--feature-input`／`--primary-output` 明确选择。文本骨干改用 `--token-input` 指定整数 token 输入，不能与 `--feature-input` 同时使用。

分组准备流程展开本地函数、删除无用计算、绑定固定尺寸、推断形状、折叠整数形状表达式，并清理无用域声明。源图不覆盖，源 ONNX 和外部权重变化时停止。**`--plan` 只读，`--prepare` 仅生成候选 ONNX，`--compile` 才调用 ATC。** 下文的位置参数入口则会直接转换，不是只读检查。

对不属于上述语音分组、但输入均可固定的标准 ONNX，可先尝试保留完整图接口的原图直编入口：

```bash
ONNX_PYTHON=/path/to/cann-python bash onnx_to_om.sh \
  /path/to/model.onnx ./output/direct 'input:1,128;mask:1,128'
```

这里的输入名和尺寸必须来自实际 ONNX；静态图可省略第三个参数。此入口通常先提交原图给 ATC，失败后按日志尝试已有后备处理，不要求模型属于某个语音类别。ATC 若因缺少共享库而退出，报告标记 `environment_failed` 并停止图变换；先加载 CANN 环境、把 toolkit 的 `x86_64-linux/devlib` 加入 `LD_LIBRARY_PATH` 后再重试。对于含确定性 `If` 的图，启用 `AUTO_FALLBACK=1` 时会先按指定尺寸做 ONNX Simplifier 简化，只有两组 ONNX Runtime CPU 对照通过才优先提交简化图；对照失败则回到原图，不提交该简化候选。简化需要 `onnxsim` 和 `onnxruntime`，可用 `ONNX_RUNTIME_PYTHON` 指向安装了这两个包的 Python。命中已知 CANN 1D 转置卷积错误时，可对常量权重来自 `initializer` 或标准 `Constant` 节点的确定性图做受限改写；含标准 `RandomNormal`／`RandomNormalLike`／`RandomUniform`／`RandomUniformLike` 的图，还须提供两份有效输入 NPZ：`ONNX_PARITY_INPUTS='/path/a.npz;/path/b.npz'`。对照工具仅在临时 CPU 副本中给相同随机节点设相同种子，不改变待编译图。命中固定尺寸的跨步 `Slice` 内核越界错误时，可将常量跨步 `Slice` 改写为 `Gather`。这些改写都必须通过两组原图与候选图的 CPU 输出对照才重编；Dropout、Loop、Scan 等图不走随机图转置卷积重试。`ONNX_PYTHON` 所属环境会同时用于 ATC 的 Python 辅助程序。服务器生成 OM 不证明板端加载、数值精度或完整任务可用。

### 自动选择编译路径

`--auto-plan` 只读检查 ONNX，列出能尝试的路径及其产物范围；`--auto-compile` 才运行 ATC。动态输入可提供两份字段名、类型和形状一致的原图输入 NPZ，入口从中选取固定尺寸；也可显式传 `--input-shape`。这只固定尺寸，不把任意样本当成模型精度证明。

没有输入 NPZ 或显式形状时，自动入口会尝试解释 ONNX 中常见的符号维度：batch 默认 1，文本序列默认 128 token，特征时间默认 128 帧，原始波形默认 16000 采样点，图像高宽默认 224。维度名缺失或无语义时，二维整数 token、已识别的二维波形、仅一个时间轴待定的三维浮点特征，以及能确定通道轴的四维图像也可按输入类型与轴位置选档；其他未知轴仍需显式给形状。可用 `--tokens`、`--frames`、`--audio-samples`、`--image-size` 覆盖；`auto-report.json` 记录 `profile_source` 和 `profile_assumptions`。单个输入超过 1600 万元素会拒绝自动选档。自动选档遇到 ATC 的 `block_numer` 超过 32767 错误时，会依次尝试更短的 token／帧档位，最终形状和首档分别记在 `input_shape`、`initial_input_shape`；每档有独立日志。显式形状和 NPZ 样本不自动降档。自动选档是编译配置，不保证该长度适合模型任务；ATC 成功仍需实际输入和板端验证。

对于能自动识别采样更新链的 flow 图，`--generate-inputs` 可免去手工制作两份 NPZ。可以显式指定静态输入形状；若图的动态维度名能明确识别为 batch、time／sequence 或 frame，也可省略形状，默认选 batch=1、token=128、frame=128，并在 `profile_source` 记录自动选档。脚本尝试生成不同输入，要求原始 ONNX 在 CPU 上实际执行成功、输出有限且输出形状一致；随后仍由现有流程核对提取组件的边界数值。无法解释的符号维度须显式给形状。探测失败会记录日志并继续尝试原图直编；生成的样本只是编译辅助输入，不代表真实业务输入。

```bash
ONNX_RUNTIME_PYTHON=/path/to/onnxruntime-python \
  bash onnx_to_om.sh --auto-plan MODEL.onnx --inputs sample-a.npz --inputs sample-b.npz

ONNX_RUNTIME_PYTHON=/path/to/onnxruntime-python \
  bash onnx_to_om.sh --auto-plan FLOW.onnx --generate-inputs

source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:${LD_LIBRARY_PATH:-}"
ATC_HOST_ENV_OS=linux ATC_HOST_ENV_CPU=aarch64 \
ONNX_PYTHON=/path/to/cann-python ONNX_RUNTIME_PYTHON=/path/to/onnxruntime-python \
  bash onnx_to_om.sh --auto-compile MODEL.onnx \
  --inputs sample-a.npz --inputs sample-b.npz --output ./output/auto

ATC_HOST_ENV_OS=linux ATC_HOST_ENV_CPU=aarch64 \
ONNX_PYTHON=/path/to/cann-python ONNX_RUNTIME_PYTHON=/path/to/onnxruntime-python \
  bash onnx_to_om.sh --auto-compile FLOW.onnx --generate-inputs \
  --output ./output/auto-flow
```

策略按识别到的完整并行图拆分、固定流采样链、可自动识别的分组、原图直编依次尝试；缺少有效条件的策略不会运行。前两者产出组件 OM，需要宿主衔接；原图直编产出保留原 ONNX 接口的 OM。每次尝试独立留日志，`auto-report.json` 标记选中路径、产物范围及未运行的板端验证。每条策略默认最多运行 900 秒，可用 `--timeout N` 调整；ATC 缺共享库时立即停止，不把环境故障当成图失败继续尝试。此调度器组合已有转换能力，不意味着所有标准 ONNX 都有可编译的实现。

在本服务器 `Ascend310B1` 目标下，统一入口对原清单中的 Aurora CTC ONNX 以 `input_features:1,256,80` 直编成功，生成 4,022,368 字节 OM，报告位于 `/root/my_project/var/onnx-category-30/direct-probe/ctc-aurora-auto-unified/auto-report.json`。这与此前成功的 Aurora 是同一份 ONNX，不计作新增模型；该次 OM 未做板端验证。完整 Matcha 与并行 OptiSpeech 的只读规划分别识别到固定采样组件及三组件路径，实际分支编译证据见前文各自的报告。

无需手填输入形状的统一入口还在 Aurora CTC 自动选择 128 帧并直编出 4,011,298 字节 OM，在 multilingual MiniLM 自动选择 128 token 并直编出 235,718,757 字节 OM；报告分别位于 `/root/my_project/var/onnx-category-30/direct-probe/aurora-auto-profile-20261125/auto-report.json` 和 `/root/my_project/var/onnx-category-30/direct-probe/minilm-auto-profile-20261125/auto-report.json`。Turkish GAN 自动首选 128 帧时触发 CANN 8.0.0 的转置卷积块数上限，64 和 32 帧仍失败，16 帧通过分组入口生成 29,403,441 字节 OM；四档及耗时记录于 `/root/my_project/var/onnx-category-30/direct-probe/gan-turkish-auto-retry-20261125/auto-report.json`。这三份都属于此前已编译过的 ONNX，本次验证的是**不提供形状时**的入口与受限重试；新产物未做板端运行。

对冻结的 30 份实验 ONNX，当前 `--auto-plan` 在不提供形状时均能列出至少一条候选路径；这只是规划覆盖率，不是 30/30 编译成功。另按历史固定配置在当前服务器 CANN 8.0.0／`Ascend310B1` 上对原先成功的 18 份逐一重编：**18/18 成功、0 失败，生成 20 份非空 OM**。其中 12 份复跑命令与旧命令等效，另 6 份 `hifigan` 因实验运行器新增参数，又按旧命令仅改变输出目录补编，均成功。源哈希、分组、形状、产物数量与文件哈希的核对记录位于 `/root/my_project/var/onnx-category-30/regression-20261125/`。该回归证明上述 18 个固定配置没有发现编译退化，尚未重新验证板端加载、数值或任意新 ONNX 的成功率。

对原 Aurora CTC 图只把输入的 `frames` 维度名改为无语义的 `unlabeled_axis`，自动入口仍选出 `input_features:1,128,80`，并在上述 CANN 环境实际编译出 4,011,331 字节 OM；源图与编译报告位于 `/root/my_project/var/onnx-category-30/direct-probe/aurora-anonymous-profile-20261125.onnx` 和 `/root/my_project/var/onnx-category-30/direct-probe/aurora-anonymous-profile-cann-20261125/auto-report.json`。这验证了维度名缺失时的候选选档与 ATC 路径，不是另一份独立模型，也没有板端验证。ATC 若报告 `python3-config --prefix` 初始化错误，统一入口会将其标为 `environment_failed`，提示换用兼容的 `ONNX_PYTHON`，不继续尝试其他图路径。

原 WenetSpeech Yue CTC 图另以 `--auto-compile --frames 256` 运行，未手填完整输入形状。自动入口选出 `x:1,256,80;x_lens:1`；分组因完整图的控制流拒绝后，原图路径自动简化 `If` 并改写跨步 `Slice`。两组 CPU 对照的 logits 最大绝对误差为 `2.10e-5`，ATC 生成 175,246,980 字节 OM；报告在 `/root/my_project/var/onnx-category-30/direct-probe/wenet-unified-no-shape-20261125/auto-report.json`。这是前文同一份 WenetSpeech Yue ONNX 的统一入口复测，不增加独立模型数量；尚未板端加载或验证识别结果。

使用 `--generate-inputs` 对原清单中的 `flow-matcha-female-3` 完整图执行了统一入口，CPU 先从六组候选中找到两组同形状输入，自动提取的两步组件与原图在两组输入上的边界输出逐元素相同；随后服务器 ATC 生成 24,844,795 字节的组件 OM，报告位于 `/root/my_project/var/onnx-category-30/direct-probe/matcha-unified-generated-20261125/auto-report.json`。这与此前已编译的 female-3 是同一份 ONNX，不计作新增模型；板端尚未运行该次 OM。

同一命令另对清单中的 female-1、female-2、male-2、male-3 四份不同权重导出成功，连同 female-3 共 **5/5** 份完成自动输入探测、两组原图与提取组件的 CPU 边界对照及服务器 ATC 编译；组件 OM 分别为 24,844,813、25,398,551、25,405,996、25,405,996 字节，报告位于 `/root/my_project/var/onnx-category-30/direct-probe/matcha-<模型>-unified-generated-20261125/auto-report.json`（female-3 使用上一段的路径）。这是旧版实验表中 flow 0/5 之后的单独复测，统计对象是两步采样组件，不是完整图的端到端执行；五份 OM 均未做板端运行。输入探测可能在其他 flow 导出上失败，失败时保留 `generated-inputs.log`，不会把生成的任意输入视作精度证明。

对 female-3 另以**不指定输入形状**的 `--auto-compile --generate-inputs` 复测，自动选择 `x:1,128;x_lengths:1;scales:2;spk_emb:1,64`，两组 CPU 边界输出仍逐元素相同，服务器 ATC 生成 25,208,288 字节组件 OM；报告在 `/root/my_project/var/onnx-category-30/direct-probe/matcha-female-3-no-shape-20261125/auto-report.json`。这只是同一 ONNX 的另一固定档位，既不是第六份模型，也没有板端验证。

### 完整 ONNX 的组件审计

完整图可先运行 `bash onnx_to_om.sh --full-plan MODEL.onnx --group parallel-acoustic --input-shape 'text:1,128'`。若整图不满足单组件契约，输出会列出带形状、扇出和跨模块信息的候选边界，状态为 `requires_boundary_review`。候选只是审阅线索，不是自动认定的正确拆图。确认边界后，提供 JSON 清单：

```json
{
  "source_sha256": "<原始 ONNX 的 SHA256>",
  "components": [
    {
      "id": "decoder",
      "group": "parallel-acoustic",
      "inputs": ["expanded_hidden"],
      "outputs": ["mel"],
      "input_shape": "expanded_hidden:1,128,256",
      "feature_input": "expanded_hidden",
      "primary_output": "mel"
    }
  ],
  "host_node_indices": []
}
```

若边界缺少 ONNX 类型／形状信息，可给组件加 `boundary_shapes`，格式如 `expanded_hidden:float32:1,128,256`；确需补输出轴时用 `unsqueeze_outputs`，如 `mel:0`。`host_node_indices` 只允许形状、随机数和控制操作；已确认是时长展开或输出整理的宿主计算可用 `host_stages` 标明算子序号范围、`reason`（`length_regulation`／`postprocess`）和具体 `review` 说明。审计拒绝宿主阶段直接消耗非标量浮点权重，但清单不能代替人工检查数据流。清单按源图算子序号审计；源 ONNX 的哈希变化后必须重新审阅。

对缺少静态边界形状、但已有有效完整图输入的模型，通用提取工具可用 `--probe-inputs` 观测并固定所选边界，无需逐个手填 `--shape`：

```bash
ONNX_RUNTIME_PYTHON=/path/to/onnxruntime-python \
  "$ONNX_PYTHON" scripts/extract_subgraph.py MODEL.onnx component.onnx \
  --input expanded_hidden --input decoder_mask --output mel \
  --probe-inputs sample-a.npz --probe-inputs sample-b.npz
```

每份 NPZ 必须包含原图全部输入；工具先确认原图可执行，再临时暴露中间张量，观测类型和尺寸。提取组件若还直接使用原图输入，工具会自动把它补入组件接口，并在结果中列出 `auto_source_inputs`。两组输入的边界尺寸不同、与源图已写明的静态尺寸冲突，或原图／提取图无法校验时会停止。观测只能证明这几组输入的形状，不能证明其他 token 长度或数据值仍适用；编译前仍须确定计算边界并对照原图输出。工具支持外部权重文件，不修改源图。

```bash
bash onnx_to_om.sh --full-plan MODEL.onnx --manifest boundaries.json
bash onnx_to_om.sh --full-prepare MODEL.onnx --manifest boundaries.json --output ./output/full-prepared
bash onnx_to_om.sh --full-compile MODEL.onnx --manifest boundaries.json --output ./output/full-compiled
```

完整图入口检查所有原图算子和输出都被清单覆盖，逐个抽取组件后调用同一分组准备／ATC 流程；只要一个神经组件失败，整图就不算成功。`full-graph-report.json` 记录各组件结果。这个入口尚不能从任意完整图自动推断正确的神经／CPU 边界，也不提供板端执行编排；完整模型可用还需验证各组件连接、ONNX 数值和板端运行。

对具有 `x`／`x_lengths`／`scales` 到 `wav`／`wav_lengths`／`durations` 接口、并能识别 feature upsampler、decoder mask、声学输出及波形生成器边界的并行 TTS 导出，可以试用自动分区入口：

```bash
ONNX_RUNTIME_PYTHON=/path/to/onnxruntime-python \
  bash onnx_to_om.sh --auto-parallel-plan MODEL.onnx
ONNX_RUNTIME_PYTHON=/path/to/onnxruntime-python \
  bash onnx_to_om.sh --auto-parallel-compile MODEL.onnx --output ./output/auto
```

编译前须加载 CANN 环境，设置带有兼容 ONNX／NumPy 1.x 的 `ONNX_PYTHON`；`ONNX_RUNTIME_PYTHON` 须能导入 `onnxruntime`。跨架构 ATC 还需按本仓库其他编译命令设置 host 环境与开发库路径。它按输入输出的类型／维度、节点连接和 decoder 布局生成三组件清单，不依赖导出器给节点或张量起的名字；声学到波形的卷积权重可由 initializer 或标准 `Constant` 提供。流程审计全部原图节点；目前覆盖三维浮点 mask 的 `[0,2,1]` 声学输出，以及二维浮点和布尔 mask 的 `[1,2,0]` 声学输出。准备后自动寻找两组确实展开到固定 128 帧的 token 输入，逐一比较原图与提取图的组件边界，全部通过后才编译。可用 `--tokens N --frames N` 改档位；找不到对应帧数的测试输入时停止。结果、清单、输入和日志保存在输出目录，OM 位于 `compiled/`。该规则只覆盖识别到的图结构，不从任意完整 ONNX 推断组件，也不提供宿主长度展开或板端 TTS 编排。`--auto-parallel-prepare` 可只做提取和 CPU 对照。

对可识别的采样图，另有按数据流寻找**第一步**估计网络的入口：一处 `RandomNormalLike` 生成初始状态，第一轮状态由 `Add` 合并当前状态与缩放后的估计输出。它从两者之间的依赖推导边界，不依赖模型文件名或节点名；其他图结构会明确拒绝。调用方须提供两份能在原图执行、且该组件边界形状一致的 NPZ：

```bash
ONNX_RUNTIME_PYTHON=/path/to/onnxruntime-python \
  bash onnx_to_om.sh --auto-flow-plan MODEL.onnx
ONNX_RUNTIME_PYTHON=/path/to/onnxruntime-python ONNX_PYTHON=/path/to/cann-python \
  bash onnx_to_om.sh --auto-flow-compile MODEL.onnx \
  --inputs sample-a.npz --inputs sample-b.npz --output ./output/flow-step
```

`--auto-flow-prepare` 只提取并对照 CPU 输出；编译还须加载 CANN 环境。流程会观测固定的状态、条件与 mask 形状，自动补齐仍被组件读取的原图输入，比较原图与组件两组边界输出，通过后才走通用 `flow-estimator` 分组。若中间形状无法由 ONNX 静态推断，但**原图已声明固定且与状态相等的输出形状**，分组允许 ATC 验证该组件；仍需检查生成 OM 的板端数值。这里仅得到特定帧数、第一步固定时间的组件 OM；后续迭代、噪声生成、波形生成和宿主编排尚未覆盖，不能称完整 TTS 编译成功。

同一入口可加 `--scope all`，沿初始状态的直接 `Add` 更新链提取所有可识别的固定采样步，输出最后一次状态更新结果；两组原图边界输出对照通过后，按观测到的固定输入形状走通用 ATC 入口。它要求每一步由常量缩放后的估计值更新状态，遇到分支、随机算子或控制流会拒绝。跨架构编译须先加载 CANN 环境，设置 `ATC_HOST_ENV_OS=linux ATC_HOST_ENV_CPU=aarch64`，并把 `$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib` 加入 `LD_LIBRARY_PATH`（完整命令见下文编译示例）。例如 `bash onnx_to_om.sh --auto-flow-compile MODEL.onnx --scope all --inputs sample-a.npz --inputs sample-b.npz --output ./output/flow-sampler`。此 OM 仍以初始状态和条件张量为输入；噪声、条件构造与后处理需由宿主提供，板端执行和数值尚须验证。

有真实输入 NPZ 时，可用 `python3 scripts/check_full_graph_parity.py MODEL.onnx --manifest boundaries.json --extracted-dir ./output/full-compiled --inputs input.npz --report parity.json` 对照原图和每个提取子图的边界输出。该工具需要 `onnxruntime`；数值对照仍不等于 OM 数值对照。

扩大适用范围的[30 份实验清单](scripts/experiment-catalog.json)已固定公开提交、文件大小和 SHA256：六组各 3 份开发样本、2 份留出样本，单份 ONNX 与外部权重合计不超过 2 GB，并排除原认证及后来 6 份已用样本的哈希。原始候选路径见[选择快照](scripts/experiment-seeds.json)。清单冻结后才统计首轮编译率；通用改进、板端冒烟和原有 18 项认证分别记录。

2026-11-24 在本服务器 CANN 8.0.0、`Ascend310B1` 目标下，首轮 5/30 编译成功；改进后 14/30，其中开发集 9/18、留出集 5/12：

| 分组 | 首轮 | 改进后 |
|---|---:|---:|
| CTC | 1/5 | 4/5 |
| 并行声学 | 0/5 | 1/5 |
| 流估计 | 0/5 | 0/5 |
| GAN 声码器 | 3/5 | 5/5 |
| Vocos | 0/5 | 1/5 |
| 文本编码器 | 1/5 | 3/5 |

首轮 5/5、改进后 14/14 组产物通过了目标板 ACL 加载、一次合成输入执行和有限值输出检查；这是固定配置的冒烟测试，不证明真实任务输出或音质。并行声学成功项是 [OptiSpeech bookbot 的人工审阅拆图清单](scripts/experiment-boundaries/parallel-optispeech-bookbot.json)：862 个原图算子全部覆盖，三个组件各自编译成 OM；固定输入下提取子图与原图四个边界输出的 CPU 最大绝对误差均为 0，三个 OM 已分别在板端通过检查。98 个宿主节点尚无端到端板端编排，因此不能据此声称完整 TTS 已在板上运行。剩余失败包括完整 Matcha 图的随机采样、其他完整 OptiSpeech 图的数据相关输出、Vocos 波形导出与频谱组件接口不符、量化文本算子缺适配，以及一份 CTC 图的控制流。5/12 的留出集结果远低于 90%；这 30 份样本也不是对所有公开 ONNX 的随机抽样，且 Matcha 样本结构相近，不能用它们推出“任意第二栏模型 90% 可编译”。本次日志和板端结果位于 `/root/my_project/var/onnx-category-30/results-valid2/`，此前的开发样本失败尝试保存在同一目录的 `*.before-full-graph` 等旁路目录中。

上述 14/30 是固定实验当时的结果，不是通用脚本的支持上限。2026-11-24 重新完整运行同一清单后，服务器编译成功 **18/30**：CTC 4/5、并行声学 1/5、单步 flow 0/5、GAN 波形 5/5、Vocos 清单 3/5、文本编码器 5/5；开发样本 12/18、留出样本 6/12。18 项中 17 项走自动分组和通用重试，1 项 OptiSpeech bookbot 使用人工审阅的完整图拆分清单。新增成功项是 MiniLM、Koko 波形图、Arabic 波形图和标量动态量化的 BGE 文本图。转置卷积和量化改写均先做两组输入的原图与候选图 CPU 对照；这些路径不依赖模型名。量化路径仅接收 `QuantizeLinear` 的标量 INT8／UINT8 参数、仅供 `MatMulInteger` 使用的量化输出，以及标量常量零点；它用 FP32 表示量化整数，不能把两组 CPU 对照当成对所有输入的等价保证。当前完整回归记录在 `/root/my_project/var/onnx-category-30/results-current/`，这批产物未逐项做板端冒烟；此前 Koko 自动路径的 OM 单独通过了板端 ACL 加载和有限值检查。改写需要安装 `onnxruntime` 的 Python；若当前转换环境未安装，可设置 `ONNX_RUNTIME_PYTHON=/path/to/python`，未通过 CPU 对照就不会发布改写产物。18/30 也不能推断任意公开 ONNX 的成功率。

同日单独复测了原清单中此前失败的 `vocos-tw-asante-decode/F5_Decode.onnx`。这实际上是单声道波形输出图，不是三频谱输出的 Vocos 组件。通用入口自动识别主特征输入，原图 opset 20 触发 ATC 解析错误后，受限规范化到 opset 17；接着由已知 `Conv2DTranspose` 错误触发两处 1D 转置卷积改写。两段改写均通过两组 ONNX Runtime CPU 对照，ATC 最终生成 104,144,099 字节的 OM，结果位于 `/root/my_project/var/onnx-category-30/results-opset/final/vocos-tw-asante-decode/`。这是一项新增的单独编译证据，未重新运行完整 30 项清单，也未做板端 ACL 或 OM 数值验证。

原清单中此前失败的 `vocos-f5-decode/F5_Decode.onnx` 也单独通过了自动入口。原图输出 INT16 PCM；脚本将末端 `浮点波形 × 32767 → INT16` 留在运行端，提取归一化浮点波形组件，两组 CPU 输入经后处理后与原图逐元素相同。已知转置卷积错误触发的改写也通过 CPU 对照，最终生成 93,290,686 字节 OM 和必需的 `model.postprocess.json`，见 `/root/my_project/var/onnx-category-30/results-pcm/final/vocos-f5-decode/`。OM 输出是浮点波形，不能当作原图的 INT16 输出直接使用。该项未做板端验证，也未计入上文旧版完整回归的 18/30 数字。

`parallel-optispeech-convnext/model.onnx` 是另一项独立新增成功：自动分区入口审计了 569 个原图节点，其中 473 个进入三份神经组件、96 个留作受限的宿主计算；两组自动找到的 128 帧输入下，四个组件边界输出与原图逐元素相同。服务器 ATC 生成三份 OM（约 51 MB 文本及时长、4.6 MB 声学 decoder、21 MB 波形生成），结果位于 `/root/my_project/var/onnx-category-30/results-auto-parallel/final/parallel-optispeech-convnext/`。同一入口也在 Bookbot 导出上通过自动提取和两组 CPU 对照。ConvNext 的 OM 未在板端验收，宿主计算和三个 OM 尚未串成端到端 TTS；这两份结构证据不能外推到其他并行 TTS 导出。

自动分区随后增加了另一种声学输出布局及二维浮点／布尔 mask 边界，并分别编译了原清单中的 `parallel-optispeech-emily/model.onnx` 与 `parallel-optispeech-mike/model.onnx`。Emily 的 569 个原图节点中，476 个归入三个神经组件、93 个归入宿主步骤；Mike 对应为 610、515、95。两份图各自的两组 128 帧输入下，四个组件边界输出与原图逐元素相同；服务器 ATC 各生成三份 OM，结果位于 `/root/my_project/var/onnx-category-30/results-auto-transformer/final/`。这两项是单独复测，未计入上文 18/30 的旧版完整回归；未做板端运行或端到端 TTS 验证。当前自动拆分仍依赖可识别的导出接口和数据流，不能据此推断任意并行 TTS 导出都能自动处理。

另将 Emily 的内部节点名全部清空、输入输出改为其他名称后，以同一 `--auto-parallel-compile` 入口重新运行。569 个节点仍全部覆盖，两组输入的四个 CPU 边界输出误差均为 0，服务器 ATC 生成三份 OM（47,340,301、2,457,941、16,854,849 字节）。报告在 `/root/my_project/var/onnx-category-30/direct-probe/emily-renamed-compiled/auto-report.json`。此试验与原 Emily 是同一计算图，不能算新的模型或提高样本成功率；它验证了导出名称变化不会阻断这条结构路径。新增加的 `Constant` 权重来源仅通过合成图边界审计，尚无真实导出编译证据。

原图直编入口也在 `vocos-arabic/model.onnx` 上单独复测：原图 ATC 命中已知转置卷积错误，自动改写后两组 CPU 波形输出最大绝对误差为 `2.15e-6`，重编生成 30,642,377 字节 OM。报告位于 `/root/my_project/var/onnx-category-30/direct-probe/arabic-generic.report.json`。这验证了不经语义分组的通用重试流程；它与旧回归中的 Arabic 分组成功项是同一 ONNX，不能重复计入成功模型数，且该次 OM 未做板端验证。

控制流另做了独立试验：`scripts/lower_if_to_where.py` 将 WenetSpeech Yue 的 37 个确定性 `If` 展开，两组长度输入的 ONNX Runtime 输出与原图逐元素一致；ATC 在后续 `Add` 内核的 TBE 编译阶段失败。因此该展开工具尚未接入默认转换入口。后续直接用原图 ATC 也在动态 `Add` 内核失败；改由通用入口固定 `x:1,256,80;x_lens:1` 并自动简化，37 个 `If` 消失，原图与简化图两组 CPU 输出最大绝对误差为 `2.10e-5`。简化图的 ATC 又触发 CANN 8.0.0 跨步 `Slice` 内核越界；通用入口自动把两处常量跨步 `Slice` 改为 `Gather`，再次通过两组原图 CPU 对照，最终生成约 168 MB 的 OM。报告在 `/root/my_project/var/onnx-category-30/direct-probe/wenet-auto-final.report.json`。这是旧版 18/30 完整回归之后的单独新增服务器编译成功证据，尚未进行板端加载和真实语音识别验证；不能计入旧回归数字，也不能据此推断所有含 `If` 的模型均可编译。

另一种完整图 `parallel-clarvia/model.onnx` 的原图 ATC 首先报 `Conv2DTranspose` 的 `input_size` 为 INT64；四个对应 1D 转置卷积的权重来自标准 `Constant` 节点。通用改写器现可处理这种常量来源；两份有效输入的随机图对照在临时副本中固定相同随机种子，原图与改写图的波形最大绝对误差低于 `7.5e-8`，时长输出相同。改写后的完整图进入 ATC 算子编译后在 `tiling offset out of range` 警告处长期没有推进，试验被中断；**没有生成 OM**。保留的候选图和 ATC 报告在 `/root/my_project/var/onnx-category-30/direct-probe/clarvia-convtranspose.onnx` 与 `clarvia-rewritten-atc.report.json`。这项结果只验证了转置卷积改写的数值，不证明 Clarvia 完整图可由当前 CANN 8.0.0 编译。

流估计另有独立新增成功：自动首步入口在两份不同权重的完整 Matcha-TTS-PL 导出上识别到相同的数据流边界，但观测帧数分别为 120 与 188。两份提取组件与各自原图的两组 CPU 边界输出最大绝对误差均为 0；`flow-matcha-female-1` 通过统一 `--auto-flow-compile` 入口生成 24,454,164 字节 OM，报告在 `/root/my_project/var/onnx-category-30/direct-probe/matcha-female-1-auto-compiled/auto-report.json`。`flow-matcha-female-3` 的相同组件经提取后也由通用 `flow-estimator` 分组单独编译成功。这两项未在板端验证，也未计入旧版 18/30 完整回归；只覆盖完整图的第一步估计，不代表整个 Matcha 模型已编译。

继续用 `--scope all` 在两份不同权重的完整 Matcha 导出中识别并提取两次固定状态更新，各有 2326 个节点。两份各自的两组原图边界对照最大绝对误差均为 0；统一入口在服务器分别为 `flow-matcha-female-3` 的 120 帧配置生成 25,392,675 字节 OM，为 `flow-matcha-female-1` 的 188 帧配置生成 25,388,470 字节 OM。报告分别见 `/root/my_project/var/onnx-category-30/direct-probe/matcha-female-3-all-auto-complete-env/auto-report.json` 与 `/root/my_project/var/onnx-category-30/direct-probe/matcha-female-1-all-auto/auto-report.json`。这些产物的输入是初始噪声状态、声学条件、mask 和说话人嵌入，输出是最后的声学状态；原图的前置条件构造和后处理仍在 OM 外。尚未进行板端 ACL 运行或数值对照。

```bash
python3 scripts/validate_experiment.py scripts/experiment-catalog.json

# 先跑 18 份开发样本，再用同一命令将 split 改为 holdout 跑 12 份留出样本。
/path/to/cann-python scripts/run_experiment.py scripts/experiment-catalog.json \
  --assets-root /path/to/assets --results-root /path/to/results \
  --phase initial --split development --skip-existing

# 按原编号汇总，未运行的样本仍计入分母。
python3 scripts/report_experiment.py scripts/experiment-catalog.json \
  /path/to/results --phase initial

# 成功生成 OM 后，单独做板端 ACL 冒烟。
/path/to/cann-python scripts/run_experiment.py scripts/experiment-catalog.json \
  --assets-root /path/to/assets --results-root /path/to/results \
  --phase initial --case ctc-aurora --board-only
```

实验运行器默认经镜像站用 `aria2c` 多连接下载，下载后逐项核对文件字节数和 SHA256；`--download-connections 0` 改为单连接。服务器上的 ATC 需加载 CANN 环境及兼容的 NumPy 1.x Python，运行器会配置工具链的开发库路径。实验日志放在指定的 `results-root`，失败不会换样本或覆盖已有结果。`--phase final --boundary-root DIR` 可为审阅过的完整图清单选用 `DIR/<案例 ID>.json`，并逐个检查所有组件 OM；首轮始终使用原始通用分组入口。

两轮所有成功产物完成板端检查后，可先运行 `python3 scripts/cleanup_experiment.py scripts/experiment-catalog.json /path/to/results` 预览，再加 `--apply` 清理实验目录内的 OM、候选 ONNX、复制权重和 ATC 工作副本。2026-11-24 本次已清理约 11.27 GB；原始 ONNX、哈希、日志和结果 JSON 保留，服务器上的实验 OM 已不再可直接传板，需按记录重编。目标板 `om-smoke` 目录中的测试副本仍保留。

## 从服务器传到香橙派做运行检查

在能访问香橙派的 Windows 命令提示符或 PowerShell 中建立反向 SSH 通道，并保持该窗口打开：

```text
ssh -N -o ExitOnForwardFailure=yes -R 127.0.0.1:22221:BOARD_IP:22 root@SERVER_IP
```

`BOARD_IP` 是板端地址，`SERVER_IP` 是本服务器地址；换环境时替换为实际地址。Windows 到服务器可输入密码；自动化脚本从服务器登录板端时需要免交互 SSH 密钥，默认位于 `/root/.ssh/id_ed25519_orangepi_transfer`。若出现 `remote port forwarding failed for listen port 22221`，先检查服务器端口是否已有通道占用，以及服务器是否允许反向转发。

服务器编译生成非空 OM 后运行：

```bash
bash scripts/verify_om_on_board.sh /path/to/model.om
```

也可以将原来 `bash onnx_to_om.sh --compile ... --output PREFIX` 的命令改为下面的入口；编译成功后会自动传输并执行板端检查，编译失败则停止：

```bash
bash scripts/compile_and_verify_on_board.sh --compile /path/to/model.onnx \
  --group hifigan --input-shape 'mel:1,80,128' --output ./output/vocoder-128
```

脚本通过服务器本机的 `127.0.0.1:22221` 将 OM 和 ACL 冒烟测试脚本复制到板端 `/root/pipecat/test/onnx_om/om-smoke/<OM-SHA256>/`，核对传输前后的 SHA256，再在板端加载 OM、执行一次并读取各输出。返回的 JSON 中 `status=passed` 表示这次合成输入的加载、执行及有限值检查通过；它不证明与 ONNX 数值一致、真实输入音质或性能达标。默认以零值构造数据，并对已知的长度、mask 和位置输入填入基本有效值；遇到需要真实前处理输入或特殊约束的模型，应另做模型专用测试。

可用 `BOARD_SSH_TARGET`、`BOARD_SSH_PORT`、`BOARD_SSH_KEY` 和 `BOARD_SMOKE_ROOT` 覆盖目标账号／地址、端口、密钥和板端测试目录。脚本不会自动建立 Windows 到服务器的反向通道；SSH 和板端 ACL 环境必须先可用。

## 通用处理与兜底边界

| 阶段 | 当前行为 |
| --- | --- |
| 分组检查／准备 | 自动执行上述确定性规范化；控制流、真实自定义域算子、图内随机采样、未适配量化结构或仍无法固定输出的组件会停止 |
| 检查阶段已拒绝 | **目前不会自动转入完整的 onnxsim 简化重试**；`AUTO_FALLBACK=1` 也不能绕过这些检查。需要先提供合适的组件导出或经过验证的改图结果 |
| 通用分组已进入 ATC | 默认单次提交；显式设置 `AUTO_FALLBACK=1` 才启用原后端的函数展开、onnxsim 简化和形状推断重试 |
| 原位置参数入口 | 保留原重试行为；历史 SenseVoice 成功源图的 256 帧路径默认不重试。其他配置见下文 |
| 依然缺少芯片算子实现 | 图简化不一定能解决；需已验证的等价导出或专用适配，不保证自动修复 |

重试需要相应依赖，不会自动安装。完整参数和失败诊断见[高级说明](docs/advanced.md)。

已验证模型要求保留原精度和融合设置时，使用 `ATC_PRECISION_MODE` 与 `ATC_FUSION_SWITCH_FILE`；后者从首次编译生效，区别于最后阶段的融合重试。已有双语 Matcha 的源图恢复、旧脚本依据和无编译准备方法见[Matcha 案例复现](docs/matcha-reproduction.md)。

## 按计算方式归类的编译记录

x86_64 服务器上的 CANN 8.0.0 曾对下列 24 个固定配置实际生成目标为 `Ascend310B1` 的 OM，对应 23 份不同 ONNX。原有 18 项属于 2026-11-23 的[认证矩阵](certified-profiles.json)：最终门槛复核已有的真实 ATC 产物与哈希，没有重新编译 18 次。2026-11-24 另用通用分组入口编译 6 份新的 ONNX，并在目标香橙派上逐份通过 ACL 加载、一次执行和输出有限值检查；这 6 份 OM 及其 ATC 工作副本随后按要求删除，**没有加入 18 项认证配置，也不计为当前服务器上的 OM 文件**。

| 部分 | 已成功编译的路线与模型 | 原认证 | 本次新增 |
| --- | --- | ---: | ---: |
| ASR | CTC：SenseVoice FP32、FireRed FP32；GigaAM Multilingual FP32 256 帧 | 2 | 1 |
| TTS 声学生成 | 时长预测式并行组件：FastPitch、FastSpeech2、PrimeTTS decoder；Inflect-Nano encoder 128 tokens、decoder 128 帧 | 3 | 2 |
| TTS 声学生成 | 单步迭代扩散／流匹配组件：Koko、Matcha，分别按 `flow-estimator`／`matcha-estimator` 的固定配置编译 | 6 | 0 |
| TTS 波形生成 | GAN／并行卷积声码器：Arabic、soohyunn、Sopho HiFiGAN；Inflect-Nano 128 帧、Urdu 16 帧 | 3 | 2 |
| TTS 波形生成 | 频谱预测组件：16 kHz、Catalan 22 kHz Vocos；逆 STFT 在 OM 外 | 2 | 0 |
| 文本骨干 | Koko、MiniLM；GIST MiniLM，均为 128 tokens 的 `text-encoder` | 2 | 1 |
| 合计 | 18 项原认证加 6 项新增固定配置 | 18 | 6 |

原认证仅限[矩阵声明](scripts/certification-matrix.json)中的结构、输入形状和目标配置；新增 6 项是单独的实际编译与板端冒烟记录，不扩大认证范围。Urdu vocoder 的 64／128 帧 ATC 编译因转置卷积内核块数超过限制而失败，仅 16 帧成功。板端冒烟不证明与 ONNX 数值一致、真实输入音质或加速效果；原 18 项矩阵任务也没有逐项重新执行板端检查。[复跑命令与覆盖细节](docs/model-groups.md#类别级编译认证)及[资产复现步骤](docs/certification-assets.md)另见说明。

## 历史验证记录

已有具体 SenseVoice、Matcha、Vocos 图的板端历史记录。2026-11-20 的无编译实测中，6 个 Matcha estimator、2 个 Vocos 及 SenseVoice INT8／浮点图均通过相应入口的准备；Matcha／Vocos 的 9 个尺寸配置、27 组输入准备前后 CPU 输出逐元素一致。当时的通用入口相关 48 项测试通过，包含 192 个未登记合成导出的跨结构准备与数值对照，以及外部形状常量、条件形状和索引表达式回归，详见[历史实测范围](docs/model-groups.md#2026-11-20-本地-onnx-实测)。

当时的严格静态检查会拒绝 SenseVoice 浮点图的普通 `ctc` 入口；目前显式 `--allow-unproven-shapes` 可将该 FP32 图交给真实 ATC，已在服务器编译成功。完整 FastSpeech／FastPitch 仍需先导出固定边界的组件。

2026-11-23 在 x86_64 服务器上用 CANN 8.0.0、310B kernels 和 `Ascend310B1` 实际编译成功：微调 SenseVoice INT8 经适配后的浮点图、HiFiGAN、Vocos 16/22 kHz，以及浮点 FireRed ASR2 CTC。严格静态检查曾因输出形状未能由 ONNX 推断而拒绝 FireRed，后续显式让 ATC 验证原图后，通用 `ctc` 分组编译成功；量化 FireRed 的整数算子仍未获 ATC 解析器支持。完整 FastSpeech2 和 Matcha 分别因数据依赖的输出长度、随机采样被分组拒绝，固定边界的组件另行验收。服务器编译成功不等于香橙派上加载或推理正确。

CTC、`parallel-acoustic`、`hifigan` 和 `text-encoder` 的中间或输出形状若无法静态证明，`--plan`／`--compile` 会自动将原图交给 ATC 验证，也可显式设置 `--allow-unproven-shapes`；它仍检查接口、量化和随机算子，计划和结果会标记 `output_shape_proven=false`。`--prepare` 保持严格检查。跨架构编译时设置 `ATC_HOST_ENV_OS=linux ATC_HOST_ENV_CPU=aarch64`，入口会在 ATC 启动前检查目标库。编译报告中的 `compiled` 不代表板端加载或数值验证通过。

重新下载官方双语 Matcha 与 Vocos 后，按已记录流程准备成功，组件准备前后 CPU 对照通过；官方完整 TTS 的中文、英文及混合文本 CPU 合成均产出有效音频数据。全量 93 项测试通过，无失败、无跳过，包含文本分组的合成图测试。完整 Matcha 直接进入单步组件入口仍按随机采样边界拒绝，须先拆分，详见[官方下载实测](docs/model-groups.md#官方重新下载的双语-matcha-与-vocos)。测试运行真实 ONNX 简化及 CPU 数值对照，ATC 使用模拟程序；不代表真实 OM 编译已验证。OM 生成只证明编译完成，数值正确性和完整任务加速效果须另外验证。

## 第一次使用

```bash
git clone https://github.com/YuZhongFanXing/onnx_om.git
cd onnx_om
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash onnx_to_om.sh --check-env
```

私有仓库的 HTTPS 访问需要受邀账户的有效 Git 凭据。已克隆且位于该分支时，运行 `git pull --ff-only` 更新即可。

按环境检测输出选择已装 `onnx` 的 Python，例如 `export ONNX_PYTHON=/实际环境/bin/python`。缺失时按[依赖安装说明](docs/advanced.md#仅在检测到缺失时安装)补齐。ATC 已在板上安装；图简化重试需要 `onnxsim` 和 ONNX Runtime。转换过程中不会自动安装包。

## 位置参数入口：只提供模型路径

```bash
bash onnx_to_om.sh /root/models/sensevoice/model.int8.onnx
```

也可以打开 `onnx_to_om.sh`，只把顶部一行改为自己的路径：

```bash
MODEL_PATH="/root/models/sensevoice/model.int8.onnx"
```

然后运行：

```bash
bash onnx_to_om.sh
```

成功后生成同目录同名前缀的 OM，例如 `model.int8.om`。如需指定输出位置：

```bash
bash onnx_to_om.sh /root/models/sensevoice/model.int8.onnx ./output/sensevoice
```

输出前缀不带 `.om`。已存在的产物或工作目录不会覆盖；再次尝试时使用新的输出前缀。

## 位置参数入口的处理流程

1. 读取 ONNX 的输入名、类型、形状和 metadata，识别模型接口。
2. SenseVoice 自动探测量化子图与 mask。历史成功案例的源 SHA256 `c71f0ce0…a2cd51` 且选用 256 帧时，复用原 `export.py` 生成内嵌权重图；其他已识别结构走泛化适配。静态时间维沿用模型值，动态时间维默认 256 特征帧。
3. 其他静态模型沿用原形状；单输入 INT64 `input_ids` 文本图的动态长度默认 128 tokens。
4. 调用 ATC；失败后尝试 ONNX 本地函数展开、图简化和形状推断。opset 转换、融合开关和 msit 规则仅在明确指定时使用。
5. ATC 返回成功且产生非空 OM 才发布最终文件，保留原始模型、候选、日志和报告。

下面是位置参数入口的处理流程；分组入口按上文的检查、准备和显式编译流程执行。这不是模型内部逐节点的 ONNX 计算图。箭头表示执行顺序；某一步没有适用的候选图时会跳过。

```text
SenseVoice ONNX
    |
    v
读取接口、形状和 metadata -> 识别量化子图及 mask
    |
    v
准备 ATC 输入图
    |-- 历史成功源图 + 256 帧：复用旧 export.py 准备浮点图
    `-- 其他已识别结构：按实际图结构准备候选 ONNX
    |  （两条路径在此汇合）
    v
ATC 首次编译
    |-- 成功且产物非空 -> OM
    `-- 失败
         |-- 历史案例：默认停止；显式 AUTO_FALLBACK=1 才继续
         `-- 其他图：继续默认重试
                    |
                    v
             函数展开 -> 简化 -> 形状推断
              （每个候选图重新调用 ATC）
                    |-- 成功且产物非空 -> OM
                    `-- 仍失败 -> 日志和报告
```

```text
通用 ONNX + 外部权重文件（如果该 ONNX 使用外部权重）
    |
    v
读取输入名、类型和形状
    |
    v
选择编译形状
    |-- 静态输入：沿用 ONNX 形状
    |-- 单个动态 INT64 input_ids：默认 [1,128] tokens
    `-- 其他动态输入：需要显式提供具体形状
    |  （确定形状后继续）
    v
ATC 首次编译
    |-- 成功且产物非空 -> OM
    `-- 失败 -> 函数展开 -> 简化 -> 形状推断
                            （每个候选图重新调用 ATC）
                              |-- 成功且产物非空 -> OM
                              `-- 仍失败 -> 日志和报告
```

opset 转换、融合设置和 `msit` 的特定规则仅在显式配置后进入失败重试；文本编码器的 OM 不包含图外的分词与业务判定逻辑。

SenseVoice 默认用户无需填写输入名或形状。需要另一档长度时可使用 `SENSEVOICE_FRAMES=512 bash onnx_to_om.sh /path/to/model.onnx ./output/model512`。未知动态接口会明确停止；高级用户可通过第三个形状参数直接使用通用 ATC 路径，此时跳过模型专用适配。

## 输出与排查

| 文件 | 用途 |
| --- | --- |
| `<输出前缀>.om` | 成功生成的模型 |
| `<输出前缀>.group/` | 分组入口的 `plan.json`、候选图和 `result.json`；状态区分准备完成、编译完成和失败 |
| `<输出前缀>.sensevoice/` | SenseVoice 画像、前端 metadata、图准备及来源记录 |
| `<输出前缀>.atc.log` | 编译总日志 |
| `<输出前缀>.report.json`、`.work/` | 编译重试详情与候选产物 |

SenseVoice 准备阶段失败时，先看终端报错和 `.sensevoice/model-profile.json`；已进入 ATC 时看 `.atc.log`。`.report.json` 会列出各次尝试，并汇总能从 ATC 日志识别出的不支持算子。

## 位置参数入口失败后的处理边界

| 情况 | 当前流程 |
| --- | --- |
| ONNX 本地函数或冗余图结构妨碍 ATC 解析 | 使用 ONNX 官方函数展开、`onnxsim`、形状推断生成候选并重试；这些处理不能增加芯片的算子实现 |
| SenseVoice 已识别的 INT8 子图或 mask 结构 | 编译前使用本仓库已有板端案例的专用适配；未知结构会停止，不猜测改图方式 |
| 已确认是空 `Slice` 与 `Concat` 的兼容问题 | 可显式设置 `FALLBACK_MSIT_EMPTY_SLICE=1`，调用已安装的昇腾 msit `KnowledgeEmptySliceFix` 知识库 |
| 实际算子、数据类型或形状组合不受 CANN 8.0.0 / 310B1 支持 | 必须先定位具体节点，再找适用的官方知识库、等价导出方式或自定义算子；不存在按算子名称通用替换的规则 |

仅看到 `Concat` 报错不能断定是空 `Slice` 问题，因此 msit 规则默认不运行。确认匹配后，换一个输出前缀重试：

```bash
FALLBACK_MSIT_EMPTY_SLICE=1 bash onnx_to_om.sh /path/to/model.onnx ./output/model_retry
```

该重试需要另行安装 `msit`；安装、规则来源和日志说明见[高级说明](docs/advanced.md#仅在失败后执行的重试流程)。SenseVoice 的量化图改写产生浮点近似，不能视为恢复原始 FP32 权重。**OM 生成只证明编译完成，不证明推理结果正确**；音频前处理、CTC 解码和文本业务判定均不属于转换脚本。

历史 SenseVoice 案例原本一次 ATC 编译成功，**没有使用 `onnxsim`**。当前脚本对这份确切的源 ONNX 和 256 帧先用旧脚本生成浮点图，再仅对该浮点图执行一次 ATC；失败后默认不简化。如需探索通用重试，可显式设置 `AUTO_FALLBACK=1` 并更换输出前缀。可选回归检查 `SENSEVOICE_REFERENCE_ONNX=/path/to/model.int8.onnx "$ONNX_PYTHON" -m unittest discover -s tests -p test_reference_case.py -v` 核对源哈希、准备后图、ATC 参数及停止条件；测试使用模拟 ATC，不启动真实编译器。

## 目录说明与验证范围

| 路径 | 内容 |
| --- | --- |
| `onnx_to_om.sh` | 唯一推荐的日常转换入口 |
| `sensevoice/` | 自动画像与适配实现；[详细说明](sensevoice/README.md) |
| `sensevoice-310b1/` | 用户提供的板端成功脚本及原始记录，作为对照，不是日常入口 |
| `docs/model-groups.md` | 分组契约、准备流程、结果状态和验证方法 |
| `docs/speech-research.md` | ASR／TTS 类别调研、板端证据和选型依据 |
| `docs/advanced.md` | 依赖、手动形状、重试设置、历史模型记录 |
| `tests/` | 脚本和图处理测试 |

当前自动适配覆盖已识别的 SenseVoice 四输入及 `x + prompt` 接口、已知动态 INT8 子图和相应浮点图。历史源 ONNX 的 256 帧路径在本机与原脚本重新生成的 937,634,389 字节 ONNX 哈希一致；**新版入口尚未在板上重新运行 ATC**，不能据此声称新流程已实测产出 OM。其他已识别的 SenseVoice INT8 图走泛化适配，其 CPU 测试输入与原脚本输出一致。文本骨干仅编译编码组件，已编译的 Koko／MiniLM 配置不能代替其他文本模型的验收。未知算子或导出结构仍可能需要新适配。

## 自动识别边界

`--recognize MODEL.onnx` 只读报告 `graph_kind`、候选分组及识别依据，不准备或编译。自动选择结合模型 metadata、接口和已登记结构；形状相似不证明模型用途。未知 token 图可能同时属于文本骨干或并行声学，需要显式分组。

已知完整双语 Matcha 使用 `--prepare MODEL.onnx --output PREFIX` 即可自动衔接原有案例准备工具，再准备单步 estimator。源图必须与旧导出日志的 SHA256 一致；变体只识别为完整图，不能冒用该适配。此路线依赖本机旧脚本、记录、参考常量及原优化解释器，详见[完整图自动准备](docs/matcha-reproduction.md#完整图自动准备)。缺少依赖时明确失败，不自动下载安装。

## 陌生完整图的组件提取

`inspect_graph.py` 可按张量名或子串只读查询其生产者、消费者和已有形状；`--infer-shapes` 额外做 ONNX 形状推断，不加载外部权重，结果条数由 `--limit` 控制。查到的连接关系只能辅助确定边界，组件语义仍须人工确认。

以下用真实 Sopho FastSpeech2 完整图提取 128 帧 Mel decoder。本机 ATC 需要 CANN Python 3.10／NumPy 1.24 和 toolkit 的 `devlib`；换机器时调整环境路径。原图的 `/Add_1_output_0` 没有已保存的形状，故显式指定 `[1,128,256]`；`--expand-output-axis` 将二维 Mel 输出包装为分组需要的三维接口。每次执行选用不存在的输出路径，脚本不会覆盖已有资产。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH="/root/my_project/var/cann-py310/bin:$PATH"
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:${LD_LIBRARY_PATH:-}"
export ONNX_PYTHON=/root/my_project/var/cann-py310/bin/python
"$ONNX_PYTHON" scripts/inspect_graph.py fastspeech2_sufei.onnx --find mel --limit 10
"$ONNX_PYTHON" scripts/inspect_graph.py fastspeech2_sufei.onnx \
  --tensor /Add_1_output_0 --infer-shapes
"$ONNX_PYTHON" scripts/extract_subgraph.py fastspeech2_sufei.onnx decoder-128.onnx \
  --input /Add_1_output_0 --output mel \
  --shape /Add_1_output_0:float32:1,128,256 --expand-output-axis mel:0
bash onnx_to_om.sh --plan decoder-128.onnx --group parallel-acoustic \
  --feature-input /Add_1_output_0 --primary-output mel \
  --input-shape /Add_1_output_0:1,128,256
bash onnx_to_om.sh --prepare decoder-128.onnx --group parallel-acoustic \
  --feature-input /Add_1_output_0 --primary-output mel \
  --input-shape /Add_1_output_0:1,128,256 --output ./output/decoder-check
ATC_HOST_ENV_OS=linux ATC_HOST_ENV_CPU=aarch64 \
  bash onnx_to_om.sh --compile decoder-128.onnx --group parallel-acoustic \
  --feature-input /Add_1_output_0 --primary-output mel \
  --input-shape /Add_1_output_0:1,128,256 --output ./output/decoder-build
```

本机实测提取约 0.59 秒，`--plan` 约 0.15 秒，`--prepare` 约 0.52 秒；准备后的候选图通过 ONNX checker，128 帧 CPU 输出与提取图逐元素一致。另用完整图实际生成的 84 帧边界张量对照，提取组件与完整图的 Mel 输出最大绝对误差为 0。

2026-11-23 该通用提取图在本机 CANN 8.0.0 以 `Ascend310B1` 实际 ATC 编译成功，首次 `00-original` 阶段生成 7,102,334 字节 OM，全流程 28.62 秒；OM SHA256 为 `23f69b631f2018d8b31c6c082553260052516517da147cb4ba4a265ad5e0a371`，编译报告和日志分别保存在 `/root/my_project/var/generic-extraction-check/fs2-generic-compile-v3.group/result.json`、`/root/my_project/var/generic-extraction-check/fs2-generic-compile-v3.atc.log`。ATC 提示此图忽略 `host_os`／`host_cpu` 参数；板端加载、推理和完整 TTS 音质仍未验证。

陌生单步组件无需先提取。例如本机 Arabic `vocos22.onnx` 直接输出二维 `wave`；当前 `--recognize` 可据三维浮点特征输入和明确命名的波形输出自动选择 `hifigan`。确认波形语义并固定所有输入后，可显式规划：

```bash
bash onnx_to_om.sh --recognize vocos22.onnx
bash onnx_to_om.sh --plan vocos22.onnx --group hifigan \
  --feature-input mel_spec --primary-output wave \
  --input-shape 'mel_spec:1,80,128;denoise:1'
```

该样本本机识别约 0.30 秒、规划约 0.92 秒，规划推断 `wave` 为 `[1,33024]`。`hifigan` 是按组件计算接口选择的分组，不能仅由文件名判定；规划通过也不代表 ATC 或板端验证通过。

2026-11-24 继续验收这份未登记图：`--prepare` 成功，源图与候选图在 ONNX Runtime CPU 上对同一随机 Mel、`denoise=0`／`0.5` 的输出逐元素相等。原候选图首次真实 ATC 编译失败，首错为 iSTFT 的 1D `ConvTranspose` 在 CANN 8.0.0 的 `Conv2DTransposeD` TBE 编译中触发 `E40021`／`EB9000`（`reuse stages are not in same scope`），退出码 255；失败日志和报告分别保留在 `/root/my_project/var/generic-extraction-check/vocos22-unknown-compile-v1.atc.log`、`/root/my_project/var/generic-extraction-check/vocos22-unknown-compile-v1.group/result.json`。

`rewrite_strided_convtranspose.py` 可对指定输出张量的一维常量权重转置卷积做通用的相位分解；仅接受无 padding／dilation、`group=1`、核长为步长整数倍的结构。对本图的 `kernel=1024`、`stride=256`，分成四相矩阵乘与重叠相加。沿用上方 CANN 环境，以下命令每次选新目录：

```bash
check_dir=$(mktemp -d /root/my_project/var/generic-extraction-check/vocos22-XXXXXX)
source_model=/root/my_project/var/onnx-om-matrix/arabic/vocos22.onnx
bash onnx_to_om.sh --prepare "$source_model" --group hifigan \
  --feature-input mel_spec --primary-output wave \
  --input-shape 'mel_spec:1,80,128;denoise:1' --output "$check_dir/prepared"
"$ONNX_PYTHON" scripts/rewrite_strided_convtranspose.py \
  "$check_dir/prepared.group/model.onnx" "$check_dir/matmul.onnx" \
  --tensor /istft/istft_conv/ConvTranspose_output_0
ATC_HOST_ENV_OS=linux ATC_HOST_ENV_CPU=aarch64 \
  bash onnx_to_om.sh --compile "$check_dir/matmul.onnx" --group hifigan \
  --feature-input mel_spec --primary-output wave \
  --input-shape 'mel_spec:1,80,128;denoise:1' --output "$check_dir/compiled"
```

本机改写图与最终 ATC 候选图均通过 ONNX checker；对上述两档输入，与原图 CPU 输出的最大绝对误差分别为 `1.43e-6`、`1.13e-6`，两档均满足 `rtol=atol=1e-5`，记录在 `/root/my_project/var/generic-extraction-check/vocos22-unknown-matmul-compiled-cpu-v1.json`。CANN 8.0.0、`Ascend310B1`、`linux-aarch64` 下，改写图首次 ATC 提交成功，耗时约 42.17 秒，生成 30,803,040 字节 OM；`/root/my_project/var/generic-extraction-check/vocos22-unknown-matmul-compile-v1.group/result.json` 记录 SHA256 `cb75ad573bda92ee4fab5259376e2ac5e976f4f95f8b398ac110eb3a17be89ac`。ATC 忽略了该模型的 `host_os`／`host_cpu` 参数。

同日将该 SHA256 的 OM 传至香橙派 Ascend310B1，用 `scripts/test_board_component.py` 经 ACL 加载并运行两组随机 Mel 输入，接口为 FP32 `mel_spec [1,80,128]`、`denoise [1]` 到 `wave [1,33024]`。对最终 ATC 候选图的 CPU 输出，`denoise=0` 的最大绝对误差 `0.06737`、相对 RMSE `0.9221%`、执行约 `5.67 ms`；`denoise=0.5` 分别为 `0.05948`、`0.9427%`、`5.71 ms`。执行计时仅覆盖 `acl.mdl.execute`，不含加载及数据拷贝。两组输出均有限，达到预先设置的 `max_abs<=0.1`、相对 RMSE `<=5%` smoke 阈值；加载约 `0.496 s`。板端报告及逐次输出保存在 `/root/pipecat/test/onnx_om_trials/20261124-arabic-vocos22-aYJbOB/run-v2-FmVTfJ/`，本机副本在 `/root/my_project/var/generic-extraction-check/vocos22-board-lcFIQv/`。随机特征测试不证明真实 Mel 的音质、完整 TTS 或持续运行性能。
