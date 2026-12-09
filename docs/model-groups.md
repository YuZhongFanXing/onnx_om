# 语音与文本骨干组件的通用转换入口

统一入口为 `onnx_to_om.sh`。ASR 仅接收 CTC 路线，TTS 接收已准备的并行声学、单步 flow、卷积波形生成和符合频谱接口契约的组件。文本骨干通过 `text-encoder` 显式接入，文本构造与决策评分留在图外。完整模型需要先满足组件导出契约；脚本不从任意完整模型自动拆出时长展开、采样器或逆 STFT。

类别说明计算边界，不能单独证明 CANN 支持。通用图通过检查后仍标记为 `requires_atc_validation`；只有实际生成非空 OM 才记录 `compiled`。数值一致性与加速效果始终独立记录。

## 类别级编译认证

`--profile ID` 从 `certified-profiles.json` 选择版本化的导出配置。配置绑定组件分组、契约定义哈希、图结构签名、固定输入尺寸、主输入／输出角色、CANN 8.0.0 与 Ascend310B1 的目标架构和编译参数，并附真实 ATC 成功报告及 OM 的哈希。签名忽略浮点 initializer 的数值，但保留接口名称、整数常量和 `Constant` 节点的属性；权重若编码在 `Constant` 节点中，更换数值会改变签名。规划时会检查这些条件；输入图、配置或目标不匹配时报告 `UNSUPPORTED_PROFILE`，缺少有效编译证据时报告 `UNVERIFIED_PROFILE`。更换同一结构的浮点 initializer 权重仍须为新模型实际运行 ATC，规划通过不等于编译成功。

```bash
# 注册并验证真实 ATC 证据后，按认证配置规划和编译：
bash onnx_to_om.sh --plan /path/to/component.onnx --profile PROFILE_ID
bash onnx_to_om.sh --compile /path/to/component.onnx --profile PROFILE_ID \
  --output ./output/component
```

未指定 `--profile` 时，原有 `--group` 行为不变，仍可准备和探索新结构，但不产生类别级认证结论。配置中的来源指纹只证明历史编译证据；新权重、opset、结构、尺寸或目标条件需要重新验收。七类组件必须各有至少两种独立真实导出结构，且各自声明的固定尺寸配置全部在服务器实际生成非空 OM，才达到第一版类别级支持。SenseVoice INT8 专用适配单独回归，不计作通用 CTC 的结构覆盖；其原始 FP32 图作为通用 CTC 案例。板端加载、数值和音质仍是独立验证状态。

2026-11-23 的认证矩阵包含 18 个固定配置，目标是 x86_64 服务器上的 CANN 8.0.0，输出为 `Ascend310B1`／`linux-aarch64` OM。[矩阵声明](../scripts/certification-matrix.json)固定每个案例的源资产哈希、图结构、输入尺寸及编译参数；`/root/my_project/var/onnx-om-matrix/final-gate/matrix-result.json` 的 `complete=true`，18/18 案例状态为 `compiled`，[认证配置](../certified-profiles.json)已发布 18 项。最终 gate 逐项复核此前真实 ATC 编译产生的候选图、命令、日志和 OM 哈希，并没有在这一步重新编译 18 次。

| 组件组 | 独立导出结构／固定档位 | 案例数 |
| --- | --- | ---: |
| `ctc` | SenseVoice 原始 FP32、FireRed FP32；均为 256 帧 | 2 |
| `parallel-acoustic` | Arabic FastPitch decoder、Sopho FastSpeech2 decoder、PrimeTTS decoder；均为 128 帧 | 3 |
| `flow-estimator` | Koko 单步 128 帧、板上 Matcha 单步 96 帧 | 2 |
| `matcha-estimator` | Koko 派生 velocity 128 帧；板上 Matcha 单步 96／512／1024 帧 | 4 |
| `hifigan` | Arabic 16 帧、soohyunn 128 帧、Sopho 128 帧 | 3 |
| `vocos` | 本地 16 kHz、Catalan 22 kHz；均为 256 帧 | 2 |
| `text-encoder` | Koko token encoder、MiniLM token encoder；均为 128 tokens | 2 |

`matcha-estimator` 的 Koko 案例是从 Euler 单步图提取的同形 velocity，不是板上 Matcha 的另一份权重；类别统计按两种独立导出结构计算。认证只覆盖表中配置的图结构、角色、尺寸和目标条件，不能推断任意同类 ONNX 或未声明的帧数可编译。此次矩阵任务没有重新执行板端 ACL 加载、数值对照或真实输入音质测试；此前对两份具体 HiFiGAN／Vocos OM 的板端测试不能推广到其余配置。

CTC、并行声学、波形生成和文本编码器若仅因中间或输出形状无法静态证明而被拒绝，`--plan`／`--compile` 会自动尝试将原图交给 ATC；也可显式使用 `--allow-unproven-shapes` 直接选择该路径。量化、自定义域、随机算子和接口不符不会被形状后备放行；其中标量 8 位动态量化的 `text-encoder` 可另走受限的 `QuantizeLinear`／`MatMulInteger` 展开，编译前必须通过两组 CPU 输入的原图对照。文本编码器仍要求二维整数 token 输入、三维浮点主输出、batch 1，并检查可静态声明的 token 长度关系。`--prepare` 与认证配置不自动选择形状后备路径，认证配置必须明确记录例外。

真实编译矩阵由 `scripts/run_certification_matrix.py` 运行。矩阵 JSON 使用 `schema_version: 1`，`target` 指定 `soc`、`cann`、`host_os`、`host_cpu`，`cases` 中每项指定唯一 `id`、`group`、独立 `exporter` 及固定 `revision`、`model`、`input_shape`、主输入与 `primary_output`，并列出 ONNX 与全部外部权重的 `assets`（相对路径、SHA256；公开文件另附固定版本的 URL）。可选 `environment` 记录该图的精度及融合开关。生成的认证配置将 `revision` 记为 `exporter_revision`。例：

```json
{
  "schema_version": 1,
  "target": {"soc": "Ascend310B1", "cann": "8.0.0", "host_os": "linux", "host_cpu": "aarch64"},
  "min_structures_per_group": 2,
  "cases": [{
    "id": "ctc-exporter-a-256",
    "group": "ctc",
    "exporter": "exporter-a",
    "revision": "revision",
    "model": "ctc/model.onnx",
    "input_shape": "features:1,256,80;lengths:1",
    "feature_input": "features",
    "primary_output": "logits",
    "assets": [{"path": "ctc/model.onnx", "sha256": "<64位SHA256>", "url": "<固定版本下载地址>"}]
  }]
}
```

在当前服务器，先按[认证资产复现](certification-assets.md)提供矩阵中没有公开下载地址的源图，再使用全新输出目录实际重编译全部 18 项：

```bash
cd /root/my_project/onnx_om
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH="/root/my_project/var/cann-py310/bin:$PATH"
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:${LD_LIBRARY_PATH:-}"
export ONNX_PYTHON=/root/my_project/var/cann-py310/bin/python
"$ONNX_PYTHON" -c 'import numpy; assert numpy.__version__.startswith("1.")'
"$ONNX_PYTHON" scripts/run_certification_matrix.py \
  --matrix scripts/certification-matrix.json \
  --assets-root /root/my_project \
  --output-root /root/my_project/var/onnx-om-matrix/fresh-recheck \
  --profiles-out /root/my_project/var/onnx-om-matrix/fresh-recheck-profiles.json
```

上述输出前缀应为未使用的新路径；当前 CANN Python 环境使用 NumPy 1.24.0，本机 ATC 还需要 `x86_64-linux/devlib` 中的 `libascend_hal.so`。缺失的可公开直下资产可由矩阵中固定版本的 `url` 获取，网络需代理时添加 `--proxy URL`。派生图和本地训练资产没有直下地址，需按复现说明生成或提供，运行器会核对最终 SHA256。

脚本核对模型和外部权重的哈希，检查本机 CANN 版本，逐项调用真实 ATC，生成 `matrix-result.json`。全部案例成功且每组至少有两种不同图结构和导出器时，才原子发布 `certified-profiles.json`；部分成功只保留诊断，不更新认证配置。公开原图、派生图及板上资产的复现步骤见[认证资产复现](certification-assets.md)。不要把模拟 ATC 测试、仅有 `--plan` 的图或缺少第二种结构的组登记为完成。

## 按导出契约复用

语音分组使用版本化的 `speech-components/1` 导出契约，文本骨干使用 `text-components/1`，两者共用图准备实现。共同约束由 [`export_contract.py`](../export_contract.py) 定义，组件接口由 [`group_policies.py`](../group_policies.py) 定义；[机器可读契约](export-contracts.json) 从这两处生成。用下面的命令查看某一组的完整条件，无需提供模型：

```bash
bash onnx_to_om.sh --describe-contract flow-estimator
```

显式指定分组、实际输入尺寸及必要的主输入／输出角色后，不要求登记模型名、权重哈希或计算图指纹。同组可以更换网络层、宽度、长度、权重和标准 ONNX 导出结构；共同规则执行函数展开、无用计算删除、固定尺寸绑定、形状推断和常量形状传播。参考登记只补充分组、尺寸及角色默认值，也必须通过同一套完整检查。

严格准备路径要求有效计算图的所有中间 tensor 及输出尺寸都能由固定输入和算子推导；只看到固定输出标注不算满足条件。形状后备路径仍须通过分组接口检查和 ATC 实际编译，不能把“形状推不出”视为编译成功。初始权重／常量视为冻结值，即使旧 exporter 将其列入 graph input，也不接受运行时覆盖这些值。主输出必须满足对应组件的关系：单步 estimator 与所选 state 输入同形；卷积声码器输出使用 `[1,samples]` 或 `[1,1,samples]`；三个频谱输出同形；文本骨干主输出为 `[1,tokens,hidden]`，前两维与所选 token 输入一致；其他主输出保持 batch 1。脚本不自动猜测或改变布局。

静态形状处理统一支持 `Shape／Size`、整数算术、`Range` 索引、比较与 `Where` 条件选择，具体算子由机器可读契约列出。形状常量可以内嵌，也可以保存在外部权重文件；小型整数／布尔常量在推断前加载，不需要加载全部浮点权重。每个折叠表达式限 4096 个元素，扩张型表达式先检查规模再求值；超出限制时保留原表达式，若因此仍无法证明固定尺寸则拒绝。运行时长度、mask、token 值不参与常量折叠，固定尺寸标注也不能将其变成常量。

`plan.json` 和 `result.json` 记录契约定义、定义 SHA256 和 ONNX 版本。契约拒绝通过 stderr JSON 报告条件代码，例如 `INTERFACE_ROLE`、`OUTPUT_RELATION`、`OUTPUT_SHAPE_UNPROVEN`、`INTERNAL_SHAPE_UNPROVEN`；文件读写或 ONNX 格式损坏等运行错误单独报告。契约边界变更必须更新版本或定义及生成物。符合导出契约的不同模型共用准备实现，新增模型不应引入按文件名、模型名或权重哈希分流的准备分支。

编译参数按调用者的显式配置选择，未指定时使用 `compiler_options.py` 的组件默认值。`ATC_PRECISION_MODE` 不会被分组默认值覆盖；`ATC_FUSION_SWITCH_FILE` 记录在计划及配置指纹中，作用于首次提交和图变换后的重试。配置文件变化时停止执行，输出的转换命令包含所选环境参数。旧双语 Matcha 的专用源图准备与通用编译交接见[案例复现](matcha-reproduction.md)。

这份契约描述当前可检查、可规范化的导出边界，不是某架构全部 ONNX 的成功保证。未能证明静态尺寸的图可走受控 ATC 后备路径，实际编译失败仍如实记录；若模型应符合规则而处理失败，需修复共用实现并补同类回归。SenseVoice 的既有量化／mask 专用适配单独保留，不作为通用契约覆盖的证明。

## 检查、准备、编译

```bash
# Read contracts and reference profiles without starting ATC.
bash onnx_to_om.sh --list-groups

# Inspect without creating candidates or starting ATC.
bash onnx_to_om.sh --plan /path/to/ctc.onnx --group ctc \
  --input-shape 'features:1,256,80;lengths:1'

# Prepare a fixed-input ONNX in a new directory without ATC.
bash onnx_to_om.sh --prepare /path/to/ctc.onnx --group ctc \
  --input-shape 'features:1,256,80;lengths:1' --output ./output/ctc_check

# Compile explicitly, using a new output prefix.
bash onnx_to_om.sh --compile /path/to/ctc.onnx --group ctc \
  --input-shape 'features:1,256,80;lengths:1' --output ./output/ctc_build
```

示例输入名和尺寸必须替换为当前模型的实际接口。静态输入可以省略 `--input-shape`；动态输入必须给出完整固定形状。`ONNX_PYTHON` 选择已安装 `onnx` 的解释器。

这三个模式的行为不同：`--plan` 默认只读，`--prepare` 只生成 ONNX，`--compile` 才调用 ATC。原有位置参数入口 `bash onnx_to_om.sh MODEL OUTPUT SHAPE` 会直接转换；只检查时使用显式模式。

## 支持范围与运行边界

[`group_policies.py`](../group_policies.py) 定义类型、输入与输出 rank 和运行边界，`--list-groups` 从这份定义生成 JSON。模型名表示适用方向，不代表其全部导出均已编译验证。

| 路线 | 使用方式与边界 |
| --- | --- |
| CTC | `ctc` 接收浮点特征到 logits 的组件，特征提取和 CTC 解码留在 OM 外。SenseVoice INT8 使用 `sensevoice` 专用量化／mask 适配；原始 FP32 图可显式选择通用 `ctc` |
| 并行声学 | `parallel-acoustic` 同时接收整数 token 输入的完整并行声学图，以及以浮点特征输入的已拆分 Mel decoder。长度展开需已适配，或由调用端在 CPU 完成 |
| 单步 flow | `flow-estimator`／`matcha-estimator` 接收确定性的单步网络，噪声、条件准备、多步调度留在 OM 外。输入中包含多个三维张量时必须指定主 state 输入 |
| 波形生成器 | `hifigan` 接收三维特征，或 exporter 已准备好的四维输入，输出波形；不自动升维或改变布局。命中指定 CANN 转置卷积错误且满足改写约束时，在 CPU 数值对照通过后自动重试。末端浮点波形经可识别的标量缩放和 INT16 Cast 输出时，可将 PCM 后处理留在运行端 |
| 频谱声码器 | `vocos` 接收三个同形三维浮点频谱输出；逆 STFT 与分块拼接留在 OM 外。其他输出表示需要相应契约，不因同属频谱声码器就自动接收 |
| 文本骨干 | `text-encoder` 接收二维 INT32／INT64 token，主输出为同 token 长度的三维浮点隐藏状态；分词、判定位置、评分及校准留在 OM 外 |

满足同一契约的模型可以复用上述路线，无需相同 exporter 或相同网络拓扑。Paraformer、Transducer、VITS 完整图不属于当前分组入口；ASR 不接收非 CTC 解码路线。

识别到特定并行 TTS 完整图结构时，`--auto-parallel-plan`／`--auto-parallel-prepare`／`--auto-parallel-compile` 可以自动生成并审计三组件边界：文本及时长预测、声学 decoder、波形生成器。规则要求明确的 token／长度／缩放输入、时长展开矩阵、decoder mask、声学输出和波形生成器输入。目前识别两种边界布局：`[0,2,1]` 声学输出配三维浮点 mask，以及 `[1,2,0]` 声学输出配二维浮点和布尔 mask；其他布局会拒绝。自动准备会搜索两组产生目标固定帧数的输入，对原图和提取子图的每个组件边界运行 ONNX Runtime CPU 对照。该路径只生成组件 OM；长度展开、mask 和输出整理仍由运行端执行，板端数值及完整任务还需验证。

`text-encoder` 面向已导出的固定长度、无缓存生成接口的骨干组件。用 `--token-input` 选择主 token 输入，所有其他输入和输出继续保留；多个整数二维输入仅在 `input_ids` 等约定名称能唯一确定角色时自动选择，否则须显式指定。动态输入须提供完整形状，没有默认 token 长度。分组检查不识别其真实架构，也不证明其没有缓存或算子兼容，调用者须提供正确计算边界。

`auto` 识别具有已知接口及 metadata 的 SenseVoice、登记组件结构、具有 CTC metadata 和唯一三维浮点输入的 CTC 图、具有 Vocos metadata 和频谱接口的组件，以及三维浮点特征输入和明确命名的二维或三维单声道波形输出的组件。波形图可以有额外的三维单帧参考输入；主特征输入必须能从维度中唯一选出。只有单一、明确命名的 INT16 波形输出由末端浮点 Cast 产生时，才尝试 PCM 输出适配。已记录完整 Matcha 源图自动进入案例适配；其他完整 Matcha 版本不套用该流程。`--recognize` 可独立报告完整图／组件／未知图和候选，不代替契约检查或 ATC 验证。其他模型通过 `--group` 明确声明计算边界。显式分组是调用者的语义声明；检查通过不证明该图确实是 CTC 或某种生成架构。

存在多个候选主输入／输出时，用 `--feature-input 名称` 和 `--primary-output 名称` 选择。声学组的主输入可以是 token 或已展开的特征；辅助长度、mask、条件、时间输入都必须保留并给出合法形状。支持 batch 1、FP32／FP16 计算，以及 INT32／INT64 索引与 BOOL mask；SenseVoice 走自己的适配路径。

## 共用的 ONNX 准备流程

[`graph_preparation.py`](../graph_preparation.py) 提供共同处理，先在内存中检查，准备时写入新目录：

1. 记录源 ONNX 及全部外部 tensor 文件的 SHA256。外部文件必须位于模型目录内；准备前后重新核对，变化便停止。
2. 使用 ONNX 官方 inliner 展开本地函数，删除无法影响输出的无用节点及其无用权重，再检查有效图的算子、类型和复杂结构。有效图中尚有真实自定义域算子时停止，输入接口保留。
3. 校验各输入共享符号的一致性，绑定固定输入尺寸，不猜测句长或业务档位。重新推导内部与输出尺寸，不把 exporter 的尺寸标注或与输入重名的输出符号当作固定尺寸的证明。
4. 用 ONNX 官方 shape inference 推断形状，并用官方 `ReferenceEvaluator` 折叠可证明为常量的标量／一维整数形状表达式。反复传播至没有新的可折叠表达式，处理依赖前一轮推断结果的形状链。只从固定形状元数据和常量推导，不执行卷积、attention 或使用输入样本猜长度。
5. 清理没有节点使用的 opset 域声明，检查全部有效中间 tensor 的尺寸及类型，再次推断输出并复核组件接口和尺寸关系。仍有尺寸依赖输入值或无法解析时停止，要求适当的组件导出。
6. 将候选图和外部权重写入独立目录，通过 ONNX checker。源 ONNX、权重和布局保持不变。

常量形状处理不是任意算子补全器。当前不接受控制流子图、未经专用适配的量化图、随机采样或不能固定输出的组件。`Dropout` 须能证明处于推理模式；训练模式或由运行时输入决定的模式会被拒绝。噪声可作为外部输入；脚本不自动改写采样器。时间归一化、attention mask 或声码器分块语义不能靠补零自动保证。

SenseVoice 的 `--prepare` 复用既有适配器，准备结果和来源信息记录在 adapter 子目录；它的量化浮点近似不等于恢复原始浮点权重。

实现调用官方 ATC／ONNX 工具；路线检查、准备编排及整数形状表达式选择是项目代码。ONNX 官方参考执行器的接口见 [ReferenceEvaluator 文档](https://onnx.ai/onnx/api/reference.html)。

## 输出与结果

准备或编译会新建 `<前缀>.group/`，已存在的目录及编译产物不会覆盖。规划所给输出前缀不预占路径；执行时再次检查。

| 产物 | 内容 |
| --- | --- |
| `plan.json` | 源文件指纹、组件契约、形状、参考匹配及编译命令 |
| `model.onnx`、可能存在的 `weights.bin` | 通用路线的独立候选图及权重 |
| `result.json` | 准备／编译的实际状态、耗时、源与候选资产指纹；编译成功时包含 OM 指纹 |
| `<前缀>.atc.log`、`<前缀>.report.json`、`<前缀>.work/` | 原编译后端的日志、重试记录及诊断 |

`result.json` 的 `prepared` 表示候选图生成，`compiled` 表示编译器返回成功且 OM 非空，`failed` 保留失败原因。编译器返回零但没有 OM 仍是失败；测试中的模拟编译产物不构成板端证据。精度与性能字段不会因为编译成功自动变成通过。

通用路线默认单次提交准备图，`AUTO_FALLBACK=1` 可显式启用已有后端重试。若 ATC 明确报 `E19010` 和 `No parser is registered for Op`，分组流程会对 opset 18–20 尝试受限的 opset 17 规范化：展开 ONNX 官方 `Gelu` 函数、将二输入 `Sum` 改成 `Add`，只接受已审阅的版本差异算子，并用 ONNX Runtime 对原图与候选图做 CPU 对照。若后续仅命中已知的 `Conv2DTranspose` 错误，波形分组会再尝试相位分解与第二轮 CPU 对照。任何阶段不通过都保留日志并停止，不发布最终 OM。两组 CPU 样本通过也不能证明所有输入等价；OM 的板端数值仍需另行验收。其他 opset 转换、融合开关和 msit 知识规则仍按[高级说明](advanced.md)明确指定。

PCM 输出适配只处理单输出、末端浮点到 INT16 的 Cast；若其前面有唯一的浮点标量乘法，则把乘法也移到运行端。脚本提取前面的浮点波形图，使用两组 CPU 输入比较“提取图加后处理”与原图的 INT16 输出，完全一致后才进入原有分组编译。成功时 `PREFIX.om` 输出浮点波形，`PREFIX.postprocess.json` 记录源输出名、OM 输出名、缩放系数和 INT16 转型；部署必须同时保存并执行这份后处理。若存在多个输出、不能确认浮点切点或 CPU 对照不通过，适配不会发布 OM。运行端数值与 OM 的板端精度仍需单独验证。

## 验证与参考登记

`model-groups.json` 是从既有实验资产生成的结构参考，不是“全部可成功编译模型”的名单。结构匹配包含连接、属性、opset、接口、权重类型／尺寸及整数常量，不包含浮点 initializer 数值；结构相同仍须检验新权重的数值行为。

```bash
"$ONNX_PYTHON" scripts/generate_group_profiles.py --model-root /root/models --check
"$ONNX_PYTHON" scripts/generate_export_contracts.py --check
"$ONNX_PYTHON" -m unittest discover -s tests -p 'test_export_contract.py' -v
"$ONNX_PYTHON" -m unittest discover -s tests -p 'test_model_groups.py' -v
"$ONNX_PYTHON" -m unittest discover -s tests -p 'test_graph_preparation.py' -v
```

这些测试验证准备、接口、来源完整性和执行边界，不调用真实 ATC。新 exporter、检查点或形状仍要在目标 CANN／芯片上完成实际编译、ACL 执行、数值及完整链路速度验证，才能登记为已验证支持。类别比较与外部来源见[选型调研](speech-research.md)。

契约复用测试包含 192 个未登记的合成导出，覆盖分组内不同网络结构、宽度、长度、权重、输入输出命名、符号输入尺寸绑定、opset 13／17、内嵌／外部权重及本地函数；它们都使用同一准备实现并比较准备前后 CPU 输出。另有 FP16、参考登记无法绕过契约、尺寸关系、动态中间 tensor 和无用计算清理的回归。合成图只验证处理规则，不是训练好的 ASR／TTS 模型，不能补足缺少的真实类别验收。

### 2026-11-20 本地 ONNX 实测

使用既有模型，通过根目录 shell 入口运行 `--prepare`；边界样本使用 `--plan`。未调用真实 ATC、未生成真实 OM、未下载模型。通用入口相关 48 项测试通过。

| 现有图 | 检查／准备结果 | 数值验证 |
| --- | --- | --- |
| Matcha `estimator_96`、`estimator_bucket_512`、`estimator_bucket_1024`，各含普通版与 `_opt` 版，共 6 图 | 全部通过；普通版显式选择 `flow-estimator` 和主输入 `state`，优化版使用自动识别 | 每图 3 组输入，准备前后 CPU 输出逐元素一致 |
| Vocos 16 kHz、22 kHz，共 2 图 | 全部通过；16 kHz 自动识别，22 kHz 显式选择 `vocos`、`mels:1,80,256` 和主输出 `mag` | 每图 3 组输入，准备前后 CPU 三输出逐元素一致 |
| SenseVoice INT8 原图与已有反量化浮点图 | 自动选择专用适配，均准备通过；INT8 准备产物与已有浮点参考图 SHA256 相同 | 本轮未运行 SenseVoice CPU 推理；哈希相同不证明相对于 INT8 源图数值等价 |
| 同一 SenseVoice 浮点图，强制选择通用 `ctc` | 输出形状仍无法解析，被拒绝；使用默认专用适配入口 | 未运行 |
| 完整 Matcha `model-steps-3` 与 `prefix_cpu` | 因图内 `RandomNormalLike` 被拒绝 | 未运行 |

CPU 对照使用 ONNX Runtime 1.19.2、单线程、basic 图优化，随机种子 7／19／41；浮点输入为标准差 0.1 的正态样本，mask／extent 默认全 1，种子 19 的后半段置 0。24 组输入的全部输出均有限，最大绝对误差为 0。这是组件图处理的抽样数值检查，不包含真实语音任务精度或 NPU 性能。

后续边界复查重测上述 8 个 Matcha／Vocos 图，增加 Vocos 16 kHz 的 64 帧输入，合计 27 组 CPU 对照仍逐元素一致。参考路径的 batch=2、带误导性尺寸标注的数据依赖输出，以及训练／运行时模式的 `Dropout` 均会拒绝；尺寸参数前后空格与静态图空尺寸参数可正常处理。另验证了已有产物不覆盖、准备写入失败记录为失败且源图不变。测试中的模拟编译器仅用于控制流程测试，不构成编译证据。

边界复查的命令、结果及修复前回归失败保存在本地 `/root/pipecat/test/onnx_om_trials/20261120-boundaries/`，其中 `final-tests.log` 是当时的完整测试结果，`cpu-comparison.json` 是数值对照，`cli-results.json` 是 CLI 边界结果。

HiFiGAN、FastSpeech／FastPitch 没有可用的本地 ONNX，本轮没有真实模型覆盖，也没有独立于 SenseVoice 的普通 CTC 模型。上述结果不能外推为这些类别已实测通过。

板端原始命令、标准输出、错误输出、产物指纹与 CPU 对照记录保存在本地 `/root/pipecat/test/onnx_om_trials/20261120-no-compile/`；`results.json` 同时保留修复前拒绝和修复后重测结果，`cpu-comparison.json` 记录逐输出误差。模型与候选权重不纳入仓库。

契约统一后的真实图回归仍为 8 个模型、9 个尺寸配置和 27 组 CPU 对照全部一致；全量 72 项中 61 项通过，10 项缺少 onnxsim 的失败与既有记录相同，1 项历史回归跳过。契约测试与回归原始记录在本地 `/root/pipecat/test/onnx_om_trials/20261120-contracts/`。

静态表达式处理的回归另覆盖外部 `Constant`、`Size` 驱动的 `Reshape`、条件切片、正反向及空 `Range`、扩张规模限制和运行时索引不折叠。真实图的 9 个尺寸配置和 27 组 CPU 对照均通过，逐元素一致。全量 80 项测试中 69 项通过、10 项因缺少 onnxsim 失败、1 项历史参考回归跳过；没有安装或构建依赖。记录位于本地 `/root/pipecat/test/onnx_om_trials/20261120-shape-expressions/`。

补齐简化依赖后的全量测试为 80 项通过，无失败、无跳过；SenseVoice 历史参考回归通过模拟 ATC 验证准备产物和参数。隔离环境使用 Python 3.12、ONNX 1.17.0、ONNX Runtime 1.19.2、ONNX Simplifier 0.8.1 和 ml-dtypes 0.5.4；依赖均使用预编译包。日志与环境清单位于本地 `/root/pipecat/test/onnx_om_trials/20261120-onnxsim-complete/`。安装不修改项目 `.venv` 或系统 Python，不执行真实 ATC。

已有双语 Matcha 的复现检查进一步恢复了历史中间图：5 个 ONNX 的 SHA256 与旧导出日志一致，常量数组及 80 个算子的混合精度布局与历史记录一致。恢复后的 estimator 通过通用 `--prepare`，中文、英文、中英混合缓存各 3 个 Euler 步骤，共 9 次 CPU 对照逐元素一致。新增回归验证显式精度及首次融合设置跨分组、跨重试保留；全量 87 项测试通过，无失败、无跳过。未运行真实 ATC。步骤见[已有案例复现](matcha-reproduction.md)，本机证据位于 `/root/pipecat/test/onnx_om_trials/20261120-tts-repair/`。

## 官方重新下载的双语 Matcha 与 Vocos

2026-11-20，从[官方模型页面](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/matcha-icefall-zh-en.html)指定的 GitHub Release 重新下载模型包及声码器，不用旧候选图替代新下载模型。声学源图 SHA256 为 `524286bf6cf11be74329ae1c682ac69e34d6860c2ea9fd1290319d561540b16a`，Vocos 为 `b599142a1fb8ff03de3e84ac35ff537c619e56f4267a6fe894851a42844acf9e`。

完整 Matcha 直接声明 `flow-estimator` 被 `RANDOMNESS` 检查拒绝，因为图含 `RandomNormalLike`。按[已有案例准备流程](matcha-reproduction.md)恢复单步混合精度组件后，通过通用 `--prepare`；9 次历史真实缓存输入的 CPU 步骤对照逐元素一致。混合精度与 FP32 的 3 组单步相对 RMSE 为 0.349%—0.476%，满足旧流程 1% 的 CPU 验收阈值，不等于 FP32 完全一致。

新下载 Vocos 自动识别并准备成功；3 组输入、每组 3 输出的 CPU 对照逐元素一致。另使用下载包内前端资源与这两个官方 ONNX，完整 CPU 合成中文、英文及混合文本，均产出 16 kHz、非空、数值有限的 WAV；未评价听感或识别质量。

全量 93 项测试通过，无失败、无跳过；合成跨结构矩阵扩展为 224 图，包含文本骨干。未运行真实 ATC／ACL／NPU，没有新 OM，生产模型和依赖未变更。本机来源清单、候选图、WAV、原始拒绝及数值日志位于 `/root/pipecat/test/onnx_om_trials/20261120-official-download/`。
