# 进阶配置与历史验证记录

本仓库提供调用华为 CANN `atc` 的转换流程，用于 Orange Pi AI Pro 20T（Ascend310B1、CANN 8.0.0、aarch64）。先编译原始 ONNX；失败后自动调用现有 ONNX 工具生成候选模型并重试。任一步成功立即结束，原始 ONNX 文件保留不变。

日常转换请使用[根目录 README](../README.md)中的统一入口。本文命令均在仓库根目录执行。SenseVoice 的适配细节见[专用说明](../sensevoice/README.md)。

## 板端准备

目标环境是 Orange Pi AI Pro 20T、Ascend310B1、openEuler 22.03 LTS、CANN 8.0.0。**先检测已有环境，缺什么再安装；已经可用就直接复用。**

| 依赖 | 用途 | 何时需要 |
| --- | --- | --- |
| CANN／ATC | 华为官方 OM 编译器 | 每次编译；你的板上已经安装 |
| Python `onnx` | 读取输入、检查形状；可选的官方 opset 转换 | 脚本的基本依赖 |
| `onnxsim`、ONNX Runtime | 原始 ATC 编译失败后的图简化、常量折叠 | 仅简化重试时加载 |

这些 Python 包服务于转换流程的检查和失败重试，不能替代 CANN，也不要求安装进 CANN 自己的 Python 环境。依赖是否可用，要以具体 Python 解释器中能否找到和加载包为准；仅在项目文件中声明过依赖并不等于已经安装。

```bash
git clone git@github.com:YuZhongFanXing/onnx_om.git
cd onnx_om
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash onnx_to_om.sh --check-env
```

检测使用 Python 标准库，不会安装包、创建 venv、升级版本或修改 CANN。默认检查当前 Python、已激活的 venv，以及当前目录内深度不超过三层的 `pyvenv.cfg`；跳过包安装目录和模型目录。它给出建议解释器，但不会替你改变 shell 环境。复制输出的 `export ONNX_PYTHON=...` 后即可复用。若已有指定的项目环境，直接检测它：

```bash
python3 check_dependencies.py --python /实际项目/.venv/bin/python
# 检查其他项目目录里的现有 venv：
python3 check_dependencies.py --search-root /实际项目目录
```

已设置 `ONNX_PYTHON` 时仅检测该解释器。基础依赖可用且 ATC 在 PATH 时返回 0；`--require-fallback` 还要求简化依赖齐全。`onnx` 和 ONNX Runtime 会实际测试导入；`onnxsim` 只检查已安装包及原生扩展文件，避免其导入时可能自动调用 pip，实际加载留到失败重试阶段。

### 仅在检测到缺失时安装

如果选定的现有环境已经可用，**跳过本节**。版本不同于 requirements 中的本地测试版本时，检测只报告，不强制降级或重装；该版本能否处理具体模型仍由实际运行确认。

如果只缺 `onnx`，在你选定的解释器内按需补齐：

```bash
export ONNX_PYTHON=/你选定的环境/bin/python
# 仅在检测显示 onnx 缺失时执行：
"$ONNX_PYTHON" -m pip install 'onnx==1.17.0'
```

需要简化重试、且没有完整现有环境时，才考虑新建独立 venv 并安装 requirements 中的测试版本；不要对生产项目环境直接执行整份固定版本安装。此依赖清单在 Python 3.12、Linux aarch64 上验证；ONNX Simplifier 要求 Python 3.11 及以上，板上的系统 Python 3.9 不能用于安装这套简化依赖。下面使用你选定的 Python 3.12，目录位置由你选择，已存在时复用而非重新创建：

```bash
# 仅在没有合适环境时执行；将路径改为你希望存放环境的位置。
ONNX_ENV_DIR="$HOME/.venvs/onnx-om"
if [ ! -x "$ONNX_ENV_DIR/bin/python" ]; then
  /实际Python3.12/bin/python -m venv "$ONNX_ENV_DIR"
fi
export ONNX_PYTHON="$ONNX_ENV_DIR/bin/python"
python3 check_dependencies.py --python "$ONNX_PYTHON" --require-fallback
```

ONNX Simplifier 的测试版本提供 Python 3.12、Linux aarch64 预编译包，安装不需要 C++ 构建。只缺简化器时，仅在选定的隔离环境补齐简化器及其导入依赖：

```bash
"$ONNX_PYTHON" -m pip install --only-binary=:all: -c requirements.txt onnxsim ml-dtypes
```

新建空环境时，安装完整依赖清单；`--only-binary` 在缺少匹配包时明确失败，不自动转为源码构建：

```bash
"$ONNX_PYTHON" -m pip install --only-binary=:all: -r requirements.txt
python3 check_dependencies.py --python "$ONNX_PYTHON" --require-fallback
"$ONNX_PYTHON" -c 'import onnxsim; print(onnxsim.__version__)'
```

预编译包来自 [ONNX Simplifier 官方 PyPI 发布](https://pypi.org/project/onnxsim/0.8.1/)。`ml-dtypes` 用于简化器导入的数值类型模块；环境检测不导入简化器，安装后需运行上面的实际导入命令确认。不同解释器的依赖相互独立，不应混用 pip；转换脚本运行时不会安装依赖。

`atc --version` 不适用于这套 CANN；脚本从工具包 `version.info` 读取版本，文件不存在时日志标为 `unknown`。

以上命令明确选择包含脚本的工作分支。合并请求未合并前，直接克隆默认 `master` 分支可能只有 README。已克隆仓库的用户可运行 `git fetch origin`、`git switch --track origin/codex/onnx-to-om`；已在该分支时运行 `git pull --ff-only` 即可更新。

SSH 克隆和推送由各自的 GitLab 用户账户授权：项目管理员邀请成员并赋予相应角色，成员将自己机器的 SSH 公钥添加到该账户后即可使用上述地址。Git 的提交姓名不是登录凭据；项目成员权限和 SSH 公钥缺一不可。

## 转换流程

### 首次编译的精度和融合设置

`ATC_PRECISION_MODE` 传递显式精度设置，通用分组保留调用者的值。`ATC_FUSION_SWITCH_FILE` 指定首次编译就必须使用的融合配置；后端保存快照和 SHA256，并在后续图变换重试中继续使用。文件不存在时在启动编译器前停止。

`FALLBACK_FUSION_SWITCH_FILE` 仍用于启用自动重试后的最后一次融合尝试；设置它不会替代初始配置在前面阶段的作用。只在该最后阶段使用另一个指定配置。环境示例见仓库的 `.env.example`，脚本不会自动加载该文件。已知混合精度案例见[Matcha 复现说明](matcha-reproduction.md)。

先读取**要转换的这一份 ONNX** 的输入，而不是根据 SenseVoice、CTC 等模型名称猜测：

```bash
# 使用检测后选定并 export 的 ONNX_PYTHON
"$ONNX_PYTHON" inspect_onnx.py /path/to/model.onnx
```

输出包含 opset、每个输入的名称/类型/维度，以及一个形状模板。例如 `[N,T,560]` 中的 `N` 和 `T` 会显示为 `<N>`、`<T>`，必须替换成实际正整数后才能传给 ATC。特征帧数 `T` 由模型前处理决定，并不等于 WAV 的秒数或采样点数。静态形状 ONNX 可以省略 `INPUT_SHAPE`；动态且仅有一个 INT64 `input_ids` 输入的文本模型默认选 `1,128`，也可显式覆盖。其他动态输入无法从 ONNX 推断合理业务档位，仍需提供形状。

随后按**一个固定形状档位对应一个 OM**编译。示例中 `256` 只是所选特征帧数，不是通用的语音时长：

```bash
ATC_INPUT_FORMAT=ND \
bash onnx_to_om.sh /path/to/model.onnx /path/to/output/model_256 \
  'x:1,256,560;x_length:1;language:1;text_norm:1'
```

编译另一档时更换输出前缀和对应的形状，例如 `model_512` 与 `x:1,512,560;...`。输入名、输入数量、固定维度均须以当前 ONNX 的检查结果为准；推理端还需按所选档位处理输入。脚本不会自动推断合理档位。

对于**静态输入形状**，通常只需换模型路径：

```bash
bash onnx_to_om.sh /path/to/model.onnx
```

默认在同一目录生成 `/path/to/model.om`。如需指定输出位置，第二个参数填不带 `.om` 后缀的前缀：

```bash
bash onnx_to_om.sh /path/to/model.onnx /path/to/output/model
```

脚本在启动 ATC 前检查输入形状：单输入 INT64 `input_ids` 文本图可使用默认 `1,128`，其他动态输入必须填写固定档位；填写的输入名、维度数量、正整数尺寸、ONNX 中已有的固定维度，以及同名符号维度的一致性都会检查。填错时停止并给出原因和输入模板，修正参数即可重试。

每次运行会在 ATC 启动**之前**将 ONNX 哈希、输入信息、CANN 版本、目标芯片及通过检查的形状写入 `<输出前缀>.atc.log`；每次 ATC 调用也会记录完整命令。检查错误、工具输出、ATC 输出及最终状态均保存在日志中。已有 OM、日志、工作目录或报告不会被覆盖；重试请换输出前缀。

参数检查通过后，编译仍由华为 ATC 完成；若 ONNX 中的算子、类型或形状组合不受当前 CANN／芯片支持，ATC 可能失败。参数检查不代表算子兼容性检查，脚本会保留 ATC 的原始报错。

### 仅在失败后执行的重试流程

| 顺序 | 触发条件 | 调用的已有方案 |
| --- | --- | --- |
| 0 首次编译 | 输入检查通过 | 华为 ATC；通用路径使用传入的 ONNX，SenseVoice 路径使用准备后的 ONNX |
| 0a ONNX 函数展开 | 原始编译失败且模型含本地函数 | ONNX 官方 `inliner.inline_local_functions` 展开函数调用，再次 ATC；没有本地函数则跳过候选 |
| 1 固定形状和简化 | 原始编译失败，默认自动执行 | `onnxsim.simplify(overwrite_input_shapes=...)`，常量折叠、冗余节点消除，生成新 ONNX 后再次 ATC |
| 1a 空 Slice 修复 | 已确认该图模式，且显式设置 `FALLBACK_MSIT_EMPTY_SLICE=1` 并安装 `msit` | 调用昇腾 `msit debug surgeon optimize --knowledges KnowledgeEmptySliceFix`；仅知识库匹配并产出通过 ONNX 检查、输入输出接口不变的候选时再次 ATC |
| 2 中间形状推断 | 前面均失败，默认自动执行 | ONNX 官方 `shape_inference.infer_shapes` 补充中间张量形状，再次 ATC；没有新增形状则跳过编译 |
| 3 Opset 转换 | 前面均失败，且设置了 `FALLBACK_OPSET` | ONNX 官方 `version_converter.convert_version`，从原始 ONNX 降到指定版本后再次 ATC |
| 4 调整融合 | 前面均失败，且设置了 `FALLBACK_FUSION_SWITCH_FILE` | 将已有配置传给 ATC 的 `--fusion_switch_file`，使用最近一个已生成并通过结构检查的候选；没有候选时使用原始 ONNX |

任一步 ATC 成功且产生非空 OM 后即停止；不会再展开、简化、调用知识库、降级或调整融合。预检查失败不启动上述流程。`msit` 是可选依赖；脚本不会根据 `Concat` 报错自行决定运行 `KnowledgeEmptySliceFix`，因为同一算子类型可能有不同失败原因。确认图中存在该知识库处理的空 `Slice` 结构后，安装 [昇腾 msit](https://gitee.com/ascend/msit/blob/master/msit/docs/install/README.md)，用 `msit debug surgeon list` 确认规则可用，再以新的输出前缀设置 `FALLBACK_MSIT_EMPTY_SLICE=1` 重试。没有指定目标 opset 或融合配置时，不会猜测这些值。`AUTO_FALLBACK=0` 可关闭所有失败重试。

例外：SHA256 `c71f0ce0…a2cd51` 的历史 SenseVoice INT8 源图在 256 帧档位使用原成功案例的 `export.py` 准备图，默认 `AUTO_FALLBACK=0`。原案例第一次 ATC 就成功，无需简化。若此次板端编译失败，先检查输出日志和环境差异；需要探索时再显式设置 `AUTO_FALLBACK=1`，并更换输出前缀。

默认只需之前的转换命令。只有你已经确认目标 opset 或已有融合配置时，才添加相应设置，例如：

```bash
# 仅作配置示例：只有原始 opset 大于 13 且确有降级需求时才设置。
FALLBACK_OPSET=13 ATC_INPUT_FORMAT=ND \
bash onnx_to_om.sh /path/to/model.onnx ./output/model_retry \
  'x:1,256,560;x_length:1;language:1;text_norm:1'
```

`FALLBACK_FUSION_SWITCH_FILE=/path/to/fusion_switch.cfg` 使用你为该 CANN 版本准备的配置文件。版本转换缺少适配器、简化工具缺失或转换失败时，会记录原因并继续下一项已配置步骤；全部失败则返回非零状态。

成功时最终产物是 `<输出前缀>.om`；`<输出前缀>.report.json` 记录尝试顺序、工具版本、候选哈希、错误和成功阶段，并从 ATC 已识别的错误格式提取不支持算子的名称与类型；`<输出前缀>.work/` 保存候选 ONNX、外部权重、每次 ATC 日志和输出。每次 ATC 都写入独立目录，仅退出码为零且产物非空的那次输出才复制到最终 OM，失败尝试留下的文件不会被误报为成功。未匹配到的错误仍须查看原始日志。

候选模型使用 `onnx.checker` 检查，并核对输入/输出名称和类型没有改变。当前目标是编译：简化设置 `check_n=0`，没有用随机语言 ID、长度等执行数值对比，也不宣称改图前后精度已验证。日志和报告会明确记录未进行数值等价验证。

### 重试方案的来源与范围

- [ONNX Simplifier 上游](https://github.com/onnxsim/onnxsim)：复用 `simplify` 的形状覆盖、优化和常量折叠功能，不自行实现图简化；测试版本见 `requirements.txt`。
- [ONNX 官方 Version Converter](https://onnx.ai/onnx/api/version_converter.html)：复用已有转换适配器，不直接改 opset 数字。并非所有版本组合都有适配器。
- [ONNX 官方 Shape Inference](https://onnx.ai/onnx/api/shape_inference.html)：补充可推断的中间张量形状；对不支持的算子无效，且并非所有动态形状都能推断。
- [ONNX 官方 Inliner](https://onnx.ai/onnx/api/inliner.html)：展开模型内定义的函数，供不识别函数调用的编译器尝试基础算子；不能补齐 CANN 缺失的基础算子实现。
- [昇腾 msit Surgeon 使用指南](https://gitee.com/ascend/msit/blob/master/msit/docs/debug/surgeon/README.md)及[知识库说明](https://gitee.com/ascend/msit/blob/master/msit/components/debug/surgeon/docs/knowledge_optimizer/knowledge_optimizer_rules.md)：`KnowledgeEmptySliceFix` 只处理其匹配的空 `Slice`、`Concat` 子图；其他知识库可能改变数值或生成非标准 ONNX，不能无条件批量运行。
- [华为 CANN 8.0.0 融合配置说明](https://www.hiascend.com/document/detail/en/canncommercial/800/graph/graphubfusionref/atlasrr_30_0003.html)：复用已有融合开关，不自动编造规则或修改 CANN 安装文件。
- [sherpa-onnx SenseVoice 昇腾导出流程](https://github.com/k2-fsa/sherpa-onnx/blob/master/.github/workflows/export-sense-voice-to-ascend-npu.yaml)：这是可参考的模型专用方案，需要原始权重并重新导出，不能把它当作对任意现成 ONNX 的通用修复器。

自动重试不包括随意替换激活函数、删除不支持的节点、裁掉输出、开发自定义算子或把计算迁移到 CPU。这些操作需要已经验证的模型专用适配；本脚本尚未内置此类适配，也不能保证所有 CTC 都能通过编译。

### 全部重试失败后

先看 `<输出前缀>.report.json` 中每次尝试的 `log`，再读对应的 `atc.log`；下一次运行使用新的输出前缀。华为 [CANN 8.0.0 ATC 参数说明](https://www.hiascend.com/document/detail/en/canncommercial/800/devaids/atc/atlasatc_16_0039.html)明确要求模型算子及其限制符合当前 CANN 算子规格，因而以下处理需要按实际报错选择：

| 报错方向 | 下一步 |
| --- | --- |
| 输入名、维度、动态形状不符 | 用 `inspect_onnx.py` 和实际前处理核对固定档位；改正第三个参数重新编译 |
| 缺少中间形状或图结构无法推断 | 查看简化与形状推断两次候选的日志；两者都失败时需要针对实际模型检查导出图 |
| Opset 或算子版本不兼容 | 先查具体算子及 CANN 8.0.0 规格；有可用适配器时才设置 `FALLBACK_OPSET`，转换器失败会留下原因 |
| 融合阶段失败 | 根据具体失败的融合规则准备 CANN 配置，再设置 `FALLBACK_FUSION_SWITCH_FILE`；不应盲目禁用全部融合 |
| 算子类型、数据类型或属性不受 310B1 支持 | 先看报告的 `unsupported_operators` 和对应 ATC 日志，确认 ONNX 插件是否加载；本地函数已自动展开。若底层算子仍不支持，对照华为算子规格和模型原项目的导出方案；可能需要经验证的等价重写、重新导出或 CANN 自定义算子，通用脚本无法保证修复 |
| 内存或磁盘不足 | 检查板端资源；外部权重达数 GB 的 ONNX 在图重写时可能产生额外的完整权重副本 |

编译成功只表示 ATC 生成了非空 OM；是否能在板端执行、输出是否与原模型一致，需要后续单独验证。

### 使用 sherpa-onnx 发布的模型

可以直接下载 [sherpa-onnx 官方 SenseVoice ONNX 包](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html)，取其中的 `model.onnx` 或 `model.int8.onnx` 作为本流程输入，无需先从 PyTorch 重新导出。例如：

```bash
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
tar -xf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2
# 使用检测后选定并 export 的 ONNX_PYTHON
"$ONNX_PYTHON" inspect_onnx.py \
  sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx
```

接着按检查出的输入和选定形状运行 `onnx_to_om.sh`。sherpa-onnx 发布的 ONNX 不等于已针对 Ascend310B1 和 CANN 8.0.0 编译验证的 OM。原始编译失败后，脚本才会对模型副本尝试简化。目标芯片已由板端信息确定为 `Ascend310B1`，不应改填其他 310B 型号。

### 本项目 SenseVoice ONNX 示例

工作区现有 `training/sensevoice/exports/driller-cabin-speech-free-v1/model.onnx` 经实际检查有四个输入：`x: [N,T,560]`、`x_length: [N]`、`language: [N]`、`text_norm: [N]`，opset 为 13。这里的 `x` 才是 ONNX 输入名；`SenseVoice` 是模型名称。`T` 表示 Fbank/LFR 前处理后的特征帧数，不等于 WAV 的采样点数或直接填写的秒数。

假设推理前处理会将特征填充到 256 帧，且批量为 1，可以**尝试**如下固定形状编译；此示例尚未在板端通过 ATC 验证：

```bash
ATC_INPUT_FORMAT=ND \
bash onnx_to_om.sh /path/to/sensevoice/model.onnx \
  /path/to/output/sensevoice_256 \
  'x:1,256,560;x_length:1;language:1;text_norm:1'
```

改用其他 CTC ONNX 时必须重新读取它自己的输入名、形状和前处理配置，不能沿用这四个输入或 256 帧。

## 已核对的 CTC 模型

此脚本没有内置模型名单或 CTC 白名单：它可对其他 ASR、TTS 或其他任务的 ONNX 调用 ATC。是否能够编译，由具体 ONNX 图、输入形状、CANN 版本和芯片算子支持决定。下表只是**当前项目中实际找到并读取了输入信息的四个 CTC ONNX 文件**，加上一个外部参考；不是脚本的适配范围上限。表中的“可尝试”只表示能据此填写转换参数，**不表示已在 Ascend310B1 上编译或验证成功**。

下表前三行的“3 份 SenseVoice”是三个文件：前两份是**同一套项目微调权重**分别导出的 FP32 和 INT8 ONNX，第三份是**另一套通用 SenseVoice 权重**的 INT8 ONNX。它们不是一个文件里内置的三个可选版本。

| 模型 / ONNX 来源 | ONNX 输入（类型和形状） | opset | 板端状态 |
| --- | --- | --- | --- |
| 项目导出的 SenseVoice FP32：`语言识别/training/sensevoice/exports/driller-cabin-speech-free-v1/model.onnx` | `x` FP32 `[N,T,560]`；`x_length`、`language`、`text_norm` 均 INT32 `[N]` | 13 | 可尝试，未在板端验证 |
| 同一导出的 SenseVoice INT8：同目录 `model.int8.onnx` | 与上一行相同的四个输入 | 13 | 可尝试；INT8 图的算子兼容性须单独验证 |
| sherpa-onnx 通用 SenseVoice INT8：`语言识别/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx` | 与上一行相同的四个输入 | 13 | 可尝试；不是项目微调权重 |
| FireRedASR2-CTC INT8：`models/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25/model.int8.onnx` | `x` FP32 `[N,T,80]`；`x_lens` INT64 `[N]` | 17 | 可尝试；尚无本板端转换验证 |
| [sherpa-onnx Zipformer-CTC](https://github.com/k2-fsa/sherpa-onnx/blob/master/.github/workflows/export-zipformer-ctc-to-ascend-20250703.yaml) | 其转换脚本示例为 `x:1,帧数,80` | 以所选上游 ONNX 为准 | 外部参考；构建矩阵含 310P3，未证明 310B1 可用 |

前三个 SenseVoice ONNX 可参照上一节的四输入命令，替换为各自的文件路径。FireRedASR2-CTC 的固定形状语法示例是 `x:1,实际特征帧数,80;x_lens:1`，其中“实际特征帧数”必须换成与该模型前处理及推理填充逻辑一致的整数。不同模型即使输入形状相似，也不能直接共用 OM、词表或前后处理。

其他 SenseVoice 导出也可以传给脚本尝试，但不能根据模型名称推断输入仍是上述四项。先查看那份 ONNX 的输入名、数据类型、维度和 opset，再按它的前处理选择固定形状；ATC 编译和板端推理都通过后，才能把该具体版本标为已验证。

### 310B1 上的公开语音 CTC 案例

昇腾社区的 [WeNet 语音识别示例](https://gitee.com/ascend/ascend_community_projects/blob/310B/SpeechRecognition/README.md)在 Atlas 200I DK A2（Ascend310B1）上将专用 `offline_encoder_sim.onnx` 转为 OM，并运行 CTC 贪心后处理。其静态转换参数为 `--framework=5 --input_format=ND --input_shape='speech:1,1478,80;speech_lengths:1' --soc_version=Ascend310B1`，当前脚本可传入这些参数；它仍需 WeNet 项目自己的 ONNX 导出、音频前处理和解码代码。

这是公开的**一份具体模型与转换配置**，不构成“所有能在 310B1 成功编译的 CTC 模型”清单。模型权重、导出图、CANN 版本或形状变化后，都要重新验证。另一份 [ModelZoo WeNet2 指南](https://gitee.com/ascend/ModelZoo-PyTorch/blob/master/ACL_PyTorch/built-in/audio/Wenet2_for_Pytorch/README.md)包含分图及 `--dynamic_dims` 档位编译；当前脚本不提供 `--dynamic_dims` 参数，但可逐档编译静态 OM。该指南展示的设备为 Ascend310P3，不能据此宣称其动态档位方案已在本板通过。

## 可调整的内容

| 内容 | 修改方式 | 默认值 |
| --- | --- | --- |
| ONNX 文件路径 | 第一个参数 | 必填 |
| OM 输出前缀 | 第二个参数 | ONNX 路径去掉 `.onnx` |
| 输入形状 | 第三个参数 | 静态模型可省略；动态模型需填写 |
| 目标芯片 | 环境变量 `SOC_VERSION` | `Ascend310B1` |
| 输入格式 | 环境变量 `ATC_INPUT_FORMAT` | 使用 ATC 的 ONNX 默认值；语音模型示例用 `ND` |
| ONNX 检查使用的 Python | 环境变量 `ONNX_PYTHON` | `python3` |
| 失败后自动重试 | 环境变量 `AUTO_FALLBACK` | `1`；设为 `0` 关闭 |
| 失败后目标 opset | 环境变量 `FALLBACK_OPSET` | 未设置，跳过降级 |
| 失败后融合配置 | 环境变量 `FALLBACK_FUSION_SWITCH_FILE` | 未设置，跳过融合重试 |

例如，其他芯片可以使用 `SOC_VERSION=实际型号 bash onnx_to_om.sh ...`，但必须安装与该芯片兼容的 CANN 工具包。脚本会拒绝覆盖已有 OM；需要重编译时请指定新的输出前缀。

## 验收与限制

- ATC 可能因不支持的 ONNX 算子、数据类型或形状而失败。ONNX INT8 模型也不保证能直接编译为可用的 NPU INT8 OM。
- 本工具只接受 ONNX 文件；其他模型格式需使用各自的转换流程。
- 本流程当前只验收**编译成功并生成非空 `.om`**。这不能证明 OM 的推理输出、精度或性能；同一输入的 ONNX/OM 输出对比可在后续使用官方工具另行开展。
- CTC 解码、音频前处理以及 TTS 后处理由模型所属推理链路负责，不在该转换脚本中。
- 此脚本尚未在目标板上执行真实 ATC 编译；本地验证使用模拟 ATC，板端最终编译结果以实际日志和 OM 文件为准。

本地通用测试使用 requirements 中指定的真实 ONNX Simplifier、Version Converter、模拟 ATC 和模拟 msit；另有一项仅在设置 `SENSEVOICE_REFERENCE_ONNX` 时运行的历史图回归检查。历史源图经新版准备入口生成的输出与本机旧脚本输出哈希一致。尚未在目标板运行新版真实 ATC；`onnxsim` 对这份大型历史模型的简化未完成验证，也不是该成功案例的必需步骤。可运行 `"$ONNX_PYTHON" -m unittest discover -s tests -v` 复现通用测试。

参考：[华为 CANN 8.0.0 ATC 输入形状说明](https://www.hiascend.com/document/detail/zh/canncommercial/800/devaids/devtools/atc/atlasatcparam_16_0029.html)、[sherpa-onnx Zipformer-CTC 转换工作流](https://github.com/k2-fsa/sherpa-onnx/blob/master/.github/workflows/export-zipformer-ctc-to-ascend-20250703.yaml)、[昇腾 FastSpeech2 转换脚本](https://gitee.com/ascend/ascend_community_projects/blob/310B/FastSpeech2/models/atc_static.sh)。
