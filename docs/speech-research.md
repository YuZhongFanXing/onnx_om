# ASR／TTS 在 Ascend310B1 上的类别选型调研

调研日期：2026-11-20。目标环境：Orange Pi AI Pro 20T、Ascend310B1、CANN 8.0.0。本文是选型与转换路线研究；未运行 ATC、未下载模型权重、未修改转换实现。文中的脚本差距审计记录调研时的实现状态；当前已实现范围和操作以[模型分组入口](model-groups.md)为准。

## 结论与选择依据

适合优先投入的范围是：**ASR 的浮点 CTC／独立 encoder，TTS 声学的并行时长模型和少步 flow estimator，TTS 波形生成的卷积 GAN 与频谱预测声码器**。这比只选择 SenseVoice、Matcha、Vocos 更宽，但仍不能承诺这些类别的任意 ONNX 都能转换。

| 部分 | 优先路线 | 优先代表与证据 | 尚不能承诺的事 |
| --- | --- | --- | --- |
| ASR | CTC encoder，优先非流式或固定分块浮点图 | SenseVoice 有本板历史实测；WeNet 有公开 310B1 encoder 案例；Zipformer-CTC 有 Sherpa 上游昇腾导出流程 [L1][S01][S02][S03] | WeNet／Zipformer 在本板的速度、所有 CTC 导出均兼容 |
| TTS 声学 | 时长预测后并行生成 | FastSpeech2 有昇腾 ModelZoo 方案；FastPitch 属于可复用的架构方向 [S07][S08][S09] | 310P3 的方案直接适配 310B1；任意 length regulator 都能从已有 ONNX 自动拆出 |
| TTS 声学 | 少步、可独立导出的 flow estimator | Matcha 有本板三步声学及双语组合实测 [L2][L3][S10] | F5／E2 等同为 flow 的模型都有相同成本和接口 |
| TTS 波形 | 一次并行卷积生成 | HiFiGAN 有昇腾 ModelZoo 方案；MelGAN 可作为同方向的后续覆盖对象 [S15][S16] | 所有 GAN 生成器图通用；BigVGAN 可照搬普通 HiFiGAN 规则 |
| TTS 波形 | 频谱预测，逆变换留 CPU | Vocos 有本板组合实测；iSTFT 路线可按同一计算边界研究 [L2][S17] | 所有 Vocos 均输出三个张量；任意 FFT／复数图都能直接交给 ATC |

Paraformer、多图 VITS、Transducer encoder 是**有条件候选**，不是不支持。它们需要独立导出契约和运行时衔接；没有这些条件时，不符合“拿已有 ONNX，少量通用处理即可转换”的优先目标。

判断收益以完整任务的绝对延迟、RTF、首包延迟和资源占用为主，不采用固定的 CPU 加速倍数门槛。小模型即使加速倍数低，也可能足够快；只加速大模型的一部分，即使内核倍数高，完整任务也可能仍慢。目前只有本地已测路线能给出本板数值，其他候选的推荐表示**值得验证**。

## 当前投入范围与排除条件

以可共用转换逻辑、图内计算集中和整链路预期收益筛选模型，不要求覆盖模型网站的全部导出。ASR 保留 CTC；TTS 保留已适配的并行声学、独立单步 estimator、标准并行卷积生成器及符合接口的频谱预测组件。类别内仍须检查具体导出边界。

完整自回归生成、多步波形扩散、语音大模型、完整 VITS／codec TTS 和跨图缓存复杂的流式系统不作为新增适配目标。需要大量模型专用拆图、未知算子语义改写、自定义 kernel 或运行时重构时停止扩大适配，优先选择已有适合组件导出的模型。FFT／逆 STFT、采样调度和业务后处理可在明确边界下保留在 CPU；这不等于自动拆分任意完整模型。

固定长度文本骨干可使用 `text-encoder` 接口，但仍需按具体导出图验证准备、ATC 编译和板端执行；筛选依据是编译成本与端到端收益，不因“非自回归”标签就保证加速。

## 调研方法与证据边界

按“生成／解码依赖关系 → 可独立编译的计算图 → 现成导出和适配方法 → 同板证据 → 完整链路成本”筛选。查阅作者论文、作者源码、Sherpa 导出工作流、昇腾 ModelZoo 和已有板端记录；普通转载不作为算子兼容或性能结论的依据。

| 证据层次 | 能说明什么 | 不能说明什么 |
| --- | --- | --- |
| 同板实际执行并测量 | 对应权重、图、形状、版本及计时范围内的结果 | 同类别所有模型可用；换权重、句长或导出仍无精度问题 |
| 公开 310B1 转换及推理案例 | 存在已跑通的具体导出路线 | 当前 CANN 8.0.0 性能，或所有芯片／导出版本兼容 |
| 310P／910B 导出方案 | 可借鉴图拆分、固定形状、数据类型和调用方法 | 310B1 兼容性、速度或可直接使用其 OM |
| 作者论文与源代码 | 计算依赖、循环、噪声、长度生成等架构事实 | 昇腾算子覆盖、实际 OM 编译成功率 |

特别核对了 Sherpa 的实际矩阵生成器：目标为 910B／910B2／910B3／910B4／310P3，**没有 310B1**；其中标为 CANN `8.0` 的 310P 镜像实际是 `8.0.rc1`，910B 镜像才是 `8.0.0`。因此不能用“Sherpa 支持 Ascend／CANN 8”替代本板验证。[S02]

网络确实可以访问 GitHub 原始源码、arXiv 和部分华为页面，但不是所有链接均可读。Gitee 的 310B WeNet 目录未取得正文，采用作者在华为云社区发布的执行记录；ModelZoo FastSpeech2 取得搜索索引中的完整说明，后续 GitCode 页面触发限流；HiFiGAN README 曾返回正文，后续 raw 请求出现 404。未取得的导出源码不按已审阅处理；详见文末来源表。

## 分类口径

ASR 与 TTS 是两个任务。TTS 常分成声学生成与波形生成，但 VITS、codec token TTS 等会跨越或改变这个边界，不能强制把所有系统拆成两个 Mel 模型。

ASR 也不能只分“CTC／自回归”。CTC、Transducer、attention encoder-decoder、CIF 非自回归和混合解码是不同维度的路线；Conformer／Zipformer 是 encoder 架构，可能配不同解码头。**选中 Zipformer encoder 不等于选中了 CTC，也不等于完整 Transducer 已加速。**[S03][S24][S25]

TTS 的“flow”也有两种重要情况：Glow-TTS／WaveGlow 的可逆变换链，与 Matcha／F5 的数值积分迭代不是同一执行方式。非自回归同样可能需要多轮迭代、很大的 attention 或较多 CPU/NPU 交互，不能单凭非自回归判断简单或快速。[S10][S12][S19]

## ASR 类别矩阵

下表的难度与收益为架构和现成方案支持下的工程判断，不是新的本板跑分。浮点、无自定义算子、可固定形状是各条优先路线共同前提。

| 类别与代表 | NPU 计算边界／CPU 工作 | 适配障碍和可复用范围 | 证据与结论 |
| --- | --- | --- | --- |
| CTC：CNN 类，如 QuartzNet／Jasper 路线 | 卷积 encoder 与 CTC logits 在 NPU；特征、贪心／束搜索在 CPU | 卷积、归一化、激活占主导时图较直；需查 dilation、padding、dtype 和具体导出。可共用编译后端；不因没有 attention 就保证更快 | QuartzNet 作者论文支持此架构判断；本次未取得这两个代表的 310B1／CANN 8.0.0 实测。**架构候选**，不优先于已有板端证据的路线 [S40] |
| CTC：Conformer／Transformer／Zipformer，如 SenseVoice、WeNet encoder、Zipformer-CTC | 一次或按块 encoder；CTC 后处理 CPU | attention mask、位置编码、Conv1d、归一化、动态长度及量化导出不同。优先作者面向 NPU 准备的浮点图；同一 exporter 的多权重有较强复用价值 | SenseVoice 本板已测；WeNet 公开案例明确 310B1；Zipformer 上游按时长准备专用图。**ASR 首选** [L1][S01][S03] |
| CTC＋attention rescoring：WeNet 类 | 优先仅编译 encoder／CTC 分支；需要时再做 CPU attention 重打分 | 不能把 encoder-only 性能当完整 rescoring 性能。可和 CTC 共用编译后端，重打分策略仍需运行时配置 | 公开 310B1 示例支持 encoder 路线，不证明 attention 分支均已迁移。**CTC 模式优先，重打分有条件** [S01][S26] |
| Transducer：RNN-T／Zipformer Transducer | encoder 上 NPU；小 predictor、joiner、搜索可留 CPU | encoder 缓存、多输入输出、chunk 状态、每次拷贝与搜索开销；流式小块可能无法充分利用 NPU。复用 encoder 编译路径，不能复用完整 CTC 解码 | openEuler 的发布者说明展示 310P1 encoder＋CPU 解码组合及设备侧常驻缓存，不是 310B1 证明。**有条件候选** [S24][S25] |
| CIF／并行非自回归：Paraformer | encoder、alpha predictor、并行 decoder 可分图；CIF 积分与声学 embedding 组织在 CPU | 输出 token 数依输入而变，LFR／CMVN、CIF 尾部处理和 decoder 长度需一致。上游是专门重导出，不是给任意完整 ONNX 加参数 | Sherpa 有三图导出与 CPU CIF 示例，适配 FunASR／WSChuan 路线；芯片矩阵不含 310B1。**优先级在纯 CTC 后** [S04][S05][S06][S27] |
| 自回归 AED：Whisper／distil-Whisper | encoder 可 NPU，decoder 逐 token 调用并维护缓存 | KV cache、长度、停止与搜索；token 循环和小计算调度可能限制收益。可重用 encoder 后端，完整服务仍需专门 runtime | Sherpa 有 encoder／decoder 导出工作流，说明“能转换”与“是否值得”不同。**当前目标不优先完整链路** [S28] |
| 语音 encoder＋LLM：Fun-ASR-Nano 等 | encoder／adapter 可独立处理，文本生成器仍有逐 token 成本 | 权重规模、量化、LLM backend、缓存与跨组件接口；仅迁移 encoder 无法消除生成瓶颈 | 作者提供多种部署后端，不构成本板 OM 高收益证明。**排除本轮通用 OM 重点** [S29] |
| 混合 DNN／HMM：Kaldi TDNN／TDNN-F 路线 | 神经声学网络可独立；HMM／词典／语言模型及 WFST 解码保留 CPU | 上下文拼帧、声学得分缩放、状态及 decoder 资产都要匹配；不是只有一份神经网络 ONNX 就有完整 ASR。可借 encoder 后端，不能借 CTC 后处理 | Kaldi 官方文档描述独立的 HCLG 解码图。**有现成完整系统时条件评估，不优先新建适配** [S42] |

CTC 细分中的 CNN 与 attention encoder 都值得覆盖，不能据模型标签硬编码一套改图规则。CTC 是降低解码复杂度的有利条件；实际编译难度仍由 encoder 图决定。与之相对，Transducer 并非“自回归所以必然不值得”：若 encoder 占主要耗时且状态可常驻，也可能获益，需测量完整链路后决定。

WeNet 公开案例固定输入为 `speech` 的 1×1478×80 和长度向量，ATC 指定 Ascend310B1；作者报告生成 OM 并完成识别。它还提到超长音频末尾遗漏，因此不能把这个固定长度案例当作任意长输入已正确处理的证明。[S01]

Paraformer 的上游 predictor 导出只产生 alpha，CPU 程序再形成 acoustic embedding；这是一种可复用的**模型家族导出契约**。示例 runtime 还把 decoder 放在设备 1，其余组件放设备 0；在单设备板上必须调整，不能原样照搬。该示例采用动态形状推理，当前工作区的固定输入规划不是等价实现。[S05][S06]

## TTS 声学生成类别矩阵

| 类别与代表 | NPU 计算边界／CPU 工作 | 适配障碍和可复用范围 | 证据与结论 |
| --- | --- | --- | --- |
| 自回归 Mel：Tacotron／Tacotron2 | text encoder 可一次执行，attention decoder 逐帧或逐组输出 | decoder 状态、停止门、attention 与循环；改成多次小 OM 调用仍有调度负担 | 作者定义为循环 seq2seq 特征预测。**不作为通用加速首选**；不是宣称数学上不能编译 [S11] |
| 时长预测、前馈并行：FastSpeech／FastSpeech2／FastPitch | text encoder、预测器、Mel decoder 可 NPU；文本前端和必要的 duration 展开在 CPU | length regulator 的重复／展开依数据而变；pitch／energy 表示、mask 和多说话人条件不同。固定接口、拆分点一致的 exporter 可覆盖多权重 | FastSpeech2 有 310P3／CANN 6.0.RC1 官方转换方案；FastPitch 作者确认并行结构，但没有本板性能证据。**新增声学优先路线** [S07][S08][S09] |
| 可逆 normalizing flow：Glow-TTS | text encoder／时长预测＋并行 flow decoder；噪声与长度组织可外置 | reverse flow、长度对齐、mask、可逆卷积及噪声；训练中的对齐搜索不能直接当推理必需算子 | 作者推理源码可检查独立计算边界。**保留候选，优先级低于有昇腾方案的并行时长模型** [S12] |
| 少步 flow matching：Matcha | 每步 estimator NPU，prefix／噪声／Euler 调度 CPU | 需把单步网络与循环分开；固定容量补齐必须修正归一化和 attention 有效范围。可复用同一 estimator 导出契约，不能根据输入 rank 自动认定语义 | 本板已有三步及组合实测。**继续保留为主路线**，并非所有声学模型只选这一类 [L2][L3][S10] |
| 较多步 diffusion／flow：Grad-TTS、F5／E2-TTS | 可将 denoiser／vector field 单步图放 NPU；采样调度 CPU | 迭代数、长序列 attention、条件引导、参考音频和长度估计都会增加总成本；CFG 可能增加每步实际计算量 | F5 API 默认 `nfe_step=32`，与本地 Matcha 三步实验不是同一预算。**不优先完整模型**；已有少步检查点时重新评估 [S13][S14][S43] |
| 一致性／蒸馏少步生成：FlashSpeech 等 | 单次或少次 latent 生成子图 | 推理图可能简单，但必须有可用权重、作者导出、可复现 frontend 与声码器；不能仅把普通 diffusion 的步数调低冒充蒸馏模型 | 作者研究支持少步方向，本次未取得成熟 310B1 ONNX→OM 方案。**观察候选，不纳入已支持清单** [S30] |
| 变分／flow＋GAN 组合：VITS／Piper／Melo 路线 | 可分 text／duration、flow、wave decoder；也可能提供整体推理 ONNX | 原始 VITS 含随机 duration、随机 latent 和数据决定输出长度；应外置噪声、处理长度展开后再考虑分图。不同派生模型接口不统一 | 作者代码直接可见随机与长度生成。**已有确定性适配图时可选，任意完整 VITS 不作为简单通用输入** [S18] |
| 离散 token 生成：CosyVoice／VALL-E 类；Masked codec：MaskGCT 类 | token 生成、token→声学／codec decoder 分开评估 | AR token 路线有循环；MaskGCT 非 AR 仍有多轮生成；提示音频、tokenizer 和 codec 增加组件，不能归入普通 text→Mel | CosyVoice 源码区分 LLM、flow、HiFT；MaskGCT 论文明确非 AR。**完整系统不优先；其中独立并行子图可另评估** [S20][S21] |

“并行时长声学”和“少步 flow estimator”应并列保留：前者计算轮数少、已有官方昇腾方案；后者已有本板证据。两者谁更快，仍取决于具体检查点、长度分布、CPU prefix、声码器和数据传输。

FastSpeech2 方案不是对任意 ONNX 的通用修补器：官方说明涉及源码导出、多子模型和 source／Mel 长度档位。其表述与本板版本也不同。因此可借鉴的是**拆分边界和编译方法**，不是直接认定同类权重全部成功。[S07]

## TTS 波形生成类别矩阵

| 类别与代表 | 适合编译的部分 | 适配障碍和可复用范围 | 证据与结论 |
| --- | --- | --- | --- |
| 自回归采样：WaveNet／WaveRNN／LPCNet | 条件网络可并行，核心波形采样有逐采样依赖 | 极多小步、状态与 CPU/NPU 往返；LPCNet 等已有专门 CPU 优化路径，不能认为小模型上 NPU 一定划算 | 作者论文确认顺序生成及 CPU 优化方向。**不优先迁移完整采样链** [S11][S22][S23] |
| 卷积 GAN：MelGAN／HiFiGAN／Parallel WaveGAN | 给定 Mel／条件及外部噪声后，一次执行生成器 | ConvTranspose、dilation、padding、weight norm 移除、噪声输入和多带 PQMF；不同变体仍需检查。可共用卷积图编译后端及已证明等价的导出规则 | HiFiGAN 有 310P3 官方方案，MelGAN 作者明确卷积并行生成。**新增声码器优先路线**，并非本板已测 [S15][S16] |
| 复杂并行 GAN：BigVGAN／带源激励的 HiFT 等 | 可独立生成器或预测子图 | BigVGAN 抗混叠激活与重采样；源激励模型还可能有 F0、谐波及噪声。CUDA 自定义 kernel 不能交给 ATC；需标准算子版本，仍需验证图 | BigVGAN 作者同时提供 Torch／CUDA 实现。**条件候选，不能套普通 HiFiGAN 即宣称支持** [S31][S20] |
| 频谱预测＋逆变换：Vocos／iSTFTNet 路线 | 卷积／线性频谱预测在 NPU，逆 STFT 与拼接可 CPU | 复数、FFT、窗口和边界；分块需要正确上下文。三输出是本地 Vocos 导出的特定接口，不是整个类别定义 | Vocos 作者 head 先生成幅度及相位再逆变换；iSTFTNet 作者以逆变换替代部分输出层。本地 Vocos 边界已测。**保留主路线** [S17][S41][L2] |
| 可逆 flow：WaveGlow | 固定层数的逆 flow 及上采样网络 | 随机 latent 外置、可逆卷积、张量变换；通常图和计算比轻量卷积 GAN 更重，具体仍看检查点 | 作者强调不需自回归。**技术可选但不优先新增**，本次未找到同板收益证据 [S19][S32] |
| diffusion 波形：DiffWave／WaveGrad | 单步波形 denoiser | 每步处理高采样率长序列，多次采样和随机更新；即使 fast sampling 仍需核对迭代与传输成本 | 作者实现存在明确的采样调度。**不优先完整链路**；不把“并行处理每一步”当一次生成 [S33][S34] |
| codec decoder：EnCodec／DAC 路线 | 码本查表／latent→波形 decoder；与 token 生成器分开 | 输入不是普通 Mel；码本数、带宽、采样率、流式缓存、Snake 等激活不同。卷积 decoder 可借后端，但需 codec 契约 | DAC 作者 decoder 可见卷积／转置卷积和 Snake。**有相应 token TTS 需求时再选，不能直接替换现有 Mel 声码器** [S35] |

声码器通常不直接决定中文或英文覆盖，但必须匹配声学模型的采样率、Mel 定义、hop、频率范围和归一化。不能因为都是 80 维 Mel 就任意互换。多带／PQMF、频谱／iSTFT、codec decoder 都需要各自明确的后处理契约。

### 中文与中英混合的实际候选

中文 ASR 可优先跟进公开 WeNet encoder 与 Sherpa `zipformer-ctc-zh-2025-07-03` 导出，后者工作流明确下载中文 source models。它们增加新的中文候选，但中英混合能力仍须按实际检查点测试；不能把 encoder 架构当作语言覆盖承诺。[S01][S03]

TTS 的中／英／混合已有本地双语 Matcha 组合记录。FastSpeech2 的 ModelZoo 示例使用 LJSpeech 路线，现阶段是转换方法证据，不是中文或双语音色已就绪的证据；新增中文权重必须保留对应词典、音素表、前端与 Mel 规范。HiFiGAN／Vocos 的语言无关性也不意味着它们能与任意声学检查点直接组合。[L2][S07][S15]

<a id="board-baselines"></a>

## 本板基线：哪些速度已经有证据

| 基线 | 已记录的结果 | 计时与质量限制 |
| --- | --- | --- |
| SenseVoice | 5 秒输入估计耗时 1.161 秒，RTF 0.232；23.25／37.93 秒输入估计 RTF 0.118／0.101 | 3 段音频、6 个分段、18 次 NPU 执行；由分段中位耗时加另测前端构成，排除切段和文件 I/O，不是完整服务墙钟。长样本存在 CER 差异 [L1] |
| 双语 Matcha＋Vocos | 六条中／英／混合文本、36 次合成：CPU 平均 11.142 秒；两网络 NPU 平均 2.176 秒，RTF 0.490；仅声学 NPU 为 5.445 秒，RTF 1.226 | 文本前端、prefix、Euler、Mel 处理、逆 STFT 仍 CPU。该记录的前端准备方式与正式服务不同，不能当实时首包性能；不是 62 条双语回归 [L2] |
| Baker Matcha 声学＋CPU Vocos | 62 条文本、278 分句：总耗时 944.74→483.73 秒，RTF 1.1076→0.5671；三步估计含调度及传输 561.77→86.78 秒 | 缓存音素，排除加载及文本前端；CPU 声码器／逆 STFT 占 NPU 方案约 76.4%。有一条 Mel 相对误差超过记录中的复核线，回转写 CER 12.77%→13.00%；属诊断结果，不能宣称无损 [L3] |

这些记录说明两件事：迁移主要张量计算确实可能带来明显收益；只看 estimator 内核会高估整个 TTS 的收益。新增候选应复用同一批输入和计时范围与这些基线比较，记录首包、整句及长输入表现，不能把其他设备的 FPS 或论文 GPU RTF 直接搬过来。

编译时间也不等于推理时间：本地 Matcha 96 帧 estimator 首次成功编译约 24 分钟，OM 约 24 MiB。它是特定图和当时缓存条件下的记录，不能推算所有类别编译耗时。[L3]

## 通用脚本应该按什么边界复用

可实现的通用性是“**共同后端＋少量有明确导出契约的路线**”。一个路线覆盖结构兼容的多个权重／模型；不同路线仍可由统一入口调度。下面是研究建议的逻辑分组，不表示这些适配器已经实现，也不要求写成多个独立 shell 文件。

| 建议路线 | 接收的图 | 可覆盖范围 | 必须独立处理的边界 |
| --- | --- | --- | --- |
| CTC／encoder 编译 | 浮点特征→logits 或 encoder states，允许长度和显式缓存 | CTC 的 CNN／Conformer／Zipformer 及兼容 encoder 子图可共用固定形状 ATC 后端 | SenseVoice 量化适配；流式 cache；输出实际长度；不能自动变成完整 RNNT／Whisper 服务 |
| 并行时长声学 | duration 展开已兼容，或由作者明确拆成 prefix＋Mel decoder 的图 | FastSpeech2／FastPitch 等同一导出契约下的多权重 | 长度展开、pitch／energy、speaker 条件及 Mel 规范；decoder 单独接收浮点特征，不能只允许 token 输入 |
| 单步迭代声学 | 确定性 state＋time＋condition→velocity／noise prediction | 结构兼容的 Matcha 和其他单步估计图 | sampler、步数、CFG、噪声和分块由 runtime 管理；增加具体模型需验证条件及 mask 语义 |
| 卷积波形生成 | 标准算子的并行生成器，输入为匹配的 Mel／条件 | HiFiGAN／MelGAN 及兼容卷积图；3D 或已证明等价的 4D 导出 | ConvTranspose／padding；多带 PQMF；BigVGAN／HiFT 等复杂生成器不能凭名称继承支持 |
| 频谱预测 | 声学特征→明确约定的频谱表示 | 本地 Vocos 与具有稳定频谱接口的同类导出 | 输出可以是幅相、实虚等不同契约，逆变换及上下文处理随契约走 |

Paraformer／VITS 在具备作者分图、确定性接口和完整 CPU 部分时，可作为独立组合路线加入；不应为了覆盖名称而强行塞入已有组。

### 常见不兼容是否能统一解决

| 问题 | 有依据的统一办法 | 通用性的终点 |
| --- | --- | --- |
| 无用 opset 域声明导致解析失败 | 在副本中删除确实没有节点引用的域，保存变更记录 | 真实使用自定义域时不能删声明冒充支持；本地函数展开后应重新核查 |
| 标准 ONNX 本地函数 | 官方 inliner 展开，再 checker／形状推断 [S36] | 不保证函数体算子获 CANN 支持；展开可能增大图 |
| 常量形状计算、冗余图 | ONNX shape inference、onnxsim 的常量折叠与图简化 [S37][S38] | 数据决定输出长度、真正缺失的算子不能靠简化解决 |
| opset 与 parser 不匹配 | 对有官方转换适配的算子执行 version converter，验证数值 | 降低版本号不是转换；缺 adapter／新语义必须停止 |
| 空 Slice 等已知模式 | 使用 Ascend auto-optimizer 中满足匹配条件的知识规则，如 KnowledgeEmptySliceFix [S39] | 仅看到 Concat 报错不足以证明适用；不能默认运行全部规则 |
| Conv1d／布局效率问题 | 优先使用作者或 ModelZoo 的兼容 exporter；只有完整匹配且有等价验证时才复用升维规则 | Conv、ConvTranspose 的权重、group、pad、输出裁剪必须同时处理；不能只改输入维度 |
| 量化 ONNX | 优先取得原始浮点权重；已知量化格式可使用已验证适配 | 从 INT8 权重转浮点不会恢复量化前精度；不泛化 SenseVoice 的改写到任意模型 |
| 图内随机数、CIF、时长展开、FFT／复数 | 外置到 CPU，或用作者准备的确定性组件导出 | 从任意 ONNX 自动找语义拆图不属于简单通用修复，需家族适配和中间结果验证 |
| padding／mask／normalization 变化 | 以真实长度、有效范围和 CPU 对照验证 bucket 改写 | 补零不一定等价，尤其有时间归一化、attention 或分块声码器边界时 |
| 芯片缺少算子实现 | 已知等价基础算子分解；否则更换导出／模型 | 需要新自定义 kernel 或大量模型专属重写时，按本次目标停止投入 |

官方 ATC、ONNX 与 Ascend 优化工具提供的是组件；本仓库的识别、路由、分组和已知图改写是项目实现。没有找到一个成熟的上游脚本能对上述所有类别的任意 ONNX 自动完成拆图、补算子、数值验收与加速保证。这里建议复用成熟组件和作者导出方法，不能把自写调度封装称为“官方通用语音转换方案”。

## 当前脚本的具体差距

以下为调研时只读审计发现的差距，未运行转换；它用于记录选型依据，不代表这些缺口一直未处理。当前实现详见[模型分组入口](model-groups.md)。

| 现状 | 与研究目标的差距 | 对选型的影响 |
| --- | --- | --- |
| 统一规划、显式分组、固定输入、调用 ATC；已有 SenseVoice 专用准备 | 通用组主要按类型／rank／batch 检查，不证明结构、算子支持或性能 | 不能用 `--group` 清单代替已支持模型清单 |
| `ctc`／`transducer-encoder` 接收三维特征 | 尚无 cache 契约、跨图执行或 RNNT 搜索 | 适合准备好的 encoder；完整流式路线需 runtime 证据 |
| `paraformer` 是单图通用检查 | 未实现上游三图导出、CPU CIF、LFR／CMVN、多阶段长度 | 类别名称存在不表示上游 Paraformer 成熟方案已集成 |
| `parallel-acoustic` 仅以二维整数 token 为主输入 | 成熟拆图后的 Mel decoder 可能以浮点三维特征输入；未提供 duration 拆分 | 会拒绝部分恰恰更适合 NPU 的组件图 |
| `hifigan` 固定三维特征输入 | ModelZoo README 实际 ATC 示例采用四维 Mel 输入；其接口表与命令本身也不一致，需以真实 exporter／图验证 | 当前接口检查不能完整接收该成熟导出路线；不能只改 rank 就认定适配完成 [S15] |
| `vocos` 要求三个三维输出 | 这是本地特定幅度／相位分解接口 | 应保持该已知契约明确，不能据此代表所有频谱声码器 |
| 通用组提前拒绝本地函数、控制流、量化、随机图 | 本地函数原本可能通过官方 inliner 规范化；后端重试存在也不表示分组入口可达 | 应区分安全可规范化的结构与必须专用适配的结构 |
| 参考图结构匹配及合成夹具测试 | 结构相同的新浮点权重仍可能数值异常，夹具不代表真实声学图 | 每个真实 exporter 需要独立验证，不能凭单测给类别背书 |
| 没有统一的真实精度／完整链路性能验收 | 编译成功仅生成 OM，不能决定是否值得保留 | 后续要把编译、数值、完整任务速度分开记录 |

新增适配应先确定 exporter／图契约，再扩展检查与复用规则。仅增加 `--group` 名称、放宽 rank 或无限尝试融合开关，不会解决这些差距。

## 候选优先级与后续最小验证

| 优先级 | 对象 | 理由／停止条件 |
| --- | --- | --- |
| 优先保留 | 已有 SenseVoice、Matcha estimator、Vocos 图契约 | 本板已有执行记录；作为数值和完整任务速度的比较基线，不代表本轮重编译过 |
| 优先补充 | WeNet 的 310B1 encoder 路线、面向 Ascend 的 Zipformer-CTC 浮点导出 | 检验 CTC 后端能否覆盖第二个真实 exporter；若需新 kernel／大量专属重写则降低优先级 |
| 优先补充 | FastSpeech2 的并行时长路线、HiFiGAN 的标准生成器路线 | 补上有成熟外部方案而现有脚本缺失的声学／波形类型；先取得可审阅的 exporter 和真实图 |
| 条件进入 | Paraformer 三图、已有适配导出的 VITS、Transducer encoder | 能复用作者导出且 CPU 部分成本合理时进入；不为任意整图编写复杂自动拆分 |
| 暂不投入完整链路 | Whisper／语音 LLM、Tacotron、AR 波形、多步大 diffusion、复杂 codec TTS | 本轮目标下循环、组件与 runtime 成本较大；已有现成少步／确定性子图可单独重新评估 |

随后若进入实际验证，至少需要以下可复查步骤；它们是验证清单，不是本轮执行记录：

1. **只读收集**：每条优先路线取得一个真实浮点 ONNX 及 exporter 版本，记录 SHA256、opset、算子属性／dtype／shape、外部权重、前后处理与许可证。先查图，不先编译。
2. **证明复用**：对同一 exporter 的第二个检查点或配置进行只读检查。相同规则能否覆盖两份真实图，比增加类别标签更有意义；尚无第二图时标为仅单图验证。
3. **规范化对照**：所有改写在副本进行，以同一输入比较改写前后 CPU 输出；随机数固定且外置。涉及长度与 mask 时包含边界和非满 bucket 输入，不通过便不交 ATC。
4. **单个最小形状编译**：得到用户允许后才启动。记录版本、命令、峰值内存、编译时间、OM 大小和日志。沿用用户“资源过高就终止”的要求；资源阈值先依据当时可用内存及服务负载确定，不在无测量时虚构安全数值。
5. **实际执行与精度**：ACL 真执行、有限值、有效区间对齐；ASR 查 logits／CER／WER，TTS 查 Mel／音频及试听，不能只用余弦或单个绝对误差代替质量判断。
6. **完整任务对比**：常驻加载后分开记录前端、拷贝、execute、CPU 解码／调度、声码器和后处理；另测冷启动、首包、整句与长输入 RTF，使用与基线一致的输入范围。
7. **决定保留**：速度接近或优于适用的本板基线、资源可承受、质量合格且适配可复用，才登记为已验证支持；每个结论绑定权重、exporter、形状和环境。

## 来源与可访问性

网页访问日期均为 2026-11-20。`master`／`main` 链接可变，来源表不是模型文件的哈希清单。除明确写明搜索索引／访问受限的条目外，取得了页面或源码正文；论文主要用于核对架构，未采用其 GPU 性能作为本板数据。这里的“未取得”不表示资源不存在。

| 引用 | 来源及读取范围 | 本文使用范围 |
| --- | --- | --- |
| L1 | [SenseVoice 原始汇总](../sensevoice-310b1/reference/summary.json)、[数值检查](../sensevoice-310b1/reference/numerical_check.json) | 本板历史执行及计时边界 |
| L2 | 本机 `test/orangepi_pinyin_test/MATCHA_BILINGUAL_NPU.md`，原记录未随仓库分发；摘要见[本板基线](#board-baselines) | 六条／36 次组合测试；历史说明不推断当前正式服务状态 |
| L3 | 本机 `test/orangepi_pinyin_test/MATCHA_ACOUSTIC_NPU_EXPLORATION.md`，原记录未随仓库分发；摘要见[本板基线](#board-baselines) | 单步图、编译耗时、bucket 有效范围、CPU 声码器瓶颈及质量差异 |
| S01 | [作者张辉：在小藤上实现 WeNet 自动语音识别](https://bbs.huaweicloud.com/blogs/410091)，2023-09-01 | 公开 310B1 encoder 案例；未给出可比 RTF／CANN 8.0.0 证明；链接的 Gitee 源码正文未取得 |
| S02 | [Sherpa Ascend 导出文档](https://k2-fsa.github.io/sherpa/onnx/ascend/export.html)、[矩阵生成器](https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/.github/scripts/export-ascend/generate_zipformer_ctc_20250703.py) | 逐项检查 SoC 与实际 CANN 镜像；不是全部 CI 作业成功证明 |
| S03 | [Zipformer-CTC Ascend 工作流](https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/.github/workflows/export-zipformer-ctc-to-ascend-20250703.yaml) | 专用时长图、输入形状、ATC 和测试程序路径 |
| S04 | [Paraformer Ascend 工作流](https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/.github/workflows/export-paraformer-to-ascend-npu.yaml) | 三图导出及编译；FunASR／WSChuan 路线 |
| S05 | [Paraformer predictor 导出源码](https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/scripts/paraformer/ascend-npu/export_predictor_onnx.py) | 只输出 alpha；不是完整 CIF |
| S06 | [Paraformer OM 推理源码](https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/scripts/paraformer/ascend-npu/test_om.py) | CPU CIF、LFR、动态推理及设备选择 |
| S07 | [Ascend ModelZoo FastSpeech2](https://gitcode.com/Ascend/ModelZoo-PyTorch/tree/master/ACL_PyTorch/built-in/audio/FastSpeech2_for_PyTorch) | 搜索索引取得说明：310P3、CANN 6.0.RC1、分图和动态档位。后续正文限流，导出源码未稳定取得；不声称逐行审阅其实现 |
| S08 | [FastSpeech 2 作者论文](https://arxiv.org/abs/2006.04558) | 非 AR、duration／pitch／energy，区别 FastSpeech2s |
| S09 | [FastPitch 作者论文](https://arxiv.org/abs/2006.06873)、[FastSpeech2 length regulator 源码](https://github.com/ming024/FastSpeech2/blob/master/model/modules.py) | 并行架构与长度展开的不同计算边界 |
| S10 | [Matcha 作者 flow matching 源码](https://raw.githubusercontent.com/shivammehta25/Matcha-TTS/main/matcha/models/components/flow_matching.py) | 噪声、estimator、Euler 循环 |
| S11 | [Tacotron2 作者论文](https://arxiv.org/abs/1712.05884) | 循环声学及 WaveNet 路线 |
| S12 | [Glow-TTS 作者源码](https://raw.githubusercontent.com/jaywalnut310/glow-tts/master/models.py) | 时长、噪声、反向 flow；区别 ODE 采样 |
| S13 | [F5-TTS 作者 API 源码](https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/api.py) | 默认 32 步及参考音频接口，不估算本板速度 |
| S14 | [E2-TTS 作者论文](https://arxiv.org/abs/2406.18009) | 非 AR flow 路线，不视为一次前馈 |
| S15 | [Ascend ModelZoo HiFiGAN](https://gitcode.com/Ascend/ModelZoo-PyTorch/tree/master/ACL_PyTorch/built-in/audio/HiFiGAN_for_PyTorch)、[README raw 路径](https://raw.githubusercontent.com/Ascend/ModelZoo-PyTorch/master/ACL_PyTorch/built-in/audio/HiFiGAN_for_PyTorch/README.md) | README 曾读得 310P3／CANN 6.0.RC1 与四维 ATC 输入；随后请求出现超时／404。未取得 exporter，不宣称已证明其具体升维算法 |
| S16 | [MelGAN 作者论文](https://arxiv.org/abs/1910.06711) | 并行卷积生成器 |
| S17 | [Vocos 作者频谱 head 源码](https://raw.githubusercontent.com/gemelo-ai/vocos/main/vocos/heads.py) | 幅度／相位／逆变换边界，不把本地三输出泛化为全部导出 |
| S18 | [VITS 作者推理源码](https://github.com/jaywalnut310/vits/blob/main/models.py) | duration、随机 latent、数据决定的波形长度 |
| S19 | [WaveGlow 作者论文](https://arxiv.org/abs/1811.00002) | 非 AR 可逆 flow 波形生成 |
| S20 | [CosyVoice 作者运行时源码](https://raw.githubusercontent.com/QwenAudio/CosyVoice/main/cosyvoice/cli/model.py) | LLM／flow／HiFT 的组合与缓存边界 |
| S21 | [MaskGCT 作者论文](https://arxiv.org/abs/2409.00750) | 非 AR codec token 路线，不能归为 AR LLM |
| S22 | [WaveRNN 作者论文](https://arxiv.org/abs/1802.08435) | 顺序采样与专门 CPU 优化方向 |
| S23 | [LPCNet 作者论文](https://arxiv.org/abs/1810.11846) | 线性预测＋循环采样，非普通并行声码器 |
| S24 | [Transducer 作者论文](https://arxiv.org/abs/1211.3711) | encoder／prediction／解码依赖关系 |
| S25 | [openEuler X-ASR 发布说明](https://huggingface.co/openEuler/sherpa-onnx-asr) | 发布者声明的 310P1 encoder＋CPU decoder／joiner、设备侧缓存；未独立复现 |
| S26 | [WeNet 作者仓库](https://github.com/wenet-e2e/wenet) | CTC／attention 混合路线的语义背景，不替代 310B1 样例证据 |
| S27 | [Paraformer 作者论文](https://arxiv.org/abs/2206.08317) | 非 AR 分类依据 |
| S28 | [Whisper Ascend 工作流](https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/.github/workflows/export-whisper-to-ascend-npu.yaml) | encoder／decoder 分别导出和编译；不提供本板收益证明 |
| S29 | [Fun-ASR 作者仓库](https://github.com/QwenAudio/Fun-ASR) | encoder＋生成器及多个部署后端；没有将其 CPU／CUDA 优化当作 OM 结果 |
| S30 | [FlashSpeech 作者论文](https://arxiv.org/abs/2404.14700) | 一致性少步生成方向；未取得本板成熟转换证据 |
| S31 | [BigVGAN 作者实现](https://github.com/NVIDIA/BigVGAN/blob/main/bigvgan.py)、[CUDA kernel 说明](https://github.com/NVIDIA/BigVGAN) | 标准 Torch 与专门 CUDA 激活实现的区别 |
| S32 | [WaveGlow 作者推理源码](https://raw.githubusercontent.com/NVIDIA/waveglow/master/glow.py) | 固定 flow、噪声及可逆卷积 |
| S33 | [DiffWave 作者采样源码](https://raw.githubusercontent.com/lmnt-com/diffwave/master/src/diffwave/inference.py) | 迭代采样及 fast sampling，不采用 GPU 性能 |
| S34 | [WaveGrad 作者论文](https://arxiv.org/abs/2009.00713) | 迭代波形生成 |
| S35 | [DAC 作者 decoder 源码](https://raw.githubusercontent.com/descriptinc/descript-audio-codec/main/dac/model/dac.py) | 卷积／转置卷积、Snake 与 codec 接口；不声称已审阅所有 EnCodec 导出 |
| S36 | [ONNX 官方 inliner](https://onnx.ai/onnx/api/inliner.html) | 标准本地函数展开能力；网页当前版本不等于本机安装版本 |
| S37 | [ONNX 官方 shape inference](https://onnx.ai/onnx/api/shape_inference.html) | 形状推断能力与限制 |
| S38 | [ONNX Simplifier 项目](https://github.com/onnxsim/onnxsim) | 常量折叠与简化工具，不是缺算子补全器 |
| S39 | [Ascend auto-optimizer 知识规则](https://raw.githubusercontent.com/Ascend/msadvisor/master/auto-optimizer/docs/knowledge_optimizer/knowledge_optimizer_rules.md) | 模式约束下的规则复用，不是模型类别整体兼容声明 |
| S40 | [QuartzNet 作者论文](https://arxiv.org/abs/1910.10261) | 一维可分离卷积、归一化、激活及 CTC |
| S41 | [iSTFTNet 作者论文](https://arxiv.org/abs/2203.02395) | 卷积上采样与显式逆变换，不等同本地 Vocos 接口 |
| S42 | [Kaldi 官方解码图文档](https://kaldi-asr.org/doc/graph.html) | HMM、上下文、词典和语言模型组成的 HCLG |
| S43 | [Grad-TTS 作者论文](https://arxiv.org/abs/2105.06337) | 扩散声学生成路线，未采用 GPU 速度推算本板 |

[L1]: ../sensevoice-310b1/reference/summary.json
[L2]: #board-baselines
[L3]: #board-baselines
[S01]: https://bbs.huaweicloud.com/blogs/410091
[S02]: https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/.github/scripts/export-ascend/generate_zipformer_ctc_20250703.py
[S03]: https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/.github/workflows/export-zipformer-ctc-to-ascend-20250703.yaml
[S04]: https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/.github/workflows/export-paraformer-to-ascend-npu.yaml
[S05]: https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/scripts/paraformer/ascend-npu/export_predictor_onnx.py
[S06]: https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/scripts/paraformer/ascend-npu/test_om.py
[S07]: https://gitcode.com/Ascend/ModelZoo-PyTorch/tree/master/ACL_PyTorch/built-in/audio/FastSpeech2_for_PyTorch
[S08]: https://arxiv.org/abs/2006.04558
[S09]: https://arxiv.org/abs/2006.06873
[S10]: https://raw.githubusercontent.com/shivammehta25/Matcha-TTS/main/matcha/models/components/flow_matching.py
[S11]: https://arxiv.org/abs/1712.05884
[S12]: https://raw.githubusercontent.com/jaywalnut310/glow-tts/master/models.py
[S13]: https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/api.py
[S14]: https://arxiv.org/abs/2406.18009
[S15]: https://gitcode.com/Ascend/ModelZoo-PyTorch/tree/master/ACL_PyTorch/built-in/audio/HiFiGAN_for_PyTorch
[S16]: https://arxiv.org/abs/1910.06711
[S17]: https://raw.githubusercontent.com/gemelo-ai/vocos/main/vocos/heads.py
[S18]: https://github.com/jaywalnut310/vits/blob/main/models.py
[S19]: https://arxiv.org/abs/1811.00002
[S20]: https://raw.githubusercontent.com/QwenAudio/CosyVoice/main/cosyvoice/cli/model.py
[S21]: https://arxiv.org/abs/2409.00750
[S22]: https://arxiv.org/abs/1802.08435
[S23]: https://arxiv.org/abs/1810.11846
[S24]: https://arxiv.org/abs/1211.3711
[S25]: https://huggingface.co/openEuler/sherpa-onnx-asr
[S26]: https://github.com/wenet-e2e/wenet
[S27]: https://arxiv.org/abs/2206.08317
[S28]: https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/.github/workflows/export-whisper-to-ascend-npu.yaml
[S29]: https://github.com/QwenAudio/Fun-ASR
[S30]: https://arxiv.org/abs/2404.14700
[S31]: https://github.com/NVIDIA/BigVGAN/blob/main/bigvgan.py
[S32]: https://raw.githubusercontent.com/NVIDIA/waveglow/master/glow.py
[S33]: https://raw.githubusercontent.com/lmnt-com/diffwave/master/src/diffwave/inference.py
[S34]: https://arxiv.org/abs/2009.00713
[S35]: https://raw.githubusercontent.com/descriptinc/descript-audio-codec/main/dac/model/dac.py
[S36]: https://onnx.ai/onnx/api/inliner.html
[S37]: https://onnx.ai/onnx/api/shape_inference.html
[S38]: https://github.com/onnxsim/onnxsim
[S39]: https://raw.githubusercontent.com/Ascend/msadvisor/master/auto-optimizer/docs/knowledge_optimizer/knowledge_optimizer_rules.md
[S40]: https://arxiv.org/abs/1910.10261
[S41]: https://arxiv.org/abs/2203.02395
[S42]: https://kaldi-asr.org/doc/graph.html
[S43]: https://arxiv.org/abs/2105.06337
