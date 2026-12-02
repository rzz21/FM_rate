# 无线 FM 预训练权重与配置总表

对象：原版 LWM、LWM 1.1、LWMa true_grid、WiFo、SWiT、LWLM、CSI-MAE Base、CSI-CLIP。这里集中保存模型事实与权重；研究设计见 [实验与实现方案](../README.md)。不涉及 lwm_cr、部署或中间特征压缩。

**口径：**“场景”可能指独立地图、地图内区域、BS×带宽配置或轨迹生成条件，不能直接横向比较数字。“数据量”区分训练、验证、测试和原始数据池；没有公开每个权重的训练清单时明确标记。参数量、state_dict 张量元素数与含优化器的文件大小也分别报告。以下没有将代码默认值一律认定为历史权重的训练配置。

## 模型大小速查：M 参数量

**1 M = 1,000,000个参数，不是MB文件大小。** 对表征评测优先比较encoder/backbone列；完整模型列含重建decoder或预训练投影头。SWiT按单套online网络统计，不把EMA target复制一遍算进模型大小，也不计优化器和loss状态。

| 模型 | 完整预训练模型参数量（M） | Encoder / backbone参数量（M） | 完整模型精确参数个数 |
|---|---:|---:|---:|
| LWM 原版 | **0.604 M** | **0.598 M** | 603,712 |
| LWM 1.1 | **2.470 M** | **2.449 M** | 2,470,304 |
| LWMa true_grid | **0.596 M** | **0.590 M** | 595,584 |
| WiFo Tiny | **0.392 M** | **0.214 M** | 391,616 |
| WiFo Little | **1.430 M** | **0.820 M** | 1,430,016 |
| WiFo Small | **5.497 M** | **3.214 M** | 5,497,472 |
| WiFo Base | **21.595 M** | **12.719 M** | 21,595,008 |
| WiFo Large | **86.093 M** | **56.856 M** | 86,093,440 |
| CSI-MAE Base | **111.657 M** | **85.648 M**（原256×256位置网格） | 111,656,704 |
| CSI-CLIP | **49.373 M**（双分支及投影头） | **23.505 M**（仅CSI ResNet50） | 49,372,673 |
| SWiT nlos_63k | **11.640 M** | **1.863 M** | 11,640,232 |
| SWiT 其余10个已下载权重 | **13.739 M** | **1.863 M** | 13,739,432 |
| LWLM | 未取得权重，不能实测 | **5.27 M（论文v1报告）** | 未确认 |

CSI-MAE/CSI-CLIP实测依据见[编码器对照与参数统计](../audit/new_model_validation.json)。CSI-MAE的85.648M对应原256×256位置网格；64×128适配后注册参数85,476,096，仅固定位置张量长度变化，学习到的投影与Transformer权重未增减。CSI-CLIP骨干为23,504,896参数，不含BatchNorm运行统计缓冲和对比投影头。

统计依据：[逐权重精确结果](parameter_counts.json)、[统计脚本](audit_tools/count_parameters.py)。LWM/LWM1.1/LWMa已实例化并strict加载权重，用`sum(p.numel() for p in model.parameters())`验证；WiFo/SWiT依据检查点参数键及对应源码统计，未将它们宣称为已strict加载的完整模型。

WiFo按保存的模型参数计数，包含注册的位置参数和checkpoint中额外的`decoder_pred_dual`头；该头未出现在当前审计版源码中，因此这里报告的是**检查点保存的参数容量**。某些注册参数在特定位置编码/任务分支中可能不参与计算；本表不是“此次前向实际获得梯度的参数量”。动态生成、未注册的sin/cos位置编码不计参数。SWiT各权重的backbone相同，但projector大小存在差别。LWLM论文的5.27M不能替代尚未取得的权重实测值。

## 1. 权重与来源

下载结果与逐文件大小见结构检查JSON；SHA-256、固定 revision、来源 URL 见 [manifest.json](manifest.json)，结构检查见 [weight_inspection.json](weight_inspection.json)。已下载文件做CPU安全读取；部分encoder已做输入形状前向检查，尚未进行性能复现。SWiT 含 NumPy 标量及 argparse.Namespace，安全读取仅白名单放行这些已知类型，未使用 weights_only=False。

| 模型 | 官方论文/代码/权重 | 本地位置及版本说明 |
|---|---|---|
| LWM 原版 | [论文 v1](https://arxiv.org/html/2411.08872v1)；[HF](https://huggingface.co/wi-lab/lwm) | `LWM/model_weights.pth`；原版，不用新版论文替换其配置；下载哈希与本地 lwm/checkpoints/model_weights.pth 一致 |
| LWM 1.1 | [官方模型卡与代码](https://huggingface.co/wi-lab/lwm-v1.1)；[官网](https://lwm-wireless.net) | `LWM1.1/models/model.pth`；键名含 `module.` 前缀，单卡载入需处理前缀 |
| LWMa | 本地 `lwm_adpl`；[训练日志摘录](LWMa/training_log_without_progress.txt) | `LWMa/best_model.pth`；从 `lwm_adpl/checkpoints/adpl_rms_n_sc128_true_grid/best_model.pth` 原样复制，哈希一致；其余 norm01/norm05/legacy 未混入 |
| WiFo | [论文](https://arxiv.org/abs/2412.08908)；[代码](https://github.com/PKU-PCNI/WiFo)；[权重](https://huggingface.co/liuboxun/WiFo) | `WiFo/wifo_{tiny,little,small,base,large}.pkl`，全部五种尺寸 |
| SWiT | [论文](https://arxiv.org/abs/2302.07000)；[期刊](https://doi.org/10.1109/TWC.2023.3348203)；[官方权重索引](https://github.com/ars205/wireless_ssl#models) | `SWiT/`；各场景分别预训练，不能当成一个联合预训练模型；逐项结果见 [download_status.json](SWiT/download_status.json) |
| CSI-MAE Base | [论文](https://arxiv.org/abs/2601.03789)；[代码](https://github.com/GREAT-ISAC/CSI-MAE)；[权重](https://huggingface.co/GREAT-Wireless-AI/CSI-MAE) | `CSI-MAE/csi-mae-base.pth`；发布的Sionna/3GPP预训练epoch-300 Base；不是论文另一个DeepMIMO实验权重；[revision与SHA256](CSI-MAE/download.json) |
| CSI-CLIP | [论文](https://arxiv.org/abs/2502.11965)；[代码](https://github.com/GREAT-ISAC/CSI-CLIP)；[权重](https://huggingface.co/GREAT-Wireless-AI/CSI-CLIP) | `CSI-CLIP/model.pth`；包含CSI/CIR双分支及投影头，当前只加载CSI骨干；[revision与SHA256](CSI-CLIP/download.json) |
| LWLM | [论文](https://arxiv.org/abs/2505.10134)；[代码](https://github.com/guangjinpan/LWLM) | **未获得公开权重**；官方树无权重、releases 为空，README 要求联系作者获取单 BS 测试模型。已存论文、源码、仓库树及发布列表；不能把下游定位权重等同于预训练 encoder |

## 2. 预训练数据与输入配置总表

| 模型 | 所有已披露预训练场景/来源 | 数据规模与划分 | 天线、子载波及其他物理配置 | 静态/动态与可见输入 |
|---|---|---|---|---|
| LWM 原版 | DeepMIMO：O1、Boston5G、ASU Campus、New York、Los Angeles、Chicago、Houston、Phoenix、Philadelphia、Miami、Dallas、San Francisco、Austin、Columbus、Seattle（15个） | 论文表 I：820k train + 200k val；每场景最终有效样本数未逐一披露 | BS 32 ULA、UE 1、32 SC；公开生成代码 Δf=30 kHz、带宽0.96 MHz、最多20路径；载频需依场景，O1/Boston标识为3.5 GHz；这些生成默认值不是逐样本 metadata | 静态 SF 复 CSI；一次单链路快照 |
| LWM 1.1 | DeepMIMO；官网140配置=20城市×3 BS + ASU20区 + Boston20区 + O1 20区×2 BS；完整清单见JSON | 官网约1.05M train +260k val；README称总约1.3M、20%验证。均为约数，不能算成精确1,310,000；每配置实际有效条数未公开 | 20种(N,K)，N=8…128、K=32…1024，见配置明细；UE1；城市BS1/2/3，O1 BS4/15；代码Δf=30 kHz，带宽随K变化。城市网格从2.5 m改为1 m | 静态、多阵列尺寸/频带配置；并非140个互相独立的地图 |
| LWMa true_grid | DeepMIMO，日志确认15场景，与原版名称集合对应 | **799,709 train / 228,488 val / 114,245 test**，总1,142,442；最终划分约70/20/10；不是论文原版的820k/200k | BS32 ULA、UE1、原始128 SC，Δf30 kHz，带宽3.84 MHz，最多20路径；O1 BS4，其余日志BS1；AD保留32delay bins | 静态；原始SF32×128，模型输入为截断AD32×32；true_grid修正O1行网格采样 |
| WiFo | QuaDRiGa/3GPP，D1–D16：UMi/UMa/RMa/Indoor及LoS/NLoS；完整16配置见配置明细 | 每配置9,000 train +1,000 val +2,000 test；合计144k train、16k val、32k同配置test；摘要160k包含train+val。D17–D19不属于预训练 | BS4/8/16/32天线UPA或单行阵列，UE1；K32/64/128，T16/24，Δt0.5/1 ms；fc1.5/2.5/4.9/5.9 GHz，Δf90/180/360 kHz；速度0–300 km/h，按配置不同 | **动态**多时刻CSI；有效输入[B,2,T,K,N]；样本数是序列数，不能直接等同静态快照数 |
| SWiT | KUL URA-NLOS、ULA-LOS、DIS-LOS实测；S-200/HB-200射线追踪铁路；论文另含WILD-v2 Env-1（Env-2不用于预训练） | KUL各原始池250k，论文一般取约10%；S69,212/HB81,200是数据集规模；WILD Env-1 28k/Env-2 5k；各公开权重实际子集名、训练epoch见权重检查JSON，不能把250k套到每个权重 | KUL64Rx×100SC、2.61GHz；S/HB64Rx×32SC、3.5GHz、20MHz，S1节点/HB8节点；WILD6节点、24Rx×234SC、5.21GHz | 网络输入单次CSI；S/HB数据源包含T=200动态realizations，不代表SWiT一次看200帧。各数据集独立预训练 |
| CSI-MAE Base | 已下载权重模型卡：Sionna/3GPP模拟信道；不能混用论文中DeepMIMO实验的场景清单 | 发布说明为epoch-300；权重对应的完整场景、样本数及划分尚未核实 | 发布输入为256×256复CSI，转为两通道；载频、阵列几何、频率间隔及维度的物理映射需对应生成配置确认 | 单次二维CSI输入，无显式时间轴；不能由张量形状反推整个预训练数据是否含运动条件 |
| CSI-CLIP | 发布权重模型卡标注DeepMIMO；完整预训练场景清单尚未核实 | 模型文件不含训练数据、优化器或划分；不从参数量反推样本数 | 发布输入为256×256复CSI，转为两通道；完整天线/频率物理配置尚未核实 | CSI及其频率维IFFT构成的CIR配对预训练；当前评测只输入单次CSI，不需额外观测模态 |
| LWLM | DeepMIMO O1，BS3/4/9/10 × 带宽10/20/50MHz，共12配置；Sionna属于跨域下游实验 | 每配置488,698 UE位置，总**5,864,376信道样本**，独立位置数不是586万；下游默认10k train/1k val/10k test位置。Sionna2k微调/1k测试，不能计入预训练 | BS32 ULA、128SC、UE1；O1_3p5；Sionna64m×64m、5BS、32天线128SC10MHz仅作跨域对照 | 静态SF快照，同位置跨BS/带宽配对；配对不是时间序列；未获得权重，实际检查点训练划分仍待确认 |

来源：上述各官方论文、模型卡及本目录源码快照。LWM 1.1 官网的完整表保存在 `model-training-cmTcfiRz.js`；README 的“训练场景”链接实际指向 LWM1.0 页面，不能直接取该链接的原版表作为1.1配置。

## 3. 预处理、结构与预训练目标

| 模型 | 预处理与 token | 结构、读出及模型大小 | 目标与配置注意点 |
|---|---|---|---|
| LWM | 删除LoS=-1无效链路；固定×1e6，非逐样本归一化；SF展平后实/虚分开，每16实数一token；128 patches+常数0.2 CLS，[B,129,16] | Linear16→64；可学习1D位置；12层、12头，每头64//12=5，QKV宽60；FF256；CLS/patch可分别读出；state_dict 603,712元素 | 15%成对实虚patch masking，80/10/10替换；patch重建而非CLS重建瓶颈；不能直接用标准64维12头MHA替换 |
| LWM1.1 | 固定×1e6；SF 4×4复数patch，实虚交错合并，32实数/token；支持512patch+CLS，按长度分桶；不足整patch补零 | Linear32→128；学习位置表513×128；12层8头、FF512；state_dict 2,470,304元素，约2.5M | MCM masking40%；AdamW、warmup+cosine；分桶20%验证；仍为1D token位置表，不要将“2D patch”写成“2D位置编码” |
| LWMa true_grid | 原始×1e6；天线FFT/频率IFFT→AD；保留前32delay bins，非最强32；截断后H/(2 RMS(H))；实虚分别4×4patch→[B,129,4,4] | Linear16→64；归一化2D sin/cos位置×0.5 + 归一化可学习实虚type×0.1，CLS不加这两项；12层12头(每头5)、FF256；595,584元素 | AD像素级15%mask后分patch，与原版patch mask不等价；局部源码快照不代表所有历史版本 |
| WiFo | 论文按对应数据集均值/方差预标准化；loader读已处理.mat再拆实虚；统计量、拟合集合未完整发布；Conv3D patch(4,4,4)，STF位置编码 | MAE encoder/decoder；无CLS。Tiny/Little/Small/Base encoder6层，宽64/128/256/512、8头；Large8层宽768、12头；decoder均4层、对应宽度。尺寸表见下 | random/time/frequency mask；forward固定20dB batch功率噪声，eval()不关闭；原生重建与受控encoder诊断需区分；Large的12头见官方勘误，当前审计factory没有Large分支 |
| SWiT | real/imag/abs三通道；各除配置realMax/imagMax/absMax；训练全局视图64×36、局部64×16，评估常用64×32；裁剪/resize、增益/符号/衰落/噪声增强；每子载波整阵列slice投影 | 默认1 Transformer block、1头、384维，LID汇聚token，在线/EMA目标网络+全局/局部projector；实际backbone元素数见权重表，文件还含两套网络和优化器，不能按文件字节估算encoder参数 | 无标签多视图自蒸馏/不变性训练；论文默认500epoch/B512，公开权重args可能不同；幅度通道为显式非线性特征；64天线卷积核不是直接兼容32天线 |
| CSI-MAE Base | 实/虚两通道；发布预训练均值[-5.5445e-10]*2、方差[5.7916e-10]*2标准化；16×16 patch；不放大输入 | encoder12层、768维、12头、MLP ratio4；all/CLS；最后层含最终LayerNorm；原固定16×16位置网格bicubic插值到目标网格，align_corners=False | 掩码重建预训练；评测采用官方下游确定性编码路径，不调用masking或decoder，因此不随机打乱token；本项目使用发布的预训练标准化统计 |
| CSI-CLIP | 每样本实/虚通道分别min-max，epsilon=1e-8；直接接受当前N×K，不resize到256×256 | CSI分支ResNet50；embedding=conv1，block_input=BN/ReLU/maxpool后；layer_01…16对应3+4+6+3个残差bottleneck；all展平完整空间特征图，无CLS | CSI–CIR对比学习；评测冻结CSI骨干，不使用CIR分支、对比投影头、最终全局池化或原下游头；各位置另训线性探针 |
| LWLM | 代码逐样本功率归一化：缩放后总功率=128（注释与公式不同，以公式为准）；实虚、幅相及AD视图；LST token；位置正弦编码；PICL用同位置跨BS/带宽正样本、配置嵌入 | **论文v1表I**：CNN核6/stride4，encoder4层/4头、embedding512/latent256，decoder2层；encoder5.27M，任务decoder0.07M。**当前train.py默认**：patch4×4/stride4，embedding256、4层4头；不是同一结构配置 | SF-MCM + DTI(SF→AD重建) + PICL(position-invariant contrastive learning)；96/96/64 latent分支。论文200epoch/B32/lr1e-4。未取得检查点，不以当前默认参数量替代论文或实际权重 |

WiFo权重的state_dict元素数（含固定位置张量等）为Tiny391,616、Little1,430,016、Small5,497,472、Base21,595,008、Large86,093,440；不能把这些值一律称为可训练encoder参数。论文Tiny约0.3M，与完整检查点约0.392M口径有别。

## 4. 场景配置明细

### 4.1 原版LWM与LWMa

15个场景名称已列于总表；LWMa日志中O1使用BS4，其余使用BS1。相同场景名不证明相同样本、BS与划分；本地标识与计数以[训练日志](LWMa/training_log_without_progress.txt)为准。

### 4.2 LWM1.1：140配置

完整场景、BS、网格与(N,K)见[官网140配置JSON](LWM1.1/website_140_configurations.json)，不在正文重复140行。覆盖20城市条目×3 BS、ASU20区、Boston20区、O1 20区×2 BS；San Francisco有两个条目。20种(N,K)：N8配K32/64/128/256/512/1024，N16配K32/64/128/256/512，N32配K32/64/128/256，N64配K32/64/128，N128配K32/64。

官网140项、源码场景列表93项和默认前80项不一致；没有与权重绑定的逐样本训练清单。发布代码使用DeepMIMOv3，不能据此宣称1.1使用v4预训练。

### 4.3 WiFo全部16种预训练配置

均为QuaDRiGa/3GPP、单天线UE；每行9k训练/1k验证/2k测试。UPA列为阵列形状而非子载波；速率单位km/h。D17–D19仅泛化测试，未列入预训练表。

| 配置 | fc GHz | K | Δf kHz | T | Δt ms | BS阵列 | 传播场景 | 速度 |
|---|---|---|---|---|---|---|---|---|
| D1 | 1.5 | 128 | 90 | 24 | 1 | 1×4 | UMi NLoS | 3–50 |
| D2 | 1.5 | 128 | 180 | 24 | 0.5 | 2×4 | RMa NLoS | 120–300 |
| D3 | 1.5 | 64 | 90 | 16 | 1 | 1×8 | Indoor LoS | 0–10 |
| D4 | 1.5 | 32 | 180 | 16 | 0.5 | 4×8 | UMa LoS | 30–100 |
| D5 | 2.5 | 64 | 180 | 24 | 0.5 | 2×2 | RMa NLoS | 120–300 |
| D6 | 2.5 | 128 | 90 | 24 | 1 | 2×4 | UMi LoS | 3–50 |
| D7 | 2.5 | 32 | 360 | 16 | 0.5 | 4×8 | UMa LoS | 30–100 |
| D8 | 2.5 | 64 | 90 | 16 | 1 | 4×4 | Indoor NLoS | 0–10 |
| D9 | 4.9 | 128 | 180 | 24 | 1 | 1×4 | UMi NLoS | 3–50 |
| D10 | 4.9 | 64 | 180 | 24 | 0.5 | 2×4 | RMa LoS | 120–300 |
| D11 | 4.9 | 64 | 90 | 16 | 0.5 | 4×4 | UMa NLoS | 30–100 |
| D12 | 4.9 | 32 | 180 | 16 | 1 | 4×8 | Indoor LoS | 0–10 |
| D13 | 5.9 | 64 | 90 | 24 | 0.5 | 2×8 | RMa LoS | 120–300 |
| D14 | 5.9 | 128 | 180 | 24 | 1 | 2×4 | UMi NLoS | 3–50 |
| D15 | 5.9 | 64 | 90 | 16 | 1 | 4×4 | Indoor LoS | 0–10 |
| D16 | 5.9 | 32 | 360 | 16 | 0.5 | 4×8 | UMa NLoS | 30–100 |

### 4.4 LWLM：12配置

O1的BS {3,4,9,10} × 带宽 {10,20,50}MHz；均为32ULA、128SC、488,698位置/配置、单快照。对应上文总量，不再重复排列12行。

### 4.5 SWiT场景与数据量的解释

| 场景 | 数据生成 | 原始池/论文规模 | 公开检查点覆盖 |
|---|---|---|---|
| KUL-URA-NLOS | 实测，64Rx×100SC | 250k原始池；论文通常约10%子集 | nlos系列；63k文件名与args可验证，精确有效训练数需原训练划分 |
| KUL-DIS-LOS | 实测分布式天线，64Rx×100SC | 250k原始池 | los_dis系列 |
| KUL-ULA-LOS | 实测ULA，64Rx×100SC | 250k原始池 | los_ula系列 |
| S-200 | 铁路射线追踪，1节点，T200 | 69,212数据集样本；有12k/28k命名子集 | s_200系列，区分有/无augmentation |
| HB-200 | 铁路射线追踪，8节点，T200 | 81,200数据集样本；28k命名子集 | hb_200系列 |
| WILD-v2 Env-1 | 室内实测，6节点、24Rx×234SC | 28k池；Env-2的5k不参与预训练；测试含Env-1 4k及Env-2 1k | 官方模型下载表未列WILD专用权重，不能声称已获得 |

模型名尾部01080/05400/10800等对应检查点/迭代命名，**不是样本数**。63k、28k等只能在args对应数据文件名可核实的情况下视作子集名，不能替代精确训练条数。

### 4.6 SWiT逐权重区别与迁移尺度

以下来自[检查点元数据](weight_inspection.json)的training_args与epoch，以及[上游模型列表](SWiT/README.md)。共同backbone为1层、384维、1头；本项目读取EMA target backbone，不读取预训练projector作为表征。表中epoch是保存字段，不能仅凭它断定0/1起始的实际完成轮数；28k/12k/63k是数据文件子集标识，不替代精确训练集计数。

| 权重（省略model_及.pth） | 数据/子集标识 | 增强命名 | 保存epoch / 配置epochs | batch/GPU | lr |
|---|---|---|---|---:|---:|
| hb_200_w_aug_28k_01 | HB-200 / HB_200_CSI_28k.npy | w_aug/aug | 5 / 20 | 512 | 0.00015 |
| hb_200_w_aug_28k_02 | HB-200 / HB_200_CSI_28k.npy | w_aug/aug | 20 / 20 | 512 | 0.00015 |
| los_dis_01080 | DIS_lab_LoS / kuluwen_DIS_lab_LoS_CSI_28k.npy | w_aug/aug | 21 / 100 | 512 | 0.00015 |
| los_dis_10800 | DIS_lab_LoS / kuluwen_DIS_lab_LoS_CSI_28k.npy | w_aug/aug | 100 / 100 | 256 | 0.00015 |
| los_ula_01000 | ULA_lab_LoS / kuluwen_ULA_lab_LoS_CSI_28k.npy | w_aug/aug | 11 / 100 | 256 | 0.00015 |
| los_ula_02100 | ULA_lab_LoS / kuluwen_ULA_lab_LoS_CSI_28k.npy | w_aug/aug | 21 / 100 | 256 | 0.00015 |
| los_ula_10800 | ULA_lab_LoS / kuluwen_ULA_lab_LoS_CSI_28k.npy | w_aug/aug | 100 / 100 | 256 | 0.00015 |
| nlos_63k | URA_lab_nLoS / kuluwen_URA_lab_nLoS_CSI_63k.npy | 需查训练配置，不能由文件名断定 | 137 / 140 | 256 | 0.00015 |
| s_200_w_aug_28k_03 | S-200 / S_200_CSI_28k.npy | w_aug/aug | 20 / 20 | 256 | 0.00015 |
| s_200_w_aug_R12k_01 | S-200 / S_200_CSI_12k.npy | w_aug/aug | 30 / 30 | 512 | 0.00015 |
| s_200_wo_aug_R12k_02 | S-200 / S_200_CSI_12k.npy | wo_aug（无增强命名） | 21 / 50 | 512 | 0.0003 |

- `los_dis`是KUL分布式阵列LoS，`los_ula`是KUL共址ULA LoS，`nlos_63k`是KUL URA NLoS；S/HB是另外的铁路射线追踪数据源。各权重独立，不是联合预训练的多个尺寸。
- HB的01/02保存epoch分别为5/20，其他列出的训练参数相同；ULA三个版本为11/21/100。DIS两份除保存epoch外，batch也不同（512/256），不能当成纯训练时长对照。
- S的12k有/无增强版本同时改变保存epoch、配置训练轮数及lr，不能把差异全归因于增强；28k版本也改变数据子集和batch。HB/S末尾01/02/03不是样本数。

| 权重组 | realMax / imagMax / absMax |
|---|---|
| HB-200 | 0.000265611 / 0.000265611 / 0.000272077 |
| DIS_lab_LoS | 2.015625 / 2.1484375 / 2.26824 |
| ULA_lab_LoS | 1.96484375 / 1.9453125 / 2.11407 |
| URA_lab_nLoS | 0.071470265481 / 0.071470265481 / 0.0804657278138 |
| S-200 | 0.00019218 / 0.00020084 / 0.00020361 |

适配器将实部/虚部/幅度分别除以上述检查点常数。KUL-LOS常数约2，而S/HB约2×10⁻⁴；相同物理幅度的信道会因此进入完全不同的数值范围。它们是数据标度常数，不应解释为可直接比较的物理接收功率。跨数据源迁移时需要核验单位/标度适配。

**余弦显示为1的解释。** 已有Rome、64×32/native、20dB表征结果中，`los_dis_10800`最后层all的平均余弦为 **0.9999997721649997**，表格舍入显示1；减训练均值后为 **0.0128852**，PR为 **38.4186**。这不是输出逐元素完全相同的证明。可用 `z_i=μ+δ_i` 理解：当共同向量远大于样本差异时，方向接近相同；微小差异仍可能携带任务信息。
输入尺度失配使数据相关项变弱、偏置/位置/特殊token等共同项占优，是与当前尺度常数及结果一致的**待验证解释**，不是已经隔离的因果结论。应在固定权重和样本上做幅度校准消融、查看样本方差及相对均值能量，再讨论表征坍缩；不能据此声称SWiT在原预训练域也坍缩。详细实验结果属于对应输出报告。

## 5. 权重与输入检查

已保存21个权重，共约3.27GiB：LWM/1.1/LWMa各1个、WiFo五尺寸、SWiT11个、CSI-MAE Base与CSI-CLIP各1个。逐文件大小、张量及训练args见[weight_inspection.json](weight_inspection.json)，下载状态与哈希见[manifest.json](manifest.json)。SWiT文件含online/target及优化器，不用文件大小代替模型参数量。SWiT三个独立链接未取得文件（另有一个共用失效链接的别名），详见[下载状态](SWiT/download_status.json)。

以下是当前评测网格，不代表所有理论可用尺寸。✓为已有encoder形状检查；—不直接支持。旧形状记录见[输入检查](../data_protocol_audit/input_shape_checks.json)，新适配器实测见[GPU网格检查](../outputs/model_smoke_cuda_0.json)。

| 模型/输入方式 | N32：K32/64/128 | N64：K32/64/128 | 约束 |
|---|---|---|---|
| LWM原版 | ✓ / — / — | — / — / — | 学习位置表长度限制，不扩充随机位置参数 |
| LWM1.1 | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | 4×4复patch，最大512patch |
| LWMa完整AD | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | 动态设置非学习的位置网格/长度；仅encoder，矩形不走旧decoder |
| LWMa原生截断 | 原训练为N32/K128→AD32×32 | 改N属于适配 | 固定保留前32delay bins；与完整AD分行 |
| WiFo静态重复T16 | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | 4³patch；关闭内部重复加噪的受控路径；N64为训练范围外适配 |
| SWiT | — / — / — | ✓ / ✓ / ✓ | 64天线卷积核固定；K变化使用原代码位置插值 |
| CSI-MAE Base | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | 两轴须整除16；适配位置网格，无mask；当前仅Base |
| CSI-CLIP CSI骨干 | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | 卷积直接处理目标尺寸，不进行信道resize；保留空间特征图 |
| LWLM | 未验证 | 未验证 | 尚无权重 |

WiFo完整checkpoint含当前源码未注册的decoder_pred_dual；新适配器仅提取encoder并strict加载。五尺寸全部通过N/K网格前向；Large实际MLP ratio=4，其余=2。采用官方SinCos_3D位置编码。SWiT已检查target backbone形状；不等同复现原论文结果。WiFo标准化缺少原训练统计，因此“原生”只能指已知处理流程，不能声称精确重现原统计。

CSI-MAE/CSI-CLIP所需encoder权重均已strict加载，与官方下游编码器的直接对照见[检查记录](../audit/new_model_validation.json)，六种网格的GPU对照见[缓存/网格检查](../audit/cache_gpu_validation.json)。CSI-MAE官方旧timm接口的`qk_scale=None`在对照时仅移除默认参数，不改变attention缩放。较小网格属于尺寸迁移，不代表复现作者256×256任务成绩。源码快照在`../source_audit/CSI-*`，发布方LICENSE、README及manifest保留在各权重目录。

## 6. 尚未解决的证据缺口

| 项目 | 已确认 | 仍缺失及处理 |
|---|---|---|
| LWM1.1训练覆盖 | 官网140配置、20种(N,K)已完整展开 | 源码示例与官网清单不同；没有权重绑定的每配置有效样本数和划分；据官网覆盖保守排除潜在训练场景 |
| WiFo标准化 | 论文描述按数据集预标准化；loader读取结果 | 没有完整统计量及其拟合划分；统一评测只能用训练/校准集拟合并单独记录适配偏差 |
| SWiT部分历史链接 | 见逐项下载状态；已下载文件可检查args和网络形状 | 404/受限文件不能伪装下载成功；不同权重投影头尺寸可不同，encoder参数与训练总参数分开 |
| LWLM | 代码和论文可查，官方无直接权重发布 | 需要作者提供**预训练encoder**及对应配置；单BS微调权重不足以替代；当前源码默认与论文结构存在差别 |
| CSI-MAE/CSI-CLIP训练覆盖 | 已确认发布权重、输入契约和所用骨干；模型卡分别标注Sionna/3GPP与DeepMIMO | 尚未核实与下载权重绑定的完整场景、物理配置及样本划分；不能仅凭仿真器名称断言与测试场景无重叠 |
| 公平性 | 仿真器、地图、物理配置和数据量均不同 | 保留已发布权重比较“整体迁移能力”；DeepMIMO/QuaDRiGa/实测分域报告，避免只测一个来源；架构因果比较需另做统一数据重训练，本次未重训练 |

来源版本与文件哈希一并保存；来源中没有公开的信息不补猜。原始公开源码仅作为审计/加载参考，未改写其行为。
