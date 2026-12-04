# 无线基础模型表征与下游评测

本项目在统一无线信道上评估预训练模型的表征几何性质和物理信息可读性。评测包含两个独立入口：`representation_analysis.py`计算表征指标，`downstream.py`训练冻结特征上的探针。通过输入配置、特征提取位置、后处理和标注样本预算的对照，分析模型的静态迁移能力。

支持LWM、LWM1.1、LWMa、WiFo、SWiT、CSI-MAE Base与CSI-CLIP（CSI编码器）。模型来源、权重、预训练数据与配置见[模型资料表](model_source/无线FM预训练权重与配置总表.md)。网络实现集中在`models/backbones/`，不依赖外部lwm_cr/lwm_adpl源码目录。不同模型的预训练数据和目标并未统一，评测差异不能唯一归因于架构。

## 环境与数据准备

Python依赖见[requirements.txt](requirements.txt)。PyTorch模型推理和Sionna RT建议使用独立环境；Sionna环境需要支持其光线追踪后端。运行前需准备模型资料表对应的权重及原始场景资源。

- `model_source/`：模型权重及来源资料。
- 场景资源目录：原始场景或外部生成的信道；扫描入口用`--scenario-root`指定路径。当前默认是项目外的`/home/zhizhen/scenarios/`，不是`FM_rate/scenarios/`。
- `data/`：数据描述、划分和样本索引；离线数据入口也支持分片文件。

Shell入口默认使用项目`.venv/bin/python`，可通过`FM_PYTHON`指定解释器；`--sionna-python`指定Sionna解释器。`run_downstream.sh --gpu 1`在启动Python前选择可见GPU（默认继承CUDA_VISIBLE_DEVICES，否则GPU0），进程内使用`cuda:0`；Python入口通过`--device`选择设备。代码中场景根路径的默认值对应开发环境，迁移后应显式指定。

### 跨服务器资源路径

项目代码、默认输出和配置文件相对项目目录定位；外部资源通过环境变量设置，命令行参数优先。无需逐一修改Python文件。

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `FM_BASE_ROOT` | `/home/zhizhen` | 外部资源基础目录；另一台服务器设为`/data5/renzhizhen` |
| `FM_SCENARIO_ROOT` | `$FM_BASE_ROOT/scenarios` | 场景资源；可由`--scenario-root`覆盖 |
| `FM_MODEL_ROOT` | 项目下`model_source` | 预训练权重目录；单次`--checkpoint`可指定具体文件 |
| `FM_PYTHON` | 项目下`.venv/bin/python` | 两个shell入口使用的主环境解释器 |
| `FM_SIONNA_PYTHON` | 项目下`.venv-sionna/bin/python` | Sionna工作进程解释器；可由`--sionna-python`覆盖 |

```bash
export FM_BASE_ROOT=/data5/renzhizhen
# 如果新服务器未在项目下建立对应环境，则指定已安装环境的实际解释器：
# export FM_PYTHON=/path/to/main_env/bin/python
# export FM_SIONNA_PYTHON=/path/to/sionna_env/bin/python
./run_downstream.sh --datasets rome --plan-only
```

离线manifest中以`/home/zhizhen`开头的分片路径，在显式设置`FM_BASE_ROOT`后读取时映射到新基础目录；保持其相对目录结构即可，不改写旧manifest和划分。设置环境变量不会安装环境或传输权重、场景，也不保证旧运行目录跨服务器自动匹配。来源快照和历史审计记录中的原始绝对路径保留为出处信息，不是运行入口。

## 快速使用

从项目根目录运行。扫描模式在内存准备数据，不要求提前生成全部天线/子载波配置。

```bash
# 查看downstream扫描配置，不生成数据或训练
./run_downstream.sh --plan-only

# 指定场景及训练预算
./run_downstream.sh --datasets rome --train-budgets 128,512,2048 \
  --scenario-root /path/to/scenarios --output-dir outputs/probes

# 表征分析
./run.sh --datasets rome --noise-snr-db none \
  --scenario-root /path/to/scenarios --output-dir outputs/representations
```

已有离线manifest时，可直接指定模型、配置和特征位置：

```bash
python downstream.py --dataset-manifest /path/to/manifest.json \
  --model lwma --n-ant 32 --n-sc 128 --preprocess native \
  --stages layers --layers all --input-types all,cls \
  --tasks beam,los,delay --head-type linear --train-budgets 128,512 \
  --probe-feature-transform raw --data-seed 42 --init-seed 42 \
  --device cuda:0 --output-dir outputs/probes

python representation_analysis.py --dataset-manifest /path/to/manifest.json \
  --model lwma --n-ant 32 --n-sc 128 --stages layers --layers last \
  --input-types all,cls --analysis-split test --analysis-samples 2000 \
  --exact-analysis-samples --device cuda:0 --output-dir outputs/representations
```

单次入口支持`--config`读取JSON默认参数，命令行参数优先；扫描入口有独立参数集。完整选项分别见`python downstream.py --help`、`python downstream.py --scan-memory --help`和表征入口的对应帮助。

## 数据与对齐约定

| 来源 | 读取或生成方式 |
|---|---|
| DeepMIMO | 读取原始场景路径，兼容v3/v4格式，合成频域信道 |
| Sionna | 独立进程追踪路径，通过内存管道传入评测进程 |
| QuaDRiGa | MATLAB生成静态信道与标签，Python导入HDF5分片 |

扫描支持`rome,cairo,munich,indoor,quadrigaumi,quadrigauma`；UMi/UMa也可简写`umi,uma`。默认仍为原三个城市。每个扫描进程内，每场景只准备一次路径或母信道，供该进程的所有模型配置共享，用完释放；两进程各自准备，不共享RAM对象。`--sample-num`控制DeepMIMO/Sionna母样本数；QuaDRiGa直接使用已存文件的全部drop，不重新采样或要求凑满30k。`generate_data.py`仍支持显式离线生成/导入。

| 新场景选项 | 资源位置（相对`FM_SCENARIO_ROOT`） | 准备与划分 |
|---|---|---|
| `indoor` | `sionna/office_corridor/` | 资源缺失时自动生成独立办公室XML/网格；3.5 GHz、静止UE、64×128母信道；按可通行区域面积采样，最多5次路径交互。5m空间块按60/20/20分配，跨分区0.25m缓冲；有效路径在内存保留 |
| `quadrigaumi` | `quadriga/UMi/` | 整个目录混合LoS/NLoS；读取64×128母信道一次到RAM，按独立drop分组60/20/20；也支持`UMi/N64_K128/`形式 |
| `quadrigauma` | `quadriga/UMa/` | 与UMi相同，独立构成一个评测场景 |

室内按空间块划分，不是整房间留出；候选位置满足预算不等于有效射线样本必然满足，生成结束后会检查实际训练/验证/测试池。已有QuaDRiGa每环境15000条对应9000/3000/3000分组；再固定各2000条验证/测试。仅保存记录与划分，不复制CSI到项目data目录。已有QuaDRiGa仍只支持原三个任务。

Sionna使用`PathSolver(deterministic=True)`，仅固定seed不足以保证默认求解器重复生成相同结果。导出前按每个接收点的时延、方向和增益对路径作确定性排序，并移除无效零填充；不对数值量化或放宽指纹校验。确定性模式与排序版本计入数据标识，旧非确定性Munich记录保留为独立数据版本，不能与新版本作逐样本合并。路径及CSI仍只保存在内存。

母信道采用3.5GHz载频、世界y轴半波长ULA、单接收天线、64个发射阵元、128个子载波及30kHz子载波间隔。较小配置从中央取阵元/频点，保持相位中心；子载波数量变化同时改变带宽。物理CSI不带FFT缩放，模型特定缩放由适配器完成。

`--noise-snr-db none`默认关闭观测噪声；数值参数开启复高斯噪声，功率按每条母信道平均功率与指定SNR确定。样本ID和数据种子固定噪声，不同配置的重叠位置共享同一噪声。它是信道观测误差的简化模型，不是完整导频估计流程。

DeepMIMO及室外Sionna按20m×20m空间块以约60%/20%/20%分配训练、验证、测试，并移除距其他分区样本不足5m的点。实际数量取决于场景分布与缓冲过滤，不保证严格比例。QuaDRiGa按独立drop分组。验证用于选取最佳epoch，测试不参与拟合或选模。

模型输入适配要点：

- LWM仅支持32×32；LWM/LWM1.1适配器包含原DeepMIMO尺度变换。
- LWMa将信道转换到角度–时延域，native保留前32个delay bins，aligned默认保留全部，并作RMS归一化。
  LWMa默认扫描统一采用native：所有输入配置在角度–时延域保留前32个delay bins；已有aligned结果保留。下游`--lwma-preprocess native|aligned|both`可显式选择，默认native；单次入口用`--preprocess native`。
- WiFo的输入统计量由完整训练池估计；静态评测重复同一观测快照，关闭网络原forward的额外加噪。这不代表原生动态预测能力评测。
- SWiT要求64天线；native中央裁剪至32子载波，aligned保留输入子载波并插值位置编码。下游默认计划只在32SC使用native，在64/128SC使用aligned。
- CSI-MAE Base：16×16 patch，六种物理网格均不裁剪或放大；原16×16位置网格用bicubic插值到目标patch网格（align_corners=False）。采用无mask、无token打乱的确定性下游编码器，输入使用权重公开的预训练均值/方差。
- CSI-CLIP：只读取CSI分支的ResNet50骨干，不输入额外模态，不使用CIR分支或对比投影头。实/虚两通道按样本分别min-max归一化（epsilon=1e-8），保留实际N×K，不resize到256×256。

## 特征位置与读出

| 阶段参数 | 特征内容 |
|---|---|
| `raw` | 观测CSI的实部、虚部完整展平 |
| `preprocessed` | 模型预处理后的输入，嵌入投影之前 |
| `embedding` | 嵌入投影输出，尚未加入位置和特殊token |
| `block_input` | 首个Transformer块的输入 |
| `layers` | `--layers all`、`last`或`1,3,6`指定的层输出 |

`--input-types`选择读出：`all`包含特殊token；`channel_all`仅包含信道token；`cls`用于LWM系列；`summary`用于SWiT汇聚token；`mean_pool`为池化读出。无对应token的组合跳过。WiFo和CSI-MAE最后层输出包含末端LayerNorm。CSI-MAE也支持CLS读出。CSI-CLIP的embedding为conv1输出，block_input为BN/ReLU/maxpool后；layer_01至layer_16对应ResNet50的3+4+6+3个残差bottleneck，all展平完整空间特征图，不做全局池化。

## 下游探针

模型参数冻结，每个任务独立训练探针。`--head-type linear`为含bias的`Linear(D,C)`；`mlp`为两层隐藏层的GELU网络，隐藏宽度和dropout可配置。固定输入阶段和读出后，线性探针参数量为`(D+1)C`。

| 任务 | 标签与指标 |
|---|---|
| `beam` | 从无噪声信道计算最优波束；交叉熵训练，报告top1/top3、归一化增益和增益损失；`--n-beams`默认64 |
| `los` | 路径LoS标签；交叉熵训练，报告accuracy、balanced accuracy、AUROC和类别数量；输出维度2 |
| `delay` | 路径功率加权RMS时延扩展；标准化标签上的MSE训练，报告ns单位MAE/RMSE、R²及负预测比例；输出维度1 |
| `dominant_direction` | 最强功率路径沿世界y轴ULA的出发方向余弦；输出1，报告`mae_u/rmse_u`、R²和越界预测比例 |
| `angular_spread` | 路径功率加权的y轴方向余弦标准差；输出1，报告`mae_u/rmse_u`、R²和负预测比例 |
| `dominant_delay` | 最强功率路径的时延（不是最早到达时延）；输出1，报告`mae_ns/rmse_ns`、R²和负预测比例 |

新增任务通过`--tasks dominant_direction,angular_spread,dominant_delay`选择，也可与原有任务组合；默认仍为`beam,los,delay`，避免自动扩大扫描。三个回归探针沿用训练子集标签均值/标准差和MSE，验证选epoch，输出还原为物理单位，不裁剪预测。

设路径功率为 $P_l=|\alpha_l|^2$、归一化功率 $p_l=P_l/\sum_jP_j$，沿阵列轴的方向余弦 $u_l=\mathbf d_l^T(0,1,0)$，最强路径索引 $l^*=\arg\max_lP_l$。三个标签分别为 $u_{l^*}$、$\sqrt{\sum_lp_l(u_l-\sum_jp_ju_j)^2}$ 和 $10^9\tau_{l^*}$（ns）。方向标签是AoD在ULA轴上的投影；角扩展单位是方向余弦而非度。零功率填充不参与计算；功率精确并列时依次选较小方向余弦、较早时延，避免依赖路径存储顺序。路径功率近似并列时主导标签仍可能跳变。

标签从源路径计算，所有N/K视图共享，不能以有限带宽CSI的FFT峰值代替。内存路径和已有离线路径分片均支持，不需重新生成信道；CSI-only数据需在索引中提供同名标签（`dominant_delay`单位ns）。当前QuaDRiGa导出只有CSI和旧标签，无法直接运行新任务，应补导路径标签；旧三个任务不受影响。绝对主导时延依赖源数据时间参考，跨数据源使用前需确认未各自减去首径时延。


### LoS分类指标

标签1表示存在直达路径（LoS），0表示无直达路径（NLoS）。`class_counts=[n_NLoS,n_LoS]`记录当前评测分区的真实标签数量，不是预测类别数量；用于检查类别不平衡。预测类别取两个输出logit的argmax。

以LoS为正类，TP/FN是正确/错误识别的LoS数量，TN/FP是正确/错误识别的NLoS数量：

$$
\mathrm{accuracy}=\frac{TP+TN}{TP+TN+FP+FN},\qquad
\mathrm{balanced\ accuracy}=\frac12\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right).
$$

Accuracy按样本计权，balanced accuracy对两个类别的召回率等权平均。即使LoS占90%，全部预测LoS也只得到balanced accuracy=0.5，而accuracy=0.9。上述二分类公式要求评测分区包含两类；单类分区不能作为完整LoS/NLoS识别能力的证据。

AUROC衡量所有判别阈值下的排序区分能力：ROC曲线横轴为FPR=FP/(FP+TN)，纵轴为TPR=TP/(TP+FN)，AUROC是曲线下面积。代码以 `logit_LoS−logit_NLoS` 为连续分数，等价于按LoS softmax概率排序，不使用argmax后的硬标签。它也可解释为随机LoS样本分数高于随机NLoS样本的概率（并列计半）。1表示完全正确排序，0.5表示随机排序水平，低于0.5表示排序方向偏反；它不衡量概率校准，也不保证某个固定阈值的分类正确率。单类评测分区AUROC无定义，记录为null。训练子集只有一类时停止并报错。

### 时延扩展探针的物理含义

`delay`预测的是**RMS时延扩展**，不是首径到达时间、平均传播时延或距离。设路径复增益为 $\alpha_l$、时延为 $\tau_l$，路径功率 $p_l=|\alpha_l|^2$，则

$$
\bar\tau=\frac{\sum_l p_l\tau_l}{\sum_l p_l},\qquad
\tau_{\mathrm{RMS}}=\sqrt{\frac{\sum_l p_l(\tau_l-\bar\tau)^2}{\sum_l p_l}}.
$$

它描述多径能量在时间轴上的分散程度。所有路径同时平移相同时延不会改变它；单径为0，两条等功率路径相差100ns时为50ns。较大的时延扩展通常意味着更强的时间弥散、更快的频率选择性变化；相干带宽与之有反向关系，但具体比例取决于功率时延谱和相关性阈值，不使用固定等式换算。

标签由源数据保留的路径功率和时延计算（`sources/channel.py`），以ns作为回归单位，而非对有限带宽CSI做IFFT得到。这项探针检验冻结表征能否读出多径时间结构的一个统计量；不能将成功读出等同于恢复完整功率时延谱，也不能忽略输入带宽对可辨识性的限制。

训练时用当前训练子集的标签均值 $\mu_y$ 和标准差 $s_y$ 构造 $\tilde y=(y-\mu_y)/s_y$，最小化 $\frac1N\sum_i(f(z_i)-\tilde y_i)^2$；预测后还原为 $\hat y=s_y f(z)+\mu_y$。验证/测试不参与统计量拟合。报告

$$
\mathrm{MAE}=\frac1M\sum_i|\hat y_i-y_i|,\quad
\mathrm{RMSE}=\sqrt{\frac1M\sum_i(\hat y_i-y_i)^2},\quad
R^2=1-\frac{\sum_i(\hat y_i-y_i)^2}{\sum_i(y_i-\bar y_{\mathrm{test}})^2}.
$$

MAE/RMSE以ns计，越小越好；test的 $R^2<0$ 表示平方误差超过用test标签均值作常数预测的参考误差。线性输出不作非负裁剪，因此另报告负预测比例；真实RMS时延扩展不为负。

`--probe-feature-transform`控制探针前的后处理，均保持输入维度D：

| 方式 | 操作 |
|---|---|
| `raw` | 不变换特征 |
| `centered` | 减去逐维训练均值 |
| `standardized` | 减均值、除逐维训练标准差；近零标准差置1 |
| `pca_remove` | 中心化后去掉前k个主成分方向的投影 |
| `random_remove` | 中心化后去掉k个随机正交方向的投影 |

所有探针统计量只由当前训练子集估计，验证/测试复用。`--pca-components`指定单次干预的k，操作为`(z−μ)−UUᵀ(z−μ)`；使用流式随机化截断PCA，避免构造D×D协方差矩阵，秩不足时记录跳过原因。随机子空间用于区分主导方向的作用与一般维度删除的作用。

`--train-samples N`指定训练数量，`--train-budgets 128,512,2048`遍历多个预算；0或预算列表中的`all`使用完整训练池。各预算取同一随机排列的前缀，构成嵌套子集，每个探针从头训练。验证/测试不随预算改变。LoS训练子集只有一类时明确报错。

`--data-seed`控制数据生成、划分、噪声和训练子集；`--init-seed`控制探针初始化与训练随机性。WiFo输入归一化仍使用完整训练池，因此预算实验衡量固定无标签数据条件下的探针标注样本效率。带bias线性探针的中心化不改变理论表达能力；性能差异须结合正则化和收敛情况解释。

### 扫描接口

`downstream.py --scan-memory`遍历场景、模型、兼容输入配置、阶段和预算。`--datasets`、`--models`选择范围；`--eval-samples`控制每场景固定验证及测试子集大小。`--scan-round`是扫描策略参数：

| 值 | 扫描范围 |
|---|---|
| `all_layers` | 各输入阶段及所有层的原始特征探针 |
| `last_post` | 最后层的后处理探针；`--last-transforms`指定方式，`--pca-ranks`指定干预维数列表 |
| `both` | 合并上述范围，共享当前阶段特征，不重复原始特征组合 |

`--task-profile uniform`（默认）在所有选定场景使用`--tasks`；`extension`按场景选择任务：Rome/Cairo/Munich仅新增三项，indoor六项，QuaDRiGa UMi/UMa原三项，此时`--tasks`不覆盖该映射。

`--job-shard INDEX/COUNT`把模型配置按启发式代价贪心均分，INDEX从0开始。各分片须使用相同模型、尺寸、网格、排除项和分片总数，才能保证不重不漏；每个配置的全部层、预算和后处理留在同一分片。代价根据模型/特征尺寸估计，不是实际耗时保证；每个分片在每个场景采用同一组模型配置。

```bash
# 分别在两个终端启动，物理GPU 2和3分别负责不同配置分片
export FM_BASE_ROOT=/data5/renzhizhen
./run_extension.sh --gpu 2 --job-shard 0/2
./run_extension.sh --gpu 3 --job-shard 1/2
# 先查看分片计划（不加载数据、不训练）
./run_extension.sh --gpu 2 --job-shard 0/2 --plan-only
```

`run_extension.sh`封装上述extension任务映射、LWMa native、四个训练预算和`scan-round both`，每进程默认128 GiB特征缓存、64 GiB主机可用内存预留，结果写入`outputs/downstream_extension_DL4/`。其余规则与`run_downstream.sh`一致：全层raw，仅末层额外后处理，固定data/init seed=42，无观测噪声。缓存上限不是总RAM上限；这组默认值面向约500 GiB主机上的两个进程，可通过命令行覆盖。GPU容量不足时降低`--batch-size`或`--head-batch-size`。

两个GPU分片共用同一个结果根目录，不按GPU再复制一套目录：`runs/<dataset_id>/<model>/<preprocess_N_K>/<run_id>/`保存各配置结果，`scans/`保存各进程的计划与状态，`splits/`保存固定验证/测试划分，根目录CSV汇总两个分片。可另建`logs/gpu2.log`和`logs/gpu3.log`保存控制台输出。数据生成指纹和小型划分记录仍在`data/memory_records/`；该目录不保存完整在线信道。外部场景和QuaDRiGa原始HDF5仍在`FM_SCENARIO_ROOT`，不随结果后缀改名。

使用tmux时，在两个会话内分别设置环境变量，并前台执行`./run_extension.sh --gpu 2 --job-shard 0/2`与`./run_extension.sh --gpu 3 --job-shard 1/2`，无需nohup或后台符号。`--output-dir`可以覆盖默认输出目录；已有旧目录不会自动搬迁。


扫描使用线性探针；自定义单层、读出或MLP实验使用单次入口。训练后恢复验证最优头并立即测试。`--mode eval --load-downstream-head`支持保存头的独立评测，要求单一阶段、读出、任务和预算，并校验配置身份。

`--wifo-sizes`选择WiFo尺寸；`--grids`选择物理信道网格；`--swit-checkpoints`接受逗号分隔的文件名或绝对路径。默认WiFo为tiny/little/small/base，SWiT为los_ula_10800。`--exclude-jobs model:size:NxK`从计划排除指定项，`--plan-only`打印最终计划。CSI-MAE与CSI-CLIP目前均为原始输入网格的适配实验，不代表复现256×256原生数据条件。

```bash
# 一个进程顺序运行全部场景
./run_downstream.sh --gpu 0 --max-cache-gb 56
# 两个进程分别处理城市，CPU内存是共享资源
./run_downstream.sh --datasets rome --gpu 0 --max-cache-gb 32
./run_downstream.sh --datasets cairo --gpu 1 --max-cache-gb 32
# 将一个大配置单独安排，其余配置可先并行处理
./run_downstream.sh --datasets rome --exclude-jobs wifo:base:64x128
./run_downstream.sh --datasets rome --models wifo --wifo-sizes base \
  --grids 64x128 --max-cache-gb 56
# 重建总表，不生成数据或训练
./run_downstream.sh --aggregate-only
```

### 特征缓存与逐层推进

`--feature-strategy auto`自动选择：全部所需层能放下时一次前向缓存；否则若单层能放下，缓存当前层、完成探针后分批推进下一层并覆盖缓存；单层也放不下则优先缓存验证/测试及部分训练样本，仅对未命中样本重算。可显式选择`all`、`layerwise`、`partial`或保留逐特征位置提取的`legacy`路径。

探针顺序训练，不并行复制层缓存。传播状态保持FP32及原token顺序，探针后处理不会写回原状态。形状变化若需要两份大数组而超出上限，会释放上一阶段后重新生成该阶段；Transformer同形状层可原位推进。all与CLS共享同一份完整token缓存。

若最大训练预算放不下，先在一个组内完成可容纳的嵌套小预算，再处理大预算；验证/测试特征在组内共享。不同任务与后处理共享同预算的统计量，同一PCA干预在任务间复用；不同k仍独立求解，不用截取高阶PCA替换原算法。

`--max-cache-gb`单位为GiB，是每进程所有特征缓存的合计上限，不含模型、探针、信道和PCA临时空间；`--host-reserve-gb`默认8 GiB，在大数组分配前检查主机可用内存，无法保留时明确报错。默认32 GiB适合双进程的起始设置；单进程可设56 GiB。实际峰值受其他进程影响，不能把缓存上限当作总内存保证。

### 续跑与并发

扫描默认复用**完整配置**的完成结果，匹配包含场景对应的manifest、数据与划分指纹、权重哈希、输入配置和探针设置。Rome记录不能匹配Cairo。只有`status=complete`且所需结果文件齐全才可跨版本跳过；未完成配置不进行跨版本逐探针迁移。

缓存上限、设备及执行策略不作为科学条件差异。代码哈希仍保留；跨哈希复用仅允许`audit/resume_compatibility.json`明确验证的版本，之后改代码不会自动沿用兼容授权。`--no-compatible-resume`关闭跨版本匹配。实际选用的旧/新run路径写入各扫描的status CSV，保留原结果目录。

不同扫描使用独立记录文件，同场景同配置通过锁避免重复执行；总表写入串行化，并优先保留科学设置相同的完整结果，避免中断旧目录与新目录重复计数。更换场景不复用其统计量或探针。数据仍按场景在内存生成一次，CSI和特征不自动落盘。

## 表征分析

表征分析不训练探针。`--analysis-split`选择分区，`--analysis-samples`控制数量，`--analysis-seed`控制抽样和配对；中心化统计量来自训练分区。`--exact-analysis-samples`要求样本数精确满足，资源或样本不足时报错。

| 指标 | 定义 |
|---|---|
| 余弦 | 固定种子随机排列后的相邻非自身样本对，报告均值和分位数；不是全部两两配对 |
| MCC | 最大单维平均余弦贡献：`max_j mean_pairs[x_j*y_j/(‖x‖‖y‖)]`；保留符号，不是分类MCC |
| TwoNN | 最近邻与次近邻距离比估计的局部内在维度，记录重复/并列距离的过滤情况 |
| PR | 中心化谱参与率`(Σλ)²/Σλ²`，描述方差分布的有效维度 |

余弦和MCC分别报告原始、减训练均值后的结果。TwoNN与PR对平移不变，只记录一份。高余弦或低维度不能单独证明物理信息丢失，需结合下游任务解释。

`representation_analysis.py --scan-memory`支持与downstream相同的场景及兼容模型配置集合，使用固定test子集，所有模型共享样本。`run.sh`是该入口的便利脚本，`run_downstream.sh`调用探针入口。

## 存储、内存与复现

`--output-dir`指定结果根目录，参数和数据身份参与结果标识。扫描自动续跑，单次downstream入口用`--resume`跳过已完成结果。不同实验设置生成不同运行目录。

```text
<output-dir>/
├── scans/                              # downstream扫描配置、任务状态
├── splits/                             # downstream扫描样本ID
├── runs.csv、probe_metrics.csv         # 探针汇总
├── runs/<数据集>/<模型权重>/<输入配置>/<种子与哈希>/
│   ├── config.json、features.json、status.json、run.log
│   └── probes/<阶段_读出>/<任务>/n<预算>/<探针类型>/<策略>/<后处理>/
│       ├── metrics.json、history.csv
│       └── best.pt                     # 仅显式要求保存时
├── representation_metrics.csv          # 表征指标汇总
└── representations/<分析标识>/
    └── config.json、metrics.csv、run.log及分析图
```

文件按所运行的入口生成；不适用的干预写入`skipped.json`。`--save-downstream-head`保存最优探针、统计量及子空间基，默认仅在内存保留，测试后释放。资源和耗时记录在日志中。

`--feature-cache ram --max-cache-gb`控制特征缓存，超限时分批重算；`none`强制重算；单次入口显式指定`disk --cache-dir`才写磁盘缓存。扫描缓存训练预算所需样本与验证/测试的并集，按上文策略决定缓存层数。缓存预算不包含模型、探针、信道及PCA工作空间，不能视作总内存上限。表征分析按特征块计算，`--save-analysis-details`可保存贡献谱等诊断数组；不保存完整样本对或距离矩阵。

## QuaDRiGa导入

在配置好QuaDRiGa的MATLAB环境调用`matlab/generate_quadriga.m`，随后传输数据并导入：

```matlab
generate_quadriga('/path/to/export',5000,128,42)
% 第五参数true：分别导出N32/64 × K32/64/128六种配置
generate_quadriga('/path/to/export_all',5000,128,42,true)
```

```bash
python generate_data.py --source quadriga --scenario UMi \
  --import-path /path/to/export/UMi
```

默认只保存64×128母CSI，读取时截取较小配置；分配置导出时应分别导入对应目录。各配置来自同一物理drop，样本ID与标签一致。复数float32母CSI的存储量为`样本数×64×128×8`字节；保存六份配置为仅母配置的2.625倍，不含元数据开销。时延扩展标签来自完整路径，而非有限带宽IFFT估计。

## 代码结构与检查

一级目录的职责如下。“本地”表示不随Git仓库提交，克隆后按需要准备或由运行生成；混合目录中只有部分文件被忽略，具体以`.gitignore`为准。

| 一级目录 | 职责 | Git收录范围 |
|---|---|---|
| `models/` | 各模型的骨干实现、权重加载、输入预处理及分层特征读出适配 | 保留源码及来源信息 |
| `sources/` | DeepMIMO、Sionna、QuaDRiGa数据源接口，以及路径到信道的合成、噪声和物理量计算 | 保留 |
| `configs/` | 可供配置入口读取的参数配置文件 | 保留 |
| `matlab/` | 在MATLAB中生成QuaDRiGa母信道、标签及HDF5分片的脚本 | 保留 |
| `tests/` | 数据契约、模型对照、缓存、探针、种子和续跑等实现检查；部分检查需要权重或GPU | 保留 |
| `model_source/` | 预训练模型资料、原始源码参考、下载来源、许可证、权重和参数统计 | 保留资料及所需源码；权重、论文副本和部分未采用模型源码仅本地保存 |
| `source_audit/` | 用于核对官方实现的源码快照，包括官方编码器对照测试依赖 | 保留所需快照；论文副本及未采用的LWLM/WiFo-2 Python快照仅本地保存 |
| `audit/` | 实现验证记录、续跑版本兼容信息及本地检查产物；其中兼容记录会被续跑逻辑读取 | 保留验证与兼容记录；旧文档压缩备份及续跑清点结果仅本地保存 |
| `data/` | 数据manifest、索引、固定划分和内存生成指纹；显式离线模式也可保存信道分片 | 当前数据子目录仅本地保存；在线扫描不在这里缓存完整信道 |
| `outputs/` | 实验配置、探针与表征指标、扫描状态、汇总报告，以及按参数选择保存的探针或诊断产物 | 本地 |
| `data_protocol_audit/` | 原始数据场景、格式和物理配置的调研记录 | 本地；不参与评测运行 |
| `demystifying_audit/` | Demystifying相关论文与参考实现的调研副本 | 本地；不参与评测运行 |
| `.venv/` | 主评测入口默认使用的Python环境 | 本地 |
| `.venv-sionna/` | Sionna光线追踪入口默认使用的独立Python环境 | 本地 |
| `__pycache__/` | Python自动生成的字节码缓存 | 本地，可重新生成 |
| `.git/` | Git版本管理元数据，不属于项目数据或运行依赖 | 由Git管理，不作为普通目录提交 |

原始场景资源位于`--scenario-root`指定的项目外目录（本机为`/home/zhizhen/scenarios/`），存放DeepMIMO场景、Sionna几何资源和外部生成的QuaDRiGa信道。仓库不包含这些资源。

根目录主要文件及入口：

| 文件 | 职责 |
|---|---|
| `README.md`、`requirements.txt`、`.gitignore` | 项目说明、Python依赖及Git排除规则 |
| `run.sh`、`run_downstream.sh`、`run_extension.sh` | 表征扫描、通用下游扫描、按场景分配新旧任务的扩展扫描入口，设置解释器、GPU及默认参数 |
| `generate_data.py` | 显式离线数据生成和导入入口 |
| `data.py`、`memory_data.py` | 数据读取、空间划分、内存母信道与子配置视图 |
| `features.py`、`layer_cache.py` | 特征提取、统计、全层/逐层/部分缓存 |
| `scan_plan.py`、`dataset_catalog.py`、`resume.py` | 下游配置选择与代价分片、场景与任务映射、完整配置续跑及并发锁 |
| `downstream.py` | 探针实验入口、扫描调度与汇总 |
| `probes.py`、`tasks.py` | 探针后处理、训练、标签和任务指标 |
| `representation_analysis.py` | 表征分析入口、扫描与汇总 |
| `utils.py` | 配置解析、随机种子、文件哈希及结果文件读写等公共工具 |

运行测试：`python -m unittest discover -s tests`。测试用于验证实现行为，不替代完整实验结果或所有外部环境的兼容性验证。实验结论应放在对应输出目录的报告中，而非本使用说明。

## TODO：受控读出与机制分析

- [ ] 固定干净数据训练的探针，测试全局相位、幅度和SNR扰动；保持特征统计/PCA固定、使用干净物理标签及同一测试样本。先减少模型、层、输入配置及预算组合，不缩减固定测试集；选中条件重训并保存探针后复用，默认扫描仍不保存头。
- [ ] 参数化多径配对实验：分别改变方向、方向扩展、主导时延、时延扩展和功率分配，分离目标变化与干扰变化。
- [ ] channel tokens→CLS：补充排除CLS的token读出、标准化与固定维度对照；先逐层遮挡CLS读取channel tokens的注意力通路，再对候选层做物理因素受控的激活替换。干预期间固定最终探针。
- [ ] 引入LogME作为任务相关基线，研究物理因素响应相对于干扰响应的可分辨性指标；在留出场景/模型家族上验证，区分物理可读性和优化难度。
