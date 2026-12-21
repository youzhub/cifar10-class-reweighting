# 面向类别不均衡的轻量级图像分类

在本实验的训练子集中，船有 4,500 张图，汽车只有 450 张。普通交叉熵给每张图相同的权重，因此样本多的类别在损失中出现得更频繁。实验想看的是，调高少数类的单样本权重后，它们是否更容易被识别，多数类又会付出多大代价。

## 怎么比较

从 CIFAR-10 官方训练集留出 5,000 张均衡验证图，再从剩余图像中抽取 18,391 张组成固定的 10∶1 不均衡训练集。三组共用同一个小型卷积神经网络、数据划分和随机梯度下降设置。每组从随机初始化训练 3 次，每次 30 轮。验证集用于选模型，最后在 10,000 张官方测试图上评价。

| 方法 | 同一张图在损失里乘什么权重 |
|---|---|
| 普通交叉熵 | 每类始终为 1 |
| 静态加权 | 从第 1 轮开始使用目标权重 |
| 渐进加权 | 前 10 轮为 1，第 11 至 20 轮逐步引入目标权重，之后保持 |

目标权重与该类训练样本数的平方根倒数成正比，再把全体训练样本的平均权重缩放到 1。按这个规则，一张汽车图的权重约是一张船图的 3.16 倍。静态和渐进两组采用同一套目标权重，可以单独比较加权时机。

## 实验结果

表中数值来自本地训练保存的预测记录，按 3 个种子计算均值 ± 样本标准差，单位为百分数。少数三类是猫、鸟和汽车，多数三类是船、鹿和飞机，均由训练样本数提前划定。

| 方法 | 宏平均 F1 | 少数三类召回率 | 多数三类召回率 | 准确率 |
|---|---:|---:|---:|---:|---:|
| 普通交叉熵 | 77.43 ± 0.22 | 57.21 ± 1.26 | 92.02 ± 0.16 | 78.20 ± 0.13 |
| 静态加权 | 79.92 ± 0.21 | 67.53 ± 1.30 | 89.19 ± 1.67 | 80.15 ± 0.28 |
| 渐进加权 | 79.74 ± 0.14 | 65.08 ± 1.26 | 90.40 ± 0.18 | 80.11 ± 0.08 |

相对普通训练，静态加权的宏平均 F1 提高 2.49 个百分点，少数类召回率提高 10.32 个百分点，多数类召回率下降 2.83 个百分点。渐进加权的三项变化依次为 +2.31、+7.87 和 −1.62 个百分点。与静态加权相比，渐进加权的多数类召回率高 1.21 个百分点，少数类召回率低 2.46 个百分点。差值按同一种子的原始结果计算，详见[配对差值](reports/problem_v2_experiment_v1/paired_differences.csv)。

可以对照[预测与误判图](reports/problem_v2_experiment_v1/figures/examples_and_first_errors_seed0.png)看两个例子。编号 3 的飞机只有静态组分对，编号 6 的汽车却被三组都判成卡车。整体判断仍以全部测试图的统计为准。

[结果与图表说明](reports/problem_v2_experiment_v1/实验结果说明.md) · [三种子汇总](reports/problem_v2_experiment_v1/summary.csv) · [逐次训练记录](reports/problem_v2_experiment_v1/training_evidence.csv)

本次只测试了一种类别频率分配。网络和优化器设置沿用一次看过官方测试集的早期实验，正式对照的方案在本次测试前已定好。

## 复核论文数据

在仓库根目录执行下面的命令。只需要 Python 3.11 标准库，核对过程离线运行。

```powershell
py -3.11 -m tools.verify_results
```

程序核对文件校验值，按验证集宏平均 F1 和交叉熵复查最佳轮次，再从测试预测计算各项指标。核对成功时会打印三组宏平均 F1。若文件被修改，提示会指出文件名。

| 论文内容 | 可核对的记录 |
|---|---|
| 表 5 的均值和标准差 | [逐次指标](reports/problem_v2_experiment_v1/per_run.csv)和[测试预测](reports/problem_v2_experiment_v1/predictions.csv)。每行对应一张测试图，编号从 0 开始，后九列为各方法与种子的预测类别 |
| 表 6 的方法差值 | [配对差值](reports/problem_v2_experiment_v1/paired_differences.csv)，同一种子内先作差，再求均值和样本标准差 |
| 表 7 的逐类召回率 | [类别统计](reports/problem_v2_experiment_v1/per_class_recall.csv)，包含训练数量与分组 |
| 图 1 和表 8 的训练记录 | [逐轮日志](reports/problem_v2_experiment_v1/history.csv)和[参数更新记录](reports/problem_v2_experiment_v1/training_evidence.csv)，每次 30 轮、2,160 次更新 |

[实验来源清单](reports/problem_v2_experiment_v1/provenance.json)中，`original_experiment` 保存论文实验的源码、数据划分、最佳权重和原始预测文件的 SHA-256。原始逐图记录含概率，公开表保留样本编号、真实类别和九个预测类别。`per_run.csv` 中的 `run_dir` 是原实验运行编号所在的相对路径，权重由本地训练生成。

发布版精简了早期探索入口，更新了单图推理、说明和核对工具。训练、选模和测试沿用论文实验的实现及正式配置。`release_sha256` 校验本版代码、配置、依赖和实验记录，文本文件按 LF 换行计算。两套校验值分别对应原实验和本次发布。

## 数据与运行

数据来自 [CIFAR-10 官方页面](https://www.cs.toronto.edu/~kriz/cifar.html)。可以下载[官方 Python 数据包](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz)，也可以用以下命令通过带完整性校验的镜像准备数据。实验环境为 Windows、Python 3.11、PyTorch 2.8.0 和 CUDA 12.8，使用 RTX 5060 Laptop GPU。

使用支持 CUDA 的 NVIDIA 显卡。在项目根目录用 PowerShell 创建环境并运行测试。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tools.check_environment
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

准备数据后，依次训练九个模型、统一评价并生成结果。已有官方压缩包时，可放在 `data/cifar-10-python.tar.gz`，准备脚本会先核对 MD5。

```powershell
.\.venv\Scripts\python.exe -m tools.prepare_data
.\.venv\Scripts\python.exe -m src.problem_v2.prepare_problem --config configs/problem_v2.json --output-dir outputs/problem_v2/design_v2
.\.venv\Scripts\python.exe -m tools.run_problem_v2 --suite-dir outputs/problem_v2/my_suite --stage all
.\.venv\Scripts\python.exe -m tools.analyze_problem_v2 --suite-dir outputs/problem_v2/my_suite --report-dir reports/my_results
```

`configs/problem_v2.json` 只用于创建训练子集，`configs/experiment_problem_v2.json` 控制正式训练。数据准备结束时的 `prepared_not_trained` 只表示这一步完成了划分。整组实验的进度记录在 `outputs/problem_v2/my_suite/suite_manifest.json`。已有相同划分时可跳过 `prepare_problem`。再次独立运行时请更换实验目录和结果目录，分析命令的 `--suite-dir` 须与训练命令一致。

### 单图预测

训练结束后，下面的示例选用种子 0 的静态加权模型。将待预测图片放在仓库根目录，命名为 `sample.png`。

```powershell
$run = Get-ChildItem -Directory outputs/problem_v2/my_suite/runs -Filter 'static_reweight_seed0_*' | Where-Object { Test-Path (Join-Path $_.FullName 'best.pt') } | Select-Object -First 1
.\.venv\Scripts\python.exe -m src.predict --checkpoint (Join-Path $run.FullName 'best.pt') --image sample.png --top-k 3
```

## 代码来源与实现

- 数据读取、反向传播和保存模型的接口用法参考 [PyTorch 官方分类教程](https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)。卷积网络用 PyTorch 基础层搭建，三组均从随机权重开始训练。参数更新调用 [PyTorch 2.8 的 SGD](https://docs.pytorch.org/docs/2.8/generated/torch.optim.SGD.html)，学习率按余弦退火调整。
- [数据准备脚本](tools/prepare_data.py)使用 [PaddlePaddle 的 CIFAR 数据模块](https://github.com/PaddlePaddle/Paddle/blob/develop/python/paddle/dataset/cifar.py)列出的[下载镜像](https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz)。脚本核对压缩包的 MD5，随后由 torchvision 读取数据。类别划分和抽样见[训练子集构造](src/problem_v2/prepare_problem.py)。
- 渐进方案借鉴 [Cao 等人关于延迟加权的研究](https://proceedings.neurips.cc/paper_files/paper/2019/hash/621461af90cadfdaf0e8d4cc25129f91-Abstract.html)。本实验使用交叉熵，先按训练样本数的平方根倒数计算目标权重，再按样本平均权重为 1 的条件归一化。第 11 至 20 轮，插值系数从 0.1 增至 1。第 15 轮的系数为 0.5，此时每类权重恰好是 1 和目标权重的平均值。

[加权损失](src/problem_v2/design.py)先调用 `cross_entropy(..., reduction="none")` 取得逐张图的损失，再乘以对应类别的权重，最后除以批量中的图像数。这个分母与 [PyTorch 内置加权平均](https://docs.pytorch.org/docs/2.8/generated/torch.nn.CrossEntropyLoss.html)采用的批内样本权重之和有区别。三组实验都使用同一段计算，便于单独比较权重和引入时机。

## 代码与实验记录

| 想看哪一步 | 文件 |
|---|---|
| 小网络如何从图像得到十类分数 | [模型](src/model.py) |
| 如何计算类别权重和逐样本加权平均 | [加权规则](src/problem_v2/design.py) |
| 何时反向传播、更新参数和保存验证最佳权重 | [训练循环](src/problem_v2/train.py) |
| 评价如何使用已选好的模型 | [测试入口](src/problem_v2/evaluate.py) |
| 正式实验的轮数、划分和其他参数 | [实验配置](configs/experiment_problem_v2.json) |

检查加权规则和数据划分可运行 `.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_problem_v2.py`。

