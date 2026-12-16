# OFold

OFold 是一个预训练的全原子生物分子结构预测模型，面向蛋白质、核酸、小分子及其复合物。

- **技术报告**：[OFold 技术报告（PDF）](report/OFold-Technical-Report.pdf)
- **权重**：[OFold-Medium](https://huggingface.co/oteam/ofold-medium)、[OFold-High](https://huggingface.co/oteam/ofold-high)
- **代码**：[OTeam-AI4S/OFold](https://github.com/OTeam-AI4S/OFold)
- **问题反馈**：[GitHub Issues](https://github.com/OTeam-AI4S/OFold/issues)
- **基准结果**：[基准结果汇总表](report/results/)

![OFold 性能总览](report/figures/overview.png)

_OFold 在 FoldBench、OpenBench 与 2021 年后蛋白–大环基准上的性能总览。完整评测见[技术报告](report/OFold-Technical-Report.pdf)。_

## 核心结果

以下为共享评测目标上的碰撞惩罚成功率（%）；Oracle 为 25 个样本中的最佳候选。最佳基线为各指标下最强的外部预测模型。

| 基准             | 目标数       | 指标   | OFold-High |            最佳基线 | 领先 |
| ---------------- | ------------ | ------ | ---------: | ------------------: | ---: |
| FoldBench v1.0   | 1,203 个界面 | Top-1  |       70.4 |       64.0（Mol-1） | +6.4 |
|                  |              | Oracle |       82.5 | 74.6（AlphaFold 3） | +7.8 |
| OpenBench v1.0.0 | 1,723 个界面 | Top-1  |       57.4 |       49.6（Mol-1） | +7.8 |
|                  |              | Oracle |       72.9 |  63.2（OpenDDE v2） | +9.7 |
| 蛋白–大环        | 663 个复合物 | Top-1  |       33.0 |  30.3（OpenDDE v2） | +2.7 |
|                  |              | Oracle |       46.3 |  40.0（OpenDDE v2） | +6.3 |

### FoldBench v1.0

OFold-High 在全部四类相互作用中的 Top-1 与 Oracle 准确率均排名第一。OFold-Medium 的总体 Oracle 达到 76.1%，同样高于所有外部基线。

| 任务        |     n | OFold-High Top-1 | OFold-High Oracle | 最佳基线 Top-1 |     最佳基线 Oracle |
| ----------- | ----: | ---------------: | ----------------: | -------------: | ------------------: |
| Prot–Prot   |   266 |             74.4 |              81.6 |  71.8（Mol-1） |       78.2（Mol-1） |
| Prot–DNA    |   326 |             74.5 |              85.3 |  64.4（Mol-1） | 79.8（AlphaFold 3） |
| Prot–RNA    |    66 |             48.5 |              81.8 |  40.9（Mol-1） |       62.1（Mol-1） |
| Prot–Ligand |   545 |             68.6 |              81.3 |  62.8（Mol-1） | 72.3（AlphaFold 3） |
| 总体        | 1,203 |             70.4 |              82.5 |  64.0（Mol-1） | 74.6（AlphaFold 3） |

![FoldBench 评测](report/figures/foldbench.png)

_FoldBench 上的跨模态结构预测准确率（$n = 1{,}203$ 个共享界面）。深色与浅色柱分别表示 Top-1 与 Oracle 成功率。_

### OpenBench v1.0.0

在无约束预测模型中，OFold-High 在全部四类相互作用中取得最高 Oracle 成功率。加入界面约束后，总体性能提升至 75.3% Oracle 与 60.2% Top-1。

![OpenBench 评测](report/figures/openbench.png)

_OpenBench 上的跨模态结构预测准确率（$n = 1{,}723$ 个共享界面）。深色与浅色柱分别表示 Top-1 与 Oracle 成功率。_

### 蛋白–大环（Protein–Macrocycle）

在 663 个共享的 2021 年后复合物上，OFold-High 在九种预测模型中 Oracle（46.3%）与 Top-1（33.0%）准确率均排名第一；非肽类大环的 Oracle 成功率为 55.6%，环肽为 23.4%。

![蛋白–大环评测](report/figures/macrocycle.png)

_蛋白–大环复合物的结构预测性能（$n = 663$ 个共享复合物），按化学类别与主环大小分层展示。_

新兴治疗模态与混合专家路由的更多结果见[技术报告](report/OFold-Technical-Report.pdf)，底层汇总数据见[基准结果](report/results/)。

## 安装

从 PyPI 安装 OFold：

```shell
pip install ofold
```

也可以从最新源码安装：

```shell
git clone https://github.com/OTeam-AI4S/OFold && cd OFold
pip install -e .
```

OFold 需要 Python 3.12 或更高版本。

结构准备会从本地 CCD artifact 读取化学组分定义。
构建或获取 artifact 的方法见 [CCD 指南](ofold/reference/ccd/README.md)，然后进行配置：

```shell
export OFOLD_CCD_ARTIFACT="$PWD/ccd/components.safetensors"
```

## 快速开始

从 Hugging Face 下载本地模型仓库，例如 [oteam/ofold-medium](https://huggingface.co/oteam/ofold-medium)，然后运行：

```shell
export OFOLD_CCD_ARTIFACT="$PWD/ccd/components.safetensors"
ofold pred -i input.cif -m ./ofold-medium -o ./output
```

预测结构写入 `output/structures/`，`output/predictions.jsonl` 列出保存的候选，`output/inference-failures.jsonl` 记录失败信息。

## 模型

OFold 将原子与 token embedding、受 MSA 条件约束的循环 Pairformer trunk、模板 embedding、坐标扩散与置信度 head 结合起来。
OFold-Medium 与 OFold-High 使用相同的模型结构与参数量，在 trunk 与扩散模型中使用共享专家和路由专家。

![OFold 架构](report/figures/architecture.png)

_OFold 架构：多模态特征化、包含共享与路由专家的 OFormer trunk，以及带 Early Diffusion Recycling（EDR）的噪声感知循环扩散。_

| 变体                      | Pairformer Blocks | Single Size | Pair Size | Routed Experts | Active Experts | Trunk Passes | Sampling Steps |
| ------------------------- | ----------------- | ----------- | --------- | -------------- | -------------- | ------------ | -------------- |
| OFold-Medium / OFold-High | 32                | 384         | 512       | 64             | 7              | 10           | 200            |

每个 routed layer 还使用一个共享专家。

- **OFold-Medium**：[oteam/ofold-medium](https://huggingface.co/oteam/ofold-medium)
- **OFold-High**：[oteam/ofold-high](https://huggingface.co/oteam/ofold-high)

## 使用 OFold 预测

直接预测命令接收一个或多个结构以及本地 OFold 模型仓库：

```shell
ofold pred -i INPUT -m MODEL -o OUTPUT [options]
```

`INPUT` 可以是结构文件、目录、glob 或 JSON/JSONL manifest。
`MODEL` 是本地模型仓库目录，包含 `model.json`、`processor.json` 和 safetensors 权重。
`OUTPUT` 默认为 `./output`。

### 选项

| 选项                     | 说明                                                                                         |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| `-i, --input INPUT`      | 结构文件、目录、glob 或 JSON/JSONL manifest                                                  |
| `-o, --output OUTPUT`    | 输出目录（默认：`./output`）                                                                 |
| `-m, --model MODEL`      | 本地 OFold 模型仓库目录                                                                      |
| `-s, --seeds SEED ...`   | 互不相同的非负随机种子，用空格或逗号分隔（默认：`1016`）                                     |
| `-d, --dtype DTYPE`      | 推理 dtype：`float32`/`fp32`、`float16`/`fp16`、`bfloat16`/`bf16` 或 `float64`/`fp64`        |
| `--device DEVICE`        | 计算设备，如 `cuda`、`cuda:0` 或 `cpu`（默认：有 CUDA 时使用 CUDA，否则使用 CPU）            |
| `--backend BACKEND`      | 算子后端请求：`auto`、`eager`、`sdpa`、`oops`、`cueq`、`apex` 或 `deepspeed`（默认：`auto`） |
| `--assembly ID`          | mmCIF 和 PDB 输入的生物组装 id                                                               |
| `--msa-index FILE`       | 索引式 MSA 映射 JSON 文件                                                                    |
| `--msa-root DIR`         | 索引式 MSA 条目的根目录                                                                      |
| `--num-samples N`        | 每个种子生成的坐标样本数                                                                     |
| `--num-recycles N`       | trunk 轮数，包含首次轮次                                                                     |
| `--num-sampling-steps N` | 扩散步数                                                                                     |
| `--sample-chunk-size N`  | 同时去噪的最大坐标样本数                                                                     |
| `--num-loop-passes N`    | 高噪声 token-refiner 轮数                                                                    |
| `--churn-rate FLOAT`     | 每次调用的额外噪声比例                                                                       |
| `--step-scale FLOAT`     | 每次调用的求解器步长倍数                                                                     |
| `--allow-incomplete`     | 记录单个 case 或种子的失败并继续处理其他输入                                                 |

### 输入格式

结构输入支持原生 OFold artifact（`.safetensors`）、mmCIF（`.cif`、`.mmcif`）与 PDB（`.pdb`）。
两种文本格式均支持 gzip 压缩（`.cif.gz`、`.mmcif.gz`、`.pdb.gz`）。
目录或 glob 优先选择匹配的原生 artifact；没有时选择匹配的 mmCIF 与 PDB 文件。

批量预测可使用 JSON 数组或 JSON-lines manifest 混合不同输入，并为每个 case 提供 MSA 或模板证据。
路径相对于 manifest 所在目录。
每条记录都必须包含 `structure`；可选的唯一 `name` 用于在输出和 manifest 中标识该 case。
JSON-lines 文件也可以包含普通结构路径、空行以及以 `#` 开头的注释。

```jsonl
{"name": "1abc", "structure": "structures/1abc.cif.gz", "msa": {"path": "msa/1abc_A.a3m", "entity_id": "A"}}
{"structure": "structures/input.pdb", "templates": "templates/input.safetensors"}
```

预测、推理、训练与评测共用同一 manifest 格式。
训练与评测可用 `target` 提供独立监督，`target` 可以是路径，也可以是包含 `path` 和可选 `instance_ids` 的对象。

### 输出

```text
output/
├── predictions.jsonl
├── inference-failures.jsonl
└── structures/
    └── 000000/
        ├── 1016-0.cif
        └── 1016-1.cif
```

每个候选结构以 mmCIF 格式写入 `structures/<case-index>/<seed>-<sample>.cif`。
`predictions.jsonl` 每个保存的候选占一行：

```json
{
  "case_id": "1abc",
  "seed": "1016",
  "sample": "0",
  "prediction_path": "structures/000000/1016-0.cif",
  "ranking_score": 0.82
}
```

没有可比分数时省略 `ranking_score`。
`inference-failures.jsonl` 列出失败的 case 或种子，包含 `case_id`、`error` 以及可选的 `seed` 和 `sample`。
未指定 `--allow-incomplete` 时，输入或执行错误会直接终止命令。

### 置信度

通过 Python API，每个预测结果包含可用的置信度：

- `mean_plddt`：平均预测局部距离差异测试分数，范围为 `0–100`。
- `gpde`：以埃为单位的 gPDE，越低越好。
- `ptm` 与 `iptm`：interface-aware 与全局预测 TM-score。
- `has_clash`：预测的原子冲突指标，越低越好。
- `ranking_score`：`0.8 * ipTM + 0.2 * pTM - 100 * has_clash`，越高越好；单链时 ipTM 项为零。

这些数值是科学预测结果，而非校准后的概率。
分数值与候选选择见[结果指南](ofold/results/README.md)。

### MSA 与模板证据

在 pipeline 调用中通过 `msa=` 传入准备好的蛋白质或 RNA 比对，通过 `templates=` 传入对齐的蛋白质模板。
在 manifest 和 Runner split 中，`msa` 可以是原生 MSA collection、单个匹配实体的 A3M 或对齐 FASTA 路径，或包含 `path` 与 `entity_id` 的对象。
可选的 `templates` 字段指向原生模板 artifact。
显式 MSA 优先于索引式证据。

索引式 MSA 目录可在 `ofold pred` 中通过 `--msa-index` 与 `--msa-root` 传入，也可以在 Runner split 上配置 `msa_index` 与 `msa_root`。
索引将每个实例的查询序列映射到 MSA 根目录下包含 `pairing.a3m` 与 `non_pairing.a3m` 的目录。
输入格式与准备方法见 [MSA 指南](ofold/msa/README.md)与[模板指南](ofold/templates/README.md)。

## Python API

使用 `pipeline` 入口加载本地模型仓库并直接预测结构：

```python
from ofold import pipeline
from ofold.io import read_structure

structure, report = read_structure("input.cif")
folder = pipeline(model="./ofold-medium")
result = folder(structure, seed=1016)
prediction = result.predictions[0]

print(prediction.structure.coordinates.shape)
print(prediction.scores["ranking_score"].value)
```

`result` 按采样顺序给出预测结构及其可用置信度。
可通过 `msa=`、`templates=`、`num_samples=`、`num_recycles=`、`num_sampling_steps=` 与 `seed=` 控制调用。
使用 `pipeline(model=..., device=..., dtype=..., backend=...)` 选择设备、精度与算子后端。

## 命令

`ofold` 用统一的入口提供预测、训练、评测与批量推理：

| 命令              | 作用                                                 |
| ----------------- | ---------------------------------------------------- |
| `ofold pred`      | 使用本地模型仓库从结构或 manifest 预测结构           |
| `ofold infer`     | 通过 RunnerConfig 执行配置化批量推理                 |
| `ofold train`     | 通过 RunnerConfig 训练                               |
| `ofold eval`      | 通过 RunnerConfig 评测验证/测试 split 或已保存的预测 |
| `ofold --version` | 输出版本号                                           |

`ofold evaluate` 是 `ofold eval` 的别名，`python -m ofold` 调用同一个 CLI。
所有选项可通过 `ofold <command> --help` 查看。

Runner 命令通过 `-c/--config` 接收 YAML 配置，并支持点号形式的 CLI 覆盖项：

```shell
ofold train -c train.yaml --steps 1000 --optim.lr 1e-4
ofold eval -c train.yaml --checkpoint ./work_dir/latest.pt --eval.metrics lddt,tm_score,rmsd --eval.output ./eval.json
ofold infer --infer.pipeline ./ofold-medium --data.infer cases.json --infer.output ./predictions
ofold eval --eval.predictions ./predictions --data.val cases.json --eval.metrics lddt,tm_score,rmsd,dockq
```

`ofold infer` 写出与 `ofold pred` 相同的 `structures/`、`predictions.jsonl` 和 `inference-failures.jsonl` 布局。
它支持显式 manifest、MSA 与模板证据、分布式分片，以及为不同推理 split 分别输出。
多卡数据并行训练、分布式评测或推理分片可在 `torchrun` 下启动命令。

## 训练

OFold 使用坐标去噪、几何与 distogram 目标进行全原子结构预测训练。

### 训练数据

训练使用 PDB 生物分子结构，以及来自 MGnify、BindingDB 和 AlphaFold DB 的蒸馏结构。

### 训练流程

OFold-Medium 与 OFold-High 使用 512 token 的 crop，以及每个结构 64 个扩散样本。
训练使用 Muon 与 AdamW，学习率在前 1,000 步 warmup 至 0.001 后保持恒定。
训练使用模态感知的专家路由、模型参数的指数移动平均，以及 `gamma1=0.01`、`gamma2=0.05` 的 ERMA domain weighting。

内置目标函数使用全原子结构以及对齐的 MSA 和可选模板证据进行训练。
训练、评测与推理共用同一套 `Runner` 实现；配置、manifest、加权训练视图、checkpoint、评测指标与模型导出见 [runner 指南](ofold/runners/README.md)。

## 文档

- [模型](ofold/model)
- [Pipelines](ofold/pipelines)
- [Runners](ofold/runners)
- [I/O](ofold/io)
- [化学](ofold/chemistry)
- [MSA](ofold/msa)
- [模板](ofold/templates)
- [指标](ofold/metrics)
- [结果](ofold/results)
- [模块](ofold/modules)
- [CCD reference artifact](ofold/reference/ccd/README.md)
- [示例](examples/README.md)

## 引用

> [!NOTE]
> 本仓库提供的内容是 OFold 项目的一部分。
> 如果 OFold 对你的研究有帮助，请按如下方式引用 OFold。

```bibtex
@software{chen2026ofold,
  author = {Valhalla Technology},
  title  = {OFold Technical Report},
  year   = {2026},
  url    = {https://github.com/OTeam-AI4S/OFold},
}
```

## 许可证

我们相信开放是研究的基础。

OFold 在 [GNU Affero 通用公共许可证](license.md)下授权。

对于额外条款和澄清，请参阅我们的[许可协议常见问题解答](license-faq.md)。

请加入我们，共同建立一个开放的研究社区。

`SPDX-License-Identifier: AGPL-3.0-or-later`
