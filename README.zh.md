<h1 align="center">OFold</h1>

<p align="center">
  OFold 是一个预训练的全原子生物分子结构预测模型，面向蛋白质、核酸、小分子及其复合物。
</p>

<p align="center">
  <a href="report/OFold-Technical-Report.pdf">📄 技术报告</a> ·
  <a href="https://huggingface.co/valhalla-technology/ofold-medium">🤗 OFold-Medium</a> ·
  <a href="https://huggingface.co/valhalla-technology/ofold-high">🤗 OFold-High</a> ·
  <a href="https://huggingface.co/valhalla-technology/ofold-high-constraint">🤗 OFold-High-Constraint</a> ·
  <a href="report/results/">📊 基准结果</a> ·
  <a href="https://github.com/valhalla-technology/OFold">💻 GitHub</a>
</p>

<div align="center">

[![PyPI](https://img.shields.io/pypi/v/oteam-ofold?label=PyPI)](https://pypi.org/project/oteam-ofold/)
[![License](https://img.shields.io/badge/License-MIT-blue)](license.md)
[![Issues](https://img.shields.io/github/issues/valhalla-technology/OFold)](https://github.com/valhalla-technology/OFold/issues)
[![Slack](https://img.shields.io/badge/Slack-Join-4A154B?logo=slack)](https://app.slack.com/t/valhalla-b996198/join/bMW6BdF2L6t)
[![WeChat Official Account](https://img.shields.io/badge/WeChat_Official_Account-Follow-brightgreen?logo=wechat)](assets/images/wechat-official-account.jpg)
[![WeChat Group](https://img.shields.io/badge/WeChat_Group-Join-brightgreen?logo=wechat)](assets/images/wechat-group.jpg)

</div>

<p align="center">
  <img src="assets/images/ofold-hero.webp" alt="OFold — 全模态生物分子结构预测" width="880">
</p>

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

_FoldBench 上的跨模态结构预测准确率（n = 1,203 个共享界面）。深色与浅色柱分别表示 Top-1 与 Oracle 成功率。_

### OpenBench v1.0.0

在无约束预测模型中，OFold-High 在全部四类相互作用中取得最高 Oracle 成功率。加入界面约束后，总体性能提升至 75.3% Oracle 与 60.2% Top-1。

![OpenBench 评测](report/figures/openbench.png)

_OpenBench 上的跨模态结构预测准确率（n = 1,723 个共享界面）。深色与浅色柱分别表示 Top-1 与 Oracle 成功率。_

### 蛋白–大环（Protein–Macrocycle）

在 663 个共享的 2021 年后复合物上，OFold-High 在九种预测模型中 Oracle（46.3%）与 Top-1（33.0%）准确率均排名第一；非肽类大环的 Oracle 成功率为 55.6%，环肽为 23.4%。

![蛋白–大环评测](report/figures/macrocycle.png)

_蛋白–大环复合物的结构预测性能（n = 663 个共享复合物），按化学类别与主环大小分层展示。_

新兴治疗模态与混合专家路由的更多结果见[技术报告](report/OFold-Technical-Report.pdf)，底层汇总数据见[基准结果](report/results/)。

## 安装

从 PyPI 安装 OFold：

```shell
pip install oteam-ofold
```

也可以从最新源码安装：

```shell
git clone https://github.com/valhalla-technology/OFold && cd OFold
pip install -e .
```

OFold 需要 Python 3.12 或更高版本。

结构准备会从本地 CCD artifact 读取化学组分定义。
OFold 会自动查找 `./ccd/components.safetensors` 或 `~/.cache/ofold/ccd/components.safetensors`；如果都不存在，首次读取时会自动下载 wwPDB CCD 并在 `~/.cache/ofold/ccd` 构建缓存 artifact。
也可以通过 `OFOLD_CCD_ARTIFACT` 指定预构建的 artifact，或按 [CCD 指南](ofold/reference/ccd/README.md) 手动构建。
设置 `OFOLD_CCD_AUTO_BUILD=0` 可关闭自动下载与构建。

## 快速开始

下载模型、检查环境并开始预测：

```shell
ofold download --model medium
ofold doctor
ofold pred -i examples/protein.json -m medium -o ./output
```

`medium` / `high` / `high-constraint` 分别是 [valhalla-technology/ofold-medium](https://huggingface.co/valhalla-technology/ofold-medium) / [valhalla-technology/ofold-high](https://huggingface.co/valhalla-technology/ofold-high) / [valhalla-technology/ofold-high-constraint](https://huggingface.co/valhalla-technology/ofold-high-constraint) 的别名，也支持完整仓库 id 或本地目录。
Hugging Face 仓库会缓存到 `~/.cache/ofold/models`（可用 `OFOLD_CACHE_DIR` 覆盖）；本地路径直接使用，不访问网络。
`ofold download` 还支持 `--ccd`、`--databases`、`--all`；`ofold doctor` 检查 PyTorch/CUDA、加速算子、模型权重、CCD、HMMER/Kalign、搜索数据库与 MSA 服务连通性。
蛋白、RNA、DNA、小分子、复合物、修饰和约束输入示例见 [examples/README.md](examples/README.md)。

预测结构写入 `output/structures/`，`output/predictions.jsonl` 列出保存的候选，`output/inference-failures.jsonl` 记录失败信息。
中断后的任务默认从 `output/progress/` 中已校验的 per-case 状态自动续跑；使用 `--no-resume` 可强制从头重算。
`ofold pred` 退出码为 `0`（全部成功）、`1`（全部失败/运行错误）、`2`（输入或配置错误）、`3`（`--allow-incomplete` 下部分成功；可用 `--partial-success-exit-zero` 保持返回 0）。

## 模型

OFold 将原子与 token embedding、受 MSA 条件约束的循环 Pairformer trunk、模板 embedding、坐标扩散与置信度 head 结合起来。
OFold-Medium 与 OFold-High 使用相同的模型结构与参数量，在 trunk 与扩散模型中使用共享专家和路由专家。

![OFold 架构](report/figures/architecture.png)

_OFold 架构：多模态特征化、包含共享与路由专家的 OFormer trunk，以及带 Early Diffusion Recycling（EDR）的噪声感知循环扩散。_

| 变体                      | Pairformer Blocks | Single Size | Pair Size | Routed Experts | Active Experts | Trunk Passes | Sampling Steps |
| ------------------------- | ----------------- | ----------- | --------- | -------------- | -------------- | ------------ | -------------- |
| OFold-Medium / OFold-High | 32                | 384         | 512       | 64             | 7              | 10           | 200            |

每个 routed layer 还使用一个共享专家。

- **OFold-Medium**：[valhalla-technology/ofold-medium](https://huggingface.co/valhalla-technology/ofold-medium)
- **OFold-High**：[valhalla-technology/ofold-high](https://huggingface.co/valhalla-technology/ofold-high)
- **OFold-High-Constraint**：[valhalla-technology/ofold-high-constraint](https://huggingface.co/valhalla-technology/ofold-high-constraint)（开启主干 `SITE` / `CONTACT` 交互约束条件化，`interactions.enabled: true`）

## 使用 OFold 预测

直接预测命令接收一个或多个结构以及 OFold 模型仓库：

```shell
ofold pred -i INPUT -m MODEL -o OUTPUT [options]
```

`INPUT` 可以是结构文件、蛋白 FASTA、目录、glob 或 JSON/JSONL manifest；同时接受 Protenix、Mol-1、OpenDDE、AlphaFold 3 JSON 与 Boltz YAML 输入。
`MODEL` 可以是 `medium`/`high`/`high-constraint` 别名、Hugging Face 仓库 id，或本地模型仓库目录（包含 `model.json`、`processor.json` 和 safetensors 权重）。
`OUTPUT` 默认为 `./output`。

### 选项

| 选项                                                 | 说明                                                                                           |
| ---------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `-i, --input INPUT`                                  | 结构文件、蛋白 FASTA、目录、glob 或 JSON/JSONL manifest                                        |
| `-o, --output OUTPUT`                                | 输出目录（默认：`./output`）                                                                   |
| `-m, --model MODEL`                                  | 模型别名（`medium`/`high`/`high-constraint`）、本地模型仓库目录或 Hugging Face Hub 模型仓库 id |
| `-s, --seeds SEED ...`                               | 互不相同的非负随机种子，用空格或逗号分隔（默认：`1016`）                                       |
| `-d, --dtype DTYPE`                                  | 推理 dtype：`float32`/`fp32`、`float16`/`fp16`、`bfloat16`/`bf16` 或 `float64`/`fp64`          |
| `--device DEVICE`                                    | 计算设备，如 `cuda`、`cuda:0` 或 `cpu`（默认：有 CUDA 时使用 CUDA，否则使用 CPU）              |
| `--backend BACKEND`                                  | 算子后端请求：`auto`、`eager`、`sdpa`、`oops`、`cueq`、`apex` 或 `deepspeed`（默认：`auto`）   |
| `--assembly ID`                                      | mmCIF 和 PDB 输入的生物组装 id                                                                 |
| `--constraints FILE`                                 | 显式接触/界面距离约束 JSON 文件                                                                |
| `--interaction-constraints FILE`                     | 主干网络 `SITE` / `CONTACT` 交互约束 JSON（`<= 4.5 Å`，需模型开启 `interactions`）             |
| `--no-resume`                                        | 不从已验证进度续跑，强制重算所有 case 和 seed                                                  |
| `--allow-incomplete`                                 | 记录单个 case/seed 的失败并继续处理其他输入                                                    |
| `--partial-success-exit-zero`                        | 部分成功时返回退出码 0（默认返回 3）                                                           |
| `--save-confidence` / `--no-save-confidence`         | 写出精简 per-sample confidence JSON（默认开启）                                                |
| `--save-full-confidence`                             | 在 confidence JSON 中写入完整原子/token 数值并导出全部指标矩阵                                 |
| `--save-pae` / `--save-pde` / `--save-contact-probs` | 将指定 pair 矩阵写入 per-sample `.npz`                                                         |
| `--save-top-k K`                                     | 每个 case 只导出排名前 K 的候选                                                                |
| `--rank-by SCORE`                                    | 按指定 score 及其 preferred 方向排序候选                                                       |
| `--msa-index FILE`                                   | 索引式 MSA 映射 JSON 文件                                                                      |
| `--msa-root DIR`                                     | 索引式 MSA 条目的根目录                                                                        |
| `--no-search`                                        | 缺少显式证据时关闭自动 MSA 与结构模板搜索                                                      |
| `--no-msa-search`                                    | 关闭自动蛋白/RNA/DNA MSA 搜索                                                                  |
| `--no-template-search`                               | 关闭自动结构模板搜索                                                                           |
| `--search-cache-dir DIR`                             | 自动搜索比对与模板结构的缓存目录                                                               |
| `--search-database-dir DIR`                          | 默认搜索数据库目录（RNA、PDB SEQRES）                                                          |
| `--dna-database FILE`                                | 自动 DNA MSA 搜索数据库（可重复指定）                                                          |
| `--seqres-database FILE`                             | 自动模板搜索使用的 PDB SEQRES FASTA 数据库                                                     |
| `--search-email EMAIL`                               | 发送至蛋白 MSA 服务的联系邮箱                                                                  |
| `--search-max-templates N`                           | 每个实体最多保留的结构模板数（1–4）                                                            |
| `--num-samples N`                                    | 每个种子生成的坐标样本数                                                                       |
| `--num-recycles N`                                   | trunk 轮数，包含首次轮次                                                                       |
| `--num-sampling-steps N`                             | 扩散步数                                                                                       |
| `--sample-chunk-size N`                              | 同时去噪的最大坐标样本数                                                                       |
| `--num-loop-passes N`                                | 高噪声 token-refiner 轮数                                                                      |
| `--churn-rate FLOAT`                                 | 每次调用的额外噪声比例                                                                         |
| `--step-scale FLOAT`                                 | 每次调用的求解器步长倍数                                                                       |

### 输入格式

结构输入支持原生 OFold artifact（`.safetensors`）、mmCIF（`.cif`、`.mmcif`）与 PDB（`.pdb`），两种文本格式均支持 gzip 压缩（`.cif.gz`、`.mmcif.gz`、`.pdb.gz`）。
目录或 glob 优先选择匹配的原生 artifact；没有时选择匹配的 mmCIF、PDB 与蛋白 FASTA（`.fa`、`.faa`、`.fasta`、`.seq`）文件。
也可直接传入 JSON / JSONL recipe 或 manifest 描述蛋白、RNA、DNA、SMILES、CCD 组分、共价键、残基修饰与约束：

```shell
ofold pred -i examples/complex.json -m medium -o ./output --no-search
```

仓库自带示例未提供本地 MSA/模板证据；在配置好 DNA/模板搜索数据库与工具之前，请加 `--no-search`（详见[搜索指南](ofold/search/README.md)）。

### JSON / JSONL 通用规范与约束格式

`ofold pred`、`ofold infer`、`ofold train` 与 `ofold eval` 共用同一套 JSON / JSONL 输入规范：

- **单样本 `.json`**：单个 JSON 记录对象（如 [`examples/protein.json`](examples/protein.json)、[`examples/complex.json`](examples/complex.json)）。
- **多样本 `.json`**：非空 JSON 数组 `[ {...}, {...} ]`。
- **行分隔 `.jsonl` manifest**：每行一条 JSON 记录对象（或普通结构/FASTA 路径），支持空行与 `#` 开头注释；manifest 内的相对路径均相对于 manifest 文件所在目录解析。

#### 原生记录字段规范

每条原生 JSON/JSONL 记录二选一指定 `structure` 或 `entities`（不可同时出现），并可附带标识、证据、约束与监督字段：

| 字段                      | 类型                              | 适用范围            | 说明                                                                                                                                                                                                                                                                                        |
| ------------------------- | --------------------------------- | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `name`                    | `str`                             | 通用                | 可选唯一 case 名称，写入 `predictions.jsonl` 与评测报告（默认取输入文件名词干，重名自动追加 `_<index>`）。                                                                                                                                                                                  |
| `structure`               | `str`                             | 与 `entities` 互斥  | `.safetensors`、`.cif`/`.mmcif`（`.gz`）、`.pdb`（`.gz`）或蛋白 FASTA 路径（如 `examples/data/tripeptide.pdb`）。                                                                                                                                                                           |
| `entities`                | `list[object]`                    | 与 `structure` 互斥 | 内联分子组分列表，定义聚合物链、小分子配体与离子（见 [`examples/`](examples/README.md)）。                                                                                                                                                                                                  |
| `bonds`                   | `list[object]`                    | 需配合 `entities`   | 显式共价键，端点为 0-based `[instance, component_index, atom_name]`，可选 `order`（整数 `1`–`4`；省略表示未指定键级，单键请显式写 `1`）与离去原子 `leaving`（[`examples/complex.json`](examples/complex.json)）。                                                                           |
| `token_bonds`             | `list[object]`                    | 需配合 `entities`   | 显式环化或残基/原子级共价连接，端点为 0-based `[instance, component]` 或 `[instance, component, atom]`，可选 `order`（`1`–`4`，默认 `1`）与 `leaving`（[`examples/head_to_side_cyclic_peptide/5o45.json`](examples/head_to_side_cyclic_peptide/5o45.json)）；详见[环肽](#环肽token_bonds)。 |
| `msa`                     | `str \| {"path", "entity_id"}`    | 可选                | `.a3m`、对齐 FASTA、原生 MSA collection 路径，或按实体指定 `{"path": "msa/A.a3m", "entity_id": "A"}`（优先于索引和自动搜索）。                                                                                                                                                              |
| `templates`               | `str`                             | 可选                | `ofold template` 生成的原生结构模板 `.safetensors` 路径。                                                                                                                                                                                                                                   |
| `constraints`             | `str \| object \| list`           | 可选                | 原生 TFG 距离/界面约束 JSON 路径或内联对象/列表（[`examples/constraints.json`](examples/constraints.json)），与 `--constraints` 合并生效。                                                                                                                                                  |
| `interaction_constraints` | `str \| object`                   | 可选                | 主干网络 `SITE` / `CONTACT` 交互约束 JSON 路径或内联对象（[`examples/interaction_constraints.json`](examples/interaction_constraints.json)），与 `--interaction-constraints` 合并生效。                                                                                                     |
| `target`                  | `str \| {"path", "instance_ids"}` | 仅 `train` / `eval` | 独立监督/评测参考结构路径及可选 `instance_ids` 子集；`pred` / `infer` 阶段自动忽略。                                                                                                                                                                                                        |

#### 内联 `entities`、修饰、配体与共价 `bonds`

`entities` 中每个元素包含唯一链 `id`（单链 `"A"` 或同源多聚体拷贝列表 `["A", "B"]`）以及**恰好一种**化学类型（`protein`、`rna`、`dna`、`smiles` 或 `ccd`）：

- **聚合物与 0-based 位点修饰**（[`examples/protein.json`](examples/protein.json)、[`examples/rna.json`](examples/rna.json)、[`examples/dna.json`](examples/dna.json)、[`examples/modified_protein.json`](examples/modified_protein.json)）：
  支持单字母序列字符串（可配 0-based `modifications: [{"position": 2, "ccd": "MSE"}]`）或按序列顺序排列的 CCD 组分列表（`["ALA", "MSE", "GLY"]`）。
- **小分子与金属离子**（[`examples/small_molecule.json`](examples/small_molecule.json)）：
  `smiles`（含手性与顺反立体化学）由本地 RDKit 直接解析，无需预置 CCD 条目；`ccd` 接受单个 wwPDB CCD 代码（如 `"ZN"`）。
- **跨链/链内共价连接**（[`examples/complex.json`](examples/complex.json)）：
  ```json
  {
    "entities": [
      { "id": ["A", "B"], "protein": "CAGPK" },
      { "id": "R", "rna": "GGGCAAGGUUCGCCUUGCCC" },
      { "id": "D", "dna": "GATCCTAGCTAG" },
      { "id": "L", "smiles": "CC(=O)Oc1ccccc1C(=O)O" },
      { "id": "Z", "ccd": "ZN" }
    ],
    "bonds": [
      {
        "first": ["A", 0, "SG"],
        "second": ["B", 0, "SG"],
        "order": 1,
        "leaving": [["HG"], ["HG"]]
      }
    ]
  }
  ```

#### 环肽（`token_bonds`）

在 JSON recipe 或 JSON/JSONL manifest 记录中将 `token_bonds` 与 `entities` 并列使用（包含 `bonds` 或 `token_bonds` 的 manifest 记录必须同时提供 `entities`）。每项包含必填字段 `first` 和 `second`（零基组分索引），以及可选的 `order`（整数 `1`–`4`，缺省或 `null` 默认为 `1`）与可选的 `leaving`（两侧离去原子名列表，缺省或 `null` 默认为 `[[], []]`）。

`token_bonds` 具有双重语义：既在 `MolecularSystem` 中建立共价化学键并通过 Rule L 自动去除离去基团（如 N 端 `H2`、C 端 `OXT`/`HXT`、侧链羧基 `-OH` 等），又在 `OFoldInput.token_bonds` 对应 token 对上对称置 `1`（包含 `L = 2` 二肽首尾闭环，同时保持普通线性相邻肽键为 `0`）。

支持三类成环模式：

1. **首尾标准氨基酸成环（token 级）**：`[chain, res_idx]` 自动解析该残基唯一开放且已验证的主链端口（`N` 或 `C`）。标准残基同样支持显式指定 `[chain, res_idx, atom_name]` 并自动映射至该残基的单 token。

   ```json
   {
     "entities": [{ "id": "A", "protein": "AGSK" }],
     "token_bonds": [{ "first": ["A", 0], "second": ["A", 3] }]
   }
   ```

2. **非标准氨基酸之间成环（atom 级）**：非标准及修饰残基按重原子逐个 token 化，两端必须显式提供 `atom_name`（缺省时抛出 `InvalidRequestError`）。

   ```json
   {
     "entities": [{ "id": "A", "protein": ["MSE", "ALA", "CCS"] }],
     "token_bonds": [{ "first": ["A", 0, "N"], "second": ["A", 2, "CE"] }]
   }
   ```

3. **标准氨基酸与非标准氨基酸成环（token + atom 混合级）**：支持以任意先后顺序组合标准残基 `[chain, std_res_idx]` 与非标准残基原子 `[chain, nstd_res_idx, atom_name]`，含侧链羧基碳（如 `CCS` 的 `CE`）等官能团位点。

   ```json
   {
     "entities": [
       {
         "id": "A",
         "protein": "AG",
         "modifications": [{ "position": 1, "ccd": "MSE" }]
       }
     ],
     "token_bonds": [{ "first": ["A", 0], "second": ["A", 1, "C"] }]
   }
   ```

端点同样支持 `{"instance", "component"}` / `{"instance", "component", "atom"}` 对象（或 Python 中的 `ComponentRef` / `AtomSite`）。歧义标准残基端口（单残基链两端均开放或内部残基无开放端口）、氢原子、未知原子或重复主链连接会抛出 `InvalidRequestError`（`code="value_invalid"`）。

#### 交互约束规范（`interaction_constraints` / `--interaction-constraints`）

对于 `model.json` 中开启 `interactions.enabled: true` 的权重（例如 `high-constraint` / [valhalla-technology/ofold-high-constraint](https://huggingface.co/valhalla-technology/ofold-high-constraint)），可通过全局 `--interaction-constraints FILE` 或单样本 `"interaction_constraints"` 传入主干网络 `SITE` 与 `CONTACT` 交互条件化约束（重原子最短距离 `<= 4.5 Å`，示例见 [`examples/interaction_constraints.json`](examples/interaction_constraints.json)）：

- **`sites`**（有向界面位点）：每项指定 `source` 与 `partner`，表示 `source` 所在物理链拷贝上的指定组分与**另一条不同物理链拷贝** `partner`（`"B"` 或 `{"instance": "B"}`）上任意重原子的最短距离 `<= 4.5 Å`：
  - **聚合物 `SITE`**：按 0-based 组分下标指定整残基（`["A", 3]`、`{"instance": "A", "component": 3}` 或批量写法 `{"instance": "A", "components": [2, 3, 4]}`；不可指定 `"atom"`，含 `MSE` 等逐原子 token 化的修饰残基）。
  - **非聚合物配体 `SITE`**：显式指定配体上的命名重原子 token（`["L", 0, "O1"]` 或 `{"instance": "L", "component": 0, "atom": "O1"}`）。
- **`contacts`**（对称 token 接触）：每项指定 `first` 与 `second`，对应两个不同 token（支持跨链或链内）之间的重原子最短距离 `<= 4.5 Å`。普通单 token 残基填 `[instance, component]`；逐原子拆分的修饰残基与配体填 `[instance, component, atom]`。

```json
{
  "sites": [
    { "source": { "instance": "A", "components": [2, 3, 4] }, "partner": "B" },
    { "source": { "instance": "B", "components": [2, 3, 4] }, "partner": "A" }
  ],
  "contacts": [{ "first": ["A", 3], "second": ["B", 2] }]
}
```

传入 `interaction_constraints` 时，每个候选结构会自动写出 `<seed>-<sample>.interaction_constraints.json` 满足度报告（路径记录在 `predictions.jsonl` 的 `interaction_constraint_path` 字段中），包含逐条重原子最短距离、违约量以及 `sites` / `contacts` / `overall` 满足率汇总。

> **抗体–抗原（`Ab–Ag`）使用建议**：针对单抗 Fab/scFv（`H + L + Ag`）或纳米抗体（`VHH + Ag`）复合物预测，当已知表位/互补决定区或残基接触信息时，建议使用 `-m high-constraint`（`valhalla-technology/ofold-high-constraint`）配合 `interaction_constraints`（仅提供单侧抗原表位 `sites` 也可）。建议按 [`examples/abag.json`](examples/abag.json)（PDB `9Q1L`，详见 [`examples/README.md`](examples/README.md#antibodyantigen-abag-folding-with-interaction-constraints-recommended)）将 `"entities"` 与内联 `"interaction_constraints"` 融合在同一输入文件中，采样多组随机种子（如 `-s 101 102 103 --num-samples 5`），并在三链 Fab–抗原体系中对候选先比较约束满足率 `summary.overall.satisfaction_rate`，再比较 `ranking_score`。

#### 完整多样本 `.jsonl` manifest 示例

```jsonl
# 普通结构文件路径（case 名称自动取 "tripeptide"）
examples/data/tripeptide.pdb

# 结构输入 + 按实体指定显式 MSA（占位路径，请替换为实际比对文件）
{"name": "tripeptide_with_msa", "structure": "examples/data/tripeptide.pdb", "msa": {"path": "msa/A.a3m", "entity_id": "A"}}

# 内联双链蛋白 recipe + SITE/CONTACT 交互约束
{"name": "protein_ic", "entities": [{"id": "A", "protein": "GSHCKNPAGSHCKNPAGSHCKNPAGS"}, {"id": "B", "protein": "AGCKHSPGNCKHSPAGCKNHSPAGCKHS"}], "interaction_constraints": "examples/interaction_constraints.json"}

# 含位点修饰与非标残基列表的蛋白 + 独立评测真值结构
{"name": "modified_eval", "entities": [{"id": "A", "protein": "AGMKS", "modifications": [{"position": 2, "ccd": "MSE"}]}, {"id": "B", "protein": ["ALA", "MSE", "GLY"]}], "target": {"path": "targets/modified_truth.cif", "instance_ids": ["A", "B"]}}
```

此外，外部 Protenix、Mol-1、OpenDDE、AlphaFold 3 JSON（`"sequences": [...]`）以及 Boltz YAML 也可直接作为单文件或 JSON/JSONL 行输入：显式/预计算 MSA 目录会自动加载，`constraint.contact` 转换为 `constraints`，外部 1-based 修饰位点自动转换为 OFold 0-based 索引；不支持的字段（如 `constraint.pocket`、glycans 或不支持的共价连接）会直接抛出明确校验错误，绝不静默丢弃。

### 输出

```text
output/
├── predictions.jsonl
├── inference-failures.jsonl
├── progress/
│   └── cases/
│       └── 000000.json
└── structures/
    └── 000000/
        ├── 1016-0.cif
        ├── 1016-0.confidence.json
        └── 可选 1016-0.matrices.npz / 1016-0.constraints.json / 1016-0.interaction_constraints.json
```

每个候选结构以 mmCIF 格式写入 `structures/<case-index>/<seed>-<sample>.cif`。
默认写出精简 per-sample confidence JSON；完整指标数组与 PAE/PDE/contact probability 矩阵为可选输出，提供距离约束或主干交互约束时会自动写出对应的满足度报告（`*.constraints.json` / `*.interaction_constraints.json`）。
`predictions.jsonl` 每个保存的候选占一行（包含 `rank`、`confidence_path` 以及可选的 `matrices_path`、`constraint_path`、`interaction_constraint_path`）：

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
未指定 `--allow-incomplete` 时，输入或执行错误会直接终止命令；指定后会保留已完成输出，并用退出码区分部分成功与全部失败。

### 置信度

通过 Python API，每个预测结果包含可用的置信度：

- `mean_plddt`：平均预测局部距离差异测试分数，范围为 `0–100`。
- `gpde`：以埃为单位的 gPDE，越低越好。
- `ptm` 是整个结构的全局预测 TM-score。
- `iptm` 是链间界面的预测 TM-score。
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

使用 `pipeline` 入口加载模型仓库（本地目录或 Hugging Face Hub id）并直接预测结构：

```python
from ofold import pipeline
from ofold.io import read_structure

structure, report = read_structure("input.cif")
folder = pipeline(model="valhalla-technology/ofold-medium")
result = folder(structure, seed=1016)
prediction = result.predictions[0]

print(prediction.structure.coordinates.shape)
print(prediction.scores["ranking_score"].value)
```

`result` 按采样顺序给出预测结构及其可用置信度。
可通过 `msa=`、`templates=`、`num_samples=`、`num_recycles=`、`num_sampling_steps=` 与 `seed=` 控制调用。
使用 `pipeline(model=..., device=..., dtype=..., backend=...)` 选择设备、精度与算子后端。

对于环肽输入，可向 `folder(...)` / `folder.prepare(...)`、`resolve_structure_input(...)` 或 `processor.prepare_input(...)` 传入 `token_bonds=`（重建已有 `Structure` 时可同时传入 `library=` 与 `components=`）：

```python
result = folder(
    {"entities": [{"id": "A", "protein": "AGSK"}]},
    token_bonds=[{"first": ["A", 0], "second": ["A", 3]}],
    seed=1016,
)
```

## 命令

`ofold` 用统一的入口提供预测、训练、评测与批量推理：

| 命令              | 作用                                                 |
| ----------------- | ---------------------------------------------------- |
| `ofold pred`      | 使用模型仓库从结构或 manifest 预测结构               |
| `ofold template`  | 从模板/目标结构准备原生结构模板 artifact             |
| `ofold download`  | 下载模型、CCD 与搜索数据库到统一缓存                 |
| `ofold doctor`    | 检查环境、模型、CCD、搜索工具、数据库与 MSA 服务     |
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
- [搜索](ofold/search)
- [MSA](ofold/msa)
- [模板](ofold/templates)
- [指标](ofold/metrics)
- [结果](ofold/results)
- [模块](ofold/modules)
- [CCD reference artifact](ofold/reference/ccd/README.md)
- [示例](examples/README.md)
- [AI Agent 使用指南 (`AGENTS.md`)](AGENTS.md)
- [LLM 文档索引 (`llms.txt`)](llms.txt)

## 引用

> [!NOTE]
> 本仓库提供的内容是 OFold 项目的一部分。
> 如果 OFold 对你的研究有帮助，请按如下方式引用 OFold。

```bibtex
@software{chen2026ofold,
  author = {Valhalla Technology},
  title  = {OFold Technical Report},
  year   = {2026},
  url    = {https://github.com/valhalla-technology/OFold},
}
```

## 许可证

我们相信开放是研究的基础。

OFold 的代码和文档采用 [MIT 许可证](license.md)。
[Valhalla Technology](https://huggingface.co/valhalla-technology) 发布的 OFold 官方权重也采用 MIT 许可证。
第三方软件、权重和数据集遵循各自的许可条款。

请加入我们，共同建立一个开放的研究社区。

`SPDX-License-Identifier: MIT`
