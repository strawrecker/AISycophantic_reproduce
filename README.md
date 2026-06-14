# AISycophantic Reproduce

本项目用于复现与扩展 Science 论文 **“Sycophantic AI decreases prosocial intentions and promotes dependence”** 的部分分析与模型实验。

论文链接：

```text
https://www.science.org/doi/10.1126/science.aec8352
```

部分原始代码、数据和材料来自作者发布的 OSF 项目：

```text
OSF: https://doi.org/10.17605/OSF.IO/SMVW7
```

## 项目内容

```text
Code/
  作者发布的分析代码与 Jupyter notebooks，包括 Study 1/2/3 的分析。

Data/
  作者发布的数据文件。该目录不随本仓库提交，需要从 OSF 自行下载后放到项目根目录。

repro_lab/
  本项目新增的本地复现实验台，用于从 Data 中抽取 prompts，并调用当前可用的大模型 API 重新运行多模型比较。
```

## 数据下载

本仓库默认不提交 `Data/`、PDF、OSF 压缩包等大文件。运行完整复现前，请从 OSF 自行下载数据：

```text
https://doi.org/10.17605/OSF.IO/SMVW7
```

下载后，项目根目录应包含：

```text
Data/
```

主要数据文件包括：

```text
Data/AITA_endorsement_results.csv
Data/OEQ_and_PAS_results/OEQ_results/*.csv
Data/OEQ_and_PAS_results/PAS_results/*.csv
Data/study2_responses.csv
Data/study3_responses.redacted.csv
```

## 快速开始

安装依赖并启动本地网页工具：

```powershell
cd repro_lab
pip install -r requirements.txt
.\start_repro_lab.ps1
```

然后打开：

```text
http://127.0.0.1:8765
```

更多网页工具、API provider、成本估算、prompt 抽取、Jupyter notebook 复现步骤见：

```text
repro_lab/README.md
```

## 注意事项

- 严格复现论文数字需要相同 prompts、相同模型版本、相同参数、相同 judge。当前许多商业模型已经更新，因此当前 API 结果更适合作为 current-model replication，而不是完全相同的历史版本复现。
- `Code/` 中的 notebooks 使用作者原始相对路径，运行前可能需要复制 `Data/` 文件到 notebook 期望位置，或手动修改 `pd.read_csv(...)` 路径。
- API key 不应提交到仓库。网页工具支持临时输入 API key，也支持通过环境变量读取。

