<div align="center">

# Bond Default Financial Baseline

**债券发行人违约预警实践：传统风控基线 vs 财务相似图网络（GraphSAGE）跨期选型对照**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Tests 5 Passed](https://img.shields.io/badge/Leakage%20Tests-5%20passed-0F766E?style=flat-square)
![License MIT](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

[业务背景](#一业务背景与核心问题) ·
[可视化实测](#二跨期测试可视化对比) ·
[防泄漏与风控工程](#三严格防泄漏与对照设计) ·
[13 项财务指标](#四核心财务特征13-项) ·
[目录与快速运行](#五目录导览与快速运行) ·
[业务结论与边界](#六风控选型启示与诚实边界)

</div>

---

## 一、业务背景与核心问题

在信贷审批与债券违约预警业务中，真实违约样本极度稀疏（本项目 2022–2024 跨期测试集违约率仅 **0.21%**，8,116 个公司年中仅 17 例首次违约）。面对这类场景，常见思路是引入图神经网络（GNN）把“财务结构相近的企业”连成网络做风险扩散。

本项目只聚焦并严格检验一个风控选型核心问题：
> **在相同 13 项财务指标输入下，构建财务 5 近邻相似图并做一层 GraphSAGE 聚合，跨期预警效果是否真的优于传统风控基线（RandomForest / 同结构无图 MLP）？**

项目采用**严格按年切分、训练期零泄漏预处理、三组独立随机种子、测试期零调参**的工程规范，完整记录了从构图、训练、防泄漏单元测试到跨期回测的可复现闭环（无需 GPU 或 PyG，纯 CPU 可运行）。

---

## 二、跨期测试可视化对比

### 1. 头部风险预警捕获率与排序能力（2022–2024 跨期测试集，17 例首次违约）

<p align="center">
  <img src="assets/fig1_risk_capture_comparison.png" width="96%" alt="债券发行人违约预警：头部风险名单捕获率与 ROC-AUC / AP / KS 对比">
</p>

### 2. 验证期 vs 跨期测试迁徙与多种子稳定性诊断

<p align="center">
  <img src="assets/fig2_temporal_and_seed_stability.png" width="96%" alt="跨期泛化对比与 3 组随机种子稳定性诊断">
</p>

### 3. 核心数值汇总（2022–2024 诊断测试集，3 种子概率平均）

| 模型 | 验证期 AP (2020) | 测试 ROC-AUC | 测试 AP (PR-AUC) | 测试 KS | Top 1% 违约捕获 | Top 5% 违约捕获 | Top 10% 违约捕获 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RandomForest（传统风控基线）** | 0.0302 | **0.8662** | **0.1490** | 0.5885 | **41.2% (7/17)** | **58.8% (10/17)** | **58.8% (10/17)** |
| 无图 MLP（同结构神经对照） | 0.0357 | 0.8186 | 0.0081 | 0.5989 | 5.9% (1/17) | 17.6% (3/17) | 35.3% (6/17) |
| 财务相似图 GraphSAGE | **0.0646** | 0.7465 | 0.0042 | 0.5446 | 0.0% (0/17) | 5.9% (1/17) | 17.6% (3/17) |
| 置换图 GraphSAGE（随机边对照） | 0.0467 | 0.8224 | 0.0060 | 0.6678 | 0.0% (0/17) | 5.9% (1/17) | 23.5% (4/17) |

> 完整指标（PR-AUC、MCC、混淆矩阵、FPR ≤ 1% 阈值表现及逐种子明细）见 [results/financial-knn-001/REPORT.md](results/financial-knn-001/REPORT.md) 与 [results/financial-knn-001/metrics.csv](results/financial-knn-001/metrics.csv)。

**核心发现**：
1. **头部预警集中度差距悬殊**：在 0.21% 极端不平衡场景下，仅用 13 项财报指标的 `RandomForest` 即可在 **Top 1% 高风险名单中拦截 41.2%（7/17）的首次违约主体、Top 5% 拦截 58.8%（10/17）**，测试 AP（0.1490）约为图模型与 MLP 的 18–35 倍。
2. **警惕“验证期领先、跨期失效”陷阱**：财务相似图 `FinancialGraphSAGE` 虽在 2020 年验证集 AP 最高（0.0646），但迁移到 2022–2024 年后 AP 骤降 93.5%（0.0042），Top 5% 仅命中 1/17，甚至低于打乱边后的置换图对照；同时无图 MLP 在三个随机种子间波动剧烈（测试 AP 分别为 0.004、0.004、0.173），体现出高不平衡稀疏场景下小样本神经模型与浅层相似图的跨期脆弱性。
3. **排除图覆盖不足假说**：财务相似图已覆盖 **98.80%** 的测试公司与 **16/17** 个违约正例，说明退化并非来自构图覆盖不足，而是财务特征平滑本身未带来有效跨期风险增量。

---

## 三、严格防泄漏与对照设计

风控回测最容易因为微小的信息泄漏产生虚高分数。本项目在训练前通过 [PROTOCOL.md](PROTOCOL.md) 锁定唯一实验配置，并配套 5 项自动化单元测试：

- **严格跨年切分与缓冲间隔**：训练期 `2013–2018`（8,408 条 / 41 违约）→ 间隔 2019 → 验证期 `2020`（2,695 条 / 20 违约）→ 间隔 2021 → 测试期 `2022–2024`（8,116 条 / 17 违约）。
- **零泄漏预处理**：1%/99% 分位数截尾、中位数填充与均值方差标准化**全部仅在训练期拟合**；不引入公司编号、行业、评级、担保或缺失标记，确保干净隔离纯财务信号。
- **纯净当期构图**：仅使用同一预测日内财务字段完整的企业构建欧氏距离 5 近邻图（不使用任何违约标签、不跨年度连边、不因共同缺失值产生假近邻）；财务不完整企业仍保留在监督评估中，邻居分支自动退回自身向量。
- **反证对照与复现核验**：加入**度数匹配置换图**（同年同度层内置换端点，100% 替换连边）检验图结构真增量；`verify_run.py` 自动复核 100 个节点的近邻边界、12 个模型重载一致性与输入文件 SHA256。

---

## 四、核心财务特征（13 项）

围绕偿债杠杆、盈利质量、现金流造血与短期流动性构建 13 项基础财务比率：

| 维度 | 变量名 | 业务含义 |
|---|---|---|
| 规模与杠杆 | `log_assets` / `leverage` | 资产规模对数 / 资产负债率（总负债 / 总资产） |
| 盈利能力 | `profit_assets` / `revenue_assets` / `net_margin` | 总资产净利率（ROA）/ 总资产周转率 / 销售净利率 |
| 现金流造血 | `ocf_assets` / `financing_cf_assets` | 经营活动净现金流 / 总资产；筹资活动净现金流 / 总资产 |
| 流动性与短债覆盖 | `cash_assets` / `current_assets_assets` / `current_liabilities_assets` / `working_capital_assets` | 货币资金、流动资产、流动负债、营运资本占总资产比重 |
| 短期偿债安全垫 | `cash_current_liabilities` / `ocf_current_liabilities` | 现金流动负债比 / 经营现金流对流动负债覆盖倍数 |

---

## 五、目录导览与快速运行

```text
bond-default-financial-baseline/
├── configs/
│   └── financial_knn_v1.json     # 唯一锁定实验配置（特征、年份、种子、超参）
├── results/financial-knn-001/    # 聚合实验报告、metrics.csv、逐种子明细与核验清单
├── assets/                       # README 实证对比可视化图表
├── tests/
│   └── test_core.py              # 5 项防泄漏与构图约束合成单元测试
├── run_experiment.py             # 统一训练与跨期评测入口（纯 CPU）
├── verify_run.py                 # 近邻核查、指标复算与模型重载一致性校验
├── export_summary.py             # 聚合指标导出脚本（隔离逐公司本地明细）
├── PROTOCOL.md                   # 训练前固定实验协议
└── WORKFLOW.md                   # 单变量迭代与可复现记录规范
```

### 快速验货（零数据即可运行防泄漏单测）

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 完整复现流程（需准备本地财务节点表）

```bash
python run_experiment.py --input "本地财务节点表.csv" --config configs/financial_knn_v1.json --run-dir runs/financial-knn-001
python verify_run.py --run-dir runs/financial-knn-001
python export_summary.py --run-dir runs/financial-knn-001
```

> 输入支持规范列 `view, company_code, prediction_date, supervised, label` 及上述 13 项财务字段；仓库仅保留代码、配置与聚合结果，逐公司数据与模型权重已通过 `.gitignore` 隔离在本地 `runs/`。

---

## 六、风控选型启示与诚实边界

1. **风控选型结论**：在极度不平衡的信用违约预警场景下，**基于财务特征构造静态相似图不等同于真实的担保链或信用风险传导**；贸然用浅层相似图替换传统树模型基线不仅不提升跨期预警，反而会引入严重的跨期退化。务实的落地路径是先立住强财务树模型基线与跨期头部捕获率（Top-1% / Top-5%），再谨慎引入具有真实经济约束的外部关系（如股权控制、连带担保、供应链应收账款）。
2. **诚实边界**：
   - 按 2020 验证期 AP 选中的是 `FinancialGraphSAGE`，但跨期测试表现为 `RandomForest` 最优，本文如实记录两者差异，不将测试集观察改写为“验证期选出了森林”。
   - 本次实验固定单一 `k=5` 与一层简化均值聚合（参考 [GraphSAGE, NeurIPS 2017](https://arxiv.org/abs/1706.02216)），结果证实的是“该财务近邻单跳聚合未带来跨期增量”，并非全盘否定基于真实信用传导网络的复杂图建模。

## License

[MIT](LICENSE)
