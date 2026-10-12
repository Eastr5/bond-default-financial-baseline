# 财务信息与最简单网络：债券发行人违约基础实验

只问一个问题：**相同财务输入下，连接财务相近的公司并传播一跳，是否比无图模型更好？**

本仓库固定一个主财报视图、13项财务变量、一张5近邻相似图、一层16维隐藏层。四个对照是RandomForest、MLP、财务GraphSAGE和度数匹配置换图，不做参数搜索。历史复杂图实验保留在原项目中，本仓库从这个基础实验开始。

先读 [固定协议](PROTOCOL.md) 和 [唯一配置](configs/financial_knn_v1.json)。首次实验已完成，见 [结果说明](results/financial-knn-001/REPORT.md)；逐公司数据和模型放在本地 `runs/`，不上传GitHub。

测试集三种子平均预测：RandomForest的AUC为0.8662、AP为0.1490；无图MLP为0.8186、0.0081；财务GraphSAGE为0.7465、0.0042。当前财务相似图没有表现出跨期增量。GraphSAGE是验证AP选出的模型，森林在诊断测试表现最好，两者分别记录，未按测试结果重新选模。

后续记录方式见 [实验流程](WORKFLOW.md)。本版保留为基础，不继续扩充关系或网络模块。

## 运行

Python 3.10，依赖见 `requirements.txt`。代码不需要PyG或GPU。

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_experiment.py --input "本地财务节点表.csv" --config configs/financial_knn_v1.json --run-dir runs/financial-knn-001
python verify_run.py --run-dir runs/financial-knn-001
python export_summary.py --run-dir runs/financial-knn-001
```

输入可以使用原项目财务节点表的中文元数据列，也可以使用规范列：`view, company_code, prediction_date, supervised, label`，再加配置中的13个英文财务字段。公司×预测日必须唯一。训练、验证和测试数量及正例数必须符合配置；错样本会直接停止。缺失财务值用空字符串表示。

财务相似边仅用财务向量构造，不使用违约标签。当前是同一预测日完整财务快照的设定，图只代表财务相似性，不能代表信用风险传播。

## 变量

| 字段 | 信息 |
|---|---|
| log_assets | 资产规模的对数 |
| leverage | 总负债/总资产 |
| profit_assets | 净利润/总资产 |
| ocf_assets | 经营活动净现金流/总资产 |
| cash_assets | 货币资金/总资产 |
| current_assets_assets | 流动资产/总资产 |
| current_liabilities_assets | 流动负债/总资产 |
| working_capital_assets | 营运资本/总资产 |
| cash_current_liabilities | 货币资金/流动负债 |
| ocf_current_liabilities | 经营活动净现金流/流动负债 |
| revenue_assets | 营业收入/总资产 |
| net_margin | 净利润/营业收入 |
| financing_cf_assets | 筹资活动净现金流/总资产 |

缺失标记、公司编号、报告年龄及各种外部关系都不进入预测输入。私有仓库也不提交数据库导出、逐公司预测或模型文件。

方法背景：[GraphSAGE原论文](https://arxiv.org/abs/1706.02216)。本项目采用简化的一层监督均值聚合。
