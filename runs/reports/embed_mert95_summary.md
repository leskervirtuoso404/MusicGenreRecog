# 结果汇总（特征来源：embed_mert95）

| 数据集 | 模型 | 准确率 | 宏平均F1 |
|---|---|---|---|
| FMA medium(test) | embed_mert95+logreg | 0.6100 | 0.4311 |
| FMA medium(test) | embed_mert95+mlp | 0.6507 | 0.4156 |
| GTZAN(5折均值) | embed_mert95+logreg | 0.8709 | 0.8703 |
| GTZAN(5折均值) | embed_mert95+mlp | 0.8599 | 0.8606 |

注：GTZAN 无官方划分且未提供艺术家信息，同一艺术家曲目可能跨折，指标偏乐观。
