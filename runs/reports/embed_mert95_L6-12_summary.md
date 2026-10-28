# 结果汇总（特征来源：embed_mert95_L6-12）

| 数据集 | 模型 | 准确率 | 宏平均F1 |
|---|---|---|---|
| FMA medium(test) | embed_mert95_L6-12+logreg | 0.6633 | 0.4836 |
| FMA medium(test) | embed_mert95_L6-12+mlp | 0.6758 | 0.4677 |
| GTZAN(5折均值) | embed_mert95_L6-12+logreg | 0.9099 | 0.9095 |
| GTZAN(5折均值) | embed_mert95_L6-12+mlp | 0.8969 | 0.8961 |

注：GTZAN 无官方划分且未提供艺术家信息，同一艺术家曲目可能跨折，指标偏乐观。
