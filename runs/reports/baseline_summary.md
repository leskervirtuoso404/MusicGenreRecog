# 结果汇总（特征来源：handcrafted）

| 数据集 | 模型 | 准确率 | 宏平均F1 |
|---|---|---|---|
| FMA small(test) | baseline+svm | 0.4669 | 0.4655 |
| FMA small(test) | baseline+hgb | 0.4746 | 0.4734 |
| GTZAN(5折均值) | baseline+svm | 0.8228 | 0.8209 |
| GTZAN(5折均值) | baseline+hgb | 0.8278 | 0.8269 |

注：GTZAN 无官方划分且未提供艺术家信息，同一艺术家曲目可能跨折，指标偏乐观。
