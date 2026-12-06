# HPP 逐餐双部位菌群对纤维的修饰效应

2026 年 12 月 6 日。以已在 W20 预留家庭验证过的联合餐前情境模型为固定基线。继续评分同一份逐餐两小时净增量。预留家庭先前已用于评估餐前情境模型；此次比较是同一队列内新增的菌群交互模型验证。

## 评分前固定的比较

- 仅在原 2,788 名早期参与者拟合。每个部位只从早期访视拟合物种流行率门槛、CLR 变换和五个标准化主成分。历史四种肠道菌在 W13 全丰度矩阵中有唯一映射，另按原四菌的 CLR 定义编码。原餐前情境预测逐行复现。
- 口腔、肠道各五个主成分及四个特定肠道菌共同构成静态菌群主效应。所有交互比较共享这套主效应。分别增加口腔、肠道或两者联合的主成分与本餐纤维密度的交互。额外检验历史四种肠道菌与纤维，并在联合交互上检验餐前相对状态。
- 餐前情境和饮食预测保持固定，交互设计按训练组回归去除共享主效应方向。主检验为联合交互相对仅有菌群主效应的模型。以家庭配对重抽样 5,000 次，同时区间覆盖每个评分口径中的七项对照。整体和个人内的主检验须同时通过才判为稳定预测增益。
- 同时观察冻结交互修正与预留组误差是否同向。该诊断只用于解释，预测保持冻结。另核对采样与 CGM 时序，在两类样本均早于 CGM 的子样本或同型号设备子样本达到 100 个家庭时做固定敏感性评分。
- 预留饮食和 CGM 质控、家庭、餐次保持原锁定口径。预测冻结后重新计算同一餐次结局，逐行核对连接和餐前读数。脚本及方案在本轮评分前提交。

## 复跑

在 Pheno 的 `1206/hpp_meal_microbiome_reserved_20261206/` 运行。输入指向历史验证缓存和冻结预测文件所在目录，两者只读。个人和逐餐预测仅存放在私有 TRE 路径。

```bash
python -B test_modification.py freeze --features "$w20_features" --validated "$context_predictions" --project "$hpp_project" --cache "$discovery_meals" --discovery-context "$discovery_diary" --work "$private_run"
python -B test_modification.py score --features "$w20_features" --work "$private_run" --dataset "$hpp_dataset" --output modification_aggregate.json
```
