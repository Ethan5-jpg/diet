# HPP 餐前情境模型的 W20 预留家庭验证

2026 年 12 月 6 日。固定比较上一轮短历史个人参照与餐前情境联合模型。情境联合版沿用同日较早餐前 CGM、此前 6 小时及 24 小时饮食、餐前状态与本餐剂量三个信息块及既有训练配置。

## 评分前锁定的方案

- 训练沿用原 2,788 人的早期家庭。原 924 名日期留出成员只用于逐行复现已锁定预测。确认集来自 W20 的 `confirmation_reserved` 家庭，首先复核其同人同访视的口腔及肠道锁定样本，且与所有原发现组餐次的人员和家庭均无交集。这批家庭已用于过日均血糖等其他 HPP 分析。
- 逐餐结局为原口径的餐后 0–120 分钟有符号增量面积除以 120。用固定的进餐间隔、CGM 基线、覆盖以及单连接规则入组，每人至少 5 餐、3 日。准备预测时保留餐后时间窗的有效性标记，屏蔽餐后读数的大小。预测和代码校验值锁定后才对这些相同餐次积分，且逐餐核对连接和餐前读数。
- 主要比较为联合模型对短历史个人参照的 ΔR² 百分点。每人所有餐权重合计相同，按家庭重抽样 5,000 次。通过验证的判据为总体 ΔR²、全组去均值后的 ΔR²、个人内去均值后的 ΔR² 三者的 95% 区间下限均大于零，且 MAE 点估计下降。全组去均值和个人内评分仅用于诊断，冻结的预测值原样保存。
- 单加入同日 CGM 作为预先固定的次级比较。同日历史有无、Libre Pro IQ 以及首次合格餐发生于 2021-11-19 及以后是敏感性分层，每层至少 100 个家庭。验证只针对餐前情境的预测增量。

## 复跑

在 Pheno 的 `1206/hpp_meal_context_reserved_20261206/` 运行。原逐餐参考配置和模型目录只读。逐人餐次和预测仅写入私有 TRE 目录。

```bash
python -B prepare_reserved.py --project "$hpp_project" --dataset "$hpp_dataset" --cache "$discovery_meals" --work "$private_features"
python -B validate_reserved.py freeze --features "$private_features" --cache "$discovery_meals" --work "$private_run" --discovery-context "$context_diary" --archived "$context_run"
python -B validate_reserved.py score --features "$private_features" --cache "$discovery_meals" --work "$private_run" --dataset "$hpp_dataset" --output validation_aggregate.json
```
