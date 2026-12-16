# HPP 饮食、菌群与多系统表型的间接关联

在同一批人中，比较相同纤维暴露和同一肠道评分与体成分及连续血糖监测（CGM）表型的标准化路径乘积。另以超加工食品供能比下界和碳水供能比开展扩展筛查。对象为同一个 HPP 队列内按已知亲缘分开的家庭，既往也有部分历史分析。所有复核均属内部复核。

## 从哪些文件开始

| 目的 | 对应文件 |
|---|---|
| 查看预先写下的 8 项同期比较及时间顺序要求 | [原始方案](PROTOCOL.md)，[方案提交](https://github.com/Ethan5-jpg/diet/commit/b205e47a07b490e864c906f418a11e74dd3c33bf) |
| 核对全表型筛选、8 项锁定候选和按家庭复核 | [筛选程序](screen.py)、[候选](selection.json)、[冻结提交](https://github.com/Ethan5-jpg/diet/commit/445c4bd5626d3927f5d9c9cc3b185145dacf4157)、[复核程序](replicate.py) |
| 查重复测量及后续筛选 | [重复测量设计](REPEATED_PANEL.md)、[候选](prospective_selection.json)、[冻结提交](https://github.com/Ethan5-jpg/diet/commit/3969c5e33d3ce423046d29af47e86a6e9c206eb8) |
| 区分路径乘积、交互与预测增益 | [模型](paths.py)、[全目录复核](ATLAS.md)、[交互](INTERACTIONS.md)、[加入体测后预测](CLINICAL.md) |
| 检查体型、体成分和计分依赖性 | [体成分](SHAPE.md)、[训练约束](BODY_SCORE.md)、[重复训练](BODY_REFIT.md)、[菌群部位](SITE_COMPARE.md) |
| 检查平均与餐后血糖、仪器、调整与覆盖 | [传感器](SENSOR.md)、[逐餐](MEAL_COMPARE.md)、[配对调整](PAIRED_ADJUSTMENT.md)、[选择](PAIR_COVERAGE.md)、[覆盖](PAIR_OVERLAP.md) |
| 检查时间顺序和其他解释 | [饮食与菌群变化](CHANGE_SCORE.md)、[失访](ATTRITION.md)、[日历支持](CALENDAR_SUPPORT.md)、[供样时间](LATER_SCORE.md)、[残差相关](RESIDUAL_CHECK.md) |
| 检查其他候选 | [验血](LABS.md)、[同类脂质](LIPID_FAMILY.md)、[不同体位的血压](PRESSURE_CHECK.md)、[其他补充分析](EXTENSIONS.md) |

主要估计量为 X 到 M 的系数 a 和在给定 X 后 M 到 Y 的系数 b 的乘积。用完全相同的记录与协变量核对总系数减去条件系数等于 a×b。必须单独检查采样和测量日期，不能把同访视结果解释为因果中介。配对比较另查有符号和与差，以降低接近零时绝对值的误导。相关指标、不同分组、预测或交互模型不能当成互相独立的重复证据。除锁定清单的既定检验，后续比较均为探索性。

## 环境和输入

在已授权的 AppStream 研究桌面使用原项目挂载。脚本只读现有 HPP 输入。使用 Python 3.11、NumPy、SciPy、pandas、PyArrow、scikit-learn 和 Matplotlib。已用环境为 Python 3.11.5、NumPy 1.26.4、SciPy 1.11.4、pandas 2.1.0、PyArrow 15、scikit-learn 1.4.1.post1。仅可选的交叉测试使用 statsmodels，未安装时仍执行独立实现的家庭聚类方差核对。所有源码和方案使用 UTF-8 与 LF 换行。

- 研究代码目录为 `~/studies/diet_gut_cgm_v2/1206/hpp_multitrait_mediation_20261216`。在此目录执行命令。可用环境变量 `P` 指向 `~/studies/diet_gut_cgm_v2/multisystem_project_20261021`，用 `R` 指向 `~/studies/hpp_datasets`。两者已有默认值。
- 另需相邻的 `hpp_fiber_stability_20261205/fiber_stability.py`、`hpp_meal_partition_20261206/prepare_meals.py` 和逐餐参考目录中的 `hppmeal/cgm.py` 与 `config/default.json`。先查逐餐实验的 `reference`，再查仓库的 `meal_cgm_exploration`，也可传 `--meal-reference`。程序核对旧版本文件的 SHA-256。
- 实际输入、个体和逐餐记录、模型、设备连接、完整结果及日志均保留在 Pheno。版本库只收录源码、测试、分析计划及两份公开的候选锁。汇总归档也在 AppStream 内部。

## 运行

先验证源码。模拟测试不读取 HPP 数据，在相同 Python 依赖环境中可以单独运行。

~~~bash
python -B workflow.py verify
python -B -m unittest discover -v
~~~

完整复算必须使用一个新的私有工作目录。下例通过子进程设置 W，不影响原终端指向的目录。

~~~bash
py="$HOME/miniconda/envs/pheno/bin/python"
run="$HOME/hpp_work/diet/experiments/hpp_multitrait_mediation_20261216_replay_$(date +%Y%m%d_%H%M%S)"
W="$run" "$py" -B -u workflow.py run
W="$run" "$py" -B -u audit.py --reproduction
~~~

程序按阶段在 `$run/reproduction/` 写日志、运行时长、完成状态和哈希。若中断，检查最后一项的日志后以相同的 `W` 和设置执行 `workflow.py run --resume`。程序校验已结束的阶段。部分模块拒绝覆写已存在的输出，正在重抽的模块会比对分批校验文件再继续。若某阶段留下不完整且无法复用的文件，保留旧目录，在新目录复算。单独省略历史对照时，可给运行、审计和比较命令加 `--skip-legacy`。

## 如何核验

原锁包含发现运行的耗时记录，复算后哈希可能变化。`workflow.py` 只在候选路径及顺序、检验总数、表型数和筛选计数与已提交版本完全一致时，才在本次工作区写入对应本次运行的副本。原始清单始终保留。[审计脚本](audit.py)检查 W20 角色、家庭交叉、日期、候选、分母、路径恒等式、校正、表格、图形和重抽样批次。直接检查第一次运行可执行下面两行。

~~~bash
old="$HOME/hpp_work/diet/experiments/hpp_multitrait_mediation_20261216"
W="$old" "$py" -B audit.py
~~~

在研究环境内将独立复算与第一次运行比较。该步骤需要两份私有工作目录都在。计算耗时和每次运行自己的选择锁另行处理。浮点比较容许绝对误差 1e-11 和相对误差 1e-8，绘图数字要求文件完全相同。比较涵盖两张筛选矩阵、各模块汇总、两套重新训练实验的全部 42 批结果。

~~~bash
W="$run" "$py" -B -u compare_runs.py "$old"
~~~

- `paper/` 提供六张主要汇总表、其他绘图数据和四张 PNG、SVG 图。基线表数据位于 `exploratory/characteristics.json`。两种分组结果不能相加当作一次新的验证。
- 两个筛查阶段分别在 `discovery/`、`prospective/` 内留存原始锁记录。同期和时间有序的固定复核见 `reserved/replication.json` 与 `outside/replication.json`。
- 追加分析在 `exploratory/`。原运行的 `body_refit/` 在汇总字段重名处中断，`body_refit_v2/` 为修复后从头重算的结果。两目录并存时审计程序逐元素比较两次的 22 批数组。新的独立运行只生成后者。
- `archive_results.py` 接受一个新的英文或数字标记，在当前研究目录内归档汇总、图表和体型约束重抽批次。归档仅供研究环境内部使用，不能用来恢复逐人缓存。
