# 研究代码的整体验证与复算

[父目录说明](../README.md)给出原工作流和相邻项目依赖。三个扩展在主工作流完成后提出，保留各自分析前的方案。下列命令在父目录执行。只在有权访问数据的研究环境运行真实分析。版本库中不放入运行产物。

| 内容 | 实现 | 每个私有工作区内的主要结果 |
|---|---|---|
| 原表型筛查、复核、时间分析和对照 | [工作流](../workflow.py) | `paper/` 与各分析目录 |
| 训练拟合同等的 200 个参照与个体变化 | [方案](../specificity/README.md) | `specificity/summary.json` |
| 八项共同样本名次和全部有符号对比 | [方案](../panel_ranks/README.md) | `panel_ranks/estimates.json` |
| 较早的 BMI 和腰围与首次 DXA 的比较 | [方案](../prior_dxa/README.md) | `prior_dxa/estimates.json` |

## 代码与模拟测试

`check_bundle.py` 逐个校验主目录和四个子目录的 Python、Markdown 和 JSON 文件。校验程序本身另给指纹。它不改动任何已封存的上游脚本。离线测试需要父目录列明的软件包，不读参与者资料。单独省略 `--tests` 时只检查代码。用和原提交一致的 LF 换行检出。

~~~bash
python -B replay/check_bundle.py --tests
~~~

## 从头生成结果

下面命令使用一个新目录和一个新的归档名称，运行中任何一步失败会停止这组命令。原先的缓存和归档保持不变。复算时也保留单独的历史 CGM 对照。主程序可能耗时数十分钟。父目录的 `--resume` 仅用来恢复已记录的主工作流。

~~~bash
py="$HOME/miniconda/envs/pheno/bin/python"
stamp="$(date +%Y%m%d%H%M%S)"
run="$HOME/hpp_work/diet/experiments/hpp_multitrait_mediation_20261216_${stamp}"
(
  set -e
  umask 077
  export W="$run"
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  "$py" -B replay/check_bundle.py --tests
  "$py" -B -u workflow.py run
  "$py" -B -u specificity/specificity.py
  "$py" -B specificity/support.py --archive "$stamp"
  "$py" -B -u panel_ranks/ranks.py --archive "$stamp"
  "$py" -B -u prior_dxa/earlier.py --archive "$stamp"
  "$py" -B archive_results.py "$stamp"
  "$py" -B replay/check_bundle.py --archives "$stamp" "$stamp"
)
~~~

## 比较两个工作区

下列命令针对本次首次开发目录及独立复算目录。比较其他两套结果时将 old 和 run 设为相应路径。归档校验的第一个参数是主归档标记，第二个参数是三个扩展的标记。校验会逐个读取研究目录中的归档，确认成员和私有工作区中的对应文件相同。

~~~bash
old="$HOME/hpp_work/diet/experiments/hpp_multitrait_mediation_20261216"
run="${old}_replay01"
W="$old" "$py" -B replay/check_bundle.py --archives extended first
W="$run" "$py" -B replay/check_bundle.py --compare "$old" --archives replay01 replay01
~~~

主比较要求版本、选择与判定一致，浮点数容许绝对误差 1e-11、相对误差 1e-8。核对全部正式汇总、两张筛查矩阵、12 个论文数据文件和两组重新训练的 42 批数组。三个扩展还检查完整汇总，并列出文件是否逐字节相同。重复运行同一数据用于核对计算，不能算作额外的独立验证。

## 核对首次目录中的两份日记误差结果

从空目录运行主流程生成 `exploratory/diary_checked.json`。首次开发目录另有早期 `diary.json`，对应版本给仅含截距的测试用例构建设计矩阵时没有单独分支。现版增加仅截距分支，并另存为新文件。正式队列的回归均包含多项协变量。审计和论文表均使用后者。两个清洁复算目录仍按[父目录说明](../README.md)直接执行 `compare_runs.py`。

核对保留两份日记结果的首次开发目录时，从父目录运行下列命令。脚本要求唯一的文件清单差异正好是旧日记结果，旧脚本与两套新脚本均匹配各自源码指纹，并对旧结果与两份现版结果的所有估计进行比较。以上均通过后，在新工作区下临时建立只包含正式文件的链接视图，调用原版核对程序。原始目录与清单保持不变。链接视图在程序退出时清理。复核在研究环境的 Linux 私有工作目录运行。

~~~bash
W="$run" "$py" -B replay/compare_initial.py "$old"
~~~
