# 按 BMI 分组确定 NIPT 首次抽血孕周：精确最优分组

本仓库包含论文全部数字、表和图的重算代码与数据。研究对象是男胎孕妇，按孕妇 BMI 分组确定无创产前检测（NIPT）首次抽血的孕周，达标标准为 Y 染色体浓度 ≥ 4%。一条命令可全部重跑；种子固定、线性代数单线程，每次结果完全相同。

英文版见 `README.md`。

## 代码做了什么

1. **数据**（`nipt/data.py`）：读取 `data/nipt_male_fetus.xlsx`（267 名孕妇的 1,081 条记录）。同一孕妇同一天的记录取平均，得到 1,020 次检测。年龄、怀孕次数取第一条记录；分组用首次就诊的 BMI。所有划分都按孕妇。
2. **模型**（`nipt/model.py`）：改进的混合模型，在平方根尺度上建模，孕周取三次趋势，包含孕妇层面的随机截距、随时间衰减的个体偏离（指数协方差）和测量误差；分多因素（孕周、BMI、年龄、怀孕次数）和只用 BMI 两个版本。保留原混合模型（original mixed-effects model：原始尺度、随机截距、孕周线性）作对照。其他对照（`nipt/prediction.py`）包括总体均值、线性回归、随机森林和沿用上次的值。
3. **风险**（`nipt/risk.py`）：只用首次就诊的信息，算每名孕妇在孕周 t 抽一次血达到 4% 的概率；她的最早孕周 tᵢ 是这个概率首次达到目标 q 的孕周；按抽血早于或晚于 tᵢ 的程度计连续、单调的时间风险，参数 α = 1、β = 2、d = 2、γ = 0.3。
4. **分组**（`nipt/partition.py`）：孕妇按 BMI 排序后切成连续的组。各组推荐孕周是在组平均达标概率达到 q 的孕周（10～22 周，网格 0.05 周）中组风险最小的一周（论文报告的方案里都就是最早达到 q 的那一周）；目标是全体时间风险之和最小。约束有三条：每组至少 ⌈7.5% × 人数⌉ 人；推荐孕周随 BMI 不减，相邻组至少差 Δ = 1 周；切点只能落在不同的 BMI 值之间。动态规划求出精确最优解，并同时选出组数 K（风险最小，风险相同时取组数少的）；另有固定 K 的版本。BMI × 年龄矩阵另用一个动态规划求解，年龄分 1～3 组、BMI 分 1～4 组，各年龄组共用 BMI 切点。
5. **评价**（`nipt/evaluation.py`、`nipt/tables.py`）：按孕妇做 10 次 × 5 折交叉验证，种子 100～109。分组只在训练孕妇上选出，再用到测试孕妇上。测试孕妇的结果用两种回顾还原计算，一种是改进模型的个人曲线，一种是对她实测值的线性插值。指标包括推荐孕周时的实际达标率、实际时间风险、平均推荐孕周和 BMI ≥ 36 孕妇的达标率。对照方案有所有人统一一个孕周、不加 Δ 的 5 组、初步研究的五组方案（preliminary five-group schedule），以及照抄的已发表方案（Luo 等 2026、Ding 等 2026、Zhou & Li 2026）。比较差值时，每人先对 10 次重复取平均，再按孕妇重抽 5,000 次。另按孕妇重抽 200 次（模型重新拟合），考察组数、切点和推荐孕周的稳定性。
6. **敏感性**：改变风险参数、Δ、最小组规模和最早孕周 L；阈值取 3% 和 5%；目标达标率曲线取 q = 0.70～0.95。
7. **求解算法对比**（`nipt/heuristics.py`）：DE、SA（dual annealing）、PSO 在同一问题上比较，统一预算为 3 万次目标函数评估。每种算法两组参数、30 个种子，两种编码（只搜切点；切点和孕周一起搜，即初步研究的写法）。
8. **预测**（`nipt/prediction.py`）：在未见孕妇的真实检测上计算 R²、RMSE、MAE、Brier 和 AUC，分只用首次就诊信息、用此前检测两种信息条件，并按此前已有的检测次数分开报告；另做校准。
9. **首检加复检**（`nipt/redraw.py`）：比较只抽一次、每 1 周或每 2 周复检、按模型定时复检（p = 0.3、0.5、0.7）四类做法，到 22 周为止，统计每人抽血次数和拿到有效结果的孕周。
10. **影响因素**（`nipt/factors.py`）和**模型诊断**（`nipt/diagnostics.py`）。

## 目录

```
data/nipt_male_fetus.xlsx   输入数据（一个工作表，中文列名在 nipt/data.py 中映射）
nipt/                       程序包：config、data、model、risk、partition、evaluation、heuristics、prediction、
                            redraw、factors、diagnostics、tables、figures
scripts/run_all.py          命令行入口
tests/test_partition.py     动态规划与穷举对拍
results/                    原始结果（CSV，较大的明细为 .csv.gz；full_data_probs.npz）
results/tables/             论文用的排版表
figures/                    图（PDF 矢量 + 300 dpi PNG）
```

## 环境

Python 3.13，包的版本见 `requirements.txt`：numpy 2.2.6、scipy 1.16.3、scikit-learn 1.7.2、pandas 2.3.3、joblib 1.5.2、matplotlib 3.10.7、statsmodels 0.14.6、openpyxl 3.1.5。测试环境为 Windows 11，Intel Core Ultra 5 125H（14 核 18 线程），32 GB 内存。

```
python -m pip install -r requirements.txt
```

## 重跑

在仓库根目录下运行：

```
python scripts/run_all.py all                     # 全部步骤，约 19 分钟
python -m pytest tests -p no:cacheprovider        # 也可以：python tests/test_partition.py
```

也可以只跑部分步骤，按给出的顺序执行。例如快速检查（几秒，加上约 25 秒的测试）：

```
python scripts/run_all.py partition
python tests/test_partition.py
```

`--n-jobs N` 用来限制并行进程数，默认用全部核，结果和 N 无关。`scripts/run_all.py` 会设置 `OMP_NUM_THREADS=1`，让线性代数单线程运行，以保证结果逐位一致；每次运行只有求解算法的计时会变。

| 步骤 | 内容 | 主要输出（`results/`） | 用时* |
|---|---|---|---|
| `factors` | 影响因素（混合模型）及换算成浓度、达标概率 | `factors_*.csv` | 1 s |
| `predict` | 预测指标、按已有检测次数分开的指标、校准 | `prediction_metrics.csv`、`prediction_by_history.csv`、`calibration.csv`、`prediction_detail.csv.gz` | 18 s |
| `partition` | 全部孕妇上拟合模型、算达标概率并分组 | `full_data_probs.npz`、`full_data_plans.csv` | 2 s |
| `cv` | 分组方案和对照方案的交叉验证 | `cv_detail.csv.gz`、`cv_fold_plans.csv` | 13 s |
| `bootstrap` | 按孕妇重抽 200 次，重新选组数和分组 | `bootstrap_plans.csv` | 43 s |
| `sensitivity` | 风险参数、Δ、最小组规模、L 的敏感性 | `sensitivity.csv` | 23 s |
| `threshold` | 阈值 3%、5%（全部孕妇和交叉验证） | `threshold_*.csv*` | 51 s |
| `target` | 目标达标率曲线 q = 0.70～0.95；已发表方案在全部孕妇上的结果 | `target_curve.csv`、`literature_full_data.csv` | 34 s |
| `solvers` | 动态规划与 DE、SA、PSO 对比 | `solvers_dp.csv`、`solvers_heuristics.csv` | 12 min |
| `redraw` | 首检加复检 | `redraw_detail.csv.gz` | 51 s |
| `agematrix` | BMI × 年龄矩阵（全部孕妇、交叉验证、重抽） | `age_matrix_*.csv*` | 2.8 min |
| `diagnostics` | 残差诊断、结构比较（AIC、BIC） | `diagnostics_*.csv` | 2 s |
| `tables` | 排版表 | `tables/*.csv` | 4 s |
| `figures` | 图 | `../figures/*.pdf`、`*.png` | 5 s |

\* 在上述机器上用 18 个进程完整跑一次的实际用时。`sensitivity`、`target`、`solvers`、`agematrix`、`tables`、`figures` 依赖 `partition` 生成的 `full_data_probs.npz`；`tables` 和 `figures` 依赖其余全部步骤。

## 结果在论文中的位置

| 论文内容 | 表（`results/tables/`） | 图（`figures/`） |
|---|---|---|
| 影响因素 | `factors.csv`、`factors_conversion.csv` | |
| 模型诊断（原混合模型与改进混合模型） | 原始结果：`diagnostics_metrics.csv`、`diagnostics_structures.csv` | `diagnostics` |
| 两种信息条件下的预测 | `prediction_metrics.csv`、`prediction_by_history.csv` | `prediction_by_history`、`calibration` |
| 分组与推荐孕周（单因素、多因素） | `groups_bmi.csv`、`groups_multi.csv` | `grouping` |
| 组数怎么定、稳定性 | `risk_by_K_wide.csv`（`risk_by_K.csv`）、`K_stability.csv`、`bootstrap_intervals.csv` | |
| 未见孕妇上是否达到目标达标率 | `target_met.csv` | |
| 与统一孕周、已发表方案比较 | `grouping_effect_80.csv`、`grouping_effect_differences_80.csv`（90% 见 `*_90.csv`） | `target_curve` |
| 求解算法对比 | `solvers_main.csv`（`solvers_five_groups.csv`、`solvers_other_settings.csv`） | `solver_convergence` |
| 敏感性、阈值、目标达标率曲线 | `sensitivity_multi_80.csv`（`sensitivity.csv`）、`thresholds_short.csv`（`thresholds.csv`）、`target_curve.csv` | |
| 首检加复检 | `redraw_main.csv`（`redraw.csv`、`redraw_differences.csv`） | `redraw` |
| BMI × 年龄矩阵 | `age_matrix_80.csv`、`age_matrix_test.csv`（`age_matrix_90.csv`、`age_matrix_risk_by_K.csv`） | |

表中“curve / interp”指两种回顾还原，“pp”指百分点；区间都是按孕妇重抽得到的 95% 百分位区间。

## 种子

| 用途 | 种子 |
|---|---|
| 交叉验证分折（10 次 × 5 折，按孕妇） | 100～109 |
| 第 j 次重抽（j = 0～199） | 1000 + j |
| 随机森林 | 0 |
| 复检模拟中还原路径（第 r 次重复、第 k 折） | 1000 r + k |
| 启发式求解算法 | 1～30 |
| 汇总表中的重抽区间 | 1 |

## 许可

暂未附许可文件，由作者决定。
