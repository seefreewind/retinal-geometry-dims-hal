"""Auditable report, full test log, provenance snapshots and SHA256 inventory."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
import hashlib
import importlib.metadata
import platform
import subprocess
import argparse
import pandas as pd
from scipy.stats import spearmanr


def table(df):
    return df.to_markdown(index=False, floatfmt=".5g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-test-log", action="store_true", help="For figure-only QA revisions after a successful full test run")
    args = parser.parse_args()
    if args.reuse_test_log:
        log = (OUT/"step3_test_results.txt").read_text()
        if " passed" not in log or " failed" in log: raise RuntimeError("No successful reusable test log")
    else:
        test = subprocess.run([sys.executable, "-m", "pytest"], cwd=ROOT, capture_output=True, text=True)
        (OUT/"step3_test_results.txt").write_text(test.stdout+test.stderr)
        print(test.stdout+test.stderr)
        if test.returncode: raise RuntimeError("Final tests failed")
    gate = json.loads((OUT/"step3_gate3a.json").read_text())
    params = pd.read_csv(OUT/"step3_cohort_params.csv")
    h1 = pd.read_csv(OUT/"step3_h1_summary.csv")
    h1test = pd.read_csv(OUT/"step3_h1_variance_tests.csv")
    h2 = pd.read_csv(OUT/"step3_h2_group_summary.csv")
    h2test = pd.read_csv(OUT/"step3_h2_tests.csv")
    sobol = pd.read_csv(OUT/"step3_sobol_indices.csv")
    ranks = pd.read_csv(OUT/"step3_sobol_shape_rankings.csv")
    layout = pd.read_csv(OUT/"step3_layout_sensitivity.csv")
    resolution = pd.read_csv(OUT/"step3_extended_resolution_audit.csv")
    benchmark = pd.read_csv(OUT/"step3_grid_convergence.csv")
    execution = json.loads((OUT/"step3_cohort_execution.json").read_text())
    gsa = json.loads((OUT/"step3_sobol_execution.json").read_text())
    aggregate = pd.read_csv(OUT/"step3_eye_aggregates.csv")
    raw = pd.read_csv(OUT/"step3_cohort_optical_results.csv")
    core_metrics = ["F_myopic", "delta_F_myopic", "F_moderate", "F_excessive", "delta_MTF_rel", "delta_D_mean", "flip_to_myopic"]
    core = h2[(h2.grouping == "rpr_group") & h2.group.isin(["hyperopic", "myopic"]) & h2.metric.isin(core_metrics)]
    pivot = core.pivot(index=["aggregate", "lens", "group", "n"], columns="metric", values="mean").reset_index()
    write_csv(OUT/"step3_h2_core_table.csv", pivot.to_dict("records"))
    h1core = h1[h1.metric.isin(["D_mean_total", "delta_D_mean", "F_myopic", "delta_F_myopic", "MTF_band", "delta_MTF_rel"])]
    write_csv(OUT/"step3_h1_core_table.csv", h1core.to_dict("records"))
    # Shape-tertile stability: groups contain distinct eyes, unlike paired lenses.
    from scipy import stats
    tests = []
    for scenario in ["peripheral", "reading"]:
        for lens in ["DIMS", "HAL"]:
            d = aggregate[(aggregate["aggregate"] == scenario) & (aggregate.lens == lens)]
            for metric in ["D_mean_total", "F_myopic", "delta_F_myopic", "MTF_band", "delta_MTF_rel"]:
                groups = [g[metric].to_numpy() for _, g in d.groupby("shape_tertile")]
                tests.append(dict(aggregate=scenario, lens=lens, metric=metric,
                                  kruskal_p=float(stats.kruskal(*groups).pvalue),
                                  levene_between_tertiles_p=float(stats.levene(*groups, center="median").pvalue)))
    write_csv(OUT/"step3_tertile_stability_tests.csv", tests)
    # Document actual conditional semiaxis covariance, not an invented vertex SD.
    covariance = np.array([[1.82,.56,.42,.81],[.56,.36,.19,.18],[.42,.19,.24,.16],[.81,.18,.16,.48]])
    conditional = covariance[1:, 1:]-np.outer(covariance[1:, 0], covariance[0, 1:])/covariance[0, 0]
    mean = np.array([11.89,11.66,10.55])+covariance[1:,0]/1.82*(23.92-23.85)
    jacobian = np.array([2*mean[0]/mean[2], 0., -mean[0]**2/mean[2]**2])
    literature = dict(reference="van Dam et al. arXiv:2610.26544 Supplement S2", AL_mm=23.92,
                      conditional_semiaxis_SD_mm=np.sqrt(np.diag(conditional)).tolist(),
                      delta_method_vertex_Rx_SD_mm=float(np.sqrt(jacobian@conditional@jacobian)),
                      current_rx_sd_mm=1., current_rx_sd_classification="explicit_modeling_prior_not_direct_pediatric_estimate")
    (OUT/"step3_literature_prior_audit.json").write_text(json.dumps(literature, indent=2))
    counts = params.rpr_group.value_counts().to_dict()
    c = benchmark.groupby("grid")[["seconds", "abs_error_D", "abs_error_MTF_band"]].agg({"seconds":"mean", "abs_error_D":"max", "abs_error_MTF_band":"max"}).reset_index()
    ext = resolution.groupby("grid")[["error_D", "error_MTF_band"]].max().reset_index()
    selected_h1 = h1core[h1core["aggregate"] == "peripheral"][["metric","lens","n","mean","sd","iqr","cv"]]
    selected_h1tests = h1test[h1test["aggregate"] == "peripheral"][["metric","sd_ratio_HAL_over_DIMS","sd_ratio_lo","sd_ratio_hi","pitman_morgan_p","pitman_morgan_holm_p","levene_p","SR_adjusted_SD_ratio"]]
    selected_h2 = pivot[pivot["aggregate"] == "peripheral"]
    h2effects = h2test[(h2test.grouping == "rpr_group") & (h2test["aggregate"] == "peripheral") & h2test.metric.isin(core_metrics)]
    h2effects = h2effects[["lens","metric","hyper_minus_myopic","difference_lo","difference_hi","cliffs_delta","kruskal_p","mann_whitney_p","mann_whitney_holm_p","spearman_rho"]]
    shapes = ranks.copy()
    for col in ["S1","ST","ST_lo","ST_hi"]: shapes[col] *= 100
    shapetable = shapes[["scenario","lens","metric","rank_ST","S1","ST","ST_lo","ST_hi"]]
    top = sobol[sobol.rank_ST == 1][["scenario","lens","metric","variable","S1","ST"]]
    group_s1 = sobol[sobol.variable.isin(["retinal_shape","retinal_tilt_deg"])].groupby(["scenario","lens","metric"])["S1"].sum().reset_index()
    write_csv(OUT/"step3_retinal_main_effect_group.csv", group_s1.to_dict("records"))
    violations_sum = sobol.groupby(["scenario","lens","metric"]).sum_S1.first()
    violations = int(sobol.ST_below_S1.sum())
    subset0 = raw[(raw.layout == "default") & (raw.scenario == "distance") & (raw.field_deg == 0) & (raw.lens == "SV")]
    far_shape_corr = spearmanr(params.shape_ratio, params.bare_rpr25_D)
    layout_h1 = int(layout.H1_direction_same.sum())
    layout_h2 = int(layout.H2_direction_same.sum())
    reading_h1 = h1core[h1core["aggregate"] == "reading"][["metric","lens","mean","sd","iqr","cv"]]
    text = f'''# Step 3 分析与审计报告

## 1. 执行结论与门禁状态

完成 300 眼、5400 个主眼-镜片-工况记录，另完成 30 眼的 180 个原表 HAL 记录。
最终生产网格为 {gate['production_grid']}×{gate['production_grid']}，每眼独立进行 4 mm、6–15 cpd 最佳 MTF 验配。
队列使用 {execution['workers']} 个进程，正式运行 {execution['wall_seconds']:.1f} 秒。
Sobol 最终基础样本 {gsa['base_n']}，7 维独立输入，{gsa['evaluations']} 个物理输入点；每点 3 镜片×2 工况。
使用 {gsa['workers']} 个进程，最终运行 {gsa['wall_seconds']:.1f} 秒；相同物理输入复用先前直接光学计算缓存，未使用代理模型。
随机种子固定为 20261210。最终 pytest 全文见 `outputs/step3_test_results.txt`。

**不能宣布所有严格 Gate 3 条件均无条件通过。**
网格/几何/历史与新增单元测试通过；但严格多色排序并非全部不变，有限样本 Sobol 原始点估计也不保证逐项满足理论不等式。
这些失败/不确定性保留，不通过改先验、删除眼、裁剪指数或重排镜片来掩盖。

## 2. 解剖椭球与先验

新增 `EllipsoidRetina(ax,ay,az,theta_nt)`，严格采用 Rx=ax²/az、Ry=ay²/az、Qx=(ax/az)²−1、Qy=(ay/az)²−1。
倾角是绕锚定后极点的三维椭球旋转，非对矢高简单加一条直线。
固定 ax=ay=12 mm、仅将 az 从 10 拉长到 14 mm 的新增测试，证实 Rx、Qx 递减且 20°/30° 裸眼 RPR 严格向远视方向变化。
历史固定 R 改 Q 的测试是另一种形变，完整保留；不把两种实验混作同一个“变陡”。

这是**文献启发、含显式建模先验的虚拟队列**，不是从已验证的儿童联合概率分布抽样。
SR 为用户指定的 Uniform(-6,-1) 分层设计，不代表临床患病率。
Atchison 2006 的四个均值系数按用户给定式实现；文献身份已核验，但本次没有独立读取到原表来逐项验证系数，因此 YAML 明确标为 user_supplied_relation。
Rx SD=1 mm、Q SD=0.25、相关系数 0.65、各向异性及倾角分布均为 explicit_modeling_prior。
只按解剖边界重抽，未按 RPR、镜片剂量、H1/H2 结果重抽。
共发生 {int(params.anatomical_resamples.sum())} 次解剖重抽，SR 分层保留。

Kneepkens 2023 DOI 10.1167/iovs.64.15.41 的原摘要报告：10 岁儿童 77.1% 总体 Oblate，近视眼中 47.4% Prolate。
本队列 Prolate 比例为 {100*float(np.mean(params.shape_ratio>1)):.2f}%，没有把这个外部比例硬设成抽样配额。
拟合后半轴用于后眼段椭球，不声称整个前眼球也沿该椭球延伸。

### van Dam 2026 全文核验纠正

已获取 arXiv:2610.26544 全文及 Supplement S2。其样本是 94 位成人、年龄中位数 63.2 岁、61 眼为人工晶状体眼，不能无条件当儿童先验。
其 AL=23.92 mm 示例的条件半轴 SD 为 0.43/0.38/0.35 mm，**不是直接报告“顶点曲率 SD 0.7–1.2 mm”**。
S2 完整均值及协方差已写入 YAML；按其协方差推导的条件半轴 SD 为 {literature['conditional_semiaxis_SD_mm']} mm。
再用 Rx=ax²/az 的 delta method 得到顶点曲率 SD 约 {literature['delta_method_vertex_Rx_SD_mm']:.3f} mm，这是本次推导值、不是原文直接报告值。
主实验仍保留预先声明的宽先验，不能用本报告的模拟 p 值冒充真实儿童临床证据。

### RPR 分层定义

主分层使用**固定 +25° 裸眼 RPR**，阈值 ±0.50 D：{counts}。
双侧平均可能抵消倾角造成的鼻颞不对称，因此另存 `bare_rpr25_bilateral_D`，没有用双侧均值替代主分层。
SV 载片 +25°−0° 分层作为完整敏感性分析另存，不能把裸眼和载片基线混名。
分层定义在治疗结局计算前确定；形态与基线 RPR 的 Spearman rho={far_shape_corr.statistic:.4f}，并非每只眼都满足一个二元形态标签。
固定 +30° 裸眼 RPR 范围 {params.bare_rpr30_D.min():.3f} 至 {params.bare_rpr30_D.max():.3f} D。
没有将范围裁切为 -1.5 至 +3 D。

## 3. Gate 3a：精度、性能和多色光

### 名义 4 mm 基准

{table(c)}

名义基准最快合格网格是 97；但队列尾部及 GSA 大瞳孔/佩戴边界的扩展门禁结果为：

{table(ext)}

因此正式实验采用 129，而不是只看名义基准后直接用 97。
扩展检查覆盖 6 个队列尾部眼以及 8 个 GSA 组合边界，对比 257 网格。
真实光线若错过眼内曲面或被全反射则显式标记为 vignetted，透过能量为零，不用虚构交点维持运行。
正常 4 mm 基准的历史 58 项测试仍通过。

### 个体化配镜

每眼独立最大化 6–15 cpd MTF，并将该眼同一后半径赋给三种设计。
独立局部 through-focus 扫描的最大剩余试镜位置为 {params.focus_trial_residual_D.abs().max():.3f} D；扫描步长 0.025 D。
300 眼 SV0 平均离焦范围 [{subset0.D_mean_total.min():.4f}, {subset0.D_mean_total.max():.4f}] D，MTF_band 范围 [{subset0.MTF_band.min():.4f}, {subset0.MTF_band.max():.4f}]。

### 三波长核验

486.1/555.0/656.3 nm，权重 0.18/0.68/0.14。
眼介质采用基于 Navarro Abbe 数的两项 Cauchy 色散，聚碳酸酯使用 Sultanova Sellmeier 色散；各折射率锚定于 Step 2b 的 555 nm 数值，几何和处方不按波长重配。
按同一角坐标重采样后非相干叠加 PSF，使用共同 555 nm 参考球且保留色差 tilt，不通过每色各自居中消掉 TCA。
该色散模型仍是锚定近似，不是验证过的个体多色眼模型。

总体 Spearman rho={gate['spectral_spearman']:.5f}；最大绝对 MTF_band 偏差 {gate['spectral_max_abs_bias']:.5f}。
严格镜片排序一致率 {100*gate['spectral_rank_agreement']:.2f}%，**严格排序门禁未完全通过**。
单色差异大于 0.01 的 {gate['resolved_rank_comparisons']} 个可分辨比较，一致率 {100*gate['resolved_rank_agreement_at_0.01']:.1f}%；小差异反转仍保留原始表格，不重新命名为严格通过。
主要反转位于 Prolate 的 15° 低差异工况。300 眼主实验因此应解释为有多色敏感性边界的单色实验。

## 4. 指标与统计单位

MTF_band 为径向 MTF 在 3–12 cpd 的梯形积分除以 9 cpd；不以单个 OTF 谷值代替整体对比度。
DeltaF=F_lens−F_SV；DeltaD=D_lens−D_SV；DeltaMTF_rel=(MTF_SV−MTF_lens)/MTF_SV，可为负，不裁剪。
适度窗为 -4≤D<-0.5，过度窗为 D<-4，两者之和等于 F_myopic。
逐光线符号翻转在共同有效入口光线集合上计算，另报每工况均值的符号翻转率。

每眼的主周边综合量是四个视场 -25/-15/+15/+25 的等权平均；阅读单独分析。
统计单位为眼，所有镜片保持配对，不能把 4 个视场当 4 只独立眼。
Bootstrap 2000 次，以眼为单位成对重采样；H2 不同 RPR 组之间按独立眼重采样。
CV 定义为 SD/abs(mean)，接近零均值时不稳健，不能单独用 CV 判断鲁棒性。
Pitman–Morgan 是正态理论配对方差检验，原始正态性检查保留；非正态指标以配对 bootstrap 区间为主要不确定性描述。
Levene 仅为用户要求的次要诊断：其通常独立组假设不满足同眼镜片配对，不将其 p 值当唯一证据。
H1 的 Pitman–Morgan p 使用 Holm 校正。H2 同时报告 KW、Mann–Whitney、Cliff delta、Spearman 和 Holm 校正。

## 5. H1：HAL 是否普遍比 DIMS 鲁棒？

### 主周边综合量

{table(selected_h1)}

配对方差与 SD 比值（HAL/DIMS）及其 95% CI：

{table(selected_h1tests)}

**H1 不是所有指标、所有工况均成立。**
周边净 DeltaF 和 MTF_band 的 SD 较低；绝对 F 的 SD 比值接近 1。
周边 DeltaD 的 SD 反而较高，不能只挑支持 HAL 的指标。
SR 调整后的 SD 比值单独列出，说明总体人群离散度与给定 SR 的形态离散度不是同一个估计对象。
形态三分位的均值/SD/IQR/CV 及组间检验另见 `step3_shape_tertile_summary.csv` 和 `step3_tertile_stability_tests.csv`。

### 阅读工况

{table(reading_h1)}

阅读的 HAL 净 DeltaF 离散度更大，而 MTF_band 离散度更低，进一步反对“统一的 HAL 鲁棒性优势”说法。

## 6. H2：绝对剂量、净增量与动态范围

Zhang et al. 2022 (10.3390/jcm11092294) 的摘要支持“基线远视性 RPR 的 DIMS 临床效果更好”的关联。
未唯一核验到用户提及的 Zhang 2026 对应论文，因此不编造该引用。
本研究没有轴长增长、临床疗效或生长反馈模型，不能声称复现/证明临床效应。

### 主周边综合指标：远视性与近视性基线组

{table(selected_h2)}

### 效应量与检验

{table(h2effects)}

同侧 +25° 与阅读的相同表格见 `step3_h2_core_table.csv`，近零组和 SV 载片分组敏感性见完整 group_summary/test 文件。
绝对剂量与净增量可能给出不同顺序；适度/过度窗描述动态范围，不能直接给两窗赋予已知生物学权重。
四视场平均会降低单侧鼻颞差异，故同侧结果与综合结果必须区分。

## 7. HAL 原表布局敏感性

子样本 n=30，按三类裸眼 RPR 各取 10 眼，固定种子，处方和其他参数不变。
16 个主指标/工况比较中，H1 SD 比值方向保持 {layout_h1}/16，H2 远视组减近视组的方向保持 {layout_h2}/16。

{table(layout)}

不能声称所有 H2 方向都毫无变化：阅读适度窗的极小组间差值出现反转。
这支持主要比较对小几何修正较稳定，但不支持任意微弱效应都稳定的更强结论。

## 8. Sobol：谁解释了多少方差？

固定 -3 D 近轴目标，在名义 4 mm、12 mm 镜眼距独立标定一次 SV；扰动佩戴位置时不重新验光，以免把真实佩戴效应消掉。
7 个输入独立均匀分布，范围为：

```json
{json.dumps(gsa['bounds'], indent=2)}
```

形态因子固定赤道宽度、改变 az/ax，覆盖主队列先验的 2.5–97.5 百分位；各向异性未作为第八个自由因子。
远距 20° 的调节滞后无作用，其 Sobol 指数严格为零；不是向无限远人为施加近距调节。
各工况单独给指数，不将阅读和周边简单混成一个难解释的总分。

### 轴向形态因子的排名及贡献（百分比）

{table(shapetable)}

### 每个输出的最大总阶因子

{table(top)}

**周边 20° 平均离焦：形态因子总阶约 15–16%，排第 2；NT 倾角排第 1。**
若把 NT 倾角也计入视网膜几何，两个因子的一阶贡献可以相加；此分组结果另存 `step3_retinal_main_effect_group.csv`。
不能把两个总阶直接相加当作互不重叠的方差比例，因为总阶含交互。
阅读的轴向形态因子总阶小于 0.001%，主要由下视、滞后和佩戴因素解释。
这是指定独立均匀输入空间中的结果，不是对真实儿童人群所有光学变异的通用方差分摊。

### 有限样本约束与收敛

最终基础样本从 128 扩展至 {gsa['base_n']}；128 的原始结果归档为 pilot128 文件。
原始输出中仍有 {int((violations_sum>1).sum())}/16 组 sum(S1)>1，以及 {violations}/112 个 ST<S1。
sum(S1) 最大值 {violations_sum.max():.6f}。这些是有限样本方差估计，并未投影、裁剪或强迫满足理论边界。
因此不能声称“每个原始点估计都严格守恒”的硬门禁通过。
测试用已知 Ishigami 函数核对真值与理论不等式（对等阶项允许 1e-5 的估计误差）；实际实验同时报告 bootstrap CI 和 256→512 的指数漂移。
近零因子不应按小的负 S1 解释成负方差，也不应过度解读它们的第 6/7 名差别。

## 9. 图表、数据和复现

三个主图输出 PNG(600 dpi)、可编辑 PDF/SVG：

- `step3_cohort_distributions`：300 眼形态与 RPR、绝对剂量、净增量及对比度。
- `step3_rpr_stratification`：主分层的绝对/增量、适度/过度窗口与对比度调制；误差线为眼 bootstrap 95% CI。
- `step3_sobol_sensitivity`：原始 S1/ST 及 block-bootstrap 95% CI，未把总阶和一阶错误堆叠成总和。

图表为 Python/matplotlib 生成，颜色、字体和镜片编码一致，源数据为同名实验 CSV；没有修改原始光学输出以改善图形。
绘图尺寸支持缩放到双栏，文字保留可编辑。图中点是模型眼，不是临床受试者。

```bash
bash scripts/setup_environment.sh
# 激活脚本打印的环境后，限制每进程 BLAS 线程为 1：
python scripts/step3_gate3a.py
python scripts/step3_resolution_audit.py
python scripts/step3_virtual_cohort.py --workers 4
python scripts/step3_sobol_gsa.py --workers 8 --base-n 512
python scripts/step3_analyze.py
python scripts/step3_finalize.py
```

`step3_manifest.json` 对全部 Step 3 数据、图表、执行信息、配置、相关代码和本报告列出 SHA256。
清单不包含自身哈希，以避免自引用；日志、版本信息与局部检查点用途分开记录。
临时检查点是加速用确定性缓存，最终审计结果均位于项目 outputs 中。

## 10. 对论文结论的限制

1. 主队列不是经过真实儿童联合数据校准的分布；所有未测协方差先验已标注。
2. 仅改变后眼段及 AL，未生成与之联合的人群角膜、晶状体、瞳孔和真实佩戴习惯。
3. 单色结论有多色近似敏感性边界；严格镜片排序并非处处保持。
4. FFT 是标量、局部广义瞳孔模型，未用全非近轴矢量衍射验证大视场结果。
5. 对一个正弦方向/固定场定义的 GSA 分解强烈依赖输入范围；尤其 NT 倾角的单侧效应不应直接等同双侧平均的总体效应。
6. 光学统计关联不能证明临床疗效或视网膜生长机制；H1/H2 只能在本模型与先验下被支持、反对或限定。
'''
    report = ROOT/"docs/step3_analysis.md"
    report.write_text(text)
    environment = dict(python=sys.version, platform=platform.platform(), logical_cpus=os.cpu_count(),
                       package_versions={k: importlib.metadata.version(k) for k in ["numpy","scipy","matplotlib","pandas","pyyaml","pytest","optiland","visisipy"]})
    (OUT/"step3_environment.json").write_text(json.dumps(environment, indent=2))
    files = sorted(p for p in OUT.glob("step3_*") if p.is_file() and p.name != "step3_manifest.json")
    files += [report, ROOT/"configs/cohort.yaml", ROOT/"configs/lenses.yaml", ROOT/"configs/lenses_literal_table.yaml", ROOT/"requirements.txt"]
    files += sorted((ROOT/"src").rglob("*.py"))+sorted((ROOT/"scripts").glob("step3*.py"))+sorted((ROOT/"tests").glob("test_*.py"))
    entries = []
    for path in sorted(set(files)):
        content = path.read_bytes()
        entries.append(dict(path=str(path.relative_to(ROOT)), bytes=len(content), sha256=hashlib.sha256(content).hexdigest()))
    manifest = dict(algorithm="SHA256", seed=20261210, self_hash_excluded=True, files=entries)
    (OUT/"step3_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Report and manifest:", len(entries), "files")


if __name__ == "__main__": main()
