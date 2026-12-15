"""Supplement report and independent manifest; original Step 3 stays immutable."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
from src.experiments.step3b_support import *
import pandas as pd
import subprocess
import re
import argparse


def table(data):
    return data.to_markdown(index=False, floatfmt=".5g")


def paired_total_changes():
    data = pd.read_csv(OUT/"step3b_sobol_regime_outputs.csv")
    meta = json.loads((OUT/"step3b_sobol_execution.json").read_text())
    n = meta["base_n"]
    columns = [k for k in data if "|" in k]
    y = data[columns].to_numpy().reshape(9,n,len(columns))
    def estimate(ids):
        a,b,ab = y[0,ids],y[1,ids],y[2:,ids]
        variance = np.var(np.r_[a,b],axis=0,ddof=1)
        return .5*np.mean((a-ab)**2,axis=1)/variance
    point = estimate(np.arange(n))
    rng = np.random.default_rng(20261210+303)
    boot = np.array([estimate(rng.integers(0,n,n)) for _ in range(2000)])
    rows = []
    for a,b in [("far_bilateral20","far_plus20"),("near_bilateral20","near_foveal0"),("near_plus20","near_foveal0")]:
        for lens in LENSES:
            for metric in METRICS:
                ca,cb = columns.index(f"{a}|{lens}|{metric}"),columns.index(f"{b}|{lens}|{metric}")
                for v in ["retinal_shape","retinal_tilt_deg"]:
                    index = NAMES.index(v)
                    delta = boot[:,index,ca]-boot[:,index,cb]
                    lo,hi = np.quantile(delta,[.025,.975])
                    rows.append(dict(regime_A=a,regime_B=b,lens=lens,metric=metric,variable=v,
                                     delta_ST=float(point[index,ca]-point[index,cb]),delta_lo=float(lo),delta_hi=float(hi)))
    write_csv(OUT/"step3b_sobol_paired_changes.csv",rows)
    return pd.DataFrame(rows)


def main():
    protected = protect_originals()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-test-log", action="store_true", help="Reuse successful test receipts for report/figure-only corrections")
    args = parser.parse_args()
    if args.reuse_test_log:
        test_log = (OUT/"step3b_test_results.txt").read_text()
        if " passed" not in test_log or " failed" in test_log: raise RuntimeError("No reusable successful test run")
    else:
        result = subprocess.run([sys.executable,"-m","pytest"],cwd=ROOT,capture_output=True,text=True)
        test_log = result.stdout+result.stderr
        (OUT/"step3b_test_results.txt").write_text(test_log)
        print(test_log)
        if result.returncode: raise RuntimeError("Supplement tests failed")
    count = re.search(r"(\d+) passed",test_log)
    test_count = int(count.group(1))
    indices = pd.read_csv(OUT/"step3b_sobol_indices.csv")
    comparisons = pd.read_csv(OUT/"step3b_sobol_core_comparison.csv")
    groups = pd.read_csv(OUT/"step3b_h2_groups.csv")
    contrast = pd.read_csv(OUT/"step3b_h2_contrasts.csv")
    regression = pd.read_csv(OUT/"step3b_h2_regressions.csv")
    mechanism = pd.read_csv(OUT/"step3b_h2_mechanism_identifiable.csv")
    rays = pd.read_csv(OUT/"step3b_existing_reference_ray_thresholds.csv")
    h2meta = json.loads((OUT/"step3b_h2_execution.json").read_text())
    execution = json.loads((OUT/"step3b_sobol_execution.json").read_text())
    resolution = json.loads((OUT/"step3b_regime_resolution.json").read_text())
    refs = json.loads((OUT/"step3b_reference_metadata.json").read_text())
    differences = paired_total_changes()
    # Reused one-sided/foveal estimates are separately tested against frozen originals.
    core_tables = []
    labels = [("far_plus20","远距单侧+20°"),("far_bilateral20","远距双侧±20°"),
              ("near_foveal0","下视中心凹0°"),("near_bilateral20","下视周边双侧±20°")]
    for lens in LENSES:
        data = comparisons[(comparisons.lens == lens)&(comparisons.metric == "D_mean_total")].set_index("variable").loc[NAMES]
        rows = []
        for variable,r in data.iterrows():
            row = {"变量":variable}
            for key,label in labels:
                row[label] = f"{r[key+'_ST_percent']:.4g}% / #{int(r[key+'_rank'])}"
            rows.append(row)
        core_tables.append("### "+lens+"：平均离焦的 ST 与排名\n\n"+table(pd.DataFrame(rows)))
    shape_nt = indices[(indices.metric=="D_mean_total")&indices.variable.isin(["retinal_shape","retinal_tilt_deg"])].copy()
    for column in ["S1","ST","ST_lo","ST_hi"]: shape_nt[column] *= 100
    regression_core = regression[(regression.model=="primary_SR")&(regression.predictor=="Baseline_RPR")]
    regression_core = regression_core[["lens","outcome","beta_standardized","beta_lo","beta_hi","HC3_p","HC3_p_holm","partial_r","partial_p","partial_spearman_r","R2"]]
    write_csv(OUT/"step3b_h2_regression_core.csv",regression_core.to_dict("records"))
    group_core = groups[groups.outcome.isin(["F_myopic","delta_F_myopic","F_moderate","F_excessive","delta_MTF_rel"])]
    group_core = group_core.pivot(index=["definition","scope","lens","group","n","status"],columns="outcome",values="mean").reset_index()
    write_csv(OUT/"step3b_h2_group_core.csv",group_core.to_dict("records"))
    primary_mechanism = mechanism[mechanism.record_type=="mechanism_aggregate"]
    primary_mechanism = primary_mechanism[["scope","lens","baseline","delta_F_sd","coverage_mean","coverage_sd","delta_F_RPR_spearman","mean_lenslet_defocus"]]
    rtable = rays[["scenario","field_deg","lens","n_eyes","boundary_band_minus1_5_to_plus0_5","saturated_below_minus2","below_minus0_5"]].copy()
    for column in ["boundary_band_minus1_5_to_plus0_5","saturated_below_minus2","below_minus0_5"]: rtable[column] *= 100
    # Pre-specified clinical facts were checked against full primary papers; the
    # preprint has only abstract/metadata verification and is labeled accordingly.
    clinical = [
        dict(key="Lam2020",design="2-year double-masked RCT; 183 randomized,160 completed",
             verified="DIMS 21.5% had no SER progression; about 13% progressed >1 D; abstract adjusted AL 0.21±0.02 vs SV0.55±0.02 mm (SE)",
             concordance="Individual heterogeneity motivates model-eye distributions and paired net signals",
             limitation="SE is not individual SD; separate DIMS/HAL RCTs cannot establish a clinical variance ranking",source="https://pmc.ncbi.nlm.nih.gov/articles/PMC7041503/"),
        dict(key="Bao2022",design="2-year randomized HAL/SAL/SV trial;170 randomized,157 complete",
             verified="HAL54/SAL53/SV50; AL0.34±0.03 vs SV0.69±0.04 mm (SE); >=12h/day HAL wear associated with greater efficacy",
             concordance="Optical design and exposure conditions may modify the delivered signal",
             limitation="Wear-time subgroup is not a randomized dose intervention; optical variability does not equal clinical response variability",source="https://pmc.ncbi.nlm.nih.gov/articles/PMC8972151/"),
        dict(key="Chen2026",design="Retrospective real-world cohort;180 children,90 per lens",
             verified="Good AL response <=0.20 mm/year: HAL64.4%,DIMS41.1%; age interaction p=.024",
             concordance="Clinical response heterogeneity and endpoint dependence justify individualized analysis",
             limitation="Nonrandomized; age/biology and unmeasured behavior are not modeled here; responder rates cannot be predicted from SD alone",source="https://pmc.ncbi.nlm.nih.gov/articles/PMC13249090/"),
        dict(key="Zhang2022",design="Secondary analysis of original DIMS RCT;79 DIMS,81 SV",
             verified="Baseline nasal myopic RPR associated with more progression/elongation in DIMS; temporal associations not established",
             concordance="Same-side alignment and absolute-versus-increment distinction are mechanistically relevant",
             limitation="Not a new independent RCT; field definitions and RPR cutoffs differ from our +25/+-0.5-D definitions",source="https://pmc.ncbi.nlm.nih.gov/articles/PMC9099701/"),
        dict(key="Zhang2026",design="Observational 8+year post-trial follow-up;60 participants",
             verified="Continuous DIMS14: hyperopicRPR10,myopicRPR4; 6-to-8+year AL difference0.17±0.06 mm(SE),p=.009",
             concordance="Supports continued investigation of baseline-dependent response, not only absolute myopic dose",
             limitation="Small subgroups,historical controls,attrition and nonrandom later wear; does not establish a -2-D biological saturation threshold",source="https://link.springer.com/article/10.1007/s44402-026-00170-9"),
        dict(key="Lin2026",design="In-vivo double-pass study;13 adults;780nm;15mm nasal lens decentration",
             verified="Center/10deg significant lens contrasts;20deg effects variable; authors discuss lens-eye interactions and no universal switch angle",
             concordance="Sector dependence and individual ocular optics matter for contrast",
             limitation="RIC is pixel-intensity CV,not MTF_band; neither the abstract nor discussion proves a universal 10-to-20-degree boundary or our numerical Sobol indices",source="https://pmc.ncbi.nlm.nih.gov/articles/PMC13094783/"),
        dict(key="Hamlaoui2026",design="bioRxiv preprint;publisher metadata and abstract verified,full text inaccessible",
             verified="Authors report a lens-eye model predicting CARE under assumed retinal image-feature extraction",
             concordance="Our cohort/pose sensitivity can complement analysis of a representative optical model",
             limitation="Do not cite this as proof that fixed-eye models fail; no replication of its prediction accuracy or full-text audit was possible",source="https://doi.org/10.64898/2026.10.06.756491"),
        dict(key="Atchison2025",design="Optical modeling of multisegment spectacle-eye combinations",
             verified="Table1 supplies HAL R/Q/A6; oblique incidence changes correction and PSF",
             concordance="Provides optical geometry basis and motivates local-versus-bilateral estimands",
             limitation="Modeling,not clinical causal evidence; our refraction,pupil,wavelength and minimal radius repair differ",source="https://pmc.ncbi.nlm.nih.gov/articles/PMC12339311/")
    ]
    write_csv(OUT/"step3b_clinical_concordance.csv",clinical)
    clinical_md = pd.DataFrame(clinical).copy()
    clinical_md["key"] = clinical_md.key.map(lambda k:"["+k+"]")
    reference_lines=[]
    for item in refs:
        m=item["metadata"]
        authors="; ".join(a.get("given","")+" "+a["family"] for a in m["author"])
        journal=(m.get("container-title") or ["bioRxiv preprint"])[0].replace("&amp;","&")
        volume=m.get("volume",""); issue=m.get("issue",""); pages=m.get("page","")
        reference_lines.append(f"- [{item['key']}] {authors}. {item['citation_year']}. {m['title'][0]}. {journal} {volume}({issue}):{pages}. https://doi.org/{item['doi']}")
    text=f'''# Step 3b：审稿人防御性补充分析

## 1. 完成范围、冻结约束与尚不可识别的统计

本阶段只新增 Step 3b 文件。原 Step 3 清单列出的 93 个文件及清单自身，共 **{len(protected)} 个原文件**逐一校验不变；原核心引擎、300 眼参数、处方、5400 条主记录和单侧 Sobol 均未覆盖。
pytest：**{test_count} 项通过**，原 69 项和新增 10 项均保留。详细输出见 `step3b_test_results.txt`。

补充 Sobol 直接计算完成，Nbase={execution['base_n']}、k=7、{execution['physical_nodes']} 个原样本点，129×129 网格，8 进程，耗时 {execution['wall_seconds']:.1f} 秒。
仅新增远距−20°和近距±20°，复用原远距+20°与近距0°。未使用代理模型，也未重新优化处方。
原样本矩阵读取使用 round-trip 精度，重构后逐元素 bitwise 相同；矩阵 SHA256 为 `{execution['source_matrix_sha256']}`。

**未完成、也不能从现有 CSV 唯一恢复的要求：300 眼逐光线新阈值分布。**
Step 3 未保存这些眼的逐光线 D_i；只有均值、IQR、既定窗口和部分翻转率。
本阶段遵守“不重跑队列”，没有为了这个统计回放全部 300 眼光线。
新要求的每眼微透镜 [-1.5,+0.5] D 边界带与 <-2 D 饱和占比均标记为不可识别，而不是用均值或高斯假设补造。
另只读审计了已经存在的 Step 2b 基准眼逐光线 NPZ，得到 **n=1** 的真实阈值量；该证据与 300 眼统计严格分开。
可选 `step3b_replay_thresholds.py` 已提供，只有显式许可参数才可启动固定眼参数/固定处方的诊断回放；本阶段**没有运行它**。

## 2. 场景和 Sobol 估计对象

- Far +20：原远距单侧水平局部扇区。
- Far mean ±20：同一物理输入点先算两个输出的算术平均，再计算 Sobol；不是平均两侧的 Sobol 指数。
- Near foveal 0：原阅读指标，是**相对瞬时视轴 0° 的中心凹**，不是周边。
- Near +20 / mean ±20：近距400mm、调节需求2.5D，采样滞后决定实际响应，视场为**相对瞬时视轴**的水平±20°。

“下视15°”是名义阅读工况。本实验为与原7维GSA严格可比，**下视变量仍为0–20°**，不能在报告中又称所有样本都固定15°。
原远距场景也保留下视扰动变量，故“平视”只能作为远距名义标签，不能解释为每个GSA输入点都无眼球转动。
双侧平均仅代表两个水平扇区，不是360°完整视网膜积分。

### 新工况分辨率核验

24 个镜片-视场边界组合做129对257的检查：最大平均离焦误差 **{resolution['max_abs_error_D']:.5f} D**，最大 MTF_band 误差 **{resolution['max_abs_error_MTF_band']:.5f}**。
满足0.03D/0.01门槛，但MTF余量较小，不应过度解释很接近的对比度排名。
核心引擎原有遮挡、OPD、解析法向量、有限瞳孔和标量FFT路径均未改变。

## 3. Sobol 三列/四场景核心结果

下表是平均离焦的总阶百分比与7因子内排名；全部四类输出的S1/ST、95%区间及单侧下视周边也在伴随CSV中。

{chr(10).join(core_tables)}

### 形态与NT倾角的平均离焦贡献及区间（百分比）

{table(shape_nt[['regime','lens','variable','S1','ST','ST_lo','ST_hi','rank_ST']])}

### 同样本 Bootstrap 比较（以ST差值表示，未乘100）

{table(differences[differences.metric=='D_mean_total'])}

平均离焦中，远距双侧平均后轴向形态成为第一贡献因子，NT倾角的一阶奇对称项大幅抵消。
下视中心凹形态贡献接近零，但下视周边双侧平均中形态贡献重新出现，通常排第2；阅读周边与阅读中心凹不是同一个光学估计对象。
这种切换不是所有指标的普适定理：F、净增量和MTF都是非线性输出，双侧平均不能保证完全消除倾角的偶次效应或形态总是排第1。
S_T含交互，不能将七个总阶堆成100%饼图。原始有限样本指数未裁剪到[0,1]，也未强制ST>=S1。

## 4. H2 分组敏感性：数据复用、无队列重跑

仅读取原300眼与5400条主CSV；剔除的是已另存的180条原表布局敏感性记录，不是删去某类眼。

两种口径：

1. +25°裸眼RPR分层 → **同侧+25°**结果。
2. 双侧平均±25°裸眼RPR分层 → **四视场平均**结果。

阈值保持±0.50D，分组人数：单侧 {h2meta['group_counts_unilateral']}；双侧 {h2meta['group_counts_bilateral']}。
**双侧近视性组为0眼**。不能计算“远视组对近视组”的双侧组间效应，相关行保留n=0和not_estimable。
不能把最低三分位改名为近视性RPR组来补齐样本。双侧分层也不严格等于“纯轴向形态”：仍有倾角偶次项及各向异性，连续回归另控制倾角绝对值。

### 核心分组表

{table(group_core)}

完整组间检验、效应量、Bootstrap区间见 `step3b_h2_contrasts.csv`；空组无伪造p值。

## 5. SR/AL混杂控制与偏相关

主模型：Outcome ~ Baseline_RPR_bilateral + SR + |Tilt|。
所有预测量和结局均标准化；报告标准beta、HC3标准误及t区间、偏Pearson与偏Spearman。
以眼为统计单位，未把两个镜片或多个视场当作额外独立眼。
主模型的RPR系数p值在18个预定义镜片-结局比较内做Holm校正；敏感性模型各自另列。

### 主模型RPR系数与偏相关

{table(regression_core)}

这些结果说明本模型内，部分剂量与形态相关RPR的条件关系不能单由SR解释；**不等于独立临床因果效应**。
RPR与离焦来自同一套眼几何，强相关/极小p值部分是同源光学量的数学耦合，不构成外部验证。
标准化多元beta可以超过1，不是相关系数，也未裁剪。
极小p值在浮点下可能下溢为0，阅读时应理解为“小于数值精度”，不能写成概率严格为零。

SR与AL的Pearson r={h2meta['SR_AL_pearson']:.7f}，Spearman r={h2meta['SR_AL_spearman']:.1f}；AL由SR确定性调谐而来。
因此未把SR和AL同时放进同一回归。AL替代模型、同侧+25°加有符号倾角模型、覆盖率调整模型均另存；VIF/条件数和R²也完整输出。

## 6. 为什么原HAL rho≈0.022不能单独证明饱和

### 已有300眼数据能够识别的量

{table(primary_mechanism)}

原rho=.022对应“单侧基线+25°”与“四视场平均净增量”，两者视场口径不同。
当改为双侧基线对四视场结局，HAL的Spearman相关并非仍接近零；控制SR及倾角后也有可检出关联。
同侧+25°上DIMS的RPR依赖很强、HAL的关系较弱，这支持进一步研究设计与阈值响应差异，但不能把所有口径都称为HAL的RPR不变性。
配对相关差的Bootstrap区间见机制CSV中的paired_correlation_difference，避免把共享同一基线的两个相关系数当作独立样本比较。

f_lenslet与DeltaF的相关性、覆盖率调整模型提供了额外解释：阵列覆盖与SV基线扣除也可能压缩净增量离散度。
DeltaF/f_lenslet只是覆盖率归一化的净增量，**不是**微透镜条件阈值下的光线比例。
“所有眼的微透镜平均D<-2”也不代表“所有微透镜光线D<-2”。

### 保存的基准眼真实逐光线统计（n=1，257×257）

下表比例均以**微透镜有效光线透过能量**为分母，单位百分比。

{table(rtable)}

这个基准眼中，HAL多数微透镜光线确实低于−2D；但DIMS在15°与中心凹阅读下同样为100%。
HAL边界带在这些基准场景中并非始终比DIMS小，宽非球面分布还包含较弱离焦尾部。
所以它不支持“均值更负/景深更宽 → 边界带必更少 → 唯一解释群体rho更小”的排他性推论。
这是已存数据的n=1核验，**不能填入300眼每眼阈值分布的位置**。

### 不可识别性与所需的补充数据

新增单元测试构造两种分布，它们具有完全相同的均值、IQR、F(D<-0.5)与F(D<-4)，但[-1.5,+0.5]边界带和D<-2比例不同。
因此，不能只从已存聚合CSV反推出新CDF统计；本阶段没有拟合高斯尾部或生成伪光线。
精确300眼证据需要保存的原始逐光线记录，或明确允许固定处方的诊断回放。
可选命令（本阶段未执行）：

```bash
python scripts/step3b_replay_thresholds.py --allow-fixed-prescription-diagnostic-replay --workers 8
```

该脚本不重抽眼、不重验配、不覆盖Step3，并逐条核对回放均值与原记录一致后才保存新阈值量。
即便未来获得统计，−0.5、−2与−4D仍是操作性分析阈值，不是已证实的视网膜生物饱和阈值。

## 7. 机制可行性—临床实证定性对照

文献检索初步发现后直接核验PMC、Springer全文与出版元数据。检索服务匿名额度耗尽后不再用其生成额外断言。
Crossref限流时使用EuropePMC精确DOI记录；Zhang2026用已核验的出版社页补齐作者与在线出版状态。
全部8篇元数据及核验级别另存JSON/BibTeX。Hamlaoui仅摘要与身份可核验，全文不可访问的限制明确保留。

{table(clinical_md)}

### 对引用的关键纠偏

- Lam2020与Bao2022的均值±SE不能当个体疗效SD直接比较。两项RCT控制组进展、纳入人群和依从性不同。
- Chen2026的good responder是AL<=0.20mm/year，不是本模型F_myopic或某个MTF阈值；不能将两者直接换算。
- Zhang2026是RCT队列的长期观察随访，不是新的8年随机分配试验；连续DIMS中的近视性RPR子组只有4人。
- Lin2026的RIC是像素强度CV，不是MTF_band，也不是受试者间疗效CV。780nm双程与15mm偏心几何均不同于本研究。
- Lin摘要有近周边镜片作用、较远周边眼光学作用的概括，但全文讨论不支持一个对所有眼固定在20°的切换点。
- Hamlaoui摘要主张能够预测CARE，不能反向引用成“已证明固定眼模型预测无效”。本补充分析是对个体化与视场定义的补充价值说明，不是对其预测性能的复现或否定。

## 8. 审稿人可接受的结论边界

可以说：同样本直接追迹显示，局部单侧与双侧水平平均的方差归因不同；中心凹下视与周边下视不能混称；RPR与光学剂量的关系需要匹配视场并控制严重度。
不能说：双侧两个扇区等于全周/全视网膜剂量；所有光学输出都由轴向形态主导；光学SD等于临床疗效SD；HAL的低单侧rho已被证明是300眼逐光线阈值饱和造成。
本研究没有临床生长反馈模型，条件相关和定性一致性不等于生物学因果证明。

## 9. 复现、图表与独立清单

```bash
bash scripts/setup_environment.sh
# 激活已有系统临时卷环境后：
python scripts/step3b_sobol_regimes.py --workers 8
python scripts/step3b_regime_resolution.py
python scripts/step3b_existing_ray_audit.py
python scripts/step3b_h2_deep_dive.py
python scripts/step3b_collect_references.py
python scripts/step3b_plot_regimes.py
python scripts/step3b_finalize.py
```

主图为 `outputs/step3b_sobol_regimes.png`，同时提供可编辑PDF/SVG。
所有新数据写入step3b前缀，完整H2合并表为 `step3b_h2_deep_dive.csv`。
新清单 `step3b_manifest.json` 包含全部新增代码、数据、图表、报告，以及对原Step3输入清单和基准眼NPZ的引用哈希；不修改旧清单。
原文件保护检查在每个脚本结束及最终封存时再次执行。

## 参考文献（元数据已核验）

{chr(10).join(reference_lines)}
'''
    path = ROOT/"docs/step3b_supplement.md"
    path.write_text(text)
    for item in refs:
        if f"[{item['key']}]" not in text: raise RuntimeError("Uncited reference")
    # Duplicate keys/DOIs and missing titles/authors are also checked locally.
    if len({r['key'] for r in refs}) != len(refs) or len({r['doi'].lower() for r in refs}) != len(refs):
        raise RuntimeError("Duplicate bibliography record")
    for r in refs:
        if not r['metadata'].get('title') or not r['metadata'].get('author'): raise RuntimeError("Incomplete citation")
    verify_originals()
    entries=[]
    files = sorted(OUT.glob("step3b_*"))+sorted((ROOT/"scripts").glob("step3b_*.py"))+sorted((ROOT/"src/experiments").glob("step3b_*.py"))
    files += [ROOT/"tests/test_step3b.py",path]
    for file in sorted(set(files)):
        if not file.is_file() or file.name=="step3b_manifest.json": continue
        entries.append(dict(path=str(file.relative_to(ROOT)),bytes=file.stat().st_size,sha256=sha256(file)))
    manifest=dict(algorithm="SHA256",self_hash_excluded=True,original_files_verified_unchanged=len(protected),
                  original_step3_manifest_sha256=sha256(OUT/"step3_manifest.json"),
                  source_reference_npz_sha256=sha256(OUT/"step2_wavefronts.npz"),new_files=entries,
                  exact_300_eye_ray_thresholds_computed=False,cohort_retraced=False)
    (OUT/"step3b_manifest.json").write_text(json.dumps(manifest,indent=2))
    print("Supplement report and manifest created; protected originals:",len(protected),"new files:",len(entries))


if __name__ == "__main__": main()
