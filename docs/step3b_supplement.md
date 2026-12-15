# Step 3b：审稿人防御性补充分析

## 1. 完成范围、冻结约束与尚不可识别的统计

本阶段只新增 Step 3b 文件。原 Step 3 清单列出的 93 个文件及清单自身，共 **94 个原文件**逐一校验不变；原核心引擎、300 眼参数、处方、5400 条主记录和单侧 Sobol 均未覆盖。
pytest：**79 项通过**，原 69 项和新增 10 项均保留。详细输出见 `step3b_test_results.txt`。

补充 Sobol 直接计算完成，Nbase=512、k=7、4608 个原样本点，129×129 网格，8 进程，耗时 737.9 秒。
仅新增远距−20°和近距±20°，复用原远距+20°与近距0°。未使用代理模型，也未重新优化处方。
原样本矩阵读取使用 round-trip 精度，重构后逐元素 bitwise 相同；矩阵 SHA256 为 `53a92e4beb861a089fd4189539a6ae5ba3a96fdcdbf22e1d08d0288534cf124c`。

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

24 个镜片-视场边界组合做129对257的检查：最大平均离焦误差 **0.01173 D**，最大 MTF_band 误差 **0.00992**。
满足0.03D/0.01门槛，但MTF余量较小，不应过度解释很接近的对比度排名。
核心引擎原有遮挡、OPD、解析法向量、有限瞳孔和标量FFT路径均未改变。

## 3. Sobol 三列/四场景核心结果

下表是平均离焦的总阶百分比与7因子内排名；全部四类输出的S1/ST、95%区间及单侧下视周边也在伴随CSV中。

### DIMS：平均离焦的 ST 与排名

| 变量               | 远距单侧+20°    | 远距双侧±20°      | 下视中心凹0°         | 下视周边双侧±20°    |
|:-----------------|:------------|:--------------|:----------------|:--------------|
| retinal_shape    | 15.23% / #2 | 45.43% / #1   | 0.0001863% / #6 | 31.63% / #2   |
| retinal_tilt_deg | 65.66% / #1 | 0.07751% / #6 | 3.696e-08% / #7 | 0.05413% / #7 |
| pupil_mm         | 7.717% / #3 | 23.05% / #2   | 5.579% / #4     | 10.12% / #5   |
| lag_D            | 0% / #7     | 0% / #7       | 35.52% / #2     | 36.82% / #1   |
| down_gaze_deg    | 6.29% / #4  | 18.87% / #3   | 51.89% / #1     | 11.48% / #4   |
| vertex_mm        | 5.819% / #5 | 17.38% / #4   | 3.695% / #5     | 12.12% / #3   |
| frame_slip_mm    | 1.592% / #6 | 4.747% / #5   | 13.93% / #3     | 2.718% / #6   |
### HAL：平均离焦的 ST 与排名

| 变量               | 远距单侧+20°    | 远距双侧±20°      | 下视中心凹0°         | 下视周边双侧±20°    |
|:-----------------|:------------|:--------------|:----------------|:--------------|
| retinal_shape    | 16.25% / #2 | 54.05% / #1   | 0.0001404% / #6 | 36.02% / #2   |
| retinal_tilt_deg | 70.07% / #1 | 0.09191% / #6 | 2.784e-08% / #7 | 0.06144% / #7 |
| pupil_mm         | 11.09% / #3 | 36.92% / #2   | 6.027% / #4     | 16.16% / #3   |
| lag_D            | 0% / #7     | 0% / #7       | 26.67% / #2     | 41.88% / #1   |
| down_gaze_deg    | 3.332% / #5 | 10.98% / #4   | 63.07% / #1     | 5.98% / #5    |
| vertex_mm        | 4.466% / #4 | 14.8% / #3    | 3.717% / #5     | 8.638% / #4   |
| frame_slip_mm    | 2.748% / #6 | 9.132% / #5   | 15.07% / #3     | 5.255% / #6   |

### 形态与NT倾角的平均离焦贡献及区间（百分比）

| regime           | lens   | variable         |          S1 |          ST |       ST_lo |       ST_hi |   rank_ST |
|:-----------------|:-------|:-----------------|------------:|------------:|------------:|------------:|----------:|
| far_plus20       | DIMS   | retinal_shape    | 15.608      | 15.235      | 13.563      | 17.03       |         2 |
| far_plus20       | DIMS   | retinal_tilt_deg | 66.501      | 65.662      | 58.845      | 72.853      |         1 |
| far_plus20       | HAL    | retinal_shape    | 15.946      | 16.247      | 14.518      | 18.137      |         2 |
| far_plus20       | HAL    | retinal_tilt_deg | 69.973      | 70.071      | 62.831      | 77.762      |         1 |
| far_bilateral20  | DIMS   | retinal_shape    | 46.734      | 45.428      | 40.338      | 51.23       |         1 |
| far_bilateral20  | DIMS   | retinal_tilt_deg |  0.15068    |  0.077508   |  0.067377   |  0.089675   |         6 |
| far_bilateral20  | HAL    | retinal_shape    | 53.087      | 54.051      | 48.367      | 60.601      |         1 |
| far_bilateral20  | HAL    | retinal_tilt_deg |  0.28558    |  0.091913   |  0.080191   |  0.10596    |         6 |
| near_foveal0     | DIMS   | retinal_shape    |  0.00057835 |  0.00018626 |  0.00014105 |  0.00023382 |         6 |
| near_foveal0     | DIMS   | retinal_tilt_deg |  0.00013862 |  3.6957e-08 |  2.8835e-08 |  4.5881e-08 |         7 |
| near_foveal0     | HAL    | retinal_shape    |  0.0041158  |  0.00014035 |  0.00010504 |  0.00017921 |         6 |
| near_foveal0     | HAL    | retinal_tilt_deg |  0.00012464 |  2.7838e-08 |  2.1432e-08 |  3.4831e-08 |         7 |
| near_plus20      | DIMS   | retinal_shape    | 13.645      | 13.339      | 11.831      | 14.963      |         3 |
| near_plus20      | DIMS   | retinal_tilt_deg | 57.945      | 57.104      | 50.981      | 63.914      |         1 |
| near_plus20      | HAL    | retinal_shape    | 13.811      | 14.214      | 12.654      | 15.984      |         3 |
| near_plus20      | HAL    | retinal_tilt_deg | 61.02       | 60.878      | 54.35       | 67.92       |         1 |
| near_bilateral20 | DIMS   | retinal_shape    | 32.487      | 31.626      | 28.019      | 35.637      |         2 |
| near_bilateral20 | DIMS   | retinal_tilt_deg |  0.053765   |  0.054129   |  0.047087   |  0.062539   |         7 |
| near_bilateral20 | HAL    | retinal_shape    | 35.05       | 36.022      | 31.936      | 40.581      |         2 |
| near_bilateral20 | HAL    | retinal_tilt_deg |  0.11314    |  0.061438   |  0.053555   |  0.070971   |         7 |

### 同样本 Bootstrap 比较（以ST差值表示，未乘100）

| regime_A         | regime_B     | lens   | metric       | variable         |    delta_ST |    delta_lo |    delta_hi |
|:-----------------|:-------------|:-------|:-------------|:-----------------|------------:|------------:|------------:|
| far_bilateral20  | far_plus20   | DIMS   | D_mean_total | retinal_shape    |  0.30193    |  0.25895    |  0.34958    |
| far_bilateral20  | far_plus20   | DIMS   | D_mean_total | retinal_tilt_deg | -0.65585    | -0.72774    | -0.58939    |
| far_bilateral20  | far_plus20   | HAL    | D_mean_total | retinal_shape    |  0.37803    |  0.33164    |  0.43434    |
| far_bilateral20  | far_plus20   | HAL    | D_mean_total | retinal_tilt_deg | -0.69979    | -0.77369    | -0.63193    |
| near_bilateral20 | near_foveal0 | DIMS   | D_mean_total | retinal_shape    |  0.31626    |  0.28163    |  0.35929    |
| near_bilateral20 | near_foveal0 | DIMS   | D_mean_total | retinal_tilt_deg |  0.00054129 |  0.00046726 |  0.00061877 |
| near_bilateral20 | near_foveal0 | HAL    | D_mean_total | retinal_shape    |  0.36022    |  0.32017    |  0.40791    |
| near_bilateral20 | near_foveal0 | HAL    | D_mean_total | retinal_tilt_deg |  0.00061438 |  0.00053026 |  0.00070396 |
| near_plus20      | near_foveal0 | DIMS   | D_mean_total | retinal_shape    |  0.13339    |  0.11789    |  0.15066    |
| near_plus20      | near_foveal0 | DIMS   | D_mean_total | retinal_tilt_deg |  0.57104    |  0.50903    |  0.63589    |
| near_plus20      | near_foveal0 | HAL    | D_mean_total | retinal_shape    |  0.14213    |  0.12601    |  0.16008    |
| near_plus20      | near_foveal0 | HAL    | D_mean_total | retinal_tilt_deg |  0.60878    |  0.54382    |  0.67831    |

平均离焦中，远距双侧平均后轴向形态成为第一贡献因子，NT倾角的一阶奇对称项大幅抵消。
下视中心凹形态贡献接近零，但下视周边双侧平均中形态贡献重新出现，通常排第2；阅读周边与阅读中心凹不是同一个光学估计对象。
这种切换不是所有指标的普适定理：F、净增量和MTF都是非线性输出，双侧平均不能保证完全消除倾角的偶次效应或形态总是排第1。
S_T含交互，不能将七个总阶堆成100%饼图。原始有限样本指数未裁剪到[0,1]，也未强制ST>=S1。

## 4. H2 分组敏感性：数据复用、无队列重跑

仅读取原300眼与5400条主CSV；剔除的是已另存的180条原表布局敏感性记录，不是删去某类眼。

两种口径：

1. +25°裸眼RPR分层 → **同侧+25°**结果。
2. 双侧平均±25°裸眼RPR分层 → **四视场平均**结果。

阈值保持±0.50D，分组人数：单侧 {'hyperopic': 152, 'near_emmetropic': 109, 'myopic': 39}；双侧 {'hyperopic': 154, 'near_emmetropic': 146}。
**双侧近视性组为0眼**。不能计算“远视组对近视组”的双侧组间效应，相关行保留n=0和not_estimable。
不能把最低三分位改名为近视性RPR组来补齐样本。双侧分层也不严格等于“纯轴向形态”：仍有倾角偶次项及各向异性，连续回归另控制倾角绝对值。

### 核心分组表

| definition         | scope       | lens   | group           |   n | status                    |   F_excessive |   F_moderate |   F_myopic |   delta_F_myopic |   delta_MTF_rel |
|:-------------------|:------------|:-------|:----------------|----:|:--------------------------|--------------:|-------------:|-----------:|-----------------:|----------------:|
| aligned_unilateral | plus25      | DIMS   | hyperopic       | 152 | estimated                 |      0.082684 |      0.41076 |    0.49344 |          0.34126 |        0.049881 |
| aligned_unilateral | plus25      | DIMS   | myopic          |  39 | estimated                 |      0.2603   |      0.42844 |    0.68874 |          0.23953 |        0.48661  |
| aligned_unilateral | plus25      | DIMS   | near_emmetropic | 109 | estimated                 |      0.16134  |      0.42199 |    0.58333 |          0.2848  |        0.32615  |
| aligned_unilateral | plus25      | HAL    | hyperopic       | 152 | estimated                 |      0.15746  |      0.24683 |    0.40429 |          0.25211 |        0.18693  |
| aligned_unilateral | plus25      | HAL    | myopic          |  39 | estimated                 |      0.29405  |      0.38291 |    0.67696 |          0.22775 |        0.37579  |
| aligned_unilateral | plus25      | HAL    | near_emmetropic | 109 | estimated                 |      0.24011  |      0.3121  |    0.55221 |          0.25368 |        0.25721  |
| bilateral_baseline | peripheral4 | DIMS   | hyperopic       | 154 | estimated                 |      0.056204 |      0.35964 |    0.41584 |          0.21839 |        0.087884 |
| bilateral_baseline | peripheral4 | DIMS   | myopic          |   0 | empty_group_not_estimable |    nan        |    nan       |  nan       |        nan       |      nan        |
| bilateral_baseline | peripheral4 | DIMS   | near_emmetropic | 146 | estimated                 |      0.080947 |      0.39776 |    0.47871 |          0.21146 |        0.19424  |
| bilateral_baseline | peripheral4 | HAL    | hyperopic       | 154 | estimated                 |      0.14049  |      0.30755 |    0.44804 |          0.25058 |        0.15527  |
| bilateral_baseline | peripheral4 | HAL    | myopic          |   0 | empty_group_not_estimable |    nan        |    nan       |  nan       |        nan       |      nan        |
| bilateral_baseline | peripheral4 | HAL    | near_emmetropic | 146 | estimated                 |      0.16817  |      0.34378 |    0.51195 |          0.2447  |        0.24994  |

完整组间检验、效应量、Bootstrap区间见 `step3b_h2_contrasts.csv`；空组无伪造p值。

## 5. SR/AL混杂控制与偏相关

主模型：Outcome ~ Baseline_RPR_bilateral + SR + |Tilt|。
所有预测量和结局均标准化；报告标准beta、HC3标准误及t区间、偏Pearson与偏Spearman。
以眼为统计单位，未把两个镜片或多个视场当作额外独立眼。
主模型的RPR系数p值在18个预定义镜片-结局比较内做Holm校正；敏感性模型各自另列。

### 主模型RPR系数与偏相关

| lens   | outcome        |   beta_standardized |   beta_lo |   beta_hi |       HC3_p |   HC3_p_holm |   partial_r |   partial_p |   partial_spearman_r |      R2 |
|:-------|:---------------|--------------------:|----------:|----------:|------------:|-------------:|------------:|------------:|---------------------:|--------:|
| DIMS   | F_myopic       |            -0.80689 |  -0.83901 |  -0.77478 | 4.3623e-145 |  6.1073e-144 |    -0.97134 | 9.5411e-187 |             -0.97109 | 0.96464 |
| DIMS   | delta_F_myopic |             0.51876 |   0.45081 |   0.58672 | 2.6201e-38  |  7.8603e-38  |     0.76416 | 2.609e-58   |              0.75794 | 0.8261  |
| DIMS   | D_mean_total   |             0.91947 |   0.90778 |   0.93117 | 3.1589e-285 |  5.3701e-284 |     0.9955  | 6.1899e-305 |              0.99304 | 0.99305 |
| DIMS   | delta_D_mean   |            -0.38812 |  -0.4096  |  -0.36665 | 6.9092e-109 |  6.9092e-108 |    -0.90486 | 8.4425e-112 |             -0.86966 | 0.96976 |
| DIMS   | F_moderate     |            -0.67241 |  -0.70838 |  -0.63644 | 1.9974e-112 |  2.3969e-111 |    -0.92528 | 1.1927e-126 |             -0.91543 | 0.93109 |
| DIMS   | F_excessive    |            -0.81842 |  -0.87163 |  -0.7652  | 1.3071e-92  |  1.0456e-91  |    -0.93233 | 8.603e-133  |             -0.94584 | 0.90862 |
| DIMS   | MTF_band       |            -0.80196 |  -0.89525 |  -0.70867 | 2.1845e-45  |  1.3107e-44  |    -0.77985 | 3.5632e-62  |             -0.78958 | 0.6242  |
| DIMS   | delta_MTF_rel  |            -0.81527 |  -0.86327 |  -0.76727 | 1.7041e-102 |  1.5337e-101 |    -0.90331 | 8.2514e-111 |             -0.88877 | 0.86403 |
| DIMS   | flip_to_myopic |             0.64259 |   0.56367 |   0.72152 | 4.8911e-42  |  2.4456e-41  |     0.73365 | 1.3561e-51  |              0.81908 | 0.67872 |
| HAL    | F_myopic       |            -0.96202 |  -0.99559 |  -0.92845 | 2.1965e-160 |  3.2948e-159 |    -0.97816 | 5.4941e-204 |             -0.97521 | 0.96209 |
| HAL    | delta_F_myopic |             0.30446 |   0.17204 |   0.43689 | 8.766e-06   |  8.766e-06   |     0.32449 | 9.8088e-09  |              0.16179 | 0.28564 |
| HAL    | D_mean_total   |             1.0318  |   1.0197  |   1.0439  | 2.5135e-295 |  4.5243e-294 |     0.99605 | 0           |              0.99353 | 0.99233 |
| HAL    | delta_D_mean   |            -0.25251 |  -0.26483 |  -0.2402  | 2.3901e-122 |  3.1071e-121 |    -0.92686 | 5.6027e-128 |             -0.93107 | 0.99051 |
| HAL    | F_moderate     |            -0.86349 |  -0.91121 |  -0.81576 | 5.2688e-109 |  5.7957e-108 |    -0.95418 | 3.8552e-157 |             -0.95091 | 0.93349 |
| HAL    | F_excessive    |            -1.0313  |  -1.0529  |  -1.0097  | 1.8701e-222 |  2.9922e-221 |    -0.98724 | 3.0364e-238 |             -0.98246 | 0.9749  |
| HAL    | MTF_band       |            -0.84231 |  -0.94582 |  -0.73879 | 5.3137e-42  |  2.4456e-41  |    -0.80662 | 1.4531e-69  |             -0.80959 | 0.6545  |
| HAL    | delta_MTF_rel  |            -0.66047 |  -0.71525 |  -0.60568 | 1.9228e-70  |  1.3459e-69  |    -0.88382 | 1.1564e-99  |             -0.86937 | 0.88915 |
| HAL    | flip_to_myopic |             0.3341  |   0.23457 |   0.43364 | 1.8331e-10  |  3.6661e-10  |     0.4252  | 1.6332e-14  |              0.51943 | 0.54128 |

这些结果说明本模型内，部分剂量与形态相关RPR的条件关系不能单由SR解释；**不等于独立临床因果效应**。
RPR与离焦来自同一套眼几何，强相关/极小p值部分是同源光学量的数学耦合，不构成外部验证。
标准化多元beta可以超过1，不是相关系数，也未裁剪。
极小p值在浮点下可能下溢为0，阅读时应理解为“小于数值精度”，不能写成概率严格为零。

SR与AL的Pearson r=-0.9997916，Spearman r=-1.0；AL由SR确定性调谐而来。
因此未把SR和AL同时放进同一回归。AL替代模型、同侧+25°加有符号倾角模型、覆盖率调整模型均另存；VIF/条件数和R²也完整输出。

## 6. 为什么原HAL rho≈0.022不能单独证明饱和

### 已有300眼数据能够识别的量

| scope       | lens   | baseline            |   delta_F_sd |   coverage_mean |   coverage_sd |   delta_F_RPR_spearman |   mean_lenslet_defocus |
|:------------|:-------|:--------------------|-------------:|----------------:|--------------:|-----------------------:|-----------------------:|
| peripheral4 | DIMS   | baseline_unilateral |     0.016365 |         0.26358 |      0.015279 |               0.21758  |                -3.2476 |
| peripheral4 | DIMS   | baseline_bilateral  |     0.016365 |         0.26358 |      0.015279 |               0.22931  |                -3.2476 |
| peripheral4 | HAL    | baseline_unilateral |     0.009635 |         0.31352 |      0.014246 |               0.02199  |                -4.1695 |
| peripheral4 | HAL    | baseline_bilateral  |     0.009635 |         0.31352 |      0.014246 |               0.26467  |                -4.1695 |
| plus25      | DIMS   | baseline_unilateral |     0.045509 |         0.40333 |      0.01012  |               0.92162  |                -3.5113 |
| plus25      | DIMS   | baseline_bilateral  |     0.045509 |         0.40333 |      0.01012  |               0.34006  |                -3.5113 |
| plus25      | HAL    | baseline_unilateral |     0.023437 |         0.37975 |      0.028609 |              -0.031943 |                -4.727  |
| plus25      | HAL    | baseline_bilateral  |     0.023437 |         0.37975 |      0.028609 |               0.068536 |                -4.727  |

原rho=.022对应“单侧基线+25°”与“四视场平均净增量”，两者视场口径不同。
当改为双侧基线对四视场结局，HAL的Spearman相关并非仍接近零；控制SR及倾角后也有可检出关联。
同侧+25°上DIMS的RPR依赖很强、HAL的关系较弱，这支持进一步研究设计与阈值响应差异，但不能把所有口径都称为HAL的RPR不变性。
配对相关差的Bootstrap区间见机制CSV中的paired_correlation_difference，避免把共享同一基线的两个相关系数当作独立样本比较。

f_lenslet与DeltaF的相关性、覆盖率调整模型提供了额外解释：阵列覆盖与SV基线扣除也可能压缩净增量离散度。
DeltaF/f_lenslet只是覆盖率归一化的净增量，**不是**微透镜条件阈值下的光线比例。
“所有眼的微透镜平均D<-2”也不代表“所有微透镜光线D<-2”。

### 保存的基准眼真实逐光线统计（n=1，257×257）

下表比例均以**微透镜有效光线透过能量**为分母，单位百分比。

| scenario   |   field_deg | lens   |   n_eyes |   boundary_band_minus1_5_to_plus0_5 |   saturated_below_minus2 |   below_minus0_5 |
|:-----------|------------:|:-------|---------:|------------------------------------:|-------------------------:|-----------------:|
| distance   |          15 | DIMS   |        1 |                              0      |                  100     |          100     |
| distance   |          15 | HAL    |        1 |                              5.174  |                   88.121 |          100     |
| distance   |          25 | DIMS   |        1 |                              4.7152 |                   81.969 |          100     |
| distance   |          25 | HAL    |        1 |                              8.552  |                   86.458 |           98.255 |
| reading    |           0 | DIMS   |        1 |                              0      |                  100     |          100     |
| reading    |           0 | HAL    |        1 |                              4.651  |                   89.042 |          100     |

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

| key            | design                                                                           | verified                                                                                                                            | concordance                                                                                    | limitation                                                                                                                                             | source                                                       |
|:---------------|:---------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------|
| [Lam2020]      | 2-year double-masked RCT; 183 randomized,160 completed                           | DIMS 21.5% had no SER progression; about 13% progressed >1 D; abstract adjusted AL 0.21±0.02 vs SV0.55±0.02 mm (SE)                 | Individual heterogeneity motivates model-eye distributions and paired net signals              | SE is not individual SD; separate DIMS/HAL RCTs cannot establish a clinical variance ranking                                                           | https://pmc.ncbi.nlm.nih.gov/articles/PMC7041503/            |
| [Bao2022]      | 2-year randomized HAL/SAL/SV trial;170 randomized,157 complete                   | HAL54/SAL53/SV50; AL0.34±0.03 vs SV0.69±0.04 mm (SE); >=12h/day HAL wear associated with greater efficacy                           | Optical design and exposure conditions may modify the delivered signal                         | Wear-time subgroup is not a randomized dose intervention; optical variability does not equal clinical response variability                             | https://pmc.ncbi.nlm.nih.gov/articles/PMC8972151/            |
| [Chen2026]     | Retrospective real-world cohort;180 children,90 per lens                         | Good AL response <=0.20 mm/year: HAL64.4%,DIMS41.1%; age interaction p=.024                                                         | Clinical response heterogeneity and endpoint dependence justify individualized analysis        | Nonrandomized; age/biology and unmeasured behavior are not modeled here; responder rates cannot be predicted from SD alone                             | https://pmc.ncbi.nlm.nih.gov/articles/PMC13249090/           |
| [Zhang2022]    | Secondary analysis of original DIMS RCT;79 DIMS,81 SV                            | Baseline nasal myopic RPR associated with more progression/elongation in DIMS; temporal associations not established                | Same-side alignment and absolute-versus-increment distinction are mechanistically relevant     | Not a new independent RCT; field definitions and RPR cutoffs differ from our +25/+-0.5-D definitions                                                   | https://pmc.ncbi.nlm.nih.gov/articles/PMC9099701/            |
| [Zhang2026]    | Observational 8+year post-trial follow-up;60 participants                        | Continuous DIMS14: hyperopicRPR10,myopicRPR4; 6-to-8+year AL difference0.17±0.06 mm(SE),p=.009                                      | Supports continued investigation of baseline-dependent response, not only absolute myopic dose | Small subgroups,historical controls,attrition and nonrandom later wear; does not establish a -2-D biological saturation threshold                      | https://link.springer.com/article/10.1007/s44402-026-00170-9 |
| [Lin2026]      | In-vivo double-pass study;13 adults;780nm;15mm nasal lens decentration           | Center/10deg significant lens contrasts;20deg effects variable; authors discuss lens-eye interactions and no universal switch angle | Sector dependence and individual ocular optics matter for contrast                             | RIC is pixel-intensity CV,not MTF_band; neither the abstract nor discussion proves a universal 10-to-20-degree boundary or our numerical Sobol indices | https://pmc.ncbi.nlm.nih.gov/articles/PMC13094783/           |
| [Hamlaoui2026] | bioRxiv preprint;publisher metadata and abstract verified,full text inaccessible | Authors report a lens-eye model predicting CARE under assumed retinal image-feature extraction                                      | Our cohort/pose sensitivity can complement analysis of a representative optical model          | Do not cite this as proof that fixed-eye models fail; no replication of its prediction accuracy or full-text audit was possible                        | https://doi.org/10.64898/2026.10.06.756491                   |
| [Atchison2025] | Optical modeling of multisegment spectacle-eye combinations                      | Table1 supplies HAL R/Q/A6; oblique incidence changes correction and PSF                                                            | Provides optical geometry basis and motivates local-versus-bilateral estimands                 | Modeling,not clinical causal evidence; our refraction,pupil,wavelength and minimal radius repair differ                                                | https://pmc.ncbi.nlm.nih.gov/articles/PMC12339311/           |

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

- [Lam2020] Carly Siu Yin Lam; Wing Chun Tang; Dennis Yan-yin Tse; Roger Pak Kin Lee; Rachel Ka Man Chun; Keigo Hasegawa; Hua Qi; Takashi Hatanaka; Chi Ho To. 2020. Defocus Incorporated Multiple Segments (DIMS) spectacle lenses slow myopia progression: a 2-year randomised clinical trial. British Journal of Ophthalmology 104(3):363-368. https://doi.org/10.1136/bjophthalmol-2018-313739
- [Bao2022] Jinhua Bao; Yingying Huang; Xue Li; Adeline Yang; Fengchao Zhou; Junqian Wu; Chu Wang; Yuhao Li; Ee Woon Lim; Daniel P. Spiegel; Björn Drobe; Hao Chen. 2022. Spectacle Lenses With Aspherical Lenslets for Myopia Control vs Single-Vision Spectacle Lenses. JAMA Ophthalmology 140(5):472. https://doi.org/10.1001/jamaophthalmol.2022.0401
- [Zhang2022] Hanyu Zhang; Carly S. Y. Lam; Wing-Chun Tang; Myra Leung; Hua Qi; Paul H. Lee; Chi-Ho To. 2022. Myopia Control Effect Is Influenced by Baseline Relative Peripheral Refraction in Children Wearing Defocus Incorporated Multiple Segments (DIMS) Spectacle Lenses. Journal of Clinical Medicine 11(9):2294. https://doi.org/10.3390/jcm11092294
- [Zhang2026] Han Yu Zhang; Tsz Wing Leung; Paul Lee; Kenneth Ka King Liu; Yee Mui Kwok; Ka Mei To; Carly Siu Yin Lam; Natalia Vlasak. 2026. Eight-Year Post-Trial Outcomes of a Two-Year Clinical Trial of DIMS Spectacle Lenses. Ophthalmic and Physiological Optics ():. https://doi.org/10.1007/s44402-026-00170-9
- [Lin2026] Zhenghua Lin; Dimitrios Christaras; Harilaos Ginis; Zhikuan Yang; Weizhong Lan; Pablo Artal. 2026. Impact of Myopia Control Spectacles on Retinal Image Contrast. Investigative Ophthalmology & Visual Science 67(4):34. https://doi.org/10.1167/iovs.67.4.34
- [Hamlaoui2026] Samy Hamlaoui; Sarah Goethals; Konogan Baranton; Thomas Bessenay; Sylvain Mercier; Olivier Marre. 2026. Predicting the Efficacy of Myopia Control Spectacle Lenses by Simulating Their Optical Effect on the Retina. bioRxiv preprint ():. https://doi.org/10.64898/2026.10.06.756491
- [Chen2026] Lizhen Chen; Li Sun; Jiaxing Liu; Ya Chen; Jinfa Li; Dingling Lin; Xiaojing Chen; Hiu Ying Leung; Jingfa Zhang; Dennis S. C. Lam. 2026. Age Modifies the Comparative Effectiveness of DIMS Versus HAL Spectacle Lenses for Myopia Control: A Real-World Study. Translational Vision Science & Technology 15(6):10. https://doi.org/10.1167/tvst.15.6.10
- [Atchison2025] David A. Atchison; W. N. Charman; Matt Jaskulski. 2025. Off-axis imagery through two multi-segment lenses for myopia treatment. Biomedical Optics Express 16(8):3206. https://doi.org/10.1364/BOE.558990
