# Continuous movement history outperforms discrete strategy gating across aerial bats and African mammal guilds within bimodal temporal bounds

**Chenchen Wang** · [ORCID 0009-0005-4884-3861](https://orcid.org/0009-0005-4884-3861) · [wangchengzhi22@mails.ucas.ac.cn](mailto:wangchengzhi22@mails.ucas.ac.cn) · [Replication v1.0.0](https://github.com/chengqing198-lang/wildlife-bimodal-trajectory-bounds-replication)

Center for Integrative Conservation & Yunnan Key Laboratory for Conservation of Tropical Rainforests and Asian Elephants, Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences, Xishuangbanna 666303, China; Yunnan International Joint Laboratory of Southeast Asia Biodiversity Conservation, Menglun 666303, China; University of Chinese Academy of Sciences, Beijing 100049, China

**Preprint DOI** [10.5281/zenodo.25786939](https://doi.org/10.5281/zenodo.25786939) · **Software DOI** [10.5281/zenodo.25787124](https://doi.org/10.5281/zenodo.25787124) · **Preprint Concept DOI** [10.5281/zenodo.25786938](https://doi.org/10.5281/zenodo.25786938) · **Software Concept DOI** [10.5281/zenodo.25787123](https://doi.org/10.5281/zenodo.25787123)

![Graphical Abstract](assets/graphical_abstract.png)

| Cross-taxon estimates | 跨类群核心结果 |
| --- | --- |
| ![Held-out estimates](assets/cross_taxon_overview.png) | ![中文摘要](assets/chinese_summary_card.png) |

## What does the approach path tell us? / 来路能否预测下一步？

At each origin, the animal’s observed step competes with ten alternatives of similar duration. We test on animals excluded from training. A positive contrast favors the first model. A nat is a log-score unit measured with natural logarithms.

每次预测都在真实的一步与十个时长相近的候选步之间进行。测试个体不参与训练。得分差为正表示前一个模型占优，单位为纳特。

1. **Path history and strategy switching.** None of eight screens identified switching (0/8). A 32-step 1D-TCN beat discrete three-expert gating in 16/16 native African cohorts and 15/15 width-128 GPU strata. Predictable information above uniform choice rose by +36.88%. Picking the best model after seeing each animal’s outcomes left only 0.2341% oracle regret for the TCN. Short training changed the African gate comparison by 0.058143 nats. A weak habit baseline inflated the apparent bat gate gain to 0.069578 nats.

   **路径与策略。** 八个系统均未识别出可靠的策略切换（0/8）。直接读取 32 步轨迹的 1D-TCN 在非洲 16/16 个原生群组及宽度为 128 的 15/15 个 GPU 分层中均优于三专家门控。相对均匀选择的可预测信息增加 36.88%，事后按个体选模的遗憾值仅为 0.2341%。训练过早停止使非洲对比偏移 0.058143 纳特，果蝠习惯基线拟合不足则造成 0.069578 纳特的表观优势。

2. **Two time scales.** Rapid turns and long return trips produced two peaks separated by a 5–20 min dead zone in the cadence curves. This dip varied by species. Transformer minus 1D-TCN averaged −0.000305 nats for 16 s bats and −0.003602 nats across African GPU strata. The TCN used 21.4% fewer parameters. Holding the origin fixed while rotating the previous 31 steps (`rot_past31`) cost +0.129877 nats in 16 s Mara hyenas, isolating path history from the current heading.

   **双峰时间尺度。** 快速转向和长时往返形成双峰，部分物种在 5–20 分钟出现预测低谷。Transformer 减去 1D-TCN 的得分差在 16 秒果蝠中为 −0.000305 纳特，在非洲 GPU 分层中平均为 −0.003602 纳特。卷积模型的参数少 21.4%。固定起点后只轮换前 31 步，16 秒马拉斑鬣狗的得分损失为 0.129877 纳特。

3. **Movement state changes the denominator.** Ex-ante non-transit occupancy was 72.14% of origins and 74.32% with equal animal weights. The proposed post-satiation explanation remains a hypothesis. A +36.88% increase in predictable information corresponds to a 2.14% fall in raw negative log likelihood (NLL). Active transit amplified baboon gains by 3.92×–9.40× relative to encamped states. Cool collar thermistor quartiles carried +14.82% more predictable information than hot quartiles.

   **活动状态与分母。** 用前四步判定的非定向移动占起点的 72.14%，按个体等权为 74.32%。饱食后徘徊是可能解释，项圈并未直接测量饱腹状态。可预测信息增加 36.88%，折算为原始负对数似然仅下降 2.14%。狒狒定向行进时的增益为驻留时的 3.92–9.40 倍，项圈低温组的可预测信息比高温组高 14.82%。

Related preprint / 相关预印本 · [One-step selection fails multi-day wildlife movement and conflict transfer across continents](https://doi.org/10.5281/zenodo.24885472)

## Offline CPU reproduction / 离线复现

Use Python 3.11 and [these installed packages](requirements.txt) with Times New Roman regular and bold. Run from the extracted repository root. To install from local wheels, use `python -B -m pip install --no-index --find-links WHEELS -r requirements.txt`.

| Command | Checks or output |
| --- | --- |
| `python -B scripts/verify_replication.py` | SHA-256, animal-level estimates, 80 GPU contrasts, bootstrap intervals, decision drift and vector artwork |
| `python -B scripts/reproduce_figures_and_tables.py` | Two CSV tables, three vector PDFs, 600 dpi PNGs and 215 plotted records in `reproduced/`. Use `--output DIRECTORY` for another destination. |
| `python -B -m unittest discover -s tests` | Seven tests including the per-animal state partition |

The CPU workflow starts at derived held-out scores. It checks paired decisions from 169 CPU folds and 76 GPU folds. All CPU folds and 15 GPU Fold-0 runs had independent scrambled-label refits. All 76 GPU folds have probability digests. The seven non-Hula screens use published summary evidence. Aerial intervals use 5,000 resamples of night-balanced scores by bat. Terrestrial intervals use 10,000 animal resamples. Full-precision comparisons use absolute tolerance 10⁻¹². Printed estimates are rounded to their displayed decimals.

在解压目录运行以上三条命令，即可离线核对校验和、个体得分、区间及图表。复现从留出得分开始，不需要原始坐标或 GPU。非胡拉谷筛查采用已发表汇总值。各层重复出现的个体只在合并估计中计一次。

## Table 1 · Cross-taxon summary / 跨类群比较

| System or guild benchmark | Held-out units | Duration-matched 1:10 choices | Discrete gate contrast (nats) | 1D-TCN − Instant MLP (nats, 95% CI) | 1D-TCN − 3-expert gate (nats) | Falsification and routing diagnosis |
| --- | --- | --- | --- | --- | --- | --- |
| Eight-system switching screen (7 non-Hula cohorts) [36–41] | 281 | 633,974 explicitly enumerated steps + 675 nights | −0.006531 to +0.002917 (0/7 valid) | Not applicable (switching screen) | Not applicable | Wulst +96.5% rotation artifact (−0.000152 with loft goal); 55 scored savanna elephants across 3 reserves, 0.197% headroom in the 247-animal multispecies joint horizon regret screen |
| Hula Valley fruit bats (all ±1.0 s matched) [1, 35] | 132 | 4,623,586 | +6.93 × 10⁻⁹ (deep gate vs dense habit, unmatched) | +0.102970 [+0.097858, +0.107936] | +0.333598 (unmatched pool; +0.280692 matched TCN vs unmatched gate) | Habit led at 108,966/108,966 origins; cell rotation cost +0.321084 nats (132/132 bats) |
| Hula Valley fruit bats (16 s uniform stratum) [35] | 132 | 2,514,331 | +0.000227 (static mixture vs habit) | +0.092907 [+0.084680, +0.100518] | — | Transformer − 1D-TCN = −0.000305 [−0.004956, +0.004318] |
| African carnivores (3 native cohorts: 16 s, 5 m, 20 m) [4, 43, 45] | 37 | 21,810 | Lost to 1D-TCN in 3/3 cohorts | +0.066927 (16 s), +0.013406 (5 m), −0.006919 (20 m) | +0.036136 to +0.094340 | Sub-minute pursuit persistence fades in 5–20 min dead zone |
| African collective primates (2 native cohorts: 16 s, 15 m) [3, 46] | 32 | 16,042 | Lost to 1D-TCN in 2/2 cohorts | +0.012193 (16 s), +0.003506 (15 m); +0.245834 at 1 h | +0.048843 (16 s), +0.089918 (15 m) | Active travel amplifies 16 s–1 min lift 3.92×–9.40×; 30 m–1 h closes cliff loops |
| African megaherbivores (3 native cohorts: 15 m, 20 m, 30 m) [30, 47, 48] | 35 | 42,000 | Lost to 1D-TCN in 3/3 cohorts | +0.006893 to +0.028019 (+0.021831 at 3 h) | +0.063104 to +0.142169 | Multi-hour waterhole shuttles (>4-step clamp +0.0455 to +0.0592 nats) |
| African woodland browsers (5 native cohorts: 3 m, 30 m, 1 h) [48] | 190 (171 distinct) | 82,650 | Lost to 1D-TCN in 5/5 cohorts | +0.004083 to +0.006977 (−0.002365 on 30 m nyala) | +0.021215 to +0.069733 | 73.8%–91.5% non-transit browsing (83.6%–91.5% at 3 m) dilutes pooled gain |
| African migratory grazers (3 native cohorts: 1 h) [49–51] | 49 | 27,961 | Lost to 1D-TCN in 3/3 cohorts | −0.011369 to +0.011784 | +0.021266 to +0.092009 | Coarse 1 h open-savanna grazing lacks sleeping-cliff loop closure |
| All primary African mammal strata (32 strata, 166 primary folds) | 358 | 364,610 | Lost in 16/16 native cohorts | +0.006975 [+0.004303, +0.009697] | +0.048584 (+36.88% info) | 0.2341% oracle regret (0.0643% <5 min); 0/169 CPU folds drifted including auxiliaries |

The non-Hula row covers seven systems. Hula is the eighth. The 16 s subset overlaps the full bat sample. Native rows count memberships. The primary estimate averages available intervals within animal first. The [numerical table](tables/Table1_CrossTaxon_Summary.csv) reports the full within-guild range, including nyala. In the Hula all-duration row the second gate estimate uses a matched TCN and an unmatched gate.

## Table 2 · Width-128 GPU estimates / 宽度 128 的 GPU 比较

| Stratum (interval) | Animals | Choices | 1D-TCN − MLP (nats) | Transformer − MLP (nats) | Transformer − 1D-TCN (nats) | 1D-TCN − 3-expert gate (nats) | Aligned − past-31 rot. (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Masai Mara spotted hyena (16 s) | 5 | 40,000 | +0.021596 | +0.021963 | +0.000367 | +0.214665 | +0.129877 |
| Masai Mara spotted hyena (1 min) | 5 | 40,000 | +0.028148 | +0.023675 | −0.004473 | +0.241669 | +0.067222 |
| Masai Mara spotted hyena (5 min) | 5 | 40,000 | +0.020446 | +0.019894 | −0.000551 | +0.142809 | +0.025091 |
| Masai Mara spotted hyena (15 min) | 5 | 14,183 | −0.005655 | +0.003853 | +0.009508 | +0.055993 | +0.003312 |
| Masai Mara spotted hyena (30 min) | 5 | 6,924 | +0.013280 | +0.003658 | −0.009622 | +0.058069 | +0.001055 |
| Masai Mara spotted hyena (1 h) | 5 | 3,323 | −0.006044 | −0.006286 | −0.000242 | +0.044564 | −0.000566 |
| Mpala olive baboon (16 s) | 26 | 62,009 | +0.034231 | +0.037563 | +0.003333 | +0.122427 | +0.082397 |
| Mpala olive baboon (1 min) | 25 | 55,802 | +0.028827 | +0.036219 | +0.007392 | +0.169603 | +0.066777 |
| Mpala olive baboon (5 min) | 25 | 35,226 | +0.026277 | +0.035295 | +0.009018 | +0.199047 | +0.035928 |
| Mpala olive baboon (15 min) | 24 | 10,862 | +0.059932 | +0.060733 | +0.000802 | +0.198654 | +0.082175 |
| Mpala olive baboon (30 min) | 22 | 4,758 | +0.068804 | +0.016820 | −0.051983 | +0.176304 | +0.103378 |
| Mpala olive baboon (1 h) | 17 | 1,620 | +0.024388 | +0.006429 | −0.017959 | +0.153283 | +0.053478 |
| Central-Kenya spotted hyena (5 min) | 6 | 48,000 | +0.015714 | +0.014124 | −0.001590 | +0.152521 | +0.043289 |
| Gorongosa greater kudu (3 min) | 11 | 88,000 | +0.030511 | +0.034272 | +0.003761 | +0.140083 | +0.103612 |
| Gorongosa bushbuck (3 min) | 8 | 64,000 | +0.041601 | +0.039814 | −0.001787 | +0.113469 | +0.134511 |
| 15-stratum mean / total (76 folds) | 56 unique | 514,707 | +0.026804 | +0.023202 | −0.003602 | +0.145544 | +0.062102 |

The last row gives the unweighted mean of 15 strata, the unique animal count and the total choices. [Full precision / 完整精度](tables/Table2_Width128_GPU_Summary.csv)

## Figures / 图表

**Fig. 1 · Path history and strategy gating / 连续轨迹与策略门控**

[![Path history and strategy gating / 连续轨迹与策略门控](figures/Fig1_CrossTaxon_DiscreteGating_vs_ContinuousSequence.png)](figures/Fig1_CrossTaxon_DiscreteGating_vs_ContinuousSequence.pdf)

**Fig. 2 · Cadence and encoder comparisons / 采样间隔与编码器**

[![Cadence and encoder comparisons / 采样间隔与编码器](figures/Fig2_Bimodal_Cadence_DeadZone_and_Encoder_Parity.png)](figures/Fig2_Bimodal_Cadence_DeadZone_and_Encoder_Parity.pdf)

**Fig. 3 · Movement states and temperature / 运动状态与温度**

[![Movement states and temperature / 运动状态与温度](figures/Fig3_Satiation_Dilution_Entropy_Compression_and_Thermal_Regimes.png)](figures/Fig3_Satiation_Dilution_Entropy_Compression_and_Thermal_Regimes.pdf)

Click each preview for its vector PDF. The [figure directory](figures/) includes native editable PowerPoint slides. 点击预览打开矢量 PDF，同目录提供可编辑幻灯片。

## Data dictionary / 数据字典

| Files under [data/](data/) | Unit and use |
| --- | --- |
| `aerial_switching_and_hula_summary.json`, `aerial_*scores.csv` | Screen totals, matched and unmatched bat log scores, habit replay. Higher scores are better. |
| `switching_horizon_losses.csv` | Five model losses at two horizons for each of 247 units in the earlier multi-species routing screen. |
| `african_cpu_outer_animal_all_scores.csv`, `african_cpu_outer_paired.csv` | Animal × cadence × state and paired animal means. African model columns store NLL. Lower values are better. Join by unit, cohort and stratum. |
| `african_cpu_exp*.csv`, `african_cpu_matched_curve_units.json` | Native guilds, matched and all-eligible cadence curves, behavior and thermistor contrasts. |
| Other `african_cpu_*` | Eligibility, sample sizes, baseline losses, state contributions, supplementary intervals, placebos, converged and truncated estimates. |
| `african_gpu_animal_summary.csv`, `african_gpu_cohort_summary.csv` | One row per animal within stratum or per stratum. Combine source and animal ID for unique animals. |
| Other `african_gpu_*` | Fitting configuration, perturbations, cadence, thermal coverage, bootstrap estimates, four complete horizon curves per encoder and two seed panels. Missing tests carry no estimate. |
| `*_decisions_normal.json`, `*_decisions_scrambled.json` | Nested fit decisions and hashes keyed by outer fold. |
| `figure_source_ledgers/`, `published_contrasts.json` | Figure panel, series, estimates and limits, plus manuscript comparison targets. Fig. 2a uses standard errors. |

### Optional model training / 可选模型训练

The [reference source](src/) needs separately obtained study files, C++17 with OpenMP, PyTorch, SciPy and PyArrow. For CPU training compile `src/engine_cpu.cpp` as a shared library. Run `src/prepare.py` with `--raw-dir RAW --gorongosa CLEANED_EVENTS --engine LIBRARY --out-dir RUN`. The source lists the required column names and file patterns. Run `evaluate.py`, `report.py` and `intervals.py` from that source folder with `--engine LIBRARY --out-dir RUN` using absolute arguments. For width-128 training, run `python -B src/train_african_1hz_gpu.py --stage-dir RUN/stage --out-dir GPU_RUN --mode full --device cuda` from the repository root with a compiler on PATH. Use separate working directories outside the repository.

## Rights and provenance / 权利与来源

[MIT](LICENSE) covers software and tests. Original derived tables, artwork and the preprint are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We credit the original investigators of all [21 Dryad, Movebank, Zenodo and *Ecology* Data S1 records](DATA_SOURCES.md). No third-party raw GPS coordinates are redistributed. Source-specific terms remain in force.

代码和测试采用 MIT 许可，原创汇总表、图件和预印本采用 CC BY 4.0。感谢 21 项存档的原始研究团队。仓库不含第三方原始 GPS 坐标，原始资料许可详见来源表。

