# Industrial sound anomaly-detection experiment

## Result in brief

No experiment justified replacing the dashboard's section-specific MFCC CNN.
The best target-test ROC-AUC point estimate remains the existing MFCC +
Isolation Forest baseline (0.6105), essentially tied with the MFCC CNN (0.6091).
Their existing paired 95% bootstrap interval for the AUC difference is
[-0.0365, 0.0338], so the data do not establish a winner.

The new temporal-tail score increases target recall from 5.67% to 9.33% at
validation-calibrated thresholds, with target FPR increasing slightly from
5.33% to 5.67%. However, target ROC-AUC falls to 0.5603. Its paired AUC
difference is significantly negative versus both existing models in the
stratified bootstrap, so this is an operating-point tradeoff, not a general
improvement.

## Diagnosis

- The training cache, evaluation scripts, and dashboard use the same MFCC
  setup: mono audio, resampling to 16 kHz, 40 coefficients, `n_fft=1024`,
  `hop_length=256`. Training and inference both normalize with the scalar mean
  and standard deviation saved in each checkpoint. No preprocessing mismatch
  was found.
- The normalization is a single scalar across coefficients and frames, rather
  than per-coefficient normalization. This is a representation limitation worth
  testing separately, but these results do not establish it as the cause.
- At the CNN's per-section 95th-percentile normal-validation thresholds, the
  observed validation FPR is 4.95% (5/101 each). On target-test normals it is
  5.33% overall (16/300), close to calibration. The low 5.67% recall is
  therefore not explained by a large aggregate CNN false-alarm calibration
  error.
- CNN normal and anomaly scores overlap substantially. On target test, their
  per-section median scores are: section 00, 0.002631 vs 0.002831; section 01,
  0.003680 vs 0.003749; section 02, 0.002795 vs 0.002836 (normal vs anomaly).
  Target AUC also varies by section: 0.7126, 0.5323, and 0.5824 respectively.
  Weak separation, especially in sections 01 and 02, is the main observed
  limitation.
- Training histories do not show a large train/validation gap: the selected
  validation-loss epochs were 27, 28, and 30 for sections 00, 01, and 02.
  Section 01's validation loss rises slightly after its best epoch, consistent
  with mild late overfitting, but not enough evidence to attribute the overall
  failure to training duration.
- Source-to-target macro AUC for the current CNN changes from 0.5698 to 0.6091,
  rather than declining. This evaluation does not support a blanket claim that
  target-domain shift alone caused the low recall. The Isolation Forest does
  show threshold instability in target section 02: it predicts no anomalies
  there despite an AUC of 0.6603, illustrating that good ranking and a portable
  threshold are separate issues.

## Fixed-protocol comparison

Each threshold was calibrated on normal validation recordings only. The same
threshold for each model and section was then used on source-test and target-test
data. Test labels were used only to calculate the metrics shown here. Precision,
recall, F1, and ROC-AUC are equal-section macro averages; accuracy, FPR, and
confusion counts are pooled. Confusion is shown as `[[TN, FP], [FN, TP]]`.

| Model | Split | ROC-AUC | Precision | Recall | F1 | Accuracy | FPR | Confusion |
|---|---|---:|---:|---:|---:|---:|---:|---|
| MFCC CNN (existing) | Source | 0.5698 | 0.5868 | 0.0667 | 0.1175 | 0.5117 | 0.0433 | `[[287, 13], [280, 20]]` |
| MFCC CNN (existing) | Target | 0.6091 | 0.4981 | 0.0567 | 0.1016 | 0.5017 | 0.0533 | `[[284, 16], [283, 17]]` |
| MFCC + Isolation Forest (existing) | Source | 0.5616 | 0.6513 | 0.0933 | 0.1597 | 0.5233 | 0.0467 | `[[286, 14], [272, 28]]` |
| MFCC + Isolation Forest (existing) | Target | **0.6105** | 0.3765 | 0.0833 | 0.1352 | 0.5117 | 0.0600 | `[[282, 18], [275, 25]]` |
| MFCC CNN temporal-tail 10% (new) | Source | 0.5605 | 0.5302 | 0.0733 | 0.1263 | 0.5067 | 0.0600 | `[[282, 18], [278, 22]]` |
| MFCC CNN temporal-tail 10% (new) | Target | 0.5603 | **0.6487** | **0.0933** | **0.1596** | **0.5183** | 0.0567 | `[[283, 17], [272, 28]]` |

The temporal-tail result has the highest target thresholded recall and F1 in
this table, but those point estimates do not offset its substantially weaker
target ranking performance. Thresholded-metric uncertainty was not estimated;
do not interpret these point-estimate increases as statistically established.

## Paired AUC uncertainty

The new score was compared to both existing models on identical, stratified
bootstrap resamples of the test recordings (2,000 replicates; separate samples
within each section and true-label group):

| Split | Paired comparison | Macro AUC difference | 95% bootstrap interval |
|---|---|---:|---:|
| Source | Temporal-tail minus MFCC CNN | -0.0093 | [-0.0252, 0.0052] |
| Source | Temporal-tail minus Isolation Forest | -0.0011 | [-0.0425, 0.0400] |
| Target | Temporal-tail minus MFCC CNN | -0.0488 | [-0.0676, -0.0283] |
| Target | Temporal-tail minus Isolation Forest | -0.0503 | [-0.0917, -0.0104] |

Both target intervals exclude zero in the negative direction. This supports
lower target AUC for this candidate; it does not establish significance for its
thresholded recall/F1 changes. The existing MFCC CNN-versus-Isolation-Forest
interval [-0.0365, 0.0338] includes zero.

## Recommendation and limitations

Keep the existing MFCC CNN in the final application for now: it is already
integrated, was selected using source-test results, and neither the existing
Isolation Forest nor the new scoring method provides a statistically supported
overall replacement. The Isolation Forest is the descriptive target-AUC leader,
but is not statistically distinguishable from the CNN and has lower target
precision. The temporal-tail score should not be adopted despite its higher
target recall at the selected operating point.

No new weights were trained. The experiment reuses the original frozen CNN
checkpoints and changes only the recording-level score. This is one evaluation
on the existing source and target test partitions, not independent external
validation. Performance remains weak and the system is not production-ready.

## Reproducibility and files

Run from the repository root with:

```powershell
.\.venv\Scripts\python.exe src\experimental_temporal_tail.py
```

The script refuses to overwrite its output CSVs. It saves the validation-only
thresholds, test scores, per-section and macro metrics, baseline comparison,
and paired AUC bootstrap results alongside this report under
`reports/improvement_experiments/`. All original checkpoints and reports were
read-only inputs to the experiment.
