# SusScan evaluation record

Updated 24 December 2026 by Siddikh Ali Mohammad. This note corrects the public interpretation of the Spring 2026 capstone. Original notebooks are preserved as historical records.

## What changed

The submitted report, page 9, labels 0.9807 as a mean leave-one-out AUROC. Its five entries are 0.9847, 0.9912, 0.9875, 0.9210 and 0.7648. Their arithmetic mean is 0.92984. The original predictions needed to validate those rows or explain an alternative aggregation were not recovered. **I withdraw the 0.9807 claim and do not use 0.92984 as a replacement benchmark.**

The report includes Real and Fake Face in its table. The archived seven-source study instead includes Deepfake and Real. These are different datasets. The final presentation and notebook agree on the two-model result below. No surviving evidence lets me assign either mean to a verified three-model holdout study.

## A. Mixed-source classification

The corpus contained 428,743 images from eight sources. The documented split was 307,998 training, 60,372 validation and 60,373 test images. The corpus includes generated and adversarial samples. Calling all 428,743 images training examples or all eight sources public benchmarks would be misleading.

| Source | Images |
|---|---:|
| Deepfake and Real | 142,528 |
| 140k Real/Fake after preprocessing | 123,056 |
| Artifact | 78,420 |
| FaceForensics++ C23 | 38,309 |
| Celeb-DF v2 | 24,750 |
| Stable Diffusion | 10,000 |
| Adversarial | 10,000 |
| Real and Fake Face | 1,680 |

The April 4 Model V2 presentation (slides 3 and 7) and the final presentation (slides 4 and 9) describe the combined test. The stacked model recorded **98.5% accuracy, 0.9850 F1 and 0.9985 AUROC**. The same sources contributed to development. These numbers do not measure performance on unseen sources. The surviving files do not establish disjoint identities, videos or near duplicates, or fully independent checkpoint selection and stacking partitions.

The six standardized inputs are the EfficientNet-B4, Swin-T and CLIP scores, their mean, population standard deviation and range. The May 2 worked example gives scores 0.20, 0.19 and 0.10. The recovered stack yields 0.02144, consistent with the recorded 0.0214. This checks one calculation. Coefficients on correlated features cannot establish relative model importance. Calibration of the deployed scores remains unverified.

## B. Leave-one-source-out study

[LOO.ipynb](../notebooks/archive/LOO.ipynb) records an early three-model test on Real and Fake Face (1,680 images, AUROC 0.6022). A later code cell removes this source, EfficientNet-B4 and exponential moving average tracking. The remaining corpus totals 427,063 images. Several choices changed at once. This evidence cannot attribute a performance increase to excluding one source.

The April 11 Cross Dataset presentation (slides 4, 6 and 7) identifies a Swin-T plus CLIP sweep. The final slides (2, 10 and 12) report the same results. [Untitled.ipynb](../notebooks/archive/Untitled.ipynb), cell 10 counting from one, execution 9, records the following three AUROC columns.

| Held-out source | Swin-T | CLIP | Stack |
|---|---:|---:|---:|
| 140k | 0.8860 | 0.9887 | 0.9845 |
| Celeb-DF v2 | 0.7454 | 0.7449 | 0.7648 |
| Artifact | 0.6791 | 0.7011 | 0.7078 |
| FF++ C23 | 0.5983 | 0.7022 | 0.6933 |
| Deepfake and Real | 0.5435 | 0.7112 | 0.6591 |

Each fold contributes equally. The stack mean is **0.7619**. CLIP alone leads the stack on three of five sources. On 140k the [confusion matrix](../results/confusion_matrix_140k.png) gives (60,678 + 51,377) / 123,056 = 91.06% accuracy. The 0.9845 figure is AUROC, which measures ranking across thresholds.

The remaining folds contain fakes only. At the recorded decision threshold, detection was 2/10,000 on Stable Diffusion and 5,619/10,000 on adversarial examples. Neither provides the negative class needed for AUROC. A later frozen-CLIP probe was a separate experiment.

## Limits and future evaluation

The alternative mean first appears in the material reviewed in the April 18 update (slide 9) and also appears in the May 1 poster draft. Its origin remains unresolved. The presentation dates establish what was reported, not independent replications. AI tools assisted development, writing and later refactoring. I am responsible for this correction.

A new evaluation should preserve source and group IDs, remove cross-split overlap, separate checkpoint selection from stack fitting, and fix thresholds before testing. Save the split manifest, preprocessing version, model hashes and per-image predictions for every fold. Report uncertainty by independent source group, per-source results and detection rates for single-class tests. Record new experiments separately from these historical results.
