# SusScan

**Face manipulation detection under dataset shift**  
Siddikh Ali Mohammad · M.S. Data Science capstone · Rutgers University–Camden · Spring 2026

Can a detector recognize manipulated faces when the image source changes? SusScan explores this question with a three-model image classifier and a separate experiment that holds out entire datasets. The clearest failure was on diffusion-generated faces. In that held-out set, the two-model detector flagged only **2 of 10,000** fakes at the recorded threshold.

## Results by experiment

| Evaluation | Models | Test data | Historical result |
|---|---|---|---|
| Mixed-source test | EfficientNet-B4, Swin-T and CLIP ViT-B/16 with logistic stacking | 60,373 reserved images from the eight-source corpus | 98.5% accuracy, 0.9850 F1, 0.9985 AUROC |
| Leave one source out | Swin-T and CLIP ViT-B/16 with stacking | Five held-out sources containing both classes | **0.7619 mean AUROC** across five folds |
| Fake-only holdouts | Same two-model protocol | Two additional sources, 10,000 images each | 0.02% detection on Stable Diffusion and 56.19% on adversarial images |

The combined test measures performance on familiar sources. The holdout experiment retrained models without each test source. Both the architecture and the data changed, so the two scores cannot isolate the effect of dataset shift.

The mixed result comes from capstone presentations. The archived notebook records the holdout results. Original row-level predictions and full split manifests are unavailable. These figures have not been independently reproduced.

**Correction · 24 December 2026.** I withdraw the earlier cross-dataset mean of 0.9807. The table in the original report does not support that mean, and the surviving records do not establish a three-model leave-one-source-out average. The 0.7619 result belongs only to the separate two-model study. [Evidence, arithmetic and limitations](docs/evaluation.md)

## How the detector works

The three networks score a face crop. A logistic regression combines those scores with their mean, population standard deviation and range after feature standardization. The interface shows model outputs and heatmaps. Neither a score nor a highlighted region establishes that someone edited an image. Treat the outputs as exploratory, especially for images from unfamiliar sources.

## Inspect the evidence

- [Archived benchmark and protocol change](notebooks/archive/LOO.ipynb) · [Seven-source sweep](notebooks/archive/Untitled.ipynb)
- [Fold-level results](results/holdouts.csv) · [140k confusion matrix](results/confusion_matrix_140k.png) · [Evaluation notes](docs/evaluation.md)
- [Model definitions](src/models/) · [Inference](src/inference/) · [Web interface](app/)

From the repository root, run the following with Python 3.10 or newer. It reads saved notebook output without executing notebook cells or loading weights.

```bash
python scripts/check_reported_results.py
```

This is an archival code snapshot. The original training environment, source images, full data-loading package and weights are not bundled. The training and web entry points require additional files. Later code refactoring does not establish the exact configuration of the original runs. The check above verifies saved numbers only.
