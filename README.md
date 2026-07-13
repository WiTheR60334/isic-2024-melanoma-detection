# ISIC 2024 Melanoma Detection

An ensemble pipeline for the ISIC 2024 skin cancer detection challenge, together with a
clinical evaluation and a paired statistical comparison against the competition's
1st-place solution.

## Contents

| File | Description |
|---|---|
| `isicv12.ipynb` | Training pipeline: feature engineering, per-fold resampling, model training (LightGBM, CatBoost, XGBoost, TabMLP), and out-of-fold prediction generation. |
| `isic-2024-evaluation-and-comparison.ipynb` | Clinical performance evaluation of the trained ensemble, and a paired cross-validation comparison against the 1st-place solution. |

## Task

The ISIC 2024 challenge asks for a binary classifier that separates malignant from
benign skin lesions using structured lesion metadata and derived image features.
Cancer cases make up roughly 0.4% of the training set, so the problem is one of severe
class imbalance under a tight sensitivity requirement.

## Dataset

The ISIC 2024 training set contains 401,059 lesion records from 9,667 patients, with
393 malignant cases (roughly 1:1,000 imbalance). Each patient contributes multiple
lesions, so patient-grouped cross-validation is required to avoid leakage. Metadata
includes 55 raw fields covering demographics, anatomical site, 3D lesion position, TBP
morphometry, and CIELab colour statistics, alongside dermoscopic lesion crops stored in
HDF5.

## Architecture

The pipeline combines tabular gradient-boosted models, a tabular neural network, and
vision transformer predictions into a single blended ensemble.

**Feature engineering.** Raw metadata is expanded into 300+ features across six
groups: 34 base numerical features, 42 derived interaction features encoding ABCD
dermoscopy criteria (border complexity, colour contrast, lesion severity index), 76
patient-normalised versions of the base and derived features, 20 extended per-patient
aggregation statistics, per-patient Local Outlier Factor scores over 15 clinically
relevant features (an "ugly duckling" outlier signal), and fold-safe ECDF percentile
encodings fitted on the training fold only and applied to validation and test data to
prevent leakage.

**Vision models.** Two pretrained vision transformers, EVA-02-Small (336x336) and
EdgeNeXt-Base (256x256), produce out-of-fold and test predictions using four-view test
time augmentation (original, horizontal flip, 90 degree and 270 degree rotation). Their
predictions are added as additional tabular columns rather than fine-tuned end-to-end.

**Tabular models.** LightGBM, CatBoost, and XGBoost are trained with
`StratifiedGroupKFold` (5 folds, patient-grouped, stratified by label) across multiple
random seeds. Within each fold, `RandomOverSampler` followed by `RandomUnderSampler`
brings the minority class to a workable ratio before training; early stopping uses
standard AUC rather than the competition metric, which is too noisy with only around 80
positive cases per fold. Gaussian noise is injected into the vision-derived columns
during training to reduce memorisation of in-sample scores.

**TabMLP.** A fourth learner, a three-layer PyTorch MLP (512, 256, 128 units) with
batch normalisation, GELU activations, and dropout, is trained on the full feature set
using a combined binary cross-entropy and focal loss. Its errors are less correlated
with the GBDT models, which improves the blended ensemble even though its standalone
score is lower.

**Ensemble and calibration.** Each model's out-of-fold predictions are calibrated with
isotonic regression before blending. Blend weights across the four models are tuned
with Optuna (TPE sampler) to maximise the competition metric on calibrated
out-of-fold predictions.

## Evaluation

**Metric.** The competition metric is a scaled partial AUC restricted to the region
above 80% sensitivity, which rewards models that maintain a high cancer detection rate
while minimizing false positives in that operating range.

**Clinical metrics.** Model performance is also reported as sensitivity, specificity,
balanced accuracy, and full-curve ROC-AUC at a Youden-optimal threshold, since raw
accuracy is uninformative under this level of class imbalance.

**Comparison against the 1st-place solution.** The 3-model GBDT blend is compared
against the published 1st-place solution on identical cross-validation folds using a
paired t-test, a Wilcoxon signed-rank test, and a Bayesian signed-rank test, giving both
a significance assessment and a posterior probability of improvement.

## Requirements

- Python 3.10+
- numpy, pandas, scipy, scikit-learn
- lightgbm, catboost, xgboost
- torch, timm
- imbalanced-learn
- optuna
- matplotlib, seaborn

## Usage

1. Run `isicv12.ipynb` to train the models and generate out-of-fold predictions.
2. Run `isic-2024-evaluation-and-comparison.ipynb` to evaluate the resulting ensemble
   and compare it against the 1st-place solution.

Both notebooks expect the ISIC 2024 competition data and any prediction files to be
available at the paths defined near the top of each notebook; update these paths to
match your environment before running.

## References

- Dietterich, T. (1998). Approximate statistical tests for comparing supervised
  classification learning algorithms. *Neural Computation*.
- Demsar, J. (2006). Statistical comparisons of classifiers over multiple data sets.
  *Journal of Machine Learning Research*, 7.
- Benavoli, A., Corani, G., Demsar, J., & Zaffalon, M. (2017). Time for a change: a
  tutorial for comparing multiple classifiers through Bayesian analysis. *Journal of
  Machine Learning Research*, 18.
- He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on
  Knowledge and Data Engineering*.
- Haenssle, H. A., et al. (2018). Man against machine: diagnostic performance of a deep
  learning convolutional neural network for dermoscopic melanoma recognition compared
  to 58 dermatologists. *Annals of Oncology*.
- Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollar, P. (2017). Focal loss for
  dense object detection. *ICCV*.