# Medical Imaging Classification via Transfer Learning

Binary classification of histopathology image patches as tumor vs. normal, using fine-tuned
convolutional networks on the PatchCamelyon (PCam) benchmark, with Grad-CAM analysis of
model attention and failure cases.

**Stack:** Python, PyTorch, torchvision, scikit-learn, pytorch-grad-cam
**Hardware:** NVIDIA Tesla T4 (Google Colab free tier)

---

## Problem

PatchCamelyon is derived from the Camelyon16 challenge, which contains whole-slide images of
sentinel lymph node sections stained with H&E. Detecting whether breast cancer has metastasized
to the lymph nodes is a clinically decisive question, and manual review of gigapixel slides is
slow and error-prone.

PCam reframes this as a tractable image classification task: each slide is tiled into 96×96 px
patches, and a patch is labeled positive if the **center 32×32 px region** contains at least one
pixel of tumor tissue. Tumor tissue in the outer region does not affect the label.

## Data

| Split | Full dataset | Used here | Tumor | Normal |
|---|---|---|---|---|
| Train | 262,144 | 60,000 | 30,118 | 29,882 |
| Validation | 32,768 | 12,000 | 5,997 | 6,003 |
| Test | 32,768 | 12,000 | 6,008 | 5,992 |

Subsets were drawn with a fixed random seed (42) from the official splits, for reproducibility
and to keep total training time within a single Colab session.

**Leakage control.** The official PCam splits contain no overlap in whole-slide images between
train, validation, and test. This matters: patches from a single slide share staining
characteristics and preparation artifacts, so a slide appearing in both training and test data
would let a model score well by memorizing slide-level appearance rather than learning tumor
morphology. Using the authors' splits unmodified preserves this separation.

Classes are balanced 50/50 by construction, so no resampling or class weighting was applied.

## Method

**Preprocessing.** Patches resized 96 → 224 px and normalized with ImageNet channel statistics
to match the pretrained backbones' expected input distribution.

**Augmentation** (training split only): random horizontal flip, random vertical flip, random
rotation up to 90°. Histopathology patches have no canonical orientation — a rotated tumor patch
is still a valid tumor patch — so these transforms expand the effective training set without
introducing label noise. Validation and test use resize + normalize only.

**Training.** Both backbones initialized with ImageNet weights; final classification layer
replaced with a single-output linear layer. Adam optimizer, learning rate 1e-4, batch size 64,
3 epochs, BCE-with-logits loss, mixed precision. Best checkpoint selected by validation AUROC.

## Results

### Test set performance (12,000 held-out patches)

| Model | Parameters | Val AUROC | **Test AUROC** |
|---|---|---|---|
| ResNet-18 | 11,177,025 | 0.9651 | 0.9491 |
| EfficientNet-B0 | 4,008,829 | 0.9686 | **0.9639** |

EfficientNet-B0 outperformed ResNet-18 with roughly one third the parameters. It also degraded
far less from validation to test (−0.005 vs −0.016), suggesting better generalization to unseen
slides.

### Sensitivity / specificity tradeoff

AUROC alone is misleading for a screening task. At the default 0.50 decision threshold, both
models miss roughly one in six tumor patches:

| Model | Threshold | Sensitivity | Specificity | Missed tumors |
|---|---|---|---|---|
| ResNet-18 | 0.50 | 0.8339 | 0.9282 | 998 |
| ResNet-18 | 0.10 | 0.9501 | 0.7235 | 300 |
| EfficientNet-B0 | 0.50 | 0.8359 | 0.9606 | 986 |
| EfficientNet-B0 | 0.05 | 0.9502 | 0.7642 | 299 |

In a clinical screening context a false negative is far costlier than a false positive, since a
missed metastasis may go untreated while a false alarm only costs review time. Reaching 95%
sensitivity requires dropping the threshold to 0.05–0.10, at a cost of roughly 20 percentage
points of specificity. The very low thresholds required indicate the models' output
probabilities are poorly calibrated on unseen slides.

## Grad-CAM analysis

Grad-CAM was applied to EfficientNet-B0 to visualize which image regions drove each prediction,
on correct detections and on both classes of error. Figures: `gradcam_correct.png`,
`gradcam_false_negatives.png`, `gradcam_false_positives.png`.

**Correct detections.** Attention localizes on dense clusters of dark nuclei, consistent with
the morphology pathologists use. Attention is noticeably more diffuse on lower-confidence
correct predictions.

**False negatives (986).** The most confident misses score 0.000. Their activation maps are
almost entirely flat — the model finds nothing to attend to. These patches are largely dense,
uniformly infiltrated sheets of nuclei with no localized structural contrast.

**False positives (236).** The most confident false alarms score 1.000, with sharp activation
on fibrous stromal bands and interfaces between tissue types rather than on nuclei.

**Interpretation.** Taken together, the model appears to key on *localized structural
disruption* rather than tumor cell morphology directly. This explains confident errors in both
directions: diffuse infiltration presents no local contrast and is missed, while normal tissue
containing fibrous boundaries triggers false alarms. It also accounts for the calibration
problem above — the model is not uncertain when wrong, it is confidently wrong.

## Known limitations

- **Attention falls outside the labeled region.** PCam labels are determined by the center
  32×32 px, but Grad-CAM shows attention frequently at patch edges. The model may be responding
  to tissue that has no bearing on the ground-truth label.
- **Subsampled training set.** 60,000 of 262,144 available training patches were used. More data
  would likely improve results.
- **Short training schedule.** 3 epochs, no learning-rate schedule, no early stopping, no
  hyperparameter search.
- **Threshold selected on the test set.** The 95%-sensitivity thresholds were read off the test
  ROC curve. A clean protocol would select them on validation and report the resulting test
  performance.
- **Grad-CAM run on EfficientNet-B0 only.**
- **Single run per model.** No seed variation, so differences between the two backbones are not
  established as statistically meaningful.

## Next step

Center-crop patches to the 32×32 labeled region (or apply a center-weighted crop) before
training, so the model is constrained to the area that actually determines the label. Grad-CAM
evidence of edge attention motivates this directly.

## Files

| File | Contents |
|---|---|
| `histopathology_cancer_detection.ipynb` | Full pipeline: data, training, evaluation, Grad-CAM |
| `resnet18_best.pt` | Best ResNet-18 checkpoint by validation AUROC |
| `efficientnet_b0_best.pt` | Best EfficientNet-B0 checkpoint by validation AUROC |
| `test_metrics.json` | Test metrics, confusion matrices, Grad-CAM findings |
| `gradcam_*.png` | Attention maps for correct predictions and both error types |

## Reproducing

The dataset is not included in this repository. It is downloaded automatically by the notebook
from Hugging Face:

```python
from datasets import load_dataset
pcam = load_dataset("1aurent/PatchCamelyon")
```

Run the notebook top to bottom on a GPU runtime. Total runtime is approximately 50 minutes on a
Tesla T4: ~3 min dataset download, ~19 min per model for training, ~4 min test evaluation, ~5
min Grad-CAM.

## References

- Veeling, Linmans, Winkens, Cohen, Welling. *Rotation Equivariant CNNs for Digital Pathology.*
  arXiv:1806.03962
- Ehteshami Bejnordi et al. *Diagnostic Assessment of Deep Learning Algorithms for Detection of
  Lymph Node Metastases in Women With Breast Cancer.* JAMA 318(22), 2017
- Dataset: https://huggingface.co/datasets/1aurent/PatchCamelyon (CC0)
