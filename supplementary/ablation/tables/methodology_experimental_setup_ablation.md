## Methodology

### Overview (linked to Tables A and B, and Grad-CAM figure)
We frame the task as slice-level binary classification from head CT. We keep comparisons fair by using a single-window input per dataset and separating two reporting protocols. The main protocol fixes the architecture and training recipe across all three windowing variants, and the results are summarized in Table A. The tuned protocol allows dataset-specific choices such as a deeper 2.5D context and a stronger imbalance loss, and the results are summarized in Table B. For qualitative analysis, we present Grad-CAM overlays as a figure comparing the same patient and slice across windowing variants and including both correct and failure cases.

### Problem formulation
We study binary classification at the CT slice level. Each sample is indexed by a patient identifier (PatientNumber) and a slice identifier (SliceNumber), with a binary target Fracture_Yes_No in {0, 1}. Given an input slice (and optional neighboring slices), the network outputs a scalar logit. A sigmoid maps the logit to a probability that is used for threshold-based classification and for ranking-based metrics.

### 2.5D input construction
We use a 2.5D representation to provide limited through-plane context while retaining standard 2D backbones. For a target slice i and an odd stack depth D, the input stack is defined as [i - (D - 1)/2, ..., i + (D - 1)/2]. If a neighboring slice is missing, we substitute the center slice to keep the channel count fixed. All slices are stored as single-channel windowed images.

For D = 3, the three grayscale slices are stacked into a 3-channel pseudo-RGB image. For D > 3, the resized grayscale slices are concatenated along the channel dimension to form a D-channel tensor.

### Preprocessing and data augmentation
To reduce background and standardize the field of view, we optionally crop the head region. A foreground mask is computed on the center slice by thresholding pixel intensity at 0.05 after scaling to [0, 1]. We take the tight bounding box of the mask and expand it by 12 pixels on each side. The cropped image (and its full slice stack) is resized to a fixed resolution, using 224 for baseline and medium-effort experiments and 320 for hard-effort experiments.

During training, we apply stack-consistent augmentation: random affine transforms (rotation up to 8 degrees, translation up to 0.02 of image size, and scale jitter up to 0.05), mild photometric jitter (brightness and contrast up to 0.05), gamma jitter (up to 0.10), Gaussian blur (probability 0.15, sigma in [0.1, 0.6]), and Gaussian noise (probability 0.25, std up to 0.01). For 2.5D inputs, we additionally apply neighbor dropout (probability 0.10), where adjacent slices are randomly replaced by the center slice to improve robustness to weak or missing neighbors. We do not use random horizontal flips during training. At inference, we optionally apply test-time augmentation (TTA) by horizontal flipping the input and averaging logits between the original and flipped views.

All inputs are normalized using a fixed mean and standard deviation (mean 0.485, std 0.229). For multi-channel inputs, the same mean and standard deviation are replicated across channels.

### Network architectures
We evaluate ImageNet-pretrained backbones implemented in torchvision: ResNet-50, VGG-16, ConvNeXt-Tiny, and Swin-T. For each backbone, the classification head is replaced with a single-output linear layer to produce one logit per sample.

When the input has more than three channels, we replace the first convolution to accept D channels. The new weights are initialized by replicating the pretrained RGB weights across channels. This preserves the pretrained initialization while allowing larger 2.5D contexts.

### Optimization, imbalance handling, and losses
We address class imbalance using two complementary mechanisms. First, we apply weighted sampling via WeightedRandomSampler, where positive samples receive weight neg/pos and negative samples receive weight 1. Second, we use an imbalance-aware loss.

We use focal loss as the baseline objective (gamma = 2.0, alpha = 0.75). For class-balanced variants, we compute alpha from class counts using the effective number of samples with beta = 0.9999. For hard-effort experiments, we also use LDAM, where class-dependent margins are computed from class counts (max_m = 0.5) and applied to logits before computing the binary cross-entropy. LDAM can be combined with class-balanced alpha to further emphasize minority examples.

### Threshold selection, ensembling, and global threshold lock
For each trained model, we select a decision threshold on the validation set by sweeping thresholds from 0.05 to 0.95 in steps of 0.01 and choosing the threshold that maximizes F2. The selected threshold is then applied to the held-out test set.

When multiple random seeds are trained, we form an ensemble by selecting the top K runs according to validation F2 and averaging predicted probabilities per slice. Unless stated otherwise, K = 3. To reduce threshold degrees of freedom across datasets, we optionally lock a single global threshold. This global threshold is computed by pooling ensemble validation predictions from all datasets and selecting the threshold that maximizes F2 on the pooled validation set.

### Evaluation metrics
We report slice-level metrics on the test set: accuracy, precision, recall (sensitivity), specificity, F2 score, area under the precision-recall curve (PR-AUC), and area under the receiver operating characteristic curve (ROC-AUC). F2 prioritizes recall and is defined as F2 = (1 + 2^2) * (precision * recall) / (2^2 * precision + recall).

### Explainability with Grad-CAM
For qualitative analysis, we use Grad-CAM on a fixed target layer per architecture. The Grad-CAM heatmap is saved as a numeric array and also rendered as a color overlay on the center slice using percentile-based normalization. This visualization is used for interpretability and failure-case inspection, not for model selection.

## Experimental setup

### Datasets
We compare three single-window datasets that share slice indexing and labels but differ in windowing and preprocessing: Windowing-Overall, Windowing-Skull, and Brain-Bone-ICH. All experiments use the same label definition (Fracture_Yes_No) and the same sample indexing (PatientNumber, SliceNumber).

### Splits and missing-sample filtering
We use the provided patient-level train and test split files. Because some slices are missing in a given dataset directory, we filter each split to retain only samples with available images. Validation is created by a patient-level stratified split from the filtered training set with val_ratio = 0.2. We rebuild the validation split after filtering and enforce minimum class counts on validation patients (min_pos = 2, min_neg = 2) to make threshold selection well-defined.

After filtering, the split sizes are consistent across the three windowing variants: 2,010 training slices (55 patients; 13 positive patients), 486 validation slices (14 patients; 3 positive patients), and 203 test slices (6 patients; all positive). Since the test split contains only positive patients, patient-level ROC-AUC and PR-AUC on the test set are undefined. For this reason, we report slice-level ROC-AUC and PR-AUC on the test set and treat patient-level evaluation as out of scope for this split.

### Training details
Unless otherwise stated, we train with AdamW (learning rate 1e-4, weight decay 1e-2) and a cosine annealing learning rate schedule with T_max = 50. We train for up to 50 epochs and apply early stopping with patience 8 based on validation F2. Mixed precision is enabled when CUDA is available.

Batch size depends on backbone and context depth. For 2.5D-3 at 224 resolution, we use batch size 8. For 2.5D-5 at 224 resolution, we use batch size 4 for ConvNeXt-Tiny and 2 for Swin-T. For 2.5D-9 at 320 resolution, we use batch size 2 for ConvNeXt-Tiny and 1 for Swin-T.

### Main protocol for MICCAI (fair setting, Table A)
The main dataset comparison is performed under a fixed architecture and training recipe across all datasets to isolate the effect of the windowing pipeline. This protocol corresponds to Table A. We use ConvNeXt-Tiny with 2.5D-3 input and TTA, and we select thresholds by validation F2 on the filtered validation set.

Table A reports slice-level test metrics under this fixed setting:

| Dataset | Model | Accuracy | Precision | Recall | Specificity | F2 | PR-AUC | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Windowing-Overall | ConvNeXt-Tiny | 0.7291 | 0.4143 | 0.6744 | 0.7438 | 0.5992 | 0.5842 | 0.7930 |
| Windowing-Skull | ConvNeXt-Tiny | 0.8128 | 0.6316 | 0.2791 | 0.9563 | 0.3141 | 0.5863 | 0.8071 |
| Brain-Bone-ICH | ConvNeXt-Tiny | 0.6946 | 0.4059 | 0.9535 | 0.6250 | 0.7509 | 0.7062 | 0.8874 |

### Tuned protocol (upper bound, Table B)
We also report tuned results as an upper bound. This protocol corresponds to Table B. In this setting, we allow dataset-specific architecture choices and context depths, use stronger imbalance losses (LDAM with class-balanced alpha), and optionally apply one round of hard-negative mining. These results are not intended as a controlled comparison of windowing alone.

Table B reports slice-level test metrics for the tuned setting (per-dataset best architecture):

| Dataset | Model | Accuracy | Precision | Recall | Specificity | F2 | PR-AUC | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Windowing-Overall | Swin-T | 0.6749 | 0.3838 | 0.8837 | 0.6188 | 0.7011 | 0.5012 | 0.8305 |
| Windowing-Skull | ConvNeXt-Tiny | 0.8177 | 0.8000 | 0.1860 | 0.9875 | 0.2198 | 0.5629 | 0.8339 |
| Brain-Bone-ICH | ConvNeXt-Tiny | 0.7635 | 0.4286 | 0.3488 | 0.8750 | 0.3623 | 0.5639 | 0.8182 |

Hard-negative mining is implemented as a single additional training round. After an initial run, we perform inference on the training split, identify false positives and false negatives using the run threshold, and oversample these hard examples by repeating them in the next training CSV before retraining with the same hyperparameters.

## Ablation study

### A1: Windowing variant under a fixed model
We compare Windowing-Overall, Windowing-Skull, and Brain-Bone-ICH using a single fixed backbone and training recipe. This isolates the effect of the windowing pipeline from model capacity. We report slice-level metrics on the test set using the threshold selected on the filtered validation set (Table A).

### A2: Backbone choice at fixed context
We compare ResNet-50, VGG-16, and ConvNeXt-Tiny under 2.5D-3 input and the same optimization settings. This isolates architectural inductive bias while holding the input representation and training recipe constant.

### A3: Effect of TTA
We evaluate the impact of horizontal-flip TTA by comparing inference with and without TTA for the same checkpoint. All other components, including threshold selection, remain unchanged.

### A4: Context depth
We study the effect of increasing the 2.5D context by varying stack depth (3, 5, 9). For each depth, the model input channel count is set to D and the first convolution is replaced accordingly. We keep preprocessing and optimization fixed, adjusting only batch size when required by memory constraints.

### A5: Loss function for imbalance
We compare focal loss, class-balanced focal loss (beta = 0.9999), and LDAM (max_m = 0.5, s = 1.0) with class-balanced alpha. We keep the sampler and the threshold selection protocol fixed to isolate the effect of the loss.

### A6: Multi-seed ensembling
For medium and hard-effort settings, we train multiple seeds (13, 42, 123). We select the top K runs by validation F2 and average their probabilities to form an ensemble prediction. We report ensemble results and note whether improvements come from reduced variance or consistent per-dataset gains.

### A7: Global threshold lock
We evaluate a single global threshold computed from pooled ensemble validation predictions across datasets. This reduces per-dataset threshold tuning and provides a stricter fairness constraint. We report the tradeoff between overall F2 and per-dataset sensitivity and specificity.

### A8: One-round hard-negative mining
We evaluate one round of hard-negative mining that oversamples false positives and false negatives from the training split and retrains the model. We compare performance before and after mining using the same validation split, threshold protocol, and evaluation metrics.
