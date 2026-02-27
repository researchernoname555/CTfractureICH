### Table A (Main, Fair): Single Architecture (ConvNeXt-Tiny 2.5D-3 + TTA)

| Dataset | Model | Accuracy | Precision | Recall | Specificity | F2 | PR-AUC | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Windowing-Overall | ConvNeXt-Tiny | 0.7291 | 0.4143 | 0.6744 | 0.7438 | 0.5992 | 0.5842 | 0.7930 |
| Windowing-Skull | ConvNeXt-Tiny | 0.8128 | 0.6316 | 0.2791 | 0.9563 | 0.3141 | 0.5863 | 0.8071 |
| Brain-Bone-ICH | ConvNeXt-Tiny | 0.6946 | 0.4059 | 0.9535 | 0.6250 | 0.7509 | 0.7062 | 0.8874 |

### Table B (Tuned / Upper-bound): Hard Effort (Per-dataset best arch)

| Dataset | Model | Accuracy | Precision | Recall | Specificity | F2 | PR-AUC | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Windowing-Overall | Swin-T | 0.6749 | 0.3838 | 0.8837 | 0.6188 | 0.7011 | 0.5012 | 0.8305 |
| Windowing-Skull | ConvNeXt-Tiny | 0.8177 | 0.8000 | 0.1860 | 0.9875 | 0.2198 | 0.5629 | 0.8339 |
| Brain-Bone-ICH | ConvNeXt-Tiny | 0.7635 | 0.4286 | 0.3488 | 0.8750 | 0.3623 | 0.5639 | 0.8182 |
