| Experiment | Test Acc [95% CI] | Macro P | Macro R | Macro F1 [95% CI] | Trash F1 | Trainable params | Epochs (best) |
|---|---|---|---|---|---|---|---|
| Baseline CNN (scratch, aug, class-weighted) | 0.620 [0.570, 0.668] | 0.646 | 0.644 | 0.609 [0.559, 0.654] | 0.337 | 1,174,758 | 15 (13) |
| ResNet-18 ImageNet, full fine-tune (improved) | 0.916 [0.887, 0.942] | 0.898 | 0.921 | 0.907 [0.873, 0.939] | 0.844 | 11,179,590 | 15 (14) |
| A1: ResNet-18 without data augmentation | 0.921 [0.892, 0.947] | 0.917 | 0.912 | 0.914 [0.880, 0.943] | 0.872 | 11,179,590 | 12 (7) |
| A2: ResNet-18 from random init (no pretraining) | 0.689 [0.644, 0.734] | 0.675 | 0.693 | 0.664 [0.616, 0.709] | 0.435 | 11,179,590 | 15 (14) |
| A3: ResNet-18 frozen backbone (linear probe) | 0.702 [0.657, 0.747] | 0.697 | 0.695 | 0.675 [0.627, 0.722] | 0.387 | 3,078 | 12 (7) |
| A4: ResNet-18 without class-weighted loss | 0.923 [0.897, 0.950] | 0.932 | 0.905 | 0.916 [0.880, 0.945] | 0.865 | 11,179,590 | 15 (12) |
| A5: Baseline CNN without augmentation | 0.752 [0.710, 0.794] | 0.732 | 0.753 | 0.733 [0.686, 0.777] | 0.545 | 1,174,758 | 15 (14) |
