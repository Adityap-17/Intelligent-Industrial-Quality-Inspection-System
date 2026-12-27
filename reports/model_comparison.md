# Model comparison (validation set only)

| Model | Missed defects | False alarms | F1 | ROC-AUC | Latency ms |
|---|---|---|---|---|---|
| efficientnet_b0 | 0 | 0 | 1.0000 | 1.0000 | 7.0 (cuda) |
| resnet18 | 1 | 0 | 0.9957 | 0.9999 | 2.6 (cuda) |
| cnn | 13 | 0 | 0.9412 | 0.9925 | 0.8 (cuda) |