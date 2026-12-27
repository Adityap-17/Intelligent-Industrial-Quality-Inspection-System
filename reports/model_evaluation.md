# Model evaluation: casting defect classifier

## Data
1,300 original 512x512 images (781 defective, 519 OK). Duplicate groups kept
within one split. Train 910, validation 195, test 195. Seed 42.

## Validation comparison (used to choose the model)
| Model | Missed defects (of 117) | False alarms (of 78) | F1 | ROC-AUC | Latency (RTX 3050 Laptop) |
|---|---|---|---|---|---|
| Custom CNN | 13 | 0 | 0.9412 | 0.9925 | 0.8 ms |
| ResNet18 | 1 | 0 | 0.9957 | 0.9999 | 2.6 ms |
| EfficientNet-B0 (chosen) | 0 | 0 | 1.0000 | 1.0000 | 7.0 ms |

Latency is for the model only, without image loading.

## Test set (evaluated once, after model and thresholds were fixed)
Model: efficientnet_b0@2026-12-23T06:50:10.030382+00:00

- Accuracy, precision, recall, F1, ROC-AUC: 1.0
- Missed defects: 0 of 117 (95% upper bound on miss rate: 3.2%)
- False alarms: 0 of 78 (95% upper bound on false-alarm rate: 4.7%)
- Decisions: 117 Defective, 78 Accepted, 0 Manual Review

## Decision settings
Accept at defect probability <= 0.05, Defective at >= 0.95, otherwise Manual
Review. Temperature 1.0. Minimum similarity to training images: 0.788.
The thresholds are policy choices; there were no errors to tune them on.

## Limitations
- One part type, top view, from a single dataset. Performance on other parts,
  cameras or lighting is unknown.
- No part IDs. Photos of the same part may appear in different splits, which
  could make results optimistic.
- Mean brightness differs by class. Images are standardised, but background
  differences may remain.
- Grad-CAM was checked on 6 validation images only. It is not a defect mask.
- Confidence scores are not shown to be reliable, and the Manual Review band
  has not been exercised by real borderline images.
- The dataset licence should be confirmed before publishing images or weights.
