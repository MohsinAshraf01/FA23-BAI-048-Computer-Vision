# CV Lab 14: Ulcer Detection with Three Detector Paradigms

This notebook compares three generations of object detectors on the same task: finding ulcers in endoscopy-style images.

| Paradigm | Model |
|---|---|
| Classical ML | Sliding window + image pyramid + HOG / LBP / HSV features + Linear SVM, with hard negative mining |
| Deep CNN | **YOLO11-n** (FPN/PAN neck, uses NMS) |
| Vision Transformer | **RT-DETR-L** (Hungarian matching, no NMS) |

All three are trained and tested on the same splits and measured with the same COCO-style evaluation, so the results can be compared directly.

---

## What the notebook does

1. **Dataset.** It generates a synthetic endoscopy dataset (320×320 mucosa images with ulcers and specular glare). About 40% of the ulcers are tiny (< 32² px), and some images have ulcers packed close together. You can also use a real dataset in YOLO format from Google Drive or a zip file.
2. **Core detection maths from scratch.** IoU, GIoU, greedy NMS and COCO mAP (AP_small / medium / large) are written in NumPy and checked against `torchvision`.
3. **Classical detector.**
   - 32×32 window over an 11-level image pyramid
   - HOG + uniform LBP + HSV colour histograms (computed with integral images for speed)
   - Linear SVM trained on healthy tissue and glare spots as negatives
   - One round of **hard negative mining**, with a before/after comparison
4. **Deep detectors.** YOLO11-n and RT-DETR-L are fine-tuned with Ultralytics (mosaic + copy-paste augmentation).
5. **Analysis.**
   - Training and convergence curves
   - Error breakdown: glare / localisation / background false positives
   - Recall on clustered ulcers at different NMS IoU thresholds, compared with RT-DETR, which needs no NMS
   - Prediction stability
   - Side-by-side visual comparison on clustered and heavy-glare images
6. **Stage 4 hand calculation.** IoU, GIoU and NMS are worked out step by step on real predicted boxes and checked against the code.
7. **Benchmark table.** mAP, AP by object size, false positives per image, glare FPs, precision, recall and FPS for all three detectors.
8. **Written answers.** The notebook answers three questions: NMS vs. DETR for clustered ulcers, image pyramids vs. FPN, and the clinical trade-off between false positives and false negatives.

---

## Results (synthetic data, Tesla T4, 320 px, 60 test images / 119 ulcers)

| Detector | mAP@0.50 | mAP@0.50:0.95 | AP_small | AP_medium | AP_large | FPS |
|---|---|---|---|---|---|---|
| YOLO11-n | 0.958 | 0.826 | 0.668 | 0.914 | 0.979 | 81.9 |
| RT-DETR-L | **0.979** | **0.847** | **0.671** | **0.956** | **0.992** | 33.3 |
| Classical (HOG/LBP + SVM) | see `outputs/benchmark_table.md` | | | | | ~0.5 |

**Key takeaways**
- RT-DETR scores highest at every object size, but YOLO11-n runs about 2.5× faster.
- Tiny ulcers are the hardest case for every model (AP_small ≈ 0.67).
- The classical pipeline is far slower (about 0.5 FPS) because it computes features for every window at every pyramid level. That gap is the main reason detectors moved to FPNs.

> Results come from a synthetic dataset and are not clinical performance figures.

---

## Running it

### Google Colab (recommended)
1. Upload `LAB-14_computer_vision.ipynb` to [Google Colab](https://colab.research.google.com).
2. Go to **Runtime → Change runtime type → GPU**.
3. Run all cells. Dependencies (`ultralytics`, `tabulate`) install automatically.

### Locally
```bash
pip install ultralytics tabulate opencv-python scikit-image scikit-learn pandas matplotlib torch torchvision
jupyter notebook LAB-14_computer_vision.ipynb
```
Without a GPU, the notebook automatically trains for fewer epochs.

### Configuration
Edit the first lines of the main cell:

```python
DATA_SOURCE   = "synthetic"   # "synthetic" | "drive" | "zip"
DRIVE_DATASET = "/content/drive/MyDrive/ulcer_dataset"
ZIP_PATH      = "/content/ulcer_dataset.zip"
SAVE_TO_DRIVE = False
```

A real dataset should follow the YOLO layout:
```
ulcer_dataset/
├── images/{train,val,test}/
└── labels/{train,val,test}/   # class cx cy w h (normalised)
```

Other options:
- `LAB_SMOKE=1`: quick 2-epoch run to test the pipeline
- `CFG["RETRAIN"] = True`: ignore cached weights and train again

---

## Outputs

Everything is saved to `outputs/`:

| File | Contents |
|---|---|
| `00_dataset_samples.png` | Sample images with ground-truth boxes |
| `01_hard_negative_mining.png` | False-positive types and precision/recall before and after HNM |
| `02_training_curves.png` | YOLO11 and RT-DETR loss / mAP curves |
| `03_convergence.png` | Convergence comparison |
| `04_qualitative_comparison.png` | All three detectors on clustered and heavy-glare images |
| `05_stage4_boxes.png` | Boxes used for the IoU / GIoU / NMS hand calculation |
| `benchmark_table.csv` / `.md` | Final comparison table |
| `results.json` | All tables, thresholds and Stage 4 values |
| `runs/` | Ultralytics training runs and weights |

---

## Tech stack
Python · PyTorch · Ultralytics (YOLO11, RT-DETR) · OpenCV · scikit-image · scikit-learn · NumPy · pandas · Matplotlib

## Authors
- **Mohsin Ashraf**
- **Shumail**

Computer Vision Lab 14, COMSATS University
