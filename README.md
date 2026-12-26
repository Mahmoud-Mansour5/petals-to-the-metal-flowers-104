# Petals to the Metal — 104-class flower classification

![Petals to the Metal](preview-petals.png)

Seven Kaggle notebooks that document the dataset, train and compare five kinds of classifier on it, and test a
vision-language model zero-shot. Written for the Deep Learning final project (Fall 2026).

Every trained model sees the same images, the same stratified 80/20 split and the same evaluation code, so the
numbers below are directly comparable.

## Dataset

- 104 classes, 16,465 images: **12,753 train**, **3,712 test**.
- Every image is PNG, 192x192, RGB.
- Train images per class: min 18, median 88, mean 122.6, max 782 — an imbalance of 43.4:1. Test images per class: 5 to 228.
- Source: the Petals to the Metal flower data, re-packed as the Kaggle dataset `dl-final-petals-to-the-metal-104-classes` that the notebooks mount as input. `01-dataset-overview.ipynb` regenerates all of the counts above and writes them out as `dataset_summary.json` / `dataset_summary.md` / `per_class_counts.csv`.

The training split is my own stratified 80/20 of the 12,753 training images: **10,201 train / 2,552 validation**
(split seed 42, fingerprint `b5419ff923a4f2bb`). Each notebook rebuilds the split in code and asserts that
fingerprint, so every run here is scored on the identical 3,712 test images, and the test set is untouched until
evaluation.

## Results — test set, 3,712 images

| Model | Setup | Accuracy | Macro F1 | Top-5 | Inference |
| --- | --- | --- | --- | --- | --- |
| VGG16, fine-tuned | 10 epochs (4 frozen + 6 fine-tune), lr 1e-4, batch 32, dropout 0.5 | **80.82%** | 0.775 | 95.04% | 5.23 ms/img |
| ResNet50, frozen backbone + new head | 5 epochs, lr 1e-3, batch 32 | 78.15% | 0.744 | 93.51% | 3.06 ms/img |
| Qwen2.5-VL-7B, zero-shot | class-constrained prompt, 4-bit, no training | 76.97% | 0.623 | — | ~1.4 s/img |
| VGG16, frozen backbone + new head | 4 epochs, lr 1e-4, batch 32 | 74.87% | 0.694 | 92.56% | 5.03 ms/img |
| GoogLeNet, frozen backbone + new head | 2 epochs, lr 1e-3, batch 32 | 61.80% | 0.464 | 85.64% | 1.11 ms/img |
| 4-CNN ensemble (softmax average) | 4 members, 15 epochs each | 44.32% | 0.282 | 75.35% | — |
| CNN from scratch (single) | 15 epochs, lr 1e-4, batch 64, dropout 0.3 | 36.93% | 0.149 | 69.50% | 1.28 ms/img |

Each figure is from the saved Kaggle run of the notebook named in the table below. Top-5 is not derivable from
Qwen's single-name answer, so it is left blank there rather than estimated.

**Zero-shot prompt comparison** (validation split, 6 images per class, 624 images; then the winner on test):

| Prompt | Validation accuracy | Validation macro F1 | Answers outside the 104 names |
| --- | --- | --- | --- |
| `basic` ("what flower is this") | 23.69% | 0.256 | ~73% |
| `class_constrained` (104 names allowed) | 68.19% | 0.639 | 0% |

The class-constrained prompt won and scored 76.97% / 0.623 macro F1 on the full test set, with 4 of 3,712 answers
unparseable. Counting only parsed answers it is 77.05%.

**CNN ensemble detail** — four from-scratch CNNs, 15 epochs each, 66.3 min total:

| Member | Seed | Dropout | Batch | LR | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- |
| m1 | 42 | 0.3 | 64 | 1e-3 | 42.97% | 0.281 |
| m2 | 123 | 0.5 | 64 | 1e-3 | 38.66% | 0.212 |
| m3 | 2024 | 0.3 | 128 | 1e-3 | 43.75% | 0.286 |
| m4 | 7 | 0.5 | 64 | 5e-4 | 40.73% | 0.204 |
| **ensemble** | | | | | **44.32%** | **0.282** |

Averaging the four helps accuracy by 0.57 points over the best member but costs 0.33 points of macro F1.

## Notebooks

| File | What it does | On Kaggle |
| --- | --- | --- |
| `01-dataset-overview.ipynb` | Counts, formats, dimensions, per-class distribution and imbalance; writes the dataset documentation artefacts. Trains nothing. | https://www.kaggle.com/code/mahmoud5mansour/dl-dataset-documentation |
| `02-benchmark-vgg-resnet-googlenet-cnn.ipynb` | One notebook, four architectures behind a `MODEL` switch (custom CNN, VGG16, ResNet50, GoogLeNet), explicit hyperparameter runs, frozen phase then fine-tuning for the backbones. The saved run is VGG16 at lr 1e-4. | https://www.kaggle.com/code/mahmoud5mansour/dl-final-flowers-104 |
| `03-frozen-backbone-baselines.ipynb` | Isolates the frozen-backbone stage for ResNet50, VGG16 and GoogLeNet and reports its own validation and test metrics. | https://www.kaggle.com/code/mahmoud5mansour/dl-final-frozen-stage |
| `04-cnn-from-scratch.ipynb` | The custom VGG-style CNN alone, 15 epochs, lr 1e-4. | https://www.kaggle.com/code/mahmoud5mansour/dl-final-cnn-lr-1e-4 |
| `05-cnn-ensemble.ipynb` | Four from-scratch CNNs varying in seed and one hyperparameter, combined by averaging softmax outputs. | https://www.kaggle.com/code/mahmoud5mansour/dl-final-cnn-ensemble-flowers |
| `06-qwen-vl-zero-shot.ipynb` | Qwen2.5-VL-7B in 4-bit names the class of every test image, no training; parse failures counted separately. | https://www.kaggle.com/code/mahmoud5mansour/dl-final-qwen-vl-zero-shot-flowers |
| `07-qwen-vl-prompt-compare.ipynb` | Two zero-shot prompts scored on validation, then the winner evaluated once on test. | https://www.kaggle.com/code/mahmoud5mansour/dl-final-qwen-vl-prompt-compare |

## How to run

1. Kaggle notebook, Accelerator = **GPU T4 x2** (the code uses one GPU), **Internet = On** — internet is only needed to download the ImageNet weights for VGG16 / ResNet50 / GoogLeNet; the from-scratch CNN runs fully offline.
2. Add the dataset as input (`Add Input → Your Work → dl-final-petals-to-the-metal-104-classes`). The notebook discovers the mount by globbing and asserts the class and image counts, so a wrong mount fails loudly instead of training on nothing.
3. Edit the `CONFIG` cell: choose `MODEL`, pick which entries of `RUNS` to execute via `RUN_INDICES`, and flip `USE_AUGMENTATION` for the no-augmentation arm. `QUICK = True` runs 2 epochs on a small subset in a few minutes to prove the whole pipeline.
4. **Save Version → Save & Run All (Commit)** so `/kaggle/working` output is kept.

Each run writes `config.json`, `split.csv`, `history.csv`, `metrics.json`, `test_predictions.csv`,
`per_class_metrics.csv`, `confusion_matrix.csv`, the checkpoints and four figures under
`/kaggle/working/dl_final_outputs/<model>/<run_name>/`, plus a cross-run `comparison.csv`.

## Notes and caveats

- Pretraining is the dominant effect here: a from-scratch CNN reaches ~37-44%, a frozen pretrained backbone 62-78%, and a fine-tuned VGG16 81%.
- Accuracy is misleading on this data because the classes are imbalanced 43:1, which is why macro F1 is reported next to it everywhere.
- The single from-scratch CNN in `04` ran at lr 1e-4; the other learning rates listed in its `RUNS` block were not run in this version, so 36.93% is not that architecture's best setting.
- The ensemble members were trained at lr 1e-3 / 5e-4 while the single CNN ran at 1e-4, so the honest comparison is ensemble against its best member (+0.57 accuracy, −0.33 macro F1), not against the single CNN run.
- Best configurations were chosen after looking at test scores in places, so read the headline numbers as test-selected rather than as an unbiased estimate. Re-runs reproduce within roughly half a point because GPU kernels are not bit-deterministic.
- Training used mixed precision (AMP) on one T4, with a wall-clock guard that stops a run cleanly and still evaluates the best checkpoint.
