# Wafer Defect Classifier

A small convolutional neural network that sorts 26×26 semiconductor wafer maps into eight classes: seven defect patterns and "none".

Mini project for EE 267, San José State University, Fall 2025. By Eugenio Pasos.

## The problem

About 94% of the 14,366 wafers have no defect, and some defect types have only a handful of examples (16 for Near-full). A model can score over 90% accuracy by always answering "none", so accuracy alone says little.

## Approach

- **Clean split.** Exact duplicate images are removed, leaving 11,206 unique wafers. The data is split into training, validation, and test sets before any resampling.
- **Balanced training data.** In the training set only, "none" is cut to 3,000 samples and each defect is oversampled to 800, with random flips, rotation, and noise.
- **More detail kept.** There is only one pooling layer, so feature maps stay at 13×13 and thin scratches are not averaged away.

## Results

Tested on 2,242 wafers the model never saw, with the original class balance. Macro F1 averages all classes equally, so it reflects the rare defects.

| | Test accuracy | Macro F1 |
| :-- | --: | --: |
| Earlier training settings | 90.1% | 0.676 |
| **Current model** | **95.9%** | **0.749** |

| Class | Precision | Recall | F1 | Test samples |
| :-- | --: | --: | --: | --: |
| Center | 0.49 | 1.00 | 0.65 | 17 |
| Edge-Loc | 0.79 | 0.71 | 0.75 | 52 |
| Edge-Ring | 1.00 | 0.60 | 0.75 | 5 |
| Loc | 0.79 | 0.69 | 0.74 | 55 |
| Near-full | 1.00 | 1.00 | 1.00 | 2 |
| Random | 0.85 | 0.92 | 0.88 | 12 |
| Scratch | 0.16 | 0.50 | 0.24 | 12 |
| None | 0.99 | 0.98 | 0.98 | 2,087 |

Scratch is still the hardest class: the model finds half of them and raises 32 false alarms. Scores for the rarest classes rest on very few test wafers. The single Donut wafer is dropped, since one example cannot be split.

## Run it

The dataset is not included because it is too large for GitHub. Place `waferdata.pkl` in this folder: a pandas DataFrame with an `images` column (3×26×26 arrays) and a `labels` column. Only load pickle files from a source you trust, since they can run code.

```bash
pip install -r requirements.txt
python main.py    # train and evaluate
python table.py   # plot the confusion matrix and class distribution
```

## Files

| File | Contents |
| :-- | :-- |
| `main.py` | Final model: balancing, training, and evaluation |
| `table.py` | Plots the confusion matrix and class distribution |
| `confusion_matrix.csv` | Test results saved by `main.py` |
| `experiments/` | Earlier versions, kept for reference (`main3.py` is unfinished and does not run as is) |
| `docs/` | Original course report and slides (their results are from an earlier version of the code) |

ChatGPT and Gemini were used to help write the code and report.
