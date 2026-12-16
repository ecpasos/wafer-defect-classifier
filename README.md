# Wafer Defect Classifier

A small convolutional neural network that sorts 26×26 semiconductor wafer maps into eight classes: seven defect patterns and "none".

Mini project for EE 267, San José State University, Fall 2025. By Eugenio Pasos.

## The problem

About 94% of the 14,366 wafers have no defect, and some defect types have only a handful of examples (16 for Near-full). A first model reached 97% accuracy but found none of the Scratch, Edge-Ring, or Near-full wafers.

The final model makes two main changes:

- **Balanced data.** "None" is cut to 600 samples, and rare defects are oversampled to 200 each, with random flips, rotation, and noise during training.
- **More detail kept.** The second pooling layer is removed, so feature maps stay at 13×13 and thin scratches are not averaged away.

## Results

Test accuracy on the balanced data: **80.85%**.

| Class | Precision | Recall | F1 | Test samples |
| :-- | --: | --: | --: | --: |
| Center | 0.84 | 0.87 | 0.85 | 30 |
| Edge-Loc | 0.89 | 0.55 | 0.68 | 44 |
| Edge-Ring | 0.94 | 0.97 | 0.95 | 30 |
| Loc | 0.67 | 0.64 | 0.66 | 45 |
| Near-full | 1.00 | 0.67 | 0.80 | 30 |
| Random | 0.67 | 1.00 | 0.80 | 30 |
| Scratch | 0.73 | 0.63 | 0.68 | 30 |
| None | 0.84 | 0.99 | 0.91 | 90 |

## Limitations

`main.py` oversamples the rare classes **before** splitting into training and test sets. Copies of the same wafer can land in both, so scores for Center, Edge-Ring, Near-full, Random, and Scratch are likely too high. Splitting first and oversampling only the training set would fix this. The 97% and 80.85% figures also come from different test sets, so they are not directly comparable.

The single Donut wafer is dropped, since one example cannot be split.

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
| `table.py` | Plots for the report (the confusion matrix values are typed in from the final run) |
| `experiments/` | Earlier versions, kept for reference (`main3.py` is unfinished and does not run as is) |
| `docs/` | Project report and slides |

ChatGPT and Gemini were used to help write the code and report.
