# EMNIST Character Classification

A convolutional neural network for recognising 26 handwritten English letters (A–Z) from 28 × 28 grayscale EMNIST images. The notebook covers the complete classification workflow from data inspection to model evaluation and an optional interactive drawing demo.

**Technologies:** Python, TensorFlow, Keras, scikit-learn, NumPy, pandas, Matplotlib, Seaborn, Gradio

**Academic module:** Deep Learning — Singapore Polytechnic

## Approach

- Inspect class distributions, invalid labels, duplicated rows and pixel values.
- Clean the dataset, normalise pixels and reshape the images into a single-channel CNN input. Use a stratified 70/15/15 train/validation/test split.
- Compare a baseline CNN with dropout and batch-normalisation variants.
- Explore early stopping, learning-rate reduction, data augmentation, class weights and a deeper architecture.
- Select the final model on validation performance, then evaluate it on the held-out test set.

## Results

The selected deeper CNN uses data augmentation, three convolution blocks and progressive dropout. Its recorded notebook results were:

| Metric | Recorded value |
| --- | ---: |
| Validation accuracy | 94.74% |
| Validation macro F1 | 0.9474 |
| Test accuracy | 94.98% |
| Test loss | 0.1600 |

The test split contains 13,320 images. The confusion matrix shows that visually similar letters, particularly I and L, remain challenging. These figures come from the saved notebook outputs rather than a new run.

## Repository structure

- [emnist-character-classification.ipynb](emnist-character-classification.ipynb) — analysis, training, evaluation and optional Gradio demo.
- [best_partA_cnn.weights.h5](best_partA_cnn.weights.h5) — saved weights for the selected CNN.

## Getting started

Use a Python 3.10 environment (the notebook records Python 3.10.0). Install the main dependencies:

```bash
python -m pip install jupyter tensorflow scikit-learn numpy pandas matplotlib seaborn visualkeras gradio pillow
```

The original coursework dataset is not included. Place a compatible headerless CSV, with the letter label followed by 784 pixel values, at `datasets/emnist-letters.csv`. Open the notebook from the repository root and run the cells in sequence.

```bash
jupyter notebook emnist-character-classification.ipynb
```

The saved H5 file contains weights, not a standalone model. Reconstruct the matching architecture and preprocessing from the notebook before loading it. The optional Gradio demo uses the selected model in memory.
