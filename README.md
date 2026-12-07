# IMDB Sentiment Analysis with TensorFlow

Binary movie review sentiment classification using TensorFlow and Keras, featuring neural network training, error analysis, and sequence length optimization.

## Project Overview

This project explores sentiment classification using the IMDB movie review dataset. The goal is to classify movie reviews as positive or negative while investigating how sequence length affects model performance.

The project follows an iterative machine learning workflow: baseline training, evaluation, error analysis, hypothesis formulation, and model improvement.

## Dataset

- **Dataset:** IMDB Movie Reviews (Keras)
- **Training samples:** 25,000
- **Test samples:** 25,000
- **Classes:** Positive (1), Negative (0)
- **Vocabulary size:** 10,000 words
- **Sequence lengths investigated:** 200 and 400 tokens

## Model Architecture

The neural network uses:

1. Embedding layer (10,000 vocabulary size, 16 dimensions)
2. GlobalAveragePooling1D
3. Dense layer (16 units, ReLU)
4. Output layer (1 unit, Sigmoid)

**Training configuration:**

- Optimizer: Adam
- Loss: Binary Crossentropy
- Batch size: 32
- Early Stopping: Monitor validation loss, patience of 2, restore best weights

## Experimental Results

| Metric          | 200 Tokens | 400 Tokens |
| --------------- | ---------: | ---------: |
| Test Accuracy   |     85.98% | **88.25%** |
| Test Loss       |     0.3279 | **0.2872** |
| False Negatives |      2,025 |  **1,595** |
| False Positives |      1,481 |  **1,343** |
| Total Errors    |      3,506 |  **2,938** |

Increasing sequence length from 200 to 400 tokens improved test accuracy by approximately 2.27 percentage points.

## Error Analysis

The baseline model exhibited a higher false negative rate on longer positive reviews.

| Review Length       | 200-Token Model FN Rate | 400-Token Model FN Rate |
| ------------------- | ----------------------: | ----------------------: |
| Short (≤200 tokens) |                  11.98% |                  11.17% |
| Long (>200 tokens)  |                  22.44% |              **15.11%** |

Of the 430 fewer false negatives, 370 came from reviews longer than 200 tokens.

These results suggest that truncation may remove important sentiment information. Further controlled experiments would be needed to isolate the effect conclusively.

## Inference

The project includes a custom inference function that converts raw English text into token IDs, applies sequence padding, and predicts sentiment using the trained model.

The model outputs a positive-class probability, which is converted into a Positive or Negative prediction using a threshold of 0.5.

**Note:** The custom encoder uses basic whitespace tokenization and may not reproduce the original IMDB preprocessing exactly.

## Project Structure

```text
imdb-sentiment-analysis/
├── notebooks/
│   └── imdb_sentiment_analysis.ipynb
├── models/
│   └── imdb_sentiment.keras
├── README.md
├── requirements.txt
└── .gitignore
```

## Technologies

Python, TensorFlow, Keras, NumPy, scikit-learn, Jupyter Notebook

## Key Learnings

- Neural network training with Keras
- Word embeddings and sequence preprocessing
- Early Stopping and overfitting
- Confusion matrix and classification error analysis
- Hypothesis-driven experimentation
- Custom-text inference
- Model serialization and loading

## Future Improvements

- More robust text tokenization
- LSTM and Transformer-based architecture comparisons
- Repeated experiments with multiple random seeds
- Dedicated validation data for model selection
- More extensive evaluation on unseen real-world reviews

## Installation & Usage

Clone the repository:

```bash
git clone https://github.com/Emreert17/imdb-sentiment-analysis.git
cd imdb-sentiment-analysis
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `notebooks/imdb_sentiment_analysis.ipynb`.
