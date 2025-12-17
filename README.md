# CMT Speaker Classification

Deep Learning based Speaker Classification using BiLSTM and MOIRAI Foundation Model

## Overview

This project implements speaker classification from audio features using two approaches:
1. **BiLSTM Classifier** - Traditional deep learning approach trained from scratch
2. **MOIRAI Foundation Model** - Transfer learning using Salesforce's pre-trained time series transformer

**Task:** Classify audio segments to identify which of 9 speakers is speaking based on LPC Cepstrum coefficients.

## Results

| Metric | BiLSTM | MOIRAI |
|--------|--------|--------|
| Validation Accuracy | **100.00%** | 98.65% |
| F1 Score (Macro) | **1.0000** | 0.9892 |
| Trainable Parameters | ~640K | ~332K |
| Epochs to Converge | 8 | 24 |

### Validation Results - BiLSTM Model
![BiLSTM Results](assets/bilstm_validation_analysis.png) 

### Validation Results - MOIRAI Model  
![MOIRAI Results](assets/moirai_validation_analysis.png)

## Dataset

- **Training blocks:** 370 (split 80/20 for train/validation)
- **Test blocks:** 270
- **Classes:** 9 speakers (labeled 0-8)
- **Features:** 12 LPC Cepstrum coefficients per timestep
- **Temporal Resolution:** 0.1 second per timestep
- **Sequence Length:** Variable (7-29 timesteps)

### Class Distribution
The dataset has class imbalance:
- Speaker 2: 88 blocks (23.8%) - Dominant class
- Speaker 5: 24 blocks (6.5%) - Minority class
- Imbalance ratio: 3.67:1

![Class Distribution](assets/class_distribution.png)

### LPC Feature Statistics
- First LPC coefficient has the highest magnitude and variance (most discriminative)
- All coefficient means are within [-1, 1] range - no normalization needed

![LPC Statistics](assets/lpc_statistics.png)

## Model Architectures

### Model 1: BiLSTM Classifier

```
Input (batch, seq_len, 12)
        ↓
Bidirectional LSTM
(2 layers, 128 hidden → 256-dim)
        ↓
MLP Classifier (256 → 128 → 9)
        ↓
Output (9 speaker classes)
```

**Key Features:**
- Bidirectional processing captures past & future context
- `pack_padded_sequence` for efficient variable-length processing
- Dropout (0.3) for regularization
- Trained from scratch (~640K total parameters)

### Model 2: MOIRAI Foundation Model

```
Input (LPC coefficients)
        ↓
Input Projection (12 → 384)
        ↓
MOIRAI TransformerEncoder (pre-trained, frozen)
        ↓
Mean Pooling
        ↓
MLP Classifier (384 → 512 → 256 → 9)
        ↓
Output (9 speaker classes)
```

**Key Features:**
- Uses Salesforce's MOIRAI-1.0-R-small (~13.8M parameters, frozen)
- Transfer learning - only classifier head is trained (~332K parameters)
- Pre-trained on 27 billion time series observations

## Project Structure

```
cmt_speaker_classification/
├── data/                           # Data files
│   ├── train.txt
│   ├── test.txt
│   └── train_block_labels.txt
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Data loading & preprocessing
│   ├── visualization.py           # Visualization utilities
│   └── models/
│       ├── __init__.py
│       ├── base_model.py          # Base Lightning module
│       ├── conventional_ml.py     # BiLSTM/CNN/Statistical models
│       └── foundation_model.py    # MOIRAI foundation model
├── configs/
│   ├── conventional_ml.yaml       # Config for BiLSTM
│   └── foundation_model.yaml      # Config for MOIRAI
├── outputs/                        # Generated results
├── checkpoints/                    # Model checkpoints
├── train.py                        # Training script
├── evaluate_model.py               # Evaluation & prediction script
├── visualize.py                    # Data visualization script
└── requirements.txt                # Dependencies
```

## Installation

### Prerequisites
- Python 3.11
- CUDA-capable GPU (optional, for faster training)

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/cmt-speaker-classification.git
cd cmt-speaker-classification

# Create virtual environment
conda create -n cmt python=3.11
conda activate cmt

# Install dependencies
pip install -r requirements.txt

# For MOIRAI model, install uni2ts
pip install uni2ts
```

## Usage

### 1. Visualize Data

```bash
python visualize.py
```

Generates data exploration plots in `outputs/` folder.

### 2. Train Models

**BiLSTM Model:**
```bash
python train.py --config configs/conventional_ml.yaml --name lstm_baseline
```

**MOIRAI Model:**
```bash
python train.py --config configs/foundation_model.yaml --name moirai_model
```

### 3. Evaluate & Generate Predictions

```bash
# For BiLSTM
python evaluate_model.py \
    --checkpoint "checkpoints/lstm_baseline/best-*.ckpt" \
    --split both \
    --output-dir outputs/lstm_eval

# For MOIRAI
python evaluate_model.py \
    --checkpoint "checkpoints/moirai_model/best-*.ckpt" \
    --split both \
    --output-dir outputs/moirai_eval
```

**Output files:**
- `validation_predictions_vs_labels.csv` - Predictions with ground truth
- `validation_confusion_matrix.csv` - Confusion matrix
- `validation_analysis.png` - Visual analysis plots
- `test_predictions.csv` - Test set predictions

## Training Configuration

### BiLSTM
- Optimizer: AdamW
- Learning Rate: 0.001
- Weight Decay: 0.0001
- Loss: Cross-Entropy
- Batch Size: 32
- Early Stopping: Patience 15

### MOIRAI
- Optimizer: AdamW  
- Learning Rate: 0.0005
- Weight Decay: 0.0001
- Loss: Cross-Entropy
- Batch Size: 32
- MOIRAI Encoder: Frozen

### Regularization Techniques
- Dropout (0.3)
- Batch Normalization
- Weight Decay (L2)
- Early Stopping
- Gradient Clipping

## Tech Stack

- **Python 3.11**
- **PyTorch 2.3**
- **PyTorch Lightning 2.x**
- **uni2ts** (MOIRAI)
- **Weights & Biases** (optional logging)

## Key Insights

1. **LPC features are highly discriminative** - Both models achieved excellent accuracy
2. **Simple models can excel on small datasets** - BiLSTM outperformed the foundation model
3. **Transfer learning works** - MOIRAI achieved 98.65% with minimal training

## Recommendations

- **Production:** Use BiLSTM - simpler, faster, perfect accuracy on this dataset
- **New domains:** Consider MOIRAI - better generalization potential with transfer learning
- **Further experiments:** Try Statistical Feature Extractor, 1D-CNN, or ensemble methods

## Author

Tanmay Asthana

## License

MIT License