
# PyTorch Transformer Encoder

A simple Transformer Encoder implementation using PyTorch.

This project demonstrates the core components of the Transformer Encoder architecture, including token embeddings, positional embeddings, multi-head self-attention, feed-forward networks, residual connections, and layer normalization.

## Features

- Token Embedding
- Learnable Positional Embedding
- Multi-Head Self-Attention
- Feed Forward Network (FFN)
- Residual Connections
- Layer Normalization
- Padding Mask
- Automated Tests

## Project Structure

```text
pytorch-transformer-encoder/
│
├── src/
│   ├── __init__.py
│   ├── model.py
│   └── train.py
│
├── tests/
│   └── test_model.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.13+
- PyTorch
- NumPy
- Pytest

## Installation

Clone the repository:

```bash
git clone https://github.com/nasrinsoufi/pytorch-transformer-encoder.git

cd pytorch-transformer-encoder
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install PyTorch CPU version:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies:

```bash
python -m pip install numpy pytest
```

## Run the Model

```bash
python -m src.train
```

Expected output:

```text
Input shape: torch.Size([2, 5])
Output shape: torch.Size([2, 5, 128])
```

## Run Tests

```bash
python -m pytest -v
```

## Model Architecture

Each Transformer Encoder Block contains:

1. Multi-Head Self-Attention
2. Residual Connection and Layer Normalization
3. Feed Forward Network
4. Residual Connection and Layer Normalization

The default model configuration:

| Parameter | Value |
|---|---:|
| Vocabulary Size | 1000 |
| Embedding Dimension | 128 |
| Number of Attention Heads | 4 |
| Feed Forward Dimension | 512 |
| Number of Encoder Layers | 2 |
| Maximum Sequence Length | 100 |

## Note

This is an educational implementation of a Transformer Encoder using PyTorch's built-in `nn.MultiheadAttention` layer. It is designed to demonstrate the architecture and tensor flow, not to train a production-ready language model.

