# Deep Learning Projects

This repository contains implementations of various Deep Learning experiments using Python and PyTorch.

## Experiment 1: Feed-Forward Neural Network on MNIST

### Objective
To implement and evaluate a feed-forward neural network for handwritten digit classification using the MNIST dataset.

### Model Architecture
- Input layer: 784 neurons
- Hidden layer 1: 128 neurons with ReLU
- Hidden layer 2: 64 neurons with ReLU
- Output layer: 10 neurons

### Technologies Used
- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib

### Features
- MNIST dataset loading and preprocessing
- Neural network training and evaluation
- Learning rate comparison: 0.1, 0.01 and 0.001
- Model checkpoint saving
- Training loss visualization
- Handwritten digit prediction using a saved model

### Project Structure

```text
DeepLearningProjects/
├── src/
│   ├── config.py
│   ├── datasets/
│   ├── engine/
│   └── models/
├── outputs/
│   └── MNIST/
├── main.py
├── predict.py
├── requirements.txt
└── README.md
```

### Dataset
The MNIST dataset is downloaded automatically using Torchvision. Dataset files are excluded from this repository.

### How to Run

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies.
4. Run `main.py` to train the model.
5. Run `predict.py` to test handwritten digit images.

### Future Development
- Convert the trained PyTorch model to ONNX.
- Validate ONNX inference.
- Develop a Flutter mobile application.
- Integrate ONNX Runtime for on-device inference.
- Implement Android native integration using Kotlin.
