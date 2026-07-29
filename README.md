# Neural Network From Scratch (NumPy)

A 3-layer feedforward neural network implemented **from scratch using only NumPy** — no TensorFlow, no PyTorch. This project covers both the mathematical derivation (forward propagation + backpropagation) and its working code implementation.

![Architecture](images/architecture.png)

## Architecture

| Layer | Size | Description |
|---|---|---|
| Input  | n0 = 4 | Features (x1, x2, x3, x4) |
| Hidden 1 | n1 = 5 | Sigmoid activation |
| Hidden 2 | n2 = 5 | Sigmoid activation |
| Output | n3 = 4 | Sigmoid activation (Binary Cross-Entropy loss) |

Computation flow:

```
X -> W1 -> Z1 -> A1 -> W2 -> Z2 -> A2 -> W3 -> Z3 -> A3 -> Loss
```

## 1. Forward Propagation

**Layer 1**
```
Z1 = W1.X + b1
A1 = sigmoid(Z1)
```

**Layer 2**
```
Z2 = W2.A1 + b2
A2 = sigmoid(Z2)
```

**Layer 3 (Output)**
```
Z3 = W3.A2 + b3
A3 = sigmoid(Z3)
```

**Loss (Binary Cross-Entropy)**
```
L = -[ y*log(A3) + (1-y)*log(1-A3) ]
```

## 2. Backward Propagation

Using the chain rule, starting from the output layer and moving backward:

**Output layer (Layer 3)**
```
dL/dZ3 = A3 - y
dL/dW3 = (A3 - y) . A2^T
dL/db3 = A3 - y
```

**Hidden layer 2**
```
dL/dA2 = W3^T . (A3 - y)
dL/dZ2 = dL/dA2 * A2 * (1 - A2)
dL/dW2 = dZ2 . A1^T
dL/db2 = dZ2
```

**Hidden layer 1**
```
dL/dA1 = W2^T . dZ2
dL/dZ1 = dL/dA1 * A1 * (1 - A1)
dL/dW1 = dZ1 . X^T
dL/db1 = dZ1
```

Each weight and bias is then updated using gradient descent:
```
W = W - learning_rate * dW
b = b - learning_rate * db
```

The full handwritten derivation of these equations is available in `notes/derivation.pdf`.

## Project Structure

```
Neural-Network-From-Scratch/
│
├── notes/
│   └── derivation.pdf          # Handwritten forward & backward propagation math
│
├── src/
│   └── neural_network.py       # NeuralNetwork class (forward, backward, train, predict)
│
├── notebooks/
│   └── demo.ipynb              # Trains the network on sample data, plots loss curve
│
├── images/
│   └── architecture.png        # Network architecture diagram
│
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

1. Install requirements:
```
pip install -r requirements.txt
```

2. Run directly:
```python
from src.neural_network import NeuralNetwork
import numpy as np

X = np.random.randn(4, 100)   # 4 features, 100 samples
Y = np.random.randint(0, 2, (4, 100))  # 4 output units

nn = NeuralNetwork(n0=4, n1=5, n2=5, n3=4, learning_rate=0.5)
nn.train(X, Y, epochs=1000)

predictions = nn.predict(X)
```

3. Or open `notebooks/demo.ipynb` to see it trained on sample data with a loss curve.

## Notes

This is a learning/practice project built to understand how forward and backward propagation work mathematically before using high-level libraries like TensorFlow or PyTorch. A real dataset + full ML project using this network will be added later.
