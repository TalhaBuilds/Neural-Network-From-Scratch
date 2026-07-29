import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(a):
    return a * (1 - a)


def binary_cross_entropy(y, a):
    m = y.shape[1]
    eps = 1e-8
    loss = -np.sum(y * np.log(a + eps) + (1 - y) * np.log(1 - a + eps)) / m
    return loss


class NeuralNetwork:
    def __init__(self, n0, n1, n2, n3, learning_rate=0.1):
        self.lr = learning_rate

        self.W1 = np.random.randn(n1, n0) * 0.01
        self.b1 = np.zeros((n1, 1))

        self.W2 = np.random.randn(n2, n1) * 0.01
        self.b2 = np.zeros((n2, 1))

        self.W3 = np.random.randn(n3, n2) * 0.01
        self.b3 = np.zeros((n3, 1))

    def forward(self, X):
        self.X = X

        self.Z1 = self.W1 @ X + self.b1
        self.A1 = sigmoid(self.Z1)

        self.Z2 = self.W2 @ self.A1 + self.b2
        self.A2 = sigmoid(self.Z2)

        self.Z3 = self.W3 @ self.A2 + self.b3
        self.A3 = sigmoid(self.Z3)

        return self.A3

    def backward(self, Y):
        m = Y.shape[1]

        dZ3 = self.A3 - Y
        dW3 = (dZ3 @ self.A2.T) / m
        db3 = np.sum(dZ3, axis=1, keepdims=True) / m

        dA2 = self.W3.T @ dZ3
        dZ2 = dA2 * sigmoid_derivative(self.A2)
        dW2 = (dZ2 @ self.A1.T) / m
        db2 = np.sum(dZ2, axis=1, keepdims=True) / m

        dA1 = self.W2.T @ dZ2
        dZ1 = dA1 * sigmoid_derivative(self.A1)
        dW1 = (dZ1 @ self.X.T) / m
        db1 = np.sum(dZ1, axis=1, keepdims=True) / m

        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, X, Y, epochs=1000, verbose=True):
        losses = []
        for i in range(epochs):
            A3 = self.forward(X)
            loss = binary_cross_entropy(Y, A3)
            losses.append(loss)
            self.backward(Y)

            if verbose and i % 100 == 0:
                print(f"Epoch {i} - Loss: {loss:.4f}")

        return losses

    def predict(self, X):
        A3 = self.forward(X)
        return (A3 > 0.5).astype(int)
