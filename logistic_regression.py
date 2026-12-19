import numpy as np

class LogisticRegression:
    def __init__(self, input_dim=784, num_classes=10, init_scale=0.01):
        """
        모델의 파라미터인 가중치와 편향을 초기화한다.
        Initialize Logistic Regression model.
        Parameters:
        W: (input_dim, num_classes)
        b: (num_classes,)
        """
        np.random.seed(42)  # For reproducibility across optimizers
        #초기 가중치와 편향을 정규분포로 초기화
        self.W = np.random.randn(input_dim, num_classes) * init_scale
        self.b = np.zeros(num_classes)
        
    def forward(self, X):
        """
        Compute forward pass (Softmax).
        X: (batch_size, input_dim)
        Returns: probabilities (batch_size, num_classes)
        """
        # 선형 변환
        z = np.dot(X, self.W) + self.b
        # Numerical stability: subtract max per row
        # 각 클래스의 확률을 self.probs에 저장
        z -= np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        self.probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        return self.probs
    
    def compute_loss(self, y_true, y_pred=None, epsilon=1e-15):
        """
        Compute Cross-Entropy Loss.
        y_true: One-hot encoded (batch_size, num_classes)
        y_pred: Probabilities (batch_size, num_classes). If None, uses last forward result.
        """
        if y_pred is None:
            y_pred = self.probs
            
        # Clip predictions to strictly range (epsilon, 1-epsilon) to avoid log(0)
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        # Cross Entropy: - sum(y_true * log(y_pred)) / batch_size
        N = y_true.shape[0]
        loss = -np.sum(y_true * np.log(y_pred)) / N
        return loss
    
    def backward(self, X, y_true):
        """
        Compute gradients.
        # Softmax + Cross-Entropy의 핵심 결과
        dL/dz = probs - y_true
        dL/dW = X.T @ (probs - y_true) / N
        dL/db = sum(probs - y_true) / N
        """
        N = X.shape[0]
        diff = self.probs - y_true
        
        dW = np.dot(X.T, diff) / N
        db = np.sum(diff, axis=0) / N
        
        return dW, db
    
    def update_params(self, dW, db, learning_rate):
        """
        Update weights and biases.
        """
        self.W -= learning_rate * dW
        self.b -= learning_rate * db

    def get_params(self):
        return self.W.copy(), self.b.copy()

    def set_params(self, W, b):
        self.W = W
        self.b = b
