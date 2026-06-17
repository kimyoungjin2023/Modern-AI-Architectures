"""
cnn_from_scratch.py
====================
NumPy만으로 CNN의 핵심 레이어를 직접 구현한다.
(순전파 + 역전파 모두 포함 — 프레임워크 없이 "진짜 작동하는" CNN)

다루는 내용:
  1. Conv2D 레이어 (순전파 / 역전파)
  2. ReLU 활성화 함수
  3. MaxPool2D 레이어
  4. BatchNorm 레이어
  5. Fully Connected (Dense) 레이어
  6. Softmax + Cross-Entropy 손실
  7. 작은 LeNet 스타일 네트워크로 학습 데모

목표: "프레임워크가 내부에서 무엇을 하는지" 완전히 이해하는 것

실행:
  pip install numpy
  python cnn_from_scratch.py
"""

import numpy as np


# ═══════════════════════════════════════════════════════════
# 1. Conv2D Layer
# ═══════════════════════════════════════════════════════════

class Conv2D:
    """
    2D 컨볼루션 레이어 (순전파 + 역전파)

    순전파 수식:
        Y[n, co, i, j] = Σ_ci Σ_m Σ_n  X[n, ci, i*s+m, j*s+n] · W[co, ci, m, n] + b[co]

    역전파 수식 (체인 룰):
        dW = Σ X_patch · dY            (가중치 기울기)
        db = Σ dY                      (bias 기울기)
        dX = full_conv(dY, flip(W))    (입력 기울기 — 역방향 컨볼루션)
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, stride: int = 1, padding: int = 0):
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.k = kernel_size
        self.stride  = stride
        self.padding = padding

        # He 초기화 (ReLU와 함께 쓸 때 적합)
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.W = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * scale
        self.b = np.zeros(out_channels)

        # 역전파를 위해 캐싱
        self.cache = None

    def _pad(self, X: np.ndarray) -> np.ndarray:
        if self.padding == 0:
            return X
        return np.pad(X, ((0,0), (0,0), (self.padding,self.padding), (self.padding,self.padding)),
                      mode="constant")

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        X: (N, C_in, H, W)
        반환: (N, C_out, H_out, W_out)
        """
        N, C_in, H, W = X.shape
        X_padded = self._pad(X)
        H_pad, W_pad = X_padded.shape[2], X_padded.shape[3]

        H_out = (H_pad - self.k) // self.stride + 1
        W_out = (W_pad - self.k) // self.stride + 1

        out = np.zeros((N, self.out_channels, H_out, W_out))

        # im2col 방식: 모든 패치를 미리 추출 (속도 향상)
        for i in range(H_out):
            for j in range(W_out):
                h_start = i * self.stride
                w_start = j * self.stride
                # 패치: (N, C_in, k, k)
                patch = X_padded[:, :, h_start:h_start+self.k, w_start:w_start+self.k]
                # 각 출력 채널에 대해 합성곱 (벡터화)
                # patch: (N, C_in, k, k), W: (C_out, C_in, k, k)
                out[:, :, i, j] = np.tensordot(patch, self.W, axes=([1,2,3],[1,2,3])) + self.b

        self.cache = (X, X_padded)
        return out

    def backward(self, dOut: np.ndarray, lr: float = 0.01) -> np.ndarray:
        """
        dOut: (N, C_out, H_out, W_out) — 출력에 대한 손실 기울기
        반환: dX (N, C_in, H, W) — 입력에 대한 손실 기울기
        """
        X, X_padded = self.cache
        N, C_in, H, W = X.shape
        H_out, W_out  = dOut.shape[2], dOut.shape[3]

        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        dX_padded = np.zeros_like(X_padded)

        for i in range(H_out):
            for j in range(W_out):
                h_start = i * self.stride
                w_start = j * self.stride
                patch = X_padded[:, :, h_start:h_start+self.k, w_start:w_start+self.k]  # (N,Cin,k,k)

                # dW 누적: 각 배치의 patch와 dOut[:,:,i,j]를 외적
                for co in range(self.out_channels):
                    dW[co] += np.sum(patch * dOut[:, co, i, j][:, None, None, None], axis=0)

                db += dOut[:, :, i, j].sum(axis=0)

                # dX 누적: W를 거꾸로 적용
                for n in range(N):
                    for co in range(self.out_channels):
                        dX_padded[n, :, h_start:h_start+self.k, w_start:w_start+self.k] += \
                            self.W[co] * dOut[n, co, i, j]

        # 패딩 제거
        if self.padding > 0:
            dX = dX_padded[:, :, self.padding:-self.padding, self.padding:-self.padding]
        else:
            dX = dX_padded

        # 파라미터 업데이트 (SGD)
        self.W -= lr * dW / N
        self.b -= lr * db / N

        return dX


# ═══════════════════════════════════════════════════════════
# 2. ReLU
# ═══════════════════════════════════════════════════════════

class ReLU:
    """
    ReLU(x) = max(0, x)
    ReLU'(x) = 1 if x > 0 else 0
    """
    def __init__(self):
        self.mask = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.mask = (X > 0)
        return X * self.mask

    def backward(self, dOut: np.ndarray) -> np.ndarray:
        return dOut * self.mask


# ═══════════════════════════════════════════════════════════
# 3. MaxPool2D
# ═══════════════════════════════════════════════════════════

class MaxPool2D:
    """
    최댓값 풀링 — 공간 크기를 줄이고 위치 불변성 부여

    순전파: 각 윈도우에서 최댓값만 선택
    역전파: 최댓값이었던 위치에만 기울기 전달 (나머지는 0)
    """
    def __init__(self, pool_size: int = 2, stride: int = 2):
        self.pool_size = pool_size
        self.stride = stride
        self.cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        N, C, H, W = X.shape
        H_out = (H - self.pool_size) // self.stride + 1
        W_out = (W - self.pool_size) // self.stride + 1

        out = np.zeros((N, C, H_out, W_out))
        max_indices = np.zeros((N, C, H_out, W_out, 2), dtype=int)  # 최댓값 위치 저장

        for i in range(H_out):
            for j in range(W_out):
                h_start = i * self.stride
                w_start = j * self.stride
                window = X[:, :, h_start:h_start+self.pool_size, w_start:w_start+self.pool_size]
                # (N, C, pool, pool) → 최댓값
                out[:, :, i, j] = np.max(window, axis=(2, 3))

        self.cache = (X.shape, X)
        return out

    def backward(self, dOut: np.ndarray) -> np.ndarray:
        X_shape, X = self.cache
        N, C, H, W = X_shape
        H_out, W_out = dOut.shape[2], dOut.shape[3]

        dX = np.zeros(X_shape)

        for i in range(H_out):
            for j in range(W_out):
                h_start = i * self.stride
                w_start = j * self.stride
                window = X[:, :, h_start:h_start+self.pool_size, w_start:w_start+self.pool_size]
                # 윈도우 내 최댓값 위치 찾기
                for n in range(N):
                    for c in range(C):
                        idx = np.unravel_index(np.argmax(window[n, c]), window[n, c].shape)
                        dX[n, c, h_start+idx[0], w_start+idx[1]] += dOut[n, c, i, j]

        return dX


# ═══════════════════════════════════════════════════════════
# 4. BatchNorm
# ═══════════════════════════════════════════════════════════

class BatchNorm2D:
    """
    배치 정규화

    순전파:
        μ_B = (1/m) Σ x_i
        σ²_B = (1/m) Σ (x_i - μ_B)²
        x̂_i = (x_i - μ_B) / √(σ²_B + ε)
        y_i = γ · x̂_i + β
    """
    def __init__(self, num_channels: int, eps: float = 1e-5, momentum: float = 0.9):
        self.gamma = np.ones(num_channels)
        self.beta  = np.zeros(num_channels)
        self.eps = eps
        self.momentum = momentum

        # 추론 시 사용할 이동 평균
        self.running_mean = np.zeros(num_channels)
        self.running_var  = np.ones(num_channels)

        self.cache = None

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        # X: (N, C, H, W) — 채널별로 정규화
        if training:
            mean = X.mean(axis=(0, 2, 3), keepdims=True)   # (1,C,1,1)
            var  = X.var(axis=(0, 2, 3), keepdims=True)

            self.running_mean = self.momentum * self.running_mean + (1-self.momentum) * mean.flatten()
            self.running_var  = self.momentum * self.running_var  + (1-self.momentum) * var.flatten()
        else:
            mean = self.running_mean.reshape(1, -1, 1, 1)
            var  = self.running_var.reshape(1, -1, 1, 1)

        X_norm = (X - mean) / np.sqrt(var + self.eps)
        out = self.gamma.reshape(1,-1,1,1) * X_norm + self.beta.reshape(1,-1,1,1)

        self.cache = (X, X_norm, mean, var)
        return out

    def backward(self, dOut: np.ndarray, lr: float = 0.01) -> np.ndarray:
        X, X_norm, mean, var = self.cache
        N, C, H, W = X.shape
        m = N * H * W

        dgamma = np.sum(dOut * X_norm, axis=(0,2,3))
        dbeta  = np.sum(dOut, axis=(0,2,3))

        # 간략화된 역전파 (정확한 유도는 생략, 실무 근사)
        std_inv = 1.0 / np.sqrt(var + self.eps)
        dX_norm = dOut * self.gamma.reshape(1,-1,1,1)
        dX = (1.0/m) * std_inv * (m*dX_norm - dX_norm.sum(axis=(0,2,3), keepdims=True)
              - X_norm * (dX_norm*X_norm).sum(axis=(0,2,3), keepdims=True))

        self.gamma -= lr * dgamma
        self.beta  -= lr * dbeta

        return dX


# ═══════════════════════════════════════════════════════════
# 5. Fully Connected (Dense) Layer
# ═══════════════════════════════════════════════════════════

class Dense:
    """
    Y = X @ W + b

    역전파:
        dW = X^T @ dY
        db = Σ dY
        dX = dY @ W^T
    """
    def __init__(self, in_features: int, out_features: int):
        scale = np.sqrt(2.0 / in_features)
        self.W = np.random.randn(in_features, out_features) * scale
        self.b = np.zeros(out_features)
        self.cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.cache = X
        return X @ self.W + self.b

    def backward(self, dOut: np.ndarray, lr: float = 0.01) -> np.ndarray:
        X = self.cache
        N = X.shape[0]

        dW = X.T @ dOut
        db = dOut.sum(axis=0)
        dX = dOut @ self.W.T

        self.W -= lr * dW / N
        self.b -= lr * db / N

        return dX


# ═══════════════════════════════════════════════════════════
# 6. Softmax + Cross-Entropy
# ═══════════════════════════════════════════════════════════

def softmax_cross_entropy(logits: np.ndarray, labels: np.ndarray):
    """
    logits: (N, num_classes)
    labels: (N,) — 정답 클래스 인덱스

    Softmax: p_i = exp(z_i) / Σ exp(z_j)
    Cross-Entropy Loss: L = -(1/N) Σ log(p_{true_class})

    Softmax + CE의 기울기는 놀랍도록 단순하다:
        dL/dz_i = p_i - y_i   (y_i는 원-핫 인코딩된 정답)
    """
    N = logits.shape[0]

    # 수치 안정성을 위해 최댓값 빼기
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    # 손실 계산
    correct_logprobs = -np.log(probs[range(N), labels] + 1e-12)
    loss = np.mean(correct_logprobs)

    # 기울기 계산
    dlogits = probs.copy()
    dlogits[range(N), labels] -= 1
    dlogits /= N

    return loss, dlogits


# ═══════════════════════════════════════════════════════════
# 7. 간단한 LeNet 스타일 네트워크
# ═══════════════════════════════════════════════════════════

class SimpleLeNet:
    """
    간단한 CNN 구조 (LeNet 스타일):

    입력(1,28,28) → Conv(8,3x3) → ReLU → MaxPool(2x2)
                  → Conv(16,3x3) → ReLU → MaxPool(2x2)
                  → Flatten → Dense(64) → ReLU → Dense(10) → Softmax
    """
    def __init__(self):
        self.conv1 = Conv2D(in_channels=1, out_channels=8,  kernel_size=3, padding=1)
        self.relu1 = ReLU()
        self.pool1 = MaxPool2D(pool_size=2, stride=2)

        self.conv2 = Conv2D(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        self.relu2 = ReLU()
        self.pool2 = MaxPool2D(pool_size=2, stride=2)

        # 28x28 → pool1 → 14x14 → pool2 → 7x7
        self.fc1 = Dense(in_features=16 * 7 * 7, out_features=64)
        self.relu3 = ReLU()
        self.fc2 = Dense(in_features=64, out_features=10)

    def forward(self, X: np.ndarray) -> np.ndarray:
        out = self.conv1.forward(X)
        out = self.relu1.forward(out)
        out = self.pool1.forward(out)

        out = self.conv2.forward(out)
        out = self.relu2.forward(out)
        out = self.pool2.forward(out)

        N = out.shape[0]
        self.flat_shape = out.shape
        out = out.reshape(N, -1)  # Flatten

        out = self.fc1.forward(out)
        out = self.relu3.forward(out)
        out = self.fc2.forward(out)  # logits
        return out

    def backward(self, dlogits: np.ndarray, lr: float = 0.01):
        dout = self.fc2.backward(dlogits, lr)
        dout = self.relu3.backward(dout)
        dout = self.fc1.backward(dout, lr)

        dout = dout.reshape(self.flat_shape)  # Unflatten

        dout = self.pool2.backward(dout)
        dout = self.relu2.backward(dout)
        dout = self.conv2.backward(dout, lr)

        dout = self.pool1.backward(dout)
        dout = self.relu1.backward(dout)
        dout = self.conv1.backward(dout, lr)

        return dout


# ═══════════════════════════════════════════════════════════
# 8. 학습 데모 (가짜 데이터로 — 구조 검증용)
# ═══════════════════════════════════════════════════════════

def make_fake_mnist(n_samples: int = 64, n_classes: int = 10):
    """
    실제 MNIST 없이 구조 검증용 가짜 데이터 생성
    (학습이 "되는지"만 확인하는 용도 — 실제 정확도는 의미 없음)
    """
    X = np.random.randn(n_samples, 1, 28, 28) * 0.1
    y = np.random.randint(0, n_classes, size=n_samples)

    # 클래스별로 살짝 다른 패턴을 주입 (학습이 실제로 일어나는지 확인용)
    for i in range(n_samples):
        cls = y[i]
        X[i, 0, cls:cls+3, cls:cls+3] += 2.0  # 클래스별 위치에 신호 주입

    return X.astype(np.float32), y


def train_demo():
    print("="*60)
    print("CNN from Scratch — 학습 데모 (NumPy만 사용)")
    print("="*60)

    np.random.seed(42)

    model = SimpleLeNet()
    X_train, y_train = make_fake_mnist(n_samples=32, n_classes=10)

    epochs = 30
    batch_size = 8
    lr = 0.05

    print(f"\n학습 데이터: {X_train.shape}, 레이블: {y_train.shape}")
    print(f"에폭: {epochs}, 배치 크기: {batch_size}, 학습률: {lr}\n")

    n_batches = len(X_train) // batch_size

    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0

        # 셔플
        perm = np.random.permutation(len(X_train))
        X_shuffled = X_train[perm]
        y_shuffled = y_train[perm]

        for b in range(n_batches):
            X_batch = X_shuffled[b*batch_size:(b+1)*batch_size]
            y_batch = y_shuffled[b*batch_size:(b+1)*batch_size]

            # 순전파
            logits = model.forward(X_batch)

            # 손실 계산
            loss, dlogits = softmax_cross_entropy(logits, y_batch)
            epoch_loss += loss

            # 정확도 계산
            preds = np.argmax(logits, axis=1)
            correct += np.sum(preds == y_batch)

            # 역전파
            model.backward(dlogits, lr=lr)

        avg_loss = epoch_loss / n_batches
        accuracy = correct / len(X_train)

        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {accuracy*100:.1f}%")

    print("\n학습 완료!")
    print("(주의: 가짜 데이터이므로 정확도 수치 자체는 의미 없음.")
    print(" 손실이 감소하고 정확도가 올라간다면 → 순전파/역전파 구현이 정상 작동한다는 뜻)")


if __name__ == "__main__":
    train_demo()
