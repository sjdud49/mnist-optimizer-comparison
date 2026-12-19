# MNIST 다운로드 + 전처리 + Train/Val/Test 분할

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

def load_and_split_data():
    """
    MNIST 데이터를 다운로드하고, 정규화한 뒤 Train, Val, Test 셋으로 나눕니다.
    Train: 50,000개
    Val: 10,000개
    Test: 10,000개
    """
    print("MNIST 데이터셋 다운로드 중... (시간이 좀 걸릴 수 있습니다)")
    # Load data from https://www.openml.org/d/554
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    
    X = mnist.data.astype('float32')
    y = mnist.target.astype('int')
    
    # [0, 1] 범위로 정규화 (Normalize)
    X /= 255.0
    
    # 레이블을 원-핫 인코딩(One-hot encoding)으로 변환
    # 크로스 엔트로피 계산 시 희소(sparse) 형식을 써도 되지만,
    # 역전파 구현의 명확성을 위해 원-핫 인코딩을 사용합니다.
    enc = OneHotEncoder()
    Y_onehot = enc.fit_transform(y.reshape(-1, 1)).toarray()
    
    # 전체 샘플 수는 70,000개여야 함
    num_samples = X.shape[0]
    assert num_samples == 70000, f"Expected 70,000 samples, got {num_samples}"
    
    # 데이터 분할: Test (1만), 나머지 (6만)
    # MNIST 원본 분할은 Train 6만 / Test 1만이지만, 과제 요구사항에 맞춰 크기를 조정합니다.
    # "Test 셋은 맨 마지막까지 사용하지 말 것"이라는 규칙을 위해 미리 떼어둡니다.
    
    # 재현성을 위해 고정된 시드(seed) 사용
    indices = np.arange(num_samples)
    np.random.seed(42) 
    np.random.shuffle(indices)
    
    # 크기 고정
    n_test = 10000
    n_val = 10000
    n_train = 50000
    
    #데이터를 겹치지 않게, 무작위로 분할
    test_idx = indices[:n_test]
    val_idx = indices[n_test:n_test+n_val]
    train_idx = indices[n_test+n_val:]
    
    X_test, y_test = X[test_idx], Y_onehot[test_idx]
    X_val, y_val = X[val_idx], Y_onehot[val_idx]
    X_train, y_train = X[train_idx], Y_onehot[train_idx]
    
    print(f"데이터 분할 완료:")
    print(f"Train shapes: X={X_train.shape}, y={y_train.shape}")
    print(f"Val shapes:   X={X_val.shape}, y={y_val.shape}")
    print(f"Test shapes:  X={X_test.shape}, y={y_test.shape}")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

if __name__ == "__main__":
    load_and_split_data()