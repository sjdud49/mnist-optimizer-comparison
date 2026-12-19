import numpy as np
import time
from logistic_regression import LogisticRegression

# 모델 성능 측정 함수
def evaluate(model, X, y):
    """
    모델을 평가합니다.
    Returns: loss(손실), accuracy(정확도)
    """
    probs = model.forward(X)
    loss = model.compute_loss(y)
    
    # 정확도(Accuracy) 계산
    preds = np.argmax(probs, axis=1)
    targets = np.argmax(y, axis=1)
    acc = np.mean(preds == targets)
    
    return loss, acc

def train_epoch(model, X_train, y_train, batch_size, learning_rate):
    """
    Mini-batch Gradient Descent를 사용하여 1 에폭(Epoch) 동안 학습합니다.
    (참고: BGD는 batch_size = 전체 데이터 수, SGD는 batch_size = 1 인 경우와 같습니다)
    """
    num_samples = X_train.shape[0]
    indices = np.arange(num_samples)
    np.random.shuffle(indices) # SGD/MBGD의 특성을 살리기 위해 데이터를 섞습니다.
    
    X_shuffled = X_train[indices]
    y_shuffled = y_train[indices]
    
    '''
        | 방식   | batch_size |
        |  BGD  | 전체 데이터  |
        |  SGD  |   1        |
        |  MBGD | 32, 64 등  |
    '''
    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        X_batch = X_shuffled[start_idx:end_idx]
        y_batch = y_shuffled[start_idx:end_idx]
        
        # 순전파 (Forward)
        model.forward(X_batch)
        # 역전파 (Backward) - 기울기(Gradient) 계산
        dW, db = model.backward(X_batch, y_batch)
        # 파라미터 업데이트 (Update)
        model.update_params(dW, db, learning_rate)

# 모델 초기화, 매 epochs 마다 학습, val 평가, 기록 저장
def run_experiment(X_train, y_train, X_val, y_val, config):
    """
    주어진 설정(config)으로 실험을 수행합니다.
    config: 'optimizer', 'batch_size', 'epochs', 'learning_rate', 'name' 키를 포함하는 딕셔너리
    Returns: history (학습 기록), model (학습된 모델)
    """
    print(f"실험 시작: {config['name']}")
    
    # 모델 초기화
    model = LogisticRegression(input_dim=784, num_classes=10)
    
    # 이후 그래프 그리기에 사용
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
        'time_per_epoch': []
    }
    
    batch_size = config['batch_size']
    lr = config['learning_rate']
    epochs = config['epochs']
    
    # 초기 상태 평가 (Epoch 0)
    tr_loss, tr_acc = evaluate(model, X_train, y_train)
    val_loss, val_acc = evaluate(model, X_val, y_val)
    
    start_total = time.time()
    
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        
        # 1 에폭 학습
        train_epoch(model, X_train, y_train, batch_size, lr)
        
        t1 = time.time()
        epoch_time = t1 - t0
        
        # 평가 (Evaluate)
        train_loss, train_acc = evaluate(model, X_train, y_train)
        val_loss, val_acc = evaluate(model, X_val, y_val)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['time_per_epoch'].append(epoch_time)
        
        # 진행 상황 출력
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs}: 학습 손실={train_loss:.4f}, 검증 손실={val_loss:.4f}, 시간={epoch_time:.2f}s")
            
    total_time = time.time() - start_total
    print(f"실험 {config['name']} 종료. 총 시간: {total_time:.2f}s")
    
    return history, model
