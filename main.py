import numpy as np
import matplotlib.pyplot as plt
import os
from data_loader import load_and_split_data
from train_eval import run_experiment, train_epoch, evaluate
from logistic_regression import LogisticRegression

# 설정 (Configuration)
EPOCHS = 20
LEARNING_RATE = 0.1  # 초기 기본값
# 참고: SGD는 보통 더 작은 학습률이 필요하고, BGD는 더 큰 학습률도 가능합니다.
# 하지만 Part 2에서는 "동일한 초기화, 학습률, 에폭 수"를 요구하므로 하나의 값을 씁니다.
# 0.1은 BGD에는 적절하지만 SGD에는 다소 클 수 있어 불안정할 수 있습니다 (과제의 의도와 부합).

def plot_history(histories, title, filename):
    plt.figure(figsize=(12, 5))
    
    # 손실(Loss) 그래프
    plt.subplot(1, 2, 1)
    for name, hist in histories.items():
        plt.plot(range(1, len(hist['train_loss']) + 1), hist['train_loss'], label=f'{name} (Train)')
        plt.plot(range(1, len(hist['val_loss']) + 1), hist['val_loss'], linestyle='--', label=f'{name} (Val)')
    plt.title(f'{title} - Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # 정확도(Accuracy) 그래프
    plt.subplot(1, 2, 2)
    for name, hist in histories.items():
        plt.plot(range(1, len(hist['train_acc']) + 1), hist['train_acc'], label=f'{name} (Train)')
        plt.plot(range(1, len(hist['val_acc']) + 1), hist['val_acc'], linestyle='--', label=f'{name} (Val)')
    plt.title(f'{title} - Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(filename)
    print(f"그래프 저장됨: {filename}")
    plt.close()

def part2_optimizer_comparison(X_train, y_train, X_val, y_val):
    print("\n=== Part 2: Optimizer 비교 (BGD vs SGD vs Mini-batch) ===")
    
    configs = [
        {'name': 'BGD', 'optimizer': 'BGD', 'batch_size': X_train.shape[0], 'epochs': EPOCHS, 'learning_rate': 0.1},
        {'name': 'SGD', 'optimizer': 'SGD', 'batch_size': 1, 'epochs': EPOCHS, 'learning_rate': 0.1},
        {'name': 'Mini-batch', 'optimizer': 'MBGD', 'batch_size': 64, 'epochs': EPOCHS, 'learning_rate': 0.1}
    ]
    
    histories = {}
    
    for conf in configs:
        hist, _ = run_experiment(X_train, y_train, X_val, y_val, conf)
        histories[conf['name']] = hist
        
    plot_history(histories, "Optimizer Comparison", "part2_comparison.png")
    return histories

def part3_tuning(X_train, y_train, X_val, y_val):
    print("\n=== Part 3: 검증셋 기반 하이퍼파라미터 튜닝 ===")
    
    lrs = [0.01, 0.1, 0.5]
    batch_sizes = [32, 64] # Mini-batch용
    
    best_configs = {}
    
    # BGD 튜닝 (학습률만)
    print("BGD 튜닝 중...")
    best_val_acc = -1
    best_lr = None
    for lr in lrs:
        conf = {'name': f'BGD_lr{lr}', 'batch_size': X_train.shape[0], 'epochs': 10, 'learning_rate': lr}
        hist, _ = run_experiment(X_train, y_train, X_val, y_val, conf)
        final_val_acc = hist['val_acc'][-1]
        print(f"BGD lr={lr} -> Val Acc: {final_val_acc:.4f}")
        if final_val_acc > best_val_acc:
            best_val_acc = final_val_acc
            best_lr = lr
    best_configs['BGD'] = {'learning_rate': best_lr, 'batch_size': X_train.shape[0], 'epochs': EPOCHS}
    print(f"Best BGD: lr={best_lr}")

    # SGD 튜닝 (학습률만)
    print("SGD 튜닝 중...")
    best_val_acc = -1
    best_lr = None
    sgd_lrs = [0.001, 0.01, 0.1] # SGD는 보통 더 작은 학습률이 필요함
    for lr in sgd_lrs:
        conf = {'name': f'SGD_lr{lr}', 'batch_size': 1, 'epochs': 5, 'learning_rate': lr} # 튜닝 속도를 위해 에폭 수 줄임
        hist, _ = run_experiment(X_train, y_train, X_val, y_val, conf)
        final_val_acc = hist['val_acc'][-1]
        print(f"SGD lr={lr} -> Val Acc: {final_val_acc:.4f}")
        if final_val_acc > best_val_acc:
            best_val_acc = final_val_acc
            best_lr = lr
    best_configs['SGD'] = {'learning_rate': best_lr, 'batch_size': 1, 'epochs': EPOCHS}
    print(f"Best SGD: lr={best_lr}")

    # Mini-batch 튜닝 (학습률 및 배치 크기)
    print("Mini-batch 튜닝 중...")
    best_val_acc = -1
    best_params = None
    for lr in lrs:
        for bs in batch_sizes:
            conf = {'name': f'MBGD_lr{lr}_bs{bs}', 'batch_size': bs, 'epochs': 10, 'learning_rate': lr}
            hist, _ = run_experiment(X_train, y_train, X_val, y_val, conf)
            final_val_acc = hist['val_acc'][-1]
            print(f"MBGD lr={lr}, bs={bs} -> Val Acc: {final_val_acc:.4f}")
            if final_val_acc > best_val_acc:
                best_val_acc = final_val_acc
                best_params = (lr, bs)
    best_configs['MBGD'] = {'learning_rate': best_params[0], 'batch_size': best_params[1], 'epochs': EPOCHS}
    print(f"Best MBGD: lr={best_params[0]}, bs={best_params[1]}")
    
    return best_configs

def part4_final_test(X_train, y_train, X_val, y_val, X_test, y_test, best_configs):
    print("\n=== Part 4: 최종 테스트 평가 ===")
    
    # 실습에서 정한 MBGD의 검증셋 최적 설정으로 전체 개발 데이터를 재학습
    
    best_conf = best_configs['MBGD']
    print(f"선택한 모델 (MBGD) 재학습: lr={best_conf['learning_rate']}, bs={best_conf['batch_size']} (Train + Val)")
    
    X_full = np.concatenate([X_train, X_val])
    y_full = np.concatenate([y_train, y_val])
    
    conf = best_conf.copy()
    conf['name'] = 'Final_Test_Run'
    
    # 최종 테스트는 학습 완료 후 1회만 수행한다.
    model = LogisticRegression(input_dim=784, num_classes=10)
    for _ in range(conf['epochs']):
        train_epoch(model, X_full, y_full, conf['batch_size'], conf['learning_rate'])
    
    test_loss, test_acc = evaluate(model, X_test, y_test)
    print(f"최종 테스트 정확도 (Final Test Accuracy): {test_acc:.4f}")
    return test_acc

def part5_small_data(X_train, y_train, X_val, y_val):
    print("\n=== Part 5: 소규모 데이터(1,000개) 과적합 실험 ===")
    
    # 1000개 샘플만 추출
    X_small = X_train[:1000]
    y_small = y_train[:1000]
    
    # 학습률, 배치 크기, 에폭 수 등 의 설정을 하나로 묶어서 전달하는 역할
    configs = [
        {'name': 'BGD_Small', 'optimizer': 'BGD', 'batch_size': 1000, 'epochs': 30, 'learning_rate': 0.1},
        {'name': 'SGD_Small', 'optimizer': 'SGD', 'batch_size': 1, 'epochs': 30, 'learning_rate': 0.01}, # SGD 안정성을 위해 학습률 낮춤
        {'name': 'MBGD_Small', 'optimizer': 'MBGD', 'batch_size': 32, 'epochs': 30, 'learning_rate': 0.1}
    ]
    
    histories = {}
    for conf in configs:
        hist, _ = run_experiment(X_small, y_small, X_val, y_val, conf)
        histories[conf['name']] = hist
        
    plot_history(histories, "Small Data Comparison (1000 samples)", "part5_small_data.png")

def main():
    # Load Data
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_and_split_data()
    
    # Part 2 - 같은 초기화, 학습률, epoch. 업데이트 방식 차이만 비교
    part2_optimizer_comparison(X_train, y_train, X_val, y_val)
    
    # Part 3
    best_configs = part3_tuning(X_train, y_train, X_val, y_val)
    
    # Part 4 - 최종 테스트
    part4_final_test(X_train, y_train, X_val, y_val, X_test, y_test, best_configs)
    
    # Part 5 - 소규모 데이터(1,000개) 과적합 실험
    part5_small_data(X_train, y_train, X_val, y_val)

if __name__ == "__main__":
    main()
