# MNIST Softmax Regression — Gradient Descent Comparison

학회 실습 프로젝트. NumPy로 다중 클래스 로지스틱 회귀(softmax regression)를 구현하고, 배치 크기에 따른 학습 안정성과 일반화 성능의 차이를 비교했다.

## 실험 설계

- MNIST 70,000장 (28×28, 10개 클래스), 픽셀 [0,1] 정규화, 레이블 원-핫 인코딩
- 무작위 고정 시드 42로 train 50,000 / validation 10,000 / test 10,000 분할
- NumPy 행렬 연산으로 softmax 순전파, cross entropy, 해석적 gradient, 가중치 갱신 구현
- BGD(전체), SGD(1), mini-batch GD(64)를 동일 초기화·학습률 0.1·20 epochs에서 비교
- 검증셋 기반 학습률/배치 크기 탐색, 1,000장으로 제한한 과적합 실험

## 결과

### 전체 데이터
![전체 데이터 학습 결과](results/part2_comparison.webp)

저장된 실험 그래프에서 mini-batch 방식은 약 0.93의 검증 정확도와 낮은 손실을 보였다. SGD는 손실과 정확도의 변동이 컸으며 BGD는 같은 epoch 수에서 상대적으로 느리게 수렴했다. 같은 epoch라도 파라미터 갱신 횟수가 다르다는 점에 유의해야 한다.

### 소규모 데이터 (1,000장)
![소규모 데이터 학습 결과](results/part5_small_data.webp)

SGD와 mini-batch에서 학습 정확도와 검증 정확도 간 격차가 확대됐다. 예를 들어 SGD 학습 정확도는 거의 100%에 도달했으나 검증 정확도는 약 87% 수준이었다. 작은 데이터셋에서 학습 정확도만으로 일반화 성능을 판단할 수 없음을 확인했다.

## Colab에서 전체 실험 재현

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sjdud49/mnist-optimizer-comparison/blob/main/mnist_colab.ipynb)

[노트북](mnist_colab.ipynb)을 열고 **런타임 → 모두 실행**을 선택한다. CPU 런타임으로 실행하며 MNIST는 OpenML에서 자동 다운로드한다. 원본 공개 코드 커밋 `28e31a1`을 고정하여 전체 데이터 비교, 검증 기반 튜닝, 소규모 데이터 실험 및 최종 테스트를 수행한다. 마지막 셀에서 `mnist_results.zip`을 내려받을 수 있다 (epoch별 CSV, 실험별 요약 CSV, 최종 테스트 정확도 및 환경 JSON, 그래프 2개). 합성 데이터로 저장 흐름을 점검했으며 실제 MNIST 전체 재실행 결과는 아직 미측정이다.

## 로컬 실행
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v test_softmax  # 데이터 다운로드 없이 검증
python main.py
```
OpenML에서 MNIST를 내려받으므로 첫 실행에는 인터넷 연결이 필요하다.

| 파일 | 역할 |
|---|---|
| data_loader.py | 데이터 다운로드/분할/정규화 |
| logistic_regression.py | 모델과 손실·gradient |
| train_eval.py | 배치 학습·평가 |
| main.py | 비교, 튜닝, mini-batch 최종 평가와 시각화 |
| mnist_colab.ipynb | Colab 재실행 및 결과 ZIP 다운로드 |
| test_softmax.py | 안정적 softmax, 수치미분 gradient 검증, 세 배치 방식의 합성 데이터 학습 테스트 |

## 재현성 및 한계

원본 실습 코드를 바탕으로 정리한 저장소이며, 공개용 코드에서는 최종 테스트를 학습 중 반복 평가하지 않고 마지막 1회만 수행하도록 수정했다. 결과 이미지는 기존 실습 결과로, 변경된 코드를 재실행한 결과는 아니다. 모델은 선형 분류기이며 딥러닝 모델을 직접 학습한 실험은 아니다. 단일 분할과 고정 시드 결과로 모든 설정에 일반화할 수 없다.

## 실험에서 배운 점

- Softmax와 cross entropy를 결합하면 logits의 gradient는 `(probabilities - one_hot) / N`이 된다. 이를 구현한 뒤 수치미분과 비교하여 가중치와 편향 gradient의 일치를 확인했다.
- 같은 20 epochs라도 업데이트 수는 BGD 20회, SGD 1,000,000회, mini-batch(64) 15,640회다. 수렴 속도 비교에는 epoch뿐 아니라 업데이트 수와 학습시간도 함께 봐야 한다.
- 최종 테스트는 mini-batch를 사전에 선택하고 검증셋에서 정한 설정으로 train+validation을 재학습한 뒤 한 번 평가한다. 세 방식 중 최고라고 단정하지 않는다.
- 합성 데이터 단위 테스트 3개를 통과했다. MNIST 전체 재실행 결과는 아직 없으며 기존 그래프와 구분한다.
