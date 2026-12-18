# Odd Digit Object Detection

**Feature Engineering과 NumPy 기반 Two-Layer Neural Network를 활용한 이미지 내 유일 홀수 객체 탐지**

2026년 머신러닝실습1 중간 프로젝트 | Python · NumPy · Computer Vision

<p align="center">
  <img src="assets/success_cases.png" alt="실제 홀수 객체 탐지 성공 사례" width="720">
</p>

> 초록색: 정답 Bounding Box / 빨간색: 모델 예측 Bounding Box  
> 제출 보고서에 포함된 실제 예측 사례 (IoU 0.9416, 0.9682)

## 1. 프로젝트 개요

64 × 64 크기의 흑백 이미지에 무작위로 배치된 숫자 중 유일하게 존재하는 홀수의 위치를 찾아, 해당 숫자를 감싸는 Bounding Box를 예측하는 프로젝트이다.

CNN이나 딥러닝 프레임워크를 사용하지 않고, 이미지의 공간·형태 정보는 직접 설계한 특징 추출 알고리즘으로 표현하며, 신경망의 순전파, 손실 계산, 역전파 및 가중치 갱신을 NumPy로 구현하였다.

| 항목 | 내용 |
|---|---|
| 해결 문제 | 이미지 내 유일 홀수 객체의 위치 탐지 |
| 입력 | 64 × 64 Grayscale 이미지, 검정 배경 |
| 객체 | 숫자 0~8 중 2~4개, 홀수 1개 및 짝수 1~3개 |
| 타겟 | 홀수 1, 3, 5, 7 중 하나 |
| 모델 | Two-Layer Neural Network (은닉층 1개) |
| 출력 | 정규화된 Bounding Box 좌표 `[x0, y0, x1, y1]` |
| 평가 | Mean IoU, MSE, CPU Time |

## 2. 요구사항 및 개발 프로세스

### 2.1 요구사항 정의

과제의 모델 구조 제한과 입력 데이터 특성을 기준으로 다음과 같이 구현하였다.

| ID | 요구사항 | 구현 및 검증 방법 |
|---|---|---|
| R-01 | 이미지에서 유일한 홀수의 위치를 탐지 | 정답 박스와 예측 박스의 IoU 계산 |
| R-02 | 서로 다른 숫자 개수와 위치에 대응 | Connected Component 기반 후보 분리 및 최대 4개 후보 구성 |
| R-03 | 모든 입력을 동일한 차원의 특징 벡터로 표현 | 전역 128개 + 후보별 371개 × 4 = 1,612개 |
| R-04 | 은닉층 1개, Sigmoid 활성화 함수 사용 | 1,612 → 96 → 4 구조를 NumPy로 구현 |
| R-05 | Bounding Box의 네 좌표를 0~1로 출력 | 출력층 Sigmoid 및 IoU 계산 시 좌표 순서 정리 |
| R-06 | 역전파를 통한 가중치 학습 | MSE 기반 gradient 직접 계산, mini-batch GD 적용 |
| R-07 | 검증 데이터 기반 최적 가중치 선정 | Epoch별 Validation Mean IoU 비교 및 최적 CSV 저장 |
| R-08 | 탐지 성능과 연산 비용 평가 | Mean IoU와 CPU Time 측정 방식 적용 |

### 2.2 개발 단계

| 단계 | 수행 내용 | 산출물 |
|---|---|---|
| 문제 정의 | 분류가 아닌 Bounding Box 좌표 회귀 문제로 설정 | 입력·출력 정의, 평가 지표 |
| 데이터 준비 | 수업 제공 생성기로 합성 이미지 생성, 학습/검증 분할 | 이미지 및 정답 JSON |
| 특징 설계 | 전역 밝기 정보, 숫자 후보 영역, 위치 및 형태 특징 설계 | `feature_extract.py` |
| 모델 구현 | 순전파, Sigmoid, MSE, IoU, 역전파 직접 구현 | `train.py` |
| 학습 및 최적화 | Mini-batch 학습, Learning Rate 조정, 검증 IoU 기반 가중치 선택 | `weights/` |
| 평가 및 분석 | MSE/IoU 학습곡선 및 개별 탐지 결과 비교 | `assets/` |

### 2.3 전체 시스템 흐름

```mermaid
flowchart TD
    A["64 × 64 Grayscale 이미지"] --> B["정규화 및 이진화"]
    B --> C["8 × 8 전역 요약 특징 · 128개"]
    B --> D["8-Connected Component 후보 분리"]
    D --> E["면적 기준 최대 4개 선택 및 좌→우 정렬"]
    E --> F["후보별 위치·형태 특징 371개"]
    F --> G["부족한 후보는 Zero Padding"]
    C --> H["1,612차원 특징 벡터"]
    G --> H
    H --> I["Hidden Layer · 96 / Sigmoid"]
    I --> J["Output Layer · 4 / Sigmoid"]
    J --> K["홀수 Bounding Box"]
    K --> L["MSE · Mean IoU 평가"]
```

## 3. 데이터 구성

원본 제출 보고서 기준으로 총 50,000장의 합성 숫자 이미지를 생성하였다. 무작위로 섞은 뒤 95:5 비율로 학습 데이터와 검증 데이터를 분리하였다.

| 데이터 | 이미지 수 | 비율 |
|---|---:|---:|
| Train | 47,500 | 95% |
| Validation | 2,500 | 5% |
| 합계 | 50,000 | 100% |

- 이미지 해상도: 64 × 64, Grayscale.
- 이미지마다 숫자의 개수, 위치, 크기, 회전 등이 달라진다.
- 학습 시 타겟의 좌상단/우하단 좌표를 이미지 크기 기준으로 정규화한 값을 사용한다.
- 정답 라벨은 손실 계산 및 평가에 사용하며 특징 벡터를 만드는 데 사용하지 않는다.
- 과제에서 별도로 평가하는 Test 데이터는 학습 데이터와 배치·회전·크기 등의 조건이 다를 수 있다.

현재 저장소에는 원본 학습 데이터 및 별도 채점용 Test 데이터가 포함되어 있지 않다.

## 4. Feature Engineering 설계

일반적인 CNN과 달리 완전연결 신경망에는 이미지의 공간적 관계가 구조적으로 반영되어 있지 않으므로, 단순히 원시 픽셀을 입력하는 대신 숫자의 위치와 획의 형태를 직접 특징으로 구성하였다.

### 4.1 전처리 및 숫자 후보 분리

1. Grayscale 픽셀을 255로 나누어 0~1 범위로 정규화한다.
2. 정규화 밝기가 0.15를 초과하는 픽셀을 전경으로 설정한다.
3. 8방향 인접 픽셀을 스택 기반으로 탐색하여 연결 요소를 추출한다.
4. 면적이 5픽셀 미만인 작은 요소를 제외하고, 면적이 큰 후보를 최대 4개 선택한다.
5. 후보의 가로 방향 중심점을 기준으로 왼쪽부터 정렬한다.
6. 후보 Bounding Box 내부를 16 × 16 크기로 샘플링한다.
7. 후보가 4개 미만이면 부족한 후보 특징 벡터를 0으로 채운다.

이렇게 고정된 후보 순서와 입력 차원을 유지한다. 연결 요소는 실제 숫자와 일대일로 대응한다는 보장이 없으므로, 숫자가 붙거나 획이 끊긴 경우는 한계가 있다.

### 4.2 전역 특징 (Global Features)

원본 Grayscale 및 Binary 이미지 각각을 8 × 8 블록 평균으로 축소하여 전체 이미지의 밝기 분포와 숫자 배치 정보를 반영하였다.

| 특징 | 차원 |
|---|---:|
| 8 × 8 Grayscale 블록 평균 | 64 |
| 8 × 8 Binary 블록 평균 | 64 |
| **합계** | **128** |

### 4.3 후보별 특징 (Candidate Features)

| 특징 | 차원 | 설계 의도 |
|---|---:|---|
| 위치·크기·면적 | 9 | 후보의 박스 좌표, 중심점, 너비, 높이 및 전경 면적 표현 |
| 16 × 16 Crop | 256 | 숫자 자체의 획 및 형태 보존 |
| Grayscale 행·열 Profile | 32 | 가로·세로 방향 평균 밝기 패턴 |
| Binary 행·열 Profile | 32 | 가로·세로 방향 전경 점유율 |
| 상하·좌우 비대칭성 | 2 | 마주 보는 반쪽 영역의 밝기 차이 |
| Hole Ratio | 1 | 원래 후보 박스 내부의 배경 픽셀 비율 |
| 대각선·역대각선 픽셀값 | 32 | 대각선을 지나는 획의 특징 |
| 행·열 Projection 모멘트 | 4 | 행·열 전경 분포의 평균 인덱스와 분산 |
| 종횡비·획 밀도·중심부 집중도 | 3 | 후보 형태 및 픽셀 분포 요약 |
| **후보 1개당 합계** | **371** | |
| **최대 후보 4개** | **1,484** | |

최종 입력: **128 + 371 × 4 = 1,612차원**

### 4.4 핵심 특징 설계의 의도

- **16 × 16 Crop:** 위치와 크기 정보만으로는 서로 다른 숫자의 세부 형태를 구분하기 어렵기 때문에 후보 영역의 픽셀 패턴을 직접 반영하였다.
- **Hole Ratio:** 0, 6, 8 등 내부 빈 공간을 포함하는 숫자 형태를 표현하기 위한 특성이다. 코드에서는 연결된 내부 구멍 자체를 검출하지 않고, 후보 박스 내부의 0인 픽셀 비율을 계산한다.
- **Diagonal Features:** 숫자 7 등 대각선 획의 형태적 특징을 전달하도록 정방향과 역방향 대각선 픽셀을 추출하였다.

이러한 특징을 전역 배치 정보와 함께 제공하여 위치와 모양을 동시에 학습할 수 있도록 설계하였다. 개별 특징의 성능 기여도는 별도의 ablation 실험으로 정량 검증하지 않았다.

## 5. Two-Layer Neural Network

### 5.1 모델 아키텍처

```mermaid
flowchart LR
    X["Input · 1,612 Features"] --> H["Hidden · 96 Nodes · Sigmoid"]
    H --> Y["Output · 4 Nodes · Sigmoid"]
    Y --> B["x0, y0, x1, y1"]
```

| 구성 요소 | 설정 |
|---|---:|
| 입력 노드 | 1,612 |
| 은닉층 | 1개, 96 Nodes |
| 출력 노드 | 4 |
| 활성화 함수 | Sigmoid |
| Trainable Parameters (Bias 포함) | 155,236 |

두 가중치 행렬을 사용하므로 Two-Layer NN이며, 은닉층은 1개이다. 출력은 홀수 여부를 분류하는 확률이 아니라 **Bounding Box 좌표 4개**이다.

### 5.2 Forward Propagation

Bias를 별도로 계산하지 않고 입력 및 은닉층 출력에 상수 1을 추가하여 가중치 행렬에 통합하였다.

```text
x_dummy = [x, 1]
b       = sigmoid(x_dummy @ V)
b_dummy = [b, 1]
y_hat   = sigmoid(b_dummy @ W)
```

| 가중치 | 학습 행렬 형태 | 저장 CSV 형태 |
|---|---|---|
| Hidden (V) | 1,613 × 96 | 96 × 1,613 |
| Output (W) | 97 × 4 | 4 × 97 |

Sigmoid 계산 시 입력값을 -50~50으로 제한한다. 최종 출력은 0~1 범위로 변환되며, IoU 계산 과정에서 예측 좌표를 min/max로 정렬한다.

### 5.3 Loss · Backpropagation · Optimizer

학습 과정에서 Bounding Box 예측값과 정답 간의 제곱 오차를 최소화한다. 실제 코드의 MSE는 각 좌표의 제곱 오차를 합산하고 샘플 수로 나누는 방식이다.

$$
L=\frac{1}{N}\sum_{i=1}^{N}\sum_{j=1}^{4}(\hat{y}_{ij}-y_{ij})^2
$$

- Output delta: 예측 오차와 Sigmoid 미분을 곱한다.
- Hidden delta: 출력 delta를 출력층 가중치로 역전파한 뒤 Sigmoid 미분을 곱한다.
- 각 가중치의 gradient를 mini-batch 입력과 delta의 행렬 곱으로 구한다.
- Gradient Descent로 가중치 V, W를 동시에 갱신한다.

자동 미분을 이용하지 않고 위 연산을 직접 구현하였다.

## 6. 학습 전략

| Hyperparameter | Value |
|---|---|
| Epoch | 10,000 |
| Batch Size | 256 |
| 초기 Learning Rate | 0.05 |
| 5,000회 학습 이후 Learning Rate | 0.025 |
| Train : Validation | 95 : 5 |
| Weight 초기화 | 균등 난수, -0.05 ~ 0.05 |
| Random Seed | 0 |
| 최적 모델 선택 기준 | 최대 Validation Mean IoU |

각 Epoch에서 학습 데이터의 순서를 섞고 mini-batch 단위로 역전파를 수행한다. 매 Epoch 종료 후 전체 학습·검증 데이터에 대한 MSE와 Mean IoU를 계산한다. Validation IoU가 개선될 때마다 최적 가중치를 메모리에 저장하며, 학습 종료 후 이를 CSV 파일로 내보낸다.  

학습 오차가 가장 작은 시점이 아니라 실제 탐지 성능을 나타내는 검증 IoU가 가장 높은 시점을 모델 선택 기준으로 삼았다.

## 7. 실험 및 성능 분석

### 7.1 학습 결과

<table>
  <tr>
    <th>Training / Validation MSE</th>
    <th>Training / Validation IoU</th>
  </tr>
  <tr>
    <td><img src="assets/training_mse.png" alt="제출 보고서의 MSE 그래프" width="100%"></td>
    <td><img src="assets/training_iou.png" alt="제출 보고서의 IoU 그래프" width="100%"></td>
  </tr>
</table>

- 초기 학습 구간에서 MSE가 빠르게 감소하고 Mean IoU가 증가하였다.
- 5,000 Epoch 이후 Learning Rate를 감소시킨 구간에서 검증 지표의 변동이 줄어드는 경향을 보였다.
- 학습 데이터와 검증 데이터 간의 IoU 차이가 남아 있으므로 일반화 성능 개선이 필요하다.

원본 보고서의 본문에는 Validation IoU 약 0.579로 기재되어 있으나, 첨부 학습곡선에서 주황색 Validation IoU는 마지막 구간에서 약 0.52~0.53, 파란색 Training IoU는 약 0.58~0.59로 읽힌다. 원본 학습 이력 CSV가 제공되지 않았으므로 0.579를 확정 검증 성능으로 사용하지 않는다. 두 그래프는 원본 보고서에서 발췌한 것으로, 저장소 구성 과정에서 다시 학습해 만든 결과가 아니다.

### 7.2 Bounding Box 평가

IoU는 정답과 예측 Bounding Box의 교집합 면적을 합집합 면적으로 나눈 값이며, 모든 이미지의 IoU 평균을 Mean IoU로 계산한다.

$$
IoU = \frac{Area(B_{pred}\cap B_{target})}{Area(B_{pred}\cup B_{target})}
$$

**성공 사례**

<p align="center">
  <img src="assets/success_cases.png" alt="IoU 0.9416과 0.9682 탐지 성공 사례" width="720">
</p>

| 사례 | IoU |
|---|---:|
| 홀수 5 탐지 | 0.9416 |
| 홀수 7 탐지 | 0.9682 |

숫자가 비교적 명확히 분리된 이미지에서 높은 IoU를 기록한 예측 사례이다.

**성능 한계 사례**

<p align="center">
  <img src="assets/failure_cases.png" alt="IoU 0.2501 탐지 오차 사례" width="720">
</p>

두 사례 모두 원본 보고서에 IoU 0.2501로 표시되어 있다. 홀수 주변의 위치 정보를 일부 포착했더라도 박스 경계가 어긋나거나 크기가 달라지면 IoU가 크게 낮아질 수 있음을 보여준다. 후보 분리 및 회귀 좌표의 정밀도가 개선되어야 한다.

> 개별 사례의 IoU는 전체 데이터의 평균 성능이나 탐지 성공률을 의미하지 않는다. 별도 채점용 Test 데이터의 Mean IoU와 공식 CPU Time 측정값은 제공된 자료에서 확인되지 않았다.

## 8. 구현 성과 및 한계

### 구현 성과

- NumPy 행렬 연산을 사용하여 신경망의 순전파, MSE 손실 계산, 역전파, 가중치 갱신을 직접 구현하였다.
- 이미지 전처리 및 Connected Component를 이용하여 고정된 1,612차원 입력 특징을 설계하였다.
- 16 × 16 Crop, Hole Ratio, Diagonal Feature를 포함한 형태 기반 특징으로 후보 숫자의 정보를 표현하였다.
- 검증 IoU를 기반으로 가중치를 선택하고 학습곡선과 예측 결과를 분석하였다.

원본 보고서의 Contribution에 따르면 기본 후보 분리, 전역 특징 및 학습 코드 구성은 LLM의 도움을 참고하였으며, 후보 영역의 16 × 16 Crop, 빈 공간 비율, 대각선 특징 반영을 개선 항목으로 제안하였다.

### 한계 및 개선 방향

| 한계 | 향후 검토 방향 |
|---|---|
| 고정 밝기 임계값에 민감 | 적응형 이진화 및 전처리 비교 |
| 연결 요소 분리 성능에 의존 | 숫자 획 분리·병합 처리 개선 |
| 독립적으로 회귀한 박스 좌표의 경계 오차 | 위치·크기 파라미터화 또는 좌표 제약 검토 |
| 수동 특징별 정량 기여도 미확인 | Feature ablation 및 다양한 난수 시드 반복 평가 |
| 검증 데이터와 미공개 시험 조건의 분포 차이 가능성 | 별도 Test 세트와 CPU Time으로 일반화·효율성 검증 |

## 9. 저장소 구성

```text
Odd_Digit_Object_Detection/
├── README.md
├── feature_extract.py          # 제출한 특징 추출 소스
├── train.py                    # 직접 구현한 신경망 및 학습 코드
├── evaluate.py                 # 저장된 모델 평가용 추가 실행 도구
├── requirements.txt
├── .gitignore
├── assets/
│   ├── training_mse.png
│   ├── training_iou.png
│   ├── success_cases.png
│   └── failure_cases.png
├── weights/
│   ├── w_hidden.csv
│   └── w_output.csv
└── tests/
    └── test_smoke.py           # 특징 차원 및 모델 동작 확인
```

제출 당시의 특징 추출 코드 및 학습 가중치 CSV는 그대로 보존하였다. 학습 코드는 다른 PC에서도 실행할 수 있도록 경로 설정과 명령행 옵션, 그래프 파일 저장을 추가하였다. 평가 스크립트와 smoke test는 포트폴리오 정리 과정에서 추가한 도구이다. 수업의 원본 배포 문서 및 생성기, 학번이 포함된 보고서 원본은 재배포하지 않는다.

## 10. 실행 방법

### 10.1 환경 설치

Python 3 및 다음 라이브러리를 사용한다. OpenCV는 Grayscale 이미지 로드에 사용하며, 특징 계산 및 신경망은 직접 구현한다.

```bash
python -m pip install -r requirements.txt
```

### 10.2 데이터셋 준비

64 × 64 PNG 이미지와 원본 라벨 JSON 파일을 아래 구조로 준비한다. 데이터셋 자체는 저장소에 포함되어 있지 않다.

```text
dataset/
├── images/
│   ├── sample_0001.png
│   └── ...
└── labels.json
```

`labels.json`은 이미지명과 0~1 범위로 정규화된 타겟 좌표를 가진 레코드 배열이어야 한다. 다음은 형식 설명용 예시이다.

```json
[
  {
    "filename": "sample_0001.png",
    "bbox": [0.15, 0.25, 0.40, 0.60]
  }
]
```

### 10.3 사전 학습 모델 평가

```bash
python evaluate.py --dataset dataset
```

예측 및 정답 좌표 CSV도 저장할 수 있다.

```bash
python evaluate.py --dataset dataset --predictions outputs/predictions.csv
```

Mean IoU, MSE 및 특징 추출과 순전파에 소요된 프로세스 시간을 확인한다. CPU Time은 실행 환경과 데이터셋에 따라 달라지며 과제의 공식 채점 결과가 아니다.

### 10.4 모델 재학습

```bash
python train.py --dataset dataset --output-dir outputs --fresh
```

기본 설정은 원래 프로젝트와 동일한 10,000 Epoch이며, 전체 학습에는 상당한 시간이 소요될 수 있다. 실행 흐름을 빠르게 확인할 때는 `--epochs 1`을 추가한다.

새 가중치와 학습 이력, 그래프는 `outputs/`에 저장되며, 기본 경로를 사용할 경우 보존된 제출 가중치 `weights/`는 덮어쓰지 않는다.

### 10.5 기본 동작 검사

```bash
python -m unittest discover -s tests -v
```

테스트는 합성 픽셀 배열을 사용한 특징 벡터 차원, 제출 가중치의 유효성, 순전파 및 손실 지표 동작을 확인한다. 실제 데이터 전체에 대한 성능 재검증을 대신하지 않는다.
