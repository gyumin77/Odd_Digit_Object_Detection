

#========================================================================
# Two_Layer_Neural_Network

import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from feature_extract import select_features


# dataset 경로
dataset_dir = str(Path(__file__).resolve().parent / "dataset")

# 결과 저장 경로
save_dir = str(Path(__file__).resolve().parent / "outputs")

# feature_extract.py에서 추출되는 feature 개수
# global 128 + candidate 371*4 = 1612
expected_feature_num = 1612

# Hidden node 수
hidden_node_num = 96

# learning rate
learning_rate = 0.05

# 반복 학습 횟수
epoch = 10000

# batch size
# 여러 개의 데이터를 묶어서 한 번에 gradient를 계산
batch_size = 256

# Train : Valid = 19 : 1
train_ratio = 19
valid_ratio = 1

# 기존 weight가 있으면 이어서 학습할지 여부
resume_weight = True

# 랜덤값 고정
np.random.seed(0)


#============================================================================
# 데이터 분할 함수

def shuffle_split_Data(x, y, train_ratio, valid_ratio):
    
    N = len(x)
    
    # 전체 데이터 index 생성
    index = np.arange(N)
    
    # 데이터 순서 섞기
    np.random.shuffle(index)
    
    # train 개수 계산
    total_ratio = train_ratio + valid_ratio
    train_num = int(N * train_ratio / total_ratio)
    
    # train / valid index 분리
    train_index = index[0:train_num]
    valid_index = index[train_num:N]
    
    # train data
    x_train = x[train_index]
    y_train = y[train_index]
    
    # valid data
    x_valid = x[valid_index]
    y_valid = y[valid_index]
    
    return x_train, y_train, x_valid, y_valid


#============================================================================
# sigmoid 함수

def sigmoid(z):
    
    # z 값이 너무 커지거나 작아지는 것을 방지
    z = np.clip(z, -50, 50)
    
    p = 1 / (1 + np.exp(-z))
    
    return p


#============================================================================
# dummy node 추가 함수

def add_dummy_node(x):
    
    N = len(x)
    
    # bias 계산을 위해 마지막 열에 1 추가
    x_dummy = np.column_stack((x, np.ones((N, 1))))
    
    return x_dummy


#============================================================================
# Weight Matrix 생성 함수

def make_weight_Matrix(input_num, hidden_node_num, output_num):
    
    # 초기 weight 크기 조정
    # 값이 너무 크면 sigmoid가 포화될 수 있으므로 작은 범위에서 초기화
    weight_scale = 0.05
    
    # Input Layer -> Hidden Layer Weight Matrix
    # dummy node가 추가되므로 input_num + 1
    V = weight_scale * (2 * np.random.rand(input_num + 1, hidden_node_num) - 1)
    
    # Hidden Layer -> Output Layer Weight Matrix
    # dummy node가 추가되므로 hidden_node_num + 1
    W = weight_scale * (2 * np.random.rand(hidden_node_num + 1, output_num) - 1)
    
    return V, W


#============================================================================
# Two-Layer Neural Network

def Two_Layer_Neural_Network(x, V, W):
    
    # Input Layer에 dummy node 추가
    x_dummy = add_dummy_node(x)
    
    # Hidden Layer 입력값
    alpha = np.dot(x_dummy, V)
    
    # Hidden Layer 출력값
    b = sigmoid(alpha)
    
    # Hidden Layer 출력값에 dummy node 추가
    b_dummy = add_dummy_node(b)
    
    # Output Layer 입력값
    beta = np.dot(b_dummy, W)
    
    # 최종 예측값
    # Bounding box 좌표가 0~1 사이이므로 sigmoid 사용
    y_hat = sigmoid(beta)
    
    return y_hat, alpha, b, beta


#============================================================================
# MSE 함수

def MSE_Function(y_hat, y):
    
    N = len(y)
    
    MSE = (1 / N) * np.sum((y_hat - y) ** 2)
    
    return MSE


#============================================================================
# Mean IoU 함수

def Mean_IoU_Function(y_hat, y):
    
    # 예측값과 실제값을 0~1 범위로 제한
    pred = np.clip(y_hat, 0, 1)
    true = np.clip(y, 0, 1)
    
    # 예측 bbox 좌표 정리
    px0 = np.minimum(pred[:, 0], pred[:, 2])
    py0 = np.minimum(pred[:, 1], pred[:, 3])
    px1 = np.maximum(pred[:, 0], pred[:, 2])
    py1 = np.maximum(pred[:, 1], pred[:, 3])
    
    # 정답 bbox 좌표 정리
    tx0 = np.minimum(true[:, 0], true[:, 2])
    ty0 = np.minimum(true[:, 1], true[:, 3])
    tx1 = np.maximum(true[:, 0], true[:, 2])
    ty1 = np.maximum(true[:, 1], true[:, 3])
    
    # 겹치는 영역 좌표
    inter_x0 = np.maximum(px0, tx0)
    inter_y0 = np.maximum(py0, ty0)
    inter_x1 = np.minimum(px1, tx1)
    inter_y1 = np.minimum(py1, ty1)
    
    # 겹치는 영역의 width, height
    inter_w = np.maximum(0, inter_x1 - inter_x0)
    inter_h = np.maximum(0, inter_y1 - inter_y0)
    
    # 겹치는 면적
    inter_area = inter_w * inter_h
    
    # 예측 bbox 면적
    pred_area = np.maximum(0, px1 - px0) * np.maximum(0, py1 - py0)
    
    # 정답 bbox 면적
    true_area = np.maximum(0, tx1 - tx0) * np.maximum(0, ty1 - ty0)
    
    # 합집합 면적
    union_area = pred_area + true_area - inter_area
    
    # IoU 계산
    iou = inter_area / (union_area + 1e-8)
    
    # 평균 IoU
    mean_iou = np.mean(iou)
    
    return mean_iou


#============================================================================
# Learning rate 조정 함수

def get_current_learning_rate(base_lr, e):
    
    # 초반에는 기본 learning rate 사용
    if e < 5000:
        current_learning_rate = base_lr
    
    # 5000 epoch 이후에는 learning rate를 절반으로 감소
    else:
        current_learning_rate = base_lr * 0.5
    
    return current_learning_rate


#============================================================================
# Error Back-Propagation

def Error_Back_Propagation(x_train, y_train, x_valid, y_valid,
                           V, W, learning_rate, epoch, batch_size):
    
    N = len(x_train)
    
    # 학습 과정 저장 배열
    train_MSE_list = np.zeros(epoch + 1)
    valid_MSE_list = np.zeros(epoch + 1)
    train_IoU_list = np.zeros(epoch + 1)
    valid_IoU_list = np.zeros(epoch + 1)
    
    # 초기 Weight Matrix로 예측
    y_train_hat, alpha_train, b_train, beta_train = Two_Layer_Neural_Network(x_train, V, W)
    y_valid_hat, alpha_valid, b_valid, beta_valid = Two_Layer_Neural_Network(x_valid, V, W)
    
    # 초기 MSE, IoU 계산
    train_MSE_list[0] = MSE_Function(y_train_hat, y_train)
    valid_MSE_list[0] = MSE_Function(y_valid_hat, y_valid)
    train_IoU_list[0] = Mean_IoU_Function(y_train_hat, y_train)
    valid_IoU_list[0] = Mean_IoU_Function(y_valid_hat, y_valid)
    
    # 가장 좋은 validation IoU 저장
    best_valid_IoU = valid_IoU_list[0]
    best_V = V.copy()
    best_W = W.copy()
    best_epoch = 0
    
    print("epoch =", 0,
          "train MSE =", train_MSE_list[0],
          "valid MSE =", valid_MSE_list[0],
          "train IoU =", train_IoU_list[0],
          "valid IoU =", valid_IoU_list[0],
          "best epoch =", best_epoch,
          "best valid IoU =", best_valid_IoU)
    
    e = 0
    
    while e < epoch:
        
        # 현재 epoch의 learning rate 설정
        current_learning_rate = get_current_learning_rate(learning_rate, e)
        
        # 매 epoch마다 train data 순서 섞기
        index = np.arange(N)
        np.random.shuffle(index)
        
        # mini-batch 시작 위치
        start = 0
        
        while start < N:
            
            # batch index 설정
            end = start + batch_size
            batch_index = index[start:end]
            
            # batch data 선택
            x_batch = x_train[batch_index]
            y_batch = y_train[batch_index]
            
            # 현재 batch 데이터 개수
            B = len(x_batch)
            
            #======================================================
            # 1. Forward Propagation
            #======================================================
            
            # Input Layer dummy node 추가
            x_dummy = add_dummy_node(x_batch)
            
            # Hidden Layer 계산
            alpha = np.dot(x_dummy, V)
            b = sigmoid(alpha)
            
            # Hidden Layer dummy node 추가
            b_dummy = add_dummy_node(b)
            
            # Output Layer 계산
            beta = np.dot(b_dummy, W)
            y_hat = sigmoid(beta)
            
            #======================================================
            # 2. Back-Propagation
            #======================================================
            
            # Output Layer delta
            delta_output = 2 * (y_hat - y_batch) * y_hat * (1 - y_hat)
            
            # W gradient
            dW = (1 / B) * np.dot(b_dummy.T, delta_output)
            
            # W에서 dummy node와 연결된 마지막 행 제외
            W_no_dummy = W[0:hidden_node_num, :]
            
            # Hidden Layer delta
            delta_hidden = np.dot(delta_output, W_no_dummy.T) * b * (1 - b)
            
            # V gradient
            dV = (1 / B) * np.dot(x_dummy.T, delta_hidden)
            
            #======================================================
            # 3. Weight Matrix 업데이트
            #======================================================
            
            V = V - current_learning_rate * dV
            W = W - current_learning_rate * dW
            
            start = start + batch_size
        
        #==========================================================
        # 4. 1 epoch 종료 후 Train / Valid 성능 계산
        #==========================================================
        
        y_train_hat, alpha_train, b_train, beta_train = Two_Layer_Neural_Network(x_train, V, W)
        y_valid_hat, alpha_valid, b_valid, beta_valid = Two_Layer_Neural_Network(x_valid, V, W)
        
        train_MSE = MSE_Function(y_train_hat, y_train)
        valid_MSE = MSE_Function(y_valid_hat, y_valid)
        train_IoU = Mean_IoU_Function(y_train_hat, y_train)
        valid_IoU = Mean_IoU_Function(y_valid_hat, y_valid)
        
        train_MSE_list[e + 1] = train_MSE
        valid_MSE_list[e + 1] = valid_MSE
        train_IoU_list[e + 1] = train_IoU
        valid_IoU_list[e + 1] = valid_IoU
        
        # validation IoU가 가장 좋으면 Weight 저장
        if valid_IoU > best_valid_IoU:
            
            best_valid_IoU = valid_IoU
            best_V = V.copy()
            best_W = W.copy()
            best_epoch = e + 1
        
        # 10 epoch마다 출력
        if (e + 1) % 10 == 0 or (e + 1) == epoch:
            
            print("epoch =", e + 1,
                  "lr =", current_learning_rate,
                  "train MSE =", train_MSE,
                  "valid MSE =", valid_MSE,
                  "train IoU =", train_IoU,
                  "valid IoU =", valid_IoU,
                  "best epoch =", best_epoch,
                  "best valid IoU =", best_valid_IoU)
        
        e = e + 1
    
    return best_V, best_W, train_MSE_list, valid_MSE_list, train_IoU_list, valid_IoU_list, best_epoch, best_valid_IoU


#============================================================================
# main

if __name__ == "__main__":
    # Portfolio packaging: configurable I/O paths; original learning algorithm preserved.
    parser = argparse.ArgumentParser(description="Train the original two-layer neural network.")
    parser.add_argument("--dataset", default=dataset_dir, help="Dataset folder (images/ and labels.json)")
    parser.add_argument("--output-dir", default=save_dir, help="Save trained weights and history here")
    parser.add_argument("--epochs", type=int, default=epoch)
    parser.add_argument("--fresh", action="store_true", help="Ignore existing weights in output-dir")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    dataset_dir = args.dataset
    save_dir = args.output_dir
    epoch = args.epochs
    resume_weight = not args.fresh

    
    # 저장 폴더 생성
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    #========================================================================
    # 1. features, labels 준비
    
    print("데이터에서 features, labels 준비 중...")
    
    x, y = select_features(dataset_dir)
    
    print("x shape =", x.shape)
    print("y shape =", y.shape)
    
    input_num = x.shape[1]
    output_num = y.shape[1]
    
    print("Input feature 수 =", input_num)
    print("Output node 수 =", output_num)
    
    if input_num != expected_feature_num:
        print("주의: 현재 feature 개수가", expected_feature_num, "개가 아닙니다.")
        print("현재 feature 개수 =", input_num) 
    
    #========================================================================
    # 2. Train / Valid data 분할
    
    x_train, y_train, x_valid, y_valid = shuffle_split_Data(x, y, train_ratio, valid_ratio)
    
    print("x_train shape =", x_train.shape)
    print("y_train shape =", y_train.shape)
    print("x_valid shape =", x_valid.shape)
    print("y_valid shape =", y_valid.shape)
    
    #========================================================================
    # 3. Weight Matrix 준비
    
    w_hidden_path = save_path / "w_hidden.csv"
    w_output_path = save_path / "w_output.csv"
    
    if resume_weight and w_hidden_path.exists() and w_output_path.exists():
        
        print("기존 weight 불러와서 이어서 학습합니다.")
        
        # 제출 형식은 hidden: L x M+1, output: 4 x L+1
        w_hidden_submit = np.loadtxt(w_hidden_path, delimiter=",")
        w_output_submit = np.loadtxt(w_output_path, delimiter=",")
        
        # 학습 코드에서는 V: M+1 x L, W: L+1 x 4 형태로 사용
        V = w_hidden_submit.T
        W = w_output_submit.T
        
        print("불러온 V shape =", V.shape)
        print("불러온 W shape =", W.shape)
        
        # 현재 설정과 weight 크기가 맞는지 확인
        if V.shape != (input_num + 1, hidden_node_num) or W.shape != (hidden_node_num + 1, output_num):
            
            print("기존 weight 크기가 현재 설정과 맞지 않아 새로 생성합니다.")
            
            V, W = make_weight_Matrix(input_num, hidden_node_num, output_num)
    
    else:
        
        print("기존 weight를 사용하지 않고 새로 생성합니다.")
        
        V, W = make_weight_Matrix(input_num, hidden_node_num, output_num)
    
    print("V shape =", V.shape)
    print("W shape =", W.shape)
    
    #========================================================================
    # 4. 학습
    
    best_V, best_W, train_MSE_list, valid_MSE_list, train_IoU_list, valid_IoU_list, best_epoch, best_valid_IoU = Error_Back_Propagation(
        x_train, y_train,
        x_valid, y_valid,
        V, W,
        learning_rate,
        epoch,
        batch_size
    )
    
    print("학습 완료")
    print("best epoch =", best_epoch)
    print("best valid IoU =", best_valid_IoU)
    
    #========================================================================
    # 5. Weight Matrix 저장
    
    # 제출 형식에 맞게 transpose
    # w_hidden.csv : L x M+1
    # w_output.csv : 4 x L+1
    w_hidden_submit = best_V.T
    w_output_submit = best_W.T
    
    np.savetxt(save_path / "w_hidden.csv", w_hidden_submit, delimiter=",")
    np.savetxt(save_path / "w_output.csv", w_output_submit, delimiter=",")
    
    print("w_hidden.csv 저장 완료:", save_path / "w_hidden.csv")
    print("w_output.csv 저장 완료:", save_path / "w_output.csv")
    print("w_hidden.csv shape =", w_hidden_submit.shape)
    print("w_output.csv shape =", w_output_submit.shape)
    
    #========================================================================
    # 6. 학습 history 저장
    
    epoch_num = np.arange(0, epoch + 1, 1)
    
    history = np.column_stack((
        epoch_num,
        train_MSE_list,
        valid_MSE_list,
        train_IoU_list,
        valid_IoU_list
    ))
    
    np.savetxt(save_path / "training_history.csv",
               history,
               delimiter=",",
               header="epoch,train_MSE,valid_MSE,train_IoU,valid_IoU",
               comments="")
    
    print("training_history.csv 저장 완료:", save_path / "training_history.csv")
    

    #========================================================================
    # 1) Train / Valid MSE 그래프

    plt.figure(1)
    plt.title("Training / Validation MSE over Epoch", fontsize=30)
    plt.plot(epoch_num, train_MSE_list, linewidth=3, label="Training MSE")
    plt.plot(epoch_num, valid_MSE_list, linewidth=3, label="Validation MSE")
    plt.xlabel("Epoch", fontsize=30)
    plt.ylabel("MSE", fontsize=30)
    plt.xticks(fontsize=25)
    plt.yticks(fontsize=25)
    plt.grid(True)
    plt.legend(fontsize=30, loc="upper right")

    #========================================================================
    # 2) Train / Valid IoU 그래프

    plt.figure(2)
    plt.title("Training / Validation IoU over Epoch", fontsize=30)
    plt.plot(epoch_num, train_IoU_list, linewidth=3, label="Training IoU")
    plt.plot(epoch_num, valid_IoU_list, linewidth=3, label="Validation IoU")
    plt.xlabel("Epoch", fontsize=30)
    plt.ylabel("IoU", fontsize=30)
    plt.xticks(fontsize=25)
    plt.yticks(fontsize=25)
    plt.grid(True)
    plt.legend(fontsize=30, loc="lower right")




    # Save plots for non-interactive execution.
    plt.figure(1).savefig(save_path / "training_mse.png", bbox_inches="tight", dpi=150)
    plt.figure(2).savefig(save_path / "training_iou.png", bbox_inches="tight", dpi=150)
    plt.close("all")
