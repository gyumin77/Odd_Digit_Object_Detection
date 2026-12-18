import json
from pathlib import Path

import cv2
import numpy as np


def select_features(directory):
    directory = Path(directory)
    
    # dataset 폴더 자체를 넣는다고 가정
    dataset_dir = directory
    images_dir = dataset_dir / "images"
    labels_path = dataset_dir / "labels.json"
    with open(labels_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    available_names = {path.name for path in images_dir.iterdir() if path.is_file()}

    feature_list = []
    label_list = []

    for rec in records:
        filename = rec.get("filename")
        bbox = rec.get("bbox")

        if filename not in available_names:
            continue
        if bbox is None:
            continue

        image_path = images_dir / filename

        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = img.astype(np.float32)

# 해당 부분만 수정
#================================================================
        # 정규화
        img_norm = img / 255.0

        # 이진화 (획 강조)
        binary = (img_norm > 0.15).astype(np.float32)

        H, W = binary.shape  # 64 x 64

        #--------------------------------------------------------------
        # [A] 전체 이미지 요약 feature
        # 8x8 다운샘플 (gray + binary) => 64*2 = 128개
        gray_8 = img_norm.reshape(8, 8, 8, 8).mean(axis=(1, 3))
        bin_8  = binary.reshape(8, 8, 8, 8).mean(axis=(1, 3))

        global_feature = np.concatenate([
            gray_8.flatten(),   # 64개
            bin_8.flatten()     # 64개
        ])  # 총 128개

        #--------------------------------------------------------------
        # [B] Connected Component 분석
        visited = np.zeros((H, W), dtype=bool)
        components = []

        for yy in range(H):
            for xx in range(W):
                if binary[yy, xx] > 0 and not visited[yy, xx]:
                    stack = [(yy, xx)]
                    visited[yy, xx] = True
                    xs, ys = [], []

                    while stack:
                        cy, cx = stack.pop()
                        xs.append(cx)
                        ys.append(cy)
                        for dy in range(-1, 2):
                            for dx in range(-1, 2):
                                if dy == 0 and dx == 0:
                                    continue
                                ny, nx = cy + dy, cx + dx
                                if 0 <= ny < H and 0 <= nx < W:
                                    if binary[ny, nx] > 0 and not visited[ny, nx]:
                                        visited[ny, nx] = True
                                        stack.append((ny, nx))

                    area = len(xs)
                    if area >= 5:
                        cx0, cy0 = min(xs), min(ys)
                        cx1, cy1 = max(xs) + 1, max(ys) + 1
                        components.append([cx0, cy0, cx1, cy1, area])

        # 면적 큰 순 최대 4개, 왼쪽->오른쪽 정렬
        components = sorted(components, key=lambda c: c[4], reverse=True)[:4]
        components = sorted(components, key=lambda c: (c[0] + c[2]) / 2)

        #--------------------------------------------------------------
        # [C] 각 후보 숫자에 대한 feature 생성
        # 핵심 개선: 홀수 판별을 위한 구조적 특징 추가
        candidate_features = []

        for i in range(4):
            if i < len(components):
                cx0, cy0, cx1, cy1, area = components[i]

                # 후보 영역 크롭 (gray + binary)
                if cx1 <= cx0 or cy1 <= cy0:
                    crop_gray = np.zeros((16, 16), dtype=np.float32)
                    crop_bin  = np.zeros((16, 16), dtype=np.float32)
                else:
                    y_idx = np.linspace(cy0, cy1 - 1, 16).astype(int)
                    x_idx = np.linspace(cx0, cx1 - 1, 16).astype(int)
                    crop_gray = img_norm[np.ix_(y_idx, x_idx)]
                    crop_bin  = binary[np.ix_(y_idx, x_idx)]

                cw = cx1 - cx0
                ch = cy1 - cy0

                # --- 위치/크기 feature (9개) ---
                pos_feat = np.array([
                    cx0 / 64.0,
                    cy0 / 64.0,
                    cx1 / 64.0,
                    cy1 / 64.0,
                    ((cx0 + cx1) / 2) / 64.0,
                    ((cy0 + cy1) / 2) / 64.0,
                    cw / 64.0,
                    ch / 64.0,
                    area / (64.0 * 64.0)
                ], dtype=np.float32)

                # --- 픽셀 패턴 feature (256 + 16 + 16 = 288개) ---
                row_profile = crop_gray.mean(axis=1)  # 16개
                col_profile = crop_gray.mean(axis=0)  # 16개
                pixel_feat = np.concatenate([
                    crop_gray.flatten(),  # 256개
                    row_profile,
                    col_profile
                ])

                # ============================================================
                # [핵심 개선] 홀수 판별 특징
                # 홀수(1,3,5,7)와 짝수(0,2,4,6,8)는 구조적으로 다름:
                # - 0,8: 닫힌 루프(구멍) 존재
                # - 2,4,6: 특정 방향 획 패턴
                # - 1,3,5,7: 수직 획, 끊어진 구조
                # ============================================================

                # (1) 수직 획 강도: 세로 방향으로 연속된 픽셀 비율 (1,7에 강함)
                col_continuity = np.array([
                    crop_bin[:, c].mean() for c in range(16)
                ], dtype=np.float32)  # 16개

                # (2) 수평 획 강도: 가로 방향 픽셀 비율
                row_continuity = np.array([
                    crop_bin[r, :].mean() for r in range(16)
                ], dtype=np.float32)  # 16개

                # (3) 상하 비대칭성: 위쪽 절반 vs 아래쪽 절반 밝기 차이 (scalar)
                top_half    = crop_gray[:8, :].mean()
                bottom_half = crop_gray[8:, :].mean()
                tb_asym = np.array([top_half - bottom_half], dtype=np.float32)  # 1개

                # (4) 좌우 비대칭성: 왼쪽 vs 오른쪽 절반 (scalar)
                left_half  = crop_gray[:, :8].mean()
                right_half = crop_gray[:, 8:].mean()
                lr_asym = np.array([left_half - right_half], dtype=np.float32)  # 1개

                # (5) 구멍(hole) 감지: 이진화 후 내부 빈 픽셀 비율
                #     0,8,6은 닫힌 루프(구멍)가 있어서 이 값이 높음
                #     홀수는 대체로 구멍이 없음
                if cw > 0 and ch > 0:
                    crop_b_full = binary[cy0:cy1, cx0:cx1]
                    # 내부 픽셀 = bounding box 안에서 획이 아닌 픽셀
                    interior = (crop_b_full == 0).astype(np.float32)
                    hole_ratio = np.array([interior.mean()], dtype=np.float32)
                else:
                    hole_ratio = np.array([0.0], dtype=np.float32)  # 1개

                # (6) 대각 방향 특징 (대각선 픽셀 밀도)
                diag_vals = np.array([
                    crop_gray[j, j] for j in range(16)
                ], dtype=np.float32)  # 16개
                anti_diag_vals = np.array([
                    crop_gray[j, 15 - j] for j in range(16)
                ], dtype=np.float32)  # 16개

                # (7) 가로축 projection의 기댓값/분산 (획 분포)
                row_proj = crop_bin.sum(axis=1)  # 각 행의 흰 픽셀 수
                row_sum  = row_proj.sum() + 1e-6
                row_pdf  = row_proj / row_sum
                row_idx  = np.arange(16, dtype=np.float32)
                row_mean = np.array([(row_pdf * row_idx).sum()], dtype=np.float32)  # 1개
                row_var  = np.array([(row_pdf * (row_idx - row_mean[0])**2).sum()], dtype=np.float32)  # 1개

                # 세로축 projection 기댓값/분산
                col_proj = crop_bin.sum(axis=0)
                col_sum  = col_proj.sum() + 1e-6
                col_pdf  = col_proj / col_sum
                col_idx  = np.arange(16, dtype=np.float32)
                col_mean = np.array([(col_pdf * col_idx).sum()], dtype=np.float32)  # 1개
                col_var  = np.array([(col_pdf * (col_idx - col_mean[0])**2).sum()], dtype=np.float32)  # 1개

                # (8) 종횡비: 높이/너비 (1,7은 세로로 길고, 0은 정방형)
                aspect = np.array([ch / (cw + 1e-6)], dtype=np.float32)  # 1개

                # (9) 획 밀도: 전체 픽셀 중 흰 픽셀 비율
                density = np.array([crop_bin.mean()], dtype=np.float32)  # 1개

                # (10) 중심부 집중도: 중앙 4x4 영역 밝기 vs 전체
                center_brightness = crop_gray[6:10, 6:10].mean()
                center_ratio = np.array([center_brightness / (crop_gray.mean() + 1e-6)], dtype=np.float32)  # 1개

                # 모든 특징 결합
                # pos(9) + pixel(288) + col_cont(16) + row_cont(16) + tb_asym(1) + lr_asym(1)
                # + hole(1) + diag(16) + anti_diag(16) + row_mean(1) + row_var(1)
                # + col_mean(1) + col_var(1) + aspect(1) + density(1) + center(1)
                # = 9+288+16+16+1+1+1+16+16+1+1+1+1+1+1+1 = 371개
                one_feat = np.concatenate([
                    pos_feat,        # 9
                    pixel_feat,      # 288
                    col_continuity,  # 16
                    row_continuity,  # 16
                    tb_asym,         # 1
                    lr_asym,         # 1
                    hole_ratio,      # 1
                    diag_vals,       # 16
                    anti_diag_vals,  # 16
                    row_mean,        # 1
                    row_var,         # 1
                    col_mean,        # 1
                    col_var,         # 1
                    aspect,          # 1
                    density,         # 1
                    center_ratio,    # 1
                ])  # 371개

            else:
                one_feat = np.zeros(371, dtype=np.float32)

            candidate_features.append(one_feat)

        candidate_feature = np.concatenate(candidate_features)  # 371 * 4 = 1484개

        #--------------------------------------------------------------
        # 최종 feature 결합
        # global(128) + candidate(1484) = 1612개
        feature = np.concatenate([
            global_feature,    # 128
            candidate_feature  # 1484
        ]).astype(np.float32)
        #================================================================
    #================================================================

        x0, y0, x1, y1 = bbox
        label = np.array([x0, y0, x1, y1], dtype=np.float32)

        feature_list.append(feature)
        label_list.append(label)

    features = np.vstack(feature_list).astype(np.float32)
    labels   = np.vstack(label_list).astype(np.float32)

    return features, labels
