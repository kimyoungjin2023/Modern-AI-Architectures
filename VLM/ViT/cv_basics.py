"""
cv_basics.py
============
Computer Vision 기초 실습 — OpenCV + NumPy

다루는 내용:
  1. 이미지 읽기 / 쓰기 / 표시
  2. 픽셀 접근 및 조작
  3. 색공간 변환 (BGR → HSV / Lab / Grayscale)
  4. 히스토그램 분석 & 평활화
  5. 공간 필터링 (가우시안, 중앙값, 샤프닝, 소벨)
  6. Canny 엣지 검출 단계별 구현
  7. 모폴로지 연산 (팽창, 침식, 열기, 닫기)
  8. 특징점 검출 (SIFT, ORB)
  9. 이미지 변환 (어파인, 원근)
 10. 컨볼루션 직접 구현 (NumPy)

실행:
  pip install opencv-python numpy matplotlib
  python cv_basics.py
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# ─────────────────────────────────────────────────────────
# 0. 유틸리티
# ─────────────────────────────────────────────────────────

def show(title: str, img: np.ndarray, cmap=None):
    """이미지를 matplotlib으로 출력 (BGR→RGB 자동 변환)"""
    plt.figure(figsize=(6, 4))
    if img.ndim == 3:
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    else:
        plt.imshow(img, cmap=cmap or "gray")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def compare(titles: list, images: list, cols: int = 3):
    """여러 이미지를 나란히 표시"""
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.array(axes).flatten()
    for ax, title, img in zip(axes, titles, images):
        if img.ndim == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    for ax in axes[len(images):]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def make_sample_image(h: int = 256, w: int = 256) -> np.ndarray:
    """실제 파일 없이 테스트용 샘플 이미지 생성 (BGR)"""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # 배경 그라디언트
    for i in range(h):
        img[i, :, 0] = int(i / h * 200)        # B
        img[i, :, 2] = int((1 - i / h) * 200)  # R
    # 흰 원
    cv2.circle(img, (w // 2, h // 2), 60, (255, 255, 255), -1)
    # 초록 사각형
    cv2.rectangle(img, (30, 30), (100, 100), (0, 200, 0), 3)
    # 텍스트
    cv2.putText(img, "CV Demo", (60, 230),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img


# ─────────────────────────────────────────────────────────
# 1. 이미지 기초
# ─────────────────────────────────────────────────────────

def section1_image_basics():
    print("\n" + "="*60)
    print("SECTION 1: 이미지 기초")
    print("="*60)

    img = make_sample_image()

    # shape, dtype, 값 범위
    print(f"shape  : {img.shape}")   # (H, W, C)
    print(f"dtype  : {img.dtype}")   # uint8
    print(f"min/max: {img.min()} / {img.max()}")

    # 채널 분리
    b, g, r = cv2.split(img)
    merged  = cv2.merge([b, g, r])

    # 픽셀 직접 접근
    y, x = 128, 128
    pixel_bgr = img[y, x]               # [B, G, R]
    pixel_b   = img[y, x, 0]            # B채널만
    print(f"픽셀 ({x},{y}) BGR: {pixel_bgr}")

    # ROI (관심 영역) 슬라이싱
    roi = img[50:150, 50:150].copy()
    roi[:] = (0, 0, 255)                # ROI를 빨간색으로 채우기
    img_with_roi = img.copy()
    img_with_roi[50:150, 50:150] = roi

    # 리사이즈
    small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_LINEAR)
    large = cv2.resize(img, (512, 512), interpolation=cv2.INTER_CUBIC)

    print(f"원본: {img.shape}  →  소형: {small.shape}  대형: {large.shape}")

    compare(
        ["원본", "B채널", "G채널", "R채널", "ROI 표시", "리사이즈(128)"],
        [img,    b,      g,      r,      img_with_roi, small]
    )


# ─────────────────────────────────────────────────────────
# 2. 색공간 변환
# ─────────────────────────────────────────────────────────

def section2_color_spaces():
    print("\n" + "="*60)
    print("SECTION 2: 색공간 변환")
    print("="*60)

    img = make_sample_image()

    # BGR → Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # BGR → HSV
    # H: 0~179(OpenCV), S: 0~255, V: 0~255
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # BGR → Lab
    # L: 밝기(0~255), a: 녹색~빨간, b: 파란~노란
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # HSV로 색상 범위 마스킹 (초록 추출)
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([85, 255, 255])
    mask_green  = cv2.inRange(hsv, lower_green, upper_green)
    green_only  = cv2.bitwise_and(img, img, mask=mask_green)

    print(f"Grayscale shape: {gray.shape}")
    print(f"HSV       shape: {hsv.shape}")
    print(f"Lab       shape: {lab.shape}")
    print(f"H범위: {h.min()}~{h.max()}, S범위: {s.min()}~{s.max()}")

    compare(
        ["원본", "Grayscale", "HSV", "H채널", "초록 마스크", "초록 추출"],
        [img,   gray,        hsv,  h,       mask_green,  green_only]
    )


# ─────────────────────────────────────────────────────────
# 3. 히스토그램
# ─────────────────────────────────────────────────────────

def section3_histogram():
    print("\n" + "="*60)
    print("SECTION 3: 히스토그램")
    print("="*60)

    img  = make_sample_image()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 히스토그램 계산
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])

    # 히스토그램 평활화 (CLAHE)
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq_gray  = clahe.apply(gray)
    hist_eq  = cv2.calcHist([eq_gray], [0], None, [256], [0, 256])

    # 컬러 히스토그램
    colors = ("b", "g", "r")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axes[0].set_title("원본")
    axes[1].plot(hist, color="gray"); axes[1].set_title("히스토그램")
    axes[2].plot(hist_eq, color="blue"); axes[2].set_title("CLAHE 평활화 후 히스토그램")
    plt.tight_layout(); plt.show()

    compare(["원본 Grayscale", "CLAHE 평활화"], [gray, eq_gray])


# ─────────────────────────────────────────────────────────
# 4. 공간 필터링
# ─────────────────────────────────────────────────────────

def section4_filtering():
    print("\n" + "="*60)
    print("SECTION 4: 공간 필터링")
    print("="*60)

    img  = make_sample_image()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # ── 4.1 가우시안 블러 ──
    blurred = cv2.GaussianBlur(img, (9, 9), sigmaX=2.0)

    # ── 4.2 중앙값 필터 (소금-후추 노이즈 제거에 효과적) ──
    noisy = img.copy()
    noise_mask = np.random.random(img.shape[:2]) < 0.05
    noisy[noise_mask] = 255
    median = cv2.medianBlur(noisy, 5)

    # ── 4.3 샤프닝 ──
    kernel_sharp = np.array([[ 0, -1,  0],
                              [-1,  5, -1],
                              [ 0, -1,  0]], dtype=np.float32)
    sharpened = cv2.filter2D(img, -1, kernel_sharp)

    # ── 4.4 소벨 (Gradient) ──
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobelx**2 + sobely**2)
    direction = np.arctan2(sobely, sobelx) * 180 / np.pi

    sobelx_vis  = cv2.convertScaleAbs(sobelx)
    sobely_vis  = cv2.convertScaleAbs(sobely)
    mag_vis     = cv2.convertScaleAbs(magnitude)

    print(f"소벨 Magnitude — min:{magnitude.min():.1f} max:{magnitude.max():.1f}")
    print(f"소벨 Direction — min:{direction.min():.1f}° max:{direction.max():.1f}°")

    compare(
        ["원본", "가우시안 블러", "노이즈 추가", "중앙값 필터",
         "샤프닝", "소벨 X", "소벨 Y", "그라디언트 크기"],
        [img, blurred, noisy, median, sharpened, sobelx_vis, sobely_vis, mag_vis],
        cols=4
    )


# ─────────────────────────────────────────────────────────
# 5. Canny 엣지 검출 — 단계별
# ─────────────────────────────────────────────────────────

def section5_canny():
    print("\n" + "="*60)
    print("SECTION 5: Canny 엣지 검출 (단계별)")
    print("="*60)

    img  = make_sample_image()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Step 1: 가우시안 블러
    step1_blur = cv2.GaussianBlur(gray, (5, 5), 1.4)

    # Step 2: 소벨 그라디언트
    gx = cv2.Sobel(step1_blur, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(step1_blur, cv2.CV_64F, 0, 1, ksize=3)
    step2_mag = np.hypot(gx, gy)
    step2_mag = (step2_mag / step2_mag.max() * 255).astype(np.uint8)

    # Step 3~5: OpenCV Canny (NMS + 이중 임계값 + 히스테리시스 포함)
    step3_canny_low  = cv2.Canny(gray, threshold1=30,  threshold2=100)
    step3_canny_high = cv2.Canny(gray, threshold1=100, threshold2=200)
    step3_canny_opt  = cv2.Canny(gray, threshold1=50,  threshold2=150)

    print("Canny 파라미터 영향:")
    print(f"  낮은 임계값 엣지 픽셀 수: {step3_canny_low.sum()//255}")
    print(f"  최적 임계값 엣지 픽셀 수: {step3_canny_opt.sum()//255}")
    print(f"  높은 임계값 엣지 픽셀 수: {step3_canny_high.sum()//255}")

    compare(
        ["원본", "Step1: 블러", "Step2: 그라디언트",
         "Canny(30,100)", "Canny(50,150)", "Canny(100,200)"],
        [img, step1_blur, step2_mag,
         step3_canny_low, step3_canny_opt, step3_canny_high]
    )


# ─────────────────────────────────────────────────────────
# 6. 모폴로지 연산
# ─────────────────────────────────────────────────────────

def section6_morphology():
    print("\n" + "="*60)
    print("SECTION 6: 모폴로지 연산")
    print("="*60)

    # 이진 이미지 생성
    binary = np.zeros((200, 300), dtype=np.uint8)
    cv2.circle(binary, (75, 100), 50, 255, -1)
    cv2.circle(binary, (200, 100), 40, 255, -1)
    # 작은 노이즈 추가
    for _ in range(30):
        x, y = np.random.randint(0, 300), np.random.randint(0, 200)
        binary[y, x] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    dilated  = cv2.dilate(binary, kernel, iterations=1)   # 팽창: 흰 영역 확장
    eroded   = cv2.erode(binary, kernel, iterations=1)    # 침식: 흰 영역 축소
    opened   = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel)  # 열기: 침식→팽창 (노이즈 제거)
    closed   = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)  # 닫기: 팽창→침식 (구멍 채우기)
    gradient = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)  # 윤곽선

    compare(
        ["원본(노이즈 포함)", "팽창(Dilation)", "침식(Erosion)",
         "열기(Open)", "닫기(Close)", "모폴로지 그라디언트"],
        [binary, dilated, eroded, opened, closed, gradient]
    )


# ─────────────────────────────────────────────────────────
# 7. 특징점 검출 — SIFT & ORB
# ─────────────────────────────────────────────────────────

def section7_feature_detection():
    print("\n" + "="*60)
    print("SECTION 7: 특징점 검출 (SIFT & ORB)")
    print("="*60)

    img  = make_sample_image(300, 300)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ── SIFT (Scale-Invariant Feature Transform) ──
    # 스케일/회전에 불변한 특징점, 128차원 디스크립터
    sift = cv2.SIFT_create(nfeatures=200)
    kp_sift, desc_sift = sift.detectAndCompute(gray, None)
    img_sift = cv2.drawKeypoints(img, kp_sift, None,
                                  flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # ── ORB (Oriented FAST + Rotated BRIEF) ──
    # 오픈소스, 빠름, 32바이트 이진 디스크립터
    orb = cv2.ORB_create(nfeatures=200)
    kp_orb, desc_orb = orb.detectAndCompute(gray, None)
    img_orb = cv2.drawKeypoints(img, kp_orb, None,
                                 color=(0, 255, 0))

    print(f"SIFT 특징점: {len(kp_sift)}개, 디스크립터: {desc_sift.shape if desc_sift is not None else 'None'}")
    print(f"ORB  특징점: {len(kp_orb)}개,  디스크립터: {desc_orb.shape if desc_orb is not None else 'None'}")

    # ── 특징점 매칭 (Brute-Force) ──
    img2  = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)  # 90도 회전 이미지
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    kp2, desc2 = orb.detectAndCompute(gray2, None)

    bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(desc_orb, desc2) if desc_orb is not None and desc2 is not None else []
    matches = sorted(matches, key=lambda m: m.distance)[:30]
    img_match = cv2.drawMatches(img, kp_orb, img2, kp2, matches, None,
                                 flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    print(f"ORB 매칭 결과: {len(matches)}개 매칭")

    compare(
        ["원본", "SIFT 특징점", "ORB 특징점", "ORB 매칭 (원본 vs 회전)"],
        [img,   img_sift,     img_orb,     img_match],
        cols=2
    )


# ─────────────────────────────────────────────────────────
# 8. 이미지 변환
# ─────────────────────────────────────────────────────────

def section8_transforms():
    print("\n" + "="*60)
    print("SECTION 8: 기하학적 변환")
    print("="*60)

    img = make_sample_image()
    h, w = img.shape[:2]

    # ── 어파인 변환 (Affine Transform) ──
    # 평행 이동 + 회전 + 스케일 (평행선 보존)
    angle  = 30
    center = (w // 2, h // 2)
    M_rot  = cv2.getRotationMatrix2D(center, angle, scale=1.0)
    rotated = cv2.warpAffine(img, M_rot, (w, h))

    # 평행 이동
    tx, ty = 30, 20
    M_trans = np.float32([[1, 0, tx], [0, 1, ty]])
    translated = cv2.warpAffine(img, M_trans, (w, h))

    # ── 원근 변환 (Perspective Transform) ──
    # 4개 점으로 정의되는 임의의 사각형 → 직사각형
    src_pts = np.float32([[20, 20], [235, 10], [245, 245], [10, 240]])
    dst_pts = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    M_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped  = cv2.warpPerspective(img, M_persp, (w, h))

    print(f"회전 행렬 M_rot:\n{M_rot}")
    print(f"원근 행렬 M_persp:\n{M_persp}")

    compare(
        ["원본", f"회전({angle}°)", "평행 이동", "원근 변환"],
        [img,   rotated,          translated, warped]
    )


# ─────────────────────────────────────────────────────────
# 9. 컨볼루션 직접 구현 (NumPy)
# ─────────────────────────────────────────────────────────

def section9_conv_from_scratch():
    """
    NumPy만으로 2D 컨볼루션 구현
    딥러닝 CNN의 핵심 연산을 직접 이해하기 위함
    """
    print("\n" + "="*60)
    print("SECTION 9: 컨볼루션 직접 구현 (NumPy)")
    print("="*60)

    def conv2d_naive(img: np.ndarray, kernel: np.ndarray,
                     padding: int = 0, stride: int = 1) -> np.ndarray:
        """
        순수 NumPy 2D 컨볼루션 (가장 직관적인 구현)

        수식: Out[i,j] = Σ_m Σ_n  img[i*s+m, j*s+n] · kernel[m,n]

        Args:
            img:     입력 (H, W) 또는 (H, W, C)
            kernel:  (kH, kW)
            padding: 제로 패딩 크기
            stride:  스트라이드
        Returns:
            출력 배열
        """
        # 그레이스케일로 처리
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            img = img.astype(np.float32)

        H, W   = img.shape
        kH, kW = kernel.shape

        # 패딩
        if padding > 0:
            img = np.pad(img, padding, mode="constant", constant_values=0)
            H_pad, W_pad = img.shape
        else:
            H_pad, W_pad = H, W

        # 출력 크기 계산
        H_out = (H_pad - kH) // stride + 1
        W_out = (W_pad - kW) // stride + 1
        output = np.zeros((H_out, W_out), dtype=np.float32)

        # 컨볼루션 연산 (3중 루프 — 느리지만 명확)
        for i in range(H_out):
            for j in range(W_out):
                patch = img[i*stride : i*stride+kH,
                            j*stride : j*stride+kW]
                output[i, j] = np.sum(patch * kernel)  # 원소별 곱 후 합산

        return output

    def conv2d_fast(img: np.ndarray, kernel: np.ndarray,
                    padding: int = 0, stride: int = 1) -> np.ndarray:
        """
        im2col 기법을 활용한 빠른 컨볼루션
        → 패치를 행렬로 펼쳐 행렬 곱으로 한 번에 계산

        핵심 아이디어:
          각 출력 위치의 패치(kH×kW)를 벡터로 펼침 → (H_out*W_out, kH*kW) 행렬
          커널도 벡터로 펼침              → (kH*kW,) 벡터
          행렬-벡터 곱 한 번으로 전체 계산 완료!
        """
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            img = img.astype(np.float32)

        H, W   = img.shape
        kH, kW = kernel.shape

        if padding > 0:
            img = np.pad(img, padding, mode="constant")

        H_pad, W_pad = img.shape
        H_out = (H_pad - kH) // stride + 1
        W_out = (W_pad - kW) // stride + 1

        # im2col: 각 슬라이딩 위치의 패치를 행으로 쌓기
        cols = []
        for i in range(H_out):
            for j in range(W_out):
                patch = img[i*stride:i*stride+kH, j*stride:j*stride+kW]
                cols.append(patch.flatten())

        img_col    = np.stack(cols, axis=0)     # (H_out*W_out, kH*kW)
        kernel_col = kernel.flatten()           # (kH*kW,)
        result     = img_col @ kernel_col       # 행렬-벡터 곱
        return result.reshape(H_out, W_out)

    # ── 테스트 ──
    img = make_sample_image()

    # 커널 정의
    kernel_gaussian = np.array([[1, 2, 1],
                                  [2, 4, 2],
                                  [1, 2, 1]], dtype=np.float32) / 16.0

    kernel_sobelx   = np.array([[-1, 0, 1],
                                  [-2, 0, 2],
                                  [-1, 0, 1]], dtype=np.float32)

    kernel_laplacian = np.array([[ 0, -1,  0],
                                   [-1,  4, -1],
                                   [ 0, -1,  0]], dtype=np.float32)

    # NumPy 구현 결과
    out_gauss    = conv2d_fast(img, kernel_gaussian)
    out_sobel    = conv2d_fast(img, kernel_sobelx)
    out_laplacian= conv2d_fast(img, kernel_laplacian)

    # OpenCV 결과와 비교
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cv_gauss    = cv2.filter2D(gray, cv2.CV_32F, kernel_gaussian)
    cv_sobel    = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)

    # 오차 확인
    diff_gauss = np.abs(out_gauss - cv_gauss).max()
    print(f"가우시안 NumPy vs OpenCV 최대 오차: {diff_gauss:.6f}")
    print(f"(거의 0에 가까우면 구현 정확)")

    # 성능 비교
    import time
    n_trials = 5

    t0 = time.perf_counter()
    for _ in range(n_trials):
        _ = conv2d_naive(img, kernel_gaussian)
    t_naive = (time.perf_counter() - t0) / n_trials

    t0 = time.perf_counter()
    for _ in range(n_trials):
        _ = conv2d_fast(img, kernel_gaussian)
    t_fast = (time.perf_counter() - t0) / n_trials

    t0 = time.perf_counter()
    for _ in range(n_trials):
        _ = cv2.filter2D(gray, cv2.CV_32F, kernel_gaussian)
    t_cv = (time.perf_counter() - t0) / n_trials

    print(f"\n속도 비교 (256×256 이미지, 3×3 커널):")
    print(f"  Naive 루프:  {t_naive*1000:.2f} ms")
    print(f"  im2col:      {t_fast*1000:.2f} ms  ({t_naive/t_fast:.1f}x 빠름)")
    print(f"  OpenCV C++:  {t_cv*1000:.2f} ms   ({t_naive/t_cv:.1f}x 빠름)")

    # 시각화
    def to_vis(arr):
        arr = arr.copy()
        arr -= arr.min()
        if arr.max() > 0:
            arr /= arr.max()
        return (arr * 255).astype(np.uint8)

    compare(
        ["원본 Grayscale", "직접 구현: 가우시안", "직접 구현: 소벨X", "직접 구현: 라플라시안"],
        [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
         to_vis(out_gauss), to_vis(out_sobel), to_vis(out_laplacian)]
    )


# ─────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────

def main():
    print("Computer Vision 기초 실습 — OpenCV + NumPy")
    print("각 섹션을 순서대로 실행합니다.\n")

    section1_image_basics()
    section2_color_spaces()
    section3_histogram()
    section4_filtering()
    section5_canny()
    section6_morphology()
    section7_feature_detection()
    section8_transforms()
    section9_conv_from_scratch()

    print("\n모든 섹션 완료!")


if __name__ == "__main__":
    main()
