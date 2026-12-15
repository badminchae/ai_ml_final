# continuous.py
# [새로 작성] 여러 운동이 이어지는 긴 영상을 프레임마다 라벨링한다.
#   1) 연속 동작 예측: 30프레임 창을 촘촘하게(PRED_STRIDE) 밀면서 모델로 예측
#   2) 동작 없음: 2초 동안 거의 안 움직이거나, 모델 확신도가 낮으면 "none"
#   3) 너무 짧은 구간은 앞 구간에 합쳐서 라벨이 깜빡이지 않게 한다
# 설정값은 config.py에 있고, 학습 영상으로만 정했다 (p3_3_check_continuous.py).

import numpy as np
import torch

from config import PRED_STRIDE, MOTION_WINDOW, MOTION_THRESHOLD, CONF_THRESHOLD, MIN_SEGMENT_SEC
from p2_create_dataset import SEQ_LENGTH

FPS = 30
# 움직임을 잴 관절: 코, 어깨, 팔꿈치, 골반, 무릎, 발목 (손목/손가락은 가려지는 일이 많아서 뺐다)
MOTION_JOINTS = [0, 11, 12, 13, 14, 23, 24, 25, 26, 27, 28]


def window_probs(model, motion, stride=PRED_STRIDE):
    """창(30프레임)을 stride 간격으로 밀면서 클래스 확률을 구한다. 마지막 창은 영상 끝에 맞춘다."""
    starts = list(range(0, len(motion) - SEQ_LENGTH + 1, stride))
    if starts[-1] != len(motion) - SEQ_LENGTH:
        starts.append(len(motion) - SEQ_LENGTH)

    X = np.stack([motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99) for s in starts])
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor(X, dtype=torch.float32)), dim=1).numpy()
    return np.array(starts), prob


def frame_probs(starts, prob, n_frames):
    """프레임마다 확률 = 그 프레임을 포함하는 창들의 확률 평균 (자연스럽게 약 1초 평균이 된다)"""
    total = np.zeros((n_frames, prob.shape[1]))
    count = np.zeros(n_frames)
    for s, p in zip(starts, prob):
        total[s:s + SEQ_LENGTH] += p
        count[s:s + SEQ_LENGTH] += 1
    return total / count[:, None]


def frame_motion(motion, window=MOTION_WINDOW):
    """프레임마다, 그 프레임을 가운데로 하는 2초 동안 '가장 많이 움직인 관절'의 흔들림(표준편차, cm)"""
    half = window // 2
    out = np.zeros(len(motion))
    for t in range(len(motion)):
        seg = motion[max(0, t - half): t + half, MOTION_JOINTS]      # (프레임, 관절, xyz)
        out[t] = seg.std(axis=0).mean(axis=1).max() * 100
    return out


def to_segments(labels):
    """프레임 라벨 -> [라벨, 시작 프레임, 끝 프레임(포함 안 함)] 목록"""
    segments = []
    start = 0
    for t in range(1, len(labels) + 1):
        if t == len(labels) or labels[t] != labels[start]:
            segments.append([labels[start], start, t])
            start = t
    return segments


def merge_short_segments(labels, min_frames):
    """min_frames보다 짧은 구간은 앞 구간의 라벨로 바꾼다 (첫 구간이면 뒤 구간 라벨)"""
    segments = to_segments(labels)
    for i, (label, start, end) in enumerate(segments):
        if end - start < min_frames and len(segments) > 1:
            neighbor = segments[i - 1][0] if i > 0 else segments[i + 1][0]
            segments[i][0] = neighbor
    merged = np.empty(len(labels), dtype=object)
    for label, start, end in segments:
        merged[start:end] = label
    return merged


def label_frames(model, motion, class_names, use_none=True, use_merge=True, conf_th=CONF_THRESHOLD):
    """
    전처리된 motion (T, 33, 3) -> 프레임마다 라벨 (운동 이름 또는 "none")
    함께 돌려주는 값: 프레임별 확률, 프레임별 움직임 (그래프용)
    """
    starts, prob = window_probs(model, motion)
    fprob = frame_probs(starts, prob, len(motion))
    fmotion = frame_motion(motion)

    labels = np.array(class_names, dtype=object)[fprob.argmax(axis=1)]
    if use_none:
        labels[fprob.max(axis=1) < conf_th] = "none"          # 모델이 확신하지 못함
        labels[fmotion < MOTION_THRESHOLD] = "none"            # 2초 동안 거의 안 움직임
    if use_merge:
        labels = merge_short_segments(labels, int(MIN_SEGMENT_SEC * FPS))
    return labels, fprob, fmotion
