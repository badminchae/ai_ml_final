# rep_counter.py
# [새로 작성] 운동 구간 안에서 횟수를 센다.
# 운동마다 "한 번 할 때 크게 오르내리는 값" 하나를 골라서, 그 값이 낮은 상태와 높은 상태를
# 오가는 횟수를 센다. (낮음 기준 0.35, 높음 기준 0.65로 간격을 둬서 작은 흔들림은 무시)
#
# 횟수 규칙 (촬영할 때 정한 규칙):
#   crunch  : 누운 상태에서 시작. 상체를 말아 올릴 때마다 1회  -> 팔꿈치-무릎 거리가 '낮음'이 될 때 셈
#   legraise: 다리를 든 상태에서 시작. 내렸다가 다시 들면 1회 -> 엉덩이 각도가 다시 '낮음'이 될 때 셈
#   bicycle : 한쪽으로 시작. 반대쪽으로 바꿀 때마다 1회      -> 낮음<->높음이 바뀔 때마다 셈

import numpy as np

from config import MIN_SIGNAL_RANGE

LOW, HIGH = 0.35, 0.65


def joint_angle(a, b, c):
    """세 점 a-b-c에서 b의 각도 (도)"""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(axis=-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def rep_signal(motion, exercise):
    """전처리된 motion (T, 33, 3)에서 운동별 신호 하나를 만든다 (프레임마다 값 1개)"""
    shoulder = motion[:, [11, 12]].mean(axis=1)
    elbow = motion[:, [13, 14]].mean(axis=1)
    hip = motion[:, [23, 24]].mean(axis=1)
    knee = motion[:, [25, 26]].mean(axis=1)
    ankle = motion[:, [27, 28]].mean(axis=1)

    if exercise == "crunch":      # 팔꿈치-무릎 거리 (cm): 누우면 약 45~55, 말아 올리면 약 15~25
        # (처음에는 코-무릎 거리를 썼다. 비교 결과 팔꿈치가 crunch_06까지 맞혀서 바꿨다 - p3_3 참고)
        return np.linalg.norm(elbow - knee, axis=1) * 100
    if exercise == "legraise":    # 어깨-골반-발목 각도: 다리를 들면 약 90도, 내리면 약 170도
        return joint_angle(shoulder, hip, ankle)
    if exercise == "bicycle":     # 왼무릎 - 오른무릎 (몸통 방향 위치 차, cm): 약 +50 <-> -40
        return (motion[:, 25, 0] - motion[:, 26, 0]) * 100
    raise ValueError(exercise)


def count_reps(signal, exercise):
    """신호에서 횟수를 센다. 돌려주는 값: 횟수를 센 프레임 번호 목록 (len = 횟수)"""
    # 5프레임 평균으로 잔떨림 줄이기. 양 끝은 끝 값을 복사해서 채운다
    # (0으로 채우면 마지막 프레임에서 신호가 뚝 떨어져서 1회를 더 세는 버그가 있었다)
    signal = np.convolve(np.pad(signal, 2, mode="edge"), np.ones(5) / 5, mode="valid")

    lo, hi = np.percentile(signal, [5, 95])
    if hi - lo < MIN_SIGNAL_RANGE[exercise]:     # 오르내림이 너무 작으면 운동이 아니라고 본다
        return []
    s = (signal - lo) / (hi - lo)                # 0(가장 낮음) ~ 1(가장 높음)으로 맞추기

    state = "low" if s[0] < 0.5 else "high"      # 시작 자세
    rep_frames = []
    for t, v in enumerate(s):
        if state == "high" and v < LOW:
            state = "low"
        elif state == "low" and v > HIGH:
            state = "high"
        else:
            continue
        # 상태가 바뀐 순간
        if exercise == "bicycle" or state == "low":
            rep_frames.append(t)
    return rep_frames
