# p3_3_check_continuous.py
# [새로 작성] 연속 동작 예측 / 동작 없음 / 횟수 세기를 "학습 영상만으로" 확인하고 설정값을 정한다.
# 최종 테스트 영상(test_data)은 절대 쓰지 않는다.
#   A) 횟수 세기: 학습 영상 18개 각각에서 센 횟수 vs 실제 횟수
#   B) 확신도 기준(CONF_THRESHOLD): 장소 교차 검증에서 맞은 창/틀린 창의 확률 분포
#   C) 연속 동작: 같은 회차의 crunch -> bicycle -> legraise 영상을 이어 붙여 '가짜 연속 영상'을 만들고,
#      그 장소를 학습에 안 쓴 모델로 프레임마다 라벨을 맞혀 본다 (장소 교차 검증과 같은 방식)

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from config import PLACE_OF_SESSION
from p2_create_dataset import load_raw_keypoints, preprocess_motion
from p3_train_mlp import train_one_model
from continuous import label_frames, to_segments, FPS
from rep_counter import rep_signal, count_reps

ROOT = Path(__file__).resolve().parent.parent
KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
DATA_DIR = ROOT / "data" / "dataset"
RESULT_DIR = ROOT / "results"
ORDER = ["crunch", "bicycle", "legraise"]     # random_test_01과 같은 순서로 이어 붙인다


def load_clip(exercise, session):
    return load_raw_keypoints(KEYPOINT_DIR / exercise / f"{exercise}_train_0{session}.npz")


def check_rep_counting(true_reps):
    """A) 학습 영상 하나 = 운동 하나. 영상 전체를 한 구간으로 보고 센다."""
    rows = []
    for exercise in ORDER:
        for session in range(1, 7):
            motion = preprocess_motion(load_clip(exercise, session))
            signal = rep_signal(motion, exercise)
            lo, hi = np.percentile(signal, [5, 95])
            row = {"exercise": exercise, "session": session,
                   "signal_range": round(hi - lo, 1),
                   "counted": len(count_reps(signal, exercise)),
                   "true": true_reps.get((exercise, session))}
            if exercise == "crunch":   # 비교용: 처음에 쓰던 크런치 신호 (코-무릎 거리)
                knee = motion[:, [25, 26]].mean(axis=1)
                old = np.linalg.norm(motion[:, 0] - knee, axis=1) * 100
                row["counted_nose_knee"] = len(count_reps(old, exercise))
            rows.append(row)
    df = pd.DataFrame(rows)
    df["correct"] = df["counted"] == df["true"]
    print("\n[A] Rep counting on training clips")
    print(df.to_string(index=False))
    df.to_csv(RESULT_DIR / "continuous_A_rep_counts.csv", index=False)


def train_fold_models(class_names):
    """장소마다: 그 장소를 뺀 데이터로 학습한 모델 (exp4 설정)"""
    X = np.load(DATA_DIR / "X_all.npy")
    y = np.load(DATA_DIR / "y_all.npy")
    places = np.array([PLACE_OF_SESSION[s] for s in np.load(DATA_DIR / "session_all.npy")])
    models, rows = {}, []
    for place in sorted(set(places.tolist())):
        is_val = places == place
        model, _ = train_one_model(X[~is_val], y[~is_val], len(class_names))
        model.eval()
        models[place] = model
        with torch.no_grad():
            prob = torch.softmax(model(torch.tensor(X[is_val])), dim=1).numpy()
        rows += [{"max_prob": p.max(), "correct": p.argmax() == t} for p, t in zip(prob, y[is_val])]
    return models, pd.DataFrame(rows)


def check_confidence(windows):
    """B) 확률 기준을 바꿔 가며, 맞은 창과 틀린 창이 각각 몇 % 'none'이 되는지"""
    rows = []
    for th in [0.5, 0.6, 0.7, 0.8, 0.9]:
        low = windows["max_prob"] < th
        rows.append({"threshold": th,
                     "correct_windows_to_none_%": round(100 * low[windows["correct"]].mean(), 1),
                     "wrong_windows_to_none_%": round(100 * low[~windows["correct"]].mean(), 1)})
    df = pd.DataFrame(rows)
    print(f"\n[B] Confidence threshold (out-of-fold windows: {windows['correct'].sum()} correct, "
          f"{(~windows['correct']).sum()} wrong)")
    print(df.to_string(index=False))
    df.to_csv(RESULT_DIR / "continuous_B_confidence.csv", index=False)


def check_continuous(models, class_names, true_reps):
    """C) 가짜 연속 영상으로 프레임 정확도, 구간 수, 횟수를 비교한다"""
    variants = {"argmax only": dict(use_none=False, use_merge=False),
                "+ merge short": dict(use_none=False, use_merge=True),
                "+ none (motion only)": dict(use_none=True, use_merge=True, conf_th=0.0),
                "+ none (conf 0.6)": dict(use_none=True, use_merge=True, conf_th=0.6),
                "+ none (conf 0.7)": dict(use_none=True, use_merge=True, conf_th=0.7),
                "+ none (conf 0.8)": dict(use_none=True, use_merge=True, conf_th=0.8)}
    rows = []
    for session in range(1, 7):
        clips = [load_clip(e, session) for e in ORDER]
        truth = np.concatenate([[e] * len(c) for e, c in zip(ORDER, clips)])
        motion = preprocess_motion(np.concatenate(clips))     # 이어 붙인 영상 전체에 전처리 1번
        model = models[PLACE_OF_SESSION[session]]              # 이 장소를 학습에 안 쓴 모델

        for name, option in variants.items():
            labels, fprob, fmotion = label_frames(model, motion, class_names, **option)
            segments = [s for s in to_segments(labels)]
            reps = {}
            for label, start, end in segments:                 # 구간마다 횟수 세기
                if label != "none":
                    n = len(count_reps(rep_signal(motion[start:end], label), label))
                    reps[label] = reps.get(label, 0) + n
            rows.append({
                "session": session, "variant": name,
                "frame_acc": round((labels == truth).mean(), 3),
                "none_%": round(100 * (labels == "none").mean(), 1),
                "segments": len(segments),
                "reps_exact": sum(reps.get(e, 0) == true_reps.get((e, session)) for e in ORDER),  # 3개 중
                **{f"reps_{e}": reps.get(e, 0) for e in ORDER},
                **{f"true_{e}": true_reps.get((e, session)) for e in ORDER},
            })
            if session == 1 and name == "+ none (conf 0.6)":
                plot_timeline(labels, truth, fprob, fmotion, class_names, "continuous_C_session1.png")

    df = pd.DataFrame(rows)
    print("\n[C] Synthetic continuous videos (crunch -> bicycle -> legraise, place-held-out model)")
    print(df.to_string(index=False))
    print("\nMean over sessions:")
    summary = df.groupby("variant", sort=False).agg(
        frame_acc=("frame_acc", "mean"), none_pct=("none_%", "mean"),
        segments=("segments", "mean"), reps_exact_of_18=("reps_exact", "sum"))
    print(summary.round(3).to_string())
    summary.round(3).to_csv(RESULT_DIR / "continuous_C_summary.csv")
    df.to_csv(RESULT_DIR / "continuous_C_synthetic.csv", index=False)


def plot_timeline(labels, truth, fprob, fmotion, class_names, filename):
    t = np.arange(len(labels)) / FPS
    names = class_names + ["none"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(t, [names.index(v) for v in truth], label="true", lw=3, alpha=0.4)
    axes[0].plot(t, [names.index(v) for v in labels], label="predicted")
    axes[0].set_yticks(range(len(names)), names)
    axes[0].legend()
    for k, name in enumerate(class_names):
        axes[1].plot(t, fprob[:, k], label=name)
    axes[1].set_ylabel("probability")
    axes[1].legend()
    axes[2].plot(t, fmotion)
    axes[2].set_ylabel("motion (cm)")
    axes[2].set_xlabel("time (sec)")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / filename)
    plt.close(fig)


def main():
    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = sorted(labels, key=labels.get)

    # 실제 횟수 (data/rep_counts.csv, 촬영한 사람이 확인한 값)
    counts = pd.read_csv(ROOT / "data" / "rep_counts.csv")
    true_reps = {(r.exercise, r.session): r.reps for r in counts.itertuples()}

    check_rep_counting(true_reps)
    models, windows = train_fold_models(class_names)
    check_confidence(windows)
    check_continuous(models, class_names, true_reps)


if __name__ == "__main__":
    main()
