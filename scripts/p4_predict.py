# p4_predict.py
# [수정] 원래는 영상 하나에 라벨 하나(모든 창 확률 평균)만 냈다.
# 여러 운동이 이어지는 영상을 위해, 프레임마다 운동 / 동작 없음(none) / 횟수를 낸다.
#
# 실행 예:  python p4_predict.py ../data/test_keypoints/random/random_test_01.npz
# 결과:     results/predict_<파일이름>_segments.csv  (구간별 운동과 횟수)
#           results/predict_<파일이름>_frames.csv    (프레임별 라벨, 확률, 누적 횟수 -> 데모 영상에 사용)
#           results/predict_<파일이름>_timeline.png
# 주의: 최종 테스트 영상은 모든 모델과 설정이 정해진 뒤에 한 번만 실행한다.

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from config import EXP_NAME
from p2_create_dataset import load_raw_keypoints, preprocess_motion
from p3_train_mlp import ActionMLP
from continuous import label_frames, to_segments, FPS
from rep_counter import rep_signal, count_reps

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "checkpoints" / f"{EXP_NAME}.pth"     # 6개 회차 전부로 학습한 최종 모델
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
RESULT_DIR = ROOT / "results"


def predict_video(motion, model, class_names):
    """전처리된 motion -> 프레임별 표, 구간별 표"""
    labels, fprob, fmotion = label_frames(model, motion, class_names)

    rep_count = np.zeros(len(motion), dtype=int)     # 프레임마다 '그 운동을 지금까지 몇 번 했나'
    seg_rows = []
    for label, start, end in to_segments(labels):
        reps = []
        if label != "none":
            reps = [start + f for f in count_reps(rep_signal(motion[start:end], label), label)]
            for f in reps:
                rep_count[f:end] += 1
        seg_rows.append({"label": label,
                         "start_sec": round(start / FPS, 2), "end_sec": round(end / FPS, 2),
                         "reps": len(reps),
                         "mean_conf": round(float(fprob[start:end].max(axis=1).mean()), 3)})

    frames = pd.DataFrame({"frame": np.arange(len(motion)), "label": labels,
                           "confidence": fprob.max(axis=1).round(3),
                           "motion_cm": fmotion.round(2), "rep_count": rep_count})
    for k, name in enumerate(class_names):
        frames[f"p_{name}"] = fprob[:, k].round(3)
    return frames, pd.DataFrame(seg_rows)


def plot_timeline(frames, class_names, title, path):
    t = frames["frame"] / FPS
    names = class_names + ["none"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(t, [names.index(v) for v in frames["label"]])
    axes[0].set_yticks(range(len(names)), names)
    axes[0].set_title(title)
    for name in class_names:
        axes[1].plot(t, frames[f"p_{name}"], label=name)
    axes[1].set_ylabel("probability")
    axes[1].legend()
    axes[2].plot(t, frames["rep_count"])
    axes[2].set_ylabel("rep count (current exercise)")
    axes[2].set_xlabel("time (sec)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    if len(sys.argv) < 2:
        print("Usage: python p4_predict.py <keypoint file (.npz)>")
        return
    input_path = Path(sys.argv[1])

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = sorted(labels, key=labels.get)

    model = ActionMLP(num_classes=len(class_names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    motion = preprocess_motion(load_raw_keypoints(input_path))    # 학습 때와 같은 전처리
    frames, segments = predict_video(motion, model, class_names)

    print(f"Input: {input_path.name} | frames: {len(motion)} ({len(motion) / FPS:.1f} s) | model: {EXP_NAME}")
    print(segments.to_string(index=False))
    for name in class_names:
        print(f"  {name}: {segments.loc[segments['label'] == name, 'reps'].sum()} reps")

    stem = f"predict_{input_path.stem}"
    frames.to_csv(RESULT_DIR / f"{stem}_frames.csv", index=False)
    segments.to_csv(RESULT_DIR / f"{stem}_segments.csv", index=False)
    plot_timeline(frames, class_names, input_path.stem, RESULT_DIR / f"{stem}_timeline.png")
    print(f"Saved: results/{stem}_segments.csv, _frames.csv, _timeline.png")


if __name__ == "__main__":
    main()
