# p3_2_analyze_errors.py
# [새로 작성] 교차 검증에서 틀린 창(window)이 어느 영상의 몇 초 구간인지 찾는다.
# p3와 같은 설정(config.py)으로 fold를 다시 학습하고, 검증 창마다 예측 확률을 기록한다.
# 실행: p2 -> p3 다음에 실행 (config.py의 EXP_NAME 실험을 분석)

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from config import EXP_NAME, FOLD_BY, PLACE_OF_SESSION
from p2_create_dataset import STRIDE
from p3_train_mlp import train_one_model

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
RESULT_DIR = ROOT / "results"
FPS = 30  # 촬영 영상은 약 29~30fps


def window_index_in_video(y, sessions):
    """p2는 영상 하나의 창들을 순서대로 이어 붙였다. 그래서 같은 (클래스, 회차) 안에서 몇 번째 창인지 센다."""
    idx = np.zeros(len(y), dtype=int)
    count = {}
    for i, key in enumerate(zip(y.tolist(), sessions.tolist())):
        idx[i] = count.get(key, 0)
        count[key] = idx[i] + 1
    return idx


def pose_measures(X):
    """
    [추가] 창마다 자세를 숫자 2개로 요약한다 (단위 cm, y = 위쪽).
    - torso_lift: 어깨 중간이 골반 중간보다 얼마나 높은가 (상체를 들어 올린 정도)
    - shoulder_gap: 왼쪽 어깨 높이 - 오른쪽 어깨 높이 (몸이 옆으로 기운 정도, 바이시클의 비틀기와 관련)
    """
    j = X.reshape(len(X), X.shape[1], 33, 3)
    shoulder = j[:, :, [11, 12], 1].mean(axis=2)
    hip = j[:, :, [23, 24], 1].mean(axis=2)
    torso_lift = (shoulder - hip).mean(axis=1) * 100
    shoulder_gap = (j[:, :, 11, 1] - j[:, :, 12, 1]).mean(axis=1) * 100
    return torso_lift, shoulder_gap


def main():
    X = np.load(DATA_DIR / "X_all.npy")
    y = np.load(DATA_DIR / "y_all.npy")
    sessions = np.load(DATA_DIR / "session_all.npy")
    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = sorted(labels, key=labels.get)
    win_idx = window_index_in_video(y, sessions)

    if FOLD_BY == "place":
        groups = np.array([PLACE_OF_SESSION[s] for s in sessions])
    else:
        groups = sessions

    rows = []
    for g in sorted(set(groups.tolist())):
        is_val = groups == g
        model, _ = train_one_model(X[~is_val], y[~is_val], len(class_names))
        model.eval()
        with torch.no_grad():
            prob = torch.softmax(model(torch.tensor(X[is_val])), dim=1).numpy()

        for i, p in zip(np.where(is_val)[0], prob):
            rows.append({
                "val_group": g,
                "class": class_names[y[i]],
                "session": sessions[i],
                "window": win_idx[i],
                "start_sec": round(win_idx[i] * STRIDE / FPS, 1),
                "pred": class_names[p.argmax()],
                **{f"p_{name}": round(float(p[k]), 3) for k, name in enumerate(class_names)},
            })

    df = pd.DataFrame(rows)
    df["correct"] = df["class"] == df["pred"]

    # 자세 요약값을 붙인다 (rows는 fold 순서라서, 원래 창 번호 순서로 맞춰 붙인다)
    order = np.concatenate([np.where(groups == g)[0] for g in sorted(set(groups.tolist()))])
    torso_lift, shoulder_gap = pose_measures(X)
    df["torso_lift_cm"] = np.round(torso_lift[order], 1)
    df["shoulder_gap_cm"] = np.round(shoulder_gap[order], 1)
    print("\nMean pose per video (cm):")
    print(df.groupby(["class", "session"])[["torso_lift_cm", "shoulder_gap_cm"]].mean().round(1).to_string())
    df["n_windows"] = df.groupby(["class", "session"])["window"].transform("max") + 1

    wrong = df[~df["correct"]]
    wrong.to_csv(RESULT_DIR / f"{EXP_NAME}_errors.csv", index=False)
    print(f"Wrong windows: {len(wrong)} / {len(df)}")
    print(wrong[["class", "session", "window", "n_windows", "start_sec", "pred",
                 "p_bicycle", "p_crunch", "torso_lift_cm", "shoulder_gap_cm"]].to_string(index=False))

    # 틀린 창이 있는 영상 안에서, 틀린 창과 맞은 창의 자세 비교
    bad = df.set_index(["class", "session"]).index.isin(wrong.set_index(["class", "session"]).index)
    print("\nInside videos with errors - wrong vs correct windows (cm):")
    print(df[bad].groupby("correct")[["torso_lift_cm", "shoulder_gap_cm"]].mean().round(1).to_string())

    # 틀린 창이 있는 영상마다, 시간에 따른 예측 확률 그래프
    videos = wrong[["class", "session"]].drop_duplicates().values.tolist()
    if not videos:
        return
    fig, axes = plt.subplots(len(videos), 1, figsize=(10, 2.8 * len(videos)), squeeze=False)
    for ax, (cls, ses) in zip(axes[:, 0], videos):
        v = df[(df["class"] == cls) & (df["session"] == ses)]
        for name in class_names:
            ax.plot(v["start_sec"], v[f"p_{name}"], marker=".", label=name)
        for t in v.loc[~v["correct"], "start_sec"]:
            ax.axvspan(t, t + 1.0, color="red", alpha=0.08)
        ax.set_title(f"{cls}_train_0{ses} (red = wrong windows)")
        ax.set_xlabel("window start (sec)")
        ax.set_ylabel("probability")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"{EXP_NAME}_error_timeline.png")
    print(f"Saved: results/{EXP_NAME}_errors.csv, _error_timeline.png")


if __name__ == "__main__":
    main()
