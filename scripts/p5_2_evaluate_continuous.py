# p5_2_evaluate_continuous.py
# [새로 작성] 최종 테스트 영상 4개에 연속 예측(p4와 같은 방식)을 돌리고 정답(data/test_truth.csv)과 비교한다.
#   - 테스트 영상 3개 (운동 하나씩): 나온 구간, 횟수가 맞는지
#   - random_test_01 (운동 3개 연속): 운동 구간의 프레임 정확도, 운동 사이 구간에서 나온 라벨, 운동별 횟수
# 주의: 최종 모델과 설정이 정해진 뒤 한 번만 실행한다. 결과를 보고 모델이나 설정을 고치지 않는다.

from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from config import EXP_NAME
from p2_create_dataset import load_raw_keypoints, preprocess_motion
from p3_train_mlp import ActionMLP
from continuous import FPS
from p4_predict import predict_video, plot_timeline

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "test_keypoints"
RESULT_DIR = ROOT / "results"


def main():
    with open(ROOT / "data" / "dataset" / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = sorted(labels, key=labels.get)

    model = ActionMLP(num_classes=len(class_names))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{EXP_NAME}.pth", map_location="cpu", weights_only=True))
    model.eval()

    truth = pd.read_csv(ROOT / "data" / "test_truth.csv")
    rep_rows = []

    for video in truth["video"].unique():
        folder = "random" if video.startswith("random") else video.split("_")[0]
        motion = preprocess_motion(load_raw_keypoints(TEST_DIR / folder / f"{video}.npz"))
        frames, segments = predict_video(motion, model, class_names)

        # p4와 같은 결과 파일 (데모 영상에 frames.csv를 쓴다)
        stem = f"predict_{video}"
        frames.to_csv(RESULT_DIR / f"{stem}_frames.csv", index=False)
        segments.to_csv(RESULT_DIR / f"{stem}_segments.csv", index=False)
        plot_timeline(frames, class_names, video, RESULT_DIR / f"{stem}_timeline.png")

        print(f"\n=== {video} ({len(motion) / FPS:.1f} s) ===")
        print(segments.to_string(index=False))

        # 운동별 횟수: 그 운동으로 분류된 구간들의 횟수를 더한다
        for _, row in truth[truth["video"] == video].iterrows():
            counted = int(segments.loc[segments["label"] == row["exercise"], "reps"].sum())
            rep_rows.append({"video": video, "exercise": row["exercise"],
                             "true_reps": row["reps"], "counted": counted,
                             "correct": counted == row["reps"]})

        # random_test_01: 프레임 단위 비교
        if video.startswith("random"):
            pred = frames["label"].to_numpy()
            in_exercise = np.zeros(len(pred), dtype=bool)
            frame_rows = []
            for _, row in truth[truth["video"] == video].iterrows():
                s, e = int(row["start_sec"] * FPS), min(int(row["end_sec"] * FPS), len(pred))
                in_exercise[s:e] = True
                part = pred[s:e]
                frame_rows.append({"part": f"{row['exercise']} ({row['start_sec']}-{row['end_sec']} s)",
                                   "frames": len(part),
                                   "correct_%": round(100 * float((part == row["exercise"]).mean()), 1),
                                   **{f"{n}_%": round(100 * float((part == n).mean()), 1) for n in class_names + ["none"]}})
            # 운동 사이/뒤 구간: 정답이 없으므로 어떤 라벨이 나왔는지만 본다
            gap = pred[~in_exercise]
            frame_rows.append({"part": "between / after exercises (no label given)", "frames": len(gap),
                               "correct_%": np.nan,
                               **{f"{n}_%": round(100 * float((gap == n).mean()), 1) for n in class_names + ["none"]}})
            frame_df = pd.DataFrame(frame_rows)
            ex_total = sum(r["frames"] for r in frame_rows[:-1])
            ex_correct = sum(r["frames"] * r["correct_%"] / 100 for r in frame_rows[:-1])
            print(f"\n[random_test_01] frame accuracy inside exercise parts: {ex_correct / ex_total:.3f}")
            print(frame_df.to_string(index=False))
            frame_df.to_csv(RESULT_DIR / "final_test_random_frames.csv", index=False)

    rep_df = pd.DataFrame(rep_rows)
    print("\n[Rep counts]")
    print(rep_df.to_string(index=False))
    print(f"correct: {rep_df['correct'].sum()}/{len(rep_df)}")
    rep_df.to_csv(RESULT_DIR / "final_test_reps.csv", index=False)


if __name__ == "__main__":
    main()
