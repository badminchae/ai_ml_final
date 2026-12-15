# p5_evaluate_test.py
# [새로 작성] 학습/검증에 쓰지 않은 최종 테스트 영상으로 모델을 평가한다.
# 주의: 최종 모델이 정해진 뒤 마지막에 한 번만 실행한다. (테스트 결과를 보고 모델을 고치지 않는다)
#   - 창(1초 구간) 단위 정확도 + 혼동 행렬
#   - 영상 단위 정확도 (p4처럼 창들의 확률을 평균해서 영상 하나에 라벨 하나)

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

# 학습 때와 "똑같은" 전처리를 써야 하므로 p2의 함수를 그대로 가져온다.
from p2_create_dataset import load_raw_keypoints, preprocess_motion, create_sequences
from p3_train_mlp import ActionMLP, EXP_NAME

TEST_DIR = ROOT / "data" / "test_keypoints"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
MODEL_PATH = ROOT / "checkpoints" / f"{EXP_NAME}.pth"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)


def main():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)                      # 예: {"bicycle": 0, "crunch": 1, "legraise": 2}
    class_names = sorted(labels, key=labels.get)

    model = ActionMLP(num_classes=len(labels))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    win_true, win_pred = [], []    # 창 단위 정답/예측
    rows = []                      # 영상 단위 결과 표

    for class_name in class_names:
        for path in sorted((TEST_DIR / class_name).glob("*.npz")):
            motion = preprocess_motion(load_raw_keypoints(path))   # 학습 때와 같은 전처리
            X = torch.tensor(np.asarray(create_sequences(motion)), dtype=torch.float32)

            with torch.no_grad():
                prob = torch.softmax(model(X), dim=1).numpy()   # (창 개수, 클래스 수)

            pred = prob.argmax(axis=1)
            true = labels[class_name]
            win_true.extend([true] * len(pred))
            win_pred.extend(pred.tolist())

            video_pred = prob.mean(axis=0).argmax()            # 영상 단위 예측
            rows.append({
                "video": path.stem,
                "windows": len(pred),
                "window_acc": round(float((pred == true).mean()), 3),
                "video_pred": class_names[video_pred],
                "confidence": round(float(prob.mean(axis=0).max()), 3),
                "correct": bool(video_pred == true),
            })

    # 1) 영상별 결과 표
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(RESULT_DIR / f"{EXP_NAME}_test_videos.csv", index=False)

    # 2) 창 단위 정확도, F1, 혼동 행렬
    win_true, win_pred = np.array(win_true), np.array(win_pred)
    win_acc = (win_true == win_pred).mean()
    macro_f1 = f1_score(win_true, win_pred, average="macro")
    video_acc = df["correct"].mean()

    report = classification_report(win_true, win_pred, target_names=class_names, digits=3)
    print("\n" + report)
    print(f"Test window acc: {win_acc:.3f} | macro F1: {macro_f1:.3f} | video acc: {video_acc:.3f}")
    with open(RESULT_DIR / f"{EXP_NAME}_test_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(win_true, win_pred, labels=list(range(len(class_names))))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
    plt.title(f"{EXP_NAME} (test windows)")
    plt.savefig(RESULT_DIR / f"{EXP_NAME}_test_cm.png", bbox_inches="tight")

    # 3) 최종 테스트 결과표에 한 줄 추가 (실험 비교표 summary.csv와는 따로 저장)
    summary = pd.DataFrame([{
        "exp": EXP_NAME,
        "test_window_acc": round(win_acc, 3),
        "test_macro_f1": round(macro_f1, 3),
        "test_video_acc": round(video_acc, 3),
    }])
    summary_path = RESULT_DIR / "final_test_summary.csv"
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        old = old[old["exp"] != EXP_NAME]          # 같은 실험을 다시 돌리면 덮어쓰기
        summary = pd.concat([old, summary], ignore_index=True)
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved results to results/ ({EXP_NAME}_*)")


if __name__ == "__main__":
    main()
