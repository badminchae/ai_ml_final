from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay

# [추가] 실험 설정은 config.py에서 가져온다.
from config import EXP_NAME, AUGMENT_FLIP, FOLD_BY, PLACE_OF_SESSION
from p2_create_dataset import flip_motion

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def flip_windows(X):
    """[추가] (N, 30, 99) 창들을 좌우반전한다. 관절 모양 (N, 30, 33, 3)으로 바꿨다가 되돌린다."""
    n, t, _ = X.shape
    return flip_motion(X.reshape(n, t, 33, 3)).reshape(n, t, 99)


def train_one_model(X_train, y_train, num_classes, X_val=None, y_val=None):
    """
    [수정] 원래 main()에 있던 학습 과정을 함수로 묶었다.
    교차 검증에서 같은 학습을 여러 번 반복해야 하기 때문이다.
    모델 구조와 학습 설정(Adam, lr 0.001, batch 16, 30 epoch)은 원래 코드 그대로다.
    """
    torch.manual_seed(42)

    # 좌우반전 증강은 '학습 데이터에만' 추가한다 (검증 데이터는 건드리지 않음)
    if AUGMENT_FLIP:
        X_train = np.concatenate([X_train, flip_windows(X_train)])
        y_train = np.concatenate([y_train, y_train])

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=BATCH_SIZE, shuffle=True
    )

    model = ActionMLP(num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = []  # epoch마다 [train_loss, train_acc, val_loss, val_acc]

    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_loss, train_correct = 0.0, 0

        for X, y in train_loader:
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss /= len(X_train)
        train_acc = train_correct / len(X_train)

        # Validation (검증 데이터가 있을 때만)
        val_loss, val_acc = np.nan, np.nan
        if X_val is not None:
            model.eval()
            with torch.no_grad():
                logits = model(torch.tensor(X_val))
                val_loss = criterion(logits, torch.tensor(y_val)).item()
                val_acc = (logits.argmax(dim=1).numpy() == y_val).mean()

        history.append([train_loss, train_acc, val_loss, val_acc])

    return model, history


def holdout_mask(y, sessions, num_classes):
    """
    [추가] 기본 제공 코드(원래 p2)의 검증 나누기를 그대로 따라 한다.
    클래스마다 영상 6개를 seed 42로 섞고, 20%(=1개)를 검증으로 쓴다. 한 번만 나눈다.
    """
    rng = np.random.default_rng(42)
    is_val = np.zeros(len(y), dtype=bool)
    for c in range(num_classes):
        videos = sorted(set(sessions[y == c].tolist()))
        rng.shuffle(videos)
        is_val |= (y == c) & (sessions == videos[0])
    return is_val


def cross_validate(X, y, sessions, class_names):
    """
    [추가] 교차 검증. config.FOLD_BY에 따라 묶음(fold)을 나눈다.
    - "holdout": 기본 코드처럼 클래스마다 영상 1개를 무작위로 검증 (1번만 나눔)
    - "session": 회차 하나씩 검증 (6-fold)
    - "place"  : 장소 하나씩 검증 (2-fold). 예) 장소1로 학습 -> 장소2로 검증, 그 반대도
    매 fold마다 모델을 처음부터 새로 학습한다.
    """
    if FOLD_BY == "holdout":
        val_masks = {"holdout": holdout_mask(y, sessions, len(class_names))}
    else:
        if FOLD_BY == "place":
            groups = np.array([PLACE_OF_SESSION[s] for s in sessions])
        else:
            groups = sessions
        val_masks = {g: groups == g for g in sorted(set(groups.tolist()))}

    fold_rows, histories = [], []
    all_true, all_pred = [], []

    for g, is_val in val_masks.items():
        if FOLD_BY == "holdout":
            print(f"  Val videos: {sorted(set(zip(y[is_val].tolist(), sessions[is_val].tolist())))} (class, session)")
        model, history = train_one_model(
            X[~is_val], y[~is_val], len(class_names), X[is_val], y[is_val]
        )

        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(X[is_val])).argmax(dim=1).numpy()

        acc = (pred == y[is_val]).mean()
        f1 = f1_score(y[is_val], pred, average="macro")
        per_class = {
            f"acc_{name}": round(float((pred[y[is_val] == i] == i).mean()), 3)
            for i, name in enumerate(class_names)
        }
        fold_rows.append({f"val_{FOLD_BY}": g, "windows": int(is_val.sum()),
                          "val_acc": round(acc, 3), "val_macro_f1": round(f1, 3),
                          **per_class})
        print(f"  Fold (val {FOLD_BY} {g}): acc {acc:.3f} | macro F1 {f1:.3f} | {per_class}")

        histories.append(history)
        all_true.extend(y[is_val].tolist())
        all_pred.extend(pred.tolist())

    return pd.DataFrame(fold_rows), np.array(histories), np.array(all_true), np.array(all_pred)


def save_cv_results(folds, histories, all_true, all_pred, class_names):
    """[추가] 교차 검증 결과를 표, loss 곡선, 혼동 행렬로 저장한다."""
    folds.to_csv(RESULT_DIR / f"{EXP_NAME}_cv_folds.csv", index=False)

    # loss 곡선: 6개 fold의 평균 (옅은 선 = fold 하나하나의 검증 loss)
    epochs = np.arange(1, EPOCHS + 1)
    mean = histories.mean(axis=0)  # (EPOCHS, 4)
    pd.DataFrame(mean, columns=["train_loss", "train_acc", "val_loss", "val_acc"]) \
        .assign(epoch=epochs).to_csv(RESULT_DIR / f"{EXP_NAME}_cv_history.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for h in histories:
        axes[0].plot(epochs, h[:, 2], color="tab:orange", alpha=0.25)
        axes[1].plot(epochs, h[:, 3], color="tab:orange", alpha=0.25)
    axes[0].plot(epochs, mean[:, 0], label="train (mean)", color="tab:blue")
    axes[0].plot(epochs, mean[:, 2], label="val (mean)", color="tab:orange")
    axes[1].plot(epochs, mean[:, 1], label="train (mean)", color="tab:blue")
    axes[1].plot(epochs, mean[:, 3], label="val (mean)", color="tab:orange")
    axes[0].set_title("Loss (thin lines = each fold's val)")
    axes[1].set_title("Accuracy")
    axes[1].set_ylim(0, 1.05)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
    if FOLD_BY == "holdout":
        fig.suptitle(f"{EXP_NAME} - single train/val split (1 video per class)")
    else:
        fig.suptitle(f"{EXP_NAME} - {len(histories)}-fold cross-validation (by {FOLD_BY})")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"{EXP_NAME}_cv_curve.png")
    plt.close(fig)

    # 혼동 행렬: 모든 fold의 검증 예측을 합친 것
    cm = confusion_matrix(all_true, all_pred, labels=list(range(len(class_names))))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
    plt.title(f"{EXP_NAME} (CV, all folds)")
    plt.savefig(RESULT_DIR / f"{EXP_NAME}_cv_cm.png", bbox_inches="tight")
    plt.close()

    # 실험 비교표에 한 줄 추가 (같은 실험을 다시 돌리면 덮어쓴다)
    row = pd.DataFrame([{
        "exp": EXP_NAME,
        "fold_by": FOLD_BY,
        "cv_acc_mean": round(folds["val_acc"].mean(), 3),
        "cv_acc_std": round(folds["val_acc"].std(), 3),
        "cv_acc_worst": round(folds["val_acc"].min(), 3),
        "cv_macro_f1": round(f1_score(all_true, all_pred, average="macro"), 3),
        "final_val_loss_mean": round(float(mean[-1, 2]), 4),
        "final_train_loss_mean": round(float(mean[-1, 0]), 4),
    }])
    summary_path = RESULT_DIR / "summary.csv"
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        row = pd.concat([old[old["exp"] != EXP_NAME], row], ignore_index=True)
    row.to_csv(summary_path, index=False)
    print(f"Saved: results/{EXP_NAME}_cv_folds.csv, _cv_curve.png, _cv_cm.png, summary.csv")


def main():
    # Load dataset (p2에서 만든 전체 창 + 회차 번호)
    X = np.load(DATA_DIR / "X_all.npy")
    y = np.load(DATA_DIR / "y_all.npy")
    sessions = np.load(DATA_DIR / "session_all.npy")
    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = sorted(labels, key=labels.get)

    print(f"Experiment: {EXP_NAME} | windows: {len(X)} | flip aug: {AUGMENT_FLIP}")

    # 1) 교차 검증으로 성능을 평가한다
    print(f"\n[1] Cross-validation (leave-one-{FOLD_BY}-out)")
    folds, histories, all_true, all_pred = cross_validate(X, y, sessions, class_names)
    print(f"\nCV accuracy: {folds['val_acc'].mean():.3f} ± {folds['val_acc'].std():.3f} "
          f"(worst fold {folds['val_acc'].min():.3f})")
    save_cv_results(folds, histories, all_true, all_pred, class_names)

    # 2) 최종 모델: 6개 회차 전부로 다시 학습해서 저장한다 (최종 테스트와 데모에 사용)
    print("\n[2] Train final model on all sessions")
    model, _ = train_one_model(X, y, len(class_names))
    torch.save(model.state_dict(), MODEL_DIR / f"{EXP_NAME}.pth")
    print(f"Saved model: checkpoints/{EXP_NAME}.pth")


if __name__ == "__main__":
    main()
