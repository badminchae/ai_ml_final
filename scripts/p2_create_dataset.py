
from pathlib import Path
import json
import pandas as pd
import numpy as np

from config import NORMALIZE_YAW

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)


# ---------------------------------------------------------------
# [추가] 좌우반전 (데이터 증강) - 실제 적용은 p3에서 학습 데이터에만 한다
# ---------------------------------------------------------------
# MediaPipe 관절 번호 중 왼쪽/오른쪽 짝 (예: 11=왼쪽 어깨, 12=오른쪽 어깨)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
            (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26),
            (27, 28), (29, 30), (31, 32)]


def flip_motion(motion):
    """
    거울에 비친 것처럼 좌우를 뒤집는다. motion 모양: (..., 33, 3)
    1) x 좌표의 부호를 바꾼다  -> 머리 방향이 반대쪽이 된다
    2) 왼쪽/오른쪽 관절 번호를 맞바꾼다 -> 거울상에서는 왼팔이 오른팔처럼 보이기 때문
    """
    flipped = motion.copy()
    flipped[..., 0] *= -1
    for left, right in LR_PAIRS:
        flipped[..., [left, right], :] = flipped[..., [right, left], :]
    return flipped


# ---------------------------------------------------------------
# [추가] 몸통 방향 정규화
# ---------------------------------------------------------------
def normalize_yaw(motion):
    """
    위에서 내려다봤을 때 몸통(골반->어깨)이 항상 +x 방향을 향하도록
    세로축(y축)을 기준으로 영상 전체를 회전시킨다.
    - 높이(y)는 건드리지 않으므로 '몸을 들어 올리는 동작' 정보는 그대로 남는다.
    - 회전 각도는 영상 전체의 평균 몸통 방향으로 한 번만 정한다 (프레임마다 돌리면 흔들림).
    """
    shoulder = motion[:, [11, 12]].mean(axis=1)   # (T, 3) 양 어깨 중간
    hip = motion[:, [23, 24]].mean(axis=1)        # (T, 3) 양 골반 중간
    torso = (shoulder - hip).mean(axis=0)         # 영상 전체 평균 몸통 방향

    angle = np.arctan2(torso[2], torso[0])        # x-z 평면에서의 각도
    c, s = np.cos(angle), np.sin(angle)

    x, z = motion[:, :, 0], motion[:, :, 2]
    rotated = motion.copy()
    rotated[:, :, 0] = c * x + s * z
    rotated[:, :, 2] = -s * x + c * z
    return rotated


def preprocess_motion(motion):
    """모든 영상(학습/검증/테스트)에 똑같이 적용하는 전처리"""
    motion = motion.astype(np.float32)
    if NORMALIZE_YAW:
        motion = normalize_yaw(motion)
    return motion


def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def get_session(path):
    """
    [추가] 파일 이름 끝 번호 = 촬영 회차 (예: crunch_train_05.npz -> 5)
    같은 회차의 영상은 같은 날, 같은 장소, 같은 옷으로 찍었다.
    """
    return int(path.stem.split("_")[-1])


def build_dataset():
    # [수정] 학습/검증을 여기서 나누지 않는다.
    # 모든 창(window)에 '촬영 회차' 번호를 붙여 저장하고,
    # 교차 검증(p3)에서 회차 하나씩 돌아가며 검증으로 쓴다.
    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X, y, sessions = [], [], []

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        paths = sorted(list(class_dir.glob("*.npz")) +
                       list(class_dir.glob("*.npy")))

        print(f"\nClass: {class_dir.name} ({len(paths)} videos)")

        for path in paths:
            motion = load_raw_keypoints(path)
            motion = preprocess_motion(motion)

            # TODO (Optional):
            # 1. Design custom input features from motion data
            #    (e.g., joint angles, distances, or velocities).
            #
            # 2. Generate labels directly from motion data
            #    instead of using folder names.

            sequences = create_sequences(motion)

            if not sequences:
                print(f"  Skipped (too short): {path.name}")
                continue

            X.extend(sequences)
            y.extend([label] * len(sequences))
            sessions.extend([get_session(path)] * len(sequences))
            print(f"  {path.name}: {len(sequences)} windows")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    sessions = np.asarray(sessions, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_all.npy", X)
    np.save(OUTPUT_DIR / "y_all.npy", y)
    np.save(OUTPUT_DIR / "session_all.npy", sessions)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_all:", X.shape, "(windows, frames, 33 joints x 3)")
    print("Sessions:", sorted(set(sessions.tolist())))
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()
