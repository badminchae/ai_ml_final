# scripts/download_and_extract.py

import os
import sys
import glob
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose


def make_pose_model():
    # [수정] 영상마다 새 모델을 만든다.
    # 원래 코드는 모델 하나를 모든 영상에 같이 써서,
    # 앞 영상의 마지막 자세(추적 정보)가 다음 영상 첫 프레임에 섞일 수 있었다.
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

def download_youtube(url):
    from pytubefix import YouTube   # 유튜브를 쓸 때만 필요
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"Downloaded -> {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 -> ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0
    missed = 0  # 사람을 못 찾은 프레임 수
    pose_model = make_pose_model()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # [수정] 4K 영상은 1920 폭으로 줄인다 (다른 영상과 같은 조건, 속도 향상)
        if frame.shape[1] > 1920:
            scale = 1920 / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })
        else:
            missed += 1

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()
    pose_model.close()
    print(f"  {name}: 전체 {frame_idx}프레임, 사람 못 찾음 {missed}프레임")

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"Saved 3D keypoints -> {out_path}")

def get_class_name(file_name):
    # 파일 이름 앞부분이 클래스 이름 (예: crunch_train_01.mov -> crunch)
    return file_name.split("_")[0]


def main():
    # [수정] 유튜브 대신, 직접 찍은 로컬 영상(.mov)에서 키포인트를 뽑는다.
    #   학습 영상: raw_videos/train_data/<클래스>_train/*.mov -> raw_keypoints/<클래스>/
    #   테스트 영상: raw_videos/test_data/*.mov              -> test_keypoints/<클래스>/
    #   랜덤 영상: raw_videos/test_data/random_data/*.mov    -> test_keypoints/random/
    jobs = []

    for path in glob.glob(f"{RAW_VIDEO_DIR}/train_data/*/*.mov"):
        name = os.path.splitext(os.path.basename(path))[0]
        jobs.append((path, f"{RAW_KEYPOINT_DIR}/{get_class_name(name)}", name))

    for path in glob.glob(f"{RAW_VIDEO_DIR}/test_data/*.mov"):
        name = os.path.splitext(os.path.basename(path))[0]
        jobs.append((path, f"{RAW_TEST_DIR}/{get_class_name(name)}", name))

    for path in glob.glob(f"{RAW_VIDEO_DIR}/test_data/random_data/*.mov"):
        name = os.path.splitext(os.path.basename(path))[0]
        jobs.append((path, f"{RAW_TEST_DIR}/random", name))

    print(f"영상 {len(jobs)}개 처리 시작")
    for video_path, out_dir, name in sorted(jobs):
        os.makedirs(out_dir, exist_ok=True)
        extract_3d_keypoints(video_path, out_dir, name)

    # 유튜브 영상을 쓰고 싶으면 아래처럼 사용 (원래 코드)
    # video_path, name = download_youtube(url)
    # extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)


if __name__ == "__main__":
    main()
