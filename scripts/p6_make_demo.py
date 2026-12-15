# p6_make_demo.py
# [새로 작성] 데모 영상(MP4)을 만든다.
#   1) 처음 3초: 검은 배경에 흰 글씨 제목
#   2) 원본 영상 위에 예측 라벨 / 확신도 / 횟수 / 정답, 아래에 정답·예측 시간 막대
# 입력: 원본 영상 + p5_2(또는 p4)가 만든 results/predict_<영상>_frames.csv + data/test_truth.csv
# 주의: 원본 영상과 데모 영상은 GitHub에 올리지 않는다. 결과는 프로젝트 폴더 밖(../../demo)에 저장한다.
#
# 실행 예:  python p6_make_demo.py random_test_01
#           python p6_make_demo.py random_test_01 --preview   (사람 영상 대신 검은 화면에 그려서 몇 장만 저장)

from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from continuous import FPS

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / "data" / "raw_videos" / "test_data"
OUT_DIR = ROOT.parent / "demo"          # final_project 밖 → GitHub 폴더에 섞이지 않게

TITLE_SEC = 3
TITLE_LINES = ["데모 영상", "(크런치, 레그레이즈, 바이시클)"]
KOREAN = {"crunch": "크런치", "legraise": "레그레이즈", "bicycle": "바이시클", "none": "동작 없음"}
COLOR = {"crunch": (230, 120, 40), "legraise": (60, 160, 230), "bicycle": (80, 190, 90),
         "none": (150, 150, 150), "unlabeled": (70, 70, 70)}     # RGB

FONT = "C:/Windows/Fonts/malgun.ttf"
FONT_BOLD = "C:/Windows/Fonts/malgunbd.ttf"


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def title_frame(w, h):
    img = Image.new("RGB", (w, h), (0, 0, 0))
    d = ImageDraw.Draw(img)
    sizes = [110, 64]
    y = h // 2 - 110
    for text, size in zip(TITLE_LINES, sizes):
        f = font(size, bold=(size == 110))
        tw = d.textlength(text, font=f)
        d.text(((w - tw) / 2, y), text, font=f, fill=(255, 255, 255))
        y += size + 50
    return np.array(img)


def truth_per_frame(truth, n):
    """프레임마다 정답 운동 이름 (정답 구간 밖은 'unlabeled')과 그 운동의 정답 횟수"""
    label = np.array(["unlabeled"] * n, dtype=object)
    reps = np.zeros(n, dtype=int)
    for _, row in truth.iterrows():
        s, e = int(row["start_sec"] * FPS), min(int(row["end_sec"] * FPS), n)
        label[s:e] = row["exercise"]
        reps[s:e] = row["reps"]
    return label, reps


def bar_image(labels, width, height):
    """라벨 배열 -> 색 막대 이미지 (한 번만 만들어 두고 매 프레임 붙인다)"""
    cols = (np.arange(width) * len(labels) / width).astype(int)
    row = np.array([COLOR[labels[c]] for c in cols], dtype=np.uint8)
    return np.repeat(row[None, :, :], height, axis=0)


def draw_overlay(img, i, frames, truth_label, truth_reps, bars, rep_frames):
    """img: RGB 배열 (H, W, 3). i번째 프레임의 예측 정보를 그린다."""
    h, w = img.shape[:2]
    row = frames.iloc[min(i, len(frames) - 1)]
    pred = row["label"]

    # 아래 막대 영역 (반투명 검정 배경)
    x0, x1 = 160, w - 40
    img[h - 170:h, :] = (img[h - 170:h, :] * 0.35).astype(np.uint8)
    img[h - 120:h - 90, x0:x1] = bars["truth"]
    img[h - 75:h - 45, x0:x1] = bars["pred"]
    # 왼쪽 위 정보 상자 배경
    img[30:300, 30:720] = (img[30:300, 30:720] * 0.35).astype(np.uint8)

    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)

    # 횟수가 올라간 순간: 예측 막대 위에 흰 눈금
    for f in rep_frames:
        x = x0 + int(f / len(frames) * (x1 - x0))
        d.line([(x, h - 82), (x, h - 45)], fill=(255, 255, 255), width=3)
    # 현재 위치
    x = x0 + int(min(i, len(frames) - 1) / len(frames) * (x1 - x0))
    d.line([(x, h - 130), (x, h - 35)], fill=(255, 255, 255), width=4)

    d.text((40, h - 125), "정답", font=font(30, True), fill=(255, 255, 255))
    d.text((40, h - 80), "예측", font=font(30, True), fill=(255, 255, 255))
    d.text((x0, h - 165), f"{i / FPS:5.1f} / {len(frames) / FPS:.1f} s", font=font(28), fill=(255, 255, 255))
    # 색 범례
    lx = w - 1060
    for name in ["crunch", "legraise", "bicycle", "none", "unlabeled"]:
        text = KOREAN.get(name, "운동 구간 밖")
        d.rectangle([lx, h - 158, lx + 26, h - 132], fill=COLOR[name])
        d.text((lx + 34, h - 165), text, font=font(28), fill=(255, 255, 255))
        lx += 34 + int(d.textlength(text, font=font(28))) + 40

    # 왼쪽 위: 예측 / 확신도 / 횟수 / 정답
    d.text((55, 40), f"예측: {KOREAN[pred]}", font=font(64, True), fill=COLOR[pred])
    d.text((55, 135), f"확신도 {row['confidence'] * 100:.0f}%", font=font(40), fill=(255, 255, 255))
    reps_text = f"횟수 {row['rep_count']}" if pred != "none" else "횟수 -"
    d.text((380, 135), reps_text, font=font(40, True), fill=(255, 255, 255))
    t = truth_label[min(i, len(truth_label) - 1)]
    truth_text = f"정답: {KOREAN[t]} {truth_reps[min(i, len(truth_reps) - 1)]}회" if t != "unlabeled" else "정답: - (운동 구간 밖)"
    d.text((55, 215), truth_text, font=font(36), fill=(210, 210, 210))
    return np.array(pil)


def main():
    video = sys.argv[1] if len(sys.argv) > 1 else "random_test_01"
    preview = "--preview" in sys.argv

    frames = pd.read_csv(ROOT / "results" / f"predict_{video}_frames.csv")
    truth = pd.read_csv(ROOT / "data" / "test_truth.csv")
    truth = truth[truth["video"] == video]
    truth_label, truth_reps = truth_per_frame(truth, len(frames))
    rep_frames = np.where(np.diff(frames["rep_count"].to_numpy()) > 0)[0] + 1

    if preview:
        w, h = 1920, 1080          # 미리보기는 영상 없이 1920x1080 화면에 그린다
    else:
        path = next(VIDEO_DIR.rglob(f"{video}.*"))
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    bar_w = (w - 40) - 160
    bars = {"truth": bar_image(truth_label, bar_w, 30), "pred": bar_image(frames["label"].to_numpy(), bar_w, 30)}
    OUT_DIR.mkdir(exist_ok=True)

    if preview:
        # 사람 영상 없이 검은 화면에 그린 미리보기 (화면 구성 확인용)
        Image.fromarray(title_frame(w, h)).save(OUT_DIR / "preview_title.png")
        for sec in [5, 11.5, 18.7, 22, 32, 45]:
            i = int(sec * FPS)
            img = draw_overlay(np.full((h, w, 3), 40, np.uint8), i, frames, truth_label, truth_reps, bars, rep_frames)
            Image.fromarray(img).save(OUT_DIR / f"preview_{sec}s.png")
        print(f"Saved previews to {OUT_DIR}")
        return

    out_path = OUT_DIR / f"demo_{video}.mp4"
    writer = imageio_ffmpeg.write_frames(str(out_path), (w, h), fps=fps, codec="libx264",
                                         pix_fmt_out="yuv420p", quality=7, macro_block_size=8)
    writer.send(None)

    title = title_frame(w, h)
    for _ in range(int(TITLE_SEC * fps)):
        writer.send(title.tobytes())

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        writer.send(draw_overlay(rgb, i, frames, truth_label, truth_reps, bars, rep_frames).tobytes())
        i += 1
    cap.release()
    writer.close()
    print(f"Video frames: {i} | prediction frames: {len(frames)} | length: {TITLE_SEC + i / fps:.1f} s")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
