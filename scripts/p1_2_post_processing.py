import os
import cv2  # 과제 3: 원본 영상의 fps 확인용
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def create_refined_target(raw_seq, window=7):
    """과제 3: 바닥 높이를 앞뒤 window 프레임(평균 구간)의 평균으로 (발의 떨림이 몸 전체로 번지지 않게)"""
    seq = raw_seq.copy()
    foot_y = seq[:, 27:33, 1].min(axis=1)
    padded = np.pad(foot_y, window // 2, mode="edge")
    ground = np.convolve(padded, np.ones(window) / window, mode="valid")
    seq[:, :, 1] = np.maximum(seq[:, :, 1] - ground[:, None], 0)
    return seq

def smooth_sequence(seq, window=3):
    """과제 3: 모든 관절 좌표를 앞뒤 window 프레임(평균 구간)의 이동 평균으로 (떨림 감소)"""
    pad = window // 2
    padded = np.pad(seq, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    return np.mean([padded[i:i + len(seq)] for i in range(window)], axis=0)

LIMBS = [((23, 25), (24, 26)), ((25, 27), (26, 28)), ((27, 29), (28, 30)), ((27, 31), (28, 32)),
         ((11, 13), (12, 14)), ((13, 15), (14, 16)), ((15, 17), (16, 18)), ((15, 19), (16, 20)), ((15, 21), (16, 22))]

def fix_bone_length(seq):
    """과제 3: 팔다리의 관절 사이 길이를 영상 전체 중앙값(좌우 공통)으로 고정, 방향은 그대로"""
    out = seq.copy()
    for left, right in LIMBS:
        dirs = [seq[:, c] - seq[:, p] for p, c in (left, right)]
        length = np.median(np.linalg.norm(np.concatenate(dirs), axis=1))
        for (p, c), d in zip((left, right), dirs):
            out[:, c] = out[:, p] + d / np.linalg.norm(d, axis=1, keepdims=True) * length
    return out

def fill_hidden_joints(seq, vis, threshold=0.5):
    """과제 3: visibility가 낮은(가려진) 관절 좌표를 앞뒤 잘 보인 프레임 사이 값으로 채움 (보간)"""
    out = seq.copy()
    t = np.arange(len(seq))
    for j in range(seq.shape[1]):
        ok = vis[:, j] >= threshold
        if 2 <= ok.sum() < len(ok):
            for k in range(3):
                out[~ok, j, k] = np.interp(t[~ok], t[ok], seq[ok, j, k])
    return out

def to_30fps(seq, vis, frames, fps):
    """과제 3: 60fps 영상은 한 프레임씩 건너뛰어 30fps로 (영상마다 fps가 달라도 같은 시간 간격)"""
    keep = frames % max(1, round(fps / 30)) == 0
    return seq[keep], vis[keep]

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

        data = np.load(path, allow_pickle=True)["data"]  # 과제 3: visibility와 프레임 번호를 함께 읽어 후처리에 사용
        fps = cv2.VideoCapture(os.path.join(ROOT, "data", "raw_videos", f"{base}.mp4")).get(cv2.CAP_PROP_FPS)
        seq, vis = to_30fps(raw_seq, data[:, 5].reshape(-1, 33), data[::33, 0], fps)
        refined_seq = create_refined_target(fix_bone_length(smooth_sequence(fill_hidden_joints(seq, vis))))  # 과제 3: 적용 순서는 30fps 통일 → 가려진 관절 보간 → 이동 평균 → 관절 사이 길이 고정 → 바닥 높이 평균
        np.save(os.path.join(OUT_DIR, f"{base}_refined.npy"), refined_seq)
        export_unity_csv(refined_seq, os.path.join(OUT_DIR, f"{base}_refined.csv"))  # 유니티 비교용

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    vis = PoseViser(fps=30)  # 과제 3: 30fps로 통일한 결과를 재생
    raw = np.load(f"./data/processed/{base}_target.npy")
    print(raw.shape)
    vis.play_sequence(raw)


if __name__ == "__main__":
    main()
