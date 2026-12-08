# 테스트 폴더 전체 영상 예측 및 정확도 산출 (예측 방식은 p4와 동일)
import json

import numpy as np
import torch
import matplotlib.pyplot as plt

from p4_predict import ROOT, MODEL_PATHS, LABEL_PATH, ActionMLP, load_raw_keypoints, create_sequences
from p2_create_dataset import align_body

TEST_DIR = ROOT / "data" / "test_keypoints"
RESULT_PATH = ROOT / "results" / "confusion_matrix.png"


def main():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    models = []  # 실험 K: 저장된 모델을 모두 불러옴 (p4와 동일)
    for path in MODEL_PATHS:
        model = ActionMLP(num_classes=len(labels))
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        models.append(model)

    # table[실제 클래스][예측 클래스] = 영상 수
    table = np.zeros((len(labels), len(labels)), dtype=int)

    for name, true_id in labels.items():
        for path in sorted((TEST_DIR / name).glob("*.np[yz]")):
            # 실험 A: 몸 방향 맞추기 (p2와 동일)
            X = torch.from_numpy(create_sequences(align_body(load_raw_keypoints(path))))

            with torch.no_grad():
                # 실험 K: 모델별 확률 평균 (p4와 동일)
                probabilities = torch.stack([torch.softmax(model(X), dim=1) for model in models]).mean(dim=0)

            # 구간별 확률 평균으로 영상 단위 예측 결정 (p4와 동일)
            predicted_id = probabilities.mean(dim=0).argmax().item()
            table[true_id, predicted_id] += 1

            if predicted_id != true_id:
                print(f"Wrong: {path.name} -> {list(labels)[predicted_id]}")

    print("\nRows: true class, Columns: predicted class")
    print(list(labels))
    print(table)
    accuracy = f"Test accuracy: {np.trace(table)}/{table.sum()} = {np.trace(table) / table.sum():.3f}"
    print(f"\n{accuracy}")

    # 클래스별 Precision(열 기준), Recall(행 기준), F1 산출
    precision = table.diagonal() / np.maximum(table.sum(axis=0), 1)
    recall = table.diagonal() / table.sum(axis=1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    for name, p, r, f in zip(labels, precision, recall, f1):
        print(f"{name}: Precision {p:.2f}, Recall {r:.2f}, F1 {f:.2f}")

    # Confusion Matrix와 정확도를 이미지로 저장 (행: 실제 클래스, 열: 예측 클래스)
    RESULT_PATH.parent.mkdir(exist_ok=True)
    plt.imshow(table, cmap="Blues", vmax=table.max() * 2)
    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, table[i, j], ha="center", va="center")
    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.title(accuracy)
    plt.savefig(RESULT_PATH, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
