
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEEDS = [42, 43, 44, 45, 46]  # 실험 K: 시드만 다른 모델 5개 학습 (예측 때 확률 평균)

# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        # 실험 I: 프레임마다 Linear → 프레임끼리 self-attention → 프레임 평균으로 분류
        self.embed = nn.Linear(99, 16)
        self.attention = nn.MultiheadAttention(16, num_heads=1, batch_first=True)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):
        # 실험 I: x는 (batch, 30, 99). self-attention은 Query = Key = Value
        h = self.embed(x)
        h, _ = self.attention(h, h, h)
        return self.fc(h.mean(dim=1))


def main(seed):  # 실험 K: 학습 시드를 인자로 받음
    torch.manual_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    model = ActionMLP(num_classes=4).to(device)  # 클래스 수를 4로 수정 (보행 방식 4가지)

    # 실험 E: 구간 수가 적은 클래스일수록 loss 가중치를 크게 (클래스 불균형 보정)
    counts = np.bincount(y_train)
    weights = torch.tensor(len(y_train) / (len(counts) * counts), dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                MODEL_DIR / f"best_mlp_{seed}.pth"  # 실험 K: 학습 시드별로 저장
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    for seed in SEEDS:  # 실험 K: 학습 시드마다 학습
        main(seed)
