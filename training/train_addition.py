import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import os

from models.rrslm import RRSLM
from configs.vocab import VOCAB_SIZE, CHAR_TO_ID


# -------------------------
# Dataset (Causal LM)
# -------------------------

class AdditionDataset(Dataset):
    def __init__(self, path):
        self.samples = []

        with open(path, "r") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    encoded = torch.tensor(
                        [CHAR_TO_ID[c] for c in line],
                        dtype=torch.long
                    )
                    self.samples.append(encoded)
                except KeyError as e:
                    print(f"Line {line_num}: Invalid character {e}")

        print(f"Loaded {len(self.samples)} samples")

        # Safety check
        max_id = max(sample.max().item() for sample in self.samples)
        print(f"Max token id: {max_id}")
        assert max_id < VOCAB_SIZE, "Token id exceeds vocab size"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# -------------------------
# Collate (causal shift)
# -------------------------

def collate_batch(batch):
    batch = pad_sequence(batch, batch_first=True, padding_value=0)

    inputs = batch[:, :-1].contiguous()
    targets = batch[:, 1:].contiguous()

    # Padding → ignore index
    targets = targets.masked_fill(targets == 0, -100)

    return inputs, targets


# -------------------------
# Training
# -------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = AdditionDataset("data/addition.txt")

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        collate_fn=collate_batch,
    )

    print(f"Creating model with vocab_size={VOCAB_SIZE}")

    model = RRSLM(
        vocab_size=VOCAB_SIZE,
        d_model=64,
        d_latent=64,
        R=5
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    os.makedirs("checkpoints", exist_ok=True)

    epochs = 20
    best_loss = float("inf")

    eq_id = CHAR_TO_ID["="]

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_tokens = 0

        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)

            # -------------------------
            # Answer-only loss masking
            # -------------------------

            loss_mask = torch.zeros_like(y, dtype=torch.bool)

            for i in range(x.size(0)):
                eq_pos = (x[i] == eq_id).nonzero(as_tuple=True)
                if len(eq_pos[0]) == 0:
                    continue
                start = eq_pos[0][0].item()
                loss_mask[i, start:] = True

            loss_mask &= (y != -100)

            loss_flat = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                reduction="none"
            )

            loss = (loss_flat * loss_mask.view(-1)).sum()
            denom = loss_mask.sum().clamp(min=1)
            loss = loss / denom

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * denom.item()
            total_tokens += denom.item()

        avg_loss = total_loss / total_tokens
        print(f"Epoch {epoch+1}/{epochs} | loss {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), "checkpoints/addition_model.pt")
            print(f"  → Saved best model (loss: {best_loss:.4f})")

    print(f"Training complete. Best loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()
