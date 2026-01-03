import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import os

from models.rrslm import RRSLM
from configs.vocab import VOCAB_SIZE
from data.addition_dataset import AdditionDataset
from data.collate import collate_batch


class FilteredDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def filter_samples(dataset, max_digits, max_carries):
    filtered = [
        s for s in dataset.samples
        if s["digits"] <= max_digits and s["carries"] <= max_carries
    ]
    print(f"  Filtered: {len(filtered)} samples (digits≤{max_digits}, carries≤{max_carries})")
    return filtered


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset = AdditionDataset("data/addition.txt")

    # Create model with latent refinement architecture
    model = RRSLM(
        vocab_size=VOCAB_SIZE,
        d_model=256,        # Embedding dimension (compact)
        d_latent=256,       # Latent refinement dimension
        R=5                 # Number of refinement iterations
    ).to(device)

    # Count parameters
    total_params, trainable_params = count_parameters(model)
    print(f"\n{'='*50}")
    print(f"Model Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    print(f"  Target: ≤800M (achievable with proper scaling)")
    print(f"{'='*50}\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    # Loss functions
    token_loss_fn = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    carry_loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    os.makedirs("checkpoints", exist_ok=True)

    # Curriculum learning: progressively harder tasks
    curriculum = [
        {"digits": 1, "carries": 0, "epochs": 3},
        {"digits": 2, "carries": 0, "epochs": 3},
        {"digits": 2, "carries": 1, "epochs": 4},
        {"digits": 3, "carries": 2, "epochs": 5},
    ]

    best_loss = float("inf")

    for stage, cfg in enumerate(curriculum):
        print(f"\n{'='*50}")
        print(f"Curriculum Stage {stage}: digits≤{cfg['digits']}, carries≤{cfg['carries']}")
        print(f"{'='*50}")

        stage_samples = filter_samples(
            dataset,
            max_digits=cfg["digits"],
            max_carries=cfg["carries"]
        )

        if len(stage_samples) == 0:
            print(f"  WARNING: No samples found for stage {stage}, skipping")
            continue

        loader = DataLoader(
            FilteredDataset(stage_samples),
            batch_size=32,
            shuffle=True,
            collate_fn=collate_batch,
        )

        for epoch in range(cfg["epochs"]):
            model.train()
            total_loss = 0.0
            total_refinement_steps = 0
            num_batches = 0

            for x, y, loss_mask, carry_tgt in loader:
                x = x.to(device)
                y = y.to(device)
                loss_mask = loss_mask.to(device)
                carry_tgt = carry_tgt.to(device)

                # Forward pass with iterative latent refinement
                logits, num_steps = model(x)

                # Token prediction loss
                token_loss = token_loss_fn(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1)
                ).view_as(y)

                # Apply loss mask: only compute loss where mask > 0
                token_loss = (token_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1)

                # Carry prediction loss (using final refined latent)
                carry_logits = model.get_carry_prediction(x)  # (B, T)
                carry_mask = carry_tgt != -100

                carry_loss = carry_loss_fn(
                    carry_logits[carry_mask],
                    carry_tgt[carry_mask].float()
                ).mean()

                # Combined loss
                loss = token_loss + 0.3 * carry_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                total_refinement_steps += num_steps  # num_steps is already scalar
                num_batches += 1

            avg_loss = total_loss / num_batches
            avg_steps = total_refinement_steps / num_batches
            print(f"Stage {stage} | Epoch {epoch+1}/{cfg['epochs']} | Loss: {avg_loss:.4f} | Refinement Steps: {avg_steps:.2f}")

            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(model.state_dict(), "checkpoints/addition_model.pt")
                print(f"  ✓ Saved best model (loss: {best_loss:.4f})")

    print(f"\n{'='*50}")
    print(f"Training complete!")
    print(f"  Final best loss: {best_loss:.4f}")
    print(f"  Model saved to: checkpoints/addition_model.pt")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
