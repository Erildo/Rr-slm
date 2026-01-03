"""
Evaluation script for RR-SLM model on addition task.

Measures:
- Token accuracy
- Convergence speed (refinement steps used)
- Latent state improvement across iterations
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os

from models.rrslm import RRSLM
from models.recursive_engine import RecursiveEngine
from configs.vocab import VOCAB_SIZE, CHAR_TO_ID

ID_TO_CHAR = {v: k for k, v in CHAR_TO_ID.items()}
EQ_ID = CHAR_TO_ID["="]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def generate(model, prompt, max_new_tokens=6):
    """Generate tokens from a prompt using the model."""
    model.eval()

    tokens = torch.tensor(
        [[CHAR_TO_ID[c] for c in prompt]],
        dtype=torch.long,
        device=DEVICE,
    )

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, num_steps = model(tokens)
            next_token = torch.argmax(logits[:, -1], dim=-1, keepdim=True)
            tokens = torch.cat([tokens, next_token], dim=1)

    return "".join(ID_TO_CHAR[t.item()] for t in tokens[0])


def analyze_refinement(model, prompt, max_new_tokens=6):
    """
    Analyze refinement process for a prompt.
    
    Args:
        model: RRSLM model
        prompt: input string (e.g., "1+2=")
        max_new_tokens: max tokens to generate
    
    Returns:
        result: string output
        refinement_steps: number of refinement iterations used
    """
    model.eval()

    tokens = torch.tensor(
        [[CHAR_TO_ID[c] for c in prompt]],
        dtype=torch.long,
        device=DEVICE,
    )

    total_refinement_steps = 0
    
    with torch.no_grad():
        for step in range(max_new_tokens):
            logits, num_steps = model(tokens)
            next_token = torch.argmax(logits[:, -1], dim=-1, keepdim=True)
            tokens = torch.cat([tokens, next_token], dim=1)
            total_refinement_steps += num_steps  # num_steps is already scalar int
            
            if next_token.item() == 0:  # EOS
                break

    result = "".join(ID_TO_CHAR[t.item()] for t in tokens[0])
    avg_steps = total_refinement_steps / max_new_tokens
    
    return result, avg_steps


def main():
    print(f"VOCAB_SIZE: {VOCAB_SIZE}")
    print(f"CHAR_TO_ID: {CHAR_TO_ID}")

    model = RRSLM(
        vocab_size=VOCAB_SIZE,
        d_model=256,
        d_latent=256,
        R=5,
    ).to(DEVICE)

    model.load_state_dict(
        torch.load("checkpoints/addition_model.pt", map_location=DEVICE)
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    tests = [
        ("123+456=", "579"),
        ("999+1=", "1000"),
        ("50+50=", "100"),
        ("12+34=", "46"),
        ("7+8=", "15"),
    ]
    
    print(f"\n{'='*60}")
    print(f"Generation Results with Refinement Analysis")
    print(f"{'='*60}\n")
    
    for prompt, expected in tests:
        result, avg_steps = analyze_refinement(model, prompt)
        match = "✓" if expected in result else "✗"
        print(f"{match} Input: {prompt}")
        print(f"  Expected: {expected}")
        print(f"  Got:      {result}")
        print(f"  Avg refinement steps: {avg_steps:.2f} / {model.R}")
        print()


if __name__ == "__main__":
    main()
