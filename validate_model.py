#!/usr/bin/env python3
"""Minimal test to verify model structure is valid."""

import torch

print("Testing imports...")
from models.rrslm import RRSLM
from configs.vocab import VOCAB_SIZE, CHAR_TO_ID
print("✓ Imports successful")

print(f"\nVocab:")
print(f"  VOCAB_SIZE: {VOCAB_SIZE}")
print(f"  CHAR_TO_ID: {CHAR_TO_ID}")

print(f"\nCreating model...")
model = RRSLM(
    vocab_size=VOCAB_SIZE,
    d_model=256,
    d_latent=256,
    R=5
)
print(f"✓ Model created")

print(f"\nTesting forward shapes...")
x = torch.tensor([[1, 3, 1, 13]], dtype=torch.long)  # "1+1="
print(f"  Input shape: {x.shape}")

with torch.no_grad():
    logits, num_steps = model(x)
print(f"  Output logits shape: {logits.shape}")
print(f"  Expected: (1, 4, {VOCAB_SIZE})")
assert logits.shape == (1, 4, VOCAB_SIZE), f"Shape mismatch!"
print(f"✓ Forward pass shape correct")

print(f"\nTesting generate_next_token...")
with torch.no_grad():
    next_logits, num_steps = model.generate_next_token(x)
print(f"  Next token logits shape: {next_logits.shape}")
print(f"  Expected: (1, {VOCAB_SIZE})")
assert next_logits.shape == (1, VOCAB_SIZE), f"Shape mismatch!"
print(f"✓ Generation method works")

print(f"\nTesting generation loop...")
with torch.no_grad():
    input_tokens = x.clone()
    for step in range(3):
        next_logits, _ = model.generate_next_token(input_tokens)
        next_token = torch.argmax(next_logits[0, :]).item()
        if next_token == 0:
            print(f"  Step {step}: Padding (stop)")
            break
        print(f"  Step {step}: token={next_token}")
        input_tokens = torch.cat([input_tokens, torch.tensor([[next_token]])], dim=1)

print(f"\n✅ All basic tests passed!")
print(f"\nNext step: python retrain_fresh.py")
