#!/usr/bin/env python3
"""Quick test of autoregressive forward pass."""

import torch
import sys

# Test autoregressive logic
def test_autoregressive_forward():
    """Test that forward pass generates different predictions per position."""
    from models.rrslm import RRSLM
    from configs.vocab import VOCAB_SIZE, CHAR_TO_ID
    
    # Create small model
    model = RRSLM(
        vocab_size=VOCAB_SIZE,
        d_model=64,
        d_latent=64,
        R=2
    )
    model.eval()
    
    # Test input: "1+1="
    prompt = "1+1="
    tokens = torch.tensor(
        [[CHAR_TO_ID[c] for c in prompt]],
        dtype=torch.long
    )
    print(f"Input: {prompt}")
    print(f"Token IDs: {tokens.tolist()}")
    print(f"Token shape: {tokens.shape}")
    
    # Forward pass
    with torch.no_grad():
        logits, num_steps = model(tokens)
    
    print(f"\nLogits shape: {logits.shape}")
    print(f"Expected: (1, 4, {VOCAB_SIZE})")  # 1 sample, 4 positions, vocab_size classes
    
    # Check if predictions differ per position
    print(f"\nPredictions per position:")
    for t in range(logits.shape[1]):
        pred_token = torch.argmax(logits[0, t, :]).item()
        pred_char = "?" if pred_token == 0 else chr(ord('0') + pred_token - 1) if pred_token <= 10 else "+"*min(1, pred_token-10) + "="*min(1, pred_token-11)
        print(f"  Position {t}: token_id={pred_token:2d} (char={pred_char})")
    
    # Check variance
    all_preds = torch.argmax(logits[0, :, :], dim=1).numpy()
    unique_preds = len(set(all_preds))
    print(f"\nUnique predictions across positions: {unique_preds}/{logits.shape[1]}")
    
    if unique_preds == 1:
        print("❌ ERROR: All positions predict same token! Autoregressive forward not working.")
        return False
    else:
        print("✓ Different predictions per position - autoregressive working!")
        return True

if __name__ == "__main__":
    success = test_autoregressive_forward()
    sys.exit(0 if success else 1)
