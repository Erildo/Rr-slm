#!/usr/bin/env python3
"""
Debug: Check actual logits at each position
"""

import torch
from models.rrslm import RRSLM
from configs.vocab import VOCAB_SIZE, CHAR_TO_ID

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def debug_logits():
    """Check logits at each position."""
    
    model = RRSLM(
        vocab_size=VOCAB_SIZE,
        d_model=256,
        d_latent=256,
        R=5,
    ).to(DEVICE)
    
    try:
        model.load_state_dict(torch.load("checkpoints/addition_model.pt", map_location=DEVICE))
    except:
        print("Model not found")
        return
    
    model.eval()
    
    # Test case where we know answer should be "0"
    prompt = "0+0="
    tokens = torch.tensor([[CHAR_TO_ID[c] for c in prompt]], device=DEVICE)
    
    print(f"Input: {prompt}")
    print("="*70)
    
    with torch.no_grad():
        logits, num_steps = model.forward(tokens)  # (B, T, vocab_size)
        
        B, T, V = logits.shape
        
        print(f"\nLogits for position 3 (after '='):")
        pos_3_logits = logits[0, 3, :]
        print(f"Shape: {pos_3_logits.shape}")
        print(f"Min: {pos_3_logits.min():.4f}, Max: {pos_3_logits.max():.4f}")
        print(f"Top 5:")
        for i, (val, idx) in enumerate(zip(*torch.topk(pos_3_logits, 5))):
            char = {1: '0', 2: '1', 3: '2', 12: '=', 11: '+', 0: 'PAD'}.get(idx.item(), f"token{idx}")
            print(f"  {i+1}. {char} (token {idx.item()}): {val.item():.4f}")

if __name__ == "__main__":
    debug_logits()
