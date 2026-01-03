#!/usr/bin/env python3
"""
Debug: Check what forward() produces for each position
"""

import torch
from models.rrslm import RRSLM
from configs.vocab import VOCAB_SIZE, CHAR_TO_ID

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def debug_forward_pass():
    """Check what forward() predicts at each position."""
    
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
    ID_TO_CHAR = {v: k for k, v in CHAR_TO_ID.items()}
    
    # Test: "0+0="
    prompt = "0+0="
    tokens = torch.tensor([[CHAR_TO_ID[c] for c in prompt]], device=DEVICE)
    
    print(f"Input: {prompt}")
    print("="*70)
    
    with torch.no_grad():
        # Get all position predictions
        logits, num_steps = model.forward(tokens)  # (B, T, vocab_size)
        
        B, T, V = logits.shape
        
        for pos in range(T):
            top_k = torch.topk(logits[0, pos, :], 3)
            chars = [ID_TO_CHAR.get(idx.item(), '?') for idx in top_k.indices]
            print(f"Position {pos} ('{prompt[pos]}'): predicts {chars[0]} (top 3: {chars})")

if __name__ == "__main__":
    debug_forward_pass()
