#!/usr/bin/env python3
"""
Check if position embeddings have meaningful patterns.
"""

import torch
from models.rrslm import RRSLM
from configs.vocab import VOCAB_SIZE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def check_position_embeddings():
    model = RRSLM(
        vocab_size=VOCAB_SIZE,
        d_model=256,
        d_latent=256,
        R=5,
    ).to(DEVICE)
    
    try:
        model.load_state_dict(torch.load("checkpoints/addition_model.pt", map_location=DEVICE))
        print("✓ Model loaded\n")
    except:
        print("✗ Model not found\n")
        return
    
    # Get position embeddings
    pos_emb = model.pos_embed.weight  # (100, 256)
    
    print("Position Embeddings Analysis")
    print("="*70)
    print(f"Shape: {pos_emb.shape}")
    print(f"dtype: {pos_emb.dtype}")
    print(f"Norm of each position:")
    
    for i in [0, 1, 2, 3, 4, 5, 10, 20]:
        norm = pos_emb[i].norm().item()
        print(f"  Position {i}: {norm:.4f}")
    
    print("\nPosition embedding differences (L2 distance):")
    for i in range(5):
        for j in range(i+1, min(i+2, 5)):
            dist = (pos_emb[i] - pos_emb[j]).norm().item()
            print(f"  Pos {i} vs {j}: {dist:.4f}")
    
    # Check if positions are actually different
    pos0 = pos_emb[0]
    pos4 = pos_emb[4]
    dist_0_4 = (pos0 - pos4).norm().item()
    print(f"\nPos 0 vs Pos 4: {dist_0_4:.4f}")
    
    # Check similarity
    sim = torch.nn.functional.cosine_similarity(pos0.unsqueeze(0), pos4.unsqueeze(0))
    print(f"Cosine similarity: {sim.item():.4f}")

if __name__ == "__main__":
    check_position_embeddings()
