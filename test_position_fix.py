#!/usr/bin/env python3
"""
Quick test to verify that position embeddings now affect generation properly.

Key test: Does the model output DIFFERENT logits for different sequence lengths?
If yes, then position information is properly encoded.
"""

import torch
from models.rrslm import RRSLM
from configs.vocab import VOCAB_SIZE, CHAR_TO_ID

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def test_position_sensitivity():
    """
    Test that different sequence lengths produce different predictions.
    
    If position embeddings work correctly:
    - "0+0=" should predict different next token than
    - "0+0=0" 
    
    Because the context being encoded is different (T=4 vs T=5).
    """
    print("="*70)
    print("Testing Position Sensitivity of Generation")
    print("="*70)
    
    model = RRSLM(
        vocab_size=VOCAB_SIZE,
        d_model=256,
        d_latent=256,
        R=5,
    ).to(DEVICE)
    
    model.eval()
    
    with torch.no_grad():
        # Test case 1: "0+0=" (4 tokens)
        tokens_4 = torch.tensor([[CHAR_TO_ID[c] for c in "0+0="]], device=DEVICE)
        logits_4, steps_4 = model.generate_next_token(tokens_4)
        probs_4 = torch.softmax(logits_4[0], dim=0)
        top_token_4 = torch.argmax(logits_4[0]).item()
        
        # Test case 2: "0+0=0" (5 tokens)
        tokens_5 = torch.tensor([[CHAR_TO_ID[c] for c in "0+0=0"]], device=DEVICE)
        logits_5, steps_5 = model.generate_next_token(tokens_5)
        probs_5 = torch.softmax(logits_5[0], dim=0)
        top_token_5 = torch.argmax(logits_5[0]).item()
        
        # Test case 3: "0+0=00" (6 tokens)
        tokens_6 = torch.tensor([[CHAR_TO_ID[c] for c in "0+0=00"]], device=DEVICE)
        logits_6, steps_6 = model.generate_next_token(tokens_6)
        probs_6 = torch.softmax(logits_6[0], dim=0)
        top_token_6 = torch.argmax(logits_6[0]).item()
    
    ID_TO_CHAR = {v: k for k, v in CHAR_TO_ID.items()}
    
    print(f"\nInput: '0+0='  (T=4)")
    print(f"  Top token: {ID_TO_CHAR.get(top_token_4, '?')} (id={top_token_4})")
    print(f"  Top 3 probs: {sorted(zip(probs_4.cpu().numpy(), range(VOCAB_SIZE)), reverse=True)[:3]}")
    
    print(f"\nInput: '0+0=0' (T=5)")
    print(f"  Top token: {ID_TO_CHAR.get(top_token_5, '?')} (id={top_token_5})")
    print(f"  Top 3 probs: {sorted(zip(probs_5.cpu().numpy(), range(VOCAB_SIZE)), reverse=True)[:3]}")
    
    print(f"\nInput: '0+0=00'(T=6)")
    print(f"  Top token: {ID_TO_CHAR.get(top_token_6, '?')} (id={top_token_6})")
    print(f"  Top 3 probs: {sorted(zip(probs_6.cpu().numpy(), range(VOCAB_SIZE)), reverse=True)[:3]}")
    
    # Check if predictions are different
    if top_token_4 != top_token_5 or top_token_5 != top_token_6:
        print("\n✓ GOOD: Different sequence lengths produce different predictions!")
        print("  This means position information IS affecting the latent.")
    else:
        print("\n✗ PROBLEM: Same token predicted for all sequence lengths!")
        print("  Position embeddings may still not be working.")
    
    # Check KL divergence between distributions
    try:
        from scipy.stats import entropy as scipy_entropy
        kl_45 = scipy_entropy(probs_4.cpu().numpy(), probs_5.cpu().numpy())
        kl_56 = scipy_entropy(probs_5.cpu().numpy(), probs_6.cpu().numpy())
        
        print(f"\nKL divergence between distributions:")
        print(f"  T=4 vs T=5: {kl_45:.4f}")
        print(f"  T=5 vs T=6: {kl_56:.4f}")
        
        if kl_45 > 0.1 or kl_56 > 0.1:
            print("  → Distributions are notably different (good sign)")
        else:
            print("  → Distributions are very similar (position info weak)")
    except ImportError:
        print("\nNote: Install scipy for KL divergence analysis (pip install scipy)")
        # Compute simple L2 distance instead
        l2_45 = torch.norm(probs_4 - probs_5).item()
        l2_56 = torch.norm(probs_5 - probs_6).item()
        print(f"\nL2 distance between distributions (proxy):")
        print(f"  T=4 vs T=5: {l2_45:.4f}")
        print(f"  T=5 vs T=6: {l2_56:.4f}")

if __name__ == "__main__":
    test_position_sensitivity()
