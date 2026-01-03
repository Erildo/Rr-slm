#!/usr/bin/env python3
"""
Debug: Check what context is being used at each generation step
"""

import torch
from models.rrslm import RRSLM
from configs.vocab import VOCAB_SIZE, CHAR_TO_ID

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def debug_generation():
    """Debug what context the model sees at each generation step."""
    
    model = RRSLM(
        vocab_size=VOCAB_SIZE,
        d_model=256,
        d_latent=256,
        R=5,
    ).to(DEVICE)
    
    # Load trained model
    try:
        model.load_state_dict(torch.load("checkpoints/addition_model.pt", map_location=DEVICE))
        print("✓ Model loaded\n")
    except:
        print("✗ Model not found\n")
        return
    
    model.eval()
    
    ID_TO_CHAR = {v: k for k, v in CHAR_TO_ID.items()}
    
    # Test: "0+0=" 
    prompt = "0+0="
    print(f"Testing prompt: '{prompt}'")
    print("="*70)
    
    tokens = torch.tensor([[CHAR_TO_ID[c] for c in prompt]], device=DEVICE)
    
    with torch.no_grad():
        for step in range(4):  # Generate 4 more tokens
            B, T = tokens.shape
            print(f"\nStep {step}: T={T}")
            print(f"  Tokens so far: {[ID_TO_CHAR[t.item()] for t in tokens[0]]}")
            
            # Get embeddings to understand what's happening
            emb = model.token_embed(tokens)  # (B, T, d_model)
            
            # Show position embeddings
            pos = model.pos_embed(torch.arange(T, device=DEVICE))
            
            print(f"  Token embeddings norm: {emb.norm(dim=-1).mean().item():.4f}")
            print(f"  Position embeddings norm: {pos.norm(dim=-1).mean().item():.4f}")
            
            # Pool context
            emb_with_pos = emb + pos.unsqueeze(0)
            context = emb_with_pos.mean(dim=1)
            print(f"  Pooled context norm: {context.norm().item():.4f}")
            
            # Generate next token
            next_logits, num_steps = model.generate_next_token(tokens)
            
            next_token = torch.argmax(next_logits[0, :]).item()
            next_char = ID_TO_CHAR.get(next_token, '?')
            
            print(f"  Next token: {next_char} (id={next_token})")
            print(f"  Top 3 logits: {torch.topk(next_logits[0], 3)}")
            
            # Append token
            tokens = torch.cat([tokens, torch.tensor([[next_token]], device=DEVICE)], dim=1)
    
    print("\n" + "="*70)
    final_output = ''.join([ID_TO_CHAR[t.item()] for t in tokens[0]])
    print(f"Final output: '{final_output}'")

if __name__ == "__main__":
    debug_generation()
