#!/usr/bin/env python3
"""
Debug generate_next_token step-by-step
"""

import torch
from models.rrslm import RRSLM
from configs.vocab import VOCAB_SIZE, CHAR_TO_ID

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def debug_gen():
    model = RRSLM(vocab_size=VOCAB_SIZE, d_model=256, d_latent=256, R=5).to(DEVICE)
    try:
        model.load_state_dict(torch.load("checkpoints/addition_model.pt", map_location=DEVICE))
    except:
        print("Model not found"); return
    
    model.eval()
    ID_TO_CHAR = {v: k for k, v in CHAR_TO_ID.items()}
    
    # Test "0+1=" which should generate "1"
    prompt = "0+1="
    tokens = torch.tensor([[CHAR_TO_ID[c] for c in prompt]], device=DEVICE)
    
    print(f"Input: {prompt}")
    print(f"Tokens: {tokens[0].tolist()}")
    print("="*70)
    
    with torch.no_grad():
        B, T = tokens.shape
        print(f"\nStep 0: T={T}")
        print(f"Tokens shape: {tokens.shape}")
        
        # Manually replicate generate_next_token()
        emb = model.token_embed(tokens)  # (B, T, d_model)
        print(f"Embeddings shape: {emb.shape}")
        
        pos = model.pos_embed(torch.arange(T, device=DEVICE))
        print(f"Position embeddings shape: {pos.shape}")
        
        emb_with_pos = emb + pos.unsqueeze(0)
        print(f"Emb with pos shape: {emb_with_pos.shape}")
        
        context = emb_with_pos.mean(dim=1)
        print(f"Context (mean pool) shape: {context.shape}")
        print(f"Context norm: {context.norm().item():.4f}")
        
        latent = model.encoder(context)
        print(f"Latent shape: {latent.shape}")
        print(f"Latent norm: {latent.norm().item():.4f}")
        
        latent_refined, num_steps = model.reasoning_engine(latent)
        print(f"Refined latent norm: {latent_refined.norm().item():.4f}")
        
        logits_base = model.decoder(latent_refined)
        print(f"Base logits shape: {logits_base.shape}")
        
        # Position modulation
        pos_mod_vec = torch.einsum('d,bd->b',
                                   model.pos_embed.weight[T, :],
                                   latent_refined)
        print(f"Position mod vec: {pos_mod_vec.item():.4f}")
        
        next_logits = logits_base + pos_mod_vec.unsqueeze(-1) * 1.0
        
        # What does it predict?
        top_k = torch.topk(next_logits[0], 3)
        print(f"\nTop predictions:")
        for val, idx in zip(top_k.values, top_k.indices):
            char = ID_TO_CHAR.get(idx.item(), f"token{idx}")
            print(f"  {char}: {val.item():.4f}")
        
        # Now add one token and do it again
        next_token = torch.argmax(next_logits[0]).item()
        next_char = ID_TO_CHAR[next_token]
        print(f"\nGenerated token: {next_char}")
        tokens = torch.cat([tokens, torch.tensor([[next_token]], device=DEVICE)], dim=1)
        print(f"\nStep 1: T={tokens.shape[1]}")
        print(f"Tokens: {[ID_TO_CHAR[t.item()] for t in tokens[0]]}")
        
        # Rerun forward pass at new T
        logits_all, _ = model.forward(tokens)
        print(f"Forward() logits shape: {logits_all.shape}")
        print(f"Logits at position {tokens.shape[1]-1}:")
        logits_at_T = logits_all[0, -1, :]
        top_k = torch.topk(logits_at_T, 3)
        for val, idx in zip(top_k.values, top_k.indices):
            char = ID_TO_CHAR.get(idx.item(), f"token{idx}")
            print(f"  {char}: {val.item():.4f}")

if __name__ == "__main__":
    debug_gen()
