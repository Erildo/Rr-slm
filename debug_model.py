#!/usr/bin/env python3
"""
Debug script to validate model forward pass and generation.
"""

import torch
from models.rrslm import RRSLM
from configs.vocab import VOCAB_SIZE, CHAR_TO_ID

def test_forward_shape():
    """Test that forward pass returns correct shapes."""
    print("Testing forward pass shapes...")
    
    model = RRSLM(vocab_size=VOCAB_SIZE, d_model=256, d_latent=256, R=5)
    model.eval()
    
    # Input: "1+1=" (4 tokens)
    x = torch.tensor([[CHAR_TO_ID[c] for c in "1+1="]], dtype=torch.long)
    print(f"Input shape: {x.shape}")  # (1, 4)
    
    with torch.no_grad():
        logits, num_steps = model(x)
    
    print(f"Logits shape: {logits.shape}")  # Should be (1, 4, vocab_size)
    print(f"Expected: (1, 4, {VOCAB_SIZE})")
    
    assert logits.shape == (1, 4, VOCAB_SIZE), f"Wrong shape: {logits.shape}"
    print("✓ Forward pass shape correct\n")
    
    return model, x


def test_generation(model):
    """Test generation method."""
    print("Testing generation method...")
    
    x = torch.tensor([[CHAR_TO_ID[c] for c in "1+1="]], dtype=torch.long)
    
    with torch.no_grad():
        next_logits, num_steps = model.generate_next_token(x)
    
    print(f"Next logits shape: {next_logits.shape}")  # Should be (1, vocab_size)
    assert next_logits.shape == (1, VOCAB_SIZE), f"Wrong shape: {next_logits.shape}"
    
    # Get top token
    token = torch.argmax(next_logits[0, :]).item()
    char = chr(ord('0') + token - 1) if 1 <= token <= 10 else "?"
    print(f"Next token: {token}, char: {char}")
    print("✓ Generation method works\n")


def test_simple_generation():
    """Test a simple generation loop."""
    print("Testing simple generation loop...")
    
    model = RRSLM(vocab_size=VOCAB_SIZE, d_model=256, d_latent=256, R=5)
    model.eval()
    
    prompt = "0+0="
    x = torch.tensor([[CHAR_TO_ID[c] for c in prompt]], dtype=torch.long)
    
    print(f"Prompt: {prompt}")
    generated = ""
    
    max_new = 3
    with torch.no_grad():
        for step in range(max_new):
            next_logits, _ = model.generate_next_token(x)
            next_token = torch.argmax(next_logits[0, :]).item()
            
            if next_token == 0:
                print(f"  Step {step}: Got padding (stop)")
                break
            
            char = chr(ord('0') + next_token - 1) if 1 <= next_token <= 10 else "?"
            print(f"  Step {step}: token={next_token}, char='{char}'")
            generated += char
            
            x = torch.cat([x, torch.tensor([[next_token]])], dim=1)
    
    print(f"Generated: '{generated}'")
    print("✓ Generation loop works\n")


if __name__ == "__main__":
    print("="*60)
    print("RR-SLM Debug Tests")
    print("="*60 + "\n")
    
    try:
        model, _ = test_forward_shape()
        test_generation(model)
        test_simple_generation()
        
        print("="*60)
        print("✓ All debug tests passed!")
        print("="*60)
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
