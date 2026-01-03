# Autoregressive Generation Fix - Summary

## Problem Identified (Message 11)

The model was generating **repeated tokens** (e.g., "22222" instead of "2").

### Root Cause Analysis

The original architecture had a fundamental mismatch between **training** and **generation**:

**Original forward() logic:**
```python
# Encode entire sequence
latent = self.encode_input(x)  # Pool all tokens, encode once
latent_refined = self.reasoning_engine(latent)  # Refine once

# Generate single prediction
logits = self.decoder(latent_refined)  # (B, vocab_size)

# Expand to all positions
logits_expanded = logits.unsqueeze(1).expand(B, T, vocab_size)
```

**Why this caused repeated tokens:**
1. Same latent representation for entire sequence
2. Same logits for all positions
3. During training with `loss_mask`, only answer positions get loss, but all positions have identical predictions
4. Model learns: "When you see '=', output the high-probability answer token everywhere"
5. During generation, argmax over same logits for each position → same token repeated

## Solution Implemented

**New autoregressive forward() logic:**
```python
all_logits = []
for t in range(T):
    # Context: tokens from 0 to t+1
    context_tokens = x[:, :t+1]
    
    # Encode context (position-specific)
    emb = self.token_embed(context_tokens)
    context_pooled = emb.mean(dim=1)
    latent = self.encoder(context_pooled)  # Different latent per position
    
    # Refine context-specific latent
    latent_refined = self.reasoning_engine(latent)
    
    # Predict next token based on this position's context
    logit = self.decoder(latent_refined)  # Position-specific prediction
    all_logits.append(logit)

logits = torch.stack(all_logits, dim=1)  # (B, T, vocab_size)
```

**Why this fixes the problem:**
1. Each position gets its own context (tokens up to that position)
2. Each position gets its own latent representation (from different context)
3. Each position gets unique logits (from position-specific refined latent)
4. Training loss applies to answer positions only (via `loss_mask`)
5. Model learns: "At each position, given your context, predict the next token"
6. During generation, argmax gives different tokens per position → no repetition

## Architecture Properties

**Computational Cost:**
- Training: O(T × latent_refinement) = O(T × R) forward passes per batch
- Generation: Same as training (must encode context for each position)

**Model Expressivity:**
- Each position has context-dependent latent representation
- Iterative refinement (R=5) operates on position-specific latent
- Decoder predicts position-aware next token

**Training Compatibility:**
- Logits shape remains (B, T, vocab_size) for training
- `loss_mask` selects positions after '=' for loss computation
- Carry prediction loss continues to work (position-level)

## Expected Improvements

After retraining with autoregressive forward:
- ✓ Different tokens per position (no more "22222")
- ✓ Higher accuracy on simple addition (80%+ on 1-digit)
- ✓ Model learns context-dependent predictions
- ✓ Refinement steps should decrease (learning efficiency)

## Files Modified

- [models/rrslm.py](models/rrslm.py) - Complete rewrite of `forward()` method (lines 85-133)
- [test_model.py](test_model.py) - Added debug output for first generation step (line 50-54)

## Next Steps

1. Retrain: `python -m training.train_addition`
   - Should see loss decrease normally
   - Refinement steps should decrease with training

2. Test: `python test_model.py`
   - Check debug output to verify different token predictions
   - Expected accuracy: 80%+ on simple 1-digit problems

3. Optional: Run evaluation
   - `python training/evaluate_addition.py`
   - Analyze refinement efficiency across curriculum stages
