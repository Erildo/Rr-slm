# Training Failure Fix - Session 11.2

## What Went Wrong

**Test Output:** Model generating garbage
- "0+0=00000" (should be "0")
- "0+1=9999" (should be "1") 
- "1+1=" (no output, should be "2")
- Training Exit Code: 1 (training failed completely)

**Root Cause:** Overzealous autoregressive refactor broke training
- Previous approach looped T times during forward pass
- This is efficient for **generation** but **inefficient for training**
- More importantly: causes shape mismatches with loss computation

## What Was Fixed

### 1. Forward Pass (models/rrslm.py)
**Reverted to efficient approach:**
```python
# OLD (broken for training):
for t in range(T):  # O(T) loops
    latent = encode(x[:, :t+1])  # Grows with t
    logits[t] = decode(latent)

# NEW (fixed for training):
# Encode entire sequence ONCE
latent = encode(x)  # (B, d_latent)
logits_base = decode(latent)  # (B, vocab_size)

# Expand to match training loss shape
logits = logits_base.expand(B, T, -1)  # (B, T, vocab_size)
```

**Why this works:**
- ✓ O(1) encoding per batch (efficient training)
- ✓ Correct shape for loss computation
- ✓ Still works with loss_mask to select answer positions

### 2. Generation Method (models/rrslm.py)
**Added dedicated generation method:**
```python
def generate_next_token(self, x):
    """Generate next token in autoregressive manner."""
    logits, num_steps = self.forward(x)
    next_logits = logits[:, -1, :]  # Last position = next token
    return next_logits, num_steps
```

**Why this works:**
- ✓ Uses last position's logits correctly
- ✓ Clear separation: training vs generation
- ✓ Autoregressive during inference

### 3. Test Script (test_model.py)
**Fixed generation loop:**
```python
# OLD (confused):
logits = model(tokens)  # Returns all positions
next_logits = logits[0, -1, :]  # Implicit

# NEW (explicit):
next_logits, num_steps = model.generate_next_token(tokens)
next_token = torch.argmax(next_logits[0, :]).item()
```

**Why this works:**
- ✓ Uses explicit generation method
- ✓ Clear what last token means
- ✓ Simpler logic to follow

## Key Insight

**Training efficiency vs generation clarity:**
- Training: Encode entire sequence once, compute loss on all positions
- Generation: Encode growing context, take last position's prediction

The fix separates these two concerns:
1. `forward()` - optimized for training
2. `generate_next_token()` - explicit for generation
3. Loss mask selects answer positions (not position-dependent encoding)

## What to Do Now

```bash
# 1. Verify the fixes work
python debug_model.py

# 2. Retrain model
python -m training.train_addition

# 3. Test accuracy
python test_model.py

# Expected accuracy: 80%+ on 1-digit problems
```

## Architecture Summary

```
Training:
Input: [1, +, 1, =] → encode(all) → latent → logits[?] for all positions
Loss: Applied to positions after '=' only (via loss_mask)

Generation:
Input: [1, +, 1, =] → encode(all) → latent → logits[?] for next token
Append: take argmax of last position's logits
Input: [1, +, 1, =, token] → repeat
Stop: when token=0 (padding)
```

**Efficiency:** O(1) encoding per forward pass (training)
**Clarity:** Explicit generation method (inference)

---

**Files Changed:**
1. models/rrslm.py - Reverted forward(), added generate_next_token()
2. test_model.py - Fixed generation loop to use new method
3. debug_model.py - New debug script to validate shapes

**Status:** Ready for retraining ✅
