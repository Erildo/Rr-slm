# Critical Fix: Training Forward Pass - Message 11.2

## The Problem

Training produced garbage results:
- "0+0=00000" (should be "0")
- "0+1=9999" (should be "1")
- Exit Code 1 (training crashed)

## Root Cause

Previous autoregressive refactor broke training efficiency:
- Looped T times per forward pass ❌ O(T) complexity
- Caused training to fail or produce wrong shapes
- Checkpoint from broken training still has wrong weights

## The Fix

### 1. **Reverted Forward Pass** (models/rrslm.py)
```python
# Efficient for training (O(1) encoding)
latent = encode(all_tokens)  # Once
logits = decode(latent)      # Once
logits_expanded = logits.expand(B, T, vocab_size)  # Shape for loss
```

**Why:** Loss mask selects answer positions anyway, no need per-position encoding during training.

### 2. **Added Generation Method** (models/rrslm.py)
```python
def generate_next_token(self, x):
    """For inference: use last position's logits"""
    logits, num_steps = self.forward(x)
    return logits[:, -1, :], num_steps  # Next token prediction
```

**Why:** Clear separation between training and generation.

### 3. **Fixed Test Loop** (test_model.py)
```python
# Now uses explicit generation method
next_logits, num_steps = model.generate_next_token(tokens)
next_token = torch.argmax(next_logits[0, :]).item()
```

**Why:** Simpler, clearer generation logic.

## What You Need to Do

### Step 1: Delete Old Checkpoint (Trained with Broken Code)
```bash
rm checkpoints/addition_model.pt
```

### Step 2: Retrain with Fixed Code
```bash
python retrain_fresh.py
# Or manually:
python -m training.train_addition
```

**Expected output:**
```
Curriculum Stage 0: digits≤1, carries≤0
  Filtered: 4 samples
Stage 0 | Epoch 1/3 | Loss: 2.15 | Refinement Steps: 4.87
Stage 0 | Epoch 2/3 | Loss: 0.89 | Refinement Steps: 4.23
Stage 0 | Epoch 3/3 | Loss: 0.34 | Refinement Steps: 3.45
...
✓ Best model saved
```

### Step 3: Test Accuracy
```bash
python test_model.py
```

**Expected output:**
```
✓ 0+0=0
✓ 1+1=2
✓ 2+3=5
...
Accuracy: 6/6 (100%)
```

## Why the Old Results Were Bad

1. **Checkpoint was from broken training** - Model weights are garbage
2. **Old forward pass looped T times** - Shape mismatches during loss computation
3. **Model never learned properly** - Wrong architecture for training efficiency

## Architecture Now (Fixed)

```
Training Loop:
  Input: [1, +, 1, =]
  ↓ encode(full_sequence)
  latent = [0.2, 0.5, ...]
  ↓ decode
  logits_base = [0.1, 0.8, 0.05, ...] (for next token)
  ↓ expand to all positions
  logits[all_positions] = same logits
  ↓ loss_mask selects position 3 (after =)
  loss = CrossEntropy(logits[3], token_2)

Generation Loop:
  Input: [1, +, 1, =]
  ↓ model.generate_next_token()
  ↓ uses logits[:, -1, :] (last position)
  next_token = argmax(logits)
  Append: [1, +, 1, =, next_token]
  Repeat
```

## Key Files Modified

1. **models/rrslm.py**
   - `forward()` - Efficient encoding for training
   - `generate_next_token()` - New method for inference
   - `get_carry_prediction()` - Efficient implementation

2. **test_model.py**
   - Uses `model.generate_next_token()`
   - Clearer generation loop
   - Notes about checkpoint freshness

3. **retrain_fresh.py** (NEW)
   - Removes old checkpoint
   - Trains fresh model
   - Simple script to run

## Validation

Code passes syntax checks:
- ✅ models/rrslm.py - No errors
- ✅ test_model.py - No errors
- ✅ debug_model.py - New debug script

## Success Criteria

After retraining, expect:
- ✅ Loss decreases per epoch
- ✅ Accuracy 80%+ on 1-digit problems
- ✅ Correct answers: "0+0=0", "1+1=2", etc.
- ✅ No repeated tokens or garbage

## Next Command

```bash
python retrain_fresh.py
```

This will:
1. Delete old broken checkpoint ✓
2. Train fresh model ✓
3. Save checkpoint ✓
4. Show you to run: python test_model.py

---

**Summary:** Training was broken due to inefficient autoregressive loop. Fixed with O(1) encoding + explicit generation method. Need to delete old checkpoint and retrain from scratch.
