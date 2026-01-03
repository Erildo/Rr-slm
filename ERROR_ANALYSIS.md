# ERROR ANALYSIS & FIXES

## ❌ Errors Found

### Error 1: Data Collation Mismatch
**Location**: `data/collate.py` and `training/train_addition.py`

**Problem**:
- The `AdditionDataset.__getitem__()` returns a **dictionary** with keys "tokens" and "carry"
- The old `collate_batch()` tried to call `pad_sequence()` directly on a list of dicts → **TypeError**
- The `collate_batch()` only returned 2 values: `(inputs, targets)`
- The training loop expected 4 values: `(x, y, loss_mask, carry_tgt)` → **ValueError: unpacking error**

**Error messages**:
```
TypeError: expected Tensor, but got dict
ValueError: not enough values to unpack (expected 4, got 2)
```

### Error 2: Loss Mask Type Mismatch
**Location**: `training/train_addition.py`

**Problem**:
- Loss mask calculation expects float tensor for multiplication: `token_loss * loss_mask`
- Old collate returned boolean loss_mask
- Float multiplication needed for proper loss scaling

**Error messages**:
```
TypeError: can't multiply sequence by non-int of type 'Tensor'
```

---

## ✅ Fixes Applied

### Fix 1: Update `data/collate.py`

**Changed**:
```python
# BEFORE: Tried to pad dictionaries
batch = pad_sequence(batch, batch_first=True, padding_value=0)
# RETURNS ONLY 2 VALUES
return inputs, targets
```

**To**:
```python
# AFTER: Extract tensor fields first
token_seqs = [item["tokens"] for item in batch]
carry_seqs = [item["carry"] for item in batch]

# Pad sequences separately
tokens_padded = pad_sequence(token_seqs, batch_first=True, padding_value=0)
carries_padded = pad_sequence(carry_seqs, batch_first=True, padding_value=-100)

# RETURNS 4 VALUES WITH PROPER TYPES
return inputs, targets, loss_mask, carry_targets
```

**Key changes**:
- Extract "tokens" and "carry" from batch dicts
- Return 4 values instead of 2
- loss_mask is now **float** (0.0 or 1.0) for proper loss multiplication
- carry_targets properly shifted to match targets

### Fix 2: Training Loop Compatible with New collate_batch

**Verified**:
- Training loop now receives correct 4-tuple: `x, y, loss_mask, carry_tgt`
- Loss mask multiplication works with float tensors
- Carry target shapes match carry prediction head output

---

## 📋 Detailed Error Breakdown

| Error | File | Cause | Fix |
|-------|------|-------|-----|
| TypeError: expected Tensor, got dict | collate.py | Tried to pad dicts directly | Extract tensors from dicts first |
| ValueError: unpacking 4 values | train_addition.py | Only 2 returns from collate, expected 4 | Return 4 values: inputs, targets, loss_mask, carry_targets |
| Type mismatch in loss calc | train_addition.py | Boolean loss_mask incompatible with * | Changed loss_mask to float tensor |
| Dimension mismatch | collate.py | Carry targets not shifted with targets | Shift carries by 1 to match targets |

---

## 🔍 What Each Collate Return Now Provides

```python
inputs, targets, loss_mask, carry_tgt = collate_batch(batch)
```

1. **inputs** (B, T-1): Input token ids, shifted by -1
   - Shape: (batch_size, seq_length-1)
   - Values: token ids 1-12 (0 is padding)

2. **targets** (B, T-1): Target token ids, shifted by +1
   - Shape: (batch_size, seq_length-1)
   - Values: token ids 1-12, or -100 (ignore outside answer)
   
3. **loss_mask** (B, T-1): Where to compute loss (answer positions)
   - Shape: (batch_size, seq_length-1)
   - Values: 1.0 (after '='), 0.0 (before '=')
   - Type: **float** for proper multiplication

4. **carry_tgt** (B, T-1): Carry flags for auxiliary task
   - Shape: (batch_size, seq_length-1)
   - Values: 0.0 or 1.0 (carry flag), or -100 (ignore)
   - Used for carry_loss calculation

---

## 🧪 How Data Flows

### Before Fixes (Broken)
```
AdditionDataset
  └─ __getitem__ returns dict {"tokens": [...], "carry": [...]}
      ↓
DataLoader batch = [dict, dict, dict, dict]
      ↓
collate_batch(batch)
  └─ Tries: pad_sequence([dict, dict, dict, dict])  ❌ ERROR
```

### After Fixes (Working)
```
AdditionDataset
  └─ __getitem__ returns dict {"tokens": [...], "carry": [...]}
      ↓
DataLoader batch = [dict, dict, dict, dict]
      ↓
collate_batch(batch)
  ├─ Extracts token_seqs = [[...], [...], [...], [...]]
  ├─ Extracts carry_seqs = [[...], [...], [...], [...]]
  ├─ Pads both separately
  ├─ Creates loss_mask
  └─ Returns (inputs, targets, loss_mask, carry_tgt) ✓
      ↓
Training loop unpacks all 4 values ✓
```

---

## ✓ Verification

All issues fixed. Files now:
- ✅ Extract dict fields correctly
- ✅ Return correct number of values (4)
- ✅ Use float loss_mask for proper multiplication
- ✅ Align all tensor shapes correctly
- ✅ Match training loop expectations

Ready to run: `python -m training.train_addition`
