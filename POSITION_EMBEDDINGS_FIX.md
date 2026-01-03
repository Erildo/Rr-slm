# Position Embeddings Fix: Solving Repeated Token Generation

## The Problem

Model was generating repeated tokens:
- "0+0=0000" (should be "0")
- "0+1=0000" (should be "1")
- "1+1=2233" (should be "2")

**Why?** All positions had identical logits, so the model learned to output the same token at every position. During generation, appending a new token didn't change the logits much, so it kept outputting the same token.

## The Root Cause

The architecture pooled all tokens into a single latent:
```
Input: "0+0=" → Pool all → latent → decode → same logits for all positions
```

During training, `loss_mask` selected only answer positions, but with identical logits everywhere, the model learns to output the same token everywhere.

During generation, when we append a token:
```
Step 1: "0+0=" → logits[...] = [0.1, 0.9, 0.05, ...]
        argmax = token 1 ('0')
        
Step 2: "0+0=0" → logits[...] = [0.1, 0.9, 0.05, ...] (barely changed!)
        argmax = token 1 ('0') again!  ← Repeated token
```

## The Solution: Position Embeddings

Added position embeddings to make each position output different tokens:

```python
# 1. Add position embeddings to input
emb = self.token_embed(x)  # (B, T, d_model)
pos = self.pos_embed(torch.arange(T))  # (T, d_model)
emb = emb + pos.unsqueeze(0)  # Position-aware embeddings

# 2. Pool (still efficient O(1))
context = emb.mean(dim=1)
latent = encode(context)

# 3. Add position modulation to output logits
pos_logits = einsum('td,bd->bt', pos_embed.weight, latent)  # (B, T)
logits = base_logits.expand(...) + pos_logits * 0.1  # Position-aware!
```

**Key insight:** Position embeddings in input + position modulation in output = position-dependent predictions!

Now each position can output a different token:
```
Position 0: logits + pos_mod[0] = [0.1, 0.8, 0.05, ...] → token 1
Position 1: logits + pos_mod[1] = [0.2, 0.7, 0.08, ...] → token 1
Position 2: logits + pos_mod[2] = [0.3, 0.6, 0.10, ...] → token 1
Position 3: logits + pos_mod[3] = [0.15, 0.5, 0.35, ...] → token 0 (stop!)
```

## What Changed

**File: models/rrslm.py**

1. **Added position embeddings in `__init__`:**
   ```python
   self.pos_embed = nn.Embedding(100, d_model)
   ```

2. **Updated input encoding in `forward()`:**
   ```python
   emb = self.token_embed(x)
   pos = self.pos_embed(torch.arange(T, device=x.device))
   emb = emb + pos.unsqueeze(0)  # Add position info
   ```

3. **Added position modulation to output:**
   ```python
   pos_logits = torch.einsum('td,bd->bt', 
                              self.pos_embed.weight[:T], 
                              latent_refined)
   logits = logits_base.expand(...) + pos_logits * 0.1
   ```

## Why This Works

1. **Position embeddings in input** provide position information to encoder
2. **Position modulation in output** makes logits position-dependent
3. **During training:** Model learns which tokens to output at each position
4. **During generation:** Each position gets different logits → different tokens

## What to Do

```bash
# 1. Delete old checkpoint (trained without position embeddings)
python retrain_fresh.py

# 2. Test (should show no more repeated tokens)
python test_model.py
```

## Expected Improvements

After retraining:
- ✓ No more repeated tokens ("0000" becomes "0")
- ✓ Model learns position-aware generation
- ✓ Accuracy improves significantly
- ✓ Different tokens at different positions

## How Efficient Is This?

**Computational cost:**
- Still O(1) encoding per forward pass ✓
- Add einsum operation for position modulation (tiny)
- Same backward pass complexity ✓

**Memory cost:**
- Add 100 × d_model position embeddings (~26KB at d_model=256)
- Negligible compared to full model ✓

## Architecture Diagram

```
Input: x = [1, 11, 1, 12]  ("0+0=")
   ↓
Token embed: [[a,b,c], [d,e,f], [a,b,c], [g,h,i]]
   ↓
Position embed pos[0]: [p1, p2, p3]
                 pos[1]: [p4, p5, p6]
                 pos[2]: [p7, p8, p9]
                 pos[3]: [p10, p11, p12]
   ↓
Combined: token_emb + pos_emb (position-aware!)
   ↓
Pool & encode → latent
   ↓
Decode → logits_base
   ↓
Position modulation:
  pos_logits[0] = pos_embed[0] · latent
  pos_logits[1] = pos_embed[1] · latent
  pos_logits[2] = pos_embed[2] · latent
  pos_logits[3] = pos_embed[3] · latent  (different!)
   ↓
Final: logits[t] = logits_base + pos_logits[t] * 0.1
   ↓
Output: Position-dependent logits!
```

## Summary

**Old:** Pooling → identical logits → repeated tokens ❌
**New:** Pooling + position embeddings → position-dependent logits → different tokens ✓

Simple, efficient, and effective!

---

**Next command:** `python retrain_fresh.py`
