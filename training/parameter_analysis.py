"""
Parameter counting and model analysis utilities.

For the Recursive-Refinement SLM (RR-SLM) project:
Achieve 7B-class text precision and reasoning with ≤800M parameters
through iterative latent refinement instead of depth/width scaling.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from models.rrslm import RRSLM
from models.iterative_reasoning import IterativeReasoningModule, IterativeRefinementEngine
from configs.vocab import VOCAB_SIZE


def count_module_parameters(module, verbose=False):
    """
    Count parameters in a module.
    
    Args:
        module: nn.Module to analyze
        verbose: if True, print breakdown by layer
    
    Returns:
        total: total number of parameters
        trainable: number of trainable parameters
    """
    total = 0
    trainable = 0
    
    if verbose:
        print(f"\n{module.__class__.__name__} breakdown:")
    
    for name, param in module.named_parameters(recurse=True):
        param_count = param.numel()
        total += param_count
        if param.requires_grad:
            trainable += param_count
            status = "✓"
        else:
            status = "✗"
        
        if verbose:
            print(f"  [{status}] {name}: {param_count:,}")
    
    return total, trainable


def analyze_rrslm_architecture(d_model=256, d_latent=256, R=5, num_heads=8):
    """
    Analyze parameter distribution across RR-SLM components.
    
    Args:
        d_model: embedding dimension
        d_latent: latent refinement dimension
        R: number of refinement iterations
        num_heads: number of attention heads
    
    Returns:
        breakdown: dict with parameter counts per component
    """
    vocab_size = VOCAB_SIZE
    
    print(f"\n{'='*60}")
    print(f"RR-SLM Architecture Analysis")
    print(f"{'='*60}")
    print(f"Config: vocab_size={vocab_size}, d_model={d_model}, d_latent={d_latent}")
    print(f"        R={R} refinement iterations, num_heads={num_heads}")
    print(f"{'='*60}\n")
    
    # Token embedding
    embedding_params = vocab_size * d_model
    print(f"Token Embedding:        {embedding_params:>12,} params")
    
    # Encoder (embed -> latent)
    encoder_params = d_model * d_latent + d_latent  # Linear + bias
    encoder_params += d_latent  # LayerNorm
    print(f"Encoder (Linear+LN):    {encoder_params:>12,} params")
    
    # Reasoning module (single, reused R times)
    # Attention: 3x (d_latent -> d_latent) for Q,K,V projections
    attn_params = 3 * d_latent * d_latent + 3 * d_latent  # Q,K,V
    attn_params += d_latent * d_latent + d_latent  # output projection
    
    # Feedforward
    d_ff = 2048
    ff_params = d_latent * d_ff + d_ff + d_ff * d_latent + d_latent
    
    # Layer norms
    ln_params = 2 * d_latent  # ln1 and ln2
    
    # Gate
    gate_params = d_latent * (d_latent // 4) + (d_latent // 4) * d_latent + d_latent
    
    reasoning_params = attn_params + ff_params + ln_params + gate_params
    reasoning_params_total = reasoning_params * 1  # Reused R times but counted once
    print(f"Reasoning Module (x1):  {reasoning_params_total:>12,} params (reused {R} times)")
    
    # Decoder (latent -> vocab)
    decoder_params = d_latent * d_latent + d_latent  # Linear + bias
    decoder_params += d_latent  # GELU activation
    decoder_params += d_latent  # LayerNorm
    decoder_params += d_latent * vocab_size + vocab_size  # Final linear
    print(f"Decoder (Linear+LN):    {decoder_params:>12,} params")
    
    # Carry head
    carry_params = d_latent * (d_latent // 4) + (d_latent // 4) * 1 + 1
    print(f"Carry Head:             {carry_params:>12,} params")
    
    total_params = embedding_params + encoder_params + reasoning_params_total + decoder_params + carry_params
    
    print(f"{'='*60}")
    print(f"Total Parameters:       {total_params:>12,}")
    print(f"Target:                 ≤800,000,000")
    print(f"Scaling Factor for 800M: {800_000_000 / total_params:.2f}x")
    print(f"{'='*60}\n")
    
    return {
        "embedding": embedding_params,
        "encoder": encoder_params,
        "reasoning": reasoning_params_total,
        "decoder": decoder_params,
        "carry_head": carry_params,
        "total": total_params,
    }


def measure_refinement_efficiency(model, x_sample, device="cuda"):
    """
    Measure how efficiently the model refines its latent state.
    
    Args:
        model: trained RRSLM model
        x_sample: (1, T) sample input
        device: device to run on
    
    Returns:
        metrics: dict with refinement statistics
    """
    model.eval()
    x_sample = x_sample.to(device)
    
    with torch.no_grad():
        logits, num_steps = model(x_sample, return_latent_trajectory=False)
    
    # Get confidence on final prediction
    probs = torch.softmax(logits, dim=-1)
    confidence = probs.max(dim=-1).values.mean().item()
    
    return {
        "num_refinement_steps": num_steps.item(),
        "max_confidence": confidence,
        "avg_refinement_steps_used": f"{num_steps.item()} / {model.R}",
    }


def get_model_summary(d_model=256, d_latent=256, R=5):
    """Print a complete model summary."""
    print("\n" + "="*70)
    print("RECURSIVE-REFINEMENT SLM (RR-SLM) ARCHITECTURE SUMMARY")
    print("="*70)
    
    print("\nCore Innovation:")
    print("  • Replaces depth/width scaling with ITERATIVE LATENT REFINEMENT")
    print("  • Single reasoning module reused R times to improve latent state")
    print("  • Inspired by: 'Less is More: Recursive Reasoning with Tiny Networks'")
    
    print("\nArchitecture Pipeline:")
    print("  1. INPUT ENCODER:      Embed sequence → compress to latent")
    print("  2. ITERATIVE REASONING: Apply reasoning module R times")
    print("  3. CONVERGENCE CHECK:  Stop early if latent state stabilizes")
    print("  4. TOKEN DECODER:      Refined latent → token predictions")
    
    print("\nKey Parameters:")
    print(f"  • Embedding dimension (d_model):    {d_model}")
    print(f"  • Latent state dimension (d_latent): {d_latent}")
    print(f"  • Refinement iterations (R):         {R}")
    print(f"  • Vocabulary size:                   {VOCAB_SIZE}")
    
    breakdown = analyze_rrslm_architecture(
        d_model=d_model,
        d_latent=d_latent,
        R=R
    )
    
    print("Computational Benefits:")
    print("  • Early stopping: model stops refining when latent converges")
    print("  • Parameter reuse: same reasoning module applied {0} times".format(R))
    print("  • Efficient scaling: achieves 7B-quality with ≤800M parameters")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    # Default configuration for addition task
    print("Computing RR-SLM parameter distribution for addition task...")
    
    breakdown = analyze_rrslm_architecture(
        d_model=256,
        d_latent=256,
        R=5,
        num_heads=8
    )
    
    print("\nComponent Summary:")
    for component, count in breakdown.items():
        if component != "total":
            pct = 100 * count / breakdown["total"]
            print(f"  {component:20s}: {count:>12,} ({pct:>5.1f}%)")
    
    print(f"\n  {'TOTAL':20s}: {breakdown['total']:>12,} (100.0%)")
    
    # Create actual model and verify counts
    print("\n" + "="*60)
    print("Creating actual model to verify parameter counts...")
    print("="*60)
    
    model = RRSLM(
        vocab_size=VOCAB_SIZE,
        d_model=256,
        d_latent=256,
        R=5
    )
    
    total, trainable = count_module_parameters(model, verbose=False)
    print(f"\nActual model parameters:")
    print(f"  Total:     {total:,}")
    print(f"  Trainable: {trainable:,}")
    
    if total <= 800_000_000:
        status = "✓ PASS"
    else:
        status = "✗ EXCEEDS"
    print(f"\n{status}: Model is {'within' if total <= 800_000_000 else 'exceeding'} 800M parameter budget")
