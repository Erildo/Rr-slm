import torch
import torch.nn as nn
import torch.nn.functional as F


class IterativeReasoningModule(nn.Module):
    """
    Iterative Latent Refinement Module
    
    Instead of stacking layers, reuse a single reasoning module R times
    to iteratively improve a latent state before committing to a prediction.
    
    This implements the core idea from "Less is More: Recursive Reasoning 
    with Tiny Networks" - achieving 7B-class quality with ~800M parameters
    by reusing computation instead of stacking parameters.
    """
    
    def __init__(self, d_latent, d_ff=2048, num_heads=8, dropout=0.1):
        super().__init__()
        self.d_latent = d_latent
        
        # Self-refinement attention (cross-attend to own latent state)
        self.attention = nn.MultiheadAttention(
            embed_dim=d_latent,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Feedforward refinement network
        self.ff = nn.Sequential(
            nn.Linear(d_latent, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_latent)
        )
        
        # Layer normalization for stable refinement
        self.ln1 = nn.LayerNorm(d_latent)
        self.ln2 = nn.LayerNorm(d_latent)
        
        # Refinement gate: helps decide what to keep vs update
        self.refinement_gate = nn.Sequential(
            nn.Linear(d_latent, d_latent // 4),
            nn.GELU(),
            nn.Linear(d_latent // 4, d_latent),
            nn.Sigmoid()
        )
    
    def forward(self, latent):
        """
        Single refinement step.
        
        Args:
            latent: (B, d_latent) latent state to refine
        
        Returns:
            refined_latent: (B, d_latent) improved latent state
        """
        # Add sequence dimension for attention (self-attention needs (B, T, D))
        latent_seq = latent.unsqueeze(1)  # (B, 1, d_latent)
        
        # Self-attention refinement
        attn_out, _ = self.attention(latent_seq, latent_seq, latent_seq)
        latent_seq = self.ln1(latent_seq + attn_out)
        
        # Feedforward refinement
        ff_out = self.ff(latent_seq)
        latent_seq = self.ln2(latent_seq + ff_out)
        
        # Remove sequence dimension
        latent = latent_seq.squeeze(1)  # (B, d_latent)
        
        # Apply gating: selectively update based on importance
        gate = self.refinement_gate(latent)
        latent = latent * gate + latent * (1 - gate)  # Gated residual
        
        return latent


class IterativeRefinementEngine(nn.Module):
    """
    Wrapper that applies IterativeReasoningModule R times with convergence detection.
    """
    
    def __init__(self, d_latent, R=5, convergence_threshold=1e-3, num_heads=8):
        super().__init__()
        self.reasoning_module = IterativeReasoningModule(
            d_latent=d_latent,
            num_heads=num_heads
        )
        self.R = R
        self.convergence_threshold = convergence_threshold
    
    def forward(self, latent, return_trajectory=False):
        """
        Iteratively refine latent state.
        
        Args:
            latent: (B, d_latent) initial latent state
            return_trajectory: if True, return all intermediate states
        
        Returns:
            refined_latent: (B, d_latent) final refined latent
            num_steps: number of steps taken (for early stopping)
            trajectory: (optional) list of all intermediate states
        """
        trajectory = [latent.detach().clone()] if return_trajectory else None
        num_steps = 0
        
        for step in range(self.R):
            latent_prev = latent.detach().clone()
            latent = self.reasoning_module(latent)
            num_steps = step + 1
            
            if return_trajectory:
                trajectory.append(latent.detach().clone())
            
            # Check convergence: if latent state isn't changing much, stop early
            convergence_metric = torch.norm(latent - latent_prev, dim=-1).mean()
            
            if convergence_metric < self.convergence_threshold:
                break
        
        if return_trajectory:
            return latent, num_steps, trajectory
        return latent, num_steps
