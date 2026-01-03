import torch
import torch.nn as nn
from configs.vocab import CHAR_TO_ID


class RecursiveEngine(nn.Module):
    """
    Wrapper around RRSLM for recursive reasoning and answer refinement.
    
    Manages iterative latent state refinement and convergence detection
    at the task level (e.g., answer generation in arithmetic).
    """
    
    def __init__(self, model, R=5, convergence_threshold=0.95):
        super().__init__()
        self.model = model
        self.R = R
        self.convergence_threshold = convergence_threshold

    def forward(self, x):
        """
        Single forward pass with iterative refinement.
        
        Args:
            x: (B, T) token ids
        
        Returns:
            logits: (B, vocab_size) token predictions
            num_steps: number of refinement steps used
        """
        logits, num_steps = self.model(x)
        
        # Confidence-based early stopping (optional secondary check)
        with torch.no_grad():
            probs = torch.softmax(logits, dim=-1)
            max_conf = probs.max(dim=-1).values.mean()

        return logits, num_steps, max_conf

    @torch.no_grad()
    def recursive_answer_refine(
        self,
        prompt_ids,
        max_refinement_steps=5,
        max_generation_steps=32,
        eos_id=0,
    ):
        """
        Refine answer iteratively through multiple reasoning passes.
        
        The model refines its latent reasoning state across refinement steps,
        potentially reaching different conclusions as it thinks longer.
        
        Args:
            prompt_ids: (T,) input token ids with equation but no answer
            max_refinement_steps: number of recursive refinement passes
            max_generation_steps: max tokens to generate per pass
            eos_id: end-of-sequence token id
        
        Returns:
            refined_ids: (T',) final refined answer sequence
            refinement_trajectory: list of answers from each refinement pass
        """
        device = prompt_ids.device
        refinement_trajectory = []
        prev_answer = None
        current_ids = prompt_ids.clone()
        
        for refinement_iter in range(max_refinement_steps):
            # Generate tokens for this refinement pass
            ans_start = None
            
            # Find position after '=' to start generating answer
            eq_id = CHAR_TO_ID.get("=", 11)  # fallback to 11 if not found
            eq_positions = (current_ids == eq_id).nonzero(as_tuple=True)
            
            if len(eq_positions[0]) > 0:
                ans_start = eq_positions[0][0] + 1
            else:
                # No equals sign, add it
                current_ids = torch.cat(
                    [current_ids, torch.tensor([eq_id], device=device)],
                    dim=0
                )
                ans_start = current_ids.shape[0]
            
            # Generate answer tokens
            answer_tokens = []
            for _ in range(max_generation_steps):
                logits, num_steps, confidence = self.forward(
                    current_ids.unsqueeze(0)
                )
                next_token = logits[0, -1].argmax(dim=-1)
                
                if next_token.item() == eos_id:
                    break
                
                answer_tokens.append(next_token.item())
            
            answer_ids = torch.tensor(answer_tokens, device=device)
            
            # Store this answer
            refinement_trajectory.append(answer_ids.clone())
            
            # Check convergence: if answer hasn't changed, we're done
            if prev_answer is not None and torch.equal(answer_ids, prev_answer):
                break
            
            prev_answer = answer_ids.clone()
            
            # Update for next refinement: use refined answer
            current_ids = torch.cat(
                [current_ids[:ans_start], answer_ids],
                dim=0
            )
        
        return current_ids, refinement_trajectory

    def get_refinement_metrics(self, x):
        """
        Get metrics about how the model refined its latent state.
        
        Args:
            x: (B, T) token ids
        
        Returns:
            metrics: dict with refinement statistics
        """
        logits, num_steps, confidence = self.forward(x)
        
        return {
            "num_refinement_steps": num_steps,
            "max_confidence": confidence.item(),
            "model_capacity": sum(p.numel() for p in self.model.parameters()),
        }
