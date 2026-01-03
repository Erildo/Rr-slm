#!/usr/bin/env python3
"""
Quick test script for trained RR-SLM model on addition task.
Tests the model's ability to solve addition problems and tracks refinement efficiency.
"""

import torch
from models.rrslm import RRSLM
from configs.vocab import VOCAB_SIZE, CHAR_TO_ID

ID_TO_CHAR = {v: k for k, v in CHAR_TO_ID.items()}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_addition(model, test_cases):
    """
    Test model on addition problems.
    
    Args:
        model: trained RRSLM model
        test_cases: list of (prompt, expected_answer) tuples
    
    Returns:
        results: list of test results
    """
    model.eval()
    results = []
    
    print(f"\n{'='*70}")
    print(f"Testing Addition Problems")
    print(f"{'='*70}\n")
    
    correct = 0
    total = 0
    total_steps = 0
    
    with torch.no_grad():
        for prompt, expected in test_cases:
            # Convert prompt to token ids
            try:
                tokens = torch.tensor(
                    [[CHAR_TO_ID[c] for c in prompt]],
                    dtype=torch.long,
                    device=DEVICE,
                )
            except KeyError as e:
                print(f"✗ {prompt}???")
                print(f"  Error: Unknown character {e}")
                continue
            
            # Generate output - greedy decoding
            all_steps = 0
            max_answer_digits = 3  # Max digits in answer (for addition up to 999+999)
            generated_answer = ""
            
            for gen_step in range(max_answer_digits + 1):  # +1 for potential padding
                # Get prediction for next token using current context
                with torch.no_grad():
                    next_logits, num_steps = model.generate_next_token(tokens)
                    all_steps += num_steps
                
                # Greedy: pick token with highest probability
                next_token = torch.argmax(next_logits[0, :]).item()
                
                # Stop if padding (token 0)
                if next_token == 0:
                    break
                
                # Convert to character
                char = ID_TO_CHAR.get(next_token, "?")
                generated_answer += char
                
                # Append to sequence for next prediction
                tokens = torch.cat(
                    [tokens, torch.tensor([[next_token]], device=DEVICE)], 
                    dim=1
                )
                
                # Stop after max answer digits (model will output padding if trained correctly)
                if len(generated_answer) >= max_answer_digits:
                    break


                # Safety: stop after reasonable number of answer digits
                if len(generated_answer) > len(expected) + 3:
                    break
            
            # Extract answer (everything after '=')
            if "=" in prompt:
                # The model generates tokens after the '=', so generated_answer IS the answer
                answer = generated_answer
            else:
                answer = "ERROR"
            
            # Check if correct - handle leading zeros
            answer_stripped = answer.lstrip('0') or '0'  # Handle "00" -> "0"
            expected_stripped = expected.lstrip('0') or '0'
            
            is_correct = answer_stripped == expected_stripped
            if is_correct:
                correct += 1
            total += 1
            total_steps += all_steps
            
            # Print result
            status = "✓" if is_correct else "✗"
            print(f"{status} {prompt}{answer}")
            print(f"  Expected: {expected}")
            print(f"  Got:      {answer}")
            if not is_correct:
                print(f"  Stripped: {answer_stripped} vs {expected_stripped}")
            print(f"  Avg steps/token: {all_steps / max(1, len(answer)):.1f}")
            print()
            
            results.append({
                "prompt": prompt,
                "expected": expected,
                "got": answer,
                "correct": is_correct,
                "steps": all_steps,
            })
    
    # Summary
    accuracy = 100 * correct / total if total > 0 else 0
    avg_steps = total_steps / total if total > 0 else 0
    
    print(f"{'='*70}")
    print(f"Results Summary")
    print(f"{'='*70}")
    print(f"Accuracy:           {correct}/{total} ({accuracy:.1f}%)")
    print(f"Avg Total Steps:    {avg_steps:.1f} (across all test cases)")
    print(f"Model Capacity:     {model.R} refinement iterations per forward pass")
    print(f"{'='*70}\n")
    
    return results


def main():
    print(f"Device: {DEVICE}")
    print(f"Loading model from checkpoints/addition_model.pt...")
    
    # Load model
    model = RRSLM(
        vocab_size=VOCAB_SIZE,
        d_model=256,
        d_latent=256,
        R=5,
    ).to(DEVICE)
    
    try:
        state = torch.load("checkpoints/addition_model.pt", map_location=DEVICE)
        model.load_state_dict(state)
        print(f"✓ Model loaded successfully")
        print(f"  Note: Make sure this checkpoint was trained with the FIXED forward pass!")
        print(f"  If you see garbage output, delete the checkpoint and retrain:")
        print(f"  rm checkpoints/addition_model.pt")
        print(f"  python -m training.train_addition\n")
    except FileNotFoundError:
        print(f"✗ Error: Model not found at checkpoints/addition_model.pt")
        print(f"  Run training first: python -m training.train_addition")
        return
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}\n")
    
    # Simple test cases - just basics
    test_cases = [
        ("0+0=", "0"),
        ("0+1=", "1"),
        ("1+0=", "1"),
        ("1+1=", "2"),
        ("1+2=", "3"),
        ("2+3=", "5"),
    ]
    
    print(f"VOCAB_SIZE: {VOCAB_SIZE}")
    print(f"CHAR_TO_ID: {CHAR_TO_ID}\n")
    
    # Run tests
    results = test_addition(model, test_cases)
    
    # Return summary
    correct = sum(1 for r in results if r["correct"])
    total = len(results)
    
    if total == 0:
        print("No tests run")
        return
    
    accuracy = 100 * correct / total
    print(f"\nFinal Score: {correct}/{total} correct ({accuracy:.0f}%)\n")
    
    if correct == total:
        print("✓ All tests passed!")
    elif correct >= total * 0.8:
        print("✓ Good performance (80%+ accuracy)")
    elif correct >= total * 0.5:
        print("◐ Moderate performance (50-80% accuracy)")
    else:
        print("✗ Low performance (<50% accuracy) - model needs more training")
        print("\nDEBUG INFO:")
        print(f"  - Training only saw 4 samples from 'digits≤2, carries≤0'")
        print(f"  - Earlier curriculum stages had 0 samples")
        print(f"  - Suggest: Generate more data or adjust curriculum")


if __name__ == "__main__":
    main()

