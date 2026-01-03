#!/usr/bin/env python3
"""
Fixed: Position-aware context encoding through growing sequence processing
"""

import os
import subprocess
import sys

def main():
    checkpoint_file = "checkpoints/addition_model.pt"
    
    print("╔════════════════════════════════════════════════════════════╗")
    print("║  CRITICAL FIX: Position-Aware Generation                   ║")
    print("║  Proper handling of growing context at generation time     ║")
    print("╚════════════════════════════════════════════════════════════╝\n")
    
    print("ROOT CAUSE:")
    print("  Pooling architecture loses position information:")
    print("  - forward() adds position embeddings then pools")
    print("  - Position info gets mixed into single average vector")
    print("  - Model outputs same token at all positions")
    print("")
    
    print("SOLUTION:")
    print("  1. generate_next_token() uses GROWING context:")
    print("     - T=4: encode '0+0=' → predict token 4")
    print("     - T=5: encode '0+0=0' → predict token 5")
    print("     - Different context → different latent → different predictions")
    print("")
    print("  2. Position embeddings now WORK because they affect pool:")
    print("     - Pool of [pos0_emb] ≠ Pool of [pos0_emb, pos1_emb]")
    print("     - Length information naturally encoded in context")
    print("")
    
    # Remove old checkpoint
    if os.path.exists(checkpoint_file):
        print(f"Removing old checkpoint: {checkpoint_file}")
        os.remove(checkpoint_file)
        print("✓ Old checkpoint deleted\n")
    
    os.makedirs("checkpoints", exist_ok=True)
    
    # Run training
    print("Starting training...\n")
    result = subprocess.run([sys.executable, "-m", "training.train_addition"])
    
    if result.returncode == 0:
        print("\n✓ Training completed!")
        print("Next: python test_model.py")
    else:
        print(f"\n✗ Training failed with exit code {result.returncode}")
        sys.exit(1)

if __name__ == "__main__":
    main()
