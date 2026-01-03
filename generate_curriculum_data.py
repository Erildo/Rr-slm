#!/usr/bin/env python3
"""
Generate simple addition problems for training.
Creates problems appropriate for curriculum learning.
"""

import random

def count_carries(a, b):
    """Count number of carries in a + b."""
    carry = 0
    count = 0
    while a > 0 or b > 0:
        digit_sum = (a % 10) + (b % 10) + carry
        if digit_sum >= 10:
            count += 1
            carry = 1
        else:
            carry = 0
        a //= 10
        b //= 10
    return count

def generate_problems(num_samples=1000):
    """Generate addition problems for curriculum learning."""
    problems = []
    
    # 1-digit problems (no carries)
    for _ in range(num_samples // 4):
        a = random.randint(0, 9)
        b = random.randint(0, 9)
        c = a + b
        problems.append(f"{a}+{b}={c}")
    
    # 2-digit problems (no carries)
    for _ in range(num_samples // 4):
        a = random.randint(10, 99)
        b = random.randint(10, 99)
        if count_carries(a, b) == 0:
            c = a + b
            problems.append(f"{a}+{b}={c}")
    
    # 2-digit problems (with carries)
    for _ in range(num_samples // 4):
        a = random.randint(10, 99)
        b = random.randint(10, 99)
        if count_carries(a, b) > 0:
            c = a + b
            problems.append(f"{a}+{b}={c}")
    
    # 3-digit problems
    for _ in range(num_samples // 4):
        a = random.randint(100, 999)
        b = random.randint(100, 999)
        c = a + b
        problems.append(f"{a}+{b}={c}")
    
    return problems

if __name__ == "__main__":
    print("Generating curriculum-friendly addition problems...")
    
    # Generate problems
    problems = generate_problems(5000)
    
    # Remove duplicates and shuffle
    problems = list(set(problems))
    random.shuffle(problems)
    
    # Save
    with open("data/addition.txt", "w") as f:
        for p in problems:
            f.write(p + "\n")
    
    print(f"✓ Generated {len(problems)} unique problems")
    print(f"✓ Saved to data/addition.txt")
    
    # Show distribution
    digits_1 = sum(1 for p in problems if p.split('+')[0] == '0' or len(p.split('+')[0]) == 1)
    digits_2 = sum(1 for p in problems if len(p.split('+')[0]) == 2)
    digits_3 = sum(1 for p in problems if len(p.split('+')[0]) == 3)
    
    print(f"\nDistribution:")
    print(f"  1-digit: {digits_1}")
    print(f"  2-digit: {digits_2}")
    print(f"  3-digit: {digits_3}")
