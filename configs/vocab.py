# configs/vocab.py

VOCAB = "0123456789+="
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(VOCAB)}  # 1-12
ID_TO_CHAR = {i + 1: c for i, c in enumerate(VOCAB)}  # 1-12
VOCAB_SIZE = len(VOCAB) + 1  # 13 (0 is padding, 1-12 are chars)

print(f"VOCAB_SIZE: {VOCAB_SIZE}")
print(f"CHAR_TO_ID: {CHAR_TO_ID}")