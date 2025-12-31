import torch
from configs.vocab import CHAR_TO_ID, ID_TO_CHAR, VOCAB_SIZE
from models.rrslm import RRSLM


def decode(ids):
    return "".join(
        ID_TO_CHAR.get(i.item(), "")
        for i in ids
        if i.item() > 0
    )


def evaluate_once(model, device, prompt, max_len=16):
    model.eval()

    # Build full input: prompt + padding
    prompt_ids = [CHAR_TO_ID[c] for c in prompt]
    pad_len = max_len - len(prompt_ids)
    input_ids = prompt_ids + [0] * pad_len

    x = torch.tensor([input_ids], dtype=torch.long).to(device)

    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=-1)[0]

    # Extract answer tokens (after '=')
    eq_id = CHAR_TO_ID["="]
    answer = []
    seen_eq = False

    for t in pred:
        if t.item() == eq_id:
            seen_eq = True
            continue
        if seen_eq:
            if t.item() == 0:
                break
            answer.append(t)

    return decode(answer)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = RRSLM(
        vocab_size=VOCAB_SIZE,
        d_model=64,
        d_latent=64,
        R=3
    ).to(device)

    model.load_state_dict(
        torch.load("checkpoints/addition_model.pt", map_location=device)
    )

    tests = [
        ("123+456=", "579"),
        ("999+1=", "1000"),
        ("50+50=", "100"),
        ("12+34=", "46"),
        ("7+8=", "15"),
    ]

    correct = 0
    for inp, tgt in tests:
        out = evaluate_once(model, device, inp)
        ok = out == tgt
        correct += ok
        print(f"{'✓' if ok else '✗'} {inp}{out} | Expected {tgt}")

    print(f"\nAccuracy: {correct}/{len(tests)}")


if __name__ == "__main__":
    main()
