# Load saved model weights and generate characters from a prompt using temperature-based sampling.

import torch
from pathlib import Path

from tokenizer import generate_text_to_id_map, encode_sequence, decode_sequence
from model import LanguageModel
from config import CONTEXT_LENGTH


# Rebuild the vocabulary, load the model, sample new tokens within its context limit, and print text.
def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Using device: {device}")


    text = Path("data/raw/shakespeare.txt").read_text(encoding="utf-8")
    text_to_id_map = generate_text_to_id_map(text)
    id_to_text = {value: key for key, value in text_to_id_map.items()}

    num_tokens = len(text_to_id_map)

    model = LanguageModel(num_tokens)

    weights = torch.load(
        "checkpoints/model.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(weights)

    model.to(device)
    model.eval()

    prompt = "Is this a dagger which I see"
    output_ids = encode_sequence(prompt,text_to_id_map)

    output_ids = torch.tensor(
        output_ids,
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    generated_tokens = 1000

    for i in range(generated_tokens):
        current_prompt = output_ids[:, -CONTEXT_LENGTH:]

        with torch.no_grad():
            logits = model(current_prompt)
            last_logits = logits[:, -1, :]
            probabilities = torch.softmax(last_logits / 0.8, dim=-1)

            next_token = torch.multinomial(
                probabilities, num_samples=1
            )


            output_ids = torch.cat([output_ids, next_token],dim=1)


    output_text = decode_sequence(
        output_ids[0].tolist(),
        id_to_text,
    )

    print(output_text)

if __name__ == "__main__":
    main()
