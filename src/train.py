
import torch

from src.model import SimpleTransformerEncoder


def main():

    model = SimpleTransformerEncoder(
        vocab_size=1000,
        embed_dim=128,
        num_heads=4,
        ff_dim=512,
        num_layers=2,
        max_length=100
    )

    # Sample input token IDs
    input_ids = torch.tensor([
        [12, 45, 78, 90, 0],
        [34, 56, 67, 0, 0]
    ])

    # Forward pass
    output = model(input_ids)

    print("Input shape:", input_ids.shape)
    print("Output shape:", output.shape)


if __name__ == "__main__":
    main()
