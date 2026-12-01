import torch

from src.model import SimpleTransformerEncoder


def create_model():
    return SimpleTransformerEncoder(
        vocab_size=1000,
        embed_dim=128,
        num_heads=4,
        ff_dim=512,
        num_layers=2,
        max_length=100
    )


def test_output_shape():
    model = create_model()

    input_ids = torch.tensor([
        [12, 45, 78, 90, 0],
        [34, 56, 67, 0, 0]
    ])

    output = model(input_ids)

    assert output.shape == (2, 5, 128)


def test_output_contains_finite_values():
    model = create_model()

    input_ids = torch.tensor([
        [12, 45, 78, 0],
        [34, 56, 0, 0]
    ])

    output = model(input_ids)

    assert torch.isfinite(output).all()


def test_model_has_correct_number_of_layers():
    model = create_model()

    assert len(model.layers) == 2


def test_model_handles_padding_tokens():
    model = create_model()

    input_ids = torch.tensor([
        [12, 45, 0, 0],
        [34, 56, 78, 0]
    ])

    output = model(input_ids)

    assert output.shape == (2, 4, 128)
