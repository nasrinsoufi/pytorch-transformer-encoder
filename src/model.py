
import torch
import torch.nn as nn



class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()

        # Multi-Head Self-Attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # First Layer Normalization
        self.norm1 = nn.LayerNorm(embed_dim)

        # Feed Forward Network
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim)
        )

        # Second Layer Normalization
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x, padding_mask=None):

        # Self-Attention
        attention_output, _ = self.attention(
            x, x, x,
            key_padding_mask=padding_mask
        )

        # Residual Connection + LayerNorm
        x = self.norm1(x + attention_output)

        # Feed Forward
        ff_output = self.feed_forward(x)

        # Residual Connection + LayerNorm
        x = self.norm2(x + ff_output)

        return x




class SimpleTransformerEncoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        num_heads=4,
        ff_dim=512,
        num_layers=2,
        max_length=100
    ):
        super().__init__()

        # Token Embedding
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0
        )

        # Positional Embedding
        self.position_embedding = nn.Embedding(
            num_embeddings=max_length,
            embedding_dim=embed_dim
        )

        # Transformer Encoder Layers
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                ff_dim=ff_dim
            )
            for _ in range(num_layers)
        ])

    def forward(self, input_ids):

        batch_size, seq_length = input_ids.shape

        # Generate position indices
        positions = torch.arange(
            seq_length,
            device=input_ids.device
        ).unsqueeze(0).expand(batch_size, -1)

        # Token + Position Embeddings
        x = (
            self.embedding(input_ids)
            + self.position_embedding(positions)
        )

        # Padding Mask
        padding_mask = input_ids == 0

        # Pass through Transformer Layers
        for layer in self.layers:
            x = layer(x, padding_mask)

        return x

