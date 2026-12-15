from dataclasses import dataclass, asdict
import json
from pathlib import Path


@dataclass
class PRHMiniMindConfig:
    # Tokenizer & Vocab (custom Vi-En BPE)
    vocab_size: int = 24576
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    # MiniMind Dense Backbone (~64.5M params with default settings)
    hidden_size: int = 512
    num_hidden_layers: int = 18
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    intermediate_size: int = 1408
    max_position_embeddings: int = 1024
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_word_embeddings: bool = True

    # PRH / LeJEPA + SIGReg Head
    proj_hidden_dim: int = 1024
    proj_dim: int = 512
    sigreg_num_slices: int = 256
    sigreg_t_max: float = 3.0
    sigreg_n_points: int = 17

    @classmethod
    def preset(cls, name: str) -> "PRHMiniMindConfig":
        if name == "tiny_test":
            return cls(
                vocab_size=2048,
                hidden_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                intermediate_size=384,
                max_position_embeddings=256,
                proj_hidden_dim=256,
                proj_dim=128,
                sigreg_num_slices=64,
            )
        if name == "64m":
            return cls()
        if name == "80m":
            return cls(
                hidden_size=576,
                num_hidden_layers=18,
                num_attention_heads=9,
                num_key_value_heads=3,
                intermediate_size=1536,
                proj_hidden_dim=1152,
                proj_dim=576,
            )
        raise ValueError(f"Unknown preset: {name}")

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "PRHMiniMindConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
