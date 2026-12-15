"""MiniMind-PRH: Lightweight Llama-style causal LLM with Good-View LeJEPA + SIGReg head."""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PRHMiniMindConfig
from .prh_losses import LeJEPALoss, sigreg_loss


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        if seq_len > self.cos_cached.shape[0]:
            self._build_cache(seq_len)
        return (
            self.cos_cached[:seq_len].to(device=device, dtype=dtype),
            self.sin_cached[:seq_len].to(device=device, dtype=dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, L, D]; cos, sin: [L, D]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: PRHMiniMindConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.dropout = config.dropout

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        drop_p = self.dropout if self.training else 0.0
        if q.device.type == "tpu":
            scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            if attn_mask is not None:
                scores = scores + attn_mask
            else:
                causal = torch.triu(
                    torch.full((seq_len, seq_len), float("-inf"), device=q.device, dtype=q.dtype),
                    diagonal=1,
                )
                scores = scores + causal.unsqueeze(0).unsqueeze(0)
            probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            out = torch.matmul(probs, v)
        elif attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, config: PRHMiniMindConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniMindBlock(nn.Module):
    def __init__(self, config: PRHMiniMindConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, attn_mask=attn_mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class PRHProjector(nn.Module):
    """MLP projector mapping pooled decoder hidden states into the PRH/JEPA space."""

    def __init__(self, hidden_size: int, proj_hidden_dim: int, proj_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, proj_hidden_dim, bias=False),
            nn.GELU(),
            RMSNorm(proj_hidden_dim),
            nn.Linear(proj_hidden_dim, proj_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MiniMindPRH(nn.Module):
    """MiniMind Causal LM + Good-View LeJEPA/SIGReg Semantic Alignment."""

    def __init__(self, config: PRHMiniMindConfig):
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary = RotaryEmbedding(
            head_dim=config.hidden_size // config.num_attention_heads,
            max_seq_len=config.max_position_embeddings,
            theta=config.rope_theta,
        )
        self.layers = nn.ModuleList([MiniMindBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        self.prh_projector = PRHProjector(
            config.hidden_size, config.proj_hidden_dim, config.proj_dim
        )
        self.lejepa_loss = LeJEPALoss(
            num_slices=config.sigreg_num_slices,
            t_max=config.sigreg_t_max,
            n_points=config.sigreg_n_points,
        )

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters() if not trainable_only else (p for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in params)

    def _build_causal_pad_mask(
        self, attention_mask: Optional[torch.Tensor], seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        if attention_mask is None:
            return None
        # Causal mask [1, 1, L, L]
        causal = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype), diagonal=1)
        # Key padding mask [B, 1, 1, L]
        pad_mask = torch.where(attention_mask == 0, float("-inf"), 0.0).to(dtype=dtype)
        pad_mask = pad_mask.unsqueeze(1).unsqueeze(2)
        return causal.unsqueeze(0).unsqueeze(0) + pad_mask

    def encode_hidden(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        _, seq_len = input_ids.shape
        x = self.tok_embeddings(input_ids)
        cos, sin = self.rotary(seq_len, x.device, x.dtype)
        attn_mask = self._build_causal_pad_mask(attention_mask, seq_len, x.device, x.dtype)

        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask=attn_mask)
        return self.norm(x)

    def pool_hidden(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Mean-pool causal hidden states over non-padding tokens."""
        if attention_mask is None:
            return hidden_states.mean(dim=1)
        valid = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        denom = valid.sum(dim=1).clamp(min=1.0)
        return (hidden_states * valid).sum(dim=1) / denom

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        hidden = self.encode_hidden(input_ids, attention_mask=attention_mask)
        logits = self.lm_head(hidden)
        pooled = self.pool_hidden(hidden, attention_mask=attention_mask)
        proj = self.prh_projector(pooled)

        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "pooled_hidden": pooled,
            "proj": proj,
        }
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            per_tok = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            )
            valid_f = (shift_labels.view(-1) != -100).float()
            out["loss"] = (per_tok * valid_f).sum() / valid_f.sum().clamp_min(1.0)
        return out

    def forward_good_views(
        self,
        view1_ids: torch.Tensor,
        view1_mask: torch.Tensor,
        view2_ids: torch.Tensor,
        view2_mask: torch.Tensor,
        ntp_weight: float = 1.0,
        inv_weight: float = 1.0,
        sigreg_weight: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        """Joint NTP + Good-View LeJEPA + SIGReg forward pass."""
        labels1 = view1_ids.masked_fill(view1_mask == 0, -100)
        labels2 = view2_ids.masked_fill(view2_mask == 0, -100)

        out1 = self.forward(view1_ids, attention_mask=view1_mask, labels=labels1)
        out2 = self.forward(view2_ids, attention_mask=view2_mask, labels=labels2)

        ntp_loss = 0.5 * (out1["loss"] + out2["loss"])
        self.lejepa_loss.sigreg_weight = sigreg_weight
        jepa_out = self.lejepa_loss([out1["proj"], out2["proj"]])

        total_loss = (
            ntp_weight * ntp_loss
            + inv_weight * jepa_out["inv_loss"]
            + sigreg_weight * jepa_out["sigreg_loss"]
        )
        return {
            "loss": total_loss,
            "ntp_loss": ntp_loss,
            "inv_loss": jepa_out["inv_loss"],
            "sigreg_loss": jepa_out["sigreg_loss"],
            "proj1": out1["proj"],
            "proj2": out2["proj"],
        }

    def forward_monolingual(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        sigreg_weight: float = 0.02,
    ) -> dict[str, torch.Tensor]:
        """NTP + SIGReg anti-collapse regularization on monolingual batches."""
        if labels is None:
            labels = input_ids.masked_fill(attention_mask == 0, -100)
        out = self.forward(input_ids, attention_mask=attention_mask, labels=labels)
        sr_loss = sigreg_loss(
            out["proj"],
            num_slices=self.config.sigreg_num_slices,
            t_max=self.config.sigreg_t_max,
            n_points=self.config.sigreg_n_points,
        )
        total_loss = out["loss"] + sigreg_weight * sr_loss
        return {
            "loss": total_loss,
            "ntp_loss": out["loss"],
            "sigreg_loss": sr_loss,
            "proj": out["proj"],
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        self.eval()
        eos_id = self.config.eos_token_id if eos_token_id is None else eos_token_id
        generated = input_ids
        prompt_len = input_ids.shape[1]

        for _ in range(max_new_tokens):
            ctx = generated[:, -self.config.max_position_embeddings :]
            out = self.forward(ctx)
            logits = out["logits"][:, -1, :].float()

            if repetition_penalty != 1.0 and generated.shape[1] > prompt_len:
                gen_tokens = generated[:, prompt_len:]
                for b in range(logits.shape[0]):
                    seen = gen_tokens[b].unique()
                    scores = logits[b, seen]
                    logits[b, seen] = torch.where(
                        scores < 0, scores * repetition_penalty, scores / repetition_penalty
                    )

            if temperature <= 0.0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum_probs = torch.cumsum(probs, dim=-1)
                    remove_mask = cum_probs - probs > top_p
                    sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                    logits = torch.zeros_like(logits).scatter_(1, sorted_indices, sorted_logits)
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=1)
            if eos_id is not None and bool((next_token == eos_id).all()):
                break
        return generated
