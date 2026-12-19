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
        past_key_value: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=2)
            v = torch.cat([past_key_value[1], v], dim=2)
        present_kv = (k, v) if use_cache else None

        if self.num_kv_groups > 1:
            k_attn = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_attn = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_attn = k
            v_attn = v

        drop_p = self.dropout if self.training else 0.0
        if q.device.type == "tpu":
            scores = torch.matmul(q, k_attn.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            if attn_mask is not None:
                scores = scores + attn_mask
            elif past_key_value is None:
                causal = torch.triu(
                    torch.full((seq_len, seq_len), float("-inf"), device=q.device, dtype=q.dtype),
                    diagonal=1,
                )
                scores = scores + causal.unsqueeze(0).unsqueeze(0)
            probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            out = torch.matmul(probs, v_attn)
        elif attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask, dropout_p=drop_p)
        elif past_key_value is not None and seq_len == 1:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, dropout_p=drop_p, is_causal=False)
        else:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, dropout_p=drop_p, is_causal=True)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        proj = self.o_proj(out)
        if use_cache:
            return proj, present_kv
        return proj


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
        past_key_value: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        attn_out = self.attn(
            self.attn_norm(x),
            cos,
            sin,
            attn_mask=attn_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        if use_cache:
            delta, present_kv = attn_out
            x = x + delta
            x = x + self.mlp(self.mlp_norm(x))
            return x, present_kv
        x = x + attn_out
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

    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        position_offset: int = 0,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Decode/prefill forward pass returning (logits, present_key_values)."""
        _, seq_len = input_ids.shape
        x = self.tok_embeddings(input_ids)
        cos_all, sin_all = self.rotary(position_offset + seq_len, x.device, x.dtype)
        cos = cos_all[position_offset : position_offset + seq_len]
        sin = sin_all[position_offset : position_offset + seq_len]

        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.layers):
            past = past_key_values[i] if past_key_values is not None else None
            x, present_kv = layer(
                x,
                cos,
                sin,
                attn_mask=attn_mask,
                past_key_value=past,
                use_cache=True,
            )
            new_kvs.append(present_kv)
        logits = self.lm_head(self.norm(x))
        return logits, new_kvs

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor, temperature: float, top_p: float
    ) -> torch.Tensor:
        if temperature <= 0.0:
            return logits.argmax(dim=-1, keepdim=True)
        scaled = logits / temperature
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            remove_mask = cum_probs - probs > top_p
            sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
            scaled = torch.zeros_like(scaled).scatter_(1, sorted_indices, sorted_logits)
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def _generate_static(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        eos_token_id: Optional[int] = None,
        static_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Fixed-shape padded generation so TPU/XLA compiles at most one graph per bucket."""
        self.eval()
        eos_id = self.config.eos_token_id if eos_token_id is None else eos_token_id
        bsz, prompt_len = input_ids.shape
        device = input_ids.device
        max_pos = self.config.max_position_embeddings

        if static_len is not None:
            bucket = min(max(static_len, 1), max_pos)
        else:
            needed = min(prompt_len + max_new_tokens, max_pos)
            bucket = max_pos
            for cand in (256, 384, 512, 768, 1024):
                if needed <= cand <= max_pos:
                    bucket = cand
                    break

        max_prompt = max(bucket - max_new_tokens, 1) if bucket > max_new_tokens else bucket
        prompt_trim = input_ids[:, -max_prompt:]
        cur_len = prompt_trim.shape[1]

        pad_id = self.config.pad_token_id or 0
        buf_ids = torch.full((bsz, bucket), pad_id, dtype=torch.long, device=device)
        buf_mask = torch.zeros((bsz, bucket), dtype=torch.long, device=device)
        buf_ids[:, :cur_len] = prompt_trim
        buf_mask[:, :cur_len] = 1

        seen_mask = torch.zeros((bsz, self.config.vocab_size), dtype=torch.bool, device=device)
        generated_chunks = [prompt_trim]

        for _ in range(max_new_tokens):
            if cur_len >= bucket:
                break
            out = self.forward(buf_ids, attention_mask=buf_mask)
            pos_t = torch.tensor([cur_len - 1], dtype=torch.long, device=device)
            logits = out["logits"].index_select(1, pos_t).squeeze(1).float()

            if repetition_penalty != 1.0:
                penalized = torch.where(
                    logits < 0, logits * repetition_penalty, logits / repetition_penalty
                )
                logits = torch.where(seen_mask, penalized, logits)

            next_token = self._sample_next_token(logits, temperature, top_p)
            seen_mask.scatter_(1, next_token, True)

            write_idx = torch.tensor([[cur_len]], dtype=torch.long, device=device).expand(bsz, 1)
            buf_ids.scatter_(1, write_idx, next_token)
            buf_mask.scatter_(1, write_idx, torch.ones_like(next_token))
            cur_len += 1
            generated_chunks.append(next_token)

            if eos_id is not None and bool((next_token == eos_id).all()):
                break

        return torch.cat(generated_chunks, dim=1)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        eos_token_id: Optional[int] = None,
        static_len: Optional[int] = None,
    ) -> torch.Tensor:
        self.eval()
        if input_ids.device.type in ("tpu", "xla") or static_len is not None:
            return self._generate_static(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_token_id=eos_token_id,
                static_len=static_len,
            )

        eos_id = self.config.eos_token_id if eos_token_id is None else eos_token_id
        bsz, prompt_len = input_ids.shape
        device = input_ids.device
        max_pos = self.config.max_position_embeddings

        # Fast KV-cache decoding when context fits within max_position_embeddings
        if prompt_len + max_new_tokens <= max_pos and max_new_tokens > 0:
            logits_all, past_kv = self.forward_with_cache(input_ids, position_offset=0)
            logits = logits_all[:, -1, :].float()
            seen_mask = torch.zeros((bsz, self.config.vocab_size), dtype=torch.bool, device=device)
            generated_chunks = [input_ids]
            cur_pos = prompt_len

            for step in range(max_new_tokens):
                if repetition_penalty != 1.0 and step > 0:
                    penalized = torch.where(
                        logits < 0, logits * repetition_penalty, logits / repetition_penalty
                    )
                    logits = torch.where(seen_mask, penalized, logits)

                next_token = self._sample_next_token(logits, temperature, top_p)
                seen_mask.scatter_(1, next_token, True)
                generated_chunks.append(next_token)

                if eos_id is not None and bool((next_token == eos_id).all()):
                    break
                if step + 1 < max_new_tokens:
                    logits_step, past_kv = self.forward_with_cache(
                        next_token, past_key_values=past_kv, position_offset=cur_pos
                    )
                    logits = logits_step[:, -1, :].float()
                    cur_pos += 1

            return torch.cat(generated_chunks, dim=1)

        # Fallback sliding-window loop for prompts exceeding max_position_embeddings
        generated = input_ids
        for _ in range(max_new_tokens):
            ctx = generated[:, -max_pos :]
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

            next_token = self._sample_next_token(logits, temperature, top_p)
            generated = torch.cat([generated, next_token], dim=1)
            if eos_id is not None and bool((next_token == eos_id).all()):
                break
        return generated

    @torch.no_grad()
    def generate_batch_static(
        self,
        prompt_seqs: list[list[int]],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.05,
        eos_token_id: Optional[int] = None,
        pad_batch_to: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> list[list[int]]:
        """Generate continuations for variable-length prompts in one static (B, bucket) TPU batch.

        Right-pads from position 0 (preserving exact RoPE positions) and reads/writes each row
        at its own `cur_lens[i]` via static gather/scatter operations.
        """
        if not prompt_seqs:
            return []
        self.eval()
        dev = device or next(self.parameters()).device
        eos_id = self.config.eos_token_id if eos_token_id is None else eos_token_id
        pad_id = self.config.pad_token_id or 0
        bos_id = self.config.bos_token_id or 1
        vocab = self.config.vocab_size
        max_pos = self.config.max_position_embeddings

        n_real = len(prompt_seqs)
        bsz = max(n_real, int(pad_batch_to or n_real))
        max_prompt_len = max(len(s) for s in prompt_seqs)
        needed = min(max_prompt_len + max_new_tokens, max_pos)
        bucket = max_pos
        for cand in (256, 384, 512, 768, 1024):
            if needed <= cand <= max_pos:
                bucket = cand
                break

        max_usable_prompt = max(bucket - max_new_tokens, 1) if bucket > max_new_tokens else bucket
        buf_ids = torch.full((bsz, bucket), pad_id, dtype=torch.long, device=dev)
        buf_mask = torch.zeros((bsz, bucket), dtype=torch.long, device=dev)
        cur_lens_list = [1] * bsz

        for i, seq in enumerate(prompt_seqs):
            trimmed = seq[-max_usable_prompt:]
            l_i = len(trimmed)
            buf_ids[i, :l_i] = torch.tensor(trimmed, dtype=torch.long, device=dev)
            buf_mask[i, :l_i] = 1
            cur_lens_list[i] = l_i
        for i in range(n_real, bsz):
            buf_ids[i, 0] = bos_id
            buf_mask[i, 0] = 1

        cur_lens = torch.tensor(cur_lens_list, dtype=torch.long, device=dev)
        active = torch.zeros((bsz, 1), dtype=torch.bool, device=dev)
        active[:n_real] = True
        active = active & (cur_lens < bucket).unsqueeze(1)

        seen_mask = torch.zeros((bsz, vocab), dtype=torch.bool, device=dev)
        out_tokens: list[list[int]] = [[] for _ in range(n_real)]

        for _ in range(max_new_tokens):
            if not bool(active.any()):
                break
            out = self.forward(buf_ids, attention_mask=buf_mask)
            read_idx = (cur_lens - 1).clamp_min(0).view(bsz, 1, 1).expand(bsz, 1, vocab)
            logits = out["logits"].gather(1, read_idx).squeeze(1).float()

            if repetition_penalty != 1.0:
                penalized = torch.where(
                    logits < 0, logits * repetition_penalty, logits / repetition_penalty
                )
                logits = torch.where(seen_mask, penalized, logits)

            next_token = self._sample_next_token(logits, temperature, top_p)
            step_seen = torch.zeros_like(seen_mask).scatter_(1, next_token, True)
            seen_mask = seen_mask | (step_seen & active)

            write_idx = cur_lens.clamp_max(bucket - 1).view(bsz, 1)
            buf_ids.scatter_(1, write_idx, next_token)
            buf_mask.scatter_(1, write_idx, active.long())
            cur_lens = cur_lens + active.squeeze(1).long()

            next_cpu = next_token[:n_real, 0].tolist()
            act_cpu = active[:n_real, 0].tolist()
            for i in range(n_real):
                if act_cpu[i]:
                    out_tokens[i].append(int(next_cpu[i]))

            if eos_id is not None:
                active = active & (next_token != eos_id)
            active = active & (cur_lens < bucket).unsqueeze(1)

        return out_tokens
