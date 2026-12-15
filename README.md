# PRH-MiniMind (Vi-En 64M Dense)

Mô hình AI song ngữ **Việt – Anh** gọn nhẹ (~64M tham số) kết hợp:
- **[MiniMind](https://github.com/jingyaogong/minimind)**: Kiến trúc Llama-style tối giản thuần PyTorch (RMSNorm, RoPE, SwiGLU, GQA, FlashAttention/SDPA, tied embeddings).
- **[PRH-Proof](https://github.com/galilai-group/prh-proof)**: Huấn luyện đa nhiệm **Causal NTP + Good-View LeJEPA + SIGReg** trên các cặp *good views* (song ngữ Việt–Anh cùng nghĩa) để học không gian biểu diễn ngữ nghĩa đẳng hướng, chống sụp đổ biểu diễn (collapse) và tiết kiệm dữ liệu.

## Mở trực tiếp trên Google Colab Pro (L4 / A100)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NoSleep-Tri/prh-minimind/blob/main/notebooks/train_colab.ipynb)

## Cấu trúc dự án

- `model/config.py`: Cấu hình `64m` (~64.5M tham số), `80m`, và `tiny_test`.
- `model/prh_losses.py`: `sigreg_loss` (Epps-Pulley trên random 1D slices) và `LeJEPALoss`.
- `model/minimind.py`: `MiniMindPRH` với `forward_good_views`, `forward_monolingual`, và `generate`.
- `scripts/train_tokenizer.py`: Train BPE Tokenizer riêng (~24,576 vocab) tối ưu cho song ngữ Việt–Anh.
- `data/good_views.py`: Loader cho cặp Good-View (Vi–En), Monolingual (Vi/En Wikipedia), và SFT chat.
- `trainer/train_pretrain.py`: Pretrain đa nhiệm (NTP + LeJEPA + SIGReg), tự động nhận diện L4/A100/T4, hỗ trợ resume.
- `trainer/train_sft.py`: Fine-tune hội thoại với loss masking trên prompt + SIGReg nhẹ.
- `eval/eval_model.py`: Đánh giá Cross-lingual Retrieval `R@1` / `R@5`, chỉ số đẳng hướng `SIGReg`, và chat thử.
- `notebooks/train_colab.ipynb`: Notebook chạy trọn vẹn quy trình trên Google Colab Pro.

## Chạy kiểm thử nhanh trên CPU

```bash
pytest -v tests/
```
