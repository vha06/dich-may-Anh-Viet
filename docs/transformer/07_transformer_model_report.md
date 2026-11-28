# Báo cáo Triển khai Kiến trúc Transformer Hoàn chỉnh (`transformer.py`) — Đề tài 8: Dịch máy Anh–Việt

> **Tài liệu lưu trữ:** Bản nháp kỹ thuật cho **Đầu việc 3 – Giai đoạn 3**: lắp ghép `EncoderLayer`, `DecoderLayer`, `TransformerEncoder`, `TransformerDecoder`, mô hình `Transformer` hoàn chỉnh và hàm factory `build_transformer`.  
> **Mã nguồn liên quan:** [`src/models/transformer/transformer.py`](../../src/models/transformer/transformer.py), [`src/models/transformer/__init__.py`](../../src/models/transformer/__init__.py), [`tests/test_transformer_model.py`](../../tests/test_transformer_model.py)

---

## 1. Kiến trúc Tổng thể & Giao diện Tích hợp

```mermaid
flowchart TD
    SRC["src_ids: (B, S)"] --> SEMB["ScaledEmbedding<br/>(vocab=8000, d=256)"] --> SPE["+ SinusoidalPE<br/>Dropout=0.2"] --> ENC["TransformerEncoder (N=4)<br/>EncoderLayer + final_norm (nếu Pre-LN)"]
    SRC --> SM["create_padding_mask<br/>src_mask: (B, 1, 1, S)"]
    SM --> ENC
    SM --> DEC

    TGT["tgt_input_ids: (B, T)"] --> TEMB["ScaledEmbedding<br/>(vocab=8000, d=256)"] --> TPE["+ SinusoidalPE<br/>Dropout=0.2"] --> DEC["TransformerDecoder (N=4)<br/>DecoderLayer + final_norm (nếu Pre-LN)"]
    TGT --> TM["create_target_mask<br/>tgt_mask: (B, 1, T, T)"]
    TM --> DEC
    ENC --> DEC

    DEC --> PROJ["output_projection: Linear(256 -> 8000)<br/>Weight Tied với tgt_embedding (mặc định)"] --> LOGITS["logits: (B, T, 8000)<br/>+ last_cross_attn: (B, 4, T, S)"]
    TEMB -. "Weight Tying (mặc định)" .-> PROJ
```

- **Tương thích trực tiếp với hệ thống có sẵn:**
  - `forward(src_ids, tgt_input_ids, src_mask=None, tgt_mask=None, store_attn=None) -> tuple[Tensor, Tensor]` sử dụng chính xác tên tham số **`tgt_input_ids`** và trả về **`(logits, last_cross_attn)`**, cắm thẳng vào [`build_forward_adapter`](../../src/training/trainer.py) của `Trainer` và [`TranslationLoss`](../../src/training/losses.py).
  - Tách riêng `encode(src_ids, src_mask=None)` và `decode(tgt_input_ids, enc_output, tgt_mask=None, src_mask=None)` (tự tạo mask khi truyền `None`), phục vụ giải mã Greedy / Beam Search.
  - Truyền cờ `store_attn` xuyên suốt `Transformer -> Encoder/Decoder -> Layer -> MultiHeadAttention`, trích xuất 3 nhánh bản đồ attention qua `get_attention_maps()`.

---

## 2. Cấu hình Mặc định Transformer Small & Bảng Phân rã Tham số

Cấu hình chuẩn chốt để đối sánh công bằng với Baseline Seq2Seq LSTM:
`d_model=256`, `num_heads=4`, `num_encoder_layers=4`, `num_decoder_layers=4`, `d_ff=1024`, `dropout=0.2`, `activation="relu"`, `norm_first=False` (**Post-LN**), `tie_output_projection=True`, `bias=True`, `vocab_size=8,000`.

| Cấu hình biến thể | `norm_first` | `tie_output_projection` | `src_emb` | `tgt_emb` | `encoder` | `decoder` | `out_proj` (riêng) | **Tổng tham số** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transformer Small (Mặc định)** | `False` (Post-LN) | `True` (Tied) | 2,048,000 | 2,048,000 | 3,159,040 | 4,213,760 | 8,000 | **`11,476,800`** |
| **Pre-LN, Tied** *(Ablation)* | `True` (Pre-LN) | `True` (Tied) | 2,048,000 | 2,048,000 | 3,159,552 | 4,214,272 | 8,000 | **`11,477,824`** |
| **Post-LN, Untied** *(Ablation)* | `False` (Post-LN) | `False` | 2,048,000 | 2,048,000 | 3,159,040 | 4,213,760 | 2,056,000 | **`13,524,800`** |
| **Pre-LN, Untied** *(Ablation)* | `True` (Pre-LN) | `False` | 2,048,000 | 2,048,000 | 3,159,552 | 4,214,272 | 2,056,000 | **`13,525,824`** |

*(Ghi chú kỹ thuật: Khi `tie_output_projection=True`, không khởi tạo lại `xavier_uniform_` lên trọng số dùng chung để bảo toàn khởi tạo $\mathcal{N}(0, d_{\text{model}}^{-0.5})$ và hàng `pad_id=0` của `ScaledEmbedding`.)*

---

## 3. Kết quả Kiểm thử Tự động ([`tests/test_transformer_model.py`](../../tests/test_transformer_model.py))

Kiểm chứng trong môi trường `learn_ai` (CPU `float32` & GPU `bfloat16` CUDA):
- `python -m tests.test_transformer_model`: **Ran 7 tests in `3.296s` $\rightarrow$ OK**
- `pytest tests/test_transformer_model.py tests/test_transformer_masks.py tests/test_transformer_layers.py tests/test_transformer_feed_forward.py tests/test_transformer_attention.py tests/test_transformer_positional_encoding.py -v`: **34 passed in `6.14s`**

| Ca kiểm thử | Nội dung xác minh chính | Kết quả |
| :--- | :--- | :---: |
| `test_encoder_and_decoder_layers_shapes_params_and_store_attn` | Kiểm tra `EncoderLayer` (`789,760` params) & `DecoderLayer` (`1,053,440` params), shape/dtype `attn_weights` và `store_attn` | **PASS** |
| `test_transformer_param_milestones_weight_tying_and_pre_ln_final_norm` | Xác nhận mặc định `Post-LN, tied, dropout=0.2`, kiểm đúng cả 4 mốc (`11,476,800`, `11,477,824`, `13,524,800`, `13,525,824`) & `final_norm` | **PASS** |
| `test_causal_invariance_and_encode_decode_equivalence_cpu_float32` | Trên CPU `float32` (`eval()`): nhiễu tương lai không đổi một bit `logits[:, :k]` (`torch.equal`); `forward` khớp `encode` + `decode` tự tạo mask | **PASS** |
| `test_trainer_adapter_loss_noam_scheduler_and_pad_gradients` | Cắm `build_forward_adapter` + `TranslationLoss(label_smoothing=0.1)` + `NoamScheduler`; tách kiểm tra `grad[PAD_ID]==0.0` cho `tied` vs `untied` | **PASS** |
| `test_amp_bfloat16_attention_maps_and_validation_errors` | `torch.amp.autocast("cuda", bfloat16)` & CPU `bfloat16` sạch (`cross_attn` giữ `float32`); `get_attention_maps()` 3 nhánh; bắt đủ `ValueError` | **PASS** |
| `test_real_val_batch_integration_optional` | Tích hợp trực tiếp trên batch thật `val.en` / `val.vi` qua `build_forward_adapter` + `TranslationLoss` cho cả Post-LN & Pre-LN | **PASS** |
| `test_overfit_sanity_check_mini_batch` | Sanity check 30 bước `Adam` trên mini-batch 2 câu có padding: loss giảm xuống `< 0.25 × initial_loss` và `< 0.6` | **PASS** |
