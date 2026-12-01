# Báo cáo Triển khai Giải mã Greedy & Beam Search cho Transformer (`decode.py`) — Đề tài 8: Dịch máy Anh–Việt

> **Tài liệu lưu trữ:** Bản nháp kỹ thuật tổng kết **Mở rộng Giải mã Transformer**: cài đặt `greedy_decode_transformer`, `beam_search_transformer` và tự động điều phối trong `translate_dataloader` phục vụ đánh giá BLEU và `Trainer.validate()`.  
> **Mã nguồn liên quan:** [`src/evaluation/decode.py`](../../src/evaluation/decode.py), [`src/evaluation/__init__.py`](../../src/evaluation/__init__.py), [`tests/test_transformer_decode.py`](../../tests/test_transformer_decode.py)

---

## 1. Luồng Giải mã & Điều phối Tự động

```mermaid
flowchart TD
    SRC["src_ids: (B, S)"] --> ENC["model.encode(src_ids) [1 lần]<br/>enc_output: (B, S, d_model), src_mask: (B, 1, 1, S)"]
    ENC --> BRANCH{"Chiến lược"}
    BRANCH -->|"greedy_decode_transformer"| G["Khởi tạo prefix: (B, 1) = [[bos_id]]<br/>Vòng lặp tối đa max_len bước"]
    G --> GDEC["model.decode(generated, enc_output, src_mask)"]
    GDEC --> GLOG["logits[:,-1,:].float() -> che PAD/BOS -> log_softmax<br/>Đóng băng log_probs cho câu đã finished"]
    GDEC --> GATT["cross_attn[:,:,-1,:].float().mean(dim=1)<br/>-> (L_gen_i, S_i) trên CPU"]

    BRANCH -->|"beam_search_transformer"| B["Từng câu i: cắt enc_out_i (1, S_i, d) & src_mask_i<br/>Bước 0: num_active=1 ([[bos_id]])"]
    B --> BDEC["model.decode(beam_tokens,<br/>enc_out_i.expand(num_active,-1,-1),<br/>src_mask_i.expand(num_active,-1,-1,-1))"]
    BDEC --> BTOP["Top-k mở rộng beam, nhánh thắng kéo theo attn_hist<br/>Gặp EOS -> hoàn tất với Google NMT length penalty<br/>Hết max_len chưa EOS -> fallback nhánh đang chạy tốt nhất"]
```

- **Điều phối tự động trong `translate_dataloader`:** Sử dụng `_is_transformer_model(model)` (kèm **lazy import** `try ... except ImportError` cho `Seq2SeqLSTM` và `Transformer`) để tự rẽ nhánh sang `greedy_decode_transformer` / `beam_search_transformer` cho Transformer hoặc `greedy_decode_seq2seq` / `beam_search_seq2seq` cho cả hai biến thể `Seq2SeqLSTM` (`Hà` và `Hưng` có `Input Feeding`, hỗ trợ trích xuất `attn_weights` từ cả hai). Nhờ vậy `Trainer.validate()` và `scripts/evaluate.py` hoạt động ngay trên mọi nhánh mà không cần sửa chữ ký gọi hàm.

---

## 2. Các Điểm Kỹ thuật Trọng tâm

- **An toàn chế độ & không tích lũy gradient:** Cả `greedy_decode_transformer` lẫn `beam_search_transformer` đều bọc trong `was_training = model.training; model.eval(); try: with torch.no_grad(): ... finally: model.train(was_training)`.
- **Che token đặc biệt thống nhất (`suppress_unk`):** Mặc định luôn che `<pad>` và `<bos>` về `-inf`; bổ sung cờ `suppress_unk: bool = False` truyền xuyên suốt từ `translate_dataloader` xuống cả 4 hàm Greedy/Beam để cho phép chặn thêm `<unk>` đồng nhất giữa Seq2Seq và Transformer khi cần đối chứng.
- **Đóng băng xác suất câu đã hoàn thành:** Trong `greedy_decode_transformer`, các câu `finished[i] == True` được cộng `0.0` qua `torch.where(finished, torch.zeros_like(top_logp), top_logp)` ở các bước chờ câu dài hơn.
- **Bảo vệ biên `max_len == model.max_len`:** Cả hai vòng lặp `for step in range(max_len):` chỉ mở rộng `generated` / `beam_tokens` khi `step + 1 < max_len`, không bao giờ gọi `model.decode` với chuỗi dài `max_len + 1`, đồng thời kiểm tra sớm `max_len > model.max_len`.
- **Hợp đồng `DecodeResult.attn_weights`:** Trung bình qua $H$ heads ở tầng Cross-Attention cuối tạo ma trận 2D `(L_gen_i, S_i)` chuẩn xác (`sum(dim=-1) == 1.0`, khớp chiều dài `token_ids[i]` và số token thực nguồn `src_lengths[i]`).

---

## 3. Kết quả Kiểm thử Tự động & Hồi quy

Kiểm chứng trong môi trường `learn_ai` (CPU `float32` & CUDA):
- `pytest -v` toàn bộ dự án (gồm `tests/test_transformer_decode.py` **7 tests** và `tests/test_decode.py` **7 tests**): **`83 passed in 28.51s`** *(0 hồi quy trên bộ test Seq2Seq LSTM & Transformer)*.

| Ca kiểm thử | Nội dung xác minh chính | Kết quả |
| :--- | :--- | :---: |
| `test_invalid_pad_bos_masked_mode_restored_and_validation_errors` | Che `<pad>`/`<bos>` dù bias = `+100.0`, khôi phục `model.train()`, bắt đủ `ValueError` (gồm `max_len > model.max_len`) | **PASS** |
| `test_beam_size_1_exact_equivalence_with_greedy_and_finished_score_freeze` | `beam_size=1` (`length_penalty=0.0`) khớp tuyệt đối Greedy cả `token_ids`, `scores` (`atol=1e-5`), `attn_weights`; đóng băng `log_probs` câu đã `finished` | **PASS** |
| `test_trap_graph_beam_beats_greedy_and_length_penalty_and_step0_active1` | Bước 0 chạy đúng `num_active=1`, Beam (`beam_size=2`) vượt bẫy cục bộ của Greedy kèm đúng `attn_weights` nhánh thắng & kiểm tra Google NMT length penalty | **PASS** |
| `test_exact_max_len_boundary_fallback_and_attn_contract` | Ép không ra `<eos>` tại `max_len == model.max_len == 8`: không gọi `decode` dài `9`, fallback nhánh chạy tốt nhất, `attn_weights` shape `(8, S_i)`, tổng hàng `1.0` | **PASS** |
| `test_translate_dataloader_auto_dispatch_cpu_and_cuda` | Tự động điều phối Greedy & Beam cho Transformer trên CPU & CUDA không cần `decode_fn` | **PASS** |
| `test_real_val_batch_and_trainer_validate_integration_optional` | Tích hợp trực tiếp trên batch thật `val.en`/`val.vi` qua `translate_dataloader` và `Trainer.validate(max_batches=1)` | **PASS** |
| `test_suppress_unk_flag_for_transformer_greedy_beam_and_dataloader` | Xác nhận cờ `suppress_unk=True/False` hoạt động đồng nhất trên Greedy, Beam và `translate_dataloader` | **PASS** |
