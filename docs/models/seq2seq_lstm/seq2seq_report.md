# Báo cáo Mô hình Tổng thể (`Seq2SeqLSTM`) — Đề tài 8: Dịch máy Anh–Việt (IWSLT'15 En–Vi)

> **Tài liệu lưu trữ:** Bản nháp kỹ thuật phục vụ soạn thảo Milestone Report (Tuần 3), Báo cáo cuối (Tuần 6) và ôn tập Vấn đáp cá nhân.  
> **Mã nguồn liên quan:** [`src/models/seq2seq_lstm/seq2seq.py`](../../../src/models/seq2seq_lstm/seq2seq.py), [`src/models/seq2seq_lstm/encoder.py`](../../../src/models/seq2seq_lstm/encoder.py), [`src/models/seq2seq_lstm/decoder.py`](../../../src/models/seq2seq_lstm/decoder.py), [`configs/baseline_lstm.yaml`](../../../configs/baseline_lstm.yaml)

---

## 1. Đặt vấn đề & Lý do thiết kế

File [`seq2seq.py`](../../../src/models/seq2seq_lstm/seq2seq.py) đóng vai trò lắp ráp hoàn chỉnh hai nửa `EncoderLSTM` và `DecoderLSTM` (kèm `LuongAttention`) thành mô hình baseline `Seq2SeqLSTM` cho pha huấn luyện.

Các vấn đề cốt lõi được giải quyết ở cấp độ lớp tổng hợp:
1. **Kết nối chiều tự động:** Tự động truyền `enc_dim=self.encoder.out_dim` (`1024` khi `bidirectional=True`) sang `DecoderLSTM`, đảm bảo đồng bộ cấu hình khi thay đổi siêu tham số hoặc tắt/bật hai chiều trong các thí nghiệm ablation.
2. **Xử lý Exposure Bias bằng Scheduled Teacher Forcing:** Nếu luôn dùng 100% nhãn thật (`teacher_forcing_ratio=1.0`) suốt quá trình train, mô hình sẽ lệ thuộc vào token đúng phía trước và dễ suy sụp khi tự sinh câu ở pha suy luận. `Seq2SeqLSTM.forward` hỗ trợ điều chỉnh `teacher_forcing_ratio` theo xác suất từng bước để pha trộn giữa token thật và token do mô hình tự dự đoán (`step_logits.argmax(dim=-1)`).
3. **Cung cấp Attention Map khi cần phân tích (`return_attention=True`):** Cho phép thu thập trọn vẹn ma trận trọng số $[B, L_{\text{tgt}}, L_{\text{src}}]$ phục vụ trực quan hóa gióng hàng từ Anh–Việt ở Tuần 5.

---

## 2. Tổng quan Kiến trúc & Luồng hoạt động

```mermaid
flowchart TD
    In["src (B, L_src), tgt_input (B, L_tgt), src_mask"] --> Enc["EncoderLSTM"]
    Enc --> EncOut["enc_outputs (B, L_src, 1024)"]
    Enc --> InitHC["(h, c) (2, B, 512)"]
    Tgt0["dec_token = tgt_input[:, 0] (<sos>)"] --> Loop["Vong lap t = 0 .. L_tgt - 1"]
    EncOut --> Loop
    InitHC --> Loop
    Loop --> Dec["DecoderLSTM step t -> step_logits, h, c, attn_w, attn_hidden"]
    Dec --> Store["Ghi logits[:, t] (va attentions[:, t] neu return_attention)"]
    Dec --> TF{"t + 1 < L_tgt: random() < teacher_forcing_ratio?"}
    TF -- "Co (Teacher Forcing)" --> NextGold["dec_token = tgt_input[:, t + 1]"]
    TF -- "Khong (Free Running)" --> NextPred["dec_token = step_logits.argmax(-1)"]
    NextGold --> Loop
    NextPred --> Loop
    Store --> Out["Tra ve logits (hoac logits, attentions)"]
```

---

## 3. Cơ chế hoạt động chi tiết

1. **Mã hóa 1 lần duy nhất cho cả câu nguồn:** `enc_outputs, (h, c) = self.encoder(src, src_mask)` chạy trước vòng lặp thời gian của Decoder.
2. **Cấp phát sẵn tensor đầu ra trên cùng thiết bị & dtype:**
   - `logits = enc_outputs.new_empty((batch_size, tgt_len, self.tgt_vocab_size))`
   - Khởi tạo bằng `new_empty` trên `enc_outputs` giúp tensor tự kế thừa đúng `device` và kiểu dữ liệu `float16`/`float32` của ngữ cảnh AMP autocast.
3. **Vòng lặp giải mã tuần tự theo thời gian (`t = 0 .. tgt_len - 1`):**
   - Khởi đầu từ `dec_token = tgt_input[:, 0]` (luôn là token `<sos>`) và `attn_hidden = None`.
   - Tại mỗi bước `t`, ghi `step_logits` vào `logits[:, t]`.
   - Nếu còn bước tiếp theo (`t + 1 < tgt_len`), quyết định đầu vào `t + 1`:
     - Khi `teacher_forcing_ratio >= 1.0`: luôn dùng `tgt_input[:, t + 1]` (không gọi `random.random()`).
     - Khi `0.0 < teacher_forcing_ratio < 1.0`: tung đồng xu xác suất ở cấp độ **từng bước thời gian** cho cả batch; trong cấu hình [`baseline_lstm.yaml`](../../../configs/baseline_lstm.yaml), `Trainer` giảm tuyến tính tỷ lệ này từ **`1.0` (Epoch 1) $\rightarrow$ `0.8` (Epoch 20)**.

---

## 4. Thông số cấu hình, Tham số & Đặc tả Kích thước Tensor

| Cấu hình mô hình (`baseline_lstm.yaml`) | Giá trị | Tổng tham số toàn mô hình | Giá trị |
| :--- | :---: | :--- | ---: |
| `src_vocab_size` / `tgt_vocab_size` | `8,000` / `8,000` | Encoder (`EncoderLSTM`) | 15,647,744 (59.5%) |
| `embed_dim` / `hidden_dim` | `512` / `512` | Decoder (`DecoderLSTM` + `LuongAttention`) | 10,665,792 (40.5%) |
| `num_layers` / `bidirectional` | `2` / `True` | **Tổng tham số trainable** | **26,313,536 (~26.31M)** |
| `input_feeding` / `residual` / `dropout` | `True` / `True` / `0.3` | **Dung lượng trọng số FP32** | **100.38 MB** |

| Tensor | Kích thước | Ghi chú |
| :--- | :---: | :--- |
| `src` | $[B, L_{\text{src}}]$ | Chuỗi nguồn tiếng Anh |
| `tgt_input` | $[B, L_{\text{tgt}}]$ | Chuỗi đích đã dịch chuyển (`<sos>, y_1, ..., y_T`) |
| `logits` | $[B, L_{\text{tgt}}, 8000]$ | Đầu ra dùng tính `TranslationLoss` với `tgt_output` |
| `attentions` *(tùy chọn)* | $[B, L_{\text{tgt}}, L_{\text{src}}]$ | Ma trận gióng hàng cho toàn câu |

---

## 5. Tác dụng, Ưu điểm & Giới hạn / Lưu ý kỹ thuật

- **Tác dụng:** Đóng gói sạch sẽ toàn bộ mô hình Seq2Seq LSTM baseline tương thích trực tiếp với `Trainer` (hỗ trợ tham số `teacher_forcing_ratio` mà `Trainer` tự phát hiện qua `inspect.signature`).
- **Ưu điểm:** Kiến trúc gọn (26.31M tham số), VRAM huấn luyện rất nhẹ (~**2.35 GB** ở `batch_size=32`, AMP FP16), đạt chất lượng baseline cao trên IWSLT'15 En–Vi.
- **Giới hạn & Lưu ý:**
  - `Seq2SeqLSTM.forward` chạy vòng lặp Python theo `tgt_len` nên tốc độ huấn luyện tuần tự chậm hơn kiến trúc song song như Transformer (~594s/epoch trên GPU cho 131,942 câu).
  - Trong `forward`, quyết định `random.random() < teacher_forcing_ratio` được áp dụng cho cả batch tại bước `t` (thay vì từng mẫu độc lập) để giữ đơn giản và nhanh cho GPU.
  - Suy luận Beam Search không gọi `forward()` mà gọi trực tiếp `model.encoder(...)` và từng bước `model.decoder(...)` thông qua `_beam_decode_batch` trong [`scripts/train.py`](../../../scripts/train.py).

---

## 6. Kết quả kiểm định & thực nghiệm

| Thử nghiệm / Chạy thực tế | Cấu hình | Val Loss tốt nhất | Val BLEU tốt nhất (SacreBLEU, `beam=5`) |
| :--- | :--- | :---: | :---: |
| **Kiểm thử forward (`cv-env`)** | `B=4, L_src=15, L_tgt=18` | — | `logits=(4, 18, 8000)`, `attns=(4, 18, 15)` |
| **Baseline sớm** (`metrics.jsonl` dòng 3–22) | Cấu hình đầu (20 epochs) | `5.8383` (E15) | `21.35` (E19) |
| **Run `ReduceLROnPlateau`** (dòng 23–42) | `patience=2, mode=max`, 20 epochs | `3.4986` (E20) | `24.86` (E20) |
| **Run `MultiStepLR` (hiện tại)** (dòng 43–62) | `milestones=[12, 16], gamma=0.5`, 20 epochs | **`3.4692`** (E18) | **`25.15`** (E20, `P=[58.43, 33.15, 19.57, 11.77]`) |

*(Lưu ý: Hiện đã có kết quả kiểm chuẩn trên tập `val` gồm 1,553 câu; kết quả trên tập `test` 1,268 câu sẽ được đo riêng qua script đánh giá cuối.)*

---

## 7. Hướng dẫn Tích hợp & Tái hiện

```python
import torch
from src.models.seq2seq_lstm import Seq2SeqLSTM

model = Seq2SeqLSTM(
    src_vocab_size=8000, tgt_vocab_size=8000,
    embed_dim=512, hidden_dim=512, num_layers=2,
    bidirectional=True, dropout=0.3, pad_id=0,
    input_feeding=True, residual=True,
)
src = torch.randint(4, 8000, (4, 15))
tgt_in = torch.randint(4, 8000, (4, 18))
logits, attns = model(src, tgt_in, src_mask=(src == 0), teacher_forcing_ratio=0.9, return_attention=True)
assert logits.shape == (4, 18, 8000) and attns.shape == (4, 18, 15)
```
