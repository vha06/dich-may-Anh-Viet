# Báo cáo Chẩn đoán Hiện tượng Post-LN Representation Collapse (`ha_transformer_small`) — Đề tài 8: Dịch máy Anh–Việt

> **Tài liệu nghiên cứu & dẫn chứng thực nghiệm:** Ghi nhận và phân tích toàn diện lần chạy huấn luyện **Transformer Small Post-LN (`norm_first=false`)** gặp hiện tượng **Sụp đổ Biểu diễn tầng sâu (*Representation / Rank Collapse*)**, giải thích cơ chế toán học gây kẹt ở `val_bleu = 5.53` và phương án khắc phục cho **Ablation Study (Tuần 4)**.  
> **Bản lưu trữ cục bộ (giữ nguyên hiện trạng đối chứng):**
> - Nhật ký huấn luyện: [`outputs/transformer_small_postln_collapse/history.json`](../../outputs/transformer_small_postln_collapse/history.json)
> - Trọng số đã lưu: [`checkpoints/transformer_small_postln_collapse/best_model.pt`](../../checkpoints/transformer_small_postln_collapse/best_model.pt) *(Epoch 8)* & [`last_model.pt`](../../checkpoints/transformer_small_postln_collapse/last_model.pt) *(Epoch 14)*

---

## 1. Bối cảnh & Cấu hình Huấn luyện Thử nghiệm

Cấu hình được lấy trực tiếp từ [`configs/transformer_small.yaml`](../../configs/transformer_small.yaml) và metadata lưu trong `best_model.pt`:

| Nhóm tham số | Giá trị thực tế | Ghi chú kỹ thuật |
| :--- | :--- | :--- |
| **Kiến trúc** | `d_model=256`, `num_heads=4`, `num_layers=4`, `d_ff=1024`, `dropout=0.2` | **`11,476,800` tham số** (`tie_output_projection=True`, `bias=True`) |
| **Chuẩn hóa** | **`norm_first = False` (Post-LN)** | `y = LayerNorm(x + Dropout(Sublayer(x)))` |
| **Dữ liệu & Batch** | IWSLT'15 En–Vi (`131,942` câu train, `1,553` câu val, BPE 8k) | `batch_size=64`, **`use_bucketing=True`** (`BucketBatchSampler` **đã bật**), `grad_accum_steps=1` (~1,500 tokens/step) |
| **Tối ưu hóa** | `Adam(betas=(0.9, 0.98), eps=1e-9, weight_decay=0.0)`, `grad_clip=1.0` | `label_smoothing=0.1`, AMP `torch.bfloat16` trên RTX 4060 (`2,272 MB VRAM`) |
| **Lịch LR (`Noam`)** | `d_model=256`, `warmup_steps=4000`, `factor=1.0` | Đỉnh LR tại step 4,000 (cuối Epoch 2): **`9.88e-4`** |

---

## 2. Diễn biến Huấn luyện (Epoch 1–14) & Đối chiếu với Baseline LSTM

Dữ liệu từ `history.json` (dừng bởi Early Stopping sau 14/30 epoch vì 6 epoch liên tiếp không vượt được Epoch 8):

| Epoch | Step | LR | `train_loss` | `val_loss` | `val_ppl` | `val_bleu` | `val_bp` | `val_time (s)` | Hiện tượng chính |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | 2,062 | `5.10e-4` | 6.3831 | 4.6366 | 103.19 | 2.21 | 1.0000 | 40.29 | Đang khởi động warmup |
| **2** | 4,124 | **`9.73e-4`** | 5.1394 | 4.1081 | 60.83 | 3.03 | 0.7634 | 13.10 | Vừa qua đỉnh warmup `4000` |
| **4** | 8,248 | `6.88e-4` | 4.6272 | 3.7224 | 41.36 | 4.76 | 0.8983 | 21.01 | Giảm loss chậm dần |
| **6** | 12,372 | `5.62e-4` | 4.4529 | 3.6066 | 36.84 | 5.30 | 0.9789 | 17.79 | Tiến gần ngưỡng trần LM |
| **8 ★** | 16,496 | `4.87e-4` | 4.3566 | 3.5371 | 34.37 | **5.53** | 0.9437 | 25.48 | **`best_model.pt` — đạt đỉnh BLEU rồi chững lại** |
| **9** | 18,558 | `4.59e-4` | 4.3211 | **3.5173** | **33.69** | 5.36 | 1.0000 | 35.37 | `val_loss` chạm đáy trước khi đảo chiều |
| **10** | 20,620 | `4.35e-4` | 4.2909 | 3.5326 | 34.21 | 5.22 | 1.0000 | 40.07 | `val_loss` bắt đầu tăng lại; câu sinh dài hơn |
| **11** | 22,682 | `4.15e-4` | 4.2628 | 3.7429 | 42.22 | 3.26 | 1.0000 | 41.97 | `val_loss` bật tăng mạnh, `val_bleu` rơi tự do |
| **12** | 24,744 | `3.97e-4` | 4.2382 | 4.0381 | 56.72 | 2.17 | 1.0000 | 42.26 | Phân kỳ hoàn toàn trên tập `val` |
| **14** | 28,868 | `3.68e-4` | 4.1953 | **4.1452** | **63.13** | **1.89** | 1.0000 | **42.48** | **Early Stopping (6/6)** — lặp từ / mất `<eos>` |
| *Đối chứng* | *Epoch 18* | *1e-3* | *2.1763* | *2.4938* | *12.11* | ***23.14*** | *0.9692* | *7.18* | **Baseline Seq2Seq LSTM (Luong General)** |

- **Dấu hiệu cảnh báo điển hình:** Dù `train_loss` vẫn giảm đơn điệu đều từ `6.38 -> 4.20`, `val_loss` kẹt quanh mức **`3.52`** (`ppl ≈ 34`) — trùng đúng mức Perplexity của một **mô hình ngôn ngữ tiếng Việt không điều kiện (*Unconditional LM*)** — rồi tăng vọt trở lại từ Epoch 11; `val_time_sec` cũng vọt từ `13.10s` lên `42.48s` vì Decoder mất khả năng dừng bằng `<eos>`.

---

## 3. Bằng chứng Định lượng & Định tính: Chuỗi Nhân quả Sụp đổ

```mermaid
flowchart TD
    CAUSE["Post-LN (norm_first=False) + Peak LR 9.88e-4<br/>+ Small Effective Batch (~1,500 tok/step) + Weight Decay 0.0"] --> OUTLIER["Kênh Outlier tại Encoder Layer 3<br/>dim 77 đạt -64.38 (h2_pre std = 4.35)<br/>fc2.weight absmax: 2.32 (E8) -> 3.68 (E14)"]
    OUTLIER --> SUPPRESS["LayerNorm Post-LN chia cho std bị chi phối bởi outlier<br/>-> bóp nghẹt 255 kênh ngữ nghĩa còn lại (std_across_dim = 0.0760)"]
    SUPPRESS --> COLLAPSE["Sụp đổ hạng Encoder (Rank Collapse)<br/>std_across_pos: 1.2319 (Emb) -> 0.0037 (Layer 3)<br/>Pairwise Cosine Similarity giữa các từ nguồn = 0.9972"]
    COLLAPSE --> BLIND["Cross-Attention mất hoàn toàn khả năng phân biệt vị trí<br/>k std_across_pos = 0.0068 | raw score std = 0.0431<br/>4/4 tầng Decoder Cross-Attn: Entropy = 4.634 vs Uniform = 4.635"]
    BLIND --> LM["Decoder thoái hóa thành Language Model tiếng Việt thuần túy<br/>Sinh câu đúng ngữ pháp Việt nhưng không liên quan câu nguồn Anh<br/>-> val_bleu kẹt tại 5.53 rồi sập về 1.89"]
```

### 3.1. Sụp đổ kích hoạt theo chiều sâu Encoder (đo trên `best_model.pt`, Epoch 8, batch `val`)

| Tầng Encoder | `std_across_pos` *(phân biệt giữa các từ)* | `std_across_dim` *(độ lớn đặc trưng)* | `h2_pre_std` *(trước Post-LN FFN)* | Trạng thái |
| :--- | :---: | :---: | :---: | :--- |
| Sau `ScaledEmbedding + PE` | **1.2319** | 1.2107 | — | Biểu diễn giàu thông tin từng từ |
| `EncoderLayer 0` | 0.5705 | 0.6506 | 2.2781 | Bình thường |
| `EncoderLayer 1` | 0.4083 | 0.8422 | 1.2837 | Bình thường |
| `EncoderLayer 2` | 0.1873 | 0.9383 | 1.0679 | Bắt đầu suy giảm phân biệt vị trí |
| **`EncoderLayer 3` (cuối)** | **`0.0037`** *(giảm ~333×)* | **`0.0760`** | **`4.3482`** *(outlier `-64.38`)* | **Sụp đổ hoàn toàn (`cos_sim = 0.9972`)** |

- **Bằng chứng kênh Outlier tại `EncoderLayer 3`:** Vector tiền chuẩn hóa `h2_pre[0, 0]` chứa một chiều đơn lẻ **`dim 77 = -64.3838`** (tiếp theo là `dim 84 = +16.863`, `dim 165 = -13.573`). Trong khi đó, hệ số tỷ lệ $\gamma$ của `LayerNorm` ở đúng kênh outlier bị giảm xuống **`norm.weight[77] = 0.0559`**, còn toàn bộ 255 chiều mang thông tin từ vựng bị phép chia phương sai chung triệt tiêu về xấp xỉ `0.0037` khác biệt giữa các token!
- **Xu hướng phình trọng số khi tiếp tục train (`Epoch 8 -> Epoch 14`):**
  - `encoder.layers.3.ffn.fc2.weight`: `absmax` tăng từ `2.319` $\rightarrow$ **`3.677`** (`norm`: `33.78` $\rightarrow$ `38.45`).
  - `output_projection.bias`: `norm` tăng từ `88.80` $\rightarrow$ **`114.32`** (`absmax`: `4.06` $\rightarrow$ `4.53`).

### 3.2. Cross-Attention Entropy & Bản dịch Mẫu

- **Đo Entropy trên câu dài `S = 103` token (`T = 106`, mức phân phối đều lý thuyết $\ln(103) = \mathbf{4.635}$):**
  - `encoder_self` (4 tầng): `[2.430, 4.114, 3.709, 4.148]`
  - `decoder_self` (4 tầng): `[0.045, 2.902, 2.784, 1.874]` *(Decoder Self-Attention vẫn hoạt động bình thường như một LM!)*
  - **`decoder_cross` (4 tầng): `[4.634, 4.634, 4.634, 4.634]`** — trùng khớp với phân phối đều tuyệt đối $1/S$ vì độ lệch chuẩn giữa các Key nguồn chỉ còn `k std_across_pos = 0.0068`, tạo ra `raw score std = 0.0431`.
- **5 ví dụ dịch Greedy từ `best_model.pt` trên tập `val`:**
  1. **SRC:** `This is not a finished story .` | **REF:** `Câu chuyện này chưa kết thúc .`  
     $\rightarrow$ **PRED:** `Đây là câu chuyện không phải là một câu chuyện .` *(Entropy = `2.197` / Uniform `2.197`)*
  2. **SRC:** `It is a jigsaw puzzle still being put together .` | **REF:** `Nó là một trò chơi ghép hình vẫn đang được xếp .`  
     $\rightarrow$ **PRED:** `Nó có thể là một con mắt rất khó khăn .` *(Entropy = `2.639` / Uniform `2.639`)*
  3. **SRC:** `Let me tell you about some of the pieces .` | **REF:** `Hãy để tôi kể cho các bạn về vài mảnh ghép nhé .`  
     $\rightarrow$ **PRED:** `Để tôi cho các bạn xem một vài ví dụ .` *(Entropy = `2.485` / Uniform `2.485`)*
  4. **SRC:** `Imagine the first piece : a man burning his life 's work .`  
     $\rightarrow$ **PRED:** `Hãy tưởng tượng một người bạn sống sót . Hãy thử một lần đầu tiên .` *(Entropy = `2.708` / Uniform `2.708`)*

---

## 4. Phân tích Nguyên nhân & Cơ chế Lý thuyết

1. **Bất ổn nội tại của Post-LN Transformer (Xiong et al., ICML 2020 — *On Layer Normalization in the Transformer Architecture*):**
   - Trong Post-LN, mỗi phép `LayerNorm` nằm **trực tiếp trên trục residual chính** và không dùng `final_norm`. Các gradient ở tầng gần đầu ra lớn hơn nhiều tầng sâu và đi qua phép nhân Jacobian của chuỗi `LayerNorm`, khiến mô hình cực kỳ nhạy với learning rate cao sau giai đoạn warmup và dễ rơi vào bẫy hội tụ kênh outlier ở tầng Encoder cuối.
2. **Đỉnh LR quá lớn (`9.88e-4`) so với Batch Size hiệu dụng (`~1,500` tokens/step):**
   - Bài báo Vaswani et al. (2017) dùng `Noam(factor=1.0)` với batch **`~25,000` token/step** (phương sai gradient nhỏ hơn ~16×). Khi áp dụng nguyên `factor=1.0` lên `batch_size=64, grad_accum_steps=1`, bước nhảy Adam ở vùng đỉnh warmup `lr ≈ 9.88e-4` đẩy `EncoderLayer 3` vượt ngưỡng ổn định Post-LN.
3. **Tương tác phụ với `BucketBatchSampler` & `weight_decay=0.0`:**
   - Đã kiểm chứng `BucketBatchSampler` hoạt động hoàn toàn đúng logic (không có lỗi padding/mask); tuy nhiên khi `grad_accum_steps=1`, sự chênh lệch số lượng token giữa bucket toàn câu ngắn (~500 token) và bucket toàn câu dài (~5,000 token) khiến độ lớn gradient biến động mạnh giữa các step liên tiếp; đồng thời `weight_decay=0.0` không kìm được kênh outlier `fc2` tăng biên độ không giới hạn.

---

## 5. Phương án Khắc phục & Giá trị Học thuật cho Báo cáo Tuần 4

- **Hai cấu hình khắc phục đề xuất chạy đối chứng tiếp theo:**
  1. **Post-LN ổn định (`norm_first: false`):** Hạ `scheduler_params.factor: 0.5` (đỉnh `~4.94e-4`), bật `grad_accum_steps: 2` *(hoặc `4`)* để tăng batch hiệu dụng lên `128–256` câu và san đều phương sai giữa các bucket, kèm `weight_decay: 1.0e-4`.
  2. **Pre-LN (`norm_first: true`):** Giữ đường residual tắt hoàn toàn sạch, đặt thêm `final_norm` cuối Encoder & Decoder (đã cài sẵn trong [`transformer.py`](../../src/models/transformer/transformer.py)), kết hợp `grad_accum_steps: 2`, `warmup_steps: 2000`, `weight_decay: 1.0e-4`.
- **Bộ chỉ số chẩn đoán sớm ngay sau Epoch 1–2:** Theo dõi đồng thời `val_bleu > 8.0` ở Epoch 1–2, `enc_out pairwise cosine similarity < 0.7`, và `decoder_cross entropy` giảm rõ rệt dưới mức $\ln(S)$ (phân phối chú ý có đỉnh nhọn theo từng từ nguồn thay vì phẳng lì).
