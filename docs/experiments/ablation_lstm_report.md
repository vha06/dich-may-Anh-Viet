# Báo cáo Ablation Study & So sánh Log Huấn luyện — Seq2Seq BiLSTM + Attention (IWSLT'15 En–Vi)

> Tài liệu tổng hợp kết quả thực nghiệm có kiểm soát (Ablation Study) cho mô hình Baseline Seq2Seq BiLSTM + Luong Attention và 4 biến thể siêu tham số trên bộ dữ liệu IWSLT'15 Anh–Việt, bao gồm:
> 1. **Đánh giá chuẩn trên tập Test** (`tst2013`, 1,268 câu) bằng [`scripts/evaluate.py`](../../scripts/evaluate.py) (`beam_size = 4`, `length_penalty = 0.6`, Loss/PPL với `label_smoothing = 0.0`, SacreBLEU `tok:13a`).
> 2. **Đối sánh chi tiết log huấn luyện & Validation** (`tst2012`, 1,553 câu) qua 20 epoch (`beam_size = 5`, `length_penalty = 1.0`, Loss/PPL với `label_smoothing = 0.1`).

---

## 1. Tổng quan & Thiết lập Thử nghiệm

### 1.1. Dữ liệu & Tiền xử lý
- **Bộ dữ liệu**: IWSLT'15 En–Vi (`data/processed/`):
  - **Train**: `131,942` cặp câu (`train.en`, `train.vi`)
  - **Validation (`tst2012`)**: `1,553` cặp câu (`val.en`, `val.vi`)
  - **Test (`tst2013`)**: `1,268` cặp câu (`test.en`, `test.vi`, tổng `33,722` reference tokens theo SacreBLEU `13a`)
- **Tokenizer**: BPE riêng cho từng ngôn ngữ với `vocab_size = 8,000` (`data/tokenizer/bpe_en.json`, `data/tokenizer/bpe_vi.json`), `max_len = 128`, bật bucketing khi train (`use_bucketing: true`).

### 1.2. Kiến trúc, Quy trình Huấn luyện & Hệ quy chiếu Đánh giá
- **Kiến trúc gốc**:
  - Encoder: 2-layer Bidirectional LSTM (`embed_dim = 512`, `hidden_dim = 512`)
  - Decoder: 2-layer LSTM + Luong Attention (`general`) + Input Feeding + Residual Connection (`dropout = 0.3`)
- **Siêu tham số huấn luyện chung** (lưu nguyên vẹn trong `payload["config"]` của 5 checkpoint; lưu ý [`configs/baseline_lstm.yaml`](../../configs/baseline_lstm.yaml) trên nhánh `Hưng` đã được đồng bộ schema mới khi merge `origin/main`):
  - `seed = 42`, `epochs = 20`
  - `batch_size = 32` × `grad_accum_steps = 2` (effective batch size = `64`, `2,062` steps/epoch, tổng `41,240` steps)
  - Optimizer: AdamW (`lr = 0.001`, `weight_decay = 1e-4`), `grad_clip = 1.0`, `label_smoothing = 0.1`, AMP FP16
  - Scheduler: `MultiStepLR(milestones=[12, 16], gamma=0.5)`
  - Early Stopping: `patience = 5` (chọn checkpoint theo `val_bleu` cao nhất)
  - Teacher Forcing: giảm tuyến tính từ `1.0` (Epoch 1) xuống `0.8` (Epoch 20) khi train; khi `validate()` luôn dùng `TF = 1.0` và tắt Dropout
- **Hai chế độ đánh giá trong báo cáo**:
  - **Validation trong lúc train**: Beam Search (`beam_size = 5`, `length_penalty = 1.0`), Loss/PPL tính theo `label_smoothing = 0.1` (được ghi lại trong `runs/*/metrics.jsonl`).
  - **Test chuẩn sau khi merge pipeline chung**: Chạy [`scripts/evaluate.py`](../../scripts/evaluate.py) trên GPU (`cuda`), Beam Search (`beam_size = 4`, `length_penalty = 0.6`, `suppress_unk = False`), Loss/PPL tính không làm mượt nhãn (`ε = 0.0`), SacreBLEU signature `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` (lưu tại `outputs/eval_test_*.json`).

### 1.3. Danh sách 5 Thử nghiệm (1 Baseline + 4 Ablation)

Mỗi ablation chỉ thay đổi **đúng 1 nhóm siêu tham số** so với Baseline:

| Thử nghiệm | Thay đổi so với Baseline | Số tham số (Enc / Dec) | File Config | Checkpoint tốt nhất (Ep) |
| :--- | :--- | :---: | :--- | :--- |
| **Baseline** | `embed/hidden=512`, `dropout=0.3`, `lr=1e-3`, `TF: 1.0 → 0.8` | 26,313,536 (15.65M / 10.67M) | [`baseline_lstm.yaml`](../../configs/baseline_lstm.yaml) | `checkpoints/baseline_lstm_best.pt` (Ep 20) |
| **LR = 5e-4** | `lr`: `0.001` → **`0.0005`** | 26,313,536 (15.65M / 10.67M) | [`lstm_lr5e4.yaml`](../../configs/ablation/lstm_lr5e4.yaml) | `checkpoints/ablation_lstm_lr5e4_best.pt` (Ep 18) |
| **Dropout = 0.1** | `dropout`: `0.3` → **`0.1`** | 26,313,536 (15.65M / 10.67M) | [`lstm_dropout01.yaml`](../../configs/ablation/lstm_dropout01.yaml) | `checkpoints/ablation_lstm_dropout01_best.pt` (Ep 16) |
| **Hidden = 256** | `embed_dim` & `hidden_dim`: `512` → **`256`** | **8,638,784** (4.94M / 3.70M) | [`lstm_hidden256.yaml`](../../configs/ablation/lstm_hidden256.yaml) | `checkpoints/ablation_lstm_hidden256_best.pt` (Ep 19) |
| **TF = 0.5** | `teacher_forcing`: `1.0 → 0.8` → cố định **`0.5`** | 26,313,536 (15.65M / 10.67M) | [`lstm_tf05.yaml`](../../configs/ablation/lstm_tf05.yaml) | `checkpoints/ablation_lstm_tf05_best.pt` (Ep 18) |

> **Lưu ý kỹ thuật về file log `runs/baseline_lstm/metrics.jsonl`:**
> Do trainer cũ mở `metrics.jsonl` ở chế độ append (`"a"`), file `runs/baseline_lstm/metrics.jsonl` hiện chứa **62 dòng** từ 3 lần chạy nối tiếp:
> - **Dòng 1–22 (24/11)**: cấu hình cũ (`embed_dim=256`, `tf=0.5`, `batch_size=64`, ReduceLROnPlateau) — best `21.35`.
> - **Dòng 23–42 (26/11)**: cấu hình trung gian (`embed_dim=512`, Input Feeding + Residual + ReduceLROnPlateau) — best `24.86`.
> - **Dòng 43–62 (28/11, W&B `run-20261128_112757-no2q2a5i`)**: bản Baseline cuối cùng khớp với `checkpoints/baseline_lstm_best.pt` — best **`25.15`**.
>
> Mọi số liệu phân tích log 20 epoch ở Mục 2.3 và Mục 3 đều lấy đúng **20 epoch sạch của lần chạy cuối** (dòng 43–62).

---

## 2. Bảng Tổng hợp Kết quả (Test Chuẩn & Validation)

### 2.1. Kết quả Chuẩn trên Tập Test (`tst2013`, 1,268 câu — `beam_size=4, length_penalty=0.6`, PPL `ε=0`)

| Mô hình | Best Ep | Test BLEU | Δ BLEU vs Base | P1 / P2 / P3 / P4 | BP (`sys / ref`) | Test Loss (`ε=0`) | Test PPL (`ε=0`) | Tốc độ giải mã (GPU) | File kết quả |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LR = 5e-4** | 18 | **27.48** | **+0.29** | **62.17 / 36.20 / 22.03 / 13.74** | 0.9567 (0.9576) | 2.4070 | 11.10 | **29.95s (42.34 câu/s)** | [`eval_test_ablation_lr5e4.json`](../../outputs/eval_test_ablation_lr5e4.json) |
| **Baseline** | 20 | **27.19** | 0.00 | 61.87 / 35.84 / 21.69 / 13.39 | 0.9598 (0.9606) | **2.3850** | **10.86** | 30.69s (41.32 câu/s) | [`eval_test_baseline_lstm.json`](../../outputs/eval_test_baseline_lstm.json) |
| **Dropout = 0.1** | 16 | 26.74 | -0.45 | 60.96 / 34.91 / 21.20 / 13.22 | **0.9622** (0.9629) | 2.4639 | 11.75 | 31.48s (40.28 câu/s) | [`eval_test_ablation_dropout01.json`](../../outputs/eval_test_ablation_dropout01.json) |
| **Hidden = 256** | 19 | 26.17 | -1.02 | 61.29 / 34.99 / 21.12 / 13.03 | 0.9440 (0.9456) | 2.5035 | 12.22 | 32.35s (39.20 câu/s) | [`eval_test_ablation_hidden256.json`](../../outputs/eval_test_ablation_hidden256.json) |
| **TF = 0.5** | 18 | 25.12 | **-2.07** | 59.98 / 33.78 / 19.70 / 11.72 | 0.9603 (0.9611) | 2.6918 | 14.76 | 34.93s (36.30 câu/s) | [`eval_test_ablation_tf05.json`](../../outputs/eval_test_ablation_tf05.json) |

*Độ dài bản dịch thực tế (`sys_len` so với `ref_len = 33,722`): `dropout01` (`32,470`), `tf05` (`32,410`), `baseline` (`32,392`), `lr5e4` (`32,291`), `hidden256` (`31,886`).*

### 2.2. Phân tích Test BLEU theo Nhóm Độ dài Câu nguồn

| Nhóm độ dài (số từ nguồn) | Số câu (Tỷ lệ) | Baseline (BP) | LR = 5e-4 (BP) | Dropout = 0.1 (BP) | Hidden = 256 (BP) | TF = 0.5 (BP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1–10 từ** | 292 (23.03%) | 28.36 (0.9538) | **29.42** (0.9609) | 27.09 (0.9661) | 27.77 (0.9466) | 26.05 (0.9687) |
| **11–20 từ** | 445 (35.09%) | 27.72 (0.9388) | **28.23** (0.9308) | 27.98 (0.9503) | 27.29 (0.9381) | 27.12 (0.9434) |
| **21–35 từ** | 363 (28.63%) | **27.28** (0.9704) | **27.28** (0.9687) | 26.55 (0.9783) | 25.79 (0.9517) | 24.42 (0.9694) |
| **>35 từ** | 168 (13.25%) | 26.42 (0.9663) | **26.71** (0.9628) | 25.89 (0.9516) | 25.36 (0.9392) | 24.11 (0.9613) |

**Nhận xét nhanh theo độ dài:**
- **`lr5e4` dẫn đầu hoặc đồng hạng nhất ở cả 4 nhóm độ dài**, đặc biệt vượt Baseline **`+1.06` BLEU** ở nhóm câu ngắn `1–10` từ (`29.42` vs `28.36`) và **`+0.51` BLEU** ở nhóm `11–20` từ (`28.23` vs `27.72`).
- Tất cả 5 mô hình đều giảm dần điểm BLEU ở câu dài `>35` từ, trong đó **`tf05` sụt nặng nhất** ở nhóm `21–35` từ (`24.42`, `-2.86` vs Baseline) và `>35` từ (`24.11`, `-2.31` vs Baseline), phản ánh hạn chế truyền ngữ cảnh xa khi decoder thiếu ổn định từ giai đoạn đầu.
- **`hidden256`** giữ khoảng cách khá hẹp ở câu ngắn (`-0.59` trên `1–10` từ, `-0.43` trên `11–20` từ) nhưng **tụt rõ ở câu trung bình–dài (`-1.49` trên `21–35` từ)** kèm `BP` thấp nhất ở 3/4 nhóm.

### 2.3. Đối sánh với Kết quả Validation & Chi phí Huấn luyện (`tst2012`, 1,553 câu — `beam_size=5, α=1.0`, Loss `ε=0.1`)

| Mô hình | Test BLEU | Best Val BLEU (Ep) | Δ Val vs Base | Best Val Loss / PPL `ε=0.1` (Ep) | Ep 20 Train Loss (PPL) | Ep 20 Val Loss (PPL) | Gap Ep 20 (`Val − Train`) | Epoch lập đỉnh | Peak VRAM | Tổng thời gian (TB/ep = Tr + Val) | Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LR = 5e-4** | **27.48** | **25.17** (18) | **+0.02** | 3.4855 / 32.64 (18) | 3.3064 (27.29) | 3.4860 (32.66) | +0.1796 | 15/20 | 2,350.0 MB | 202.53 phút (607.6s = 594.5s + 13.1s) | 302 MB |
| **Baseline** | 27.19 | **25.15** (20) | 0.00 | **3.4692 / 32.11** (18) | 3.2242 (25.13) | 3.4875 (32.70) | +0.2633 | **18/20** | 2,350.0 MB | 202.34 phút (607.0s = 594.2s + 12.8s) | 302 MB |
| **Dropout = 0.1** | 26.74 | 24.51 (16) | -0.64 | 3.5659 / 35.37 (13) | **2.5472 (12.77)** | 3.6193 (37.31) | **+1.0721** | 14/20 | 2,350.0 MB | 200.60 phút (601.8s = 588.8s + 13.0s) | 302 MB |
| **Hidden = 256** | 26.17 | 24.34 (19) | -0.81 | 3.5394 / 34.45 (20) | 3.6235 (37.47) | 3.5394 (34.45) | -0.0841 | 15/20 | **1,001.1 MB** | **141.10 phút** (423.3s = 414.1s + 9.2s) | **99 MB** |
| **TF = 0.5** | 25.12 | 22.84 (18) | **-2.31** | 3.6955 / 40.27 (20) | 3.7591 (42.91) | 3.6955 (40.27) | -0.0636 | 17/20 | 2,350.2 MB | 205.38 phút (616.1s = 603.2s + 12.9s) | 302 MB |

*Ghi chú về chênh lệch thang đo giữa Test và Validation:*
1. **Test BLEU cao hơn Val BLEU khoảng `2.0–2.3` điểm** trên cả 5 mô hình (`27.19` vs `25.15`, `27.48` vs `25.17`, v.v.), phản ánh khác biệt phân bố giữa `tst2013` và `tst2012` kết hợp với thiết lập giải mã chuẩn `beam_size=4, α=0.6`.
2. **Test PPL (`10.86–14.76`) thấp hơn nhiều so với Val PPL (`32.11–40.27`)** vì lúc train/val dùng `label_smoothing = 0.1` (cộng thêm entropy sàn vào Cross-Entropy loss), còn `scripts/evaluate.py` tính unsmoothed Cross-Entropy (`label_smoothing = 0.0`) theo chuẩn báo cáo.
3. Cả 5 run đều hoàn tất đủ 20/20 epoch; chưa có run nào dừng sớm (`early_stopping_counter` cuối cùng: Baseline `0`, Hidden256 `1`, LR5e4 `2`, TF05 `2`, Dropout01 `4/5`).

---

## 3. So sánh Chi tiết Log Huấn luyện theo Epoch (Epoch 1 → 20)

### 3.1. Val BLEU theo Epoch

| Epoch | LR (Base / lr5e4) | Baseline | LR = 5e-4 | Dropout = 0.1 | Hidden = 256 | TF = 0.5 | Ghi chú diễn biến |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `1e-3 / 5e-4` | 14.43 | 14.62 | **16.20** | 12.89 | 11.07 | `dropout01` dẫn đầu sớm (+1.77 vs Baseline) |
| 2 | `1e-3 / 5e-4` | 18.17 | 18.12 | **19.44** | 16.21 | 14.26 | |
| 3 | `1e-3 / 5e-4` | 19.97 | 19.62 | **20.92** | 18.18 | 15.89 | |
| 4 | `1e-3 / 5e-4` | 20.95 | 20.80 | **21.98** | 19.41 | 17.33 | |
| 5 | `1e-3 / 5e-4` | 22.03 | 22.07 | **22.75** | 20.58 | 17.95 | |
| 6 | `1e-3 / 5e-4` | 22.02 | 21.91 | **22.79** | 20.58 | 18.43 | |
| 7 | `1e-3 / 5e-4` | 22.27 | 22.32 | **23.10** | 21.51 | 19.27 | |
| 8 | `1e-3 / 5e-4` | 22.84 | 22.74 | **23.21** | 21.92 | 19.34 | |
| 9 | `1e-3 / 5e-4` | 23.18 | 23.22 | **23.55** | 21.92 | 20.17 | Epoch cuối cùng `dropout01` dẫn đầu |
| 10 | `1e-3 / 5e-4` | 23.28 | **23.81** | 23.36 | 22.43 | 19.79 | `lr5e4` vượt lên dẫn đầu |
| 11 | `1e-3 / 5e-4` | 23.64 | **24.12** | 23.59 | 23.09 | 20.24 | Baseline cũng vượt `dropout01` |
| 12 | `1e-3 / 5e-4` | **23.97** | 23.95 | 23.45 | 22.80 | 20.49 | Trước mốc giảm LR #1 |
| **13** | **`5e-4 / 2.5e-4`** | 24.45 | **24.61** | 23.98 | 23.42 | 21.68 | **Giảm LR ×0.5 (#1):** cả 5 run tăng vọt |
| 14 | `5e-4 / 2.5e-4` | 24.53 | **24.79** | 24.11 | 23.75 | 22.07 | |
| 15 | `5e-4 / 2.5e-4` | 24.67 | **24.95** | 24.13 | 24.03 | 22.17 | |
| 16 | `5e-4 / 2.5e-4` | 24.82 | **24.99** | *24.51* (Best) | 23.96 | 22.23 | `dropout01` đạt đỉnh rồi suy giảm dần |
| **17** | **`2.5e-4 / 1.25e-4`** | **25.00** | 24.87 | 24.43 | 24.07 | 22.63 | **Giảm LR ×0.5 (#2):** Baseline cán mốc 25 |
| 18 | `2.5e-4 / 1.25e-4` | 25.02 | ***25.17*** (Best) | 24.22 | 24.12 | *22.84* (Best) | `lr5e4` & `tf05` đạt đỉnh |
| 19 | `2.5e-4 / 1.25e-4` | **24.94** | 24.93 | 24.14 | *24.34* (Best) | 22.60 | `hidden256` đạt đỉnh |
| 20 | `2.5e-4 / 1.25e-4` | ***25.15*** (Best) | 25.08 | 24.10 | 24.24 | 22.54 | Baseline lập đỉnh mới ở epoch cuối |

### 3.2. Val Loss theo Epoch

| Epoch | Baseline | LR = 5e-4 | Dropout = 0.1 | Hidden = 256 | TF = 0.5 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 4.3430 | 4.3975 | **4.1342** | 4.6137 | 4.7096 |
| 2 | 4.0373 | 4.0923 | **3.8833** | 4.2861 | 4.3827 |
| 3 | 3.8954 | 3.9541 | **3.7711** | 4.1193 | 4.2650 |
| 4 | 3.8287 | 3.8543 | **3.7151** | 4.0068 | 4.1293 |
| 5 | 3.7588 | 3.7594 | **3.6617** | 3.9133 | 4.0647 |
| 6 | 3.7338 | 3.7318 | **3.6390** | 3.8622 | 4.0226 |
| 7 | 3.6863 | 3.7076 | **3.6258** | 3.8154 | 3.9776 |
| 8 | 3.6582 | 3.6665 | **3.6222** | 3.7743 | 3.9683 |
| 9 | 3.6144 | 3.6343 | **3.6131** | 3.7322 | 3.8857 |
| 10 | **3.6161** | 3.6194 | 3.6252 | 3.7116 | 3.8827 |
| 11 | 3.5988 | **3.5931** | 3.6094 | 3.6726 | 3.8542 |
| 12 | **3.5801** | 3.5823 | 3.5966 | 3.6569 | 3.8368 |
| 13 | **3.5214** | 3.5424 | *3.5659* (Min) | 3.6010 | 3.7670 |
| 14 | **3.5008** | 3.5163 | 3.5767 | 3.5890 | 3.7548 |
| 15 | **3.5089** | 3.5093 | 3.5844 | 3.5787 | 3.7474 |
| 16 | **3.4887** | 3.5064 | 3.6014 | 3.5639 | 3.7326 |
| 17 | **3.4760** | 3.4909 | 3.5925 | 3.5492 | 3.7035 |
| 18 | ***3.4692*** (Min) | *3.4855* (Min) | 3.5978 | 3.5450 | 3.6977 |
| 19 | **3.4821** | 3.4962 | 3.6100 | 3.5441 | 3.7014 |
| 20 | 3.4875 | **3.4860** | 3.6193 | *3.5394* (Min) | *3.6955* (Min) |

### 3.3. Train Loss & Khoảng cách Tổng quát hóa (`Gap = Val Loss − Train Loss`)

| Epoch | Baseline (Train / Gap) | LR = 5e-4 (Train / Gap) | Dropout = 0.1 (Train / Gap) | Hidden = 256 (Train / Gap) | TF = 0.5 (Train / Gap) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 4.9571 (`-0.6141`) | 5.0840 (`-0.6865`) | 4.5416 (`-0.4074`) | 5.3004 (`-0.6867`) | 5.7402 (`-1.0306`) |
| 2 | 4.1997 (`-0.1624`) | 4.2840 (`-0.1917`) | 3.7581 (`+0.1252`) | 4.5508 (`-0.2647`) | 5.0624 (`-0.6797`) |
| 3 | 3.9566 (`-0.0612`) | 4.0318 (`-0.0777`) | 3.5064 (`+0.2647`) | 4.3012 (`-0.1819`) | 4.8160 (`-0.5510`) |
| 4 | 3.8139 (`+0.0148`) | 3.8824 (`-0.0281`) | 3.3565 (`+0.3586`) | 4.1503 (`-0.1435`) | 4.6649 (`-0.5356`) |
| 5 | 3.7158 (`+0.0430`) | 3.7783 (`-0.0189`) | 3.2519 (`+0.4098`) | 4.0429 (`-0.1296`) | 4.5469 (`-0.4822`) |
| 6 | 3.6464 (`+0.0874`) | 3.7056 (`+0.0262`) | 3.1746 (`+0.4644`) | 3.9673 (`-0.1051`) | 4.4462 (`-0.4236`) |
| 7 | 3.5905 (`+0.0958`) | 3.6462 (`+0.0614`) | 3.1120 (`+0.5138`) | 3.9076 (`-0.0922`) | 4.3777 (`-0.4001`) |
| 8 | 3.5470 (`+0.1112`) | 3.5989 (`+0.0676`) | 3.0578 (`+0.5644`) | 3.8591 (`-0.0848`) | 4.3094 (`-0.3411`) |
| 9 | 3.5106 (`+0.1038`) | 3.5628 (`+0.0715`) | 3.0143 (`+0.5988`) | 3.8206 (`-0.0884`) | 4.2474 (`-0.3617`) |
| 10 | 3.4761 (`+0.1400`) | 3.5242 (`+0.0952`) | 2.9717 (`+0.6535`) | 3.7833 (`-0.0717`) | 4.1951 (`-0.3124`) |
| 11 | 3.4528 (`+0.1460`) | 3.4998 (`+0.0933`) | 2.9411 (`+0.6683`) | 3.7613 (`-0.0887`) | 4.1534 (`-0.2992`) |
| 12 | 3.4315 (`+0.1486`) | 3.4781 (`+0.1042`) | 2.9114 (`+0.6852`) | 3.7409 (`-0.0840`) | 4.1043 (`-0.2675`) |
| 13 | 3.3313 (`+0.1901`) | 3.3877 (`+0.1547`) | 2.7612 (`+0.8047`) | 3.6656 (`-0.0646`) | 3.9919 (`-0.2249`) |
| 14 | 3.3032 (`+0.1976`) | 3.3642 (`+0.1521`) | 2.7070 (`+0.8697`) | 3.6497 (`-0.0607`) | 3.9484 (`-0.1936`) |
| 15 | 3.2887 (`+0.2202`) | 3.3529 (`+0.1564`) | 2.6807 (`+0.9037`) | 3.6441 (`-0.0654`) | 3.9090 (`-0.1616`) |
| 16 | 3.2759 (`+0.2128`) | 3.3427 (`+0.1637`) | 2.6590 (`+0.9424`) | 3.6398 (`-0.0759`) | 3.8830 (`-0.1504`) |
| 17 | 3.2347 (`+0.2413`) | 3.3075 (`+0.1834`) | 2.5875 (`+1.0050`) | 3.6140 (`-0.0648`) | 3.8199 (`-0.1164`) |
| 18 | 3.2265 (`+0.2427`) | 3.3026 (`+0.1829`) | 2.5643 (`+1.0335`) | 3.6146 (`-0.0696`) | 3.7976 (`-0.0999`) |
| 19 | 3.2230 (`+0.2591`) | 3.3009 (`+0.1953`) | 2.5517 (`+1.0583`) | 3.6153 (`-0.0712`) | 3.7719 (`-0.0705`) |
| 20 | 3.2242 (`+0.2633`) | 3.3064 (`+0.1796`) | **2.5472** (**`+1.0721`**) | 3.6235 (`-0.0841`) | 3.7591 (`-0.0636`) |

### 3.4. Tác động tại 2 Mốc giảm Learning Rate (`MultiStepLR`, ×0.5)

| Mô hình | Mốc 1 (Ep 12 → 13): LR / Δ BLEU / Δ Val Loss | Mốc 2 (Ep 16 → 17): LR / Δ BLEU / Δ Val Loss | Nhận xét |
| :--- | :---: | :---: | :--- |
| **Baseline** | `1e-3 → 5e-4` / `+0.48` / `-0.0587` | `5e-4 → 2.5e-4` / `+0.18` / `-0.0127` | Hưởng lợi ổn định ở cả 2 mốc |
| **LR = 5e-4** | `5e-4 → 2.5e-4` / `+0.66` / `-0.0399` | `2.5e-4 → 1.25e-4` / `-0.12` / `-0.0155` | Mốc 1 bứt phá mạnh; mốc 2 dao động nhẹ rồi đạt đỉnh Ep 18 (`25.17`) |
| **Dropout = 0.1** | `1e-3 → 5e-4` / `+0.53` / `-0.0307` | `5e-4 → 2.5e-4` / `-0.08` / `-0.0089` | Mốc 1 đưa Val Loss xuống đáy `3.5659`, sau đó tiếp tục overfit |
| **Hidden = 256** | `1e-3 → 5e-4` / `+0.62` / `-0.0559` | `5e-4 → 2.5e-4` / `+0.11` / `-0.0147` | Cải thiện đều qua cả 2 mốc |
| **TF = 0.5** | `1e-3 → 5e-4` / **`+1.19` / `-0.0698`** | `5e-4 → 2.5e-4` / **`+0.40` / `-0.0291`** | Hưởng lợi lớn nhất vì gradient với TF=0.5 nhiễu ở `lr=1e-3` |

---

## 4. Phân tích Chuyên sâu từng Ablation

### 4.1. `ablation_lstm_lr5e4` (`lr = 5e-4` vs `1e-3`) — Vượt Baseline trên tập Test (`+0.29` BLEU)
- **Kết quả Test**: Đạt **`27.48` Test BLEU** (cao nhất trong cả 5 thử nghiệm, **vượt Baseline `+0.29` điểm**), dẫn đầu đồng đều cả 4 mức n-gram precision (`P1–P4 = 62.17 / 36.20 / 22.03 / 13.74`) và dẫn đầu/đồng hạng nhất ở tất cả các nhóm độ dài câu (nhất là câu `1–10` từ với `+1.06` BLEU).
- **Diễn biến huấn luyện**: 5 epoch đầu hội tụ chậm hơn Baseline đôi chút (`val_loss = 4.3975` vs `4.3430` ở Ep 1), nhưng bắt kịp ở Ep 6 và **dẫn trước về Val BLEU từ Ep 10 đến Ep 16** (`24.99` vs `24.82`). Khoảng cách tổng quát hóa ở Ep 20 (`+0.1796`) nhỏ hơn Baseline (`+0.2633`).
- **Điểm đáng chú ý**: Baseline vẫn giữ được **Test PPL (`ε=0`) tốt hơn** (`10.86` vs `11.10`) và Val Loss thấp hơn (`3.4692` vs `3.4855`), nhưng `lr = 5e-4` sinh chuỗi mượt và khớp cụm từ thực tế tốt hơn khi giải mã Beam Search (`beam=4, α=0.6`).

### 4.2. `ablation_lstm_dropout01` (`dropout = 0.1` vs `0.3`) — Overfitting rõ rệt làm giảm hiệu năng Test
- **Giai đoạn đầu (Ep 1–9)**: Do ít nhiễu điều chuẩn, mô hình học nhanh và dẫn đầu cả 5 run suốt 9 epoch đầu (`16.20` ở Ep 1; `23.55` ở Ep 9).
- **Giai đoạn sau (Ep 10–20)**: Quá khớp bộc lộ rõ: Train Loss tụt xuống `2.5472` (`Train PPL = 12.77`, bằng một nửa Baseline), Val Loss chạm đáy ở Ep 13 (`3.5659`) rồi tăng ngược lên `3.6193`, khoảng cách `Val − Train` phình lên **`+1.0721`** (gấp `4.07` lần Baseline), và Val BLEU giảm liên tiếp 4 epoch cuối (`24.51 → 24.10`, `es = 4/5`).
- **Kết quả Test**: Tại checkpoint Ep 16 (lưu trước khi tụt nặng ở Ep 17–20), mô hình đạt **`26.74` Test BLEU (`-0.45` vs Baseline)** và Test PPL tăng lên `11.75` (`+0.89`). Dù có `BP` cao nhất (`0.9622`), độ chính xác n-gram `P1–P3` đều kém hơn cả `hidden256` hoặc Baseline.
- **Kết luận**: `dropout = 0.3` là ngưỡng regularization cần thiết cho BiLSTM 26.3M tham số trên tập 132k câu.

### 4.3. `ablation_lstm_hidden256` (`embed/hidden = 256` vs `512`) — Gọn nhẹ vượt trội, hạn chế ở độ dài câu & BP
- **Đánh đổi hiệu năng / tài nguyên**: Giảm **67.2%** số tham số (`26.31M → 8.64M`), **57.4%** Peak VRAM (`2,350 MB → 1,001 MB`), **67.2%** kích thước checkpoint (`302 MB → 99 MB`) và **30.3%** thời gian train (`202.34 → 141.10` phút). Đổi lại, Test BLEU giảm **`-1.02` điểm** (`26.17` vs `27.19`) và Test PPL (`ε=0`) tăng lên `12.22` (`+1.36`).
- **Cơ chế sụt BLEU trên Test**:
  - Tuy `P1` (`61.29`) và `P2` (`34.99`) nhỉnh hơn `dropout01` (`60.96 / 34.91`), `hidden256` lại có **`BP` thấp nhất trong cả 5 run (`0.9440`, `sys_len = 31,886` vs `ref_len = 33,722`)** — bản dịch ngắn hơn tham chiếu ~5.4%, làm mất khoảng `0.4–0.5` điểm BLEU trực tiếp từ hệ số phạt độ dài.
  - Theo bucket độ dài, mô hình giữ được phong độ khá tốt ở câu `≤20` từ (`-0.59` và `-0.43`) nhưng yếu rõ ở câu `21–35` từ (`25.79`, `-1.49` vs Baseline).
- **Dấu hiệu dung lượng giới hạn**: `Val Loss < Train Loss` suốt 20 epoch (`gap = -0.0841`) và Val Loss vẫn đang giảm tại Ep 20 (`3.5394`). Nếu tối ưu tiếp cho cấu hình nhỏ này, có thể thử giảm `dropout` xuống `0.2` hoặc tăng `length_penalty` khi decode.

### 4.4. `ablation_lstm_tf05` (`TF = 0.5` cố định vs `1.0 → 0.8`) — Suy giảm nặng nhất trên cả Val lẫn Test
- **Kết quả Test & Val**: Kém nhất ở mọi chỉ số — Test BLEU **`25.12` (`-2.07` vs Baseline)**, Test PPL (`ε=0`) vọt lên **`14.76` (`+3.90` vs Baseline)**; Val BLEU `22.84` (`-2.31`).
- **Tổn thất nặng nhất ở cấu trúc dài**: Precision bậc cao giảm sâu (`P4: 11.72` vs `13.39`; `P3: 19.70` vs `21.69`) và nhóm câu `21–35` từ tụt tới **`-2.86` BLEU** (`24.42` vs `27.28`).
- **Nguyên nhân từ log**: Ép `TF = 0.5` ngay từ Epoch 1 khiến decoder nhận token tự sinh sai ngẫu nhiên ở giai đoạn đầu (`Ep 1 Train Loss = 5.7402`, `Val BLEU = 11.07`). Dù được hưởng lợi mạnh nhất khi giảm LR tại Ep 13 (`+1.19` BLEU), mô hình không thể san lấp khoảng cách hội tụ với Baseline.

---

## 5. Các Hiện tượng & Phát hiện Kỹ thuật từ Log & Đánh giá Test

1. **Train Loss nhích tăng nhẹ ở các epoch cuối (Ep 17–20)**:
   - Xuất hiện trên `baseline_lstm` (`3.2230 → 3.2242`), `lr5e4` (`3.3009 → 3.3064`) và `hidden256` (`3.6140 → 3.6235`).
   - Nguyên nhân trực tiếp từ lịch giảm tuyến tính `cur_tf`: ở Epoch 18–20, `teacher_forcing_ratio` tiếp tục hạ về `0.8000` đúng lúc learning rate đã giảm còn `2.5e-4` (hoặc `1.25e-4`), làm loss train khó hơn nhẹ dù chất lượng giải mã trên Val/Test vẫn cải thiện.
2. **Tại sao `Val Loss < Train Loss` ở `tf05` và `hidden256`?**
   - Không phải do tổng quát hóa tốt hơn, mà do quá trình `validate()` luôn dùng `TF = 1.0` và tắt Dropout (`model.eval()`), dễ hơn đáng kể so với điều kiện train (`TF = 0.5` hoặc `dropout = 0.3` trên mạng 8.64M tham số).
3. **Khác biệt giữa thứ hạng PPL và BLEU (Baseline vs `lr5e4`, và `dropout01` vs `hidden256`)**:
   - **`Baseline` vs `lr5e4`**: Baseline đạt phân phối xác suất token tốt hơn trên cả Val PPL (`32.11` vs `32.64`) lẫn Test PPL `ε=0` (`10.86` vs `11.10`), nhưng `lr5e4` lại đạt Test BLEU cao hơn (`27.48` vs `27.19`). Điều này cho thấy Cross-Entropy ở cấp từng token (với `TF = 1.0`) không đồng biến tuyệt đối với chất lượng chuỗi Beam Search (`beam = 4`).
   - **`dropout01` (Ep 16) vs `hidden256` (Ep 19)**: Trên Val Loss `ε=0.1` tại cuối Ep 20, `hidden256` (`3.5394`) tốt hơn `dropout01` (`3.6193`); nhưng khi lấy **best checkpoint** đánh giá không làm mượt nhãn trên tập Test (`ε=0`), `dropout01` Ep 16 đạt Test Loss/PPL (`2.4639 / 11.75`) và Test BLEU (`26.74`) đều tốt hơn `hidden256` (`2.5035 / 12.22`, BLEU `26.17`).
4. **Thứ tự độ nhạy siêu tham số** (nhất quán trên cả Val lẫn Test theo `|Δ BLEU|`):
   - **Trên Val (`tst2012`, `beam=5, α=1.0`)**:
     $$\text{Teacher Forcing } (-2.31) \;>\; \text{Hidden/Embed Dim } (-0.81) \;>\; \text{Dropout } (-0.64) \;>\; \text{Learning Rate } (+0.02)$$
   - **Trên Test (`tst2013`, `beam=4, α=0.6`)**:
     $$\text{Teacher Forcing } (-2.07) \;>\; \text{Hidden/Embed Dim } (-1.02) \;>\; \text{Dropout } (-0.45) \;>\; \text{Learning Rate } (+0.29)$$
5. **Tốc độ suy luận Beam Search trên tập Test**:
   - Toàn bộ 5 checkpoint chạy trên 1,268 câu chỉ mất `29.95s – 34.93s` (`36.30 – 42.34 câu/giây`). Đáng chú ý là `hidden256` (`39.20 câu/s`) không nhanh hơn `baseline` (`41.32 câu/s`) trong `scripts/evaluate.py` (không dùng bucketing, mỗi bước decode bị chi phối bởi overhead vòng lặp Python/step và độ dài câu sinh ra hơn là phép nhân ma trận), khác với lúc train có bucketing (`hidden256` nhanh hơn `-30.3%`).
6. **Trạng thái hoàn thiện pipeline**:
   - Khoảng trống về **đánh giá Test (`tst2013`)** và **Brevity Penalty (`BP`)** ở phiên bản báo cáo trước đã được hoàn tất đầy đủ qua [`scripts/evaluate.py`](../../scripts/evaluate.py). Điểm cần lưu ý duy nhất còn lại là file `runs/baseline_lstm/metrics.jsonl` vẫn chứa log nối tiếp của 3 lần chạy cũ ở dòng 1–42.

---

## 6. Khuyến nghị Bước tiếp theo

1. **Đưa cả `Baseline` (`27.19` Test BLEU, `10.86` PPL) và `ablation_lstm_lr5e4` (`27.48` Test BLEU, `11.10` PPL)** vào bảng đối sánh chuẩn với mô hình **Transformer** (cùng hệ quy chiếu `beam_size=4`, `length_penalty=0.6`, PPL `ε=0` trên `tst2013`).
2. **Phân tích lỗi định tính (`notebooks/02_error_analysis.ipynb`)** trực tiếp từ trường `translations` trong `outputs/eval_test_*.json`, tập trung vào nhóm câu `>35` từ (`24.11 – 26.71` BLEU) và hiện tượng dịch ngắn (`BP = 0.9440`) của `hidden256`.
3. **Nếu triển khai biến thể gọn nhẹ `hidden256`**, có thể thử tăng `length_penalty` (ví dụ `0.8 – 1.0`) khi suy luận để khắc phục tình trạng `BP = 0.9440`, hoặc fine-tune với `dropout = 0.2`.
