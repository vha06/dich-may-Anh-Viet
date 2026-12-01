# Báo cáo Ablation Study & So sánh Log Huấn luyện — Seq2Seq BiLSTM + Attention (IWSLT'15 En–Vi)

> Tài liệu tổng hợp kết quả thực nghiệm có kiểm soát (Ablation Study) và đối sánh chi tiết log huấn luyện qua 20 epoch giữa mô hình Baseline Seq2Seq BiLSTM + Luong Attention và 4 biến thể siêu tham số trên tập dữ liệu IWSLT'15 Anh–Việt.

---

## 1. Tổng quan & Thiết lập Thử nghiệm

### 1.1. Dữ liệu & Tiền xử lý
- **Bộ dữ liệu**: IWSLT'15 En–Vi (`data/processed/`):
  - **Train**: `131,942` cặp câu (`train.en`, `train.vi`)
  - **Validation**: `1,553` cặp câu (`val.en`, `val.vi`)
  - **Test**: `1,268` cặp câu (`test.en`, `test.vi`)
- **Tokenizer**: BPE riêng cho từng ngôn ngữ với `vocab_size = 8,000` (`data/tokenizer/bpe_en.json`, `data/tokenizer/bpe_vi.json`), `max_len = 128`, bật bucketing cho tập train (`use_bucketing: true`).

### 1.2. Kiến trúc & Siêu tham số Dùng chung
- **Kiến trúc gốc** ([`configs/baseline_lstm.yaml`](../../configs/baseline_lstm.yaml)):
  - Encoder: 2-layer Bidirectional LSTM (`embed_dim = 512`, `hidden_dim = 512`)
  - Decoder: 2-layer LSTM + Luong Attention + Input Feeding + Residual Connection (`dropout = 0.3`)
- **Cấu hình huấn luyện**:
  - `seed = 42`, `epochs = 20`
  - `batch_size = 32` × `grad_accum_steps = 2` (effective batch size = `64`, `2,062` steps/epoch, tổng `41,240` steps)
  - Optimizer: AdamW (`lr = 0.001`, `weight_decay = 1e-4`), `grad_clip = 1.0`, `label_smoothing = 0.1`, AMP FP16
  - Scheduler: `MultiStepLR(milestones=[12, 16], gamma=0.5)`
  - Early Stopping: `patience = 5` (chọn checkpoint theo `val_bleu` cao nhất)
  - Teacher Forcing: giảm tuyến tính từ `1.0` (Epoch 1) xuống `0.8` (Epoch 20) trong lúc train; khi `validate()` luôn dùng `TF = 1.0` và tắt Dropout ([`src/training/trainer.py`](../../src/training/trainer.py#L166-L178))
  - Giải mã Validation: Beam Search (`beam_size = 5`, `length_penalty = 1.0`, `max_len = 128`)
- **Phần cứng**: NVIDIA RTX A1000 Laptop GPU.

### 1.3. Danh sách 5 Thử nghiệm (1 Baseline + 4 Ablation)

Mỗi ablation chỉ thay đổi **đúng 1 nhóm siêu tham số** so với Baseline:

| Thử nghiệm | Thay đổi so với Baseline | Số tham số (Enc / Dec) | File Config | Log JSONL |
| :--- | :--- | :---: | :--- | :--- |
| **Baseline** | `embed/hidden=512`, `dropout=0.3`, `lr=1e-3`, `TF: 1.0 → 0.8` | 26,313,536 (15.65M / 10.67M) | [`baseline_lstm.yaml`](../../configs/baseline_lstm.yaml) | `runs/baseline_lstm/metrics.jsonl` |
| **LR = 5e-4** | `lr`: `0.001` → **`0.0005`** | 26,313,536 (15.65M / 10.67M) | [`lstm_lr5e4.yaml`](../../configs/ablation/lstm_lr5e4.yaml) | `runs/ablation_lstm_lr5e4/metrics.jsonl` |
| **Dropout = 0.1** | `dropout`: `0.3` → **`0.1`** | 26,313,536 (15.65M / 10.67M) | [`lstm_dropout01.yaml`](../../configs/ablation/lstm_dropout01.yaml) | `runs/ablation_lstm_dropout01/metrics.jsonl` |
| **Hidden = 256** | `embed_dim` & `hidden_dim`: `512` → **`256`** | **8,638,784** (4.94M / 3.70M) | [`lstm_hidden256.yaml`](../../configs/ablation/lstm_hidden256.yaml) | `runs/ablation_lstm_hidden256/metrics.jsonl` |
| **TF = 0.5** | `teacher_forcing`: `1.0 → 0.8` → cố định **`0.5`** | 26,313,536 (15.65M / 10.67M) | [`lstm_tf05.yaml`](../../configs/ablation/lstm_tf05.yaml) | `runs/ablation_lstm_tf05/metrics.jsonl` |

> **Lưu ý kỹ thuật về file log `runs/baseline_lstm/metrics.jsonl`:**
> Do [`Trainer.fit()`](../../src/training/trainer.py#L297) mở file `metrics.jsonl` ở chế độ append (`"a"`), file `runs/baseline_lstm/metrics.jsonl` hiện chứa **62 dòng** từ 3 lần chạy nối tiếp:
> - **Dòng 1–22 (24/11)**: cấu hình cũ (`embed_dim=256`, `tf=0.5`, `batch_size=64`, ReduceLROnPlateau) — best `21.35`.
> - **Dòng 23–42 (26/11)**: cấu hình trung gian (`embed_dim=512`, Input Feeding + Residual + ReduceLROnPlateau) — best `24.86`.
> - **Dòng 43–62 (28/11, W&B `run-20261128_112757-no2q2a5i`)**: bản Baseline cuối cùng khớp với [`configs/baseline_lstm.yaml`](../../configs/baseline_lstm.yaml) và checkpoint `checkpoints/baseline_lstm_best.pt` — best **`25.15`**.
>
> Mọi số liệu phân tích và bảng đối sánh trong báo cáo này đều lấy đúng **20 epoch sạch của lần chạy cuối** (dòng 43–62).

---

## 2. Bảng Tổng hợp Kết quả (Validation Set — 1,553 câu)

| Mô hình | Best Val BLEU (Ep) | Δ BLEU vs Base | P1 / P2 / P3 / P4 @ Best | Best Val Loss / PPL (Ep) | Ep 20 Train Loss (PPL) | Ep 20 Val Loss (PPL) | Gap Ep 20 (`Val − Train`) | Epoch lập đỉnh mới | Peak VRAM | Tổng thời gian (TB/ep = Tr + Val) | Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LR = 5e-4** | **25.17** (18) | **+0.02** | 58.19 / 32.99 / 19.43 / 11.75 | 3.4855 / 32.64 (18) | 3.3064 (27.29) | 3.4860 (32.66) | +0.1796 | 15/20 | 2,350.0 MB | 202.53 phút (607.6s = 594.5s + 13.1s) | 302 MB |
| **Baseline** | **25.15** (20) | 0.00 | **58.43 / 33.15 / 19.57 / 11.77** | **3.4692 / 32.11** (18) | 3.2242 (25.13) | 3.4875 (32.70) | +0.2633 | **18/20** | 2,350.0 MB | 202.34 phút (607.0s = 594.2s + 12.8s) | 302 MB |
| **Dropout = 0.1** | 24.51 (16) | -0.64 | 57.12 / 31.91 / 18.65 / 11.14 | 3.5659 / 35.37 (13) | **2.5472 (12.77)** | 3.6193 (37.31) | **+1.0721** | 14/20 | 2,350.0 MB | 200.60 phút (601.8s = 588.8s + 13.0s) | 302 MB |
| **Hidden = 256** | 24.34 (19) | -0.81 | 57.70 / 32.41 / 18.86 / 11.24 | 3.5394 / 34.45 (20) | 3.6235 (37.47) | 3.5394 (34.45) | -0.0841 | 15/20 | **1,001.1 MB** | **141.10 phút** (423.3s = 414.1s + 9.2s) | **99 MB** |
| **TF = 0.5** | 22.84 (18) | **-2.31** | 56.56 / 31.04 / 17.24 / 9.76 | 3.6955 / 40.27 (20) | 3.7591 (42.91) | 3.6955 (40.27) | -0.0636 | 17/20 | 2,350.2 MB | 205.38 phút (616.1s = 603.2s + 12.9s) | 302 MB |

*Ghi chú: Cả 5 run đều hoàn tất đủ 20/20 epoch; chưa có run nào dừng sớm (`early_stopping_counter` cuối cùng: Baseline `0`, Hidden256 `1`, LR5e4 `2`, TF05 `2`, Dropout01 `4/5`).*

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

### 4.1. `ablation_lstm_lr5e4` (`lr = 5e-4` vs `1e-3`) — Tương đương Baseline, kiểm soát overfit nhỉnh hơn nhẹ
- **Tốc độ hội tụ**: 5 epoch đầu chậm hơn Baseline một chút (`val_loss = 4.3975` vs `4.3430` ở Ep 1), nhưng bắt kịp tại Ep 6 (`3.7318` vs `3.7338`) và **dẫn đầu về Val BLEU từ Ep 10 đến Ep 16** (đạt `24.99` ở Ep 16 so với `24.82` của Baseline).
- **Tổng quát hóa**: Đạt Best Val BLEU **`25.17`** (+0.02 so với Baseline — gần như tương đương trong biên độ dao động ngẫu nhiên), giữ `Val − Train gap` thấp hơn (`+0.1796` vs `+0.2633` ở Ep 20), tuy nhiên Best Val Loss (`3.4855`, PPL `32.64`) vẫn nhỉnh hơn nhẹ so với Baseline (`3.4692`, PPL `32.11`).
- **Kết luận**: Cả `1e-3` và `5e-4` đều là mức learning rate hiệu quả cho BiLSTM 26.3M tham số + AdamW. Điểm đáng chú ý là Baseline (`1e-3`) vẫn lập đỉnh mới ngay ở Ep 20 (`25.15`, `es = 0`), trong khi `5e-4` có dấu hiệu chững lại ở 2 epoch cuối khi LR xuống `1.25e-4`.

### 4.2. `ablation_lstm_dropout01` (`dropout = 0.1` vs `0.3`) — Overfitting điển hình
- **Giai đoạn đầu (Ep 1–9)**: Do ít nhiễu điều chuẩn, mô hình học rất nhanh và dẫn đầu toàn bộ 5 run suốt 9 epoch đầu (`16.20` ở Ep 1; `23.55` ở Ep 9).
- **Giai đoạn sau (Ep 10–20)**: Quá khớp thể hiện rõ trên cả 3 chỉ số:
  - Train Loss tụt xuống **`2.5472`** (Train PPL = **`12.77`**, bằng ~50% so với Baseline `25.13`).
  - Val Loss chạm đáy sớm tại Ep 13 (`3.5659`) rồi **tăng ngược** liên tục lên `3.6193` ở Ep 20.
  - Khoảng cách `Val − Train` phình lên **`+1.0721`** (gấp **4.07 lần** Baseline).
  - Val BLEU đạt đỉnh `24.51` ở Ep 16 rồi giảm 4 epoch liên tiếp (`24.43 → 24.22 → 24.14 → 24.10`, `early_stopping_counter = 4/5`).
- **Kết luận**: `dropout = 0.3` là ngưỡng regularization cần thiết cho mô hình 26.3M tham số trên tập 132k câu; hạ xuống `0.1` gây mất `-0.64` BLEU và làm mô hình học thuộc dữ liệu train.

### 4.3. `ablation_lstm_hidden256` (`embed/hidden = 256` vs `512`) — Cân bằng hiệu năng / chi phí rất tốt
- **Hiệu năng**: Giảm **67.2%** số tham số (`26.31M → 8.64M`) nhưng chỉ mất **`-0.81` BLEU** (`25.15 → 24.34`), đồng thời đạt Best Val Loss (`3.5394`, PPL `34.45`) **tốt hơn cả `dropout01`** (`3.5659` min / `3.6193` final).
- **Hiệu suất tài nguyên & Tốc độ**:
  - Peak VRAM giảm **57.4%** (`2,350.0 MB → 1,001.1 MB`).
  - Dung lượng checkpoint giảm **67.2%** (`302 MB → 99 MB`).
  - Tổng thời gian train 20 epoch giảm **30.3%** (`202.34 phút → 141.10 phút`; `423.3s/ep` vs `607.0s/ep`); tốc độ Val Beam Search giảm **28.1%** (`9.2s` vs `12.8s`).
- **Dấu hiệu dung lượng giới hạn (mild underfitting)**: `Val Loss < Train Loss` xuyên suốt 20 epoch (`gap = -0.0841` tại Ep 20) và Val Loss vẫn giảm đều tới epoch cuối (`3.5441 → 3.5394`).
- **Kết luận**: Lựa chọn rất hợp lý khi triển khai trên phần cứng hạn chế VRAM hoặc ưu tiên tốc độ suy luận. Nếu tiếp tục tối ưu cấu hình `hidden=256`, có thể thử giảm dropout xuống ~`0.2` hoặc tăng số epoch.

### 4.4. `ablation_lstm_tf05` (`TF = 0.5` cố định vs `1.0 → 0.8`) — Suy giảm nặng nhất (`-2.31` BLEU)
- **Tác động mạnh nhất**: Best Val BLEU giảm sâu xuống **`22.84`** (`-2.31` BLEU so với Baseline); precision bậc cao tụt mạnh nhất (`P4: 11.77 → 9.76`, giảm `2.01` điểm; `P3: 19.57 → 17.24`, giảm `2.33` điểm), cho thấy khả năng sinh cụm từ dài và độ trôi chảy bị ảnh hưởng nghiêm trọng.
- **Nguyên nhân từ log**:
  - Áp đặt `TF = 0.5` ngay từ Epoch 1 buộc decoder học trên các token dự đoán sai ngẫu nhiên ở giai đoạn đầu → Epoch 1 Train Loss cao vọt (`5.7402` vs `4.9571`) và Val BLEU chỉ đạt `11.07` (`-3.36` vs Baseline).
  - Dù đến Ep 13 (khi giảm LR), `tf05` tăng mạnh nhất (`+1.19` BLEU) nhờ cập nhật gradient ổn định hơn, khoảng cách hội tụ tạo ra ở giai đoạn đầu không thể san lấp (Ep 20 Val PPL vẫn là `40.27` so với `32.70` của Baseline).
- **Kết luận**: Giảm Teacher Forcing theo lịch trình nhẹ (`1.0 → 0.8`) vượt trội hoàn toàn so với đặt cố định `0.5` từ đầu.

---

## 5. Các Hiện tượng & Phát hiện Kỹ thuật từ Log

1. **Train Loss nhích tăng nhẹ ở các epoch cuối (Ep 17–20)**:
   - Xuất hiện trên `baseline_lstm` (`3.2230 → 3.2242`), `lr5e4` (`3.3009 → 3.3064`) và `hidden256` (`3.6140 → 3.6235`).
   - Nguyên nhân trực tiếp từ lịch giảm tuyến tính `cur_tf` trong [`Trainer.fit()`](../../src/training/trainer.py#L222-L227): ở Epoch 18–20, `teacher_forcing_ratio` tiếp tục hạ về `0.8000` đúng lúc learning rate đã giảm còn `2.5e-4` (hoặc `1.25e-4`), làm bài toán train khó hơn một chút dù chất lượng Val vẫn giữ vững/tăng.
2. **Tại sao `Val Loss < Train Loss` ở `tf05` và `hidden256`?**
   - Không phải do mô hình tổng quát hóa "siêu việt", mà do [`Trainer.validate()`](../../src/training/trainer.py#L166-L178) luôn đánh giá bằng `TF = 1.0` và tắt Dropout (`model.eval()`), vốn là điều kiện dễ hơn so với lúc train (`TF = 0.5` hoặc `dropout = 0.3` trên mạng nhỏ 8.6M tham số).
3. **Thứ tự mức độ nhạy cảm của siêu tham số** (theo `|Δ Best Val BLEU|`):
   $$\text{Teacher Forcing } (-2.31) \;>\; \text{Hidden/Embed Dim } (-0.81) \;>\; \text{Dropout } (-0.64) \;>\; \text{Learning Rate } (+0.02)$$
4. **Khoảng trống hiện tại trong pipeline log/đánh giá**:
   - Chưa chạy đánh giá các checkpoint trong `checkpoints/` trên tập **Test** (`1,268` câu `test.en/vi`).
   - Trường `val_bp` (Brevity Penalty) đang ghi `null` trong tất cả 5 file `metrics.jsonl` hiện tại.
   - `metrics.jsonl` ghi nối tiếp (`"a"`) nên chạy lại cùng `log_dir` sẽ gộp log các run trước (như tại `runs/baseline_lstm/metrics.jsonl`).

---

## 6. Khuyến nghị Bước tiếp theo

1. **Đánh giá trên tập Test (`test.en` / `test.vi`)** cho cả 5 checkpoint tốt nhất (`baseline_lstm_best.pt` và 4 file `ablation_*_best.pt`) để bổ sung cột **Test BLEU (SacreBLEU + P1–P4 + BP)** vào báo cáo chính thức.
2. **Giữ cấu hình Baseline** (`embed/hidden=512`, `dropout=0.3`, `TF: 1.0 → 0.8`) làm chuẩn đối sánh với **Transformer** ở giai đoạn tiếp theo (hoặc thử nghiệm kết hợp `lr=5e-4` ở giai đoạn đầu nếu cần độ ổn định cao hơn).
3. **Chuẩn hóa logging trong `Trainer`**: ghi đè hoặc tách thư mục con theo timestamp cho `metrics.jsonl` và lưu đầy đủ `val_bp` từ kết quả `compute_corpus_bleu`.
