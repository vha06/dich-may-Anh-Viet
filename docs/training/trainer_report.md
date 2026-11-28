# Báo cáo Trình quản lý Huấn luyện (`Trainer`) — Đề tài 8: Dịch máy Anh–Việt (IWSLT'15 En–Vi)

> **Tài liệu lưu trữ:** Bản nháp kỹ thuật phục vụ soạn thảo Milestone Report (Tuần 3), Báo cáo cuối (Tuần 6) và ôn tập Vấn đáp cá nhân.  
> **Mã nguồn liên quan:** [`src/training/trainer.py`](../../src/training/trainer.py), [`src/training/losses.py`](../../src/training/losses.py), [`src/training/schedulers.py`](../../src/training/schedulers.py), [`configs/baseline_lstm.yaml`](../../configs/baseline_lstm.yaml)

---

## 1. Đặt vấn đề & Lý do thiết kế

Vòng lặp huấn luyện cho bài toán Dịch máy cần dùng chung được cho cả **Seq2Seq LSTM** và **Transformer**, đồng thời giải quyết các vấn đề kỹ thuật thực tế khi train trên GPU tầm trung:
1. **Tiết kiệm VRAM & tăng tốc tính toán:** Dùng Mixed Precision FP16 (`torch.amp.autocast` + `GradScaler`) kết hợp biến môi trường `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` và `TRITON_DEFAULT_FP_FUSION=0`.
2. **Đạt batch size hiệu dụng lớn mà không tràn bộ nhớ:** Hỗ trợ `grad_accum_steps` (tích lũy gradient `32 × 2 = 64`).
3. **Ổn định gradient cho RNN/Transformer:** Cắt ngưỡng chuẩn gradient (`clip_grad_norm_`) sau khi `scaler.unscale_()`.
4. **Tính tương thích đa mô hình:** Tự kiểm tra chữ ký `model.forward` bằng `inspect.signature` để chỉ truyền `teacher_forcing_ratio` (với LSTM) hoặc `tgt_mask` (với Transformer) khi mô hình hỗ trợ.

---

## 2. Tổng quan Kiến trúc & Luồng hoạt động

```mermaid
flowchart TD
    Start["fit(): khoi tao log_dir, metrics.jsonl, W&B"] --> EpochLoop["Vong lap epoch 1..N"]
    EpochLoop --> TFRatio["Tinh cur_tf tuyen tinh (1.0 -> 0.8)"]
    TFRatio --> TrainEp["train_epoch(cur_tf): AMP + GradAccum + GradClip + NoamStep"]
    TrainEp --> ValLoss["validate(): eval(), tf=1.0 -> val_loss"]
    ValLoss --> ValBleu["eval_bleu_fn(model) -> val_bleu, precisions"]
    ValBleu --> ReadLR["Doc lr hien tai de ghi log dung cho epoch vua train"]
    ReadLR --> EpSched["Step scheduler theo epoch (ReduceLROnPlateau / MultiStepLR)"]
    EpSched --> CheckBest{"Cai thien best_score?"}
    CheckBest -- "Co" --> SaveCkpt["save_checkpoint(best.pt), bad_epochs=0"]
    CheckBest -- "Khong" --> IncBad["bad_epochs += 1"]
    SaveCkpt --> LogOut["Ghi metrics.jsonl, W&B & in bang console"]
    IncBad --> LogOut
    LogOut --> EarlyStop{"patience > 0 & bad_epochs >= patience?"}
    EarlyStop -- "Co" --> Stop["Dung som"]
    EarlyStop -- "Khong" --> EpochLoop
```

---

## 3. Cơ chế hoạt động chi tiết

### 3.1. Gradient Accumulation chính xác ở cuối epoch (`train_epoch`)
Khi số batch `num_batches` không chia hết cho `accum = grad_accum_steps`, cửa sổ tích lũy cuối cùng có ít batch hơn `accum`. `Trainer` tính:
$$\text{window\_size} = \min\big(\text{accum},\; \text{num\_batches} - \text{window\_start}\big)$$
và chia `loss / window_size` trước khi `.backward()`, giúp gradient trung bình ở bước cập nhật cuối cùng không bị thu nhỏ sai tỷ lệ. Với `4,124` batches và `accum = 2`, mỗi epoch thực hiện đúng `2,062` optimizer steps (`41,240` steps sau 20 epochs).

### 3.2. Phối hợp AMP FP16, Gradient Clipping và `NoamScheduler`
1. `self.scaler.scale(loss / window_size).backward()`.
2. Khi đủ cửa sổ tích lũy: gọi `self.scaler.unscale_(self.optimizer)` rồi mới cắt gradient `clip_grad_norm_(..., max_norm=1.0)`.
3. Lưu `scale_before = self.scaler.get_scale()`, gọi `scaler.step(optimizer)` và `scaler.update()`.
4. Nếu `self.scheduler` là `NoamScheduler`, chỉ gọi `self.scheduler.step()` khi `scaler.get_scale() >= scale_before` (tránh bước nhầm ở những step đầu bị overflow/skip optimizer step).

### 3.3. Giảm tuyến tính Teacher Forcing & Lựa chọn Checkpoint
- **Teacher Forcing Schedule:** Tại epoch $e \in [1, E]$, tỷ lệ được tính theo:
  $$\text{cur\_tf}(e) = r_{\text{init}} - \frac{e - 1}{\max(1, E - 1)} \left(r_{\text{init}} - r_{\text{min}}\right)$$
  Với `baseline_lstm.yaml`: giảm đều từ `1.0` (Epoch 1) xuống `0.8` (Epoch 20). Ở `validate()`, luôn khóa `model.eval()` và `tf = 1.0`.
- **Tiêu chí chọn Best Checkpoint:** Khi có `eval_bleu_fn`, chọn checkpoint có **`val_bleu` cao nhất** (`best_score` khởi tạo `-inf`); nếu không có `eval_bleu_fn`, chọn theo `val_loss` thấp nhất.
- **Thứ tự ghi log LR:** `lr = optimizer.param_groups[0]["lr"]` được đọc **trước** khi gọi scheduler theo epoch (`ReduceLROnPlateau` / `MultiStepLR`) để cột `LR` trong bảng log phản ánh đúng learning rate vừa dùng huấn luyện epoch đó.

---

## 4. Thông số cấu hình huấn luyện (`configs/baseline_lstm.yaml`)

| Tham số `training` / `logging` | Giá trị | Ý nghĩa |
| :--- | :---: | :--- |
| `epochs` / `early_stopping_patience` | `20` / `5` | Số epoch tối đa và ngưỡng dừng sớm |
| `batch_size` × `grad_accum_steps` | `32 × 2 = 64` | Kích thước batch hiệu dụng |
| Optimizer | `AdamW(lr=1e-3, weight_decay=1e-4)` | Tối ưu hóa chuẩn có decoupled weight decay |
| `grad_clip` / `amp` | `1.0` / `True` | Cắt gradient norm và huấn luyện FP16 |
| `label_smoothing` | `0.1` | Truyền vào `TranslationLoss` |
| `teacher_forcing_ratio` → `min` | `1.0` → `0.8` | Giảm tuyến tính qua 20 epoch |
| `scheduler` | `multistep` (`[12, 16]`, `0.5`) | Giảm LR ở cuối epoch 12 và 16 |
| Checkpoint & Logs | `checkpoints/baseline_lstm_best.pt`, `runs/baseline_lstm/metrics.jsonl` | Kèm W&B (`use_wandb: true`) |

---

## 5. Tác dụng, Ưu điểm & Các lưu ý kỹ thuật đã phát hiện

- **Tác dụng & Ưu điểm:**
  - Đóng gói hoàn chỉnh pipeline train/val/log/checkpoint, chạy ổn định ~10 phút/epoch (~**3.37 giờ** cho 20 epochs) với mức VRAM đỉnh chỉ **2,350.0 MB** (~2.3 GB).
  - Hỗ trợ cả chế độ trả về `float` hoặc `dict` (lấy `bleu`, `precisions`) từ `eval_bleu_fn`.
- **3 lưu ý kỹ thuật hiện có trong mã nguồn (cần lưu ý khi phân tích số liệu):**
  1. **PPL trên validation bị nâng cao bởi `label_smoothing=0.1`:** `validate()` dùng chung `self.criterion`, nên `val_ppl = exp(val_loss)` (~`32.11–32.70`) cao hơn PPL đo bằng Cross-Entropy thuần (`label_smoothing=0.0`).
  2. **Khóa `val_bp` bị `null` trong log:** [`metrics.py`](../../src/evaluation/metrics.py#L52) trả về khóa `"brevity_penalty"`, trong khi [`trainer.py`](../../src/training/trainer.py#L284) đọc `bleu_detail.get("bp")`, nên trường `val_bp` trong `metrics.jsonl` hiện ghi `null`.
  3. **Ghi nối tiếp `metrics.jsonl`:** File log mở ở chế độ `"a"`, nên khi chạy lại cùng `log_dir`, các lần train trước vẫn nằm ở phần đầu file (khi vẽ biểu đồ cần lấy theo lần chạy cuối cùng).

---

## 6. Kết quả kiểm định & thực nghiệm (`runs/baseline_lstm/metrics.jsonl`)

### 6.1. Self-check kỹ thuật (`cv-env`)
- `python src/training/trainer.py`: chạy 2 epoch giả lập với `grad_accum_steps=2`, `amp=True`, `label_smoothing=0.1` $\rightarrow$ lưu `best.pt` thành công, in **`Trainer self-check OK`**.
- Kiểm tra tích hợp 20 epoch với `MultiStepLR([12, 16], 0.5)` từ `baseline_lstm.yaml` trên CPU $\rightarrow$ xác nhận log LR chính xác `[1e-3]*12 + [5e-4]*4 + [2.5e-4]*4`.

### 6.2. Diễn biến huấn luyện thực tế trên IWSLT'15 En–Vi (Run 3 — `MultiStepLR`, dòng 43–62)

| Epoch | Global Step | Train Loss (PPL) | Val Loss (PPL) | Val BLEU | Precisions (1g / 2g / 3g / 4g) | LR | Time | Best |
| :---: | ---: | :---: | :---: | ---: | :---: | :---: | ---: | :---: |
| **01/20** | 2,062 | 4.9571 (142.18) | 4.3430 (76.94) | 14.43 | 48.83 / 23.24 / 11.85 / 6.13 | 1.00e-03 | 604.2s | ✓ |
| **05/20** | 10,310 | 3.7158 (41.09) | 3.7588 (42.90) | 22.03 | 54.46 / 29.43 / 16.57 / 9.60 | 1.00e-03 | 609.5s | ✓ |
| **10/20** | 20,620 | 3.4761 (32.33) | 3.6161 (37.19) | 23.28 | 57.75 / 32.04 / 18.46 / 10.85 | 1.00e-03 | 604.2s | ✓ |
| **12/20** | 24,744 | 3.4315 (30.92) | 3.5801 (35.88) | 23.97 | 57.56 / 32.08 / 18.55 / 10.92 | 1.00e-03 | 609.3s | ✓ |
| **13/20** | 26,806 | 3.3313 (27.98) | 3.5214 (33.83) | 24.45 | 58.25 / 32.86 / 19.19 / 11.35 | 5.00e-04 | 609.2s | ✓ |
| **16/20** | 32,992 | 3.2759 (26.47) | 3.4887 (32.74) | 24.82 | 58.15 / 32.79 / 19.21 / 11.54 | 5.00e-04 | 606.0s | ✓ |
| **17/20** | 35,054 | 3.2347 (25.40) | 3.4760 (32.33) | 25.00 | 58.07 / 32.77 / 19.26 / 11.63 | 2.50e-04 | 603.6s | ✓ |
| **18/20** | 37,116 | 3.2265 (25.19) | **3.4692 (32.11)** | 25.02 | 58.04 / 32.73 / 19.21 / 11.58 | 2.50e-04 | 610.9s | ✓ |
| **19/20** | 39,178 | **3.2230 (25.10)** | 3.4821 (32.53) | 24.94 | 58.64 / 33.12 / 19.52 / 11.72 | 2.50e-04 | 614.5s | - |
| **20/20** | 41,240 | 3.2242 (25.13) | 3.4875 (32.70) | **25.15** | **58.43 / 33.15 / 19.57 / 11.77** | 2.50e-04 | 620.0s | ✓ BEST |

- **Checkpoint tốt nhất hiện lưu tại:** `checkpoints/baseline_lstm_best.pt` (Epoch 20, `Val BLEU = 25.15`, tổng thời gian train + val ~12,155 giây ≈ 3.38 giờ, VRAM đỉnh `2,350.0 MB`).

---

## 7. Hướng dẫn Tích hợp & Tái hiện

```bash
/home/bqhwng/miniconda3/envs/cv-env/bin/python src/training/trainer.py
```
