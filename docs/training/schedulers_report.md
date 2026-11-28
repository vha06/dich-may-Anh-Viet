# Báo cáo Bộ Điều phối Learning Rate (`schedulers.py`) — Đề tài 8: Dịch máy Anh–Việt (IWSLT'15 En–Vi)

> **Tài liệu lưu trữ:** Bản nháp kỹ thuật phục vụ soạn thảo Milestone Report (Tuần 3), Báo cáo cuối (Tuần 6) và ôn tập Vấn đáp cá nhân.  
> **Mã nguồn liên quan:** [`src/training/schedulers.py`](../../src/training/schedulers.py), [`src/training/trainer.py`](../../src/training/trainer.py), [`configs/baseline_lstm.yaml`](../../configs/baseline_lstm.yaml)

---

## 1. Đặt vấn đề & Lý do thiết kế

### 1.1. Tại sao mỗi kiến trúc cần một chiến lược Learning Rate riêng?
Dự án triển khai hai họ mô hình có động lực học tối ưu hóa khác nhau:
- **Seq2Seq LSTM (`AdamW`, `lr = 1e-3`):** Cần LR đủ lớn ở các epoch đầu để học nhanh cấu trúc câu, sau đó hạ từng nấc để tinh chỉnh trọng số. Thực nghiệm với `ReduceLROnPlateau(mode=max, patience=2)` cho thấy `Val BLEU` có dao động nhẹ giữa các epoch (ví dụ E14–E18: `23.65 → 24.60 → 23.90`), làm bộ đếm kiên nhẫn bị reset và trì hoãn việc giảm LR tới tận cuối epoch 19; hệ quả là mô hình chỉ có duy nhất epoch 20 chạy ở `5e-4`.
- **Transformer (Tuần 3):** Rất nhạy với gradient lớn ở các bước đầu tiên khi LayerNorm và Multi-Head Attention chưa ổn định, do đó cần pha tăng dần (**Warmup**) rồi giảm theo nghịch đảo căn bậc hai của số bước (**Noam Schedule**).

### 1.2. Giải pháp trong `src/training/schedulers.py`
Module cung cấp hàm factory `build_scheduler(optimizer, cfg)` đọc trực tiếp từ `training.scheduler` trong YAML, hỗ trợ 4 chế độ: `none`, `reduce_on_plateau`, `multistep` (`MultiStepLR`) và `noam` (`NoamScheduler`).

---

## 2. Tổng quan Luồng điều phối Scheduler

```mermaid
flowchart TD
    Cfg["config['training']['scheduler']"] --> Factory["build_scheduler(optimizer, cfg)"]
    Factory -- "type: reduce_on_plateau" --> Plateau["ReduceLROnPlateau (step moi epoch theo metric)"]
    Factory -- "type: multistep" --> Multi["MultiStepLR (step moi epoch tai milestones)"]
    Factory -- "type: noam" --> Noam["NoamScheduler (step moi optimizer step)"]
    Factory -- "type: none / None" --> NoneS["None (giu nguyen LR co dinh)"]
```

---

## 3. Cơ chế hoạt động chi tiết & Công thức toán học

### 3.1. `MultiStepLR` (Cấu hình hiện tại cho `baseline_lstm.yaml`)
Giữ nguyên learning rate ban đầu $\eta_0 = 10^{-3}$ và nhân với hệ số $\gamma = 0.5$ mỗi khi hoàn tất các epoch mốc `milestones = [12, 16]`:
$$\eta_{\text{epoch}} = \begin{cases} 1.00 \times 10^{-3} & \text{Epoch } 1 \dots 12 \\ 5.00 \times 10^{-4} & \text{Epoch } 13 \dots 16 \\ 2.50 \times 10^{-4} & \text{Epoch } 17 \dots 20 \end{cases}$$

### 3.2. `ReduceLROnPlateau` (Baseline thử nghiệm trước đó)
Theo dõi `val_bleu` (`mode="max"`) hoặc `val_loss` (`mode="min"`). Nếu chỉ số không cải thiện sau `patience` epoch liên tiếp, nhân LR với `factor` (nhưng không thấp hơn `min_lr`).

### 3.3. `NoamScheduler` (Chuẩn bị cho Transformer — Vaswani et al., 2017)
Cập nhật sau **mỗi optimizer step** $s = \max(1, \text{last\_epoch} + 1)$:
$$\eta(s) = \text{scale} \cdot d_{\text{model}}^{-0.5} \cdot \min\left(s^{-0.5},\; s \cdot \text{warmup\_steps}^{-1.5}\right)$$
- Khi $s \le \text{warmup\_steps}$ (mặc định `4000`): LR tăng tuyến tính từ gần 0 lên đỉnh $\text{scale} \cdot d_{\text{model}}^{-0.5} \cdot \text{warmup\_steps}^{-0.5}$.
- Khi $s > \text{warmup\_steps}$: LR giảm tỷ lệ nghịch với $\sqrt{s}$.

---

## 4. Thông số cấu hình

| Loại Scheduler (`type`) | Tham số YAML | Giá trị mẫu / mặc định | Tần suất gọi `.step()` trong `Trainer` |
| :--- | :--- | :--- | :--- |
| `multistep` *(đang dùng)* | `milestones`, `gamma` | `[12, 16]`, `0.5` | Cuối mỗi **epoch** |
| `reduce_on_plateau` | `mode`, `factor`, `patience`, `min_lr` | `max`/`min`, `0.5`, `2`, `1e-5` | Cuối mỗi **epoch** (truyền `val_bleu` hoặc `val_loss`) |
| `noam` | `d_model`, `warmup_steps`, `scale` | bắt buộc `d_model`, `4000`, `1.0` | Sau mỗi **optimizer step** (trong `train_epoch`) |
| `none` / bỏ trống | — | `None` | Không gọi |

---

## 5. Tác dụng & So sánh thực nghiệm giữa `ReduceLROnPlateau` và `MultiStepLR`

So sánh trực tiếp 2 lần chạy cùng `seed=42`, cùng kiến trúc và tập dữ liệu trong [`runs/baseline_lstm/metrics.jsonl`](../../runs/baseline_lstm/metrics.jsonl) (20 epochs):

- **Từ Epoch 1 → Epoch 12 (`LR = 1e-3` ở cả 2 run):** Kết quả khớp hoàn toàn từng con số (`Val BLEU: 14.43 → 23.97`, `Val Loss: 4.3430 → 3.5801`).
- **Từ Epoch 13 → Epoch 20:**
  - `ReduceLROnPlateau` (dòng 23–42): giữ `1e-3` đến hết E19 rồi mới hạ xuống `5e-4` ở E20 → kết thúc tại **`24.86` Val BLEU** (`Val Loss = 3.4986`).
  - `MultiStepLR([12, 16], 0.5)` (dòng 43–62): hạ đúng hạn xuống `5e-4` ở E13 (`Val BLEU` nhảy từ `23.97 → 24.45`) và xuống `2.5e-4` ở E17 (`24.82 → 25.00`) → đạt đáy `Val Loss = 3.4692` (E18) và đỉnh **`25.15` Val BLEU** (E20), tăng **+0.29 BLEU** trong cùng thời gian chạy 20 epoch.

---

## 6. Kết quả kiểm định

- **Self-check module (`python src/training/schedulers.py` trong `cv-env`):**
  - Kiểm tra `ReduceLROnPlateau` (`patience=1, factor=0.5`): LR giảm chính xác `1e-3 → 5e-4` khi metric đứng yên.
  - Kiểm tra `MultiStepLR` (`milestones=[12, 16], gamma=0.5`) qua 20 epoch: khẳng định LR đúng `[1e-3]*12 + [5e-4]*4 + [2.5e-4]*4`.
  - Kiểm tra `NoamScheduler` (`d_model=512, warmup_steps=10`): LR tăng tới đỉnh tại step 10 (`peak_noam_lr: 0.013975`) rồi giảm.
  - Kết quả in ra: **`Schedulers OK | peak_noam_lr: 0.013975`**.

---

## 7. Hướng dẫn Tích hợp & Tái hiện

```bash
/home/bqhwng/miniconda3/envs/cv-env/bin/python src/training/schedulers.py
```

```yaml
# Trích configs/baseline_lstm.yaml
training:
  scheduler:
    type: multistep
    milestones: [12, 16]
    gamma: 0.5
```
