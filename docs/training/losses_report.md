# Báo cáo Hàm Mất mát (`TranslationLoss`) — Đề tài 8: Dịch máy Anh–Việt (IWSLT'15 En–Vi)

> **Tài liệu lưu trữ:** Bản nháp kỹ thuật phục vụ soạn thảo Milestone Report (Tuần 3), Báo cáo cuối (Tuần 6) và ôn tập Vấn đáp cá nhân.  
> **Mã nguồn liên quan:** [`src/training/losses.py`](../../src/training/losses.py), [`src/training/trainer.py`](../../src/training/trainer.py), [`configs/baseline_lstm.yaml`](../../configs/baseline_lstm.yaml)

---

## 1. Đặt vấn đề & Lý do thiết kế

### 1.1. Hai vấn đề khi tính Cross-Entropy cho bài toán Dịch máy
1. **Ảnh hưởng của token đệm (`<pad>`):** Vì các câu trong một batch có độ dài khác nhau và được pad về độ dài lớn nhất $L_{\text{batch}}$, tỷ lệ `<pad>` có thể chiếm 20–40% tổng phần tử. Nếu tính loss trên cả các vị trí `<pad>`, mô hình sẽ lãng phí năng lực để học dự đoán `<pad>` và giá trị loss bị kéo thấp sai lệch.
2. **Quá tự tin (Overconfidence) với nhãn cứng one-hot:** Khi dùng Cross-Entropy chuẩn ($q(y_{\text{true}}) = 1$), mô hình có xu hướng đẩy logits của token đúng lên rất lớn, dễ gây **overfitting** và làm giảm độ đa dạng/chính xác khi chạy **Beam Search** (Szegedy et al., 2016; Vaswani et al., 2017 dùng $\varepsilon = 0.1$).

### 1.2. Giải pháp trong `TranslationLoss`
Lớp `TranslationLoss` trong [`losses.py`](../../src/training/losses.py) bọc `nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=label_smoothing)` và tự động trải phẳng tensor 3D `[B, L, V]` về 2D `[B*L, V]` để dùng chung gọn nhẹ cho cả `Seq2SeqLSTM` và `Transformer`.

---

## 2. Tổng quan Luồng xử lý

```mermaid
flowchart LR
    Logits["logits (B, L_tgt, V)"] --> FlatL["logits.reshape(-1, V) -> (B*L_tgt, V)"]
    Targets["tgt_output (B, L_tgt)"] --> FlatT["targets.reshape(-1) -> (B*L_tgt)"]
    FlatL --> CE["CrossEntropyLoss(ignore_index=pad_id, label_smoothing=0.1)"]
    FlatT --> CE
    CE --> Loss["Scalar loss (trung binh tren cac token != pad_id)"]
```

---

## 3. Cơ chế hoạt động chi tiết & Công thức toán học

Với bộ từ vựng kích thước $V = 8000$ và hệ số làm mịn $\varepsilon = 0.1$:

1. **Phân phối nhãn mục tiêu đã làm mịn (Label Smoothing):**
   Thay vì nhãn one-hot cứng, phân phối mục tiêu $q(k)$ cho token đích đúng $y$ (khi $y \ne \text{pad\_id}$) là:
   $$q(k) = \begin{cases} 1 - \varepsilon + \frac{\varepsilon}{V} & \text{nếu } k = y \\ \frac{\varepsilon}{V} & \text{nếu } k \ne y \end{cases}$$
   *(Lưu ý: Trong PyTorch `nn.CrossEntropyLoss`, phân phối làm mịn chia đều $\varepsilon$ cho tất cả $V$ lớp; với $V=8000$, $1 - \varepsilon + \varepsilon/V \approx 0.9000125$ và $\varepsilon/V = 1.25 \times 10^{-5}$.)*

2. **Bỏ qua hoàn toàn vị trí `<pad>` (`ignore_index=pad_id`):**
   Chỉ những vị trí $n \in \{1, \dots, B \cdot L\}$ có $y_n \ne \text{pad\_id}$ mới tham gia tính tổng và chia trung bình:
   $$\mathcal{L} = -\frac{1}{|\mathcal{M}|} \sum_{n \in \mathcal{M}} \sum_{k=0}^{V-1} q_n(k) \log p_\theta(k \mid x, y_{<n}), \qquad \mathcal{M} = \{n \mid y_n \ne \text{pad\_id}\}$$

3. **Sàn lý thuyết của hàm loss khi `label_smoothing = 0.1`:**
   Ngay cả khi mô hình dự đoán hoàn hảo xác suất bằng đúng phân phối mục tiêu $q(k)$, giá trị Cross-Entropy tối thiểu (entropy của phân phối làm mịn) không phải $0$ mà là:
   $$H(q) \approx -(1 - \varepsilon)\ln(1 - \varepsilon) - (V - 1)\frac{\varepsilon}{V}\ln\left(\frac{\varepsilon}{V}\right) \approx 0.9\ln(0.9) - 0.1\ln\left(\frac{0.1}{8000}\right) \approx 1.224$$
   Do đó, $\text{PPL}_{\text{smoothed}} = \exp(\mathcal{L})$ luôn có cận dưới là $\exp(1.224) \approx 3.40$, cao hơn đáng kể so với PPL đo từ NLL không smoothing (`label_smoothing = 0.0`).

---

## 4. Thông số cấu hình & Đặc tả Tensor

| Siêu tham số | Giá trị (`baseline_lstm.yaml`) | Ý nghĩa |
| :--- | :---: | :--- |
| `pad_id` | `0` | ID của token `<pad>` lấy từ tokenizer |
| `label_smoothing` | `0.1` | Hệ số làm mịn nhãn khi huấn luyện |
| Số tham số học được | `0` | Không chứa trọng số khả huấn |

| Tensor | Kích thước đầu vào | Sau `reshape` | Ghi chú |
| :--- | :---: | :---: | :--- |
| `logits` | $[B, L, 8000]$ (hoặc $[N, 8000]$) | $[B \cdot L, 8000]$ | Logits thô (không qua softmax trước) |
| `targets` | $[B, L]$ (hoặc $[N]$) | $[B \cdot L]$ | Nhãn `tgt_output` đã dịch chuyển 1 bước |

---

## 5. Tác dụng, Ưu điểm & Giới hạn / Lưu ý kỹ thuật

- **Tác dụng thực tế:**
  - Ngăn mô hình overfit vào các token xuất hiện nhiều, giúp tăng chất lượng tìm kiếm của **Beam Search** (thay vì làm phân phối softmax quá nhọn khiến beam bị sụp đổ).
  - Loại bỏ hoàn toàn đóng góp gradient từ token `<pad>`.
- **Lưu ý quan trọng khi báo cáo Perplexity (`PPL`):**
  - Hiện tại [`Trainer`](../../src/training/trainer.py#L67-L70) dùng chung `self.criterion` (`label_smoothing=0.1`) cho cả `train_epoch()` và `validate()`. Vì vậy `val_loss` (`3.4875` ở epoch 20) và `val_ppl` (`32.70`) trong log đang bao gồm cả phần entropy nền ~`1.224` của label smoothing. Nếu cần so sánh PPL chuẩn với các công trình khác, nên đánh giá riêng trên validation với `label_smoothing=0.0`.

---

## 6. Kết quả kiểm định & thực nghiệm

- **Kiểm định self-check (`cv-env`, `python src/training/losses.py`):**
  - Chạy với `logits` ngẫu nhiên kích thước `(2, 4, 8000)` và `targets = [[5, 6, 3, 0], [7, 3, 0, 0]]`: thu được **`TranslationLoss OK: 9.2321`**.
  - Cộng thêm `+100.0` vào logits tại vị trí `target == 0` (`<pad>`): khẳng định `torch.allclose(...) == True` — giá trị loss hoàn toàn bất biến trước logits ở vị trí pad.
- **Diễn biến loss trong huấn luyện thực tế ([`metrics.jsonl`](../../runs/baseline_lstm/metrics.jsonl), Run 3):**
  - Train Loss giảm đều từ `4.9571` (Epoch 1) $\rightarrow$ `3.2242` (Epoch 20).
  - Val Loss giảm từ `4.3430` (Epoch 1) $\rightarrow$ đáy **`3.4692`** (Epoch 18) và **`3.4875`** (Epoch 20).

---

## 7. Hướng dẫn Tích hợp & Tái hiện

```bash
/home/bqhwng/miniconda3/envs/cv-env/bin/python src/training/losses.py
```

```python
from src.training.losses import TranslationLoss

criterion = TranslationLoss(pad_id=0, label_smoothing=0.1)
loss = criterion(logits, tgt_output)  # logits: [B, L, V], tgt_output: [B, L]
```
