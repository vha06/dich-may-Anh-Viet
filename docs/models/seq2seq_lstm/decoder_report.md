# Báo cáo Bộ Giải mã (`DecoderLSTM`) — Đề tài 8: Dịch máy Anh–Việt (IWSLT'15 En–Vi)

> **Tài liệu lưu trữ:** Bản nháp kỹ thuật phục vụ soạn thảo Milestone Report (Tuần 3), Báo cáo cuối (Tuần 6) và ôn tập Vấn đáp cá nhân.  
> **Mã nguồn liên quan:** [`src/models/seq2seq_lstm/decoder.py`](../../../src/models/seq2seq_lstm/decoder.py), [`src/models/seq2seq_lstm/attention.py`](../../../src/models/seq2seq_lstm/attention.py), [`configs/baseline_lstm.yaml`](../../../configs/baseline_lstm.yaml)

---

## 1. Đặt vấn đề & Lý do thiết kế

### 1.1. Những thách thức ở phía Decoder
Khi sinh từng token tiếng Việt ở bước $t$:
1. Nếu bước $t$ chỉ nhận embedding của token $y_{t-1}$ mà không biết bước $t-1$ vừa chú ý vào vùng nào của câu nguồn, Decoder dễ dịch sót từ hoặc lặp cụm từ khi câu phức tạp.
2. Lớp chiếu đầu ra `fc_out: hidden_dim -> vocab_size` (`512 -> 8000`) tiêu tốn hơn **4.09 triệu tham số**, có thể gây overfitting và làm phình kích thước mô hình.
3. Cần tách riêng logic **1 bước giải mã (`step-by-step`)** để dùng chung cho cả vòng lặp Teacher Forcing khi train và Beam Search song song theo batch khi val/test.

### 1.2. Các giải pháp tích hợp trong `DecoderLSTM`
- **Input Feeding (`input_feeding=True`, Luong et al., 2015):** Ghép nối embedding của token hiện tại với vector trạng thái chú ý của bước trước $\tilde{\mathbf{h}}_{t-1}$ trước khi đưa vào tầng LSTM đầu tiên (`512 + 512 = 1024`).
- **Residual Connections (`residual=True`):** Áp dụng cộng tắt `x = x + out` từ tầng `i > 0` (cùng chiều `512 -> 512`).
- **Attentional Hidden State & Dropout:** Kết hợp trạng thái giải mã $\mathbf{s}_t$ và vector ngữ cảnh $\mathbf{c}_t$ qua `fc_combine` + `tanh` + `Dropout(0.3)` trước khi dự đoán từ vựng.
- **Weight Tying tự động:** Khi `embed_dim == hidden_dim` (`512 == 512`), code gán `self.fc_out.weight = self.embedding.weight`, chia sẻ toàn bộ ma trận `8,000 × 512` (tiết kiệm **4,096,000** tham số và cải thiện tổng quát hóa).

---

## 2. Tổng quan Kiến trúc & Luồng hoạt động (1 bước giải mã $t$)

```mermaid
flowchart TD
    Tok["token_t (B,)"] --> Emb["Embedding(8000, 512) + Dropout(0.3)"]
    PrevAttn["prev attn_hidden (B, 512)"] --> Concat["Concat [emb; attn_hidden] -> (B, 1, 1024)"]
    Emb --> Concat
    Concat --> L0["Layer 0: LSTM(1024 -> 512)"]
    PrevHC["hidden, cell (2, B, 512)"] --> L0
    L0 --> Drop["Dropout(0.3)"]
    Drop --> L1["Layer 1: LSTM(512 -> 512)"]
    PrevHC --> L1
    L0 --> Res["Residual add: x = x + out (i > 0)"]
    L1 --> Res
    Res --> DecS["dec_state s_t (B, 512)"]
    EncOut["enc_outputs (B, L_src, 1024)"] --> Attn["LuongAttention"]
    DecS --> Attn
    SrcMask["src_mask (B, L_src)"] --> Attn
    Attn --> Ctx["context c_t (B, 1024) + attn_weights"]
    DecS --> Comb["fc_combine(1536 -> 512, bias=False) + tanh + Dropout"]
    Ctx --> Comb
    Comb --> AttnH["attn_hidden (B, 512)"]
    AttnH --> Out["fc_out(512 -> 8000, weight tied) -> logits (B, 8000)"]
```

---

## 3. Cơ chế hoạt động chi tiết & Công thức toán học

Trong `DecoderLSTM.forward(token, hidden, cell, enc_outputs, src_mask, attn_hidden)`:

1. **Embedding & Input Feeding:**
   - Nhúng token hiện tại: $\mathbf{e}_t = \text{Dropout}(\mathbf{E}_{\text{tgt}}[y_{t-1}]) \in \mathbb{R}^{B \times 1 \times 512}$.
   - Nếu `input_feeding=True` (và ở bước $t=0$ khởi tạo $\tilde{\mathbf{h}}_{-1} = \mathbf{0}$):
     $$\mathbf{u}_t = [\mathbf{e}_t ; \tilde{\mathbf{h}}_{t-1}] \in \mathbb{R}^{B \times 1 \times 1024}$$
2. **Cập nhật các tầng LSTM (`num_layers = 2`):**
   - Mỗi tầng $i$ nhận cặp trạng thái tương ứng `(hidden[i:i+1], cell[i:i+1])`.
   - Tầng `i=0` ánh xạ $1024 \to 512$; tầng `i=1` nhận `Dropout(x)` và ánh xạ $512 \to 512$, cộng residual `x = x + out`.
   - Thu được trạng thái mới `(hidden, cell)` kích thước $[2, B, 512]$ và `dec_state` $\mathbf{s}_t \in \mathbb{R}^{B \times 512}$.
3. **Truy vấn Luong Attention & Tính trạng thái chú ý $\tilde{\mathbf{h}}_t$:**
   $$\mathbf{c}_t, \boldsymbol{\alpha}_t = \text{LuongAttention}(\mathbf{s}_t, \mathbf{H}_{\text{enc}}, \text{src\_mask})$$
   $$\tilde{\mathbf{h}}_t = \text{Dropout}\Big(\tanh\big(\mathbf{W}_c [\mathbf{s}_t ; \mathbf{c}_t]\big)\Big) \in \mathbb{R}^{B \times 512}, \quad \mathbf{W}_c \in \mathbb{R}^{512 \times 1536}$$
   *(Lưu ý: $\tilde{\mathbf{h}}_t$ trả về có cả dropout trong lúc `train()` để truyền sang bước $t+1$ làm input feeding và đưa qua `fc_out`.)*
4. **Dự đoán phân phối từ vựng (`logits`):**
   $$\mathbf{z}_t = \mathbf{W}_{\text{out}} \tilde{\mathbf{h}}_t + \mathbf{b}_{\text{out}} \in \mathbb{R}^{B \times 8000}, \quad \text{với } \mathbf{W}_{\text{out}} \equiv \mathbf{E}_{\text{tgt}}$$

---

## 4. Thông số cấu hình, Tham số & Đặc tả Kích thước Tensor

Theo cấu hình chuẩn [`configs/baseline_lstm.yaml`](../../../configs/baseline_lstm.yaml):

| Thành phần trong `DecoderLSTM` | Cấu hình PyTorch | Số tham số unique | Ghi chú |
| :--- | :--- | ---: | :--- |
| `embedding` | `nn.Embedding(8000, 512, padding_idx=0)` | 4,096,000 | Chia sẻ trọng số với `fc_out.weight` |
| `layers[0]` | `nn.LSTM(1024, 512, num_layers=1)` | 3,149,824 | `input_size = 512 + 512` (input feeding) |
| `layers[1]` | `nn.LSTM(512, 512, num_layers=1)` | 2,101,248 | Có residual connection |
| `attention` | `LuongAttention(1024, 512)` | 524,288 | Ma trận `w` ($512 \to 1024$) |
| `fc_combine` | `nn.Linear(1536, 512, bias=False)` | 786,432 | Nối `dec_state (512)` + `context (1024)` |
| `fc_out` | `nn.Linear(512, 8000)` | 8,000 *(chỉ tính bias)* | `4,096,000` weight tied với `embedding` |
| **Tổng unique Decoder** | | **10,665,792** | Chiếm **40.5%** tổng tham số toàn mô hình |

| Tensor đầu ra mỗi bước | Kích thước | Ý nghĩa |
| :--- | :---: | :--- |
| `logits` | $[B, 8000]$ | Logits chưa qua softmax dự đoán token tiếp theo |
| `hidden`, `cell` | $[2, B, 512]$ | Trạng thái mới truyền sang bước $t+1$ (hoặc reorder theo beam) |
| `attn_weights` | $[B, L_{\text{src}}]$ | Trọng số attention tại bước $t$ |
| `attn_hidden` | $[B, 512]$ | Vector $\tilde{\mathbf{h}}_t$ truyền vào input feeding ở bước $t+1$ |

---

## 5. Tác dụng, Ưu điểm & Giới hạn / Lưu ý kỹ thuật

- **Tác dụng chính:**
  - Giao diện 1 bước (`single-step forward`) giúp [`_beam_decode_batch`](../../../scripts/train.py) dễ dàng nhân bản và chọn lọc trạng thái `(hidden, cell, attn_hidden)` theo từng nhánh beam qua `index_select`.
  - Weight tying giảm mạnh nguy cơ overfitting trên ma trận từ vựng đích (`8,000 × 512`).
- **Lưu ý khi dùng Weight Tying & Beam Search:**
  - Vì `fc_out.weight` trỏ chung vùng nhớ với `embedding.weight`, kích thước toàn bộ tham số unique của Decoder giảm từ ~14.76M xuống còn **10.67M**.
  - Khi chạy Beam Search với `input_feeding=True`, ngoài `hidden` và `cell`, **bắt buộc phải `index_select` cả `attn_hidden`** theo chỉ số beam (`flat_idx`) ở mỗi bước (đã được xử lý đúng trong [`scripts/train.py`](../../../scripts/train.py#L123)).

---

## 6. Kết quả kiểm định & thực nghiệm

- **Kiểm định trên `cv-env`:**
  - Xác nhận `model.decoder.fc_out.weight is model.decoder.embedding.weight == True`.
  - Số tham số đo thực tế khớp 100%: `layers[0]=3,149,824`, `layers[1]=2,101,248`, `attention=524,288`, `fc_combine=786,432`, `fc_out.bias=8,000`, tổng unique **`10,665,792`**.

---

## 7. Hướng dẫn Tích hợp & Tái hiện

```python
import torch
from src.models.seq2seq_lstm.decoder import DecoderLSTM

decoder = DecoderLSTM(
    vocab_size=8000, embed_dim=512, enc_dim=1024, hidden_dim=512,
    num_layers=2, dropout=0.3, pad_id=0, input_feeding=True, residual=True,
)
token = torch.full((4,), 2, dtype=torch.long)  # <sos>
h = torch.zeros(2, 4, 512)
c = torch.zeros(2, 4, 512)
enc_out = torch.randn(4, 15, 1024)
logits, h_next, c_next, attn_w, attn_h = decoder(token, h, c, enc_out)
assert logits.shape == (4, 8000) and attn_h.shape == (4, 512)
```
