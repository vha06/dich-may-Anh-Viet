# Báo cáo Bộ Mã hóa (`EncoderLSTM`) — Đề tài 8: Dịch máy Anh–Việt (IWSLT'15 En–Vi)

> **Tài liệu lưu trữ:** Bản nháp kỹ thuật phục vụ soạn thảo Milestone Report (Tuần 3), Báo cáo cuối (Tuần 6) và ôn tập Vấn đáp cá nhân.  
> **Mã nguồn liên quan:** [`src/models/seq2seq_lstm/encoder.py`](../../../src/models/seq2seq_lstm/encoder.py), [`src/models/seq2seq_lstm/seq2seq.py`](../../../src/models/seq2seq_lstm/seq2seq.py), [`configs/baseline_lstm.yaml`](../../../configs/baseline_lstm.yaml)

---

## 1. Đặt vấn đề & Lý do thiết kế

### 1.1. Yêu cầu đối với Encoder trong dịch máy Anh–Việt
Để biểu diễn ngữ cảnh đầy đủ cho mỗi token tiếng Anh trong câu nguồn:
- Một LSTM một chiều chỉ nắm bắt ngữ cảnh bên trái ($\text{từ đầu} \to t$), thiếu thông tin các từ phía sau (như bổ ngữ, mệnh đề quan hệ, từ phủ định cuối câu).
- Khi huấn luyện theo batch với **Dynamic Padding**, các câu ngắn được chèn nhiều token `<pad>`. Nếu chạy LSTM trực tiếp trên cả vùng đệm, trạng thái ẩn cuối cùng $(h, c)$ của chiều xuôi và trạng thái đầu của chiều ngược có thể bị nhiễu bởi `<pad>`.
- Với kiến trúc nhiều tầng (2 tầng), việc truyền gradient và thông tin đặc trưng giữa tầng dưới và tầng trên cần ổn định.

### 1.2. Các quyết định thiết kế trong `EncoderLSTM`
1. **BiLSTM xếp tầng (`bidirectional=True, num_layers=2`):** Nắm bắt đồng thời ngữ cảnh trái và phải tại mỗi vị trí nguồn, tạo `out_dim = 2 * hidden_dim = 1024`.
2. **Đóng gói chuỗi biến thiên (`pack_padded_sequence` / `pad_packed_sequence`):** Bỏ qua hoàn toàn các token `<pad>` khi tính toán LSTM và đảm bảo trạng thái cuối $(h_i, c_i)$ lấy đúng tại token thực cuối cùng của từng câu.
3. **Kết nối tắt (`residual=True`) từ tầng thứ 2 trở đi:** Cho phép `layer[1]` (cùng chiều `1024 -> 1024`) cộng trực tiếp đầu vào với đầu ra `x = x + out`, giảm suy hao gradient.
4. **Hợp nhất hai chiều qua `proj_h` và `proj_c` (`Linear + tanh`):** Vì Encoder hai chiều tạo ra $2 \times \text{num\_layers}$ trạng thái ẩn kích thước `512` còn Decoder là LSTM một chiều (`num_layers` tầng, kích thước `512`), `EncoderLSTM` ghép cặp chiều xuôi–ngược ở mỗi tầng (`1024`) rồi chiếu tuyến tính + `tanh` xuống `512` để khởi tạo trực tiếp `(h, c)` cho Decoder.

---

## 2. Tổng quan Kiến trúc & Luồng hoạt động

```mermaid
flowchart TD
    Src["src (B, L_src)"] --> Emb["Embedding(8000, 512, pad=0) + Dropout(0.3)"]
    Mask["src_mask (B, L_src)"] --> Len["Tinh lengths = (~src_mask).sum(dim=1).clamp(min=1)"]
    Emb --> L0["Layer 0: BiLSTM(512 -> 512x2) + pack/pad_packed"]
    Len --> L0
    L0 --> Drop1["Dropout(0.3)"]
    Drop1 --> L1["Layer 1: BiLSTM(1024 -> 512x2) + pack/pad_packed"]
    Len --> L1
    L0 --> Res["Residual add: x = x + out (i > 0)"]
    L1 --> Res
    Res --> EncOut["enc_outputs (B, L_src, 1024)"]
    L0 --> Merge["Ghep h_i, c_i cac tang -> (num_layers, 2, B, 512)"]
    L1 --> Merge
    Merge --> Proj["proj_h, proj_c: Linear(1024 -> 512) + tanh"]
    Proj --> States["(h, c) khoi tao Decoder (2, B, 512)"]
```

---

## 3. Cơ chế hoạt động chi tiết & Công thức toán học

1. **Nhúng từ & Dropout:**
   $$\mathbf{X}^{(0)} = \text{Dropout}\big(\mathbf{E}_{\text{src}}[\text{src}]\big) \in \mathbb{R}^{B \times L_{\text{src}} \times d_{\text{emb}}}$$
2. **Xử lý chuỗi có độ dài khác nhau (`pack_padded_sequence`):**
   - Nếu `src_mask` không rỗng, độ dài thực của từng câu trong batch được tính bằng `(~src_mask).sum(dim=1).clamp(min=1).cpu()`.
   - `pack_padded_sequence(..., batch_first=True, enforce_sorted=False)` không yêu cầu sắp xếp batch giảm dần trước khi gọi và tương thích với `BucketBatchSampler`.
   - Sau tầng LSTM, `pad_packed_sequence(..., batch_first=True, total_length=src.size(1))` khôi phục đúng chiều `L_src` ban đầu (rất quan trọng khi `DataParallel` hoặc khi toàn batch đều ngắn hơn max length cục bộ).
3. **Xếp tầng & Residual Connection (`i > 0`):**
   - Tầng `i = 0` nhận trực tiếp $\mathbf{X}^{(0)}$ có chiều $d_{\text{emb}} = 512$, xuất ra $\mathbf{O}^{(0)} \in \mathbb{R}^{B \times L_{\text{src}} \times 1024}$.
   - Từ tầng `i >= 1`, đầu vào qua `self.dropout(x)` và đầu ra giữ nguyên chiều `out_dim = 1024`. Khi `self.residual == True`, kết nối tắt được áp dụng:
     $$\mathbf{X}^{(i)} = \mathbf{X}^{(i-1)} + \text{BiLSTM}_i\big(\text{Dropout}(\mathbf{X}^{(i-1)})\big)$$
4. **Hợp nhất trạng thái hai chiều (`_merge_directions`):**
   - Thu thập $(h_i, c_i) \in \mathbb{R}^{2 \times B \times 512}$ từ từng tầng và nối theo chiều tầng thành tensor $[2 \cdot \text{num\_layers}, B, 512]$.
   - Tách lại thành $[ \text{num\_layers}, 2, B, 512 ]$, ghép hai hướng xuôi–ngược $[\mathbf{h}_{\rightarrow}; \mathbf{h}_{\leftarrow}] \in \mathbb{R}^{\text{num\_layers} \times B \times 1024}$, rồi chiếu xuống không gian Decoder:
     $$\mathbf{h}^{\text{init}} = \tanh\big(\mathbf{W}_{h} [\mathbf{h}_{\rightarrow}; \mathbf{h}_{\leftarrow}] + \mathbf{b}_h\big), \qquad \mathbf{c}^{\text{init}} = \tanh\big(\mathbf{W}_{c} [\mathbf{c}_{\rightarrow}; \mathbf{c}_{\leftarrow}] + \mathbf{b}_c\big)$$

---

## 4. Thông số cấu hình, Tham số & Đặc tả Kích thước Tensor

Theo cấu hình chuẩn [`configs/baseline_lstm.yaml`](../../../configs/baseline_lstm.yaml):

| Thành phần trong `EncoderLSTM` | Cấu hình PyTorch | Số tham số | Tỷ lệ trong Encoder |
| :--- | :--- | ---: | ---: |
| `embedding` | `nn.Embedding(8000, 512, padding_idx=0)` | 4,096,000 | 26.2% |
| `dropout` | `nn.Dropout(0.3)` | 0 | 0.0% |
| `layers[0]` | `nn.LSTM(512, 512, num_layers=1, bidirectional=True)` | 4,202,496 | 26.9% |
| `layers[1]` | `nn.LSTM(1024, 512, num_layers=1, bidirectional=True)` | 6,299,648 | 40.3% |
| `proj_h` | `nn.Linear(1024, 512)` | 524,800 | 3.4% |
| `proj_c` | `nn.Linear(1024, 512)` | 524,800 | 3.4% |
| **Tổng cộng Encoder** | | **15,647,744** | **100%** (59.5% toàn mô hình) |

| Tensor | Kiểu dữ liệu | Kích thước (Shape) | Ghi chú |
| :--- | :---: | :--- | :--- |
| `src` (vào) | `torch.long` | $[B, L_{\text{src}}]$ | Token ID tiếng Anh từ BPE (`0..7999`) |
| `src_mask` (vào) | `torch.bool` | $[B, L_{\text{src}}]$ | `True` tại vị trí `<pad>` |
| `enc_outputs` (ra) | `float` | $[B, L_{\text{src}}, 1024]$ | Đầu ra tầng BiLSTM cuối cùng |
| `h`, `c` (ra) | `float` | $[2, B, 512]$ | Trạng thái ẩn và cell khởi tạo cho 2 tầng Decoder |

---

## 5. Tác dụng, Ưu điểm & Giới hạn / Lưu ý kỹ thuật

- **Tác dụng & Ưu điểm:**
  - Không bị nhiễu bởi padding ở chiều ngược nhờ `pack_padded_sequence`.
  - Hỗ trợ ghép nối liền mạch Encoder 2 chiều với Decoder 1 chiều thông qua `proj_h` và `proj_c`.
  - `nn.ModuleList` tách từng tầng thay vì `nn.LSTM(..., num_layers=2)` cho phép chèn **residual connection** ở `i > 0`, giúp tối ưu hóa sâu hơn và hội tụ ổn định.
- **Giới hạn & Lưu ý:**
  - `residual=True` tại `EncoderLSTM` yêu cầu `layer[0].out_dim == layer[1].out_dim`, điều này luôn thỏa khi tầng `i=0` dùng `embed_dim` và tầng `i>0` dùng `self.out_dim` làm `input_size`.
  - Ở `layers[0]` (`512 -> 1024`), chiều vào và ra khác nhau nên residual tự động bỏ qua (`i > 0`), chỉ áp dụng từ `layers[1]` trở đi.

---

## 6. Kết quả kiểm định & thực nghiệm

- **Kiểm định chạy thực tế trên `cv-env`:**
  - Khởi tạo từ `configs/baseline_lstm.yaml` xác nhận chính xác số tham số từng tầng (`embedding = 4,096,000`, `layers = 10,502,144`, `proj_h = 524,800`, `proj_c = 524,800`, tổng **`15,647,744`**).
  - Forward với `src=(4, 15)` có padding mask ở `src[0, 12:]` trả về đúng `enc_outputs=(4, 15, 1024)` và `(h, c)` kích thước `(2, 4, 512)`.

---

## 7. Hướng dẫn Tích hợp & Tái hiện

```python
import torch
from src.models.seq2seq_lstm.encoder import EncoderLSTM

encoder = EncoderLSTM(
    vocab_size=8000, embed_dim=512, hidden_dim=512,
    num_layers=2, bidirectional=True, dropout=0.3, pad_id=0, residual=True,
)
src = torch.randint(4, 8000, (4, 15))
src_mask = src == 0
enc_outputs, (h, c) = encoder(src, src_mask)
assert enc_outputs.shape == (4, 15, 1024)
assert h.shape == (2, 4, 512) and c.shape == (2, 4, 512)
```
