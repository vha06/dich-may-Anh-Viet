# Báo cáo Cơ chế Attention (`LuongAttention`) — Đề tài 8: Dịch máy Anh–Việt (IWSLT'15 En–Vi)

> **Tài liệu lưu trữ:** Bản nháp kỹ thuật phục vụ soạn thảo Milestone Report (Tuần 3), Báo cáo cuối (Tuần 6) và ôn tập Vấn đáp cá nhân.  
> **Mã nguồn liên quan:** [`src/models/seq2seq_lstm/attention.py`](../../../src/models/seq2seq_lstm/attention.py), [`src/models/seq2seq_lstm/decoder.py`](../../../src/models/seq2seq_lstm/decoder.py), [`configs/baseline_lstm.yaml`](../../../configs/baseline_lstm.yaml)

---

## 1. Đặt vấn đề & Lý do thiết kế

### 1.1. Bài toán "Nút cổ chai thông tin" trong Seq2Seq thuần túy
Trong kiến trúc Encoder–Decoder không có Attention, toàn bộ câu nguồn tiếng Anh có độ dài tùy ý $L_{\text{src}}$ phải bị nén vào một cặp vector trạng thái ẩn cuối cùng $(h_T, c_T) \in \mathbb{R}^{d_{\text{dec}}}$. Với bộ dữ liệu IWSLT'15 En–Vi (câu dài tới 128 từ, phân vị `p99` đạt 83–95 BPE tokens), việc nén này làm mất thông tin chi tiết ở các từ đầu câu và khiến chất lượng dịch suy giảm nhanh khi câu dài.

### 1.2. Lý do chọn Luong General Attention
File [`attention.py`](../../../src/models/seq2seq_lstm/attention.py) cài đặt cơ chế **Luong Multiplicative General Attention** (Luong et al., 2015) để Decoder tại mỗi bước thời gian $t$ truy vấn trực tiếp toàn bộ chuỗi trạng thái đầu ra của Encoder $\mathbf{H}_{\text{enc}} \in \mathbb{R}^{B \times L_{\text{src}} \times d_{\text{enc}}}$:

| Biến thể Attention | Công thức tính điểm $e_{t,i}$ | Nhận xét đối với Baseline En–Vi (`enc_dim=1024`, `dec_dim=512`) | Lựa chọn |
| :--- | :--- | :--- | :---: |
| **Luong Dot** | $\mathbf{s}_t^\top \mathbf{h}_i$ | Yêu cầu $d_{\text{dec}} = d_{\text{enc}}$; không khớp khi Encoder 2 chiều ($1024$) ghép với Decoder 1 chiều ($512$) | ✗ Không tương thích chiều |
| **Bahdanau (Additive)** | $\mathbf{v}_a^\top \tanh(\mathbf{W}_a \mathbf{s}_{t-1} + \mathbf{U}_a \mathbf{h}_i)$ | Tốn thêm tensor trung gian 3D $[B, L_{\text{src}}, d_a]$ tại mỗi bước giải mã | △ Tốn bộ nhớ hơn |
| **Luong General (Multiplicative)** | $\mathbf{s}_t^\top \mathbf{W}_a \mathbf{h}_i$ | Ánh xạ trực tiếp $d_{\text{dec}} \to d_{\text{enc}}$ qua 1 lớp `Linear`, tính toàn bộ điểm bằng 1 phép `torch.bmm` rất nhanh trên GPU | **✓ Lựa chọn tối ưu** |

---

## 2. Tổng quan Kiến trúc & Luồng hoạt động

```mermaid
flowchart TD
    DecH["dec_hidden: s_t (B, dec_dim)"] --> Proj["Linear w: dec_dim -> enc_dim (bias=False)"]
    Proj --> Query["query (B, 1, enc_dim)"]
    EncOut["enc_outputs: H_enc (B, L_src, enc_dim)"] --> Scores["torch.bmm(query, H_enc^T) -> (B, L_src)"]
    Query --> Scores
    SrcMask["src_mask (B, L_src, bool)"] --> MaskFill["masked_fill(src_mask, dtype.min)"]
    Scores --> MaskFill
    MaskFill --> Softmax["softmax(dim=-1) -> weights (B, L_src)"]
    Softmax --> Ctx["torch.bmm(weights, enc_outputs) -> context (B, enc_dim)"]
    EncOut --> Ctx
```

---

## 3. Cơ chế hoạt động chi tiết & Công thức toán học

Tại mỗi bước giải mã, `LuongAttention.forward(dec_hidden, enc_outputs, src_mask)` thực hiện tuần tự 4 phép biến đổi:

1. **Chiếu trạng thái ẩn Decoder sang không gian Encoder:**
   $$\mathbf{q}_t = \mathbf{W}_a \mathbf{s}_t \in \mathbb{R}^{B \times d_{\text{enc}}}, \quad \mathbf{W}_a \in \mathbb{R}^{d_{\text{enc}} \times d_{\text{dec}}} \text{ (không dùng bias)}$$
   Trong cấu hình code, `self.w = nn.Linear(dec_dim, enc_dim, bias=False)` đưa vector $\mathbf{s}_t$ ($512$) về không gian của Encoder hai chiều ($1024$).

2. **Tính điểm tương đồng (Alignment Scores) theo batch:**
   $$e_{t,i} = \mathbf{q}_t^\top \mathbf{h}_i, \quad i \in \{1, \dots, L_{\text{src}}\}$$
   Tính đồng thời cho cả batch bằng `torch.bmm(query, enc_outputs.transpose(1, 2)).squeeze(1)` $\rightarrow$ tensor `scores` kích thước $[B, L_{\text{src}}]$.

3. **Che vị trí đệm an toàn cho AMP FP16 (`src_mask`):**
   - Nếu `src_mask` được cung cấp (`True` tại các vị trí `<pad>`), các vị trí đó được gán giá trị `torch.finfo(scores.dtype).min` thay vì hằng số `-1e9`:
     $$\tilde{e}_{t,i} = \begin{cases} -\text{max\_finite}(\text{dtype}) & \text{nếu } \text{src\_mask}_{b,i} = \text{True} \\ e_{t,i} & \text{ngược lại} \end{cases}$$
   - **Lý do kỹ thuật:** Ở chế độ AMP FP16 (`amp: true`), giá trị biểu diễn nhỏ nhất của `float16` là khoảng $-65504$; dùng `-1e9` sẽ gây lỗi tràn số (`RuntimeError: value cannot be converted to type at::Half without overflow`). `torch.finfo(scores.dtype).min` tự động chọn $\approx -65504$ khi chạy FP16 và $\approx -3.4 \times 10^{38}$ khi chạy FP32.

4. **Chuẩn hóa trọng số & Tổng hợp vector ngữ cảnh (`context`):**
   $$\alpha_{t,i} = \frac{\exp(\tilde{e}_{t,i})}{\sum_{j=1}^{L_{\text{src}}} \exp(\tilde{e}_{t,j})}, \qquad \mathbf{c}_t = \sum_{i=1}^{L_{\text{src}}} \alpha_{t,i} \mathbf{h}_i \in \mathbb{R}^{B \times d_{\text{enc}}}$$

---

## 4. Thông số cấu hình, Tham số & Đặc tả Kích thước Tensor

Theo cấu hình chuẩn [`configs/baseline_lstm.yaml`](../../../configs/baseline_lstm.yaml):

| Tham số / Thuộc tính | Giá trị | Ghi chú |
| :--- | :---: | :--- |
| `enc_dim` | `1024` | `hidden_dim * 2` từ `EncoderLSTM` hai chiều |
| `dec_dim` | `512` | `hidden_dim` của `DecoderLSTM` |
| Lớp `self.w` | `nn.Linear(512, 1024, bias=False)` | Ma trận trọng số duy nhất trong module |
| **Tổng số tham số** | **524,288** (~0.52M) | Chiếm ~**1.99%** tổng 26,313,536 tham số toàn mô hình |

| Tensor | Kiểu dữ liệu | Kích thước (Shape) | Ý nghĩa |
| :--- | :---: | :--- | :--- |
| `dec_hidden` (vào) | `float` | $[B, 512]$ | Trạng thái ẩn tầng cuối Decoder tại bước $t$ |
| `enc_outputs` (vào) | `float` | $[B, L_{\text{src}}, 1024]$ | Toàn bộ trạng thái ẩn Encoder của câu nguồn |
| `src_mask` (vào, tùy chọn) | `bool` | $[B, L_{\text{src}}]$ | `True` tại token `<pad>` của câu nguồn |
| `context` (ra) | `float` | $[B, 1024]$ | Vector ngữ cảnh tổng hợp có trọng số |
| `weights` (ra) | `float` | $[B, L_{\text{src}}]$ | Phân bố xác suất gióng hàng ($\sum_i \alpha_{t,i} = 1$, bằng `0.0` tại vị trí `<pad>`) |

---

## 5. Tác dụng, Ưu điểm & Lưu ý kỹ thuật

- **Tác dụng chính:** Giải quyết nút cổ chai cổ điển của Seq2Seq, cung cấp bản đồ gióng hàng $\alpha_{t,i}$ để phục vụ trực quan hóa Attention Heatmap và hỗ trợ dịch chính xác các câu dài/đảo trật tự từ giữa tiếng Anh và tiếng Việt.
- **Tương thích hoàn toàn AMP FP16:** Nhờ dùng `torch.finfo(scores.dtype).min`, tầng Attention chạy ổn định trong vòng lặp `torch.amp.autocast` mà không phát sinh `NaN` hay overflow.
- **Lưu ý cài đặt:** Trong `LuongAttention`, hàm `forward` hiện giả định câu nguồn luôn có ít nhất 1 token không phải `<pad>` (được đảm bảo bởi `TranslationDataset` vì mọi câu đều có `<sos>` và `<eos>`). Nếu cả hàng đều bị mask `True`, `softmax` sẽ sinh `NaN`.

---

## 6. Kết quả kiểm định & thực nghiệm

- **Kiểm định chức năng trực tiếp trên `cv-env`:**
  - Thử nghiệm forward với `batch_size=4, L_src=15, L_tgt=18` có mặt nạ padding ở `src[0, 12:]`: đầu ra `attns` có kích thước `(4, 18, 15)` và giá trị tuyệt đối lớn nhất trên vùng bị mask là **`0.0`**, xác nhận trọng số attention tại các vị trí `<pad>` bị triệt tiêu hoàn toàn.
- **Đóng góp trong huấn luyện thực tế ([`metrics.jsonl`](../../../runs/baseline_lstm/metrics.jsonl)):**
  - Là thành phần cốt lõi trong kiến trúc `Seq2SeqLSTM` đạt **`25.15` Val BLEU** (`epoch 20`, `beam=5`, `MultiStepLR`) trên tập IWSLT'15 En–Vi (`1,553` câu validation).

---

## 7. Hướng dẫn Tích hợp & Tái hiện

```python
import torch
from src.models.seq2seq_lstm.attention import LuongAttention

attn = LuongAttention(enc_dim=1024, dec_dim=512)
dec_h = torch.randn(4, 512)
enc_out = torch.randn(4, 15, 1024)
src_mask = torch.zeros(4, 15, dtype=torch.bool)
src_mask[:, 12:] = True

context, weights = attn(dec_h, enc_out, src_mask)
assert context.shape == (4, 1024)
assert weights.shape == (4, 15)
assert torch.allclose(weights[:, 12:], torch.zeros_like(weights[:, 12:]))
```
