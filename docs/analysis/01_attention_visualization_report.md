# Báo cáo Giai đoạn 5 (Nhiệm vụ 1): Trực quan hóa Attention Map — Seq2Seq Bi-LSTM (Luong Attention) vs. Transformer Pre-LN

> **Tài liệu lưu trữ (Giai đoạn 5 — Error Analysis & Qualitative Inspection):** Phân tích định lượng và trực quan hóa bản đồ gióng hàng (alignment heatmap) Anh–Việt trên tập kiểm tra `IWSLT'15 tst2013` giữa hai kiến trúc: **Seq2Seq Bi-LSTM (Luong General + Input-Feeding)** và **Transformer Pre-LN (4L/4H, $d_{\text{model}} = 256$)**.  
> **Mã nguồn & Script liên quan:** [`src/visualization/attention_plot.py`](../../src/visualization/attention_plot.py), [`scripts/translate.py`](../../scripts/translate.py), [`tests/test_attention_plot.py`](../../tests/test_attention_plot.py)  
> **Checkpoints & Cấu hình giải mã kiểm soát công bằng:** `checkpoints/hung_baseline_lstm/baseline_lstm_best.pt` và `checkpoints/transformer_small_preln/best_model.pt` — **cả hai mô hình đều khóa đồng nhất `beam_size = 4, length_penalty = 0.6`** để loại bỏ nhiễu độ dài và đối sánh thuần túy về kiến trúc.  
> **Artifacts cục bộ (`gitignore`):** `outputs/analysis/attention/attention_gallery_summary.json`, `outputs/analysis/attention/*.pdf`

---

## 1. Phương pháp Trích xuất & Quy chuẩn Đọc Heatmap

### 1.1. Quy ước BPE-to-Word Aggregation (Không làm méo ma trận)
Cả hai mô hình dùng chung bộ tách từ `BPETokenizer` (`8,000` vocab, hậu tố kết từ `</w>`). Nếu vẽ thẳng ở mức subword, một từ ghép bị tách làm 2–4 mảnh sẽ chia nhỏ trọng số chú ý. Module [`aggregate_bpe_attention_to_words`](../../src/visualization/attention_plot.py) chuẩn hóa gộp về mức **từ hoàn chỉnh** theo 2 phép toán bảo toàn xác suất:
1. **Theo cột (Từ nguồn tiếng Anh):** **Cộng tổng (`sum`)** trọng số của mọi subword thuộc cùng 1 từ nguồn, giữ nguyên tổng đóng góp ngữ nghĩa của từ đó.
2. **Theo hàng (Từ đích tiếng Việt):** **Lấy trung bình (`mean`)** qua các subword hợp thành 1 từ đích được sinh ra.
3. **Tách `<bos>/<eos>` Sink Mass & Chuẩn hóa lại hàng:** Trong chế độ hiển thị chuẩn (`include_special=False`), khối lượng xác suất rơi vào `<bos>` và `<eos>` ở cột nguồn được đo riêng thành chỉ số **`special_token_mass`**, sau đó loại bỏ cột/hàng đặc biệt và chuẩn hóa lại mỗi hàng từ nội dung về tổng `1.0` để heatmap phản ánh chính xác mức gióng hàng từ–từ.

### 1.2. Cách trích xuất cho hai kiến trúc
- **Seq2Seq Bi-LSTM (Luong):** Hàm `beam_search_seq2seq` trả về trực tiếp tensor trọng số chú ý bước–từng–bước `(L_gen, S)` của nhánh thắng cuộc.
- **Transformer Pre-LN:** Giải mã `beam_search_transformer` (**`k = 4, α = 0.6`**, đồng nhất với Seq2Seq) lấy chuỗi token đầu ra $Y = (y_1, \dots, y_L)$, sau đó chạy **1 lượt forward causal teacher-forcing** với đầu vào `[<bos>, y_1, ..., y_{L-1}]` cùng `store_attn=True` để thu toàn bộ ma trận `decoder_cross` của cả **4 tầng × 4 heads** (`(4, 4, L_gen, S)`). Quy trình này đồng nhất toán học 100% với từng bước giải mã tự hồi quy nhưng cho phép mổ xẻ đầy đủ mọi tầng và từng head.

---

## 2. Kiểm định Định lượng Độ sắc Nét Gióng hàng (`50` câu `tst2013`, `8–30` từ)

Trước khi xem từng câu lẻ, [`scripts/translate.py`](../../scripts/translate.py) đo 4 chỉ số hình học trên **50 câu đầu dài `8–30` từ** của `tst2013`:
- **`mean_entropy` (nats, $\downarrow$ tốt hơn):** Mức phân tán chú ý của mỗi từ tiếng Việt trên các từ tiếng Anh (`0` = tập trung tuyệt đối vào 1 từ).
- **`mean_max_weight` ($\uparrow$ tốt hơn):** Trọng số đỉnh cao nhất mà từ đích đặt vào một từ nguồn.
- **`monotonicity_spearman` ($\rho$):** Tương quan thứ hạng giữa vị trí từ đích $i$ và vị trí nguồn kỳ vọng $\sum_j \alpha_{i,j} j$.
- **`<bos>/<eos>` Sink Mass:** Tỷ lệ trọng số thô trước khi lọc rơi vào token biên `<bos>` / `<eos>`.

| Mô hình / Tầng Decoder | `Mean Entropy` ($\downarrow$) | `Norm Entropy` ($\downarrow$) | `Peak Focus` ($\uparrow$) | `Spearman` $\rho$ | `<bos>/<eos>` Sink Mass |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Seq2Seq Bi-LSTM (Luong General)** | `2.040 ± 0.223` | `0.721 ± 0.039` | `0.346 ± 0.043` | `0.986 ± 0.018` | **`0.823 ± 0.018`** |
| **Transformer — Layer 1 (Head-Avg)** | `1.915 ± 0.175` | `0.678 ± 0.041` | `0.426 ± 0.025` | `0.926 ± 0.066` | `0.146 ± 0.035` |
| **Transformer — Layer 2 (Head-Avg)** *(★ `45/50` câu)* | **`0.954 ± 0.113`** | **`0.342 ± 0.064`** | **`0.652 ± 0.049`** | **`0.987 ± 0.021`** | `0.117 ± 0.040` |
| **Transformer — Layer 3 (Head-Avg)** *(★ `5/50` câu)* | `1.067 ± 0.118` | `0.382 ± 0.066` | `0.618 ± 0.046` | `0.969 ± 0.040` | **`0.109 ± 0.041`** |
| **Transformer — Layer 4 (Last, Head-Avg)** | `1.398 ± 0.150` | `0.499 ± 0.077` | `0.521 ± 0.057` | `0.953 ± 0.054` | `0.234 ± 0.066` |
| **Transformer — Sharpest Selected** (`best`) | **`0.951 ± 0.111`** | **`0.340 ± 0.062`** | **`0.655 ± 0.047`** | `0.985 ± 0.035` | `0.114 ± 0.039` |

### Ba phát hiện định lượng nổi bật
1. **Transformer Layer 2 sắc gấp hơn 2 lần Seq2Seq Luong:** Độ hỗn loạn chú ý (`Entropy`) giảm từ **`2.040` → `0.951` nats (`−53.4%`)**, còn trọng số đỉnh trung bình (`Peak Focus`) tăng gần gấp đôi từ **`0.346` → `0.655` (`+89.3%`)**.
2. **Vì sao Seq2Seq Luong có `special_token_mass = 0.823`?** Kiểm tra riêng phân bố cột nguồn (chế độ `include_special=True` trên `test #1112`) cho thấy Luong Attention đặt trung bình **`57.4%`** trọng số vào `<bos>` và **`29.5%`** vào `<eos>` (**`86.9%` tổng cộng**), chỉ còn `13.1%` cho từ nội dung! Lý do: ở Encoder Bi-LSTM 2 chiều, trạng thái ẩn tại hai đầu mút `<bos>` (từ chiều ngược) và `<eos>` (từ chiều xuôi) đã nén sẵn tóm tắt toàn câu, kết hợp với cơ chế `input_feeding` truyền ngữ cảnh qua các bước Decoder. Nhờ bước lọc `<bos>/<eos>` có chuẩn hóa lại, cấu trúc gióng hàng nội dung của Seq2Seq vẫn hiển thị rõ để đối chiếu công bằng.
3. **Vai trò phân tầng trong Transformer Decoder (`L1 → L4`):** Không phải tầng cuối (`Layer 4`) mà **`Layer 2` (`45/50` câu) và `Layer 3` (`5/50` câu)** mới là hai tầng thực hiện gióng hàng từ–vựng Anh–Việt sắc nét nhất. Lên đến **`Layer 4`**, sink mass trên `<bos>/<eos>` tăng vọt gấp đôi (`0.109 → 0.234`) và entropy mở rộng (`1.07 → 1.40`), phản ánh việc tầng cuối ưu tiên tổng hợp biểu diễn ngôn ngữ đích trước lớp chiếu từ vựng thay vì tra từ đơn lẻ. (Kết quả này khớp chặt với nhận xét ở [Ablation #3](../ablation/03_layers_ablation_report.md) về vai trò các tầng giữa `L2–L3`).

---

## 3. Phân tích Định tính 4 Cặp Câu Tiêu biểu trên `tst2013`

### 3.1. Trường hợp 1 — Đảo trật tự Cụm danh từ dài (`test #286`, cả hai mô hình dịch giống nhau)
- **Nguồn (`SRC`):** *"I would like to talk to you about a very special group of animals ."*
- **Dịch (`LSTM` & `TF`):** *"Tôi muốn nói với các bạn về một nhóm động vật rất đặc biệt ."*

![So sánh Heatmap Câu #286](assets/attn_case_1_test_286_side_by_side.png)

- **Đảo ngữ Anh–Việt rõ nét (`zigzag`) trên Transformer (`Ent = 1.01`, `Peak = 0.63`):**
  - Mệnh đề đầu gióng hàng gần như đơn điệu 1-1: `Tôi ← I` (`0.57`), `muốn ← would like` (`0.42 / 0.54`), `nói ← talk` (`0.70`), `với ← to` (`0.46`), `các bạn ← you` (**`0.96 / 0.74`**), `về ← about` (`0.80`), `một ← a` (`0.58`), `nhóm ← group` (**`0.93`**).
  - Đến cụm bổ ngữ danh từ *"a very special group of animals"*, Transformer thực hiện hai cú nhảy đảo vị trí kinh điển: **`động vật`** nhảy thẳng sang **`animals`** (`0.40 / 0.52`) trước, rồi **`rất`** quay ngược lại **`very`** (`0.38`) và **`đặc biệt`** khóa chặt **`special`** (**`0.78 / 0.68`**).
- **So với Seq2Seq Luong (`Ent = 2.06`, `Peak = 0.33`):** Mặc dù cho ra câu dịch y hệt, ma trận chú ý của Luong phân tán mờ hơn rõ rệt dọc cột `you` (`.12–.30`), `animals` (`.15–.39`) và dấu `.` cuối câu (`.17–.52`).

---

### 3.2. Trường hợp 2 — Đảo 3 tầng Tính–Danh & Giải phẫu Multi-Head / Tầng (`test #1112`)
- **Nguồn (`SRC`):** *"We had an amazing local woman who guided us ."*
- **LSTM:** *"Chúng tôi đã có một người phụ nữ địa phương tuyệt vời đã hướng dẫn chúng tôi ."*
- **TF:** *"Chúng tôi có một phụ nữ địa phương tuyệt vời đã hướng dẫn chúng tôi ."*

![So sánh Heatmap Câu #1112](assets/attn_case_2_test_1112_side_by_side.png)

- Trên **`test #1112`**, chuỗi `"amazing local woman"` phải lật ngược hoàn toàn thành `"phụ nữ địa phương tuyệt vời"`:
  - **Transformer (Panel b)** bám thẳng **`woman`** khi sinh `phụ` (`0.80`), `nữ` (`0.53`), lùi lại **`local`** cho `địa` (`0.66`), `phương` (`0.51`), rồi lùi tiếp về **`amazing`** cho `tuyệt` (`0.37`), `vời` (`0.48`), trước khi tiến lên **`guided`** (`0.93` tại `hướng`, `0.61` tại `dẫn`) và **`us`** (`0.59 / 0.50`).

#### Mổ xẻ Chuyên hóa 4 Attention Heads (Decoder Layer 2)
![Chuyên hóa Multi-Head Câu #1112](assets/attn_test_1112_tf_multihead.png)

- **Head 1 (`Ent = 0.37, Peak = 0.88`):** Siêu sắc nét kiểu từ điển (`một ← an`, `phụ nữ ← woman`, `vời ← amazing`, `đã hướng dẫn ← guided`, `tôi ← us`).
- **Head 2 (`Ent = 0.42, Peak = 0.85, ρ = 0.96`):** Head dẫn hướng tuần tự cao nhất, xử lý mượt phần mệnh đề quan hệ `who guided us .`.
- **Head 3 (`Ent = 0.83, Peak = 0.73, ρ = 0.71`):** Đảm nhận các bước nhìn lệch pha (`woman` sớm ở `một`, `guided` sớm ở `tuyệt vời`) để giữ liên kết cụm từ.
- **Head 4 (`Ent = 0.95, Peak = 0.65`):** Phân bố rộng hơn ở cụm chủ–động từ mở đầu và đóng vai trò tổng hợp ngữ cảnh câu.
- **Thống kê trên 50 câu `tst2013` (tại tầng sắc nhất):** Head 2 (`Ent=0.485, Peak=0.833`) và Head 1 (`Ent=0.543, Peak=0.812`) giữ vai trò gióng hàng chính sắc bén, trong khi Head 3 (`Ent=0.920`) và Head 4 (`Ent=0.694`) phân tán rộng hơn để gom ngữ cảnh phụ trợ.

#### Diễn tiến Gióng hàng qua 4 Tầng Decoder (`Layer 1 → Layer 4`)
![Diễn tiến 4 Tầng Decoder Câu #1112](assets/attn_test_1112_tf_layers.png)

Hình trên minh họa trực quan đúng quy luật thu được trên 50 câu: **`Layer 1`** còn thô và nhiễu (`Ent=1.52`), **`Layer 2`** đạt điểm sắc nhọn cực đại (`Ent=1.07, Peak=0.61`), **`Layer 3`** tiếp tục duy trì cấu trúc gióng hàng rõ ràng (`Ent=1.17, Peak=0.57`), và **`Layer 4`** mờ nhẹ hơn đồng thời đẩy `<bos/eos>` sink mass lên `0.36`.

---

### 3.3. Trường hợp 3 — Chẩn đoán Lỗi Dịch sai Từ nghi vấn ở Seq2Seq (`test #769`)
- **Nguồn (`SRC`):** *"What are you going to get out of those samples ?"*
- **Tham chiếu (`REF`):** *"Bạn sẽ kết luận được gì từ những mẫu này ?"*
- **LSTM:** *"Bạn sẽ thoát khỏi những mẫu đó ?"* *(lỗi ngữ nghĩa nặng)*
- **TF:** *"Bạn sẽ nhận được gì từ những mẫu này ?"* *(đúng tự nhiên)*

![So sánh Heatmap Câu #769](assets/attn_case_3_test_769_side_by_side.png)

- **Nguyên nhân lỗi lộ trên Heatmap (Panel a vs b):**
  - **Seq2Seq Luong** gần như **bỏ qua từ đầu câu `What`** (chỉ có vệt mờ `0.08` ở `"khỏi"` và `"những"`), khiến hệ thống rơi vào thói quen cụm từ `"get out of"` $\to$ `"thoát khỏi"` (`get=0.26, out=0.18`).
  - Ngược lại, **Transformer** giữ dấu vết từ **`What`** (`0.32` ở `"Bạn"`, `0.11` ở `"được"`, `0.14` ở `"gì"`), đồng thời khóa chính xác **`get`** $\to$ `"nhận"` (`0.58`), **`out of`** $\to$ `"từ"` (`0.38 / 0.39`), và **`samples`** $\to$ `"mẫu"` (**`0.99`**!).

---

### 3.4. Trường hợp 4 — Chẩn đoán Lỗi Cắt cụt Câu ghép ở Seq2Seq (`test #1025`)
- **Nguồn (`SRC`):** *"Local , passionate people . That 's who you have applauded ."*
- **Tham chiếu (`REF`):** *"Người bản địa , những con người khát khao . Đó là những người bạn đã vỗ tay tán thưởng ."*
- **LSTM (`k=4, α=0.6`):** *"Rất nhiều , những người đam mê ."* *(mất hoàn toàn câu thứ hai)*
- **TF (`k=4, α=0.6`):** *"Nhiều người đam mê . Đó là những người bạn đã vỗ tay ."* *(khẳng định ngay cả khi khóa đúng `k=4, α=0.6`, không dùng `α=1.2`)*

![So sánh Heatmap Câu #1025](assets/attn_case_4_test_1025_side_by_side.png)

- **Bằng chứng trực quan rõ rệt nhất (loại trừ hoàn toàn nhiễu `length_penalty`):**
  - Ở **Panel (a)**, **6 cột cuối cùng (`That 's who you have applauded .`) trắng hoàn toàn** — con trỏ chú ý của Seq2Seq dừng hẳn ở dấu `.` đầu tiên (`0.47`) rồi sinh `<eos>`, phản ánh đúng hiện tượng sụt `BP` ở các câu nhiều mệnh đề của baseline LSTM.
  - Ở **Panel (b)**, dù giữ nguyên cùng cấu hình `(4, 0.6)`, Transformer vẫn đi hết câu thứ nhất tới dấu `.` (`0.76`), rồi chuyển con trỏ mượt mà qua **mệnh đề thứ hai**: `Đó ← That` (`0.54`), `là ← 's` (`0.65`), `những người ← who` (`0.63 / 0.56`), `bạn ← you` (`0.33`), `đã ← have` (`0.38`), `vỗ tay ← applauded` (**`0.90 / 0.64`**).

---

## 4. Hướng dẫn Chạy Nhanh `scripts/translate.py`

1. **Dịch 1 câu bất kỳ & xuất Heatmap so sánh 2 mô hình (mặc định gộp về mức từ):**
   ```bash
   python -m scripts.translate --text "Artificial intelligence is changing the world very quickly ." --model both --save-multihead --save-layers --device cuda
   ```
   *(Thử nghiệm thực tế câu trên RTX 4060: LSTM ra `"trí trí trí thông minh đang thay đổi thế giới rất nhanh chóng ."` [lỗi lặp từ ở từ đầu], Transformer Pre-LN ra `"trí thông minh nhân rộng đang thay đổi thế giới nhanh chóng ."`.)*

2. **Tái tạo toàn bộ Bộ sưu tập 4 câu `tst2013` + Kiểm định Định lượng 50 câu:**
   ```bash
   python -m scripts.translate --gallery --device cuda
   ```

3. **Tùy chọn hữu ích:**
   - `--granularity subword` để xem từng mảnh BPE trước khi gộp.
   - `--include-special` để quan sát trực tiếp cột `<bos>` / `<eos>` sink mass.
   - `--tf-layer last|top2|all|0..3` để đổi tầng Transformer hiển thị ở bản đồ đối sánh chính (mặc định `best` tự chọn tầng có Entropy thấp nhất).
   - `--beam-size 6 --length-penalty 1.2` để chuyển sang cấu hình giải mã tối ưu BLEU của Transformer theo Ablation #4 (mặc định script khóa chung `k=4, α=0.6` cho cả hai mô hình để đối sánh công bằng).
