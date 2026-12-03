# Báo cáo Thực nghiệm Huấn luyện & Đánh giá Transformer Pre-LN (`ha_transformer_small_preln`) — Đề tài 8: Dịch máy Anh–Việt

> **Tài liệu lưu trữ:** Tổng kết đầy đủ kết quả thực nghiệm **Mô hình Transformer Small Pre-LN (Giai đoạn 3)** sau 30 Epoch huấn luyện và đánh giá chính thức trên cả hai tập `val` (`tst2012`, `1,553` câu) và `test` (`tst2013`, `1,268` câu), đối sánh trực tiếp với **Baseline Seq2Seq Bi-LSTM của Hưng (`hung_baseline_lstm`, Epoch 20)** và biến thể **Post-LN Collapse**.  
> **Cấu hình & Mã nguồn:** [`configs/transformer_small_preln.yaml`](../../configs/transformer_small_preln.yaml), [`scripts/train.py`](../../scripts/train.py), [`scripts/evaluate.py`](../../scripts/evaluate.py), [`src/models/transformer/`](../../src/models/transformer/), [`src/evaluation/decode.py`](../../src/evaluation/decode.py)  
> **Artifacts cục bộ (gitignore):** `checkpoints/transformer_small_preln/best_model.pt` *(Epoch 30)*, `outputs/transformer_small_preln/history.json`, `outputs/transformer_small_preln/eval_{val,test}_{greedy,beam}.json`

---

## 1. Tổng quan & Cấu hình Thực nghiệm

| Thành phần | Thiết lập cụ thể |
| :--- | :--- |
| **Tên thí nghiệm (`experiment.name`)** | `ha_transformer_small_preln` (Seed `42`) |
| **Kiến trúc mô hình (`Transformer`)** | 4 Encoder layers + 4 Decoder layers (`d_model=256`, `num_heads=4`, `d_ff=1024`, `activation=relu`, `dropout=0.2`), **`norm_first=True` (Pre-LN + `final_norm`)**, **`tie_output_projection=True`** |
| **Tổng số tham số** | **`11,477,824`** tham số *(ít hơn **14,835,712** tham số `−56.4%` so với Baseline LSTM của Hưng `26,313,536`)* |
| **Dữ liệu (`IWSLT'15 En–Vi`)** | `train`: `131,942` cặp câu \| `val` (`tst2012`): `1,553` câu \| `test` (`tst2013`): `1,268` câu |
| **Tokenization & Batching** | BPE riêng biệt Anh–Việt (`vocab_size = 8,000`, `max_len = 128`), `batch_size = 64`, **`use_bucketing = True`**, **`grad_accum_steps = 4`** (*batch hiệu dụng = `256` câu/step*) |
| **Chiến lược tối ưu** | **`AdamW`** (`betas=(0.9, 0.98)`, `eps=1e-9`, `weight_decay=1e-4`), `grad_clip=1.0`, **`label_smoothing=0.1`**, `teacher_forcing_ratio=1.0` |
| **Lịch LR & Early Stopping** | `NoamScheduler(d_model=256, warmup_steps=1000, factor=0.4)` (đỉnh step 1,000 $\approx 7.91 \times 10^{-4}$); `early_stopping_patience=6`; lưu `best_model.pt` theo **`val_bleu`** (Greedy) |
| **Phần cứng & AMP** | NVIDIA **RTX 4060 Laptop GPU** (8.59 GB VRAM), PyTorch `2.5.1+cu121`, AMP **`torch.bfloat16`**, VRAM tiêu thụ đỉnh **`2,332.4 MB`** |
| **Giám sát thực nghiệm** | Weights & Biases (`nikoteen-iai-uet/dich-may-Anh-Viet`, `group: phase3-transformer-small`) |

---

## 2. Diễn biến Quá trình Huấn luyện (30 Epochs)

Toàn bộ 30 Epoch (`15,480` bước cập nhật optimizer, ~`516` optimizer step/epoch) hoàn tất trong tổng thời gian **`3,967.98 giây` (~66.13 phút)** — nhanh gấp **3.06×** so với 20 Epoch của Baseline LSTM (`hung_baseline_lstm`: `12,140.48s` $\approx 202.34$ phút theo log W&B):
- **Huấn luyện:** `3,125.76s` (`52.10` phút, trung bình **`104.19s/epoch`** — nhanh gấp **5.70×** mỗi epoch so với LSTM `594.21s/epoch` nhờ song song hóa toàn chuỗi bằng Causal Mask).
- **Validate (`Greedy BLEU` cuối mỗi epoch):** `842.22s` (`14.04` phút, TB `28.07s/epoch`).

### Bảng tiến trình qua các Epoch tiêu biểu (trích từ `outputs/transformer_small_preln/history.json`)

| Epoch | Step | `train_loss` | `val_loss` | `val_ppl` | `val_bleu` (Greedy) | `val_bp` | `grad_norm` | `lr` | `train_time` (s) | Ghi chú |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | 516 | 6.7347 | 4.8148 | 123.32 | 2.76 | 0.9136 | 0.6287 | `4.09e-4` | 99.44 | Khởi động warmup |
| **2** | 1,032 | 5.1588 | 3.8760 | 48.23 | 8.10 | 1.0000 | 0.5285 | `7.78e-4` | 90.64 | Vừa qua đỉnh warmup `1000` — không sốc gradient |
| **3** | 1,548 | 4.5174 | 3.3098 | 27.38 | 13.37 | 0.9029 | 0.4912 | `6.35e-4` | 92.08 | Xuyên thủng sàn LM (`3.51`), gấp 3.5× Post-LN cũ |
| **5** | 2,580 | 3.9516 | 2.8846 | 17.90 | 17.93 | 0.8900 | 0.4724 | `4.92e-4` | 93.25 | Tăng tốc bứt phá |
| **7** | 3,612 | 3.7061 | 2.7119 | 15.06 | 20.31 | 0.9246 | 0.4594 | `4.16e-4` | 94.00 | Vượt mốc `20.0` BLEU |
| **10** | 5,160 | 3.5139 | 2.5773 | 13.16 | 21.76 | 0.9448 | 0.4522 | `3.48e-4` | 129.26 | Hội tụ đều |
| **12** | 6,192 | 3.4335 | 2.5204 | 12.43 | 22.38 | 0.9592 | 0.4479 | `3.18e-4` | 98.66 | Tiếp tục cải thiện |
| **15** | 7,740 | 3.3480 | 2.4638 | 11.75 | **23.16** | 0.9648 | 0.4503 | `2.84e-4` | 101.47 | Tiến sát mốc Greedy Baseline LSTM (`23.67`) |
| **18** | 9,288 | 3.2844 | 2.4298 | 11.36 | 23.47 | 0.9691 | 0.4508 | `2.59e-4` | 104.43 | *BEST* tại giữa chặng |
| **22** | 11,352 | 3.2226 | 2.3924 | 10.94 | **23.99** | 0.9768 | 0.4542 | `2.35e-4` | 109.28 | **Vượt mốc Greedy Baseline LSTM (`23.67`, qua từ E21: `23.70`) & hạ `val_ppl < 11`** |
| **25** | 12,900 | 3.1862 | 2.3712 | 10.71 | 24.21 | 0.9728 | 0.4564 | `2.20e-4` | 111.54 | Vượt mốc `24.0` BLEU |
| **26** | 13,416 | 3.1764 | 2.3670 | 10.67 | 24.39 | 0.9730 | 0.4584 | `2.16e-4` | 113.54 | *BEST* #18 |
| **28** | 14,448 | 3.1562 | 2.3575 | 10.56 | 24.32 | 0.9659 | 0.4596 | `2.08e-4` | 115.06 | Ổn định |
| **30 ★** | **15,480** | **3.1386** | **2.3500** | **10.49** | **24.63** | **0.9713** | **0.4623** | **`2.01e-4`** | 114.54 | ***BEST* tổng thể (`best_model.pt`) — chưa chạm Early Stopping** |

### Nhận xét động lực học quá trình học
1. **Ổn định tuyệt đối suốt 30 Epoch:** `grad_norm` rơi mượt từ `0.6287` xuống vùng `0.4472–0.4623` (chưa bao giờ chạm ngưỡng clip `1.0`). Không xuất hiện hiện tượng bùng nổ outlier hay sụp đổ như bản Post-LN cũ.
2. **Không có dấu hiệu Overfitting ở Epoch 30:** Nhờ kết hợp `dropout=0.2`, `label_smoothing=0.1` và `AdamW(weight_decay=1e-4)`, cả `val_loss` (`2.3500`) lẫn `val_bleu` (`24.63`) vẫn giữ xu hướng cải thiện nhẹ tại đúng Epoch 30 (chưa bị dừng sớm).

---

## 3. Kết quả Đánh giá Chính thức trên Tập `val` (`1,553` câu) & `test` (`1,268` câu)

### 3.1. Bảng Đối sánh Toàn diện (SacreBLEU, Loss/PPL, Precisions & Tốc độ)

| Mô hình | Tham số | Tập đánh giá | Chiến lược | `Loss / PPL` *(unsmoothed)* | **SacreBLEU** | Precisions `(1/2/3/4-gram)` | `BP` | Thời gian / Tốc độ (GPU) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Transformer Post-LN** *(Collapse, E8)* | `11.48M` | `val` | Greedy (`k=1`) | `3.5371 / 34.37` | `5.53` | `34.47 / 9.72 / 3.17 / 1.11` | `0.9437` | `25.48s` (`~60.9 câu/s`) |
| **Baseline Seq2Seq LSTM (`hung`)** *(E20)* | `26.31M` | `val` | Greedy (`k=1`) | `2.5057 / 12.25` | `23.67` | `58.02 / 32.17 / 18.59 / 10.95` | `0.9535` | `6.51s` (`238.56 câu/s`) |
| **Transformer Pre-LN** *(E30)* | **`11.48M`** | `val` | **Greedy (`k=1`)** | **`2.3500 / 10.49`** | **`24.63`** *(+0.96)* | **`58.01 / 32.55 / 19.11 / 11.45`** | `0.9713` | `19.20s` (`80.89 câu/s`) |
| **Baseline Seq2Seq LSTM (`hung`)** *(E20)* | `26.31M` | `val` | Beam (`k=4, α=0.6`) | `2.5057 / 12.25` | `24.94` | `58.79 / 33.30 / 19.70 / 11.89` | `0.9586` | `62.24s` (`24.95 câu/s`) |
| **Transformer Pre-LN** *(E30)* | **`11.48M`** | `val` | **Beam (`k=4, α=0.6`)** | **`2.3500 / 10.49`** | **`25.25`** *(+0.31)* | `58.71 / 33.30 / 19.66 /` **`11.91`** | `0.9708` | `245.91s` (`6.32 câu/s`) |
| **Baseline Seq2Seq LSTM (`hung`)** *(E20)* | `26.31M` | `test` | Greedy (`k=1`) | `2.3850 / 10.86` | `26.00` | `61.16 / 34.79 / 20.81 / 12.64` | `0.9506` | `6.01s` (`210.98 câu/s`) |
| **Transformer Pre-LN** *(E30)* | **`11.48M`** | `test` | **Greedy (`k=1`)** | **`2.2009 / 9.03`** | **`27.24`** *(+1.24)* | **`61.87 / 35.81 / 21.83 / 13.61`** | `0.9564` | `32.68s` (`38.80 câu/s`) |
| **Baseline Seq2Seq LSTM (`hung`)** *(E20)* | `26.31M` | `test` | Beam (`k=4, α=0.6`) | `2.3850 / 10.86` | `27.19` | `61.87 / 35.84 / 21.69 / 13.39` | `0.9597` | `60.71s` (`20.89 câu/s`) |
| **Transformer Pre-LN** *(E30)* | **`11.48M`** | `test` | **Beam (`k=4, α=0.6`)** | **`2.2009 / 9.03`** | **`27.93`** *(+0.74)* | **`62.37 / 36.52 / 22.49 / 14.23`** | `0.9559` | `534.57s` (`2.37 câu/s`) |

*(Signature SacreBLEU đồng nhất cho tất cả phép đo: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`.)*

### 3.2. Phân tích BLEU theo Nhóm Độ dài Câu (`Transformer Pre-LN`)

| Tập & Chiến lược | `1–10` từ *(câu)* | `11–20` từ *(câu)* | `21–35` từ *(câu)* | `>35` từ *(câu)* |
| :--- | :---: | :---: | :---: | :---: |
| **`val` — Greedy (`k=1`)** | `27.99` *(429)* | `24.44` *(622)* | `24.71` *(395)* | `22.79` *(107)* |
| **`val` — Beam (`k=4, α=0.6`)** | `27.90` *(-0.09)* | `24.81` *(+0.37)* | **`25.62`** *(+0.91)* | **`23.76`** *(+0.97)* |
| **`test` — Greedy (`k=1`)** | `29.35` *(292)* | `28.67` *(445)* | `26.98` *(363)* | `25.85` *(168)* |
| **`test` — Beam (`k=4, α=0.6`)** | `29.24` *(-0.11)* | **`29.36`** *(+0.69)* | **`27.92`** *(+0.94)* | **`26.47`** *(+0.62)* |

- **Beam Search phát huy tác dụng mạnh nhất ở câu trung bình và dài (`>= 11` từ):** Ở nhóm `21–35` và `>35` từ, Beam Search cải thiện thêm **`+0.62` tới `+0.97` BLEU**, đồng thời giữ chất lượng dịch ở câu rất dài `>35` từ (`26.47` BLEU trên `test`) vẫn cao hơn cả điểm trung bình của câu ngắn ở nhiều mô hình yếu.

---

## 4. Đối chứng Sức khỏe Nội tại (`Pre-LN` vs `Post-LN Collapse`)

Đo trên cùng câu dài đầu tiên của tập `val` (`S = 103` token, mức Entropy phân phối đều lý thuyết $\ln(103) = 4.635$ — xem thêm [`10_postln_collapse_diagnosis_report.md`](10_postln_collapse_diagnosis_report.md)):

| Chỉ số nội tại | Post-LN Collapse (`best_model.pt`, E8) | **Pre-LN mới (`best_model.pt`, E30)** | Ý nghĩa |
| :--- | :---: | :---: | :--- |
| **`EncoderLayer 3` `std_across_pos`** | `0.0037` | **`3.5336`** | Khả năng phân biệt từng token nguồn phục hồi **~955×** |
| **`enc_out` Mean Pairwise Cosine Sim** | `0.9972` *(suy biến hạng 1)* | **`0.2447`** | Vector các từ nguồn độc lập, giàu thông tin |
| **`decoder_cross` Entropy (4 tầng)** | `[4.634, 4.634, 4.634, 4.634]` | **`[2.775, 1.898, 1.852, 1.979]`** | Cross-Attention hội tụ sắc nét vào đúng từ nguồn |

---

## 5. Phân tích Định tính Bản dịch Mẫu (`test`, Beam `k=4, α=0.6`)

| STT | Câu nguồn (`src`), Tham chiếu (`ref`), LSTM vs. Transformer Pre-LN | Nhận xét chuyên môn |
| :---: | :--- | :--- |
| **0** | **SRC:** *When I was little , I thought my country was the best on the planet , and I grew up singing a song called " Nothing To Envy . "*<br/>**LSTM (`hung`):** *Khi tôi còn nhỏ , tôi nghĩ đất nước của mình là tốt nhất trên hành tinh , và tôi lớn lên hát một bài hát được gọi là " Không có gì "*<br/>**Transformer Pre-LN:** *Khi tôi còn nhỏ , tôi nghĩ đất nước tôi là người tốt nhất trên hành tinh , và tôi lớn lên hát một bài hát gọi là " **Không có gì để có thể ghen tị** . "*<br/>**REF:** *Khi tôi còn nhỏ , Tôi nghĩ rằng BắcTriều Tiên là đất nước tốt nhất trên thế giới và tôi thường hát bài " Chúng ta chẳng có gì phải ghen tị . "* | Transformer dịch trọn vẹn cụm tiêu đề khó **"Nothing To Envy"** (*Không có gì để có thể ghen tị*), trong khi Baseline LSTM của Hưng bị cắt cụt mất vế *"To Envy"* và bỏ dấu chấm cuối câu. |
| **2** | **SRC:** *In school , we spent a lot of time studying the history of Kim Il-Sung , but we never learned much about the outside world , except that America , South Korea , Japan are the enemies . *<br/>**LSTM (`hung`):** *Trong trường học , chúng tôi dành rất nhiều thời gian nghiên cứu **lịch sử của lịch sử KISung** , nhưng chúng tôi chưa bao giờ học được nhiều về thế giới bên ngoài **ngoại ô** ngoại trừ nước Mỹ , Hàn Quốc , Nhật Bản là kẻ thù . *<br/>**Transformer Pre-LN:** *Trong trường học , chúng tôi dành rất nhiều thời gian nghiên cứu lịch sử của **Kim Iung** , nhưng chúng tôi chưa bao giờ học được nhiều về thế giới bên ngoài , ngoại trừ Mỹ , Hàn Quốc , Nhật Bản là kẻ thù . * | Transformer giữ cấu trúc mệnh đề phức sạch sẽ (không lặp cụm *"lịch sử của lịch sử"* và không bịa thêm *"ngoại ô"* như LSTM); cả hai mô hình cỡ `8k` BPE đều còn lỗi phiên âm tên riêng hiếm (*"Kim Il-Sung"* $\to$ *"Kim Iung"* / *"KISung"*). |
| **3** | **SRC:** *Although I often wondered about the outside world , I thought I would spend my entire life in North Korea , until everything suddenly changed . *<br/>**LSTM (`hung`):** *Mặc dù tôi thường tự hỏi về thế giới bên ngoài , tôi nghĩ rằng tôi sẽ dành toàn bộ cuộc sống ở Bắc Triều Tiên , **cho đến** mọi thứ đột nhiên thay đổi . *<br/>**Transformer Pre-LN:** *Mặc dù tôi thường băn khoăn về thế giới bên ngoài , tôi nghĩ rằng tôi sẽ dành toàn bộ cuộc đời ở Bắc Triều Tiên , **cho đến khi** mọi thứ đột ngột thay đổi . * | Tự nhiên, chuẩn xác hoàn toàn cả thì, liên từ (*"cho đến khi"* thay vì thiếu *"khi"* ở LSTM) và mạch liên kết câu. |
| **5** | **SRC:** *My family was not poor , and myself , I had never experienced hunger . *<br/>**LSTM (`hung`):** *Gia đình tôi không nghèo , **và tôi , tôi** chưa bao giờ trải qua cơn đói .*<br/>**Transformer Pre-LN:** *Gia đình tôi không nghèo , và **bản thân tôi , tôi chưa bao giờ trải qua cơn đói** .*<br/>**REF:** *Gia đình của tôi không nghèo , và bản thân tôi thì chưa từng phải chịu đói .* | Transformer giữ trọn sắc thái nhấn mạnh *"myself, I had never..."* $\to$ *"bản thân tôi, tôi chưa bao giờ..."*, trong khi LSTM lặp đại từ gượng (*"và tôi , tôi"*). |

*(Nhược điểm chung còn sót ở từ vựng `8k` BPE: cụm từ hiếm như `"public execution"` ở câu 4 bị dịch chệch thành `"cuộc hành xử công nghiệp"` — sẽ được khảo sát sâu hơn trong Notebook Phân tích lỗi Tuần 5.)*

---

## 6. Tổng kết & Định hướng Bước tiếp theo (Tuần 4–5)

- **Kết luận Giai đoạn 3:** Mô hình **Transformer Small Pre-LN tự cài đặt từ đầu** (`11.48M` params) đã vượt trội toàn diện Baseline Seq2Seq Bi-LSTM của Hưng (`hung_baseline_lstm`, `26.31M` params — ít hơn `56.4%` tham số) trên mọi thước đo chất lượng:
  - `val`: **`+0.96` Greedy BLEU** (`24.63` vs `23.67`), **`+0.31` Beam BLEU** (`25.25` vs `24.94`), `val_ppl` giảm từ `12.25` xuống **`10.49`**.
  - `test`: **`+1.24` Greedy BLEU** (`27.24` vs `26.00`), **`+0.74` Beam BLEU** (`27.93` vs `27.19`), `test_ppl` giảm từ `10.86` xuống **`9.03`**.
- **Lưu ý tốc độ suy luận:** Huấn luyện Transformer nhanh gấp **5.70×** LSTM mỗi epoch theo log W&B (`104.19s` vs `594.21s`), nhưng `beam_search_transformer` (`2.37 câu/s` trên `test`) hiện tính lại toàn bộ tiền tố mỗi bước (chưa cài KV Cache) nên chậm hơn LSTM (`20.89 câu/s`) khi chạy Beam Search.
- **Định hướng Tuần 4 (Ablation Study) & Tuần 5:**
  1. Khảo sát Post-LN ổn định (`norm_first=false` + `factor=0.5` + `grad_accum_steps=4`), số layers/heads, `relu` vs `gelu`, hoặc chạy Pre-LN dài hơn (`40` epochs vì Epoch 30 vẫn đang tăng).
  2. Xây dựng module trực quan hóa Attention Heatmap (`src/visualization/attention_plot.py` & `scripts/translate.py`) để đối chiếu trực quan bản đồ gióng hàng 4 head giữa Transformer Pre-LN và Seq2Seq LSTM.
