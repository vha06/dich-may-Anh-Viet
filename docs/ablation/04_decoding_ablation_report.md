# Báo cáo Thí nghiệm Ablation #4: Chiến lược Giải mã Beam Search (`beam_size` $k$ & `length_penalty` $\alpha$) — Đề tài 8: Dịch máy Anh–Việt

> **Tài liệu lưu trữ (Giai đoạn 4 — Ablation Study):** Khảo sát có kiểm soát các siêu tham số giải mã hậu huấn luyện (`beam_size` $k \in \{1, 2, 4, 6\}$ và `length_penalty` $\alpha \in \{0.0, 0.6, 0.8, 1.0, 1.2\}$) trên checkpoint tốt nhất của mô hình chuẩn `ha_transformer_small_preln` (`Epoch 30`), tuân thủ nghiêm ngặt **nguyên tắc chống rò rỉ dữ liệu** (dò toàn bộ trên `val tst2012`, chỉ xác nhận duy nhất 1 lần trên `test tst2013` kèm Paired Bootstrap $N = 1000$).  
> **Cấu hình & Mã nguồn liên quan:** [`scripts/ablation_decoding.py`](../../scripts/ablation_decoding.py), [`scripts/evaluate.py`](../../scripts/evaluate.py), [`src/evaluation/decode.py`](../../src/evaluation/decode.py), [`configs/transformer_small_preln.yaml`](../../configs/transformer_small_preln.yaml)  
> **Tham chiếu tiền đề:** [`01_postln_vs_preln_ablation_report.md`](01_postln_vs_preln_ablation_report.md), [`02_heads_ablation_report.md`](02_heads_ablation_report.md), [`03_layers_ablation_report.md`](03_layers_ablation_report.md)  
> **Artifacts cục bộ (`gitignore`):** `outputs/ablation/decoding/ablation_decoding_summary.json`, `outputs/ablation/decoding/decoding_sweep.pdf`, `outputs/ablation/decoding/decoding_sweep_preview.png`, `outputs/ablation/decoding/{val,test}_*.json`

---

## 1. Động cơ, Giao thức Chống rò rỉ & Kiểm định Tham số $\alpha = 0.0$

Mặc dù không cần huấn luyện lại trọng số, các thí nghiệm trước cho thấy `ha_transformer_small_preln` (giải mã mặc định $k = 4, \alpha = 0.6$) vẫn chịu hiện tượng **dịch hơi ngắn** trên tập `test` (`BP = 0.9559`, đặc biệt nhóm câu `>35` từ chỉ đạt `BP = 0.9376` với `26.47` BLEU). Thí nghiệm Ablation #4 nhằm trả lời hai câu hỏi thực nghiệm:
1. **Đánh đổi Độ rộng tìm kiếm vs. Độ trễ (*Sweep 1*):** Mở rộng `beam_size` $k \in \{1, 2, 4, 6\}$ ($\alpha = 0.6$) mang lại bao nhiêu điểm BLEU so với chi phí suy luận trên RTX 4060?
2. **Kiểm soát Độ dài (*Sweep 2*):** Hệ số phạt độ dài Wu et al. (2016), $LP(Y) = \left(\frac{5 + |Y|}{6}\right)^{\alpha}$, ở mức nào giúp khắc phục thiên lệch câu ngắn của Beam Search mà chưa gây dịch thừa chữ (`length_ratio > 1.0`)?

### Kiểm định kỹ thuật & Giao thức thực hiện
- **Tránh bẫy giá trị `0.0` bị hiểu là `False`:** Kiểm tra mã nguồn cho thấy [`scripts/evaluate.py`](../../scripts/evaluate.py) kiểm tra `length_penalty if length_penalty is not None` (không dùng toán tử `or`), và `_length_penalty_denom` trong [`src/evaluation/decode.py`](../../src/evaluation/decode.py) trả về `1.0` khi `alpha == 0.0`. Khẳng định qua log thực chạy trên `val`: `val_beam_k4_a0.0.json` ghi nhận `length_penalty = 0.0`, rút tổng độ dài xuống `32,900` token (so với `33,338` ở $\alpha = 0.6$) và **thay đổi đầu ra ở `280 / 1,553` câu (`18.0%`)**.
- **Giao thức chống rò rỉ dữ liệu:** Toàn bộ Sweep 1, Sweep 2 và kiểm chứng tổ hợp $(k^*, \alpha^*)$ đều chạy **duy nhất trên `val` (`tst2012`, `1,553` câu, `ref_len = 34,327`)**; tập `test` (`tst2013`, `1,268` câu, `ref_len = 33,722`) chỉ được mở khóa **1 lần duy nhất** cho cặp thắng chung cuộc $(k^*, \alpha^*)$. *(Lưu ý: `val_loss = 2.3500 / PPL = 10.49` và `test_loss = 2.2000 / PPL = 9.03` chỉ phụ thuộc trọng số mô hình ở teacher-forcing, không đổi theo chiến lược giải mã).*

---

## 2. Sweep 1: Ảnh hưởng của `beam_size` ($k \in \{1, 2, 4, 6\}$, $\alpha = 0.6$) & Kiểm tra Ổn định Tốc độ GPU

| Cấu hình (`val`) | BLEU | `BLEU exact` | chrF2++ | `P1 / P2 / P3 / P4` | BP | `length_ratio`<br/>(`sys_len / ref_len`) | Tốc độ gốc<br/>*(phần lịch sử)* | Tốc độ cùng phiên<br/>*(RTX 4060)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`k = 1` (Greedy)** | `24.63` | `24.6265` | `43.68` | `58.01 / 32.55 / 19.11 / 11.45` | `0.9713` | `0.9717` (`33,357`) | `80.89 sent/s` (`19.20s`) | **`61.38 sent/s`** (`25.30s`) |
| **`k = 2`, $\alpha = 0.6$** | `25.10` | `25.1008` | `44.16` | `58.40 / 33.03 / 19.44 / 11.77` | `0.9739` | `0.9742` (`33,442`) | — | `2.60 sent/s` (`598.13s`*) |
| **`k = 4`, $\alpha = 0.6$** *(Mặc định)* | `25.25` | `25.2485` | `44.31` | `58.71 / 33.30 / 19.66 / 11.91` | `0.9708` | `0.9712` (`33,338`) | `6.32 sent/s` (`245.91s`) | **`4.65 sent/s`** *(TB 4 lượt)* |
| **`k = 6`, $\alpha = 0.6$** *(Thắng Sweep 1)* | **`25.28`** | **`25.2840`** | **`44.35`** | **`58.79 / 33.42 / 19.74 / 12.00`** | `0.9680` | `0.9685` (`33,247`) | — | **`4.70 sent/s`** (`330.62s`) |

> **Kiểm tra ổn định tốc độ giữa các phiên (Cross-Session GPU Check):**  
> So sánh tốc độ trung bình của 4 lượt `k = 4` mới trong Sweep 2 (**`4.65 sent/s`**, dao động rất chặt `4.42–4.95 sent/s`) với file `eval_val_beam.json` lịch sử (`6.32 sent/s`) cho thấy độ lệch phiên là **`26.46%`** (vượt ngưỡng `5%`). Script đã tự động chạy lại Greedy (`k = 1`) trong cùng phiên, ghi nhận **`61.38 sent/s`** (giữ nguyên tuyệt đối `24.63` BLEU) để dựng trục tốc độ đồng nhất trên Panel (a).  
> *(\*Ghi chú riêng cho `k = 2`: lượt chạy đầu phiên mất `598.13s` = `2.60 sent/s` do trạng thái GPU khởi động lạnh/tải nền tức thời đầu phiên, trước khi toàn bộ 6 lượt beam kế tiếp ổn định quanh `313–359s` tức `4.33–4.95 sent/s`.)*

### Phân tích Sweep 1
1. **Bước nhảy lớn nhất nằm ở Greedy → Beam (`k = 1 → 4`):** Chỉ cần chuyển từ Greedy sang `k = 2` đã tăng **`+0.47` BLEU**, và lên `k = 4` tăng tổng cộng **`+0.62` BLEU** ($p = 0.001$ trên Paired Bootstrap $N = 1000$).
2. **Hiệu suất biên bão hòa & "nghịch lý ngắn dần" khi tăng $k$ ở $\alpha = 0.6$:** Từ `k = 4` lên `k = 6`, cả BLEU (`+0.03` làm tròn / `+0.0355` exact) lẫn chrF2++ (`+0.04`) chỉ tăng rất nhẹ và **chưa có ý nghĩa thống kê đơn lẻ** ($p = 0.2358$ cho BLEU, $p = 0.1758$ cho chrF2++). Nguyên nhân lộ rõ qua hai cột cuối: khi $k$ tăng từ `2 → 4 → 6`, **precision 4-gram tăng liên tục** (`11.77 → 11.91 → 12.00`), nhưng **`length_ratio` lại tụt dần (`0.9742 → 0.9712 → 0.9685`)** khiến `BP` giảm theo (`0.9739 → 0.9680`). Tìm kiếm rộng hơn giúp mô hình tìm được câu xác suất cao hơn — nhưng ở $\alpha = 0.6$, các câu xác suất cao ấy lại ngắn hơn tham chiếu!
3. **Vách ngăn độ trễ giữa `k = 1` và `k >= 2`:** Greedy chạy hoàn toàn song song theo batch (`61.38 sent/s`, `16.3 ms/câu`), nhanh gấp **`~13.2×`** so với Beam Search (`4.65–4.70 sent/s`, `213–215 ms/câu`). Lý do kiến trúc nằm ở [`beam_search_transformer`](../../src/evaluation/decode.py): hàm giải mã đang song song hóa Encoder nhưng lặp **tuần tự từng câu trong Python** cho vòng lặp beam (`num_active <= k`), khiến độ trễ chi phối chủ yếu bởi chi phí gọi nhân CUDA từng câu chứ không còn nhạy mạnh giữa `k = 4` (`4.65/s`) và `k = 6` (`4.70/s` / `4.33/s` khi $\alpha=1.2$).

---

## 3. Sweep 2: Phạt Độ dài `length_penalty` ($\alpha \in \{0.0, 0.6, 0.8, 1.0, 1.2\}$, $k = 4$)

| `length_penalty` ($\alpha$) | BLEU | `BLEU exact` | chrF2++ | `P1 / P2 / P3 / P4` | BP | `length_ratio` | `sys_len` | Thay đổi vs. $\alpha = 0.6$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.0`** *(Không phạt)* | `24.88` | `24.8808` | `44.00` | **`59.01`** / `33.38 / 19.61 / 11.80` | `0.9576` | `0.9584` | `32,900` | `-0.37` BLEU ($p = 0.001$) |
| **`0.6`** *(Mặc định)* | `25.25` | `25.2485` | `44.31` | `58.71 / 33.30 / 19.66 / 11.91` | `0.9708` | `0.9712` | `33,338` | *Mốc so sánh* |
| **`0.8`** | `25.34` | `25.3380` | `44.43` | `58.59 / 33.24 / 19.62 / 11.89` | `0.9760` | `0.9763` | `33,512` | `+0.09` BLEU |
| **`1.0`** | `25.42` | `25.4196` | `44.48` | `58.43 / 33.14 / 19.59 / 11.89` | `0.9809` | `0.9811` | `33,679` | `+0.17` BLEU |
| **`1.2`** *(Thắng Sweep 2)* | **`25.42`** | **`25.4203`** | **`44.53`** | `58.22 / 32.95 / 19.47 / 11.80` | **`0.9867`** | **`0.9868`** | **`33,873`** | **`+0.17` BLEU** ($p = 0.006$, chrF2++ $+0.23$ $p=0.001$) |

### Cơ chế đánh đổi `BP` vs. `length_ratio` & `Precision`
- **Tác hại của $\alpha = 0.0$:** Dù đạt precision 1-gram cao nhất (`59.01%`) vì chỉ giữ những cụm từ chắc ăn nhất và kết thúc sớm bằng `<eos>`, tổng độ dài bị hụt `-1,427` từ so với tham chiếu (`LR = 0.9584`, `BP = 0.9576`), khiến điểm BLEU rớt xuống `24.88` (`-0.37` so với `0.6` và `-0.54` so với `1.2`).
- **Vì sao BLEU đi ngang ở vùng $\alpha = 1.0 \to 1.2$ dù `length_ratio < 1.0`?** Cả ở `alpha = 1.2`, **`length_ratio = 0.9868` vẫn chưa chạm `1.0000`**, nên `BP` chưa hề bão hòa phẳng mà vẫn còn nhích thêm `+0.0058` (`0.9809 → 0.9867`). Tuy nhiên, phần thưởng độ dài đó đã bị **triệt tiêu vừa đúng** bởi độ sụt precision n-gram (`P1: 58.43 → 58.22`, `P4: 11.89 → 11.80`), phản ánh việc nới quá sâu $\alpha$ bắt đầu chọn những câu dài có thêm từ thừa hoặc lặp ý nhẹ. Ngược lại, `chrF2++` vẫn tăng rõ lên `44.53` (`p = 0.001`), xác nhận bản dịch giàu thông tin nội dung hơn.

![Biểu đồ quét tham số Beam Search trên tập val](assets/decoding_sweep.png)

*(Bản vector ACL chất lượng cao lưu tại `outputs/ablation/decoding/decoding_sweep.pdf`: Panel (a) đối chiếu chất lượng–tốc độ cùng phiên qua $k \in \{1, 2, 4, 6\}$; Panel (b) đối chiếu `Val SacreBLEU` với đồng thời `Brevity Penalty` và `Length Ratio` so với đường tham chiếu `1.00`.)*

---

## 4. Kiểm chứng Tổ hợp $(k^*, \alpha^*) = (6, 1.2)$ trên `val` (Hiệu ứng Cộng hưởng)

Vì Sweep 1 chọn $k^* = 6 \neq 4$ **đồng thời** Sweep 2 chọn $\alpha^* = 1.2 \neq 0.6$, thí nghiệm thực hiện thêm đúng 1 lượt kiểm chứng tổ hợp trên `val`:

| Cấu hình trên `val` (`1,553` câu) | BLEU | `BLEU exact` | chrF2++ | `P1 / P2 / P3 / P4` | BP | `length_ratio` | `p-value` vs. `(4, 0.6)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`(k = 4, alpha = 0.6)`** *(Mặc định)* | `25.25` | `25.2485` | `44.31` | `58.71 / 33.30 / 19.66 / 11.91` | `0.9708` | `0.9712` | — |
| **`(k = 6, alpha = 0.6)`** *(Đổi đơn biến $k$)* | `25.28` | `25.2840` | `44.35` | `58.79 / 33.42 / 19.74 / 12.00` | `0.9680` | `0.9685` | `+0.04` ($p = 0.2358$) |
| **`(k = 4, alpha = 1.2)`** *(Đổi đơn biến $\alpha$)* | `25.42` | `25.4203` | `44.53` | `58.22 / 32.95 / 19.47 / 11.80` | `0.9867` | `0.9868` | `+0.17` ($p = 0.006$) |
| **`(k = 6, alpha = 1.2)`** *(Tổ hợp tối ưu)* | **`25.62`** | **`25.6216`** | **`44.70`** | `58.27 / 33.09 / 19.60 / 11.95` | **`0.9884`** | **`0.9884`** | **`+0.37`** ($p = 0.001$) |

**Phát hiện cộng hưởng quan trọng:** Hiệu ứng kết hợp (`+0.37` BLEU) **lớn hơn tổng hai hiệu ứng đơn lẻ** (`+0.04 + 0.17 = +0.21` BLEU)! Ở $\alpha = 0.6$, tăng beam từ `4 → 6` làm câu bị ngắn thêm (`LR: 0.9712 → 0.9685`), tự kìm hãm lợi ích của không gian tìm kiếm lớn hơn. Khi ghép `k = 6` với `alpha = 1.2`, beam rộng có cơ hội giữ và chọn được các câu dịch vừa **đủ ý (`LR = 0.9884`)** vừa **chính xác hơn hẳn `(4, 1.2)` ở cả P1, P2, P3 lẫn P4** (`33.09 / 19.60 / 11.95` so với `32.95 / 19.47 / 11.80`), đẩy `val_bleu` lên đỉnh **`25.62`** (thay đổi `564 / 1,553` câu so với mặc định).

---

## 5. Xác nhận Duy nhất 1 Lần trên Tập `test` (`tst2013`) & Phân tích Theo Độ dài

Sau khi chốt `(k = 6, alpha = 1.2)` hoàn toàn trên `val`, mô hình được đánh giá **đúng 1 lần** trên `test` (`1,268` câu, `ref_len = 33,722`):

| Chiến lược trên `test` (`tst2013`) | BLEU ($\pm 95\%$ CI) | chrF2++ | `P1 / P2 / P3 / P4` | BP | `length_ratio` | `sys_len` | Tốc độ | `p-value` (Bootstrap $N=1000$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Greedy (`k = 1`)** | `27.24 ± 0.89` | `46.26` | `61.87 / 35.81 / 21.83 / 13.61` | `0.9564` | `0.9573` | `32,283` | `38.80/s` (`32.68s`) | — |
| **Beam mặc định (`k = 4, alpha = 0.6`)** | `27.93 ± 0.91` | `46.86` | **`62.37 / 36.52`** / `22.49` / **`14.23`** | `0.9559` | `0.9568` | `32,266` | `2.37/s` (`534.57s`) | `+0.69` vs Greedy ($p = 0.001$) |
| **Beam tối ưu (`k = 6, alpha = 1.2`)** | **`28.37 ± 0.92`** | **`47.35`** | `62.03 / 36.43` / **`22.51`** / `14.20` | **`0.9732`** | **`0.9735`** | **`32,830`** | `3.87/s` (`327.78s`) | **`+0.44`** vs mặc định ($p = 0.001$)<br/>**`+1.13`** vs Greedy ($p = 0.001$) |

*(Ghi chú: Tổng quát hóa từ `val` sang `test` rất nhất quán: mức tăng từ `(4, 0.6)` lên `(6, 1.2)` là `+0.37` BLEU trên `val` và `+0.44` BLEU trên `test`, thay đổi `512 / 1,268` bản dịch trên `test`; riêng `chrF2++` tăng `+0.49` trên `test` với $p = 0.001$.)*

### Phân rã theo 4 Nhóm Độ dài Câu Nguồn trên `test` (`tst2013`)

| Nhóm độ dài | Số câu | Greedy (`k = 1`)<br/>`BLEU / BP / LR` | Beam mặc định (`4, 0.6`)<br/>`BLEU / BP / LR` | Beam tối ưu (`6, 1.2`)<br/>`BLEU / BP / LR` | Cải thiện BLEU<br/>`(6, 1.2) − (4, 0.6)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`1–10` từ** | `292` (`23.0%`) | `29.35 / 0.9874 / 0.9875` | `29.24 / 0.9720 / 0.9724` | **`30.19` / `0.9939` / `0.9939`** | **`+0.95`** *(hết tụt câu ngắn)* |
| **`11–20` từ** | `445` (`35.1%`) | `28.67 / 0.9641 / 0.9648` | `29.36 / 0.9579 / 0.9587` | **`29.96` / `0.9786` / `0.9789`** | **`+0.60`** |
| **`21–35` từ** | `363` (`28.6%`) | `26.98 / 0.9632 / 0.9639` | `27.92 / 0.9657 / 0.9663` | **`28.20` / `0.9805` / `0.9807`** | **`+0.28`** |
| **`>35` từ** | `168` (`13.3%`) | `25.85 / 0.9326 / 0.9347` | `26.47 / 0.9376 / 0.9395` | **`26.85` / `0.9537` / `0.9547`** | **`+0.38`** (`+1.00` vs Greedy) |

- **Cải thiện đồng đều trên mọi bucket:** Ngay cả ở nhóm câu ngắn `1–10` từ (nơi `(4, 0.6)` trước đây bị tụt nhẹ `0.11` BLEU dưới Greedy do cắt ngắn `BP = 0.9720`), `(6, 1.2)` đã đẩy `BP` lên **`0.9939`** và vọt lên **`30.19` BLEU (`+0.95`)**. Ở nhóm câu rất dài **`>35` từ**, `BP` hồi phục từ `0.9376` lên **`0.9537`**, giúp đạt **`26.85` BLEU** (`+1.00` BLEU so với Greedy), dù vẫn còn dư địa cải thiện ở phần suy hao ngữ cảnh câu siêu dài của bản thân mô hình.

---

## 6. Ví dụ Định tính Minh họa Cơ chế Độ dài (Tập `val`)

1. **Câu ngắn/trung bình bị cắt cụt ở $\alpha = 0.0$ và $\alpha = 0.6$, khôi phục đầy đủ ở $\alpha = 1.2$ (`val #621`, `src = 19` từ, `ref = 22` từ):**
   - **Nguồn:** *"And you often see that problem when it comes down to those long lists of all these funds ."*
   - **Greedy (`24` từ):** *"Và bạn thường thấy vấn đề đó khi nó đi xuống trong những danh sách dài của tất cả những đám tang này ."* *(sai nghĩa từ vựng `funds` → `đám tang`, nhưng giữ đủ cụm danh từ)*
   - **Beam `(k=4, α=0.0)` (`17` từ):** *"Và bạn thường thấy vấn đề đó khi nó đi xuống tận những đám tang dài ."* — **Bỏ rơi hoàn toàn cụm `"của tất cả ... này"` để đổi lấy chuỗi ngắn ít token hơn.**
   - **Beam `(k=4, α=0.6)` (`18` từ):** *"Và bạn thường thấy vấn đề đó khi nó đi xuống tận những đám tang dài này ."* — Vẫn giữ nhịp cắt gọn cụm giữa câu.
   - **Beam `(k=6, α=1.2)` (`24` từ):** *"Và bạn thường thấy vấn đề đó khi nó đi xuống trong những danh sách dài của tất cả những đám tang này ."* — Khôi phục trọn vẹn cấu trúc *"danh sách dài của tất cả..."* tương đương tham chiếu.

2. **Câu 27 từ bị rút gọn thiếu chủ–vị phụ ở $\alpha = 0.0$ (`val #1037`, `src = 27` từ, `ref = 32` từ):**
   - **Nguồn:** *"We 're sort of on this line in a transition from the way the world used to be to some new way that the world is ."*
   - **Beam `(k=4, α=0.0)` (`28` từ):** *"Chúng ta đang ở trên đường này trong một sự chuyển tiếp từ cách mà thế giới đã từng là một cách mới mà thế giới là ."* — Bị nuốt mất vế động từ `"used to be to"` khiến hai mệnh đề dính làm một.
   - **Beam `(k=6, α=1.2)` (`33` từ):** *"Chúng ta đang ở trên đường này trong một sự chuyển tiếp từ cách mà thế giới được sử dụng để trở thành một cách mới mà thế giới là thế giới ."* — Giữ đầy đủ cấu trúc hai vế *"từ ... để trở thành ..."*, tránh cắt ghép cụt ý (mặc dù phần đuôi *"thế giới là thế giới"* minh họa đúng hiện tượng đánh đổi precision nhỏ đã thấy ở mục 3).

3. **Câu dài `>35` từ bắt đầu bộc lộ giới hạn lặp nhẹ khi $\alpha = 1.2$ (`val #818`, `src = 45` từ, `ref = 63` từ):**
   - Với các câu rất dài, $\alpha = 0.0$ đạt `58` từ (gần sát Greedy `52` từ) nhưng đôi khi thay cụm dài bằng 1 từ khái quát; lên $\alpha = 0.6 \to 1.2$, độ dài tiệm cận `63–64` từ sát tham chiếu (`63`), nhưng thỉnh thoảng xuất hiện lặp cụm ngắn cuối câu (*"cái chết và cái chết"* thay vì *"cái chết và chết"*), giải thích chính xác vì sao `P1` giảm nhẹ `58.71 → 58.27` khi `LR` tiến sát `1.0`.

---

## 7. Khuyến nghị Thực tiễn & Bước Tiếp theo

- **Chốt cấu hình suy luận tối ưu chất lượng (Offline / Báo cáo cuối kỳ):** Cập nhật cấu hình suy luận cho `ha_transformer_small_preln` sang **`beam_size = 6, length_penalty = 1.2`**, nâng điểm chuẩn trên tập kiểm tra `IWSLT'15 En–Vi tst2013` từ `27.93` lên **`28.37` BLEU** (**`47.35` chrF2++**), gần như không tốn thêm thời gian so với `k = 4` vì phần giải mã tuần tự theo câu bị chi phối bởi overhead Python.
- **Chốt cấu hình tối ưu độ trễ (Realtime / Demo):** Khi cần độ trễ thấp (`16.3–25.8 ms/câu`, `38.8–61.4 sent/s`), sử dụng **Greedy (`k = 1`)** (`27.24` BLEU trên `test`), chỉ hy sinh `1.13` BLEU để đổi lấy tốc độ nhanh hơn **`~10–13×`**.
- **Gợi ý tối ưu kỹ thuật ngoài phạm vi Ablation:** Nếu sau Giai đoạn 4 nhóm cần tăng tốc Beam Search cho Giai đoạn 5 (Error Analysis & Demo), việc vector hóa vòng lặp beam theo batch kết hợp **KV-cache** trong Decoder có thể thu hẹp đáng kể khoảng cách tốc độ `10–13×` hiện tại giữa Beam và Greedy.
