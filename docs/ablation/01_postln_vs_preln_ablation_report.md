# Báo cáo Thí nghiệm Ablation #1: Đối chứng 3 Mức Vị trí LayerNorm (`Post-LN` vs. `Pre-LN`) — Đề tài 8: Dịch máy Anh–Việt

> **Tài liệu lưu trữ (Giai đoạn 4 — Ablation Study):** Báo cáo kiểm soát đơn biến nhằm tách bạch ảnh hưởng thuần túy của vị trí chuẩn hóa lớp (**Post-LN** vs. **Pre-LN**) trên kiến trúc Transformer-Small (`d_model=256`, `4` tầng, `4` heads, `d_ff=1024`), đối chứng trên **3 mô hình**: *(1) Post-LN gốc (Collapse)*, *(2) Controlled Post-LN (khớp 100% siêu tham số với Pre-LN)*, và *(3) Pre-LN chuẩn*.  
> **Cấu hình & Mã nguồn liên quan:** [`configs/transformer_small.yaml`](../../configs/transformer_small.yaml), [`configs/ablation/transformer_ablation_postln.yaml`](../../configs/ablation/transformer_ablation_postln.yaml), [`configs/transformer_small_preln.yaml`](../../configs/transformer_small_preln.yaml), [`src/models/transformer/transformer.py`](../../src/models/transformer/transformer.py), [`src/models/transformer/layers.py`](../../src/models/transformer/layers.py)  
> **Tham chiếu tiền đề:** [`docs/transformer/10_postln_collapse_diagnosis_report.md`](../transformer/10_postln_collapse_diagnosis_report.md), [`docs/transformer/11_preln_training_eval_report.md`](../transformer/11_preln_training_eval_report.md)  
> **Artifacts cục bộ (`gitignore`):** `outputs/ablation/postln/ablation_postln_analysis.json`, `outputs/ablation/postln/history.json`, `outputs/ablation/postln/eval_{val,test}_{greedy,beam}.json`, `checkpoints/ablation/postln/best_model.pt`

---

## 1. Động cơ & Thiết kế Kiểm soát Biến (*Giải quyết "Bẫy kiểm soát biến"*)

Ở Giai đoạn 3, bản thử nghiệm **Post-LN gốc** (`ha_transformer_small`) gặp hiện tượng *Rank Collapse* và dừng sớm ở Epoch 14 (`val_bleu` đạt đỉnh `5.53` rồi sụp về `1.89`), trong khi bản **Pre-LN** (`ha_transformer_small_preln`) đạt `24.63` `val` Greedy BLEU và `27.93` `test` Beam BLEU. Tuy nhiên, nếu chỉ so thẳng hai lần chạy này thì **chưa phải một thí nghiệm Ablation có kiểm soát**, vì giữa hai cấu hình đã thay đổi đồng thời **4 biến**:

| Biến cấu hình | (1) Post-LN gốc *(Collapse)* | (2) **Controlled Post-LN** *(Mới — Ablation #1)* | (3) Pre-LN chuẩn *(Baseline chính)* |
| :--- | :---: | :---: | :---: |
| **Tên thí nghiệm (`W&B`)** | `ha_transformer_small` | **`ha_ablation_postln`** | `ha_transformer_small_preln` |
| **Vị trí LayerNorm (`norm_first`)** | `false` *(Post-LN)* | **`false` *(Post-LN)*** | `true` *(Pre-LN + `final_norm`)* |
| **Tham số duy nhất (`unique`)** | `11,476,800` | `11,476,800` | `11,477,824` *(+1,024 ở `final_norm`)* |
| **Batch hiệu dụng** | `64 × 1 = 64` | **`64 × 4 = 256`** | `64 × 4 = 256` |
| **Bộ tối ưu & Weight Decay** | `Adam` (`wd = 0.0`) | **`AdamW` (`wd = 1.0e-4`)** | `AdamW` (`wd = 1.0e-4`) |
| **Lịch Noam LR** | `warmup=4000`, `factor=1.0` *(đỉnh `9.88e-4`)* | **`warmup=1000`, `factor=0.4` *(đỉnh `7.91e-4`)*** | `warmup=1000`, `factor=0.4` *(đỉnh `7.91e-4`)* |
| **Dữ liệu, Dropout, LS, AMP** | `IWSLT'15`, `0.2`, `0.1`, `bfloat16` | `IWSLT'15`, `0.2`, `0.1`, `bfloat16` | `IWSLT'15`, `0.2`, `0.1`, `bfloat16` |

- **Ý nghĩa thiết kế:** Khi so **(2) Controlled Post-LN** với **(3) Pre-LN chuẩn**, mọi yếu tố về dữ liệu, batch hiệu dụng (`256`), `AdamW`, `NoamScheduler`, `seed=42`, phần cứng (`RTX 4060`) được khóa **giống nhau 100%**, chỉ biến đổi **duy nhất `norm_first` (`false` vs. `true`)**. Đồng thời, so **(1)** với **(2)** cho thấy vai trò tách biệt của **công thức tối ưu hóa (`bs=256 + AdamW + LR dịu`)** đối với sự ổn định của Post-LN.

---

## 2. Động lực học Huấn luyện (3 Mức Đối chứng)

### 2.1. Tổng quan Quá trình Hội tụ & Chi phí Tài nguyên

| Chỉ số | (1) Post-LN gốc *(Collapse)* | (2) Controlled Post-LN | (3) Pre-LN chuẩn | Nhận xét chính |
| :--- | :---: | :---: | :---: | :--- |
| **Số epoch đã chạy** | `14` *(Early Stopping)* | `30` *(Hoàn tất)* | `30` *(Hoàn tất)* | `bs=256 + AdamW` giải cứu Post-LN khỏi sụp đổ |
| **Best Epoch / Best `val_bleu`** | `E8` / `5.53` | `E30` / `24.19` | `E30` / **`24.63`** | Chênh trên `val` Greedy cuối kỳ: `+0.44` cho Pre-LN |
| **Min `val_loss` / Min `val_ppl`** | `3.5173` / `33.69` | `2.3914` / `10.93` | **`2.3500` / `10.49`** | Pre-LN hạ Perplexity thấp hơn `0.44` |
| **Epoch đầu đạt `val_bleu >= 15.0`** | *Không đạt* | `Epoch 7` (`15.29`) | **`Epoch 4`** *(~`E4`: `>16.4`)* | Pre-LN cán mốc `15` BLEU sớm hơn **3 epoch** |
| **Epoch đầu đạt `val_bleu >= 20.0`** | *Không đạt* | `Epoch 12` | **`Epoch 7`** (`20.31`) | Pre-LN cán mốc `20` BLEU sớm hơn **5 epoch** |
| **`grad_norm` tại `E1` / `E2`** | `1.3132` / `1.1008` *(> clip `1.0`)* | `0.9557` / `0.8884` | **`0.6287` / `0.5285`** | `grad_norm` E1 của Pre-LN thấp hơn **34.2%** |
| **`grad_norm` `max` / `final`** | `1.3132` / `1.0283` | `0.9557` / `0.6238` | **`0.6287` / `0.4623`** | Gradient của Pre-LN êm và ổn định xuyên suốt |
| **Tổng thời gian Train / Val** | `1,267.35s` / `436.46s` | `3,316.55s` / `731.20s` | `3,125.76s` / `842.22s` | Xấp xỉ nhau (`~66–67 phút` trọn 30 epoch) |
| **Peak GPU VRAM (`RTX 4060`)** | `2,272.4 MB` | `2,316.7 MB` | `2,332.4 MB` | Tương đương nhau (`~2.26 GB`) |

### 2.2. Diễn biến Chi tiết qua Các Mốc Epoch Tiêu biểu

| Epoch | Post-LN gốc *(Collapse)*<br/>`val_loss / BLEU / gnorm` | **Controlled Post-LN**<br/>`train_loss / val_loss / BLEU / gnorm` | **Pre-LN chuẩn**<br/>`train_loss / val_loss / BLEU / gnorm` | Chênh `val_bleu`<br/>`(Pre − Post Ctrl)` |
| :---: | :---: | :---: | :---: | :---: |
| **E1** | `4.6366 / 2.21 / 1.3132` | `6.9276 / 5.3212 / 1.29 / 0.9557` | `6.7347 / 4.8148 / 2.76 / 0.6287` | **`+1.47`** |
| **E2** | `4.1081 / 3.03 / 1.1008` | `5.5675 / 4.3713 / 2.99 / 0.8884` | `5.1588 / 3.8760 / 8.10 / 0.5285` | **`+5.11`** |
| **E3** | `3.8342 / 3.78 / 0.9110` | `4.9969 / 3.8861 / 5.28 / 0.7642` | `4.5174 / 3.3098 / 13.37 / 0.4912` | **`+8.09`** |
| **E5** | `3.6469 / 4.82 / 0.8992` | `4.3880 / 3.2804 / 11.63 / 0.7312` | `3.9516 / 2.8846 / 17.93 / 0.4724` | **`+6.30`** |
| **E8** | `3.5371 / 5.53 / 0.9446` *(Peak)* | `3.9356 / 2.8843 / 16.88 / 0.6888` | `3.6286 / 2.6560 / 20.92 / 0.4562` | **`+4.04`** |
| **E10** | `3.5326 / 5.22 / 0.9780` | `3.7658 / 2.7621 / 18.82 / 0.6744` | `3.5139 / 2.5773 / 21.76 / 0.4522` | **`+2.94`** |
| **E14** | `4.1452 / 1.89 / 1.0283` *(ES)* | `3.5573 / 2.5990 / 20.95 / 0.6432` | `3.3722 / 2.4847 / 22.74 / 0.4472` | **`+1.79`** |
| **E15** | — | `3.5211 / 2.5802 / 21.83 / 0.6415` | `3.3480 / 2.4638 / 23.16 / 0.4503` | **`+1.33`** |
| **E20** | — | `3.3815 / 2.4846 / 22.85 / 0.6238` | `3.2514 / 2.4094 / 23.51 / 0.4519` | **`+0.66`** |
| **E25** | — | `3.2918 / 2.4286 / 23.48 / 0.6221` | `3.1862 / 2.3712 / 24.21 / 0.4564` | **`+0.73`** |
| **E30** | — | `3.2276 / 2.3914 / 24.19 / 0.6238` | `3.1386 / 2.3500 / 24.63 / 0.4623` | **`+0.44`** |

**Nhận xét động lực học:**
- **Hiệu ứng giải cứu từ công thức tối ưu (`(1) -> (2)`):** Đổi sang batch lớn (`256`), `AdamW` và giảm đỉnh LR từ `9.88e-4` xuống `7.91e-4` đủ sức giữ `grad_norm` của Post-LN dưới ngưỡng cắt `1.0` (`0.9557` ở E1 thay vì `1.3132`), giúp mô hình vượt qua pha đầu an toàn và phục hồi trọn vẹn quỹ đạo hội tụ tới Epoch 30.
- **Lợi thế pha đầu đúng theo lý thuyết Xiong et al. (2020) (`(2) -> (3)`):** Ở các epoch đầu (`E1–E5`), Pre-LN tách biệt rõ rệt nhờ nhánh dư thông suốt (*residual highway*), bứt lên **`+8.09` BLEU** tại Epoch 3 (`13.37` vs `5.28`) và đạt ngưỡng `20` BLEU sớm hơn **5 epoch**. Sau Epoch 15, Controlled Post-LN tăng tốc đuổi sát trên `val` (thu hẹp từ `-1.33` xuống `-0.44` tại E30).

---

## 3. Chất lượng Dịch & Kiểm định Ý nghĩa Thống kê (`Paired Bootstrap, N = 1000`)

Cả hai checkpoint ở **Epoch 30** (`checkpoints/ablation/postln/best_model.pt` và `checkpoints/transformer_small_preln/best_model.pt`) được chấm bằng [`scripts/evaluate.py`](../../scripts/evaluate.py) trên cùng tập `val` (`tst2012`, `1,553` câu) và `test` (`tst2013`, `1,268` câu), cùng signature `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`:

### 3.1. Bảng Đối chiếu SacreBLEU, chrF2++, PPL & `p-value`

| Tập / Giải mã | Controlled Post-LN<br/>`SacreBLEU ± CI95` | **Pre-LN chuẩn**<br/>`SacreBLEU ± CI95` | $\Delta$ BLEU<br/>`(Pre − Post)` | `p-value`<br/>(BLEU) | `chrF2++`<br/>`(Post → Pre)` | `p-value`<br/>(`chrF2++`) | `Loss / PPL` *(unsmoothed)*<br/>`(Post → Pre)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`val` — Greedy (`k=1`)** | `24.19 ± 0.79` | **`24.63 ± 0.77`** | **`+0.44`** | `0.0320` *(\*)* | `43.04 → 43.68` | **`0.0010`** | `2.3914 / 10.93 → 2.3500 / 10.49` |
| **`val` — Beam (`k=4, α=0.6`)** | `25.03 ± 0.76` | **`25.25 ± 0.78`** | `+0.22` | `0.1219` *(n.s.)* | `43.90 → 44.31` | **`0.0060`** | `2.3914 / 10.93 → 2.3500 / 10.49` |
| **`test` — Greedy (`k=1`)** | `26.30 ± 0.87` | **`27.24 ± 0.89`** | **`+0.94`** | **`0.0010`** *(†)* | `45.19 → 46.26` | **`0.0010`** | `2.2635 / 9.62 → 2.2009 / 9.03` |
| **`test` — Beam (`k=4, α=0.6`)** | `27.01 ± 0.90` | **`27.93 ± 0.91`** | **`+0.92`** | **`0.0010`** *(†)* | `45.86 → 46.86` | **`0.0010`** | `2.2635 / 9.62 → 2.2009 / 9.03` |

*(Ghi chú: `*` tương ứng $p < 0.05$; `†` tương ứng $p < 0.01$; `n.s.` không có ý nghĩa thống kê ở ngưỡng $0.05$. Post-LN gốc Collapse chỉ đạt `5.53` Greedy BLEU và `PPL = 34.37` trên `val` ở Epoch 8.)*

- **Chi tiết N-gram Precisions & BP trên `test_beam`:**
  - Controlled Post-LN: `precisions = [61.47, 35.65, 21.71, 13.55]`, `BP = 0.9531`
  - **Pre-LN chuẩn:** `precisions = [62.37, 36.52, 22.49, 14.23]`, `BP = 0.9559` (cao hơn đồng đều ở cả 1/2/3/4-gram).
- **Khác biệt lớn nhất bộc lộ trên tập độc lập `test`:** Dù trên `val_beam` Controlled Post-LN bám sát (`25.03` vs `25.25`, $p = 0.1219$), khi đánh giá tổng quát hóa trên `tst2013` (`test`), **Pre-LN vượt trội gần trọn 1 điểm BLEU ở cả Greedy (`+0.94`, $p = 0.0010$) lẫn Beam (`+0.92`, $p = 0.0010$)** và `+1.00` điểm `chrF2++` ($p = 0.0010$).

### 3.2. Phân tích BLEU theo Nhóm Độ dài Câu

| Thiết lập | `1–10` từ<br/>`(Post → Pre, Δ)` | `11–20` từ<br/>`(Post → Pre, Δ)` | `21–35` từ<br/>`(Post → Pre, Δ)` | `>35` từ<br/>`(Post → Pre, Δ)` |
| :--- | :---: | :---: | :---: | :---: |
| **`val_greedy`** | `27.32 → 27.99` (`+0.67`) | `24.11 → 24.44` (`+0.33`) | `24.18 → 24.71` (`+0.53`) | `22.43 → 22.79` (`+0.36`) |
| **`val_beam`** | `27.25 → 27.90` (`+0.65`) | `24.95 → 24.81` (`-0.14`) | `24.97 → 25.62` (`+0.65`) | `24.00 → 23.76` (`-0.24`) |
| **`test_greedy`** | `30.14 → 29.35` (`-0.79`) | `27.91 → 28.67` (`+0.76`) | `25.97 → 26.98` (`+1.01`) | `24.41 → 25.85` (**`+1.44`**) |
| **`test_beam`** | `30.04 → 29.24` (`-0.80`) | `28.83 → 29.36` (`+0.53`) | `27.04 → 27.92` (`+0.88`) | `24.75 → 26.47` (**`+1.72`**) |

- **Xu hướng đáng chú ý:** Trên tập `test`, Controlled Post-LN chỉ nhỉnh hơn ở nhóm câu rất ngắn `1–10` từ (`30.04` vs `29.24`), nhưng khi độ dài câu tăng lên `11–20`, `21–35` và đặc biệt **`>35` từ**, khoảng cách nghiêng hẳn về Pre-LN (**`+1.72` BLEU** ở nhóm `>35` từ trên `test_beam`).

---

## 4. Đối chứng Sức khỏe Biểu diễn Nội tại (Cả 3 Checkpoint)

Thực hiện forward với `store_attn=True` trên cùng câu dài chuẩn đối chứng của tập `val` (`sample idx = 0`, `S = 103` token nguồn, `T = 127` token đích, Entropy phân phối đều lý thuyết $\ln(103) = \mathbf{4.635}$):

### 4.1. Tiến hóa Phương sai theo Vị trí (`std_across_pos`) & Độ tách biệt Vector (`cos_sim`)

| Tầng / Đầu ra Encoder | (1) Post-LN gốc *(E8)*<br/>`std_pos` / `std_dim` | (2) Controlled Post-LN *(E30)*<br/>`std_pos` / `std_dim` | (3) Pre-LN chuẩn *(E30)*<br/>`std_pos` / `std_dim` |
| :--- | :---: | :---: | :---: |
| `EncoderLayer 0` | `0.5627` / `0.6758` | `0.8242` / `0.9087` | `1.7631` / `1.8838` |
| `EncoderLayer 1` | `0.3826` / `0.8607` | `0.8437` / `0.9489` | `2.2469` / `2.3982` |
| `EncoderLayer 2` | `0.1815` / `0.9468` | `0.8270` / `0.9858` | `2.7535` / `2.9317` |
| `EncoderLayer 3` *(cuối stack)* | `0.0034` / `0.0759` | `0.5619` / `0.6293` | `3.3139` / `3.5243` *(trước `final_norm`)* |
| **`enc_out` (Đầu ra truyền sang Decoder)** | **`0.0034`** *(Sụp đổ)* | **`0.5619`** | **`0.8462`** *(sau `final_norm`)* |
| **`enc_out` Mean Pairwise Cosine Sim** | **`0.9974`** *(Suy biến hạng 1)* | `0.1803` | **`0.1182`** *(Độc lập tốt nhất)* |

### 4.2. Entropy Cross-Attention qua 4 Tầng Decoder (thấp hơn = hội tụ sắc nét hơn; trần Uniform = `4.635`)

| Tầng Decoder Cross-Attention | (1) Post-LN gốc *(E8)* | (2) Controlled Post-LN *(E30)* | (3) Pre-LN chuẩn *(E30)* |
| :--- | :---: | :---: | :---: |
| `DecoderLayer 0` | `4.634` | `3.503` | **`2.775`** |
| `DecoderLayer 1` | `4.634` | `2.783` | **`1.898`** |
| `DecoderLayer 2` | `4.634` | `1.880` | **`1.852`** |
| `DecoderLayer 3` | `4.634` | `2.168` | **`1.979`** |

**Giải thích cơ chế liên kết Hình học Biểu diễn $\leftrightarrow$ Điểm BLEU:**
1. **Post-LN gốc** đánh mất hoàn toàn `std_across_pos` xuống `0.0034` (`cos_sim = 0.9974`), đẩy Cross-Attention ở cả 4 tầng thành phân phối đều mù vị trí (`4.634 ≈ ln(103)`).
2. **Controlled Post-LN** phục hồi được không gian biểu diễn khỏe mạnh (`cos_sim = 0.1803`), nhưng tại tầng sâu nhất `EncoderLayer 3`, phép `LayerNorm` đặt sau cộng dư vẫn làm `std_across_pos` giảm nhẹ từ `0.8270` (Layer 2) xuống `0.5619` (Layer 3), đồng thời Entropy Cross-Attention ở Layer 0–1 còn hơi trải rộng (`3.503`, `2.783`).
3. **Pre-LN chuẩn** bảo toàn luồng dư cộng tuyến tính qua 4 tầng (`1.7631 -> 3.3139`) rồi mới chuẩn hóa một lần tại `final_norm`, giúp `enc_out` giữ được **`std_across_pos = 0.8462`** (cao gấp **`1.51×`** Controlled Post-LN) và **`cos_sim = 0.1182`** (các token nguồn ít đồng dạng dư thừa hơn), qua đó Cross-Attention tập trung sắc nét hơn ở cả 4 tầng (`[2.775, 1.898, 1.852, 1.979]`). Điều này lý giải trực tiếp vì sao Pre-LN duy trì ưu thế **`+1.72` BLEU** trên các câu dài `>35` từ ở tập `test`.

---

## 5. Tổng kết Cho Báo cáo & Bước Tiếp theo

- **Hai luận điểm chốt chặt cho Báo cáo cuối & Vấn đáp:**
  1. **Về nguyên nhân sụp đổ:** Sụp đổ Post-LN ở Tuần 3 bắt nguồn từ **tương tác giữa độ nhạy gradient của Post-LN với cấu hình tối ưu nhiễu/gắt** (`bs=64`, `Adam`, đỉnh LR `9.88e-4`), không phải do Post-LN "về lý thuyết không thể train" — bằng chứng là khi áp cùng cấu hình chuẩn (`bs=256`, `AdamW`, `factor=0.4`), Controlled Post-LN đạt **`24.19` `val` Greedy / `27.01` `test` Beam BLEU**.
  2. **Về giá trị thực chất của Pre-LN (Xiong et al., 2020):** Đặt trong cùng điều kiện tối ưu tốt nhất, **Pre-LN vẫn vượt trội Post-LN một cách có kiểm soát** ở 4 phương diện: *(i)* biên độ gradient E1 êm hơn **`34.2%`**, *(ii)* hội tụ sớm hơn **`3–5` epoch**, *(iii)* biểu diễn Encoder ít thoái hóa góc hơn (`cos_sim 0.1182` vs `0.1803`) với Cross-Attention sắc nét hơn ở cả 4 tầng, và *(iv)* tổng quát hóa vượt trội trên tập `test` (**`+0.92` Beam BLEU, $p = 0.0010$**; **`+1.72` BLEU ở câu `>35` từ**).
- **Định hướng Ablation tiếp theo (Giai đoạn 4 — Đầu việc 2):**
  - **Ablation #2:** Khảo sát số head (`num_heads: 1` vs `4`, giữ nguyên `11.48M` tham số) trên nền Pre-LN.
  - **Ablation #3:** Khảo sát độ sâu mạng (`num_layers: 2` vs `4`, hoặc `6`) đánh đổi chất lượng / tốc độ / VRAM.
  - **Ablation #4 (không cần train lại):** Quét lưới chiến lược giải mã `beam_size` $k \in \{1, 2, 4, 6\}$ và `length_penalty` $\alpha \in \{0.0, 0.6, 0.8, 1.0, 1.2\}$ để khắc phục chỉ số Brevity Penalty thấp ở nhóm câu `>35` từ.
