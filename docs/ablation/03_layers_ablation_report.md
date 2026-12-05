# Báo cáo Thí nghiệm Ablation #3: Độ sâu Mô hình (`num_layers = 2` vs. `4`) — Đề tài 8: Dịch máy Anh–Việt

> **Tài liệu lưu trữ (Giai đoạn 4 — Ablation Study):** Báo cáo kiểm soát đơn biến khảo sát ảnh hưởng của **chiều sâu mạng Transformer (`num_layers`: `2` vs. `4` tầng Encoder/Decoder)** trên nền Pre-LN chuẩn, đối sánh toàn diện cả **chất lượng dịch (`SacreBLEU`, `chrF2++`, `PPL`, Paired Bootstrap)** lẫn **chi phí tài nguyên được đo trực tiếp cùng phiên (`back-to-back`) trên RTX 4060**.  
> **Cấu hình & Mã nguồn liên quan:** [`configs/ablation/transformer_ablation_layers2.yaml`](../../configs/ablation/transformer_ablation_layers2.yaml), [`configs/transformer_small_preln.yaml`](../../configs/transformer_small_preln.yaml), [`src/models/transformer/transformer.py`](../../src/models/transformer/transformer.py)  
> **Tham chiếu tiền đề:** [`01_postln_vs_preln_ablation_report.md`](01_postln_vs_preln_ablation_report.md), [`02_heads_ablation_report.md`](02_heads_ablation_report.md)  
> **Artifacts cục bộ (`gitignore`):** `outputs/ablation/layers2/ablation_layers2_analysis.json`, `outputs/ablation/layers2/history.json`, `outputs/ablation/layers2/eval_{val,test}_{greedy,beam}.json`, `checkpoints/ablation/layers2/best_model.pt`

---

## 1. Thiết kế Kiểm soát Đơn biến (*Depth vs. Capacity Trade-off*)

Thí nghiệm giữ nguyên 100% thiết lập dữ liệu (`IWSLT'15 En–Vi`, BPE `8,000`), tối ưu hóa (`AdamW`, `bs=256`, `Noam(warmup=1000, factor=0.4)`, `epochs=30`, `bfloat16`, `seed=42`) và kích thước chiều (`d_model=256`, `num_heads=4`, `d_ff=1024`), chỉ thay đổi duy nhất **`model.num_layers`** từ `4` xuống `2`:

| Biến cấu hình | **Mạng nông (`ha_ablation_layers2`)** | **Baseline chuẩn (`ha_transformer_small_preln`)** | Chênh lệch (`2L` so với `4L`) |
| :--- | :---: | :---: | :---: |
| **`model.num_layers`** | **`2` Encoder + `2` Decoder** | **`4` Encoder + `4` Decoder** | **Giảm 50% số block** |
| **Tham số duy nhất (`unique`)** | **`7,791,424`** (`7.79M`) | **`11,477,824`** (`11.48M`) | **−3,686,400 (−32.1%)** |
| **Dung lượng file checkpoint** | `~89.3 MB` | `~131.6 MB` | **−32.1%** |
| **Vị trí LayerNorm & Attention** | Pre-LN, `4` heads, `tie_output_projection=true` | Pre-LN, `4` heads, `tie_output_projection=true` | *Giống nhau 100%* |

*(Ghi chú: Phần Embedding + Output Projection dùng Weight Tying không đổi theo số tầng (`4.10M` tham số), nên giảm một nửa số tầng biến đổi làm tổng tham số giảm `32.1%`.)*

---

## 2. Động lực học Huấn luyện & Điểm Đảo chiều (*E1–E5* vs. *E8–E30*)

| Chỉ số | **`num_layers = 2`** *(7.79M)* | **`num_layers = 4`** *(11.48M)* | Nhận xét |
| :--- | :---: | :---: | :--- |
| **Best Epoch / Best `val_bleu`** | `Epoch 29` / `23.65` | **`Epoch 30`** / **`24.63`** | Chênh đỉnh cuối kỳ: **`+0.98` BLEU** cho `4L` |
| **Epoch 30 `val_bleu`** | `23.56` | **`24.63`** | `2L` bắt đầu bão hòa quanh `23.5–23.6` |
| **Min `val_loss` / Min `val_ppl`** | `2.4866` / `12.02` | **`2.3500`** / **`10.49`** | `4L` hạ Perplexity sâu hơn **`1.53` điểm** |
| **Epoch đầu đạt `BLEU >= 15` / `>= 20`** | `E4` (`15.74`) / `E9` | `E4` (`16.50`) / **`E7`** (`>20`) | `4L` vượt mốc `20` sớm hơn **2 epoch** |
| **`grad_norm` (`E1` → `E2` → `final`)** | `0.5656 → 0.4620 → 0.4781` | `0.6287 → 0.5285 → 0.4623` | `2L` có gradient đầu rất nhỏ nhờ đường truyền ngắn |
| **Thời gian Train log W&B (30 ep)** | **`2,309.02s`** (`76.97s/ep`) | `3,125.76s` (`104.19s/ep`) | Tổng Wall time (`Train+Val`): `46.46m` vs `66.13m` |
| **Peak Training VRAM (log W&B)** | **`1,656.4 MB`** | `2,332.4 MB` | Giảm **`676.0 MB` (−29.0%)** |

### Quỹ đạo Hội tụ qua Các Mốc Epoch Tiêu biểu

| Epoch | `num_layers = 2`<br/>`train_loss / val_loss / val_bleu` | `num_layers = 4`<br/>`train_loss / val_loss / val_bleu` | Chênh `val_bleu` (`4L − 2L`) | Pha hội tụ |
| :---: | :---: | :---: | :---: | :--- |
| **E1** | `6.8560 / 4.8928 / 2.70` | `6.7347 / 4.8148 / 2.76` | `+0.06` | Khởi động ngang nhau |
| **E2** | **`5.2136 / 3.8616 / 8.40`** | `5.1588 / 3.8760 / 8.10` | **`−0.30`** | **`2L` vọt lên trước nhờ gradient ngắn** |
| **E3** | `4.5908 / 3.3842 / 13.30` | `4.5174 / 3.3098 / 13.37` | `+0.07` | Hai đường cắt nhau tại E3 |
| **E4** | `4.2807 / 3.1620 / 15.74` | **`4.2100 / 3.0341 / 16.50`** | **`+0.76`** | **`4L` bắt đầu vượt ngưỡng dung lượng `2L`** |
| **E5** | `4.0974 / 3.0234 / 17.48` | **`3.9516 / 2.8846 / 17.93`** | `+0.45` | `4L` giữ thế dẫn đều |
| **E8** | `3.8118 / 2.8049 / 19.82` | **`3.6286 / 2.6560 / 20.92`** | **`+1.10`** | Khoảng cách nới rộng >1 điểm BLEU |
| **E10** | `3.7065 / 2.7330 / 20.49` | **`3.5139 / 2.5773 / 21.76`** | **`+1.27`** | `2L` chạm trần tăng trưởng nhanh |
| **E15** | `3.5400 / 2.6097 / 22.18` | **`3.3480 / 2.4638 / 23.16`** | `+0.98` | `val_loss` chênh rõ (`0.1459`) |
| **E20** | `3.4500 / 2.5554 / 22.73` | **`3.2514 / 2.4094 / 23.51`** | `+0.78` | Tiếp tục tách lớp ở nửa sau |
| **E25** | `3.3900 / 2.5151 / 23.43` | **`3.1862 / 2.3712 / 24.21`** | `+0.78` | `4L` vẫn giảm loss đều |
| **E30** | `3.3500 / 2.4881 / 23.56` *(Best E29: `23.65`)* | **`3.1386 / 2.3500 / 24.63`** | **`+1.07`** | `4L` bỏ xa `~1.0` BLEU trên `val` |

- **Khớp hoàn toàn giả thuyết động lực học:** Ở **Epoch 1–3**, mô hình 2 tầng học cực nhanh thậm chí nhỉnh hơn ở Epoch 2 (`8.40` vs `8.10` BLEU, `grad_norm = 0.4620` vs `0.5285`). Từ **Epoch 4 trở đi**, khi các bài toán biểu diễn ngữ pháp dài cần nhiều tầng biến đổi nối tiếp, mô hình `2L` dần đụng trần dung lượng (`min train_loss` cao hơn ~`0.21`, `min val_loss` cao hơn `0.1381`), để `4L` nới rộng cách biệt lên `~1.0–1.3` BLEU suốt nửa sau quá trình học.

---

## 3. Micro-Benchmark Tốc độ & VRAM Cùng Phiên (`Back-to-Back` trên RTX 4060)

Để loại bỏ hoàn toàn nhiễu nhiệt độ/xung nhịp GPU giữa các lần chạy ở thời điểm khác nhau, thực hiện đo **nối tiếp trong cùng một phiên (`back-to-back`)** trên **NVIDIA GeForce RTX 4060 Laptop GPU** (`torch 2.5.1+cu121`, `bfloat16`), gồm:
1. **Huấn luyện (`80` batch phân tầng + `10` warmup, không gọi `.item()` trong vòng đo):** cùng `batch_size=64, grad_accum=4`.
2. **Suy luận (`100` câu đầu tập `test tst2013`, có warmup 5 câu + `torch.cuda.synchronize()`):** đo cả Greedy (`batch=64`) lẫn Beam Search (`k=4, α=0.6`).

| Hạng mục đo (*cùng phiên RTX 4060*) | **`num_layers = 2`** *(7.79M)* | **`num_layers = 4`** *(11.48M)* | Tỷ lệ (`2L` so với `4L`) |
| :--- | :---: | :---: | :---: |
| **Huấn luyện — `est_sec_per_epoch`** | **`54.51s/epoch`** | `92.70s/epoch` | **Nhanh hơn `1.70×`** |
| **Huấn luyện — Thông lượng token** | **`124,665.8 tok/s`** | `73,308.4 tok/s` | **Cao hơn `1.70×`** |
| **Huấn luyện — Peak Allocated VRAM** | **`1,656.9 MB`** | `2,330.7 MB` | **Tiết kiệm `673.8 MB` (−28.9%)** |
| **Suy luận 100 câu `test` — Beam (`k=4, α=0.6`)** | **`66.79s`** (`1.50 câu/s`) | `124.96s` (`0.80 câu/s`) | **Nhanh hơn `1.88×`** |
| **Suy luận trọn tập `test` (`1,268` câu, Beam)** *(full eval)* | **`164.45s`** (`7.71 câu/s`) | `534.57s` (`2.37 câu/s`) | Nhanh hơn rõ do giảm nửa tầng Decoder |
| **Suy luận 100 câu `test` — Greedy (`bs=64`)** | `9.62s` (`10.39 câu/s`) | `7.30s` (`13.70 câu/s`) | `0.76×` *(do 1 câu dài chưa gặp `<eos>` kéo cả batch)* |

- **Xác nhận định lượng phép đo Beam Search:** Khi khống chế đúng một phiên đo `back-to-back` trên cùng `100` câu `test`, giảm từ `4` xuống `2` tầng giúp Beam Search (**chưa có KV Cache**) tăng tốc đúng **`1.88×`** (gần sát lý thuyết $2\times$ do mỗi bước giải mã tự hồi quy đi qua số tầng Decoder ít đi một nửa), đồng thời huấn luyện nhanh hơn **`1.70×`** và giảm **`28.9%` VRAM**. *(Ở chế độ Greedy theo batch trên 100 câu, vòng lặp chỉ dừng khi toàn bộ 64 câu cùng phát `<eos>`, nên chỉ cần 1 câu sinh dài hơn ở `2L` sẽ làm tổng số bước lặp của batch dài hơn dù mỗi bước nhanh hơn — trên trọn tập 1,268 câu `eval_test_greedy`, `2L` vẫn chạy xong nhanh hơn: `11.80s` vs `32.68s`.)*

---

## 4. Chất lượng Dịch & Kiểm định Thống kê (`Paired Bootstrap, N = 1000`)

Đánh giá chính thức bằng [`scripts/evaluate.py`](../../scripts/evaluate.py) trên cùng chữ ký SacreBLEU `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`:

### 4.1. Bảng Đối sánh Toàn diện (`val tst2012` & `test tst2013`)

| Thiết lập | `num_layers = 2` *(E29)*<br/>`BLEU ± CI95` \| `chrF2++` \| `PPL` | **`num_layers = 4`** *(E30)*<br/>`BLEU ± CI95` \| `chrF2++` \| `PPL` | $\Delta$ BLEU (`p-value`) | $\Delta$ chrF2++ (`p-value`) |
| :--- | :---: | :---: | :---: | :---: |
| **`val_greedy`** | `23.65 ± 0.71` \| `42.64` \| `12.02` | **`24.63 ± 0.77` \| `43.68` \| `10.49`** | **`+0.98`** ($p = 0.0010$) | **`+1.04`** ($p = 0.0010$) |
| **`val_beam`** (`k=4, α=0.6`) | `24.04 ± 0.74` \| `43.08` \| `12.02` | **`25.25 ± 0.78` \| `44.31` \| `10.49`** | **`+1.21`** ($p = 0.0010$) | **`+1.23`** ($p = 0.0010$) |
| **`test_greedy`** | `25.95 ± 0.84` \| `44.95` \| `10.43` | **`27.24 ± 0.89` \| `46.26` \| `9.03`** | **`+1.29`** ($p = 0.0010$) | **`+1.31`** ($p = 0.0010$) |
| **`test_beam`** (`k=4, α=0.6`) | `26.68 ± 0.86` \| `45.57` \| `10.43` | **`27.93 ± 0.91` \| `46.86` \| `9.03`** | **`+1.25`** ($p = 0.0010$) | **`+1.29`** ($p = 0.0010$) |

*(Lưu ý: Trên CẢ 4 thiết lập và cả hai thước đo BLEU & chrF2++, `4` tầng đều thắng `2` tầng với mức ý nghĩa thống kê tối đa của phép thử 1,000 mẫu là $p = 0.0010 < 0.01$.)*

### 4.2. Phân tích BLEU theo Nhóm Độ dài Câu

| Thiết lập | `1–10` từ<br/>`(2L → 4L, Δ)` | `11–20` từ<br/>`(2L → 4L, Δ)` | `21–35` từ<br/>`(2L → 4L, Δ)` | `>35` từ<br/>`(2L → 4L, Δ)` | Tổng `BP`<br/>`(2L → 4L)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`val_greedy`** | `26.35 → 27.99` (`+1.64`) | `23.19 → 24.44` (`+1.25`) | `23.98 → 24.71` (`+0.73`) | `22.26 → 22.79` (`+0.53`) | `0.9576 → 0.9713` |
| **`val_beam`** | `26.29 → 27.90` (`+1.61`) | `23.63 → 24.81` (`+1.18`) | `24.35 → 25.62` (`+1.27`) | `22.88 → 23.76` (`+0.88`) | `0.9486 → 0.9708` |
| **`test_greedy`** | `27.74 → 29.35` (`+1.61`) | `27.85 → 28.67` (`+0.82`) | `25.92 → 26.98` (`+1.06`) | `24.00 → 25.85` (**`+1.85`**) | `0.9421 → 0.9564` |
| **`test_beam`** | `28.42 → 29.24` (`+0.82`) | `28.30 → 29.36` (`+1.06`) | `26.43 → 27.92` (**`+1.49`**) | `25.25 → 26.47` (**`+1.22`**) | `0.9323 → 0.9559` |

- Khác với `num_heads=1` (vốn vẫn giữ được câu ngắn `1–10` từ), việc cắt giảm độ sâu xuống **`2` tầng làm suy giảm toàn diện trên MỌI dải độ dài**, với độ tụt mạnh nhất trên tập `test` tập trung ở **câu dài `21–35` (`−1.49` Beam) và `>35` từ (`−1.85` Greedy, `−1.22` Beam)**. Điều này chứng tỏ chuỗi biểu diễn qua 4 tầng giúp Encoder và Decoder tích lũy thông tin cấu trúc đa bậc mà mạng 2 tầng không thể biểu đạt hết.

---

## 5. Sức khỏe Biểu diễn Nội tại (`val[0]`, `S = 103`, Uniform = `4.635`)

| Chỉ số nội tại | **`num_layers = 2`** *(E29)* | **`num_layers = 4`** *(E30)* | Nhận xét |
| :--- | :---: | :---: | :--- |
| **`Encoder` `std_across_pos` theo tầng** | `L0: 1.6961 → L1: 2.2739` | `L0: 1.7631 → L1: 2.2469 → L2: 2.7535 → L3: 3.3139` | Cả hai đều tăng lành mạnh theo độ sâu nhờ Pre-LN |
| **`enc_out` `std_across_pos`** *(sau `final_norm`)* | `0.8957` | `0.8462` | Không có dấu hiệu sụp đổ |
| **`enc_out` Mean Pairwise Cosine Sim** | `0.1382` | **`0.1182`** | `4L` tách biệt vector các từ nguồn tốt hơn (`-14.5%` tương đồng dư) |
| **`decoder_cross` Entropy theo tầng** | `[2.220, 2.148]` | [2.775, **1.898, 1.852, 1.979**] | **`2L` dừng ở `~2.15` nats; `4L` tinh chỉnh sâu hơn ở tầng `1–3` xuống `1.85–1.98` nats** |

*(Ghi nhận đẹp về mặt kiến trúc: `2` tầng đầu của `4L` đóng vai trò tinh lọc ngữ cảnh rộng [`2.775 -> 1.898`], còn 2 tầng cuối [`1.852, 1.979`] hội tụ sắc nét vào từ nguồn tương ứng — đây là mức tinh chỉnh mà mô hình `2L` thiếu tầng để thực hiện.)*

---

## 6. Kết luận Ablation #3 & Chuyển tiếp Ablation #4

1. **Tổng kết đánh đổi Chất lượng ↔ Chi phí theo Độ sâu:**
   - **Tăng từ `2` lên `4` tầng** (`+3.69M` tham số) giúp cải thiện chắc chắn **`+1.25` Test Beam BLEU** (`26.68 → 27.93`, $p = 0.0010$), **`+1.29` chrF2++** ($p = 0.0010$), và hạ **Test PPL** từ `10.43` xuống **`9.03`**.
   - Đổi lại, mạng nông **`2` tầng** nhẹ hơn **`32.1%` tham số**, **huấn luyện nhanh hơn `1.70×`**, **tiết kiệm `28.9%` Peak VRAM** (`1,656.9` vs `2,330.7 MB`) và **giải mã Beam nhanh hơn `1.88×`** trong cùng phép đo có kiểm soát — là lựa chọn hợp lý khi cần triển khai nhẹ.
2. **Mức độ quan trọng các thành phần qua 3 Ablation kiến trúc:**
   - Độ sâu mạng (`4L` vs `2L`: **`+1.25` Test Beam BLEU**) $\gt$ Vị trí LayerNorm có kiểm soát (`Pre-LN` vs `Controlled Post-LN`: **`+0.92` BLEU**) $\gt$ Số head (`4h` vs `1h`: **`+0.55` BLEU**).
3. **Bước tiếp theo — Ablation #4 (Chiến lược Giải mã `beam_size` & `length_penalty`, không cần train lại):**
   - Quét lưới $k \in \{1, 2, 4, 6\}$ và $\alpha \in \{0.0, 0.6, 0.8, 1.0, 1.2\}$ trên `checkpoints/transformer_small_preln/best_model.pt` để tối ưu **Brevity Penalty** trên câu dài (`>35` từ) và lượng hóa đường cong đánh đổi tốc độ/BLEU ở pha suy luận.
