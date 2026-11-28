# Báo cáo Script Điều phối Huấn luyện (`scripts/train.py`) — Đề tài 8: Dịch máy Anh–Việt (IWSLT'15 En–Vi)

> **Tài liệu lưu trữ:** Bản nháp kỹ thuật phục vụ soạn thảo Milestone Report (Tuần 3), Báo cáo cuối (Tuần 6) và ôn tập Vấn đáp cá nhân.  
> **Mã nguồn liên quan:** [`scripts/train.py`](../../scripts/train.py), [`configs/baseline_lstm.yaml`](../../configs/baseline_lstm.yaml), [`src/training/trainer.py`](../../src/training/trainer.py), [`src/evaluation/metrics.py`](../../src/evaluation/metrics.py)

---

## 1. Đặt vấn đề & Lý do thiết kế

Để đảm bảo tính **tái lập (Reproducibility)** và thuận tiện cho các thí nghiệm đối sánh ở Tuần 4, toàn bộ quy trình nạp dữ liệu, dựng mô hình, giải mã suy luận validation và khởi chạy `Trainer` cần được đóng gói thành một điểm chạy CLI duy nhất điều khiển qua file YAML (`--config`), đồng thời cho phép ghi đè nhanh bằng cờ dòng lệnh (`--epochs`, `--no-wandb`).

Ngoài ra, trong giai đoạn validation của `Seq2SeqLSTM`, việc dịch lần lượt từng câu (batch=1) trên `1,553` câu bằng Beam Search rất chậm. Vì vậy [`scripts/train.py`](../../scripts/train.py) tự cài đặt hàm `_beam_decode_batch` chạy **Beam Search song song toàn batch `[B * K]`**, giúp chấm SacreBLEU toàn bộ tập validation trong chỉ ~**12–13 giây/epoch**.

---

## 2. Tổng quan Luồng thực thi CLI (`scripts/train.py`)

```mermaid
flowchart TD
    CLI["python scripts/train.py --config configs/baseline_lstm.yaml"] --> LoadYAML["Doc YAML & ghi de --epochs / --no-wandb"]
    LoadYAML --> Seed["set_seed(seed=42) cho random, torch, cuda"]
    Seed --> LoadData["load_tokenizer() & build_dataloaders()"]
    LoadData --> LoadRefs["Doc val_refs (1,553 cau tu data/processed/val.vi)"]
    LoadRefs --> BuildModel["build_model() -> Seq2SeqLSTM (26,313,536 params)"]
    BuildModel --> EvalFn["Khoi tao callback evaluate_val_bleu (beam_size=5, lp=1.0)"]
    EvalFn --> RunTrainer["Trainer.fit(): train -> val_loss -> Beam Search + SacreBLEU -> save best.pt"]
```

---

## 3. Cơ chế hoạt động chi tiết

### 3.1. Chuẩn bị dữ liệu & Cố định hạt giống (`main`)
1. Đọc cấu hình từ `--config` (mặc định `configs/baseline_lstm.yaml`).
2. Cố định seed (`42`) cho `random`, `torch.manual_seed` và `torch.cuda.manual_seed_all`.
3. Nạp `bpe_en.json` và `bpe_vi.json`, gọi `build_dataloaders(...)`:
   - Tập `train` (`131,942` cặp, `4,124` batches ở `batch_size=32`): bật `use_bucketing=True` và `cache_tokenized=True`.
   - Tập `val` (`1,553` cặp, `49` batches): `build_dataloaders` luôn tắt bucketing và shuffle để giữ nguyên thứ tự dòng 1-1 đối sánh với `val_refs` đọc từ `data/processed/val.vi`.

### 3.2. Giải mã song song theo Batch (`_beam_decode_batch`)
- **Nhánh `beam_size <= 1` (Greedy Search):** Lặp tối đa `max_len` bước, che `pad_id` và `unk_id` về `-1e9`, chọn `argmax` và dừng sớm khi toàn batch gặp `<eos>`.
- **Nhánh `beam_size > 1` (Batched Beam Search `[B * K]`):**
  1. Chạy `model.encoder(src, src_mask)` 1 lần, nhân bản `enc_outputs`, `src_mask`, `h`, `c` lên `beam_size` lần (`repeat_interleave`).
  2. Khởi tạo `scores[:, 0] = 0.0` và các beam còn lại `-1e9` để tránh trùng lặp ngay từ bước đầu.
  3. Tại mỗi bước:
     - Gọi `model.decoder` song song cho `B * K` giả thuyết.
     - Ép logit tại `pad_id` và `unk_id` xuống `-1e9` trước khi `log_softmax` (ngăn sinh `<unk>` hoặc đệm giữa câu).
     - **Bảo toàn giả thuyết đã xong (`finished`):** Các beam đã gặp `<eos>` bị khóa log-prob của mọi token về `-1e9`, chỉ riêng `pad_id` có log-prob `0.0` và không tăng `cand_lengths`, giữ nguyên điểm số và độ dài của câu đã kết thúc.
     - **Phạt độ dài GNMT (Wu et al., 2016):**
       $$\text{score}_{\text{penalized}} = \frac{\text{cand\_scores}}{\left(\frac{5 + \text{cand\_lengths}}{6}\right)^\alpha}$$
       với $\alpha = \text{length\_penalty}$ (`1.0` trong `baseline_lstm.yaml`).
     - Chọn `topk(beam_size)` trong không gian `beam_size * vocab_size`, quy đổi ra `beam_idx` và `token_idx`, rồi đồng bộ lại **`seqs`, `finished`, `lengths`, `h`, `c` và `attn_hidden`** bằng `index_select`.
  4. Dừng sớm khi `bool(finished.all())` là `True`; trả về beam tốt nhất (`seqs[:, 0, 1:]`, bỏ `<sos>`).

### 3.3. Tính SacreBLEU (`evaluate_val_bleu`)
Cắt từng chuỗi dự đoán ngay tại token `<eos>` đầu tiên (nếu có), giải mã bằng `tgt_tokenizer.decode(..., skip_special_tokens=True)` và gọi `compute_corpus_bleu(hyps, val_refs)`.

---

## 4. Thông số cấu hình CLI & Giải mã

| Thành phần / Cờ CLI | Giá trị (`baseline_lstm.yaml` / mặc định) | Ý nghĩa |
| :--- | :---: | :--- |
| `--config` | `configs/baseline_lstm.yaml` | Đường dẫn file YAML cấu hình |
| `--epochs` | `None` (ghi đè `training.epochs` nếu truyền) | Chạy thử nhanh hoặc gia hạn epoch |
| `--no-wandb` | `False` (ghi đè `logging.use_wandb=False`) | Tắt log Weights & Biases khi debug offline |
| `decoding.val_method` | `beam` | Chọn `"beam"` hoặc fallback `"greedy"` (`beam_size=1`) |
| `decoding.beam_size` | `5` *(hàm mặc định `4`)* | Số nhánh beam khi giải mã validation |
| `decoding.length_penalty` | `1.0` *(hàm mặc định `0.6`)* | Hệ số $\alpha$ trong công thức phạt độ dài GNMT |
| `decoding.max_len` | `128` *(hàm mặc định `160`)* | Độ dài giải mã tối đa mỗi câu |

---

## 5. Tác dụng, Ưu điểm & Giới hạn / Lưu ý kỹ thuật

- **Tác dụng chính:** Kết nối trơn tru dữ liệu, mô hình, huấn luyện và đánh giá BLEU vào một lệnh duy nhất; chuẩn hóa cấu hình qua YAML để đảm bảo tái lập giữa các thành viên nhóm.
- **Tốc độ giải mã validation ấn tượng:** Nhờ vector hóa Beam Search theo `[B * K]` và chia batch `val` (`49` batches), toàn bộ bước đánh giá **1,553 câu với `beam_size=5`** chỉ tốn **~12.2–13.5 giây/epoch** (~2% tổng thời gian 1 epoch).
- **Giới hạn & Lưu ý:**
  - Hàm `build_model()` và `evaluate_val_bleu()` hiện mới cài đặt nhánh cho `seq2seq_lstm`; khi hoàn thiện `Transformer` ở Tuần 3 cần bổ sung nhánh khởi tạo và giải mã tương ứng.
  - Cần chạy script từ thư mục gốc repo (hoặc truyền đường dẫn đầy đủ) vì các path trong YAML viết tương đối theo thư mục gốc dự án.

---

## 6. Kết quả thực nghiệm khi chạy `scripts/train.py`

Chạy hoàn chỉnh với [`configs/baseline_lstm.yaml`](../../configs/baseline_lstm.yaml) (`20 epochs`, `MultiStepLR([12, 16], 0.5)`, `beam=5`, `lp=1.0`) thu được kết quả ghi nhận trong [`runs/baseline_lstm/metrics.jsonl`](../../runs/baseline_lstm/metrics.jsonl):

- **Quy mô thực thi:** `Train batches = 4,124` (`2,062` steps/epoch), `Val batches = 49` (`1,553` câu), `26,313,536` tham số, VRAM đỉnh `2,350.0 MB`.
- **Thời gian trung bình:** ~`594s` train + ~`12.8s` val/epoch (`~607s`/epoch, tổng ~3.38 giờ).
- **Chất lượng hội tụ:** `Val BLEU` tăng từ **`14.43`** (Epoch 1) $\rightarrow$ **`23.97`** (Epoch 12) $\rightarrow$ **`24.82`** (Epoch 16) $\rightarrow$ **`25.15`** (Epoch 20, best checkpoint).

---

## 7. Hướng dẫn Tái hiện (Reproducibility)

```bash
# Chạy huấn luyện đầy đủ theo cấu hình chuẩn (có log W&B)
/home/bqhwng/miniconda3/envs/cv-env/bin/python scripts/train.py --config configs/baseline_lstm.yaml

# Chạy kiểm thử nhanh 1 epoch không gửi log W&B
/home/bqhwng/miniconda3/envs/cv-env/bin/python scripts/train.py --config configs/baseline_lstm.yaml --epochs 1 --no-wandb
```
