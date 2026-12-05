# Dịch máy Anh–Việt với Seq2Seq Attention và Transformer (Đề tài 8)

> **Nhóm 03 — Học phần Học sâu** | Trường Đại học Công nghệ, Đại học Quốc gia Hà Nội (UET – VNU)  
> **Thành viên:** Chu Việt Hà (`24022315`) · Bùi Quang Hưng (`24022344`) · Lê Huy Hiếu (`24022327`)  
> **Weights & Biases:** [nikoteen-iai-uet/dich-may-Anh-Viet](https://wandb.ai/nikoteen-iai-uet/dich-may-Anh-Viet)

Kho mã nguồn cài đặt từ đầu bằng **PyTorch thuần** (không dùng `nn.Transformer` hay `nn.MultiheadAttention`) và đối sánh có kiểm soát hai kiến trúc dịch máy thần kinh Anh–Việt trên bộ dữ liệu **IWSLT'15** (`131.942` cặp câu huấn luyện, BPE `8.000`):

1. **Mô hình cơ sở — Seq2Seq Bi-LSTM + Luong Attention (`26,31M` tham số duy nhất):** 2 tầng Bi-LSTM Encoder + 2 tầng LSTM Decoder (`d_emb = d_h = 512`), chú ý `general`, `input-feeding`, kết nối dư và chia sẻ trọng số (`4,10M`).
2. **Mô hình chính — Transformer Small Pre-LN (`11,48M` tham số duy nhất):** 4 tầng Encoder/Decoder (`d_model = 256`, `h = 4`, `d_ff = 1.024`), `ScaledEmbedding`, mã hóa vị trí hình sin, chuẩn hóa Pre-LN kèm `Final LayerNorm` và Weight Tying (`2,05M`).

---

## 1. Tóm tắt Kết quả Chính

### Đối sánh chính trên IWSLT'15 (`val tst2012`: `1.553` câu · `test tst2013`: `1.268` câu)

Chấm điểm thống nhất bằng `sacrebleu==2.6.0` (`nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`), kiểm định ý nghĩa thống kê **Paired Bootstrap (`N = 1.000`)** và Perplexity không làm mịn (`ε = 0`).

| Cấu hình | Mô hình | SacreBLEU (±95% CI) | Δ BLEU (`p`) | `chrF2++` | Δ `chrF2++` (`p`) | `BP` | `LR` | `PPL` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `val_greedy` | Seq2Seq Bi-LSTM | `23,67 ± 0,72` | — | `42,84` | — | `0,9535` | `0,9545` | `12,25` |
| `val_greedy` | **Transformer Pre-LN** | **`24,63 ± 0,77`** | `+0,96 (0,0010)` | **`43,68`** | `+0,84 (0,0010)` | `0,9713` | `0,9717` | **`10,49`** |
| `val_beam` (`k=4, α=0,6`) | Seq2Seq Bi-LSTM | `24,94 ± 0,76` | — | `44,01` | — | `0,9586` | `0,9594` | `12,25` |
| `val_beam` (`k=4, α=0,6`) | **Transformer Pre-LN** | **`25,25 ± 0,78`** | `+0,31 (0,1119)` | **`44,31`** | `+0,30 (0,0809)` | `0,9708` | `0,9712` | **`10,49`** |
| `test_greedy` | Seq2Seq Bi-LSTM | `26,00 ± 0,85` | — | `45,11` | — | `0,9506` | `0,9518` | `10,86` |
| `test_greedy` | **Transformer Pre-LN** | **`27,24 ± 0,89`** | `+1,24 (0,0010)` | **`46,26`** | `+1,15 (0,0010)` | `0,9564` | `0,9573` | **`9,03`** |
| `test_beam` (`k=4, α=0,6`) | Seq2Seq Bi-LSTM | `27,19 ± 0,88` | — | `46,30` | — | `0,9597` | `0,9605` | `10,86` |
| `test_beam` (`k=4, α=0,6`) | **Transformer Pre-LN** | **`27,93 ± 0,91`** | **`+0,74 (0,0040)`** | **`46,86`** | **`+0,56 (0,0040)`** | `0,9559` | `0,9568` | **`9,03`** |

- **Tinh chỉnh Beam Search (`k=6, α=1,2`) trên `test`:** đạt **`28,37 SacreBLEU`** (`47,35 chrF2++`, `BP = 0,9732`, `p = 0,0010` so với `k=4, α=0,6`) mà không cần huấn luyện lại.
- **Tóm tắt Ablation kiến trúc (`test_beam`, `k=4, α=0,6` so với Pre-LN `27,93`):**
  - `#1` **Controlled Post-LN (`norm_first=false`):** `27,01` (`−0,92 BLEU`, `p=0,001`); bản Post-LN gốc sụp đổ biểu diễn tầng cuối Encoder (`cos_sim = 0,9974`, `val_greedy = 5,53` ở Epoch 8).
  - `#2` **Single-Head (`num_heads=1`):** `27,38` (`−0,55 BLEU`, `p=0,010`), giữ nguyên `11,48M` tham số.
  - `#3` **Shallow Transformer (`num_layers=2`, `7,79M`):** `26,68` (`−1,25 BLEU`, `p=0,001`), bù lại huấn luyện nhanh hơn `1,70×` và giảm `29%` VRAM.

---

## 2. Cấu trúc Mã nguồn

```text
dich-may-Anh-Viet/
├── configs/
│   ├── baseline_lstm.yaml                   # Cấu hình Seq2Seq Bi-LSTM + Luong Attention
│   ├── transformer_small.yaml               # Cấu hình Post-LN gốc (Collapse E8)
│   ├── transformer_small_preln.yaml         # Cấu hình Transformer Small Pre-LN (chính)
│   └── ablation/
│       ├── transformer_ablation_postln.yaml # Ablation #1: Controlled Post-LN
│       ├── transformer_ablation_heads1.yaml # Ablation #2: Single-Head (h=1)
│       └── transformer_ablation_layers2.yaml# Ablation #3: Shallow 2L/2L
├── data/                                    # Tải tự động 15 tệp qua download_data.py
│   ├── raw/
│   ├── processed/
│   └── tokenizer/
├── checkpoints/                             # Tải tự động 6 checkpoint qua download_models.py
├── src/
│   ├── data/                                # Tiền xử lý, BPE Tokenizer 8k, BucketBatchSampler
│   ├── models/
│   │   ├── seq2seq_lstm/                    # Bi-LSTM Encoder, Luong Attention, LSTM Decoder
│   │   └── transformer/                     # ScaledEmb, Sinusoidal PE, MHA, FFN, Pre/Post-LN, Masks
│   ├── training/                            # Trainer (AMP + GradAccum), LabelSmoothingLoss, NoamScheduler
│   ├── evaluation/                          # Greedy & Beam Search, SacreBLEU
│   └── visualization/                       # Trích xuất & vẽ Attention Map mức từ / subword
├── scripts/
│   ├── download_data.py                     # Tải tự động 15 tệp data & tokenizer từ Google Drive
│   ├── download_models.py                   # Tải tự động 6 checkpoint từ Google Drive
│   ├── reproduce_all.py                     # Điều phối tái tạo toàn bộ bảng số liệu & hình ảnh
│   ├── reproduce/                           # Các module tái tạo (core, ablations, qualitative, benchmark)
│   ├── train.py                             # Huấn luyện từ đầu theo file config YAML
│   ├── evaluate.py                          # Đánh giá đơn lẻ 1 checkpoint trên val/test
│   └── translate.py                         # Dịch câu bất kỳ & xuất Attention Map
├── demo/
│   └── index.html                           # Giao diện web dịch Anh–Việt (2 cột + chọn mô hình)
├── app_demo.py                              # Máy chủ web Demo cục bộ (stdlib HTTP + PyTorch)
├── requirements.txt
└── README.md
```

---

## 3. Cài đặt Môi trường

Yêu cầu **Python 3.10+** (khuyến nghị `Python 3.11` kèm CUDA nếu dùng GPU):

```bash
git clone https://github.com/vha06/dich-may-Anh-Viet.git
cd dich-may-Anh-Viet
pip install -r requirements.txt
```

---

## 4. Tái tạo Toàn bộ Số liệu & Hình ảnh Báo cáo (3 Bước)

### Bước 1: Tải Dữ liệu & Tokenizer (`15` tệp vào `data/`)
Chỉ sử dụng thư viện chuẩn Python (`stdlib`), không cần đăng nhập Google hay cài thêm `gdown`:

```bash
python scripts/download_data.py
```

Tệp được tải về đúng cấu trúc `data/raw/` (6 tệp gốc IWSLT'15), `data/processed/` (`131.942` / `1.553` / `1.268` cặp câu) và `data/tokenizer/` (`bpe_en.json`, `bpe_vi.json`, `tokenizer_stats.json`), kèm kiểm tra tự động số dòng và `vocab_size = 8.000`.

### Bước 2: Tải Checkpoint Mô hình (`6` tệp vào `checkpoints/`)

```bash
# Tải toàn bộ 6 checkpoint (1 Bi-LSTM + 5 Transformer)
python scripts/download_models.py

# Hoặc chỉ tải 2 mô hình chính để đánh giá/dịch nhanh (Bi-LSTM + Transformer Pre-LN)
python scripts/download_models.py --models main
```

### Bước 3: Chạy Script Tái tạo Kết quả

Mọi bước giải mã đều lưu đệm bản dịch `.txt` tại `outputs/reproduce/preds/` (Prediction Caching) để không phải chạy Beam Search lặp lại cho cùng một mô hình ở các bảng sau, đồng thời khóa chặt `sacrebleu==2.6.0`, `tokenize="13a"`, `Paired Bootstrap (N=1000, SACREBLEU_SEED=12345)` và `eps=0.0` cho Perplexity:

```bash
# 1. Tái tạo các bảng trọng tâm nhanh nhất (Bảng 2, 3, 4)
python scripts/reproduce_all.py --stage core

# 2. Tái tạo toàn bộ bảng số liệu & hình ảnh (Bảng 2, 3, 4, 7, 8 + Head, 9, 10, 11 & Hình 2)
python scripts/reproduce_all.py --all

# 3. Chạy kèm đo kiểm phần cứng Training & Inference trên GPU hiện tại (thêm Bảng 5 & 6)
python scripts/reproduce_all.py --all --run-benchmark
```

Kết quả tổng hợp được xuất ra:
- `outputs/reproduce/summary_tables.md` (đầy đủ các bảng đối chiếu 1–1 với báo cáo)
- `outputs/reproduce/figures/` (các bản đồ chú ý PNG/PDF cho Hình 2: `#286`, `#1112`, `#769`, `#1025`)
- `outputs/reproduce/table11_qualitative.csv` (các ví dụ dịch định tính tốt/xấu)
- `outputs/reproduce/stage_*.json` và `outputs/reproduce/preds/*.txt`

> **Lưu ý về cột `grad_norm (E1 / Cuối)` trong Bảng 8:** Checkpoint `.pt` chỉ lưu trọng số mô hình tại epoch tốt nhất, không lưu lại lịch sử `grad_norm` từng epoch trong lúc huấn luyện; nếu không có file `history.json` từ phiên huấn luyện cục bộ, script sẽ ghi rõ trường này lấy từ nhật ký W&B gốc và vẫn tái tạo đầy đủ toàn bộ các chỉ số nội tại (`Enc L3 std_pos`, `enc_out Cosine Sim`, `dec_cross Entropy`, `JSD`, khoảng cách chú ý $\bar{d}_h$).

---

## 5. Giao diện Web Demo, Suy luận & Huấn luyện Nhanh

- **Khởi chạy Giao diện Web Demo dịch Anh–Việt (cột trái nhập EN, cột phải xuất VI, chọn mô hình & Beam/Greedy):**
  ```bash
  # Tự động mở trình duyệt tại http://127.0.0.1:7860
  python app_demo.py --open-browser

  # Hoặc nạp sẵn 2 mô hình chính vào bộ nhớ ngay khi bật
  python app_demo.py --preload transformer_preln baseline_lstm --open-browser
  ```
- **Dịch 1 câu tiếng Anh và xuất Attention Heatmap so sánh 2 mô hình:**
  ```bash
  python scripts/translate.py --text "We had an amazing local woman who guided us ." --strategy beam --beam-size 4 --length-penalty 0.6
  ```
- **Đánh giá một checkpoint đơn lẻ:**
  ```bash
  python scripts/evaluate.py --checkpoint checkpoints/transformer_small_preln/best_model.pt --split test --strategy beam --beam-size 4 --length-penalty 0.6
  ```
- **Huấn luyện lại từ đầu bằng YAML config:**
  ```bash
  # Transformer Small Pre-LN
  python scripts/train.py --config configs/transformer_small_preln.yaml

  # Seq2Seq Bi-LSTM + Luong Attention
  python scripts/train.py --config configs/baseline_lstm.yaml
  ```
  *(Thêm `--no-wandb` nếu muốn tắt đồng bộ Weights & Biases khi chạy thử cục bộ.)*
