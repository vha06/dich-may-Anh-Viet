# Báo cáo Đấu nối Pipeline Huấn luyện, Cấu hình `transformer_small.yaml` & Smoke Test — Đề tài 8: Dịch máy Anh–Việt

> **Tài liệu lưu trữ:** Bản nháp kỹ thuật tổng kết **Hoàn thiện Pipeline Huấn luyện & Đánh giá Transformer**: đấu nối [`scripts/train.py`](../../scripts/train.py), tạo cấu hình [`configs/transformer_small.yaml`](../../configs/transformer_small.yaml) và kiểm chứng end-to-end trên GPU RTX 4060 (`torch.bfloat16`).  
> **Mã nguồn liên quan:** [`scripts/train.py`](../../scripts/train.py), [`configs/transformer_small.yaml`](../../configs/transformer_small.yaml), [`tests/test_transformer_train_pipeline.py`](../../tests/test_transformer_train_pipeline.py)

---

## 1. Những Nâng cấp đã Thực hiện

- **[`scripts/train.py`](../../scripts/train.py):**
  - Nối nhánh `arch == "transformer"` trong `build_model_from_config(cfg)` tới [`build_transformer(**model_cfg)`](../../src/models/transformer/transformer.py) trên bản sao `dict(cfg["model"])`, bảo toàn nguyên vẹn khóa `cfg["model"]["arch"]` khi lưu checkpoint và log W&B.
  - Bổ sung `build_optimizer_from_config(model, train_cfg)` tạo `torch.optim.Adam` hỗ trợ cấu hình `betas` (`[0.9, 0.98]`) và `eps` (`1e-9`) với ép kiểu `float(...)` tường minh (an toàn với PyYAML, giữ mặc định PyTorch cho `baseline_lstm.yaml`).
- **[`configs/transformer_small.yaml`](../../configs/transformer_small.yaml):**
  - Đồng bộ toàn bộ cấu hình dữ liệu (`IWSLT'15`, `vocab=8000`, `max_len=128`, `batch_size=64`, `use_bucketing=true`) với Baseline LSTM để đối sánh công bằng.
  - Kiến trúc chuẩn: `d_model=256`, `num_heads=4`, `num_layers=4`, `d_ff=1024`, `dropout=0.2`, `norm_first=false` (**Post-LN**), `tie_output_projection=true` (**`11,476,800` tham số**).
  - Lịch học & tối ưu: `epochs=30`, `Adam(betas=(0.9, 0.98), eps=1e-9)`, `NoamScheduler(d_model=256, warmup_steps=4000, factor=1.0)`, `label_smoothing=0.1`, `grad_clip=1.0`, `early_stopping_patience=6`, AMP `bfloat16` tự động.

---

## 2. Kết quả Kiểm thử Tự động ([`tests/test_transformer_train_pipeline.py`](../../tests/test_transformer_train_pipeline.py))

- `python -m tests.test_transformer_train_pipeline`: **Ran 4 tests in `2.743s` $\rightarrow$ OK**
- `pytest tests/test_transformer_train_pipeline.py tests/test_trainer_and_scripts.py -v`: **8 passed in `6.54s`** *(bảo đảm 0 lỗi hồi quy trên pipeline Seq2Seq LSTM)*

| Ca kiểm thử | Nội dung xác minh chính | Kết quả |
| :--- | :--- | :---: |
| `test_transformer_small_yaml_model_optimizer_and_noam_lr_schedule` | Load YAML $\rightarrow$ đúng **`11,476,800`** params, giữ `cfg["model"]["arch"] == "transformer"`, kiểm tra `Adam(betas=(0.9, 0.98), eps=1e-9)` (kể cả đầu vào string), kiểm tra LR tại **bước 1 $\approx 2.47 \times 10^{-7}$** và **đỉnh bước 4000 $\approx 9.88 \times 10^{-4}$** | **PASS** |
| `test_transformer_trainer_fit_resume_and_best_metric_init` | Xác nhận `best_metric == -inf` khởi tạo ban đầu; chạy `fit` 2 epochs + `load_checkpoint` `--resume` giữ nguyên `global_step`, `best_metric`, `scheduler.last_epoch` và chạy tiếp Epoch 3 | **PASS** |
| `test_transformer_evaluate_checkpoint_greedy_and_beam` | Chạy `evaluate_checkpoint` (cả `greedy` & `beam=2`) trên checkpoint Transformer vừa lưu, xuất báo cáo JSON đầy đủ | **PASS** |
| `test_optimizer_validation_errors` | Bắt `ValueError` khi `training.betas` sai số lượng phần tử hoặc sai kiểu | **PASS** |

---

## 3. Kết quả CLI Smoke Test Thật trên GPU (RTX 4060, `torch.bfloat16`)

1. **Huấn luyện thử 5 batch + Đánh giá 2 batch val (`--no-wandb`):**
   - Log khởi tạo: `=== Huan luyen [ha_transformer_small] | device=cuda | amp=True (torch.bfloat16) | params=11,476,800 | wandb=OFF ===`
   - Tiến trình Warmup LR thực tế qua 5 batch: `4.94e-07 -> 7.41e-07 -> 9.88e-07 -> 1.24e-06 -> 1.48e-06`.
   - Kết thúc Epoch 1 (`4.5s`): `train_loss=9.5060 (ppl=13439.92) | val_loss=9.4410 (ppl=12593.70) | val_bleu=0.00 | lr=1.48e-06 | * BEST *` (đã lưu thành công `best_model.pt` dù `val_bleu = 0.0`).
2. **Đánh giá thử checkpoint từ `scripts/evaluate.py` (`--split val --strategy beam --beam-size 2 --max-batches 2`):**
   - Đọc checkpoint thành công (`epoch=1`, `device=cuda`), giải mã xong **128 câu** (`SacreBLEU = 0.02`, đã xuất `eval_val_beam.json`), sau đó dọn sạch thư mục nháp để sẵn sàng chạy huấn luyện chính thức.
