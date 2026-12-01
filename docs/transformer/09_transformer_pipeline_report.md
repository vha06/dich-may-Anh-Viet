# Báo cáo Đấu nối Pipeline Huấn luyện, Cấu hình `transformer_small.yaml` & Smoke Test — Đề tài 8: Dịch máy Anh–Việt

> **Tài liệu lưu trữ:** Bản nháp kỹ thuật tổng kết **Hoàn thiện & Thống nhất Pipeline Huấn luyện, Suy luận & Đánh giá Đa mô hình**: đấu nối [`scripts/train.py`](../../scripts/train.py), [`scripts/evaluate.py`](../../scripts/evaluate.py), chuẩn hóa [`src/training/`](../../src/training/) và [`src/evaluation/decode.py`](../../src/evaluation/decode.py), tạo cấu hình [`configs/transformer_small.yaml`](../../configs/transformer_small.yaml) và kiểm chứng end-to-end trên GPU RTX 4060 (`torch.bfloat16`).  
> **Mã nguồn liên quan:** [`scripts/train.py`](../../scripts/train.py), [`scripts/evaluate.py`](../../scripts/evaluate.py), [`src/training/schedulers.py`](../../src/training/schedulers.py), [`src/training/trainer.py`](../../src/training/trainer.py), [`src/evaluation/decode.py`](../../src/evaluation/decode.py), [`configs/transformer_small.yaml`](../../configs/transformer_small.yaml), [`tests/test_transformer_train_pipeline.py`](../../tests/test_transformer_train_pipeline.py)

---

## 1. Những Nâng cấp đã Thực hiện

- **[`scripts/train.py`](../../scripts/train.py):**
  - Nối nhánh `arch == "transformer"` trong `build_model_from_config(cfg)` tới [`build_transformer(**model_cfg)`](../../src/models/transformer/transformer.py) theo cơ chế **lazy import** (`try ... except ImportError`) và trên bản sao `dict(cfg["model"])` (hỗ trợ cả alias `model.type`), bảo toàn nguyên vẹn khóa cấu hình khi lưu checkpoint và log W&B; nhánh `seq2seq_lstm` tự động tương thích cả factory `build_seq2seq_lstm` (nhánh `Hà`) lẫn `Seq2SeqLSTM` trực tiếp (nhánh `Hưng` trên `main`).
  - Bổ sung `build_optimizer_from_config(model, train_cfg)` hỗ trợ cả `Adam` và `AdamW` (`optimizer_type: adam | adamw`), cùng `betas` (`[0.9, 0.98]`), `eps` (`1e-9`) và `weight_decay` với ép kiểu `float(...)` tường minh (an toàn với PyYAML).
  - Truyền thêm `grad_accum_steps` (mặc định `1`) và `min_teacher_forcing_ratio` (mặc định `None`) từ YAML sang `Trainer`, hỗ trợ `scheduler_type: none` và hiển thị batch hiệu dụng `batch=B x accum = B_eff`.
- **[`src/training/schedulers.py`](../../src/training/schedulers.py) & [`src/training/trainer.py`](../../src/training/trainer.py):**
  - Bổ sung `MultiStepScheduler` (`milestones`, `gamma`), hỗ trợ `PlateauScheduler(mode="max" | "min")`, `NoamScheduler(..., scale=...)` và `scheduler_type="none"`.
  - Mở rộng `build_forward_adapter(model, pad_id)` tự nhận diện Transformer, `Seq2SeqLSTM` kiểu `Hà` (`src_lengths`, `tgt_input_ids`) và `Seq2SeqLSTM` kiểu `Hưng` (`src, tgt_input, src_mask=(src_ids == pad_id)`).
  - Hỗ trợ `grad_accum_steps` (chia đúng `loss / window_size` ở cửa sổ cuối epoch), giảm tuyến tính `min_teacher_forcing_ratio`, ghi nhận LR trước khi step scheduler cuối epoch, và bổ sung `val_loss_smoothed` / `val_ppl_smoothed` (khi `label_smoothing > 0`) cùng `gpu_mem_mb` vào `history.json` và W&B (`val/bp`, `val/loss_smoothed`, `val/ppl_smoothed`, `system/gpu_mem_mb`) để đối sánh cùng hệ quy chiếu với Baseline LSTM.
- **[`src/evaluation/decode.py`](../../src/evaluation/decode.py) & [`scripts/evaluate.py`](../../scripts/evaluate.py):**
  - Bọc **lazy import** cho `Seq2SeqLSTM` / `Transformer`, hỗ trợ giải mã Greedy & Beam (kèm trích xuất `attn_weights`) cho cả `Seq2SeqLSTM` `Hà` lẫn `Hưng` (`Input Feeding` 5-tuple), và thống nhất cờ `suppress_unk` (`False` mặc định) trên cả hai kiến trúc.
  - Chuẩn hóa `scripts/evaluate.py` đọc được cả schema config `Hà` lẫn `Hưng` (thêm `--config`, `--split both`, `--suppress-unk`), đo kèm `loss`/`ppl` không smoothing (`label_smoothing=0.0`) và thống kê `length_buckets` (`1-10`, `11-20`, `21-35`, `>35` từ nguồn).
- **[`configs/transformer_small.yaml`](../../configs/transformer_small.yaml):**
  - Đồng bộ toàn bộ cấu hình dữ liệu (`IWSLT'15`, `vocab=8000`, `max_len=128`, `batch_size=64`, `use_bucketing=true`) với Baseline LSTM để đối sánh công bằng.
  - Kiến trúc chuẩn: `d_model=256`, `num_heads=4`, `num_layers=4`, `d_ff=1024`, `dropout=0.2`, `norm_first=false` (**Post-LN**), `tie_output_projection=true` (**`11,476,800` tham số**).
  - Lịch học & tối ưu: `epochs=30`, `Adam(betas=(0.9, 0.98), eps=1e-9)`, `NoamScheduler(d_model=256, warmup_steps=4000, factor=1.0)`, `label_smoothing=0.1`, `grad_clip=1.0`, `early_stopping_patience=6`, AMP `bfloat16` tự động.

---

## 2. Kết quả Kiểm thử Tự động ([`tests/test_transformer_train_pipeline.py`](../../tests/test_transformer_train_pipeline.py))

- `pytest -v` (toàn bộ bộ test trên nhánh `Hà`, gồm [`test_training_components.py`](../../tests/test_training_components.py), [`test_trainer_and_scripts.py`](../../tests/test_trainer_and_scripts.py), [`test_decode.py`](../../tests/test_decode.py), [`test_transformer_decode.py`](../../tests/test_transformer_decode.py) và [`test_transformer_train_pipeline.py`](../../tests/test_transformer_train_pipeline.py)): **`83 passed in 28.51s`** *(0 lỗi hồi quy trên Phase 1, Seq2Seq LSTM và Transformer)*.

| Ca kiểm thử | Nội dung xác minh chính | Kết quả |
| :--- | :--- | :---: |
| `test_transformer_small_yaml_model_optimizer_and_noam_lr_schedule` | Load YAML $\rightarrow$ đúng **`11,476,800`** params, giữ `cfg["model"]["arch"] == "transformer"`, kiểm tra `Adam(betas=(0.9, 0.98), eps=1e-9)` (kể cả đầu vào string), kiểm tra LR tại **bước 1 $\approx 2.47 \times 10^{-7}$** và **đỉnh bước 4000 $\approx 9.88 \times 10^{-4}$** | **PASS** |
| `test_transformer_trainer_fit_resume_and_best_metric_init` | Xác nhận `best_metric == -inf` khởi tạo ban đầu; chạy `fit` 2 epochs + `load_checkpoint` `--resume` giữ nguyên `global_step`, `best_metric`, `scheduler.last_epoch` và chạy tiếp Epoch 3 | **PASS** |
| `test_transformer_evaluate_checkpoint_greedy_and_beam` | Chạy `evaluate_checkpoint` (cả `greedy` & `beam=2`) trên checkpoint Transformer vừa lưu, xuất báo cáo JSON đầy đủ | **PASS** |
| `test_optimizer_validation_errors` | Bắt `ValueError` khi `training.betas` sai số lượng phần tử, sai kiểu hoặc `optimizer_type` không hợp lệ | **PASS** |
| `test_optimizer_adamw_and_model_type_alias` | Xác nhận `optimizer_type="adamw"` và alias `model.type` không làm biến đổi dict cấu hình gốc | **PASS** |

---

## 3. Kết quả CLI Smoke Test Thật trên GPU (RTX 4060, `torch.bfloat16`)

1. **Huấn luyện thử 5 batch + Đánh giá 2 batch val (`--no-wandb`):**
   - Log khởi tạo: `=== Huan luyen [ha_transformer_small] | device=cuda | amp=True (torch.bfloat16) | params=11,476,800 | wandb=OFF ===`
   - Tiến trình Warmup LR thực tế qua 5 batch: `4.94e-07 -> 7.41e-07 -> 9.88e-07 -> 1.24e-06 -> 1.48e-06`.
   - Kết thúc Epoch 1 (`4.5s`): `train_loss=9.5060 (ppl=13439.92) | val_loss=9.4410 (ppl=12593.70) | val_bleu=0.00 | lr=1.48e-06 | * BEST *` (đã lưu thành công `best_model.pt` dù `val_bleu = 0.0`).
2. **Đánh giá thử checkpoint từ `scripts/evaluate.py` (`--split val --strategy beam --beam-size 2 --max-batches 2`):**
   - Đọc checkpoint thành công (`epoch=1`, `device=cuda`), giải mã xong **128 câu** (`SacreBLEU = 0.02`, đã xuất `eval_val_beam.json`), sau đó dọn sạch thư mục nháp để sẵn sàng chạy huấn luyện chính thức.
