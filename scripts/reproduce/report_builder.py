"""Build consolidated Markdown summary (`summary_tables.md`) matching Nhom03_DeTai08.pdf tables."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import sacrebleu
import torch

from scripts.reproduce.common import BUCKET_ORDER, SACREBLEU_TOKENIZE


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None:
        return "—"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _render_core_sections(core: dict[str, Any], lines: list[str]) -> None:
    t2 = core["table2_data_and_bpe"]
    lines.append("## 1. Bảng 2 & Mục 4.1 — Thống kê Dữ liệu & BPE (`vocab=8,000, max_len=128`)\n")
    flt = t2.get("filtering")
    if flt:
        lines.append(
            f"- **Lọc tập train gốc:** `{flt['raw_total']:,}` $\\to$ `{flt['kept']:,}` cặp "
            f"(loại `{flt['dropped_total']:,}`: rỗng=`{flt['dropped_empty']:,}`, "
            f"`>128` từ=`{flt['dropped_too_long']:,}`, trùng lặp=`{flt['dropped_duplicate']:,}`).\n"
        )
    lines.append(
        "| Tập | Cặp câu | Từ EN (Mean / Med / p95) | Từ VI (Mean / Med / p95) | Tỷ lệ VI/EN | BPE EN (Mean / Fert / @128) | BPE VI (Mean / Fert / @128) |"
    )
    lines.append("| :--- | ---: | :---: | :---: | ---: | :---: | :---: |")
    for split in ("train", "val", "test"):
        sp = t2["splits"][split]
        ew = sp["words"]["en"]
        vw = sp["words"]["vi"]
        eb = sp["bpe"]["en"]
        vb = sp["bpe"]["vi"]
        lines.append(
            f"| `{split}` | {sp['num_pairs']:,} | {ew['mean']:.2f} / {ew['median']:.1f} / {ew['p95']:.1f} | "
            f"{vw['mean']:.2f} / {vw['median']:.1f} / {vw['p95']:.1f} | {sp['words']['vi_en_ratio']:.2f} | "
            f"{eb['mean_bpe_with_specials']:.2f} / {eb['subword_fertility']:.4f} / {eb['coverage_at_128_pct']:.2f}% | "
            f"{vb['mean_bpe_with_specials']:.2f} / {vb['subword_fertility']:.4f} / {vb['coverage_at_128_pct']:.2f}% |"
        )
    lines.append("")

    t3 = core["table3_model_footprints"]
    lines.append("## 2. Bảng 3 — Quy mô Tham số & Dung lượng Checkpoint\n")
    lines.append("| Mô hình | Unique Trainable Params | Tied Params | Raw `state_dict` | Dung lượng `.pt` |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for key in ("baseline_lstm", "transformer_preln"):
        r = t3[key]
        lines.append(
            f"| **{r['label']}** | `{r['unique_trainable_params']:,}` ({r['unique_params_millions']:.2f}M) | "
            f"`{r['tied_params']:,}` ({r['tied_params_millions']:.2f}M) | `{r['state_dict_raw_params']:,}` | "
            f"{_fmt(r['checkpoint_size_mb'])} MB |"
        )
    lines.append("")

    t4 = core["table4_main_comparison"]
    lines.append("## 3. Bảng 4 — Đối sánh Chính Bi-LSTM vs. Transformer Pre-LN (`Paired Bootstrap N=1,000`)\n")
    first_row = next(iter(t4.values()))
    sig_str = first_row["transformer"].get("signature", "")
    lines.append(f"- **Chữ ký SacreBLEU:** `{sig_str}`\n")
    lines.append(
        "| Cấu hình | Bi-LSTM BLEU ± CI95 | Transformer BLEU ± CI95 | Δ BLEU (`p`) | "
        "Bi-LSTM chrF2++ | Transformer chrF2++ | Δ chrF2++ (`p`) | BP (`LSTM → TF`) | LR (`LSTM → TF`) | PPL (`LSTM → TF`) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cfg_key in ("val_greedy", "val_beam", "test_greedy", "test_beam"):
        row = t4[cfg_key]
        l = row["lstm"]
        t = row["transformer"]
        sb = row["significance"]["bleu"]
        sc = row["significance"]["chrf2pp"]
        l_lr = l.get("length_ratio")
        t_lr = t.get("length_ratio")
        lines.append(
            f"| `{cfg_key}` | {l['bleu']:.2f} ± {sb['base_ci95']:.2f} | **{t['bleu']:.2f} ± {sb['cand_ci95']:.2f}** | "
            f"{sb['delta']:+.2f} (`{sb['p_value']:.4f}`) | {l['chrf2pp']:.2f} | **{t['chrf2pp']:.2f}** | "
            f"{sc['delta']:+.2f} (`{sc['p_value']:.4f}`) | {l['brevity_penalty']:.4f} → {t['brevity_penalty']:.4f} | "
            f"{_fmt(l_lr, 4)} → {_fmt(t_lr, 4)} | {_fmt(l.get('ppl'))} → {_fmt(t.get('ppl'))} |"
        )
    lines.append("")


def _render_ablations_sections(abl: dict[str, Any], lines: list[str]) -> None:
    t7 = abl["table7_architecture_ablations"]
    lines.append("## 4. Bảng 7 — Ablation Kiến trúc Transformer (#1–#3, `k=4, α=0.6`)\n")
    fps = t7["footprints"]
    variants = t7["variants"]
    sigs = t7["significance_preln_minus_variant"]

    col_val = t7["postln_collapse_val_greedy"]
    lines.append(
        f"- **#1a. Post-LN gốc (Collapse E8):** `val_greedy` BLEU = `{col_val['bleu']:.2f}`, "
        f"`val_ppl` = `{_fmt(col_val.get('ppl'))}`, Unique Params = `{fps['transformer_postln_collapse']['unique_params_millions']:.2f}M`.\n"
    )
    lines.append(
        "| Biến thể Transformer | Tham số | `val Greedy` BLEU / chrF (`p`) | `val Beam` BLEU / chrF (`p`) | `val PPL` | "
        "`test Greedy` BLEU / chrF (`p`) | `test Beam` BLEU / chrF (`p`) | `test PPL` | VRAM (MB) |"
    )
    lines.append("| :--- | ---: | :---: | :---: | ---: | :---: | :---: | ---: | ---: |")
    order = (
        ("transformer_preln", "Pre-LN 4L / 4H (Chuẩn)"),
        ("transformer_ablation_postln", "#1b. Controlled Post-LN"),
        ("transformer_ablation_heads1", "#2. Single-Head (h=1)"),
        ("transformer_ablation_layers2", "#3. Shallow (L=2)"),
    )

    def _cell_with_p(res_map: dict[str, Any], s_map: dict[str, Any] | None, cfg: str) -> str:
        r = res_map[cfg]
        if s_map is None:
            return f"{r['bleu']:.2f} / {r['chrf2pp']:.2f}"
        p_val = s_map[cfg]["bleu"]["p_value"]
        return f"{r['bleu']:.2f} / {r['chrf2pp']:.2f} (`{p_val:.3f}`)"

    for key, label in order:
        v = variants[key]
        fp = fps[key]
        s_map = sigs.get(key)
        lines.append(
            f"| **{label}** | {fp['unique_params_millions']:.2f}M | "
            f"{_cell_with_p(v, s_map, 'val_greedy')} | {_cell_with_p(v, s_map, 'val_beam')} | "
            f"{_fmt(v['val_greedy'].get('ppl'))} | {_cell_with_p(v, s_map, 'test_greedy')} | "
            f"{_cell_with_p(v, s_map, 'test_beam')} | {_fmt(v['test_greedy'].get('ppl'))} | "
            f"{_fmt(fp.get('peak_vram_probe_mb'), 1)} |"
        )
    lines.append("")

    t8 = abl["table8_postln_and_heads"]
    lines.append("## 5. Bảng 8 & Phân hóa Head — Chẩn đoán Post-LN (`val[0]`) & 64 câu `val`\n")
    rh = t8["representation_health"]
    lines.append(
        f"- `val[0]` dài `S = {t8['val0_source_len']}` token (trần Entropy phân phối đều $\\ln(S) = {t8['uniform_entropy_ceiling']:.3f}$).\n"
    )
    lines.append("| Mô hình | `Enc L3 std_pos` | `enc_out std_pos` | `enc_out cos_sim` | `dec_cross` Entropy (L0–L3) | `grad_norm` (E1 → Cuối) |")
    lines.append("| :--- | ---: | ---: | ---: | :---: | :---: |")
    for key in (
        "transformer_postln_collapse",
        "transformer_ablation_postln",
        "transformer_preln",
        "transformer_ablation_heads1",
    ):
        r = rh[key]
        enc_l3 = r["encoder_layers"][-1]["std_pos"]
        gn = r["grad_norm"]
        gn_str = (
            f"{gn['epoch1_grad_norm']} → {gn['final_grad_norm']}"
            if gn.get("epoch1_grad_norm") is not None
            else "log W&B (không lưu trong .pt)"
        )
        lines.append(
            f"| `{key}` | {enc_l3:.4f} | {r['enc_out_std_pos']:.4f} | {r['enc_out_cos_sim']:.4f} | "
            f"`{r['dec_cross_entropy']}` | {gn_str} |"
        )

    hs = t8["head_specialization"]
    hs4 = hs["4h"]
    hs1 = hs["1h"]
    lines.append(
        f"\n- **Phân hóa Head (`{hs['num_sentences']}` câu `val`):** "
        f"`4h` JSD `encoder_self` = `{hs4['jsd_bits']['encoder_self']}` bits; "
        f"`decoder_cross` = `{hs4['jsd_bits']['decoder_cross']}` bits.\n"
        f"- **`dec_cross L0` Head Entropy (nats):** `4h = {hs4['dec_cross_l0_head_entropy_nats']}` vs `1h = {hs1['dec_cross_l0_head_entropy_nats']}`.\n"
        f"- **Khoảng cách chú ý TB $\\bar{{d}}_h$:** "
        f"`Enc L1` (`4h={hs4['encoder_self_mean_distance'][1]}` vs `1h={hs1['encoder_self_mean_distance'][1]}`), "
        f"`Enc L2` (`4h={hs4['encoder_self_mean_distance'][2]}` vs `1h={hs1['encoder_self_mean_distance'][2]}`), "
        f"`Dec L3 self` (`4h={hs4['decoder_self_mean_distance'][3]}` vs `1h={hs1['decoder_self_mean_distance'][3]}`).\n"
    )

    t9 = abl["table9_decoding_sweep"]
    t9_sig = t9.get("significance", {})
    lines.append("## 6. Bảng 9 — Ablation #4: Quét Beam Search `(k, alpha)` trên Pre-LN\n")
    lines.append("| Tập | Cấu hình `(k, α)` | SacreBLEU | `chrF2++` | `BP` | Δ BLEU (`p`) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | :---: |")

    def _fmt_t9_delta(sig_key: str, ref_label: str) -> str:
        entry = t9_sig.get(sig_key)
        if not entry:
            return "—"
        b = entry["bleu"]
        return f"{b['delta']:+.2f} vs. {ref_label} (`{b['p_value']:.3f}`)"

    val_rows = [
        ("val", "k1_greedy", "Greedy (k=1)", None),
        ("val", "k2_a0.6", "(2, 0.6)", None),
        ("val", "k4_a0.6", "(4, 0.6) mặc định", _fmt_t9_delta("val_beam4_vs_greedy", "G")),
        ("val", "k6_a0.6", "(6, 0.6) (k*)", _fmt_t9_delta("val_k6a06_vs_k4a06", "k=4")),
        ("val", "k4_a0.0", "(4, 0.0)", _fmt_t9_delta("val_k4a00_vs_k4a06", "0.6")),
        ("val", "k4_a0.8", "(4, 0.8)", None),
        ("val", "k4_a1.0", "(4, 1.0)", None),
        ("val", "k4_a1.2", "(4, 1.2) (α*)", _fmt_t9_delta("val_k4a12_vs_k4a06", "0.6")),
        ("val", "k6_a1.2", "(6, 1.2) Tổ hợp", _fmt_t9_delta("val_k6a12_vs_k4a06", "(4; 0.6)")),
    ]
    for sp_lbl, tag, disp, delta_col in val_rows:
        r = t9["val_sweep"].get(tag)
        if not r:
            continue
        lines.append(
            f"| `{sp_lbl}` | `{disp}` | {r['bleu']:.2f} | {r['chrf2pp']:.2f} | "
            f"{r['brevity_penalty']:.4f} | {delta_col or '—'} |"
        )

    test_rows = [
        ("test", "k1_greedy", "Greedy (k=1)", None),
        ("test", "k4_a0.6", "(4, 0.6) mặc định", _fmt_t9_delta("test_beam4_vs_greedy", "G")),
        ("test", "k6_a1.2", "(6, 1.2) tối ưu", _fmt_t9_delta("test_k6a12_vs_k4a06", "(4; 0.6)")),
    ]
    for sp_lbl, tag, disp, delta_col in test_rows:
        r = t9["test_confirmation"].get(tag)
        if not r:
            continue
        lines.append(
            f"| **`{sp_lbl}`** | `{disp}` | **{r['bleu']:.2f}** | {r['chrf2pp']:.2f} | "
            f"{r['brevity_penalty']:.4f} | {delta_col or '—'} |"
        )
    lines.append("")

    t10 = abl["table10_length_buckets"]
    lines.append("## 7. Bảng 10 — Hiệu năng theo 4 Nhóm Độ dài Câu (`tst2013`)\n")
    first_t10 = next(iter(t10.values()))["buckets"]
    headers = []
    for k in BUCKET_ORDER:
        binfo = first_t10[k]
        headers.append(f"`{k}` ({binfo['num_sentences']}; {binfo['ratio']*100:.1f}%)")
    lines.append(f"| Cấu hình | {' | '.join(headers)} | Tổng (`BLEU / BP`) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | :---: |")
    for label, row in t10.items():
        b = row["buckets"]
        cells = " | ".join(
            f"{_fmt(b[k]['bleu'])} (BP {b[k]['brevity_penalty']:.3f})"
            if b[k]["bleu"] is not None and b[k].get("brevity_penalty") is not None
            else _fmt(b[k]["bleu"])
            for k in BUCKET_ORDER
        )
        lines.append(
            f"| `{label}` | {cells} | {row['overall_bleu']:.2f} (`{row['overall_bp']:.4f}`) |"
        )
    lines.append("")


def _render_qualitative_sections(qual: dict[str, Any], lines: list[str]) -> None:
    fig2 = qual["figure2_attention"]
    lines.append("## 8. Hình 2 & Mục 5.4 — Trực quan hóa Bản đồ Chú ý (`k=4, alpha=0.6`, Layer 2)\n")
    lines.append(
        "| Mẫu `tst2013` | `LSTM` (Ent / Peak / ρ / sink) | `Transformer L2` (Ent / Peak / ρ / sink) | Tệp hình ảnh |"
    )
    lines.append("| :---: | :---: | :---: | :--- |")
    for c in fig2["cases"]:
        ls = c["lstm_stats_word"]
        ts = c["tf_stats_word"]
        png_path = Path(c["plots"]["side_by_side"]["png"]).name
        lines.append(
            f"| `#{c['test_index']}` | {ls['mean_entropy']:.2f} / {ls['mean_max_weight']:.2f} / "
            f"{ls['monotonicity_spearman']:.2f} / {ls['special_token_mass']:.3f} | "
            f"{ts['mean_entropy']:.2f} / {ts['mean_max_weight']:.2f} / "
            f"{ts['monotonicity_spearman']:.2f} / {ts['special_token_mass']:.3f} | `figures/{png_path}` |"
        )
    lines.append("")

    t11 = qual["table11_qualitative"]
    lines.append("## 9. Bảng 11 — Ví dụ Dịch Định tính Tốt / Xấu (`test_beam`, `k=4, α=0.6`)\n")
    lines.append("| ID | Loại | Sent-BLEU (`LSTM → TF`) | Độ dài từ (`SRC / REF / LSTM / TF`) | Câu nguồn (EN) |")
    lines.append("| :---: | :--- | :---: | :---: | :--- |")
    for row in t11:
        lines.append(
            f"| `#{row['test_index']}` | {row['category']} | {row['lstm_sent_bleu']:.2f} → **{row['tf_sent_bleu']:.2f}** | "
            f"{row['src_words']} / {row['ref_words']} / {row['lstm_words']} / {row['tf_words']} | {row['src']} |"
        )
    lines.append(f"\n- Bảng đầy đủ EN / REF / LSTM / TF đã xuất ra `{Path(qual['table11_csv']).name}`.\n")


def _render_benchmark_sections(bench: dict[str, Any], lines: list[str]) -> None:
    hw = bench["hardware"]
    t5 = bench["table5_training_benchmark"]
    t6 = bench["table6_inference_benchmark"]
    lines.append("## 10. Bảng 5 & 6 — Benchmark Phần cứng (Phụ thuộc GPU thực tế)\n")
    lines.append(
        f"- **Thiết bị đo:** `{hw['gpu_name']}` (`{hw['device']}` | PyTorch `{hw['torch_version']}` | CUDA `{hw['cuda_version']}`)\n"
    )
    lines.append("### Bảng 5 — Huấn luyện Phân tầng")
    lines.append(
        "| Chế độ đo | Mô hình | AMP | Lô | `s/Ep` | Thông lượng `total (tgt) tok/s` | Peak VRAM (`alloc / res MB`) |"
    )
    lines.append("| :--- | :--- | :---: | ---: | ---: | :---: | :---: |")
    rows = [
        ("native_config", t5["native_config"]["lstm"]),
        ("native_config", t5["native_config"]["transformer"]),
        ("matched_batch_32", t5["matched_batch_32"]["lstm"]),
        ("matched_batch_32", t5["matched_batch_32"]["transformer"]),
        ("native_bf16_check", t5["native_config"]["lstm_bf16_check"]),
    ]
    if t5["native_config"].get("layers2") is not None:
        rows.append(("ablation_layers2", t5["native_config"]["layers2"]))
    for mode, r in rows:
        lines.append(
            f"| `{mode}` | {r['label']} | `{r['amp_dtype']}` | {r['batch_size']}×{r['grad_accum_steps']} | "
            f"{r['est_sec_per_epoch']:.2f} | {r['total_tokens_per_sec']:,.1f} ({r['tgt_tokens_per_sec']:,.1f}) | "
            f"{r['peak_vram_allocated_mb']:.1f} / {r.get('peak_vram_reserved_mb', 0.0):.1f} |"
        )

    lines.append("\n### Bảng 6 — Suy luận Toàn tập (`val` / `test`)")
    lines.append(r"| Cấu hình | Bi-LSTM (`câu/s; ms`) | Transformer Pre-LN (`câu/s; ms`) | `LSTM/TF` |")
    lines.append("| :--- | :---: | :---: | ---: |")
    speedup_map = t6.get("speedup_lstm_over_tf", {})
    for cfg_key in ("val_greedy", "val_beam", "test_greedy", "test_beam"):
        l = t6["baseline_lstm"][cfg_key]
        t = t6["transformer_preln"][cfg_key]
        l_ms = l.get("ms_per_sentence", round(1000.0 * l["elapsed_sec"] / max(l["num_sentences"], 1), 2))
        t_ms = t.get("ms_per_sentence", round(1000.0 * t["elapsed_sec"] / max(t["num_sentences"], 1), 2))
        ratio = speedup_map.get(
            cfg_key,
            round(l["sentences_per_sec"] / max(t["sentences_per_sec"], 1e-6), 2),
        )
        lines.append(
            f"| `{cfg_key}` | {l['sentences_per_sec']:.2f} ({l_ms:.2f}) | "
            f"{t['sentences_per_sec']:.2f} ({t_ms:.2f}) | **{ratio:.2f}×** |"
        )
    lines.append("")


def build_summary_markdown(output_dir: Path) -> Path:
    """Assemble `summary_tables.md` from any completed stage JSON files in `output_dir`."""
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    lines: list[str] = [
        "# Tổng hợp Kết quả Tái tạo Thực nghiệm — Dịch máy Anh–Việt (Đề tài 8)\n",
        f"- **Thời điểm tạo:** `{datetime.now().isoformat(timespec='seconds')}`",
        f"- **Môi trường:** PyTorch `{torch.__version__}` | Thiết bị `{gpu_name}` | SacreBLEU `{sacrebleu.__version__}` (`tokenize={SACREBLEU_TOKENIZE}`, `eps=0.0` cho PPL)\n",
        "---\n",
    ]

    core = _load_json_if_exists(output_dir / "stage_core.json")
    abl = _load_json_if_exists(output_dir / "stage_ablations.json")
    qual = _load_json_if_exists(output_dir / "stage_qualitative.json")
    bench = _load_json_if_exists(output_dir / "stage_benchmark.json")

    if core:
        _render_core_sections(core, lines)
    if abl:
        _render_ablations_sections(abl, lines)
    if qual:
        _render_qualitative_sections(qual, lines)
    if bench:
        _render_benchmark_sections(bench, lines)

    if not any((core, abl, qual, bench)):
        lines.append("_Chưa có dữ liệu stage nào trong thư mục đầu ra._\n")

    out_path = output_dir / "summary_tables.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
