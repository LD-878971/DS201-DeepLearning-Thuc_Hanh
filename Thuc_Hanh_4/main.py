"""
main.py - Chạy toàn bộ Lab 4: huấn luyện 3 mô hình, chấm test, lưu kết quả

Cách chạy (đứng trong thư mục chứa các file này):
    python main.py                      # chạy cả 3 mô hình với cấu hình đề bài
    python main.py --model bahdanau     # chỉ chạy một mô hình (none | bahdanau | luong)
    python main.py --quick              # chạy thử nhanh để kiểm tra code
"""
import argparse
import random

import numpy as np
import pandas as pd
import torch

from config import CONFIG, QUICK_CONFIG, DATA_DIR, OUT_DIR, MODEL_NAMES, get_device
from data import prepare_data
from models import build_model, count_parameters
from trainer import fit, evaluate
from visualize import plot_curves, save_test_outputs, save_attention_heatmaps
from pathlib import Path


def set_seed(seed):
    """Cố định seed để kết quả lặp lại được."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_one_model(name, data, config, device, out_dir):
    """Huấn luyện + chấm test cho một mô hình. Trả về (lịch sử, dòng tổng hợp)."""
    print(f"\n{'=' * 60}\n{MODEL_NAMES[name]}\n{'=' * 60}")
    set_seed(config["seed"])  # cùng seed cho cả 3 mô hình để so sánh công bằng

    model = build_model(name, data["src_vocab"], data["tgt_vocab"], config).to(device)
    n_params = count_parameters(model)
    print(f"Số tham số: {n_params:,}")

    history, best_epoch = fit(model, name, data, config, device, out_dir)
    history.to_csv(out_dir / f"history_{name}.csv", index=False)

    # chấm test một lần với checkpoint tốt nhất
    test = evaluate(model, data["loaders"]["test"], data["tgt_vocab"], config, device)
    print(f"[{name}] ROUGE-L test = {test['rouge_l']:.4f}")

    save_test_outputs(name, test, out_dir)
    if name != "none":  # chỉ mô hình có attention mới có heatmap
        save_attention_heatmaps(model, name, data["pairs"]["test"], data,
                                config, device, out_dir)

    summary = {
        "Mô hình": MODEL_NAMES[name],
        "ROUGE-L dev": history.loc[best_epoch - 1, "dev_rouge_l"],
        "ROUGE-L test": test["rouge_l"],
        "Số tham số": n_params,
        "Giây/epoch": history["seconds"].mean(),
        "Epoch tốt nhất": best_epoch,
    }
    return history, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all", choices=["all", "none", "bahdanau", "luong"])
    parser.add_argument("--quick", action="store_true", help="chạy thử với cấu hình nhỏ")
    parser.add_argument("--epochs", type=int, default=None, help="ghi đè số epoch")
    parser.add_argument("--data_dir", default=str(DATA_DIR))
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    config = dict(CONFIG)
    if args.quick:
        config.update(QUICK_CONFIG)
    if args.epochs is not None:
        config["epochs"] = args.epochs

    out_dir = Path(args.out_dir) if args.out_dir else (
        OUT_DIR.parent / "results_quick" if args.quick else OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print("Thiết bị:", device)
    print("Cấu hình:", config)

    set_seed(config["seed"])
    data = prepare_data(config, Path(args.data_dir))

    names = ["none", "bahdanau", "luong"] if args.model == "all" else [args.model]
    histories, rows = {}, []
    for name in names:
        histories[name], summary = run_one_model(name, data, config, device, out_dir)
        rows.append(summary)

    # bảng tổng hợp + đồ thị
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    plot_curves(histories, out_dir / "curves.png")

    print("\n" + "=" * 60 + "\nBẢNG TỔNG HỢP\n" + "=" * 60)
    print(table.round(4).to_string(index=False))
    print(f"\nKết quả đã lưu trong: {out_dir}")


if __name__ == "__main__":
    main()
