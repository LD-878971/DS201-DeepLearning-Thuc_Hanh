import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import pandas as pd

from config import EOS, MODEL_NAMES


def plot_curves(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, hist in histories.items():
        axes[0].plot(hist["epoch"], hist["train_loss"], marker="o", label=MODEL_NAMES[name])
        axes[1].plot(hist["epoch"], hist["dev_rouge_l"], marker="o", label=MODEL_NAMES[name])

    axes[0].set_title("Train loss theo epoch")
    axes[0].set_ylabel("Loss / token")
    axes[1].set_title("ROUGE-L (F1) trên dev theo epoch")
    axes[1].set_ylabel("ROUGE-L")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_test_outputs(name, result, out_dir, n_examples=3):
    table = pd.DataFrame({
        "source": [" ".join(s) for s in result["srcs"]],
        "reference": [" ".join(r) for r in result["refs"]],
        "hypothesis": [" ".join(h) for h in result["hyps"]],
        "rouge_l": result["scores"],
    })
    table.to_csv(out_dir / f"test_translations_{name}.csv", index=False, encoding="utf-8-sig")

    ordered = table.sort_values("rouge_l", ascending=False)
    lines = [f"=== {MODEL_NAMES[name]} ===", ""]
    groups = [("Câu dịch TỐT NHẤT", ordered.head(n_examples)),
              ("Câu dịch KÉM NHẤT", ordered.tail(n_examples))]
    for title, rows in groups:
        lines.append(f"--- {title} ---")
        for _, row in rows.iterrows():
            lines.append(f"Nguồn     : {row['source']}")
            lines.append(f"Tham chiếu: {row['reference']}")
            lines.append(f"Mô hình   : {row['hypothesis']}")
            lines.append(f"ROUGE-L   : {row['rouge_l']:.4f}")
            lines.append("")
    (out_dir / f"examples_{name}.txt").write_text("\n".join(lines), encoding="utf-8")


def save_attention_heatmaps(model, name, test_pairs, data, config, device, out_dir, n=3):

    chosen = [p for p in test_pairs if 3 <= len(p[0]) <= 12][:n]
    if not chosen:
        return
    batch = data["collator"](chosen)
    ids, weights = model.translate(batch["src"].to(device), batch["src_len"],
                                   config["max_words"] + 1)

    for k in range(len(chosen)):
        row = ids[k].tolist()
        n_out = row.index(EOS) + 1 if EOS in row else len(row)   # cắt tại EOS
        out_words = [data["tgt_vocab"].itos[i] for i in row[:n_out]]
        src_words = chosen[k][0] + ["<eos>"]
        matrix = weights[k, :n_out, :len(src_words)].cpu().numpy()

        fig, ax = plt.subplots(figsize=(1 + 0.7 * len(src_words), 1 + 0.5 * len(out_words)))
        image = ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(src_words)))
        ax.set_xticklabels(src_words, rotation=45, ha="right")
        ax.set_yticks(range(len(out_words)))
        ax.set_yticklabels(out_words)
        ax.set_xlabel("Từ nguồn (tiếng Anh)")
        ax.set_ylabel("Từ sinh ra (tiếng Việt)")
        ax.set_title(f"Attention - {MODEL_NAMES[name]} (câu {k + 1})")
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(out_dir / f"heatmap_{name}_{k + 1}.png", dpi=150)
        plt.close(fig)
