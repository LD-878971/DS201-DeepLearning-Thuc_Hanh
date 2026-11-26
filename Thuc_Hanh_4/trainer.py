import time

import pandas as pd
import torch
import torch.nn as nn

from config import PAD
from metrics import rouge_l


def train_one_epoch(model, loader, optimizer, criterion, config, device):
    model.train()
    total_loss, total_tokens = 0.0, 0

    for batch in loader:
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)

        optimizer.zero_grad()
        logits = model(src, batch["src_len"], tgt, config["teacher_forcing"]) 
        gold = tgt[:, 1:]                                                     

        loss = criterion(logits.reshape(-1, logits.size(-1)), gold.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config["clip"])  
        optimizer.step()

        n_tokens = (gold != PAD).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

    return total_loss / total_tokens


@torch.no_grad()
def evaluate(model, loader, tgt_vocab, config, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    total_loss, total_tokens = 0.0, 0
    srcs, refs, hyps = [], [], []

    for batch in loader:
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)

        # (1) loss với câu đích đúng
        logits = model(src, batch["src_len"], tgt, teacher_forcing=1.0)
        gold = tgt[:, 1:]
        total_loss += loss_fn(logits.reshape(-1, logits.size(-1)), gold.reshape(-1)).item()
        total_tokens += (gold != PAD).sum().item()

        # (2) tự dịch bằng greedy, không dùng câu đích
        ids, _ = model.translate(src, batch["src_len"], config["max_words"] + 1)
        for row in ids.cpu().tolist():
            hyps.append(tgt_vocab.decode(row))
        srcs += batch["src_tokens"]
        refs += batch["ref_tokens"]

    scores = [rouge_l(h, r)[2] for h, r in zip(hyps, refs)]
    return {
        "loss": total_loss / total_tokens,
        "rouge_l": sum(scores) / len(scores),
        "srcs": srcs, "refs": refs, "hyps": hyps, "scores": scores,
    }


def fit(model, name, data, config, device, out_dir):
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)  
    ckpt_path = out_dir / f"{name}.pt"

    best_rouge, best_loss, best_epoch = -1.0, float("inf"), 0
    history = []

    for epoch in range(1, config["epochs"] + 1):
        start = time.time()
        train_loss = train_one_epoch(model, data["loaders"]["train"], optimizer,
                                     criterion, config, device)
        seconds = time.time() - start

        dev = evaluate(model, data["loaders"]["dev"], data["tgt_vocab"], config, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_loss": dev["loss"],
            "dev_rouge_l": dev["rouge_l"],
            "seconds": seconds,
        })
        print(f"[{name}] epoch {epoch}/{config['epochs']} | train_loss={train_loss:.4f} "
              f"| dev_loss={dev['loss']:.4f} | dev_ROUGE-L={dev['rouge_l']:.4f} "
              f"| {seconds:.0f}s")

        better = dev["rouge_l"] > best_rouge or (
            dev["rouge_l"] == best_rouge and dev["loss"] < best_loss)
        if better:
            best_rouge, best_loss, best_epoch = dev["rouge_l"], dev["loss"], epoch
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"[{name}] checkpoint tốt nhất: epoch {best_epoch} (dev ROUGE-L = {best_rouge:.4f})")
    return pd.DataFrame(history), best_epoch
