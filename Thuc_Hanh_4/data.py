import json
import random
import unicodedata
from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from config import PAD, UNK, BOS, EOS, SPECIAL_TOKENS


def tokenize(text):
    """Chuẩn hóa Unicode (NFC), chuyển chữ thường rồi tách theo khoảng trắng."""
    text = unicodedata.normalize("NFC", text)
    return text.lower().split()


def read_split(data_dir, split, max_words):
    path = data_dir / f"small-{split}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Không thấy {path}. Hãy tải small-PhoMT và đặt 3 file "
            f"small-train.json, small-dev.json, small-test.json vào thư mục data/"
        )
    with open(path, encoding="utf-8-sig") as f:  # utf-8-sig để bỏ BOM nếu có
        raw = json.load(f)

    pairs = []
    for item in raw:
        src = tokenize(item["english"])
        tgt = tokenize(item["vietnamese"])
        if 1 <= len(src) <= max_words and 1 <= len(tgt) <= max_words:
            pairs.append((src, tgt))
    return len(raw), pairs


class Vocab:

    def __init__(self, sentences, max_size, min_freq):
        counter = Counter()
        for sent in sentences:
            counter.update(sent)

        # lấy các từ xuất hiện >= min_freq, theo thứ tự từ phổ biến nhất
        words = [w for w, c in counter.most_common() if c >= min_freq]
        words = [w for w in words if w not in SPECIAL_TOKENS]
        words = words[: max_size - len(SPECIAL_TOKENS)]

        self.itos = SPECIAL_TOKENS + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, sentence):
        """Danh sách từ -> danh sách id (từ lạ thành UNK)."""
        return [self.stoi.get(w, UNK) for w in sentence]

    def decode(self, ids):
        """Danh sách id -> danh sách từ. Dừng ở EOS, bỏ PAD/BOS."""
        words = []
        for i in ids:
            if i == EOS:
                break
            if i in (PAD, BOS):
                continue
            words.append(self.itos[i])
        return words


class Collator:
    """
    Ghép nhiều cặp câu thành một batch.
      - câu nguồn: thêm EOS ở cuối
      - câu đích : thêm BOS ở đầu và EOS ở cuối
      - đệm PAD bên phải cho cùng độ dài
    """

    def __init__(self, src_vocab, tgt_vocab):
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __call__(self, batch):
        src_ids = [torch.tensor(self.src_vocab.encode(s) + [EOS]) for s, _ in batch]
        tgt_ids = [torch.tensor([BOS] + self.tgt_vocab.encode(t) + [EOS]) for _, t in batch]

        return {
            "src": pad_sequence(src_ids, batch_first=True, padding_value=PAD),
            "src_len": torch.tensor([len(x) for x in src_ids]),  # độ dài thật
            "tgt": pad_sequence(tgt_ids, batch_first=True, padding_value=PAD),
            # giữ lại từ gốc để chấm ROUGE-L và in ví dụ
            "src_tokens": [s for s, _ in batch],
            "ref_tokens": [t for _, t in batch],
        }


def take_subset(pairs, limit, seed):
    """Lấy ngẫu nhiên `limit` cặp (cố định theo seed). limit=None thì lấy hết."""
    if limit is None or limit >= len(pairs):
        return pairs
    return random.Random(seed).sample(pairs, limit)


def prepare_data(config, data_dir):
    """Đọc 3 tập, xây từ điển, tạo 3 DataLoader. Trả về một dict."""
    pairs = {}
    for split in ["train", "dev", "test"]:
        n_raw, pairs[split] = read_split(data_dir, split, config["max_words"])
        print(f"{split:5s}: {n_raw} cặp gốc -> {len(pairs[split])} cặp sau khi lọc")

    # từ điển xây từ toàn bộ train đã lọc (không dùng dev/test)
    src_vocab = Vocab([p[0] for p in pairs["train"]], config["vocab_size"], config["min_freq"])
    tgt_vocab = Vocab([p[1] for p in pairs["train"]], config["vocab_size"], config["min_freq"])
    print(f"Từ điển Anh: {len(src_vocab)} | Việt: {len(tgt_vocab)}")

    # lấy tập con (nếu có đặt limit)
    pairs["train"] = take_subset(pairs["train"], config["train_limit"], config["seed"])
    pairs["dev"] = take_subset(pairs["dev"], config["dev_limit"], config["seed"])
    pairs["test"] = take_subset(pairs["test"], config["test_limit"], config["seed"])

    collator = Collator(src_vocab, tgt_vocab)
    gen = torch.Generator().manual_seed(config["seed"])  # để thứ tự batch giống nhau giữa các mô hình
    loaders = {
        "train": DataLoader(pairs["train"], batch_size=config["batch_size"],
                            shuffle=True, collate_fn=collator, generator=gen),
        "dev": DataLoader(pairs["dev"], batch_size=config["batch_size"],
                          shuffle=False, collate_fn=collator),
        "test": DataLoader(pairs["test"], batch_size=config["batch_size"],
                           shuffle=False, collate_fn=collator),
    }
    print(f"Đang dùng: train={len(pairs['train'])}, dev={len(pairs['dev'])}, test={len(pairs['test'])}")

    return {
        "src_vocab": src_vocab,
        "tgt_vocab": tgt_vocab,
        "pairs": pairs,
        "collator": collator,
        "loaders": loaders,
    }
