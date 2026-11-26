from pathlib import Path

import torch

# 4 token đặc biệt, id cố định ở đầu từ điển
PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]

# Đường dẫn: thư mục data/ chứa 3 file small-train/dev/test.json
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "small-PhoMT"
OUT_DIR = BASE_DIR / "results"

# Cấu hình theo đề bài (Phần C)
CONFIG = {
    "emb_dim": 256,
    "hidden_size": 256,
    "num_layers": 3,        # 3 lớp LSTM cho encoder và 3 lớp cho decoder
    "dropout": 0.3,
    "batch_size": 32,
    "lr": 1e-3,
    "epochs": 10,
    "teacher_forcing": 0.5,  
    "clip": 1.0,             
    "max_words": 50,         
    "vocab_size": 10000,     
    "min_freq": 2,
    "train_limit": None,     
    "dev_limit": None,
    "test_limit": None,
    "seed": 42,
}

QUICK_CONFIG = {
    "emb_dim": 64,
    "hidden_size": 64,
    "num_layers": 2,
    "epochs": 2,
    "max_words": 25,
    "vocab_size": 3000,
    "train_limit": 500,
    "dev_limit": 100,
    "test_limit": 100,
}

MODEL_NAMES = {
    "none": "Bài 1 - Không attention",
    "bahdanau": "Bài 2 - Bahdanau",
    "luong": "Bài 3 - Luong",
}


def get_device():
    """Dùng GPU nếu có, không thì dùng CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
