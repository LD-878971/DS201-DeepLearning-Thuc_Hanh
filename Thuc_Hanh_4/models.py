"""
Ba mô hình của bài tập:
  - "none"     : decoder không có attention                      (Bài 1)
  - "bahdanau" : attention cộng (Bahdanau et al., 2014)          (Bài 2)
  - "luong"    : attention global, điểm "general" (Luong, 2015)  (Bài 3)

Quy ước shape: B = batch, S = độ dài câu nguồn, T = độ dài câu đích,
H = hidden_size, E = emb_dim, V = kích thước từ điển.
"""
import random

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from config import PAD, BOS, EOS


# ----------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------
class Encoder(nn.Module):

    def __init__(self, vocab_size, emb_dim, hidden_size, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            emb_dim, hidden_size, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, src, src_len):
        emb = self.dropout(self.embedding(src))                    

        packed = pack_padded_sequence(emb, src_len.cpu(), batch_first=True,
                                      enforce_sorted=False)
        packed_out, (h, c) = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_out, batch_first=True,
                                         total_length=src.size(1))  
        return outputs, h, c                                         


# ----------------------------------------------------------------------
# Attention
# ----------------------------------------------------------------------
def masked_softmax(scores, mask):
    """Gán điểm rất thấp cho vị trí PAD rồi softmax -> trọng số PAD gần bằng 0."""
    scores = scores.masked_fill(~mask, -1e9)
    return torch.softmax(scores, dim=1)


class BahdanauAttention(nn.Module):
    """Attention cộng: score(s, h_i) = v^T tanh(W1 s + W2 h_i)."""

    def __init__(self, hidden_size):
        super().__init__()
        self.W_dec = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_enc = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, query, enc_out, mask):
        energy = torch.tanh(self.W_dec(query).unsqueeze(1) + self.W_enc(enc_out)) 
        scores = self.v(energy).squeeze(2)                                         
        weights = masked_softmax(scores, mask)                                    
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)              
        return context, weights


class LuongAttention(nn.Module):
    """Attention nhân dạng "general": score(s, h_i) = s^T W h_i."""

    def __init__(self, hidden_size):
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, query, enc_out, mask):
        keys = self.W(enc_out)                                          
        scores = torch.bmm(keys, query.unsqueeze(2)).squeeze(2)        
        weights = masked_softmax(scores, mask)                          
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)  
        return context, weights


# ----------------------------------------------------------------------
# Decoder: cả ba loại đều có hàm step() chạy MỘT bước giải mã
# ----------------------------------------------------------------------
class PlainDecoder(nn.Module):

    def __init__(self, vocab_size, emb_dim, hidden_size, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            emb_dim, hidden_size, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out = nn.Linear(hidden_size, vocab_size)

    def step(self, token, h, c, enc_out, mask):
        emb = self.dropout(self.embedding(token)).unsqueeze(1)   
        output, (h, c) = self.lstm(emb, (h, c))                  
        logits = self.out(self.dropout(output.squeeze(1)))       
        return logits, h, c, None


class BahdanauDecoder(nn.Module):

    def __init__(self, vocab_size, emb_dim, hidden_size, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(hidden_size)
        self.lstm = nn.LSTM(
            emb_dim + hidden_size, hidden_size, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out = nn.Linear(hidden_size * 2, vocab_size)

    def step(self, token, h, c, enc_out, mask):
        emb = self.dropout(self.embedding(token))             

        context, weights = self.attention(h[-1], enc_out, mask)    

        lstm_in = torch.cat([emb, context], dim=1).unsqueeze(1)    
        output, (h, c) = self.lstm(lstm_in, (h, c))
        combined = torch.cat([output.squeeze(1), context], dim=1)  
        logits = self.out(self.dropout(combined))                  
        return logits, h, c, weights


class LuongDecoder(nn.Module):

    def __init__(self, vocab_size, emb_dim, hidden_size, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            emb_dim, hidden_size, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = LuongAttention(hidden_size)
        self.combine = nn.Linear(hidden_size * 2, hidden_size)
        self.out = nn.Linear(hidden_size, vocab_size)

    def step(self, token, h, c, enc_out, mask):
        emb = self.dropout(self.embedding(token)).unsqueeze(1)     
        output, (h, c) = self.lstm(emb, (h, c))
        s = output.squeeze(1)                                      

        context, weights = self.attention(s, enc_out, mask)        
        attn_vec = torch.tanh(self.combine(torch.cat([context, s], dim=1)))  
        logits = self.out(self.dropout(attn_vec))                  
        return logits, h, c, weights


# ----------------------------------------------------------------------
# Seq2Seq
# ----------------------------------------------------------------------
class Seq2Seq(nn.Module):
    def __init__(self, model_type, src_vocab_size, tgt_vocab_size,
                 emb_dim, hidden_size, num_layers, dropout):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, emb_dim, hidden_size, num_layers, dropout)

        decoders = {"none": PlainDecoder, "bahdanau": BahdanauDecoder, "luong": LuongDecoder}
        if model_type not in decoders:
            raise ValueError(f"model_type phải là một trong {list(decoders)}")
        self.decoder = decoders[model_type](tgt_vocab_size, emb_dim, hidden_size,
                                            num_layers, dropout)

    def forward(self, src, src_len, tgt, teacher_forcing=0.5):
        enc_out, h, c = self.encoder(src, src_len)
        mask = src != PAD                       

        token = tgt[:, 0]                       
        all_logits = []
        for t in range(1, tgt.size(1)):
            logits, h, c, _ = self.decoder.step(token, h, c, enc_out, mask)
            all_logits.append(logits)

            # teacher forcing: với xác suất p dùng từ đúng, ngược lại dùng từ vừa dự đoán
            if random.random() < teacher_forcing:
                token = tgt[:, t]
            else:
                token = logits.argmax(dim=1)

        return torch.stack(all_logits, dim=1)   

    @torch.no_grad()
    def translate(self, src, src_len, max_len):
        """
        Dịch greedy (không dùng câu đích): mỗi bước chọn từ có xác suất cao nhất.
        Trả về ids [B, T'] và trọng số attention [B, T', S] (None nếu không có attention).
        """
        self.eval()
        enc_out, h, c = self.encoder(src, src_len)
        mask = src != PAD

        batch_size = src.size(0)
        token = torch.full((batch_size,), BOS, dtype=torch.long, device=src.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device)

        all_ids, all_weights = [], []
        for _ in range(max_len):
            logits, h, c, weights = self.decoder.step(token, h, c, enc_out, mask)
            logits[:, PAD] = -1e9              
            logits[:, BOS] = -1e9
            token = logits.argmax(dim=1)

            token = torch.where(finished, torch.full_like(token, PAD), token)
            all_ids.append(token)
            if weights is not None:
                all_weights.append(weights)

            finished = finished | (token == EOS)
            if finished.all():
                break

        ids = torch.stack(all_ids, dim=1)
        weights = torch.stack(all_weights, dim=1) if all_weights else None
        return ids, weights


def build_model(model_type, src_vocab, tgt_vocab, config):
    """Tạo mô hình từ cấu hình."""
    return Seq2Seq(
        model_type, len(src_vocab), len(tgt_vocab),
        config["emb_dim"], config["hidden_size"], config["num_layers"], config["dropout"],
    )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
