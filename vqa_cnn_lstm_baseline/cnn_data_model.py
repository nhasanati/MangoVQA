"""
Dataset & model baseline CNN+LSTM (Baseline 2).

Dataset : tiap soal -> indeks kata (kamus Baseline 1), vektor visual [f_img ; f_crop ; b]
          (soal global: f_crop & b = 0), target jawaban (kosakata & kepala Baseline 1).
          Semua soal train dipakai (kotak gold selalu ada, tak ada 'missed' yang dibuang).
Model   : IDENTIK dengan Baseline 1 (Embedding+LSTM, Linear+ReLU visual, fusi [q;v;q*v],
          2x FC 256, kepala softmax & sigmoid) — hanya dimensi masukan visual yang berbeda.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset

import cnn_cfg as C
from cnn_cfg import B
from build_vocab import load as load_vocab, tokenize      # dari Baseline 1 (dibaca saja)


class CNNVQADataset(Dataset):
    def __init__(self, split, variant):
        v = load_vocab()
        self.word2idx, self.oe2idx, self.ml2idx = v["word2idx"], v["oe2idx"], v["ml2idx"]
        z = np.load(os.path.join(C.cache_dir(variant), f"feat_{split}.npz"))
        key2row = {k: i for i, k in enumerate(z["keys"])}
        self.feats = z["feats"]
        d = self.feats.shape[1]
        self.zero = np.zeros(d, dtype=np.float32)
        gold = json.load(open(B.gold_path(split), encoding="utf-8"))
        self.items = []
        for s in gold:
            head = B.head_of(s["question_type"])
            img_row = key2row[f"img|{s['image']}|"]
            if s["level"] == "local":
                crop_row = key2row[f"crop|{s['image']}|{s['object_id']}"]
                box = np.array(s["bbox"], dtype=np.float32)
            else:
                crop_row, box = -1, np.zeros(C.BOX_DIM, dtype=np.float32)
            t_ml = np.zeros(len(self.ml2idx), dtype=np.float32)
            if head == "ml":
                for a in s["answers"]:
                    if a in self.ml2idx:
                        t_ml[self.ml2idx[a]] = 1.0
            unk = self.word2idx["<UNK>"]
            self.items.append({
                "qid": s["question_id"], "qtype": s["question_type"], "head": head,
                "q_idx": [self.word2idx.get(t, unk) for t in tokenize(s["question"])] or [unk],
                "img_row": img_row, "crop_row": crop_row, "box": box,
                "t_oe": self.oe2idx.get(str(s["answer"]), 0) if head == "oe" else 0, "t_ml": t_ml})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        f_crop = self.feats[it["crop_row"]] if it["crop_row"] >= 0 else self.zero
        vis = np.concatenate([self.feats[it["img_row"]], f_crop, it["box"]])
        return {"q_idx": torch.tensor(it["q_idx"]), "visual": torch.from_numpy(vis),
                "atype": 0 if it["head"] == "oe" else 1, "t_oe": it["t_oe"],
                "t_ml": torch.from_numpy(it["t_ml"]), "qid": it["qid"], "qtype": it["qtype"]}


def collate(batch):
    lens = [len(b["q_idx"]) for b in batch]
    q = torch.zeros(len(batch), max(lens), dtype=torch.long)
    for i, b in enumerate(batch):
        q[i, :lens[i]] = b["q_idx"]
    return {"q_idx": q, "q_len": torch.tensor(lens), "visual": torch.stack([b["visual"] for b in batch]),
            "atype": torch.tensor([b["atype"] for b in batch]), "t_oe": torch.tensor([b["t_oe"] for b in batch]),
            "t_ml": torch.stack([b["t_ml"] for b in batch]), "qid": [b["qid"] for b in batch],
            "qtype": [b["qtype"] for b in batch]}


class CNNLSTM(nn.Module):
    def __init__(self, n_words, n_oe, n_ml, visual_dim):
        super().__init__()
        self.embed = nn.Embedding(n_words, C.EMB_DIM, padding_idx=0)
        self.lstm = nn.LSTM(C.EMB_DIM, C.LSTM_HID, num_layers=1, batch_first=True)
        self.vproj = nn.Sequential(nn.Linear(visual_dim, C.LSTM_HID), nn.ReLU())
        self.trunk = nn.Sequential(
            nn.Linear(3 * C.LSTM_HID, C.FUSION_HID), nn.ReLU(), nn.Dropout(C.DROPOUT),
            nn.Linear(C.FUSION_HID, C.FUSION_HID), nn.ReLU(), nn.Dropout(C.DROPOUT))
        self.head_oe = nn.Linear(C.FUSION_HID, n_oe)
        self.head_ml = nn.Linear(C.FUSION_HID, n_ml)

    def forward(self, q_idx, q_len, visual):
        packed = pack_padded_sequence(self.embed(q_idx), q_len.cpu(), batch_first=True, enforce_sorted=False)
        _o, (h, _c) = self.lstm(packed)
        q = h[-1]
        v = self.vproj(visual)
        z = self.trunk(torch.cat([q, v, q * v], dim=1))
        return self.head_oe(z), self.head_ml(z)
