"""
Pelatihan baseline CNN+LSTM — protokol IDENTIK dengan Baseline 1:
train untuk belajar, val untuk memilih epoch terbaik & early stopping (patience 15), test tidak disentuh.

Jalankan:  python cnn_train.py --variant resnet50_frozen --seed 42
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import cnn_cfg as C
from build_vocab import load as load_vocab
from cnn_data_model import CNNLSTM, CNNVQADataset, collate


def ckpt_path(variant, seed):
    return os.path.join(C.cache_dir(variant), "model.pt" if seed == C.SEED else f"model_seed{seed}.pt")


@torch.no_grad()
def evaluate_val(model, loader):
    model.eval()
    ce, bce = nn.CrossEntropyLoss(), nn.BCEWithLogitsLoss()
    vloss = nb = oe_c = oe_t = 0
    tp = fp = fn = 0.0
    for b in loader:
        lo, lm = model(b["q_idx"], b["q_len"], b["visual"])
        oe_m, ml_m = b["atype"] == 0, b["atype"] == 1
        bl = 0.0
        if oe_m.any():
            bl += ce(lo[oe_m], b["t_oe"][oe_m]).item()
            oe_c += (lo[oe_m].argmax(1) == b["t_oe"][oe_m]).sum().item(); oe_t += oe_m.sum().item()
        if ml_m.any():
            bl += bce(lm[ml_m], b["t_ml"][ml_m]).item()
            p = (torch.sigmoid(lm[ml_m]) > C.ML_THRESHOLD).float(); t = b["t_ml"][ml_m]
            tp += (p * t).sum().item(); fp += (p * (1 - t)).sum().item(); fn += ((1 - p) * t).sum().item()
        vloss += bl; nb += 1
    acc = oe_c / oe_t if oe_t else 0.0
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return acc, f1, (acc + f1) / 2, vloss / max(nb, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="resnet50_frozen", choices=list(C.VARIANTS))
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(os.cpu_count() or 4)
    v = load_vocab()
    n_words, n_oe, n_ml = len(v["word2idx"]), len(v["oe2idx"]), len(v["ml2idx"])
    tr, va = CNNVQADataset("train", a.variant), CNNVQADataset("val", a.variant)
    vd = tr.feats.shape[1] * 2 + C.BOX_DIM
    tr_dl = DataLoader(tr, batch_size=C.BATCH_SIZE, shuffle=True, collate_fn=collate)
    va_dl = DataLoader(va, batch_size=C.BATCH_SIZE, shuffle=False, collate_fn=collate)
    model = CNNLSTM(n_words, n_oe, n_ml, vd)
    opt = torch.optim.Adam(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    ce, bce = nn.CrossEntropyLoss(), nn.BCEWithLogitsLoss()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"varian={a.variant} seed={a.seed} | train={len(tr)} val={len(va)} | dim visual={vd} "
          f"| parameter terlatih={n_params:,}")
    ck = ckpt_path(a.variant, a.seed)
    hist, best, best_ep, wait, t0 = [], -1.0, -1, 0, time.time()
    for ep in range(1, C.EPOCHS + 1):
        model.train(); run = 0.0
        for b in tr_dl:
            opt.zero_grad()
            lo, lm = model(b["q_idx"], b["q_len"], b["visual"])
            oe_m, ml_m = b["atype"] == 0, b["atype"] == 1
            loss = torch.zeros(())
            if oe_m.any():
                loss = loss + ce(lo[oe_m], b["t_oe"][oe_m])
            if ml_m.any():
                loss = loss + bce(lm[ml_m], b["t_ml"][ml_m])
            loss.backward(); opt.step(); run += loss.item()
        acc, f1, score, vl = evaluate_val(model, va_dl)
        hist.append({"epoch": ep, "loss": round(run / len(tr_dl), 5), "val_loss": round(vl, 5),
                     "val_oe_acc": round(acc, 4), "val_ml_f1": round(f1, 4)})
        if score > best:
            best, best_ep, wait = score, ep, 0
            torch.save({"state": model.state_dict(), "n_words": n_words, "n_oe": n_oe, "n_ml": n_ml,
                        "visual_dim": vd, "variant": a.variant}, ck)
        else:
            wait += 1
        if ep % 10 == 0 or wait == 0:
            print(f"ep {ep:3d} | loss {run / len(tr_dl):.4f} | val acc {acc:.4f} F1 {f1:.4f} "
                  f"score {score:.4f}{'  <- best' if wait == 0 else ''}")
        if wait >= C.PATIENCE:
            break
    sec = time.time() - t0
    print(f"selesai: epoch terbaik {best_ep}, skor val {best:.4f}, {len(hist)} epoch, {sec:.0f} s -> {ck}")
    json.dump({"variant": a.variant, "seed": a.seed, "n_params": n_params, "best_epoch": best_ep,
               "best_val_score": round(best, 4), "epochs_run": len(hist), "train_seconds": round(sec, 1),
               "n_train": len(tr), "n_val": len(va), "history": hist},
              open(os.path.join(C.cache_dir(a.variant), f"trainlog_seed{a.seed}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
