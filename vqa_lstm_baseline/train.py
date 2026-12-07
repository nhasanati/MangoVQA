"""
Training baseline VQA YOLO+LSTM dengan LOSS MASKING dua kepala.

  * Tiap sampel hanya menghukum kepala yang cocok answer_type-nya:
      open_ended  -> CrossEntropy pada kepala OE
      multi_label -> BCEWithLogits pada kepala ML
  * Trunk (badan bersama) belajar dari SEMUA sampel; tiap kepala dari jenisnya.
  * Validasi tiap epoch -> simpan checkpoint terbaik -> early stopping.

Jalankan:  python train.py                 (seed utama cfg.SEED -> cache/model.pt)
           python train.py --seed 1        (-> cache/model_seed1.pt)
Prasyarat: build_vocab.py & extract_features.py sudah dijalankan.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import cfg
from build_vocab import load as load_vocab
from dataset import VQADataset, collate
from model import VQALSTM



def ckpt_path(seed):
    name = "model.pt" if seed == cfg.SEED else f"model_seed{seed}.pt"
    return os.path.join(cfg.CACHE_DIR, name)


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)


@torch.no_grad()
def evaluate_val(model, loader, device):
    """Skor validasi ringkas: rata-rata (akurasi OE, micro-F1 ML) + loss val.

    Loss val dihitung dengan rumus yang sama dengan loss latih (tanpa dropout).
    Tidak memakai bilangan acak, jadi tidak mengubah jalannya pelatihan.
    """
    model.eval()
    ce, bce = nn.CrossEntropyLoss(), nn.BCEWithLogitsLoss()
    vloss, nb = 0.0, 0
    oe_correct = oe_total = 0
    tp = fp = fn = 0
    for b in loader:
        logit_oe, logit_ml = model(b["q_idx"].to(device), b["q_len"],
                                   b["visual"].to(device))
        atype = b["atype"]
        oe_m = atype == 0
        ml_m = atype == 1
        bl = 0.0
        if oe_m.any():
            bl += ce(logit_oe[oe_m], b["t_oe"].to(device)[oe_m]).item()
        if ml_m.any():
            bl += bce(logit_ml[ml_m], b["t_ml"].to(device)[ml_m]).item()
        vloss += bl; nb += 1
        if oe_m.any():
            pred = logit_oe[oe_m].argmax(1).cpu()
            tgt = b["t_oe"][oe_m]
            oe_correct += (pred == tgt).sum().item(); oe_total += oe_m.sum().item()
        if ml_m.any():
            pred = (torch.sigmoid(logit_ml[ml_m]).cpu() > cfg.ML_THRESHOLD).float()
            tgt = b["t_ml"][ml_m]
            tp += (pred * tgt).sum().item()
            fp += (pred * (1 - tgt)).sum().item()
            fn += ((1 - pred) * tgt).sum().item()
    oe_acc = oe_correct / oe_total if oe_total else 0.0
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    ml_f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return oe_acc, ml_f1, (oe_acc + ml_f1) / 2, vloss / max(nb, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=cfg.SEED)
    ap.add_argument("--out-dir", default=None,
                    help="simpan checkpoint & log ke folder lain (mis. utk run ulang kurva)")
    args = ap.parse_args(); seed = args.seed
    CKPT = ckpt_path(seed)
    log_dir = cfg.CACHE_DIR
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        CKPT = os.path.join(args.out_dir, os.path.basename(CKPT)); log_dir = args.out_dir
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    v = load_vocab()
    n_words, n_oe, n_ml = len(v["word2idx"]), len(v["oe2idx"]), len(v["ml2idx"])

    tr = VQADataset("train"); va = VQADataset("val")
    print(f"train={len(tr)}  val={len(va)}  | n_words={n_words} n_oe={n_oe} n_ml={n_ml}")
    tr_dl = DataLoader(tr, batch_size=cfg.BATCH_SIZE, shuffle=True, collate_fn=collate)
    va_dl = DataLoader(va, batch_size=cfg.BATCH_SIZE, shuffle=False, collate_fn=collate)

    model = VQALSTM(n_words, n_oe, n_ml).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    ce = nn.CrossEntropyLoss()
    bce = nn.BCEWithLogitsLoss()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"seed={seed} | parameter terlatih={n_params:,}")
    history = []
    t0 = time.time()
    best, best_ep, wait = -1.0, -1, 0
    for ep in range(1, cfg.EPOCHS + 1):
        model.train()
        run = 0.0
        for b in tr_dl:
            opt.zero_grad()
            logit_oe, logit_ml = model(b["q_idx"].to(device), b["q_len"],
                                       b["visual"].to(device))
            atype = b["atype"].to(device)
            oe_m = atype == 0
            ml_m = atype == 1
            loss = torch.zeros((), device=device)
            if oe_m.any():
                loss = loss + ce(logit_oe[oe_m], b["t_oe"].to(device)[oe_m])
            if ml_m.any():
                loss = loss + bce(logit_ml[ml_m], b["t_ml"].to(device)[ml_m])
            loss.backward(); opt.step()
            run += loss.item()

        oe_acc, ml_f1, score, val_loss = evaluate_val(model, va_dl, device)
        history.append({"epoch": ep, "loss": round(run / len(tr_dl), 5),
                        "val_loss": round(val_loss, 5),
                        "val_oe_acc": round(oe_acc, 4), "val_ml_f1": round(ml_f1, 4)})
        flag = ""
        if score > best:
            best, best_ep, wait = score, ep, 0
            torch.save({"state": model.state_dict(),
                        "n_words": n_words, "n_oe": n_oe, "n_ml": n_ml}, CKPT)
            flag = "  <- best (saved)"
        else:
            wait += 1
        print(f"ep {ep:2d} | loss {run/len(tr_dl):.4f} | val OE_acc {oe_acc:.4f} "
              f"ML_F1 {ml_f1:.4f} | score {score:.4f}{flag}")
        if wait >= cfg.PATIENCE:
            print(f"early stopping (patience {cfg.PATIENCE}) — best epoch {best_ep} "
                  f"score {best:.4f}")
            break

    t_train = time.time() - t0
    print(f"\nModel terbaik disimpan -> {CKPT} (epoch {best_ep}, score {best:.4f}) "
          f"| waktu training {t_train:.1f} s")
    log = {"seed": seed, "device": device, "n_params": n_params, "best_epoch": best_ep,
           "best_val_score": round(best, 4), "epochs_run": len(history),
           "train_seconds": round(t_train, 1), "n_train": len(tr), "n_val": len(va),
           "history": history}
    with open(os.path.join(log_dir, f"trainlog_seed{seed}.json"), "w") as fh:
        json.dump(log, fh, indent=2)


if __name__ == "__main__":
    main()
