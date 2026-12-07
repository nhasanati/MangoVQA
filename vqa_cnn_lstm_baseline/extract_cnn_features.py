"""
Ekstraksi fitur CNN beku (sekali saja) -> cache/<varian>/feat_{split}.npz

Untuk setiap split:
  * gambar penuh : diubah ukuran langsung ke 224x224 (seluruh gambar tetap terlihat,
                   tanpa center-crop agar mangga di tepi tidak terpotong)
  * potongan     : satu per mangga yang dianotasi (kotak gold dari file QA), 224x224
  * fitur        : keluaran global average pooling ResNet (fc7 untuk VGG), dinormalisasi L2
                   (seperti "norm I" pada Antol dkk., 2015)

Jalankan:  python extract_cnn_features.py --variant resnet50_frozen
"""
import argparse
import json
import os
import time
from collections import OrderedDict

import numpy as np
import torch
import torchvision
from PIL import Image

import cnn_cfg as C
from cnn_cfg import B


def build_backbone(arch):
    if arch == "resnet50":
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
    elif arch == "resnet18":
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
    elif arch == "vgg16":
        m = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1)
        m.classifier = torch.nn.Sequential(*list(m.classifier.children())[:-1])   # fc7 (4096)
    else:
        raise ValueError(arch)
    return m.eval()


def to_tensor(pil):
    x = torch.from_numpy(np.asarray(pil.resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR),
                                    dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(C.MEAN).view(3, 1, 1); std = torch.tensor(C.STD).view(3, 1, 1)
    return (x - mean) / std


def crop(pil, bbox):
    W, H = pil.size
    xc, yc, w, h = bbox
    x0, y0 = max(0, int((xc - w / 2) * W)), max(0, int((yc - h / 2) * H))
    x1, y1 = min(W, int(round((xc + w / 2) * W))), min(H, int(round((yc + h / 2) * H)))
    return pil.crop((x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)))


@torch.no_grad()
def run_split(model, split, out_dir, bs=16):
    gold = json.load(open(B.gold_path(split), encoding="utf-8"))
    images = OrderedDict()                       # nama gambar -> {obj_id: bbox}
    for q in gold:
        objs = images.setdefault(q["image"], OrderedDict())
        if q["level"] == "local" and q["object_id"] not in objs:
            objs[q["object_id"]] = q["bbox"]
    img_dir = os.path.join(B.IMAGES_DIR, split)
    items = []                                   # (kunci, tensor)
    for name, objs in images.items():
        pil = Image.open(os.path.join(img_dir, name)).convert("RGB")
        items.append((("img", name, ""), to_tensor(pil)))
        for oid, bb in objs.items():
            items.append((("crop", name, oid), to_tensor(crop(pil, bb))))
    feats = []
    t0 = time.time()
    for i in range(0, len(items), bs):
        x = torch.stack([t for _, t in items[i:i + bs]])
        f = model(x)
        feats.append(torch.nn.functional.normalize(f, dim=1).numpy().astype(np.float32))
    feats = np.concatenate(feats)
    keys = np.array(["|".join(k) for k, _ in items])
    n_img = sum(1 for (k, _) in items if k[0] == "img")
    np.savez_compressed(os.path.join(out_dir, f"feat_{split}.npz"), keys=keys, feats=feats)
    print(f"[{split}] gambar penuh {n_img} + potongan {len(items) - n_img} = {len(items)} "
          f"-> dim {feats.shape[1]} | {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="resnet50_frozen", choices=list(C.VARIANTS))
    a = ap.parse_args()
    v = C.VARIANTS[a.variant]
    torch.set_num_threads(os.cpu_count() or 4)
    model = build_backbone(v["arch"])
    out = C.cache_dir(a.variant)
    for split in ("train", "val", "test"):
        run_split(model, split, out)


if __name__ == "__main__":
    main()
