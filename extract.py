"""Extract frozen UNI embeddings from WSI coordinates."""

import argparse
from pathlib import Path

import h5py
import openslide
import timm
import torch
from torchvision import transforms

from hasd.data import cohort


def load_uni(weights, device):
    model = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0,
                              init_values=1e-5, dynamic_img_size=True)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False).to(device)


def patches(folder, row):
    with h5py.File(folder / row.coords_path) as f:
        coords = f["coords"][()]
        level = int(f["coords"].attrs.get("patch_level", 0))
        size = int(f["coords"].attrs.get("patch_size", 224))
    with openslide.OpenSlide(str(folder / row.wsi_path)) as slide:
        for x, y in coords:
            yield slide.read_region((int(x), int(y)), level, (size, size)).convert("RGB")


@torch.inference_mode()
def encode(images, model, batch_size, device):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    batch, features = [], []
    for patch in images:
        batch.append(transform(patch))
        if len(batch) == batch_size:
            features.append(model(torch.stack(batch).to(device)).cpu())
            batch.clear()
    if batch:
        features.append(model(torch.stack(batch).to(device)).cpu())
    if not features:
        raise ValueError("Slide has no patch coordinates")
    return torch.cat(features).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--task", choices=["her2", "ucec"], required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Local UNI v1 pytorch_model.bin")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    folder = args.data / args.domain
    table = cohort(args.data, args.domain, args.task)
    output = folder / "features"
    output.mkdir(parents=True, exist_ok=True)
    model = load_uni(args.weights, args.device)
    for row in table.itertuples():
        features = encode(patches(folder, row), model, args.batch_size, args.device)
        with h5py.File(output / f"{row.slide_id}.h5", "w") as f:
            f.create_dataset("feats", data=features)
        print(row.slide_id, features.shape, flush=True)


if __name__ == "__main__":
    main()
