"""Paired full-query latency and class precision at 10 on the portfolio Fashion-MNIST split."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch, timm
from torchvision.transforms.functional import resize
from torchvision.transforms import InterpolationMode
from threadpoolctl import threadpool_limits
from benchmark import datasets, encoder, encode

repo = Path(__file__).resolve().parent


@torch.inference_mode()
def run(weights, out):
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("This latency benchmark requires CUDA-enabled PyTorch.")
    torch.set_num_threads(4)
    train, test = datasets()
    rng = np.random.default_rng(731)
    gallery = rng.permutation(len(train))[:12000]
    qs = rng.permutation(len(test))[:300]
    labels = train.targets.numpy()[gallery]
    truth = test.targets.numpy()[qs]
    mob = encoder("cuda")
    dino = (
        timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            pretrained_cfg_overlay={"file": str(weights)} if weights else None,
            img_size=224,
            num_classes=0,
        )
        .cuda()
        .eval()
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]

    def features(images):
        x = images.cuda()[:, None].float() / 255.0
        x = resize(
            x, [224, 224], interpolation=InterpolationMode.BICUBIC, antialias=True
        ).clamp(0, 1)
        return torch.nn.functional.normalize(dino((x - mean) / std)).cpu().numpy()

    bank = np.concatenate([features(b) for b in train.data[gallery].split(48)])
    cache = repo / "cache/features.npz"
    if cache.exists():
        with np.load(cache) as arrays:
            mobile = arrays["vectors"]
    else:
        mobile = np.concatenate(
            [encode(mob, b, "cuda") for b in train.data[gallery].split(96)]
        )
    assert mobile.shape == (12000, 576)

    def search(i, use_dino):
        image = test.data[qs[i] : qs[i] + 1]
        q = encode(mob, image, "cuda")[0]
        scores = mobile @ q
        ids = np.argpartition(scores, -50)[-50:]
        local = bank[ids] @ features(image)[0] if use_dino else scores[ids]
        return ids[np.argsort(local)[-10:][::-1]], ids

    with threadpool_limits(limits=1, user_api="blas"):
        for j in range(10):
            for method in (False, True):
                search(j, method)
        hits = np.zeros((2, 300), int)
        ms = np.zeros((2, 3, 300))
        for rep in range(3):
            for i in rng.permutation(300):
                pair = []
                for m in ((0, 1) if (rep + i) % 2 == 0 else (1, 0)):
                    start = perf_counter_ns()
                    ranked, candidates = search(i, m)
                    ms[m, rep, i] = (perf_counter_ns() - start) / 1e6
                    pair.append(candidates)
                    h = (labels[ranked] == truth[i]).sum()
                    if rep:
                        assert hits[m, i] == h
                    hits[m, i] = h
                assert np.array_equal(*pair)
    result = dict(
        gallery=12000,
        queries=300,
        candidates=50,
        repeats=3,
        gpu=torch.cuda.get_device_name(),
        hits=hits.sum(axis=1).tolist(),
        precision=(hits.mean(1) / 10).tolist(),
        p95_ms=np.percentile(ms, 95, axis=(1, 2)).tolist(),
        per_round_p95=np.percentile(ms, 95, axis=2).tolist(),
        better=int(sum(hits[1] > hits[0])),
        worse=int(sum(hits[1] < hits[0])),
    )
    np.savez_compressed(
        out / "measurements.npz", test_indices=qs, hits=hits, milliseconds=ms
    )
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        help="Local timm DINOv2-S safetensors file (default: download pretrained weights)",
    )
    parser.add_argument("--output", type=Path, default=repo / "cache" / "dino-results")
    args = parser.parse_args()
    run(args.weights, args.output)
