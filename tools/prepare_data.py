"""下载有官方 MD5 的 CIFAR-10 镜像包，再由 torchvision 验证和解包。"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
URL = "https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"


def main():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    archive = data / "cifar-10-python.tar.gz"
    if not archive.exists() or hashlib.md5(archive.read_bytes()).hexdigest() != MD5:
        temporary = data / "cifar-10-python.tar.gz.partial"
        print(f"下载 CIFAR-10：{URL}", flush=True)
        with urllib.request.urlopen(URL, timeout=120) as response, temporary.open("wb") as out:
            while block := response.read(1024 * 1024):
                out.write(block)
        if hashlib.md5(temporary.read_bytes()).hexdigest() != MD5:
            raise RuntimeError("下载包的 MD5 与原始数据集公布值不同，停止。")
        temporary.replace(archive)
    CIFAR10(root=str(data), train=True, download=True)
    manifest = {
        "name": "CIFAR-10", "original_source_url": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "download_url": URL,
        "mirror_provenance": "https://github.com/PaddlePaddle/Paddle/blob/develop/python/paddle/dataset/cifar.py",
        "archive_size_bytes": archive.stat().st_size, "archive_md5": MD5,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "verification": "MD5 matches the original CIFAR-10 Python archive; torchvision verifies extracted files.",
        "official_train_images": 50000, "official_test_images": 10000,
        "classes": 10, "image_shape": [32, 32, 3],
    }
    (data / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
