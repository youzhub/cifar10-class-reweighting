"""从安全 checkpoint 加载权重，对单张图片给出前 k 类概率。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .common import PROJECT_ROOT, choose_device, project_path, write_json
from .data import BatchPreprocessor
from .model import build_model


@torch.inference_mode()
def predict(checkpoint_path: str | Path, image_path: str | Path,
            device_request: str = "auto", top_k: int = 3) -> dict:
    checkpoint = torch.load(project_path(checkpoint_path), map_location="cpu", weights_only=True)
    if not 1 <= top_k <= len(checkpoint["class_names"]):
        raise ValueError("top-k 必须位于类别数量范围内。")
    device = choose_device(device_request)
    model = build_model(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    # 外部输入只读；模型、数据缓存与可选预测文件仍保存在本项目。
    input_path = Path(image_path).expanduser().resolve()
    with Image.open(input_path) as image:
        pixels = np.array(image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR))
    images = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(device)
    images = BatchPreprocessor(checkpoint["config"], device)(images, training=False)
    probabilities = model(images).float().softmax(dim=1)[0]
    values, indices = probabilities.topk(top_k)
    return {"image": input_path.name, "checkpoint": str(project_path(checkpoint_path).relative_to(PROJECT_ROOT)),
            "method": checkpoint["method"],
            "seed": checkpoint["seed"], "checkpoint_epoch": checkpoint["epoch"],
            "input_resize": [32, 32],
            "top_predictions": [{"class_index": int(i),
                                 "class_name": checkpoint["class_names"][int(i)],
                                 "probability": float(p)} for p, i in zip(values.cpu(), indices.cpu())]}


def main() -> None:
    parser = argparse.ArgumentParser(description="SmallCNN 单图推理；输入会缩放为 32×32。")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", default=None, help="项目内可选 JSON 预测输出")
    args = parser.parse_args()
    result = predict(args.checkpoint, args.image, args.device, args.top_k)
    if args.output:
        output = project_path(args.output)
        if output.exists():
            raise FileExistsError(f"预测输出已存在，不覆盖：{output}")
        write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
