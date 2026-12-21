"""核对解释器、GPU 和反向传播能力，不训练正式模型。"""
import json
import platform
import sys
from pathlib import Path

import torch
import torchvision


def main():
    root = Path(__file__).resolve().parents[1]
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if not info["cuda_available"]:
        raise SystemExit("本项目要求在本地 CUDA GPU 训练，当前 CUDA 不可用。")
    info["gpu"] = torch.cuda.get_device_name(0)
    info["device_capability"] = torch.cuda.get_device_capability(0)
    info["compiled_architectures"] = torch.cuda.get_arch_list()
    layer = torch.nn.Conv2d(3, 8, 3, padding=1).cuda()
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
    before = layer.weight.detach().clone()
    loss = layer(torch.randn(4, 3, 32, 32, device="cuda")).square().mean()
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    info["cuda_forward_backward_update_passed"] = bool((before != layer.weight).any().item())
    if not info["cuda_forward_backward_update_passed"]:
        raise SystemExit("反向传播后参数未变化。")
    out = root / "outputs" / "environment_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
