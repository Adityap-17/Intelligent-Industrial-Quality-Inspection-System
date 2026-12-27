"""Run: python -m scripts.check_env"""
import sys


def main() -> None:
    print("Python:", sys.version.split()[0])
    import torch
    import torchvision
    from torchvision.models import efficientnet_b0

    print("PyTorch:", torch.__version__, "| torchvision:", torchvision.__version__)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB)")
    else:
        print("WARNING: CUDA not available, running on CPU")

    # One real training step: EfficientNet-B0, 224 px, batch 8, mixed precision
    model = efficientnet_b0(weights=None, num_classes=2).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    images = torch.randn(8, 3, 224, 224, device=device)
    labels = torch.randint(0, 2, (8,), device=device)
    with torch.amp.autocast(device, enabled=device == "cuda"):
        loss = torch.nn.functional.cross_entropy(model(images), labels)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    if device == "cuda":
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    print("Training step: OK")


if __name__ == "__main__":
    main()
