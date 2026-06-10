import sys
from pathlib import Path

import torch
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
DATA_YAML = BASE_DIR / "data_scene_split_v2.yaml"
MODEL_WEIGHTS = BASE_DIR / "yolo26n-seg.pt"
RUN_NAME = "yolo26_scene_split_v2_balanced"


def check_environment():
    """Print training environment and return CUDA/VRAM info."""
    print("=" * 60)
    print("  TRAINING ENVIRONMENT")
    print("=" * 60)
    print(f"  Python      : {sys.version.split()[0]}")
    print(f"  PyTorch     : {torch.__version__}")

    cuda_available = torch.cuda.is_available()
    print(f"  CUDA        : {'Available' if cuda_available else 'NOT available'}")

    vram_gb = 0.0
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
        print(f"  GPU         : {gpu_name}")
        print(f"  VRAM        : {vram_gb} GB")
    else:
        print("  WARNING: Training will run on CPU and will be very slow.")

    import ultralytics

    print(f"  Ultralytics : {ultralytics.__version__}")
    print("=" * 60)
    return cuda_available, vram_gb


def pick_training_size(cuda_available, vram_gb):
    """Choose a practical image size and batch for segmentation training."""
    if not cuda_available:
        return 640, 2, 4

    if vram_gb >= 8:
        return 896, 4, 2
    if vram_gb >= 6:
        return 768, 4, 2
    if vram_gb >= 4:
        return 768, 2, 4
    return 640, 2, 4


def train_model():
    cuda_available, vram_gb = check_environment()
    imgsz, batch_size, mask_ratio = pick_training_size(cuda_available, vram_gb)

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")
    if not MODEL_WEIGHTS.exists():
        raise FileNotFoundError(f"Model weights not found: {MODEL_WEIGHTS}")

    print(f"\nData config : {DATA_YAML}")
    print(f"Model       : {MODEL_WEIGHTS}")
    print(f"Image size  : {imgsz}")
    print(f"Batch size  : {batch_size}")
    print(f"Mask ratio  : {mask_ratio}\n")

    model = YOLO(str(MODEL_WEIGHTS))

    results = model.train(
        data=str(DATA_YAML),
        imgsz=imgsz,
        batch=batch_size,
        workers=2,
        cache=False,
        epochs=220,
        patience=45,
        optimizer="AdamW",
        lr0=0.0008,
        lrf=0.01,
        warmup_epochs=4.0,
        cos_lr=True,
        weight_decay=0.0005,
        freeze=0,
        dropout=0.05,
        augment=True,
        mosaic=0.5,
        mixup=0.05,
        copy_paste=0.1,
        close_mosaic=30,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        degrees=3.0,
        translate=0.08,
        scale=0.35,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.0,
        erasing=0.1,
        overlap_mask=True,
        mask_ratio=mask_ratio,
        amp=True,
        seed=42,
        deterministic=True,
        val=True,
        plots=True,
        save_period=25,
        project=str(BASE_DIR / "runs" / "segment"),
        name=RUN_NAME,
        exist_ok=False,
    )

    print("\n" + "=" * 60)
    print("  TRAINING FINISHED")
    print("=" * 60)

    if results and hasattr(results, "results_dict"):
        metrics = results.results_dict
        print(f"  mAP50(B)      : {metrics.get('metrics/mAP50(B)', 'N/A')}")
        print(f"  mAP50-95(B)   : {metrics.get('metrics/mAP50-95(B)', 'N/A')}")
        print(f"  mAP50(M)      : {metrics.get('metrics/mAP50(M)', 'N/A')}")
        print(f"  mAP50-95(M)   : {metrics.get('metrics/mAP50-95(M)', 'N/A')}")

    best_model_path = Path(results.save_dir) / "weights" / "best.pt" if results else None
    if best_model_path and best_model_path.exists():
        print(f"\n  Best model  : {best_model_path}")
        print(f"  Results dir : {results.save_dir}")
    print("=" * 60)

    return results


if __name__ == "__main__":
    try:
        train_model()
    except torch.cuda.OutOfMemoryError:
        print("\nERROR: GPU ran out of memory.")
        print("Try reducing imgsz to 640 or batch_size to 1 in train.py.")
        sys.exit(1)
    except FileNotFoundError as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)
    except Exception as exc:
        print(f"\nUNEXPECTED ERROR: {exc}")
        raise
