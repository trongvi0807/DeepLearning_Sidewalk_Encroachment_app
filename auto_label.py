"""
Auto-labeling pipeline sử dụng YOLO trained model.
Tự động gán nhãn segmentation cho ảnh chưa được label,
xuất ra file .txt (YOLO format) và tùy chọn LabelMe JSON.
Có hỗ trợ lọc kết quả, thống kê, và xử lý hậu kỳ.
"""

import os
import sys
import json
import shutil
import logging
from pathlib import Path
from datetime import datetime
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO

# Đường dẫn gốc
BASE_DIR = Path(__file__).resolve().parent

# Model đã train
MODEL_PATH = BASE_DIR / 'runs' / 'segment' / 'yolo26_sidewalk_optimized' / 'weights' / 'best.pt'

# Thư mục ảnh chưa gán nhãn
UNLABELED_DIR = BASE_DIR / 'unlabeled_data'

# Thư mục xuất kết quả
OUTPUT_DIR = BASE_DIR / 'output_data_Vi'

# Danh sách class (PHẢI khớp với data.yaml)
CLASS_NAMES = ['road', 'sidewalk', 'parking_zone', 'motorbike', 'person', 'bicycle', 'object', 'car']

# Các định dạng ảnh được hỗ trợ
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.tif'}

# ─── Tham số Inference ────────────────────────────────────────────
CONF_THRESHOLD = 0.2        # Ngưỡng confidence (0.25 cân bằng precision/recall tốt hơn 0.15)
IOU_THRESHOLD = 0.45        # NMS IoU threshold - loại bỏ box trùng lặp
IMGSZ = 640                 # Kích thước ảnh inference
MAX_DET = 300               # Số detection tối đa mỗi ảnh
BATCH_SIZE = 8              # Batch size cho inference (tăng tốc trên GPU)

# ─── Lọc kết quả ──────────────────────────────────────────────────
MIN_AREA_RATIO = 0.0005     # Bỏ mask quá nhỏ (< 0.05% diện tích ảnh)
MAX_AREA_RATIO = 0.95       # Bỏ mask quá lớn (> 95% diện tích ảnh)
MIN_POLYGON_POINTS = 6      # Polygon tối thiểu 6 điểm (3 cặp xy) để có hình dạng hợp lệ
POLYGON_EPSILON = 0.001     # Epsilon cho approxPolyDP (đơn giản hóa polygon, giảm noise)

# ─── Xuất kết quả ─────────────────────────────────────────────────
EXPORT_YOLO_TXT = True      # Xuất file .txt format YOLO segmentation
EXPORT_LABELME_JSON = True  # Xuất file .json format LabelMe (để review/chỉnh sửa)
COPY_IMAGES = True          # Copy ảnh gốc vào thư mục output
SAVE_VISUALIZED = True      # Lưu ảnh đã vẽ mask để kiểm tra nhanh


# ═══════════════════════════════════════════════════════════════════
#  LOGGING
# ═══════════════════════════════════════════════════════════════════

def setup_logging(output_dir: Path) -> logging.Logger:
    """Thiết lập logging ra cả console và file."""
    logger = logging.getLogger('auto_label')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(console)

    # File handler
    log_file = output_dir / f'auto_label_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(file_handler)

    return logger


# ═══════════════════════════════════════════════════════════════════
#  TIỆN ÍCH
# ═══════════════════════════════════════════════════════════════════

def get_image_files(directory: Path) -> list[Path]:
    """Lấy danh sách tất cả file ảnh trong thư mục (không đệ quy)."""
    files = []
    for f in sorted(directory.iterdir()):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
            files.append(f)
    return files


def mask_to_polygon(mask: np.ndarray, epsilon_ratio: float = POLYGON_EPSILON) -> list[list[float]] | None:
    """
    Chuyển binary mask thành polygon (normalized coordinates).
    Trả về polygon lớn nhất nếu có nhiều contour.
    Sử dụng approxPolyDP để đơn giản hóa polygon, giảm noise.
    """
    h, w = mask.shape[:2]

    # Tìm contours
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    # Lấy contour lớn nhất
    largest = max(contours, key=cv2.contourArea)

    # Đơn giản hóa polygon
    perimeter = cv2.arcLength(largest, True)
    epsilon = epsilon_ratio * perimeter
    approx = cv2.approxPolyDP(largest, epsilon, True)

    # Kiểm tra số điểm tối thiểu
    if len(approx) < MIN_POLYGON_POINTS:
        return None

    # Normalize về [0, 1]
    points = []
    for pt in approx:
        px, py = pt[0]
        points.extend([round(px / w, 6), round(py / h, 6)])

    return points


def filter_detection(mask: np.ndarray, conf: float) -> bool:
    """
    Kiểm tra xem detection có hợp lệ không.
    Lọc theo diện tích mask và confidence.
    """
    h, w = mask.shape[:2]
    total_area = h * w
    mask_area = np.sum(mask > 0)
    area_ratio = mask_area / total_area

    if area_ratio < MIN_AREA_RATIO:
        return False  # Mask quá nhỏ (nhiễu)
    if area_ratio > MAX_AREA_RATIO:
        return False  # Mask quá lớn (sai)

    return True


def create_labelme_json(
    image_name: str,
    img_h: int,
    img_w: int,
    shapes: list[dict]
) -> dict:
    """Tạo LabelMe JSON annotation."""
    return {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": img_h,
        "imageWidth": img_w
    }


# ═══════════════════════════════════════════════════════════════════
#  XỬ LÝ CHÍNH
# ═══════════════════════════════════════════════════════════════════

def process_results(results, image_files: list[Path], output_dir: Path, logger: logging.Logger) -> dict:
    """
    Xử lý kết quả từ model.predict() và xuất labels.
    Trả về thống kê chi tiết.
    """
    # Thư mục output
    labels_dir = output_dir / 'labels'
    images_dir = output_dir / 'images'
    json_dir = output_dir / 'labelme_json'
    viz_dir = output_dir / 'visualized'

    labels_dir.mkdir(parents=True, exist_ok=True)
    if COPY_IMAGES:
        images_dir.mkdir(parents=True, exist_ok=True)
    if EXPORT_LABELME_JSON:
        json_dir.mkdir(parents=True, exist_ok=True)
    if SAVE_VISUALIZED:
        viz_dir.mkdir(parents=True, exist_ok=True)

    # Thống kê
    stats = {
        'total_images': len(image_files),
        'images_with_detections': 0,
        'images_without_detections': 0,
        'total_detections': 0,
        'filtered_small': 0,
        'filtered_large': 0,
        'filtered_few_points': 0,
        'class_counts': Counter(),
        'conf_sum': 0.0,
        'failed_images': [],
    }

    for result in results:
        try:
            # Lấy thông tin ảnh
            img_path = Path(result.path)
            img_name = img_path.name
            stem = img_path.stem
            img = result.orig_img
            img_h, img_w = img.shape[:2]

            txt_lines = []
            json_shapes = []
            det_count = 0

            # Xử lý masks nếu có
            if result.masks is not None and len(result.masks) > 0:
                masks = result.masks.data.cpu().numpy()
                boxes = result.boxes
                classes = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()

                for i, (mask, cls_id, conf) in enumerate(zip(masks, classes, confs)):
                    # Resize mask về kích thước ảnh gốc
                    if mask.shape[:2] != (img_h, img_w):
                        mask = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
                        mask = (mask > 0.5).astype(np.uint8)

                    # Lọc theo diện tích
                    total_area = img_h * img_w
                    mask_area = np.sum(mask > 0)
                    area_ratio = mask_area / total_area

                    if area_ratio < MIN_AREA_RATIO:
                        stats['filtered_small'] += 1
                        continue
                    if area_ratio > MAX_AREA_RATIO:
                        stats['filtered_large'] += 1
                        continue

                    # Chuyển mask thành polygon
                    polygon = mask_to_polygon(mask)
                    if polygon is None:
                        stats['filtered_few_points'] += 1
                        continue

                    # ─── Xuất YOLO TXT ───
                    if EXPORT_YOLO_TXT:
                        line = f"{cls_id} " + " ".join(f"{v:.6f}" for v in polygon)
                        txt_lines.append(line)

                    # ─── Chuẩn bị LabelMe JSON ───
                    if EXPORT_LABELME_JSON:
                        # Chuyển normalized coords về pixel coords cho LabelMe
                        pixel_points = []
                        for j in range(0, len(polygon), 2):
                            px = polygon[j] * img_w
                            py = polygon[j + 1] * img_h
                            pixel_points.append([round(px, 2), round(py, 2)])

                        class_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
                        json_shapes.append({
                            "label": class_name,
                            "points": pixel_points,
                            "group_id": None,
                            "description": f"auto_conf={conf:.3f}",
                            "shape_type": "polygon",
                            "flags": {"auto_labeled": True}
                        })

                    det_count += 1
                    stats['class_counts'][CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"] += 1
                    stats['conf_sum'] += float(conf)

            # ─── Ghi file ───
            if det_count > 0:
                stats['images_with_detections'] += 1
                stats['total_detections'] += det_count

                # YOLO TXT
                if EXPORT_YOLO_TXT and txt_lines:
                    txt_path = labels_dir / f"{stem}.txt"
                    with open(txt_path, 'w') as f:
                        f.write('\n'.join(txt_lines) + '\n')

                # LabelMe JSON
                if EXPORT_LABELME_JSON and json_shapes:
                    labelme_data = create_labelme_json(img_name, img_h, img_w, json_shapes)
                    json_path = json_dir / f"{stem}.json"
                    with open(json_path, 'w', encoding='utf-8') as f:
                        json.dump(labelme_data, f, indent=2, ensure_ascii=False)

                # Copy ảnh gốc
                if COPY_IMAGES:
                    dst = images_dir / img_name
                    if not dst.exists():
                        shutil.copy2(img_path, dst)

                # Lưu ảnh visualized
                if SAVE_VISUALIZED:
                    viz_img = result.plot(conf=True, line_width=2, font_size=12)
                    viz_path = viz_dir / img_name
                    cv2.imwrite(str(viz_path), viz_img)

                logger.info(f"  ✅ {img_name}: {det_count} detections")
            else:
                stats['images_without_detections'] += 1
                logger.debug(f"  ⚪ {img_name}: không có detection")

        except Exception as e:
            stats['failed_images'].append((img_name, str(e)))
            logger.error(f"  ❌ {img_name}: LỖI - {e}")

    return stats


def print_statistics(stats: dict, logger: logging.Logger):
    """In báo cáo thống kê chi tiết."""
    logger.info("\n" + "═" * 60)
    logger.info("  📊 BÁO CÁO THỐNG KÊ AUTO-LABELING")
    logger.info("═" * 60)

    logger.info(f"  Tổng ảnh xử lý         : {stats['total_images']}")
    logger.info(f"  Ảnh có detection        : {stats['images_with_detections']}")
    logger.info(f"  Ảnh không detection     : {stats['images_without_detections']}")
    logger.info(f"  Ảnh lỗi                 : {len(stats['failed_images'])}")
    logger.info(f"  Tổng detections         : {stats['total_detections']}")

    if stats['total_detections'] > 0:
        avg_conf = stats['conf_sum'] / stats['total_detections']
        logger.info(f"  Confidence trung bình   : {avg_conf:.3f}")

    # Thống kê lọc
    total_filtered = stats['filtered_small'] + stats['filtered_large'] + stats['filtered_few_points']
    if total_filtered > 0:
        logger.info(f"\n  ── Đã lọc bỏ ({total_filtered} detections) ──")
        if stats['filtered_small'] > 0:
            logger.info(f"    Mask quá nhỏ          : {stats['filtered_small']}")
        if stats['filtered_large'] > 0:
            logger.info(f"    Mask quá lớn          : {stats['filtered_large']}")
        if stats['filtered_few_points'] > 0:
            logger.info(f"    Polygon ít điểm       : {stats['filtered_few_points']}")

    # Thống kê theo class
    if stats['class_counts']:
        logger.info(f"\n  ── Phân bổ theo class ──")
        for cls_name, count in stats['class_counts'].most_common():
            pct = count / stats['total_detections'] * 100
            bar = "█" * int(pct / 2)
            logger.info(f"    {cls_name:15s}: {count:5d}  ({pct:5.1f}%) {bar}")

    # Ảnh lỗi
    if stats['failed_images']:
        logger.info(f"\n  ── Ảnh bị lỗi ──")
        for name, err in stats['failed_images']:
            logger.info(f"    ❌ {name}: {err}")

    logger.info("═" * 60)


# ═══════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════

def run_auto_label():
    """Pipeline tự động gán nhãn hoàn chỉnh."""

    print("\n" + "═" * 60)
    print("  🤖 AUTO-LABELING PIPELINE")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("═" * 60)

    # ── 1. Kiểm tra đầu vào ──────────────────────────────────────
    if not MODEL_PATH.exists():
        print(f"\n❌ Không tìm thấy model: {MODEL_PATH}")
        print("   Hãy train model trước bằng train.py!")
        sys.exit(1)

    if not UNLABELED_DIR.exists():
        print(f"\n❌ Không tìm thấy thư mục ảnh: {UNLABELED_DIR}")
        sys.exit(1)

    image_files = get_image_files(UNLABELED_DIR)
    if not image_files:
        print(f"\n❌ Không tìm thấy ảnh trong: {UNLABELED_DIR}")
        print(f"   Định dạng hỗ trợ: {', '.join(IMAGE_EXTENSIONS)}")
        sys.exit(1)

    # ── 2. Tạo thư mục output ────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(OUTPUT_DIR)

    logger.info(f"\n  📂 Model         : {MODEL_PATH}")
    logger.info(f"  📂 Ảnh input     : {UNLABELED_DIR}")
    logger.info(f"  📂 Output        : {OUTPUT_DIR}")
    logger.info(f"  📷 Số ảnh        : {len(image_files)}")
    logger.info(f"  🎯 Confidence    : {CONF_THRESHOLD}")
    logger.info(f"  📐 Image size    : {IMGSZ}")
    logger.info(f"  📦 Batch size    : {BATCH_SIZE}")

    # Hiển thị output formats
    formats = []
    if EXPORT_YOLO_TXT:
        formats.append("YOLO TXT")
    if EXPORT_LABELME_JSON:
        formats.append("LabelMe JSON")
    if SAVE_VISUALIZED:
        formats.append("Visualized")
    logger.info(f"  📄 Output format : {', '.join(formats)}")

    # ── 3. Load model ────────────────────────────────────────────
    logger.info("\n⏳ Đang tải model...")
    model = YOLO(str(MODEL_PATH))

    # Verify model info
    if hasattr(model, 'names'):
        logger.info(f"  Model classes    : {model.names}")

    # ── 4. Chạy inference ────────────────────────────────────────
    logger.info(f"\n🚀 Bắt đầu inference trên {len(image_files)} ảnh...\n")

    results = model.predict(
        source=str(UNLABELED_DIR),
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=IMGSZ,
        max_det=MAX_DET,
        batch=BATCH_SIZE,
        save=False,             # Không lưu ảnh mặc định của YOLO (ta tự xử lý)
        save_txt=False,         # Không dùng save_txt mặc định (ta tự xuất với lọc)
        save_conf=False,
        stream=True,            # Stream mode: tiết kiệm RAM, xử lý từng batch
        verbose=False,          # Tắt log mỗi ảnh từ YOLO (ta tự log)
        retina_masks=True,      # Mask resolution cao hơn → polygon chính xác hơn
    )

    # ── 5. Xử lý kết quả + xuất labels ──────────────────────────
    stats = process_results(results, image_files, OUTPUT_DIR, logger)

    # ── 6. Thống kê ──────────────────────────────────────────────
    print_statistics(stats, logger)

    # ── 7. Tóm tắt output ───────────────────────────────────────
    logger.info("\n📁 Cấu trúc output:")
    if EXPORT_YOLO_TXT:
        labels_dir = OUTPUT_DIR / 'labels'
        n_txt = len(list(labels_dir.glob('*.txt'))) if labels_dir.exists() else 0
        logger.info(f"  └── labels/          : {n_txt} file .txt (YOLO format)")
    if EXPORT_LABELME_JSON:
        json_dir = OUTPUT_DIR / 'labelme_json'
        n_json = len(list(json_dir.glob('*.json'))) if json_dir.exists() else 0
        logger.info(f"  └── labelme_json/    : {n_json} file .json (LabelMe)")
    if COPY_IMAGES:
        images_dir = OUTPUT_DIR / 'images'
        n_img = len(list(images_dir.iterdir())) if images_dir.exists() else 0
        logger.info(f"  └── images/          : {n_img} ảnh gốc")
    if SAVE_VISUALIZED:
        viz_dir = OUTPUT_DIR / 'visualized'
        n_viz = len(list(viz_dir.iterdir())) if viz_dir.exists() else 0
        logger.info(f"  └── visualized/      : {n_viz} ảnh đã vẽ mask")

    logger.info(f"\n✅ Hoàn tất! Kiểm tra kết quả tại: {OUTPUT_DIR}")

    # Gợi ý bước tiếp theo
    logger.info("\n💡 Bước tiếp theo:")
    logger.info("   1. Kiểm tra thư mục 'visualized/' để xem kết quả nhanh")
    logger.info("   2. Mở file .json trong LabelMe để chỉnh sửa nếu cần")
    logger.info("   3. Copy labels/ + images/ vào dataset/train/ để train tiếp")


if __name__ == '__main__':
    try:
        run_auto_label()
    except KeyboardInterrupt:
        print("\n\n⛔ Đã dừng bởi người dùng.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ LỖI KHÔNG XÁC ĐỊNH: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)