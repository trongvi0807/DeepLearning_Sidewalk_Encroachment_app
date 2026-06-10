import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# Sử dụng shapely để tính toán giao thoa đa giác chính xác
try:
    from shapely.geometry import Polygon as ShapelyPolygon
    from shapely.ops import unary_union
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False


class SidewalkEncroachmentDetector:
    INFERENCE_IMGSZ = 768
    MIN_CONTOUR_AREA_RATIO = 0.00005

    def __init__(self, model_path: str):
        """Khởi tạo detector và load YOLO model segmentation."""
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy model weights tại: {self.model_path}")
        
        self.model = YOLO(str(self.model_path))
        # Danh sách class mặc định từ data.yaml
        self.class_names = ['road', 'sidewalk', 'parking_zone', 'motorbike', 'person', 'bicycle', 'object', 'car']
        # Ánh xạ màu sắc cho từng class (BGR format)
        self.class_colors = {
            0: (255, 0, 0),      # road - Xanh dương
            1: (0, 255, 0),      # sidewalk - Xanh lá
            2: (255, 255, 0),    # parking_zone - Cyan
            3: (0, 165, 255),    # motorbike - Cam
            4: (255, 0, 255),    # person - Hồng/Tím
            5: (0, 255, 255),    # bicycle - Vàng
            6: (128, 128, 128),  # object - Xám
            7: (0, 0, 255)       # car - Đỏ
        }

    def _resize_mask_to_image(self, mask: np.ndarray, width: int, height: int) -> np.ndarray:
        if mask.shape[:2] != (height, width):
            return cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
        return mask

    def _clean_binary_mask(self, mask: np.ndarray) -> np.ndarray:
        binary_mask = (mask > 0.5).astype(np.uint8) * 255
        kernel = np.ones((5, 5), np.uint8)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        return binary_mask

    def detect_encroachment(
        self, 
        image_np: np.ndarray, 
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        encroachment_threshold: float = 0.20,
        violating_classes: list[int] = [3, 6, 7] # Mặc định xe máy, vật cản, ô tô
    ) -> tuple[np.ndarray, dict]:
        """
        Phát hiện lấn chiếm vỉa hè từ ảnh đầu vào.
        Trả về:
            - np.ndarray: Ảnh đã được vẽ mask và khoanh vùng vi phạm (neon red).
            - dict: Kết quả thống kê chi tiết các vi phạm.
        """
        h, w = image_np.shape[:2]
        
        # Chạy YOLO predict
        results = self.model.predict(
            source=image_np,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=self.INFERENCE_IMGSZ,
            retina_masks=True,
            save=False,
            verbose=False
        )[0]
        
        # Thống kê kết quả
        stats = {
            "total_objects": 0,
            "violations_count": 0,
            "violations_list": [],
            "class_counts": {name: 0 for name in self.class_names}
        }
        
        # Nếu không phát hiện được bất kỳ mask nào, trả về ảnh gốc
        if results.masks is None or len(results.masks) == 0:
            return image_np.copy(), stats
            
        masks = results.masks.data.cpu().numpy()
        boxes = results.boxes
        classes = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        min_contour_area = h * w * self.MIN_CONTOUR_AREA_RATIO
        
        # Bước 1: Thu thập và gộp tất cả vùng 'sidewalk' (class 1)
        sidewalk_polygons = []
        for i, (mask, cls_id) in enumerate(zip(masks, classes)):
            if cls_id == 1: # Sidewalk
                # Resize mask về kích thước ảnh gốc
                mask = self._resize_mask_to_image(mask, w, h)
                
                # Tìm contours của vỉa hè
                binary_mask = self._clean_binary_mask(mask)
                contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for cnt in contours:
                    if cv2.contourArea(cnt) < min_contour_area:
                        continue
                    # Đơn giản hóa đa giác để tối ưu hóa tính toán
                    perimeter = cv2.arcLength(cnt, True)
                    approx = cv2.approxPolyDP(cnt, 0.002 * perimeter, True)
                    if len(approx) >= 3:
                        pts = approx.reshape(-1, 2)
                        if SHAPELY_AVAILABLE:
                            try:
                                poly = ShapelyPolygon(pts)
                                if poly.is_valid:
                                    sidewalk_polygons.append(poly)
                                else:
                                    # Sửa lỗi tự giao nhau nhẹ bằng buffer(0)
                                    poly_fixed = poly.buffer(0)
                                    if not poly_fixed.is_empty:
                                        sidewalk_polygons.append(poly_fixed)
                            except Exception:
                                pass

        # Tạo vùng vỉa hè hợp nhất (union) bằng Shapely
        sidewalk_union = None
        if SHAPELY_AVAILABLE and sidewalk_polygons:
            sidewalk_union = unary_union(sidewalk_polygons)

        # Tạo layer overlay để vẽ mask bán trong suốt
        overlay_mask = np.zeros_like(image_np)
        
        # Biến lưu trữ thông tin các đối tượng cần xử lý ở bước 2
        detected_objects = []
        
        # Bước 2: Duyệt qua tất cả đối tượng để kiểm tra lấn chiếm vỉa hè
        for i, (mask, cls_id, conf) in enumerate(zip(masks, classes, confs)):
            cls_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"
            stats["class_counts"][cls_name] = stats["class_counts"].get(cls_name, 0) + 1
            stats["total_objects"] += 1
            box = boxes.xyxy[i].cpu().numpy()
            
            # Resize mask về kích thước ảnh gốc (QUAN TRỌNG: phải làm trước mọi xử lý)
            mask = self._resize_mask_to_image(mask, w, h)
            
            # Bỏ qua nếu chính nó là vỉa hè
            if cls_id == 1:
                detected_objects.append({
                    "id": i,
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": float(conf),
                    "is_violation": False,
                    "encroachment_ratio": 0.0,
                    "mask": mask,
                    "box": box
                })
                continue
                
            # Trích xuất polygon đối tượng
            binary_mask = self._clean_binary_mask(mask)
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            obstacle_polys = []
            best_contour = None
            max_area = 0
            
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_contour_area:
                    continue
                if area > max_area:
                    max_area = area
                    best_contour = cnt
                
                perimeter = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.002 * perimeter, True)
                if len(approx) >= 3:
                    pts = approx.reshape(-1, 2)
                    if SHAPELY_AVAILABLE:
                        try:
                            poly = ShapelyPolygon(pts)
                            if poly.is_valid:
                                obstacle_polys.append(poly)
                            else:
                                poly_fixed = poly.buffer(0)
                                if not poly_fixed.is_empty:
                                    obstacle_polys.append(poly_fixed)
                        except Exception:
                            pass
            
            # Tính tỷ lệ lấn chiếm vỉa hè
            encroachment_ratio = 0.0
            is_violation = False
            
            if SHAPELY_AVAILABLE and sidewalk_union is not None and obstacle_polys and (cls_id in violating_classes):
                obstacle_union = unary_union(obstacle_polys)
                if not obstacle_union.is_empty and not sidewalk_union.is_empty:
                    try:
                        intersection = obstacle_union.intersection(sidewalk_union)
                        if not intersection.is_empty:
                            encroachment_ratio = intersection.area / obstacle_union.area
                    except Exception:
                        pass

                # Sidewalk masks only cover visible pavement. If an object is sitting on the
                # sidewalk, it can hide the surface underneath, so also check its lower box area.
                try:
                    x1, y1, x2, y2 = [float(v) for v in box]
                    box_w = max(x2 - x1, 0.0)
                    box_h = max(y2 - y1, 0.0)
                    if box_w > 1 and box_h > 1:
                        footprint_y = y1 + box_h * (2.0 / 3.0)
                        footprint_poly = ShapelyPolygon([
                            (x1, footprint_y),
                            (x2, footprint_y),
                            (x2, y2),
                            (x1, y2),
                        ])
                        if footprint_poly.is_valid and footprint_poly.area > 0:
                            footprint_intersection = footprint_poly.intersection(sidewalk_union)
                            if not footprint_intersection.is_empty:
                                footprint_ratio = footprint_intersection.area / footprint_poly.area
                                encroachment_ratio = max(encroachment_ratio, footprint_ratio)
                except Exception:
                    pass

                if encroachment_ratio >= encroachment_threshold:
                    is_violation = True
            
            # Thêm đối tượng vào danh sách
            obj_data = {
                "id": i,
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": float(conf),
                "is_violation": is_violation,
                "encroachment_ratio": round(encroachment_ratio, 3),
                "mask": mask,
                "box": box,
                "contour": best_contour
            }
            detected_objects.append(obj_data)
            
            if is_violation:
                stats["violations_count"] += 1
                box = obj_data["box"]
                stats["violations_list"].append({
                    "class_name": cls_name,
                    "confidence": float(conf),
                    "encroachment_ratio": round(encroachment_ratio * 100, 1),
                    "box": [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
                })

        # Bước 3: Vẽ kết quả lên ảnh
        output_img = image_np.copy()
        
        # 1. Vẽ tất cả các mask bán trong suốt lên lớp overlay trước
        for obj in detected_objects:
            mask = obj["mask"]
            cls_id = obj["class_id"]
            is_viol = obj["is_violation"]
            
            # Màu mặc định
            color = self.class_colors.get(cls_id, (255, 255, 255))
            
            # Nếu vi phạm lấn chiếm vỉa hè -> Chuyển sang màu đỏ neon phát sáng rực rỡ
            if is_viol:
                color = (0, 0, 255) # Đỏ rực
            
            # Tạo mask nhị phân
            binary_mask = (mask > 0.5)
            overlay_mask[binary_mask] = color
            
        # Trộn overlay mask với ảnh gốc (opacity 30% cho vật bình thường, tăng lên để dễ nhìn)
        cv2.addWeighted(overlay_mask, 0.35, output_img, 0.65, 0, output_img)
        
        # 2. Vẽ viền đa giác, bounding boxes và labels để có hiệu ứng sắc nét
        for obj in detected_objects:
            cls_id = obj["class_id"]
            cls_name = obj["class_name"]
            is_viol = obj["is_violation"]
            ratio = obj["encroachment_ratio"]
            box = obj["box"].astype(int)
            contour = obj.get("contour")
            
            color = self.class_colors.get(cls_id, (255, 255, 255))
            line_thickness = 2
            
            if is_viol:
                color = (0, 0, 255) # BGR màu đỏ neon cảnh báo
                line_thickness = 3
                
                # Vẽ viền ngoài đa giác của vật vi phạm bằng màu đỏ nổi bật
                if contour is not None:
                    cv2.drawContours(output_img, [contour], -1, color, 2)
            
            # Vẽ Bounding Box
            cv2.rectangle(output_img, (box[0], box[1]), (box[2], box[3]), color, line_thickness)
            
            # Chuẩn bị Label
            if is_viol:
                label = f"VIOLATION: {cls_name} ({ratio*100:.0f}%)"
            elif cls_id == 1:
                label = "Sidewalk"
            else:
                label = f"{cls_name} {obj['confidence']:.2f}"
                
            # Vẽ background cho text label
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            
            # Giới hạn tọa độ text không bị tràn khung hình
            text_x = max(box[0], 0)
            text_y = max(box[1] - 5, text_h + 5)
            
            # Nếu vi phạm, nhãn màu đỏ tươi, bình thường thì nhãn màu theo class
            bg_color = color
            text_color = (255, 255, 255) if is_viol or cls_id in [0, 7] else (0, 0, 0)
            
            cv2.rectangle(output_img, (text_x, text_y - text_h - 4), (text_x + text_w + 6, text_y + baseline - 2), bg_color, -1)
            cv2.putText(output_img, label, (text_x + 3, text_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
            
        return output_img, stats
