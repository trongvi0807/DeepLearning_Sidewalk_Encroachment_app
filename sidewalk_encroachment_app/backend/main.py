import cv2
import base64
import numpy as np
from pathlib import Path
from typing import List, Optional
import traceback
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from sidewalk_encroachment_app.backend.detector import SidewalkEncroachmentDetector

# Khởi tạo FastAPI
app = FastAPI(
    title="Hệ thống Phát hiện Lấn chiếm Vỉa hè API",
    description="Backend API sử dụng YOLOv8/v11 Segmentation để tự động xác định lấn chiếm vỉa hè.",
    version="1.0.0"
)

# Cấu hình CORS để cho phép frontend truy cập dễ dàng
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════════
#  CẤU HÌNH & LOAD MODEL
# ═══════════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Các đường dẫn model khả dụng theo thứ tự ưu tiên
MODEL_PATHS = [
    BASE_DIR / 'runs' / 'segment' / 'yolo26_scene_split_v2_balanced' / 'weights' / 'best.pt',
    BASE_DIR / 'runs' / 'segment' / 'yolo26_sidewalk_optimized' / 'weights' / 'best.pt',
    BASE_DIR / 'yolo26n-seg.pt',
]

detector = None
selected_model_path = None

for path in MODEL_PATHS:
    if path.exists():
        try:
            print(f"🔄 Đang tải model weights từ: {path}...")
            detector = SidewalkEncroachmentDetector(str(path))
            selected_model_path = path
            print("✅ Tải model thành công!")
            break
        except Exception as e:
            print(f"⚠️ Không thể load model từ {path}: {e}")

if detector is None:
    print("❌ ERROR: Không tìm thấy bất kỳ file model weights nào trong danh sách. Vui lòng kiểm tra!")
    # Sẽ crash khi client gọi API nếu không load được model, nhưng ta vẫn cho chạy server để tránh ngắt đột ngột

# Cấu hình mặc định
class AppConfig(BaseModel):
    conf_threshold: float = 0.30
    iou_threshold: float = 0.45
    encroachment_threshold: float = 0.25 # 25%
    violating_classes: List[int] = [3, 6, 7] # 3: motorbike, 6: object, 7: car

current_config = AppConfig()

class Base64Frame(BaseModel):
    frame: str # Dữ liệu ảnh dạng base64 string

# ═══════════════════════════════════════════════════════════════════
#  CÁC ENDPOINT API
# ═══════════════════════════════════════════════════════════════════

@app.get("/api/status")
async def get_status():
    """Kiểm tra trạng thái hoạt động của hệ thống."""
    return {
        "status": "ready" if detector is not None else "model_missing",
        "model_loaded": str(selected_model_path.name) if selected_model_path else "None",
        "class_names": detector.class_names if detector else [],
        "config": current_config
    }

@app.get("/api/config")
async def get_config():
    """Lấy cấu hình hiện tại."""
    return current_config

@app.post("/api/config")
async def update_config(config: AppConfig):
    """Cập nhật cấu hình phát hiện lấn chiếm."""
    global current_config
    current_config = config
    return {"message": "Cấu hình đã được cập nhật thành công", "config": current_config}

def process_and_encode(img_np: np.ndarray) -> dict:
    """Hàm bổ trợ: Chạy phát hiện và mã hóa ảnh trả về dạng base64."""
    if detector is None:
        raise HTTPException(status_code=503, detail="Model YOLO chưa được load thành công trên server.")
    
    # Chạy thuật toán phát hiện
    output_img, stats = detector.detect_encroachment(
        image_np=img_np,
        conf_threshold=current_config.conf_threshold,
        iou_threshold=current_config.iou_threshold,
        encroachment_threshold=current_config.encroachment_threshold,
        violating_classes=current_config.violating_classes
    )
    
    # Mã hóa ảnh kết quả sang JPEG
    _, encoded_img = cv2.imencode(".jpg", output_img)
    base64_str = base64.b64encode(encoded_img).decode("utf-8")
    
    return {
        "result_image": f"data:image/jpeg;base64,{base64_str}",
        "stats": stats
    }

@app.post("/api/detect-image")
async def detect_image(file: UploadFile = File(...)):
    """API nhận ảnh upload từ file gửi lên."""
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="File tải lên không phải là ảnh hợp lệ.")
            
        return process_and_encode(img)
    except HTTPException:
        raise  # Giữ nguyên HTTPException và không wrap lại
    except Exception as e:
        print(f"\n❌ Lỗi detect-image: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý ảnh: {str(e)}")

@app.post("/api/detect-frame")
async def detect_frame(data: Base64Frame):
    """API nhận ảnh dạng base64 (thường dùng cho webcam streaming)."""
    try:
        # Tách phần tiền tố data:image/jpeg;base64, nếu có
        header = "base64,"
        if header in data.frame:
            base64_data = data.frame.split(header)[1]
        else:
            base64_data = data.frame
            
        img_bytes = base64.b64decode(base64_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Dữ liệu frame giải mã không thành công.")
            
        return process_and_encode(img)
    except HTTPException:
        raise  # Giữ nguyên HTTPException và không wrap lại
    except Exception as e:
        print(f"\n❌ Lỗi detect-frame: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý frame: {str(e)}")

@app.get("/api/demo/{image_id}")
async def get_demo_image(image_id: str):
    """Lấy ảnh demo từ dataset."""
    val_images_dir = BASE_DIR / "dataset_scene_split_v2" / "val" / "images"
    
    # Ánh xạ từ các tên demo sang các file có sẵn trong dataset
    mapping = {
        "demo1.jpg": "ENCROACH_3cd3ff0a_L_y_l_i_v_a_h_cho_ng_i_i_b_C_d_p_c_h_ng_rong_qu_n_nh_u.jpg",
        "demo2.jpg": "ENCROACH_206d793f_Quy_nh_m_i_nh_t_v_d_ng_xe_t_c_ch_v_a_h_kh_ng_qu_25_cm.jpg",
        "demo3.jpg": "NORMAL_1cc6c1fc_Kinh_nghi_m_ch_p_nh_Phan_nh_Ph_ng.jpg"
    }
    
    if image_id not in mapping:
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh demo được yêu cầu.")
        
    img_path = val_images_dir / mapping[image_id]
    if not img_path.exists():
        # Fallback trong trường hợp đường dẫn dataset thay đổi hoặc không có các ảnh này
        # Lấy file ảnh đầu tiên tìm thấy trong thư mục val_images_dir
        if val_images_dir.exists():
            files = list(val_images_dir.glob("*.jpg")) + list(val_images_dir.glob("*.png"))
            if files:
                return FileResponse(str(files[0]))
        raise HTTPException(status_code=404, detail=f"Không tìm thấy file ảnh thực tế tại: {img_path}")
        
    return FileResponse(str(img_path))

# Mount frontend làm thư mục static. Khi truy cập http://localhost:8000/ sẽ hiển thị giao diện index.html
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
else:
    print(f"⚠️ Cảnh báo: Không tìm thấy thư mục Frontend tại: {FRONTEND_DIR}. API server chỉ hoạt động độc lập.")
