import os
import sys
import time
import subprocess
import webbrowser

def check_and_install_dependencies():
    """Tự động kiểm tra và cài đặt các thư viện thiếu trong môi trường hiện tại."""
    print("=" * 60)
    print("  KIỂM TRA THƯ VIỆN HỆ THỐNG")
    print("=" * 60)
    
    required_packages = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "shapely": "shapely",
        "jinja2": "jinja2",
        "multipart": "python-multipart"
    }
    
    missing_packages = []
    for import_name, pip_name in required_packages.items():
        try:
            if import_name == "multipart":
                import multipart
            else:
                __import__(import_name)
            print(f"  [✓] {import_name:10s} : Đã được cài đặt")
        except ImportError:
            print(f"  [✗] {import_name:10s} : Chưa được cài đặt")
            missing_packages.append(pip_name)
            
    if missing_packages:
        print("\n⏳ Phát hiện thiếu một số thư viện. Tiến hành tự động cài đặt...")
        try:
            # Sử dụng sys.executable để đảm bảo cài đặt vào đúng virtualenv đang chạy
            cmd = [sys.executable, "-m", "pip", "install"] + missing_packages
            print(f"  Đang chạy: {' '.join(cmd)}")
            subprocess.check_call(cmd)
            print("\n✅ Đã cài đặt thành công tất cả các thư viện thiếu!")
        except Exception as e:
            print(f"\n❌ Lỗi tự động cài đặt thư viện: {e}")
            print("Vui lòng chạy tay lệnh sau trong terminal:")
            print(f"pip install {' '.join(missing_packages)}")
            sys.exit(1)
    else:
        print("\n✅ Tất cả thư viện đã sẵn sàng!")
    print("=" * 60 + "\n")

def start_server():
    """Khởi động Uvicorn server và tự động mở trình duyệt."""
    import uvicorn
    
    # URL của ứng dụng
    app_url = "http://127.0.0.1:8000"
    
    print("🚀 Đang khởi động FastAPI Server...")
    print(f"🔗 Ứng dụng sẽ khả dụng tại: {app_url}\n")
    
    # Đóng vai trò mở trình duyệt sau khi server khởi chạy
    try:
        # Chờ 1.5 giây để server kịp bind port rồi mới mở trình duyệt
        def open_browser():
            time.sleep(1.5)
            print("🌐 Tự động mở trình duyệt web...")
            webbrowser.open(app_url)
            
        import threading
        browser_thread = threading.Thread(target=open_browser)
        browser_thread.daemon = True
        browser_thread.start()
    except Exception as e:
        print(f"⚠️ Không thể mở trình duyệt tự động: {e}")

    # Chạy uvicorn server
    # Chú ý: Cần truyền chuỗi module thay vì đối tượng app trực tiếp nếu muốn reload,
    # nhưng chạy trực tiếp bằng đối tượng hoặc chuỗi uvicorn.run là tối ưu nhất.
    # Ta chỉ định thư mục gốc của project vào PYTHONPATH để Python tìm thấy package
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    sys.path.insert(0, project_root)
    
    uvicorn.run(
        "sidewalk_encroachment_app.backend.main:app",
        host="127.0.0.1",
        port=8000,
        log_level="info",
        reload=False # Chạy trực tiếp ổn định hơn cho demo nhúng
    )

if __name__ == "__main__":
    try:
        # 1. Kiểm tra môi trường & cài đặt thư viện thiếu
        check_and_install_dependencies()
        
        # 2. Khởi chạy server và mở trình duyệt
        start_server()
    except KeyboardInterrupt:
        print("\n⛔ Đã tắt server bởi người dùng.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ LỖI KHỞI CHẠY HỆ THỐNG: {e}")
        sys.exit(1)
