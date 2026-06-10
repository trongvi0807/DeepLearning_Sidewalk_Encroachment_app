// URL Backend API (để trống vì frontend được mount chung port với FastAPI)
const API_BASE = "";

// ═══════════════════════════════════════════════════════════════════
//  STATE MANAGEMENT
// ═══════════════════════════════════════════════════════════════════
let currentTab = 'upload'; // 'upload' hoặc 'live'
let serverStatus = 'offline';
let activeConfig = {
    conf_threshold: 0.30,
    encroachment_threshold: 0.25,
    violating_classes: [3, 6, 7] // Xe máy, Vật cản, Ô tô
};
let isAnalyzing = false;

// Webcam streams state
let localStream = null;
let webcamInterval = null;
let lastFrameTime = Date.now();
let fpsArray = [];
let isCameraActive = false;

// UI Elements
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const canvasContainer = document.getElementById('canvas-container');
const outputCanvas = document.getElementById('output-canvas');
const ctx = outputCanvas.getContext('2d');
const sourceImage = document.getElementById('source-image');
const loadingOverlay = document.getElementById('loading-overlay');

const webcamVideo = document.getElementById('webcam-video');
const liveCanvas = document.getElementById('live-canvas');
const liveCtx = liveCanvas.getContext('2d');

const alertSound = document.getElementById('alert-sound');

// Sliders and badges
const sliderConf = document.getElementById('input-conf');
const badgeConf = document.getElementById('conf-val');
const sliderEncroach = document.getElementById('input-encroach');
const badgeEncroach = document.getElementById('encroach-val');

// Checkboxes for classes
const chkMotorbike = document.getElementById('class-motorbike');
const chkCar = document.getElementById('class-car');
const chkPerson = document.getElementById('class-person');
const chkBicycle = document.getElementById('class-bicycle');
const chkObject = document.getElementById('class-object');

// ═══════════════════════════════════════════════════════════════════
//  INITIALIZATION & SERVER STATUS
// ═══════════════════════════════════════════════════════════════════
document.addEventListener('DOMContentLoaded', () => {
    checkServerStatus();
    initSliders();
    setupDragAndDrop();
    
    // Kiểm tra status định kỳ mỗi 5 giây
    setInterval(checkServerStatus, 5000);
});

function checkServerStatus() {
    const dot = document.getElementById('server-status-dot');
    const text = document.getElementById('server-status-text');
    const modelSpan = document.getElementById('model-name');
    
    fetch(`${API_BASE}/api/status`)
        .then(res => res.json())
        .then(data => {
            serverStatus = 'online';
            dot.className = 'dot status-online';
            text.textContent = 'Đã kết nối Backend';
            modelSpan.textContent = data.model_loaded;
            
            // Đồng bộ config từ server lần đầu
            if (data.config) {
                syncConfigUI(data.config);
            }
        })
        .catch(err => {
            serverStatus = 'offline';
            dot.className = 'dot status-offline';
            text.textContent = 'Mất kết nối server';
            modelSpan.textContent = 'Chưa tải';
        });
}

function initSliders() {
    // Độ tin cậy slider
    sliderConf.addEventListener('input', (e) => {
        badgeConf.textContent = `${e.target.value}%`;
    });
    
    // Ngưỡng lấn chiếm slider
    sliderEncroach.addEventListener('input', (e) => {
        badgeEncroach.textContent = `${e.target.value}%`;
    });
}

function syncConfigUI(config) {
    activeConfig = config;
    
    sliderConf.value = Math.round(config.conf_threshold * 100);
    badgeConf.textContent = `${sliderConf.value}%`;
    
    sliderEncroach.value = Math.round(config.encroachment_threshold * 100);
    badgeEncroach.textContent = `${sliderEncroach.value}%`;
    
    // Đồng bộ các checkbox classes
    chkMotorbike.checked = config.violating_classes.includes(3);
    chkCar.checked = config.violating_classes.includes(7);
    chkPerson.checked = config.violating_classes.includes(4);
    chkBicycle.checked = config.violating_classes.includes(5);
    chkObject.checked = config.violating_classes.includes(6);
}

function saveConfiguration() {
    const violating_classes = [];
    if (chkMotorbike.checked) violating_classes.push(3);
    if (chkPerson.checked) violating_classes.push(4);
    if (chkBicycle.checked) violating_classes.push(5);
    if (chkObject.checked) violating_classes.push(6);
    if (chkCar.checked) violating_classes.push(7);
    
    const newConfig = {
        conf_threshold: parseFloat(sliderConf.value) / 100,
        iou_threshold: 0.45,
        encroachment_threshold: parseFloat(sliderEncroach.value) / 100,
        violating_classes: violating_classes
    };
    
    fetch(`${API_BASE}/api/config`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(newConfig)
    })
    .then(res => res.json())
    .then(data => {
        activeConfig = data.config;
        showToast('✅ Đã lưu cấu hình mới thành công!');
    })
    .catch(err => {
        showToast('❌ Không thể cập nhật cấu hình server.');
    });
}

// ═══════════════════════════════════════════════════════════════════
//  TAB NAVIGATION
// ═══════════════════════════════════════════════════════════════════
function switchTab(tabId) {
    if (tabId === currentTab) return;
    
    // Stop camera if running
    if (currentTab === 'live') {
        stopWebcam();
    }
    
    currentTab = tabId;
    
    // Update navigation active UI
    document.getElementById('tab-upload').classList.toggle('active', tabId === 'upload');
    document.getElementById('tab-live').classList.toggle('active', tabId === 'live');
    
    // Update main panels UI
    document.getElementById('upload-mode-container').style.display = tabId === 'upload' ? 'flex' : 'none';
    document.getElementById('live-mode-container').style.display = tabId === 'live' ? 'flex' : 'none';
    
    // Update labels
    const viewTitle = document.getElementById('view-title');
    const viewDesc = document.querySelector('.description');
    const liveBadge = document.getElementById('live-indicator-badge');
    
    if (tabId === 'upload') {
        viewTitle.textContent = 'Phân Tích & Giám Sát Hình Ảnh';
        viewDesc.textContent = 'Tải hình ảnh vỉa hè lên để xác định chính xác ranh giới và phát hiện tức thì các lỗi lấn chiếm.';
        liveBadge.style.display = 'none';
        resetViewport();
    } else {
        viewTitle.textContent = 'Giám Sát Trực Tiếp (Webcam Stream)';
        viewDesc.textContent = 'Kết nối camera thời gian thực để liên tục phân tích và tự động phát ra âm thanh cảnh báo khi có vi phạm.';
        liveBadge.style.display = 'flex';
        initLiveCanvas();
    }
}

// ═══════════════════════════════════════════════════════════════════
//  IMAGE UPLOAD MODE
// ═══════════════════════════════════════════════════════════════════
function setupDragAndDrop() {
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.style.borderColor = 'var(--color-primary)';
            dropZone.style.background = 'rgba(59, 130, 246, 0.03)';
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.style.borderColor = 'rgba(255, 255, 255, 0.15)';
            dropZone.style.background = 'rgba(255, 255, 255, 0.005)';
        }, false);
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            processUploadedFile(files[0]);
        }
    });
}

function triggerFileSelect() {
    fileInput.click();
}

function handleFileSelect(e) {
    if (e.target.files.length > 0) {
        processUploadedFile(e.target.files[0]);
    }
}

function processUploadedFile(file) {
    if (!file.type.startsWith('image/')) {
        showToast('❌ Chỉ hỗ trợ các định dạng file ảnh!');
        return;
    }
    
    // Reset view
    dropZone.style.display = 'none';
    canvasContainer.style.display = 'flex';
    loadingOverlay.style.display = 'flex';
    
    // Gửi ảnh lên server
    const formData = new FormData();
    formData.append('file', file);
    
    fetch(`${API_BASE}/api/detect-image`, {
        method: 'POST',
        body: formData
    })
    .then(async res => {
        if (!res.ok) {
            // Đọc chi tiết lỗi từ server response body
            const errData = await res.json().catch(() => ({}));
            throw new Error(errData.detail || `Server trả về HTTP ${res.status}`);
        }
        return res.json();
    })
    .then(data => {
        renderResult(data.result_image, data.stats);
    })
    .catch(err => {
        loadingOverlay.style.display = 'none';
        canvasContainer.style.display = 'none';
        dropZone.style.display = 'flex';
        console.error('Detect-image error:', err);
        showToast(`❌ ${err.message}`);
    });
}

function renderResult(resultBase64, stats) {
    const img = new Image();
    img.src = resultBase64;
    img.onload = () => {
        loadingOverlay.style.display = 'none';
        
        // Thiết lập kích thước canvas khớp với tỷ lệ ảnh
        outputCanvas.width = img.naturalWidth;
        outputCanvas.height = img.naturalHeight;
        ctx.clearRect(0, 0, outputCanvas.width, outputCanvas.height);
        ctx.drawImage(img, 0, 0);
        
        // Cập nhật thông số thống kê
        updateStatsDashboard(stats);
        
        // Cập nhật danh sách vi phạm
        updateViolationsPanel(stats.violations_list);
        
        // Phát âm thanh cảnh báo nếu có vi phạm lấn chiếm mới
        if (stats.violations_count > 0) {
            playAlertSound();
        }
    };
}

// Tải ảnh demo có sẵn
function loadDemoImage(demoName) {
    dropZone.style.display = 'none';
    canvasContainer.style.display = 'flex';
    loadingOverlay.style.display = 'flex';
    
    fetch(`${API_BASE}/api/demo/${demoName}`)
        .then(res => {
            if (!res.ok) throw new Error("Demo image not found");
            return res.blob();
        })
        .then(blob => {
            const file = new File([blob], demoName, { type: "image/jpeg" });
            processUploadedFile(file);
        })
        .catch(err => {
            loadingOverlay.style.display = 'none';
            canvasContainer.style.display = 'none';
            dropZone.style.display = 'flex';
            showToast('❌ Không thể tải ảnh demo.');
        });
}

function resetViewport() {
    dropZone.style.display = 'flex';
    canvasContainer.style.display = 'none';
    fileInput.value = '';
    
    // Reset stats
    resetStats();
}

// ═══════════════════════════════════════════════════════════════════
//  LIVE MONITORING WEBCAM STREAM
// ═══════════════════════════════════════════════════════════════════
function initLiveCanvas() {
    liveCanvas.width = 640;
    liveCanvas.height = 480;
    liveCtx.fillStyle = '#111';
    liveCtx.fillRect(0, 0, liveCanvas.width, liveCanvas.height);
}

function startWebcam() {
    if (isCameraActive) return;
    
    document.getElementById('camera-placeholder').style.display = 'none';
    document.getElementById('camera-controls').style.display = 'flex';
    
    navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
        .then(stream => {
            localStream = stream;
            webcamVideo.srcObject = stream;
            isCameraActive = true;
            
            // Chạy vòng lặp stream frame
            webcamInterval = setInterval(streamFrameToServer, 350); // Khoảng ~3 FPS phù hợp cho xử lý server CPU/GPU nhẹ
            showToast('🎥 Camera đã được kích hoạt thành công!');
        })
        .catch(err => {
            document.getElementById('camera-placeholder').style.display = 'flex';
            document.getElementById('camera-controls').style.display = 'none';
            showToast('❌ Không thể truy cập Camera. Vui lòng cấp quyền.');
        });
}

function stopWebcam() {
    if (!isCameraActive) return;
    
    clearInterval(webcamInterval);
    if (localStream) {
        localStream.getTracks().forEach(track => track.stop());
    }
    
    webcamVideo.srcObject = null;
    isCameraActive = false;
    
    document.getElementById('camera-placeholder').style.display = 'flex';
    document.getElementById('camera-controls').style.display = 'none';
    
    initLiveCanvas();
    resetStats();
}

function streamFrameToServer() {
    if (!isCameraActive) return;
    
    // Khởi tạo Canvas ẩn để capture frame
    const captureCanvas = document.createElement('canvas');
    captureCanvas.width = 640;
    captureCanvas.height = 480;
    const captureCtx = captureCanvas.getContext('2d');
    
    // Vẽ frame hiện tại từ video lên canvas ẩn
    captureCtx.drawImage(webcamVideo, 0, 0, captureCanvas.width, captureCanvas.height);
    
    // Chuyển sang base64 jpeg
    const base64Frame = captureCanvas.toDataURL('image/jpeg', 0.8);
    
    // Gọi API realtime
    fetch(`${API_BASE}/api/detect-frame`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frame: base64Frame })
    })
    .then(res => res.json())
    .then(data => {
        // Tính toán FPS
        const now = Date.now();
        const fps = Math.round(1000 / (now - lastFrameTime));
        lastFrameTime = now;
        fpsArray.push(fps);
        if (fpsArray.length > 10) fpsArray.shift();
        const avgFps = Math.round(fpsArray.reduce((a, b) => a + b, 0) / fpsArray.length);
        document.getElementById('val-fps').textContent = avgFps;
        
        // Vẽ kết quả lên live canvas
        const img = new Image();
        img.src = data.result_image;
        img.onload = () => {
            liveCanvas.width = img.naturalWidth;
            liveCanvas.height = img.naturalHeight;
            liveCtx.drawImage(img, 0, 0);
        };
        
        // Cập nhật stats & alerts
        updateStatsDashboard(data.stats);
        updateViolationsPanel(data.stats.violations_list);
        
        if (data.stats.violations_count > 0) {
            playAlertSound();
        }
    })
    .catch(err => {
        console.error("Lỗi gửi frame:", err);
    });
}

// ═══════════════════════════════════════════════════════════════════
//  DASHBOARD & ALERTS UPDATE LOGIC
// ═══════════════════════════════════════════════════════════════════
function updateStatsDashboard(stats) {
    document.getElementById('stat-total-objects').textContent = stats.total_objects;
    document.getElementById('stat-total-violations').textContent = stats.violations_count;
    
    // Tính tỷ lệ lấn chiếm vỉa hè
    const vehicleCount = (stats.class_counts['motorbike'] || 0) + (stats.class_counts['car'] || 0) + (stats.class_counts['bicycle'] || 0);
    let encroachmentRate = 0;
    if (vehicleCount > 0) {
        encroachmentRate = Math.round((stats.violations_count / vehicleCount) * 100);
    } else if (stats.violations_count > 0) {
        encroachmentRate = 100;
    }
    
    document.getElementById('stat-encroachment-rate').textContent = `${encroachmentRate}%`;
    
    // Mật độ
    const densityText = document.getElementById('stat-density');
    if (stats.total_objects > 15) {
        densityText.textContent = 'Rất Cao';
        densityText.className = 'stats-number text-danger animate-pulse';
    } else if (stats.total_objects > 8) {
        densityText.textContent = 'Trung Bình';
        densityText.className = 'stats-number text-warning';
    } else {
        densityText.textContent = 'Thấp (Thông thoáng)';
        densityText.className = 'stats-number text-success';
    }
}

function updateViolationsPanel(violationsList) {
    const emptyState = document.getElementById('no-violations-message');
    const alertsList = document.getElementById('alerts-list');
    const badgeCount = document.getElementById('violation-count-badge');
    
    badgeCount.textContent = `${violationsList.length} Vi Phạm`;
    
    if (violationsList.length === 0) {
        emptyState.style.display = 'flex';
        alertsList.style.display = 'none';
        alertsList.innerHTML = '';
        return;
    }
    
    emptyState.style.display = 'none';
    alertsList.style.display = 'flex';
    alertsList.innerHTML = '';
    
    violationsList.forEach(v => {
        const timeStr = new Date().toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        
        let vietnameseClassName = v.class_name;
        let classIcon = '<i class="fa-solid fa-circle-exclamation"></i>';
        if (v.class_name === 'motorbike') {
            vietnameseClassName = 'Xe máy';
            classIcon = '<i class="fa-solid fa-motorcycle"></i>';
        } else if (v.class_name === 'car') {
            vietnameseClassName = 'Ô tô';
            classIcon = '<i class="fa-solid fa-car"></i>';
        } else if (v.class_name === 'person') {
            vietnameseClassName = 'Người đi bộ';
            classIcon = '<i class="fa-solid fa-person-walking"></i>';
        } else if (v.class_name === 'bicycle') {
            vietnameseClassName = 'Xe đạp';
            classIcon = '<i class="fa-solid fa-bicycle"></i>';
        } else if (v.class_name === 'object') {
            vietnameseClassName = 'Chướng ngại vật';
            classIcon = '<i class="fa-solid fa-box-open"></i>';
        }
        
        const alertHtml = `
            <div class="alert-item">
                <div class="alert-icon-box">
                    ${classIcon}
                </div>
                <div class="alert-details">
                    <div class="alert-title">${vietnameseClassName} lấn chiếm vỉa hè</div>
                    <div class="alert-ratio"><i class="fa-solid fa-percentage"></i> Tỷ lệ đè vỉa hè: ${v.encroachment_ratio}%</div>
                    <div class="alert-time"><i class="fa-solid fa-clock"></i> Phát hiện lúc: ${timeStr}</div>
                </div>
            </div>
        `;
        alertsList.insertAdjacentHTML('beforeend', alertHtml);
    });
}

function resetStats() {
    const defaultStats = {
        total_objects: 0,
        violations_count: 0,
        violations_list: [],
        class_counts: {}
    };
    updateStatsDashboard(defaultStats);
    updateViolationsPanel([]);
}

// ═══════════════════════════════════════════════════════════════════
//  UTILITY FUNCTIONS
// ═══════════════════════════════════════════════════════════════════
function playAlertSound() {
    alertSound.currentTime = 0;
    // Bắt đầu phát âm thanh, nếu trình duyệt chặn tự động phát ta catch lỗi nhẹ nhàng
    alertSound.play().catch(e => console.log("Audio play blocked by browser policy"));
}

function showToast(message) {
    const toast = document.createElement('div');
    toast.style.position = 'fixed';
    toast.style.bottom = '24px';
    toast.style.right = '24px';
    toast.style.background = 'rgba(17, 24, 39, 0.95)';
    toast.style.backdropFilter = 'blur(10px)';
    toast.style.border = '1px solid rgba(255,255,255,0.1)';
    toast.style.color = '#fff';
    toast.style.padding = '12px 24px';
    toast.style.borderRadius = '8px';
    toast.style.zIndex = '9999';
    toast.style.fontFamily = 'var(--font-body)';
    toast.style.fontSize = '14px';
    toast.style.fontWeight = '500';
    toast.style.boxShadow = '0 10px 25px rgba(0,0,0,0.3)';
    toast.style.animation = 'slideIn 0.3s ease-out';
    toast.textContent = message;
    
    document.body.appendChild(toast);
    
    setTimeout(() => {
        toast.style.animation = 'blink 0.3s reverse';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}
