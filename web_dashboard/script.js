// ─────────────────────────────────────────────────────────────
// CONFIGURATION & INITIALIZATION
// ─────────────────────────────────────────────────────────────
let donutChart = null;
let barChart = null;

const classColors = {
  battery: '#e879f9',
  cardboard: '#c08457',
  glass: '#22d3ee',
  metal: '#10b981',
  paper: '#3b82f6',
  plastic: '#f59e0b',
  other: '#ef4444'
};

const classLabelsVi = {
  battery: 'Pin',
  cardboard: 'Bìa carton',
  glass: 'Thủy tinh',
  metal: 'Kim Loại 🥫',
  paper: 'Giấy 📄',
  plastic: 'Nhựa ♻️',
  other: 'Khác ❓'
};

// ─────────────────────────────────────────────────────────────
// TICKING CLOCK
// ─────────────────────────────────────────────────────────────
function initClock() {
  const clockEl = document.getElementById('live-clock');
  setInterval(() => {
    const now = new Date();
    clockEl.textContent = now.toLocaleTimeString('vi-VN');
  }, 1000);
}

// ─────────────────────────────────────────────────────────────
// CHART UTILITIES
// ─────────────────────────────────────────────────────────────
function initCharts(initialStats) {
  if (typeof Chart === 'undefined') return;
  donutChart?.destroy();
  barChart?.destroy();
  const labels = Object.keys(initialStats).map(key => classLabelsVi[key] || key);
  const dataValues = Object.values(initialStats);
  const backgroundColors = Object.keys(initialStats).map(key => classColors[key] || '#ccc');

  // 1. Donut Chart
  const ctxDonut = document.getElementById('donutChart').getContext('2d');
  donutChart = new Chart(ctxDonut, {
    type: 'doughnut',
    data: {
      labels: labels,
      datasets: [{
        data: dataValues,
        backgroundColor: backgroundColors,
        borderWidth: 1,
        borderColor: 'rgba(255, 255, 255, 0.1)'
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          display: true,
          position: 'bottom',
          labels: { color: '#e2e8f0', font: { family: 'Inter', size: 11 } }
        }
      },
      cutout: '65%'
    }
  });

  // 2. Bar Chart
  const ctxBar = document.getElementById('barChart').getContext('2d');
  barChart = new Chart(ctxBar, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [{
        data: dataValues,
        backgroundColor: backgroundColors,
        borderRadius: 6,
        borderWidth: 0
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { ticks: { color: '#94a3b8', font: { family: 'Inter', size: 10 } }, grid: { display: false } },
        y: { ticks: { color: '#94a3b8', font: { family: 'Inter', size: 10 }, stepSize: 1 }, grid: { color: 'rgba(255, 255, 255, 0.05)' } }
      },
      plugins: {
        legend: { display: false }
      }
    }
  });
}

function updateCharts(stats) {
  const dataValues = Object.values(stats);
  
  if (donutChart) {
    donutChart.data.datasets[0].data = dataValues;
    donutChart.update();
  }
  
  if (barChart) {
    barChart.data.datasets[0].data = dataValues;
    barChart.update();
  }
}

// ─────────────────────────────────────────────────────────────
// GAUGE UTILITIES (BIN LEVELS)
// ─────────────────────────────────────────────────────────────
function updateBinLevel(binId, percent) {
  const card = document.getElementById(`bin-${binId}`);
  if (!card) return;

  const bar = card.querySelector('.gauge-bar');
  const text = card.querySelector('.gauge-val');
  
  // Tổng chu vi hình tròn: 2 * PI * R = 2 * 3.14159 * 40 = 251.2
  const maxDash = 251.2;
  const offset = maxDash - (percent / 100) * maxDash;
  
  bar.style.strokeDashoffset = offset;
  text.textContent = `${percent}%`;

  // Thêm hiệu ứng nhấp nháy đỏ nếu thùng rác gần đầy (> 90%)
  if (percent >= 90) {
    card.classList.add('bin-full-warning');
  } else {
    card.classList.remove('bin-full-warning');
  }
}

function updateAllBinLevels(levels) {
  Object.keys(levels).forEach(binId => {
    updateBinLevel(binId, levels[binId]);
  });
}

// ─────────────────────────────────────────────────────────────
// UI UPDATES FOR PREDICTION
// ─────────────────────────────────────────────────────────────
function updateLatestPrediction(latest) {
  const predCard = document.getElementById('prediction-result-card');
  const classText = document.getElementById('pred-class-text');
  const confidenceVal = document.getElementById('pred-confidence-val');
  const progressBar = document.getElementById('pred-progress-bar');
  const timeText = document.getElementById('pred-time-text');
  const latestImage = document.getElementById('latest-image');

  // Kích hoạt hiệu ứng nhấp nháy nổi bật card
  predCard.classList.remove('highlight-active');
  void predCard.offsetWidth; // Trigger reflow
  predCard.classList.add('highlight-active');

  // Cập nhật thông số
  classText.textContent = latest.label_vi;
  confidenceVal.textContent = `${latest.confidence}%`;
  
  // Đổi màu thanh tiến độ và chữ tùy theo loại rác
  const color = classColors[latest.prediction] || '#a78bfa';
  progressBar.style.width = `${latest.confidence}%`;
  progressBar.style.background = color;
  classText.style.color = color;
  confidenceVal.style.color = color;
  
  timeText.innerHTML = `<i class="fa-regular fa-clock"></i> Cập nhật lúc: ${latest.timestamp}`;

  // Tải lại ảnh (thêm cache-buster t để tránh trình duyệt cache ảnh cũ)
  latestImage.src = `/uploads/latest.jpg?t=${new Date().getTime()}`;
}

// ─────────────────────────────────────────────────────────────
// HISTORY TABLE UTILITIES
// ─────────────────────────────────────────────────────────────
function renderHistoryTable(items) {
  const tbody = document.getElementById('history-table-body');
  if (!items || items.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty-table">Chưa có rác nào được phân loại hôm nay.</td></tr>`;
    return;
  }

  tbody.innerHTML = '';
  items.forEach(item => {
    const tr = document.createElement('tr');
    
    // Custom badge class
    const badgeClass = `badge badge-${item.prediction}`;
    
    tr.innerHTML = `
      <td>${item.timestamp}</td>
      <td><img src="${item.image_url}" class="table-img" alt="crop" onerror="this.src='https://placehold.co/44x44/111122/ffffff?text=Err'"></td>
      <td><span class="${badgeClass}">${item.label_vi}</span></td>
      <td style="font-weight: 600; color: ${classColors[item.prediction]}">${item.confidence}%</td>
      <td><span class="status-pill">Đã xử lý</span></td>
    `;
    tbody.appendChild(tr);
  });
}

function addToHistoryTable(item) {
  const tbody = document.getElementById('history-table-body');
  
  // Xóa dòng trống nếu có
  const emptyRow = tbody.querySelector('.empty-table');
  if (emptyRow) {
    tbody.innerHTML = '';
  }

  const tr = document.createElement('tr');
  const badgeClass = `badge badge-${item.prediction}`;
  
  tr.innerHTML = `
    <td>${item.timestamp}</td>
    <td><img src="${item.image_url}" class="table-img" alt="crop" onerror="this.src='https://placehold.co/44x44/111122/ffffff?text=Err'"></td>
    <td><span class="${badgeClass}">${item.label_vi}</span></td>
    <td style="font-weight: 600; color: ${classColors[item.prediction]}">${item.confidence}%</td>
    <td><span class="status-pill">Đã xử lý</span></td>
  `;

  // Chèn lên đầu bảng
  tbody.insertBefore(tr, tbody.firstChild);

  // Giới hạn tối đa 15 dòng trên bảng giao diện
  if (tbody.children.length > 15) {
    tbody.removeChild(tbody.lastChild);
  }
}

// ─────────────────────────────────────────────────────────────
// SETTINGS PANEL (DEVICE CONFIG)
// ─────────────────────────────────────────────────────────────
function initSettingsPanel() {
  const overlay = document.getElementById('settings-overlay');
  const toggleBtn = document.getElementById('settings-toggle');
  const closeBtn = document.getElementById('settings-close');
  const cancelBtn = document.getElementById('settings-cancel');
  const form = document.getElementById('device-config-form');
  const togglePwBtn = document.getElementById('toggle-pw');
  const pwInput = document.getElementById('cfg-wifi-password');
  const saveStatus = document.getElementById('config-save-status');

  // Open / Close handlers
  function openSettings() {
    overlay.classList.remove('hidden');
    // Load latest config from server
    loadDeviceConfig();
  }

  function closeSettings() {
    overlay.classList.add('hidden');
    saveStatus.classList.add('hidden');
  }

  toggleBtn.addEventListener('click', openSettings);
  closeBtn.addEventListener('click', closeSettings);
  cancelBtn.addEventListener('click', closeSettings);

  // Close on backdrop click (not panel itself)
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) closeSettings();
  });

  // Close on Escape key
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !overlay.classList.contains('hidden')) {
      closeSettings();
    }
  });

  // Toggle password visibility
  togglePwBtn.addEventListener('click', () => {
    if (pwInput.type === 'password') {
      pwInput.type = 'text';
      togglePwBtn.innerHTML = '<i class="fa-solid fa-eye-slash"></i>';
    } else {
      pwInput.type = 'password';
      togglePwBtn.innerHTML = '<i class="fa-solid fa-eye"></i>';
    }
  });

  // Save config
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    saveStatus.classList.add('hidden');

    const payload = {
      wifi_ssid: document.getElementById('cfg-wifi-ssid').value.trim(),
      wifi_password: document.getElementById('cfg-wifi-password').value,
      server_host: document.getElementById('cfg-server-host').value.trim(),
      cam_host: document.getElementById('cfg-cam-host').value.trim(),
      trash_threshold: parseInt(document.getElementById('cfg-trash-threshold').value) || 15
    };

    try {
      const res = await fetch('/api/device-config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      const data = await res.json();
      if (data.success) {
        saveStatus.classList.remove('hidden');
        // Auto-hide after 3 seconds
        setTimeout(() => saveStatus.classList.add('hidden'), 3000);
      } else {
        alert('Lỗi khi lưu: ' + (data.error || 'Unknown'));
      }
    } catch (err) {
      console.error('[Settings] Save error:', err);
      alert('Không thể kết nối server để lưu cấu hình.');
    }
  });
}

// Load config from API into the form fields
async function loadDeviceConfig() {
  try {
    const res = await fetch('/api/device-config');
    const config = await res.json();
    populateConfigForm(config);
  } catch (err) {
    console.error('[Settings] Failed to load config:', err);
  }
}

// Fill form fields with config data
function populateConfigForm(config) {
  document.getElementById('cfg-wifi-ssid').value = config.wifi_ssid || '';
  document.getElementById('cfg-wifi-password').value = config.wifi_password_masked || '';
  document.getElementById('cfg-wifi-password').placeholder = config.wifi_password_masked ? 'Đã lưu mật khẩu (nhập mới để thay đổi)' : 'Nhập mật khẩu WiFi';
  document.getElementById('cfg-server-host').value = config.server_host || '';
  document.getElementById('cfg-cam-host').value = config.cam_host || 'esp32cam.local';
  document.getElementById('cfg-trash-threshold').value = config.trash_threshold || 15;

  // Update device status indicators
  if (config.devices) {
    updateDeviceStatusUI(config.devices);
  }
}

// Update device online/offline indicators
function updateDeviceStatusUI(devices) {
  if (devices.controller) {
    const dot = document.getElementById('controller-dot');
    const ip = document.getElementById('controller-ip');
    if (devices.controller.status === 'online') {
      dot.className = 'device-dot online';
      ip.textContent = `IP: ${devices.controller.ip} | ${devices.controller.last_seen}`;
    } else {
      dot.className = 'device-dot offline';
      ip.textContent = 'Chưa kết nối';
    }
  }

  if (devices.camera) {
    const dot = document.getElementById('camera-dot');
    const ip = document.getElementById('camera-ip');
    if (devices.camera.status === 'online') {
      dot.className = 'device-dot online';
      ip.textContent = `IP: ${devices.camera.ip} | ${devices.camera.last_seen}`;
    } else {
      dot.className = 'device-dot offline';
      ip.textContent = 'Chưa kết nối';
    }
  }
}

// ─────────────────────────────────────────────────────────────
// WEBSOCKET CONNECTION
// ─────────────────────────────────────────────────────────────
function connectWebSocket() {
  const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = `${wsProtocol}//${window.location.host}/ws`;
  
  console.log(`[WebSocket] Connecting to: ${wsUrl}`);
  const socket = new WebSocket(wsUrl);

  socket.onopen = () => {
    console.log('[WebSocket] Connection established.');
    document.querySelector('.status-text').textContent = 'Server Live';
    document.querySelector('.status-indicator').style.background = 'rgba(16, 185, 129, 0.1)';
    document.querySelector('.status-indicator').style.borderColor = 'rgba(16, 185, 129, 0.2)';
    document.querySelector('.pulse-dot').style.backgroundColor = '#10b981';
  };

  socket.onmessage = (event) => {
    try {
      const payload = JSON.parse(event.data);
      console.log('[WebSocket] Received message:', payload);
      
      const { type, data } = payload;
      
      if (type === 'init') {
        // Khởi tạo toàn bộ dữ liệu ban đầu
        initCharts(data.stats);
        updateAllBinLevels(data.bin_levels);
        renderHistoryTable(data.history);
        if (data.history.length > 0) {
          updateLatestPrediction(data.history[0]);
        }
        // Khởi tạo device config nếu có
        if (data.device_config) {
          populateConfigForm(data.device_config);
        }
      } 
      else if (type === 'new_classification') {
        // Phân loại mới từ ESP32-CAM hoặc Webcam
        updateLatestPrediction(data.latest);
        updateCharts(data.stats);
        updateAllBinLevels(data.bin_levels);
        addToHistoryTable(data.latest);
      } 
      else if (type === 'bin_levels_update') {
        // Cập nhật mức rác
        updateAllBinLevels(data);
      }
      else if (type === 'config_updated') {
        // Cấu hình đã được cập nhật từ dashboard khác
        console.log('[WebSocket] Config updated:', data);
        populateConfigForm(data);
      }
      else if (type === 'device_status_update') {
        // Thiết bị ESP32 báo trạng thái online/offline
        console.log('[WebSocket] Device status:', data);
        updateDeviceStatusUI(data);
      }
    } catch (e) {
      console.error('[WebSocket] Failed to parse event data:', e);
    }
  };

  socket.onclose = () => {
    console.log('[WebSocket] Connection closed. Attempting reconnect in 3s...');
    document.querySelector('.status-text').textContent = 'Connecting...';
    document.querySelector('.status-indicator').style.background = 'rgba(239, 68, 68, 0.1)';
    document.querySelector('.status-indicator').style.borderColor = 'rgba(239, 68, 68, 0.2)';
    document.querySelector('.pulse-dot').style.backgroundColor = '#ef4444';
    
    setTimeout(connectWebSocket, 3000);
  };

  socket.onerror = (err) => {
    console.error('[WebSocket] Error encountered:', err);
    socket.close();
  };
}

// ─────────────────────────────────────────────────────────────
// TABS & UPLOAD FUNCTIONALITY (NEW)
// ─────────────────────────────────────────────────────────────
function initTabsAndUpload() {
  const tabLive = document.getElementById('tab-live');
  const tabUpload = document.getElementById('tab-upload');
  const contentLive = document.getElementById('content-live');
  const contentUpload = document.getElementById('content-upload');
  
  // Tab Switching
  tabLive.addEventListener('click', () => {
    tabLive.classList.add('active');
    tabUpload.classList.remove('active');
    contentLive.classList.remove('hidden');
    contentUpload.classList.add('hidden');
  });

  tabUpload.addEventListener('click', () => {
    tabUpload.classList.add('active');
    tabLive.classList.remove('active');
    contentUpload.classList.remove('hidden');
    contentLive.classList.add('hidden');
  });

  // Drag & Drop / File Input Elements
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('file-input');
  const browseBtn = document.getElementById('browse-btn');
  const dropzonePrompt = document.getElementById('dropzone-prompt');
  const previewContainer = document.getElementById('preview-container');
  const uploadPreview = document.getElementById('upload-preview');
  const removePreview = document.getElementById('remove-preview');
  const uploadLoader = document.getElementById('upload-loader');
  let uploading = false;
  let previewUrl;

  // Trigger file selection
  browseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  
  dropzone.addEventListener('click', () => {
    if (previewContainer.classList.contains('hidden')) {
      fileInput.click();
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      handleImageUpload(e.target.files[0]);
    }
  });

  // Drag & Drop events
  ['dragenter', 'dragover'].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropzone.classList.add('dragover');
    }, false);
  });

  ['dragleave', 'drop'].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
    }, false);
  });

  dropzone.addEventListener('drop', (e) => {
    const dt = e.dataTransfer;
    const files = dt.files;
    if (files.length > 0) {
      handleImageUpload(files[0]);
    }
  });

  // Remove preview
  removePreview.addEventListener('click', (e) => {
    e.stopPropagation();
    resetUploadZone();
  });

  function resetUploadZone() {
    if (uploading) return;
    fileInput.value = '';
    uploadPreview.removeAttribute('src');
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    previewContainer.classList.add('hidden');
    dropzonePrompt.classList.remove('hidden');
    uploadLoader.classList.add('hidden');
  }

  // Handle classification upload
  async function handleImageUpload(file) {
    if (uploading) return;
    if (!file.type.startsWith('image/')) {
      alert('Vui lòng tải lên tệp hình ảnh hợp lệ (PNG, JPG, JPEG)!');
      return;
    }

    if (file.size > 12 * 1024 * 1024) {
      alert('Vui lòng chọn ảnh nhỏ hơn hoặc bằng 12 MB.');
      return;
    }
    uploading = true;
    removePreview.disabled = true;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    uploadPreview.src = previewUrl;
    dropzonePrompt.classList.add('hidden');
    previewContainer.classList.remove('hidden');
    uploadLoader.classList.remove('hidden');

    // Prepare FormData
    const formData = new FormData();
    formData.append('image', file);

    try {
      console.log('[Upload Test] Gửi tệp lên server...');
      const response = await fetch('/predict', {
        method: 'POST',
        body: formData
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || `HTTP ${response.status}`);
      }
      console.log('[Upload Test] Kết quả:', data);
      
      // Update UI immediately (WebSocket also broadcasts, but this gives immediate local feedback)
      if (data.success) {
        const formattedPrediction = {
          prediction: data.prediction,
          confidence: Math.round(data.confidence * 100),
          label_vi: data.label_vi,
          timestamp: new Date().toLocaleTimeString('vi-VN')
        };
        updateLatestPrediction(formattedPrediction);
      } else {
        alert(`Lỗi phân loại từ server: ${data.error}`);
      }
    } catch (err) {
      console.error('[Upload Test] Lỗi kết nối hoặc xử lý:', err);
      alert(`Không phân loại được ảnh. ${err.message}`);
    } finally {
      uploading = false;
      removePreview.disabled = false;
      uploadLoader.classList.add('hidden');
    }
  }
}

// ─────────────────────────────────────────────────────────────
// APP BOOTSTRAP
// ─────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initClock();
  initSettingsPanel();
  connectWebSocket();
  initTabsAndUpload();
});
