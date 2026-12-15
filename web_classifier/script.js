'use strict';
const byId = id => document.getElementById(id);
const names = {resnet18: 'ResNet-18', mobilenet_v3_small: 'MobileNetV3-Small'};
const format = (v, digits = 1) => (100 * v).toLocaleString('vi-VN', {
  minimumFractionDigits: digits, maximumFractionDigits: digits
}) + '%';

function showModels(models) {
  const cards = byId('cards');
  cards.replaceChildren();
  models.forEach((model, index) => {
    const card = document.createElement('article');
    card.className = 'model';
    card.innerHTML = '<div class="row"><span></span><small></small></div>' +
      '<div class="row score"><strong></strong><span></span></div>' +
      '<div class="track"><div></div></div><small class="info"></small>';
    card.querySelector('span').textContent = names[model.architecture];
    card.querySelector('small').textContent = index ? 'Đối chiếu' : 'Mô hình chính';
    card.querySelector('strong').textContent = model.label_vi || 'Chờ ảnh';
    card.querySelector('.score span').textContent = model.label_vi ? format(model.confidence) : '—';
    card.querySelector('.track div').style.width = (model.confidence || 0) * 100 + '%';
    const level = model.low_confidence ? 'Độ tin cậy thấp' :
      (model.high_confidence ? 'Độ tin cậy cao' : 'Độ tin cậy vừa');
    card.querySelector('.info').textContent = model.label_vi ?
      level + ' · ' + model.inference_ms.toLocaleString('vi-VN') + ' ms' :
      (model.architecture === 'resnet18' ? 'ResNet tự xây với kết nối tắt' : 'MobileNetV3 tự xây với chú ý kênh và Hard-Swish');
    cards.appendChild(card);
  });
}

const input = byId('file-input');
const drop = byId('drop');
const photo = byId('photo');
const message = byId('message');
const originalNote = byId('file-note').textContent;
let url;
let request;
let initial = Object.keys(names).map(architecture => ({architecture}));

function reset() {
  request?.abort();
  request = null;
  if (url) URL.revokeObjectURL(url);
  url = null;
  input.value = '';
  photo.removeAttribute('src');
  byId('clear').hidden = photo.hidden = true;
  byId('prompt').hidden = false;
  byId('file-note').textContent = originalNote;
  message.className = 'note';
  message.textContent = 'Kết quả sẽ hiện khi bạn tải ảnh lên.';
  showModels(initial);
}

async function upload(file) {
  if (!file) return;
  reset();
  const current = new AbortController();
  request = current;
  try {
    if (file.size > 12 * 1024 * 1024) throw Error('Ảnh vượt quá 12 MiB.');
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      throw Error('Hãy chọn ảnh JPG, PNG hoặc WebP.');
    }
    message.textContent = 'Đang phân tích ảnh…';
    byId('clear').hidden = false;
    byId('file-note').textContent = file.name + ' · Nhấn vào ảnh để chọn ảnh khác';
    const form = new FormData();
    form.append('image', file);
    const response = await fetch('/predict', {method: 'POST', body: form, signal: current.signal});
    const data = await response.json();
    if (current !== request) return;
    if (!response.ok) throw Error(data.error || 'Không phân tích được ảnh.');
    url = URL.createObjectURL(file);
    photo.src = url;
    photo.hidden = false;
    byId('prompt').hidden = true;
    showModels(data.models);
    message.textContent = !data.agreement ? 'Hai mô hình dự đoán khác nhau. Hãy thử chụp lại với nền đơn giản.' :
      data.models.some(model => model.low_confidence) ? 'Hai mô hình cùng dự đoán nhưng còn thiếu chắc chắn.' :
      'Cả hai mô hình cùng dự đoán nhóm ' + data.label_vi.toLowerCase() + '.';
  } catch (e) {
    if (current !== request) return;
    reset();
    message.classList.add('error');
    message.textContent = e instanceof TypeError || e instanceof SyntaxError ?
      'Không nhận được kết quả từ máy chủ. Hãy thử lại.' : e.message;
  }
}

byId('clear').onclick = reset;
drop.onclick = () => input.click();
input.onchange = () => upload(input.files[0]);
drop.ondragover = e => { e.preventDefault(); drop.classList.add('active'); };
drop.ondragleave = () => drop.classList.remove('active');
drop.ondrop = e => {
  e.preventDefault();
  drop.classList.remove('active');
  upload(e.dataTransfer.files[0]);
};

const tabs = document.querySelectorAll('[data-chart]');
function chart(tab) {
  tabs.forEach(t => t.setAttribute('aria-pressed', String(t === tab)));
  byId('chart').alt = tab.textContent;
  byId('full-chart').href = byId('chart').src = '/reports/' + tab.dataset.chart + '.png';
}
tabs.forEach(tab => { tab.onclick = () => chart(tab); });

function navigate() {
  const reports = location.hash === '#reports';
  byId('upload').hidden = reports;
  byId('reports').hidden = !reports;
  document.querySelectorAll('nav a').forEach(link => {
    if (link.hash === (reports ? '#reports' : '#upload')) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  if (reports && !byId('chart').hasAttribute('src')) chart(tabs[0]);
}

async function loadMetrics() {
  try {
    const response = await fetch('/api/comparison');
    const data = await response.json();
    initial = data.models.map(({architecture}) => ({architecture}));
    if (!request) showModels(initial);
    byId('description').textContent = 'Hai mô hình được huấn luyện từ đầu và đánh giá trên cùng ' +
      data.samples.toLocaleString('vi-VN') + ' ảnh test.';
    for (const model of data.models) {
      const row = byId('metrics').insertRow();
      const values = [names[model.architecture], model.parameters.toLocaleString('vi-VN'),
        ...['accuracy', 'precision', 'recall', 'f1'].map(key => format(model[key], 2))];
      values.forEach(v => { row.insertCell().textContent = v; });
    }
  } catch {
    byId('description').textContent = 'Không tải được bảng kết quả. Hãy tải lại trang.';
  }
}

reset();
navigate();
window.addEventListener('hashchange', navigate);
loadMetrics();
