# Smart Trash · Phân loại rác qua ảnh

Chọn hoặc kéo một ảnh vào trình duyệt để xem dự đoán của **MiniVGG** và **ShuffleNetV2 ×0.5**. Cả hai CNN được huấn luyện từ đầu trên cùng 7 nhóm rác. Web hiển thị nhãn, độ tin cậy và thời gian xử lý của từng mô hình.

## Chạy web

Dùng Python 3.12 tại thư mục gốc repo. Hai checkpoint đã có trong [ai_server/model/scratch](ai_server/model/scratch), nên có thể demo ngay sau khi cài thư viện.

```bash
python -m venv .venv
# PowerShell trên Windows
.\.venv\Scripts\Activate.ps1
# Trên Linux hoặc macOS, dùng source .venv/bin/activate
python -m pip install -r ai_server/requirements-web.txt
python ai_server/app.py
```

Mở [localhost:5000](http://localhost:5000). Trong **Nhận diện**, chọn một ảnh JPG, PNG hoặc WebP. Trong **So sánh mô hình**, xem bảng chỉ số, ma trận nhầm lẫn, đường học, cân bằng dữ liệu và tải CSV. Ứng dụng xử lý ảnh theo từng yêu cầu và không lưu lịch sử ảnh.

| Mô hình | Accuracy test | Macro-F1 test |
| --- | ---: | ---: |
| MiniVGG tự xây | 66,85% | 65,59% |
| ShuffleNetV2 ×0.5 từ TorchVision | 58,35% | 56,75% |

[Hướng dẫn huấn luyện, gọi model.predict và đọc báo cáo](ai_server/README.md) · [Bảng so sánh](ai_server/model/scratch/comparison.csv) · [Giấy phép MIT](LICENSE)

Giao diện web nằm trong `web_classifier/`. Mã dashboard IoT cũ được giữ riêng trong `web_dashboard/` và `ai_server/iot_app.py`. Đường chạy mặc định chỉ phục vụ phân loại ảnh.
