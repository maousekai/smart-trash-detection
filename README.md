# Smart Trash · Phân loại rác qua ảnh

[**Mở Google Colab**](https://colab.research.google.com/drive/11iBevXaRv599544d8Yd0YLvheReupUFv?usp=sharing) · [Notebook trong Git](SmartTrash.ipynb) · [Kết quả CSV](ai_server/model/colab/comparison.csv) · [Tài liệu huấn luyện](ai_server/README.md)

## Demo trên Google Colab

1. Mở notebook và giữ `CHE_DO = "demo"`. Chọn **Thời gian chạy → Chạy tất cả**.
2. Xem bảng kết quả và dự đoán ảnh mẫu. Ở ô cuối, bấm **Chọn tệp** để tải ảnh của bạn lên Colab. Có thể chạy lại riêng ô này để thử ảnh khác.
3. Notebook nạp riêng trọng số [ResNet-18](ai_server/model/colab/resnet18.pt) và [MobileNetV3-Small](ai_server/model/colab/mobilenet_v3_small.pt) rồi gọi `model.predict()` ngay trong phiên Python. Không cần bật máy chủ hay GPU để demo.

## Kết quả 20 epoch

ResNet-18 là baseline với kết nối tắt. MobileNetV3-Small dùng các khối residual đảo, cơ chế chú ý kênh và Hard-Swish. Cả hai mạng tự xây bằng PyTorch, khởi tạo ngẫu nhiên và dùng chung dữ liệu. **ResNet-18** được chọn theo macro-F1 validation.

| Mạng | Epoch tốt nhất | Đúng trên test | Accuracy test | Macro-F1 test |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | 20 | 922/1.294 | 71,25% | 68,51% |
| MobileNetV3-Small | 15 | 906/1.294 | 70,02% | 67,41% |

![So sánh trên cùng tập test](ai_server/model/colab/comparison.png)

[Đường học](ai_server/model/colab/curves.png) · [Ma trận nhầm lẫn](ai_server/model/colab/confusion.png) · [Phân bố dữ liệu](ai_server/model/colab/balance.png)

## Tái lập thí nghiệm

Ba bộ ảnh Kaggle sau lọc cung cấp 12.917 ảnh. [210 ảnh tự crawl từ Wikimedia Commons](collected/README.md) tạo 1.260 mẫu bổ sung chỉ cho train. Tổng cộng có 11.591 mẫu train, 1.292 ảnh validation và 1.294 ảnh test. Mỗi epoch lấy đều 1.655 lượt mỗi lớp.

Chọn `train` để chạy mới hoặc `resume` để tiếp tục từ [checkpoint](colab_checkpoints) đã lưu mỗi 2 epoch. Chẳng hạn, đặt `EPOCH_GIT = 18` và chọn tên thư mục mới để chạy tiếp hai epoch cuối. Có thể bật `LUU_DRIVE` khi train để giữ tệp sau khi Colab ngắt kết nối.

Chi tiết về tham số, kiểm tra dữ liệu và lệnh chạy cục bộ nằm trong [tài liệu kỹ thuật](ai_server/README.md). Phần web cũ vẫn nằm trong kho mã và không tham gia quy trình Colab. [Giấy phép mã nguồn](LICENSE) · [Giấy phép theo từng ảnh](collected/manifest.csv)
