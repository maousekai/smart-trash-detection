# Checkpoint ResNet-18 và MobileNetV3-Small

Mỗi thư mục có 10 tệp PyTorch, tương ứng với các epoch chẵn từ 2 đến 20. Mỗi tệp có thể dùng độc lập để tiếp tục từ epoch kế tiếp trong cùng lịch huấn luyện 20 epoch. Tệp epoch 20 lưu trạng thái khi kết thúc. Xem [SHA-256](SHA256SUMS) để kiểm tra tính toàn vẹn.

| Mạng | Trạng thái train | Trọng số được chọn trên validation |
|---|---|---|
| ResNet-18 | [resnet18](resnet18) | [resnet18.pt](../ai_server/model/colab/resnet18.pt) |
| MobileNetV3-Small | [mobilenet_v3_small](mobilenet_v3_small) | [mobilenet_v3_small.pt](../ai_server/model/colab/mobilenet_v3_small.pt) |

Trong [Colab](https://colab.research.google.com/drive/11iBevXaRv599544d8Yd0YLvheReupUFv?usp=sharing), chọn `CHE_DO = "resume"`, đặt `EPOCH_GIT = 18` và chọn tên lần chạy mới để chạy tiếp hai epoch cuối. Chế độ `demo` chỉ tải hai tệp trọng số tốt nhất cùng thông tin suy luận, mã nguồn và ảnh minh họa.

Xem [hướng dẫn chuẩn bị dữ liệu và lệnh chạy lại](../ai_server/README.md). Kiểm tra các tệp đã tải trên Linux bằng lệnh sau tại thư mục gốc.

```bash
cd colab_checkpoints
sha256sum -c SHA256SUMS
```
