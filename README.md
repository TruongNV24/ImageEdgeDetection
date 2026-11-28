# Phát hiện biên ảnh bằng bộ lọc thông cao Gaussian và Butterworth

Dự án bài tập lớn môn Xử lý ảnh số, tập trung xây dựng và so sánh hai phương pháp phát hiện biên trong miền tần số: bộ lọc thông cao Gaussian và bộ lọc thông cao Butterworth. Các thuật toán sẽ được cài đặt theo từng giai đoạn để có thể giải thích rõ nguyên lý và kết quả.

## Mục tiêu

- Tiếp nhận và tiền xử lý ảnh đầu vào.
- Biến đổi ảnh từ miền không gian sang miền tần số bằng Fourier 2D.
- Cài đặt bộ lọc thông cao Gaussian và Butterworth.
- Hiển thị, so sánh và lưu kết quả xử lý.

## Công nghệ

- Python 3.11 hoặc 3.12
- NumPy: tính toán ma trận, FFT và IFFT
- OpenCV: đọc ảnh và tiền xử lý ảnh
- Matplotlib: hiển thị ảnh và biểu đồ
- Pillow: hỗ trợ xử lý ảnh
- CustomTkinter và Tkinter: giao diện desktop

## Cấu trúc dự án

```text
ImageEdgeDetection/
├── dataset/
├── original/
├── processed/
├── algorithms/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── fourier.py
│   ├── gaussian.py
│   └── butterworth.py
├── results/
│   ├── preprocessing/
│   ├── gaussian/
│   ├── butterworth/
│   └── comparison/
├── ui/
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```

Các module Fourier, Gaussian và Butterworth cung cấp xử lý thuật toán; giao diện
desktop và trình chạy thực nghiệm dùng lại các module này.

## Bộ lọc thông cao Butterworth

Butterworth HPF dùng mặt nạ:

```text
H(u,v) = 1 / (1 + (D0 / D(u,v))^(2n))
```

Trong đó `D(u,v)` là khoảng cách từ tần số `(u,v)` đến tâm phổ, `D0` là tần số cắt dương hữu hạn, và `n` là bậc lọc nguyên dương. Thành phần tần số tại tâm được đặt bằng 0 để tránh phép chia cho 0. Có thể gọi `process_butterworth(image, D0, n)` để nhận `butterworth_mask`, `filtered_spectrum` và `result_image`.

## Chạy thực nghiệm

Chạy toàn bộ thực nghiệm có thể lặp lại bằng:

```powershell
python run_experiments.py
```

Trình chạy dùng chung ảnh xám tiền xử lý 512×512, ghép đáp ứng nửa-gain `R` cho hai bộ lọc, rồi áp dụng cùng pipeline trị tuyệt đối → chuẩn hóa min-max theo từng ảnh sang `uint8` → ngưỡng Otsu. Mặc định có 468 lượt xử lý: so sánh thuật toán tại `R=60`, khảo sát `R=30, 60, 90, 120`, và khảo sát bậc Butterworth `n=1, 2, 4`. CSV kết quả và tổng hợp theo danh mục cùng ảnh so sánh đại diện được lưu trong `results/experiments/`.

## Cài đặt môi trường

Mở Terminal tại thư mục dự án. Ví dụ với PowerShell trên Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu dùng Python 3.12, thay `-3.11` bằng `-3.12`. Nếu PowerShell không cho phép kích hoạt môi trường, có thể chạy lệnh sau trong cửa sổ Terminal hiện tại rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Thoát môi trường ảo khi hoàn tất:

```powershell
deactivate
```

## Kiểm tra cài đặt

Xác nhận phiên bản Python:

```powershell
python --version
```

Kiểm tra các thư viện đã cài:

```powershell
python -c "import numpy, cv2, matplotlib, PIL; print('Các thư viện đã sẵn sàng')"
```

## Chạy giao diện desktop

Từ thư mục gốc của dự án, chạy:

```powershell
python main.py
```

Giao diện hỗ trợ duyệt ảnh trong dataset, chọn ảnh ngoài, xử lý Gaussian,
Butterworth hoặc so sánh cả hai, và xem phổ tần số, đáp ứng, ảnh biên Otsu cùng
các thống kê cho từng thuật toán. Tham số `R` dùng ánh xạ nửa-gain như trình
chạy thực nghiệm; tham số `n` chỉ áp dụng cho Butterworth. Sau khi xử lý, dùng
`Save Results · PNG` để lưu ảnh đầu ra, `Export Statistics · CSV` để xuất các
chỉ số, hoặc `Run Dataset Experiments` để chạy 468 cấu hình trên 36 ảnh. Các
lượt chạy từ GUI được lưu trong thư mục mới dưới
`results/experiments/gui_runs/`, không ghi đè kết quả thực nghiệm hiện có.

## Các giai đoạn phát triển

1. Khởi tạo dự án và môi trường.
2. Xây dựng module tiền xử lý ảnh.
3. Xây dựng module biến đổi Fourier 2D.
4. Cài đặt bộ lọc thông cao Gaussian.
5. Cài đặt bộ lọc thông cao Butterworth.
6. Kết hợp thuật toán và hiển thị kết quả.
7. Thực nghiệm, đánh giá và so sánh.
8. Xây dựng GUI desktop và tích hợp các thuật toán xử lý ảnh.
