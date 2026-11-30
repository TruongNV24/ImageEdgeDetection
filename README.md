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
chạy thực nghiệm; tham số `n` chỉ áp dụng cho Butterworth.

Trong phần `OPTIONAL PREPROCESSING`, chọn một trong ba chế độ:

- `OFF`: chỉ resize/padding và chuyển ảnh xám như pipeline Stage 4 OFF.
- `MANUAL`: giữ các phương pháp và tham số tùy chỉnh gồm Median Blur, Gaussian
  Blur không gian, Bilateral Filter, Brightness + Contrast, Gamma Correction và
  CLAHE.
- `AUTOMATIC`: phân tích ảnh xám nguồn, hiển thị điều kiện, số đo, lý do và tham
  số, rồi áp dụng tối đa một phương pháp được khuyến nghị. Có thể đổi sang
  `MANUAL` hoặc `OFF` để ghi đè.

Lựa chọn tự động là heuristic, không phải phân loại hoàn hảo. Nó dùng ngưỡng
trên độ sáng trung bình, độ lệch chuẩn, ước lượng nhiễu Laplacian-MAD, tỷ lệ
điểm đen/trắng cô lập và mật độ gradient. Quy tắc ưu tiên là: nhiễu
salt-and-pepper → Median Blur; nhiễu có nhiều cạnh → Bilateral Filter; nhiễu
khác → Gaussian Blur; thiếu sáng → Gamma; quá sáng → giảm brightness; tương
phản thấp → CLAHE; nếu không có vấn đề đáng kể → None. Khi nhiều điều kiện
chồng lấp, chỉ áp dụng một phương pháp theo thứ tự này; các điều kiện còn lại
vẫn được ghi nhận nhưng không xử lý thêm. Ảnh xám trước/sau được hiển thị cạnh
nhau. Nút `Compare Preprocessing` so sánh OFF với trạng thái MANUAL hoặc
AUTOMATIC trên cùng ảnh, thuật toán, `R`, `n`.

Các ngưỡng hiện tại để kết quả có thể giải thích và lặp lại: noise estimate
`>= 5.5`, isolated salt/pepper `>= 0.1%`, mật độ gradient cạnh `>= 8%`, độ lệch
chuẩn tương phản `< 32`, thiếu sáng khi mean `< 70` (hoặc `< 100` với ít nhất
35% pixel `<= 40`), quá sáng khi mean `> 190` (hoặc `> 160` với ít nhất 35%
pixel `>= 220`). Tham số tự động là median `3×3`, Gaussian `5×5`, bilateral
diameter `9`/sigma `75`, gamma `0.7`, brightness `-20`/contrast `1.0`, và CLAHE
clip limit `2`/grid `8`. Đây là các heuristic nhẹ để gợi ý, không phải bảo đảm
tối ưu cho mọi loại ảnh.

`Save Results · PNG` lưu các mảng ảnh thực tế theo thư mục
`without_preprocessing/` hoặc `with_preprocessing/<method>_<parameters>/`.
`Export Statistics · CSV` xuất mỗi thuật toán và trạng thái trên một dòng, kèm
cấu hình thực tế, chế độ, khuyến nghị và các số đo phân tích. Ảnh PNG ở chế độ
AUTOMATIC được lưu dưới `automatic/`. Nút `Run Dataset Experiments` chạy 13 cấu
hình bộ lọc trên 36 ảnh; OFF chạy 468 lượt, còn MANUAL/AUTOMATIC chạy thêm trạng
thái OFF để đối chiếu (936 lượt). Trong AUTOMATIC, khuyến nghị được tính riêng
cho từng ảnh. Kết quả mới được lưu trong thư mục con được tạo riêng dưới
`results/experiments/gui_runs/`, không ghi đè kết quả thực nghiệm hiện có. Lệnh
`python run_experiments.py` vẫn chạy baseline 468 lượt như trước.

Các chỉ số giữ nguyên định nghĩa của trình chạy thực nghiệm: thời gian tính cho
bộ lọc và hậu xử lý (không tính bước tiền xử lý), mật độ biên là tỷ lệ pixel
trắng trong ảnh nhị phân Otsu, trung bình trị tuyệt đối và độ lệch chuẩn được
tính từ đáp ứng thô có dấu.

## Các giai đoạn phát triển

1. Khởi tạo dự án và môi trường.
2. Xây dựng module tiền xử lý ảnh.
3. Xây dựng module biến đổi Fourier 2D.
4. Cài đặt bộ lọc thông cao Gaussian.
5. Cài đặt bộ lọc thông cao Butterworth.
6. Kết hợp thuật toán và hiển thị kết quả.
7. Thực nghiệm, đánh giá và so sánh.
8. Xây dựng GUI desktop và tích hợp các thuật toán xử lý ảnh.
