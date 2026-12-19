# Kết quả benchmark CPU trên Lightning AI

> Tài liệu này là kết quả cũ trên Studio miễn phí 4 CPU logic tại commit
> `257eb99`. Kết quả OpenMP đã tối ưu trên 16 core vật lý nằm tại
> [`openmp_benchmark.md`](openmp_benchmark.md) và được dùng cho kết luận scaling
> hiện tại.

## Phạm vi

Chiến dịch `cpu-lightning-main-v1` so sánh bản tuần tự và OpenMP của Jacobi,
CG và Blocked Cholesky trên cùng ba ma trận đặc SPD, cùng kiểu `float64`, cùng
ngưỡng đúng và cùng cách đo. Kết quả được chạy từ commit
`257eb9943fa72a9c0273888168215568ce8664ad` (`implement and validate CPU
backends`) trên Lightning AI Studio CPU miễn phí.

Môi trường có 4 CPU logic AMD EPYC 7B13, 15 GiB RAM, Ubuntu 24.04, G++ 13.3,
CMake 3.28.3, Ninja 1.11.1 và OpenMP 4.5. GPU không được bật. Jacobi và
Blocked Cholesky dùng 4 luồng; CG dùng 2 luồng theo kết quả tuning trước đó.
Block size của Cholesky là 64.

Mỗi cấu hình chạy một lượt làm nóng và năm lượt đo. Có 18 cấu hình, 108 bản
ghi gồm 18 lượt làm nóng và 90 lượt đo. Tất cả 90/90 lượt đo được runner và bộ
kiểm tra nghiệm chấp nhận. Không có `run_id` trùng.

## Kết quả

`solve_ms` chỉ tính phần giải thuật. `total_ms` gồm thêm đọc dữ liệu, chuẩn bị
và kiểm tra nghiệm. Các số thời gian trong bảng là trung vị của năm lượt đo;
speedup được tính bằng trung vị tuần tự chia cho trung vị OpenMP của cùng
thuật toán, ma trận và phạm vi đo.

| Thuật toán | n | Luồng OpenMP | Tuần tự solve (ms) | OpenMP solve (ms) | Speedup solve | Speedup total |
|---|---:|---:|---:|---:|---:|---:|
| Jacobi | 1.024 | 4 | 141,447 | 114,947 | 1,231× | 1,230× |
| Jacobi | 4.096 | 4 | 2.518,657 | 1.499,685 | 1,679× | 1,570× |
| Jacobi | 9.604 | 4 | 14.843,765 | 6.916,983 | 2,146× | 2,007× |
| CG | 1.024 | 2 | 31,046 | 16,396 | 1,894× | 1,518× |
| CG | 4.096 | 2 | 552,843 | 281,098 | 1,967× | 1,544× |
| CG | 9.604 | 2 | 3.046,146 | 1.547,259 | 1,969× | 1,477× |
| Blocked Cholesky | 1.024 | 4 | 728,566 | 351,742 | 2,071× | 2,028× |
| Blocked Cholesky | 4.096 | 4 | 46.115,409 | 18.747,252 | 2,460× | 2,431× |
| Blocked Cholesky | 9.604 | 4 | 593.234,772 | 227.952,857 | 2,602× | 2,588× |

Với kích thước lớn nhất, OpenMP rút ngắn phần giải Jacobi khoảng 2,146 lần,
CG khoảng 1,969 lần và Blocked Cholesky khoảng 2,602 lần. Speedup tổng của CG
thấp hơn speedup phần giải vì thời gian đọc ma trận và kiểm tra nghiệm không
được song song hóa trong cấu hình này.

## Độ đúng và giới hạn diễn giải

Mọi lượt đo kết thúc với trạng thái `success`. Phần dư tương đối lớn nhất là
khoảng `9,243e-11`; sai số nghiệm tương đối lớn nhất là khoảng `1,747e-10`.
Jacobi cần 130, 140 và 150 vòng; CG cần 31, 33 và 33 vòng tương ứng với
`n=1024`, `4096` và `9604`. Hai backend cho cùng số vòng trên từng bộ dữ liệu.

Đây là máy CPU miễn phí dùng chung trên nền tảng đám mây nên có nhiễu lịch
chạy. Rõ nhất là Jacobi OpenMP ở `n=1024`, có `solve_ms` từ 37,998 đến
273,250 ms; vì vậy không nên dùng riêng điểm nhỏ này để suy rộng hiệu năng.
Các kết quả ở kích thước lớn ổn định hơn và có thời gian tính toán đủ dài để
giảm ảnh hưởng của chi phí cố định.

## Bằng chứng có thể kiểm tra lại

Toàn bộ cấu hình, metadata môi trường, bản ghi từng lượt, stdout/stderr, bảng
tổng hợp và checksum được lưu tại
`results/verified/lightning-cpu/lightning-cpu-free/257eb9943fa72a9c0273888168215568ce8664ad/cpu-lightning-main-v1/`.

- `raw.jsonl`: 108 bản ghi gốc, SHA-256
  `635b507a33c9b7a1a8aaf3d05515da9030b6e55bdfe419ff4e49155305846454`;
- `summary/summary.csv`: thống kê thời gian của 18 cấu hình;
- `summary/speedup.csv`: chín cặp OpenMP/tuần tự và speedup;
- `summary/validation_report.json`: số lượt hợp lệ và trạng thái runner;
- `logs/`: 216 tệp stdout/stderr, hai tệp cho mỗi lượt;
- `campaign.json`, `environment.json` và `manifest.sha256`: cấu hình, môi
  trường và định danh dữ liệu.

Runner kiểm tra worktree sạch trước khi tạo thư mục chiến dịch; vì vậy
`campaign.json` ghi `source_dirty: false`. Bản runner ở commit trên chụp lại
Git sau khi đã tạo `results/`, nên `environment.json` ghi một mục chưa theo
dõi và `dirty: true`. Đây là chính thư mục kết quả vừa được tạo, không phải
thay đổi mã nguồn. Runner hiện đã được sửa để bỏ `results/` khỏi phép kiểm tra
độ sạch nguồn, đồng thời vẫn từ chối mọi thay đổi ngoài thư mục kết quả.
