# Kế hoạch benchmark tích vô hướng CUDA trên Lightning AI

## 1. Mục tiêu và trạng thái

Mục tiêu là đo bản CUDA của tích vô hướng trên **một GPU**, trước hết trên L4
và chỉ lặp lại trên A100 khi cần so sánh phần cứng. Đây không phải thí nghiệm
multi-GPU và không dùng MPI. Mã, chương trình chạy độc lập, runner, kiểm thử và
cấu hình được chuẩn bị khi GPU còn tắt. Ngày 20/12/2026, toàn bộ cổng runtime
và campaign L4 đã hoàn tất; kết quả nằm trong
[`dot_product_gpu_benchmark.md`](dot_product_gpu_benchmark.md).

L4 là lựa chọn khởi đầu hợp lý: hai vector lớn nhất chiếm tổng cộng 1 GiB ở
host và 1 GiB ở device, cộng một workspace reduction nhỏ, thấp hơn nhiều so
với 24 GiB VRAM đã đo ở phiên L4 trước. A100 dùng cùng ma trận thí nghiệm nhưng
build cho `sm_80`, không dùng lại binary L4 `sm_89`.

## 2. Phạm vi đo đã khóa

| Nội dung | Lựa chọn |
|---|---|
| Kiểu số | FP64 |
| Độ dài vector chính | `2^20`, `2^24`, `2^26` |
| Thread/block | 64, 128, 256, 512 |
| Số lượt | 1 warm-up và 5 measurement mỗi cấu hình |
| Đối chứng | Bản tuần tự chạy trên cùng host GPU, cùng commit |
| GPU | Một L4 hoặc một A100 |
| Kết quả đúng | Tổng tham chiếu số nguyên, sai số tuyệt đối bằng 0 |

Mỗi GPU có 15 cấu hình và 75 measurement chính. Không tính efficiency bằng
`speedup / số CUDA thread`; thread CUDA không tương đương core CPU. Các chỉ số
chính là thời gian reduction trên GPU, thời gian end-to-end, throughput,
speedup so với bản tuần tự cùng máy và tỷ lệ thời gian truyền dữ liệu.

`solve_ms` được đo bằng CUDA event từ lúc bắt đầu reduction đến khi scalar cuối
được đưa về host. `operation_ms` đo trên host từ khi hai vector đã sẵn sàng đến
khi lời gọi CUDA hoàn tất, nên bao gồm cấp phát, H2D, reduction, lấy scalar và
giải phóng bộ nhớ. `allocation_ms` và `h2d_ms` nằm ngoài `solve_ms`.
`scalar_sync_ms` đo thời gian host chờ scalar sau khi reduction đã được đưa vào
stream, nên còn bao gồm thời gian chờ các kernel đang chạy. Bản ghi hiện tại
đặt cùng giá trị này ở `d2h_ms`; hai cột chồng lên nhau và không biểu diễn thời
gian sao chép thuần túy. Không cộng chúng với nhau hoặc cộng vào `solve_ms`.
`total_ms` là phép đo độc lập từ host, gồm cả sinh đầu vào, cấp phát, truyền dữ
liệu, tính toán và kiểm tra kết quả.

## 3. Cổng kiểm tra sau khi GPU sẵn sàng

Thực hiện theo đúng thứ tự và dừng ngay nếu một bước thất bại:

1. Thu metadata GPU, driver, CUDA, CPU, RAM, toolchain, commit và trạng thái
   worktree; lưu một tệp mới trong `benchmarks/environments/`.
2. Xác nhận đúng một GPU: L4 có compute capability 8.9 hoặc A100 có 8.0.
3. Build Debug và Release từ clone sạch đúng commit đã push.
4. Chạy CTest ở cả hai preset.
5. Chạy `memcheck`, `racecheck`, `initcheck`, `synccheck` trên ca `n=1009` để
   kiểm tra cả phần dư không đủ block.
6. Chạy campaign validation gồm `n=17` và `n=2^20`.
7. Chỉ khi toàn bộ cổng trên đạt mới chạy campaign chính.
8. Kiểm tra đủ 75/75 measurement, mọi trạng thái là `success`, log lỗi rỗng,
   lưu checksum và archive trước khi dừng Studio.

## 4. Lệnh cho L4

Thay số dư và mức giá bằng giá đang hiển thị tại thời điểm bật máy:

```bash
python3 benchmarks/runner/capture_gpu_environment.py \
  --output /tmp/lightning-dot-product-l4-<YYYYMMDD>.json \
  --environment-id lightning-dot-product-l4-<YYYYMMDD> \
  --starting-credits <CREDIT_HIEN_TAI> \
  --hourly-rate <CREDIT_MOI_GIO>

cmake --preset cuda-debug
cmake --build --preset cuda-debug --parallel
ctest --preset cuda-debug --output-on-failure
scripts/tests/gpu_sanitize_dot_product.sh

cmake --preset cuda-release
cmake --build --preset cuda-release --parallel
ctest --preset cuda-release --output-on-failure

python3 benchmarks/runner/run_dot_product.py \
  configs/benchmark/dot-product-lightning-l4-validation.json
python3 benchmarks/runner/run_dot_product.py \
  configs/benchmark/dot-product-lightning-l4-main.json
```

## 5. Lệnh cho A100

Các tham số thu metadata phải đổi theo A100:

```bash
python3 benchmarks/runner/capture_gpu_environment.py \
  --output /tmp/lightning-dot-product-a100-<YYYYMMDD>.json \
  --environment-id lightning-dot-product-a100-<YYYYMMDD> \
  --starting-credits <CREDIT_HIEN_TAI> \
  --hourly-rate <CREDIT_MOI_GIO> \
  --expected-gpu-model "NVIDIA A100" \
  --expected-compute-capability 8.0 \
  --cmake-cuda-architectures 80

cmake --preset cuda-a100-debug
cmake --build --preset cuda-a100-debug --parallel
ctest --preset cuda-a100-debug --output-on-failure
scripts/tests/gpu_sanitize_dot_product.sh \
  build/cuda-a100-debug/apps/pls_dot_product

cmake --preset cuda-a100-release
cmake --build --preset cuda-a100-release --parallel
ctest --preset cuda-a100-release --output-on-failure

python3 benchmarks/runner/run_dot_product.py \
  configs/benchmark/dot-product-lightning-a100-validation.json
python3 benchmarks/runner/run_dot_product.py \
  configs/benchmark/dot-product-lightning-a100-main.json
```

## 6. Thời gian và điều kiện dừng

Ước tính chuẩn bị remote, build, CTest và sanitizer mất 5--10 phút; validation
và campaign chính khoảng 3--6 phút; kiểm tra và đồng bộ kết quả khoảng 2--4
phút. Tổng mục tiêu là 10--20 phút nếu không phải cài lại toolchain. Đây là ước
tính để quản lý phiên, chưa phải số liệu benchmark.

Dừng phiên mà không chạy campaign chính nếu sai model GPU, thiếu CUDA hoặc
Compute Sanitizer, worktree bẩn, build/test/sanitizer không đạt, validation có
sai số, hoặc kết quả không ghi đủ metadata. Sau khi tải archive về, đối chiếu
SHA-256 rồi mới dừng Studio.

## 7. Kết quả L4 ngày 20/12/2026

Preflight xác nhận một L4 23.034 MiB, compute capability 8.9. Debug và Release
build đủ 42/42 target, mỗi preset đạt 3/3 CTest. Bốn Compute Sanitizer sạch.
Validation đạt 4/4; campaign chính đạt 75/75 measurement trong 15 cấu hình,
sai số tuyệt đối lớn nhất bằng 0 và không có stderr. Archive tải về khớp
SHA-256 rồi Studio được xác nhận `Stopped`.

64 thread/block có `solve_ms` tốt nhất ở cả ba kích thước. Tại `2^26`, phần
reduction đạt speedup 26,819× và băng thông hiệu dụng 246,0 GB/s so với bản
tuần tự cùng host. Toàn bộ lời gọi CUDA vẫn chậm hơn do mỗi process phải khởi
tạo CUDA context, cấp phát lại và truyền 1 GiB dữ liệu từ host.
