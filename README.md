# Parallel Computing - Linear System

Đồ án giải hệ tuyến tính đặc SPD bằng Blocked Cholesky, Jacobi và
Conjugate Gradient (CG). Hiện repo có backend CPU tuần tự và OpenMP; backend
CUDA được giữ tắt cho đến giai đoạn triển khai GPU.

## Build và kiểm thử CPU

Yêu cầu: CMake 3.24+, Ninja, compiler C++17 và OpenMP cho preset OpenMP.

```bash
cmake --preset cpu-sequential-release
cmake --build --preset cpu-sequential-release
ctest --preset cpu-sequential-release

cmake --preset cpu-openmp-release
cmake --build --preset cpu-openmp-release
ctest --preset cpu-openmp-release
```

Kiểm tra AddressSanitizer và UndefinedBehaviorSanitizer:

```bash
cmake --preset cpu-openmp-sanitize
cmake --build --preset cpu-openmp-sanitize
ctest --preset cpu-openmp-sanitize
```

Hai preset `cpu-sequential-native-release` và `cpu-openmp-native-release`
bật tối ưu theo CPU đang build cùng tối ưu liên thủ tục. Chỉ dùng chúng để
đối chiếu hiệu năng khi cả hai backend được build bằng cặp preset native trên
cùng máy.

Sau khi hai bản Release đã build, chạy smoke test trên dữ liệu chuẩn hóa:

```bash
scripts/tests/cpu_smoke.sh
```

Smoke test chạy ba bộ giải trên cả backend tuần tự và OpenMP, kiểm tra trạng
thái, phần dư, sai số nghiệm và số vòng lặp. Thời gian in ra chỉ phục vụ chẩn
đoán; đây không phải quy trình benchmark chính thức.

## Benchmark CPU

Runner dùng Python standard library, tự kiểm tra checksum dữ liệu, materialize
ma trận, ghi từng lượt vào JSON Lines, giữ stdout/stderr và có thể tiếp tục sau
khi bị ngắt.

Kiểm tra end-to-end sáu cấu hình trên `n=1024`:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/cpu-lightning-validation.json
```

Khảo sát số luồng và block size trên `n=1024`:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/cpu-lightning-tuning-1024.json
```

Chiến dịch chính dùng ba kích thước, một warm-up và năm lượt đo:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/cpu-lightning-main.json
```

Kết quả chính thức chỉ được tạo khi worktree sạch. Dùng `--resume` để tiếp tục
đúng chiến dịch cũ; runner bỏ qua các `run_id` đã có và không ghi đè kết quả.
Kết quả thử nằm trong `results/scratch/`, còn kết quả từ commit sạch nằm trong
`results/verified/`. Hai thư mục kết quả không được tính là thay đổi mã nguồn khi
runner kiểm tra worktree; các thay đổi ở mọi đường dẫn khác vẫn làm chiến dịch
`verified` bị từ chối. Sau khi chạy, `summary/summary.csv` chứa thống kê từng cấu
hình và `summary/speedup.csv` ghép mỗi cấu hình song song với bản tuần tự tương
ứng để tính speedup từ trung vị.

Kết quả CPU chính thức trên Lightning AI được trình bày trong
[`human-doc/cpu_benchmark.md`](human-doc/cpu_benchmark.md).

## Build và kiểm thử CUDA trên Lightning AI

Source CUDA, preset build, test và runner GPU đã được chuẩn bị. Hai preset
Debug/Release đã build đủ 40/40 target bằng `nvcc` trên Lightning CPU Studio;
runtime GPU vẫn chưa được kiểm chứng. Kế hoạch dùng một L4,
cổng sẵn sàng, ngân sách credit, runbook kiểm thử và benchmark nằm trong
[`human-doc/ke-hoach-gpu-lightning-l4.md`](human-doc/ke-hoach-gpu-lightning-l4.md).
Cấu hình và bằng chứng build compile-only lần lượt nằm tại
[`configs/environments/lightning-l4.json`](configs/environments/lightning-l4.json)
và
[`benchmarks/environments/lightning-cpu-cuda-build-20261219.json`](benchmarks/environments/lightning-cpu-cuda-build-20261219.json).
Tệp cấu hình L4 mang trạng thái `benchmark_completed`. Metadata phần cứng đo
trực tiếp nằm tại
[`benchmarks/environments/lightning-l4-20261219.json`](benchmarks/environments/lightning-l4-20261219.json).
Runtime test, bốn Compute Sanitizer và validation đều đã đạt; cấu hình chiến
dịch chính được khóa từ kết quả tuning trên chính L4.

Chiến dịch chính đã hoàn tất 135/135 lượt đo hợp lệ. Bảng thời gian, speedup,
efficiency OpenMP, biểu đồ, phân tích theo kích thước và kết luận nằm trong
[`human-doc/gpu_benchmark.md`](human-doc/gpu_benchmark.md).

Sau khi preflight L4 đạt, build Debug, chạy CTest và Compute Sanitizer:

```bash
cmake --preset cuda-debug
cmake --build --preset cuda-debug
ctest --preset cuda-debug
scripts/tests/gpu_sanitize.sh
```

Sau đó build Release và chạy validation nhỏ trước tuning:

```bash
cmake --preset cuda-release
cmake --build --preset cuda-release
ctest --preset cuda-release
python3 benchmarks/runner/run.py \
  configs/benchmark/gpu-lightning-validation.json
```

`gpu-lightning-main.json` yêu cầu worktree sạch và runner ghi commit chính xác
vào chiến dịch cùng từng lượt chạy. Cấu hình đã khóa 128 thread/block cho ba
bộ giải, block 32 cho Cholesky và 8 luồng OpenMP trên CPU của Studio L4.

## Chuẩn bị benchmark A100 trên Lightning AI

Một chiến dịch một A100 80 GB được tách khỏi L4 bằng preset, thư mục build,
environment ID và campaign ID riêng. Runbook, ngân sách, cổng kích hoạt và quy
tắc so sánh L4–A100 nằm tại
[`human-doc/ke-hoach-gpu-lightning-a100.md`](human-doc/ke-hoach-gpu-lightning-a100.md).

Build compile-only cho compute capability 8.0:

```bash
cmake --preset cuda-a100-debug
cmake --build --preset cuda-a100-debug
cmake --preset cuda-a100-release
cmake --build --preset cuda-a100-release
```

Sau khi A100 qua preflight, lần lượt dùng ba cấu hình
`gpu-lightning-a100-validation.json`, `gpu-lightning-a100-tuning.json` và
`gpu-lightning-a100-main.json`. Chiến dịch chính giữ tham số launch của L4 để
so sánh phần cứng có kiểm soát; cấu hình tuning tốt hơn, nếu có, phải nằm trong
chiến dịch A100 tối ưu riêng.

Hai preset A100 đã build đủ 40/40 target trên Lightning CPU Studio bằng
`nvcc 12.0.140`; fatbin Release chứa `sm_80`, các test không cần GPU đạt 2/2 và
ba ma trận đã có trong cache persistent. Bằng chứng nằm tại
[`benchmarks/environments/lightning-cpu-a100-build-20261219.json`](benchmarks/environments/lightning-cpu-a100-build-20261219.json).
CTest CUDA, Compute Sanitizer và validation chỉ được chạy sau khi A100 thật qua
preflight.

## Thiết kế và tối ưu OpenMP

Quá trình từ bản OpenMP ban đầu đến cấu trúc hiện tại, điều kiện song song
đúng và các giới hạn còn lại được ghi riêng cho từng thuật toán:

- [`human-doc/openmp-dot-product.md`](human-doc/openmp-dot-product.md)
- [`human-doc/openmp-jacobi.md`](human-doc/openmp-jacobi.md)
- [`human-doc/openmp-cg.md`](human-doc/openmp-cg.md)
- [`human-doc/openmp-cholesky.md`](human-doc/openmp-cholesky.md)

## Thiết kế và tối ưu CUDA

Điều kiện song song đúng, bản CUDA ban đầu, các nút thắt, thay đổi đã cài đặt
và phần còn chờ đo trên L4 được ghi riêng cho từng thuật toán:

- [`human-doc/cuda-dot-product.md`](human-doc/cuda-dot-product.md)
- [`human-doc/cuda-jacobi.md`](human-doc/cuda-jacobi.md)
- [`human-doc/cuda-cg.md`](human-doc/cuda-cg.md)
- [`human-doc/cuda-cholesky.md`](human-doc/cuda-cholesky.md)
