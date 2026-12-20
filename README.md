# Parallel Computing - Linear System

Đồ án giải hệ tuyến tính đặc SPD bằng Blocked Cholesky, Jacobi và
Conjugate Gradient (CG). Repo có backend CPU tuần tự, OpenMP, MPI và CUDA.
MPI hiện là bản CPU một tiến trình trên mỗi core; MPI + CUDA chưa được cài đặt.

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

## Build và kiểm thử MPI CPU

Yêu cầu thêm một MPI implementation có `mpicxx` và `mpiexec`, chẳng hạn
OpenMPI. Preset MPI không bật OpenMP để mỗi rank dùng đúng một CPU thread:

```bash
cmake --preset cpu-mpi-debug
cmake --build --preset cpu-mpi-debug
ctest --preset cpu-mpi-debug

cmake --preset cpu-mpi-native-release
cmake --build --preset cpu-mpi-native-release
```

CTest chạy tích vô hướng và ba bộ giải bằng 1, 2, 4 và 8 rank. Ca 8 rank dùng
ma trận 7 hàng để kiểm tra cả rank nhận dải rỗng. CLI chỉ để rank 0
đọc dữ liệu và in đúng một JSON; runner thêm tiền tố `mpiexec`, lưu số rank và
thời gian giao tiếp. Cấu hình validation ban đầu:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-validation.json
```

Build Debug/native Release, CTest 1/2/4/8 rank và smoke 2 rank trên dữ liệu chuẩn
đã đạt ở Lightning CPU Studio miễn phí. Máy này chỉ có 2 core vật lý, nên kết
quả đó xác nhận tính đúng chứ chưa chứng minh scaling. Máy local không có MPI
và không được dùng để chạy thuật toán. Thiết kế từng thuật toán được ghi tại:

- [`human-doc/mpi-dot-product.md`](human-doc/mpi-dot-product.md)
- [`human-doc/mpi-jacobi.md`](human-doc/mpi-jacobi.md)
- [`human-doc/mpi-cg.md`](human-doc/mpi-cg.md)
- [`human-doc/mpi-cholesky.md`](human-doc/mpi-cholesky.md)

Kế hoạch cho Studio Data prep 32 CPU, cổng topology 16/32 core, ngân sách,
validation, pilot, main và phép thử SMT nằm tại
[`human-doc/ke-hoach-mpi-lightning-32.md`](human-doc/ke-hoach-mpi-lightning-32.md).
Preflight được ghi bằng `benchmarks/runner/capture_mpi_environment.py`; chỉ chạy
campaign tương ứng với profile mà script đo được.

Benchmark chính trên 16 core vật lý đã hoàn tất 405/405 lượt đo; phép thử 32
hardware thread được giữ riêng. Bảng thời gian, speedup, efficiency, biểu đồ và
phân tích nằm trong
[`human-doc/mpi_benchmark.md`](human-doc/mpi_benchmark.md).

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

Kết quả CPU cũ trên Studio miễn phí được giữ tại
[`human-doc/cpu_benchmark.md`](human-doc/cpu_benchmark.md). Benchmark OpenMP đã
tối ưu trên 16 core vật lý, gồm bảng size × thread, hai loại speedup,
efficiency, biểu đồ và so sánh trực tiếp với MPI, nằm tại
[`human-doc/openmp_benchmark.md`](human-doc/openmp_benchmark.md).

Benchmark độc lập cho tích vô hướng OpenMP/MPI dùng vector tự sinh, ba kích
thước từ `2^20` đến `2^26` và cùng dải 1--16 core. Chương trình đo, campaign và
phạm vi thời gian được mô tả trong
[`human-doc/ke-hoach-dot-product-lightning-16core.md`](human-doc/ke-hoach-dot-product-lightning-16core.md).
Chiến dịch đã hoàn tất 255/255 measurement; bảng thời gian, speedup,
efficiency và phân tích giới hạn nằm trong
[`human-doc/dot_product_benchmark.md`](human-doc/dot_product_benchmark.md).

Đường chạy tích vô hướng CUDA độc lập đã hoàn tất trên một NVIDIA L4: Debug và
Release đạt 3/3 CTest, bốn Compute Sanitizer sạch, validation 4/4 và campaign
chính 75/75 measurement. Bảng thời gian, hai phạm vi speedup, băng thông hiệu
dụng cùng phân tích chi phí khởi tạo/H2D nằm tại
[`human-doc/dot_product_gpu_benchmark.md`](human-doc/dot_product_gpu_benchmark.md);
runbook nằm tại
[`human-doc/ke-hoach-dot-product-gpu-lightning.md`](human-doc/ke-hoach-dot-product-gpu-lightning.md).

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

## Benchmark A100 trên Lightning AI

Chiến dịch một A100-SXM4 80 GB được tách khỏi L4 bằng preset, thư mục build,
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

Trên A100, hai preset được build lại native bằng CUDA 13.0.88 cho `sm_80`.
Debug/Release đều đạt 3/3 CTest; bốn Compute Sanitizer đạt; validation và tuning
đạt 3/3 cùng 120/120 lượt đo. Chiến dịch đối chứng đạt 135/135 lượt, chiến dịch
tuned riêng đạt 45/45 lượt và Studio đã được dừng sau khi đồng bộ kết quả.

Metadata đo trực tiếp nằm tại
[`benchmarks/environments/lightning-a100-20261219.json`](benchmarks/environments/lightning-a100-20261219.json).
Bảng thời gian, speedup, efficiency, kết quả tuning và so sánh L4–A100 nằm tại
[`human-doc/a100_benchmark.md`](human-doc/a100_benchmark.md).

Gói Lightning Free hiện chỉ cấp một GPU cho mỗi Studio. Dòng “up to 2
concurrent GPUs” cho phép hai Studio một GPU chạy đồng thời, không tạo một job
hai GPU. Vì vậy repo không coi đó là môi trường multi-GPU và không chuẩn bị
campaign MPI + CUDA trên Lightning hiện tại.

## Thiết kế và tối ưu OpenMP

Quá trình từ bản OpenMP ban đầu đến cấu trúc hiện tại, điều kiện song song
đúng và các giới hạn còn lại được ghi riêng cho từng thuật toán:

- [`human-doc/openmp-dot-product.md`](human-doc/openmp-dot-product.md)
- [`human-doc/openmp-jacobi.md`](human-doc/openmp-jacobi.md)
- [`human-doc/openmp-cg.md`](human-doc/openmp-cg.md)
- [`human-doc/openmp-cholesky.md`](human-doc/openmp-cholesky.md)

Chiến dịch scaling OpenMP trên máy Lightning Data prep 16 core vật lý được
khóa tại
[`human-doc/ke-hoach-openmp-lightning-16core.md`](human-doc/ke-hoach-openmp-lightning-16core.md).

## Thiết kế và tối ưu CUDA

Điều kiện song song đúng, bản CUDA ban đầu, các nút thắt, thay đổi đã cài đặt
và phần còn chờ đo trên L4 được ghi riêng cho từng thuật toán:

- [`human-doc/cuda-dot-product.md`](human-doc/cuda-dot-product.md)
- [`human-doc/cuda-jacobi.md`](human-doc/cuda-jacobi.md)
- [`human-doc/cuda-cg.md`](human-doc/cuda-cg.md)
- [`human-doc/cuda-cholesky.md`](human-doc/cuda-cholesky.md)
