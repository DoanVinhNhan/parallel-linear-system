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

## Thiết kế và tối ưu OpenMP

Quá trình từ bản OpenMP ban đầu đến cấu trúc hiện tại, điều kiện song song
đúng và các giới hạn còn lại được ghi riêng cho từng thuật toán:

- [`human-doc/openmp-dot-product.md`](human-doc/openmp-dot-product.md)
- [`human-doc/openmp-jacobi.md`](human-doc/openmp-jacobi.md)
- [`human-doc/openmp-cg.md`](human-doc/openmp-cg.md)
- [`human-doc/openmp-cholesky.md`](human-doc/openmp-cholesky.md)
