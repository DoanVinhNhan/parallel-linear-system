# Kế hoạch chạy một NVIDIA A100 trên Lightning AI

## 1. Mục tiêu

Phiên A100 dùng đúng mã, FP64, dữ liệu, dung sai và phạm vi đo của chiến dịch
L4 đã kiểm chứng. Mục tiêu chính là so sánh một GPU L4 với một GPU A100, không
phải đo scaling theo số GPU. Mã hiện tại chỉ dùng một GPU và không dùng MPI hay
NCCL.

Hai loại kết quả được tách rõ:

1. **Đối chứng phần cứng:** giữ 128 thread/block cho ba bộ giải và block 32 cho
   Cholesky, giống chiến dịch L4.
2. **Tuning A100:** quét riêng để biết cấu hình tốt nhất của A100. Nếu cấu hình
   này nhanh hơn đối chứng ít nhất 3% tại `n=4096` và không mâu thuẫn tại
   `n=1024`, nó được chạy trong một chiến dịch tối ưu riêng; không ghi đè kết
   quả đối chứng.

## 2. Trạng thái và ngân sách

Theo giao diện Lightning AI được người dùng quan sát ngày 19/12/2026, máy có
một A100 80 GB, 12 CPU logic và giá 2,71 credit/giờ. Số dư trước khi chuẩn bị
là 24,37 credit. Các giá trị này chỉ là dữ liệu lập kế hoạch; preflight phải
đo lại model GPU, VRAM, CPU và người dùng phải xác nhận lại số dư cùng giá ngay
trước lúc chạy.

Giữ 5 credit dự phòng. Ngân sách làm việc là 19,37 credit, tương đương khoảng
7,15 giờ nếu giá không đổi. Mục tiêu vận hành là hoàn tất trong hai giờ, tức
không quá 5,42 credit.

| Pha | Giới hạn dự kiến | Credit ở 2,71/giờ |
|---|---:|---:|
| Khởi động, preflight và reconfigure | 10 phút | 0,45 |
| CTest và Compute Sanitizer | 20 phút | 0,90 |
| Validation và tuning | 20 phút | 0,90 |
| Benchmark chính | 35 phút | 1,58 |
| Đồng bộ kết quả và dừng máy | 15 phút | 0,68 |
| Dự phòng trong giới hạn hai giờ | 20 phút | 0,90 |
| **Tổng trần vận hành** | **120 phút** | **5,42** |

Không dùng thời gian A100 để thiết kế thuật toán, sửa cấu trúc runner hoặc tải
lại dữ liệu từ đầu. Khi chưa qua cổng sẵn sàng thì dừng, không cố chạy tiếp.

## 3. Cổng trước khi bật A100

- [x] Commit chuẩn bị `3c78934` đã nằm trên `origin/main`.
- [x] Preset `cuda-a100-debug` và `cuda-a100-release` build đủ target bằng
  `nvcc` cho `sm_80` trên CPU Studio.
- [x] JSON validation, tuning và main mở đúng số cấu hình: 3, 40 và 27.
- [x] Ba ma trận đã được materialize và kiểm checksum trong persistent cache.
- [ ] Người dùng xác nhận lại số dư, giá A100 và tắt auto-reload credit.
- [x] Clone A100 sạch, chưa có thư mục kết quả A100.

Cổng này chỉ xác nhận compile. CTest CUDA và sanitizer phải chờ A100 thật.
Bằng chứng compile-only nằm tại
`benchmarks/environments/lightning-cpu-a100-build-20261219.json`.

## 4. Cổng sau khi A100 sẵn sàng

Chạy preflight trước mọi binary CUDA. Điều kiện đạt:

- đúng một GPU nhìn thấy được;
- tên GPU chứa `NVIDIA A100`, compute capability `8.0`;
- VRAM và model chính xác được ghi lại; nếu `nvidia-smi` cho biết MIG thì phải
  ghi trạng thái và dừng để quyết định lại nếu chỉ nhận một lát MIG;
- `nvcc`, CMake, Ninja, `g++` và Compute Sanitizer sẵn có;
- source ở commit đã push và worktree sạch;
- số CPU logic đúng với cấu hình OpenMP; nếu khác 12 thì sửa cấu hình main,
  commit và pull trước khi benchmark chính;
- số dư cao hơn 5 credit.

Lệnh ghi metadata, với số dư và giá thay bằng giá trị vừa nhìn thấy:

```bash
python3 benchmarks/runner/capture_gpu_environment.py \
  --output benchmarks/environments/lightning-a100-<YYYYMMDD>.json \
  --environment-id lightning-a100-<YYYYMMDD> \
  --starting-credits 24.37 \
  --hourly-rate 2.71 \
  --expected-gpu-model "NVIDIA A100" \
  --expected-compute-capability 8.0 \
  --cmake-cuda-architectures 80
```

Không đưa GPU UUID, token, SSH key hay toàn bộ biến môi trường vào metadata.

## 5. Build và kiểm thử runtime

Build trên CPU Studio dùng riêng hai thư mục sau, không tái sử dụng binary L4:

```bash
cmake --preset cuda-a100-debug
cmake --build --preset cuda-a100-debug
cmake --preset cuda-a100-release
cmake --build --preset cuda-a100-release
```

Sau khi A100 sẵn sàng, reconfigure để CMake thấy driver hiện tại, rồi chạy:

```bash
cmake --preset cuda-a100-debug
cmake --build --preset cuda-a100-debug
ctest --preset cuda-a100-debug

scripts/tests/gpu_sanitize.sh \
  build/cuda-a100-debug/tests/pls_cuda_tests

cmake --preset cuda-a100-release
cmake --build --preset cuda-a100-release
ctest --preset cuda-a100-release
```

Yêu cầu: Debug và Release đều đạt 3/3 CTest; `memcheck`, `racecheck`,
`initcheck`, `synccheck` không báo lỗi hoặc hazard. Nếu sanitizer mất quá 20
phút, lưu log phần đã chạy và dừng để đánh giá, không bỏ qua im lặng.

## 6. Validation

Validation chỉ có ba cấu hình CUDA trên `n=1024`, mỗi cấu hình một warm-up và
một lượt đo:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/gpu-lightning-a100-validation.json
```

Chỉ đi tiếp nếu 3/3 warm-up và 3/3 lượt đo đạt, mọi solver trả `success`, số
vòng Jacobi/CG phù hợp với L4 và sai số dưới ngưỡng của runner.

## 7. Tuning A100

Tuning quét 64, 128, 256 và 512 thread/block cho Jacobi, CG và Cholesky; với
Cholesky còn quét block thuật toán 16, 32, 64. Hai kích thước là 1024 và 4096,
mỗi cấu hình có một warm-up và ba lượt đo:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/gpu-lightning-a100-tuning.json
```

Có 40 cấu hình, 40 warm-up và 120 lượt đo. Chọn theo trung vị `solve_ms` tại
`n=4096`, sau đó kiểm tra xu hướng ở `n=1024`. Kết quả này là scratch.

Chiến dịch chính đã chuẩn bị vẫn dùng cấu hình L4 để so sánh phần cứng có kiểm
soát. Nếu cấu hình A100 thắng ít nhất 3%, tạo một campaign ID và tệp cấu hình
khác để báo thêm hiệu năng tối ưu của A100.

## 8. Benchmark chính

Tệp `gpu-lightning-a100-main.json` gồm 27 cấu hình: ba thuật toán, ba kích
thước, ba backend; mỗi cấu hình có một warm-up và năm lượt đo. Nó yêu cầu
worktree sạch và runner ghi commit thật vào `campaign.json`.

```bash
git status --short
python3 benchmarks/runner/run.py \
  configs/benchmark/gpu-lightning-a100-main.json
```

Yêu cầu tối thiểu:

- 27/27 warm-up và 135/135 lượt đo đạt;
- 162 `run_id` duy nhất;
- 27 dòng `summary.csv`, 18 dòng `speedup.csv`;
- số vòng và độ đúng khớp giữa ba backend;
- giữ toàn bộ stdout, stderr, metadata, cấu hình và checksum dữ liệu.

CPU và GPU dùng để tính speedup phải ở cùng Studio A100. Khi so L4 với A100,
chỉ đặt cạnh nhau thời gian CUDA tuyệt đối trên cùng dữ liệu; không dùng CPU
L4 làm mẫu số cho GPU A100.

## 9. Đồng bộ kết quả và dừng máy

Kết quả verified phải được tải về:

```text
results/verified/lightning-a100/
└── lightning-a100-80gb/
    └── <commit>/
        └── gpu-lightning-a100-main-v1/
```

Trước khi dừng máy, kiểm tra số tệp, số dòng `raw.jsonl`, SHA-256, báo cáo
validation và log. Sau khi local có đủ bản sao, dừng Studio rồi xác nhận trạng
thái `Stopped`. Ghi số dư cuối nếu API hoặc giao diện cung cấp; nếu không có thì
không suy diễn chi phí thực tế.

## 10. Điều kiện dừng sớm

Dừng A100 và giữ bằng chứng hiện có khi xảy ra một trong các trường hợp:

- preflight không đạt trong 10 phút;
- model, compute capability, VRAM hoặc MIG khác kế hoạch;
- build/runtime test không đạt và không có sửa lỗi nhỏ, rõ ràng;
- validation có lỗi, không hội tụ hoặc sai số vượt ngưỡng;
- runner liên tục thất bại hoặc dữ liệu không khớp checksum;
- số dư còn 5 credit;
- tổng thời gian A100 đạt hai giờ mà chưa có lý do cụ thể để tiếp tục.

## 11. Đầu ra sau phiên

- metadata A100 đo trực tiếp trong `benchmarks/environments/`;
- kết quả validation/tuning trong `results/scratch/`;
- kết quả chính và toàn bộ log trong `results/verified/`;
- bảng so sánh L4–A100 theo thời gian CUDA, speedup giữa GPU và chi phí quan
  sát nếu có đủ số dư đầu/cuối;
- cập nhật README, nhật ký AI và báo cáo GPU;
- commit và push trước khi kết thúc công việc.

## 12. Kết quả thực hiện

Phiên A100 ngày 19/12/2026 đã hoàn tất. Preflight đo đúng một
NVIDIA A100-SXM4 80 GB, compute capability 8.0 và 12 CPU logic. Binary được
reconfigure sạch và build native bằng CUDA 13.0.88; Debug/Release đạt 3/3
CTest, bốn Compute Sanitizer đạt, validation đạt 3/3 và tuning đạt 120/120 lượt
đo.

Chiến dịch đối chứng `gpu-lightning-a100-main-v1` đạt 135/135 lượt đo trên 27
cấu hình. Chiến dịch riêng `gpu-lightning-a100-tuned-v1` đạt 45/45 lượt trên 9
cấu hình. Toàn bộ kết quả verified đã được đồng bộ và Studio được xác nhận
`Stopped`. Kết quả, giới hạn và so sánh L4–A100 nằm trong
[`a100_benchmark.md`](a100_benchmark.md); metadata đo trực tiếp nằm tại
`benchmarks/environments/lightning-a100-20261219.json`.
