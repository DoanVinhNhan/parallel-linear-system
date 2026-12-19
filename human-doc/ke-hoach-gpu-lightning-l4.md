# Kế hoạch triển khai và đo GPU trên Lightning AI L4

## 1. Quyết định sử dụng tài nguyên

Giai đoạn CUDA dùng **một NVIDIA L4 24 GB** trên Lightning AI. Đây là phép
đo một GPU; không dùng MPI, NCCL hoặc nhiều GPU. Mục tiêu scaling là khảo sát
theo kích thước bài toán và cấu hình kernel trên cùng một GPU, không phải tăng
số GPU.

Theo giá Lightning AI hiển thị ngày 19/12/2026, một L4 có giá 0,79 credit/giờ
và tài khoản đang có 25 credit. Nếu giá không đổi, giới hạn lý thuyết là khoảng
31,6 giờ. Kế hoạch giữ lại 5 credit dự phòng, nên ngân sách làm việc tối đa là
20 credit, tương đương khoảng 25,3 giờ L4. Giá và số dư phải được kiểm tra lại
ngay trước khi chuyển máy.

L4 có 24 GB GDDR6, băng thông bộ nhớ công bố 300 GB/s và compute capability
8.9. Bản build cho máy này dùng `CMAKE_CUDA_ARCHITECTURES=89`. Giá trị thực tế
về GPU, driver, CUDA Toolkit, CPU và RAM vẫn phải lấy trực tiếp từ Studio; các
thông số trên chưa phải metadata thực nghiệm.

## 2. Trạng thái hiện tại và quyết định bật GPU

### Trạng thái build ngày 19/12/2026

Source CUDA, CMake, CLI, test và runner đã được dựng. Trên Lightning CPU Studio
miễn phí, CUDA Toolkit 12.0 và GCC 12 đã cấu hình thành công hai preset
`cuda-debug` và `cuda-release`; toàn bộ graph 40 target đã build và 12 target
CUDA bị ảnh hưởng được build lại sau tối ưu. Hai test không cần GPU
(`cpu_algorithms`, `benchmark_runner`) đạt 2/2 ở cả Debug và Release. Binary
Release chứa ba symbol `solve_cuda` và fatbin có `.target sm_89`. Bằng chứng
được lưu trong
`benchmarks/environments/lightning-cpu-cuda-build-20261219.json`.

Ở giai đoạn build-only, máy CPU Studio không có GPU nên chưa thể chạy kernel,
truyền dữ liệu, CUDA event, test số học GPU hoặc Compute Sanitizer. Bằng chứng
build được tạo từ đúng snapshot source chuẩn bị cho commit CUDA. Trạng thái
khi đó là **đã build CUDA, chưa kiểm chứng runtime GPU**; kết quả kích hoạt bên
dưới thay thế trạng thái tạm này.

### Kết quả kích hoạt L4 ngày 19/12/2026

L4 thực tế có 23.034 MiB VRAM, compute capability 8.9 và driver 595.91.07;
Studio cấp 8 CPU logic và khoảng 31,3 GiB RAM. Preflight đạt ở commit
`94f07d6`. Debug và Release đều đạt 3/3 CTest. Compute Sanitizer 2025.3.1.0
không phát hiện lỗi ở `memcheck`, `racecheck`, `initcheck` hoặc `synccheck`.

Validation đạt 3/3 warm-up và 3/3 lượt đo. Tuning đạt 40/40 warm-up và 120/120
lượt đo. Theo trung vị `solve_ms` ở `n=4096`, cấu hình được khóa là 128
thread/block cho Jacobi, CG và Cholesky, cùng block thuật toán 32 cho Cholesky.
OpenMP dùng 8 luồng đúng với số CPU logic của Studio. Chiến dịch chính chưa
chạy ở thời điểm khóa tuning. Sau commit `78f31b8`, chiến dịch chính hoàn tất
27/27 warm-up và 135/135 lượt đo, rồi L4 được dừng sau khi kết quả được đồng bộ.
Báo cáo nằm trong `human-doc/gpu_benchmark.md`.

### Cổng sẵn sàng trước khi bật L4

Chỉ chuyển Studio sang L4 khi tất cả ô sau đã đạt:

- [x] Giao diện CUDA của tích vô hướng, Jacobi, CG và Cholesky đã được viết và
  rà soát.
- [x] CMake có preset Release và Debug CUDA, kiến trúc 89 có thể đổi bằng tham
  số cấu hình.
- [x] CLI nhận `--backend cuda` và xuất các khoảng thời gian GPU riêng biệt.
- [x] Runner nhận backend CUDA, lưu tham số launch và không trộn CPU của máy
  khác vào phép tính speedup.
- [x] Có smoke test nhỏ, test tile dư, dữ liệu lỗi và bộ lệnh Compute Sanitizer.
- [x] Có ba cấu hình `validation`, `tuning` và `main`; tất cả đọc được bằng
  Python và tham chiếu đúng dữ liệu.
- [x] Ma trận `n=1024`, `4096`, `9604` đã có trong persistent storage hoặc có
  thể materialize mà không cần tải lại.
- [x] Source CUDA đã chuẩn bị thành một commit để push trước khi chuyển máy;
  validation và tuning dùng đúng snapshot này. Mã commit của chiến dịch chính
  chỉ được khóa sau khi tuning chọn xong cấu hình.
- [x] Đã ghi số dư 25 credit, giá 0,79 credit/giờ, thời điểm preflight và đặt
  ngưỡng dừng ở 5 credit trong metadata ngày 19/12/2026.

## 3. Phạm vi kỹ thuật đã khóa

| Nội dung | Lựa chọn |
|---|---|
| GPU | 1 NVIDIA L4 |
| Kiểu số | FP64 |
| Dữ liệu chính | Ma trận đặc SPD, lưu theo hàng, cùng bộ CPU |
| Kiến trúc build | `sm_89` thông qua `CMAKE_CUDA_ARCHITECTURES=89` |
| Mã chính | Kernel CUDA do nhóm cài đặt |
| Thư viện NVIDIA | Chỉ dùng làm đối chứng riêng nếu cần, không thay bản chính |
| Fast math | Không dùng `--use_fast_math` |
| Stream ban đầu | Một stream để có thứ tự phụ thuộc rõ ràng |
| Cấp phát | Cấp phát một lần, tái sử dụng trong toàn bộ phép giải |
| Đo kernel | CUDA events trên đúng stream |
| Phạm vi | Một GPU; không MPI, NCCL hoặc multi-GPU |

L4 không phải GPU chuyên cho FP64 như A100. Kết quả phải được ghi đúng tên L4,
không suy rộng thành hiệu năng CUDA nói chung. Nếu sau này đo A100, dùng cùng
commit và cấu hình đã khóa nhưng lưu thành một nhóm môi trường khác.

## 4. Thiết kế CUDA theo từng phần

### 4.1. Hạ tầng dùng chung

Phần dùng chung được làm trước các thuật toán:

- kiểm tra mọi lỗi CUDA và trả về trạng thái có nghĩa;
- lớp quản lý vùng nhớ device theo RAII;
- sao chép host-device và device-host có phép đo riêng;
- bộ đo CUDA event cho `kernel_ms` hoặc `solve_device_ms`;
- cấu hình `threads_per_block`, tile và biến thể reduction được ghi vào kết
  quả, không giấu trong mã;
- giữ ma trận và các vector trên device trong suốt phép giải;
- chỉ đưa nghiệm về host sau khi kết thúc, trừ scalar thật sự cần cho điều
  khiển hội tụ;
- ghi peak device memory và lỗi thiếu bộ nhớ nếu có.

### 4.2. Tích vô hướng

Bản đầu dùng reduction nhiều tầng: mỗi block tạo một tổng cục bộ, sau đó tiếp
tục reduction đến một scalar. Bản hiện tại gộp trong warp bằng shuffle và chỉ
dùng shared memory cho tổng của từng warp. Mã xử lý được kích thước không chia
hết cho block và không giả định số phần tử là lũy thừa của hai.

Tích vô hướng được làm trước vì reduction này còn được dùng cho phần dư Jacobi
và các tích vô hướng của CG. Cấu hình khảo sát ban đầu là 64, 128, 256 và 512
thread/block.

### 4.3. Jacobi

Phương án cơ sở từng ánh xạ một thread vào một hàng. Bản hiện tại dùng một
block hợp tác cho mỗi hàng để các thread đọc liên tiếp dữ liệu row-major và
gộp tổng trong block. Hai vector `x_old` và `x_new` vẫn tách biệt rồi đổi vai
trò sau mỗi vòng. Đây là lựa chọn triển khai CUDA, không phải ràng buộc của
thiết kế PCAM.

Mỗi vòng gồm kernel cập nhật và, tại các mốc `check_every`, phép tính phần dư
cùng reduction. Không được sao chép toàn bộ nghiệm về host ở mỗi vòng. Giữ
cùng dung sai, số vòng tối đa và quy tắc kiểm tra nghiệm như bản CPU.

### 4.4. Conjugate Gradient

Bản hiện tại gồm phép nhân ma trận-vector đặc theo một block cho mỗi hàng, các
kernel cập nhật vector đã gộp và reduction dùng shuffle. Các vector làm việc
nằm trên device. Hai scalar điều phối trong mỗi vòng vẫn được đọc về host;
việc giảm đồng bộ bằng biến thể CG khác chỉ được đánh giá sau khi bản cổ điển
có đối chứng đúng.

Không được thay đổi thứ tự toán học chỉ để giảm số reduction. Phần dư cuối phải
được tính lại từ ma trận và nghiệm gốc, không chỉ dùng phần dư truy hồi.

### 4.5. Blocked Cholesky

Dùng Right-Looking Blocked Cholesky như tài liệu PCAM: một block hợp tác phân
tích block đường chéo, các block giải những hàng panel phía dưới, rồi kernel
tile `16 x 16` dùng shared memory cập nhật ma trận con. Hai phép thế tam giác
được gom từ `2n` kernel còn hai kernel hợp tác. Các pha phụ thuộc nhau; các tile
trong cùng một pha mới được chạy song song.

Phân biệt rõ `block_size` của thuật toán với kích thước CUDA thread block. Tuning
ban đầu thử block thuật toán 16, 32 và 64; cách ánh xạ thread của từng kernel
được lưu riêng. Phải kiểm tra tile cuối không đủ kích thước, ma trận không SPD
và nghiệm sau hai phép thế.

## 5. Trình tự làm việc khi GPU còn tắt

1. [Hoàn thành] Thêm hạ tầng CUDA, preset CMake và giao diện CLI.
2. [Hoàn thành] Cài reduction và tích vô hướng; dùng nó làm nền cho Jacobi và CG.
3. [Hoàn thành] Cài Jacobi, CG, sau đó Blocked Cholesky.
4. [Hoàn thành] Mở rộng runner, schema, metadata và công cụ tổng hợp cho CUDA.
5. [Hoàn thành] Viết unit test có thể rà soát ở mức source và các smoke test sẽ chạy trên
   GPU.
6. [Hoàn thành] Tạo cấu hình validation, tuning và main nhưng chưa chạy.
7. [Hoàn thành] Rà soát đường dẫn dữ liệu, checksum, dung sai, số lượt và thư mục kết quả.
8. [Hoàn thành] Commit, push và kiểm tra worktree sạch trước khi chuyển L4.

Chỉ sau bước 8 mới cần L4. Phần runtime CUDA chưa thể chạy trên máy CPU phải
được ghi đúng là **chưa kiểm chứng**, không được suy từ kết quả build.

## 6. Runbook ngay sau khi bật L4

### 6.1. Mười phút đầu

1. Ghi giờ bắt đầu, số dư và giá đang hiển thị.
2. Thu thập `nvidia-smi -L`, thông tin GPU, UUID đã lược bớt nếu cần, VRAM,
   driver, CUDA runtime, `nvcc`, Compute Sanitizer, CPU, RAM, CMake và Ninja.
3. Xác nhận chỉ có một L4 khả dụng, compute capability 8.9 và CUDA build được
   cho kiến trúc 89.
4. Ghi metadata vào
   `benchmarks/environments/lightning-l4-<YYYYMMDD>.json`.
5. Kiểm tra đúng commit, worktree sạch và dữ liệu đã materialize.

Lệnh thu thập được chuẩn bị sẵn; thay số dư và giá bằng giá trị đang hiển thị
ngay lúc bật máy:

```bash
python3 benchmarks/runner/capture_gpu_environment.py \
  --output benchmarks/environments/lightning-l4-<YYYYMMDD>.json \
  --environment-id lightning-l4-<YYYYMMDD> \
  --starting-credits 25 \
  --hourly-rate 0.79
```

Lệnh trả mã lỗi và vẫn giữ JSON chẩn đoán nếu không thấy đúng một L4, compute
capability không phải 8.9, thiếu công cụ bắt buộc hoặc source không sạch. Tệp
không lưu GPU UUID, token, khóa SSH hoặc biến môi trường ngoài danh sách cho
phép.

Nếu thiếu `nvcc`, driver không tương thích, không đúng L4 hoặc không thấy GPU,
dừng máy trong 10 phút đầu và sửa lại ở CPU Studio.

### 6.2. Build và kiểm tra đúng

Thứ tự chạy bắt buộc:

1. configure và build Debug CUDA có thông tin dòng;
2. unit test và smoke test ở `n=1024`;
3. `compute-sanitizer --tool memcheck`;
4. `compute-sanitizer --tool racecheck` cho kernel dùng shared memory;
5. `compute-sanitizer --tool initcheck`;
6. `compute-sanitizer --tool synccheck`;
7. build Release và chạy validation end-to-end.

Compute Sanitizer chỉ chạy trên ca nhỏ. Không dùng nó để benchmark vì công cụ
làm chương trình chậm đáng kể.

### 6.3. Tuning và chiến dịch chính

Tuning dùng `n=1024` để loại cấu hình kém và `n=4096` để chọn cấu hình đại diện.
Mỗi ứng viên tuning chạy một warm-up và ba lượt đo. Sau khi chốt, cấu hình bị
khóa trước chiến dịch chính.

Chiến dịch chính dùng ba kích thước `1024`, `4096`, `9604`, một warm-up và năm
lượt đo cho mỗi cấu hình. Các bản CPU tuần tự, OpenMP và CUDA dùng để tính
speedup phải được chạy trong chính máy L4 Studio, trên cùng commit, compiler,
dữ liệu và quy tắc đo. Kết quả CPU Free đã có chỉ dùng làm tham khảo, không làm
mẫu số cho speedup GPU.

## 7. Các khoảng thời gian và chỉ số phải lưu

Mỗi lượt CUDA lưu ít nhất:

- `allocation_ms`;
- `h2d_ms`;
- `solve_device_ms` đo bằng CUDA events;
- `scalar_sync_ms` nếu có;
- `d2h_ms`;
- `validation_ms`;
- `total_ms` đo từ host;
- số iteration, trạng thái hội tụ, phần dư tương đối và sai số nghiệm;
- kích thước bài toán, block thuật toán, thread block, grid và biến thể kernel;
- lượng bộ nhớ device lớn nhất nếu đo được.

Hai phép so sánh chính:

- **speedup phần giải:** thời gian `solve_ms` của CPU tuần tự chia cho
  `solve_device_ms` của CUDA;
- **speedup end-to-end:** thời gian từ dữ liệu đã nằm trong RAM host đến nghiệm
  đã trở lại RAM host, bao gồm truyền dữ liệu nhưng không gồm đọc file.

Không tính “GPU efficiency = speedup / số CUDA thread”. Số thread CUDA không
tương đương số lõi CPU và thay đổi theo grid. Với một GPU, báo cáo scaling theo
kích thước, throughput, băng thông hiệu dụng khi phù hợp và tỷ lệ thời gian cho
truyền dữ liệu, kernel, reduction cùng đồng bộ.

## 8. Ngân sách credit và điều kiện dừng

| Hạng mục trên L4 | Ngân sách thời gian | Ngân sách ở 0,79 credit/giờ |
|---|---:|---:|
| Xác nhận môi trường, metadata, build đầu | 0,5 giờ | 0,40 credit |
| Test đúng và Compute Sanitizer | 2,0 giờ | 1,58 credit |
| Sửa lỗi GPU nhỏ, build lại | 2,0 giờ | 1,58 credit |
| Tuning | 3,0 giờ | 2,37 credit |
| CPU đối chứng và benchmark chính | 5,0 giờ | 3,95 credit |
| Profiling có chọn lọc | 1,5 giờ | 1,19 credit |
| Chạy bù | 2,0 giờ | 1,58 credit |
| **Tổng dự kiến** | **16,0 giờ** | **12,64 credit** |

Đây là hạn mức, không phải số đo thời gian. Phần chưa dùng không cần tiêu hết.
Giữ 5 credit tuyệt đối; khoảng còn lại là dự phòng cho sai số ước lượng hoặc
một lượt chạy A100/L4 bổ sung sau này.

Dừng L4 và quay về CPU Studio khi xảy ra một trong các trường hợp:

- không qua preflight trong 10 phút;
- lỗi build hạ tầng chưa xác định được sau 20 phút;
- test đúng hoặc sanitizer thất bại và cần sửa nhiều hơn một lỗi cục bộ;
- benchmark tạo kết quả không hợp lệ hoặc cấu hình chưa khóa;
- còn 5 credit;
- kết thúc một pha mà pha tiếp theo chưa sẵn sàng.

Sau mỗi pha, đồng bộ log và kết quả về persistent storage. Không để L4 chạy khi
đang đọc tài liệu, sửa phần lớn mã, viết báo cáo hoặc chờ quyết định.

## 9. Tổ chức kết quả

```text
benchmarks/environments/
└── lightning-l4-<YYYYMMDD>.json

results/scratch/lightning-gpu/
└── <environment>/<commit>/<validation-or-tuning>/

results/verified/lightning-gpu/
└── <environment>/<commit>/<main-campaign>/
```

Metadata môi trường là dữ liệu đo sau khi bật L4. Tệp cấu hình dự kiến nằm ở
`configs/environments/lightning-l4.json`; không được đổi các giá trị dự kiến
thành “đã đo” trước khi chạy lệnh thu thập trực tiếp.

## 10. Tài liệu kỹ thuật đối chiếu

- NVIDIA, [CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus)
  — L4 thuộc compute capability 8.9.
- NVIDIA, [L4 Tensor Core GPU](https://www.nvidia.com/en-us/data-center/l4/)
  — 24 GB GDDR6 và băng thông công bố 300 GB/s.
- NVIDIA, [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/)
  — phạm vi của `memcheck`, `racecheck`, `initcheck`, `synccheck`.
- NVIDIA, [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
  — đo thời gian bất đồng bộ và CUDA events.
- CMake, [`CMAKE_CUDA_ARCHITECTURES`](https://cmake.org/cmake/help/latest/variable/CMAKE_CUDA_ARCHITECTURES.html)
  — khóa kiến trúc CUDA thay vì phụ thuộc giá trị mặc định của compiler.
- Lightning AI, [GPU pricing](https://platform.lightning.ai/pricing) — giá phải
  được kiểm tra lại trước mỗi phiên vì có thể thay đổi.
