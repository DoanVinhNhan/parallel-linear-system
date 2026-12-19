# Kế hoạch dựng nền tảng thực thi và benchmark

## 1. Mục đích

Tài liệu này mô tả kế hoạch dựng phần nền tảng cho đồ án giải hệ tuyến
tính song song. Nền tảng phải phục vụ bài tích vô hướng và ba bộ giải
Blocked Cholesky, Jacobi, Conjugate Gradient (CG), mỗi bài có bản CPU tuần
tự, bản CPU OpenMP và bản CUDA.

### Trạng thái cập nhật ngày 18/12/2026

Sau khi kế hoạch ban đầu được viết, nhóm đã chốt thêm OpenMP vào phạm vi
chính và không thực hiện MPI. Trên Lightning AI CPU, bản tuần tự và OpenMP
của tích vô hướng cùng ba bộ giải đã build, qua unit test, sanitizer, smoke
test và chiến dịch tuning `n=1024`. Runner JSON Lines, cơ chế resume, log,
schema và tổng hợp kết quả đã hoạt động. CUDA và PCAM tích vô hướng vẫn là
các bước sau; số liệu tuning hiện chỉ là kết quả thử trong worktree chưa
commit, không phải benchmark chính thức.

Kế hoạch GPU hiện tại đã chuyển từ lộ trình T4/A100 ban đầu sang một NVIDIA
L4 trên Lightning AI. Cổng sẵn sàng, ngân sách credit, trình tự triển khai,
kiểm thử và benchmark được khóa trong
[`ke-hoach-gpu-lightning-l4.md`](ke-hoach-gpu-lightning-l4.md). Tài liệu này
giữ vai trò kiến trúc nền tảng; khi có khác biệt về GPU, tài liệu L4 là bản áp
dụng cho chiến dịch sắp tới.

Mục tiêu của giai đoạn này không phải là cài đặt thuật toán. Khi giai đoạn
này kết thúc, kho mã chưa cần có Cholesky, Jacobi hoặc CG hoàn chỉnh nhưng
phải đạt được các khả năng sau:

- build được bản CPU trên máy không có CUDA;
- build được bản CUDA cho NVIDIA T4 và A100;
- đọc được cùng một đầu vào đã chuẩn hóa từ `data/`;
- biểu diễn bài toán, cấu hình và kết quả theo một giao diện chung;
- tính được phần dư, sai số và phát hiện kết quả không hợp lệ;
- đo được các khoảng thời gian CPU và GPU theo cùng quy ước;
- ghi được thông tin môi trường và một bản ghi JSON Lines hợp lệ;
- chạy được kiểm thử nền tảng bằng một lệnh;
- lưu riêng kết quả Kaggle, Lightning AI và RunPod để có thể đối chiếu và
  rút kinh nghiệm cho lần chạy sau.

PCAM của bài tích vô hướng được thực hiện sau giai đoạn nền tảng. Tuy vậy,
PCAM phải hoàn thành trước khi chốt thiết kế và tối ưu bản CUDA của bài tích
vô hướng.

## 2. Phạm vi

### 2.1. Nội dung thuộc giai đoạn này

- Kiểm tra và ghi lại môi trường phát triển, biên dịch và thực thi.
- Hoàn thiện CMake cho CPU và CUDA.
- Định nghĩa các kiểu dữ liệu và trạng thái dùng chung.
- Đọc ma trận, vector và nghiệm tham chiếu đã chuẩn hóa.
- Tính các chỉ số kiểm tra nghiệm.
- Đo thời gian CPU/GPU và quản lý lỗi CUDA.
- Tạo chương trình dòng lệnh tối thiểu để kiểm tra dữ liệu và hạ tầng.
- Tạo runner benchmark, lược đồ bản ghi và công cụ tổng hợp cơ bản.
- Tạo kiểm thử đơn vị, tích hợp và smoke test cho phần nền tảng.
- Chạy thử toàn bộ quy trình trên Kaggle trước khi chuyển sang dịch vụ khác.

### 2.2. Nội dung chưa thực hiện trong giai đoạn này

- PCAM và mã CPU/CUDA của bài tích vô hướng.
- Mã CUDA của Blocked Cholesky, Jacobi và CG.
- Tối ưu kernel hoặc lựa chọn cấu hình tốt nhất.
- Benchmark chính thức và kết luận hiệu năng.
- MPI, sparse, matrix-free và tiền điều kiện.
- Triển khai đa GPU. Hai T4 của Kaggle chưa được xem là một thiết bị duy
  nhất và không được dùng đồng thời trong bộ đo một GPU.

## 3. Các quyết định nền tảng

### 3.1. Đề xuất chốt ngay

| Nội dung | Lựa chọn đề xuất | Lý do |
|---|---|---|
| Ngôn ngữ | C++17 và CUDA C++17 | Đủ cho cấu trúc dữ liệu, RAII và CUDA hiện dùng |
| Hệ thống build | CMake và Ninja | Chạy được trên máy cá nhân và các dịch vụ đám mây |
| Kiểu số chính | FP64 | Phù hợp kiểm tra nghiệm của hệ tuyến tính và dữ liệu hiện có |
| CPU đối chứng | Bản tuần tự một luồng | Làm mốc cho cả OpenMP và CUDA |
| CPU song song | OpenMP | Đánh giá song song bộ nhớ chung trước CUDA |
| GPU chính | Một GPU | Tránh trộn benchmark một GPU và đa GPU |
| Kiến trúc CUDA | `sm_75` cho T4, `sm_80` cho A100 | Sinh mã đúng cho hai GPU dự kiến sử dụng |
| Tối ưu số học | Không dùng `--use_fast_math` | Tránh thay đổi ngữ nghĩa số của benchmark FP64 |
| Điều phối benchmark | Python | Dễ đọc manifest, gọi tiến trình và quản lý kết quả |
| Phần tính toán | C++/CUDA | Phù hợp mục tiêu môn học và phép đo hiệu năng |
| Định dạng kết quả thô | JSON Lines | Mỗi lượt là một bản ghi độc lập, dễ nối thêm và phục hồi sau lỗi |

Phiên bản CUDA cụ thể chưa cần khóa cứng trong mã nguồn. Script kiểm tra môi
trường phải xác nhận phiên bản thực tế và CMake phải dừng với thông báo rõ
nếu compiler không hỗ trợ kiến trúc được yêu cầu. Mốc ban đầu đề xuất là
CMake 3.24 trở lên và một CUDA Toolkit còn hỗ trợ `sm_75` cùng `sm_80`.

### 3.2. Các quyết định phải khóa trước khi viết bộ giải

- Dùng kernel tự viết đến mức nào; có cho phép cuBLAS/cuSOLVER trong bản
  chính hoặc chỉ dùng làm đối chứng hay không.
- Chuẩn phần dư dùng để dừng Jacobi và CG.
- Dung sai, ngưỡng sai số và số vòng lặp tối đa.
- Phạm vi chính xác của `total_ms` và cách xử lý I/O lặp lại.
- Danh sách tile, `threads_per_block`, `check_every` và biến thể reduction.
- Chính sách dùng pinned memory, stream và cấp phát lặp lại.
- Có chạy thêm FP32 như một thí nghiệm phụ hay không.

Các giá trị này phải nằm trong tệp cấu hình và bản ghi kết quả, không được
ẩn trong mã nguồn.

## 4. Các môi trường mục tiêu

### 4.1. Máy phát triển hiện tại

Máy hiện tại dùng để viết tài liệu, chuẩn bị dữ liệu và build CPU. Cấu hình
CPU-only không được gọi `find_package(CUDAToolkit)` hoặc yêu cầu `nvcc`.
Nhờ đó phần dùng chung và kiểm thử CPU vẫn chạy được trên macOS hoặc một
máy không có GPU NVIDIA.

### 4.2. Kaggle T4 x2

Kaggle là tầng thử đầu tiên vì miễn phí và đã có sẵn CUDA. Bộ đo chính chỉ
dùng một T4, ví dụ đặt `CUDA_VISIBLE_DEVICES=0`. T4 thứ hai không chạy công
việc khác trong thời gian đo để tránh tranh chấp CPU, RAM, I/O và tài nguyên
hệ thống.

Vai trò của Kaggle:

- xác nhận build CUDA cho `sm_75`;
- phát hiện lỗi driver, runtime, đường dẫn dữ liệu và script;
- chạy toàn bộ kiểm thử đúng;
- đo thử để ước lượng thời gian;
- kiểm tra runner có thể tiếp tục sau lỗi;
- tạo bộ kết quả sơ bộ trước khi sử dụng tài nguyên A100.

### 4.3. Lightning AI A100

Lightning AI là tầng A100 ưu tiên nếu tài khoản còn credit miễn phí. Mỗi
chiến dịch phải ghi rõ A100 40 GB hay 80 GB, dạng PCIe hay SXM, có bật MIG
hay không và giới hạn thời gian phiên.

Vai trò của Lightning AI:

- xác nhận build cho `sm_80`;
- kiểm tra cùng một commit và cấu hình có chạy được trên A100;
- chạy benchmark chính nếu thời lượng phiên và credit đủ;
- đánh giá độ ổn định trước khi trả phí ở nền tảng khác.

### 4.4. RunPod A100

RunPod là tầng trả phí cuối cùng. Chỉ sử dụng sau khi mã, dữ liệu, runner và
cấu hình đã qua Kaggle, đồng thời đã thử Lightning AI nếu có tài nguyên.

Vai trò của RunPod:

- chạy chiến dịch chính thức trên một cấu hình A100 đã chọn;
- chạy bù các cấu hình thất bại hoặc thiếu thời gian ở Lightning AI;
- giữ môi trường ổn định trong khoảng thuê đã dự toán;
- tránh dùng thời gian trả phí để sửa lỗi build hoặc dữ liệu.

### 4.5. Nguyên tắc so sánh nhiều môi trường

- CPU và GPU dùng để tính một speedup phải chạy trong cùng môi trường.
- Không lấy thời gian CPU Kaggle chia cho thời gian GPU RunPod.
- Kết quả T4 và A100 nằm ở các nhóm riêng.
- Cùng một phép đối chiếu phải dùng cùng commit, checksum dữ liệu, kiểu số,
  dung sai, cấu hình thuật toán, số warm-up và số lượt đo.
- Thời gian tuyệt đối giữa hai dịch vụ có thể đặt cạnh nhau, nhưng phải kèm
  toàn bộ thông tin CPU/GPU và không diễn giải thành ảnh hưởng riêng của GPU
  nếu CPU, driver hoặc thư viện cũng thay đổi.

## 5. Kiến trúc tổng thể

```text
Manifest dữ liệu + cấu hình thí nghiệm
                  |
                  v
        Python benchmark runner
        |         |          |
        |         |          +-- ghi môi trường và log
        |         +------------- quản lý warm-up/lượt đo
        +----------------------- gọi chương trình C++/CUDA
                                  |
                                  v
                     I/O + core + backend
                                  |
                                  v
                     nghiệm + chỉ số + thời gian
                                  |
                                  v
                            JSON Lines
```

Python chịu trách nhiệm điều phối; C++/CUDA chịu trách nhiệm thực thi và đo
phần tính toán. Việc phân tách này giúp C++ không cần phân tích toàn bộ
manifest JSON, đồng thời runner có thể thay đổi chiến dịch mà không biên
dịch lại chương trình.

## 6. Bố cục tệp dự kiến

Cấu trúc hiện có được giữ nguyên và điền nội dung dần. Backend `openmp/` đã
được thêm sau khi nhóm chốt phạm vi; không tạo `mpi/`. Các backend vẫn nằm
ngang hàng và dùng chung giao diện thuật toán.

```text
parallel-linear-system/
├── CMakeLists.txt
├── CMakePresets.json
├── cmake/
│   ├── modules/
│   │   ├── CompilerWarnings.cmake
│   │   ├── Sanitizers.cmake
│   │   └── CudaArchitecture.cmake
│   └── toolchains/
├── include/pls/
│   ├── core/
│   │   ├── problem.hpp
│   │   ├── solve_config.hpp
│   │   ├── solve_result.hpp
│   │   └── status.hpp
│   └── common/
│       ├── io/
│       ├── metrics/
│       ├── timing/
│       └── validation/
├── src/
│   ├── core/
│   └── common/
│       ├── backends/cpu/
│       ├── backends/cuda/
│       ├── io/
│       ├── metrics/
│       ├── timing/
│       └── validation/
├── apps/
│   ├── generate_data/
│   ├── inspect_data/
│   ├── solve/
│   └── benchmark/
├── configs/
│   ├── backends/
│   ├── benchmark/
│   ├── correctness/
│   └── environments/
├── benchmarks/
│   ├── environments/
│   ├── experiments/
│   ├── runner/
│   │   ├── run.py
│   │   ├── capture_environment.py
│   │   └── aggregate.py
│   └── schemas/
│       ├── environment.schema.json
│       └── run.schema.json
├── scripts/
│   ├── build/
│   │   ├── configure.sh
│   │   └── build.sh
│   └── tests/
│       └── smoke.sh
└── tests/
    ├── helpers/
    ├── unit/
    ├── integration/
    ├── edge_cases/
    └── regression/
```

Tên tệp cuối cùng có thể điều chỉnh khi triển khai, nhưng trách nhiệm của
từng khu vực không được trộn lẫn.

## 7. Hệ thống build

### 7.1. Các target nền tảng

- `pls_core`: kiểu dữ liệu, cấu hình, trạng thái và kết quả; chỉ dùng C++.
- `pls_common`: I/O, chỉ số, kiểm tra nghiệm và đo thời gian CPU.
- `pls_cuda_common`: quản lý lỗi, tài nguyên, event và thông tin thiết bị;
  chỉ tạo khi bật CUDA.
- `pls_inspect_data`: đọc một bộ dữ liệu và in thông tin kiểm tra; mã nguồn
  đặt trong `apps/inspect_data/`.
- `pls_solve`: điểm vào cho một lần giải; thuật toán được nối vào sau.
- `pls_benchmark`: điểm vào cho một cấu hình benchmark; thuật toán được nối
  vào sau.

Mỗi thuật toán sau này tạo target dùng chung và target cho từng backend,
không thêm mã thuật toán trực tiếp vào `pls_common`.

### 7.2. Các tùy chọn CMake

Tên đề xuất:

| Tùy chọn | Mặc định | Ý nghĩa |
|---|---:|---|
| `PLS_ENABLE_OPENMP` | `ON` | Bật backend CPU OpenMP |
| `PLS_ENABLE_CUDA` | `OFF` | Bật backend CUDA |
| `PLS_BUILD_TESTS` | `ON` | Tạo kiểm thử CTest |
| `PLS_BUILD_APPS` | `ON` | Tạo chương trình dòng lệnh |
| `PLS_BUILD_BENCHMARKS` | `ON` | Tạo ứng dụng và runner benchmark |
| `PLS_ENABLE_SANITIZERS` | `OFF` | Bật sanitizer cho CPU Debug |
| `PLS_WARNINGS_AS_ERRORS` | `OFF` | Dùng khi kiểm tra CI, tránh cản môi trường lạ |

`CMAKE_CUDA_ARCHITECTURES` phải được truyền từ preset hoặc dòng lệnh, không
được âm thầm dùng kiến trúc của máy build. Preset dự kiến:

- `cpu-sequential-release`;
- `cpu-openmp-release`;
- `cpu-openmp-debug` và `cpu-openmp-sanitize`;
- `cuda-t4-debug` và `cuda-t4-release`, kiến trúc 75;
- `cuda-a100-debug` và `cuda-a100-release`, kiến trúc 80.

Một binary chứa cả `sm_75` và `sm_80` có thể dùng để kiểm tra tính di động,
nhưng benchmark chính nên build đúng kiến trúc của môi trường đang đo.

### 7.3. Cờ biên dịch

- Debug: có ký hiệu gỡ lỗi, chưa tối ưu hoặc tối ưu thấp.
- Release: `-O3` và `NDEBUG`.
- Cảnh báo C++: mức cao nhưng tách theo GCC, Clang và MSVC nếu cần.
- Sanitizer chỉ dùng cho bản CPU Debug.
- Không dùng sanitizer hoặc công cụ profiling trong lượt đo chính.
- Không dùng `--use_fast_math` trong cấu hình chính.
- Lưu compiler, phiên bản và toàn bộ cờ build vào mô tả môi trường.

### 7.4. Lệnh sử dụng dự kiến

```bash
cmake --preset cpu-sequential-release
cmake --build --preset cpu-sequential-release
ctest --preset cpu-sequential-release --output-on-failure

cmake --preset cpu-openmp-release
cmake --build --preset cpu-openmp-release
ctest --preset cpu-openmp-release --output-on-failure

cmake --preset cuda-t4-release
cmake --build --preset cuda-t4-release
ctest --preset cuda-t4-release --output-on-failure
```

Các lệnh này là giao diện dự kiến; chúng chỉ được đưa vào README chính sau
khi đã chạy thành công trên môi trường tương ứng.

## 8. Mô hình dữ liệu trong C++

### 8.1. Đối tượng bài toán

Một bài toán dùng chung cần chứa hoặc tham chiếu đến:

```text
LinearProblem
├── A: ma trận đặc theo hàng
├── b: vế phải
├── x0: nghiệm khởi tạo
├── x_ref: nghiệm tham chiếu
├── n: kích thước
├── dtype
└── dataset_id
```

Dữ liệu sở hữu bộ nhớ và view không sở hữu bộ nhớ phải được phân biệt trong
tên kiểu để tránh giải phóng hai lần hoặc giữ con trỏ không còn hợp lệ.

### 8.2. Cấu hình giải

`SolveConfig` chứa những trường áp dụng chung:

- bộ giải và backend;
- kiểu số;
- chuẩn và ngưỡng dừng;
- số vòng tối đa;
- tần suất kiểm tra;
- tile hoặc số luồng mỗi block nếu áp dụng;
- biến thể reduction và quản lý buffer;
- số GPU và chỉ số thiết bị;
- seed nếu có bước sinh ngẫu nhiên.

Trường không áp dụng được ghi `null` trong kết quả, không gán một giá trị
giả như 0.

### 8.3. Kết quả giải

`SolveResult` tối thiểu gồm:

- `status`;
- `stop_reason`;
- `iterations` và `checks`;
- nghiệm hoặc vị trí lưu nghiệm;
- phần dư và sai số;
- thời gian từng pha;
- số lần reduction, đồng bộ và sao chép;
- bộ nhớ thiết bị đỉnh nếu đo được;
- mã lỗi backend và thông báo ngắn.

Các trạng thái cần phân biệt ít nhất:

- thành công và đạt chuẩn;
- hoàn thành nhưng chưa đạt chuẩn;
- chạm giới hạn vòng lặp;
- đầu vào không hợp lệ;
- ma trận không đáp ứng điều kiện thuật toán;
- lỗi số học, gồm `NaN`, `Inf` hoặc phép chia không hợp lệ;
- lỗi cấp phát;
- lỗi CPU hoặc CUDA runtime;
- lỗi nội bộ của runner.

## 9. Đọc và kiểm tra dữ liệu

### 9.1. Đầu vào chuẩn

Mỗi gói dữ liệu hiện có gồm:

- `A.f64le.bin.gz`;
- `b.f64le.bin`;
- `x_ref.f64le.bin`;
- `x0.f64le.bin`;
- `metadata.json`.

Script Python hiện có chịu trách nhiệm xác minh checksum và materialize ma
trận vào `data/cache/`. Chương trình C++ đọc tệp ma trận không nén để phần
giải nén không lẫn vào `solve_ms`.

### 9.2. Trách nhiệm của loader C++

- Nhận `n` và đường dẫn đã được runner giải quyết.
- Kiểm tra `n > 0` và phép nhân kích thước không tràn số.
- Xác nhận ma trận có đúng `n*n*sizeof(double)` byte.
- Xác nhận mỗi vector có đúng `n*sizeof(double)` byte.
- Đọc FP64 little-endian, ma trận theo hàng.
- Báo lỗi rõ tệp nào thiếu, ngắn hoặc thừa dữ liệu.
- Không tự âm thầm chuyển kiểu số hoặc thay đổi layout.
- Không ghi đè dữ liệu nguồn trong cache.

Checksum toàn tệp và đọc manifest do Python thực hiện trước khi gọi C++.
Loader vẫn kiểm tra kích thước để bảo vệ trước cấu hình sai hoặc tệp hỏng.

### 9.3. Dữ liệu kiểm thử nhỏ

`data/fixtures/` sẽ chứa các hệ rất nhỏ, có nghiệm biết trước, phục vụ kiểm
thử nhanh. Fixture không thay thế dữ liệu benchmark. Mỗi fixture phải ghi
cách tạo, nghiệm tham chiếu và mục đích kiểm thử.

## 10. Kiểm tra nghiệm và chỉ số

Phần dùng chung tính lại phần dư từ dữ liệu gốc:

\[
r=b-Ax.
\]

Các chỉ số ban đầu:

\[
R_2=\lVert r\rVert_2,\qquad
R_{2,\mathrm{rel}}=\frac{\lVert r\rVert_2}{\lVert b\rVert_2},
\]

\[
E_2=\lVert x-x^\star\rVert_2,\qquad
E_{2,\mathrm{rel}}=
\frac{\lVert x-x^\star\rVert_2}{\lVert x^\star\rVert_2}.
\]

Nếu mẫu số bằng 0, chỉ số tương đối được ghi `null` và chỉ số tuyệt đối vẫn
được báo. Danh sách chuẩn cuối cùng và chuẩn dừng vẫn cần nhóm khóa trước
khi viết bộ giải.

Phép kiểm cuối phải:

- tính lại từ `A` và `b` gốc, không chỉ dùng phần dư truy hồi;
- kiểm tra mọi phần tử nghiệm có hữu hạn;
- không nằm trong `solve_ms`;
- dùng cùng mã kiểm tra cho CPU và CUDA;
- ghi cả giá trị đo được và ngưỡng chấp nhận.

## 11. Đo thời gian

### 11.1. CPU

Dùng `std::chrono::steady_clock`. Không dùng đồng hồ có thể nhảy theo thời
gian hệ thống. Mỗi khoảng đo phải có một tên pha cố định.

### 11.2. CUDA

Dùng CUDA events cho hoạt động trên thiết bị. Khi đo bằng đồng hồ host,
phải đồng bộ đúng ranh giới và ghi chi phí chờ vào pha tương ứng. Mọi lời
gọi CUDA phải được kiểm tra lỗi; lỗi kernel bất đồng bộ phải được phát hiện
trước khi công bố lượt chạy thành công.

### 11.3. Các trường thời gian

- `io_ms`: mở và đọc đầu vào từ cache;
- `setup_ms`: cấp phát và chuẩn bị trạng thái;
- `h2d_ms`: truyền đầu vào sang GPU;
- `solve_ms`: phần giải theo ranh giới đã định nghĩa cho thuật toán;
- `d2h_ms`: đưa kết quả cuối về host;
- `validation_ms`: kiểm tra nghiệm, không nhập vào `solve_ms`;
- `total_ms`: tổng theo phạm vi được khóa trong cấu hình.

Để mỗi lượt độc lập và dễ phục hồi sau lỗi, runner ban đầu gọi một tiến
trình cho mỗi warm-up hoặc lượt đo. Ma trận đã được materialize trước. I/O
được báo riêng vì cache của hệ điều hành có thể làm thời gian lần đầu và
các lần sau khác nhau.

## 12. Runner benchmark

### 12.1. Đầu vào

Runner đọc:

- manifest dữ liệu;
- danh sách thí nghiệm;
- cấu hình backend;
- số warm-up và số lượt đo;
- commit bắt buộc;
- thư mục kết quả;
- tùy chọn tiếp tục hoặc chạy lại lượt lỗi.

Runner giải quyết đường dẫn tuyệt đối rồi truyền các tham số cần thiết cho
chương trình C++ qua dòng lệnh. Không truyền ma trận bằng JSON.

### 12.2. Quy trình một chiến dịch

1. Kiểm tra worktree và ghi commit hiện tại.
2. Thu thập thông tin môi trường.
3. Xác minh manifest và checksum dữ liệu.
4. Materialize các ma trận cần dùng.
5. Build hoặc xác minh binary đúng preset.
6. Chạy smoke test.
7. Tạo danh sách cấu hình với `config_id` ổn định.
8. Chạy warm-up, không đưa vào thống kê chính.
9. Chạy ít nhất năm lượt đo mỗi cấu hình.
10. Ghi ngay từng bản ghi, không giữ toàn bộ trong RAM đến cuối.
11. Giữ lại lượt lỗi và tiếp tục cấu hình kế tiếp nếu an toàn.
12. Xác minh số bản ghi và tổng hợp median cùng độ phân tán.

### 12.3. Yêu cầu phục hồi

- Không ghi đè chiến dịch cũ.
- Có thể tiếp tục từ `config_id` chưa đủ lượt.
- Một tiến trình con lỗi không làm mất kết quả đã có.
- Lưu exit code, stdout và stderr theo `run_id`.
- Phân biệt retry với một lượt đo độc lập mới.
- Không tự biến lượt lỗi thành số 0 hoặc loại khỏi log.

## 13. Ghi môi trường

`capture_environment.py` thu thập ít nhất:

- nhà cung cấp và mã phiên;
- hệ điều hành, kernel và kiến trúc máy;
- CPU model, số lõi logic, RAM;
- biến môi trường giới hạn số luồng;
- GPU model, UUID, VRAM, compute capability;
- trạng thái MIG;
- driver, CUDA runtime và `nvcc`;
- compiler C++, CMake, Ninja và Python;
- preset, kiểu build và cờ biên dịch;
- Git commit và trạng thái worktree;
- checksum manifest và binary;
- thời điểm bắt đầu theo UTC và múi giờ hiển thị.

Các lệnh nguồn có thể gồm `uname`, `lscpu`, `/proc/cpuinfo`, `nvidia-smi`,
`nvcc --version`, `cmake --version`, compiler `--version` và `git rev-parse`.
Nếu một lệnh không tồn tại, bản ghi phải ghi `unavailable` cùng lý do, không
dừng toàn bộ chiến dịch nếu thông tin đó không bắt buộc.

CPU đối chứng phải đặt các biến giới hạn thư viện về một luồng khi áp dụng,
ví dụ `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` và `MKL_NUM_THREADS=1`.

## 14. Bố cục kết quả

Mỗi chiến dịch nằm trong một thư mục riêng:

```text
results/verified/<provider>/<env_id>/<commit>/<campaign_id>/
├── environment.json
├── campaign.json
├── manifest.sha256
├── raw.jsonl
├── logs/
│   ├── <run_id>.stdout.log
│   └── <run_id>.stderr.log
└── summary/
    ├── summary.csv
    └── validation_report.json
```

Ví dụ `provider`:

- `kaggle-t4`;
- `lightning-a100`;
- `runpod-a100`.

`env_id` nhận diện phần cứng và phần mềm. `campaign_id` nhận diện một lần
chạy cụ thể. Không đưa khóa truy cập, token hoặc thông tin tài khoản vào
mô tả môi trường.

## 15. Kiểm thử nền tảng

### 15.1. Kiểm thử đơn vị

- Tính kích thước ma trận/vector và phát hiện tràn số.
- Đọc đúng tệp nhị phân nhỏ.
- Từ chối tệp thiếu, thừa hoặc sai endianness được khai báo.
- Tính đúng phần dư và sai số của hệ biết nghiệm.
- Xử lý mẫu số chuẩn bằng 0.
- Phát hiện `NaN` và `Inf`.
- Timer CPU không trả thời gian âm.
- Wrapper CUDA giải phóng tài nguyên khi có lỗi.

### 15.2. Kiểm thử tích hợp CPU

- Build CPU-only khi không có `nvcc`.
- Materialize một bộ nhỏ và đọc bằng C++.
- Chạy chương trình kiểm tra dữ liệu từ dòng lệnh.
- Ghi một bản JSON Lines đạt schema.
- Runner giữ được log khi chương trình con trả mã lỗi.

### 15.3. Kiểm thử tích hợp CUDA

- Build và chạy một kernel kiểm tra tối thiểu.
- Xác nhận đúng GPU và compute capability.
- Kiểm tra cấp phát, H2D, D2H và CUDA event.
- Phát hiện lỗi kernel bất đồng bộ.
- Chạy Compute Sanitizer ở lượt kiểm tra riêng khi công cụ có sẵn.

### 15.4. Smoke test trên dịch vụ đám mây

Smoke test phải hoàn thành trong vài phút và chỉ dùng dữ liệu nhỏ. Nó kiểm
tra clone/build/test/data/runner/result từ đầu đến cuối, không dùng để báo
cáo hiệu năng.

## 16. Chính sách phụ thuộc

- Ưu tiên thư viện chuẩn C++, CUDA Runtime và Python standard library.
- Không tải phụ thuộc không khóa phiên bản trong lúc benchmark.
- Nếu cần thư viện C++ bên ngoài, phải pin phiên bản, ghi giấy phép và bảo
  đảm build được khi notebook không có internet.
- Không dùng `FetchContent` phụ thuộc mạng trong đường chạy chính trừ khi đã
  có cache và kiểm tra checksum.
- cuBLAS/cuSOLVER là quyết định của phần thuật toán, không phải mặc định của
  nền tảng.
- Script cài đặt chỉ cài phần thiếu; không tự thay driver CUDA của dịch vụ.

## 17. Các giai đoạn triển khai

### Giai đoạn 0 — Xác nhận thiết kế

**Đầu vào:** tài liệu này và cấu trúc repo hiện có.

**Công việc:** nhóm duyệt các lựa chọn ở Mục 3, đặc biệt là C++17, FP64,
CMake/Ninja, một GPU và cách chia trách nhiệm Python/C++.

**Sản phẩm:** danh sách lựa chọn đã chốt và các mục còn chờ.

**Điều kiện chuyển bước:** không còn mâu thuẫn về công cụ build và phạm vi
nền tảng.

### Giai đoạn 1 — Kiểm tra môi trường

**Công việc:** tạo script thu thập môi trường; chạy trên máy hiện tại và
Kaggle; ghi các công cụ còn thiếu.

**Sản phẩm:** `environment.json` đầu tiên, bảng yêu cầu phiên bản và hướng
dẫn chuẩn bị môi trường.

**Điều kiện chuyển bước:** biết chắc CPU compiler, CMake/Ninja và CUDA
compiler nào sẽ được sử dụng.

### Giai đoạn 2 — Dựng CMake

**Công việc:** hoàn thiện CMake gốc, các CMake con, module cảnh báo,
sanitizer và presets CPU/CUDA.

**Sản phẩm:** build CPU Debug/Release và CUDA Debug/Release tối thiểu.

**Điều kiện chuyển bước:** CPU-only build không cần CUDA; Kaggle build được
`sm_75`; CTest có thể chạy dù mới chỉ có kiểm thử hạ tầng.

### Giai đoạn 3 — Core, I/O, chỉ số và thời gian

**Công việc:** tạo kiểu dữ liệu chung, loader, kiểm tra nghiệm, timer CPU,
wrapper CUDA và timer GPU.

**Sản phẩm:** `pls_core`, `pls_common`, `pls_cuda_common` cùng kiểm thử đơn
vị.

**Điều kiện chuyển bước:** đọc được fixture và một gói SuiteSparse nhỏ;
phần dư đã được kiểm tra bằng hệ biết nghiệm.

### Giai đoạn 4 — Ứng dụng dòng lệnh và runner

**Công việc:** tạo chương trình kiểm tra dữ liệu, runner Python, schema môi
trường và schema lượt chạy.

**Sản phẩm:** một chiến dịch giả lập không có thuật toán vẫn tạo được log,
bản ghi thành công/thất bại và báo cáo xác minh.

**Điều kiện chuyển bước:** có thể dừng và tiếp tục runner mà không mất bản
ghi; mọi JSON/JSONL qua kiểm tra schema.

### Giai đoạn 5 — Kiểm thử từ đầu đến cuối

**Công việc:** chạy CPU trên máy hiện tại, CUDA trên Kaggle, thử lỗi dữ
liệu, lỗi tiến trình và lỗi CUDA.

**Sản phẩm:** log kiểm thử, danh sách hạn chế và hướng dẫn chạy tối thiểu.

**Điều kiện chuyển bước:** clone sạch có thể build, kiểm thử, đọc dữ liệu
và ghi kết quả bằng các lệnh đã tài liệu hóa.

### Giai đoạn 6 — Khóa nền tảng

**Công việc:** rà soát API, loại mã thử tạm, cập nhật README và chốt phiên
bản schema đầu tiên.

**Sản phẩm:** nền tảng phiên bản 1 sẵn sàng nhận thuật toán.

**Điều kiện hoàn thành:** đáp ứng toàn bộ Mục 20.

## 18. Thứ tự sau khi nền tảng hoàn thành

```text
Nền tảng build, dữ liệu, đo và kiểm thử
                    |
                    v
          PCAM bài tích vô hướng
                    |
                    v
       Tích vô hướng CPU -> test -> CUDA -> test
                    |
                    v
      Cholesky CPU -> test -> CUDA -> test
                    |
                    v
        Jacobi CPU -> test -> CUDA -> test
                    |
                    v
          CG CPU -> test -> CUDA -> test
                    |
                    v
        Chạy thử benchmark trên Kaggle
                    |
                    v
        Lightning AI A100, nếu có credit
                    |
                    v
        RunPod A100, nếu cần chạy chính thức/bù
```

Kiểm thử không phải một giai đoạn đặt sau toàn bộ mã. Mỗi bản CPU hoặc CUDA
phải đạt kiểm thử của nó trước khi chuyển sang bước tiếp theo.

## 19. Rủi ro và cách xử lý

| Rủi ro | Ảnh hưởng | Cách xử lý |
|---|---|---|
| CPU của dịch vụ thay đổi | Speedup giữa phiên không so sánh trực tiếp | Ghi `env_id`, chạy CPU/GPU trong cùng phiên |
| GPU hoặc credit không sẵn có | Chiến dịch bị trì hoãn | Kaggle trước, Lightning sau, RunPod là dự phòng trả phí |
| Build phụ thuộc internet | Notebook không tái lập | Giảm phụ thuộc, pin phiên bản, chuẩn bị cache |
| Mỗi backend tự đặt kiểu kết quả | Runner và test bị phân nhánh | Dùng `SolveConfig` và `SolveResult` chung |
| I/O lẫn vào thời gian giải | Speedup sai nghĩa | Báo `io_ms`, `solve_ms`, `total_ms` riêng |
| CUDA kernel lỗi bất đồng bộ | Lượt sai vẫn được ghi thành công | Kiểm tra lỗi và đồng bộ ở ranh giới xác minh |
| Cholesky ghi đè ma trận | Lượt sau dùng đầu vào đã thay đổi | Mỗi tiến trình đọc lại hoặc khôi phục bản gốc |
| Jacobi hội tụ cực chậm | Vượt giới hạn phiên | Bộ chính dùng `fv1`; ca chậm chỉ kiểm tra `max_iters` |
| Quét tích Descartes mọi tham số | Số lượt tăng quá lớn | Điều chỉnh từng yếu tố, chốt rồi chạy ba kích thước |
| Kết quả lỗi bị loại | Báo cáo thiên lệch | Giữ trạng thái, log và số lượt thất bại |
| Dữ liệu bí mật/token vào log | Rò rỉ thông tin | Lọc biến môi trường và không ghi thông tin tài khoản |

## 20. Định nghĩa hoàn thành

Nền tảng được xem là hoàn thành khi đạt tất cả điều kiện sau:

- [ ] Máy không có CUDA build và chạy được toàn bộ phần CPU.
- [ ] Kaggle build được mã CUDA cho T4 (`sm_75`).
- [ ] Preset A100 sinh mã cho `sm_80` và được xác nhận trên một A100.
- [ ] Một lệnh CMake đủ để cấu hình, build và chạy test cho mỗi preset.
- [ ] Loader đọc đúng ma trận, `b`, `x0` và `x_ref`.
- [ ] Loader từ chối kích thước tệp không hợp lệ.
- [ ] Phần dư và sai số đúng trên fixture biết nghiệm.
- [ ] Timer CPU và CUDA có kiểm thử cơ bản.
- [ ] Mọi lời gọi CUDA quan trọng đều kiểm tra lỗi.
- [ ] Runner tạo, tiếp tục và phục hồi một chiến dịch.
- [ ] Từng lượt được ghi ngay vào JSON Lines và đạt schema.
- [ ] Môi trường, commit, cấu hình và checksum dữ liệu được lưu cùng kết quả.
- [ ] Warm-up không đi vào thống kê chính.
- [ ] Lượt lỗi và không hội tụ được giữ lại.
- [ ] Smoke test Kaggle chạy từ đầu đến cuối.
- [ ] README có lệnh đã được chạy thật, không chỉ là lệnh dự kiến.
- [ ] Chưa có số liệu giả hoặc kết luận hiệu năng khi chưa chạy benchmark.

## 21. Ước tính thời gian thực hiện

| Hạng mục | Thời gian tập trung dự kiến |
|---|---:|
| Xác nhận thiết kế và kiểm tra môi trường | 0,5 ngày |
| CMake, presets và target nền tảng | 0,5–1 ngày |
| Core, I/O, chỉ số, validation và timing | 1–2 ngày |
| Runner, schema, ghi môi trường và log | 1 ngày |
| Kiểm thử CPU/CUDA và smoke test Kaggle | 1–1,5 ngày |
| Rà soát, sửa tài liệu và khóa nền tảng | 0,5 ngày |
| **Tổng** | **4–6 ngày làm việc tập trung** |

Đây là ước tính cho nền tảng, không bao gồm PCAM, cài đặt thuật toán, tối
ưu kernel hoặc chạy benchmark chính thức.

## 22. Nguyên tắc cập nhật tài liệu

- Tệp này là kế hoạch triển khai nền tảng; trạng thái thực tế phải được cập
  nhật khi một giai đoạn hoàn thành.
- Chỉ đánh dấu một lệnh là đã kiểm chứng sau khi có log chạy thật.
- Quyết định về dung sai, thư viện và phạm vi đo phải đồng bộ với
  `human-doc/ke-hoach.tex` khi nhóm chốt.
- Thay đổi schema phải tăng phiên bản và ghi cách chuyển dữ liệu cũ.
- Mỗi commit phải cập nhật `ai/AI_USAGE.md` theo quy định của repo.
- Kết quả benchmark đã xác minh đặt trong `results/verified/`; kết quả thử
  hoặc đang điều tra đặt trong `results/scratch/`.
