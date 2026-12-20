# Benchmark tích vô hướng CUDA trên NVIDIA L4

## 1. Phạm vi

Thí nghiệm đo riêng tích vô hướng FP64 trên một NVIDIA L4. Hai vector được sinh
theo cùng công thức xác định như chiến dịch OpenMP/MPI. Mỗi cấu hình có một
lượt làm nóng và năm lượt đo; các bảng dùng trung vị.

Hai phạm vi thời gian được giữ riêng:

- `solve_ms`: từ lúc bắt đầu reduction trên GPU đến khi scalar cuối đã về host,
  đo bằng CUDA event;
- `operation_ms`: toàn bộ lời gọi CUDA khi hai vector đã sẵn sàng ở host, gồm
  khởi tạo/cấp phát, truyền H2D, reduction, nhận scalar và giải phóng bộ nhớ.

`total_ms` còn gồm sinh đầu vào và kiểm tra kết quả nên không dùng thay cho hai
phạm vi trên. `scalar_sync_ms` là thời gian host chờ scalar sau khi các kernel
đã được đưa vào stream; nó bao gồm cả thời gian chờ reduction còn đang chạy,
không phải thời gian sao chép thuần túy. Bản ghi hiện tại đặt cùng giá trị này ở
`d2h_ms`, vì vậy không được cộng hai cột với nhau hoặc cộng chúng vào
`solve_ms`.

## 2. Môi trường và kiểm chứng

- Lightning AI Studio, một NVIDIA L4, 23.034 MiB VRAM, compute capability 8.9;
- host Intel Xeon 2,20 GHz, 4 core vật lý/8 hardware thread, RAM 31 GiB;
- driver 595.91.07, CUDA 13.0, `nvcc` 13.0.88, g++ 13.3.0;
- commit nguồn `3a9db964d1eef2b17b18507d5730ecca44f0a1b7`;
- ba độ dài `2^20`, `2^24`, `2^26`; tổng dung lượng hai vector lần lượt là
  16 MiB, 256 MiB và 1 GiB;
- các cấu hình CUDA: 64, 128, 256 và 512 thread/block.

Debug và Release đều build đủ 42/42 target và đạt 3/3 CTest. Compute Sanitizer
báo 0 lỗi ở `memcheck`, `initcheck`, `synccheck` và 0 hazard ở `racecheck`.
Validation đạt 4/4 measurement. Chiến dịch chính đạt 75/75 measurement trong
15 cấu hình, có 90/90 `run_id` duy nhất khi tính cả warm-up, không có stderr và
sai số tuyệt đối lớn nhất bằng 0.

SHA-256 của `raw.jsonl` là
`ee9b113795bb7e81df812d9bfa685f177876c0ad40de6cc5eef4d17dcba3052c`.
Metadata phần cứng và vòng đời phiên nằm tại
`benchmarks/environments/lightning-dot-product-l4-20261220.json`. Studio được
dừng sau khi archive tải về local khớp checksum.

## 3. Thời gian phần tính

Đơn vị là mili giây. `Seq.` là bản tuần tự chạy trên CPU của chính Studio L4;
các cột còn lại là số CUDA thread mỗi block. Speedup dùng cấu hình CUDA nhanh
nhất ở từng kích thước.

| Độ dài | Seq. | CUDA 64 | CUDA 128 | CUDA 256 | CUDA 512 | Speedup tốt nhất |
|---:|---:|---:|---:|---:|---:|---:|
| `2^20` | 1,769 | **0,236** | 0,278 | 0,260 | 0,241 | 7,512× |
| `2^24` | 28,931 | **1,291** | 1,301 | 1,327 | 1,294 | 22,405× |
| `2^26` | 117,036 | **4,364** | 4,408 | 4,479 | 4,424 | 26,819× |

![Thời gian phần tính tuần tự và CUDA](figures/dot-product-cuda-solve-time.svg)

64 thread/block đứng đầu cả ba kích thước. Từ `2^24` trở lên, chênh lệch giữa
bốn cấu hình nhỏ: ở `2^26`, cấu hình chậm nhất chỉ hơn cấu hình nhanh nhất
khoảng 2,6%. Vì vậy 64 là lựa chọn cho kernel hiện tại trên L4, nhưng kết luận
quan trọng hơn là reduction đã gần bão hòa băng thông và không quá nhạy với
kích thước block trong khoảng đã thử.

## 4. Băng thông hiệu dụng

Mỗi phần tử cần đọc 16 byte từ hai vector. Lấy lượng dữ liệu này chia cho
`solve_ms`, cấu hình 64 thread/block đạt:

| Độ dài | Băng thông hiệu dụng |
|---:|---:|
| `2^20` | 71,2 GB/s |
| `2^24` | 207,9 GB/s |
| `2^26` | 246,0 GB/s |

![Băng thông hiệu dụng của các cấu hình CUDA](figures/dot-product-cuda-bandwidth.svg)

Vector nhỏ chưa đủ việc để che độ trễ launch và các tầng reduction. Khi kích
thước tăng 64 lần từ `2^20` lên `2^26`, băng thông hiệu dụng tăng hơn ba lần.
Đây là dấu hiệu điển hình của một kernel bị giới hạn bởi băng thông bộ nhớ,
phù hợp với cường độ tính toán chỉ khoảng 0,125 FLOP/byte.

## 5. Phần tính và toàn bộ lời gọi

Bảng dưới dùng CUDA 64 thread/block. `Operation speedup` lấy thời gian tuần tự
chia cho toàn bộ lời gọi CUDA.

| Độ dài | CPU tuần tự | Cấp phát + khởi tạo CUDA | H2D | Phần tính | Toàn bộ lời gọi CUDA | Operation speedup |
|---:|---:|---:|---:|---:|---:|---:|
| `2^20` | 1,769 | 154,609 | 3,851 | 0,236 | 159,108 | 0,011× |
| `2^24` | 28,931 | 153,097 | 59,122 | 1,291 | 217,472 | 0,133× |
| `2^26` | 117,036 | 144,246 | 232,489 | 4,364 | 384,216 | 0,305× |

![Speedup phần tính và toàn bộ lời gọi](figures/dot-product-cuda-speedup.svg)

![Các thành phần thời gian CUDA](figures/dot-product-cuda-phases.svg)

GPU thắng rõ ở phần reduction nhưng chưa thắng ở toàn bộ lời gọi. Có hai nguyên
nhân chính:

1. Runner khởi động một process mới cho từng lượt đo. Lần `cudaMalloc` đầu tiên
   đồng thời khởi tạo CUDA context, tạo chi phí gần cố định 144--155 ms. Warm-up
   là một process riêng nên không làm nóng context cho measurement kế tiếp.
2. Giao diện độc lập nhận vector ở host và truyền lại cả 16 MiB--1 GiB trong
   mỗi lời gọi. Với `2^26`, H2D mất khoảng 232,5 ms, lớn hơn phần reduction hơn
   53 lần.

Vì vậy `operation_ms` của chiến dịch này đại diện cho một lời gọi CUDA lạnh từ
dữ liệu host, không đại diện cho tích vô hướng bên trong CG khi vector và
workspace đã nằm sẵn trên device. Trong trường hợp đó, `solve_ms` gần với chi
phí thực tế hơn.

## 6. So sánh với OpenMP và MPI

Không lấy số OpenMP/MPI trong báo cáo CPU trước làm mẫu số cho speedup CUDA vì
chúng được đo trên máy Data prep AMD EPYC khác. Speedup CUDA ở đây chỉ dùng bản
tuần tự chạy trên cùng host L4, cùng commit và cùng đầu vào.

Về cấu trúc, ba kết quả bổ sung cho nhau:

- OpenMP tránh sao chép dữ liệu nhưng sớm bão hòa băng thông RAM dùng chung;
- MPI có thêm hai `Scatterv` và một `Allreduce`, nên giao tiếp lấn át phần tính;
- CUDA có reduction rất nhanh trên dữ liệu đã ở GPU, nhưng với phép toán độc
  lập thì cấp phát, khởi tạo context và H2D có thể lớn hơn phần tính nhiều lần.

Không có chỉ số “GPU efficiency = speedup / số CUDA thread”. Thread CUDA không
tương đương core CPU; thread/block ở đây là tham số ánh xạ và được đánh giá
bằng thời gian cùng băng thông hiệu dụng.

## 7. Kết luận

Kernel CUDA đúng và ổn định trên L4. 64 thread/block cho trung vị tốt nhất,
đạt 26,819× so với phần tính tuần tự và 246,0 GB/s ở `2^26`. Kích thước lớn làm
chi phí launch lùi lại và đưa kernel tới vùng giới hạn băng thông.

Tuy nhiên, chuyển một tích vô hướng đơn lẻ từ host sang GPU không có lợi trong
giao diện hiện tại: ngay ở `2^26`, toàn bộ lời gọi CUDA vẫn chậm hơn CPU tuần tự
khoảng 3,28 lần. CUDA có ý nghĩa khi dữ liệu được giữ lại trên device qua nhiều
phép toán, như trong CG, hoặc khi ứng dụng tái sử dụng CUDA context, buffer và
workspace. Tối ưu tiếp theo cho API độc lập là thêm một đường chạy persistent
để tách cold start, tái sử dụng cấp phát và đánh giá pinned memory; không được
suy các lợi ích đó từ chiến dịch hiện tại khi chưa đo.
