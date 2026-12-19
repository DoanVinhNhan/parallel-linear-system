# Kết quả benchmark GPU trên Lightning AI L4

Kết quả cùng giao thức trên một A100-SXM4 80 GB và so sánh L4–A100 được trình
bày riêng trong [`a100_benchmark.md`](a100_benchmark.md).

## 1. Phạm vi và môi trường

Chiến dịch `gpu-lightning-l4-main-v1` so sánh ba backend tuần tự, OpenMP và
CUDA của Jacobi, CG và Blocked Cholesky trên cùng ba ma trận đặc SPD. Mọi bản
chạy dùng FP64, cùng nghiệm đầu, dung sai, dữ liệu và phép kiểm tra cuối. Source
ở commit `78f31b804875097b2323ea4d4817cb4dc69acf86` (`lock CUDA benchmark`) và
worktree sạch khi runner bắt đầu.

Môi trường đo là một Lightning AI Studio có NVIDIA L4 23.034 MiB, compute
capability 8.9, driver 595.91.07, 8 CPU logic Intel Xeon 2,20 GHz và khoảng
31,3 GiB RAM. CUDA binary được build cho `sm_89`. OpenMP dùng 8 luồng. CUDA
dùng 128 thread/block; Cholesky dùng block thuật toán 32, còn Jacobi và CG giữ
`block_size=64` mặc định vì tham số này không tham gia thuật toán của chúng.

Trước benchmark, Debug và Release đều đạt 3/3 CTest. Compute Sanitizer
2025.3.1.0 báo 0 lỗi ở `memcheck`, `initcheck`, `synccheck` và 0 hazard ở
`racecheck`. Validation đạt 3/3 lượt đo. Tuning đạt 120/120 lượt đo và dùng
`n=4096` làm điểm chọn chính cho cấu hình CUDA.

## 2. Quy mô chiến dịch

Mỗi cấu hình có một lượt làm nóng và năm lượt đo. Chiến dịch gồm:

- 27 cấu hình: 3 thuật toán × 3 kích thước × 3 backend;
- 27/27 lượt làm nóng đạt;
- 135/135 lượt đo đạt;
- 162 `run_id` duy nhất;
- 27 dòng thống kê và 18 cặp speedup;
- thời gian thực hiện chiến dịch chính khoảng 26,6 phút.

`solve_ms` là thời gian phần giải. Với CUDA, giá trị này được đo bằng CUDA
event và bao gồm các điểm chờ scalar nằm trong thuật toán. `total_ms` là thời
gian end-to-end từ đọc đầu vào đến sau khi kiểm tra nghiệm; do đó nó còn gồm
I/O, cấp phát, truyền dữ liệu, khởi tạo CUDA context và validation. Các số dưới
đây là trung vị của năm lượt đo.

## 3. Thời gian phần giải và speedup

| Thuật toán | n | Tuần tự solve (ms) | OpenMP solve (ms) | CUDA solve (ms) | OpenMP speedup | CUDA speedup | OpenMP total speedup | CUDA total speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Jacobi | 1.024 | 213,551 | 231,137 | 2,756 | 0,924× | 77,475× | 0,928× | 1,308× |
| Jacobi | 4.096 | 4.060,642 | 1.076,583 | 80,211 | 3,772× | 50,624× | 3,399× | 9,461× |
| Jacobi | 9.604 | 23.591,401 | 5.247,081 | 498,725 | 4,496× | 47,303× | 4,003× | 13,525× |
| CG | 1.024 | 47,160 | 6,783 | 2,615 | 6,952× | 18,033× | 3,111× | 0,338× |
| CG | 4.096 | 875,370 | 197,453 | 19,373 | 4,433× | 45,184× | 2,280× | 2,128× |
| CG | 9.604 | 4.790,395 | 1.011,166 | 104,842 | 4,737× | 45,692× | 2,385× | 2,817× |
| Blocked Cholesky | 1.024 | 170,413 | 49,012 | 11,490 | 3,477× | 14,831× | 2,843× | 1,071× |
| Blocked Cholesky | 4.096 | 11.888,148 | 4.568,113 | 173,622 | 2,602× | 68,471× | 2,453× | 16,744× |
| Blocked Cholesky | 9.604 | 141.807,993 | 41.964,139 | 1.335,104 | 3,379× | 106,215× | 3,249× | 40,513× |

![Speedup phần giải](figures/gpu-solve-speedup.svg)

## 4. Thời gian end-to-end

| Thuật toán | n | Tuần tự total (ms) | OpenMP total (ms) | CUDA total (ms) |
|---|---:|---:|---:|---:|
| Jacobi | 1.024 | 222,078 | 239,435 | 169,817 |
| Jacobi | 4.096 | 4.216,928 | 1.240,730 | 445,694 |
| Jacobi | 9.604 | 24.447,122 | 6.106,619 | 1.807,594 |
| CG | 1.024 | 61,922 | 19,906 | 183,298 |
| CG | 4.096 | 1.278,922 | 560,918 | 600,983 |
| CG | 9.604 | 6.637,910 | 2.782,972 | 2.356,616 |
| Blocked Cholesky | 1.024 | 197,245 | 69,371 | 184,212 |
| Blocked Cholesky | 4.096 | 12.383,972 | 5.047,844 | 739,625 |
| Blocked Cholesky | 9.604 | 144.271,868 | 44.401,401 | 3.561,085 |

![Speedup end-to-end](figures/gpu-total-speedup.svg)

CUDA không thắng end-to-end ở CG `n=1024`: phần giải nhanh hơn khoảng 18 lần
nhưng tổng thời gian chỉ đạt 0,338 lần tuần tự. Nguyên nhân là mỗi lượt đo chạy
trong một tiến trình riêng, nên khoảng 156 ms cấp phát và khởi tạo CUDA lớn hơn
47 ms phần giải tuần tự. Cholesky `n=1024` cũng chỉ nhanh hơn end-to-end khoảng
1,071 lần. Khi `n` tăng, phần tính toán chiếm ưu thế và CUDA thắng rõ ràng.

## 5. Efficiency OpenMP

Efficiency OpenMP được tính bằng speedup phần giải chia cho 8 luồng. Không tính
“efficiency CUDA = speedup / 128” vì thread CUDA là đơn vị lập lịch theo warp,
không tương đương một lõi CPU độc lập.

| Thuật toán | n=1.024 | n=4.096 | n=9.604 |
|---|---:|---:|---:|
| Jacobi | 0,115 | 0,471 | 0,562 |
| CG | 0,869 | 0,554 | 0,592 |
| Blocked Cholesky | 0,435 | 0,325 | 0,422 |

![Efficiency OpenMP](figures/gpu-openmp-efficiency.svg)

Jacobi `n=1024` không đủ công việc để bù chi phí nhóm 8 luồng và còn chịu nhiễu
lịch chạy, nên OpenMP chậm hơn tuần tự. CG nhỏ có efficiency cao nhất. Với bài
lớn, efficiency nằm khoảng 0,42–0,59; giới hạn đến từ băng thông bộ nhớ, SMT,
hàng rào và các phần tuần tự của thuật toán.

## 6. Phân tích theo kích thước và thuật toán

### Kích thước 1.024

Chi phí cố định quyết định phần lớn end-to-end. CUDA solve nhanh ở cả ba thuật
toán nhưng context, cấp phát và truyền dữ liệu làm CG CUDA chậm hơn tuần tự khi
tính toàn tuyến. Đây là kích thước phù hợp cho kiểm thử và tuning ban đầu,
không phải điểm đại diện để kết luận lợi ích GPU.

### Kích thước 4.096

CUDA bắt đầu thắng end-to-end ở cả ba thuật toán: khoảng 9,46 lần với Jacobi,
2,13 lần với CG và 16,74 lần với Cholesky. Đây là điểm cân bằng đủ lớn để giảm
ảnh hưởng overhead nhưng vẫn cho phép tuning nhiều cấu hình với chi phí thấp.

### Kích thước 9.604

CUDA rút ngắn phần giải Jacobi khoảng 47,30 lần, CG 45,69 lần và Cholesky
106,21 lần. Speedup end-to-end tương ứng là 13,52; 2,82 và 40,51 lần. Cholesky
hưởng lợi nhiều nhất vì cập nhật ma trận con có cường độ tính toán cao và tái
sử dụng tile trong shared memory. Jacobi và CG thực hiện GEMV đặc nhiều lần,
đọc lượng dữ liệu lớn và sớm chịu giới hạn băng thông.

CG có speedup end-to-end thấp nhất. Ngoài I/O và validation, mỗi vòng CG cổ
điển cần hai reduction và đưa scalar về host. `scalar_sync_ms` đo toàn bộ thời
gian host chờ scalar, trong đó có cả thời gian kernel trước đó; không được cộng
lại vào `solve_ms` hoặc diễn giải toàn bộ là chi phí API đồng bộ.

## 7. Độ đúng

Mọi lượt đo kết thúc với trạng thái `success`. Ba backend có cùng số vòng trên
từng dữ liệu:

- Jacobi: 130, 140 và 150 vòng; kiểm tra phần dư mỗi 10 vòng;
- CG: 31, 33 và 33 vòng;
- Cholesky: một lần phân tích và hai phép thế.

Phần dư tương đối lớn nhất là `9,243e-11`; sai số nghiệm tương đối lớn nhất là
`1,747e-10`. Cholesky CUDA có phần dư lớn nhất khoảng `5,55e-16` và sai số
nghiệm lớn nhất khoảng `2,50e-16`. Sai khác vài đơn vị làm tròn giữa backend là
phù hợp với việc reduction FP64 có thứ tự cộng khác nhau.

## 8. Giới hạn và kết luận

- L4 không phải GPU chuyên FP64 như A100; kết quả không đại diện cho mọi GPU.
- Mỗi lượt dùng một tiến trình riêng để cách ly và lưu log, nên end-to-end có
  chi phí khởi tạo CUDA thật. Một ứng dụng giữ context lâu dài sẽ giảm chi phí
  này, nhưng phải là phép đo riêng.
- CPU của Studio có 4 lõi vật lý, 8 luồng SMT. OpenMP 8 luồng không đồng nghĩa
  gấp đôi tài nguyên tính toán so với 4 luồng vật lý.
- Kết quả dùng một stream và CG cổ điển. CUDA Graph, pipelined CG, cuBLAS hoặc
  cuSOLVER chưa được dùng; nếu bổ sung phải báo thành backend hay thí nghiệm
  riêng.

Kết luận chính là CUDA phù hợp khi bài toán đủ lớn. Blocked Cholesky có lợi ích
lớn nhất nhờ pha cập nhật bậc ba; Jacobi và CG vẫn tăng tốc mạnh ở phần giải
nhưng bị giới hạn bởi GEMV, reduction và đồng bộ. Với bài nhỏ, OpenMP hoặc tuần
tự có thể tốt hơn nếu xét toàn tuyến.

## 9. Bằng chứng có thể kiểm tra lại

Toàn bộ cấu hình, metadata, bản ghi từng lượt, log và bảng tổng hợp nằm tại:

`results/verified/lightning-gpu/lightning-l4/78f31b804875097b2323ea4d4817cb4dc69acf86/gpu-lightning-l4-main-v1/`

- `raw.jsonl`: 162 bản ghi, SHA-256
  `500cdd6f4888cd70b809fa94da9b460745a881057b81fc57121cbb79f541def0`;
- `summary/summary.csv`: 27 cấu hình;
- `summary/speedup.csv`: 18 cặp OpenMP/CUDA so với tuần tự;
- `summary/validation_report.json`: 135/135 lượt đo đạt;
- `logs/`: stdout và stderr riêng cho mỗi lượt;
- `campaign.json`: `source_dirty: false`, commit `78f31b8`;
- `environment.json`: metadata và checksum binary tại thời điểm chiến dịch.

L4 đã được dừng sau khi 331 tệp kết quả được đồng bộ về local. Metadata ghi số
dư ban đầu 25 credit và giá quan sát 0,79 credit/giờ; không có số dư cuối được
chụp tự động nên báo cáo không khẳng định chi phí thực tế từ chênh lệch số dư.
