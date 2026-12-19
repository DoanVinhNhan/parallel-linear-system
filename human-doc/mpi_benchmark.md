# Kết quả benchmark MPI CPU trên Lightning AI

## Phạm vi

Chiến dịch `mpi-lightning-32-main-16core-v1` đo strong scaling của Jacobi, CG
và Blocked Cholesky trên cùng ba ma trận đặc SPD, cùng kiểu `float64`, dung sai,
đầu vào và phép kiểm tra nghiệm. Kết quả được chạy từ commit
`dc2642bea16dd4699e1a6e9b4865aa9df27b692b` (`prepare MPI 32 CPU benchmark`).
Mỗi rank dùng một CPU thread; không kết hợp OpenMP, CUDA hoặc nhiều node.

Máy Data prep có 32 CPU logic AMD EPYC 7B13 nhưng topology đo được chỉ có 16
core vật lý, hai hardware thread mỗi core, một socket và một NUMA node. Máy có
125 GiB RAM, Ubuntu 24.04, G++ 13.3, CMake 3.28.3, Ninja 1.11.1 và Open MPI
4.1.6. Scaling chính vì vậy dừng ở 16 rank; 32 rank chỉ nằm trong phép thử SMT
riêng.

Main có 81 cấu hình: ba kích thước, ba thuật toán, một bản tuần tự và MPI với
`{1,2,4,6,8,10,12,16}` rank. Mỗi cấu hình chạy một lượt làm nóng và năm lượt
đo. Toàn bộ 81/81 warm-up và 405/405 lượt đo đạt, tạo 486 bản ghi và 72 cặp
speedup. Campaign chính mất khoảng 62 phút 10 giây; validation, pilot và SMT
cộng thêm khoảng 7 phút 7 giây, chưa tính build và preflight.

## Thời gian chạy

Các bảng dưới đây dùng trung vị `solve_ms` của năm lượt, đơn vị mili giây.
`solve_ms` đo phần bộ giải, bao gồm phân phối/thu dữ liệu nằm trong backend MPI;
`total_ms` còn bao gồm đọc dữ liệu và kiểm tra nghiệm. Speedup luôn lấy trung vị
tuần tự chia cho trung vị MPI trên cùng máy và cùng bộ dữ liệu.

### Jacobi

| n | Tuần tự | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 16 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.024 | 179,056 | 179,702 | 92,459 | 48,462 | 34,813 | 28,472 | 25,661 | 21,531 | 17,166 |
| 4.096 | 3.196,653 | 3.197,948 | 1.621,068 | 829,211 | 566,906 | 436,250 | 359,231 | 305,379 | 241,439 |
| 9.604 | 18.845,215 | 18.994,226 | 9.569,844 | 4.866,617 | 3.301,303 | 2.548,217 | 2.062,816 | 1.797,885 | 1.700,543 |

### Conjugate Gradient

| n | Tuần tự | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 16 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.024 | 30,708 | 31,899 | 17,709 | 11,079 | 8,039 | 8,587 | 7,198 | 7,435 | 6,704 |
| 4.096 | 548,094 | 573,382 | 308,377 | 175,776 | 130,782 | 110,387 | 97,100 | 88,152 | 77,971 |
| 9.604 | 3.007,594 | 3.168,954 | 1.697,184 | 965,062 | 726,137 | 608,850 | 533,814 | 534,352 | 513,392 |

### Blocked Cholesky

| n | Tuần tự | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 16 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.024 | 112,784 | 109,430 | 99,966 | 72,301 | 56,579 | 48,508 | 43,841 | 40,308 | 37,226 |
| 4.096 | 7.257,086 | 6.551,026 | 5.790,362 | 3.919,419 | 2.926,350 | 2.403,553 | 2.024,864 | 1.735,409 | 1.425,172 |
| 9.604 | 95.830,861 | 82.399,882 | 72.268,525 | 48.483,972 | 35.951,383 | 28.307,612 | 23.602,904 | 20.085,396 | 15.866,429 |

## Speedup và efficiency ở 16 rank

Efficiency được tính bằng speedup phần giải chia cho 16. Speedup total thấp
hơn speedup solve vì I/O, kiểm tra nghiệm, khởi tạo tiến trình và một số công
việc tại rank 0 không giảm theo số rank.

| Thuật toán | n | Speedup solve | Efficiency | Speedup total |
|---|---:|---:|---:|---:|
| Jacobi | 1.024 | 10,431× | 0,652 | 0,531× |
| Jacobi | 4.096 | 13,240× | 0,827 | 4,319× |
| Jacobi | 9.604 | 11,082× | 0,693 | 6,559× |
| CG | 1.024 | 4,581× | 0,286 | 0,131× |
| CG | 4.096 | 7,029× | 0,439 | 1,214× |
| CG | 9.604 | 5,858× | 0,366 | 1,991× |
| Blocked Cholesky | 1.024 | 3,030× | 0,189 | 0,347× |
| Blocked Cholesky | 4.096 | 5,092× | 0,318 | 3,796× |
| Blocked Cholesky | 9.604 | 6,040× | 0,377 | 5,545× |

![Speedup phần giải MPI](figures/mpi-solve-speedup.svg)

![Efficiency MPI](figures/mpi-solve-efficiency.svg)

![Speedup end-to-end MPI](figures/mpi-total-speedup.svg)

## Phân tích theo kích thước

Với `n=1024`, phần tính toán quá ngắn so với khởi tạo tiến trình, đọc dữ liệu,
phân phối ma trận và kiểm tra nghiệm. Cả ba thuật toán đều tăng tốc phần giải,
nhưng speedup total ở 16 rank vẫn dưới một. Đây là case kiểm tra độ đúng và
overhead, không phải kích thước phù hợp để kết luận hiệu năng end-to-end.

Với `n=4096`, cả ba thuật toán đã có speedup total lớn hơn một. Jacobi đạt
13,240 lần ở phần giải và efficiency 0,827, cao nhất trong ba thuật toán. CG
tăng tốc phần giải 7,029 lần nhưng total chỉ 1,214 lần ở 16 rank; điểm total
tốt nhất của CG là khoảng 1,254 lần tại 10 rank. Cholesky đạt 5,092 lần ở phần
giải và 3,796 lần end-to-end.

Với `n=9604`, lượng tính toán đủ lớn để bù chi phí cố định. Jacobi đạt 11,082
lần, CG 5,858 lần và Cholesky 6,040 lần ở phần giải. Jacobi và Cholesky tiếp tục
cải thiện total đến 16 rank. CG có solve nhanh nhất ở 16 rank, nhưng total tốt
nhất khoảng 2,021 lần tại 10 rank; thêm rank sau đó chủ yếu tăng giao tiếp và
chi phí tiến trình.

## So sánh ba thuật toán

Jacobi có scaling tốt nhất vì mỗi rank thực hiện một dải hàng lớn và lượng tính
toán ma trận–vector trên mỗi vòng đủ cao. Điểm giới hạn là phải ghép vector
nghiệm và đồng bộ phần dư qua nhiều vòng lặp; vì vậy efficiency giảm khi lên 16
rank ở kích thước lớn nhất.

CG có thời gian tuyệt đối thấp nhất nhưng chỉ chạy 31–33 vòng. Mỗi vòng cần
nhiều collective cho tích vô hướng, chuẩn phần dư và hướng tìm kiếm, nên tỷ lệ
giao tiếp trên tính toán cao hơn Jacobi. Vì công việc hoàn tất nhanh, I/O và
kiểm tra nghiệm chiếm phần đáng kể trong `total_ms`.

Blocked Cholesky có nhiều tính toán nhất và speedup tăng theo kích thước, nhưng
panel đường chéo được xử lý tuần tự và mỗi block cần `Allreduce`/`Allgatherv`.
Cuối quá trình còn gather ma trận nhân tử và giải tam giác ở rank 0. Các điểm
này giải thích efficiency thấp hơn Jacobi dù bài toán lớn hơn.

`communication_ms` là tổng thời gian các collective được đo trên rank chậm
nhất. Nó còn gồm một số broadcast và barrier trước mốc bắt đầu `solve_ms`, nên
không phải một thành phần con tuyệt đối của `solve_ms` và đôi lúc có thể lớn
hơn `solve_ms`. Chỉ số này dùng để so xu hướng giữa các rank, không dùng trực
tiếp như phần trăm thời gian giải.

## Phép thử SMT 32 rank

Campaign scratch so riêng 16 core vật lý với 32 hardware thread, ba lượt đo:

| Thuật toán | n | 16 rank (ms) | 32 rank (ms) | `t16/t32` |
|---|---:|---:|---:|---:|
| Jacobi | 1.024 | 20,950 | 25,741 | 0,814 |
| Jacobi | 4.096 | 306,456 | 286,543 | 1,069 |
| CG | 1.024 | 8,860 | 13,584 | 0,652 |
| CG | 4.096 | 115,734 | 97,890 | 1,182 |
| Blocked Cholesky | 1.024 | 44,146 | 48,867 | 0,903 |
| Blocked Cholesky | 4.096 | 1.810,187 | 2.767,454 | 0,654 |

SMT chỉ giúp nhẹ Jacobi và CG ở `n=4096`, nhưng làm chậm cả ba thuật toán ở
`n=1024` và làm Cholesky `n=4096` chậm khoảng 1,53 lần. Hardware thread không
tạo thêm execution core hoặc băng thông bộ nhớ; 32 rank còn làm tăng collective
và tranh chấp cache. Vì kết quả phụ thuộc thuật toán và kích thước, 32 rank
không được đưa vào đường scaling chính.

## Nguyên nhân giới hạn speedup

- Phần tuần tự và công việc chỉ rank 0 thực hiện đặt trần theo định luật Amdahl.
- Collective tăng theo số rank và xuất hiện trong từng vòng Jacobi/CG hoặc từng
  panel Cholesky.
- Các rank cùng dùng một socket và cùng tranh chấp cache/băng thông RAM; MPI
  trong một node không tạo thêm băng thông bộ nhớ như thêm node vật lý.
- `mpiexec`, tạo tiến trình, scatter/gather, I/O và kiểm tra nghiệm là chi phí
  cố định, đặc biệt rõ ở `n=1024`.
- Máy là VM KVM trên cloud. Nhiễu lịch chạy vẫn xuất hiện: spread min–max lớn
  nhất ở main là khoảng 33,5% cho Jacobi `n=1024`, 8 rank; vì vậy báo cáo dùng
  trung vị năm lượt và không dựa vào một lần chạy.

## Độ đúng

Mọi lượt đo kết thúc với trạng thái `success`. Phần dư tương đối lớn nhất là
`9,243e-11`; sai số nghiệm tương đối lớn nhất là `1,747e-10`. Số vòng không đổi
theo số rank: Jacobi cần 130/140/150 vòng và CG cần 31/33/33 vòng tương ứng với
`n=1024/4096/9604`. Cholesky hoàn tất trong một lần phân rã ở mọi cấu hình.

## Đánh giá và kết luận

MPI CPU đã đúng và cho scaling có ý nghĩa trên 16 core vật lý. Jacobi là thuật
toán phù hợp nhất với cách phân hoạch hiện tại; CG nhanh tuyệt đối nhưng dễ bị
collective và chi phí end-to-end giới hạn; Cholesky cần bài toán lớn mới bù được
panel synchronization. Kích thước `n=1024` không phù hợp để đánh giá speedup
toàn trình, còn `n=4096` và `9604` cho thấy lợi ích rõ ràng.

Không nên gọi máy này là “32-core”: nó có 16 core và 32 hardware thread. Kết
quả 32 rank chỉ có giá trị chẩn đoán SMT. Benchmark này cũng chỉ đại diện cho
MPI single-node; chưa đánh giá mạng giữa nhiều máy.

## Bằng chứng có thể kiểm tra lại

Kết quả chính nằm tại
`results/verified/lightning-mpi-cpu/lightning-data-prep-32cpu/dc2642bea16dd4699e1a6e9b4865aa9df27b692b/mpi-lightning-32-main-16core-v1/`.

- `raw.jsonl`: 486 bản ghi, SHA-256
  `a4bbcc5af02f4bdeb3884ec224f49f8f79ca1e7649ca4e7054cbbd514c50f363`;
- `summary/summary.csv`: 81 cấu hình;
- `summary/speedup.csv`: 72 cặp MPI/tuần tự;
- `summary/validation_report.json`: 405/405 measurement đạt;
- `logs/`: stdout/stderr của từng lượt;
- metadata môi trường:
  `benchmarks/environments/lightning-mpi-cpu-32-20261219.json`.

Campaign SMT nằm trong `results/scratch/`, có 96 bản ghi và SHA-256
`ae6bf861710aeedf581e5c52cb1069184966b8b35048dd2e8a5a1f31a725b732`.
Giá 2,22 credit/giờ là giá người dùng quan sát trên giao diện; số dư đầu phiên
không được cung cấp nên metadata để `null` và không suy đoán chi phí billing.
