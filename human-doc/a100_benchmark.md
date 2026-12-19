# Kết quả benchmark trên Lightning AI A100

## 1. Phạm vi và môi trường

Phiên đo dùng một NVIDIA A100-SXM4 80 GB, compute capability 8.0, driver
595.91.07 và MIG tắt. Studio có 12 CPU logic trên 6 lõi vật lý Intel Xeon
2,20 GHz và khoảng 167 GiB RAM. Mọi phép tính dùng FP64, cùng dữ liệu, nghiệm
đầu, dung sai và kiểm tra cuối như chiến dịch L4.

Source ở commit `460b284d6e83d0b680a84f637fc11f5b0488b4c7` (`verify A100
build`) và worktree sạch khi runner bắt đầu. Binary đo được build lại trực tiếp
trên A100 bằng CUDA 13.0.88, G++ 13.3.0 và kiến trúc `sm_80`. Các binary
compile-only CUDA 12 từ CPU Studio không được dùng vì image A100 không có
`libcudart.so.12`; reconfigure sạch tránh trộn hai CUDA runtime.

Hai chiến dịch verified được giữ riêng:

1. `gpu-lightning-a100-main-v1` giữ đúng launch parameter của L4 để so sánh
   phần cứng có kiểm soát: 128 thread/block, Cholesky block 32.
2. `gpu-lightning-a100-tuned-v1` chỉ chạy CUDA với cấu hình chọn từ tuning:
   Jacobi 128 thread/block, CG 512 thread/block, Cholesky 256 thread/block và
   block 16.

## 2. Các cổng kiểm chứng

- CTest Debug và Release đều đạt 3/3.
- Compute Sanitizer 2025.3.1.0 báo 0 lỗi ở `memcheck`, `initcheck`,
  `synccheck`; `racecheck` báo 0 hazard, 0 lỗi và 0 cảnh báo.
- Validation đạt 3/3 warm-up và 3/3 lượt đo.
- Tuning đạt 40/40 warm-up và 120/120 lượt đo.
- Main đạt 27/27 warm-up và 135/135 lượt đo.
- Tuned đạt 9/9 warm-up và 45/45 lượt đo.

Chiến dịch main có 27 cấu hình, 162 `run_id` duy nhất, 27 dòng thống kê và 18
cặp speedup. Thời gian chạy main là 26,31 phút. Phần lớn thời gian này nằm ở
Cholesky tuần tự `n=9604`, không nằm ở GPU.

## 3. Thời gian phần giải và speedup trên A100 Studio

Các số dưới đây là trung vị của năm lượt đo. Speedup dùng bản tuần tự chạy trên
chính A100 Studio làm mẫu số; vì vậy đây là so sánh backend trong cùng môi
trường, không trộn CPU của L4 với GPU của A100.

| Thuật toán | n | Tuần tự solve (ms) | OpenMP solve (ms) | CUDA solve (ms) | OpenMP speedup | CUDA speedup |
|---|---:|---:|---:|---:|---:|---:|
| Jacobi | 1.024 | 208,820 | 20,324 | 2,017 | 10,275× | 103,529× |
| Jacobi | 4.096 | 4.217,959 | 825,122 | 14,840 | 5,112× | 284,227× |
| Jacobi | 9.604 | 24.886,603 | 4.443,675 | 75,944 | 5,600× | 327,695× |
| CG | 1.024 | 46,803 | 7,064 | 2,451 | 6,626× | 19,095× |
| CG | 4.096 | 935,591 | 457,591 | 5,331 | 2,045× | 175,498× |
| CG | 9.604 | 5.107,204 | 1.035,599 | 17,680 | 4,932× | 288,874× |
| Blocked Cholesky | 1.024 | 181,072 | 20,906 | 7,938 | 8,661× | 22,811× |
| Blocked Cholesky | 4.096 | 12.391,276 | 2.201,952 | 118,830 | 5,627× | 104,277× |
| Blocked Cholesky | 9.604 | 162.182,327 | 18.287,471 | 940,295 | 8,868× | 172,480× |

![Speedup phần giải trên A100](figures/a100-solve-speedup.svg)

CUDA speedup rất lớn vì A100 có phần cứng FP64 mạnh, trong khi bản CPU tuần tự
chỉ dùng một luồng của CPU 2,20 GHz. Đây không phải tuyên bố rằng mọi hệ thống
A100 đều nhanh hơn mọi CPU đúng các tỷ lệ trên; mẫu số gắn với CPU của Studio
này.

## 4. Thời gian end-to-end

`solve_ms` đo phần giải. `total_ms` còn gồm đọc dữ liệu, cấp phát, khởi tạo CUDA
context, truyền dữ liệu và validation. Mỗi lượt chạy nằm trong một tiến trình
riêng nên chi phí khởi tạo GPU là chi phí thật của giao thức hiện tại.

| Thuật toán | n | Tuần tự total (ms) | OpenMP total (ms) | CUDA total (ms) | OpenMP total speedup | CUDA total speedup |
|---|---:|---:|---:|---:|---:|---:|
| Jacobi | 1.024 | 217,325 | 29,070 | 268,076 | 7,476× | 0,811× |
| Jacobi | 4.096 | 4.384,393 | 991,769 | 487,313 | 4,421× | 8,997× |
| Jacobi | 9.604 | 25.772,513 | 5.342,705 | 1.534,087 | 4,824× | 16,800× |
| CG | 1.024 | 61,112 | 20,026 | 270,255 | 3,052× | 0,226× |
| CG | 4.096 | 1.363,909 | 863,956 | 722,559 | 1,579× | 1,888× |
| CG | 9.604 | 7.024,475 | 2.872,809 | 2.445,670 | 2,445× | 2,872× |
| Blocked Cholesky | 1.024 | 201,956 | 39,034 | 285,100 | 5,174× | 0,708× |
| Blocked Cholesky | 4.096 | 12.929,009 | 2.778,425 | 831,496 | 4,653× | 15,549× |
| Blocked Cholesky | 9.604 | 164.721,139 | 20.723,996 | 3.429,404 | 7,948× | 48,032× |

![Speedup end-to-end trên A100](figures/a100-total-speedup.svg)

Ở `n=1024`, CUDA thua end-to-end ở cả ba thuật toán dù phần giải nhanh. Khoảng
250 ms cấp phát/khởi tạo lớn hơn toàn bộ bản CPU nhỏ. Khi `n` tăng, chi phí cố
định được khấu hao và CUDA thắng rõ. CG vẫn có total speedup thấp nhất vì ngoài
I/O và validation, CG cổ điển cần reduction và đồng bộ scalar ở mỗi vòng.

## 5. Efficiency OpenMP

Efficiency OpenMP bằng speedup phần giải chia 12 luồng. Không tính “efficiency
CUDA = speedup / threads-per-block” vì CUDA thread không tương đương một lõi
CPU độc lập.

| Thuật toán | n=1.024 | n=4.096 | n=9.604 |
|---|---:|---:|---:|
| Jacobi | 0,856 | 0,426 | 0,467 |
| CG | 0,552 | 0,170 | 0,411 |
| Blocked Cholesky | 0,722 | 0,469 | 0,739 |

![Efficiency OpenMP trên A100 Studio](figures/a100-openmp-efficiency.svg)

CPU có 6 lõi vật lý và SMT 2 chiều. Vì vậy 12 luồng không cung cấp 12 lõi tính
toán độc lập. CG `n=4096` có efficiency thấp nhất do GEMV, reduction, hàng rào
và cạnh tranh băng thông; Cholesky lớn tái sử dụng dữ liệu tốt hơn nên đạt
efficiency cao nhất ở `n=9604`.

## 6. Kết quả tuning A100

Tuning chỉ dùng `n=1024` và `n=4096`; `n=9604` được giữ độc lập để kiểm tra khả
năng khái quát. Bảng dưới so chiến dịch tuned với cấu hình đối chứng 128
thread/block, Cholesky block 32. Tỷ lệ lớn hơn 1 nghĩa là tuned nhanh hơn.

| Thuật toán | n | Đối chứng (ms) | Tuned (ms) | Tỷ lệ đối chứng/tuned | Thay đổi tuned |
|---|---:|---:|---:|---:|---:|
| Jacobi | 1.024 | 2,017 | 2,042 | 0,988× | -1,21% |
| Jacobi | 4.096 | 14,840 | 14,853 | 0,999× | -0,08% |
| Jacobi | 9.604 | 75,944 | 75,935 | 1,000× | +0,01% |
| CG | 1.024 | 2,451 | 2,242 | 1,093× | +8,55% |
| CG | 4.096 | 5,331 | 5,182 | 1,029× | +2,79% |
| CG | 9.604 | 17,680 | 17,862 | 0,990× | -1,03% |
| Blocked Cholesky | 1.024 | 7,938 | 7,922 | 1,002× | +0,21% |
| Blocked Cholesky | 4.096 | 118,830 | 106,918 | 1,111× | +10,03% |
| Blocked Cholesky | 9.604 | 940,295 | 870,139 | 1,081× | +7,46% |

Kết luận tuning:

- Jacobi giữ 128 thread/block; chênh lệch tuned chỉ là nhiễu đo.
- CG 512 thread/block tốt cho bài nhỏ nhưng không khái quát sang `n=9604`.
  Không nên thay cấu hình đối chứng 128 bằng 512 như một mặc định chung.
- Cholesky 256 thread/block, block 16 cải thiện rõ ở hai bài lớn và là cấu hình
  A100-specific có ý nghĩa nhất.

Việc giữ campaign tuned riêng giúp không làm mất đối chứng L4–A100 và tránh
chọn cấu hình sau khi đã nhìn kết quả `n=9604`.

## 7. So sánh L4 và A100

Chỉ so `solve_ms` CUDA của hai chiến dịch đối chứng, vì chúng dùng cùng launch
parameter, dữ liệu và FP64. Không so speedup trực tiếp giữa hai Studio: CPU L4
có 8 luồng, CPU A100 có 12 luồng và thời gian CPU khác nhau.

| Thuật toán | n | L4 CUDA (ms) | A100 CUDA (ms) | A100 nhanh hơn L4 |
|---|---:|---:|---:|---:|
| Jacobi | 1.024 | 2,756 | 2,017 | 1,367× |
| Jacobi | 4.096 | 80,211 | 14,840 | 5,405× |
| Jacobi | 9.604 | 498,725 | 75,944 | 6,567× |
| CG | 1.024 | 2,615 | 2,451 | 1,067× |
| CG | 4.096 | 19,373 | 5,331 | 3,634× |
| CG | 9.604 | 104,842 | 17,680 | 5,930× |
| Blocked Cholesky | 1.024 | 11,490 | 7,938 | 1,447× |
| Blocked Cholesky | 4.096 | 173,622 | 118,830 | 1,461× |
| Blocked Cholesky | 9.604 | 1.335,104 | 940,295 | 1,420× |

Jacobi và CG tăng khoảng cách khi kích thước lớn vì bài nhỏ bị overhead chi
phối, còn A100 có băng thông và FP64 tốt hơn L4. Cholesky hiện chỉ nhanh hơn
khoảng 1,42–1,46 lần ở mọi kích thước. Điều này cho thấy kernel Cholesky tự
viết với tile nhỏ, nhiều pha đồng bộ và xử lý panel chưa khai thác hết năng lực
FP64 của A100; phần tuned block 16 cải thiện nhưng vẫn chưa tương đương thư
viện chuyên dụng như cuSOLVER.

## 8. Độ đúng

Mọi lượt main và tuned kết thúc với `success`. Ba backend có cùng số vòng:

- Jacobi: 130, 140 và 150 vòng;
- CG: 31, 33 và 33 vòng;
- Cholesky: một lần phân tích và hai phép thế.

Trong 135 lượt đo main, phần dư tương đối lớn nhất là `9,243e-11` và sai số
nghiệm tương đối lớn nhất là `1,747e-10`. Cholesky, Jacobi và CG đều qua ngưỡng
của runner; sai khác làm tròn giữa backend phù hợp với thứ tự reduction FP64
khác nhau.

## 9. Chi phí và giới hạn diễn giải

Khoảng từ lúc metadata A100 được chụp đến khi xác nhận Studio `Stopped` là
47,37 phút. Với giá 2,71 credit/giờ do người dùng quan sát, phép nhân thời gian
cho ước tính danh nghĩa khoảng 2,14 credit. Đây không phải hóa đơn: API không
chụp được số dư cuối nên báo cáo không khẳng định chi phí thực tế.

Các giới hạn chính:

- Kết quả chỉ dùng một A100; không đo multi-GPU scaling.
- Main campaign bị thời gian CPU tuần tự chi phối, nên nâng GPU không rút ngắn
  toàn bộ chiến dịch nếu vẫn giữ đối chứng CPU đủ năm lượt.
- Mỗi lượt CUDA tạo tiến trình mới; ứng dụng giữ context lâu dài sẽ có total
  time khác và cần một phép đo riêng.
- Không dùng cuBLAS, cuSOLVER, CUDA Graph hay pipelined CG. Nếu thêm, phải coi
  là backend hoặc thí nghiệm riêng.

## 10. Bằng chứng có thể kiểm tra lại

Kết quả verified nằm tại:

`results/verified/lightning-a100/lightning-a100-80gb/460b284d6e83d0b680a84f637fc11f5b0488b4c7/`

- main `raw.jsonl`: 162 bản ghi, SHA-256
  `0408bf62b51ab78ee42076f5daa57774f4ac44fbf7ef931475e9546ce4ed09c8`;
- tuned `raw.jsonl`: 54 bản ghi, SHA-256
  `231dd15019b56c36c104df47ebed6de253cfb7219454c045d680477a5ecaa123`;
- cấu hình tuned: SHA-256
  `f40609356819d5ff1802fcb9ca8b5ea554375f2412a71fbf9fcfbb82d07d4b57`;
- tổng cộng 446 tệp verified, khoảng 1,4 MiB;
- metadata đầy đủ ở
  `benchmarks/environments/lightning-a100-20261219.json`;
- validation và tuning scratch được đồng bộ local nhưng không commit do quy
  ước `.gitignore` cho `results/scratch/`.

Hai archive truyền từ Lightning về local khớp SHA-256 nguồn. Sau khi đồng bộ,
Lightning SDK xác nhận Studio ở trạng thái `Stopped` và không còn gắn máy.
