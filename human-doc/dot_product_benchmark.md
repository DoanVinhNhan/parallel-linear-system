# Benchmark tích vô hướng OpenMP và MPI

## 1. Phạm vi

Thí nghiệm đo riêng phép tích vô hướng FP64 trên một node Lightning AI. Hai
vector được sinh theo cùng một công thức xác định ở ngoài vùng đo. Mỗi cấu hình
có một lượt làm nóng và năm lượt đo; các bảng dưới đây dùng trung vị
`solve_ms`.

Vùng đo của OpenMP gồm vòng `parallel for simd reduction`. Vùng đo của MPI gồm
phát kích thước, hai `MPI_Scatterv`, tích vô hướng cục bộ và
`MPI_Allreduce`. Thời gian khởi động `mpiexec` và sinh vector không nằm trong
`solve_ms`.

## 2. Môi trường và tính tái lập

- Lightning Data prep `n2d-standard-32` trên Google Cloud;
- AMD EPYC 7B13, 16 lõi vật lý, 32 luồng phần cứng, một NUMA node;
- RAM quan sát 125,8 GiB;
- g++ 13.3.0, OpenMP 4.5, OpenMPI 4.1.6, CMake 3.28.3, Ninja 1.11.1;
- commit nguồn `81ebcebfad432f939aecdb790ccee803e86d134c`;
- các mức song song `{1, 2, 4, 6, 8, 10, 12, 16}`, mỗi luồng/rank gắn vào
  một lõi;
- ba độ dài vector `2^20`, `2^24`, `2^26`, tương ứng tổng dung lượng hai
  vector là 16 MiB, 256 MiB và 1 GiB.

Cả 255 lượt đo đều đạt, sai số tuyệt đối bằng 0 và không có stderr.
`raw.jsonl` có SHA-256
`2c49c802a5accc774a6c0cc27a991c42accbb6f153cb2a142200fc6b8e91ecf0`.

## 3. Thời gian OpenMP

Đơn vị trong bảng là mili giây. Cột `Seq.` là bản tuần tự native Release;
các cột còn lại là số luồng của bản OpenMP.

| Độ dài vector | Seq. | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 16 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2^20` | 1.017 | 1.030 | 0.709 | **0.597** | 0.853 | 1.467 | 0.978 | 2.614 | 1.923 |
| `2^24` | 17.952 | 16.896 | 9.615 | 7.350 | 6.772 | 6.892 | 6.130 | **5.446** | 6.507 |
| `2^26` | 74.955 | 67.047 | 36.471 | 28.655 | 24.812 | 26.582 | 20.484 | 18.570 | **16.523** |

Vector `2^20` quá nhỏ để dùng nhiều luồng: điểm tốt nhất là bốn luồng và từ
sáu luồng trở lên thời gian dao động mạnh. Với `2^24`, băng thông bộ nhớ đã là
giới hạn chính và điểm tốt nhất nằm ở 12 luồng. Chỉ `2^26` còn cải thiện tới
16 luồng, đạt 4,536 lần so với bản tuần tự và 4,058 lần so với OpenMP một
luồng.

## 4. Thời gian MPI

Cột `Seq.` vẫn là bản tuần tự; các cột còn lại là số MPI rank. Hai lần
phân phối vector và lần gộp cuối đều được tính trong thời gian.

| Độ dài vector | Seq. | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 16 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2^20` | 1.017 | 11.768 | 7.852 | 5.673 | 5.301 | 4.814 | 4.676 | **4.345** | 4.665 |
| `2^24` | 17.952 | 223.293 | 131.464 | 87.866 | 74.624 | 71.863 | 63.120 | 70.331 | **61.600** |
| `2^26` | 74.955 | 863.586 | 538.992 | 370.914 | 310.275 | 280.495 | 264.010 | **255.298** | 267.521 |

MPI có strong scaling thật: so với MPI một rank, điểm tốt nhất đạt lần lượt
2,708; 3,625 và 3,383 lần. Tuy nhiên, ngay cả điểm MPI tốt nhất vẫn chậm hơn
bản tuần tự vì mỗi lời gọi phải cấp phát vùng cục bộ, sao chép cả hai vector
bằng `Scatterv`, rồi mới gộp một scalar bằng `Allreduce`.

## 5. Speedup và hiệu suất

`Speedup/Seq.` dùng bản tuần tự làm mốc. `Strong speedup` dùng một luồng
OpenMP hoặc một MPI rank của chính mô hình làm mốc. Hiệu suất bằng strong
speedup chia số đơn vị xử lý tại điểm tốt nhất.

| Độ dài | Mô hình | Điểm tốt nhất | Thời gian (ms) | Speedup/Seq. | Strong speedup | Hiệu suất |
|---:|---|---:|---:|---:|---:|---:|
| `2^20` | OpenMP | 4 luồng | 0.597 | 1.703 | 1.724 | 0.431 |
| `2^20` | MPI | 12 rank | 4.345 | 0.234 | 2.708 | 0.226 |
| `2^24` | OpenMP | 12 luồng | 5.446 | 3.297 | 3.103 | 0.259 |
| `2^24` | MPI | 16 rank | 61.600 | 0.291 | 3.625 | 0.227 |
| `2^26` | OpenMP | 16 luồng | 16.523 | 4.536 | 4.058 | 0.254 |
| `2^26` | MPI | 12 rank | 255.298 | 0.294 | 3.383 | 0.282 |

Ở đúng 16 đơn vị xử lý, OpenMP nhanh hơn MPI 2,43 lần với `2^20`, 9,47 lần
với `2^24` và 16,19 lần với `2^26`. Khoảng cách tăng theo kích thước vì MPI
phải sao chép ngày càng nhiều dữ liệu từ rank 0 trong mỗi lời gọi.

![Speedup so với bản tuần tự](figures/dot-product-application-speedup.svg)

![Strong-scaling speedup](figures/dot-product-scaling-speedup.svg)

![Hiệu suất strong scaling](figures/dot-product-scaling-efficiency.svg)

## 6. Nguyên nhân giới hạn speedup

Mỗi phần tử chỉ tạo một phép nhân và một phép cộng nhưng đọc 16 byte từ hai
vector, tức cường độ tính toán xấp xỉ 0,125 FLOP/byte. Bài toán vì thế bị giới
hạn bởi băng thông bộ nhớ trước khi dùng hết năng lực tính toán của 16 lõi.
Đây là lý do hiệu suất OpenMP ở tải lớn nhất chỉ còn khoảng 0,254 dù thời
gian vẫn giảm tới 16 luồng.

Với vector nhỏ, chi phí tạo/đánh thức nhóm luồng và reduction lớn so với phần
nhân--cộng. Các điểm từ 6 đến 16 luồng vì vậy không đơn điệu và có độ phân tán
lớn. Không nên dùng `2^20` để kết luận khả năng mở rộng cực đại của máy.

MPI chịu thêm hai loại chi phí. Thứ nhất, giao diện hiện tại nhận hai vector
đầy đủ ở rank 0 nên phải phân phối lại dữ liệu trong mỗi lời gọi. Thứ hai, mỗi
rank cấp phát hai vector cục bộ trước khi tính. Tăng số rank rút ngắn phần tính
cục bộ nhưng không loại bỏ lượng dữ liệu phải sao chép và chi phí của các
phép giao tiếp tập thể. Vì vậy, đường MPI bão hòa quanh 10--16 rank và không
vượt bản tuần tự.

Nếu tích vô hướng nằm bên trong một bộ giải MPI mà các vector đã được phân tán,
một API nhận trực tiếp đoạn cục bộ rồi chỉ `Allreduce` scalar sẽ đo một phạm vi
khác và có thể nhanh hơn nhiều. Kết quả hiện tại đo toàn bộ đường chạy từ đầu
vào tập trung ở rank 0 tới kết quả cuối, đúng với API đã cài đặt.

## 7. Kết luận

Trên một máy chia sẻ bộ nhớ, OpenMP là lựa chọn phù hợp cho tích vô hướng độc
lập. Kích thước càng lớn thì chi phí cố định càng lùi lại, nhưng speedup cuối
cùng vẫn bị chặn bởi băng thông nhớ. MPI có strong scaling nội bộ nhưng không
có speedup ứng dụng trong thiết kế phân phối dữ liệu hiện tại; giá trị của kết
quả MPI là chỉ rõ chi phí cần loại bỏ nếu sau này chuyển sang dữ liệu phân tán
được giữ lại qua nhiều phép toán.

Kết quả CUDA độc lập trên NVIDIA L4, với phạm vi kernel và toàn bộ lời gọi được
tách riêng, nằm trong
[`dot_product_gpu_benchmark.md`](dot_product_gpu_benchmark.md).
