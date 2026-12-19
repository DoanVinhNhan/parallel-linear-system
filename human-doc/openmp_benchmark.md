# Kết quả benchmark OpenMP trên Lightning AI 16 core vật lý

## Phạm vi và môi trường

Chiến dịch `openmp-lightning-16core-main-block64-v1` đo bản tuần tự và OpenMP
đã tối ưu tại commit `f611bf68f5e939fc2c3a8b352f799d7e6031f8eb`. Máy Lightning
Data prep là AMD EPYC 7B13, 16 core vật lý, 32 hardware thread, một socket,
một NUMA node và 125 GiB RAM. Main không dùng SMT: các mức luồng là
`1, 2, 4, 6, 8, 10, 12, 16`, với `OMP_DYNAMIC=FALSE`,
`OMP_PROC_BIND=close` và `OMP_PLACES=cores`.

Hai backend dùng G++ 13.3, native Release, LTO, FP64, cùng ba ma trận SPD,
nghiệm đầu, dung sai và phạm vi đo. Mỗi cấu hình có một warm-up và năm lượt đo.
Validation đạt 15/15, pilot đạt 108/108 và main đạt 405/405 measurement.

Pilot trên `n=4096`, 16 luồng cho Cholesky có median `solve_ms` là 581,306 ms
với block 32 và 561,951 ms với block 64. Block 64 nhanh hơn khoảng 3,3% và tốt
hơn ở phần lớn các mức 4--16 luồng, nên được khóa cho main.

## Hai loại speedup

Bản OpenMP 1 luồng nhanh hơn backend tuần tự riêng, đặc biệt ở Jacobi và CG,
do đường mã OpenMP đã gộp vùng song song và dùng SIMD khác với đường tuần tự.
Vì vậy báo cáo tách hai đại lượng:

\[
S_{\mathrm{app}}(p)=\frac{T_{\mathrm{sequential}}}{T_{\mathrm{OpenMP},p}},
\qquad
S_{\mathrm{scale}}(p)=\frac{T_{\mathrm{OpenMP},1}}{T_{\mathrm{OpenMP},p}},
\qquad
E_{\mathrm{scale}}(p)=\frac{S_{\mathrm{scale}}(p)}{p}.
\]

`S_app` trả lời bản OpenMP hoàn chỉnh nhanh hơn chương trình tuần tự bao nhiêu.
`S_scale` và `E_scale` mới được dùng để đánh giá khả năng mở rộng theo số core.
Nếu lấy backend tuần tự làm mẫu số efficiency, Jacobi có thể cho giá trị lớn
hơn 1 và gây hiểu sai là scaling siêu tuyến tính.

## Bảng thời gian Size × thread

Mọi giá trị dưới đây là median `solve_ms` của năm measurement, đơn vị ms.

### Jacobi

| n | Tuần tự | OMP 1 | OMP 2 | OMP 4 | OMP 6 | OMP 8 | OMP 10 | OMP 12 | OMP 16 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 180,313 | 71,918 | 36,020 | 18,506 | 13,387 | 11,191 | 8,813 | 7,722 | 7,073 |
| 4096 | 3190,346 | 1582,671 | 863,365 | 503,081 | 380,499 | 305,182 | 240,877 | 204,792 | 186,543 |
| 9604 | 18933,636 | 9342,556 | 4837,439 | 2781,751 | 2307,818 | 2461,436 | 2082,069 | 1773,087 | 1699,845 |

### Conjugate Gradient

| n | Tuần tự | OMP 1 | OMP 2 | OMP 4 | OMP 6 | OMP 8 | OMP 10 | OMP 12 | OMP 16 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 30,398 | 15,628 | 7,980 | 4,990 | 3,980 | 3,198 | 3,402 | 2,968 | 3,233 |
| 4096 | 551,586 | 339,150 | 185,911 | 109,787 | 90,079 | 91,251 | 66,120 | 46,492 | 38,357 |
| 9604 | 6850,888 | 1923,350 | 1048,770 | 604,203 | 553,200 | 518,925 | 485,159 | 410,062 | 379,547 |

### Blocked Cholesky

| n | Tuần tự | OMP 1 | OMP 2 | OMP 4 | OMP 6 | OMP 8 | OMP 10 | OMP 12 | OMP 16 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 113,017 | 111,346 | 58,334 | 31,549 | 23,830 | 19,707 | 18,345 | 15,747 | 13,786 |
| 4096 | 7385,593 | 7162,404 | 3790,876 | 1938,505 | 1320,358 | 1016,154 | 844,439 | 720,749 | 572,041 |
| 9604 | 96596,910 | 95520,655 | 51300,702 | 25982,510 | 17457,161 | 13211,058 | 10651,734 | 8936,305 | 6894,431 |

## Speedup và efficiency tại 16 core

| Thuật toán | n | solve OpenMP (ms) | Speedup ứng dụng | Speedup scaling | Efficiency scaling | Speedup total |
|---|---:|---:|---:|---:|---:|---:|
| Jacobi | 1024 | 7,073 | 25,495× | 10,169× | 0,636 | 11,037× |
| Jacobi | 4096 | 186,543 | 17,103× | 8,484× | 0,530 | 8,960× |
| Jacobi | 9604 | 1699,845 | 11,138× | 5,496× | 0,344 | 7,502× |
| CG | 1024 | 3,233 | 9,403× | 4,834× | 0,302 | 2,896× |
| CG | 4096 | 38,357 | 14,380× | 8,842× | 0,553 | 3,005× |
| CG | 9604 | 379,547 | 18,050× | 5,067× | 0,317 | 6,073× |
| Blocked Cholesky | 1024 | 13,786 | 8,198× | 8,077× | 0,505 | 4,172× |
| Blocked Cholesky | 4096 | 572,041 | 12,911× | 12,521× | 0,783 | 8,752× |
| Blocked Cholesky | 9604 | 6894,431 | 14,011× | 13,855× | 0,866 | 11,329× |

![Speedup OpenMP so với backend tuần tự](figures/openmp-application-speedup.svg)

![Strong scaling OpenMP](figures/openmp-scaling-speedup.svg)

![Efficiency strong scaling OpenMP](figures/openmp-scaling-efficiency.svg)

## Phân tích theo kích thước

### Kích thước 1024

Thời gian phần giải rất ngắn nên hàng rào, reduction và điều phối luồng chiếm
tỷ lệ lớn. CG đạt thời gian thấp nhất nhưng điểm tốt nhất là 12 luồng
(`2,968 ms`); tăng lên 16 luồng làm thời gian thành `3,233 ms`. Không nên dùng
riêng ca nhỏ để khẳng định số luồng tối ưu cho bài toán lớn.

### Kích thước 4096

Cả ba thuật toán tiếp tục giảm thời gian đến 16 luồng. Cholesky đạt scaling
12,521× và efficiency 0,783; Jacobi đạt 8,484× và 0,530; CG đạt 8,842× và
0,553. Đây là kích thước cân bằng giữa thời gian đủ dài và lưu lượng dữ liệu
chưa quá lớn.

### Kích thước 9604

Cholesky đạt kết quả mạnh nhất: scaling 13,855×, efficiency 0,866. Khối lượng
tính toán bậc ba và tái sử dụng dữ liệu trong block giúp che chi phí điều phối.

Jacobi và CG chỉ đạt efficiency 0,344 và 0,317. Hai phương pháp lặp chủ yếu
thực hiện phép nhân ma trận--vector đặc, sớm chạm giới hạn băng thông bộ nhớ;
CG còn có reduction và hàng rào ở mỗi vòng. Jacobi 8 luồng có độ trải min--max
lớn nhất, khoảng 50,1% median (`1902,490--3135,121 ms`), cho thấy nhiễu máy
cloud hoặc tranh chấp tài nguyên. Median vẫn được giữ, không xóa điểm xấu.

## So sánh ba thuật toán

- CG nhanh nhất về thời gian tuyệt đối ở cả ba kích thước: tại 16 core lần
  lượt là 3,233; 38,357 và 379,547 ms. Đây là lợi thế cho một hệ SPD đạt hội
  tụ sau 31--33 vòng, không bảo đảm cho mọi điều kiện số.
- Jacobi đơn giản và song song đều theo hàng nhưng cần 130--150 vòng. Nó có
  scaling tốt ở ca nhỏ/vừa, sau đó bị giới hạn bởi băng thông bộ nhớ.
- Blocked Cholesky chậm nhất cho một vế phải vì công việc bậc ba, nhưng scaling
  tốt nhất khi `n` lớn. Nếu cùng ma trận được dùng cho nhiều vế phải, chi phí
  phân tích nhân tử có thể được tái sử dụng; chiến dịch này chỉ đo một vế phải.

## So sánh OpenMP và MPI trên cùng máy

Hai chiến dịch dùng cùng CPU, dữ liệu, block 64, FP64 và tập 1--16 đơn vị xử
lý. Mã solver không thay đổi giữa commit MPI và OpenMP; commit OpenMP chỉ khóa
runner và chính sách gắn luồng. Cột `MPI/OpenMP` lớn hơn 1 nghĩa là OpenMP
nhanh hơn về thời gian tuyệt đối tại 16 đơn vị xử lý. Hai cột efficiency đều
lấy mốc một đơn vị của chính backend tương ứng: OpenMP 1 luồng hoặc MPI 1
rank, không lấy backend tuần tự riêng.

| Thuật toán | n | OpenMP 16 (ms) | MPI 16 (ms) | MPI/OpenMP | E OpenMP | E MPI |
|---|---:|---:|---:|---:|---:|---:|
| Jacobi | 1024 | 7,073 | 17,166 | 2,427× | 0,636 | 0,654 |
| Jacobi | 4096 | 186,543 | 241,439 | 1,294× | 0,530 | 0,828 |
| Jacobi | 9604 | 1699,845 | 1700,543 | 1,000× | 0,344 | 0,698 |
| CG | 1024 | 3,233 | 6,704 | 2,074× | 0,302 | 0,297 |
| CG | 4096 | 38,357 | 77,971 | 2,033× | 0,553 | 0,460 |
| CG | 9604 | 379,547 | 513,392 | 1,353× | 0,317 | 0,386 |
| Blocked Cholesky | 1024 | 13,786 | 37,226 | 2,700× | 0,505 | 0,184 |
| Blocked Cholesky | 4096 | 572,041 | 1425,172 | 2,491× | 0,783 | 0,287 |
| Blocked Cholesky | 9604 | 6894,431 | 15866,429 | 2,301× | 0,866 | 0,325 |

OpenMP nhanh hơn MPI ở tám ca và gần như bằng MPI ở Jacobi `n=9604`. MPI có
efficiency scaling cao hơn OpenMP cho Jacobi, nhưng rank 1 của MPI chậm hơn
OpenMP 1 luồng; vì vậy efficiency tốt hơn không đồng nghĩa thời gian tuyệt đối
thấp hơn. OpenMP dùng chung ma trận và vector trong một không gian địa chỉ,
tránh `Allgatherv`/`Allreduce` và sao chép panel giữa rank. Lợi thế này rõ nhất
ở Cholesky.

## Độ đúng và khả năng tái lập

- 486/486 `run_id` là duy nhất; 405/405 measurement có runner và solver cùng
  trạng thái thành công.
- Phần dư tương đối lớn nhất là `9,243e-11`; sai số nghiệm tương đối lớn nhất
  là `1,747e-10`.
- Jacobi luôn dùng 130/140/150 vòng; CG luôn dùng 31/33/33 vòng; Cholesky dùng
  một lần phân tích. Số vòng không thay đổi theo số luồng.
- Main kéo dài khoảng 46 phút 58 giây. `raw.jsonl` có SHA-256
  `9d503b8c76c808e197bbda69b03d6da17ee843253defa37d1e409c144aaf465e`.
- Archive tải từ Lightning và bản local cùng SHA-256
  `5d4759865355da0daba6c363a04ee030f0a10b3c66622023800647c1ae49b7ea`.
- Studio đã được dừng sau khi checksum khớp. Không suy đoán số credit đã dùng
  vì không có số dư đầu/cuối do người dùng cung cấp.

## Giới hạn và kết luận

Kết quả chỉ áp dụng cho một máy một socket, ba ma trận đặc cùng họ dữ liệu và
kernel tự viết. Chưa có hardware counter để tách băng thông, cache miss và chi
phí hàng rào; chưa đo SMT 32 luồng; chưa đo nhiều NUMA node. Năm lượt đủ cho
median nhưng ca cloud nhiễu vẫn cần trình bày min/max hoặc IQR.

Trên máy này, 16 core là lựa chọn tốt cho `n=4096` và `9604`, trừ CG nhỏ nên
dừng ở 12 luồng. OpenMP là backend CPU tốt hơn MPI về thời gian tuyệt đối cho
bài toán một node hiện tại. MPI vẫn có ý nghĩa để đánh giá phân phối dữ liệu
và làm nền cho nhiều tiến trình/nhiều máy; không nên chọn MPI thay OpenMP chỉ
dựa vào đường efficiency khi baseline rank 1 khác đáng kể.

Toàn bộ cấu hình, môi trường, log, dữ liệu thô và bảng tổng hợp nằm tại
`results/verified/lightning-openmp-cpu/lightning-data-prep-32cpu/`
`f611bf68f5e939fc2c3a8b352f799d7e6031f8eb/`
`openmp-lightning-16core-main-block64-v1/`.
