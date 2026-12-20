# Kế hoạch benchmark tích vô hướng OpenMP và MPI trên Lightning AI

## Mục tiêu

Đo tích vô hướng FP64 trên đúng máy Lightning Data prep đã xác nhận có 16 core
vật lý, 32 hardware thread, một socket và một NUMA node. Chiến dịch so sánh ba
đường chạy tuần tự, OpenMP và MPI; không trộn số liệu của ba bộ giải hệ vào
phần này.

OpenMP và MPI cùng dùng các mức song song
`{1, 2, 4, 6, 8, 10, 12, 16}`. Mỗi luồng hoặc rank được gắn vào một core vật
lý. Điểm 32 hardware thread không thuộc benchmark chính.

## Đầu vào có thể tái lập

Chương trình tự sinh hai vector độ dài `n` ở ngoài vùng đo:

```text
x[i] = 1 + i mod 7
y[i] = 1 + i mod 11
```

Mọi phần tử là số nguyên biểu diễn chính xác bằng FP64. Tổng tham chiếu được
tích lũy bằng số nguyên 64 bit trong lúc sinh dữ liệu, nên mỗi lượt chạy có thể
kiểm tra chính xác kết quả mà không cần lưu các tệp vector lớn.

Ba kích thước chính là:

| Độ dài vector | Dung lượng hai vector FP64 | Vai trò |
|---:|---:|---|
| `2^20 = 1.048.576` | 16 MiB | thấy chi phí tạo nhóm luồng và collective |
| `2^24 = 16.777.216` | 256 MiB | vượt xa cache riêng, bắt đầu bị giới hạn băng thông nhớ |
| `2^26 = 67.108.864` | 1 GiB | tải lớn để quan sát điểm bão hòa băng thông |

## Phạm vi thời gian đo

`solve_ms` không gồm sinh dữ liệu và không gồm thời gian khởi động tiến trình.

- Tuần tự: vòng nhân–cộng trên toàn bộ hai vector.
- OpenMP: tạo/đánh thức nhóm luồng, vòng `parallel for simd reduction` và bước
  gộp cuối.
- MPI: phát kích thước, hai `MPI_Scatterv`, tích vô hướng cục bộ và
  `MPI_Allreduce`. Thời gian báo cáo là giá trị lớn nhất giữa các rank.

Vì vậy có hai cách đọc kết quả MPI. `solve_speedup` so toàn bộ đường chạy MPI
với bản tuần tự; `solve_scaling_speedup` dùng MPI một rank làm mốc để đánh giá
khả năng mở rộng riêng của mô hình MPI. Không dùng thời gian khởi động
`mpiexec` để tính hai chỉ số này.

## Trình tự sau khi bật Studio

1. Khởi động máy Data prep 32 CPU và xác nhận lại topology 16 core vật lý.
2. Dùng clone sạch của commit đã push; build ba preset native Release và preset
   kiểm thử OpenMP/MPI.
3. Chạy CTest trước benchmark.
4. Chạy campaign validation gồm `n=17` và `n=2^20`, với OpenMP/MPI ở 1 và 16
   đơn vị xử lý.
5. Chỉ khi mọi kết quả validation chính xác mới chạy campaign verified 51 cấu
   hình, mỗi cấu hình một warm-up và năm lượt đo.
6. Kiểm tra 255 measurement, bảng tổng hợp, checksum và log; tải kết quả về
   local rồi dừng Studio.
7. Từ `speedup.csv` và `scaling.csv`, tạo lại ba biểu đồ bằng
   `plot_dot_product_results.py` và viết báo cáo riêng cho tích vô hướng.

Các lệnh benchmark là:

```bash
python3 benchmarks/runner/run_dot_product.py \
  configs/benchmark/dot-product-lightning-16core-validation.json

python3 benchmarks/runner/run_dot_product.py \
  configs/benchmark/dot-product-lightning-16core-main.json
```

Campaign chính có 51 cấu hình, 51 warm-up và 255 measurement. Kết quả phải có
51 dòng `summary.csv`, 48 dòng `speedup.csv` và 48 dòng `scaling.csv`.

## Điều kiện chấp nhận và dừng

- Cả ba preset build thành công; CTest OpenMP và MPI đều đạt.
- Mọi lượt đo trả `success`, sai số tuyệt đối bằng 0 và mỗi cấu hình có đúng
  năm measurement.
- Metadata ghi đúng CPU, compiler, OpenMP/MPI, binary và commit nguồn.
- Dừng trước main nếu topology thay đổi, binding thất bại, validation sai hoặc
  worktree không sạch.
- Speedup thấp không phải lỗi: tích vô hướng có cường độ tính toán thấp và có
  thể bão hòa băng thông bộ nhớ sớm.

## Trạng thái thực hiện

Chiến dịch đã hoàn tất trên commit `81ebceb`: ba preset native Release build
thành công; CTest đạt 2/2 cho tuần tự, 2/2 cho OpenMP và 6/6 cho MPI;
validation đạt 10/10; main đạt 255/255 measurement. Archive tải về khớp
checksum và Studio đã được xác nhận `Stopped`. Kết quả và phân tích nằm trong
[`dot_product_benchmark.md`](dot_product_benchmark.md).
