# Kế hoạch benchmark OpenMP trên Lightning AI 16 core vật lý

## Mục tiêu

Chạy lại bản CPU tuần tự và OpenMP đã tối ưu trên cùng máy Lightning AI đã
dùng cho MPI. Máy được đo ở phiên MPI là AMD EPYC 7B13, 16 core vật lý, 32
hardware thread, một socket và một NUMA node. Kết quả mới thay thế việc suy
rộng từ benchmark CPU miễn phí 4 logical CPU ở commit cũ.

Chiến dịch trả lời ba câu hỏi:

- thời gian giải thay đổi thế nào khi tăng số core OpenMP;
- speedup và efficiency của Jacobi, CG và Blocked Cholesky khác nhau ra sao;
- với cùng máy, OpenMP khác MPI ở chi phí đồng bộ và giới hạn scaling nào.

## Chính sách luồng

Main chỉ dùng các mức `1, 2, 4, 6, 8, 10, 12, 16`. Mỗi luồng được đặt trên
một core vật lý bằng:

```text
OMP_DYNAMIC=FALSE
OMP_PROC_BIND=close
OMP_PLACES=cores
OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
```

Không dùng 32 luồng trong main vì đó là hai hardware thread trên mỗi core.
Khác với MPI, một luồng OpenMP có thể chạy trên cả hai hardware thread trong
một place kiểu `core`, nhưng `close` và số luồng không vượt 16 bảo đảm mỗi
luồng được gán một core riêng trước khi dùng lại core.

## Cấu hình đo

Tất cả bản chạy dùng native Release, FP64, cùng ba ma trận `n=1024`, `4096`,
`9604`, cùng nghiệm đầu, dung sai và quy tắc dừng. Mỗi cấu hình main có một
warm-up và năm measurement. Tuần tự và OpenMP dùng cùng compiler, cùng mức
tối ưu và cùng block size khi tính speedup.

Trình tự chạy:

1. xác nhận lại topology, compiler và trạng thái Git;
2. build, CTest Debug/native Release và smoke test;
3. validation trên `n=1024` với 1, 2, 4 và 16 luồng;
4. pilot trên `n=4096` với toàn bộ dãy luồng;
5. trong pilot, so sánh Blocked Cholesky block 32 và 64 rồi khóa đúng một giá
   trị trước main;
6. chạy đúng một main campaign, tải kết quả, xác minh checksum và dừng Studio.

Hai cấu hình main block 32/64 được chuẩn bị trước để campaign được chọn vẫn
chạy từ worktree sạch. Cấu hình thua ở pilot không được chạy main.

## Tiêu chuẩn chấp nhận

- mọi measurement có `runner_status=passed` và solver trả `success`;
- số vòng Jacobi/CG không đổi theo số luồng trên cùng dữ liệu;
- phần dư và sai số nghiệm cuối đạt cùng ngưỡng với bản tuần tự;
- có đúng năm measurement hợp lệ cho mỗi cấu hình main;
- speedup dùng median tuần tự chia median OpenMP cùng kích thước và block;
- efficiency bằng speedup chia số luồng vật lý;
- lưu cả `solve_ms`, `total_ms`, min/max, IQR, log và các điểm scaling kém.

## Ngân sách và dừng khẩn cấp

Giá 2,22 credit/giờ là giá người dùng quan sát trên giao diện, không phải số
liệu billing đo được. Validation và pilot phải hoàn thành trước main. Nếu có
lỗi đúng, topology khác 16 core vật lý, hoặc runtime main có dấu hiệu vượt hai
giờ thì dừng, giữ kết quả bằng `--resume`, tải phần đã có và không tiếp tục chỉ
để tạo đủ bảng.
