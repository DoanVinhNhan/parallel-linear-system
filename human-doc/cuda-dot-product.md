# Tối ưu CUDA cho tích vô hướng

## 1. Phạm vi

Tài liệu này mô tả bản CUDA của phép tích vô hướng

\[
s=x^Ty=\sum_{i=0}^{n-1}x_i y_i.
\]

Phép toán này vừa được chạy độc lập, vừa là nền tảng để tính chuẩn phần dư
trong Jacobi và các đại lượng vô hướng của CG. Mã dùng FP64, chấp nhận kích
thước không chia hết cho số thread và không dùng phép cộng nguyên tử vào một
biến chung.

## 2. Song song đúng là như thế nào?

Mỗi thread đọc một số cặp phần tử có chỉ số khác nhau và cộng chúng vào biến
cục bộ. Sau đó kết quả được gộp theo hai cấp:

1. các thread trong cùng warp gộp tổng bằng lệnh shuffle;
2. warp đầu tiên gộp các tổng của từng warp trong block.

Mỗi block chỉ ghi một tổng riêng nên không có hai block cùng ghi một ô nhớ.
Nếu còn nhiều tổng riêng, một kernel tiếp theo tiếp tục gộp cho đến khi còn một
giá trị. Ranh giới giữa hai kernel là điểm đồng bộ toàn GPU; vì vậy kernel sau
không đọc tổng riêng khi kernel trước chưa hoàn thành.

Phép cộng số thực phụ thuộc thứ tự. Kết quả CUDA có thể khác vài đơn vị làm
tròn so với CPU dù không có lỗi đồng bộ. Kiểm thử phải dùng sai số cho phép,
không yêu cầu hai kết quả giống từng bit.

## 3. Bản CUDA ban đầu

Bản đầu đã có những lựa chọn đúng cần giữ lại:

- mỗi thread nạp tối đa hai phần tử liền nhau rồi tiếp tục theo bước nhảy của
  toàn grid;
- số block được giới hạn để mỗi block có thể xử lý nhiều đoạn khi vector lớn;
- mỗi block tạo một tổng riêng và reduction được lặp nhiều tầng;
- hai vùng nhớ tổng tạm được cấp phát một lần rồi luân phiên sử dụng;
- không dùng `atomicAdd` cho từng tích cục bộ;
- cùng một hàm reduction được Jacobi và CG dùng lại.

Hạn chế của bản này là mọi mức của cây reduction đều ghi rồi đọc shared
memory, kèm một lần đồng bộ block ở mỗi mức. Khi còn ít giá trị trong một warp,
các lần đồng bộ và truy cập shared memory đó không còn cần thiết.

## 4. Các thay đổi đã thực hiện

### 4.1. Gộp trong warp bằng shuffle

Tổng cục bộ của từng thread được gộp bằng `__shfl_down_sync`. Giá trị được
truyền trực tiếp giữa các lane trong warp, không phải đi qua shared memory và
không cần `__syncthreads()` ở từng bước.

### 4.2. Shared memory chỉ giữ tổng của từng warp

Lane đầu của mỗi warp ghi một giá trị vào shared memory. Warp đầu đọc các giá
trị này và thực hiện một reduction cuối. Mỗi block chỉ cần hai điểm đồng bộ:
một điểm sau khi các warp ghi tổng và một điểm sau khi warp đầu ghi tổng của
block.

### 4.3. Giữ các tối ưu đã có

Mỗi thread vẫn nạp hai phần tử ở lần đầu để giảm số block cần thiết. Các lần
nạp trong cùng warp đi qua các địa chỉ liên tiếp. Workspace vẫn được tái sử
dụng trong toàn bộ phép giải Jacobi hoặc CG; không có cấp phát bộ nhớ ở giữa
các vòng lặp.

## 5. Cấu trúc CUDA sau tối ưu

```text
mỗi thread: cộng các tích thuộc phần việc của mình
mỗi warp: shuffle để tạo một tổng warp
lane 0: ghi tổng warp vào shared memory
warp 0: gộp các tổng warp thành tổng block
thread 0: ghi tổng block ra workspace
nếu còn nhiều tổng: chạy kernel gộp tầng tiếp theo
sao chép một scalar về host khi thuật toán cần dùng nó
```

Kích thước thread block được kiểm tra là lũy thừa của hai trong khoảng từ 32
đến 1024. Các giá trị 64, 128, 256 và 512 sẽ được so sánh trên L4 thay vì chốt
theo suy đoán.

## 6. Những điểm chưa tối ưu hoàn toàn

- Phép tích vô hướng độc lập vẫn cấp phát và truyền hai vector trong mỗi lần
  gọi vì giao diện hiện tại nhận dữ liệu ở host. Trong Jacobi và CG, dữ liệu đã
  ở device nên không chịu chi phí này.
- Scalar cuối được đưa về host và đồng bộ stream. CG cổ điển cần scalar để tính
  `alpha` hoặc `beta`, nhưng đây vẫn là một điểm chờ toàn GPU.
- Mã chưa so sánh với CUB hoặc cuBLAS. Đây có thể là đối chứng thư viện, không
  thay thế kernel do nhóm cài đặt.
- Giới hạn 1024 block reduction là một tham số thiết kế; cần profiling để biết
  có phù hợp với mọi kích thước dữ liệu hay không.
- Chưa dùng pinned host memory hoặc truyền bất đồng bộ chồng lấp với công việc
  khác. Bản hiện tại chỉ dùng một stream để giữ thứ tự rõ ràng.
- Chưa áp dụng cách cộng bù sai số. Nếu cần độ chính xác cao hơn, phải đánh giá
  riêng chi phí và tiêu chuẩn sai số.

## 7. Kiểm thử và đo hiệu năng

Các ca kiểm thử gồm vector rỗng, kích thước không khớp, kích thước nhỏ hơn một
block, kích thước không chia hết cho block và vector đủ lớn để reduction qua
nhiều tầng. Compute Sanitizer phải kiểm tra truy cập bộ nhớ và đồng bộ shared
memory.

Benchmark cần tách thời gian cấp phát, truyền host-device, kernel reduction,
đồng bộ scalar và tổng thời gian. Không được lấy số CUDA thread để tính
efficiency như CPU. Các chỉ số phù hợp là throughput, tỷ lệ thời gian truyền dữ
liệu và speedup so với CPU trên cùng máy, cùng dữ liệu và cùng phạm vi đo.

Chương trình độc lập nhận `--threads-per-block` và ghi `allocation_ms`,
`h2d_ms`, `solve_ms`, `operation_ms`, `d2h_ms`, `scalar_sync_ms`,
`peak_device_bytes` cùng `total_ms`. `operation_ms` là thời gian từ khi vector
đã ở host đến khi lời gọi hoàn tất; `total_ms` còn gồm cả sinh dữ liệu và kiểm
tra kết quả. `scalar_sync_ms` là thời gian host chờ scalar sau khi các kernel
đã được đưa vào stream, nên không phải thời gian sao chép thuần túy. Bản ghi
hiện tại đặt cùng giá trị ở `d2h_ms`; không cộng hai cột này hoặc cộng chúng
vào `solve_ms`. Campaign khảo sát 64, 128, 256 và 512 thread/block trên ba độ
dài vector; bản tuần tự đối chứng luôn chạy trên cùng host GPU và cùng commit.

## 8. Trạng thái kiểm chứng

Ngày 20/12/2026, đường chạy độc lập đã build bằng CUDA 13.0 trên L4, đạt 3/3
CTest ở cả Debug và Release, đồng thời sạch ở `memcheck`, `racecheck`,
`initcheck` và `synccheck`. Validation đạt 4/4; campaign chính đạt 75/75
measurement với sai số tuyệt đối bằng 0. 64 thread/block nhanh nhất ở cả ba
kích thước; tại `2^26`, `solve_ms` đạt speedup 26,819× và 246,0 GB/s. Toàn bộ
lời gọi từ dữ liệu host vẫn chậm hơn CPU do khởi tạo context, cấp phát và H2D.
Chi tiết nằm tại
[`dot_product_gpu_benchmark.md`](dot_product_gpu_benchmark.md).
