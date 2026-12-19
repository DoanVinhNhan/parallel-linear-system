# Tối ưu CUDA cho Jacobi

## 1. Điều kiện song song đúng

Jacobi cập nhật

\[
x_i^{(k+1)}=\frac{1}{a_{ii}}
\left(b_i-\sum_{j\ne i}a_{ij}x_j^{(k)}\right).
\]

Trong một vòng lặp, mọi hàng chỉ đọc vector `current` và mỗi hàng ghi đúng một
phần tử của vector `next`. Vì vậy các hàng có thể chạy song song. Hai vùng nhớ
phải tách biệt; chỉ sau khi kernel cập nhật hoàn thành mới được đổi vai trò của
hai vector. Nếu ghi đè trực tiếp lên `current`, các hàng chạy muộn có thể đọc
giá trị thuộc vòng mới và thuật toán không còn là Jacobi đồng bộ.

Mã dùng một CUDA stream. Thứ tự kernel trong stream bảo đảm pha cập nhật hoàn
thành trước pha tính phần dư, reduction hoàn thành trước khi host quyết định
dừng và vòng sau chỉ bắt đầu sau các công việc của vòng trước.

## 2. Bản CUDA ban đầu

Bản đầu ánh xạ một thread vào một hàng. Mỗi thread tự duyệt toàn bộ hàng, bỏ
phần tử đường chéo, tính một giá trị mới và ghi vào `next[i]`. Bản này đúng và
đơn giản, đồng thời đã có:

- hai vector nghiệm được đổi vai trò, không sao chép toàn bộ sau mỗi vòng;
- ma trận và các vector được giữ trên device trong toàn bộ phép giải;
- chỉ tính phần dư theo `check_every` và luôn kiểm tra ở vòng cuối;
- workspace reduction được cấp phát một lần;
- cờ dùng chung để phát hiện NaN hoặc vô cực;
- tách thời gian cấp phát, truyền dữ liệu, thời gian giải và đồng bộ scalar.

Điểm yếu lớn nhất nằm ở cách đọc ma trận lưu theo hàng. Các thread liền nhau
xử lý các hàng khác nhau, nên tại cùng một bước chúng đọc các địa chỉ cách nhau
`n` phần tử. Cách đọc này không liền mạch theo warp. Một hàng cũng chỉ dùng một
thread, làm mức song song thấp khi số hàng nhỏ và không tận dụng các thread để
gộp tổng dài trong hàng. Kernel tính phần dư ban đầu có cùng hạn chế.

## 3. Các thay đổi đã thực hiện

### 3.1. Một block hợp tác xử lý một hàng

Grid mới có `n` block. Trong block của hàng `i`, các thread duyệt cột theo bước
nhảy `blockDim.x`. Các thread cùng warp đọc các phần tử liên tiếp của hàng
`A[i,:]`, phù hợp với cách lưu row-major.

Mỗi thread tạo một tổng cục bộ. Reduction dùng shuffle trong warp và chỉ lưu
tổng của từng warp vào shared memory. Thread 0 tính `next[i]` và kiểm tra giá
trị hữu hạn.

### 3.2. Tối ưu pha tính phần dư theo cùng cách

Pha `r=b-Ax` cũng dùng một block cho mỗi hàng. Kết quả của từng hàng được ghi
vào vector phần dư, rồi kernel reduction dùng chung tính `r^Tr`. Nhờ vậy cả pha
cập nhật và pha kiểm tra hội tụ đều đọc ma trận theo các đoạn liên tiếp.

### 3.3. Giữ dữ liệu và vùng nhớ qua các vòng

Ma trận, `b`, hai vector nghiệm, vector phần dư, cờ lỗi và hai buffer reduction
đều được cấp phát trước vòng lặp. Trong vòng lặp không có `cudaMalloc`, không
truyền cả vector nghiệm về host và không sao chép `next` sang `current`.

## 4. Trình tự CUDA sau tối ưu

```text
cấp phát và đưa A, b, x0 lên device
lặp k
  n block, mỗi block tính một x_new[i] từ toàn bộ hàng i của A
  nếu chưa đến mốc kiểm tra
    đổi vai trò current và next
    sang vòng tiếp theo
  nếu đến mốc kiểm tra
    n block tính r = b - A*x_new
    reduction tính r^T r
    đưa cờ lỗi và scalar phần dư về host
    host quyết định dừng hoặc đổi hai vector
đưa nghiệm cuối về host
tính chỉ số kiểm chứng từ dữ liệu gốc
```

Việc đổi con trỏ chỉ diễn ra ở host sau khi kernel trước đã được xếp đúng thứ
tự trong stream. Không có hai block cùng ghi một phần tử nghiệm hoặc phần dư.

## 5. Vì sao bản sau tối ưu vẫn đúng?

- Tất cả block của vòng `k` chỉ đọc `current`; không block nào ghi vùng nhớ đó.
- Block của hàng `i` là nơi duy nhất ghi `next[i]`.
- Reduction trong một block có hàng rào đúng trước khi thread 0 sử dụng tổng.
- Kernel phần dư được xếp sau kernel cập nhật trên cùng stream, nên nó thấy đủ
  vector mới.
- Host chỉ đọc scalar sau khi stream được đồng bộ bởi phép reduction.
- Trường hợp `b=0` dùng thang đo bằng 1 để tránh chia cho 0.
- Nghiệm trả về vẫn được kiểm tra lại bằng `b-Ax` từ ma trận gốc.

## 6. Những điểm chưa tối ưu hoàn toàn

- Một block cho một hàng phù hợp với ma trận đặc đủ lớn nhưng có thể lãng phí
  thread khi `n` nhỏ. Cần đo các mức 64, 128, 256 và 512 thread/block.
- Mỗi lần kiểm tra hội tụ cần thêm một phép nhân ma trận-vector. Tăng
  `check_every` giảm chi phí nhưng có thể chạy thừa vòng.
- Host vẫn đọc cờ lỗi và chuẩn phần dư tại các mốc kiểm tra. CUDA Graph hoặc
  điều khiển hoàn toàn trên device chưa được dùng.
- Ma trận đặc được đọc lại ở mọi vòng; chưa có cách chia tile cho cache ngoài
  cách hợp tác theo hàng.
- Cờ NaN dùng `atomicExch`, nhưng chỉ chạy khi có giá trị lỗi. Đây không phải
  đường chạy thường xuyên.
- Chưa có ngưỡng tự động để chuyển sang cấu hình ít thread hơn cho bài toán
  nhỏ.

## 7. Kiểm thử và benchmark

Kiểm thử phải gồm nghiệm biết trước, `b=0`, ma trận hội tụ chậm, đạt số vòng tối
đa, NaN/vô cực, kích thước không chia hết cho block và cấu hình thread không
hợp lệ. Cần so nghiệm với backend CPU và kiểm tra phần dư cuối độc lập.

Benchmark phải lưu số vòng và số lần kiểm tra. Chỉ so thời gian giữa hai cấu
hình khi chúng dùng cùng ma trận, `x0`, dung sai và quy tắc `check_every`. Cần
tách `solve_device_ms`, `scalar_sync_ms`, truyền dữ liệu và thời gian end-to-end.

## 8. Trạng thái kiểm chứng

Ngày 19/12/2026, phiên bản một-block-mỗi-hàng đã build thành công bằng `nvcc`
12.0 cho `sm_89` ở cả Debug và Release trên Lightning CPU Studio. Hai CTest
không cần GPU đạt 2/2 ở cả hai preset. Runtime GPU, Compute Sanitizer, hội tụ
và hiệu năng chưa được kiểm chứng vì Studio build không có GPU. Các nhận định
trên là phân tích cấu trúc mã, không phải kết quả benchmark.
