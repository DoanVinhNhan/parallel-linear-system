# Tối ưu CUDA cho Conjugate Gradient

## 1. Phụ thuộc dữ liệu và điều kiện song song đúng

Một vòng CG cổ điển có thứ tự

\[
q=Ap,\qquad
\alpha=\frac{r^Tr}{p^Tq},\qquad
x\leftarrow x+\alpha p,\qquad
r\leftarrow r-\alpha q,
\]

\[
\beta=\frac{r_{new}^Tr_{new}}{r_{old}^Tr_{old}},\qquad
p\leftarrow r+\beta p.
\]

Các hàng của `A*p` độc lập. Khi đã có `alpha`, mỗi phần tử của `x` và `r` cũng
có thể cập nhật độc lập; tương tự với `p` sau khi có `beta`. Tuy nhiên các pha
không thể đảo thứ tự: reduction `p^Tq` phải xong trước `alpha`, cập nhật `r`
phải xong trước reduction mới, và cập nhật `p` phải xong trước vòng kế tiếp.

Mã dùng một stream nên thứ tự phát kernel chính là thứ tự phụ thuộc. Hai scalar
được đưa về host trong mỗi vòng tạo các điểm đồng bộ toàn GPU rõ ràng. Đây là
bản CG cổ điển, không phải pipelined CG.

## 2. Bản CUDA ban đầu

Bản đầu đã làm đúng nhiều việc quan trọng:

- giữ `A`, `b`, `x`, `r`, `p` và `Ap` trên device trong toàn bộ phép giải;
- cấp phát vector làm việc và workspace reduction một lần;
- gộp cập nhật `x` và `r` trong cùng một kernel;
- mỗi thread cập nhật một phần tử vector ở các kernel tuyến tính;
- kiểm tra `p^TAp` hữu hạn và dương để phát hiện breakdown hoặc ma trận không
  SPD;
- dừng theo phần dư truy hồi nhưng tính lại phần dư thật từ `b-Ax` trước khi
  trả kết quả;
- tách thời gian đồng bộ scalar khỏi truyền nghiệm cuối.

Nút thắt của bản đầu nằm ở hai phép toán dùng chung. Phép nhân ma trận-vector
gán một thread cho một hàng, làm các thread trong warp đọc ma trận theo bước
nhảy lớn. Reduction dùng shared memory ở mọi mức của cây gộp, tạo nhiều truy
cập và hàng rào hơn cần thiết.

## 3. Các thay đổi đã thực hiện

### 3.1. Nhân ma trận-vector theo một block cho một hàng

Mỗi block xử lý một hàng của `A`. Các thread trong block đọc các đoạn liên tiếp
của hàng, nhân với `p` và gộp tổng trong block. Cách ánh xạ này tạo các lần đọc
ma trận liền mạch theo warp và cho phép cả block hợp tác khi hàng dài.

Cùng kernel được dùng lúc khởi tạo `A*x0` và trong mọi vòng để tính `A*p`.

### 3.2. Reduction dùng shuffle trong warp

Các tích `r^Tr` và `p^TAp` dùng reduction nhiều tầng đã tối ưu: shuffle gộp
trong warp, shared memory chỉ giữ tổng của từng warp và hai buffer tạm được tái
sử dụng. Không có `atomicAdd` vào một scalar chung.

### 3.3. Giữ các kernel vector đã được gộp

Pha cập nhật `x` và `r` vẫn nằm trong cùng một kernel vì hai phép toán đọc cùng
`p`, `Ap` và cùng dùng `alpha`. Pha cập nhật `p` là một kernel riêng sau khi có
`beta`. Các thread đọc và ghi vị trí liên tiếp nên đường truy cập các vector đã
liền mạch.

## 4. Trình tự CUDA sau tối ưu

```text
đưa A, b, x0 lên device; cấp phát r, p, Ap và workspace
A*x0 bằng một block cho mỗi hàng
khởi tạo r=b-A*x0 và p=r
reduction r^T r
lặp k
  A*p bằng một block cho mỗi hàng
  reduction p^T(Ap); host nhận scalar và tính alpha
  một kernel cập nhật đồng thời x và r
  reduction r_new^T r_new; host kiểm tra dừng và tính beta
  một kernel cập nhật p
đưa x về host
tính phần dư thật b-Ax để xác minh
```

Trong mỗi kernel vector, một phần tử chỉ do một thread ghi. Trong kernel nhân
ma trận-vector, một hàng chỉ do một block ghi. Các reduction chỉ xuất một tổng
riêng cho mỗi block ở từng tầng.

## 5. Vì sao thứ tự này đúng?

- `Ap` hoàn thành trước khi reduction đọc `p` và `Ap` vì hai kernel nằm trên
  cùng stream.
- Việc đưa mẫu số về host đồng bộ stream trước khi `alpha` được dùng.
- Kernel cập nhật `x,r` hoàn thành trước reduction `r_new^Tr_new`.
- Scalar phần dư mới được đồng bộ trước khi host quyết định dừng hoặc tính
  `beta`.
- Kernel cập nhật `p` đứng trước `A*p` của vòng tiếp theo.
- `p^TAp<=0` được báo là đầu vào không SPD; giá trị không hữu hạn được báo là
  breakdown số học.

## 6. Những điểm chưa tối ưu hoàn toàn

- Mỗi vòng vẫn có hai lần đưa scalar về host và chờ stream. Đây là giới hạn lớn
  của cách cài CG cổ điển hiện tại.
- Chưa dùng pipelined CG, s-step CG hoặc gộp nhiều reduction. Các biến thể đó
  thay đổi thuật toán số và phải là thí nghiệm riêng, không được âm thầm thay
  bản đối chứng.
- Nhân ma trận-vector đặc đọc `n^2` phần tử mỗi vòng và có thể bị giới hạn bởi
  băng thông bộ nhớ. Một block cho mỗi hàng cần được tuning theo kích thước.
- Chưa dùng CUDA Graph để giảm chi phí phát nhiều kernel lặp lại.
- Chưa có đối chứng cuBLAS cho GEMV và dot. Đối chứng thư viện chỉ dùng để đánh
  giá khoảng cách hiệu năng, không thay mã chính của đồ án.
- Chưa chồng lấp truyền dữ liệu với kernel vì dữ liệu chính chỉ truyền ở đầu và
  cuối, còn một stream giúp phụ thuộc dễ kiểm tra.
- Không dùng `--use_fast_math`; kiểm tra dấu của `p^TAp`, NaN và sai số FP64 cần
  được giữ ổn định.

## 7. Kiểm thử và benchmark

Các ca cần có gồm nghiệm biết trước, `x0` đã là nghiệm, `b=0`, ma trận không
SPD, breakdown số học, đạt giới hạn vòng lặp và kích thước không chia hết cho
thread block. Nghiệm cuối phải qua kiểm tra phần dư thật, không chỉ phần dư truy
hồi.

Benchmark phải lưu số vòng, hai lần đồng bộ scalar mỗi vòng, thời gian GEMV,
reduction và tổng thời gian giải khi profiling. So sánh CPU/CUDA chỉ hợp lệ khi
dùng cùng ma trận, nghiệm đầu, dung sai, commit và phạm vi đo trên cùng Studio.

## 8. Trạng thái kiểm chứng

Ngày 19/12/2026, bản dùng GEMV hợp tác theo block và reduction shuffle đã build
thành công bằng `nvcc` 12.0 cho `sm_89` ở cả Debug và Release trên Lightning
CPU Studio. Hai CTest không cần GPU đạt 2/2 ở cả hai preset. Chưa có GPU trong
Studio hiện tại nên runtime, Compute Sanitizer, số vòng hội tụ và hiệu năng vẫn
chưa được xác nhận. Tài liệu không dùng số liệu CPU để suy ra speedup CUDA.
