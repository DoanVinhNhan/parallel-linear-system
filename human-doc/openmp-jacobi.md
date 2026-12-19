# Tối ưu OpenMP cho Jacobi

## 1. Phụ thuộc dữ liệu và điều kiện song song đúng

Jacobi cập nhật

\[
x_i^{(k+1)}=\frac{1}{a_{ii}}
\left(b_i-\sum_{j\ne i}a_{ij}x_j^{(k)}\right).
\]

Trong cùng vòng lặp `k`, mọi hàng đều chỉ đọc vector cũ `x^(k)` và ghi vào một phần tử khác nhau của vector mới `x^(k+1)`. Vì vậy các hàng độc lập và có thể chia cho các luồng.

Điểm bắt buộc là tất cả phần tử của vector mới phải hoàn thành trước khi vector đó trở thành đầu vào của vòng kế tiếp. Hàng rào cuối vòng `omp for` thực hiện đúng yêu cầu này. Nếu một luồng đổi hai vector quá sớm, một số hàng sẽ đọc lẫn giá trị của hai vòng lặp và thuật toán không còn là Jacobi.

Khi kiểm tra hội tụ, phép nhân `A*x^(k+1)` cũng phải hoàn thành trước khi gộp chuẩn phần dư. Quyết định dừng là quyết định chung: mọi luồng cùng tiếp tục hoặc cùng thoát khỏi vòng lặp.

## 2. Bản OpenMP trước khi tối ưu

Bản ban đầu đã có nền tảng đúng:

- dùng hai vector `current` và `next`, rồi đổi vai trò thay vì sao chép toàn bộ nghiệm;
- mỗi luồng ghi một hàng riêng với `schedule(static)`;
- có hàng rào ngầm ở cuối cập nhật;
- chỉ kiểm tra phần dư theo `check_every` và luôn kiểm tra ở vòng cuối;
- kiểm tra NaN/vô cực và xử lý riêng trường hợp `b=0`.

Hạn chế chính là mỗi vòng Jacobi mở một vùng `parallel for`. Khi đến vòng kiểm tra, hàm phần dư lại mở thêm các vùng OpenMP khác. Việc kiểm tra giá trị hữu hạn còn duyệt tuần tự toàn bộ vector. Trong tổng theo hàng, nhánh `column != row` xuất hiện ở mọi phần tử và vòng lặp chưa được chỉ dẫn SIMD.

## 3. Các cải thiện đã thực hiện

### 3.1. Một vùng song song cho toàn bộ quá trình lặp

Nhóm luồng được tạo một lần trước vòng `k` và giữ đến khi Jacobi dừng. Bên trong vùng này lần lượt có:

1. cập nhật các hàng bằng `omp for schedule(static)`;
2. gộp cờ kiểm tra giá trị hữu hạn;
3. nếu đến kỳ kiểm tra, tính phần dư song song ngay trong cùng nhóm luồng;
4. một luồng quyết định trạng thái và đổi `current` với `next`;
5. hàng rào ngầm cho phép bắt đầu vòng kế tiếp.

Cách tổ chức này loại bỏ việc tạo lại nhóm luồng ở mỗi vòng và ở mỗi lần tính phần dư.

### 3.2. Gộp công việc khi cập nhật

Việc tính phần tử mới và kiểm tra `isfinite` được thực hiện trong cùng một lượt duyệt. Cờ hữu hạn dùng reduction logic, thay cho một lượt duyệt tuần tự sau cập nhật.

Mỗi hàng được tính bằng một tích vô hướng SIMD đầy đủ `A[i,:]*current`, sau đó trừ lại hạng đường chéo để thu tổng ngoài đường chéo. Nhờ vậy không còn nhánh `if (column != row)` và chỉ cần một vòng SIMD liên tục cho mỗi hàng.

### 3.3. Tính phần dư trong vùng song song hiện có

Chuẩn của `b` chỉ được tính một lần. Khi cần kiểm tra, mỗi luồng xử lý một nhóm hàng của `A*x`, dùng SIMD cho tích vô hướng trong hàng, rồi reduction tổng bình phương phần dư. Một luồng tính căn bậc hai, xác định phần dư tương đối hoặc tuyệt đối và quyết định dừng.

## 4. Trình tự OpenMP cuối cùng

```text
tạo current, next
mở một vùng parallel
  tính ||b||² một lần
  lặp k
    omp for: tính từng x_i mới + kiểm tra hữu hạn
    nếu cần kiểm tra
      omp for: tính từng hàng A*x mới + reduction ||r||²
      single: kiểm tra dung sai
    single: đổi current và next nếu chưa dừng
  hết lặp
đóng vùng parallel
trả nghiệm và chỉ số phần dư cuối
```

`schedule(static)` phù hợp vì mọi hàng của ma trận đặc có cùng số phép toán. Không cần `critical` hoặc `atomic` trong pha cập nhật.

## 5. Vì sao bản cuối vẫn đúng?

- `current` chỉ được đọc trong pha cập nhật; `next[i]` chỉ do một lần lặp ghi.
- Hàng rào cuối `omp for` bảo đảm toàn bộ `next` đã sẵn sàng trước kiểm tra phần dư.
- `single` có hàng rào ngầm, nên mọi luồng nhìn thấy cùng cờ dừng và cùng cặp vector sau khi đổi.
- Reduction tạo tổng riêng cho từng luồng; không có nhiều luồng ghi đồng thời vào tổng phần dư.
- Vòng cuối luôn tính phần dư, nên trạng thái `max_iterations` vẫn có số đo cuối.
- Với `b=0`, mã dùng phần dư tuyệt đối và không tạo phép chia cho 0.

## 6. Giới hạn còn lại

- Mỗi vòng vẫn cần ít nhất các hàng rào sau cập nhật và sau quyết định đổi vector. Đây là phụ thuộc thật của Jacobi, không thể bỏ mà vẫn giữ đúng thuật toán đồng bộ.
- Kiểm tra phần dư cần thêm một phép nhân ma trận–vector. Tăng `check_every` giảm chi phí nhưng có thể chạy thừa vòng sau khi đã đạt dung sai.
- Ma trận đặc làm mỗi vòng đọc khoảng `n²` phần tử; khi số luồng tăng, băng thông bộ nhớ và cache chung trở thành giới hạn.
- Hàng rất dài có SIMD, nhưng cách lưu ma trận và vector vẫn chưa được chia khối cho cache hoặc NUMA.
- Chưa có ngưỡng tự động để dùng tuần tự cho ma trận nhỏ.
- Chưa thử các biến thể bất đồng bộ vì chúng thay đổi thứ tự cập nhật và đặc tính hội tụ, không còn là đối chứng Jacobi hiện tại.

## 7. Kiểm thử và đo hiệu năng

Unit test phải chạy OpenMP Jacobi với 1, 2 và 4 luồng, gồm nghiệm biết trước, `b=0`, số vòng tối đa, kích thước không chia đều và đầu vào không hợp lệ. Nghiệm cuối được kiểm tra lại bằng `b-Ax` tính từ ma trận gốc.

Benchmark sau tối ưu phải giữ nguyên ma trận, `x0`, dung sai, `check_every`, compiler và cờ tối ưu của bản đối chứng. Cần lưu riêng số vòng và số lần kiểm tra; nếu hai cấu hình có số vòng khác nhau thì không được giải thích chênh lệch thời gian chỉ bằng scaling. Các kết quả CPU đã lưu ở commit trước là mốc trước tối ưu, không tự động trở thành kết quả của mã mới.

## 8. Trạng thái kiểm chứng hiện tại

Trên Lightning AI CPU 4 luồng, bản Release, sanitizer và native Release đều đạt 2/2 CTest. Smoke test và tuning scratch trên `n=1024` đều hội tụ sau 130 vòng, 13 lần kiểm tra và có phần dư tương đối khoảng `2,32e-11`.

Tuning scratch gồm một lượt làm nóng và ba lượt đo cho mỗi cấu hình. Median `solve_ms` là 153,235 ms cho tuần tự; 121,338 ms với OpenMP 1 luồng; 78,823 ms với 2 luồng; 63,382 ms với 4 luồng. Điểm 4 luồng dao động từ 41,516 đến 179,494 ms vì Studio là máy chia sẻ. Các số này chỉ là lịch sử kiểm tra định hướng trước chiến dịch chính.

Chiến dịch sạch sau tối ưu trên Lightning 16 core vật lý đã đạt 405/405 measurement cho cả ba bộ giải. Với Jacobi `n=9604`, OpenMP giảm từ 9342,556 ms ở 1 luồng xuống 1699,845 ms ở 16 luồng, tương ứng strong scaling 5,496 lần và efficiency 0,344; số vòng giữ nguyên 150. Bảng đầy đủ và phân tích giới hạn băng thông nằm trong [`openmp_benchmark.md`](openmp_benchmark.md).
