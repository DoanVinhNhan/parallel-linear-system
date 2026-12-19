# Tối ưu OpenMP cho Conjugate Gradient

## 1. Cấu trúc phụ thuộc của CG

Trong mỗi vòng CG, các bước chính là

\[
q=Ap,
\quad \alpha=\frac{r^Tr}{p^Tq},
\quad x\leftarrow x+\alpha p,
\quad r\leftarrow r-\alpha q,
\]

\[
\beta=\frac{r_{new}^Tr_{new}}{r_{old}^Tr_{old}},
\quad p\leftarrow r+\beta p.
\]

Các hàng của `Ap` độc lập. Các phần tử của `x`, `r` và `p` cũng độc lập trong từng phép cập nhật vector. Tuy nhiên, `alpha` chỉ có sau reduction `p^Tq`, còn `beta` chỉ có sau reduction `r^Tr`. Vì vậy các pha trong một vòng phải giữ đúng thứ tự. Các vòng CG không thể chạy đồng thời theo cách đơn giản vì vòng sau dùng `p`, `r` và các vô hướng do vòng trước tạo ra.

## 2. Bản OpenMP trước khi tối ưu

Bản ban đầu đúng về thuật toán và đã:

- song song hóa nhân ma trận–vector;
- dùng reduction cho các tích vô hướng;
- song song hóa cập nhật `x`, `r` và `p`;
- kiểm tra `p^T A p` để phát hiện ma trận không SPD;
- dừng theo phần dư truy hồi và tính lại phần dư thật trước khi trả kết quả.

Nhưng mỗi phép toán gọi một `parallel for` riêng. Một vòng CG có nhiều lần mở vùng song song và nhiều hàng rào hơn mức cần thiết. `matvec` trả một vector mới nên `Ap` bị cấp phát lại ở từng vòng. Việc cập nhật `x,r`, tính `r^Tr` và kiểm tra hữu hạn đi qua vector bằng nhiều lượt riêng. Khởi tạo cũng lần lượt tính `Ax0`, `r`, sao chép `p`, `r^Tr` và `||b||`.

## 3. Các cải thiện đã thực hiện

### 3.1. Duy trì một nhóm luồng

Toàn bộ khởi tạo và vòng CG nằm trong một vùng `omp parallel`. Các hàng rào của `omp for` và `single` vừa bảo đảm phụ thuộc, vừa thay thế chi phí mở nhiều vùng song song độc lập.

### 3.2. Gộp các lượt duyệt dữ liệu

Pha khởi tạo trong một lượt theo hàng:

- tính `A*x0`;
- tạo `r=b-A*x0`;
- khởi tạo `p=r`;
- reduction đồng thời `r^Tr` và `b^Tb`;
- kiểm tra giá trị hữu hạn.

Trong mỗi vòng, phép `Ap` được gộp với reduction `p^T Ap`: sau khi một luồng tính xong một hàng của `Ap`, nó dùng ngay giá trị đó cho tổng cục bộ của mẫu số.

Pha cập nhật gộp trong một lượt:

- cập nhật `x`;
- cập nhật `r`;
- reduction `r_new^T r_new`;
- kiểm tra giá trị hữu hạn của kết quả.

Như vậy không còn một lần gọi dot riêng sau cập nhật.

### 3.3. Dùng lại vùng nhớ

Vector `product` chứa `Ap` được cấp phát một lần trước vòng lặp và ghi đè ở mọi vòng. Hàm dùng chung `matvec_into` cũng hỗ trợ nguyên tắc này cho những nơi cần nhân ma trận–vector mà không muốn tạo vector tạm.

### 3.4. SIMD trong các vòng nóng

Tích vô hướng của từng hàng ma trận dùng `omp simd reduction`. Các vòng cập nhật vector dùng `omp for simd`. Preset native cho phép compiler chọn tập lệnh của CPU đang chạy; phải dùng cùng loại preset cho bản tuần tự khi tính speedup.

## 4. Trình tự OpenMP cuối cùng

```text
mở một vùng parallel
  omp for: tạo r, p; reduction ||r||² và ||b||²
  single: kiểm tra nghiệm đầu
  lặp k
    omp for: q=A*p và reduction p^Tq
    single: kiểm tra mẫu số, tính alpha
    omp for simd: cập nhật x, r; reduction ||r_new||²
    single: kiểm tra hội tụ, tính beta
    omp for simd: cập nhật p
    single: chuyển ||r_new||² thành giá trị của vòng sau
  hết lặp
đóng vùng parallel
tính lại phần dư thật từ A, b và x
```

Pha tính phần dư thật nằm ngoài thời gian `solve_ms`, giống mục đích ban đầu: đó là bước xác minh kết quả, không phải công việc bắt buộc trong mọi vòng CG.

## 5. Tính đúng và đồng bộ

- Mỗi hàng `q[i]` và mỗi phần tử của các vector cập nhật chỉ có một luồng ghi.
- Reduction `p^Tq` hoàn tất trước khi một luồng tính `alpha`.
- Mọi cập nhật `x,r` hoàn tất trước reduction được dùng để quyết định hội tụ và tính `beta`.
- Mọi cập nhật `p` hoàn tất trước lần nhân `A*p` tiếp theo.
- Trạng thái dừng được ghi trong `single`; hàng rào ngầm làm mọi luồng cùng thấy quyết định trước khi thoát.
- Mẫu số không hữu hạn trả `numerical_breakdown`; mẫu số không dương trả `not_spd`.
- Dù dừng theo phần dư truy hồi, nghiệm cuối vẫn được kiểm tra bằng phần dư thật `b-Ax`.

## 6. Giới hạn chưa loại bỏ

- Mỗi vòng vẫn cần hai reduction toàn cục và các hàng rào phụ thuộc quanh `alpha` và `beta`. Đây là điểm tuần tự hóa quan trọng của CG cổ điển.
- Với ma trận đặc, `A*p` chiếm phần lớn công việc và thường bị giới hạn bởi băng thông bộ nhớ.
- Chưa dùng các biến thể pipelined CG hoặc s-step CG. Chúng có thể giảm đồng bộ nhưng thay đổi thuật toán số và độ ổn định, nên phải là backend hoặc thí nghiệm riêng.
- Chưa chia khối nhân ma trận–vector cho cache/NUMA và chưa gắn luồng bằng cấu hình tự động.
- Không dùng `fast-math` vì có thể làm thay đổi kiểm tra NaN, dấu của `p^TAp` và tiêu chuẩn đúng.
- Khi bài toán nhỏ, chi phí reduction và hàng rào có thể lớn hơn phần tính toán; chưa có ngưỡng chuyển về tuần tự.

## 7. Kiểm thử và benchmark

Các ca bắt buộc gồm nghiệm biết trước, nghiệm đầu đã đúng, `b=0`, ma trận đối xứng nhưng không SPD, đầu vào không hữu hạn và chạy với nhiều số luồng. Cần kiểm tra cả trạng thái, số vòng, phần dư thật và sai số nghiệm.

Khi đo trước/sau tối ưu, phải giữ nguyên số vòng và điều kiện dừng. Báo riêng `solve_ms` và phần dư xác minh. Vì mã mới gộp nhiều phép toán, thời gian của bài tích vô hướng độc lập không thể dùng để ước lượng trực tiếp toàn bộ thời gian CG; phải benchmark chính CG trên cùng dữ liệu.

## 8. Trạng thái kiểm chứng hiện tại

Trên Lightning AI, Release, sanitizer và native Release đều đạt toàn bộ CTest. Tuning scratch `n=1024` giữ nguyên 31 vòng CG và phần dư thật khoảng `5,13e-11`. Median `solve_ms` là 31,017 ms cho tuần tự; 20,433 ms với OpenMP 1 luồng; 17,961 ms với 2 luồng; 10,228 ms với 4 luồng. Mức 4 luồng có một lượt nhiễu 37,987 ms, nên kết quả ba lượt này chỉ được giữ làm lịch sử kiểm tra định hướng.

Chiến dịch sạch sau tối ưu trên Lightning 16 core vật lý đã đạt 405/405 measurement cho cả ba bộ giải. Với CG `n=9604`, OpenMP giảm từ 1923,350 ms ở 1 luồng xuống 379,547 ms ở 16 luồng, tương ứng strong scaling 5,067 lần và efficiency 0,317; số vòng giữ nguyên 33. Bảng đầy đủ và phân tích chi phí reduction nằm trong [`openmp_benchmark.md`](openmp_benchmark.md).
