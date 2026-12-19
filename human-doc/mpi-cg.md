# Conjugate Gradient với MPI

## Phạm vi và cách chia dữ liệu

CG dùng ma trận đặc SPD chia theo dải hàng. Mỗi tiến trình MPI (rank) giữ các hàng cục bộ của
`A`, đoạn tương ứng của `b`, `x`, `r` và `Ap`. Vector hướng tìm kiếm `p` phải có
đầy đủ trên mọi rank để mỗi rank nhân các hàng của mình với toàn bộ `p`.

## Song song đúng là gì?

Các rank không chạy những bài CG độc lập. Chúng cùng tạo một trạng thái CG toàn
cục:

1. Mỗi rank tính các hàng cục bộ của `Ap`.
2. `MPI_Allreduce` cộng các phần của `p^T A p`, từ đó mọi rank dùng cùng
   `alpha`.
3. Mỗi rank cập nhật đoạn cục bộ của `x` và `r`.
4. Một `MPI_Allreduce` cộng `r^T r`, từ đó mọi rank cùng quyết định hội tụ và
   dùng cùng `beta`.
5. Nếu còn vòng tiếp theo, mỗi rank cập nhật đoạn của `p`; `MPI_Allgatherv` ghép
   vector `p` mới để thực hiện phép nhân ma trận-vector kế tiếp.

Hai phép tổng hợp toàn cục của một vòng không thể nhập làm một: chuẩn phần dư mới chỉ có sau
khi `alpha` được tạo từ phép thứ nhất. Khi dừng, `MPI_Gatherv` đưa nghiệm
về rank 0 và rank 0 tính phần dư thật từ `A` và `b` gốc. Phần dư truy hồi chỉ
dùng để quyết định dừng.

## Bản đầu và các điểm chưa tối ưu

Bản đầu đã giữ đúng hai phụ thuộc tổng hợp, ghép `p` sau khi tính `beta` và
kiểm tra phần dư thật ở rank 0. Tuy nhiên nó còn:

- giữ đồng thời đoạn cục bộ và bản đầy đủ riêng của hướng tìm kiếm;
- cấp vùng nhớ mới khi ghép `p`;
- dùng hai phép tổng hợp riêng cho `||r_0||^2` và `||b||^2`;
- dùng một phép tổng hợp riêng cho cờ giá trị không hữu hạn ở mỗi vòng;
- vẫn ghép hoặc cập nhật hướng tìm kiếm khi thuật toán đã dừng hay không còn
  vòng kế tiếp.

## Tối ưu đã áp dụng

Vector `p` đầy đủ hiện là vùng nhớ duy nhất cho hướng tìm kiếm. Mỗi rank cập nhật
đoạn mình sở hữu ngay trong vùng nhớ đó rồi dùng
`MPI_Allgatherv(MPI_IN_PLACE, ...)`, bỏ vector cục bộ và cấp phát trong vòng.
Buffer của nghiệm ban đầu được chuyển sang dùng cho `p` sau khi đã tạo `x` và
`r`, nên không cần cấp thêm một vector kích thước `n`.

Hai đại lượng độc lập lúc khởi tạo, `||r_0||^2` và `||b||^2`, được gộp vào một
`MPI_Allreduce` gồm hai số. Trong mỗi vòng, chuẩn phần dư mới và cờ lỗi cục bộ
cũng được gộp vào một phép tổng hợp. Việc này giảm số lần giao tiếp tập thể mà không thay
đổi điểm phụ thuộc của CG.

Mã không ghép `p` nếu nghiệm ban đầu đã đạt dung sai, nếu vòng hiện tại đã hội
tụ hoặc nếu vừa hoàn thành vòng cuối. Ở vòng cuối, phép tính `beta` và cập nhật
`p` cũng được bỏ vì không còn phép nhân ma trận-vector nào dùng nó.

## Trạng thái tối ưu hiện tại

Mỗi vòng chưa hội tụ và còn vòng kế tiếp có:

- một `Allreduce` cho `p^T A p`;
- một `Allreduce` cho chuẩn phần dư mới kèm trạng thái hữu hạn;
- một `Allgatherv` cho hướng tìm kiếm mới.

Đây là số phép giao tiếp tập thể cần thiết của CG cổ điển với ma trận chia theo hàng. Các
biến thể pipelined CG hoặc s-step CG có thể giảm điểm đồng bộ nhưng thay đổi thứ
tự số học và phạm vi thuật toán, nên chưa được trộn vào backend này.

## Giới hạn khả năng mở rộng

Nhân ma trận-vector có `O(n^2/p)` phép tính, nhưng mỗi vòng vẫn có hai phép tổng hợp
phụ thuộc tuần tự và phải ghép vector dài `n`. Khi số rank tăng, độ trễ tổng hợp
và lượng giao tiếp của `p` sẽ chiếm tỷ lệ lớn hơn. Preconditioner, sparse,
matrix-free và CG lai MPI + OpenMP đều là phần mở rộng riêng, không phải tối ưu
ẩn trong kết quả hiện tại.

## Kiểm chứng

CTest chạy 1, 2, 4 và 8 rank, so nghiệm trên rank 0 với nghiệm tham chiếu và
kiểm tra phần dư thật. Kiểm thử gồm cả trường hợp rank nhận không hàng. Phép đo khả năng mở rộng
chính chỉ được chạy khi số rank phù hợp số core vật lý và có bản ghi topology.
