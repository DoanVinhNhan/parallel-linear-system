# Conjugate Gradient với MPI

## Phân phối dữ liệu

CG dùng cùng cách chia ma trận đặc theo dải hàng. Mỗi rank giữ các phần tử cục
bộ của `x`, `r`, `p` và `Ap`; vector hướng tìm kiếm đầy đủ được giữ trên mọi
rank để nhân các hàng cục bộ của ma trận với `p`.

## Giao tiếp trong một vòng

Sau phép nhân ma trận-vector cục bộ, `MPI_Allreduce` tổng hợp `p^T A p`. Sau khi
cập nhật `x` và `r`, một `MPI_Allreduce` khác tổng hợp `r^T r`; một phép tổng hợp
cờ hữu hạn bảo đảm mọi rank cùng quyết định trạng thái. Nếu chưa hội tụ,
`MPI_Allgatherv` ghép hướng tìm kiếm mới cho vòng sau.

Các hệ số `alpha` và `beta` vì vậy giống nhau trên mọi rank. Đây là điều kiện
để các đoạn cục bộ của vector vẫn thuộc cùng một trạng thái CG, không phải các
bài toán độc lập.

Khi dừng, `MPI_Gatherv` đưa nghiệm về rank 0. Rank 0 tính lại phần dư thật từ
`A` và `b` gốc; phần dư truy hồi chỉ dùng để quyết định dừng trong vòng lặp.

## Giới hạn scaling

Nhân ma trận-vector có `O(n^2/p)` phép tính, nhưng CG có nhiều collective trong
mỗi vòng. Khi tăng rank, độ trễ của reduction và việc ghép vector `p` có thể
chiếm ưu thế trước khi phần tính được chia đủ nhỏ. Đây là nguyên nhân dự kiến
khi CG ngừng tăng tốc, cần xác nhận bằng `communication_ms` thay vì suy đoán.

Bản này giữ CG cổ điển để so sánh đúng với backend tuần tự, OpenMP và CUDA.
Pipelined CG, s-step CG và preconditioner chưa được dùng vì chúng thay đổi cấu
trúc số học hoặc phạm vi thuật toán.

## Kiểm chứng

Test dùng ma trận SPD kích thước lẻ, chạy 1, 2 và 4 rank, so nghiệm trên rank 0
với nghiệm tham chiếu và kiểm tra phần dư thật. Build Debug/native Release và
các test này đã đạt trên Lightning AI. Bước còn lại trước benchmark chính là
chọn máy nhiều core, ghi topology và khóa tập số rank không oversubscribe.
