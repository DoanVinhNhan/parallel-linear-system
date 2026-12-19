# Jacobi với MPI

## Phân phối dữ liệu

Ma trận đặc được chia theo các dải hàng liên tiếp. Rank 0 đọc toàn bộ `A`, `b`
và `x0`, sau đó dùng `MPI_Scatterv` để phân phối các hàng của ma trận và phần
tương ứng của `b`. Mỗi rank chỉ lưu các hàng mình tính, nhưng giữ một bản đầy
đủ của vector nghiệm hiện tại.

## Một vòng lặp

Mỗi rank tính độc lập các phần tử mới thuộc dải hàng của mình từ cùng vector
`x^(k)`. Sau đó `MPI_Allgatherv` ghép các đoạn thành `x^(k+1)` đầy đủ trên mọi
rank. Collective này đồng thời là ranh giới giữa hai vòng lặp: không rank nào
được bắt đầu vòng `k+1` với một vector chưa hoàn chỉnh.

Kiểm tra hữu hạn dùng `MPI_Allreduce`. Đến lượt cần kiểm tra dừng, mỗi rank tính
bình phương phần dư trên các hàng cục bộ; hai phép `MPI_Allreduce` tạo chuẩn
phần dư và chuẩn vế phải toàn cục. Rank 0 giữ nghiệm cuối để CLI kiểm chứng lại
độc lập bằng ma trận gốc.

## Song song đúng và nút thắt

Các phần tử của `x^(k+1)` độc lập khi cùng đọc `x^(k)`, nên phân chia theo hàng
không tạo race. Điểm đồng bộ bắt buộc là sau khi ghép vector mới. Với ma trận
đặc, mỗi vòng có khoảng `O(n^2/p)` phép tính nhưng phải trao đổi `O(n)` phần tử;
do đó bài toán lớn có khả năng bù chi phí MPI tốt hơn bài toán nhỏ.

Bản hiện tại dùng collective chặn để giữ luồng điều khiển rõ ràng và dễ kiểm
chứng. Chưa chồng lấp giao tiếp với tính toán, chưa dùng phân hoạch ma trận hai
chiều và chưa ghép nhiều vòng. Những thay đổi đó làm thuật toán phức tạp hơn và
chỉ nên thực hiện sau profiling.

## Chỉ số cần đo

CLI ghi `mpi_ranks`, `solve_ms` lấy thời gian lớn nhất giữa các rank và
`communication_ms` lấy tổng thời gian collective lớn nhất. Scaling phải giữ
nguyên dữ liệu, dung sai, `check_every` và số vòng; nếu số vòng khác nhau thì
không quy toàn bộ chênh lệch thời gian cho MPI.
