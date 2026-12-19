# Jacobi với MPI

## Phạm vi và cách chia dữ liệu

Ma trận đặc được chia thành các dải hàng liên tiếp. Tiến trình 0 (rank 0) giữ bài toán đầy đủ,
sau đó `MPI_Scatterv` phân phối các hàng của `A` và phần tương ứng của `b`.
Mỗi rank chỉ giữ các hàng mình tính nhưng giữ một bản đầy đủ của vector nghiệm
hiện tại.

## Song song đúng là gì?

Ở vòng `k`, mọi phần tử mới đều chỉ đọc vector cũ `x^(k)`. Vì vậy các rank có
thể tính các phần tử `x_i^(k+1)` thuộc hàng của mình một cách độc lập. Chỉ khi
toàn bộ `x^(k+1)` đã được ghép xong, các rank mới được bắt đầu vòng tiếp theo.

Một vòng lặp tối ưu hiện tại gồm:

1. Mỗi rank tính trực tiếp đoạn nghiệm mới vào đúng vị trí của nó trong vùng nhớ
   nghiệm đầy đủ.
2. `MPI_Allgatherv` tại chỗ ghép các đoạn thành `x^(k+1)` trên mọi rank. Đây
   cũng là điểm đồng bộ bắt buộc giữa hai vòng.
3. Mỗi rank tự kiểm tra vector đầy đủ có giá trị không hữu hạn hay không. Vì
   mọi rank vừa nhận cùng một vector, không cần thêm phép giao tiếp cho cờ lỗi.
4. Đến lượt `check_every`, mỗi rank tính phần dư trên các hàng cục bộ và một
   `MPI_Allreduce` tạo chuẩn phần dư toàn cục.

Khi dừng, rank 0 giữ nghiệm đầy đủ và CLI kiểm tra lại bằng ma trận gốc.

## Bản đầu và các chi phí thừa

Bản đầu đã đúng về phụ thuộc dữ liệu: tính theo hàng, ghép toàn bộ nghiệm sau
mỗi vòng và chỉ kiểm tra hội tụ sau khi vector mới hoàn chỉnh. Tuy nhiên nó còn
các chi phí sau:

- tạo một vector cục bộ cho nghiệm mới rồi sao chép qua `Allgatherv`;
- dùng một `MPI_Allreduce` riêng để tổng hợp cờ giá trị không hữu hạn ở mọi
  vòng;
- tính lại `||b||` và phép tổng hợp của nó ở mỗi lần kiểm tra phần dư;
- nếu hết số vòng, tính lại phần dư vừa được đo ở vòng cuối.

## Tối ưu đã áp dụng

Đoạn nghiệm cục bộ hiện được ghi thẳng vào vùng nhớ nhận và
`MPI_Allgatherv(MPI_IN_PLACE, ...)` ghép phần còn lại, nhờ đó bỏ vector trung
gian và một lần sao chép. Sau khi ghép, tất cả rank tự quét cùng vector để phát
hiện `NaN` hoặc vô cực; phép giao tiếp dành riêng cho cờ lỗi đã được bỏ.

Chuẩn `||b||` là hằng số nên chỉ được tính một lần sau khi phân phối `b`. Kết
quả phần dư của lần kiểm tra gần nhất được giữ lại. Vì vòng cuối luôn là một
lượt kiểm tra, khi đạt giới hạn vòng lặp không cần nhân ma trận-vector và
phép tổng hợp thêm lần nữa.

Sau tối ưu, một vòng thường có đúng một `Allgatherv`. Vòng kiểm tra dừng có
thêm một `Allreduce` cho chuẩn phần dư. Điều kiện dừng, thứ tự Jacobi và nghiệm
thu được không thay đổi.

## Điểm chưa tối ưu

Với ma trận đặc, mỗi vòng có khoảng `O(n^2/p)` phép tính nhưng phải trao đổi
`O(n)` phần tử nghiệm. Khi tăng rank, lượng tính trên mỗi rank giảm còn vector
phải ghép vẫn giữ nguyên kích thước; đây là giới hạn khả năng mở rộng chính cần đối
chiếu bằng `communication_ms`.

Mã hiện dùng giao tiếp tập thể dạng chặn, phân hoạch một chiều và nhân ma trận-vector viết
trực tiếp. Chồng lấp giao tiếp với tính toán không đơn giản vì vòng sau cần toàn
bộ vector mới. Phân hoạch hai chiều hoặc Jacobi bất đồng bộ sẽ thay đổi thiết
kế và đặc tính số, nên chỉ nên được thêm dưới dạng biến thể riêng.

## Kiểm chứng và benchmark

CTest chạy 1, 2, 4 và 8 rank trên cùng ma trận hội tụ, đồng thời kiểm tra nghiệm
và phần dư thật. Ca có nhiều rank hơn hàng kiểm tra đoạn rỗng. Khi benchmark,
phải giữ nguyên dữ liệu, dung sai, `check_every` và số vòng thực tế; nếu số vòng
khác nhau thì không được quy toàn bộ chênh lệch thời gian cho MPI.
