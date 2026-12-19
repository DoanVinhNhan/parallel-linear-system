# Blocked Cholesky với MPI

## Cách chia công việc

Ma trận đặc được chia thành các dải hàng liên tiếp. Mỗi rank giữ toàn bộ cột
nhưng chỉ giữ một số hàng. Phân tích vẫn đi lần lượt qua các panel vì panel sau
phụ thuộc phần cập nhật từ panel trước; trong từng panel, các rank xử lý song
song các hàng của mình.

## Xử lý một panel

Mỗi panel gồm bốn bước:

1. Các rank đóng góp những hàng mình sở hữu của khối đường chéo; một
   `MPI_Allreduce` ghép khối này trên mọi rank.
2. Khối đường chéo được phân tích lặp lại trên mọi rank. Khối nhỏ nên cách này
   tránh phải phát nhiều kết quả trung gian và giữ cùng pivot trên tất cả rank.
3. Mỗi rank giải phần panel nằm trong các hàng cục bộ. `MPI_Allgatherv` ghép
   panel hoàn chỉnh.
4. Mỗi rank dùng panel hoàn chỉnh để cập nhật phần tam giác dưới của các hàng
   cục bộ trong ma trận con còn lại.

Sau panel cuối, các dải hàng của nhân tử được gom về rank 0. Hai phép thế tam
giác hiện chạy tuần tự trên rank 0, rồi nghiệm được kiểm tra bằng `A` và `b`
gốc. Phần tuần tự này có chi phí `O(n^2)`, còn phân tích nhân tử là `O(n^3)`;
tuy nhiên nó vẫn là giới hạn có thể thấy ở kích thước vừa hoặc số rank lớn.

## Tính đúng

Mỗi phần tử của ma trận con chỉ do rank sở hữu hàng đó ghi. Khối đường chéo và
panel phải hoàn chỉnh trước khi cập nhật trailing matrix, nên hai collective
trên mỗi panel là các phụ thuộc bắt buộc. Tile dư và trường hợp block lớn hơn
kích thước ma trận dùng cùng đường code.

Nếu pivot không hữu hạn hoặc không dương, mọi rank nhận cùng khối đường chéo và
cùng trả trạng thái `not_spd`. Ma trận gốc trên rank 0 không bị ghi đè nên vẫn
dùng được để kiểm chứng nghiệm cuối.

## Điểm còn có thể cải thiện

Bản đầu ưu tiên cấu trúc rõ ràng: collective chặn, phân hoạch một chiều và
factor khối đường chéo lặp lại. Các hướng tối ưu sau profiling gồm tái sử dụng
buffer panel, collective không chặn, phân hoạch block-cyclic hai chiều và giải
tam giác phân tán. Không được coi các hướng này là nhanh hơn trước khi có phép
đo trên cùng máy và cùng cấu hình.
