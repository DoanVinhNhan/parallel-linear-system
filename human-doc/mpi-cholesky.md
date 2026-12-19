# Blocked Cholesky với MPI

## Phạm vi và cách chia dữ liệu

Ma trận đặc SPD được chia thành các dải hàng liên tiếp. Mỗi tiến trình MPI (rank) giữ toàn bộ cột
nhưng chỉ giữ một số hàng. Các khối cột (panel) phải được xử lý lần lượt vì panel sau phụ
thuộc phần cập nhật của panel trước; trong từng panel, các rank xử lý song song
các hàng thuộc dải của mình.

## Song song đúng là gì?

Một panel được xử lý theo thứ tự:

1. Mỗi rank chép phần mình sở hữu của khối đường chéo; `MPI_Allreduce` ghép khối
   này trên mọi rank.
2. Mọi rank phân tích cùng khối đường chéo nhỏ, nên nhận cùng pivot và cùng
   quyết định ma trận còn SPD hay không.
3. Mỗi rank giải phần panel thuộc các hàng cục bộ.
4. Nếu còn ma trận con phía sau, `MPI_Allgatherv` ghép phần panel nằm dưới khối
   đường chéo.
5. Mỗi rank dùng panel đã ghép để cập nhật phần tam giác dưới của các hàng cục
   bộ trong ma trận con còn lại.

Mỗi phần tử của ma trận con chỉ do rank sở hữu hàng đó ghi. Phép giao tiếp tập thể phải
hoàn tất trước bước sử dụng dữ liệu tương ứng, vì vậy các rank không thể tự đi
sang panel tiếp theo.

Sau panel cuối, các dải hàng của nhân tử được gom về rank 0. Hai phép thế tam
giác hiện chạy trên rank 0, sau đó nghiệm được kiểm tra bằng `A` và `b` gốc.

## Bản đầu và các chi phí thừa

Bản đầu đã xử lý block biên, block lớn hơn kích thước ma trận, pivot không
dương và phân hoạch hàng không đều. Thiết kế một chiều giúp kiểm tra đúng đắn
dễ dàng nhưng còn một số chi phí:

- cấp lại các vùng nhớ đường chéo và panel ở mỗi vòng;
- gửi cả phần panel thuộc các hàng đã hoàn tất, dù cập nhật ma trận con còn lại chỉ
  cần các hàng nằm dưới khối đường chéo hiện tại;
- vẫn ghép panel cuối dù sau đó không còn ma trận con để cập nhật;
- giải tam giác tuần tự và giữ ma trận đầu vào đầy đủ ở rank 0.

## Tối ưu đã áp dụng

Các vùng nhớ đường chéo, panel cục bộ, panel đầy đủ, mảng số lượng và độ dời MPI
được tạo một lần rồi tái sử dụng qua các panel. Chỉ vùng đang hoạt động được
đặt lại hoặc thay đổi kích thước, giảm cấp phát trong đường chạy chính.

Khối đường chéo cục bộ chỉ duyệt phần giao giữa panel và dải hàng của rank.
Khi ghép panel, mỗi rank chỉ gửi các hàng từ `panel_end` trở xuống. Những hàng
trước đó không được dùng trong phép cập nhật ma trận con nên không còn đi qua
mạng. Lượng dữ liệu panel được ghép vì thế giảm dần theo kích thước ma trận con,
thay vì luôn gửi phần tiền tố đã hoàn tất.

Panel cuối bỏ hẳn `MPI_Allgatherv`, vì không còn ma trận con phía sau. Các kiểm tra
tràn khi chuyển số lượng và độ dời sang kiểu `int` của MPI vẫn được giữ.

## Trạng thái tối ưu hiện tại

Mỗi panel không phải panel cuối có một `Allreduce` cho khối đường chéo và một
`Allgatherv` chỉ cho phần panel cần cập nhật. Panel cuối chỉ còn `Allreduce`.
Các rank tái sử dụng bộ nhớ và cập nhật độc quyền dải hàng của mình.

Phân tích khối đường chéo được lặp lại trên mọi rank. Với block nhỏ, cách này
tránh chuỗi phát kết quả trung gian và giữ luồng điều khiển đơn giản; cần số liệu
đo chi tiết trước khi kết luận việc chỉ phân tích ở rank sở hữu rồi phát kết quả sẽ
nhanh hơn.

## Điểm chưa tối ưu và giới hạn khả năng mở rộng

Phân hoạch một chiều làm lượng việc cập nhật giảm dần không đều giữa các rank:
rank giữ các hàng đầu có thể hết việc sớm. Phân hoạch khối xoay vòng (block-cyclic) hai chiều có
thể cân bằng tốt hơn nhưng là một thiết kế khác, phức tạp hơn đáng kể.

Việc gom toàn bộ nhân tử và giải tam giác ở rank 0 có chi phí `O(n^2)` và tạo
nút thắt ở kích thước vừa hoặc số rank lớn. Giải tam giác phân tán, giao tiếp tập thể
không chặn và chồng lấp giao tiếp là các hướng tiếp theo sau khi đo chi tiết; chưa có
số liệu thì không được mô tả chúng như cải thiện đã đạt.

## Kiểm chứng

CTest chạy 1, 2, 4 và 8 rank trên ma trận SPD kích thước lẻ và block biên, so
nghiệm với tham chiếu và kiểm tra phần dư thật. Có ca nhiều rank hơn số hàng để
kiểm tra dải rỗng. Ca oversubscribe chỉ dùng kiểm tra tính đúng, không dùng làm
phép đo khả năng mở rộng.
