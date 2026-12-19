# Tích vô hướng với MPI

## Phạm vi

Bản này là MPI thuần trên CPU. Tiến trình 0 (rank 0) giữ hai vector đầu vào,
phân phối dữ liệu cho các rank và mọi rank nhận được cùng kết quả cuối. Mã không dùng OpenMP hay
CUDA, vì vậy kết quả của nó dùng để đánh giá riêng khả năng mở rộng theo số
tiến trình MPI.

## Song song đúng là gì?

Hai vector được chia thành các đoạn liên tiếp, gần bằng nhau. Mỗi phần tử chỉ
thuộc một rank, nên các rank có thể tính tổng cục bộ mà không ghi đè dữ liệu của
nhau. Sau đó `MPI_Allreduce` cộng các tổng cục bộ thành tích vô hướng toàn cục.

Luồng thực hiện gồm:

1. Rank 0 kiểm tra hai vector có cùng độ dài và phát kích thước cho các rank.
2. Hai lệnh `MPI_Scatterv` phân phối hai vector. Cách chia này xử lý được kích
   thước không chia hết cho số rank và cả rank nhận đoạn rỗng.
3. Mỗi rank tính tích vô hướng trên đoạn của mình.
4. Một `MPI_Allreduce` tạo kết quả giống nhau trên mọi rank.

Phép cộng dấu phẩy động không có tính kết hợp tuyệt đối. Vì thứ tự cộng thay đổi
theo số rank, các kết quả có thể lệch vài bit cuối nhưng vẫn phải nằm trong sai
số cho phép.

## Bản đầu và điểm chưa tối ưu

Bản MPI đầu tiên đã chia đều số phần tử, dùng `Scatterv` cho dữ liệu có kích
thước bất kỳ và chỉ dùng một phép giao tiếp tập thể để tổng hợp kết quả. Tuy nhiên, vòng
lặp cục bộ dùng một biến tổng duy nhất. Mỗi phép cộng phải chờ phép cộng trước,
tạo một chuỗi phụ thuộc dài và hạn chế khả năng tận dụng các đơn vị tính toán
của CPU.

Chi phí còn lại không thể bỏ trong giao diện hiện tại là hai lần phân phối
vector. Nếu tích vô hướng được gọi nhiều lần trên dữ liệu đã phân tán, API nên
nhận trực tiếp đoạn cục bộ để tránh phân phối lại. Thay đổi đó chưa áp dụng vì
nó làm khác đầu vào và phạm vi đo so với các backend còn lại.

## Tối ưu đã áp dụng

Vòng lặp cục bộ hiện dùng bốn biến tổng độc lập, xử lý bốn phần tử mỗi lượt rồi
cộng bốn tổng ở cuối. Cách này rút ngắn chuỗi phụ thuộc của phép cộng và tạo
điều kiện tốt hơn cho trình biên dịch sắp lệnh hoặc vector hóa. Phần đuôi vẫn xử lý
từng phần tử nên không yêu cầu kích thước chia hết cho bốn.

Tối ưu không làm thay đổi mô hình giao tiếp:

- hai `MPI_Scatterv` để phân phối dữ liệu;
- không có đồng bộ trong lúc tính cục bộ;
- một `MPI_Allreduce` để cộng kết quả.

## Giới hạn và hướng mở rộng

Khối lượng tính mỗi rank xấp xỉ `n/p`, trong khi tổng lượng dữ liệu phải phân
phối vẫn là `O(n)`. Với vector nhỏ, chi phí khởi động tiến trình và giao tiếp
có thể lớn hơn phần tính. Vì vậy phép đo khả năng mở rộng chỉ có ý nghĩa khi vector đủ
lớn và số rank không vượt quá số core vật lý dành cho bài chạy.

Các hướng như giữ dữ liệu phân tán qua nhiều lời gọi, giao tiếp tập thể không chặn
hoặc MPI kết hợp OpenMP chỉ nên thêm thành biến thể riêng sau khi profiling cho
thấy giao tiếp là nút thắt. Chúng không thuộc bản MPI thuần hiện tại.

## Kiểm chứng

CTest chạy cùng bài kiểm tra với 1, 2, 4 và 8 rank. Dữ liệu có kích thước lẻ để
kiểm tra phân hoạch không đều; ca 8 rank còn kiểm tra rank không có phần tử.
Các ca oversubscribe chỉ chứng minh tính đúng, không được dùng làm số liệu
khả năng mở rộng.
