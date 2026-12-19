# Tích vô hướng với MPI

## Phạm vi

Bản MPI hiện tại chạy trên CPU và dùng nhiều tiến trình. Rank 0 giữ hai vector
đầu vào; các rank còn lại có thể gọi hàm với vector rỗng. Đây là MPI thuần,
không dùng OpenMP và không dùng CUDA.

## Tổ chức song song

Vector được chia thành các đoạn liên tiếp, gần bằng nhau. `MPI_Scatterv` gửi
mỗi đoạn đến rank phụ trách. Mỗi rank tính tổng cục bộ theo đúng thứ tự phần tử
của đoạn, sau đó `MPI_Allreduce` cộng các tổng cục bộ. Kết quả cuối có trên mọi
rank để các thuật toán phân tán có thể dùng tiếp mà không cần một lần phát nữa.

Hai tiến trình không ghi cùng một phần tử. Phụ thuộc duy nhất là phép tổng hợp
cuối. Khi số phần tử không chia hết cho số rank, những rank đầu nhận thêm một
phần tử; trường hợp số rank lớn hơn số phần tử vẫn được biểu diễn bằng đoạn
rỗng.

## Chi phí và giới hạn

Khối lượng tính toán mỗi rank xấp xỉ `n/p`; dữ liệu phân phối tổng cộng là
`O(n)` và phép tổng hợp truyền một số vô hướng. Với vector nhỏ, thời gian khởi
động tiến trình và collective có thể lớn hơn phần tính. Vì vậy scaling chỉ có ý
nghĩa khi vector đủ lớn và rank được gắn với core thật.

Mã chưa dùng MPI persistent collectives, nonblocking collective hay kết hợp
MPI + OpenMP. Các biến thể đó chỉ nên thêm sau khi đo cho thấy chi phí giao tiếp
là nút thắt.

## Kiểm chứng

CTest gọi cùng một test bằng 1, 2 và 4 rank. Test dùng kích thước không chia hết
cho 2 hoặc 4, kiểm tra kết quả số và kiểm tra lỗi độ dài vector được phát đến
mọi rank. Cả Debug và native Release đã đạt trên Lightning CPU Studio miễn phí;
ca 4 rank dùng oversubscribe vì máy chỉ có 2 core vật lý, nên chỉ có giá trị
kiểm tra đúng đắn. Máy local không có MPI và không được dùng để chạy thuật toán.
