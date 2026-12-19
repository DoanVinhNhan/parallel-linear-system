# Tối ưu OpenMP cho Blocked Cholesky

## 1. Cấu trúc khối và phụ thuộc

Với mỗi panel của phân rã `A=LL^T`, bản blocked Cholesky thực hiện ba pha:

1. phân rã khối chéo;
2. giải các khối nằm dưới panel;
3. cập nhật các khối của ma trận con phía sau.

Khối chéo phải xong trước pha 2. Các khối dưới panel độc lập với nhau sau khi khối chéo đã sẵn sàng. Mỗi khối cập nhật phía sau ghi vào một vùng khác nhau của tam giác dưới nên các cặp khối có thể chạy song song; nhưng toàn bộ cập nhật của panel hiện tại phải xong trước khi phân rã panel kế tiếp.

Đây là song song theo khối, không phải mỗi luồng tùy ý xử lý một phần tử Cholesky. Nếu bỏ hàng rào giữa ba pha, panel sau có thể đọc dữ liệu chưa được cập nhật và kết quả sai.

## 2. Bản OpenMP trước khi tối ưu

Bản ban đầu đã:

- dùng thuật toán blocked thay vì song song hóa trực tiếp từng phần tử;
- song song hóa các khối giải panel bằng lịch tĩnh;
- tạo danh sách các cặp khối ở tam giác dưới và cập nhật bằng lịch động;
- xử lý đúng block cuối không đủ kích thước;
- phát hiện pivot không dương và tính phần dư từ ma trận gốc.

Các điểm chưa tốt:

- mỗi panel tạo hai vùng song song mới;
- vector chứa cặp khối được cấp phát lại ở từng panel;
- mọi truy cập nóng gọi `DenseMatrix::operator()`, bên trong dùng `std::vector::at()` và kiểm tra biên ở số lượng phép toán bậc ba;
- các tích vô hướng nhỏ trong block chưa có chỉ dẫn SIMD;
- sau phân rã, mã xóa toàn bộ tam giác trên dù phép giải chỉ đọc tam giác dưới;
- giải tam giác vẫn tuần tự do phụ thuộc theo hàng.

## 3. Các cải thiện đã thực hiện

### 3.1. Một vùng song song qua mọi panel

Nhóm luồng được tạo một lần. Với mỗi panel:

- `single` phân rã khối chéo và công bố trạng thái SPD;
- `omp for schedule(static)` chia các khối giải panel;
- `single` tạo lại nội dung danh sách cặp khối trong vùng nhớ đã dành sẵn;
- `omp for schedule(dynamic,1)` chia các cập nhật ma trận con;
- hàng rào cuối pha bảo đảm panel kế tiếp nhìn thấy dữ liệu hoàn chỉnh.

Lịch tĩnh phù hợp cho các block giải panel có kích thước gần nhau. Lịch động phù hợp hơn cho tam giác dưới vì các block ở biên và trên đường chéo không có cùng lượng công việc.

### 3.2. Truy cập trực tiếp vùng nhớ liên tục

Các kernel dùng `factor.values().data()` và chỉ số `row*n+column`. Việc kiểm tra kích thước vẫn được thực hiện trước khi vào thuật toán, nhưng vòng lặp nóng không còn gọi `vector::at()` cho từng phần tử. Thay đổi này áp dụng cả bản tuần tự vì hai backend dùng chung kernel khối; nhờ đó đối chứng tuần tự cũng được tối ưu công bằng.

### 3.3. SIMD cho tích vô hướng trong block

Các tổng cập nhật đường chéo, cột panel, ma trận con và hai phép giải tam giác có `omp simd reduction`. Các vòng ngoài vẫn giữ thứ tự cần thiết; chỉ đoạn tích vô hướng không có phụ thuộc mới được vector hóa.

### 3.4. Bỏ công việc không cần thiết

Tam giác trên không cần được đặt về 0 trước phép thế tiến và thế lùi vì hai phép giải chỉ đọc tam giác dưới của `L`. Bỏ lượt ghi `O(n²)` này giảm lưu lượng bộ nhớ mà không thay đổi nghiệm.

## 4. Cấu trúc OpenMP cuối cùng

```text
sao chép A sang factor
dành sẵn danh sách cặp block
mở một vùng parallel
  với từng panel
    single: factor khối chéo
    omp for static: giải các block dưới panel
    single: lập danh sách block tam giác dưới cần cập nhật
    omp for dynamic,1: cập nhật từng block
  hết panel
đóng vùng parallel
thế tiến và thế lùi, dùng SIMD cho các tổng bên trong
kiểm tra nghiệm bằng ma trận A gốc
```

## 5. Vì sao cập nhật song song không tranh chấp?

Mỗi phần tử của danh sách là một cặp `(row_block, column_block)` duy nhất trong tam giác dưới. Hai lần lặp khác nhau không ghi cùng block. Chúng chỉ đọc panel đã hoàn thành. Hàng rào cuối `omp for` bảo đảm không luồng nào bắt đầu panel tiếp theo khi cập nhật còn dang dở.

Khối chéo chạy trong `single` vì các cột trong một khối Cholesky phụ thuộc tuần tự. Các tích vô hướng bên trong một cột vẫn có thể dùng SIMD.

## 6. Những giới hạn còn lại

- Phân rã khối chéo và hai phép giải tam giác vẫn có phần tuần tự. Tỷ lệ phần này tăng ở cuối quá trình khi ma trận con còn ít block, làm efficiency giảm khi thêm luồng.
- Cách tổ chức theo ba pha có hàng rào giữa các panel. Mô hình task với quan hệ `depend` có thể chồng lấp một số công việc giữa các panel, nhưng số task rất lớn khi block nhỏ và cần một thiết kế/benchmark riêng.
- Kernel tự viết chưa đạt mức tối ưu cache và thanh ghi của BLAS/LAPACK. Một nhánh dùng `dpotrf`, `dtrsm` và `dsyrk/dgemm` sẽ là đối chứng thư viện có ý nghĩa, không nên trộn vào kết quả kernel tự viết.
- Kích thước block tối ưu phụ thuộc cache, SIMD và số luồng; giá trị 64 hiện tại phải được tuning lại sau thay đổi mã.
- Chưa có phân bổ first-touch hoặc ràng buộc NUMA. Trên máy nhiều socket, vị trí bộ nhớ có thể giới hạn scaling.
- `schedule(dynamic,1)` cân bằng tải nhưng có chi phí điều phối; cần so sánh với static hoặc block lớn hơn trên máy mục tiêu.

## 7. Kiểm thử và đo hiệu năng

Unit test phải bao phủ block size 1, block không chia hết `n`, block lớn hơn `n`, nhiều số luồng và ma trận không SPD. Nghiệm cuối phải có phần dư nhỏ so với `A,b` gốc.

Benchmark cần tuning lại block size thay vì giữ lựa chọn cũ một cách mặc định. Khi so sánh trước/sau, phải ghi cả thời gian tuần tự mới vì kernel dùng chung cũng đã được tối ưu. Speedup OpenMP phải lấy bản tuần tự được biên dịch bằng cùng compiler và cùng loại preset. Đặc biệt, kết quả Cholesky cũ không được gán cho mã mới trước khi chạy lại trên Lightning AI.

## 8. Trạng thái kiểm chứng hiện tại

Release, sanitizer và native Release đều build và đạt CTest trên Lightning AI. Các ca block size 1, 3, 16 cùng số luồng 1, 2, 4 đều cho nghiệm đúng trong unit test. Smoke test dữ liệu thật `n=1024`, block 64 có phần dư tương đối khoảng `5,29e-16` cho OpenMP.

Tuning scratch trên máy nhỏ từng cho block 32 là lựa chọn tốt nhất: median `solve_ms` 121,946 ms cho tuần tự, 122,154 ms cho OpenMP 1 luồng, 77,063 ms với 2 luồng và 42,443 ms với 4 luồng. Mức 4 luồng có một lượt nhiễu 120,551 ms. Các số này chỉ được giữ làm lịch sử, không dùng để khóa cấu hình máy 16 core.

Pilot sạch trên Lightning 16 core vật lý đo lại block 32/64 ở `n=4096`, 16 luồng và chọn block 64: 561,951 ms so với 581,306 ms. Trong main, Cholesky `n=9604` giảm từ 95520,655 ms ở OpenMP 1 luồng xuống 6894,431 ms ở 16 luồng, tương ứng strong scaling 13,855 lần và efficiency 0,866. Bảng đầy đủ nằm trong [`openmp_benchmark.md`](openmp_benchmark.md).
