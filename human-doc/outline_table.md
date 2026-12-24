# MỤC LỤC BÁO CÁO VÀ PHÂN CÔNG CÔNG VIỆC

**Đề tài:** Giải hệ phương trình tuyến tính song song trên CPU và GPU.

**Thành viên:** Đặng Thị Thùy Dương (Dương), Đoàn Vĩnh Nhân (Nhân).

Khung báo cáo gồm 5 chương và phụ lục. Các bước checklist được giữ nguyên. PCAM được trình bày độc lập với công nghệ triển khai.

## Chương 1. Giới thiệu và cơ sở lý thuyết

| Mục | Nội dung chính | Bước checklist | Kết quả cần đạt | Phụ trách |
|---|---|---|---|---|
| 1.1. Đặt vấn đề và mục tiêu nghiên cứu | Bối cảnh, nhu cầu song song hóa, mục tiêu và phạm vi | 1 | Xác định phạm vi đồ án | Dương |
| 1.2. Bài toán giải hệ phương trình tuyến tính | Hệ Ax=b, SPD, chéo trội, phương pháp trực tiếp và phương pháp lặp | 1, 5 | Nêu giả thiết và bài toán | Dương |
| 1.3. Phương pháp thiết kế PCAM | Phân hoạch, giao tiếp, tích tụ và ánh xạ | 7 | Giải thích phương pháp luận | Dương |
| 1.4. Các mô hình lập trình song song | OpenMP, MPI, CUDA, mô hình bộ nhớ và đơn vị thực thi | 2, 8 | Phân biệt ba nền tảng | Nhân |

## Chương 2. Phân tích và thiết kế thuật toán song song

| Mục | Nội dung chính | Bước checklist | Kết quả cần đạt | Phụ trách |
|---|---|---|---|---|
| **2.1. Bài toán tích vô hướng** | | | | **Nhân** |
| 2.1.1. Cơ sở lý thuyết và thuật toán tuần tự | Công thức, giả thuật toán, độ phức tạp | 4 | Xác định thuật toán cơ sở | Nhân |
| 2.1.2. Phân tích khả năng song song hóa | Tích thành phần độc lập và reduction | 4 | Xác định phụ thuộc dữ liệu | Nhân |
| 2.1.3. Thiết kế theo PCAM | Bốn bước PCAM cho tích vô hướng | 4 | Thiết kế tác vụ và ánh xạ | Nhân |
| **2.2. Phương pháp Jacobi** | | | | **Dương** |
| 2.2.1. Cơ sở lý thuyết và thuật toán tuần tự | Công thức lặp, hội tụ, tiêu chuẩn dừng, giả thuật toán và độ phức tạp | 6 | Mô tả thuật toán cơ sở | Dương |
| 2.2.2. Phân tích khả năng song song hóa | Tính độc lập theo hàng, phụ thuộc giữa các vòng lặp và tính phần dư | 7 | Xác định các tác vụ độc lập | Dương |
| 2.2.3. Thiết kế theo PCAM | Cập nhật nghiệm và kiểm tra điều kiện dừng | 7 | Thiết kế PCAM đầy đủ | Dương |
| **2.3. Phương pháp Blocked Cholesky** | | | | **Dương** |
| 2.3.1. Cơ sở lý thuyết và thuật toán tuần tự | Phân rã Cholesky, thế tiến, thế lùi và độ phức tạp | 6 | Mô tả thuật toán cơ sở | Dương |
| 2.3.2. Phân tích khả năng song song hóa | Phân rã theo khối, POTRF, TRSM, GEMM và phụ thuộc dữ liệu | 7 | Xác định các tác vụ độc lập | Dương |
| 2.3.3. Thiết kế theo PCAM | Phân rã ma trận và hai phép thế | 7 | Thiết kế PCAM đầy đủ | Dương |
| **2.4. Phương pháp Conjugate Gradient** | | | | **Nhân** |
| 2.4.1. Cơ sở lý thuyết và thuật toán tuần tự | Công thức, hội tụ, giả thuật toán và độ phức tạp | 6 | Mô tả thuật toán cơ sở | Nhân |
| 2.4.2. Phân tích khả năng song song hóa | Nhân ma trận–vector, cập nhật vector và reduction | 7 | Xác định phụ thuộc dữ liệu | Nhân |
| 2.4.3. Thiết kế theo PCAM | Bốn bước PCAM cho CG | 7 | Thiết kế PCAM đầy đủ | Nhân |

## Chương 3. Cài đặt chương trình

| Mục | Nội dung chính | Bước checklist | Kết quả cần đạt | Phụ trách |
|---|---|---|---|---|
| 3.1. Cấu trúc chương trình và tổ chức dữ liệu | Cấu trúc mã nguồn, input, output, định dạng file, row-major và quản lý bộ nhớ | 3, 5 | Mô tả luồng dữ liệu và tổ chức code | Nhân |
| **3.2. Cài đặt bài toán tích vô hướng** | | | | **Nhân** |
| 3.2.1. Phiên bản tuần tự | Hàm tính tích vô hướng và cộng dồn | 4 | Mô tả mã nguồn cơ sở | Nhân |
| 3.2.2. Phiên bản OpenMP | Chia vòng lặp và reduction | 4 | Giải thích cách thực thi | Nhân |
| 3.2.3. Phiên bản MPI | Phân phối dữ liệu và truyền thông | 4 | Giải thích cách thực thi | Nhân |
| 3.2.4. Phiên bản CUDA | Grid-stride loop và reduction | 4 | Giải thích cách thực thi | Nhân |
| **3.3. Cài đặt phương pháp Jacobi** | | | | **Dương** |
| 3.3.1. Phiên bản tuần tự | Vòng lặp, hai buffer nghiệm và kiểm tra dừng | 6 | Mô tả mã nguồn cơ sở | Dương |
| 3.3.2. Phiên bản OpenMP | Chia hàng, SIMD, reduction và đồng bộ | 8 | Liên hệ code với PCAM | Dương |
| 3.3.3. Phiên bản MPI | Chia hàng, Allgatherv và Allreduce | 8 | Liên hệ code với PCAM | Dương |
| 3.3.4. Phiên bản CUDA | Ánh xạ block theo hàng và reduction | 8 | Liên hệ code với PCAM | Dương |
| **3.4. Cài đặt phương pháp Blocked Cholesky** | | | | **Dương** |
| 3.4.1. Phiên bản tuần tự | Phân rã và giải hai hệ tam giác | 6 | Mô tả mã nguồn cơ sở | Dương |
| 3.4.2. Phiên bản OpenMP | POTRF, TRSM, GEMM, lịch tĩnh, lịch động và SIMD | 8 | Liên hệ code với PCAM | Dương |
| 3.4.3. Phiên bản MPI | Phân phối ma trận, trao đổi khối và tập hợp kết quả | 8 | Liên hệ code với PCAM | Dương |
| 3.4.4. Phiên bản CUDA | Kernel POTRF, TRSM, GEMM và hai phép thế | 8 | Liên hệ code với PCAM | Dương |
| **3.5. Cài đặt phương pháp Conjugate Gradient** | | | | **Nhân** |
| 3.5.1. Phiên bản tuần tự | Các hàm tính toán chính | 6 | Mô tả mã nguồn cơ sở | Nhân |
| 3.5.2. Phiên bản OpenMP | Chia hàng và reduction | 8 | Liên hệ code với PCAM | Nhân |
| 3.5.3. Phiên bản MPI | Tính toán cục bộ và truyền thông | 8 | Liên hệ code với PCAM | Nhân |
| 3.5.4. Phiên bản CUDA | Các kernel và cơ chế đồng bộ | 8 | Liên hệ code với PCAM | Nhân |

## Chương 4. Thực nghiệm và đánh giá kết quả

| Mục | Nội dung chính | Bước checklist | Kết quả cần đạt | Phụ trách |
|---|---|---|---|---|
| **4.1. Thiết kế thực nghiệm** | | | | |
| 4.1.1. Bộ dữ liệu thực nghiệm | Nguồn dữ liệu, kích thước, tính chất ma trận và nghiệm tham chiếu | 5 | Mô tả dữ liệu có thể tái lập | Nhân |
| 4.1.2. Môi trường và cấu hình | CPU, GPU, RAM, compiler, thư viện, thread, rank và kích thước khối | 2, 11 | Công bố cấu hình đo | Nhân |
| 4.1.3. Phương pháp đo và chỉ số đánh giá | Warm-up, số lượt đo, median, min–max, solve time, total time, speedup và efficiency | 10, 11, 12 | Xác định quy trình đo và công thức | Nhân |
| 4.1.4. Tiêu chuẩn kiểm chứng | Phần dư, sai số nghiệm và điều kiện chấp nhận | 9 | Xác định tiêu chí đúng đắn | Dương |
| 4.2. Kết quả kiểm chứng tính đúng đắn | Kết quả kiểm thử, sai số, số vòng lặp và tính nhất quán | 9 | Đối chiếu với tiêu chuẩn kiểm chứng | Dương |
| 4.3. Kết quả thực nghiệm tích vô hướng | Bảng, biểu đồ và phân tích hiệu năng | 4, 11–14 | Đánh giá A1 | Nhân |
| **4.4. Kết quả thực nghiệm Jacobi** | | | | **Dương** |
| 4.4.1. Kết quả OpenMP | Thời gian, speedup, efficiency và giới hạn băng thông | 11–14 | Đánh giá khả năng mở rộng | Dương |
| 4.4.2. Kết quả MPI | Khả năng mở rộng và chi phí truyền thông | 11–14 | Đánh giá hiệu năng MPI | Dương |
| 4.4.3. Kết quả CUDA | So sánh L4, A100, thời gian giải và tổng thời gian | 11–14 | Đánh giá hiệu năng GPU | Dương |
| **4.5. Kết quả thực nghiệm Blocked Cholesky** | | | | **Dương** |
| 4.5.1. Kết quả OpenMP | Hiệu quả GEMM và khả năng mở rộng | 11–14 | Đánh giá khả năng mở rộng | Dương |
| 4.5.2. Kết quả MPI | Chi phí truyền thông và cân bằng tải | 11–14 | Đánh giá hiệu năng MPI | Dương |
| 4.5.3. Kết quả CUDA | Hiệu năng GPU và các bước hạn chế song song | 11–14 | Đánh giá hiệu năng GPU | Dương |
| 4.6. Kết quả thực nghiệm Conjugate Gradient | Kết quả OpenMP, MPI và CUDA, hội tụ và reduction | 11–14 | Đánh giá CG | Nhân |
| 4.7. So sánh và đánh giá tổng hợp | So sánh thuật toán, nền tảng, khả năng mở rộng và giới hạn hiệu năng | 13, 14 | Tổng hợp nhận xét có căn cứ | Cả hai |

## Chương 5. Kết luận và hướng phát triển

| Mục | Nội dung chính | Bước checklist | Kết quả cần đạt | Phụ trách |
|---|---|---|---|---|
| 5.1. Kết quả đạt được | Tổng kết thiết kế, triển khai, kiểm chứng và thực nghiệm | 13, 15 | Tổng kết đóng góp | Dương |
| 5.2. Hạn chế và hướng phát triển | Giới hạn dữ liệu, phần cứng, truyền thông và hướng tối ưu | 13, 15 | Nêu hạn chế và hướng nghiên cứu | Nhân |

## Tài liệu tham khảo

Tổng hợp các nguồn đã sử dụng trong báo cáo. Mỗi thành viên chịu trách nhiệm kiểm tra trích dẫn trong phần mình viết.

## Phụ lục

| Mục | Nội dung chính | Bước checklist | Kết quả cần đạt | Phụ trách |
|---|---|---|---|---|
| A. Hướng dẫn biên dịch và chạy chương trình | Lệnh build, run và cấu hình môi trường | 16 | Hướng dẫn tái lập | Nhân |
| B. Mã nguồn và repository | Link GitHub và hướng dẫn tra cứu mã nguồn | 16 | Truy cập sản phẩm | Nhân |
| C. Kết quả thực nghiệm bổ sung | Bảng số liệu đầy đủ, log và kết quả khảo sát tham số | 12, 16 | Cung cấp minh chứng thực nghiệm | Nhân |

## Lưu ý khi viết

- Chương 2 trình bày thuật toán và PCAM, Chương 3 giải thích mã nguồn thực tế, không lặp lại toàn bộ công thức và giả thuật toán.
- Chương 4 sử dụng số liệu thực nghiệm đã ghi nhận. Phân biệt nhận xét từ số liệu với giả thuyết giải thích hiệu năng.
- Giữ thống nhất ký hiệu, thuật ngữ, cấu hình và tài liệu tham khảo giữa hai thành viên.
- Không đưa số liệu chưa kiểm chứng vào báo cáo.
