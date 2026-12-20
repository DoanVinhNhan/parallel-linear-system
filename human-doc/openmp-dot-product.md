# Tối ưu OpenMP cho tích vô hướng

## 1. Phạm vi

Tài liệu này mô tả quá trình hoàn thiện bản OpenMP của phép tích vô hướng

\[
s=x^Ty=\sum_{i=0}^{n-1}x_i y_i.
\]

Đây vừa là bài toán độc lập, vừa là phép toán nền được dùng khi tính chuẩn vector, phần dư và các đại lượng vô hướng trong CG. Mục tiêu là giảm thời gian chạy nhưng không thay đổi giao diện, kiểu dữ liệu FP64 hoặc cách báo lỗi.

## 2. Song song đúng là như thế nào?

Mỗi tích cục bộ `x[i] * y[i]` chỉ đọc hai phần tử cùng chỉ số và không phụ thuộc vào chỉ số khác. Vì vậy, miền chỉ số có thể chia thành các đoạn rời nhau cho các luồng. Mỗi luồng cộng vào một tổng riêng; cuối vòng lặp OpenMP gộp các tổng riêng bằng `reduction(+ : result)`.

Không được để mọi luồng cùng cập nhật trực tiếp một biến `result` thông thường vì đó là tranh chấp dữ liệu. `atomic` cho từng phần tử cho kết quả đúng nhưng buộc các lần cộng đi qua một điểm chung, làm mất phần lớn lợi ích song song. Reduction là cấu trúc phù hợp hơn.

Phép cộng số thực không có tính kết hợp tuyệt đối. Vì thứ tự gộp thay đổi theo số luồng, kết quả OpenMP có thể lệch vài đơn vị làm tròn so với bản tuần tự. Đây không phải lỗi đồng bộ; kiểm thử phải dùng sai số cho phép thay vì yêu cầu hai dãy bit luôn giống nhau.

## 3. Bản trước khi tối ưu

Bản OpenMP ban đầu đã có các điểm đúng và cần giữ lại:

- kiểm tra hai vector có cùng kích thước trước khi chạy;
- dùng `parallel for` với `reduction`, không có tranh chấp dữ liệu;
- dùng `schedule(static)` vì công việc ở mọi chỉ số gần như bằng nhau;
- dùng cùng hàm cho tích vô hướng độc lập và chuẩn L2.

Tuy vậy, trình biên dịch mới chỉ được yêu cầu chia vòng lặp giữa các luồng. Mã chưa nói rõ rằng phép nhân–cộng bên trong mỗi đoạn cũng có thể vector hóa. Mỗi lần gọi độc lập còn phải mở và đóng một vùng song song. Chi phí này nhỏ với vector lớn, nhưng đáng kể khi CG gọi nhiều phép reduction trên vector nhỏ hoặc vừa.

## 4. Các thay đổi đã thực hiện

### 4.1. Kết hợp OpenMP giữa các lõi và SIMD trong mỗi lõi

Vòng lặp cuối cùng dùng cấu trúc:

```cpp
#pragma omp parallel for simd reduction(+ : result) schedule(static)
```

`parallel for` chia chỉ số giữa các luồng, còn `simd` cho phép trình biên dịch dùng nhiều lane vector trong từng luồng. Reduction vẫn là điểm gộp duy nhất ở cuối phép toán.

### 4.2. Tối ưu các phép toán dùng chung

Phép nhân ma trận–vector OpenMP dùng con trỏ liên tục tới dữ liệu hàng và một vòng `omp simd reduction` cho tích vô hướng của từng hàng. Hàm `matvec_into` ghi kết quả vào vector do bên gọi cấp sẵn. CG nhờ đó dùng lại vùng nhớ của `Ap` thay vì cấp phát một vector ở mỗi vòng lặp.

Phép tính phần dư cũng dùng `parallel for simd reduction` để gộp đồng thời bình phương phần dư và bình phương vế phải.

### 4.3. Cấu hình biên dịch theo máy

Hai preset `cpu-sequential-native-release` và `cpu-openmp-native-release` bật `-march=native` cùng tối ưu liên thủ tục. Cả bản tuần tự và OpenMP phải dùng cặp preset tương ứng khi so sánh để tránh tạo speedup giả do khác cờ biên dịch. Preset Release thông thường vẫn được giữ để tạo binary dễ mang sang máy khác.

## 5. Cấu trúc OpenMP cuối cùng

1. Kiểm tra kích thước hai vector.
2. Chia tĩnh miền chỉ số cho các luồng.
3. Trong mỗi luồng, thực hiện nhân–cộng bằng SIMD khi trình biên dịch hỗ trợ.
4. Mỗi luồng giữ tổng riêng.
5. OpenMP gộp các tổng riêng khi kết thúc vòng lặp.
6. Trả về một giá trị FP64.

Không có giao tiếp giữa các luồng trong lúc xử lý từng phần tử. Chỉ có một lần gộp và đồng bộ ở cuối.

## 6. Những điểm chưa tối ưu hoàn toàn

- Một tích vô hướng độc lập vẫn phải tạo hoặc đánh thức nhóm luồng. Với vector nhỏ, bản tuần tự có thể nhanh hơn.
- Reduction chuẩn không bảo đảm cùng thứ tự cộng giữa các số luồng và không dùng Kahan hay pairwise summation có kiểm soát. Độ chính xác cao hơn sẽ làm tăng chi phí và là một thí nghiệm riêng.
- Mã chưa chọn ngưỡng tự động để chuyển về tuần tự khi `n` nhỏ.
- Hiệu năng cuối cùng còn phụ thuộc độ rộng SIMD, băng thông bộ nhớ, cách gắn luồng vào lõi và vị trí cấp phát bộ nhớ NUMA.
- Trong CG tối ưu, các reduction liên quan đã được đặt trong một vùng song song duy trì xuyên suốt thay vì gọi hàm tích vô hướng độc lập. Vì vậy benchmark bài tích vô hướng riêng không đại diện đầy đủ cho chi phí reduction bên trong CG.

## 7. Kiểm chứng cần thực hiện

- Đối chiếu bản tuần tự và OpenMP với vector nhỏ biết trước kết quả.
- Chạy với 1, 2 và 4 luồng trong unit test; chiến dịch scaling chỉ dùng các mức luồng thật sự được máy cấp.
- Kiểm tra lỗi kích thước không khớp.
- Với benchmark, dùng cùng dữ liệu, compiler, cờ tối ưu và số lần chạy nóng; báo median cùng độ phân tán.
- Không suy ra cải thiện hiệu năng chỉ từ thay đổi mã. Kết quả trước tối ưu và sau tối ưu phải được lưu thành hai chiến dịch riêng trên cùng máy Lightning AI.

## 8. Trạng thái kiểm chứng hiện tại

Chiến dịch riêng trên Lightning AI 16 core vật lý đã hoàn tất 255/255
measurement OpenMP/MPI ở ba độ dài `2^20`, `2^24`, `2^26`. Với OpenMP, điểm
tốt nhất lần lượt dùng 4, 12 và 16 luồng; speedup so với binary tuần tự là
1,703; 3,297 và 4,536. Sai số tuyệt đối của mọi lượt chạy bằng 0. Bảng đầy đủ,
biểu đồ và phân tích băng thông bộ nhớ nằm trong
[`dot_product_benchmark.md`](dot_product_benchmark.md).
