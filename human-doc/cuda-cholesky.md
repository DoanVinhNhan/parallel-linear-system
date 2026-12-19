# Tối ưu CUDA cho Blocked Cholesky

## 1. Cấu trúc phụ thuộc của thuật toán

Với mỗi panel của Right-Looking Blocked Cholesky, thứ tự bắt buộc là:

1. phân tích block đường chéo;
2. giải panel nằm dưới block đường chéo;
3. dùng panel vừa có để cập nhật ma trận con phía sau.

Không thể cập nhật ma trận con trước khi panel hoàn thành. Panel tiếp theo cũng
không thể bắt đầu trước khi lần cập nhật hiện tại kết thúc. Mã dùng một CUDA
stream, vì vậy ranh giới kernel giữ đúng thứ tự này mà không cần đồng bộ host
sau từng pha.

Trong pha cập nhật, mỗi phần tử ở tam giác dưới của ma trận con chỉ do một
thread ghi. Hai phép thế tam giác có phụ thuộc theo hàng: hàng sau của thế tiến
cần kết quả hàng trước, còn hàng trước của thế lùi cần kết quả các hàng sau.
Không được chạy đồng thời các hàng này như các hàng Jacobi.

## 2. Bản CUDA ban đầu

Bản đầu đúng về thứ tự nhưng còn mang tính đối chứng đơn giản:

- block đường chéo được phân tích bởi một thread GPU;
- mỗi thread giải một hàng của panel;
- mỗi thread cập nhật một phần tử của ma trận con và tự duyệt toàn bộ chiều
  rộng panel;
- thế tiến phát một kernel cho từng hàng và thế lùi tiếp tục phát một kernel
  cho từng hàng;
- ma trận factor được giữ trên device, chỉ dùng tam giác dưới;
- cờ trạng thái dừng các pha sau nếu gặp pivot không dương;
- block cuối không đủ kích thước vẫn được giới hạn bởi `panel_end`.

Bản này ưu tiên tính đúng nhưng chưa tận dụng tốt GPU. Phân tích block đường
chéo có rất ít song song; cập nhật ma trận con đọc lại cùng dữ liệu panel nhiều
lần từ global memory; hai phép thế tạo tổng cộng `2n` lần phát kernel.

## 3. Các thay đổi đã thực hiện

### 3.1. Block đường chéo dùng một block hợp tác

Các cột trong block vẫn phải xử lý lần lượt vì có phụ thuộc Cholesky. Trong
mỗi cột, các thread cùng tính tổng bình phương để tạo pivot bằng reduction
trong block. Sau khi pivot được xác nhận, các hàng bên dưới cột được chia cho
các thread. Hàng rào block bảo đảm cột hiện tại hoàn thành trước cột kế tiếp.

### 3.2. Một block hợp tác cho mỗi hàng của panel

Mỗi block chịu trách nhiệm một hàng bên dưới block đường chéo. Với từng cột
panel, các thread chia nhau tích vô hướng, gộp tổng rồi thread 0 ghi phần tử
mới. Các cột panel vẫn đi tuần tự vì phần tử ở cột sau cần các phần tử trước
của cùng hàng.

### 3.3. Cập nhật ma trận con bằng tile shared memory

Kernel cập nhật dùng block `16 x 16`. Với mỗi đoạn 16 cột của panel, hai tile
dữ liệu được nạp vào shared memory. Mỗi giá trị được nhiều thread dùng lại để
tính một tile `16 x 16` của phép cập nhật hạng thấp. Chỉ các block thuộc tam
giác dưới được xử lý; trong tile đường chéo, thread chỉ ghi khi `column<=row`.

Cách này thay việc mỗi phần tử tự đọc lại toàn bộ panel từ global memory bằng
các lần nạp theo đoạn liên tiếp và tái sử dụng trong block.

### 3.4. Giảm `2n` kernel thế tam giác còn hai kernel

Thế tiến chạy trong một kernel gồm một block. Các thread hợp tác tính tích vô
hướng của từng hàng; thread 0 ghi nghiệm trung gian rồi toàn block đồng bộ
trước hàng kế tiếp. Thế lùi dùng cấu trúc tương tự theo thứ tự ngược.

Phụ thuộc tuần tự theo hàng vẫn còn, nhưng chi phí phát kernel giảm từ `2n`
kernel còn một kernel thế tiến và một kernel thế lùi.

## 4. Trình tự CUDA sau tối ưu

```text
đưa A và b lên device
với mỗi panel
  1 block hợp tác phân tích block đường chéo
  mỗi hàng dưới đường chéo có 1 block hợp tác giải panel
  lưới block 16x16 cập nhật các tile thuộc tam giác dưới
đưa cờ trạng thái về host một lần
1 block thực hiện toàn bộ thế tiến
1 block thực hiện toàn bộ thế lùi
đưa nghiệm về host và kiểm tra phần dư
```

`block_size` là kích thước panel của thuật toán. `threads_per_block` điều khiển
block hợp tác ở phân tích, panel và hai phép thế. Tile 16 của pha cập nhật là
một tham số CUDA riêng; ba khái niệm này không được coi là cùng một kích thước.

## 5. Vì sao bản sau tối ưu vẫn đúng?

- Trong block đường chéo, reduction hoàn thành trước khi pivot được dùng; hàng
  rào cuối cột hoàn tất mọi giá trị dưới pivot trước cột sau.
- Mỗi block panel chỉ ghi một hàng. Các cột trong hàng được xử lý tuần tự và
  đồng bộ sau mỗi cột.
- Kernel cập nhật chỉ đọc panel đã hoàn thành trên cùng stream. Mỗi phần tử tam
  giác dưới chỉ có một thread ghi.
- Tất cả thread của tile đều đi qua cùng các hàng rào shared memory; thread ở
  biên chỉ bỏ lần ghi cuối, không thoát giữa vòng nạp tile.
- Cờ pivot không hợp lệ được ghi trước khi pha sau bắt đầu; host kiểm tra cờ
  trước hai phép thế.
- Trong thế tiến/lùi, toàn block đồng bộ sau khi thread 0 ghi nghiệm của một
  hàng, nên hàng kế tiếp đọc được giá trị mới.

## 6. Những điểm chưa tối ưu hoàn toàn

- Các cột trong block đường chéo và trong mỗi hàng panel vẫn có phụ thuộc thật,
  nên không thể song song hoàn toàn.
- Hai phép thế chỉ dùng một block. Chúng giảm chi phí phát kernel nhưng không
  khai thác toàn GPU; với `n` lớn đây có thể là phần tuần tự đáng kể.
- Tile cập nhật đang cố định ở 16. Cần profiling để so với tile khác và kiểm tra
  occupancy, số thanh ghi, shared memory và xung đột bank.
- Chưa dùng nhiều stream để chồng lấp các tile độc lập. Cách này chỉ nên thêm
  sau khi bản một stream qua đầy đủ kiểm thử đúng và sanitizer.
- Chưa dùng cuBLAS/cuSOLVER. Có thể bổ sung chúng làm đường chuẩn thư viện,
  không thay bản kernel giáo dục của nhóm.
- Block đường chéo nhỏ có thể không dùng hết số thread đã cấu hình. Tuning phải
  xét đồng thời `block_size` và `threads_per_block`.
- Ma trận được lưu đầy đủ dù chỉ tam giác dưới được cập nhật. Định dạng packed
  sẽ giảm bộ nhớ nhưng làm truy cập và đối chiếu CPU phức tạp hơn, nên chưa áp
  dụng.

## 7. Kiểm thử và benchmark

Kiểm thử phải gồm ma trận SPD biết trước, ma trận không SPD, block cuối bị dư,
`block_size=1`, kích thước không chia hết cho 16 và nghiệm cuối qua phần dư
`b-Ax`. Compute Sanitizer cần chạy cả `memcheck`, `racecheck`, `initcheck` và
`synccheck`, đặc biệt cho kernel tile shared memory.

Tuning trên L4 sẽ so các `block_size` 16, 32, 64 và các mức thread/block đã quy
định. Cần đo riêng phân tích, hai phép thế, truyền dữ liệu và end-to-end nếu
profiling cho phép. Kết luận về tile hoặc số thread chỉ được đưa ra sau khi số
liệu trên cùng commit ổn định.

## 8. Trạng thái kiểm chứng

Ngày 19/12/2026, bản hợp tác theo block, tile shared memory và hai kernel thế
tam giác đã build thành công bằng `nvcc` 12.0 cho `sm_89` ở cả Debug và Release
trên Lightning CPU Studio. Hai CTest không cần GPU đạt 2/2 ở cả hai preset. Vì
Studio hiện tại không có GPU, tính đúng runtime, cờ non-SPD, Compute Sanitizer
và hiệu năng chưa được xác nhận. Các thay đổi trên là thiết kế đã cài đặt, chưa
phải kết quả benchmark.
