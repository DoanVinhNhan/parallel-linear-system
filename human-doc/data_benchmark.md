# Lựa chọn và chuẩn hóa dữ liệu benchmark

## 1. Mục tiêu

Bộ dữ liệu phải phục vụ đồng thời Blocked Cholesky, Jacobi và Conjugate
Gradient trên CPU/GPU. Ma trận dùng để giải phải là ma trận thực, vuông,
đối xứng xác định dương (SPD), được lưu tường minh theo dạng đặc. Ngoài ba
kích thước dùng để đo khả năng mở rộng, cần có các trường hợp khác nhau về
miền ứng dụng, số điều kiện, tốc độ hội tụ và vế phải để kiểm tra tính đúng
và cách chương trình báo lỗi.

Không thể chỉ dựa vào nhãn SPD của nguồn. Mỗi ứng viên còn được kiểm tra:

1. kích thước, số phần tử khác 0 và checksum của tệp nén nguồn;
2. sai lệch đối xứng và tính hữu hạn của phần tử;
3. đường chéo dương và trị riêng gần 0 dương;
4. ước lượng số điều kiện;
5. bán kính phổ của ma trận lặp Jacobi;
6. phần dư của nghiệm tham chiếu sau khi tạo hệ `Ax=b`.

## 2. Nguồn dữ liệu

Nguồn chính là
[SuiteSparse Matrix Collection](https://sparse.tamu.edu/about), một bộ sưu tập
ma trận ứng dụng được dùng rộng rãi để kiểm thử thuật toán đại số tuyến tính.
Nguồn cung cấp siêu dữ liệu về miền ứng dụng, tính đối xứng, tính xác định
dương, hạng và số điều kiện; ma trận tải về ở định dạng Matrix Market.
Trang nguồn công bố dữ liệu theo giấy phép CC BY 4.0 và yêu cầu giữ nguồn,
trích dẫn cùng mô tả mọi thay đổi.

Thông tin của họ Harwell--Boeing cũng được đối chiếu với
[NIST Matrix Market](https://math.nist.gov/MatrixMarket/). NIST xác nhận
`bcsstk01` đến `bcsstk13` là SPD, còn `gr_30_30` là Laplacian sai phân hữu
hạn SPD. Các tệp nén thực tế được tải từ SuiteSparse để dùng một cơ chế
checksum và giấy phép thống nhất.

Các tài liệu cần trích dẫn là Davis và Hu (2011),
DOI [10.1145/2049662.2049663](https://doi.org/10.1145/2049662.2049663),
và Kolodziej et al. (2019),
DOI [10.21105/joss.01244](https://doi.org/10.21105/joss.01244).

## 3. Kết quả đánh giá

Bảng dưới lấy trực tiếp từ `metadata.json` do quy trình sinh. `kappa2` và
`rho_J` là ước lượng số điều kiện 2 và bán kính phổ của Jacobi. `rho_J<1`
là điều kiện hội tụ của Jacobi cổ điển.

| Bộ dữ liệu | Miền ứng dụng | n | kappa2 ước lượng | rho_J | Vai trò |
|---|---|---:|---:|---:|---|
| `ss-hb-bcsstk01-original` | Kết cấu | 48 | 8,82e5 | 1,101452 | Ca nhỏ để kiểm tra Cholesky/CG; Jacobi phải báo không hội tụ |
| `ss-hb-685-bus-original` | Mạng điện | 685 | 4,23e5 | 0,999763 | Jacobi hội tụ rất chậm |
| `ss-hb-gr-30-30-original` | PDE sai phân hữu hạn | 900 | 1,95e2 | 0,992317 | Jacobi hội tụ chậm, đối chứng PDE độc lập |
| `ss-hb-1138-bus-original` | Mạng điện | 1.138 | 8,57e6 | 0,999996 | Ca gần ngưỡng, không phù hợp đo speedup Jacobi |
| `ss-fidap-ex3-original` | CFD | 1.821 | 1,68e10 | 4,905144 | SPD khó; kiểm tra sai số Cholesky/CG |
| `ss-nasa-nasa2910-original` | Kết cấu NASA | 2.910 | 5,96e6 | 3,177179 | Có vế phải gốc; Jacobi phân kỳ |
| `ss-cannizzo-sts4098-original` | Kết cấu FEM | 4.098 | 2,17e8 | 4,131453 | Có vế phải gốc; ca lớn và khó |
| `ss-norris-fv1-principal-1024` | Laplace FEM | 1.024 | 7,75 | 0,834267 | Bộ scale chính, mức nhỏ |
| `ss-norris-fv1-principal-4096` | Laplace FEM | 4.096 | 8,73 | 0,852853 | Bộ scale chính, mức vừa |
| `ss-norris-fv1-original` | Laplace FEM | 9.604 | 8,81 | 0,854090 | Bộ scale chính, mức lớn |

Hai ứng viên không được đưa vào bộ dữ liệu:

- `Bai/mhd3200b`: nguồn ghi xác định dương nhưng trị riêng gần 0 ước
  lượng khoảng `1,37e-13`, số điều kiện khoảng `1,60e13` và `rho_J≈1,339`.
  Đây là ca gần suy biến trong FP64.
- `Boeing/msc01050`: siêu dữ liệu nguồn báo thiếu hạng số; kiểm tra độc lập cho
  số điều kiện khoảng `4,58e15` và `rho_J≈4,069`.

Việc loại hai ma trận này tránh biến lỗi điều kiện số thành lỗi cài đặt trong
giai đoạn đầu. Có thể bổ sung chúng sau dưới nhãn “kiểm tra gần suy biến” nếu
nhóm muốn nghiên cứu riêng.

## 4. Bộ benchmark chính và các bộ phụ

### 4.1. Bộ chung để đo hiệu năng

Bộ `main_shared_scaling` gồm ba kích thước `1024`, `4096` và `9604` của
`Norris/fv1`. `fv1` xuất phát từ phương trình Laplace 2D trên lưới phần tử
hữu hạn. Hai ma trận nhỏ là các ma trận con chính dẫn đầu của ma trận gốc.

Nếu `A` là SPD thì mọi ma trận con chính của `A` cũng SPD. `fv1` còn chéo
trội nghiêm ngặt theo từng hàng; khi bỏ bớt cột ở ma trận con, tổng trị tuyệt
đối ngoài đường chéo không tăng. Vì vậy ba kích thước đều phù hợp cho
Cholesky, CG và Jacobi. Chúng lần lượt cần khoảng 8 MiB, 128 MiB và 704 MiB
chỉ cho ma trận `A` ở FP64.

Ba ca này dùng cùng họ bài toán và cùng cách tạo vế phải, nên phù hợp để đo
ảnh hưởng của `n`, tile size, cấu hình kernel, truyền dữ liệu và speedup.

### 4.2. Bộ đa dạng số và miền ứng dụng

`external_original_diversity` giữ nguyên tám ma trận nguồn để kiểm tra:

- kết cấu, CFD, PDE và mạng điện;
- số điều kiện từ khoảng `8,8` đến `1,7e10`;
- Jacobi hội tụ nhanh, hội tụ rất chậm và phân kỳ;
- vế phải tự tạo và vế phải do nguồn cung cấp.

Những ca Jacobi phân kỳ chỉ dùng để kiểm tra `max_iters`, `stop_reason` và
trạng thái không hội tụ. Không dùng thời gian của chúng để tính speedup
Jacobi. Cholesky và CG vẫn có thể dùng các ca này nếu đạt cùng tiêu chuẩn
phần dư.

## 5. Tạo vế phải và nghiệm tham chiếu

`nasa2910` và `sts4098` có `b` trong tệp nén nguồn. Quy trình giữ nguyên `b`,
giải hệ bằng bộ giải thưa trực tiếp của SciPy để lưu `x_ref`, rồi tính lại
`b-Ax_ref`. Phần dư tương đối 2 lần lượt là khoảng `6,96e-15` và
`2,61e-14`.

Các ma trận còn lại không có vế phải. Pipeline tạo nghiệm xác định:

```text
x_ref[i] = 1 + 0.25 sin(i+1) + 0.125 cos(sqrt(2)(i+1))
b = A x_ref
x0 = 0
```

Cách này không dùng số ngẫu nhiên, cho phép tính sai số nghiệm trực tiếp và
đảm bảo CPU/GPU nhận đúng cùng một hệ.

## 6. Định dạng chuẩn hóa

Mỗi gói dữ liệu có `A.f64le.bin.gz`, `b.f64le.bin`, `x_ref.f64le.bin`,
`x0.f64le.bin` và `metadata.json`.

- Mọi số là FP64 little-endian.
- `A` được xếp theo hàng, không có header, tổng cộng đúng `8n^2` byte sau
  giải nén.
- Vector có đúng `n` phần tử và không nén.
- `metadata.json` ghi nguồn, giấy phép, phép biến đổi, checksum SHA-256,
  kích thước logic, chỉ số phổ và phần dư.
- Tệp nén Matrix Market gốc được giữ nguyên trong `raw/` để đối chiếu.

Trước khi benchmark, giải nén `A` vào `data/cache/<dataset-id>/`. Thời gian
giải nén không thuộc `solve_ms`. Nếu báo `total_ms` thì phải dùng cùng trạng
thái cache và cùng ranh giới đo cho CPU/GPU.

## 7. Kiểm chứng có thể tái lập

Chạy:

```bash
python3 scripts/data/prepare_suitesparse.py all
python3 scripts/data/prepare_suitesparse.py verify
```

Quy trình chỉ chấp nhận tệp nén có SHA-256 đúng manifest. Khi chuẩn hóa, nó
kiểm tra SPD số bằng trị riêng gần 0, ước lượng `rho_J` trên ma trận đối
xứng tương tự

```text
J_s = I - D^(-1/2) A D^(-1/2),
```

rồi ghi ma trận đặc theo từng khối hàng để không phải giữ thêm một bản đặc
trong RAM. Lệnh `verify` đọc ngược gzip, so checksum logic với ma trận được
tạo lại từ nguồn, kiểm tra độ dài vector và tính lại phần dư.

## 8. Giới hạn và phần mở rộng

Các nguồn bên ngoài hiện tại là ma trận có giá trị thưa nhưng được lưu và
xử lý theo dạng đặc. Điều này phù hợp để kiểm tra bộ nhớ và số phép tính của
triển khai ma trận đặc, nhưng chưa đại diện cho ma trận có hầu hết phần tử
khác 0. Khi nhóm chuyển sang dữ liệu tự sinh, nên bổ sung các họ SPD đặc có số
điều kiện điều khiển được; bộ đó phải nằm trong `data/generated/` và không
thay thế bộ ứng dụng bên ngoài.

Ca `n=9604` có `A` khoảng 704 MiB và chi phí Cholesky bậc ba lớn. Trước khi
chạy cần kiểm tra đủ RAM/VRAM cho ma trận, nhân tử và vùng làm việc. Nếu máy
không đủ tài nguyên, phải ghi trạng thái không chạy được; không tự ý đổi
kích thước rồi vẫn dùng cùng mã dataset.
