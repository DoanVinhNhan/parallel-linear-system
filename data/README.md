# Dữ liệu cho kiểm thử và benchmark

Thư mục này chứa dữ liệu đầu vào dùng chung cho Blocked Cholesky, Jacobi
và Conjugate Gradient. Bộ hiện tại lấy từ
[SuiteSparse Matrix Collection](https://sparse.tamu.edu/about), sau đó được
kiểm tra và đưa về một định dạng nhị phân thống nhất cho chương trình CPU/GPU.

## Bố cục

```text
data/
├── external/suitesparse/
│   ├── ATTRIBUTION.md
│   ├── raw/                 # tệp nén Matrix Market gốc, giữ nguyên
│   └── normalized/          # gói dữ liệu FP64 dùng bởi chương trình
├── manifests/
│   ├── suitesparse-v1.json
│   └── benchmark-suites-v1.json
├── cache/                   # dữ liệu đã giải nén, không commit
├── fixtures/
└── generated/               # dành cho dữ liệu tự sinh sau này
```

Mỗi gói trong `external/suitesparse/normalized/<dataset-id>/` gồm:

- `A.f64le.bin.gz`: ma trận đặc lưu theo hàng, FP64 little-endian, nén gzip;
- `b.f64le.bin`: vector vế phải;
- `x_ref.f64le.bin`: nghiệm tham chiếu;
- `x0.f64le.bin`: nghiệm khởi tạo bằng 0;
- `metadata.json`: nguồn, phép biến đổi, kích thước, chỉ số kiểm tra và
  checksum của từng tệp.

Ma trận nguồn có giá trị thưa nhưng gói chuẩn hóa biểu diễn ma trận đặc:
chương trình phải cấp phát và thực hiện theo kích thước `n*n`. Kích thước
nén nhỏ không phải là lượng bộ nhớ cần dùng khi chạy benchmark.

## Bộ benchmark nên dùng

`main_shared_scaling` là bộ đo chính dùng chung cho cả ba bộ giải:

| Dataset | n | Dung lượng A khi giải nén | rho Jacobi ước lượng |
|---|---:|---:|---:|
| `ss-norris-fv1-principal-1024` | 1.024 | 8 MiB | 0,834267 |
| `ss-norris-fv1-principal-4096` | 4.096 | 128 MiB | 0,852853 |
| `ss-norris-fv1-original` | 9.604 | khoảng 704 MiB | 0,854090 |

Ba ma trận cùng xuất phát từ bài toán Laplace phần tử hữu hạn `Norris/fv1`.
Hai kích thước nhỏ là ma trận con chính nên vẫn SPD; cả ba có bán kính phổ
Jacobi nhỏ hơn 1. Cách chọn cùng một họ bài toán giúp việc so sánh theo kích
thước ít bị lẫn với khác biệt miền ứng dụng.

Các nhóm còn lại trong `benchmark-suites-v1.json` phục vụ kiểm tra độ bền
số, hội tụ chậm, phân kỳ Jacobi và vế phải gốc. Không dùng ca được đánh dấu
`jacobi_expected_diverge` để tính speedup Jacobi.

## Tái tạo và kiểm tra

Yêu cầu Python 3, NumPy, SciPy và `certifi`. Chạy từ thư mục gốc repo:

```bash
python3 scripts/data/prepare_suitesparse.py all
python3 scripts/data/prepare_suitesparse.py verify
```

Để giải nén một ma trận vào `data/cache/` trước khi chạy chương trình:

```bash
python3 scripts/data/prepare_suitesparse.py materialize \
  --id ss-norris-fv1-principal-4096
```

Thời gian giải nén và đọc file phải được ghi riêng, không nhập vào
`solve_ms`. Nếu đo `total_ms` từ đầu vào đến đầu ra thì phải dùng cùng trạng
thái cache cho CPU và GPU.

## Nguồn và quyền sử dụng

Xem `external/suitesparse/ATTRIBUTION.md`. Tệp nén gốc được kiểm tra bằng
SHA-256. Các biến thể `principal` được đổi tên và ghi rõ phép lấy ma trận con
chính theo yêu cầu CC BY 4.0. Không sửa giá trị của các ma trận có hậu tố
`original`; thay đổi chỉ gồm cách lưu và cách tạo hoặc giải vế phải.

Phân tích tiêu chí chọn, các ca bị loại và vai trò của từng bộ nằm trong
`human-doc/data_benchmark.md`.
