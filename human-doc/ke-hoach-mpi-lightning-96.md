# Kế hoạch chạy MPI CPU trên Lightning AI 96 CPU

## 1. Mục tiêu và phạm vi

Phiên này đo khả năng mở rộng mạnh của MPI thuần CPU trên một Lightning AI
Studio. Mỗi rank dùng một CPU thread; không kết hợp OpenMP, CUDA hoặc nhiều
node. Ba bộ giải dùng cùng ma trận đặc SPD, FP64, dung sai và phép kiểm chứng
cuối như các backend đã có.

Tên “96 CPU” trên giao diện chưa đủ để kết luận có 96 core vật lý. Preflight
phải phân biệt một trong hai profile:

- `physical-48-smt-96`: 48 core vật lý, 96 luồng phần cứng;
- `physical-96`: 96 core vật lý, không có SMT.

Scaling chính chỉ dùng tối đa số core vật lý. Nếu máy có 48 core và 96 luồng,
điểm 96 rank được chạy riêng như phép thử SMT và không được gọi là scaling
96 core.

## 2. Trạng thái trước khi bật máy

- [x] Bốn backend MPI CPU đã được tối ưu và kiểm tra trên Lightning CPU miễn
  phí.
- [x] Debug và native Release đã đạt CTest với 1, 2, 4 và 8 rank.
- [x] Dữ liệu `n=1024`, `4096`, `9604`, checksum và runner đã có.
- [x] Script preflight có thể đo core vật lý, SMT, socket, NUMA, RAM, MPI và
  kiểm tra binding.
- [x] Validation, pilot, main và phép thử SMT đã có tệp cấu hình riêng.
- [x] Main yêu cầu worktree sạch, một warm-up và năm lượt đo.
- [ ] Người dùng xác nhận số dư và giá ngay trước khi bật Studio.
- [ ] Studio 96 CPU đã ở trạng thái `Running` và SSH hoạt động.

## 3. Ngân sách và giới hạn thời gian

Giá `4,79 credit/giờ` là giá người dùng đã quan sát trên giao diện, không phải
bản ghi billing. Quy đổi để kiểm soát phiên chạy:

| Thời gian | Chi phí danh nghĩa |
|---:|---:|
| 10 phút | 0,80 credit |
| 30 phút | 2,40 credit |
| 60 phút | 4,79 credit |
| 90 phút | 7,19 credit |
| 120 phút | 9,58 credit |

Mục tiêu là hoàn tất trong 90 phút; trần cứng là 120 phút. Giữ tối thiểu
5 credit dự phòng. Dừng sớm nếu preflight không đạt trong 10 phút hoặc nếu số
dư chạm mức dự phòng.

| Pha | Giới hạn |
|---|---:|
| Preflight và chọn profile | 5 phút |
| Build, CTest, chuẩn bị dữ liệu | 15 phút |
| Validation | 5 phút |
| Pilot | 20 phút |
| Main | 60 phút |
| Kiểm tra, đóng gói kết quả | 15 phút |

Các giới hạn trên là ngân sách vận hành, không phải thời gian benchmark đã đo.
Runner hỗ trợ `--resume`, nên nếu main chạm trần thời gian thì giữ toàn bộ bản
ghi đã có, dừng Studio và tiếp tục trong phiên khác.

## 4. Preflight và metadata

Làm việc trong một clone sạch của commit đã push. Không sửa repo cũ nếu repo đó
đang bẩn. Ghi metadata ra `/tmp` để main vẫn có worktree sạch; tải tệp này về
và đưa vào `benchmarks/environments/` sau phiên chạy.

```bash
python3 benchmarks/runner/capture_mpi_environment.py \
  --output /tmp/lightning-mpi-cpu-96-YYYYMMDD.json \
  --environment-id lightning-data-prep-96cpu-YYYYMMDD \
  --starting-credits REPLACE_WITH_CURRENT_BALANCE \
  --hourly-rate 4.79 \
  --hard-stop-balance 5 \
  --expected-logical-cpus 96
```

Script chỉ trả mã thành công khi:

- `lscpu` xác định được đúng 96 CPU logic và một trong hai profile hỗ trợ;
- `numactl`, `g++`, CMake, Ninja, `mpicxx`, `mpiexec`, `ompi_info` sẵn có;
- worktree sạch;
- thử gắn bốn rank vào core thành công;
- thử khởi tạo số rank bằng số core vật lý thành công.

Nếu profile là `physical-48-smt-96`, script còn thử khả năng khởi tạo 96 rank
gắn theo hardware thread. Lỗi của phép thử SMT không chặn scaling 48 core,
nhưng phải được ghi nhận và khi đó không chạy campaign SMT.

Không lưu hostname, tài khoản, token, SSH key hoặc toàn bộ biến môi trường.

## 5. Build và kiểm thử

Hai binary dùng để tính speedup phải được build trên chính máy 96 CPU bằng
cùng compiler và cùng chế độ native Release:

```bash
cmake --preset cpu-sequential-native-release
cmake --build --preset cpu-sequential-native-release

cmake --preset cpu-mpi-debug
cmake --build --preset cpu-mpi-debug
ctest --preset cpu-mpi-debug

cmake --preset cpu-mpi-native-release
cmake --build --preset cpu-mpi-native-release
ctest --preset cpu-mpi-native-release
```

Điều kiện đạt: mọi target build thành công, CTest đạt 6/6 cho cả Debug và
native Release, không có cảnh báo compiler mới hoặc lỗi binding. CTest 8 rank
chỉ kiểm tra tính đúng; nó không thay validation trên dữ liệu chuẩn.

## 6. Validation

Validation có 15 cấu hình: ba thuật toán, một bản tuần tự và MPI với
`{1,2,4,8}` rank trên `n=1024`. Mỗi cấu hình có một warm-up và một lượt đo.

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-96-validation.json
```

Chỉ đi tiếp khi 15/15 warm-up và 15/15 lượt đo đạt, ba bộ giải trả `success`,
số vòng không đổi theo số rank và phần dư/sai số nghiệm nằm trong ngưỡng.

## 7. Pilot theo topology

Pilot dùng `n=4096`, block size 64 đã được khóa trước khi nhìn kết quả, một
warm-up và ba lượt đo.

Nếu preflight chọn `physical-48-smt-96`:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-96-pilot-48core.json
```

Tệp này có 30 cấu hình: bản tuần tự và MPI với
`{1,2,4,8,12,16,24,32,48}` rank cho ba thuật toán. Tổng cộng 30 warm-up và
90 lượt đo.

Nếu preflight chọn `physical-96`:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-96-pilot-96core.json
```

Tệp này có 36 cấu hình: bản tuần tự và MPI với
`{1,2,4,8,12,16,24,32,48,64,96}` rank. Tổng cộng 36 warm-up và 108 lượt đo.

Pilot không dùng để loại các điểm scaling xấu khỏi main. Nó dùng để phát hiện
binding sai, lỗi NUMA, thiếu bộ nhớ, nhiễu bất thường hoặc thời gian quá dài.
Hiệu năng ngừng tăng hay giảm ở số rank lớn là kết quả hợp lệ, không phải lý do
xóa điểm đo.

## 8. Benchmark chính

Main dùng ba kích thước `1024`, `4096`, `9604`, ba thuật toán, một warm-up và
năm lượt đo. Mỗi rank vẫn dùng một thread; block size Cholesky giữ ở 64 để mọi
điểm chỉ thay đổi số rank.

Với profile 48 core:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-96-main-48core.json
```

Kỳ vọng: 90 cấu hình, 90 warm-up, 450 lượt đo, 540 `run_id`, 90 dòng
`summary.csv` và 81 dòng `speedup.csv`.

Với profile 96 core:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-96-main-96core.json
```

Kỳ vọng: 108 cấu hình, 108 warm-up, 540 lượt đo, 648 `run_id`, 108 dòng
`summary.csv` và 99 dòng `speedup.csv`.

Nếu bị ngắt, chạy lại đúng lệnh với `--resume`. Không sửa JSON giữa hai lần
chạy cùng campaign.

## 9. Phép thử SMT tùy chọn

Chỉ dùng khi profile là `physical-48-smt-96`, preflight SMT đạt, main đã hoàn
tất và ngân sách còn đủ:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-96-smt-48core.json
```

Campaign scratch này so `{1,48,96}` rank trên `n=1024` và `4096`, một warm-up
và ba lượt đo. Điểm 96 dùng `--use-hwthread-cpus`, gắn mỗi rank vào một hardware
thread. Báo cáo phải gọi đây là ảnh hưởng của SMT, không tính 96 là số core vật
lý và không trộn đường này vào biểu đồ efficiency theo core.

## 10. Điều kiện dừng sớm

Dừng và giữ bằng chứng hiện có nếu xảy ra một trong các trường hợp:

- topology không thuộc hai profile đã chuẩn bị;
- binding hoặc capacity probe thất bại;
- build/CTest không đạt và không có sửa lỗi nhỏ, rõ ràng;
- validation có trạng thái lỗi, sai số vượt ngưỡng hoặc số vòng thay đổi;
- pilot cho thấy tiến trình không được gắn core đúng hoặc máy bị giới hạn CPU;
- runner liên tục lỗi, checksum dữ liệu không khớp hoặc thiếu RAM;
- số dư chạm 5 credit;
- tổng thời gian đạt 120 phút.

Không dừng chỉ vì speedup thấp: đó có thể là giới hạn thật của giao tiếp MPI.

## 11. Đồng bộ và đầu ra

Trước khi dừng Studio:

1. Kiểm tra số dòng `raw.jsonl`, số cấu hình hợp lệ và `validation_report.json`.
2. Tính SHA-256 cho `raw.jsonl` và archive kết quả.
3. Tải toàn bộ `results/scratch/lightning-mpi-cpu/` và
   `results/verified/lightning-mpi-cpu/` về local.
4. Tải metadata `/tmp/lightning-mpi-cpu-96-YYYYMMDD.json` về.
5. Dừng Studio và xác nhận trạng thái `Stopped`.

Sau phiên chạy, metadata đo thật được đặt trong `benchmarks/environments/`;
kết quả được giữ nguyên theo commit và campaign. Báo cáo cần có bảng thời gian
theo kích thước × rank, speedup, efficiency, tỷ lệ giao tiếp, biểu đồ, phân
tích điểm bão hòa và nguyên nhân giới hạn của từng thuật toán.
