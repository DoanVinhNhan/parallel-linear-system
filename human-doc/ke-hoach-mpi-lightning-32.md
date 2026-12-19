# Kế hoạch chạy MPI CPU trên Lightning AI 32 CPU

## 1. Mục tiêu và phạm vi

Phiên này đo khả năng mở rộng mạnh của MPI thuần CPU trên máy Lightning AI
Data prep 32 CPU. Mỗi rank dùng một CPU thread; không kết hợp OpenMP, CUDA hoặc
nhiều node. Ba bộ giải dùng cùng ma trận đặc SPD, FP64, dung sai và phép kiểm
chứng cuối như các backend đã có.

Tên “32 CPU” trên giao diện chưa cho biết chắc số core vật lý. Preflight phải
chọn đúng một trong hai profile:

- `physical-16-smt-32`: 16 core vật lý, 32 luồng phần cứng;
- `physical-32`: 32 core vật lý, không có SMT.

Scaling chính chỉ dùng tối đa số core vật lý. Nếu máy có 16 core và 32 luồng,
điểm 32 rank được chạy riêng để đo ảnh hưởng SMT, không được gọi là scaling
32 core.

Gói Lightning Free chỉ cung cấp một GPU cho mỗi Studio. Giới hạn “up to 2
concurrent GPUs” là hai Studio một GPU độc lập, không phải một job hai GPU.
Vì vậy phiên này không có multi-GPU hoặc MPI + CUDA.

## 2. Trạng thái trước khi bật máy

- [x] Bốn backend MPI CPU đã được tối ưu và kiểm tra trên Lightning CPU miễn
  phí.
- [x] Debug và native Release đã đạt CTest với 1, 2, 4 và 8 rank.
- [x] Dữ liệu `n=1024`, `4096`, `9604`, checksum và runner đã có.
- [x] Script preflight đo core vật lý, SMT, socket, NUMA, RAM, MPI và binding.
- [x] Validation, pilot, main và phép thử SMT có cấu hình riêng.
- [x] Main yêu cầu worktree sạch, một warm-up và năm lượt đo.
- [x] Máy 16 CPU và 96 CPU không thể chọn; máy Data prep 32 CPU có thể chọn.
- [ ] Người dùng xác nhận số dư và giá ngay trước khi bật Studio.
- [ ] Studio Data prep 32 CPU đã ở trạng thái `Running` và SSH hoạt động.

## 3. Ngân sách và giới hạn thời gian

Giá `2,22 credit/giờ` là giá người dùng đã quan sát trên giao diện, không phải
bản ghi billing. Quy đổi để kiểm soát phiên chạy:

| Thời gian | Chi phí danh nghĩa |
|---:|---:|
| 10 phút | 0,37 credit |
| 30 phút | 1,11 credit |
| 60 phút | 2,22 credit |
| 90 phút | 3,33 credit |
| 120 phút | 4,44 credit |

Mục tiêu là hoàn tất trong 90 phút; trần cứng là 120 phút. Giữ tối thiểu
5 credit dự phòng. Nếu main chạm trần thời gian, runner giữ các bản ghi đã có
để phiên sau chạy tiếp bằng `--resume`.

| Pha | Giới hạn |
|---|---:|
| Preflight và chọn profile | 5 phút |
| Build, CTest, chuẩn bị dữ liệu | 15 phút |
| Validation | 5 phút |
| Pilot | 15 phút |
| Main | 70 phút |
| Kiểm tra, đóng gói kết quả | 10 phút |

Các giới hạn này là mức trần theo pha, không phải thời gian đã đo và không bắt
buộc cộng hết nếu pha trước hoàn tất sớm.

## 4. Preflight và metadata

Làm việc trong một clone sạch của commit đã push. Ghi metadata ra `/tmp` để
main vẫn có worktree sạch; sau phiên chạy tải tệp về và đưa vào
`benchmarks/environments/`.

```bash
python3 benchmarks/runner/capture_mpi_environment.py \
  --output /tmp/lightning-mpi-cpu-32-YYYYMMDD.json \
  --environment-id lightning-data-prep-32cpu-YYYYMMDD \
  --starting-credits REPLACE_WITH_CURRENT_BALANCE \
  --hourly-rate 2.22 \
  --hard-stop-balance 5 \
  --expected-logical-cpus 32
```

Script chỉ trả mã thành công khi:

- `lscpu` xác định đúng 32 CPU logic và một trong hai profile được hỗ trợ;
- `numactl`, `g++`, CMake, Ninja, `mpicxx`, `mpiexec`, `ompi_info` sẵn có;
- worktree sạch;
- thử gắn bốn rank vào core thành công;
- thử khởi tạo số rank bằng số core vật lý thành công.

Với `physical-16-smt-32`, script còn thử khởi tạo 32 rank theo hardware thread.
Lỗi ở phép thử SMT không chặn scaling 16 core, nhưng khi đó không chạy campaign
SMT. Metadata không lưu hostname, tài khoản, token hoặc SSH key.

## 5. Build và kiểm thử

Hai binary dùng để tính speedup phải được build trên chính Studio bằng cùng
compiler và cùng chế độ native Release:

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

Điều kiện đạt: build thành công, CTest đạt 6/6 cho Debug và native Release,
không có cảnh báo compiler mới hoặc lỗi binding.

## 6. Validation

Validation có 15 cấu hình: ba thuật toán, một bản tuần tự và MPI với
`{1,2,4,8}` rank trên `n=1024`. Mỗi cấu hình có một warm-up và một lượt đo.

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-32-validation.json
```

Chỉ đi tiếp khi 15/15 warm-up và 15/15 lượt đo đạt, ba bộ giải trả `success`,
số vòng không đổi theo số rank và phần dư/sai số nghiệm nằm trong ngưỡng.

## 7. Pilot theo topology

Pilot dùng `n=4096`, block size 64 khóa trước khi nhìn kết quả, một warm-up và
ba lượt đo.

Nếu preflight chọn `physical-16-smt-32`:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-32-pilot-16core.json
```

Tệp này có 27 cấu hình: bản tuần tự và MPI với
`{1,2,4,6,8,10,12,16}` rank cho ba thuật toán. Tổng cộng 27 warm-up và 81 lượt
đo.

Nếu preflight chọn `physical-32`:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-32-pilot-32core.json
```

Tệp này có 33 cấu hình: bản tuần tự và MPI với
`{1,2,4,8,12,16,20,24,28,32}` rank. Tổng cộng 33 warm-up và 99 lượt đo.

Pilot dùng để phát hiện binding sai, lỗi NUMA, thiếu bộ nhớ hoặc nhiễu bất
thường. Hiệu năng bão hòa hay giảm ở số rank lớn là kết quả hợp lệ và không bị
loại khỏi main.

## 8. Benchmark chính

Main dùng ba kích thước `1024`, `4096`, `9604`, ba thuật toán, một warm-up và
năm lượt đo. Block size Cholesky giữ ở 64 để mọi điểm chỉ thay đổi số rank.

Với profile 16 core:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-32-main-16core.json
```

Kỳ vọng: 81 cấu hình, 81 warm-up, 405 lượt đo, 486 `run_id`, 81 dòng
`summary.csv` và 72 dòng `speedup.csv`.

Với profile 32 core:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-32-main-32core.json
```

Kỳ vọng: 99 cấu hình, 99 warm-up, 495 lượt đo, 594 `run_id`, 99 dòng
`summary.csv` và 90 dòng `speedup.csv`.

Nếu bị ngắt, chạy lại đúng lệnh với `--resume`. Không sửa JSON giữa hai lần
chạy cùng campaign.

## 9. Phép thử SMT tùy chọn

Chỉ dùng khi profile là `physical-16-smt-32`, preflight SMT đạt, main đã hoàn
tất và ngân sách còn đủ:

```bash
python3 benchmarks/runner/run.py \
  configs/benchmark/mpi-lightning-32-smt-16core.json
```

Campaign scratch so `{1,16,32}` rank trên `n=1024` và `4096`, một warm-up và
ba lượt đo. Điểm 32 dùng hardware thread; không tính 32 là số core vật lý và
không trộn đường này vào biểu đồ efficiency theo core.

## 10. Điều kiện dừng sớm

Dừng và giữ bằng chứng hiện có nếu:

- topology không thuộc hai profile đã chuẩn bị;
- binding hoặc capacity probe thất bại;
- build/CTest không đạt và không có sửa lỗi nhỏ, rõ ràng;
- validation có trạng thái lỗi, sai số vượt ngưỡng hoặc số vòng thay đổi;
- pilot cho thấy máy bị giới hạn CPU hoặc tiến trình không được gắn core đúng;
- runner liên tục lỗi, checksum dữ liệu không khớp hoặc thiếu RAM;
- số dư chạm 5 credit;
- tổng thời gian đạt 120 phút.

Không dừng chỉ vì speedup thấp; đây có thể là giới hạn thật của giao tiếp MPI.

## 11. Đồng bộ và đầu ra

Trước khi dừng Studio:

1. Kiểm tra số dòng `raw.jsonl`, số cấu hình hợp lệ và `validation_report.json`.
2. Tính SHA-256 cho `raw.jsonl` và archive kết quả.
3. Tải toàn bộ kết quả scratch/verified của `lightning-mpi-cpu` về local.
4. Tải metadata `/tmp/lightning-mpi-cpu-32-YYYYMMDD.json` về.
5. Dừng Studio và xác nhận trạng thái `Stopped`.

Báo cáo sau phiên cần có bảng kích thước × rank, speedup, efficiency, tỷ lệ
giao tiếp, biểu đồ, điểm bão hòa và nguyên nhân giới hạn của từng thuật toán.
