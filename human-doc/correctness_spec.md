# TIÊU CHUẨN KIỂM CHỨNG VÀ BỘ KIỂM THỬ DÙNG CHUNG CHO BA BỘ GIẢI

## 1. Mục đích và nguyên tắc

Phân biệt ba lớp kiểm tra:

1. Điều kiện đầu vào: kích thước, dữ liệu hữu hạn, tính đối xứng, SPD và điều kiện hội tụ riêng của Jacobi.
2. Điều kiện dừng nội bộ: quyết định khi nào thuật toán lặp ngừng hoặc báo lỗi.
3. Kiểm chứng nghiệm cuối: tính độc lập từ A,b gốc, dùng chung cho cả ba bộ giải và cả hai backend.

Một chương trình dừng không đồng nghĩa đã giải đúng. Nghiệm CPU cũng không mặc nhiên là nghiệm chính xác. Không so sánh tốc độ của một lượt thành công với lượt không đạt cùng ngưỡng. Mục tiêu là chất lượng nghiệm có thể kiểm chứng và benchmark công bằng.

## 2. Điều kiện đầu vào và tính áp dụng

### 2.1. Kiểm tra chung

- $n$ là số nguyên dương. Kích thước A đúng $n*n, b,x_0, x_{ref}$ đúng $n$ nếu được yêu cầu. Tránh tràn số nguyên khi tính byte.
- Đúng kiểu FP64 little-endian, row-major theo hợp đồng hiện tại. Kiểm tra checksum và số byte theo trách nhiệm của runner/loader. Không tự chuyển kiểu, đổi layout hoặc sửa ma trận.
- $A, b$ và $x_0$ phải hữu hạn. Nếu có $x_{ref}$, cũng phải kiểm tra tính hữu hạn. Giữ $A, b$ gốc bất biến hoặc lưu bản gốc độc lập trước khi Cholesky ghi đè.
- Kiểm tra tính đối xứng trên dữ liệu chuẩn bị trước benchmark. Với fixture tạo chính xác, yêu cầu đối xứng chính xác. Với dữ liệu ngoài, báo sai lệch đối xứng tương đối và dùng ngưỡng do nhóm duyệt. Không tự đối xứng hóa. SPD được xác nhận từ quy trình chuẩn bị dữ liệu hoặc kiểm tra phân tích/tri thức cấu trúc độc lập. Không bắt buộc factorize O($n^3$) trước mỗi lượt CG/Jacobi.

### 2.2. Điều kiện riêng

| Bộ giải | Điều kiện | Nếu không đáp ứng |
|---|---|---|
| Cholesky | $A$ đối xứng xác định dương | Báo không áp dụng nếu có chứng cứ. Pivot không dương hoặc không hữu hạn khi đang giải phải báo lỗi phân tích, không tự sửa |
| CG | $A$ đối xứng xác định dương | Không chạy ca được xác định không SPD trong benchmark chính. Kiểm tra mẫu số $p^T A p$ dương và hữu hạn mỗi vòng |
| Jacobi | $a_{ii} \ne 0$, đồng thời yêu cầu bán kính phổ ma trận lặp nhỏ hơn 1 để bảo đảm hội tụ với mọi $x_0$ | Đường chéo 0: không áp dụng. Không chứng minh hội tụ được không có nghĩa chắc chắn phân kỳ. Dùng bộ dữ liệu có thông tin điều kiện và giới hạn vòng |

Nếu $A$ đối xứng, đường chéo dương và chéo trội nghiêm ngặt theo hàng thì $A$ SPD và Jacobi hội tụ. SPD riêng không đủ cho Jacobi. Ví dụ $A$ có đường chéo 1, ngoài đường chéo $\dfrac{3}{4}, n=3$: các trị riêng là $\dfrac{1}{4}, \dfrac{1}{4}$ và $\dfrac{5}{2}$ nên SPD. Ma trận lặp Jacobi có trị riêng $-\dfrac{3}{2}, \dfrac{3}{4}$ và $\dfrac{3}{4}$. Chọn $b=(\dfrac{5}{2},\dfrac{5}{2},\dfrac{5}{2})^T$, $x_0=0$ thì sai số theo hướng $(1,1,1)^T$ tăng theo $\dfrac{3}{2}$ mỗi vòng. Đây là ca phân kỳ được kiểm soát, không đưa vào speedup Jacobi.

Với dữ liệu được xác định không SPD, phân biệt `not_applicable` do kiểm tra trước và `numerical_error`/`factorization_failed` do tính toán. Một lần mẫu số CG dương không chứng minh SPD. CG cũng không phải phép kiểm SPD tổng quát.

## 3. Các chỉ số kiểm chứng

### 3.1. Phần dư thật (true residual)

Với nghiệm trả về $\hat x$, tính lại:

$$
r=b-A\hat x,\qquad R_2=\|r\|_2.
$$

Nếu $\|b\|_2\ne0$, báo thêm:

$$
R_{2,\mathrm{rel}}=\frac{\|r\|_2}{\|b\|_2}.
$$

Nếu $b=0$, chỉ số tương đối ghi `null`, không gán 0, vô hạn hoặc thay mẫu số bằng 1 mà vẫn gọi là relative residual. Chuẩn tuyệt đối vẫn được báo. Đây là quy ước trong mục 10 kế hoạch nền tảng.

### 3.2. Sai số nghiệm (forward error)

Khi có nghiệm tham chiếu $x^*$ đáng tin cậy:

$$
E_2=\|\hat x-x^*\|_2,\qquad E_{2,\mathrm{rel}}=\frac{E_2}{\|x^*\|_2}.
$$

Nếu $x_{rel}$ không có, ghi cả hai `null`. Nếu $x_{ref}=0$, chỉ báo E2 và ghi E_rel `null`. Nghiệm tham chiếu được kiểm chứng độc lập bằng chính $A,b$ đã lưu. Nghiệm tạo sẵn trước khi làm tròn $b$ có thể chỉ là nghiệm gần đúng của hệ được lưu. Các fixture nhỏ có dữ liệu hữu tỉ biểu diễn được chính xác để tránh vấn đề này.

Phần dư đo mức độ thỏa hệ, sai số nghiệm đo độ gần nghiệm thật. Với $A$ khả nghịch và $b\ne 0$, $x^*$ là nghiệm chính xác, ta có:

$$
\dfrac{\|\hat x-x^*\|_2}{\|x^*\|_2}\leq\kappa_2(A)\frac{\|r\|_2}{\|b\|_2}.
$$

Do đó phần dư nhỏ không bảo đảm forward error nhỏ ở ma trận điều kiện xấu. Không dùng một ngưỡng $E_{rel}$ nghiêm ngặt giống nhau cho mọi benchmark khó. Báo forward error và điều kiện số để phân tích. Nếu có cận điều kiện đáng tin cậy và sai số tham chiếu, có thể bổ sung cận theo bài toán, không coi ước lượng điều kiện là cận chứng minh.

### 3.3. Sai số ngược chuẩn hóa (khuyến nghị bổ sung)

$$
\eta_\infty=\dfrac{\|b-A\hat x\|_\infty}{\|A\|_\infty\|\hat x\|_\infty+\|b\|_\infty}.
$$

Đây là chỉ số sai số ngược theo chuẩn, có ích khi $b$ rất nhỏ. Mẫu số bằng 0 và tử số bằng 0: có thể báo 0 theo quy ước được ghi rõ, còn trường hợp mẫu số không hợp lệ báo null/lỗi. Không thay thế $R_{rel}$ trong benchmark chính. 

### 3.4. Cholesky: kiểm tra nhân tử

$$
F_{\mathrm{rel}}=\dfrac{\|A-LL^T\|_F}{\|A\|_F}.
$$

Kiểm tra $L$ hữu hạn, đường chéo dương, chỉ lấy tam giác dưới thực sự của mảng in-place (phần trên có thể chứa dữ liệu cũ). Tính $F_{\mathrm{rel}}$ trên fixture nhỏ và lượt kiểm thử riêng. Chi phí O($n^3$) nếu tính đầy đủ, không bắt buộc cho từng lượt benchmark lớn. Nếu không tính, ghi null. Cholesky hoàn thành phân tích chưa đồng nghĩa giải đúng hai hệ tam giác.

### 3.5. Độ chênh giữa hai nghiệm liên tiếp

Jacobi có thể theo dõi $\|x^{(k+1)}-x^{(k)}\|_\infty$. Tuy nhiên

$$
x^{(k+1)}-x^{(k)}=D^{-1}(b-Ax^{(k)}).
$$

Độ chênh liên hệ với phần dư của vòng trước và đường chéo, không phải sai số nghiệm. Chỉ dùng làm chỉ số phụ hoặc trigger kiểm tra thật. Không được dùng làm tiêu chuẩn nghiệm cuối duy nhất.

CG có phần dư truy hồi $r_{rec}$. Trong số học dấu phẩy động, $r_{rec}$ có thể khác $b-Ax$. Bắt buộc kiểm chứng phần dư thật khi ứng viên dừng. Không thay $r_{rec}$ bằng $r_{true}$ rồi giữ hướng tìm kiếm cũ tùy tiện. Nếu nghiên cứu residual replacement/restart phải tách biến thể và mô tả quy tắc khởi động lại.

## 4. Tiêu chuẩn dừng và chấp nhận (đề xuất để nhóm khóa)

### 4.1. Ngưỡng chung

Đặt `rtol`, `atol` không âm, hữu hạn, không đồng thời bằng 0. Đề xuất baseline FP64:

| Tham số | Giá trị đề xuất | Lý do |
|---|---:|---|
| rtol | 1e-8 | Mục tiêu chất lượng phần dư chung, có khoảng cách so với unit roundoff FP64 |
| atol | 1e-12 | Bảo vệ ca $b=0$ hoặc rất nhỏ, ngưỡng này có đơn vị của $b$ |
| max_iters | 10000 | Giới hạn an toàn ban đầu, có thể cấu hình theo dataset/ca kiểm thử |
| check_every (q) | 1 | Baseline dễ đối chiếu, khảo sát 5,10 riêng |
| fixture forward tolerance | 1e-7 | Cho fixture thường có điều kiện số vừa phải, dùng $E_{rel}$ khi $x_{ref}\ne 0$ |
| fixture absolute forward tolerance | 1e-10 | Cho fixture $x_{ref}=0$ hoặc ca nhỏ đã biết thang đo |
| fixture factor tolerance | 1e-12 | Cholesky, fixture nhỏ điều kiện số vừa phải |

Đây là lựa chọn thiết kế, không phải giá trị bắt buộc của đề bài hay kết quả tối ưu đã đo. Các ca điều kiện xấu/scale đặc biệt có chính sách riêng được ghi trước khi chạy. Atol phụ thuộc đơn vị và thang dữ liệu: cần xem xét khi đổi scale. Không được tăng ngưỡng riêng cho GPU sau khi đo. Có thể chọn $atol=0$ cho $b\ne 0$ trong benchmark thuần tương đối nếu nhóm muốn, nhưng phải quy định riêng ca $b=0$.

Ngưỡng chấp nhận nghiệm chung:

$$
\tau=\max(\mathrm{atol},\mathrm{rtol}\|b\|_2),\qquad R_2\leq\tau.
$$

Đây là điều kiện kết hợp tuyệt đối/tương đối theo max, không phải tổng hai ngưỡng. Với $b=0, \tau=atol$. Dùng đúng cùng điều kiện cho mọi backend và bộ giải. Trong benchmark, báo $E2/E_{rel}$ nhưng tiêu chí chất lượng chính là phần dư thật. Fixture thông thường thêm yêu cầu forward error và, khi phù hợp, factor error. Không đánh đồng `solver_accepted` với `test_pass`: ca kiểm thử lỗi mong đợi có thể PASS dù bộ giải không trả nghiệm.

### 4.2. Jacobi

- Kiểm tra $x_0$ trước vòng lặp. Nếu đạt $\tau$, trả nghiệm với $iterations=0$.
- Mỗi lần cập nhật hoàn chỉnh $x_{new}$ tính là một vòng. Đổi buffer đúng trước khi kiểm tra nghiệm mới.
- Tính phần dư thật ở các vòng chia hết cho $q$, tại $Kmax$ và bất kỳ trigger lỗi/dừng cần thiết. Nếu đạt $\tau$, trả thành công, còn nếu hết giới hạn không đạt, trả $max\_iterations$.
- Phát hiện NaN/Inf, phép chia không hợp lệ. Không coi tăng phần dư một vòng là bằng chứng phân kỳ. Ca có rho>1 đã được nhận diện trước có thể dùng để kiểm tra chạm giới hạn thay vì benchmark chính.

### 4.3. CG

- Khởi tạo $r=b-Ax0, \rho=r^T r$. Kiểm tra $x_0$ trước khi chia.
- Mỗi vòng vẫn phải thực hiện hai DOT cổ điển để tính $\alpha$ và $\beta$ (có thể bỏ cập nhật $\beta$ cuối). Tăng $q$ không bỏ các DOT cần thiết.
- Dùng chuẩn phần dư truy hồi làm trigger ở vòng kiểm tra. Nếu có khả năng đạt $\tau$, tính lại phần dư thật trước khi trả thành công. Ở $Kmax$ luôn kiểm tra thật, kể cả trigger không đạt.
- Nếu $r_{rec}=0$ hoặc $\rho$ không dương trong khi nghiệm chưa xác nhận: kiểm tra phần dư thật ngay. Nếu không đạt, báo lỗi số học hoặc dùng biến thể restart đã được nhóm duyệt. Không tiếp tục chia cho 0. Nếu trigger báo đạt nhưng phần dư thật chưa đạt và $r_{rec}$ vẫn hợp lệ, có thể tiếp tục recurrence nguyên bản đến giới hạn (không thay vector ngầm). Ghi nhận lần false convergence.
- Khi $p^T A p$ không dương/không hữu hạn, $\alpha/\beta$ không hữu hạn hoặc trạng thái số bất thường, không công bố thành công. Kiểm tra phần dư thật nếu cần để phân biệt đã đạt nghiệm với breakdown theo quy tắc đã thống nhất.

### 4.4. Cholesky

Không có max_iters, $q$ hay tiêu chuẩn dừng lặp, do đó ghi `null` cho trường không áp dụng. Phân tích thành công và giải hai hệ tam giác là điều kiện hoàn thành thuật toán. Kiểm chứng nghiệm cuối dùng cùng tau. Nếu không đạt, trạng thái completed_not_accepted. Không tự ý chạy iterative refinement để cải thiện nghiệm trong baseline.

## 5. Quy trình kiểm chứng độc lập

```text
VALIDATE_SOLUTION(A_original,b_original,x,x_ref,config):
    check dimension, finite inputs and output
    if invalid: return failure with diagnostic
    compute r = b_original - A_original*x
    compute R2 with stable norm
    compute tau = max(atol, rtol*norm2(b_original))
    compute R_rel if norm2(b_original) != 0 else null
    compute E2 and E_rel if x_ref available
    handle zero denominator
    optionally compute eta_inf and factor error (if requested)
    if any required computed quantity is nonfinite: return numerical_error
    accepted = (R2 <= tau)
    return metrics, tau, accepted
```

Validator dùng cùng một đường code độc lập cho CPU và GPU (đề xuất trên host). Không sử dụng lại phần dư truy hồi hoặc ma trận đã bị ghi đè. Tính chuẩn bằng phương pháp scale/sumsq để giảm nguy cơ overflow/underflow. Tính từng tích và tổng hàng bằng độ chính xác đủ cao nếu có thể, không mặc định `long double` luôn rộng hơn double (phụ thuộc compiler/ABI). Fixture hữu tỉ dùng oracle chính xác. Với benchmark lớn có thể dùng phép tích lũy ổn định FP64 hoặc phương án rộng hơn được thống nhất và ghi rõ.

Chi phí validator cuối nằm trong validation_ms, không nằm trong solve_ms. Ngược lại, kiểm tra phần dư để quyết định dừng trong quá trình solver chạy là chi phí thuật toán, phải tính vào solve_ms. Nếu tính phần dư thật cuối để ra quyết định dừng thì chi phí đó thuộc solver. Validator độc lập sau trả nghiệm vẫn tách riêng. Tách logging chi tiết và profiling khỏi benchmark thời gian chính nếu gây nhiễu.

Đề xuất ghi ít nhất: solver, backend, dataset_id, dtype, status, stop_reason, iterations, checks, rtol, atol, tau, residual_abs, residual_rel, error_abs, error_rel, accepted, validation_ms, solve_ms. Thêm backward_error, factor_error, recursive_residual và residual_gap khi áp dụng. Đối chiếu tên cuối với `SolveResult` của nhóm. Không dùng NaN/Inf trong JSON Lines, trường không áp dụng ghi null.

| Trạng thái đề xuất | Ý nghĩa |
|---|---|
| success | Solver hoàn thành, kiểm chứng cuối đạt |
| completed_not_accepted | Hoàn thành nhưng nghiệm không đạt |
| max_iterations | Đã tới giới hạn và chưa đạt phần dư thật |
| invalid_input | Sai dữ liệu/kích thước hoặc cấu hình |
| not_applicable | Đầu vào được xác định ngoài điều kiện bộ giải |
| numerical_error | NaN, Inf, breakdown hoặc lỗi pivot khi tính |
| allocation_error / backend_error / runner_error | Lỗi hạ tầng tương ứng |

Không tạo trạng thái `diverged` chỉ từ một bước tăng residual. Nếu nhóm cần, phải đặc tả ngưỡng, số vòng liên tiếp và giới hạn. Ca TC06 hiện dùng max_iterations. Trạng thái trên là tên đề xuất, chưa khóa enum.

## 6. Bộ fixture dùng chung và kết quả mong đợi

Các ma trận dưới đây viết theo hàng. Với fixture có $x_{ref}, b=A*x_{ref}$. $x_0=0$ trừ khi ghi riêng. Các ca thường kiểm tra cả phần dư, forward error và factor error nhỏ nếu Cholesky, còn ca đặc biệt có quy tắc riêng. Không yêu cầu hai backend có số vòng lặp hoặc bit pattern giống nhau.

| ID | Dữ liệu/đặc điểm | Cholesky | Jacobi | CG |
|---|---|---|---|---|
| TC01 | $A=[4], b=[8], x^*=[2]$ | success | success, 1 vòng với q=1 | success, 1 vòng |
| TC02 | $A=I_3, x^*=[1,-2,3]^T$ | success | success, 1 vòng | success, 1 vòng |
| TC03 | $A=diag(2,4,8), x^*=[1,-2,3]^T$ | success | success, 1 vòng | success |
| TC04 | $A=\begin{bmatrix}4&1\\1&3 \end{bmatrix}$ $x^*=\begin{bmatrix}1\\2 \end{bmatrix}, b= \begin{bmatrix}6\\7 \end{bmatrix}$ | success | success | success, 2 vòng trong số học chính xác |
| TC05 | $A=\begin{bmatrix}4&1&1\\1&4&1\\ 1&1&4\end{bmatrix}$ $x^*=\begin{bmatrix}1\\2\\3 \end{bmatrix}, b= \begin{bmatrix}9\\12\\15 \end{bmatrix}$ | success | success | success |
| TC06 | $A=diag(1), offdiag=0.75, n=3, x^*=1, b=2.5, x0=0, Kmax=8, q=1 $| success | max_iterations khi chạy ca cố ý không chặn phân kỳ | success |
| TC07 | $A=\begin{bmatrix}1&2\\2&1 \end{bmatrix}$, $x^*=\begin{bmatrix}1\\1 \end{bmatrix}, b= \begin{bmatrix}3\\3 \end{bmatrix}$ | not_applicable | không benchmark, $\rho=2$ | not_applicable |
| TC08 | $A=TC04, b=0, x^*=0, x_0=\begin{bmatrix}1\\-1 \end{bmatrix}$ | success | success | success |
| TC09 | $A=TC04, b=\begin{bmatrix}6\\7 \end{bmatrix}, x_0=x^*=\begin{bmatrix}1\\2 \end{bmatrix}$ | success | success, 0 vòng | success, 0 vòng |
| TC10 | $n=33$ hoặc $2B+1, A=2I+ee^T/n, x^*_i$ luân phiên 1,-1, sinh $b$ tương ứng | success | success | success |
| TC11 | $A=diag(1,1e-8), x^*=\begin{bmatrix}1\\1 \end{bmatrix}, b= \begin{bmatrix}1\\10^{-8} \end{bmatrix}$ | kiểm tra residual | kiểm tra residual | kiểm tra residual, báo forward error, không ép ngưỡng chung |
| TC12 | TC04 với $Kmax=1, q=1$ | không áp dụng cấu hình lặp | max_iterations | max_iterations |
| TC13 | A có một phần tử trên đường chéo bằng 0 | not_applicable | not_applicable | not_applicable |
| TC14 | A không đối xứng, tức $A\ne A^T$ | not_applicable | ngoài phạm vi chính | not_applicable |
| TC15 | $n=0$, thiếu byte, vector sai chiều, NaN/Inf (tách từng trường hợp) | invalid_input | invalid_input | invalid_input |
| TC16 | $A=TC04, b=0, x0=0$| success | success, 0 vòng | success, 0 vòng |

TC10 công thức thực có thể cần làm tròn $b$. Khi tạo fixture binary, tính và lưu $b$ nhất quán từ $A$ đã lưu, kiểm tra residual của $x_{ref}$. Để có fixture hoàn toàn hữu tỉ nhị phân và chéo trội, có thể dùng $A=\dfrac{2I+ee^T}{64}$ cho $n=33$. Với $n$ lớn dùng mẫu số là lũy thừa 2 không nhỏ hơn $n$. Ở đây $e$ là vector toàn 1. Công thức này SPD, chéo trội và dùng được cho kiểm tra tile dư với $B=16,32$. Ngoài ra sinh các $n=B-1,B,B+1$ và $2B-1,2B,2B+1$ với $B$ là tile hoặc group size của cấu hình thực sự đang kiểm tra.

TC11 minh họa sai số: nghiệm thử $(1,0)^T$ có phần dư tương đối xấp xỉ 1e-8 nhưng sai số nghiệm tương đối $\dfrac{1}{\sqrt{2}}$. Không ghi nhận rằng mọi solver sẽ trả nghiệm này. Đây chỉ là ca đơn vị dành cho validator.

TC07/TC13/TC14 nên được gắn metadata điều kiện và chặn trước khi benchmark. Có thể chạy unit test riêng bypass kiểm tra trước để thử pivot âm/0 hoặc mẫu số CG không dương (chọn $p=(1,-1)$ với A TC07 cho $p^T A p=-2$). Không mặc định CG luôn phát hiện mọi ma trận không SPD từ phép lặp. Không coi Jacobi trên ma trận không SPD là luôn sai toán học, chỉ ngoài phạm vi chung của đồ án.

### 6.1. Ca đơn vị kiểm tra từng thành phần

| Thành phần | Kiểm tra |
|---|---|
| Loader | Thiếu tệp, dư/thiếu byte, n không hợp lệ, endian/layout theo hợp đồng, không ghi đè dữ liệu gốc |
| Validator | Nghiệm đúng, nghiệm sai, $b=0, x_{ref}=0, x_{ref}$ không có, NaN/Inf, ca TC11 |
| Jacobi | Sau một vòng TC04 với $x0=0: (3/2,7/3)$, số vòng chẵn/lẻ, đổi buffer, $q$ không chia hết Kmax |
| CG | TC04 vòng 1: $\alpha=17/75, x=(34/25,119/75), r=(-77/75,66/75)$, kiểm tra $\rho$ và $\beta$, $r_0=0$, breakdown |
| Cholesky | TC04: $l_{11}=2, l_{21}=1/2, l_{22}=\sqrt{11}/2$, kiểm tra nhân tử, giải tiến/lùi, tile dư, pivot lỗi |
| DOT (A1) | Các fixture D01–D10 của dot_product_pcam.md, kiểm thử reduction ở biên và nhiều cấp |
| GPU | Đối chiếu từng pha nhỏ, truy cập ngoài biên, lỗi barrier, cờ lỗi, rò rỉ bộ nhớ |

CG/Jacobi đối chiếu sau cùng số vòng bằng chế độ fixed-iteration dùng riêng trong test. Không ép thực hiện thêm vòng sau breakdown hoặc đã đạt nghiệm chính xác. Đối chiếu với dung sai số, không dùng == cho vector dấu phẩy động tổng quát.

### 6.2. Chuẩn bị fixture theo hợp đồng dữ liệu

Đề xuất một thư mục mỗi dataset trong data/fixtures/, gồm A.f64le.bin (ma trận đặc row-major, không nén ở bước loader), b.f64le.bin, x0.f64le.bin, $x_{ref}$.f64le.bin nếu có và metadata.json. Tên và việc nén fixture cần người phụ trách loader khóa. Gói SuiteSparse hiện có dùng A.f64le.bin.gz trước materialize, không mặc định fixture phải nén. Metadata: ID, n, dtype, layout, nguồn sinh, điều kiện SPD/Jacobi, cấu hình test, expected status từng bộ giải, checksum và ghi chú. Các ca đầu vào hỏng tạo trong unit test hoặc fixture lỗi riêng. Không trộn vào dữ liệu benchmark hợp lệ.

Tài liệu này là đặc tả, chưa tích hợp loader hoặc tạo bộ binary chính thức. Bảng trên đủ để người phụ trách tạo fixture mà không phải tự đoán nghiệm mong đợi.

## 7. Kế hoạch kiểm thử và benchmark

### 7.1. Trình tự triển khai

1. Kiểm tra loader và validator bằng fixture nhỏ, độc lập với solver.
2. Kiểm tra từng bộ giải CPU một luồng, từng pha và toàn bộ nghiệm.
3. Kiểm tra CUDA trên cùng fixture. Chạy memcheck, initcheck, racecheck, synccheck khi phù hợp. Racecheck chủ yếu phát hiện hazard shared memory, không chứng minh mọi truy cập global đều không race. Ghi log và lệnh kiểm tra. Không coi công cụ sạch lỗi là chứng minh toán học.
4. Kiểm tra trên một bộ SuiteSparse nhỏ và các ca góc của nhóm. Giữ các lượt lỗi.
5. Chạy benchmark chính trên main_shared_scaling khi cả ba đạt chuẩn. Dùng cùng dữ liệu, FP64, ngưỡng và phạm vi thời gian. Jacobi và CG dùng cùng x0, còn Cholesky không dùng x0. Phân tách các ca Jacobi chậm/phân kỳ khỏi speedup chính.

### 7.2. Đánh giá thực nghiệm

Bộ chính hiện gồm Norris/fv1 $n=$1024,4096,9604. Dữ liệu có nguồn thưa nhưng lưu đặc. Không đổi sang CSR. Mỗi cấu hình ít nhất 5 lượt sau warm-up, báo median và min–max/IQR, số lượt thành công và tổng số lượt. Không tạo số liệu giả. Không loại bỏ lượt lỗi khỏi nhật ký. Chỉ so sánh thời gian đạt cùng ngưỡng trên các ca thành công. Báo tỷ lệ thành công, iterations/checks, reduction, bộ nhớ và cấu hình. Thử q và cách quản lý buffer với đối chứng riêng, không đổi nhiều yếu tố cùng lúc. Độ chính xác và thời gian đánh giá đồng thời, không khẳng định phương án nhanh nhất trước khi đo.

### 7.3. Điều kiện nghiệm thu đề xuất

- Toàn bộ ca bắt buộc có expected status đúng, ca success có phần dư thật đạt tau và fixture thường có forward error đạt ngưỡng.
- Không phát hiện lỗi truy cập/đồng bộ qua các công cụ đã chạy và log được lưu.
- CPU/GPU đều sử dụng validator chung và không làm thay đổi A,b gốc.
- Metadata, ngưỡng và cách đo được khóa trước benchmark. JSONL có status đúng, trường không áp dụng null.
- Có kết quả kiểm thử và đo thực tế trước khi đánh dấu hoàn thành bước 9,11.

