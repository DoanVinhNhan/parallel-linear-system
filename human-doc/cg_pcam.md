# THIẾT KẾ SONG SONG PHƯƠNG PHÁP CONJUGATE GRADIENT (CG)

**Đề tài:** Giải hệ phương trình tuyến tính song song trên GPU  
**Trạng thái:** Bản đề xuất thiết kế kỹ thuật — cần nhóm rà soát, chưa cài đặt CUDA và chưa benchmark.

Phạm vi là Conjugate Gradient cổ điển cho hệ $Ax=b$, với ma trận thực,
đặc, đối xứng xác định dương (SPD), lưu trữ tường minh và một vế phải.
Không sử dụng tiền điều kiện (preconditioner) trong phiên bản chính.

Tài liệu tách hai lớp thiết kế, thống nhất với tài liệu Jacobi của nhóm:

1. Mục 3 áp dụng PCAM ở mức thuật toán, độc lập với CPU, GPU, CUDA và
   cách tổ chức bộ nhớ cụ thể.
2. Mục 4 trình bày các phương án triển khai PCAM trên một GPU bằng CUDA.
   Các lựa chọn là đề xuất cần kiểm chứng, không phải cấu hình đã tối ưu.

CG được nghiên cứu rộng rãi cho ma trận thưa [1, 2, 3]. Trong đồ án này,
nhóm chủ động xét ma trận đặc để dùng chung dữ liệu với Jacobi và
Blocked Cholesky. Vì vậy, phép nhân ma trận--vector ở đây là dense
matrix--vector multiplication (GEMV), không phải SpMV. Không sử dụng
CSR, phân hoạch đồ thị cho ma trận thưa, MPI, multi-GPU hay pipelined CG
làm thành phần bắt buộc của thiết kế.

## 1. Cơ sở lý thuyết

### 1.1. Phát biểu bài toán

Cho $A=(a_{ij})\in\mathbb R^{n\times n}$, $b\in\mathbb R^n$. Cần tìm
$x^\star\in\mathbb R^n$ thỏa mãn

$$
Ax^\star=b,
\qquad A=A^T,\qquad v^TAv>0\quad\forall v\ne0.
$$

Điều kiện SPD bảo đảm $A$ khả nghịch, mọi trị riêng của $A$ đều dương,
và nghiệm là duy nhất. CG không yêu cầu chéo trội nghiêm ngặt. Tuy nhiên,
bộ dữ liệu benchmark chung với Jacobi còn phải bảo đảm Jacobi hội tụ.
Nguồn ma trận, kiểu số, nghiệm khởi tạo, chuẩn sai số và ngưỡng dừng là
các quyết định nhóm cần khóa trước khi thực nghiệm.

Xét hàm toàn phương

$$
f(x)=\frac12x^TAx-b^Tx.
$$

Do $A$ đối xứng, $\nabla f(x)=Ax-b$ và $\nabla^2 f(x)=A$.
Vì $A$ SPD, $f$ lồi nghiêm ngặt; điểm cực tiểu duy nhất chính là nghiệm
$x^\star$. Hơn nữa,

$$
f(x)-f(x^\star)=\frac12(x-x^\star)^TA(x-x^\star).
$$

Vì vậy, giải hệ tương đương với cực tiểu hóa hàm toàn phương. Shewchuk
[2, mục 3, Figure 2--3, trang in 3 (PDF trang 9)] minh họa mặt paraboloid
và các đường đồng mức elip của hàm này. Tâm các đường đồng mức là nghiệm
cần tìm. Hình học này giải thích vì sao CG lựa chọn hướng tìm kiếm để
cực tiểu hóa sai số theo chuẩn năng lượng.

Ký hiệu sử dụng thống nhất (chỉ số vòng lặp bắt đầu từ 0):

| Ký hiệu | Ý nghĩa |
|---|---|
| $x^{(k)}$ | Nghiệm xấp xỉ sau $k$ vòng |
| $e^{(k)}=x^{(k)}-x^\star$ | Sai số nghiệm |
| $r^{(k)}$ | Phần dư cập nhật theo công thức truy hồi |
| $\widehat r^{(k)}=b-Ax^{(k)}$ | Phần dư tính lại trực tiếp |
| $p^{(k)}$ | Hướng tìm kiếm tại vòng $k$ |
| $w^{(k)}=Ap^{(k)}$ | Ảnh của hướng tìm kiếm qua $A$ |
| $\rho_k=(r^{(k)})^Tr^{(k)}$ | Bình phương chuẩn Euclid của phần dư truy hồi |
| $d_k=(p^{(k)})^Tw^{(k)}$ | Mẫu số dùng xác định độ dài bước |
| $\alpha_k,\beta_k$ | Độ dài bước và hệ số cập nhật hướng |
| $K_{\max}$ | Giới hạn số vòng cập nhật nghiệm |
| $q$ | Chu kỳ xét tiêu chuẩn dừng, không phải chu kỳ tính $\rho$ |

Trong số học chính xác, $r^{(k)}=\widehat r^{(k)}$. Hai đại lượng được
phân biệt vì sai số làm tròn có thể làm chúng khác nhau khi tính toán.

### 1.2. Công thức lặp CG

**a. Hướng liên hợp.** Với tích vô hướng thông thường $u^Tv$, hai vector
vuông góc nếu $u^Tv=0$. Với ma trận SPD $A$, định nghĩa tích vô hướng
$\langle u,v\rangle_A=u^TAv$. Hai hướng khác không được gọi là liên hợp
đối với $A$ (A-conjugate) nếu

$$
u^TAv=0.
$$

CG xây dựng các hướng liên hợp thay vì luôn di chuyển theo gradient âm
như Steepest Descent. Trong số học chính xác, các hướng không triệt tiêu
thành quả cực tiểu hóa theo những hướng đã xử lý. Các hướng liên hợp
khác 0 độc lập tuyến tính: nhân một tổ hợp tuyến tính bằng 0 với
$p_j^TA$ cho thấy hệ số của $p_j$ phải bằng 0.

**b. Độ dài bước.** Giả sử đã có $x^{(k)},r^{(k)},p^{(k)}$. Đặt

$$
x^{(k+1)}=x^{(k)}+\alpha_kp^{(k)}.
$$

Tối ưu $f$ dọc đường thẳng này tương đương với tìm cực tiểu theo
$\alpha$ của $f(x^{(k)}+\alpha p^{(k)})$. Đạo hàm là

$$
\frac{d}{d\alpha}f(x^{(k)}+\alpha p^{(k)})
=-(p^{(k)})^Tr^{(k)}+\alpha(p^{(k)})^TAp^{(k)}.
$$

Đặt đạo hàm bằng 0, vì $A$ SPD ta có cực tiểu duy nhất khi $p^{(k)}\ne0$:

$$
\alpha_k=\frac{(p^{(k)})^Tr^{(k)}}{(p^{(k)})^TAp^{(k)}}.
$$

Trong CG cổ điển, $p^{(k)}=r^{(k)}+\beta_{k-1}p^{(k-1)}$ với $k>0$,
và $r^{(k)}$ trực giao với các hướng trước. Vì thế
$(p^{(k)})^Tr^{(k)}=\rho_k$ (cũng đúng ở $k=0$ vì $p^{(0)}=r^{(0)}$).
Suy ra $\alpha_k=\rho_k/d_k$.

**c. Cập nhật phần dư.** Từ công thức cập nhật nghiệm:

$$
\begin{aligned}
r^{(k+1)}
&=b-A(x^{(k)}+\alpha_k p^{(k)})\\
&=r^{(k)}-\alpha_k w^{(k)}.
\end{aligned}
$$

Cách truy hồi này tái sử dụng $w^{(k)}$ đã tính, không cần một phép
nhân ma trận--vector thứ hai chỉ để cập nhật phần dư.

**d. Cập nhật hướng liên hợp.** Chọn

$$
p^{(k+1)}=r^{(k+1)}+\beta_k p^{(k)}
$$

sao cho $(p^{(k+1)})^TAp^{(k)}=0$. Khi $d_k>0$,

$$
\beta_k=-\frac{(r^{(k+1)})^TAp^{(k)}}{d_k}.
$$

Từ $Ap^{(k)}=(r^{(k)}-r^{(k+1)})/\alpha_k$ và tính trực giao giữa
$r^{(k+1)}$ và $r^{(k)}$ trong CG, suy ra

$$
\beta_k=\frac{\rho_{k+1}}{\alpha_kd_k}
=\frac{\rho_{k+1}}{\rho_k}.
$$

Các tính chất trực giao và liên hợp được chứng minh bằng quy nạp trong
[1, mục 5, Theorem 5:1] và [2, mục 7--8]. Lập luận trên giải thích công
thức hệ số, không thay thế toàn bộ chứng minh định lý CG.

**e. Tổng hợp công thức.** Khởi tạo

$$
r^{(0)}=b-Ax^{(0)},\qquad p^{(0)}=r^{(0)},\qquad
\rho_0=(r^{(0)})^Tr^{(0)}.
$$

Mỗi vòng chưa kết thúc gồm:

$$
\begin{aligned}
w^{(k)}&=Ap^{(k)},\\
d_k&=(p^{(k)})^Tw^{(k)},\\
\alpha_k&=\rho_k/d_k,\\
x^{(k+1)}&=x^{(k)}+\alpha_k p^{(k)},\\
r^{(k+1)}&=r^{(k)}-\alpha_k w^{(k)},\\
\rho_{k+1}&=(r^{(k+1)})^Tr^{(k+1)},\\
\beta_k&=\rho_{k+1}/\rho_k,\\
p^{(k+1)}&=r^{(k+1)}+\beta_k p^{(k)}.
\end{aligned}
$$

Đây là CG cổ điển [1, công thức (3:1), (5:1); 2, mục 8]. Nếu đã đạt
điều kiện kết thúc sau khi cập nhật nghiệm, không cần tạo hướng mới.
Nếu phần dư bằng 0 tại lúc khởi tạo, cần kết thúc trước mọi phép chia.

### 1.3. Điều kiện hội tụ

Với $A$ SPD, chuẩn năng lượng được định nghĩa bởi

$$
\|v\|_A=\sqrt{v^TAv}.
$$

Trước khi đạt nghiệm chính xác, trong số học chính xác CG thỏa mãn

$$
(r^{(i)})^Tr^{(j)}=0\quad (i\ne j),
\qquad
(p^{(i)})^TAp^{(j)}=0\quad(i\ne j).
$$

Đặt không gian Krylov

$$
\mathcal K_k(A,r^{(0)})=
\mathrm{span}\{r^{(0)},Ar^{(0)},\ldots,A^{k-1}r^{(0)}\},
\qquad \mathcal K_0=\{0\}.
$$

Nghiệm tại vòng $k$ tối ưu theo chuẩn năng lượng trên không gian affine:

$$
x^{(k)}=\arg\min_{x\in x^{(0)}+\mathcal K_k(A,r^{(0)})}
\|x-x^\star\|_A.
$$

Điều kiện trực giao tương đương là $r^{(k)}\perp\mathcal K_k$.
Khi chưa hội tụ, các hướng trước độc lập tuyến tính và sinh không gian
Krylov tương ứng. Do không gian có chiều tối đa $n$, CG tìm được nghiệm
sau không quá $n$ vòng trong số học chính xác [1, mục 3--6; 2, mục 7--9].
Số vòng có thể nhỏ hơn nếu phổ trị riêng hoặc phần dư ban đầu có cấu
trúc đặc biệt. Đây không phải giới hạn bắt buộc trong số học dấu phẩy
động: mất trực giao và liên hợp có thể khiến số vòng vượt $n$.

**Cận hội tụ.** Với $\kappa_2(A)=\lambda_{\max}(A)/\lambda_{\min}(A)>1$,

$$
\|e^{(k)}\|_A\le
2\left(\frac{\sqrt{\kappa_2(A)}-1}{\sqrt{\kappa_2(A)}+1}\right)^k
\|e^{(0)}\|_A.
$$

Cận này là công thức (52) trong [2, mục 9.2, trang in 36 (PDF trang 42)].
Figure 33 ở cùng trang minh họa đa thức Chebyshev bậc 2 dùng để chặn
sai số trên khoảng trị riêng; nó giải thích vai trò của phổ, không phải
đường hội tụ đo được của đồ án. Nếu $\kappa_2(A)=1$ thì $A=\lambda I$,
CG đạt nghiệm sau tối đa một vòng trong số học chính xác.

Ý nghĩa: với cận trên này, để giảm chuẩn năng lượng theo một tỷ lệ cố
định, số vòng đủ trong trường hợp điều kiện lớn có bậc
$O(\sqrt{\kappa_2(A)}\log(1/\varepsilon))$, đồng thời số vòng chính xác
không vượt $n$. Đây là cận lý thuyết, không dự đoán chính xác số vòng
thực tế; sự phân cụm trị riêng và nghiệm khởi tạo cũng có ảnh hưởng.
Không cần tính trị riêng trong mỗi vòng CG.

**Không đồng nhất chuẩn phần dư và chuẩn sai số.** Vì
$\widehat r^{(k)}=-Ae^{(k)}$, ta có

$$
\lambda_{\min}\|e^{(k)}\|_2\le\|\widehat r^{(k)}\|_2
\le\lambda_{\max}\|e^{(k)}\|_2.
$$

Khi $b\ne0$, $\|e^{(k)}\|_2/\|x^\star\|_2$ không vượt
$\kappa_2(A)\|\widehat r^{(k)}\|_2/\|b\|_2$. Hệ điều kiện xấu có thể
cho phần dư nhỏ nhưng sai số nghiệm vẫn đáng kể. CG giảm chuẩn năng
lượng trong số học chính xác, nhưng $\|r^{(k)}\|_2$ không nhất thiết
giảm đơn điệu [1, mục 3 và 6]. Không được kết luận phân kỳ chỉ vì một
vòng có phần dư tăng.

**Tiêu chuẩn dừng đề xuất.** Dùng cùng chuẩn phần dư tương đối với
Jacobi và tiêu chuẩn kiểm chứng chung của Cholesky, cụ thể

$$
\tau=\begin{cases}
\varepsilon_{\rm rel}\|b\|_2,&\|b\|_2>0,\\
\varepsilon_{\rm abs},&\|b\|_2=0.
\end{cases}
$$

Các ngưỡng dương, hữu hạn. Dùng $\sqrt{\rho_k}\le\tau$ làm điều kiện
ứng viên dừng, sau đó kiểm chứng bằng $\|b-Ax^{(k)}\|_2\le\tau$.
Nguồn [2, B2] và [3, Listing 1] dùng chuẩn hóa theo phần dư ban đầu;
chuẩn hóa theo $b$ là đề xuất của đồ án để so sánh nhất quán. Hai cách
trùng nhau khi $x^{(0)}=0$ và $b\ne0$, nhưng không trùng tổng quát.

Chu kỳ $q\ge1$ chỉ quy định các vòng xét điều kiện dừng thông thường.
Luôn kiểm tra ở vòng 0, vòng $K_{\max}$ và khi $\rho_k=0$ để tránh chia
cho 0. $\rho_{k+1}$ vẫn phải được tính ở mọi vòng đã cập nhật nghiệm vì
nó quyết định $\beta_k$ và $\alpha_{k+1}$. Không được bỏ phép tích vô
hướng này khi $q>1$.

Nếu dùng phép so sánh bình phương thay cho căn bậc hai, phải bảo đảm
$\tau^2$ biểu diễn được an toàn. Với dữ liệu quá lớn hoặc quá nhỏ,
phép tính bình phương có thể tràn hoặc hụt số; khi đó cần phép tính
chuẩn có scaling hoặc báo lỗi số học. Không sử dụng ngưỡng mẫu số
cố định tùy ý như $d_k<10^{-12}$ để kết luận mất SPD.

**Sai số làm tròn.** Phần dư truy hồi có thể lệch so với phần dư tính lại.
Tài liệu [2, B2, trang in 50 (PDF trang 56)] minh họa việc định kỳ tính
lại phần dư; [1, mục 8] phân tích mất trực giao do làm tròn. Phiên bản
cơ sở ở đây chỉ tính lại phần dư để xác minh, không thay thế phần dư
truy hồi giữa vòng. Nếu điều kiện ứng viên đạt nhưng kiểm chứng không
đạt, trả trạng thái `residual_mismatch`, không báo hội tụ. Có thể khảo
sát khởi động lại CG với $r=b-Ax$, $p=r$, $\rho=r^Tr$ như một biến thể
riêng; phải áp dụng nhất quán cho các phiên bản được so sánh.

Chuẩn, ngưỡng, $K_{\max}$, $q$ và chính sách xử lý sai lệch phần dư:
`[NHÓM XÁC NHẬN]`. Các giả thuật toán dưới đây dùng chính sách cơ sở trên
để có một thiết kế cụ thể và nhất quán, chưa coi đó là quyết định cuối.

### 1.4. Thuật toán tuần tự và độ phức tạp

Sử dụng chỉ số thành phần từ 0 đến $n-1$ trong giả thuật toán. Hàm
`MATVEC` tính từng hàng bằng vòng lặp cột, `DOT` nhân và cộng tuần tự.
Định nghĩa `VERIFY(x,k,trigger)` như sau:

~~~text
VERIFY(x,k,trigger):
    r_true <- b - MATVEC(A,x)
    if x hoặc r_true hoặc chuẩn của r_true không hữu hạn:
        return x,k,numerical_error
    if norm2(r_true) <= tau:
        return x,k,converged
    if trigger:
        return x,k,residual_mismatch
    return x,k,max_iterations
~~~

`trigger` cho biết phần dư truy hồi đã kích hoạt yêu cầu dừng. Ở vòng
cuối, nếu phần dư truy hồi chưa đạt nhưng phần dư thật đạt thì vẫn công
nhận nghiệm đạt chuẩn. Sai số so với nghiệm tham chiếu được đánh giá
riêng sau khi giải.

~~~text
Input: A,b,n,x0,eps_rel,eps_abs,Kmax,q
Output: x,iterations,status

kiểm tra n, kích thước, tính hữu hạn và tính hợp lệ của tham số
A được cung cấp theo giả thiết SPD
x <- copy(x0)
tau <- ngưỡng đã định nghĩa từ norm2(b)
r <- b - MATVEC(A,x)
p <- copy(r)
rho <- DOT(r,r)
if rho không hữu hạn hoặc rho < 0:
    return x,0,numerical_error
if sqrt(rho) <= tau:
    return VERIFY(x,0,true)
if Kmax == 0:
    return VERIFY(x,0,false)

for k = 0,...,Kmax-1:
    w <- MATVEC(A,p)
    d <- DOT(p,w)
    if d không hữu hạn hoặc d <= 0 hoặc rho <= 0:
        return x,k,numerical_error
    alpha <- rho/d
    if alpha không hữu hạn:
        return x,k,numerical_error

    for i = 0,...,n-1:
        x[i] <- x[i] + alpha*p[i]
        r[i] <- r[i] - alpha*w[i]
    if x hoặc r không hữu hạn:
        return x,k+1,numerical_error

    rho_new <- DOT(r,r)
    if rho_new không hữu hạn hoặc rho_new < 0:
        return x,k+1,numerical_error
    due <- ((k+1) mod q == 0) or (k+1 == Kmax)
    candidate <- (due and sqrt(rho_new) <= tau) or (rho_new == 0)
    if candidate or (k+1 == Kmax):
        return VERIFY(x,k+1,candidate)

    beta <- rho_new/rho
    if beta không hữu hạn:
        return x,k+1,numerical_error
    for i = 0,...,n-1:
        p[i] <- r[i] + beta*p[i]
    if p không hữu hạn:
        return x,k+1,numerical_error
    rho <- rho_new
~~~

Quy ước: khi báo lỗi ở giữa một bước cập nhật, chỉ số trả về phải được
mô tả nhất quán; không dùng nghiệm có NaN/Inf để so sánh sai số. Có thể
kiểm tra SPD từ cách sinh dữ liệu hoặc bằng phép phân tích riêng ở pha
chuẩn bị; không thực hiện phân tích Cholesky lặp lại trong CG benchmark.
Phát hiện $d_k\le0$ chỉ là dấu hiệu lỗi/vi phạm giả thiết, không phải
phép kiểm tra SPD đầy đủ.

| Công việc trong một vòng đầy đủ (còn tạo hướng mới) | Số lượng | Chi phí |
|---|---:|---:|
| $w=Ap$ | 1 GEMV đặc | $2n^2-n$ FLOPs |
| $p^Tw$ và $r_{new}^Tr_{new}$ | 2 tích vô hướng | $4n-2$ FLOPs |
| Cập nhật $x,r,p$ | 3 phép dạng AXPY | $6n$ FLOPs |
| Tính $\alpha,\beta$ | 2 phép chia vô hướng | 2 phép |
| Tổng | | $2n^2+9n$ phép tính |

Quy ước đếm mỗi phép nhân và cộng riêng là một FLOP, kể cả khi thiết bị
có thể thực hiện FMA. Không tính kiểm tra, chỉ số và truy cập bộ nhớ;
vòng cuối có thể bỏ cập nhật hướng và phép tính $\beta$. Công thức là
số phép tính lý tưởng, không phải số lệnh thực tế.

Khởi tạo và kiểm chứng phần dư thật tốn thêm $\Theta(n^2)$ mỗi lần.
Với $K$ vòng và $N_{\rm verify}$ lần kiểm chứng, work tổng quát là
$\Theta((1+K+N_{\rm verify})n^2)$ (không tính sinh/kiểm tra SPD).
Ma trận đặc cần $n^2$ phần tử, các vector $b,x,r,p,w$ cần $5n$ phần tử
trong thiết kế cập nhật tại chỗ; có thể tái dùng $w$ cho phần dư thật
khi kết thúc. Không lưu toàn bộ dãy hướng hoặc toàn bộ cơ sở Krylov.
Bộ nhớ làm việc bổ sung ngoài ma trận là $\Theta(n)$ trước khi chọn
phương án tổng hợp trung gian.

## 2. Phân tích khả năng song song hóa

### 2.1. Phụ thuộc dữ liệu

Trong vòng $k$, dữ liệu đầu vào là $A,x^{(k)},r^{(k)},p^{(k)},\rho_k$.
Phép nhân ma trận--vector có dạng

$$
w_i^{(k)}=\sum_{j=1}^n a_{ij}p_j^{(k)}.
$$

Các hàng đọc cùng hướng $p^{(k)}$ và tạo đầu ra riêng. Các tích thành
phần của một hàng cũng độc lập, nhưng phải được tổng hợp đúng hàng.
Sau khi có $w_i^{(k)}$, có thể hình thành $p_i^{(k)}w_i^{(k)}$ mà không
cần chờ các hàng khác. Chỉ khi tất cả đóng góp đã được tổng hợp thành
$d_k$ mới có thể tính $\alpha_k$.

Khi $\alpha_k$ sẵn sàng, hai cập nhật

$$
x_i^{(k+1)}=x_i^{(k)}+\alpha_kp_i^{(k)},\qquad
r_i^{(k+1)}=r_i^{(k)}-\alpha_kw_i^{(k)}
$$

độc lập với nhau và với các chỉ số khác. Phép tính $\rho_{k+1}$ chỉ
phụ thuộc vào phần dư mới, không cần chờ nghiệm mới nếu chưa kiểm chứng.
Tuy nhiên, trước khi trả nghiệm hoặc kiểm chứng phần dư thật, phải bảo
đảm toàn bộ $x^{(k+1)}$ đã hoàn thành. Hướng mới cũng không được ghi đè
hướng cũ khi còn tác vụ đang đọc nó để cập nhật nghiệm.

~~~mermaid
flowchart TD
    P["p(k)"] --> W["w = A p(k)"]
    P --> D["d = p(k)^T w"]
    W --> D
    D --> AL["alpha = rho(k) / d"]
    RHO["rho(k) đã có"] --> AL
    AL --> X["x(k+1) = x(k) + alpha p(k)"]
    AL --> R["r(k+1) = r(k) - alpha w"]
    X0["x(k)"] --> X
    P --> X
    W --> R
    R0["r(k)"] --> R
    R --> RN["rho(k+1) = r(k+1)^T r(k+1)"]
    RN --> S{"Dừng ứng viên hoặc hết vòng?"}
    X --> S
    S -->|Có| V["Kiểm chứng từ A, b và x mới"]
    S -->|Không| BE["beta = rho(k+1) / rho(k)"]
    RN --> BE
    RHO --> BE
    BE --> PN["p(k+1) = r(k+1) + beta p(k)"]
    R --> PN
    P --> PN
    PN --> N["Vòng tiếp theo"]
    RN --> N
    X --> N
~~~

Sơ đồ biểu diễn phụ thuộc logic trong một vòng, chưa thể hiện các nhánh
lỗi số học. Nút quyết định được đặt sau khi cả nghiệm và phần dư mới
hoàn thành trong lịch thực thi cơ sở. Một lịch tối ưu có thể cho tính
chuẩn chồng lấp với cập nhật nghiệm, nhưng vẫn phải giữ các phụ thuộc
cần thiết khi ghi đè hướng hoặc kết thúc.

Hai điểm tổng hợp vô hướng là:

$$
d_k=\sum_i p_i^{(k)}w_i^{(k)},\qquad
\rho_{k+1}=\sum_i(r_i^{(k+1)})^2.
$$

Chúng có quan hệ phụ thuộc
$d_k\to\alpha_k\to r^{(k+1)}\to\rho_{k+1}$. Vì thế không thể chỉ gộp
hai tổng này thành một tổng hợp đồng thời trong CG cổ điển. Nếu thay
đổi công thức truy hồi để giảm số lần tổng hợp, đó là biến thể thuật
toán khác, cần phân tích độ ổn định và công việc bổ sung riêng.

### 2.2. Các cấp độ song song

| Cấp độ | Khả năng song song | Ràng buộc |
|---|---|---|
| Giữa các vòng $k$ | Không độc lập | Vòng sau cần hướng mới và $\rho_{k+1}$ |
| Giữa các hàng của $Ap$ | Song song trực tiếp | Đọc cùng hướng; ghi đầu ra riêng |
| Bên trong một hàng | Song song các tích | Tổng hợp các tích cùng hàng |
| Tính $p_iw_i$ | Song song theo phần tử | Chỉ thực hiện sau khi $w_i$ sẵn sàng |
| Tổng hợp $d_k$ | Có thể giảm theo cây | Phải nhận đủ đóng góp trước khi tính $\alpha_k$ |
| Cập nhật $x,r$ | Song song theo phần tử và giữa hai vector | Dùng cùng $\alpha_k$ và hướng cũ |
| Tính $\rho_{k+1}$ | Song song bình phương và giảm theo cây | Chỉ đọc phần dư mới |
| Cập nhật $p$ | Song song theo phần tử | Chờ $\beta_k$; bảo vệ phiên bản hướng cũ |
| Kiểm chứng phần dư thật | Song song theo hàng và theo cây | Nghiệm cần được hoàn thành |

Đối với ma trận đặc, một phép GEMV chiếm $\Theta(n^2)$ work, trong khi
các phép tích vô hướng và cập nhật vector chiếm $\Theta(n)$ mỗi phép.
Tuy nhiên, các phép tổng hợp toàn cục nằm trên đường phụ thuộc, nên
không thể bỏ qua chỉ dựa vào số phép toán thấp hơn. Đây là khác biệt
quan trọng so với Jacobi, nơi chuẩn dừng không nhất thiết được tính ở
mọi vòng.

## 3. Thiết kế PCAM độc lập với phần cứng

Mục này chỉ mô tả các tác vụ, dữ liệu cần trao đổi, cách gộp công việc
và nguyên tắc phân công cho đơn vị xử lý trừu tượng. Chưa giả định mô
hình lập trình, cấu trúc bộ nhớ vật lý hay tài nguyên thực thi cụ thể.
Phương pháp luận dựa trên slide học phần [4, mục 5.3--5.6] và Foster [5].

### 3.1. Partitioning — Phân hoạch

Phân rã theo chức năng: khởi tạo phần dư và hướng; tính ảnh của hướng;
tính hệ số bước; cập nhật nghiệm và phần dư; tính hệ số hướng; cập
nhật hướng; kiểm tra và kiểm chứng nghiệm. Các chức năng này tạo thành
đồ thị phụ thuộc đã xác định, không phải các pha hoàn toàn độc lập.

Phân rã theo miền dữ liệu tại vòng $k$ như sau (chỉ số $i,j=1,\ldots,n$).

**a. Phép nhân ma trận--vector.** Tác vụ nguyên thủy

$$
M_{ij}^{(k)}:\quad m_{ij}^{(k)}=a_{ij}p_j^{(k)}.
$$

Tác vụ tổng hợp theo hàng

$$
S_i^{(k)}:\quad w_i^{(k)}=\sum_{j=1}^n m_{ij}^{(k)}.
$$

Có $n^2$ tích và $n$ tổng hàng; mỗi tổng gồm $n-1$ phép cộng nếu
$n\ge1$. Phân hoạch theo phần tử trước, chưa gán một hàng cho một đơn
vị xử lý cố định. Không loại phần tử đường chéo như trong Jacobi.

**b. Tích vô hướng thứ nhất.** Sau khi có $w_i^{(k)}$:

$$
D_i^{(k)}:\quad u_i^{(k)}=p_i^{(k)}w_i^{(k)},
\qquad
D^{(k)}:\quad d_k=\sum_{i=1}^n u_i^{(k)}.
$$

Tác vụ vô hướng

$$
C_\alpha^{(k)}:\quad \alpha_k=\rho_k/d_k.
$$

$\rho_k$ là kết quả được lưu từ trước, không tính lại $r^Tr$ tại đầu mọi
vòng.

**c. Cập nhật nghiệm và phần dư.** Với mỗi chỉ số $i$:

$$
X_i^{(k)}:\quad x_i^{(k+1)}=x_i^{(k)}+\alpha_kp_i^{(k)},
$$

$$
R_i^{(k)}:\quad r_i^{(k+1)}=r_i^{(k)}-\alpha_kw_i^{(k)}.
$$

Mỗi tác vụ gồm một phép nhân và một phép cộng/trừ. Hai tập tác vụ có
thể thực hiện đồng thời sau khi hệ số bước sẵn sàng.

**d. Tích vô hướng thứ hai.** Sau khi có $r_i^{(k+1)}$:

$$
N_i^{(k)}:\quad v_i^{(k)}=(r_i^{(k+1)})^2,
\qquad
N^{(k)}:\quad \rho_{k+1}=\sum_{i=1}^n v_i^{(k)}.
$$

Khi tiếp tục vòng lặp, tác vụ vô hướng và cập nhật hướng là

$$
C_\beta^{(k)}:\quad \beta_k=\rho_{k+1}/\rho_k,
$$

$$
P_i^{(k)}:\quad p_i^{(k+1)}=r_i^{(k+1)}+\beta_kp_i^{(k)}.
$$

Bảng số lượng tác vụ logic (vòng tiếp tục bình thường):

| Tác vụ | Số lượng | Đầu ra |
|---|---:|---|
| $M_{ij}^{(k)}$ | $n^2$ | Một tích thành phần của GEMV |
| $S_i^{(k)}$ | $n$ | $w_i$ |
| $D_i^{(k)}$ | $n$ | $u_i=p_iw_i$ |
| $D^{(k)}$ | 1 | $d_k$ |
| $C_\alpha^{(k)}$ | 1 | $\alpha_k$ |
| $X_i^{(k)}$ | $n$ | $x_i^{(k+1)}$ |
| $R_i^{(k)}$ | $n$ | $r_i^{(k+1)}$ |
| $N_i^{(k)}$ | $n$ | $v_i=r_i^2$ |
| $N^{(k)}$ | 1 | $\rho_{k+1}$ |
| $C_\beta^{(k)}$ | 1 | $\beta_k$ |
| $P_i^{(k)}$ | $n$ | $p_i^{(k+1)}$ |

Một tác vụ tổng hợp trong bảng có thể được tách thành nhiều tác vụ cộng
hai số theo cây. Không hiểu số lượng tác vụ là số phép toán hay số đơn
vị thực thi đồng thời. Khi dừng, bỏ các tác vụ $C_\beta,P_i$.

Ở pha khởi tạo, áp dụng phân hoạch tương tự cho $Ax^{(0)}$, phép trừ theo
thành phần $b_i-(Ax^{(0)})_i$, phép tính $\rho_0$ và sao chép hướng đầu.
Ở pha kiểm chứng, thêm các tác vụ $V_i$ tính $\widehat r_i=b_i-(Ax)_i$,
các tác vụ bình phương và tổng hợp chuẩn phần dư thật. Có thể phân
hoạch việc kiểm tra tính hữu hạn thành các cờ lỗi cục bộ và phép tổng
hợp OR; không đánh đồng cờ lỗi với giá trị chuẩn.

### 3.2. Communication — Giao tiếp

Từ phân hoạch trên, xác định các cạnh truyền dữ liệu logic:

| Dữ liệu | Nguồn | Nơi sử dụng |
|---|---|---|
| $a_{ij}$ | Ma trận cố định | $M_{ij}^{(k)}$ |
| $p_j^{(k)}$ | Hướng hiện tại | Mọi $M_{ij}^{(k)}$ cần cột $j$ |
| $m_{ij}^{(k)}$ | $M_{ij}^{(k)}$ | $S_i^{(k)}$ |
| $w_i^{(k)}$ | $S_i^{(k)}$ | $D_i^{(k)},R_i^{(k)}$ |
| $p_i^{(k)}$ | Hướng hiện tại | $D_i^{(k)},X_i^{(k)},P_i^{(k)}$ |
| $u_i^{(k)}$ | $D_i^{(k)}$ | $D^{(k)}$ |
| $d_k,\rho_k$ | Tổng hợp thứ nhất, vòng trước | $C_\alpha^{(k)}$ |
| $\alpha_k$ | $C_\alpha^{(k)}$ | Tất cả $X_i^{(k)},R_i^{(k)}$ |
| $r_i^{(k+1)}$ | $R_i^{(k)}$ | $N_i^{(k)},P_i^{(k)}$ |
| $v_i^{(k)}$ | $N_i^{(k)}$ | $N^{(k)}$ |
| $\rho_{k+1}$ | $N^{(k)}$ | Kiểm tra dừng, $C_\beta^{(k)}$, vòng tiếp theo |
| $\rho_k$ | Vòng trước | $C_\beta^{(k)}$ |
| $\beta_k$ | $C_\beta^{(k)}$ | Tất cả $P_i^{(k)}$ |
| $x_i^{(k+1)}$ | $X_i^{(k)}$ | Vòng tiếp theo, kiểm chứng, đầu ra |
| $p_i^{(k+1)}$ | $P_i^{(k)}$ | Phép nhân ma trận--vector ở vòng tiếp theo |

**a. Chia sẻ dữ liệu cho phép GEMV.** Với ma trận đặc tổng quát, mỗi hàng
có thể cần toàn bộ $p^{(k)}$. Nếu các hàng được chia thành các miền rời
nhau và mỗi miền chỉ sở hữu một phần hướng, về mặt logic phải cung cấp
các thành phần hướng còn thiếu cho miền đó. Nếu hướng đã truy cập được
chung thì không nhất thiết thực hiện sao chép riêng. PCAM chỉ mô tả
nhu cầu truy cập, chưa quy định cơ chế truyền vật lý.

Nếu phân hoạch theo cả hàng và cột, mỗi miền con tạo tổng từng phần
của một số hàng. Các tổng ứng với cùng hàng phải được cộng lại trước
khi sử dụng $w_i$.

**b. Tổng hợp cục bộ và toàn cục.** Phép tổng hàng tạo một thành phần
vector; hai phép tổng hợp $d_k$ và $\rho_{k+1}$ tạo hệ số vô hướng từ toàn
bộ các thành phần. Đây là các phép rút gọn khác nhau về phạm vi. Sau
khi tổng hợp thứ nhất hoàn thành, cung cấp $\alpha_k$ cho các tác vụ
cập nhật nghiệm/phần dư. Sau tổng hợp thứ hai, nếu tiếp tục, cung cấp
$\beta_k$ cho các tác vụ cập nhật hướng. Có thể biểu diễn giao tiếp bằng
các mô hình broadcast và reduction ở mức logic.

~~~mermaid
flowchart LR
    P["Hướng hiện tại"] --> G1["Nhóm hàng 1"]
    P --> G2["Nhóm hàng 2"]
    P --> G3["Nhóm hàng cuối"]
    G1 --> S1["Tổng từng nhóm"]
    G2 --> S2["Tổng từng nhóm"]
    G3 --> S3["Tổng từng nhóm"]
    S1 --> D["Tổng d"]
    S2 --> D
    S3 --> D
    D --> A["Hệ số alpha"]
    A --> U["Các nhóm cập nhật x và r"]
    U --> R["Tổng rho mới"]
    R --> B["Hệ số beta nếu tiếp tục"]
    B --> N["Hướng mới"]
~~~

**c. Các ràng buộc về thứ tự và phiên bản dữ liệu.**

1. Mọi phép tính $w^{(k)}$ phải đọc đúng $p^{(k)}$. Không ghi đè phần tử
   hướng còn được dùng bởi bất kỳ hàng nào.
2. Chỉ tính $\alpha_k$ khi $d_k$ đã chứa đầy đủ các đóng góp và hợp lệ.
3. Chỉ sử dụng $r_i^{(k+1)}$ sau khi tác vụ $R_i^{(k)}$ hoàn thành;
   tổng hợp $\rho_{k+1}$ phải bao gồm toàn bộ phần dư mới.
4. Không ghi đè $\rho_k$ trước khi tính xong $\beta_k$.
5. Tác vụ ghi hướng mới phải chờ các tác vụ còn đọc hướng cũ hoàn thành,
   đặc biệt là cập nhật nghiệm. Nếu cùng chỉ số và không có phụ thuộc
   chéo, có thể bảo đảm điều kiện ở mức phần tử; lịch cơ sở dùng ranh
   giới hoàn thành cả pha để đơn giản và đúng.
6. Trước vòng sau, phải có đầy đủ $p^{(k+1)},r^{(k+1)},x^{(k+1)}$ và
   $\rho_{k+1}$ theo lịch cơ sở. Kiểm chứng nghiệm chỉ đọc phiên bản
   $x$ đã hoàn thành. Nếu dừng thì không tạo hướng mới.

Các ràng buộc trên giải quyết RAW (đọc sau khi ghi), WAR (ghi sau khi
đọc) và việc nhiều tác vụ có thể ghi vào một tổng chung. Tổ chức tổng
hợp theo cây với mỗi nút có đầu ra riêng sẽ tránh nhiều tác vụ cùng
cập nhật một tổng chưa được phối hợp. Không cần hai thế hệ đầy đủ của
mọi vector như Jacobi: $x,r,p$ có thể cập nhật tại chỗ sau khi các dữ
liệu cũ cần thiết đã được tiêu thụ.

**d. Giao tiếp khi kiểm tra dừng.** Chuẩn phần dư truy hồi đã có từ
$\rho_{k+1}$, do đó không cần tổng hợp chuẩn lần nữa ở mọi vòng chỉ để
kiểm tra tiêu chuẩn Euclid. Chu kỳ $q$ chỉ thay đổi số lần xét ngưỡng
và điều khiển; không loại bỏ hai phép tổng hợp bắt buộc. Nếu chọn chuẩn
khác (chẳng hạn chuẩn vô cùng), cần tính chỉ số bổ sung tương ứng.
Việc kiểm chứng phần dư thật cần một phép nhân ma trận--vector và một
phép tính chuẩn khác. Đây là chi phí bổ sung, phải được ghi nhận.

### 3.3. Agglomeration — Gộp

**a. Gộp phép nhân và tổng theo hàng.** Không lưu riêng toàn bộ $n^2$
giá trị $m_{ij}$. Gộp công việc của hàng $i$ thành nhóm

$$
T_i^{(k)}=\{M_{ij}^{(k)}\mid 1\le j\le n\}\cup\{S_i^{(k)}\}.
$$

Mỗi nhóm tạo $w_i^{(k)}$. Có thể để một đơn vị thực hiện toàn bộ nhóm,
hoặc chia nhỏ các cột cho nhiều đơn vị và hợp nhất tổng từng phần.
Việc gộp không bắt buộc mọi phép tính của hàng phải tuần tự.

Nếu cần, chia tập cột thành các tập $J_t$ rời nhau, tính

$$
w_{i,t}^{(k)}=\sum_{j\in J_t}a_{ij}p_j^{(k)},\qquad
w_i^{(k)}=\sum_t w_{i,t}^{(k)}.
$$

Chỉ lưu các tổng từng phần cần thiết, không tạo mảng chứa tất cả tích.
Một phương án tiếp theo là gom $h$ hàng liên tiếp thành nhóm
$G_g^{(k)}=\{T_i^{(k)}\mid gh\le i<\min((g+1)h,n)\}$ (chỉ số từ 0).
Các hàng cùng đọc hướng hiện tại, tạo cơ hội dùng lại dữ liệu. Khi $h$
tăng, số nhóm giảm; có thể giảm chi phí tổ chức nhưng cũng giảm số
nhóm độc lập sẵn sàng. Giá trị $h$ chưa được xác định ở mức thuật toán.

**b. Gộp GEMV với đóng góp của tích vô hướng thứ nhất.** Tác vụ $D_i$
chỉ cần $w_i$ vừa tính và $p_i$ hiện tại. Có thể gộp vào nhóm hàng:

$$
T_i^{'(k)}=T_i^{(k)}\cup\{D_i^{(k)}\}.
$$

Kết quả là cặp $(w_i,u_i)$. Có thể gộp tiếp các $u_i$ thuộc một miền
thành tổng cục bộ rồi giảm các tổng đó để tạo $d_k$. Vẫn phải lưu hoặc
bảo toàn $w_i$ vì còn dùng khi cập nhật phần dư. Việc gộp tiết kiệm
truy cập/tác vụ trung gian nhưng không làm $d_k$ sẵn sàng trước khi
mọi đóng góp cần thiết hoàn thành.

**c. Gộp hai cập nhật vector theo chỉ số.** Vì cùng dùng $\alpha_k$,
nhóm tác vụ

$$
U_i^{(k)}=\{X_i^{(k)},R_i^{(k)}\}
$$

đọc dữ liệu cần thiết và tạo hai giá trị mới. Không có phụ thuộc từ
$x_i^{(k+1)}$ sang $r_i^{(k+1)}$. Có thể gộp thêm $N_i$ vào $U_i$ để
bình phương phần dư ngay khi tính xong, rồi tính tổng cục bộ. Nếu không
gộp, hai cập nhật vector vẫn có thể thực hiện song song. Gộp không làm
thay đổi công thức và có thể làm giảm số lần truy cập phần dư mới.

**d. Gộp các tác vụ tổng hợp.** Chia chỉ số thành $g$ miền rời nhau
$I_0,\ldots,I_{g-1}$; mỗi miền tính

$$
d_{k,t}=\sum_{i\in I_t}p_i^{(k)}w_i^{(k)},\qquad
\rho_{k+1,t}=\sum_{i\in I_t}(r_i^{(k+1)})^2.
$$

Hai loại tổng cục bộ được hình thành ở hai thời điểm khác nhau, rồi
được tổng hợp riêng thành $d_k$ và $\rho_{k+1}$. Với một cây cân bằng
trên $g$ tổng cục bộ, có tối đa $\lceil\log_2g\rceil$ tầng cộng
(nếu bổ sung các lá bằng 0 khi cần).

Ví dụ tám giá trị $z_0,\ldots,z_7$ (một trong hai phép rút gọn):

~~~mermaid
flowchart TD
    Z0[z0] --> A0["z0 + z1"]
    Z1[z1] --> A0
    Z2[z2] --> A1["z2 + z3"]
    Z3[z3] --> A1
    Z4[z4] --> A2["z4 + z5"]
    Z5[z5] --> A2
    Z6[z6] --> A3["z6 + z7"]
    Z7[z7] --> A3
    A0 --> B0["Tổng 0..3"]
    A1 --> B0
    A2 --> B1["Tổng 4..7"]
    A3 --> B1
    B0 --> C["Tổng cuối"]
    B1 --> C
~~~

Cây có 7 phép cộng và 3 tầng phụ thuộc, thay cho chuỗi 7 phép cộng.
Tổng số phép cộng không giảm do song song hóa; đường tới hạn giảm.
Phép cộng dấu phẩy động không kết hợp tuyệt đối, nên thay thứ tự tổng
hợp có thể làm khác kết quả ở các chữ số cuối.

**e. Tái sử dụng dữ liệu qua các vòng.** Giữ $\rho_{k+1}$ làm $\rho_k$
của vòng sau, không lặp lại phép tính $r^Tr$ ở đầu vòng. Cập nhật tại
chỗ các vector khi đã bảo đảm phụ thuộc; $w$ chỉ cần tồn tại từ pha
GEMV đến hết pha cập nhật phần dư (và các tác vụ còn đọc nó). Giữ $A,b$
nguyên vẹn cho việc kiểm chứng. Không cần xây dựng hoặc lưu ma trận
$A^{-1}$, các lũy thừa của $A$ hay toàn bộ cơ sở Krylov.

### 3.4. Mapping — Ánh xạ

Ánh xạ ở đây phân công các nhóm công việc cho các đơn vị xử lý trừu
tượng. Gọi $P$ là số đơn vị xử lý sẵn có trong mô hình lý tưởng, không
đồng nhất với số tác vụ. Các lựa chọn sau bảo toàn cùng công thức CG.

**a. Phân công phép GEMV.**

1. Một đơn vị xử lý một hàng, hoặc một tập hàng: mỗi hàng được tổng
   hợp cục bộ. Mức song song chủ yếu đến từ số hàng.
2. Một nhóm gồm $g$ đơn vị xử lý một hàng: chia các cột thành các tập
   gần bằng nhau và tổng hợp các kết quả từng phần. Mức song song bên
   trong hàng tăng, nhưng cần giao tiếp để tạo $w_i$.
3. Một nhóm xử lý nhiều hàng hoặc một miền hàng--cột: tái sử dụng các
   thành phần hướng giữa các hàng, cần quy định rõ nơi tổng hợp và
   người sở hữu duy nhất của mỗi đầu ra.

Trong trường hợp thứ nhất với $P\le n$, một ánh xạ tĩnh cân bằng là

$$
I_t=\{i\mid\lfloor tn/P\rfloor\le i<\lfloor(t+1)n/P\rfloor\},
\quad t=0,\ldots,P-1.
$$

Các tập rời nhau, phủ đúng $0,\ldots,n-1$ và kích thước chênh không quá
một hàng. Khối lượng tính của GEMV ở mỗi đơn vị là
$\Theta(n|I_t|)$. Với ma trận đặc, mọi hàng có cùng độ dài, nên đây là
cách phân công tự nhiên. Nếu $P>n$, phân hoạch theo cột bên trong hàng
là một cách khai thác thêm đơn vị xử lý; không bắt buộc phải sử dụng
hết mọi đơn vị nếu chi phí giao tiếp vượt lợi ích.

**b. Ánh xạ vector và tổng hợp.** Có thể gán $X_i,R_i,P_i$ cho cùng
đơn vị/nhóm sở hữu chỉ số $i$ trong GEMV. Khi đó các đóng góp $u_i,v_i$
cũng được tổng hợp cục bộ theo miền sở hữu. Phép tổng hợp toàn cục có
thể ánh xạ theo cây, sau đó phân phối hệ số chung đến mọi nhóm cần dùng.
Cần lựa chọn nơi tính hệ số để mọi tác vụ nhận cùng một giá trị.

**c. Cân bằng tải và chính sách phân công.** Phân công tĩnh theo các
miền chỉ số gần bằng nhau phù hợp với GEMV đặc và các phép toán vector
đồng đều. Phân công động chỉ là lựa chọn khi khối lượng khác nhau hoặc
mô hình đích có tài nguyên không đồng nhất; nó phát sinh chi phí điều
phối. Không được suy từ phân bố công việc đều sang kết luận hiệu năng
hoàn hảo, vì pha vô hướng và các ranh giới phụ thuộc vẫn giới hạn mức
song song.

Các phương án phải bảo đảm mỗi thành phần đầu ra có một tác vụ sở hữu,
các tổng từng phần được kết hợp đúng phạm vi, không đọc dữ liệu của
vòng sai và không có hai tác vụ ghi xung đột. Kích thước nhóm, số đơn vị
mỗi hàng và cách lập lịch thực tế được quyết định khi triển khai.

### 3.5. Bảng tổng hợp PCAM

| Giai đoạn | Quyết định độc lập với phần cứng | Phần cần quyết định khi triển khai |
|---|---|---|
| P — Partitioning | Phân hoạch GEMV thành tích và tổng theo hàng; phân hoạch hai tích vô hướng, cập nhật $x,r,p$, tác vụ hệ số và kiểm chứng | Độ hạt thực thi, số tác vụ chạy thực tế |
| C — Communication | Cùng đọc hướng; tổng hợp theo hàng; hai tổng hợp toàn cục nối tiếp; phân phối hệ số; bảo toàn phiên bản và thứ tự phụ thuộc | Cơ chế truy cập, trao đổi và đồng bộ dữ liệu |
| A — Agglomeration | Gộp tích theo hàng, gom nhiều hàng; gộp GEMV với đóng góp $p_iw_i$ và cập nhật phần dư với bình phương; tổng hợp phân cấp | Kích thước nhóm, mức tái sử dụng, mức gộp phù hợp |
| M — Mapping | Một đơn vị/hàng, một nhóm/hàng hoặc nhóm/nhiều hàng; phân công tĩnh theo chỉ số và tổng hợp theo cây | Loại đơn vị, số đơn vị/nhóm, cách lập lịch |

### 3.6. Giả thuật toán song song độc lập với phần cứng

Ký hiệu `PARALLEL FOR` chỉ những công việc độc lập về dữ liệu; `WAIT`
chỉ yêu cầu hoàn thành các tác vụ cung cấp đầu vào; `REDUCE_SUM`
biểu thị phép tổng hợp các giá trị, không giả định phương tiện thực thi.
Có thể gộp các phép tính như mục 3.3 thay vì tạo mảng tích riêng.

~~~text
Input: A,b,n,x0,eps_rel,eps_abs,Kmax,q
Output: x,iterations,status

kiểm tra dữ liệu và tham số; xác định tau theo mục 1.3
x <- copy(x0)
PARALLEL FOR i:
    r[i] <- b[i] - REDUCE_SUM_j(A[i,j]*x[j])
    p[i] <- r[i]
WAIT r,p hoàn thành
rho <- REDUCE_SUM_i(r[i]^2)
kiểm tra lỗi số học
if sqrt(rho) <= tau: return VERIFY(x,0,true)
if Kmax == 0: return VERIFY(x,0,false)

for k = 0,...,Kmax-1:
    PARALLEL FOR i:
        w[i] <- REDUCE_SUM_j(A[i,j]*p[j])
        u_i <- p[i]*w[i]
    d <- REDUCE_SUM_i(u_i)
    WAIT d và các w[i] hoàn thành
    kiểm tra d, rho theo mục 1.4
    alpha <- rho/d; kiểm tra alpha

    PARALLEL FOR i:
        x[i] <- x[i] + alpha*p[i]
        r[i] <- r[i] - alpha*w[i]
        v_i <- r[i]^2
    rho_new <- REDUCE_SUM_i(v_i)
    WAIT x,r,rho_new hoàn thành
    kiểm tra lỗi số học

    due <- ((k+1) mod q == 0) or (k+1 == Kmax)
    candidate <- (due and sqrt(rho_new) <= tau) or (rho_new == 0)
    if candidate or k+1 == Kmax:
        return VERIFY(x,k+1,candidate)

    beta <- rho_new/rho
    kiểm tra beta
    PARALLEL FOR i:
        p[i] <- r[i] + beta*p[i]
    WAIT p hoàn thành
    kiểm tra lỗi số học
    rho <- rho_new
~~~

`VERIFY` tương đương mục 1.4 nhưng tính các thành phần phần dư thật song
song và tổng hợp chuẩn. Mọi kiểm tra lỗi và trạng thái trả về tuân theo
mục 1.4. Giả thuật toán giữ lịch theo pha an toàn; có thể bỏ một số chờ
không cần thiết nếu chứng minh được các phụ thuộc cục bộ tương ứng.

### 3.7. Tổng công việc và đường tới hạn

Xét một vòng CG đầy đủ trên ma trận đặc, chưa tính kiểm chứng. Mô hình
work--span giả thiết mỗi phép toán vô hướng có chi phí hằng, có đủ
đơn vị xử lý cho các tác vụ độc lập và không tính chi phí truy cập dữ
liệu. Work $W$ là tổng công việc; span $S=T_\infty$ là độ dài đường phụ
thuộc dài nhất của đồ thị tác vụ trong mô hình đã chọn.

| Pha | Work | Span nếu tổng hợp theo cây lý tưởng |
|---|---:|---:|
| GEMV, $n$ hàng mỗi hàng $n$ tích | $\Theta(n^2)$ | $\Theta(1+\log n)$ |
| $p^Tw$ | $\Theta(n)$ | $\Theta(1+\log n)$ |
| Tính $\alpha$ | $\Theta(1)$ | $\Theta(1)$ |
| Cập nhật $x,r$ | $\Theta(n)$ | $\Theta(1)$ |
| $r_{new}^Tr_{new}$ | $\Theta(n)$ | $\Theta(1+\log n)$ |
| Tính $\beta$ và cập nhật $p$ | $\Theta(n)$ | $\Theta(1)$ |

Do các pha trên nằm nối tiếp trên đường phụ thuộc, tổng work là
$\Theta(n^2)$ và span lý tưởng là $\Theta(1+\log n)$, không phải
$\Theta(1)$. Với $n\ge2$ có thể viết $\Theta(\log n)$.

Nếu gộp mỗi hàng cho một đơn vị cộng tuần tự, span GEMV là $\Theta(n)$,
và span mỗi vòng là $\Theta(n)$ khi các tổng vô hướng thực hiện theo
cây. Mức song song lý thuyết $W/S$ tương ứng là $\Theta(n)$, thay vì
$\Theta(n^2/\log n)$ của phân hoạch hoàn toàn chi tiết. Nếu mỗi hàng có
$g$ đơn vị chia cột, với $1\le g\le n$, span lý tưởng của hàng là

$$
\Theta(\lceil n/g\rceil+1+\log g).
$$

Cần cộng thêm span của hai phép tổng hợp toàn cục và các pha vô hướng.
Với $P$ đơn vị xử lý đồng nhất, cận dưới work--span là

$$
T_P\ge \max(W/P,S).
$$

Trong mô hình lập lịch tham lam lý tưởng, $T_P=O(W/P+S)$; đây không phải
công thức dự báo thời gian của một kiến trúc cụ thể. Với một hàng cho
một đơn vị và phân công cân bằng, riêng GEMV cần
$\Theta(n\lceil n/P\rceil)$ thời gian lý tưởng. Không suy ra tốc độ đo
được chỉ từ các biểu thức này.

Với $K$ vòng nối tiếp, work cập nhật là $\Theta(Kn^2)$, span tương ứng
$\Theta(Kn)$ hoặc $\Theta(K(1+\log n))$ theo hai mô hình nêu trên. Khởi
tạo và mỗi lần kiểm chứng phần dư thật thêm một GEMV, một phép trừ
vector và một phép tổng hợp chuẩn. Chi phí giao tiếp thực tế và số lần
đồng bộ vật lý không được bao hàm trong các cận này.

## 4. Các phương án triển khai trên GPU bằng CUDA

Mục này mới lựa chọn mô hình CUDA trên một GPU. Các phương án là hiện
thực khác nhau của cùng CG cổ điển; không thay công thức toán học.
Nguồn [3, mục 3.1] được dùng cho cách điều phối tích vô hướng và hệ số;
các phương án GEMV đặc được suy ra từ thiết kế ở mục 3, tham khảo [6,7].

### 4.1. Nguyên tắc chung

- Giữ $A,b,x,r,p,w$ trong bộ nhớ thiết bị trong quá trình giải. Không
  chuyển toàn bộ vector về host ở mỗi vòng. Giữ bản đầu vào để đối chiếu.
- Sử dụng cùng kiểu số và cách tính chuẩn giữa các phiên bản. FP64 là
  ứng viên ban đầu; kiểu số chính thức `[NHÓM XÁC NHẬN]`.
- Phân biệt đồng bộ trong block (`__syncthreads()`) với hoàn thành toàn
  grid. Các kernel phụ thuộc trên cùng stream được thực thi theo thứ
  tự, không cần `cudaDeviceSynchronize()` giữa mọi kernel chỉ để bảo
  đảm phụ thuộc. Nếu host đọc kết quả phải chờ dữ liệu sẵn sàng [6].
- Các tích vô hướng có thể thực hiện bằng reduction nhiều tầng. Không
  cho mỗi thread cộng trực tiếp vào một biến tổng dùng chung không có
  cơ chế phối hợp. Không dùng barrier của block thay cho barrier grid.
- Luôn kiểm tra lỗi API, lỗi khởi chạy và lỗi thực thi bất đồng bộ tại
  các điểm chờ phù hợp. Kiểm tra số hữu hạn và trạng thái mẫu số trước
  phép chia. Nếu triển khai cờ lỗi, không để các thread trong cùng
  block đi qua các barrier khác nhau.
- Với CUDA tự viết, kiểm tra giới hạn block, grid, bộ nhớ thiết bị,
  kích thước phép cấp phát và tràn chỉ số. Dùng kiểu chỉ số phù hợp
  (ví dụ size_t) cho tích $n^2$ và địa chỉ ma trận.

Các mục 4.2--4.5 là phương án riêng của GEMV $w=Ap$; các phép DOT và
vector được dùng chung ở mục 4.7. Không nhất thiết cài đặt cả bốn.

### 4.2. Phương án A — một thread cho một hàng

Với $H$ thread/block, số block là $G=\lceil n/H\rceil$. Mỗi thread
xử lý một hàng và cộng dồn toàn bộ $n$ tích trong thanh ghi.

~~~cpp
// Giả mã thân kernel, A(i,j) truy cập đúng layout đã chọn.
size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
if (i >= n) return;
Real s = 0;
for (size_t j = 0; j < n; ++j)
    s += A(i,j)*p[j];
w[i] = s;
~~~

**Ưu điểm:** ít phối hợp nội hàng, dễ so sánh với bản tuần tự. Mỗi
thread ghi một thành phần $w_i$ riêng. Dễ dùng lại phần GEMV của Jacobi,
nhưng ở CG phải tính cả phần tử đường chéo.

**Hạn chế:** chỉ có $n$ thread hữu ích và mỗi thread thực hiện
$\Theta(n)$ phép tính tuần tự. Với row-major, các thread liên tiếp
cùng đọc một cột sẽ truy cập cách nhau một hàng; column-major có thể
phù hợp hơn. Cần benchmark thay vì kết luận từ số thread đã launch.

Đây là ứng viên baseline tự cài đặt, không cần thuật toán phức tạp.

### 4.3. Phương án B — một warp cho một hàng

Dùng $w_s=32$ lane/warp. Mỗi lane $t$ tính tổng từng phần

$$
s_{i,t}=\sum_{\substack{j=t+\ell w_s\\
\ell\geq 0,\;j\lt n}}a_{ij}p_j.
$$

Sau đó reduction trong warp để có $w_i$. Với $H$ thread/block là bội
của 32, mỗi block có $H/32$ hàng logic và số block là

$$
G=\left\lceil\frac{n}{H/32}\right\rceil.
$$

~~~text
row  <- blockIdx.x * (H/32) + threadIdx.x/32
lane <- threadIdx.x mod 32
nếu row >= n: cả warp không có công việc, return
partial <- 0
for j = lane, lane+32, ... < n:
    partial <- partial + A[row,j]*p[j]
sum <- warp_reduce_sum(partial)  // các lane hợp lệ đều tham gia
if lane == 0: w[row] <- sum
~~~

Có thể triển khai `warp_reduce_sum` bằng shuffle đồng bộ với mặt nạ
đúng; cấu hình trên chỉ dùng các warp đầy đủ, nên lane không có cột
hợp lệ đưa giá trị 0 vào tổng hợp, không thoát riêng lẻ trước shuffle.
Không thêm `__syncthreads()` vào nhánh chỉ một số warp đi qua.

**Ưu điểm:** khai thác song song trong hàng; khi lưu row-major, các
lane đọc các phần tử liên tiếp cùng hàng. Giảm độ dài cộng tuần tự của
mỗi lane xuống khoảng $\lceil n/32\rceil$.

**Hạn chế:** có overhead shuffle; với hàng ngắn nhiều lane nhàn rỗi;
chi phí và mức sử dụng phần cứng phụ thuộc $n$, số warp/block, thanh
ghi và layout. Đây là ứng viên tối ưu chính nên khảo sát sau A.

### 4.4. Phương án C — một block cho một hàng

Một block $H$ thread phối hợp tính một hàng, với $G=n$ block. Thread
$t$ cộng các cột $t,t+H,\ldots$ rồi thực hiện block reduction.

~~~text
row <- blockIdx.x
t <- threadIdx.x
partial <- 0
for j = t, t+H, ... < n:
    partial <- partial + A[row,j]*p[j]
sum <- block_reduce_sum(partial)
if t == 0: w[row] <- sum
~~~

Có thể dùng shared memory với cây nhị phân khi $H$ là lũy thừa của 2,
hoặc reduction phân cấp warp--block. Mọi thread phải tham gia các
barrier cần thiết; các thread không có phần tử hợp lệ đóng góp 0.

**Ưu điểm:** tăng song song trong hàng hơn phương án B, có thể hữu ích
khi số hàng chưa đủ và chiều dài hàng lớn. Row-major thuận lợi cho
truy cập các cột liên tiếp.

**Hạn chế:** cần thêm đồng bộ và tài nguyên nội block; số block là
$n$; với hàng ngắn có thể dư nhiều thread. Chỉ triển khai nếu đo thử A/B
cho thấy cần thiết.

### 4.5. Phương án D — một block cho nhiều hàng

Một block chứa nhiều nhóm xử lý hàng. Các nhóm dùng lại đoạn $p$ trong
shared memory theo từng đoạn cột. Mỗi nhóm tích lũy tổng của hàng được
phân công, sau khi xử lý toàn bộ các đoạn cột mới ghi $w_i$.

Khác với phương án B chỉ sử dụng nhiều warp độc lập trong một block,
phương án D ở đây chủ động nạp một đoạn hướng dùng chung cho nhiều hàng.
Trước khi dùng đoạn mới cần barrier phù hợp; trước khi ghi đè đoạn cũ
cần bảo đảm tất cả nhóm đã đọc xong. Hàng/cột ngoài biên được mask và
nạp 0 khi cần, nhưng thread vẫn phải tham gia barrier của block.

**Ưu điểm:** tăng cơ hội tái sử dụng vector hướng giữa các hàng và giảm
truy cập lặp. **Hạn chế:** tăng độ phức tạp chỉ số, shared memory và
barrier; vector hướng có thể đã được cache tốt nên lợi ích không chắc
chắn. Không phải lựa chọn bắt buộc của nhóm.

### 4.6. Cách sắp xếp ma trận trong bộ nhớ

Với chỉ số bắt đầu từ 0, layout thông thường:

$$
\mathrm{index}_{row}(i,j)=i\cdot ld+j,
\qquad
\mathrm{index}_{col}(i,j)=j\cdot ld+i,
$$

trong đó $ld\ge n$ là bước lưu phù hợp với layout tương ứng.

| Phương án GEMV | Mẫu truy cập chính | Layout nên khảo sát |
|---|---|---|
| A — thread/hàng | Thread liên tiếp đọc cùng cột ở các hàng liên tiếp | Column-major |
| B — warp/hàng | Lane đọc các cột liên tiếp của một hàng | Row-major |
| C — block/hàng | Thread đọc các đoạn cột liên tiếp của hàng | Row-major |
| D — block/nhiều hàng | Các nhóm đọc đoạn cột của nhiều hàng | Row-major hoặc layout theo khối |

Các điều kiện trên tạo cơ hội coalesced access, không bảo đảm băng
thông tối ưu. Nếu $A$ thực sự đối xứng và được lưu đầy đủ, có thể dùng
$a_{ij}=a_{ji}$ để khai thác cách truy cập tương đương mà không tạo một
bản sao chuyển vị. Phải kiểm tra giả thiết đối xứng và quy ước địa chỉ;
không sử dụng thủ thuật này với ma trận không đối xứng hoặc lưu một nửa
mà chưa xử lý đầy đủ phần còn lại. Nếu đổi layout hoặc cấp phát bản sao,
phải tính hoặc báo riêng chi phí chuyển đổi trong phạm vi timing.

Với ma trận đặc, FP64 cần khoảng $8n^2$ byte chỉ riêng ma trận (chưa
padding và workspace). Ví dụ $n=4096$ cần 128 MiB, $n=8192$ cần 512
MiB. Năm vector dài $n$ cần $40n$ byte. Nếu giữ thêm một bản ma trận
trên thiết bị, chi phí ma trận tăng tương ứng. Cần đo dung lượng thật
và chọn kích thước benchmark theo thiết bị được dùng.

### 4.7. Tích vô hướng, cập nhật vector và đề xuất triển khai

**a. Reduction cho DOT.** Tái sử dụng thiết kế phép tích vô hướng ở
bài A1. Với $H$ thread/block là lũy thừa 2, có thể dùng grid-stride
loop để mỗi thread cộng dồn vài tích, rồi giảm trong block.

~~~text
Kernel DotPartial(u,v,partials,n):
    tid <- blockIdx.x*blockDim.x + threadIdx.x
    stride <- gridDim.x*blockDim.x
    sum <- 0
    for i = tid, tid+stride, ... < n:
        sum <- sum + u[i]*v[i]
    shared[threadIdx.x] <- sum
    synchronize all threads in block
    for offset = H/2, H/4, ..., 1:
        if threadIdx.x < offset:
            shared[threadIdx.x] += shared[threadIdx.x+offset]
        synchronize all threads in block
    if threadIdx.x == 0:
        partials[blockIdx.x] <- shared[0]
~~~

Sau đó dùng một hoặc nhiều kernel `SumPartial` để cộng mảng partials
cho đến khi còn một giá trị vô hướng. Mỗi kernel giảm tiếp phải ghi
sang vùng kết quả riêng không chồng lấp dữ liệu đang đọc (hai vùng
workspace luân phiên là một cách). Dùng điều kiện biên và padding 0;
không để thread thiếu phần tử thoát sớm trước barrier. Cần cấu hình
bước giảm bảo đảm số phần tử giảm thật sự qua mỗi lượt. Ví dụ mỗi lượt
đọc tối đa $2H$ phần tử/block, tạo $\lceil m/(2H)\rceil$ tổng mới nếu
có $m>1$ phần tử. Tầng đầu và mọi tầng sau cùng stream.

Đây là reduction nhiều tầng theo yêu cầu tổng hợp ở mục 3.2--3.3.
Có thể thay block reduction bằng warp shuffle kết hợp shared memory,
hoặc dùng CUB/cuBLAS nếu chính sách thư viện cho phép. Hai phép DOT
$d=p^Tw$ và $\rho_{new}=r^Tr$ phải được thực hiện ở hai pha khác nhau.

**b. Các kernel cập nhật vector.** Có thể dùng một thread/phần tử hoặc
grid-stride loop. Giả mã cơ sở cập nhật tại chỗ:

~~~text
Kernel UpdateXR(x,r,p,w,alpha,n):
    for i thuộc tập chỉ số của thread và i < n:
        x[i] <- x[i] + alpha*p[i]
        r[i] <- r[i] - alpha*w[i]

Kernel UpdateP(p,r,beta,n):
    for i thuộc tập chỉ số của thread và i < n:
        p[i] <- r[i] + beta*p[i]
~~~

Hai đầu ra của UpdateXR không phụ thuộc nhau; phải giữ $p,w$ ở trạng
thái chỉ đọc trong kernel. Phát hiện NaN/Inf bằng cờ lỗi tổng hợp,
chẳng hạn ghi cờ cục bộ và giảm OR hoặc atomic OR trên cờ lỗi dùng
chung đã được khởi tạo. Không gán một biến boolean chung bằng nhiều
phép ghi không được phối hợp. Việc tính $\alpha,\beta$ có thể làm trên
host hoặc trong các kernel vô hướng trên device; phải kiểm tra mẫu số
và tính hữu hạn trước khi kernel sử dụng hệ số.

**c. Gộp kernel — ứng viên tối ưu.** Hai gộp sau là hiện thực của
mục 3.3, không phải pipelined CG:

- Gộp GEMV và đóng góp của DOT thứ nhất: khi đã có $w_i$, tính luôn
  $u_i=p_iw_i$. Giữ $w_i$ để cập nhật phần dư; có thể giảm $u_i$ theo
  nhóm trước khi ghi partials. Cần bảo đảm nếu nhiều thread hợp tác
  trên một hàng thì chỉ một kết quả hàng được dùng. Sau đó giảm các
  partials toàn cục mới có $d$.
- Gộp UpdateXR với tầng đầu của DOT thứ hai: mỗi thread tính phần dư mới
  rồi tích lũy bình phương của nó; kết hợp các bình phương theo block,
  ghi partials, sau đó giảm các partials để có $\rho_{new}$.

Lợi ích dự kiến là giảm số lần đọc lại vector và khởi chạy kernel;
đánh đổi là nhiều thanh ghi/tài nguyên và khó kiểm thử hơn. Có thể giữ
$\rho,d$ và tính các hệ số trên thiết bị, như nguyên lý trong [3, mục
3.1.2, trang 300 (PDF trang 3)]. Bài báo gốc dùng SpMV; việc áp dụng cho
GEMV đặc và gộp phần tử là đề xuất của đồ án, không phải tái tạo kết quả
của tác giả.

**d. So sánh và lựa chọn.**

| Phương án GEMV | Song song trong hàng | Phối hợp | Độ phức tạp triển khai |
|---|---|---|---|
| A. Thread/hàng | Không | Cộng tuần tự | Thấp |
| B. Warp/hàng | Một warp | Shuffle reduction | Trung bình |
| C. Block/hàng | Một block | Block reduction | Cao hơn |
| D. Block/nhiều hàng | Có | Dùng chung dữ liệu và reduction | Cao nhất |

Đề xuất chỉ cài đặt A làm GPU baseline, sau đó B làm ứng viên chính;
chọn C/D nếu cần và đủ thời gian. Với phần còn lại, trước hết sử dụng
DOT nhiều tầng và UpdateXR/UpdateP riêng, sau đó khảo sát việc giữ hệ
số trên thiết bị và gộp kernel. Không thay đồng thời quá nhiều yếu tố
khi benchmark vì sẽ khó xác định nguyên nhân cải thiện.

Có thể dùng cuBLAS GEMV, DOT, AXPY làm đối chứng nếu được phép [7]. Với
cuBLAS chuẩn, cần khai báo layout/leading dimension và transpose đúng;
ví dụ row-major $n\times n$ đầy đủ có thể được diễn giải như
column-major của $A^T$, rồi chọn phép chuyển vị thích hợp. Với
`CUBLAS_POINTER_MODE_DEVICE`, mọi con trỏ hệ số/vô hướng của cùng lời
gọi phải nằm trên device, kể cả hằng số dùng cho GEMV; mode không làm
thay đổi phụ thuộc toán học. Phải phân biệt mã tự viết và bản thư viện
trong báo cáo, không coi sử dụng thư viện là đã tự cài đặt PCAM.

Chính sách dùng thư viện, cách lưu ma trận và cấu hình chính thức:
`[NHÓM XÁC NHẬN SAU BENCHMARK THỬ]`. Không đưa Pipelined CG, PCG hay
multi-GPU vào phiên bản chính chỉ vì tài liệu [3] có nghiên cứu chúng.

### 4.8. Điều khiển vòng lặp bằng CUDA

**Phương án điều khiển I — hệ số trên host (baseline).** Dữ liệu vector
ở GPU, host nhận hai kết quả DOT mỗi vòng để tính các hệ số, kiểm tra
lỗi và điều phối. Dùng một stream, tất cả kết quả cần cho host phải
được sao chép và chờ hoàn thành trước khi sử dụng.

~~~text
cấp phát/copy A,b,x0; chuẩn bị workspace, stream và trạng thái
khởi tạo r = b-A*x, p = r, rho = DOT(r,r) trên thiết bị
đọc rho, cờ lỗi; tính tau và kiểm tra nghiệm khởi tạo
nếu đủ điều kiện kết thúc ở vòng 0: VERIFY và trả kết quả

for k = 0,...,Kmax-1:
    launch GEMV(A,p,w)
    d <- GPU_DOT(p,w)
    copy d,cờ lỗi về host; chờ hoàn thành
    kiểm tra d,rho; alpha <- rho/d; kiểm tra alpha

    launch UpdateXR(x,r,p,w,alpha)
    rho_new <- GPU_DOT(r,r)
    copy rho_new,cờ lỗi về host; chờ hoàn thành
    kiểm tra lỗi và rho_new
    due <- ((k+1) mod q == 0) or (k+1 == Kmax)
    candidate <- (due and sqrt(rho_new) <= tau) or (rho_new == 0)
    if candidate or k+1 == Kmax:
        VERIFY từ A,b,x; trả nghiệm và trạng thái

    beta <- rho_new/rho; kiểm tra beta
    launch UpdateP(p,r,beta)
    rho <- rho_new
~~~

Giả mã dùng cùng chính sách kiểm tra, giới hạn và trạng thái như mục
1.4. Nếu `Kmax=0`, kiểm chứng và trả trạng thái ngay sau khởi tạo.
Cờ lỗi của UpdateP phải được kiểm tra trước khi dùng hướng mới (có thể
để phép GEMV kế tiếp không chạy hữu ích khi cờ lỗi đã bật), và ghi nhận
số vòng đã hoàn thành. Kiểm chứng tính hữu hạn bao gồm $x,r,p$,
không chỉ giá trị DOT. Các giá trị hữu hạn nhưng bình phương quá lớn
hoặc quá nhỏ cần xử lý theo mục 1.3.

**Phương án điều khiển II — hệ số trên device.** Giữ $d,\rho,\rho_{new}$
và các hệ số trên GPU. CPU vẫn khởi chạy từng pha nhưng không phải nhận
$d$ để tính $\alpha$. Ví dụ:

~~~text
cùng stream, trạng thái ban đầu đã được kiểm tra
for k = 0,...,Kmax-1:
    launch GEMV hoặc GEMV + DotPartial
    launch các tầng còn lại của DOT thứ nhất -> d_device
    launch ComputeAlpha: kiểm tra d,rho; alpha_device <- rho/d
    launch UpdateXR (hoặc gộp với tầng đầu DOT thứ hai)
    launch các tầng còn lại của DOT thứ hai -> rho_new_device
    copy rho_new_device và cờ lỗi về host; chờ
    host kiểm tra dừng theo đúng lịch q hoặc điều kiện đặc biệt
    nếu kết thúc: VERIFY, copy x và trả trạng thái
    launch ComputeBetaAndUpdateP với rho_new và rho cũ
    cập nhật rho <- rho_new chỉ sau khi mọi tác vụ dùng rho cũ hoàn tất
~~~

Ở dòng ComputeBetaAndUpdateP, có thể tính beta riêng trong một kernel
vô hướng rồi cập nhật vector trong kernel kế tiếp. Nếu gộp, mỗi thread
có thể tự tính cùng một tỷ lệ từ hai giá trị chỉ đọc; không được ghi
$\rho$ mới đồng thời với việc các thread khác còn đọc $\rho$ cũ.
Có thể đổi vai trò hai ô nhớ rho sau khi đã enqueue các tác vụ tiêu
thụ giá trị cũ; dùng cùng stream để bảo đảm lần ghi sau chỉ xảy ra sau
lần đọc trước. Hoặc dùng kernel cập nhật rho riêng. Nếu ComputeAlpha
phát hiện lỗi, các kernel sau phải kiểm tra cờ và bỏ qua công việc nguy
hiểm; cờ trạng thái chỉ thay đổi theo lịch có thứ tự và nhất quán.

Phương án II vẫn có hai phép tổng hợp toàn grid mỗi vòng, nhưng chỉ
cần một điểm nhận kết quả thông thường từ device về host để điều khiển
(ngoài khởi tạo/kiểm chứng/điểm đo). Đây là lợi ích về đồng bộ host--device,
không phải giảm số phép tích vô hướng. Trotter et al. [3, Listing 1 và
mục 3.1.2] trình bày nguyên lý tương tự. Để kiểm chứng riêng lợi ích,
giữ nguyên GEMV và DOT khi so sánh I và II.

~~~mermaid
flowchart TD
    M["GEMV trên GPU"] --> D["DOT thứ nhất"]
    D --> AL["alpha trên device"]
    AL --> U["Update x, r"]
    U --> N["DOT thứ hai"]
    N --> H["Đọc rho và cờ lỗi ở host"]
    H --> S{"Dừng?"}
    S -->|Có| V["VERIFY và trả nghiệm"]
    S -->|Không| P["beta và UpdateP trên device"]
    P --> M
~~~

**Giảm tần suất host chờ (tùy chọn).** Cả I và II ở trên vẫn chờ host
mỗi vòng để kiểm tra lỗi/điều khiển. Chỉ đổi $q$ không tự giảm số điểm
chờ đó. Muốn host chỉ chờ theo lô tối đa $q$ vòng, phải giữ quyết định
và trạng thái trên thiết bị, dùng cờ `active` và bộ đếm số vòng hoàn
thành; mỗi vòng vẫn tính cả hai DOT nếu đang active. Lịch xét ngưỡng
phải giống baseline; khi tới vòng kiểm tra, $\rho_{new}=0$, hết giới hạn
hoặc gặp lỗi, chốt trạng thái và không cập nhật thêm. Các công việc đã
xếp hàng sau đó phải trở thành no-op (nhánh bỏ qua thống nhất trong
block và vẫn bảo đảm barrier nếu đi vào pha reduction); không được
làm hỏng scalar/partial hoặc tăng số vòng thực tế. Host nhận trạng
thái ở cuối lô, kiểm chứng khi cần. Không báo hội tụ trước VERIFY.
Đây là phương án mở rộng cần kiểm thử riêng, không phải kết luận rằng
chỉ đặt $q=5$ thì bỏ được bốn phép DOT hay bốn điểm đồng bộ.

Không khuyến nghị một persistent kernel với grid barrier tự chế. Nếu
nghiên cứu cooperative launch phải kiểm tra điều kiện hỗ trợ và giới
hạn số block đồng cư; không cần cho bản chính. Không có yêu cầu dùng
nhiều stream; nếu sau này chồng lấp tác vụ độc lập bằng nhiều stream,
phải thiết lập event và bảo đảm phụ thuộc, tuổi thọ vùng nhớ.

### 4.9. Chi phí tính toán của các phương án

| Phương án GEMV | Span lý tưởng của một hàng (bỏ qua bộ nhớ) |
|---|---:|
| A. Một thread/hàng | $\Theta(n)$ |
| B. Một warp/hàng | $\Theta(\lceil n/32\rceil+1+\log 32)$ |
| C. Một block/hàng với $H$ thread | $\Theta(\lceil n/H\rceil+1+\log H)$ |

Các span trên chỉ mô tả công việc nội hàng; toàn vòng còn có DOT,
vector và các phụ thuộc. GEMV đặc có work $\Theta(n^2)$; nếu chỉ tính
lượng đọc ma trận, cường độ tính toán lý tưởng xấp xỉ $2/s$ FLOP/byte
với $s$ là số byte mỗi phần tử (FP64: khoảng 0.25 FLOP/byte). Đây là
ước lượng bỏ qua vector, cache và lưu kết quả; không phải băng thông
thực đo. GEMV có thể bị giới hạn bởi băng thông, còn với kích thước
nhỏ chi phí launch và reduction có thể nổi bật.

Để đếm số kernel launch theo thiết kế cụ thể, gọi $L_d,L_\rho$ là số
kernel của hai DOT (bao gồm tầng đầu). Với phương án I tách riêng
GEMV, UpdateXR và UpdateP, một vòng tiếp tục có

$$
N_{\rm launch,I}=1+L_d+1+L_\rho+1=3+L_d+L_\rho.
$$

Ở II, nếu dùng kernel vô hướng riêng cho cả hai hệ số và dùng đổi ô
rho hoặc gộp cập nhật trạng thái vào một kernel đã có một cách an toàn,
thì số launch là $5+L_d+L_\rho$. Nếu dùng thêm kernel CommitRho hoặc
kiểm tra lỗi riêng, phải cộng số kernel đó. Khi gộp GEMV với tầng đầu
DOT thứ nhất hoặc UpdateXR với tầng đầu DOT thứ hai, bớt một launch cho
mỗi lần gộp thành công. Vòng dừng bỏ UpdateP và tính beta; kiểm chứng
và khởi tạo tính riêng. Phương án II có thể tăng số launch nhưng giảm
host chờ; vì vậy số launch không đủ để kết luận nhanh hơn.

| Chi phí | Điều khiển I | Điều khiển II |
|---|---|---|
| DOT bắt buộc | 2/vòng | 2/vòng |
| Lần đọc kết quả DOT và chờ trên host (lịch cơ sở) | 2/vòng | 1/vòng |
| Giá trị hệ số | Host tính và chuyển vào lời gọi | Device giữ và tính |
| GEMV và cập nhật vector | Như nhau nếu giữ cùng kernel | Như nhau nếu chưa gộp |
| Kiểm chứng phần dư thật | Bổ sung theo chính sách chung | Bổ sung theo chính sách chung |

Chưa tính các lần truyền/chờ do xử lý lỗi, khởi tạo, kiểm chứng hay
profiling; lượng byte của cờ lỗi/trạng thái phải được tính nếu báo cáo.
Lịch theo lô chỉ là mở rộng ở mục 4.8. Không gán speedup từ [3] cho
nhóm và không dùng số thread đã launch làm số bộ xử lý vật lý.

## 5. Kiểm thử và thiết kế thực nghiệm

**a. Ví dụ kiểm thử lý thuyết.** Xét hệ nhỏ SPD:

$$
A=\begin{bmatrix}
4&1 \\ 
1&3\end{bmatrix},\qquad
b=\begin{bmatrix}
6\\
7
\end{bmatrix},\qquad
x^\star=\begin{bmatrix}
1\\
2
\end{bmatrix},\quad x^{(0)}=0.
$$

Ta có $r^{(0)}=p^{(0)}=(6,7)^T$, $\rho_0=85$ và

$$
w^{(0)}=(31,27)^T,\qquad d_0=375,\qquad\alpha_0=17/75.
$$

Sau vòng thứ nhất,

$$
x^{(1)}=\begin{bmatrix}
\frac{34}{25}\\ 
\frac{119}{75}
\end{bmatrix},\qquad
r^{(1)}=
\begin{bmatrix}
-\frac{77}{75}\\
\frac{1121}{5625}
\end{bmatrix},
$$

$$
\rho_1=\frac{10285}{5625},\qquad\beta_0=\frac{121}{5625}.
$$

Kiểm tra $6(-77)+7(66)=0$, nên $r^{(0)}$ và $r^{(1)}$ trực giao.
Hướng mới $p^{(1)}=r^{(1)}+(121/5625)p^{(0)}$ thỏa liên hợp với
$p^{(0)}$. Vòng thứ hai cho $x^{(2)}=x^\star$ trong số học chính xác.
Các giá trị này dùng để đối chiếu từng phép GEMV, DOT, alpha, beta và
cập nhật vector trước khi kiểm thử hệ lớn.

**b. Chỉ số kiểm chứng.** Với nghiệm tính được $\widehat x$:

$$
R_{rel}=\frac{\|b-A\widehat x\|_2}{\|b\|_2},\qquad
E_{rel}=\frac{\|\widehat x-x^\star\|_2}{\|x^\star\|_2}.
$$

Nếu mẫu số 0, báo chuẩn tuyệt đối. Không dùng $\sqrt\rho$ thay cho
phần dư tính lại khi công bố chất lượng nghiệm cuối. Có thể ghi thêm
$\|e\|_A$ khi có nghiệm tham chiếu, và độ lệch phần dư
$\|r-(b-Ax)\|_2$. Khi so sánh sau cùng số vòng, kiểm tra gần đúng tính
trực giao và liên hợp bằng đại lượng đã chuẩn hóa (tránh chia cho 0).
Không yêu cầu các phiên bản dấu phẩy động trùng bit tuyệt đối.

Đề xuất sinh $x^\star$ rồi tính $b=Ax^\star$ với seed cố định. Do làm
tròn khi tạo $b$, $x^\star$ sinh trước là nghiệm tham chiếu xấp xỉ trong
số học máy; có thể dùng độ chính xác cao hơn hoặc bộ giải tham chiếu
để kiểm chứng thêm. Chỉ sử dụng các hệ SPD có điều kiện hội tụ Jacobi
trong benchmark so sánh chính. Các ca SPD không chéo trội, phổ rộng
hoặc không SPD dành cho kiểm thử giới hạn riêng.

| Kiểm thử hoặc thí nghiệm | Mục đích |
|---|---|
| Hệ 2×2 trên, hệ 3×3 có nghiệm biết trước | Kiểm tra trung gian $w,d,\alpha,r,\rho,\beta,p$ |
| $A=\lambda I$ và phần dư khác 0 | Xác minh kết thúc sau một vòng theo lý thuyết |
| $x^{(0)}=x^\star$, $b=0$ | Xử lý vòng 0, không chia 0, chuẩn tuyệt đối |
| SPD không chéo trội, SPD không hội tụ Jacobi | Kiểm tra khác biệt điều kiện áp dụng (ngoài benchmark chung) |
| Ma trận không SPD có $p^TAp\le0$ | Kiểm tra báo lỗi, không coi là kiểm tra SPD đầy đủ |
| $n=1$, $n$ lẻ, kích thước không chia hết warp/block | Kiểm tra biên, giá trị trung hòa, barrier |
| $K_{\max}=0,1$ hoặc nhỏ hơn số vòng cần thiết | Trạng thái giới hạn, kiểm chứng ở vòng cuối |
| $q>1$ và hội tụ chính xác trước mốc | Không chia cho 0, không bỏ hai DOT mỗi vòng |
| FP64, FP32 nếu khảo sát; ma trận điều kiện xấu | Độ lệch phần dư, mất trực giao, sai số cuối |
| A so với B; C/D nếu cần | Ảnh hưởng ánh xạ GEMV và layout |
| I so với II (giữ cùng GEMV/DOT) | Chi phí chuyển scalar và host chờ |
| DOT tách riêng so với kernel gộp | Chi phí launch, đọc/ghi và sai số |
| Kiểm tra dừng mỗi vòng và mỗi $q$ vòng | Số vòng, thời gian, chi phí kiểm chứng, không nhầm với số DOT |
| Kiểm thử đồng bộ và truy cập ngoài biên trên GPU | Phát hiện lỗi mà mô phỏng tuần tự không thể phát hiện |

**c. Kiểm tra logic hiện có.** AI đã chạy mô phỏng CPU bằng NumPy FP64,
seed `20261206`, với $A=R^TR+nI$ ($R$ sinh chuẩn tắc), nghiệm tham
chiếu ngẫu nhiên, nghiệm khởi tạo khác 0 ngẫu nhiên. Dùng 6 kích thước
$n\in\{1,2,3,7,17,33\}$, 4 số nhóm chia cột/tổng cục bộ
$g\in\{1,4,8,32\}$, 3 chu kỳ $q\in\{1,3,5\}$ và 2 lịch tính đóng góp
$p_iw_i$ (tách riêng hoặc gộp cùng hàng). Tổng cộng 144 tổ hợp.

Đây là mô phỏng tổng từng phần và thứ tự phụ thuộc bằng thực thi tuần
tự, không phải chạy thread/warp thực tế. Ngưỡng chỉ dùng cho kiểm tra
này: $\varepsilon_{rel}=10^{-10}$, $\varepsilon_{abs}=10^{-12}$,
$K_{\max}=200$; assertion sai số nghiệm tương đối dưới $10^{-8}$.

| Kết quả mô phỏng | Giá trị |
|---|---:|
| Tổ hợp trả trạng thái converged và qua các assertion | 144/144 |
| Phần dư tương đối lớn nhất | $8.669277\times10^{-11}$ |
| Sai số nghiệm tương đối lớn nhất | $9.278952\times10^{-11}$ |
| Assertion bổ sung | 8/8 |

Tám kiểm tra bổ sung gồm nghiệm đầu đúng, $b=0$ với nghiệm đầu 0,
$K_{\max}=0$, $K_{\max}=1$, hệ 2×2 hội tụ hai vòng, ma trận $-I$ báo
lỗi mẫu số, một ma trận SPD không bảo đảm Jacobi hội tụ và $b=0$ với
nghiệm đầu khác 0. Mã tái lập được cung cấp riêng `cg_logic_check.py`;
nhóm cần chạy/kiểm chứng độc lập. Chưa kiểm tra CUDA, race condition,
barrier thực, thư viện, profiling, thời gian chạy hay speedup. Không
sử dụng kết quả mô phỏng như benchmark của nhóm.

**d. Thiết kế benchmark.** Chốt tối thiểu ba kích thước phù hợp RAM/VRAM,
trong đó có ít nhất một kích thước lớn; mỗi cấu hình chạy ít nhất 5
lượt đo, báo median và độ phân tán (min--max, IQR hoặc SD). Ghi CPU,
GPU, RAM, VRAM, OS, compiler/flags, phiên bản runtime và thư viện,
kiểu số, layout, seed, $q$, ngưỡng và số vòng. Warm-up không tính vào
lượt đo; khôi phục cùng $x^{(0)}$ trước mỗi lượt. Phân biệt chuẩn bị dữ
liệu, truyền dữ liệu, khởi tạo, giải, kiểm chứng cuối và tổng thời gian.
Dùng mốc đồng bộ phù hợp hoặc CUDA events để đo pha thực thi thiết bị;
đo wall-clock nếu đánh giá toàn bộ quá trình có host chờ. Khi cộng thời
gian các pha có chồng lấp, không coi tổng đó là wall-clock.

| Nhóm thí nghiệm | Biến thay đổi | Cố định và chỉ số cần đo |
|---|---|---|
| Kích thước | $n$ | Cùng họ dữ liệu/độ chính xác; tổng thời gian, số vòng, phần dư |
| GEMV | A/B và layout, block size | Cùng DOT/điều khiển; thời gian GEMV, solver |
| Reduction | Số thread/block, số partials, cách giảm | Cùng GEMV; thời gian hai DOT, sai số |
| Điều phối | I/II, gộp kernel hoặc lịch theo lô nếu làm | Cùng thuật toán; số launch, host chờ, solver time |
| Điều kiện hệ | Họ SPD, mức chéo trội/phổ được kiểm soát | Ghi số vòng, phần dư và sai số; không lẫn ảnh hưởng $n$ với phổ |
| Tiêu chuẩn dừng | $q$, ngưỡng, chuẩn nếu nhóm chọn | Dùng cùng tiêu chuẩn cuối; ghi số vòng và chi phí kiểm chứng |

Speedup chính của CG là $T_{CPU,serial}/T_{GPU}$ trên cùng dữ liệu và
phạm vi đo. Nếu cùng chuẩn kết thúc nhưng số vòng khác do làm tròn,
báo số vòng và thời gian đến nghiệm; có thể thêm phép đo fixed-K để
đối chiếu hiệu năng mỗi vòng mà không coi fixed-K là nghiệm hội tụ.
Efficiency $E_P=S_P/P$ chỉ có nghĩa khi $P$ được định nghĩa nhất quán
trong một mô hình tài nguyên/strong scaling. Không chia speedup CPU/GPU
cho tổng thread đã launch. Nhóm cần thống nhất chỉ số thay thế hoặc
cách đo efficiency phù hợp với yêu cầu học phần. Có thể báo GFLOP/s
ước lượng và băng thông hiệu dụng với giả thiết lưu lượng nêu rõ; không
đồng nhất với occupancy hoặc mức sử dụng bộ xử lý thực đo.

## 6. Tài liệu tham khảo

[1] Hestenes, M. R., & Stiefel, E. (1952). *Methods of Conjugate
Gradients for Solving Linear Systems*. Journal of Research of the
National Bureau of Standards, 49(6), 409–436, Research Paper 2379.
File nhóm: `Conjugate Gradients.pdf` (trùng `CG for linear system.pdf`).
Mục 3, công thức (3:1); mục 5, Theorem 5:1; mục 6 và 8 dùng cho công
thức lặp, tính liên hợp, hội tụ hữu hạn và ảnh hưởng làm tròn.

[2] Shewchuk, J. R. (1994). *An Introduction to the Conjugate Gradient
Method Without the Agonizing Pain*. Carnegie Mellon University.
[Bản điện tử](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf).
File nhóm: `Conjugate Gradients 2.pdf` (trùng `CG method.pdf`).
Mục 3 (Figure 2–3), 7–9, công thức (52), 10–11 và phụ lục B2; dùng
cho hàm toàn phương, hướng liên hợp, hội tụ và tiêu chuẩn dừng.

[3] Trotter, J. D., Ekmekçibaşı, S., Sağbili, D., Langguth, J., Cai, X.,
& Unat, D. (2025). *CPU- and GPU-initiated Communication Strategies for
Conjugate Gradient Methods on Large GPU Clusters*. SC '25.
[DOI](https://doi.org/10.1145/3712285.3759774).
File nhóm: `Conjugate Gradients 3.pdf`. Mục 2.2, 3.1.1–3.1.2 và Listing 1
(trang 300, PDF trang 3) là nguồn chính cho phân tích DOT, AXPY,
đồng bộ và giữ scalar trên device; mục 3.5 cho giới hạn phạm vi của
pipelined CG. Bài báo nghiên cứu ma trận thưa và hệ nhiều GPU; không
suy diễn kết quả tốc độ sang ma trận đặc của đồ án.

[4] Slide môn Tính toán song song, `Bai 3_2(1).pdf`, mục 5.3–5.6 và 5.8:
phân hoạch, giao tiếp, gộp, ánh xạ và cân bằng tải. Căn cứ phương pháp
luận PCAM của học phần.

[5] Foster, I. (1995). *Designing and Building Parallel Programs*.
Addison-Wesley, Chương 2 (Designing Parallel Algorithms). Tài liệu
phương pháp luận được kế thừa từ danh mục của bản Jacobi nhóm; không
quy các phương án CG cụ thể ở mục 3 cho tác giả Foster.

[6] NVIDIA. *CUDA Programming Guide*:
[Writing SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html),
[Asynchronous Execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html),
[Advanced Kernel Programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html?hl=en-US).
Dùng cho phạm vi barrier, thực thi theo stream, warp và layout.

[7] NVIDIA. *cuBLAS Library Documentation*.
[API Reference](https://docs.nvidia.com/cuda/cublas/index.html).
Mục 1.1, 2.1.5–2.1.6, 2.2.7 và các routine GEMV/DOT/AXPY dùng cho
layout, chế độ con trỏ vô hướng và khả năng dùng thư viện đối chứng.

**Ghi chú sử dụng tài liệu:** Hai cặp PDF lý thuyết trùng nhau theo
SHA-256, nên chỉ trích dẫn mỗi công trình một lần. Các phân tích PCAM,
DAG, phương án GEMV đặc, work/span và chính sách kiểm chứng được xây
dựng cho phạm vi đồ án từ công thức CG cổ điển; không phải phần chép lại
nguyên văn các bài báo. Mục 4 là đề xuất kỹ thuật chưa benchmark.
