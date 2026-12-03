# THIẾT KẾ SONG SONG PHƯƠNG PHÁP JACOBI

**Đề tài:** Giải hệ phương trình tuyến tính song song trên GPU  
**Trạng thái:** Bản đề xuất thiết kế kỹ thuật — cần nhóm rà soát, chưa cài đặt và chưa benchmark.

Phạm vi là Jacobi cổ điển (synchronous point Jacobi) cho hệ đại số
$Ax=b$, với ma trận thực, đặc, đối xứng xác định dương (SPD) và lưu trữ
tường minh. Ngoài tính SPD, dữ liệu chính phải thỏa điều kiện hội tụ của
Jacobi.

Tài liệu tách hai lớp thiết kế:

1. Mục 3 áp dụng PCAM ở mức thuật toán, độc lập với CPU, GPU, CUDA và
   cách tổ chức bộ nhớ cụ thể.
2. Mục 4 trình bày các phương án triển khai PCAM trên GPU bằng CUDA. Các cấu
   hình trong mục này là đề xuất cần kiểm chứng, không phải kết quả tối ưu
   đã được đo.

## 1. Cơ sở lý thuyết

### 1.1. Phát biểu bài toán

Cho $A=(a_{ij})\in\mathbb R^{n\times n}$, $b\in\mathbb R^n$ và
$a_{ii}\ne 0$ với mọi $i$. Cần tìm vector cột

$$
x=(x_1,\ldots,x_n)^T
$$

thỏa mãn $Ax=b$. Phương trình hàng thứ $i$ là

$$
a_{ii}x_i+\sum_{\substack{j=1\\j\ne i}}^n a_{ij}x_j=b_i.
$$

Bộ dữ liệu chính dùng chung với Blocked Cholesky và Conjugate Gradient
(CG). Nguồn ma trận, kích thước, kiểu số và chuẩn kiểm chứng cuối vẫn là
các quyết định nhóm cần khóa trước khi benchmark.

### 1.2. Công thức lặp Jacobi

Từ phương trình hàng thứ $i$, công thức cập nhật là

$$
x_i^{(k+1)}
=
\frac{1}{a_{ii}}
\left(
b_i-\sum_{\substack{j=1\\j\ne i}}^n a_{ij}x_j^{(k)}
\right),
\qquad i=1,\ldots,n.
$$

Phân tích $A=D+L+U$, trong đó $D$ là phần đường chéo, còn $L,U$ là
phần tam giác dưới và trên nghiêm ngặt. Khi đó

$$
x^{(k+1)}
=B_Jx^{(k)}+D^{-1}b,
\qquad
B_J=-D^{-1}(L+U)=I-D^{-1}A.
$$

Một dạng tương đương, hữu ích khi tổ chức phép nhân ma trận--vector, là

$$
x^{(k+1)}
=x^{(k)}+D^{-1}\left(b-Ax^{(k)}\right).
$$

Mọi thành phần mới đều phải được tính từ cùng một phiên bản
$x^{(k)}$. Nếu một thành phần mới được dùng ngay để tính thành phần khác
trong cùng vòng, phương pháp không còn là Jacobi đồng bộ.

### 1.3. Điều kiện hội tụ

Gọi $x^\star$ là nghiệm chính xác và
$e^{(k)}=x^{(k)}-x^\star$. Khi đó

$$
e^{(k+1)}=B_Je^{(k)},
\qquad
e^{(k)}=B_J^ke^{(0)}.
$$

Jacobi hội tụ với mọi nghiệm khởi tạo khi và chỉ khi
$\rho(B_J)<1$. Một điều kiện đủ là $A$ chéo trội nghiêm ngặt theo hàng:

$$
|a_{ii}|>\sum_{j\ne i}|a_{ij}|,
\qquad i=1,\ldots,n.
$$

Đặt

$$
\gamma
=\|B_J\|_\infty
=\max_i
\frac{\sum_{j\ne i}|a_{ij}|}{|a_{ii}|}.
$$

Nếu $\gamma<1$ thì $\rho(B_J)\leq\gamma<1$ và

$$
\|e^{(k)}\|_\infty
\leq
\gamma^k\|e^{(0)}\|_\infty.
$$

**SPD không đủ để bảo đảm Jacobi hội tụ.** Ví dụ, ma trận cấp 3 có
đường chéo bằng 1 và mọi phần tử ngoài đường chéo bằng 0.6 có các trị
riêng $2.2,0.4,0.4$, nên là SPD. Tuy nhiên, $B_J=I-A$ có trị riêng
$-1.2$, vì vậy Jacobi không hội tụ với mọi nghiệm khởi tạo.

Để dùng chung dữ liệu với Cholesky và CG, một lựa chọn đủ là ma trận đối
xứng, đường chéo dương và chéo trội nghiêm ngặt. Đây mới là đề xuất cho
bộ dữ liệu, chưa phải nguồn dữ liệu đã chốt.

### 1.4. Thuật toán tuần tự và độ phức tạp

Hai phiên bản nghiệm được giữ riêng để bảo toàn toàn bộ dữ liệu của vòng
trước [1, Figure 2.1]:

~~~text
Input: A, b, n, x0, STOP, Kmax, q
Output: x, iterations, status

x_current <- sao_chép(x0)
allocate x_next

if STOP(A, b, x_current):
    return x_current, 0, converged

for k = 1,...,Kmax:
    for i = 0,...,n-1:
        sum <- 0
        for j = 0,...,n-1:
            if j != i:
                sum <- sum + A[i,j] * x_current[j]
        x_next[i] <- (b[i] - sum) / A[i,i]

    if numerical_error_detected:
        return failure, k, numerical_error

    swap(x_current, x_next)

    if k mod q == 0 or k == Kmax:
        if STOP(A, b, x_current):
            return x_current, k, converged

return x_current, Kmax, max_iterations
~~~

<code>STOP</code>, chuẩn, ngưỡng, lịch kiểm tra $q$ và cách phát hiện
lỗi số học vẫn là các quyết định nhóm cần xác nhận.

| Công việc | Chi phí |
|---|---:|
| Tính một thành phần nghiệm | $\Theta(n)$ |
| Một vòng cập nhật toàn bộ nghiệm | $\Theta(n^2)$ |
| $K$ vòng cập nhật | $\Theta(Kn^2)$ |
| Lưu ma trận đặc | $\Theta(n^2)$ |
| Hai phiên bản nghiệm | $2n$ phần tử |

Nếu tính lại phần dư đầy đủ tại $N_{\mathrm{check}}$ lần kiểm tra, chi
phí bổ sung là $\Theta(N_{\mathrm{check}}n^2)$.

## 2. Phân tích khả năng song song hóa

### 2.1. Phụ thuộc dữ liệu

Trong vòng $k\to k+1$, đặt

$$
S_i^{(k)}
=
\sum_{j\ne i}a_{ij}x_j^{(k)},
\qquad
x_i^{(k+1)}
=
\frac{b_i-S_i^{(k)}}{a_{ii}}.
$$

Mỗi $x_i^{(k+1)}$ chỉ phụ thuộc vào dữ liệu cố định $A,b$ và nghiệm cũ
$x^{(k)}$. Hai tác vụ cập nhật $x_i^{(k+1)}$ và
$x_\ell^{(k+1)}$, với $i\ne\ell$, không sử dụng kết quả mới của nhau và
ghi vào hai vị trí khác nhau. Vì vậy, chúng có thể được thực hiện đồng
thời.

Các vòng lặp không độc lập: mọi thành phần cần thiết của $x^{(k+1)}$
phải sẵn sàng trước khi bắt đầu vòng $k+1\to k+2$.

~~~mermaid
flowchart TD
    X["Phiên bản nghiệm x(k), chỉ đọc"] --> T1["Tác vụ hàng 1"]
    X --> T2["Tác vụ hàng 2"]
    X --> TN["Tác vụ hàng n"]
    T1 --> Y["Phiên bản nghiệm x(k+1)"]
    T2 --> Y
    TN --> Y
    Y --> B["Ranh giới hoàn thành một vòng"]
    B --> N["Vòng tiếp theo"]
~~~

Sơ đồ mô tả phụ thuộc logic, không mô tả cơ chế truyền dữ liệu của một
framework cụ thể.

### 2.2. Các cấp độ song song

| Cấp độ | Khả năng song song | Ràng buộc |
|---|---|---|
| Giữa các vòng $k$ | Không độc lập trong Jacobi đồng bộ | Vòng sau cần phiên bản nghiệm hoàn chỉnh của vòng trước |
| Giữa các hàng $i$ | Song song trực tiếp | Mỗi tác vụ đọc nghiệm cũ và ghi một đầu ra riêng |
| Giữa các tích theo $j$ của một hàng | Có thể song song | Phải cộng các tổng cục bộ của cùng một hàng |
| Tính phần dư | Có thể song song theo hàng | Mỗi hàng tạo một thành phần phần dư |
| Tính chuẩn dừng | Có thể song song | Phải tổng hợp các giá trị cục bộ để tính chuẩn |

Hai nguồn song song chính là song song giữa các hàng và song song bên
trong một hàng. Cách khai thác hai nguồn này thuộc bước ánh xạ và hiện
thực, không làm thay đổi công thức Jacobi.

## 3. Thiết kế PCAM độc lập với phần cứng

Mục này chỉ mô tả cách chia công việc, dữ liệu cần trao đổi, cách gom
nhóm tác vụ và nguyên tắc phân công. Chưa giả định chương trình sẽ chạy
trên CPU hay GPU, cũng chưa chọn mô hình lập trình hoặc cách tổ chức bộ
nhớ. Cách tổ chức bốn bước dựa trên phương pháp luận PCAM trong [3, 5].

### 3.1. Partitioning — Phân hoạch

Với $i\ne j$, tác vụ nhỏ nhất là tính một tích

$$
P_{ij}^{(k)}
:
\quad
p_{ij}^{(k)}=a_{ij}x_j^{(k)}.
$$

Các tích của cùng một hàng được cộng lại:

$$
R_i^{(k)}
:
\quad
S_i^{(k)}=\sum_{j\ne i}p_{ij}^{(k)},
$$

sau đó tác vụ cập nhật tạo một thành phần nghiệm:

$$
U_i^{(k)}
:
\quad
x_i^{(k+1)}
=
\frac{b_i-S_i^{(k)}}{a_{ii}}.
$$

| Tác vụ | Số lượng trong một vòng | Đầu ra |
|---|---:|---|
| $P_{ij}^{(k)}$ | $n(n-1)$ | Một tích $p_{ij}^{(k)}$ |
| $R_i^{(k)}$ | $n$ | Một tổng hàng $S_i^{(k)}$ |
| $U_i^{(k)}$ | $n$ | Một giá trị $x_i^{(k+1)}$ |

Nếu kiểm tra hội tụ tại vòng $k$, phân hoạch thêm:

- $Q_i^{(k)}$: tính thành phần phần dư
  $r_i^{(k)}=b_i-\sum_j a_{ij}x_j^{(k)}$;
- $N_i^{(k)}$: tính một giá trị cục bộ để dùng khi tính chuẩn, chẳng hạn
  $|r_i^{(k)}|$, $(r_i^{(k)})^2$ hoặc
  $|x_i^{(k)}-x_i^{(k-1)}|$;
- $H^{(k)}$: tổng hợp các giá trị cục bộ để tính chỉ số dừng.

Ở đây ta chia công việc theo chỉ số hàng của ma trận, không chia miền
vật lý của bài toán. Với ma trận đặc, mỗi hàng đều cần khoảng
$\Theta(n)$ phép tính nên khối lượng công việc giữa các hàng gần như
bằng nhau.

### 3.2. Communication — Giao tiếp

Các tác vụ cần trao đổi và sử dụng dữ liệu như sau:

| Dữ liệu | Nguồn | Nơi sử dụng |
|---|---|---|
| $A_{i,:},b_i,a_{ii}$ | Dữ liệu đầu vào cố định | Các tác vụ của hàng $i$ |
| $x^{(k)}$ | Vector nghiệm hiện tại | Các phép nhân cần phần tử $x_j^{(k)}$ tương ứng |
| $p_{ij}^{(k)}$ | $P_{ij}^{(k)}$ | $R_i^{(k)}$ |
| $S_i^{(k)}$ | $R_i^{(k)}$ | $U_i^{(k)}$ |
| $x_i^{(k+1)}$ | $U_i^{(k)}$ | Vector nghiệm của vòng tiếp theo |
| Giá trị cục bộ dùng để tính chuẩn | $N_i^{(k)}$ | $H^{(k)}$ |

Các yêu cầu chính là:

1. Trong một vòng, mọi tác vụ chỉ đọc phiên bản $x^{(k)}$; không tác vụ
   nào được dùng một giá trị $x_i^{(k+1)}$ vừa tính xong để cập nhật
   hàng khác trong cùng vòng.
2. Phải cộng xong các tích của hàng $i$ trước khi tính
   $x_i^{(k+1)}$.
3. Phải tính xong toàn bộ vector $x^{(k+1)}$ trước khi bắt đầu vòng tiếp
   theo.
4. Nếu kiểm tra hội tụ, phải tính xong chuẩn dừng trước khi quyết định
   tiếp tục hay kết thúc.

Hai vector <code>x_current</code> và <code>x_next</code> lần lượt chứa
nghiệm của vòng hiện tại và vòng tiếp theo. PCAM chỉ yêu cầu phải giữ
riêng hai vector này; cách cấp phát và đổi vai trò của chúng sẽ được
quyết định khi triển khai.

Đặt $r^{(k)}=b-Ax^{(k)}$. Hai tiêu chuẩn dừng đang được cân nhắc là:

$$
\|x^{(k+1)}-x^{(k)}\|_\infty\leq\varepsilon
$$

và

$$
\frac{\|r^{(k)}\|_\nu}{\|b\|_\nu}\leq\varepsilon
\quad\text{khi }\|b\|_\nu>0.
$$

Trường hợp $\|b\|_\nu=0$ cần ngưỡng tuyệt đối. Tiêu chuẩn dừng cuối
cùng vẫn là <code>[NHÓM XÁC NHẬN]</code>. Dù chọn tiêu chuẩn nào, nghiệm
cuối phải được kiểm chứng bằng phần dư tính lại từ $A,b$ gốc và sai số
so với nghiệm tham chiếu nếu có.

### 3.3. Agglomeration — Gộp

Không cần lưu riêng toàn bộ $n(n-1)$ giá trị $p_{ij}^{(k)}$. Các phép
nhân, phép cộng và phép cập nhật thuộc cùng một hàng được gom thành nhóm
công việc

$$
T_i^{(k)}
=
\left\{
P_{ij}^{(k)}\ (j\ne i),\,
R_i^{(k)},\,
U_i^{(k)}
\right\}.
$$

$T_i^{(k)}$ tạo ra một giá trị $x_i^{(k+1)}$, nhưng không bắt buộc một
đơn vị xử lý phải thực hiện toàn bộ nhóm công việc này. Nhiều đơn vị xử
lý vẫn có thể chia nhau các phép nhân $P_{ij}^{(k)}$ rồi cộng các tổng
cục bộ của cùng một hàng.

Có thể tiếp tục gom $r$ tác vụ hàng liên tiếp thành

$$
G_g^{(k)}
=
\left\{
T_i^{(k)}
\mid
gr\leq i<\min((g+1)r,n)
\right\}.
$$

Tham số $r$ là số hàng được gom vào cùng một nhóm. Giá trị phù hợp phụ
thuộc vào nền tảng triển khai và phải được xác định ở mục 4 hoặc bằng
thực nghiệm.

Đối với kiểm tra dừng, các giá trị $N_i^{(k)}$ có thể được tổng hợp theo
cấu trúc cây hoặc qua nhiều bước để tránh cộng tuần tự toàn bộ $n$ giá
trị. Phép cộng các tích trong một hàng và phép tính chuẩn dừng toàn cục
là hai phép tổng hợp khác nhau, nên cần được mô tả riêng.

### 3.4. Mapping — Ánh xạ

Ở mức PCAM, ánh xạ chỉ mô tả cách phân công các tác vụ cho những đơn vị
xử lý nói chung. Có ba cách:

1. **Một đơn vị xử lý cho một hàng:** đơn vị đó tự thực hiện toàn bộ
   phép cộng của $T_i^{(k)}$.
2. **Một nhóm đơn vị xử lý cho một hàng:** các đơn vị chia nhau các
   $P_{ij}^{(k)}$, sau đó cộng các tổng cục bộ để thực hiện
   $R_i^{(k)}$.
3. **Một nhóm đơn vị xử lý cho nhiều hàng:** nhóm dùng chung dữ liệu và
   tính nhiều phần tử nghiệm.

Với ma trận đặc, ánh xạ tĩnh theo các đoạn hàng liên tiếp là một lựa
chọn tự nhiên vì khối lượng các hàng gần bằng nhau. Tuy nhiên, PCAM
không chốt số đơn vị xử lý trong nhóm, số hàng trong nhóm hoặc cách lập
lịch thực tế.

Mọi cách ánh xạ phải bảo đảm:

- mỗi $x_i^{(k+1)}$ chỉ được ghi một lần bởi tác vụ hoặc nhóm tác vụ
  phụ trách hàng $i$;
- không dùng các giá trị mới của vòng $k+1$ trước khi toàn bộ vòng $k$
  hoàn thành;
- chỉ quyết định dừng sau khi đã tính xong chuẩn dừng.

### 3.5. Bảng tổng hợp PCAM

| Giai đoạn | Quyết định độc lập với phần cứng | Phần cần quyết định khi triển khai |
|---|---|---|
| P — Partitioning | Tách các phép nhân, cộng theo hàng, cập nhật từng phần tử và chia công việc kiểm tra dừng | Số tác vụ chạy thực tế và cách lưu dữ liệu |
| C — Communication | Các tác vụ cùng đọc nghiệm cũ, cộng các tích của từng hàng, đồng bộ giữa hai vòng và tính chuẩn dừng | Cách lưu, trao đổi và đồng bộ dữ liệu |
| A — Agglomeration | Gom các phép tính theo hàng; có thể tiếp tục gom nhiều hàng; không lưu mảng tích trung gian | Số hàng trong một nhóm và số đơn vị cùng xử lý |
| M — Mapping | Một đơn vị/hàng, một nhóm/hàng hoặc một nhóm/nhiều hàng | Loại đơn vị xử lý, kích thước nhóm và cách lập lịch |

### 3.6. Giả thuật toán song song độc lập với phần cứng

~~~text
Input: A, b, n, x0, STOP, Kmax, q
Output: x, iterations, status

x_current <- sao_chép(x0)
allocate x_next

check STOP(A, b, x_current)

for k = 1,...,Kmax:
    thực hiện song song với mỗi hàng i:
        tính p_ij = A[i,j] * x_current[j], j != i
        S_i <- cộng các p_ij của hàng i
        x_next[i] <- (b[i] - S_i) / A[i,i]

    chờ tất cả các hàng hoàn thành
    đổi vai trò của x_current và x_next

    if k mod q == 0 or k == Kmax:
        tính song song các giá trị cục bộ dùng cho chuẩn dừng
        stop_value <- tổng hợp các giá trị cục bộ
        if STOP(stop_value):
            return x_current, k, converged

return x_current, Kmax, max_iterations
~~~

Các dòng “thực hiện song song”, “chờ” và “tổng hợp” chỉ mô tả yêu cầu
của thuật toán. Mục 4 mới quy định cách triển khai các thao tác này.

### 3.7. Tổng công việc và đường tới hạn

Tổng công việc (work) của pha cập nhật trong một vòng là

$$
W=\Theta(n^2).
$$

Độ dài đường tới hạn (span) phụ thuộc vào mức gom nhóm và cách ánh xạ:

- nếu một tác vụ hàng cộng tuần tự, span của pha cập nhật là
  $\Theta(n)$;
- nếu các tích trong hàng được giảm bằng cây lý tưởng, span là
  $\Theta(\log n)$;
- tính chuẩn từ $n$ giá trị cục bộ có work $\Theta(n)$ và span cây lý
  tưởng $\Theta(\log n)$, chưa tính work $\Theta(n^2)$ để tính lại phần
  dư đầy đủ.

Những cận này không bao gồm chi phí bộ nhớ, truyền dữ liệu hoặc đồng bộ
của một kiến trúc cụ thể.

## 4. Các phương án triển khai trên GPU bằng CUDA

Mục này trình bày cách đưa thiết kế PCAM lên một GPU hỗ trợ CUDA. Đây là
các phương án để so sánh, không phải cấu hình đã được chứng minh tối ưu
[4, 6, 8].

### 4.1. Nguyên tắc chung

- Giữ $A$, $b$ và hai vector nghiệm trên GPU trong suốt quá trình lặp.
- Trong một vòng, các thread chỉ đọc <code>x_old</code> và ghi kết quả
  vào <code>x_new</code>.
- Sau mỗi vòng, đổi hai con trỏ thay vì sao chép toàn
  bộ vector.
- Phải có một điểm đồng bộ toàn cục giữa hai vòng. Nếu các kernel được
  đưa vào cùng một stream, thứ tự thực hiện trong stream bảo đảm kernel
  của vòng sau chỉ chạy sau kernel của vòng trước;
  <code>__syncthreads()</code> không thay thế được vì chỉ có phạm vi
  block [6].
- Tại vòng cần kiểm tra, dùng phép rút gọn (reduction) trên GPU để tính
  chuẩn dừng và chỉ truyền giá trị vô hướng cần thiết về CPU.
- Luôn kiểm tra tại $K_{\max}$, ghi rõ lý do dừng và không báo
  hội tụ chỉ vì đã chạy hết số vòng.

### 4.2. Phương án A — một thread cho một hàng

Thread có chỉ số toàn cục $i$ xử lý toàn bộ hàng $i$:

~~~cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= n) return;

double sum = 0;
for (int j = 0; j < n; ++j)
    if (j != i)
        sum += A(i,j) * x_old[j];

x_new[i] = (b[i] - sum) / A(i,i);
~~~

Với $B$ thread/block, số block là

$$
G=\left\lceil\frac{n}{B}\right\rceil.
$$

**Ưu điểm:** đơn giản, dễ đối chiếu CPU, không cần reduction giữa các
thread cho tổng hàng và mỗi thread ghi một đầu ra riêng.

**Hạn chế:** mỗi thread phải cộng tuần tự $\Theta(n)$ phần tử và toàn
grid chỉ có $n$ thread hữu ích. Nếu ma trận được lưu theo hàng
(row-major), tại cùng một giá trị $j$, các thread liên tiếp đọc những
địa chỉ cách xa nhau. Lưu theo cột (column-major) có thể phù hợp hơn với
cách ánh xạ này.

### 4.3. Phương án B — một warp cho một hàng

Một warp phụ trách hàng $i$. Lane $t$ tính tổng từng phần

$$
s_{i,t}
=
\sum_{\substack{j=t\\j<n}}^{\text{bước }w}
a_{ij}x_j^{(k)},
$$

với $w$ là kích thước warp. Các lane cộng các tổng cục bộ bằng phép
reduction trong warp; một lane ghi $x_i^{(k+1)}$.

~~~text
row <- global_warp_id
lane <- lane_id

partial <- 0
for j = lane, lane + warp_size, ... < n:
    if j != row:
        partial <- partial + A[row,j] * x_old[j]

sum <- warp_reduce_sum(partial)
if lane == 0:
    x_new[row] <- (b[row] - sum) / A[row,row]
~~~

**Ưu điểm:** khai thác song song trong hàng; phép reduction trong warp
không cần đồng bộ toàn block; với cách lưu theo hàng, các lane đọc các
phần tử liên tiếp trong cùng một hàng.

**Hạn chế:** cần cài đặt phép reduction và xử lý các lane vượt quá phạm
vi dữ liệu; hàng ngắn có thể không dùng hết warp; số warp trong mỗi
block và lượng thanh ghi sử dụng phải được đo.

### 4.4. Phương án C — một block cho một hàng

$B$ thread của một block chia các cột của hàng $i$, sau đó cộng $B$ tổng
cục bộ bằng shared memory, cooperative groups hoặc một hàm reduction.
Một thread ghi kết quả của hàng.

**Ưu điểm:** mức song song trong hàng lớn, phù hợp khi $n$ lớn hoặc số
hàng chưa đủ tạo nhiều tác vụ.

**Hạn chế:** mỗi hàng cần một block; phép reduction có nhiều bước đồng
bộ và chi phí này có thể lớn hơn phần thời gian tiết kiệm được. Những
thread không có dữ liệu hợp lệ vẫn phải tham gia các điểm đồng bộ với
giá trị trung hòa.

### 4.5. Phương án D — một block cho nhiều hàng

Một block xử lý $r$ hàng liên tiếp. Các thread phối hợp tính từng tổng
hàng và có thể dùng lại các đoạn của $x^{(k)}$ đã nạp vào shared memory.

Mẫu <code>jacobiCudaGraphs</code> của NVIDIA là một ví dụ: một block
(CTA) xử lý tám hàng, nhiều thread chia nhau các cột của mỗi hàng, warp
shuffle được dùng để cộng các tổng cục bộ và một nhóm thread ghi các giá
trị nghiệm. Mẫu này nhằm minh họa CUDA Graphs, không phải bằng chứng rằng
tám hàng/block là cấu hình tối ưu cho đồ án [8].

**Ưu điểm:** có thể dùng lại dữ liệu của nghiệm cũ và giảm chi phí tổ
chức thực thi khi một block xử lý nhiều hàng.

**Hạn chế:** phức tạp nhất; phụ thuộc dung lượng shared memory, số hàng
mỗi block, cách reduction và mẫu truy cập; cần kiểm tra kỹ các điểm đồng
bộ và số hàng còn dư ở block cuối.

### 4.6. Cách sắp xếp ma trận trong bộ nhớ

| Phương án | Mẫu truy cập chính | Cách lưu ban đầu nên khảo sát |
|---|---|---|
| Một thread/hàng | Các thread liên tiếp đọc cùng cột của các hàng liên tiếp | Lưu theo cột |
| Một warp/hàng | Các lane đọc các cột liên tiếp của cùng hàng | Lưu theo hàng |
| Một block/hàng | Các thread đọc các đoạn liên tiếp của cùng hàng | Lưu theo hàng |
| Một block/nhiều hàng | Đọc theo các khối hàng–cột | Lưu theo hàng hoặc theo khối |

Cách sắp xếp phù hợp chỉ tạo điều kiện cho truy cập gộp (coalesced).
Hiệu năng thực tế còn phụ thuộc cache, băng thông, mức sử dụng GPU
(occupancy) và chi phí reduction. Nếu đổi cách sắp xếp ma trận giữa các
biến thể, phải ghi chi phí chuyển đổi và xác định rõ chi phí này có nằm
trong thời gian so sánh hay không.

### 4.7. So sánh và đề xuất triển khai

| Phương án | Song song giữa các hàng | Song song trong một hàng | Cách phối hợp trong hàng | Mức độ phức tạp khi cài đặt |
|---|---:|---:|---|---|
| A. Thread/hàng | Có | Không | Không | Thấp |
| B. Warp/hàng | Có | Tối đa một warp | Reduction trong warp | Trung bình |
| C. Block/hàng | Có | Tối đa một block | Reduction và đồng bộ trong block | Cao |
| D. Block/nhiều hàng | Có | Có | Reduction, đồng bộ và dùng lại dữ liệu | Cao nhất |

Đề xuất tiến trình:

1. Cài đặt phương án A làm bản GPU cơ sở để kiểm chứng công thức, hai
   buffer, vòng chẵn/lẻ và đối chiếu với CPU.
2. Cài đặt phương án B làm ứng viên tối ưu chính cho ma trận đặc lưu
   theo hàng vì nó khai thác song song trong hàng và có phép reduction
   trong phạm vi warp.
3. Chỉ triển khai C hoặc D nếu kết quả đo thử cho thấy phương án hiện
   tại chưa tạo đủ công việc song song hoặc chưa sử dụng tốt băng thông,
   đồng thời thời gian đồ án cho phép.
4. Chốt phương án dùng trong benchmark chính sau khi đo trên GPU sẽ dùng
   cho thí nghiệm:
   <code>[NHÓM XÁC NHẬN SAU BENCHMARK THỬ]</code>.

Không dùng số thread/block, số hàng/block hoặc speedup từ tài liệu ngoài
làm kết quả của nhóm.

### 4.8. Điều khiển vòng lặp bằng CUDA

~~~text
Sao chép A, b và x0 lên GPU
x_old <- vector trên GPU chứa x0
cấp phát x_new

kiểm tra điều kiện dừng với nghiệm ban đầu

for k = 1,...,Kmax:
    chạy kernel Jacobi đã chọn
    kiểm tra lỗi khởi chạy
    đổi hai con trỏ x_old và x_new

    if k mod q == 0 or k == Kmax:
        chạy kernel tính phần dư hoặc độ chênh hai vòng
        stop_value <- thực hiện reduction để tính chuẩn
        sao chép chỉ số dừng và cờ lỗi về CPU
        chờ các dữ liệu cần thiết cho quyết định dừng

        if có lỗi thực thi hoặc kết quả NaN/Inf:
            return numerical_error
        if STOP(stop_value):
            return x_old, k, converged

chép nghiệm mới nhất về CPU
kiểm chứng độc lập bằng A và b ban đầu
return x_old, Kmax, max_iterations
~~~

Hoán đổi con trỏ có chi phí $\Theta(1)$ và không làm giảm dung lượng hai
buffer:

$$
M_{\mathrm{vectors}}=2ns,
$$

với $s$ là số byte mỗi phần tử. So sánh sao chép vector và đổi con trỏ
là một thí nghiệm riêng theo kế hoạch nhóm.

### 4.9. Chi phí tính toán của các phương án

Tổng công việc của mọi phương án vẫn là $\Theta(n^2)$ mỗi vòng. Nếu bỏ
qua chi phí truy cập bộ nhớ và khởi chạy kernel, đường tới hạn gần đúng
của phép tính một hàng là:

| Phương án | Span lý tưởng của một hàng |
|---|---:|
| Một thread/hàng | $\Theta(n)$ |
| Một warp/hàng | $\Theta(\lceil n/w\rceil+\log w)$ |
| Một block/hàng với $B$ thread | $\Theta(\lceil n/B\rceil+\log B)$ |

Đây chỉ là mô hình thuật toán. Jacobi trên ma trận đặc có thể bị giới
hạn bởi băng thông bộ nhớ. Chi phí reduction, mức sử dụng GPU và đồng bộ
có thể khiến một phương án có đường tới hạn lý thuyết ngắn hơn nhưng
thời gian chạy thực tế lại dài hơn.

## 5. Kiểm thử và thiết kế thực nghiệm

| Kiểm thử hoặc thí nghiệm | Mục đích |
|---|---|
| Hệ nhỏ có nghiệm biết trước; so sánh sau từng vòng | Xác minh công thức và đối chiếu CPU/GPU |
| Ma trận SPD chéo trội; ca SPD không hội tụ ngoài benchmark chính | Kiểm tra điều kiện áp dụng và giới hạn vòng |
| $n$ không chia hết kích thước nhóm; lane/thread không có dữ liệu | Kiểm tra điều kiện biên của từng ánh xạ |
| Số vòng chẵn/lẻ; nghiệm đầu đã đạt chuẩn | Kiểm tra vector chứa nghiệm cuối và trạng thái trả về |
| Phương án A so với B; C/D nếu triển khai | Đo đánh đổi giữa song song trong hàng và chi phí reduction |
| Lưu theo hàng so với lưu theo cột | Kiểm tra ảnh hưởng của cách sắp xếp ma trận |
| Sao chép vector so với đổi con trỏ | Đo thời gian và lưu lượng sao chép |
| Kiểm tra mỗi vòng so với mỗi $q$ vòng | Đo số vòng, reduction, thời gian CPU chờ và chất lượng nghiệm |
| Ít nhất 3 kích thước và 5 lượt/cấu hình | Báo median, độ phân tán, thời gian, speedup và chỉ số đã chốt |

Mọi biến thể phải dùng cùng $A,b,x^{(0)}$, kiểu số, tiêu chuẩn dừng,
lịch kiểm tra và phép kiểm chứng cuối. Báo riêng thời gian tổng và pha
giải; không dùng số thread đã khởi chạy làm số bộ xử lý khi tính
efficiency.

Ví dụ kiểm thử lý thuyết:

$$
A=
\begin{bmatrix}
4&1&1\\
1&5&1\\
1&1&6
\end{bmatrix},
\qquad
b=
\begin{bmatrix}
9\\14\\21
\end{bmatrix},
\qquad
x^\star=
\begin{bmatrix}
1\\2\\3
\end{bmatrix}.
$$

Với $x^{(0)}=0$,

$$
x^{(1)}
=
\left(\frac94,\frac{14}{5},\frac72\right)^T,
\qquad
x^{(2)}
=
\left(\frac{27}{40},\frac{33}{20},\frac{319}{120}\right)^T.
$$

Đây là giá trị suy ra từ công thức, chưa phải kết quả chạy chương trình.

## 6. Tài liệu tham khảo

[1] Barrett, R. và cộng sự. *Templates for the Solution of Linear
Systems: Building Blocks for Iterative Methods*. SIAM, 1994.
[Bản điện tử Netlib](https://www.netlib.org/templates/templates.pdf).
Mục 2.2.1 và Figure 2.1 dùng cho công thức, tính độc lập của cập nhật và
hai phiên bản nghiệm; mục 4.2 dùng cho tiêu chuẩn dừng; mục 4.4 dùng cho
các phép toán song song tổng quát.

[2] Zhang, Z., Miao, Q., & Wang, Y. (2009). *CUDA-Based Jacobi’s
Iterative Method*. International Forum on Computer Science-Technology
and Applications, 259–262.
[DOI](https://doi.org/10.1109/IFCSTA.2009.68). Danh mục của nhóm hiện
mới xác minh được thông tin xuất bản và tóm tắt công khai; không dùng
nguồn này để khẳng định chi tiết ánh xạ thread khi chưa có toàn văn.

[3] Slide môn Tính toán song song, <code>Bai 3_2(1).pdf</code>, mục
5.3–5.6: phân hoạch, giao tiếp, gộp và ánh xạ. Đây là căn cứ phương
pháp luận PCAM của học phần.

[4] Sørensen, H. H. B. (2012). *High-Performance Matrix-Vector
Multiplication on the GPU*. Euro-Par 2012.
[PDF](https://gpulab.compute.dtu.dk/papers/Sorensen2012_Euro-Par.pdf).
Mục 3.1–3.2 dùng để đối chiếu các mức phân chia công việc của phép nhân
ma trận--vector.

[5] Foster, I. (1995). *Designing and Building Parallel Programs*.
Addison-Wesley, Chương 2.
[Bản điện tử](https://edoras.sdsu.edu/~mthomas/docs/foster/Foster_Designing_and_Building_Parallel_Programs.pdf).

[6] NVIDIA. *CUDA Programming Guide*:
[Writing SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)
và
[Asynchronous Execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html).
Dùng cho tổ chức thực thi, phạm vi đồng bộ và thứ tự công việc trong
stream.

[7] Fujimoto, N. (2008). *Faster Matrix-Vector Multiplication on
GeForce 8800GTX*. IEEE IPDPS, LSPP Workshop.
[PDF](https://www.nvidia.com/docs/IO/47905/fujimoto_lspp2008.pdf).
Dùng để tham khảo cách giữ dữ liệu trên GPU qua nhiều vòng lặp và đánh
đổi của phép nhân ma trận--vector.

[8] NVIDIA. *jacobiCudaGraphs*, CUDA Samples, snapshot tại commit
<code>0ec046d</code>.
[Mã nguồn](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/jacobiCudaGraphs).
Dùng như một ví dụ block xử lý nhiều hàng và phối hợp nhiều thread trong
mỗi hàng; mục tiêu chính của mẫu là minh họa CUDA Graphs.
