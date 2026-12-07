# THIẾT KẾ SONG SONG PHƯƠNG PHÁP BLOCKED CHOLESKY

**Đề tài:** Giải hệ phương trình tuyến tính song song trên GPU  
**Trạng thái:** Bản đề xuất thiết kế kỹ thuật — cần nhóm rà soát, chưa cài đặt CUDA và chưa benchmark.

Phạm vi là Right-Looking Blocked Cholesky cho hệ đại số $Ax=b$, với ma
trận thực, đặc, đối xứng xác định dương (SPD), lưu trữ tường minh và một
vế phải. Đây là phương pháp trực tiếp, khác với Jacobi và Conjugate
Gradient (CG). Bộ dữ liệu chính vẫn phải đáp ứng điều kiện hội tụ Jacobi
để so sánh cả ba phương pháp trên cùng bài toán.

Tài liệu tách hai lớp thiết kế, thống nhất với tài liệu Jacobi của nhóm:

1. Mục 3 áp dụng PCAM ở mức thuật toán: phân hoạch, giao tiếp, gộp và
   ánh xạ tới các đơn vị xử lý nói chung, không chốt phần cứng,
   môi trường lập trình hay cách cấp phát bộ nhớ cụ thể.
2. Mục 4 trình bày các phương án triển khai thiết kế đó trên GPU bằng
   CUDA. Các tham số và phương án tối ưu là đề xuất cần kiểm chứng.

## 1. Cơ sở lý thuyết

### 1.1. Phát biểu bài toán

Cho $A=(a_{ij})\in\mathbb R^{n\times n}$, $b\in\mathbb R^n$, $n\ge1$.
Giả sử $A$ là SPD, nghĩa là

$$
A=A^T,\qquad v^TAv>0\quad\forall v\in\mathbb R^n\setminus\{0\}.
$$

Cần tìm vector $x\in\mathbb R^n$ thỏa mãn $Ax=b$.
Theo định lý Cholesky, tồn tại duy nhất ma trận tam giác dưới $L$ có
đường chéo dương sao cho [1, mục 3; 3]

$$
A=LL^T.
$$

Khi đó, giải hệ ban đầu bằng ba pha:

$$
A\longrightarrow L,\qquad Ly=b,\qquad L^Tx=y.
$$

Không cần tạo nghịch đảo của $A$ hoặc $L$, cũng không cần tạo một ma
trận chuyển vị riêng. Phương pháp không sử dụng nghiệm khởi tạo,
$K_{\max}$ hoặc tiêu chuẩn dừng lặp. Kiểm chứng nghiệm sau khi giải là
một công việc riêng.

### 1.2. Công thức Cholesky và phân tích theo khối

Từ đẳng thức $A=LL^T$, với $i\ge j$, ta có

$$
a_{ij}=\sum_{r=1}^{j}l_{ir}l_{jr}.
$$

Tách phần tử đường chéo và dưới đường chéo:

$$
l_{jj}=\sqrt{a_{jj}-\sum_{r=1}^{j-1}l_{jr}^2},
\qquad
l_{ij}=\frac{a_{ij}-\sum_{r=1}^{j-1}l_{ir}l_{jr}}{l_{jj}},\quad i>j.
$$

Đây là dạng Cholesky không chia khối (unblocked). Một dạng tương đương
là cập nhật cột và ma trận còn lại (right-looking). Đặt $C=A$ ban đầu.
Tại pivot $p$, thực hiện

$$
\begin{aligned}
C_{pp}&\leftarrow\sqrt{C_{pp}},\\
C_{ip}&\leftarrow C_{ip}/C_{pp}, &&i>p,\\
C_{ij}&\leftarrow C_{ij}-C_{ip}C_{jp}, &&i\ge j>p.
\end{aligned}
$$

Cách viết này chỉ cần phần tam giác dưới của $C$. Sau mỗi pivot, cột đã
phân tích không còn bị cập nhật. Nó cũng là cơ sở để nhận diện các tác
vụ nguyên thủy ở mục 3.1.

**Phân tích theo khối.** Xét phân hoạch tại một bước:

$$
A=\begin{bmatrix}A_{11}&A_{21}^T\\
A_{21}&A_{22}\end{bmatrix},\qquad
L=\begin{bmatrix}L_{11}&0\\
L_{21}&L_{22}\end{bmatrix}.
$$

Nhân hai nhân tử và đối chiếu từng khối:

$$
\begin{aligned}
A_{11}&=L_{11}L_{11}^T,\\
A_{21}&=L_{21}L_{11}^T,\\
A_{22}&=L_{21}L_{21}^T+L_{22}L_{22}^T.
\end{aligned}
$$

Do đó, thực hiện lần lượt:

- **POTRF:** $L_{11}=\mathrm{chol}(A_{11})$. Có thể dùng phép
  phân tích không chia khối (POTF2) bên trong khối đường chéo.
- **TRSM:** giải $L_{21}L_{11}^T=A_{21}$, tức
  $L_{21}=A_{21}L_{11}^{-T}$. Không tạo nghịch đảo; từng hàng của panel
  là một vế phải của hệ tam giác dưới $L_{11}$ sau khi chuyển vị.
- **Trailing update:** $S_{22}=A_{22}-L_{21}L_{21}^T$, rồi tiếp tục
  phân tích $S_{22}$. Khi chia phần còn lại thành các tile, dùng cập
  nhật đối xứng kiểu SYRK trên tile đường chéo và kiểu GEMM trên tile
  ngoài đường chéo.

POTRF, TRSM, SYRK và GEMM ở đây là tên loại phép toán đại số tuyến tính,
chưa hàm ý gọi một thư viện cụ thể. Cấu trúc này tương ứng với [1,
Algorithm 2, PDF tr.4] và [2, Algorithm 1, tr.41].

| Biến thể | Thời điểm áp dụng đóng góp từ panel | Đặc điểm |
|---|---|---|
| Left-looking | Tích lũy đóng góp của các panel trước vào panel đang xét | Có thể tăng tính địa phương, hoãn cập nhật các tile xa |
| Right-looking | Cập nhật ngay phần ma trận còn lại sau mỗi panel | Nhiều phần tử và tile đích độc lập trong pha cập nhật |

Cả hai biến thể cho cùng nhân tử duy nhất trong số học chính xác; thứ
tự phép tính dấu phẩy động và hiệu năng có thể khác. Nhóm giữ biến
thể right-looking làm đề xuất chính vì cấu trúc phụ thuộc rõ ràng, thuận
lợi cho việc phân tích PCAM và kiểm thử từng pha. Không khẳng định biến
thể này luôn nhanh hơn left-looking [1, mục 3.2 và 4.1].

Lưu ý khi đọc nguồn: [2, tr.41] mô tả nhân tử POTF2 bằng từ *unit, lower
triangular*, nhưng nhân tử Cholesky chuẩn có đường chéo dương, không
nhất thiết bằng 1. Biểu thức TRSM in ở [1, Algorithm 2] thiếu dấu chuyển
vị khi hiểu theo quy ước tam giác dưới. Tài liệu này dùng công thức suy
ra từ $A=LL^T$ ở trên; [3] xác nhận quy ước nhân tử.

### 1.3. Điều kiện áp dụng và tính đúng đắn

Vì $A$ SPD nên khối chính $A_{11}$ SPD. Phần bù Schur

$$
S_{22}=A_{22}-A_{21}A_{11}^{-1}A_{21}^T=A_{22}-L_{21}L_{21}^T
$$

cũng SPD. Thật vậy, với $u\ne0$, đặt

$$
v=\begin{bmatrix}-A_{11}^{-1}A_{21}^Tu\\
u\end{bmatrix}.
$$

Khi đó $u^TS_{22}u=v^TAv>0$. Lặp lại lập luận cho các khối tiếp theo
bảo đảm mọi pivot dương trong số học chính xác. Nhân tử thu được là
Cholesky duy nhất do điều kiện đường chéo dương.

Trong số học dấu phẩy động, phải kiểm tra đầu vào hữu hạn, đối xứng
(theo dung sai thống nhất) và kiểm tra pivot hữu hạn, dương. Ma trận
gần suy biến vẫn có thể gặp lỗi do làm tròn. Không thay pivot âm bằng
trị tuyệt đối hoặc tự thêm đường chéo vì sẽ thay đổi bài toán. SPD không
đồng nghĩa với chéo trội; SPD đủ cho Cholesky và CG cổ điển nhưng không
đủ cho Jacobi cổ điển.

Sau phân tích, giải tiến rồi giải lùi:

$$
y_i=\frac{b_i-\sum_{j=1}^{i-1}l_{ij}y_j}{l_{ii}},
\qquad i=1,\ldots,n.
$$

$$
x_i=\frac{y_i-\sum_{j=i+1}^{n}l_{ji}x_j}{l_{ii}},
\qquad i=n,\ldots,1.
$$

Vì $L$ khả nghịch, nghiệm hai hệ tam giác thỏa mãn $LL^Tx=b$, tức
$Ax=b$. Thành công của phân tích và giải không thay thế được kiểm chứng
phần dư và sai số nghiệm trong số học hữu hạn.

### 1.4. Thuật toán tuần tự và độ phức tạp

Từ đây mã giả sử dụng chỉ số 0-based, cận phải không bao gồm. $B$ là
kích thước khối thuật toán, không phải vector $b$. Đặt
$m=\lceil n/B\rceil$, $I_k=[kB,\min((k+1)B,n))$. $C$ là bản sao làm việc
của $A$, $z$ là bản sao của $b$. Hàm `POTF2_serial` thực hiện công thức
cập nhật pivot ở mục 1.2, chỉ ghi tam giác dưới.

~~~text
Input: A, b, n, B
Output: x, status

kiểm tra đầu vào và B > 0
C <- sao_chép(A)
z <- sao_chép(b)

for s = 0, B, 2B, ... < n:
    e <- min(s+B,n)
    POTF2_serial(C[s:e,s:e])
    if pivot không hợp lệ hoặc có lỗi số học:
        return failure

    for i = e,...,n-1:
        for j = s,...,e-1:
            v <- C[i,j]
            for l = s,...,j-1:
                v <- v - C[i,l]*C[j,l]
            C[i,j] <- v/C[j,j]

    for j = e,...,n-1:
        for i = j,...,n-1:
            sum <- 0
            for l = s,...,e-1:
                sum <- sum + C[i,l]*C[j,l]
            C[i,j] <- C[i,j]-sum

# Giải tiến tại chỗ
for i = 0,...,n-1:
    z[i] <- (z[i]-sum(C[i,j]*z[j], j < i))/C[i,i]

# Giải lùi tại chỗ
for i = n-1,...,0:
    z[i] <- (z[i]-sum(C[j,i]*z[j], j > i))/C[i,i]

if có lỗi số học hoặc z chứa NaN/Inf:
    return numerical_error
return z, success
~~~

Đối chứng chính đề xuất là bản CPU một luồng của cùng biến thể blocked.
Có thể tuần tự hóa cả cách giải tam giác theo khối ở mục 3.6 nếu muốn
so sánh cùng cấu trúc phép toán. Nếu dùng unblocked hoặc thư viện tối ưu
làm đối chứng bổ sung, phải ghi rõ thuật toán và số luồng.

| Công việc | Chi phí |
|---|---:|
| Phân tích Cholesky | $n^3/3+O(n^2)$ FLOP |
| Giải tiến | $\Theta(n^2)$ |
| Giải lùi | $\Theta(n^2)$ |
| Toàn bộ bộ giải, một vế phải | $\Theta(n^3)$ |
| Lưu ma trận đặc | $\Theta(n^2)$ |
| Vector làm việc | $\Theta(n)$ |

Công thức FLOP tính nhân và cộng riêng, chỉ dùng cho factorization.
Kiểm chứng phần dư cần thêm $\Theta(n^2)$ work; tái tạo toàn bộ $LL^T$
để kiểm tra nhân tử có thể tốn $\Theta(n^3)$ work và phải đo riêng.

## 2. Phân tích khả năng song song hóa

### 2.1. Phụ thuộc dữ liệu

Phân hoạch ma trận thành $m\times m$ tile logic. Ký hiệu $A_{ij}$ là tile
ban đầu, còn $C_{ij}^{(k)}$ là tile chưa phân tích ở đầu bước $k$, đã
nhận đầy đủ đóng góp của các panel trước đó:

$$
C_{ij}^{(k)}=A_{ij}-\sum_{r=1}^{k-1}L_{ir}L_{jr}^T,
\qquad i\geq j\geq k.
$$

Tại bước $k$, các tác vụ đại số tuyến tính có dạng:

| Tác vụ | Đọc | Ghi / đầu ra |
|---|---|---|
| $P_k$ (POTRF) | $C_{kk}^{(k)}$ | $L_{kk}$ |
| $T_{ik}$ (TRSM), $i>k$ | $C_{ik}^{(k)},L_{kk}$ | $L_{ik}$ |
| $S_{ik}$ (SYRK), $i>k$ | $C_{ii}^{(k)},L_{ik}$ | $C_{ii}^{(k+1)}=C_{ii}^{(k)}-L_{ik}L_{ik}^T$ |
| $G_{ijk}$ (GEMM), $i>j>k$ | $C_{ij}^{(k)},L_{ik},L_{jk}$ | $C_{ij}^{(k+1)}=C_{ij}^{(k)}-L_{ik}L_{jk}^T$ |

Các phụ thuộc chính:

- **RAW (Read After Write):** $T_{ik}$ phải chờ $P_k$; $S_{ik}$ chờ
  $T_{ik}$; $G_{ijk}$ chờ cả $T_{ik}$ và $T_{jk}$.
- **RAW/WAW (Write After Write):** cùng một tile đích được cập nhật ở
  nhiều bước $k$, do đó phải sử dụng đúng phiên bản trước và không ghi
  đè đồng thời. Nếu tích lũy riêng các đóng góp thì cần phép tổng hợp
  tương ứng, không phải bỏ qua phụ thuộc.
- **WAR (Write After Read):** nếu ghi đè vùng dữ liệu, các lần đọc dữ
  liệu cũ phải kết thúc trước khi tái sử dụng vùng đó. Trong thiết kế
  này, panel đã phân tích được giữ nguyên để các tác vụ sau đọc.

Ví dụ với 3×3 tile (chỉ số 1-based trong hình):

~~~mermaid
flowchart TD
    P1["POTRF 11"] --> T21["TRSM 21"]
    P1 --> T31["TRSM 31"]
    T21 --> S22["SYRK 22 - k=1"]
    T21 --> G32["GEMM 32 - k=1"]
    T31 --> G32
    T31 --> S33["SYRK 33 - k=1"]
    S22 --> P2["POTRF 22"]
    P2 --> T32["TRSM 32"]
    G32 --> T32
    T32 --> S332["SYRK 33 - k=2"]
    S33 --> S332
    S332 --> P3["POTRF 33"]
~~~

DAG (Directed Acyclic Graph) trên được suy ra từ Algorithm 1 của [2];
không sao chép Figure 6 vì hình đó là DAG của QR. Chẳng hạn $P_2$ có
thể bắt đầu sau $S_{22}$ mà không cần đợi $S_{33}$; $T_{32}$ phải đợi cả
$P_2$ và $G_{32}$. Lịch theo pha sẽ có thêm điểm chờ so với DAG tối thiểu.

Hai phép giải tam giác cũng có phụ thuộc theo hướng tiến/lùi. Với giải
tiến, cần có $y_j$ trước khi sử dụng nó ở các hàng $i>j$; giải lùi cần
$x_j$ trước các hàng $i<j$. Sau khi một đoạn nghiệm đã sẵn sàng, những
phép cập nhật vế phải chưa giải có thể thực hiện đồng thời.

### 2.2. Các cấp độ song song

| Cấp độ | Khả năng song song | Ràng buộc |
|---|---|---|
| Giữa các bước phân tích | Có thể chồng lấp một số tác vụ theo DAG | Không được phân tích tile chưa đủ đóng góp |
| Bên trong khối đường chéo | Chia cột và cập nhật phần còn lại sau khi có pivot | Các pivot phụ thuộc tuần tự |
| Giữa các hàng hoặc tile của panel | Song song trực tiếp | Cùng cần nhân tử đường chéo |
| Bên trong phép giải một hàng panel | Các tích có thể tổng hợp song song | Các ẩn của hệ tam giác vẫn phụ thuộc |
| Giữa các tile cập nhật | Song song trực tiếp khi đầu vào đã sẵn sàng | Không ghi đồng thời cùng một tile đích |
| Bên trong tile cập nhật | Song song theo phần tử đầu ra hoặc theo các tích trong tổng | Phải tổng hợp đúng mọi đóng góp |
| Giải hai hệ tam giác | Song song các cập nhật ngoài đoạn đang giải | Thứ tự đoạn nghiệm theo tiến/lùi |

Nguồn song song lớn nhất khi $B\ll n$ là trailing update, do có nhiều
phần tử đầu ra và nhiều tile đích độc lập. Các pha phân tích đường
chéo và giải tam giác tạo đường phụ thuộc dài. Đây là kết luận từ cấu
trúc toán học, không phải kết quả đo hiệu năng [1, mục 3.1; 2, mục 3.1].

## 3. Thiết kế PCAM độc lập với phần cứng

Mục này chỉ mô tả tác vụ, dữ liệu, quan hệ giao tiếp, mức chia nhỏ công
việc và nguyên tắc phân công cho các đơn vị xử lý nói chung. Chưa chọn
công nghệ lập trình, kích thước nhóm thực thi hoặc cơ chế bộ nhớ vật lý. Cách tổ chức
bốn bước dựa trên slide môn học [5] và phương pháp luận Foster [6].

### 3.1. Partitioning — Phân hoạch

**Phân hoạch chức năng:** Tách bộ giải thành phân tích nhân tử, giải
$Ly=b$, giải $L^Tx=y$ và kiểm chứng. Các pha có quan hệ phụ thuộc theo
thứ tự đó; phân hoạch chức năng không đồng nghĩa chạy đồng thời.

**Phân hoạch miền dữ liệu:** Bắt đầu từ miền chỉ số của tam giác dưới
và vector vế phải. Chưa gán tác vụ cho một đơn vị xử lý cụ thể.

Với phép phân tích, xét dạng cập nhật từng pivot $p$ ở mục 1.2. Các tác
vụ nguyên thủy là:

$$
\begin{aligned}
D_p &: \quad l_{pp}=\sqrt{c_{pp}^{(p)}},\\
V_{ip} &: \quad l_{ip}=c_{ip}^{(p)}/l_{pp}, && i>p,\\
M_{ijp} &: \quad w_{ijp}=l_{ip}l_{jp}, && i\ge j>p,\\
U_{ijp} &: \quad c_{ij}^{(p+1)}=c_{ij}^{(p)}-w_{ijp}, && i\ge j>p.
\end{aligned}
$$

Ở đây $c_{ij}^{(p)}$ là phần tử chưa phân tích đã nhận đóng góp từ các
pivot trước $p$. $D_p$ chỉ được tạo đầu ra nếu pivot hợp lệ. Với chỉ
số $p=0,\ldots,n-1$, đặt $r=n-p-1$:

| Tác vụ | Số lượng tại pivot $p$ | Đầu ra |
|---|---:|---|
| $D_p$ | 1 | Phần tử đường chéo |
| $V_{ip}$ | $r$ | Phần tử cột nhân tử |
| $M_{ijp}$ | $r(r+1)/2$ | Tích thành phần |
| $U_{ijp}$ | $r(r+1)/2$ | Phần tử ma trận cập nhật |

Đây là một phân hoạch mịn theo phép toán. Các tích có thể tồn tại như
đầu ra logic mà không bắt buộc lưu thành một mảng trung gian. Tổng số
công việc của phân tích là $\Theta(n^3)$.

**Phân hoạch cho giải tam giác.** Đặt $z=b$ cho giải tiến hoặc $z=y$ cho
giải lùi. Tại pivot $p$, tác vụ $F_p$ hoặc $H_p$ tính nghiệm thành phần
$z_p/l_{pp}$. Sau đó các tác vụ cập nhật độc lập có dạng

$$
F_{ip}^{\mathrm{upd}}:\quad
z_i\leftarrow z_i-l_{ip}z_p,
\qquad i>p\quad\text{(tiến)}.
$$

$$
H_{ip}^{\mathrm{upd}}:\quad
z_i\leftarrow z_i-l_{pi}z_p,
\qquad i<p\quad\text{(lùi)}.
$$

Mỗi phép giải có $n$ tác vụ pivot và $n(n-1)/2$ tác vụ cập nhật.
Nếu kiểm chứng nghiệm, tách thêm các tích $a_{ij}x_j$, tổng theo hàng,
phần dư $r_i=b_i-\sum_j a_{ij}x_j$ và phép tổng hợp chuẩn. Không nhập
công việc kiểm chứng này vào thuật toán tìm nhân tử.

### 3.2. Communication — Giao tiếp

Giao tiếp ở mức PCAM là quan hệ cung cấp dữ liệu và phối hợp tác vụ.
Không giả định dữ liệu được truyền bằng một cơ chế vật lý nào.

| Dữ liệu | Nguồn | Nơi sử dụng |
|---|---|---|
| $c_{pp}^{(p)}$ | Cập nhật của các pivot trước | $D_p$ |
| $l_{pp}$ | $D_p$ | Mọi $V_{ip}$ cùng pivot |
| $l_{ip},l_{jp}$ | $V_{ip},V_{jp}$ | Các $M_{ijp}$ liên quan |
| $w_{ijp}$ | $M_{ijp}$ | $U_{ijp}$ |
| $c_{ij}^{(p+1)}$ | $U_{ijp}$ | Tác vụ cần phiên bản tiếp theo của phần tử đó |
| Giá trị nghiệm thành phần đã giải | Tác vụ pivot của hệ tam giác | Các tác vụ cập nhật vế phải chưa giải |
| Giá trị phần dư cục bộ | Tác vụ kiểm chứng | Phép tổng hợp chuẩn toàn hệ |

Giao tiếp có dạng một-đến-nhiều khi giá trị pivot hoặc một đoạn nhân tử
được sử dụng bởi nhiều tác vụ; dạng nhiều-đến-một khi tổng hợp các tích
cho một phần tử đầu ra. Trong phân hoạch mịn, việc cập nhật cùng một
phần tử ở các pivot kế tiếp là phụ thuộc nối tiếp; các vị trí đích khác
nhau không cần trao đổi kết quả mới với nhau.

Điều kiện đồng bộ logic:

1. Pivot phải nhận đầy đủ cập nhật cần thiết trước khi được tính.
2. Phép chia cột chỉ bắt đầu khi pivot hợp lệ đã sẵn sàng.
3. Phép nhân và cập nhật đợi các phần tử cột liên quan.
4. Không ghi đè một phần tử đang được tác vụ khác đọc; mỗi phiên bản
   cập nhật có đúng một tác vụ hoặc một nhóm tác vụ chịu trách nhiệm.
5. Khi giải tam giác, vế phải của pivot kế tiếp phải nhận đủ đóng góp
   từ các nghiệm đã giải; chỉ thực hiện pha sau khi có dữ liệu cần thiết.

DAG ở mục 2.1 biểu diễn phụ thuộc ở mức đã gộp theo tile. Có thể đặt
điểm chờ sau từng pha để bảo đảm các phụ thuộc, hoặc lập
lịch chỉ chờ đúng các tác vụ tiền nhiệm. Ranh giới toàn cục là một lựa
chọn đơn giản, không phải phụ thuộc tối thiểu của thuật toán.

### 3.3. Agglomeration — Gộp

**Gộp theo panel.** Nếu xử lý từng pivot riêng biệt, phần chưa phân tích
phải được cập nhật nhiều lần bằng các tích ngoài (cập nhật hạng 1). Gom
$B$ pivot liên tiếp thành một panel và tích lũy đóng góp:

$$
\sum_{p\in I_k}l_{:p}l_{:p}^T=L_{:,k}L_{:,k}^T.
$$

Trong đẳng thức trên, $L_{:,k}$ biểu thị các hàng đang cập nhật của
panel $k$, không phải cột vô hướng thứ $k$. Các pivot bên trong khối
vẫn phải được xử lý theo đúng phụ thuộc. Chỉ hoãn cập nhật đối với
phần ma trận không cần ngay để giải panel.

Với $m=\lceil n/B\rceil$, đặt $I_k=[kB,\min((k+1)B,n))$,
$h_k=|I_k|$. Tile $C_{ij}$ có kích thước $h_i\times h_j$. Có
$m(m+1)/2$ tile logic trong tam giác dưới. Khi $n$ không chia hết $B$,
các tile biên có kích thước thực nhỏ hơn $B$.

$$
\begin{aligned}
P_k &: L_{kk}=\mathrm{chol}(C_{kk}^{(k)}),\\
T_{ik} &: L_{ik}L_{kk}^T=C_{ik}^{(k)}, &&i>k,\\
S_{ik} &: C_{ii}^{(k+1)}=C_{ii}^{(k)}-L_{ik}L_{ik}^T, &&i>k,\\
G_{ijk} &: C_{ij}^{(k+1)}=C_{ij}^{(k)}-L_{ik}L_{jk}^T, &&i>j>k.
\end{aligned}
$$

Trong tile đường chéo, các phép $D_p,V_{ip},M_{ijp},U_{ijp}$ được gộp
thành $P_k$; các phép giải các hàng panel được gộp thành $T_{ik}$. Các
tích và cập nhật từ $h_k$ cột thuộc cùng một tile đích được gộp thành
$S_{ik}$ hoặc $G_{ijk}$, thay vì tạo các cập nhật riêng rẽ cho từng cột.
Ví dụ với một phần tử $(u,v)$ thuộc phần còn lại:

$$
C_{uv}\leftarrow C_{uv}-\sum_{p\in I_k}L_{up}L_{vp}.
$$

Mỗi tổng có thể cộng dồn cục bộ hoặc phân chia thành các tổng từng phần
rồi tổng hợp. Không bắt buộc một đơn vị xử lý thực hiện cả tile. Không
cần lưu tất cả các tích trung gian $w_{uvp}$.

Tại bước $k$ (0-based), với $r=m-k-1$:

| Tác vụ đã gộp | Số lượng | Công việc mỗi tác vụ, tile đủ $B\times B$ |
|---|---:|---:|
| POTRF | 1 | $\Theta(B^3)$ |
| TRSM | $r$ | $\Theta(B^3)$ |
| SYRK | $r$ | $\Theta(B^3)$ |
| GEMM | $r(r-1)/2$ | $\Theta(B^3)$ |

Lợi ích của gộp là tăng tính địa phương, tăng tỷ lệ tính toán trên dữ
liệu đã tiếp nhận và giảm số kết quả trung gian phải trao đổi. Đánh đổi:
$B$ lớn làm giảm số nhóm tác vụ và tăng work cục bộ; $B$ nhỏ tạo nhiều
tác vụ nhưng tăng chi phí tổ chức và giao tiếp. Các tile con có thể
được chia tiếp để khai thác nhiều đơn vị xử lý trong cùng một nhóm.
Không ấn định $B$ tại mức thiết kế trừu tượng.

**Gộp trong giải tam giác.** Với một đoạn chỉ số $I=I_k$, giải hệ tam
giác đường chéo rồi tích lũy đóng góp của cả đoạn vào phần chưa giải $R$:

$$
\begin{array}{ll}
\text{Giải tiến:}& L_{II}y_I=z_I,\quad z_R\leftarrow z_R-L_{RI}y_I,\\
\text{Giải lùi:}& L_{II}^Tx_I=z_I,\quad z_R\leftarrow z_R-L_{IR}^Tx_I.
\end{array}
$$

Trong giải tiến $R$ gồm các chỉ số sau $I$; trong giải lùi $R$ gồm các
chỉ số trước $I$. Sau khi giải đoạn, ghi nghiệm đoạn vào $z_I$. Phép
cập nhật từng phần tử ngoài đoạn độc lập, tổng trong một hàng có thể
tính cục bộ. Hai pha dùng lại một vector làm việc; cách cấp phát vật lý
và bố trí vùng nhớ thuộc mục 4.

### 3.4. Mapping — Ánh xạ

Gọi $p$ là số đơn vị xử lý được giả định trong mô hình. Ánh xạ mô tả
cách phân công các nhóm công việc ở mục 3.3, chưa chốt loại đơn vị xử
lý sẽ dùng khi triển khai.

| Nhóm công việc | Phương án phân công có thể sử dụng | Đánh đổi |
|---|---|---|
| $P_k$ | Một đơn vị xử lý toàn bộ hoặc một nhóm phối hợp theo pivot | Chuỗi pivot vẫn tồn tại; nhiều đơn vị giảm work cục bộ nhưng tăng phối hợp |
| $T_{ik}$ | Mỗi đơn vị phụ trách một hàng, hoặc một nhóm phụ trách nhiều hàng | Các hàng độc lập; bên trong hàng có phép giải tam giác |
| $S_{ik},G_{ijk}$ | Một đơn vị/tile, một nhóm/tile hoặc chia theo các phần tử đầu ra | Chia nhỏ công việc làm tăng mức song song; gộp giúp tái sử dụng dữ liệu |
| Giải đoạn tam giác | Một đơn vị hoặc nhóm phối hợp giải từng đoạn | Thứ tự pivot không đổi |
| Cập nhật vector chưa giải | Phân công theo đoạn hoặc theo phần tử | Số tác vụ giảm dần khi gần cuối pha |

Một cách ánh xạ tĩnh minh họa: đánh số các tile đích hợp lệ của mỗi
pha cập nhật bằng $t=0,\ldots,N_k-1$ theo thứ tự cột rồi hàng. Gán tile
$t$ cho đơn vị có chỉ số $t\bmod p$. Với tile đồng kích thước, số tile
trên mỗi đơn vị chênh lệch nhiều nhất một. Đây không bảo đảm cân bằng
thời gian tuyệt đối do tile đường chéo chỉ cập nhật nửa dưới, tile biên
nhỏ hơn và số công việc giảm theo $k$.

Có hai cách lập lịch ở mức thuật toán:

- **Theo pha, ánh xạ tĩnh:** phân tích tile đường chéo, hoàn thành các
  phép giải panel, hoàn thành các cập nhật còn lại rồi sang bước sau.
  Đơn giản để kiểm chứng, nhưng một số đơn vị phải chờ.
- **Theo DAG, ánh xạ động:** phân công tác vụ đã đủ dữ liệu cho đơn vị
  đang rảnh, ưu tiên tác vụ mở khóa các bước tiếp theo. Có thể giảm thời
  gian chờ nhưng cần quản lý phụ thuộc, hàng đợi và chi phí lập lịch.

Đề xuất dùng lịch theo pha làm bản cơ sở; lịch DAG là hướng cải tiến.
Mọi cách ánh xạ phải bảo đảm mỗi đầu ra chỉ do một tác vụ hoặc một nhóm
ghi, nhận đủ đóng góp trước khi được sử dụng và không làm thay đổi đẳng
thức $A=LL^T$.

### 3.5. Bảng tổng hợp PCAM

| Giai đoạn | Quyết định độc lập với phần cứng | Phần cần quyết định khi triển khai |
|---|---|---|
| P — Partitioning | Phân rã chức năng; các tác vụ pivot, chia cột, nhân, cập nhật và giải tam giác | Số tác vụ chạy thực tế, cách biểu diễn dữ liệu |
| C — Communication | Dòng dữ liệu pivot/panel; phụ thuộc RAW, WAW, WAR; tổng hợp và điều kiện sẵn sàng | Cơ chế trao đổi và đồng bộ thực tế |
| A — Agglomeration | Gom pivot thành panel, cập nhật hạng 1 thành cập nhật hạng $k$, gộp theo tile và đoạn nghiệm | Kích thước nhóm, cách chia tiếp, lưu kết quả trung gian |
| M — Mapping | Phân công theo hàng/tile/phần tử; lịch theo pha hoặc DAG; cân bằng tải | Loại đơn vị xử lý, số đơn vị, cấu hình và cách lập lịch |

### 3.6. Giả thuật toán song song độc lập với phần cứng

~~~text
Input: A, b, n, B
Output: x, status

C <- sao_chép(A); z <- sao_chép(b)
chia miền chỉ số thành m đoạn I[0],...,I[m-1]

# Phân tích right-looking theo pha
for k = 0,...,m-1:
    P_k: phân tích C[k,k] thành L[k,k]
    nếu lỗi: return failure

    thực hiện song song với mỗi i > k:
        T_ik: giải L[i,k]*L[k,k]^T = C[i,k]
        ghi L[i,k] vào C[i,k]
    chờ các tác vụ giải panel hoàn thành

    thực hiện song song với mỗi i >= j > k:
        C[i,j] <- C[i,j] - L[i,k]*L[j,k]^T
        nếu i == j: chỉ cập nhật tam giác dưới
    chờ các tác vụ cập nhật hoàn thành

# Giải tiến theo đoạn
for k = 0,...,m-1:
    I <- I[k]; R <- các chỉ số sau I
    giải L[I,I]*y_I = z[I]
    z[I] <- y_I
    thực hiện song song với mỗi i thuộc R:
        z[i] <- z[i] - sum(L[i,j]*z[j], j thuộc I)
    chờ các tác vụ cập nhật hoàn thành

# Giải lùi theo đoạn
for k = m-1,...,0:
    I <- I[k]; R <- các chỉ số trước I
    giải L[I,I]^T*x_I = z[I]
    z[I] <- x_I
    thực hiện song song với mỗi i thuộc R:
        z[i] <- z[i] - sum(L[j,i]*z[j], j thuộc I)
    chờ các tác vụ cập nhật hoàn thành

kiểm tra lỗi số học và trả về z, status
~~~

Ký hiệu `C[k,k]` trong pha phân tích chỉ tile, `z[I]` chỉ đoạn vector.
Các dòng `thực hiện song song` và `chờ` là yêu cầu logic, không chỉ
định cách thực thi. Lịch theo pha ở trên là một thứ tự tô-pô hợp lệ
của DAG. Đổi sang lịch DAG phải giữ đúng các phụ thuộc tối thiểu.

Bất biến của phân tích: tại đầu bước $k$ mọi tile chưa giải thỏa mãn
$C_{ij}^{(k)}=A_{ij}-\sum_{r<k}L_{ir}L_{jr}^T$. Sau khi giải panel và
trừ đóng góp của nó, bất biến được duy trì ở bước $k+1$. Với hai phép
giải tam giác, vế phải chưa giải luôn đã trừ đầy đủ đóng góp của các
đoạn nghiệm trước đó. Suy ra kết quả cuối thỏa mãn $Ax=b$ trong số học
chính xác.

### 3.7. Tổng công việc và đường tới hạn

Giả sử $n=mB$ để đơn giản hóa số lượng. Các tile dư chỉ làm thay đổi
kích thước tác vụ, không làm thay đổi lập luận phụ thuộc.

| Tác vụ | Tổng số tác vụ logic |
|---|---:|
| POTRF | $m$ |
| TRSM | $m(m-1)/2$ |
| SYRK | $m(m-1)/2$ |
| GEMM | $m(m-1)(m-2)/6$ |

Kết quả do tổng theo $r=m-k-1$; không đồng nhất số tác vụ với số phép
nhân hoặc số lần gọi hàm. Work tổng của phân tích:

$$
W=\Theta(n^3).
$$

POTRF có tổng work $\Theta(mB^3)=\Theta(nB^2)$; TRSM có work
$\Theta(m(m-1)B^3)$, bằng $\Theta(n^2B)$ khi $m\ge2$; phần update có
work $\Theta(B^3\sum_{r=0}^{m-1}r(r+1)/2)$, bằng $\Theta(n^3)$ khi
$m\ge2$ với tile đều. Khi $B\ll n$, trailing update chiếm phần lớn
work. Khi $m=1$ thì không có TRSM và trailing update.

Đường tới hạn (span) phụ thuộc mô hình tính toán:

- Phân hoạch mịn theo cập nhật hạng 1 ở mục 3.1: nếu có số đơn vị lý tưởng đủ
  lớn, mỗi phép toán vô hướng có chi phí hằng và bỏ qua chi phí giao
  tiếp, mỗi pivot gồm số tầng hằng; chuỗi $n$ pivot cho
  $T_\infty=\Theta(n)$.
- DAG tile nếu mỗi tác vụ tile được quy ước chi phí 1: có
  $\Theta(m)$ tầng phụ thuộc tới hạn. Đây chỉ là độ sâu DAG, không phải
  thời gian thực hiện một tile.
- Với lịch theo pha, gọi $s_P(B),s_T(B),s_U(B)$ là span cục bộ của từng
  loại công việc; span phân tích được mô hình hóa bởi
  $O(m[s_P(B)+s_T(B)+s_U(B)])$. Pha cuối không có T/U. Nếu hợp tác
  theo pivot trong POTRF và TRSM, và cộng dồn một tổng update theo cây,
  trong mô hình lý tưởng các span lần lượt là $\Theta(B)$,
  $\Theta(B)$ và $\Theta(\log(B+1))$. Nếu một đơn vị thực hiện một hàng
  TRSM bằng thế tiến có cộng tuần tự, span cục bộ thành $\Theta(B^2)$.
- Mỗi phép giải tam giác có work $\Theta(n^2)$ và span lý tưởng
  $\Theta(n)$ theo cập nhật pivot; phân đoạn không loại bỏ chuỗi phụ
  thuộc của các pivot.

Với $p$ đơn vị xử lý lý tưởng, $T_p\ge\max(W/p,T_\infty)$. Các cận
trên không bao gồm chi phí trao đổi, bộ nhớ hay điều khiển trên nền tảng
cụ thể. Không suy ra speedup thực nghiệm chỉ từ số đơn vị logic.

## 4. Các phương án triển khai trên GPU bằng CUDA

Mục này quy định cách triển khai thiết kế PCAM trên một GPU hỗ trợ
CUDA. Các phép toán trong mục 3 giữ nguyên. Bản cơ sở sử dụng các
kernel tự viết, một stream, lịch theo pha; thư viện và tối ưu nâng cao
chỉ là các phương án đối chứng hoặc mở rộng [1, 4, 7].

### 4.1. Nguyên tắc chung

- Giữ ma trận làm việc `C` và vector `z` trên GPU trong suốt ba pha
  phân tích, giải tiến và giải lùi; lưu $A,b$ gốc trên CPU để kiểm
  chứng và khôi phục đầu vào trước mỗi lượt chạy.
- Nhân tử $L$ ghi đè lên tam giác dưới của `C`. Tam giác trên có thể
  chứa dữ liệu cũ, tuyệt đối không đọc nó như nhân tử.
- Dùng $B$ cho kích thước khối thuật toán, $T$ cho cạnh tile con trong
  phép cập nhật và $H$ cho số thread của các kernel một chiều. Đây là
  ba tham số độc lập; tile toán học không phải CUDA thread block.
- Các kernel có phụ thuộc được đưa vào cùng CUDA stream. Thứ tự trong
  stream bảo đảm dữ liệu của pha trước sẵn sàng cho pha sau;
  `__syncthreads()` chỉ đồng bộ trong phạm vi một block [4].
- Kiểm tra lỗi API, lỗi khởi chạy, lỗi thực thi và dữ liệu không hữu
  hạn. Bản cơ sở kiểm tra trạng thái của POTRF trên CPU sau mỗi panel.
  Cần phân biệt lỗi phân tích, lỗi số học và lỗi runtime.
- Không chuyển các panel về CPU để phân tích. CPU vẫn cấp phát,
  điều khiển và kiểm tra trạng thái; GPU-only ở đây nói về nơi thực
  hiện các phép tính của bộ giải, không loại bỏ vai trò điều khiển.

### 4.2. Phân tích tile đường chéo — POTRF

**Phương án A1 — một thread cho một tile.** Một thread thực hiện tuần
tự công thức pivot trong tile đường chéo. Đây là bản đơn giản để kiểm
tra tính đúng đắn của các pha còn lại; không phải ứng viên tối ưu vì
chỉ một thread có công việc và work cục bộ là $\Theta(B^3)$.

**Phương án A2 — một block phối hợp phân tích một tile.** Các thread
cùng nạp tam giác dưới của tile vào shared memory. Với mỗi pivot, một
thread tính đường chéo; các thread chia nhau các phần tử cột và các
phần tử đích của phép cập nhật. Các barrier bảo đảm thứ tự của ba pha.

Gọi $h=e-s$ là kích thước thực của tile hiện tại, với $[s,e)$ là miền
chỉ số. Dùng block một chiều gồm $H_d$ thread; mỗi thread xử lý các
chỉ số tuyến tính cách nhau $H_d$ để bao phủ toàn bộ tile.

~~~text
Kernel POTRF(C, s, e, info):
    h <- e-s
    cấp phát shared S[h,h], shared bad
    các thread nạp S[i,j] = C[s+i,s+j] với 0 <= j <= i < h
    thread 0: bad <- 0
    block_barrier()

    for p = 0,...,h-1:
        thread 0:
            if S[p,p] không hữu hạn:
                bad <- numerical_error; info <- -(s+p+1)
            else if S[p,p] <= 0:
                bad <- factorization_failed; info <- s+p+1
            else:
                S[p,p] <- sqrt(S[p,p])
        block_barrier()
        if bad != 0: return     # mọi thread cùng đi qua nhánh này

        các thread chia nhau i = p+1,...,h-1:
            S[i,p] <- S[i,p]/S[p,p]
        block_barrier()

        các thread chia nhau (i,j) với p < j <= i < h:
            S[i,j] <- S[i,j]-S[i,p]*S[j,p]
        block_barrier()

    các thread ghi S[i,j] vào C[s+i,s+j], j <= i
~~~

`info` được khởi tạo về 0 trước phân tích. Có thể dùng phép kiểm tra
hữu hạn phân cấp để phát hiện lỗi ngoài pivot; không được coi `info=0`
là bằng chứng nghiệm cuối đạt dung sai. Mọi thread, kể cả thread không
có phần tử hợp lệ trong một pha, đều phải đến barrier. Không dùng điều
kiện thoát phụ thuộc chỉ số riêng của thread trước barrier.

Dung lượng shared memory cho cách nạp toàn bộ tile (chưa tính biến phụ
và padding) là $B^2s_{\rm bytes}$. Một block chỉ cư trú trên một SM,
nên pha này không khai thác toàn bộ GPU; cần đo thời gian riêng.

**Phương án A3 — inner blocking hoặc recursive POTRF.** Chia tile lớn
thành các khối con để giảm lượng dữ liệu phải giữ đồng thời trong bộ
nhớ nhanh; có thể kết hợp fusion hoặc prefetch. Haidar và cộng sự [1,
mục 4.2–4.4, Figure 9–11] khảo sát các kỹ thuật này. Nhóm chưa cần tái
hiện vì độ khó cao hơn; chỉ xem xét nếu POTRF chi phối thời gian hoặc
cấu hình $B$ lớn không vừa tài nguyên.

### 4.3. Giải panel — TRSM

Gọi $R=n-e$ là số hàng còn lại, $h=e-s$. Với hàng $i\ge e$, cần giải
hệ tam giác dưới tương đương với $L_{i,k}L_{kk}^T=C_{i,k}^{(k)}$.

**Phương án B1 — một thread cho một hàng của panel.** Mỗi thread tự
thế tiến qua $h$ cột. Với $H$ thread/block, số block là
$\lceil R/H\rceil$ nếu $R>0$.

~~~text
Kernel TRSM(C, s, e, n):
    i <- e + blockIdx.x*blockDim.x + threadIdx.x
    if i >= n: return

    for j = s,...,e-1:
        v <- C[i,j]
        for l = s,...,j-1:
            v <- v - C[i,l]*C[j,l]
        C[i,j] <- v/C[j,j]
~~~

Mỗi hàng chỉ do một thread ghi. $L_{kk}$ được đọc nhưng không sửa. Các
hàng độc lập, nên không cần đồng bộ giữa các thread cho phép tính này.
Work mỗi hàng là $\Theta(h^2)$; hàng ở các tile biên vẫn dùng đúng
$h$ cột của panel, không truy cập dữ liệu ngoài biên.

**Phương án B2 — một nhóm thread cho một hàng.** Mỗi nhóm tính các
đóng góp theo cột của phép thế tiến bằng tổng từng phần, rồi reduction
trước khi tính phần tử mới. Có thể dùng một warp/hàng nếu $h$ đủ lớn;
phải giữ thứ tự thế tiến, không song song hóa các ẩn phụ thuộc như
những đầu ra độc lập. Phương án này giảm độ dài phép tổng nhưng thêm
reduction ở từng pivot; chưa chắc có lợi với panel nhỏ.

Một lựa chọn khác là `cublasDtrsm` (FP64) cho cả panel, với side=right,
uplo=lower, trans=T và diag=non-unit. Chỉ sử dụng nếu nhóm cho phép
thư viện và ghi rõ phạm vi đối chứng [7].

### 4.4. Cập nhật phần ma trận còn lại — SYRK/GEMM

Cần tính các phần tử trong tam giác dưới còn lại:

$$
C_{ij}\leftarrow C_{ij}-\sum_{l=s}^{e-1}C_{il}C_{jl},
\qquad e\le j\le i<n.
$$

Đây là phép cập nhật hạng $h$ của cả panel. Các tile đường chéo và
ngoài đường chéo có cùng công thức phần tử; chỉ phạm vi kết quả khác
nhau. Không cần tách hai kernel riêng nếu dùng kernel tổng quát.

**Phương án C1 — một thread cho một phần tử đầu ra, không tiling trong
shared memory.** Dùng grid 2D, `threadIdx.x` tương ứng hàng, `threadIdx.y`
tương ứng cột, với block $T\times T$ thread. Mỗi thread tính một tổng
cục bộ dài $h$. Chỉ ghi khi $i,j<n$ và $i\ge j$.

~~~text
Kernel UpdateSimple(C, s, e, n):
    i <- e+blockIdx.x*blockDim.x+threadIdx.x
    j <- e+blockIdx.y*blockDim.y+threadIdx.y
    if i>=n or j>=n or i<j: return
    sum <- 0
    for l = s,...,e-1:
        sum <- sum+C[i,l]*C[j,l]
    C[i,j] <- C[i,j]-sum
~~~

Đây là bản dễ đối chiếu với CPU. Nhược điểm là nhiều thread có thể
đọc lặp cùng dữ liệu panel từ global memory (cache có thể giảm bớt
lưu lượng thực). Không có barrier trong kernel này.

**Phương án C2 — cập nhật theo tile dùng shared memory.** Mỗi CUDA block
phụ trách một tile con $T\times T$ của kết quả, không bắt buộc bằng
tile thuật toán kích thước $B$. Mỗi thread tính một phần tử đầu ra,
các thread phối hợp nạp hai đoạn panel con kích thước $T\times T$ rồi
tái sử dụng chúng cho nhiều tích.

~~~text
Kernel UpdateTiled(C, s, e, n, T):
    tx <- threadIdx.x; ty <- threadIdx.y
    ib <- e+blockIdx.x*T; jb <- e+blockIdx.y*T
    i <- ib+tx; j <- jb+ty
    shared P[T,T], Q[T,T]
    acc <- 0

    for q = s, s+T, ... < e:
        l <- q+ty
        # cả P và Q đều được nạp với tx chạy theo hàng panel
        P[tx,ty] <- C[ib+tx,l] nếu ib+tx<n và l<e, ngược lại 0
        Q[tx,ty] <- C[jb+tx,l] nếu jb+tx<n và l<e, ngược lại 0
        block_barrier()

        for t = 0,...,T-1:
            acc <- acc+P[tx,t]*Q[ty,t]
        block_barrier()

    if i<n and j<n and i>=j:
        C[i,j] <- C[i,j]-acc
~~~

Với $g=\lceil R/T\rceil$, grid có kích thước $(g,g)$ khi $R>0$.
Có thể bỏ qua block có `blockIdx.x < blockIdx.y` (nằm hoàn toàn trên
đường chéo); điều kiện bỏ qua phải giống nhau cho mọi thread trong
block. Các thread ở phần biên vẫn nạp số 0 và tham gia barrier. Không
thoát riêng lẻ vì $i<j$ trước khi các barrier hoàn thành.

Với mỗi bước nạp, một block đọc tối đa $2T^2$ phần tử panel để thực hiện
khoảng $T^3$ phép nhân–cộng ở tile con đầy đủ. So với việc mỗi đầu ra
tự nạp hai toán hạng, việc chia sẻ có thể giảm lượt đọc dữ liệu lặp.
Đây là phân tích truy cập ở mức kernel, không phải lượng DRAM đo được.
Chi phí đổi lại là hai barrier mỗi đoạn và dung lượng shared memory
khoảng $2T^2s_{\rm bytes}$ (chưa tính padding).

**Phương án C3 — dùng BLAS.** Có thể đối chứng bằng `cublasDsyrk` cho
phần tam giác dưới của ma trận còn lại hoặc dùng `cublasDgemm` cho
các tile ngoài đường chéo. Thiết lập hệ số $\alpha=-1,\beta=1$ và toán
hạng chuyển vị đúng. Không cần tạo ma trận chuyển vị riêng. Đây là
phương án thư viện cho cùng phép cập nhật, không phải một bộ giải khác.
Nếu tự viết toàn bộ kernel là yêu cầu bắt buộc thì C3 chỉ dùng để kiểm
chứng/so sánh khi được phép. Không dùng một lời gọi cuSOLVER cho toàn
bộ bộ giải thay cho phần thiết kế PCAM của nhóm.

### 4.5. Giải tiến và giải lùi

Dùng một vector làm việc `z` chứa $b$, sau giải tiến chứa $y$ và sau
giải lùi chứa $x$. Các đoạn $[s,e)$ theo thứ tự tăng dần khi giải tiến
và giảm dần khi giải lùi. Mỗi đoạn gồm một kernel giải đường chéo và
một kernel cập nhật các phần tử chưa giải (nếu còn).

**DiagSolve — một block cho một đoạn.** Với $h=e-s$, mỗi thread xử lý
một hoặc nhiều chỉ số $t\in[0,h)$ theo stride số thread của block.
Dùng shared vector $v$ để giữ vế phải đoạn.

~~~text
Kernel DiagSolve(C, z, s, e, direction):
    h <- e-s
    các thread nạp v[t] <- z[s+t] với t<h
    block_barrier()

    for p theo thứ tự 0,...,h-1 (forward)
                      hoặc h-1,...,0 (backward):
        thread 0:
            v[p] <- v[p]/C[s+p,s+p]
        block_barrier()
        nếu forward:
            các thread chia nhau t > p, t<h:
                v[t] <- v[t]-C[s+t,s+p]*v[p]
        nếu backward:
            các thread chia nhau 0 <= t < p:
                v[t] <- v[t]-C[s+p,s+t]*v[p]
        block_barrier()

    các thread ghi z[s+t] <- v[t] với t<h
~~~

Tất cả thread đều tham gia barrier. Nhân tử không bị sửa. Với giải lùi
chỉ đọc `C[s+p,s+t]` (tam giác dưới) để lấy phần tử chuyển vị cần thiết.

**VectorUpdate — một thread cho một phần tử vế phải chưa giải.**

~~~text
Kernel VectorUpdate(C, z, s, e, n, direction):
    u <- blockIdx.x*blockDim.x+threadIdx.x
    if forward:
        i <- e+u
        if i>=n: return
        sum <- sum(C[i,j]*z[j], j=s,...,e-1)
    else:
        i <- u
        if i>=s: return
        sum <- sum(C[j,i]*z[j], j=s,...,e-1)
    z[i] <- z[i]-sum
~~~

Số block lần lượt là $\lceil(n-e)/H\rceil$ hoặc $\lceil s/H\rceil$,
chỉ khởi chạy khi số hàng cần cập nhật dương. Các thread đọc đoạn đã giải
và ghi những vị trí riêng bên ngoài đoạn; không cần atomic operation.
Đề xuất tổ chức giải hai hệ tam giác theo khối, không coi việc phân tích
$A=LL^T$ là đã tìm được nghiệm.

### 4.6. Cách sắp xếp ma trận trong bộ nhớ

Đề xuất bản cơ sở lưu theo cột (column-major), với chỉ số 0-based:

$$
\mathrm{index}(i,j)=j\,ld+i,\qquad ld\ge n.
$$

Dùng kiểu chỉ số đủ rộng cho phép nhân $j\,ld$. Ma trận vẫn cấp phát
$ld\cdot n$ phần tử dù chỉ tính toán phần tam giác dưới; không nhầm
với packed triangular storage.

| Pha | Mẫu truy cập | Lựa chọn và hạn chế |
|---|---|---|
| POTRF | Nạp/ghi tile, cập nhật trong shared memory | Nạp hợp tác theo cột, điều chỉnh padding nếu có bank conflict |
| TRSM một thread/hàng | Các thread liên tiếp đọc cùng cột ở các hàng liên tiếp | Column-major tạo điều kiện coalescing |
| UpdateSimple | Các thread liên tiếp theo hàng đọc các phần tử panel liên tiếp; một toán hạng có thể được nhiều thread đọc chung | Column-major phù hợp với ánh xạ đã nêu |
| UpdateTiled | Hai panel con được nạp với `tx` chạy theo hàng | Column-major; truy cập shared memory cần được đo |
| Forward VectorUpdate | Các thread đọc cùng cột ở các hàng khác nhau | Thuận lợi cho column-major |
| Backward VectorUpdate | Các thread đọc các cột khác nhau của cùng hàng | Có thể truy cập cách quãng trong column-major |

Một cách tối ưu giải lùi là nạp các tile chuyển vị vào bộ nhớ nhanh,
hoặc khảo sát ánh xạ khác; chưa cần tạo toàn bộ $L^T$ riêng. Không dùng
đẳng thức $a_{ij}=a_{ji}$ để đổi chỉ số nhân tử vì sau phân tích $L$
không còn đối xứng. Nếu chuyển đổi cách lưu từ dữ liệu chung của nhóm,
phải ghi rõ chi phí và phạm vi đo. Coalescing là điều kiện thuận lợi,
không tự bảo đảm tốc độ hay occupancy [4].

### 4.7. So sánh và đề xuất triển khai

| Phương án | POTRF | TRSM | Trailing update | Đặc điểm |
|---|---|---|---|---|
| Bản kiểm chứng | A1 | B1 | C1 | Dễ dò từng phép tính, hiệu năng có thể thấp |
| Bản GPU cơ sở đề xuất | A2 | B1 | C2 | Khai thác nhiều cấp song song, dùng shared memory |
| Bản khảo sát update | A2 | B1 | C1 so với C2 | Giữ các pha khác cố định để đo hiệu quả tiling |
| Đối chứng thư viện (nếu được phép) | A2 hoặc POTRF thư viện có ghi rõ | TRSM thư viện | C3 | Đo hiệu năng của các building block, không thay thế bản tự viết |
| Tối ưu nâng cao | A3 | B2 hoặc thư viện | C2/C3, lookahead | Tăng độ phức tạp, cần profiling và kiểm tra phụ thuộc |

Đề xuất tiến trình:

1. Cài đặt tuần tự và bản kiểm chứng đơn giản; đối chiếu nhân tử và
   nghiệm theo từng pha, bao gồm tile dư.
2. Chuyển sang A2 và C2 sau khi các phép tính cơ bản đúng. Đo C1/C2 với
   cùng $B,H$, dữ liệu và kiểu số.
3. Khảo sát $B\in\{16,32,64\}$, $T\in\{8,16\}$, $H\in\{128,256\}$,
   $H_d$ phù hợp. Chỉ chạy cấu hình hợp lệ với GPU đã chọn; các giá trị
   trên là điểm xuất phát, không phải cấu hình tối ưu đã xác nhận.
4. Chỉ dùng lookahead hoặc recursive POTRF nếu số liệu cho thấy pha
   tới hạn là nút thắt và thời gian đồ án cho phép. [1, mục 4.5,
   Figure 12–13] dùng nhiều stream để chồng lấp phân tích tile tiếp
   theo với cập nhật phần còn lại. Nếu vận dụng, phải có sự kiện phụ
   thuộc đúng cho từng tile, không chỉ bỏ barrier hoặc đổi stream.

[1] là nguồn chính về thiết kế GPU-only; [2] cung cấp cấu trúc tác vụ
và lập lịch DAG nhưng thực nghiệm trên multicore CPU. Không sử dụng
kết quả phần cứng của hai bài báo như kết quả benchmark của nhóm.
Trong [1, mục 4.1–4.5], kích thước panel tốt phụ thuộc GPU và kernel;
không sao chép trực tiếp $nb=512$ hoặc $ib=16$ vào thiết kế này.

Backend, chính sách thư viện và cấu hình benchmark chính vẫn là
`[NHÓM XÁC NHẬN SAU BENCHMARK THỬ]`.

### 4.8. Điều khiển quá trình giải bằng CUDA

~~~text
Input: A,b,n,B,T,H,Hd
Output: x,status

kiểm tra đầu vào, cấu hình, dung lượng bộ nhớ và giới hạn thiết bị
cấp phát C,z,info; sao chép A,b; đặt info=0
chọn một CUDA stream S

for s=0,B,2B,... < n:
    e <- min(s+B,n)
    chạy POTRF(C,s,e,info) trên S
    sao chép info về CPU, chờ S; kiểm tra lỗi thực thi
    if info != 0: dọn tài nguyên và trả về trạng thái lỗi
    if e<n:
        chạy TRSM(C,s,e,n) trên S
        chạy UpdateTiled(C,s,e,n,T) trên S

for k=0,...,m-1:
    s <- k*B; e <- min(s+B,n)
    chạy DiagSolve(C,z,s,e,forward) trên S
    if e<n: chạy VectorUpdate(C,z,s,e,n,forward) trên S

for k=m-1,...,0:
    s <- k*B; e <- min(s+B,n)
    chạy DiagSolve(C,z,s,e,backward) trên S
    if s>0: chạy VectorUpdate(C,z,s,e,n,backward) trên S

sao chép z về CPU, chờ S và kiểm tra lỗi
kiểm tra tính hữu hạn của x và các dữ liệu cần thiết
kiểm chứng nghiệm bằng A,b gốc (ngoài thời gian giải)
giải phóng tài nguyên và trả về x,status
~~~

Kiểm tra trạng thái khởi chạy ngay sau mỗi lần gọi. Các lỗi bất đồng bộ
phải được kiểm tra tại điểm chờ. Phép kiểm chứng cuối cần phát hiện
NaN/Inf cả trong phần dư; nếu kiểm tra nhân tử hoặc cờ lỗi bổ sung,
phải ghi rõ chi phí. Mã giả không thay thế mã CUDA đã biên dịch.

### 4.9. Chi phí tính toán và đồng bộ

Với $m=\lceil n/B\rceil$, sử dụng một kernel cho mỗi POTRF, TRSM,
cập nhật phần ma trận còn lại, giải đoạn và cập nhật vector, số lần
khởi chạy là:

| Pha | Số lần khởi chạy |
|---|---:|
| Factorization | $m+2(m-1)=3m-2$ |
| Forward solve | $m+(m-1)=2m-1$ |
| Backward solve | $2m-1$ |
| Tổng | $7m-4$ |

Chưa tính bước chuẩn bị, kiểm tra bổ sung, đo đạc hoặc kernel nội bộ của
thư viện. Số lần khởi chạy không phải số CUDA block hoặc số tác vụ.
Bản cơ sở có $m$ lần CPU chờ `info` sau POTRF và một lần chờ nghiệm
cuối; có thể có thêm đồng bộ phục vụ đo thời gian. POTRF có khoảng ba
barrier mỗi pivot; tiled update có hai barrier mỗi đoạn nạp; DiagSolve
có hai barrier mỗi pivot (chưa tính lần nạp đầu).

| Thành phần | Work cục bộ / hạn chế chính |
|---|---|
| POTRF | $\Theta(h^3)$ work; chuỗi $h$ pivot; chỉ một block |
| TRSM B1 | $\Theta(h^2)$ work tuần tự mỗi hàng; số hàng giảm dần |
| Update C1/C2 | $\Theta(h)$ phép tính mỗi phần tử đích; C2 tăng khả năng tái sử dụng nhưng thêm barrier |
| Giải đoạn | $\Theta(h^2)$ work; chuỗi $h$ pivot |
| VectorUpdate | $\Theta(h)$ work mỗi phần tử; số phần tử giảm dần |

Không dùng span của mô hình lý tưởng ở mục 3.7 làm thời gian GPU thực.
Occupancy, bandwidth, số SM, chi phí khởi chạy, chi phí đồng bộ và tile
biên đều có thể ảnh hưởng thời gian.

Bộ nhớ thiết bị cơ sở là khoảng
$s_{\rm bytes}(ld\,n+n)$ byte, cộng trạng thái, workspace và dữ liệu
kiểm chứng nếu có. Với FP64, $B=64$ cần 32 KiB cho tile POTRF;
$T=16$ cần 256 thread/block và khoảng 4 KiB cho hai tile con của phép
cập nhật.
Đây chỉ là ước tính tài nguyên, chưa tính padding/biến phụ; cần kiểm
tra giới hạn shared memory, thread/block và register của GPU thực.

## 5. Kiểm thử và thiết kế thực nghiệm

Cholesky là bộ giải trực tiếp. Không báo số vòng hội tụ như Jacobi và
CG; số panel chỉ là số bước phân tích. So sánh chất lượng nghiệm bằng
cùng chuẩn và dung sai đã chốt cho cả nhóm.

Đặt $\hat x$ là nghiệm tính được và $x^\star$ là nghiệm tham chiếu.
Các chỉ số đề xuất là

$$
R_{\rm rel}=\frac{\|b-A\hat x\|_\nu}{\|b\|_\nu},\qquad
E_{\rm rel}=\frac{\|\hat x-x^\star\|_\nu}{\|x^\star\|_\nu},\qquad
F_{\rm rel}=\frac{\|A-LL^T\|_F}{\|A\|_F}.
$$

Nếu mẫu số bằng 0 thì dùng chuẩn tuyệt đối tương ứng. Chuẩn $\nu$ và
dung sai `[NHÓM XÁC NHẬN]`. Sai số nhân tử dùng cho kiểm thử, không
nhất thiết tính ở mỗi lượt benchmark vì có chi phí bậc ba. Phần dư
nhỏ không luôn bảo đảm sai số nghiệm nhỏ khi ma trận có số điều kiện
lớn. Tất cả phép kiểm chứng phải dùng $A,b$ gốc, không dùng vùng đã bị
ghi đè thành $L$.

| Kiểm thử hoặc thí nghiệm | Mục đích |
|---|---|
| $n=1$, hệ nhỏ biết nghiệm và nhân tử | Đối chiếu công thức, trạng thái pivot và kết quả từng pha |
| $n$ không chia hết cho $B$ hoặc $T$; $B>n$ | Kiểm tra tile dư, thread dư, cận chỉ số |
| SPD chéo trội, SPD tổng quát | Dữ liệu chung và ca riêng của Cholesky |
| Ma trận đối xứng không SPD, pivot bằng 0/âm; NaN/Inf | Kiểm tra lỗi và không tự sửa bài toán |
| A1/A2, C1/C2, CPU/GPU | So sánh nhân tử và nghiệm, không yêu cầu giống từng bit |
| Compute Sanitizer nếu hỗ trợ | Kiểm tra truy cập ngoài biên, race shared memory và barrier |
| Quét $B$ với $T,H,H_d$ cố định | Đánh giá đánh đổi số panel, chi phí POTRF và update |
| Quét $T$ riêng với $B$ cố định | Đánh giá ảnh hưởng của tile con và khả năng tái sử dụng dữ liệu |
| Phân tích thời gian POTRF/TRSM/update và hai phép giải | Xác định pha tới hạn thực tế |
| Ít nhất 3 kích thước, 5 lượt/cấu hình | Median, độ phân tán, speedup theo kế hoạch |

Ví dụ kiểm thử lý thuyết (với $n=4,B=2$):

$$
A=\begin{bmatrix}
16&4&4&4\\
4&17&5&5\\
4&5&18&6\\
4&5&6&19
\end{bmatrix},\qquad
b=\begin{bmatrix}
52\\
73\\
92\\
108
\end{bmatrix}.
$$

Bước đầu:

$$
L_{11}=\begin{bmatrix}4&0\\
1&4
\end{bmatrix},
\qquad
L_{21}=\begin{bmatrix}
1&1\\
1&1
\end{bmatrix},
\qquad
S_{22}=
\begin{bmatrix}
16&4\\
4&17
\end{bmatrix}.
$$

Do đó $L_{22}=L_{11}$ và

$$
L=
\begin{bmatrix}
4&0&0&0\\
1&4&0&0\\
1&1&4&0\\
1&1&1&4
\end{bmatrix},
\qquad y=(13,15,16,16)^T,\qquad x^\star=(1,2,3,4)^T.
$$

Đây là giá trị tính tay dùng để kiểm thử, không phải số liệu tốc độ.

**Kịch bản kiểm tra logic cần tái lập.** Có thể mô phỏng tuần tự bằng
FP64 với đúng công thức POTRF, TRSM, UpdateSimple/UpdateTiled và
DiagSolve/VectorUpdate. Dùng seed cố định, sinh $A=RR^T+nI$, sinh nghiệm
tham chiếu rồi tính $b=Ax^\star$. Một bộ kiểm tra đề xuất dùng
$n\in\{1,3,4,7,17,33\}$, $B\in\{1,2,4,8,16,64\}$ và ba cách cập nhật
(C1, C2 với $T=3$, C2 với $T=4$), tổng cộng 108 tổ hợp. Có thể đặt tam
giác trên của vùng làm việc thành NaN để phát hiện việc đọc nhầm phần
không chứa nhân tử.

Kho hiện chưa chứa mã hoặc bản ghi chạy dùng để tái lập bộ kiểm tra
trên. Vì vậy, tài liệu không coi các số liệu mô phỏng do AI báo trước
đây là kết quả đã được nhóm xác nhận. Khi nhóm chạy lại, cần lưu mã,
seed, lệnh chạy và kết quả của phần dư, sai số nhân tử, sai số nghiệm,
ca đối xứng không SPD và ví dụ $4\times4$. Mô phỏng tuần tự cũng không
thay thế việc kiểm tra race condition, đồng bộ, truy cập bộ nhớ và hiệu
năng của mã CUDA.

**Quy tắc thực nghiệm:** dùng cùng ma trận, vế phải, kiểu số, nghiệm
tham chiếu và phép kiểm chứng với các bộ giải khác. Ghi CPU/GPU, RAM,
VRAM, OS, compiler, flags, thư viện và số luồng CPU. Warm-up riêng;
khôi phục dữ liệu gốc mỗi lượt. Đo wall-clock tổng, thời gian chuẩn bị
và truyền dữ liệu, factorization, forward, backward; dùng CUDA events
hoặc profiling phù hợp cho các pha GPU, ghi rõ phạm vi và không cộng
trùng thời gian. Tách thời gian kiểm chứng/ghi log theo kế hoạch chung.
Báo median và min–max hoặc IQR, lưu cả trạng thái các lượt lỗi. Chỉ
so sánh speedup khi phạm vi thời gian và chất lượng nghiệm tương đương.
Không lấy số thread/block làm $p$ trong $E_p=S_p/p$; cách đánh giá
hiệu quả theo tài nguyên vẫn cần nhóm chốt. Có thể báo GFLOP/s của
factorization theo $(n^3/3)/T_{\rm factor}$ với đổi đơn vị thích hợp.

Các quyết định còn mở: kiểu số, cách lưu chung, $B,T,H,H_d$, chính sách
thư viện, cấu hình thiết bị, dung sai, bộ dữ liệu và phạm vi đo.

## 6. Tài liệu tham khảo

[1] Haidar, A., Abdelfatah, A., Tomov, S., & Dongarra, J. (2017).
*High-performance Cholesky factorization for GPU-only execution*.
ACM GPGPU-10, 42–52.
[DOI](https://doi.org/10.1145/3038228.3038237),
[metadata ICL](https://icl.utk.edu/node/1142).
PDF nhóm cung cấp `Cholesky for GPU only.pdf` (bản 10 trang): mục
3.1–3.2, Algorithm 2 (tr.4), mục 4.1–4.5, Figure 1–3, 9–13. Dùng cho
phân tích right/left-looking, panel/update, trade-off và GPU-resident.
Không coi thiết kế của nhóm là bản sao đầy đủ kernel tối ưu của bài.

[2] Buttari, A., Langou, J., Kurzak, J., & Dongarra, J. (2009).
*A class of parallel tiled linear algebra algorithms for multicore
architectures*. Parallel Computing, 35, 38–53.
[DOI](https://doi.org/10.1016/j.parco.2008.10.002).
PDF nhóm cung cấp `Cholesky linear.pdf`: mục 2, mục 3.1, Algorithm 1
(tr.41, PDF tr.4), mục 4 (tr.48–49). Dùng cho cấu trúc tác vụ tile và
DAG. Figure 6 là QR; DAG Cholesky trong tài liệu này được suy ra từ
Algorithm 1. Các kết quả thực nghiệm của bài là trên multicore CPU.

[3] Netlib LAPACK. *DPOTRF* và *DPOTRF2*.
[Mã nguồn DPOTRF](https://www.netlib.org/lapack/explore-html/d0/d8a/dpotrf_8f_source.html),
[DPOTRF2](https://www.netlib.org/lapack/explore-html/d1/dd3/group__potrf2_ga7a1158271be5fac6e3d89b7ca8d71a07.html).
Dùng kiểm chứng quy ước nhân tử tam giác và phân tích theo khối.
DPOTRF2 là thuật toán đệ quy, khác POTF2 không chia khối trong [1,2].

[4] NVIDIA. *CUDA Programming Guide*:
[Writing SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html),
[Asynchronous Execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html).
Dùng cho cách tổ chức bộ nhớ, đồng bộ trong block và thứ tự thực hiện
các công việc trong cùng stream. Cần đối chiếu phiên bản CUDA thực tế.

[5] Slide môn Lập trình tính toán song song, `Bai 3_2(1).pdf`, mục
5.3–5.6. Căn cứ phương pháp luận phân hoạch, giao tiếp, gộp và ánh xạ.
Kế hoạch nhóm `human-doc/ke-hoach.pdf` dùng để xác định phạm vi.

[6] Foster, I. (1995). *Designing and Building Parallel Programs*.
Addison-Wesley, Chương 2. Căn cứ phương pháp luận PCAM.

[7] NVIDIA. [cuBLAS Documentation](https://docs.nvidia.com/cuda/cublas/).
Tài liệu tham chiếu tên phép toán TRSM, SYRK, GEMM và phương án thư
viện; các lựa chọn thư viện chưa được nhóm xác nhận.

[8] Hogg, J. D. (2013). *A Fast Dense Triangular Solve in CUDA*.
SIAM Journal on Scientific Computing, 35(3), C303–C322.
[DOI](https://doi.org/10.1137/12088358X). Nguồn bổ sung về giải tam giác;
chỉ dùng làm định hướng đọc thêm, không khẳng định tái hiện kernel
trong bài. Giả thuật toán giải tiến/lùi ở mục 3–4 được suy ra trực tiếp
từ hệ tam giác.

**Phạm vi kiểm chứng:** Hai PDF chính được đọc và đối chiếu trực tiếp;
file Jacobi đã chỉnh sửa của nhóm được dùng làm mẫu tổ chức. Các công
thức, DAG Cholesky, phân tích work/span và các ánh xạ cụ thể là thiết kế
vận dụng. Chưa biên dịch, chạy CUDA hoặc benchmark trên GPU của nhóm.
