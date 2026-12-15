# THIẾT KẾ SONG SONG BÀI A1 — TÍCH VÔ HƯỚNG HAI VECTOR

**Đề tài:** Giải hệ phương trình tuyến tính song song trên GPU  

Phạm vi là tích vô hướng của hai vector thực cùng độ dài. Bài A1 là bài
toán độc lập, đồng thời cung cấp phép tổng hợp dùng cho các tích vô
hướng và chuẩn phần dư trong Conjugate Gradient (CG). Không yêu cầu
ma trận SPD đối với bài A1 vì đầu vào không phải một hệ phương trình.

## 1. Cơ sở lý thuyết

### 1.1. Phát biểu bài toán

Cho hai vector thực $a,b\in\mathbb R^n$ cùng độ dài $n$. Cần tính giá trị
vô hướng

$$
s=a^Tb=\sum_{i=0}^{n-1}a_i b_i.
$$

Tài liệu sử dụng chỉ số bắt đầu từ 0. Hai vector là dữ liệu chỉ đọc.
Đối với $n=0$, quy ước tổng rỗng bằng 0 nếu giao diện của nhóm hỗ trợ.
Hai vector khác độ dài hoặc chứa NaN/Inf là đầu vào không hợp lệ.
Chính sách xử lý vector rỗng và trạng thái lỗi cần nhóm xác nhận.

### 1.2. Công thức tính và lựa chọn thuật toán

Đặt

$$
v_i=a_i b_i,\qquad i=0,\ldots,n-1.
$$

Bài toán gồm hai công việc: tính các tích thành phần và tổng hợp chúng
thành một giá trị. Phép tổng hợp có thể thực hiện bằng cộng dồn tuần tự
hoặc cộng từng cặp theo cây cân bằng (pairwise reduction).


| Phương án | Đặc điểm |
|---|---|
| Cộng dồn tuần tự | Đơn giản, một chuỗi phụ thuộc dài |
| Cộng từng cặp | Các nút cùng cấp độc lập, độ sâu logarit |
| Cộng cục bộ rồi tổng hợp theo cây | Giảm số kết quả trung gian, có thể điều chỉnh độ hạt |
| Tích vô hướng có bù sai số | Tăng độ chính xác trong một số trường hợp, thêm phép tính và dữ liệu |

Đề xuất dùng tích vô hướng thông thường kết hợp tổng hợp theo cây phân
cấp (hierarchical pairwise reduction). Đây là cùng một bài toán đại số,
không phải một biến thể thay đổi định nghĩa tích vô hướng. Bù sai số là
hướng khảo sát bổ sung, chưa thuộc phiên bản bắt buộc.

### 1.3. Độ chính xác số và tính đúng đắn

Trong số học chính xác, mọi cách chia các miền rời nhau và cộng đầy đủ
các tích đều cho $s$. Trong số học dấu phẩy động, phép cộng không có
tính kết hợp tuyệt đối, do đó thay đổi thứ tự cộng có thể đổi kết quả.

Với làm tròn gần nhất, gọi $u=2^{-53}$ là đơn vị làm tròn (unit
roundoff) của FP64, khác machine epsilon $2^{-52}$. Đặt

$$
\gamma_d=\frac{du}{1-du},\qquad du\lt 1.
$$

Đặt $M$ là tổng trị tuyệt đối của các tích chính xác:

$$
M=\sum_{i=0}^{n-1}|a_i b_i|.
$$

Khi $s\ne0$, hệ số triệt tiêu là $\dfrac{M}{|s|}$. Số điều kiện của tích vô hướng
theo quy ước là $\dfrac{2M}{|s|}$. Khi $s=0$ không tính
sai số tương đối theo mẫu số này.

Giả sử không xảy ra overflow hoặc underflow và mỗi phép toán được làm
tròn theo mô hình chuẩn. Nếu tính riêng các tích rồi cộng dồn tuần tự,
đường đi dài nhất của một tích có nhiều nhất $n$ phép làm tròn, nên

$$
|\widehat s-s|\leq\gamma_n M.
$$

Với cây cân bằng có độ cao $h=\lceil\log_2 n\rceil$, $n\geq1$,

$$
|\widehat s-s|\leq\gamma_{h+1}M.
$$

Lý do là mỗi tích chịu một lần làm tròn khi nhân và tối đa $h$ lần làm
tròn khi cộng. Tích các hệ số sai số trên đường đi được chặn bởi
$\gamma_{h+1}$. 

**Ví dụ triệt tiêu.** Với các tích $(2^{53},1,-2^{53})$, tổng chính xác
bằng 1. Trong FP64 làm tròn gần nhất, cộng hai số đầu rồi cộng số cuối
có thể cho 0. Cộng số đầu với số cuối rồi cộng 1 cho 1. Vì thế không yêu
cầu mọi phiên bản trùng bit, nhưng phải kiểm tra theo một tham chiếu độc
lập và cận sai số phù hợp. Cây ngắn hơn có cận sai số xấu nhất nhỏ hơn,
không có nghĩa luôn chính xác hơn trên từng đầu vào.

### 1.4. Thuật toán tuần tự và độ phức tạp

~~~text
Input: a, b, n
Output: s, status

kiểm tra kích thước và tính hữu hạn của đầu vào
if đầu vào không hợp lệ:
    return invalid_input
if n == 0:
    return 0, success

s <- a[0]*b[0]
for i = 1,...,n-1:
    s <- s + a[i]*b[i]

if s không hữu hạn:
    return numerical_error
return s, success
~~~

| Công việc, với $n\geq1$ | Chi phí |
|---|---:|
| Phép nhân | $n$ |
| Phép cộng hữu ích | $n-1$ |
| Tổng số phép toán số học | $2n-1$ |
| Thời gian tuần tự | $\Theta(n)$ |
| Hai vector đầu vào | $2n$ phần tử |
| Bộ nhớ phụ của cộng dồn | $\Theta(1)$ |

Đếm phép nhân và phép cộng riêng, không bao gồm kiểm tra đầu vào, chỉ số
và truy cập bộ nhớ. Không lấy kết quả tuần tự làm giá trị chính xác
tuyệt đối. Việc thực thi đối chứng một luồng và các cờ biên dịch thuộc
phần triển khai và thực nghiệm.

## 2. Phân tích khả năng song song hóa

### 2.1. Phụ thuộc dữ liệu

Mỗi tích $v_i$ chỉ cần hai phần tử tương ứng $a_i,b_i$. Các tác vụ nhân
không sử dụng kết quả của nhau và có đầu ra riêng.

Khi tổ chức tổng theo cây, mỗi tác vụ cộng chỉ được thực hiện khi các
kết quả con cần thiết đã sẵn sàng. Đây là phụ thuộc RAW (Read After
Write). Không có phụ thuộc giữa các nút cộng khác nhau ở cùng một tầng.
Nếu ghi đè vùng chứa kết quả cũ, cần bảo đảm các lần đọc cần thiết đã
hoàn tất (WAR). Nhiều tác vụ cùng cộng vào một biến tổng mà không phối
hợp có thể gây xung đột ghi và mất cập nhật.

~~~mermaid
flowchart TD
    P0["a0*b0"] --> R0["v0+v1"]
    P1["a1*b1"] --> R0
    P2["a2*b2"] --> R1["v2+v3"]
    P3["a3*b3"] --> R1
    P4["a4*b4"] --> R2["v4+v5"]
    P5["a5*b5"] --> R2
    P6["a6*b6"] --> R3["v6+v7"]
    P7["a7*b7"] --> R3
    R0 --> S0["Tổng 0..3"]
    R1 --> S0
    R2 --> S1["Tổng 4..7"]
    R3 --> S1
    S0 --> S["Tổng cuối"]
    S1 --> S
~~~

DAG với $n=8$ do nhóm có thể xây dựng từ nguyên lý cây cân bằng ở [1,3].
Sơ đồ chỉ biểu diễn phụ thuộc logic, không mô tả cách tổ chức phần cứng.

### 2.2. Các cấp độ song song

| Cấp độ | Khả năng song song | Ràng buộc |
|---|---|---|
| Giữa các tích | Song song trực tiếp | Mỗi cặp đầu vào được tính đúng một lần |
| Giữa các miền dữ liệu | Song song trực tiếp | Các miền không giao nhau và phủ toàn bộ chỉ số |
| Bên trong miền | Cộng dồn hoặc cộng theo cây | Cần tổng hợp đủ các tích của miền |
| Giữa các nút cùng tầng cây | Song song trực tiếp | Chờ đúng các nút con tương ứng |
| Giữa các tầng | Không hoàn toàn độc lập | Nút cha cần kết quả con |

Ở các tầng cao, số tổng từng phần giảm dần. Không thể giữ mọi đơn vị xử
lý bận cho tới khi chỉ còn một giá trị kết quả.

## 3. Thiết kế PCAM độc lập với phần cứng

Mục này chỉ mô tả cách chia công việc, dữ liệu cần trao đổi, cách gộp
nhóm tác vụ và nguyên tắc phân công cho các đơn vị xử lý nói chung.
Cách tổ chức bốn bước dựa trên slide môn học [2] và Foster [8].

### 3.1. Partitioning — Phân hoạch

**Phân hoạch chức năng.** Tách công việc thành tính các tích thành phần
và tổng hợp các tích. Hai chức năng có phụ thuộc dữ liệu, không phải hai
pha hoàn toàn độc lập.

**Phân hoạch miền dữ liệu.** Tác vụ nguyên thủy là

$$
P_i:\quad v_i=a_i b_i,\qquad i=0,\ldots,n-1.
$$

Đặt $v^{(0)}=v$, $m_0=n$. Ở tầng $\ell$, còn $m_\ell$ giá trị cần
tổng hợp. Khi $m_\ell\gt1$, đặt

$$
m_{\ell+1}=\left\lceil\frac{m_\ell}{2}\right\rceil.
$$

Mỗi tác vụ cộng $R_{\ell,j}$ có dạng

$$
R_{\ell,j}:\quad v_j^{(\ell+1)}=v_{2j}^{(\ell)}+v_{2j+1}^{(\ell)},
\qquad j=0,\ldots,\left\lfloor\frac{m_\ell}{2}\right\rfloor-1.
$$

Nếu $m_\ell$ lẻ, tác vụ $F_\ell$ chuyển tiếp phần tử cuối:

$$
F_\ell:\quad v_{m_{\ell+1}-1}^{(\ell+1)}=v_{m_\ell-1}^{(\ell)}.
$$

Khi chỉ còn một giá trị, tác vụ $O$ trả tổng $s$.

| Tác vụ | Số lượng | Đầu ra |
|---|---:|---|
| $P_i$ | $n$ | Một tích |
| $R_{\ell,j}$ | $\lfloor \dfrac{m_\ell}{2}\rfloor$ tại tầng $\ell$ | Một tổng của hai kết quả |
| $F_\ell$ | 1 nếu tầng có số phần tử lẻ, ngược lại 0 | Kết quả được chuyển tiếp |
| $O$ | 1 | Giá trị vô hướng cuối |

Với $n\geq1$, tổng số phép cộng hữu ích trên cây là $n-1$. Mỗi phép
cộng hợp nhất hai tập đóng góp rời nhau thành một tập, làm số tập giảm
một. Các tác vụ chuyển tiếp không được tính là phép cộng. Độ cao cây là
$\lceil\log_2 n\rceil$. Trường hợp $n=1$ không có tầng cộng, còn $n=0$
được xử lý theo quy ước đầu vào. Số tác vụ không đồng nhất với số đơn
vị xử lý có thể sử dụng.

### 3.2. Communication — Giao tiếp

Giao tiếp ở mức PCAM mô tả quan hệ cung cấp dữ liệu và phối hợp giữa
các tác vụ, không quy định cơ chế truyền vật lý.

| Dữ liệu | Nguồn | Nơi sử dụng |
|---|---|---|
| $a_i,b_i$ | Hai vector đầu vào | $P_i$ |
| $v_i$ | $P_i$ | Tác vụ tổng hợp hoặc chuyển tiếp tầng đầu |
| $v_{2j}^{(\ell)},v_{2j+1}^{(\ell)}$ | Hai tác vụ tạo giá trị tầng $\ell$ | $R_{\ell,j}$ |
| $v_{m_\ell-1}^{(\ell)}$ khi tầng lẻ | Tác vụ cuối tầng $\ell$ | $F_\ell$ |
| $v_j^{(\ell+1)}$ | $R_{\ell,j}$ hoặc $F_\ell$ | Nút cha tương ứng |
| $s$ | Nút gốc | Tác vụ trả kết quả hoặc phép toán tiếp theo |

Các yêu cầu chính:

1. Hai tác vụ nhân độc lập không cần trao đổi kết quả với nhau.
2. Chỉ thực hiện phép cộng khi cả hai kết quả con đã sẵn sàng. Một nút
   chuyển tiếp chỉ cần kết quả con duy nhất.
3. Mỗi kết quả trung gian có đúng một tác vụ sở hữu việc ghi. Không ghi
   đè vùng đang được đọc nếu chưa bảo đảm thứ tự.
4. Chỉ trả tổng khi mọi đóng góp đã được kết hợp đúng một lần.

Giao tiếp giữa các nút cha và con có phạm vi cục bộ. Toàn bộ cây tạo
thành phép tổng hợp nhiều-đến-một (reduction). Lịch theo tầng chờ toàn
bộ tầng trước, còn lịch theo DAG chỉ chờ các tác vụ tiền nhiệm cần
thiết. Điểm chờ cả tầng là lựa chọn đơn giản, không phải phụ thuộc tối
thiểu. Cây có $O(n)$ cạnh giao tiếp logic, kể cả các nút chuyển tiếp vì
số nút chuyển tiếp không vượt số tầng. Chưa thể suy ra lưu lượng truyền
vật lý từ số cạnh này.

### 3.3. Agglomeration — Gộp

Không cần lưu riêng toàn bộ $n$ tích để đưa vào một pha cộng độc lập.
Gộp các phép nhân và phép cộng thuộc cùng miền liên tiếp kích thước
danh nghĩa $g\geq1$. Đặt

$$
K=\left\lceil\frac{n}{g}\right\rceil,\qquad
I_k=\{kg,\ldots,\min((k+1)g,n)-1\}.
$$

Với $k=0,\ldots,K-1$, nhóm $G_k$ sở hữu các phép nhân trên $I_k$ và
phép tổng hợp cục bộ của miền đó:

$$
s_k=\sum_{i\in I_k}a_i b_i,\qquad s=\sum_{k=0}^{K-1}s_k.
$$

Các miền $I_k$ rời nhau, phủ toàn bộ chỉ số. Kích thước thực của nhóm
là $h_k=\min(g,n-kg)$. Nhóm cuối có thể ngắn hơn $g$.

| Công việc đã gộp | Số lượng | Công việc cục bộ |
|---|---:|---|
| Tính tổng từng miền $G_k$ | $K$ | $h_k$ phép nhân, $h_k-1$ phép cộng |
| Tổng hợp giữa các miền | $K-1$ phép cộng | Mỗi nút cộng hai kết quả |

Có hai cách tổ chức bên trong miền: một đơn vị cộng dồn tuần tự hoặc
nhiều đơn vị phối hợp tính các tích và tổng hợp theo cây con. Gộp không
đồng nghĩa với bắt buộc tuần tự hóa toàn bộ nhóm.

~~~mermaid
flowchart TD
    A0["Miền I0"] --> G0["Tổng cục bộ s0"]
    A1["Miền I1"] --> G1["Tổng cục bộ s1"]
    A2["Miền I2"] --> G2["Tổng cục bộ s2"]
    G0 --> R["s0+s1"]
    G1 --> R
    R --> S["Tổng cuối"]
    G2 --> S
~~~

Ví dụ $n=10,g=4$: ba miền $[0,4),[4,8),[8,10)$ lần lượt có 4, 4 và 2
cặp phần tử. Phần tử thứ 10 không bị bỏ qua vì nhóm cuối dùng kích
thước thực. Các nhóm chỉ cần cung cấp một tổng cục bộ cho tầng trên.

Gộp giảm số kết quả cần trao đổi giữa nhóm từ $n$ tích xuống $K$ tổng,
không bắt buộc tạo vector tích toàn cục. Bộ nhớ dành cho danh sách tổng
giữa nhóm có thể tổ chức với $O(K)$ phần tử, chưa tính dữ liệu tạm nội
nhóm. Các phép cộng vẫn cần đầy đủ, không giảm tổng work số học.

Khi $g$ lớn, số nhóm độc lập giảm và cộng dồn cục bộ dài hơn nếu mỗi
nhóm chỉ có một đơn vị. Khi $g$ nhỏ, có nhiều nhóm sẵn sàng nhưng tăng
chi phí điều phối và trao đổi trung gian. Không ấn định $g$ ở mức PCAM.

### 3.4. Mapping — Ánh xạ

Gọi $P$ là số đơn vị xử lý sẵn có trong mô hình. Có thể phân công các
nhóm đã gộp theo những cách sau.

**a. Ánh xạ tĩnh theo miền cân bằng.** Với $P\geq1$, gán miền

$$
J_t=\{i\mid \lfloor tn/P\rfloor\leq i\lt\lfloor(t+1)n/P\rfloor\},
\qquad t=0,\ldots,P-1
$$

cho đơn vị $t$. Các miền rời nhau và phủ hết đầu vào. Số phần tử trên
hai miền chênh không quá một. Nếu $P\gt n$, bỏ các miền rỗng hoặc coi
chúng đóng góp 0. Khi mỗi đơn vị cộng dồn cục bộ, chỉ cần tổng hợp các
kết quả của tối đa $\min(P,n)$ miền có dữ liệu.

**b. Ánh xạ nhóm cố định.** Giữ $K$ nhóm ở mục 3.3 và gán nhóm $k$ cho
đơn vị $k\bmod P$. Một đơn vị có thể phụ trách nhiều nhóm. Số nhóm trên
hai đơn vị chênh không quá một, nhưng work không nhất thiết bằng nhau
vì nhóm cuối ngắn hơn. Có thể thay một đơn vị bằng một nhóm đơn vị phối
hợp khi muốn khai thác song song bên trong miền. Kích thước nhóm thực
thi không bắt buộc bằng $g$.

**c. Ánh xạ các nút tổng hợp.** Sau khi có các tổng cục bộ, phân công các
nút cộng theo từng tầng hoặc DAG. Ưu tiên giữ kết quả cục bộ ở đơn vị đã
sinh ra nó nếu phù hợp. Số công việc độc lập giảm dần khi lên gần gốc.
Lập lịch động có thể hữu ích với đơn vị không đồng nhất, nhưng phát sinh
chi phí quản lý. Với đầu vào đồng đều của A1, đề xuất ánh xạ tĩnh và
lịch theo tầng làm bản cơ sở.

Mọi phương án phải bảo đảm mỗi chỉ số đầu vào đóng góp đúng một lần,
chỉ đọc kết quả đã sẵn sàng và mỗi vị trí kết quả có người ghi xác định.

### 3.5. Bảng tổng hợp PCAM

| Giai đoạn | Quyết định độc lập với phần cứng | Phần cần quyết định khi triển khai |
|---|---|---|
| P — Partitioning | Tách các tích, các nút cộng và chuyển tiếp | Độ hạt thực thi, cách biểu diễn dữ liệu trung gian |
| C — Communication | Cung cấp kết quả con cho nút cha, bảo đảm phụ thuộc và quyền ghi | Cách trao đổi dữ liệu và cơ chế đồng bộ |
| A — Agglomeration | Gộp phép nhân và cộng theo miền, tổng hợp phân cấp | Kích thước miền và cách tổng hợp cục bộ |
| M — Mapping | Phân công tĩnh theo miền hoặc nhóm, ánh xạ các nút cây | Loại đơn vị xử lý, số đơn vị, cách lập lịch |

### 3.6. Giả thuật toán song song độc lập với phần cứng

~~~text
Input: a, b, n, g
Output: s, status

kiểm tra dữ liệu và g >= 1
if đầu vào không hợp lệ:
    return invalid_input
if n == 0:
    return 0, success
K <- ceil(n/g)

PARALLEL FOR k = 0,...,K-1:
    I <- miền chỉ số của nhóm k
    current[k] <- tổng các a[i]*b[i] với i thuộc I
WAIT các tổng cục bộ hoàn thành
m <- K

while m > 1:
    PARALLEL FOR j = 0,...,ceil(m/2)-1:
        if 2*j+1 < m:
            next[j] <- current[2*j] + current[2*j+1]
        else:
            next[j] <- current[2*j]
    WAIT các kết quả tầng mới hoàn thành
    đổi vai trò current và next
    m <- ceil(m/2)

if current[0] không hữu hạn:
    return numerical_error
return current[0], success
~~~

`PARALLEL FOR` và `WAIT` chỉ mô tả công việc độc lập và yêu cầu hoàn
thành logic. Tổng nội nhóm có thể dùng cây con hoặc cộng tuần tự. Hai
danh sách chỉ biểu thị hai phiên bản kết quả để tránh ghi đè khi còn
đọc, không quy định cách cấp phát bộ nhớ vật lý.

**Tính đúng đắn.** Sau bước tính tổng cục bộ, tổng mọi giá trị trong
`current` bằng $s$ trong số học chính xác, vì các miền tạo thành một
phân hoạch của đầu vào. Mỗi tầng thay hai tổng bằng tổng của chúng hoặc
chuyển tiếp giá trị lẻ, nên bất biến được duy trì. Với $m\gt1$,
$\lceil m/2\rceil\lt m$, do đó thuật toán kết thúc với đúng một tổng.
Trong số học hữu hạn, thứ tự phép tính ảnh hưởng đến sai số như mục 1.3.

### 3.7. Tổng công việc và đường tới hạn

Xét $n\geq1$, mỗi phép toán vô hướng có chi phí hằng và bỏ qua chi phí
truy cập dữ liệu, kiểm tra đầu vào và điều phối. Gọi $W$ là tổng công
việc (work), $S=T_\infty$ là đường tới hạn (span).

| Mô hình | Work | Span |
|---|---:|---:|
| Tuần tự | $\Theta(n)$ | $\Theta(n)$ |
| Cây cân bằng, không gộp tuần tự | $\Theta(n)$ | $\Theta(1+\log n)$ |
| Gộp nhóm, cộng dồn cục bộ | $\Theta(n)$ | $\Theta(g+\log K)$ |
| Gộp nhóm, cây cục bộ | $\Theta(n)$ | $\Theta(1+\log g+\log K)$ |

Hai dòng cuối giả sử $1\leq g\leq n$, $K=\lceil n/g\rceil$ và đủ đơn
vị để khai thác các tác vụ độc lập. Nếu $g\gt n$, thay $g$ bằng kích
thước thực lớn nhất $n$. Tổng số phép cộng hữu ích là

$$
(n-K)+(K-1)=n-1.
$$

Trong mô hình lý tưởng có $P$ đơn vị xử lý đồng nhất,

$$
T_P\geq\max(W/P,S).
$$

Với lịch tham lam lý tưởng, $T_P=O(W/P+S)$. Do đó cây cân bằng có
$T_P=O(n/P+1+\log n)$ và mức song song tiềm năng
$W/S=\Theta(n/(1+\log n))$. Nếu dùng $P$ miền cân bằng, cộng tuần tự
trong miền rồi tổng hợp theo cây, thời gian lý tưởng có bậc
$O(\lceil n/P\rceil+1+\log\min(P,n))$. Không dùng các cận này làm thời
gian chạy đo được.

Với cộng dồn nội nhóm rồi cây trên $K$ tổng, đường dài nhất của một tích
có tối đa $d=g+\lceil\log_2K\rceil$ phép làm tròn, tính cả phép nhân.
Vì vậy cận $\gamma_d M$ có thể dùng trong các giả thiết ở mục 1.3.
Đây là cận cho cấu trúc đã chọn, không phải cận chung cho mọi cách gộp.

## 4. Các phương án triển khai trên GPU bằng CUDA

Mục này mới lựa chọn CUDA trên một GPU. Các phương án thực hiện cùng
phép tích vô hướng ở mục 1 và cùng yêu cầu phụ thuộc ở mục 3. Sử dụng
FP64, C++17/CUDA C++17 theo kế hoạch nền tảng [6]. Thông số cụ thể cần
được kiểm tra trên thiết bị thực tế.

### 4.1. Nguyên tắc chung

- Hai vector được lưu liên tiếp và giữ nguyên trong quá trình tính.
  Với phép DOT dùng trong CG, dữ liệu có thể đã nằm trên GPU.
- Kiểm tra độ dài, tính hữu hạn, kích thước cấp phát, tràn chỉ số và giới
  hạn của thiết bị. Dùng kiểu chỉ số đủ rộng, chẳng hạn `size_t`.
- Mỗi tổng cục bộ có một vị trí ghi riêng. Không cho nhiều thread cập
  nhật cùng một tổng mà không có cơ chế phối hợp.
- Phân biệt đồng bộ trong block và giữa các block. `__syncthreads()` chỉ
  có phạm vi block. Các kernel phụ thuộc chạy trên cùng CUDA stream để
  bảo đảm thứ tự [7].
- Kiểm tra lỗi API, lỗi khởi chạy và lỗi thực thi bất đồng bộ. Các
  thread không có phần tử hợp lệ vẫn tham gia điểm đồng bộ với giá trị
  trung hòa 0 nếu kernel có barrier.
- Không bật `--use_fast_math` cho bản cơ sở theo kế hoạch nền tảng.
  Ghi rõ việc sử dụng FMA (fused multiply-add), cờ biên dịch và thứ tự
  tổng hợp. Nếu kiểm tra cận cho tích được làm tròn riêng thì dùng cấu
  hình không gộp phép nhân và cộng hoặc kiểm tra cận phù hợp với FMA.

### 4.2. Phương án A — tách phép nhân và tổng hợp

Một thread tính một tích và ghi vào vector trung gian `v`. Với $B$
thread/block, cần $\lceil n/B\rceil$ block khi $n\gt0$.

~~~text
Kernel Multiply(a,b,v,n):
    i <- blockIdx.x*blockDim.x + threadIdx.x
    if i >= n: return
    v[i] <- a[i]*b[i]
~~~

Kernel không có barrier nên có thể cho thread ngoài phạm vi thoát sớm.
Sau đó tổng hợp `v` theo nhiều cấp, dùng `SumPartial` ở mục 4.3. Các
lượt giảm phải đọc và ghi sang hai vùng kết quả không chồng lấp.

**Ưu điểm:** đơn giản, dễ kiểm tra riêng pha nhân và pha tổng hợp.
**Hạn chế:** cần thêm $n$ phần tử để lưu tích, tăng số lần đọc/ghi và
ít nhất một lần khởi chạy so với cách gộp. Đây là bản kiểm chứng tùy chọn.

### 4.3. Phương án B — gộp phép nhân và tổng hợp trong block

Đây là phương án cơ sở đề xuất. Gọi $B$ là số thread/block (lũy thừa
của 2), $H=2B$ là số cặp tối đa một block xử lý trong lượt đầu. Hai tham
số này thuộc triển khai, khác với số đơn vị xử lý $P$ ở mục 3.4. Phương
án cụ thể này hiện thực việc gộp theo miền với $g=H$.

Với block có chỉ số $k$ và thread có chỉ số cục bộ $t=0,\ldots,B-1$,
hai chỉ số đầu vào là

$$
i=2Bk+t,\qquad j=i+B.
$$

Mỗi thread tính tối đa hai tích hợp lệ, cộng thành một tổng nhỏ và
đưa vào shared memory. Các chỉ số ngoài phạm vi đóng góp 0. Sau đó
$B$ giá trị được tổng hợp bằng cây giảm một nửa số nút ở mỗi bước.

~~~text
Kernel DotPartial(a,b,partial,n):
    t <- threadIdx.x
    i <- 2*B*blockIdx.x + t    # tính bằng kiểu chỉ số đủ rộng
    j <- i+B
    x <- 0
    y <- 0
    if i < n: x <- a[i]*b[i]
    if j < n: y <- a[j]*b[j]
    shared[t] <- x+y
    block_barrier()

    for offset = B/2,B/4,...,1:
        if t < offset:
            shared[t] <- shared[t]+shared[t+offset]
        block_barrier()
    if t == 0:
        partial[blockIdx.x] <- shared[0]
~~~

Mỗi cặp chỉ số thuộc đúng một block và một thread. Tất cả thread đến
barrier ban đầu và barrier sau mỗi tầng cộng, kể cả thread không có
phần tử hợp lệ. Không được dùng `if i >= n: return` trước barrier.
Trong một tầng, hai miền nguồn và đích của phép cập nhật shared memory
không giao nhau. Barrier bảo đảm tầng sau đọc giá trị đã hoàn thành.

Lượt đầu tạo $G_0=\lceil n/(2B)\rceil$ tổng. Nếu còn nhiều hơn một
phần tử, tiếp tục bằng kernel chỉ tính tổng:

~~~text
Kernel SumPartial(current,next,m):
    t <- threadIdx.x
    i <- 2*B*blockIdx.x + t
    j <- i+B
    x <- 0
    y <- 0
    if i < m: x <- current[i]
    if j < m: y <- current[j]
    shared[t] <- x+y
    block_barrier()

    for offset = B/2,B/4,...,1:
        if t < offset:
            shared[t] <- shared[t]+shared[t+offset]
        block_barrier()
    if t == 0:
        next[blockIdx.x] <- shared[0]
~~~

Nếu $m\gt1$, số tổng mới là $\lceil m/(2B)\rceil$ và nhỏ hơn $m$.
Dùng hai vùng workspace luân phiên để tránh block ghi đè giá trị mà
block khác chưa đọc. Không giảm tại chỗ bằng cách ghi các tổng mới
vào đầu của cùng một mảng toàn cục trong cùng một lượt.

~~~mermaid
flowchart TD
    A["Hai vector đầu vào"] --> D["DotPartial"]
    D --> P["G0 tổng từng phần"]
    P --> Q{"Còn hơn một tổng?"}
    Q -->|Có| R["SumPartial vào vùng riêng"]
    R --> W["Đổi vai trò hai vùng"]
    W --> Q
    Q -->|Không| S["Kết quả vô hướng"]
~~~

**Ưu điểm:** không tạo vector tích đầy đủ, giảm số kết quả trung gian
và khai thác song song bên trong từng nhóm. **Hạn chế:** mỗi tầng nội
block cần phối hợp, số block lớn có thể tạo thêm lượt khởi chạy và
cần vùng làm việc cho các tổng từng phần.

### 4.4. Phương án C — một thread tích lũy nhiều cặp phần tử

Đây là cách triển khai ánh xạ có stride, tương thích nguyên lý DOT trong
mục 4.7 của `cg_pcam.md` [9]. Chọn số block $G\geq1$ và $B$ thread/block.
Với chỉ số toàn cục $t$, mỗi thread xử lý tập chỉ số

$$
I_t=\{t+kGB\mid k=0,1,\ldots,\quad t+kGB\lt n\}.
$$

~~~text
Kernel DotPartialStride(a,b,partial,n):
    t <- blockIdx.x*blockDim.x + threadIdx.x
    stride <- gridDim.x*blockDim.x
    sum <- 0
    for i = t,t+stride,... trong phạm vi n:
        sum <- sum+a[i]*b[i]
    shared[threadIdx.x] <- sum
    block_barrier()

    for offset = B/2,B/4,...,1:
        if threadIdx.x < offset:
            shared[threadIdx.x] <- shared[threadIdx.x]+shared[threadIdx.x+offset]
        block_barrier()
    if threadIdx.x == 0:
        partial[blockIdx.x] <- shared[0]
~~~

Mỗi chỉ số có duy nhất một phần dư khi chia cho $GB$, nên được xử lý
đúng một lần. Các thread liên tiếp truy cập phần tử liên tiếp trong
mỗi lượt duyệt. Sau đó giảm $G$ tổng bằng `SumPartial`.

**Ưu điểm:** có thể giới hạn số tổng cục bộ và số block ban đầu để giảm
chi phí điều phối. **Hạn chế:** cộng dồn nhiều tích trên mỗi thread
làm tăng chiều dài đường tính và có thể làm tăng cận sai số. Cần chọn
$G$ bằng đo thử, không suy ra một giá trị tối ưu chỉ từ số SM.

Có thể khảo sát tổng hợp trong warp bằng shuffle đồng bộ, rồi tổng
hợp các kết quả warp trong shared memory. Phải dùng mặt nạ tham gia
đúng và bảo đảm các lane được chỉ định thực hiện phép shuffle tương
ứng. Đây là tối ưu bổ sung, không thay đổi phép tổng hợp toán học.

### 4.5. Tổ chức dữ liệu và cách sắp xếp bộ nhớ

Hai vector thực được lưu ở hai mảng liên tiếp. Không có khái niệm lưu
ma trận theo hàng hoặc theo cột cho bài A1 độc lập. Đề xuất định dạng
FP64 little-endian, không có header trong mảng nhị phân, đồng nhất
nguyên tắc lưu vector trong `data_benchmark.md` [10]. Giao diện file
và metadata dành riêng cho A1 cần nhóm xác nhận.

Ở phương án B, mỗi lượt đọc các địa chỉ `i` liên tiếp giữa các thread,
lượt đọc `j` cũng liên tiếp. Đây là điều kiện thuận lợi cho truy cập
gộp (coalesced), không bảo đảm băng thông tối đa. Phương án C có tính
chất tương tự ở mỗi bước stride.

| Thành phần | Dung lượng danh nghĩa FP64 |
|---|---:|
| Hai vector đầu vào | $16n$ byte |
| Vector tích của A | $8n$ byte bổ sung |
| Hai vùng tổng của B | Tối đa $16G_0$ byte nếu cấp cả hai cùng kích thước |
| Hai vùng tổng của C | Tối đa $16G$ byte nếu cấp cả hai cùng kích thước |
| Shared memory một block của B/C | $8B$ byte |

Chưa tính cờ trạng thái, padding, workspace thư viện và vùng kiểm
chứng. Có thể cấp vùng thứ hai nhỏ hơn nếu quản lý đúng kích thước từng
lượt. Không đồng nhất kích thước vùng cấp phát với lưu lượng DRAM đo
được.

### 4.6. So sánh và đề xuất triển khai

| Phương án | Tổng từng phần ban đầu | Đặc điểm | Mức độ cài đặt |
|---|---:|---|---|
| A. Tách nhân/tổng | $n$ tích | Dễ kiểm chứng từng pha, thêm mảng tích | Thấp |
| B. Gộp nhân/tổng | $\lceil n/(2B)\rceil$ | Cây phân cấp, xử lý tối đa $2B$ cặp/block | Trung bình |
| C. Tích lũy theo stride | $G$ | Điều chỉnh số block, tăng cộng dồn cục bộ | Trung bình |

Đề xuất triển khai B làm phiên bản chính, A là bản kiểm chứng bổ sung
nếu cần, C là ứng viên cải tiến. Có thể dùng `cublasDdot` hoặc CUB làm
đối chứng nếu nhóm cho phép thư viện, không thay thế phần tự cài đặt.
Một phép atomicAdd vào tổng toàn cục có thể bảo đảm cập nhật nguyên tử
nhưng gây tranh chấp và không cố định thứ tự cộng, nên không chọn làm
bản chính. Chỉ chốt cấu hình sau khi đo thử trên GPU thực tế.

### 4.7. Điều khiển quá trình tính bằng CUDA

~~~text
Input: a,b,n,B
Output: s,status

kiểm tra đầu vào, cấu hình và tài nguyên thiết bị
if n == 0: return 0, success
cấp phát hai vector và workspace nếu chưa có
sao chép đầu vào lên GPU nếu chưa nằm trên GPU
chọn cùng một stream S cho mọi kernel phụ thuộc

G0 <- ceil(n/(2*B))
chạy DotPartial(a,b,current,n) với G0 block trên S
kiểm tra lỗi khởi chạy
m <- G0
while m > 1:
    Gnext <- ceil(m/(2*B))
    chạy SumPartial(current,next,m) với Gnext block trên S
    kiểm tra lỗi khởi chạy
    đổi vai trò current và next
    m <- Gnext

sao chép current[0] về CPU và chờ S nếu trả kết quả cho CPU
kiểm tra lỗi thực thi, trạng thái và tính hữu hạn
trả s,status và dọn tài nguyên khi thích hợp
~~~

Không cần CPU chờ sau mỗi lần khởi chạy chỉ để bảo đảm phụ thuộc.
Nếu DOT là phép toán nội bộ của CG, có thể giữ kết quả vô hướng trên
GPU cho phép tính tiếp theo, đồng thời giữ workspace và vùng đầu ra
sống tới khi mọi công việc sử dụng chúng hoàn tất. Cần quy định nơi kiểm
tra trạng thái và cờ lỗi ở giao diện nội bộ. Không mặc định mỗi DOT phải
sao chép kết quả về CPU. Không khởi chạy grid rỗng.

### 4.8. Chi phí tính toán và đồng bộ

Đặt $H=2B$. Với $n\geq1$, mỗi lượt của phương án B giảm số giá trị
xuống còn một phần $H$ (làm tròn lên). Số lần khởi chạy, tính cả lượt
nhân đầu tiên, là

$$
L_B=\max(1,\lceil\log_H n\rceil).
$$

Phương án A có thêm kernel nhân riêng, và chỉ cần giảm khi còn hơn
một tích. Phương án C có một lượt tạo $G$ tổng, sau đó cần
$\lceil\log_H G\rceil$ lượt giảm tiếp nếu $G\geq1$.
Các công thức không tính kernel kiểm tra lỗi hoặc thao tác của thư viện.

Với B/C sử dụng cây shared memory như trên, mỗi block có một barrier
sau khi nạp tổng cục bộ và $\log_2B$ barrier sau các tầng cộng. Số
barrier nội block không đồng nhất với số lần CPU phải chờ. Không suy
ra hiệu năng chỉ từ số kernel hoặc số thread đã khởi chạy.

Đối với B, trong mỗi lượt, một giá trị đi qua tối đa $\log_2H$ phép
cộng (kể cả cộng với 0). Với phép nhân được làm tròn riêng, cận bảo thủ
cho đường tính đầy đủ là

$$
d_B=1+L_B\log_2H,\qquad
|\widehat s-s|\leq\gamma_{d_B}M.
$$

Cận này có thể lỏng vì phần tử dư được đệm 0. Đối với C, mỗi thread
cộng dồn tối đa $c=\lceil n/(GB)\rceil$ tích bắt đầu từ 0. Với phép
nhân và cộng tách riêng, dùng cận bảo thủ

$$
d_C=1+c+\log_2 B+\lceil\log_H G\rceil\log_2 H.
$$

Từ đó dùng $\gamma_{d_C}M$ trong các giả thiết ở mục 1.3. Nếu dùng FMA,
đánh giá theo phép làm tròn thực tế hoặc sử dụng một cận đã chứng minh
bao hàm cách tính đó. Không áp dụng máy móc cận của cây cân bằng lý
tưởng cho chuỗi cộng dồn trên từng thread.

Số FLOP hữu ích là $2n-1$ với $n\geq1$. Bỏ qua kết quả trung gian và
cache, lượng dữ liệu đầu vào logic là $16n$ byte ở FP64. Cường độ tính
toán lý tưởng xấp xỉ $0.125$ FLOP/byte khi $n$ lớn, nên băng thông bộ
nhớ có thể là yếu tố giới hạn. Đây là ước lượng trên lượng dữ liệu đầu
vào, không phải số liệu lưu lượng DRAM hoặc hiệu năng đã đo.

## 5. Kiểm thử và thiết kế thực nghiệm

### 5.1. Kiểm thử lý thuyết

Xét $a=(1,2,3,4,5)$ và $b=(2,-1,3,0,-2)$. Các tích lần lượt là
$(2,-2,9,0,-10)$. Cây từng cặp cho các tầng kết quả

~~~text
Tầng 0: 2, -2, 9, 0, -10
Tầng 1: 0, 9, -10
Tầng 2: 9, -10
Tầng 3: -1
~~~

Vậy $a^Tb=-1$. Ví dụ có 5 phép nhân và 4 phép cộng, phần tử cuối được
chuyển tiếp ở tầng đầu và tầng thứ hai. Đây là kết quả tính tay.

### 5.2. Tiêu chuẩn kiểm chứng

Gọi $s_{ref}$ là giá trị tham chiếu, $\widehat s$ là giá trị tính được.
Báo sai số tuyệt đối và sai số tương đối (khi mẫu số khác 0):

$$
E_{abs}=|\widehat s-s_{ref}|.
$$

$$
E_{rel}=\frac{E_{abs}}{|s_{ref}|},\qquad s_{ref}\ne0.
$$

Với $M\ne0$, báo thêm $E_{abs}/M$. Khi mẫu số bằng 0, ghi `null` cho
chỉ số tương đối, không gán một giá trị 0 giả tạo. Với $M=0$ và đầu vào
hữu hạn trong phạm vi thông thường, tích vô hướng phải bằng 0.

Với các ca kiểm thử nhỏ, tính tích chính xác của chính các giá trị
FP64 đã lưu bằng `Fraction` trong Python. `math.fsum` của các tích
đã làm tròn chỉ là tham chiếu cho pha cộng, không thay thế tích chính
xác của hai đầu vào. Với vector lớn có thể dùng dữ liệu có kết quả
biết trước hoặc tham chiếu độc lập có độ chính xác đủ cao.

Khi có tham chiếu chính xác và thỏa giả thiết làm tròn ở mục 1.3, kiểm
tra $E_{abs}\leq\gamma_d M$ theo đường tính tương ứng. Nếu tham chiếu
xấp xỉ, cần tính thêm cận sai số của tham chiếu hoặc dùng ngưỡng có cơ
sở. Cận này là tiêu chí kiểm tra số học, không bảo đảm sai số tương đối
nhỏ trong ca triệt tiêu mạnh. Không áp dụng cận trên cho NaN/Inf hoặc
các ca overflow/underflow. Nếu khảo sát các ca cực trị, ghi riêng cách
phát hiện và chính sách xử lý, không tự tuyên bố mọi underflow sẽ được
phát hiện chỉ bằng kiểm tra kết quả hữu hạn.

### 5.3. Danh sách ca kiểm thử

| ID | Đầu vào | Kết quả mong đợi | Mục đích |
|---|---|---|---|
| D01 | Hai vector rỗng | 0 nếu giao diện cho phép | Quy ước tổng rỗng |
| D02 | (3), (-2) | -6 | Một phần tử |
| D03 | (1,2,3), (4,-5,6) | 12 | Kích thước lẻ, dấu hỗn hợp |
| D04 | (1,2,3), (0,0,0) | 0 | Mọi tích bằng 0 |
| D05 | (1,1), (1,-1) | 0 | Triệt tiêu chính xác |
| D06 | (2^53,1,-2^53), (1,1,1) | Tham chiếu 1, xét cận sai số | Triệt tiêu mạnh |
| D07 | Hai vector toàn 1, n=2B-1,2B,2B+1 | n | Biên nhóm và phần tử dư |
| D08 | Hai vector toàn 1, n=(2B)^2+1 | n | Cần nhiều lượt tổng hợp |
| D09 | Hai vector khác độ dài | invalid_input | Kiểm tra đầu vào |
| D10 | Có NaN/Inf | invalid_input | Kiểm tra tính hữu hạn |
| D11 | Vector ngẫu nhiên hữu hạn với seed cố định | Tham chiếu độc lập | Kiểm tra tổng hợp và sai số |
| D12 | G*B nhỏ hơn hoặc lớn hơn n | Theo tham chiếu | Kiểm tra stride của C |
| D13 | Cấu hình B không hợp lệ hoặc bộ nhớ không đủ | Trạng thái lỗi phù hợp | Kiểm tra tài nguyên và cấu hình |

Các tên trạng thái trên là đề xuất, cần khớp giao diện chung. D06 không
bắt buộc kết quả FP64 bằng 1, nhưng phải báo sai số và đối chiếu cận.
Kiểm tra riêng D07/D08 ở mỗi $B$ được khảo sát, kể cả những trường hợp
nhiều thread không có dữ liệu. Kiểm tra `Compute Sanitizer` khi có thể
để phát hiện truy cập ngoài biên, race trong shared memory và lỗi đồng
bộ. Mô phỏng tuần tự không thay thế được kiểm tra này.

### 5.4. Kịch bản kiểm tra logic cần tái lập

Có thể dùng `design_logic_check.py` để mô phỏng thứ tự cộng của phương
án B bằng Python FP64 và đối chiếu với `Fraction`. Bộ kiểm tra gồm
$B\in\{2,4,8,16,32,64,128\}$, mỗi giá trị có 13 ca: D01–D06, bốn kích
thước ở D07/D08 và ba kích thước ngẫu nhiên 7, 33, 257. Tổng cộng 91 ca
với seed 20261214. Mã dùng cận $\gamma_{d_B}M$ cho $n\geq1$ và kiểm tra
tổng rỗng riêng.

Mã kiểm tra phải được lưu cùng lệnh chạy, seed và bản ghi kết quả nếu
nhóm muốn dùng làm bằng chứng. Bộ ca trên chỉ kiểm tra mô phỏng số học
của B, không kiểm tra D09/D10/D12/D13 trong chương trình thực tế, không
kiểm tra CUDA, thời gian chạy, hiệu năng hay khả năng đồng bộ. Kết quả
chạy do AI hỗ trợ không được coi là kết quả benchmark đã được nhóm xác
nhận. Không dùng các số liệu mô phỏng thay cho kiểm thử bộ giải.

### 5.5. Thiết kế dữ liệu và thực nghiệm

Tương tự nguyên tắc trong `data_benchmark.md` [10], cần tách fixture nhỏ
để kiểm thử khỏi dữ liệu lớn để đo hiệu năng, giữ cùng đầu vào giữa CPU
và GPU, ghi rõ nguồn hoặc quy tắc sinh và bảo đảm khả năng tái lập. A1
chỉ cần hai vector, không sử dụng bắt buộc bộ ma trận SuiteSparse. Đề
xuất sinh vector riêng, ghi kích thước, kiểu số, quy luật sinh, seed,
checksum nếu lưu thành file và giá trị tham chiếu. Không tự nhận bộ
vector này đã tồn tại trong kho.

| Nhóm thực nghiệm | Biến thay đổi | Nội dung cần đo |
|---|---|---|
| Kích thước | $n=2^{10},2^{20},2^{24}$ nếu đủ bộ nhớ | Thời gian, speedup và sai số |
| Biên dữ liệu | Kích thước không là lũy thừa 2 | Hiệu quả xử lý phần dư và tính đúng |
| Cấu hình | $B=64,128,256,512$ nếu hợp lệ | Ảnh hưởng số block, tầng giảm và thời gian |
| Biến thể | B so với C, A nếu triển khai | Thời gian, lượng workspace, sai số |
| Độ chính xác | Dấu hỗn hợp, triệt tiêu mạnh | Sai số tuyệt đối, tương đối và chuẩn hóa |

Hai vector dài $2^{24}$ cần 256 MiB ở FP64 chưa tính workspace. Kiểm tra
RAM/VRAM và ghi trạng thái nếu không đủ tài nguyên. Không tự đổi kích
thước rồi vẫn ghi cùng mã dữ liệu. Các giá trị $n,B,G$ chỉ là điểm xuất
phát, không phải cấu hình chính thức đã khóa.

Dùng bản CPU một luồng làm đối chứng, ghi rõ compiler, flags, số luồng,
vectorization và FMA. Mỗi cấu hình tối thiểu 5 lượt đo sau warm-up, báo
median và min–max hoặc IQR. Ghi CPU, GPU, RAM, VRAM, hệ điều hành,
compiler, runtime, thư viện, kiểu số, kích thước, cấu hình, seed và
trạng thái. Nếu lặp nhiều phép DOT trong một lượt để giảm nhiễu đo, ghi
số lần lặp, giữ đúng phép toán và chia thời gian nhất quán.

Theo kế hoạch nền tảng [6], phân biệt `io_ms`, `setup_ms`, `h2d_ms`,
`solve_ms`, `d2h_ms`, `validation_ms` và `total_ms`. `solve_ms` của bản
GPU phải bao gồm toàn bộ phép nhân và các lượt tổng hợp cần thiết để
có kết quả, không chỉ đo kernel đầu. Dùng CUDA events trên stream
hoặc mốc đồng bộ thích hợp. Thời gian kiểm chứng nằm ngoài `solve_ms`.
Phạm vi `total_ms` phải khóa nhất quán trước khi so sánh. Không cộng
trùng các pha chồng lấp hoặc đồng nhất thời gian thiết bị với wall-clock.

$$
S_{GPU}=\frac{T_{CPU,serial}}{T_{GPU}}.
$$

Chỉ tính speedup trên cùng dữ liệu, cùng phạm vi thời gian và các lượt
đạt tiêu chuẩn kiểm chứng. Không dùng số thread/block hoặc tổng thread
đã khởi chạy làm $P$ trong $E_P=S_P/P$. Hiệu quả song song theo tài
nguyên cần nhóm thống nhất. Có thể báo GFLOP/s hữu ích và băng thông
hiệu dụng theo $16n/T_{solve}$ với đổi đơn vị thích hợp, ghi rõ đây chỉ
là lượng đọc đầu vào logic, không phải lưu lượng DRAM đo bằng profiling.

**Các quyết định còn mở:** quy ước $n=0$, giao diện A1, cách lưu fixture,
chính sách thư viện, FMA, kích thước dữ liệu, cấu hình $B,G$, dung sai và
phạm vi đo. Chưa có kết luận về biến thể nhanh nhất.

## 6. Tài liệu tham khảo

[1] Slide môn Tính toán song song, `Bai 4(1).pdf`, tr.11–12. Bài toán
tích vô hướng hai vector, cây cân bằng và PRAM EREW.

[2] Slide môn Tính toán song song, `Bai 3_2(1).pdf`, mục 5.3–5.6 và 5.8.
Căn cứ phương pháp luận phân hoạch, giao tiếp, gộp, ánh xạ và cân bằng tải.

[3] Evstigneev, N. M., Ryabkov, O. I., Bocharov, A. N., Petrovskiy, V. P.,
& Teplyakov, I. O. (2022). *Compensated summation and dot product algorithms
for floating-point vectors on parallel architectures: Error bounds,
implementation and application in the Krylov subspace methods*.
Journal of Computational and Applied Mathematics, 414, 114434.
[DOI](https://doi.org/10.1016/j.cam.2022.114434).
File `tích vô hướng 2.pdf`: mục 2, 3, 4.1–4.2, Algorithms 7, 9, 11–12,
15, Figure 1–2 và Table 1. Dùng cho mô hình sai số, phân chia nhóm,
tổng hợp theo cây và thiết kế kiểm thử. Không tái tạo thuật toán bù
sai số hoặc số liệu benchmark của tác giả.

[4] Koenig, J., Biancolin, D., Bachrach, J., & Asanović, K.
*A Hardware Accelerator for Computing an Exact Dot Product*.
File `tích vô hướng.pdf`, mục I–III. Dùng cho ý nghĩa của tích lũy chính
xác và khả năng tái lập. Thiết kế phần cứng chuyên dụng nằm ngoài phạm
vi A1.

[5] Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*,
2nd ed., SIAM. [DOI](https://doi.org/10.1137/1.9780898718027).
Nguồn tham chiếu [3] của Evstigneev và cộng sự. Mô hình sai số được tiếp
cận qua bài [3], không khẳng định đã đọc toàn bộ sách.

[6] `human-doc/ke-hoach-nen-tang.md`, bản kho nhóm cung cấp ngày 10/12/2026.
Dùng cho kiểu số, tổ chức kiểm chứng và ranh giới thời gian đo.

[7] NVIDIA. *CUDA Programming Guide*:
[Writing SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html),
[Asynchronous Execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html).
Tham chiếu phạm vi đồng bộ và thứ tự thực thi stream, kế thừa danh mục
của các tài liệu nhóm. Cần đối chiếu phiên bản CUDA thực tế khi cài đặt.

[8] Foster, I. (1995). *Designing and Building Parallel Programs*.
Addison-Wesley, Chương 2. Tài liệu phương pháp luận được kế thừa từ
bản Jacobi của nhóm.

[9] `human-doc/jacobi_pcam.md`, `human-doc/cg_pcam.md` và
`human-doc/cholesky_pcam.md`, các bản nhóm cung cấp ngày 14/12/2026.
Dùng làm mẫu tổ chức 6 mục, cách mô tả tác vụ, work/span và phương án
triển khai. Mục 4.7 của CG dùng để bảo đảm phép DOT có thể tái sử dụng.

[10] `human-doc/data_benchmark.md`, bản nhóm cung cấp ngày 14/12/2026.
Dùng cho nguyên tắc lưu trữ FP64, kiểm chứng và khả năng tái lập dữ liệu.
Bộ ma trận của tài liệu này dành cho hệ tuyến tính, không phải dữ liệu A1.

**Phạm vi kiểm chứng:** Hai bài báo A1 được đối chiếu trực tiếp. PCAM,
DAG, phân tích work/span và các phương án triển khai là thiết kế vận
dụng. Chưa biên dịch hoặc kiểm thử CUDA và chưa benchmark.
