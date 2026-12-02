# THIẾT KẾ SONG SONG PHƯƠNG PHÁP JACOBI

**Đề tài:** Giải hệ phương trình tuyến tính song song trên GPU  
**Trạng thái:** Bản đề xuất thiết kế kỹ thuật — cần nhóm rà soát, chưa cài đặt và chưa benchmark.

Phạm vi: Jacobi cổ điển (synchronous point Jacobi) cho hệ đại số $Ax=b$, với ma trận thực, đặc, đối xứng xác định dương (SPD), lưu trữ tường minh. Thiết kế dưới đây giả định một GPU hỗ trợ CUDA và dùng một thread cho một hàng ở phiên bản cơ sở. Đây là lựa chọn đề xuất, không phải kết luận tối ưu hay cấu hình đã được kiểm chứng. 

## 1. Cơ sở lý thuyết

### 1.1. Phát biểu bài toán

Cho $A=(a_{ij})\in\mathbb R^{n\times n}$, $b\in\mathbb R^n$ và $a_{ii}\ne 0 \ \forall i$. Cần tìm $x\in\mathbb R^n$ thỏa mãn:

$$Ax=b$$ Hay ta có hệ phương trình: $$\begin{cases}
a_{11}x_1+a_{12}x_2+\cdots+a_{1n}x_n=b_1,\\
a_{21}x_1+a_{22}x_2+\cdots+a_{2n}x_n=b_2,\\
\qquad\vdots\\
a_{n1}x_1+a_{n2}x_2+\cdots+a_{nn}x_n=b_n.
\end{cases}.$$


Bộ dữ liệu chính dùng chung với Blocked Cholesky và Conjugate Gradient (CG). Ngoài tính SPD, ma trận phải thỏa điều kiện hội tụ của Jacobi.

### 1.2. Công thức lặp Jacobi

Từ phương trình thứ $i$,

$$a_{ii}x_i+\sum_{\substack{j=1\\j\ne i}}^na_{ij}x_j=b_i,$$

Suy ra công thức cập nhật:

$$x_i^{(k+1)}=\frac{1}{a_{ii}}\left(b_i-\sum_{\substack{j=1\\j\ne i}}^n a_{ij}x_j^{(k)}\right),\qquad i=1,\ldots,n.$$

Phân tích $A=D+L+U$, trong đó $D$ là phần đường chéo, $L,U$ là phần tam giác dưới và trên nghiêm ngặt của $A$. Khi đó

$$x^{(k+1)}=B_Jx^{(k)}+D^{-1}b,\qquad B_J=-D^{-1}(L+U)=I-D^{-1}A.$$

<!-- Công thức trên tương đương phương trình (2.3)–(2.4) trong [1, mục 2.2.1] và phương trình (2) trong [2, mục III.B]. Tài liệu [1] dùng quy ước $A=D-L-U$, nên cần thống nhất dấu khi đối chiếu. -->

### 1.3. Điều kiện hội tụ

Gọi $x^*$ là nghiệm chính xác và $e^{(k)}=x^{(k)}-x^*$. Vì $x^*=B_Jx^*+D^{-1}b$ nên

$$e^{(k+1)}=B_Je^{(k)},\qquad e^{(k)}=B_J^ke^{(0)}.$$

Jacobi hội tụ với mọi nghiệm khởi tạo khi và chỉ khi $\rho(B_J)<1$. Một điều kiện đủ là $A$ chéo trội nghiêm ngặt theo hàng:

$$|a_{ii}|>\sum_{j\ne i}|a_{ij}|,\quad i=1,\ldots,n.$$

Thật vậy, đặt

$$\gamma=\|B_J\|_\infty=\max_i\frac{\sum_{j\ne i}|a_{ij}|}{|a_{ii}|}.$$

Khi $\gamma<1$ thì $\rho(B_J)\leq\gamma<1$, đồng thời $\|e^{(k)}\|_\infty\leq\gamma^k\|e^{(0)}\|_\infty$.

**Lưu ý:** SPD không đủ để bảo đảm Jacobi cổ điển hội tụ. Ví dụ, ma trận cấp 3 có đường chéo bằng 1 và mọi phần tử ngoài đường chéo bằng 0.6 có các trị riêng 2.2, 0.4, 0.4 (SPD), nhưng $B_J=I-A$ có trị riêng -1.2 nên Jacobi không hội tụ với mọi nghiệm khởi tạo.

Để dùng chung dữ liệu với Cholesky và CG, đề xuất ma trận đối xứng, đường chéo dương và chéo trội nghiêm ngặt. Định lý Gershgorin bảo đảm tất cả trị riêng của ma trận đối xứng này dương; bất đẳng thức trên bảo đảm Jacobi hội tụ. Có thể điều chỉnh độ chéo trội để khảo sát tốc độ hội tụ, thay vì chỉ chọn ma trận quá dễ giải. Đây là đề xuất bộ dữ liệu, chưa chốt nguồn và kích thước.

### 1.4. Giả thuật toán tuần tự và độ phức tạp

Dùng hai vector `x_old` và `x_new` để bảo toàn toàn bộ nghiệm của vòng trước. Cách tổ chức này dựa trên Figure 2.1 của [1]. Quy ước chỉ số từ 0 trong giả thuật toán.

```text
Input: A, b, n, x0, STOP, Kmax, q
Output: x, iterations, status

x_old <- copy(x0)
allocate x_new

if STOP(A, b, x_old) is satisfied:
    return x_old, 0, converged

for k = 1,...,Kmax:
    for i = 0,...,n-1:
        sum <- 0
        for j = 0,...,n-1:
            if j != i:
                sum <- sum + A[i,j] * x_old[j]
        x_new[i] <- (b[i] - sum) / A[i,i]

    if numerical_error_detected:
        return failure, k, numerical_error

    swap(x_old, x_new)
    if k mod q == 0 or k == Kmax:
        if STOP(A, b, x_old) is satisfied:
            return x_old, k, converged

return x_old, Kmax, max_iterations
```

`STOP` là phép kiểm tra dừng theo chuẩn và ngưỡng do nhóm lựa chọn; giả thuật toán dùng lịch kiểm tra phần dư để minh họa (xem mục 3.2 và 4.2). Nếu dùng độ chênh hai nghiệm liên tiếp thì phải giữ cả hai vector tại thời điểm kiểm tra và không áp dụng kiểm tra độ chênh ở vòng 0. `q` là số nguyên dương; `Kmax` là giới hạn vòng lặp. Cách phát hiện lỗi số học cần được thống nhất khi cài đặt.

| Công việc | Chi phí |
|---|---|
| Một thành phần nghiệm | $\Theta(n)$ |
| Một vòng cập nhật toàn bộ nghiệm | $\Theta(n^2)$ |
| $K$ vòng cập nhật | $\Theta(Kn^2)$ |
| Lưu ma trận đặc | $\Theta(n^2)$ |
| Hai vector nghiệm | $2n$ phần tử |

Nếu tính lại phần dư đầy đủ tại $N_{check}$ lần kiểm tra, chi phí tính toán bổ sung là $\Theta(N_{check}n^2)$. Việc hoán đổi con trỏ có chi phí $\Theta(1)$, không sao chép nội dung vector.

## 2. Phân tích khả năng song song hóa

### 2.1. Phân tích phụ thuộc dữ liệu

Xét một vòng lặp $k\to k+1$:

$$x_i^{(k+1)}=\frac{b_i-S_i^{(k)}}{a_{ii}},\qquad S_i^{(k)}=\sum_{j\ne i}a_{ij}x_j^{(k)}.$$

Mỗi thành phần nghiệm mới chỉ phụ thuộc vào dữ liệu cố định $A,b$ và nghiệm cũ $x^{(k)}$. Các tác vụ cập nhật những hàng khác nhau không sử dụng kết quả mới của nhau và ghi vào các vị trí khác nhau. Vì vậy, chúng có thể thực hiện đồng thời trong cùng vòng lặp.

Đối với ma trận đặc tổng quát, vòng $k+2$ cần các thành phần của vòng $k+1$. Thiết kế Jacobi đồng bộ chọn ranh giới hoàn thành toàn bộ vector giữa hai vòng. Không được ghi đè nghiệm cũ trong khi tác vụ khác còn cần đọc nó. Nếu ghi đè tuần tự, phương pháp có thể biến thành một dạng Gauss–Seidel; nếu nhiều thread đọc/ghi đồng thời, có nguy cơ race condition.

```mermaid
flowchart TD
    X["Vector nghiệm cũ x(k), chỉ đọc"] --> T1["Tác vụ hàng 1"]
    X --> T2["Tác vụ hàng 2"]
    X --> TN["Tác vụ hàng n"]
    T1 --> Y["Vector nghiệm mới x(k+1)"]
    T2 --> Y
    TN --> Y
    Y --> B["Ranh giới phụ thuộc giữa hai vòng"]
    B --> N["Cập nhật vòng tiếp theo"]
```

*Sơ đồ mô tả phụ thuộc logic; các tác vụ còn nhận hàng tương ứng của A và phần tử b. Không phải sơ đồ truyền thông điệp MPI.*

### 2.2. Các cấp độ song song

| Cấp độ | Khả năng song song | Điều kiện |
|---|---|---|
| Giữa các vòng lặp $k$ | Không độc lập trong thiết kế đồng bộ đã chọn | Phải hoàn thành nghiệm cần dùng ở vòng trước |
| Giữa các hàng $i$ | Song song trực tiếp | Chỉ đọc nghiệm cũ, mỗi hàng ghi một đầu ra riêng |
| Giữa các tích theo cột $j$ trong một hàng | Có thể song song | Cần sum reduction để tổng hợp các tích |
| Kiểm tra hội tụ | Có thể song song trên các thành phần | Cần reduction toàn cục để tạo chỉ số dừng |

### 2.3. Lựa chọn phương án song song hóa

| Phương án | Cách thực hiện | Đánh đổi |
|---|---|---|
| One thread per row | Một thread cộng dồn và cập nhật một thành phần nghiệm | Dễ cài đặt, không cần reduction giữa thread trong mỗi hàng; có thể thiếu song song ở mức grid |
| One warp per row | Các lane trong warp tính các tích/tổng riêng rồi hợp nhất | Khai thác song song trong hàng, cần warp reduction và layout phù hợp |
| One block per row | Các thread trong block phối hợp tính tổng hàng | Tăng số thread có công việc, thêm chi phí reduction và đồng bộ trong block |

**Phương án cơ sở đề xuất: one thread per row.** Bài báo [2, mục III.B] dùng cách gán mỗi phương trình cho một thread; [4, mục 3.1–3.2] phân tích các cách tổ chức phép nhân ma trận–vector và giới hạn của một thread/hàng khi số hàng không đủ lớn. Lựa chọn ở đây ưu tiên dễ kiểm chứng, rõ quan hệ với PCAM và phù hợp phạm vi đồ án. Không khẳng định đây là phương án nhanh nhất.

Không bê nguyên kích thước đoạn 9, 1440 hay 256 thread/block của [2], vì chúng được chọn trên phần cứng Tesla C1060. Shared memory tiling hoặc nhiều thread/hàng là hướng tối ưu tùy chọn sau khi đo bản cơ sở.

## 3. Thiết kế thuật toán theo quy trình PCAM

### 3.1. Partitioning – Phân hoạch

**Phân hoạch theo miền dữ liệu (data/domain decomposition):** chia không gian chỉ số của ma trận theo hàng. Mỗi hàng có một thành phần đầu ra tương ứng. Không phải phân rã miền vật lý và không giả định các hàng là các hệ tuyến tính độc lập.

Để nhận diện độ song song ở mức nguyên thủy, với $i\ne j$ đặt:

$$P_{ij}^{(k)}=a_{ij}x_j^{(k)}.$$

Các phép nhân độc lập. Mỗi hàng có một phép tổng hợp các tích và một phép cập nhật:

$$S_i^{(k)}=\sum_{j\ne i}P_{ij}^{(k)},\qquad T_i^{(k)}:\ x_i^{(k+1)}=\frac{b_i-S_i^{(k)}}{a_{ii}}.$$

| Tác vụ logic | Số lượng trong một vòng cập nhật | Phạm vi |
|---|---:|---|
| Tính tích $P_{ij}$ | $n(n-1)$ | Từng phần tử ngoài đường chéo |
| Tổng hợp $S_i$ | $n$ phép giảm tổng | Từng hàng |
| Cập nhật $T_i$ | $n$ | Từng thành phần nghiệm |

Một phép giảm tổng của hàng cần kết hợp $n-1$ tích, không phải một phép cộng duy nhất. Nếu dùng cây nhị phân, với $n\geq 2$ có $n-2$ phép cộng trong mỗi hàng. Khi chưa tích tụ, có thể khai thác cả song song giữa các hàng và trong từng hàng.

**Phân rã theo chức năng:** khởi tạo và nạp dữ liệu, cập nhật nghiệm, tính chỉ số hội tụ, quyết định dừng, trả nghiệm. Các chức năng phụ thuộc theo luồng dữ liệu; không mặc định chúng chạy đồng thời.

**Lý do chọn theo hàng:** mỗi hàng của ma trận đặc có cùng số phần tử cần xét, dễ cân bằng khối lượng. Phân hoạch theo cột cũng có thể khai thác song song, nhưng cần hợp nhất các tổng từng phần của cùng một đầu ra từ nhiều nhóm. Tại giai đoạn P chưa gán tác vụ cho CUDA thread/block.

### 3.2. Communication – Giao tiếp

**Giao tiếp logic và quyền sở hữu dữ liệu:**

| Dữ liệu | Cách truy cập |
|---|---|
| $A_{i,:}, b_i, a_{ii}$ | Tác vụ hàng $i$ đọc dữ liệu cố định |
| $x^{(k)}$ | Tất cả tác vụ hàng đọc theo nhu cầu; không ghi |
| $P_{ij}$, $S_i$ | Truyền các tích đến phép tổng hợp của cùng hàng ở mức logic |
| $x_i^{(k+1)}$ | Chỉ tác vụ cập nhật hàng $i$ ghi |
| Chỉ số dừng | Tổng hợp từ tất cả thành phần liên quan |

- Trong một vòng: các tích trong mỗi hàng có phụ thuộc đến phép tổng hợp; các tác vụ cập nhật khác hàng không cần kết quả mới của nhau. Không có ghi cạnh tranh giữa các đầu ra.
- Giữa hai vòng: nghiệm mới phải được công bố đầy đủ trước khi được dùng làm nghiệm cũ. Đây là quan hệ phụ thuộc toàn cục của thiết kế đồng bộ, thực hiện qua bộ nhớ GPU và thứ tự kernel, không phải gửi thông điệp trực tiếp giữa các block.
- Dùng hai buffer `x_old`, `x_new` không chồng lấp. Tất cả phép đọc của vòng hiện tại lấy từ buffer cũ, phép ghi đưa vào buffer mới. Sau đó đổi vai trò buffer.
- Trên một CUDA stream, kernel vòng sau được xếp sau kernel vòng trước. Thứ tự này bảo đảm phụ thuộc dữ liệu mà không bắt buộc host gọi `cudaDeviceSynchronize()` ở mỗi vòng [6]. `__syncthreads()` chỉ có phạm vi một block, không thay thế được ranh giới phụ thuộc giữa các block.

**Giao tiếp kiểm tra hội tụ:** đặt $r^{(k)}=b-Ax^{(k)}$. Nếu dùng chuẩn 2, các tác vụ tính $r_i$ và đóng góp $r_i^2$, sau đó sum reduction; nếu dùng chuẩn vô cùng, thực hiện max reduction của $|r_i|$. Có thể tính đóng góp và giảm cục bộ trong từng block, sau đó giảm tiếp các kết quả cục bộ bằng một hoặc nhiều kernel. Khi chọn chuẩn 2, cần triển khai cách tính chuẩn phù hợp với miền giá trị để tránh overflow/underflow (xem [1, mục 4.2.5]). CPU chỉ nhận chỉ số vô hướng và trạng thái cần thiết khi kiểm tra dừng.

Tiêu chuẩn dừng chưa chốt: `[NHÓM XÁC NHẬN]`. Hai lựa chọn có căn cứ:

- Độ chênh hai vòng: $\|x^{(k+1)}-x^{(k)}\|_\infty\leq\varepsilon$ ([2], phương trình (3)).
- Phần dư tương đối: $\|b-Ax^{(k)}\|/\|b\|\leq\varepsilon$ khi $\|b\|>0$; xử lý trường hợp $b=0$ bằng ngưỡng tuyệt đối. Đề xuất dùng phần dư để đối chiếu chất lượng nghiệm giữa các bộ giải, dựa trên [1, mục 4.2] và kế hoạch nhóm.

Hai tiêu chuẩn không đồng nhất với sai số nghiệm. Trong số học chính xác,

$$x^{(k+1)}-x^{(k)}=D^{-1}r^{(k)},$$

và với $\gamma=\|B_J\|_\infty<1$,

$$\|x^{(k+1)}-x^*\|_\infty\leq\frac{\gamma}{1-\gamma}\|x^{(k+1)}-x^{(k)}\|_\infty.$$

Khi $\gamma$ gần 1, độ chênh nhỏ chưa bảo đảm sai số nhỏ. Cần kiểm chứng nghiệm cuối bằng phần dư tính lại từ $A,b$ gốc và sai số so với nghiệm tham chiếu nếu có.

**Giao tiếp host–device:** truyền $A,b,x^{(0)}$ lên GPU trước vòng lặp; giữ dữ liệu cố định trên GPU; truyền chỉ số hội tụ tại các vòng kiểm tra và truyền nghiệm cuối về host. Không sao chép toàn bộ ma trận hoặc vector nghiệm về host ở mỗi vòng. Đây là cách giảm chi phí truyền dữ liệu.V
<!-- , phù hợp với phân tích trong [7, mục 4.2]. -->

### 3.3. Agglomeration – Tích tụ

Từ các tác vụ nguyên thủy ở P và quan hệ giao tiếp ở C, tích tụ tất cả phép nhân, cộng dồn và cập nhật của một hàng thành một tác vụ hoàn chỉnh $T_i$.

```mermaid
flowchart LR
    P["Các tích P_ij"] --> S["Cộng dồn cục bộ S_i"]
    S --> U["Cập nhật x_new[i]"]
    subgraph T["Một tác vụ hàng T_i sau tích tụ"]
        P
        S
        U
    end
```

Nhờ đó, biến tổng trung gian có thể được giữ cục bộ (dự kiến trong thanh ghi khi biên dịch GPU), không cần lưu mảng $n(n-1)$ tích trung gian trong global memory và không cần reduction liên thread cho tổng của mỗi hàng trong bản cơ sở. Khối lượng mỗi tác vụ là $\Theta(n)$, toàn bộ vòng cập nhật có $n$ tác vụ và tổng công việc $\Theta(n^2)$.

Đánh đổi: mất song song giữa các tích của cùng hàng, nhưng giảm chi phí quản lý, trao đổi và bộ nhớ trung gian so với phương án thực thể hóa các tích riêng lẻ. Đây là lý do thiết kế bản cơ sở, không phải chứng minh thời gian thực tế giảm trên mọi GPU.

Nhóm các hàng liên tiếp thành nhóm logic $G_g$ có tối đa $B$ tác vụ (chỉ số từ 0):

$$G_g=\{T_i\mid gB\leq i<\min((g+1)B,n)\}.$$

Các nhóm cùng cần đọc nghiệm cũ; việc nhóm hàng tạo cơ hội phối hợp truy cập và tái sử dụng dữ liệu. Bản cơ sở chưa sử dụng shared memory cho vector nghiệm; lợi ích cache thực tế phải đo. Nếu chọn tiling sau này, cần cho các thread phối hợp nạp từng đoạn vector vào shared memory và đồng bộ thích hợp trước khi dùng hoặc ghi đè tile.

**Tích tụ kiểm tra dừng:** gom các đóng góp cục bộ thành kết quả reduction trên GPU, thay vì truyền toàn bộ các đóng góp về host. Không trộn lẫn phép cộng trong từng hàng (cộng dồn riêng) với reduction toàn cục của tiêu chuẩn dừng.

**Quản lý hai vector:** hoán đổi con trỏ thay cho sao chép toàn bộ vector ở mỗi vòng tiếp tục. Đây là tối ưu biểu diễn dữ liệu hỗ trợ thiết kế C/A, không phải một phép phân hoạch mới. Với $s$ byte/phần tử:

$$M_{vectors}=2ns.$$

Cả phương án copy và swap dùng hai buffer; swap không làm giảm dung lượng hai buffer. Nó tránh chuyển $ns$ byte dữ liệu hữu ích ở mỗi lần sao chép toàn bộ vector (lưu lượng đọc và ghi bộ nhớ logic khoảng $2ns$ byte, chưa tính cache và chi phí giao dịch). Số lần copy phụ thuộc quy ước dừng và cần ghi lại khi đo.

### 3.4. Mapping – Ánh xạ

Giả định CUDA trên một GPU hỗ trợ các cấu hình được chọn. Ánh xạ một tác vụ hàng $T_i$ vào một thread với chỉ số toàn cục

```cpp
i = blockIdx.x * blockDim.x + threadIdx.x;
```

Gọi $B$ là số thread/block, $G$ là số block:

$$G=\left\lceil\frac{n}{B}\right\rceil.$$

Nhóm logic $G_g$ được ánh xạ vào block $g$; thread thứ $t$ trong block xử lý hàng $i=gB+t$. Tổng số thread được launch là $GB$, trong đó $n$ thread có hàng hợp lệ và $GB-n$ thread dư. Với kernel cơ sở không có barrier trong block, thread có $i\geq n$ kết thúc ngay. Nếu thêm block-level reduction hoặc shared memory có barrier, phải tổ chức điều kiện biên để các thread tham gia barrier đúng cách (các phần tử không hợp lệ đóng góp phần tử trung hòa khi phù hợp).

**Ví dụ minh họa:** $n=1000,B=256$ thì $G=4$, launch 1024 thread, 24 thread dư. Đây chỉ là phép tính cấu hình launch, không phải số thread chạy đồng thời hay số core vật lý.

**Bố trí bộ nhớ:** ưu tiên column-major cho bản one-thread-per-row, vì các thread liên tiếp cùng bước cột $j$ đọc các địa chỉ liền kề của ma trận:

| Layout | Chỉ số phần tử $a_{ij}$ (0-based) | Truy cập của các thread hàng liền kề tại cùng $j$ |
|---|---|---|
| Row-major | `i*n + j` | Stride $n$ phần tử |
| Column-major | `j*n + i` | Stride 1 phần tử |

Column-major tạo điều kiện cho truy cập coalesced, không tự động bảo đảm đạt băng thông tối đa.

**Cân bằng tải:** ánh xạ tĩnh ở mức logic vì mỗi hàng có khối lượng gần như bằng nhau. CUDA runtime và phần cứng lập lịch block lên SM; không gán cố định thread thứ $i$ vào CUDA core vật lý thứ $i$. Khảo sát một số giá trị $B$ (ví dụ 64, 128, 256, 512 nếu hỗ trợ) sau khi biết GPU thực tế. Các giá trị này chưa phải cấu hình tối ưu hay đã chốt.

### 3.5. Bảng tổng hợp quy trình PCAM

| Giai đoạn | Quyết định thiết kế đề xuất | Lý do |
|---|---|---|
| P – Partitioning | Phân hoạch theo hàng; nhận diện tích, giảm tổng, cập nhật và chức năng kiểm tra dừng | Khai thác song song giữa các hàng và trong hàng ở mức logic |
| C – Communication | Chia sẻ nghiệm cũ chỉ đọc; hai buffer; ranh giới phụ thuộc giữa các vòng; reduction hội tụ; hạn chế H2D/D2H | Bảo đảm đúng công thức Jacobi và xác định chi phí giao tiếp |
| A – Agglomeration | Gộp tích, cộng dồn và cập nhật của cùng hàng; nhóm hàng; tổng hợp chỉ số dừng trên GPU | Giảm bộ nhớ trung gian và phối hợp liên thread; đánh đổi mức song song trong hàng |
| M – Mapping | Một thread/hàng, grid 1D; truy cập coalesced khi layout phù hợp; xử lý thread dư, ánh xạ tĩnh logic | Dễ cài đặt, kiểm thử và khảo sát cấu hình GPU |

## 4. Thuật toán song song

### 4.1. Giả thuật toán cập nhật nghiệm trên GPU

```text
Kernel JacobiUpdate(A, b, x_old, x_new, n):
    i <- blockIdx.x * blockDim.x + threadIdx.x
    if i >= n:
        return

    sum <- 0
    for j = 0,...,n-1:
        if j != i:
            sum <- sum + A[i,j] * x_old[j]

    x_new[i] <- (b[i] - sum) / A[i,i]
```

`A[i,j]` biểu thị phần tử toán học; công thức địa chỉ thực tế tùy layout đã chốt. Kernel cơ sở không cần atomic, lock hay block barrier trong pha cập nhật vì mỗi thread ghi riêng một phần tử. Giả thuật toán chưa phải mã CUDA chạy được.

### 4.2. Giả thuật toán điều khiển vòng lặp

```text
Input: A, b, n, x0, STOP, Kmax, q, B
Output: x, iterations, status

Validate inputs and allocate device buffers
Copy A, b, x0 to GPU; x_old <- device buffer containing x0
G <- ceil(n / B)

Check initial residual on GPU and return converged if satisfied
status <- max_iterations
k_done <- 0

for k = 1,...,Kmax:
    Enqueue JacobiUpdate<<<G, B, stream>>>(A, b, x_old, x_new, n)
    Check launch status
    swap(x_old, x_new)
    k_done <- k

    if k mod q == 0 or k == Kmax:
        Enqueue residual evaluation using x_old in the same stream
        Enqueue hierarchical reduction of residual norm and error flag
        Transfer scalar result/flag to host and wait for completion
        if GPU error or nonfinite result detected:
            status <- numerical_error
            break
        if STOP is satisfied:
            status <- converged
            break

Synchronize as needed, copy latest solution to host if valid
Independently verify final solution using original A, b
Free all allocated device buffers
Return solution/status, k_done
```

Cú pháp launch trong khối trên là ký hiệu giả thuật toán, không phải cú pháp CUDA C++ hoàn chỉnh. Cài đặt thực tế cần kiểm tra lỗi API/launch, lỗi thực thi tại điểm chờ, giá trị NaN/Inf và giải phóng tài nguyên cả khi lỗi. Nếu kiểm tra phần dư mỗi $q$ vòng, phải luôn kiểm tra ở giới hạn $K_{max}$; ghi riêng lý do dừng. Không báo `converged` chỉ vì đã hết số vòng. Nếu dùng độ chênh nghiệm thay phần dư trong vòng lặp, thay pha kiểm tra tương ứng và vẫn kiểm chứng phần dư cuối.

### 4.3. Phân tích độ phức tạp song song

Với thiết kế one-thread-per-row, xét riêng pha cập nhật một vòng trong mô hình work/span, bỏ qua chi phí truy cập bộ nhớ và launch:

| Đại lượng | Chi phí lý thuyết |
|---|---|
| Work $W$ | $\Theta(n^2)$ |
| Span $T_\infty$ | $\Theta(n)$ do tổng trong mỗi hàng được thực hiện tuần tự |
| Parallelism $W/T_\infty$ | $\Theta(n)$ |
| Thời gian với $p$ đơn vị xử lý lý tưởng, phân việc đều | $\Theta(n\lceil n/p\rceil)$ |
| Work của phép giảm chuẩn trên n đóng góp | $\Theta(n)$; span cây lý tưởng $\Theta(\log n)$ |

Nếu tính lại $r=b-Ax$ cho mỗi lần kiểm tra, có thêm một phép nhân ma trận–vector đặc, work $\Theta(n^2)$ mỗi lần; chi phí reduction không đại diện cho toàn bộ chi phí kiểm tra dừng.

Không đồng nhất $p$ trong mô hình với số thread đã launch trên GPU. Thời gian thực còn chịu ảnh hưởng của băng thông, occupancy, độ trễ launch, chi phí đồng bộ, truyền dữ liệu và độ chính xác số. Speedup CPU–GPU phải tính từ thời gian đo cùng phạm vi. Efficiency $S_p/p$ cần quy ước tài nguyên đồng nhất phù hợp; không lấy threads/block làm số core vật lý. Cách đáp ứng chỉ tiêu efficiency: `[NHÓM XÁC NHẬN]`.

### 4.4. Ưu điểm và hạn chế

- **Ưu điểm:** cập nhật theo hàng độc lập; dễ đối chiếu với thuật toán tuần tự; một chủ thể ghi mỗi đầu ra; tránh ghi đè nghiệm cũ; ít bộ nhớ trung gian; có thể kiểm tra ảnh hưởng của layout, buffer và lịch kiểm tra dừng.
- **Hạn chế:** số tác vụ hàng chỉ là $n$, có thể chưa đủ khai thác GPU; mỗi thread cộng dồn tuần tự; phép nhân ma trận–vector đặc thường chịu giới hạn băng thông; kiểm tra phần dư có thể tốn thêm một lượt đọc ma trận; Jacobi có thể hội tụ chậm hoặc không hội tụ nếu không đủ điều kiện.

**Kiểm thử và thực nghiệm cần thực hiện (chưa chạy):**

| Kiểm thử/thí nghiệm | Mục đích |
|---|---|
| Hệ nhỏ có nghiệm biết trước; so sánh sau từng vòng | Xác minh công thức và CPU/GPU với dung sai thích hợp |
| Ma trận SPD chéo trội; ca SPD không hội tụ ngoài bộ benchmark chính | Kiểm tra điều kiện áp dụng và xử lý giới hạn vòng |
| n không chia hết B; số vòng chẵn/lẻ; nghiệm đầu đã đạt chuẩn | Kiểm tra biên, buffer cuối và trạng thái trả về |
| Copy so với pointer swap, giữ nguyên dữ liệu và lịch dừng | Đo chi phí sao chép, dung lượng và tính đúng đắn |
| Kiểm tra mỗi vòng so với mỗi q vòng | Đo số vòng, số lần kiểm tra, reduction, chờ host và chất lượng nghiệm cuối |
| CPU/GPU trên ít nhất 3 kích thước và 5 lượt/cấu hình | Đo thời gian tổng/pha giải, median, độ phân tán, speedup và efficiency theo quy ước phù hợp |

Ví dụ kiểm thử lý thuyết: $A=\begin{bmatrix}4&1&1\\1&5&1\\1&1&6\end{bmatrix}$, $b=(9,14,21)^T$, $x^*=(1,2,3)^T$. Với $x^{(0)}=0$, theo công thức Jacobi, $x^{(1)}=(9/4,14/5,7/2)^T$ và $x^{(2)}=(27/40,33/20,319/120)^T$. Đây là giá trị kỳ vọng suy ra bằng công thức, không phải kết quả chạy chương trình.

## 5. Tài liệu tham khảo

[1] Barrett, R. và cộng sự. *Templates for the Solution of Linear Systems: Building Blocks for Iterative Methods*. SIAM, bản điện tử được cung cấp (`Jacobi.pdf`). Mục 2.2.1, Figure 2.1 (tr. 7–8 theo số trang sách), mục 2.4 (tr. 27–28), mục 4.2 (tr. 51–56), mục 4.4.1–4.4.3 (tr. 67–69). Dùng làm căn cứ công thức, hai vector nghiệm, kiểm tra dừng và các phép toán song song.

[2] Zhang, Z., Miao, Q., & Wang, Y. (2009). *CUDA-Based Jacobi’s Iterative Method*. International Forum on Computer Science-Technology and Applications, 259–262. [DOI: 10.1109/IFCSTA.2009.68](https://doi.org/10.1109/IFCSTA.2009.68). Mục III.B, phương trình (2)–(3), Figure 2, mục IV. Dùng làm căn cứ cách gán mỗi phương trình cho một thread; các tham số và kết quả đo của bài báo không được coi là kết quả của nhóm.

[3] Slide môn Tính toán song song, `Bai 3_2(1).pdf`, mục 5.3–5.6: phân hoạch, truyền thông, tích tụ và ánh xạ. Căn cứ phương pháp luận PCAM theo học phần.

[4] Sørensen, H. H. B. (2012). *High-Performance Matrix-Vector Multiplication on the GPU*. Euro-Par 2012. [PDF](https://gpulab.compute.dtu.dk/papers/Sorensen2012_Euro-Par.pdf). Mục 3.1–3.2: các phương án ánh xạ phép nhân ma trận–vector và giới hạn của one-thread-per-row.

[5] Foster, I. (1995). *Designing and Building Parallel Programs*. Addison-Wesley. Chương 2: Designing Parallel Algorithms. [PDF](https://edoras.sdsu.edu/~mthomas/docs/foster/Foster_Designing_and_Building_Parallel_Programs.pdf); [tóm tắt của Cornell Virtual Workshop](https://cvw.cac.cornell.edu/parallel/thinking-big/parallelization-strategy).

[6] NVIDIA. *CUDA Programming Guide*: [Writing SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html), [Asynchronous Execution](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-programming-guide/02-basics/asynchronous-execution.html). Căn cứ coalescing, tổ chức thread và thứ tự công việc trong stream. Phiên bản CUDA dùng để triển khai thực tế chưa chốt.

[7] Fujimoto, N. (2008). *Faster Matrix-Vector Multiplication on GeForce 8800GTX*. IEEE IPDPS, LSPP Workshop. [PDF](https://www.nvidia.com/docs/IO/47905/fujimoto_lspp2008.pdf). Mục 4.2: vận dụng nhân ma trận–vector vào Jacobi và giữ ma trận trên GPU qua nhiều vòng lặp.

