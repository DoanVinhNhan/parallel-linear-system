# Công khai việc sử dụng AI

Nhật ký ghi nhận các lượt trao đổi về chọn đề tài và lập kế hoạch. Các ô [ĐIỀN] dành cho người sử dụng hoặc nhóm. Lịch sử chi tiết hơn nằm trong [history-8-11-2026.md](ai-history/history-8-11-2026.md).

## 1. Chọn đề tài và phạm vi

- **Thời gian** — 24–25/10/2026, theo ngữ cảnh ngày hiển thị trong cuộc trò chuyện.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex (GPT-6.1 Sol).
- **Mục đích** — So sánh các chủ đề môn học và tìm mối liên hệ để hiểu bộ giải Neko (Framework CFD mà Đoàn Vĩnh Nhân đang contributor).
- **Prompt chính** — Chủ đề nào liên quan nhất đến Neko, giải tích số và CFD? Nên chỉ giải \(Ax=b\) hay xét thêm một phương trình cụ thể? Có các họ thuật toán nào?
- **Kết quả** — AI đề xuất Chủ đề 1, từng đề xuất Poisson 2D và thu hẹp sớm vào Jacobi/Gauss–Seidel, sau đó liệt kê các họ thuật toán khi người dùng yêu cầu.
- **Phần đã sử dụng** — Chủ đề giải hệ tuyến tính và phân loại thuật toán làm cơ sở thảo luận.
- **Chỉnh sửa của người dùng** — Đặt trọng tâm vào tính toán song song, giữ bài toán \(Ax=b\) ở dạng đại số, giữ Neko làm ngữ cảnh để học và yêu cầu mở lại lựa chọn thuật toán. Người dùng cũng yêu cầu tách phân hoạch ma trận khỏi phân rã miền vật lý.
- **Kiểm chứng** — Phạm vi được đối chiếu với yêu cầu Chủ đề 1 trong tài liệu môn học khi soạn kế hoạch. Chưa có kiểm thử hay số liệu thực nghiệm.
- **Commit/issue liên quan** — Không.

## 2. Chọn ba thuật toán và bộ dữ liệu chung

- **Thời gian** — 08/11/2026, theo ngày hiển thị trong cuộc trò chuyện.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex (GPT-6.1 Sol).
- **Mục đích** — Xác định các bộ giải trong Neko và chọn một đại diện cho mỗi họ để so sánh trong đồ án.
- **Prompt chính** — Có những thuật toán song song nào cho \(Ax=b\), Neko đang dùng cái nào, và nên chọn thuật toán đại diện nào cho từng họ? CG yêu cầu SPD phải không? Sparse, matrix-free và preconditioner có thuộc phạm vi không?
- **Kết quả** — AI đề xuất Blocked Cholesky, Jacobi và CG trên cùng bộ ma trận SPD chéo trội nghiêm ngặt. AI đề xuất để sparse, matrix-free và tiền điều kiện ở phần mở rộng.
- **Phần đã sử dụng** — Bộ ba thuật toán và bộ dữ liệu chung đi vào kế hoạch. Các phần mở rộng được đánh dấu tùy chọn.
- **Chỉnh sửa của người dùng** — Xác nhận dùng chung bộ SPD, chốt GPU làm nền tảng song song và chốt phần mở rộng ở mức tùy chọn.
- **Kiểm chứng** — Phần mô tả Neko đã đối chiếu các tệp src/krylov/krylov_fctry.f90, src/krylov/precon_fctry.f90 và examples/tgv/tgv.case trong bản mã nguồn cục bộ. Điều kiện SPD và chéo trội được ghi thành yêu cầu cho bộ sinh. Bộ sinh, mã giải và benchmark đang ở mức kế hoạch.
- **Commit/issue liên quan** — Không.

## 3. Soạn tài liệu kế hoạch và nhật ký

- **Thời gian** — 08/11/2026, theo ngày của bản lịch sử được yêu cầu.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex (GPT-6.1 Sol).
- **Mục đích** — Soạn, chỉnh sửa và tổ chức kế hoạch LaTeX/PDF, hướng dẫn AI, nhật ký sử dụng AI và bản tổng hợp cuộc trò chuyện.
- **Prompt chính** — Lập kế hoạch cho ba bộ giải GPU trên tập SPD dựa trên đề môn học. Nêu các bước thực hiện trong phần tóm tắt, xác định cấu hình thử nghiệm, công thức đo và thông tin cần lưu cho mỗi lượt chạy. Quy định cách cập nhật nhật ký AI trước mỗi commit.
- **Kết quả** — Tạo kế hoạch và tài liệu AI, sau đó sắp xếp kế hoạch trong `human-doc/`, tài liệu AI trong `ai/` và README ở thư mục gốc. Bổ sung quy tắc gộp hoặc mở mục nhật ký theo thời gian và khối lượng công việc, đồng thời quy định cách ghi commit sắp tạo khi mã Git chưa có.
- **Phần đã sử dụng** — Bản kế hoạch có phần tóm tắt, công thức đo và lược đồ lưu sai số theo từng chuẩn. Quy tắc cập nhật nhật ký được ghi trong `AI_INSTRUCTION.md` và áp dụng khi chuẩn bị lượt commit này.
- **Chỉnh sửa của nhóm** — Để mở nguồn ma trận và đánh dấu chỗ nhóm tự điền bốn đầu mục PCAM cho từng thuật toán, số lượng chuẩn, loại chuẩn và tiêu chuẩn dừng.
- **Kiểm chứng** — Đối chiếu PCAM, bài chung, số kích thước, số lượt đo và khai báo AI với văn bản đề. Biên dịch LaTeX và kiểm tra bố cục các bản PDF. Đối chiếu liên kết tới mẫu nhật ký và kiểm tra các thay đổi Markdown trước khi commit. Công thức và lược đồ bản ghi dùng cho thí nghiệm dự kiến. [ĐIỀN người duyệt và bằng chứng kiểm chứng của nhóm].
- **Commit/issue liên quan** — `2e37f0f` (Initial commit), `209afb7` (add abstract), `9acd038` (change doc), `0f316a9` (change doc), `5c1730a` (change instruction), `d32d00b` (change instruction).

## 4. Lập outline công việc
- **Thời gian** — 09/11/2026.
- **Người sử dụng** — Đặng Thị Thùy Dương.
- **Công cụ/mô hình** — ChatGPT (GPT-6).
- **Mục đích** — Tổng hợp các công việc cần thực hiện cho báo cáo cuối kì môn Tính toán song song..
- **Prompt chính hoặc bản tóm tắt** — Đối chiếu đề bài với kế hoạch của nhóm, liệt kê các công việc theo trình tự thực hiện và chuyển thành bảng Markdown.
- **Kết quả** — Đề xuất bảng outline gồm 16 công việc từ chuẩn bị môi trường đến hoàn thiện báo cáo.
- **Phần đã sử dụng** — Nội dung bảng human-doc/outline_table.md.
- **Chỉnh sửa của nhóm** — Chưa chỉnh sửa.
- **Kiểm chứng** — Đã đối chiếu nội dung outline với đề bài được cung cấp, ke-hoach.pdf và AI_INSTRUCTION.md. Chưa lập trình hoặc chạy thực nghiệm.
- **Commit/issue liên quan** — `66a1f6b` (add outline_table), `fb852eb` (update checklist and outline).

## 5. Thêm hướng dẫn cho Codex

- **Thời gian** — 11/11/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex (GPT-6.1 Sol).
- **Mục đích** — Đồng bộ kho đồ án và chỉ rõ tài liệu, phạm vi công việc và quy trình ghi nhật ký cho Codex.
- **Prompt chính** — Pull repo, tạo `AGENTS.md` ở thư mục gốc, cập nhật các dấu tạm của commit trước trong `AI_USAGE.md`, rồi commit và push.
- **Kết quả** — Thêm `AGENTS.md` và cập nhật mã commit trong mục 3 và 4.
- **Phần đã sử dụng** — Hướng dẫn ở gốc repo trỏ đến kế hoạch, checklist, outline và quy trình sử dụng AI.
- **Chỉnh sửa của nhóm** — Yêu cầu chốt các mã commit từ lịch sử Git trước khi tạo commit mới.
- **Kiểm chứng** — Kiểm tra các đường dẫn trong `AGENTS.md` và đối chiếu mã, thông điệp và tệp thay đổi của các commit liên quan.
- **Commit/issue liên quan** — `0c16622` (add AGENTS.md).

## 6. Tìm và lập danh mục tài liệu tham khảo

- **Thời gian** — 12/11/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex (GPT-6.1 Sol).
- **Mục đích** — Tìm nguồn lý thuyết và triển khai cho Blocked Cholesky, Jacobi và Conjugate Gradient.
- **Prompt chính** — Tìm paper hoặc giáo trình phù hợp để đọc và trích dẫn, tải các nguồn có thể truy cập về máy và thêm BibTeX cùng danh mục có chú thích vào kho.
- **Kết quả** — Lập danh mục tám nguồn, gồm bảy bài báo hoặc tài liệu học thuật và một mẫu mã NVIDIA. Tải sáu PDF và mã mẫu vào Downloads. Với bài Jacobi của Zhang và cộng sự, lưu dữ liệu trích dẫn Crossref và liên kết IEEE Xplore vì chưa lấy được toàn văn.
- **Phần đã sử dụng** — Khóa trích dẫn và ghi chú về các mục liên quan đến lý thuyết, triển khai GPU, hội tụ và đồng bộ trong `references/`.
- **Chỉnh sửa của nhóm** — Yêu cầu lưu các tệp tải về bên ngoài kho và chỉ đưa danh mục cùng BibTeX vào `references/`.
- **Kiểm chứng** — Đối chiếu thông tin trích dẫn với nhà xuất bản hoặc bản ghi DOI, kiểm tra tiêu đề của sáu PDF, đối chiếu khóa với danh mục và chạy BibTeX cho cả tám mục.
- **Commit/issue liên quan** — `5f099a9` (add references).

## 7. Nghiên cứu và thiết kế PCAM cho phương pháp Jacobi

- **Thời gian** — 29/11-02/12/2026.
- **Người sử dụng** — Đặng Thị Thùy Dương.
- **Công cụ/mô hình** — ChatGPT (GPT-6.2).
- **Mục đích** — Nghiên cứu phương pháp Jacobi và xây dựng quy trình thiết kế thuật toán song song trên GPU theo PCAM..
- **Prompt chính hoặc bản tóm tắt** — Đọc và phân tích các tài liệu về Jacobi, đối chiếu với kiến thức PCAM trong slide môn học, tìm thêm tài liệu kỹ thuật khi cần thiết. Đồng thời, phân tích phụ thuộc dữ liệu, lựa chọn phương án song song hóa và xây dựng quy trình PCAM.
- **Kết quả** — AI đề xuất sử dụng Jacobi cổ điển với phương án one-thread-per-row, double buffering, pointer swapping, reduction trên GPU và đồng bộ giữa các vòng lặp thông qua thứ tự kernel trong cùng CUDA stream. AI hỗ trợ xây dựng giả thuật toán, phân tích độ phức tạp và tổng hợp tài liệu tham khảo.
- **Phần đã sử dụng** — Bản dự thảo tài liệu `human-doc/jacobi_pcam.md`, gồm cơ sở lý thuyết, phân tích khả năng song song hóa, quy trình PCAM, giả thuật toán song song và tài liệu tham khảo.
- **Chỉnh sửa của nhóm** — Chỉnh sửa lại các kĩ thuật cho đúng chuẩn công thức hơn.
- **Kiểm chứng** — Đã đối chiếu nội dung với tài liệu Templates for the Solution of Linear Systems, CUDA-Based Jacobi's Iterative Method và các nguồn kỹ thuật bổ sung được liệt kê trong tài liệu. Chưa biên dịch, chạy kiểm thử, profiling hoặc benchmark.
- **Commit/issue liên quan** — `5bc876a` (add jacobi pcam design) và `c493318` (update AI usage for Jacobi).

## 8. Viết lại tài liệu PCAM Jacobi

- **Thời gian** — 03/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Viết lại phần PCAM của Jacobi theo hướng độc lập với phần cứng và tách riêng các phương án triển khai trên GPU bằng CUDA.
- **Prompt chính hoặc bản tóm tắt** — Làm rõ quan hệ phụ thuộc giữa các phần tử của vector nghiệm qua từng vòng lặp, phạm vi giao tiếp và đồng bộ giữa các tác vụ; đọc lại tài liệu tham khảo; không mặc định một thread xử lý một hàng trong phần PCAM; trình bày riêng các phương án ánh xạ lên GPU và sửa các thuật ngữ dịch chưa tự nhiên.
- **Kết quả** — Viết lại `human-doc/jacobi_pcam.md` thành hai lớp: thiết kế PCAM độc lập với phần cứng và các phương án triển khai CUDA. Tài liệu so sánh bốn cách phân công công việc trên GPU, nêu phương án cơ sở và các phương án cần đo thử.
- **Phần đã sử dụng** — Nội dung phân tích, giả thuật toán và bảng so sánh các phương án triển khai trong `human-doc/jacobi_pcam.md`.
- **Chỉnh sửa của nhóm** — Yêu cầu PCAM chỉ mô tả cấu trúc thuật toán, không gắn sẵn với thread hoặc CUDA; phần triển khai phần cứng được đặt sau PCAM. Nhóm cũng yêu cầu thay các cách dịch máy và thuật ngữ gượng bằng tiếng Việt tự nhiên hơn. Hoạt ảnh minh họa không được duyệt nên không đưa vào commit.
- **Kiểm chứng** — Đã đối chiếu các khẳng định với nguồn được liệt kê trong tài liệu, kiểm tra công thức ví dụ Jacobi, rà soát cấu trúc Markdown, số cặp dấu phân cách công thức và khối mã, rồi chạy `git diff --check`. Chưa cài đặt bộ giải, chạy benchmark hoặc tạo số liệu thực nghiệm.
- **Commit/issue liên quan** — `51231e4` (edit jacobi PCAM).

## 9. Nghiên cứu và thiết kế PCAM cho phương pháp Blocked Cholesky

- **Thời gian** — 05/12-06/12/2026.
- **Người sử dụng** — Đặng Thị Thùy Dương.
- **Công cụ/mô hình** — ChatGPT (GPT-6.2).
- **Mục đích** — Nghiên cứu phương pháp Blocked Cholesky và xây dựng quy trình thiết kế thuật toán song song theo PCAM cho bài toán giải hệ phương trình tuyến tính với ma trận đặc, đối xứng xác định dương (SPD).
- **Prompt chính hoặc bản tóm tắt** — Đọc và phân tích các bài báo về Cholesky trên GPU và thuật toán đại số tuyến tính. Xây dựng cơ sở lý thuyết, phân tích phụ thuộc dữ liệu, lựa chọn phương án song song hóa, thiết kế PCAM, giả thuật toán và phân tích độ phức tạp. Sử dụng tài liệu Jacobi của nhóm làm mẫu trình bày, bảo đảm tách biệt thiết kế PCAM độc lập với phần cứng và các phương án triển khai trên GPU bằng CUDA.
- **Kết quả** — AI đề xuất phương pháp Right-Looking Blocked Cholesky, phân tích các tác vụ POTRF, TRSM, SYRK và GEMM; xây dựng đồ thị phụ thuộc dữ liệu (DAG), quy trình PCAM, giả thuật toán song song độc lập với phần cứng, tổng công việc (work) và đường tới hạn (span). Đồng thời, đề xuất và so sánh các phương án triển khai trên GPU, bao gồm phân tích nhân tử Cholesky, giải tiến, giải lùi, tổ chức bộ nhớ và cơ chế đồng bộ.
- **Phần đã sử dụng** — Bản dự thảo `human-doc/cholesky_pcam.md`, gồm 6 mục: cơ sở lý thuyết, phân tích khả năng song song hóa, thiết kế PCAM độc lập với phần cứng, các phương án triển khai trên GPU bằng CUDA, kiểm thử và thiết kế thực nghiệm, tài liệu tham khảo.
- **Chỉnh sửa của nhóm** — Định hướng lựa chọn thuật toán, phạm vi bài toán và yêu cầu tách biệt phương pháp luận PCAM với framework, kiến trúc phần cứng cụ thể. Các lựa chọn kỹ thuật và cấu hình triển khai vẫn cần nhóm rà soát, xác nhận.
- **Kiểm chứng** — AI đã đối chiếu nội dung với hai bài báo của Haidar et al. (2017), Buttari et al. (2009), slide PCAM của môn học và các tài liệu kỹ thuật bổ sung. Tài liệu ghi nhận kết quả mô phỏng logic bằng NumPy FP64 trên 108 tổ hợp tham số, kiểm tra phần dư, sai số phân tích nhân tử và sai số nghiệm. Nhóm chưa kiểm chứng độc lập các kết quả mô phỏng; chưa biên dịch CUDA, kiểm thử thực thi song song, profiling hoặc benchmark.
- **Commit/issue liên quan** — `29de86e` (Update AI usage, add AI history and Cholesky PCAM documentation), `e7ac9b6` (Update CG PCAM documentation) và `ef90b10` (Update Cholesky PCAM documentation).

## 10. Nghiên cứu và thiết kế PCAM cho phương pháp Conjugate Gradient (CG)
- **Thời gian** — 06/12-07/12/2026.
- **Người sử dụng** — Đặng Thị Thùy Dương.
- **Công cụ/mô hình** — ChatGPT (GPT-6.2).
- **Mục đích** — Nghiên cứu phương pháp Conjugate Gradient và xây dựng quy trình thiết kế thuật toán song song theo PCAM cho bài toán giải hệ phương trình tuyến tính có ma trận đặc, đối xứng xác định dương (SPD).
- **Prompt chính hoặc bản tóm tắt** — Đọc các tài liệu về CG, xây dựng cơ sở lý thuyết, phân tích hội tụ, phụ thuộc dữ liệu, PCAM, giả thuật toán và độ phức tạp. Tách riêng thiết kế thuật toán độc lập với phần cứng và các phương án triển khai trên GPU bằng CUDA, không đưa các chi tiết framework vào phần PCAM.
- **Kết quả** — AI đề xuất CG cổ điển không tiền điều kiện cho ma trận đặc SPD. Phân tích hàm toàn phương, hướng liên hợp, không gian Krylov, cận hội tụ, phần dư truy hồi và phần dư thật; xây dựng DAG, phân hoạch tác vụ nguyên thủy, giao tiếp, gộp và ánh xạ tổng quát, giả thuật toán độc lập với phần cứng, work/span. Tách riêng các phương án GEMV, reduction, cập nhật vector và điều phối hệ số trên host/device bằng CUDA. Làm rõ hai phép tích vô hướng bắt buộc mỗi vòng và sự khác biệt giữa giảm tần suất kiểm tra dừng với giảm số lần tổng hợp toán học.
- **Phần đã sử dụng** — Bản dự thảo human-doc/cg_pcam.md, gồm 6 mục: cơ sở lý thuyết, phân tích khả năng song song hóa, thiết kế PCAM độc lập với phần cứng, các phương án triển khai trên GPU bằng CUDA, kiểm thử và thiết kế thực nghiệm, tài liệu tham khảo. 
- **Chỉnh sửa của nhóm** — Định hướng phạm vi ma trận đặc SPD, các lựa chọn kỹ thuật, chuẩn, ngưỡng dừng, kiểu số, chính sách thư viện và kết quả rà soát độc lập.
- **Kiểm chứng** — AI đã đối chiếu các công thức với Hestenes và Stiefel (1952), Shewchuk (1994), Trotter et al. (2025), slide PCAM và tài liệu CUDA/cuBLAS. AI đã chạy mô phỏng logic tuần tự NumPy FP64 trên 144 tổ hợp tham số, tất cả đạt assertion kiểm tra; thêm 8 assertion trường hợp biên. Phần dư tương đối lớn nhất 8.669277e-11, sai số nghiệm tương đối lớn nhất 9.278952e-11. Các kết quả này chưa được nhóm kiểm chứng độc lập.
- **Commit/issue liên quan** — `9921684` (Update AI usage, add AI history and cg PCAM documentation), `e7ac9b6` (Update CG PCAM documentation) và `87a3493` (Update CG PCAM documentation).

## 11. Rà soát và sửa tài liệu Blocked Cholesky và CG

- **Thời gian** — 07/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Kiểm tra hai tài liệu Cholesky và CG theo cấu trúc đã chốt ở tài liệu Jacobi, sửa lỗi toán học, cách diễn đạt và trạng thái kiểm chứng trước khi đưa vào báo cáo.
- **Prompt chính hoặc bản tóm tắt** — Kiểm tra toàn bộ nội dung mới từ các commit Cholesky/CG, trình bày lại nội dung, đối chiếu format với tài liệu Jacobi và sửa những điểm không nhất quán. PCAM phải độc lập với phần cứng; các phương án CUDA phải đặt riêng; thuật ngữ tiếng Việt cần tự nhiên; không giữ số liệu chưa có mã hoặc bản ghi tái lập như kết quả đã xác nhận.
- **Kết quả** — Giữ cấu trúc sáu mục thống nhất cho `human-doc/cholesky_pcam.md` và `human-doc/cg_pcam.md`. Sửa phần tử thứ hai của phần dư CG sau vòng đầu từ giá trị sai thành $66/75$; chuẩn hóa cách diễn đạt trong PCAM và phần CUDA; chuyển các số liệu mô phỏng chưa có script/log thành kịch bản kiểm tra cần tái lập. Bổ sung lịch sử Cholesky ngày 06/12 và cập nhật trạng thái rà soát ngày 07/12.
- **Phần đã sử dụng** — Hai tài liệu PCAM đã sửa, mục nhật ký này và hai tệp lịch sử `ai/ai-history/history-6-12-2026.md`, `ai/ai-history/history-7-12-2026.md`.
- **Chỉnh sửa của nhóm** — Yêu cầu dùng bản Jacobi làm chuẩn trình bày, không trộn PCAM với CUDA và không dùng các thuật ngữ dịch máy hoặc kết quả chưa có bằng chứng tái lập.
- **Kiểm chứng** — Đã chạy `git diff --check`; kiểm tra số cặp dấu phân cách công thức và khối mã; dùng phép tính độc lập để xác nhận ví dụ CG hội tụ đúng về $x^\star=(1,2)^T$ và ví dụ Cholesky tái tạo đúng $A=LL^T$, $Ax^\star=b$. Chưa biên dịch CUDA hoặc chạy benchmark.
- **Commit/issue liên quan** — `6afd120` (check and fix blocked cholesky and CG).

## 12. Khởi tạo cấu trúc mã nguồn, dữ liệu và kiểm thử

- **Thời gian** — 08/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex (GPT-6.2).
- **Mục đích** — Khởi tạo khung thư mục cho mã nguồn, dữ liệu, kiểm thử và benchmark của bài tích vô hướng cùng ba bộ giải Blocked Cholesky, Jacobi và CG.
- **Prompt chính hoặc bản tóm tắt** — Đề xuất cấu trúc repo nhưng chưa viết nội dung mã hoặc thuật toán; tạo các thư mục và tệp rỗng; cấu trúc hiện tại chỉ có CPU và CUDA nhưng phải cho phép bổ sung OpenMP hoặc MPI sau này mà không phải tổ chức lại repo.
- **Kết quả** — Tạo các khu vực `include/`, `src/`, `apps/`, `tests/`, `data/`, `configs/`, `benchmarks/`, `results/`, `scripts/` và `cmake/`. Mỗi thuật toán có phần dùng chung và hai backend `cpu/`, `cuda/`; dữ liệu được dùng chung giữa các bộ giải; kiểm thử, cấu hình thí nghiệm, dữ liệu đầu vào và kết quả được tách riêng. Thêm các tệp `CMakeLists.txt` rỗng để giữ vị trí cho hệ thống build và `.gitkeep` rỗng để Git theo dõi các thư mục chưa có nội dung.
- **Phần đã sử dụng** — Toàn bộ khung thư mục mới và quy tắc bỏ qua sản phẩm build, dữ liệu sinh tạm, cache cùng log trong `.gitignore`.
- **Chỉnh sửa của nhóm** — Nhóm yêu cầu không tạo sẵn thư mục `openmp/` hoặc `mpi/`; khả năng mở rộng được giữ bằng cách đặt các backend hiện có ngang hàng và tách giao diện dùng chung khỏi phần triển khai.
- **Kiểm chứng** — Kiểm tra cây thư mục và kích thước các tệp giữ chỗ; chạy `git diff --check`; rà soát danh sách staged trước khi commit. Không biên dịch hoặc chạy kiểm thử vì commit này chỉ chứa khung rỗng, chưa có mã thực thi.
- **Commit/issue liên quan** — `f09787d` (init source).

## 13. Tìm, đánh giá và chuẩn hóa dữ liệu benchmark

- **Thời gian** — 08/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex (GPT-6.2).
- **Mục đích** — Tìm dữ liệu ứng dụng có nguồn gốc rõ ràng cho Blocked Cholesky, Jacobi và CG; sàng lọc điều kiện số và hội tụ; tải, chuẩn hóa và tổ chức dữ liệu theo cấu trúc repo để có thể tái lập.
- **Prompt chính hoặc bản tóm tắt** — Tra cứu nguồn trên internet và trong tài liệu tham khảo; chọn một hoặc nhiều nguồn đủ số lượng, chất lượng, miền ứng dụng và kích thước; không đưa dữ liệu vào trước khi đánh giá SPD và Jacobi; chuẩn hóa nhiều đầu vào về một định dạng chung. Sau khi hoàn tất, thêm tài liệu trong `human-doc/`, `data/README.md`, cập nhật nhật ký, commit và push với thông điệp `add data`.
- **Kết quả** — Chọn SuiteSparse Matrix Collection, giấy phép CC BY 4.0. Tải tám tệp nén Matrix Market đã khóa SHA-256, tạo tám biến thể giữ nguyên ma trận nguồn và hai ma trận con chính của `Norris/fv1`. Chuẩn hóa thành 10 gói FP64 little-endian, ma trận đặc theo hàng nén gzip, kèm `b`, `x_ref`, `x0` và `metadata.json`. Chốt bộ đo chung gồm `n=1024,4096,9604`; tách các ca Jacobi hội tụ, hội tụ chậm và phân kỳ. Loại `Bai/mhd3200b` và `Boeing/msc01050` khỏi bộ ban đầu vì gần suy biến hoặc thiếu hạng số trong FP64.
- **Phần đã sử dụng** — Dữ liệu gốc và chuẩn hóa trong `data/external/suitesparse/`; hai manifest trong `data/manifests/`; script `scripts/data/prepare_suitesparse.py`; hướng dẫn `data/README.md`; phân tích `human-doc/data_benchmark.md`; mục nguồn dữ liệu trong `references/README.md` và hai trích dẫn mới trong `references/refs.bib`.
- **Chỉnh sửa của nhóm** — Yêu cầu ưu tiên dữ liệu bên ngoài có ý nghĩa trước dữ liệu tự sinh; dữ liệu phải đặt ngay ngắn trong repo, có README và tài liệu riêng; mọi thay đổi phải được ghi vào AI_USAGE rồi commit, push. Bộ tự sinh được để lại cho giai đoạn sau.
- **Kiểm chứng** — Đã chạy trọn quy trình tải, chuẩn hóa và đọc ngược 10/10 gói. Lệnh `python3 scripts/data/prepare_suitesparse.py verify` xác nhận checksum tệp nén nguồn, checksum ma trận sau giải nén, độ dài vector và phần dư; `nasa2910` và `sts4098` có phần dư tương đối 2 lần lượt khoảng `6,958e-15` và `2,607e-14`, các hệ tạo `b=Ax_ref` khớp ở mức biểu diễn. Đã giải nén thử ca `n=1024` và xác nhận đúng 8.388.608 byte; kiểm tra hai manifest bằng `python3 -m json.tool`, kiểm tra cú pháp script bằng `python3 -m py_compile`, kiểm tra cặp dấu khối mã và chạy `git diff --check`. Đây là kiểm chứng dữ liệu, chưa phải kết quả chạy các bộ giải CPU/GPU hay benchmark hiệu năng.
- **Commit/issue liên quan** — `f40a7e9` (add data).

## 14. Lập kế hoạch dựng nền tảng thực thi và benchmark

- **Thời gian** — 08/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex (GPT-6.2).
- **Mục đích** — Làm rõ toàn bộ kế hoạch dựng môi trường, hệ thống build và các thành phần dùng chung trước khi cài đặt bài tích vô hướng cùng ba bộ giải.
- **Prompt chính hoặc bản tóm tắt** — Đánh giá Kaggle T4 x2, Lightning AI A100 và RunPod A100; ước tính thời gian benchmark; đề xuất cách thử lần lượt nhiều nhà cung cấp và lưu riêng kết quả; hoãn PCAM tích vô hướng để ưu tiên dựng nền tảng. Sau khi thống nhất hướng đi, tạo một tài liệu Markdown chi tiết trong repo, cập nhật nhật ký, commit và push với thông điệp `prepare enviroment`.
- **Kết quả** — Tạo `human-doc/ke-hoach-nen-tang.md`, mô tả mục tiêu và phạm vi, các quyết định kỹ thuật, môi trường mục tiêu, kiến trúc Python/C++/CUDA, bố cục tệp, CMake presets, mô hình dữ liệu, I/O, kiểm tra nghiệm, đo thời gian, runner, bản ghi môi trường, cách lưu kết quả theo nhà cung cấp, kiểm thử, phụ thuộc, các giai đoạn triển khai, rủi ro, định nghĩa hoàn thành và ước tính thời gian. Tài liệu đặt Kaggle làm tầng thử miễn phí, Lightning AI làm tầng A100 ưu tiên khi có credit và RunPod làm tầng trả phí cuối cùng.
- **Phần đã sử dụng** — Tài liệu kế hoạch nền tảng trong `human-doc/ke-hoach-nen-tang.md` và mục nhật ký này.
- **Chỉnh sửa của nhóm** — Nhóm chốt hướng thử nhiều dịch vụ từ miễn phí đến trả phí, lưu kết quả riêng từng môi trường và thực hiện PCAM tích vô hướng sau giai đoạn dựng nền tảng.
- **Kiểm chứng** — Đối chiếu kế hoạch với cấu trúc repo hiện có, `human-doc/ke-hoach.tex`, bộ dữ liệu đã chuẩn hóa và quy định trong `AGENTS.md`; kiểm tra cấu trúc tiêu đề, khối mã Markdown, liên kết đường dẫn nội bộ và chạy `git diff --check`. Đây là tài liệu kế hoạch, chưa có CMake, mã CPU/CUDA, kiểm thử thực thi hoặc số liệu benchmark mới.
- **Commit/issue liên quan** — `262a8ec` (prepare enviroment).

## 15. Kiểm tra môi trường local, Lightning AI và trạng thái Kaggle

- **Thời gian** — 10/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Kiểm tra trực tiếp môi trường phát triển local và Lightning AI trước khi dựng hệ thống build; lưu metadata có thể đối chiếu; ghi nhận Kaggle chưa thể kiểm tra do hết quota.
- **Prompt chính hoặc bản tóm tắt** — Hướng dẫn thiết lập Lightning Studio và xác thực CLI/SSH, sau đó thu thập cùng một nhóm thông tin trên máy local và Studio gồm hệ điều hành, CPU, RAM, lưu trữ, compiler, CMake, Ninja, Python, Git, CUDA và trạng thái repo. Không chuyển Studio sang GPU hoặc phát sinh chi phí; Kaggle chỉ ghi trạng thái do người dùng báo.
- **Kết quả** — Tạo ba bản ghi trong `benchmarks/environments/`: local Apple M1, Lightning Studio CPU miễn phí và Kaggle chưa kiểm tra. Local có Clang/CMake nhưng thiếu Ninja, CUDA và dung lượng trống; Lightning có GCC/CMake/Make nhưng thiếu Ninja và CUDA trên máy CPU hiện tại. Hai môi trường đều ở commit `262a8ec`, có worktree sạch lúc chụp và biên dịch/chạy được chương trình C++17 tối thiểu. Kaggle không có thông số phần cứng hoặc phần mềm vì phiên không khởi động được.
- **Phần đã sử dụng** — `benchmarks/environments/local-macbook-air-m1-20261210.json`, `benchmarks/environments/lightning-cpu-free-20261210.json`, `benchmarks/environments/kaggle-unavailable-20261210.json` và bản lịch sử ngày 10/12/2026.
- **Chỉnh sửa của nhóm** — Người dùng yêu cầu kiểm tra local và Lightning AI, lưu metadata từng nền tảng và không tiếp tục Kaggle trong lượt này vì quota đã hết. Người dùng tự đăng nhập Lightning, thêm SSH public key và xác nhận chấp nhận fingerprint ED25519 trước lần kết nối đầu tiên.
- **Kiểm chứng** — Local: chạy `sw_vers`, `uname`, `system_profiler`, `df`, các lệnh `--version`, kiểm tra Git và smoke test C++17 bằng Clang; binary tạm đã xóa. Lightning: xác thực CLI, lấy teamspace, SSH vào Studio, chạy `uname`, `lscpu`, `free`, `df`, các lệnh `--version`, kiểm tra Git và smoke test C++17 bằng G++; binary tạm đã xóa và phiên SSH đã đóng. Kiểm tra JSON bằng `python3 -m json.tool` và chạy `git diff --check`. Chưa cấu hình/build project do `CMakeLists.txt` gốc còn rỗng; chưa kiểm tra A100, CUDA hoặc benchmark hiệu năng. OpenSSH có cảnh báo khi máy chủ chứng minh thêm khóa ECDSA; kết nối đã dùng khóa ED25519 mà người dùng xác nhận.
- **Commit/issue liên quan** — Chưa commit.

## 16. Cài đặt và kiểm chứng các backend CPU trên Lightning AI

- **Thời gian** — 18/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Cài đặt trước phần CPU tuần tự và OpenMP trên Lightning AI cho tích vô hướng, Jacobi, CG và Blocked Cholesky; dựng build, chương trình chạy, kiểm thử và bản ghi môi trường có thể tái lập.
- **Prompt chính hoặc bản tóm tắt** — Chốt phạm vi thực thi là tuần tự, OpenMP và CUDA; trong lượt này chỉ làm phần CPU trên Lightning AI, không dùng local để build hoặc chạy. Cần giữ CUDA tắt, dùng dữ liệu chuẩn hóa hiện có, kiểm tra kết quả số học và ghi metadata nhưng chưa chạy benchmark chính thức.
- **Kết quả** — Dựng CMake/Ninja với preset CPU tuần tự, OpenMP và sanitizer; thêm kiểu dữ liệu, I/O nhị phân FP64, phép đo phần dư/sai số và kiểm tra đầu vào; cài đặt tích vô hướng, Jacobi, CG và Blocked Cholesky cho hai backend CPU; thêm CLI xuất JSON, unit test và smoke test 6 ca trên dữ liệu thật. Bổ sung kiểm tra đối xứng, ca không SPD, không hội tụ, vế phải bằng 0, tile dư, block lớn hơn kích thước và lỗi kích thước vector. Dựng runner có checksum, materialize, warm-up, lặp đo, JSONL, log, resume, schema và tổng hợp median/min-max/IQR. Cài `ninja-build` trong Lightning Studio CPU miễn phí và giữ CUDA tắt.
- **Phần đã sử dụng** — Mã trong `include/pls/`, `src/`, `apps/solve/`, `tests/`; `CMakeLists.txt`, `CMakePresets.json`, các module CMake, `scripts/tests/cpu_smoke.sh`; runner và schema trong `benchmarks/`; các cấu hình trong `configs/benchmark/`; README, kế hoạch Markdown/LaTeX/PDF và metadata `lightning-cpu-implementation-20261218.json`.
- **Chỉnh sửa của nhóm** — Người dùng xác nhận không chạy trên local và yêu cầu thực hiện phần CPU trên Lightning AI trước. Phạm vi backend CPU gồm bản tuần tự và OpenMP; MPI không thực hiện, CUDA để giai đoạn sau.
- **Kiểm chứng** — Trên Lightning AI: `cpu-sequential-release`, `cpu-openmp-release` và `cpu-openmp-sanitize` đều build thành công và đạt 2/2 CTest; không có phát hiện ASan/UBSan. Smoke test đạt 6/6 ca. Runner validation ghi 6 warm-up và 6 lượt đo, đạt 6/6, resume không ghi trùng; kiểm thử runner giữ log tiến trình lỗi. Tuning `n=1024` đạt 60/60 lượt đo và chọn Jacobi 4 luồng, CG 2 luồng, Cholesky 4 luồng/block 64 cho scaling. Pilot `n=4096,9604` đạt 12/12; hai ca Cholesky `n=9604` tuần tự/OpenMP lần lượt khoảng 592,136 s và 231,074 s. Tuning và pilot là kết quả scratch từ worktree chưa commit, không phải benchmark chính thức. LaTeX biên dịch thành công thành PDF 6 trang. Chạy `git diff --check`, kiểm tra cú pháp Python/JSON; không build hoặc chạy thuật toán trên local.
- **Commit/issue liên quan** — `257eb99` (implement and validate CPU backends).

## 17. Chạy và hoàn tất benchmark CPU chính thức trên Lightning AI

- **Thời gian** — 18/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Hoàn tất khâu CPU sau khi mã tuần tự và OpenMP đã được commit: chạy benchmark từ nguồn sạch, lưu toàn bộ bằng chứng vào repo, tổng hợp speedup và khắc phục vấn đề phát hiện độ sạch của worktree khi runner tự tạo thư mục kết quả.
- **Prompt chính hoặc bản tóm tắt** — Người dùng yêu cầu tiếp tục làm toàn bộ phần CPU trên Lightning AI, không chạy thuật toán trên local. Chiến dịch phải dùng ba kích thước, năm lượt đo mỗi cấu hình, cùng dữ liệu và tiêu chuẩn đúng cho bản tuần tự/OpenMP; sau khi chạy cần đưa kết quả về repo, trình bày rõ và commit, push.
- **Kết quả** — Tạo worktree Lightning riêng ở commit sạch `257eb9943fa72a9c0273888168215568ce8664ad`, build và kiểm thử lại hai preset Release, rồi chạy `cpu-lightning-main-v1`. Chiến dịch hoàn tất 18 cấu hình, 18 lượt làm nóng và 90/90 lượt đo hợp lệ. Đưa toàn bộ `raw.jsonl`, 216 log, metadata và bảng tổng hợp vào `results/verified/lightning-cpu/`. Bổ sung `summary/speedup.csv`, tài liệu `human-doc/cpu_benchmark.md`, liên kết từ README và trạng thái benchmark chính thức vào metadata môi trường. Sửa runner để bỏ riêng `results/` khỏi phép kiểm tra độ sạch nguồn; các thay đổi khác vẫn làm kết quả `verified` bị từ chối.
- **Phần đã sử dụng** — Kết quả chính thức trong `results/verified/lightning-cpu/lightning-cpu-free/257eb9943fa72a9c0273888168215568ce8664ad/cpu-lightning-main-v1/`; `human-doc/cpu_benchmark.md`; `benchmarks/runner/aggregate.py`, `capture_environment.py`, `run.py`; kiểm thử runner; README; metadata Lightning và lịch sử ngày 18/12/2026.
- **Chỉnh sửa của nhóm** — Người dùng chốt phạm vi thực thi là tuần tự, OpenMP và CUDA, nhưng yêu cầu hoàn thành CPU trên Lightning AI trước; local không được dùng để build hoặc chạy thuật toán. Kaggle không dùng vì hết quota. CUDA tiếp tục để giai đoạn sau.
- **Kiểm chứng** — Trên Lightning AI, worktree sạch ở commit `257eb99` build thành công và đạt 2/2 CTest cho `cpu-sequential-release` và `cpu-openmp-release`. Chiến dịch chính đạt 90/90 lượt đo, 108 `run_id` duy nhất, 18 dòng tổng hợp và 9 cặp speedup. Phần dư tương đối lớn nhất khoảng `9,243e-11`, sai số nghiệm tương đối lớn nhất khoảng `1,747e-10`. Studio tự dừng một lần; chạy tiếp bằng `--resume` hoàn tất không ghi trùng. SHA-256 của `raw.jsonl` là `635b507a33c9b7a1a8aaf3d05515da9030b6e55bdfe419ff4e49155305846454`. Trên local chỉ kiểm tra cú pháp Python/JSON, tổng hợp bản ghi đã tải về, biên dịch tài liệu và kiểm tra diff; không build hoặc chạy thuật toán.
- **Commit/issue liên quan** — `a0c5c0a` (finalize CPU benchmark).


## 15. Thiết kế PCAM cho tích vô hướng và tiêu chuẩn kiểm chứng dùng chung
- **Thời gian** — 15/12/2026.
- **Người sử dụng** — Đặng Thị Thùy Dương
- **Công cụ/mô hình** — ChatGPT (GPT-6.2).
- **Mục đích** — Tham khảo phương pháp thiết kế song song cho bài toán tích vô hướng theo PCAM. Đồng thời tìm hiểu và đề xuất tiêu chuẩn kiểm chứng dùng chung cho ba phương pháp Jacobi, CG và Blocked Cholesky.
- **Prompt chính hoặc bản tóm tắt** — Tham khảo các bài báo về tích vô hướng song song, phân tích phụ thuộc dữ liệu, phương pháp reduction, cách phân hoạch và tổ chức giao tiếp giữa các tác vụ. Trao đổi về cách xác định tiêu chuẩn dừng, sai số nghiệm và các trường hợp kiểm thử cho ba phương pháp giải hệ phương trình tuyến tính.
- **Kết quả** — AI đề xuất các phương án song song hóa, hỗ trợ phân tích độ phức tạp, gợi ý cấu trúc trình bày tài liệu và cung cấp bản nháp để tham khảo. Ngoài ra, AI hỗ trợ xây dựng mã mô phỏng nhằm kiểm tra một số nội dung trong thiết kế thuật toán.
- **Phần đã sử dụng** — Tham khảo các phân tích và đề xuất phù hợp để hoàn thiện tài liệu `human-doc/dot_product_pcam.md` và `human-doc/correctness_spec.md`.
- **Chỉnh sửa của nhóm** — Chủ động lựa chọn tài liệu tham khảo, xác định phạm vi nghiên cứu, đối chiếu với các tài liệu PCAM đã được nhóm rà soát và chỉnh sửa nội dung trước khi đưa vào repository. Yêu cầu tách biệt phương pháp luận PCAM với triển khai CUDA, thống nhất ký hiệu toán học, cấu trúc tài liệu và cách diễn đạt.
- **Kiểm chứng** — Tham khảo kết quả kiểm tra 91 trường hợp mô phỏng tuần tự cấu trúc reduction do AI hỗ trợ thực hiện. Các kết quả này phục vụ kiểm tra logic thiết kế, không thay thế việc kiểm thử chương trình song song thực tế. Các ngưỡng sai số và phương án triển khai cần được nhóm tiếp tục kiểm chứng.
- **Commit/issue liên quan** — `a13864c` (Add correctness specification and dot product PCAM design); nhật ký và kết quả kiểm tra được bổ sung trong `bac0d1d` (Update AI usage and history for A1 design and design_logic_check for 3 algorithm).

## 18. Tối ưu các backend OpenMP

- **Thời gian** — 18/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Tối ưu mã OpenMP của tích vô hướng, Jacobi, CG và Blocked Cholesky; giải thích đầy đủ điều kiện song song đúng, hạn chế của bản cũ, các thay đổi và cấu trúc cuối cho từng thuật toán.
- **Prompt chính hoặc bản tóm tắt** — Rà soát mức tối ưu của mã CPU hiện có, giảm chi phí tạo nhóm luồng, hàng rào, lượt duyệt bộ nhớ và cấp phát lặp; bổ sung SIMD và cấu hình biên dịch theo CPU. Viết một tài liệu `openmp-<algorithm>.md` cho mỗi thuật toán và chỉ công bố số liệu có bản chạy thật.
- **Kết quả** — Tích vô hướng và các reduction dùng SIMD. Jacobi và CG giữ một vùng OpenMP xuyên suốt vòng lặp; Jacobi gộp kiểm tra hữu hạn và tính phần dư trong nhóm luồng hiện có; CG gộp các lượt cập nhật/reduction và dùng lại vùng nhớ `Ap`. Blocked Cholesky giữ nhóm luồng qua các panel, tái sử dụng danh sách block, truy cập trực tiếp vùng nhớ liên tục, SIMD hóa các tổng trong block và bỏ lượt xóa tam giác trên không cần thiết. Thêm hai preset native Release, mở rộng unit test cho 1, 2 và 4 luồng, cùng bốn tài liệu tối ưu trong `human-doc/`.
- **Phần đã sử dụng** — Mã OpenMP và kernel Cholesky dùng chung trong `src/`, giao diện phép toán OpenMP, `CMakeLists.txt`, `CMakePresets.json`, `tests/cpu_algorithms_test.cpp`, README và các tài liệu `human-doc/openmp-dot-product.md`, `openmp-jacobi.md`, `openmp-cg.md`, `openmp-cholesky.md`.
- **Chỉnh sửa của nhóm** — Yêu cầu tài liệu phải trình bày cả tối ưu đã có trước đó, song song OpenMP đúng, điểm chưa tối ưu, cách cải thiện và cấu trúc cuối. Kết quả tuning từ worktree chưa commit chỉ được ghi là scratch, không thay benchmark chính thức.
- **Kiểm chứng** — Trên Lightning AI CPU miễn phí, các preset `cpu-openmp-release`, `cpu-openmp-sanitize`, `cpu-openmp-native-release` và `cpu-sequential-native-release` đều build thành công và đạt 2/2 CTest; sanitizer không phát hiện lỗi. Smoke test dữ liệu thật đạt 6/6. Tuning scratch `n=1024` đạt 60/60 lượt đo; median phần giải lần lượt là Jacobi 153,235/63,382 ms, CG 31,017/10,228 ms và Cholesky block 32 là 121,946/42,443 ms cho tuần tự/OpenMP 4 luồng, nhưng các điểm 4 luồng có nhiễu lớn trên máy chia sẻ. Local chỉ chạy kiểm tra tĩnh `git diff --check`, JSON và danh sách CMake preset; không build hoặc chạy thuật toán. Studio đã được dừng sau kiểm thử.
- **Commit/issue liên quan** — `4769129` (optimize OpenMP backends).

## 19. Dựng và tối ưu các backend CUDA trước khi bật L4

- **Thời gian** — 19/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Dựng đầy đủ backend CUDA cho tích vô hướng, Jacobi, CG và Blocked Cholesky; tối ưu cấu trúc kernel và chuẩn bị toàn bộ quy trình kiểm thử, tuning và benchmark trên một Lightning AI L4 mà không tiêu GPU credit trong lúc viết mã.
- **Prompt chính hoặc bản tóm tắt** — Chuẩn bị môi trường và build CUDA trên Lightning CPU Studio trước khi bật GPU; sau đó rà soát mức tối ưu của mã, trình bày song song CUDA đúng, bản ban đầu, điểm chưa tối ưu, cải thiện và cấu trúc cuối trong một tài liệu `cuda-<algorithm>.md` cho mỗi thuật toán. Chỉ ghi là đã đo những gì có bằng chứng thực thi.
- **Kết quả** — Thêm preset CUDA Debug/Release cho `sm_89`, backend CUDA và CLI cho bốn phép toán, lớp quản lý bộ nhớ, CUDA event, reduction dùng warp shuffle, nhân ma trận-vector theo một block mỗi hàng, Jacobi hợp tác theo hàng, CG giữ kernel cập nhật vector đã gộp và Blocked Cholesky với block đường chéo/panel hợp tác, tile shared memory `16 x 16` cùng hai kernel thế tam giác. Mở rộng runner, metadata, cấu hình validation/tuning/main và bộ lệnh Compute Sanitizer. Viết kế hoạch L4, bốn tài liệu tối ưu CUDA và cập nhật README.
- **Phần đã sử dụng** — `CMakeLists.txt`, `CMakePresets.json`, giao diện trong `include/pls/`, mã CUDA trong `src/*/cuda/` và `src/common/backends/cuda/`, CLI, runner, test CUDA, script sanitizer, cấu hình trong `configs/`, metadata build, `human-doc/ke-hoach-gpu-lightning-l4.md` và bốn tài liệu `human-doc/cuda-*.md`.
- **Chỉnh sửa của nhóm** — Người dùng chọn một L4 thay vì nhiều GPU, yêu cầu hoàn tất build khi GPU còn tắt để tiết kiệm credit, yêu cầu tối ưu mã trước khi chạy và yêu cầu tài liệu tách riêng từng thuật toán. Runtime GPU, sanitizer và kết luận hiệu năng phải chờ phiên L4 thực tế.
- **Kiểm chứng** — Trên Lightning CPU Studio miễn phí, CUDA Toolkit 12.0.140 với GCC 12 đã build thành công toàn bộ graph 40 target cho cả Debug và Release. Sau commit `94f07d6`, clone sạch trên một L4 đạt 3/3 CTest ở cả Debug và Release. Compute Sanitizer 2025.3.1.0 báo 0 lỗi ở `memcheck`, `initcheck`, `synccheck` và 0 hazard ở `racecheck`. Validation đạt 3/3 lượt đo; tuning đạt 120/120 lượt đo và khóa 128 thread/block cho ba bộ giải, block 32 cho Cholesky. Sau commit `78f31b8`, chiến dịch chính ở worktree sạch đạt 27/27 warm-up và 135/135 lượt đo, có 162 `run_id` duy nhất. Phần dư tương đối lớn nhất khoảng `9,243e-11`, sai số nghiệm tương đối lớn nhất khoảng `1,747e-10`; SHA-256 của `raw.jsonl` là `500cdd6f4888cd70b809fa94da9b460745a881057b81fc57121cbb79f541def0`. L4 được dừng sau khi tải đủ 331 tệp kết quả. Local chỉ kiểm tra tĩnh, tổng hợp bản ghi và tạo biểu đồ; không chạy thuật toán.
- **Commit/issue liên quan** — `94f07d6` (optimize CUDA backends); `78f31b8` (lock CUDA benchmark); `1dde872` (finalize CUDA benchmark)

## 20. Chuẩn bị và thực hiện chiến dịch một A100 trên Lightning AI

- **Thời gian** — 19/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Chuẩn bị đầy đủ preset, cấu hình, metadata và runbook trước khi bật GPU; sau đó kiểm chứng runtime, tuning, chạy benchmark đối chứng/tối ưu trên một NVIDIA A100 và so sánh có kiểm soát với L4.
- **Prompt chính hoặc bản tóm tắt** — Người dùng có 24,37 credit, giá A100 quan sát 2,71 credit/giờ và yêu cầu sẵn sàng trước khi bật để tiết kiệm credit. Khi Studio đang tìm máy rồi chuyển sang Running, cần tự thực hiện preflight, build `sm_80`, test, sanitizer, validation, tuning, benchmark chính, lưu kết quả, dừng máy và báo cáo; không mở rộng sang multi-GPU.
- **Kết quả** — Thêm preset `cuda-a100-debug`/`cuda-a100-release`, script capture GPU tổng quát, các campaign validation/tuning/main và runbook. Trên A100-SXM4 80 GB, binary được build lại native bằng CUDA 13.0.88. Thêm campaign tuned 9 cấu hình, metadata runtime, 446 tệp verified, báo cáo `human-doc/a100_benchmark.md` và ba biểu đồ. Main giữ launch parameter L4; tuned chỉ cải thiện bền vững cho Cholesky lớn. A100 nhanh hơn L4 theo `solve_ms` CUDA đối chứng từ 1,067 đến 6,567 lần tùy trường hợp.
- **Phần đã sử dụng** — `CMakePresets.json`, runner và test benchmark, bốn cấu hình `configs/benchmark/gpu-lightning-a100-*.json`, `configs/environments/lightning-a100.json`, metadata trong `benchmarks/environments/`, kết quả `results/verified/lightning-a100/`, README, runbook, báo cáo A100 và các biểu đồ SVG.
- **Chỉnh sửa của nhóm** — Người dùng chọn một A100 sau L4, yêu cầu hoàn tất chuẩn bị trước khi bật và chủ động báo trạng thái cấp phát. Số dư, giá và ước tính chi phí được ghi rõ là quan sát/ước tính; không suy diễn số dư cuối khi API không cung cấp.
- **Kiểm chứng** — Trên CPU Studio, commit `3c78934` build đủ 40/40 target Debug/Release `sm_80`, hai test không cần GPU đạt 2/2 và ba ma trận được materialize. Trên A100 ở commit sạch `460b284`, CTest Debug/Release đạt 3/3; Compute Sanitizer báo 0 lỗi/hazard ở bốn chế độ; validation đạt 3/3, tuning đạt 120/120, main đạt 135/135 và tuned đạt 45/45 lượt đo. Main có 162 `run_id` duy nhất, phần dư tương đối lớn nhất `9,243e-11`, sai số nghiệm tương đối lớn nhất `1,747e-10`; SHA-256 main/tuned `raw.jsonl` lần lượt là `0408bf62b51ab78ee42076f5daa57774f4ac44fbf7ef931475e9546ce4ed09c8` và `231dd15019b56c36c104df47ebed6de253cfb7219454c045d680477a5ecaa123`. Hai archive tải về khớp checksum nguồn; Studio được xác nhận `Stopped`. Local chỉ tổng hợp, tạo biểu đồ và kiểm tra tĩnh; không chạy thuật toán.
- **Commit/issue liên quan** — `3c78934` (prepare A100 benchmark); `460b284` (verify A100 build); `7dca09c` (finalize A100 benchmark).

## 21. Dựng và kiểm chứng backend MPI CPU

- **Thời gian** — 19/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Mở rộng đồ án bằng backend MPI thuần CPU cho tích vô hướng, Jacobi, CG và Blocked Cholesky; chuẩn bị build, test, runner và metadata trước khi chọn máy nhiều core để đo scaling.
- **Prompt chính hoặc bản tóm tắt** — Sau khi hoàn tất tuần tự, OpenMP và CUDA, người dùng xác nhận hai hướng tiếp theo là MPI CPU và MPI + CUDA, rồi yêu cầu dựng mã MPI trước. Trong lượt này chỉ thực hiện MPI CPU; không trộn OpenMP, CUDA hoặc nhiều node vào backend mới. Dữ liệu phải phân phối thực sự giữa các rank, rank 0 chịu trách nhiệm I/O và chỉ in một JSON.
- **Kết quả** — Thêm tùy chọn `PLS_ENABLE_MPI`, ba preset MPI, lớp hỗ trợ partition/count/displacement và collective; cài đặt tích vô hướng phân đoạn, Jacobi theo dải hàng, CG theo dải hàng và Blocked Cholesky theo panel phân tán. CLI khởi tạo MPI, chỉ rank 0 đọc/kiểm chứng/in kết quả; `SolveResult` thêm thời gian giao tiếp. Runner nhận số rank, tiền tố `mpiexec`, tổng hợp speedup/efficiency theo rank và thu phiên bản MPI/topology. Thêm test 1/2/4 rank, validation config, metadata nền tảng và bốn tài liệu thiết kế MPI.
- **Phần đã sử dụng** — Các giao diện và mã MPI trong `include/pls/`, `src/*/mpi/`, `src/common/backends/mpi/`; CMake/preset; CLI; test MPI; runner và test runner; `configs/benchmark/mpi-lightning-validation.json`; hai metadata Lightning MPI; README và bốn tài liệu `human-doc/mpi-*.md`.
- **Chỉnh sửa của nhóm** — Người dùng mở MPI từ hướng mở rộng thành công việc hiện tại, nhưng chốt thứ tự MPI CPU trước và MPI + CUDA sau. Benchmark scaling chưa được phép suy ra từ Studio miễn phí 2 core; cấu hình máy 16/96 core và tập số rank chính vẫn chờ chọn sau validation.
- **Kiểm chứng** — Local chỉ chạy `git diff --check`, JSON/Python syntax, danh sách CMake preset và test runner; không build hoặc chạy thuật toán. Trên Lightning CPU Studio miễn phí: GCC 13.3, Open MPI 4.1.6, máy 2 core/4 logical CPU; Debug và native Release đều build 30/30 target và đạt 5/5 CTest. Test MPI đạt 1, 2 và 4 rank; ca 4 rank dùng oversubscribe chỉ để kiểm tra đúng đắn. Smoke runner 2 rank trên dữ liệu chuẩn `n=1024` đạt 3/3 cho Jacobi, CG và Cholesky; phần dư tương đối lần lượt khoảng `2,322e-11`, `5,130e-11`, `5,953e-16`. Đây không phải benchmark scaling. Bản ghi nằm tại `benchmarks/environments/lightning-mpi-cpu-free-20261219.json`.
- **Commit/issue liên quan** — `4647f10` (implement MPI CPU backends).

## 22. Tối ưu các backend MPI CPU

- **Thời gian** — 19/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Tối ưu mã MPI thuần CPU của tích vô hướng, Jacobi, CG và Blocked Cholesky; trình bày rõ điều kiện song song đúng, chi phí của bản đầu, tối ưu đã áp dụng, cấu trúc cuối và giới hạn còn lại trong một tài liệu riêng cho mỗi thuật toán.
- **Prompt chính hoặc bản tóm tắt** — Rà soát mã MPI vừa dựng, giảm chuỗi phụ thuộc tính toán, buffer trung gian, cấp phát lặp, collective thừa và dữ liệu panel không còn được sử dụng. Không thay đổi thuật toán toán học hoặc trộn OpenMP/CUDA. Mở rộng kiểm thử cho nhánh dừng sớm, đạt giới hạn vòng lặp và rank không sở hữu hàng; chỉ ghi nhận hiệu năng khi có bản chạy thực tế.
- **Kết quả** — Tích vô hướng dùng bốn biến tổng cục bộ độc lập. Jacobi ghi đoạn nghiệm trực tiếp vào buffer `Allgatherv`, bỏ reduction cờ hữu hạn, chỉ tính chuẩn vế phải một lần và dùng lại phần dư vòng cuối. CG dùng một buffer hướng tìm kiếm, ghép tại chỗ, gộp các đại lượng độc lập vào reduction hai phần tử và bỏ việc tạo hướng không còn sử dụng. Blocked Cholesky tái sử dụng buffer, chỉ ghép các hàng panel bên dưới khối đường chéo và bỏ collective của panel cuối. Test MPI mở rộng sang 8 rank và thêm các nhánh tối ưu. Viết lại bốn tài liệu `human-doc/mpi-*.md`, cập nhật README và metadata Lightning.
- **Phần đã sử dụng** — Lớp hỗ trợ MPI trong `include/pls/common/mpi_support.hpp` và `src/common/backends/mpi/mpi_support.cpp`; bốn backend trong `src/*/mpi/`; `tests/mpi_algorithms_test.cpp`, `tests/CMakeLists.txt`; README; metadata môi trường và bốn tài liệu `human-doc/mpi-dot-product.md`, `mpi-jacobi.md`, `mpi-cg.md`, `mpi-cholesky.md`.
- **Chỉnh sửa của nhóm** — Người dùng yêu cầu không chỉ tối ưu mã mà còn phải ghi cả các tối ưu đã có, giải thích song song MPI đúng, điểm chưa tối ưu, cách cải thiện và trạng thái tối ưu cuối cho từng thuật toán. MPI CPU vẫn là một backend riêng; MPI + CUDA và benchmark scaling trên máy nhiều core chưa thuộc lượt này.
- **Kiểm chứng** — Local chỉ chạy `git diff --check`, kiểm tra cú pháp JSON/Python và rà soát tĩnh; không build hoặc chạy thuật toán. Trong thư mục tạm tách biệt trên Lightning AI, preset `cpu-mpi-debug` và `cpu-mpi-native-release` đều build đủ 30/30 target, không có cảnh báo compiler và đạt 6/6 CTest. MPI test đạt 1, 2, 4 và 8 rank; ca 8 rank với `n=7` kiểm tra rank rỗng và chỉ có giá trị đúng đắn. Smoke 2 rank trên dữ liệu chuẩn `n=1024` đạt 3/3, giữ nguyên 130 vòng Jacobi, 31 vòng CG và phần dư tương đối lần lượt khoảng `2,322e-11`, `5,130e-11`, `5,953e-16`. Thời gian smoke một lượt được lưu trong metadata nhưng không dùng làm bằng chứng speedup hay benchmark.
- **Commit/issue liên quan** — `b6f358c` (optimize MPI CPU backends).

## 23. Chuẩn bị benchmark MPI trên Lightning AI 96 CPU

- **Thời gian** — 19/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Hoàn tất toàn bộ cấu hình, preflight, cổng topology, ngân sách và runbook trước khi bật Lightning AI Data prep 96 CPU, để thời gian có tính phí chỉ dùng cho build, kiểm thử và đo thực tế.
- **Prompt chính hoặc bản tóm tắt** — Xác định trạng thái sẵn sàng của backend MPI sau tối ưu, không giả định 96 CPU logic là 96 core vật lý. Chuẩn bị hai profile 48 core/96 luồng và 96 core/96 luồng, tách phép thử SMT khỏi scaling theo core, khóa validation/pilot/main, tối thiểu ba kích thước và năm lượt đo cho main, cùng điều kiện dừng và quy trình lưu metadata/kết quả.
- **Kết quả** — Thêm `capture_mpi_environment.py` để đo `lscpu`, NUMA, RAM, toolchain, Git, thử binding và capacity trước khi chạy. Thêm sáu campaign: validation chung; pilot/main cho 48 core; pilot/main cho 96 core; SMT tùy chọn 48→96 rank. Main dùng `n=1024/4096/9604`, một warm-up, năm lượt đo và block size 64 khóa trước khi bật máy. Viết `human-doc/ke-hoach-mpi-lightning-96.md`, cập nhật README, metadata kế hoạch và test runner với số cấu hình chính xác.
- **Phần đã sử dụng** — `benchmarks/runner/capture_mpi_environment.py`, `tests/benchmark_runner_test.py`, sáu tệp `configs/benchmark/mpi-lightning-96-*.json`, `configs/environments/lightning-mpi-cpu.json`, `human-doc/ke-hoach-mpi-lightning-96.md` và README.
- **Chỉnh sửa của nhóm** — Người dùng yêu cầu chuẩn bị trước khi bật máy 96 CPU. Giá 4,79 credit/giờ được giữ là quan sát từ giao diện, không coi là billing. Scaling chính dừng ở số core vật lý; nếu máy chỉ có 48 core với SMT thì 96 rank là campaign scratch riêng và không được gọi là 96-core scaling.
- **Kiểm chứng** — Local chạy `git diff --check`, `py_compile`, kiểm tra cú pháp toàn bộ JSON mới, `capture_mpi_environment.py --help` và `tests/benchmark_runner_test.py`; tất cả đạt. Test xác nhận parser chọn đúng profile 48×2 hoặc 96×1 và runner mở đúng 15/30/36/90/108/24 cấu hình. Không build hoặc chạy thuật toán trên local; chưa bật Studio 96 CPU và chưa tạo số liệu benchmark.
- **Commit/issue liên quan** — `0e8842b` (prepare MPI 96 CPU benchmark).

## 24. Chuyển benchmark MPI sang Lightning AI 16 CPU

- **Thời gian** — 19/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Thay kế hoạch Data prep 96 CPU không thể chọn bằng máy Default 16 CPU mà tài khoản cho phép sử dụng, giữ nguyên nguyên tắc không nhầm CPU logic với core vật lý và không tiêu credit trước khi hoàn tất chuẩn bị.
- **Prompt chính hoặc bản tóm tắt** — Người dùng báo giao diện hiện “Data prep machine selected” và không cho chọn máy 96 CPU, sau đó chốt dùng 16 CPU. Cần đổi toàn bộ campaign, runbook, metadata và preflight sang hai khả năng 8 core/16 luồng hoặc 16 core vật lý; phép thử dùng SMT phải tách khỏi scaling chính.
- **Kết quả** — Preflight hỗ trợ thêm profile `physical-8-smt-16` và `physical-16`, mặc định chờ 16 CPU logic và dùng chính số CPU logic đo được cho phép thử SMT. Sáu campaign 96 CPU được thay bằng validation, pilot/main 8 core, pilot/main 16 core và SMT 8→16 rank. Main giữ ba kích thước, một warm-up, năm lượt đo; tập rank chính lần lượt là `{1,2,4,6,8}` hoặc `{1,2,4,6,8,10,12,16}`. Viết lại runbook 16 CPU và cập nhật README/metadata kế hoạch theo giá quan sát 0,99 credit/giờ.
- **Phần đã sử dụng** — `benchmarks/runner/capture_mpi_environment.py`, `tests/benchmark_runner_test.py`, sáu tệp `configs/benchmark/mpi-lightning-16-*.json`, `configs/environments/lightning-mpi-cpu.json`, `human-doc/ke-hoach-mpi-lightning-16.md` và README.
- **Chỉnh sửa của nhóm** — Máy 96 CPU được đánh dấu không thể chọn theo quan sát của người dùng và không còn campaign hoạt động trong repo. Máy Default 16 CPU là lựa chọn hiện tại. Nếu chỉ có 8 core vật lý, điểm 16 rank được báo là SMT, không phải 16-core scaling.
- **Kiểm chứng** — Local chạy `git diff --check`, `py_compile`, kiểm tra cú pháp JSON, `capture_mpi_environment.py --help` và `tests/benchmark_runner_test.py`; tất cả đạt. Test xác nhận hai profile 8×2/16×1 và đúng 15/18/27/54/81/24 cấu hình. Tìm kiếm tĩnh xác nhận README, configs, tests, human-doc và runner không còn tham chiếu campaign 96 CPU đang hoạt động. Không build hoặc chạy thuật toán trên local; chưa bật Studio 16 CPU.
- **Commit/issue liên quan** — `697eff6` (prepare MPI 16 CPU benchmark).

## 25. Chuyển benchmark MPI sang Lightning AI 32 CPU và khóa phạm vi single-GPU

- **Thời gian** — 19/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Thay kế hoạch MPI 16 CPU không thể kích hoạt bằng máy Data prep 32 CPU có thể chọn, đồng thời ghi nhận đúng giới hạn GPU của gói Lightning Free trước khi chạy thêm benchmark.
- **Prompt chính hoặc bản tóm tắt** — Người dùng xác nhận cả máy 16 CPU và 96 CPU đều không chọn được, nhưng Data prep 32 CPU chọn được. Sau đó ảnh gói Free cho thấy “Single GPUs” và “up to 2 concurrent GPUs”, nên không được coi hai GPU đồng thời là một job multi-GPU. Cần chuyển toàn bộ campaign, preflight, metadata và runbook MPI CPU sang hai khả năng 16 core/32 luồng hoặc 32 core vật lý; loại MPI + CUDA/multi-GPU khỏi kế hoạch Lightning hiện tại.
- **Kết quả** — Preflight mặc định chờ 32 CPU logic và nhận profile `physical-16-smt-32` hoặc `physical-32`. Sáu campaign 16 CPU được thay bằng validation, pilot/main 16 core, pilot/main 32 core và SMT 16→32 rank. Main giữ ba kích thước, một warm-up, năm lượt đo; tập rank vật lý là `{1,2,4,6,8,10,12,16}` hoặc `{1,2,4,8,12,16,20,24,28,32}`. Runbook và metadata dùng giá quan sát 2,22 credit/giờ, mục tiêu 90 phút, trần 120 phút. Metadata L4/A100 và README ghi rõ hai GPU đồng thời là hai Studio một GPU độc lập, không phải multi-GPU trong một job.
- **Phần đã sử dụng** — `benchmarks/runner/capture_mpi_environment.py`, `tests/benchmark_runner_test.py`, sáu tệp `configs/benchmark/mpi-lightning-32-*.json`, ba metadata `configs/environments/lightning-*.json`, `human-doc/ke-hoach-mpi-lightning-32.md` và README.
- **Chỉnh sửa của nhóm** — Các kế hoạch 16/96 CPU đều được giữ trong lịch sử nhưng không còn là campaign hoạt động. Chỉ campaign khớp topology đo được mới được chạy. Nếu máy là 16 core/32 luồng, 32 rank chỉ thuộc phép thử SMT scratch. MPI + CUDA không bị coi là đã cài đặt hay đã kiểm thử; nó bị hoãn vì nền tảng hiện không cấp một Studio nhiều GPU.
- **Kiểm chứng** — Local chạy `git diff --check`, `py_compile`, kiểm tra cú pháp toàn bộ JSON liên quan, `capture_mpi_environment.py --help` và `tests/benchmark_runner_test.py`; tất cả đạt. Test xác nhận hai profile 16×2/32×1 và đúng 15/27/33/81/99/24 cấu hình. Tìm kiếm tĩnh xác nhận README, configs, tests và human-doc không còn tham chiếu campaign 16 CPU đang hoạt động. Không build hoặc chạy thuật toán trên local; chưa bật Studio 32 CPU và chưa tạo số liệu benchmark MPI mới.
- **Commit/issue liên quan** — `dc2642b` (prepare MPI 32 CPU benchmark).

## 26. Chạy và báo cáo benchmark MPI CPU trên Lightning AI 32 CPU

- **Thời gian** — 19/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Kiểm tra trực tiếp máy Data prep 32 CPU, build và kiểm thử backend MPI trên đúng phần cứng, chạy validation/pilot/main cùng phép thử SMT, lưu toàn bộ bằng chứng rồi báo cáo thời gian, speedup, efficiency và giới hạn của ba thuật toán.
- **Prompt chính hoặc bản tóm tắt** — Người dùng bật Lightning Studio và yêu cầu bắt đầu khâu MPI CPU. Clone cũ trên Studio đang ở commit cũ và có nhiều tệp chưa theo dõi nên không được dọn hoặc ghi đè; cần tạo clone sạch riêng, xác định core vật lý trước khi chọn campaign, tải kết quả về và dừng máy sau khi đồng bộ.
- **Kết quả** — Máy đo được là AMD EPYC 7B13, 16 core vật lý/32 hardware thread, một socket, một NUMA node, 125 GiB RAM. Cài `numactl`, tạo clone sạch `parallel-linear-system-mpi32`, build tuần tự native, MPI Debug/native Release và đạt 6/6 CTest cho cả hai preset MPI. Validation đạt 15/15, pilot đạt 81/81, main đạt 405/405 measurement và SMT đạt 72/72. Main có 81 cấu hình, 486 bản ghi, SHA-256 `a4bbcc5...f363`; SMT có SHA-256 `ae6bf861...b732`. Tải archive khớp checksum, lưu metadata/result, dừng Studio thành công. Viết `human-doc/mpi_benchmark.md`, ba biểu đồ SVG và script vẽ tái lập. Jacobi đạt solve speedup cao nhất 13,240× tại `n=4096`, 16 rank; 32 rank SMT chỉ có lợi nhẹ cho một số case và làm Cholesky `n=4096` chậm khoảng 1,53 lần so với 16 rank.
- **Phần đã sử dụng** — `benchmarks/runner/capture_mpi_environment.py`, `plot_mpi_results.py`, test runner, hai metadata MPI, kết quả verified `results/verified/lightning-mpi-cpu/`, scratch SMT/validation/pilot, README, `human-doc/mpi_benchmark.md` và ba hình `human-doc/figures/mpi-*.svg`.
- **Chỉnh sửa của nhóm** — Người dùng xác nhận máy Data prep 32 CPU có thể bật. Topology thực tế buộc main dùng tối đa 16 rank; 32 rank chỉ là chẩn đoán SMT. Số dư đầu phiên không được cung cấp nên metadata để `null`, không suy đoán billing. Khi phát hiện output `--report-bindings` chứa hostname, metadata được khử tên host và script capture được sửa để tự động khử tiền tố host/PID ở các lần sau.
- **Kiểm chứng** — Trên Lightning: core binding probe 4 rank, capacity 16 rank và SMT 32 rank đạt; MPI Debug/native Release build đủ 30/30 target và mỗi preset đạt 6/6 CTest; validation/pilot/main/SMT không có measurement lỗi. Local: archive nguồn và bản tải về cùng SHA-256 `7d864e09...c41a`; `raw.jsonl` main khớp checksum nguồn; JSON/Python hợp lệ; test runner đạt; 405 measurement có trạng thái `success`, phần dư tương đối lớn nhất `9,243e-11`, sai số nghiệm tương đối lớn nhất `1,747e-10`; ba SVG tạo lại hai lần có checksum không đổi. Studio được xác nhận `not running`. Local không chạy thuật toán.
- **Commit/issue liên quan** — `8520a19` (complete MPI CPU benchmark).

## 27. Chuẩn bị benchmark OpenMP trên Lightning AI 16 core vật lý

- **Thời gian** — 19/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Chạy lại backend CPU tuần tự và OpenMP đã tối ưu trên đúng máy Lightning Data prep dùng cho MPI, tạo đường scaling đến 16 core vật lý và so sánh hai mô hình song song trên cùng phần cứng.
- **Prompt chính hoặc bản tóm tắt** — Người dùng đề xuất dùng tiếp máy Lightning có 16 core vật lý để benchmark OpenMP. Cần bỏ giới hạn 2/4 luồng của kết quả CPU cũ, dùng cùng ba kích thước và năm lượt đo như MPI, gắn luồng vào core vật lý, validation/pilot trước main và không dùng 32 hardware thread làm điểm scaling chính.
- **Kết quả** — Chuẩn bị validation 15 cấu hình, pilot 36 cấu hình và hai main thay thế nhau, mỗi main có 81 cấu hình, 81 warm-up và 405 measurement. Dãy luồng là `{1,2,4,6,8,10,12,16}`. Pilot so sánh Cholesky block 32/64; chỉ main tương ứng block thắng được chạy. Runner đổi `OMP_PLACES` từ `threads` sang `cores` và ghi rõ toàn bộ biến điều khiển luồng vào từng bản ghi. Thêm metadata kế hoạch và runbook ngân sách/cổng kích hoạt.
- **Phần đã sử dụng** — `benchmarks/runner/run.py`, bốn cấu hình `configs/benchmark/cpu-lightning-16core-*.json`, `configs/environments/lightning-openmp-cpu.json`, `human-doc/ke-hoach-openmp-lightning-16core.md` và liên kết README.
- **Chỉnh sửa của nhóm** — Benchmark chạy trên cùng máy Data prep đã đo là 16 core vật lý/32 hardware thread. Main dùng đúng tập core vật lý trùng với MPI; hai hardware thread mỗi core không được gọi là 32 core. Cấu hình block Cholesky phải được chọn từ pilot trước main.
- **Kiểm chứng** — Local kiểm tra cú pháp bốn JSON và metadata bằng `json.tool`, biên dịch cú pháp runner bằng `py_compile`, xác nhận parser mở đúng 15/36/81/81 cấu hình và chạy `git diff --check`. Đây là chuẩn bị campaign; chưa bật lại Studio, chưa build hoặc chạy thuật toán và chưa có số liệu OpenMP mới.
- **Commit/issue liên quan** — `f611bf6` (prepare OpenMP 16 core benchmark).

## 28. Chạy và báo cáo benchmark OpenMP trên Lightning AI 16 core vật lý

- **Thời gian** — 19/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Build, kiểm thử và chạy chiến dịch OpenMP đã khóa trên cùng máy Lightning Data prep dùng cho MPI; lưu dữ liệu thô, phân tích speedup/efficiency đúng baseline và so sánh OpenMP với MPI.
- **Prompt chính hoặc bản tóm tắt** — Người dùng yêu cầu tiếp tục dùng máy Lightning có 16 core vật lý cho OpenMP. Cần xác nhận đúng topology, không đụng clone bẩn trên Studio, chạy validation/pilot/main, chọn block Cholesky từ pilot, tải và kiểm tra kết quả trước khi tắt máy, rồi báo cáo bảng size × thread, speedup, efficiency, phân tích theo kích thước và nguyên nhân giới hạn.
- **Kết quả** — SDK khởi động đúng Data prep `n2d-standard-32`; topology là AMD EPYC 7B13, 16 core/32 hardware thread, một NUMA node. Tạo clone sạch tại commit `f611bf6`; OpenMP Debug, tuần tự native và OpenMP native đều đạt 2/2 CTest. Validation đạt 15/15; pilot đạt 108/108 và chọn Cholesky block 64; main đạt 405/405 measurement trong 81 cấu hình, 486 bản ghi, khoảng 46 phút 58 giây. OpenMP 16 core nhanh hơn MPI 16 rank ở tám ca và gần bằng ở Jacobi `n=9604`; Cholesky `n=9604` đạt strong-scaling 13,855×, efficiency 0,866. Tạo bảng, ba SVG, metadata và báo cáo đầy đủ; archive tải về khớp checksum và Studio được dừng.
- **Phần đã sử dụng** — Kết quả verified `results/verified/lightning-openmp-cpu/`, `benchmarks/environments/lightning-openmp-cpu-16-20261219.json`, cập nhật metadata cấu hình, `human-doc/openmp_benchmark.md`, ba tài liệu tối ưu OpenMP, ba hình `human-doc/figures/openmp-*.svg`, `plot_openmp_results.py`, phép tổng hợp `scaling.csv`, README và dấu trạng thái tài liệu CPU cũ.
- **Chỉnh sửa của nhóm** — Main chỉ dùng 16 core vật lý, không dùng 32 hardware thread. Efficiency được tính từ OpenMP 1 luồng, không lấy backend tuần tự riêng, vì Jacobi/CG OpenMP 1 luồng nhanh hơn do đường mã và SIMD khác. Báo cáo vẫn giữ speedup ứng dụng so với backend tuần tự như một chỉ số riêng. Không suy đoán credit do không có số dư đầu/cuối.
- **Kiểm chứng** — Trên Lightning: ba preset build thành công và mỗi preset đạt 2/2 CTest; validation/pilot/main không có measurement lỗi. Local: archive nguồn và bản tải cùng SHA-256 `5d475986...49b7ea`; `raw.jsonl` main khớp SHA-256 `9d503b8c...465e`; 486 `run_id` duy nhất, 81 cấu hình có đúng năm measurement, mọi stderr rỗng, mọi record ghi `OMP_PLACES=cores`; phần dư lớn nhất `9,243e-11`, sai số nghiệm lớn nhất `1,747e-10`, số vòng không đổi. Kiểm tra JSON/Python, runner test và `git diff --check` đạt; ba SVG tạo lại có checksum không đổi. SDK xác nhận Studio `Stopped` sau khi đồng bộ.
- **Commit/issue liên quan** — `0349e9d` (complete OpenMP CPU benchmark).

## 29. Hoàn thiện project slide Nhóm 29

- **Thời gian** — 20/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Đóng gói bài trình bày thành một project LaTeX độc lập trong repository, lưu cùng nguồn, tài nguyên và PDF cuối để nhóm có thể biên dịch lại hoặc sử dụng trực tiếp.
- **Prompt chính hoặc bản tóm tắt** — Tạo một thư mục riêng cho project slide, lưu cả tệp `.tex` và PDF, sau đó commit và push lên repository. Project phải giữ cấu trúc nội dung đã hoàn thiện, tài nguyên hình ảnh, tài liệu tham khảo và không đưa các tệp phụ do LaTeX sinh ra vào Git.
- **Kết quả** — Hoàn thiện `human-doc/slides-group29/` với `main.tex`, các tệp nội dung theo phần, biểu đồ, logo, BibTeX, hướng dẫn biên dịch, tệp bỏ qua sản phẩm trung gian và hai bản PDF giống nhau gồm đầu ra trực tiếp cùng bản đặt tên để nộp. Bài trình bày gồm 62 trang, bao quát tích vô hướng, Jacobi, Blocked Cholesky, CG, cấu hình và kết quả OpenMP/MPI/CUDA. Các khối bài toán, thuật toán và kết luận dùng màu riêng; tiêu đề mỗi khối mô tả trực tiếp nội dung thay vì dùng nhãn chung chung. Chuỗi Cholesky dùng nhất quán $A_{11},A_{21},A_{22},L_{11},L_{21},S$ từ cơ sở phân rã tới tuần tự, cấu trúc song song, PCAM và API. Chuỗi CG giới thiệu $\rho_k,\alpha_k,\beta_k$ trước khi sử dụng và giữ cùng ký hiệu qua các mức trình bày. Placeholder tích vô hướng được chuyển vào phần cấu hình--kết quả; speedup ứng dụng, strong scaling và efficiency được tách mốc rõ ràng. Phần lý thuyết Jacobi nêu chi phí từ số hệ số xét trên mỗi hàng, còn thuộc tính ma trận đặc chỉ xuất hiện ở phần dữ liệu benchmark.
- **Phần đã sử dụng** — Toàn bộ project trong `human-doc/slides-group29/`, gồm nguồn LaTeX, `contents/`, `images/`, `ref.bib`, logo, `README.md`, `.gitignore`, `main.pdf` và `nhom-29-giai-he-tuyen-tinh-song-song.pdf`.
- **Chỉnh sửa của nhóm** — Bài trình bày giữ trang bìa của template, tổ chức từng bài toán theo thứ tự tuần tự, cấu trúc song song, PCAM và ánh xạ OpenMP/MPI/CUDA; phần benchmark được đặt riêng ở phần cấu hình và kết quả. Các góp ý về cỡ chữ, khoảng cách, khối nội dung, màu và tiêu đề khối, chú thích ký hiệu, mục lục theo phần, bảng thuật toán Cholesky, tính liên tục của hệ ký hiệu và tránh logo che nội dung đã được phản ánh trong nguồn cuối.
- **Kiểm chứng** — Biên dịch lại bằng `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`; kiểm tra PDF có 62 trang bằng `pdfinfo`; xác nhận log không có `Overfull \\vbox`, lỗi LaTeX hoặc lỗi package; xem contact sheet toàn bộ 62 trang và phóng lớn các trang Cholesky, CG, định nghĩa chỉ số cùng bảng CUDA; xác nhận `main.pdf` và bản PDF đặt tên có cùng SHA-256; chạy `git diff --check` và kiểm tra danh sách tệp staged để bảo đảm không có sản phẩm trung gian LaTeX.
- **Commit/issue liên quan** — `732dc95` (add slide project); `b9a17dc` (fix Cholesky block slide); `0e60927` (fix Cholesky block dimensions); `cdbe1ff` (polish Cholesky dimension labels); `12b8be0` (align slide notation and metrics); `4c84e72` (separate Jacobi theory from benchmark data).

## 30. Chuẩn bị benchmark tích vô hướng OpenMP và MPI

- **Thời gian** — 20/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Hoàn thiện đường chạy độc lập cho tích vô hướng OpenMP/MPI và chuẩn bị chiến dịch có thể tự động build, kiểm chứng, đo và lưu kết quả trên Lightning AI 16 core vật lý.
- **Prompt chính hoặc bản tóm tắt** — Người dùng yêu cầu chuẩn bị tích vô hướng OpenMP và MPI để sau đó có thể tự bật Lightning và chạy kết quả. Cần tận dụng mã thuật toán đã có, không trộn bài tích vô hướng vào runner giải hệ, dùng cùng dải 1--16 core và chỉ tạo số liệu hiệu năng trên Lightning.
- **Kết quả** — Thêm chương trình `pls_dot_product` sinh hai vector FP64 xác định, tính tổng tham chiếu số nguyên và xuất một bản ghi JSON cho backend tuần tự, OpenMP hoặc MPI. Thêm runner riêng có lưu log, metadata, checksum mô tả đầu vào, resume và dùng bộ tổng hợp speedup/scaling hiện có. Validation có 10 cấu hình; main có 51 cấu hình trên ba độ dài `2^20`, `2^24`, `2^26`, một warm-up và năm lượt đo. MPI đo trọn hai `Scatterv`, tích cục bộ và `Allreduce`; OpenMP/MPI cùng dùng `{1,2,4,6,8,10,12,16}` đơn vị xử lý. Thêm script tạo ba biểu đồ và runbook quy định cổng kiểm chứng, phạm vi đo và điều kiện dừng.
- **Phần đã sử dụng** — `apps/dot_product/main.cpp`, `apps/CMakeLists.txt`, `benchmarks/runner/run_dot_product.py`, `plot_dot_product_results.py`, hai campaign `configs/benchmark/dot-product-lightning-16core-*.json`, test runner, README và `human-doc/ke-hoach-dot-product-lightning-16core.md`.
- **Chỉnh sửa của nhóm** — Benchmark chính chỉ dùng 16 core vật lý đã xác nhận ở phiên trước; không dùng 32 hardware thread. Đầu vào tự sinh thay vì lưu tệp vector lớn, nhưng công thức sinh và tổng tham chiếu được ghi trong campaign/runbook. Thời gian sinh dữ liệu và khởi động tiến trình không được tính vào `solve_ms`.
- **Kiểm chứng** — Local chạy `py_compile`, `json.tool`, `tests/benchmark_runner_test.py` và `git diff --check`; test xác nhận đúng 10/51 cấu hình, config ID duy nhất và lệnh MPI giữ binding theo core. Vì local thiếu Ninja, dùng `clang++` biên dịch trực tiếp bản tuần tự với cảnh báo ở mức lỗi; smoke test `n=17` và `n=2^20` đều trả `success`, sai số tuyệt đối bằng 0. Không chạy benchmark hiệu năng trên local; OpenMP/MPI runtime, build preset và số liệu chính chờ Lightning.
- **Commit/issue liên quan** — `81ebceb` (prepare dot product benchmark).

## 31. Chạy và báo cáo benchmark tích vô hướng OpenMP/MPI

- **Thời gian** — 20/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Tự khởi động Lightning AI sau khi mã đã sẵn sàng, kiểm chứng và chạy chiến dịch tích vô hướng OpenMP/MPI, đồng bộ toàn bộ bằng chứng, dừng máy rồi phân tích kết quả.
- **Prompt chính hoặc bản tóm tắt** — Sau khi chuẩn bị xong, có thể tự bật Lightning và chạy kết quả. Chỉ dùng đúng máy Data prep đã biết, build từ clone sạch, chạy validation trước main, lưu metadata từng nền tảng và không lấy số hiệu năng từ local.
- **Kết quả** — Khởi động Studio `parallel-linear-system` trên `n2d-standard-32`; API chạy lệnh trả 403 nên dùng SSH key đã cấu hình sẵn. Preflight xác nhận AMD EPYC 7B13, 16 core vật lý/32 hardware thread, một NUMA node và 125,8 GiB RAM. Ba preset native Release build thành công; CTest đạt 2/2 tuần tự, 2/2 OpenMP và 6/6 MPI. Validation đạt 10/10; main đạt 255/255 measurement trong 51 cấu hình, tổng 306 bản ghi. Mọi kết quả có sai số tuyệt đối bằng 0 và stderr rỗng. OpenMP đạt speedup tốt nhất 1,703; 3,297; 4,536 ở `2^20`, `2^24`, `2^26`. MPI đạt strong-scaling speedup tốt nhất 2,708; 3,625; 3,383 so với MPI một rank nhưng không vượt binary tuần tự vì vùng đo gồm hai `Scatterv` và `Allreduce`. Viết báo cáo, metadata và ba biểu đồ SVG; tải archive về, kiểm tra checksum rồi xác nhận Studio `Stopped`.
- **Phần đã sử dụng** — Kết quả verified `results/verified/lightning-dot-product-cpu/`, metadata `benchmarks/environments/lightning-dot-product-cpu-16-20261220.json`, `human-doc/dot_product_benchmark.md`, ba hình `human-doc/figures/dot-product-*.svg`, tài liệu OpenMP/MPI tích vô hướng, runbook và README.
- **Chỉnh sửa của nhóm** — `solve_ms` MPI giữ đúng phạm vi end-to-end của API hiện tại: phát kích thước, cấp phát đoạn cục bộ, hai `Scatterv`, tính cục bộ và `Allreduce`; khởi động tiến trình và sinh dữ liệu nằm ngoài. Báo cáo tách speedup so với tuần tự khỏi strong scaling theo mốc một đơn vị xử lý để tránh kết luận sai. Không suy đoán credit vì không đọc số dư đầu/cuối phiên.
- **Kiểm chứng** — Remote: topology/toolchain đạt preflight; ba preset build và CTest đạt; validation 10/10; main có 51 warm-up, 255 measurement, 306 `run_id` duy nhất, mọi record `success`, sai số tuyệt đối lớn nhất 0, stderr khác rỗng bằng 0. `raw.jsonl` main có SHA-256 `2c49c802...1ecf0`; archive remote/local cùng SHA-256 `afd784af...c63e8`. Local: kiểm tra lại toàn bộ JSONL, JSON metadata, `git diff --check`; ba SVG được tạo lại hai lần với checksum không đổi. SDK xác nhận Studio `Stopped` sau khi đồng bộ.
- **Commit/issue liên quan** — `da1e966` (complete dot product benchmark).

## 32. Chuẩn bị benchmark tích vô hướng CUDA trên Lightning AI

- **Thời gian** — 20/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Hoàn thiện đường chạy CUDA độc lập cho tích vô hướng và khóa sẵn cổng kiểm tra, cấu hình L4/A100 cùng quy trình lưu metadata trước khi bật GPU tính phí.
- **Prompt chính hoặc bản tóm tắt** — Người dùng yêu cầu chuẩn bị để mở GPU sau khi benchmark tích vô hướng OpenMP/MPI đã hoàn tất. Cần tận dụng kernel reduction hiện có, không chạy GPU ở bước chuẩn bị, không suy đoán kết quả và phải bảo đảm phiên GPU có thể bắt đầu từ một commit sạch.
- **Kết quả** — Nối backend CUDA vào `pls_dot_product`, thêm tham số thread/block và các số đo cấp phát, H2D, reduction, toàn bộ lời gọi từ dữ liệu host, D2H, đồng bộ scalar cùng peak device memory. Mở rộng runner cho CUDA, khóa bốn campaign L4/A100 gồm 4 ca validation và 15 cấu hình chính mỗi GPU, thêm Compute Sanitizer riêng cho tích vô hướng và runbook quy định thứ tự preflight, build, CTest, sanitizer, validation, benchmark, checksum và dừng Studio. Ba độ dài chính là `2^20`, `2^24`, `2^26`; mỗi cấu hình chạy một warm-up và năm measurement với 64/128/256/512 thread mỗi block.
- **Phần đã sử dụng** — Giao diện và mã CUDA tích vô hướng, ứng dụng `pls_dot_product`, CMake ứng dụng, `run_dot_product.py`, test CUDA/runner, bốn cấu hình `dot-product-lightning-{l4,a100}-{validation,main}.json`, script `gpu_sanitize_dot_product.sh`, tài liệu CUDA, runbook GPU và README.
- **Chỉnh sửa của nhóm** — GPU chưa được bật trong bước này. L4 được chọn làm điểm chạy đầu tiên; A100 được chuẩn bị như phép so sánh tùy chọn. Efficiency không được tính từ số CUDA thread; `d2h_ms` và `scalar_sync_ms` cùng đo lần lấy scalar cuối nên không được cộng như hai pha độc lập.
- **Kiểm chứng** — Local chạy `py_compile`, kiểm tra cú pháp bốn JSON, `bash -n`, `tests/benchmark_runner_test.py` và `git diff --check`; tất cả đạt. Test xác nhận đúng 4/15 cấu hình cho mỗi GPU, config ID duy nhất, lệnh giữ thread/block và loại kích thước block không phải lũy thừa hai. CMake CPU không-CUDA cấu hình/build thành công bằng Unix Makefiles; smoke test `n=17` và `n=2^20` trả `success`, sai số tuyệt đối 0. Local không có `nvcc` hoặc GPU nên build CUDA, CTest CUDA, Compute Sanitizer và số liệu hiệu năng vẫn là cổng bắt buộc sau khi bật Studio.
- **Commit/issue liên quan** — `3a9db96` (prepare GPU dot product benchmark).

## 33. Chạy và báo cáo benchmark tích vô hướng CUDA trên Lightning AI L4

- **Thời gian** — 20/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Kiểm chứng runtime cho đường chạy tích vô hướng CUDA độc lập, chạy chiến dịch L4 đã khóa, lưu đầy đủ bằng chứng và phân tích riêng phần reduction với toàn bộ lời gọi từ dữ liệu host.
- **Prompt chính hoặc bản tóm tắt** — Người dùng báo Studio GPU đã bật. Cần xác định đúng model trước khi chạy, dùng clone sạch đúng commit chuẩn bị, chỉ chạy main sau khi Debug/Release, CTest, bốn Compute Sanitizer và validation đều đạt; tải kết quả, kiểm tra checksum rồi dừng Studio để tiết kiệm credit.
- **Kết quả** — Xác nhận một NVIDIA L4 23.034 MiB, compute capability 8.9, CUDA 13.0 và 8 CPU logic. Debug/Release build đủ 42/42 target và mỗi preset đạt 3/3 CTest. Bốn Compute Sanitizer sạch; validation đạt 4/4. Main đạt 75/75 measurement trong 15 cấu hình và 90/90 `run_id` duy nhất khi tính warm-up; mọi kết quả có sai số tuyệt đối bằng 0, không có stderr. 64 thread/block nhanh nhất ở cả ba kích thước; tại `2^26`, `solve_ms` là 4,364 ms, speedup 26,819× và băng thông hiệu dụng 246,0 GB/s. Toàn bộ lời gọi CUDA là 384,216 ms, chậm hơn tuần tự vì mỗi process khởi tạo context, cấp phát lại và truyền 1 GiB từ host.
- **Phần đã sử dụng** — Kết quả verified `results/verified/lightning-dot-product-gpu/`, metadata `benchmarks/environments/lightning-dot-product-l4-20261220.json`, báo cáo `human-doc/dot_product_gpu_benchmark.md`, bốn hình `human-doc/figures/dot-product-cuda-*.svg`, script vẽ, tài liệu CUDA, runbook và README.
- **Chỉnh sửa của nhóm** — Speedup chỉ dùng CPU tuần tự trên cùng host L4; không trộn số OpenMP/MPI từ máy Data prep khác. Không tính efficiency theo số CUDA thread. `scalar_sync_ms` là thời gian host chờ scalar sau khi kernel đã được đưa vào stream, nên bao gồm thời gian chờ reduction; `d2h_ms` hiện trùng giá trị này và không được cộng như pha độc lập. Số dư và giá hiện tại không có trong tiến trình remote nên metadata để `null`, không suy đoán từ phiên cũ.
- **Kiểm chứng** — Remote: preflight đạt; 42/42 target ở hai preset; CTest 3/3 ở hai preset; `memcheck`, `initcheck`, `synccheck` 0 lỗi và `racecheck` 0 hazard; validation 4/4; main 75/75, 90 bản ghi, sai số lớn nhất 0, stderr khác rỗng bằng 0. `raw.jsonl` có SHA-256 `ee9b1137...3052c`; archive remote/local cùng SHA-256 `c4c93cb9...73ef`. Local: kiểm tra lại JSONL/JSON, test runner, `py_compile`, `git diff --check`; bốn SVG tạo lại hai lần có checksum không đổi. Lightning SDK xác nhận Studio chuyển từ `Running` sang `Stopped` sau khi đồng bộ.
- **Commit/issue liên quan** — `d98c739` (complete CUDA dot product benchmark).

## 34. Cập nhật slide Nhóm 29 về thuật toán song song và kết quả thực nghiệm

- **Thời gian** — 20/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Trình bày cách giải tuần tự, các phép tính độc lập, thiết kế PCAM và kết quả đo cho từng bài toán.
- **Prompt chính hoặc bản tóm tắt** — Đưa kết quả tích vô hướng vào phần thứ nhất, sắp xếp kết quả của ba bộ giải theo bài toán và làm rõ cách phân rã tiếp phần bù Schur trong PCAM, OpenMP, MPI và CUDA.
- **Kết quả** — Cập nhật bộ slide Beamer 69 trang, bổ sung kết quả tích vô hướng trên CPU và GPU L4 cùng ba biểu đồ CUDA. Phần Cholesky trình bày cách tìm các khối của L, điều kiện dừng và cách ba phiên bản chuyển từ GEMM sang POTRF ở vòng tiếp theo.
- **Phần đã sử dụng** — Nguồn LaTeX, biểu đồ và hai bản PDF trong `human-doc/slides-group29/`.
- **Chỉnh sửa của nhóm** — Nhóm chọn ký hiệu p cho kích thước khối, yêu cầu trình bày Cholesky tuần tự trước Blocked Cholesky và phân biệt các bước phân rã với thế tiến, thế lùi.
- **Kiểm chứng** — Đối chiếu bảng PCAM và cách xử lý phần bù Schur với `human-doc/cholesky_pcam.md` và ba phiên bản trong `src/cholesky/`. Biên dịch bằng `latexmk`, kiểm tra hình ảnh các trang đã sửa và đối chiếu văn bản trước, sau lần sửa cuối. Chỉ trang 30 và 31 thay đổi trong lần sửa này. Hai bản PDF trùng khớp theo `cmp`.
- **Commit/issue liên quan** — `31551fa` (update group 29 slides with dot product results and blocked Cholesky recursion).

## 35. Phân tích hiệu suất của ba bộ giải và cập nhật thông tin Nhóm 85

- **Thời gian** — 20–21/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Làm rõ các phép tính độc lập trong CG và giải thích sự khác biệt về hiệu suất giữa các mô hình song song.
- **Prompt chính hoặc bản tóm tắt** — Vẽ các nhánh tính song song trong một lần lặp CG, thống nhất cách ghi thời gian và dành một trang cho từng bộ giải để phân tích thuận lợi, nút thắt và nguyên nhân giới hạn hiệu suất.
- **Kết quả** — Bản trình chiếu 72 trang có sơ đồ CG, mô tả dữ liệu và phạm vi đo, bảng kiểm chứng nghiệm, biểu đồ cập nhật và các trang nhận xét 48, 52, 56. Đã điều chỉnh kết luận theo trường hợp Jacobi nhanh hơn CG trên A100 ở n = 1 024.
- **Phần đã sử dụng** — Nguồn Beamer, tám biểu đồ và hai bản PDF trong `human-doc/slides-group29/`. Phần giải thích Jacobi dựa trên các phiên bản tuần tự, OpenMP, MPI và CUDA hiện có trong kho mã.
- **Chỉnh sửa của nhóm** — Giữ riêng bảng OpenMP và MPI, ghi thời gian theo ký hiệu khoa học và phân tích ảnh hưởng của băng thông bộ nhớ, đồng bộ, phân bố công việc. Các nhận định về giới hạn phần cứng dựa trên cấu trúc thuật toán và kết quả đã đo.
- **Kiểm chứng** — Đối chiếu 339 giá trị trong bảng với `results/verified/`, kiểm tra số lần lặp trong `raw.jsonl` và xem các trang đã sửa. `latexmk` xác nhận PDF cập nhật, `cmp` xác nhận hai bản PDF giống nhau. Không chạy lại benchmark.
- **Bổ sung ngày 21/12/2026** — Theo yêu cầu của nhóm, đổi số nhóm từ 29 thành 85 trên bìa, chân trang, trang cảm ơn và thông tin tác giả PDF. Thay dòng nội dung trên bìa bằng thông tin giảng viên hướng dẫn và thêm tên, mã số của hai thành viên theo danh sách nhóm cung cấp. Bản nộp mang tên `nhom-85-giai-he-tuyen-tinh-song-song.pdf`. Giữ đường dẫn cũ cho các góp ý đã có.
- **Kiểm chứng bổ sung** — Biên dịch lại bằng `latexmk`, xem trang bìa và trang cảm ơn. Đối chiếu văn bản cả 72 trang với bản trước, xác nhận tên và mã số trên bìa, kiểm tra nội dung từ trang 2 đến trang 72 chỉ đổi số nhóm. Hai bản xuất trùng với `main.pdf` theo `cmp`.
- **Commit/issue liên quan** — `424d87f` (refine group 29 slides on parallel CG and solver efficiency), `a84ad80` (update group 85 slide cover with advisor and team members).

## 36. Đổi tên thư mục slide Nhóm 85

- **Thời gian** — 21/12/2026.
- **Người sử dụng** — Đoàn Vĩnh Nhân.
- **Công cụ/mô hình** — Codex.
- **Mục đích** — Đồng bộ tên thư mục với số nhóm trên bản trình chiếu.
- **Prompt chính hoặc bản tóm tắt** — Tăng cỡ chữ thông tin trên bìa, đổi tên thư mục thành `slides-group85`, commit và đẩy lên GitHub với thông điệp đã chỉ định.
- **Kết quả** — Chuyển toàn bộ dự án Beamer sang `human-doc/slides-group85/`. Cỡ chữ học phần, giảng viên và thành viên trên bìa tăng từ 8 lên 11 pt.
- **Phần đã sử dụng** — Nguồn LaTeX, tài nguyên, hướng dẫn biên dịch và các bản PDF trong thư mục mới.
- **Chỉnh sửa của nhóm** — Giữ tên các tệp PDF hiện có. Bản nộp là `nhom-85-giai-he-tuyen-tinh-song-song.pdf`.
- **Kiểm chứng** — So sánh văn bản 72 trang trước và sau khi tăng cỡ chữ. Tại thư mục mới, `latexmk` xác nhận bản biên dịch đã cập nhật, `pdfinfo` xác nhận tác giả Nhóm 85 và `cmp` xác nhận các bản xuất trùng nhau.
- **Commit/issue liên quan** — lastest commit - change directory name cause mistake


## 37. Rà soát và cập nhật cấu trúc báo cáo

- **Thời gian:** 24/12/2026.
- **Người sử dụng:** Đặng Thị Thùy Dương.
- **Công cụ/mô hình:** ChatGPT (GPT-6.2).
- **Mục đích:** Tham khảo cách tổ chức báo cáo phù hợp với phạm vi triển khai thực tế của đồ án và hạn chế nội dung trùng lặp.
- **Nội dung trao đổi với AI:** Rà soát khung báo cáo 7 chương, xem xét các mục có thể gộp, phân biệt phần lý thuyết, thiết kế PCAM, cài đặt và thực nghiệm. Tham khảo phương án phân công giữa hai thành viên.
- **Kết quả hỗ trợ:** AI đề xuất khung 5 chương và hỗ trợ soạn bản cập nhật `human-doc/outline_table.md` theo cấu trúc đã thống nhất.
- **Phần được sử dụng:** Cấu trúc mục lục, mô tả nội dung từng mục, liên hệ với checklist và bảng phân công.
- **Quyết định của người sử dụng:** Thống nhất khung báo cáo 5 chương và phân công theo nội dung phụ trách. Giữ nguyên checklist 16 bước.
- **Kiểm chứng:** Cấu trúc mới đã được thống nhất. Cần đối chiếu nội dung báo cáo với mã nguồn, log thực nghiệm và tài liệu tham khảo trong quá trình viết. Lần trao đổi này không tạo kết quả thực nghiệm mới.
- **Commit/issue liên quan** — `lastest commit - prepare enviroment`.

lastest commit - Update report outline and AI documentation

## Mẫu cho phiên tiếp theo

- **Thời gian** — [ĐIỀN].
- **Người sử dụng** — [ĐIỀN].
- **Công cụ/mô hình** — [ĐIỀN].
- **Mục đích** — [ĐIỀN].
- **Prompt chính hoặc bản tóm tắt** — [ĐIỀN].
- **Kết quả** — [ĐIỀN].
- **Phần đã sử dụng** — [ĐIỀN].
- **Chỉnh sửa của nhóm** — [ĐIỀN].
- **Kiểm chứng** — [ĐIỀN lệnh chạy, test, log, số liệu hoặc nguồn đã kiểm tra].
- **Commit/issue liên quan** — [ĐIỀN].

## Tuyên bố

Nhóm chịu trách nhiệm về tính đúng đắn, bản quyền, số liệu thực nghiệm và mọi nội dung đã nộp.
