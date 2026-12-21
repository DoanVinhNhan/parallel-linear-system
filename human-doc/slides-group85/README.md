# Slide báo cáo Nhóm 85

Đây là project Beamer độc lập của bài trình bày về giải hệ tuyến tính song
song. Thư mục lưu cùng nhau nguồn LaTeX, tài nguyên hình ảnh, tài liệu tham
khảo và bản PDF để có thể biên dịch lại trực tiếp từ repository.

## Cấu trúc

- `main.tex`: tệp nguồn chính.
- `contents/`: nội dung từng phần của bài trình bày.
- `images/`: biểu đồ PDF dùng trong các slide kết quả.
- `ref.bib`: tài liệu tham khảo.
- `fami-logo.png`: logo của template khoa.
- `main.pdf`: PDF sinh trực tiếp khi biên dịch.
- `nhom-85-giai-he-tuyen-tinh-song-song.pdf` là bản dùng để nộp hoặc trình chiếu.
- `nhom-29-giai-he-tuyen-tinh-song-song.pdf` là bản sao giữ tên tệp cũ.
  Các liên kết góp ý cần trỏ tới thư mục `human-doc/slides-group85/`.

## Biên dịch

Chạy từ thư mục này:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
cp main.pdf nhom-85-giai-he-tuyen-tinh-song-song.pdf
cp main.pdf nhom-29-giai-he-tuyen-tinh-song-song.pdf
```

Nếu không có `latexmk`, có thể chạy:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Các biểu đồ PDF trong `images/` được chuyển từ SVG đã sinh bởi các chiến dịch
benchmark đã kiểm chứng trong repo. Mọi thời gian trong slide là trung vị của
năm lượt đo, sau một lượt làm nóng.
