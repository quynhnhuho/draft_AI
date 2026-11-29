# HCMUE FIT Chat – Chatbot tư vấn tuyển sinh Khoa Công nghệ Thông tin

Đồ án Trí tuệ nhân tạo – Nhóm 31, Đề 03. Chatbot hiểu câu hỏi tiếng Việt của thí sinh/sinh viên,
trả lời từ cơ sở tri thức **kèm nguồn và năm áp dụng**, tư vấn chọn ngành bằng hệ luật và gợi ý lộ trình
đăng ký học phần. Toàn bộ thuật toán AI là mã Python của nhóm; giao diện web (Flask + HTML/CSS/JS) chỉ gọi
và hiển thị kết quả. **Không dùng API mô hình ngôn ngữ lớn, không cần khóa API, chạy được không cần GPU.**

| Chức năng | Nội dung | Mã nguồn |
|---|---|---|
| C1 – Tìm kiếm | Lập lộ trình học tối ưu: BFS, A*, quay lui – nhánh cận | `src/planner/` |
| C2 – Tập luật, suy diễn | Tư vấn chọn ngành: 33 luật, suy diễn tiến / lùi, ID3 | `src/advisor/` |
| C3 – TensorFlow/Keras | Phân loại ý định: tiền xử lý tiếng Việt, Naive Bayes, LSTM, Conv1D | `src/nlu/`, `notebooks/`, `models/` |
| C4 – Ứng dụng tích hợp | Chatbot web tích hợp C1–C3 | `src/app/` |

## 1. Thành viên

| STT | Họ và tên | MSSV | Phụ trách |
|---|---|---|---|
| 1 | `<Họ tên>` | `<MSSV>` | `<…>` |
| 2 | `<Họ tên>` | `<MSSV>` | `<…>` |
| 3 | `<Họ tên>` | `<MSSV>` | `<…>` |
| 4 | `<Họ tên>` | `<MSSV>` | `<…>` |

> Nhóm điền bảng trên và dòng "Thành viên phụ trách" ở đầu `src/planner/bfs.py`, `a_sao.py`, `nhanh_can.py`.

## 2. Môi trường đã chạy thử

Yêu cầu: **Python 3.11 trở lên** (đã thử thêm 3.10), **TensorFlow 2.21, Keras 3**, chỉ cần CPU.

| Hệ điều hành | Python | Kết quả |
|---|---|---|
| Ubuntu 24.04, chỉ CPU | 3.13.18 | `pytest` 100/100 · `python demo.py` ~5–10 giây (lần đầu nạp TensorFlow ~30 giây) · `python -m src.app` |
| Ubuntu 24.04, chỉ CPU | 3.11.18 | như trên |
| Ubuntu 24.04, chỉ CPU | 3.10.20 | như trên (Keras 3.12, nạp mô hình bằng chế độ tương thích – xem mục 7) |

Mọi thư viện trong `requirements.txt` đều có bản cài sẵn cho **Python 3.10–3.13 trên Windows, Linux, macOS**
(đã kiểm tra bằng `pip download`); nhóm chưa chạy thử trực tiếp trên Windows/macOS.

## 3. Cài đặt

Mở cửa sổ lệnh tại thư mục dự án (thư mục chứa `demo.py`), tạo môi trường ảo:

```bash
python -m venv .venv
```

Kích hoạt môi trường – Windows:

```bash
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

Cài thư viện (cần Internet một lần):

```bash
python -m pip install -r requirements.txt
```

Mô hình đã huấn luyện có sẵn trong `models/` – **không cần huấn luyện lại**.

## 4. Chạy chương trình

Mọi lệnh chạy tại **thư mục gốc của dự án**, sau khi đã kích hoạt `.venv`.

**Demo Chức năng 1, 2, 3 trên dữ liệu mẫu `data/sample/`** (không cần giao diện, ~5–40 giây trên CPU):

```bash
python demo.py
```

Demo in ra:
- **C1:** mô hình bài toán; 3 tình huống × 3 thuật toán (chi phí = số học kỳ, số nút mở rộng/sinh, thời gian); lộ trình chi tiết; tự kiểm tra lộ trình thỏa mọi ràng buộc; 2 tình huống dữ liệu nhập sai.
- **C2:** tham số tuyển sinh; bảng điểm xét tuyển; các luật kích hoạt theo thứ tự; ngành gợi ý và xếp hạng; gợi ý chỉ theo sở thích; suy diễn lùi (chuỗi chứng minh / điều kiện thất bại / dữ kiện cần hỏi thêm); ID3 hai tầng, cây scikit-learn và tập luật rút trích.
- **C3:** ví dụ tiền xử lý; so sánh 4 mô hình; accuracy, macro F1, P/R/F1 từng ý định trên 99 câu test; các câu dự đoán sai; bảng ảnh hưởng của ngưỡng τ; ví dụ dự đoán top-3.

Từng chức năng riêng (ghép được, ví dụ `python demo.py c1 c3`):

```bash
python demo.py c1
```

```bash
python demo.py c2
```

```bash
python demo.py c3
```

Lưu kết quả demo ra file để đưa vào báo cáo:

```bash
python demo.py --luu ket_qua_demo.txt
```

**Chức năng 4 – chatbot web.** Chạy lệnh dưới, chờ dòng `Mở trình duyệt tại: http://127.0.0.1:5000`, rồi mở địa chỉ đó; nhấn `Ctrl + C` để tắt:

```bash
python -m src.app
```

Tùy chọn: `python -m src.app --port 8000` (đổi cổng), `python -m src.app --nb` (dùng baseline Naive Bayes nếu
máy không cài được TensorFlow).

**Các lệnh khác**

| Việc | Lệnh |
|---|---|
| C2 – ID3 hai tầng, cây scikit-learn, rút luật, lưu hình vào `images/` | `python -m src.advisor.kiem_chung_sklearn` |
| C3 – huấn luyện lại (Colab hoặc Jupyter) | mở `notebooks/N31_De03_Train.ipynb`, chạy hết; giải nén `models.zip` vào `models/` |
| C4 – đánh giá end-to-end 44 lượt hội thoại | `python -m src.app.chatbot.danh_gia` |
| Toàn bộ kiểm thử tự động (100 test, `src/app/tests/`) | `pytest -q` |

## 5. Cấu trúc thư mục

```
Nhom31_De03/
├── .git/                 thư mục ẩn của Git (lịch sử commit) – KHÔNG xóa
├── .gitignore            bỏ qua venv/, __pycache__/, logs/, dữ liệu lớn
├── README.md             thành viên, cài đặt, cách chạy, nguồn dữ liệu
├── requirements.txt      thư viện kèm phiên bản (tensorflow==2.21.0, keras==3.15.1, …)
├── demo.py               chạy Chức năng 1 – 3 trên dữ liệu mẫu (nằm riêng ở thư mục gốc)
├── src/                  mã nguồn – chỉ gồm 4 chức năng
│   ├── planner/          C1 – tìm kiếm: model.py, bfs.py, a_sao.py, nhanh_can.py, dieu_phoi.py
│   ├── advisor/          C2 – tập luật, suy diễn: rules.py, inference.py, facts.py, diem.py, tu_van.py,
│   │                          tham_so.py, kiem_chung_sklearn.py (ID3)
│   ├── nlu/              C3 – TensorFlow/Keras: preprocess.py, classifier.py (+ script thử nghiệm train_*.py)
│   └── app/              C4 – ứng dụng tích hợp: server.py (Flask), __main__.py (python -m src.app),
│       ├── chatbot/           engine.py (định tuyến, ngưỡng, chuyển cán bộ), flows.py, entities.py, kb.py,
│       │                      pham_vi.py, danh_gia.py
│       ├── web/               markdown_lite.py (câu trả lời → HTML đã escape)
│       ├── templates/         index.html
│       ├── static/            css/, js/, img/ (logo, favicon)
│       └── tests/             kiểm thử tự động C1–C4 (pytest, 100 test) + kịch bản hội thoại scenarios.yaml
├── data/                 dữ liệu đầy đủ (mục 6)
│   └── sample/           dữ liệu mẫu đủ để chạy demo.py
├── models/               mô hình đã huấn luyện intent_model.keras + tokenizer, nhãn, ngưỡng, số liệu
└── notebooks/            notebook huấn luyện C3 (N31_De03_Train.ipynb, bản .py tương ứng)
```

## 6. Dữ liệu – nguồn và giấy phép

| File | Nội dung | Nguồn | Giấy phép / ghi chú |
|---|---|---|---|
| `data/hoc_phan.csv` | 28 học phần (75 TC) | Chương trình đào tạo ban hành kèm Quyết định 2619/QĐ-ĐHSP ngày 04/09/2024, Trường ĐHSP TP.HCM | Văn bản công khai của Trường; nhóm trích để học tập. Mã, tên, tín chỉ, học phần học trước khớp CTĐT; cột `hoc_ky_mo` (Lẻ/Chẵn) là **mô phỏng** dựa trên kế hoạch đào tạo (2 học phần COMP1016, COMP1332 khác kế hoạch CTĐT) |
| `data/tuyen_sinh_2026.json` | Tổ hợp, ngưỡng, điểm chuẩn 2026 (tham số C2) | Nhóm tổng hợp từ fanpage tuyển sinh của Trường (link trong file) | Trường không ban hành công văn riêng; nhóm xác nhận fanpage là nguồn chính thức (`da_kiem_chung: true`) |
| `data/knowledge_base.json` | Cơ sở tri thức của chatbot (44 mục, mỗi mục có `nguon`, `nam`) | Fanpage tuyển sinh, Cổng Chính phủ (điểm chuẩn, tổ hợp); QĐ 2465, QĐ 2849 (học phí); NĐ 116/2020 (hỗ trợ sinh viên sư phạm); QĐ 2892, thông báo KTX (ký túc xá); KH 539/KH-ĐHSP (nhập học 2026); Quy trình xét học bổng KKHT (2023); CTĐT CNTT (QĐ 2619) và Cẩm nang tuyển sinh 2025 của Khoa (CTĐT, việc làm) | Văn bản công khai của Trường/Chính phủ; mọi mục đã kiểm chứng |
| `data/survey.csv` | 15 mẫu khảo sát, 4 thuộc tính (ID3) | Nhóm tự khảo sát | Dữ liệu ẩn danh của nhóm, dùng cho học tập |
| `data/intents.csv` | 660 câu, 11 ý định | Nhóm tự viết / thu thập | Dữ liệu của nhóm, dùng cho học tập. Khai báo câu do LLM gợi ý (nếu có) trong báo cáo |
| `data/out_of_scope.csv` | 82 câu ngoài phạm vi | Nhóm tự viết | Như trên |
| `data/sample/` | Dữ liệu mẫu cho `demo.py`: bản sao `hoc_phan.csv`, `survey.csv`, `tuyen_sinh_2026.json`; 99 câu test và 41 câu ngoài phạm vi **không dùng khi huấn luyện**; `tinh_huong.json` (hồ sơ mẫu do nhóm đặt) | Trích từ các file trên | Như trên. `demo.py` chỉ đọc `data/sample/` và `models/` |
| `src/app/static/img/logo_*.png`, `favicon*` | Logo Trường và Khoa (favicon thu nhỏ từ logo Khoa) | Bộ nhận diện HCMUE (qua mockup Figma của nhóm) | Thuộc sở hữu của Trường ĐHSP TP.HCM; chỉ dùng trong đồ án |

Dữ liệu đầy đủ đều nhỏ (< 1 MB) nên được nộp kèm, không cần link tải. Font Inter (giấy phép SIL OFL) được
tải từ Google Fonts; khi không có mạng, giao diện tự dùng font hệ thống.
Thư viện chính: TensorFlow/Keras (Apache-2.0), scikit-learn (BSD-3), Flask (BSD-3), underthesea (GPL-3.0).

## 7. Lưu ý khi chấm

- **Python 3.10:** Keras mới nhất cho Python 3.10 là 3.12 (requirements.txt tự chọn theo phiên bản Python).
  Mô hình được lưu bằng Keras mới hơn nên `src/nlu/classifier.py` tự bỏ trường rỗng `quantization_config`
  trên bản sao tạm khi nạp; trọng số và kết quả không đổi (`python demo.py c3` in "KHỚP").
- Lần đầu chạy `demo.py` / `python -m src.app` mất 10–30 giây để nạp TensorFlow; các lần trả lời sau ~10–30 ms.
- `logs/` (hội thoại, câu chuyển cán bộ, đánh giá Hữu ích / Chưa đúng) được tạo khi chạy web, không nộp.

## 8. Nộp bài

Thư mục nộp tên **`Nhom31_De03`**, giữ nguyên thư mục ẩn **`.git/`** (lịch sử commit), **không** kèm
`.venv/`, `__pycache__/`, `logs/`. Cách chắc chắn nhất là clone một bản sạch rồi nén cả thư mục:

```bash
git clone https://github.com/quynhnhuho/draft_AI.git Nhom31_De03
```

Sau đó nén thư mục `Nhom31_De03` (chuột phải → Compress / Send to → Compressed folder). Bản clone mới chưa có
`.venv/` hay `__pycache__/` nên không cần xóa gì; trên Windows bật "Hidden items" để thấy `.git/` nằm trong thư mục.

## 9. Video demo

`<link video demo>`
