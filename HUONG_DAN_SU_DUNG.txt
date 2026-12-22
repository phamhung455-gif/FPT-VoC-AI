================================================================================
HƯỚNG DẪN CÀI ĐẶT, SỬ DỤNG & SỬA LỖI PYTHON — FPT-VoC AI (ĐỀ SỐ 03 - IS42A)
Hệ thống AI Phân tích Phản hồi và Mức độ Hài lòng Khách hàng - FPT Shop
================================================================================

Gói sản phẩm hỗ trợ đầy đủ 03 chế độ vận hành linh hoạt (Offline - Local - Online)
phiên bản Executive SaaS UI v2.0, tích hợp 338 quy tắc chuẩn hóa tiếng Việt (có dấu,
KHÔNG DẤU, teencode, tiếng lóng, chữ kéo dài) chống xung đột đồng âm.


Lưu ý về Dashboard sau khi cập nhật:
- Tab 1 và Tab 4 không còn hiển thị số liệu mặc định khi mở ứng dụng.
- Tab 3 không tự chọn dữ liệu mẫu. Người dùng cần upload CSV/XLSX hoặc chủ động
  tích chọn 100 mẫu thử, chọn cột văn bản và bấm Chạy Phân tích Hàng loạt.
- Tab 1 tổng hợp nhãn cảm xúc/chủ đề do AI dự đoán từ chính lô vừa chạy; CSAT chỉ
  tính khi file có cột rating hợp lệ.
- Tab 4 hiển thị số dòng và confidence của lô vừa chạy; Accuracy/Macro-F1/Confusion
  Matrix là chỉ số của tập test độc lập đã gán nhãn, không phải độ chính xác của file
  upload không có nhãn thật.

--------------------------------------------------------------------------------
PHẦN 1: CHẠY NHANH OFFLINE TRÊN TRÌNH DUYỆT (KHÔNG CẦN CÀI PYTHON / KHÔNG CẦN MẠNG)
--------------------------------------------------------------------------------
Phù hợp để kiểm tra nhanh hoặc làm phương án dự phòng khi thuyết trình bảo vệ:
1. Giải nén hoàn toàn tệp ZIP ra một thư mục riêng (KHÔNG chạy trực tiếp trong ZIP).
2. Vào thư mục fpt_voc_ai/ và nhấn đúp chuột vào tệp:
      demo_offline_dashboard.html
3. Mở bằng Google Chrome hoặc Microsoft Edge để dùng đủ 04 thẻ chức năng:
   - Tab 1: Dashboard tổng quan chỉ hiển thị sau khi chạy phân tích ở Tab 3; KPI lấy từ kết quả AI của lô vừa chạy.
   - Tab 2: Phân tích bình luận đơn lẻ (hỗ trợ có dấu, không dấu, teencode, ẩn PII).
   - Tab 3: Phân tích hàng loạt từ tệp .csv và tải báo cáo kết quả (.csv).
   - Tab 4: Chỉ mở sau khi chạy Tab 3; xem độ tin cậy của lô vừa chạy và chỉ số đánh giá mô hình trên tập test độc lập.

--------------------------------------------------------------------------------
PHẦN 2: CHẠY ỨNG DỤNG CHÍNH LOCAL BẰNG PYTHON & STREAMLIT TRÊN WINDOWS
--------------------------------------------------------------------------------
Yêu cầu: Python 3.10 trở lên (tải tại https://www.python.org/downloads/).
* LƯU Ý QUAN TRỌNG KHI CÀI PYTHON: Ở màn hình đầu tiên của bộ cài, BẮT BUỘC
  tích chọn ô [x] "Add python.exe to PATH" rồi mới bấm "Install Now".

Bước 1 — Giải nén vào đường dẫn ngắn không dấu tiếng Việt:
  Nhấn chuột phải vào tệp .zip -> chọn "Extract All..." (Giải nén tất cả),
  ví dụ giải nén vào: D:\FPT_VoC_AI

Bước 2 — Cách chạy nhanh 1-click:
  Vào thư mục fpt_voc_ai và nhấn đúp tệp run_app.bat. Launcher sẽ ưu tiên môi trường
  riêng `.venv`; nếu chưa có thì tự tạo bằng lệnh `python -m venv .venv`.

Bước 3 — Cách chạy thủ công bằng Command Prompt (Khuyên dùng nếu run_app.bat lỗi):
  1. Mở thư mục fpt_voc_ai trong File Explorer.
  2. Bấm chuột vào thanh địa chỉ phía trên cùng, gõ `cmd` rồi nhấn Enter.
  3. Kiểm tra Python bằng lệnh:
        python --version
  4. Tạo và kích hoạt môi trường riêng:
        python -m venv .venv
        .venv\Scripts\activate.bat
  5. Cài đặt thư viện và khởi chạy:
        python -m pip install -r requirements.txt
        python -m streamlit run app.py
  * Nếu lần đầu Streamlit hiện dòng hỏi "Email:", chỉ cần nhấn Enter để bỏ qua.
  * Khi thấy dòng `Local URL: http://localhost:8501`, trình duyệt sẽ tự mở
    (hoặc mở Chrome/Edge và gõ http://localhost:8501 vào thanh địa chỉ).

--------------------------------------------------------------------------------
PHẦN 3: CHẠY ỨNG DỤNG CHÍNH LOCAL BẰNG PYTHON & STREAMLIT TRÊN macOS
--------------------------------------------------------------------------------
Yêu cầu: Python 3.10+ (tải bản macOS installer tại https://www.python.org/downloads/
hoặc cài qua Homebrew: `brew install python`).

Bước 1 — Giải nén tệp ZIP ra thư mục Desktop hoặc Documents (không dấu tiếng Việt).

Bước 2 — Mở Terminal tại thư mục fpt_voc_ai:
  - Nhấn chuột phải vào thư mục fpt_voc_ai -> chọn "New Terminal at Folder"
    (hoặc mở Terminal, gõ `cd ` rồi kéo thả thư mục fpt_voc_ai vào cửa sổ Terminal
    và nhấn Enter).

Bước 3 — Tạo môi trường ảo (khuyên dùng trên macOS để tránh lỗi `externally-managed-environment`):
  python3 --version
  python3 -m venv .venv
  source .venv/bin/activate

Bước 4 — Cài đặt thư viện và khởi chạy:
  pip install --upgrade pip
  pip install -r requirements.txt
  streamlit run app.py

  * Khi Terminal hiện `Local URL: http://localhost:8501`, mở Safari hoặc Chrome
    và truy cập http://localhost:8501.
  * Những lần mở sau chỉ cần chạy:
      source .venv/bin/activate && streamlit run app.py

--------------------------------------------------------------------------------
PHẦN 4: HƯỚNG DẪN SỬ DỤNG GIAO DIỆN http://localhost:8501
--------------------------------------------------------------------------------
- Thanh bên trái (Sidebar): Lọc theo Chi nhánh FPT Shop và Kênh tiếp nhận.
  Ô "Gemini API Key (không bắt buộc)" cứ để trống để chạy miễn phí 100% bằng
  mô hình Học máy nội bộ.
- Tab 1 (Tổng quan Dashboard KPI): Ban đầu hiển thị trạng thái chờ, không lấy số liệu
  mặc định từ data/fptshop_feedback_1500.csv. Sau khi chạy Tab 3, KPI và biểu đồ được
  tính từ nhãn AI dự đoán trên chính lô vừa phân tích. CSAT chỉ tính nếu file có cột rating.
- Tab 2 (Phân tích Phản hồi Đơn lẻ): Chọn 1 trong 5 câu mẫu hoặc nhập bình luận
  bất kỳ (có dấu, không dấu, teencode, SĐT/Email) rồi bấm "Phân tích bằng AI".
- Tab 3 (Phân tích Hàng loạt & Xuất Báo cáo): Tải tệp .csv/.xlsx lên hoặc chủ động
  tích chọn 100 dòng mẫu FPT Shop (mặc định không tự chọn), chọn cột phản hồi và nhấn
  “Chạy Phân tích Hàng loạt”. Kết quả batch có thể lọc và xuất CSV / Excel (.xlsx).
- Tab 4 (Hiệu năng Mô hình): Chỉ hiển thị sau khi có lượt chạy Tab 3. Phần đầu hiển thị
  số dòng và độ tin cậy trung bình của lô vừa chạy; Accuracy, Macro-F1 và ma trận nhầm
  lẫn là đánh giá độc lập đã lưu trên tập test có nhãn (N=300), không phải Accuracy của
  file upload không nhãn.

* LƯU Ý KHI SỬ DỤNG:
  1. KHÔNG tắt cửa sổ CMD (Windows) / Terminal (macOS) khi đang dùng web.
     Khi dùng xong, bấm Ctrl + C trong cửa sổ lệnh rồi mới đóng.
  2. Link http://localhost:8501 chỉ mở được trên chính máy tính đang chạy lệnh.

--------------------------------------------------------------------------------
PHẦN 5: CÁCH XỬ LÝ CÁC LỖI PYTHON / WINDOWS / macOS THƯỜNG GẶP
--------------------------------------------------------------------------------
1. Lỗi nhấn đúp run_app.bat không hiện gì hoặc chớp tắt ngay (Windows):
   - Nguyên nhân A: Chạy trực tiếp bên trong tệp ZIP chưa giải nén -> Hãy giải nén trước.
   - Nguyên nhân B: Quên tích "Add python.exe to PATH" khi cài Python.
     Cách sửa: Chạy lại bộ cài Python (.exe) -> chọn Modify -> Next -> tích
     "Add Python to environment variables" -> Install. Sau đó chạy lại `run_app.bat`.
   - Nguyên nhân C: Windows chặn tệp .bat tải từ mạng.
     Cách sửa: Nhấn chuột phải vào run_app.bat -> Properties -> tích "Unblock"
     ở góc dưới -> Apply -> OK.

2. Lỗi `'pip' / 'streamlit' is not recognized` (Windows):
   - Kích hoạt `.venv` rồi gọi Streamlit qua Python:
       .venv\Scripts\activate.bat
       python -m pip install -r requirements.txt
       python -m streamlit run app.py

3. Lỗi `externally-managed-environment` khi chạy pip trên macOS:
   - Do macOS bảo vệ Python hệ thống. Bắt buộc tạo và kích hoạt môi trường ảo
     `python3 -m venv .venv` và `source .venv/bin/activate` như hướng dẫn ở Phần 3.

4. Lỗi SSL Certificate trên macOS khi cài thư viện hoặc tải gói:
   - Mở thư mục Applications -> Python 3.xx -> nhấn đúp tệp "Install Certificates.command".

5. Lỗi cổng 8501 đang bận (`Port 8501 is already in use`):
   - Chạy sang cổng khác bằng lệnh:
       python -m streamlit run app.py --server.port 8502     (Windows, trong .venv)
       streamlit run app.py --server.port 8502              (macOS)
   - Sau đó mở trình duyệt tại http://localhost:8502.

6. Chạy lại bộ 20 ca kiểm thử tự động & huấn luyện lại mô hình (nếu cần):
   - Windows: .venv\Scripts\python.exe -m unittest tests/test_system.py -v
   - macOS  : python3 -m unittest tests/test_system.py -v
   - Huấn luyện lại mô hình: py train_model.py (Windows) hoặc python3 train_model.py (macOS)

--------------------------------------------------------------------------------
PHẦN 6: TRIỂN KHAI LINK WEB ONLINE MIỄN PHÍ (STREAMLIT COMMUNITY CLOUD)
--------------------------------------------------------------------------------
Để có đường link HTTPS gửi giảng viên / thành viên nhóm mở từ xa:
1. Tạo 01 kho lưu trữ (Repository) công khai trên GitHub (ví dụ: fpt-voc-ai-nhom03).
2. Tải toàn bộ các tệp bên trong thư mục fpt_voc_ai/ lên kho lưu trữ đó.
3. Truy cập https://share.streamlit.io -> Đăng nhập bằng tài khoản GitHub.
4. Nhấn "Create app" -> Chọn Repository vừa tạo -> Main file path nhập: app.py
5. Nhấn "Deploy!" -> Chờ 1-2 phút sẽ có đường link dạng https://...streamlit.app.

--------------------------------------------------------------------------------
CẤU TRÚC ĐỦ 13 TỆP TRONG GÓI BÀN GIAO (KHỚP BẢNG A.1 - PHỤ LỤC A BÁO CÁO WORD)
--------------------------------------------------------------------------------
fpt_voc_ai/
├── app.py                        : Giao diện web Executive SaaS Streamlit (4 thẻ, KPI nổi, biểu đồ 220 DPI)
├── demo_offline_dashboard.html   : Bản dự phòng chạy Offline 100% trên trình duyệt
├── sentiment_engine.py           : Lõi NLP 6 bước (338 quy tắc không dấu/slang/teencode, nén chữ, PII, SLA)
├── generate_data.py              : Bộ sinh dữ liệu 1.500 phản hồi chuẩn hóa (seed=42)
├── train_model.py                : Chương trình huấn luyện và đánh giá 2 mô hình ML
├── requirements.txt              : Danh sách thư viện Python cho Local & Cloud
├── run_app.bat                   : Tệp khởi chạy 1-click trên Windows (tự nhận py/python)
├── HUONG_DAN_SU_DUNG.txt         : Tài liệu hướng dẫn cài đặt, chạy & sửa lỗi (tệp này)
├── README.md                     : Bản hướng dẫn Markdown đồng bộ cho GitHub / Cloud
├── .streamlit/config.toml        : Cấu hình nhận diện màu sắc FPT Shop
├── data/fptshop_feedback_1500.csv: Tập dữ liệu 1.500 phản hồi khách hàng (UTF-8-SIG)
├── models/voc_models.joblib      : Gói 2 mô hình Học máy đã huấn luyện sẵn (96% / 95%)
└── tests/test_system.py          : Bộ kiểm thử tự động 20 ca (100% PASS)
