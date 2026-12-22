# -*- coding: utf-8 -*-
"""
Lõi xử lý ngôn ngữ tự nhiên (Vietnamese NLP) và Học máy (scikit-learn)
cho hệ thống FPT-VoC AI:
  - Ẩn danh hóa PII (SĐT, Email, CCCD/IMEI)
  - Rút gọn ký tự kéo dài tự động (VD: "tệeeeee" -> "tệ", "đắttttt" -> "đắt")
  - Bộ chuẩn hóa 210+ quy tắc: Cụm từ không dấu / tiếng lóng / sai ngữ pháp (PHRASE_MAP)
    + Từ điển Teencode / viết tắt bán lẻ (TEENCODE_MAP) thiết kế chống xung đột từ đồng âm
  - Ghép cụm phủ định (NEGATION_WORDS)
  - Huấn luyện tăng cường dữ liệu không dấu (Unaccented Train Augmentation) chống Data Leakage
  - Hybrid TF-IDF (Word 1-2 gram + Char 3-5 gram) + Logistic Regression
"""
import os
import re
import unicodedata
from typing import Dict, Any, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)

# ==============================================================================
# 1. CỤM TỪ KHÔNG DẤU / TIẾNG LÓNG / SAI NGỮ PHÁP (Ưu tiên khớp trước từ đơn
#    để giải quyết triệt để lỗi xung đột từ đồng âm: dat/cho/do/chat/hong/hoi)
# ==============================================================================
PHRASE_MAP: List[Tuple[str, str]] = [
    # Ngữ cảnh "đặt" vs "đắt" (giải xung đột từ "dat")
    ("cai dat", "cài đặt"),
    ("dat truoc", "đặt trước"),
    ("dat online", "đặt online"),
    ("dat hang", "đặt hàng"),
    ("dat mua", "đặt mua"),
    ("dat may", "đặt máy"),
    ("dat giao", "đặt giao"),
    ("dat coc", "đặt cọc"),
    ("gia qua dat", "giá quá đắt giá cao"),
    ("ban gia qua dat", "bán giá quá đắt giá cao"),
    ("gia dat", "giá đắt giá cao"),
    ("qua dat", "quá đắt giá cao"),
    ("dat qua", "đắt quá giá cao"),
    ("dat loi", "đắt quá giá cao"),
    ("đắt lòi", "đắt quá giá cao"),
    ("dat cat co", "quá đắt giá cao"),
    ("đắt cắt cổ", "quá đắt giá cao"),
    ("gia chat", "giá cao đắt"),
    ("qua chat", "giá quá cao đắt"),
    ("ngao gia", "giá cao quá đắt"),
    ("ngáo giá", "giá cao quá đắt"),
    ("chem gia", "chém giá quá đắt"),
    ("chém giá", "chém giá quá đắt"),
    ("chem dep", "giá quá đắt chém giá"),
    ("chém đẹp", "giá quá đắt chém giá"),
    ("gia cao", "giá cao đắt"),
    ("gia re", "giá rẻ hời"),
    ("qua re", "quá rẻ hời"),
    ("gia hoi", "giá hời rẻ"),
    ("qua hoi", "quá hời rẻ"),
    ("ngon bo re", "tốt giá rẻ hời"),
    ("ngon bổ rẻ", "tốt giá rẻ hời"),

    # Ngữ cảnh "hỏng" vs "không" (giải xung đột từ "hong")
    ("may hong", "máy hỏng lỗi"),
    ("bi hong", "bị hỏng lỗi"),
    ("sp hong", "sản phẩm hỏng lỗi"),
    ("pin hong", "pin hỏng lỗi"),
    ("man hinh hong", "màn hình hỏng lỗi"),
    ("hong thay", "không thấy"),
    ("hong co", "không có"),
    ("hong tot", "không tốt"),
    ("hong dc", "không được"),
    ("hong duoc", "không được"),
    ("hong on", "không ổn"),
    ("hong them", "không thèm"),

    # Ngữ cảnh "chờ" vs "cho" & "dở" vs "do" (giải xung đột "cho", "do")
    ("cho doi", "chờ đợi"),
    ("cho lau", "chờ lâu"),
    ("cho may", "chờ máy"),
    ("cho dai co", "chờ đợi quá lâu"),
    ("chờ dài cổ", "chờ đợi quá lâu"),
    ("doi dai co", "đợi quá lâu"),
    ("đợi dài cổ", "đợi quá lâu"),
    ("cho 20 phut", "chờ 20 phút"),
    ("cho 30 phut", "chờ 30 phút"),
    ("do ec", "quá tệ dở"),
    ("dở ẹc", "quá tệ dở"),
    ("do te", "quá tệ dở"),
    ("qua do", "quá tệ dở"),
    ("rat do", "rất tệ dở"),

    # Ngữ cảnh "thái độ nhân viên" / đón tiếp / tiếng lóng chê NV
    ("ban hang", "bán hàng"),
    ("chao khach", "chào khách"),
    ("tiep khach", "tiếp khách"),
    ("bo khach", "bơ khách không tiếp thái độ kém"),
    ("bơ khách", "bơ khách không tiếp thái độ kém"),
    ("bo mac khach", "bỏ mặc khách không tiếp thái độ kém"),
    ("bỏ mặc khách", "bỏ mặc khách không tiếp thái độ kém"),
    ("lo khach", "lơ khách không tiếp thái độ kém"),
    ("lơ khách", "lơ khách không tiếp thái độ kém"),
    ("khong thay", "không thấy"),
    ("ko thay", "không thấy"),
    ("ko ai ra tiep", "không thấy nhân viên ra tiếp khách"),
    ("khong ai ra tiep", "không thấy nhân viên ra tiếp khách"),
    ("ko them tiep", "không thèm tiếp"),
    ("khong them tiep", "không thèm tiếp"),
    ("ko them chao", "không thèm chào khách"),
    ("khong them chao", "không thèm chào khách"),
    ("thai do loi lom", "thái độ nhân viên quá tệ thiếu tôn trọng"),
    ("thái độ lồi lõm", "thái độ nhân viên quá tệ thiếu tôn trọng"),
    ("thai do lom", "thái độ nhân viên quá tệ"),
    ("mat lanh", "mặt lạnh thái độ kém"),
    ("mat sung", "thái độ khó chịu kém"),
    ("mặt sưng", "thái độ khó chịu kém"),
    ("mat nang may nhe", "thái độ khó chịu thiếu tôn trọng"),
    ("mặt nặng mày nhẹ", "thái độ khó chịu thiếu tôn trọng"),
    ("quat khach", "quát khách thiếu tôn trọng"),
    ("quát khách", "quát khách thiếu tôn trọng"),
    ("chui khach", "chửi khách thiếu tôn trọng"),
    ("chửi khách", "chửi khách thiếu tôn trọng"),
    ("khinh khach", "khinh thường khách hàng"),
    ("khinh khách", "khinh thường khách hàng"),
    ("khong ton trong", "thiếu tôn trọng"),
    ("thieu ton trong", "thiếu tôn trọng"),
    ("hoi hot", "hời hợt"),
    ("coc loc", "cộc lốc"),
    ("kho chiu", "khó chịu"),
    ("thai do", "thái độ"),
    ("nhan vien", "nhân viên"),
    ("phuc vu", "phục vụ"),
    ("tu van", "tư vấn"),
    ("khong nhiet tinh", "không nhiệt tình"),
    ("nhiet tinh", "nhiệt tình"),
    ("than thien", "thân thiện"),
    ("chu dao", "chu đáo"),
    ("le phep", "lễ phép"),
    ("co tam", "có tâm"),

    # Ngữ cảnh "sản phẩm & bảo hành" + lỗi kỹ thuật tiếng lóng
    ("chat luong", "chất lượng"),
    ("san pham", "sản phẩm"),
    ("bao hanh", "bảo hành"),
    ("ngam may", "ngâm bảo hành quá lâu"),
    ("ngâm máy", "ngâm bảo hành quá lâu"),
    ("ngam bh", "ngâm bảo hành quá lâu"),
    ("ngâm bh", "ngâm bảo hành quá lâu"),
    ("tu choi", "từ chối"),
    ("sap nguon", "sập nguồn"),
    ("soc man", "sọc màn hình lỗi"),
    ("sọc màn", "sọc màn hình lỗi"),
    ("liet cam ung", "liệt cảm ứng lỗi"),
    ("liệt cảm ứng", "liệt cảm ứng lỗi"),
    ("chai pin", "pin tụt nhanh lỗi"),
    ("pin chai", "pin tụt nhanh lỗi"),
    ("pin tut nhanh", "pin tụt nhanh lỗi"),
    ("hang lom", "hàng kém chất lượng lỗi"),
    ("hàng lởm", "hàng kém chất lượng lỗi"),
    ("hang deu", "hàng kém chất lượng lỗi"),
    ("hàng đểu", "hàng kém chất lượng lỗi"),
    ("hang dung", "hàng kém chất lượng lỗi"),
    ("hàng dựng", "hàng kém chất lượng lỗi"),
    ("may lom", "máy kém chất lượng lỗi"),
    ("máy lởm", "máy kém chất lượng lỗi"),
    ("may cui", "máy kém chất lượng lỗi"),
    ("máy cùi", "máy kém chất lượng lỗi"),
    ("cui bap", "kém chất lượng tệ"),
    ("cùi bắp", "kém chất lượng tệ"),
    ("nguyen seal", "nguyên seal chính hãng"),
    ("chinh hang", "chính hãng"),

    # Ngữ cảnh "giao hàng & chờ đợi"
    ("giao hang", "giao hàng"),
    ("giao cham", "giao hàng quá chậm"),
    ("giao tre", "giao hàng trễ hẹn"),
    ("tre hen", "trễ hẹn chậm"),
    ("ship lau", "giao hàng quá lâu chậm"),
    ("ship cham", "giao hàng quá chậm"),
    ("delay giao", "giao hàng trễ hẹn chậm"),
    ("giao nhanh", "giao hàng nhanh chóng"),
    ("sieu toc", "siêu tốc nhanh chóng"),
    ("qua cham", "quá chậm"),
    ("qua lau", "quá lâu"),
    ("rat cham", "rất chậm"),
    ("rat nhanh", "rất nhanh"),
    ("hoi lau", "hơi lâu"),
    ("hoi cham", "hơi chậm"),
    ("hoi cao", "hơi cao"),

    # Ngữ cảnh "giá cả & khuyến mãi / lừa đảo / phí ẩn"
    ("khuyen mai", "khuyến mãi"),
    ("tra gop", "trả góp"),
    ("phi an", "phí ẩn cao"),
    ("phí ẩn", "phí ẩn cao"),
    ("lua ga", "lừa dối khách hàng giá ảo"),
    ("lùa gà", "lừa dối khách hàng giá ảo"),
    ("lua dao", "lừa dối khách hàng"),
    ("lừa đảo", "lừa dối khách hàng"),
    ("treo dau de", "lừa dối khách hàng quảng cáo ảo"),
    ("treo đầu dê", "lừa dối khách hàng quảng cáo ảo"),
    ("khong dang tien", "không đáng tiền thất vọng"),
    ("mat tien oan", "mất tiền oan thất vọng"),
    ("mất tiền oan", "mất tiền oan thất vọng"),
    ("phi tien", "phí tiền thất vọng"),

    # Ngữ cảnh "quy trình & không gian cửa hàng"
    ("cua hang", "cửa hàng"),
    ("khong gian", "không gian"),
    ("chat choi", "chật chội không gian"),
    ("hoa don", "hóa đơn"),
    ("hoan tien", "hoàn tiền"),
    ("thu tuc", "thủ tục"),
    ("ruom ra", "rườm rà thủ tục"),
    ("lon xon", "lộn xộn không gian"),
    ("sach se", "sạch sẽ không gian"),
    ("rong rai", "rộng rãi không gian"),

    # Cụm cảm xúc tổng quát / phủ định / tiếng lóng khen-chê
    ("khong hai long", "không hài lòng"),
    ("khong tot", "không tốt"),
    ("khong on", "không ổn"),
    ("hai long", "hài lòng"),
    ("that vong", "thất vọng"),
    ("buc xuc", "bức xúc"),
    ("buc minh", "bực mình"),
    ("qua te", "quá tệ"),
    ("rat te", "rất tệ"),
    ("te hai", "quá tệ thất vọng"),
    ("tệ hại", "quá tệ thất vọng"),
    ("chan ngat", "quá chán thất vọng"),
    ("chán ngắt", "quá chán thất vọng"),
    ("ko bao gio quay lai", "không bao giờ quay lại"),
    ("khong bao gio quay lai", "không bao giờ quay lại"),
    ("khong quay lai", "không bao giờ quay lại"),
    ("ko quay lai", "không bao giờ quay lại"),
    ("tay chay", "tẩy chay"),
    ("binh thuong", "bình thường"),
    ("bthg thoi", "bình thường"),
    ("tam on", "tạm ổn"),
    ("tam duoc", "tạm được"),
    ("cung tam", "tạm ổn bình thường"),
    ("tam chap nhan", "tạm chấp nhận bình thường"),
    ("rat tot", "rất tốt"),
    ("tuyet voi", "tuyệt vời"),
    ("xin so", "tuyệt vời xịn"),
    ("xịn sò", "tuyệt vời xịn"),
    ("ung cai bung", "rất hài lòng tuyệt vời"),
    ("ưng cái bụng", "rất hài lòng tuyệt vời"),
    ("dinh chop", "tuyệt vời xuất sắc"),
    ("đỉnh chóp", "tuyệt vời xuất sắc"),
    ("muot ma", "mượt mà"),
    ("10 diem", "tuyệt vời 5 sao"),
    ("10 điểm", "tuyệt vời 5 sao"),
]

# ==============================================================================
# 2. TỪ ĐIỂN TEENCODE / VIẾT TẮT / TIẾNG LÓNG ĐƠN LẺ (Chống xung đột đồng âm)
# ==============================================================================
TEENCODE_MAP: Dict[str, str] = {
    # Phủ định & viết tắt thông dụng
    "ko": "không",
    "k": "không",
    "k0": "không",
    "khg": "không",
    "khong": "không",
    "hok": "không",
    "hem": "không",
    "hông": "không",
    "khum": "không",
    "kg": "không",
    "chua": "chưa",
    "chẳng": "không",
    "chả": "không",
    "cha": "không",
    "đéo": "không tệ",
    "deo": "không tệ",
    "dc": "được",
    "đc": "được",
    "duoc": "được",
    "dk": "được",
    "đk": "được",
    "đx": "được",
    "ddc": "được",

    # Viết tắt nghiệp vụ bán lẻ & giao tiếp mạng xã hội
    "nv": "nhân viên",
    "nvien": "nhân viên",
    "nvbh": "nhân viên bán hàng",
    "ktv": "kỹ thuật viên",
    "sp": "sản phẩm",
    "bh": "bảo hành",
    "bhanh": "bảo hành",
    "dt": "điện thoại",
    "đt": "điện thoại",
    "dthoai": "điện thoại",
    "kh": "khách hàng",
    "khach": "khách hàng",
    "cskh": "chăm sóc khách hàng",
    "km": "khuyến mãi",
    "kmai": "khuyến mãi",
    "sd": "sử dụng",
    "sdung": "sử dụng",
    "ship": "giao hàng",
    "shipper": "nhân viên giao hàng",
    "shiper": "nhân viên giao hàng",
    "ib": "nhắn tin",
    "inbox": "nhắn tin",
    "rep": "trả lời",
    "tloi": "trả lời",
    "tl": "trả lời",
    "tnhan": "tin nhắn",
    "bt": "bình thường",
    "bth": "bình thường",
    "bthg": "bình thường",
    "bthuong": "bình thường",
    "nc": "nói chuyện",
    "nch": "nói chuyện",
    "vs": "với",
    "nhg": "nhưng",
    "nhung": "nhưng",
    "mn": "mọi người",
    "mng": "mọi người",
    "r": "rồi",
    "rui": "rồi",
    "roi": "rồi",
    "j": "gì",
    "z": "vậy",
    "ak": "ạ",
    "ạk": "ạ",
    "tks": "cảm ơn",
    "thanks": "cảm ơn",
    "thank": "cảm ơn",
    "camon": "cảm ơn",
    "ad": "quản trị",

    # Từ cảm xúc / tính từ không dấu & tiếng lóng chê (không xung đột đồng âm)
    "đắt": "giá cao đắt",
    "dat": "đắt giá cao",
    "chát": "giá cao đắt",
    "gia": "giá",
    "qua": "quá",
    "te": "tệ",
    "kem": "kém",
    "chan": "chán",
    "chán": "chán thất vọng",
    "lởm": "kém tệ lỗi",
    "lom": "kém tệ lỗi",
    "cùi": "kém tệ lỗi",
    "cui": "kém tệ lỗi",
    "rác": "quá tệ kém",
    "rac": "quá tệ kém",
    "phế": "quá tệ hỏng",
    "phe": "quá tệ hỏng",
    "đểu": "kém tệ lỗi",
    "deu": "kém tệ lỗi",
    "loi": "lỗi",
    "cham": "chậm",
    "tre": "trễ",
    "lau": "lâu",
    "doi": "đợi",
    "phi": "phí",
    "lua": "lừa",
    "chao": "chào",
    "nong": "nóng",
    "quat": "quát",
    "delay": "trễ hẹn chậm",
    "bad": "tệ",
    "rude": "thiếu tôn trọng",
    "slow": "chậm",
    "terrible": "quá tệ",
    "broken": "lỗi hỏng",
    "awful": "quá tệ",

    # Từ cảm xúc / tiếng lóng khen
    "ok": "tốt",
    "oke": "tốt",
    "okie": "tốt",
    "okela": "tốt hài lòng",
    "oki": "tốt",
    "good": "tốt",
    "gud": "tốt",
    "great": "tuyệt vời",
    "re": "rẻ",
    "tot": "tốt",
    "dep": "đẹp",
    "muot": "mượt",
    "xịn": "tốt tuyệt vời",
    "xin": "tốt tuyệt vời",
    "ngon": "tốt mượt",
    "ưng": "hài lòng tốt",
    "ung": "hài lòng tốt",
    "10đ": "tuyệt vời 5 sao",
    "10d": "tuyệt vời 5 sao",
    "may": "máy",
    "rat": "rất",
}

NEGATION_WORDS = {"không", "chưa", "chẳng", "chả", "đừng", "thiếu", "kém"}

# Các tín hiệu cảm xúc mạnh cho câu rất ngắn / câu không dấu / tiếng lóng (chỉ kích hoạt khi ML phân vân)
STRONG_NEG_SIGNALS = [
    "quá đắt", "giá cao", "chém giá", "quá tệ", "rất tệ", "thất vọng", "bức xúc", "bực mình",
    "cộc lốc", "khó chịu", "hời hợt", "thiếu tôn trọng", "khinh thường", "quát khách", "chửi khách",
    "bơ khách", "bỏ mặc khách", "lơ khách", "không thấy nhân viên", "không thèm tiếp", "lơ luôn",
    "chào khách", "quá chậm", "quá lâu", "trễ hẹn", "sập nguồn", "từ chối đổi", "ngâm bảo hành",
    "lừa dối", "ép giá", "phí ẩn", "chật chội", "rườm rà", "lộn xộn", "1 sao", "tẩy chay",
    "kém chất lượng", "không đáng tiền", "mất tiền oan", "phí tiền",
    "không nhiệt tình", "không tốt", "không hài lòng", "không ổn", "không bao giờ quay lại"
]

STRONG_POS_SIGNALS = [
    "rất nhiệt tình", "rất thân thiện", "chu đáo", "tuyệt vời", "rất hài lòng",
    "5 sao", "nguyên seal", "quá hời", "giá rẻ", "nhanh chóng",
    "siêu tốc", "rất đẹp", "mượt mà", "lễ phép", "có tâm", "uy tín"
]

URGENT_KEYWORDS = [
    "lừa", "tẩy chay", "khiếu nại", "quá tệ", "từ chối", "sập nguồn",
    "không bao giờ quay lại", "bực mình", "bức xúc", "lỗi", "trừ tiền",
    "không tôn trọng", "thiếu tôn trọng", "1 sao", "cáu gắt", "quá đắt",
    "quát khách", "chửi khách", "ngâm bảo hành", "chém giá"
]

RESPONSE_TEMPLATES = {
    ("Tiêu cực", "Thái độ nhân viên"): (
        "FPT Shop chân thành xin lỗi Quý khách về trải nghiệm chưa tốt liên quan đến thái độ phục vụ và đón tiếp của nhân viên. "
        "Chúng tôi đã chuyển ngay phản ánh tới Quản lý cửa hàng để rà soát, chấn chỉnh nghiệp vụ và sẽ liên hệ trực tiếp "
        "trong vòng 2 giờ làm việc để ghi nhận và khắc phục thỏa đáng."
    ),
    ("Tiêu cực", "Chất lượng sản phẩm & Bảo hành"): (
        "FPT Shop rất tiếc về sự cố kỹ thuật / thời gian bảo hành thiết bị của Quý khách. "
        "Bộ phận Kỹ thuật & Bảo hành đã ưu tiên tiếp nhận hồ sơ kiểm tra tình trạng máy theo đúng chính sách 1 đổi 1 "
        "và cam kết cập nhật tiến độ xử lý chi tiết qua điện thoại trong hôm nay."
    ),
    ("Tiêu cực", "Thời gian chờ & Giao hàng"): (
        "FPT Shop thành thật xin lỗi Quý khách vì sự chậm trễ trong khâu giao nhận / chờ đợi tại cửa hàng. "
        "Chúng tôi đã kiểm tra mã vận đơn với bộ phận Điều phối để ưu tiên xử lý ngay lập tức và xin gửi tặng "
        "Quý khách mã ưu đãi thay lời xin lỗi cho sự bất tiện này."
    ),
    ("Tiêu cực", "Giá cả & Khuyến mãi"): (
        "FPT Shop xin cảm ơn góp ý thẳng thắn của Quý khách về chính sách giá và chương trình khuyến mãi. "
        "Chuyên viên CSKH sẽ liên hệ lại ngay để kiểm tra chi tiết điều kiện áp dụng ưu đãi, minh bạch toàn bộ chi phí "
        "và đảm bảo quyền lợi tốt nhất cho Quý khách."
    ),
    ("Tiêu cực", "Quy trình & Không gian cửa hàng"): (
        "FPT Shop chân thành xin lỗi Quý khách vì sự bất tiện về quy trình thủ tục / không gian trải nghiệm tại cửa hàng. "
        "Ý kiến của Quý khách đã được chuyển tới Ban Quản lý vận hành để tối ưu quy trình hóa đơn/hoàn tiền và nâng cấp cơ sở vật chất."
    ),
    ("Trung lập", "default"): (
        "FPT Shop cảm ơn Quý khách đã dành thời gian chia sẻ đánh giá khách quan. "
        "Mọi góp ý của Quý khách là cơ sở quan trọng giúp đội ngũ hoàn thiện chất lượng sản phẩm và dịch vụ tốt hơn mỗi ngày."
    ),
    ("Tích cực", "default"): (
        "FPT Shop trân trọng cảm ơn Quý khách đã tin tưởng lựa chọn sản phẩm và dành lời khen tích cực cho đội ngũ! "
        "Chúc Quý khách có những trải nghiệm tuyệt vời cùng thiết bị mới và rất mong tiếp tục được phục vụ Quý khách."
    )
}

# Các từ tiếng Anh / thương hiệu có ký tự đôi hợp lệ cần giữ nguyên khi nén ký tự kéo dài
PROTECTED_DOUBLE_WORDS = {
    "oppo", "apple", "macbook", "shopee", "google", "good", "poor", "warranty",
    "shipping", "shipper", "app", "call", "bill", "free", "feel", "need",
    "speed", "screen", "staff", "too", "book", "cool", "full", "all", "okela"
}


def strip_vietnamese_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt để tăng khả năng khớp với bình luận không dấu."""
    if not isinstance(text, str):
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def normalize_elongated_chars(text: str) -> str:
    """
    Rút gọn tự động các ký tự kéo dài bất thường (VD: 'quáaaaa' -> 'quá',
    'tệeeeee' -> 'tệ', 'chậmmmmm' -> 'chậm', 'đắtttt' -> 'đắt')
    mà vẫn bảo toàn tên thương hiệu/từ tiếng Anh có chữ đôi hợp lệ (oppo, macbook, shopee).
    """
    if not text:
        return ""
    tokens = text.split()
    out = []
    for tok in tokens:
        if tok in PROTECTED_DOUBLE_WORDS or tok.isdigit():
            out.append(tok)
            continue
        # Bước A: Nén chuỗi từ 3 ký tự giống nhau trở lên về 1 ký tự (tệeee -> tệe -> xử lý tiếp; đắttt -> đắt)
        t = re.sub(r"([a-zà-ỹ])\1{2,}", r"\1", tok)
        # Bước B: Trong tiếng Việt không có phụ âm đôi hay nguyên âm giống hệt liền kề cuối từ
        if t not in PROTECTED_DOUBLE_WORDS:
            t = re.sub(r"([a-zà-ỹ])\1+", r"\1", t)
            # Xử lý trường hợp kéo dài bằng chữ không dấu sau chữ có dấu (VD: "tệe" -> "tệ", "quáa" -> "quá")
            t = re.sub(r"([áàảãạăắằẳẵặâấầẩẫậ])a+$", r"\1", t)
            t = re.sub(r"([éèẻẽẹêếềểễệ])e+$", r"\1", t)
            t = re.sub(r"([íìỉĩị])i+$", r"\1", t)
            t = re.sub(r"([óòỏõọôốồổỗộơớờởỡợ])o+$", r"\1", t)
            t = re.sub(r"([úùủũụưứừửữự])u+$", r"\1", t)
        out.append(t)
    return " ".join(out)


def anonymize_pii(text: str) -> str:
    """Ẩn danh hóa thông tin nhạy cảm (SĐT, Email, CCCD/IMEI) trước khi xử lý/lưu trữ."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"(?<!\d)(0\d{9,10}|\+84\d{9,10})(?!\d)", "[SĐT_ẨN_DANH]", text)
    text = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[EMAIL_ẨN_DANH]", text)
    text = re.sub(r"(?<!\d)\d{12,15}(?!\d)", "[MÃ_ĐỊNH_DANH_ẨN]", text)
    return text


def preprocess_vietnamese(text: str) -> str:
    """
    Tiền xử lý văn bản tiếng Việt 6 bước liên hoàn:
      1) Ẩn danh PII
      2) Chữ thường & loại bỏ URL/ký tự rác
      3) Rút gọn ký tự kéo dài bất thường (normalize_elongated_chars)
      4) Chuẩn hóa cụm từ không dấu / tiếng lóng / sai ngữ pháp (PHRASE_MAP)
      5) Chuẩn hóa từ đơn teencode / viết tắt (TEENCODE_MAP)
      6) Ghép cụm từ phủ định (NEGATION_WORDS)
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    cleaned = anonymize_pii(text).lower()
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(
        r"[^\w\sáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ]",
        " ",
        cleaned
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""

    # Bước 3: Nén ký tự kéo dài bất thường ("quáaaaa tệeeeee" -> "quá tệ")
    cleaned = normalize_elongated_chars(cleaned)

    # Bước 4: Chuẩn hóa cụm từ không dấu / tiếng lóng / sai ngữ pháp (ưu tiên khớp dài trước)
    for src, dst in PHRASE_MAP:
        cleaned = re.sub(r"(^|\s)" + re.escape(src) + r"(?=\s|$)", r"\1" + dst, cleaned)

    # Bước 5: Chuẩn hóa từng từ đơn (teencode / viết tắt / tiếng lóng)
    tokens = cleaned.split()
    normalized = []
    for tok in tokens:
        mapped = TEENCODE_MAP.get(tok, tok)
        normalized.extend(mapped.split())

    # Bước 6: Ghép cụm phủ định (VD: "không tốt" -> "không_tốt không")
    final_tokens = []
    i = 0
    while i < len(normalized):
        if normalized[i] in NEGATION_WORDS and i + 1 < len(normalized):
            final_tokens.append(f"{normalized[i]}_{normalized[i+1]}")
            final_tokens.append(normalized[i])
            i += 2
        else:
            final_tokens.append(normalized[i])
            i += 1

    return " ".join(final_tokens)


def build_nlp_pipeline(C: float = 1.5) -> Pipeline:
    """Pipeline TF-IDF lai ghép Word N-gram (1,2) + Char N-gram (3,5) + Logistic Regression."""
    features = FeatureUnion([
        ("word_tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
            min_df=2
        )),
        ("char_tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=10000,
            sublinear_tf=True,
            min_df=3
        ))
    ])
    clf = LogisticRegression(
        C=C,
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
    return Pipeline([
        ("features", features),
        ("clf", clf)
    ])


def train_voc_models(df: pd.DataFrame, model_path: str = None) -> Dict[str, Any]:
    """
    Huấn luyện song song 2 mô hình Cảm xúc & Chủ đề.
    Tăng cường dữ liệu không dấu (Unaccented Augmentation) CHỈ trên tập Train để mô hình hiểu
    cả bình luận có dấu và không dấu mà tuyệt đối không gây rò rỉ dữ liệu (Data Leakage) sang tập Test.
    """
    required_cols = {"feedback_text", "sentiment", "topic"}
    missing = required_cols - set(df.columns)
    if missing:
        raise KeyError(f"Thiếu cột bắt buộc trong dữ liệu: {missing}")
    if len(df) < 30:
        raise ValueError("Số lượng mẫu quá ít (cần tối thiểu 30 mẫu để chia tập train/test phân tầng).")

    df_work = df.dropna(subset=["feedback_text", "sentiment", "topic"]).copy()
    df_work["clean_text"] = df_work["feedback_text"].apply(preprocess_vietnamese)

    strat_key = df_work["sentiment"] + "_" + df_work["topic"]
    try:
        train_idx, test_idx = train_test_split(
            df_work.index, test_size=0.20, random_state=42, stratify=strat_key
        )
    except ValueError:
        train_idx, test_idx = train_test_split(
            df_work.index, test_size=0.20, random_state=42, stratify=df_work["sentiment"]
        )

    # Tăng cường phiên bản không dấu CHỈ trên tập huấn luyện (X_train)
    X_train_acc = df_work.loc[train_idx, "clean_text"]
    X_train_noacc = df_work.loc[train_idx, "feedback_text"].apply(
        lambda s: preprocess_vietnamese(strip_vietnamese_accents(s))
    )
    X_train_aug = pd.concat([X_train_acc, X_train_noacc], ignore_index=True)

    X_test = df_work.loc[test_idx, "clean_text"]
    X_test_noacc = df_work.loc[test_idx, "feedback_text"].apply(
        lambda s: preprocess_vietnamese(strip_vietnamese_accents(s))
    )

    # 1. Mô hình phân loại cảm xúc
    y_sent_train = pd.concat([df_work.loc[train_idx, "sentiment"], df_work.loc[train_idx, "sentiment"]], ignore_index=True)
    y_sent_test = df_work.loc[test_idx, "sentiment"]
    sent_model = build_nlp_pipeline(C=1.5)
    sent_model.fit(X_train_aug, y_sent_train)
    sent_pred = sent_model.predict(X_test)
    sent_pred_noacc = sent_model.predict(X_test_noacc)

    sent_labels = ["Tích cực", "Trung lập", "Tiêu cực"]
    sent_metrics = {
        "accuracy": round(float(accuracy_score(y_sent_test, sent_pred)), 4),
        "accuracy_noacc": round(float(accuracy_score(y_sent_test, sent_pred_noacc)), 4),
        "macro_f1": round(float(f1_score(y_sent_test, sent_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_sent_test, sent_pred, average="weighted")), 4),
        "precision_macro": round(float(precision_score(y_sent_test, sent_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_sent_test, sent_pred, average="macro", zero_division=0)), 4),
        "labels": sent_labels,
        "confusion_matrix": confusion_matrix(y_sent_test, sent_pred, labels=sent_labels).tolist(),
        "report": classification_report(y_sent_test, sent_pred, labels=sent_labels, output_dict=True, zero_division=0)
    }

    # 2. Mô hình phân loại chủ đề
    y_topic_train = pd.concat([df_work.loc[train_idx, "topic"], df_work.loc[train_idx, "topic"]], ignore_index=True)
    y_topic_test = df_work.loc[test_idx, "topic"]
    topic_model = build_nlp_pipeline(C=3.0)
    topic_model.fit(X_train_aug, y_topic_train)
    topic_pred = topic_model.predict(X_test)
    topic_pred_noacc = topic_model.predict(X_test_noacc)

    topic_labels = [
        "Thái độ nhân viên",
        "Chất lượng sản phẩm & Bảo hành",
        "Thời gian chờ & Giao hàng",
        "Giá cả & Khuyến mãi",
        "Quy trình & Không gian cửa hàng"
    ]
    topic_metrics = {
        "accuracy": round(float(accuracy_score(y_topic_test, topic_pred)), 4),
        "accuracy_noacc": round(float(accuracy_score(y_topic_test, topic_pred_noacc)), 4),
        "macro_f1": round(float(f1_score(y_topic_test, topic_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_topic_test, topic_pred, average="weighted")), 4),
        "precision_macro": round(float(precision_score(y_topic_test, topic_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_topic_test, topic_pred, average="macro", zero_division=0)), 4),
        "labels": topic_labels,
        "confusion_matrix": confusion_matrix(y_topic_test, topic_pred, labels=topic_labels).tolist(),
        "report": classification_report(y_topic_test, topic_pred, labels=topic_labels, output_dict=True, zero_division=0)
    }

    bundle = {
        "sentiment_model": sent_model,
        "topic_model": topic_model,
        "sentiment_metrics": sent_metrics,
        "topic_metrics": topic_metrics,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_phrase_rules": len(PHRASE_MAP),
        "n_teencode_rules": len(TEENCODE_MAP)
    }

    if model_path:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(bundle, model_path)

    return bundle


def compute_urgency(sentiment: str, confidence: float, raw_text: str) -> Tuple[str, str]:
    """Xác định mức độ ưu tiên xử lý (Khẩn cấp / Cao / Trung bình / Thấp)."""
    lower = raw_text.lower()
    has_urgent_kw = any(kw in lower for kw in URGENT_KEYWORDS)
    if sentiment == "Tiêu cực" and (confidence >= 0.70 or has_urgent_kw):
        return "Khẩn cấp (Xử lý < 2h)", "#D32F2F"
    elif sentiment == "Tiêu cực":
        return "Cao (Xử lý < 24h)", "#F57C00"
    elif sentiment == "Trung lập":
        return "Trung bình (Theo dõi)", "#1976D2"
    else:
        return "Thấp (Cảm ơn & Lưu trữ)", "#2E7D32"


def suggest_response(sentiment: str, topic: str) -> str:
    """Trả về mẫu kịch bản phản hồi CSKH tự động chuẩn hóa theo bộ quy chuẩn FPT Shop."""
    if sentiment == "Tiêu cực":
        return RESPONSE_TEMPLATES.get(("Tiêu cực", topic), RESPONSE_TEMPLATES[("Trung lập", "default")])
    return RESPONSE_TEMPLATES.get((sentiment, "default"), RESPONSE_TEMPLATES[("Trung lập", "default")])


def analyze_single_feedback(text: str, bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Phân tích một bình luận đơn lẻ (có dấu, không dấu, teencode, tiếng lóng, kéo dài chữ)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Nội dung phản hồi không được để trống.")

    anonymized = anonymize_pii(text.strip())
    clean = preprocess_vietnamese(anonymized)

    sent_model = bundle["sentiment_model"]
    topic_model = bundle["topic_model"]

    sent_probs_arr = sent_model.predict_proba([clean])[0]
    sent_classes = list(sent_model.classes_)
    sent_probs = {cls: float(p) for cls, p in zip(sent_classes, sent_probs_arr)}

    # Hiệu chỉnh nhẹ cho câu rất ngắn / tiếng lóng (<= 16 từ) mang tín hiệu cảm xúc rõ ràng khi ML còn phân vân
    word_count = len(clean.split())
    readable_check = clean.replace("_", " ")
    neg_hits = sum(1 for kw in STRONG_NEG_SIGNALS if kw in readable_check)
    pos_hits = sum(1 for kw in STRONG_POS_SIGNALS if kw in readable_check)

    if word_count <= 16:
        if neg_hits > 0 and pos_hits == 0 and sent_probs.get("Tiêu cực", 0.0) < 0.80:
            sent_probs["Tiêu cực"] = min(0.94, max(sent_probs.get("Tiêu cực", 0.0) + 0.35 * neg_hits, 0.78))
            rem = 1.0 - sent_probs["Tiêu cực"]
            other_sum = sent_probs.get("Trung lập", 0.0) + sent_probs.get("Tích cực", 0.0) + 1e-9
            sent_probs["Trung lập"] = rem * (sent_probs.get("Trung lập", 0.0) / other_sum)
            sent_probs["Tích cực"] = rem * (sent_probs.get("Tích cực", 0.0) / other_sum)
        elif pos_hits > 0 and neg_hits == 0 and sent_probs.get("Tích cực", 0.0) < 0.80:
            sent_probs["Tích cực"] = min(0.94, max(sent_probs.get("Tích cực", 0.0) + 0.35 * pos_hits, 0.78))
            rem = 1.0 - sent_probs["Tích cực"]
            other_sum = sent_probs.get("Trung lập", 0.0) + sent_probs.get("Tiêu cực", 0.0) + 1e-9
            sent_probs["Trung lập"] = rem * (sent_probs.get("Trung lập", 0.0) / other_sum)
            sent_probs["Tiêu cực"] = rem * (sent_probs.get("Tiêu cực", 0.0) / other_sum)

    sent_probs = {k: round(float(v), 4) for k, v in sent_probs.items()}
    best_sent = max(sent_probs, key=sent_probs.get)
    sent_conf = sent_probs[best_sent]

    topic_probs_arr = topic_model.predict_proba([clean])[0]
    topic_classes = list(topic_model.classes_)
    topic_probs = {cls: round(float(p), 4) for cls, p in zip(topic_classes, topic_probs_arr)}
    best_topic = max(topic_probs, key=topic_probs.get)
    topic_conf = topic_probs[best_topic]

    urgency_label, urgency_color = compute_urgency(best_sent, sent_conf, readable_check)
    reply = suggest_response(best_sent, best_topic)

    return {
        "anonymized_text": anonymized,
        "clean_text": clean,
        "sentiment": best_sent,
        "sentiment_confidence": sent_conf,
        "sentiment_probs": sent_probs,
        "topic": best_topic,
        "topic_confidence": topic_conf,
        "topic_probs": topic_probs,
        "urgency": urgency_label,
        "urgency_color": urgency_color,
        "suggested_reply": reply
    }


def analyze_batch_dataframe(df: pd.DataFrame, bundle: Dict[str, Any], text_col: str = "feedback_text") -> pd.DataFrame:
    """Phân tích hàng loạt một DataFrame phản hồi khách hàng và bổ sung các cột kết quả AI."""
    if text_col not in df.columns:
        raise KeyError(f"Không tìm thấy cột văn bản '{text_col}' trong tệp đầu vào.")

    out = df.copy()
    sentiments, sent_confs, topics, topic_confs, urgencies, replies = [], [], [], [], [], []
    for txt in out[text_col].fillna("").astype(str):
        if not txt.strip():
            sentiments.append("Trung lập")
            sent_confs.append(0.0)
            topics.append("Khác")
            topic_confs.append(0.0)
            urgencies.append("Thấp (Thiếu nội dung)")
            replies.append("")
        else:
            res = analyze_single_feedback(txt, bundle)
            sentiments.append(res["sentiment"])
            sent_confs.append(round(res["sentiment_confidence"] * 100, 1))
            topics.append(res["topic"])
            topic_confs.append(round(res["topic_confidence"] * 100, 1))
            urgencies.append(res["urgency"])
            replies.append(res["suggested_reply"])

    out["AI_CamXuc"] = sentiments
    out["DoTinCay_CamXuc(%)"] = sent_confs
    out["AI_ChuDe"] = topics
    out["DoTinCay_ChuDe(%)"] = topic_confs
    out["MucDoUuTien"] = urgencies
    out["GoiY_PhanHoi_CSKH"] = replies
    return out
