# -*- coding: utf-8 -*-
"""
Module sinh tập dữ liệu phản hồi khách hàng giả lập có kiểm soát và độ đa dạng cao
cho hệ thống bán lẻ FPT Shop (1.500 mẫu đã ẩn danh hóa, phản ánh biến thiên thực tế).
"""
import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

CHANNELS = ["Google Maps", "Facebook Fanpage", "Website FPTShop", "Hotline CSKH", "Shopee / Sàn TMĐT"]
CHANNEL_WEIGHTS = [0.28, 0.25, 0.21, 0.14, 0.12]

BRANCHES = [
    "FPT Shop Cầu Giấy (Hà Nội)",
    "FPT Shop Thái Hà (Hà Nội)",
    "FPT Shop Lạch Tray (Hải Phòng)",
    "FPT Shop Khánh Hội (TP.HCM)",
    "FPT Shop Nguyễn Văn Linh (Đà Nẵng)",
    "FPT Shop 30/4 (Cần Thơ)"
]

PRODUCTS = [
    "iPhone 16 Pro Max", "Samsung Galaxy S25 Ultra", "Laptop ASUS Vivobook",
    "MacBook Air M3", "iPad Air M2", "Xiaomi 14T Pro", "Tai nghe AirPods Pro",
    "Nồi chiên không dầu Kangaroo", "Máy lọc không khí Xiaomi", "OPPO Reno13"
]

OPENERS = [
    "", "Hôm qua ghé {branch} mua {prod}, ", "Mình đặt {prod} tại {branch}, ",
    "Vừa trải nghiệm mua {prod} ở FPT Shop, ", "Lần thứ hai mua hàng tại {branch}, ",
    "Đặt online {prod} hôm cuối tuần, ", "Ghé {branch} xem {prod}, ",
    "Trải nghiệm thực tế khi mua {prod}: ", "Đánh giá nhanh sau khi mua {prod}: "
]

# Diverse clause banks per (topic, sentiment)
CLAUSES = {
    ("Thái độ nhân viên", "Tích cực"): [
        "nhân viên tư vấn rất nhiệt tình và thân thiện",
        "bạn sale hỗ trợ cài đặt máy và chuyển dữ liệu cực kỳ chu đáo",
        "thái độ phục vụ chuyên nghiệp, bác bảo vệ dắt xe tận tình",
        "nv tư vấn có tâm, ko chèo kéo mua thêm phụ kiện thừa",
        "bạn kỹ thuật viên dễ thương, giải thích kỹ càng và lễ phép",
        "tổng đài CSKH hỗ trợ nhẹ nhàng, hướng dẫn giải quyết rất nhanh",
        "các bạn ở quầy thu ngân cười nói vui vẻ, tạo cảm giác thoải mái",
        "nhân viên chủ động hỏi han nhu cầu để gợi ý đúng cấu hình"
    ],
    ("Thái độ nhân viên", "Trung lập"): [
        "nhân viên phục vụ ở mức bình thường, hỏi gì đáp nấy",
        "các bạn làm thủ tục đúng quy trình nhưng hơi ít giao tiếp",
        "tư vấn viên cung cấp thông tin cơ bản, cần hỏi kỹ mới nói thêm",
        "thu ngân hơi vội do cửa hàng đông khách, thái độ tạm chấp nhận",
        "nhân viên tiếp đón ổn, ko có điểm gì nổi bật nhưng cũng ko tệ",
        "nv trả lời tin nhắn fanpage hơi rập khuôn nhưng vẫn đủ thông tin"
    ],
    ("Thái độ nhân viên", "Tiêu cực"): [
        "thái độ nhân viên quá tệ, hỏi thông tin mà trả lời cộc lốc khó chịu",
        "nv bán hàng tỏ vẻ khinh thường, thấy khách ăn mặc đơn giản là lơ luôn",
        "kỹ thuật viên nói chuyện thiếu tôn trọng, đổ lỗi cho khách khi máy có vấn đề",
        "tổng đài CSKH thái độ hời hợt, hứa gọi lại giải quyết mà mất hút luôn",
        "lúc mua thì niềm nở nhưng lúc cần hỗ trợ thì nhân viên mặt lạnh như tiền",
        "nv tư vấn sai thông tin rồi quay ra cáu gắt, đùn đẩy trách nhiệm cho nhau",
        "nhân viên trực quầy bấm điện thoại riêng, để khách đứng hỏi mãi ko thèm tiếp",
        "cách cư xử quá kém chuyên nghiệp, nói chuyện trống không với người lớn tuổi"
    ],
    ("Chất lượng sản phẩm & Bảo hành", "Tích cực"): [
        "máy nguyên seal chính hãng, kiểm tra cấu hình chuẩn, chạy cực kỳ mượt",
        "chính sách bảo hành 1 đổi 1 rất uy tín, máy lỗi nhẹ được đổi mới ngay",
        "hàng chính hãng VN/A đảm bảo, tem mác đầy đủ, pin dùng rất ổn định",
        "trung tâm bảo hành kiểm tra cẩn thận, thay linh kiện zin đúng cam kết",
        "chất lượng thiết bị hoàn hảo, không trầy xước, phụ kiện đi kèm đầy đủ",
        "dùng hơn 3 tháng máy vẫn chạy êm, mát, rất yên tâm về nguồn gốc hàng hóa",
        "kỹ thuật kiểm tra và khắc phục lỗi phần mềm miễn phí rất triệt để"
    ],
    ("Chất lượng sản phẩm & Bảo hành", "Trung lập"): [
        "sản phẩm dùng tạm ổn trong tầm giá, chưa thấy lỗi vặt gì lớn",
        "đã nhận lại thiết bị sau bảo hành, máy chạy bình thường trở lại",
        "chất lượng đúng như mô tả của hãng, đóng gói tiêu chuẩn, chưa thấy gì bất thường",
        "bảo hành xử lý đúng thời hạn quy định của hãng, thủ tục ở mức bình thường",
        "pin máy dùng tương đối ổn, ngoại hình đạt yêu cầu khi mở hộp",
        "chưa rõ độ bền lâu dài nhưng hiện tại các chức năng hoạt động ổn định"
    ],
    ("Chất lượng sản phẩm & Bảo hành", "Tiêu cực"): [
        "mới mua dùng được 5 ngày đã sập nguồn liên tục, mang bảo hành hẹn mãi ko xong",
        "màn hình bị hở sáng và ám vàng mà cửa hàng từ chối đổi mới theo cam kết",
        "gửi bảo hành hơn 3 tuần không cập nhật tiến độ, hỏi thì báo chờ linh kiện",
        "hộp sản phẩm móp méo, viền máy có vết xước nhẹ nghi là hàng trưng bày",
        "máy chạy cực kỳ nóng và giật lag, kỹ thuật kiểm tra qua loa ko khắc phục được",
        "chính sách bảo hành rườm rà, lúc lỗi viện đủ lý do để từ chối trách nhiệm",
        "pin tụt nhanh bất thường, loa bị rè ngay ngày đầu mở hộp, chất lượng quá kém",
        "sửa bảo hành về lại phát sinh lỗi mới, mất hoàn toàn niềm tin vào chất lượng"
    ],
    ("Thời gian chờ & Giao hàng", "Tích cực"): [
        "đặt online chỉ 2 tiếng sau shipper đã giao tận nhà, cực kỳ nhanh chóng",
        "làm thủ tục trả góp và nhận máy tại quầy chỉ mất 15 phút, rất siêu tốc",
        "giao hàng đúng khung giờ cam kết, đóng gói chống sốc cẩn thận",
        "cửa hàng xử lý đơn đặt trước rất nhanh, không phải xếp hàng chờ đợi lâu",
        "shipper giao hàng sớm hơn dự kiến, gọi điện hẹn trước rất lịch sự",
        "thời gian kiểm tra và bàn giao máy cực gọn, tiết kiệm thời gian cho khách"
    ],
    ("Thời gian chờ & Giao hàng", "Trung lập"): [
        "giao hàng mất 2 ngày, đúng như thời gian dự kiến hiển thị trên website",
        "cuối tuần cửa hàng đông nên phải chờ khoảng 20 phút mới đến lượt thanh toán",
        "thời gian duyệt hồ sơ trả góp mất tầm 30 phút, ngang mặt bằng chung",
        "shipper giao hơi trễ hơn khung giờ hẹn tầm 40 phút nhưng có gọi báo trước",
        "đợi lấy máy từ kho mất khoảng 15 phút, mức chờ đợi tạm chấp nhận được",
        "đặt giao tỉnh mất 3 ngày, tốc độ vận chuyển ở mức trung bình"
    ],
    ("Thời gian chờ & Giao hàng", "Tiêu cực"): [
        "báo giao trong ngày mà đợi 4 ngày vẫn chưa thấy hàng đâu, gọi hotline toàn báo chờ",
        "chờ thanh toán và lấy máy gần 1 tiếng đồng hồ dù cửa hàng không quá đông",
        "giao hàng trễ hẹn làm lỡ hết công việc, không một lời xin lỗi hay thông báo",
        "hẹn 14h ra lấy máy đã cọc nhưng bắt ngồi chờ thêm 50 phút tìm kho, quá mất thời gian",
        "gọi tổng đài chờ máy 15 phút mới có người nghe, tốc độ xử lý quá chậm chạp",
        "đặt giao hỏa tốc mất thêm phí mà đến tối mịt vẫn chưa nhận được đơn",
        "quy trình xuất kho rề rà, xếp hàng dài mà chỉ mở đúng 1 quầy thu ngân"
    ],
    ("Giá cả & Khuyến mãi", "Tích cực"): [
        "săn được deal giảm giá sâu dịp cuối tuần, còn được tặng thêm voucher phụ kiện",
        "giá bán niêm yết minh bạch, áp mã ưu đãi thẻ ngân hàng tiết kiệm gần 2 triệu",
        "chương trình thu cũ đổi mới trợ giá rất cao, định giá công bằng và nhanh gọn",
        "khuyến mãi tặng gói bảo hành mở rộng cực kỳ thiết thực, giá rất cạnh tranh",
        "mua combo kèm phụ kiện được giảm thêm rất hời, đáng đồng tiền bát gạo",
        "ưu đãi trả góp 0% thực chất, không phát sinh chi phí ẩn nào khi ký hợp đồng"
    ],
    ("Giá cả & Khuyến mãi", "Trung lập"): [
        "giá bán ngang bằng mặt bằng chung các đại lý lớn, không rẻ hơn nhiều",
        "chương trình khuyến mãi tặng phụ kiện cơ bản, giá niêm yết khá rõ ràng",
        "phí chuyển đổi trả góp ở mức chấp nhận được, chênh lệch giá không đáng kể",
        "ưu đãi giảm giá chỉ áp dụng cho một số thẻ ngân hàng nhất định, mức giá tạm ổn",
        "giá niêm yết hơi nhỉnh hơn shop nhỏ chút nhưng bù lại có hóa đơn đầy đủ",
        "khuyến mãi đợt này bình thường, chưa có nhiều ưu đãi đột phá"
    ],
    ("Giá cả & Khuyến mãi", "Tiêu cực"): [
        "giá bán đắt hơn các hệ thống khác cả triệu đồng mà không có quà tặng tương xứng",
        "quảng cáo giảm giá sốc trên mạng nhưng ra cửa hàng lại báo hết suất khuyến mãi",
        "thu cũ đổi mới ép giá quá đáng, trên web báo cao nhưng ra nơi trừ đủ thứ phí vô lý",
        "giá phụ kiện bán kèm quá chát, báo giá mập mờ không rõ ràng lúc thanh toán",
        "treo biển trả góp 0% nhưng thực tế phát sinh phí bảo hiểm và phí hồ sơ rất cao",
        "mã giảm giá trên website bị lỗi không áp được, CSKH cũng ko hỗ trợ giữ ưu đãi",
        "tăng giá gốc lên rồi dán mác giảm giá ảo, cảm thấy bị lừa dối khách hàng"
    ],
    ("Quy trình & Không gian cửa hàng", "Tích cực"): [
        "không gian cửa hàng rộng rãi, sáng sủa, khu trải nghiệm sản phẩm trưng bày rất đẹp",
        "website đặt hàng dễ thao tác, tra cứu tồn kho theo chi nhánh rất chính xác",
        "chỗ để xe rộng có mái che, máy lạnh mát mẻ, có nước uống miễn phí cho khách chờ",
        "quy trình xuất hóa đơn điện tử VAT nhanh gọn, gửi thẳng về email sau vài phút",
        "ứng dụng theo dõi đơn hàng và tích điểm mượt mà, giao diện trực quan dễ dùng",
        "cửa hàng bố trí quầy trải nghiệm khoa học, sạch sẽ, ánh sáng dễ chịu"
    ],
    ("Quy trình & Không gian cửa hàng", "Trung lập"): [
        "diện tích cửa hàng vừa phải, khu trưng bày tạm đủ, bãi đỗ xe hơi nhỏ giờ cao điểm",
        "giao diện web dễ nhìn nhưng thỉnh thoảng tải trang hơi chậm khi xem khuyến mãi",
        "quy trình kiểm tra đơn và xuất hóa đơn theo đúng trình tự, không có gì đặc biệt",
        "không gian sạch sẽ nhưng bàn tư vấn kê hơi sát nhau nên hơi ồn khi đông khách",
        "bãi gửi xe tạm ổn, thủ tục ký nhận giấy tờ mua bán diễn ra bình thường",
        "web tra cứu thông số đầy đủ nhưng bộ lọc tìm kiếm chưa thật sự thông minh"
    ],
    ("Quy trình & Không gian cửa hàng", "Tiêu cực"): [
        "cửa hàng quá chật chội và bí bách, không có chỗ đỗ xe, wifi khu trải nghiệm bị lỗi",
        "quy trình xuất hóa đơn đỏ VAT quá rườm rà, sai mã số thuế chờ 5 ngày chưa sửa xong",
        "hệ thống website lỗi giỏ hàng, đã trừ tiền thẻ nhưng đơn không ghi nhận trên hệ thống",
        "bãi giữ xe chật hẹp nắng nóng không mái che, trong cửa hàng điều hòa lại hỏng",
        "thủ tục hủy đơn hoàn tiền quá phức tạp, bắt điền nhiều giấy tờ và chờ tận 14 ngày",
        "quầy tiếp nhận bảo hành sắp xếp lộn xộn, không có số thứ tự nên khách chen lấn",
        "ứng dụng thường xuyên bị văng khi thanh toán online, quy trình xác nhận quá phiền phức"
    ]
}

CLOSERS_POS = [
    ".", ". Rất hài lòng!", ". Chấm 5 sao!", ". Sẽ tiếp tục ủng hộ FPT Shop.",
    ". Đáng trải nghiệm.", ". Cảm ơn cửa hàng rất nhiều.", ". Giới thiệu bạn bè qua mua."
]
CLOSERS_NEU = [
    ".", ". Nhìn chung tạm ổn.", ". Chấm 3 sao.", ". Mong cửa hàng cải thiện thêm.",
    ". Mức trung bình.", ". Có thể sẽ cân nhắc quay lại."
]
CLOSERS_NEG = [
    ".", ". Quá thất vọng!", ". Đánh giá 1 sao.", ". Không bao giờ quay lại nữa.",
    ". Đề nghị quản lý xem xét lại ngay.", ". Rất bức xúc với cách làm việc này.", ". Trải nghiệm quá tệ."
]

# Cross-topic / ambiguous realistic noise connectors (simulate real-world mixed reviews)
MIXED_ADDONS = [
    (" nhưng cửa hàng hôm đó khá đông", None),
    (" tuy nhiên không gian quán hơi nóng", None),
    (" bù lại nhân viên cũng nói chuyện nhẹ nhàng", None),
    (" còn giá thì hơi cao một chút so với chỗ khác", None),
    (" nhưng thời gian chờ hơi lâu so với dự kiến", None),
    (" còn máy dùng thì tạm ổn", None),
]

def generate_dataset(n_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Sinh tập dữ liệu phản hồi khách hàng FPT Shop chuẩn hóa, đa dạng và có nhiễu thực tế."""
    if n_samples <= 0:
        return pd.DataFrame(columns=[
            "feedback_id", "date", "channel", "branch", "product",
            "rating", "feedback_text", "sentiment", "topic"
        ])

    rng = random.Random(seed)
    np.random.seed(seed)

    topics = [
        "Thái độ nhân viên",
        "Chất lượng sản phẩm & Bảo hành",
        "Thời gian chờ & Giao hàng",
        "Giá cả & Khuyến mãi",
        "Quy trình & Không gian cửa hàng"
    ]
    topic_weights = [0.24, 0.25, 0.21, 0.17, 0.13]
    sentiments = ["Tích cực", "Trung lập", "Tiêu cực"]
    sentiment_weights = [0.46, 0.20, 0.34]

    start_date = datetime(2025, 12, 1)
    rows = []

    for i in range(1, n_samples + 1):
        dt = start_date + timedelta(days=rng.randint(0, 364), hours=rng.randint(8, 21), minutes=rng.randint(0, 59))
        channel = rng.choices(CHANNELS, weights=CHANNEL_WEIGHTS, k=1)[0]
        branch = rng.choice(BRANCHES)
        prod = rng.choice(PRODUCTS)

        topic = rng.choices(topics, weights=topic_weights, k=1)[0]
        sent = rng.choices(sentiments, weights=sentiment_weights, k=1)[0]

        opener = rng.choice(OPENERS).format(branch=branch, prod=prod)
        clause = rng.choice(CLAUSES[(topic, sent)])

        # ~18% reviews include a realistic mixed-aspect secondary remark
        extra = ""
        if rng.random() < 0.18:
            extra = rng.choice(MIXED_ADDONS)[0]

        if sent == "Tích cực":
            closer = rng.choice(CLOSERS_POS)
        elif sent == "Trung lập":
            closer = rng.choice(CLOSERS_NEU)
        else:
            closer = rng.choice(CLOSERS_NEG)

        text = f"{opener}{clause}{extra}{closer}".strip()
        if text:
            text = text[0].upper() + text[1:]

        # Simulate realistic 6.5% human annotation noise / subtle boundary ambiguity
        # (e.g., mixed sentiment labeled Trung lập vs Tiêu cực, or overlapping topic like bảo hành vs thời gian chờ)
        true_sent = sent
        true_topic = topic
        r_noise = rng.random()
        if r_noise < 0.045:
            if sent == "Trung lập":
                true_sent = rng.choice(["Tích cực", "Tiêu cực"])
            elif sent == "Tiêu cực":
                true_sent = "Trung lập"
            else:
                true_sent = "Trung lập"
        if rng.random() < 0.055:
            # Realistic cross-topic ambiguity (e.g., chờ bảo hành -> Thời gian chờ vs Bảo hành)
            alt_topics = [t for t in topics if t != topic]
            true_topic = rng.choice(alt_topics)

        # Correlated star rating
        if true_sent == "Tích cực":
            rating = rng.choices([4, 5], weights=[0.27, 0.73], k=1)[0]
        elif true_sent == "Trung lập":
            rating = rng.choices([2, 3, 4], weights=[0.12, 0.73, 0.15], k=1)[0]
        else:
            rating = rng.choices([1, 2], weights=[0.66, 0.34], k=1)[0]

        rows.append({
            "feedback_id": f"FB-{i:04d}",
            "date": dt.strftime("%Y-%m-%d %H:%M"),
            "channel": channel,
            "branch": branch,
            "product": prod,
            "rating": int(rating),
            "feedback_text": text,
            "sentiment": true_sent,
            "topic": true_topic
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("date").reset_index(drop=True)
    df["feedback_id"] = [f"FB-{idx:04d}" for idx in range(1, len(df) + 1)]
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df_out = generate_dataset(1500, seed=42)
    out_path = os.path.join("data", "fptshop_feedback_1500.csv")
    df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Đã sinh thành công {len(df_out)} mẫu phản hồi khách hàng tại {out_path}")
