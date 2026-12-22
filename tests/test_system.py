# -*- coding: utf-8 -*-
"""
Bộ kiểm thử tự động Unit Test (12 ca) & Integration Test (8 ca) cho hệ thống FPT-VoC AI.
Chạy bằng: python -m unittest tests/test_system.py -v
"""
import os
import sys
import unittest
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from generate_data import generate_dataset
from sentiment_engine import (
    anonymize_pii,
    preprocess_vietnamese,
    train_voc_models,
    compute_urgency,
    suggest_response,
    analyze_single_feedback,
    analyze_batch_dataframe
)


class TestUnitFPTVoC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_dataset(1500, seed=42)
        cls.bundle = train_voc_models(cls.df)

    # UT-01
    def test_ut01_generate_dataset_shape(self):
        self.assertEqual(len(self.df), 1500)
        self.assertEqual(len(self.df.columns), 9)
        self.assertFalse(self.df.isnull().any().any())

    # UT-02
    def test_ut02_generate_dataset_reproducibility(self):
        df2 = generate_dataset(1500, seed=42)
        pd.testing.assert_frame_equal(self.df, df2)

    # UT-03
    def test_ut03_generate_dataset_zero_samples(self):
        df_empty = generate_dataset(0)
        self.assertEqual(len(df_empty), 0)

    # UT-04
    def test_ut04_anonymize_phone_and_email(self):
        raw = "Liên hệ mình qua 0912345678 hoặc email tuan.le@gmail.com nhé"
        out = anonymize_pii(raw)
        self.assertNotIn("0912345678", out)
        self.assertNotIn("tuan.le@gmail.com", out)
        self.assertIn("[SĐT_ẨN_DANH]", out)
        self.assertIn("[EMAIL_ẨN_DANH]", out)

    # UT-05
    def test_ut05_anonymize_imei_cccd(self):
        raw = "Số IMEI máy lỗi là 356789123456789"
        out = anonymize_pii(raw)
        self.assertIn("[MÃ_ĐỊNH_DANH_ẨN]", out)

    # UT-06
    def test_ut06_preprocess_teencode_mapping(self):
        cleaned = preprocess_vietnamese("Nv tư vấn sp này ko tốt, bh lâu quá")
        self.assertIn("nhân viên", cleaned)
        self.assertIn("sản phẩm", cleaned)
        self.assertIn("bảo hành", cleaned)
        self.assertIn("không_tốt", cleaned)

    # UT-07
    def test_ut07_preprocess_empty_input(self):
        self.assertEqual(preprocess_vietnamese("   "), "")
        self.assertEqual(preprocess_vietnamese(None), "")

    # UT-08
    def test_ut08_train_models_accuracy_threshold(self):
        self.assertGreaterEqual(self.bundle["sentiment_metrics"]["accuracy"], 0.85)
        self.assertGreaterEqual(self.bundle["topic_metrics"]["accuracy"], 0.85)

    # UT-09
    def test_ut09_train_models_missing_column(self):
        bad_df = pd.DataFrame({"text": ["a"] * 40})
        with self.assertRaises(KeyError):
            train_voc_models(bad_df)

    # UT-10
    def test_ut10_train_models_insufficient_rows(self):
        tiny_df = self.df.head(10)
        with self.assertRaises(ValueError):
            train_voc_models(tiny_df)

    # UT-11
    def test_ut11_compute_urgency_levels(self):
        u_urgent, _ = compute_urgency("Tiêu cực", 0.85, "Quá tệ, sẽ không bao giờ quay lại")
        u_low, _ = compute_urgency("Tích cực", 0.90, "Rất hài lòng")
        self.assertIn("Khẩn cấp", u_urgent)
        self.assertIn("Thấp", u_low)

    # UT-12
    def test_ut12_suggest_response_templates(self):
        r_neg = suggest_response("Tiêu cực", "Thái độ nhân viên")
        r_pos = suggest_response("Tích cực", "Giá cả & Khuyến mãi")
        self.assertIn("xin lỗi", r_neg.lower())
        self.assertIn("cảm ơn", r_pos.lower())


class TestIntegrationFPTVoC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_dataset(1500, seed=42)
        cls.bundle = train_voc_models(cls.df)

    # IT-01
    def test_it01_single_positive_staff(self):
        res = analyze_single_feedback("Nhân viên tư vấn rất nhiệt tình, thân thiện và hỗ trợ cài máy chu đáo!", self.bundle)
        self.assertEqual(res["sentiment"], "Tích cực")
        self.assertEqual(res["topic"], "Thái độ nhân viên")

    # IT-02
    def test_it02_single_negative_warranty(self):
        res = analyze_single_feedback("Mua iPhone mới 5 ngày đã sập nguồn, gửi bảo hành 3 tuần chưa xong, quá thất vọng!", self.bundle)
        self.assertEqual(res["sentiment"], "Tiêu cực")
        self.assertEqual(res["topic"], "Chất lượng sản phẩm & Bảo hành")
        self.assertIn("Khẩn cấp", res["urgency"])

    # IT-03
    def test_it03_single_negative_delivery(self):
        res = analyze_single_feedback("Đặt giao hàng online báo trong ngày mà đợi 4 ngày chưa nhận được, giao hàng quá chậm.", self.bundle)
        self.assertEqual(res["sentiment"], "Tiêu cực")
        self.assertEqual(res["topic"], "Thời gian chờ & Giao hàng")

    # IT-04
    def test_it04_single_negative_price(self):
        res = analyze_single_feedback("Giá bán đắt hơn chỗ khác cả triệu, treo biển trả góp 0% nhưng thu thêm phí ẩn quá cao.", self.bundle)
        self.assertEqual(res["sentiment"], "Tiêu cực")
        self.assertEqual(res["topic"], "Giá cả & Khuyến mãi")

    # IT-05
    def test_it05_single_neutral_space(self):
        res = analyze_single_feedback("Diện tích cửa hàng vừa phải, bãi đỗ xe tạm ổn, quy trình xuất hóa đơn bình thường.", self.bundle)
        self.assertEqual(res["sentiment"], "Trung lập")
        self.assertEqual(res["topic"], "Quy trình & Không gian cửa hàng")

    # IT-06
    def test_it06_single_empty_raises_value_error(self):
        with self.assertRaises(ValueError):
            analyze_single_feedback("   ", self.bundle)

    # IT-07
    def test_it07_batch_pipeline_end_to_end(self):
        sample_df = self.df.head(50)[["feedback_id", "feedback_text"]].copy()
        out_df = analyze_batch_dataframe(sample_df, self.bundle)
        self.assertEqual(len(out_df), 50)
        for col in ["AI_CamXuc", "DoTinCay_CamXuc(%)", "AI_ChuDe", "MucDoUuTien", "GoiY_PhanHoi_CSKH"]:
            self.assertIn(col, out_df.columns)

    # IT-08
    def test_it08_batch_missing_column_raises_key_error(self):
        bad_df = pd.DataFrame({"noi_dung": ["Tốt"]})
        with self.assertRaises(KeyError):
            analyze_batch_dataframe(bad_df, self.bundle, text_col="feedback_text")


if __name__ == "__main__":
    unittest.main(verbosity=2)
