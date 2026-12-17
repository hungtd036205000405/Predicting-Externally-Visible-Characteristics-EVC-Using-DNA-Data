import os
import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

def build():
    template_path = 'hust_powerpoint_template_part02_backup.pptx'
    prs = pptx.Presentation(template_path)

    HUST_RED = RGBColor(197, 18, 48)
    HUST_NAVY = RGBColor(0, 51, 102)
    HUST_DARK = RGBColor(33, 37, 41)
    HUST_GOLD = RGBColor(255, 204, 0)
    HUST_GREEN = RGBColor(25, 135, 84)
    WHITE = RGBColor(255, 255, 255)

    eye_dir = r'outputs\dog_experiments'
    coat_dir = r'outputs\dog_coat_experiments'

    def set_top_title(slide, title_text, color=WHITE):
        for s in slide.shapes:
            if s.has_text_frame and 'Title' in s.name:
                s.text_frame.text = title_text
                p = s.text_frame.paragraphs[0]
                p.font.name = 'Arial'
                p.font.size = Pt(19)
                p.font.bold = True
                p.font.color.rgb = color
                return s
        tb = slide.shapes.add_textbox(Inches(0.4), Inches(0.12), Inches(12.3), Inches(0.5))
        p = tb.text_frame.paragraphs[0]
        p.text = title_text
        p.font.name = 'Arial'
        p.font.size = Pt(19)
        p.font.bold = True
        p.font.color.rgb = color
        return tb

    def clear_placeholders(slide):
        for s in slide.shapes:
            if s.is_placeholder and s.has_text_frame:
                if 'Slide Number' not in s.name:
                    s.text_frame.clear()

    def add_bullets(slide, left, top, width, height, sections, title_size=13, body_size=11):
        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = tb.text_frame
        tf.word_wrap = True
        first = True
        for head, color, bullets in sections:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.text = head
            p.font.name = 'Arial'
            p.font.size = Pt(title_size)
            p.font.bold = True
            p.font.color.rgb = color
            p.space_after = Pt(2)
            for b in bullets:
                pb = tf.add_paragraph()
                pb.text = f"  • {b}"
                pb.font.name = 'Arial'
                pb.font.size = Pt(body_size)
                pb.font.color.rgb = HUST_DARK
                pb.space_after = Pt(2)
            p.space_before = Pt(3)
        return tb

    # =========================================================================
    # SLIDE 1: Cover (HUST Splash)
    # =========================================================================
    s1 = prs.slides[0]
    tb1 = s1.shapes.add_textbox(Inches(0.8), Inches(4.25), Inches(11.7), Inches(2.3))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    for txt, sz, bold, col, sp in [
        ("BÁO CÁO TIẾN ĐỘ THỰC NGHIỆM CHUYÊN SÂU", 13, True, HUST_GOLD, 6),
        ("DỰ ĐOÁN NGOẠI HÌNH TỪ DNA (FDP-EVC)", 27, True, WHITE, 6),
        ("Thực nghiệm trên dữ liệu chuẩn: Màu Mắt (Dryad) & Màu Lông (Darwin's Ark)\nTích hợp Zero-Leakage GWAS, SHAP (XAI) & Conformal Prediction", 14, False, RGBColor(210, 230, 255), 10),
        ("Nhóm 5 – Đại học Bách Khoa Hà Nội", 13, True, WHITE, 0),
    ]:
        p = tf1.paragraphs[0] if txt.startswith("BÁO") else tf1.add_paragraph()
        p.text = txt
        p.font.name = 'Arial'
        p.font.size = Pt(sz)
        p.font.bold = bold
        p.font.color.rgb = col
        p.alignment = PP_ALIGN.CENTER
        p.space_after = Pt(sp)

    # =========================================================================
    # SLIDE 2: Agenda (Blue circle center)
    # =========================================================================
    s2 = prs.slides[1]
    clear_placeholders(s2)
    tb2 = s2.shapes.add_textbox(Inches(4.15), Inches(1.5), Inches(5.3), Inches(4.5))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "NỘI DUNG BÁO CÁO"
    p.font.name = 'Arial'
    p.font.size = Pt(19)
    p.font.bold = True
    p.font.color.rgb = HUST_GOLD
    p.alignment = PP_ALIGN.CENTER
    p.space_after = Pt(10)

    agenda = [
        "1. Quy trình thực nghiệm chuẩn (Zero Data Leakage)",
        "2. Bài toán 1: Màu mắt chó (2,769 mẫu - 3.9% xanh)",
        "3. Kết quả 5-Fold & Soi não AI bằng SHAP (ALX4)",
        "4. An toàn pháp y: Platt Scaling & Mondrian Conformal",
        "5. Bài toán 2: Màu lông chó (1,930 mẫu - 29M SNPs)",
        "6. Tại sao Random Forest thắng MLP ở màu lông?",
        "7. Giải mã SHAP các gen sắc tố lông (MC1R, CBD103)",
        "8. Conformal Reject Option nâng độ chính xác màu lông",
        "9. Tổng kết so sánh & Định hướng tiếp theo"
    ]
    for item in agenda:
        p = tf2.add_paragraph()
        p.text = item
        p.font.name = 'Arial'
        p.font.size = Pt(11)
        p.font.color.rgb = WHITE
        p.space_after = Pt(4)

    # =========================================================================
    # SLIDE 3: Title & Content (Tổng quan thực nghiệm & Zero Data Leakage)
    # =========================================================================
    s3 = prs.slides[2]
    for sh in s3.shapes:
        if sh.name == 'Title 6' and 'PRESENTATION' in sh.text_frame.text:
            sh.text_frame.text = "QUY TRÌNH THỰC NGHIỆM CHUẨN (ZERO LEAKAGE)"
            p = sh.text_frame.paragraphs[0]
            p.font.name = 'Arial'
            p.font.size = Pt(21)
            p.font.bold = True
            p.font.color.rgb = HUST_RED
        elif sh.name == 'Title 6' and 'SUBTITLE' in sh.text_frame.text:
            sh.text_frame.clear()
            tf = sh.text_frame
            tf.word_wrap = True
            lines = [
                ("Khắc phục triệt để rò rỉ dữ liệu & Bổ sung XAI + Phanh an toàn:", True, HUST_NAVY, 14),
                ("1. Nguồn dữ liệu chuẩn thực tế (Ground Truth):", True, HUST_RED, 12),
                ("   - Màu mắt chó (Dryad h305b15): 2,769 cá thể x 213,245 SNPs (3.9% mắt xanh).", False, HUST_DARK, 11),
                ("   - Màu lông chó (Darwin's Ark 83bk3jb4r): 1,930 cá thể x 29,089,701 SNPs WGS.", False, HUST_DARK, 11),
                ("2. Chống ăn gian dữ liệu (Zero Data Leakage):", True, HUST_RED, 12),
                ("   - Lọc GWAS Top SNPs được thực hiện ĐỘC LẬP bên trong tập Train của từng Fold.", False, HUST_DARK, 11),
                ("3. Hai lớp bảo vệ mới theo đúng yêu cầu đề tài:", True, HUST_RED, 12),
                ("   - Giải mã SHAP: Chứng minh mô hình học đúng gen sinh học, không học nhiễu.", False, HUST_DARK, 11),
                ("   - Platt Scaling + Conformal Prediction: Từ chối ca mập mờ để tránh đoán sai.", False, HUST_DARK, 11),
            ]
            for idx, (t, b, c, sz) in enumerate(lines):
                p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
                p.text = t
                p.font.name = 'Arial'
                p.font.size = Pt(sz)
                p.font.bold = b
                p.font.color.rgb = c
                p.space_after = Pt(4)

    # =========================================================================
    # SLIDE 4: Bài toán 1 - Dữ liệu Màu Mắt Chó & GWAS
    # =========================================================================
    s4 = prs.slides[3]
    clear_placeholders(s4)
    set_top_title(s4, "1. BÀI TOÁN MÀU MẮT CHÓ: DỮ LIỆU & ĐỈNH GWAS TRÊN NST 18", WHITE)
    add_bullets(s4, 0.6, 1.15, 12.1, 5.2, [
        ("📌 Đặc điểm bộ dữ liệu chuẩn (Deane-Coe et al., Dryad h305b15):", HUST_NAVY, [
            "Tổng quy mô: 2,769 cá thể chó (Discovery panel) x 213,245 biến thể SNPs định dạng PLINK.",
            "Siêu mất cân bằng (Extreme Imbalance): Chỉ có 108 chó mắt xanh (3.90%) so với 2,661 chó mắt nâu (96.10%).",
            "Lưu ý quan trọng: Đoán bừa 'toàn bộ mắt nâu' vẫn đạt Accuracy 96.1% -> Bắt buộc đánh giá bằng PR-AUC, ROC-AUC, F1."
        ]),
        ("🧬 Kết quả quét GWAS Vectorized trên toàn bộ 213,245 SNPs:", HUST_RED, [
            "Đỉnh #1 mạnh nhất toàn hệ gen: BICF2G630691391 (Chr 18, pos 44,924,848) với p-value = 3.83 x 10^-174.",
            "Đỉnh #2: chr18_44987913 (Chr 18, pos 44,987,913) với p-value = 8.87 x 10^-170.",
            "Đây chính xác là vùng đột biến lặp đoạn của gen ALX4 trên Nhiễm sắc thể 18 quy định sắc tố mắt xanh."
        ]),
        ("🛡️ Quy trình đánh giá 5-Fold nghiêm ngặt:", HUST_NAVY, [
            "Trong từng Fold, chỉ sử dụng tập Train (~2,215 mẫu) để lọc Top 52 SNPs mạnh nhất rồi kiểm thử trên 554 mẫu ẩn.",
            "Tích hợp pos_weight = 24.64 vào hàm mất mát BCEWithLogitsLoss của Tuned MLP để ép mạng học lớp mắt xanh."
        ])
    ], title_size=14, body_size=12)

    # =========================================================================
    # SLIDE 5: Kết quả 5-Fold OOF Màu Mắt Chó (Kèm ảnh thật)
    # =========================================================================
    s5 = prs.slides[4]
    clear_placeholders(s5)
    set_top_title(s5, "2. KẾT QUẢ 5-FOLD MÀU MẮT CHÓ (ZERO DATA LEAKAGE)", WHITE)
    add_bullets(s5, 0.5, 1.2, 5.6, 5.1, [
        ("📊 So sánh 3 mô hình (52 SNPs/Fold):", HUST_NAVY, [
            "Logistic Regression: PR-AUC 0.5866 | ROC-AUC 0.8827 | F1 0.6298 (Precision 0.5827).",
            "Random Forest: PR-AUC 0.4713 | ROC-AUC 0.8819 | F1 0.5841 (Precision 0.5593).",
            "Tuned MLP (pos_weight=24.64): PR-AUC 0.5757 | ROC-AUC 0.8925 ⭐ | F1 0.6321 ⭐."
        ]),
        ("💡 Nhận xét chuyên môn:", HUST_RED, [
            "Tuned MLP dẫn đầu về khả năng phân tách tổng thể (ROC-AUC 0.8925) và chỉ số F1 (0.6321).",
            "Đặc biệt, Precision lớp mắt xanh của Tuned MLP đạt 0.6442 — cao hơn rõ rệt so với LR (0.5827) và RF (0.5593).",
            "Tránh được bẫy rò rỉ dữ liệu so với cách lọc SNP trên toàn tập trước khi chia Fold."
        ])
    ], title_size=13, body_size=11)

    img_eye_cmp = os.path.join(eye_dir, 'dog_models_comparison.png')
    if os.path.exists(img_eye_cmp):
        s5.shapes.add_picture(img_eye_cmp, Inches(6.25), Inches(1.35), width=Inches(6.5))

    # =========================================================================
    # SLIDE 6: Giải mã SHAP Màu Mắt Chó (Kèm ảnh thật)
    # =========================================================================
    s6 = prs.slides[5]
    clear_placeholders(s6)
    set_top_title(s6, "3. GIẢI MÃ HỘP ĐEN BẰNG SHAP: 12/12 SNPs HỘI TỤ VÙNG GEN ALX4", WHITE)
    add_bullets(s6, 0.5, 1.2, 5.3, 5.1, [
        ("🔍 Kiểm chứng sinh học bằng SHAP:", HUST_NAVY, [
            "Sử dụng shap.GradientExplainer soi vào mạng Tuned MLP trên tập kiểm thử Fold 5.",
            "Kết quả thuyết phục tuyệt đối: Toàn bộ 12/12 SNPs đóng góp cao nhất đều nằm trên Nhiễm sắc thể 18 (màu đỏ)."
        ]),
        ("🧬 Top 5 SNPs dẫn đầu:", HUST_RED, [
            "#1 BICF2G630691391 (Chr18: 44.92 Mb) — 0.0380",
            "#2 BICF2G630691280 (Chr18: 45.02 Mb) — 0.0361",
            "#3 chr18_44987913 (Chr18: 44.99 Mb) — 0.0357",
            "#4 BICF2G630691225 (Chr18: 45.07 Mb) — 0.0280",
            "#5 BICF2G630691232 (Chr18: 45.06 Mb) — 0.0251"
        ]),
        ("✔ Ý nghĩa với đề tài:", HUST_GREEN, [
            "Chứng minh mạng Deep Learning học đúng quy luật di truyền vùng gen ALX4, không học vẹt nhiễu."
        ])
    ], title_size=13, body_size=11)

    img_eye_shap = os.path.join(eye_dir, 'shap_top12_dog_eye.png')
    if os.path.exists(img_eye_shap):
        s6.shapes.add_picture(img_eye_shap, Inches(6.0), Inches(1.3), width=Inches(6.8))

    # =========================================================================
    # SLIDE 7: Platt Scaling & Mondrian Conformal Màu Mắt (Kèm ảnh thật)
    # =========================================================================
    s7 = prs.slides[6]
    clear_placeholders(s7)
    set_top_title(s7, "4. AN TOÀN PHÁP Y: PLATT SCALING & MONDRIAN CONFORMAL (MẮT CHÓ)", WHITE)

    img_eye_conf = os.path.join(eye_dir, 'conformal_calibrated_comparison.png')
    if os.path.exists(img_eye_conf):
        s7.shapes.add_picture(img_eye_conf, Inches(0.5), Inches(1.1), width=Inches(12.3))

    add_bullets(s7, 0.5, 4.95, 12.3, 1.7, [
        ("🛡️ Giải quyết tác dụng phụ của pos_weight = 24.64 (Zero-leakage split: 25% Platt / 25% Cal / 50% Eval):", HUST_NAVY, [
            "Hiệu chỉnh xác suất (Platt Scaling): Giảm 56.4% sai số xác suất (Brier Score: 0.0562 -> 0.0245).",
            "Chiến lược Chống Oan Sai (Platt + Conformal α=0.10): Giữ lại 91.52% ca chắc chắn -> Precision Mắt Xanh vọt từ 64.4% lên 94.31% (Accuracy 98.74%).",
            "Chiến lược Không Bỏ Sót (Mondrian Conformal α=0.05): Đảm bảo phủ >=95% công bằng cả 2 lớp (Nâu 95.52%, Xanh 96.54%), Recall Mắt Xanh đạt 95.32%."
        ])
    ], title_size=12, body_size=10)

    # =========================================================================
    # SLIDE 8: Bài toán 2 - Dữ liệu Màu Lông Chó & Đỉnh GWAS
    # =========================================================================
    s8 = prs.slides[7]
    clear_placeholders(s8)
    tb8_t = s8.shapes.add_textbox(Inches(5.0), Inches(0.35), Inches(7.7), Inches(0.75))
    p = tb8_t.text_frame.paragraphs[0]
    p.text = "5. BÀI TOÁN MÀU LÔNG CHÓ (DARWIN'S ARK)"
    p.font.name = 'Arial'
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = HUST_RED

    add_bullets(s8, 5.0, 1.1, 7.7, 5.4, [
        ("📌 Quy mô dữ liệu WGS (Lord et al., PNAS 2025):", HUST_NAVY, [
            "1,930 cá thể chó khớp 100% với 29,089,701 SNPs toàn hệ gen (CanFam4).",
            "Lấy mẫu đại diện 145,449 SNPs trải đều 38 NST để quét GWAS.",
            "Hai bài toán trọng tâm: Màu Lông Đen (54.8% dương tính) & Màu Lông Đỏ/Nâu/Vàng đất (48.5% dương tính)."
        ]),
        ("🧬 Đỉnh GWAS tìm đúng 4 gen sắc tố kinh điển:", HUST_RED, [
            "Lông Đen - Đỉnh #1: chr5:64187168 (p = 7.29e-22) -> Gen MC1R (E-locus).",
            "Lông Đen - Đỉnh #2: chr24:25525590 (p = 6.08e-13) -> Gen ASIP (A-locus).",
            "Lông Đen - Đỉnh #3: chr11:30724769 (p = 3.93e-12) -> Gen TYRP1 (B-locus).",
            "Lông Đỏ/Nâu - Đỉnh #1: chr16:55505460 (p = 9.61e-14) -> Gen CBD103 (K-locus)."
        ]),
        ("🛡️ Khác biệt bản chất so với Màu Mắt:", HUST_NAVY, [
            "Màu lông là tính trạng ĐA GEN (polygenic) có tương tác át chế phức tạp -> Chọn Top 100 SNPs/Fold độc lập trong từng Fold."
        ])
    ], title_size=13, body_size=11)

    # =========================================================================
    # SLIDE 9: Kết quả 5-Fold Màu Lông & Lý giải RF thắng MLP (Kèm ảnh thật)
    # =========================================================================
    s9 = prs.slides[8]
    clear_placeholders(s9)
    set_top_title(s9, "6. KẾT QUẢ 5-FOLD MÀU LÔNG: TẠI SAO RANDOM FOREST THẮNG MLP?", WHITE)

    img_coat_cmp = os.path.join(coat_dir, 'coat_models_comparison.png')
    if os.path.exists(img_coat_cmp):
        s9.shapes.add_picture(img_coat_cmp, Inches(1.55), Inches(1.08), height=Inches(3.75))

    add_bullets(s9, 0.5, 4.95, 12.3, 1.8, [
        ("📊 Random Forest dẫn đầu cả 2 bài toán (Đen: PR-AUC 0.7398, F1 0.6830 | Đỏ/Nâu: PR-AUC 0.6341, F1 0.6368):", HUST_NAVY, [
            "Lý do 1 (Tương tác công tắc 'NẾU - THÌ'): Gen màu lông át chế nhau theo nhánh (VD: MC1R tắt -> chắc chắn lông vàng/đỏ bất chấp CBD103). Cây quyết định của RF cắt nhánh tự nhiên hơn phép cộng trọng số của MLP.",
            "Lý do 2 (Cỡ mẫu 1,930 & Chống nhiễu): MLP (100->64->32->1) có >8,500 tham số nên dễ học vẹt nhiễu trên ~1,544 mẫu Train/Fold, trong khi 300 cây của RF chống quá khớp vượt trội."
        ])
    ], title_size=12, body_size=10)

    # =========================================================================
    # SLIDE 10: Giải mã SHAP Màu Lông Đen & Đỏ/Nâu (Kèm 2 ảnh thật)
    # =========================================================================
    s10 = prs.slides[9]
    clear_placeholders(s10)
    set_top_title(s10, "7. GIẢI MÃ SHAP MÀU LÔNG: BẮT ĐÚNG CÁC NST SẮC TỐ KINH ĐIỂN", WHITE)

    img_black_shap = os.path.join(coat_dir, 'shap_top12_black_coat.png')
    img_red_shap = os.path.join(coat_dir, 'shap_top12_red_brown_tan_coat.png')
    if os.path.exists(img_black_shap):
        s10.shapes.add_picture(img_black_shap, Inches(0.45), Inches(1.25), width=Inches(6.1))
    if os.path.exists(img_red_shap):
        s10.shapes.add_picture(img_red_shap, Inches(6.75), Inches(1.25), width=Inches(6.1))

    add_bullets(s10, 0.5, 5.1, 12.3, 1.4, [
        ("🔍 Kiểm chứng sinh học qua SHAP trên cả hai bài toán màu lông:", HUST_NAVY, [
            "Màu Lông Đen (trái): Xuất hiện dày đặc biến thể trên Chr 5 (MC1R: chr5:64149181, chr5:64187168) và vùng gen Chr 10 (PMEL/SILV).",
            "Màu Lông Đỏ/Nâu (phải): Nổi bật biến thể trên Chr 16 (CBD103 K-locus: chr16:55505460) và Chr 25 (vùng gen MLPH làm nhạt sắc tố)."
        ])
    ], title_size=12, body_size=10.5)

    # =========================================================================
    # SLIDE 11: Conformal Reject Option trên Màu Lông (Kèm ảnh thật)
    # =========================================================================
    s11 = prs.slides[10]
    clear_placeholders(s11)
    set_top_title(s11, "8. CONFORMAL REJECT OPTION: ĐẨY ACCURACY LÔNG ĐEN 59.6% -> 76.0%", WHITE)

    img_coat_conf = os.path.join(coat_dir, 'coat_conformal_tradeoff.png')
    if os.path.exists(img_coat_conf):
        s11.shapes.add_picture(img_coat_conf, Inches(1.55), Inches(1.08), height=Inches(3.75))

    add_bullets(s11, 0.5, 4.95, 12.3, 1.75, [
        ("🛡️ Vai trò 'Bộ lọc trung thực' trên bài toán đa gen khó:", HUST_NAVY, [
            "Platt Scaling hiệu chỉnh xác suất mạnh mẽ: Brier Score Lông Đen giảm 0.3129 -> 0.2326; Lông Đỏ/Nâu giảm 0.3054 -> 0.2339.",
            "Màu Lông Đen (α=0.05, Coverage 95.01%): Khi từ chối các ca lai tạp mập mờ, Accuracy tăng +16.4% (59.59% -> 76.03%), F1 tăng +20.0% (0.6321 -> 0.8322).",
            "Màu Lông Đỏ/Nâu (α=0.05, Coverage 95.25%): Accuracy tăng +13.3% (60.47% -> 73.76%), F1 tăng 0.5926 -> 0.6426."
        ])
    ], title_size=12, body_size=10)

    # =========================================================================
    # SLIDE 12: Tổng kết So sánh & Định hướng tiếp theo
    # =========================================================================
    s12 = prs.slides[11]
    clear_placeholders(s12)
    set_top_title(s12, "9. TỔNG KẾT SO SÁNH & HƯỚNG PHÁT TRIỂN TIẾP THEO", WHITE)

    add_bullets(s12, 0.5, 1.2, 6.0, 5.2, [
        ("⚖️ Đối chiếu 2 bài toán thực nghiệm:", HUST_NAVY, [
            "Màu Mắt (N=2,769, 3.9% xanh): Đơn gen mạnh (Chr 18 ALX4) + siêu lệch lớp -> Tuned MLP (pos_weight) dẫn đầu (ROC-AUC 0.8925, SHAP 12/12 Chr18).",
            "Màu Lông (N=1,930, cân bằng ~50%): Đa gen át chế phức tạp (MC1R, CBD103, ASIP, TYRP1) -> Random Forest thắng thế (PR-AUC 0.7398).",
            "An toàn pháp y (Conformal + Platt): Đẩy Precision Mắt Xanh lên 94.31%, đẩy Accuracy Lông Đen từ 59.6% lên 76.0%."
        ])
    ], title_size=13, body_size=11)

    add_bullets(s12, 6.75, 1.2, 6.0, 5.2, [
        ("🚀 Định hướng hoàn thiện báo cáo tiếp theo:", HUST_RED, [
            "1. Tổng quan 6 bài báo (2021–2025): Hoàn thiện bảng đối chiếu với GenNet (2021) và các bài review FDP.",
            "2. Kiểm thử Cross-Breed: Tách Train/Test theo từng giống chó để đo độ sụt giảm hiệu năng trên quần thể lạ.",
            "3. Thử nghiệm kiến trúc GenNet thưa: Nối SNPs theo từng nhóm gen sinh học thay vì Fully-Connected.",
            "4. Đóng gói Web Demo (Streamlit): Tích hợp sẵn kết quả SHAP + Conformal Reject Option để trình diễn trực tiếp."
        ])
    ], title_size=13, body_size=11)

    # =========================================================================
    # SLIDE 13: Thank You (HUST Banner)
    # =========================================================================
    s13 = prs.slides[12]
    for sh in s13.shapes:
        if sh.name == 'Title 6':
            sh.text_frame.text = "THANK YOU !"
            p = sh.text_frame.paragraphs[0]
            p.font.name = 'Arial'
            p.font.size = Pt(36)
            p.font.bold = True
            p.font.color.rgb = HUST_RED

    tb13 = s13.shapes.add_textbox(Inches(5.6), Inches(4.0), Inches(6.8), Inches(2.5))
    tf13 = tb13.text_frame
    tf13.word_wrap = True
    for idx, (txt, sz, bold, ital, col, sp) in enumerate([
        ("TRÂN TRỌNG CẢM ƠN THẦY ĐÃ LẮNG NGHE!", 16, True, False, HUST_NAVY, 8),
        ("Kính mong nhận được ý kiến nhận xét và định hướng của Thầy.", 13, False, True, HUST_DARK, 12),
        ("Nhóm 5 – Viện Công nghệ Thông tin & Truyền thông (SOICT)", 12, True, False, HUST_DARK, 2),
        ("Đại học Bách Khoa Hà Nội (HUST)", 12, False, False, HUST_RED, 0),
    ]):
        p = tf13.paragraphs[0] if idx == 0 else tf13.add_paragraph()
        p.text = txt
        p.font.name = 'Arial'
        p.font.size = Pt(sz)
        p.font.bold = bold
        p.font.italic = ital
        p.font.color.rgb = col
        p.space_after = Pt(sp)

    out_pptx = 'FDP_EVC_HUST_BaoCao_Thay.pptx'
    prs.save(out_pptx)
    print(f"Saved presentation successfully to {out_pptx}")

if __name__ == '__main__':
    build()
