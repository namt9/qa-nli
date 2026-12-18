"""Tạo báo cáo Word: report/BaoCao_KiemChungQA_NLI.docx

  .venv/bin/python report/make_figures.py      # hình kiến trúc + hình 2x2
  .venv/bin/python report/build_report.py
"""
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RES = REPO / "runs/squad11k/results"
BAK = REPO / "runs/squad11k/results_bak_1109"
OUT = HERE / "BaoCao_KiemChungQA_NLI.docx"
FONT = "Times New Roman"
case = json.loads((RES / "case_analysis.json").read_text())
case0 = json.loads((RES / "case_analysis_nli-large.json").read_text())

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Cm(3), Cm(2), Cm(2), Cm(2)


def set_font(style, size, bold=False, italic=False, color=None):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if fonts.get(qn(a)) is not None:
            del fonts.attrib[qn(a)]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(a), FONT)
    if color is not None:
        style.font.color.rgb = color


st = doc.styles
set_font(st["Normal"], 13)
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.3
for name, size, before, after in (("Heading 1", 16, 18, 10), ("Heading 2", 14, 12, 6), ("Heading 3", 13, 10, 4)):
    set_font(st[name], size, bold=True, color=RGBColor(0, 0, 0))
    pf = st[name].paragraph_format
    pf.space_before, pf.space_after, pf.keep_with_next = Pt(before), Pt(after), True
    pf.line_spacing = 1.15
set_font(st["Caption"], 11, italic=True, color=RGBColor(0x33, 0x33, 0x33))
st["Caption"].paragraph_format.space_after = Pt(10)
for name in ("List Bullet", "List Number"):
    set_font(st[name], 13)
    st[name].paragraph_format.space_after = Pt(3)

# ---------- helpers ----------
TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|`.+?`)")


def runs(p, text, size=None):
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2])
            r.bold = True
        elif part.startswith("`"):
            r = p.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(11)
        elif part.startswith("*"):
            r = p.add_run(part[1:-1])
            r.italic = True
        else:
            r = p.add_run(part)
        if size:
            r.font.size = Pt(size)
    return p


def P(text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, style=None):
    p = doc.add_paragraph(style=style)
    p.alignment = align
    return runs(p, text)


def B(items, numbered=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    for it in items:
        p = doc.add_paragraph(style="List Number" if numbered else "List Bullet")
        p.alignment = align
        runs(p, it)


def H(text, level=1):
    return doc.add_heading(text, level=level)


counter = {"Bảng": 0, "Hình": 0}


def caption(kind, text):
    counter[kind] += 1
    p = doc.add_paragraph(style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = kind == "Bảng"  # caption bảng ở trên, đi cùng bảng
    r = p.add_run(f"{kind} {counter[kind]}. ")
    r.bold = True
    runs(p, text)
    return counter[kind]


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def T(title, header, rows, widths, size=11, bold_rows=(), align_right_from=1):
    """Bảng: caption ở trên, header tô nền, cột số căn phải."""
    caption("Bảng", title)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, w in enumerate(widths):
        t.columns[j].width = Cm(w)
        for row in t.rows:
            row.cells[j].width = Cm(w)
    tblW = t._tbl.tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        t._tbl.tblPr.append(tblW)
    tblW.set(qn("w:type"), "dxa")
    tblW.set(qn("w:w"), str(int(sum(widths) * 567)))
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    t._tbl.tblPr.append(layout)
    for i, row in enumerate([header] + rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            if j >= align_right_from and i > 0 and re.fullmatch(r"[−+\-\d.,% /\[\]<>=pa-z]*", str(val).replace(" ", "")):
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            runs(p, str(val), size=size)
            if i == 0 or (i - 1) in bold_rows:
                for r in p.runs:
                    r.bold = True
            if i == 0:
                shade(c, "E7ECF3")
    for row in t.rows:  # không cắt một dòng sang hai trang
        cs = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(cs)
    if len(rows) <= 12:  # bảng ngắn: giữ cả bảng trên một trang
        for row in t.rows[:-1]:
            for c in row.cells:
                for par in c.paragraphs:
                    par.paragraph_format.keep_with_next = True
    # header lặp lại khi sang trang
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def F(path, width_cm, title):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    return caption("Hình", title)


def field(paragraph, instr):
    r = paragraph.add_run()
    for tag, attr in (("w:fldChar", "begin"), ("w:instrText", None), ("w:fldChar", "separate"),
                      ("w:t", "Nhấn chuột phải → Update Field để cập nhật mục lục."), ("w:fldChar", "end")):
        el = OxmlElement(tag)
        if tag == "w:fldChar":
            el.set(qn("w:fldCharType"), attr)
        elif tag == "w:instrText":
            el.set(qn("xml:space"), "preserve")
            el.text = instr
        else:
            el.text = attr
        r._r.append(el)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def pct(x):
    return f"{x * 100:.1f}%"


# =====================================================================
# Trang bìa
# =====================================================================
for _ in range(3):
    doc.add_paragraph()
P("BÁO CÁO ĐỒ ÁN MÔN HỌC", WD_ALIGN_PARAGRAPH.CENTER).runs[0].bold = True
P("XỬ LÝ NGÔN NGỮ TỰ NHIÊN", WD_ALIGN_PARAGRAPH.CENTER).runs[0].bold = True
doc.add_paragraph()
t = P("KIỂM CHỨNG CÂU TRẢ LỜI CỦA HỆ THỐNG HỎI ĐÁP BẰNG SUY DIỄN NGÔN NGỮ TỰ NHIÊN (NLI)",
      WD_ALIGN_PARAGRAPH.CENTER)
for r in t.runs:
    r.bold, r.font.size = True, Pt(18)
P("Selective QA trên SQuAD 2.0: biết khi nào không nên trả lời", WD_ALIGN_PARAGRAPH.CENTER).runs[0].italic = True
for _ in range(3):
    doc.add_paragraph()
P("**Nhóm thực hiện**", WD_ALIGN_PARAGRAPH.CENTER)
tb = doc.add_table(rows=4, cols=2)
tb.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, (a, b) in enumerate([("MSHV", "Họ và tên"), ("250101046", "Trịnh Tuấn Nam"),
                            ("250101015", "Nguyễn Dương Hải"), ("250101069", "Cao Đức Trí")]):
    for j, v in enumerate((a, b)):
        c = tb.cell(i, j)
        c.width = Cm(4 if j == 0 else 6)
        c.text = ""
        r = c.paragraphs[0].add_run(v)
        r.bold = i == 0
doc.add_paragraph()
P("Giảng viên hướng dẫn: TS. Nguyễn Trọng Chỉnh", WD_ALIGN_PARAGRAPH.CENTER)
for _ in range(4):
    doc.add_paragraph()
P("Tháng 11 năm 2026", WD_ALIGN_PARAGRAPH.CENTER)
page_break()

# Mục lục
p = doc.add_paragraph()
r = p.add_run("MỤC LỤC")
r.bold, r.font.size = True, Pt(16)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
page_break()

# =====================================================================
# Tóm tắt
# =====================================================================
H("Tóm tắt", 1)
P("Hệ thống hỏi đáp trích xuất (extractive QA) luôn chọn ra một đoạn con của văn bản làm câu trả lời, kể cả khi "
  "văn bản không chứa đáp án. Báo cáo này nghiên cứu bài toán **selective QA**: hệ thống được phép từ chối, và "
  "phải từ chối đúng lúc. Ngữ liệu chính là toàn bộ 11 873 câu hỏi của SQuAD 2.0 dev, trong đó một nửa không có "
  "đáp án và được người ra đề cài sẵn một \"đáp án mồi\" trong đoạn văn.")
P("**Phương pháp chính** của đề tài là một hệ thống ba thành phần: (1) reader RoBERTa-base đề xuất câu trả lời; "
  "(2) một verifier NLI DeBERTa-v3-large, được tinh chỉnh thêm trên chính các câu bẫy của SQuAD 2.0 train, kiểm "
  "tra đoạn văn có *kéo theo* câu khẳng định tạo từ (câu hỏi, câu trả lời) hay không; (3) bộ kết hợp C — hồi quy "
  "logistic trên bốn tín hiệu của reader và NLI — cho ra độ tin cậy cuối cùng để quyết định trả lời hay từ chối.")
P("Trên 8 945 câu test, hệ thống chính giảm AURC từ 23.1 (tín hiệu mạnh nhất của reader) xuống **20.3** (−2.8, "
  "khoảng tin cậy 95% [−3.2, −2.4], p < 0.001), giảm 37% số quyết định sai, và với yêu cầu rủi ro ≤ 10% có "
  "bảo đảm thống kê thì trả lời được 42% số câu thay vì 16%. Phân tích trường hợp cho thấy reader và NLI sai ở "
  "những câu khác nhau: khi hai thành phần bất đồng, bộ kết hợp chọn đúng khoảng 72% số câu. Phân tích dữ liệu "
  "giải thích vì sao: câu không đáp án giữ nguyên từ ngữ của câu thật, chỉ đổi một thực thể hay một điều kiện; "
  "reader rơi vào bẫy, NLI có sẵn bị lừa bởi trùng lặp từ vựng, và tinh chỉnh trên câu bẫy giảm một nửa lỗi đó.")
P("**Từ khoá:** selective question answering, natural language inference, SQuAD 2.0, câu không đáp án, "
  "risk–coverage, Learn-then-Test.")

# =====================================================================
# 1. Giới thiệu
# =====================================================================
H("1. Giới thiệu", 1)
H("1.1. Đặt vấn đề", 2)
P("Hỏi đáp đọc hiểu là thành phần lõi của tìm kiếm, trợ lý ảo và các hệ thống RAG: hệ thống lấy về một đoạn văn, "
  "rồi một mô hình đọc hiểu (reader) trích câu trả lời từ đoạn đó. Trong thực tế, đoạn văn không phải lúc nào cũng "
  "chứa đáp án: truy hồi nhầm, câu hỏi có tiền đề sai, hoặc hỏi điều đoạn văn không nhắc tới. Reader trích xuất được "
  "huấn luyện để luôn chỉ ra một đoạn con, nên nó vẫn trả lời; và vì câu trả lời được trích nguyên văn từ nguồn, "
  "người dùng dễ tin. Trong các lĩnh vực như y tế hay pháp lý, một câu trả lời sai mà tự tin đắt hơn nhiều so với "
  "một câu \"không biết\".")
P("Các mô hình mạnh vẫn dễ vỡ trước loại dữ liệu này. Jia và Liang (2017) chỉ cần chèn một câu gây nhiễu vào đoạn "
  "văn là F1 trung bình của 16 mô hình đọc hiểu giảm từ 75% xuống 36%. Khi SQuAD 2.0 bổ sung câu không đáp án, một "
  "hệ thống đạt 86% F1 trên SQuAD 1.1 chỉ còn 66% (Rajpurkar và cộng sự, 2018). Vì vậy mục tiêu của đề tài không "
  "phải là trả lời đúng nhiều hơn, mà là **biết lúc nào nên trả lời**.")
P("Ví dụ thật từ tập test: đoạn văn viết \"…11 officials were indicted…\", câu hỏi là \"How many former city "
  "officials were investigated by the grand jury?\". Thông tin về \"former city officials … investigated\" không có "
  "trong đoạn văn, nhưng reader vẫn trả lời \"11\" với xác suất 0.96.")

H("1.2. Phát biểu bài toán", 2)
P("**Đầu vào:** một đoạn văn *c* (một đoạn Wikipedia) và một câu hỏi *q*; *q* có thể không có đáp án trong *c*.")
P("**Đầu ra:** một câu trả lời *â* — luôn là một đoạn con (span) của *c* — và một độ tin cậy *s* ∈ [0, 1]. Hệ thống "
  "trả lời *â* nếu *s* ≥ τ và từ chối nếu *s* < τ; ngưỡng τ được chọn trên một tập hiệu chỉnh (calib) riêng.")
P("**Chấm một câu.** Câu có đáp án được trả lời là đúng nếu F1 giữa *â* và đáp án chuẩn (gold) ≥ 0.5; trả lời câu "
  "không đáp án luôn là sai; từ chối câu không đáp án là đúng; từ chối câu có đáp án không bị tính sai nhưng làm "
  "giảm coverage. Kết quả còn mạnh hơn khi dùng tiêu chí chặt hơn (EM, F1 ≥ 0.8), xem mục 5.3.")
P("**Đánh giá cả hệ thống.** *Coverage* là tỉ lệ câu được trả lời; *risk* là tỉ lệ sai trong các câu được trả lời. "
  "Quét τ từ cao xuống thấp được đường risk–coverage; **AURC** là diện tích dưới đường này (trung bình risk trên mọi "
  "mức coverage), càng thấp càng tốt và không phụ thuộc việc chọn một ngưỡng cụ thể (Geifman và El-Yaniv, 2017). Bổ "
  "sung: AUROC (khả năng điểm *s* tách câu đúng/sai), SQuAD2-F1 ở ngưỡng chọn trên calib, ECE (độ hiệu chỉnh xác "
  "suất), và rủi ro có bảo đảm theo Learn-then-Test (mục 5.8).")
P("Ví dụ minh hoạ bản chất bài toán. Đoạn văn: \"Jacksonville surrounds the town of Baldwin.\" Với câu hỏi \"What town "
  "is surrounded by Jacksonville?\" (có đáp án Baldwin) và câu hỏi đảo chiều \"What town surrounds Jacksonville?\" "
  "(không có đáp án), reader chọn \"Baldwin\" cho cả hai với cùng xác suất 0.97. Output mong muốn là *s* cao ở câu "
  "thứ nhất và *s* thấp ở câu thứ hai. Như vậy cái cần học không phải là câu trả lời — reader đã có — mà là điểm *s*.")

H("1.3. Câu hỏi nghiên cứu và đóng góp", 2)
B(["**RQ1.** Tín hiệu NLI có giúp từ chối đúng lúc tốt hơn độ tự tin của reader không?",
   "**RQ2.** Kích thước verifier, cách tạo giả thuyết và cách chia đoạn văn ảnh hưởng thế nào? Tinh chỉnh verifier "
   "trên câu bẫy có giúp không?",
   "**RQ3.** Dùng NLI để chọn lại câu trả lời trong top-k có tốt hơn dùng NLI để kiểm chứng không?"])
P("Đóng góp của đề tài không nằm ở một mô hình mới, mà ở việc: (i) phân tích chi tiết dữ liệu SQuAD 2.0 để giải "
  "thích *vì sao* bài toán khó (đáp án mồi, 11 loại edge case, lối tắt phủ định, nhiễu nhãn); (ii) xây dựng và đánh "
  "giá chặt chẽ một hệ thống selective QA kết hợp reader với verifier NLI, kèm phân tích trường hợp khi nào mỗi "
  "thành phần tốt hay xấu; (iii) chỉ ra NLI bị lừa bởi trùng lặp từ vựng và tinh chỉnh trên câu bẫy giảm một nửa "
  "lỗi này; (iv) kiểm tra hệ thống ngoài miền và với ngưỡng có bảo đảm rủi ro.")

H("1.4. Cấu trúc báo cáo", 2)
P("Mục 2 điểm lại các nghiên cứu liên quan. Mục 3 phân tích ngữ liệu. Mục 4 trình bày phương pháp chính và kiến trúc "
  "từng thành phần. Mục 5 trình bày thực nghiệm, phân tích trường hợp, phân tích lỗi, đánh giá ngoài miền và so sánh. "
  "Mục 6 kết luận và nêu hướng phát triển.")

# =====================================================================
# 2. Nghiên cứu liên quan
# =====================================================================
H("2. Nghiên cứu liên quan", 1)
T("Bốn hướng nghiên cứu mà đề tài dựa vào.",
  ["Hướng", "Công trình", "Đề tài dùng lại / làm thêm"],
  [["Câu không đáp án, câu gây nhiễu", "Jia & Liang 2017 (AddSent); Rajpurkar, Jia & Liang 2018 (SQuAD 2.0)",
    "Dùng làm ngữ liệu; phân tích thêm loại bẫy, 11 edge case, lối tắt phủ định"],
   ["Selective QA", "Geifman & El-Yaniv 2017 (risk–coverage); Kamath, Jia & Liang 2020 (bộ hiệu chỉnh, đổi miền)",
    "Dùng thước đo AURC và cách thử ngoài miền; thêm tín hiệu NLI vào bộ kết hợp"],
   ["NLI kiểm chứng câu trả lời", "Chen, Choi & Durrett 2021; McCoy, Pavlick & Linzen 2019 (HANS)",
    "Dùng ý tưởng biến (câu hỏi, câu trả lời) thành giả thuyết; đo NLI bị lừa do trùng lặp từ vựng; tinh chỉnh trên câu bẫy"],
   ["Ngưỡng có bảo đảm rủi ro", "Angelopoulos và cộng sự 2021 (Learn-then-Test)",
    "Áp dụng cho selective QA; kiểm tra bảo đảm còn đúng khi đổi miền không"]],
  [3.4, 5.6, 7.0], size=10.5, align_right_from=9)
P("**Câu không đáp án.** SQuAD 2.0 (Rajpurkar và cộng sự, 2018) bổ sung hơn 50 000 câu hỏi không đáp án do người "
  "viết, dựa trên cùng đoạn văn của SQuAD 1.1, kèm một \"plausible answer\" — đoạn văn bản trông giống đáp án. "
  "AddSent (Jia và Liang, 2017) chèn vào đoạn văn một câu trùng nhiều từ với câu hỏi nhưng đổi thực thể.")
P("**Selective QA.** Geifman và El-Yaniv (2017) đưa ra khung selective classification với đường risk–coverage. "
  "Kamath và cộng sự (2020) áp dụng cho QA: huấn luyện một bộ hiệu chỉnh (calibrator) trên đặc trưng của reader và "
  "thử khi đổi miền. Đề tài dùng lại cách đánh giá này và bổ sung đặc trưng từ NLI.")
P("**NLI để kiểm chứng.** Chen và cộng sự (2021) cho thấy mô hình NLI có thể kiểm chứng dự đoán của hệ thống QA "
  "bằng cách đổi (câu hỏi, câu trả lời) thành một giả thuyết; ghép thô câu hỏi với câu trả lời đã là baseline mạnh. "
  "Hướng dùng NLI để phát hiện nội dung không nhất quán cũng được dùng trong đánh giá tóm tắt (SummaC — Laban và "
  "cộng sự, 2022; AlignScore — Zha và cộng sự, 2023). McCoy và cộng sự (2019) chỉ ra mô hình NLI dựa vào heuristic "
  "trùng lặp từ vựng (bộ HANS); Gururangan và cộng sự (2018) chỉ ra \"annotation artifact\" trong dữ liệu NLI.")
P("**Ngưỡng có bảo đảm.** Learn-then-Test (Angelopoulos và cộng sự, 2021) chọn ngưỡng sao cho rủi ro vượt mức α với "
  "xác suất không quá δ, dựa trên kiểm định giả thuyết đa bội; bảo đảm chỉ đúng khi dữ liệu mới cùng phân phối.")

# =====================================================================
# 3. Ngữ liệu
# =====================================================================
H("3. Ngữ liệu", 1)
H("3.1. SQuAD 2.0 và cách chia dữ liệu", 2)
P("Đề tài dùng **toàn bộ SQuAD 2.0 dev** (vì test chính thức không công khai): 11 873 câu hỏi trên 1 204 đoạn văn "
  "của 35 bài Wikipedia, 50.1% không có đáp án. Mỗi câu có đáp án thường có 3–5 đáp án chuẩn do nhiều người gán độc "
  "lập. Dev được chia cố định bằng hash của id câu hỏi thành hai phần. Reader và verifier tinh chỉnh chỉ học từ "
  "SQuAD 2.0 **train**, không mô hình nào thấy dev.")
T("Chia dữ liệu. Mọi lựa chọn (cách chia đoạn, λ, ngưỡng τ, trọng số của C) làm trên calib; test chỉ để báo cáo.",
  ["Tập", "Số câu", "% không đáp án", "Dùng để"],
  [["calib (25%)", "2 928", "50.4", "chọn cấu hình, học bộ kết hợp C, chọn ngưỡng τ"],
   ["test (75%)", "8 945", "50.0", "chỉ để báo cáo (4 469 câu không ĐA, 4 476 câu có ĐA)"]],
  [2.6, 2.0, 2.8, 8.6])

H("3.2. Câu không đáp án trông giống hệt câu có đáp án", 2)
P("63% câu hỏi bắt đầu bằng \"what\"; tỉ lệ không đáp án gần như đều giữa các từ để hỏi (45–54%), trừ \"which\" "
  "(36%). Các đặc trưng bề mặt khác cũng gần như trùng nhau giữa hai nhóm (Bảng 3): dấu hiệu bề mặt duy nhất là "
  "từ phủ định, và gần như mọi câu không đáp án đều có đáp án mồi nằm ngay trong đoạn.")
T("So sánh câu có và không có đáp án (trung vị với độ dài; overlap = tỉ lệ từ nội dung của câu hỏi có trong đoạn).",
  ["Đặc trưng", "Có ĐA", "Không ĐA"],
  [["Overlap câu hỏi – đoạn văn", "0.69", "0.66"], ["Độ dài câu hỏi (từ)", "10", "9"],
   ["Độ dài đoạn văn (từ)", "116", "115"], ["Có từ phủ định", "2.7%", "13.2%"],
   ["Có đáp án mồi trong đoạn", "–", "99.7%"]], [8, 3.5, 3.5])
P("Người ra đề tạo câu không đáp án bằng cách sửa nhẹ một câu có đáp án. Ví dụ trên cùng một đoạn văn về kết cục "
  "chiến tranh Pháp–Anh: \"What territory was ceded to Britain?\" (có đáp án); \"What territory wasn't ceded to "
  "Britain?\" (thêm phủ định); \"What territory was ceded to France?\" (đổi thực thể); \"What was the significance of "
  "British loss?\" (trái nghĩa). Hệ quả với reader:")
B(["**67%** câu không đáp án có top-1 của reader trùng đúng đáp án mồi (3 004 / 4 469 câu không ĐA của test).",
   "Reader vẫn có tín hiệu \"null\" mạnh: **82%** câu không đáp án nó tự từ chối được (margin < 0; 3 665 / 4 469). "
   "Phần còn lại — khoảng 1/6 — là nơi cần một bộ kiểm chứng.",
   "Ở câu có đáp án, top-1 của reader đã đúng **93.3%**; thêm 4 ứng viên chỉ lên 97.6%. Chỉ 195 câu (4.4%) có đáp án "
   "đúng ở hạng 2–5 — đó là trần của việc chọn lại ứng viên. Trọng tâm bài toán vì vậy là *quyết định trả lời hay "
   "từ chối*, không phải chọn span."])

H("3.3. Câu không đáp án được tạo ra như thế nào", 2)
P("Nhóm gán nhãn tay 100 câu không đáp án ngẫu nhiên từ test theo 7 loại của Rajpurkar và cộng sự (2018), sau đó "
  "mở rộng ra toàn bộ 4 469 câu bằng một luật đơn giản (so câu hỏi với câu chứa đáp án mồi). Luật chỉ khớp nhãn tay "
  "ở 54% số câu nên Bảng 4 chỉ nên đọc như xu hướng.")
T("Loại bẫy trên 4 469 câu không đáp án của test (gán bằng luật). \"Trả lời\" = trả lời sai ở ngưỡng chọn trên "
  "calib; NLI = nli-large chưa tinh chỉnh.",
  ["Loại", "n", "%", "P_entail TB", "B2 trả lời", "C trả lời"],
  [["ANT · có từ trái nghĩa", "131", "2.9", "0.05", "3.1%", "0.0%"],
   ["NEG · khác biệt phủ định", "857", "19.2", "0.21", "6.2%", "4.8%"],
   ["ENT · thực thể / số lạ", "1 564", "35.0", "0.22", "12.5%", "8.4%"],
   ["OTHER · điều kiện, loại trừ, khác", "1 917", "42.9", "0.31", "19.6%", "16.3%"]],
  [5.6, 1.6, 1.4, 2.4, 2.4, 2.4])
P("Câu bị sửa *từ ngữ* (trái nghĩa, phủ định) thì NLI phát hiện tốt; câu giữ nguyên từ nhưng đổi *ý nghĩa* (điều "
  "kiện, phạm vi) là khó nhất. Trong mẫu gán tay còn có 3% câu \"không đáp án\" thực ra có đáp án — lỗi nhãn của "
  "chính SQuAD 2.0 (ví dụ \"What type of reaction produces oxygen in plane cabins?\", đoạn văn có \"…produced by the "
  "exothermic reaction\"). Nhãn tay do nhóm cùng gán, chưa đo độ đồng thuận giữa người gán.")

H("3.4. Edge case và lối tắt phủ định", 2)
P("Nhóm định nghĩa 11 loại edge case, mỗi loại phát hiện tự động (`qaverify/edge.py`) và đếm trên 8 945 câu test. "
  "Bảng 5 liệt kê các loại làm reader sai nhiều hơn mức chung (\"sai thêm\" = tỉ lệ quyết định sai của B2 trên nhóm "
  "trừ mức chung của các câu cùng loại; mức chung: câu có ĐA 17.3%, câu không ĐA 14.0%).")
T("Edge case làm reader (B2) sai nhiều hơn mức chung.",
  ["Edge case", "% nhóm", "B2 sai thêm (điểm %)"],
  [["Câu hỏi phủ định, có ĐA", "2.8", "+13.1"], ["Đáp án chuẩn không thống nhất (F1 giữa hai gold < 0.5)", "19.7", "+9.7"],
   ["Câu hỏi lỗi, thiếu từ để hỏi", "2.7", "+7.8"], ["Không đổi được thành câu khẳng định", "9.9", "+4.4"],
   ["Mọi từ của câu hỏi có trong đoạn", "13.3", "+4.2"], ["Đáp án lặp lại trong đoạn", "12.1", "+3.7"],
   ["Cặp gần giống, nhãn ngược", "28.3", "+2.2"], ["Câu hỏi phủ định, không ĐA", "13.1", "−10.9"]],
  [9.5, 2.5, 4.0])
P("Dòng cuối cho thấy một **lối tắt trong dữ liệu**: vì người ra đề hay thêm phủ định để tạo câu không đáp án (phủ "
  "định có ở 13.2% câu không ĐA nhưng chỉ 2.7% câu có ĐA), reader học luôn tương quan \"có phủ định thì không có đáp "
  "án\" — một dạng annotation artifact (Gururangan và cộng sự, 2018).")
T("Lối tắt phủ định (test). \"Đúng\" = trả lời đúng câu có ĐA hoặc từ chối câu không ĐA, ở ngưỡng chọn trên calib; "
  "C dùng nli-large-qa.",
  ["Nhóm", "n", "Top-1 đúng", "B2 đúng", "C đúng"],
  [["Phủ định, không ĐA", "587", "–", "96.9", "97.8"], ["Mọi câu không ĐA", "4 469", "–", "86.0", "92.1"],
   ["Phủ định, có ĐA", "125", "90.4", "69.6", "79.2"], ["Mọi câu có ĐA", "4 476", "93.3", "82.7", "86.4"]],
  [5.5, 2.2, 2.8, 2.6, 2.6])
P("Reader tìm đúng span ở 90% câu phủ định có đáp án nhưng chỉ 70% được trả lời đúng. NLI kiểm tra nội dung thay vì "
  "dấu hiệu bề mặt nên thu hẹp khoảng cách từ 13 xuống 7 điểm.")

H("3.5. Nhiễu nhãn và giới hạn của thước đo", 2)
B(["**Đáp án chuẩn không thống nhất:** 19.7% câu có ĐA có hai đáp án chuẩn lệch nhau (F1 < 0.5), ví dụ \"by 800 CE\" "
   "và \"late antiquity\"; có câu một người gán sai (\"composite number\" và \"primes\"). Nhóm này chiếm 34% số câu "
   "có ĐA mà hệ thống chính trả lời sai.",
   "**Cùng nghĩa, khác chữ:** hệ thống trả lời \"Ogród Saski\", đáp án chuẩn là \"Saxon Garden\" — cùng một địa "
   "điểm (tên Ba Lan / tên Anh) nhưng bị chấm sai.",
   "**Nhãn \"không đáp án\" sai:** cùng đoạn văn, \"What was the Song dynasty's capital?\" có đáp án Hangzhou nhưng "
   "\"Where was the Song dynasty's capital?\" bị gán không đáp án.",
   "**Lỗi công cụ của nhóm:** bộ tách câu cắt sau từ viết tắt (\"Frederick W. | Mote\", \"St. | Lawrence\"), nên khi "
   "chia đoạn theo câu, premise có thể thiếu đáp án."])
P("Vì vậy một phần \"lỗi\" là giới hạn của nhãn và thước đo: kể cả hệ thống hoàn hảo cũng không đạt 100%.")

H("3.6. Ngữ liệu ngoài miền", 2)
P("Để kiểm tra khả năng khái quát, đề tài dùng thêm ba bộ, áp dụng nguyên xi mọi thứ học trên calib SQuAD (theo "
  "thiết lập của Kamath và cộng sự, 2020): **AddSent** (2 560 câu SQuAD có chèn câu gây nhiễu), **Natural Questions** "
  "và **NewsQA** (mỗi bộ 2 000 câu từ MRQA). Top-1 của reader đúng 77% trên AddSent, 67% trên NQ và NewsQA (so với "
  "93% trên SQuAD). Lưu ý: các bộ này đều không có câu không đáp án, nên ở đây AURC đo việc phát hiện câu trả lời "
  "sai, không đo việc nhận ra câu không có đáp án.")

# =====================================================================
# 4. Phương pháp
# =====================================================================
H("4. Phương pháp", 1)
H("4.1. Hệ thống đề xuất (phương pháp chính)", 2)
P("Phân tích dữ liệu ở mục 3 dẫn trực tiếp tới thiết kế: (1) reader hiếm khi chọn sai span nên trọng tâm là độ tin "
  "cậy để từ chối; (2) câu bẫy giống câu thật về bề mặt nên cần kiểm tra ngữ nghĩa — đoạn văn có *kéo theo* câu trả "
  "lời không — đúng định nghĩa của bài toán NLI; (3) reader đã tự từ chối được 82% câu không đáp án nên NLI nên "
  "*bổ sung* chứ không thay thế reader; (4) NLI học trên MNLI chưa từng thấy loại bẫy giữ nguyên từ ngữ này nên cần "
  "tinh chỉnh trên câu bẫy của SQuAD 2.0 train.")
P("Từ đó, **phương pháp chính** của đề tài (gọi tắt là **C**, hoặc C-large-qa khi cần nói rõ verifier) gồm ba thành "
  "phần (Hình 1):")
B(["**Reader** RoBERTa-base đã học SQuAD 2.0 train đề xuất câu trả lời top-1 *â* cùng hai tín hiệu: xác suất "
   "P_reader và margin so với lựa chọn \"không có đáp án\" (null).",
   "**Verifier NLI** DeBERTa-v3-large, tinh chỉnh thêm trên 60 000 cặp lấy từ SQuAD 2.0 train (nli-large-qa), nhận "
   "premise là đoạn văn và hypothesis là câu khẳng định h(q, â), trả về P_entail và P_contra.",
   "**Bộ kết hợp C:** hồi quy logistic trên [P_reader, margin, P_entail, P_contra], học trên calib, cho ra *s* là "
   "ước lượng xác suất câu trả lời đúng. Hệ thống trả lời nếu *s* ≥ τ."], numbered=True)
F(HERE / "fig_pipeline.png", 15.5, "Kiến trúc hệ thống đề xuất. Câu trả lời luôn là top-1 của reader; NLI và bộ "
  "kết hợp chỉ quyết định trả lời hay từ chối.")
P("Các phương pháp khác trong báo cáo đóng vai **baseline** hoặc **ablation** để trả lời các câu hỏi nghiên cứu, "
  "không phải phương pháp thay thế (mục 4.7). Lý do chọn C thay vì các biến thể khác được tổng hợp ở mục 5.9.")

H("4.2. Kiến trúc reader", 2)
P("Reader là **RoBERTa-base** (Liu và cộng sự, 2019) do deepset tinh chỉnh trên SQuAD 2.0 train "
  "(`deepset/roberta-base-squad2`); nhóm giữ nguyên, không huấn luyện thêm. RoBERTa có cùng kiến trúc với BERT — "
  "một chồng Transformer encoder — nhưng được tiền huấn luyện lâu hơn trên nhiều dữ liệu hơn, chỉ với mục tiêu che "
  "từ (masked language modeling) động và bỏ mục tiêu dự đoán câu tiếp theo (Hình 2).")
F(HERE / "fig_reader.png", 15.5, "Kiến trúc reader trích xuất (RoBERTa-base + đầu dự đoán vị trí bắt đầu/kết thúc).")
B(["**Đầu vào:** `<s> câu hỏi </s></s> đoạn văn </s>`, tối đa 384 token (BPE, từ vựng 50 265). Đoạn văn dài được "
   "chia cửa sổ trượt với bước chồng 128 token.",
   "**Bộ mã hoá:** 12 lớp Transformer, chiều ẩn 768, 12 head self-attention, tầng FFN 3 072 chiều, tổng khoảng 125 "
   "triệu tham số. Mỗi token của câu hỏi và đoạn văn chú ý lẫn nhau ở mọi lớp.",
   "**Đầu QA:** một lớp tuyến tính 768 → 2 cho mỗi token ra hai logit: *sᵢ* (token *i* là điểm bắt đầu) và *eᵢ* "
   "(token *i* là điểm kết thúc).",
   "**Điểm span** (i, j) = *sᵢ* + *eⱼ* với i ≤ j, độ dài ≤ 30 token, chỉ xét token thuộc đoạn văn; xét 20 vị trí bắt "
   "đầu và 20 vị trí kết thúc tốt nhất, gộp các span trùng chữ, giữ **top-5**.",
   "**Điểm null** = *s₀* + *e₀* tại token `<s>`: mô hình được huấn luyện để trỏ vào `<s>` khi câu không có đáp án. "
   "Với đoạn văn dài nhiều cửa sổ, lấy điểm null nhỏ nhất."])
P("Hai tín hiệu của reader dùng trong hệ thống: **P_reader** là xác suất softmax trên {null, 5 span} — nhờ đưa null "
  "vào mẫu số nên so sánh được giữa các câu; **margin** = điểm span tốt nhất − điểm null, dương khi reader nghiêng về "
  "có đáp án. Margin chính là baseline B2, tín hiệu mạnh nhất của reader.")

H("4.3. Kiến trúc verifier NLI", 2)
P("NLI (suy diễn ngôn ngữ tự nhiên) nhận một cặp **premise** P (tiền đề) và **hypothesis** H (giả thuyết) và phân loại "
  "ba nhãn: *kéo theo* (P đúng thì H chắc chắn đúng), *mâu thuẫn* và *trung lập*. Kiểm chứng câu trả lời QA chính là "
  "một bài toán NLI: đoạn văn có kéo theo khẳng định \"*â* là câu trả lời của *q*\" hay không.")
P("Verifier là họ mô hình **DeBERTa-v3** (He và cộng sự, 2021; 2023) dùng dưới dạng **cross-encoder**: premise và "
  "hypothesis được ghép thành một chuỗi và đọc chung, nên mỗi từ của giả thuyết chú ý trực tiếp tới từng từ của "
  "đoạn văn — khác với bi-encoder mã hoá riêng hai câu rồi so vector (Hình 3).")
F(HERE / "fig_nli.png", 15.5, "Kiến trúc verifier NLI (DeBERTa-v3 cross-encoder, đầu phân loại 3 lớp).")
B(["**Đầu vào:** `[CLS] premise [SEP] hypothesis [SEP]`, tối đa 512 token; khi quá dài chỉ cắt premise.",
   "**Disentangled attention:** mỗi token có hai vector riêng cho *nội dung* và *vị trí tương đối*; điểm chú ý là "
   "tổng ba thành phần nội dung↔nội dung, nội dung↔vị trí, vị trí↔nội dung. Điều này giúp mô hình nhạy với thứ tự và "
   "vai trò của từ — quan trọng với các cặp như \"Jacksonville surrounds Baldwin\" và \"Baldwin surrounds "
   "Jacksonville\".",
   "**Tiền huấn luyện v3:** kiểu ELECTRA (replaced token detection: một generator nhỏ thay từ, discriminator phát hiện "
   "từ bị thay) với gradient-disentangled embedding sharing; từ vựng SentencePiece 128K.",
   "**Đầu phân loại:** pooler trên `[CLS]` → lớp tuyến tính → softmax 3 lớp. Hệ thống dùng P_entail và P_contra."])
T("Các verifier dùng trong đề tài (checkpoint công khai trên Hugging Face, cùng kiến trúc DeBERTa-v3).",
  ["Ký hiệu", "Checkpoint", "Lớp × chiều", "Tham số", "Dữ liệu NLI"],
  [["nli-xs", "cross-encoder/nli-deberta-v3-xsmall", "12 × 384", "71M", "SNLI + MNLI"],
   ["nli-base", "cross-encoder/nli-deberta-v3-base", "12 × 768", "184M", "SNLI + MNLI"],
   ["nli-large", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", "24 × 1 024", "435M",
    "MNLI, FEVER, ANLI, LingNLI, WANLI"],
   ["nli-base-qa, nli-large-qa", "tinh chỉnh thêm từ nli-base / nli-large (mục 4.5)", "như trên", "như trên",
    "+ 60k cặp SQuAD 2.0 train"]],
  [3.0, 5.6, 2.2, 1.6, 3.6], size=10, align_right_from=9)
P("Số tham số lớn một phần vì bảng embedding 128K từ (ví dụ base: 86M ở thân mô hình + 98M ở embedding).")

H("4.4. Biến bài toán QA thành NLI", 2)
P("**Hypothesis.** So sánh hai cách: *concat* ghép thô \"q â\" (Chen và cộng sự, 2021), và *template* dùng 7 luật "
  "biểu thức chính quy thay từ để hỏi bằng câu trả lời để tạo câu khẳng định, ví dụ \"When did the war end?\" + "
  "\"1945\" → \"the war end in 1945\"; \"How many people live in X?\" + \"500\" → \"500 people live in X\". Câu không "
  "khớp luật nào thì quay về concat (9.9% số câu). Template đôi khi sai ngữ pháp (động từ không chia lại) nhưng NLI "
  "chịu được. Nhóm cũng thử viết lại giả thuyết bằng LLM (Qwen2.5-1.5B) trên mẫu 2 000 câu: không tốt hơn template "
  "nên bỏ.")
P("**Premise.** Đoạn văn được đưa vào theo ba cách: cả đoạn (*full*), từng câu (*sent*), hoặc cửa sổ trượt 3 câu "
  "(*win3*); với sent và win3 lấy P_entail lớn nhất qua các mảnh, và P_contra của chính mảnh đó. Cách chia được chọn "
  "trên calib cho từng verifier; hệ thống chính dùng **template + full**.")

H("4.5. Tinh chỉnh verifier trên câu bẫy", 2)
P("NLI học trên MNLI chưa từng thấy loại câu bẫy giữ nguyên từ ngữ của SQuAD 2.0. Nhóm tạo **60 000 cặp từ SQuAD 2.0 "
  "train** (không dùng dev), premise là câu hoặc cửa sổ 3 câu chứa span (giống lúc suy luận), hypothesis = "
  "template(q, span):")
B(["20 000 cặp **dương**: câu hỏi có đáp án + đáp án chuẩn → *kéo theo*;",
   "20 000 cặp **bẫy**: câu hỏi không đáp án + đáp án mồi (plausible answer) → *trung lập* (không kéo theo);",
   "20 000 cặp **sai**: câu hỏi có đáp án + đáp án của một câu hỏi *khác* cùng đoạn (một span thật nhưng không phải "
   "đáp án) → *trung lập*."])
P("Giữ nguyên đầu 3 lớp của checkpoint gốc để P_entail và P_contra giữ nghĩa cũ. Huấn luyện 1 epoch, AdamW, learning "
  "rate 2·10⁻⁵, warmup 6%, weight decay 0.01, độ dài tối đa 256; large dùng batch 8 × tích luỹ 2 bước. Phải ép fp32 "
  "vì checkpoint fp16 làm hỏng huấn luyện. 3% số cặp được giữ lại để kiểm tra (Bảng 8).")
T("Độ chính xác của nli-large trên 1 800 cặp giữ lại, trước và sau tinh chỉnh.",
  ["Loại cặp", "Trước", "Sau"],
  [["Dương (đáp án đúng → kéo theo)", "80.7%", "91.6%"], ["Bẫy (đáp án mồi → không kéo theo)", "88.3%", "94.3%"],
   ["Sai (đáp án câu khác → không kéo theo)", "75.0%", "95.3%"]], [9, 3, 3])
P("Nhóm thử thêm hai biến thể dữ liệu: *qa2* thêm 20 000 mẫu âm đổi thực thể, và *qa3* thêm 10 000 cặp câu hỏi gần "
  "giống tự nhiên (cùng đoạn, trùng ≥ 60% từ, một câu có và một câu không đáp án). Kết quả ở mục 5.4.")

H("4.6. Bộ kết hợp C và chọn ngưỡng", 2)
P("Bộ kết hợp là hồi quy logistic trên bốn đặc trưng của câu trả lời top-1:")
p = P("s = σ(w₁·P_reader + w₂·margin + w₃·P_entail + w₄·P_contra + b)", WD_ALIGN_PARAGRAPH.CENTER)
p.runs[0].italic = True
P("với nhãn huấn luyện là câu trả lời top-1 có đúng hay không (F1 ≥ 0.5; câu không đáp án luôn là 0), học trên 2 928 "
  f"câu calib. Với nli-large-qa, trọng số học được là P_reader {case['combo_coef']['P_reader']:.2f}, margin "
  f"{case['combo_coef']['margin']:.2f} (margin có biên độ khoảng −20 đến +15 nên đóng góp tương đương), P_entail "
  f"{case['combo_coef']['P_entail']:.2f}, P_contra ≈ 0. Vì được học để dự đoán xác suất đúng, *s* được hiệu chỉnh tốt "
  "(ECE 1.3, so với 6.8 của P_entail đã tinh chỉnh, 15.0 của P_entail chưa tinh chỉnh và 11.0 của xác suất reader) "
  "nên dùng trực tiếp để đặt ngưỡng.")
P("**Ngưỡng.** (a) Ngưỡng τ tối đa SQuAD2-F1 trên calib, dùng cho các bảng quyết định. (b) Ngưỡng có bảo đảm rủi ro "
  "theo **Learn-then-Test**: với mỗi ngưỡng trên một lưới 100 mức coverage cố định, kiểm định giả thuyết \"rủi ro > "
  "α\" bằng p-value nhị thức chính xác trên calib, hiệu chỉnh Bonferroni, chọn ngưỡng có coverage lớn nhất trong các "
  "ngưỡng bác bỏ được; bảo đảm P(rủi ro thật > α) ≤ δ = 0.1.")

H("4.7. Các phương pháp so sánh", 2)
T("Baseline và ablation. Cả B1, B2, V, C đều trả lời bằng top-1 của reader; chỉ R chọn lại câu trả lời.",
  ["Ký hiệu", "Vai trò", "Câu trả lời", "Độ tin cậy"],
  [["B1", "baseline", "top-1 reader", "P_reader"],
   ["B2", "baseline mạnh", "top-1 reader", "margin (span so với null)"],
   ["V", "ablation: bỏ reader", "top-1 reader", "P_entail"],
   ["R", "ablation: NLI chọn lại đáp án", "argmax trong top-5 của λ·P_reader + (1−λ)·P_entail", "cùng công thức"],
   ["**C**", "**phương pháp chính**", "top-1 reader", "hồi quy logistic 4 đặc trưng"]],
  [1.6, 4.0, 5.6, 4.8], size=10.5, align_right_from=9)
P("λ của R chọn trên calib (lưới 0–1, bước 0.1). Biến thể RC (R chọn đáp án, rồi hồi quy logistic cho độ tin cậy) "
  "chỉ hơn C 0.16 điểm AURC nên không dùng làm phương pháp chính.")

# =====================================================================
# 5. Thực nghiệm
# =====================================================================
H("5. Thực nghiệm và đánh giá", 1)
H("5.1. Thiết lập", 2)
B(["Reader chạy trên toàn bộ 11 873 câu; mỗi verifier chấm 11 873 × 5 ứng viên × 2 kiểu giả thuyết × 3 cách chia "
   "đoạn (khoảng 356 000 cặp mỗi verifier). Chạy trên Google Colab GPU T4; phân tích trên CPU.",
   "Mọi lựa chọn (cách chia đoạn, λ, ngưỡng, trọng số C) làm trên calib; báo cáo trên test 8 945 câu.",
   "Kiểm định: paired bootstrap 1 000 lần trên test cho hiệu AURC; bootstrap theo đoạn văn và theo bài để tính đến "
   "việc câu hỏi cùng đoạn không độc lập; sign test qua 35 bài.",
   "Số liệu AURC, AUROC, F1 nhân 100."])

H("5.2. Kết quả chính (RQ1)", 2)
T("Kết quả trên test. V, R, C dùng nli-large-qa (template, full). Δ = AURC − AURC(B2), khoảng tin cậy 95% bằng "
  "paired bootstrap.",
  ["Phương pháp", "AURC ↓", "AUROC ↑", "SQuAD2-F1 ↑", "Δ so với B2", "p"],
  [["B1 · xác suất reader", "25.8", "89.9", "82.9", "+2.7", "<0.001"],
   ["B2 · margin reader", "23.1", "92.5", "83.6", "–", "–"],
   ["V · chỉ NLI", "20.6", "95.8", "87.5", "−2.5 [−2.9, −2.0]", "<0.001"],
   ["R · NLI chọn lại đáp án", "20.7", "95.6", "88.2", "−2.4 [−2.9, −1.9]", "<0.001"],
   ["**C · kết hợp (chính)**", "**20.3**", "**96.2**", "**88.5**", "**−2.8 [−3.2, −2.4]**", "<0.001"]],
  [4.6, 1.8, 1.9, 2.3, 3.6, 1.6], size=10.5, bold_rows=(4,))
P("B2 mạnh hơn B1 rõ rệt nên là baseline cần vượt. Hệ thống chính giảm AURC 2.8 điểm so với B2, đồng thời tăng "
  "SQuAD2-F1 từ 83.6 lên 88.5. Bảng 11 cho thấy lợi ích của việc kết hợp không phụ thuộc vào một verifier cụ thể: "
  "C tốt hơn B2 với **mọi** verifier, kể cả nli-xs 71M tham số, trong khi V và R với verifier nhỏ còn kém B2.")
T("AURC theo verifier (B2 = 23.1). Cách chia đoạn chọn trên calib cho từng verifier.",
  ["Verifier", "V", "R", "C", "C − B2"],
  [["nli-xs (71M)", "29.7", "24.6", "22.6", "−0.5"], ["nli-base (184M)", "29.5", "24.7", "22.5", "−0.6"],
   ["nli-base-qa (184M, tinh chỉnh)", "22.6", "22.1", "21.2", "−1.8"], ["nli-large (435M)", "23.4", "22.3", "21.4", "−1.7"],
   ["nli-large-qa (435M, tinh chỉnh)", "20.6", "20.7", "**20.3**", "**−2.8**"]], [6.2, 2.2, 2.2, 2.2, 2.6])
F(HERE / "fig_risk_coverage.png", 13.5, "Đường risk–coverage trên test (V, R, C dùng nli-large-qa). Càng thấp càng tốt.")

P("Ở ngưỡng chọn trên calib, B2 vẫn trả lời 14.0% câu không đáp án; hệ thống chính chỉ còn 7.9%, đồng thời trả lời "
  "nhiều câu có đáp án hơn — tức là từ chối *đúng chỗ* hơn, không phải từ chối nhiều hơn. Lợi ích lớn nhất ở vùng "
  "coverage thấp: C giảm risk 4.3 điểm % tại coverage 20% và 5.9 điểm % tại coverage 40% so với B2; ở coverage ≥ 80% "
  "các phương pháp gần như bằng nhau vì lúc đó phải trả lời cả các câu khó. Điều này phù hợp với ứng dụng cần độ chính xác cao.")

H("5.3. Độ vững của kết quả", 2)
P("Các kiểm tra sau làm trên chính hệ thống chính (C với nli-large-qa, C − B2 = −2.77).")
B(["**Theo bài:** C tốt hơn B2 ở 34/35 bài Wikipedia (sign test p < 0.0001).",
   "**Bootstrap theo đoạn / theo bài** thay vì theo câu (câu hỏi cùng đoạn không độc lập): khoảng tin cậy 95% của "
   "C − B2 là [−3.20, −2.41] và [−3.33, −2.20], vẫn xa 0.",
   "**Tiêu chí đúng chặt hơn:** C − B2 = −4.0 với EM và −3.3 với F1 ≥ 0.8 — còn lớn hơn với F1 ≥ 0.5.",
   "**Ít dữ liệu calib:** học C chỉ với 50 câu calib đã giảm 1.8 điểm; 100 câu giảm 2.4; 500 câu giảm 2.66, gần "
   "bằng khi dùng đủ 2 928 câu (−2.77).",
   "**Seed:** tinh chỉnh với 3 seed khác nhau (bản base), AURC của C lệch ≤ 0.1 (Bảng 15)."])
T("Bỏ từng đặc trưng của C và học lại trên calib (hệ thống chính, nli-large-qa).",
  ["Đặc trưng của C", "AURC ↓", "Thay đổi"],
  [["Đủ 4 đặc trưng", "20.29", "–"], ["Bỏ P_entail", "23.04", "+2.75"], ["Bỏ margin", "20.71", "+0.42"],
   ["Bỏ P_reader", "20.48", "+0.19"], ["Bỏ P_contra", "20.32", "+0.03"], ["Chỉ margin + P_entail", "20.48", "+0.19"],
   ["Chỉ margin (≈ B2)", "23.09", "+2.80"]], [7, 3, 3])
P("Với verifier tinh chỉnh, P_entail là đặc trưng quan trọng nhất (bỏ đi AURC tăng 2.75), margin đứng thứ hai; chỉ "
  "margin + P_entail đã đạt gần hết mức cải thiện, P_contra gần như không đóng góp. (Với nli-large chưa tinh chỉnh, "
  "thứ tự ngược lại: margin quan trọng nhất, bỏ đi tăng 1.0, P_entail tăng 0.45.) Điều này khớp với phân tích "
  "trường hợp ở mục 5.5: NLI càng tốt thì bộ kết hợp càng dựa vào NLI.")

H("5.4. Ảnh hưởng của verifier (RQ2) và của việc chọn lại đáp án (RQ3)", 2)
T("V (chỉ NLI), AURC theo kiểu giả thuyết.", ["Verifier · cách chia", "concat", "template"],
  [["xs · sent", "34.0", "29.7"], ["base · sent", "38.2", "29.5"], ["large · win3", "23.6", "23.4"]], [6, 3, 3])
P("Template tốt hơn concat ở mọi kích thước, rõ nhất ở mô hình nhỏ (5–9 điểm); chia đoạn nhỏ giúp verifier nhỏ. "
  "V cải thiện mạnh khi tăng kích thước (29.5 → 23.4), nhưng C gần như không đổi: ngay cả verifier nhỏ cũng bổ sung "
  "được cho reader khi kết hợp.")
T("Tinh chỉnh verifier. AURC trên test; \"C trả lời câu không ĐA\" ở ngưỡng chọn trên calib.",
  ["Verifier", "Tinh chỉnh", "V ↓", "C ↓", "C − B2", "C trả lời câu không ĐA"],
  [["nli-base", "không", "29.5", "22.5", "−0.6", "12.6%"], ["nli-base-qa", "60k", "22.6", "21.2", "−1.8", "9.2%"],
   ["nli-base-qa2", "60k + 20k đổi thực thể", "22.7", "21.2", "−1.9", "10.0%"],
   ["nli-large", "không", "23.4", "21.4", "−1.7", "10.9%"], ["**nli-large-qa**", "60k", "**20.6**", "**20.3**", "**−2.8**", "**7.9%**"]],
  [3.2, 4.2, 1.6, 1.6, 1.8, 3.6], size=10.5)
B(["Cùng kích thước base, tinh chỉnh tốt hơn rõ ở mọi phương pháp (V −6.9, R −2.7, C −1.3); base tinh chỉnh bằng "
   "large có sẵn khi kết hợp (C −0.1, p = 0.34).",
   "Tinh chỉnh large còn tốt hơn nữa (so với large gốc: C −1.0, V −2.8; p < 0.001) — lợi ích của tinh chỉnh và của "
   "kích thước **cộng dồn**. Với nli-large-qa, lần đầu chỉ dùng NLI (V) đã thắng reader: V − B2 = −2.5.",
   "Thêm mẫu âm đổi thực thể (qa2) không đổi AURC (C −0.01, p = 0.88): bẫy trùng lặp bị chấp nhận giảm 28% → 20%, "
   "nhưng đáp án đúng được chấp nhận cũng giảm 90.7% → 87.1% — mô hình chỉ dịch ngưỡng. Bài học: mẫu âm khó cần đi "
   "kèm mẫu dương khó.",
   "Thêm cặp câu gần giống (qa3) giúp V khoảng 0.25 điểm (cùng hướng ở 3 seed) nhưng không giúp C (Bảng 15)."])
T("Ba seed (42 / 14 / 15). Bẫy trùng lặp = câu không ĐA có overlap = 1, setting template|win3.",
  ["Verifier", "V ↓", "C ↓", "Chấp nhận bẫy trùng lặp"],
  [["nli-base-qa", "22.6 / 22.5 / 22.5", "21.2 / 21.2 / 21.2", "23.8 – 27.9%"],
   ["nli-base-qa3", "22.3 / 22.4 / 22.2", "21.1 / 21.2 / 21.1", "25.5 – 28.9%"],
   ["qa3 − qa (kiểm định cặp)", "−0.27 / −0.15 / −0.37", "−0.10 / −0.03 / −0.10", "không giảm"]],
  [4.2, 4.0, 4.0, 3.8], size=10.5)
P("**RQ3 — chọn lại đáp án.** R chỉ tốt hơn B2 khi verifier đủ mạnh: với nli-xs và nli-base, R kém B2 (+1.6, +1.7; "
  "p < 0.001); với nli-large, R tốt hơn (−0.8, p = 0.002), sửa đúng 44 câu và làm sai 24 câu, trong khi trần là 195 "
  "câu. Nguyên nhân: NLI vẫn chấp nhận 68% top-1 sai ở câu có đáp án (P_entail trung bình 0.67) vì span sai thường "
  "chồng lấn hoặc nằm cạnh span đúng. NLI hữu ích cho việc *từ chối* hơn là cho việc *chọn span*.")

H("5.5. Phân tích trường hợp: khi nào reader, NLI và bộ kết hợp tốt hay xấu", 2)
P("Phần này trả lời trực tiếp câu hỏi: trên từng câu, reader đúng hay sai, NLI đúng hay sai, và bộ kết hợp xử lý ra "
  "sao. Mỗi thành phần được xem như một hệ thống ra **quyết định** ở ngưỡng tối ưu riêng chọn trên calib: *reader* = "
  "B2 (margin), *NLI* = V (P_entail của nli-large-qa), *kết hợp* = C. Một quyết định là **đúng** nếu trả lời đúng câu "
  "có ĐA hoặc từ chối câu không ĐA; **sai** nếu trả lời câu không ĐA, trả lời span sai, hoặc từ chối câu có ĐA. Cả "
  "ba dùng cùng câu trả lời top-1 nên chỉ khác nhau ở việc trả lời hay từ chối. Script: `scripts/case_analysis.py`.")
ov = case["overall"]
P(f"Tỉ lệ quyết định đúng trên 8 945 câu test: reader {pct(ov['reader'])}, NLI {pct(ov['nli'])}, kết hợp "
  f"**{pct(ov['combo'])}**. Hình 5 chia các câu theo bốn ô (reader đúng/sai × NLI đúng/sai).")
F(HERE / "fig_cases.png", 16, "Bảng 2×2 trên test: số câu mỗi ô và tỉ lệ bộ kết hợp C ra quyết định đúng. Trái: "
  "hệ thống chính (NLI tinh chỉnh). Phải: cùng phân tích với NLI có sẵn.")
g, g0 = case["grid"], case0["grid"]
dis = g["R✓N✗"]["n"] + g["R✗N✓"]["n"]
dis_ok = g["R✓N✗"]["combo_ok"] + g["R✗N✓"]["combo_ok"]
dis0 = g0["R✓N✗"]["n"] + g0["R✗N✓"]["n"]
dis0_ok = g0["R✓N✗"]["combo_ok"] + g0["R✗N✓"]["combo_ok"]
H("Đọc bảng 2×2", 3)
B([f"**Cả hai đúng** ({g['R✓N✓']['n']:,} câu, {g['R✓N✓']['n'] / 8945 * 100:.1f}%): C đúng {pct(g['R✓N✓']['combo_acc'])}. "
   "Kết hợp không làm hỏng chỗ hai thành phần đồng thuận.".replace(",", " "),
   f"**Hai bên bất đồng** ({dis:,} câu, {dis / 8945 * 100:.1f}%): đây là nơi bộ kết hợp tạo ra giá trị. C chọn đúng "
   f"{dis_ok:,}/{dis:,} = **{dis_ok / dis * 100:.0f}%**; với NLI có sẵn là {dis0_ok:,}/{dis0:,} = {dis0_ok / dis0 * 100:.0f}%. "
   "Reader và NLI sai ở những câu khác nhau (tương quan hạng giữa margin và P_entail 0.81; ở coverage 50% chỉ 42% "
   "lỗi của reader trùng với lỗi của NLI) — đó là lý do kết hợp hiệu quả.".replace(",", " "),
   f"**Cả hai sai** ({g['R✗N✗']['n']} câu, 7.0%): C gần như không cứu được ({pct(g['R✗N✗']['combo_acc'])}). Trong "
   "đó 301 câu có ĐA mà top-1 của reader đã sai (chỉ có thể sửa bằng cách chọn lại đáp án), 182 câu không ĐA mà cả "
   "hai đều bị lừa, 143 câu có ĐA đúng mà cả hai cùng từ chối."])
P(f"**Bộ kết hợp nghiêng về phía nào?** Với NLI tinh chỉnh, khi bất đồng C theo NLI ở phần lớn câu: đúng "
  f"{pct(g['R✗N✓']['combo_acc'])} ở ô \"reader sai, NLI đúng\" nhưng chỉ {pct(g['R✓N✗']['combo_acc'])} ở ô \"reader "
  f"đúng, NLI sai\". Với NLI có sẵn thì ngược lại: C tin reader hơn ({pct(g0['R✓N✗']['combo_acc'])} so với "
  f"{pct(g0['R✗N✓']['combo_acc'])}). Bộ kết hợp học được trên calib *thành phần nào đáng tin hơn* và tự điều chỉnh "
  "trọng số — đây là ưu điểm so với V hay R vốn cố định cách dùng tín hiệu.")
groups = case["groups"]
rows = []
for name in ["Tất cả", "Câu có ĐA", "Câu không ĐA", "Không ĐA, loại bẫy ANT", "Không ĐA, loại bẫy NEG",
             "Không ĐA, loại bẫy ENT", "Không ĐA, loại bẫy OTHER", "Edge: Cặp gần giống, nhãn ngược",
             "Không ĐA, overlap = 1 (mọi từ có trong đoạn)", "Edge: Câu hỏi phủ định", "Edge: Câu hỏi lỗi, thiếu từ để hỏi",
             "Edge: Không đổi được thành câu khẳng định", "Edge: Đoạn văn dài", "Edge: Đáp án vắt qua hai câu",
             "Edge: Các đáp án gold không thống nhất", "Edge: Đáp án dài", "Edge: Đáp án là số / ngày"]:
    v = groups[name]
    nm = name.replace("Edge: ", "").replace("Các đáp án gold", "Đáp án chuẩn")
    vals = [v["reader"], v["nli"], v["combo"]]
    best = max(vals)
    cells = [f"**{x * 100:.1f}**" if x == best else f"{x * 100:.1f}" for x in vals]
    rows.append([nm, f"{v['n']:,}".replace(",", " ")] + cells)
T("Tỉ lệ quyết định đúng (%) theo nhóm câu trên test (NLI = nli-large-qa). In đậm: tốt nhất mỗi dòng.",
  ["Nhóm câu", "n", "Reader", "NLI", "C"], rows, [7.6, 1.8, 2.2, 2.2, 2.2], size=10.5)
H("Reader tốt và xấu ở đâu", 3)
B(["**Tốt** khi câu hỏi có dấu hiệu bề mặt mà reader đã học: câu phủ định không đáp án (96.9% đúng), loại bẫy trái "
   "nghĩa (96.9%); và ở các trường hợp phụ thuộc ngữ cảnh rộng mà NLI bị hạn chế bởi cách đưa premise: **đoạn văn "
   "dài** (reader 88.8% > NLI 87.5%) và **đáp án vắt qua hai câu** (91.2% > 85.3%) — reader đọc cả đoạn bằng cửa sổ "
   "trượt, còn premise của NLI bị cắt ở 512 token hoặc bị bộ tách câu cắt sai.",
   "**Xấu** khi câu bẫy giữ gần nguyên từ ngữ: cặp gần giống (84.5%), mọi từ có trong đoạn (81.8%), loại OTHER đổi "
   "điều kiện (80.3%) — reader so khớp từ và rơi vào đáp án mồi (67% câu không ĐA). Reader cũng **từ chối nhầm** câu có "
   "đáp án do lối tắt phủ định (câu phủ định có ĐA chỉ 69.6%) và quá thận trọng với câu dễ (ví dụ \"The average "
   "household size was 3.07.\" — reader vẫn từ chối)."])
H("NLI tốt và xấu ở đâu", 3)
B(["**Tốt** khi lỗi nằm ở *quan hệ ngữ nghĩa* giữa câu hỏi và đoạn văn: đổi thực thể, đổi vai, phủ định, trái nghĩa. "
   "Cặp gần giống tăng từ 84.5% (reader) lên 94.1%; loại ENT từ 87.5% lên 92.4%. Ví dụ Jacksonville: reader 0.97 cho "
   "cả hai câu, P_entail 0.996 so với 0.019. Ngoài miền, NLI bác bỏ 88% lỗi do câu gây nhiễu của AddSent (mục 5.7).",
   "**Xấu** khi (i) **trùng lặp từ vựng**: câu không đáp án mà mọi từ của giả thuyết có trong premise được NLI chấp "
   "nhận 37% so với 22–24% ở nhóm khác (heuristic HANS); tinh chỉnh giảm một nửa khoảng cách nhưng chưa hết. (ii) "
   "**Đổi điều kiện tinh vi:** \"How many *former city* officials were *investigated*…\" — P_entail 0.99. (iii) "
   "**Phân biệt span đúng/sai lân cận:** span sai thường vẫn được kéo theo (68% top-1 sai có P_entail ≥ 0.5). (iv) "
   "**Hypothesis quá chặt** do template: \"350 people attended the 2003 IPCC meeting\" trong khi đoạn văn viết \"350 "
   "government officials and climate change experts\" — P_entail 0.195 dù đáp án đúng. (v) **Quá tự tin:** NLI có sẵn "
   "có ECE 15.0 (ở mức 0.8–0.9 chỉ khoảng 35% đúng) và đứng một mình còn kém reader (V nli-base 29.5 so với B2 23.1)."])
H("Bộ kết hợp tốt và xấu ở đâu", 3)
B(["**Tốt** khi hai thành phần bất đồng và một bên tin cậy rõ hơn: \"Who entered Italy soon after the Byzantine "
   "Empire?\" (không ĐA) — reader \"the Normans\", margin 3.55, NLI P_entail 0.002 → C từ chối đúng. \"What is the name "
   "given to the input string of a computational solution?\" (không ĐA; đoạn văn nói *problem*) — NLI bị trùng lặp lừa "
   "(0.968) nhưng reader margin −9.46 → C từ chối đúng. C cũng đặc biệt tốt ở câu phủ định có ĐA (79.2% so với 69.6% "
   "của reader) và câu hỏi lỗi (83.3%, cao hơn cả hai).",
   "**Xấu** khi bên sai lại rất tự tin: \"Of Poland's inhabitants in 1901, what percentage was Catholic?\" (không ĐA — "
   "đoạn văn nói về Warsaw) — NLI đúng (0.043) nhưng reader margin 14.8 kéo C lên 0.53 → trả lời sai. Khi **cả hai "
   "cùng sai** C không có thông tin để sửa: \"What type of microscope is used by petrologists?\" — reader và NLI cùng "
   "chấp nhận \"optical microscopy\", đáp án chuẩn là \"petrographic microscope\". Một phần ô này là nhiễu nhãn: \"How "
   "many different network technologies where there before 1973?\" bị gán không đáp án dù đoạn văn có \"about twenty "
   "different network technologies had been developed\".",
   "**Ngoài miền** C kém V và R vì trọng số học trên SQuAD dựa nhiều vào xác suất reader, mà xác suất này mất hiệu "
   "chỉnh khi đổi miền (mục 5.7)."])

H("5.6. Phân tích lỗi của hệ thống chính", 2)
T("Phân rã quyết định sai trên test ở ngưỡng chọn trên calib (từ chối câu có ĐA mà top-1 đã sai không tính là lỗi).",
  ["Loại lỗi", "B2", "C (chính)", "Thay đổi"],
  [["Trả lời câu không ĐA", "627", "355", "−43%"], ["Từ chối nhầm câu có ĐA (top-1 đúng)", "472", "306", "−35%"],
   ["Trả lời span sai", "195", "154", "−21%"], ["**Tổng**", "**1 294**", "**815**", "**−37%**"]], [7.4, 2.4, 2.8, 2.6])
P("NLI giúp chủ yếu ở việc quyết định trả lời hay từ chối, đúng như phân tích dữ liệu dự đoán. Bảng 18 mô tả đặc điểm "
  "các lỗi còn lại so với mức chung.")
T("Đặc điểm lỗi còn lại của hệ thống chính.", ["Nhóm lỗi · đặc điểm", "Trong lỗi", "Mức chung"],
  [["**355 câu không ĐA vẫn bị trả lời**", "", ""], ["Loại OTHER (đổi điều kiện)", "61.7%", "42.7%"],
   ["Mọi từ có trong đoạn", "18.6%", "13.3%"], ["Câu hỏi lỗi, thiếu từ để hỏi", "5.1%", "2.7%"],
   ["Câu hỏi phủ định", "3.7%", "13.1%"], ["Nghi nhãn sai (reader ≥ 0.9 và NLI ≥ 0.95)", "9%", "–"],
   ["**154 câu có ĐA bị trả lời sai**", "", ""], ["Lệch biên span (0 < F1 < 0.5)", "49%", "–"],
   ["Đáp án chuẩn không thống nhất", "33.8%", "19.7%"], ["Không đổi được thành câu khẳng định", "13.6%", "9.9%"]],
  [9, 3, 3])
P("Phủ định đã được giải quyết (chỉ còn 3.7% lỗi so với 13.1% mức chung). Lỗi còn lại là câu đổi ý nghĩa mà giữ "
  "nguyên từ, câu hỏi kém chất lượng, và nhiễu của nhãn và thước đo.")

H("5.7. Đánh giá ngoài miền", 2)
T("AURC ngoài miền (V, R, C dùng nli-large-qa; mọi tham số học trên calib SQuAD, áp dụng nguyên xi).",
  ["Phương pháp", "SQuAD", "AddSent", "NQ", "NewsQA"],
  [["B2", "23.1", "13.8", "22.6", "21.6"], ["V", "20.6", "**5.9**", "21.0", "21.9"],
   ["R", "20.7", "6.6", "**16.3**", "**19.5**"], ["**C (chính)**", "**20.3**", "7.7", "18.2", "19.8"]],
  [4, 2.6, 2.6, 2.6, 2.6])
P("Hệ thống chính vẫn tốt hơn B2 trên cả ba bộ ngoài miền, và NLI giúp nhiều hơn khi ra ngoài miền (AddSent 13.8 → "
  "7.7). Trên AddSent, 72% lỗi của reader (417/578) lấy đáp án từ câu được chèn; NLI bác bỏ 88% số lỗi này mà vẫn "
  "chấp nhận 85% đáp án đúng. Ví dụ: câu chèn \"Jeff Dean intercepted the ball from Gwahng Webster…\"; reader trả lời "
  "\"Jeff Dean\" với margin 11.4, còn giả thuyết \"Jeff Dean picked off Cam Newton…\" có P_entail 0.007.")
P("Tuy nhiên thứ hạng giữa các cách dùng NLI đổi: ngoài miền V và R tốt hơn C. Nguyên nhân là C dựa vào xác suất của "
  "reader, mà xác suất này lệch khi đổi miền. Đây là hạn chế chính của phương pháp chính; vì C chỉ cần 50–500 câu "
  "để học (mục 5.3), hướng khắc phục tự nhiên là học lại C trên một ít dữ liệu của miền mới (chưa thực nghiệm).")

H("5.8. Ngưỡng có bảo đảm rủi ro", 2)
P("AURC là trung bình trên mọi mức coverage; người dùng thực tế cần biết: \"chỉ chấp nhận sai tối đa 10% thì hệ thống "
  "trả lời được bao nhiêu câu?\". Chọn ngưỡng sao cho rủi ro trên calib ≤ α là không đủ: qua 200 lần chia đôi tập test, "
  "rủi ro thật vượt α ở 36–66% số lần. Learn-then-Test giữ vi phạm ≤ 10% như bảo đảm.")
T("Coverage trung bình với ngưỡng Learn-then-Test (Bonferroni, δ = 0.1), 200 lần chia đôi tập test.",
  ["Phương pháp", "α = 5%", "α = 10%"],
  [["B2", "0.0%", "16.4%"], ["C với nli-large", "1.4%", "33.8%"], ["**C với nli-large-qa (chính)**", "**11.1%**", "**42%**"]],
  [7, 3.5, 3.5])
P("Với rủi ro ≤ 10% có bảo đảm, hệ thống chính trả lời được 42% số câu, gấp 2.6 lần reader. Giới hạn: bảo đảm dựa trên "
  "giả định dữ liệu mới cùng phân phối; đem ngưỡng sang NQ và NewsQA thì rủi ro thật 14–21% với α = 10%. AddSent vẫn "
  "giữ được (trừ một ô) vì cùng miền Wikipedia với SQuAD.")

H("5.9. So sánh và lý do chọn C làm phương pháp chính", 2)
T("Tổng hợp các cách dùng tín hiệu.", ["Phương pháp", "Ưu điểm", "Điểm yếu"],
  [["B2", "không cần mô hình thêm", "rơi vào đáp án mồi; lối tắt phủ định"],
   ["V", "tốt nhất trên AddSent", "quá tự tin khi chưa tinh chỉnh (ECE 15); kém B2 nếu verifier nhỏ hoặc chưa tinh chỉnh"],
   ["R", "tốt nhất trên NQ, NewsQA; sửa được span sai", "chạy NLI 5 lần/câu; kém B2 với verifier nhỏ; trần chỉ 195 câu"],
   ["**C**", "tốt nhất trong miền với mọi verifier; hiệu chỉnh tốt; chạy NLI 1 lần; học được với 50 câu",
    "trọng số dựa vào xác suất reader, lệch khi đổi miền"]], [2.2, 6.9, 6.9], size=10.5, align_right_from=9)
P("Đề tài chọn **C với nli-large-qa** làm phương pháp chính vì: (1) tốt nhất trong miền (AURC 20.3) và là phương pháp "
  "duy nhất tốt hơn B2 với *mọi* verifier, kể cả verifier nhỏ chưa tinh chỉnh; (2) đầu ra là xác suất được hiệu chỉnh "
  "(ECE 1.3) nên đặt được ngưỡng theo mức rủi ro và áp dụng Learn-then-Test; (3) chỉ chạy NLI một lần cho top-1 thay "
  "vì năm lần như R; (4) biến thể phức tạp hơn (RC) chỉ hơn 0.16 điểm; (5) phân tích trường hợp cho thấy C tự học "
  "được nên tin thành phần nào. Kết quả ngoài miền được giữ như một phát hiện và một hạn chế, không phải lý do đổi "
  "phương pháp chính.")

# =====================================================================
# 6. Kết luận
# =====================================================================
H("6. Kết luận và hướng phát triển", 1)
H("6.1. Kết luận", 2)
B(["**Dữ liệu quyết định độ khó.** Câu không đáp án của SQuAD 2.0 được viết lại từ câu thật, giữ gần hết từ ngữ và cài "
   "đáp án mồi; reader chọn đúng mồi ở 67% số câu. Dữ liệu còn có lối tắt phủ định và khoảng 3% nhãn sai.",
   "**Kết hợp NLI với reader hiệu quả.** Hệ thống chính (reader + nli-large-qa + C) giảm AURC 2.8 điểm so với B2, giảm "
   "37% quyết định sai, vững qua bài, seed và tiêu chí chấm.",
   "**Reader và NLI bổ sung cho nhau:** reader tốt với đoạn dài và tín hiệu null; NLI tốt với câu bẫy đổi thực thể, "
   "đổi vai, phủ định. Khi bất đồng, bộ kết hợp chọn đúng khoảng 72%.",
   "**NLI bị lừa bởi trùng lặp từ vựng**; tinh chỉnh trên chính câu bẫy giảm một nửa lỗi này, và lợi ích cộng dồn với "
   "kích thước mô hình.",
   "**Ngoài miền** NLI giúp nhiều hơn (AddSent 13.8 → 5.9 với V); với rủi ro ≤ 10% có bảo đảm, hệ thống trả lời 42% "
   "số câu thay vì 16%."])
H("6.2. Hạn chế", 2)
B(["Các bộ ngoài miền không có câu không đáp án, nên chỉ đo được việc phát hiện câu trả lời sai.",
   "Bộ kết hợp C kém V và R khi đổi miền; bảo đảm rủi ro mất khi sang NQ, NewsQA.",
   "Nhãn tay 100 câu do nhóm cùng gán, chưa đo độ đồng thuận; phân loại tự động chỉ khớp 54%.",
   "Heuristic trùng lặp từ vựng giảm một nửa nhưng chưa hết; câu đổi điều kiện tinh vi vẫn là lỗi chính.",
   "Bộ tách câu cắt sai sau từ viết tắt; template không phủ hết dạng câu hỏi (9.9% phải ghép thô).",
   "Chưa có demo tương tác và chưa đo chi phí suy luận một cách hệ thống."])
H("6.3. Hướng phát triển", 2)
B(["Bộ kết hợp thích ứng miền: học lại C (hoặc hiệu chỉnh lại xác suất reader) trên một lượng nhỏ dữ liệu của miền mới.",
   "Bảo đảm rủi ro chịu được dịch chuyển phân phối (conformal có trọng số, kiểm định trên dữ liệu đích).",
   "Sinh mẫu âm \"đổi điều kiện\" đi kèm mẫu dương khó tương ứng để tinh chỉnh verifier.",
   "Đưa hệ thống vào RAG trên NQ-open, nơi câu không đáp án xuất hiện tự nhiên do truy hồi nhầm."])

# =====================================================================
# Tài liệu tham khảo
# =====================================================================
H("Tài liệu tham khảo", 1)
refs = [
    "Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L. (2021). Learn then Test: Calibrating "
    "predictive algorithms to achieve risk control. arXiv:2110.01052.",
    "Bowman, S. R., Angeli, G., Potts, C., & Manning, C. D. (2015). A large annotated corpus for learning natural "
    "language inference. EMNLP.",
    "Chen, J., Choi, E., & Durrett, G. (2021). Can NLI models verify QA systems' predictions? Findings of EMNLP.",
    "Fisch, A., Talmor, A., Jia, R., Seo, M., Choi, E., & Chen, D. (2019). MRQA 2019 shared task: Evaluating "
    "generalization in reading comprehension. Workshop on Machine Reading for Question Answering.",
    "Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. NeurIPS.",
    "Gururangan, S., Swayamdipta, S., Levy, O., Schwartz, R., Bowman, S. R., & Smith, N. A. (2018). Annotation "
    "artifacts in natural language inference data. NAACL.",
    "He, P., Liu, X., Gao, J., & Chen, W. (2021). DeBERTa: Decoding-enhanced BERT with disentangled attention. ICLR.",
    "He, P., Gao, J., & Chen, W. (2023). DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with "
    "gradient-disentangled embedding sharing. ICLR.",
    "Jia, R., & Liang, P. (2017). Adversarial examples for evaluating reading comprehension systems. EMNLP.",
    "Kamath, A., Jia, R., & Liang, P. (2020). Selective question answering under domain shift. ACL.",
    "Kwiatkowski, T., et al. (2019). Natural Questions: A benchmark for question answering research. TACL.",
    "Laban, P., Schnabel, T., Bennett, P. N., & Hearst, M. A. (2022). SummaC: Re-visiting NLI-based models for "
    "inconsistency detection in summarization. TACL.",
    "Liu, Y., et al. (2019). RoBERTa: A robustly optimized BERT pretraining approach. arXiv:1907.11692.",
    "McCoy, R. T., Pavlick, E., & Linzen, T. (2019). Right for the wrong reasons: Diagnosing syntactic heuristics in "
    "natural language inference. ACL.",
    "Rajpurkar, P., Jia, R., & Liang, P. (2018). Know what you don't know: Unanswerable questions for SQuAD. ACL.",
    "Trischler, A., et al. (2017). NewsQA: A machine comprehension dataset. Workshop on Representation Learning for NLP.",
    "Williams, A., Nangia, N., & Bowman, S. R. (2018). A broad-coverage challenge corpus for sentence understanding "
    "through inference. NAACL.",
    "Zha, Y., Yang, Y., Li, R., & Hu, Z. (2023). AlignScore: Evaluating factual consistency with a unified alignment "
    "function. ACL.",
]
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.9)
    p.paragraph_format.first_line_indent = Cm(-0.9)
    p.paragraph_format.space_after = Pt(4)
    runs(p, f"[{i}] {r}", size=12)

# =====================================================================
# Phụ lục
# =====================================================================
H("Phụ lục A. Thuật ngữ và ký hiệu", 1)
gl = json.loads((REPO / "slides_src/glossary.json").read_text())
rows = [[re.sub("<[^>]+>", "", t), re.sub("<[^>]+>", "", m)] for _, rs in gl for t, m in rs]
rows.insert(0, ["Đáp án chuẩn (gold)", "đáp án do người gán nhãn viết, dùng để chấm điểm; một câu có thể có nhiều đáp án chuẩn"])
T("Thuật ngữ và ký hiệu dùng trong báo cáo.", ["Thuật ngữ", "Giải nghĩa"], rows, [4.6, 11.4], size=10.5, align_right_from=9)

H("Phụ lục B. Mã nguồn và tái lập kết quả", 1)
P("Mã nguồn gồm thư viện `qaverify/` (reader, verifier, giả thuyết, phương pháp, thước đo, edge case) và các script "
  "trong `scripts/`. Các bước chính:")
B(["`python scripts/run_reader.py` — chạy reader, ghi `runs/squad11k/preds.jsonl` (GPU).",
   "`python scripts/run_verify.py --verifier <tên>` — chấm NLI cho mọi ứng viên (GPU).",
   "`python scripts/finetune_verifier.py --base nli-large --out runs/models/nli-large-qa` — tinh chỉnh verifier.",
   "`python scripts/analyze.py --run runs/squad11k` — bảng kết quả chính, kiểm định, ablation (CPU).",
   "`python scripts/case_analysis.py` — phân tích trường hợp ở mục 5.5.",
   "`scripts/data_analysis.py`, `edge_cases.py`, `error_analysis.py`, `deep_analysis.py`, `ood_eval.py`, "
   "`risk_control.py` — các phân tích còn lại."], align=WD_ALIGN_PARAGRAPH.LEFT)

H("Phụ lục C. Phân công", 1)
T("Phân công công việc (điền tên thành viên cho từng vai).", ["Vai", "Thành viên", "Công việc"],
  [["A · phía QA", "…………………", "Reader, sinh giả thuyết (template, LLM), đánh giá ngoài miền; RQ1"],
   ["B · phía NLI", "…………………", "Verifier, các phương pháp V/R/C, tinh chỉnh QA→NLI; RQ2, RQ3"],
   ["Cùng làm", "cả nhóm", "Thước đo, phân tích dữ liệu và lỗi, Learn-then-Test, slide, báo cáo"]],
  [3, 3.5, 9.5], size=10.5, align_right_from=9)

# ---------- footer: số trang; cập nhật trường khi mở ----------
for s in doc.sections:
    fp = s.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run()
    for tag, val in (("w:fldChar", "begin"), ("w:instrText", "PAGE"), ("w:fldChar", "end")):
        el = OxmlElement(tag)
        if tag == "w:fldChar":
            el.set(qn("w:fldCharType"), val)
        else:
            el.set(qn("xml:space"), "preserve")
            el.text = val
        r._r.append(el)
upd = OxmlElement("w:updateFields")
upd.set(qn("w:val"), "true")
doc.settings.element.append(upd)

doc.save(OUT)
print("->", OUT, "| bảng:", counter["Bảng"], "hình:", counter["Hình"])
