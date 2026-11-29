# AI-assisted: Claude (Anthropic) – rà soát, sửa lỗi và tái cấu trúc; thuật toán do nhóm viết và đã kiểm tra lại.
from __future__ import annotations

import csv
import datetime as dt
import json
import re
import time
from pathlib import Path

from ...advisor import tu_van as c2
from ...advisor.tham_so import TEN_MON, nguon_trich_dan, ten_nganh, tu_ma_kb
from ...nlu.preprocess import normalize
from ...planner import dieu_phoi
from ...planner.model import (MAX_TC_BINH_THUONG, MAX_TC_HOC_VUOT, NAM_AP_DUNG, NGUON_CTDT,
                             doc_du_lieu, hk1_co_dinh, kiem_tra_dau_vao, tao_bai_toan, ten_hoc_ky)
from . import flows
from .entities import DINH_HUONG, SO_THICH, TEN_DINH_HUONG, TEN_SO_THICH, Entities, _find_majors, extract
from .kb import KnowledgeBase, format_facts
from .pham_vi import kiem_tra_pham_vi
from .schema import BotReply, DialogueState

LOG_DIR = Path(__file__).resolve().parents[3] / "logs"

KB_INTENTS = {
    "diem_chuan": "điểm chuẩn",
    "to_hop_xet_tuyen": "tổ hợp xét tuyển",
    "hoc_phi": "học phí",
    "hoc_bong": "học bổng",
    "ky_tuc_xa": "ký túc xá",
    "chuong_trinh_dao_tao": "chương trình đào tạo",
    "viec_lam": "việc làm sau tốt nghiệp",
    "thu_tuc_nhap_hoc": "thủ tục nhập học",
}

ELIGIBILITY_CUES = ("đủ điều kiện", "có đậu", "đậu không", "đỗ không", "có đỗ",
                    "vào được", "trúng tuyển", "có vào", "đủ điểm")

# LUẬT ƯU TIÊN (luật ưu tiên của C4): câu có ngành của Khoa + một cụm hỏi "đủ điều kiện/đậu…"
# → luôn đi vào suy diễn lùi của C2, kể cả khi mô hình đoán ý định khác. Cụm từ hẹp hơn
# ELIGIBILITY_CUES để không bắt nhầm câu điểm chuẩn ("điểm trúng tuyển ngành CNTT…"): trên 660 câu
# của data/intents.csv chỉ trùng 2 câu (đều là "em được 27đ, có đủ điểm vào CNTT không").
ELIGIBILITY_RULE = ("đủ điều kiện vào", "đủ điều kiện xét tuyển", "đủ điều kiện học", "đủ điều kiện đậu",
                    "đủ điểm vào", "có đậu", "đậu không", "đỗ không", "có đỗ", "vào được")

# LUẬT BỔ TRỢ: khi độ tin cậy < τ, chỉ XÁC NHẬN một ý định nằm trong top-3 của mô hình nếu câu chứa
# cụm từ đặc trưng (mô hình không bị thay thế, chỉ được "xác nhận" khi chưa đủ tự tin).
# - tu_van_chon_nganh, lo_trinh_hoc_tap: chỉ mở luồng hỏi thêm (không đưa ra số liệu) nên rủi ro thấp.
# - hoc_phi, viec_lam, chuong_trinh_dao_tao (bổ sung): dữ liệu huấn luyện ít câu về ngành Công nghệ giáo dục,
#   sinh hoạt phí, số tín chỉ nên mô hình hay dưới ngưỡng ở các câu này. Đo trên 99 câu test: không đổi kết quả;
#   câu ngoài phạm vi: 0 câu bị trả lời nhầm (câu về ngành khác đã bị pham_vi.py chặn trước).
RULE_CUES = {
    "tu_van_chon_nganh": ("nên chọn ngành", "chọn ngành nào", "ngành nào phù hợp", "nên học ngành nào",
                          "tư vấn chọn ngành", "tư vấn ngành", "phân vân giữa",
                          # bổ sung: "thích dạy học và lập trình thì chọn ngành gì", "thích làm game thì học ngành nào"
                          "chọn ngành gì", "học ngành gì", "học ngành nào", "theo ngành nào", "theo ngành gì",
                          "hợp ngành nào", "hợp với ngành nào", "ngành gì phù hợp", "ngành nào hợp"),
    "lo_trinh_hoc_tap": ("lộ trình", "đăng ký học phần", "học vượt", "ra trường đúng hạn", "kế hoạch học tập",
                         "học phần nào", "đăng ký môn", "học lại", "rớt môn", "nợ môn"),
    "hoc_phi": ("học phí", "sinh hoạt phí", "hỗ trợ học phí", "miễn học phí", "đóng tiền học", "mức thu"),
    "viec_lam": ("việc làm", "ra trường làm", "làm công việc", "cơ hội nghề", "vị trí việc", "xin việc"),
    "chuong_trinh_dao_tao": ("tín chỉ", "chương trình đào tạo", "học mấy năm", "bao nhiêu năm", "khóa luận",
                             "học những môn", "học môn gì"),
}
# Cụm từ chỉ có thể là câu hỏi học phí / hỗ trợ sinh viên sư phạm: xác nhận kể cả khi ý định không nằm trong
# top-3 (mô hình chưa từng gặp các câu này trong dữ liệu huấn luyện).
RULE_CUES_RO = {
    "hoc_phi": ("sinh hoạt phí", "nghị định 116", "hỗ trợ học phí", "miễn học phí"),
    # câu hỏi chọn ngành nêu rõ: nhận cả khi mô hình không xếp tu_van_chon_nganh vào top-3
    # (vd "em mê game, học ngành nào" – dữ liệu huấn luyện chưa có câu về game)
    "tu_van_chon_nganh": ("chọn ngành gì", "chọn ngành nào", "học ngành gì", "học ngành nào"),
}
COMPARE_CUES = ("khác", "so sánh", "giống", "khác biệt")

# CÂU HỎI NHIỀU Ý (vd: "học phí và học bổng ngành CNTT"): mô hình C3 chỉ chọn MỘT ý định (softmax), ý thứ hai
# gần như luôn ~0 nên không dùng top-k được. Cách làm: tách câu thành các vế tại liên từ/dấu câu, cho MÔ HÌNH
# phân loại từng vế (cùng ngưỡng τ, cùng luật bổ trợ như câu thường); nếu được ≥ 2 ý định tra cứu KHÁC nhau
# thì trả lời lần lượt từng ý. Ngành, năm lấy từ cả câu. Không áp dụng cho luồng kiểm tra điều kiện
# ("Toán 8 và Lý 7…"), câu so sánh ngành và câu bị chặn ngoài phạm vi.
TACH_VE = re.compile(r"\s*(?:[,;?!\n]|\b(?:và|với|cùng với|còn|kèm|thêm)\b)\s*", re.IGNORECASE)
TOI_DA_Y = 3
# Từ khóa chủ đề của từng vế: vế ngắn ("học phí", "học bổng ngành CNTT") mô hình thường chưa đạt τ, nên vế
# được nhận khi mô hình đủ tự tin HOẶC vế chứa từ khóa của đúng MỘT chủ đề tra cứu.
VE_CUES = {
    "diem_chuan": ("điểm chuẩn", "điểm trúng tuyển"),
    "to_hop_xet_tuyen": ("tổ hợp", "khối thi", "phương thức xét tuyển"),
    "hoc_phi": ("học phí", "sinh hoạt phí", "mức thu"),
    "hoc_bong": ("học bổng",),
    "ky_tuc_xa": ("ký túc xá", "chỗ ở"),
    "chuong_trinh_dao_tao": ("chương trình đào tạo", "tín chỉ", "học những môn", "học môn gì"),
    "viec_lam": ("việc làm", "ra trường làm", "cơ hội nghề", "xin việc"),
    "thu_tuc_nhap_hoc": ("nhập học", "thủ tục"),
}


class ChatEngine:
    def __init__(self, kb: KnowledgeBase, classifier, threshold: float = 0.6, log_dir: Path = LOG_DIR):
        self.kb = kb
        self.classifier = classifier
        self.threshold = threshold
        self.log_dir = log_dir
        try:
            self.courses = doc_du_lieu()
            self.hk1 = hk1_co_dinh(self.courses)
        except (FileNotFoundError, ValueError):
            self.courses, self.hk1 = {}, frozenset()
        self.course_ids = set(self.courses)

    def respond(self, text: str, state: DialogueState) -> BotReply:
        state.turns += 1
        text = text.strip()
        if not text:
            return BotReply("Bạn hãy nhập câu hỏi nhé.")

        if state.active_flow:
            reply = flows.continue_flow(text, state, self)
            reply.confidence = reply.confidence or 1.0
            return reply

        t0 = time.perf_counter()
        e = extract(text, self.kb.majors, self.courses)
        t = normalize(text)
        pred = self.classifier.predict(text)
        dbg = {"classifier": getattr(self.classifier, "name", "?"), "entities": e.as_dict(),
               "threshold": self.threshold}

        intent, nguon = pred.intent, "mo_hinh"
        if (ngoai := kiem_tra_pham_vi(t, self.kb.majors, lambda s: _find_majors(s, self.kb.majors))):
            intent, nguon = None, "chan_pham_vi"
            reply = self.handoff(text, pred, reason=ngoai[1], code=ngoai[0])
        else:
            nhieu = None
            if e.nganh and tu_ma_kb(e.nganh[0]) and any(c in t for c in ELIGIBILITY_RULE):
                intent, nguon = "tu_van_chon_nganh", "luat_uu_tien"
            elif (nhieu := self._nhieu_y_dinh(text, t, e, pred)):
                intent, nguon = nhieu[0], "nhieu_y_dinh"
            elif pred.confidence < self.threshold:
                intent, nguon = self._rule_intent(t, pred), "luat_bo_tro"
            if intent is None:
                nguon = "duoi_nguong"
                reply = self.handoff(text, pred)
            else:
                if e.nganh:
                    state.last_major = e.nganh[0]
                reply = (self.answer_many(nhieu, text, e, state) if nhieu
                         else self._route(intent, text, e, state))

        reply.intent = reply.intent or intent
        reply.confidence, reply.top_k = pred.confidence, pred.top_k
        reply.debug = {**dbg, "nguon_y_dinh": nguon, "y_dinh_mo_hinh": pred.intent,
                       "thoi_gian_ms": round((time.perf_counter() - t0) * 1000, 1), **reply.debug}
        return reply

    def _nhieu_y_dinh(self, text: str, t: str, e: Entities, pred) -> list[str] | None:
        """Các ý định tra cứu (theo thứ tự xuất hiện) nếu câu hỏi gộp ≥ 2 ý; None nếu là câu một ý."""
        if pred.intent in ("tu_van_chon_nganh", "lo_trinh_hoc_tap") and pred.confidence >= self.threshold:
            return None                                    # câu mở luồng hỏi thêm: giữ nguyên cách cũ
        if len(e.nganh) >= 2 and any(c in t for c in COMPARE_CUES):
            return None                                    # so sánh ngành: "CNTT và Sư phạm Tin khác gì"
        ve = [v for v in TACH_VE.split(text) if v and len(normalize(v).split()) >= 2]
        if len(ve) < 2:
            return None
        ds: list[str] = []
        for v in ve:
            y = self._y_dinh_ve(v)
            if y in KB_INTENTS and y not in ds:
                ds.append(y)
        return ds[:TOI_DA_Y] if len(ds) >= 2 else None

    def _y_dinh_ve(self, v: str) -> str | None:
        """Ý định của một vế: mô hình (≥ τ) → từ khóa của đúng một chủ đề → luật bổ trợ như câu thường."""
        p = self.classifier.predict(v)
        if p.confidence >= self.threshold:
            return p.intent
        nv = normalize(v)
        khop = [y for y, cues in VE_CUES.items() if any(c in nv for c in cues)]
        if len(khop) == 1:
            return khop[0]
        return self._rule_intent(nv, p)

    def answer_many(self, intents: list[str], text: str, e: Entities, state: DialogueState) -> BotReply:
        """Trả lời lần lượt từng ý; mỗi ý có tiêu đề và dòng nguồn riêng."""
        phan, nguon = [], []
        for y in intents:
            nganh = e.nganh[0] if e.nganh else state.last_major
            if not self.kb.query(y, nganh, e.nam).facts:
                phan.append(f"**{KB_INTENTS[y].capitalize()}**\n\nHiện mình chưa có dữ liệu về {KB_INTENTS[y]}"
                            + (f" ngành {self.kb.major_name(nganh)}" if nganh else "") + ".")
                continue
            r = self.answer_from_kb(y, text, e, state)
            phan.append(f"**{KB_INTENTS[y].capitalize()}**\n\n{r.text}")
            nguon += r.sources
        return BotReply("\n\n".join(phan), intent=intents[0], sources=nguon,
                        debug={"cac_y_dinh": intents})

    @staticmethod
    def _rule_intent(t: str, pred) -> str | None:
        """Luật bổ trợ: xác nhận ý định trong top-3 của mô hình nhờ cụm từ đặc trưng."""
        top = {i for i, _ in pred.top_k}
        for intent, cues in RULE_CUES.items():
            if intent in top and any(c in t for c in cues):
                return intent
        for intent, cues in RULE_CUES_RO.items():
            if any(c in t for c in cues):
                return intent
        return None

    def compare_majors(self, e: Entities) -> BotReply:
        codes = [c for c in e.nganh if c in self.kb.majors]
        codes = codes if len(codes) >= 2 else list(self.kb.majors)
        parts = [f"**{self.kb.majors[c]['ten']}** (mã ngành {self.kb.majors[c]['ma_nganh']}): "
                 f"{self.kb.majors[c]['mo_ta']} {self.kb.majors[c].get('khac_biet', '')}" for c in codes]
        return BotReply("\n\n".join(parts) + f"\n\nNguồn: mô tả ngành trong cơ sở tri thức của "
                        f"{self.kb.meta.get('khoa', 'Khoa')} (phiên bản {self.kb.meta.get('phien_ban', '?')}) "
                        "– nên đối chiếu thêm chương trình đào tạo chính thức."
                        "\n\nNếu bạn muốn mình **tư vấn chọn ngành theo điểm và sở thích**, hãy gõ "
                        "\"tư vấn chọn ngành\".", intent="chuong_trinh_dao_tao")

    def _route(self, intent: str, text: str, e: Entities, state: DialogueState) -> BotReply:
        if intent == "chao_hoi":
            return self.greet(text)
        if intent == "tu_van_chon_nganh":
            t = normalize(text)
            if e.nganh and tu_ma_kb(e.nganh[0]) and any(c in t for c in ELIGIBILITY_CUES):
                return flows.start_flow("kiem_tra_dieu_kien", text, e, state, self, extra={"nganh": e.nganh[0]})
            if len(e.nganh) >= 2 and any(c in t for c in COMPARE_CUES) and not e.diem_mon:
                return self.compare_majors(e)   # "CNTT khác Sư phạm Tin chỗ nào?" – so sánh, không mở luồng
            return flows.start_flow("tu_van_nganh", text, e, state, self)
        if intent == "lo_trinh_hoc_tap":
            return flows.start_flow("lo_trinh", text, e, state, self)
        if intent in KB_INTENTS:
            return self.answer_from_kb(intent, text, e, state)
        return self.handoff(text, None)

    def greet(self, text: str) -> BotReply:
        t = normalize(text)
        if any(w in t for w in ("cảm ơn", "cám ơn", "thanks")):
            return BotReply("Không có gì đâu! Chúc bạn một mùa tuyển sinh thật thành công!")
        if any(w in t for w in ("tạm biệt", "bye")):
            return BotReply("Tạm biệt bạn, hẹn gặp lại!")
        return BotReply(
            f"Chào bạn! Mình là trợ lý tư vấn tuyển sinh của {self.kb.meta.get('khoa', 'Khoa CNTT')}. Mình có thể:\n"
            "- Trả lời về **điểm chuẩn, tổ hợp xét tuyển, học phí, học bổng, ký túc xá, chương trình đào tạo, "
            "việc làm, thủ tục nhập học**\n"
            "- **Tư vấn chọn ngành** (CNTT, Sư phạm Tin học, Công nghệ giáo dục) và kiểm tra bạn có "
            "**đủ điều kiện xét tuyển** không\n"
            "- Gợi ý **lộ trình đăng ký học phần** để ra trường đúng hạn")

    def answer_from_kb(self, intent: str, text: str, e: Entities, state: DialogueState) -> BotReply:
        t = normalize(text)
        if intent == "chuong_trinh_dao_tao" and any(c in t for c in COMPARE_CUES) and len(e.nganh) != 1:
            return self.compare_majors(e)

        nganh = e.nganh[0] if e.nganh else state.last_major
        res = self.kb.query(intent, nganh, e.nam)
        if not res.facts:
            return self.handoff(text, None, code="thieu_du_lieu",
                                reason=f"Hiện mình chưa có dữ liệu về {KB_INTENTS[intent]}"
                                + (f" ngành {self.kb.major_name(nganh)}" if nganh else "") + ".")
        head = ""
        if res.year_fallback:
            years = sorted({f["nam"] for f in res.facts if f.get("ap_dung_tu_nam") is None})
            head = (f"Mình chưa có số liệu năm {res.requested_year}; dưới đây là số liệu năm gần nhất "
                    f"({', '.join(map(str, years))}).\n\n")
        elif e.nam is None and intent in ("diem_chuan", "hoc_phi", "to_hop_xet_tuyen"):
            head = f"Số liệu mới nhất mình có (năm {max(f['nam'] for f in res.facts)}):\n\n"
        return BotReply(head + format_facts(res.facts), sources=res.facts)

    def handoff(self, text: str, pred, reason: str | None = None, code: str = "duoi_nguong") -> BotReply:
        """Chuyển cán bộ: trả lời lịch sự + liên hệ, ghi logs/handoff.csv (hàng đợi + dữ liệu bổ sung C3)."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / "handoff.csv"
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["thoi_gian", "cau_hoi", "y_dinh_du_doan", "do_tin_cay", "top_k", "ly_do"])
            w.writerow([dt.datetime.now().isoformat(timespec="seconds"), text,
                        pred.intent if pred else "", f"{pred.confidence:.3f}" if pred else "",
                        json.dumps(pred.top_k if pred else [], ensure_ascii=False),
                        code])
        msg = reason or "Câu hỏi này nằm ngoài phạm vi mình chắc chắn trả lời được."
        return BotReply(f"{msg} Mình đã **chuyển câu hỏi đến cán bộ tư vấn** của Khoa. "
                        f"Bạn có thể liên hệ trực tiếp:\n\n{self.kb.contact_text()}",
                        intent="chuyen_can_bo", handoff=True)

    @staticmethod
    def _user_summary(user: dict) -> str:
        bits = []
        if user.get("phuong_thuc"):
            bits.append(f"phương thức **{user['phuong_thuc']}**")
        if user.get("khu_vuc"):
            bits.append(f"khu vực **{user['khu_vuc']}**")
        mon = [f"{TEN_MON[m]} {user[f'diem_{m}']:g}" for m in TEN_MON if user.get(f"diem_{m}") is not None]
        if mon:
            bits.append("điểm thi " + ", ".join(mon))
        if user.get("diem_dgnl") is not None:
            bits.append(f"ĐGNL {user['diem_dgnl']:g}, học bạ Tiếng Anh {user.get('HB_mon1')}, "
                        f"{TEN_MON.get(user.get('mon_hb2'), '?')} {user.get('HB_mon2')}")
        st = [TEN_SO_THICH[k] for k in SO_THICH if user.get(k)]
        dh = [TEN_DINH_HUONG[k] for k in DINH_HUONG if user.get(k)]
        if st:
            bits.append("thích **" + ", ".join(st) + "**")
        if dh:
            bits.append("muốn làm **" + ", ".join(dh) + "**")
        return "; ".join(bits) or "(chưa có thông tin)"

    def advise(self, user: dict) -> BotReply:
        kq = c2.tu_van(user)
        text = f"Thông tin bạn đã nhập: {self._user_summary(user)}.\n\n" + c2.markdown_tu_van(kq)
        return BotReply(text, intent="tu_van_chon_nganh", sources=[nguon_trich_dan()],
                        debug={"goi_y": [(g.nganh, g.muc, g.diem_phu_hop) for g in kq.goi_y],
                               "so_luat_kich_hoat": len(kq.forward.fired) if kq.forward else 0})

    def check_eligibility(self, nganh_kb: str, user: dict) -> BotReply:
        x = tu_ma_kb(nganh_kb) or nganh_kb
        kq = c2.kiem_tra_dieu_kien(user, x)
        text = (f"**Kiểm tra điều kiện xét tuyển ngành {ten_nganh(x)}**  \n"
                f"Thông tin bạn đã nhập: {self._user_summary(user)}.\n\n" + c2.markdown_kiem_tra(kq))
        return BotReply(text, intent="tu_van_chon_nganh", sources=[nguon_trich_dan()],
                        debug={"ket_luan": kq.ket_luan, "can_hoi": kq.can_hoi})

    @staticmethod
    def du_kien_con_thieu(nganh_kb: str, user: dict) -> list[str]:
        return c2.kiem_tra_dieu_kien(user, tu_ma_kb(nganh_kb) or nganh_kb).can_hoi

    def make_plan_from_slots(self, slots: dict) -> BotReply:
        def mo_rong(ds):
            out = set()
            for m in ds or []:
                out |= set(self.hk1) if m == "@HK1" else {m}
            return out
        rot = mo_rong(slots.get("bi_rot"))
        return self.make_plan(da_dat=mo_rong(slots.get("da_dat")) - rot, rot=rot,
                              ky=int(slots.get("ky") or 1), hoc_vuot=bool(slots.get("hoc_vuot")))

    def make_plan(self, da_dat: set[str], rot: set[str] = frozenset(), ky: int = 1,
                  hoc_vuot: bool = False) -> BotReply:
        intent = "lo_trinh_hoc_tap"
        if not self.courses:
            return BotReply("Chưa có dữ liệu học phần (`data/hoc_phan.csv`).", intent=intent)
        loi = kiem_tra_dau_vao(self.courses, set(da_dat), set(rot), ky)
        if loi:
            return BotReply("Thông tin bạn nhập chưa hợp lệ:\n" + "\n".join(f"- {x}" for x in loi) +
                            "\n\nBạn kiểm tra lại rồi gõ **\"lộ trình học\"** để nhập lại nhé.", intent=intent)
        bt = tao_bai_toan(self.courses, set(da_dat), set(rot), ky, hoc_vuot)
        max_tc = MAX_TC_HOC_VUOT if hoc_vuot else MAX_TC_BINH_THUONG
        info = (f"Bắt đầu từ **{ten_hoc_ky(ky)}** · tối đa **{max_tc} tín chỉ/kỳ**"
                f"{' (học vượt)' if hoc_vuot else ''} · đã đạt {len(da_dat)} học phần"
                f"{f' · rớt {len(rot)} học phần' if rot else ''} · còn **{bt.tin_chi_con_lai(bt.trang_thai_dau())} tín chỉ**.")
        kq_dp = dieu_phoi.lap_lo_trinh(bt)
        kq = kq_dp.ket_qua
        if kq.lo_trinh is None:
            return BotReply(f"{info}\n\nMình chưa tìm được lộ trình phù hợp. Bạn nên gặp cố vấn học tập để được hỗ trợ.",
                            intent=intent)
        if not kq.lo_trinh:
            return BotReply(f"{info}\n\nBạn đã hoàn thành toàn bộ học phần mục tiêu!", intent=intent)

        rows = ["| Học kỳ | Học phần | Tín chỉ |", "|---|---|---|"]
        for hk, tap in kq.lo_trinh:
            mon = "; ".join(f"{m} – {self.courses[m].ten}" + (" *(học lại)*" if m in bt.hoc_phan_rot else "")
                              for m in sorted(tap, key=lambda x: self.courses[x].stt)) or "*(chờ kỳ sau)*"
            nhan = " (Trường xếp)" if hk in bt.truong_xep else ""
            rows.append(f"| {ten_hoc_ky(hk)}{nhan} | {mon} | {sum(self.courses[m].tin_chi for m in tap)} |")
        ket_luan = ("Đây là lộ trình **ít học kỳ nhất** để hoàn thành chương trình." if kq.toi_uu else
                    "Đây là lộ trình tốt nhất mình tìm được trong thời gian cho phép, có thể chưa phải ít học kỳ "
                    "nhất. Bạn nên trao đổi thêm với cố vấn học tập.")
        text = (f"{info}\n\n**Lộ trình đề xuất: {kq.so_ky} học kỳ** "
                f"(đến hết {ten_hoc_ky(kq.lo_trinh[-1][0])})\n\n" + "\n".join(rows) + f"\n\n{ket_luan}"
                f"\n\nNguồn: {NGUON_CTDT} – năm áp dụng {NAM_AP_DUNG}")
        # Các giả định của mô hình C1 (GIA_DINH trong src/planner/model.py) được trình bày trong tài liệu,
        # không in ra cho người dùng.
        return BotReply(text, intent=intent, sources=[{"nguon": NGUON_CTDT, "nam": NAM_AP_DUNG}],
                        debug={"thuat_toan": kq.thuat_toan, "so_ky": kq.so_ky})


def module_status(classifier=None, kb: KnowledgeBase | None = None) -> dict[str, str]:
    """Trạng thái các mô-đun – hiện ở sidebar để kiểm tra trước khi demo."""
    out: dict[str, str] = {}
    try:
        from ...planner import a_sao, nhanh_can  # noqa: F401
        courses = doc_du_lieu()
        out["C1 – Lộ trình (A*, nhánh cận)"] = f"sẵn sàng · {len(courses)} học phần"
    except Exception as exc:  # hiển thị lỗi thay vì làm sập giao diện
        out["C1 – Lộ trình (A*, nhánh cận)"] = f"lỗi: {exc}"
    try:
        from ...advisor import inference
        from ...advisor.rules import RULES
        assert callable(inference.forward_chaining) and callable(inference.backward_chaining)
        out["C2 – Hệ luật (suy diễn tiến/lùi)"] = f"sẵn sàng · {len(RULES)} luật"
    except Exception as exc:
        out["C2 – Hệ luật (suy diễn tiến/lùi)"] = f"lỗi: {exc}"
    if classifier is not None:
        name = getattr(classifier, "name", "?")
        out["C3 – Phân loại ý định"] = (f"{name}" + (" · CHƯA có mô hình đã huấn luyện"
                                                       if name.startswith("keyword") else ""))
    if kb is not None:
        chua = sum(not f.get("da_kiem_chung", False) for f in kb.facts)
        out["C4 – Cơ sở tri thức"] = f"{len(kb.facts)} mục · {chua} mục chưa đối chiếu nguồn chính thức"
    return out


__all__ = ["ChatEngine", "module_status", "SO_THICH", "DINH_HUONG"]
