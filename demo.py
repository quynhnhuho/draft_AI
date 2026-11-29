"""Demo không giao diện – chạy Chức năng 1, 2, 3 CHỈ VỚI dữ liệu mẫu trong data/sample/ và mô hình trong models/.

    python demo.py                      # cả 3 chức năng (khoảng 10–40 giây trên CPU, lần đầu nạp TensorFlow lâu hơn)
    python demo.py c1                   # chỉ Chức năng 1 (tương tự c2, c3; ghép được: python demo.py c1 c3)
    python demo.py --luu ket_qua.txt    # đồng thời lưu toàn bộ kết quả ra file

  C1 – Lập lộ trình học (src/planner): mô hình bài toán; 3 tình huống × 3 thuật toán (BFS, A*, quay lui – nhánh
       cận): chi phí (số học kỳ), số nút mở rộng / sinh, thời gian; lộ trình chi tiết; tự kiểm tra lộ trình thỏa
       mọi ràng buộc; 1 tình huống dữ liệu nhập sai.
  C2 – Tư vấn chọn ngành (src/advisor): tham số tuyển sinh; suy diễn tiến (bảng điểm xét tuyển, luật kích hoạt,
       ngành gợi ý, xếp hạng); gợi ý chỉ theo sở thích; suy diễn lùi (chuỗi chứng minh / điều kiện thất bại /
       dữ kiện cần hỏi thêm); ID3 hai tầng + cây scikit-learn và tập luật rút trích trên bảng khảo sát.
  C3 – Phân loại ý định (src/nlu + models/): tiền xử lý tiếng Việt; so sánh 4 mô hình lúc huấn luyện; đánh giá
       mô hình Keras đã huấn luyện trên 99 câu test + 41 câu ngoài phạm vi (không dùng khi huấn luyện): accuracy,
       macro F1, P/R/F1 từng ý định, câu dự đoán sai, ảnh hưởng của ngưỡng τ; ví dụ dự đoán.

Chỉ dùng CPU, không cần khóa API, không cần Internet. Chức năng 4 (chatbot web): python -m src.app
"""
from __future__ import annotations

import io
import json
import os
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")       # bớt log của TensorFlow
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
for stream in (sys.stdout, sys.stderr):                  # in được tiếng Việt trên cửa sổ lệnh Windows
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "sample"
sys.path.insert(0, str(ROOT))
# C2 đọc tham số tuyển sinh từ bản mẫu (giống hệt data/tuyen_sinh_2026.json) → demo chỉ cần data/sample/
os.environ.setdefault("TUYEN_SINH_JSON", str(SAMPLE / "tuyen_sinh_2026.json"))

GIOI_HAN_MS = 60_000   # mỗi thuật toán tối đa 60 giây/tình huống (thực tế < 1 giây)
TINH_HUONG = json.loads((SAMPLE / "tinh_huong.json").read_text(encoding="utf-8"))


def tieu_de(s: str) -> None:
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


def muc(s: str) -> None:
    print(f"\n--- {s}")


def phien_ban(goi: str) -> str:
    try:
        return metadata.version(goi)
    except metadata.PackageNotFoundError:
        return "chưa cài"


def gioi_thieu() -> None:
    tieu_de("HCMUE FIT CHAT – DEMO CHỨC NĂNG 1–3 TRÊN DỮ LIỆU MẪU (Nhóm 31 – Đề 03)")
    print(f"Python {platform.python_version()} · {platform.system()} {platform.machine()} · "
          + " · ".join(f"{g} {phien_ban(g)}" for g in
                       ("numpy", "pandas", "scikit-learn", "tensorflow", "keras", "underthesea")))
    print("Dữ liệu mẫu (data/sample/):")
    mo_ta = {"hoc_phan.csv": "C1 – danh mục học phần (CTĐT, QĐ 2619/QĐ-ĐHSP)",
             "tinh_huong.json": "C1, C2 – tình huống đầu vào do nhóm đặt",
             "tuyen_sinh_2026.json": "C2 – tổ hợp, mức ưu tiên, ngưỡng, điểm chuẩn 2026",
             "survey.csv": "C2 – bảng khảo sát cho ID3",
             "intents_test.csv": "C3 – câu test, KHÔNG dùng khi huấn luyện",
             "out_of_scope_test.csv": "C3 – câu ngoài phạm vi, KHÔNG dùng khi huấn luyện"}
    for ten, mt in mo_ta.items():
        f = SAMPLE / ten
        so = (f"{sum(1 for _ in f.open(encoding='utf-8-sig')) - 1} dòng" if f.suffix == ".csv"
              else f"{f.stat().st_size / 1024:.1f} KB")
        print(f"  {ten:<24} {so:>10}   {mt}")
    print("Mô hình đã huấn luyện (models/): intent_model.keras, tokenizer.json, labels.json, config.json, "
          "nb_pipeline.pkl, metrics_c3.json")


# ============================================================================== C1
def kiem_tra_lo_trinh(bt, lo_trinh) -> list[str]:
    """Tự kiểm tra lộ trình: kỳ liên tiếp, ≤ MAX_TC, học phần mở đúng kỳ, đã học đủ học phần học trước,
    đủ mọi học phần mục tiêu. Trả về danh sách vi phạm (rỗng = hợp lệ)."""
    loi, da_dat, ky_truoc = [], set(bt.da_hoan_thanh), bt.hoc_ky_bat_dau - 1
    for hk, tap in lo_trinh:
        if hk != ky_truoc + 1:
            loi.append(f"học kỳ không liên tiếp ({ky_truoc} → {hk})")
        tc = sum(bt.hoc_phan[m].tin_chi for m in tap)
        if tc > bt.max_tc:
            loi.append(f"HK{hk}: {tc} TC > {bt.max_tc}")
        da_hoc = da_dat | set(bt.hoc_phan_rot)
        for m in tap:
            hp = bt.hoc_phan[m]
            if not hp.mo_trong_ky(hk):
                loi.append(f"HK{hk}: {m} chỉ mở kỳ {hp.ky_mo}")
            if not hp.hoc_truoc <= da_hoc:
                loi.append(f"HK{hk}: {m} chưa học {', '.join(sorted(hp.hoc_truoc - da_hoc))}")
        da_dat |= set(tap)
        ky_truoc = hk
    if thieu := sorted(bt.muc_tieu - da_dat):
        loi.append(f"còn thiếu {', '.join(thieu)}")
    return loi


def demo_c1() -> None:
    from src.planner.a_sao import a_sao
    from src.planner.bfs import bfs
    from src.planner.model import (NAM_AP_DUNG, NGUON_CTDT, doc_du_lieu, hk1_co_dinh, kiem_tra_dau_vao,
                                   tao_bai_toan, ten_hoc_ky)
    from src.planner.nhanh_can import nhanh_can

    tieu_de("CHỨC NĂNG 1 – LẬP LỘ TRÌNH HỌC (tìm kiếm: BFS, A*, quay lui – nhánh cận)")
    ds = doc_du_lieu(SAMPLE / "hoc_phan.csv")
    print(f"Dữ liệu: {len(ds)} học phần, {sum(h.tin_chi for h in ds.values())} tín chỉ (data/sample/hoc_phan.csv); "
          f"{sum(1 for h in ds.values() if h.hoc_truoc)} học phần có điều kiện học trước.")
    print(f"Nguồn: {NGUON_CTDT} – năm áp dụng {NAM_AP_DUNG}")
    print("""Mô hình bài toán:
  Trạng thái  = (tập học phần đã đạt, học kỳ sắp đăng ký)
  Hành động   = chọn tập học phần mở trong kỳ, đã học đủ học phần học trước, tổng ≤ MAX_TC (18; 22 khi học vượt);
                HK1 do Trường xếp cố định: """ + ", ".join(sorted(hk1_co_dinh(ds), key=lambda m: ds[m].stt)) + """
  Đích        = đạt toàn bộ học phần mục tiêu;  chi phí = số học kỳ (mỗi kỳ chi phí 1)
  Heuristic   = h(n) = ⌈tín chỉ còn phải học / MAX_TC⌉ (chấp nhận được: mỗi kỳ học tối đa MAX_TC tín chỉ)""")

    for th in TINH_HUONG["lo_trinh"]:
        bt = tao_bai_toan(ds, set(th["da_dat"]), set(th["rot"]), th["hoc_ky"], th["hoc_vuot"])
        muc(th["ten"])
        print(f"    Đầu vào: bắt đầu {ten_hoc_ky(th['hoc_ky'])}, tối đa {bt.max_tc} TC/kỳ, đã đạt {len(th['da_dat'])} "
              f"học phần{', rớt ' + ', '.join(th['rot']) if th['rot'] else ''}; còn "
              f"{bt.tin_chi_con_lai(bt.trang_thai_dau())} TC, h(trạng thái đầu) = {bt.h(bt.trang_thai_dau())} kỳ")
        print(f"    {'Thuật toán':<12}{'Chi phí (số kỳ)':>16}{'Nút mở rộng':>14}{'Nút sinh':>11}{'Thời gian':>12}"
              "  Tối ưu   Lộ trình hợp lệ")
        ket_qua = {}
        for f in (bfs, a_sao, nhanh_can):
            kq = f(bt, gioi_han_ms=GIOI_HAN_MS)
            ket_qua[kq.thuat_toan] = kq
            vi_pham = kiem_tra_lo_trinh(bt, kq.lo_trinh) if kq.lo_trinh is not None else ["không tìm được"]
            print(f"    {kq.thuat_toan:<12}{str(kq.so_ky):>16}{kq.so_nut_mo_rong:>14}{kq.so_nut_sinh:>11}"
                  f"{kq.thoi_gian_ms:>9.1f} ms  {'có' if kq.toi_uu else 'chưa chắc':<8} "
                  f"{'đạt' if not vi_pham else 'LỖI: ' + '; '.join(vi_pham)}")
        so_ky = {k.so_ky for k in ket_qua.values()}
        bfs_mo = ket_qua["BFS"].so_nut_mo_rong
        a_mo = next(k for k in ket_qua.values() if k.thuat_toan.startswith("A")).so_nut_mo_rong
        so_sanh = (f"ít hơn {bfs_mo / max(a_mo, 1):.0f} lần nhờ heuristic" if bfs_mo >= 2 * a_mo else
                   "gần bằng BFS: khi học vượt, h(n) nhỏ so với số kỳ thật nên heuristic cắt được ít nhánh")
        print(f"    → {'Ba thuật toán cùng ra' if len(so_ky) == 1 else 'CẢNH BÁO: khác nhau –'} "
              f"{min(s for s in so_ky if s)} học kỳ; A* mở rộng {a_mo} nút so với {bfs_mo} nút của BFS ({so_sanh}).")
        kq = next(k for k in ket_qua.values() if k.thuat_toan.startswith("A"))
        print("    Lộ trình đề xuất (A*):")
        for hk, tap in kq.lo_trinh:
            nhan = " (Trường xếp)" if hk in bt.truong_xep else ""
            mon = "; ".join(f"{m} {ds[m].ten}" + (" [học lại]" if m in bt.hoc_phan_rot else "")
                            for m in sorted(tap, key=lambda m: ds[m].stt)) or "(chờ kỳ sau)"
            print(f"      {ten_hoc_ky(hk) + nhan:<34} {sum(ds[m].tin_chi for m in tap):>2} TC  {mon}")

    for th in TINH_HUONG["lo_trinh_khong_hop_le"]:
        muc(th["ten"])
        loi = kiem_tra_dau_vao(ds, set(th["da_dat"]), set(th["rot"]), th["hoc_ky"])
        print("    Kiểm tra dữ liệu nhập → không lập lộ trình, báo lỗi để người dùng sửa:")
        for s in loi:
            print(f"      - {s}")


# ============================================================================== C2
def demo_c2() -> None:
    import pandas as pd
    from sklearn.tree import DecisionTreeClassifier

    from src.advisor.diem import lam_tron
    from src.advisor.kiem_chung_sklearn import NHAN, TEN, do_loi, entropy, rut_luat
    from src.advisor.rules import RULES
    from src.advisor.tham_so import DATA_PATH, MUC_UU_TIEN, NAM, NGANH, NGUON, TO_HOP, TEN_MON, ten_nganh
    from src.advisor.tu_van import CAU_HOI, kiem_tra_dieu_kien, nganh_theo_so_thich, tu_van

    tieu_de("CHỨC NĂNG 2 – TƯ VẤN CHỌN NGÀNH (hệ luật, suy diễn tiến / lùi, ID3)")
    print(f"Tập luật: {len(RULES)} luật (src/advisor/rules.py). Tham số: {DATA_PATH.relative_to(ROOT)}")
    print(f"Nguồn: {NGUON['nguon']} – năm áp dụng {NAM}")
    print("Tổ hợp: " + "; ".join(f"{t} = {'+'.join(TEN_MON[m] for m in ms)}" for t, ms in TO_HOP.items()))
    print("Điểm ưu tiên khu vực: " + ", ".join(f"{k} +{v}" for k, v in MUC_UU_TIEN.items()))
    print(f"    {'Ngành':<22}{'Ngưỡng THPT':>12}{'Chuẩn THPT':>12}{'Ngưỡng ĐGNL':>13}{'Chuẩn ĐGNL':>12}")
    for n in NGANH.values():
        print(f"    {n['ten']:<22}{n['nguong']['THPT']:>12}{n['diem_chuan']['THPT']:>12}"
              f"{n['nguong']['DGNL']:>13}{n['diem_chuan']['DGNL']:>12}")

    for ca in TINH_HUONG["tu_van_nganh"]:
        kq = tu_van(ca["user"])
        muc(ca["ten"])
        if kq.loi:
            print("    Lỗi dữ liệu:", "; ".join(kq.loi))
            continue
        if kq.diem:
            print(f"    {'Tổ hợp':<8}{'Tổng':>8}{'Ưu tiên':>9}{'DXT':>8}  Ghi chú")
            for r in kq.diem:
                print(f"    {r.to_hop:<8}{lam_tron(r.tong):>8}{lam_tron(r.dut):>9}{r.dxt:>8}  "
                      f"{'điểm liệt – loại (R9)' if r.diem_liet else 'dùng được'}")
        if kq.best:
            print(f"    DXT_best = {kq.best[1]} (tổ hợp {kq.best[0]})")
        print(f"    Suy diễn tiến: {len(kq.forward.fired)} lần kích hoạt luật, theo thứ tự:")
        for i, lan in enumerate(kq.forward.fired, 1):
            print(f"      {i:>2}. {lan}")
        if kq.goi_y:
            print("    Kết luận – ngành gợi ý (xếp theo điểm phù hợp):")
            for g in kq.goi_y:
                tp = g.thanh_phan
                print(f"      {ten_nganh(g.nganh):<22} mức: {g.ten_muc:<13} khả năng trúng tuyển: {g.kha_nang:<10} "
                      f"điểm phù hợp {g.diem_phu_hop} (sở thích {tp['nhom_nganh']} + khớp mạnh {tp['khop_manh']} "
                      f"+ nghề {tp['nghe_phu_hop']} + khả năng cao {tp['kha_nang_cao']}); DXT_best − chuẩn = {g.chenh:+}")
        for tb in kq.thong_bao:
            print("    " + tb.replace("**", "").replace("\n  ", "\n    ").replace("\n", "\n    "))

    for ca in TINH_HUONG["so_thich"]:
        muc(f"Suy diễn tiến chỉ với sở thích (R19–R24) – {ca['ten']}")
        for x, manh, giai_thich in nganh_theo_so_thich(ca["user"]):
            print(f"      {ten_nganh(x):<22} {'phù hợp nhất' if manh else 'phù hợp':<13} ({giai_thich})")

    for ca in TINH_HUONG["kiem_tra_dieu_kien"]:
        kq = kiem_tra_dieu_kien(ca["user"], ca["nganh"])
        muc(ca["ten"])
        print(f"    Mục tiêu: du_dk({ca['nganh']}) → Kết luận: {kq.ket_luan}")
        if kq.lui.proven:
            print("    Chuỗi chứng minh:")
            for buoc in kq.lui.proof:
                print(f"      {buoc}")
            print(f"    Khả năng trúng tuyển: {'Cao' if kq.kha_nang.proven else 'Trung bình'}")
        elif kq.lui.missing:
            print("    Chưa đủ dữ kiện – chatbot sẽ hỏi lần lượt: " + "; ".join(CAU_HOI.get(k, k) for k in kq.can_hoi))
        else:
            for s in kq.lui.that_bai[:6]:
                print(f"      thất bại: {s}")
            if kq.lui.thieu_diem is not None:
                print(f"      còn thiếu {kq.lui.thieu_diem} điểm so với ngưỡng")

    df = pd.read_csv(SAMPLE / "survey.csv")
    muc(f"ID3 trên bảng khảo sát ({len(df)} mẫu, data/sample/survey.csv; nhãn {NHAN} = ngành)")
    print(f"    Tầng 1: H(S) = {entropy(df[NHAN]):.4f}")
    ig = {a: do_loi(df, a) for a in TEN}
    for a, v in ig.items():
        print(f"      IG(S, {a} – {TEN[a]:<10}) = {v:.4f}")
    goc = max(ig, key=ig.get)
    print(f"    → Nút gốc: {goc} – {TEN[goc]}")
    print("    Tầng 2:")
    for gia_tri, g in df.groupby(goc):
        h = entropy(g[NHAN])
        if h == 0:
            print(f"      {goc} = {gia_tri}: H = 0 → lá '{g[NHAN].iloc[0]}' ({len(g)} mẫu)")
            continue
        ig2 = {a: do_loi(g, a) for a in TEN if a != goc}
        chon = max(ig2, key=ig2.get)
        print(f"      {goc} = {gia_tri}: H = {h:.4f}; " + ", ".join(f"IG({a}) = {v:.4f}" for a, v in ig2.items())
              + f" → chọn {chon} – {TEN[chon]}")
    X = pd.get_dummies(df[list(TEN)], prefix_sep="=")
    cay = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(X, df[NHAN])
    print(f"    Đối chiếu cây scikit-learn (entropy): tách đầu tiên {X.columns[cay.tree_.feature[0]]}, "
          f"đúng {int(round(cay.score(X, df[NHAN]) * len(df)))}/{len(df)} mẫu. Tập luật rút trích:")
    gia_tri = {a: list(df[a].unique()) for a in TEN}
    for i, (dk, nganh, n) in enumerate(rut_luat(cay, list(X.columns), gia_tri), 1):
        print(f"      L{i}: IF {' AND '.join(dk)} THEN Ngành = {nganh}   ({n} mẫu)")


# ============================================================================== C3
def demo_c3() -> None:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    from src.nlu.classifier import MODELS_DIR, load_classifier, load_threshold
    from src.nlu.preprocess import normalize, preprocess, word_segmenter

    tieu_de("CHỨC NĂNG 3 – PHÂN LOẠI Ý ĐỊNH (TensorFlow/Keras, mô hình đã huấn luyện)")
    print(f"Tiền xử lý (src/nlu/preprocess.py = Cell 3 notebook): NFC → chữ thường → vị trí dấu → bỏ ký tự đặc biệt "
          f"→ teencode, chính tả i/y → tách từ ({word_segmenter()}):")
    for s in ["Cho mk hỏi hp CNTT 1 năm bn tiền ạ?", "Kí túc xá có máy lạnh ko?", "Thủy thích ngành SP Tin, đk là gì?"]:
        print(f"    {s!r:<42} → {preprocess(s)!r}")
    print(f"    (normalize, chưa tách từ – dùng để trích thực thể: {normalize('Điểm chuẩn CNTT năm 2025?')!r})")

    ref = json.loads((MODELS_DIR / "metrics_c3.json").read_text(encoding="utf-8"))
    best = ref.get("best_model")
    n = ref.get("n_samples") or {}
    muc(f"So sánh mô hình lúc huấn luyện (notebooks/N31_De03_Train.ipynb → models/metrics_c3.json; "
        f"{n.get('dedup', '?')} câu trong phạm vi, {n.get('oos', '?')} câu ngoài phạm vi; chia train/val/test cố định)")
    print(f"    {'Mô hình':<12}{'Val acc':>9}{'Val F1':>9}{'Test acc':>10}{'Test F1':>9}{'τ':>7}")
    for ten, m in ref.get("models", {}).items():
        print(f"    {ten:<12}{m['val_acc']:>9.4f}{m['val_macro_f1']:>9.4f}{m['test_acc']:>10.4f}"
              f"{m['test_macro_f1']:>9.4f}{m['threshold']:>7.2f}"
              f"{'   ← mô hình chính (val F1 cao nhất)' if ten == best else ''}")

    t0 = time.perf_counter()
    clf = load_classifier()
    tau = load_threshold(classifier=clf)
    cfg = json.loads((MODELS_DIR / "config.json").read_text(encoding="utf-8"))
    muc(f"Nạp mô hình: {clf.name} – models/{cfg['model_file']} ({time.perf_counter() - t0:.1f} s) · "
        f"{len(clf.labels)} ý định · ngưỡng τ = {tau}")
    for w in getattr(clf, "warnings", []):
        print("CẢNH BÁO:", w)

    test = pd.read_csv(SAMPLE / "intents_test.csv")
    oos = pd.read_csv(SAMPLE / "out_of_scope_test.csv")
    p_in = clf.predict_proba([preprocess(t) for t in test["text"]])
    p_oos = clf.predict_proba([preprocess(t) for t in oos["text"]])
    y_pred = np.array([clf.labels[i] for i in p_in.argmax(1)])
    y = test["label"].to_numpy()
    acc = accuracy_score(y, y_pred)

    muc(f"Đánh giá trên {len(test)} câu test, {test['label'].nunique()} ý định (data/sample/intents_test.csv – "
        "không dùng khi huấn luyện)")
    print(f"    Accuracy = {acc:.4f}   Macro F1 = {f1_score(y, y_pred, average='macro'):.4f}")
    print("    " + classification_report(y, y_pred, digits=3, zero_division=0).replace("\n", "\n    "))
    sai = np.flatnonzero(y_pred != y)
    print(f"    {len(sai)} câu dự đoán sai:")
    for i in sai:
        print(f"      {test['text'][i][:58]!r:<62} thật: {y[i]:<20} đoán: {y_pred[i]:<20} ({p_in[i].max():.2f})")

    muc(f"Ảnh hưởng của ngưỡng τ (dưới τ → chuyển cán bộ); thêm {len(oos)} câu ngoài phạm vi "
        "(data/sample/out_of_scope_test.csv)")
    conf_in, conf_oos = p_in.max(1), p_oos.max(1)
    print(f"    {'τ':>6}{'Có trả lời':>12}{'Đúng / đã trả lời':>20}{'Chặn ngoài phạm vi':>21}")
    for t in sorted({0.5, 0.7, 0.8, 0.9, round(tau, 2)}):
        tl = conf_in >= t
        dung = np.mean(y_pred[tl] == y[tl]) if tl.any() else 0
        print(f"    {t:>6.2f}{tl.mean():>12.1%}{dung:>20.1%}{np.mean(conf_oos < t):>21.1%}"
              f"{'   ← τ đang dùng' if abs(t - tau) < 1e-9 else ''}")

    if best in ref.get("models", {}) and clf.name.startswith("keras"):
        ok = abs(ref["models"][best]["test_acc"] - acc) < 1e-6
        print(f"    Đối chiếu metrics_c3.json: test accuracy lúc huấn luyện {ref['models'][best]['test_acc']:.4f} "
              f"→ {'KHỚP (tiền xử lý lúc chạy giống lúc huấn luyện)' if ok else 'KHÁC – kiểm tra tiền xử lý / phiên bản thư viện'}")

    muc("Ví dụ dự đoán (top-3)")
    for s in ["Điểm chuẩn ngành CNTT năm 2025 là bao nhiêu?", "hp cntt 1 năm bn tiền", "ktx có máy lạnh không",
              "Em rớt môn thì nên đăng ký học phần nào?", "Thời tiết hôm nay thế nào?"]:
        p = clf.predict(s)
        ket = p.intent if p.confidence >= tau else "→ chuyển cán bộ (dưới τ)"
        top = ", ".join(f"{i} {c:.2f}" for i, c in p.top_k)
        print(f"    {s:<46} {ket:<26} [{top}]")


class _Tee(io.TextIOBase):
    """Ghi đồng thời ra màn hình và file (tùy chọn --luu)."""

    def __init__(self, *dich):
        self.dich = dich

    def write(self, s):
        for d in self.dich:
            d.write(s)
        return len(s)

    def flush(self):
        for d in self.dich:
            d.flush()


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Demo Chức năng 1–3 trên dữ liệu mẫu data/sample/ (không cần giao diện)")
    # không dùng choices=: argparse của Python 3.10/3.11 báo lỗi với nargs="*" khi không truyền tham số
    ap.add_argument("chuc_nang", nargs="*", metavar="{c1,c2,c3}", help="mặc định: cả ba")
    ap.add_argument("--luu", metavar="FILE", help="lưu toàn bộ kết quả ra file văn bản (UTF-8)")
    args = ap.parse_args(argv)
    chon = [c.lower() for c in args.chuc_nang] or ["c1", "c2", "c3"]
    if sai := [c for c in chon if c not in ("c1", "c2", "c3")]:
        ap.error(f"không có chức năng {', '.join(sai)} (chọn c1, c2, c3)")
    f_luu = open(args.luu, "w", encoding="utf-8") if args.luu else None
    stdout_goc = sys.stdout
    if f_luu:
        sys.stdout = _Tee(stdout_goc, f_luu)
    try:
        t0 = time.perf_counter()
        gioi_thieu()
        thoi_gian = {}
        for c in chon:
            t = time.perf_counter()
            {"c1": demo_c1, "c2": demo_c2, "c3": demo_c3}[c]()
            thoi_gian[c] = time.perf_counter() - t
            print(f"\n[Chức năng {c[1]}: {thoi_gian[c]:.1f} s]")
        tieu_de("TỔNG KẾT")
        print("  " + " · ".join(f"Chức năng {c[1]}: {s:.1f} s" for c, s in thoi_gian.items())
              + f" · tổng {time.perf_counter() - t0:.1f} s (CPU)")
        print("  Chức năng 4 – chatbot web tích hợp C1–C3: python -m src.app  → http://127.0.0.1:5000")
    finally:
        sys.stdout = stdout_goc
        if f_luu:
            f_luu.close()
            print(f"Đã lưu kết quả vào {args.luu}")


if __name__ == "__main__":
    main()
