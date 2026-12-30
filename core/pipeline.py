"""Takip durum makinesi.

TRACKING: takipçi çalışır. "Kapı" çıktıya güvenirse Kalman güncellenir. Güvenmediği kareler art arda
          cfg.confirm_frames sayısına ulaşınca kapanma ilan edilir; o ana kadar takipçinin kutusu
          gösterilir ama Kalman bu kutuyla beslenmez.
OCCLUDED: kutu Kalman tahminidir; büyüyen pencerede hedef aranır. Aday bulunur ve takipçi onu
          doğrularsa TRACKING durumuna dönülür.
          cfg.keep_tracking kapalıysa takipçi bu sırada durur. Açıksa arkada çalışmaya devam eder ve
          kapı yeniden güvenirse ona dönülür; adaylar ikinci bir takipçiyle sınanır.

Kimlik kontrolü (identity verilirse, bkz. core/identity.py): bulunan aday, arkada çalışan takipçinin
toparlanması ve aranan görüntünün güncellenmesi, ilk karedeki hedefe yeterince benzemiyorsa reddedilir.
cfg.identity_patience > 0 ise normal takipte de her karede bakılır: kutu art arda bu kadar kare hedefe
benzemezse kapanma ilan edilir. O ana kadar takipçinin kutusu gösterilir ama Kalman bu kutuyla beslenmez.

Her kare için sonuç sözlüğü: box [x, y, w, h], state, score, ncc.
iterate_pipeline sonuçları kare kare verir (canlı gösterim için); run_pipeline hepsini liste yapar.
Kapanma kararı varsayılan olarak skor eşiğidir; öğrenilmiş güven ağı gate parametresiyle verilir.
"""
from collections import deque

import cv2

from core.features import ncc_to_template
from core.kalman_tracker import Kalman2D
from utils.bbox_tools import center, clip_box

TRACKING, OCCLUDED = 0, 1
LOST_BOX = [0, 0, 0, 0]  # hedef kayıp
SEARCH_MARGIN = 40       # arama penceresine eklenen sabit pay (piksel)
MIN_TEMPLATE_SIDE = 4    # bundan küçük şablonla arama yapılmaz (piksel)


def _result(box, state, score, ncc):
    return dict(box=box, state=state, score=score, ncc=ncc)


def _crop(frame, box):
    height, width = frame.shape[:2]
    x, y, w, h = [int(round(v)) for v in clip_box(box, width, height)]
    return frame[y:y + h, x:x + w].copy()


def _match(frame, templ, center_xy, win_w, win_h):
    """Şablonu arama penceresinde eşler. Döner: (ncc, [x, y, w, h]); aranamazsa (-1, None)."""
    height, width = frame.shape[:2]
    th, tw = templ.shape[:2]
    cx, cy = center_xy
    x1, y1 = int(max(0, cx - win_w / 2)), int(max(0, cy - win_h / 2))
    x2, y2 = int(min(width, cx + win_w / 2)), int(min(height, cy + win_h / 2))
    too_small_window = x2 - x1 < tw + 1 or y2 - y1 < th + 1
    if too_small_window or tw < MIN_TEMPLATE_SIDE or th < MIN_TEMPLATE_SIDE:
        return -1.0, None
    response = cv2.matchTemplate(frame[y1:y2, x1:x2], templ, cv2.TM_CCOEFF_NORMED)
    _, best_score, _, (best_x, best_y) = cv2.minMaxLoc(response)
    return float(best_score), [x1 + best_x, y1 + best_y, tw, th]


def run_baseline(frames, init_box, tracker):
    """A0: hazır takipçi tek başına. Takipçi başarısız olursa kutu [0,0,0,0] (kayıp)."""
    tracker.init(frames[0], init_box)
    results = [dict(box=list(init_box), state=TRACKING, score=1.0)]
    for frame in frames[1:]:
        ok, box, score = tracker.update(frame)
        results.append(dict(box=box if ok else list(LOST_BOX), state=TRACKING, score=score))
    return results


def _candidates(frame, templates, center_xy, win_w, win_h, cfg):
    """Her şablon ve boyut için en iyi eşleşme: [(ncc, kutu), ...] (aranamayanlar atlanır)."""
    found = []
    for templ in templates:
        for scale in cfg.search_scales:
            scaled = templ
            if scale != 1.0:
                size = (max(1, int(round(templ.shape[1] * scale))), max(1, int(round(templ.shape[0] * scale))))
                scaled = cv2.resize(templ, size)
            ncc, box = _match(frame, scaled, center_xy, win_w, win_h)
            if box is not None:
                found.append((ncc, box))
    return found


def _try_reacquire(frame, tracker, kalman, templates, predicted_box, cfg, identity=None, trace=None):
    """Tahminin çevresinde hedefi arar; takipçiyi seçilen adayda başlatıp doğrular.

    Şablon benzerliği eşiği geçen adaylar arasından, kimlik kontrolü varsa ona en çok benzeyen (ve
    kimlik eşiğini geçen), yoksa şablon benzerliği en yüksek olan denenir.
    Döner: (aday_kutu veya None, takipçi skoru, en yüksek ncc). None ise doğrulama başarısızdır.
    trace: verilirse yalnızca gösterim için doldurulur (bkz. iterate_pipeline).
    """
    sigma = kalman.pos_sigma()
    win_w = cfg.search_base * kalman.w + cfg.search_k * sigma * 2 + SEARCH_MARGIN
    win_h = cfg.search_base * kalman.h + cfg.search_k * sigma * 2 + SEARCH_MARGIN
    found = _candidates(frame, templates, center(predicted_box), win_w, win_h, cfg)
    if trace is not None:
        cx, cy = center(predicted_box)
        trace.update(window=[cx - win_w / 2, cy - win_h / 2, win_w, win_h], candidates=[], event="aday_yok")
    best_ncc = max((ncc for ncc, _ in found), default=-1.0)
    passed = [(ncc, box) for ncc, box in found if ncc >= cfg.redetect_thr]
    if identity is not None:
        ranked = [(identity.similarity(frame, box), box) for _, box in passed]
        passed = [(similarity, box) for similarity, box in ranked if similarity >= cfg.identity_thr]
        if trace is not None:
            trace["candidates"] = [(box, similarity) for similarity, box in ranked]
            if ranked and not passed:
                trace["event"] = "kimlik_reddetti"
    elif trace is not None:
        trace["candidates"] = [(box, None) for _, box in passed]
    if not passed:
        return None, 0.0, best_ncc
    candidate = max(passed, key=lambda item: item[0])[1]
    tracker.init(frame, candidate)           # takipçiyi adayda yeniden başlat
    ok, _, score = tracker.update(frame)     # hemen doğrula (aynı karede: tek başına zayıf bir denetim)
    accepted = ok and score >= cfg.redetect_score_thr
    if trace is not None:
        trace.update(chosen=candidate, verify_score=score, event="bulundu" if accepted else "takipci_onaylamadi")
    if accepted:
        return candidate, score, best_ncc
    return None, 0.0, best_ncc


def run_pipeline(frames, init_box, tracker, cfg, redetect=True, gate=None, identity=None):
    """iterate_pipeline'ın bütün karelerdeki sonuçları (liste)."""
    return list(iterate_pipeline(frames, init_box, tracker, cfg, redetect, gate, identity))


def iterate_pipeline(frames, init_box, tracker, cfg, redetect=True, gate=None, identity=None, trace=None):
    """Güvenlik katmanlı takip (A1: redetect=False, A3: redetect=True). Her kare için bir sonuç üretir.

    frames: kare dizisi veya üreteci; kareler sırayla ve birer kez okunur.

    tracker: init ve update; cfg.keep_tracking açıksa ayrıca spawn() gerekir.

    gate(score, ncc, box, prev_box) -> True ise "güvenilir".
    gate verilmezse karar score >= cfg.score_thr ile alınır.
    identity: kimlik kontrolü (set_reference, similarity); eşiği cfg.identity_thr.
    trace: sözlük verilirse her sonuçtan önce o karenin ara bilgileriyle doldurulur; kararları etkilemez.
        event: baslangic | takip | supheli | kimlik_supheli | kimlik_kayboldu | kapandi | takipci_dondu | aday_yok | kimlik_reddetti |
               takipci_onaylamadi | bulundu | vazgecildi | arama_kapali
        template: aranan güncel görüntü. Kapanmada ayrıca predicted (Kalman kutusu), shadow (arkadaki
        takipçinin kutusu), shadow_trusted; arama yapıldıysa window, candidates [(kutu, kimlik
        benzerliği veya None)], chosen, verify_score. growth: kutu alanı aşırı büyüdüğü için güvenilmeyen
        karede büyüme oranı.
    """
    if cfg.confirm_frames < 1:
        raise ValueError("confirm_frames en az 1 olmalı")
    if cfg.identity_patience < 0:
        raise ValueError("identity_patience negatif olamaz")
    audit = identity is not None and cfg.identity_patience > 0  # normal takipte de kimlik denetimi
    unlike_count = 0  # normal takipte art arda kimliği uymayan kare sayısı
    frames = iter(frames)
    first_frame = next(frames)
    tracker.init(first_frame, init_box)
    kalman = Kalman2D(init_box, cfg.kalman_q_pos, cfg.kalman_q_vel, cfg.kalman_r, cfg.vel_decay)
    templ = _crop(first_frame, init_box)  # yeniden yakalamada aranan görüntü (güncellenir)
    first_templ = templ.copy()          # güven özelliği ve (istenirse) arama için sabit ilk görüntü
    if identity is not None:
        identity.set_reference(first_frame, init_box)

    def same_target(frame, box):
        return identity is None or identity.similarity(frame, box) >= cfg.identity_thr
    if gate is not None and hasattr(gate, "reset"):
        gate.reset()

    state, occluded_count, low_count, last_good = TRACKING, 0, 0, list(init_box)

    def note(event=None, **values):
        if trace is not None:
            if event is not None:
                trace["event"] = event
            trace.update(values, template=templ)

    sizes = deque([init_box[2] * init_box[3]], maxlen=max(1, cfg.growth_frames))  # son güvenilen kutuların alanı

    def grew(box):
        """Kutu alanı son güvenilen kutuların en eskisinin cfg.max_growth katını aştı mı (kapalıysa hep False)."""
        return cfg.max_growth > 0 and box[2] * box[3] > cfg.max_growth * sizes[0]

    def is_trusted(frame, ok, box, score):
        if not ok:
            return False
        if grew(box):
            note(growth=box[2] * box[3] / sizes[0])
            return False
        if gate is not None:
            return gate(score, ncc_to_template(frame, box, first_templ), box, last_good)
        return score >= cfg.score_thr

    def accept(frame, box, score):
        """Güvenilen takipçi çıktısı: Kalman ve (skor çok yüksekse) aranan görüntü güncellenir. Döner: sonuç."""
        nonlocal templ, last_good, low_count
        kalman.predict()
        kalman.update(box)
        last_good, low_count = box, 0
        sizes.append(box[2] * box[3])
        # şablon yalnızca çok güvenilen (ve kimliği uyan) karede güncellenir
        if score >= cfg.template_update_thr and same_target(frame, box):
            crop = _crop(frame, box)
            if crop.size:
                templ = crop
        return _result(box, TRACKING, score, 0.0)

    note("baslangic")
    yield _result(list(init_box), TRACKING, 1.0, 1.0)

    for frame in frames:
        if trace is not None:
            trace.clear()
        if state == TRACKING:
            ok, box, score = tracker.update(frame)
            if is_trusted(frame, ok, box, score):
                if audit and not same_target(frame, box):
                    unlike_count += 1
                    if unlike_count < cfg.identity_patience:
                        note("kimlik_supheli", predicted=kalman.predict(), identity_used=True)
                        yield _result(box, TRACKING, score, 0.0)
                    else:
                        state, occluded_count, unlike_count = OCCLUDED, 0, 0
                        predicted_box = kalman.predict(damp=True)
                        note("kimlik_kayboldu", predicted=predicted_box, identity_used=True)
                        yield _result(predicted_box, OCCLUDED, score, 0.0)
                    continue
                unlike_count = 0
                result = accept(frame, box, score)
                note("takip", identity_used=audit)
                yield result
                continue
            low_count += 1
            if low_count < cfg.confirm_frames:  # alarm henüz kesinleşmedi
                predicted_box = kalman.predict()
                note("supheli", predicted=predicted_box)
                yield _result(box if ok else predicted_box, TRACKING, score, 0.0)
            else:
                state, occluded_count, unlike_count = OCCLUDED, 0, 0
                predicted_box = kalman.predict(damp=True)
                note("kapandi", predicted=predicted_box)
                yield _result(predicted_box, OCCLUDED, score, 0.0)
            continue

        # kapanma durumu
        shadow_score = 0.0
        if cfg.keep_tracking:  # takipçi arkada çalışır; kendi toparlanırsa ona dönülür
            ok, box, shadow_score = tracker.update(frame)
            trusted = is_trusted(frame, ok, box, shadow_score)
            note(shadow=box if ok else None, shadow_trusted=trusted)
            if trusted and same_target(frame, box):
                state = TRACKING
                result = accept(frame, box, shadow_score)
                note("takipci_dondu")
                yield result
                continue

        occluded_count += 1
        if occluded_count > cfg.max_occluded_frames:  # pes et: arama yok, hedef kayıp
            note("vazgecildi")
            yield _result(list(LOST_BOX), OCCLUDED, shadow_score, -1.0)
            continue

        predicted_box = kalman.predict(damp=True)
        candidate, score, ncc = None, 0.0, -1.0
        note("arama_kapali", predicted=predicted_box)
        if redetect:
            # keep_tracking açıkken asıl takipçinin durumu bozulmasın diye aday ayrı takipçiyle sınanır
            verifier = tracker.spawn() if cfg.keep_tracking else tracker
            templates = [templ, first_templ] if cfg.search_first_template else [templ]
            candidate, score, ncc = _try_reacquire(frame, verifier, kalman, templates, predicted_box, cfg, identity,
                                                   trace)

        if candidate is None:
            yield _result(predicted_box, OCCLUDED, shadow_score, ncc)
        else:
            tracker = verifier
            kalman.update(candidate)
            last_good, state, low_count = candidate, TRACKING, 0
            sizes.clear()
            sizes.append(candidate[2] * candidate[3])
            if gate is not None and hasattr(gate, "reset"):
                gate.reset()  # takipçi yeniden başladı: kapı kapanma öncesi geçmişi unutsun
            yield _result(candidate, TRACKING, score, ncc)
