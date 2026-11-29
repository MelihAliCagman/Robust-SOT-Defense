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

Her kare için sonuç sözlüğü: box [x, y, w, h], state, score, ncc.
Kapanma kararı varsayılan olarak skor eşiğidir; öğrenilmiş güven ağı gate parametresiyle verilir.
"""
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


def _try_reacquire(frame, tracker, kalman, templates, predicted_box, cfg, identity=None):
    """Tahminin çevresinde hedefi arar; takipçiyi seçilen adayda başlatıp doğrular.

    Şablon benzerliği eşiği geçen adaylar arasından, kimlik kontrolü varsa ona en çok benzeyen (ve
    kimlik eşiğini geçen), yoksa şablon benzerliği en yüksek olan denenir.
    Döner: (aday_kutu veya None, takipçi skoru, en yüksek ncc). None ise doğrulama başarısızdır.
    """
    sigma = kalman.pos_sigma()
    win_w = cfg.search_base * kalman.w + cfg.search_k * sigma * 2 + SEARCH_MARGIN
    win_h = cfg.search_base * kalman.h + cfg.search_k * sigma * 2 + SEARCH_MARGIN
    found = _candidates(frame, templates, center(predicted_box), win_w, win_h, cfg)
    best_ncc = max((ncc for ncc, _ in found), default=-1.0)
    passed = [(ncc, box) for ncc, box in found if ncc >= cfg.redetect_thr]
    if identity is not None:
        ranked = [(identity.similarity(frame, box), box) for _, box in passed]
        passed = [(similarity, box) for similarity, box in ranked if similarity >= cfg.identity_thr]
    if not passed:
        return None, 0.0, best_ncc
    candidate = max(passed, key=lambda item: item[0])[1]
    tracker.init(frame, candidate)           # takipçiyi adayda yeniden başlat
    ok, _, score = tracker.update(frame)     # hemen doğrula (aynı karede: tek başına zayıf bir denetim)
    if ok and score >= cfg.redetect_score_thr:
        return candidate, score, best_ncc
    return None, 0.0, best_ncc


def run_pipeline(frames, init_box, tracker, cfg, redetect=True, gate=None, identity=None):
    """Güvenlik katmanlı takip (A1: redetect=False, A3: redetect=True).

    tracker: init ve update; cfg.keep_tracking açıksa ayrıca spawn() gerekir.

    gate(score, ncc, box, prev_box) -> True ise "güvenilir".
    gate verilmezse karar score >= cfg.score_thr ile alınır.
    identity: kimlik kontrolü (set_reference, similarity); eşiği cfg.identity_thr.
    """
    if cfg.confirm_frames < 1:
        raise ValueError("confirm_frames en az 1 olmalı")
    tracker.init(frames[0], init_box)
    kalman = Kalman2D(init_box, cfg.kalman_q_pos, cfg.kalman_q_vel, cfg.kalman_r, cfg.vel_decay)
    templ = _crop(frames[0], init_box)  # yeniden yakalamada aranan görüntü (güncellenir)
    first_templ = templ.copy()          # güven özelliği ve (istenirse) arama için sabit ilk görüntü
    if identity is not None:
        identity.set_reference(frames[0], init_box)

    def same_target(frame, box):
        return identity is None or identity.similarity(frame, box) >= cfg.identity_thr
    if gate is not None and hasattr(gate, "reset"):
        gate.reset()

    state, occluded_count, low_count, last_good = TRACKING, 0, 0, list(init_box)
    results = [_result(list(init_box), TRACKING, 1.0, 1.0)]

    def is_trusted(frame, ok, box, score):
        if not ok:
            return False
        if gate is not None:
            return gate(score, ncc_to_template(frame, box, first_templ), box, last_good)
        return score >= cfg.score_thr

    def accept(frame, box, score):
        """Güvenilen takipçi çıktısı: Kalman ve (skor çok yüksekse) aranan görüntü güncellenir."""
        nonlocal templ, last_good, low_count
        kalman.predict()
        kalman.update(box)
        last_good, low_count = box, 0
        # şablon yalnızca çok güvenilen (ve kimliği uyan) karede güncellenir
        if score >= cfg.template_update_thr and same_target(frame, box):
            crop = _crop(frame, box)
            if crop.size:
                templ = crop
        results.append(_result(box, TRACKING, score, 0.0))

    for frame in frames[1:]:
        if state == TRACKING:
            ok, box, score = tracker.update(frame)
            if is_trusted(frame, ok, box, score):
                accept(frame, box, score)
                continue
            low_count += 1
            if low_count < cfg.confirm_frames:  # alarm henüz kesinleşmedi
                predicted_box = kalman.predict()
                results.append(_result(box if ok else predicted_box, TRACKING, score, 0.0))
            else:
                state, occluded_count = OCCLUDED, 0
                results.append(_result(kalman.predict(damp=True), OCCLUDED, score, 0.0))
            continue

        # kapanma durumu
        shadow_score = 0.0
        if cfg.keep_tracking:  # takipçi arkada çalışır; kendi toparlanırsa ona dönülür
            ok, box, shadow_score = tracker.update(frame)
            if is_trusted(frame, ok, box, shadow_score) and same_target(frame, box):
                state = TRACKING
                accept(frame, box, shadow_score)
                continue

        occluded_count += 1
        if occluded_count > cfg.max_occluded_frames:  # pes et: arama yok, hedef kayıp
            results.append(_result(list(LOST_BOX), OCCLUDED, shadow_score, -1.0))
            continue

        predicted_box = kalman.predict(damp=True)
        candidate, score, ncc = None, 0.0, -1.0
        if redetect:
            # keep_tracking açıkken asıl takipçinin durumu bozulmasın diye aday ayrı takipçiyle sınanır
            verifier = tracker.spawn() if cfg.keep_tracking else tracker
            templates = [templ, first_templ] if cfg.search_first_template else [templ]
            candidate, score, ncc = _try_reacquire(frame, verifier, kalman, templates, predicted_box, cfg, identity)

        if candidate is None:
            results.append(_result(predicted_box, OCCLUDED, shadow_score, ncc))
        else:
            tracker = verifier
            kalman.update(candidate)
            last_good, state, low_count = candidate, TRACKING, 0
            if gate is not None and hasattr(gate, "reset"):
                gate.reset()  # takipçi yeniden başladı: kapı kapanma öncesi geçmişi unutsun
            results.append(_result(candidate, TRACKING, score, ncc))
    return results
