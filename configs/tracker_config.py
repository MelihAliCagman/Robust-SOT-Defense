"""Tüm eşikler burada.

Varsayılanlar, OTB doğrulama sekanslarında karşılaştırılan ayarlardan en iyisidir
("esik:0.3,surdur,kimlik=siam,olcek"; kimlik modeli ve eşiği ayrıca verilir, bkz. core/identity.py).
score_thr, keep_tracking ve arama boyutları doğrulamada seçildi; diğer sayılar başlangıç değeridir ve
ayarlanmamıştır. Test sekanslarında bir kez ölçüldü (README); ayarlar sonradan değiştirilmedi.
"""
from dataclasses import dataclass


@dataclass
class Config:
    # güven kararı
    score_thr: float = 0.3             # skor bunun altındaysa kapanma şüphesi
    template_update_thr: float = 0.6   # aranan görüntü yalnızca skor bunun üstündeyken güncellenir
    confirm_frames: int = 1            # kapanma, art arda bu kadar güvenilmeyen kareden sonra ilan edilir
    keep_tracking: bool = True         # True: kapanmada takipçi arkada çalışmaya devam eder, toparlanırsa ona dönülür
    max_growth: float = 0.0            # > 0: kutu alanı son growth_frames güvenilen kutunun en eskisinin bu katını aşarsa güvenilmez
    growth_frames: int = 5             # max_growth'un karşılaştırdığı geçmişin uzunluğu (kare)

    # yeniden yakalama
    redetect_thr: float = 0.55         # şablon eşleşmesi (NCC) eşiği
    redetect_score_thr: float = 0.5    # adayda yeniden başlatılan takipçinin doğrulama eşiği
    search_base: float = 1.5           # arama penceresi = search_base * boyut + 2 * search_k * sigma + sabit pay
    search_k: float = 3.0
    max_occluded_frames: int = 300     # bu kadar kareden sonra aramaktan vazgeçilir
    search_scales: tuple = (0.8, 1.0, 1.25)  # aranan görüntünün denenecek boyut katsayıları
    search_first_template: bool = True  # True: güncel görüntünün yanında ilk karedeki temiz hedef de aranır

    # kimlik kontrolü (yalnızca run_pipeline'a identity verilirse kullanılır)
    identity_thr: float = 0.0          # bundan az benzeyen aday ve toparlanma reddedilir; yönteme özgüdür
    identity_patience: int = 0         # > 0: normal takipte art arda bu kadar kare kimlik eşiğin altındaysa kapanma ilan edilir (0: kapalı)

    # Kalman filtresi
    kalman_q_pos: float = 1.0          # süreç gürültüsü (konum)
    kalman_q_vel: float = 0.5          # süreç gürültüsü (hız)
    kalman_r: float = 4.0              # ölçüm gürültüsü (piksel^2)
    vel_decay: float = 0.97            # kapanmada kare başına hız sönümü


# İlk sürümün ayarı: Config(**FIRST_VERSION). README'deki sentetik veri sayıları bununla ölçüldü;
# selftest.py ve compare_gates.py o sayılar tekrarlanabilsin diye bunu kullanır.
FIRST_VERSION = {"score_thr": 0.45, "keep_tracking": False, "search_scales": (1.0,),
                 "search_first_template": False}
