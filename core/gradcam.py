"""Grad-CAM: kimlik ağı "aynı hedef mi" puanını görüntünün neresine dayanarak veriyor?

Açıklanan sayı, takipte kullanılanın aynısıdır: kırpıntının referansa kosinüs benzerliği.

    A        seçilen katmanın çıktısı (kanal sayısı K, boyut h x w)
    s        referans . f / |f|          (f: ağın çıktısı, referans birim uzunlukta)
    w_k      s'nin A_k'ye göre gradyanının h x w üzerinden ortalaması; |f| SABİT sayılır
    harita   ReLU( toplam_k w_k A_k ), en büyük değeri 1 olacak şekilde ölçeklenir

|f| neden sabit sayılıyor: normalleştirmenin de türevi alınırsa, görüntü referansa benzedikçe gradyan sıfıra
gider (referansın kendisinde tam sıfırdır) ve en büyük değerine göre ölçeklenen harita sayısal gürültü gösterir.
|f| sabitken layer4 haritası puanın konumlara göre tam dökümüdür: ResNet18'de layer4'ten sonra yalnızca
ortalama havuzlama olduğundan, ölçeklemeden önceki hücrelerin toplamı benzerliğe eşittir (bu durumda gradyan
her konumda aynıdır ve Grad-CAM, sınıf etkinleştirme haritasıyla (CAM) aynı sonucu verir).

ReLU nedeniyle harita yalnızca benzerliği ARTIRAN bölgeleri gösterir. Her harita kendi en büyük değerine göre
ölçeklendiğinden iki haritanın renk şiddeti birbiriyle karşılaştırılamaz; büyüklüğü benzerlik sayısı söyler.

Çözünürlük kabadır: 128 piksellik girdide layer4 haritası 4 x 4, layer3 haritası 8 x 8 hücredir.
Takip davranışını etkilemez; ağın ağırlıkları değişmez.
"""
import numpy as np


def similarity_map(identity, patch, layer="layer4", scaled=True):
    """identity: referansı ayarlanmış DeepIdentity (resnet veya siam); patch: BGR kırpıntı.

    Döner: (benzerlik, harita). harita: (h, w) float, 0..1. Benzerliği artıran bölge yoksa hepsi 0.
    scaled=False: harita en büyük değerine bölünmeden döner.
    """
    torch = identity.torch
    if identity.reference is None:
        raise RuntimeError("Önce set_reference çağrılmalı")
    captured = []
    handle = getattr(identity.network, layer).register_forward_hook(lambda module, inputs, output: captured.append(output))
    try:
        with torch.enable_grad():
            image = identity.to_input(patch).requires_grad_(True)  # ağırlıklar dondurulmuş olsa da gradyan aksın
            features = identity.network(image)[0]
            similarity = (features * identity.reference).sum() / features.norm().detach().clamp_min(1e-12)
            gradient = torch.autograd.grad(similarity, captured[0])[0]
    finally:
        handle.remove()
    activation = captured[0][0].detach()
    weights = gradient[0].mean(dim=(1, 2))
    heat = torch.relu((weights[:, None, None] * activation).sum(0))
    peak = float(heat.max())
    if scaled and peak > 0:
        heat = heat / peak
    return float(similarity.detach()), heat.cpu().numpy().astype(np.float32)


def saliency_map(identity, patch):
    """Vanilla saliency: benzerlik puanının girdi piksellerine göre gradyanının büyüklüğü.

    Grad-CAM'den farkı piksel çözünürlüğünde olması, ama gürültülü olmasıdır (küçük piksel değişimlerine duyarlılık
    gösterir, "neye bakıyor"un güvenilir kanıtı değildir). Puan, Grad-CAM'deki gibi özellik uzunluğu sabit
    sayılarak tanımlanır. Döner: (benzerlik, harita (S, S), 0..1; %99'luk dilime göre ölçeklenir).
    """
    torch = identity.torch
    if identity.reference is None:
        raise RuntimeError("Önce set_reference çağrılmalı")
    with torch.enable_grad():
        image = identity.to_input(patch).requires_grad_(True)
        features = identity.network(image)[0]
        similarity = (features * identity.reference).sum() / features.norm().detach().clamp_min(1e-12)
        gradient = torch.autograd.grad(similarity, image)[0][0]
    magnitude = gradient.abs().max(dim=0).values.cpu().numpy()
    scale = float(np.quantile(magnitude, 0.99))
    return float(similarity.detach()), np.clip(magnitude / scale, 0, 1).astype(np.float32) if scale > 0 else magnitude
