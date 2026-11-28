"""Güven modeli mimarileri. Girdi (N, K, F) pencere, çıktı 2 sınıfın logitleri: [güvenilmez, güvenilir].

Yeni bir model eklemek için bir kurucu fonksiyon yazıp MODELS sözlüğüne koymak yeterlidir;
eğitim döngüsü (core/torch_trainer.py) hepsi için aynıdır.
"""
import torch
from torch import nn

OUTPUT_INIT_STD = 0.01  # son katman küçük başlar: başlangıçta iki sınıf eşit olası, kayıp yaklaşık ln 2


def _output_layer(inputs):
    layer = nn.Linear(inputs, 2)
    nn.init.normal_(layer.weight, std=OUTPUT_INIT_STD)
    nn.init.zeros_(layer.bias)
    return layer


def linear(K, F):
    """G1: doğrusal sınıflandırıcı. Cross-entropy kaybıyla softmax sınıflandırıcıdır."""
    return nn.Sequential(nn.Flatten(), _output_layer(K * F))


def mlp(K, F, hidden=(32, 16), dropout=0.0):
    """G2b: tam bağlı ağ (ReLU). dropout > 0 ise her gizli katmandan sonra uygulanır (yalnızca eğitimde)."""
    layers, size = [nn.Flatten()], K * F
    for width in hidden:
        layers += [nn.Linear(size, width), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        size = width
    return nn.Sequential(*layers, _output_layer(size))


class RecurrentClassifier(nn.Module):
    """G3: pencereyi sırayla okuyan ağ; karar son adımın gizli durumundan verilir.

    cell: "rnn" (tanh), "lstm" ya da "gru". Kapılı hücreler (LSTM, GRU) uzun bağımlılıklarda
    gradyanın kaybolmasını azaltır.
    """

    CELLS = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}

    def __init__(self, cell, F, hidden=32, layers=1):
        super().__init__()
        self.recurrent = self.CELLS[cell](F, hidden, num_layers=layers, batch_first=True)
        self.output = _output_layer(hidden)

    def forward(self, x):
        states, _ = self.recurrent(x)  # (N, K, hidden)
        return self.output(states[:, -1])


class TransformerClassifier(nn.Module):
    """G4: Transformer encoder. Her kare bir "belirteç"; kareler arasındaki ilişkiyi öz dikkat kurar.

    Öz dikkat sıradan habersiz olduğu için öğrenilen konum kodlaması eklenir. Katmanlar pre-norm
    düzenindedir (normalizasyon, dikkat ve ileri beslemeden önce). Pencere yalnızca geçmiş kareleri
    içerdiğinden dikkat maskesi gerekmez; karar son (şimdiki) karenin çıktısından verilir.
    """

    def __init__(self, K, F, width=32, heads=4, layers=2, feedforward=64, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(F, width)
        self.position = nn.Parameter(torch.zeros(1, K, width))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, feedforward, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.output = _output_layer(width)

    def forward(self, x):
        tokens = self.embed(x) + self.position
        return self.output(self.encoder(tokens)[:, -1])


def rnn(K, F, **options):
    return RecurrentClassifier("rnn", F, **options)


def lstm(K, F, **options):
    return RecurrentClassifier("lstm", F, **options)


def gru(K, F, **options):
    return RecurrentClassifier("gru", F, **options)


def transformer(K, F, **options):
    return TransformerClassifier(K, F, **options)


MODELS = {"linear": linear, "mlp": mlp, "rnn": rnn, "lstm": lstm, "gru": gru, "transformer": transformer}


def build_model(name, K, F, **options):
    if name not in MODELS:
        raise ValueError(f"Bilinmeyen model: {name!r} (seçenekler: {', '.join(MODELS)})")
    return MODELS[name](K, F, **options)
