"""G2a: iki katmanlı tam bağlı ağ, yalnızca NumPy; geri yayılım elle yazılmıştır.

    girdi x (D)  ->  a = x W1 + b1  ->  h = ReLU(a)  ->  s = h W2 + b2  ->  p = softmax(s)
    kayıp L = ortalama(-log p[doğru sınıf]) + (reg / 2) (||W1||^2 + ||W2||^2)

Geri yayılım, zincir kuralını sondan başa uygular:
    dL/ds  = (p - y_tek_sıcak) / N                softmax + cross-entropy birlikte
    dL/dW2 = h^T dL/ds + reg W2        dL/db2 = sütun toplamı(dL/ds)
    dL/dh  = dL/ds W2^T
    dL/da  = dL/dh * (a > 0)                       ReLU kapısı: yalnızca açık nöronlardan gradyan geçer
    dL/dW1 = x^T dL/da + reg W1        dL/db1 = sütun toplamı(dL/da)

gradient_check bu türevleri sayısal türevle karşılaştırır. Arayüz TorchConfidenceModel ile aynıdır
(K, fit, predict_proba), bu yüzden aynı deneylerde karşılaştırılabilir.
"""
import numpy as np

MIN_IMPROVEMENT = 1e-4  # erken durdurmada "iyileşme" sayılan en küçük kayıp düşüşü


def softmax(scores):
    shifted = scores - scores.max(1, keepdims=True)  # taşmayı önler, sonucu değiştirmez
    exponent = np.exp(shifted)
    return exponent / exponent.sum(1, keepdims=True)


def initialize(inputs, hidden, seed=0):
    """He başlatma (ReLU için); çıkış katmanı küçük başlar ki başlangıç kaybı ln 2 olsun."""
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.standard_normal((inputs, hidden)) * np.sqrt(2.0 / inputs), "b1": np.zeros(hidden),
        "W2": rng.standard_normal((hidden, 2)) * 0.01, "b2": np.zeros(2),
    }


def forward(params, x):
    """x: (N, D). Döner: (olasılıklar (N, 2), geri yayılımda gereken ara değerler)."""
    a = x @ params["W1"] + params["b1"]
    h = np.maximum(a, 0)
    scores = h @ params["W2"] + params["b2"]
    return softmax(scores), (x, a, h)


def loss_and_gradients(params, x, y, reg=0.0):
    """Döner: (kayıp, {parametre adı: kayba göre türevi})."""
    n = len(x)
    probabilities, (x, a, h) = forward(params, x)
    data_loss = -np.log(np.clip(probabilities[np.arange(n), y], 1e-300, None)).mean()
    loss = data_loss + 0.5 * reg * ((params["W1"] ** 2).sum() + (params["W2"] ** 2).sum())

    d_scores = probabilities.copy()
    d_scores[np.arange(n), y] -= 1
    d_scores /= n
    d_hidden = d_scores @ params["W2"].T
    d_a = d_hidden * (a > 0)
    gradients = {
        "W2": h.T @ d_scores + reg * params["W2"], "b2": d_scores.sum(0),
        "W1": x.T @ d_a + reg * params["W1"], "b1": d_a.sum(0),
    }
    return float(loss), gradients


def gradient_check(params, x, y, reg=0.0, step=1e-6, samples=40, seed=0):
    """Analitik türev ile merkezi farkla hesaplanan sayısal türevi karşılaştırır.

    Her parametre dizisinden en çok `samples` eleman sınanır.
    Döner: {parametre adı: en büyük bağıl hata}. 1e-5'in altı doğru kabul edilir.
    """
    rng = np.random.default_rng(seed)
    _, analytic = loss_and_gradients(params, x, y, reg)
    errors = {}
    for name, values in params.items():
        indices = rng.choice(values.size, min(samples, values.size), replace=False)
        worst = 0.0
        for flat in indices:
            index = np.unravel_index(flat, values.shape)
            original = values[index]
            values[index] = original + step
            plus, _ = loss_and_gradients(params, x, y, reg)
            values[index] = original - step
            minus, _ = loss_and_gradients(params, x, y, reg)
            values[index] = original
            numeric = (plus - minus) / (2 * step)
            exact = analytic[name][index]
            worst = max(worst, abs(numeric - exact) / max(1e-8, abs(numeric) + abs(exact)))
        errors[name] = float(worst)
    return errors


class NumpyMLP:
    """Mini-batch gradyan inişi (momentum ile) ile eğitilen iki katmanlı ağ."""

    def __init__(self, K=8, F=5, hidden=32, lr=0.05, momentum=0.9, reg=1e-3, batch_size=256,
                 max_epochs=100, patience=10, seed=0):
        self.K, self.F, self.hidden, self.lr, self.momentum, self.reg = K, F, hidden, lr, momentum, reg
        self.batch_size, self.max_epochs, self.patience, self.seed = batch_size, max_epochs, patience, seed
        self.params = initialize(K * F, hidden, seed)
        self.mean, self.std = np.zeros(F), np.ones(F)
        self.history, self.best_epoch = [], None

    def parameter_count(self):
        return sum(value.size for value in self.params.values())

    def fit_scaler(self, X):
        flat = X.reshape(-1, X.shape[-1]).astype(np.float64)
        self.mean, std = flat.mean(0), flat.std(0)
        self.std = np.where(std < 1e-6, 1.0, std)

    def _prepare(self, X):
        if X.shape[1:] != (self.K, self.F):
            raise ValueError(f"Girdi (N, {self.K}, {self.F}) olmalı, gelen: {X.shape}")
        return ((X.astype(np.float64) - self.mean) / self.std).reshape(len(X), -1)

    def loss(self, X, y):
        """Ortalama cross-entropy (L2 cezası hariç)."""
        return loss_and_gradients(self.params, self._prepare(X), np.asarray(y))[0]

    def fit(self, X, y, X_val=None, y_val=None, fit_scaler=True):
        if len(X) != len(y) or not len(X):
            raise ValueError("X ve y boş olmayan ve aynı uzunlukta olmalı")
        if fit_scaler:
            self.fit_scaler(X)
        inputs, targets = self._prepare(X), np.asarray(y)
        rng = np.random.default_rng(self.seed)
        velocity = {name: np.zeros_like(value) for name, value in self.params.items()}

        best_loss, best_params, wait = np.inf, None, 0
        self.history, self.best_epoch = [], None
        for epoch in range(1, self.max_epochs + 1):
            order, total = rng.permutation(len(inputs)), 0.0
            for start in range(0, len(inputs), self.batch_size):
                batch = order[start:start + self.batch_size]
                loss, gradients = loss_and_gradients(self.params, inputs[batch], targets[batch], self.reg)
                for name in self.params:  # momentumlu güncelleme
                    velocity[name] = self.momentum * velocity[name] - self.lr * gradients[name]
                    self.params[name] += velocity[name]
                total += loss * len(batch)
            train_loss = total / len(inputs)
            if not np.isfinite(train_loss):
                raise FloatingPointError(f"Eğitim kaybı {epoch}. epoch'ta sonsuz ya da NaN (öğrenme oranı yüksek mi?)")
            record = {"epoch": epoch, "train_loss": train_loss, "val_loss": None}
            self.history.append(record)

            if X_val is None:
                continue
            record["val_loss"] = self.loss(X_val, y_val)
            if record["val_loss"] < best_loss - MIN_IMPROVEMENT:
                best_loss, wait, self.best_epoch = record["val_loss"], 0, epoch
                best_params = {name: value.copy() for name, value in self.params.items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_params is not None:
            self.params = best_params
        return self

    def predict_proba(self, X):
        """(N, K, F) -> (N,) "güvenilir" sınıfının olasılığı."""
        return forward(self.params, self._prepare(X))[0][:, 1]

    def save(self, path):
        config = dict(K=self.K, F=self.F, hidden=self.hidden, lr=self.lr, momentum=self.momentum, reg=self.reg,
                      batch_size=self.batch_size, max_epochs=self.max_epochs, patience=self.patience, seed=self.seed)
        np.savez(path, mean=self.mean, std=self.std, best_epoch=-1 if self.best_epoch is None else self.best_epoch,
                 **{f"param_{k}": v for k, v in self.params.items()},
                 **{f"config_{k}": v for k, v in config.items()})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            config = {k[len("config_"):]: data[k].item() for k in data.files if k.startswith("config_")}
            model = cls(**config)
            model.params = {k[len("param_"):]: data[k] for k in data.files if k.startswith("param_")}
            model.mean, model.std = data["mean"], data["std"]
            best = int(data["best_epoch"])
            model.best_epoch = None if best < 0 else best
        return model
