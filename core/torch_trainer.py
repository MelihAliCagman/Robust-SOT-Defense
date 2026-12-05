"""Bütün güven modelleri için ortak PyTorch eğitim döngüsü.

Arayüz ConfidenceNet ile aynıdır (K, fit, predict_proba), bu yüzden eğitilen model takip sırasında
LearnedGate içinde kullanılabilir.

Eğitim adımları: girdiyi yalnızca EĞİTİM verisinden öğrenilen ortalama ve sapmayla ölçekle,
mini-batch'lerle cross-entropy kaybını azalt, her epoch sonunda ayrı doğrulama verisinde kaybı ölç,
`patience` epoch boyunca iyileşme olmazsa dur ve en iyi epoch'un ağırlıklarını geri yükle.
"""
import copy

import numpy as np
import torch
from torch import nn

from core.torch_models import build_model

MIN_IMPROVEMENT = 1e-4  # erken durdurmada "iyileşme" sayılan en küçük kayıp düşüşü
OPTIMIZERS = ("sgd", "momentum", "adam", "adamw")
SCHEDULES = ("constant", "cosine", "warmup")
LOSSES = ("ce", "weighted", "focal")  # cross-entropy, sınıf ağırlıklı cross-entropy, focal kayıp
COSINE_FINAL = 0.01  # kosinüs planının sonunda kalan öğrenme oranı kesri


def schedule_factor(schedule, step, total_steps, warmup_steps):
    """step. güncellemede (0'dan başlar) temel öğrenme oranının çarpanı.

    constant: hep 1. cosine: 1'den COSINE_FINAL'a yarım kosinüs. warmup: warmup_steps boyunca
    doğrusal artar, sonra 1'de kalır.
    """
    if schedule == "cosine":
        progress = min(step / max(1, total_steps - 1), 1.0)
        return COSINE_FINAL + (1 - COSINE_FINAL) * 0.5 * (1 + np.cos(np.pi * progress))
    if schedule == "warmup":
        return min(1.0, (step + 1) / max(1, warmup_steps))
    return 1.0


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class TorchConfidenceModel:
    """config: modeli yeniden kurmak için gereken her şey (kaydedilen dosyaya da yazılır)."""

    def __init__(self, model="mlp", K=8, F=5, model_options=None, optimizer="adamw", lr=1e-3, weight_decay=1e-3,
                 batch_size=256, max_epochs=100, patience=10, seed=0, device=None, schedule="constant",
                 schedule_epochs=20, warmup_epochs=2, loss="ce", focal_gamma=2.0, clip_grad=None):
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"Bilinmeyen optimizasyon yöntemi: {optimizer!r} (seçenekler: {', '.join(OPTIMIZERS)})")
        if schedule not in SCHEDULES:
            raise ValueError(f"Bilinmeyen öğrenme oranı planı: {schedule!r} (seçenekler: {', '.join(SCHEDULES)})")
        if loss not in LOSSES:
            raise ValueError(f"Bilinmeyen kayıp: {loss!r} (seçenekler: {', '.join(LOSSES)})")
        self.config = dict(model=model, K=K, F=F, model_options=model_options or {}, optimizer=optimizer, lr=lr,
                           weight_decay=weight_decay, batch_size=batch_size, max_epochs=max_epochs,
                           patience=patience, seed=seed, schedule=schedule, schedule_epochs=schedule_epochs,
                           warmup_epochs=warmup_epochs, loss=loss, focal_gamma=focal_gamma, clip_grad=clip_grad)
        self.K = K
        self.device = device or default_device()
        torch.manual_seed(seed)  # ağırlık başlatma tekrarlanabilir
        self.network = build_model(model, K, F, **(model_options or {})).to(self.device)
        self.mean, self.std = np.zeros(F, np.float32), np.ones(F, np.float32)
        self.history, self.best_epoch = [], None

    def parameter_count(self):
        return sum(p.numel() for p in self.network.parameters())

    def fit_scaler(self, X):
        """Her özelliğin ortalaması ve sapması (yalnızca eğitim verisiyle çağrılır)."""
        flat = X.reshape(-1, X.shape[-1])
        self.mean = flat.mean(0).astype(np.float32)
        std = flat.std(0).astype(np.float32)
        self.std = np.where(std < 1e-6, 1.0, std)  # sabit özellik sıfıra bölünmesin

    def _tensor(self, X):
        if X.shape[1:] != (self.config["K"], self.config["F"]):
            raise ValueError(f"Girdi (N, {self.config['K']}, {self.config['F']}) olmalı, gelen: {X.shape}")
        scaled = (X - self.mean) / self.std
        return torch.from_numpy(scaled.astype(np.float32)).to(self.device)

    def _make_optimizer(self):
        name, lr, decay = (self.config[key] for key in ("optimizer", "lr", "weight_decay"))
        parameters = self.network.parameters()
        if name == "sgd":
            return torch.optim.SGD(parameters, lr=lr, weight_decay=decay)
        if name == "momentum":
            return torch.optim.SGD(parameters, lr=lr, momentum=0.9, weight_decay=decay)
        if name == "adam":
            return torch.optim.Adam(parameters, lr=lr, weight_decay=decay)
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=decay)

    def _training_loss(self, logits, targets, class_weight):
        """Eğitim kaybı. Doğrulama kaybı (loss) her zaman düz cross-entropy'dir: değişkenler karşılaştırılabilsin."""
        kind = self.config["loss"]
        if kind == "weighted":
            return nn.functional.cross_entropy(logits, targets, weight=class_weight)
        if kind == "focal":  # kolay örneklerin kaybını (1 - p)^gamma ile küçültür
            log_p = nn.functional.log_softmax(logits, 1).gather(1, targets[:, None])[:, 0]
            return -((1 - log_p.exp()) ** self.config["focal_gamma"] * log_p).mean()
        return nn.functional.cross_entropy(logits, targets)

    @torch.no_grad()
    def loss(self, X, y):
        """Verilen veride ortalama cross-entropy (eğitim yapılmaz, dropout kapalı)."""
        self.network.eval()
        targets = torch.from_numpy(np.asarray(y)).long().to(self.device)
        return float(nn.functional.cross_entropy(self.network(self._tensor(X)), targets))

    def fit(self, X, y, X_val=None, y_val=None, fit_scaler=True):
        """X: (N, K, F). Doğrulama verisi verilirse erken durdurma yapılır.

        Doğrulama verisi eğitimden AYRI sekanslardan gelmelidir; örtüşen pencereler iki tarafa sızmamalı.
        """
        if len(X) != len(y) or not len(X):
            raise ValueError("X ve y boş olmayan ve aynı uzunlukta olmalı")
        if fit_scaler:
            self.fit_scaler(X)
        inputs = self._tensor(X)
        targets = torch.from_numpy(np.asarray(y)).long().to(self.device)
        optimizer = self._make_optimizer()
        generator = torch.Generator().manual_seed(self.config["seed"])  # karıştırma sırası tekrarlanabilir
        steps_per_epoch = int(np.ceil(len(inputs) / self.config["batch_size"]))
        total_steps = self.config["schedule_epochs"] * steps_per_epoch  # kosinüs bu sürede tabana iner
        warmup_steps = self.config["warmup_epochs"] * steps_per_epoch
        counts = torch.bincount(targets, minlength=2).float().clamp_min(1)
        class_weight = (len(targets) / (2 * counts)).to(self.device)  # yalnızca loss="weighted" için
        clip = self.config["clip_grad"]
        base_lr, step = self.config["lr"], 0
        torch.manual_seed(self.config["seed"])  # dropout maskeleri tekrarlanabilir

        best_loss, best_state, wait = np.inf, None, 0
        self.history, self.best_epoch = [], None
        for epoch in range(1, self.config["max_epochs"] + 1):
            self.network.train()
            total, grad_total, batches = 0.0, 0.0, 0
            for batch in torch.randperm(len(inputs), generator=generator).split(self.config["batch_size"]):
                batch = batch.to(self.device)
                factor = schedule_factor(self.config["schedule"], step, total_steps, warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * factor
                step += 1
                batch_loss = self._training_loss(self.network(inputs[batch]), targets[batch], class_weight)
                optimizer.zero_grad()
                batch_loss.backward()
                # kırpma kapalıyken sonsuz sınır: gradyan değişmez, yalnızca toplam normu ölçülür
                grad_total += float(nn.utils.clip_grad_norm_(self.network.parameters(), clip or float("inf")))
                batches += 1
                optimizer.step()
                total += float(batch_loss.detach()) * len(batch)
            train_loss = total / len(inputs)
            if not np.isfinite(train_loss):
                raise FloatingPointError(f"Eğitim kaybı {epoch}. epoch'ta sonsuz ya da NaN (öğrenme oranı yüksek mi?)")
            record = {"epoch": epoch, "train_loss": train_loss, "val_loss": None, "grad_norm": grad_total / batches}
            self.history.append(record)

            if X_val is None:
                continue
            record["val_loss"] = self.loss(X_val, y_val)
            if record["val_loss"] < best_loss - MIN_IMPROVEMENT:
                best_loss, best_state, wait = record["val_loss"], copy.deepcopy(self.network.state_dict()), 0
                self.best_epoch = epoch
            else:
                wait += 1
                if wait >= self.config["patience"]:
                    break
        if best_state is not None:
            self.network.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, X, batch_size=4096):
        """(N, K, F) -> (N,) "güvenilir" sınıfının olasılığı."""
        self.network.eval()
        parts = [torch.softmax(self.network(self._tensor(X[i:i + batch_size])), 1)[:, 1].cpu()
                 for i in range(0, len(X), batch_size)]
        return torch.cat(parts).numpy()

    def save(self, path):
        torch.save({"config": self.config, "mean": torch.from_numpy(self.mean), "std": torch.from_numpy(self.std),
                    "state": {k: v.cpu() for k, v in self.network.state_dict().items()},
                    "best_epoch": self.best_epoch}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        """Takip sırasında tek tek tahmin yapıldığı için varsayılan cihaz CPU'dur."""
        saved = torch.load(path, map_location="cpu", weights_only=True)  # dosyadaki kod çalıştırılmaz
        model = cls(**saved["config"], device=device)
        model.mean, model.std = saved["mean"].numpy(), saved["std"].numpy()
        model.network.load_state_dict(saved["state"])
        model.best_epoch = saved["best_epoch"]
        return model
