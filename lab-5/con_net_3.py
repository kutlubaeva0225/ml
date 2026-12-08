"""
Все эксперименты заданий 5–7 одним запуском (можно оставить на ночь).

  Задание 5: количество ядер свёртки 8, 16 (база), 32, 64 на каждом слое
  Задание 6: остаточная сеть (суммирование выхода двух слоёв со входом)
  Задание 7: шум на входных изображениях при обучении

Запуск из папки проекта (где лежит food101_small):
    python experiments.py

Результаты — в папке results/:
    results/<эксперимент>/history.json   — ошибка, точность, время по эпохам
    results/<эксперимент>/best.pt        — веса лучшей эпохи
    results/<эксперимент>/curves.png     — графики обучения
    results/compare_kernels.png          — сравнение по заданию 5
    results/compare_residual.png         — сравнение по заданию 6
    results/compare_noise.png            — сравнение по заданию 7
    results/noise_examples.png           — как выглядит шум на картинках
    results/summary.csv                  — итоговая таблица (открывается в Excel)

Если запуск прервётся, просто запустите снова: уже завершённые
эксперименты будут пропущены.
"""

import csv
import json
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import matplotlib
matplotlib.use("Agg")            # рисуем в файлы, без окон
import matplotlib.pyplot as plt

# ---------------- Настройки ----------------
ROOT = "food101_small"   # папка с уменьшенным датасетом
SIZE = 128
EPOCHS = 15              # одинаково для всех экспериментов
BATCH_SIZE = 64
NUM_WORKERS = 0          # у вас worker'ы падают, поэтому 0
LR = 1e-3
N_BLOCKS = 6             # сверточных блоков (MaxPool): 128 -> 2
HIDDEN = 512             # нейронов в скрытом слое перцептрона
NUM_CLASSES = 101
SEED = 42
OUT = Path("results")

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Список экспериментов. Ненужные можно закомментировать.
EXPERIMENTS = [
    {"name": "base_k16",  "model": "plain", "k": 16, "noise": 0.0},  # базовая сеть
    {"name": "k8",        "model": "plain", "k": 8,  "noise": 0.0},  # задание 5
    {"name": "k32",       "model": "plain", "k": 32, "noise": 0.0},  # задание 5
    {"name": "k64",       "model": "plain", "k": 64, "noise": 0.0},  # задание 5
    {"name": "res_k16",   "model": "res",   "k": 16, "noise": 0.0},  # задание 6
    {"name": "noise_0.5", "model": "plain", "k": 16, "noise": 0.5},  # задание 7
    {"name": "noise_1.0", "model": "plain", "k": 16, "noise": 1.0},  # задание 7 (как image += torch.randn)
]

# Какие эксперименты сравнивать на общих графиках
GROUPS = {
    "kernels":  ["k8", "base_k16", "k32", "k64"],
    "residual": ["base_k16", "res_k16"],
    "noise":    ["base_k16", "noise_0.5", "noise_1.0"],
}


# ---------------- Данные ----------------
class AddNoise:
    """Добавляет гауссов шум: img + sigma * N(0, 1).
    Применяется после Normalize, где разброс значений ~1,
    поэтому sigma = 1 — шум такой же силы, как сама картинка."""

    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, img):
        return img + self.sigma * torch.randn_like(img)


def make_train_transform(sigma):
    steps = [
        transforms.RandomResizedCrop(SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
    if sigma > 0:
        steps.append(AddNoise(sigma))
    return transforms.Compose(steps)


test_transform = transforms.Compose([
    transforms.Resize(146),
    transforms.CenterCrop(SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def make_loader(ds, shuffle):
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=NUM_WORKERS, pin_memory=True,
                      persistent_workers=NUM_WORKERS > 0)


# ---------------- Модели ----------------
def conv_bn_relu(in_ch, out_ch):
    return [
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
    ]


def make_mlp(k):
    side = SIZE // 2 ** N_BLOCKS            # 128 / 2^6 = 2
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(k * side * side, HIDDEN),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(HIDDEN, NUM_CLASSES),
    )


class FoodNet(nn.Module):
    """Обычная сверточная сеть: N_BLOCKS блоков [Conv -> BN -> ReLU -> MaxPool],
    в каждом сверточном слое k ядер, затем перцептрон."""

    def __init__(self, k):
        super().__init__()
        layers, in_ch = [], 3
        for _ in range(N_BLOCKS):
            layers += conv_bn_relu(in_ch, k) + [nn.MaxPool2d(2)]
            in_ch = k
        self.conv = nn.Sequential(*layers)
        self.mlp = make_mlp(k)

    def forward(self, x):
        return self.mlp(self.conv(x))


class ResBlock(nn.Module):
    """Два сверточных слоя, их выход складывается со входом блока: out = F(x) + x."""

    def __init__(self, k):
        super().__init__()
        self.conv1 = nn.Conv2d(k, k, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(k)
        self.conv2 = nn.Conv2d(k, k, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(k)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))   # слой 1
        out = self.bn2(self.conv2(out))            # слой 2
        return self.relu(out + x)                  # суммирование со входом


class ResFoodNet(nn.Module):
    """Остаточная сеть: первый слой 3 -> k (без суммирования: у входа 3 канала),
    затем N_BLOCKS остаточных блоков, после каждого MaxPool. Перцептрон тот же."""

    def __init__(self, k):
        super().__init__()
        layers = conv_bn_relu(3, k)
        for _ in range(N_BLOCKS):
            layers += [ResBlock(k), nn.MaxPool2d(2)]
        self.conv = nn.Sequential(*layers)
        self.mlp = make_mlp(k)

    def forward(self, x):
        return self.mlp(self.conv(x))


def build_model(cfg):
    if cfg["model"] == "res":
        return ResFoodNet(cfg["k"]) #Квадратные скобки достают значение по ключу из словаря cfg
    return FoodNet(cfg["k"])


# ---------------- Обучение ----------------
def train_one_epoch(model, loader, optim, crit):
    model.train() #Dropout работает, BatchNorm обновляет статистику 
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True) #.to(device, non_blocking=True) — перенос батча на видеокарту; non_blocking вместе с pin_memory позволяет копировать данные параллельно с вычислениями.
        labels = labels.to(device, non_blocking=True)

        optim.zero_grad() # 1) обнулить градиенты с прошлого батча
        outputs = model(images)
        loss = crit(outputs, labels)
        loss.backward() # 3) обратный проход: считаем градиенты 
        optim.step()# 4) меняем веса немного вдоль направлений градиента 

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item() #outputs.argmax(dim=1) — номер класса с наибольшим значением, то есть ответ сети. Сравнение с labels дает число угаданных.
        total += images.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, crit):
    model.eval()
    total_loss, correct, correct5, total = 0.0, 0, 0, 0 #top-5: доля картинок, у которых правильный класс входит в 5 самых вероятных ответов сети
    with torch.no_grad():  #torch.no_grad() — градиенты не считаются: быстрее и экономит память. Веса на тесте не меняются, поэтому нет zero_grad, backward и step
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = crit(outputs, labels)

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            top5 = outputs.topk(5, dim=1).indices
            correct5 += (top5 == labels.unsqueeze(1)).any(dim=1).sum().item() # labels.unsqueeze(1) превращает [64] в [64, 1], чтобы сравнить метку с каждой из пяти догадок; .any(dim=1) — True, если хотя бы одна догадка совпала
            total += images.size(0)
    return total_loss / total, correct / total, correct5 / total


def run_experiment(cfg, test_loader):
    name = cfg["name"]
    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = out_dir / "history.json"

    # уже посчитан — пропускаем
    if hist_path.exists():
        with open(hist_path, encoding="utf-8") as f:
            old = json.load(f)
        if len(old["test_loss"]) >= EPOCHS:
            print(f"[{name}] уже готов, пропускаю")
            return old
        print(f"[{name}] найден незавершённый запуск, начинаю заново")

    torch.manual_seed(SEED) #• torch.manual_seed(SEED) — одинаковая случайная инициализация весов и одинаковый порядок перемешивания во всех экспериментах. 

    train_ds = datasets.Food101(root=ROOT, split="train", download=False,
                                transform=make_train_transform(cfg["noise"]))
    train_loader = make_loader(train_ds, shuffle=True)

    model = build_model(cfg).to(device)
    crit = nn.CrossEntropyLoss()
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    n_params = sum(p.numel() for p in model.parameters())

    print(f"\n===== {name}: {cfg}, параметров: {n_params} =====", flush=True)

    history = {"config": cfg, "params": n_params,
               "train_loss": [], "test_loss": [], "train_acc": [],
               "test_acc": [], "test_top5": [], "epoch_time": []}
    best_acc = 0.0

    for epoch in range(EPOCHS):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optim, crit)
        test_loss, test_acc, test_top5 = evaluate(model, test_loader, crit)
        epoch_time = time.time() - t0

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)
        history["test_top5"].append(test_top5)
        history["epoch_time"].append(epoch_time)

        print(f"[{name}] эпоха {epoch+1}/{EPOCHS}: "
              f"train loss {train_loss:.3f}, acc {train_acc:.3f} | "
              f"test loss {test_loss:.3f}, acc {test_acc:.3f}, top5 {test_top5:.3f} | "
              f"{epoch_time / 60:.1f} мин", flush=True)

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), out_dir / "best.pt")

        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=1)

    plot_single(history, name, out_dir / "curves.png")
    return history


# ---------------- Графики и таблица ----------------
def plot_single(h, name, path):
    ep = range(1, len(h["test_loss"]) + 1)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(ep, h["test_loss"], "o-", label="тест")
    plt.plot(ep, h["train_loss"], "o-", label="обучение")
    plt.xlabel("Эпоха"); plt.ylabel("Ошибка (CrossEntropy)")
    plt.title(f"{name}: ошибка"); plt.legend(); plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(ep, h["test_acc"], "o-", label="тест")
    plt.plot(ep, h["train_acc"], "o-", label="обучение")
    plt.xlabel("Эпоха"); plt.ylabel("Точность")
    plt.title(f"{name}: точность"); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_group(results, group_name, names):
    names = [n for n in names if n in results]
    if len(names) < 2:
        return
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    for n in names:
        h = results[n]
        plt.plot(range(1, len(h["test_loss"]) + 1), h["test_loss"], "o-", label=n)
    plt.xlabel("Эпоха"); plt.ylabel("Ошибка на тесте")
    plt.title("Ошибка на тестовой выборке"); plt.legend(); plt.grid(True)
    plt.subplot(1, 2, 2)
    for n in names:
        h = results[n]
        plt.plot(range(1, len(h["test_acc"]) + 1), h["test_acc"], "o-", label=n)
    plt.xlabel("Эпоха"); plt.ylabel("Точность на тесте")
    plt.title("Точность на тестовой выборке"); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(OUT / f"compare_{group_name}.png", dpi=150); plt.close()


def summarize(results):
    rows = []
    for name, h in results.items():
        acc = h["test_acc"]
        best = max(acc)
        best_ep = acc.index(best) + 1
        reach90 = next(i + 1 for i, a in enumerate(acc) if a >= 0.9 * best)
        rows.append({
            "эксперимент": name,
            "ядер": h["config"]["k"],
            "сеть": "остаточная" if h["config"]["model"] == "res" else "обычная",
            "шум sigma": h["config"]["noise"],
            "параметров": h["params"],
            "лучшая test acc (top-1)": round(best, 4),
            "top-5 на этой эпохе": round(h["test_top5"][best_ep - 1], 4),
            "эпоха лучшей": best_ep,
            "эпоха, когда достигнуто 90% от своего максимума": reach90,
            "мин на эпоху": round(sum(h["epoch_time"]) / len(h["epoch_time"]) / 60, 2),
            "всего мин": round(sum(h["epoch_time"]) / 60, 1),
        })

    # печать в терминал (здесь числа остаются числами)
    print("\n========== ИТОГИ ==========")
    for r in rows:
        print(f"{r['эксперимент']:>10}: "
              f"acc {r['лучшая test acc (top-1)']:.4f}, "
              f"top5 {r['top-5 на этой эпохе']:.4f}, "
              f"лучшая эпоха {r['эпоха лучшей']}, "
              f"90% от максимума на эпохе {r['эпоха, когда достигнуто 90% от своего максимума']}, "
              f"{r['мин на эпоху']} мин/эп., "
              f"всего {r['всего мин']} мин, "
              f"параметров {r['параметров']}")

    # копия для CSV: дробные числа через запятую, чтобы русский Excel не превращал их в даты
    csv_rows = [
        {key: (str(val).replace(".", ",") if isinstance(val, float) else val)
         for key, val in r.items()}
        for r in rows
    ]

    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()), delimiter=";")
        writer.writeheader()
        writer.writerows(csv_rows)

    print("Таблица сохранена в results/summary.csv")


def save_noise_examples(test_ds):
    """Картинки с разным уровнем шума — для подбора sigma и для отчёта."""
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    sigmas = [0, 0.25, 0.5, 1.0]
    idxs = [0, 5000, 12000]
    g = torch.Generator().manual_seed(0)

    plt.figure(figsize=(3 * len(sigmas), 3 * len(idxs)))
    for r, idx in enumerate(idxs):
        img, _ = test_ds[idx]
        for c, s in enumerate(sigmas):
            noisy = img + s * torch.randn(img.shape, generator=g)
            show = (noisy * std + mean).clamp(0, 1).permute(1, 2, 0)
            plt.subplot(len(idxs), len(sigmas), r * len(sigmas) + c + 1)
            plt.imshow(show); plt.axis("off")
            if r == 0:
                plt.title(f"sigma = {s}")
    plt.tight_layout(); plt.savefig(OUT / "noise_examples.png", dpi=120); plt.close()


# ---------------- Запуск ----------------
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    print("device:", device)

    test_ds = datasets.Food101(root=ROOT, split="test", download=False, transform=test_transform)
    test_loader = make_loader(test_ds, shuffle=False)   # тест всегда без шума

    save_noise_examples(test_ds)
    print("Примеры шума сохранены в results/noise_examples.png")

    results = {}
    for cfg in EXPERIMENTS:
        try:
            results[cfg["name"]] = run_experiment(cfg, test_loader)
        except Exception:
            print(f"[{cfg['name']}] ОШИБКА, перехожу к следующему:")
            traceback.print_exc()

    if results:
        for group, names in GROUPS.items():
            plot_group(results, group, names)
        summarize(results)
        print("\nГотово. Всё сохранено в папке results/")
