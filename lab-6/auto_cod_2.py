import os
import time

import matplotlib
matplotlib.use("Agg")  # графики сохраняются в файлы, окна не открываются и не останавливают скрипт
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.utils import make_grid

# =====================================================================
# 1. Настройки
# =====================================================================
IMG_P = "caltech-101/101_ObjectCategories"
IMG_SIZE = 128 #Размер, к которому приводятся все картинки: 128×128 пикселей.
BATCH_SIZE = 64
SEED = 9
MIN_SIZE = 120

LATENT_DIMS = [MIN_SIZE, 2 * MIN_SIZE, 4 * MIN_SIZE]   # задание 5: 30, 60, 120
EPOCHS = 30
LR = 1e-3
# папка results создаётся рядом с этим скриптом, из какого бы терминала его ни запускали
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results") # os.path.abspath(...) делает этот путь полным (от буквы диска);
#• os.path.dirname(...) отрезает имя файла и оставляет папку;
#• os.path.join(..., "results") добавляет к ней имя results, ставя правильный разделитель (\ на Windows).

os.makedirs(OUT_DIR, exist_ok=True)
LOG_PATH = os.path.join(OUT_DIR, "log.txt")

def log(msg):
    # печатает в консоль и дописывает в файл, чтобы утром всё можно было прочитать
    print(msg)
    with open(LOG_PATH, "a", encoding="utf-8") as f: #"a" (append) — режим дописывания;  with ... as f: автоматически закрывает файл после выхода из блока, даже если произошла ошибка.
        f.write(msg + "\n")

assert torch.cuda.is_available(), "CUDA не найдена: PyTorch не видит видеокарту" #assert условие, "текст" проверяет условие и, если оно ложно, останавливает программу с этим текстом
device = torch.device("cuda")
torch.backends.cudnn.benchmark = True #cuDNN — библиотека NVIDIA для быстрых сверток. С этой настройкой на первых батчах она перебирает разные алгоритмы свертки и выбирает самый быстрый для моей видеокарты.
log(f"Видеокарта: {torch.cuda.get_device_name(0)}")
log(f"Результаты сохраняются в: {OUT_DIR}")

# =====================================================================
# 2. Данные
# =====================================================================
print("классов:", len(os.listdir(IMG_P)))

transform = transforms.Compose([
    transforms.Lambda(lambda img: img.convert("RGB")),  # convert("RGB") гарантирует три цветовых канала. В датасете могут попасться черно-белые картинки или картинки в других форматах.    
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor() #меняет порядок осей с (высота, ширина, каналы) на (каналы, высота, ширина), то есть получается тензор формы [3, 128, 128]
])

full_ds = datasets.ImageFolder(IMG_P, transform=transform) #full_ds[0]. Это возвращает пару (тензор картинки, номер класса)

n_val = n_test = int(0.15 * len(full_ds)) #15% на валидацию и 15% на тест
n_tr = len(full_ds) - n_val - n_test
train_ds, val_ds, test_ds = random_split(full_ds, [n_tr, n_val, n_test], generator=torch.Generator().manual_seed(SEED))

print(f"train: {n_tr}, val: {n_val}, test: {n_test}")
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory = True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory = True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory = True)

# =====================================================================
# 3. Модель
# =====================================================================
def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size = 4, stride = 2, padding = 1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True) #inplace=True значит, что результат записывается в тот же тензор, без создания нового. Так экономится память видеокарты.
    )
def deconv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, kernel_size = 4, stride = 2, padding = 1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True)
    )

class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim = MIN_SIZE):
        super().__init__()
        self.encoder = nn.Sequential(
            conv_block(3, 32), #каждый блок вдвое уменьшает размер и увеличивает число каналов
            conv_block(32, 64),
            conv_block(64, 128) #3×128×128 → 32×64×64 → 64×32×32 → 128×16×16
        )
        self.feat_shape = (128, IMG_SIZE // 8, IMG_SIZE // 8) #размерность тензора после энкодера
        feat_dim = 128 * (IMG_SIZE // 8) * (IMG_SIZE // 8)
        self.to_latent = nn.Linear(feat_dim, latent_dim) #сжатие в латентное пространство, те в вектор размерности latent_dim из вектора feat_dim
        self.from_latent = nn.Linear(latent_dim, feat_dim) #разжатие обратно в вектор размерности feat_dim
        self.decoder = nn.Sequential(
            deconv_block(128, 64),
            deconv_block(64, 32),
            nn.ConvTranspose2d(32, 3, kernel_size = 4, stride = 2, padding = 1),
            nn.Sigmoid() #чтобы значения были в диапазоне [0, 1], поэтому вход и выход можно честно сравнивать через MSE
        )

    def encode(self, x):
        return self.to_latent(self.encoder(x).flatten(1)) # self.encoder(x): батч [B, 3, 128, 128] → [B, 128, 16, 16] (B — размер батча); .flatten(1) вытягивает всё, начиная с оси 1, в одну строку: [B, 32768]. Ось 0 (номер картинки) не трогается, иначе весь батч слился бы в один вектор; self.to_latent(...) → [B, latent_dim]

    def decode(self, z):
        return self.decoder(self.from_latent(z).view(-1, *self.feat_shape)) #.view(-1, *self.feat_shape) меняет форму без изменения данных. * распаковывает кортеж, получается .view(-1, 128, 16, 16); -1 значит «посчитай сам» (подставится B); self.decoder(...) → [B, 3, 128, 128]

    def forward(self, x):
        return self.decode(self.encode(x))
# =====================================================================
# 4. Функции обучения и оценки
# =====================================================================
def psnr_from_mse(mse):
    return 10 * torch.log10(1 / mse.clamp_min(1e-10)) #Переводит MSE в PSNR (peak signal-to-noise ratio) в децибелах: PSNR = 10·log10(1 / MSE). Единица в числителе — максимальное значение пикселя (картинки в [0, 1]). Чем больше PSNR, тем точнее реконструкция
#MSE (mean squared error) — это среднеквадратичная ошибка
def run_epoch(model, loader, optimizer=None):
    train = optimizer is not None
    model.train(train)
    criterion = nn.MSELoss()
    total_mse, total_psnr = 0.0, 0.0

    with torch.set_grad_enabled(train): #Внутри блока градиенты считаются, только если train=True. При оценке они не нужны, и их отключение экономит память и время.
        for x, _ in loader: #Внутри блока градиенты считаются, только если train=True. При оценке они не нужны, и их отключение экономит память и время.
            x = x.to(device, non_blocking=True)
            x_hat = model(x) #model(x) вызывает метод forward
            loss = criterion(x_hat, x)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step() #Оптимизатор обновляет веса по вычисленным градиентам.

            mse_per_img = ((x_hat.detach() - x) ** 2).mean(dim=(1, 2, 3))# .mean(dim=(1, 2, 3)) усредняет по каналам, высоте и ширине, но не по оси 0. Результат — вектор длины B, по одному числу на картинку
            total_mse += mse_per_img.sum().item() #Сумма MSE по батчу прибавляется к накопителю. .item() превращает тензор из одного числа в обычное число Python.
            total_psnr += psnr_from_mse(mse_per_img).sum().item()

    n = len(loader.dataset)
    return total_mse / n, total_psnr / n

def train_model(latent_dim):
    torch.manual_seed(SEED)
    model = ConvAutoencoder(latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3) #Планировщик скорости обучения: если ошибка на валидации не улучшается 3 эпохи подряд (patience=3), learning rate умножается на 0.5 (factor). Маленькими шагами модель точнее подходит к минимуму ошибки

    history = {"train_mse": [], "val_mse": [], "val_psnr": []}
    best_val = float("inf")
    path = os.path.join(OUT_DIR, f"ae_latent{latent_dim}.pt")

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_mse, _ = run_epoch(model, train_loader, optimizer)
        val_mse, val_psnr = run_epoch(model, val_loader)
        scheduler.step(val_mse) #Планировщик получает ошибку на валидации и решает, пора ли уменьшить learning rate.

        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        history["val_psnr"].append(val_psnr)

        if val_mse < best_val:
            best_val = val_mse
            torch.save(model.state_dict(), path)

        log(f"[{latent_dim:3d}] Эпоха {epoch:2d}/{EPOCHS} | train MSE: {train_mse:.5f} | "
            f"val MSE: {val_mse:.5f} | val PSNR: {val_psnr:.2f} дБ | {time.time() - t0:.0f} с")

    model.load_state_dict(torch.load(path, map_location=device)) #После всех эпох в модель загружаются веса лучшей эпохи. map_location=device указывает, на какое устройство загрузить тензоры.
    model.eval()
    return model, history

@torch.no_grad()#Функция считает MSE для каждой картинки выборки. @torch.no_grad() — декоратор: отключает градиенты внутри всей функции, как если бы её тело было обёрнуто в with torch.no_grad():.
def test_mse_per_image(model, loader):
    model.eval()
    result = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        result.append(((model(x) - x) ** 2).mean(dim=(1, 2, 3)).cpu()) #и результат переносится на процессор (.cpu()), чтобы не занимать память видеокарты
    return torch.cat(result) #torch.cat склеивает список тензоров в один: получается вектор, по одному числу MSE на каждую картинку выборки.

def to_img(t):
    return t.detach().cpu().clamp(0, 1).permute(1, 2, 0)
#Готовит тензор картинки к показу через imshow:
#• .detach() — отцепить от графа вычислений;
#• .cpu() — перенести с видеокарты (matplotlib работает только с данными в оперативной памяти);
#• .clamp(0, 1) — обрезать значения до [0, 1] (у пиксельного смешивания это гарантированно, но так надёжнее);
#• .permute(1, 2, 0) — поменять порядок осей с (C, H, W), принятого в PyTorch, на (H, W,C), который ждёт matplotli


# =====================================================================
# 5.  обучение моделей с 30, 60, 120 признаками
# =====================================================================
results = {}
for d in LATENT_DIMS:
    log(f"\n===== LATENT_DIM = {d} =====")
    model, history = train_model(d)
    mse = test_mse_per_image(model, test_loader)
    results[d] = {
        "model": model,
        "history": history,
        "test_mse": mse.mean().item(),
        "test_psnr": psnr_from_mse(mse).mean().item(),
    }



#если MSE автокодировщика заметно меньше, значит он действительно восстанавливает содержимое конкретной картинки, а не выдаёт что-то усреднённое;
#если MSE примерно такая же, значит автокодировщик ничему полезному не научился.
mean_img = torch.zeros(3, IMG_SIZE, IMG_SIZE) #Базовый уровень для сравнения: самая простая «модель», которая для любой картинки выдаёт среднюю картинку обучающей выборки. Сначала создаётся тензор из нулей нужной формы, куда будут суммироваться картинки
for x, _ in train_loader:
    mean_img += x.sum(dim=0)
mean_img = (mean_img / len(train_ds)).to(device)

base_list = []
with torch.no_grad():
    for x, _ in test_loader:
        x = x.to(device)
        base_list.append(((x - mean_img) ** 2).mean(dim=(1, 2, 3)).cpu())
base_mse_all = torch.cat(base_list)
base_mse = base_mse_all.mean().item()
base_psnr = psnr_from_mse(base_mse_all).mean().item()

log("\n===== ИТОГИ ЗАДАНИЯ 5 (тестовая выборка) =====")
log("Признаков | Test MSE | Test PSNR, дБ")
for d in LATENT_DIMS:
    r = results[d]
    log(f"{d:9d} | {r['test_mse']:.5f}  | {r['test_psnr']:.2f}")
log(f"Средняя картинка: MSE = {base_mse:.5f}, PSNR = {base_psnr:.2f} дБ")

# --- график: кривые обучения каждой модели ---
fig, axes = plt.subplots(1, len(LATENT_DIMS), figsize=(5 * len(LATENT_DIMS), 4), sharey=True)
for ax, d in zip(axes, LATENT_DIMS):
    ax.plot(results[d]["history"]["train_mse"], label="train")
    ax.plot(results[d]["history"]["val_mse"], label="val")
    ax.set_title(f"{d} признаков")
    ax.set_xlabel("Эпоха")
    ax.grid(alpha=0.3)
    ax.legend()
axes[0].set_ylabel("MSE")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "task5_curves.png"), dpi=150)
plt.close(fig)

# --- график: зависимость качества от числа признаков ---
mses = [results[d]["test_mse"] for d in LATENT_DIMS]
psnrs = [results[d]["test_psnr"] for d in LATENT_DIMS]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(LATENT_DIMS, mses, marker="o", label="автокодировщик")
axes[0].axhline(base_mse, color="gray", linestyle="--", label="средняя картинка")
axes[0].set_xticks(LATENT_DIMS)
axes[0].set_xlabel("Число признаков")
axes[0].set_ylabel("MSE")
axes[0].set_title("MSE на тесте")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(LATENT_DIMS, psnrs, marker="o", color="tab:green")
axes[1].set_xticks(LATENT_DIMS)
axes[1].set_xlabel("Число признаков")
axes[1].set_ylabel("PSNR, дБ")
axes[1].set_title("PSNR на тесте")
axes[1].grid(alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "task5_dependency.png"), dpi=150)
plt.close(fig)

# --- рисунок: реконструкции одних и тех же картинок разными моделями ---
x, _ = next(iter(test_loader))
x = x[:8].to(device)
rows = [("Оригинал", x)]
with torch.no_grad():
    for d in LATENT_DIMS:
        rows.append((f"{d} признаков", results[d]["model"](x)))

fig, axes = plt.subplots(len(rows), 1, figsize=(14, 2.2 * len(rows)))
for ax, (name, imgs) in zip(axes, rows):
    ax.imshow(to_img(make_grid(imgs, nrow=8)))
    ax.set_ylabel(name)
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "task5_reconstructions.png"), dpi=150)
plt.close(fig)

# =====================================================================
# 6. Задание 7: интерполяция в пространстве признаков
# =====================================================================
# выбираем две тестовые картинки из разных классов (не фон)
bg = full_ds.class_to_idx.get("BACKGROUND_Google") #class_to_idx — словарь «имя класса → номер». .get(...) возвращает номер класса с фоновыми картинками (или None, если его нет). Фон исключается, потому что на случайных снимках интерполяцию трудно оценить
chosen = []
for i in range(len(test_ds)): 
    _, y = test_ds[i] #test_ds[i] возвращает пару (картинка, класс); нужен только класс
    if y != bg and all(y != yc for _, yc in chosen): #Картинка подходит, если это не фон и её класс не совпадает ни с одним уже выбранным. all(...) возвращает True, если условие верно для всех элементов
        chosen.append((i, y))
    if len(chosen) == 2:
        break
(IDX1, y1), (IDX2, y2) = chosen
log(f"\n===== ЗАДАНИЕ 7 =====")
log(f"Картинка 1: test_ds[{IDX1}], класс {full_ds.classes[y1]}")
log(f"Картинка 2: test_ds[{IDX2}], класс {full_ds.classes[y2]}")

x1 = test_ds[IDX1][0].unsqueeze(0).to(device)   # [1, 3, H, W]
x2 = test_ds[IDX2][0].unsqueeze(0).to(device)

alphas = torch.linspace(1, 0, 9, device=device)  # 1.0, 0.875, ..., 0.0

# интерполяция делается для каждой модели, чтобы сравнить их между собой
for d in LATENT_DIMS:
    model = results[d]["model"]
    a = alphas.view(-1, 1) #Меняет форму alphas с [9] на [9, 1]: столбец из 9 чисел. Это нужно для умножения на векторы признаков в следующих строках
    with torch.no_grad():
        v1 = model.encode(x1)                    # [1, d]
        v2 = model.encode(x2)
        w = a * v1 + (1 - a) * v2                # [9, d]
        x_latent = model.decode(w)               # [9, 3, H, W]

    a_img = alphas.view(-1, 1, 1, 1)
    x_pixel = a_img * x1 + (1 - a_img) * x2      # простое смешивание пикселей

    # рисунок: оригинал 1 | интерполяции | оригинал 2
    n = len(alphas)
    fig, axes = plt.subplots(2, n + 2, figsize=(2 * (n + 2), 4.6))
    for row, (name, imgs) in enumerate([("Признаки", x_latent), ("Пиксели", x_pixel)]):
        axes[row, 0].imshow(to_img(x1[0]))
        axes[row, 0].set_title("оригинал 1")
        axes[row, -1].imshow(to_img(x2[0]))
        axes[row, -1].set_title("оригинал 2")
        for i in range(n):
            axes[row, i + 1].imshow(to_img(imgs[i]))
            axes[row, i + 1].set_title(f"α = {alphas[i]:.2f}")
        axes[row, 0].set_ylabel(name)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Интерполяция, {d} признаков")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"task7_interp_latent{d}.png"), dpi=150)
    plt.close(fig)

    # насколько сгенерированные изображения похожи на исходные
    mse_to_1 = ((x_latent - x1) ** 2).mean(dim=(1, 2, 3)).cpu()
    mse_to_2 = ((x_latent - x2) ** 2).mean(dim=(1, 2, 3)).cpu()

    fig = plt.figure(figsize=(7, 4))
    plt.plot(alphas.cpu(), mse_to_1, marker="o", label="до картинки 1")
    plt.plot(alphas.cpu(), mse_to_2, marker="o", label="до картинки 2")
    plt.xlabel("α")
    plt.ylabel("MSE")
    plt.title(f"Расстояние до исходных изображений, {d} признаков")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"task7_mse_latent{d}.png"), dpi=150)
    plt.close(fig)

    log(f"\n{d} признаков:")
    log("   α   | MSE до 1 | MSE до 2")
    for al, m1, m2 in zip(alphas.cpu().tolist(), mse_to_1.tolist(), mse_to_2.tolist()):
        log(f" {al:.3f} | {m1:.5f}  | {m2:.5f}")

log("\nГотово! Все результаты в папке " + OUT_DIR)