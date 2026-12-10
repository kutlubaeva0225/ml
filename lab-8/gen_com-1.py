"""
Лабораторная работа: GAN, генерирующая точки на поверхности тора (вариант 5).

Тор с вертикальной осью симметрии (ось Oz):
    x = (R + r*cos(theta)) * cos(phi)
    y = (R + r*cos(theta)) * sin(phi)
    z = r * sin(theta),      phi, theta in [0, 2*pi)
Неявное уравнение:  (sqrt(x^2 + y^2) - R)^2 + z^2 = r^2
Тор — ограниченная поверхность, поэтому генерация идёт по всей поверхности
(и над плоскостью z = 0, и под ней).

Основано на примере task8_gan.py (полусфера), переделано под тор,
обучение на видеокарте и задания 2-3.

Запуск:
    python task8_gan_torus.py --mode main          # задания 1-2: обучение одной сети + оценка точности
    python task8_gan_torus.py --mode experiments   # задание 3: влияние hidden_param_num, архитектуры, dropout
    python task8_gan_torus.py --mode all           # всё сразу
Полезные параметры: --steps 6000 --exp-steps 4000 --batch 512 --out results
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ------------------------------------------------------------------
# Константы тора (выбраны самостоятельно)
# ------------------------------------------------------------------
R_MAJOR = 2.0  # расстояние от оси Oz до центра трубки
R_MINOR = 0.7  # радиус трубки

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------
# 1. Реальные данные: равномерные по площади точки на торе
# ------------------------------------------------------------------
def sample_torus(n, R=R_MAJOR, r=R_MINOR, device=DEVICE):
    """Равномерная по площади выборка точек на торе.

    Элемент площади dS = r*(R + r*cos(theta)) dtheta dphi, поэтому theta
    берём методом отбора с плотностью ~ (R + r*cos(theta)),
    а phi равномерно на [0, 2*pi).
    """
    thetas = []
    need = n
    while need > 0:
        t = torch.rand(2 * need, device=device) * 2 * math.pi
        u = torch.rand(2 * need, device=device)
        keep = u < (R + r * torch.cos(t)) / (R + r)
        thetas.append(t[keep][:need])
        need -= thetas[-1].numel()
    theta = torch.cat(thetas)
    phi = torch.rand(n, device=device) * 2 * math.pi
    rho = R + r * torch.cos(theta)
    return torch.stack([rho * torch.cos(phi), rho * torch.sin(phi), r * torch.sin(theta)], dim=1)


# ------------------------------------------------------------------
# 2. Сети
# ------------------------------------------------------------------
def mlp(in_dim, hidden, out_dim, dropout=0.0, act=nn.LeakyReLU, act_kw=None):
    act_kw = act_kw or {"negative_slope": 0.2}
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), act(**act_kw)]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class Generator(nn.Module):
    def __init__(self, hidden_param_num, hidden, dropout=0.0):
        super().__init__()
        self.hidden_param_num = hidden_param_num
        self.net = mlp(hidden_param_num, hidden, 3, dropout)

    def forward(self, z):
        return self.net(z)

    def sample(self, n):
        return self.forward(torch.randn(n, self.hidden_param_num, device=next(self.parameters()).device))


class Discriminator(nn.Module):
    """Возвращает логит (без сигмоиды) — используем BCEWithLogitsLoss."""

    def __init__(self, hidden, dropout=0.0):
        super().__init__()
        self.net = mlp(3, hidden, 1, dropout)

    def forward(self, x):
        return self.net(x)


# ------------------------------------------------------------------
# 3. Метрики точности
# ------------------------------------------------------------------
def dist_to_torus(p, R=R_MAJOR, r=R_MINOR):
    """Точное евклидово расстояние от точки до поверхности тора."""
    rho = torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
    return torch.abs(torch.sqrt((rho - R) ** 2 + p[:, 2] ** 2) - r)


def torus_angles(p, R=R_MAJOR):
    phi = torch.atan2(p[:, 1], p[:, 0])
    rho = torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
    theta = torch.atan2(p[:, 2], rho - R)
    return phi, theta


@torch.no_grad()
def evaluate(G, n=20000, bins=12, tol=0.05):
    """Метрики качества сгенерированных точек.

    mean_dist   — среднее расстояние до поверхности (чем меньше, тем точнее);
    max_dist    — 99-й перцентиль расстояния (выбросы);
    within_tol  — доля точек на расстоянии < tol от поверхности;
    upper_share — доля точек с z > 0 (идеал 0.5: обе половины тора);
    coverage    — доля ячеек сетки bins x bins по углам (phi, theta),
                  где точек не меньше 30 % от ожидаемого при равномерном
                  распределении (идеал 1.0: покрыта вся поверхность, нет mode collapse);
    hist_l1     — L1-расстояние между гистограммами (phi, theta) сгенерированных
                  и реальных точек (0 — совпадают, 2 — не пересекаются).
    """
    G.eval()
    fake = G.sample(n)
    real = sample_torus(n, device=fake.device)
    G.train()
    d = dist_to_torus(fake)

    def hist(p):
        phi, theta = torus_angles(p)
        i = ((phi + math.pi) / (2 * math.pi) * bins).long().clamp(0, bins - 1)
        j = ((theta + math.pi) / (2 * math.pi) * bins).long().clamp(0, bins - 1)
        h = torch.bincount(i * bins + j, minlength=bins * bins).float()
        return h / h.sum()

    hf, hr = hist(fake), hist(real)
    return {
        "mean_dist": d.mean().item(),
        "p99_dist": torch.quantile(d, 0.99).item(),
        "within_tol": (d < tol).float().mean().item(),
        "upper_share": (fake[:, 2] > 0).float().mean().item(),
        "coverage": (hf >= 0.3 * hr.clamp(min=1e-12)).float().mean().item(),
        "hist_l1": (hf - hr).abs().sum().item(),
    }


# ------------------------------------------------------------------
# 4. Обучение
# ------------------------------------------------------------------
def train_gan(hidden_param_num=3, g_hidden=(128, 128, 128), d_hidden=(128, 128, 128),
              g_dropout=0.0, d_dropout=0.0, steps=6000, batch=512, lr=2e-4,
              eval_every=500, seed=0, verbose=True):
    torch.manual_seed(seed)
    G = Generator(hidden_param_num, g_hidden, g_dropout).to(DEVICE)
    D = Discriminator(d_hidden, d_dropout).to(DEVICE)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    # плавное уменьшение lr до 5 % к концу обучения: стабилизирует итоговое распределение
    decay = lambda s: 1.0 - 0.95 * s / steps
    sch_g = torch.optim.lr_scheduler.LambdaLR(opt_g, decay)
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, decay)
    bce = nn.BCEWithLogitsLoss()
    ones = torch.ones(batch, 1, device=DEVICE)
    zeros = torch.zeros(batch, 1, device=DEVICE)

    history = {"step": [], "loss_d": [], "loss_g": [], "eval_step": [], "mean_dist": [], "coverage": []}
    t0 = time.time()
    for step in range(1, steps + 1):
        # --- шаг дискриминатора: реальные -> 1, сгенерированные -> 0
        real = sample_torus(batch)
        fake = G.sample(batch).detach()
        loss_d = bce(D(real), ones) + bce(D(fake), zeros)
        opt_d.zero_grad()
        loss_d.backward()
        opt_d.step()

        # --- шаг генератора: хотим, чтобы D считал сгенерированные реальными
        loss_g = bce(D(G.sample(batch)), ones)
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        sch_g.step()
        sch_d.step()

        if step % 50 == 0:
            history["step"].append(step)
            history["loss_d"].append(loss_d.item())
            history["loss_g"].append(loss_g.item())
        if step % eval_every == 0 or step == steps:
            m = evaluate(G, n=5000)
            history["eval_step"].append(step)
            history["mean_dist"].append(m["mean_dist"])
            history["coverage"].append(m["coverage"])
            if verbose:
                print(f"step {step:6d} | loss_D {loss_d.item():.3f} | loss_G {loss_g.item():.3f} | "
                      f"mean_dist {m['mean_dist']:.4f} | coverage {m['coverage']:.2f} | "
                      f"{time.time() - t0:.0f} s")
    return G, D, history


# ------------------------------------------------------------------
# 5. Графики
# ------------------------------------------------------------------
def plot_points(G, path, title="", n=4000):
    with torch.no_grad():
        G.eval()
        fake = G.sample(n).cpu().numpy()
        G.train()
    real = sample_torus(n).cpu().numpy()
    fig = plt.figure(figsize=(13, 4.5))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.scatter(*real.T, s=1, alpha=0.4, c="tab:blue", label="реальные")
    ax.scatter(*fake.T, s=1, alpha=0.4, c="tab:red", label="GAN")
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_zlim(-3, 3)
    ax.set_title("3D"); ax.legend(markerscale=6, loc="upper left")
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.scatter(real[:, 0], real[:, 1], s=1, alpha=0.3, c="tab:blue")
    ax2.scatter(fake[:, 0], fake[:, 1], s=1, alpha=0.3, c="tab:red")
    ax2.set_aspect("equal"); ax2.set_title("вид сверху (x, y)")
    ax3 = fig.add_subplot(1, 3, 3)
    rho_r = np.hypot(real[:, 0], real[:, 1]); rho_f = np.hypot(fake[:, 0], fake[:, 1])
    ax3.scatter(rho_r, real[:, 2], s=1, alpha=0.3, c="tab:blue")
    ax3.scatter(rho_f, fake[:, 2], s=1, alpha=0.3, c="tab:red")
    ax3.set_aspect("equal"); ax3.set_xlabel("sqrt(x²+y²)"); ax3.set_ylabel("z")
    ax3.set_title("сечение (ρ, z): должна быть окружность")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(h, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h["step"], h["loss_d"], label="D")
    ax[0].plot(h["step"], h["loss_g"], label="G")
    ax[0].set_xlabel("шаг"); ax[0].set_title("функции потерь"); ax[0].legend()
    ax[1].semilogy(h["eval_step"], h["mean_dist"], "o-")
    ax[1].set_xlabel("шаг"); ax[1].set_title("среднее расстояние до тора")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_experiment(rows, key, path, title):
    labels = [str(r[key]) for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].bar(labels, [r["mean_dist"] for r in rows]); ax[0].set_title("среднее расстояние до тора ↓")
    ax[1].bar(labels, [r["coverage"] for r in rows]); ax[1].set_title("покрытие поверхности ↑")
    ax[2].bar(labels, [r["hist_l1"] for r in rows]); ax[2].set_title("L1 гистограмм (phi, theta) ↓")
    for a in ax:
        a.set_xlabel(key); a.tick_params(axis="x", rotation=20)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------
# 6. Задания 1-2: основная модель
# ------------------------------------------------------------------
def run_main(args):
    print(f"Устройство: {DEVICE}. Тор: R = {R_MAJOR}, r = {R_MINOR}")
    G, D, h = train_gan(hidden_param_num=3, steps=args.steps, batch=args.batch, lr=args.lr)
    m = evaluate(G, n=50000)
    print("\nИтоговая точность основной модели:")
    for k, v in m.items():
        print(f"  {k:12s} = {v:.4f}")
    torch.save(G.state_dict(), os.path.join(args.out, "generator.pt"))
    plot_points(G, os.path.join(args.out, "main_points.png"), "Основная модель (hidden_param_num = 3)")
    plot_history(h, os.path.join(args.out, "main_history.png"))
    with open(os.path.join(args.out, "main_metrics.json"), "w") as f:
        json.dump(m, f, indent=2)


# ------------------------------------------------------------------
# 7. Задание 3: эксперименты
# ------------------------------------------------------------------
def run_experiments(args):
    base = dict(hidden_param_num=3, g_hidden=(128, 128, 128), d_hidden=(128, 128, 128),
                g_dropout=0.0, d_dropout=0.0)
    experiments = {
        # (1) число скрытых параметров (размерность латентного вектора)
        "hidden_param_num": [dict(hidden_param_num=k) for k in (1, 2, 3, 8, 16)],
        # (2) структура сетей: одинаковая для G и D, а также «перекосы»
        "arch": [
            dict(g_hidden=(16,), d_hidden=(16,)),
            dict(g_hidden=(64, 64), d_hidden=(64, 64)),
            dict(g_hidden=(128, 128, 128), d_hidden=(128, 128, 128)),
            dict(g_hidden=(256,) * 4, d_hidden=(256,) * 4),
            dict(g_hidden=(256,) * 4, d_hidden=(32,)),      # сильный G, слабый D
            dict(g_hidden=(32,), d_hidden=(256,) * 4),      # слабый G, сильный D
        ],
        # (3) dropout в дискриминаторе и в генераторе
        "dropout": [dict(d_dropout=p) for p in (0.0, 0.1, 0.3, 0.5)]
                   + [dict(g_dropout=0.3), dict(g_dropout=0.3, d_dropout=0.3)],
    }
    all_rows = {}
    for name, variants in experiments.items():
        rows = []
        for i, v in enumerate(variants):
            cfg = {**base, **v}
            if name == "hidden_param_num":
                label = cfg["hidden_param_num"]
            elif name == "arch":
                label = f"G{list(cfg['g_hidden'])}/D{list(cfg['d_hidden'])}"
            else:
                label = f"G{cfg['g_dropout']}/D{cfg['d_dropout']}"
            print(f"\n=== {name}: {label} ===")
            t0 = time.time()
            G, _, _ = train_gan(**cfg, steps=args.exp_steps, batch=args.batch, lr=args.lr,
                                eval_every=args.exp_steps, verbose=True)
            m = evaluate(G, n=50000)
            n_params = sum(p.numel() for p in G.parameters())
            row = {name: label, **m, "G_params": n_params, "time_s": time.time() - t0}
            rows.append(row)
            plot_points(G, os.path.join(args.out, f"exp_{name}_{i}.png"), f"{name}: {label}")
        all_rows[name] = rows
        plot_experiment(rows, name, os.path.join(args.out, f"exp_{name}.png"), f"Влияние: {name}")

        # таблица в консоль
        print(f"\nРезультаты эксперимента «{name}»:")
        print(f"{'вариант':38s} {'mean_dist':>9s} {'within':>7s} {'upper':>6s} {'cover':>6s} {'L1':>6s}")
        for r in rows:
            print(f"{str(r[name]):38s} {r['mean_dist']:9.4f} {r['within_tol']:7.3f} "
                  f"{r['upper_share']:6.3f} {r['coverage']:6.3f} {r['hist_l1']:6.3f}")

    with open(os.path.join(args.out, "experiments.json"), "w") as f:
        json.dump(all_rows, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["main", "experiments", "all"], default="all")
    p.add_argument("--steps", type=int, default=10000, help="шагов обучения основной модели")
    p.add_argument("--exp-steps", type=int, default=6000, help="шагов обучения в каждом эксперименте")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.mode in ("main", "all"):
        run_main(args)
    if args.mode in ("experiments", "all"):
        run_experiments(args)
