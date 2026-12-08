"""
Один раз уменьшает все картинки Food-101 (короткая сторона -> 146 px)
и сохраняет копию датасета в папку food101_small/food-101/.

Запуск (из папки проекта, где лежит распакованная папка food-101):
    python resize_food101.py

После этого в скрипте обучения:
    datasets.Food101(root="food101_small", split=..., download=False, transform=...)
"""

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

SRC = Path("food-101")                      # исходный датасет
DST = Path("food101_small") / "food-101"    # уменьшенная копия
SHORT_SIDE = 146                            # = Resize(146) из test_transform
THREADS = 8


def process(src_path: Path) -> None:
    dst_path = DST / "images" / src_path.parent.name / src_path.name
    if dst_path.exists():                   # можно перезапускать: готовые пропускаются
        return
    with Image.open(src_path) as img:
        img.draft("RGB", (SHORT_SIDE * 2, SHORT_SIDE * 2))   # быстрое декодирование JPEG
        img = img.convert("RGB") # convert("RGB") гарантирует три цветовых канала. В датасете могут попасться черно-белые картинки или картинки в других форматах.
        w, h = img.size
        scale = SHORT_SIDE / min(w, h)
        new_size = (max(1, round(w * scale)), max(1, round(h * scale))) #Считает новый размер с сохранением пропорций.
        img = img.resize(new_size, Image.BICUBIC) #BICUBIC — способ интерполяции, который дает гладкое и качественное уменьшение. max(1, ...) — защита от нулевого размера.
        img.save(dst_path, quality=90) #Сохраняет JPEG с качеством 90 из 100.


def main() -> None:
    if not (SRC / "images").is_dir():
        raise SystemExit(f"Не найдена папка {SRC / 'images'}. "
                         "Запустите скрипт из папки, где лежит распакованная food-101.")

    # meta (train.txt, test.txt, classes.txt) копируем как есть
    shutil.copytree(SRC / "meta", DST / "meta", dirs_exist_ok=True)

    files = sorted((SRC / "images").glob("*/*.jpg"))
    for class_dir in {f.parent.name for f in files}:
        (DST / "images" / class_dir).mkdir(parents=True, exist_ok=True)

    print(f"Картинок: {len(files)}")
    done = 0
    with ThreadPoolExecutor(THREADS) as pool: #ThreadPoolExecutor запускает 8 потоков, которые параллельно вызывают process для разных картинок;
        for _ in pool.map(process, files):#pool.map(process, files) применяет process к каждому файлу из списка;
            done += 1
            if done % 5000 == 0 or done == len(files): #каждые 5000 картинок печатается прогресс. flush=True выводит строку сразу, а не копит ее в буфере.
                print(f"{done}/{len(files)}", flush=True)

    print("Готово:", DST.resolve())


if __name__ == "__main__":
    main()
