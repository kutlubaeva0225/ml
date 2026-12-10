import math, time, random, os, json
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")  # НОВОЕ: графики сохраняются в файлы, окна не открываются и не останавливают скрипт
import matplotlib.pyplot as plt

MAX_TR_TOKENS = 2000000
MAX_VALID_TOKENS = 50000
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # НОВОЕ: папка, где лежит этот скрипт
OUT_DIR = os.path.join(BASE_DIR, "results2")

os.makedirs(OUT_DIR, exist_ok=True)
LOG_PATH = os.path.join(OUT_DIR, "log.txt")

def out(name):
    # НОВОЕ: полный путь к файлу внутри results
    return os.path.join(OUT_DIR, name)

def log(msg):
    # печатает в консоль и дописывает в файл, чтобы утром всё можно было прочитать
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f: #"a" (append) — режим дописывания;  with ... as f: автоматически закрывает файл после выхода из блока, даже если произошла ошибка.
        f.write(msg + "\n")

assert torch.cuda.is_available(), "CUDA не найдена: PyTorch не видит видеокарту" #assert условие, "текст" проверяет условие и, если оно ложно, останавливает программу с этим текстом
device = torch.device("cuda")
log(f"\n========== Запуск {time.strftime('%Y-%m-%d %H:%M')} ==========")  # НОВОЕ: разделитель между запусками в log.txt
log(f"Видеокарта: {torch.cuda.get_device_name(0)}")
log(f"Результаты сохраняются в: {OUT_DIR}")

torch.manual_seed(9); random.seed(9) # фиксируем seed для воспроизводимости результатов
#---
def read_tokens(path, max_tokens):
    tokens = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            words = line.split()
            if not words: # если строка пустая, пропускаем её
                continue
            tokens += words + ['<eos>'] # добавляем токен конца строки
            if len(tokens) > max_tokens:
                break
        tokens = tokens[:max_tokens]
    return tokens

# ИСПРАВЛЕНО: пути от папки скрипта, чтобы файлы находились при запуске из любой папки
train_tokens = read_tokens(os.path.join(BASE_DIR, "train.txt"), MAX_TR_TOKENS)
valid_tokens = read_tokens(os.path.join(BASE_DIR, "valid.txt"), MAX_VALID_TOKENS)
test_tokens = read_tokens(os.path.join(BASE_DIR, "test.txt"), MAX_VALID_TOKENS)

# словарь строим только по обучающей части
counts = Counter(train_tokens) #Counter считает, сколько раз встречается каждое слово. Получается что-то вроде {'the': 18000, ',': 15000, '.': 12000, ..., 'Valkyria': 12, ...}
# ИСПРАВЛЕНО: if w != '<unk>' — в WikiText-2 уже есть токен <unk>, без условия он попал бы в словарь дважды
itos = ['<unk>'] + [w for w, _ in counts.most_common() if w != '<unk>'] # most_common() возвращает пары (слово, количество) в порядке убывания количества. itos — index to string, список слов по индексам
stoi = {w: i for i, w in enumerate(itos)} # stoi — string to index, словарь, который по слову возвращает его индекс enumerate выдаёт пары (номер, слово)

UNK = stoi['<unk>'] # индекс токена <unk>, который будет использоваться для неизвестных слов 0
vocab_size = len(itos) # размер словаря

def encode(words): #.get(ключ, значение_по_умолчанию)
    return torch.tensor([stoi.get(w, UNK) for w in words], dtype=torch.long) # stoi.get(w, UNK) возвращает индекс слова w, а если его нет в словаре, то возвращает индекс <unk>

def decode(ids):
    # ИСПРАВЛЕНО: '<eos>' без пробела — тогда заменяется и в самом начале текста
    return ' '.join(itos[i] for i in ids).replace('<eos>', '\n') #Номера превращаются обратно в слова, склеиваются через пробел, а <eos> (конец строки) заменяется на перенос строки, чтобы сгенерированный текст было удобнее читать.

train_data = encode(train_tokens)
valid_data = encode(valid_tokens)
test_data = encode(test_tokens)
log(f'словарь: {vocab_size}, train: {len(train_data)}, valid: {len(valid_data)}, test: {len(test_data)}')

#---
#модель учится сразу на ctx задачах «угадай следующее слово».
def get_batch(split, ctx, batch_size): #кусок текста x и тот же кусок, сдвинутый на одно слово вперёд (y)
    # ИСПРАВЛЕНО: было train_tokens (список слов-строк) — нужен тензор номеров train_data; добавлен test
    data = {'train': train_data, 'valid': valid_data, 'test': test_data}[split]
    ix = torch.randint(len(data) - ctx - 1, (batch_size, )) #ctx — это длина контекста: сколько слов модель видит за один раз
    x = torch.stack([data[i: i + ctx] for i in ix]) #torch.stack склеивает их в одну матрицу размера [batch_size, ctx].
    y = torch.stack([data[i + 1: i + ctx + 1] for i in ix])
    return x.to(device), y.to(device)

class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model = 256, n_heads = 4, n_layers = 4, ctx = 64, dropout = 0.2):
        super().__init__()
#n_layers — сколько блоков трансформера стоит друг на друге; d_model — размерность вектора каждого слова
        self.ctx = ctx
        #xᵢ = tok_emb(слово) + pos_emb(позиция i)
        self.tok_emb = nn.Embedding(vocab_size, d_model) #nn.Embedding(N, d) — это таблица из N строк, по вектору длины d в каждой.
        self.pos_emb = nn.Embedding(ctx, d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer( #Один блок трансформера
            d_model= d_model, nhead= n_heads, dim_feedforward=4 * d_model, #внутренний слой FFN в 4 раза шире
            dropout=dropout, batch_first = True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False) #Флаг enable_nested_tensor=False выключает внутреннюю оптимизацию PyTorch, которая не работает с norm_first=True
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size) #head — линейный слой, который превращает вектор длины 256 в vocab_size чисел, то есть логитов: по одной оценке для каждого слова словаря.
    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device) #получаем номера позиций
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos)) #tok_emb(idx) заменяет каждый номер на его вектор из таблицы
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        x = self.blocks(x, mask = mask, is_causal = True) # ИСПРАВЛЕНО: опечатка bloks -> blocks. is_causal=True — подсказка PyTorch, что маска каузальная. Это позволяет использовать более быструю реализацию
        return self.head(self.ln(x)) #Нормализация, затем перевод в логиты. Результат имеет форму [B, T, vocab_size]: для каждой позиции каждого примера получаются оценки, каким будет следующее слово.

#----
@torch.no_grad()
def estimate_loss(model, split, ctx, iters = 50, batch_size = 64):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(split, ctx, batch_size)
        logits = model(x)
        losses.append(F.cross_entropy(logits.view(-1, vocab_size), y.view(-1)).item())
    model.train()
    return sum(losses) / len(losses)

def train_model(n_heads=4, ctx=64, d_model=256, n_layers=4,
                steps=3000, batch_size=64, lr=3e-4, eval_every=250):
    model = TransformerLM(vocab_size, d_model, n_heads, n_layers, ctx).to(device)
    n_params = sum(p.numel() for p in model.parameters())  # НОВОЕ: число параметров модели (для отчёта)
    log(f'параметры: n_heads={n_heads}, ctx={ctx}, d_model={d_model}, n_layers={n_layers}, '
        f'всего весов: {n_params / 1e6:.1f} млн')
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    hist = {'step': [], 'train': [], 'valid': []}
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = get_batch('train', ctx, batch_size)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) #Обрезка градиентов: если общая длина вектора градиентов больше 1, его уменьшают до 1. Защита от редких «взрывов» градиента, которые могут испортить модель заодин шаг
        opt.step()

        if step % eval_every == 0 or step == steps:
            tr = estimate_loss(model, 'train', ctx) #Ошибка на train и valid. Если train падает, а valid растёт — модель заучивает обучающий текст, это переобучение
            va = estimate_loss(model, 'valid', ctx)
            hist['step'].append(step); hist['train'].append(tr); hist['valid'].append(va)
            log(f'step {step:5d} | train {tr:.3f} | valid {va:.3f} '   #math.exp(va) — перплексия: из скольких равновероятных слов модель в среднем «выбирает». Чем меньше, тем лучше.
                f'| ppl {math.exp(va):7.1f} | {time.time() - t0:.0f} c')
    hist['time_sec'] = time.time() - t0  
    return model, hist
#-----
@torch.no_grad()
def generate(model, prompt, n_words=60, temperature=1.0, top_k=None):
    model.eval()
    idx = encode(prompt.split()).unsqueeze(0).to(device)
    for _ in range(n_words):
        idx_cond = idx[:, -model.ctx:]                 # не больше длины контекста
        logits = model(idx_cond)[:, -1, :] / temperature
        logits[:, UNK] = -float('inf')                 # не генерируем <unk>
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float('inf')
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, 1)
        idx = torch.cat([idx, next_id], dim=1)
    model.train()
    return decode(idx[0].tolist())

def run_experiment(name, param, values, steps=2000):
    ppl, hists = {}, {}
    with open(out(f'samples_{name}.txt'), 'w', encoding='utf-8') as f:
        for v in values:
            log(f'\n===== {param} = {v} =====')
            torch.manual_seed(0)
            m, hs = train_model(**{param: v}, steps=steps, eval_every=500)  # **{param: v} — то же, что n_heads=v или ctx=v
            ppl[v] = math.exp(min(hs['valid']))
            hists[v] = hs
            text = generate(m, 'The game was', n_words=40, temperature=0.8)
            log(text)
            f.write(f'===== {param} = {v} | ppl = {ppl[v]:.1f} | время = {hs["time_sec"]:.0f} c =====\n{text}\n\n')
            del m; torch.cuda.empty_cache()  # освобождаем память видеокарты перед следующей моделью

    with open(out(f'{name}.json'), 'w') as f:
        json.dump({'ppl': ppl, 'hist': hists}, f, indent=2)

    # кривые valid loss всех вариантов на одном графике
    plt.figure()
    for v, hs in hists.items():
        plt.plot(hs['step'], hs['valid'], 'o-', label=f'{param} = {v}')
    plt.xlabel('шаг'); plt.ylabel('valid loss'); plt.legend(); plt.grid()
    plt.savefig(out(f'{name}_curves.png'), dpi=150); plt.close()

    # итоговая перплексия
    plt.figure()
    plt.plot([str(v) for v in ppl], list(ppl.values()), 'o-')
    plt.xlabel(param); plt.ylabel('перплексия (valid)'); plt.grid()
    plt.savefig(out(f'{name}_ppl.png'), dpi=150); plt.close()

    log(f'{param} -> перплексия: ' + ', '.join(f'{k}: {p:.1f}' for k, p in ppl.items()))
    return ppl

#----- 1. Базовая модель
log('\n######## Базовая модель ########')
model, hist = train_model(n_heads=4, ctx=64, steps=3000)

torch.save(model.state_dict(), out('base_model.pt'))
with open(out('base_hist.json'), 'w') as f:
    json.dump(hist, f, indent=2)

test_loss = estimate_loss(model, 'test', 64, iters=200)
log(f'TEST: loss {test_loss:.3f} | ppl {math.exp(test_loss):.1f}')

plt.figure()
plt.plot(hist['step'], hist['train'], label='train')
plt.plot(hist['step'], hist['valid'], label='valid')
plt.xlabel('шаг'); plt.ylabel('loss'); plt.legend(); plt.grid()
plt.savefig(out('base_loss.png'), dpi=150); plt.close()  # ИЗМЕНЕНО: savefig вместо show

prompts = ['The game was', 'In 1990 , the', 'He was born in']
with open(out('samples_base.txt'), 'w', encoding='utf-8') as f:
    for p in prompts:
        text = generate(model, p, n_words=50, temperature=0.8)
        log(f'>>> {text}\n')
        f.write(f'>>> {text}\n\n')

#----- 2. Температура
log('\n######## Температура ########')
with open(out('samples_temperature.txt'), 'w', encoding='utf-8') as f:
    for T in [0.3, 0.7, 1.0, 1.5]:
        torch.manual_seed(1)
        text = generate(model, 'The game was', n_words=50, temperature=T)
        log(f'--- T = {T} ---\n{text}\n')
        f.write(f'--- T = {T} ---\n{text}\n\n')

#----- 3. Число голов
log('\n######## Число голов ########')
run_experiment('heads', 'n_heads', [1, 2, 4, 8])

#----- 4. Длина контекста
log('\n######## Длина контекста ########')
run_experiment('ctx', 'ctx', [8, 32, 64, 128])

log(f'\nГотово. Все результаты в {OUT_DIR}')
