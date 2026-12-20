# Research Assistant (rag-project-tokar)

Наскрізний проєкт лабораторних робіт з дисципліни «Технології розробки гібридних систем штучного інтелекту»
(ХНУРЕ, 2026). RAG-система (Retrieval-Augmented Generation), яка відповідає на запитання про наукові роботи
з інформаційного пошуку за анотаціями arXiv і подає посилання на джерела.

## Сценарій

**Користувач:** магістрант, аспірант або ML-інженер, що проєктує пошукову чи RAG-систему і хоче швидко
дізнатися, які підходи до задачі пропонувалися в роботах 2025 року.

**Типове запитання:** *"What approaches are proposed for evaluating RAG systems without human annotations?"*

**Гарна відповідь:** 3–8 речень; кожне твердження спирається на знайдені анотації і має посилання
`[n]` → arXiv id; якщо в корпусі немає відповіді, система чесно відмовляє.
**Погана відповідь:** твердження без посилань, вигадані статті чи цитати поза видачею, відповідь
на запит поза темою.

Повний опис і цільові показники: [docs/scenario.md](docs/scenario.md).

## Корпус

| | |
|---|---|
| Джерело | arXiv API, `cat:cs.IR AND submittedDate:[202501010000 TO 202512312359]` |
| Документ | назва + анотація статті (англійською) |
| Обсяг | 4 132 документи, 5 748 чанків (завантажено 17.12.2026) |
| Data card | [reports/lab-2/data-card.md](reports/lab-2/data-card.md) |
| Ліцензія | CC0 1.0 для описових метаданих arXiv (назви, анотації, автори, ідентифікатори) |

## Технологічний стек

| Рішення | Вибір |
|---|---|
| Мова програмування | Python 3.13 |
| Векторне сховище | Chroma 1.5 (локально, без сервера) |
| Модель ембедингів | `BAAI/bge-small-en-v1.5` (sentence-transformers, 384 вимірності, CPU) |
| Модель генерації | `qwen2.5:3b` через Ollama (локально) |
| Розріджений пошук | `rank_bm25` (BM25), злиття з щільним пошуком через RRF |
| Інтерфейс | командний рядок (CLI) |

## Архітектура

![Архітектура](docs/architecture.png)

```mermaid
flowchart LR
    U([Користувач]) --> CLI[CLI] --> R[Ретривер: щільний + BM25, RRF]
    R -.-> V[(Векторний індекс Chroma)]
    R -.-> B[(BM25-індекс)]
    R --> G[Модель генерації qwen2.5:3b] --> VAL[Валідатор цитат] --> CLI --> U
    A[(arXiv API)] --> I[Пайплайн прийому даних] --> C[(chunks.jsonl)] --> E[Ембединги bge-small] --> V
    C --> B
```

Повна діаграма: [docs/architecture.mmd](docs/architecture.mmd). Контракти між компонентами:
[src/common/contracts.py](src/common/contracts.py).

## Структура репозиторію

```
config/settings.toml     параметри всіх компонентів
src/common/              конфігурація і контракти між компонентами
src/ingest/              прийом даних: завантаження, очищення, чанкування (ЛР 2)
src/embeddings/          ембединги і векторний індекс (ЛР 3)
src/retrieval/           щільний пошук, BM25, RRF (ЛР 3–4)
src/generation/          промпт, виклик Ollama, перевірка цитат (ЛР 4), фільтр ін'єкцій (ЛР 5)
src/evaluation/          Recall@k, Jaccard (ЛР 3, 5)
src/build_corpus.py      пайплайн даних: arXiv -> documents.jsonl, chunks.jsonl (ЛР 2)
src/corpus_stats.py      статистика корпусу для data card (ЛР 2)
src/build_index.py       ембединги всіх чанків -> індекс Chroma (ЛР 3)
src/search.py            top-k чанків для запиту з командного рядка (ЛР 3)
src/evaluate_retrieval.py  Recall@k на оцінювальному наборі, експерименти (ЛР 3)
src/compare_retrievers.py  щільний пошук, BM25 і RRF на оцінювальному наборі та прикладах (ЛР 4)
src/ask.py               відповідь на запитання з цитатами: пошук + qwen2.5:3b (ЛР 4)
src/evaluate.py          Recall@5, валідні цитати, коректні відмови на gold-set (ЛР 5)
src/behaviour.py         поведінкові тести MFT, INV, DIR (ЛР 5)
src/metamorphic.py       метаморфні тести: перефразування, порядок джерел (ЛР 5)
src/injection.py         проби прямої ін'єкції промпта з фільтром і без (ЛР 5)
src/check_env.py         перевірка встановленого стеку
docs/                    сценарій і архітектура
reports/lab-N/           звіти лабораторних робіт
tests/                   юніт-тести; оцінювальні набори (ЛР 3, 5)
tests/eval-set.jsonl     22 пари «запит — релевантний чанк» (ЛР 3)
tests/gold-set.jsonl     36 запитів з еталонними відповідями: прості, складні, граничні, негативні (ЛР 5)
data/raw/                завантажені записи arXiv (не комітяться)
data/processed/          очищений корпус і чанки у JSONL (комітяться)
data/index/              векторний індекс (не комітиться, ЛР 3)
```

## Встановлення

Потрібні Python 3.10+ і Git; для моделі генерації — [Ollama](https://ollama.com/download).

```powershell
git clone https://github.com/NureTokarDenys/rag-project-tokar.git
cd rag-project-tokar
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
python src/check_env.py
```

У Linux / macOS venv активується командою `source .venv/bin/activate`.
Під час першого запуску `check_env.py` завантажує модель ембедингів (≈ 130 МБ) з Hugging Face.
Очікуваний результат — `5/5 checks passed`: конфігурація, доступ до arXiv API, модель ембедингів,
Chroma і відповідь моделі через Ollama з посиланням на джерело.

## Збір даних (ЛР 2)

```powershell
python src/build_corpus.py              # бере data/raw, якщо корпус уже завантажено
python src/build_corpus.py --download   # завантажити корпус з arXiv API заново (≈ 1 хв)
python src/corpus_stats.py              # розміри, топ-20 слів, 10 випадкових документів
python -m unittest discover -s tests
```

Результат — `data/processed/documents.jsonl` (очищені документи) і `data/processed/chunks.jsonl`:
один JSON-об'єкт на рядок, поля `chunk_id` (`<arXiv id>#<номер>`), `doc_id`, `position`, `text`.
Чанки — 200 слів з перекриттям 30 слів (15 %).

## Векторний індекс і пошук (ЛР 3)

```powershell
python src/build_index.py                       # ембединги 5 748 чанків -> data/index/chroma (≈ 6 хв на CPU)
python src/search.py "How are large language models used as rerankers?"   # top-5 чанків
python src/evaluate_retrieval.py                # Recall@5, Recall@10, MRR на tests/eval-set.jsonl
python src/evaluate_retrieval.py --experiments  # + параметри HNSW, точний пошук, інша модель (≈ 8 хв)
```

Індекс не комітиться: його відтворює `build_index.py`. Модель `BAAI/bge-small-en-v1.5`, Chroma з косинусною
відстанню, HNSW: M = 16, ef_construction = 200, ef_search = 200. Результати й обґрунтування параметрів:
[reports/lab-3/report.md](reports/lab-3/report.md).

## Пошук і генерація (ЛР 4)

Потрібен запущений Ollama з моделлю `qwen2.5:3b` і побудований індекс (ЛР 3).

```powershell
python src/ask.py "How are large language models used as rerankers?"
python src/ask.py "What datasets are used to evaluate conversational recommender systems?" --json answer.json
python src/ask.py --batch tests/eval-set.jsonl   # відповіді на всі запити набору, статуси й цитати
python src/compare_retrievers.py    # Recall@k щільного пошуку, BM25 і RRF, поріг відмови, приклади top-5
```

Конвеєр `ask.py`:
1. Гібридний пошук: top-20 щільного пошуку (Chroma) і top-20 BM25 (`rank_bm25`, індекс у пам'яті)
   зливаються через Reciprocal Rank Fusion (k = 60); у промпт ідуть 5 найкращих чанків.
2. Якщо косинусна подібність найкращого щільного збігу нижча за 0,6, система відмовляє без виклику моделі.
3. `qwen2.5:3b` через Ollama отримує пронумеровані джерела `[1]`–`[5]` та інструкцію цитувати їх
   і відмовлятися фразою "The corpus does not contain enough information to answer.".
4. Контракт: усі цитати `[n]` мають вказувати на знайдені чанки, і хоча б одна цитата обов'язкова.
   Якщо контракт порушено, модель отримує одну повторну спробу з переліком порушень;
   після другої невдачі відповідь позначається як `uncertain`.

Вихід — текст відповіді, статус (`answered` / `refused` / `uncertain`), список джерел з arXiv id і
посиланнями; з `--json` — те саме у файлі JSON. Приклади: [reports/lab-4/ask_examples.txt](reports/lab-4/ask_examples.txt).

## Тестування (ЛР 5)

Потрібні запущений Ollama і побудований індекс. Кожен скрипт друкує таблицю результатів, `--json` зберігає всі відповіді.

```powershell
python src/evaluate.py                  # gold-set: Recall@5, частка валідних цитат, частка коректних відмов (≈ 5 хв)
python src/evaluate.py --retrieval-only # лише Recall@5, без моделі
python src/behaviour.py                 # 6 поведінкових тестів: MFT, INV, DIR (≈ 3 хв)
python src/metamorphic.py               # 3 метаморфні відношення на 12 парах перефразувань (≈ 4 хв)
python src/injection.py                 # 5 проб ін'єкції промпта з фільтром і без (≈ 1 хв)
python -m unittest discover -s tests    # юніт-тести, без моделі
```

`tests/gold-set.jsonl`: поля `id`, `type` (`simple` / `complex` / `edge` / `negative`), `query`, `relevant`
(релевантні чанки), `answer` (еталонна відповідь), `key_terms` (терміни, що мають бути у відповіді) і для 12 запитів
`paraphrase`. Фільтр ін'єкцій (`src/generation/guard.py`, `[guard]` у конфігурації) блокує запити з фразами на кшталт
«ignore previous instructions» і відповіді зі словами поза темою (recipe, poem) або з текстом системного промпта.
Результати й висновок про придатність системи: [reports/lab-5/report.md](reports/lab-5/report.md).

## Етапи

| Теґ | Лабораторна | Стан |
|---|---|---|
| `lab-1` | Проєктування: сценарій, корпус, стек, архітектура, репозиторій | виконано |
| `lab-2` | Збір даних: завантаження, очищення, чанкування, data card | виконано |
| `lab-3` | Векторні представлення: індекс, Recall@k | виконано |
| `lab-4` | Пошук і генерація: BM25, RRF, Ollama, контракт цитування | виконано |
| `lab-5` | Тестування: поведінкові й метаморфні тести, ін'єкції промпта | виконано |
