# Звіт з лабораторної роботи № 2. Розроблення RAG-системи. Збір даних

Виконав: ст. гр. ІПЗм-26-3 Токар Д. Перевірив: Дашенков Д. С. Харків — 2026.

# 1 МЕТА ТА ПОСТАНОВКА ЗАВДАННЯ

Мета роботи — отримати, очистити та підготувати корпус даних для подальшого індексування в RAG-системі Research Assistant, спроєктованій у лабораторній роботі 1.

Завдання лабораторної роботи:

- завантажити обраний корпус обсягом від 500 до 10 000 документів і задокументувати його джерело та ліцензію (завдання 1);
- реалізувати пайплайн очищення: нормалізацію кодування UTF-8, видалення базової HTML-розмітки, фільтрацію документів, коротших за 100 символів; вручну перевірити 10 випадкових документів після очищення (завдання 2);
- реалізувати чанкування фіксованого розміру 200–500 токенів з перекриттям 10–20 %, зберігаючи для кожного чанка ідентифікатор документа, порядковий номер і стабільний глобальний ідентифікатор (завдання 3);
- зберегти очищений і розбитий на чанки корпус у форматі JSONL і закомітити його, якщо розмір не перевищує лімітів GitHub (завдання 4);
- підготувати data card у файлі reports/lab-2/data-card.md (завдання 5).

Форма здачі: очищений, розбитий на чанки корпус у форматі JSONL, код пайплайну на GitHub, data card, звіт на DL, Git-теґ lab-2.

# 2 ТЕОРЕТИЧНІ ВІДОМОСТІ

Підготовка даних для RAG-системи складається з чотирьох послідовних етапів: отримання, очищення, чанкування та збереження. Якість цих етапів обмежує якість усієї системи: ретривер не знайде фрагмент, зміст якого зіпсовано під час очищення, а модель генерації не процитує документ, ідентифікатор якого втрачено.

**Отримання.** Дані беруться з публічного джерела з відомою ліцензією. Для arXiv це API, що повертає метадані статей у форматі Atom XML: назву, анотацію, авторів, категорії, дати подання та оновлення [1]. Умови використання API обмежують частоту запитів і забороняють поширювати повні тексти статей без дозволу авторів [2]; описові метадані, зокрема анотації, поширюються за ліцензією CC0 1.0 [3].

**Очищення** приводить тексти до єдиного вигляду: одне кодування й одна нормальна форма Unicode, без розмітки та зайвих пробілів, без дублікатів і порожніх документів. Очищення не повинно змінювати зміст: надто агресивне правило може видалити саме ті слова, за якими користувач шукатиме документ.

**Чанкування** (chunking) — поділ довгих документів на фрагменти, що індексуються незалежно. Найпростіша стратегія — фіксований розмір: текст ділиться на блоки із заданої кількості токенів або слів, а сусідні блоки частково перекриваються [4]; методичні вказівки рекомендують 200–500 токенів і перекриття 10–20 % довжини чанка. Перекриття зменшує ризик, що речення, важливе для відповіді, буде розрізане між двома чанками. Кожен чанк зберігає метадані для пошуку та цитування: ідентифікатор документа-джерела, позицію в документі та стабільний ідентифікатор чанка.

**Data card** — стислий структурований опис набору даних: походження, ліцензія, склад, статистики, відомі обмеження та придатність до використання. Підхід походить від model cards для моделей машинного навчання [5] і datasheets для наборів даних [6]; data cards узагальнюють їх для практичного документування наборів даних [7].

# 3 ХІД ВИКОНАННЯ РОБОТИ

## 3.1 Структура пайплайну

Пайплайн реалізовано мовою Python 3.13 без нових залежностей: завантаження й розбір XML виконуються стандартною бібліотекою (urllib, xml.etree). Код розміщено в пакеті src/ingest відповідно до структури, закладеної в лабораторній роботі 1:

- src/ingest/arxiv.py — завантаження записів з arXiv API сторінками;
- src/ingest/clean.py — очищення записів і перетворення їх на структури Document;
- src/ingest/chunking.py — чанкування фіксованого розміру з перекриттям;
- src/build_corpus.py — запуск пайплайну: завантаження, очищення, чанкування, збереження JSONL;
- src/corpus_stats.py — статистика корпусу для data card і випадкова вибірка для ручної перевірки;
- tests/test_ingest.py — юніт-тести очищення та чанкування.

Усі параметри (запит, розмір сторінки, затримка, мінімальна довжина документа, розмір чанка й перекриття, шляхи до файлів) читаються з config/settings.toml. Вихідні структури відповідають контрактам Document і Chunk з src/common/contracts.py, визначеним у лабораторній роботі 1. Повний код основних модулів наведено в додатку А.

## 3.2 Завантаження корпусу (завдання 1)

Корпус обрано в лабораторній роботі 1: анотації статей arXiv категорії cs.IR, подані у 2025 році. Джерело та ліцензію зафіксовано в таблиці 3.1.

Таблиця 3.1 — Джерело та ліцензія корпусу

| Характеристика | Значення |
|---|---|
| Джерело | arXiv API, https://export.arxiv.org/api/query |
| Запит | cat:cs.IR AND submittedDate:[202501010000 TO 202512312359] |
| Дата завантаження | 17.12.2026 |
| Кількість записів | 4 132 (значення totalResults збігається з кількістю завантажених) |
| Ліцензія | CC0 1.0 для описових метаданих arXiv [3] |
| Обмеження API | не частіше одного запиту на 3 с [2] |

Модуль arxiv.py запитує записи сторінками по 1 000 з сортуванням за датою подання, тож порядок сторінок стабільний і жоден запис не дублюється між сторінками. Між запитами витримується пауза 3 с згідно з умовами API. Відомо, що API іноді повертає порожню сторінку посередині видачі, тому порожня сторінка запитується повторно, до п'яти разів. Завантаження зайняло п'ять запитів; результат збережено без змін у data/raw/arxiv_cs_ir_2025.jsonl, щоб очищення можна було повторювати без повторного звернення до API.

## 3.3 Очищення (завдання 2)

Функція clean_text виконує послідовно:

1. нормалізацію Unicode у форму NFC — однакові символи з діакритикою мають однакове кодування;
2. декодування HTML-сутностей (&amp; → &);
3. видалення HTML-тегів;
4. розгортання LaTeX-команд форматування тексту (\textbf{G}enerative → Generative);
5. видалення м'яких переносів і зведення всіх пробільних символів до одного пробілу.

Після цього з arXiv-ідентифікатора прибирається номер версії (2501.01234v2 → 2501.01234), документи з однаковим ідентифікатором відкидаються як дублікати, а документи з анотацією, коротшою за 100 символів, фільтруються. Файли читаються та записуються в кодуванні UTF-8.

Перша версія видаляла теги регулярним виразом для будь-якої конструкції в кутових дужках. Перевірка показала, що у корпусі немає жодного HTML-тегу, натомість правило змінило 5 анотацій і видалило з них змістовні фрагменти: назви спеціальних токенів міркування LLM (<think>, <search>, <answer>) та позначення кортежів (<query, passage>, <users, items, attributes>). Тому вираз обмежено переліком назв справжніх HTML-тегів (a, b, i, em, p, br, div, span, sub, sup тощо, лістинг А.2), а збереження таких фрагментів закріплено юніт-тестом.

Крок розгортання LaTeX додано за результатами ручної перевірки (розділ 3.4). Автори виділяють літери акронімів командами форматування, наприклад \underline{C}ounterfactual \underline{E}nhanced \underline{T}emporal ... (CETRec). У такому вигляді слово Counterfactual не знайде ні BM25, ні модель ембедингів. Формули ($O(n \log n)$, \times) є змістом і не змінюються. Вплив кожного кроку на корпус наведено в таблиці 3.2.

Таблиця 3.2 — Вплив кроків очищення на корпус

| Крок | Документів змінено або відкинуто |
|---|---|
| Нормалізація NFC | 0 (усі записи API вже в NFC) |
| HTML-сутності | 0 |
| HTML-теги | 0 |
| LaTeX-форматування | 164 |
| Переноси рядків і зайві пробіли | 269 |
| Дублікати за arXiv id | 0 |
| Анотації, коротші за 100 символів | 0 |

Отже, arXiv API повертає вже чистий UTF-8 без HTML, і кількість документів після очищення не змінилася: 4 132. Найкоротша анотація містить 25 слів, тож поріг у 100 символів у цьому корпусі нічого не відсікає; він залишений як захист для інших запитів.

## 3.4 Ручна перевірка 10 випадкових документів

Скрипт corpus_stats.py виводить 10 випадкових документів (генератор з початковим значенням 2, тож вибірку можна відтворити). Кожен документ переглянуто повністю й порівняно із сирим записом API. Результати наведено в таблиці 3.3.

Таблиця 3.3 — Результати ручної перевірки документів після очищення

| arXiv id | Основна категорія | Слів | Чанків | Спостереження |
|---|---|---|---|---|
| 2502.12799 | cs.CL | 176 | 1 | Чистий текст; акроніми (TIIR, MLLM, MME) збережені |
| 2504.07105 | cs.IR | 174 | 1 | Чистий текст |
| 2503.07664 | q-bio.QM | 121 | 1 | Чистий текст, але тема медична — потрапив через перехресну публікацію |
| 2509.09459 | cs.IR | 126 | 1 | Чистий текст |
| 2505.09033 | cs.IR | 126 | 1 | Чистий текст |
| 2508.06600 | cs.CL | 240 | 2 | Числа з відсотками (3.86%, 70.1%) і нумерація (1), (2) збережені |
| 2507.03047 | cs.CL | 193 | 1 | Знайдено LaTeX \underline{C}ounterfactual; посилання на код збережене |
| 2506.03699 | cs.IR | 235 | 2 | Знайдено LaTeX \textbf{G}enerative; посилання на GitHub збережене |
| 2502.00752 | cs.AI | 121 | 1 | Чистий текст |
| 2505.02560 | cs.IR | 209 | 2 | Сирий текст мав два переноси рядків — прибрані |

Спостереження:

- у всіх 10 документах немає розмітки, переносів рядків і зіпсованих символів, назви й анотації збережені повністю;
- у 2 з 10 документів LaTeX-форматування розривало слова; після цього додано крок розгортання LaTeX, який у всьому корпусі виправив 164 документи;
- 2 з 10 документів містять посилання на репозиторії з кодом; посилання залишено, бо вони корисні для відповіді на запитання про відтворюваність;
- 1 з 10 документів не належить до тематики інформаційного пошуку (медичний набір даних), що підтверджує обмеження корпусу, описане в data card.

## 3.5 Чанкування (завдання 3)

Обрано чанкування фіксованого розміру за словами: 200 слів з перекриттям 30 слів (15 %). Перед поділом до анотації додається назва статті, бо назва зазвичай найточніше передає тему роботи і має потрапити хоча б в один чанк.

```
def split_words(words, size, overlap):
    step = size - overlap
    parts, start = [], 0
    while True:
        parts.append(words[start:start + size])
        if start + size >= len(words):
            return parts
        start += step
```

Розмір 200 слів обрано за статистикою з лабораторної роботи 1: назва з анотацією містить у середньому 188 слів, тож більшість документів вміщується в один чанк і не розрізається. Для моделі ембедингів bge-small-en-v1.5 (вікно 512 токенів) повний чанк із 200 слів має від 217 до 418 токенів, у середньому 286, тобто потрапляє в рекомендований діапазон 200–500 токенів. Найдовший чанк корпусу має 424 токени, тож жоден чанк не буде обрізаний моделлю.

Ідентифікатор чанка має вигляд «arXiv id#номер», наприклад 2506.03699#1. Він стабільний: не залежить від порядку документів у файлі й від дати завантаження, тож посилання на чанк залишається дійсним після повторного запуску пайплайну.

## 3.6 Збереження у JSONL (завдання 4)

Пайплайн записує два файли, один JSON-об'єкт на рядок:

- data/processed/documents.jsonl — 4 132 очищені документи з метаданими (назва, автори, категорії, дата, URL), 6,9 МБ;
- data/processed/chunks.jsonl — 5 748 чанків з полями chunk_id, doc_id, position, text, 6,7 МБ.

Приклад запису чанка (текст скорочено):

```
{"chunk_id": "2506.03699#1", "doc_id": "2506.03699", "position": 1,
 "text": "delivering consistent performance gains as models are scaled up. Specifically, ..."}
```

Обидва файли значно менші за ліміт GitHub (100 МБ на файл), тому їх закомічено без Git LFS. Для цього в .gitignore каталог data/processed/ виключено з ігнорування, а сирі дані (data/raw) і майбутній векторний індекс (data/index) залишаються поза репозиторієм, бо відтворюються пайплайном.

## 3.7 Data card (завдання 5)

Data card збережено у reports/lab-2/data-card.md. Вона містить джерело й ліцензію, склад файлів і поля записів, розмір корпусу до та після очищення, параметри чанкування, кількість і середній розмір чанків, розподіл за категоріями та місяцями, топ-20 слів і відомі обмеження корпусу. Усі числа отримано скриптом corpus_stats.py; його вивід збережено в reports/lab-2/corpus_stats_output.txt.

## 3.8 Тестування

Юніт-тести (tests/test_ingest.py, 10 тестів, модуль unittest) перевіряють видалення тегів і сутностей, збереження кутових дужок і формул, розгортання LaTeX, нормалізацію Unicode, відкидання дублікатів і коротких документів, а також чанкування: перекриття, відсутність порожнього хвоста, коротший за розмір документ і формат ідентифікаторів. Усі тести пройдено.

# 4 РЕЗУЛЬТАТИ

Вивід пайплайну (python src/build_corpus.py):

```
raw entries:        4132
duplicates:         0
with HTML tags:     0
with HTML entities: 0
not NFC:            0
LaTeX formatting:   164
extra whitespace:   269
shorter than 100:   0
documents kept:     4132 -> data/processed/documents.jsonl
chunks:             5748 -> data/processed/chunks.jsonl
documents split:    1616
words per chunk:    mean 143.5, min 25, max 200
```

Основні характеристики отриманого корпусу наведено в таблиці 4.1, топ-20 слів — у таблиці 4.2.

Таблиця 4.1 — Характеристики корпусу після обробки

| Показник | Значення |
|---|---|
| Документів до / після очищення | 4 132 / 4 132 |
| Символів до / після очищення | 5 863 284 / 5 857 780 |
| Слів після очищення | 776 375 |
| Слів на документ | середнє 187,9, медіана 187, мін. 25, макс. 314 |
| Чанків | 5 748 |
| Слів на чанк | середнє 143,5, медіана 163, мін. 25, макс. 200 |
| Токенів на чанк (bge-small-en-v1.5) | середнє 209,3, медіана 238, макс. 424 |
| Документів з 1 / 2 чанками | 2 516 / 1 616 |
| Основна категорія cs.IR | 2 626 документів (63,6 %) |

Таблиця 4.2 — Топ-20 слів корпусу (без службових слів)

| № | Слово | К-сть | № | Слово | К-сть |
|---|---|---|---|---|---|
| 1 | models | 4 804 | 11 | framework | 2 535 |
| 2 | retrieval | 4 594 | 12 | llms | 2 534 |
| 3 | recommendation | 3 512 | 13 | large | 2 330 |
| 4 | data | 3 278 | 14 | knowledge | 2 279 |
| 5 | model | 3 139 | 15 | methods | 2 121 |
| 6 | user | 3 025 | 16 | generation | 2 082 |
| 7 | systems | 3 023 | 17 | search | 2 081 |
| 8 | language | 2 887 | 18 | learning | 1 955 |
| 9 | information | 2 829 | 19 | across | 1 765 |
| 10 | performance | 2 617 | 20 | datasets | 1 762 |

Середній розмір чанка (143,5 слова) менший за заданий (200), бо 61 % документів вміщуються в один чанк, а другий чанк документа містить лише залишок анотації: у середньому 61 слово, з яких 30 — перекриття. 613 других чанків коротші за 50 слів. Такі чанки майже повторюють кінець першого чанка; чи погіршують вони пошук, буде перевірено показником Recall@k у лабораторній роботі 3.

Словник корпусу підтверджує тематику: серед найчастотніших слів — retrieval, search, information, knowledge, generation. Водночас recommendation та user у топ-6 показують, що значна частина корпусу стосується рекомендаційних систем: слово recommend є в назві 27 % документів. Це враховано в data card як обмеження: на запитання про пошук ретривер може повертати роботи з рекомендацій.

# 5 ВИСНОВКИ

У ході роботи реалізовано пайплайн підготовки даних для RAG-системи Research Assistant: завантаження з arXiv API, очищення, чанкування та збереження у JSONL. Завантажено 4 132 анотації статей arXiv категорії cs.IR за 2025 рік, ліцензія CC0 1.0; кількість збігається з оцінкою API з лабораторної роботи 1.

Очищення виконує нормалізацію Unicode, видалення HTML-розмітки та сутностей, розгортання LaTeX-форматування й нормалізацію пробілів. Перевірка на реальному корпусі показала, що наївне видалення всього в кутових дужках зіпсувало б 5 анотацій, а ручний перегляд 10 документів виявив LaTeX-форматування, яке розривало слова; обидві проблеми виправлено й закріплено тестами. Отже, правила очищення варто перевіряти на даних, а не лише на очікуваних прикладах.

Корпус розбито на 5 748 чанків по 200 слів з перекриттям 15 % і стабільними ідентифікаторами «arXiv id#номер». Жоден чанк не перевищує вікна моделі ембедингів. Очищений корпус і чанки (6,9 МБ і 6,7 МБ) закомічено в репозиторій, підготовлено data card зі статистиками й обмеженнями корпусу.

Відкритими для наступних робіт залишаються короткі хвостові чанки (613 чанків до 50 слів) і тематичний зсув корпусу в бік рекомендаційних систем; їх вплив на якість пошуку буде оцінено в лабораторній роботі 3.

# 6 ПОСИЛАННЯ НА РЕПОЗИТОРІЙ

Репозиторій з програмним кодом: https://github.com/NureTokarDenys/rag-project-tokar, теґ lab-2.

Відеозапис захисту: додається в разі асинхронного захисту.

# 7 ДЕКЛАРАЦІЯ ЩОДО ВИКОРИСТАННЯ ІНСТРУМЕНТІВ ШТУЧНОГО ІНТЕЛЕКТУ

**Застосовані сервіси та моделі.** Під час виконання роботи використовувався асистент Claude Code (застосунок Claude для Windows) з моделлю Claude Opus 5.5 (claude-opus-5-5, Anthropic). Токенізатор моделі BAAI/bge-small-en-v1.5 використано лише для підрахунку довжини чанків.

**Роль ШІ.** Асистент:

- згенерував код пайплайну (arxiv.py, clean.py, chunking.py, build_corpus.py), скрипт статистики corpus_stats.py і юніт-тести;
- запустив пайплайн, проаналізував результати та запропонував виправлення правил очищення;
- склав data card, оновив README.md і підготував чернетку тексту звіту.

**Розділи та обсяг використання.** ШІ залучався до всіх розділів звіту, до data card і до всього нового коду цієї роботи. Параметри корпусу й чанкування успадковано з рішень лабораторної роботи 1, прийнятих автором.

**Перевірка результатів.** Код запущено на комп'ютері автора; усі числа у звіті та data card отримано з виводу скриптів build_corpus.py і corpus_stats.py, а не з відповіді ШІ. Юніт-тести пройдено (10 з 10). Під час перевірки виявлено й виправлено дві помилки першої версії очищення: видалення змістовних фрагментів у кутових дужках і розриви слів LaTeX-командами. Кількість документів звірено зі значенням totalResults arXiv API, ліцензію — зі сторінкою ліцензій arXiv.

**Спостереження.** ШІ швидко генерує типовий пайплайн, але правила очищення, написані «за шаблоном», виявилися шкідливими для реального корпусу. Помилки знайдено лише завдяки підрахунку змін на всьому корпусі та ручному перегляду документів, тому для задач підготовки даних RAG-систем така перевірка обов'язкова.

# ПЕРЕЛІК ДЖЕРЕЛ ПОСИЛАННЯ

1. arXiv API User's Manual. URL: https://info.arxiv.org/help/api/user-manual.html (дата звернення: 17.12.2026).
2. arXiv API Terms of Use. URL: https://info.arxiv.org/help/api/tou.html (дата звернення: 17.12.2026).
3. arXiv License and Copyright. URL: https://info.arxiv.org/help/license/index.html (дата звернення: 17.12.2026).
4. LangChain. Text splitters. URL: https://python.langchain.com/docs/concepts/text_splitters/ (дата звернення: 17.12.2026).
5. Mitchell M., Wu S., Zaldivar A. et al. Model Cards for Model Reporting // Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT* 2019). New York : ACM, 2019. С. 220–229.
6. Gebru T., Morgenstern J., Vecchione B. et al. Datasheets for Datasets // Communications of the ACM. 2021. Т. 64, № 12. С. 86–92.
7. Pushkarna M., Zaldivar A., Kjartansson O. Data Cards: Purposeful and Transparent Dataset Documentation for Responsible AI. 2022. URL: https://arxiv.org/abs/2204.01075 (дата звернення: 17.12.2026).

# ДОДАТОК А. Програмний код пайплайну даних

Лістинг А.1 — Модуль src/ingest/arxiv.py

```
"""Download arXiv abstracts through the public API (export.arxiv.org/api/query)."""
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "os": "http://a9.com/-/spec/opensearch/1.1/",
      "arxiv": "http://arxiv.org/schemas/atom"}


def fetch_page(query, start, size):
    params = {"search_query": query, "start": start, "max_results": size,
              "sortBy": "submittedDate", "sortOrder": "ascending"}
    with urllib.request.urlopen(f"{API}?{urllib.parse.urlencode(params)}", timeout=120) as r:
        return ET.fromstring(r.read())


def parse_entry(e):
    url = e.findtext("a:id", namespaces=NS)
    return {
        "id": url.rsplit("/abs/", 1)[1],
        "title": e.findtext("a:title", namespaces=NS),
        "summary": e.findtext("a:summary", namespaces=NS),
        "authors": [a.findtext("a:name", namespaces=NS) for a in e.findall("a:author", namespaces=NS)],
        "categories": [c.get("term") for c in e.findall("a:category", namespaces=NS)],
        "primary_category": e.find("arxiv:primary_category", NS).get("term"),
        "published": e.findtext("a:published", namespaces=NS),
        "updated": e.findtext("a:updated", namespaces=NS),
    }


def download(query, page_size, delay, retries=5):
    """All entries of the query, page by page; the API asks for one request every `delay` seconds."""
    entries, start, total = [], 0, None
    while total is None or start < total:
        for attempt in range(retries):
            feed = fetch_page(query, start, page_size)
            total = int(feed.findtext("os:totalResults", namespaces=NS))
            page = feed.findall("a:entry", NS)
            time.sleep(delay)
            # the API sometimes returns an empty page in the middle of the result set; asking again helps
            if page or start >= total:
                break
            print(f"   empty page at {start}, retry {attempt + 1}")
        else:
            raise RuntimeError(f"arXiv API returned no entries at start={start}")
        entries += [parse_entry(e) for e in page]
        start += len(page)
        print(f"   {len(entries)} / {total}")
    return entries, total
```

Лістинг А.2 — Модуль src/ingest/clean.py

```
"""Cleaning of raw arXiv entries into Documents."""
import html
import re
import unicodedata

from common.contracts import Document

# Only real HTML tags are removed. Angle brackets in abstracts are usually content:
# "<think>", "<query, passage>", "<users, items, attributes>", "p<0.05".
TAG = re.compile(r"</?(?:a|b|i|u|em|strong|p|br|div|span|sub|sup|tt|code|pre|font|ul|ol|li)\b[^<>]*>", re.I)
# Authors highlight acronyms with LaTeX: "\underline{C}ounterfactual" must become "Counterfactual" for search.
# Math ($...$, \times, \log) is content and stays.
LATEX_FMT = re.compile(r"\\(?:textbf|textit|textsc|texttt|textrm|text|emph|underline)\{([^{}]*)\}")


def unwrap_latex(s):
    while True:
        res = LATEX_FMT.sub(r"\1", s)
        if res == s:
            return res
        s = res


def clean_text(s):
    s = unicodedata.normalize("NFC", s)
    s = html.unescape(s)
    s = TAG.sub(" ", s)
    s = unwrap_latex(s)
    s = s.replace("\u00ad", "")
    return " ".join(s.split())


def strip_version(arxiv_id):
    return re.sub(r"v\d+$", "", arxiv_id)


def to_document(raw):
    doc_id = strip_version(raw["id"])
    return Document(
        doc_id=doc_id,
        title=clean_text(raw["title"]),
        text=clean_text(raw["summary"]),
        authors=raw["authors"],
        categories=raw["categories"],
        published=raw["published"][:10],
        url=f"https://arxiv.org/abs/{doc_id}",
    )


def clean_corpus(entries, min_chars):
    """Returns the kept documents and counters of what was dropped or changed."""
    docs, seen = [], set()
    stats = {"raw": len(entries), "duplicates": 0, "too_short": 0, "html": 0, "entities": 0, "not_nfc": 0, "latex": 0,
             "whitespace": 0}
    for raw in entries:
        s = raw["title"] + raw["summary"]
        stats["whitespace"] += any(" ".join(raw[k].split()) != raw[k] for k in ("title", "summary"))
        stats["html"] += bool(TAG.search(s))
        stats["latex"] += bool(LATEX_FMT.search(s))
        stats["entities"] += html.unescape(s) != s
        stats["not_nfc"] += unicodedata.normalize("NFC", s) != s
        doc = to_document(raw)
        if doc.doc_id in seen:
            stats["duplicates"] += 1
            continue
        seen.add(doc.doc_id)
        if len(doc.text) < min_chars:
            stats["too_short"] += 1
            continue
        docs.append(doc)
    stats["kept"] = len(docs)
    return docs, stats
```

Лістинг А.3 — Модуль src/ingest/chunking.py

```
"""Fixed-size chunking by words with overlap."""
from common.contracts import Chunk


def split_words(words, size, overlap):
    step = size - overlap
    parts, start = [], 0
    while True:
        parts.append(words[start:start + size])
        if start + size >= len(words):
            return parts
        start += step


def chunk_document(doc, size, overlap):
    # the title goes into the first chunk: it is often the best summary of the paper
    words = f"{doc.title}. {doc.text}".split()
    return [Chunk(chunk_id=f"{doc.doc_id}#{i}", doc_id=doc.doc_id, position=i, text=" ".join(p))
            for i, p in enumerate(split_words(words, size, overlap))]
```

Лістинг А.4 — Скрипт src/build_corpus.py

```
"""Data pipeline (lab 2): download arXiv abstracts, clean them, split into chunks, save JSONL.

    python src/build_corpus.py             uses data/raw if it is already downloaded
    python src/build_corpus.py --download  downloads the corpus again
"""
import argparse
import json
from dataclasses import asdict
from datetime import date
from statistics import mean

from common import config
from ingest import arxiv, chunking, clean


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--download", action="store_true", help="download the corpus even if data/raw exists")
    args = ap.parse_args()

    cfg = config.load()
    c, ch = cfg["corpus"], cfg["chunking"]
    raw_path = config.project_path(c["raw_path"])

    if args.download or not raw_path.exists():
        print(f"downloading: {c['query']}")
        entries, total = arxiv.download(c["query"], c["page_size"], c["request_delay_seconds"])
        write_jsonl(raw_path, entries)
        print(f"saved {len(entries)} entries (totalResults {total}, {date.today()}) to {c['raw_path']}")
    entries = read_jsonl(raw_path)

    docs, stats = clean.clean_corpus(entries, c["min_document_chars"])
    chunks = [x for d in docs for x in chunking.chunk_document(d, ch["chunk_words"], ch["overlap_words"])]
    write_jsonl(config.project_path(c["documents_path"]), [asdict(d) for d in docs])
    write_jsonl(config.project_path(c["chunks_path"]), [asdict(x) for x in chunks])

    sizes = [len(x.text.split()) for x in chunks]
    print(f"raw entries:        {stats['raw']}")
    print(f"duplicates:         {stats['duplicates']}")
    print(f"with HTML tags:     {stats['html']}")
    print(f"with HTML entities: {stats['entities']}")
    print(f"not NFC:            {stats['not_nfc']}")
    print(f"LaTeX formatting:   {stats['latex']}")
    print(f"extra whitespace:   {stats['whitespace']}")
    print(f"shorter than {c['min_document_chars']}:   {stats['too_short']}")
    print(f"documents kept:     {stats['kept']} -> {c['documents_path']}")
    print(f"chunks:             {len(chunks)} -> {c['chunks_path']}")
    print(f"documents split:    {sum(1 for d in docs if len(f'{d.title}. {d.text}'.split()) > ch['chunk_words'])}")
    print(f"words per chunk:    mean {mean(sizes):.1f}, min {min(sizes)}, max {max(sizes)}")


if __name__ == "__main__":
    main()
```
