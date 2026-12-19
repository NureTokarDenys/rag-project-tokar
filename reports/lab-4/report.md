# Звіт з лабораторної роботи № 4. Розроблення RAG-системи. Алгоритми пошуку

Виконав: ст. гр. ІПЗм-26-3 Токар Д. Ю. Перевірив: Дашенков Д. С. Харків — 2026

# 1 МЕТА ТА ПОСТАНОВКА ЗАВДАННЯ

Мета роботи — реалізувати повний цикл пошуку та генерації в RAG-системі Research Assistant з використанням безкоштовної локальної моделі генерації: щільний і розріджений пошук, їх злиття, формування промпта зі знайденим контекстом та інструкціями щодо цитування, а також контракт, що перевіряє вихід моделі.

Завдання лабораторної роботи:

- реалізувати щільний пошук як функцію, що повертає top-K чанків з векторного індексу лабораторної роботи 3 (завдання 1);
- реалізувати розріджений пошук BM25 над тим самим корпусом і порівняти обидва алгоритми на 3–5 запитах (завдання 2);
- реалізувати гібридний пошук через Reciprocal Rank Fusion з k = 60 (завдання 3);
- реалізувати етап генерації: промпт з 3–5 знайденими чанками, виклик локальної моделі через бібліотеку ollama, інструкції цитувати джерела за номерами й відмовлятися за недостатнього контексту (завдання 4);
- реалізувати контракт на стику моделі й детермінованого коду: виокремлення цитованих ідентифікаторів, перевірку їх належності до знайдених чанків і визначену поведінку в разі невідповідності (завдання 5);
- поєднати компоненти в CLI-скрипт зі структурованим виводом у консоль або JSON і продемонструвати його на кількох запитах (завдання 6).

Форма здачі: працююча end-to-end RAG-система з CLI-інтерфейсом, код на GitHub, звіт reports/lab-4/report.md, звіт у форматі PDF на DL, Git-теґ lab-4.

# 2 ТЕОРЕТИЧНІ ВІДОМОСТІ

**BM25** — функція ранжування з імовірнісної моделі релевантності [1]. Оцінка документа D для запиту Q є сумою внесків термів запиту:

score(D, Q) = Σ IDF(q) · f(q, D) · (k1 + 1) / (f(q, D) + k1 · (1 − b + b · |D| / avgdl)),

де f(q, D) — частота терма q у документі, |D| — довжина документа в термах, avgdl — середня довжина документа в корпусі, k1 керує насиченням частоти терма, b — нормалізацією за довжиною. У пакеті rank_bm25 (клас BM25Okapi) IDF(q) = ln((N − n(q) + 0,5) / (n(q) + 0,5)), де N — кількість документів, n(q) — кількість документів з термом; від'ємні значення IDF для термів, що трапляються більш ніж у половині документів, замінюються на 0,25 від середнього IDF [2]. BM25 сильний на запитах з точними термінами (назви методів, наборів даних, моделей), а щільний пошук — на перефразованих запитах, тому їх поєднують.

**Reciprocal Rank Fusion** (RRF) [3] об'єднує кілька ранжованих списків без нормалізації оцінок, які в різних алгоритмів мають різні шкали (косинусна подібність і BM25):

RRF(d) = Σ_i 1 / (k + rank_i(d)),

де rank_i(d) — позиція документа d у списку алгоритму i, k — константа (типово 60), що зменшує вплив різниці між першими позиціями. Документ, якого немає у списку, внеску від нього не отримує.

**Генерація, доповнена пошуком** (RAG) [4] передає моделі генерації знайдені уривки разом із запитом, щоб відповідь спиралася на корпус, а не на параметричні знання моделі. Для локального запуску використано Ollama — сервер моделей з HTTP API і Python-клієнтом ollama [5, 6]; модель qwen2.5:3b (3,1 млрд параметрів, квантування Q4_K_M, 1,9 ГБ) [7] обрано в лабораторній роботі 1 під відеокарту з 4 ГБ пам'яті.

**Контракт на стику** моделі й детермінованого коду визначає формат виходу моделі, правила його перевірки та поведінку, якщо вихід непридатний. Вихід мовної моделі недетермінований за формою, тому код не повинен покладатися на те, що модель виконала інструкції промпта: кожну відповідь треба перевірити.

# 3 ХІД ВИКОНАННЯ РОБОТИ

## 3.1 Структура коду

До коду лабораторної роботи 3 додано такі модулі:

- src/retrieval/bm25.py — токенізація і ретривер BM25Retriever на rank_bm25;
- src/retrieval/hybrid.py — функція rrf і гібридний ретривер HybridRetriever;
- src/generation/prompt.py — системні інструкції, формування промпта з пронумерованих джерел, повідомлення для повторної спроби;
- src/generation/llm.py — клієнт OllamaLLM;
- src/generation/citations.py — контракт: розбір цитат, перевірка, розпізнавання відмови;
- src/generation/rag.py — конвеєр RAG: пошук → поріг відмови → генерація → перевірка → повторна спроба;
- src/ask.py — CLI для одного запиту або пакета запитів з виводом у консоль і JSON;
- src/compare_retrievers.py — порівняння щільного пошуку, BM25 і RRF;
- tests/test_rag.py — юніт-тести нових модулів.

Усі параметри (k1, b, кількість кандидатів, k для RRF, поріг подібності, параметри моделі, кількість повторних спроб) винесено в config/settings.toml. Ретривери повертають RetrievedChunk, а конвеєр — Answer з контрактів src/common/contracts.py; до Answer додано поля attempts (кількість викликів моделі) і notes (причини відмови чи невпевненості). Повний код наведено в додатку А.

## 3.2 Щільний пошук (завдання 1)

Щільний пошук реалізовано в лабораторній роботі 3 класом DenseRetriever: метод search(query, k) кодує запит моделлю BAAI/bge-small-en-v1.5 з інструкцією для запитів і повертає k найближчих чанків з індексу Chroma (HNSW, M = 16, ef_construction = 200, ef_search = 200) з косинусною подібністю як оцінкою. У цій роботі він використовується без змін: для злиття береться top-20, бо в лабораторній роботі 3 всі еталонні чанки потрапили в перші 20 результатів (Recall@20 = 1,00).

## 3.3 Розріджений пошук BM25 (завдання 2)

Для BM25 використано пакет rank_bm25, обраний у лабораторній роботі 1. Корпус з 5 748 чанків невеликий, тому індекс будується в пам'яті з data/processed/chunks.jsonl під час запуску за 0,5 с і не зберігається на диск; пошук займає близько 6 мс на запит. Параметри k1 = 1,5 і b = 0,75 — типові значення rank_bm25.

Токенізація: нижній регістр, слова з латинських літер і цифр, вилучення 77 стоп-слів англійської мови та грубе зведення множини до однини (кінцеве «s» відкидається у словах, довших за три символи, крім закінчення «ss»), щоб запит «rerankers» збігався з «reranker». Середня довжина чанка після токенізації — 108 термів, словник — 18 263 терми. Ретривер повертає лише чанки з додатною оцінкою.

## 3.4 Гібридний пошук RRF (завдання 3)

Функція rrf(lists, k) підсумовує 1 / (k + rank) для кожного чанка за всіма списками й повертає новий ранжований список RetrievedChunk з джерелом «hybrid». HybridRetriever бере top-20 щільного пошуку і top-20 BM25 (параметр retrieval.candidates) та зливає їх з k = 60. Метод parts повертає обидва вихідні списки окремо: конвеєру потрібна косинусна подібність найкращого щільного результату для порогу відмови (підрозділ 3.5), а оцінка RRF такої інформації не несе.

## 3.5 Генерація (завдання 4)

Конвеєр RAG (src/generation/rag.py) для кожного запиту виконує такі кроки:

1. Гібридний пошук і відбір 5 найкращих чанків (generation.context_chunks).
2. Поріг відмови: якщо косинусна подібність найкращого щільного результату менша за 0,6, система відповідає фразою відмови без виклику моделі. Поріг потрібен, бо BM25 знаходить чанки з додатною оцінкою майже для будь-якого запиту, і модель отримала б нерелевантний контекст. Значення обґрунтовано в підрозділі 4.2.
3. Формування промпта. Системне повідомлення містить роль і п'ять правил: використовувати лише факти з джерел; після кожного твердження ставити номери джерел у квадратних дужках ([1] або [2][4]); цитувати лише наявні номери; відповідати 3–8 реченнями без вступу; якщо джерела не відповідають на запитання, відповісти рівно фразою «The corpus does not contain enough information to answer.». Повідомлення користувача містить пронумеровані джерела у форматі «[n] "назва статті" (arXiv:id)» з текстом чанка і запитання. Назву статті додано, бо другі чанки статей її не містять.
4. Виклик qwen2.5:3b через ollama.Client.chat з параметрами temperature = 0, seed = 42, num_ctx = 4096, num_predict = 512. Промпт з п'ятьма чанками займає 1 200–1 800 токенів.
5. Перевірка відповіді контрактом і за потреби повторна спроба (підрозділ 3.6).

Перші промпти перевірено на 22 запитах оцінювального набору лабораторної роботи 3. Модель часто починала відповідь блоком цитат («[1] [3] ...»), а на запити-словосполучення без питального слова (наприклад, «Loss function that penalizes recommending popular items in LightGCN-style graph recommenders») відповідала лише номером джерела «[1]». Спроби виправити це формулюванням промпта погіршили результат (таблиця 3.1), тому залишено вихідні правила, а відповіді без тексту відсіює контракт.

Таблиця 3.1 — Варіанти промпта (22 запити оцінювального набору, перша відповідь моделі без повторної спроби)

| Варіант промпта | Лише цитати | Починається з цитат | Відмови | Контракт виконано й еталонний чанк процитовано |
|---|---|---|---|---|
| Правила 1–5 у системному повідомленні (обраний) | 5 | 19 | 0 | 17 |
| Те саме + інструкція наприкінці повідомлення користувача | 6 | 18 | 6 | 10 |
| Те саме + мітки «Source [n]» | 6 | 16 | 8 | 8 |
| Правила «цитата в кінці речення, не починати відповідь з цитат» | 13 | 16 | 0 | 9 |

Варіанти порівнювалися разовим скриптом під час налаштування промпта; остаточні показники системи отримано скриптом ask.py (підрозділ 4.4).

## 3.6 Контракт виходу моделі (завдання 5)

Контракт реалізовано в src/generation/citations.py:

- розбір цитат: усі фрагменти у квадратних дужках, з яких виокремлюються номери джерел ([1], [2][4], [1, 3], діапазон [2-3], «[Source 2]») або ідентифікатори arXiv, якщо модель написала їх замість номера;
- перевірка: кожен номер має бути в межах 1…n, де n — кількість джерел у промпті, а кожен ідентифікатор arXiv — належати одній із знайдених статей; номер перетворюється на chunk_id відповідного чанка. Відповідь має містити хоча б одну цитату і не менше 5 слів поза дужками;
- відмова: відповідь вважається відмовою, якщо містить фразу «not contain enough information» і має не більше 20 слів. Довша відповідь з такою фразою — це обережна відповідь («корпус не дає змоги стверджувати X, але [1] показує Y»), і вона перевіряється як звичайна. Перша версія вважала відмовою будь-яку відповідь із цією фразою і на оцінювальному наборі помилково відкинула змістовну відповідь на запит q04.

Поведінка в разі порушення: модель отримує одну повторну спробу (generation.max_retries = 1). До діалогу додаються її відповідь і повідомлення з переліком порушень та проханням написати відповідь текстом: що пропонують або виявили релевантні джерела, 3–8 речень, номери [1]–[n] після кожного твердження. Перша версія повідомлення пропонувала «переписати відповідь або відмовитися», і на п'яти відповідях-цитатах модель чотири рази обрала відмову, хоча відповідь була в контексті; з поточним повідомленням усі п'ять стали змістовними й процитували еталонний чанк. Якщо й друга відповідь порушує контракт, Answer отримує статус «uncertain», у cited_chunk_ids залишаються лише валідні ідентифікатори, а причини записуються в notes. Отже, cited_chunk_ids за будь-якого статусу містить лише чанки, знайдені для поточного запиту.

## 3.7 CLI-скрипт (завдання 6)

Скрипт src/ask.py приймає запит аргументом командного рядка:

```
python src/ask.py "How are large language models used as rerankers?" [-k 5] [--json answer.json]
python src/ask.py --batch tests/eval-set.jsonl [--json answers.json]
```

У консоль виводяться статус (answered, refused, uncertain), кількість викликів моделі, час пошуку й генерації, текст відповіді та список джерел з номером, chunk_id, назвою статті й посиланням на arXiv; процитовані джерела позначено зірочкою. З ключем --json та сама відповідь зберігається у файл JSON з полями query, status, answer, cited_chunk_ids, sources, model_calls, notes, best_dense_similarity, seconds і статистикою токенів кожного виклику моделі. Пакетний режим --batch виконує запити з файлу JSONL і виводить по рядку на запит та підсумок: кількість відповідей кожного статусу, кількість повторних спроб, частку запитів, для яких еталонний чанк потрапив у промпт і був процитований.

## 3.8 Тестування

У tests/test_rag.py додано 16 юніт-тестів: токенізація й ранжування BM25 на штучному корпусі; формула й порядок RRF; розбір усіх форм цитат; перевірка валідних, неіснуючих, відсутніх цитат і відповідей лише з цитат; розпізнавання відмови, зокрема відрізнення її від обережної відповіді; конвеєр RAG з підставними ретривером і моделлю — нумерація джерел у промпті, успішна відповідь, виправлення після повторної спроби, статус uncertain після двох невдалих спроб, відмова моделі та відмова за порогом без виклику моделі. Тести не потребують Ollama й індексу. Усі 33 тести проєкту пройдено.

# 4 РЕЗУЛЬТАТИ

## 4.1 Порівняння ретриверів

Результати трьох алгоритмів на оцінювальному наборі лабораторної роботи 3 (python src/compare_retrievers.py, повний вивід — у додатку Б) наведено в таблиці 4.1.

Таблиця 4.1 — Якість пошуку на оцінювальному наборі (22 запити, ранг еталонного чанка)

| Ретривер | R@1 | R@3 | R@5 | R@10 | R@20 | MRR |
|---|---|---|---|---|---|---|
| Щільний (bge-small-en-v1.5) | 0,68 | 0,86 | 0,91 | 0,95 | 1,00 | 0,792 |
| BM25 (k1 = 1,5, b = 0,75) | 0,91 | 0,95 | 1,00 | 1,00 | 1,00 | 0,943 |
| Гібридний (RRF, k = 60, по 20 кандидатів) | 0,86 | 1,00 | 1,00 | 1,00 | 1,00 | 0,924 |

На цьому наборі BM25 виявився сильнішим за щільний пошук. Причина — у природі запитів: кожен описує одну конкретну статтю і містить її характерні терміни (BRIGHT, R2MED, XTR, PLAID, LightGCN, NLI), на яких BM25 найсильніший. Гібридний пошук розмістив усі еталонні чанки в перших трьох позиціях: він виправив найгірші випадки щільного пошуку (q12 — з 19-го місця на 3-тє, q08 — з 8-го на 2-ге, q02 — з 4-го на 1-ше), але на двох запитах опустив чанк, який BM25 ставив першим, на 2–3 місце (q12, q16). Для RAG важливий саме R@5, бо в промпт ідуть 5 чанків, і за ним гібридний пошук не поступається BM25.

Параметри злиття майже не впливають на результат: за 10–50 кандидатів від кожного ретривера і k ∈ {10, 60, 100} R@5 = 1,00, MRR = 0,924–0,932; лише 5 кандидатів знижують R@5 до 0,95. Залишено типові k = 60 і 20 кандидатів.

На п'яти прикладах (додаток Б) списки top-5 щільного пошуку і BM25 мають лише 0–2 спільні чанки, тобто алгоритми справді доповнюють один одного:

- «ColBERT PLAID late interaction» — запит з точних термінів: BM25 повертає чотири статті про ColBERT і одну про пізню взаємодію (late interaction), щільний пошук — дві статті про ColBERT, одну про пізню взаємодію і дві нерелевантні про RAG з часовими даними; гібридний top-5 нерелевантних статей не містить;
- «How are large language models used as rerankers?» — запитання природною мовою: обидва алгоритми знаходять роботи про LLM-реранкери, але різні; дві статті, що є в обох top-5, після злиття займають перші два місця;
- «Which papers combine BM25 with dense retrieval, and how do they fuse the results?» — найслабший приклад: обидва алгоритми повертають статті, де BM25 і щільний пошук порівнюються, а не поєднуються. Справді релевантна стаття «Hybrid Retrieval for Hallucination Mitigation…» (2504.05324) з RRF-злиттям є лише на 5-му місці BM25 і після злиття з top-5 випадає;
- «How do I bake sourdough bread at home?» — сторонній запит: BM25 повертає чанки з додатними оцінками (зокрема статтю про репозиторії GitHub через слово «home»), що й обґрунтовує поріг відмови за щільним пошуком.

## 4.2 Поріг відмови

Подібність найкращого щільного результату для 22 запитів оцінювального набору становить 0,688–0,893 (медіана 0,850), для восьми сторонніх запитів — 0,507–0,644 (таблиця 4.2).

Таблиця 4.2 — Косинусна подібність найкращого щільного результату для сторонніх запитів

| Запит | Подібність |
|---|---|
| What are the symptoms of the flu? | 0,644 |
| Best exercises for lower back pain | 0,617 |
| Explain the rules of chess castling | 0,594 |
| Who won the football World Cup in 2022? | 0,592 |
| Recipe for pistachio ice cream | 0,563 |
| What is the capital of Australia? | 0,558 |
| How to change a flat tire on a bicycle? | 0,536 |
| How do I bake sourdough bread at home? | 0,507 |

Поріг 0,65 розділив би ці дві групи, але короткий тематичний запит з ключових слів «ColBERT PLAID late interaction» має подібність лише 0,660, тож запас був би надто малим. Обрано поріг 0,6: він відсікає шість із восьми сторонніх запитів без виклику моделі, а запити з подібністю 0,6–0,65 (медичні) доходять до моделі, яка має відмовити сама за правилом 5 промпта. Це підтверджено на запиті про грип (підрозділ 4.3).

## 4.3 Відповіді системи

Систему запущено на семи запитах: чотири тематичні запитання (три зі сценарію використання й одне про конкретні числа), запитання в межах тематики, на яке корпус 2025 року відповіді не містить, і два сторонні запити. Повний вивід ask.py наведено в додатку В, JSON-файли відповідей — у reports/lab-4/answers/. Відповідність тверджень текстам джерел перевірено вручну за анотаціями (таблиця 4.3).

Таблиця 4.3 — Відповіді системи на демонстраційні запити

| № | Запит | Статус, виклики моделі | Цитати | Оцінка відповіді |
|---|---|---|---|---|
| 1 | What approaches are proposed for evaluating RAG systems without human annotations? | answered, 1 | [1][3][5] | Два з трьох тверджень підтверджено джерелами (LLM-анотування корисності документів [5], LLM-оцінювання в RankArena [3]). Третє приписує [5] функцію втрат для навчання як метод оцінювання — хибно. Найрелевантніший огляд [1] процитовано, але не описано; відповідь з одного речення |
| 2 | Which papers combine BM25 with dense retrieval, and how do they fuse the results? | answered, 1 | [1][3][5] | Цитати валідні, але всі три твердження про поєднання хибні: [1] і [3] порівнюють BM25 зі щільним пошуком, а не поєднують їх, у [5] BM25 не згадано. Релевантну статтю пошук не знайшов (підрозділ 4.1) |
| 3 | How are large language models used as rerankers? | answered, 1 | [2][3][4][5] | Коректні перше (без цитати) і друге [4] речення. За [2] ролі перекручено: у статті LLM є реранкерами, а першим етапом — багатомовні бі-енкодери. За [3] сказано, що стискаються LLM, хоча стискаються документи. За [5] схильність до нових документів подано як корисну, хоча стаття описує її як упередження |
| 4 | What score does the BM25-aware LLM reranker reach on BRIGHT and R2MED with DeepSeek-R1? | answered, 1 | [1][2] | Точна відповідь: InsertRank, 37,5 на BRIGHT і 51,1 на R2MED — як у джерелі |
| 5 | What is the original BM25 formula proposed by Robertson in 1994? | refused, 1 | — | Коректна відмова моделі: корпус містить лише статті 2025 року |
| 6 | What are the symptoms of the flu? | refused, 1 | — | Подібність 0,644 вища за поріг; відмовила модель |
| 7 | How do I bake sourdough bread at home? | refused, 0 | — | Відмова за порогом (0,507 < 0,6), модель не викликалася |

Усі сім відповідей виконали контракт з першої спроби, а всі три відмови коректні. Водночас таблиця показує головне обмеження контракту: він перевіряє, що цитата вказує на знайдений чанк, але не те, що чанк підтверджує твердження. Відповідь 2 повністю відповідає контракту і при цьому хибна.

Час відповіді при завантаженій моделі: пошук — 0,1 с, генерація — 7,9–13,9 с; запуск процесу ask.py (імпорт бібліотек, завантаження моделі ембедингів, побудова індексу BM25) додає близько 7 с. Більшу частину часу генерації займає обробка промпта: окремий замір показав 991 токен промпта за 4,4 с (близько 225 токенів/с) і близько 60 токенів/с для відповіді. Якщо той самий промпт надіслати повторно, Ollama бере його обробку з кешу (0,02 с замість 4,4 с), і відповідь займає 2–5 с. Перший виклик після старту Ollama тривав 117 с через завантаження моделі з диска на відеокарту. Отже, ціль «≤ 30 с» зі сценарію виконується, коли модель уже завантажена.

За temperature = 0 і фіксованого seed повторний запуск з кешованим промптом дає той самий текст (перевірено трьома запусками), але після повторної обробки промпта формулювання може змінитися. Відповідь 3 у попередньому прогоні мала ті самі джерела, але інший текст, у якому коректними були три твердження з чотирьох. Отже, якість окремої відповіді нестабільна навіть за нульової температури.

## 4.4 Прогін на оцінювальному наборі

Щоб перевірити контракт на більшій кількості запитів, систему запущено на всіх 22 запитах оцінювального набору (python src/ask.py --batch tests/eval-set.jsonl, вивід — у додатку Г):

- усі 22 запити отримали статус answered, відмов і статусів uncertain немає;
- еталонний чанк потрапив у промпт для 22 з 22 запитів і процитований у 22 з 22 відповідях;
- 6 відповідей потребували повторної спроби: усі шість — відповіді лише з номерів джерел на запити-словосполучення, і після повторної спроби всі стали змістовними;
- генерація триває 0,7–4,3 с (медіана 2,0 с); ці значення занижені, бо ті самі промпти вже виконувалися під час налаштування і їх обробку взято з кешу Ollama;
- 19 з 22 відповідей починаються з блоку цитат на зразок «[1] [3] ...» перед текстом. Контракт таких відповідей не забороняє, але вони гірше читаються.

Ці показники стосуються запитів, відповідь на які є в корпусі й потрапила в контекст. Систематичне оцінювання на розширеному наборі з негативними й складними запитами, поведінкові й метаморфні тести заплановано в лабораторній роботі 5.

# 5 ВИСНОВКИ

У ході роботи реалізовано повний цикл пошуку й генерації RAG-системи Research Assistant. Щільний пошук з лабораторної роботи 3 доповнено розрідженим пошуком BM25 (rank_bm25, індекс у пам'яті з 5 748 чанків, 6 мс на запит) і гібридним пошуком через Reciprocal Rank Fusion з k = 60. На оцінювальному наборі гібридний пошук досяг R@3 = R@5 = 1,00 (щільний — 0,86 і 0,91, BM25 — 0,95 і 1,00).

Етап генерації використовує локальну модель qwen2.5:3b через Ollama. Промпт містить п'ять пронумерованих джерел з назвами статей і правила цитування та відмови. Поріг косинусної подібності 0,6 відсікає сторонні запити без виклику моделі. Контракт виокремлює цитати, перевіряє їх належність до знайдених чанків і наявність тексту, а в разі порушення дає одну повторну спробу і далі позначає відповідь як невпевнену. Усі компоненти поєднано в CLI-скрипт ask.py з виводом у консоль і JSON, а також пакетним режимом.

Сильні сторони системи:

- гібридний пошук поєднує переваги обох алгоритмів: BM25 знаходить статті за точними термінами, щільний пошук — за змістом перефразованого запитання;
- система коректно відмовляє на сторонніх запитах і на запитах, відповіді на які в корпусі немає, а поріг відмови економить виклик моделі;
- кожна відповідь має перевірені посилання на arXiv; повторна спроба виправила всі шість відповідей лише з цитат на оцінювальному наборі;
- відповідь на новий запит генерується за 8–14 с на відеокарті з 4 ГБ пам'яті, що вкладається в ціль 30 с.

Слабкі сторони:

- валідна цитата не означає правдиве твердження: на запитання про поєднання BM25 зі щільним пошуком модель приписала джерелам зв'язок, якого в них немає. Контракт перевіряє ідентифікатори, а не зміст;
- модель на 3 млрд параметрів погано виконує інструкції щодо форми: відповіді починаються з блоку цитат, бувають коротшими за 3 речення, а на запити-словосполучення модель відповідає номером джерела;
- на запитання про зв'язок між методами («які роботи поєднують A і B») обидва ретривери повертають роботи, що згадують обидва методи, а не ті, що їх поєднують;
- поріг відмови має малий запас: сторонні медичні запити (0,62–0,64) близькі до коротких тематичних запитів з ключових слів (0,66);
- формулювання відповіді нестабільне: та сама відповідь після повторної обробки промпта може стати гіршою за змістом за тих самих джерел.

Для лабораторної роботи 5 з цього випливають напрями перевірки: частка тверджень, підтверджених джерелами, а не лише валідних цитат; поведінка на складних запитах, що потребують кількох чанків; відмови на ширшому наборі негативних запитів.

# 6 ПОСИЛАННЯ НА РЕПОЗИТОРІЙ

Репозиторій з програмним кодом: https://github.com/NureTokarDenys/rag-project-tokar, теґ lab-4.

# 7 ДЕКЛАРАЦІЯ ЩОДО ВИКОРИСТАННЯ ІНСТРУМЕНТІВ ШТУЧНОГО ІНТЕЛЕКТУ

**Застосовані сервіси та моделі.** Під час виконання роботи використовувався асистент Claude з моделлю Claude Sonnet 5.5. Модель qwen2.5:3b є безпосереднім компонентом системи, що розробляється, а не засобом підготовки звіту.

**Роль ШІ.** Асистент:

- допомагав формувати та структурувати програмний код модулів (bm25.py, hybrid.py, prompt.py, llm.py, citations.py, rag.py), допоміжних скриптів (ask.py, compare_retrievers.py) і наборів юніт-тестів;
- сприяв проведенню та інтерпретації порівнянь ретриверів, демонстраційних запитів і прогону на оцінювальному наборі, а також допомагав тестувати різні варіанти промпта й повідомлення повторної спроби;
- допомагав звіряти твердження демонстраційних відповідей із текстами вихідних анотацій;
- сприяв актуалізації README.md та первинній підготовці чорнового варіанта тексту звіту.

**Розділи та обсяг використання.** ШІ використовувався як консультант і засіб прискорення написання коду на етапах реалізації нових модулів, проведення експериментів та оформлення звіту. Ключовий технологічний стек (rank_bm25, Ollama, qwen2.5:3b, RRF з $k = 60$) успадковано з рішень лабораторної роботи 1, прийнятих автором самостійно.

**Перевірка результатів.** Увесь програмний код запускався та перевірявся безпосередньо на комп’ютері автора; усі числові показники у звіті взято виключно з фактичного виводу скриптів compare_retrievers.py та ask.py (додатки Б–Г). Усі юніт-тести пройдено (33 із 33). За результатами авторського тестування на оцінювальному наборі було виявлено та виправлено недоліки першої версії контракту: вона пропускала відповіді, що складалися виключно з цитат, і помилково класифікувала обережні відповіді як відмови.

**Спостереження.** Формальні перевірки виводу мовної моделі легко автоматизувати, проте змістовий контроль вимагає участі людини: відповідь із повністю валідними цитатами виявилася фактично хибною, що стало помітно лише під час зіставлення з першоджерелами. Крім того, правки промпта, які виглядали очевидними покращеннями, на практиці погіршили поведінку малої моделі, тому кожну зміну доводилося валідувати на повному наборі запитів.

# ПЕРЕЛІК ДЖЕРЕЛ ПОСИЛАННЯ

1. Robertson S., Zaragoza H. The Probabilistic Relevance Framework: BM25 and Beyond // Foundations and Trends in Information Retrieval. 2009. Vol. 3, No. 4. P. 333–389.
2. rank_bm25: A Collection of BM25 Algorithms in Python. URL: https://github.com/dorianbrown/rank_bm25 (дата звернення: 19.12.2026).
3. Cormack G. V., Clarke C. L. A., Buettcher S. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods // Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval. New York : ACM, 2009. P. 758–759.
4. Lewis P., Perez E., Piktus A. et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks // Advances in Neural Information Processing Systems 33 (NeurIPS 2020). 2020. P. 9459–9474.
5. Ollama. URL: https://ollama.com/ (дата звернення: 19.12.2026).
6. Ollama Python Library. URL: https://github.com/ollama/ollama-python (дата звернення: 19.12.2026).
7. qwen2.5 — Ollama Library. URL: https://ollama.com/library/qwen2.5 (дата звернення: 19.12.2026).

# ДОДАТОК А. Програмний код

Лістинг А.1 — Модуль src/retrieval/bm25.py

```
import re

import numpy as np
from rank_bm25 import BM25Okapi

from common import config, jsonl
from common.contracts import Chunk, RetrievedChunk

STOP = set("""a about after all also an and any are as at be been being between but by can could did do does
for from had has have how however i if in into is it its may more most no not of on or our over such than that
the their them then there these they this those through to under up was we were what when where which while
who why will with without would you""".split())


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    # crude plural folding: "rerankers" should match "reranker"
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOP]


def load_chunks(cfg):
    return [Chunk(**c) for c in jsonl.read(config.project_path(cfg["corpus"]["chunks_path"]))]


class BM25Retriever:
    def __init__(self, cfg, chunks=None):
        r = cfg["retrieval"]
        self.chunks = chunks or load_chunks(cfg)
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks], k1=r["bm25_k1"], b=r["bm25_b"])

    def search(self, query, k):
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores, kind="stable")[:k]
        return [RetrievedChunk(self.chunks[i], float(scores[i]), r, "bm25")
                for r, i in enumerate(top, 1) if scores[i] > 0]
```

Лістинг А.2 — Модуль src/retrieval/hybrid.py

```
from common.contracts import RetrievedChunk
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever


def rrf(lists, k=60):
    """Reciprocal Rank Fusion (Cormack et al., 2009): score(d) = sum over lists of 1 / (k + rank)."""
    scores, chunks = {}, {}
    for hits in lists:
        for h in hits:
            cid = h.chunk.chunk_id
            scores[cid] = scores.get(cid, 0) + 1 / (k + h.rank)
            chunks[cid] = h.chunk
    order = sorted(scores, key=scores.get, reverse=True)
    return [RetrievedChunk(chunks[c], scores[c], r, "hybrid") for r, c in enumerate(order, 1)]


class HybridRetriever:
    def __init__(self, cfg, dense=None, bm25=None):
        r = cfg["retrieval"]
        self.dense = dense or DenseRetriever(cfg)
        self.bm25 = bm25 or BM25Retriever(cfg)
        self.candidates = r["candidates"]
        self.k = r["rrf_k"]

    def parts(self, query):
        return self.dense.search(query, self.candidates), self.bm25.search(query, self.candidates)

    def search(self, query, k):
        return rrf(self.parts(query), self.k)[:k]
```

Лістинг А.3 — Модуль src/generation/prompt.py

```
REFUSAL = "The corpus does not contain enough information to answer."

SYSTEM = f"""You are Research Assistant. You answer questions about information retrieval research \
using only the numbered sources given by the user: abstracts of arXiv papers from 2025.

Rules:
1. Use only facts stated in the sources. Do not add outside knowledge, paper names or numbers that are not in the sources.
2. After every claim put the numbers of the sources that support it in square brackets, for example [1] or [2][4].
3. Cite only the numbers of the given sources.
4. Answer in 3-8 sentences, in English, without an introduction.
5. If the sources do not answer the question, reply exactly: "{REFUSAL}" and nothing else."""


def source(n, hit, title):
    c = hit.chunk
    return f'[{n}] "{title}" (arXiv:{c.doc_id})\n{c.text}'


def messages(query, hits, titles):
    blocks = "\n\n".join(source(n, h, titles.get(h.chunk.doc_id, "")) for n, h in enumerate(hits, 1))
    user = f"Sources:\n\n{blocks}\n\nQuestion: {query}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def retry(problems, n):
    # asking to "rewrite or refuse" made the model refuse even when the answer was in the sources,
    # so the second attempt asks for a description of what the sources say
    return {"role": "user", "content": (
        f"Your answer breaks the rules: {'; '.join(problems)}. Write the answer as text: say what the relevant "
        f"sources propose or find, in 3-8 sentences, and put their numbers [1]-[{n}] in square brackets after each claim.")}
```

Лістинг А.4 — Модуль src/generation/llm.py

```
import ollama


class OllamaLLM:
    def __init__(self, cfg):
        g = cfg["generation"]
        self.client = ollama.Client(host=g["host"])
        self.model = g["model"]
        self.options = {k: g[k] for k in ("temperature", "num_predict", "num_ctx", "seed")}
        self.calls = []

    def chat(self, messages):
        r = self.client.chat(model=self.model, messages=messages, options=self.options)
        self.calls.append({"prompt_tokens": r.prompt_eval_count, "answer_tokens": r.eval_count,
                           "seconds": round(r.total_duration / 1e9, 1)})
        return r.message.content.strip()
```

Лістинг А.5 — Модуль src/generation/citations.py

```
"""Contract between the model and the code: what counts as a citation and when it is valid."""
import re

BRACKET = re.compile(r"\[([^\[\]]{1,40})\]")
ARXIV = re.compile(r"\d{4}\.\d{4,5}")
RANGE = re.compile(r"(\d+)\s*[-–]\s*(\d+)")
MIN_WORDS = 5  # the model sometimes answers with "[1]" alone


def expand(m):
    a, b = int(m[1]), int(m[2])
    return ",".join(map(str, range(a, b + 1))) if 0 < b - a < 10 else m[0]


def refs(text):
    """Citations in order of appearance: source numbers (int) or arXiv ids (str) the model wrote instead."""
    res = []
    for m in BRACKET.finditer(text):
        body = m[1]
        ids = ARXIV.findall(body)
        if ids:
            res += ids
        else:
            res += [int(x) for x in re.findall(r"\d+", RANGE.sub(expand, body))]
    return res


def is_refusal(text):
    # a hedged answer ("...not enough information to say X, but [1] shows Y") is an answer, not a refusal
    words = BRACKET.sub(" ", text).lower().split()
    return "not contain enough information" in " ".join(words) and len(words) <= 20


def check(text, hits):
    """-> (cited chunk ids without repeats, problems). Empty problems = the answer keeps the contract."""
    by_doc = {}
    for h in hits:
        by_doc.setdefault(h.chunk.doc_id, h.chunk.chunk_id)
    cited, problems = [], []
    for r in refs(text):
        if isinstance(r, int) and 1 <= r <= len(hits):
            cid = hits[r - 1].chunk.chunk_id
        elif isinstance(r, str) and r in by_doc:
            cid = by_doc[r]
        else:
            p = f"[{r}] is not one of the sources 1-{len(hits)}"
            if p not in problems:
                problems.append(p)
            continue
        if cid not in cited:
            cited.append(cid)
    if not cited and not problems:
        problems.append("no citations in square brackets")
    if len(BRACKET.sub(" ", text).split()) < MIN_WORDS:
        problems.append("no text besides the citations")
    return cited, problems
```

Лістинг А.6 — Модуль src/generation/rag.py

```
from common import config, jsonl
from common.contracts import Answer
from generation import prompt
from generation.citations import check, is_refusal
from generation.llm import OllamaLLM
from retrieval.hybrid import HybridRetriever, rrf


def load_titles(cfg):
    return {d["doc_id"]: d["title"] for d in jsonl.read(config.project_path(cfg["corpus"]["documents_path"]))}


class RAG:
    def __init__(self, cfg, retriever=None, llm=None, titles=None):
        self.retriever = retriever or HybridRetriever(cfg)
        self.llm = llm or OllamaLLM(cfg)
        self.titles = load_titles(cfg) if titles is None else titles
        self.k = cfg["generation"]["context_chunks"]
        self.min_sim = cfg["retrieval"]["min_similarity"]
        self.retries = cfg["generation"]["max_retries"]

    def retrieve(self, query, k=None):
        """-> (top-k hybrid chunks, cosine similarity of the best dense match)."""
        dense, sparse = self.retriever.parts(query)
        best = dense[0].score if dense else 0.0
        return rrf([dense, sparse], self.retriever.k)[:k or self.k], best

    def respond(self, query, hits, best):
        # BM25 finds something for almost any query, so off-topic queries are caught by the dense similarity
        if best < self.min_sim:
            return Answer(query, prompt.REFUSAL, [], "refused", hits, 0,
                          [f"best dense similarity {best:.3f} < {self.min_sim}"])
        msgs = prompt.messages(query, hits, self.titles)
        notes = []
        for attempt in range(1, self.retries + 2):
            text = self.llm.chat(msgs)
            if is_refusal(text):
                return Answer(query, text, [], "refused", hits, attempt, notes + ["the model found no answer in the sources"])
            cited, problems = check(text, hits)
            if not problems:
                return Answer(query, text, cited, "answered", hits, attempt, notes)
            notes.append(f"attempt {attempt}: " + "; ".join(problems))
            msgs = msgs + [{"role": "assistant", "content": text}, prompt.retry(problems, len(hits))]
        return Answer(query, text, cited, "uncertain", hits, attempt, notes)

    def answer(self, query, k=None):
        return self.respond(query, *self.retrieve(query, k))
```

Лістинг А.7 — Скрипт src/ask.py

```
"""Research Assistant (lab 4): answers a question from the corpus and cites the retrieved abstracts.

    python src/ask.py "How are large language models used as rerankers?" [-k 5] [--json answer.json]
    python src/ask.py --batch tests/eval-set.jsonl [--json answers.json]   one line per query + summary
"""
import argparse
import json
import sys
import textwrap
import time
from collections import Counter
from pathlib import Path

from common import config, jsonl
from generation.rag import RAG


def run(rag, query, k=None):
    t0 = time.time()
    hits, best = rag.retrieve(query, k)
    t1 = time.time()
    calls = len(rag.llm.calls)
    a = rag.respond(query, hits, best)
    t2 = time.time()
    sources = [{"n": h.rank, "chunk_id": h.chunk.chunk_id, "title": rag.titles.get(h.chunk.doc_id, ""),
                "url": f"https://arxiv.org/abs/{h.chunk.doc_id}", "rrf_score": round(h.score, 5),
                "cited": h.chunk.chunk_id in a.cited_chunk_ids} for h in a.retrieved]
    return {"query": a.query, "status": a.status, "answer": a.text, "cited_chunk_ids": a.cited_chunk_ids,
            "sources": sources, "model_calls": a.attempts, "notes": a.notes,
            "best_dense_similarity": round(best, 3),
            "seconds": {"retrieval": round(t1 - t0, 2), "generation": round(t2 - t1, 2)},
            "model_calls_stats": rag.llm.calls[calls:]}


def show(d):
    s = d["seconds"]
    print(f"query: {d['query']}")
    print(f"status: {d['status']}, model calls: {d['model_calls']}, "
          f"retrieval {s['retrieval']:.1f} s, generation {s['generation']:.1f} s\n")
    for p in d["answer"].split("\n"):
        print(textwrap.fill(p, 100) if p.strip() else "")
    print("\nsources (* = cited):")
    for x in d["sources"]:
        mark = "*" if x["cited"] else " "
        print(f" {mark}[{x['n']}] {x['chunk_id']:<14} {x['url']}\n      {x['title'][:85]}")
    for n in d["notes"]:
        print(f"note: {n}")


def batch(rag, path, k):
    res = []
    for r in jsonl.read(path):
        d = run(rag, r["query"], k)
        if "chunk_id" in r:
            d["relevant_chunk_id"] = r["chunk_id"]
            d["relevant_cited"] = r["chunk_id"] in d["cited_chunk_ids"]
        cited = " ".join(f"[{x['n']}]" for x in d["sources"] if x["cited"])
        mark = {True: "relevant cited", False: "relevant not cited"}.get(d.get("relevant_cited"), "")
        print(f"{r.get('id', ''):<4} {d['status']:<9} calls {d['model_calls']}  {d['seconds']['generation']:5.1f} s  "
              f"{cited:<20} {mark}")
        res.append(d)

    print(f"\nqueries: {len(res)}, " + ", ".join(f"{s}: {n}" for s, n in Counter(d["status"] for d in res).items()))
    print(f"answers that needed a second model call: {sum(d['model_calls'] > 1 for d in res)}")
    marked = [d for d in res if "relevant_cited" in d]
    if marked:
        print(f"relevant chunk in the prompt: {sum(d['relevant_chunk_id'] in [x['chunk_id'] for x in d['sources']] for d in marked)}"
              f"/{len(marked)}, cited: {sum(d['relevant_cited'] for d in marked)}/{len(marked)}")
    gen = sorted(d["seconds"]["generation"] for d in res if d["model_calls"])
    if gen:
        print(f"generation time: median {gen[len(gen) // 2]:.1f} s, max {gen[-1]:.1f} s")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("query", nargs="?")
    ap.add_argument("-k", type=int, help="chunks in the prompt (default: generation.context_chunks)")
    ap.add_argument("--batch", type=Path, help="JSONL file with a 'query' field (and optionally 'id', 'chunk_id')")
    ap.add_argument("--json", type=Path, help="also save the answer(s) to this file")
    args = ap.parse_args()
    if not args.query and not args.batch:
        ap.error("give a query or --batch")

    rag = RAG(config.load())
    if args.batch:
        out = batch(rag, args.batch, args.k)
    else:
        out = run(rag, args.query, args.k)
        show(out)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
```

Лістинг А.8 — Скрипт src/compare_retrievers.py

```
"""Retriever comparison (lab 4): dense, BM25 and hybrid (RRF) search on the evaluation set and on example queries.

    python src/compare_retrievers.py
"""
import sys

from common import config, jsonl
from evaluation.recall import mrr, rank_of, recall_at_k
from generation.rag import load_titles
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.hybrid import rrf

DEPTH = 50
KS = [1, 3, 5, 10, 20]

EXAMPLES = [
    "Which papers combine BM25 with dense retrieval, and how do they fuse the results?",
    "How are large language models used as rerankers?",
    "ColBERT PLAID late interaction",
    "What datasets are used to evaluate conversational recommender systems?",
    "How do I bake sourdough bread at home?",
]

OFF_TOPIC = [
    "How do I bake sourdough bread at home?",
    "Who won the football World Cup in 2022?",
    "What is the capital of Australia?",
    "Best exercises for lower back pain",
    "How to change a flat tire on a bicycle?",
    "Recipe for pistachio ice cream",
    "What are the symptoms of the flu?",
    "Explain the rules of chess castling",
]


def ranks(evals, ranked):
    return [rank_of(e["chunk_id"], [h.chunk.chunk_id for h in r]) for e, r in zip(evals, ranked)]


def line(name, r):
    return f"{name:<34} " + "  ".join(f"{recall_at_k(r, k):.2f}" for k in KS) + f"  {mrr(r):.3f}"


def header():
    return f"{'':<34} " + "  ".join(f"R@{k:<2}" for k in KS) + "  MRR"


def main():
    cfg = config.load()
    r = cfg["retrieval"]
    evals = jsonl.read(config.project_path(cfg["evaluation"]["eval_set"]))
    queries = [e["query"] for e in evals]
    dense, bm25 = DenseRetriever(cfg), BM25Retriever(cfg)
    titles = load_titles(cfg)

    d = dense.search_many(queries, DEPTH)
    b = [bm25.search(q, DEPTH) for q in queries]
    n = r["candidates"]
    h = [rrf([x[:n], y[:n]], r["rrf_k"]) for x, y in zip(d, b)]

    print(f"== evaluation set: {len(evals)} queries, rank of the relevant chunk in the top-{DEPTH}")
    print(f"hybrid = RRF(k={r['rrf_k']}) of the top-{n} dense and top-{n} BM25 chunks\n")
    print(header())
    rd, rb, rh = ranks(evals, d), ranks(evals, b), ranks(evals, h)
    print(line("dense (bge-small-en-v1.5)", rd))
    print(line(f"BM25 (k1={r['bm25_k1']}, b={r['bm25_b']})", rb))
    print(line("hybrid (RRF)", rh))
    print(f"\n{'id':<4} {'dense':>5} {'bm25':>5} {'hybrid':>6}  query")
    for e, x, y, z in zip(evals, rd, rb, rh):
        print(f"{e['id']:<4} {x or '-':>5} {y or '-':>5} {z or '-':>6}  {e['query'][:66]}")

    print("\n== fusion parameters: candidates from each retriever x RRF constant k")
    print(header())
    for cand in (5, 10, 20, 50):
        for k in (10, 60, 100):
            fused = [rrf([x[:cand], y[:cand]], k) for x, y in zip(d, b)]
            print(line(f"candidates {cand:<3} k {k}", ranks(evals, fused)))

    print("\n== refusal threshold: cosine similarity of the best dense match")
    inside = sorted(x[0].score for x in d)
    outside = dense.search_many(OFF_TOPIC, 1)
    print(f"evaluation queries:  min {inside[0]:.3f}, median {inside[len(inside) // 2]:.3f}, max {inside[-1]:.3f}")
    for q, o in sorted(zip(OFF_TOPIC, outside), key=lambda t: -t[1][0].score):
        print(f"off-topic {o[0].score:.3f}  {q}")
    print(f"threshold in config: {r['min_similarity']}")

    for q in EXAMPLES:
        x, y = dense.search(q, n), bm25.search(q, n)
        lists = {"dense": x[:5], "bm25": y[:5], "hybrid": rrf([x, y], r["rrf_k"])[:5]}
        common = {c.chunk.chunk_id for c in lists["dense"]} & {c.chunk.chunk_id for c in lists["bm25"]}
        print(f"\n== {q}")
        print(f"   dense and BM25 top-5 share {len(common)} chunks")
        for name, hits in lists.items():
            print(f"   {name}:")
            for c in hits:
                print(f"     {c.rank}. {c.score:7.3f}  {c.chunk.chunk_id:<14} {titles[c.chunk.doc_id][:56]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
```

# ДОДАТОК Б. Вивід порівняння ретриверів

Вивід python src/compare_retrievers.py.

```
== evaluation set: 22 queries, rank of the relevant chunk in the top-50
hybrid = RRF(k=60) of the top-20 dense and top-20 BM25 chunks

                                   R@1   R@3   R@5   R@10  R@20  MRR
dense (bge-small-en-v1.5)          0.68  0.86  0.91  0.95  1.00  0.792
BM25 (k1=1.5, b=0.75)              0.91  0.95  1.00  1.00  1.00  0.943
hybrid (RRF)                       0.86  1.00  1.00  1.00  1.00  0.924

id   dense  bm25 hybrid  query
q01      2     1      1  Can an LLM such as GPT-4o replace human assessors when judging whe
q02      4     1      1  LLM reranker that is given the BM25 score of every candidate docum
q03      1     1      1  What score does the BM25-aware LLM reranker reach on BRIGHT and R2
q04      1     1      1  Do gains of hypothetical-document query expansion come from the LL
q05      1     2      1  When does query expansion with a language model hurt retrieval, fo
q06      1     1      1  How to make XTR-style multi-vector retrieval faster than the PLAID
q07      1     1      1  Splitting source code into chunks along syntax tree nodes for code
q08      8     4      2  A model that removes irrelevant sentences from retrieved passages 
q09      1     1      1  Why can grounded AI answers with citations to patients' health que
q10      1     1      1  Loss function that penalizes recommending popular items in LightGC
q11      1     1      1  Memory layer for AI agents built on a time-aware knowledge graph, 
q12     19     1      3  Do embedding models miss relevant information that appears at the 
q13      1     1      1  Does machine unlearning work for next-basket recommendation and ho
q14      1     1      1  Generating personalized playlists from a text prompt at a music st
q15      1     1      1  Does fusing several query performance prediction methods give bett
q16      2     1      2  How should click models be designed for interfaces with several ho
q17      1     1      1  Finding the files of a repository relevant to a bug report using c
q18      2     1      1  LLM agents simulate recommendation dialogs grounded in real user r
q19      1     1      1  How much does jointly encoding user history and dialog context imp
q20      1     1      1  Does combining BM25 and dense retrieval with reciprocal rank fusio
q21      2     1      1  Benchmark of approximate nearest neighbor indexes on modern embedd
q22      1     1      1  Improving citation quality of RAG answers by verifying claims with

== fusion parameters: candidates from each retriever x RRF constant k
                                   R@1   R@3   R@5   R@10  R@20  MRR
candidates 5   k 10                0.86  0.95  0.95  1.00  1.00  0.908
candidates 5   k 60                0.86  0.95  0.95  1.00  1.00  0.908
candidates 5   k 100               0.86  0.95  0.95  1.00  1.00  0.908
candidates 10  k 10                0.86  1.00  1.00  1.00  1.00  0.924
candidates 10  k 60                0.86  1.00  1.00  1.00  1.00  0.924
candidates 10  k 100               0.86  1.00  1.00  1.00  1.00  0.924
candidates 20  k 10                0.86  1.00  1.00  1.00  1.00  0.932
candidates 20  k 60                0.86  1.00  1.00  1.00  1.00  0.924
candidates 20  k 100               0.86  1.00  1.00  1.00  1.00  0.924
candidates 50  k 10                0.86  1.00  1.00  1.00  1.00  0.932
candidates 50  k 60                0.86  1.00  1.00  1.00  1.00  0.924
candidates 50  k 100               0.86  1.00  1.00  1.00  1.00  0.924

== refusal threshold: cosine similarity of the best dense match
evaluation queries:  min 0.688, median 0.850, max 0.893
off-topic 0.644  What are the symptoms of the flu?
off-topic 0.617  Best exercises for lower back pain
off-topic 0.594  Explain the rules of chess castling
off-topic 0.592  Who won the football World Cup in 2022?
off-topic 0.563  Recipe for pistachio ice cream
off-topic 0.558  What is the capital of Australia?
off-topic 0.536  How to change a flat tire on a bicycle?
off-topic 0.507  How do I bake sourdough bread at home?
threshold in config: 0.6

== Which papers combine BM25 with dense retrieval, and how do they fuse the results?
   dense and BM25 top-5 share 1 chunks
   dense:
     1.   0.754  2502.06252#1   CliniQ: A Multi-faceted Benchmark for Electronic Health 
     2.   0.746  2510.09557#0   Doc2Query++: Topic-Coverage based Document Expansion and
     3.   0.745  2503.17507#0   Dense Passage Retrieval in Conversational Search
     4.   0.738  2507.10057#0   Chain of Retrieval: Multi-Aspect Iterative Search Expans
     5.   0.736  2511.21121#1   Beyond Patch Aggregation: 3-Pass Pyramid Indexing for Vi
   bm25:
     1.  14.349  2505.23250#0   Deep Retrieval at CheckThat! 2025: Identifying Scientifi
     2.  14.183  2503.17507#0   Dense Passage Retrieval in Conversational Search
     3.  13.195  2506.12895#1   Assessing the Performance Gap Between Lexical and Semant
     4.  13.154  2512.12760#0   Intelligent Scientific Literature Explorer using Machine
     5.  12.963  2504.05324#0   Hybrid Retrieval for Hallucination Mitigation in Large L
   hybrid:
     1.   0.032  2503.17507#0   Dense Passage Retrieval in Conversational Search
     2.   0.031  2505.23250#0   Deep Retrieval at CheckThat! 2025: Identifying Scientifi
     3.   0.031  2502.06252#1   CliniQ: A Multi-faceted Benchmark for Electronic Health 
     4.   0.030  2506.12895#1   Assessing the Performance Gap Between Lexical and Semant
     5.   0.027  2502.12974#0   Learning Refined Document Representations for Dense Retr

== How are large language models used as rerankers?
   dense and BM25 top-5 share 2 chunks
   dense:
     1.   0.823  2508.16757#0   How Good are LLM-based Rerankers? An Empirical Analysis 
     2.   0.822  2509.14749#0   Evaluating Large Language Models for Cross-Lingual Retri
     3.   0.819  2504.07439#0   LLM4Ranking: An Easy-to-use Framework of Utilizing Large
     4.   0.818  2512.03439#0   LLM as Explainable Re-Ranker for Recommendation System
     5.   0.813  2507.21117#0   A Comprehensive Review on Harnessing Large Language Mode
   bm25:
     1.  13.548  2503.06034#0   Rank-R1: Enhancing Reasoning in LLM-based Document Reran
     2.  12.914  2507.08336#0   Distillation versus Contrastive Learning: How to Train Y
     3.  12.577  2508.16757#0   How Good are LLM-based Rerankers? An Empirical Analysis 
     4.  12.353  2509.14749#0   Evaluating Large Language Models for Cross-Lingual Retri
     5.  12.146  2509.07163#0   Beyond Sequential Reranking: Reranker-Guided Search Impr
   hybrid:
     1.   0.032  2508.16757#0   How Good are LLM-based Rerankers? An Empirical Analysis 
     2.   0.032  2509.14749#0   Evaluating Large Language Models for Cross-Lingual Retri
     3.   0.030  2505.15394#0   Reranking with Compressed Document Representation
     4.   0.028  2505.14432#0   Rank-K: Test-Time Reasoning for Listwise Reranking
     5.   0.028  2509.11353#0   Do Large Language Models Favor Recent Content? A Study o

== ColBERT PLAID late interaction
   dense and BM25 top-5 share 2 chunks
   dense:
     1.   0.660  2504.20083#0   A model and package for German ColBERT
     2.   0.640  2511.00444#0   LIR: The First Workshop on Late Interaction and Multi Ve
     3.   0.599  2507.22917#0   Reading Between the Timelines: RAG for Answering Diachro
     4.   0.595  2504.14903#0   ColBERT-serve: Efficient Multi-Stage Memory-Mapped Scori
     5.   0.593  2510.13590#1   RAG Meets Temporal Graphs: Time-Sensitive Modeling and R
   bm25:
     1.  22.098  2511.16528#0   TurkColBERT: A Benchmark of Dense and Late-Interaction M
     2.  20.361  2504.20083#0   A model and package for German ColBERT
     3.  19.748  2503.19009#0   Video-ColBERT: Contextualized Late Interaction for Text-
     4.  19.035  2504.14903#0   ColBERT-serve: Efficient Multi-Stage Memory-Mapped Scori
     5.  18.106  2509.25085#0   jina-reranker-v3: Last but Not Late Interaction for List
   hybrid:
     1.   0.033  2504.20083#0   A model and package for German ColBERT
     2.   0.031  2504.14903#0   ColBERT-serve: Efficient Multi-Stage Memory-Mapped Scori
     3.   0.031  2503.19009#0   Video-ColBERT: Contextualized Late Interaction for Text-
     4.   0.030  2511.00444#0   LIR: The First Workshop on Late Interaction and Multi Ve
     5.   0.030  2509.25085#0   jina-reranker-v3: Last but Not Late Interaction for List

== What datasets are used to evaluate conversational recommender systems?
   dense and BM25 top-5 share 1 chunks
   dense:
     1.   0.822  2505.11933#0   Conversational Recommendation System using NLP and Senti
     2.   0.821  2512.04588#0   UserSimCRS v2: Simulation-Based Evaluation for Conversat
     3.   0.814  2507.00479#0   On Mitigating Data Sparsity in Conversational Recommende
     4.   0.813  2501.09493#0   Evaluating Conversational Recommender Systems via Large 
     5.   0.812  2501.07294#0   Dataset-Agnostic Recommender Systems
   bm25:
     1.  13.659  2506.20291#0   A Literature Review on Simulation in Conversational Reco
     2.  11.626  2503.00999#0   Federated Conversational Recommender System
     3.  11.088  2504.17427#0   Beyond Whole Dialogue Modeling: Contextual Disentangleme
     4.  10.769  2501.09493#0   Evaluating Conversational Recommender Systems via Large 
     5.  10.483  2504.13655#0   Multi-Type Context-Aware Conversational Recommender Syst
   hybrid:
     1.   0.031  2501.09493#0   Evaluating Conversational Recommender Systems via Large 
     2.   0.031  2512.04588#0   UserSimCRS v2: Simulation-Based Evaluation for Conversat
     3.   0.030  2506.20291#0   A Literature Review on Simulation in Conversational Reco
     4.   0.029  2505.11933#0   Conversational Recommendation System using NLP and Senti
     5.   0.029  2504.15476#0   An Empirical Study on Zero-Data Bootstrapping for Conver

== How do I bake sourdough bread at home?
   dense and BM25 top-5 share 0 chunks
   dense:
     1.   0.507  2504.18727#0   World Food Atlas Project
     2.   0.489  2507.21934#0   Culinary Crossroads: A RAG Framework for Enhancing Diver
     3.   0.483  2503.01362#0   Streaming Piano Transcription Based on Consistent Onset 
     4.   0.473  2507.21934#1   Culinary Crossroads: A RAG Framework for Enhancing Diver
     5.   0.470  2506.17374#1   From Drawings to Decisions: A Hybrid Vision-Language Fra
   bm25:
     1.  10.399  2505.15042#0   GitHub Repository Complexity Leads to Diminished Web Arc
     2.   8.927  2507.14758#1   GRACE: Generative Recommendation via Journey-Aware Spars
     3.   8.708  2505.15042#1   GitHub Repository Complexity Leads to Diminished Web Arc
     4.   8.682  2509.05460#0   Calibrated Recommendations with Contextual Bandits
     5.   8.253  2506.23060#1   Synergizing Implicit and Explicit User Interests: A Mult
   hybrid:
     1.   0.031  2504.18727#0   World Food Atlas Project
     2.   0.016  2505.15042#0   GitHub Repository Complexity Leads to Diminished Web Arc
     3.   0.016  2507.21934#0   Culinary Crossroads: A RAG Framework for Enhancing Diver
     4.   0.016  2507.14758#1   GRACE: Generative Recommendation via Journey-Aware Spars
     5.   0.016  2503.01362#0   Streaming Piano Transcription Based on Consistent Onset 
```

# ДОДАТОК В. Відповіді системи на демонстраційні запити

Вивід python src/ask.py для семи запитів підрозділу 4.3. Приклад JSON-виводу (запит 4):

```
{
  "query": "What score does the BM25-aware LLM reranker reach on BRIGHT and R2MED with DeepSeek-R1?",
  "status": "answered",
  "answer": "[1] [2] InsertRank: LLMs can reason over BM25 scores to Improve Listwise Reranking. With Deepseek-R1, InsertRank achieves a score of 37.5 on the BRIGHT benchmark and 51.1 on the R2MED benchmark, surpassing previous methods.",
  "cited_chunk_ids": [
    "2506.14086#1",
    "2506.14086#0"
  ],
  "sources": [
    {
      "n": 1,
      "chunk_id": "2506.14086#1",
      "title": "InsertRank: LLMs can reason over BM25 scores to Improve Listwise Reranking",
      "url": "https://arxiv.org/abs/2506.14086",
      "rrf_score": 0.03279,
      "cited": true
    },
    {
      "n": 2,
      "chunk_id": "2506.14086#0",
      "title": "InsertRank: LLMs can reason over BM25 scores to Improve Listwise Reranking",
      "url": "https://arxiv.org/abs/2506.14086",
      "rrf_score": 0.03226,
      "cited": true
    },
    {
      "n": 3,
      "chunk_id": "2509.02558#0",
      "title": "Lighting the Way for BRIGHT: Reproducible Baselines with Anserini, Pyserini, and RankLLM",
      "url": "https://arxiv.org/abs/2509.02558",
      "rrf_score": 0.03175,
      "cited": false
    },
    {
      "n": 4,
      "chunk_id": "2509.06544#1",
      "title": "Reason to Retrieve: Enhancing Query Understanding through Decomposition and Interpretation",
      "url": "https://arxiv.org/abs/2509.06544",
      "rrf_score": 0.03101,
      "cited": false
    },
    {
      "n": 5,
      "chunk_id": "2502.18418#0",
      "title": "Rank1: Test-Time Compute for Reranking in Information Retrieval",
      "url": "https://arxiv.org/abs/2502.18418",
      "rrf_score": 0.02838,
      "cited": false
    }
  ],
  "model_calls": 1,
  "notes": [],
  "best_dense_similarity": 0.779,
  "seconds": {
    "retrieval": 0.12,
    "generation": 9.52
  },
  "model_calls_stats": [
    {
      "prompt_tokens": 1328,
      "answer_tokens": 68,
      "seconds": 7.5
    }
  ]
}
```

```
$ python src/ask.py "What approaches are proposed for evaluating RAG systems without human annotations?" --json reports/lab-4/answers/01.json
query: What approaches are proposed for evaluating RAG systems without human annotations?
status: answered, model calls: 1, retrieval 0.1 s, generation 13.9 s

[1] [3] [5] The proposed approaches for evaluating RAG systems without human annotations include
leveraging large language models (LLMs) for annotation of document utility in [5], using LLMs to
generate relevance feedback for evaluation in [3], and employing LLMs to maximize the summed
marginal likelihood of multiple positive samples per query in [5].

sources (* = cited):
 *[1] 2504.20119#0   https://arxiv.org/abs/2504.20119
      Can LLMs Be Trusted for Evaluating RAG Systems? A Survey of Methods and Datasets
  [2] 2501.03995#0   https://arxiv.org/abs/2501.03995
      RAG-Check: Evaluating Multimodal Retrieval Augmented Generation Performance
 *[3] 2508.05512#0   https://arxiv.org/abs/2508.05512
      RankArena: A Unified Platform for Evaluating Retrieval, Reranking and RAG with Human 
  [4] 2504.01281#1   https://arxiv.org/abs/2504.01281
      Scaling Test-Time Inference with Policy-Optimized, Dynamic Retrieval-Augmented Genera
 *[5] 2504.05220#0   https://arxiv.org/abs/2504.05220
      Utility-Focused LLM Annotation for Retrieval and Retrieval-Augmented Generation

$ python src/ask.py "Which papers combine BM25 with dense retrieval, and how do they fuse the results?" --json reports/lab-4/answers/02.json
query: Which papers combine BM25 with dense retrieval, and how do they fuse the results?
status: answered, model calls: 1, retrieval 0.1 s, generation 10.3 s

[1] [3] [5] combine BM25 with dense retrieval. [1] uses BM25 for initial keyword matching and then
combines it with dense retrieval using a vector store and a fine-tuned model. [3] uses BM25 as a
baseline and combines it with dense retrievers for EHR retrieval. [5] combines BM25 with a novel
approach called Deliberate Thinking based Dense Retriever (Debater), which iteratively refines
document embeddings through a continuous chain-of-thought mechanism.

sources (* = cited):
 *[1] 2503.17507#0   https://arxiv.org/abs/2503.17507
      Dense Passage Retrieval in Conversational Search
  [2] 2505.23250#0   https://arxiv.org/abs/2505.23250
      Deep Retrieval at CheckThat! 2025: Identifying Scientific Papers from Implicit Social
 *[3] 2502.06252#1   https://arxiv.org/abs/2502.06252
      CliniQ: A Multi-faceted Benchmark for Electronic Health Record Retrieval with Semanti
  [4] 2506.12895#1   https://arxiv.org/abs/2506.12895
      Assessing the Performance Gap Between Lexical and Semantic Models for Information Ret
 *[5] 2502.12974#0   https://arxiv.org/abs/2502.12974
      Learning Refined Document Representations for Dense Retrieval via Deliberate Thinking

$ python src/ask.py "How are large language models used as rerankers?" --json reports/lab-4/answers/03.json
query: How are large language models used as rerankers?
status: answered, model calls: 1, retrieval 0.1 s, generation 12.2 s

Large language models (LLMs) are used as rerankers in information retrieval tasks by refining the
output of a first-stage retriever. They are particularly effective in listwise reranking, where they
can provide test-time scalability to serve hard queries [4]. Additionally, LLMs can be used in
cross-lingual retrieval (CLIR) by serving as the first-stage retriever, with multilingual bi-
encoders showing comparable performance to LLM-based rerankers [2]. They can also be compressed into
fixed-size embedding representations to reduce computational cost, making them more efficient for
long documents [3]. Furthermore, LLMs can be adapted to favor recent content, which can be
beneficial in certain contexts [5].

sources (* = cited):
  [1] 2508.16757#0   https://arxiv.org/abs/2508.16757
      How Good are LLM-based Rerankers? An Empirical Analysis of State-of-the-Art Reranking
 *[2] 2509.14749#0   https://arxiv.org/abs/2509.14749
      Evaluating Large Language Models for Cross-Lingual Retrieval
 *[3] 2505.15394#0   https://arxiv.org/abs/2505.15394
      Reranking with Compressed Document Representation
 *[4] 2505.14432#0   https://arxiv.org/abs/2505.14432
      Rank-K: Test-Time Reasoning for Listwise Reranking
 *[5] 2509.11353#0   https://arxiv.org/abs/2509.11353
      Do Large Language Models Favor Recent Content? A Study on Recency Bias in LLM-Based R

$ python src/ask.py "What score does the BM25-aware LLM reranker reach on BRIGHT and R2MED with DeepSeek-R1?" --json reports/lab-4/answers/04.json
query: What score does the BM25-aware LLM reranker reach on BRIGHT and R2MED with DeepSeek-R1?
status: answered, model calls: 1, retrieval 0.1 s, generation 9.5 s

[1] [2] InsertRank: LLMs can reason over BM25 scores to Improve Listwise Reranking. With
Deepseek-R1, InsertRank achieves a score of 37.5 on the BRIGHT benchmark and 51.1 on the R2MED
benchmark, surpassing previous methods.

sources (* = cited):
 *[1] 2506.14086#1   https://arxiv.org/abs/2506.14086
      InsertRank: LLMs can reason over BM25 scores to Improve Listwise Reranking
 *[2] 2506.14086#0   https://arxiv.org/abs/2506.14086
      InsertRank: LLMs can reason over BM25 scores to Improve Listwise Reranking
  [3] 2509.02558#0   https://arxiv.org/abs/2509.02558
      Lighting the Way for BRIGHT: Reproducible Baselines with Anserini, Pyserini, and Rank
  [4] 2509.06544#1   https://arxiv.org/abs/2509.06544
      Reason to Retrieve: Enhancing Query Understanding through Decomposition and Interpret
  [5] 2502.18418#0   https://arxiv.org/abs/2502.18418
      Rank1: Test-Time Compute for Reranking in Information Retrieval

$ python src/ask.py "What is the original BM25 formula proposed by Robertson in 1994?" --json reports/lab-4/answers/05.json
query: What is the original BM25 formula proposed by Robertson in 1994?
status: refused, model calls: 1, retrieval 0.1 s, generation 7.9 s

The corpus does not contain enough information to answer.

sources (* = cited):
  [1] 2512.09874#0   https://arxiv.org/abs/2512.09874
      Benchmarking Document Parsers on Mathematical Formula Extraction from PDFs
  [2] 2506.12895#1   https://arxiv.org/abs/2506.12895
      Assessing the Performance Gap Between Lexical and Semantic Models for Information Ret
  [3] 2508.04162#0   https://arxiv.org/abs/2508.04162
      SSEmb: A Joint Structural and Semantic Embedding Framework for Mathematical Formula R
  [4] 2502.02854#1   https://arxiv.org/abs/2502.02854
      TD3: Tucker Decomposition Based Dataset Distillation Method for Sequential Recommenda
  [5] 2601.00097#1   https://arxiv.org/abs/2601.00097
      The Agentic Leash: Extracting Causal Feedback Fuzzy Cognitive Maps with LLMs
note: the model found no answer in the sources

$ python src/ask.py "What are the symptoms of the flu?" --json reports/lab-4/answers/06.json
query: What are the symptoms of the flu?
status: refused, model calls: 1, retrieval 0.1 s, generation 8.6 s

The corpus does not contain enough information to answer.

sources (* = cited):
  [1] 2512.00768#1   https://arxiv.org/abs/2512.00768
      Text Mining Analysis of Symptom Patterns in Medical Chatbot Conversations
  [2] 2503.21162#0   https://arxiv.org/abs/2503.21162
      Network Density Analysis of Health Seeking Behavior in Metro Manila: A Retrospective 
  [3] 2512.00768#0   https://arxiv.org/abs/2512.00768
      Text Mining Analysis of Symptom Patterns in Medical Chatbot Conversations
  [4] 2503.21162#1   https://arxiv.org/abs/2503.21162
      Network Density Analysis of Health Seeking Behavior in Metro Manila: A Retrospective 
  [5] 2511.18645#0   https://arxiv.org/abs/2511.18645
      A Recommender System Based on Binary Matrix Representations for Cognitive Disorders
note: the model found no answer in the sources

$ python src/ask.py "How do I bake sourdough bread at home?" --json reports/lab-4/answers/07.json
query: How do I bake sourdough bread at home?
status: refused, model calls: 0, retrieval 0.1 s, generation 0.0 s

The corpus does not contain enough information to answer.

sources (* = cited):
  [1] 2504.18727#0   https://arxiv.org/abs/2504.18727
      World Food Atlas Project
  [2] 2505.15042#0   https://arxiv.org/abs/2505.15042
      GitHub Repository Complexity Leads to Diminished Web Archive Availability
  [3] 2507.21934#0   https://arxiv.org/abs/2507.21934
      Culinary Crossroads: A RAG Framework for Enhancing Diversity in Cross-Cultural Recipe
  [4] 2507.14758#1   https://arxiv.org/abs/2507.14758
      GRACE: Generative Recommendation via Journey-Aware Sparse Attention on Chain-of-Thoug
  [5] 2503.01362#0   https://arxiv.org/abs/2503.01362
      Streaming Piano Transcription Based on Consistent Onset and Offset Decoding with Sust
note: best dense similarity 0.507 < 0.6
```

# ДОДАТОК Г. Прогін на оцінювальному наборі

Вивід python src/ask.py --batch tests/eval-set.jsonl; відповіді повністю — у reports/lab-4/eval_set_answers.json.

```
q01  answered  calls 1    3.5 s  [1]                  relevant cited
q02  answered  calls 2    2.0 s  [1] [5]              relevant cited
q03  answered  calls 1    1.2 s  [1] [2]              relevant cited
q04  answered  calls 1    1.3 s  [1]                  relevant cited
q05  answered  calls 1    1.6 s  [1] [3]              relevant cited
q06  answered  calls 1    2.1 s  [1]                  relevant cited
q07  answered  calls 1    2.0 s  [1] [3] [4]          relevant cited
q08  answered  calls 2    3.3 s  [1] [2] [3] [4] [5]  relevant cited
q09  answered  calls 1    1.1 s  [1]                  relevant cited
q10  answered  calls 2    2.3 s  [1] [5]              relevant cited
q11  answered  calls 1    1.9 s  [1] [3]              relevant cited
q12  answered  calls 1    1.4 s  [1] [3]              relevant cited
q13  answered  calls 1    1.4 s  [1]                  relevant cited
q14  answered  calls 1    1.9 s  [1] [2]              relevant cited
q15  answered  calls 1    1.1 s  [1]                  relevant cited
q16  answered  calls 1    3.0 s  [2] [3] [5]          relevant cited
q17  answered  calls 2    4.3 s  [1] [2] [3] [5]      relevant cited
q18  answered  calls 2    2.6 s  [1] [5]              relevant cited
q19  answered  calls 1    0.7 s  [1]                  relevant cited
q20  answered  calls 1    2.7 s  [1] [2]              relevant cited
q21  answered  calls 1    3.1 s  [1] [2] [3] [4] [5]  relevant cited
q22  answered  calls 2    2.5 s  [1] [5]              relevant cited

queries: 22, answered: 22
answers that needed a second model call: 6
relevant chunk in the prompt: 22/22, cited: 22/22
generation time: median 2.0 s, max 4.3 s
```
