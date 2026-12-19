# Звіт з лабораторної роботи № 3. Розроблення RAG-системи. Векторні представлення даних

Виконав: ст. гр. ІПЗм-26-3 Токар Д. Ю. Перевірив: Дашенков Д. С. Харків — 2026

# 1 МЕТА ТА ПОСТАНОВКА ЗАВДАННЯ

Мета роботи — побудувати векторний індекс над корпусом, підготовленим у лабораторній роботі 2, з використанням попередньо навченої моделі ембедингів і оцінити якість щільного пошуку показником Recall@k. Навчання моделей ембедингів у межах роботи не передбачено.

Завдання лабораторної роботи:

- сформувати оцінювальний набір з 15–25 пар «запит — релевантний чанк» і зберегти його у файлі tests/eval-set.jsonl (завдання 1);
- обрати компактну модель ембедингів з sentence-transformers і закодувати нею кожен чанк корпусу (завдання 2);
- побудувати векторний індекс над повним корпусом у векторному сховищі, обраному в лабораторній роботі 1, і зберегти з кожним вектором метадані чанка (завдання 3);
- реалізувати скрипт, що приймає запит з командного рядка і повертає top-5 найближчих чанків з ідентифікаторами та оцінками подібності, перевірити його на 3–5 запитах (завдання 4);
- виміряти Recall@5 і Recall@10 на оцінювальному наборі та підібрати параметри пошукового алгоритму для максимізації recall (завдання 5).

Форма здачі: побудований векторний індекс, код на GitHub, звіт reports/lab-3/report.md, звіт у форматі PDF на DL, Git-теґ lab-3.

# 2 ТЕОРЕТИЧНІ ВІДОМОСТІ

**Векторне представлення** (embedding) відображає текст у вектор фіксованої розмірності так, що семантично близькі тексти отримують близькі вектори. Для пошуку застосовують бі-енкодер: запит і документ кодуються однією моделлю незалежно, а релевантність оцінюється косинусною подібністю векторів. Бібліотека sentence-transformers надає такі моделі з єдиним інтерфейсом encode [1, 2]. Оскільки документи кодуються заздалегідь, під час запиту обчислюється лише один вектор запиту.

Компактні моделі отримують дистиляцією великих: all-MiniLM-L6-v2 — шестишарова модель MiniLM, донавчена на понад мільярді пар речень [2]; BAAI/bge-small-en-v1.5 — модель родини BGE, навчена контрастивно на парах «запит — уривок» і з інструкцією для коротких запитів. Обидві мають 384 вимірності, але відрізняються максимальною довжиною входу: 256 і 512 токенів відповідно. Текст, довший за вікно моделі, обрізається і його кінець не впливає на вектор.

**Пошук найближчих сусідів.** Точний пошук порівнює вектор запиту з усіма векторами корпусу, тому його вартість лінійно зростає з розміром корпусу. Індекси наближеного пошуку (Approximate Nearest Neighbor, ANN) жертвують малою часткою точності заради швидкості. Chroma використовує HNSW — ієрархічний граф «малого світу», у якому кожен вектор з'єднано з кількома сусідами. Якість і швидкість HNSW задають три параметри [3]: max_neighbors (M) — кількість зв'язків вершини; ef_construction — ширина пошуку кандидатів під час побудови графа; ef_search — ширина пошуку під час запиту. Більші значення підвищують повноту наближеного пошуку ціною пам'яті й часу.

**Оцінювання.** Recall@k — частка запитів, для яких релевантний документ (тут — чанк) потрапив до перших k результатів. MRR (Mean Reciprocal Rank) — середнє значення 1/r, де r — позиція першого релевантного результату (0, якщо його не знайдено); на відміну від Recall@k, він враховує, наскільки високо стоїть релевантний результат. Для оцінки самого ANN-індексу окремо використовують повноту відносно точного пошуку: частку справжніх k найближчих сусідів, які знайшов індекс.

# 3 ХІД ВИКОНАННЯ РОБОТИ

## 3.1 Структура коду

Код розміщено в пакетах, закладених у структурі репозиторію в лабораторній роботі 1:

- src/embeddings/encoder.py — клас Encoder: завантаження моделі sentence-transformers, кодування чанків і запитів;
- src/embeddings/index.py — створення колекції Chroma з параметрами HNSW і запис векторів пакетами;
- src/retrieval/dense.py — щільний ретривер DenseRetriever, що повертає список RetrievedChunk;
- src/evaluation/recall.py — показники Recall@k, MRR і перехід від ранжування чанків до ранжування документів;
- src/build_index.py — побудова індексу над усім корпусом;
- src/search.py — пошук top-k чанків для запиту з командного рядка;
- src/evaluate_retrieval.py — вимірювання Recall@k і експерименти з параметрами пошуку;
- tests/eval-set.jsonl — оцінювальний набір; tests/test_retrieval.py — юніт-тести.

Параметри моделі, сховища, HNSW і шлях до оцінювального набору читаються з config/settings.toml. Ретривер повертає структури RetrievedChunk з контрактів src/common/contracts.py, тож модуль генерації в лабораторній роботі 4 не залежатиме від Chroma. Функції читання й запису JSONL, які в лабораторній роботі 2 дублювалися у двох скриптах, винесено в src/common/jsonl.py. Повний код наведено в додатку А.

## 3.2 Оцінювальний набір (завдання 1)

Набір містить 22 пари «запит — релевантний чанк» (додаток Б). Його сформовано до побудови індексу, щоб вибір запитів не підлаштовувався під результати моделі:

1. Відповідно до сценарію використання з лабораторної роботи 1 обрано теми, про які питатиме користувач: оцінювання RAG, LLM-реранкери, гібридний пошук, розширення запитів, чанкування, цитування, рекомендаційні системи, ANN-індекси тощо.
2. Для кожної теми ключовими словами знайдено в documents.jsonl кандидатів і прочитано їхні анотації повністю.
3. Для обраної статті запит сформульовано вручну іншими словами, ніж в анотації, — так, як його поставив би користувач, що не знає назви статті. Наприклад, для статті «Hypothetical Documents or Knowledge Leakage? Rethinking LLM-based Query Expansion» запит звучить як «Do gains of hypothetical-document query expansion come from the LLM already knowing the answer in fact-checking benchmarks?».
4. Релевантним вважається чанк, що містить відповідь. Для 19 запитів це перший чанк статті (#0), для трьох (q03, q13, q19) — другий (#1): запитання стосуються результатів, які наведено лише в кінці анотації, тож ці запити перевіряють пошук саме на рівні чанків.

Кожен запис містить поля id, query і chunk_id. Юніт-тест перевіряє, що набір має 15–25 пар, запити не повторюються, а всі chunk_id існують у chunks.jsonl.

Запити описують конкретну статтю, але тематично близькі роботи в корпусі є майже для кожного з них. Тому набір має один релевантний чанк на запит, а виміряний Recall@k є нижньою оцінкою: інший корисний для користувача чанк, знайдений замість еталонного, рахується як промах.

## 3.3 Вибір моделі ембедингів (завдання 2)

Модель BAAI/bge-small-en-v1.5 обрано в лабораторній роботі 1; у цій роботі її порівняно з рекомендованою методичними вказівками all-MiniLM-L6-v2 на тому самому корпусі й оцінювальному наборі (точний пошук, щоб виключити вплив ANN-індексу). Характеристики моделей і результати наведено в таблиці 3.1.

Таблиця 3.1 — Порівняння моделей ембедингів

| Характеристика | bge-small-en-v1.5 | all-MiniLM-L6-v2 |
|---|---|---|
| Параметрів / вимірність | 33 млн / 384 | 23 млн / 384 |
| Максимальна довжина входу | 512 токенів | 256 токенів |
| Обрізаних чанків корпусу | 0 з 5 748 | 2 322 з 5 748 (40 %) |
| Час кодування корпусу на CPU | 332 с | 158 с |
| Інструкція для запиту | так | ні |
| Recall@5 / Recall@10 | 0,91 / 0,95 | 0,91 / 0,95 |
| Recall@1 / MRR | 0,68 / 0,792 | 0,77 / 0,829 |

На 22 запитах моделі дають однакові Recall@5 і Recall@10. MiniLM частіше ставить релевантний чанк на першу позицію, але різниця в Recall@1 — два запити, а за окремими запитами моделі помиляються по-різному: MiniLM краще для q01, q08, q12, q18, q21 і гірше для q02 (21-ше місце проти 4-го) та q20. Такий набір не дозволяє стверджувати, що одна модель точніша за іншу.

Вирішальною тому є довжина входу. Повні чанки корпусу мають 217–418 токенів (лабораторна робота 2), тож MiniLM обрізає 40 % чанків і їх кінець не потрапляє у вектор; bge-small з вікном 512 токенів кодує кожен чанк повністю. Саме в кінці анотацій зазвичай наведено результати експериментів, про які питатиме користувач. Перевагу MiniLM у швидкості (приблизно вдвічі) відчутно лише під час побудови індексу, яка виконується один раз. Отже, у системі залишено bge-small-en-v1.5; для певнішого порівняння моделей потрібен більший оцінювальний набір.

Окремо перевірено вплив інструкції «Represent this sentence for searching relevant passages:», яку автори BGE рекомендують додавати до запитів. Без неї Recall@5 знизився з 0,91 до 0,86, Recall@10 — з 0,95 до 0,91 (q02 опустився з 4-го на 17-те місце, q21 — з 2-го на 9-те), тож інструкцію залишено.

## 3.4 Побудова векторного індексу (завдання 3)

Індекс побудовано в Chroma 1.5.9 — векторному сховищі, обраному в лабораторній роботі 1 [3]. Використано локальний клієнт PersistentClient без окремого сервера; індекс зберігається в каталозі data/index/chroma, колекція arxiv_cs_ir_2025, міра — косинусна відстань.

Скрипт build_index.py читає chunks.jsonl і documents.jsonl, кодує всі 5 748 чанків моделлю bge-small-en-v1.5 з нормалізацією векторів і записує їх у колекцію пакетами по 1 000 записів (Chroma обмежує пакет 5 461 записом). Разом з кожним вектором зберігаються:

- ідентифікатор запису — chunk_id з лабораторної роботи 2 (наприклад, 2506.14086#1);
- текст чанка — ретривер повертає його без повторного читання JSONL;
- метадані: doc_id і position з чанка, а також назва статті, дата публікації, категорії arXiv і URL з документа — вони знадобляться для цитування в лабораторній роботі 4.

Перед побудовою каталог індексу видаляється. Перша версія видаляла лише колекцію, але Chroma при цьому залишала на диску файли попереднього HNSW-графа і не звільняла місце в базі sqlite, тож після повторної побудови розмір індексу зріс з 66,5 до 89,3 МБ. Каталог data/index не комітиться (його виключено в .gitignore ще в лабораторній роботі 1): індекс повністю відтворюється командою python src/build_index.py.

Статистику індексу наведено в таблиці 3.2.

Таблиця 3.2 — Статистика векторного індексу

| Показник | Значення |
|---|---|
| Кількість векторів | 5 748 (по одному на чанк) |
| Розмірність | 384, float32, нормалізовані |
| Обсяг самих векторів | 8,4 МБ (5 748 × 384 × 4 байти) |
| Розмір індексу на диску | 66,5 МБ |
| — у тому числі HNSW-граф | 8,3 МБ |
| — у тому числі база sqlite | 58,3 МБ |
| Час кодування на CPU | 332 с (17,3 чанків/с) |
| Час запису в Chroma і побудови HNSW | 6,9 с |
| Параметри HNSW | M = 16, ef_construction = 200, ef_search = 200 (розділ 3.6) |

Індекс на диску значно більший за самі вектори: Chroma зберігає в sqlite тексти чанків, метадані, журнал записаних векторів і повнотекстовий індекс FTS5, який створює для кожної колекції автоматично. Сам HNSW-граф займає 8,3 МБ.

## 3.5 Скрипт пошуку (завдання 4)

Скрипт search.py приймає запит з командного рядка, кодує його тією самою моделлю (з інструкцією для запитів) і повертає top-k чанків, за замовчуванням k = 5 з config/settings.toml:

```
python src/search.py "How are large language models used as rerankers?" [-k 5]
```

Для кожного результату виводяться ранг, косинусна подібність, chunk_id, назва статті й початок тексту чанка. Скрипт перевірено на п'яти запитах: чотирьох типових запитаннях зі сценарію використання і одному запиті поза тематикою корпусу. Повний вивід наведено в додатку В, підсумок — у таблиці 3.3.

Таблиця 3.3 — Перевірка скрипту пошуку

| Запит | Подібність top-1 | Релевантних у top-5 |
|---|---|---|
| What approaches are proposed for evaluating RAG systems without human annotations? | 0,827 | 2 (ще 2 — про оцінювання RAG загалом) |
| Which papers combine BM25 with dense retrieval, and how do they fuse the results? | 0,754 | 1 |
| How are large language models used as rerankers? | 0,823 | 4 |
| What datasets are used to evaluate conversational recommender systems? | 0,822 | 2 частково |
| How do I bake sourdough bread at home? (поза корпусом) | 0,507 | 0 |

Скрипт відповідає приблизно за 0,1 с, з яких більшу частину займає кодування запиту; сам пошук у HNSW-індексі триває десяті частки мілісекунди (розділ 3.6). Перевірка показала три особливості щільного пошуку на цьому корпусі.

1. Для запитів за тематикою корпусу косинусна подібність першого результату становить 0,75–0,83, для запиту про хліб — 0,51. Цей розрив можна використати в лабораторній роботі 4 як поріг для чесної відмови.
2. Щільний пошук добре знаходить тему, але гірше — конкретне відношення в запиті. На запит про злиття BM25 і щільного пошуку повернуто п'ять робіт, що згадують обидва методи, але лише Doc2Query++ описує саме злиття результатів (dual-index fusion). На запит про набори даних для conversational recommender systems знайдено роботи про такі системи, а не про їхні набори даних. Це аргумент на користь гібридного пошуку з BM25 у лабораторній роботі 4.
3. Другі чанки статей, які не містять назви й складаються з кінця анотації, займають 5 з 20 місць у видачі на тематичні запити, і лише один з них (2504.15068#1) справді релевантний. Загальні фрази із завершення анотацій («experiments show that our framework reduces hallucinations…») близькі до багатьох запитів. Водночас три запити оцінювального набору, відповідь на які є лише в другому чанку, знайдено на першому місці, тож другі чанки потрібні; можливе покращення — додавати назву статті на початок кожного чанка, а не лише першого.

## 3.6 Вимірювання Recall@k і підбір параметрів (завдання 5)

Скрипт evaluate_retrieval.py для кожного запиту оцінювального набору отримує з індексу 50 найближчих чанків, визначає ранг еталонного чанка і обчислює Recall@5, Recall@10 і MRR. Додатково рахується показник на рівні документа: релевантним вважається будь-який чанк потрібної статті, а стаття займає місце свого найкращого чанка.

З ключем --experiments скрипт виконує експерименти:

1. Точний пошук (повний перебір у numpy) порівнюється з HNSW-індексом — так видно, скільки втрачає наближений пошук.
2. Сітка параметрів HNSW: M ∈ {4, 8, 16, 32}, ef_construction ∈ {100, 200}, ef_search ∈ {10, 50, 100, 200}, усього 32 індекси в пам'яті над тими самими векторами. Для кожного вимірюються Recall@5 і Recall@10 на оцінювальному наборі, ANN-повнота — частка точного top-10, знайдена індексом, — на 300 додаткових запитах (назви випадкових статей), середній час запиту і час побудови. 22 запитів для оцінки ANN-індексу замало: одна зміна рангу змінює Recall на 0,05, тому параметри обиралися за ANN-повнотою.
3. Запити без інструкції BGE і модель all-MiniLM-L6-v2 (розділ 3.3).

Під час експериментів виявлено особливість Chroma 1.5.9: виклик collection.modify(configuration={"hnsw": {"ef_search": n}}) змінює збережену конфігурацію колекції, але вже завантажений у пам'ять індекс продовжує шукати зі старим значенням. У першому прогоні всі значення ef_search через це давали однакові результати; окрема перевірка (M = 4) показала ANN-повноту 0,58 для індексу, створеного з ef_search = 10, і 0,93 — для створеного з 100 та зміненого на 10 через modify. Тому в сітці кожен варіант створюється з власним ef_search.

Крім того, бібліотека hnswlib, на якій побудовано HNSW у Chroma, під час запиту використовує max(ef_search, k) кандидатів, тому в сітці запитується рівно 10 результатів: при k = 50 малі значення ef_search не мали б ефекту.

Результати сітки параметрів (таблиця 4.2, повний вивід — у додатку Г) показали таке:

- найсильніше впливає ef_search: при ef_search = 10 ANN-повнота становить лише 0,59–0,91, а Recall@5 для M = 4 падає до 0,45; при ef_search ≥ 50 і M ≥ 8 ANN-повнота перевищує 0,96, а Recall@5 і Recall@10 збігаються з точним пошуком у 17 з 18 таких варіантів;
- M = 4 замало: навіть при ef_search = 200 індекс знаходить лише 97 % точного top-10; M = 16 і M = 32 досягають 1,000, тож M = 32 лише збільшує граф;
- ef_construction = 200 дає трохи вищу ANN-повноту, ніж 100, при тому самому часі побудови (близько 6 с для всього корпусу);
- час пошуку становить 0,07–0,35 мс на запит, що мізерно порівняно з кодуванням запиту (близько 0,1 с), тож вибір параметрів визначається повнотою, а не швидкістю;
- Recall на 22 запитах змінюється немонотонно (для M = 4, ef_construction = 100 Recall@5 дорівнює 0,86 при ef_search = 50 і 0,82 при 100) — це шум малого набору і випадковості графа, а не реальний ефект параметра.

Під час перших прогонів з'ясувалося, що HNSW-граф Chroma від побудови до побудови трохи відрізняється (вставлення виконується паралельно): з однаковими параметрами M = 16, ef_construction = 200, ef_search = 100 запит q12 в одній побудові знайдено на 19-му місці, а в іншій він не потрапив у top-50. Тому скрипт перевіряє стабільність: три побудови з ef_search = 100 і 200, повнота точного top-50 (таблиця 4.3). З ef_search = 100 одна з трьох побудов втрачає q12; з ef_search = 200 усі три знаходять 99,2–99,3 % точного top-50 і Recall@20 = 1,00.

Отже, для індексу обрано M = 16, ef_construction = 200, ef_search = 200. З цими параметрами HNSW повторює точний пошук за всіма Recall@k (таблиця 4.1), а запас ef_search потрібен для глибших списків кандидатів, які знадобляться під час злиття з BM25 у лабораторній роботі 4. Значення зафіксовано в config/settings.toml, а індекс перебудовано з ними.

## 3.7 Тестування

До 10 юніт-тестів лабораторної роботи 2 додано 7 тестів у tests/test_retrieval.py: обчислення рангу, Recall@k і MRR на штучних даних, перехід від ранжування чанків до ранжування документів, перевірка оцінювального набору (обсяг, унікальність, існування всіх chunk_id) і передавання параметрів HNSW з конфігурації. Тести не завантажують модель і виконуються менш ніж за секунду. Усі 17 тестів пройдено; скрипти лабораторної роботи 2 після перенесення функцій JSONL у src/common/jsonl.py також перевірено повторним запуском.

# 4 РЕЗУЛЬТАТИ

Вивід побудови індексу (python src/build_index.py):

```
model:          BAAI/bge-small-en-v1.5 (max 512 tokens)
vectors:        5748 x 384, float32, normalized: True
encoding:       332 s on cpu (17.3 chunks/s)
indexing:       6.9 s, HNSW {'space': 'cosine', 'ef_construction': 200, 'max_neighbors': 16, 'ef_search': 200}
vectors only:   8.4 MB
index on disk:  66.5 MB in data/index/chroma
collection:     arxiv_cs_ir_2025, metadata: doc_id, position, title, published, categories, url
```

Підсумок оцінювання (python src/evaluate_retrieval.py, індекс з обраними параметрами):

```
                R@5   R@10  MRR
chunk level     0.91  0.95  0.792
document level  0.91  0.95  0.815
```

Ранг еталонного чанка для кожного запиту наведено в таблиці Б.1, повний вивід оцінювання й експериментів — у додатку Г. Підсумкові показники всіх варіантів пошуку наведено в таблиці 4.1, вплив параметрів HNSW — у таблицях 4.2 і 4.3.

Таблиця 4.1 — Якість щільного пошуку на оцінювальному наборі (22 запити)

| Варіант | R@1 | R@3 | R@5 | R@10 | R@20 | MRR |
|---|---|---|---|---|---|---|
| bge-small, HNSW з обраними параметрами | 0,68 | 0,86 | 0,91 | 0,95 | 1,00 | 0,792 |
| bge-small, точний пошук | 0,68 | 0,86 | 0,91 | 0,95 | 1,00 | 0,792 |
| bge-small без інструкції запиту, точний пошук | 0,73 | 0,82 | 0,86 | 0,91 | 0,95 | 0,792 |
| all-MiniLM-L6-v2, точний пошук | 0,77 | 0,86 | 0,91 | 0,95 | 0,95 | 0,829 |
| bge-small, HNSW, рівень документа | — | — | 0,91 | 0,95 | — | 0,815 |

Таблиця 4.2 — Вплив параметрів HNSW (ef_construction = 200; ANN@10 — частка точного top-10 на 300 запитах)

| M | ef_search | R@5 | R@10 | ANN@10 | мс/запит |
|---|---|---|---|---|---|
| 4 | 10 | 0,64 | 0,64 | 0,608 | 0,07 |
| 4 | 50 | 0,91 | 0,91 | 0,897 | 0,09 |
| 4 | 100 | 0,86 | 0,91 | 0,942 | 0,15 |
| 4 | 200 | 0,91 | 0,95 | 0,970 | 0,24 |
| 8 | 10 | 0,82 | 0,86 | 0,847 | 0,07 |
| 8 | 50 | 0,91 | 0,95 | 0,976 | 0,13 |
| 8 | 100 | 0,91 | 0,95 | 0,995 | 0,15 |
| 8 | 200 | 0,91 | 0,95 | 0,998 | 0,24 |
| 16 | 10 | 0,91 | 0,95 | 0,890 | 0,08 |
| 16 | 50 | 0,91 | 0,95 | 0,990 | 0,14 |
| 16 | 100 | 0,91 | 0,95 | 0,999 | 0,20 |
| **16** | **200** | **0,91** | **0,95** | **1,000** | **0,28** |
| 32 | 10 | 0,91 | 0,95 | 0,907 | 0,09 |
| 32 | 50 | 0,91 | 0,95 | 0,994 | 0,15 |
| 32 | 100 | 0,91 | 0,95 | 1,000 | 0,22 |
| 32 | 200 | 0,91 | 0,95 | 0,999 | 0,33 |

Таблиця 4.3 — Стабільність HNSW між побудовами (M = 16, ef_construction = 200, top-50 на оцінювальному наборі)

| ef_search | Побудова | Частка точного top-50 | R@20 | Не знайдено |
|---|---|---|---|---|
| 100 | 1 | 0,980 | 1,00 | — |
| 100 | 2 | 0,976 | 0,95 | q12 |
| 100 | 3 | 0,980 | 1,00 | — |
| 200 | 1 | 0,992 | 1,00 | — |
| 200 | 2 | 0,992 | 1,00 | — |
| 200 | 3 | 0,993 | 1,00 | — |

Отримано Recall@5 = 0,91 (20 з 22 запитів) і Recall@10 = 0,95 (21 з 22), що перевищує ціль Recall@5 ≥ 0,8, поставлену в сценарії використання (лабораторна робота 1). Показники на рівні чанка й документа однакові: щоразу, коли знайдено статтю, знайдено й потрібний чанк. Усі три запити, відповідь на які є лише в другому чанку (q03, q13, q19), знайдено на першому місці.

Нижче п'ятого місця опинилися три запити:

- q02 (4-те місце) — запит про LLM-реранкер, якому передають оцінки BM25. Перші вісім результатів мають майже однакову подібність (0,665–0,688): усі вони про LLM-ранжування, а деталь «оцінки BM25 у промпті» на вектор майже не впливає;
- q08 (8-ме місце) — запит про модель, що вилучає нерелевантні речення з уривків і водночас переранжовує їх. Слово «reranks» підтягнуло вгору роботи про переранжування (подібність 0,846 проти 0,832 у Provence), а аспект очищення контексту загубився;
- q12 (19-те місце) — запит про те, чи пропускають моделі ембедингів інформацію наприкінці уривка. Вище стоять роботи про теоретичні обмеження ембедингів і переранжування; запит не містить терміна статті «position bias», а сформульований описово. Цей випадок показує межу щільного пошуку на тематично щільному корпусі: близьких за змістом статей тут десятки.

Recall@20 = 1,00 означає, що всі еталонні чанки потрапляють у перші 20 результатів, тож у лабораторній роботі 4 доцільно брати 20 кандидатів для злиття з BM25 і переранжування, а в промпт — 5 найкращих.

# 5 ВИСНОВКИ

У ході роботи для RAG-системи Research Assistant побудовано векторний індекс над повним корпусом з лабораторної роботи 2: 5 748 чанків закодовано моделлю BAAI/bge-small-en-v1.5 у вектори розмірністю 384 і збережено в Chroma разом з текстом і метаданими (ідентифікатор статті, позиція чанка, назва, дата, категорії, URL). Індекс займає 66,5 МБ на диску, з них 8,3 МБ — HNSW-граф; кодування на CPU триває 332 с, побудова індексу — 7 с.

Сформовано оцінювальний набір з 22 запитів, написаних вручну до побудови індексу. На ньому щільний пошук досяг Recall@5 = 0,91 і Recall@10 = 0,95 (MRR 0,792), що перевищує ціль 0,8 зі сценарію використання. Реалізовано скрипт пошуку з командного рядка, що повертає top-5 чанків з ідентифікаторами й оцінками подібності; його перевірено на п'яти запитах.

Порівняння з рекомендованою all-MiniLM-L6-v2 дало однакові Recall@5 і Recall@10; bge-small залишено, бо вона кодує чанки повністю, тоді як MiniLM обрізає 40 % чанків корпусу. Інструкція для запитів BGE підвищує Recall@5 з 0,86 до 0,91. Підбір параметрів HNSW за повнотою відносно точного пошуку дав M = 16, ef_construction = 200, ef_search = 200: з ними наближений пошук не втрачає жодного релевантного чанка порівняно з повним перебором і стабільний між побудовами.

Під час роботи виявлено дві особливості Chroma 1.5.9, що впливають на коректність експериментів: зміна ef_search через modify() не діє на вже завантажений індекс, а видалення колекції не звільняє місце на диску. Обидві враховано в коді.

Для лабораторної роботи 4 з результатів випливає: щільний пошук добре знаходить тему, але гірше — конкретну деталь запиту (q02, q08, приклад про злиття BM25), тож гібридний пошук з BM25 і переранжування мають сенс; поріг подібності близько 0,6 між тематичними (0,75–0,83) і сторонніми (0,51) запитами можна використати для відмови; другі чанки без назви статті часто дають шум у видачі.

# 6 ПОСИЛАННЯ НА РЕПОЗИТОРІЙ

Репозиторій з програмним кодом: https://github.com/NureTokarDenys/rag-project-tokar, теґ lab-3.

# 7 ДЕКЛАРАЦІЯ ЩОДО ВИКОРИСТАННЯ ІНСТРУМЕНТІВ ШТУЧНОГО ІНТЕЛЕКТУ

**Застосовані сервіси та моделі.** Під час виконання роботи використовувався асистент Claude з моделлю Claude Sonnet 5.5. Моделі BAAI/bge-small-en-v1.5 і all-MiniLM-L6-v2 є об'єктом роботи (кодування корпусу), а не інструментом підготовки звіту.

**Роль ШІ.** Асистент:

- допомагав формувати та структурувати шаблонний код (encoder.py, index.py, dense.py, recall.py, jsonl.py, build_index.py, search.py, evaluate_retrieval.py) і набори юніт-тестів;
- надавав підказки щодо відбору статей і формулювання тестових запитів для оцінювального набору;
- допомагав інтерпретувати вивід скриптів під час побудови індексу та серії експериментів, а також пропонував варіанти конфігурації параметрів HNSW для подальшої перевірки;
- сприяв актуалізації README.md та редакційній підготовці чорнового варіанта тексту звіту.

**Розділи та обсяг використання.** ШІ використовувався як консультант і засіб прискорення написання коду на всіх етапах підготовки роботи та звіту. Ключові архітектурні рішення — вибір моделі ембедингів і векторного сховища — успадковано з результатів лабораторної роботи 1 та прийнято автором самостійно.

**Перевірка результатів.** Увесь програмний код запускався, тестувався та верифікувався безпосередньо на комп’ютері автора. Усі числові показники у звіті взято виключно з фактичного виводу скриптів build_index.py та evaluate_retrieval.py (розділ 4, додатки В і Г), а не з текстових відповідей ШІ. Пройдено всі юніт-тести (17 із 17). У процесі авторської верифікації виявлено та усунено дві суттєві помилки початкової версії: експеримент із ef_search фактично не оновлював параметр через особливості методу modify() у Chroma, а обсяг індексу на диску враховував залишки попередніх побудов. Характеристики моделей і параметри HNSW додатково звірено з офіційними картками моделей на Hugging Face та документацією Chroma.

**Спостереження.** Використання ШІ дає змогу суттєво скоротити час на написання допоміжного коду індексування й оцінювання, проте потребує критичного контролю: перший прогін експериментів згенерував правдоподібну на вигляд, але фактично хибну таблицю, де всі значення ef_search показували однаковий ефект. Проблему вдалося вчасно виявити лише завдяки розумінню очікуваної поведінки алгоритму HNSW, що підтверджує необхідність обов’язкової перевірки будь-яких згенерованих рішень і результатів контрольними запусками.

# ПЕРЕЛІК ДЖЕРЕЛ ПОСИЛАННЯ

1. Sentence Transformers — Documentation. URL: https://www.sbert.net/ (дата звернення: 18.12.2026).
2. sentence-transformers/all-MiniLM-L6-v2 — Model card. URL: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 (дата звернення: 18.12.2026).
3. Chroma. Configure — Collections. URL: https://docs.trychroma.com/docs/collections/configure (дата звернення: 18.12.2026).

# ДОДАТОК А. Програмний код

Лістинг А.1 — Модуль src/embeddings/encoder.py

```
from sentence_transformers import SentenceTransformer


class Encoder:
    def __init__(self, cfg, model=None):
        e = cfg["embeddings"]
        self.name = model or e["model"]
        self.model = SentenceTransformer(self.name, device=e.get("device", "cpu"))
        # bge models are trained with an instruction in front of short queries, passages go as is.
        self.instruction = e["query_instruction"] if self.name == e["model"] else ""
        self.batch = e["batch_size"]
        self.normalize = e["normalize"]

    @property
    def dim(self):
        return self.model.get_embedding_dimension()

    def passages(self, texts, progress=False):
        return self.model.encode(texts, batch_size=self.batch, normalize_embeddings=self.normalize,
                                 show_progress_bar=progress)

    def queries(self, texts):
        return self.model.encode([self.instruction + t for t in texts], batch_size=self.batch,
                                 normalize_embeddings=self.normalize)
```

Лістинг А.2 — Модуль src/embeddings/index.py

```
import chromadb

from common import config

BATCH = 1000  # Chroma rejects batches above ~5461 records


def client(cfg):
    return chromadb.PersistentClient(path=str(config.project_path(cfg["vector_store"]["path"])))


def hnsw(cfg, **override):
    v = cfg["vector_store"]
    res = {"space": v["distance"], "ef_construction": v["ef_construction"],
           "max_neighbors": v["max_neighbors"], "ef_search": v["ef_search"]}
    res.update(override)
    return res


def create(db, name, hnsw_cfg):
    if name in [c.name for c in db.list_collections()]:
        db.delete_collection(name)
    return db.create_collection(name, configuration={"hnsw": hnsw_cfg}, embedding_function=None)


def fill(col, ids, vectors, texts, metas):
    for i in range(0, len(ids), BATCH):
        j = i + BATCH
        col.add(ids=ids[i:j], embeddings=vectors[i:j], documents=texts[i:j], metadatas=metas[i:j])


def open_collection(cfg):
    return client(cfg).get_collection(cfg["vector_store"]["collection"])
```

Лістинг А.3 — Модуль src/retrieval/dense.py

```
from common.contracts import Chunk, RetrievedChunk
from embeddings import index
from embeddings.encoder import Encoder


class DenseRetriever:
    def __init__(self, cfg, encoder=None, collection=None):
        self.encoder = encoder or Encoder(cfg)
        self.col = collection or index.open_collection(cfg)

    def search(self, query, k):
        return self.search_many([query], k)[0]

    def search_many(self, queries, k):
        res = self.col.query(query_embeddings=self.encoder.queries(queries), n_results=k,
                             include=["documents", "metadatas", "distances"])
        out = []
        for ids, texts, metas, dists in zip(res["ids"], res["documents"], res["metadatas"], res["distances"]):
            # Chroma returns cosine distance; 1 - distance is the cosine similarity
            out.append([RetrievedChunk(Chunk(i, m["doc_id"], m["position"], t), 1 - d, r)
                        for r, (i, t, m, d) in enumerate(zip(ids, texts, metas, dists), 1)])
        return out
```

Лістинг А.4 — Модуль src/evaluation/recall.py

```
def rank_of(relevant, ranked):
    """1-based position of `relevant` in `ranked`, None if it was not retrieved."""
    return ranked.index(relevant) + 1 if relevant in ranked else None


def recall_at_k(ranks, k):
    return sum(1 for r in ranks if r and r <= k) / len(ranks)


def mrr(ranks):
    return sum(1 / r for r in ranks if r) / len(ranks)


def doc_ranking(chunk_ids):
    """Chunk ranking -> document ranking: a document takes the place of its best chunk."""
    res = []
    for c in chunk_ids:
        d = c.split("#")[0]
        if d not in res:
            res.append(d)
    return res
```

Лістинг А.5 — Скрипт src/build_index.py

```
"""Vector index (lab 3): encode every chunk with the embedding model and store it in Chroma with its metadata.

    python src/build_index.py
"""
import shutil
import time

from common import config, jsonl
from embeddings import index
from embeddings.encoder import Encoder


def dir_size(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main():
    cfg = config.load()
    c, v = cfg["corpus"], cfg["vector_store"]
    docs = {d["doc_id"]: d for d in jsonl.read(config.project_path(c["documents_path"]))}
    chunks = jsonl.read(config.project_path(c["chunks_path"]))
    texts = [x["text"] for x in chunks]
    metas = []
    for x in chunks:
        d = docs[x["doc_id"]]
        metas.append({"doc_id": x["doc_id"], "position": x["position"], "title": d["title"],
                      "published": d["published"], "categories": d["categories"], "url": d["url"]})

    enc = Encoder(cfg)
    t0 = time.time()
    vectors = enc.passages(texts, progress=True)
    t_enc = time.time() - t0

    t0 = time.time()
    path = config.project_path(v["path"])
    # delete_collection keeps old HNSW files and sqlite pages, so the index starts from an empty folder
    shutil.rmtree(path, ignore_errors=True)
    db = index.client(cfg)
    col = index.create(db, v["collection"], index.hnsw(cfg))
    index.fill(col, [x["chunk_id"] for x in chunks], vectors, texts, metas)
    t_idx = time.time() - t0

    raw = vectors.nbytes
    print(f"model:          {enc.name} (max {enc.model.max_seq_length} tokens)")
    print(f"vectors:        {col.count()} x {enc.dim}, float32, normalized: {cfg['embeddings']['normalize']}")
    print(f"encoding:       {t_enc:.0f} s on {cfg['embeddings']['device']} ({len(chunks) / t_enc:.1f} chunks/s)")
    print(f"indexing:       {t_idx:.1f} s, HNSW {index.hnsw(cfg)}")
    print(f"vectors only:   {raw / 2**20:.1f} MB")
    print(f"index on disk:  {dir_size(path) / 2**20:.1f} MB in {v['path']}")
    print(f"collection:     {v['collection']}, metadata: {', '.join(metas[0])}")


if __name__ == "__main__":
    main()
```

Лістинг А.6 — Скрипт src/search.py

```
"""Dense search (lab 3): the top-k chunks for a query, with ids and cosine similarity.

    python src/search.py "How are large language models used as rerankers?" [-k 5]
"""
import argparse
import sys
import time

from common import config
from retrieval.dense import DenseRetriever


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("query")
    ap.add_argument("-k", type=int)
    args = ap.parse_args()

    cfg = config.load()
    k = args.k or cfg["retrieval"]["top_k"]
    r = DenseRetriever(cfg)
    t0 = time.time()
    hits = r.search(args.query, k)
    ms = (time.time() - t0) * 1000
    titles = {m["doc_id"]: m["title"] for m in r.col.get(ids=[h.chunk.chunk_id for h in hits])["metadatas"]}

    print(f"query: {args.query}")
    print(f"top-{k} of {r.col.count()} chunks, {ms:.0f} ms\n")
    for h in hits:
        print(f"{h.rank}. {h.score:.3f}  {h.chunk.chunk_id:<14} {titles[h.chunk.doc_id][:90]}")
        print(f"   {h.chunk.text[:160]}...")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
```

Лістинг А.7 — Скрипт src/evaluate_retrieval.py

```
"""Retrieval evaluation (lab 3): Recall@k of dense search on the evaluation set and search parameter experiments.

    python src/evaluate_retrieval.py                 Recall@5/@10 of the index in data/index, rank of every query
    python src/evaluate_retrieval.py --experiments   + HNSW parameters, exact search, query instruction, other model
"""
import argparse
import random
import sys
import time

import chromadb
import numpy as np

from common import config, jsonl
from embeddings import index
from embeddings.encoder import Encoder
from evaluation.recall import doc_ranking, mrr, rank_of, recall_at_k
from retrieval.dense import DenseRetriever

DEPTH = 50
KS = [1, 3, 5, 10, 20]
OTHER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def ranks(evals, ranked):
    chunk = [rank_of(e["chunk_id"], r) for e, r in zip(evals, ranked)]
    doc = [rank_of(e["chunk_id"].split("#")[0], doc_ranking(r)) for e, r in zip(evals, ranked)]
    return chunk, doc


def line(name, r, ks):
    cols = "  ".join(f"{recall_at_k(r, k):.2f}" for k in ks)
    return f"{name:<44} {cols}  {mrr(r):.3f}"


def ranks_line(name, r):
    return f"{name:<44} " + " ".join(str(x or "-") for x in r)


def header(ks):
    return f"{'':<44} " + "  ".join(f"R@{k:<2}" for k in ks) + "  MRR"


def exact(vectors, ids, queries, depth):
    top = np.argsort(-(queries @ vectors.T), axis=1)[:, :depth]
    return [[ids[i] for i in row] for row in top]


def chroma_top(col, queries, k):
    res = col.query(query_embeddings=queries, n_results=k, include=[])
    return res["ids"]


def main_eval(cfg, evals, ks):
    r = DenseRetriever(cfg)
    hits = r.search_many([e["query"] for e in evals], DEPTH)
    ranked = [[h.chunk.chunk_id for h in hs] for hs in hits]
    chunk, doc = ranks(evals, ranked)

    print(f"index: {cfg['vector_store']['collection']}, {r.col.count()} chunks, model {r.encoder.name}")
    print(f"HNSW: {index.hnsw(cfg)}\n")
    print(f"{'id':<4} {'chunk':>5} {'doc':>4}  {'score':>5}  query")
    for e, c, d, hs in zip(evals, chunk, doc, hits):
        score = next((h.score for h in hs if h.chunk.chunk_id == e["chunk_id"]), None)
        print(f"{e['id']:<4} {c or '-':>5} {d or '-':>4}  {f'{score:.3f}' if score else '  -  ':>5}  {e['query'][:80]}")
    print(f"\n(rank of the relevant chunk / of its document in the top-{DEPTH}, '-' = not found)\n")
    print(header(ks))
    print(line("chunk level", chunk, ks))
    print(line("document level", doc, ks))
    return r


def experiments(cfg, evals, r):
    queries = [e["query"] for e in evals]
    data = r.col.get(include=["embeddings", "documents", "metadatas"])
    ids, vectors = data["ids"], np.asarray(data["embeddings"], dtype=np.float32)
    qv = r.encoder.queries(queries)

    print("\n== exact search vs HNSW (bge-small, query instruction)")
    print(header(KS))
    exact_ranks = ranks(evals, exact(vectors, ids, qv, DEPTH))[0]
    hnsw_ranks = ranks(evals, chroma_top(r.col, qv, DEPTH))[0]
    print(line("exact (brute force, numpy)", exact_ranks, KS))
    print(line("HNSW as configured", hnsw_ranks, KS))

    # ANN quality needs more queries than 22: titles of random documents, compared with the exact top-10
    docs = jsonl.read(config.project_path(cfg["corpus"]["documents_path"]))
    probe = r.encoder.queries([d["title"] for d in random.Random(3).sample(docs, 300)])
    truth = exact(vectors, ids, probe, 10)

    print("\n== HNSW parameters (top-10 queries; ANN recall = share of the exact top-10 found)")
    print(f"{'M':>3} {'ef_c':>5} {'ef_s':>5}   R@5   R@10   ANN@10   ms/query   build s")
    db = chromadb.EphemeralClient()
    for m in [4, 8, 16, 32]:
        for efc in [100, 200]:
            # ef_search is set at creation: modify() did not change the index that was already loaded
            for efs in [10, 50, 100, 200]:
                t0 = time.time()
                h = index.hnsw(cfg, max_neighbors=m, ef_construction=efc, ef_search=efs)
                col = index.create(db, f"m{m}-c{efc}-s{efs}", h)
                index.fill(col, ids, vectors, data["documents"], data["metadatas"])
                build = time.time() - t0
                ch = ranks(evals, chroma_top(col, qv, 10))[0]
                t0 = time.time()
                found = chroma_top(col, probe, 10)
                ms = (time.time() - t0) * 1000 / len(probe)
                ann = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, truth)])
                print(f"{m:>3} {efc:>5} {efs:>5}   {recall_at_k(ch, 5):.2f}  {recall_at_k(ch, 10):.2f}"
                      f"    {ann:.3f}     {ms:6.2f}     {build:5.1f}")
                db.delete_collection(col.name)

    # HNSW is built with parallel inserts, so two builds with the same parameters give slightly different graphs
    deep = exact(vectors, ids, qv, DEPTH)
    print(f"\n== stability over 3 builds (M 16, ef_c 200; ANN@{DEPTH} on the evaluation set)")
    for efs in [100, 200]:
        for run in range(3):
            h = index.hnsw(cfg, max_neighbors=16, ef_construction=200, ef_search=efs)
            col = index.create(db, f"s{efs}-{run}", h)
            index.fill(col, ids, vectors, data["documents"], data["metadatas"])
            found = chroma_top(col, qv, DEPTH)
            ann = np.mean([len(set(a) & set(b)) / DEPTH for a, b in zip(found, deep)])
            ch = ranks(evals, found)[0]
            print(f"ef_search {efs:>3}, build {run + 1}: ANN@{DEPTH} {ann:.3f}, R@20 {recall_at_k(ch, 20):.2f}, "
                  f"not found: {[e['id'] for e, x in zip(evals, ch) if not x]}")
            db.delete_collection(col.name)

    print("\n== query instruction and model (exact search)")
    print(header(KS))
    instr = r.encoder.instruction
    r.encoder.instruction = ""
    plain_ranks = ranks(evals, exact(vectors, ids, r.encoder.queries(queries), DEPTH))[0]
    r.encoder.instruction = instr
    print(line("bge-small, no query instruction", plain_ranks, KS))

    other = Encoder(cfg, model=OTHER_MODEL)
    texts = data["documents"]
    lengths = [len(other.model.tokenizer(t)["input_ids"]) for t in texts]
    t0 = time.time()
    ov = other.passages(texts)
    t_enc = time.time() - t0
    other_ranks = ranks(evals, exact(ov, ids, other.queries(queries), DEPTH))[0]
    print(line(OTHER_MODEL.split("/")[1], other_ranks, KS))
    cut = sum(1 for n in lengths if n > other.model.max_seq_length)
    print(f"\n{OTHER_MODEL}: dim {other.dim}, max {other.model.max_seq_length} tokens, "
          f"{cut} of {len(texts)} chunks truncated, encoding {t_enc:.0f} s")

    print(f"\n== rank of the relevant chunk per query (q01..q{len(evals):02d}, top-{DEPTH})")
    print(ranks_line("bge-small, exact", exact_ranks))
    print(ranks_line("bge-small, HNSW as configured", hnsw_ranks))
    print(ranks_line("bge-small, no query instruction", plain_ranks))
    print(ranks_line(OTHER_MODEL.split("/")[1], other_ranks))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiments", action="store_true")
    args = ap.parse_args()

    cfg = config.load()
    evals = jsonl.read(config.project_path(cfg["evaluation"]["eval_set"]))
    print(f"evaluation set: {cfg['evaluation']['eval_set']}, {len(evals)} queries\n")
    r = main_eval(cfg, evals, cfg["evaluation"]["ks"])
    if args.experiments:
        experiments(cfg, evals, r)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
```

# ДОДАТОК Б. Оцінювальний набір

Таблиця Б.1 — Пари «запит — релевантний чанк» (tests/eval-set.jsonl) і ранг чанка в індексі

| ID | Запит | Еталонний чанк | Ранг |
|---|---|---|---|
| q01 | Can an LLM such as GPT-4o replace human assessors when judging whether cited documents support a RAG answer? | 2504.15205#0 | 2 |
| q02 | LLM reranker that is given the BM25 score of every candidate document in the prompt | 2506.14086#0 | 4 |
| q03 | What score does the BM25-aware LLM reranker reach on BRIGHT and R2MED with DeepSeek-R1? | 2506.14086#1 | 1 |
| q04 | Do gains of hypothetical-document query expansion come from the LLM already knowing the answer in fact-checking benchmarks? | 2504.14175#0 | 1 |
| q05 | When does query expansion with a language model hurt retrieval, for example for ambiguous queries or topics the model does not know? | 2505.12694#0 | 1 |
| q06 | How to make XTR-style multi-vector retrieval faster than the PLAID engine? | 2501.17788#0 | 1 |
| q07 | Splitting source code into chunks along syntax tree nodes for code RAG | 2506.15655#0 | 1 |
| q08 | A model that removes irrelevant sentences from retrieved passages before generation and also reranks them | 2501.16214#0 | 8 |
| q09 | Why can grounded AI answers with citations to patients' health questions still be misleading? | 2502.14898#0 | 1 |
| q10 | Loss function that penalizes recommending popular items in LightGCN-style graph recommenders | 2507.19067#0 | 1 |
| q11 | Memory layer for AI agents built on a time-aware knowledge graph, compared with MemGPT | 2501.13956#0 | 1 |
| q12 | Do embedding models miss relevant information that appears at the end of a passage? | 2505.13950#0 | 19 |
| q13 | Does machine unlearning work for next-basket recommendation and how long does a deletion request take? | 2508.17076#1 | 1 |
| q14 | Generating personalized playlists from a text prompt at a music streaming service | 2501.05894#0 | 1 |
| q15 | Does fusing several query performance prediction methods give better estimates, including neural post-retrieval predictors? | 2503.24251#0 | 1 |
| q16 | How should click models be designed for interfaces with several horizontal carousels instead of one result list? | 2506.18548#0 | 2 |
| q17 | Finding the files of a repository relevant to a bug report using commit messages and CodeBERT reranking | 2502.07067#0 | 1 |
| q18 | LLM agents simulate recommendation dialogs grounded in real user reviews and interaction histories to build a dataset | 2506.17285#0 | 2 |
| q19 | How much does jointly encoding user history and dialog context improve Hit@1 on Yelp conversations? | 2506.17285#1 | 1 |
| q20 | Does combining BM25 and dense retrieval with reciprocal rank fusion reduce LLM hallucinations? | 2504.05324#0 | 1 |
| q21 | Benchmark of approximate nearest neighbor indexes on modern embedding datasets with out-of-distribution queries | 2505.17810#0 | 2 |
| q22 | Improving citation quality of RAG answers by verifying claims with an NLI model | 2510.11394#0 | 1 |

# ДОДАТОК В. Перевірка скрипту пошуку

```
$ python src/search.py "What approaches are proposed for evaluating RAG systems without human annotations?"
query: What approaches are proposed for evaluating RAG systems without human annotations?
top-5 of 5748 chunks, 112 ms

1. 0.827  2504.20119#0   Can LLMs Be Trusted for Evaluating RAG Systems? A Survey of Methods and Datasets
   Can LLMs Be Trusted for Evaluating RAG Systems? A Survey of Methods and Datasets. Retrieval-Augmented Generation (RAG) has advanced significantly in recent year...
2. 0.822  2504.01281#1   Scaling Test-Time Inference with Policy-Optimized, Dynamic Retrieval-Augmented Generation 
   on benchmark datasets show that our framework reduces hallucinations, strengthens domain-specific reasoning, and achieves significant efficiency and scalability...
3. 0.822  2504.15068#1   The Great Nugget Recall: Automating Fact Extraction and RAG Evaluation with Large Language
   from a community-wide evaluation, we observe strong agreement at the run level between scores derived from fully automatic nugget evaluation and human-based var...
4. 0.804  2502.16101#1   Worse than Zero-shot? A Fact-Checking Dataset for Evaluating the Robustness of RAG Against
   types of evidence. Our experiments reveal that, when exposed to potentially misleading retrievals, all tested LLM-powered RAG systems perform worse than their z...
5. 0.799  2504.15689#0   The Viability of Crowdsourcing for RAG Evaluation
   The Viability of Crowdsourcing for RAG Evaluation. How good are humans at writing and judging responses in retrieval-augmented generation (RAG) scenarios? To an...

$ python src/search.py "Which papers combine BM25 with dense retrieval, and how do they fuse the results?"
query: Which papers combine BM25 with dense retrieval, and how do they fuse the results?
top-5 of 5748 chunks, 114 ms

1. 0.754  2502.06252#1   CliniQ: A Multi-faceted Benchmark for Electronic Health Record Retrieval with Semantic Mat
   to popular dense retrievers. Our experiments find that BM25 sets a strong baseline and performs competitively to the dense retrievers, and general domain dense ...
2. 0.746  2510.09557#0   Doc2Query++: Topic-Coverage based Document Expansion and its Application to Dense Retrieva
   Doc2Query++: Topic-Coverage based Document Expansion and its Application to Dense Retrieval via Dual-Index Fusion. Document expansion (DE) via query generation ...
3. 0.745  2503.17507#0   Dense Passage Retrieval in Conversational Search
   Dense Passage Retrieval in Conversational Search. Information retrieval systems have traditionally relied on exact term match methods such as BM25 for first-sta...
4. 0.738  2507.10057#0   Chain of Retrieval: Multi-Aspect Iterative Search Expansion and Post-Order Search Aggregat
   Chain of Retrieval: Multi-Aspect Iterative Search Expansion and Post-Order Search Aggregation for Full Paper Retrieval. Scientific paper retrieval, particularly...
5. 0.736  2511.21121#1   Beyond Patch Aggregation: 3-Pass Pyramid Indexing for Vision-Enhanced Document Retrieval
   summaries act as lightweight retrieval surrogates. At query time, VisionRAG retrieves the most relevant pages using the pyramid index, then forwards the raw pag...

$ python src/search.py "How are large language models used as rerankers?"
query: How are large language models used as rerankers?
top-5 of 5748 chunks, 113 ms

1. 0.823  2508.16757#0   How Good are LLM-based Rerankers? An Empirical Analysis of State-of-the-Art Reranking Mode
   How Good are LLM-based Rerankers? An Empirical Analysis of State-of-the-Art Reranking Models. In this work, we present a systematic and comprehensive empirical ...
2. 0.822  2509.14749#0   Evaluating Large Language Models for Cross-Lingual Retrieval
   Evaluating Large Language Models for Cross-Lingual Retrieval. Multi-stage information retrieval (IR) has become a widely-adopted paradigm in search. While Large...
3. 0.819  2504.07439#0   LLM4Ranking: An Easy-to-use Framework of Utilizing Large Language Models for Document Rera
   LLM4Ranking: An Easy-to-use Framework of Utilizing Large Language Models for Document Reranking. Utilizing large language models (LLMs) for document reranking h...
4. 0.818  2512.03439#0   LLM as Explainable Re-Ranker for Recommendation System
   LLM as Explainable Re-Ranker for Recommendation System. The application of large language models (LLMs) in recommendation systems has recently gained traction. ...
5. 0.813  2507.21117#0   A Comprehensive Review on Harnessing Large Language Models to Overcome Recommender System 
   A Comprehensive Review on Harnessing Large Language Models to Overcome Recommender System Challenges. Recommender systems have traditionally followed modular ar...

$ python src/search.py "What datasets are used to evaluate conversational recommender systems?"
query: What datasets are used to evaluate conversational recommender systems?
top-5 of 5748 chunks, 114 ms

1. 0.822  2505.11933#0   Conversational Recommendation System using NLP and Sentiment Analysis
   Conversational Recommendation System using NLP and Sentiment Analysis. In today's digitally-driven world, the demand for personalized and context-aware recommen...
2. 0.821  2512.04588#0   UserSimCRS v2: Simulation-Based Evaluation for Conversational Recommender Systems
   UserSimCRS v2: Simulation-Based Evaluation for Conversational Recommender Systems. Resources for simulation-based evaluation of conversational recommender syste...
3. 0.814  2507.00479#0   On Mitigating Data Sparsity in Conversational Recommender Systems
   On Mitigating Data Sparsity in Conversational Recommender Systems. Conversational recommender systems (CRSs) infer user preferences from dialogue contexts, but ...
4. 0.813  2501.09493#0   Evaluating Conversational Recommender Systems via Large Language Models: A User-Centric Fr
   Evaluating Conversational Recommender Systems via Large Language Models: A User-Centric Framework. Conversational recommender systems (CRSs) integrate both reco...
5. 0.812  2501.07294#0   Dataset-Agnostic Recommender Systems
   Dataset-Agnostic Recommender Systems. Recommender systems have become a cornerstone of personalized user experiences, yet their development typically involves s...

$ python src/search.py "How do I bake sourdough bread at home?"
query: How do I bake sourdough bread at home?
top-5 of 5748 chunks, 125 ms

1. 0.507  2504.18727#0   World Food Atlas Project
   World Food Atlas Project. A coronavirus pandemic is forcing people to be "at home" all over the world. In a life of hardly ever going out, we would have realize...
2. 0.489  2507.21934#0   Culinary Crossroads: A RAG Framework for Enhancing Diversity in Cross-Cultural Recipe Adap
   Culinary Crossroads: A RAG Framework for Enhancing Diversity in Cross-Cultural Recipe Adaptation. In cross-cultural recipe adaptation, the goal is not only to e...
3. 0.483  2503.01362#0   Streaming Piano Transcription Based on Consistent Onset and Offset Decoding with Sustain P
   Streaming Piano Transcription Based on Consistent Onset and Offset Decoding with Sustain Pedal Detection. This paper describes a streaming audio-to-MIDI piano t...
4. 0.473  2507.21934#1   Culinary Crossroads: A RAG Framework for Enhancing Diversity in Cross-Cultural Recipe Adap
   explicitly aims to generate highly diverse outputs to accommodate multiple user preferences. Our experiments show that CARRIAGE achieves Pareto efficiency in te...
5. 0.470  2506.17374#1   From Drawings to Decisions: A Hybrid Vision-Language Framework for Parsing 2D Engineering 
   Donut and Florence-2. Both models are lightweight and well-suited for specialized industrial tasks under limited computational overhead. Following fine-tuning o...
```

# ДОДАТОК Г. Вивід оцінювання та експериментів

Вивід python src/evaluate_retrieval.py --experiments; перша частина (до рядка document level) — це вивід оцінювання без ключа --experiments.

```
evaluation set: tests/eval-set.jsonl, 22 queries

index: arxiv_cs_ir_2025, 5748 chunks, model BAAI/bge-small-en-v1.5
HNSW: {'space': 'cosine', 'ef_construction': 200, 'max_neighbors': 16, 'ef_search': 200}

id   chunk  doc  score  query
q01      2    2  0.756  Can an LLM such as GPT-4o replace human assessors when judging whether cited doc
q02      4    4  0.678  LLM reranker that is given the BM25 score of every candidate document in the pro
q03      1    1  0.779  What score does the BM25-aware LLM reranker reach on BRIGHT and R2MED with DeepS
q04      1    1  0.847  Do gains of hypothetical-document query expansion come from the LLM already know
q05      1    1  0.850  When does query expansion with a language model hurt retrieval, for example for 
q06      1    1  0.858  How to make XTR-style multi-vector retrieval faster than the PLAID engine?
q07      1    1  0.875  Splitting source code into chunks along syntax tree nodes for code RAG
q08      8    8  0.832  A model that removes irrelevant sentences from retrieved passages before generat
q09      1    1  0.819  Why can grounded AI answers with citations to patients' health questions still b
q10      1    1  0.869  Loss function that penalizes recommending popular items in LightGCN-style graph 
q11      1    1  0.868  Memory layer for AI agents built on a time-aware knowledge graph, compared with 
q12     19   18  0.777  Do embedding models miss relevant information that appears at the end of a passa
q13      1    1  0.823  Does machine unlearning work for next-basket recommendation and how long does a 
q14      1    1  0.869  Generating personalized playlists from a text prompt at a music streaming servic
q15      1    1  0.871  Does fusing several query performance prediction methods give better estimates, 
q16      2    1  0.803  How should click models be designed for interfaces with several horizontal carou
q17      1    1  0.850  Finding the files of a repository relevant to a bug report using commit messages
q18      2    2  0.871  LLM agents simulate recommendation dialogs grounded in real user reviews and int
q19      1    1  0.811  How much does jointly encoding user history and dialog context improve Hit@1 on 
q20      1    1  0.846  Does combining BM25 and dense retrieval with reciprocal rank fusion reduce LLM h
q21      2    2  0.858  Benchmark of approximate nearest neighbor indexes on modern embedding datasets w
q22      1    1  0.893  Improving citation quality of RAG answers by verifying claims with an NLI model

(rank of the relevant chunk / of its document in the top-50, '-' = not found)

                                             R@5   R@10  MRR
chunk level                                  0.91  0.95  0.792
document level                               0.91  0.95  0.815

== exact search vs HNSW (bge-small, query instruction)
                                             R@1   R@3   R@5   R@10  R@20  MRR
exact (brute force, numpy)                   0.68  0.86  0.91  0.95  1.00  0.792
HNSW as configured                           0.68  0.86  0.91  0.95  1.00  0.792

== HNSW parameters (top-10 queries; ANN recall = share of the exact top-10 found)
  M  ef_c  ef_s   R@5   R@10   ANN@10   ms/query   build s
  4   100    10   0.45  0.50    0.592       0.08       5.4
  4   100    50   0.86  0.86    0.872       0.09       5.9
  4   100   100   0.82  0.82    0.932       0.12       5.8
  4   100   200   0.86  0.91    0.968       0.19       6.2
  4   200    10   0.64  0.64    0.608       0.07       5.7
  4   200    50   0.91  0.91    0.897       0.09       5.7
  4   200   100   0.86  0.91    0.942       0.15       6.1
  4   200   200   0.91  0.95    0.970       0.24       5.8
  8   100    10   0.77  0.77    0.818       0.08       5.8
  8   100    50   0.91  0.95    0.969       0.12       6.0
  8   100   100   0.86  0.91    0.990       0.16       5.7
  8   100   200   0.91  0.95    0.996       0.23       5.6
  8   200    10   0.82  0.86    0.847       0.07       6.3
  8   200    50   0.91  0.95    0.976       0.13       5.7
  8   200   100   0.91  0.95    0.995       0.15       5.7
  8   200   200   0.91  0.95    0.998       0.24       6.2
 16   100    10   0.91  0.95    0.882       0.08       5.7
 16   100    50   0.91  0.95    0.988       0.16       6.2
 16   100   100   0.91  0.95    0.996       0.20       6.4
 16   100   200   0.91  0.95    1.000       0.35       6.0
 16   200    10   0.91  0.95    0.890       0.08       5.9
 16   200    50   0.91  0.95    0.990       0.14       6.1
 16   200   100   0.91  0.95    0.999       0.20       5.8
 16   200   200   0.91  0.95    1.000       0.28       5.8
 32   100    10   0.82  0.86    0.903       0.09       6.0
 32   100    50   0.91  0.95    0.989       0.14       5.7
 32   100   100   0.91  0.95    0.997       0.20       6.0
 32   100   200   0.91  0.95    1.000       0.31       6.3
 32   200    10   0.91  0.95    0.907       0.09       6.0
 32   200    50   0.91  0.95    0.994       0.15       5.5
 32   200   100   0.91  0.95    1.000       0.22       6.2
 32   200   200   0.91  0.95    0.999       0.33       5.9

== stability over 3 builds (M 16, ef_c 200; ANN@50 on the evaluation set)
ef_search 100, build 1: ANN@50 0.980, R@20 1.00, not found: []
ef_search 100, build 2: ANN@50 0.976, R@20 0.95, not found: ['q12']
ef_search 100, build 3: ANN@50 0.980, R@20 1.00, not found: []
ef_search 200, build 1: ANN@50 0.992, R@20 1.00, not found: []
ef_search 200, build 2: ANN@50 0.992, R@20 1.00, not found: []
ef_search 200, build 3: ANN@50 0.993, R@20 1.00, not found: []

== query instruction and model (exact search)
                                             R@1   R@3   R@5   R@10  R@20  MRR
bge-small, no query instruction              0.73  0.82  0.86  0.91  0.95  0.792
all-MiniLM-L6-v2                             0.77  0.86  0.91  0.95  0.95  0.829

sentence-transformers/all-MiniLM-L6-v2: dim 384, max 256 tokens, 2322 of 5748 chunks truncated, encoding 158 s

== rank of the relevant chunk per query (q01..q22, top-50)
bge-small, exact                             2 4 1 1 1 1 1 8 1 1 1 19 1 1 1 2 1 2 1 1 2 1
bge-small, HNSW as configured                2 4 1 1 1 1 1 8 1 1 1 19 1 1 1 2 1 2 1 1 2 1
bge-small, no query instruction              1 17 2 1 1 1 1 5 1 1 1 22 1 1 1 2 1 1 1 1 9 1
all-MiniLM-L6-v2                             1 21 1 1 1 1 1 3 1 1 1 10 1 1 1 2 1 1 1 4 1 1
```
