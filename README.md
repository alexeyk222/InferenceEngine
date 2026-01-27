# GPT-2 Inference Engine (C++)

Учебный инференс-движок GPT-2-подобной модели на C++17 с интеграцией структур данных и алгоритмов ЛР-2/ЛР-3: LMOD-формат, собственные индекс/очередь, KV-cache и CLI для генерации и бенчмарков.

## Возможности

- LMOD-формат и безопасная загрузка модели.
- Генерация текста из PROMPT (BPE токенизация) или из списка токенов.
- KV-cache с windowing (`--window`).
- Sampler’ы: greedy / top-k / top-p.
- Бенчмарки ЛР-2/ЛР-3 с CSV экспортом: index / sampler / graph / all.

## Быстрый старт

Сборка:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Тесты:

```bash
ctest --test-dir build --output-on-failure
```

## Модели и токенизация

- Формат модели: `*.lmod` (LMOD). Готовые модели лежат в `models/`.
- Для PROMPT-mode нужен GPT-2 BPE токенизатор:
  - `models/gpt2_vocab.bin`
  - `models/gpt2_merges.txt`

Режимы генерации:

1) **PROMPT-mode** (основной) — строка + токенизатор:
   - `--prompt "..."` + `--vocab` + `--merges`
2) **TOKENS-mode** — список id токенов:
   - `--tokens "1,2,3"`

Приоритет ввода: `--tokens` > `--prompt` (если токенизатор загружен) > дефолтные токены `{1,2,3}`.

## Генерация текста (основной сценарий)

PROMPT-mode (full GPT-2):

```bash
./build/gpt2_inference generate \
  --model models/gpt2.lmod \
  --prompt "The meaning of life is" \
  --vocab models/gpt2_vocab.bin \
  --merges models/gpt2_merges.txt \
  --max_new 10 \
  --sampler greedy
```

TOKENS-mode (детерминизм/отладка):

```bash
./build/gpt2_inference generate \
  --model models/sshleifer/tiny-gpt2.lmod \
  --tokens "1,2,3,4" \
  --max_new 5 \
  --sampler greedy
```

Sampler’ы:

- `greedy` — детерминированный максимум.
- `topk` — фиксированный `k=5`.
- `topp` — фиксированный `p=0.9`.
- Seed фиксирован `42` (пока нет `--k/--p/--seed` для generate).

Windowing:

```bash
./build/gpt2_inference generate --model models/gpt2.lmod --tokens "1,2,3,4,5,6,7,8" --max_new 20 --window 8
./build/gpt2_inference generate --model models/gpt2.lmod --tokens "1,2,3,4,5,6,7,8" --max_new 20 --window 128
```

Ожидаемое поведение: при меньшем `--window` вывод меняется из-за обрезки контекста.

## Бенчмарки (ЛР-2 / ЛР-3)

Команды:

```bash
./build/gpt2_inference bench index --model models/gpt2.lmod --iters 100 --queries 1000 --miss_rate 0.2 --seed 42 --csv bench_index.csv
./build/gpt2_inference bench sampler --iters 100 --vocab 50257 --k 50 --p 0.9 --seed 42 --csv bench_sampler.csv
./build/gpt2_inference bench graph --csv bench_graph.csv
./build/gpt2_inference bench all --model models/gpt2.lmod --csv_dir bench_output
```

CSV schema (index/sampler):

```
Scenario,Params,Name,Count,Avg_ms,Min_ms,Max_ms
```

Ожидаемые выводы:

- **ЛР-2**: `HashTable` обычно быстрее `SortedIndex` на hits/mixed.
- **ЛР-3**: `TopKQueue` быстрее полного sort для top-k.
- **Top-p**: дороже из-за сортировки/softmax; top-p+top-k дешевле, но приблизительно.

## Где в проекте ЛР-2 / ЛР-3

ЛР-2 (структуры данных):

- `src/core/sequence.hpp` — `Sequence<T>`, `ArraySequence<T>`, `ListSequence<T>`, `IIterator<T>`.
- `src/core/idictionary.hpp` — интерфейс `IDictionary<TKey,TValue>` с `GetKeys/GetValues -> Sequence`.
- `src/core/hashtable.hpp` — хеш-таблица с бакетами на списках.
- `src/model/sorted_index.hpp` — отсортированный индекс с ручным бинарным поиском.
- Бенч: `bench index` сравнивает `HashTable` vs `SortedIndex`.

ЛР-3 (алгоритмы/очереди/графы):

- `src/sampling/priority_queue.hpp` — `TopKQueue` с ручной heap-реализацией.
- `src/graph/*` — граф вычислений + топологический планировщик.
- Бенч: `bench sampler` (TopKQueue vs sort), `bench graph` (DAG + timings).

## Конвертация GPT-2 в LMOD

Быстрый сценарий (скачать и сконвертировать модель):

```bash
./scripts/e2e_convert_gpt2.sh gpt2 "Hello world"
```

Результат: `models/<model_id>.lmod`.

Если нужен PROMPT-mode для другой модели:

```bash
python3 tools/convert_vocab.py --input .cache/models/<model_id>/main/vocab.json --output models/<model_id>_vocab.bin
cp .cache/models/<model_id>/main/merges.txt models/<model_id>_merges.txt
```

## Troubleshooting

- **Очень медленно на CPU**: уменьшите `--max_new`, используйте tiny-модель, снижайте `--iters` в бенчах.
- **Таймауты при windowing-proof**: используйте `--max_new 10..20` и короткий prompt.
- **PROMPT-mode не работает**: нужны `--vocab` и `--merges` (BPE файлы).
- **NotFound параметров**: обычно неверный `--model` или несовместимая модель.
- **Неверные пути**: проверьте `models/` и `.cache/models/`.

## Структура репозитория (кратко)

- `src/core` — Stream/Status/Profiler/HashTable.
- `src/model` — LMOD формат и ModelFile/SortedIndex.
- `src/tensor` — Tensor и ops.
- `src/graph` — compute graph + topological scheduler.
- `src/runtime` — Transformer runtime и KV-cache.
- `src/sampling` — sampler’ы + tokenizer.
- `src/cli` — CLI.
- `tools`/`scripts` — конвертация и e2e пайплайны.
- `tests` — unit/integration.

## Команды для проверки (копипаст)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

./build/gpt2_inference generate --model models/gpt2.lmod --prompt "Hello" --vocab models/gpt2_vocab.bin --merges models/gpt2_merges.txt --max_new 5 --sampler greedy
./build/gpt2_inference generate --model models/gpt2.lmod --tokens "1,2,3" --max_new 5 --sampler greedy

./build/gpt2_inference bench all --model models/gpt2.lmod --csv_dir bench_output
```

## Docs-checklist

- Build OK
- ctest OK
- generate prompt-mode OK
- bench all OK
