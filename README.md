# allpaka

[![ci](https://github.com/themoretheless/allpaka/actions/workflows/ci.yml/badge.svg)](https://github.com/themoretheless/allpaka/actions/workflows/ci.yml)

Локальный движок GGUF: OpenAI-совместимый сервер, веб-студия чата с
несколькими провайдерами и планировщик размещения модели по машинам.
Планировщик отвечает на вопрос «стоит ли вообще разделять эту модель между
этими машинами» - числами, а не надеждой. Это две сабкоманды
(`plan`, `fleet`); основной объём кода - движок, `serve` и `studio`.

## Что здесь решается

Разделение модели по слоям (pipeline parallelism) - это гонка двух эффектов, и
исход решает сеть.

**В плюс:** каждая машина читает только свои слои и своей памятью, поэтому
`Σ(байты_i / bw_i)` меньше, чем `все_байты / bw_одной_машины`. Добавление
машины с быстрой памятью реально ускоряет декодирование.

**В минус:** на каждый проход платится сетевое время на каждом стыке.

```
t_прохода = Σ t_вычислений(узел) + Σ t_хопа(стык)
```

Хоп считается **односторонним**, а не round-trip: стадия отправляет активации и
идёт считать дальше, ack ей не нужен. Пайплайн из двух машин платит два
односторонних хопа за проход - вперёд скрытое состояние, назад выбранный токен -
то есть **один** round-trip суммарно, а не два. Начисление полного RTT на каждый
хоп удваивает мнимую цену сети и напрасно хоронит вполне пригодные линки.

Для одного интерактивного запроса слагаемые складываются, а не перекрываются.
Перекрытие стадий появляется только при нескольких одновременных запросах: это
поднимает суммарный throughput, но не снижает задержку отдельного токена.

Всё сводится к одному сравнению:

```
разрез выигрывает  <=>  сеть_на_проход  <  сэкономленные_вычисления_на_проход
```

Через стык идёт скрытое состояние `hidden_size x 2` байта, около 10 КБ, поэтому
пропускная способность почти не важна - важен **хвост задержки**, он платится на
каждом проходе.

Реальные числа для Qwen3-32B q8 (34 GiB) на паре M4 Max + RTX 5090. Экономия
вычислений от разреза - 56 мс на проход, это и есть бюджет на сеть:

| Линк | Сеть на проход | Итог |
|---|---|---|
| 10 GbE, p99 0.4 мс | 0.8 мс | 24.8 ток/с, **в 2.4 раза быстрее** одного мака |
| Wi-Fi, p99 30 мс | 30 мс | 14.4 ток/с, всё ещё быстрее, но скромно |
| Забитый Wi-Fi, p99 120 мс | 120 мс | разрез **проигрывает**, бюджет превышен |

Поэтому планировщик требует измерений и хранит их **по парам машин**: усреднить
10 GbE и Wi-Fi в одно число значит выбрать разрез, неверный на обоих стыках.

### Спекулятивное декодирование

Сеть платится за **проход**, а не за токен. Маленькая черновая модель на головной
машине предлагает `K` токенов, полная модель проверяет все `K+1` позиций за
**один** проход - для memory-bound модели батч из 6 стоит почти столько же,
сколько батч из 1. Один round-trip приносит несколько токенов вместо одного.

Чего спекуляция **не** делает: она не спасает разрез, проигравший по линку. Цикл
делит на одинаковый множитель принятых токенов и вычисления, и сеть, поэтому
сравнение выше не меняется. Это множитель пропускной способности для обеих
конфигураций, а не лекарство от задержки.

Что не работает вовсе: сжатие активации (10 КБ это микросекунды против
миллисекунд задержки), уменьшение числа разрезов (для двух машин он уже один),
tensor parallel вместо pipeline (all-reduce внутри каждого слоя - гораздо хуже).

## Чат с облачными API и проектами

Для отдельного окна **Allpaka Studio** на macOS или Windows соберите его командой
`bash scripts/build-studio.sh`. Запуск координатора — `allpaka studio --open --coordinator`.
В сборку входят сервер моделей и менеджер загрузок. Откройте «Мои агенты →
Модели на этом компьютере», выберите GGUF и нажмите «Запустить».
На втором компьютере откройте «Мои агенты» или запустите `allpaka studio --open --client`.
В «Координаторе» можно один раз сохранить команду из локальных моделей, клиентов
Allpaka и API OpenAI или Claude. Выбор команды доступен под вводом в любом чате.
[Подключение двух компьютеров](docs/studio.md#desktop).

`allpaka studio --workspace /path/to/project` запускает веб-чат без загрузки GGUF: OpenAI, Claude, DeepSeek, Kimi, Grok, Gemini, OpenRouter и локальный сервер. Проекты объединяют несколько папок/репозиториев; сообщения поддерживают текстовые и графические вложения (локальный `serve` принимает только текст: картинки отклоняются явной ошибкой `images_unsupported`). Есть Chat, Plan, Auto, Goal, Swarm (волна независимых агентов и сводный MASTER), очередь, Steer, Send now и Stop/Resume. Выбранная модель и модель, которой получен каждый ответ, видны там же, где контекст: в блоке «Контекст» под полем ввода, строке `Модель: …` в панели контекста и в шапке каждого ответа.

[Запуск, настройка и границы возможностей](docs/studio.md) · [Харнесс агента и его улучшение (Harness²)](docs/harness.md) · [Обзор 100 проектов](docs/research/chat-2026-09-21/README.md).

## Команды

```bash
cargo build --release
```

Посмотреть архитектуру модели прямо из GGUF (число слоёв, ширина, KV-кэш):

```bash
allpaka inspect models/qwen3-32b-q8_0.gguf
```

Опись vision-проектора (mmproj): метаданные `clip.*` и тензоры по префиксам имён.
Это только опись файла — движок пока не умеет запускать проектор:

```bash
allpaka inspect <mmproj>.gguf --mmproj
```

Измерить реальную сеть - **каждую пару отдельно**. На одной машине:

```bash
allpaka bench --serve
```

На второй:

```bash
allpaka bench --connect 192.168.1.50:9797
```

Выводит throughput, p50/p99 round-trip и готовый TOML-фрагмент. Вписать его в
конфиг - паспортные цифры Wi-Fi для этого непригодны.

### Менеджер моделей (`models`)

```bash
bash scripts/build-model-manager.sh
target/release/allpaka models
```

Отдельное нативное окно на Forma Studio показывает каталог GGUF, очередь с
докачкой, модели на диске и модели, которые сейчас обслуживает Allpaka.
Поддерживаются Hugging Face, ModelScope, Ollama и собственные HTTPS-каталоги.
Кнопка «Проверить запуск» выполняет генерацию в отдельном процессе.

Для MCP используйте `allpaka models --mcp`, для Code Mode — `allpaka models --code-mode`.
[Настройка папок, репозиториев и примеры вызовов](apps/model-manager/README.md).

### Локальный inference (`serve`)

Свой движок (Rust + Metal на macOS / CUDA на Windows·Linux, GGUF) с OpenAI-совместимым API:

```bash
allpaka serve --model models/qwen3-0.6b-Q8_0.gguf --bind 127.0.0.1:8099
```

Клиентские сабкоманды против запущенного сервера:

```bash
allpaka status                     # /health + /stats: какая модель, сколько контекста занято
allpaka watch                      # фазы и условия живого сервера, только переходы
allpaka chat "привет"              # один запрос к /v1/chat/completions
allpaka chat "что в заметках про Metal?" --rag   # с инструментами rag_search/rag_read
allpaka rag-test                   # smoke-тест RAG tool-loop; exit != 0 при регрессе
```

Роуты сервера: `POST /v1/chat/completions`, `POST /v1/launch`,
`POST /v1/requests/{id}/cancel`, `GET /v1/models`, `GET /v1/catalog`,
`GET /stats`, `GET /resources`, `GET /health`, `GET /` и `GET /index`
(веб-чат), `OPTIONS` для CORS. `GET /stats` отвечает живыми числами и
ожидает модель, `GET /resources` отвечает до очереди и показывает контекст
последней завершённой генерации. RAG-бэкенды и переменные — в разделе ниже.

### Проверка на двух машинах: пошагово

Инструмент кроссплатформенный (чистый std, собирается под
`x86_64-pc-windows-msvc`). На каждой машине нужен Rust
(<https://rustup.rs>, на Windows он поставит и MSVC Build Tools).

На Windows-PC (PowerShell):

Репозиторий на GitHub: `git clone https://github.com/themoretheless/allpaka`
(для Windows-сборки нужны только `crates/`, `Cargo.toml`, `Cargo.lock`).

```powershell
cd allpaka
# CUDA Toolkit 12.8+/13.x + MSVC Build Tools required for the engine GPU path.
# Feature `cuda` is on by default for the CLI on this platform.
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
cargo build --release
.\target\release\allpaka.exe bench --mem
.\target\release\allpaka.exe bench --engine path\to\model.gguf   # RTX GPU, fail-closed
.\target\release\allpaka.exe bench --serve
```

CUDA notes: weights are uploaded to VRAM at attach; `ALLPAKA_NO_GPU=1` forces
the CPU path. Blackwell (RTX 50-series) needs a toolkit that can compile
`compute_120` (NVRTC at runtime). On CUDA 13.x Windows installs, add
`%CUDA_PATH%\bin\x64` to `PATH` so `nvrtc64_*.dll` / `cublasLt64_*.dll` load.

Первый запуск `--serve` спросит разрешение в Windows Firewall - разрешить для
частной сети, иначе клиент не подключится. Порт по умолчанию 9797.

На маке:

```bash
cargo build --release
./target/release/allpaka bench --mem
./target/release/allpaka bench --connect <ip-пк>:9797
```

IP посмотреть на PC через `ipconfig`. Три результата записать в `allpaka.toml`:

* `bench --mem` на PC -> `mem_bandwidth_gbps` узла `pc-ram` (это самое
  недостоверное паспортное число: одноканальная DDR4 вдвое хуже двухканальной);
* `bench --mem` на маке измеряет CPU-часть unified memory - для узла `mac`
  оставить паспортные 546, Metal читает быстрее CPU-кластера;
* `bench --connect` -> блок `[[links]] between = ["mac", "pc-gpu"]` (фрагмент
  печатается готовым). Если есть и Wi-Fi, и 10 GbE - измерить оба пути и
  записать лучший, планировщик по нему и решит, окупается ли разрез.

После этого `allpaka plan`/`allpaka fleet` считают уже по измеренным числам.
Протокол клиент-сервер покрыт loopback-тестом, так что сбой между реальными
машинами - это сеть или firewall, а не инструмент.

Создать конфиг кластера:

```bash
allpaka init > allpaka.toml
```

Дальше поддерживаются **два режима размещения**, и это разные ответы на разные
вопросы.

### По слоям: одна модель на все машины

```bash
allpaka plan --model models/qwen3-235b-a22b-Q2_K.gguf --ctx 32768
```

Режет модель по слоям и раскладывает по пулам памяти. Даёт самую крупную
возможную модель и самый быстрый ответ на **один** запрос, но машины связаны:
на каждый проход платится сетевой хоп, и эндпоинт получается один.

Порядок машин в конфиге не важен: планировщик перебирает все порядки, потому что
при неравных линках выбор головной машины меняет ответ.

Оценить спекулятивное декодирование - `--accept` нужно измерить, а не угадать:

```bash
allpaka plan --model models/big.gguf --draft models/qwen3-0.6b.gguf --draft-len 5 --accept 0.75
```

### По агентам: своя модель на каждый пул

```bash
allpaka fleet --model models/reasoner.gguf --model models/tools.gguf --model models/background.gguf --ctx 32768
```

Раскладывает **разные** модели по пулам, по одной на пул. Каждый агент получает
свой эндпоинт, машины между собой не общаются вообще. Модель у каждого меньше,
зато запросы идут параллельно и суммарная пропускная способность складывается
без потерь.

Размещение выбирается лексикографически: сначала максимум размещённых моделей,
потом максимум суммарной скорости. Непоместившиеся модели называются явно, а не
выбрасываются молча.

### Что выбрать

| | по слоям | по агентам |
|---|---|---|
| Модель | самая крупная | у каждого своя, меньше |
| Латентность одного запроса | лучшая | хуже |
| Параллельных запросов | 1 | по числу пулов |
| Связь между машинами | хоп на каждый проход | ноль |
| Отказ машины | падает всё | падает один агент |

Один пользователь, ждущий один ответ - по слоям. Агентный цикл с параллельными
вызовами - по агентам.

## RAG tool-calling для `/v1/chat/completions`

В `serve` добавлен `tools`-флоу:

* `rag_search(query: string)` — поиск по локальным `.md` заметкам.
* `rag_read(name: string)` — чтение одной заметки целиком.

Их вызовы выполняются внутри сервера и добавляются в историю как `tool`-сообщения.
Цикл работает, только если в `tools` есть хотя бы один из этих двух инструментов.
Вызов любой другой функции сервер не исполняет, а возвращает клиенту в `tool_calls`;
если модель в одном ходе вызвала и свои, и чужие, клиент получает весь ход.

### Бэкенды поиска

Два бэкенда, выбор через `ALLPAKA_RAG_BACKEND` (`auto` по умолчанию):

* `mcp` — внешний `rag-mcp` сервер (DuckDB, BM25-индекс по чанкам, wiki-слой).
  `serve` спавнит его дочерним процессом и ходит по stdio JSON-RPC. Схемы
  инструментов для клиента не меняются.
* `grep` — простой поиск подстрок по директории заметок (как раньше).
* `auto` — rag-mcp, если бинарник и база на месте, иначе grep. Если MCP-ребёнок
  падает в рантайме, бэкенд молча деградирует до grep до конца процесса.

Настройка MCP-бэкенда:

* `RAG_MCP_BIN` — путь к бинарнику rag-mcp.
* `RAG_DB_PATH` — DuckDB база rag-mcp.
* `RAG_MCP_SEARCH_MODE` — режим поиска rag-mcp (по умолчанию `lex`).

Переменные окружения:

* `ALLPAKA_RAG_TOOLS` — `0` выключает RAG-инструменты (по умолчанию включено).
* `ALLPAKA_RAG_BACKEND` — `auto|mcp|grep` (по умолчанию `auto`).
* `ALLPAKA_RAG_NOTES_DIR` — директория с заметками (fallback к `RAG_INGEST_ROOTS`; для MCP-бэкенда пробрасывается как `RAG_INGEST_ROOTS` ребёнку).
* `ALLPAKA_RAG_SEARCH_MAX_RESULTS` — максимум совпадений поиска (по умолчанию `5`).
* `ALLPAKA_RAG_SEARCH_MAX_LINES` — максимум строк из одной заметки (по умолчанию `6`).
* `ALLPAKA_RAG_AUTO_TOOLS` — `1|true|yes|on` инжектирует схемы `rag_search`/`rag_read` автоматически, если `tools` не переданы.
* `ALLPAKA_RAG_MAX_TOOL_ROUNDS` — сколько итераций tool-loop делать (по умолчанию `2`).
* `ALLPAKA_RAG_READ_MAX_CHARS` — лимит символов ответа `rag_read` (по умолчанию `12000`).

Клиентские сабкоманды бинарника: `allpaka status`, `allpaka watch` (`--addr`,
`--interval-ms`, `--json`), `allpaka chat "<промпт>" [--rag]`,
`allpaka rag-test` (smoke-тест tool-loop, exit != 0 при регрессе).
Интеграционные тесты: `cargo test -p allpaka-cli --test plugin_smoke -- --test-threads=1`.

Пример `tools`:

```json
[
  {
    "type": "function",
    "function": {
      "name": "rag_search",
      "description": "Search notes",
      "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "rag_read",
      "description": "Read one note",
      "parameters": {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"]
      }
    }
  }
]
```

## Структура

- `crates/allpaka-core` - типы и модель стоимости. Никакого I/O, только
  арифметика, поэтому она покрыта тестами.
  - `plan.rs` - перебор разрезов и всех порядков машин, проверка вместимости,
    вердикт.
  - `fleet.rs` - размещение по агентам: разные модели по пулам, по одной на пул.
  - `replicate.rs` - одна и та же модель на каждом пуле, нулевая связанность.
  - `fabric.rs` - сеть по парам: 10 GbE между одними, Wi-Fi между другими.
  - `node.rs` - машина: доступная память и её пропускная способность.
  - `model.rs` - форма модели: слои, ширина, объём на стык.
  - `link.rs` - одно измерение линка, односторонняя и round-trip цена.
  - `speculation.rs` - спекулятивное декодирование: сколько токенов даёт проход.
  - `presets.rs` - готовые пресеты машин и моделей (`allpaka presets`).
- `crates/allpaka-chat` - `allpaka studio`: многопровайдерный чат с проектами,
  режимами и RAG-плагином. Границы возможностей - [docs/studio.md](docs/studio.md).
  - `swarm.rs` - режим Swarm: волна независимых участников, сводный MASTER,
    необязательный критик-проход; участники только читают контекст.
  - `plugins.rs`, `mcp.rs` - реестр плагинов (mcp и скилл) и MCP-клиент.
  - `compact.rs`, `context.rs`, `history.rs` - сжатие контекста, проекты с
    корнями и история чатов.
  - `provider.rs` - провайдеры и стриминг ответов, включая свои эндпоинты.
  - `rag.rs`, `state_file.rs` - RAG-плагин (поиск, авто-ответ, обслуживание) и
    атомарная читка/запись `*.state`.
  - `types.rs` - проволочные типы студии: сессия, сообщение, режим, настройки,
    план (compaction, ветка) и отчёты swarm; здесь же `SessionStatus` и
    `MemberStatus`.
  - `tools.rs` - схемы инструментов под режим сессии, их исполнение и разбор
    плана из ответа модели.
  - `credentials.rs` - ключи провайдеров: `Store` поверх трейта `Vault`,
    `SystemVault` есть только на macOS и Windows; скоуп - директория истории,
    сами секреты хранятся вне неё.
  - `lib.rs` - корень сборки: общие типы, `App`, запуск сервера (`run`), реестр
    сессий и `ActionKind` - тип действия, которым ход управляет.
  - `api/` - таблица маршрутов и гвард источников (`router.rs`), обработчики
    сессий, плана, фоновых задач и проектов (`handlers.rs`).
  - `runtime/` - актор сессии (`actor.rs`), ход модели (`turn.rs`), вложенные
    ходы субагентов (`subagent.rs`) и запуск команд (`exec.rs`).
  - `observability/` - хранилище трасс: запись и спаны (`model.rs`), живые
    трассы (`trace.rs`), приём внешних (`ingest.rs`), чтение и сводки
    (`store.rs`), вайтлист метаданных (`receipts.rs`), агрегаты guardrail
    (`guardrails.rs`) и HTTP-обработчики (`api.rs`).
- `crates/allpaka-gguf` - чтение GGUF: `metadata.rs`, `tensors.rs`,
  `dequant.rs` (кванты) и `vision.rs`.
- `crates/allpaka-backend` - слой исполнения: какой бэкенд считает данный тензор.
  - `gpu/metal/`, `gpu/cuda/`, `gpu/stub.rs` - ядра под Apple Silicon, под
    NVIDIA через `ggml` и заглушка для машины без GPU. Оба бэкенда разложены
    одинаково: устройство (`device.rs`), область KV (`region.rs`), matvec,
    внимание (`attn.rs`), декод (`decode.rs`), prefill (`prefill.rs`) и
    групповой FFN (`ffn_grouped.rs`). На Metal стадии одного токена вынесены в
    `token_plan.rs`, `token_encoder.rs` и `token_pass.rs`, а общие с проверкой
    нескольких токенов (`verify.rs`) в `stages.rs`. На macOS компилируется только Metal;
    остальные две ветки проверяет `scripts/check-backends.sh`.
  - `accel.rs`, `capability.rs`, `memory.rs` - выбор ускорителя, его возможности
    и бюджет памяти.
  - `ops/`, `quantmat/`, `execution.rs`, `command.rs` - операции, квантованные
    матрицы и постановка работы на очередь.
  - `runtime.rs`, `profile.rs` - политики запуска (`ALLPAKA_*`) и именованные
    профили.
  - `telemetry.rs` - пофазный учёт времени (Embed/Norm/QKV/Attention/...).
- `crates/allpaka-model` - модель целиком: `model/` (загрузка, внимание, MoE,
  prefill, декод, MTP, GDN, сессия), `kv.rs` (KV-кэш),
  `prefix_cache.rs`, `speculate.rs`, `tokenizer.rs`, `requirements.rs`,
  `config.rs` и `profile.rs` - куда уходит время CPU на один токен декода.
  Одно имя с `backend/src/profile.rs`, смысл разный: там именованные политики
  запуска, здесь замер.
- `crates/allpaka-cli` - бинарь `allpaka`.
  - `config.rs` - чтение `allpaka.toml` (`init` пишет его же).
  - `scheduler.rs`, `serving_runtime.rs`, `model_registry.rs` - очередь запросов,
    непрерывный батчинг и реестр загруженных моделей.
  - `serve/` - части сервера: вход (`ingress.rs`), маршрутизация соединений
    (`router.rs`), генерация (`inference.rs`), запуск моделей (`launch.rs`),
    бюджет памяти (`memory.rs`), RAG-инструменты (`rag_tools.rs`), отмена запросов
    (`request_control.rs`) и снимок ресурсов (`resources.rs`).
  - `autotune.rs`, `benchmark_report.rs`, `airbug.rs`, `airbug_llama.rs` -
    подбор профилей, сериализуемый отчёт бенча и замеры вместе с llama.cpp.
  - `explain.rs`, `report.rs` - объяснение вердикта и человекочитаемые отчёты.
  - `bench.rs` - измеритель сети и движка.
  - `serve.rs` - OpenAI-совместимый сервер: chat API, сессия с KV-кэшем,
    RAG tool-loop (см. раздел про RAG).
  - `client.rs` - клиентские сабкоманды `status` / `chat` / `rag-test`
    (HTTP по голому TcpStream + serde_json, без зависимостей).
  - `watch.rs` - опрос тех же четырёх ручек и сведение их в `phase` +
    `conditions`; классификация чистая функция над `Facts`, тесты поднимают
    сервер.
  - `rag_mcp.rs` - stdio JSON-RPC клиент к внешнему `rag-mcp` (BM25/DuckDB):
    spawn, MCP-handshake, таймауты, откат на grep.
  - `verify.rs` - сверка логитов с llama-server.
- `crates/allpaka-cli/tests/plugin_smoke.rs` - интеграционные тесты: serve
  end-to-end, RAG через mcp/grep/fallback, rag-mcp по stdio. Тесты
  сериализованы общим мьютексом (один порт, одна GPU); скипаются, если нет
  модели или бинарника rag-mcp.
- `plugins/allpaka`, `plugins/rag-mcp` - Kimi-плагины (личный маркет):
  движок и RAG как MCP/скилл. Установка: вкладка «个人» → ＋.
- `plugins/git`, `plugins/gh` - Kimi-плагины агента: git (статус, диффы, отчёт по
  незакоммиченным файлам с +/− строк по файлам) и GitHub CLI (PR, issues, Actions,
  `gh api`). Источник лежит плоско (`plugins/*.kimi.plugin.json`, `*.SKILL.md`),
  раскладка по каталогам - `bash plugins/materialize-git-gh-plugins.sh`; детали в
  [plugins/README.md](plugins/README.md), скрипт отчёта -
  [scripts/git-uncommitted-report.sh](scripts/git-uncommitted-report.sh).

## Тесты и CI

```bash
cargo test --workspace    # юниты + GPU-тесты + smoke (локально, с Metal)
```

GPU-тесты и smoke-тесты скипаются там, где нет Metal-устройства или моделей
(GitHub-раннеры). Workflow `.github/workflows/ci.yml` (`macos-latest`) гоняет
юниты, `fmt`/`clippy`, UI-проверки, Python E2E с моками и отдельную джобу
`desktop` для приложений `apps/`. `RUSTFLAGS: ""` снимает
`-C target-cpu=native`, иначе сборка `ring` падает на const-eval; причина
описана в комментарии workflow. Последние прогоны на `main` зелёные. Полное
покрытие (реальные кернелы + end-to-end RAG) даёт только локальный прогон.

Оптимизации MoE-prefill под Metal (GPU-роутинг, fused SwiGLU, замеры против
llama.cpp, список фальсифицированных идей) задокументированы в
[docs/moe-prefill.md](docs/moe-prefill.md).

## Сравнение с llama.cpp

Цель для Metal и CUDA — опережать llama.cpp по токенам в секунду как минимум
на **1% при обработке промпта (prefill)** и на **15% при генерации (decode)**.
Проверяем каждую модель, квантизацию и длину контекста на том же устройстве.
Сравниваем медианы до округления. Если decode даёт 1,149×, строка
не проходит, каким бы ни был результат второй фазы.

[Результаты на M4 Max для 26 вариантов GGUF и GLM-4.5-Air](docs/benchmarks/2026-12-13-metal-matched-m4max.md)
содержат исходные замеры при прежней цели +5% на обеих фазах.

```bash
cargo build --locked --release -p allpaka-cli
PP=480 TG=32 REPEATS=5 BENCH_OUTPUT_DIR=bench \
  scripts/bench-matrix.sh models/model-a.gguf models/model-b.gguf
jq '.target_met, .models' bench/matrix.json
```

Скрипт завершает всю матрицу и возвращает код 3, если хотя бы одна
строка не достигла 1,01× в prefill или 1,15× в decode. Оба порога проверяют
`scripts/bench-compare.sh`, `scripts/airbug-vs-llama.sh` и
`allpaka airbug --check`. У Airbug флаг `--threshold` регулирует только
статистическую проверку регрессий.

`llama-bench` сам выбирает токены. Для проверки на одном тексте
`scripts/bench-token-replay.py` сравнивает с `llama-server` и требует
совпадения полных последовательностей во всех раундах.
Для сравнения вычислений на одних и тех же входных токенах
`scripts/bench-matched.py` передаёт обоим движкам фиксированную
последовательность. На прогреве скрипт сверяет выбор токена на каждом
шаге, а в замере проверяет выбор токена и логарифмы вероятностей
десяти ведущих токенов llama.cpp в конце обеих фаз. Списки моделей
и длин промпта (`--model a.gguf b.gguf --pp 32 480 2048 --from-prompt`)
позволяют проверить все сочетания с генерацией после полного промпта.
Поле `passed_models` показывает, сколько наборов весов прошли на всех
длинах. В `misses` перечислены причины каждого промаха. По умолчанию нужен GPU.
Для отдельного сравнения на CPU задайте `--cpu-threads N`. Флаг
`--interleave-rounds` чередует движки на каждом раунде и требует памяти
для двух загруженных моделей.
[Подготовка моделей и команды запуска](docs/bench-vs-llama-remote.md).

## Откуда берутся числа

- **Веса** - размер файла GGUF на диске. Это честный footprint на выбранной
  квантизации, в отличие от оценки по числу параметров.
- **Слои, ширина, KV-головы** - из заголовка GGUF, а не из таблицы.
- **Пропускная способность памяти** - из пресета (`allpaka presets`),
  умноженная на `bandwidth_efficiency` (по умолчанию 0.7, столько реально
  выдают ядра llama.cpp). Пресеты - это паспортные цифры вендора,
  переопределяйте их измерениями.
- **Сеть** - только измерение, пресетов нет намеренно. Неизмеренный стык
  блокирует разрез через него, а не подставляет оптимистичную догадку. Общий
  fallback задаётся секцией `[link]`, если он вам нужен.

## План развития

Все открытые задачи, рефакторинги и точки оптимизации сведены в один файл —
[docs/roadmap.md](docs/roadmap.md).
