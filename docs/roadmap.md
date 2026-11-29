# Roadmap

Единственный план развития, рефакторинга и оптимизации `allpaka`. Сюда сведены
все оставшиеся задачи из прежних дорожных карт, рефакторинг-инвентаризаций и
аудитов оптимизации; отдельные плановые файлы (`docs/runtime-roadmap.md`,
`docs/refactor/PLAN.md`, `docs/refactor/INVENTORY.md`,
`docs/refactor/ARCHITECTURE.md`, `docs/code-review-2026-11-07.md`,
`docs/jcode-features.md`, `docs/research/chat-2026-09-21/capability-coverage.md`
и дублирующие секции «Next steps / Future work / Still open / Open gaps / Что
дальше» в остальных документах) удалены. Реализованное в план не переносится —
история в git.

Правила документа:

1. Строка без критерия готовности (**DoD**) не считается задачей.
2. Число без ссылки на артефакт не считается результатом.
3. Сделанный пункт удаляется из плана, а не помечается «done».

Сверено с деревом на `37f06e6`.

---

## Что осталось — сводка

| Где делать | Пункты |
|---|---|
| Везде (код, без спецжелеза) | A6 (частичный hit `PrefixCache`), A7 (рантайм-ядра MLX), B1 (пул TCP gateway), C1 (фоновый `persist` / кэш индексов / `VerifiedStore`), D3, D4 (глобальный `PrefillSessionGuard`), D5 (tree-kill / атомарность `webhook`+`credentials`), D7 (`ExecutionPolicy`/`Budget`/`ModelError`/unit-тесты) |
| Нужен Mac (Metal) | P4, P5, P6 (GPU capture), P7, P9 (Metal), D3 (замер A/B), D2 (Metal-раннер) |
| Нужен Windows + CUDA GPU | P8, P9 (CUDA), A5, D4 (runtime-проверка CUDA на `dense_forward`/MoE/embed), D2 (CUDA-раннер) |
| Нужна вторая машина | B1 (стенд Mac–PC) → B3 |
| Нужен доступ владельца к GitHub / решению | D1 (branch protection), D2 (регистрация раннеров), D6 (debug-пробы) |

---

## Где мы сейчас (фактическая база, не задачи)

- **CUDA (RTX 5090):** Qwen3-32B Q4_K_M decode ~111% llama.cpp, prefill pp512
  ~108%, pp2048 ~103.5% (`docs/benchmarks/2026-11-10-allpaka-vs-llama-rtx5090.md`,
  `docs/benchmarks/2026-11-13-cuda-prefill-determinism-rtx5090.md`). В матрице с
  паритетом: Qwen3-32B, Qwen2.5-7B, Llama-3.1-8B, Gemma-3-12B (включая окно SWA
  за пределами 1024 токенов, `docs/benchmarks/2026-11-15-verify-gemma3-12b-rtx5090.md`).
- **Metal (M4 Max):** Qwen3.6-35B prefill 1.03× / decode 1.35×; Qwen3-30B
  prefill ~0.90× (+`MMID_NARROW`), GLM-Air decode ~0.86×, Qwen3-235B Q2_K_XL
  decode ~0.72× (`docs/benchmarks/allpaka-vs-llama-metal-status.md`). Все 10
  форматов GGUF поддерживают GPU-эмбеддинги, `MM_PIPE` и `RopeStyle::Norm`.
- **Сервинг (`allpaka serve`):** изолированные и параллельные именованные
  сессии, отмена, дедлайны, backpressure, блочный `PrefixCache`, чередование до
  четырёх длинных запросов (`serve/interleave.rs`) и fused multi-session decode
  `Model::forward_multi` (`kernel_batching: true` для плотных моделей, ×2.05 на
  четырёх сессиях; `docs/serving.md`,
  `docs/benchmarks/2026-11-14-serve-two-long-7b-rtx5090.md`).
- **Распределённый движок:** бинарный TCP-протокол со стадиями по слоям,
  батчевый `forward_batch`, DP-планировщик `pipeline-plan`, `pipeline-up`,
  `watch --manifest` и loopback-регрессия `scripts/test-distributed.py`
  (`docs/distributed-execution.md`).
- **Studio (`allpaka-chat`):** мультипровайдерный чат с запасной маршрутизацией
  (`fallback`), серверный разбор `@путь[:START-END]`, извлечение документов
  (PDF/DOCX/XLSX/PPTX/ODF/HTML/URL), verified writes / checkpoints / `undo` /
  `git_diff`, PTY-терминалы, worktrees, Forge PR, Swarm и Agent Team DAG,
  паритет с `deepseek-ai/deepseek-harness` (`docs/deepseek-harness-parity.md`),
  наблюдаемость и онлайн-оценки (`docs/studio.md`,
  `docs/observability/opik-parity.md`).
- **CI:** расширенный `.github/workflows/ci.yml` (`fmt`, `check-backends.sh`,
  `clippy -D warnings` + Windows CUDA cross-clippy, `cargo test --workspace`,
  63 UI-проверки Studio и 8 Python E2E-наборов) зелёный на `macos-latest` (`919a4cf`).

---

## Трек P — производительность движка

### P4. Metal: GLM-Air decode ≥ llama

Эксперты доминируют (down ~33%, gate_up ~25%), shared expert добавляет Q5+Q8
трафик. Не замерены на холодной машине: `ALLPAKA_MV_ID` (по умолчанию ON),
`ALLPAKA_SHARED_STAGGER=1`, `ALLPAKA_MV_TG` ∈ {64, 128, 256}. Харнесс —
`scripts/glm-ab-stagger.sh`.

Правило: `MV_ID` остаётся ON только если холодный GLM decode ≥ llama, иначе
`ALLPAKA_MV_ID=0`. Если после A/B всё ещё <1.0× — Metal GPU capture одного
токена: эффективный GB/s indexed Q8_0 down `[4096×1408]` и Q4_K gate/up
`[1408×4096]` против `mul_mv_q8_0`/`mul_mv_q4_K` llama, плюс простой между
стадиями. Новых fuse-флагов до этих цифр не добавлять.

**DoD:** холодный A/B GLM decode ≥ 1.0× llama с артефактом в `docs/benchmarks/`,
либо задокументированный отрицательный результат с GPU capture.

### P5. Metal: 235B decode (`UD-Q2_K_XL`: `Q2_K` + `Q3_K` путь)

Векторизованный `matvec_q2_k_mv` уже в `main`, но сквозной парный замер 235B
(`docs/benchmarks/2026-11-30-metal-matrix-m4max.md`) показал `0.72×` llama на
decode (`18.3` vs `25.3 tok/s`), а `gpu_ffnbench` локализовал узкое место:
25.46 GiB экспертных `ffn_down` в `UD-Q2_K_XL` хранятся в `Q3_K`, и
`matvec_q3_k_mv` даёт лишь `169.8 GB/s` против `294.4 GB/s` у `Q4_K` (`0.58×`
по байтам). Нужно векторизовать `matvec_q3_k_mv` (пакетные чтения `qs`/`hmask`
и подбор `NR0`) и перемерить 235B на тихой машине.

**DoD:** decode ≥ 0.9× llama на холодной машине с парным артефактом в
`docs/benchmarks/`.

### P6. Metal: остаток prefill на 30B (capture на тихой машине)

`ALLPAKA_PF_FQK` переведён в opt-in (`false` по умолчанию в
`crates/allpaka-backend/src/runtime.rs`), `MM_SANE=1` для `q6_k` (блок 210
байт) в `mmbench.rs` исправлен. Остаток in-graph на 8B/30B составляет ~8–9%
(`0.92×` и `0.91×` против llama.cpp); осталось снять quiet-machine GPU capture.

**DoD:** разрыв in-graph vs microbench объяснён через GPU capture на тихой
машине и либо ≥ 1.0× pp, либо опубликованный отрицательный результат.

### P7. Перемеры на тихом Mac после смены дефолтов

На нагруженной машине снят парный срез `0.6B / 8B / 30B / 235B`
(`docs/benchmarks/2026-11-30-metal-matrix-m4max.md`), но для закрытия слотов
нужны прогоны при `GPU Utilization = 0%` и скачанные чекпоинты `35B` и `GLM`:
- `qwen35-35B`: `SWFUSE` стал opt-in 2026-09-26, цифры в
  `docs/benchmarks/qwen35-35b-m4-max-pending.md` сняты в старом fused-режиме
  (модель отсутствует в `~/.cache/allpaka/models/`).
- `GLM-4.5-Air`: перемер `docs/benchmarks/glm45-air-m4-max-pending.md` на
  холодной машине (`gpu_glm_mvbench` подтвердил `2.03×` выигрыш `MV_ID=on` на
  `idx gate/up ×8`: `263.3` vs `129.9 GB/s`, но сам 61 GiB GGUF нужно скачать).
- Парный перемер матрицы 0.6B/8B/30B против llama.cpp на полностью тихой машине
  (`scripts/quiet-round.sh`).

**DoD:** свежие парные артефакты на тихой машине; файлы `*-pending.md` заменены
финальными отчётами.

### P8. Новые модели в матрице

1. **Gemma 4 (`head_dim = 512`)** — добавить поддержку ядер внимания/RoPE для
   `head_dim = 512` и прогнать `allpaka verify` при появлении эталонного GGUF.
2. **MTP-35B на CUDA** — проверка greedy/verify паритета спекулятивного блока
   `nextn` против монолита.

**DoD:** каждая модель проходит `allpaka verify` / greedy-паритет и попадает в
матрицу с артефактом.

### P9. Оставшиеся высокоприоритетные точки ускорения GPU и CPU

Точки из глубокого аудита `allpaka-backend` и `allpaka-model`, которые ещё не
реализованы и не были опровергнуты замерами:

1. **CUDA MoE и GDN на GPU без проходов через CPU:**
   - `fuse_decode_eligible` (`crates/allpaka-backend/src/gpu/cuda/decode.rs`)
     сейчас отклоняет все модели с `TokenFfn::Moe` и `gdn`, откатывая их на
     послойный decode без CUDA Graph и без `decode_greedy_continue`.
   - `cuda::ffn_batch_grouped` (`gpu/cuda/ffn_grouped.rs`) и `cuda::ffn_batch`
     (`gpu/cuda/mod.rs`) скачивают активации/роутер на CPU, считают `swiglu` на
     CPU и вызывают `gpu.stream.alloc` трижды на каждый слой.
2. **Metal `encode_verify_tokens` (`m = 2..8`) для `hd == 128` и `Dense` FFN:**
   в `crates/allpaka-backend/src/gpu/metal/verify.rs` перевести циклы `0..m`
   поштучных `qk_prep`, `attend` и `TILE=1` `Dense` FFN на уже существующие
   батчевые `qk_prep_batch`, `attend_rows` и `TILE=m` (как уже сделано для
   `hd == 256`), а в `decode_greedy_continue` поддержать GDN и расчёт RoPE на
   GPU из `ROPE_INV_FREQ`.
3. **Квантованный и страничный KV-кэш (`Q8_0` / `PagedKv`):** `Feature::PagedKv`
   в `capability.rs` и хранение KV в `Q8_0` для сокращения трафика памяти на
   длинных контекстах и разделения физических страниц префикса между сессиями.
4. **CPU батчевый `QuantMat::matmul` (`m > 1`) и `x86_64` SIMD:**
   - перевести `QuantMat::matmul` при `m > 1` (`quantmat/mod.rs`) на
     предварительную квантизацию всех `m` строк в `Q8Acts` с обходом weight-outer
     вместо скалярного `row_dot` и распараллелить `matmul_many` по блокам строк
     на все потоки пула, а не `items.len()`;
   - добавить `AVX2`/`AVX-VNNI` в `q8_acts::dot_i8` и `F16C`+`FMA` в
     `ops::f16::{dot, axpy}` на `x86_64`.
5. **Холодный старт и накладные расходы рантайма:** дисковый кэш PTX/CUBIN для
   NVRTC (`cuda/runtime/device.rs`), пропуск повторного `cuCtxSetCurrent` в
   `cuda/pdl.rs`, предкомпиляция/ленивая сборка пайплайнов `kernels.metal`,
   zero-copy парсинг заголовка GGUF из `Mmap` и пропуск аллокации 300k строк
   словаря в `gguf::metadata::read` / `VisionCensus::read`, кэширование
   `Vec<TokenLayer>` на сессию/модель и ленивое выделение страниц `Region` без
   синхронного `alloc_zeroed` гигабайтных буферов.

**DoD (для каждого подпункта отдельно):** парный замер A B A B с выигрышем за
пределами шума (артефакт в `docs/benchmarks/`), бит-в-бит / greedy-паритет на
тестах `gpu_parity` и `decode_paths_agree`.

---

## Трек A — сервинг и форматы

### A5. Autotune: кандидаты, различимые на CUDA

Выбор профиля (`--workload latency|throughput|memory`) работает
(`docs/benchmarks/2026-11-14-autotune-workloads-rtx5090.md`), но переключает
только Metal-флаги, поэтому на CUDA все три профиля дают одинаковую скорость и
память.

**DoD:** среди кандидатов `autotune` есть параметры, реально меняющие CUDA-путь
(размер чанка prefill, повтор графа, бюджет кэша f16-весов, число потоков/варпов),
и выбор между `latency`, `throughput` и `memory` статистически отделим от шума с
артефактом.

### A6. Частичные попадания `PrefixCache` и замер длинного prefill

Промежуточные чанки prefill и `prewarm_prompt` переведены на
`forward_batch_hidden` (`serve/inference.rs`), а `session_bytes`
(`serve/memory.rs`) использует фактическое число активных attention/GDN-слоёв
(`Model::kv_layer_count` / `ssm_layer_count`). Осталось: в
`crates/allpaka-cli/src/serve/session.rs` (`exact_prefix_snapshot`) использовать
частичные совпадения префиксного дерева (`hit.matched_tokens < key.len()`),
чтобы общий системный промпт не пересчитывался с нуля при новом сообщении.

**DoD:** интеграционный тест частичного hit префикс-кэша в `serve`, точное
совпадение оценки `session_bytes` с фактической аллокацией `KvCache`+`SsmCache`
на гибридной модели и замер времени длинного prefill.

### A7. MLX-формат в рантайме (`MlxQ4`/`MlxQ8`)

Дефекты контейнера `.safetensors` и дублирующийся `enum GgmlType` в
`allpaka-mlx` устранены (`container.rs`, `ffi.rs`). Осталось: matmul/matvec
прямо по блокам `MlxQ4`/`MlxQ8` в `allpaka-backend`/`allpaka-model` (или
перепаковка при загрузке без полного декванта в F32) + гейтинговый прогон
`docs/benchmarks/2026-09-27-mlx-qwen-matrix/wait-then-run.sh` (при наличии
чекпоинта).

**DoD:** рабочий инференс MLX-чекпоинта в рантайме, артефакт гейтингового
прогона и CI-проверка на эталонной фикстуре.

---

## Трек B — распределённый инференс

### B1. Квалификация на двух машинах и постоянные соединения gateway

1. Удерживать пул открытых TCP-соединений стадий в `crates/allpaka-cli/src/pipeline.rs`
   (`serve_chat`) вместо переподключения и handshake на каждый HTTP-запрос,
   буферизовать запись фреймов в `BufWriter` и исправить срез `strip_prefix` при
   стриминге `<tool_call>` с пробелами.
2. Прогнать реальный разрез одной модели между Mac и PC по измеренному линку
   (`pipeline-up` + `watch --manifest`).

**DoD:** одна модель разрезана между двумя физическими машинами; greedy-стрим
совпадает с монолитом; `predicted tok/s` по `allpaka.toml` против `measured` в
пределах заявленного допуска (с учётом p99 хопа); артефакт замера.

### B3. Спекуляция поверх разреза

**DoD:** спекуляция поверх B1 сохраняет бит-в-бит greedy-паритет и не ухудшает
отношение «разрез vs монолит» с артефактом замера.

---

## Трек C — Studio (`allpaka-chat`)

### C1. Асинхронная запись сессий и индекс каталогов (без блокировки Tokio)

Конструирование тела запроса в `provider::body_with_effort` уже избавлено от
сериализации `images`/`swarm` в промежуточный `Value`, а `strict_json::parse`
работает в один проход через `Unique`. Осталось:
1. Вынести периодический `persist` во время стриминга (`runtime/turn/model.rs`)
   из-под `Mutex` сессии и с потока Tokio в фоновую очередь / `spawn_blocking`.
2. Кэшировать индекс сессий, правил `online_evaluation` и ревизий хранилищ
   (`evaluation`, `prompts`, `memory`) в памяти вместо полного чтения всех JSON
   и пересчёта SHA-256 при каждом `list()`, поиске `/api/history` и завершении
   трейса (`enqueue_trace`), а также убрать тройной `self.load` в `memory::save`.
3. Объединить дублирующийся код файловых хранилищ (`evaluation`, `prompts`,
   `memory`, `guardrail_policies`, `model_evaluators`, `online_sources`) в
   обобщённый `VerifiedStore<T>`.

**DoD:** ни один `sync_all()` / `fs::read_dir` не выполняется напрямую на
async-воркере Tokio во время стриминга ответа; тест производительности на
каталоге из ≥500 сессий/трейсов без квадратичной деградации; все 63 UI и 8
Python E2E-тестов зелёные.

### C2. Нативная десктопная оболочка и встроенные локальные анализаторы медиа (опционально)

Все серверные, агентные и веб-возможности Studio реализованы; внешними швами
(`automation_seams.rs`, `extract.rs`) остаются:

1. Легковесная десктопная обёртка (Tauri / WebView) поверх локального сервера
   Studio с системным треем и глобальным хоткеем.
2. Опциональный встроенный OCR / STT через локальный движок `allpaka` при
   отсутствии внешних утилит `tesseract` / `ffmpeg` / `whisper`.

**DoD:** собираемый десктопный бандл на macOS/Windows и/или локальный fallback
транскрибации с E2E-тестом без внешних CLI в `PATH`.

---

## Трек D — корректность, безопасность и гигиена

### D1. Защита ветки `main` в GitHub

Расширенный CI на `macos-latest` зелёный, но ветка `main` в GitHub всё ещё не
защищена (`Branch not protected`, HTTP 404).

**DoD:** в правилах ветки `main` на GitHub джоба `test` отмечена обязательной
(`required status checks`) перед слиянием.

### D2. Self-hosted GPU-раннеры (Metal и Windows/CUDA)

На облачном `macos-latest` GPU паравиртуализован и нет локальных весов моделей,
а Windows/CUDA проверяется в облаке только через cross-`clippy`.

**DoD:** зарегистрирован self-hosted Metal-раннер (и по возможности
Windows/CUDA-раннер), прогоняющий `cargo test --workspace -- --test-threads=1` и
GPU/serving smoke-тесты на реальных моделях.

### D3. Metal: декомпозиция `metal/decode.rs` (3 288 строк) на стадии

`crates/allpaka-backend/src/gpu/metal/decode.rs` насчитывает 3 288 строк и
дублирует послойное кодирование команд между `decode_token` и
`decode_greedy_continue` (плюс пересечение с `verify.rs`). Убрать аллокации
временных `Vec` в обёртке `memory_barrier_with_resources` (~200 аллокаций на
токен) и вынести единый послойный энкодер стадий.

**DoD:** `metal/decode.rs` разбит на читаемые стадии без дублирования цикла
слоёв, нулевые heap-аллокации на барьерах энкодера, парный замер A B A B на Mac
без регрессии за пределы шума и greedy-паритет.

### D4. Дефекты корректности GPU, гибридных моделей и памяти

Закрыты кодом в текущей волне: трекинг владельца в `CudaGpu::detach_mapping` и
`host_len` для `_owned_weights`, все 10 форматов (`Q2_K`/`Q3_K`/`Q5_0`/`BF16`) в
`cuda/kernels.rs::embed_row_f32*` с `embed_row_groups`, `shared_gate` в
`cuda/ffn_grouped.rs`, очистка/пиннинг `MTLResidencySet` в Metal, GDN
`attn_qkv.weight` / `has_attn_bias` / короткий `rope_sections` в `config.rs`,
`_span` в `decode.rs` / `moe.rs`, лимит глубины `skip_array` (`MAX_ARRAY_DEPTH`)
и `elements_checked` в `allpaka-gguf`, отказ на гибридных SSM в `Speculator` и
откат слотов в `MtpSpeculator`/`PromptLookupSpeculator`. Осталось:

1. **Глобальное состояние GPU и префилла при нескольких моделях/потоках:**
   `set_rope_inv_freq`, `set_rope_inv_freq_swa` и `set_quant_gemm` мутируют
   глобальные синглтоны GPU при загрузке второй модели (например, draft-модели в
   `Speculator` или `ModelRegistry`), а состояние префилла (`pf_x`, `pf_hs`,
   `pf_active`) отпускает `Mutex<Gpu>` между `prefill_begin` и `prefill_end` без
   RAII-гарда `PrefillSessionGuard`.
2. **Runtime-проверка CUDA на Windows + RTX 5090:** прогнать
   `tests/dense_forward.rs --features cuda`, `gpu_cuda_parity` (10 форматов
   эмбеддингов) и `shared_gate` MoE prefill на реальном GPU.

**DoD:** `PrefillSessionGuard` и per-model состояние RoPE/gemm покрыты тестами;
`cargo test --workspace --features cuda` проходит на CUDA-стенде.

### D5. Безопасность, процессы и гонки состояния

Закрыты кодом: замена `env::set_var("PATH", ...)` на `AddDllDirectory` /
`LoadLibraryExW` (`D5.1`), политика допуска HTTP + авторизация `/v1/launch`
(`access.rs`, `launch::schedule_known`), константное сравнение ключей в
`pipeline.rs` и `remote_worker.rs`, SSRF-валидация + ограниченный вывод дочерних
процессов (`run_bounded`) и атомарный `tools::write_verified` с сохранением
прав. Осталось:

1. **Группы процессов при таймауте (`process_group(0)` + `killpg`):** в
   `runtime/exec.rs` и `automation_seams.rs` принудительно убивать всю группу
   процессов при таймауте, чтобы внучатые процессы `/bin/sh -c` не зависали
   сиротами.
2. **Сериализованное обновление и секреты `webhook.rs` / `credentials.rs`, и
   оставшиеся `.lock().unwrap()`:** не хранить секреты вебхуков открытым
   текстом, убрать оставшиеся `.lock().unwrap()` в обработчиках Studio.

**DoD:** тесты на убийство дерева процессов по таймауту, конкурентные мутации
`webhooks`/`credentials` без потери записей.

### D6. Одноразовые debug-пробы

Переключатели декодирования (`cpu_attn`, `no_tokenbuf`, `no_argmax`,
`greedy_chain`) перенесены на `DecodeOptions` в `Session` (без `std::env::var`
на каждом токене), `ALLPAKA_PF_FQK` синхронизирован с `env_reference_is_current`,
а закоммиченные бинарники и `.pyc` из `docs/benchmarks/2026-09-*` удалены.
Осталось:

- Одноразовые debug-переключатели (`ALLPAKA_*_ZERO`, `ALLPAKA_ROWS_DEBUG`,
  `ALLPAKA_TOKENBUF_DEBUG`, `ALLPAKA_VERIFY_DEBUG`, `ALLPAKA_MEGA_DEBUG` и др.):
  по решению владельца либо зафиксировать вывод в `docs/` и удалить ветки из
  кода, либо оставить штатными в `docs/env-reference.md`.

### D7. Архитектурная чистота границ крейтов и тестов

Сделано: блок-деквантизаторы вынесены в `allpaka-dtype::dequant` (зависимость
`allpaka-backend -> allpaka-gguf` полностью удалена), все 63 UI-теста Studio
работают через общий `scripts/studio-ui-tests/harness.js`. Осталось:

1. Подключить либо удалить неиспользуемые пути `execution::ExecutionPolicy` и
   подключить `memory::Budget` / `telemetry::PhaseTrace` к аллокациям GPU-арен и
   CUDA/CPU стадиям; документировать оставшиеся `// SAFETY:` в `allpaka-backend`.
2. Довести типизированный `ModelError` в `allpaka-model` (вместо `anyhow` в
   библиотечном API) и enum-статусы в `observability/model.rs` и `judge_runs.rs`.
3. Добавить прямые unit-тесты в модули без `#[cfg(test)]`
   (`gguf/tensors.rs` уже покрыт; остались `mlx/container.rs`,
   `core/{cost,presets}.rs`, `chat/{judge_runs,plugins,history,rag}.rs`).

**DoD:** оставшиеся границы типов и тестовое покрытие закрыты без регрессий в
`check-backends.sh` и `clippy -D warnings`.

---

## Снято / не делать без новых данных

- **MTP-спекуляция в `serve`.** Бит-экзактна, но ~0.8× от plain (`docs/mtp.md`).
  Возврат только при удешевлении verify / one-buffer драфт-шага с DoD «≥ 1.15×
  plain».
- **Megakernel / `moe_ffn_mega`.** Межтредгрупповой busy-wait на `atomic_uint`
  вешал планировщик Metal и macOS. Возврат только на стадиях с барьерами
  энкодера и тестом, исключающим зависание GPU.
- **Опровергнутые на M4 Max переключатели Metal:** дефолтный `SWFUSE` (регрессия
  на 235B Q3_K), `DUAL_GW` (`DECODE_GUFUSE` / `ALLPAKA_DUAL`), `CFUSE`, `RFUSE`
  под `normflag`, `RTOPK`, `SHARED_TAIL`, `NR0 ≠ 2` для Q8, `Q8 K-split+shmem`,
  тайлы `mm64` / `mm_bn64` / `mmid_k64` и порт `kernel_mul_mm_id_q4_K` —
  зафиксированы в `docs/decode-opts.md` и `docs/moe-prefill.md`.
- **Tensor parallel** вместо pipeline и **сжатие активаций** между узлами.

---

## Сквозные инварианты

1. Любая цифра производительности имеет артефакт в `docs/benchmarks/` и
   воспроизводимую команду; каждый бенчмарк `allpaka` идёт парно со свежим
   прогоном `llama.cpp`.
2. Замер — парные/чередующиеся прогоны (`A B A B`); вывод из одного числа не
   принимается, шаг с замедлением горячего пути больше шума (±3% на тихой
   машине) не вливается.
3. Горячие пути правятся только с парным замером и greedy-паритетом.
4. Поведение, HTTP-контракты и форматы файлов не меняются без явного решения.
5. Перенос кода, правка логики и форматирование — разные коммиты; баг по
   дороге — отдельный коммит с тестом.
6. Отрицательный результат публикуется, а не забывается.
