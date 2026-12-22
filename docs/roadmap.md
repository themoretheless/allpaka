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

Сверено с рабочим деревом 22 декабря 2026 (поверх `27f6b69`).

---

## Что осталось — сводка

| Где делать | Пункты |
|---|---|
| Нужен Mac (Metal) | P4, P5, P6 (GPU capture), P7, P9 (Metal) |
| Нужен Windows + CUDA GPU | P8, P9 (CUDA), A5, D4 (runtime-проверка CUDA на `dense_forward`/MoE/embed), D7 (CUDA-профиль по GPU-счётчикам) |
| Нужна вторая машина | B1 (стенд Mac–PC) → B3 |
| Нужен x86_64 | P9 (скорость ядер AVX2 и F16C) |
| Нужен чекпоинт | A7 (MLX), P8 (Gemma 4) |
| Нужен доступ владельца к GitHub / решение | D1 (branch protection), D2 (регистрация раннеров), C2 (трей, хоткей, OCR/STT), C3 (доверие кэша) |

---

## Где мы сейчас (фактическая база, не задачи)

- **CUDA (RTX 5090):** Qwen3-32B Q4_K_M decode ~111% llama.cpp, prefill pp512
  ~108%, pp2048 ~103.5% (`docs/benchmarks/2026-11-10-allpaka-vs-llama-rtx5090.md`,
  `docs/benchmarks/2026-11-13-cuda-prefill-determinism-rtx5090.md`). В матрице с
  паритетом: Qwen3-32B, Qwen2.5-7B, Llama-3.1-8B, Gemma-3-12B (включая окно SWA
  за пределами 1024 токенов, `docs/benchmarks/2026-11-15-verify-gemma3-12b-rtx5090.md`).
- **Metal (M4 Max):** Qwen3.6-35B prefill 1.03× / decode 1.35×; Qwen3-30B
  prefill ~0.90× (+`MMID_NARROW`), GLM-Air decode ~0.86×, Qwen3-235B Q2_K_XL
  decode ~0.72× (`docs/benchmarks/allpaka-vs-llama-metal-status.md`). Перемер
  20–21 декабря на `b847562` этих отставаний не воспроизвёл: Qwen3-30B-A3B
  prefill 1,24× / decode 1,26×, Qwen3-235B prefill 1,02–1,09× / decode
  1,23–1,35× на занятой машине
  (`docs/benchmarks/2026-12-20-lagging-models-m4max.md`). Все 10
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
- **Десктоп и две машины:** `apps/studio` открывает Studio в отдельном окне
  WebKit/WebView2, координатор принимает клиентов по одноразовому приглашению
  (TLS, код сверки), команды Swarm ведут обсуждение и итог, `apps/model-manager`
  и `allpaka models` управляют загрузками и локальным запуском. Две независимые
  Studio с моками моделей проверяет `scripts/test-studio-pair.py`.
- **CI:** расширенный `.github/workflows/ci.yml` (`fmt`, `check-backends.sh`,
  `clippy -D warnings` + Windows CUDA cross-clippy, `cargo test --workspace`,
  `node --check` пяти веб-модулей, 66 UI-проверок Studio, 9 Python E2E-наборов
  и отдельная джоба `desktop` с тестами обоих desktop-приложений: 34 passed,
  3 ignored).
  Последний подтверждённый зелёный прогон в GitHub — `919a4cf`; текущая волна
  проверена локально 14 декабря 2026.

---

## Трек P — производительность движка

Для каждой модели, квантизации, длины контекста и каждого бэкенда (Metal
и CUDA) цель — **минимум 1,01× llama.cpp в prefill и 1,15× в decode**.
Отношение медиан токенов в секунду проверяем до округления
на одинаковых весах, устройстве и точности KV. Усреднять выигрыш по фазам
или моделям нельзя. Для закрытия нужны парные замеры на свободной машине
и проверка корректности. Отрицательный результат фиксирует оставшийся
разрыв. Исторические цифры выше служат исходной точкой.

### P4. Metal — GLM-Air

Эксперты доминируют (down ~33%, gate_up ~25%), shared expert добавляет Q5+Q8
трафик. Не замерены на холодной машине: `ALLPAKA_MV_ID` (по умолчанию ON),
`ALLPAKA_SHARED_STAGGER=1`, `ALLPAKA_MV_TG` ∈ {64, 128, 256}. Харнесс —
`scripts/glm-ab-stagger.sh`.

Выбрать более быстрый вариант `MV_ID` по парному A/B. Если после A/B
decode всё ещё ниже 1,15×, нужен Metal GPU capture одного
токена: эффективный GB/s indexed Q8_0 down `[4096×1408]` и Q4_K gate/up
`[1408×4096]` против `mul_mv_q8_0`/`mul_mv_q4_K` llama, плюс простой между
стадиями. Новых fuse-флагов до этих цифр не добавлять.

Для закрытия P4 нужен холодный A/B GLM с результатом ≥ 1,01× в prefill
и ≥ 1,15× в decode и артефактом в `docs/benchmarks/`.

### P5. Metal: 235B decode (`UD-Q2_K_XL`: `Q2_K` + `Q3_K` путь)

Векторизованный `matvec_q2_k_mv` уже в `main`, но сквозной парный замер 235B
(`docs/benchmarks/2026-11-30-metal-matrix-m4max.md`) показал `0.72×` llama на
decode (`18.3` vs `25.3 tok/s`), а `gpu_ffnbench` локализовал узкое место:
25.46 GiB экспертных `ffn_down` в `UD-Q2_K_XL` хранятся в `Q3_K`, и
`matvec_q3_k_mv` даёт лишь `169.8 GB/s` против `294.4 GB/s` у `Q4_K` (`0.58×`
по байтам). В новом ядре `matvec_q3_k_mv` одна SIMD-группа обрабатывает
четыре строки. Обе битовые плоскости загружаются парами 16-битных слов
с учётом 110-байтового шага блока. Три парные серии 21 декабря дали prefill
1,02–1,09× и decode 1,23–1,35× (decode выигран в 11 раундах из 12, prefill
в 9 из 12), но машина не была тихой ни в одной из них, а разброс prefill по
раундам большой (`docs/benchmarks/2026-12-20-lagging-models-m4max.md`).
Остался замер 235B на тихой машине.

Для закрытия P5 нужны prefill ≥ 1,01× и decode ≥ 1,15× llama.cpp на холодной
машине с парным артефактом в `docs/benchmarks/`.

### P6. Metal: остаток prefill на 30B (capture на тихой машине)

`ALLPAKA_PF_FQK` переведён в opt-in (`false` по умолчанию в
`crates/allpaka-backend/src/runtime.rs`), `MM_SANE=1` для `q6_k` (блок 210
байт) в `mmbench.rs` исправлен. Остаток in-graph на 8B/30B составлял ~8–9%
(`0.92×` и `0.91×` против llama.cpp). После обрезки последнего плотного слоя
до последнего тайла (`b847562`) Qwen3-30B-A3B на 709 токенах даёт prefill
1,235× и decode 1,264× при load average 5–7
(`docs/benchmarks/2026-12-20-lagging-models-m4max.md`); Qwen3-8B в том замере
не было. Осталось перемерить 8B, подтвердить 30B на тихой машине и, если
разрыв останется, снять GPU capture.

Для закрытия P6 нужно объяснить разрыв между полным графом и микробенчем
через GPU capture на тихой машине и достичь ≥ 1,01× в prefill и ≥ 1,15× в decode
для 8B и 30B.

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

Для закрытия P7 нужны свежие парные замеры на тихой машине с результатом
≥ 1,01× в prefill и ≥ 1,15× в decode в каждой ячейке матрицы и финальные отчёты вместо `*-pending.md`.

### P8. Новые модели в матрице

1. **Gemma 4 (`head_dim = 512`)** — добавить поддержку ядер внимания/RoPE для
   `head_dim = 512` и прогнать `allpaka verify` при появлении эталонного GGUF.
2. **MTP-35B на CUDA** — проверка greedy/verify паритета спекулятивного блока
   `nextn` против монолита.
3. **Nemotron-H (`nemotron_h`, `nemotron_h_moe`)** — гибрид Mamba2 / внимание /
   ReLU²-MLP и MoE (`Experimental`). На Metal все блоки токена или куска
   промпта, включая MoE, идут одним командным буфером
   (`gpu/metal/hybrid.rs`); CUDA и CPU считают послойно. Nemotron 3 Nano 4B
   проходит `allpaka verify --decode 32` на пяти промптах всеми тремя
   путями: слитым, послойным с проекциями на GPU (`ALLPAKA_NO_TOKENBUF=1`)
   и без GPU (argmax 160/160, 160/160 и 159/160, расхождение до 0,04, 0,03
   и 0,32). Парные замеры слитого пути на занятой машине: prefill 1,21× и
   1,23×, decode 1,34× и 1,42× по медианам, выиграны все 16 раундов в обеих
   фазах; послойный путь давал 68% и 65%
   (`docs/benchmarks/2026-12-20-verify-nemotron3-nano-4b-m4max.md`, там же
   порядок запуска на RTX 5090). Nemotron 3 Nano 30B-A3B
   (`nemotron_h_moe`) сверен на настоящем файле: argmax 161/165 (у llama.cpp
   между её CPU и Metal 160/165), но допуск по умолчанию проходят 3 промпта
   из 5 на слитом пути и 1 из 5 на послойном, как и у llama.cpp против самой
   себя. Причина проверена по блокам: шестой и седьмой эксперт различаются
   на тысячные, и два пути allpaka выбирают разные наборы в 3–13 блоках из
   23. Скорость 30B при load average 27–44: prefill 1,26× (8 раундов из 8),
   decode 1,06× (7 из 8). Прежние 1,36× в decode сняты при load average
   420–540 и, вероятно, завышены нагрузкой
   (`docs/benchmarks/2026-12-22-verify-nemotron3-nano-30b-m4max.md`).
   Осталось: прогон на CUDA; повтор парных замеров на свободной машине и
   decode 30B, которому до порога 1,15× не хватает около 9%; слитый проход на CUDA (ядра свёртки и скана
   Mamba2 и ReLU²), без которого порог P8 по скорости там недостижим;
   черновая голова MTP; выбор экспертов по группам
   (`expert_group_count > 1`). Плотный `nemotron` (Minitron, LayerNorm со
   смещением) не поддержан.
   Байтовый BPE режет текст по правилам из
   `tokenizer.ggml.pre` и вырезает из него токены типа user-defined
   (`<think>`, `<tool_call>`), как llama.cpp: идентификаторы совпали на 30
   эталонных диалогах из 30 и на 3865 пробах `llama-tokenize` по десяти
   файлам (Nemotron 3 Nano 4B и 30B, Qwen2.5-Coder 1.5B и 7B, Qwen3 1.7B,
   30B и 235B, Llama 3.2 3B, DeepSeek-R1-Distill-Llama-8B, SmolLM2 1.7B),
   из них 377 с такими токенами. Поправки типа по имени (концы генерации,
   fill-in-the-middle, harmony) сверены только векторами на искусственном
   словаре (`crates/allpaka-model/src/tokenizer/reference.rs`): локальные
   файлы их не задевают. Настоящих файлов DeepSeek V3, Hunyuan
   (`hunyuan-dense`, `joyai-llm` и `hy_v4` идут по правилам DeepSeek V3) и
   GLM для такой же сверки пока не было.

Для закрытия P8 каждая модель должна пройти `allpaka verify` или проверку
greedy-паритета и показать ≥ 1,01× в prefill и ≥ 1,15× в decode с парным артефактом.

### P9. Ускорение GPU и CPU

Статус изменений в `allpaka-backend` и `allpaka-model` на 22 декабря 2026 года.
Каждый бэкенд требует собственного замера на целевом устройстве.

1. **CUDA MoE и GDN**
   - `fuse_decode_eligible` (`crates/allpaka-backend/src/gpu/cuda/decode.rs`)
     сейчас отклоняет все модели с `TokenFfn::Moe` и `gdn`, откатывая их на
     послойный decode без CUDA Graph и без `decode_greedy_continue`.
   - В `gpu/cuda/ffn_grouped.rs` проекции и SwiGLU работают на устройстве
     с повторным использованием буферов. В режиме объединённого prefill
     GPU также группирует строки и складывает взвешенные выходы экспертов
     с остаточным потоком. CPU пока получает логиты роутера, выбирает
     экспертов и возвращает таблицу маршрутов. Осталось проверить этот
     путь на NVIDIA и замерить стоимость оставшихся передач.
2. **Metal и проверка нескольких токенов**
   В `gpu/metal/verify.rs` для голов размером 128 используется
   `qk_prep_batch`. При выборе `attend_mv` одно задание обрабатывает
   несколько позиций. Поддерживаемые плотные проекции распределяют строки
   по второй координате сетки, сохраняя порядок суммирования обычного
   decode. Короткие промпты отдельно используют блочные ядра.
   Автономную генерацию нескольких токенов поддерживают
   `decode_greedy_chain_checked` и `decode_greedy_chain_swa`.
3. **Квантованный и страничный KV-кэш (`Q8_0` / `PagedKv`):** `Feature::PagedKv`
   в `capability.rs` и хранение KV в `Q8_0` для сокращения трафика памяти на
   длинных контекстах и разделения физических страниц префикса между сессиями.
4. **Пакетные матричные операции на CPU**
   - В `quantmat/batched.rs` несколько токенов используют один блок
     весов. Для совместимых проекций `matmul_many_cpu` делит работу по
     выходным блокам и повторно использует `Q8Acts` с совпадающей схемой
     масштабов. В `quantmat/projection_tiles.rs` реализован путь SDOT
     для AArch64. Сквозное сравнение CPU требует одинакового числа
     потоков у обоих движков.
   - На `x86_64` `q8_acts::dot_i8` использует AVX2, а `ops::f16::{dot, axpy}`
     F16C и FMA; результат бит в бит равен скалярному (тесты
     `integer_dot_is_exact`, `vector_kernels_match_their_lane_order_bit_for_bit`).
     Осталось измерить скорость на настоящем x86_64 и решить, нужен ли
     отдельный путь AVX-VNNI.
5. **Холодный старт и накладные расходы рантайма:** дисковый кэш PTX/CUBIN для
   NVRTC (`cuda/runtime/device.rs`), пропуск повторного `cuCtxSetCurrent` в
   `cuda/pdl.rs` и предкомпиляция `kernels.metal`. Последняя экономит около 4 с,
   но только на первом запуске новой сборки: дальше работает кэш macOS
   (`docs/benchmarks/2026-12-22-cold-start-m4max.md`).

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

### A7. MLX-формат: гейтинговый прогон

`allpaka import-mlx` превращает каталог MLX в GGUF: коды до 4 бит переходят в `Q4_K`,
остальные в `Q8_0`, без разворачивания матриц в F32
(`docs/mlx-format-integration.md`). Фикстуры проверяются в CI
(`crates/allpaka-model/tests/mlx_import.rs`), настоящий чекпоинт
`mlx-community/Qwen2.5-0.5B-Instruct-4bit` проходит `verify` против llama.cpp на трёх
путях (`docs/benchmarks/2026-12-23-mlx-import-m4max.md`). Осталось: гейтинговый прогон
`docs/benchmarks/2026-09-27-mlx-qwen-matrix/wait-then-run.sh` на Qwen3-30B-A3B 4 бита
(около 16 ГБ, на машине его нет) при тихой машине.

**DoD:** артефакт гейтингового прогона на Qwen3-30B-A3B.

---

## Трек B — распределённый инференс

### B1. Квалификация на двух машинах

Пул соединений gateway реализован: `serve_chat` держит один набор открытых
сокетов стадий между HTTP-запросами, `Pipeline::reset` (`Request::Reset`)
пересоздаёт сессию стадии без TCP-handshake и возвращает метаданные для
сверки, а при ошибке сокеты закрываются и происходит переподключение. Финальная
дельта стрима больше не падает на тексте, усечённом парсером
(`unseen_content`), включая пробелы вокруг `<tool_call>`.

Осталось: прогнать реальный разрез одной модели между Mac и PC по измеренному
линку (`pipeline-up` + `watch --manifest`).

**DoD:** одна модель разрезана между двумя физическими машинами; greedy-стрим
совпадает с монолитом; `predicted tok/s` по `allpaka.toml` против `measured` в
пределах заявленного допуска (с учётом p99 хопа); артефакт замера.

### B3. Спекуляция поверх разреза

**DoD:** спекуляция поверх B1 сохраняет бит-в-бит greedy-паритет и не ухудшает
отношение «разрез vs монолит» с артефактом замера.

---

## Трек C — Studio (`allpaka-chat`)

### C2. Системный трей, хоткей и локальные анализаторы медиа (опционально)

Окно `apps/studio` на WebKit/WebView2 собирается
(`scripts/build-studio.sh`, `apps/studio/packaging/macos/Info.plist`) и
запускает локальный сервер на свободном порту. Осталось:

1. Системный трей и глобальный хоткей окна.
2. Опциональный встроенный OCR / STT через локальный движок `allpaka` при
   отсутствии внешних утилит `tesseract` / `ffmpeg` / `whisper`.

**DoD:** окно с системным треем и глобальным хоткеем на macOS/Windows и/или
локальный fallback транскрибации с E2E-тестом без внешних CLI в `PATH`.

### C3. Кэш памяти (решение)

Замер из `docs/harness.md` даёт выигрыш, но меняет контракт, поэтому ждёт
решения, а не инструмента:

1. **Доверие метаданным в `VerifiedStore`:** ключ `(размер, mtime)` возвращает
   `memory_recall` остальные 2× (1.9–2.1× → 4.3×), но это смена инварианта
   целостности, который сейчас документирован в `storage.rs`.

**DoD:** либо замеренный выигрыш с сохранением инварианта и регрессионным тестом, либо явное решение
оставить как есть с числами в `docs/harness.md`.

---

## Трек D — корректность, безопасность и гигиена

### D1. Защита ветки `main` в GitHub

Ветка `main` в GitHub не защищена (`Branch not protected`, HTTP 404;
подтверждено 14.12.2026), хотя расширенный CI на `macos-latest` настроен и
последние прогоны зелёные. Токен владельца имеет admin, так что дело не в
доступе, а в решении: required checks меняют процесс прямых push в `main`.

**DoD:** в правилах ветки `main` на GitHub джоба `test` отмечена обязательной
(`required status checks`) перед слиянием.

### D2. Self-hosted GPU-раннеры (Metal и Windows/CUDA)

На облачном `macos-latest` GPU паравиртуализован и нет локальных весов моделей,
а Windows/CUDA проверяется в облаке только через cross-`clippy`.

**DoD:** зарегистрирован self-hosted Metal-раннер (и по возможности
Windows/CUDA-раннер), прогоняющий `cargo test --workspace -- --test-threads=1` и
GPU/serving smoke-тесты на реальных моделях.

### D4. Дефекты корректности GPU, гибридных моделей и памяти

Закрыты кодом в текущей волне: трекинг владельца в `CudaGpu::detach_mapping` и
`host_len` для `_owned_weights`, все 10 форматов (`Q2_K`/`Q3_K`/`Q5_0`/`BF16`) в
`cuda/kernels.rs::embed_row_f32*` с `embed_row_groups`, `shared_gate` в
`cuda/ffn_grouped.rs`, очистка/пиннинг `MTLResidencySet` в Metal, GDN
`attn_qkv.weight` / `has_attn_bias` / короткий `rope_sections` в `config.rs`,
`_span` в `decode.rs` / `moe.rs`, лимит глубины `skip_array` (`MAX_ARRAY_DEPTH`)
и `elements_checked` в `allpaka-gguf`, отказ на гибридных SSM в `Speculator` и
откат слотов в `MtpSpeculator`/`PromptLookupSpeculator`. Глобальное состояние
GPU и префилла закрыто: `GpuSessionGuard` (`model/mod.rs`)
удерживает общий `GPU_SESSION` на всю операцию модели и выставляет RoPE/gemm
текущей модели через `update_gpu_settings` (покрыто unit-тестами), а
`PrefillGuard` (`model/prefill.rs`) снимает префилл при любом выходе, включая
ошибку.

Осталось:

1. **Runtime-проверка CUDA на Windows + RTX 5090:** прогнать
   `tests/dense_forward.rs --features cuda`, `gpu_cuda_parity` (10 форматов
   эмбеддингов) и `shared_gate` MoE prefill на реальном GPU, включая гонку
   двух моделей за общий сеанс и прерывание префилла.

**DoD:** `cargo test --workspace --features cuda` проходит на CUDA-стенде,
включая параллельный запуск двух моделей и прерывание префилла.

### D7. Инструментовка фаз и `// SAFETY:`

Сделано: блок-деквантизаторы вынесены в `allpaka-dtype::dequant` (зависимость
`allpaka-backend -> allpaka-gguf` удалена), все 66 UI-тестов Studio работают
через общий `scripts/studio-ui-tests/harness.js`; `ExecutionPolicy`
используется в `ptc.rs` и `runtime/subagent.rs`; `memory::Budget` ограничивает
допуск `serve` (`/stats` перечисляет учитываемые и только отчётные арены);
`PhaseTrace` снимает фазы Metal-decode (`decode_profile.rs`), CPU-фазы идут
через `profile::span` в те же слоты `telemetry` и печатаются в `bench`/`verify`;
`ModelError` заменил `anyhow` в библиотечном API `allpaka-model`; прямые
unit-тесты добавлены в `mlx/container.rs`, `chat/{judge_runs,history,rag}.rs` и
`allpaka-model-hub`. `// SAFETY:` у всех `unsafe`-блоков `allpaka-backend`
(native, тесты, примеры и `cfg(windows)`+cuda) проставлен; линт
`clippy::undocumented_unsafe_blocks` включён в CI для backend (native и CUDA
cross-target). Осталось: CUDA-профиль по GPU-счётчикам (нужен стенд).

**DoD:** фазы CUDA видны в той же телеметрии, что и Metal, на CUDA-стенде;
каждый `unsafe` блок в `allpaka-backend` имеет `// SAFETY:` с инвариантом;
`check-backends.sh` и `clippy -D warnings` зелёные.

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
- **Таблица RoPE на GPU** вместо CPU: 0,03 % времени prefill и не больше 0,2 мкс
  на токен decode (`docs/benchmarks/2026-12-22-phase-profile-m4max.md`).
- **Кэширование `Vec<TokenLayer>` на сессию.** Вне GPU проходит 0–1 % времени
  prefill и decode, выигрывать нечего (тот же профиль).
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
