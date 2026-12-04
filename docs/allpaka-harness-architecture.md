# Архитектура Next-Gen Harness Allpaka (`H1`–`H7`)

Поверх полного паритета с `deepseek-ai/deepseek-harness` (`v0.2.3-alpha.3`, см. [deepseek-harness-parity.md](./deepseek-harness-parity.md)), Allpaka Studio реализует 7 инженерных преимуществ на нативном Rust без дополнительных внешних зависимостей:

## Подсистемы `H1`–`H7`

| Индекс | Возможность | Реализация в Rust | Чем превосходит аналоги |
|---|---|---|---|
| **H1** | **Параллельное выполнение read-only инструментов** | [`runtime/turn/tool_loop.rs`](../crates/allpaka-chat/src/runtime/turn/tool_loop.rs) | Безопасные чтение/поиск (`read_file`, `list_files`, `agentgrep`, `glob_files`, `lsp`, `repo_map`, `session_diff`, `web_search`) объединяются в пачки до 8 конкурентных операций с сохранением детерминированного порядка ответов и изоляцией мутаций |
| **H2** | **Многоязыковая структурная Repo Map с ранжированием** | [`repo_map.rs`](../crates/allpaka-chat/src/repo_map.rs) | Чистый Rust (7 языков: Rust, TS/JS, Python, Go, C/C++, Java/C#), кросс-файловое ранжирование символов, уважение `max_tokens`, исключение `data_dir` и симлинков; авто-инъекция `<repo-map>` при `auto_repo_map = true` |
| **H3** | **Песочная верификация и Pre-Completion Gate (`auto_verify`)** | [`verify.rs`](../crates/allpaka-chat/src/verify.rs), [`runtime/turn.rs`](../crates/allpaka-chat/src/runtime/turn.rs) | Авто-детект `Cargo.toml` / `package.json` / `go.mod` / `pyproject.toml` / `Makefile`, парсинг диагностик (`rustc`, TS, Python, Go), принудительный гейт в `auto_verify`: не даёт агенту завершить ход с неработающим кодом |
| **H4** | **Lossless Micro-Compaction** | [`compact.rs`](../crates/allpaka-chat/src/compact.rs) | При `micro_compact = true` сжимает старые крупные tool-ответы (> 1500 Б) вне последних 2 пользовательских ходов и 6 свежих tool-результатов в структурированный мета-дайджест только для окна модели, не теряя ни байта истории сессии |
| **H5** | **Stale-Read Guard, Fuzzy `edit_file` и Anti-Thrash** | [`ext.rs`](../crates/allpaka-chat/src/ext.rs), [`tools.rs`](../crates/allpaka-chat/src/tools.rs), [`progress.rs`](../crates/allpaka-chat/src/progress.rs) | `FileReadTracker` ловит внешние изменения файла с момента `read_file` (`E_STALE_READ`); `edit_file` допускает однозначный whitespace-толерантный линейный матч без угадывания на дублях; `FailureLoop::observe_file_hash` ловит осциллирующие правки (`A → B → A`) |
| **H6** | **Сводный Diff, Atomic Rollback и Architect/Editor** | [`patch.rs`](../crates/allpaka-chat/src/patch.rs), [`runtime/turn/model.rs`](../crates/allpaka-chat/src/runtime/turn/model.rs) | `session_diff` (`GET /api/sessions/:id/diff`), многошаговый откат `rollback_to` (`POST /api/sessions/:id/checkpoints/:cid/rollback`), а также dual-model маршрутизация (`editor_provider` / `editor_model`) для быстрых правок после планирования основной моделью |
| **H7** | **Engineering Scorecard** | [`harness_scorecard.rs`](../crates/allpaka-chat/src/harness_scorecard.rs) | Детерминированная метрика здоровья (`health_score`, 0..100), процент успеха инструментов, гистограмма `error_code`, экономия `micro_compact`, разбивка по моделям (Architect vs Editor) через `GET /api/sessions/:id/scorecard` и `GET /api/projects/:id/scorecard` без раскрытия текста сообщений |

## Сравнение с другими харнесами

| Возможность | DeepSeek-Harness | Claude Code / Codex / OpenCode / Aider | **Allpaka Studio** |
|---|---|---|---|
| Единый нативный бинарник | Node.js | Node.js / Rust / Python | **Pure Rust + Python PTC + Web UI + Python SDK** |
| Fail-closed OS Sandbox (`sandbox-exec` / `bwrap`) | Базовая | Разная степень (не везде fail-closed + `data_dir` защита) | **Fail-closed, блокировка `data_dir`, авто-допуск linked worktrees** |
| Параллельный read-only батчинг с барьером мутаций | Частично | В части систем | **До 8 конкурентных чтений с детерминированным порядком** |
| Структурная Repo Map + авто-инъекция | Нет | Только Aider (`ctags`/tree-sitter) | **Встроенный 7-языковой индексатор с кросс-файловым рангом** |
| Architect / Editor маршрутизация | Нет | Только Aider | **Встроенная (`editor_provider` / `editor_model` + fallback)** |
| Pre-Completion Verification Gate (`auto_verify`) | Только stop-hook | Хуки / ручной запуск | **Встроенный детерминированный гейт + парсер диагностик** |
| Harness² само-оптимизация по eval-датасетам | Нет | Нет | **Встроенный `harness_refine` + eval/judge/CI gates** |
| Параллельный Swarm (read-only волна + синтез + критик) | Только субагенты | Только субагенты | **Оба механизма: интерактивные субагенты + Swarm-волны** |
| Engineering Scorecard без утечек контента | Нет | Нет | **`H7` session & project scorecards + Web UI «Карта и Проверка»** |
