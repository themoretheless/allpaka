# Nemotron 3 Nano 4B (`nemotron_h`) против llama.cpp · Apple M4 Max · 20 декабря 2026

Модель: `nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF`, файл
`NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf` (2,84 ГБ, sha256
`be5d9a656a51922f24f1f09a759cebb694e1f5d9728bf0ef9f8c972c5a0b5ef2`).
llama.cpp: Homebrew, сборка 13368 (`7b923e60a`), Metal.

## Что это за модель

42 блока по одному оператору: 21 Mamba2, 17 ReLU²-MLP и 4 блока внимания
(40 голов запроса на 8 голов KV по 128). Ширина 3136, поэтому K-кванты на
тензорах с такой строкой невозможны и файл смешанный: Q5_0 (1,48 ГиБ), Q4_K,
Q6_K, Q8_0, F32. RoPE нет. Словарь 131072, пре-токенизатор `pixtral`
(tekken), шаблон чата на ChatML.

Путь исполнения в allpaka: послойный. Проекции (`ssm_in`, `ssm_out`,
`ffn_up`, `ffn_down`, q/k/v/o) и внимание идут на GPU, свёртка и скан Mamba2
и ReLU² считаются на CPU. Пути целого токена для этой архитектуры
отклоняются.

## Сверка логитов: `allpaka verify --decode 32` против `llama-server -ngl 99`

| Промпт | Prefill, макс. расхождение top-10 | Decode, макс. расхождение (32 шага) | Argmax |
|---|---|---|---|
| `The capital of France is` | 0,0107 | 0,0229 | 32/32 |
| `The capital of France is Paris. The capital of Japan is` | 0,0108 | 0,0292 | 32/32 |
| `Write a short poem about the sea.` | 0,0009 | 0,0012 | 32/32 |
| `def fibonacci(n):` | 0,0053 | 0,0163 | 32/32 |
| смешанный текст на 935 токенов (проза, код, цифры, русский, японский) | 0,0016 | 0,0068 | 32/32 |

Допуск по умолчанию для модели глубже 32 слоёв: 0,4 на prefill и 0,9 на шаг
decode. На длинном промпте эталон проверен в обоих режимах: с кэшем префикса
и с пересчётом всего контекста (`ALLPAKA_VERIFY_NO_CACHE=1`, 8 шагов, 0,0257).

## Шаблон чата и токенизация

Эталон: `/apply-template` и `/tokenize` того же `llama-server`, 30 диалогов и
проб. Совпало 30 из 30 по идентификаторам токенов. Шаблон совпадает
полностью: BOS по `add_bos_token`, системный ход пишется всегда, прошлый
ответ ассистента идёт за пустым блоком `<think></think>`, затравка
`<think>\n`.

Текст режется перед слияниями по правилам, которые файл называет в
`tokenizer.ggml.pre` (здесь `pixtral`, то есть tekken), теми же, что у
llama.cpp: `"  Hello."` даёт `[1032, 45383, 1046]`, как эталон. До этого
движок резал только по пробельным границам, и 4 случая из 30 расходились на
пробелах подряд и отступах.

Отдельная сверка самого токенизатора с `llama-tokenize` той же сборки
(`--no-bos --no-parse-special --no-escape`): 16 проб, 58 336 токенов. Пробелы
подряд, отступы, табы, CRLF, кириллица, CJK, эмодзи, исходник на Rust,
`Cargo.lock`, bat-файл и две заметки из `docs/`. 13 проб совпали целиком, в
трёх расходятся только пользовательские токены, о них ниже. Срезы словарей
Nemotron и Qwen с эталонными идентификаторами лежат в модульных тестах
(`crates/allpaka-model/src/tokenizer/reference.rs`), им не нужны ни сеть, ни
файл модели.

Два отличия, о которых стоит знать:

- **Пользовательские токены в обычном тексте.** Шесть токенов словаря
  помечены как пользовательские: `<think>`, `<tool_call>`, `<tool_response>`
  и закрывающие к ним. llama.cpp узнаёт их одним токеном, даже когда разбор
  спецтокенов выключен. allpaka кодирует их как текст: шаблон вставляет
  такие токены по идентификатору, а в сообщении они остаются буквами.
  Расхождение видно только там, где эти строки набраны в тексте буквально.
- **Прошлые рассуждения.** Шаблон по умолчанию выбрасывает рассуждение из
  истории (`truncate_history_thinking`), и allpaka делает так же. Эта сборка
  llama.cpp без явного ключа рассуждение оставляет; с
  `chat_template_kwargs: {"truncate_history_thinking": true}` её вывод
  совпадает с нашим токен в токен.

Управляющие токены в тексте пользователя (`<|im_end|>`) allpaka тоже кодирует
как обычный текст, а `llama-server` при разборе промпта делает из них
спецтокены. Это намеренно.

## Скорость

`allpaka bench --engine` (prefill 480, decode 32) и `llama-bench -p 512 -n 128
-r 2 -ngl 99`, три раунда поочерёдно в одном окне, машина без других нагрузок.

| | allpaka | llama.cpp | отношение |
|---|---|---|---|
| prefill, ток/с | 755 / 759 / 677 | 1104 / 1113 / 1157 | около 68% |
| decode, ток/с | 59,6 / 57,9 / 61,6 | 91,2 / 90,4 / 92,4 | около 65% |

До распараллеливания скана Mamba2 было 120 и 30 ток/с. Сейчас в prefill
около половины времени уходит вне GPU (скан на CPU), а в decode каждый блок
обращается к GPU отдельно, по два раза и больше на токен. Обогнать llama.cpp
можно только ядрами скана и ReLU² на GPU.

`bench --engine` печатает обе скорости и завершается ошибкой `benchmark
invalid: incomplete GPU coverage`: он требует, чтобы каждый токен decode
прошёл путём целого токена, а у этой архитектуры его нет. Числа выше строки
с ошибкой настоящие.

## Запуск на Windows с RTX 5090

На CUDA модель не запускалась: проверено только, что ветка собирается
(`scripts/check-backends.sh`) и что для всех пяти типов весов файла есть
ядра `matvec`. Порядок первого запуска (PowerShell, из корня репозитория):

```powershell
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:PATH"
third_party\build_allpaka_ggml.bat
cargo build --release
```

```powershell
mkdir models\nemotron-3-nano-4b
curl.exe -L --fail -C - -o models\nemotron-3-nano-4b\NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF/resolve/main/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf
(Get-FileHash models\nemotron-3-nano-4b\NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf -Algorithm SHA256).Hash
```

Сверка с эталоном. Контекст задаётся явно: в файле записан 1 048 576, и без
`-c` сервер попробует выделить кэш под него.

```powershell
third_party\llama.cpp\build-cuda\bin\llama-server.exe -m models\nemotron-3-nano-4b\NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf --host 127.0.0.1 --port 8089 -c 8192 -ngl 99
```

Во втором окне:

```powershell
.\target\release\allpaka.exe verify --model models\nemotron-3-nano-4b\NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf --addr 127.0.0.1:8089 --decode 32
```

Чат. Имя модели на сервере равно имени файла без расширения, клиент по
умолчанию шлёт `qwen3`, поэтому имя передаётся явно. Сторонние клиенты
подключаются к тому же адресу по `/v1/chat/completions`.

```powershell
.\target\release\allpaka.exe serve --model models\nemotron-3-nano-4b\NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf --bind 127.0.0.1:8099
```

```powershell
.\target\release\allpaka.exe chat "What is the capital of Japan?" --model-name NVIDIA-Nemotron3-Nano-4B-Q4_K_M --max-tokens 400
```

Скорость:

```powershell
.\target\release\allpaka.exe bench --engine models\nemotron-3-nano-4b\NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf
third_party\llama.cpp\build-cuda\bin\llama-bench.exe -m models\nemotron-3-nano-4b\NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf -p 512 -n 128 -r 3 -ngl 99
```

Если `verify` на CUDA расходится, `$env:ALLPAKA_NO_GPU = "1"` переводит всё
на CPU: совпадение там при расхождении на GPU указывает на ядро, а не на
граф.

## Что осталось непроверенным

- Запуск на CUDA (см. выше).
- `nemotron_h_moe` здесь не рассматривается, он сверен отдельно:
  [Nemotron 3 Nano 30B-A3B](2026-12-22-verify-nemotron3-nano-30b-m4max.md).
- Nemotron Nano 9B v2 на настоящем файле: та же архитектура `nemotron_h`,
  но свой шаблон чата (`<SPECIAL_10/11/12>`), проверенный только по тексту
  шаблона.
