# Разбор ошибок и различий

Метрики обоих методов — на одних 30 вопросах (`questions.json`), корпусе `omp.sh/docs @ 3766207` и модели `intfloat/multilingual-e5-small`. В разборах ниже — эталон, выдача обоих методов (top-5), причина и возможное улучшение.

## Сводно выбранные вопросы

| # | ID | Тип | Эталон (`gold`) | Baseline rank | Structure-aware rank | Суть |
|---|---|---|---|---|---|---|
| 1 | L06 | local | `headless#choose-an-output-mode/text` | нет в top-10 (RR=0) | 1 | Baseline потерял раздел из-за склейки чанка с соседним разделом; structural сохранил чанк внутри раздела и путь заголовков |
| 2 | H04 | hierarchical | `providers#openai`, `providers#openai/azure-openai` | нет в top-10 (RR=0) | 1 (`providers#openai`), 3 (`azure-openai`) | Baseline нашёл только `providers#openai/chatgpt-subscription`; tree-агрегация подняла родителя и сохранила соседний подраздел |
| 3 | X01 | cross-reference | `secrets#which-credential-wins` | 2 | 8 | Отрицательный случай: размытие z-скоров по длинным секциям опустило эталон |
| 4 | H05 | hierarchical | `usage#change-speed-with-fast-ultrafast-and-slow`, `.../anthropic-slow-mode` | 4 | 1 (`anthropic-slow-mode`) | Деталь в подразделе; structural дал ей высокий скор, parent в top-5 |

## 1. L06 — baseline не нашёл раздел, которого не было в top-10

**Вопрос:** «In headless text output mode, what is printed to stdout, and what goes to stderr?»

**Эталон:** `headless#choose-an-output-mode/text` (единственный раздел).

**Baseline top-5:** `headless`, `headless#choose-an-output-mode`, `headless#choose-a-way-to-run-omp-without-the-ui`, `acp#for-people-building-an-acp-client`, `headless#give-omp-its-input`. Эталона в top-10 нет → `RR@10 = 0`.

**Structure-aware top-5:** `headless#choose-an-output-mode/text` (rank 1), `headless#choose-an-output-mode`, `headless#decide-what-omp-may-do-unattended`, `headless`, `headless#give-omp-its-input`.

**Причина:** fixed-size чанк baseline на странице `headless` пересекает границы нескольких разделов и привязывается по большинству слов к самому «общему» разделу (`headless` root или `choose-an-output-mode`), а текст режима `text` разрывается между чанками; полезных уникальных токенов у чанка с `stderr`/`--print-thoughts` меньше, чем у соседних. Structure-aware режет внутри `headless#choose-an-output-mode/text`, добавляет к чанку путь заголовков (`Headless / Choose an output mode / Text`) и даёт лучший z-скор.

**Возможное улучшение baseline:** увеличить перекрытие или уменьшить размер чанка; проверять это только на dev-наборе, не на итоговом.

## 2. H04 — hierarchical: baseline пропустил родителя и Azure-подраздел

**Вопрос:** «What are the OpenAI routes omp supports, and what must be configured for Azure OpenAI?»

**Эталон:** `providers#openai` (родитель), `providers#openai/azure-openai` (подраздел).

**Baseline top-5:** `providers#openai/chatgpt-subscription`, `custom-models#api-types`, `custom-models#add-a-custom-provider/add-a-key`, `roles`, `secrets#share-credentials-across-machines-omp-auth-broker`. Ни одного эталона в top-10 → `RR@10 = 0`.

**Structure-aware top-5:** `providers#openai` (rank 1), `custom-models#fix-compatibility-problems`, `providers#openai/azure-openai` (rank 3), `providers#connect-other-providers`, `providers#openai/chatgpt-subscription`.

**Причина:** таблица провайдеров в родителе разрывается baseline-чанками, и высоко ранжируются разделы про `apiKey`/custom-models; в structure-aware чанки родителя содержат путь заголовков, а агрегация учитывает сразу несколько чанков родителя (его скор 5.50 при z-скоровом агрегировании). Подраздел `azure-openai` сохранён отдельным чанком. `promote_parents` дополнительно поднял `providers#connect-other-providers` (условие ≥2 подразделов и ≥половины детей), но это не мешает.

**Возможное улучшение:** явное правило «не заменять родителем явно упомянутый в вопросе раздел» (в текущем коде не реализовано, т.к. запросы не содержат явных ID); это могло бы быть полезно для других вопросов.

## 3. X01 — cross-reference: structure-aware хуже baseline (rank 2 → 8)

**Вопрос:** «A provider is using the wrong key even though several credentials are configured. Which credential wins in omp, and what is the full precedence order?»

**Эталон:** `secrets#which-credential-wins`; `link_from`: `providers#troubleshooting` (ссылка на `#which-credential-wins`).

**Baseline top-5:** `providers#connect-other-providers/use-a-local-engine`, `secrets#which-credential-wins` (rank 2), `providers#connect-other-providers/sign-in-with-oauth-or-a-coding-plan`, `secrets`, `env#related`.

**Structure-aware top-5:** `headless#provide-credentials-in-ci`, `roles#configure-retry-fallback-chains`, `providers#connect-other-providers/use-an-api-key`, `secrets#share-credentials-across-machines-omp-auth-broker`, `rpc#know-when-a-prompt-is-done`. Эталон на rank 8; `promote_parents` его не поднял (родитель `secrets` не набрал нужного числа подразделов в top-15).

**Причина:** после per-query стандартизации скор эталона — 2.68 (один сильный чанк, `z≈2.68`), а верх таблицы занимают длинные разделы с несколькими высокими чанками: агрегация с весами 1/0.5/0.25/0.125 суммирует их и обходит одиночный, более точный чанк. Дополнительно `cross-reference`-вопрос не использовал знание самого графа ссылок: `link_from` и ссылка на `secrets#which-credential-wins` в ранжировании не участвуют.

**Возможное улучшение:**
1. Использовать `out_links` как сигнал: если вопрос/чанк ссылается на раздел, бустить целевой раздел (условная cross-reference expansion из лекции).
2. Проверить агрегацию без затухания по дополнительным чанкам (или с меньшим весом) на отдельном dev-наборе, а не на итоговом тесте.
3. Для cross-reference вопросов явно включать в gold путь источника ссылки / использовать page-level ссылку как канал кандидатов.

## 4. H05 — hierarchical: деталь в подразделе подняла структурный поиск

**Вопрос:** «What do `/fast`, `/ultrafast`, and `/slow` do, and how does `/slow` behave on a Claude subscription after the 5-hour limit is hit?»

**Эталон:** `usage#change-speed-with-fast-ultrafast-and-slow`, `usage#change-speed-with-fast-ultrafast-and-slow/anthropic-slow-mode`.

**Baseline top-5:** `usage#check-usage-limits-and-history`, `providers#anthropic/claude-subscription`, `usage`, `usage#change-speed-with-fast-ultrafast-and-slow` (rank 4), `prompt-templates#magic-keywords`. Подраздел `anthropic-slow-mode` в top-10 отсутствует.

**Structure-aware top-5:** `usage#change-speed-with-fast-ultrafast-and-slow/anthropic-slow-mode` (rank 1), `providers#anthropic/claude-subscription`, `using#switch-models-effort-and-one-shot-overrides`, `usage#troubleshooting`, `usage#change-speed-with-fast-ultrafast-and-slow` (rank 5).

**Причина:** детальный ответ про 5-часовой лимит и `providers.anthropic.slowMode` компактно лежит в подразделе; baseline-окно захватывает соседний текст и теряет уникальные токены, а structure-aware-чанк подраздела получает высокий z-скор и попадает в top-1.

**Возможное улучшение:** при небольшом числе вопросов добавить перефразированные запросы и проверить, что лидирует именно подраздел (а не только из-за точного совпадения `slowMode`).

## Замечания по воспроизводимости

- Вопросы, эталоны и параметры зафиксированы в репозитории до финального запуска; после первичного прогона с «сырым» cosine-суммированием (где E5 давал узкую полосу 0.77–0.91 и длинные разделы выигрывали по числу чанков) была добавлена per-query стандартизация скоров, при этом веса затухания и пороги подъёма не менялись. Никакие параметры по итоговым вопросам не подбирались.
- Полные выдачи обоих методов — `results/rankings.json`; агрегаты — `results/metrics.json`.
