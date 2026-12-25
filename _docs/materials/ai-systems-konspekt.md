# Конспект: Архитектура и инженерия ИИ-систем

Исходник: [AI_Systems_Конспект.pdf](../sources/AI_Systems_Конспект.pdf) — 30 страниц, декабрь 2026, учебные материалы ИТМО по лекциям Вячеслава Шаламова. 8 лекций + карта понятий.

## 1. Anatomy of a Production AI System

- AI model / AI feature / AI application / AI platform: модель — вычислительный компонент, а не вся система.
- Архитектуры: монолит, модульный монолит, микросервисы, SOA, Hexagonal/Clean; layer (логическое деление) vs tier (физическое).
- Согласованность: sync RPC vs event-driven; CQRS, Event Sourcing, Saga, Transactional Outbox.
- Анатомия AI-приложения: User → Application → Identity → Knowledge retrieval → Context → Model → Validate / Tools → Response; Data, Evaluation, Observability, Security, Infrastructure.
- Вероятностное ядро: ошибки без исключений (HTTP 200 со старым правилом, prompt injection, двойной tool call и т.п.); нужны offline eval и online-оценка.
- Формы: AI-функция, AI workflow, агент, автономный агент. Для лабы достаточно детерминированного pipeline с готовой embedding-моделью.

## 2. Requirements and Evaluation-First Design

- Traceability: Goal → Business case → Requirements → Architecture decision → Delivery → Use → Measurement.
- FR / NFR / constraint; ASR; ADR; QAS (Source, Stimulus, Environment, Artifact, Response, Response Measure).
- Metric / SLI / SLO / SLA; error budget = (1 − SLO) × число событий или длительность окна; burn rate.
- Evaluation-First: требование → dataset → grader → threshold → gate; golden dataset (normal, edge, adversarial, no-answer); детерминированный grader, LLM-as-a-judge, human evaluation.
- Уровни метрик: business, product, model, data, service; guardrails; Парето-фронт.
- Оценка ответов: retrieval correctness, groundedness/faithfulness, correctness, citation accuracy, task success; claim support ratio.
- Для лабы: эталоны и конфигурации фиксировать до оценки, сравнивать на одинаковых вопросах, разбирать ошибки послойно.

## 3. Models as Software Components

- Модель: ŷ = fθ(x); AI / ML / DL / generative AI / foundation models / LLM — пересекающиеся категории.
- Задачи: regression, classification, forecasting, detection, segmentation, ASR, clustering, anomaly detection, embedding, ranking, generation, policy; классические и DL-семейства.
- Train / validation / test; checkpoint и его состав; форматы .pt/.ckpt, safetensors, ONNX, .cbm.
- Авторегрессионная LLM: P(t[n+1] | t[1], …, t[n]; θ); токен ≠ слово; context window (capacity / API limit / effective usable).
- API: messages → chat template → tokenizer → IDs → Transformer; structured output (JSON mode, JSON Schema, grammar/constrained decoding); tool calling; reasoning budget.
- Model adapter, model gateway, routing, fallback (fallback должен проходить собственные evals).
- Deployment: hosted API, managed endpoint, self-host, embedded/edge; лицензии open-weight.

## 4. LLM Inference Engineering

- Transformer, attention, prefill/decode; KV-cache: M_KV ≈ 2 × layers × KV_heads × head_dim × sequence_length × bytes (пример Scout: 192 KiB на токен BF16); MHA/GQA/MLA; PagedAttention; prefix caching.
- TTFT, ITL, TPOT, TPS, throughput, goodput; E2E ≈ TTFT + (N_out − 1) / TPS.
- GPU: VRAM, bandwidth, FLOPS; память весов ≈ параметры × бит / 8; квантизация; roofline.
- Scheduler: static/continuous batching, chunked prefill, max_num_seqs, max_num_batched_tokens, max_model_len.
- Параллельное размещение: data parallel, tensor parallel, pipeline parallel, disaggregated prefill/decode.
- Capacity planning: Little's law L = λW; open/closed loop, replay; реплики ≥ ceil(λ_peak / (проверенные req/s × допустимая доля мощности)).
- Экономика: RPM/TPM, self-host cost.

## 5. RAG и Context Engineering

- Параметрическая vs внешняя память; context engineering: Write, Select, Compress, Isolate.
- Длинный контекст: Lost in the Middle, Context Rot; стратегии работы с историей (вся история, окно, резюме, внешняя память).
- Два конвейера: INDEXING (Sources → Parsing → Document representation → Chunking & metadata → Embeddings → Index) и QUERY (Query → rewrite → Retrieval + ACL → reranking → Results → context assembly → LLM).
- Parsing: text extraction, layout, reading order, structure, enrich, validate; PyMuPDF/pdfplumber, OCR, Docling/MinerU/Unstructured; visual retrieval (ColPali/ColQwen).
- Модель документа: Document, Section (stable section_id, parent_id), Chunk.
- Chunking: fixed-size (C, O, шаг C − O), structure-aware, parent-child, semantic, contextual retrieval, late chunking.
- Эмбеддинги: cosine / L2; префиксы query:/passage: (E5); модели multilingual-e5-small, bge-m3 и др.
- BM25, hybrid search, RRF; candidate retrieval, reranking, query transformation.
- Structure-aware retrieval: retrieval unit — чанк, ranking unit — раздел; parent/sibling/cross-reference expansion; tree aggregation.
- Агрегация: S(section) = s1 + 0.5s2 + 0.25s3 + 0.125s4; подъём родителю при ≥2 подразделах и ≥половине детей: S(parent) = max(Si) + 0.3 × Σ остальных Sj; корень не поднимаем.
- Document tree vs knowledge graph; GraphRAG (Microsoft GraphRAG и др.).
- Авторский эксперимент: CMS Medicare гл. 15, 18F Handbook, USPTO MPEP гл. 2100; Strict MRR@10; таблица результатов по конфигурациям.
- Context assembly, атрибуция, ACL (проверять до передачи данных).
- Послойная оценка и метрики: Hit@k, Recall@k, Precision@k, RR@k, MRR@k, DCG@k, nDCG; для лабы 30+ вопросов (10/10/10), Hit@5 и MRR@10 на одинаковых условиях.

## 6. Vector Databases

- Exact NN: O(Nd); память ≈ N × d × bytes_per_component; ANN/HNSW (M, efConstruction, efSearch); IVF, PQ, OPQ, LSH, DiskANN, Annoy, ScaNN.
- Хранилища: pgvector, Weaviate, Qdrant, Milvus, Elasticsearch/OpenSearch, Vespa, FAISS, NumPy.
- Для лабы NumPy достаточно; структуру можно хранить в JSON; pgvector — опция.

## 7. Tools, MCP и надёжные интеграции

- Tool calling: User → model(messages, tools) → proposed tool call → validation & policy → handler/backend → tool result → model → response; tool_choice; streaming-аргументы.
- Контракт tool descriptor; проверки: JSON parse, схема, бизнес-инварианты, права; классы ошибок.
- MCP: host/client/server; tools/resources/prompts; stdio vs Streamable HTTP; когда MCP нужен, а когда хватает функции/HTTP.
- Безопасность: authentication / authorization / business policy / approval; confused deputy; tool poisoning; indirect prompt injection; approval prepare/preview/confirm/commit.
- HTTP: safe/idempotent, коды ответов, idempotency key; deadline, backoff с jitter, circuit breaker, durable jobs, outbox, saga.
- Observability: trace, audit. Для ДЗ по retrieval MCP и инструменты не нужны.

## 8. Agentic Software Engineering

- Agentic SWE vs agentic systems engineering; harness; цикл Task → inspect repo → plan → edit/test → inspect outcome → iterate → independent acceptance.
- Spec-driven: acceptance criteria, тест на критерий (red/green); репозиторий (AGENTS.md, docs/adr, docs/specs, контракты, Makefile, CI).
- Контекст, compaction, субагенты; Ralph loop; параллельные агенты и изоляция (git worktree, container, VM).
- Отказы и supply chain: slopsquatting, scope creep, подмена тестов; SWE-bench, Terminal-Bench, τ-bench; эффект на команду; cost per accepted change.
- Для лабы: автоматизировать можно, но разметка, фиксация конфигурации, независимые тесты и анализ результатов обязательны.

## 9. Карта понятий для повторения

- К поиску: corpus, parsing, chunking, embedding, dense retrieval, ranking unit, aggregation, baseline, structure-aware, ground truth, Hit@5, MRR@10.
- К полному RAG, но не обязательно к лабе: augmentation/generation, BM25/hybrid, reranking, query rewriting, LLM-карточки, GraphRAG, vector DB/ANN, tools/MCP, agent loop, ACL, gateway.
- Источники конспекта: L1, L2, L3, Inference, RAG (L6), Vector, Tools (L7), Agentic (L9-1).

## Что нужно для ДЗ1 из конспекта

- Лекции 2, 5, 6: evaluation-first, structure-aware retrieval и агрегация, метрики Hit@k/MRR@k, векторные БД (NumPy достаточно).
- Подробности задания: [ДЗ1: Structure-aware document search](../homework/hw1-structure-aware-search.md).
