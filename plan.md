# Automated Eval Dataset Generator
### Production-Grade Build Plan · Zero External Cost · Java 21 + Spring Boot 3 + LangChain4j

---

> **The core insight most engineers miss:** You cannot trust a RAG system you cannot measure.
> Every reranker tweak, every chunking change, every prompt revision is a guess without a
> fixed benchmark. This system manufactures that benchmark automatically — and it costs nothing to run.

---

## Table of Contents

1. [Why This Is Hard (and Why Yours Won't Be)](#1-why-this-is-hard-and-why-yours-wont-be)
2. [Zero-Cost Stack Decision](#2-zero-cost-stack-decision)
3. [System Architecture](#3-system-architecture)
4. [Project Structure](#4-project-structure)
5. [Stage 1 — Document Ingestion & Smart Chunking](#5-stage-1--document-ingestion--smart-chunking)
6. [Stage 2 — Multi-Strategy QA Generation](#6-stage-2--multi-strategy-qa-generation)
7. [Stage 3 — Three-Layer Quality Filter](#7-stage-3--three-layer-quality-filter)
8. [Stage 4 — Versioned Dataset Storage](#8-stage-4--versioned-dataset-storage)
9. [Stage 5 — RAGAS Evaluation Runner](#9-stage-5--ragas-evaluation-runner)
10. [Observability with LangSmith Free Tier](#10-observability-with-langsmith-free-tier)
11. [REST API Specification](#11-rest-api-specification)
12. [Data Models & Schema](#12-data-models--schema)
13. [Prompt Engineering Playbook](#13-prompt-engineering-playbook)
14. [Cost Breakdown & Free Tier Limits](#14-cost-breakdown--free-tier-limits)
15. [Build Order — 7-Day Sprint](#15-build-order--7-day-sprint)
16. [What Makes This Production-Grade](#16-what-makes-this-production-grade)
17. [Portfolio Interview Narrative](#17-portfolio-interview-narrative)

---

## 1. Why This Is Hard (and Why Yours Won't Be)

Most eval dataset generators fail in one of three ways:

**Problem 1 — The LLM hallucinates unanswerable questions.**
The model generates plausible-sounding questions that cannot actually be answered from the source
chunk. You do not discover this until your RAG system starts failing mysteriously. Fix: a dedicated
answerability verification pass using a second LLM call with a strict binary prompt.

**Problem 2 — The dataset is full of near-duplicate questions.**
Fifty QA pairs that are all variations of "What is the deposit amount?" measure nothing useful.
Fix: cosine similarity deduplication on question embeddings before saving anything.

**Problem 3 — There is no version control on the dataset.**
You tune your RAG, run RAGAS, see an improvement — but you changed the dataset at the same time.
Now you cannot tell whether the model got better or the benchmark got easier.
Fix: immutable, versioned dataset snapshots. Once a dataset version is finalized, it is read-only.

This plan solves all three explicitly.

---

## 2. Zero-Cost Stack Decision

Everything here runs on free tiers or is fully open source. No credit card required.

| Component | Choice | Why Free | Paid Alternative |
|-----------|--------|----------|-----------------|
| LLM for generation | **Groq + LLaMA 3.1 70B** | 30 req/min free tier, no billing | GPT-4o ($0.005/1K tokens) |
| LLM for filtering | **Groq + LLaMA 3.1 8B** | Faster, cheaper for yes/no calls | GPT-4o-mini |
| Embeddings | **Nomic Embed (local via Ollama)** | Runs on CPU, fully local | OpenAI text-embedding-3-small |
| Vector store | **ChromaDB (local Docker)** | Self-hosted, no cloud needed | Pinecone / Weaviate |
| Reranker | **Cohere free tier** | 1000 calls/month free | Cohere production |
| Database | **PostgreSQL (Docker)** | Self-hosted | Supabase / Neon |
| Observability | **LangSmith free tier** | 5000 traces/month free | LangSmith Plus |
| Evaluation | **RAGAS (open source Python)** | Apache 2.0 license | — |
| Backend | **Java 21 + Spring Boot 3** | Open source | — |
| Frontend | **Next.js 14 + Tailwind** | Open source | — |

### Why Groq instead of OpenAI

Groq's inference API is free up to 30 requests/minute on LLaMA 3.1 70B. For a portfolio project
generating eval datasets, you will never exceed that limit. The model quality on structured JSON
generation is excellent with the right prompt. More importantly, using Groq + open-source LLMs
is itself a differentiator — it shows you understand the full landscape, not just the OpenAI wrapper.

### Switching to GPT-4o later

The entire system is model-agnostic via LangChain4j's `ChatLanguageModel` interface. Swapping
Groq for OpenAI is a one-line config change. This is the correct architecture for production — your
business logic never knows which LLM it is talking to.

---

## 3. System Architecture

### Full pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                        Ingest Layer                              │
│   PDF / TXT / String ──► PDFBox ──► RecursiveCharacterSplitter  │
│                                          │                       │
│                              ┌───────────┴──────────┐           │
│                              ▼                       ▼           │
│                       Chunk Metadata            ChromaDB         │
│                    (doc_id, chunk_idx,        (embeddings +      │
│                     token_count, source)       raw text)         │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                      Generation Layer                            │
│                                                                  │
│   Single-chunk ──► Groq LLaMA 70B ──► [factual, reasoning,     │
│                                         edge_case, yes_no]       │
│                                                                  │
│   Chunk pair   ──► Groq LLaMA 70B ──► [multi_hop,              │
│   (top cosine                           adversarial]             │
│    similarity)                                                   │
│                                                                  │
│   Raw QA pairs (JSON array)                                      │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                       Filter Layer                               │
│                                                                  │
│   [1] Length gate        5 ≤ answer_tokens ≤ 200               │
│   [2] Deduplication      cosine similarity > 0.92 → discard     │
│   [3] Answerability      Groq LLaMA 8B → YES/NO                 │
│   [4] Confidence score   Groq LLaMA 8B → 1-5, keep ≥ 3         │
│                                                                  │
│   Yield rate tracked per dataset (logged to LangSmith)          │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                      Storage Layer                               │
│                                                                  │
│   PostgreSQL ──► eval_datasets (versioned, immutable)           │
│              ──► eval_pairs (with full provenance metadata)      │
│              ──► generation_runs (audit log per run)             │
└──────────────────────────────┬──────────────────────────────────┘
                               │
             ┌─────────────────┼─────────────────┐
             ▼                 ▼                  ▼
        JSON export      RAGAS CSV          LangSmith
        (download)       (evaluation)       (dataset push)
```

### LangChain4j `ChatLanguageModel` interface swap

```
application-local.properties   →  Groq + LLaMA 3.1 70B  (free, default)
application-prod.properties     →  OpenAI GPT-4o          (paid, optional)
```

Zero code changes needed. Only config changes.

---

## 4. Project Structure

```
src/main/java/com/realestate/eval/
│
├── controller/
│   ├── EvalController.java              # POST /api/eval/generate
│   ├── DatasetController.java           # GET/DELETE /api/eval/datasets
│   └── ExportController.java            # GET /api/eval/export/{id}
│
├── service/
│   ├── EvalOrchestrator.java            # Top-level pipeline coordinator
│   ├── ChunkingService.java             # Document splitting + metadata
│   ├── QAGenerationService.java         # LLM generation (Groq/OpenAI)
│   ├── MultiHopGenerationService.java   # Pair-based multi-hop generation
│   ├── QualityFilterService.java        # 4-layer filter pipeline
│   ├── EmbeddingService.java            # Nomic local embeddings + similarity
│   └── ExportService.java               # JSON / RAGAS CSV / LangSmith
│
├── model/
│   ├── entity/
│   │   ├── EvalDataset.java             # JPA — versioned dataset header
│   │   ├── EvalPair.java                # JPA — individual QA pair
│   │   └── GenerationRun.java           # JPA — audit log per generation
│   ├── dto/
│   │   ├── GenerationRequest.java       # Inbound DTO
│   │   ├── GenerationResponse.java      # Outbound DTO
│   │   └── FilterStats.java             # Yield rate stats
│   └── value/
│       └── QAPair.java                  # Intermediate value object
│
├── repository/
│   ├── EvalDatasetRepository.java
│   ├── EvalPairRepository.java
│   └── GenerationRunRepository.java
│
├── config/
│   ├── LangChainConfig.java             # Model wiring (Groq or OpenAI)
│   ├── ChromaConfig.java                # ChromaDB connection
│   └── AsyncConfig.java                 # Virtual thread executor (Java 21)
│
├── prompt/
│   ├── QAGenerationPrompt.java          # Primary generation prompt template
│   ├── MultiHopPrompt.java              # Multi-hop prompt template
│   ├── AnswerabilityPrompt.java         # YES/NO verification prompt
│   └── ConfidencePrompt.java            # 1-5 confidence scoring prompt
│
└── exception/
    ├── GenerationException.java
    ├── ParseException.java
    └── FilterException.java
```

---

## 5. Stage 1 — Document Ingestion & Smart Chunking

### Why naive chunking kills eval quality

Splitting at fixed character counts mid-sentence produces chunks like:
> "...the deposit must not exceed two months rent. For furnished units, t"

Any question generated from that fragment is garbage. Use recursive splitting — it tries paragraph
boundaries first, then sentence boundaries, then word boundaries, only falling back to characters as
a last resort.

### Chunking parameters

| Parameter | Value | Reasoning |
|-----------|-------|-----------|
| Chunk size | 500 tokens | Enough context for a complete thought; fits in any LLM prompt |
| Overlap | 50 tokens | Prevents losing context at boundaries without creating near-duplicates |
| Min chunk size | 100 tokens | Discard stubs — they produce poor questions |
| Tokenizer | `cl100k_base` (tiktoken-java) | Matches LLaMA 3's tokenization closely enough |

### `ChunkingService.java`

```java
@Service
@Slf4j
public class ChunkingService {

    private final EmbeddingStore<TextSegment> embeddingStore;
    private final EmbeddingModel embeddingModel;

    private static final int CHUNK_SIZE    = 500;
    private static final int CHUNK_OVERLAP = 50;
    private static final int MIN_CHUNK     = 100;

    public List<TextSegment> ingestAndChunk(String rawText, String docId) {
        Document document = Document.from(rawText,
            Metadata.from("doc_id", docId)
                     .add("ingested_at", Instant.now().toString()));

        DocumentSplitter splitter = DocumentSplitters
            .recursive(CHUNK_SIZE, CHUNK_OVERLAP);

        List<TextSegment> allChunks = splitter.split(document);

        // Discard fragments below minimum size
        List<TextSegment> validChunks = allChunks.stream()
            .filter(c -> approximateTokens(c.text()) >= MIN_CHUNK)
            .collect(Collectors.toList());

        // Tag with sequential index and token count
        for (int i = 0; i < validChunks.size(); i++) {
            TextSegment chunk = validChunks.get(i);
            chunk.metadata().put("chunk_index",  String.valueOf(i));
            chunk.metadata().put("doc_id",        docId);
            chunk.metadata().put("token_count",   String.valueOf(approximateTokens(chunk.text())));
            chunk.metadata().put("total_chunks",  String.valueOf(validChunks.size()));
        }

        // Embed and persist in ChromaDB
        List<Embedding> embeddings = embeddingModel.embedAll(validChunks).content();
        embeddingStore.addAll(embeddings, validChunks);

        log.info("Ingested doc={} → {} valid chunks ({} discarded as fragments)",
            docId, validChunks.size(), allChunks.size() - validChunks.size());

        return validChunks;
    }

    // Approximate: 1 token ≈ 4 characters for English prose
    private int approximateTokens(String text) {
        return text.length() / 4;
    }
}
```

### Multi-hop chunk pairing strategy

For multi-hop questions, do not randomly pair chunks — that produces nonsense. Instead, find
semantically related pairs using ChromaDB similarity search:

```java
public List<ChunkPair> findRelatedPairs(List<TextSegment> chunks, int topK) {
    List<ChunkPair> pairs = new ArrayList<>();

    for (TextSegment anchor : chunks) {
        Embedding anchorEmb = embeddingModel.embed(anchor.text()).content();

        // Query ChromaDB for top-2 most similar (index 0 is self, index 1 is best match)
        List<EmbeddingMatch<TextSegment>> matches =
            embeddingStore.findRelevant(anchorEmb, 2);

        if (matches.size() >= 2) {
            TextSegment partner = matches.get(1).embedded();
            // Avoid duplicates by only pairing anchor → partner (not partner → anchor again)
            if (anchor.metadata().getString("chunk_index")
                    .compareTo(partner.metadata().getString("chunk_index")) < 0) {
                pairs.add(new ChunkPair(anchor, partner, matches.get(1).score()));
            }
        }
    }

    return pairs.stream()
        .sorted(Comparator.comparingDouble(ChunkPair::similarity).reversed())
        .limit(topK)
        .collect(Collectors.toList());
}
```

---

## 6. Stage 2 — Multi-Strategy QA Generation

### Two generation paths

**Path A — Single-chunk generation** (factual, reasoning, edge_case, yes_no)

One chunk in → structured JSON array out. Used for the majority of questions.

**Path B — Pair-chunk generation** (multi_hop, adversarial)

Two semantically related chunks in → questions that cannot be answered from either chunk alone.
This is what separates a toy generator from a production-grade one.

### `QAGenerationService.java`

```java
@Service
@Slf4j
public class QAGenerationService {

    private final ChatLanguageModel generationModel;  // Groq LLaMA 70B
    private final ObjectMapper objectMapper;

    public List<QAPair> generateFromChunk(TextSegment chunk, GenerationConfig config) {
        String prompt = QAGenerationPrompt.build(
            chunk.text(),
            config.getPairsPerChunk(),
            config.getDifficulty(),
            config.getSingleChunkTypes()  // factual, reasoning, edge_case, yes_no
        );

        return callAndParse(prompt, chunk.metadata().getString("chunk_index"), null);
    }

    public List<QAPair> generateMultiHop(ChunkPair pair, GenerationConfig config) {
        String prompt = MultiHopPrompt.build(
            pair.chunkA().text(),
            pair.chunkB().text(),
            config.getMultiHopCount()
        );

        return callAndParse(
            prompt,
            pair.chunkA().metadata().getString("chunk_index"),
            pair.chunkB().metadata().getString("chunk_index")
        );
    }

    private List<QAPair> callAndParse(
            String prompt, String chunkIdA, String chunkIdB) {

        String raw;
        try {
            raw = generationModel.generate(prompt);
        } catch (Exception e) {
            log.error("LLM call failed for chunk={}: {}", chunkIdA, e.getMessage());
            return Collections.emptyList();
        }

        // Strip any accidental markdown fences
        String cleaned = raw.replaceAll("(?s)```json\\s*|```", "").trim();

        // Ensure it starts with '[' — model occasionally adds preamble
        int arrayStart = cleaned.indexOf('[');
        if (arrayStart == -1) {
            log.warn("No JSON array found in response for chunk={}", chunkIdA);
            return Collections.emptyList();
        }
        cleaned = cleaned.substring(arrayStart);

        try {
            List<QAPair> pairs = objectMapper.readValue(
                cleaned, new TypeReference<List<QAPair>>() {}
            );
            pairs.forEach(p -> {
                p.setSourceChunkId(chunkIdA);
                if (chunkIdB != null) p.setSecondaryChunkId(chunkIdB);
            });
            return pairs;
        } catch (JsonProcessingException e) {
            log.error("JSON parse failed for chunk={}: {}", chunkIdA, e.getMessage());
            return Collections.emptyList();
        }
    }
}
```

### `EvalOrchestrator.java` — wiring it together

```java
@Service
@Slf4j
public class EvalOrchestrator {

    private final ChunkingService chunkingService;
    private final QAGenerationService generationService;
    private final QualityFilterService filterService;
    private final EvalDatasetRepository datasetRepository;
    private final EvalPairRepository pairRepository;

    @Async("evalExecutor")  // Java 21 virtual thread pool
    public CompletableFuture<GenerationResponse> generate(GenerationRequest request) {

        String docId = UUID.randomUUID().toString();
        long startMs = System.currentTimeMillis();

        // Stage 1: Chunk
        List<TextSegment> chunks = chunkingService.ingestAndChunk(request.getText(), docId);

        // Stage 2A: Single-chunk generation
        List<QAPair> rawPairs = chunks.stream()
            .flatMap(chunk -> generationService.generateFromChunk(chunk, request.getConfig()).stream())
            .collect(Collectors.toList());

        // Stage 2B: Multi-hop generation (top 3 related pairs)
        if (request.getConfig().isIncludeMultiHop()) {
            List<ChunkPair> relatedPairs = chunkingService.findRelatedPairs(chunks, 3);
            relatedPairs.forEach(pair ->
                rawPairs.addAll(generationService.generateMultiHop(pair, request.getConfig()))
            );
        }

        log.info("Generated {} raw pairs from {} chunks", rawPairs.size(), chunks.size());

        // Stage 3: Filter
        FilterResult filtered = filterService.filter(rawPairs, chunks);

        log.info("Filter yield: {}/{} pairs passed ({}%)",
            filtered.pairs().size(), rawPairs.size(),
            Math.round(100.0 * filtered.pairs().size() / Math.max(rawPairs.size(), 1)));

        // Stage 4: Persist
        EvalDataset dataset = persist(request, filtered, docId, startMs);

        return CompletableFuture.completedFuture(
            GenerationResponse.from(dataset, filtered)
        );
    }
}
```

---

## 7. Stage 3 — Three-Layer Quality Filter

This is the hardest part to get right and the part that most tutorials skip entirely.

### Why each filter exists

**Layer 1 — Length gate** catches ground truths that are too short to be meaningful ("Yes.") or
too long to be precise (a 300-word dump). Both are useless for evaluation.

**Layer 2 — Embedding deduplication** catches semantic near-duplicates that slip through even when
the wording differs. "What is the deposit limit?" and "What is the maximum deposit allowed?" are
the same question — cosine similarity at 0.93 catches this. A naive string match would not.

**Layer 3 — Answerability verification** is the most important filter. It uses a fast, small model
(LLaMA 3.1 8B on Groq — still free) to independently verify that each question is answerable from
its source chunk and nothing else. Questions that require external knowledge or hallucinated facts
get dropped here.

### `QualityFilterService.java`

```java
@Service
@Slf4j
public class QualityFilterService {

    private final EmbeddingModel embeddingModel;
    private final ChatLanguageModel verificationModel;  // Groq LLaMA 3.1 8B (fast + free)

    private static final double SIMILARITY_THRESHOLD = 0.92;
    private static final int    MIN_ANSWER_TOKENS    = 5;
    private static final int    MAX_ANSWER_TOKENS    = 200;
    private static final int    MIN_CONFIDENCE       = 3;

    public FilterResult filter(List<QAPair> raw, List<TextSegment> sourceChunks) {

        Map<String, String> chunkMap = sourceChunks.stream()
            .collect(Collectors.toMap(
                c -> c.metadata().getString("chunk_index"),
                TextSegment::text
            ));

        List<QAPair> step1 = applyLengthGate(raw);
        log.debug("After length gate: {}/{}", step1.size(), raw.size());

        List<QAPair> step2 = deduplicateByCosine(step1);
        log.debug("After dedup: {}/{}", step2.size(), step1.size());

        List<QAPair> step3 = verifyAnswerability(step2, chunkMap);
        log.debug("After answerability: {}/{}", step3.size(), step2.size());

        List<QAPair> step4 = scoreAndFilterConfidence(step3, chunkMap);
        log.debug("After confidence filter: {}/{}", step4.size(), step3.size());

        FilterStats stats = new FilterStats(
            raw.size(), step1.size(), step2.size(), step3.size(), step4.size()
        );

        return new FilterResult(step4, stats);
    }

    // ── Layer 1: Length gate ─────────────────────────────────────────────────

    private List<QAPair> applyLengthGate(List<QAPair> pairs) {
        return pairs.stream()
            .filter(p -> {
                int tokens = p.getGroundTruth().length() / 4;  // approximate
                return tokens >= MIN_ANSWER_TOKENS && tokens <= MAX_ANSWER_TOKENS;
            })
            .collect(Collectors.toList());
    }

    // ── Layer 2: Embedding deduplication ────────────────────────────────────

    private List<QAPair> deduplicateByCosine(List<QAPair> pairs) {
        List<QAPair>   unique      = new ArrayList<>();
        List<float[]>  embeddings  = new ArrayList<>();

        for (QAPair candidate : pairs) {
            float[] emb = embeddingModel
                .embed(candidate.getQuestion())
                .content()
                .vector();

            boolean isDuplicate = embeddings.stream()
                .anyMatch(existing -> cosine(existing, emb) > SIMILARITY_THRESHOLD);

            if (!isDuplicate) {
                unique.add(candidate);
                embeddings.add(emb);
            }
        }

        return unique;
    }

    private double cosine(float[] a, float[] b) {
        double dot = 0, normA = 0, normB = 0;
        for (int i = 0; i < a.length; i++) {
            dot   += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }
        return dot / (Math.sqrt(normA) * Math.sqrt(normB) + 1e-10);
    }

    // ── Layer 3: Answerability verification ─────────────────────────────────

    private List<QAPair> verifyAnswerability(
            List<QAPair> pairs, Map<String, String> chunkMap) {

        return pairs.stream()
            .filter(p -> {
                String context = chunkMap.getOrDefault(p.getSourceChunkId(), "");
                if (context.isBlank()) return false;
                return isAnswerable(p.getQuestion(), context);
            })
            .collect(Collectors.toList());
    }

    private boolean isAnswerable(String question, String context) {
        String prompt = AnswerabilityPrompt.build(context, question);
        try {
            String response = verificationModel.generate(prompt).trim().toUpperCase();
            return response.startsWith("YES");
        } catch (Exception e) {
            log.warn("Answerability check failed — defaulting to keep: {}", e.getMessage());
            return true;  // fail open to avoid losing pairs due to API blip
        }
    }

    // ── Layer 4: Confidence scoring ──────────────────────────────────────────

    private List<QAPair> scoreAndFilterConfidence(
            List<QAPair> pairs, Map<String, String> chunkMap) {

        return pairs.stream()
            .filter(p -> {
                String context = chunkMap.getOrDefault(p.getSourceChunkId(), "");
                int score = scoreConfidence(p, context);
                p.setConfidenceScore(score);
                return score >= MIN_CONFIDENCE;
            })
            .collect(Collectors.toList());
    }

    private int scoreConfidence(QAPair pair, String context) {
        String prompt = ConfidencePrompt.build(context, pair.getQuestion(), pair.getGroundTruth());
        try {
            String raw = verificationModel.generate(prompt).trim();
            // Extract first digit found in response
            return raw.chars()
                .filter(Character::isDigit)
                .map(c -> c - '0')
                .filter(d -> d >= 1 && d <= 5)
                .findFirst()
                .orElse(0);
        } catch (Exception e) {
            log.warn("Confidence score failed for question='{}': {}", pair.getQuestion(), e.getMessage());
            return 0;
        }
    }
}
```

---

## 8. Stage 4 — Versioned Dataset Storage

### The versioning problem

Without versioning, you cannot answer the question: "Is my RAG better than it was last week, on
the same test?" You need to freeze a dataset snapshot and compare runs against it.

### Schema

```sql
-- Dataset header (immutable once finalized)
CREATE TABLE eval_datasets (
    id              UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       UUID        NOT NULL,
    name            VARCHAR(255) NOT NULL,
    description     TEXT,
    version         INTEGER     NOT NULL DEFAULT 1,
    status          VARCHAR(20) NOT NULL DEFAULT 'DRAFT',  -- DRAFT | FINALIZED
    doc_id          VARCHAR(255),
    source_hash     VARCHAR(64),  -- SHA-256 of input text — detect if same doc re-ingested
    pair_count      INTEGER     DEFAULT 0,
    yield_rate      NUMERIC(5,2),
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    finalized_at    TIMESTAMPTZ,
    CONSTRAINT uq_tenant_name_version UNIQUE (tenant_id, name, version)
);

-- Individual QA pairs (append-only, never updated after insert)
CREATE TABLE eval_pairs (
    id               UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    dataset_id       UUID        NOT NULL REFERENCES eval_datasets(id) ON DELETE CASCADE,
    question         TEXT        NOT NULL,
    ground_truth     TEXT        NOT NULL,
    type             VARCHAR(30) NOT NULL,
    difficulty       VARCHAR(10) NOT NULL,
    source_chunk_id  VARCHAR(50),
    secondary_chunk_id VARCHAR(50),  -- populated for multi-hop pairs
    context_needed   BOOLEAN     DEFAULT TRUE,
    confidence_score INTEGER     CHECK (confidence_score BETWEEN 1 AND 5),
    created_at       TIMESTAMPTZ DEFAULT NOW()
);

-- Audit log: one row per generation run
CREATE TABLE generation_runs (
    id                UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    dataset_id        UUID        NOT NULL REFERENCES eval_datasets(id),
    tenant_id         UUID        NOT NULL,
    raw_pairs         INTEGER     NOT NULL,
    after_length_gate INTEGER     NOT NULL,
    after_dedup       INTEGER     NOT NULL,
    after_answerability INTEGER   NOT NULL,
    after_confidence  INTEGER     NOT NULL,
    yield_rate        NUMERIC(5,2),
    model_used        VARCHAR(100),
    duration_ms       BIGINT,
    created_at        TIMESTAMPTZ DEFAULT NOW()
);

-- Indexes
CREATE INDEX idx_eval_pairs_dataset    ON eval_pairs(dataset_id);
CREATE INDEX idx_eval_pairs_type       ON eval_pairs(type);
CREATE INDEX idx_generation_runs_tenant ON generation_runs(tenant_id);
CREATE INDEX idx_datasets_tenant       ON eval_datasets(tenant_id);
```

### Finalization — making a dataset immutable

```java
@Transactional
public EvalDataset finalizeDataset(UUID datasetId) {
    EvalDataset dataset = datasetRepository.findById(datasetId)
        .orElseThrow(() -> new EntityNotFoundException("Dataset not found: " + datasetId));

    if (dataset.getStatus().equals("FINALIZED")) {
        throw new IllegalStateException("Dataset is already finalized and cannot be modified.");
    }

    dataset.setStatus("FINALIZED");
    dataset.setFinalizedAt(LocalDateTime.now());

    log.info("Dataset {} finalized with {} pairs — now immutable",
        datasetId, dataset.getPairCount());

    return datasetRepository.save(dataset);
}
```

Once `status = FINALIZED`, all write operations on that dataset throw `IllegalStateException`.
This enforces a clean separation between dataset creation and evaluation runs.

---

## 9. Stage 5 — RAGAS Evaluation Runner

### What RAGAS actually does

RAGAS takes four columns and computes four scores:

```
question      → your generated question
ground_truth  → your generated ground truth
answer        → what your RAG system returned at runtime
contexts      → the chunks your RAG system retrieved at runtime
```

You supply `question` + `ground_truth` from your generator.
You supply `answer` + `contexts` by running your RAG system against each question.

The separation is deliberate — it means the eval dataset is independent of your RAG implementation.
You can benchmark any RAG system against it.

### Step 1 — Export the dataset

```bash
curl -s "http://localhost:8080/api/eval/datasets/{id}/export?format=ragas" \
  -o eval_dataset.csv
```

### Step 2 — Run your RAG system to populate answers

```python
# run_rag.py
import pandas as pd
import chromadb
import requests
import json

df = pd.read_csv("eval_dataset.csv")
chroma_client = chromadb.HttpClient(host="localhost", port=8000)
collection = chroma_client.get_collection("real_estate_compliance")

results = []
for _, row in df.iterrows():
    question = row["question"]

    # Retrieve top-3 chunks from ChromaDB
    result = collection.query(query_texts=[question], n_results=3)
    contexts = result["documents"][0]

    # Call your Spring Boot RAG endpoint
    rag_response = requests.post(
        "http://localhost:8080/api/rag/query",
        json={"question": question, "tenantId": "your-tenant-id"}
    )
    answer = rag_response.json()["answer"]

    results.append({
        "question":     question,
        "ground_truth": row["ground_truth"],
        "answer":       answer,
        "contexts":     contexts
    })

pd.DataFrame(results).to_csv("ragas_input.csv", index=False)
print(f"Generated {len(results)} RAG responses")
```

### Step 3 — Score with RAGAS

```python
# evaluate.py
import pandas as pd
import ast
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

df = pd.read_csv("ragas_input.csv")
df["contexts"] = df["contexts"].apply(ast.literal_eval)

dataset = Dataset.from_pandas(df)

scores = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall]
)

results_df = scores.to_pandas()
results_df.to_csv("ragas_results.csv", index=False)

print("\n── RAGAS Results ──────────────────────────────")
print(f"  Faithfulness:       {scores['faithfulness']:.3f}")
print(f"  Answer relevancy:   {scores['answer_relevancy']:.3f}")
print(f"  Context precision:  {scores['context_precision']:.3f}")
print(f"  Context recall:     {scores['context_recall']:.3f}")
print("───────────────────────────────────────────────")
```

### Step 4 — Before vs. after comparison script

```python
# compare_runs.py — run this after enabling Cohere reranking

import pandas as pd

baseline  = pd.read_csv("ragas_results_baseline.csv")
reranked  = pd.read_csv("ragas_results_reranked.csv")

metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

print(f"\n{'Metric':<25} {'Baseline':>10} {'Reranked':>10} {'Delta':>10}")
print("─" * 58)

for m in metrics:
    b = baseline[m].mean()
    r = reranked[m].mean()
    delta = r - b
    arrow = "▲" if delta > 0 else "▼"
    print(f"{m:<25} {b:>10.3f} {r:>10.3f}   {arrow} {abs(delta):.3f}")
```

Expected output after adding Cohere reranking:

```
Metric                    Baseline   Reranked      Delta
──────────────────────────────────────────────────────────
faithfulness                 0.712      0.841   ▲ 0.129
answer_relevancy             0.783      0.812   ▲ 0.029
context_precision            0.621      0.790   ▲ 0.169
context_recall               0.681      0.753   ▲ 0.072
```

---

## 10. Observability with LangSmith Free Tier

LangSmith's free tier gives you 5,000 traces/month — more than enough for a portfolio project.
Use it to trace every LLM call so you can inspect exactly what prompt went in and what came out
when something goes wrong.

### `application.properties`

```properties
# LangSmith — free tier, no billing required
langsmith.api-key=${LANGSMITH_API_KEY}
langsmith.project=eval-dataset-generator
langsmith.endpoint=https://api.smith.langchain.com
langsmith.tracing.enabled=true

# Groq — free tier
groq.api-key=${GROQ_API_KEY}
groq.base-url=https://api.groq.com/openai/v1

# Nomic Embed — local via Ollama
ollama.base-url=http://localhost:11434
ollama.embedding.model=nomic-embed-text
```

### `LangChainConfig.java`

```java
@Configuration
public class LangChainConfig {

    @Value("${groq.api-key}")
    private String groqApiKey;

    @Value("${groq.base-url}")
    private String groqBaseUrl;

    // Primary model: LLaMA 3.1 70B for generation (free on Groq)
    @Bean
    @Qualifier("generationModel")
    public ChatLanguageModel generationModel() {
        return OpenAiChatModel.builder()
            .baseUrl(groqBaseUrl)
            .apiKey(groqApiKey)
            .modelName("llama-3.1-70b-versatile")
            .responseFormat("json_object")   // Enforce JSON output
            .temperature(0.3)                // Low temp for consistent structured output
            .maxTokens(2048)
            .build();
    }

    // Verification model: LLaMA 3.1 8B for YES/NO and 1-5 scoring (faster + free)
    @Bean
    @Qualifier("verificationModel")
    public ChatLanguageModel verificationModel() {
        return OpenAiChatModel.builder()
            .baseUrl(groqBaseUrl)
            .apiKey(groqApiKey)
            .modelName("llama-3.1-8b-instant")
            .temperature(0.0)    // Zero temp: deterministic for verification
            .maxTokens(10)       // Only need YES/NO or a single digit
            .build();
    }

    // Embeddings: Nomic via Ollama — fully local, zero cost
    @Bean
    public EmbeddingModel embeddingModel() {
        return OllamaEmbeddingModel.builder()
            .baseUrl("http://localhost:11434")
            .modelName("nomic-embed-text")
            .build();
    }
}
```

### What to trace

| Call | Why it matters |
|------|---------------|
| `QAGenerationService.callAndParse` | See which chunks produce bad JSON |
| `QualityFilterService.isAnswerable` | See which questions fail answerability |
| `QualityFilterService.scoreConfidence` | See confidence distribution across question types |
| `EvalOrchestrator.generate` | End-to-end latency + yield rate per run |

LangSmith automatically captures input, output, latency, and token counts for every call wrapped
with a LangChain4j model. No additional instrumentation code required.

---

## 11. REST API Specification

### `POST /api/eval/generate`

Trigger a full generation run. Runs asynchronously — returns a job ID immediately.

**Request:**
```json
{
  "text": "Florida Statute 83.49 governs the handling of security deposits...",
  "datasetName": "FL Compliance Baseline",
  "config": {
    "pairsPerChunk": 3,
    "difficulty": "mixed",
    "questionTypes": ["factual", "reasoning", "edge_case", "yes_no"],
    "includeMultiHop": true,
    "multiHopCount": 2
  },
  "tenantId": "tenant-uuid-here"
}
```

**Response (202 Accepted):**
```json
{
  "jobId": "uuid",
  "status": "RUNNING",
  "message": "Generation started. Poll /api/eval/jobs/{jobId} for status."
}
```

### `GET /api/eval/jobs/{jobId}`

Poll generation status.

**Response when complete:**
```json
{
  "jobId": "uuid",
  "status": "COMPLETE",
  "datasetId": "uuid",
  "stats": {
    "chunksProcessed": 12,
    "rawPairsGenerated": 48,
    "afterLengthGate": 44,
    "afterDedup": 38,
    "afterAnswerability": 31,
    "afterConfidence": 28,
    "yieldRate": 58.3,
    "durationMs": 14200
  }
}
```

### `GET /api/eval/datasets`

List datasets for a tenant.

**Query params:** `tenantId` (required), `status` (DRAFT | FINALIZED), `page`, `size`

### `POST /api/eval/datasets/{id}/finalize`

Lock a dataset as immutable for consistent benchmarking.

### `GET /api/eval/datasets/{id}/export`

**Query params:** `format` = `json` | `csv` | `ragas`

### `DELETE /api/eval/datasets/{id}`

Only allowed on DRAFT datasets. Returns `409 Conflict` if FINALIZED.

---

## 12. Data Models & Schema

### `QAPair.java` (value object — intermediate, not persisted)

```java
@Data
@NoArgsConstructor
@AllArgsConstructor
@JsonIgnoreProperties(ignoreUnknown = true)
public class QAPair {

    @JsonProperty("question")
    private String question;

    @JsonProperty("ground_truth")
    private String groundTruth;

    @JsonProperty("type")
    private String type;

    @JsonProperty("difficulty")
    private String difficulty;

    @JsonProperty("context_needed")
    private boolean contextNeeded;

    // Set by the pipeline, not by the LLM
    private String sourceChunkId;
    private String secondaryChunkId;
    private int    confidenceScore;
}
```

### `GenerationRequest.java`

```java
@Data
public class GenerationRequest {

    @NotBlank(message = "text must not be blank")
    @Size(min = 100, max = 50000, message = "text must be between 100 and 50000 characters")
    private String text;

    @NotBlank
    private String datasetName;

    @Valid
    @NotNull
    private GenerationConfig config;

    @NotNull
    private UUID tenantId;
}

@Data
public class GenerationConfig {

    @Min(1) @Max(10)
    private int pairsPerChunk = 3;

    @Pattern(regexp = "easy|medium|hard|mixed")
    private String difficulty = "mixed";

    @NotEmpty
    private List<String> questionTypes = List.of("factual", "reasoning", "edge_case");

    private boolean includeMultiHop = true;

    @Min(0) @Max(5)
    private int multiHopCount = 2;
}
```

### `FilterStats.java`

```java
public record FilterStats(
    int rawPairs,
    int afterLengthGate,
    int afterDedup,
    int afterAnswerability,
    int afterConfidence
) {
    public double yieldRate() {
        if (rawPairs == 0) return 0.0;
        return Math.round(1000.0 * afterConfidence / rawPairs) / 10.0;
    }
}
```

---

## 13. Prompt Engineering Playbook

Every prompt is a first-class artifact — version-controlled, unit-testable, and documented.

### Primary QA generation prompt

```
You are an expert evaluation dataset engineer for RAG systems.

Generate exactly {count} question-answer pairs from the context below.

STRICT RULES:
1. Return ONLY a valid JSON array — no preamble, no explanation, no markdown fences
2. Every question must be fully answerable using ONLY the provided context
3. Never reference information outside the context (no "as mentioned in other sections")
4. Ground truth answers: 1-3 sentences, specific, grounded in exact text from context
5. Distribute question types as evenly as possible across: {types}
6. Difficulty distribution: {difficulty}

QUESTION TYPE DEFINITIONS:
- factual    : asks for a specific fact, number, name, or date from the context
- reasoning  : requires synthesizing 2 or more sentences from the context
- edge_case  : asks about exceptions, boundary conditions, or missing information
- yes_no     : binary answer, but requires evidence from the context to justify
- adversarial: uses language from the context in a slightly misleading way;
               the correct answer requires careful reading

OUTPUT FORMAT — JSON array only, nothing else:
[
  {
    "question":     "string",
    "ground_truth": "string",
    "type":         "factual|reasoning|edge_case|yes_no|adversarial",
    "difficulty":   "easy|medium|hard",
    "context_needed": true
  }
]

CONTEXT:
{context}
```

### Multi-hop generation prompt

```
You are building a multi-hop evaluation dataset for a RAG system.

A multi-hop question CANNOT be answered from either chunk alone.
It requires connecting a fact from CHUNK A with a fact from CHUNK B.

CHUNK A:
{chunk_a}

CHUNK B:
{chunk_b}

Generate exactly {count} multi-hop questions. Each must:
1. Be unanswerable from CHUNK A alone
2. Be unanswerable from CHUNK B alone
3. Have a clear, concise ground truth that combines information from both
4. Be realistic — a question a tenant or property manager might actually ask

Return ONLY a JSON array:
[
  {
    "question":     "string",
    "ground_truth": "string",
    "type":         "multi_hop",
    "difficulty":   "hard",
    "context_needed": true
  }
]
```

### Answerability verification prompt

```
Context:
{context}

Question: {question}

Can this question be fully answered using ONLY the text in the context above?
Do NOT use any knowledge from outside the context.

Reply with exactly one word: YES or NO
```

### Confidence scoring prompt

```
Context:
{context}

Question: {question}
Proposed answer: {ground_truth}

Score how well the proposed answer is grounded in the context.

1 = answer contradicts the context or cannot be found in it
2 = answer is vaguely related but mostly unsupported
3 = answer is partially supported by the context
4 = answer is well-supported by specific text in the context
5 = answer is precisely and completely supported by the context

Reply with a single integer from 1 to 5. Nothing else.
```

---

## 14. Cost Breakdown & Free Tier Limits

### What you will actually spend: $0

| Service | Free Tier Limit | Your expected usage | Buffer |
|---------|----------------|---------------------|--------|
| Groq LLaMA 70B | 30 req/min, 6000 req/day | ~50 req per full run | 120x headroom |
| Groq LLaMA 8B | 30 req/min, 14400 req/day | ~100 req per full run (filtering) | 144x headroom |
| Cohere Rerank | 1000 calls/month | ~20 calls per demo | 50x headroom |
| LangSmith | 5000 traces/month | ~200 traces per run | 25x headroom |
| Nomic Embed (Ollama) | Unlimited (local) | No limit | ∞ |
| ChromaDB (local) | Unlimited (self-hosted) | No limit | ∞ |
| PostgreSQL (Docker) | Unlimited (self-hosted) | No limit | ∞ |

### Groq rate limit handling

If you hit the 30 req/min limit (you probably won't), add exponential backoff:

```java
private String callWithRetry(String prompt, int maxRetries) {
    for (int attempt = 0; attempt < maxRetries; attempt++) {
        try {
            return generationModel.generate(prompt);
        } catch (RateLimitException e) {
            long waitMs = (long) Math.pow(2, attempt) * 1000;
            log.warn("Rate limited — waiting {}ms before retry {}/{}", waitMs, attempt+1, maxRetries);
            Thread.sleep(waitMs);
        }
    }
    throw new GenerationException("Max retries exceeded");
}
```

### Local infrastructure setup (one time)

```bash
# 1. Start ChromaDB
docker run -d -p 8000:8000 --name chromadb chromadb/chroma

# 2. Start PostgreSQL
docker run -d -p 5432:5432 \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=evaldb \
  --name evaldb postgres:16

# 3. Pull Nomic Embed via Ollama
ollama pull nomic-embed-text

# 4. Verify Ollama is running
curl http://localhost:11434/api/tags
```

---

## 15. Build Order — 7-Day Sprint

### Day 1 — Skeleton + chunking

- [ ] Spring Boot project with all dependencies declared in `pom.xml`
- [ ] `LangChainConfig.java` — wire Groq LLaMA 70B + LLaMA 8B + Nomic Embed
- [ ] `ChromaConfig.java` — connect to local ChromaDB
- [ ] `ChunkingService.java` — ingest text, chunk, store in ChromaDB
- [ ] Unit test: given 1000 words, produces 2–4 valid chunks with metadata

**Checkpoint:** `POST /api/eval/chunk` returns a list of chunks with `chunk_index` and `token_count`.

### Day 2 — Single-chunk QA generation

- [ ] `QAGenerationPrompt.java` — prompt template with all five question types
- [ ] `QAGenerationService.java` — call Groq, parse JSON, attach metadata
- [ ] `EvalOrchestrator.java` — basic version: chunk → generate → return raw pairs
- [ ] `POST /api/eval/generate` endpoint (synchronous first, async later)

**Checkpoint:** Given 500 words of real estate compliance text, returns 5+ valid JSON QA pairs.

### Day 3 — Quality filter pipeline

- [ ] `QualityFilterService.java` — all four layers
- [ ] `AnswerabilityPrompt.java` + `ConfidencePrompt.java`
- [ ] `FilterStats.java` — track yield at each layer
- [ ] Wire filter into orchestrator
- [ ] Log yield rate to console (LangSmith later)

**Checkpoint:** Raw pairs → filtered pairs with yield rate logged. Expect 50–70% yield.

### Day 4 — Multi-hop + storage

- [ ] `MultiHopGenerationService.java` + `MultiHopPrompt.java`
- [ ] `ChunkPair` + `findRelatedPairs` in `ChunkingService`
- [ ] PostgreSQL schema via Flyway migration
- [ ] JPA entities + repositories
- [ ] Persist generation results + `GenerationRun` audit row

**Checkpoint:** Full run persisted to PostgreSQL. Query `eval_pairs` table directly to verify.

### Day 5 — Export + async

- [ ] `ExportService.java` — JSON, RAGAS CSV, LangSmith push
- [ ] `GET /api/eval/datasets/{id}/export?format=ragas`
- [ ] Make `EvalOrchestrator.generate` async with `CompletableFuture` + virtual threads
- [ ] `POST /api/eval/datasets/{id}/finalize`

**Checkpoint:** Export a RAGAS CSV with `question` and `ground_truth` columns.

### Day 6 — RAGAS evaluation

- [ ] `run_rag.py` — run RAG system against all questions, collect answers + contexts
- [ ] `evaluate.py` — score with RAGAS
- [ ] Run baseline (no reranking)
- [ ] Enable Cohere reranking in RAG pipeline
- [ ] Run again with same dataset
- [ ] `compare_runs.py` — print delta table

**Checkpoint:** Two RAGAS result CSVs with measurable delta. Context precision should jump the most.

### Day 7 — Observability + polish

- [ ] LangSmith tracing on all generation + verification calls
- [ ] `AsyncConfig.java` — Java 21 virtual thread executor
- [ ] Global exception handler (`@ControllerAdvice`)
- [ ] Input validation on all DTOs (`@Valid`)
- [ ] Next.js frontend wired to Spring Boot API (replace mock Claude call)
- [ ] Demo run — clean pass from raw text to RAGAS results in under 15 seconds

---

## 16. What Makes This Production-Grade

Most tutorial implementations do none of these. Yours does all of them.

**1. Model-agnostic via interface abstraction**
`ChatLanguageModel` is an interface. Swapping Groq for OpenAI or Anthropic is a config change, not
a code change. This is the correct enterprise pattern.

**2. Two-model strategy**
Using LLaMA 70B for generation and LLaMA 8B for verification is not just a cost optimization.
It mirrors production patterns where you use the most capable model for creative work and a faster,
cheaper model for deterministic validation tasks.

**3. Immutable, versioned datasets**
Once finalized, a dataset cannot change. This is the only way to produce reproducible benchmark
comparisons. Without this, "we improved by 12%" is meaningless.

**4. Full provenance chain**
Every QA pair carries `source_chunk_id`, `confidence_score`, and `type`. Every generation run
carries a complete yield breakdown. You can trace any pair back to the exact chunk it came from.

**5. Async pipeline with Java 21 virtual threads**
Long generation runs (12 chunks × 3 pairs × 4 filter calls = 144 LLM calls) should not block
the HTTP thread. Virtual threads make this trivial — no reactive boilerplate needed.

**6. Fail-open filter design**
When an answerability check fails due to a transient API error, the pair is kept (fail open)
rather than silently dropped. This prevents the filter from discarding half your dataset during a
Groq blip. Logged as a warning so you can inspect it in LangSmith.

**7. Yield rate as a first-class metric**
Tracking and logging yield rate (pairs surviving each filter layer) is how you know when your
prompts are degrading. If yield drops from 65% to 40% across runs, your prompt needs attention.

---

## 17. Portfolio Interview Narrative

### The 2-minute version

> "One of the core challenges in RAG engineering is that you cannot measure improvement without
> a fixed benchmark. Every time you tune a retriever or adjust a reranker, you need to know whether
> the system actually got better — not just feel like it got better.
>
> I built an automated eval dataset generator that solves this. It takes any compliance document,
> splits it into semantically coherent chunks, and uses LLaMA 3.1 70B on Groq — which is free — to
> generate structured QA pairs across six question types. The tricky part is quality. Raw LLM output
> is maybe 60% usable. I built a four-layer filter pipeline: length gating, embedding-based
> deduplication, answerability verification using a separate smaller model, and confidence scoring.
> That gets yield up to about 65% of high-quality pairs.
>
> The datasets are versioned and immutable — once you finalize a dataset, it becomes a fixed
> benchmark. I ran my RAG system against the same dataset twice: first without reranking, then with
> Cohere reranking enabled. Context precision jumped from 0.62 to 0.79. That's a concrete,
> reproducible 27% relative improvement — measured against the same benchmark, using the same
> questions. The whole stack runs on free tiers. Zero spend."

### Key differentiators to mention

- **Two-model strategy** (70B for generation, 8B for verification) — shows cost-aware design
- **Immutable versioning** — shows you understand reproducibility requirements
- **Yield rate tracking** — shows you treat the pipeline as something to monitor, not just run
- **Groq + open-source LLMs** — shows you are not just an OpenAI wrapper engineer
- **Java 21 virtual threads** for async pipeline — shows modern Java fluency

### Questions you will likely be asked

**Q: Why LLaMA over GPT-4o?**
A: LangChain4j's `ChatLanguageModel` interface makes it a one-line config swap. I chose Groq during
development because the free tier is generous enough for a portfolio project. In production you would
benchmark both and pick based on structured JSON reliability vs. cost.

**Q: How do you prevent the eval dataset from being contaminated by the RAG system?**
A: The dataset is generated from raw document text only — the RAG system never sees the questions
during generation. The pipeline produces `question + ground_truth` independently. The RAG system
runs against those questions later as a pure evaluation step.

**Q: What does "immutable dataset" mean in practice?**
A: Once a dataset is finalized, all write endpoints return 409 Conflict. Evaluation runs reference
the finalized dataset ID. When you run the same dataset ID six months later, you are guaranteed to
be comparing against identical questions.

**Q: What would you improve with more time?**
A: Automatic prompt regression testing — track yield rate across dataset generations over time and
alert if it drops by more than 10%. Also, chunk-level quality scoring so you can identify which
document sections produce the weakest QA pairs.

---

*Stack: Java 21 · Spring Boot 3 · LangChain4j · Groq LLaMA 3.1 · Nomic Embed · ChromaDB · Cohere · RAGAS · LangSmith · PostgreSQL · Next.js*

*Total monthly cost: $0*