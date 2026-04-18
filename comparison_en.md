# Comparison: `ocrs` vs `pic-labeling`

## Purpose

Both are local image search/tagging tools, but with different philosophies:

- **`ocrs`** — an exploratory prototype focused on flexibility (multiple OCR backends, cross-platform support)
- **`pic-labeling`** — a research-backed, production-oriented local image search engine

---

## Architecture

| Aspect | `ocrs` | `pic-labeling` |
|---|---|---|
| Structure | 1 monolithic file (803 lines) | 2 focused scripts: `ingest.py` + `search.py` |
| Packaging | pip + `requirements.txt` | uv + `pyproject.toml` with CLI entry points |
| Python | 3.8+ | 3.11+ |
| Platform | Cross-platform | macOS 13+ only |

---

## OCR

| | `ocrs` | `pic-labeling` |
|---|---|---|
| Engines | EasyOCR (default), TrOCR, PaddleOCR | Apple Vision (primary) |
| Language support | 80+ languages (third-party ML models) | Native Neural Engine, zh-Hans + en-US |
| Chinese quality | PaddleOCR / EasyOCR | Apple Vision (better on-device accuracy, zero RAM overhead) |

---

## Embeddings & Search

| | `ocrs` | `pic-labeling` |
|---|---|---|
| CLIP model | OpenAI ViT-B/32 (~73% ImageNet zero-shot) | SigLIP2 SO400M (~84% ImageNet, multilingual) |
| CLIP usage | Zero-shot against 50 hardcoded categories | Open-ended semantic vector storage |
| Vector store | None (categories stored as JSON text in SQLite) | LanceDB (proper cosine similarity index) |
| FTS | SQLite FTS5, manually synced | SQLite FTS5, trigger-maintained + jieba tokenization for Chinese |
| Search modes | Keyword-only (FTS5 + category `LIKE`) | Hybrid RRF, vector-only, or FTS-only |
| Captioning | None | moondream2 0.5B (optional) |

---

## Strengths and Weaknesses

### `ocrs`

**Strengths:**
- Cross-platform (Linux / Windows / Mac)
- Flexible OCR backend selection (three engines)
- Simple codebase, easy to understand and modify

**Weaknesses:**
- No true semantic/vector search — categories locked to 50 hardcoded prompts
- No vector index; similarity search is not possible
- FTS without Chinese word segmentation degrades recall for CJK text
- Re-ingestion overwrites existing records instead of skipping already-processed files

### `pic-labeling`

**Strengths:**
- Proper hybrid search (Reciprocal Rank Fusion combining vector + keyword)
- Stronger CLIP model (SigLIP2 SO400M) with native multilingual support
- Correct Chinese FTS via jieba word segmentation
- True incremental ingestion (already-processed images are skipped)
- Batched writes (32 images per flush vs. one at a time)
- Documented architecture with model evaluation notes in `report.md`

**Weaknesses:**
- macOS 13+ only (Apple Vision framework dependency)
- Higher memory baseline (~7.1 GB vs ~2–3 GB for `ocrs`)
- More complex setup (uv, LanceDB, pyobjc)

---

## Bottom Line

`pic-labeling` is the more mature solution. It uses a stronger embedding model, maintains a proper vector index, handles Chinese text correctly with jieba segmentation, and fuses keyword and semantic search via Reciprocal Rank Fusion. `ocrs` is a solid cross-platform prototype with more OCR flexibility, but is limited to keyword-only search and a fixed set of categories.

If macOS is the target platform, `pic-labeling` delivers strictly better search quality. If cross-platform support or simplicity is a priority, `ocrs` has the advantage.
