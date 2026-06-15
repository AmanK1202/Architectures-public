# Sensitive Information Detection Skill — Implementation Plan

Build an agent skill that detects **PII**, **MNPI**, **CSI**, and **firm-specific proprietary information** from any document format (free text, PDF, DOCX, PPTX) — designed to plug into an LLM-based agent (GPT-5.2 caliber or lower).

---

## High-Level Architecture

```mermaid
graph TB
    subgraph Input Layer
        A[Free Text] --> D[Document Ingestion Service]
        B[PDF / DOCX / PPTX] --> D
        C[Scanned PDF / Image] --> D
    end

    subgraph Document Processing
        D --> E{Format Router}
        E -->|PDF text-based| F[PyMuPDF / pdfplumber]
        E -->|PDF scanned| G[OCR Engine - Tesseract]
        E -->|DOCX| H[python-docx]
        E -->|PPTX| I[python-pptx]
        E -->|Free text| J[Pass-through]
        F --> K[Normalized Text + Metadata]
        G --> K
        H --> K
        I --> K
        J --> K
    end

    subgraph Detection Pipeline
        K --> L["Layer 1: Deterministic Detection<br/>(Regex + Checksums + Deny-lists)"]
        L --> M["Layer 2: NER / ML Detection<br/>(spaCy / Transformers)"]
        M --> N["Layer 3: LLM Contextual Reasoning<br/>(GPT-5.2 / Claude)"]
    end

    subgraph Output
        N --> O[Unified Detection Report]
        O --> P[Agent Tool Response]
        O --> Q[Audit Log]
    end

    style L fill:#2d5016,stroke:#4ade80,color:#fff
    style M fill:#1e3a5f,stroke:#60a5fa,color:#fff
    style N fill:#5b1a5f,stroke:#c084fc,color:#fff
```

---

## Core Design Principles

1. **Layered Detection** — Fast deterministic checks first, expensive LLM reasoning last
2. **Format Agnostic** — A unified `DocumentParser` dispatches to the right extractor
3. **Extensible** — New entity types, recognizers, and document formats via plugin architecture
4. **Privacy-First** — All detection runs locally; sensitive text never leaves the deployment boundary
5. **Auditable** — Every detection event is logged with provenance, score, and reasoning
6. **Agent-Native** — Exposes a clean tool interface for the host agent (OpenAI function-calling schema)

---

## Open Questions

> [!IMPORTANT]
> **Q1: Deployment Model** — Will this run as:
> - **(a)** A Python library imported directly into the agent process?
> - **(b)** A standalone microservice (FastAPI) the agent calls via HTTP?
> - **(c)** Both (library + optional API wrapper)?
>
> **Recommendation**: Option **(c)** — build as a library first, with an optional FastAPI wrapper. This gives maximum flexibility.

> [!IMPORTANT]
> **Q2: LLM Access for Layer 3** — How will the skill call the LLM for contextual reasoning?
> - **(a)** Use the host agent's own LLM (the skill returns a prompt and the agent reasons over it)?
> - **(b)** The skill has its own LLM client (OpenAI/Azure endpoint)?
>
> **Recommendation**: Option **(a)** — the skill prepares structured prompts and the agent's own model performs the reasoning. This avoids double-billing and keeps the skill model-agnostic.

> [!IMPORTANT]
> **Q3: Scope of Initial Build** — Should we build:
> - **(a)** Full production system with all 4 categories + all document formats?
> - **(b)** MVP with PII + free text/PDF first, then iterate?
>
> **Recommendation**: Option **(a)** — build the full architecture now. The marginal cost of adding DOCX/PPTX parsing is low once the framework exists.

> [!WARNING]
> **Q4: MNPI/CSI Keyword Lists** — MNPI and CSI detection require domain-specific keyword lists and example data. Do you have:
> - Internal regulatory keyword dictionaries?
> - Labeled examples of MNPI/CSI documents for fine-tuning?
> - Specific regulatory frameworks to target (SEC Reg FD, 12 CFR 261, etc.)?
>
> For now, we'll ship with **sensible defaults** that can be customized via configuration.

> [!IMPORTANT]
> **Q5: Licensing** — PyMuPDF (fastest PDF parser) is **AGPL-3.0**, which requires open-sourcing derivative works. Should we:
> - **(a)** Use PyMuPDF (fastest, but AGPL)?
> - **(b)** Use pdfplumber (slower, but MIT licensed)?
>
> **Recommendation**: Option **(b)** — use `pdfplumber` for licensing safety. The speed difference is negligible for per-document analysis.

---

## Proposed Changes

### Component 1: Document Ingestion Layer

This layer makes the system **document-format agnostic**. A `DocumentParser` class auto-detects format and extracts text.

#### [NEW] [document_parser.py](file:///Users/amankumar/Projects/Futuristic_project/pii_detection/src/ingestion/document_parser.py)

**Responsibilities:**
- Auto-detect file type via MIME type / extension
- Dispatch to the correct extractor
- Return a unified `ParsedDocument` object with text, metadata, and page/slide structure
- Handle OCR fallback for scanned PDFs (text extraction yields < threshold characters)

```python
# Conceptual interface
class ParsedDocument:
    text: str                        # Full extracted text
    pages: list[PageContent]         # Per-page/slide text with positions
    metadata: DocumentMetadata       # Source file, format, page count, author, etc.
    format: DocumentFormat           # Enum: PDF, DOCX, PPTX, TEXT, IMAGE

class DocumentParser:
    def parse(self, source: str | bytes | Path, format_hint: str = None) -> ParsedDocument
    def parse_pdf(self, path: Path) -> ParsedDocument     # pdfplumber + OCR fallback
    def parse_docx(self, path: Path) -> ParsedDocument     # python-docx
    def parse_pptx(self, path: Path) -> ParsedDocument     # python-pptx
    def parse_text(self, text: str) -> ParsedDocument      # Pass-through wrapper
```

**Dependencies:**
| Package | Purpose | License |
|---|---|---|
| `pdfplumber` | PDF text + table extraction | MIT ✅ |
| `python-docx` | Word document parsing | MIT ✅ |
| `python-pptx` | PowerPoint parsing | MIT ✅ |
| `pytesseract` | OCR for scanned PDFs | Apache 2.0 ✅ |
| `Pillow` | Image processing for OCR | MIT-like ✅ |
| `python-magic` | MIME type detection | MIT ✅ |

---

### Component 2: Detection Engine (3-Layer Pipeline)

The core detection pipeline, built on **Microsoft Presidio** as the foundation with custom extensions.

#### [NEW] [detection_engine.py](file:///Users/amankumar/Projects/Futuristic_project/pii_detection/src/detection/detection_engine.py)

Orchestrates the 3-layer detection pipeline:

```python
class DetectionEngine:
    def __init__(self, config: DetectionConfig):
        self.layer1 = DeterministicDetector(config)    # Presidio + custom regex
        self.layer2 = NERDetector(config)              # spaCy / transformers
        self.layer3 = LLMContextAnalyzer(config)       # Prompt-based reasoning

    def detect(self, document: ParsedDocument) -> DetectionReport:
        # Layer 1: Fast deterministic scan
        findings = self.layer1.scan(document.text)

        # Layer 2: NER-based entity detection
        findings += self.layer2.scan(document.text)

        # Layer 3: LLM contextual reasoning (for MNPI/CSI/Proprietary)
        # Returns structured prompts for the host agent to evaluate
        llm_findings = self.layer3.analyze(document.text, findings)
        findings += llm_findings

        return DetectionReport(findings=findings, document=document)
```

---

#### Layer 1: Deterministic Detection (Presidio + Custom Recognizers)

#### [NEW] [deterministic_detector.py](file:///Users/amankumar/Projects/Futuristic_project/pii_detection/src/detection/layers/deterministic_detector.py)

Built on **Microsoft Presidio Analyzer** with custom recognizers added:

| Detector | Category | Method | What It Catches |
|---|---|---|---|
| Presidio built-in | PII | Regex + NER + checksums | SSN, credit card, email, phone, IBAN, names, locations |
| `MNPIKeywordRecognizer` | MNPI | Deny-list + regex + context | "pre-announcement", "draft 10-K", "acquisition target", "material event" |
| `CSIKeywordRecognizer` | CSI | Deny-list + regex + context | "CAMELS rating", "MRA", "MRIA", "examination report", "consent order" |
| `ProprietaryMarkerRecognizer` | Proprietary | Deny-list + regex | "CONFIDENTIAL", "PROPRIETARY", "INTERNAL ONLY", custom codenames |
| `FinancialDataRecognizer` | PII/MNPI | Regex + context | Account numbers, routing numbers, CUSIP/ISIN/SEDOL identifiers |

```python
class DeterministicDetector:
    def __init__(self, config):
        registry = RecognizerRegistry()
        registry.load_predefined_recognizers()        # All Presidio defaults
        registry.add_recognizer(MNPIKeywordRecognizer())
        registry.add_recognizer(CSIKeywordRecognizer())
        registry.add_recognizer(ProprietaryMarkerRecognizer(config.proprietary_keywords))
        registry.add_recognizer(FinancialDataRecognizer())
        self.analyzer = AnalyzerEngine(registry=registry)
```

#### [NEW] [custom_recognizers/](file:///Users/amankumar/Projects/Futuristic_project/pii_detection/src/detection/recognizers/)

Directory containing all custom Presidio recognizers:

- `mnpi_recognizer.py` — MNPI keyword patterns + context enhancement
- `csi_recognizer.py` — CSI/regulatory keyword patterns + context
- `proprietary_recognizer.py` — Configurable deny-lists + document labels
- `financial_data_recognizer.py` — CUSIP, ISIN, SEDOL, account numbers

---

#### Layer 2: NER / ML Detection

#### [NEW] [ner_detector.py](file:///Users/amankumar/Projects/Futuristic_project/pii_detection/src/detection/layers/ner_detector.py)

Uses spaCy transformer-based NER for unstructured entity extraction:

- **Model**: `en_core_web_trf` (transformer-based, high accuracy) or `en_core_web_lg` (lighter)
- **Entities**: PERSON, ORG, GPE, LOC, DATE, MONEY, FAC
- **Integration**: Results feed into Presidio's context-enhancement layer for score boosting

```python
class NERDetector:
    def __init__(self, config):
        self.nlp = spacy.load(config.spacy_model)  # en_core_web_trf

    def scan(self, text: str) -> list[DetectionFinding]:
        doc = self.nlp(text)
        findings = []
        for ent in doc.ents:
            findings.append(DetectionFinding(
                category="PII",
                entity_type=ent.label_,
                text=ent.text,
                start=ent.start_char,
                end=ent.end_char,
                confidence=0.85,
                detection_layer="NER"
            ))
        return findings
```

> [!NOTE]
> Presidio already integrates spaCy NER internally. Layer 2 can optionally add a **secondary NER pass** with a different model (e.g., DeBERTa-v3 fine-tuned for financial entities) to catch what spaCy misses. For MVP, Presidio's built-in NER is sufficient.

---

#### Layer 3: LLM Contextual Reasoning

#### [NEW] [llm_context_analyzer.py](file:///Users/amankumar/Projects/Futuristic_project/pii_detection/src/detection/layers/llm_context_analyzer.py)

This is where MNPI, CSI, and proprietary detection gets serious. The skill prepares **structured prompts** that the host agent's LLM evaluates.

**Design**: The skill does NOT call the LLM directly. Instead, it returns a `ContextAnalysisRequest` that the agent evaluates using its own model. This keeps the skill model-agnostic.

```python
class LLMContextAnalyzer:
    def analyze(self, text: str, existing_findings: list) -> ContextAnalysisRequest:
        """
        Returns a structured prompt for the host agent to evaluate.
        The agent calls its own LLM and returns structured findings.
        """
        return ContextAnalysisRequest(
            system_prompt=DETECTION_SYSTEM_PROMPT,
            user_prompt=self._build_analysis_prompt(text, existing_findings),
            response_schema=DetectionResponseSchema,
        )
```

**System prompt structure** (what the agent's LLM receives):

```
You are a compliance analyst specializing in sensitive information detection.
Analyze the following text for:

1. MNPI (Material Non-Public Information):
   - Unreleased financial results, earnings previews
   - Pending M&A, restructuring, or regulatory actions
   - Non-public board decisions or strategic plans
   - Any information that could affect a security's price if made public

2. CSI (Confidential Supervisory Information):
   - Examination reports, supervisory ratings (CAMELS)
   - MRAs/MRIAs, consent orders, supervisory letters
   - Internal regulatory findings or assessments
   - Communications with banking regulators

3. Proprietary Information:
   - Trade secrets, proprietary algorithms or processes
   - Non-public client lists, pricing strategies
   - Internal business strategies, unreleased product details
   - Competitive intelligence

For each finding, provide:
- category: "MNPI" | "CSI" | "PROPRIETARY"
- text_span: the exact text containing the sensitive information
- confidence: 0.0 to 1.0
- reasoning: brief explanation of why this is sensitive
- severity: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
- regulation: applicable regulation (if any)

Return findings as a JSON array. If no sensitive information is found, return [].
```

> [!TIP]
> **Why this design?** By having the skill produce prompts rather than call the LLM directly:
> - Works with ANY underlying model (GPT-5.2, GPT-4o, Claude, Llama, etc.)
> - No API key management inside the skill
> - The agent controls rate limiting, retries, and model selection
> - Easily testable — you can unit-test the prompt generation separately

---

### Component 3: Data Models & Schemas

#### [NEW] [models.py](file:///Users/amankumar/Projects/Futuristic_project/pii_detection/src/models.py)

Pydantic models for type safety and serialization:

```python
class DetectionFinding(BaseModel):
    category: Literal["PII", "MNPI", "CSI", "PROPRIETARY"]
    entity_type: str               # e.g., "SSN", "PERSON", "MNPI_EARNINGS", "CSI_CAMELS"
    text_span: str                 # The detected text
    start: int                     # Character offset start
    end: int                       # Character offset end
    confidence: float              # 0.0 to 1.0
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    detection_layer: str           # "DETERMINISTIC", "NER", "LLM"
    reasoning: str | None          # LLM explanation (Layer 3 only)
    regulation: str | None         # Applicable regulation

class DetectionReport(BaseModel):
    document_id: str
    source_format: DocumentFormat
    total_findings: int
    findings: list[DetectionFinding]
    summary: DetectionSummary      # Counts by category/severity
    processing_time_ms: float
    timestamp: datetime

class DetectionSummary(BaseModel):
    pii_count: int
    mnpi_count: int
    csi_count: int
    proprietary_count: int
    max_severity: str
    requires_human_review: bool    # True if MNPI/CSI found with high confidence
```

---

### Component 4: Agent Tool Interface

#### [NEW] [tool_interface.py](file:///Users/amankumar/Projects/Futuristic_project/pii_detection/src/tool_interface.py)

Exposes the skill as an **OpenAI-compatible function/tool** for the host agent:

```python
# Tool definition (OpenAI function-calling schema)
TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "detect_sensitive_information",
        "description": "Scans text or documents for PII, MNPI, CSI, and proprietary information. "
                       "Supports PDF, DOCX, PPTX, and free text.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Free-form text to scan. Use this OR file_path, not both."
                },
                "file_path": {
                    "type": "string",
                    "description": "Path to a document file (PDF, DOCX, PPTX) to scan."
                },
                "categories": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["PII", "MNPI", "CSI", "PROPRIETARY"]},
                    "description": "Which categories to detect. Default: all."
                },
                "min_confidence": {
                    "type": "number",
                    "description": "Minimum confidence threshold (0.0-1.0). Default: 0.5"
                },
                "redact": {
                    "type": "boolean",
                    "description": "If true, returns redacted text alongside findings. Default: false."
                }
            },
            "required": []  # At least one of text/file_path needed
        }
    }
}
```

---

### Component 5: Configuration

#### [NEW] [config.py](file:///Users/amankumar/Projects/Futuristic_project/pii_detection/src/config.py)

#### [NEW] [config/default_config.yaml](file:///Users/amankumar/Projects/Futuristic_project/pii_detection/config/default_config.yaml)

YAML-driven configuration for easy customization without code changes:

```yaml
detection:
  enabled_categories: [PII, MNPI, CSI, PROPRIETARY]
  min_confidence: 0.5

  pii:
    entities: [PERSON, EMAIL_ADDRESS, PHONE_NUMBER, CREDIT_CARD, US_SSN, IBAN_CODE, IP_ADDRESS, LOCATION]
    spacy_model: "en_core_web_trf"

  mnpi:
    keywords_file: "config/mnpi_keywords.yaml"
    severity_default: "HIGH"
    requires_human_review: true

  csi:
    keywords_file: "config/csi_keywords.yaml"
    severity_default: "CRITICAL"
    requires_human_review: true

  proprietary:
    keywords_file: "config/proprietary_keywords.yaml"
    custom_codenames: []

ingestion:
  ocr_enabled: true
  ocr_fallback_threshold: 50  # chars per page to trigger OCR
  max_file_size_mb: 100
  supported_formats: [pdf, docx, pptx, txt]

logging:
  audit_log_path: "logs/audit.jsonl"
  log_detected_text: false  # Privacy: don't log actual sensitive text
```

---

### Component 6: Optional API Wrapper

#### [NEW] [api/server.py](file:///Users/amankumar/Projects/Futuristic_project/pii_detection/src/api/server.py)

A thin FastAPI wrapper for microservice deployment:

```python
@app.post("/detect", response_model=DetectionReport)
async def detect(request: DetectionRequest):
    ...

@app.post("/detect/file", response_model=DetectionReport)
async def detect_file(file: UploadFile):
    ...

@app.get("/health")
async def health():
    ...
```

---

## Project Structure

```
pii_detection/
├── src/
│   ├── __init__.py
│   ├── models.py                          # Pydantic data models
│   ├── config.py                          # Configuration loader
│   ├── tool_interface.py                  # Agent tool definition + handler
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── document_parser.py             # Format-agnostic document parser
│   │   ├── pdf_extractor.py               # PDF text + OCR extraction
│   │   ├── docx_extractor.py              # Word document extraction
│   │   └── pptx_extractor.py              # PowerPoint extraction
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── detection_engine.py            # 3-layer pipeline orchestrator
│   │   ├── layers/
│   │   │   ├── __init__.py
│   │   │   ├── deterministic_detector.py  # Layer 1: Regex + Presidio
│   │   │   ├── ner_detector.py            # Layer 2: spaCy NER
│   │   │   └── llm_context_analyzer.py    # Layer 3: LLM prompt builder
│   │   └── recognizers/
│   │       ├── __init__.py
│   │       ├── mnpi_recognizer.py         # Custom MNPI Presidio recognizer
│   │       ├── csi_recognizer.py          # Custom CSI Presidio recognizer
│   │       ├── proprietary_recognizer.py  # Custom proprietary recognizer
│   │       └── financial_data_recognizer.py
│   └── api/
│       ├── __init__.py
│       └── server.py                      # FastAPI wrapper (optional)
├── config/
│   ├── default_config.yaml
│   ├── mnpi_keywords.yaml
│   ├── csi_keywords.yaml
│   └── proprietary_keywords.yaml
├── tests/
│   ├── test_document_parser.py
│   ├── test_detection_engine.py
│   ├── test_recognizers.py
│   ├── test_tool_interface.py
│   └── fixtures/
│       ├── sample.pdf
│       ├── sample.docx
│       ├── sample.pptx
│       └── sample_texts.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Full Dependency Stack

| Package | Version | Purpose | License |
|---|---|---|---|
| `presidio-analyzer` | >= 2.2 | Core PII detection engine | MIT ✅ |
| `presidio-anonymizer` | >= 2.2 | Text redaction/anonymization | MIT ✅ |
| `spacy` | >= 3.7 | NER engine for Presidio | MIT ✅ |
| `en_core_web_trf` | >= 3.7 | Transformer-based spaCy model | MIT ✅ |
| `pdfplumber` | >= 0.11 | PDF text + table extraction | MIT ✅ |
| `python-docx` | >= 1.1 | Word document parsing | MIT ✅ |
| `python-pptx` | >= 1.0 | PowerPoint parsing | MIT ✅ |
| `pytesseract` | >= 0.3 | OCR for scanned documents | Apache 2.0 ✅ |
| `Pillow` | >= 10.0 | Image processing for OCR | MIT-like ✅ |
| `python-magic` | >= 0.4 | MIME type detection | MIT ✅ |
| `pydantic` | >= 2.0 | Data models + validation | MIT ✅ |
| `pyyaml` | >= 6.0 | Configuration loading | MIT ✅ |
| `fastapi` | >= 0.110 | Optional API wrapper | MIT ✅ |
| `uvicorn` | >= 0.30 | ASGI server for FastAPI | BSD ✅ |

**System dependencies** (for OCR):
- `tesseract-ocr` — `brew install tesseract` (macOS) / `apt install tesseract-ocr` (Linux)

---

## How the Skill Works End-to-End

```mermaid
sequenceDiagram
    participant User
    participant Agent as LLM Agent (GPT-5.2)
    participant Skill as Detection Skill
    participant Presidio
    participant spaCy

    User->>Agent: "Check this PDF for sensitive info"
    Agent->>Skill: detect_sensitive_information(file_path="report.pdf")

    Note over Skill: Document Ingestion
    Skill->>Skill: Parse PDF → extract text

    Note over Skill: Layer 1 - Deterministic
    Skill->>Presidio: Analyze text with built-in + custom recognizers
    Presidio-->>Skill: PII findings (SSN, email, phone, etc.)
    Presidio-->>Skill: MNPI/CSI keyword matches

    Note over Skill: Layer 2 - NER
    Skill->>spaCy: Extract named entities
    spaCy-->>Skill: PERSON, ORG, GPE entities

    Note over Skill: Layer 3 - LLM Contextual
    Skill-->>Agent: ContextAnalysisRequest (structured prompt)
    Agent->>Agent: LLM evaluates prompt for MNPI/CSI/Proprietary
    Agent-->>Skill: Structured JSON findings

    Skill-->>Agent: Complete DetectionReport
    Agent-->>User: "Found 3 PII items, 1 potential MNPI..."
```

---

## Detection Complexity by Category

| Category | Layer 1 (Deterministic) | Layer 2 (NER) | Layer 3 (LLM) | Human Review |
|---|---|---|---|---|
| **PII** | ✅ Primary — catches 80%+ | ✅ Names, addresses | ⚡ Edge cases only | Low |
| **MNPI** | ⚠️ Keyword pre-filter only | ✅ Entity extraction | ✅ **Essential** — context-dependent | High |
| **CSI** | ⚠️ Keyword pre-filter only | ✅ Document classification | ✅ **Essential** — regulatory context | **Mandatory** |
| **Proprietary** | ⚠️ Labels/codenames only | ✅ Custom entity extraction | ✅ **Essential** — firm-specific | High |

> [!CAUTION]
> **No off-the-shelf MNPI or CSI detection tools exist.** These categories require LLM-based contextual reasoning and are inherently harder to automate. The system should **flag** potential MNPI/CSI for human review, not make autonomous decisions. False negatives in these categories can have severe legal consequences.

---

## Verification Plan

### Automated Tests
```bash
# Unit tests for each component
pytest tests/ -v

# Test document parsing across formats
pytest tests/test_document_parser.py -v

# Test detection engine with known PII samples
pytest tests/test_detection_engine.py -v

# Test custom recognizers
pytest tests/test_recognizers.py -v

# Test tool interface schema compliance
pytest tests/test_tool_interface.py -v
```

### Manual Verification
- Run the skill against sample documents containing known PII (synthetic test data)
- Verify MNPI/CSI keyword detection with regulatory document excerpts
- Test OCR pipeline with a scanned PDF
- Validate the tool definition works with an OpenAI function-calling mock
- Verify redaction output preserves document readability

### Integration Testing
- End-to-end: Upload a multi-page PDF → receive a complete `DetectionReport`
- Verify the FastAPI endpoint responds correctly
- Load test with concurrent document processing

---

## Future Enhancements (Post-MVP)

1. **Fine-tuned NER model** for financial entities (CUSIP, ticker symbols, deal names)
2. **Document fingerprinting** — detect if a document has been previously classified as sensitive
3. **Streaming detection** — process large documents in chunks for memory efficiency
4. **Multi-language support** — extend recognizers for non-English documents
5. **Behavioral analytics** — track who scans what, detect anomalous patterns
6. **Real-time gateway mode** — sit between user and LLM, scanning both inputs and outputs
7. **Feedback loop** — allow human reviewers to correct false positives, retrain models
