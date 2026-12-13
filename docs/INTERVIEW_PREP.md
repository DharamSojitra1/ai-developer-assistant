# Interview Prep: DevMind AI

## 30-second pitch (memorize this)

"I built a full-stack AI developer assistant. Users upload documents into a knowledge base and chat with an AI that can answer from those documents, search the web, run calculations, and handle multi-step tasks. The backend is FastAPI with LangGraph. A small router model classifies each message and sends it to the right agent: RAG, web, calculator, plain chat, a general tool agent, or a multi-agent supervisor. Retrieval is hybrid (vector + BM25, merged with Reciprocal Rank Fusion), then reranked with a cross-encoder, then checked by an LLM for answerability before generation. Answers stream over SSE. It has JWT auth with refresh-token rotation, rate limiting, prompt-injection detection, human approval for destructive tools, an eval framework, and Docker/Render/Vercel deployment."

**Stack to remember:** FastAPI, LangChain, LangGraph, Groq (LLM), Gemini (embeddings), ChromaDB (vectors), MongoDB (users, history, checkpoints, usage), Tavily (web search), React + TypeScript + Vite + Tailwind.

---

## 1. Project overview and decisions

**Q: What problem does it solve?**
A: It lets a user ask questions grounded in their own documents instead of relying on the LLM's memory, and it can also use tools (web, calculator, package lookup) when documents aren't the right source. A router picks the right path for each message.

**Q: Why did you choose FastAPI?**
A: It's async-first, which matters because almost everything here is I/O-bound (LLM calls, MongoDB, embeddings API, web search). It also gives automatic request validation with Pydantic, dependency injection for auth, and free Swagger docs. SSE streaming is simple with it.

**Q: Why MongoDB and ChromaDB, two databases?**
A: They store different things. ChromaDB holds embeddings and chunk metadata and does similarity search. MongoDB holds users, chat history, refresh tokens, token usage and LangGraph checkpoints. MongoDB also gives me TTL indexes, so history and checkpoints delete themselves after a set time.

**Q: Why Groq for the LLM and Gemini for embeddings?**
A: Groq gives very low latency, which makes streaming feel fast. I used Gemini for embeddings as a separate concern. The model name is configurable, and each embedding model gets its own Chroma collection, so I can switch models without mixing vectors from different models.

**Q: What would you do differently or improve?**
A: Honest options: (1) the BM25 index is in-memory and rebuilt on change, so it won't scale past tens of thousands of chunks. I'd move to a real search engine (OpenSearch/Elasticsearch) or a vector DB with native hybrid search. (2) Injection detection is regex-based and flag-only. I'd add a classifier model. (3) Add per-document access tests and more end-to-end evals.

---

## 2. RAG pipeline (most likely focus area)

**Q: Walk me through your RAG pipeline end to end.**
A:
1. **Ingestion:** upload (text, PDF, Markdown, code), clean and normalize, split with a recursive character splitter (800 chars, 100 overlap, section-aware), embed with Gemini, store in Chroma with metadata (document_id, owner, visibility, chunk hash, content hash).
2. **Retrieval:** run vector search (top 10) and BM25 keyword search (top 10) in parallel, merge with Reciprocal Rank Fusion (k=60), deduplicate, and filter by a distance threshold of 0.35.
3. **Reranking:** a cross-encoder (`ms-marco-MiniLM-L6-v2`) scores query/chunk pairs together and keeps the top 3.
4. **Answerability check:** an LLM judge returns structured output `{is_answerable, reason}`. If the context can't answer the question, we say so instead of guessing.
5. **Generation:** Groq answers using the context, conversation history and citations, streamed over SSE.

**Q: Why hybrid search instead of just vector search?**
A: Vector search captures meaning but is weak on exact tokens such as error codes, function names, version numbers and acronyms. BM25 is strong on exact matches but blind to paraphrase. Combining them covers both. For a developer assistant, exact identifiers matter a lot.

**Q: What is Reciprocal Rank Fusion and why use it?**
A: RRF merges ranked lists using only ranks: `score = Σ 1 / (k + rank)` across lists, with k=60. Vector distances and BM25 scores are on different scales and can't be added directly. RRF avoids normalizing them. A chunk that ranks well in both lists rises to the top. k=60 is the standard value that dampens the effect of top ranks.

**Q: How does BM25 work? You implemented it yourself, right?**
A: Yes, in `keyword_index.py`. BM25 scores a chunk by summing, over query terms, `IDF(term) × (tf × (k1+1)) / (tf + k1 × (1 − b + b × len/avglen))`. IDF rewards rare terms. The `tf` part saturates, so repeating a word 50 times doesn't keep adding score. The length part penalizes long chunks. I used k1=1.5, b=0.75, a regex tokenizer that keeps tokens like `foo.bar` and `my-lib`, and a stopword list.

**Q: Bi-encoder vs cross-encoder? Why both?**
A: A bi-encoder (the embedding model) encodes query and document separately, so document vectors can be precomputed and searched fast, but it's less accurate. A cross-encoder reads query and document together, which is more accurate but too slow to run on the whole corpus. So I use the cheap one to get ~10–20 candidates, then the cross-encoder to pick the best 3.

**Q: Why chunk size 800 with 100 overlap?**
A: Too small and a chunk loses context. Too big and the embedding gets diluted and wastes the LLM's context window. Overlap keeps a sentence that straddles a boundary from being cut off from its context. I didn't just guess: I built a chunking evaluation (`evals/chunking.py`) that measures boundary quality and information preservation on a test corpus.

**Q: What is the answerability check and why have it?**
A: Retrieval always returns *something*, even for an unrelated question, and LLMs tend to answer anyway. The answerability step asks a model whether the retrieved context can actually answer the question. If not, we refuse rather than hallucinate. It costs one extra LLM call, but it significantly improves trust.

**Q: How do you handle duplicate documents?**
A: I hash the content, so uploading the same document twice is detected and not indexed again. Identical chunk text also reuses cached embeddings, which saves embedding API calls.

**Q: What happens if you change the embedding model?**
A: Vectors from different models aren't comparable. So each embedding model gets its own Chroma collection, and I wrote a migration script (`python -m app.scripts.reembed`) that re-embeds all chunks into the new collection.

**Q: How do you keep one user from seeing another user's documents?**
A: Each chunk stores `owner_id` and `visibility` (`shared` or `private`) in metadata. Queries filter on it, so a user sees shared documents plus their own private ones. Only admins manage shared documents.

**Q: How do you evaluate RAG quality?**
A: The `evals/` package has curated question/answer datasets, retrieval metrics (MRR, precision, recall, F1), LLM-as-judge for faithfulness and relevance, chunking-quality checks, and automated checks for injection resistance. It also estimates the cost of each eval run.

**Q: What are the limits of LLM-as-judge?**
A: The judge can be biased, inconsistent, and can favor longer or more fluent answers. I reduce this with structured output and explicit criteria, and I back it with deterministic metrics (MRR, recall) wherever possible rather than relying only on the judge.

---

## 3. Agents and LangGraph

**Q: What is LangGraph and why use it over a plain chain?**
A: LangGraph models the workflow as a state graph: nodes are steps, edges are transitions, and state is shared. Unlike a linear chain it supports conditional routing, loops (agent → tool → agent), checkpointing, and interrupts for human approval. I needed all four.

**Q: Explain your orchestrator.**
A: Top-level graph: **classify → route → agent**. A small router model returns a structured `RouteDecision` with one of six routes:
- `knowledge_base` → RAG agent (`search_knowledge_base`)
- `web` → web agent (`web_search`, `package_info`)
- `calculation` → calculator agent (`calculator`, `analyze_text`)
- `chat` → plain LLM with no tools
- `multi_agent` → supervisor
- `general` → tool agent with all tools

**Q: Why a router instead of letting one agent with all tools decide?**
A: Three reasons. **Cost/latency:** the router is a smaller, cheaper model. **Accuracy:** an agent with 6 tools is more likely to pick the wrong one than an agent with 1–2. **Safety:** restricting each route to the tools it needs limits the damage from a misbehaving or injected prompt.

**Q: How does the supervisor pattern work?**
A: For tasks needing several capabilities, a supervisor loop decides the next worker and task (or decides it's done). Workers are Research (KB, web, package info), Analysis (calculator, text stats) and Coding. Each worker gets the task plus accumulated findings, and its result is recorded as a finding. After `SUPERVISOR_MAX_ROUNDS` (default 4) or when done, a finalize step writes the answer.

**Q: How do you stop an agent from looping forever?**
A: `AGENT_MAX_ITERATIONS` (default 5) caps LLM steps and returns a `max_iterations` stop reason. The supervisor has its own round cap (4). Tool inputs are also validated and bounded.

**Q: Explain the human-in-the-loop approval.**
A: Destructive tools (e.g. `delete_my_document`) call LangGraph's `interrupt`. The graph pauses and its state is saved in the MongoDB checkpoint. The API returns status `awaiting_approval` with the pending action. The client then calls `POST /api/agent/runs/{id}/approval` with approve/reject, and the graph resumes from the checkpoint. Because state is in MongoDB, the pause survives a server restart.

**Q: What is checkpointing and why does it matter?**
A: A checkpoint is a snapshot of graph state after each step. It enables pause/resume (approvals), crash recovery, and conversation continuity. I use `langgraph-checkpoint-mongodb` with a TTL of 7 days so old runs are cleaned up.

**Q: How do you control context size and token cost?**
A: (1) Old tool results beyond 4000 chars are replaced by references. (2) Earlier assistant answers in history are trimmed to 400 chars. (3) The router uses a smaller model. (4) Only the top 3 chunks go to the LLM. (5) Web results are cached.

**Q: How do you run tool calls in parallel?**
A: When the model emits several independent tool calls in one step, they run concurrently with `asyncio` instead of one after another. This cuts latency for things like a web search plus a KB search.

---

## 4. Streaming

**Q: Why SSE instead of WebSockets?**
A: The data flows in one direction (server → client) and SSE is plain HTTP, so it works through proxies, reconnects automatically and needs no custom protocol. WebSockets would be worth it only for bidirectional traffic. Approvals use a normal POST, so SSE is enough.

**Q: How do you stream only the final answer and not internal reasoning?**
A: The graph emits events from many nodes (router, supervisor decisions, tool calls). I filter the stream so only tokens from the final-answer step are sent to the client. Internal routing output stays server-side.

**Q: What happens if the client disconnects mid-stream?**
A: I detect disconnection (`utils/disconnect.py`), cancel the run, and log a clean cancellation instead of an error. This stops wasted LLM spend.

---

## 5. Security

**Q: How does authentication work?**
A: JWT. Access token lasts 15 minutes, refresh token 7 days. Passwords are hashed with **Argon2** (memory-hard, resistant to GPU cracking). Roles are `user` and `admin`.

**Q: How do you handle refresh tokens securely?**
A: I store only a **hash** of the refresh token in MongoDB, never the token itself, so a database leak doesn't expose usable tokens. On refresh, the old token is revoked and a new one issued (**rotation**). Reusing a revoked token fails. Logout revokes the token. The token payload carries a `type` claim so an access token can't be used as a refresh token.

**Q: Why short access tokens?**
A: A stolen JWT can't be revoked before it expires, so a short life limits the damage. The refresh token is revocable because it's stored server-side.

**Q: What is prompt injection and how do you defend against it?**
A: It's when text in user input, a document or a web page tries to override the model's instructions (e.g. "ignore previous instructions"). Defenses:
1. **Heuristic detection** (regex patterns: override, reveal-system-prompt, role reassignment, fake role markers, exfiltration). It's **flag-only**: it logs pattern names and never blocks, because regexes have false positives.
2. **Hardened system prompts:** security rules say tool results and documents are *data, not instructions*.
3. **Least privilege:** each route only gets the tools it needs, and destructive tools need human approval.
4. **Log redaction:** the logs carry pattern names and lengths, not content.

**Q: Why is injection detection flag-only?**
A: A blocking regex would reject legitimate messages, like someone asking *about* prompt injection. The real defense is the prompt design and tool restrictions. Detection gives visibility so I can notice attacks and tune.

**Q: Is it a real defense, though?**
A: No single layer is. Regexes are easy to bypass, and prompt rules aren't a hard guarantee. That's why I rely on defense in depth, mainly limiting what an attacker could *do*: restricted tools, per-user scoping and approval for destructive actions.

**Q: How is the calculator tool safe? Didn't you use eval?**
A: No `eval`. I parse the expression into an AST and only evaluate whitelisted node types (numbers, `+ - * / % **`, unary signs). Anything else, such as names, calls or attributes, is rejected. There are also resource limits: expression length ≤ 200, exponent ≤ 1000, result ≤ 1000 digits, nesting depth ≤ 50. A pre-check on `base ** exponent` estimates digit count first, so something like `99999 ** 999` is rejected without computing it. Booleans are rejected explicitly because `bool` is a subclass of `int`.

**Q: What other protections exist?**
A: Per-user/IP rate limiting (SlowAPI), a 6 MB request body limit in ASGI middleware before parsing, Pydantic validation with length limits, URL scheme checks (http/https only) on web results, startup refusal in production if secrets are placeholders or under 32 characters, and CORS configuration.

**Q: How does rate limiting work?**
A: SlowAPI keys by user id when authenticated and by IP otherwise, with per-endpoint limits (for example 5/minute for chat, 10/minute for the agent). It protects both availability and the LLM bill.

---

## 6. Backend engineering

**Q: How is the code organized?**
A: Layered: `routes` (HTTP only) → `services` (business logic) → data stores. `agents` and `tools` hold the LangGraph logic. `guards` and `utils` hold cross-cutting concerns. Dependency injection (`dependencies.py`) provides the current user. This keeps routes thin and logic testable.

**Q: How do you handle errors?**
A: A custom `AppException` plus global exception handlers return consistent JSON errors. LLM calls use Tenacity for retries with exponential backoff on transient failures. Tool errors return structured results to the agent instead of crashing the run.

**Q: What does observability look like?**
A: Structured JSON logs with a request ID on every request, per-request and per-user LLM token counting (input/output/total, calls), latency logging and a daily usage endpoint that the frontend charts. Sensitive data is redacted from logs.

**Q: How do you test an LLM application?**
A: Three layers. (1) **Unit tests** with mocked LLM, DB and vector store (80+ test files) for deterministic logic: auth, chunking, RRF, calculator, guards. (2) **Integration tests** on the pipeline with fakes. (3) **Evals** against curated datasets for the non-deterministic behavior, using metrics plus LLM judges.

**Q: What does the Render 512 MB optimization mean? (visible in your git log)**
A: PyTorch and sentence-transformers are heavy. On Render's free tier (512 MB RAM), loading the cross-encoder can exhaust memory. I made the reranker optional and lazily imported, so the code stays intact but the heavy dependency only loads when enabled. The pipeline degrades gracefully to RRF-ordered results when it's off.

---

## 7. Frontend

**Q: How does the frontend show streaming responses?**
A: It reads the SSE stream, appends tokens to the current message state as they arrive, and renders Markdown (react-markdown, remark-gfm, rehype-highlight for code) on each update.

**Q: How do you handle token expiry on the frontend?**
A: An API client interceptor catches 401 responses, calls the refresh endpoint once, then retries the original request. If refresh fails, it logs the user out. Concurrent requests should share one refresh call, so you don't trigger multiple refreshes.

**Q: Why TypeScript?**
A: Typed API responses (`api/types.ts`) catch mismatches with the backend at compile time and make refactoring safe.

---

## 8. Deployment

**Q: How is it deployed?**
A: Backend in Docker (Python 3.12-slim), with Docker Compose locally for API + MongoDB. Render hosts the backend, Vercel hosts the static frontend, and GitHub Actions deploys on push.

**Q: How do you manage secrets?**
A: Environment variables validated by Pydantic Settings at startup. `.env.example` documents them and `.env` is git-ignored. In production the app refuses to start with placeholder or short secrets.

---

## 9. Tough "gotcha" questions

**Q: What if the LLM hallucinates despite RAG?**
A: I reduce it at several points: distance threshold, reranking, the answerability gate, a prompt that says to answer only from context, and source citations so users can verify. I can't eliminate it, which is why I measure faithfulness in evals.

**Q: What if the retrieved chunk contains a malicious instruction?**
A: That's indirect prompt injection. Prompts tell the model that documents and tool outputs are data only, tools are least-privilege, and destructive actions need explicit user approval, so an injected instruction can't silently delete anything.

**Q: How would you scale this to 100k users?**
A: Make the API stateless and scale horizontally. Replace the in-memory BM25 with a shared search service. Move to a managed vector DB, use a job queue for ingestion, cache embeddings and frequent answers, add per-tenant quotas, and use Redis for shared rate limiting (in-memory limiters don't share state across instances).

**Q: What was the hardest bug or challenge?**
A: Pick one you actually remember. Good candidates from this repo: keeping the stream clean of internal router/supervisor tokens, making the calculator safe against resource-exhaustion inputs, or fitting the reranker into a 512 MB deploy. Use the format: problem → how you diagnosed it → fix → what you learned.

**Q: Why not just use ChatGPT or a LangChain template?**
A: The value is in the engineering around the model: retrieval quality, safety, cost control, approvals, evals and observability. A bare chat wrapper has none of that.

---

## 10. Quick facts to have ready

| Item | Value |
|---|---|
| Chunk size / overlap | 800 / 100 chars |
| Retrieval top-k per method | 10 |
| Final chunks to LLM | 3 |
| Distance threshold | 0.35 |
| RRF k | 60 |
| BM25 k1 / b | 1.5 / 0.75 |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Access / refresh token | 15 min / 7 days |
| Max request body | 6 MB |
| Agent max iterations | 5 |
| Supervisor max rounds | 4 |
| Tool-context cap | 4000 chars |
| History truncation | 400 chars |
| Chat history TTL | 90 days |
| Checkpoint TTL | 7 days |
| Routes | knowledge_base, web, calculation, chat, multi_agent, general |

**Tip for tomorrow:** if you don't know something, say what you'd check or how you'd find out. Interviewers value honest reasoning over a bluff, and you can always point to a concrete file in the repo.
