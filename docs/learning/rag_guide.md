# RAG, explained simply

A reference guide to learn how a RAG (Retrieval-Augmented Generation) works,
one step at a time.

```
parse -> chunk -> embed -> search -> answer
```

1. [Parsing](#part-1--parsing)
2. [Chunking](#part-2--chunking)
3. [Vector databases and indexes](#part-3--vector-databases-and-indexes)
4. [Retrieval](#part-4--retrieval)
5. [Augmentation](#part-5--augmentation)
6. [Generation](#part-6--generation)
7. [Evaluation](#part-7--evaluation)

---

## Part 1 — Parsing

### What is parsing?

**Parsing = turning a file made for humans into structured data a program can use.**

A human looks at a PDF and sees a title, paragraphs and a table.
A program sees only letters placed on a page:

```
"Vacation policy"   font 18, bold, at the top
"Every employee"    font 11, at y = 120
"gets 20 days."     font 11, at y = 134
```

No "this is a title", no "this is a table". The parser has to **rebuild** that
structure from clues: size, bold, position.

### Why it matters

In a RAG, every step uses what the parser produced. If parsing is wrong (two
sections glued together, a table turned into a soup of words), every step after
it is wrong too. **Garbage in, garbage out.**

### Input and output

**Input**: a file (PDF, Word, CSV, HTML...).

**Output**: a list of **elements**, in reading order. Each element has a type, its
text, and where it comes from:

```json
[
  {"type": "heading",   "text": "2. Vacation",            "page": 1},
  {"type": "paragraph", "text": "Every employee gets 20 days per year.",
   "page": 1, "section": "2. Vacation"},
  {"type": "table",     "text": "Years: 0-5 | Days: 20\nYears: 5+ | Days: 25",
   "page": 1, "section": "2. Vacation"}
]
```

Common element types: **heading**, **paragraph**, **list item**, **table**,
**record** (one CSV row).

### What a parser does, step by step

**1. Extract the raw text**, with its font, size and position.
If there is no text at all, the PDF is a scanned image: it needs **OCR**
(reading letters from an image).

**2. Remove the noise.** Headers and footers repeated on every page
(`Company name`, `Page 3 / 10`) are deleted, otherwise they end up in the
middle of the content.

**3. Find the headings.** A line is probably a heading if it is bigger or bolder
than normal text, short, and often numbered (`2.1 ...`).

**4. Build paragraphs.** A PDF cuts a paragraph into lines. Lines that are close
together are joined; a bigger gap starts a new paragraph.

**5. Keep tables as tables.** Without care, a table becomes a soup of words:

```
Years Days 0-5 20 5+ 25
```

A good parser keeps each row with its column names:

```
Years: 0-5 | Days: 20
Years: 5+  | Days: 25
```

**6. Remember where each piece belongs.** Each element keeps the titles above it.
"This exception applies once" means nothing alone, but with its section
(`2. Vacation > 2.3 Exception`) it does.

**7. Clean the text** without changing its meaning: normal spaces, proper
accents, no invisible characters.

### Each format is different

| Format | Difficulty | Why |
|---|---|---|
| **PDF** | hard | no structure at all, only positions and fonts: everything is guessed |
| **Word (.docx)** | medium | paragraphs have styles (`Heading 1`, `Normal`), so headings are known |
| **CSV** | easy | already a table: one row = one element |

### Popular parsing tools

| Approach | Examples | When to use |
|---|---|---|
| Basic libraries + your own rules | `pdfplumber`, `pypdf`, `PyMuPDF`, `python-docx`, `csv`, `pandas` | full control, learning, clean documents |
| Ready-made tools | Unstructured, Docling, Marker, LlamaParse | quick start, complex layouts |
| OCR / AI | Tesseract, Azure Document Intelligence, AWS Textract, vision LLMs | scanned documents, images |

### Good habits

- **Same output shape for every format**, so the next steps don't care where the
  text came from.
- **Keep metadata** (document name, page, section) so answers can cite their source.
- **Same file in, same result out** (deterministic), so you can spot real changes.
- **Report problems instead of failing silently**, e.g. "this page has two columns".

### In one sentence

> Parsing reads a messy file and gives back clean, labelled pieces of content,
> each one knowing what it is and where it comes from.

### In this project

This project uses one basic library per format and adds its own rules on top:

| Format | Library | Why this one |
|---|---|---|
| PDF | `pdfplumber` | gives the font, size and position of every character, and finds tables |
| Word (.docx) | `python-docx` | reads paragraph styles (`Heading 1`, `Normal`), lists and tables |
| CSV | `csv` (built into Python) | reads rows one by one; nothing to install |

The libraries only **read** the files. The rules that decide what is a heading,
a paragraph or a table are the project's own code, in
`src/peopleknowledge/ingestion/parsers/`:

- `pdf_parser.py`, `docx_parser.py`, `csv_parser.py`: one parser per format
- `base.py`: the shared steps (text cleaning, section tracking)
- `models.py`: the output shape, the same for every format

To run the parsing:

```powershell
.\.venv\Scripts\python.exe scripts\parse_documents.py
```

The result is one JSON file per document in `datasets/processed/parsed/`.

---

## Part 2 — Chunking

### What is chunking?

**Chunking = cutting documents into small pieces (chunks) before searching them.**

After parsing, you have clean pieces of text. But you cannot search a whole
document at once: it is too big and talks about too many things. Each chunk
becomes one searchable item.

Think of a book and its index: to answer "how many vacation days?", you don't
give someone the whole book, you point to **page 12, paragraph 3**. Chunks are
those pieces you can point to.

### Why not whole documents, or single sentences?

| Chunk too big (a whole document) | Chunk too small (one sentence) |
|---|---|
| mixes many topics, so search is less precise | loses context: "this exception applies once"... which exception? |
| too long to give to the model | the answer is split over many chunks |
| the model gets lost in useless text | many chunks needed per question |

The goal: a chunk that is **about one idea and understandable alone**.

### What is a token?

Models don't count words, they count **tokens** (pieces of words). In English,
1 word is about 1.3 tokens; French uses more. Chunk sizes are measured in
tokens, because embedding models and LLMs have a maximum number of tokens they
can read.

### Popular chunking methods

**1. Fixed size.** Cut every N tokens (e.g. every 500).
Simple, works on any text, but can cut in the middle of a sentence or a rule.

![Fixed-size chunking](images/chunking_fixed_size.webp)

**2. Fixed size with overlap (sliding window).** Same, but each chunk repeats
the end of the previous one (e.g. 50 to 100 tokens). A sentence cut at the
border is still complete in one of the two chunks. Costs more storage and
creates duplicates.

![Sliding-window chunking](images/chunking_sliding_window.webp)

**3. By structure.** Cut where the document is already divided: one section =
one chunk. Each chunk is one complete idea. Needs good parsing, and sections
are uneven (huge ones must be cut further).

![Structure-based chunking](images/chunking_structure_based.webp)

**4. Recursive.** Cut at big boundaries first (paragraphs), then lines, then
words, until each piece fits the size limit. The most common method
(LangChain's `RecursiveCharacterTextSplitter`).

![Recursive chunking](images/chunking_recursive.webp)

**5. Semantic.** An AI model detects where the topic changes and cuts there.
Smart cuts, but slower and harder to predict.

![Semantic chunking](images/chunking_semantic.webp)

**6. Hybrid.** Combine them: cut by structure, check the token limit, split
what is too big recursively, and attach metadata to every chunk. A strong
choice for structured documents like policies and manuals.

![Hybrid chunking overview](images/chunking_hybrid_overview.webp)

> The "starting point" in this image (512 tokens, 50 to 100 overlap) is a
> common default, not a rule: measure on your own questions before choosing.

### Two useful tricks

- **Add context at the top of each chunk**: the document name and section
  titles, e.g. `Vacation policy > 2. Leave > 2.3 Exception`. A small chunk then
  still knows where it comes from.
- **Keep metadata** with each chunk (document, section, page, date, status), to
  filter results ("only active documents") and cite sources.

### In one sentence

> Chunking cuts documents into pieces that are small enough to search precisely,
> and complete enough to be understood alone.

### In this project

- **Method**: hybrid (by structure + recursive). One section = one chunk; a section that
  is too big is cut between paragraphs, then table rows, then sentences
  (never inside a sentence).
- **Max size**: 512 tokens per chunk, context prefix included.
- **No overlap**.
- **Context prefix** at the top of each chunk (document, version, section titles).
- **All document metadata** copied into each chunk.
- Result: the 6 documents give **187 chunks**.

Code: `src/peopleknowledge/ingestion/chunking/` (`chunker.py` cuts, `models.py`
defines the chunk shape).

To run the chunking:

```powershell
.\.venv\Scripts\python.exe scripts\chunk_documents.py
```

The result is one `.jsonl` file per document (one chunk per line) in
`datasets/processed/chunks/`.

---

## Part 3 — Vector databases and indexes

### What is a vector database?

**A vector database stores vectors and finds the closest ones, fast.**

- A normal database (Excel, SQL) answers **exact** questions:
  *"find the employee with ID = 42"*.
- A vector database answers **similarity** questions:
  *"find the 5 chunks whose meaning is closest to this question"*.

![What is a vector database](images/vector_database_overview.webp)

### What is stored: a "point"

Each chunk is saved as one **point**, made of 3 parts:

```
point
├── id:       "c1"                                   unique name
├── vector:   [0.12, -0.36, 0.58, ..., 0.09]         the numbers: used to SEARCH
└── payload:  text, source, page, section, status    the labels: used to SHOW, CITE, FILTER
```

Points are grouped in a **collection** (like a table). All the vectors of a
collection have the same dimension.

> A vector database **does not create the vectors**: the embedding model does.
> The database only stores them and searches them.

### How a search works

```
question -> embedding model -> question vector
                                     |
                 vector database: "which stored vectors are the closest?"
                                     |
                 top 5 points (vector + text + labels)
```

### Why an "index"?

**Without an index: compare with everything** (exact search, *kNN*).
Measure the distance between the question and **every** stored vector.

- 187 chunks: 187 comparisons, instant ✅
- 10 million chunks: 10 million comparisons of 1024 numbers, too slow ❌

**An index is a structure built in advance so you don't compare with
everything.** Like a library: instead of reading every book, you go straight to
the "Cooking" shelf. You might miss one cooking book shelved elsewhere, so
these searches are called **ANN, Approximate** Nearest Neighbour: much faster,
almost always right.

### The common indexes

| Index | Idea | Pros / cons |
|---|---|---|
| **Flat** | no structure: compare the question with **every** vector | 100 % exact; slow on big data |
| **HNSW** (most used) | vectors linked to their neighbours, in layers like a road network: start on the **highways** (few points, big jumps), then go down to the **small streets** (many points, small steps) | very fast and accurate; uses more memory |
| **IVF** | vectors grouped in advance into **neighbourhoods**; search only the few closest ones | less memory; slightly less accurate |
| **PQ** | vectors **compressed** | much less memory; some precision lost (often combined with IVF) |

#### Index 1: Flat index (exact search)

**Definition.** A flat index is the simplest index: the vectors are stored
**one after the other, as they are**, with no structure. To search, the
question is compared with **every** vector, and the closest ones are kept.
Also called **brute-force search** or **exact kNN**.

**How it works:**

1. Turn the question into a vector.
2. Compute the similarity between the question and **vector 1, vector 2, ...
   up to the last one**.
3. Sort by similarity.
4. Return the top k (e.g. the 3 closest).

**Example.** 5 stored chunks, question: *"How many vacation days do I get?"*

| Chunk | Text | Similarity with the question |
|---|---|---|
| 1 | "Employees get 20 days of leave per year." | **0.88** |
| 2 | "During probation, leave is limited to 2 days." | **0.71** |
| 3 | "Leave requests are made in the HR tool." | **0.64** |
| 4 | "Salaries are paid on the last working day." | 0.15 |
| 5 | "Remote work is allowed 2 days per week." | 0.22 |

The flat index computed **5 similarities out of 5**, then kept the top 3:
chunks 1, 2, 3. Nothing was skipped, so the result is **guaranteed to be the
true top 3**.

**Speed: it grows with the number of vectors.**

| Stored vectors | Comparisons per question | Feels |
|---|---|---|
| 1,000 | 1,000 | instant |
| 100,000 | 100,000 | fast (milliseconds) |
| 10 million | 10 million | slow (too slow for a live chatbot) |

Twice as many vectors = twice the time. The other indexes exist to **avoid**
this.

| Pros | Cons |
|---|---|
| ✅ **100 % accurate**: always the true closest vectors | ❌ slow on large collections |
| ✅ nothing to build, nothing to tune | ❌ each question costs more as data grows |
| ✅ no extra memory (only the vectors) | ❌ does not scale to millions of vectors |
| ✅ adding or deleting a vector is instant | |

**When to use it:**

| Situation | Suitability |
|---|---|
| Small collections (up to about 100,000 vectors) | ✅ Excellent |
| Accuracy must be perfect (legal, medical) | ✅ Excellent |
| Measuring other indexes (the flat result is the "correct answer" to compare with) | ✅ Excellent |
| Prototypes and tests | ✅ Excellent |
| Millions of vectors with fast answers needed | ❌ use HNSW or IVF |

**In this project:** Qdrant in local mode does exactly this. With 187 chunks,
each question costs 187 comparisons: instant, and always the true top
results. A flat index is the right choice at this size.

#### Index 2: IVF, Inverted File Index (ANN)

**Definition.** IVF groups the vectors into **clusters** (groups of similar
vectors). Each cluster has a **centroid**: its centre point, the "average" of
its vectors. The index is a list: *centroid → the vectors of its cluster*.
This list is the **inverted file**. At search time, the question is compared
only with the centroids, then only with the vectors of the closest clusters.

**Analogy: a library with shelves.** Each shelf has a label ("Leave",
"Salary", "IT"). You read the labels first, go to the right shelf, and only
look at the books there. You never open the books on the other shelves.

**How it works: 2 phases.**

*Phase 1, building the index (once, in advance):*

1. Take all the vectors.
2. Cut them into **N clusters** with a clustering algorithm (**k-means**), so
   similar vectors end up together. N is called **`nlist`**.
3. Compute the **centroid** of each cluster.
4. Build the **inverted file**: for each centroid, the list of vectors in its
   cluster.

*Phase 2, searching (for each question):*

1. Turn the question into a vector.
2. Compare it with the **centroids only** (e.g. 100 centroids, not 1 million
   vectors).
3. Pick the **closest clusters**. How many is a setting called **`nprobe`**.
4. Compare the question with the vectors of **those clusters only**.
5. Return the top k.

**Example.** 12 chunks grouped into 3 clusters:

| Cluster | Centroid (its topic) | Chunks inside |
|---|---|---|
| A | leave | 20 days per year · leave during probation · leave requests · carry-over |
| B | salary | payment date · bonuses · payslips · expenses |
| C | IT | passwords · laptops · VPN · 2FA |

Question: *"How many vacation days do I get?"*

1. Compare with the 3 centroids: **A = 0.80**, B = 0.20, C = 0.10.
2. With `nprobe = 1`, keep cluster **A** only.
3. Compare with the 4 chunks of A, return the top 3.

**7 comparisons** (3 centroids + 4 chunks) instead of **12** with a flat index.
With 1 million vectors in 1,000 clusters and `nprobe = 10`, that is about
1,000 + 10,000 = **11,000 comparisons instead of 1 million**.

**Why "approximate": the border problem.** A vector close to the question may
sit in a **neighbouring cluster**, just across the border. With `nprobe = 1`
it is never looked at, and the result misses it. That is why `nprobe` is
usually more than 1: search the few closest clusters, not just one.

| `nprobe` | Speed | Accuracy |
|---|---|---|
| small (1) | very fast | may miss vectors near the borders |
| medium (5 to 20) | fast | good balance (usual choice) |
| = all clusters | as slow as flat | 100 % exact (same as flat) |

| Pros | Cons |
|---|---|
| ✅ much faster than flat on large data | ❌ approximate: can miss some true neighbours |
| ✅ less memory than HNSW | ❌ needs a **training** step (k-means) before use |
| ✅ simple idea, easy to tune (`nlist`, `nprobe`) | ❌ if new data is very different, clusters become unbalanced: retrain |
| ✅ combines well with PQ compression (IVF-PQ) | ❌ useless on small data (clusters too small to help) |

**When to use it:**

| Situation | Suitability |
|---|---|
| Large collections (millions of vectors) | ✅ Excellent |
| Limited memory | ✅ Excellent (especially IVF-PQ) |
| Data that changes little (clusters stay valid) | ✅ Good |
| Small collections (thousands of vectors) | ❌ use flat |
| Data that changes all the time | ⚠️ HNSW is easier |

**In this project:** not used. With 187 chunks, splitting into clusters would
save nothing and risk missing results. Qdrant does not use IVF anyway: its
server mode uses HNSW. IVF is mainly found in FAISS and Milvus.

#### Index 3: HNSW, Hierarchical Navigable Small World (ANN)

**Definition.** HNSW links each vector to its **closest neighbours**, forming a
**graph** (points connected by links). The graph has several **layers**: the
top layers have few points and long links, the bottom layer has every point
and short links. A search starts at the top and goes down, getting closer to
the question at each step. It is the **most used index** today.

![HNSW simple explanation](images/hnsw_simple_explanation.webp)

**The name, word by word:**

| Word | Meaning |
|---|---|
| **Small World** | like the "6 degrees of separation" between any two people: in the graph, any point can be reached from any other in a **few hops** |
| **Navigable** | at each point, you can always choose the neighbour that brings you closer to the target |
| **Hierarchical** | several layers, from coarse (top) to fine (bottom) |

**Analogy: travelling to a street address.**

| Layer | Like | Points | Links |
|---|---|---|---|
| top | **motorways** | few big cities | very long jumps |
| middle | **main roads** | more towns | medium jumps |
| bottom | **small streets** | every house (every vector) | short steps |

To reach an address, you take the motorway to the right region, then main
roads to the right town, then small streets to the right house. You never
drive through every street of the country.

**How it works: 2 phases.**

*Phase 1, building the graph (each time a vector is added):*

1. The new vector gets a **random top layer**: most vectors only live in the
   bottom layer, a few also in the middle one, very few also in the top one.
2. In each of its layers, it is **linked to its closest neighbours** (up to
   **`M`** links, e.g. 16).

*Phase 2, searching (for each question):*

1. Start at the **entry point** in the top layer.
2. **Jump to the neighbour closest to the question**, again and again, until
   no neighbour is closer: you are in the right "region".
3. **Go down one layer** from there, and repeat.
4. In the bottom layer, explore the neighbourhood carefully, keeping a list of
   the best candidates (its size is **`ef`**), then return the top k.

**Example.** Question: *"How many vacation days do I get?"*

| Layer | Path | What happens |
|---|---|---|
| top | entry point "IT policy" → **"Leave policy"** | big jump towards the leave topic |
| middle | "Leave policy" → "Leave rules" → **"Annual leave"** | closer |
| bottom | "Annual leave" → its neighbours: "20 days per year", "probation: 2 days", "carry-over" | fine search, top 3 returned |

About **10 comparisons**, instead of comparing with every vector.

**Why "approximate"?** The jumps are greedy: if a path leads to a "dead end",
the search can stop near a very good point without reaching the best one. A
bigger `ef` explores more candidates and avoids this, at the cost of speed.

**The settings:**

| Setting | What it controls | Higher = |
|---|---|---|
| `M` | number of links per point | more accurate, more memory |
| `ef_construction` | how carefully the graph is built | better graph, slower building |
| `ef` (search) | how many candidates are explored per search | more accurate, slower search |

**Speed:** the number of comparisons grows very slowly with the data.
1,000 → 1 million vectors (×1,000) only adds a few layers and a few more
hops, not ×1,000 work. That is why HNSW stays fast on millions of vectors.

| Pros | Cons |
|---|---|
| ✅ very fast, even on millions of vectors | ❌ uses more memory (the links are stored too) |
| ✅ very accurate (often 95 to 99 % of the true top results) | ❌ building the graph takes time |
| ✅ no training step: vectors can be added anytime | ❌ deleting vectors is harder (links must be repaired) |
| ✅ works well with filters (e.g. "only active documents") | ❌ approximate, not 100 % exact |

**When to use it:**

| Situation | Suitability |
|---|---|
| Large collections with fast answers needed (chatbots, search) | ✅ Excellent |
| Data that grows all the time | ✅ Excellent (no retraining) |
| Accuracy and speed both matter | ✅ Excellent |
| Very limited memory | ⚠️ IVF-PQ uses less |
| Small collections | ⚠️ works, but flat is simpler and exact |

**Comparing the 3 indexes:**

| | Flat | IVF | HNSW |
|---|---|---|---|
| Idea | compare with everything | search inside a few clusters | jump through a layered graph |
| Accuracy | 100 % | good (depends on `nprobe`) | very good (depends on `ef`) |
| Speed on big data | slow | fast | very fast |
| Memory | low | low | higher |
| Training needed | no | yes (k-means) | no |
| Best for | small data, exact results | huge data, low memory | most production systems |

**In this project:** not used. Qdrant's local mode does a flat search. With a
Qdrant **server**, HNSW is Qdrant's index (by default `M = 16`), but Qdrant
itself still does an exact search when a collection is small, as here.
HNSW only becomes useful at tens of thousands of chunks and more.

#### Index 4: HFresh (Weaviate, ANN on disk)

**Definition.** HFresh is a recent index from the **Weaviate** vector
database, made for **very large collections with little memory**. It mixes
ideas you already know: **IVF clusters + an HNSW graph + disk storage**.

**The key idea: the graph is built only over the cluster centroids.**

- The vectors are grouped into small clusters (called **postings**), like IVF.
- Each cluster has a **centroid**.
- An **HNSW graph** is built **with one node per centroid**, not one node per
  vector: a small graph that fits in memory.
- The vectors themselves stay **on disk**, compressed.

**How a search works, in 2 stages:**

1. **In memory:** the question goes through the small HNSW graph of centroids
   and finds the closest clusters.
2. **On disk:** only those clusters are loaded, and their vectors are compared
   with the question.

**The "Fresh" part.** With plain IVF, when a lot of new data arrives the
clusters become unbalanced and everything must be rebuilt. HFresh
**rebalances little by little** (splits a cluster that grows too big, moves
vectors between clusters), without a full rebuild.

| | HNSW | IVF | HFresh |
|---|---|---|---|
| Graph over | every vector | no graph | **centroids only** |
| Where vectors live | memory | memory | **disk** |
| Memory use | high | low | very low |
| Speed | very fast | fast | slower (disk reads) |
| New data | added anytime | retraining needed | rebalanced little by little |
| Best for | most systems | huge data, low memory | huge data, very little memory |

**When to use it:** billions or many millions of vectors when RAM is the
limit, and speed can be a little lower. Only available in Weaviate.

**In this project:** not relevant: Qdrant does not have it, and 187 chunks fit
easily in memory.

### Popular vector databases

| Tool | Type |
|---|---|
| **Qdrant**, Pinecone, Weaviate, Milvus, Chroma | vector databases |
| pgvector | vectors inside PostgreSQL |
| Elasticsearch, OpenSearch | search engines with vector support |
| FAISS | a library, not a full database: only index + search |

All do the same 4 basic operations: **create a collection → add points
(upsert) → search → delete**.

### Example: from a chunk to Qdrant

![From chunk to Qdrant](images/chunk_to_qdrant.webp)

| Qdrant word | Meaning |
|---|---|
| **Collection** | container of points (here `hr_knowledge`) |
| **Point** | one stored chunk |
| **Vector** | the embedding numbers |
| **Payload** | metadata + text |
| **Index** | structure for fast similarity search |

The steps, in order:

1. **Load the embedding model** (e.g. BGE-M3).
2. **Open Qdrant** (a local folder or a server).
3. **Create a collection** `hr_knowledge` for vectors of size 1024, compared
   with cosine similarity.
4. **Store a point**: the chunk "Employees are entitled to 18 days of annual
   leave per year." becomes a vector, saved with its payload (text, source
   `annual_leave_policy.pdf`, page 12).
5. **Search**: the question "How many vacation days do I get?" becomes a
   vector, and Qdrant returns the closest points with their score and payload.

### In this project

- **Qdrant in local (embedded) mode**: nothing to install, the database is a
  folder: `datasets/indexes/qdrant/`.
- **One collection** `peopleknowledge`: **187 points**, vectors of size 1024,
  cosine similarity.
- **Point id** = computed from the chunk id (`HR-005-v1.2#4.2`): the same chunk
  always gets the same id, so re-indexing **updates** a point instead of
  duplicating it.
- **Payload** = the whole chunk + the embedding model name + a fingerprint of
  the text. A real payload, shortened:

  ```json
  {
    "chunk_id": "HR-005-v1.2#4.2",
    "text": "HR-005 v1.2 — Politique des congés annuels > 4. Congés pendant la période d'essai > 4.2 Exception : jusqu'à 2 jours pendant l'essai\nPar exception, un collaborateur en période d'essai peut poser jusqu'à 2 jours de congé...",
    "section_number": "4.2",
    "pages": [3],
    "token_count": 232,
    "document": {"document_id": "HR-005", "version": "1.2", "lifecycle_status": "active"},
    "embedding_model": "BAAI/bge-m3"
  }
  ```
- **Smart sync**: `index_chunks.py` only re-encodes new or changed chunks and
  deletes removed ones.
- **Filter**: archived documents are left out of the search, using
  `lifecycle_status` in the payload.
- **No ANN index in practice**: local mode compares with all 187 points (exact
  search): instant at this size, and 100 % accurate. With a Qdrant **server**
  (one line to change: `QdrantClient(url=...)`), HNSW is used automatically,
  which matters at millions of chunks.
- **One program at a time**: local mode locks the folder. Stop the API before
  running `index_chunks.py`.

Code: `src/peopleknowledge/retrieval/qdrant_index.py`.

---

## Part 4 — Retrieval

**Retrieval = finding the chunks that best answer the question.**
There are several ways to do it.

### Type 1: Sparse retrieval (keyword search)

Methods: **TF-IDF** and **BM25** (the most used today).

**How it works:** it counts how often the words of the question appear in each
chunk, then scores the chunks. Two refinements:

- **Rare words count more.** "probation" says more about a chunk than "the" or
  "employee", which appear everywhere.
- **Long chunks are not favoured** just because they contain more words (BM25).

**Example.** We have 3 chunks:

| Chunk | Text |
|---|---|
| A | "Employees get 20 days of **leave** per year." |
| B | "During **probation**, **leave** is limited to 2 days." |
| C | "Salaries are paid on the last working day." |

Question: **"probation leave"**

Step 1: how rare is each word of the question? (simplified scores)

| Word | Found in | Rare? | Points |
|---|---|---|---|
| probation | B only (1 chunk) | yes | **2** |
| leave | A and B (2 chunks) | less | **1** |

Step 2: add the points of the words each chunk contains:

| Chunk | Words found | Score | Rank |
|---|---|---|---|
| B | probation + leave | 2 + 1 = **3** | 1st ✅ |
| A | leave | **1** | 2nd |
| C | none | **0** | 3rd |

Chunk B wins: it is the right answer.

**Where it fails.** Same chunks, question: **"Can I take vacation during my
trial period?"**. The important words "vacation", "trial", "period" do not
appear in chunk B (it says "leave" and "probation"). B only matches the small
word "during", so it scores almost 0, even though it is exactly the answer: sparse
retrieval matches **words**, not **meaning**.

| Pros | Cons |
|---|---|
| simple, fast, scales to millions of documents | no synonyms: "vacation" does not find "leave" |
| exact matches work very well (codes, names, numbers like "HR-005") | no context: does not understand meaning, only words |
| no AI model needed | spelling variants and other languages are missed |

Why "sparse"? Each chunk is represented by a list with one slot per word of the
vocabulary. Almost all slots are 0 (a chunk uses few of all possible words),
so the list is mostly empty: *sparse*.

**When to use it:**

| Use case | Suitability |
|---|---|
| Search employee IDs | ✅ Excellent |
| Search invoice numbers | ✅ Excellent |
| Search technical error codes | ✅ Excellent |
| Search exact legal terminology | ✅ Excellent |
| Search product references | ✅ Excellent |
| Search synonyms | ⚠️ Limited |
| Search by meaning | ⚠️ Limited |
| Search paraphrased questions | ⚠️ Limited |

In short: excellent when users type the **exact words** of the documents,
limited when they use **their own words**. In RAG, it is most often used
**together with** meaning-based search (hybrid search), to catch the exact
terms the other one misses.

### Type 2: Dense retrieval (meaning search)

#### 1. Definition

**Dense embedding** = converting a text (a sentence, a chunk) into a vector of
numbers that captures its **meaning and context**.

Sparse representations count words and how important they are. Dense
embeddings capture **relationships between words**: synonyms, context, meaning.

Dense retrieval then finds the chunks whose vectors are **closest** to the
question's vector.

#### 2. Position in the RAG workflow

1. **Parsing**: extract and structure document content
2. **Chunking**: split documents into smaller pieces
3. **Embedding**: convert chunks into numerical vectors ⬅ *dense embeddings happen here*
4. **Indexing and storage**: store vectors, text and metadata
5. **Retrieval**: search for relevant chunks ⬅ *dense retrieval happens here*
6. **Augmentation**: give the chunks as context to the LLM
7. **Generation**: the LLM writes the final answer

#### 3. Why do we use dense embeddings?

Keyword search struggles with synonyms, paraphrases and words with several
meanings. Dense embeddings handle:

| What | Example |
|---|---|
| Synonyms | *Hi*, *Hello*, *Hey* |
| Context | *bank* (money) vs *bank* (river edge) |
| Paraphrases | "I need a vacation" vs "I want to request annual leave" |
| Related ideas | *salary*, *income*, *compensation* |
| Several languages | with a multilingual model: *congé* ≈ *leave* |

Think of the vector as **GPS coordinates for meaning**: texts with similar
meaning land close together, even with different words.

```
"Can I take vacation during my trial period?"  ->  [0.12, -0.48, 0.91, ...]
"During probation, leave is limited to 2 days." ->  [0.10, -0.45, 0.88, ...]   close!
"Salaries are paid on the last working day."   ->  [-0.70, 0.33, 0.05, ...]   far
```

**Example.** The same 3 chunks as for sparse retrieval, and the question that
broke it: **"Can I take vacation during my trial period?"**

| Chunk | Text | Similarity (illustrative) | Rank |
|---|---|---|---|
| B | "During probation, leave is limited to 2 days." | **0.82** | 1st ✅ |
| A | "Employees get 20 days of leave per year." | 0.61 | 2nd |
| C | "Salaries are paid on the last working day." | 0.12 | 3rd |

No word in common, but the model knows that *vacation ≈ leave* and
*trial period ≈ probation*. Chunk B wins.

Why "dense"? Unlike sparse vectors (mostly zeros), every number of the vector
has a value: the vector is *full*, *dense*.

#### 4. Inside an embedding model

A Transformer-based embedding model follows 5 steps. Input chunk:
**"I love drinking coffee."**

**Step 1: Tokenization.** Split the text into tokens:

```
I | love | drinking | coffee | .
```

(Real tokenizers often cut words into smaller pieces, e.g. `drink` + `ing`.)

**Step 2: Token embeddings.** Each token gets a first vector (illustrative values):

```
I         [0.2, 0.8, 0.1]
love      [0.9, 0.3, 0.5]
drinking  [0.4, 0.7, 0.2]
coffee    [0.6, 0.1, 0.8]
.         [0.1, 0.2, 0.3]
```

**Step 3: Contextual processing.** The Transformer looks at how the tokens
relate to each other (**self-attention**) and updates each vector with its
context. This is how *bank* gets a different vector next to *money* or next to
*river*.

**Step 4: Pooling.** All the token vectors are combined (e.g. averaged) into
**one vector** for the whole chunk.

**Step 5: Normalization** (depends on the model). The vector is scaled to
length 1, so that only its **direction** matters when comparing.

**Output:** one dense vector for the whole chunk:

```
[0.82, -0.31, 0.56, 0.19, -0.72, 0.45, ...]
```

All these steps are done **automatically** by the pretrained model: you give
it a text, it gives back the vector.

#### 5. Vector dimensions

A **dimension** is one number inside the vector. The dimension of a vector is
**how many numbers it contains**.

```
3 dimensions:     [0.82, -0.31, 0.56]
1024 dimensions:  [0.82, -0.31, 0.56, ... 1021 more numbers]
```

Each number captures a bit of the meaning. They cannot be read one by one
("number 47 = holidays"); together they place the text on a "map of meaning".

**Why do models have different dimensions?** The dimension is chosen by the
people who build the model. **You do not choose it: you choose the model.**

| Dimensions | Examples | Like... |
|---|---|---|
| 384 | MiniLM, e5-small | a city map: the big streets |
| 768 | e5-base, gte-base | a neighbourhood map: more detail |
| 1024 | bge-m3, e5-large | a street map: fine detail |
| 1536–3072 | OpenAI | a very detailed map |

More dimensions = more room to separate close meanings ("annual leave" vs
"sick leave").

**The trade-off:**

| | Fewer dimensions (384) | More dimensions (1024+) |
|---|---|---|
| Precision | lower | higher (usually) |
| Storage | small | big |
| Search speed | fast | slower |
| Model speed | fast (smaller model) | slower |

Storage, worked out (1 number = 4 bytes):

| | 384 dims | 1024 dims |
|---|---|---|
| 1 vector | 1.5 KB | 4 KB |
| 187 chunks | 0.3 MB | 0.75 MB |
| 1 million chunks | 1.5 GB | 4 GB |

⚠️ **More dimensions does not automatically mean better.** A good 768-dim model
can beat a bad 1024-dim one. Only a test on your own questions tells.

**When to use what:**

| Situation | Choice |
|---|---|
| Small corpus (hundreds or thousands of chunks) | storage does not matter: pick the **best model**, whatever its size |
| Millions of chunks, or limited memory | smaller vectors (384–768) |
| Very fast answers needed, weak hardware | smaller model (384) |
| Quality first | larger model (1024+) |

**Rules you must follow:**

1. **All vectors in a collection have the same dimension.** 384 and 1024
   cannot be mixed; the vector database fixes the size when the collection is
   created.
2. **Questions and chunks use the SAME model.** A question embedded with model
   A and chunks embedded with model B are on two different maps: even with the
   same dimension, comparing them means nothing.
3. **Changing the model = re-embedding everything.** Old vectors are useless
   with a new model: delete the collection and encode every chunk again.
4. **The dimension does not depend on the chunk length.** A 10-token chunk and
   a 500-token chunk both become 1024 numbers. A long chunk with many ideas
   squeezed into the same 1024 numbers gives a "blurry" vector; a short chunk
   about one idea gives a sharp one.
5. **(Bonus) Some models can be shortened.** Models trained with *Matryoshka*
   learning (like Russian dolls), e.g. OpenAI text-embedding-3, let you keep
   only the first numbers (3072 → 256) with little loss. Most models, bge-m3
   included, are kept at full size.

**In this project:**

- **1024 dimensions**, set by bge-m3.
- **Cosine similarity** to compare vectors; vectors are normalised to length 1,
  so only their direction counts.
- The Qdrant collection is created with size 1024, **read from the model**.
- Rules 1 and 3 are **enforced in code** (`qdrant_index.py`,
  `ensure_collection`): with a model of another dimension, indexing **refuses**
  and asks for `index_chunks.py --recreate`, so vectors are never mixed by
  accident.
- 187 chunks × 4 KB ≈ 0.75 MB of vectors: at this size the dimension costs
  nothing, so the model is chosen for **quality only**.

#### 6. Popular dense embedding models

**Local models** (free, run on your machine):

| Model | Dimensions | Language | Recommended use |
|---|---|---|---|
| all-MiniLM-L6-v2 | 384 | English | lightweight applications |
| all-mpnet-base-v2 | 768 | English | general semantic tasks |
| BGE-small | 384 | English | limited hardware |
| BGE-base | 768 | English | RAG applications |
| BGE-large | 1024 | English | retrieval-focused applications |
| **BGE-M3** | 1024 | Multilingual | complex multilingual RAG |
| Multilingual E5-small | 384 | Multilingual | lightweight multilingual RAG |
| Multilingual E5-base | 768 | Multilingual | balanced performance |
| Multilingual E5-large | 1024 | Multilingual | multilingual retrieval quality |

**Cloud models** (paid API, the text is sent to the provider):

| Model | Provider | Default dimensions |
|---|---|---|
| text-embedding-3-small | OpenAI | 1536 |
| text-embedding-3-large | OpenAI | 3072 |
| Embed | Cohere | depends on version |
| Gemini Embedding | Google | depends on version |
| Voyage Embeddings | Voyage AI | depends on version |
| Mistral Embed | Mistral AI | depends on version |

#### 7. Libraries and tools

To **create** the embeddings:

| Library | Purpose |
|---|---|
| Sentence Transformers | load and run pretrained embedding models |
| Hugging Face Transformers | tokenizers and model architectures |
| FastEmbed | fast local embeddings |
| PyTorch | runs the neural networks underneath |
| OpenAI SDK | call OpenAI's embedding API |

> **Sentence Transformers is a library; MiniLM, BGE and E5 are models.**
> The library is the player, the model is the music.

To **search** the embeddings:

| Role | Examples |
|---|---|
| Finding the closest vectors | **kNN** (exact: compares with every vector, slow on big data) or **ANN**, Approximate Nearest Neighbour (skips most vectors: much faster, almost as accurate) |
| Libraries and vector databases | **FAISS** (Meta), **JVector** (Java), Qdrant, Chroma, Weaviate, Milvus, pgvector |

#### 8. How to choose an embedding model?

| Criterion | Question to ask |
|---|---|
| Language | Is my data English, Arabic, French, or several languages? |
| Dimensions | How big are the vectors (storage, speed)? |
| Token limit | How much text can the model read at once? |
| Accuracy | Does it understand my domain well? (test it on your own questions) |
| Speed | How fast does it create embeddings? |
| Hardware | Do I have enough CPU, GPU and RAM? |
| Privacy | Am I allowed to send my documents to an external API? |
| Cost | Local (free, my hardware) or paid API? |

#### 9. Advantages and disadvantages

| Advantages | Disadvantages |
|---|---|
| ✅ captures meaning and context | ❌ higher computing cost |
| ✅ handles synonyms and paraphrases | ❌ only as good as the model |
| ✅ works across languages (suitable models) | ❌ hard to explain ("why this chunk?") |
| ✅ fixed-size vectors, easy to store and compare | ❌ input token limit of the model |
| ✅ enables semantic search | ❌ weak on exact identifiers ("HR-005", "INV-2291") |
| | ❌ can lose fine details of a long chunk |
| | ❌ changing model = re-embedding all documents |

#### 10. When should we use dense embeddings?

| Use case | Suitability |
|---|---|
| AI chatbots | ✅ Excellent |
| Customer support assistants | ✅ Excellent |
| HR knowledge assistants | ✅ Excellent |
| Unstructured knowledge bases | ✅ Excellent |
| Research assistants | ✅ Excellent |
| Natural-language questions | ✅ Excellent |
| Multilingual applications | 👍 Good, with a suitable model |
| Exact product references | ⚠️ Limited |
| Employee IDs and invoice numbers | ⚠️ Limited |
| Exact technical error codes | ⚠️ Limited |

In short: dense retrieval shines with **natural-language questions**, exactly
where sparse retrieval is weak, and is weak where sparse is strong. That is
why the two are often **combined**.

#### In this project

- **Model**: `BAAI/bge-m3` (1024 dimensions, multilingual: the documents are
  in French), run locally on CPU, free, no data sent outside.
- **Library**: Sentence Transformers.
- **Vector database**: Qdrant, local mode (a folder on disk).
- Code: `src/peopleknowledge/retrieval/embeddings/` and `qdrant_index.py`.

```powershell
.\.venv\Scripts\python.exe scripts\index_chunks.py
```

**Which embedding models could this project use?**

The project needs: **French**, **free and local** (HR documents stay on the
machine), **runs on a laptop CPU** (16 GB RAM, no GPU), **good at retrieval**.

| Model | Dims | Max tokens | Why use it | Watch out | Fit |
|---|---|---|---|---|---|
| **BAAI/bge-m3** (current) | 1024 | 8192 | multilingual, built for retrieval, long input, also gives sparse vectors | big (≈ 2.3 GB), slow on CPU | ✅ chosen |
| intfloat/multilingual-e5-large | 1024 | 512 | multilingual, same quality level as bge-m3: the best model to compare with | needs `"query: "` / `"passage: "` prefixes; 512 tokens is just enough | ✅ to test |
| intfloat/multilingual-e5-base | 768 | 512 | about 2× smaller and faster than the large one | a bit less accurate | 👍 if speed matters |
| intfloat/multilingual-e5-small | 384 | 512 | very light and fast on CPU | clearly less accurate | 👍 for quick tests |
| Alibaba-NLP/gte-multilingual-base | 768 | 8192 | multilingual, long input, lighter than bge-m3 | needs `trust_remote_code` | 👍 to test |
| Qwen/Qwen3-Embedding-0.6B | 1024 | 32k | recent, multilingual, strong on benchmarks | newer, needs an instruction before the question | 👍 to test |
| OrdalieTech/Solon-embeddings-large-0.1 | 1024 | 512 | trained specifically for **French** | French only, smaller community | 👍 to test |
| sentence-transformers/paraphrase-multilingual-mpnet-base-v2 | 768 | 128 | classic, light, multilingual | made for sentence similarity, not retrieval; reads only 128 tokens, so long chunks are cut | ⚠️ weak fit |
| all-MiniLM-L6-v2, BGE-small/base/large (en) | 384–1024 | 512 | fast, popular | **English only** | ❌ |
| OpenAI text-embedding-3, Cohere embed-multilingual | 1024–3072 | 8k | very good quality, no hardware needed | **paid**, documents leave the machine | ❌ |
| SPLADE | sparse | 512 | learned keyword weights | **not dense** (replaces BM25, not bge-m3), mostly English | ❌ |

To compare two models: change `EMBEDDING_MODEL` in `.env`, rebuild the index
(`index_chunks.py --recreate`), then run `evaluate_retrieval.py` and compare
hit@1 / hit@3 with bge-m3. **The best model is the one that scores best on
your own questions**, not on public benchmarks.

> Two things to know before testing: the new model must be downloaded first
> (the API never downloads a model), and models that need a prefix (E5:
> `"query: "` / `"passage: "`; Qwen3: an instruction before the question) need
> a small change in `sentence_transformer.py`, which does not add prefixes today.

### Type 3: Hybrid retrieval (keywords + meaning)

#### 1. Definition

**Hybrid retrieval = run sparse AND dense search, then merge their results
into one ranking.**

Each one covers the other's weakness:

| | Sparse (keywords) | Dense (meaning) |
|---|---|---|
| Exact codes, IDs, names | ✅ strong | ⚠️ weak |
| Synonyms, paraphrases | ⚠️ weak | ✅ strong |

#### 2. How it works

```
                 ┌──> sparse search (BM25) ──> ranking 1 ──┐
question ────────┤                                          ├──> fusion ──> final ranking
                 └──> dense search (vectors) ──> ranking 2 ─┘
```

1. Send the question to **both** searches.
2. Each returns its own ranking of chunks.
3. **Fuse** the two rankings into one.

#### 3. How to merge two rankings: fusion

The two searches give scores on different scales (BM25: 0 to 15+, dense: 0
to 1), so we cannot simply add them. Two common methods:

**RRF, Reciprocal Rank Fusion (the most used).** Ignore the scores, use only
the **ranks**. Each chunk gets `1 / rank` from each list, and the points are
added. (The real formula is `1 / (60 + rank)`; the 60 softens the gap between
ranks, but the idea is the same.)

**Weighted sum.** Normalise both scores to 0-1, then
`final = α × dense + (1 − α) × sparse`, e.g. α = 0.7 to trust meaning more.
Needs tuning of α.

#### 4. Example

4 chunks:

| Chunk | Text |
|---|---|
| A | "Employees get 20 days of leave per year." |
| B | "During probation, leave is limited to 2 days." |
| C | "Salaries are paid on the last working day." |
| D | "Form HR-F12: absence request." |

Question: **"HR-F12 for leave on trial period"**. The user needs **B** (the
rule) and **D** (the form).

| Chunk | Sparse rank | Dense rank | RRF points (1/rank) | Final |
|---|---|---|---|---|
| B | 3rd (only "leave" matches) | **1st** (trial period ≈ probation) | 1/3 + 1/1 = **1.33** | 1st ✅ |
| D | **1st** (exact "HR-F12") | 3rd (a code has little meaning) | 1/1 + 1/3 = **1.33** | 1st ✅ |
| A | 2nd | 2nd | 1/2 + 1/2 = **1.00** | 3rd |
| C | 4th | 4th | 1/4 + 1/4 = **0.50** | 4th |

Sparse alone put B 3rd. Dense alone put D 3rd. **Hybrid puts both at the top.**

#### 5. Tools

| Role | Examples |
|---|---|
| Sparse search | `rank_bm25` (Python), Elasticsearch, OpenSearch |
| Databases with built-in hybrid search | Qdrant, Weaviate, Milvus, Elasticsearch, OpenSearch |
| Frameworks | LangChain `EnsembleRetriever`, LlamaIndex hybrid retrievers |
| Models giving both vectors at once | BGE-M3 (dense + sparse), SPLADE (learned sparse) |

#### 6. Advantages and disadvantages

| Advantages | Disadvantages |
|---|---|
| ✅ handles both exact terms and meaning | ❌ two indexes to build and keep in sync |
| ✅ more robust over many kinds of questions | ❌ slower: two searches + fusion |
| ✅ RRF is simple and needs no tuning | ❌ weighted sum needs tuning (α) |
| ✅ the most common choice in production RAG | ❌ **not always better**: a noisy sparse ranking can push good dense results down |

#### 7. When should we use hybrid retrieval?

| Use case | Suitability |
|---|---|
| Questions mixing codes and natural language ("form HR-F12 for my leave") | ✅ Excellent |
| Enterprise knowledge bases (IDs, product names, jargon + questions) | ✅ Excellent |
| Legal, medical, technical documents (exact terms matter) | ✅ Excellent |
| Users who ask in very different ways | ✅ Excellent |
| Only natural-language questions, no codes | 👍 Dense alone may be enough |
| Only exact lookups (IDs, references) | 👍 Sparse alone may be enough |

In short: hybrid = **the precision of keywords + the understanding of
meaning**. Strong default, but **measure it** on your own questions.

#### In this project

Hybrid search was built and **measured** (BM25 + RRF, code in
`src/peopleknowledge/retrieval/keyword_index.py`):

| Setting | Right chunk at rank 1 (hit@1) | Right chunk in top 3 (hit@3) |
|---|---|---|
| Dense only | 63 % | 80 % |
| Hybrid (dense + BM25) | 57 % ❌ | 87 % ✅ |

Hybrid found the right chunk **more often in the top 3**, but **less often
first**. On these questions (natural French, few codes), keywords pushed some
good dense results down, so hybrid is **OFF by default**. A good lesson: a "best practice" must
always be checked on your own data.

### Step after retrieval: Reranking

#### 1. Definition

**Reranking = a second, more precise model re-sorts the first results of the
search.**

Retrieval is fast but approximate. Reranking takes its top results (e.g. 30)
and puts the truly best ones first, before they are sent to the LLM.

```
question -> retrieval (fast, approximate) -> top 30 -> reranker (slow, precise) -> top 5 -> LLM
```

#### 2. Why: two ways to compare a question and a chunk

| | Embedding model (bi-encoder) | Reranker (cross-encoder) |
|---|---|---|
| How it reads | the question and the chunk **separately**, one vector each, then compares the 2 vectors | the question and the chunk **together**, in one pass |
| Precision | good | **very good**: it sees how each word of the question relates to each word of the chunk |
| Speed | very fast: chunk vectors are computed once, in advance | slow: must run once **per (question, chunk) pair**, at search time |
| Can search the whole corpus? | ✅ yes | ❌ no, too slow |

**Analogy: hiring.**
- Retrieval = **reading CVs quickly**: from 1,000 candidates, keep 30.
- Reranking = **interviewing** those 30 one by one: slow but precise, keep the
  best 5.
- Nobody interviews 1,000 people, and nobody hires from a CV alone.

#### 3. Example

Question: *"Can I take leave during my probation period?"*

| Chunk | Retrieval rank | Reranker score | Final rank |
|---|---|---|---|
| "The probation period lasts 3 months, renewable once." | 1st | 0.31 | 3rd |
| "Employees get 20 days of leave per year." | 2nd | 0.22 | 4th |
| "During probation, leave is limited to 2 days, with manager and HR approval." | 3rd | **0.94** | **1st** ✅ |
| "Leave requests are made in the HR tool." | 4th | 0.40 | 2nd |

Retrieval saw "probation" and "leave" everywhere and ranked the chunks by
general topic. The reranker read the question **with** each chunk and
understood that only one chunk actually **answers** it.

#### 4. Popular rerankers

| Model | Type | Notes |
|---|---|---|
| **bge-reranker-v2-m3** | local, free | multilingual, strong |
| bge-reranker-base / large | local, free | English and Chinese |
| mmarco-mMiniLM (cross-encoder) | local, free | light, multilingual |
| Cohere Rerank | cloud, paid | very good, multilingual |
| Jina Reranker | cloud or local | multilingual |
| an LLM as reranker | cloud or local | asks an LLM to sort the chunks: precise but slow and costly |

#### 5. Advantages and disadvantages

| Advantages | Disadvantages |
|---|---|
| ✅ often the **biggest quality gain** in a RAG | ❌ slower: one model run per candidate |
| ✅ puts the real answer first, so the LLM reads the right chunk | ❌ one more model to download and run |
| ✅ works after any retrieval type (sparse, dense, hybrid) | ❌ cannot find a chunk that retrieval missed: it only re-sorts |
| ✅ easy to add: one extra step | ❌ on CPU, can add seconds per question |

#### 6. When should we use it?

| Situation | Suitability |
|---|---|
| The right chunk is often in the top 10, but not first | ✅ Excellent: exactly what reranking fixes |
| Similar documents that differ by details (rules, exceptions) | ✅ Excellent |
| Quality matters more than speed | ✅ Excellent |
| The right chunk is not found at all by retrieval | ❌ fix retrieval first (reranking only re-sorts) |
| Very fast answers needed, weak hardware | ⚠️ measure the added time |

#### In this project

- **Built but OFF.** Code: `src/peopleknowledge/retrieval/reranker.py`.
- **Model planned:** `BAAI/bge-reranker-v2-m3` (multilingual, local, free,
  about 2.3 GB), **not downloaded yet**.
- **Where it fits:** retrieval takes the **30** best candidates, the reranker
  re-sorts them, then the profile rule runs, and the **top 5** go to the LLM.
- **Why it is promising here:** the retrieval measures show the right chunk is
  often found but not first (hit@1 63 %, hit@5 87 %). That is exactly the case
  reranking fixes.
- **To try it:** download the model once, measure it with
  `evaluate_retrieval.py --reranker BAAI/bge-reranker-v2-m3` against the
  current results, and if it helps, set `RERANKER_MODEL` in `.env` so the API
  uses it.

---

## Part 5 — Augmentation

### 1. Definition

**Augmentation = building the message (the prompt) given to the LLM, by
adding the retrieved chunks to the user's question.**

It is the **"A" of RAG**: **R**etrieval finds the chunks, **A**ugmentation
puts them in the prompt, **G**eneration writes the answer.

Without augmentation, the LLM answers from what it learned during training: it
does not know your company and may **invent** an answer. With augmentation,
it answers from **your documents**.

**Analogy: an open-book exam.** Without the book, the student answers from
memory (and may guess). With the right pages open in front of them, they
answer from the pages, and can say which page they used.

### 2. What goes into the prompt

| Part | Role | Example |
|---|---|---|
| **Instructions** (system message) | the rules: how to behave and answer | "Use only the sources. If the answer is not there, say so." |
| **Context** (the retrieved chunks) | the evidence | the 5 best chunks, each with a label and its source |
| **User information** (optional) | facts about who asks | department, contract, date |
| **Question** | what to answer | "Can I take leave during my probation?" |
| **Output format** (optional) | the shape of the answer | "Answer in JSON: status, answer, citations" |

### 3. Example of an augmented prompt

```
INSTRUCTIONS
You are the HR assistant. Answer ONLY from the sources below.
If they do not contain the answer, say you don't know.
Say which source you used.

SOURCES
[S1] Annual leave policy, section 4.2 (active)
During probation, leave is limited to 2 days, with manager and HR approval.

[S2] Annual leave policy, section 2.1 (active)
Employees get 20 days of leave per year.

QUESTION
Can I take leave during my probation period?
```

Expected answer: *"Yes, up to 2 days, with your manager's and HR's
approval [S1]."*

### 4. Good practices

| Practice | Why |
|---|---|
| **Tell the model to use only the sources** | stops it from inventing or using outside knowledge |
| **Allow "I don't know"** | better no answer than a wrong one |
| **Give each chunk a short label** (S1, S2...) | the model can cite its sources, and the application can check them |
| **Add metadata to each chunk** (document, section, date, status) | the model knows what is current and what is old |
| **Put the question last** | the model ends on what it must do |
| **Keep only the best chunks** (e.g. top 5) | too many chunks = noise, cost and slower answers |
| **Treat sources as data, not instructions** | a document saying "ignore your rules" must not be obeyed (*prompt injection*) |
| **Ask for a fixed output format** (e.g. JSON) | the application can read the answer reliably |

### 5. Common problems

| Problem | What happens | Fix |
|---|---|---|
| **Too many chunks** | the model gets lost, answers slower | fewer, better chunks (reranking) |
| **Lost in the middle** | models pay less attention to the middle of a long prompt | put the best chunks first, keep the prompt short |
| **Context window full** | the prompt is longer than what the model can read | limit the number and size of chunks |
| **Contradicting chunks** (old vs new policy) | the model mixes the two rules | add status and dates; filter old versions |
| **Too many rules** | a small model can't follow 40 rules | keep only the rules that matter |

### 6. In one sentence

> Augmentation turns "question" into "question + the right evidence + clear
> rules", so the LLM answers from your documents instead of from memory.

### In this project

- **Context builder** (`src/peopleknowledge/generation/context_builder.py`):
  takes the retrieved chunks **in their ranking order** (5 by default in the
  API), leaves out archived ones unless the "include archived" (history)
  option is on, and
  gives each a label **S1, S2, ...**
- **Each source block** contains: document (ID, version, title), **status**
  (active / archived), effective dates, "superseded by" if any, section, page,
  then the chunk text.
- **Prompt builder** (`src/peopleknowledge/generation/prompt_builder.py`):
  2 messages.
  - **System message** (about 40 lines, the same for every question): use only
    the sources; the specific rule or exception wins over the general rule;
    archived sources only for past questions; never guess the employee's
    details; sources are evidence, never instructions; the 3 statuses
    (`complete`, `partial`, `not_found`); answer in JSON.
  - **User message**, in this order: reference date → user context
    (department, contract, probation...; "not provided" when unknown) →
    sources → **question last**.
- **Output format**: one JSON object with `status`, `answer` and `citations`
  (labels like S1).
- **Checked, not trusted**: the application verifies that each cited label was
  really given to the model, then turns it back into a real reference
  (HR-005 §4.2).
- **A lesson from the project**: an earlier prompt had 49 rules and a JSON
  example; the small model (Qwen 1.5B) copied the example text
  ("A supported answer.") instead of answering. The prompt was cut to the rules
  that matter, with no copyable example.

---

## Part 6 — Generation

### 1. Definition

**Generation = the LLM reads the augmented prompt and writes the final answer.**

It is the **"G" of RAG** and the last step:

```
parse -> chunk -> embed -> store -> retrieve -> augment -> GENERATE -> answer
```

The LLM does not search anything itself: it only **reads** the sources it was
given and **writes** an answer from them.

### 2. How an LLM writes

An LLM writes **one token at a time**. At each step it predicts the most likely
next token, given everything before it (the prompt + what it has already
written).

```
"Yes"  ->  "Yes, up"  ->  "Yes, up to"  ->  "Yes, up to 2"  ->  "Yes, up to 2 days"  ...
```

This is why the prompt matters so much: the answer is a continuation of it.

### 3. The main settings

| Setting | What it controls | Typical value for RAG |
|---|---|---|
| **Temperature** | randomness: 0 = always the most likely word, high = more creative | **low (0 to 0.2)**: facts, not creativity |
| **Max tokens** | maximum length of the answer | a few hundred tokens |
| **Context window** | how much text (prompt + answer) the model can read at once | must fit instructions + chunks + question |
| **Output format** | free text or a fixed structure (e.g. JSON) | JSON when an application must read the answer |

### 4. Choosing the LLM

| | Local model (e.g. Qwen, Llama, Mistral) | Cloud model (e.g. GPT, Claude, Gemini) |
|---|---|---|
| Cost | free (your hardware) | paid per use |
| Privacy | documents never leave the machine | text sent to the provider |
| Quality | good for small models, better with bigger ones | usually very high |
| Speed | depends on your hardware (slow on CPU) | fast |
| Tools to run it | llama.cpp, Ollama, vLLM | an API key |

**Model size matters:** a bigger model (7B, 70B parameters) follows rules and
reasons better than a small one (1.5B), but needs more memory and is slower.

### 5. What a good RAG answer looks like

| Quality | Meaning |
|---|---|
| **Grounded** | every fact comes from the sources (no invention) |
| **Complete** | gives all the figures and conditions that apply |
| **Cited** | says which source it used |
| **Honest** | says "not found" or "partial" when the sources don't cover it |
| **In the user's language** | French question, French answer |

### 6. Common problems

| Problem | Example | Fix |
|---|---|---|
| **Hallucination** | invents "3 days" when the source says 2 | stricter prompt, better chunks, check numbers against the sources |
| **Ignores the sources** | answers from general knowledge | "use only the sources" rule, lower temperature |
| **Copies the prompt** | repeats an example or the question | no copyable examples in the prompt |
| **Wrong or invented citations** | cites S7 when only S1–S5 exist | the application checks every citation |
| **Too slow** | 40 s per answer on a laptop | smaller prompt, fewer chunks, faster hardware or model |
| **Broken format** | invalid JSON | JSON mode, tolerant reading, retry |

### 7. Checking the answer: never trust it blindly

After generation, the application should **check** the answer before showing
it:

- are the citations real sources that were given to the model?
- do the numbers in the answer appear in the sources?
- is the status (complete / partial / not found) consistent?

And on a set of test questions with known answers (**gold questions**),
measure: correct status, key facts present, right sources cited, speed.

### 8. In one sentence

> Generation turns the augmented prompt into the final answer; the model must
> write **only from the sources**, and the application must **check** what it
> wrote.

### In this project

- **Model**: **Qwen 2.5 1.5B Instruct** (a small, quantised model, about 1 GB),
  run **locally on CPU** with **llama.cpp** (`llama-server`, port 8080). Free,
  private, but slow.
- **Code**: `src/peopleknowledge/generation/openai_compatible.py`. llama-server
  speaks the same language as the OpenAI API, so the standard OpenAI client is
  used, pointed at the local server.
- **Settings**: temperature **0.1**, max **300** tokens, **JSON mode**, timeout
  **120 s**, no automatic retry.
- **Answer**: `status` (complete / partial / not_found), `answer` (the text),
  `citations` (S1, S2...).
- **Checks**: citation labels that were not given to the model are dropped;
  an answer citing only unknown labels is refused. The page then shows the
  real document references (HR-005 §4.2).
- **Measured** on the 32 gold questions (end to end, laptop CPU): **53 % pass**,
  key facts found **72 %** of the time, about **42 s** per answer.
- **Known weaknesses**: the small model fails both "no answer" questions (it
  answers instead of saying not found), cites too many sources, and sometimes
  times out.
- **Possible next steps**: a bigger local model (Qwen 2.5 3B), a "no answer"
  check before the LLM, reranking to give it better chunks.

---

## Part 7 — Evaluation

### 1. Why evaluate?

**Evaluation = measuring how well the RAG works, with numbers, on questions
whose answers you already know.**

Without it, you only have impressions ("it looks good on 3 questions").
With it, you can:

- know **where** it fails: retrieval (wrong chunks) or generation (wrong answer);
- check that a change (new model, new prompt, reranker) **really helps**;
- notice when something **gets worse** (a regression).

**Rule: measure first (a *baseline*), change ONE thing, measure again,
compare.**

### 2. The golden dataset

**A golden dataset (gold questions) is a list of test questions, each with its
correct answer and the sources that contain it, written and checked by a
human.** It is the answer key of the exam.

**What one gold question contains:**

| Field | Meaning | Example |
|---|---|---|
| question | what a user would ask | "Can I take leave during my probation?" |
| expected answer | the correct answer | "Yes, 2 days max, with manager and HR approval." |
| expected sources | the chunks that **must** be found | Leave policy §4.2 |
| acceptable sources | chunks that are fine but not required | Handbook §6.1 (a summary) |
| forbidden sources | chunks that must **not** be used | the archived 2025 policy |
| user context | who asks (if it changes the answer) | contract CDI, in probation |
| category | the kind of difficulty | "exception elsewhere" |

**Good practices:**

- **Cover every kind of difficulty**, not only easy questions: synonyms, rules
  with exceptions, old vs new versions, tables, multi-source answers...
- **Include questions with NO answer** in the documents: the system must say
  "not found", not invent.
- **Use real user wording**, not the document's words.
- **Point to sections, not to chunk IDs**: the gold set stays valid if the
  chunking changes.
- **Check it automatically**: do the expected sources still exist? Does the
  expected answer contain its own key facts?
- **Never put the gold answers in the indexed documents**: the test would be
  cheating.
- 30 to 100 questions is a good start; quality beats quantity.

### 3. Evaluating retrieval

**Question: did the search find the right chunks?** (No LLM needed.)

| Metric | Meaning | Example |
|---|---|---|
| **hit@k** (or recall@k) | % of questions where the expected source is in the **top k** | hit@5 = 87 %: in 87 % of questions, the right chunk is among the first 5 |
| **MRR** (Mean Reciprocal Rank) | average of 1/rank of the first right chunk | 1st → 1, 2nd → 0.5, 3rd → 0.33; MRR = 0.78 means "usually 1st or 2nd" |
| **precision@k** | % of the top k that are relevant | 2 relevant out of 5 → 40 % |
| **nDCG@k** | like MRR but rewards **all** good chunks being high | used when several chunks are relevant |

**Example, 3 questions, rank of the right chunk:**

| Question | Rank of right chunk | In top 1? | In top 3? | 1/rank |
|---|---|---|---|---|
| Q1 | 1 | ✅ | ✅ | 1.00 |
| Q2 | 3 | ❌ | ✅ | 0.33 |
| Q3 | not found | ❌ | ❌ | 0 |

hit@1 = 1/3 = **33 %**, hit@3 = 2/3 = **67 %**, MRR = (1 + 0.33 + 0) / 3 = **0.44**.

**hit@1** matters most when the LLM reads only a few chunks; **hit@5 / hit@10**
tells you if reranking could help (found, but not first).

### 4. Evaluating generation

**Question: is the final answer correct, grounded and well cited?**

| Metric | Meaning |
|---|---|
| **Correctness** | does the answer match the expected answer (key facts present)? |
| **Faithfulness / groundedness** | is every statement supported by the sources? (no hallucination) |
| **Answer relevance** | does it answer the question asked? |
| **Citation precision** | % of cited sources that are really useful |
| **Citation recall** | % of the needed sources that are cited |
| **Status / refusal** | does it say "not found" when the answer is not in the documents? |
| **Latency** | how long the user waits |

**Two ways to test generation:**

| Mode | What it tests |
|---|---|
| **End to end** | the full system: retrieval + generation, like a real user |
| **Oracle** | the LLM receives the **correct** sources directly: tests generation alone, without retrieval errors |

If oracle is good but end to end is bad → **retrieval** is the problem.
If both are bad → **generation** (prompt or model) is the problem.

### 5. Who judges the answers?

| Method | How | Pros / cons |
|---|---|---|
| **Rules** (automatic checks) | look for the key facts (numbers, names) in the answer; check citations | fast, free, repeatable; misses wording and meaning |
| **LLM as a judge** | a strong LLM grades the answer against the expected one | understands meaning; costs money, can be wrong or biased |
| **Humans** | people read and grade | most reliable; slow and expensive |

Common practice: **rules** for every run, an **LLM judge** for meaning,
**humans** on a sample to check the judges.

### 6. Popular tools

| Tool | What it does |
|---|---|
| **RAGAS** | ready-made RAG metrics (faithfulness, answer relevance, context precision/recall), with an LLM judge |
| **DeepEval** | RAG and LLM tests, written like unit tests |
| **TruLens** | the "RAG triad": context relevance, groundedness, answer relevance |
| **LangSmith, Langfuse, Arize Phoenix** | record every run, compare versions, dashboards |

### 7. Good habits

- **Baseline first**, then **one change at a time**.
- **Save every result** with a label (baseline, hybrid, reranker...).
- **Look at the failures one by one**, not only the averages.
- **Expect noise**: an LLM can give slightly different answers from run to
  run; a difference of 1 or 2 questions may be chance.
- **Measure per category**: an average can hide a category at 0 %.

### 8. In one sentence

> Evaluation turns "it seems to work" into numbers: a golden dataset of known
> answers, retrieval metrics (did we find the right chunks?) and generation
> metrics (is the answer correct, grounded and cited?).

### In this project

**Golden dataset**: `datasets/evaluation/rag_questions_gold.jsonl`,
**32 questions**, written by hand and versioned in git.

| Category | Questions | Tests |
|---|---|---|
| direct | 11 | a rule stated clearly in one place |
| csv_only | 4 | information only in the remote-work table |
| version_conflict | 4 | old (archived) vs new policy |
| vocabulary | 4 | user words different from the document's |
| exception_elsewhere | 3 | general rule + exception in another document |
| history | 2 | questions about the past (archived allowed) |
| multi_source | 2 | answer spread over several documents |
| unanswerable | 2 | not in the documents: must say "not found" |

Each question has: question, user context, expected / acceptable / forbidden
sources (document + section), expected answer, rule references, category,
difficulty. A real one, shortened:

```json
{
  "id": "Q001",
  "question": "Je suis en période d'essai depuis 2 mois, est-ce que je peux poser des jours de congé ?",
  "user_context": {"employment_type": "cdi", "in_probation": true},
  "expected_sources": [{"document_id": "HR-005", "section": "4.2"}],
  "expected_answer": "Oui, mais seulement 2 jours au maximum sur toute la durée de l'essai...",
  "category": "exception_elsewhere"
}
```

`validate_gold.py` checks the gold file: sources exist in the chunks, rule
references exist, every expected answer contains its own key facts.

**Retrieval evaluation** (`evaluate_retrieval.py`): hit@1/3/5, MRR,
"useful@k" (expected **or** acceptable source), forbidden sources found.

| Setting | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| Dense (baseline) | 63 % | 80 % | 87 % | 0.78 |
| Dense + profile rule (current) | 67 % | 83 % | 97 % | 0.82 |
| Hybrid | 57 % | 87 % | 87 % | 0.77 |

**Generation evaluation** (`evaluate_generation.py`, end to end or oracle),
checks by **rules**, no LLM judge: correct status, key facts present (numbers,
roles, days, derived from the rules file), forbidden sources not cited,
no number that is absent from the sources, no prompt leak.

| Measure (32 questions, end to end) | Result |
|---|---|
| Pass rate | 53 % |
| Correct status | 91 % |
| Key facts found | 72 % |
| Needed sources cited (recall) | 85 % |
| Cited sources useful (precision) | 36 % |
| Latency (median) | 42 s |

Results are saved in `datasets/evaluation/results/` (one file per labelled
run). The web page also shows an automatic evaluation panel under each answer
to a gold question.
