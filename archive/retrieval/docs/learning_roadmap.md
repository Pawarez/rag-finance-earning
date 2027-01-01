# Learning Roadmap — Financial RAG (ภาษาไทย)

แนวทางนี้แบ่งการพัฒนาเป็น 10 stages เพื่อเข้าใจตั้งแต่การแทนข้อความด้วย vector ไปจนถึงการวัดคุณภาพของ Financial RAG ให้ลงมือเขียนเอง ปิด checklist ของ stage ปัจจุบันหลังทดสอบผ่าน แล้วค่อยเริ่ม stage ต่อไป ใน session แรกมีเพียง scaffold และ mock data พร้อมใช้งาน

## Stage 01 — Text Embedding

### What / Why

Text Embedding คือการแปลงข้อความเป็น dense vector ที่มีจำนวนมิติคงที่ เช่นข้อความหนึ่งประโยคอาจถูกแทนด้วย `[0.12, -0.31, 0.08, ...]` แต่ละตำแหน่งเป็นค่าที่ model เรียนรู้จาก training ไม่สามารถชี้ว่ามิติหนึ่งหมายถึง revenue หรือ fiscal year โดยตรง ระยะหรือมุมระหว่าง vectors ช่วยประมาณความใกล้เคียงด้านความหมาย ทำให้ search เจอคำว่า “sales” ถึงแม้ query ใช้ “revenue”

สำหรับ financial text คำที่ใกล้กันทางความหมายอาจต้องการหลักฐานต่างกัน เช่น total revenue, cost of revenue, deferred revenue และตัวเลข FY2023/FY2024 ดังนั้น embedding เป็นเครื่องมือช่วยค้นหา หลักฐานต้นฉบับและ metadata ยังจำเป็นต่อการตรวจปี หน่วย และตัวเลข

### How it works

```mermaid
flowchart LR
    A[Financial sentence] --> B[Tokenizer]
    B --> C[Transformer token representations]
    C --> D[Pooling]
    D --> E[384-dimensional sentence vector]
    E --> F[L2 normalization]
```

Tokenizer แบ่งข้อความเป็น token IDs, Transformer สร้าง representation ที่ขึ้นกับบริบทของแต่ละ token, pooling รวม representation เหล่านั้นเป็น vector เดียว แล้วอาจทำ normalization ให้ความยาว vector เป็น 1 โมเดล `sentence-transformers/all-MiniLM-L6-v2` สร้าง embedding 384 dimensions โดยใช้ pretrained Transformer และ mean pooling; configuration ของโมเดลนี้จำกัดความยาว input ไว้ที่ 256 tokens อ่าน [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

### Input / Output

- Input: `list[str]` จำนวน N ประโยค เช่น financial facts หรือคำถาม
- Output: matrix ขนาด `(N, 384)` เมื่อ encode เป็น `np.ndarray` แบบ `float32` โดยปกติแถวหนึ่งแทนข้อความหนึ่งชิ้น ถ้าส่ง string เดียวอาจได้ array ขนาด `(384,)`
- Metadata และตัวเลขใน source text ยังอยู่ใน chunk สำหรับใช้อ้างอิงภายหลัง

### Mathematics

Vector ขนาด d มิติ เขียนเป็น $v=(v_1, v_2, \ldots, v_d)$ ค่าแต่ละตัวคือ coordinate ใน embedding space ขนาด L2 คำนวณได้จาก $\lVert v\rVert_2=\sqrt{\sum_{i=1}^d v_i^2}$ ถ้า $v$ ไม่ใช่ zero vector ให้ normalized vector เป็น $\hat v=v/\lVert v\rVert_2$

ตัวอย่างแบบ 2 dimensions `v = [3, 4]` มี norm = 5 ดังนั้น normalized vector คือ `[0.6, 0.8]` ที่มี norm = 1 ผลรวมกำลังสองของแต่ละ coordinate เท่ากับ 1 normalization คงทิศทางของ vector ไว้ ตัวอย่างนี้เป็นตัวเลขสมมติเพื่ออธิบายคณิตศาสตร์

Cosine similarity (จะเขียนเองใน Stage 03) วัดทิศทางที่ใกล้กันด้วย $\cos(\theta)=\hat u \cdot \hat v$ ค่าใกล้ 1 หมายถึงทิศทางคล้ายกันมาก สำหรับ normalized vectors ใช้ dot product ได้ทันที ค่า similarity ไม่ใช่ probability ของความถูกต้อง

### Python libraries

- `sentence_transformers.SentenceTransformer` สำหรับโหลด pretrained embedding model และ `encode()`
- `numpy` สำหรับตรวจ shape, dtype, sample values, finite values และ L2 norm
- Python built-ins เช่น `print` และ `len`

### Implementation checklist (แบบฝึกหัดแรก)

- [ ] เปิด terminal ใน `retrieval/` และ activate `.venv` ตาม README
- [ ] สร้าง `experiments/baseline/stage01_embeddings.py` เป็นไฟล์ทดลอง
- [ ] Import `SentenceTransformer` และ NumPy แล้วศึกษา constructor ใช้ model ID จาก config และกำหนด `device="cpu"` (ในแบบฝึกหัดแรกสามารถใส่ model ID ลงใน script ชั่วคราวเพื่อสำรวจ API ได้)
- [ ] สร้าง list ของประโยคจากตัวอย่างด้านล่าง ลอง `model.encode(sentences, normalize_embeddings=True)` แล้วตรวจ shape, dtype และค่าประมาณห้ามิติแรกของแต่ละ vector
- [ ] ตรวจ norm ของแต่ละแถวด้วย `np.linalg.norm(..., axis=1)` และตรวจด้วย `np.isfinite` ว่าทุกค่าเป็น finite
- [ ] ใช้ `model.similarity` สำรวจความคล้ายของทุกคู่ข้อความ แล้วแสดง matrix พร้อม label ของแต่ละแถวและคอลัมน์
- [ ] ทดลอง encode ครั้งเดียวโดยไม่ normalize แล้วเปรียบเทียบ norm กับ normalized embeddings
- [ ] จด observation เรื่องความคล้าย ความแตกต่างของ fiscal year และ limitation ไว้ในโน้ตการทดลอง

ใช้ประโยคฝึกต่อไปนี้เพื่อเปรียบเทียบ (คำถามและข้อความสมมติ)

| ID | Text | สิ่งที่ต้องสังเกต |
| --- | --- | --- |
| A | Microsoft reported total revenue of $250,000 million in FY2024. | Reference |
| B | Microsoft's total sales in fiscal 2024 were $250 billion. | Paraphrase + เปลี่ยนหน่วย |
| C | Microsoft's total revenue was $220,000 million in FY2023. | คำคล้ายกันและปีต่างกัน |
| D | Microsoft paid cash dividends in FY2024. | คนละ financial metric |
| E | What is the weather forecast for tomorrow? | Unrelated |

คำใบ้เรื่อง API ที่ต้องทดลองทีละส่วน (ใช้ตัวแปรจาก script ที่คุณสร้างเอง)

```python
# Inspect the embedding matrix that you encoded.
print(embeddings.shape)
print(embeddings.dtype)
print(embeddings[0][:5])
```

การแสดง matrix ความคล้ายสามารถใช้ `model.similarity(embeddings, embeddings)` แปลงผลเป็น NumPy เพื่อเข้าถึงตำแหน่ง `[i, j]` แล้วลองหาว่า A ใกล้กับ B หรือ C มากกว่ากัน จงเขียนส่วนโหลด model, encode, loop แสดงผล และการตรวจสอบด้วยตัวเอง

### Testing procedure / Expected results

- [ ] Encode ทั้ง 5 ประโยคได้ array shape `(5, 384)`; sample values เป็นตัวเลข finite (ค่าจริงจะขึ้นกับ model และ software version)
- [ ] Norm ของ normalized vectors ใกล้ 1 ภายใน tolerance เช่น `1e-5`
- [ ] Similarity matrix ขนาด `(5, 5)` และ diagonal ใกล้ 1 ทดสอบ symmetry โดยเทียบกับ transpose
- [ ] คาดว่า financial paraphrase A/B จะมี similarity สูงกว่า A/E ให้ตรวจผลจริงและบันทึก หาก C สูงกว่า B ให้วิเคราะห์ผลของ wording, fiscal year และ unit
- [ ] ทดลองเปรียบเทียบประโยคเดียวกันกับตัวเองและประโยคที่เปลี่ยนเฉพาะปีหรือจำนวนเงิน แล้วอธิบายว่าทำไม semantic similarity อย่างเดียวจึงไม่พอสำหรับ financial evidence

ผลลัพธ์ที่คาดไว้เป็นเงื่อนไขทดสอบเชิงโครงสร้างและสมมติฐานเชิงความหมาย คะแนน similarity จริงต้องมาจากการรันของคุณ

### Common mistakes

- คิดว่า embedding dimension คือจำนวนคำหรือ token ในประโยค เพราะ dimension ของ model คงที่ 384
- เปรียบเทียบ vectors จากคนละ embedding model หรือ preprocess คนละแบบ
- คิดว่า similarity สูงหมายถึงตัวเลข ปี และหน่วยถูกต้องเสมอ
- Normalize vector ที่มี norm เป็น 0 หรือ normalize ทั้ง matrix แทนที่จะทำทีละแถว
- ใช้ GPU โดยไม่ได้ตั้งใจจนไปแย่ง VRAM กับ Ollama

### Official documentation

- [Sentence Transformers Quickstart](https://sbert.net/docs/quickstart.html)
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Semantic Textual Similarity](https://sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html)
- [NumPy norm](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html)

## Stage 02 — Sentence Transformers

### What / Why

ใช้ pretrained Transformer encoder ที่ฝึกให้ข้อความที่มีความหมายใกล้กันอยู่ใกล้กันใน vector space ห่อ API ให้ใช้ซ้ำได้สำหรับ documents และ queries พร้อมตรวจ input ที่ยาวเกิน model limit เมื่อเทียบกับ generative LLM encoder จะคืน fixed-size vector เพื่อ search ส่วน LLM จะทำนาย token ต่อเนื่องเพื่อสร้างคำตอบหรือเหตุผลทางการเงิน ทั้งสองมี tokenizer และ architecture ที่อาจต่างกัน

### How / Mathematics

Tokenizer แปลงข้อความเป็น IDs และ attention mask, Transformer สร้าง hidden state $h_i$ สำหรับแต่ละ token, mean pooling ใช้ $v=\sum_i m_i h_i / \sum_i m_i$ โดย mask $m_i$ กัน padding จากนั้นใช้ L2 normalization Batch encoding ทำหลายข้อความในหนึ่งรอบ โดยใช้ padding และ attention mask Maximum sequence length ของ MiniLM คือ 256 tokens ตาม model card ถ้า input ยาวกว่านี้ `encode()` อาจ truncate ทำให้ตัวเลขหรือหัวตารางท้าย chunk หายไป

### Input / Output and libraries

Input คือ string เดียวหรือหลาย chunks ที่ validate แล้ว Output คือ embeddings matrix, token lengths และ warning ของ chunk IDs ที่ยาวเกิน limit ใช้ `sentence-transformers`, `numpy`, `pydantic`, `json` และ `PyYAML`

### Implementation and testing checklist

- [ ] สร้าง schema `Chunk` และ `ChunkMetadata` ใน `src/loading/schema.py` และ JSONL loader ที่แจ้ง line number ของข้อมูลผิด, IDs ซ้ำ และ text ว่าง
- [ ] อ่าน model ID, device, batch size และ normalization จาก `configs/baseline.yaml` แล้วสร้าง reusable encoder ใน `src/embedding/embedder.py` โดยโหลด model ครั้งเดียว
- [ ] อ่าน `model.max_seq_length` และ tokenize โดยปิด truncation สำหรับการนับความยาวรวม special tokens เพื่อแจ้ง warning ก่อน encode เก็บ text และส่งปัญหา chunking ให้ teammate
- [ ] ทดสอบ string เดียว, list 20 chunks และ long text ที่เกิน limit
- [ ] ทดสอบ batch กับ single encoding ด้วย `np.allclose` และ tolerance สมเหตุสมผล รวมถึงข้อมูล invalid, blank input และ duplicate IDs

Expected results คือ shape `(20, 384)` สำหรับ mock dataset; warning สำหรับ long inputs; output ของ single/batch ใกล้กัน และ loader รายงาน invalid records โดยไม่ส่ง ground truth เข้า encoder

Common mistakes ได้แก่ นับคำแทน token, โหลด model ใหม่ทุก query, เปลี่ยน pooling/model ระหว่าง index กับ query, ไม่เก็บ metadata ที่ถูกต้อง และ truncate input โดยไม่รู้ตัว

Official documentation: [Computing Embeddings](https://www.sbert.net/examples/sentence_transformer/applications/computing-embeddings/README.html), [SentenceTransformer API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html), [Pydantic models](https://docs.pydantic.dev/latest/concepts/models/)

## Stage 03 — Cosine Similarity

### What / Why

Cosine Similarity เปรียบเทียบมุมของ embeddings เพื่อ rank financial chunks ให้เข้าใจ ranking แบบ exact ก่อนใช้ vector database

### How / Mathematics

Dot product $u\cdot v=\sum_i u_iv_i$; magnitude $\lVert u\rVert_2=\sqrt{\sum_i u_i^2}$; cosine similarity $s=(u\cdot v)/(\lVert u\rVert_2\lVert v\rVert_2)$ อยู่ระหว่าง -1 ถึง 1 สำหรับ nonzero vectors; cosine distance $d=1-s$ ค่ายิ่งต่ำยิ่งใกล้ เมื่อ vectors normalize แล้วใช้ $s=u\cdot v$ ตัวอย่าง `[1, 0]` กับ `[0, 1]` ได้ 0 และกับ `[-1, 0]` ได้ -1

### Input / Output and libraries

Query vector `(D,)` กับ document matrix `(N,D)` → similarity array `(N,)` และ chunk IDs ที่ sort descending ใช้ NumPy และ `sklearn.metrics.pairwise.cosine_similarity` สำหรับ cross-check

### Implementation and testing checklist

- [ ] เขียน cosine similarity จาก `np.dot` และ `np.linalg.norm` โดยกำหนดวิธีจัดการ zero vector และ dimension mismatch อย่างชัดเจน
- [ ] สร้าง query embedding แล้วคำนวณ score กับทุก chunk ใน NumPy โดยยังไม่ใช้ Chroma
- [ ] Rank แบบ descending score และใช้ chunk ID เป็น tie-break ที่คงที่
- [ ] เทียบกับ scikit-learn สำหรับ nonzero vectors แล้วทดสอบ same/orthogonal/opposite vectors และ invalid input
- [ ] ทดสอบ ranking จาก mock query เก็บลำดับจริงไว้เป็น exact reference สำหรับ Stage 04

Expected results คือ cosine scores สอดคล้องกับตัวอย่างทางคณิตศาสตร์และ established library ภายใน tolerance, ทุก chunk ถูกให้คะแนน และ relevant chunk มีโอกาสอยู่ในอันดับสูงโดยต้องตรวจจากผลจริง

Common mistakes ได้แก่ sort similarity ascending, หาร norm เพียงตัวเดียว, ปะปน similarity และ distance, broadcasting ผิด axes และคิดว่าระยะเป็นเปอร์เซ็นต์ความมั่นใจ

Official documentation: [NumPy dot](https://numpy.org/doc/stable/reference/generated/numpy.dot.html), [scikit-learn cosine_similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html)

## Stage 04 — Vector Database

### What / Why

Vector database จัดเก็บ vectors, original text, IDs และ metadata พร้อม index เพื่อค้นหา nearest neighbors ได้เร็วขึ้น โดยไม่ต้อง encode documents ใหม่ทุกครั้งที่มีคำถาม

### How / Mathematics

Exact search เปรียบเทียบ query กับ N vectors ทุกตัว ใช้เวลาประมาณ $O(ND)$ สำหรับ d-dimensional vector HNSW เป็น ANN graph ที่มีหลายชั้น ค้นหาจากชั้นบนที่มีจุดน้อยแล้วลงมาชั้นล่างเพื่อหา candidates ด้วยระยะ cosine ลดจำนวน vector comparisons โดยอาจพลาดบาง nearest neighbors จึงต้องวัดคุณภาพเทียบกับ exact search และบันทึก index parameters

### Input / Output and libraries

Input คือ validated chunks พร้อม vectors `(N,D)` และ configuration Output คือ persistent collection ใน `storage/chroma/` กับ index metadata/manifest ใช้ `chromadb`, NumPy, `hashlib`, `json`, `pathlib`

### Implementation and testing checklist

- [ ] สร้าง `PersistentClient` ใน `src/indexing/vector_store.py` และ collection ที่ configure cosine distance ตาม API ของ Chroma version ที่ติดตั้ง
- [ ] ส่ง embeddings ที่สร้างเองอย่าง explicit พร้อม `ids`, `documents` และ metadatas เก็บ `doc_id` และ `fiscal_years` แบบ lossless (ตรวจ version ว่ารองรับ arrays หรือจำเป็นต้อง serialize JSON)
- [ ] ตรวจ duplicate IDs จาก loader และ upsert stable IDs เพื่อให้ index ซ้ำแล้ว record count คงเดิม
- [ ] สร้าง manifest จาก dataset hash, embedding model/revision, dimension และ normalization/distance เพื่อ reuse ได้อย่างปลอดภัย
- [ ] ออกแบบ rebuild ที่สร้าง collection ใหม่เมื่อต่างจาก manifest; เมื่อยืนยันว่าพร้อมจึงเปลี่ยนไป collection ใหม่
- [ ] ทดสอบปิดแล้วเปิด index, count, metadata round-trip, re-index ครั้งที่สอง และ model/dataset mismatch
- [ ] เทียบ ANN Top-K กับ exact Top-K จาก Stage 03 โดยคำนวณ overlap/K

Expected results คือ 20 unique records เปิดใหม่ได้โดยไม่ document embedding ซ้ำ; cosine distance ค่ายิ่งต่ำยิ่งใกล้; ผล ANN ใกล้เคียง exact reference โดยรายงาน overlap จริง

Common mistakes ได้แก่ ใช้ default distance/embedding function คนละตัวกับ config, สร้าง ID ใหม่ทุกครั้ง, เก็บปีเป็น string แล้ว filter แบบ substring, และ reuse index เก่าหลังแก้ text/model

Official documentation: [Chroma collection configuration](https://docs.trychroma.com/docs/collections/configure), [Query and Get](https://docs.trychroma.com/docs/querying-collections/query-and-get), [Updating data](https://docs.trychroma.com/docs/collections/update-data)

## Stage 05 — Top-K Semantic Search

### What / Why

Dense retrieval คือการแปลง query เป็น vector แล้วเลือก K chunks ใกล้ที่สุดเพื่อส่งเป็นหลักฐานให้ system ลดการใช้ context และ token ของ LLM

### How / Mathematics

$\mathrm{TopK}(q)=\operatorname{arg\,topK}_i\;s(q,d_i)$ สำหรับ cosine similarity หรือเลือก K ค่า distance ต่ำสุด Chroma รับ `query_embeddings`, `n_results=5` และคืน ranked records ใช้ $K_{eff}=\min(K,N)$ เพื่อให้รองรับ corpus เล็ก

### Input / Output and libraries

Input เป็น natural-language question, `top_k` และ collection Output เป็น ordered list มี rank (เริ่ม 1), chunk ID, cosine distance, text, company, fiscal years, filing year, section, source URL และ doc ID ใช้ Sentence Transformers, Chroma, Pydantic

### Implementation and testing checklist

- [ ] เพิ่ม `search(question, top_k)` ใน `src/retrieval/dense.py` ใช้ encoder เดียวกับ index
- [ ] แบบฝึกหัด CLI รับ query แล้วแสดง Top-5 results พร้อม metadata และ label `cosine_distance`
- [ ] ทดสอบ direct query, paraphrase, ต่างปี, multi-year และ unanswerable query (ตรวจ ranked results เท่านั้น)
- [ ] ทดสอบ K=1/5/มากกว่า corpus, K ไม่เป็นบวก, empty query, empty index และ query dimension mismatch
- [ ] ตรวจว่าระบบทำงานโดยไม่ต้องเรียก Ollama, rank ไม่ซ้ำ และผลลัพธ์เรียง distance จากน้อยไปมาก

Expected results คือ Top-5 ranked chunks จาก mock corpus พร้อมข้อมูลอ้างอิงครบ Direct question ควรมี correct fact ในผลลัพธ์เป็นสมมติฐานที่จะวัดจริงใน Stage 06 Unanswerable query อาจยังได้ neighbors เสมอ

Common mistakes ได้แก่ ใช้ query model ต่างจาก document model, เรียก LLM ใน retrieval, drop original metadata, assume Top-K neighbors มีคำตอบแน่นอน และตั้ง K โดยไม่วัดผล

Official documentation: [Chroma Query and Get](https://docs.trychroma.com/docs/querying-collections/query-and-get), [Sentence Transformers Quickstart](https://sbert.net/docs/quickstart.html)

## Stage 06 — Retrieval Evaluation

### What / Why

เปรียบเทียบ ranked chunk IDs กับ relevant IDs จาก ground truth เพื่อวัดความสามารถในการนำหลักฐานมาให้ LLM โดยแยกจาก generation accuracy รองรับคำถาม direct, paraphrase, multi-year, multiple evidence และ unanswerable

### How / Mathematics

ให้ $R$ เป็น set ของ relevant chunk IDs และ $L_k$ เป็น ranked list ของผลลัพธ์ unique ถึงตำแหน่ง k กำหนด k เป็น cut-off เดียวกันทุกวิธี (baseline 5) ตำแหน่งที่ไม่มีผลลัพธ์ถือว่า nonrelevant หาก corpus เล็กกว่า k ให้บันทึก effective K แต่ยังใช้ cut-off ที่กำหนดกับ denominator ของ precision

- Precision@K = $|L_k\cap R|/k$
- Recall@K = $|L_k\cap R|/|R|$
- Hit Rate@K = 1 เมื่อ $|L_k\cap R|>0$ นอกนั้น 0; ค่า aggregate คือ mean
- RR@K = $1/r$ เมื่อ relevant chunk แรกอยู่ rank r ภายใน k; 0 เมื่อไม่พบ; MRR@K คือ mean reciprocal rank
- $DCG@K=\sum_{i=1}^k rel_i/\log_2(i+1)$ โดย binary $rel_i\in\{0,1\}$; $nDCG=DCG/IDCG$ ซึ่ง IDCG คือการเรียง relevance ที่ดีที่สุดภายใต้ K
- Complete Evidence Recall@K = 1 เมื่อ set ของ required chunk IDs เป็น subset ของ $L_k$ และ 0 หากขาดอย่างน้อยหนึ่ง chunk; aggregate คือสัดส่วนคำถามที่ได้หลักฐานครบ
- Retrieval latency = $(t_{end}-t_{start})\times1000$ milliseconds ตั้งแต่ encode query จนได้ results ใช้ `time.perf_counter()`

ตัวอย่าง R={A,B}, ranked list [X,B,Y,A,Z] มี P@5=2/5, Recall@5=1, Hit=1, RR=1/2, Complete Evidence Recall=1 และ DCG=$1/\log_2(3)+1/\log_2(5)$ หารด้วย IDCG=$1+1/\log_2(3)$

### Input / Output and libraries

Input คือ ranked IDs ต่อ `question_id` และ ground truth จาก evaluator เท่านั้น Output คือ per-question และ aggregate JSONL/CSV, latency distributions และ metrics จำแนกตาม category ใช้ `numpy`, `math`, `csv`, `json`, `time`, `pytest` และ scikit-learn nDCG เพื่อ cross-check (binary relevance)

### Implementation and testing checklist

- [ ] สร้างฟังก์ชัน metric ใน `src/evaluation/retrieval_metrics.py` แล้วเขียน pytest เทียบกับตัวอย่างด้านบน
- [ ] ทดสอบ no hit, hit rank1, overlapping multi-evidence, duplicate IDs (ป้องกันการนับซ้ำ), K>จำนวน retrieved และ empty result
- [ ] โหลด questions และ ground truth แยกจาก corpus แล้วส่งเพียง query string ไป retrieval; join ID หลังได้ results
- [ ] แยก unanswerable questions ที่มี R ว่างออกจาก ranking metric denominators; เก็บ scores/ranks ของกลุ่มนี้เพื่อศึกษาการ abstain ใน Stage 08
- [ ] บันทึกผล per-question/aggregate ที่ `experiments/baseline/results/<run_id>/` เป็น JSONL และ CSV ทั้งสองแบบ พร้อม config และ latency
- [ ] รันกับ synthetic fixture ตรวจผลและให้ teammate เตรียม verified relevance/required IDs ก่อนการทดลองจริง บันทึก hardware และ warm-up

Expected results คือ metric อยู่ในช่วง [0,1], tests สำหรับ hand-computed examples ผ่าน, run files มี 13 rows โดย 10 answerable มี ranking metrics และ 3 unanswerable แยกป้ายกำกับ คะแนนจริงขึ้นกับ retrieval

Common mistakes ได้แก่ หาร Recall ด้วย K, ใช้ MRR เป็น recall, นับ irrelevant documents ที่มี ID ซ้ำ, ให้ empty required set ของ unanswerable ได้ perfect score, และปรับ model จาก test set แล้วรายงานเป็น final result

Official documentation: [scikit-learn nDCG](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html), [Sentence Transformers InformationRetrievalEvaluator](https://sbert.net/docs/package_reference/sentence_transformer/evaluation.html), [pytest](https://docs.pytest.org/en/stable/)

## Stage 07 — Context Preparation

### What / Why

แปลง ranked chunks เป็น context ที่ LLM อ่านง่าย มี evidence ID และที่มาอย่างครบถ้วน โดยควบคุม token budget เหมาะกับ small model และจัดลำดับ evidence ตาม retrieval rank

### How / Mathematics

Context window ของ generative model ต้องครอบคลุม system instructions, question, evidence, template overhead และ reserved output ใช้สมการโดยประมาณ $B_{evidence}\le W-B_{system}-B_{question}-B_{template}-B_{output}$; ใช้ min กับ `max_evidence_tokens` ที่กำหนดใน config และเก็บ safety margin สำหรับ estimator ถ้ายังไม่มี exact Qwen tokenizer ตรวจ `prompt_eval_count` จริงจาก Ollama หลัง generation

### Input / Output and libraries

Input question + ranked results + context budget → formatted evidence และ mapping `E1 -> chunk_id, text, metadata`, context length (characters/estimated tokens) กับ dropped IDs ใช้ Python string/list/dict, Hugging Face tokenizer ที่ตรงกับ Qwen หากใช้ได้ และ PyYAML

### Implementation and testing checklist

- [ ] ใน `src/generation/prompt.py` เลือกจาก high rank ไป low rank, deduplicate ตาม IDs และ duplicate evidence ที่แท้จริง คง rows ที่จำนวนเงินเหมือนกันแต่คนละปี/metric ไว้
- [ ] ทำ format เช่น `[E1] Microsoft | FY2024 | Item 8 | <original text>` เก็บ doc ID และ source URL ใน mapping
- [ ] วัด estimated tokens ของ assembled context, สร้าง budget test ที่ context ยาวเกินกำหนด เลี่ยงการตัดข้อความกลางค่าเงินหรือแถว financial table
- [ ] สร้าง evidence IDs หลังเลือก chunks แล้วและเก็บ rejected/truncated IDs ให้ตรวจสอบได้
- [ ] ทดสอบ empty context, repeated chunk IDs, multi-year metadata, budget ตึงเกินไป และ evidence mapping round-trip

Expected results คือ E1–E5 map กลับไปยัง chunk ID ได้อย่างถูกต้อง, ไม่มี duplicate ID และ context อยู่ภายใน budget โดยบันทึก estimated tokens เทียบกับ actual prompt tokens เมื่อมี LLM

Common mistakes ได้แก่ ใช้ tokenizer ของ MiniLM นับ Qwen tokens โดยถือว่าเท่ากัน, ใช้ max input ทั้งหมดจนไม่มี output reserve, ลบ evidence ข้ามปีเพราะคล้ายกัน และทิ้ง source metadata

Official documentation: [Ollama context length](https://docs.ollama.com/context-length), [Hugging Face tokenizers](https://huggingface.co/docs/transformers/main_classes/tokenizer), [Ollama usage metrics](https://docs.ollama.com/api/usage)

## Stage 08 — Prompt Engineering and Ollama

### What / Why

Grounded Generation สร้างคำตอบจากหลักฐานที่ retrieval ส่งมา พร้อม citation และการแจ้ง insufficient information เมื่อหลักฐานไม่เพียงพอ เพื่อศึกษาความสามารถในการ reasoning ของ small model

### How / Mathematics

Ollama ให้ local API `POST /api/generate` ส่ง model, system prompt, user prompt, structured JSON schema, `stream=false`, `options.temperature=0` และ config ที่เกี่ยวข้อง (ตรวจ `think=false` และ `num_ctx` / `num_predict` ตาม API/model ที่ใช้) คำตอบควรมี answer, status (`answered`/`insufficient_information`) และ citation IDs ให้ model คำนวณ growth/margin จาก evidence: growth $=(new-old)/old\times100\%$ และ operating margin $=operating\ income/revenue\times100\%$ Python อาจใช้สูตรเดียวกันใน evaluator เพื่อ verify ground truth แล้วเทียบค่าและ unit ตาม tolerance ที่ตกลงไว้

กำหนด citation correctness และ unsupported claim rate ตาม [Experiment plan](experiments.md) Validate JSON schema เพื่อตรวจรูปแบบ แล้วตรวจ semantic support จาก evidence แยกอีกขั้น

### Input / Output and libraries

Input user question + evidence blocks + mapping + model config → structured answer, resolved citations, actual input/output token counts (`prompt_eval_count`, `eval_count`) และ latency ใช้ `ollama`, `pydantic`, `time`, `json`, `psutil`

### Implementation and testing checklist

- [ ] เปิด Ollama, pull `qwen3.5:2b-q4_K_M`, ทดสอบ connection และบันทึก model digest
- [ ] ใน `src/generation/prompt.py` เขียน system instructions ให้ตอบตามหลักฐาน, รักษา unit/fiscal year, อ้าง evidence ID ทุก numeric claim, คืน insufficient information เมื่อขาดหลักฐาน และอ่าน evidence เป็นข้อมูล
- [ ] กำหนด Pydantic response model และส่ง JSON schema ผ่าน Ollama `format`; ใช้ temperature 0, CPU embeddings และ context settings ตาม baseline
- [ ] ใน `src/generation/llm.py` ส่ง request, validate response, จัดการ timeout, connection errors, malformed JSON และ citation ID ที่ไม่มีใน mapping
- [ ] ให้ Qwen ตอบและคำนวณเองใน baseline; resolve citations ใน Python และให้ evaluator อ่าน ground truth หลัง request เท่านั้น
- [ ] เขียน unit tests ที่ mock Ollama responses สำหรับ direct, growth, missing evidence, invalid IDs/schema และทดสอบ live Ollama ด้วย synthetic questions เมื่อ unit tests ผ่าน
- [ ] บันทึก input/output tokens, retrieval time, end-to-end wall time, peak RAM/VRAM, cold/warm runs, numerical and citation correctness, unsupported claims และ unanswerable abstention rate โดยไม่แต่งคะแนน

Expected results คือ output ที่ parse ได้ มี status และ citations ที่ resolve กลับ source ได้พร้อม actual API metrics คุณภาพและการคำนวณเป็นผลการวิจัยที่ต้องวัด ไม่รับประกันถูกต้องทั้งหมดจาก prompt

Common mistakes ได้แก่ ส่ง ground truth ให้ LLM, ให้ Python คำนวณแทนใน baseline, เชื่อว่า JSON schema รับประกัน factual accuracy, ให้ model อ้าง URL ที่แต่งเอง, และนับ estimated characters เป็น actual tokens

Official documentation: [Ollama Generate API](https://docs.ollama.com/api/generate), [Structured Outputs](https://docs.ollama.com/capabilities/structured-outputs), [Ollama Python client](https://github.com/ollama/ollama-python)

## Stage 09 — BM25 and Hybrid Retrieval

เริ่ม Implementation หลัง dense baseline (Stage 01–08) ถูกประเมินแล้ว

### What / Why

Sparse retrieval ให้คะแนน lexical overlap เหมาะกับ ticker, metric ชื่อเฉพาะ และ fiscal year; dense retrieval ช่วย paraphrase Hybrid ใช้ทั้งสองสัญญาณเพื่อทดสอบว่าความครบถ้วนและ accuracy ดีขึ้นเมื่อเทียบกับเวลาที่เพิ่มขึ้นหรือไม่

### How / Mathematics

Term frequency-inverse document frequency (TF-IDF) ให้น้ำหนักจากความถี่คำใน document กับความหายากของคำนั้นใน corpus BM25 ปรับ saturation และ document length: $\mathrm{score}(q,d)=\sum_{t\in q} IDF(t)\frac{f(t,d)(k_1+1)}{f(t,d)+k_1(1-b+b|d|/avgdl)}$; ตัวอย่าง IDF แบบบวกคือ $\log(1+(N-n_t+0.5)/(n_t+0.5))$

Reciprocal Rank Fusion ใช้ลำดับแทนการบวก scores ที่มี scale ต่างกัน $RRF(d)=\sum_{m:d\in L_m}1/(c+rank_m(d))$ เช่น rank constant c=60 และ rank เริ่ม 1

### Input / Output and libraries

Input query, K, corpus และ dense index → BM25, dense และ RRF ranked lists ที่ใช้ contract เดียวกัน ใช้ `collections.Counter`, `math`, NumPy และ Chroma; สามารถพิจารณา `rank-bm25` ภายหลังเพื่อ cross-check

### Implementation and testing checklist

- [ ] เพิ่ม tokenizer ที่รักษาปี, ticker และ terminology, คำนวณ tf/df/avgdl และ BM25 ใน `src/retrieval/sparse.py`
- [ ] ใช้ dense retriever เดิม; เพิ่ม `src/retrieval/hybrid.py` รวม candidate IDs ด้วย RRF, deterministic tie-break และเลือก Top-5
- [ ] ทำ hand-computed unit tests สำหรับ BM25 และ RRF, overlap, document ที่มีเฉพาะ retriever เดียว และ empty ranking
- [ ] รัน dense/BM25/hybrid กับ corpus, questions, truth และ metrics เดียวกัน วัดทั้ง candidate depth และ final Top-K รวม latency/resources
- [ ] บันทึก manifest และ results ใน experiment directories; เลือก parameter ด้วย tuning split ที่กำหนดล่วงหน้า

Expected results คือ ranked lists ที่ไม่ซ้ำและ RRF scores ถูกต้อง; การเปลี่ยนแปลง retrieval และ generation quality จะสรุปจากผลจริง

Common mistakes ได้แก่ บวก BM25 score กับ cosine distance โดยตรง, ใช้ rank เริ่ม 0, ปรับ parameters จาก held-out benchmark, และเปรียบเทียบด้วย candidate depth ที่ต่างกันโดยไม่บันทึก

Official documentation: [Elasticsearch BM25](https://www.elastic.co/docs/reference/elasticsearch/index-settings/similarity), [Reciprocal Rank Fusion](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion), [scikit-learn TF-IDF](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting)

## Stage 10 — Reranking and Metadata Filtering

เริ่มหลังการทดลองก่อนหน้าพร้อมผลประเมินแล้ว

### What / Why

Cross-Encoder ประเมิน relevance ของ query กับ candidate text ร่วมกัน มักมีต้นทุนสูงกว่า bi-encoder จึงเริ่มจาก 20 candidates และเลือก 5 หลัง rerank Metadata Filtering ใช้ constraints จาก query เช่น company, fiscal year, statement section เพื่อช่วยจัดการ financial context ที่คำเหมือนกันแต่คนละบริษัทหรือปี

### How / Mathematics

Reranker ให้ score $s_i=f(q,d_i)$ กับ candidate แต่ละตัว แล้ว sort descending Candidate recall จำกัดคุณภาพที่ reranker ทำได้ Filtering เลือก subset $C'=\{d\in C\mid\mathrm{company}(d)\in Q_c\;\land\;\mathrm{years}(d)\cap Q_y\ne\varnothing\}$ เมื่อมี constraints เหล่านี้เท่านั้น Query ที่มีหลาย fiscal years ต้องรองรับหลักฐานของทุกปี เช่น 2023 และ 2024 และใช้ filing year ตามความหมายของคำถามแยกจาก fiscal years

### Input / Output and libraries

Input query, candidate list และ detected metadata constraints → Top-5 reranked results หรือ filtered results พร้อม score, chunk ID และ original metadata ใช้ `sentence_transformers.CrossEncoder`, Chroma metadata filters, Pydantic; พิจารณา rule-based entity recognition สำหรับ ticker และ fiscal years เป็นจุดเริ่มต้น

### Implementation and testing checklist

- [ ] ศึกษา Cross-Encoder model card และเลือก model/CPU device ที่เหมาะกับ 4GB VRAM; ใน `reranker.py` รับ Top-20 candidates แล้ว score query/document pairs เป็น batch
- [ ] เพิ่ม query understanding ใน `metadata_filter.py` ตรวจ company, ticker, fiscal year, section จาก user query เท่านั้น
- [ ] ทดสอบ filter FY2023 vs filing FY2024, multi-year query, company aliases, missing/no constraints, unknown company และ filter ที่ตัด candidates หมด
- [ ] ทดสอบ reranker ด้วย mocked scores, ties, fewer than 20 candidates และ duplicate IDs เก็บ candidate recall@20 และ final recall@5
- [ ] รัน dense C vs dense+filter และ dense C vs dense+rerank แยกกันก่อน combine บันทึก trade-offs ของ latency, RAM/VRAM, recall และ correctness
- [ ] Freeze configurations ของ ablation และค่อยออกแบบ Experiment E ตามผลที่ตรวจได้จริง

Expected results คือ output มีมากที่สุด 5 ranked chunks, filter รองรับข้อมูลหลายปีอย่างถูกต้อง, ผล ablation ระบุผลของแต่ละ optimization ได้ และบันทึกกรณี relevant evidence หายหลัง filtering หรือ candidate selection

Common mistakes ได้แก่ ใช้ ground truth เพื่อ infer constraints, สับสน filing year/fiscal year, filter ปีเดียวใน multi-year query, ใช้ cross-encoder กับ corpus ทั้งหมดโดยไม่วัดต้นทุน และเปลี่ยนหลายตัวแปรในการทดลองเดียว

Official documentation: [Sentence Transformers CrossEncoder](https://sbert.net/docs/cross_encoder/usage/usage.html), [Chroma metadata filtering](https://docs.trychroma.com/docs/querying-collections/metadata-filtering)
