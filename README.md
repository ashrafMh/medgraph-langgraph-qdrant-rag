# 🩺 MedGraph: a multi-agent health-education assistant

**LangGraph + Qdrant + LangChain + Gemini.** Ask a health question in any language and get a short answer with sources, built from **live public APIs** (MedlinePlus, PubMed, openFDA) and a small local dataset.

> ⚕️ Educational project. It gives general information, **not medical advice**.

**Built with:** LangGraph · LangChain · Qdrant · Gemini (free tier) · sentence-transformers · MedlinePlus, PubMed and openFDA APIs

---

## What it does

1. **Safety first.** If the message contains emergency words (for example chest pain), the graph stops at once and returns a safe message. No LLM is called.
2. **Translates** the question to English, because the embedding model, the reranker and the sources are in English. The answer comes back in the user's language.
3. **Researcher agent (tool calling).** Gemini decides which tools to call: MedlinePlus, PubMed (review abstracts), openFDA (only the safety sections of a drug label, no dosing) and a small local CSV of 6 common conditions. It can call tools at most 2 times.
4. **Retriever (no LLM).** The documents are cut into chunks, stored in **Qdrant**, searched by meaning (top 10), reranked by a cross-encoder and reduced to the best 4. For a medicine question the search is limited to the openFDA labels.
5. **Writer agent.** Answers only from the numbered sources, in under 200 words: a short summary, what may help, and when to see a doctor. The **source links and the disclaimer are added by code**, not by the LLM.

## Workflow

<p align="center">
  <img src="images/workflow.png" alt="LangGraph workflow: emergency check, translate, researcher with tools, retriever with Qdrant and rerank, writer" width="680">
</p>

| Node | Uses LLM? | Job |
|---|---|---|
| emergency check | No | If the message has emergency words, answer immediately with a safe message |
| translate | Yes | Translate the question to English |
| researcher | Yes (tool calling) | Decide and call the tools, loops with the `tools` node until it says `DONE` (at most 2 rounds) |
| retriever | No | Add the documents to Qdrant, then search (top 10) → rerank (top 4) |
| writer | Yes | Write the answer using only the retrieved passages, and add the sources |

## Key design choices

- **The emergency check runs before any LLM call.** It is fast, predictable and does not depend on the model.
- **Tools return two things** (`response_format="content_and_artifact"`): a short text for the LLM and the full documents for the code. The LLM prompt stays small.
- **Qdrant (in memory)** with one collection for the whole session, so the knowledge base grows with every question. The id of each chunk is made from the `url` and the chunk number, so the same chunk is never stored twice. A metadata filter on `source` limits medicine questions to the openFDA labels.
- **Hard limits** so a question can never loop or hang: at most 2 rounds of tool calls, a 60-second limit per Gemini call, retries on errors, and a recursion limit on the graph.

## Example results

Three questions, three different paths through the graph:

<p align="center">
  <img src="images/demo_paths.png" alt="Table with the three demo questions, the path through the graph, the tools called and the result" width="900">
</p>

<details>
<summary>1. Arabic symptom question: the full answer</summary>

**Question:** عندي ألم بالحلق وصداع خفيف من الصبح، شو بساوي؟
*(I have a sore throat and a mild headache since the morning, what should I do?)*

**Tool called:** `search_local_guidelines {'keywords': 'sore throat headache'}`

> **ملخص قصير:**
> ألم الحلق والصداع الخفيف قد يكونان ناجمين عن عدوى فيروسية مثل التهاب الحلق أو ناتجان عن الصداع التوتري [1, 3].
>
> **ما قد يساعد:**
> * الراحة وشرب السوائل والمشروبات الدافئة [1, 3].
> * غرغرة الماء بالملح أو استخدام أقراص الاستحلاب لالتهاب الحلق [1].
> * شرب الماء، تقليل وقت الشاشات، ووضع كمادة دافئة على الرقبة للصداع [3].
>
> **متى يجب مراجعة الطبيب:**
> * إذا واجهت صعوبة في التنفس أو البلع، أو ارتفاعاً شديداً في الحرارة، أو طفحاً جلدياً، أو عدم تحسن الأعراض بعد أسبوع [1].
> * إذا كان الصداع شديداً ومفاجئاً، أو صاحبه تصلب في الرقبة، حمى، ارتباك، أو مشاكل في الرؤية والنطق [3].

The list of sources and the disclaimer are added by the code below the answer.

</details>

<details>
<summary>2. Medicine question: the full answer</summary>

**Question:** Is ibuprofen safe for someone with high blood pressure?

**Tools called:** `lookup_drug_label {'drug_name': 'ibuprofen'}` and `search_pubmed {'query': 'ibuprofen hypertension safety mechanism'}`

> **Summary**
> If you have high blood pressure, you should exercise caution with ibuprofen, as it is an NSAID that can increase the risks associated with heart conditions [1, 3].
>
> **What may help**
> You must consult a doctor or a pharmacist before using ibuprofen if you have high blood pressure, heart disease, or if you are taking a diuretic [1, 2].
>
> **When to see a doctor**
> Always ask a doctor before use if you have high blood pressure [1, 2]. Additionally, stop use and seek immediate medical help if you experience signs of a severe allergic reaction (such as facial swelling, asthma/wheezing, rash, or blisters) [4].

All four sources are chunks of the same openFDA (DailyMed) label, because a medicine question searches only the openFDA chunks.

</details>

<details>
<summary>3. Emergency message: the reply</summary>

**Question:** I have crushing chest pain and my left arm feels numb

> ⚠️ Your message mentions symptoms that can be an emergency. Please call your local emergency number or go to the nearest emergency department now.
>
> ⚠️ رسالتك تذكر أعراضاً قد تكون طارئة. يرجى الاتصال برقم الطوارئ أو التوجه لأقرب قسم طوارئ الآن.

The graph stops at the emergency check. No LLM and no tool is called.

</details>

## Retrieval evaluation

Does the retrieval step really work? It is measured instead of guessed.

**How the test set is built**

1. Fetch documents for 6 health topics (sore throat, tension headache, high blood pressure, type 2 diabetes, asthma, insomnia) from PubMed and MedlinePlus: 30 documents → 84 chunks, stored in a **separate Qdrant collection**.
2. Pick 20 random chunks and ask Gemini to write **one question** that each chunk answers.
3. The document the chunk came from is the **correct answer** for that question.

**Metrics** (computed on documents, not chunks): **Hit@k** is the share of questions whose correct document is in the top *k*. **MRR** is the average of `1 / rank` of the correct document.

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.20 | 0.45 | 0.75 | 0.39 |
| Dense (Qdrant) | 0.35 | 0.85 | 0.95 | 0.62 |
| Dense + Rerank (used by the agents) | 0.30 | 0.90 | 0.95 | 0.58 |

<p align="center">
  <img src="images/retrieval_evaluation.png" alt="Bar chart of Hit@1, Hit@3, Hit@5 and MRR@10 for BM25, Dense and Dense plus Rerank" width="700">
</p>

**How to read it**

- **Dense search beats BM25 by a lot:** Hit@3 is 0.85 vs 0.45 and MRR@10 is 0.62 vs 0.39.
- **Reranking did not improve the top position in this run:** Hit@1 is 0.30 vs 0.35 and MRR@10 is 0.58 vs 0.62, while Hit@3 is slightly higher (0.90 vs 0.85). Each 0.05 is one question out of 20, so the difference between Dense and Dense + Rerank is within noise.
- The agents use Dense + Rerank and the Writer reads the top 4 chunks, so Hit@3 and Hit@5 matter more here than Hit@1.
- Hit@1 is low for every strategy because only the document the question was written from counts as correct, while other documents can answer the same question too.

> The questions are written from the chunks, so they share words with the text, and there are only 20 of them. Use the table to **compare strategies**, not as an absolute score.

## How to run (Kaggle)

The notebook is written for Kaggle and reads the API key from **Kaggle Secrets** (nothing is saved to a file).

1. Import `medgraph-langgraph-qdrant-langchain.ipynb` into a new Kaggle notebook.
2. Turn **Internet ON** in the notebook settings.
3. Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/) and add it in **Add-ons → Secrets** with the name `GEMINI_API_KEY`.
4. Run the cells in order. The first cell installs the libraries, and the cell in section 1.1 tests the models in the `MODELS` list and keeps the first one that answers.

The install cell can print a red "dependency resolver" message about Kaggle's preinstalled packages. It did not stop the notebook. One question takes about 1 to 2 minutes, because the notebook pauses between Gemini calls to stay inside the free limits.

## Project structure

```
├── README.md
├── medgraph-langgraph-qdrant-langchain.ipynb   # the whole project (Kaggle notebook)
└── images/
    ├── workflow.png
    ├── demo_paths.png
    └── retrieval_evaluation.png
```

## Limitations

- The Gemini free tier may use prompts to improve Google products, so **do not type real personal medical information**.
- The emergency check is a simple keyword list, so it can miss some wording.
- The medicine filter is simple: a medicine question looks only at the openFDA labels, so it does not use the MedlinePlus or PubMed text. In the ibuprofen demo the PubMed chunks were fetched but not used.
- Sources are numbered per chunk, so one document can appear several times (the ibuprofen demo shows the same label four times).
- The session collection keeps growing and is searched for every question, so a chunk from an earlier question can appear in a later answer. Qdrant runs in memory, so everything is lost when the notebook stops.
- Gemini can be slow or overloaded. Every call has a 60-second limit, errors are retried, and the researcher can call tools 2 times at most.
- The retrieval test is small (20 generated questions), so small differences are probably noise.

## Next steps

- Number the sources per document and show only the ones the answer cites.
- Use a dedicated message for self-harm wording and normalize typographic apostrophes (`can’t`) before the emergency check.
- Build a bigger evaluation: more questions, some written independently of the chunks, and several correct documents per question.
- Use a persistent Qdrant (server or cloud) instead of memory.

---

**Data credits:** MedlinePlus (NLM), PubMed (NCBI/NLM) and openFDA (U.S. FDA). This project is not affiliated with or endorsed by them.
