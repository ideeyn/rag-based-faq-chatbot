# RAG-Based FAQ Chatbot (.NET 10 + SQL Server)

Who read the boring rules/policies point after point? Nobody (including me, most of the times).

And then later, got confused with something, and don't know where to ask. Even the policy already said it out-loud. FAQ? yes it could help, but then how you find the matching FAQ based on random user-generated question format? full-text search (FTS) only helps if the question are kind-of textbook, will break once we have typos and slang like `"wanna chage my gmail how"`. And even you can find some matches, they might just each have partial answer to what the user is actually asking --don't expect them to read all of matching FAQs (I just personally don't also). Not to mention, it's getting worse once users mixed up some separate topics.

So the answer is 2 things: RAG to reliably find matching informations, and chatbot (LLM) to summarize them based on what user was actually asking. the issue is, `RAG` typically expects a DB with `native vector search` capability (if your main DB doesn't support it, means you might add extra things that needs maintenance), amd LLMs could burn through your budget when not set up carefully.

> This is just an architecture reference snapshot (not a runnable or maintained template). I stripped any kind of company identifiers, domain names, and API keys on purpose.

---

## Context & Constraints

Before getting into how I built it, these were the conditions I had to work with:

### Team sizw
From the entire IT department, only 2 people were assigned to this task. `me` solely doing the API, backend deploy, critical frontend wiring, and the frontend MVP. The other is a `FE guy` handling the UX finalization, QA, and deployment.

### Technical barriers
Our existing `SQL Server` doesn't support `native vector search`. The usual route is `bolting on` a separate vector store (`Pinecone`, `Qdrant`, or Postgres with `pgvector`), which means two databases that don't share one ACID transaction boundary -- extra sync and drift handling just to store a few hundred FAQ entries.

Another thing I should consider, saying `"I don't know yet"` is always safer than inventing a rule. I should also block off-topic prompts, identity probes, or weak matches.

### Time constraint
This ran in parallel with several other active projects, not as our main focus. We had a 2-month deadline, so the design had to stay lean enough to ship and maintain beside our regular workload.

### Cost limitation
Since this was a supporting feature rather than the core product, it couldn't justify new fixed infra bills or uncapped LLM spend. The target was near-zero monthly cost under normal traffic. means, dumping the whole FAQ handbook into every prompt is out from options, since it burns tokens and degrades accuracy unless you pay for a pricy frontier model

### What is my goal then?
Ship an accurate RAG FAQ chatbot right on top of our existing `SQL Server` stack. No extra DB to host, sync, or maintain. Clean refusals instead of made-up policies. low operating cost under normal traffic. And last, be simple and shipplable in 2 months beside all ongoing projects

---

## Architecture & Flow

Here is how the writes look like:

```mermaid
flowchart LR
    ADD["Admin doing adds"] --> EMB_W
    EDIT["Admin doing edits"] --> EMB_W["API get the embeddings
    from a specific model"]
    EMB_W --> SQL_W["SQL Server UP-SERT
    (clause_text + embedding_json)"]
```

And here is how the reads are done:

```mermaid
flowchart LR
    USER["User Prompt 
    (+ Prev Turn)"] --> PREP

    subgraph PREP["Preparations"]
        direction TB
        TRANS["Rewrite input to clean EN (+ sanitize)"] --> EMB_Q["Embed Question"]
    end

    subgraph MATCH["Logic & Finalization"]
        direction TB
        SCORE["Cosine Similarity in 
        .NET 10 (Exact Scan)"]
        SCORE -->|"no similarities"| FALLBACK["LLM Guardrail 
        (No-Answer Prompt)"]
        SCORE -->|"multi-similarities"| BAND["Top-Band Filter 
        (topScore - range)"]
        BAND ~~~ FALLBACK
        BAND --> LLM["LLM Polish 
        (temperature, token limit, 
        user's language & tone)"]
    end

    PREP --> MATCH --> FINAL["Final Answer"]
    USER -->|"UI animation"| FINAL
```

And yes I know, based on your experiences you could already notice some tradeoffs. But I will mention that in the last section, so just bear with me

---

## Key Patterns

Here's how I put them together:

### 1. Pre-Computed Embeddings in SQL Server

Instead of running a separate vector store, embeddings sit right next to each FAQ clause in `SQL Server`. When an admin adds or edits a clause, `.NET 10` calls the embedding API first, then saves `clause_text` and `embedding_json` (`float[]`) together as single row in one ACID write, so text and vector never drift out of sync:

```csharp
// Write path: embed first (outside any DB lock), then save text + model + vector together
var embed = await EmbedAsync(clean_clause, ct);
if (embed.is_rate_limited)
    return new(false, "Assistant is busy, please try again shortly.", "Embed 429 rate-limited", embed.retry_after);
if (embed.vector is null || embed.vector.Length == 0)
    return new(false, "Failed to save FAQ clause.", "Embedding failed");

var embedding_json = JsonSerializer.Serialize(embed.vector);
await upsert_faq_async(id, category_id, clean_clause, embedding_json, is_active, updated_by, ct); // calls dbo.sp_faq_upsert
```

On the read path, step 1 only pulls `(id, embedding_json)` (two-step lazy fetch) and runs an exact cosine similarity scan in `.NET 10` memory. Full `clause_text` is only fetched for the winning IDs -- for a few hundred entries, the scan time is negligible.

### 2. Contextual Query Rewriting (Pre-Embed Normalization)

Before embedding, I combine `prev_turn + current_prompt` (last X of user/bot exchanges, plus the new question) and pass it through a small LLM call (low temperature, tight token cap) to clean up typos, slang, and follow-ups into a standalone English search query. For example, turning non-English `"what about weekends?"` after some questions into `"What are the opening hours on weekends for site A?"` in English. 

Yes it costs one extra tiny internal call, but aims to hit the right FAQ clause on the first try so users need fewer turns. And means I don't need any extra columns or table for multi-language support. I aim for less overall-cost and better UX.

```csharp
// Tiny rewrite call: clean slang/typos + fold in prev turn before embedding
// Stops immediately on 429 (won't hammer the same quota twice) and rethrows caller cancellation
var rewrite = await TryRewriteToEnglishAsync(wrapped_prompt, user_msg, ct);
if (rewrite.is_rate_limited)
    return new(false, "Assistant is busy, please try again shortly.", "Rewrite 429 rate-limited", rewrite.retry_after);

// Full method lives in net/rag_query.cs
```

### 3. Dynamic Top-Band Filtering & Confidence Gate

I didn't want a fixed like `Top 5` grab, because it drags unrelated clauses into the prompt when only one or two actually match (wasting tokens and confusing the LLM). 

What I'd do here is, I define a `minimum_confidence` `similarity score`. Then I will take only if the information pass that minimum `similarity score`. And then, if the amount of informations that passed that confidence-cap are many, I will take only the highest one, with some informations that having almost similar score to the highest one.

Here is how the code looks like,

```csharp
// Score every active FAQ vector in RAM (full method + CosineSimilarity live in net/rag_query.cs)
var scored = new List<(string id, double score)>(rows.Count);
foreach (var row in rows)
{
    var vec = JsonSerializer.Deserialize<float[]>(row.embedding_json);
    if (vec is null || vec.Length == 0) continue;
    scored.Add((row.id, CosineSimilarity(embed.vector, vec)));
}

var top = scored.MaxBy(x => x.score);

// Confidence gate: below minimum_confidence -> skip FAQ context so the model won't invent a rule
if (top.score < config.minimum_confidence)
{
    var fallback = await CallChatAsync(wrapped_prompt, PromptRules.NoAnswer, config.answer_temperature, config.answer_max_tokens, ct);
    return fallback.is_rate_limited
        ? new(false, "Assistant is busy, please try again shortly.", "Fallback 429 rate-limited", fallback.retry_after)
        : new(true, fallback.body, $"Top score {top.score:0.00} below threshold");
}

// Dynamic band: keep only clauses close to top.score, capped for token budget
var winner_ids = scored
    .Where(x => x.score >= top.score - config.top_band_delta)
    .OrderByDescending(x => x.score)
    .Take(config.max_context_clauses)
    .Select(x => x.id)
    .ToList();
```

Means, lets say we have the minimum `similarity score` at `0.70`, when a question results in these scores: [`0.88`, `0.87`, `0.81`, `0.69`, `0.69`, `0.61`, `0.32`] I will take only the `0.88` because it passed `0.70` and it is the highest, then I also take the `0.87` because it also passed `0.70` and near to the highest. then I ignore `0.81` even it passed `0.70` because it's too far from the highest, and ignore `0.69` down because they simply failed `0.70`.

### 4. Grounding Guardrails & Rate-Limit Handling

In the system prompt, I keep ordered `PRIORITY RULES` to make sure it really behaves like what we wanted:

- First, refuse off-topic questions and identity probes (like asking what model it runs on or anything outside the app)
- Second, don't guess or invent rules if the pulled FAQ clauses don't clearly cover the question -- better to admit it doesn't know yet
- Third, only when the clauses are enough, write the reply strictly from them in the user's language & tone, with a low temperature and tight token cap

And to avoid spam and protect API quota, requests are rate-limited per user session key. I apply per-turn limit and per-day limit, like for example, you are supposed to not hit a new question less than --let's say-- 10 seconds after the previous question (considering prev-hit loading, user need time to read then, and need time to type next question), and limit a user to have at maximum maybe 30 questions in a day.

---

## Verification

Spot-checks during rollout:

- Asked messy, casual questions (typos, slang, different wordings). It somewhat still finds the matching policy and replies clearly
- Asked in non-English language, with custom tones. It just able to answer back in the same language and have tone-match that is a bit polished.
- Asked unrelated questions, model-identity probes. It politely refuses and offer if user want to ask anything about the app instead.
- Asked things not in the FAQ. It says it doesn't know yet instead of making up a policy
- Sent short follow-ups right after a question, it stays on topic and not getting confused.
- On triggering rate limit, the UI able to show intended messages.

---

## Tradeoffs & Known Limits

- **Scalability**: Exact in-memory cosine similarity is dead simple and quite fast for hundreds of FAQ clauses. Caching the parsed `float[] vectors` in API is possible when the hit grows, trading off some of server RAM. But then, when the hit grows faster or the FAQ clauses grows bigger, or the chat simply becomes one of core features, proper optimization to do is just use the dedicated services like `Qdrant` or `Pinecone` or Postgres with `pgvector` ext. For now, since we don't expect it to have so much hits due to our scale (and that's why we also add rate-limit per user), and small FAQ count, and the fact that this feature is not a core app feature, this is just fine and practical to implement.
- **Embedding model lock-in**: every stored `embedding_json` row in SQL Server are done by using a specific model. When migrating to a new model, means we should by batch recalculate every row's embedding. This is okay since it's rarely happen, and our FAQ are just a few hundreds, and the cost of embedding is actually not that expensive anyway.
- **Small window context**: Due to our strict token budget, I just bring several last turn into context in every call. Means, it will "forget" things quite fast. But anyway, this is why I even consider to make them less turn, try to make every answer accurate so they could end before the chat starts forgetting.
- **Extra LLM call**: The minimum RAG you need is just the `embed` (matching) and the `answer` (personalizing output) process. But in My flow, I added the `rewrite` step before the `embed` to standarize user's question. an extra call, adding latency and consuming more tokens in every call. But it worth to do, since my goal is to make it less turn, better UX, and multi-language support.
- **Even rejected prompts hit the LLM**: Pure gibberish or off-topic questions below `minimum_confidence` still spend 3 calls (`rewrite` + `embed` + `NoAnswer` reply) for a warmer response instead of a canned message. This is an issue, but our per-user rate limits is effecctive enough to cap it.
- **Single rewritten query**: Because `RewriteQuery` emits one query string, mixed multi-topic questions may only match the stronger topic (leaving the second one to a follow-up instead of guessing it). If later the stake rises, I can split the rewrite step into several sub-queries and merging their matches to handle this.

at the end, this is never the best pratice to apply. What I did here is just optimizing what we can get based on our constraints and scale.

---

## Repository Layout

- [net/rag_query.cs](net/rag_query.cs) -- Sanitized `.NET 10` RAG pipeline (write-path upsert, input sanitization, contextual rewrite, cosine similarity, dynamic `top_band_delta` + `minimum_confidence` gate, session rate-limit hook, `429 Retry-After`).
- [net/prompt_rules.cs](net/prompt_rules.cs) -- Sanitized `RewriteQuery` and ordered `PRIORITY RULES` grounding & refusal prompts with delimiter tags.
- [sql/faq_embedding_proc.sql](sql/faq_embedding_proc.sql) -- Sanitized SQL Server FAQ table + embedding-list & upsert procedures.
- [assets/](assets/) -- Optional sanitized diagrams.
