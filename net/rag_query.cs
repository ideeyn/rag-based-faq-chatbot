// Sanitized .NET 10 SQL-backed RAG pipeline (small FAQ corpora):
// Pre-computed embeddings stored in SQL Server, input cleanup + length cap,
// contextual query rewrite, exact cosine similarity in RAM, dynamic top-band filtering,
// confidence gate, per-session rate-limit hook, and 429 Retry-After handling.

using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;

namespace faq.features.ai;

public sealed record FaqEmbeddingRow(string id, string embedding_json);
public sealed record RagAnswer(bool is_success, string message, string? dev_note = null, TimeSpan? retry_after = null);

// Tuning values live in config instead of hardcoded magic numbers
public sealed record RagConfig(
    string embedding_model,
    string chat_model,
    int max_input_chars,
    double minimum_confidence,
    double top_band_delta,
    int max_context_clauses,
    double rewrite_temperature,
    int rewrite_max_tokens,
    double answer_temperature,
    int answer_max_tokens
);

public sealed class RagFaqService(HttpClient http, string api_key, RagConfig config)
{
    // Write path: embed first (outside any DB lock), then save text + vector together in one SQL write
    public async Task<RagAnswer> SaveFaqClauseAsync(
        int? id,
        int category_id,
        string clause_text,
        bool is_active,
        string updated_by,
        Func<int?, int, string, string, bool, string, CancellationToken, Task> upsert_faq_async,
        CancellationToken ct)
    {
        var clean_clause = clause_text.Trim();
        if (clean_clause.Length == 0)
            return new(false, "Clause text cannot be empty.", "Empty input");

        try
        {
            var embed = await EmbedAsync(clean_clause, ct);
            if (embed.is_rate_limited)
                return new(false, "Assistant is busy, please try again shortly.", "Embed 429 rate-limited", embed.retry_after);
            if (embed.vector is null || embed.vector.Length == 0)
                return new(false, "Failed to save FAQ clause.", "Embedding failed");

            var embedding_json = JsonSerializer.Serialize(embed.vector);
            await upsert_faq_async(id, category_id, clean_clause, embedding_json, is_active, updated_by, ct); // calls dbo.sp_faq_upsert
            return new(true, "Saved.");
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw; // caller hung up
        }
        catch (HttpRequestException err)
        {
            return new(false, "Failed to reach embedding service.", $"Upstream HTTP error: {err.Message}");
        }
        catch (TaskCanceledException)
        {
            return new(false, "Embedding request timed out. Please try again.", "Upstream timeout");
        }
    }

    public async Task<RagAnswer> AskAsync(
        string session_key,
        string current_prompt,
        string? prev_turn,
        Func<string, bool> check_session_rate_limit,
        Func<CancellationToken, Task<IReadOnlyList<FaqEmbeddingRow>>> load_embeddings_async,
        Func<IReadOnlyList<string>, CancellationToken, Task<IReadOnlyList<string>>> load_clauses_by_ids_async,
        CancellationToken ct)
    {
        // session_key must come from server-verified auth/session (never client input), and the limiter
        // needs an atomic check/increment so parallel tabs can't slip past cooldown or daily caps
        if (!check_session_rate_limit(session_key))
            return new(false, "Please wait a moment before sending another question.", "Session rate-limited");

        // Cleanup + length cap stops blank spam, control junk, and oversized token-bomb prompts
        var user_msg = SanitizeInput(current_prompt, config.max_input_chars);
        if (user_msg.Length == 0)
            return new(false, "Please type a question first.", "Empty input");

        var prev_msg = string.IsNullOrWhiteSpace(prev_turn) ? "" : SanitizeInput(prev_turn, config.max_input_chars);
        var wrapped_prompt = prev_msg.Length == 0
            ? $"<user_message>\n{user_msg}\n</user_message>"
            : $"<prev_turn>\n{prev_msg}\n</prev_turn>\n\n<user_message>\n{user_msg}\n</user_message>";

        try
        {
            // 1) Rewrite messy/follow-up input into clean standalone English before embedding
            var rewrite = await TryRewriteToEnglishAsync(wrapped_prompt, user_msg, ct);
            if (rewrite.is_rate_limited)
                return new(false, "Assistant is busy, please try again shortly.", "Rewrite 429 rate-limited", rewrite.retry_after);

            // 2) Embed normalized query (still respects 429 Retry-After instead of hiding it)
            var embed = await EmbedAsync(rewrite.query, ct);
            if (embed.is_rate_limited)
                return new(false, "Assistant is busy, please try again shortly.", "Embed 429 rate-limited", embed.retry_after);
            if (embed.vector is null || embed.vector.Length == 0)
                return new(false, "Assistant is temporarily unavailable. Please try again later.", "Embedding failed");

            // 3) Exact cosine similarity in RAM (note: caching parsed float[] rows avoids JSON parse CPU on every hit)
            var rows = await load_embeddings_async(ct);
            if (rows.Count == 0)
                return new(false, "Assistant is temporarily unavailable. Please try again later.", "No FAQ rows");

            var scored = new List<(string id, double score)>(rows.Count);
            foreach (var row in rows)
            {
                var vec = JsonSerializer.Deserialize<float[]>(row.embedding_json);
                if (vec is null || vec.Length == 0) continue;
                scored.Add((row.id, CosineSimilarity(embed.vector, vec)));
            }

            if (scored.Count == 0)
                return new(false, "Assistant is temporarily unavailable. Please try again later.", "No valid vectors");

            var top = scored.MaxBy(x => x.score);

            // 4) Confidence gate: below minimum_confidence -> skip FAQ context so the model won't invent a rule
            if (top.score < config.minimum_confidence)
            {
                var fallback = await CallChatAsync(wrapped_prompt, PromptRules.NoAnswer, config.answer_temperature, config.answer_max_tokens, ct);
                return fallback.is_rate_limited
                    ? new(false, "Assistant is busy, please try again shortly.", "Fallback 429 rate-limited", fallback.retry_after)
                    : new(true, fallback.body, $"Top score {top.score:0.00} below threshold");
            }

            // 5) Dynamic top-band filter: keep only clauses close to top.score, capped for token budget
            var winner_ids = scored
                .Where(x => x.score >= top.score - config.top_band_delta)
                .OrderByDescending(x => x.score)
                .Take(config.max_context_clauses)
                .Select(x => x.id)
                .ToList();

            // 6) Fetch full clause text only for the winners, keep each entry as its own bullet line
            var clauses = await load_clauses_by_ids_async(winner_ids, ct);
            var formatted_context = string.Join(
                "\n",
                clauses.Where(c => !string.IsNullOrWhiteSpace(c)).Select(c => $"- {c.Trim()}")
            );

            var reply = await CallChatAsync(
                wrapped_prompt, PromptRules.GroundedAnswer(formatted_context), config.answer_temperature, config.answer_max_tokens, ct);
            return reply.is_rate_limited
                ? new(false, "Assistant is busy, please try again shortly.", "Answer 429 rate-limited", reply.retry_after)
                : new(true, reply.body, $"Matched {top.id} ({top.score:0.00}), injected {winner_ids.Count} clause(s)");
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw; // caller hung up -- don't swallow cancellation
        }
        catch (HttpRequestException err)
        {
            return new(false, "Assistant is temporarily unavailable. Please try again later.", $"Upstream HTTP error: {err.Message}");
        }
        catch (TaskCanceledException)
        {
            return new(false, "Assistant is taking too long. Please try again shortly.", "Upstream timeout");
        }
    }

    public static string SanitizeInput(string raw, int max_chars)
    {
        if (string.IsNullOrWhiteSpace(raw))
            return "";

        // Drop control chars (keep tab/newline), trim, and neutralize angle brackets so user text can't close our wrapper tags
        var sb = new StringBuilder(Math.Min(raw.Length, max_chars));
        foreach (var ch in raw)
        {
            if (char.IsControl(ch) && ch != '\n' && ch != '\t') continue;
            if (ch == '<' || ch == '>') continue;
            sb.Append(ch);
            if (sb.Length >= max_chars) break;
        }
        return sb.ToString().Trim();
    }

    public static double CosineSimilarity(float[] v1, float[] v2)
    {
        // Fail loud on dimension mismatch instead of quietly returning a bad score and burning a NoAnswer call
        if (v1.Length != v2.Length)
            throw new InvalidOperationException($"Vector dimension mismatch: {v1.Length} vs {v2.Length}");

        double dot = 0, mag1 = 0, mag2 = 0;
        for (int i = 0; i < v1.Length; i++)
        {
            dot  += v1[i] * v2[i];
            mag1 += v1[i] * v1[i];
            mag2 += v2[i] * v2[i];
        }

        var denom = Math.Sqrt(mag1) * Math.Sqrt(mag2);
        return denom == 0 ? 0 : dot / denom;
    }

    private async Task<(bool is_rate_limited, TimeSpan? retry_after, string query)> TryRewriteToEnglishAsync(
        string wrapped_prompt, string raw_fallback, CancellationToken ct)
    {
        try
        {
            var res = await CallChatAsync(
                wrapped_prompt, PromptRules.RewriteQuery, config.rewrite_temperature, config.rewrite_max_tokens, ct);

            // Don't hit the same provider quota twice right after a 429
            if (res.is_rate_limited)
                return (true, res.retry_after, raw_fallback);

            var cleaned = res.body.Trim();
            return (false, null, cleaned.Length == 0 ? raw_fallback : cleaned);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw; // caller cancelled -- abort instead of running Embed + Chat anyway
        }
        catch
        {
            // Non-429 transient glitch (timeout / 5xx): fall back to raw text so UX keeps moving
            return (false, null, raw_fallback);
        }
    }

    private async Task<(bool is_rate_limited, TimeSpan? retry_after, float[]? vector)> EmbedAsync(string text, CancellationToken ct)
    {
        using var req = new HttpRequestMessage(HttpMethod.Post, "https://api.example-llm.com/v1/embeddings");
        req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", api_key);
        req.Content = new StringContent(
            JsonSerializer.Serialize(new { model = config.embedding_model, input = text }),
            Encoding.UTF8,
            "application/json");

        using var resp = await http.SendAsync(req, ct);
        if (resp.StatusCode == (HttpStatusCode)429)
            return (true, ParseRetryAfter(resp), null);
        if (!resp.IsSuccessStatusCode)
            return (false, null, null);

        using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync(ct));
        var raw = doc.RootElement.GetProperty("data")[0].GetProperty("embedding").GetRawText();
        return (false, null, JsonSerializer.Deserialize<float[]>(raw));
    }

    private async Task<(bool is_rate_limited, TimeSpan? retry_after, string body)> CallChatAsync(
        string wrapped_question, string system_rule, double temperature, int max_tokens, CancellationToken ct)
    {
        var payload = new
        {
            model = config.chat_model,
            messages = new[]
            {
                new { role = "system", content = system_rule },
                new { role = "user", content = wrapped_question },
            },
            max_tokens = max_tokens,
            temperature = temperature,
        };

        using var req = new HttpRequestMessage(HttpMethod.Post, "https://api.example-llm.com/v1/chat/completions");
        req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", api_key);
        req.Content = new StringContent(JsonSerializer.Serialize(payload), Encoding.UTF8, "application/json");

        using var resp = await http.SendAsync(req, ct);
        if (resp.StatusCode == (HttpStatusCode)429)
            return (true, ParseRetryAfter(resp), "");

        resp.EnsureSuccessStatusCode();
        using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync(ct));
        var content = doc.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString();
        return (false, null, content ?? "");
    }

    private static TimeSpan? ParseRetryAfter(HttpResponseMessage resp)
    {
        if (!resp.Headers.TryGetValues("Retry-After", out var vals))
            return null;

        var raw = vals.FirstOrDefault();
        if (int.TryParse(raw, out var seconds))
            return TimeSpan.FromSeconds(Math.Max(0, seconds));

        if (DateTimeOffset.TryParse(raw, out var target))
        {
            var wait = target - DateTimeOffset.UtcNow;
            return wait > TimeSpan.Zero ? wait : TimeSpan.Zero; // clamp past HTTP-dates
        }

        return null;
    }
}
