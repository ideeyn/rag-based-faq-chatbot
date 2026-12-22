-- Sanitized SQL Server schema & procedures for small-corpus RAG FAQ storage
-- Pre-computed float[] embeddings sit right next to each clause so we don't need to sync a separate store at FAQ scale

CREATE TABLE dbo.faq_entry (
    id             INT IDENTITY(1,1) PRIMARY KEY,
    category_id    INT           NOT NULL,
    clause_text    NVARCHAR(MAX) NOT NULL,
    embedding_json VARCHAR(MAX)  NOT NULL, -- pre-computed float[] saved as JSON on write
    is_active      BIT           NOT NULL DEFAULT 1,
    updated_by     VARCHAR(50)   NOT NULL,
    updated_at     DATETIME      NOT NULL DEFAULT SYSUTCDATETIME()
);

-- Step 1 of read path: grab only (id, embedding_json) for in-memory cosine scoring
CREATE PROCEDURE dbo.sp_faq_list_embeddings
AS BEGIN
    SET NOCOUNT ON;

    SELECT id, embedding_json
    FROM dbo.faq_entry
    WHERE is_active = 1;
END

-- Write path (up-sert): API gets the embedding first (outside any DB lock), then saves text + vector together
CREATE PROCEDURE dbo.sp_faq_upsert (
    @id             INT = NULL,
    @category_id    INT,
    @clause_text    NVARCHAR(MAX),
    @embedding_json VARCHAR(MAX),
    @is_active      BIT = 1,
    @updated_by     VARCHAR(50)
)
AS BEGIN
    SET NOCOUNT ON;

    IF @id IS NULL
    BEGIN
        INSERT INTO dbo.faq_entry (category_id, clause_text, embedding_json, is_active, updated_by)
        VALUES (@category_id, @clause_text, @embedding_json, @is_active, @updated_by);

        SELECT CAST(1 AS BIT) AS is_success, CAST(SCOPE_IDENTITY() AS INT) AS entry_id;
        RETURN;
    END

    UPDATE dbo.faq_entry
    SET category_id    = @category_id,
        clause_text    = @clause_text,
        embedding_json = @embedding_json,
        is_active      = @is_active,
        updated_by     = @updated_by,
        updated_at     = SYSUTCDATETIME()
    WHERE id = @id;

    SELECT CAST(CASE WHEN @@ROWCOUNT > 0 THEN 1 ELSE 0 END AS BIT) AS is_success, @id AS entry_id;
END
