from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from thai_fin_rag.config import Settings, get_settings

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "db" / "init.sql"


class Database:
    """PostgreSQL + pgvector data access layer for documents and chunks."""

    def __init__(self, database_url: str | None = None) -> None:
        settings: Settings = get_settings()
        self.database_url = database_url or settings.database_url

    @contextmanager
    def connection(self, register_vec: bool = True) -> Iterator[psycopg.Connection[Any]]:
        conn = psycopg.connect(self.database_url, row_factory=dict_row)
        try:
            if register_vec:
                register_vector(conn)
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connection(register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute(sql)

    def health_check(self) -> dict[str, Any]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS doc_count FROM documents;")
                doc_count = cur.fetchone()["doc_count"]
                cur.execute("SELECT COUNT(*) AS chunk_count FROM chunks;")
                chunk_count = cur.fetchone()["chunk_count"]
        return {"status": "ok", "documents": doc_count, "chunks": chunk_count}

    def upsert_document(
        self,
        *,
        filename: str,
        title: str | None,
        source_url: str | None,
        doc_type: str,
        total_pages: int,
        file_hash: str,
    ) -> int:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (filename, title, source_url, doc_type, total_pages, file_hash)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (filename) DO UPDATE SET
                        title = EXCLUDED.title,
                        source_url = EXCLUDED.source_url,
                        doc_type = EXCLUDED.doc_type,
                        total_pages = EXCLUDED.total_pages,
                        file_hash = EXCLUDED.file_hash,
                        ingested_at = NOW()
                    RETURNING id;
                    """,
                    (filename, title, source_url, doc_type, total_pages, file_hash),
                )
                row = cur.fetchone()
                return int(row["id"])

    def replace_document_chunks(
        self,
        document_id: int,
        chunks: list[dict[str, Any]],
    ) -> int:
        """Replace all chunks for a document atomically."""
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM chunks WHERE document_id = %s;", (document_id,))
                if not chunks:
                    return 0
                cur.executemany(
                    """
                    INSERT INTO chunks (
                        document_id, filename, page_number, chunk_index,
                        chunk_type, content, tokenized_content, embedding, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    [
                        (
                            document_id,
                            c["filename"],
                            c["page_number"],
                            c["chunk_index"],
                            c["chunk_type"],
                            c["content"],
                            c["tokenized_content"],
                            c["embedding"],
                            Jsonb(c.get("metadata", {})),
                        )
                        for c in chunks
                    ],
                )
                return len(chunks)

    def list_documents(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT d.id, d.filename, d.title, d.doc_type, d.total_pages,
                           d.ingested_at, COUNT(c.id) AS chunk_count
                    FROM documents d
                    LEFT JOIN chunks c ON c.document_id = d.id
                    GROUP BY d.id
                    ORDER BY d.filename;
                    """
                )
                return list(cur.fetchall())

    def fetch_all_chunks_for_bm25(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, document_id, filename, page_number, chunk_index,
                           chunk_type, content, tokenized_content, metadata
                    FROM chunks
                    ORDER BY id;
                    """
                )
                return list(cur.fetchall())

    def search_vector(
        self,
        query_embedding: list[float],
        limit: int = 20,
        filename_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        where_clause = "WHERE filename = %s" if filename_filter else ""
        params: list[Any] = [query_embedding]
        if filename_filter:
            params.append(filename_filter)
        params.extend([query_embedding, limit])

        sql = f"""
            SELECT id, document_id, filename, page_number, chunk_index,
                   chunk_type, content, metadata,
                   1 - (embedding <=> %s::vector) AS score
            FROM chunks
            {where_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return list(cur.fetchall())

    def search_fulltext(
        self,
        tokenized_query: str,
        limit: int = 20,
        filename_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Full-text keyword search over Thai-tokenized tsvector using websearch/plain OR logic."""
        tokens = [t.strip() for t in tokenized_query.split() if t.strip()]
        if not tokens:
            return []

        # Use OR-joined tsquery over Thai tokens so partial multi-word matches rank cleanly
        safe_tokens = [t.replace("'", "").replace("&", "").replace("|", "").replace("!", "").replace(":", "") for t in tokens]
        safe_tokens = [t for t in safe_tokens if t]
        if not safe_tokens:
            return []
        tsquery_str = " | ".join(safe_tokens)

        where_extra = "AND filename = %s" if filename_filter else ""
        params: list[Any] = [tsquery_str, tsquery_str]
        if filename_filter:
            params.append(filename_filter)
        params.append(limit)

        sql = f"""
            SELECT id, document_id, filename, page_number, chunk_index,
                   chunk_type, content, metadata,
                   ts_rank_cd(search_vector, to_tsquery('simple', %s), 32) AS score
            FROM chunks
            WHERE search_vector @@ to_tsquery('simple', %s)
            {where_extra}
            ORDER BY score DESC
            LIMIT %s;
        """
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return list(cur.fetchall())
