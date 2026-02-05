from enum import StrEnum

import psycopg2
from psycopg2.extras import RealDictCursor

from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"  # Euclidean distance (<->)
    COSINE_DISTANCE = "cosine"  # Cosine distance (<=>)


class TextProcessor:
    """Processor for text documents that handles chunking, embedding, storing, and retrieval"""

    def __init__(self, embeddings_client: DialEmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=self.db_config['host'],
            port=self.db_config['port'],
            database=self.db_config['database'],
            user=self.db_config['user'],
            password=self.db_config['password']
        )

    def process_text_file(self, file_path: str, chunk_size: int, overlap: int, dimensions: int, truncate_table: bool):
        with self._get_connection() as conn:
            with conn.cursor() as cursor:
                if truncate_table:
                    cursor.execute("TRUNCATE TABLE vectors")

                with open(file_path, "r", encoding="utf-8") as file:
                    content = file.read()

                chunks = chunk_text(content, chunk_size, overlap)
                embeddings = self.embeddings_client.get_embeddings(chunks, dimensions)

                records = []
                for text, embedding in zip(chunks, embeddings):
                    embedding_str = "[" + ",".join(map(str, embedding)) + "]"
                    records.append((text, embedding_str))

                cursor.executemany(
                    "INSERT INTO vectors (text, embedding) VALUES (%s, %s::vector)",
                    records,
                )
                conn.commit()
        


    def search(self, query: str, search_mode: SearchMode, top_k: int, min_score: float, dimensions: int) -> list[dict]:
        """Search for relevant documents based on the query and search mode"""
        query_embedding = self.embeddings_client.get_embeddings([query])[0]

        distance_operator = "<->" if search_mode == SearchMode.EUCLIDIAN_DISTANCE else "<=>"
        distance_threshold = min_score

        with self._get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                sql_query = f"""
                    SELECT text, embedding {distance_operator} %s::vector AS distance
                    FROM vectors
                    WHERE embedding {distance_operator} %s::vector <= %s
                    ORDER BY distance
                    LIMIT %s
                """
                embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"
                cursor.execute(sql_query, (embedding_str, embedding_str, distance_threshold, top_k))
                results = cursor.fetchall()
                return results

