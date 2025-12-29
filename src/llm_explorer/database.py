"""SQLite database for tracking LLM explorations."""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import sqlite3


class ExplorationDatabase:
    """Database for tracking LLM explorations."""

    def __init__(self, db_path: str | Path = "explorations.db"):
        """Initialize the database.

        Args:
            db_path: Path to the SQLite database file.
        """
        self.db_path = Path(db_path)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Initialize the database schema."""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS explorations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    total_generations INTEGER NOT NULL,
                    successful INTEGER NOT NULL,
                    failed INTEGER NOT NULL,
                    supervisor_model TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS generation_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    exploration_id INTEGER NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    content TEXT,
                    thought_index INTEGER NOT NULL,
                    thinking_level TEXT,
                    tokens_used INTEGER,
                    error TEXT,
                    FOREIGN KEY (exploration_id) REFERENCES explorations(id) ON DELETE CASCADE
                )
            """)

            # Chat sessions for interactive chat
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    exploration_id INTEGER,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (exploration_id) REFERENCES explorations(id) ON DELETE SET NULL
                )
            """)

            # Migration: Add exploration_id column if it doesn't exist (for existing databases)
            try:
                conn.execute("""
                    ALTER TABLE chat_sessions ADD COLUMN exploration_id INTEGER DEFAULT NULL
                """)
            except sqlite3.OperationalError:
                # Column already exists, ignore error
                pass

            conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tokens_used INTEGER,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                )
            """)

            # Create indexes for faster queries
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_explorations_timestamp
                ON explorations(timestamp DESC)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_explorations_model
                ON generation_results(provider, model)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_generation_results_exploration_id
                ON generation_results(exploration_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated
                ON chat_sessions(updated_at DESC)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chat_messages_session
                ON chat_messages(session_id)
            """)

            conn.commit()

    def save_exploration(
        self,
        timestamp: str,
        prompt: str,
        config: dict,
        results: list[dict],
        total_generations: int,
        successful: int,
        failed: int,
        supervisor_model: Optional[str] = None,
    ) -> int:
        """Save an exploration to the database.

        Args:
            timestamp: ISO format timestamp of the exploration.
            prompt: The prompt used for exploration.
            config: Configuration dictionary.
            results: List of generation result dictionaries.
            total_generations: Total number of generations.
            successful: Number of successful generations.
            failed: Number of failed generations.
            supervisor_model: Supervisor model used (if any).

        Returns:
            The ID of the inserted exploration.
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO explorations (
                    timestamp, prompt, config_json, total_generations,
                    successful, failed, supervisor_model
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    prompt,
                    json.dumps(config),
                    total_generations,
                    successful,
                    failed,
                    supervisor_model,
                ),
            )
            exploration_id = cursor.lastrowid

            # Insert generation results
            for result in results:
                conn.execute(
                    """
                    INSERT INTO generation_results (
                        exploration_id, provider, model, content, thought_index,
                        thinking_level, tokens_used, error
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        exploration_id,
                        result.get("provider"),
                        result.get("model"),
                        result.get("content"),
                        result.get("thought_index"),
                        result.get("thinking_level"),
                        result.get("tokens_used"),
                        result.get("error"),
                    ),
                )

            conn.commit()
            return exploration_id

    def list_explorations(
        self,
        limit: int = 20,
        offset: int = 0,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        successful_only: bool = False,
    ) -> list[dict]:
        """List explorations from the database.

        Args:
            limit: Maximum number of explorations to return.
            offset: Number of explorations to skip.
            provider: Filter by provider name.
            model: Filter by model name.
            successful_only: Only return explorations with no failures.

        Returns:
            List of exploration dictionaries.
        """
        with self._get_connection() as conn:
            query = """
                SELECT
                    e.id,
                    e.timestamp,
                    e.prompt,
                    e.config_json,
                    e.total_generations,
                    e.successful,
                    e.failed,
                    e.supervisor_model,
                    e.created_at,
                    GROUP_CONCAT(DISTINCT gr.provider || '/' || gr.model) as models_used
                FROM explorations e
                LEFT JOIN generation_results gr ON e.id = gr.exploration_id
            """

            conditions = []
            params = []

            if provider:
                conditions.append("gr.provider = ?")
                params.append(provider)

            if model:
                conditions.append("gr.model = ?")
                params.append(model)

            if successful_only:
                conditions.append("e.failed = 0")

            if conditions:
                query += " WHERE " + " AND ".join(conditions)

            query += """
                GROUP BY e.id
                ORDER BY e.timestamp DESC
                LIMIT ? OFFSET ?
            """
            params.extend([limit, offset])

            rows = conn.execute(query, params).fetchall()

            # Parse output_dir from config_json for each row
            results = []
            for row in rows:
                row_dict = dict(row)
                # Extract output_dir from config_json (stored as JSON)
                try:
                    config = json.loads(row_dict.get("config_json", "{}"))
                    output_dir = config.get("output_dir", "outputs")
                    # Convert to absolute path
                    row_dict["output_dir"] = str(Path(output_dir).resolve())
                except (json.JSONDecodeError, TypeError):
                    row_dict["output_dir"] = str(Path("outputs").resolve())
                results.append(row_dict)

            return results

    def get_exploration(self, exploration_id: int) -> Optional[dict]:
        """Get a single exploration by ID with all results.

        Args:
            exploration_id: The ID of the exploration.

        Returns:
            Exploration dictionary with results, or None if not found.
        """
        with self._get_connection() as conn:
            # Get exploration
            row = conn.execute(
                "SELECT * FROM explorations WHERE id = ?",
                (exploration_id,),
            ).fetchone()

            if not row:
                return None

            exploration = dict(row)
            exploration["config"] = json.loads(exploration["config_json"])
            del exploration["config_json"]

            # Get generation results
            rows = conn.execute(
                "SELECT * FROM generation_results WHERE exploration_id = ? ORDER BY thought_index",
                (exploration_id,),
            ).fetchall()

            exploration["results"] = [dict(row) for row in rows]

            return exploration

    def search_by_prompt(self, search_term: str, limit: int = 20) -> list[dict]:
        """Search explorations by prompt content.

        Args:
            search_term: Term to search for in prompts.
            limit: Maximum number of results.

        Returns:
            List of matching explorations.
        """
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    e.id, e.timestamp, e.prompt, e.total_generations,
                    e.successful, e.failed, e.supervisor_model, e.created_at
                FROM explorations e
                WHERE e.prompt LIKE ?
                ORDER BY e.timestamp DESC
                LIMIT ?
                """,
                (f"%{search_term}%", limit),
            ).fetchall()

            return [dict(row) for row in rows]

    def get_stats(self) -> dict:
        """Get overall statistics about explorations.

        Returns:
            Dictionary with statistics.
        """
        with self._get_connection() as conn:
            total = conn.execute("SELECT COUNT(*) FROM explorations").fetchone()[0]
            total_generations = conn.execute(
                "SELECT SUM(total_generations) FROM explorations"
            ).fetchone()[0] or 0
            total_successful = conn.execute(
                "SELECT SUM(successful) FROM explorations"
            ).fetchone()[0] or 0
            total_failed = conn.execute(
                "SELECT SUM(failed) FROM explorations"
            ).fetchone()[0] or 0

            # Top providers
            top_providers = conn.execute("""
                SELECT provider, COUNT(*) as count
                FROM generation_results
                GROUP BY provider
                ORDER BY count DESC
                LIMIT 5
            """).fetchall()

            # Top models
            top_models = conn.execute("""
                SELECT provider || '/' || model as model, COUNT(*) as count
                FROM generation_results
                GROUP BY model
                ORDER BY count DESC
                LIMIT 10
            """).fetchall()

            return {
                "total_explorations": total,
                "total_generations": total_generations,
                "total_successful": total_successful,
                "total_failed": total_failed,
                "success_rate": (
                    total_successful / total_generations * 100
                    if total_generations > 0
                    else 0
                ),
                "top_providers": [dict(row) for row in top_providers],
                "top_models": [dict(row) for row in top_models],
            }

    def delete_exploration(self, exploration_id: int) -> bool:
        """Delete an exploration by ID.

        Args:
            exploration_id: The ID of the exploration to delete.

        Returns:
            True if deleted, False if not found.
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM explorations WHERE id = ?",
                (exploration_id,),
            )
            conn.commit()
            return cursor.rowcount > 0

    # ===== Chat Sessions =====

    def create_chat_session(self, provider: str, model: str, title: Optional[str] = None,
                           exploration_id: Optional[int] = None) -> int:
        """Create a new chat session.

        Args:
            provider: The provider name.
            model: The model name.
            title: Optional title for the chat session.
            exploration_id: Optional exploration ID for context.

        Returns:
            The ID of the created session.
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO chat_sessions (title, provider, model, exploration_id) VALUES (?, ?, ?, ?)",
                (title, provider, model, exploration_id),
            )
            conn.commit()
            return cursor.lastrowid

    def save_chat_message(self, session_id: int, role: str, content: str, tokens_used: Optional[int] = None) -> int:
        """Save a chat message.

        Args:
            session_id: The ID of the chat session.
            role: The role (user or assistant).
            content: The message content.
            tokens_used: Optional token count.

        Returns:
            The ID of the created message.
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO chat_messages (session_id, role, content, tokens_used) VALUES (?, ?, ?, ?)",
                (session_id, role, content, tokens_used),
            )
            # Update session updated_at
            conn.execute(
                "UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (session_id,),
            )
            conn.commit()
            return cursor.lastrowid

    def list_chat_sessions(self, limit: int = 20, offset: int = 0) -> list[dict]:
        """List chat sessions.

        Args:
            limit: Maximum number of sessions to return.
            offset: Number of sessions to skip.

        Returns:
            List of chat sessions.
        """
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT
                    s.id,
                    s.title,
                    s.provider,
                    s.model,
                    s.exploration_id,
                    e.prompt as exploration_prompt,
                    s.created_at,
                    s.updated_at,
                    COUNT(m.id) as message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON s.id = m.session_id
                LEFT JOIN explorations e ON s.exploration_id = e.id
                GROUP BY s.id
                ORDER BY s.updated_at DESC
                LIMIT ? OFFSET ?
            """, (limit, offset)).fetchall()

            sessions = []
            for row in rows:
                session = dict(row)

                # Parse exploration_id to get exploration_ids list
                exploration_id = session.get("exploration_id")
                exploration_ids = []
                if exploration_id:
                    if isinstance(exploration_id, int):
                        exploration_ids = [exploration_id]
                    else:
                        # Try to parse as JSON string
                        try:
                            exploration_ids = json.loads(exploration_id)
                        except (json.JSONDecodeError, TypeError):
                            # If it's not a valid JSON, treat as single ID
                            exploration_ids = [exploration_id]
                session["exploration_ids"] = exploration_ids

                sessions.append(session)

            return sessions

    def get_chat_session(self, session_id: int) -> Optional[dict]:
        """Get a chat session with all messages.

        Args:
            session_id: The ID of the session.

        Returns:
            Session dict with messages, or None if not found.
        """
        with self._get_connection() as conn:
            # Get session with exploration prompt
            row = conn.execute("""
                SELECT
                    s.*,
                    e.prompt as exploration_prompt
                FROM chat_sessions s
                LEFT JOIN explorations e ON s.exploration_id = e.id
                WHERE s.id = ?
            """, (session_id,)).fetchone()

            if not row:
                return None

            session = dict(row)

            # Parse exploration_id to get exploration_ids list
            # exploration_id can be: int (single) or JSON string (multiple)
            exploration_id = session.get("exploration_id")
            exploration_ids = []
            if exploration_id:
                if isinstance(exploration_id, int):
                    exploration_ids = [exploration_id]
                else:
                    # Try to parse as JSON string
                    try:
                        exploration_ids = json.loads(exploration_id)
                    except (json.JSONDecodeError, TypeError):
                        # If it's not a valid JSON, treat as single ID
                        exploration_ids = [exploration_id]
            session["exploration_ids"] = exploration_ids

            # Get messages
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY created_at",
                (session_id,),
            ).fetchall()

            session["messages"] = [dict(row) for row in rows]
            return session

    def delete_chat_session(self, session_id: int) -> bool:
        """Delete a chat session by ID.

        Args:
            session_id: The ID of the session to delete.

        Returns:
            True if deleted, False if not found.
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM chat_sessions WHERE id = ?",
                (session_id,),
            )
            conn.commit()
            return cursor.rowcount > 0
