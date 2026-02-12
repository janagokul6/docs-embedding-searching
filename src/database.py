"""
Database connection, schema, and operations module.
"""
import os
import json
import psycopg2
from psycopg2.extras import execute_values, Json
from psycopg2.extensions import register_adapter, AsIs
import numpy as np
from typing import List, Dict, Optional, Tuple
import bcrypt
from datetime import datetime


# Register numpy array adapter for pgvector
def adapt_numpy_array(numpy_array):
    """Adapt numpy array for PostgreSQL."""
    return AsIs("'" + str(list(numpy_array)) + "'")


register_adapter(np.ndarray, adapt_numpy_array)


class Database:
    """Database connection and operations."""
    
    def __init__(self):
        """Initialize database connection from environment variables."""
        self.conn = None
        self.connect()
        self.init_schema()
    
    def connect(self):
        """Connect to PostgreSQL database."""
        try:
            self.conn = psycopg2.connect(
                host=os.getenv('DB_HOST', 'localhost'),
                port=os.getenv('DB_PORT', '5432'),
                database=os.getenv('DB_NAME', 'vector_db'),
                user=os.getenv('DB_USER', 'postgres'),
                password=os.getenv('DB_PASSWORD', 'postgres')
            )
            self.conn.autocommit = True
        except Exception as e:
            raise Exception(f"Error connecting to database: {str(e)}")
    
    def init_schema(self):
        """Initialize database schema: enable pgvector, create tables."""
        cursor = self.conn.cursor()
        
        try:
            # Enable pgvector extension
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            
            # Create users table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    username VARCHAR(255) UNIQUE NOT NULL,
                    email VARCHAR(255) UNIQUE NOT NULL,
                    password_hash VARCHAR(255) NOT NULL,
                    created_at TIMESTAMP DEFAULT NOW(),
                    updated_at TIMESTAMP DEFAULT NOW(),
                    last_login TIMESTAMP,
                    is_active BOOLEAN DEFAULT TRUE
                );
            """)
            
            # Create indexes on users table
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_users_username ON users(username);
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
            """)
            
            # Create document_chunks table
            # First check if table exists to determine embedding dimension
            cursor.execute("""
                SELECT EXISTS (
                    SELECT FROM information_schema.tables 
                    WHERE table_name = 'document_chunks'
                );
            """)
            table_exists = cursor.fetchone()[0]
            
            if not table_exists:
                # Default to 384 dimensions (all-MiniLM-L6-v2)
                # Can be changed if using different model
                embedding_dim = int(os.getenv('EMBEDDING_DIMENSION', '384'))
                cursor.execute(f"""
                    CREATE TABLE document_chunks (
                        id SERIAL PRIMARY KEY,
                        chunk_text TEXT NOT NULL,
                        chunk_index INTEGER,
                        page_number INTEGER,
                        embedding vector({embedding_dim}),
                        metadata JSONB,
                        created_at TIMESTAMP DEFAULT NOW()
                    );
                """)
                
                # Create vector index for similarity search
                cursor.execute("""
                    CREATE INDEX ON document_chunks 
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100);
                """)
            
            self.conn.commit()
        except Exception as e:
            self.conn.rollback()
            raise Exception(f"Error initializing schema: {str(e)}")
        finally:
            cursor.close()
    
    def insert_chunks(self, chunks: List[Dict], embeddings: List[np.ndarray]):
        """
        Insert document chunks with embeddings into database.
        
        Args:
            chunks: List of chunk dictionaries with chunk_text, chunk_index, page_number, metadata
            embeddings: List of numpy arrays (embeddings)
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")
        
        cursor = self.conn.cursor()
        
        try:
            # Prepare data for batch insert
            formatted_values = []
            for chunk, embedding in zip(chunks, embeddings):
                # Format embedding as string for pgvector: '[1,2,3]'
                embedding_list = embedding.tolist()
                embedding_str = '[' + ','.join(map(str, embedding_list)) + ']'
                # Convert metadata to JSONB format
                metadata = chunk.get('metadata', {})
                formatted_values.append((
                    chunk['chunk_text'],
                    chunk['chunk_index'],
                    chunk['page_number'],
                    embedding_str,
                    Json(metadata)  # Use Json adapter for JSONB
                ))
            
            # Batch insert
            execute_values(
                cursor,
                """
                INSERT INTO document_chunks (chunk_text, chunk_index, page_number, embedding, metadata)
                VALUES %s
                """,
                formatted_values
            )
            
            self.conn.commit()
        except Exception as e:
            self.conn.rollback()
            raise Exception(f"Error inserting chunks: {str(e)}")
        finally:
            cursor.close()
    
    def search_similar(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        """
        Search for similar chunks using cosine similarity.
        
        Args:
            query_embedding: Query embedding as numpy array
            top_k: Number of top results to return
            
        Returns:
            List of dictionaries with chunk information and similarity score
        """
        cursor = self.conn.cursor()
        
        try:
            # Use cosine distance (<=> operator) and convert to similarity
            # Format embedding as string for pgvector
            embedding_str = '[' + ','.join(map(str, query_embedding.tolist())) + ']'
            cursor.execute("""
                SELECT 
                    id,
                    chunk_text,
                    chunk_index,
                    page_number,
                    metadata,
                    1 - (embedding <=> %s::vector) as similarity
                FROM document_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """, (embedding_str, embedding_str, top_k))
            
            results = []
            for row in cursor.fetchall():
                results.append({
                    'id': row[0],
                    'chunk_text': row[1],
                    'chunk_index': row[2],
                    'page_number': row[3],
                    'metadata': row[4],
                    'similarity': float(row[5])
                })
            
            return results
        except Exception as e:
            raise Exception(f"Error searching: {str(e)}")
        finally:
            cursor.close()
    
    # User management functions
    def create_user(self, username: str, email: str, password: str) -> int:
        """
        Create a new user.
        
        Args:
            username: Username
            email: Email address
            password: Plain text password (will be hashed)
            
        Returns:
            User ID
        """
        cursor = self.conn.cursor()
        
        try:
            # Hash password
            password_hash = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
            
            cursor.execute("""
                INSERT INTO users (username, email, password_hash)
                VALUES (%s, %s, %s)
                RETURNING id
            """, (username, email, password_hash))
            
            user_id = cursor.fetchone()[0]
            self.conn.commit()
            return user_id
        except psycopg2.IntegrityError as e:
            self.conn.rollback()
            raise Exception("Username or email already exists")
        except Exception as e:
            self.conn.rollback()
            raise Exception(f"Error creating user: {str(e)}")
        finally:
            cursor.close()
    
    def authenticate_user(self, username: str, password: str) -> Optional[Dict]:
        """
        Authenticate a user.
        
        Args:
            username: Username or email
            password: Plain text password
            
        Returns:
            User dictionary if authenticated, None otherwise
        """
        cursor = self.conn.cursor()
        
        try:
            cursor.execute("""
                SELECT id, username, email, password_hash, is_active
                FROM users
                WHERE (username = %s OR email = %s) AND is_active = TRUE
            """, (username, username))
            
            row = cursor.fetchone()
            if not row:
                return None
            
            user_id, db_username, email, password_hash, is_active = row
            
            # Verify password
            if bcrypt.checkpw(password.encode('utf-8'), password_hash.encode('utf-8')):
                # Update last_login
                cursor.execute("""
                    UPDATE users
                    SET last_login = NOW()
                    WHERE id = %s
                """, (user_id,))
                self.conn.commit()
                
                return {
                    'id': user_id,
                    'username': db_username,
                    'email': email,
                    'is_active': is_active
                }
            
            return None
        except Exception as e:
            raise Exception(f"Error authenticating user: {str(e)}")
        finally:
            cursor.close()
    
    def get_user_by_username(self, username: str) -> Optional[Dict]:
        """Get user by username."""
        cursor = self.conn.cursor()
        
        try:
            cursor.execute("""
                SELECT id, username, email, created_at, last_login, is_active
                FROM users
                WHERE username = %s
            """, (username,))
            
            row = cursor.fetchone()
            if row:
                return {
                    'id': row[0],
                    'username': row[1],
                    'email': row[2],
                    'created_at': row[3],
                    'last_login': row[4],
                    'is_active': row[5]
                }
            return None
        except Exception as e:
            raise Exception(f"Error getting user: {str(e)}")
        finally:
            cursor.close()
    
    def get_user_by_email(self, email: str) -> Optional[Dict]:
        """Get user by email."""
        cursor = self.conn.cursor()
        
        try:
            cursor.execute("""
                SELECT id, username, email, created_at, last_login, is_active
                FROM users
                WHERE email = %s
            """, (email,))
            
            row = cursor.fetchone()
            if row:
                return {
                    'id': row[0],
                    'username': row[1],
                    'email': row[2],
                    'created_at': row[3],
                    'last_login': row[4],
                    'is_active': row[5]
                }
            return None
        except Exception as e:
            raise Exception(f"Error getting user: {str(e)}")
        finally:
            cursor.close()
    
    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
