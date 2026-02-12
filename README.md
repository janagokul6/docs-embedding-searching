# PDF Vector Embedding Search System

A system for processing PDF documents, generating vector embeddings using HuggingFace sentence-transformers, storing them in PostgreSQL with pgvector extension, and performing semantic search.

## Features

- PDF text extraction and intelligent chunking
- Vector embedding generation using HuggingFace models
- PostgreSQL with pgvector for efficient vector storage and search
- Semantic similarity search
- User authentication table (ready for future use)

## Prerequisites

- Docker and Docker Compose
- Python 3.8+
- pip

## Setup

### 1. Clone and Navigate to Project

```bash
cd /home/g/coding/pg-vector
```

### 2. Start PostgreSQL with pgvector

Start the Docker container:

```bash
docker-compose up -d
```

This will start a PostgreSQL 15 container with the pgvector extension enabled. The database will be available at `localhost:5434`.

To check if the container is running:

```bash
docker ps
```

To view logs:

```bash
docker-compose logs -f
```

### 3. Install Python Dependencies

Create a virtual environment (recommended):

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` if needed (defaults should work for local Docker setup):

```env
DB_HOST=localhost
DB_PORT=5434
DB_NAME=vector_db
DB_USER=postgres
DB_PASSWORD=postgres
EMBEDDING_DIMENSION=384
```

## Usage

### Process PDF Document

Extract text, chunk it, generate embeddings, and store in the database:

```bash
python src/main.py process-pdf "doc/Data Structures and Algorithms Interview Questions.pdf"
```

Options:
- `--chunk-size`: Size of text chunks in characters (default: 1000)
- `--overlap`: Overlap between chunks in characters (default: 200)

Example:

```bash
python src/main.py process-pdf "doc/Data Structures and Algorithms Interview Questions.pdf" --chunk-size 800 --overlap 150
```

### Search Documents

Search for semantically similar content:

```bash
python src/main.py search "What is an algorithm?"
```

Options:
- `--top-k`: Number of results to return (default: 5)

Example:

```bash
python src/main.py search "binary search algorithm" --top-k 10
```

### View Stored Chunks

View chunks stored in the database:

```bash
python src/main.py view-chunks
```

Options:
- `--limit`: Number of chunks to display (default: 10)

## Project Structure

```
pg-vector/
├── doc/
│   └── Data Structures and Algorithms Interview Questions.pdf
├── src/
│   ├── pdf_processor.py      # PDF text extraction and chunking
│   ├── embeddings.py         # HuggingFace embedding generation
│   ├── database.py           # Database connection and operations
│   ├── search.py             # Vector similarity search
│   └── main.py               # Main orchestration script
├── docker-compose.yml        # PostgreSQL with pgvector setup
├── requirements.txt          # Python dependencies
├── .env.example             # Environment variables template
└── README.md                # This file
```

## Database Schema

### Users Table

The `users` table is created for future authentication:

- `id`: Primary key
- `username`: Unique username
- `email`: Unique email address
- `password_hash`: Bcrypt hashed password
- `created_at`, `updated_at`, `last_login`: Timestamps
- `is_active`: Boolean flag

### Document Chunks Table

The `document_chunks` table stores PDF chunks with embeddings:

- `id`: Primary key
- `chunk_text`: Text content of the chunk
- `chunk_index`: Index of chunk within the page
- `page_number`: Page number from PDF
- `embedding`: Vector embedding (384 or 768 dimensions)
- `metadata`: JSON metadata
- `created_at`: Timestamp

## Technical Details

### Embedding Model

Default model: `all-MiniLM-L6-v2` (384 dimensions)
- Fast and efficient
- Good quality for most use cases

Alternative: `all-mpnet-base-v2` (768 dimensions)
- Better quality but slower
- Change in `src/embeddings.py`: `EmbeddingGenerator('all-mpnet-base-v2')`
- Update `EMBEDDING_DIMENSION` in `.env` to 768

### Chunking Strategy

- Default chunk size: 1000 characters
- Overlap: 200 characters
- Preserves context with sliding window
- Breaks at word boundaries when possible

### Vector Search

- Uses cosine similarity via pgvector's `<=>` operator
- IVFFlat index for approximate nearest neighbor search
- Returns top-k most similar chunks with similarity scores

## Troubleshooting

### Database Connection Issues

1. Ensure Docker container is running:
   ```bash
   docker ps
   ```

2. Check database logs:
   ```bash
   docker-compose logs postgres
   ```

3. Verify connection settings in `.env`

### Embedding Model Download

The first run will download the HuggingFace model (about 80MB for all-MiniLM-L6-v2). Ensure you have internet connection.

### Memory Issues

If processing large PDFs:
- Reduce `chunk_size` to create smaller chunks
- Process in batches if needed

## Stopping the Database

To stop the PostgreSQL container:

```bash
docker-compose down
```

To stop and remove volumes (deletes all data):

```bash
docker-compose down -v
```

## Future Enhancements

- User authentication integration
- REST API for search
- Web interface
- Multiple document support
- Document metadata management
- Search history

## License

This project is for educational purposes.
