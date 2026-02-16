# Couchbase NL2SQL - Natural Language to SQL++ Converter

A RAG-based system for converting natural language questions to SQL++ queries for Couchbase, designed to handle databases with 1000+ collections.

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Natural        │     │  Schema          │     │  Vector         │
│  Language       │────>│  Retriever       │────>│  Index          │
│  Question       │     │  (RAG)           │     │  (Embeddings)   │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                │
                                │ Top-K relevant schemas
                                ▼
                        ┌──────────────────┐
                        │  Query           │
                        │  Verifier        │
                        └──────────────────┘
                                │
                                │ Validated context
                                ▼
                        ┌──────────────────┐     ┌─────────────────┐
                        │  LLM             │────>│  SQL++          │
                        │  (GPT-4)         │     │  Query          │
                        └──────────────────┘     └─────────────────┘
```

## Components

### 1. CollectionSchema
Represents metadata about a Couchbase collection:
- Bucket, scope, collection names
- Field names and types
- Available indexes
- Relationships to other collections
- Constraints

### 2. VectorIndex
In-memory vector index for fast similarity search:
- Uses cosine similarity
- Supports batch indexing for 1000+ collections
- Persistence to disk

### 3. SchemaRetriever
RAG-based retrieval of relevant collection schemas:
- Embeds collection metadata using OpenAI embeddings
- Retrieves top-K most relevant collections for a query
- Configurable similarity threshold

### 4. QueryVerifier
Validates generated SQL++ queries:
- Checks syntax basics (SELECT, FROM, balanced brackets)
- Verifies collection references exist
- Validates against constraints

### 5. NL2SQLConverter
Main orchestrator:
- Registers collection schemas
- Retrieves relevant schemas for questions
- Generates SQL++ using LLM with schema context
- Validates and retries if needed

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Set environment variables:
```bash
export OPENAI_API_KEY="your-api-key"

# For live schema extraction:
export COUCHBASE_CONNECTION_STRING="couchbase://localhost"
export COUCHBASE_USERNAME="Administrator"
export COUCHBASE_PASSWORD="password"
```

## Usage

### Basic Usage

```python
from nl2sql import NL2SQLConverter, CollectionSchema

# Initialize converter
converter = NL2SQLConverter()

# Register collection schemas
schema = CollectionSchema(
    bucket="ecommerce",
    scope="inventory",
    collection="products",
    description="Product catalog with pricing",
    sample_fields=["id", "name", "price", "category"],
    field_types={"id": "string", "price": "number"},
    indexes=["idx_products_category"]
)
converter.register_collection(schema)

# Convert natural language to SQL++
result = converter.convert("Find all products under $50")
print(result["query"])
```

### Extract Schemas from Live Cluster

```python
from schema_extractor import CouchbaseSchemaExtractor
from nl2sql import NL2SQLConverter

# Extract schemas from Couchbase
extractor = CouchbaseSchemaExtractor()
extractor.connect()
schemas = extractor.extract_all_schemas()
extractor.disconnect()

# Initialize converter with extracted schemas
converter = NL2SQLConverter()
converter.register_collections(schemas)

# Now convert queries
result = converter.convert("Show me customer orders from last week")
```

### Persistence

```python
# Save indexed schemas
converter.save("/path/to/index")

# Load previously indexed schemas
converter = NL2SQLConverter()
converter.load("/path/to/index")
```

## Scaling to 1000+ Collections

The RAG approach enables efficient handling of large schema sets:

1. **Batch Embedding**: Collections are embedded in batches of 100
2. **Selective Retrieval**: Only top-K relevant schemas are sent to LLM
3. **Persistence**: Index can be saved and loaded to avoid re-embedding
4. **Configurable Context**: Adjust `top_k_collections` and `min_similarity`

```python
# For large databases, tune retrieval parameters
result = converter.convert(
    question="Find high-value orders",
    top_k_collections=15,  # Retrieve more candidates
    min_similarity=0.4,    # Higher threshold for precision
    verify=True,
    max_retries=2
)
```

## SQL++ Features Supported

- Fully qualified collection paths
- UNNEST for array operations
- NEST/JOIN operations
- META().id for document keys
- USE KEYS for key lookups
- ARRAY expressions
- ANY/EVERY predicates
- Subqueries
