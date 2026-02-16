"""
Natural Language to SQL++ Conversion for Couchbase
Uses RAG approach with vector indexing for collection schema linking
"""

import os
import json
import hashlib
from typing import Optional
from dataclasses import dataclass, field

import numpy as np
from openai import OpenAI


@dataclass
class CollectionSchema:
    """Represents a Couchbase collection schema"""
    bucket: str
    scope: str
    collection: str
    description: str = ""
    sample_fields: list[str] = field(default_factory=list)
    field_types: dict[str, str] = field(default_factory=dict)
    indexes: list[str] = field(default_factory=list)
    relationships: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    
    @property
    def full_path(self) -> str:
        return f"`{self.bucket}`.`{self.scope}`.`{self.collection}`"
    
    def to_embedding_text(self) -> str:
        """Generate text for embedding that captures collection semantics"""
        parts = [
            f"Collection: {self.collection}",
            f"Path: {self.full_path}",
        ]
        if self.description:
            parts.append(f"Description: {self.description}")
        if self.sample_fields:
            parts.append(f"Fields: {', '.join(self.sample_fields)}")
        if self.relationships:
            parts.append(f"Relationships: {', '.join(self.relationships)}")
        return " | ".join(parts)
    
    def to_context_text(self) -> str:
        """Generate detailed context for LLM prompt"""
        lines = [f"Collection: {self.full_path}"]
        if self.description:
            lines.append(f"  Description: {self.description}")
        if self.sample_fields:
            lines.append(f"  Fields: {', '.join(self.sample_fields)}")
        if self.field_types:
            type_info = [f"{k}: {v}" for k, v in self.field_types.items()]
            lines.append(f"  Field Types: {', '.join(type_info)}")
        if self.indexes:
            lines.append(f"  Indexes: {', '.join(self.indexes)}")
        if self.relationships:
            lines.append(f"  Relationships: {', '.join(self.relationships)}")
        if self.constraints:
            lines.append(f"  Constraints: {', '.join(self.constraints)}")
        return "\n".join(lines)


class VectorIndex:
    """Simple in-memory vector index using numpy"""
    
    def __init__(self, embedding_dim: int = 1536):
        self.embedding_dim = embedding_dim
        self.embeddings: list[np.ndarray] = []
        self.metadata: list[dict] = []
        self._index_built = False
    
    def add(self, embedding: list[float], metadata: dict):
        """Add an embedding with associated metadata"""
        self.embeddings.append(np.array(embedding, dtype=np.float32))
        self.metadata.append(metadata)
        self._index_built = False
    
    def build(self):
        """Build the index (stack embeddings for efficient search)"""
        if self.embeddings:
            self._matrix = np.vstack(self.embeddings)
            self._norms = np.linalg.norm(self._matrix, axis=1, keepdims=True)
            self._normalized = self._matrix / (self._norms + 1e-10)
        self._index_built = True
    
    def search(self, query_embedding: list[float], top_k: int = 10) -> list[tuple[dict, float]]:
        """Search for top_k most similar embeddings using cosine similarity"""
        if not self._index_built:
            self.build()
        
        if not self.embeddings:
            return []
        
        query = np.array(query_embedding, dtype=np.float32)
        query_norm = query / (np.linalg.norm(query) + 1e-10)
        
        similarities = np.dot(self._normalized, query_norm)
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append((self.metadata[idx], float(similarities[idx])))
        return results
    
    def save(self, path: str):
        """Save index to disk"""
        data = {
            "embeddings": [e.tolist() for e in self.embeddings],
            "metadata": self.metadata,
            "embedding_dim": self.embedding_dim
        }
        with open(path, "w") as f:
            json.dump(data, f)
    
    def load(self, path: str):
        """Load index from disk"""
        with open(path, "r") as f:
            data = json.load(f)
        self.embedding_dim = data["embedding_dim"]
        self.embeddings = [np.array(e, dtype=np.float32) for e in data["embeddings"]]
        self.metadata = data["metadata"]
        self.build()


class SchemaRetriever:
    """Retrieves relevant collection schemas using RAG"""
    
    def __init__(self, openai_client: OpenAI, embedding_model: str = "text-embedding-3-small"):
        self.client = openai_client
        self.embedding_model = embedding_model
        self.index = VectorIndex()
        self.schemas: dict[str, CollectionSchema] = {}
        self._embedding_cache: dict[str, list[float]] = {}
    
    def _get_embedding(self, text: str) -> list[float]:
        """Get embedding for text, with caching"""
        cache_key = hashlib.md5(text.encode()).hexdigest()
        if cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]
        
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=text
        )
        embedding = response.data[0].embedding
        self._embedding_cache[cache_key] = embedding
        return embedding
    
    def add_collection(self, schema: CollectionSchema):
        """Add a collection schema to the index"""
        self.schemas[schema.full_path] = schema
        embedding_text = schema.to_embedding_text()
        embedding = self._get_embedding(embedding_text)
        self.index.add(embedding, {"path": schema.full_path})
    
    def add_collections_batch(self, schemas: list[CollectionSchema]):
        """Add multiple collection schemas efficiently"""
        texts = []
        for schema in schemas:
            self.schemas[schema.full_path] = schema
            texts.append(schema.to_embedding_text())
        
        # Batch embedding requests (OpenAI supports up to 2048 inputs)
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=batch_texts
            )
            for j, embedding_data in enumerate(response.data):
                schema = schemas[i + j]
                self.index.add(embedding_data.embedding, {"path": schema.full_path})
        
        self.index.build()
    
    def retrieve(self, query: str, top_k: int = 10, min_similarity: float = 0.3) -> list[CollectionSchema]:
        """Retrieve relevant collections for a query"""
        query_embedding = self._get_embedding(query)
        results = self.index.search(query_embedding, top_k=top_k)
        
        relevant_schemas = []
        for metadata, similarity in results:
            if similarity >= min_similarity:
                schema = self.schemas.get(metadata["path"])
                if schema:
                    relevant_schemas.append(schema)
        
        return relevant_schemas
    
    def retrieve_with_scores(self, query: str, top_k: int = 10) -> list[tuple[CollectionSchema, float]]:
        """Retrieve relevant collections with their similarity scores"""
        query_embedding = self._get_embedding(query)
        results = self.index.search(query_embedding, top_k=top_k)
        
        schemas_with_scores = []
        for metadata, similarity in results:
            schema = self.schemas.get(metadata["path"])
            if schema:
                schemas_with_scores.append((schema, similarity))
        
        return schemas_with_scores
    
    def save(self, path: str):
        """Save retriever state to disk"""
        self.index.save(f"{path}/index.json")
        schemas_data = {k: {
            "bucket": v.bucket,
            "scope": v.scope,
            "collection": v.collection,
            "description": v.description,
            "sample_fields": v.sample_fields,
            "field_types": v.field_types,
            "indexes": v.indexes,
            "relationships": v.relationships,
            "constraints": v.constraints
        } for k, v in self.schemas.items()}
        with open(f"{path}/schemas.json", "w") as f:
            json.dump(schemas_data, f, indent=2)
    
    def load(self, path: str):
        """Load retriever state from disk"""
        self.index.load(f"{path}/index.json")
        with open(f"{path}/schemas.json", "r") as f:
            schemas_data = json.load(f)
        self.schemas = {k: CollectionSchema(**v) for k, v in schemas_data.items()}


class QueryVerifier:
    """Verifies and validates generated SQL++ queries"""
    
    SQL_PLUS_KEYWORDS = {
        "SELECT", "FROM", "WHERE", "JOIN", "LEFT", "RIGHT", "INNER", "OUTER",
        "ON", "AND", "OR", "NOT", "IN", "LIKE", "BETWEEN", "IS", "NULL",
        "ORDER", "BY", "ASC", "DESC", "LIMIT", "OFFSET", "GROUP", "HAVING",
        "COUNT", "SUM", "AVG", "MIN", "MAX", "DISTINCT", "AS", "UNNEST",
        "ARRAY", "OBJECT", "META", "USE", "KEYS", "INDEX", "LET", "NEST",
        "UNION", "INTERSECT", "EXCEPT", "ANY", "EVERY", "SATISFIES", "END",
        "CASE", "WHEN", "THEN", "ELSE", "MISSING", "EXISTS", "WITHIN"
    }
    
    def __init__(self, available_collections: set[str]):
        self.available_collections = available_collections
    
    def verify_collections_used(self, query: str) -> tuple[bool, list[str]]:
        """Check if all collections referenced in query are available"""
        referenced = self._extract_collections(query)
        invalid = [c for c in referenced if c not in self.available_collections]
        return len(invalid) == 0, invalid
    
    def _extract_collections(self, query: str) -> list[str]:
        """Extract collection references from query"""
        collections = []
        # Match patterns like `bucket`.`scope`.`collection` or bucket.scope.collection
        import re
        pattern = r'`([^`]+)`\.`([^`]+)`\.`([^`]+)`|(\w+)\.(\w+)\.(\w+)'
        matches = re.findall(pattern, query, re.IGNORECASE)
        for match in matches:
            if match[0]:  # Backtick format
                collections.append(f"`{match[0]}`.`{match[1]}`.`{match[2]}`")
            elif match[3]:  # Plain format
                collections.append(f"`{match[3]}`.`{match[4]}`.`{match[5]}`")
        return collections
    
    def check_syntax_basics(self, query: str) -> tuple[bool, list[str]]:
        """Basic syntax validation"""
        issues = []
        query_upper = query.upper()
        
        if "SELECT" not in query_upper:
            issues.append("Query must contain SELECT clause")
        if "FROM" not in query_upper:
            issues.append("Query must contain FROM clause")
        
        # Check balanced backticks and parentheses
        if query.count("`") % 2 != 0:
            issues.append("Unbalanced backticks")
        if query.count("(") != query.count(")"):
            issues.append("Unbalanced parentheses")
        
        return len(issues) == 0, issues
    
    def validate(self, query: str) -> tuple[bool, list[str]]:
        """Full validation of generated query"""
        all_issues = []
        
        syntax_ok, syntax_issues = self.check_syntax_basics(query)
        all_issues.extend(syntax_issues)
        
        collections_ok, invalid_collections = self.verify_collections_used(query)
        if invalid_collections:
            all_issues.append(f"Invalid collections referenced: {', '.join(invalid_collections)}")
        
        return len(all_issues) == 0, all_issues


class NL2SQLConverter:
    """Main class for converting natural language to SQL++ for Couchbase"""
    
    SYSTEM_PROMPT = """You are an expert SQL++ query generator for Couchbase. Your task is to convert natural language questions into valid SQL++ queries.

Key SQL++ features in Couchbase:
1. Use backticks for identifiers: `bucket`.`scope`.`collection`
2. UNNEST for array traversal
3. NEST for nested joins
4. META().id for document IDs
5. USE KEYS for key-based lookups
6. MISSING and NULL are different (MISSING = field doesn't exist)
7. ARRAY expressions for transformations
8. ANY/EVERY for array predicates

Always:
- Use fully qualified collection paths: `bucket`.`scope`.`collection`
- Handle nested JSON properly with dot notation
- Consider indexes available for optimization
- Use appropriate JOIN types based on relationships
- Return only the SQL++ query, no explanations"""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        model: str = "gpt-4o",
        embedding_model: str = "text-embedding-3-small"
    ):
        api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env var or pass openai_api_key")
        
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.retriever = SchemaRetriever(self.client, embedding_model)
        self.verifier: Optional[QueryVerifier] = None
    
    def register_collection(self, schema: CollectionSchema):
        """Register a single collection schema"""
        self.retriever.add_collection(schema)
        self._update_verifier()
    
    def register_collections(self, schemas: list[CollectionSchema]):
        """Register multiple collection schemas"""
        self.retriever.add_collections_batch(schemas)
        self._update_verifier()
    
    def _update_verifier(self):
        """Update verifier with current collections"""
        self.verifier = QueryVerifier(set(self.retriever.schemas.keys()))
    
    def _build_context(self, schemas: list[CollectionSchema]) -> str:
        """Build context string from retrieved schemas"""
        if not schemas:
            return "No relevant collections found."
        
        context_parts = ["Available Collections and Schemas:\n"]
        for schema in schemas:
            context_parts.append(schema.to_context_text())
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    def convert(
        self,
        question: str,
        top_k_collections: int = 10,
        min_similarity: float = 0.3,
        verify: bool = True,
        max_retries: int = 2
    ) -> dict:
        """Convert natural language question to SQL++ query"""
        
        # Retrieve relevant collections
        relevant_schemas = self.retriever.retrieve(
            question,
            top_k=top_k_collections,
            min_similarity=min_similarity
        )
        
        return self._generate_query(question, relevant_schemas, verify, max_retries)
    
    def _select_relevant_collections_car(
        self,
        results: list[tuple['CollectionSchema', float]],
        min_score: float = 0.25,
        max_collections: int = 10
    ) -> list[tuple['CollectionSchema', float]]:
        """
        Cluster-based Adaptive Retrieval (CAR) - State of the art from EMNLP 2025.
        
        Based on: "Cluster-based Adaptive Retrieval: Dynamic Context Selection for RAG Applications"
        (Coinbase, 2025)
        
        Uses clustering on similarity scores to find natural breakpoints between
        relevant and less relevant documents.
        
        Algorithm:
        1. Normalize similarity scores to [0, 1]
        2. Create 2D features: (normalized_score, rank_position)
        3. Apply clustering (K-means with silhouette score optimization)
        4. Find cluster boundaries and select cutoff based on gap + position penalty
        
        Args:
            results: List of (schema, score) tuples sorted by score descending
            min_score: Minimum absolute similarity score to be considered
            max_collections: Maximum number of collections to return
        
        Returns:
            Filtered list of (schema, score) tuples
        """
        if not results:
            return []
        
        # Always include at least the top result if it has any relevance
        if results[0][1] < 0.1:
            return []
        
        if len(results) == 1:
            return results
        
        scores = [score for _, score in results]
        n = len(scores)
        
        # Normalize scores to [0, 1] range (higher is better, so we keep direction)
        min_score_val = min(scores)
        max_score_val = max(scores)
        score_range = max_score_val - min_score_val
        
        if score_range < 0.001:
            # All scores nearly identical - return all above min_score threshold
            return [(s, sc) for s, sc in results if sc >= min_score][:max_collections]
        
        # Normalize: convert to distances (lower = more relevant for clustering)
        # We invert so that clustering groups similar relevance levels
        normalized_distances = [(max_score_val - s) / score_range for s in scores]
        
        # Create 2D features: (normalized_distance, normalized_rank)
        features = np.array([[normalized_distances[i], i / n] for i in range(n)])
        
        # Find optimal number of clusters using silhouette score
        best_k = 2
        best_silhouette = -1
        best_labels = None
        
        # Try different k values (2 to min(n-1, 5))
        max_k = min(n - 1, 5) if n > 2 else 2
        
        for k in range(2, max_k + 1):
            try:
                # Simple K-means clustering
                labels = self._kmeans_cluster(features, k)
                silhouette = self._silhouette_score(features, labels)
                
                if silhouette > best_silhouette:
                    best_silhouette = silhouette
                    best_k = k
                    best_labels = labels
            except Exception:
                continue
        
        if best_labels is None:
            # Fallback: return items above min_score
            return [(s, sc) for s, sc in results if sc >= min_score][:max_collections]
        
        # Find cluster boundaries (where label changes)
        boundaries = []
        for i in range(1, n):
            if best_labels[i] != best_labels[i - 1]:
                # Calculate gap at this boundary
                gap = normalized_distances[i] - normalized_distances[i - 1]
                boundaries.append((i, gap))
        
        if not boundaries:
            # No boundaries found - all in one cluster
            # Apply min_score filter
            return [(s, sc) for s, sc in results if sc >= min_score][:max_collections]
        
        # Find best cutoff using gap score + position penalty
        # Score = (gap / max_gap) + (position / n)
        # Higher score = better cutoff point
        max_gap = max(b[1] for b in boundaries)
        
        best_cutoff = n
        best_score = -1
        
        for pos, gap in boundaries:
            if max_gap > 0:
                gap_score = gap / max_gap
            else:
                gap_score = 0
            position_penalty = pos / n  # Prefer later cutoffs (include more)
            total_score = gap_score + position_penalty
            
            if total_score > best_score:
                best_score = total_score
                best_cutoff = pos
        
        # Select documents up to cutoff
        selected = results[:best_cutoff]
        
        # Apply minimum score filter
        selected = [(s, sc) for s, sc in selected if sc >= min_score]
        
        # Ensure at least one result
        if not selected and results[0][1] > 0.1:
            selected = [results[0]]
        
        return selected[:max_collections]
    
    def _kmeans_cluster(self, features: np.ndarray, k: int, max_iter: int = 100) -> np.ndarray:
        """Simple K-means clustering implementation"""
        n = len(features)
        
        # Initialize centroids using k-means++ style
        centroids = [features[0]]
        for _ in range(1, k):
            # Pick next centroid with probability proportional to squared distance
            distances = np.array([min(np.sum((f - c) ** 2) for c in centroids) for f in features])
            probs = distances / (distances.sum() + 1e-10)
            idx = np.random.choice(n, p=probs)
            centroids.append(features[idx])
        centroids = np.array(centroids)
        
        labels = np.zeros(n, dtype=int)
        
        for _ in range(max_iter):
            # Assign points to nearest centroid
            new_labels = np.array([np.argmin([np.sum((f - c) ** 2) for c in centroids]) for f in features])
            
            if np.array_equal(labels, new_labels):
                break
            labels = new_labels
            
            # Update centroids
            for j in range(k):
                mask = labels == j
                if mask.sum() > 0:
                    centroids[j] = features[mask].mean(axis=0)
        
        return labels
    
    def _silhouette_score(self, features: np.ndarray, labels: np.ndarray) -> float:
        """Calculate silhouette score for clustering quality"""
        n = len(features)
        unique_labels = np.unique(labels)
        
        if len(unique_labels) < 2:
            return -1
        
        silhouettes = []
        for i in range(n):
            # a(i) = average distance to points in same cluster
            same_cluster = labels == labels[i]
            if same_cluster.sum() > 1:
                a_i = np.mean([np.sqrt(np.sum((features[i] - features[j]) ** 2)) 
                              for j in range(n) if j != i and same_cluster[j]])
            else:
                a_i = 0
            
            # b(i) = minimum average distance to points in other clusters
            b_i = float('inf')
            for label in unique_labels:
                if label != labels[i]:
                    other_cluster = labels == label
                    if other_cluster.sum() > 0:
                        avg_dist = np.mean([np.sqrt(np.sum((features[i] - features[j]) ** 2)) 
                                           for j in range(n) if other_cluster[j]])
                        b_i = min(b_i, avg_dist)
            
            if b_i == float('inf'):
                b_i = 0
            
            # Silhouette coefficient
            if max(a_i, b_i) > 0:
                s_i = (b_i - a_i) / max(a_i, b_i)
            else:
                s_i = 0
            silhouettes.append(s_i)
        
        return np.mean(silhouettes)
    
    def convert_adaptive(
        self,
        question: str,
        min_score: float = 0.25,
        max_collections: int = 10,
        verify: bool = True,
        max_retries: int = 2
    ) -> dict:
        """
        Convert natural language question to SQL++ using CAR (Cluster-based Adaptive Retrieval).
        
        Uses state-of-the-art clustering-based approach to dynamically select the optimal
        number of collections based on similarity score distribution patterns.
        
        Based on: "Cluster-based Adaptive Retrieval: Dynamic Context Selection for RAG Applications"
        (EMNLP 2025)
        """
        
        # Retrieve all collections with scores (up to max)
        results = self.retriever.retrieve_with_scores(question, top_k=max_collections)
        
        if not results:
            return {
                "query": "",
                "valid": False,
                "issues": ["No matching collection found"],
                "selected_collections": [],
                "similarity_scores": [],
                "all_scores": [],
                "selection_reason": "No collections available",
                "attempts": 0
            }
        
        # Store all scores for debugging/analysis
        all_results_info = [(r[0].collection, r[1]) for r in results]
        
        # Use CAR algorithm for adaptive selection
        selected = self._select_relevant_collections_car(
            results,
            min_score=min_score,
            max_collections=max_collections
        )
        
        if not selected:
            # Fallback: use top result
            selected = [results[0]]
            selection_reason = f"CAR fallback to top result (score {results[0][1]:.4f})"
        else:
            # Build explanation
            scores = [s[1] for s in selected]
            if len(selected) == 1:
                if len(results) > 1:
                    gap = scores[0] - results[1][1]
                    selection_reason = f"CAR selected 1 collection (score: {scores[0]:.4f}, gap to next: {gap:.4f})"
                else:
                    selection_reason = f"CAR selected 1 collection (score: {scores[0]:.4f})"
            else:
                if len(results) > len(selected):
                    next_score = results[len(selected)][1]
                    gap = scores[-1] - next_score
                    selection_reason = f"CAR selected {len(selected)} collections (scores: {scores[0]:.4f} to {scores[-1]:.4f}, gap to next: {gap:.4f})"
                else:
                    selection_reason = f"CAR selected all {len(selected)} collections (scores: {scores[0]:.4f} to {scores[-1]:.4f})"
        
        schemas = [r[0] for r in selected]
        scores = [r[1] for r in selected]
        
        result = self._generate_query(question, schemas, verify, max_retries)
        result["selected_collections"] = [s.collection for s in schemas]
        result["similarity_scores"] = scores
        result["all_scores"] = all_results_info
        result["selection_reason"] = selection_reason
        return result
    
    def _generate_query(
        self,
        question: str,
        relevant_schemas: list[CollectionSchema],
        verify: bool,
        max_retries: int
    ) -> dict:
        """Generate SQL++ query from question using provided schemas"""
        
        context = self._build_context(relevant_schemas)
        
        # Store for return value
        collections_used = [s.full_path for s in relevant_schemas]
        
        user_prompt = f"""Schema Context:
{context}

Natural Language Question:
{question}

Generate the SQL++ query for Couchbase:"""

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
        
        for attempt in range(max_retries + 1):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1
            )
            
            query = response.choices[0].message.content.strip()
            
            # Clean up query (remove markdown code blocks if present)
            if query.startswith("```"):
                lines = query.split("\n")
                query = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])
            query = query.strip()
            
            # Verify if requested
            if verify and self.verifier:
                is_valid, issues = self.verifier.validate(query)
                if not is_valid and attempt < max_retries:
                    # Add feedback for retry
                    messages.append({"role": "assistant", "content": query})
                    messages.append({
                        "role": "user",
                        "content": f"The query has issues: {'; '.join(issues)}. Please fix and regenerate."
                    })
                    continue
                
                return {
                    "query": query,
                    "valid": is_valid,
                    "issues": issues,
                    "collections_used": collections_used,
                    "attempts": attempt + 1
                }
            
            return {
                "query": query,
                "valid": None,
                "issues": [],
                "collections_used": collections_used,
                "attempts": attempt + 1
            }
        
        return {
            "query": query,
            "valid": False,
            "issues": ["Max retries exceeded"],
            "collections_used": collections_used,
            "attempts": max_retries + 1
        }
    
    def save(self, directory: str):
        """Save converter state to directory"""
        os.makedirs(directory, exist_ok=True)
        self.retriever.save(directory)
    
    def load(self, directory: str):
        """Load converter state from directory"""
        self.retriever.load(directory)
        self._update_verifier()


def create_sample_schemas() -> list[CollectionSchema]:
    """Create sample schemas for demonstration"""
    return [
        CollectionSchema(
            bucket="ecommerce",
            scope="inventory",
            collection="products",
            description="Product catalog with pricing and stock information",
            sample_fields=["id", "name", "category", "price", "stock", "description", "tags", "created_at"],
            field_types={"id": "string", "name": "string", "price": "number", "stock": "integer", "tags": "array"},
            indexes=["idx_products_category", "idx_products_price"],
            relationships=["references orders.items.product_id", "references reviews.product_id"],
            constraints=["price > 0", "stock >= 0"]
        ),
        CollectionSchema(
            bucket="ecommerce",
            scope="inventory",
            collection="categories",
            description="Product categories hierarchy",
            sample_fields=["id", "name", "parent_id", "level", "path"],
            field_types={"id": "string", "name": "string", "level": "integer"},
            indexes=["idx_categories_parent"],
            relationships=["self-referential via parent_id", "referenced by products.category"]
        ),
        CollectionSchema(
            bucket="ecommerce",
            scope="sales",
            collection="orders",
            description="Customer orders with line items",
            sample_fields=["id", "customer_id", "items", "total", "status", "created_at", "shipping_address"],
            field_types={"id": "string", "total": "number", "items": "array", "status": "string"},
            indexes=["idx_orders_customer", "idx_orders_status", "idx_orders_date"],
            relationships=["references customers.id via customer_id", "items array references products.id"],
            constraints=["status IN ('pending', 'processing', 'shipped', 'delivered', 'cancelled')"]
        ),
        CollectionSchema(
            bucket="ecommerce",
            scope="sales",
            collection="customers",
            description="Customer profiles and contact information",
            sample_fields=["id", "email", "name", "phone", "addresses", "created_at", "loyalty_tier"],
            field_types={"id": "string", "email": "string", "addresses": "array", "loyalty_tier": "string"},
            indexes=["idx_customers_email", "idx_customers_loyalty"],
            relationships=["referenced by orders.customer_id", "referenced by reviews.customer_id"]
        ),
        CollectionSchema(
            bucket="ecommerce",
            scope="engagement",
            collection="reviews",
            description="Product reviews and ratings from customers",
            sample_fields=["id", "product_id", "customer_id", "rating", "title", "body", "created_at", "helpful_votes"],
            field_types={"id": "string", "rating": "integer", "helpful_votes": "integer"},
            indexes=["idx_reviews_product", "idx_reviews_rating"],
            relationships=["references products.id via product_id", "references customers.id via customer_id"],
            constraints=["rating BETWEEN 1 AND 5"]
        ),
        CollectionSchema(
            bucket="ecommerce",
            scope="engagement",
            collection="wishlists",
            description="Customer wishlists containing saved products",
            sample_fields=["id", "customer_id", "name", "products", "is_public", "created_at"],
            field_types={"id": "string", "products": "array", "is_public": "boolean"},
            relationships=["references customers.id", "products array references products.id"]
        ),
        CollectionSchema(
            bucket="analytics",
            scope="events",
            collection="page_views",
            description="Website page view events for analytics",
            sample_fields=["id", "session_id", "customer_id", "page_url", "referrer", "timestamp", "device_type"],
            field_types={"id": "string", "timestamp": "datetime", "device_type": "string"},
            indexes=["idx_pageviews_session", "idx_pageviews_timestamp"]
        ),
        CollectionSchema(
            bucket="analytics",
            scope="events",
            collection="search_queries",
            description="Search queries made by users",
            sample_fields=["id", "session_id", "customer_id", "query_text", "results_count", "timestamp", "filters_applied"],
            field_types={"id": "string", "query_text": "string", "results_count": "integer", "filters_applied": "object"},
            indexes=["idx_search_timestamp", "idx_search_query"]
        ),
        CollectionSchema(
            bucket="fulfillment",
            scope="shipping",
            collection="shipments",
            description="Shipment tracking information",
            sample_fields=["id", "order_id", "carrier", "tracking_number", "status", "events", "estimated_delivery"],
            field_types={"id": "string", "events": "array", "status": "string"},
            indexes=["idx_shipments_order", "idx_shipments_tracking"],
            relationships=["references orders.id via order_id"]
        ),
        CollectionSchema(
            bucket="fulfillment",
            scope="shipping",
            collection="warehouses",
            description="Warehouse locations and capacity",
            sample_fields=["id", "name", "location", "capacity", "current_stock", "zones"],
            field_types={"id": "string", "capacity": "integer", "current_stock": "integer", "zones": "array"},
            indexes=["idx_warehouses_location"]
        )
    ]


def main():
    """Example usage of the NL2SQL converter"""
    
    # Initialize converter
    converter = NL2SQLConverter()
    
    # Register sample schemas
    schemas = create_sample_schemas()
    print(f"Registering {len(schemas)} collection schemas...")
    converter.register_collections(schemas)
    print("Schemas indexed successfully.\n")
    
    # Example queries
    test_questions = [
        "Find all orders over $100 placed in the last 30 days",
        "What are the top 5 products by average rating?",
        "Show me customers who have items in their wishlist but haven't placed any orders",
        "Get the total revenue by product category for this month",
        "Find products that are low in stock (less than 10 items) and have high ratings (4+)"
    ]
    
    for question in test_questions:
        print(f"Question: {question}")
        print("-" * 60)
        
        result = converter.convert(question)
        
        print(f"Collections Used: {', '.join(result['collections_used'])}")
        print(f"Valid: {result['valid']}")
        if result['issues']:
            print(f"Issues: {', '.join(result['issues'])}")
        print(f"Query:\n{result['query']}")
        print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()
