#!/usr/bin/env python3
"""
NL to SQL++ for Couchbase travel-sample bucket
Connects to live cluster, infers schema, and converts natural language to SQL++
"""

import os
import sys
import argparse
from datetime import timedelta
from typing import Optional

from couchbase.cluster import Cluster
from couchbase.options import ClusterOptions
from couchbase.auth import PasswordAuthenticator
from couchbase.exceptions import CouchbaseException

from nl2sql import NL2SQLConverter, CollectionSchema


# Default connection settings
DEFAULT_HOST = "172.23.120.38"
DEFAULT_PORT = 8091
DEFAULT_USERNAME = "Administrator"
DEFAULT_PASSWORD = "password"
DEFAULT_BUCKET = "travel-sample"
DEFAULT_SCOPE = "inventory"


class TravelSampleSchemaExtractor:
    """Extracts schemas from travel-sample bucket"""
    
    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        username: str = DEFAULT_USERNAME,
        password: str = DEFAULT_PASSWORD
    ):
        self.connection_string = f"couchbase://{host}"
        self.username = username
        self.password = password
        self.cluster: Optional[Cluster] = None
    
    def connect(self):
        """Connect to Couchbase cluster"""
        auth = PasswordAuthenticator(self.username, self.password)
        self.cluster = Cluster(self.connection_string, ClusterOptions(auth))
        self.cluster.wait_until_ready(timedelta(seconds=10))
        print(f"Connected to Couchbase at {self.connection_string}")
    
    def disconnect(self):
        """Disconnect from cluster"""
        if self.cluster:
            self.cluster.close()
    
    def _infer_field_type(self, value) -> str:
        """Infer field type from sample value"""
        if value is None:
            return "null"
        elif isinstance(value, bool):
            return "boolean"
        elif isinstance(value, int):
            return "integer"
        elif isinstance(value, float):
            return "number"
        elif isinstance(value, str):
            return "string"
        elif isinstance(value, list):
            return "array"
        elif isinstance(value, dict):
            return "object"
        else:
            return "unknown"
    
    def _extract_fields_from_document(self, doc: dict, prefix: str = "") -> dict[str, str]:
        """Recursively extract field names and types from a document"""
        fields = {}
        for key, value in doc.items():
            field_name = f"{prefix}{key}" if prefix else key
            field_type = self._infer_field_type(value)
            fields[field_name] = field_type
            
            # Recurse into nested objects (limited depth)
            if isinstance(value, dict) and len(prefix.split(".")) < 2:
                nested = self._extract_fields_from_document(value, f"{field_name}.")
                fields.update(nested)
        
        return fields
    
    def get_collections(self, bucket_name: str, scope_name: str) -> list[str]:
        """Get list of collections in a scope"""
        if not self.cluster:
            raise RuntimeError("Not connected. Call connect() first.")
        
        bucket = self.cluster.bucket(bucket_name)
        coll_mgr = bucket.collections()
        scopes = coll_mgr.get_all_scopes()
        
        for scope in scopes:
            if scope.name == scope_name:
                return [c.name for c in scope.collections]
        return []
    
    def get_indexes(self, bucket_name: str) -> dict[str, list[str]]:
        """Get indexes for collections in a bucket"""
        if not self.cluster:
            raise RuntimeError("Not connected. Call connect() first.")
        
        query = f"""
            SELECT name, keyspace_id, scope_id, bucket_id
            FROM system:indexes
            WHERE bucket_id = '{bucket_name}'
        """
        
        indexes: dict[str, list[str]] = {}
        try:
            result = self.cluster.query(query)
            for row in result:
                keyspace = row.get("keyspace_id", "")
                idx_name = row.get("name", "")
                if keyspace not in indexes:
                    indexes[keyspace] = []
                indexes[keyspace].append(idx_name)
        except CouchbaseException as e:
            print(f"Warning: Could not fetch indexes: {e}")
        
        return indexes
    
    def sample_documents(
        self,
        bucket_name: str,
        scope_name: str,
        collection_name: str,
        limit: int = 20
    ) -> list[dict]:
        """Sample documents from a collection - samples from different offsets for variety"""
        if not self.cluster:
            raise RuntimeError("Not connected. Call connect() first.")
        
        documents = []
        try:
            # First get count to determine sampling strategy
            count_query = f"SELECT COUNT(*) as cnt FROM `{bucket_name}`.`{scope_name}`.`{collection_name}`"
            count_result = self.cluster.query(count_query)
            total_count = 0
            for row in count_result:
                total_count = row.get('cnt', 0)
            
            # Sample from beginning, middle, and end for variety
            if total_count <= limit:
                query = f"""
                    SELECT t.*
                    FROM `{bucket_name}`.`{scope_name}`.`{collection_name}` t
                    LIMIT {limit}
                """
                result = self.cluster.query(query)
                for row in result:
                    documents.append(row)
            else:
                # Sample from different parts of the collection
                offsets = [0, total_count // 3, 2 * total_count // 3]
                per_sample = limit // 3
                for offset in offsets:
                    query = f"""
                        SELECT t.*
                        FROM `{bucket_name}`.`{scope_name}`.`{collection_name}` t
                        LIMIT {per_sample} OFFSET {offset}
                    """
                    result = self.cluster.query(query)
                    for row in result:
                        documents.append(row)
                        
        except CouchbaseException as e:
            print(f"Warning: Could not sample from {collection_name}: {e}")
        
        return documents
    
    def infer_description(self, collection_name: str, fields: list[str]) -> str:
        """Generate a description based on collection name and fields"""
        descriptions = {
            "airline": "Airlines with codes, callsigns, and country information",
            "airport": "Airports with location, timezone, and geographic coordinates",
            "hotel": "Hotels with amenities, reviews, address, and pricing information",
            "landmark": "Tourist landmarks and attractions with descriptions and locations",
            "route": "Flight routes between airports with schedule and equipment info",
            "brewery": "Breweries with address, city, geo location, name, description, and contact information",
            "beer": "Beers with name, style, category, ABV, IBU, brewery reference, and description",
        }
        return descriptions.get(collection_name, f"Collection containing {', '.join(fields[:5])} data")
    
    def infer_relationships(self, collection_name: str) -> list[str]:
        """Infer relationships based on collection name"""
        relationships = {
            "airline": ["referenced by route.airlineid"],
            "airport": ["referenced by route.sourceairport", "referenced by route.destinationairport"],
            "hotel": [],
            "landmark": [],
            "route": ["references airline via airlineid", "references airport via sourceairport/destinationairport"],
            "brewery": ["referenced by beer.brewery_id"],
            "beer": ["references brewery via brewery_id"],
        }
        return relationships.get(collection_name, [])
    
    def extract_schema(
        self,
        bucket_name: str,
        scope_name: str,
        collection_name: str,
        sample_size: int = 10
    ) -> CollectionSchema:
        """Extract schema for a single collection"""
        
        # Sample documents
        docs = self.sample_documents(bucket_name, scope_name, collection_name, sample_size)
        
        # Aggregate field information across samples
        all_fields: dict[str, set[str]] = {}
        for doc in docs:
            doc_fields = self._extract_fields_from_document(doc)
            for field, ftype in doc_fields.items():
                if field not in all_fields:
                    all_fields[field] = set()
                all_fields[field].add(ftype)
        
        # Determine most common type per field
        field_types = {}
        for field, types in all_fields.items():
            if len(types) == 1:
                field_types[field] = types.pop()
            else:
                field_types[field] = f"variant({','.join(sorted(types))})"
        
        # Get indexes
        indexes = self.get_indexes(bucket_name).get(collection_name, [])
        
        # Infer description and relationships
        description = self.infer_description(collection_name, list(all_fields.keys()))
        relationships = self.infer_relationships(collection_name)
        
        return CollectionSchema(
            bucket=bucket_name,
            scope=scope_name,
            collection=collection_name,
            description=description,
            sample_fields=list(all_fields.keys()),
            field_types=field_types,
            indexes=indexes,
            relationships=relationships
        )
    
    def extract_all_schemas(
        self,
        bucket_name: str = DEFAULT_BUCKET,
        scope_name: str = DEFAULT_SCOPE,
        sample_size: int = 10
    ) -> list[CollectionSchema]:
        """Extract schemas for all collections in the specified scope"""
        schemas = []
        
        collections = self.get_collections(bucket_name, scope_name)
        print(f"Found {len(collections)} collections in {bucket_name}.{scope_name}")
        
        for collection_name in collections:
            try:
                schema = self.extract_schema(bucket_name, scope_name, collection_name, sample_size)
                schemas.append(schema)
                print(f"  Extracted: {collection_name} ({len(schema.sample_fields)} fields)")
            except Exception as e:
                print(f"  Error extracting {collection_name}: {e}")
        
        return schemas


def main():
    parser = argparse.ArgumentParser(
        description="Convert natural language to SQL++ for Couchbase travel-sample",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s "Find all airlines from United States"
  %(prog)s "Show hotels with free wifi and pool"
  %(prog)s "List routes from SFO to LAX"
  %(prog)s --list-collections
        """
    )
    
    parser.add_argument(
        "query",
        nargs="?",
        help="Natural language query to convert to SQL++"
    )
    
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Couchbase host (default: {DEFAULT_HOST})"
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Couchbase port (default: {DEFAULT_PORT})"
    )
    
    parser.add_argument(
        "--username",
        default=DEFAULT_USERNAME,
        help=f"Couchbase username (default: {DEFAULT_USERNAME})"
    )
    
    parser.add_argument(
        "--password",
        default=DEFAULT_PASSWORD,
        help=f"Couchbase password (default: {DEFAULT_PASSWORD})"
    )
    
    parser.add_argument(
        "--bucket",
        default=DEFAULT_BUCKET,
        help=f"Bucket name (default: {DEFAULT_BUCKET})"
    )
    
    parser.add_argument(
        "--scope",
        default=DEFAULT_SCOPE,
        help=f"Scope name (default: {DEFAULT_SCOPE})"
    )
    
    parser.add_argument(
        "--list-collections",
        action="store_true",
        help="List available collections and their schemas"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed output including collections used"
    )
    
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute the generated query and show results"
    )
    
    args = parser.parse_args()
    
    if not args.query and not args.list_collections:
        parser.print_help()
        sys.exit(1)
    
    # Connect to Couchbase and extract schemas
    extractor = TravelSampleSchemaExtractor(
        host=args.host,
        port=args.port,
        username=args.username,
        password=args.password
    )
    
    try:
        extractor.connect()
        schemas = extractor.extract_all_schemas(args.bucket, args.scope)
        
        if not schemas:
            print(f"No collections found in {args.bucket}.{args.scope}", file=sys.stderr)
            sys.exit(1)
        
        # List collections mode
        if args.list_collections:
            print(f"\nCollections in {args.bucket}.{args.scope}:\n")
            for schema in schemas:
                print(f"  {schema.collection}:")
                print(f"    Description: {schema.description}")
                print(f"    Fields: {', '.join(schema.sample_fields[:10])}" + 
                      (f" (+{len(schema.sample_fields)-10} more)" if len(schema.sample_fields) > 10 else ""))
                if schema.indexes:
                    print(f"    Indexes: {', '.join(schema.indexes)}")
                print()
            return
        
        # Check for OpenAI API key (required for query conversion)
        if not os.getenv("OPENAI_API_KEY"):
            print("Error: OPENAI_API_KEY environment variable not set", file=sys.stderr)
            print("Set it with: export OPENAI_API_KEY='your-key'", file=sys.stderr)
            sys.exit(1)
        
        # Initialize converter and register schemas
        converter = NL2SQLConverter()
        converter.register_collections(schemas)
        
        # Convert the query using adaptive collection selection
        result = converter.convert_adaptive(args.query)
        
        if args.verbose:
            print(f"\n{'='*60}")
            print(f"Question: {args.query}")
            print(f"Selection: {result.get('selection_reason', 'N/A')}")
            
            # Show all collection scores for transparency
            all_scores = result.get('all_scores', [])
            if all_scores:
                print(f"All collection scores:")
                for coll, score in all_scores:
                    print(f"  - {coll}: {score:.4f}")
            
            collections = result.get('selected_collections', [])
            scores = result.get('similarity_scores', [])
            print(f"CAR selected ({len(collections)}):")
            for coll, score in zip(collections, scores):
                print(f"  * {coll} (score: {score:.4f})")
            print(f"Valid: {result['valid']}")
            if result['issues']:
                print(f"Issues: {', '.join(result['issues'])}")
            print(f"{'='*60}\n")
        
        # Print selected collection names first
        collections = result.get('selected_collections', [])
        print(f"Collections: {', '.join(collections)}")
        
        # Output the SQL++ query
        print(result['query'])
        
        # Execute query if requested
        if args.execute:
            print(f"\n{'='*60}")
            print("Query Results:")
            print(f"{'='*60}\n")
            try:
                query_result = extractor.cluster.query(result['query'])
                count = 0
                for row in query_result:
                    print(row)
                    count += 1
                    if count >= 10:
                        print(f"... (showing first 10 results)")
                        break
                if count == 0:
                    print("(No results)")
            except CouchbaseException as e:
                print(f"Query execution error: {e}", file=sys.stderr)
        
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    finally:
        extractor.disconnect()


if __name__ == "__main__":
    main()
