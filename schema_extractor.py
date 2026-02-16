"""
Schema Extractor for Couchbase Collections
Extracts schema information from live Couchbase cluster
"""

import os
from typing import Optional
from couchbase.cluster import Cluster
from couchbase.options import ClusterOptions
from couchbase.auth import PasswordAuthenticator
from couchbase.exceptions import CouchbaseException

from nl2sql import CollectionSchema


class CouchbaseSchemaExtractor:
    """Extracts collection schemas from a Couchbase cluster"""
    
    def __init__(
        self,
        connection_string: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None
    ):
        self.connection_string = connection_string or os.getenv("COUCHBASE_CONNECTION_STRING", "couchbase://localhost")
        self.username = username or os.getenv("COUCHBASE_USERNAME", "Administrator")
        self.password = password or os.getenv("COUCHBASE_PASSWORD", "password")
        self.cluster: Optional[Cluster] = None
    
    def connect(self):
        """Connect to Couchbase cluster"""
        auth = PasswordAuthenticator(self.username, self.password)
        self.cluster = Cluster(self.connection_string, ClusterOptions(auth))
        self.cluster.wait_until_ready(timeout_seconds=10)
    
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
            if isinstance(value, dict) and len(prefix.split(".")) < 3:
                nested = self._extract_fields_from_document(value, f"{field_name}.")
                fields.update(nested)
        
        return fields
    
    def get_buckets(self) -> list[str]:
        """Get list of all buckets"""
        if not self.cluster:
            raise RuntimeError("Not connected. Call connect() first.")
        
        bucket_mgr = self.cluster.buckets()
        buckets = bucket_mgr.get_all_buckets()
        return [b.name for b in buckets]
    
    def get_scopes(self, bucket_name: str) -> list[str]:
        """Get list of scopes in a bucket"""
        if not self.cluster:
            raise RuntimeError("Not connected. Call connect() first.")
        
        bucket = self.cluster.bucket(bucket_name)
        coll_mgr = bucket.collections()
        scopes = coll_mgr.get_all_scopes()
        return [s.name for s in scopes]
    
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
        except CouchbaseException:
            pass
        
        return indexes
    
    def sample_documents(self, bucket_name: str, scope_name: str, collection_name: str, limit: int = 10) -> list[dict]:
        """Sample documents from a collection"""
        if not self.cluster:
            raise RuntimeError("Not connected. Call connect() first.")
        
        query = f"""
            SELECT *
            FROM `{bucket_name}`.`{scope_name}`.`{collection_name}`
            LIMIT {limit}
        """
        
        documents = []
        try:
            result = self.cluster.query(query)
            for row in result:
                # Row typically has collection name as key
                if collection_name in row:
                    documents.append(row[collection_name])
                else:
                    documents.append(row)
        except CouchbaseException as e:
            print(f"Warning: Could not sample from {bucket_name}.{scope_name}.{collection_name}: {e}")
        
        return documents
    
    def extract_schema(
        self,
        bucket_name: str,
        scope_name: str,
        collection_name: str,
        sample_size: int = 10,
        description: str = ""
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
                # Multiple types seen - mark as variant
                field_types[field] = f"variant({','.join(sorted(types))})"
        
        # Get indexes
        indexes = self.get_indexes(bucket_name).get(collection_name, [])
        
        return CollectionSchema(
            bucket=bucket_name,
            scope=scope_name,
            collection=collection_name,
            description=description,
            sample_fields=list(all_fields.keys()),
            field_types=field_types,
            indexes=indexes
        )
    
    def extract_all_schemas(
        self,
        sample_size: int = 10,
        descriptions: Optional[dict[str, str]] = None
    ) -> list[CollectionSchema]:
        """Extract schemas for all collections in the cluster"""
        descriptions = descriptions or {}
        schemas = []
        
        for bucket_name in self.get_buckets():
            for scope_name in self.get_scopes(bucket_name):
                for collection_name in self.get_collections(bucket_name, scope_name):
                    full_path = f"`{bucket_name}`.`{scope_name}`.`{collection_name}`"
                    description = descriptions.get(full_path, "")
                    
                    try:
                        schema = self.extract_schema(
                            bucket_name,
                            scope_name,
                            collection_name,
                            sample_size,
                            description
                        )
                        schemas.append(schema)
                        print(f"Extracted schema: {full_path}")
                    except Exception as e:
                        print(f"Error extracting {full_path}: {e}")
        
        return schemas


def main():
    """Example usage"""
    extractor = CouchbaseSchemaExtractor()
    
    try:
        print("Connecting to Couchbase...")
        extractor.connect()
        
        print("\nExtracting schemas...")
        schemas = extractor.extract_all_schemas()
        
        print(f"\nExtracted {len(schemas)} collection schemas:")
        for schema in schemas:
            print(f"  - {schema.full_path}: {len(schema.sample_fields)} fields, {len(schema.indexes)} indexes")
        
    except Exception as e:
        print(f"Error: {e}")
    finally:
        extractor.disconnect()


if __name__ == "__main__":
    main()
