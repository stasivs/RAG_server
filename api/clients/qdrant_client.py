from typing import Any, Dict, Iterable, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as rest


class VectorStore:
    """Thin Qdrant wrapper: create collection, upsert points and run search."""
    def __init__(self, url: str, api_key: Optional[str] = None, prefer_grpc: bool = False) -> None:
        self.client = QdrantClient(url=url, api_key=api_key, prefer_grpc=prefer_grpc, check_compatibility=False)

    def ensure_collection(
        self,
        name: str,
        dim: int,
        m: int = 10,
        ef_construct: int = 100,
        distance: rest.Distance = rest.Distance.COSINE,
    ) -> None:
        """Ensure collection exists in Qdrant (HNSW, on_disk=True)."""
        collections = self.client.get_collections().collections
        if any(c.name == name for c in collections):
            return
        self.client.create_collection(
            collection_name=name,
            vectors_config=rest.VectorParams(size=dim, distance=distance, on_disk=True),
            hnsw_config=rest.HnswConfigDiff(m=m, ef_construct=ef_construct),
        )

    def upsert(
        self,
        name: str,
        vectors: Iterable[List[float]],
        payloads: Iterable[Dict[str, Any]],
        ids: Optional[Iterable[str]] = None,
    ) -> None:
        """Upsert batch of vectors with payloads into a collection."""
        vector_list = list(vectors)
        payload_list = list(payloads)
        ids_list = list(ids) if ids is not None else [None] * len(vector_list)
        if not vector_list:
            return
        points = []
        for idx, (vector, payload) in enumerate(zip(vector_list, payload_list)):
            point_id = ids_list[idx] if idx < len(ids_list) else None
            points.append(rest.PointStruct(id=point_id, vector=vector, payload=payload))
        self.client.upsert(collection_name=name, points=points)

    def drop_collection(self, name: str, ignore_missing: bool = True) -> None:
        """Delete collection from Qdrant (optionally ignoring missing)."""
        collections = self.client.get_collections().collections
        exists = any(c.name == name for c in collections)
        if not exists:
            if ignore_missing:
                return
            raise ValueError(f"Collection '{name}' does not exist")
        self.client.delete_collection(name)

    def list_collections(self) -> List[str]:
        """Return list of collection names."""
        collections = self.client.get_collections().collections
        return [c.name for c in collections]

    def list_collections_with_counts(self, exact: bool = True) -> List[Dict[str, Any]]:
        """Return list of collections with points count."""
        out: List[Dict[str, Any]] = []
        for name in self.list_collections():
            cnt = self.client.count(collection_name=name, exact=exact).count
            out.append({"name": name, "points_count": int(cnt)})
        return out

    def search(
        self,
        name: str,
        vector: List[float],
        top_k: int = 5,
        filters: Optional[rest.Filter] = None,
    ) -> List[Dict[str, Any]]:
        """Search nearest neighbours in a collection and return id/score/payload."""
        if isinstance(filters, dict):
            filters = rest.Filter(**filters)
        result = self.client.query_points(
            collection_name=name,
            query=vector,
            limit=top_k,
            query_filter=filters,
            with_payload=True,
        )
        return [
            {"id": str(point.id), "score": point.score, "payload": point.payload}
            for point in result.points
        ]
