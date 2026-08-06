from dataclasses import asdict, dataclass

from google.cloud import aiplatform
from google.cloud.aiplatform.matching_engine.matching_engine_index_config import (
    DistanceMeasureType,
)

from app.config import Settings


DISTANCE_TYPES = {
    "cosine": DistanceMeasureType.COSINE_DISTANCE,
    "euclidean": DistanceMeasureType.SQUARED_L2_DISTANCE,
    "dot_product": DistanceMeasureType.DOT_PRODUCT_DISTANCE,
}


@dataclass(frozen=True)
class VectorResources:
    index_id: str
    index_resource_name: str
    endpoint_id: str
    endpoint_resource_name: str
    deployed_index_id: str
    location: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)

    def env_block(self) -> str:
        return "\n".join(
            (
                f"VECTOR_LOCATION={self.location}",
                f"VECTOR_INDEX_ID={self.index_id}",
                f"VECTOR_INDEX_ENDPOINT_ID={self.endpoint_id}",
                f"VECTOR_DEPLOYED_INDEX_ID={self.deployed_index_id}",
            )
        )


def _resource_id(resource_name: str) -> str:
    return resource_name.rstrip("/").rsplit("/", 1)[-1]


def _find_index(settings: Settings) -> aiplatform.MatchingEngineIndex | None:
    if settings.vector_index_id:
        return aiplatform.MatchingEngineIndex(
            settings.vector_index_id,
            project=settings.google_cloud_project,
            location=settings.vector_location,
        )
    matches = aiplatform.MatchingEngineIndex.list(
        filter=f'display_name="{settings.vector_index_display_name}"',
        project=settings.google_cloud_project,
        location=settings.vector_location,
    )
    return matches[0] if matches else None


def _find_endpoint(settings: Settings) -> aiplatform.MatchingEngineIndexEndpoint | None:
    if settings.vector_index_endpoint_id:
        return aiplatform.MatchingEngineIndexEndpoint(
            settings.vector_index_endpoint_id,
            project=settings.google_cloud_project,
            location=settings.vector_location,
        )
    matches = aiplatform.MatchingEngineIndexEndpoint.list(
        filter=f'display_name="{settings.vector_endpoint_display_name}"',
        project=settings.google_cloud_project,
        location=settings.vector_location,
    )
    return matches[0] if matches else None


def provision_vector_search(settings: Settings) -> VectorResources:
    """Create or reuse a streaming index, public endpoint, and deployment.

    Display-name lookup makes reruns safe even if provisioning was interrupted
    before the generated resource IDs were copied into .env.
    """
    settings.require_gcp()
    aiplatform.init(
        project=settings.google_cloud_project,
        location=settings.vector_location,
    )

    index = _find_index(settings)
    if index is None:
        print(
            f"Creating streaming Tree-AH index {settings.vector_index_display_name!r}. "
            "This operation can take a substantial amount of time..."
        )
        index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
            display_name=settings.vector_index_display_name,
            dimensions=settings.embedding_dimension,
            approximate_neighbors_count=max(settings.top_k * 10, 50),
            leaf_node_embedding_count=500,
            leaf_nodes_to_search_percent=10,
            distance_measure_type=DISTANCE_TYPES[settings.vector_distance],
            index_update_method="STREAM_UPDATE",
            shard_size="SHARD_SIZE_SMALL",
            description="Indian labour-law embeddings for the LegalHR RAG assistant",
            labels={"application": "legalhr", "managed-by": "legalhr-cli"},
            project=settings.google_cloud_project,
            location=settings.vector_location,
            sync=True,
        )
    else:
        print(f"Reusing index: {index.resource_name}")

    endpoint = _find_endpoint(settings)
    if endpoint is None:
        print(f"Creating public index endpoint {settings.vector_endpoint_display_name!r}...")
        endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
            display_name=settings.vector_endpoint_display_name,
            description="Public Vector Search endpoint for the LegalHR RAG assistant",
            public_endpoint_enabled=True,
            labels={"application": "legalhr", "managed-by": "legalhr-cli"},
            project=settings.google_cloud_project,
            location=settings.vector_location,
            sync=True,
        )
    else:
        print(f"Reusing endpoint: {endpoint.resource_name}")

    deployed_id = settings.vector_deployed_index_id or settings.vector_deployed_index_name
    deployed_ids = {item.id for item in endpoint.deployed_indexes}
    if deployed_id not in deployed_ids:
        print(
            f"Deploying index as {deployed_id!r}. This creates serving resources "
            "that continue to incur cost until undeployed..."
        )
        endpoint.deploy_index(
            index=index,
            deployed_index_id=deployed_id,
            display_name=f"{settings.vector_index_display_name}-deployment",
            machine_type=settings.vector_machine_type,
            min_replica_count=settings.vector_min_replicas,
            max_replica_count=settings.vector_max_replicas,
            sync=True,
        )
    else:
        print(f"Reusing deployed index: {deployed_id}")

    return VectorResources(
        index_id=_resource_id(index.resource_name),
        index_resource_name=index.resource_name,
        endpoint_id=_resource_id(endpoint.resource_name),
        endpoint_resource_name=endpoint.resource_name,
        deployed_index_id=deployed_id,
        location=settings.vector_location,
    )