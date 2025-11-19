"""
End-to-end example: GraphRAG + Haystack (neo4j-haystack)
- Ingest PDF with neo4j-graphrag-python
- Build KG + embeddings in Neo4j
- Use Haystack + Neo4jEmbeddingRetriever for RAG queries
"""

import asyncio
from pathlib import Path
from typing import List

import neo4j
from neo4j_graphrag.embeddings.mistral import MistralAIEmbeddings
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.llm import LLMInterface, MistralAILLM

# Haystack imports
from haystack import Document, Pipeline
from haystack.components.embedders import SentenceTransformersTextEmbedder, SentenceTransformersDocumentEmbedder
from neo4j_haystack import Neo4jDocumentStore, Neo4jEmbeddingRetriever
import os

# -----------------------------
# Neo4j config
# -----------------------------
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "apoc12345")
DATABASE = "neo4j"
INDEX_NAME = "document-embeddings"

# PDF document to ingest
root_dir = Path(__file__).parent
file_path = root_dir / "data" / "Harry Potter and the Chamber of Secrets Summary.pdf"

# Define node & relationship types for KG
NODE_TYPES = ["Person", "Organization", "Location"]
RELATIONSHIP_TYPES = ["SITUATED_AT", "INTERACTS", "LED_BY"]
PATTERNS = [
    ("Person", "SITUATED_AT", "Location"),
    ("Person", "INTERACTS", "Person"),
    ("Organization", "LED_BY", "Person"),
]

# -----------------------------
# STEP 1: Create KG with GraphRAG
# -----------------------------
async def create_kg(driver: neo4j.Driver, llm: LLMInterface):
    kg_builder = SimpleKGPipeline(
        llm=llm,
        driver=driver,
        embedder=MistralAIEmbeddings(api_key=os.getenv("MISTRAL_API_KEY")),
        schema={
            "node_types": NODE_TYPES,
            "relationship_types": RELATIONSHIP_TYPES,
            "patterns": PATTERNS,
        },
        neo4j_database=DATABASE,
    )
    result = await kg_builder.run_async(file_path=str(file_path))
    print("Knowledge Graph created in Neo4j!")
    return result

# -----------------------------
# STEP 2: Setup Haystack DocumentStore pointing to Neo4j
# -----------------------------
def setup_document_store():
    document_store = Neo4jDocumentStore(
        url=URI,
        username=AUTH[0],
        password=AUTH[1],
        database=DATABASE,
        embedding_dim=384,
        index=INDEX_NAME,
    )
    return document_store

# -----------------------------
# STEP 3: Embed chunks from GraphRAG and write to Neo4j
# -----------------------------
def ingest_chunks_into_haystack(document_store: Neo4jDocumentStore, chunks: List[str]):
    documents = [Document(content=text) for text in chunks]

    document_embedder = SentenceTransformersDocumentEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
    document_embedder.warm_up()
    documents_with_embeddings = document_embedder.run(documents)

    document_store.write_documents(documents_with_embeddings.get("documents"))
    print(f"Written {document_store.count_documents()} documents to Neo4j")

# -----------------------------
# STEP 4: Setup Haystack Pipeline
# -----------------------------
def build_pipeline(document_store: Neo4jDocumentStore):
    pipeline = Pipeline()
    text_embedder = SentenceTransformersTextEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
    retriever = Neo4jEmbeddingRetriever(document_store=document_store)

    pipeline.add_component("text_embedder", text_embedder)
    pipeline.add_component("retriever", retriever)
    pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
    return pipeline

# -----------------------------
# MAIN ASYNC FLOW
# -----------------------------
async def main():
    # 1️⃣ LLM for GraphRAG ingestion
    llm = MistralAILLM(
        api_key=os.getenv("MISTRAL_API_KEY"),
        model_name="mistral-small-latest",
        model_params={"max_tokens": 2000, "response_format": {"type": "json_object"}}
    )

    # 2️⃣ Connect to Neo4j
    with neo4j.GraphDatabase.driver(URI, auth=AUTH) as driver:
        # Create Knowledge Graph
        await create_kg(driver, llm)

    # 3️⃣ Setup Haystack DocumentStore
    document_store = setup_document_store()

    # 4️⃣ Ingest chunks from GraphRAG into Haystack
    # For simplicity, we simulate chunks here; in real case, extract from GraphRAG nodes
    simulated_chunks = [
        "Hermione Granger is a student at Hogwarts.",
        "The Quidditch match against Slytherin was won by Gryffindor.",
        "Lockhart encounters Harry and his friends in class."
    ]
    ingest_chunks_into_haystack(document_store, simulated_chunks)

    # 5️⃣ Build RAG pipeline
    pipeline = build_pipeline(document_store)

    # 6️⃣ Query RAG
    questions = [
        "Who is Hermione?",
        "Who wins the Quidditch match against Slytherin?",
        "Who encounters Lockhart?"
    ]

    for q in questions:
        result = pipeline.run(
            data={
                "text_embedder": {"text": q},
                "retriever": {"top_k": 5},
            }
        )
        documents: List[Document] = result["retriever"]["documents"]
        print("="*60)
        print(f"Question: {q}")
        if documents:
            print("Answer (from retrieved chunks):")
            for doc in documents:
                print(f"- {doc.content}")
        else:
            print("No documents retrieved")
        print("="*60)

# -----------------------------
# RUN ASYNC MAIN
# -----------------------------
if __name__ == "__main__":
    asyncio.run(main())
