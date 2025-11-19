# """
# GraphRAG + Haystack pipeline end-to-end
# - Neo4j come store condiviso
# - Crea Knowledge Graph dai documenti con neo4j-graphrag-python
# - Recupera chunk con Haystack EmbeddingRetriever
# - Genera risposte RAG con LLM
# """

# from graphrag.pipeline import SimpleKGPipeline
# from haystack_integrations.document_stores.neo4j import Neo4jDocumentStore
# from haystack.nodes import EmbeddingRetriever, OpenAIAnswerGenerator, Neo4jDynamicDocumentRetriever
# from haystack.pipelines import Pipeline

# # -----------------------------
# # STEP 1: Crea il Knowledge Graph con GraphRAG
# # -----------------------------
# def create_kg_with_graphrag():
#     pipeline = SimpleKGPipeline(
#         neo4j_url="bolt://localhost:7687",
#         neo4j_username="neo4j",
#         neo4j_password="apoc12345"
#     )

#     pipeline.run(
#         input_file="docs/my_file.pdf",         # Documento sorgente
#         entity_types=["Person", "Company"],    # Entità da estrarre
#         relationship_types=["WORKS_FOR"]       # Relazioni da creare
#     )
#     print("Knowledge Graph creato in Neo4j!")

# # -----------------------------
# # STEP 2: Configura Haystack con Neo4j
# # -----------------------------
# def setup_haystack_docstore():
#     doc_store = Neo4jDocumentStore(
#         url="bolt://localhost:7687",
#         username="neo4j",
#         password="password",
#         embedding_dim=1536,          # Dimensione embedding LLM
#         index_name="chunk_embed_index", # Indice creato da GraphRAG
#         label="Chunk",               # Label dei nodi creati da GraphRAG
#         embedding_field="embedding",
#         text_field="text"
#     )
#     return doc_store

# # -----------------------------
# # STEP 3: Crea retriever Haystack
# # -----------------------------
# def create_retriever(doc_store):
#     retriever = EmbeddingRetriever(
#         document_store=doc_store,
#         embedding_model="sentence-transformers/all-MiniLM-L6-v2",
#         top_k=5
#     )
#     return retriever

# # -----------------------------
# # STEP 4: Crea generator RAG
# # -----------------------------
# def create_generator():
#     generator = OpenAIAnswerGenerator(
#         model_name="gpt-4o",
#         max_length=500
#     )
#     return generator

# # -----------------------------
# # STEP 5: Crea pipeline Haystack
# # -----------------------------
# def build_pipeline(retriever, generator):
#     pipeline = Pipeline()
#     pipeline.add_node(component=retriever, name="Retriever", inputs=["Query"])
#     pipeline.add_node(component=generator, name="Generator", inputs=["Retriever"])
#     return pipeline

# # -----------------------------
# # STEP 6: Optional: Cypher-based retriever
# # -----------------------------
# def create_cypher_retriever(doc_store):
#     cypher_retriever = Neo4jDynamicDocumentRetriever(
#         document_store=doc_store,
#         query="""
#             MATCH (p:Person)-[:WORKS_FOR]->(c:Company)
#             WHERE p.name CONTAINS $query
#             RETURN c AS document
#         """
#     )
#     return cypher_retriever

# # -----------------------------
# # MAIN
# # -----------------------------
# if __name__ == "__main__":
#     # 1️⃣ Crea il Knowledge Graph
#     create_kg_with_graphrag()

#     # 2️⃣ Setup Haystack
#     doc_store = setup_haystack_docstore()
#     retriever = create_retriever(doc_store)
#     generator = create_generator()
#     pipeline = build_pipeline(retriever, generator)

#     # 3️⃣ Esegui una query RAG
#     query = "Quali aziende lavorano con Mario Rossi?"
#     result = pipeline.run(query=query)
#     print("=== RISPOSTA RAG ===")
#     print(result['answers'][0].answer)
