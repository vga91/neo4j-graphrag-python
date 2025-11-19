"""End to end example of building a RAG pipeline backed by a Neo4j database,
simulating a chat with message history which is also stored in Neo4j.

Requires OPENAI_API_KEY to be in the env var.
"""

import neo4j
from neo4j_graphrag.embeddings.mistral import MistralAIEmbeddings
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.llm import MistralAILLM
from neo4j_graphrag.message_history import Neo4jMessageHistory
from neo4j_graphrag.retrievers import VectorCypherRetriever
from neo4j_graphrag.indexes import create_fulltext_index, create_vector_index
import os
# Define database credentials
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "apoc12345")
DATABASE = "neo4j"
INDEX = "documentEmbeddings"


driver = neo4j.GraphDatabase.driver(
    URI,
    auth=AUTH,
)

embedder = MistralAIEmbeddings(api_key=os.getenv("MISTRAL_API_KEY"))
print('embedder created', embedder)

create_vector_index(driver, name=INDEX, label="Chunk", embedding_property="embedding", dimensions=1024, similarity_fn="cosine")

retriever = VectorCypherRetriever(
    driver,
    # _embedding_dimension=384,
    index_name=INDEX,
    retrieval_query="RETURN node.text as content",
    # retrieval_query="""
    #     WITH node as movie, score
    #     CALL(movie) {
    #         MATCH (movie)<-[:ACTED_IN]-(p:Person)
    #         RETURN collect(p.name) as actors
    #     }
    #     CALL(movie) {
    #         MATCH (movie)<-[:DIRECTED]-(p:Person)
    #         RETURN collect(p.name) as directors
    #     }
    #     RETURN movie.title as title, movie.plot as plot, movie.year as year, actors, directors
    # """,
    embedder=embedder,
    neo4j_database=DATABASE,
)

llm = MistralAILLM(model_name="mistral-small-latest", model_params={"temperature": 0}, api_key=os.getenv("MISTRAL_API_KEY"))

rag = GraphRAG(
    retriever=retriever,
    llm=llm,
)

history = Neo4jMessageHistory(session_id="123", driver=driver, window=10)

# questions = [
#     "Who is Hermione?",
#     "Who wins the Quidditch match against Slytherin?",
#     "Who encounters Lockhart?",
# ]

questions = [
    "Who is Hermione?",
    "Who wins the Quidditch match against Slytherin?",
    "Who encounters Lockhart?",
]


for question in questions:
    result = rag.search(
        question,
        return_context=False,
        message_history=history,
    )

    answer = result.answer
    print("#" * 50, question)
    print(answer)
    print("#" * 50)

    history.add_message(
        {
            "role": "user",
            "content": question,
        }
    )
    history.add_message(
        {
            "role": "assistant",
            "content": answer,
        }
    )

driver.close()
