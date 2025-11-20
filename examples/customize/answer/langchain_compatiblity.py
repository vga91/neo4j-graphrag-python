"""The LLM interface is compatible with LangChain chat API,
 so any LangChain implementation can be used. Same for embedders.
 For instance, in GraphRAG:

Requires OPENAI_API_KEY to be in the env var.
"""

import neo4j
from langchain_openai.chat_models import ChatOpenAI
from langchain_openai.embeddings import OpenAIEmbeddings
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.retrievers import VectorCypherRetriever
from langchain_mistralai import ChatMistralAI
from langchain_mistralai import MistralAIEmbeddings
from neo4j_graphrag.indexes import create_fulltext_index, create_vector_index
# from neo4j_graphrag.embeddings.mistral import MistralAIEmbeddings
import os

# Define database credentials
URI = "bolt://localhost:7687/"
AUTH = ("neo4j", "apoc12345")
DATABASE = "neo4j"
INDEX = "documentEmbeddings"


driver = neo4j.GraphDatabase.driver(
    URI,
    auth=AUTH,
)

create_vector_index(driver, name=INDEX, label="Chunk", embedding_property="embedding", dimensions=1024, similarity_fn="cosine")

embedder = MistralAIEmbeddings(model="mistral-embed")
# embedder = MistralAIEmbeddings(api_key=os.getenv("MISTRAL_API_KEY"))
print('embedder created', embedder)

retriever = VectorCypherRetriever(
    driver,
    index_name=INDEX,
    retrieval_query="WITH node, score RETURN node.title as title, node.plot as plot",
    embedder=embedder,  # type: ignore[arg-type, unused-ignore]
    neo4j_database=DATABASE,
)

llm = ChatMistralAI(model="mistral-small-latest", temperature=0)

rag = GraphRAG(
    retriever=retriever,
    llm=llm,  # type: ignore[arg-type, unused-ignore]
)

result = rag.search(
    "Tell me more about Avatar movies",
    return_context=False,
)
print(result.answer)

driver.close()
