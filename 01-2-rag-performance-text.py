from llama_index.core import VectorStoreIndex, get_response_synthesizer, Settings, Document
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
import os
import time

start_total = time.time()
print("🚀 Starting RAG Pipeline...")

documents = [
     Document(text='name": "Leuchte 1", "typ": "Pendelleuchte", "leistung": "12W LED'),
     Document(text='name": "Leuchte 2", "typ": "Wandlampe", "leistung": "8W LED'),
     Document(text='name": "Leuchte 3", "typ": "Stehlampe", "leistung": "15W LED"}'),
     Document(text='name": "Leuchte 4", "typ": "Deckenleuchte", "leistung": "20W LED"}'),
     Document(text='name": "Leuchte 5", "typ": "Tischlampe", "leistung": "10W LED"}'),
     Document(text='name": "Leuchte 6", "typ": "Strahler", "leistung": "30W Halogen"}'),
     Document(text='name": "Powerglare", "typ": "Flutlicht", "leistung": "100W LED"}'),
     Document(text='name": "Leuchte 8", "typ": "Außenlampe", "leistung": "18W LED"}'),
     Document(text='name": "Leuchte 9", "typ": "Notbeleuchtung", "leistung": "5W LED"}'),
     Document(text='name": "Leuchte 10", "typ": "Schienenstrahler", "leistung": "25W LED"}'),
]

# Model Loading Time
start_models = time.time()
os.environ["HF_HOME"] = "./model_cache"
#Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-base-en-v1.5")
# Settings.embed_model = HuggingFaceEmbedding(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5",
    #model_name="BAAI/bge-micro-v2",
    device="cpu",
    embed_batch_size=8,
)
Settings.llm = Ollama(model="llama3.2:3b", request_timeout=60.0)
#Settings.llm = Ollama(model="qwen2.5:7b", request_timeout=60.0)
models_time = time.time() - start_models
print(f"⚡ Models loaded: {models_time:.2f}s")

# Index Building Time
start_index = time.time()
index = VectorStoreIndex.from_documents(documents)
index_time = time.time() - start_index
print(f"📚 Index built: {index_time:.2f}s")

# Pipeline Setup Time
start_setup = time.time()
retriever = VectorIndexRetriever(index=index, similarity_top_k=10)
response_synthesizer = get_response_synthesizer(response_mode="compact")
query_engine = RetrieverQueryEngine(
    retriever=retriever,
    response_synthesizer=response_synthesizer,
    node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.2)],
)
setup_time = time.time() - start_setup
print(f"🔧 Pipeline setup: {setup_time:.2f}s")

# Query ausführen
start_query = time.time()
response = query_engine.query("What is the name of our only Flutlicht type lamp")
query_time = time.time() - start_query
print(f"💬 Query execution: {query_time:.2f}s")

print("=== FINAL RESPONSE ===")
print(response)

# Total Time & Summary
total_time = time.time() - start_total
print(f"\n📊 PERFORMANCE SUMMARY")
print(f"{'='*40}")
print(f"Models Loading:    {models_time:>8.2f}s ({models_time/total_time*100:5.1f}%)")
print(f"Index Building:    {index_time:>8.2f}s ({index_time/total_time*100:5.1f}%)")
print(f"Pipeline Setup:    {setup_time:>8.2f}s ({setup_time/total_time*100:5.1f}%)")
print(f"Query Execution:   {query_time:>8.2f}s ({query_time/total_time*100:5.1f}%)")
print(f"{'='*40}")
print(f"TOTAL TIME:        {total_time:>8.2f}s")
