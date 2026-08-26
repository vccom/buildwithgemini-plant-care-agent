import vertexai
from vertexai.preview import rag

PROJECT_ID = "qwiklabs-gcp-04-08e57257be4a"
LOCATION = "us-central1"
GCS_PATH = "gs://plant-care-media-04-08e57257be4a/rag/pg49513.txt"

PARSING_PROMPT = (
    "Extract useful botanical, herb, medicinal, and plant care information described in this text. "
    "Omit Project Gutenberg headers, footers, licensing boilerplate, and table of contents noise. "
    "Output clean, structured prose."
)

print(f"Initializing Vertex AI RAG Engine in project '{PROJECT_ID}', location '{LOCATION}'...")
vertexai.init(project=PROJECT_ID, location=LOCATION)

# Create the corpus
print("Creating RAG corpus 'plant-care-herbal-corpus'...")
corpus = rag.create_corpus(
    display_name="plant-care-herbal-corpus",
    embedding_model_config=rag.EmbeddingModelConfig(
        publisher_model="publishers/google/models/text-embedding-005"
    ),
)
print(f"✅ Created Corpus Resource Name: {corpus.name}")

# Import, parse, chunk, and embed
print(f"Importing and indexing document from '{GCS_PATH}' with LLM parser...")
import_resp = rag.import_files(
    corpus_name=corpus.name,
    paths=[GCS_PATH],
    transformation_config=rag.TransformationConfig(
        chunking_config=rag.ChunkingConfig(chunk_size=512, chunk_overlap=100)
    ),
    llm_parser=rag.LlmParserConfig(
        model_name="gemini-2.5-flash",
        custom_parsing_prompt=PARSING_PROMPT,
    ),
)
print(f"✅ Imported {import_resp.imported_rag_files_count} file(s) into RAG corpus.")
print(f"CORPUS_NAME = \"{corpus.name}\"")
