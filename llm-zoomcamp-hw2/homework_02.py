from embedder import Embedder


# This is the exact query from Homework 2 Q1.
# We will turn this text into an embedding vector.
query = "How does approximate nearest neighbor search work?"

# Create the embedder object.
# The Embedder class loads the ONNX model and tokenizer files from the local models folder.
embedder = Embedder()

# Convert the query text into a vector.
# The result is a list/array of 384 floating-point numbers.
v = embedder.encode(query)

# Print basic information so we can verify the embedding worked.
print("Q1 vector length:", len(v))

# Print the first value in the vector.
# Homework Q1 asks us to choose the closest multiple-choice answer for this value.
print("Q1 first vector value:", v[0])



from gitsource import GithubRepositoryDataReader


# Q2: Load the lesson documents from the course repository.
#
# This is the same dataset as Homework 1:
# - the repo is pinned to a fixed commit
# - only Markdown files are allowed
# - only files inside /lessons/ folders are kept
reader = GithubRepositoryDataReader(
    repo_owner="DataTalksClub",
    repo_name="llm-zoomcamp",
    commit_id="8c1834d",
    allowed_extensions={"md"},
    filename_filter=lambda path: "/lessons/" in path,
)

# reader.read() gives us file-like objects.
# file.parse() converts each file into a dictionary with:
# - "filename"
# - "content"
documents = [file.parse() for file in reader.read()]

# Print the number of documents as a sanity check.
# The homework says this should be 72.
print("\nQ2 number of documents:", len(documents))

# This is the exact file Q2 asks us to compare against the query.
target_filename = "02-vector-search/lessons/07-sqlitesearch-vector.md"

# Find the one document whose filename matches target_filename.
# next(...) returns the first matching document from the generator expression.
target_document = next(
    doc for doc in documents
    if doc["filename"] == target_filename
)

# Embed the full content of the target lesson page.
# This produces another 384-dimensional vector.
target_vector = embedder.encode(target_document["content"])

# The homework says the vectors are normalized.
# For normalized vectors, dot product equals cosine similarity.
similarity = v.dot(target_vector)

print("Q2 target filename:", target_document["filename"])
print("Q2 cosine similarity:", similarity)



from gitsource import chunk_documents
import numpy as np
from tqdm import tqdm


# Q3: Split long lesson pages into smaller overlapping chunks.
#
# Each chunk contains up to 2000 characters.
# The next chunk starts 1000 characters after the previous one.
# This creates 1000 characters of overlap between neighbouring chunks.
chunks = chunk_documents(documents, size=2000, step=1000)

# Print the number of chunks as a sanity check.
# In Homework 1, this was 295.
print("\nQ3 number of chunks:", len(chunks))

# Extract only the text content from each chunk.
# The embedder only needs the text, not the filename or start offset.
chunk_texts = [
    chunk["content"]
    for chunk in chunks
]

# Embed all chunk texts in one batch.
# encode_batch returns one vector per chunk.
#
# tqdm(...) wraps the operation with a progress bar if the embedder yields progress.
# If encode_batch already handles batching internally, this still keeps the code simple.
chunk_vectors = embedder.encode_batch(chunk_texts)

# Convert the list of vectors into a NumPy matrix.
# Shape should be:
# - rows: number of chunks
# - columns: embedding dimensions, usually 384
X = np.array(chunk_vectors)

# Print the shape to verify that every chunk got a 384-dimensional vector.
print("Q3 embedding matrix shape:", X.shape)

# Compute vector similarity between every chunk and the query vector.
#
# X has shape: (number_of_chunks, 384)
# v has shape: (384,)
#
# X.dot(v) gives one similarity score per chunk.
scores = X.dot(v)

# Find the index of the chunk with the highest similarity score.
# argmax returns the position of the largest value.
best_chunk_index = scores.argmax()

# Use that index to retrieve the original chunk dictionary.
best_chunk = chunks[best_chunk_index]

print("Q3 best score:", scores[best_chunk_index])
print("Q3 best chunk filename:", best_chunk["filename"])
print("Q3 best chunk start:", best_chunk["start"])


# Import VectorSearch directly from minsearch's vector module.
# VectorSearch is the class that stores embedding vectors and searches by vector similarity.
from minsearch.vector import VectorSearch


# Q4: Vector search with minsearch.
#
# In Q3, we searched manually with:
# scores = X.dot(v)
#
# Here, we let minsearch manage the vector index for us.
# This is closer to how real retrieval systems are usually written.
vector_index = VectorSearch()

# Store all chunk vectors in the vector index.
#
# X contains the embeddings:
# - one row per chunk
# - 384 numbers per row
#
# chunks contains the original metadata/content:
# - filename
# - start offset
# - content
#
# The order matters: X[0] belongs to chunks[0], X[1] belongs to chunks[1], etc.
vector_index.fit(X, chunks)

# This is the exact query from Homework 2 Q4.
q4_query = "What metric do we use to evaluate a search engine?"

# Convert the query text into an embedding vector.
# Vector search cannot compare raw text directly; it compares vectors.
q4_query_vector = embedder.encode(q4_query)

# Search the vector index.
#
# num_results=5 means: return the top 5 most similar chunks.
q4_results = vector_index.search(
    q4_query_vector,
    num_results=5,
)

# Print the highest-ranked result.
# The homework asks for the filename of the first result.
print("\nQ4 first result filename:", q4_results[0]["filename"])
print("Q4 first result start:", q4_results[0]["start"])

# Print the top 5 results for debugging/inspection.
# This helps us see whether the retrieved files make sense.
print("Q4 top 5 results:")
for rank, result in enumerate(q4_results, start=1):
    print(rank, result["filename"], "start:", result["start"])


# Import Index from minsearch for keyword-based text search.
# This is different from VectorSearch:
# - VectorSearch compares embedding vectors.
# - Index searches for matching words in text fields.
from minsearch import Index


# Q5: Compare vector search with text search.
#
# The homework asks us to use the same chunks and run two searches:
# 1. vector search: compares semantic meaning using embeddings
# 2. text search: compares exact/near-exact word overlap using minsearch Index
q5_query = "How do I store vectors in PostgreSQL?"

# Convert the Q5 query into an embedding vector.
# This is required for vector search because VectorSearch compares vectors, not strings.
q5_query_vector = embedder.encode(q5_query)

# Reuse the vector index from Q4.
# It already contains the chunk vectors and their matching chunk dictionaries.
q5_vector_results = vector_index.search(
    q5_query_vector,
    num_results=5,
)

# Create a keyword/text search index over the same chunks.
# `content` is the searchable field because that contains the lesson text.
# `filename` is metadata that we want to preserve in the result.
text_index = Index(
    text_fields=["content"],
    keyword_fields=["filename"],
)

# Load the chunks into the text index.
# After this, minsearch can rank chunks by keyword overlap with the query.
text_index.fit(chunks)

# Run keyword search with the same Q5 query.
# This returns the top 5 chunks according to text/keyword matching.
q5_text_results = text_index.search(
    q5_query,
    num_results=5,
)

# Print vector-search results so we can inspect which files semantic search found.
print("\nQ5 vector search top 5 results:")
for rank, result in enumerate(q5_vector_results, start=1):
    print(rank, result["filename"], "start:", result["start"])

# Print text-search results so we can compare them with vector search.
print("\nQ5 text search top 5 results:")
for rank, result in enumerate(q5_text_results, start=1):
    print(rank, result["filename"], "start:", result["start"])

# Convert each top-5 result list into a set of filenames.
# A set removes duplicates, which is useful because several chunks can come
# from the same lesson file.
q5_vector_filenames = {
    result["filename"]
    for result in q5_vector_results
}

q5_text_filenames = {
    result["filename"]
    for result in q5_text_results
}

# Find files that appear in vector search but not in text search.
# This directly answers the homework's comparison question.
q5_vector_only_filenames = q5_vector_filenames - q5_text_filenames

print("\nQ5 filenames in vector results but not text results:")
for filename in sorted(q5_vector_only_filenames):
    print(filename)

# Q6: Hybrid search with Reciprocal Rank Fusion.
#
# Hybrid search combines:
# 1. vector search results
# 2. text search results
#
# RRF merges the two ranked lists by giving each document a score based on
# where it appears in each list.
def rrf(result_lists: list[list[dict]], k: int = 60, num_results: int = 5) -> list[dict]:
    """
    Combine multiple ranked result lists using Reciprocal Rank Fusion.

    Each document gets points based on its rank in each result list.
    A document that appears in both vector and text results can outrank a
    document that appears highly in only one search method.
    """
    # Store the combined RRF score for each unique chunk.
    scores = {}

    # Store the original document/chunk payload for each unique chunk.
    docs = {}

    # Go through each ranked list, for example vector results and text results.
    for results in result_lists:
        # enumerate gives us:
        # - rank: the position in the list, starting at 0
        # - doc: the actual result dictionary
        for rank, doc in enumerate(results):
            # Use filename + start offset as the unique chunk identifier.
            # This avoids treating two chunks from the same file as identical.
            key = (doc["filename"], doc["start"])

            # Add the RRF contribution for this document in this result list.
            # Higher-ranked documents get slightly more score.
            scores[key] = scores.get(key, 0) + 1 / (k + rank)

            # Keep the original document so we can return it later.
            docs[key] = doc

    # Sort document keys by their combined RRF score, highest first.
    ranked = sorted(scores, key=scores.get, reverse=True)

    # Return the top fused results as document dictionaries.
    return [
        docs[key]
        for key in ranked[:num_results]
    ]


# This is the exact query from Homework 2 Q6.
q6_query = "How do I give the model access to tools?"

# Convert the Q6 query into a vector for vector search.
q6_query_vector = embedder.encode(q6_query)

# Run vector search for the Q6 query.
q6_vector_results = vector_index.search(
    q6_query_vector,
    num_results=5,
)

# Run text search for the same Q6 query.
q6_text_results = text_index.search(
    q6_query,
    num_results=5,
)

# Fuse vector and text results using RRF.
q6_hybrid_results = rrf([
    q6_vector_results,
    q6_text_results,
])

# Print each individual ranking so we can verify the homework claim:
# the final winner may not be first in either individual search.
print("\nQ6 vector search top 5 results:")
for rank, result in enumerate(q6_vector_results, start=1):
    print(rank, result["filename"], "start:", result["start"])

print("\nQ6 text search top 5 results:")
for rank, result in enumerate(q6_text_results, start=1):
    print(rank, result["filename"], "start:", result["start"])

print("\nQ6 hybrid RRF top 5 results:")
for rank, result in enumerate(q6_hybrid_results, start=1):
    print(rank, result["filename"], "start:", result["start"])

print("\nQ6 first hybrid result filename:", q6_hybrid_results[0]["filename"])    