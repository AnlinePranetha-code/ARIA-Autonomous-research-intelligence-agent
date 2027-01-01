import config

print("ARIA configuration loaded successfully!")

print("Gemini model:", config.GEMINI_MODEL)
print("Embedding model:", config.EMBEDDING_MODEL)
print("Chunk size:", config.CHUNK_SIZE)
print("Chunk overlap:", config.CHUNK_OVERLAP)

print("Upload directory:", config.UPLOAD_DIR)
print("Chroma directory:", config.CHROMA_DIR)
print("Report directory:", config.REPORT_DIR)

print("API key configured:", bool(config.GEMINI_API_KEY))