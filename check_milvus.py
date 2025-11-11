from pymilvus import connections, list_collections, Collection

# Koneksi ke Milvus
connections.connect("default", host="127.0.0.1", port="19530")

# Lihat semua koleksi yang ada
print("Collections in Milvus:")
print(list_collections())

# Ambil koleksi 'rag_documents'
collection = Collection("rag_documents")

# Dapatkan jumlah entitas (baris/embedding)
collection.load()
print("\nCollection info:")
print(collection.describe())

print(f"\nTotal embeddings stored: {collection.num_entities}")
