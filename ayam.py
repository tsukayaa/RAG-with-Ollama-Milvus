from pymilvus import Collection, connections

connections.connect(alias="default", host="127.0.0.1", port="19530")
c = Collection("rag_documents")
print("Collection fields:")
for f in c.schema.fields:
    print(f.name, f.dtype, f.is_primary)
