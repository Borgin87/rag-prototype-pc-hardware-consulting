import os
import fitz
from tqdm import tqdm
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import lancedb

load_dotenv()

PDF_FOLDER = os.getenv("PDF_FOLDER", r"C:\ЮФУ\3 курс\Kursach\pdf_files")
SPREADSHEET_FOLDER = os.getenv("SPREADSHEET_FOLDER", r"C:\ЮФУ\3 курс\Kursach\spread_sheets")
VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", r"C:\ЮФУ\3 курс\Kursach\lancedb_best")
COLLECTION_NAME = "yufu_docs_best"

os.makedirs(VECTOR_DB_PATH, exist_ok=True)


def extract_text(path):
    doc = fitz.open(path)
    text = " ".join(page.get_text() for page in doc)
    doc.close()
    return text.strip()

pdf_files = []
for folder in [PDF_FOLDER, SPREADSHEET_FOLDER]:
    if os.path.exists(folder):
        pdf_files += [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".pdf")]

texts = [extract_text(p) for p in tqdm(pdf_files, desc="Чтение PDF")]


splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_text(" ".join(texts)) if len(texts) == 1 else [c for t in texts for c in splitter.split_text(t)]
print(f"Получено {len(chunks)} чанков")

print("Загрузка BAAI/bge-small-en-v1.5 (это займёт ~20 сек первый раз)...")

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cuda"},
    encode_kwargs={
        "normalize_embeddings": True,
        "batch_size": 128
    }
)

print("Создание LanceDB базы (может занять 8–15 минут)...")
db = lancedb.connect(VECTOR_DB_PATH)

print("Добавление чанков в LanceDB (с прогрессом)...")

batch_size = 1024
db = lancedb.connect(VECTOR_DB_PATH)

table = db.create_table(
    COLLECTION_NAME,
    data=[{
        "vector": embeddings.embed_query("init"),
        "text": "",
        "source": ""
    }],
    mode="overwrite"
)

for i in tqdm(range(0, len(chunks), batch_size), desc="LanceDB → GPU", unit="батч"):
    batch = chunks[i:i + batch_size]
    vectors = embeddings.embed_documents(batch)  # ← здесь работает GPU!
    data = [
        {"vector": vec, "text": text, "source": f"doc_{i+j}"}
        for j, (vec, text) in enumerate(zip(vectors, batch))
    ]
    table.add(data)

print(f"База создана! Всего чанков: {len(chunks)}")

print(f"ГОТОВО! База создана:")
print(f"   Путь: {VECTOR_DB_PATH}")
print(f"   Таблица: {COLLECTION_NAME}")
print(f"   Чанков: {len(chunks)}")
print(f"   Размерность: {len(embeddings.embed_query('test'))}")