import os
from dotenv import load_dotenv
import gradio as gr
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import LanceDB
import lancedb
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", r"C:\ЮФУ\3 курс\Kursach\lancedb_best")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "yufu_docs_best")


llm = ChatOpenAI(model="gpt-5-nano", temperature=0.2, api_key=OPENAI_API_KEY)

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",  # или bge-base-en-v1.5 — тот же, что в базе
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True}
)


print("Загрузка векторной базы...")
db = lancedb.connect(VECTOR_DB_PATH)
vectorstore = LanceDB(connection=db, table_name=COLLECTION_NAME, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})


prompt = ChatPromptTemplate.from_template(
    "Ты — эксперт-ассистент по комплектующим компьютеров. Отвечай только по контексту ниже. "
    "Если информации нет — скажи честно.\n\n"
    "Контекст:\n{context}\n\n"
    "Вопрос: {question}\n"
    "Ответ на русском языке:"
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


def chat(message, history):
    answer = chain.invoke(message)
    history.append((message, answer))
    return "", history


with gr.Blocks(theme=gr.themes.Soft(), title="RAG-бот") as demo:
    gr.Markdown("#  RAG-ассистент по подбору комплектующих")

    chatbot = gr.Chatbot(height=720, type="tuples")

    with gr.Row():
        txt = gr.Textbox(
            placeholder="Например: Что такое Zen 2 architecture?",
            container=False,
            scale=7,
            label="Твой вопрос"
        )
        send = gr.Button("Отправить →", variant="primary")

    gr.Examples(
        examples=[
            "Что такое Zen 2?",
            "Объясни chiplet design",
            "Сравни Zen 2 и Zen 3",
            "Как работает Infinity Fabric?"
        ],
        inputs=txt
    )

    txt.submit(chat, [txt, chatbot], [txt, chatbot])
    send.click(chat, [txt, chatbot], [txt, chatbot])

print("Запуск чата → http://127.0.0.1:7860")
demo.launch(inbrowser=True, share=False)