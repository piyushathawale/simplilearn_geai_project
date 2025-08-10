import os
import logging
from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings
import PyPDF2
from openai import AzureOpenAI
from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGApplication:

    def __init__(self,
                 azure_endpoint: str,
                 azure_api_key: str,
                 azure_api_version: str,
                 azure_deployment_name:str,
                 embedding_model: str = "all-MiniLM-L6-v2",
                 chroma_persist_directory :str = "./chromadb"
                 ):

        self.azure_client = AzureOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=azure_api_key,
            api_version=azure_api_version
        )
        self.deployment_name = azure_deployment_name

        self.embedding_model = SentenceTransformer(embedding_model)
        self.chroma_client = chromadb.PersistentClient(
            path=chroma_persist_directory
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space":"cosine"}
        )

        logger.info("RAG successfully initialized")

    def extract_pdf(self, pdf_path:str) -> str:

        try:
            with open(pdf_path,'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        text = text +  page.extract_text() + "\n"
                    except:
                        logger.warning(f"Error while reading page {page_num}")
                return text
        except:
            logger.error("error while reading this file")
            return ""
        
    def chunk_text(self,text:str,chunk_size:int = 1056,overlap:int=200) -> List[str]:

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size

            if end < len(text):
                sentence_end = text.rfind(".",start,end)
                if sentence_end < start:
                    end = sentence_end + 1
                else:
                    word_end = text.rfind(" ",start,end)
                    if word_end > start:
                        end = word_end

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            start = end - overlap

        return chunks
    

    def add_pdf_to_collection(self,pdf_path:str,metadata: Dict[str, Any] = None):

        try:
            text = self.extract_pdf(pdf_path)

            chunks = self.chunk_text(text)

            embeddings = self.embedding_model.encode(chunks).tolist()

            base_metadata = {
                "source" : pdf_path,
                "filename" : Path(pdf_path).name,
                "total_chunks": len(chunks)
            }

            if metadata:
                base_metadata.update(metadata)

            doc_id = Path(pdf_path).stem
            ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]

            metadatas= []
            for i, chunk in enumerate(chunks):
                chunk_metadata = base_metadata.copy()
                chunk_metadata.update({
                    "chunk_id" : i,
                    "chunk_length" : len(chunk)
                })
                metadatas.append(chunk_metadata)

            self.collection.add(
                embeddings=embeddings,
                documents=chunks,
                metadatas=metadatas,
                ids=ids
            )

            logger.info("collection added successfully")

        except Exception as e:
            logger.error(f"error adding pdf : {e}")

    
    def query_vectordb(self,query:str,n_results:int=5) -> List[Dict[str,Any]]:
        
        try:
            query_embedding = self.embedding_model.encode([query]).tolist()

            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=n_results
            )

            formatted_results=[]
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    "id" : results['ids'][0][i],
                    "document" : results['documents'][0][i],
                    "metadata" : results['metadatas'][0][i],
                    "distance": results['distances'][0][i]
                })

            return formatted_results
        except Exception as e:
            logger.error(f"error querying chromadb: {e}")
            return []
        

    def generate_response(self,query:str, context_chunks: List[str], max_tokens: int = 1000) -> str:

        try:
            context = "\n".join(context_chunks)

            prompt = f"""   based on the following context, please answer the question.
                    context: {context}
                    question: {query}
                    Answer:
            """

            response = self.azure_client.chat.completions.create(

                model = self.deployment_name,
                messages=[
                    {"role": "system","content" : "You are a helpful AI assistant who answers questions based on the context provided. If you are unable to answer from the context please asnwer I am unable to give you answer" },
                    {"role" : "user","content" : prompt}]
                    ,
                    temperature=0.1,
                    max_tokens=max_tokens
            
                )
            
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error retruning response {e}")

    
    def ask(self,query:str, n_results: int=5) -> Dict[str,Any]:

        try:
            results = self.query_vectordb(query,n_results)

            context_chunks = [result['document'] for result in results]

            answer = self.generate_response(query,context_chunks)

            return {

                "answer" : answer,
                "context_used" :  context_chunks
            }
        except Exception as e:
            logger.error(f"Error in ask method {e}")

    
def main():
    AZURE_ENDPOINT = os.getenv("AZURE_ENDPOINT")
    AZURE_API_KEY = os.getenv("AZURE_API_KEY")
    AZURE_DEPLOYMENT_NAME = os.getenv("AZURE_DEPLOYMENT_NAME")
    AZURE_API_VERSION = os.getenv("AZURE_API_VERSION")
    rag_app = RAGApplication(

        azure_endpoint=AZURE_ENDPOINT,
        azure_api_key=AZURE_API_KEY,
        azure_deployment_name=AZURE_DEPLOYMENT_NAME,
        azure_api_version=AZURE_API_VERSION
    )

    while True:
        query = input("\nEnter your question or type quit to exit")
        if query.lower() == "quit":
            break
        result = rag_app.ask(query)

        print(f"\nAnswer : {result['answer']}")
        print(f"chunks : {result['context_used']}")

if __name__ == "__main__":
    main()
