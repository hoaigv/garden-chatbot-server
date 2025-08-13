import os
import json
import sys
from dotenv import load_dotenv

from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.schema import SystemMessage, HumanMessage
from langchain_groq import ChatGroq

# Thêm đường dẫn thư mục gốc vào sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pinecone_search import get_plant_info

# ----- Load environment variables -----
dotenv_path = os.path.join(os.path.dirname(__file__), '../.env')
load_dotenv(dotenv_path)

# 1. Khởi tạo LLM client
llm = ChatGroq(
    model="llama3-70b-8192",
    api_key=os.getenv("GROQ_API_KEY")
)

# 2. Dữ liệu cây trồng
plant_info = {
    "plant_id": "tomato_001",
    "species": "Solanum lycopersicum",
    "common_name": "Tomato",
    "variety": "Cherry Tomato",
    "development_stage": "Flowering Stage",
    "health_status": "Good",
    "last_updated": "2025-07-30T22:00:00+07:00"
}

# 3. Tạo prompt template để yêu cầu LLM sinh câu truy vấn cho vector DB
template = """
You are a specialized prompt-engineer. Your task is to generate an optimal plain text search keyword in English 
to search for care instructions about the given plant.

Plant Data (JSON):
{plant_info}

Generate ONLY the plain text search keyword in English that best captures:
- species
- variety
- development_stage

Do NOT add any explanation, markdown, or formatting.
Return ONLY the keyword string itself.
"""

prompt = PromptTemplate(
    input_variables=["plant_info"],
    template=template
)

# 4. Xây dựng chain và chạy để lấy vector_query
chain = LLMChain(llm=llm, prompt=prompt)
vector_query: str = chain.run(json.dumps(plant_info, ensure_ascii=False, indent=0))

# 5. Dùng vector_query để truy vấn Pinecone (vector DB)
info = get_plant_info(vector_query)

# 6. Tạo prompt template để LLM lọc kết quả trả về
filter_template = """
You are a data filter assistant. Given a list of plant care documents (as JSON) 
and a search keyword, extract only those documents or passages that are directly 
relevant to the keyword.

Search Keyword:
"{query}"

Search Results (JSON array of objects with fields like 'id', 'title', 'text'):
{search_results}

Generate ONLY a JSON array containing the filtered items. 
Do NOT add any explanation or extra fields—return just the JSON array of objects.
"""

filter_prompt = PromptTemplate(
    input_variables=["query", "search_results"],
    template=filter_template
)

# 7. Chạy chain thứ hai để lọc kết quả
filter_chain = LLMChain(llm=llm, prompt=filter_prompt)
filtered_json: str = filter_chain.run({
    "query": vector_query,
    "search_results": json.dumps(info, ensure_ascii=False)
})

# 8. Chuyển chuỗi JSON thành Python object
try:
    filtered_info = json.loads(filtered_json)
except json.JSONDecodeError:
    print("Error parsing filtered JSON:", filtered_json)
    filtered_info = []

# 9. In ra kết quả lọc
print("Vector Query:", vector_query)
print("Raw Search Results:", info)
print("Filtered Results:", filtered_info)
