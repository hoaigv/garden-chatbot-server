import sys
import os

# Thêm đường dẫn thư mục gốc vào sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pinecone_search import get_plant_info  # Giờ sẽ không bị lỗi

# Test function
query = "Apple  Black Rot"
result = result = get_plant_info(query)
print(result)

