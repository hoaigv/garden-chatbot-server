import sys
import os

# Thêm đường dẫn thư mục gốc vào sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from chatbot.src.garden_tool import generate_watering_schedule


def main():
    # Define test cases (plant_name, city)



        print(f"\n=== Testing for plant: ===")
        result = generate_watering_schedule("Ha Noi , Apple")
        print(result)
        print("=== End ===\n")


if __name__ == "__main__":
    main()