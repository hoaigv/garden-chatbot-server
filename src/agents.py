import os
import time
import random
from dotenv import load_dotenv
from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from google.api_core.exceptions import ResourceExhausted, TooManyRequests, InternalServerError
from typing import Optional

from src.pinecone_search import get_plant_info
from src.disease_detection import predict_disease
from src.weather_api import get_weather_forecast
from src.garden_tool import get_care_garden
from src.prompt import prompt_template 
from memory_adapter import MySQLMemory  

load_dotenv()


llm_raw = ChatGroq(
    model="deepseek-r1-distill-llama-70b",
    api_key=os.getenv("GROQ_API_KEY")
)


agent_prompt = PromptTemplate.from_template(prompt_template)


tools = [
    Tool(
    name="GetGardenKnowledge",
    func=get_plant_info,
    description=(
        "Use this tool to fetch comprehensive gardening knowledge, including:\n"
        "  • Plant care routines (watering, fertilizing, pruning, transplanting)\n"
        "  • Species and variety characteristics (growth habits, light/soil preferences)\n"
        "  • Pest and disease identification, prevention, and treatment\n"
        "  • Soil management, irrigation scheduling, and environmental considerations\n\n"
        "Input: A single string containing the user’s question about any aspect of gardening.\n\n"
        "Output: A detailed, well-structured answer drawing on up to 3 of the most relevant documents "
        "from the vector store. If no relevant information is found, returns a clear “no data” message."
    )
),
    Tool(
    name="GetWeatherForecast",
    func=get_weather_forecast,
    description=(
        "Use this tool to fetch weather data for a given city.\n\n"
        "Inputs (as a single string):\n"
        "  • city: Name of the city, optionally including country code (e.g., \"Hanoi\" or \"Hanoi, VN\").\n"
        "  • mode: Either \"current\" to get the current weather or \"weekly\" to get the next 5 days forecast.\n\n"
        "The two inputs must be provided together in one comma-separated string: \"<city>, <mode>\".\n\n"
        "Output:\n"
        "  • If mode is \"current\": a dictionary with keys\n"
        "      – temp (float): current temperature in °C\n"
        "      – humidity (int): current humidity percentage\n"
        "      – rain (float): rain volume in last hour (mm)\n"
        "      – wind_speed (float): wind speed in m/s\n"
        "      – clouds (int): cloudiness percentage\n"
        "      – condition (str): high-level weather condition (e.g., \"Clear\", \"Rain\")\n"
        "      – description (str): detailed description (e.g., \"light rain\")\n"
        "  • If mode is \"weekly\": a list of 5 simplified forecast dicts, each with keys\n"
        "      – temp, humidity, rain, wind_speed, clouds, condition, description\n\n"
        "Raise a ValueError if mode is not one of [\"current\", \"weekly\"]."
    )),
    Tool(
        name="DiseaseDetection",
        func=predict_disease,
        description="Detect disease from a leaf image by providing an image URL."
    ),
   Tool(
    name="GardenCare",
    func=get_care_garden,
    description=(
        "Called when the user sends `data_garden: <string>` and asks for care advice. "
        "The input should be a stringified JSON array of GardenCell objects (each with "
        "`id`, `plantVariety` (id, name, plantType), `quantity`, `rowIndex`, `colIndex`, "
        "`stageGrow`, `healthStatus`, `diseaseName` or null, and `stageLink`). "
        "Returns a complete garden care plan."
    )
)



]


def call_llm_with_retry(llm_func, max_retries: int = 5, base_delay: float = 1.0):
    for attempt in range(max_retries):
        try:
            return llm_func()
        except (ResourceExhausted, TooManyRequests, InternalServerError) as e:
            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
                print(f"[LLM Retry] {e} - Retrying after {delay:.2f}s")
                time.sleep(delay)
            else:
                raise
        except Exception as e:
            raise RuntimeError(f"[LLM Error] Unexpected: {str(e)}")


def get_agent_for_session(session_id: str, memory: MySQLMemory):
    """
    Initialize agent with MySQLMemory tied to given session_id.
    Assumes session_id already exists and corresponds to logs in chatbot_logs table.
    """
    return initialize_agent(
        tools=tools,
        agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
        llm=llm_raw,
        agent_prompt=agent_prompt,
        memory=memory,
        verbose=True,
        max_iterations=7
    )

def handle_user_query(query: str, user_email: str, session_id: Optional[str]) -> dict:
    print(f"[User Query] {query} ")
    if not session_id:
        raise ValueError("session_id is required for API calls")

    memory = MySQLMemory(session_id=session_id)


    if query.strip().lower().startswith("http"):
        result = predict_disease(query)


        memory.save_context(
            {"input": query},
            {"output": result}
        )

        return {"response": result}


    agent = get_agent_for_session(session_id, memory)

    response = call_llm_with_retry(lambda: agent.invoke({"input": query}))
    final_output = response.get('output') if isinstance(response, dict) else str(response)

    return {"response": final_output}


if __name__ == "__main__":
    fake_email = "user@example.com"
    sess_id = "EXISTING-SESSION-ID"
    for msg in [
        "Tell me about common diseases of roses.",
        "https://example.com/leaf.jpg",  
        "How often should I water them each week?"
    ]:
        result = handle_user_query(msg, fake_email, sess_id)
        print(f"[Bot Reply] {result['response']}")
