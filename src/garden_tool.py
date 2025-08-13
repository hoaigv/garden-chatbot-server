import os
import json
import time
import random
from typing import List, Dict, Any, Union
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from src.pinecone_search import get_plant_info

load_dotenv()


llm_raw = ChatGroq(
    model="llama3-8b-8192",
    api_key=os.getenv("GROQ_API_KEY")
)


CARE_TOPIC_EXTRACTION_PROMPT = PromptTemplate.from_template("""
You are an expert assistant in gardening. A user has asked for help caring for their garden.
Given their input, extract the specific care topics or plant-related knowledge they need to know in a list form.

Input:
{query}

Output: A comma-separated list of search topics like:
watering tomatoes, fertilizing lettuce, pest control for basil
""")


PLANT_CARE_SUMMARY_PROMPT = PromptTemplate.from_template("""
You are summarizing detailed plant care information.
Below is raw content retrieved from a plant knowledge base related to the topic: "{topic}".

Raw content:
{raw_content}

Please summarize this into a concise, clear paragraph the user can follow.
""")


FINAL_PRESENTATION_PROMPT = PromptTemplate.from_template("""
You are an expert gardening assistant.
Given the following summarized care instructions, present them clearly for the user.

Instructions:
{care_summaries}

Present the information as a well-organized care plan.
""")


def get_care_garden(query: str) -> str:
    """
    Process garden care request by:
    1. Extracting specific care topics.
    2. Looking up each topic in the vector database.
    3. Summarizing results.
    4. Returning a structured garden care plan.
    """

    extraction_prompt = CARE_TOPIC_EXTRACTION_PROMPT.format(query=query)
    extraction_chain = LLMChain(llm=llm_raw, prompt=PromptTemplate.from_template("{query}"))
    raw_topics_string = extraction_chain.run(query=extraction_prompt)

    print("[DEBUG] Extracted topics:", raw_topics_string)

    topics = [t.strip() for t in raw_topics_string.split(',') if t.strip()]

   
    summarized_blocks = []

    for topic in topics:
        print(f"[INFO] Fetching info for: {topic}")
        raw_data = get_plant_info(topic)

        summary_prompt = PLANT_CARE_SUMMARY_PROMPT.format(topic=topic, raw_content=raw_data)
        summary_chain = LLMChain(llm=llm_raw, prompt=PromptTemplate.from_template("{prompt}"))
        summary = summary_chain.run(prompt=summary_prompt)

        summarized_blocks.append(f"{topic}: {summary}")

 
    combined_summary = "\n".join(summarized_blocks)
    final_prompt = FINAL_PRESENTATION_PROMPT.format(care_summaries=combined_summary)

    final_chain = LLMChain(llm=llm_raw, prompt=PromptTemplate.from_template("{prompt}"))
    final_output = final_chain.run(prompt=final_prompt)

    return final_output
