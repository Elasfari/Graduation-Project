import json
from typing import List, Literal, Optional, Dict, Any
import os
from pinecone import Pinecone
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_core.messages import HumanMessage

# === 🔐 API Keys ===
from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_HOST = os.getenv("PINECONE_HOST", "https://q-and-a-ca6oioo.svc.aped-4627-b74a.pinecone.io")

# === 🌐 Pinecone Setup ===
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(host=PINECONE_HOST)
namespace = "questions"

# === 🔧 Pinecone Search Tool ===
@tool
def search_questions(query_text: str, top_k: int = 3, filters: Optional[dict] = None) -> List[dict]:
    """Search interview questions given a query and optional metadata filters."""
    results = index.search(
        namespace=namespace,
        query={
            "inputs": {"text": query_text},
            "top_k": top_k,
            "filter": filters or {}
        },
        fields=["text", "answer", "type", "difficulty", "domain"]
    )

    qas = []
    seen = set()
    for hit in results["result"]["hits"]:
        row = hit["fields"]
        if row["text"] not in seen:
            seen.add(row["text"])
            qas.append(row)
    return qas


# === 🧠 Prompt for Extracting Metadata + Queries ===
prompt = ChatPromptTemplate.from_template("""
You're an expert educational AI tasked with analyzing a job description and preparing interview question queries.

You must:
1. Infer relevant `question_types`, `difficulty` levels, and `domains` for filtering (use only allowed values).
2. Generate {num_queries} short and focused search queries that will help retrieve questions from a technical interview database.

Allowed Values:
- question_types: ["essay", "mcq", "coding", "true_false"]
- difficulties: ["easy", "medium", "hard"]
- domains: ["machine learning", "data structures", "algorithms", "python", "databases", "Computer vision", "software engineering", "Deep Learning", "AI Ethics", "Cloud Computing"]

Return output as JSON:
{{
  "question_types": [...],
  "difficulties": [...],
  "domains": [...],
  "queries": ["...", "...", "..."]
}}

Job Description:
\"\"\"
{job_description}
\"\"\"
""")

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.6, api_key=OPENAI_API_KEY)
parser = JsonOutputParser()
chain: Runnable = prompt | llm | parser


# === 🤖 Agent Function ===
def agent_generate_questions(job_description: str, total_questions: int = 10) -> List[Dict[str, Any]]:
    # Step 1: Let the agent decide filters + queries
    metadata_and_queries = chain.invoke({
        "job_description": job_description,
        "num_queries": 6
    })

    question_types = metadata_and_queries.get("question_types", [])
    difficulties = metadata_and_queries.get("difficulties", [])
    domains = metadata_and_queries.get("domains", [])
    queries = metadata_and_queries.get("queries", [])

    filters = {}
    if question_types: filters["type"] = {"$in": question_types}
    if difficulties: filters["difficulty"] = {"$in": difficulties}
    if domains: filters["domain"] = {"$in": domains}

    # Step 2: Call search_questions tool using varied prompts
    results = []
    seen = set()
    for query in queries:
        qas = search_questions.invoke({
            "query_text": query,
            # Let one query fill the whole exam: 6 queries x 3 hits capped exams at 18 questions.
            "top_k": total_questions,
            "filters": filters
        })
        for qa in qas:
            if qa["text"] not in seen:
                seen.add(qa["text"])
                results.append(qa)
            if len(results) >= total_questions:
                break
        if len(results) >= total_questions:
            break

    return results


def generate_questions(job_description: str, total_questions: int) -> dict:
    questions = agent_generate_questions(job_description, total_questions)
    return {
        "questions": [q["text"] for q in questions],
        "answers": [q.get("answer", "") for q in questions],
        "types": [q.get("type", "") for q in questions],
        "difficulties": [q.get("difficulty", "") for q in questions],
        "domains": [q.get("domain", "") for q in questions],
    }
