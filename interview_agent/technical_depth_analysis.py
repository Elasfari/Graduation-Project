import json
from typing import List, Dict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import Runnable
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# === 🔐 Initialize LLM ===
llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.4, api_key=os.getenv("OPENAI_API_KEY"))
evaluate_prompt = ChatPromptTemplate.from_template("""
You are a technical evaluator comparing a candidate's answer to a golden answer.

Evaluate the following:
- Question: {question}
- Golden Answer: {golden_answer}
- Candidate Answer: {candidate_answer}

Return a JSON object:
{{
  "verdict": "Correct / Incorrect / Partially Correct",
  "reasoning": "...",
  "thought_process_considered": "Yes/No with justification"
}}
                                                   
""")
evaluate_chain: Runnable = evaluate_prompt | llm | JsonOutputParser()

def evaluate_answer_batch(
    questions: List[str],
    golden_answers: List[str],
    candidate_answers: List[str]
) -> List[Dict]:
    evaluations = []
    for q, gold, cand in zip(questions, golden_answers, candidate_answers):
        result = evaluate_chain.invoke({
            "question": q,
            "golden_answer": gold,
            "candidate_answer": cand
        })
        evaluations.append(result)
    return evaluations

# === 🧠 Function 2: Exam-Level Technical Summary ===
exam_summary_prompt = ChatPromptTemplate.from_template("""
You are a senior technical reviewer evaluating a candidate's performance on a technical assessment.

Use the following data:
- Questions and answers attempted by the candidate
- Evaluations of each answer

Your task:
1. Identify trends in performance (e.g., strong/weak domains, question types, difficulty)
2. Summarize strengths and weaknesses
3. Suggest technical areas for improvement

Data:
{exam_data}

Provide a detailed yet clear technical evaluation of the overall exam.
""")
exam_summary_chain: Runnable = exam_summary_prompt | llm

def generate_exam_summary(qa_and_eval: List[Dict]) -> str:
    return exam_summary_chain.invoke({
        "exam_data": json.dumps(qa_and_eval, indent=2)
    }).content

# === ✅ Main Function ===
def run_exam_pipeline(question_list: List[str], golden_answers_list: List[str], candidate_answers: List[str]):
    questions = question_list
    golden_answers = golden_answers_list
    if not (len(questions) == len(golden_answers) == len(candidate_answers)):
        raise ValueError("question_list, golden_answers_list, and candidate_answers must have the same length.")

    evaluations = evaluate_answer_batch(questions, golden_answers, candidate_answers)

    combined = []
    for i in range(len(questions)):
        combined.append({
            "question": questions[i],
            "golden_answer": golden_answers[i],
            "candidate_answer": candidate_answers[i],
            "evaluation": evaluations[i]
        })

    exam_summary = generate_exam_summary(combined)
    final_grade = calculate_grade(combined)

    result = {
        "questions_evaluated": combined,
        "exam_summary": exam_summary,
        "final_grade": final_grade
    }

    return result


def calculate_grade(evaluations: List[Dict]) -> float:
    if not evaluations:
        return 0.0
    score = 0.0
    for ev in evaluations:
        verdict = str(ev["evaluation"].get("verdict") or "").strip().lower()
        if "partially correct" in verdict:
            score += 0.5
        elif "incorrect" in verdict or "not correct" in verdict:
            continue
        elif "correct" in verdict:
            score += 1.0
    grade_percent = (score / len(evaluations)) * 100
    return round(grade_percent, 2)

