# Pantheon: the complete project guide

This guide explains what Pantheon is, how it was built, which technologies it uses, and why. It is written for someone who has never seen the code. It also says where the thesis and the code differ, so you can talk about the project accurately.

**Project:** Pantheon, a multi-agent AI system for technical recruitment
**Thesis:** *PANTHEON: A Multi-Agent Reinforcement Learning Framework for Optimized and Unbiased Technical Recruitment* (ITCS-GP24-15)
**Team:** Amr Shaarawy, Karim Mohamed, Sara Abouelyazzed, Mohamed Youssef, Yassin Saad
**Supervisor:** Dr. Ghada Khoriba, Faculty of IT and Computer Science, Nile University
**Submitted:** 4 July 2025

---

## Contents

1. [Pantheon in one minute](#1-pantheon-in-one-minute)
2. [The big picture](#2-the-big-picture)
3. [Every technology, explained](#3-every-technology-explained)
4. [How a candidate moves through the system](#4-how-a-candidate-moves-through-the-system)
5. [The agents, one by one](#5-the-agents-one-by-one)
6. [The data: Pinecone and the question bank](#6-the-data-pinecone-and-the-question-bank)
7. [The frontend](#7-the-frontend)
8. [API reference](#8-api-reference)
9. [Running it and testing it](#9-running-it-and-testing-it)
10. [The thesis compared with the code](#10-the-thesis-compared-with-the-code)
11. [Limitations and what to build next](#11-limitations-and-what-to-build-next)
12. [Explaining Pantheon in an interview](#12-explaining-pantheon-in-an-interview)

---

## 1. Pantheon in one minute

Hiring a software engineer takes many steps: read hundreds of CVs, write a test, watch the candidate take it, interview them, then decide. Each step is slow, and each depends on one person's opinion.

Pantheon splits this work into **AI agents**. Each agent is a small program with one job:

| Agent | Its one job |
|---|---|
| CV Agent | Find the best CV for a job, and write job descriptions |
| Exam Agent | Build a test that fits the job |
| Proctor Agent | Watch the exam video and flag cheating |
| Interview Agent | Transcribe and grade the interview, and read the candidate's emotions |
| Candidate Agent | Combine everything into one score and a decision |
| Chatbot Agent | Let a recruiter do all of this by chatting |

The agents are web services written in **Python with FastAPI**. A website built with **Next.js** lets recruiters and candidates use them. Large language models (GPT-4.1-mini, Llama 3.3 70B, Pixtral) handle the language. Computer vision models (YOLOv8, MediaPipe, DeepFace) handle the video. A vector database, **Pinecone**, searches CVs and questions by meaning instead of by keywords.

---

## 2. The big picture

```mermaid
flowchart LR
    subgraph Frontend["Website (Next.js + Supabase)"]
        R[Recruiter] --- UI[Pages: jobs, assessments, candidates, interviews, proctoring]
        C[Candidate] --- UI
    end

    UI -- "HTTP / JSON" --> API["FastAPI server (app.py)"]
    CB["Chatbot Agent<br/>(LangGraph)"] -- HTTP --> API
    CB -- REST --> SB[(Supabase<br/>Postgres)]
    UI --- SB

    API --> CV[CV Agent]
    API --> EX[Exam Agent]
    API --> PR[Proctor Agent]
    API --> IV[Interview Agent]
    API --> CA[Candidate Agent]

    CV --> PC[(Pinecone<br/>resumes)]
    EX --> PQ[(Pinecone<br/>questions)]
    CV --> GPT[OpenAI GPT-4.1-mini]
    EX --> GPT
    IV --> GPT
    IV --> WH[Whisper] & DF[DeepFace] & PX[Mistral Pixtral] & EL[ElevenLabs]
    PR --> YO[YOLOv8] & MP[MediaPipe]
    CA --> LL[Llama 3.3 70B<br/>via Together AI]
```

**How to read it:** the website and the chatbot both talk to one FastAPI server. That server is one Python process, and all five agents live inside it under different URL prefixes. Each agent calls whatever outside model or database it needs.

There are two kinds of AI work in the system:

- **Local models** run on your own machine's CPU or GPU: Whisper, YOLOv8, MediaPipe and DeepFace. They are free to run but use memory and computing power.
- **Cloud APIs** are paid per call: OpenAI, Together AI, Mistral, ElevenLabs and Pinecone. Each one needs an API key in the `.env` file.

---

## 3. Every technology, explained

### Backend

| Technology | What it is | Why Pantheon uses it | Where |
|---|---|---|---|
| **Python 3.11** | Programming language | Almost every AI library is written for Python | Whole backend |
| **FastAPI** | A web framework: turns Python functions into web endpoints | It is fast, checks input automatically, and generates live API docs at `/docs` | `app.py`, each agent's `app.py` |
| **Uvicorn** | The web server that runs FastAPI | FastAPI needs a server process to listen for requests | `python app.py` |
| **Pydantic** | Data validation | Rejects bad input, such as a score of 15 when the maximum is 10, before any code runs | Candidate and Exam request bodies |
| **python-dotenv** | Loads `.env` files | Keeps API keys out of the code | Every agent |

### AI and language models

| Technology | What it is | Why | Where |
|---|---|---|---|
| **LLM** (large language model) | An AI that reads and writes text | Understanding CVs, grading answers, writing reports | – |
| **OpenAI GPT-4.1-mini** | A cheap, fast LLM from OpenAI | Picks the best CV, writes job descriptions, plans exam searches, grades answers, analyses sentiment, polishes reports, runs the chatbot | `cv_agent`, `question_and_answer_agent`, `interview_agent`, `chatbot_agent` |
| **Llama 3.3 70B** (via **Together AI**) | An open-weights LLM from Meta, hosted by Together AI | Writes the plain-language explanation of the final score | `candidate_agent/code.py` |
| **Mistral Pixtral-12B** | A *vision-language model*: reads images and text together | Looks at key interview frames and writes a behavioural summary | `interview_agent/pixtral.py` |
| **LangChain** | A library of building blocks for LLM apps: prompts, models, output parsers | Chains steps together, for example prompt → model → JSON parser, the same way in every agent | Most agents |
| **LangGraph** | Builds agents as graphs of steps on top of LangChain | Runs the chatbot as a *ReAct* agent, one that reasons, picks a tool, looks at the result and repeats | `chatbot_agent/agent.py` |
| **RAG** (retrieval-augmented generation) | Search a database first, then let the LLM use what was found | The exam is built from real stored questions, not invented on the spot | Exam Agent |

### Search and data

| Technology | What it is | Why | Where |
|---|---|---|---|
| **Embedding** | A list of numbers that captures the meaning of a text; similar meanings give similar numbers | Lets you search by meaning: "Python backend dev" finds a CV that mentions "Django REST APIs" | – |
| **Pinecone** | A cloud *vector database* that stores embeddings and finds the closest ones | Fast semantic search over CVs and questions | Index `q-and-a` |
| **llama-text-embed-v2** | The embedding model built into the Pinecone index (1024 numbers per text, cosine similarity) | Pinecone embeds the text itself, so the code just sends plain text | Pinecone side |
| **PyMuPDF** (`fitz`) | A PDF reader | Pulls the text out of uploaded CVs | `cv_agent/cv_processor.py` |
| **Supabase** | Hosted Postgres database plus login (auth) | Stores users, jobs, assessments, applications and interviews for the website and chatbot | Frontend, `chatbot_agent/apis.py` |

### Speech, vision and video

| Technology | What it is | Why | Where |
|---|---|---|---|
| **OpenAI Whisper** (`base` model, local) | Speech-to-text | Turns the candidate's spoken answers into text | `interview_agent/speech_to_text.py` |
| **ElevenLabs** | Text-to-speech API | Reads interview questions aloud in a natural voice | same file |
| **OpenCV** | Image and video library | Opens videos and pulls out frames | Proctor and Interview agents |
| **YOLOv8** (`yolov8l.pt`, Ultralytics) | Object detection: finds people, phones and other objects in an image | Counts people in the frame and spots phones during the exam | `Test_Cheating_Detection/frame_analysis.py` |
| **MediaPipe Pose** (Google) | Finds body landmarks (nose, eyes) in an image | Estimates which way the head is turned | same file |
| **DeepFace** | Face analysis library | Measures the emotion on the face in each frame (happy, fear, angry…) | `interview_agent/emotion.py` |
| **PyTorch** | Deep-learning engine | Runs Whisper and YOLO, on a GPU when one is available | Under the hood |

### Frontend

| Technology | What it is | Why |
|---|---|---|
| **Next.js 15** (App Router) | A React framework for websites with pages and server routes | One project for the pages plus small server-side API routes |
| **React 19** + **TypeScript** | UI library + typed JavaScript | Builds the interactive pages; types catch mistakes |
| **Tailwind CSS** | Utility CSS classes | Fast styling |
| **shadcn/ui** on **Radix UI** | Ready-made accessible components (dialogs, tabs, menus) | Consistent, accessible UI without building every widget |
| **Supabase JS** | Supabase client | Login and database reads and writes from the browser |
| **Recharts**, **FullCalendar**, **gantt-task-react** | Charts, calendar, timeline | Dashboards and interview scheduling |
| **Jitsi Meet** | Free, open-source video meetings (built on WebRTC) | Each scheduled interview gets its own meeting room, `meet.jit.si/pantheon-interview-<id>` |
| **react-hook-form** + **zod** | Forms + validation | Job and assessment forms |

### Engineering

| Tool | Use |
|---|---|
| **pytest** | 20 unit tests covering every agent's decision logic. They need no API keys. |
| **GitHub Actions** | Runs the tests on every push (`.github/workflows/tests.yml`) |
| **Conda / pip / uv** | Python environments (`environment.yml`, `requirements.txt`) |
| **pnpm** | Frontend package manager |

---

## 4. How a candidate moves through the system

```mermaid
sequenceDiagram
    actor Rec as Recruiter
    actor Can as Candidate
    participant CV as CV Agent
    participant EX as Exam Agent
    participant PR as Proctor Agent
    participant IV as Interview Agent
    participant CA as Candidate Agent

    Rec->>CV: Job description
    CV-->>Rec: Job details (description, responsibilities, requirements)
    Can->>CV: Upload CV (PDF)
    CV->>CV: Extract text, store in Pinecone
    Rec->>CV: Who fits this job best?
    CV-->>Rec: Best candidate + reason + similarity score
    Rec->>EX: Make an exam for this job
    EX-->>Can: Questions picked from the question bank
    Can->>PR: Exam video (webcam)
    PR-->>Rec: Phone frames, extra people, people-count changes
    Can->>IV: Answers + interview video
    IV-->>Rec: Per-answer grades, transcript, emotions, written report
    Rec->>CA: All the numbers
    CA-->>Rec: Score 0–10, Shortlisted/Rejected, explanation
```

The recruiter (a human) stays in charge. Pantheon gives evidence and a recommendation; the person decides.

---

## 5. The agents, one by one

### 5.1 CV Agent: `cv_agent/` (mounted at `/cv-agent`)

**What it does:** stores CVs, finds the best one for a job, and drafts job descriptions.

**Upload a CV** (`POST /upload-resume_to_pinecone/`)
1. Checks that the file is a PDF.
2. Saves it to a temporary file and extracts the text with PyMuPDF.
3. Sends the text to Pinecone (namespace `resumes`) with an ID you choose. Pinecone turns the text into an embedding itself.
4. Deletes the temporary file.

**Pick the best candidate** (`POST /choose_best_resume/`)
1. Searches Pinecone with the job description and gets the **top 3 most similar CVs**.
2. Puts all three CVs in one prompt and asks GPT-4.1-mini: *"Which one fits best, and why? Answer in JSON."*
3. Checks that the ID the LLM chose really is one of the three. If it isn't, it returns an error rather than trusting a made-up answer.
4. Returns the name, email, reason, and a confidence score. The confidence score is Pinecone's similarity for that CV.

**Draft a job** (`POST /generate_job_details/`): the job title, department, employment type and level go into a prompt, and GPT returns a description, responsibilities and requirements as JSON.

### 5.2 Exam Agent: `question_and_answer_agent/` (mounted at `/exam-generation-agent`)

**What it does:** builds a test that fits a job description. This is *agentic RAG*: the LLM decides **how to search**, and the database supplies **what is asked**.

1. **Plan:** GPT-4.1-mini reads the job description and returns JSON with:
   - the question types to use (essay, MCQ, coding, true/false)
   - the difficulty levels
   - the domains (from 10 allowed ones, such as "machine learning" or "databases")
   - 6 short search queries
2. **Search:** for each query, Pinecone runs a semantic search in the `questions` namespace, filtered by the chosen types, difficulties and domains.
3. **Collect:** duplicates are removed until it has the number of questions asked for (1–50).
4. **Return:** the questions, golden answers, types, difficulties and domains.

The question bank was built **offline** with two scripts:
- `generate_q.py` asks GPT to write new questions for random type, difficulty and domain combinations, while avoiding repeats.
- `inset_pinecone.py` uploads them to Pinecone.

### 5.3 Proctor Agent: `Test_Cheating_Detection/` (mounted at `/proctor-agent`)

**What it does:** checks an exam video for signs of cheating.

1. Saves the uploaded video (mp4, mov, avi, mkv or webm) into a private temporary folder.
2. Takes **one frame every 2 seconds** with OpenCV.
3. For each frame, in time order:
   - **YOLOv8** finds objects. It counts every `person` and flags any `cell phone`.
   - When exactly one person is in the frame, **MediaPipe Pose** finds the nose and eyes. If the nose sits off-centre between the eyes, the head is turned (up-left, down-right, and so on).
4. Summarises the results:
   - how many frames showed a phone
   - how many showed more than one person
   - how many times the number of people changed, for example someone walking in
5. Deletes all the temporary files.

The frame analysis is adapted from the open-source project [akshaysatyam2/Test-Cheating-Detection](https://github.com/akshaysatyam2/Test-Cheating-Detection).

### 5.4 Interview Agent: `interview_agent/` (mounted at `/interview-agent`)

This is the largest agent, with five endpoints:

| Endpoint | What happens |
|---|---|
| `/text-to-speech` | ElevenLabs reads a question aloud and returns the audio as base64 text |
| `/transcribe-audio` | Whisper turns the candidate's recorded answer into text |
| `/evaluate-exam` | GPT grades each answer against its golden answer (*Correct*, *Partially Correct* or *Incorrect*, with reasoning), then writes a summary of the whole exam. Grade = (correct + 0.5 × partial) ÷ total × 100 |
| `/emotional-analysis` | DeepFace reads the face every 2nd frame and builds an emotion distribution, such as 60% neutral and 25% happy. Simple rules turn that into a confidence level and a stress level. It also saves 3 key frames: the first frame where fear goes over 50%, the happiest frame and the most stressed frame. Pixtral then looks at those frames and writes a behavioural summary |
| `/interview-analysis` | The full pipeline: Whisper transcript → GPT sentiment and communication analysis (a structured report covering confidence, communication style, competencies, red flags and strengths) → DeepFace emotions → Pixtral summary → GPT polishes everything into one readable report |

**Safety rules in this agent:**
- If a paid AI service is down, the agent still returns what it already measured.
- If the sentiment analysis fails, the report says **"Not assessed – manual review required"** instead of inventing a verdict.

### 5.5 Candidate Agent: `candidate_agent/` (mounted at `/candidate-agent`)

**What it does:** turns everything into one score and a decision that anyone can check by hand.

Each stage becomes a 0–1 score, where higher is better:

| Component | Input | Converted by | Weight (share) |
|---|---|---|---|
| Resume relevance | 0–10 | ÷ 10 | 0.1 (14%) |
| Quiz | accuracy 0–1 | as is | 0.1 (14%) |
| Proctoring | share of suspicious activity 0–1 | 1 − value | 0.1 (14%) |
| Interview | gaze stability, expression consistency, technical depth | average of the three | 0.4 (57%) |

```
score    = 10 × Σ(weight × component) / Σ weight        → 0 to 10
decision = "Shortlisted" if score ≥ 6.0 else "Rejected"
```

**Example:** CV score 8/10, quiz 0.7, suspicious activity 0.1, interview (0.8, 0.75, 0.7)
→ components 0.8, 0.7, 0.9, 0.75 → **7.71 → Shortlisted**.

**The formula decides; the LLM only explains.** Llama 3.3 70B writes a narrative about strengths, weaknesses and risks, but it cannot change the score. If the LLM is down, you still get the score and decision, and the explanation is simply empty. The rules are fixed by unit tests in `candidate_agent/test_scoring.py`.

### 5.6 Chatbot Agent: `chatbot_agent/` (runs separately with LangGraph)

A recruiter assistant built as a **ReAct agent**. The LLM reads the conversation, decides whether it needs a tool, calls it, reads the result and answers. It has three tools:

- `create_job`: asks for the job title, location, type, salary and experience level, then saves the job in Supabase and returns a link.
- `create_exam`: looks up the job, calls the Exam Agent, turns the questions into the website's format (options and the correct answer for MCQs, points, time limits) and saves the assessment.
- `select_best_candidate`: looks up the job description and calls the CV Agent.

Its instructions (the system prompt) are in `prompts.py`. You run it with the LangGraph dev server (`langgraph.json` points to `agent.py:agent_executor`).

---

## 6. The data: Pinecone and the question bank

| Item | Value |
|---|---|
| Index name | `q-and-a` (serverless, AWS us-east-1) |
| Embedding | Pinecone-hosted `llama-text-embed-v2`, 1024 dimensions, cosine similarity |
| Namespace `questions` | Interview question bank. 65 questions in `questions.json`, 83 in the index. Fields: `text`, `answer`, `type`, `difficulty`, `domain` |
| Namespace `resumes` | Uploaded CVs. Fields: `text`, `filename`, `file_content` |
| Question types | essay, mcq, coding, true_false |
| Difficulties | easy, medium, hard |
| Domains | machine learning, data structures, algorithms, python, databases, Computer vision, software engineering, Deep Learning, AI Ethics, Cloud Computing |

Because Pinecone embeds text on its own side ("integrated inference"), the code never computes embeddings. It sends plain text and gets matches back.

Sample files in the repo: `qa_results.json` (example exam output), `interview_agent/exam_results.json` (example grading output) and `interview_agent/Recording.m4a` (a short test recording).

---

## 7. The frontend

The website lives in a separate folder (`pantheon-master/`), not in this repo. It is a **Next.js 15 + React 19 + TypeScript** app styled with Tailwind and shadcn/ui.

**Users and roles.** People log in with Supabase. Each user has a `role` stored in the `profiles` table, and the role decides which dashboard opens:

| Role | Pages |
|---|---|
| Recruiter | dashboard, jobs (create, edit, templates), assessments (builder, preview, results), candidates, pipeline, interviews (calendar and timeline), proctoring, reports |
| Candidate | dashboard, applications, assessments (take the exam), profile |
| Hiring manager | dashboard |
| Admin | dashboard, users |

**Database tables** used by the site: `profiles`, `jobs`, `job_templates`, `applications`, `assessments`, `assessments_results`, `interviews`, `scheduled_interview`, `interview_types`, `candidates`, `agents_health`. Seed scripts are in `scripts/seed-supabase.ts`.

**Video interviews.** When a recruiter schedules an interview, the site saves it in `scheduled_interview` and gives it a Jitsi Meet room (`https://meet.jit.si/pantheon-interview-<id>`). The calendar and timeline views list the interviews, with a button to join the meeting.

**Connection to the agents.** The assessment builder calls a Next.js server route (`/api/generate-questions`). That route forwards the request to the Exam Agent at `BACKEND_URL` (default `http://localhost:8000`). The other screens read from and write to Supabase, and some use mock data (`lib/mock-data.ts`).

**Current state:** the Supabase project the site was built on has been deleted. The pages load, but login cannot succeed until a new Supabase project is created and seeded.

---

## 8. API reference

All routes are served by `app.py`. Live, clickable docs are at `http://localhost:8000/docs`.

| Method and path | Body | Returns |
|---|---|---|
| `POST /cv-agent/upload-resume_to_pinecone/` | form: `file` (PDF), `id_key` | `{message, pinecone_id}` |
| `POST /cv-agent/choose_best_resume/` | `{job_description}` | `{best_candidate_id, best_candidate_name, reason, confidence_score, email}` |
| `POST /cv-agent/generate_job_details/` | `{job_title, department, employment_type, experience_level}` | `{job_description, responsibilities, requirements}` |
| `POST /exam-generation-agent/generate-questions` | `{job_description, num_questions (1–50)}` | `{questions, answers, types, difficulties, domains}` |
| `POST /proctor-agent/check-cheating/` | form: `file` (video), `candidate_name` | phone frames, multi-person frames, people-count changes, total frames |
| `POST /interview-agent/text-to-speech` | `{text}` | `{audio}` (base64 MP3) |
| `POST /interview-agent/transcribe-audio` | form: `file` (audio) | `{transcription}` |
| `POST /interview-agent/evaluate-exam` | `{question_list, answer_list, golden_answer_list}` | per-question verdicts, summary, `final_grade` (0–100) |
| `POST /interview-agent/emotional-analysis` | form: `file` (video) | `{result (Pixtral summary), metrics (emotions, confidence, stress, key frames)}` |
| `POST /interview-agent/interview-analysis` | form: `file` (video) | `{result (full written report)}` |
| `POST /candidate-agent/evaluate_candidate/` | six scores (see 5.5) | score, decision, component scores, weights, LLM explanation, risk flags |
| `GET /candidate-agent/health` | – | `{status: "healthy"}` |

---

## 9. Running it and testing it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your API keys
python app.py                 # http://localhost:8000/docs
```

| `.env` key | Needed for |
|---|---|
| `OPENAI_API_KEY` | CV, Exam, interview grading, sentiment, chatbot |
| `PINECONE_API_KEY` (+ optional `PINECONE_HOST`) | CV and Exam search |
| `TOGETHER_API_KEY` (+ optional `TOGETHER_MODEL`) | Candidate explanation (optional; the score works without it) |
| `MISTRAL_API_KEY` | Pixtral summary (optional; the emotion metrics work without it) |
| `ELEVEN_API_KEY` | Text-to-speech |
| `SUPABASE_URL`, `SUPABASE_API_KEY` | Chatbot only |
| `HOST`, `PORT`, `ALLOWED_ORIGINS` | Server settings. The defaults are localhost only, and only the frontend at `http://localhost:3000` may call it |

**First start is slow:** Whisper, YOLOv8 (`yolov8l.pt`, about 87 MB), MediaPipe and DeepFace download their model files the first time they run. A GPU speeds up video analysis but is not required.

**Tests** need no keys and no downloads:

```bash
python -m pytest candidate_agent cv_agent Test_Cheating_Detection interview_agent
cd chatbot_agent && python -m pytest test_apis.py
```

The tests cover:
- the scoring formula and the LLM-outage fallback
- matching the LLM's chosen CV to a real result
- the proctor's cheating counts
- exam grading, the emotion rules, Pixtral message building and the sentiment fallback
- the chatbot's conversion of questions into the website's format

GitHub Actions runs them on every push.

---

## 10. The thesis compared with the code

The thesis describes the **vision**. The repo is the **working prototype**. Where they differ, describe the code, because that is what someone can run and check.

| Thesis says | Code actually does |
|---|---|
| A "Master Orchestrator Agent" with meta-learning, load balancing and message queues | No such component. The agents are routers in one FastAPI app. The recruiter (or the chatbot) moves the candidate from step to step |
| Multi-agent **reinforcement learning**, with human-in-the-loop RL that keeps improving the agents | No RL or training code. Decisions come from LLM prompts, retrieval and a fixed weighted formula. "Human-in-the-loop" holds only in the sense that a recruiter makes the final call |
| "LLAMA 3.2, 70B" | Llama **3.3** 70B Instruct (via Together AI), used only to explain the final score. Most of the language work uses **GPT-4.1-mini** |
| Pixtral "with custom fine-tuning" | Off-the-shelf `pixtral-12b-2409` through the Mistral API, with no fine-tuning |
| React 18.2 + TypeScript 4.9 frontend, WebRTC meetings | Next.js 15 + React 19 + TypeScript. Video interviews use **Jitsi Meet** rooms (Jitsi runs on WebRTC). Pantheon creates the link; it does not implement WebRTC itself |
| CV agent "trained on hiring outcomes" | No training. Pinecone similarity plus a GPT pick from the top 3 |
| Real-time proctoring with gaze, audio and micro-expressions | One frame every 2 s: YOLO for people and phones, plus MediaPipe head direction. No audio analysis. The head direction is computed but not used in the summary |
| "Multi-attribute decision making" with learned weights | A fixed weighted average, explained in 5.5 |
| 87.4% accuracy, 97.9% detection, 35.2% faster, 500 profiles, 200 sessions | These numbers come from the thesis. The repo has no evaluation data or script to reproduce them |

**How to talk about it honestly:** say *"I designed and built a multi-agent hiring prototype"* and describe the real pipeline. If asked about the thesis numbers, say they come from the team's evaluation and that the public repo does not include the evaluation harness. Avoid claiming reinforcement learning or fine-tuning unless you can point to the code.

---

## 11. Limitations and what to build next

**Current limitations**
- The API has no login. Run it on localhost or behind a gateway that adds authentication.
- Emotion recognition is noisy and can be biased across faces and cultures. Use it as a hint for a human reviewer, never as a verdict.
- The heavy models run inside the web server. One machine handles a few users at a time.
- The frontend's Supabase project is gone, so it needs a new project, the schema and seed data.
- Most model providers need new access (checked 27 December 2026): the OpenAI key is rejected (401), the Mistral account has no paid plan (402), the Llama model is not available through Together (404), and the old `.env` has no ElevenLabs key. The Pinecone key still works.

**Highest-value next steps**
1. **An evaluation script:** a small labelled set of jobs, CVs and answers, with code that measures CV-pick accuracy and grading agreement. This turns the thesis numbers into something reproducible.
2. **Swap in one LLM provider** (or a local model through Ollama) so the whole system runs on a single key.
3. **A Docker image** with the models pre-downloaded, so anyone can start it with one command.
4. **Hybrid search** (keywords plus meaning) and a reranker for CV matching.
5. **Tracing and observability** (LangSmith or Langfuse) to show every LLM call, its cost and its latency.
6. **Use the head-direction signal** in the proctor summary, and add audio checks for a second voice.
7. **Authentication and audit logs** on the API before any real candidate data goes in.

---

## 12. Explaining Pantheon in an interview

**30-second version:**
> "Pantheon is a multi-agent hiring system I built for my graduation project. Each step of technical hiring is its own FastAPI agent:
> - CV matching with Pinecone semantic search and GPT
> - exam generation with agentic RAG, where the LLM plans filtered searches over a question bank
> - exam proctoring with YOLOv8 and MediaPipe
> - interview analysis with Whisper, DeepFace and Pixtral
> - a final explainable score from a transparent weighted formula
>
> The LLM explains the score but can't change it. A LangGraph chatbot lets recruiters run the whole flow by chat."

**Questions you may get, and short answers:**

- *Why agents instead of one big prompt?* Each step needs different tools: vision models, a vector database, speech-to-text. Small agents can be tested, replaced and scaled one at a time.
- *What is RAG, and why use it for exams?* Retrieval-augmented generation means you search stored questions first, then use them. Questions from a reviewed bank are more reliable than questions an LLM invents on the spot.
- *How do you stop the LLM from making the hiring decision?* The decision comes from a fixed formula with unit tests. The LLM only writes the explanation, and the system still works if the LLM is down.
- *What is a vector database?* It stores the meaning of texts as lists of numbers (embeddings) and finds the closest match. A search for "Python backend" can then find a CV that only says "Django".
- *How does proctoring work?* It samples one frame every 2 seconds. YOLOv8 counts people and finds phones, and MediaPipe estimates where the head is facing. It reports suspicious frames to a human; it doesn't accuse anyone automatically.
- *What would you improve?* An evaluation set to measure accuracy, one LLM provider, Docker, authentication, and better proctoring signals (section 11).
