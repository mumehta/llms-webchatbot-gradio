# WebChatbot Gradio

A personal website chatbot built with **Gradio**, **OpenAI**, and a **Gemini-based evaluation step**.

This project is designed to answer questions about **Munish Mehta's** background, skills, and experience by using information from a short summary file and a LinkedIn profile PDF.

---

## 🎯 What this project aims to achieve

This project is intended to:

1. **Create a personal AI website assistant**  
   Provide visitors with a conversational way to learn about the profile, experience, and technical background of the person behind the website.

2. **Answer career-related questions accurately**  
   Use structured profile context from `me/summary.txt` and `me/linkedin.pdf` to respond to questions about work history, projects, skills, and achievements.

3. **Maintain a professional tone**  
   Ensure responses sound polished, engaging, and suitable for potential employers, clients, or collaborators.

4. **Improve response quality through evaluation**  
   Generate an answer with OpenAI, then review that answer with a second model to decide whether it is acceptable or should be improved.

5. **Provide an interactive chat UI**  
   Expose the chatbot through a simple Gradio web interface for quick local testing and demos.

---

## ⚙️ How it works

The application follows this flow:

- Load profile information from local files
- Build a system prompt that represents the website owner
- Accept a user question through the Gradio chat interface
- Generate a reply using `gpt-4o-mini`
- Evaluate the reply using Gemini (`gemini-2.0-flash` / `gemini-flash-latest`)
- Retry the answer if the evaluator rejects it
- Return the final response to the user

---

## 🧰 Tech stack

- **Python**
- **Gradio** for the web chat UI
- **OpenAI SDK** for LLM access
- **Gemini via OpenAI-compatible API** for response evaluation
- **PyPDF2** for reading LinkedIn profile content from PDF
- **python-dotenv** for environment variable loading

---

## 📁 Project structure

```text
webchathbot-gradio/
├── main.py              # Script version of the chatbot app
├── webchatbot.ipynb     # Notebook version for experimentation
├── pyproject.toml       # Project dependencies and metadata
├── README.md            # Project documentation
└── me/
    └── summary.txt      # Personal profile summary used as chatbot context
```

---

## 🚀 Setup

### 1. Install dependencies

Use your preferred environment manager, then install the project dependencies.

### 2. Create a `.env` file

Add the required keys:

```env
OPENAI_API_KEY=your_openai_key
GOOGLE_API_KEY=your_google_key
```

### 3. Add profile files

Make sure these exist:

- `me/summary.txt`
- `me/linkedin.pdf`

---

## ▶️ Run the project

### Script mode

```bash
python main.py
```

### Notebook mode

Open `webchatbot.ipynb` and run the cells in order.

---

## ✅ Use cases

This project is useful for:

- a **personal portfolio website chatbot**
- an **AI-powered profile assistant**
- experimenting with **LLM self-evaluation / response review loops**
- demos showing how to combine **Gradio + OpenAI + Gemini** in one app

---

## 💡 Future improvements

Possible next steps:

- add better grounding / retrieval for factual accuracy
- support multiple profile sources
- improve chat memory handling
- add deployment instructions
- log evaluation decisions for debugging and tuning
