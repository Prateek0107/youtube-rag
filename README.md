
<img width="1919" height="999" alt="image" src="https://github.com/user-attachments/assets/24152da3-118a-490a-9c53-cbd8ce98a94e" />





# YouTube RAG Chat

A Streamlit application that enables question-answering on YouTube video content using Retrieval Augmented Generation (RAG).

## Features

- **OpenAI Embeddings**: Cached FAISS vector store per video
- **Automatic Transcript Extraction**: Uses YouTube Transcript API
- **Smart Chunking**: RecursiveCharacterTextSplitter with 1200 token chunks
- **Modern UI**: Clean, professional interface with newest-first response ordering
- **Source Attribution**: View relevant transcript chunks for each answer

## Setup

1. **Create Virtual Environment**

   ```bash
   python -m venv .venv
   source .venv/Scripts/activate  # Git Bash
   # OR
   .venv\Scripts\activate.bat     # CMD
   # OR
   .venv\Scripts\Activate.ps1     # PowerShell
   ```

2. **Install Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure OpenAI API Key**

   Create a `.env` file:

   ```
   OPENAI_API_KEY=your_api_key_here
   ```

## Usage

```bash
streamlit run streamlit_app.py
```

1. Paste any YouTube URL or video ID
2. Click **Start** to build the index (cached for reuse)
3. Ask questions about the video content
4. View responses with source chunks

## Tech Stack

- **Streamlit**: Web interface
- **LangChain**: RAG pipeline
- **FAISS**: Vector similarity search
- **OpenAI**: Embeddings (text-embedding-3-small) & LLM (gpt-4o-mini)
- **YouTube Transcript API**: Transcript extraction

## Notes

- First index build may take 30-60 seconds depending on video length
- Cached indices stored in `data/` folder (auto-created)
- Requires English captions on YouTube videos
