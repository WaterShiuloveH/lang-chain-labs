# Academic Content Summarization Project

This project is designed to help you learn LangChain by building a tool that ingests academic papers and extracts the most important ideas.

## Project Goal

- Summarize academic content
- Extract the main idea, key findings, and conclusion

## Supported Inputs

- Start with PDF
- Optionally add text / HTML later

## 10-Step Implementation Checklist

1. Define the goal
   - Summarize academic content
   - Extract the main idea, key findings, and conclusion

2. Choose supported inputs
   - Start with PDF
   - Optionally add text / HTML later

3. Set up environment
   - Create a Python virtual environment
   - Install:
     - `langchain`

- `langchain-openai`

4. Configure API access
   - Set `OPENAI_API_KEY`
   - Add validation for missing credentials

5. Build ingestion
   - Upload the file
   - Parse the document text
   - Split the content into chunks

6. Create embeddings
   - Embed the text chunks
   - Store embeddings in a vector database such as `Chroma` or `FAISS`

7. Add retrieval
   - Query the vector store
   - Return the most relevant chunks for the paper

8. Build the summarization chain
   - Use prompt templates
   - Generate:
     - core idea
     - results summary
     - implications / conclusion

9. Add robustness
   - Handle parse errors and unsupported formats
   - Validate empty uploads
   - Catch model/API failures

10. Test and refine

- Run with real academic papers
- Compare output to the abstract
- Improve chunking, prompts, and retrieval

## Notes

- This project is a practical introduction to LangChain concepts: ingestion, embeddings, retrieval, and summarization.
- The first version should focus on one paper at a time and produce a clean academic-style summary.

## Usage

1. Create and activate a Python virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Provide your credentials and PDF path:
   - either with environment variables:
     ```bash
     export OPENAI_API_KEY="your_api_key"
     export PDF_PATH="/path/to/your/paper.pdf"
     ```
   - or with a `.env` file:
     ```bash
     cp .env.example .env
     # then edit .env with your values
     ```

4. Run the script:

   ```bash
   python main.py --pdf-path "/path/to/your/paper.pdf"
   ```

5. Optional flags:
   - `--openai-api-key` to pass the key directly
   - `--persist-dir` to change the Chroma store directory
   - `--chunk-size` and `--chunk-overlap` to tune document splitting
