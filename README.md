# VisionCheck AI — Nova Minds (Track 2)

A starter prototype for evaluating visual understanding on controlled synthetic retail-shelf images.

## What it does
1. Generates synthetic shelf images locally (no image-generation API needed).
2. Creates questions and independently recorded ground-truth answers from the scene layout.
3. Lets you inspect the dataset and run a multimodal model against the image/question pairs.
4. Compares model answers with reference answers and reports exact-match accuracy.

## Important scope note
This is a prototype, not a complete benchmark. The current task family tests:
- counting products by colour,
- identifying an empty shelf row,
- detecting a deliberately misplaced product.

The image generator records the scene layout before rendering. The answer key is computed from that structured layout, not from the evaluated model. For a stronger submission, add human spot-checks and more varied scenes/questions, and report limitations.

## Setup (Windows)
Install Python 3.11 or newer from https://www.python.org/downloads/ and select **Add Python to PATH**.
Install Git from https://git-scm.com/downloads (optional for the first run).

Open PowerShell in this folder and run:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run:
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

## Optional model API access
The app supports either OpenAI or Gemini when an API key is provided. Keep keys in environment variables; never paste keys into source files or commit them.

PowerShell examples (key remains in the current terminal session):
```powershell
$env:OPENAI_API_KEY="your-key"
# or
$env:GEMINI_API_KEY="your-key"
```

Then restart Streamlit. The app offers model evaluation in the sidebar. Model names and API availability can change; verify the selected model is enabled for your account.

## Dataset format
Each generated sample has:
- `image`: relative PNG path
- `scene`: structured scene metadata
- `tasks`: questions and reference answers
- `answer_source`: explanation of how the answer was derived

## Validation plan
- Check every generated answer against the stored scene metadata.
- Manually inspect a sample of images and questions.
- Test edge cases: zero items of a colour, multiple empty rows, no misplaced item.
- Evaluate multiple models on the same frozen dataset.
- Keep model outputs and raw errors for reproducibility.

## Team split
- Designer/product lead: user flow, dashboard review, question quality, visual QA, presentation.
- Technical teammate: Python setup, generator, API integration, tests, debugging.
Both members should review the ground-truth logic and evaluation methodology.
