# PyMentor - Setup and Execution Guide

This guide takes you from a fresh clone to a running application in about 20 minutes.

## Prerequisites

- Python 3.10 or newer (3.12 recommended)
- A Google account (for Gemini API and Firebase)
- An internet connection (for one-time model download and cloud APIs)
- About 500 MB of free disk space

## Project layout

```
pymentor/
├── backend/                  FastAPI server
│   ├── main.py              API routes
│   ├── config.py            environment config loader
│   ├── retrieval.py         hybrid BM25 + dense retrieval
│   ├── gemini_client.py     Gemini API wrapper (reranking, hints, answers)
│   ├── judge0_client.py     code execution sandbox client
│   ├── misconceptions.py    taxonomy and AST detector
│   ├── database.py          Firestore operations
│   ├── requirements.txt
│   └── .env.example         copy this to .env and fill in
├── frontend/                 Vue.js single-page app
│   ├── index.html
│   ├── app.js
│   └── styles.css
├── knowledge_base/           drop PDFs and .txt files here
│   └── python_and_ml_basics.txt    (starter content)
└── .gitignore
```

## Step 1 - Get a Gemini API key

1. Go to https://aistudio.google.com/apikey
2. Sign in with your Google account
3. Click "Create API key"
4. Select a project (or let it create a new one)
5. Copy the key - you will paste it into `.env` shortly

The free tier allows thousands of requests per day. That is more than enough for a class demo.

## Step 2 - Set up Firebase Firestore

1. Go to https://console.firebase.google.com/
2. Click "Add project" and give it any name (for example "pymentor")
3. Skip Google Analytics (not needed)
4. Once the project is created, click "Build" > "Firestore Database" in the left sidebar
5. Click "Create database"
6. Choose "Start in production mode"
7. Pick a region close to you (for example `nam5 (United States)` or `asia-south1 (Mumbai)`)
8. Click "Create"

Now get the Admin SDK credentials:

9. Click the gear icon next to "Project Overview" and choose "Project settings"
10. Go to the "Service accounts" tab
11. Click "Generate new private key" - a JSON file will download
12. Rename that file to `firebase_credentials.json` and put it in the `backend/` folder
13. Do NOT commit this file - it is already in `.gitignore`

Set up Firestore security rules so the Admin SDK (your backend) can read and write:

14. Back in Firestore, click the "Rules" tab
15. Replace the rules with:

```
rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {
    match /{document=**} {
      allow read, write: if false;
    }
  }
}
```

This blocks all client-side access. Only your backend, using the Admin SDK, will read or write - which is what you want.

16. Click "Publish"

## Step 3 - Install Python dependencies

Open a terminal in the project root.

```bash
cd backend
python -m venv venv
```

Activate the virtual environment:

- Windows: `venv\Scripts\activate`
- macOS or Linux: `source venv/bin/activate`

Install packages:

```bash
pip install -r requirements.txt
```

The first install takes a few minutes because `sentence-transformers` and `faiss-cpu` are medium-sized downloads. On an 8 GB laptop this is fine.

## Step 4 - Configure environment variables

From the `backend/` folder:

```bash
cp .env.example .env      # macOS or Linux
copy .env.example .env    # Windows
```

Open `.env` in a text editor and fill in:

```
GEMINI_API_KEY=paste_your_key_from_step_1_here
FIREBASE_CREDENTIALS_PATH=firebase_credentials.json
JUDGE0_URL=https://ce.judge0.com
JWT_SECRET=any_long_random_string_you_pick
KNOWLEDGE_BASE_PATH=../knowledge_base
```

For `JWT_SECRET`, any random string works. Example: `mysecret_aml3503_pymentor_xyz_2026`.

## Step 5 - Add your PDFs to the knowledge base

Drop any Python or ML documentation PDFs into `knowledge_base/`. Good free sources:

- Python 3 Library Reference: https://docs.python.org/3/download.html (the A4 PDF is ideal)
- pandas user guide: https://pandas.pydata.org/pandas-docs/stable/pandas.pdf
- scikit-learn user guide: https://scikit-learn.org/stable/_downloads/scikit-learn-docs.pdf

Plain `.txt` files also work. The sample `python_and_ml_basics.txt` is already there so you can test the system even with no PDFs.

## Step 6 - Start the backend

From the `backend/` folder with the virtual environment activated:

```bash
python -m uvicorn main:app --reload --port 8000
```

First startup:
- Firebase connects (you will see `[firebase] connected`)
- The embedding model downloads (~90 MB, one time only)
- PDFs are chunked and indexed

You will see output ending with:

```
[retrieval] Ready. <N> chunks indexed.
[startup] ready.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

Leave this terminal running. The backend is live.

## Step 7 - Open the app

Open your browser to:

```
http://localhost:8000/
```

The FastAPI server also serves the frontend from the `frontend/` folder, so you do not need a separate web server.

## Step 8 - First login and test flow

1. Click "Register", enter any email and a password (at least 6 characters)
2. You are now logged in - the chat view opens

Test each feature:

**Chat:** Ask "What does range(n) produce in Python?" You should get a grounded answer with a "Sources" line underneath citing the documentation.

**Code Tutor:** Click "Code Tutor" in the top nav. The editor has a pre-filled off-by-one bug. Click "Run and diagnose". You should see:
- stderr with a real `IndexError` from Judge0
- A yellow "Detected" card saying "Off-by-one in range bounds"
- A blue Socratic hint card asking a leading question

Click "I need more help" to walk through the hint ladder: nudge -> hint -> partial -> solution.

Click "Give me a practice problem" to generate a targeted exercise. The reference solution gets executed in Judge0 before the problem is shown - if the tag "validated" appears, it ran successfully.

**Profile:** Click "Profile" in the top nav. You should see your detected misconceptions with a running count, persisted in Firestore.












