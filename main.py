import os
import json
import pandas as pd
from dotenv import load_dotenv
from firecrawl import FirecrawlApp
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# -----------------------------
# LOAD ENV VARIABLES
# -----------------------------

load_dotenv()

FIRECRAWL_API = os.getenv("FIRECRAWL_API_KEY")
GEMINI_API = os.getenv("GEMINI_API_KEY")

BESTSELLER_URL = "https://www.amazon.com/Best-Sellers-Kindle-Store-Paranormal-Romance/zgbs/digital-text/6190491011"

# -----------------------------
# INITIALIZE SERVICES
# -----------------------------

firecrawl = FirecrawlApp(api_key=FIRECRAWL_API)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API,
    temperature=0
)

# -----------------------------
# JSON CLEANER
# -----------------------------

def clean_json(text):
    text = text.replace("```json", "").replace("```", "").strip()
    return json.loads(text)

# -----------------------------
# STEP 1 — FETCH BESTSELLER PAGE
# -----------------------------

print("Fetching bestseller page...")

page = firecrawl.scrape(
    BESTSELLER_URL,
    formats=["markdown"]
)

page_text = page.markdown

# -----------------------------
# STEP 2 — EXTRACT BOOK LIST
# -----------------------------

print("Extracting books...")

books_prompt = PromptTemplate(
    input_variables=["page"],
    template="""
Extract book data from this Amazon Kindle bestseller page.

Return JSON list with fields:

rank
title
author
rating
reviews
price
url

Rules:
rating numeric
reviews numeric
price numeric
Return ONLY JSON.

Page:
{page}
"""
)

prompt = books_prompt.format(page=page_text)

response = llm.invoke(prompt)

books = clean_json(response.content)

print("Books found:", len(books))

# limit to top 20 for assignment
books = books[:20]

# -----------------------------
# STEP 3 — FETCH ALL BOOK PAGES
# -----------------------------

print("Fetching book pages...")

book_pages = []

for book in books:

    url = book.get("url")

    if not url:
        continue

    print("Scraping:", url)

    page = firecrawl.scrape(
        url,
        formats=["markdown"]
    )

    book_pages.append({
        "url": url,
        "content": page.markdown
    })

# -----------------------------
# STEP 4 — EXTRACT DETAILS IN ONE LLM CALL
# -----------------------------

print("Extracting book details...")

details_prompt = PromptTemplate(
    input_variables=["pages"],
    template="""
For each book page below extract:

description
publisher
publication_date

Return JSON list matching the same order.

Rules:
If missing leave blank
Date format: YYYY-MM-DD

Pages:
{pages}
"""
)

combined_pages = json.dumps(book_pages)

prompt = details_prompt.format(pages=combined_pages)

response = llm.invoke(prompt)

details = clean_json(response.content)

# -----------------------------
# MERGE DATA
# -----------------------------

for i in range(len(books)):
    if i < len(details):
        books[i].update(details[i])

# -----------------------------
# DATA CLEANING
# -----------------------------

df = pd.DataFrame(books)

df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["reviews"] = pd.to_numeric(df["reviews"], errors="coerce")

df["price"] = (
    df["price"]
    .astype(str)
    .str.replace("$", "", regex=False)
)

df["price"] = pd.to_numeric(df["price"], errors="coerce")

df["publication_date"] = pd.to_datetime(
    df["publication_date"],
    errors="coerce"
)

df = df.fillna("")

# clean tracking params
def clean_url(url):
    if "/ref=" in url:
        return url.split("/ref=")[0]
    return url

df["url"] = df["url"].apply(clean_url)

# -----------------------------
# SAVE DATASET
# -----------------------------

df.to_csv("kindle_paranormal_romance.csv", index=False)

print("\nDataset saved successfully!\n")

print(df.head())