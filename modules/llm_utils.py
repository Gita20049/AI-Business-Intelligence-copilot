"""
llm_utils.py
Thin wrapper around the Gemini API used across the app for:
- natural language -> SQL (DuckDB dialect)
- dataset summaries
- KPI narrative explanations
- RAG answer generation
"""

import os
import json
import google.generativeai as genai


def configure_gemini(api_key: str, model_name: str = "gemini-2.0-flash"):
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name)


def nl_to_sql(model, question: str, table_name: str, schema_str: str) -> str:
    """Convert a natural language question into a DuckDB SQL query."""
    prompt = f"""You are a data analyst. Convert the user's question into a single
valid DuckDB SQL query against a table named "{table_name}".

Table schema (column: dtype):
{schema_str}

Rules:
- Return ONLY the SQL query, no explanation, no markdown fences.
- Use only columns that exist in the schema.
- If the question cannot be answered with the given columns, return:
  SELECT 'Question cannot be answered with available columns' AS message;

Question: {question}
SQL:"""
    response = model.generate_content(prompt)
    sql = response.text.strip()
    sql = sql.replace("```sql", "").replace("```", "").strip()
    return sql


def explain_result(model, question: str, result_preview: str) -> str:
    """Turn a raw query result into a short plain-English explanation."""
    prompt = f"""A user asked this business question: "{question}"

The query result (first rows) is:
{result_preview}

In 2-4 sentences, explain what this result means in plain business language.
Do not repeat raw numbers verbatim beyond what's needed; focus on the insight."""
    return model.generate_content(prompt).text.strip()


def summarize_dataset(model, profile_str: str) -> str:
    """Generate an executive summary of the uploaded dataset."""
    prompt = f"""You are a business intelligence analyst. Below is a statistical
profile of a dataset (columns, types, missing values, basic stats).

{profile_str}

Write a concise executive summary (5-7 bullet points) covering:
- what the dataset appears to represent
- notable patterns, outliers, or data quality issues
- 2-3 suggested business questions worth exploring next"""
    return model.generate_content(prompt).text.strip()


def explain_kpi(model, kpi_name: str, stats_str: str) -> str:
    """Explain a KPI's trend/behavior using pre-computed stats."""
    prompt = f"""Explain the KPI "{kpi_name}" to a business stakeholder using
the statistics below. Mention trend direction, volatility, and any notable
change. Keep it under 120 words, no jargon.

Stats:
{stats_str}"""
    return model.generate_content(prompt).text.strip()


def rag_answer(model, question: str, context_chunks: list[str]) -> str:
    """Answer a question using retrieved document chunks (RAG)."""
    context = "\n\n---\n\n".join(context_chunks)
    prompt = f"""Answer the question using ONLY the context below. If the answer
isn't in the context, say you don't have enough information in the document.

Context:
{context}

Question: {question}
Answer:"""
    return model.generate_content(prompt).text.strip()