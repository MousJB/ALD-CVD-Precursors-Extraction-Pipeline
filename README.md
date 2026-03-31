# ALD-CVD-Precursors-Extraction-Pipeline
End-to-end data engineering pipeline for extracting physico-chemical properties of ALD/CVD organometallic precursors from unstructured PDF datasheets using RDKit, Ollama (LLM) and Pandas.

---

## 🎯 Project Overview

This personal project aims to automatically collect, clean, and structure critical data on ALD/CVD (Atomic Layer Deposition / Chemical Vapor Deposition) precursors — a key topic in semiconductor materials research.

The pipeline extracts physical properties (boiling point, melting point, density, vapor pressure, etc.) from supplier PDFs and enriches a large Kaggle dataset of organic substances, filtering **275 organometallic molecules**.

This project directly aligns with real industrial needs in materials informatics and demonstrates strong skills in **unstructured data processing**, **LLM usage**, and **chemoinformatics**.

## ✨ Key Features

- **PDF Parsing**: Text extraction from datasheets using PyPDF2
- **Intelligent Molecule Filtering**: Detection of 275 organometallic compounds (Ti, Zr, Hf, Al, etc.) using **RDKit**
- **LLM-powered Extraction**: Local LLM (Ollama + gemma3:4b) for structured property extraction with strict prompting
- **Data Cleaning & Merging**: Robust normalization and merging logic with Pandas
- **Chemoinformatics**: RDKit descriptors + PCA visualization
- **Ready for production**: Prepared for SQLite database + vector search (FAISS)

## 🛠 Technologies Used

- **Python**
- **RDKit** (molecular filtering & descriptors)
- **Ollama + gemma3:4b** (local LLM)
- **Pandas & NumPy** (data processing)
- **PyPDF2** (PDF parsing)
- **LangChain** (prompt templating)
- **scikit-learn** (PCA)
- **FAISS** (planned vector database)

## 📊 Results So Far

- Successfully filtered **275 organometallic molecules** from a 100k+ row Kaggle dataset
- Built a modular extraction pipeline capable of processing multiple PDF datasheets
- Implemented strict cleaning to reduce hallucinations from LLM
- Created enriched dataset ready for database storage and semantic search

## 📁 Project Structure
ALD-CVD-Precursor-Pipeline/
├── data/                      # Kaggle dataset + outputs
├── pdfs_ald/                  # Supplier datasheets
├── notebooks/                 # Exploration notebooks
├── src/
│   ├── extraction.py
│   ├── processing.py
│   └── utils.py
├── results/
│   ├── df_final_merged.csv
│   └── molecules_enriched.json
├── README.md
└── main.py
text## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the pipeline
python main.py
🎓 Purpose
This project was developed as a portfolio piece for a VIE Data Engineer position at Air Liquide Laboratories (Yokosuka, Japan) in the Performance Materials group. It demonstrates practical skills in:

Processing unstructured scientific documents
Applying LLMs in domain-specific contexts
Building reproducible data engineering pipelines
Working at the intersection of AI and chemistry
