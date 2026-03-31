"""
ALD/CVD Precursors Extraction & Enrichment Pipeline
===================================================
Personal project demonstrating Data Engineering and AI skills applied to chemistry.
"""

import os
import re
import json
from tqdm import tqdm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ====================== CHEMISTRY ======================
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger
RDLogger.logger().setLevel(RDLogger.ERROR)

# ====================== PDF & LLM ======================
from PyPDF2 import PdfReader
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# ====================== MACHINE LEARNING ======================
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ====================== CONFIGURATION ======================
PDF_FOLDER = "pdfs_ald"
RESULTS_FOLDER = "results"
DATA_PATH = r"C:\Users\mousd\Downloads\archive2\physical_chemical_properties_of_organic_substances.csv"

# Create results folder if it doesn't exist
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# List of metals targeted for organometallic filtering
METALS = {'Ti', 'Zr', 'Hf', 'Al', 'Ga', 'In', 'Sn', 'Ge', 'Sb', 'Bi',
          'Zn', 'Cu', 'Ni', 'Fe', 'Co', 'Mn', 'Li', 'B', 'Si'}

# ====================== OLLAMA SETUP ======================
llm = ChatOllama(
    model="gemma3:4b",
    temperature=0.0,
    format="json",
    num_ctx=8192
)

# ====================== SYSTEM PROMPT ======================
SYSTEM_PROMPT = """You are an expert chemist specialized in ALD/CVD organometallic precursors.
Extract ONLY molecules and their REAL physico-chemical properties explicitly present in the text.

Only extract the following properties:
- boiling_point, melting_point, density, vapor_pressure, 
  decomposition_temperature, flash_point.

Return ONLY valid JSON using this structure:
{
  "molecules": [
    {
      "molecule_name": "TDMAT",
      "chemical_formula": "C8H24N4Ti",
      "properties": {
        "boiling_point": {"value": 50, "unit": "°C"}
      }
    }
  ]
}

STRICT RULES: 
- Extract only explicitly written values.
- Never guess or infer values.
- Ignore safety, hazard, CAS numbers and handling information."""

prompt_template = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "PDF: {pdf_name}\nPage: {page_number}\nText:\n{text}")
])

chain = prompt_template | llm


# ====================== UTILITY FUNCTIONS ======================
def has_metal(smiles):
    """Check if a SMILES string contains any target metal."""
    if pd.isna(smiles) or not isinstance(smiles, str) or not smiles.strip():
        return False
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return False
    try:
        Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    except:
        pass
    atoms = {atom.GetSymbol() for atom in mol.GetAtoms()}
    return bool(atoms & METALS)


def pdf_to_pages(pdf_path: str):
    """Extract text from each page of a PDF file."""
    reader = PdfReader(pdf_path)
    return [{"page_number": i+1, "text": page.extract_text() or ""} 
            for i, page in enumerate(reader.pages)]


def extract_with_ollama(pages, pdf_name: str):
    """Extract molecules and properties from PDF pages using Ollama."""
    all_molecules = []
    for page in tqdm(pages, desc=f"Extracting {pdf_name}", leave=False):
        page_number = page["page_number"]
        text = page["text"].strip()
        
        if len(text) < 100:
            continue
        text = text[:6500]  # Limit context size
        
        try:
            response = chain.invoke({
                "pdf_name": pdf_name,
                "page_number": page_number,
                "text": text
            })
            
            raw = response.content.strip()
            raw = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw).strip()
            data = json.loads(raw)
            
            for item in data.get("molecules", []):
                if not isinstance(item, dict) or not item.get("molecule_name"):
                    continue
                    
                name = str(item.get("molecule_name")).strip()
                # Filter obvious non-molecules
                if len(name) > 80 or any(x in name.lower() for x in ["substance", "liquid"]):
                    continue
                
                props = item.get("properties", {})
                clean_props = {}
                valid_props = {'melting_point', 'boiling_point', 'density', 
                             'vapor_pressure', 'decomposition_temperature', 'flash_point'}
                
                for k, v in props.items():
                    if k not in valid_props:
                        continue
                    if isinstance(v, dict):
                        value = v.get("value")
                        if value not in [None, "Not available", "N/A", "", "null"]:
                            clean_props[k] = {"value": value, "unit": v.get("unit")}
                
                all_molecules.append({
                    "molecule_name": name,
                    "chemical_formula": item.get("chemical_formula"),
                    "properties": clean_props,
                    "source_document": pdf_name,
                    "page": page_number
                })
        except Exception as e:
            print(f"✗ Page {page_number} error: {type(e).__name__}")
    return all_molecules


def merge_molecules(all_molecules):
    """Merge extracted molecules and remove duplicates."""
    merged = {}
    for mol in all_molecules:
        key = mol["molecule_name"].lower().strip()
        if not key:
            continue
        if key not in merged:
            merged[key] = {
                "molecule_name": mol["molecule_name"],
                "chemical_formula": mol.get("chemical_formula"),
                "properties": mol.get("properties", {}),
                "sources": [mol["source_document"]],
                "pages": [mol["page"]]
            }
        else:
            if not merged[key]["chemical_formula"] and mol.get("chemical_formula"):
                merged[key]["chemical_formula"] = mol.get("chemical_formula")
            merged[key]["properties"].update(mol.get("properties", {}))
            merged[key]["sources"].append(mol["source_document"])
            merged[key]["pages"].append(mol["page"])
    
    results = []
    for mol in merged.values():
        mol["sources"] = list(set(mol["sources"]))
        mol["pages"] = sorted(set(mol["pages"]))
        mol["properties"] = {k: v for k, v in mol["properties"].items() if v}
        results.append(mol)
    return results


# ====================== MAIN ======================
if __name__ == "__main__":
    print("=== ALD/CVD Precursors Extraction Pipeline ===\n")
    
    # 1. Load and filter dataset
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset loaded: {df.shape[0]} rows")
    
    df['has_metal'] = df['smiles'].apply(has_metal)
    df_metals = df[df['has_metal']].copy()
    print(f"→ {len(df_metals)} organometallic molecules detected")
    
    # 2. Extract from PDFs
    merged_results = []
    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.lower().endswith(".pdf")]
    
    for pdf_file in tqdm(pdf_files, desc="Processing PDFs"):
        pdf_path = os.path.join(PDF_FOLDER, pdf_file)
        print(f"\n📄 Processing: {pdf_file}")
        
        pages = pdf_to_pages(pdf_path)
        molecules = extract_with_ollama(pages, pdf_file)
        merged_results.extend(molecules)
    
    results = merge_molecules(merged_results)
    print(f"\n✅ Extraction completed: {len(results)} unique molecules")
    
    # Save intermediate results
    with open(os.path.join(RESULTS_FOLDER, "dataset_molecules.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # 3. Final Merge with 275 molecules
    df_extracted = pd.json_normalize(results)
    df_metals['name_lower'] = df_metals['name'].astype(str).str.lower().str.strip()
    df_extracted['name_lower'] = df_extracted['molecule_name'].astype(str).str.lower().str.strip()
    
    df_final = pd.merge(
        df_metals,
        df_extracted[['name_lower', 'chemical_formula', 'properties', 'sources', 'pages']],
        on='name_lower',
        how='left'
    )
    df_final = df_final.drop(columns=['name_lower'], errors='ignore')
    
    print(f"\n🎯 Final merge completed!")
    print(f"Total molecules: {len(df_final)}")
    print(f"Enriched molecules: {df_final['properties'].notna().sum()}")
    
    # Save final results
    df_final.to_csv(os.path.join(RESULTS_FOLDER, "df_final_merged.csv"), index=False)
    df_final.to_json(os.path.join(RESULTS_FOLDER, "df_final_merged.json"), 
                     orient="records", indent=2, force_ascii=False)
    
    # 4. Optional: PCA Visualization
    print("\nPerforming PCA visualization...")
    features = ['molecular_weight', 'melting_point_K', 'boiling_point_K',
                'rdkit_MolWt', 'rdkit_LogP', 'rdkit_TPSA']
    df_clean = df[features].dropna().copy()
    
    X_scaled = StandardScaler().fit_transform(df_clean)
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)
    
    plt.figure(figsize=(8, 6))
    plt.scatter(components[:, 0], components[:, 1], alpha=0.7)
    plt.title("PCA of Organometallic Molecules")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_FOLDER, "pca_organometallics.png"))
    plt.show()
    
    print(f"\nPipeline finished successfully! Results saved in '{RESULTS_FOLDER}' folder.")
