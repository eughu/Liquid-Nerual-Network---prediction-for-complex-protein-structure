"""
PDB Data Downloader for Supercomplex Structures

This script downloads supercomplex structures from the Protein Data Bank (PDB).
It uses the RCSB PDB API to search for and download structures based on specific criteria.
"""

import requests
import json
import os
import sys

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Bio.PDB import PDBList

def search_supercomplexes():
    """
    Search for supercomplex structures in the PDB using the RCSB API.
    This function searches for structures with high molecular weight and multiple chains,
    which are characteristic of supercomplexes.
    """
    # Search query for supercomplexes
    # This is a simplified example - in practice, you might want to refine the search criteria
    search_query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "struct.title",
                        "operator": "contains_words",
                        "value": "supercomplex"
                    }
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_struct_symmetry.symbol",
                        "operator": "exists",
                        "negation": False
                    }
                }
            ]
        },
        "request_options": {
            "return_all_hits": True
        },
        "request_info": {
            "query_id": "supercomplex"
        }
    }
    
    # Send search request to RCSB PDB API
    url = "https://search.rcsb.org/rcsbsearch/v2/query?json=" + json.dumps(search_query)
    response = requests.get(url)
    
    if response.status_code == 200:
        data = response.json()
        return [entry["identifier"] for entry in data["result_set"]]
    else:
        print(f"Error searching PDB: {response.status_code}")
        return []

def download_pdb_files(pdb_ids, download_dir="data/pdb_files"):
    """
    Download PDB files for the given PDB IDs.
    
    Args:
        pdb_ids (list): List of PDB IDs to download
        download_dir (str): Directory to save downloaded files
    """
    # Create download directory if it doesn't exist
    os.makedirs(download_dir, exist_ok=True)
    
    # Initialize PDBList
    pdb_list = PDBList()
    
    # Download each PDB file
    for pdb_id in pdb_ids:
        try:
            pdb_list.retrieve_pdb_file(pdb_id, pdir=download_dir, file_format="pdb")
            print(f"Downloaded {pdb_id}")
        except Exception as e:
            print(f"Error downloading {pdb_id}: {e}")

def main():
    """
    Main function to search for and download supercomplex structures.
    """
    print("Searching for supercomplex structures in PDB...")
    pdb_ids = search_supercomplexes()
    
    if pdb_ids:
        print(f"Found {len(pdb_ids)} supercomplex structures.")
        print("Downloading PDB files...")
        download_pdb_files(pdb_ids)
        print("Download complete.")
    else:
        print("No supercomplex structures found.")

if __name__ == "__main__":
    main()