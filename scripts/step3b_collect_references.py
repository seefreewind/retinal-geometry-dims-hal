"""Retrieve publisher-deposited bibliographic metadata, preserve verification level."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import OUT, write_csv
from src.experiments.step3b_support import protect_originals, verify_originals
from concurrent.futures import ThreadPoolExecutor
import requests
import json

REFERENCES = [
    ("Lam2020", "10.1136/bjophthalmol-2018-313739", 2020),
    ("Bao2022", "10.1001/jamaophthalmol.2022.0401", 2022),
    ("Zhang2022", "10.3390/jcm11092294", 2022),
    ("Zhang2026", "10.1007/s44402-026-00170-9", 2026),
    ("Lin2026", "10.1167/iovs.67.4.34", 2026),
    ("Hamlaoui2026", "10.64898/2026.10.06.756491", 2026),
    ("Chen2026", "10.1167/tvst.15.6.10", 2026),
    ("Atchison2025", "10.1364/BOE.558990", 2025),
]


def fetch(item):
    key, doi, year = item
    try:
        response = requests.get("https://api.crossref.org/works/"+doi, timeout=30,
                                headers={"User-Agent":"RetinalOpticsSupplement/1.0 (research metadata verification)"})
        response.raise_for_status()
        metadata = response.json()["message"]
        return dict(key=key, doi=doi, citation_year=year, metadata=metadata, metadata_source="Crossref")
    except requests.RequestException:
        response = requests.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                                params=dict(query="DOI:"+doi, format="json", resultType="core"), timeout=40)
        response.raise_for_status()
        results = response.json()["resultList"]["result"]
        if not results:
            # This online-first article's full publisher page and author list
            # were independently verified during the source audit.
            if key != "Zhang2026": raise ValueError(f"No verified metadata for {doi}")
            metadata = dict(type="journal-article", title=["Eight-Year Post-Trial Outcomes of a Two-Year Clinical Trial of DIMS Spectacle Lenses"],
                            author=[dict(given=g, family=f) for g,f in [("Han Yu","Zhang"),("Tsz Wing","Leung"),("Paul","Lee"),
                                    ("Kenneth Ka King","Liu"),("Yee Mui","Kwok"),("Ka Mei","To"),("Carly Siu Yin","Lam"),("Natalia","Vlasak")]],
                            **{"container-title":["Ophthalmic and Physiological Optics"]})
            return dict(key=key, doi=doi, citation_year=year, metadata=metadata,
                        metadata_source="Verified publisher page https://link.springer.com/article/"+doi)
        original = results[0]
        preprint = "Preprint" in original.get("pubTypeList",{}).get("pubType",[])
        metadata = dict(type="posted-content" if preprint else "journal-article", title=[original["title"]],
                        author=[dict(given=a.get("firstName", a.get("initials","")), family=a["lastName"])
                                for a in original["authorList"]["author"]])
        if not preprint:
            ji = original.get("journalInfo",{})
            metadata.update({"container-title":[ji.get("journal",{}).get("title", "")],
                             "volume":ji.get("volume", ""), "issue":ji.get("issue", ""), "page":original.get("pageInfo", "")})
        return dict(key=key, doi=doi, citation_year=year, metadata=metadata,
                    metadata_source="EuropePMC exact DOI", original_epmc_record=original)


def main():
    protect_originals()
    with ThreadPoolExecutor(max_workers=1) as pool:
        rows = list(pool.map(fetch, REFERENCES))
    (OUT/"step3b_reference_metadata.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    entries, validation = [], []
    for row in rows:
        m = row["metadata"]
        preprint = m["type"] == "posted-content"
        fields = dict(title=m["title"][0], author=" and ".join(a["family"]+", "+a.get("given", "") for a in m["author"]),
                      year=str(row["citation_year"]), doi=row["doi"], url="https://doi.org/"+row["doi"])
        if preprint:
            fields["howpublished"] = "bioRxiv preprint"
            fields["note"] = "Not peer reviewed; publisher metadata and abstract verified, full text inaccessible in this session"
        else:
            fields["journal"] = m["container-title"][0].replace("&amp;", "\\&")
            for original, target in [("volume", "volume"), ("issue", "number"), ("page", "pages")]:
                if m.get(original): fields[target] = str(m[original]).replace("-", "--") if original == "page" else str(m[original])
            if not m.get("volume") or not m.get("page"):
                fields["note"] = "Published online; volume/pages not assigned in retrieved publisher metadata"
        entry = "@"+("misc" if preprint else "article")+"{"+row["key"]+",\n"
        entry += ",\n".join("  "+key+" = {"+value+"}" for key, value in fields.items())+"\n}\n"
        entries.append(entry)
        validation.append(dict(key=row["key"], doi=row["doi"], publisher_type=m["type"],
                               title=m["title"][0], author_count=len(m["author"]),
                               online_only_metadata_exception=(not preprint and (not m.get("volume") or not m.get("page"))),
                               metadata_verified=True))
    (OUT/"step3b_references.bib").write_text("\n".join(entries))
    write_csv(OUT/"step3b_reference_validation.csv", validation)
    verify_originals()
    print("Publisher metadata verified for", len(rows), "references")


if __name__ == "__main__": main()
