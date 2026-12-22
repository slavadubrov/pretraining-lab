"""Reproduce the nine-release audit without publishing source text."""

import argparse
import json
import re
import subprocess
import zlib
from collections import Counter
from hashlib import sha256
from itertools import takewhile
from pathlib import Path

import pyarrow.parquet as pq

from corpus import Record, cluster, trigrams, words

SOURCES = json.loads((Path(__file__).parent / "data/corpus_sources.json").read_text())
WIKI = "wiki:1353844062:2184"
PAPER = "arxiv:0704.1114"
LEAD_HASH = "c4129aaf7ddaecf824dc7bcb496b89474f547f623ef62374cb446cc821bee371"
ABSTRACT_HASH = "fff9e4533c9bcf5d919ba154d5e860e802eb508ee96aff08f9793d385a789cd1"


def check(path: Path, sample: dict) -> bytes:
    raw = path.read_bytes()
    if (
        len(raw) != sample["sample_bytes"]
        or sha256(raw).hexdigest() != sample["sample_sha256"]
    ):
        raise ValueError(f"Unexpected sample length or SHA-256 for {path.name}")
    return raw


def fetch(folder: Path, source: dict, sample: dict) -> Path:
    path = folder / Path(sample["path"]).name
    if not path.exists():
        url = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/{sample['path']}"
        size = sample["sample_bytes"]
        raw = subprocess.check_output(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--max-time",
                "120",
                "--max-filesize",
                str(size),
                "--range",
                f"0-{size - 1}",
                url,
            ],
            timeout=130,
        )
        if len(raw) != size or sha256(raw).hexdigest() != sample["sample_sha256"]:
            raise ValueError(f"Unexpected sample for {path.name}")
        with path.open("xb") as f:
            f.write(raw)
    return path


def json_lines(raw: bytes) -> list[dict]:
    data = zlib.decompressobj(31).decompress(raw, 32 << 20)
    if len(data) == 32 << 20:
        raise ValueError("Unexpected decompressed size")
    return [json.loads(line) for line in data.split(b"\n")[:-1]]


def metadata(row: dict) -> dict:
    if (
        not isinstance(row.get("metadata"), dict)
        or row.get("truncated")
        or row.get("truncated_cells")
    ):
        raise ValueError("Incomplete metadata")
    return row["metadata"]


def license_label(value: str | None) -> str:
    return "unknown" if value in ("None", None, "") else value


def first_paragraph(row: dict) -> str:
    """Only direct paragraph values in the opening section qualify."""
    sections = json.loads(row["sections"])
    if not sections or sections[0].get("name") != "Abstract":
        return ""
    return next(
        (
            part["value"]
            for part in sections[0].get("has_parts", [])
            if part["type"] == "paragraph"
            and isinstance(part.get("value"), str)
            and part["value"].strip()
        ),
        "",
    )


def wiki_rows(path: Path) -> list[dict]:
    check(path, SOURCES[0]["samples"][0])
    columns = [
        "abstract",
        "identifier",
        "version.identifier",
        "sections",
        "url",
        "license",
        "in_language.identifier",
        "name",
    ]
    return pq.ParquetFile(path).read(columns=columns).to_pylist()


def wiki_lead(path: Path) -> str:
    row = wiki_rows(path)[2184]
    lead = first_paragraph(row)
    if (
        row["version"]["identifier"] != 1353844062
        or row["identifier"] != 17720157
        or [entry["identifier"] for entry in row["license"]] != ["CC-BY-SA-4.0"]
        or lead != row["abstract"]
        or sha256(lead.encode()).hexdigest() != LEAD_HASH
    ):
        raise ValueError("Unexpected WASP-15b lead")
    return lead


def abstract_probe(path: Path) -> str:
    row = json_lines(check(path, SOURCES[-1]["samples"][0]))[1111]
    if (
        row["id"] != "0704.1114"
        or not metadata(row)["license"].endswith(
            "https://creativecommons.org/publicdomain/zero/1.0/"
        )
        or sha256(row["text"].encode()).hexdigest() != ABSTRACT_HASH
    ):
        raise ValueError("Unexpected arXiv abstract")
    return row["text"]


def measure(rows: list[Record]) -> dict[str, int]:
    return {
        "records": len(rows),
        "utf8_bytes": sum(len(r.text.encode()) for r in rows),
        "pages": len({r.aliases[0] for r in rows}),
    }


def wiki_audit(path: Path, folder: Path) -> dict:
    raw = wiki_rows(path)
    records = []
    doubled = []
    reason = Counter()
    for i, r in enumerate(raw):
        if [item["identifier"] for item in r["license"]] != ["CC-BY-SA-4.0"] or r[
            "in_language"
        ]["identifier"] != "en":
            reason["terms_or_language"] += 1
            continue
        lead = first_paragraph(r)
        if not lead:
            reason["no_lead"] += 1
            continue
        rec = Record(
            f"wiki:{r['version']['identifier']}:{i}", (f"page:{r['identifier']}",), lead
        )
        records.append(rec)
        if lead == r["abstract"]:
            doubled.append(rec)
    index = cluster(records)
    manifest = {
        record.id: {
            **index[record.id],
            "page": record.aliases[0],
            "utf8_bytes": len(record.text.encode()),
            "sha256": sha256(record.text.encode()).hexdigest(),
            "use": "encoding_only" if record.id == WIKI else "aggregate_only",
        }
        for record in records
    }
    write(folder / "wiki_index.json", manifest)
    leads = {r.id: r.text for r in records}
    examples = []
    for a, b in (
        ("wiki:1353875594:4089", "wiki:1353875780:4101"),
        ("wiki:1353811811:151", "wiki:1353813017:214"),
    ):
        x, y = trigrams(leads[a]), trigrams(leads[b])
        both = zip(words(leads[a]), words(leads[b]), strict=False)
        examples.append(
            {
                "ids": [a, b],
                "prefix_words": sum(1 for _ in takewhile(lambda p: p[0] == p[1], both)),
                "intersection": len(x & y),
                "union": len(x | y),
                "same_partition": index[a]["split"] == index[b]["split"] == "train",
                "near_keeps_both": all(index[k]["near"] == k for k in (a, b)),
            }
        )

    train = [r for r in records if index[r.id]["split"] == "train"]
    return {
        "input_rows": len(raw),
        "unique_pages": len({r["identifier"] for r in raw}),
        "excluded": reason,
        "extracted": measure(records),
        "duplicated_by_concatenation": measure(doubled),
        "splits": {
            s: measure([r for r in records if index[r.id]["split"] == s])
            for s in ("train", "validation", "test")
        },
        "families": len({entry["family"] for entry in index.values()}),
        "training_partition_only": {
            rule: measure([r for r in train if index[r.id][rule] == r.id])
            for rule in ("exact", "near")
        },
        "trace": index[WIKI],
        "examples": examples,
    }


def write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")


def profile(name: str, rows: list[dict]) -> dict:
    data = [metadata(r) for r in rows]
    result = {
        "records": len(rows),
        "utf8_bytes": sum(len(r["text"].encode()) for r in rows),
    }
    match name:
        case "doab_filtered":
            result["books"] = len({m["book_id"] for m in data})
        case "project_gutenberg_filtered":
            result["languages"] = Counter(m["language"] for m in data)
        case "stackexchange_filtered":
            result["sites"] = Counter(m["site"] for m in data)
        case "pressbooks_filtered" | "libretexts_filtered":
            result["book_urls"] = len({m["book_url"] for m in data})
        case "stackv2_edu_filtered":
            result["languages"] = Counter(m["language"] for m in data)
        case "peS2o_filtered":
            result["oa_license"] = Counter(m["oa_license"] for m in data)
        case "arxiv_abstracts_filtered":
            result["full_text_license_raw"] = Counter(
                m["full_text_license"] for m in data
            )
            result["paper_terms_unknown"] = sum(
                license_label(m["full_text_license"]) == "unknown" for m in data
            )
        case _:
            raise ValueError("Unknown source")
    result["license"] = Counter(license_label(m.get("license")) for m in data)
    return result


def candidate(name: str, row: dict) -> tuple[str, str, str]:
    """Screen for further review only. Never infer permission from a label."""
    m = metadata(row)
    match name:
        case "doab_filtered":
            return "books", m["book_id"], "verify_edition"
        case "project_gutenberg_filtered":
            return "books", str(row["id"]), "verify_jurisdiction"
        case "pressbooks_filtered" | "libretexts_filtered":
            return "lessons", m["book_url"], "verify_work"
        case "stackexchange_filtered":
            site = m["site"]
            key = f"{site}/{row['id']}"
            if site in {
                "math.stackexchange.com",
                "physics.stackexchange.com",
                "mathoverflow.net",
            }:
                pool = "math"
            elif site in {
                "cooking.stackexchange.com",
                "history.stackexchange.com",
                "writing.stackexchange.com",
                "travel.stackexchange.com",
                "gardening.stackexchange.com",
            }:
                pool = "qa"
            else:
                return "excluded", key, "site"
            return (
                pool,
                key,
                "verify_thread_terms" if m.get("all_licenses") else "missing_terms",
            )
        case "stackv2_edu_filtered":
            if m["language"] == "Markdown" or m["is_vendor"] or m["is_generated"]:
                return "code", m["repo_name"], "file_type"
            allowed = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"}
            detected = set(m["detected_licenses"] or [])
            return (
                "code",
                m["repo_name"],
                "verify_file" if detected and detected <= allowed else "license_list",
            )
        case "peS2o_filtered":
            return "papers", str(row["id"]), "verify_oa_license_and_doi"
        case "arxiv_abstracts_filtered":
            key = "arxiv:" + re.sub(r"v[0-9]+$", "", str(row["id"])).casefold()
            return "abstracts", key, "encoding_only" if key == PAPER else "unreviewed"
        case _:
            raise ValueError("Unknown source")


def audit(folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    wiki = fetch(folder, SOURCES[0], SOURCES[0]["samples"][0])
    report = {
        "wiki": wiki_audit(wiki, folder),
        "inventory_bytes": sum(source["inventory_bytes"] for source in SOURCES),
        "inventory_files": sum(source["inventory_files"] for source in SOURCES),
    }
    sampled = {}
    decisions = []
    for source in SOURCES[1:]:
        name = source["repo"].split("/")[-1]
        rows = []
        for sample in source["samples"]:
            path = fetch(folder, source, sample)
            selected = json_lines(check(path, sample))
            rows.extend(selected)
            for i, row in enumerate(selected):
                pool, work, decision = candidate(name, row)
                decisions.append(
                    {
                        "file": path.name,
                        "row": i,
                        "pool": pool,
                        "work_hash": sha256(f"{name}|{work}".encode()).hexdigest(),
                        "decision": decision,
                    }
                )
            sampled[path.name] = profile(name, selected)
        report[name] = profile(name, rows)
    write(folder / "prefixes.json", sampled)
    write(folder / "decisions.json", decisions)
    report["source_decisions"] = Counter(d["decision"] for d in decisions)
    report["candidate_pools"] = Counter(d["pool"] for d in decisions)
    archive = folder / SOURCES[-1]["samples"][0]["path"]
    approved = {WIKI: wiki_lead(wiki), PAPER: abstract_probe(archive)}
    report["probe_only"] = {
        key: {
            "utf8_bytes": len(value.encode()),
            "sha256": sha256(value.encode()).hexdigest(),
        }
        for key, value in approved.items()
    }
    probes = folder / "encoding_probes.json"
    write(probes, approved)
    report["local_sha256"] = {
        filename: sha256((folder / filename).read_bytes()).hexdigest()
        for filename in (
            "encoding_probes.json",
            "wiki_index.json",
            "decisions.json",
            "prefixes.json",
        )
    }
    write(folder / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
