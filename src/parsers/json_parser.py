import json
from pathlib import Path
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter, RecursiveJsonSplitter

from .utils import generate_chunk_id


def _emit_chunks(content: str, base_meta: Dict[str, Any], path: Path, max_chunk_size: int, overlap: int = 100) -> List[Dict[str, Any]]:
    content = content.strip()
    if not content:
        return []

    if len(content) <= max_chunk_size:
        return [{"chunk_id": generate_chunk_id(path.name, content), "data": content, "metadata": {**base_meta}}]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    out: List[Dict[str, Any]] = []
    for sub_idx, sub_text in enumerate(splitter.split_text(content)):
        meta = {**base_meta}
        out.append({"chunk_id": generate_chunk_id(path.name, sub_text), "data": sub_text, "metadata": meta})
    return out


def chunk_json(file_path: Path, category: str, max_chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    data = json.loads(file_path.read_text(encoding="utf-8", errors="ignore"))

    # 1. STIX 2.1 Bundle (MITRE ATT&CK, CISA STIX JSON)
    if isinstance(data, dict) and data.get("type") == "bundle" and "objects" in data:
        return _parse_stix_bundle(data, file_path, category, max_chunk_size, overlap)

    # CISA Known Exploited Vulnerabilities (KEV) Catalog
    if isinstance(data, dict) and "catalogVersion" in data and "vulnerabilities" in data:
        return _parse_cisa_kev(data, file_path, category, max_chunk_size, overlap)

    # 2. NVD CVE 2.0 Feed
    if isinstance(data, dict) and "vulnerabilities" in data:
        return _parse_nvd_feed(data, file_path, category, max_chunk_size, overlap)

    # 3. MISP Event JSON
    if isinstance(data, dict) and "Event" in data and isinstance(data["Event"], dict):
        return _parse_misp_event(data["Event"], file_path, category, max_chunk_size, overlap)

    # 3. Fallback: generic JSON via RecursiveJsonSplitter
    return _parse_generic_json(data, file_path, category, max_chunk_size, min(200, max_chunk_size))


def _parse_cisa_kev(data: Dict[str, Any], path: Path, category: str,
                    chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    catalog_version = data.get("catalogVersion", "")

    for entry in data.get("vulnerabilities", []):
        cve_id = entry.get("cveID", "UNKNOWN")
        vendor = entry.get("vendorProject", "")
        product = entry.get("product", "")
        name = entry.get("vulnerabilityName", "")
        desc = entry.get("shortDescription", "")
        action = entry.get("requiredAction", "")
        ransomware = entry.get("knownRansomwareCampaignUse", "Unknown")
        cwes = entry.get("cwes", [])
        notes = entry.get("notes", "")

        lines = [
            f"CISA KEV: {cve_id} — {name}",
            f"Vendor/Product: {vendor} / {product}",
            f"Date Added: {entry.get('dateAdded', '')} | Due Date: {entry.get('dueDate', '')}",
            f"Known Ransomware Campaign Use: {ransomware}",
        ]
        if cwes:
            lines.append(f"CWEs: {', '.join(cwes)}")
        if desc:
            lines.append(f"Description:\n{desc}")
        if action:
            lines.append(f"Required Action:\n{action}")
        if notes:
            lines.append(f"References:\n{notes}")

        content = "\n".join(lines).strip()
        meta: Dict[str, Any] = {
            "source": str(path),
            "format": "cisa_kev",
            "attack_category": category,
            "catalog_version": catalog_version,
            "cve_id": cve_id,
            "vendor": vendor,
            "product": product,
            "known_ransomware": ransomware,
        }
        if cwes:
            meta["cwes"] = cwes
        chunks.extend(
            _emit_chunks(content, meta, path, max_chunk_size=chunk_size, overlap=overlap)
        )
    return chunks


def _parse_misp_event(event: Dict[str, Any], path: Path, category: str,
                      chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    threat_levels = {"1": "High", "2": "Medium", "3": "Low", "4": "Undefined"}
    tags = [t.get("name", "") for t in event.get("Tag", []) if t.get("name")]
    org_name = event.get("Orgc", {}).get("name", "Unknown")

    lines = [
        f"MISP Event: {event.get('info', 'Untitled')}",
        f"Date: {event.get('date', 'Unknown')} | Threat Level: {threat_levels.get(str(event.get('threat_level_id')), 'Unknown')}",
        f"Source Org: {org_name}",
    ]
    if tags:
        lines.append(f"Tags: {', '.join(tags)}")

    # Extract IOC Attributes if present
    attributes = event.get("Attribute", [])
    if attributes:
        lines.append("\nIndicators / Attributes:")
        for attr in attributes:
            a_type = attr.get("type", "unknown")
            a_cat = attr.get("category", "")
            a_val = attr.get("value", "")
            comment = f" ({attr['comment']})" if attr.get("comment") else ""
            lines.append(f"- [{a_cat} | {a_type}] {a_val}{comment}")

    content = "\n".join(lines).strip()
    meta: Dict[str, Any] = {
        # "id": generate_chunk_id(path.name, event.get("uuid") or content),
        "source": str(path),
        "format": "misp",
        "attack_category": category,
        "misp_uuid": event.get("uuid", ""),
        "date": event.get("date", ""),
        "threat_level": threat_levels.get(str(event.get("threat_level_id")), "Unknown"),
        "org": org_name,
        "tags": tags,
    }
    return _emit_chunks(content, meta, path, max_chunk_size=chunk_size, overlap=overlap)


def _parse_stix_bundle(data: Dict[str, Any], path: Path, category: str,
                       chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    # Skip noisy boilerplate types unless you specifically need them
    skip_types = {"marking-definition", "relationship"}

    for obj in data.get("objects", []):
        stix_type = obj.get("type", "unknown")
        if stix_type in skip_types:
            continue

        stix_id = obj.get("id", "")
        name = obj.get("name") or obj.get("pattern") or stix_id
        description = obj.get("description", "")

        # Extract MITRE ATT&CK ID (e.g., T1059.001) if present
        external_refs = obj.get("external_references", [])
        mitre_id = next(
            (
                ref.get("external_id")
                for ref in external_refs
                if ref.get("source_name") in {"mitre-attack", "capec"}
                and ref.get("external_id")
            ),
            None,
        )

        # Build clean, embedding-friendly text
        lines = [f"STIX Type: {stix_type}", f"Name: {name}"]
        if mitre_id:
            lines.append(f"External ID: {mitre_id}")
        if obj.get("pattern"):
            lines.append(f"Indicator Pattern: {obj['pattern']}")
        if description:
            lines.append(f"Description:\n{description}")
        if obj.get("kill_chain_phases"):
            phases = ", ".join(p.get("phase_name", "") for p in obj["kill_chain_phases"])
            lines.append(f"Kill Chain Phases: {phases}")
        if obj.get("x_mitre_platforms"):
            lines.append(f"Platforms: {', '.join(obj['x_mitre_platforms'])}")

        content = "\n".join(lines).strip()
        meta: Dict[str, Any] = {
            "source": str(path),
            "format": "stix2.1",
            "attack_category": category,
            "stix_type": stix_type,
            "stix_id": stix_id,
        }
        if mitre_id:
            meta["mitre_id"] = mitre_id
        chunks.extend(
            _emit_chunks(content, meta, path, max_chunk_size=chunk_size, overlap=overlap)
        )
    return chunks


def _parse_nvd_feed(data: Dict[str, Any], path: Path, category: str,
                    chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []

    for entry in data.get("vulnerabilities", []):
        cve = entry.get("cve", {})
        cve_id = cve.get("id", "UNKNOWN")

        # Grab English description
        descriptions = cve.get("descriptions", [])
        desc = next((d.get("value", "") for d in descriptions if d.get("lang") == "en"), "")

        # Extract CVSS v3.1 (fallback to v3.0 / v2)
        metrics = cve.get("metrics", {})
        cvss_score = None
        severity = None
        vector = None
        for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
            metric_list = metrics.get(key)
            if metric_list:
                cvss_data = metric_list[0].get("cvssData", {})
                cvss_score = cvss_data.get("baseScore")
                severity = cvss_data.get("baseSeverity") or metric_list[0].get("baseSeverity")
                vector = cvss_data.get("vectorString")
                break

        # Extract CWE IDs
        cwes = []
        for weakness in cve.get("weaknesses", []):
            for wd in weakness.get("description", []):
                if wd.get("lang") == "en" and wd.get("value"):
                    cwes.append(wd["value"])

        # Top reference URLs (capped so references don't bloat the chunk)
        refs = [r.get("url") for r in cve.get("references", [])[:5] if r.get("url")]

        lines = [f"CVE ID: {cve_id}"]
        if cvss_score is not None:
            lines.append(f"CVSS: {cvss_score} ({severity}) | Vector: {vector}")
        if cwes:
            lines.append(f"CWEs: {', '.join(cwes)}")
        if desc:
            lines.append(f"Description:\n{desc}")
        if refs:
            lines.append("References:\n" + "\n".join(f"- {u}" for u in refs))

        content = "\n".join(lines).strip()
        meta: Dict[str, Any] = {
            "source": str(path),
            "format": "nvd_cve",
            "attack_category": category,
            "cve_id": cve_id,
        }
        if cvss_score is not None:
            meta["cvss_score"] = cvss_score
        if severity:
            meta["severity"] = severity
        if cwes:
            meta["cwes"] = cwes

        chunks.extend(
            _emit_chunks(content, meta, path, max_chunk_size=chunk_size, overlap=overlap)
        )
    return chunks


def _parse_generic_json(data: Any, path: Path, category: str, max_chunk_size: int, min_chunk_size: int) -> List[Dict[str, Any]]:
    splitter = RecursiveJsonSplitter(max_chunk_size=max_chunk_size, min_chunk_size=min_chunk_size)
    chunks: List[Dict[str, Any]] = []
    items = data if isinstance(data, list) else [data]

    for item_idx, item in enumerate(items):
        sub_chunks = (
            splitter.split_json(json_data=item, convert_lists=True)
            if isinstance(item, dict)
            else [item]
        )
        for _, chunk_obj in enumerate(sub_chunks):
            content = json.dumps(chunk_obj, indent=2, ensure_ascii=False)
            chunks.append({
                "chunk_id": generate_chunk_id(path.name, content),
                "data": content,
                "metadata": {
                    "source": str(path),
                    "format": "json",
                    "attack_category": category,
                    "item_index": item_idx,
                },
            })
    return chunks