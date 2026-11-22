#!/usr/bin/env python3
"""Read-only Cross-Repo Standard Image Asset Aligner & Coverage Evaluator.

Reads exported manifests from `Assert` and `Datawheel` via explicit CLI paths
(zero cross-repo code imports, zero symlinks, zero writes to external repos),
consolidates all standard reference images into a unified canonical store,
cross-links backlog gaps with existing Datawheel assets, evaluates Assert's
three strict coverage metrics, and scores template visual readiness.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from batch_runner import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
    iter_records_stream,
    sha256_file,
)
from schemas import CANONICAL_STORE_LAYOUT  # noqa: E402

APPROVED_ASSERT_STATUSES = frozenset(
    {"approved", "approved_reference", "approved_for_declared_reference_kind"}
)


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(text or "").strip().lower()).strip("_")
    return cleaned


def _strip_parenthetical_en(text: str) -> str:
    m = re.search(r"\(([^()]{2,})\)", str(text or ""))
    return m.group(1).strip() if m else str(text or "")


def _normalize_match_tokens(
    *,
    canonical_entity_id: str = "",
    name_en: str = "",
    name_zh: str = "",
    slug: str = "",
    title: str = "",
    entity_id: str = "",
) -> set[str]:
    tokens: set[str] = set()
    if canonical_entity_id and ":" in canonical_entity_id:
        parts = [p for p in canonical_entity_id.split(":") if p]
        if len(parts) >= 2:
            tokens.add(_slugify(parts[-1]))
            tokens.add(_slugify("_".join(parts[1:])))
    for val in (slug, name_en, title):
        s = _slugify(_strip_parenthetical_en(val))
        if s and len(s) >= 2:
            tokens.add(s)
        s_full = _slugify(val)
        if s_full and len(s_full) >= 2:
            tokens.add(s_full)
    if name_zh:
        zh = re.sub(r"[\s（）()·・\-_/]+", "", name_zh).lower()
        if zh and len(zh) >= 2:
            tokens.add(zh)
    if entity_id:
        eid = _slugify(re.sub(r"^(?:kb_\d+_|ip_|lux_\d+_|sub_\w+_|anime_\w+?\d+_)", "", entity_id))
        if eid and len(eid) >= 3:
            tokens.add(eid)
    return {t for t in tokens if t and t not in {"the", "and", "official", "brand", "logo", "flag"}}


def _parse_resolution(res_str: Any, width: Any = None, height: Any = None) -> tuple[int | None, int | None]:
    if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
        return width, height
    if isinstance(res_str, str) and "x" in res_str.lower():
        parts = res_str.lower().split("x", 1)
        try:
            return int(parts[0].strip()), int(parts[1].strip())
        except ValueError:
            pass
    return None, None


def load_assert_manifests(manifest_dir: Path | None) -> dict[str, Any]:
    """Safely reads Assert manifests from an explicit directory (read-only)."""
    if manifest_dir is None or not manifest_dir.exists():
        return {
            "present": False,
            "assets": [],
            "links": [],
            "approved_refs": [],
            "sports_items": [],
            "sch96_entities": [],
        }

    assets = list(iter_records_stream([manifest_dir / "standard_image_assets.jsonl"]))
    links = list(iter_records_stream([manifest_dir / "standard_image_links.jsonl"]))
    approved_refs = list(
        iter_records_stream([manifest_dir / "standard_images_1119" / "approved_references.jsonl"])
    )

    sports_items: list[dict[str, Any]] = []
    sports_path = manifest_dir / "sports_crests_supplement.json"
    if sports_path.exists():
        sp = json.loads(sports_path.read_text(encoding="utf-8"))
        for lg in sp.get("leagues") or []:
            sports_items.append({**lg, "_assert_kind": "league_logo"})
        for tm in sp.get("teams") or []:
            sports_items.append({**tm, "_assert_kind": "team_crest"})

    sch96_entities: list[dict[str, Any]] = []
    sch96_path = manifest_dir / "sch96_ip_supplement.json"
    if sch96_path.exists():
        sc = json.loads(sch96_path.read_text(encoding="utf-8"))
        sch96_entities = list(sc.get("entities") or [])

    return {
        "present": True,
        "manifest_dir": str(manifest_dir),
        "assets": assets,
        "links": links,
        "approved_refs": approved_refs,
        "sports_items": sports_items,
        "sch96_entities": sch96_entities,
    }


def load_datawheel_manifests(manifest_dir: Path | None) -> dict[str, Any]:
    """Safely reads all Datawheel standard asset manifests (read-only)."""
    if manifest_dir is None or not manifest_dir.exists():
        return {"present": False, "items": [], "visual_index": {}}

    items: list[dict[str, Any]] = []
    visual_index: dict[str, dict[str, dict[str, Any]]] = {}

    avi_path = manifest_dir / "asset_visual_index.json"
    if avi_path.exists():
        avi = json.loads(avi_path.read_text(encoding="utf-8"))
        visual_index = dict(avi.get("domains") or {})

    # Helper to lookup visual index metadata by local_path stem or slug
    def _lookup_visual(domain_hint: str, slug_or_path: str) -> dict[str, Any]:
        stem = Path(slug_or_path).stem if slug_or_path else ""
        dom_map = visual_index.get(domain_hint) or {}
        if stem in dom_map:
            return dom_map[stem]
        slug_norm = _slugify(slug_or_path)
        if slug_norm in dom_map:
            return dom_map[slug_norm]
        return {}

    # 1. brand_logos.json
    bl_path = manifest_dir / "brand_logos.json"
    if bl_path.exists():
        bl = json.loads(bl_path.read_text(encoding="utf-8"))
        for cat in bl.get("categories") or []:
            for br in cat.get("brands") or []:
                slug = str(br.get("slug") or "")
                items.append(
                    {
                        "source_manifest": "brand_logos.json",
                        "domain": "brand_logo",
                        "canonical_entity_id": f"brand:{slug}",
                        "slug": slug,
                        "name_en": str(br.get("name") or slug),
                        "name_zh": str(br.get("name") or ""),
                        "local_path": str(br.get("local_path") or f"assets/brand_logos/icons/{slug}.svg"),
                        "source_url": str(br.get("icon_svg_url") or ""),
                        "format": "svg",
                        "geometric_features": br.get("geometric_features", ""),
                        "confusable_distractors": list(br.get("confusable_distractors") or []),
                        "is_synthetic_image": False,
                    }
                )

    # 2. flags_and_emblems.json
    fe_path = manifest_dir / "flags_and_emblems.json"
    if fe_path.exists():
        fe = json.loads(fe_path.read_text(encoding="utf-8"))
        for cat in fe.get("categories") or []:
            cat_id = str(cat.get("category_id") or "")
            is_flag = "flag" in cat_id
            ns = "flag" if is_flag else "emblem"
            vis_dom = "official_flags" if is_flag else "official_emblems"
            for it in cat.get("items") or []:
                item_id = str(it.get("id") or "")
                vis = _lookup_visual(vis_dom, item_id)
                items.append(
                    {
                        "source_manifest": "flags_and_emblems.json",
                        "domain": cat_id or ns,
                        "canonical_entity_id": f"{ns}:{_slugify(item_id)}",
                        "slug": _slugify(item_id),
                        "name_en": item_id,
                        "name_zh": str(it.get("name_zh") or ""),
                        "local_path": str(it.get("local_path") or ""),
                        "source_url": str(it.get("source_url") or ""),
                        "format": "svg",
                        "topology": it.get("topology", ""),
                        "confusable_distractors": list(it.get("confusable_distractors") or []),
                        "dhash": vis.get("dhash", ""),
                        "is_synthetic_image": False,
                    }
                )

    # 3. ip_brands.json & luxury_brands.json
    for fname, ns, vis_dom in (
        ("ip_brands.json", "ip_brand", "ip_brands"),
        ("luxury_brands.json", "luxury", "luxury_brands"),
    ):
        fpath = manifest_dir / fname
        if fpath.exists():
            data = json.loads(fpath.read_text(encoding="utf-8"))
            for it in data.get("items") or []:
                slug = _slugify(str(it.get("slug") or it.get("name_en") or ""))
                lpath = str(it.get("local_path") or "")
                vis = _lookup_visual(vis_dom, lpath or slug)
                items.append(
                    {
                        "source_manifest": fname,
                        "domain": str(it.get("category") or ns),
                        "canonical_entity_id": f"{ns}:{slug}",
                        "slug": slug,
                        "name_en": str(it.get("name_en") or ""),
                        "name_zh": str(it.get("name_zh") or ""),
                        "local_path": lpath,
                        "source_url": str(it.get("source_url") or ""),
                        "format": str(it.get("format") or "svg"),
                        "dhash": vis.get("dhash", ""),
                        "is_synthetic_image": False,
                    }
                )

    # 4. luxury_heritage_codes.json
    lh_path = manifest_dir / "luxury_heritage_codes.json"
    if lh_path.exists():
        lh = json.loads(lh_path.read_text(encoding="utf-8"))
        for br in lh.get("brands") or []:
            bid = _slugify(str(br.get("brand_id") or ""))
            remote = br.get("canonical_remote_assets") or {}
            first_url = next((str(v) for v in remote.values() if isinstance(v, str) and v), "")
            items.append(
                {
                    "source_manifest": "luxury_heritage_codes.json",
                    "domain": "luxury_heritage_codes",
                    "canonical_entity_id": f"luxury:{bid}",
                    "slug": bid,
                    "name_en": bid,
                    "name_zh": str(br.get("brand_name_zh") or ""),
                    "local_path": "",
                    "source_url": first_url,
                    "format": "svg",
                    "motif_families": [m.get("family_id") for m in (br.get("motif_families") or []) if m.get("family_id")],
                    "is_synthetic_image": False,
                }
            )

    # 5. character_ips.json
    ch_path = manifest_dir / "character_ips.json"
    if ch_path.exists():
        ch = json.loads(ch_path.read_text(encoding="utf-8"))
        for it in ch.get("items") or []:
            lpath = str(it.get("local_path") or "")
            vis = _lookup_visual("character_ips", lpath)
            w, h = _parse_resolution(it.get("resolution"))
            slug = _slugify(str(it.get("name_en") or it.get("id") or ""))
            items.append(
                {
                    "source_manifest": "character_ips.json",
                    "domain": "character_ip",
                    "canonical_entity_id": f"character:{slug}",
                    "slug": slug,
                    "name_en": str(it.get("name_en") or ""),
                    "name_zh": str(it.get("name_zh") or ""),
                    "universe": str(it.get("universe") or ""),
                    "local_path": lpath,
                    "format": str(it.get("format") or "png"),
                    "width": w,
                    "height": h,
                    "dhash": vis.get("dhash", ""),
                    "is_synthetic_image": False,
                }
            )

    # 6. subculture_elements.json
    sub_path = manifest_dir / "subculture_elements.json"
    if sub_path.exists():
        sub = json.loads(sub_path.read_text(encoding="utf-8"))
        for it in sub.get("items") or []:
            lpath = str(it.get("local_path") or "")
            vis = _lookup_visual("subculture_elements", lpath)
            w, h = _parse_resolution(it.get("resolution"))
            slug = _slugify(str(it.get("name_en") or it.get("id") or ""))
            items.append(
                {
                    "source_manifest": "subculture_elements.json",
                    "domain": str(it.get("group") or "subculture"),
                    "canonical_entity_id": f"subculture:{slug}",
                    "slug": slug,
                    "name_en": str(it.get("name_en") or ""),
                    "name_zh": str(it.get("name_zh") or ""),
                    "local_path": lpath,
                    "format": "png",
                    "width": w,
                    "height": h,
                    "low_res": bool(it.get("low_res", False)),
                    "needs_matting": bool(it.get("needs_matting", False)),
                    "md5": str(it.get("md5") or ""),
                    "dhash": vis.get("dhash", ""),
                    "is_synthetic_image": False,
                }
            )

    # 7. Supplement remaining entries from asset_visual_index.json (e.g. official_flags / official_regional / official_emblems without individual JSON entries)
    known_vis_keys = {
        _slugify(Path(x.get("local_path") or x.get("slug") or "").stem)
        for x in items
        if x.get("local_path") or x.get("slug")
    }
    vis_ns_map = {
        "official_flags": "flag",
        "official_emblems": "emblem",
        "official_regional": "regional_flag",
        "luxury_brands": "luxury",
        "ip_brands": "ip_brand",
        "character_ips": "character",
        "subculture_elements": "subculture",
    }
    for dom_name, dom_entries in visual_index.items():
        if not isinstance(dom_entries, dict):
            continue
        ns = vis_ns_map.get(dom_name, dom_name)
        for key, meta in dom_entries.items():
            sk = _slugify(key)
            if sk in known_vis_keys:
                continue
            items.append(
                {
                    "source_manifest": "asset_visual_index.json",
                    "domain": dom_name,
                    "canonical_entity_id": f"{ns}:{sk}",
                    "slug": sk,
                    "name_en": key,
                    "name_zh": "",
                    "local_path": f"assets/{dom_name}/{key}",
                    "dhash": meta.get("dhash", ""),
                    "geometry_zh": meta.get("geometry_zh", ""),
                    "dominant_color_zh": meta.get("dominant_color_zh", ""),
                    "is_synthetic_image": False,
                }
            )

    return {
        "present": True,
        "manifest_dir": str(manifest_dir),
        "items": items,
        "visual_index_domains": {k: len(v) for k, v in visual_index.items() if isinstance(v, dict)},
        "evaluation_benchmarks": (
            json.loads((manifest_dir / "evaluation_benchmarks.json").read_text(encoding="utf-8")).get(
                "benchmarks", []
            )
            if (manifest_dir / "evaluation_benchmarks.json").exists()
            else []
        ),
    }


def align_and_evaluate_standard_assets(
    *,
    assert_data: dict[str, Any],
    datawheel_data: dict[str, Any],
    output_dir: Path,
    template_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Unifies Assert & Datawheel standard assets, evaluates coverage, and finds rescue pairs."""
    unified_by_key: dict[str, dict[str, Any]] = {}
    token_to_asset_keys: dict[str, list[str]] = defaultdict(list)

    # Index visual metadata & existing Datawheel links from sports_crests_supplement & sch96_ip_supplement
    assert_visual_by_path: dict[str, dict[str, Any]] = {}
    assert_tpl_by_eid: dict[str, list[str]] = defaultdict(list)
    assert_dw_links_by_eid: dict[str, list[str]] = defaultdict(list)
    for sp in assert_data.get("sports_items") or []:
        lp = str(sp.get("local_path") or "").replace("assets/", "", 1)
        if lp:
            assert_visual_by_path[lp] = dict(sp.get("visual") or {})
        eid = str(sp.get("entity_id") or "")
        for tid in sp.get("template_ids") or []:
            assert_tpl_by_eid[eid].append(str(tid))
    for sc in assert_data.get("sch96_entities") or []:
        lp = str(sc.get("local_path") or "").replace("assets/", "", 1)
        if lp:
            assert_visual_by_path[lp] = dict(sc.get("visual") or {})
        eid = str(sc.get("entity_id") or "")
        for tid in sc.get("template_ids") or []:
            assert_tpl_by_eid[eid].append(str(tid))
        for dwp in sc.get("existing_datawheel_paths") or []:
            assert_dw_links_by_eid[eid].append(str(dwp))

    def _entity_family_bucket(kind_or_ns: str) -> str:
        k = kind_or_ns.lower()
        if any(t in k for t in ("brand", "luxury", "ip_brand", "artist")):
            return "brand"
        if any(t in k for t in ("flag", "emblem", "regional")):
            return "flag_emblem"
        if any(t in k for t in ("pokemon", "character", "franchise", "anime")):
            return "character_ip"
        if any(t in k for t in ("team", "league", "sports")):
            return "sports"
        return k

    approved_asset_ids: set[str] = set()
    approved_entity_to_assets: dict[str, set[str]] = defaultdict(set)
    for app in assert_data.get("approved_refs") or []:
        eid = str(app.get("entity_id") or "")
        for aid in app.get("asset_ids") or []:
            approved_asset_ids.add(str(aid))
            approved_entity_to_assets[eid].add(str(aid))

    dw_path_to_assert_key: dict[str, str] = {}
    family_slug_to_assert_key: dict[tuple[str, str], str] = {}

    # 1. Ingest Assert standard_image_assets
    raw_assert_count = 0
    for rec in assert_data.get("assets") or []:
        raw_assert_count += 1
        aid = str(rec.get("asset_id") or rec.get("sha256") or "")
        lpath = str(rec.get("local_path") or "")
        key = aid or f"assert_path:{lpath}"
        vis = assert_visual_by_path.get(lpath, {})
        w, h = _parse_resolution(None, rec.get("width") or vis.get("width"), rec.get("height") or vis.get("height"))
        flags = list(rec.get("quality_flags") or [])
        if w is not None and h is not None and max(w, h) < 512 and "native_resolution_below_512" not in flags:
            flags.append("native_resolution_below_512")

        status = str(rec.get("review_status") or "pending_semantic_review")
        if aid in approved_asset_ids and status not in APPROVED_ASSERT_STATUSES:
            status = "approved_for_declared_reference_kind"

        src_eid = str(rec.get("source_entity_id") or "")
        can_eid = str(rec.get("canonical_entity_id") or "")
        if not can_eid:
            slug_guess = _slugify(rec.get("name_en") or rec.get("identifier") or Path(lpath).stem)
            kind = str(rec.get("asset_kind") or "entity")
            can_eid = f"{kind}:{slug_guess}"

        linked_dw = sorted(set(assert_dw_links_by_eid.get(src_eid, [])))
        entry = unified_by_key.get(key)
        if entry is None:
            entry = {
                "unified_asset_key": key,
                "asset_id": aid,
                "sha256": str(rec.get("sha256") or (aid.replace("sha256_", "", 1) if aid.startswith("sha256_") else "")),
                "dhash": str(vis.get("dhash") or ""),
                "canonical_entity_id": can_eid,
                "asset_kind": str(rec.get("asset_kind") or "standard_reference"),
                "name_en": str(rec.get("name_en") or rec.get("identifier") or ""),
                "name_zh": str(rec.get("name_zh") or ""),
                "source_repos": ["assert"],
                "assert_local_path": lpath,
                "datawheel_paths": list(linked_dw),
                "source_urls": [str(u) for u in (rec.get("source_url"), rec.get("download_url")) if u],
                "template_ids": sorted(set(assert_tpl_by_eid.get(src_eid, []))),
                "width": w,
                "height": h,
                "review_status": status,
                "is_approved_standard": status in APPROVED_ASSERT_STATUSES and not bool(rec.get("is_synthetic_image")),
                "is_synthetic_image": bool(rec.get("is_synthetic_image", False)),
                "quality_flags": sorted(set(flags)),
            }
            unified_by_key[key] = entry
        else:
            if "assert" not in entry["source_repos"]:
                entry["source_repos"].append("assert")
            if lpath and not entry["assert_local_path"]:
                entry["assert_local_path"] = lpath

        for dwp in linked_dw:
            dw_path_to_assert_key[dwp] = key
        fam_bucket = _entity_family_bucket(entry["asset_kind"])
        for s_cand in (_slugify(entry["name_en"]), _slugify(can_eid.split(":")[-1])):
            if s_cand and len(s_cand) >= 2:
                family_slug_to_assert_key[(fam_bucket, s_cand)] = key

        toks = _normalize_match_tokens(
            canonical_entity_id=entry["canonical_entity_id"],
            name_en=entry["name_en"],
            name_zh=entry["name_zh"],
            entity_id=src_eid,
        )
        for tok in toks:
            if key not in token_to_asset_keys[tok]:
                token_to_asset_keys[tok].append(key)

    # 2. Ingest Datawheel manifests & merge with Assert where canonical/path/dhash/family-slug matches
    raw_dw_count = 0
    cross_repo_merged = 0
    for dw in datawheel_data.get("items") or []:
        raw_dw_count += 1
        can_eid = str(dw.get("canonical_entity_id") or "")
        dhash = str(dw.get("dhash") or "")
        lpath = str(dw.get("local_path") or "")
        dw_fam = _entity_family_bucket(str(dw.get("domain") or can_eid.split(":")[0]))
        dw_slug = _slugify(str(dw.get("slug") or dw.get("name_en") or can_eid.split(":")[-1]))
        toks = _normalize_match_tokens(
            canonical_entity_id=can_eid,
            name_en=str(dw.get("name_en") or ""),
            name_zh=str(dw.get("name_zh") or ""),
            slug=str(dw.get("slug") or ""),
        )

        # Try matching existing Assert record by linked Datawheel path, dhash, canonical_entity_id, or family+slug
        matched_key = dw_path_to_assert_key.get(lpath) if lpath else None
        if matched_key is None and dhash:
            for k, existing in unified_by_key.items():
                if existing.get("dhash") == dhash:
                    matched_key = k
                    break
        if matched_key is None and can_eid:
            for k, existing in unified_by_key.items():
                if existing.get("canonical_entity_id") == can_eid:
                    matched_key = k
                    break
        if matched_key is None and dw_slug:
            matched_key = family_slug_to_assert_key.get((dw_fam, dw_slug))

        w, h = _parse_resolution(None, dw.get("width"), dw.get("height"))
        flags = []
        if dw.get("low_res") or (w is not None and h is not None and max(w, h) < 512):
            flags.append("native_resolution_below_512")
        if dw.get("needs_matting"):
            flags.append("needs_matting")

        if matched_key is not None:
            entry = unified_by_key[matched_key]
            if "datawheel" not in entry["source_repos"]:
                entry["source_repos"].append("datawheel")
                cross_repo_merged += 1
            if lpath and lpath not in entry["datawheel_paths"]:
                entry["datawheel_paths"].append(lpath)
            if dw.get("source_url") and dw["source_url"] not in entry["source_urls"]:
                entry["source_urls"].append(str(dw["source_url"]))
            entry["quality_flags"] = sorted(set(entry["quality_flags"]) | set(flags))
            target_key = matched_key
        else:
            target_key = f"dw:{can_eid or _slugify(lpath or dw.get('name_en') or str(raw_dw_count))}:{dw.get('source_manifest')}"
            if target_key in unified_by_key:
                entry = unified_by_key[target_key]
                if lpath and lpath not in entry["datawheel_paths"]:
                    entry["datawheel_paths"].append(lpath)
            else:
                unified_by_key[target_key] = {
                    "unified_asset_key": target_key,
                    "asset_id": target_key,
                    "sha256": "",
                    "dhash": dhash,
                    "canonical_entity_id": can_eid,
                    "asset_kind": str(dw.get("domain") or "standard_vector"),
                    "name_en": str(dw.get("name_en") or ""),
                    "name_zh": str(dw.get("name_zh") or ""),
                    "source_repos": ["datawheel"],
                    "assert_local_path": "",
                    "datawheel_paths": [lpath] if lpath else [],
                    "source_urls": [str(dw["source_url"])] if dw.get("source_url") else [],
                    "template_ids": [],
                    "width": w,
                    "height": h,
                    "review_status": "datawheel_manifest_vector",
                    "is_approved_standard": False,  # Datawheel vectors require explicit semantic review for Assert approved gate
                    "is_synthetic_image": bool(dw.get("is_synthetic_image", False)),
                    "quality_flags": sorted(set(flags)),
                }
        for tok in toks:
            if target_key not in token_to_asset_keys[tok]:
                token_to_asset_keys[tok].append(target_key)

    unified_rows = list(unified_by_key.values())
    unified_rows.sort(key=lambda r: (r["canonical_entity_id"], r["unified_asset_key"]))

    # 3. Compute Assert three strict coverage metrics & cross-repo rescue candidates
    links = list(assert_data.get("links") or [])
    link_status_counts = Counter(str(l.get("status") or "unknown") for l in links)
    mapped_links = sum(
        1
        for l in links
        if l.get("candidate_asset_ids") or l.get("approved_asset_ids") or l.get("status") != "needs_identity_review"
    )
    distinct_canonical_entities: dict[str, set[str]] = defaultdict(set)
    approved_canonical_entities: set[str] = set()
    visual_needed_entities = 0
    visual_approved_entities = 0

    rescue_candidates: list[dict[str, Any]] = []
    for lk in links:
        eid = str(lk.get("entity_id") or "")
        st = str(lk.get("status") or "")
        ceid = str(lk.get("canonical_entity_id") or eid)
        route = str(lk.get("image_route") or "")
        distinct_canonical_entities[ceid].add(st)
        is_approved = st in APPROVED_ASSERT_STATUSES or bool(lk.get("approved_asset_ids"))
        if is_approved:
            approved_canonical_entities.add(ceid)
        if route not in {"text_only", "non_visual_doc", "no_canonical_visual"}:
            visual_needed_entities += 1
            if is_approved:
                visual_approved_entities += 1

        # Cross-repo rescue check: Assert unresolved backlog items that match Datawheel standard assets
        if st in {"needs_identity_review", "source_missing", "variant_review_required"}:
            src_dom = str(lk.get("source_domain") or "").lower()
            is_flag_dom = any(k in src_dom for k in ("flag", "geo", "emblem", "country"))
            ltoks = _normalize_match_tokens(
                canonical_entity_id=str(lk.get("canonical_entity_id") or ""),
                title=str(lk.get("title") or ""),
                entity_id=eid,
            )
            dw_matches: list[dict[str, Any]] = []
            seen_m: set[str] = set()
            for tok in sorted(ltoks):
                for ak in token_to_asset_keys.get(tok, []):
                    if ak in seen_m:
                        continue
                    asset = unified_by_key.get(ak)
                    if not asset or "datawheel" not in asset["source_repos"]:
                        continue
                    # Guard against 2-letter ISO country codes falsely matching unrelated anime/character names
                    if len(tok) <= 2 and "flag" in str(asset.get("asset_kind") or "").lower() and not is_flag_dom:
                        continue
                    seen_m.add(ak)
                    akind = str(asset.get("asset_kind") or "").lower()
                    is_cross_dom = (
                        ("anime" in src_dom or "char" in src_dom or "pk_" in src_dom)
                        and any(x in akind for x in ("luxury", "brand_logo"))
                    )
                    dw_matches.append(
                        {
                            "unified_asset_key": ak,
                            "canonical_entity_id": asset["canonical_entity_id"],
                            "datawheel_paths": asset["datawheel_paths"],
                            "source_urls": asset["source_urls"],
                            "asset_kind": asset["asset_kind"],
                            "matched_token": tok,
                            "rescue_confidence": (
                                "cross_domain_disambiguate" if is_cross_dom else "direct_candidate"
                            ),
                        }
                    )
            if dw_matches:
                rescue_candidates.append(
                    {
                        "entity_id": eid,
                        "title": lk.get("title", ""),
                        "source_domain": lk.get("source_domain", ""),
                        "assert_status": st,
                        "priority": lk.get("priority", ""),
                        "matched_datawheel_assets": dw_matches[:3],
                    }
                )

    # 4. Template visual readiness evaluation (when templates provided)
    template_eval: dict[str, Any] = {"evaluated": False}
    if template_records:
        fam_seen: set[str] = set()
        tpl_status_counts: Counter[str] = Counter()
        missing_examples: list[str] = []
        for tpl in template_records:
            tfam = str(tpl.get("template_family_id") or tpl.get("title") or "")
            if not tfam or tfam in fam_seen:
                continue
            fam_seen.add(tfam)
            ttoks = _normalize_match_tokens(
                title=str(tpl.get("title") or ""),
                name_en=" ".join(tpl.get("rel") or []),
            )
            ttoks.add(_slugify(tfam.replace("tpl_fam_", "")))
            matched_assets: list[dict[str, Any]] = []
            for tok in ttoks:
                for ak in token_to_asset_keys.get(tok, []):
                    if ak in unified_by_key:
                        matched_assets.append(unified_by_key[ak])
            if any(a["is_approved_standard"] for a in matched_assets):
                tpl_status_counts["covered_approved"] += 1
            elif any("assert" in a["source_repos"] for a in matched_assets):
                tpl_status_counts["covered_pending_visual_review"] += 1
            elif matched_assets:
                tpl_status_counts["covered_datawheel_vector"] += 1
            else:
                tpl_status_counts["missing_standard_ref"] += 1
                if len(missing_examples) < 25:
                    missing_examples.append(tfam)
        template_eval = {
            "evaluated": True,
            "unique_template_families": len(fam_seen),
            "readiness_counts": dict(sorted(tpl_status_counts.items())),
            "missing_sample_families": missing_examples,
        }

    # 5. Asset health audit
    synthetic_in_approved = sum(
        1 for a in unified_rows if a["is_approved_standard"] and a["is_synthetic_image"]
    )
    low_res_count = sum(1 for a in unified_rows if "native_resolution_below_512" in a["quality_flags"])
    needs_matting_count = sum(1 for a in unified_rows if "needs_matting" in a["quality_flags"])
    repo_mix_counts = Counter("+".join(sorted(a["source_repos"])) for a in unified_rows)
    status_counts = Counter(a["review_status"] for a in unified_rows)

    n_links = len(links) or 1
    n_distinct = len(distinct_canonical_entities) or 1
    n_visual_need = visual_needed_entities or 1

    output_dir.mkdir(parents=True, exist_ok=True)
    unified_path = output_dir / CANONICAL_STORE_LAYOUT["standard_assets"]["data_file"]
    rescue_path = output_dir / CANONICAL_STORE_LAYOUT["standard_assets"]["rescue_file"]
    report_path = output_dir / CANONICAL_STORE_LAYOUT["standard_assets"]["report_file"]

    atomic_write_jsonl(unified_path, unified_rows)
    atomic_write_jsonl(rescue_path, rescue_candidates)

    report = {
        "schema": "standard_asset_alignment_eval_v1",
        "sources_present": {
            "assert": bool(assert_data.get("present")),
            "datawheel": bool(datawheel_data.get("present")),
        },
        "raw_counts": {
            "assert_assets_input": raw_assert_count,
            "assert_backlog_links_input": len(links),
            "assert_approved_refs_input": len(assert_data.get("approved_refs") or []),
            "datawheel_manifest_items_input": raw_dw_count,
        },
        "unified_canonical_summary": {
            "total_unique_standard_assets": len(unified_rows),
            "cross_repo_merged_records": cross_repo_merged,
            "source_repo_distribution": dict(sorted(repo_mix_counts.items())),
            "review_status_distribution": dict(sorted(status_counts.items())),
        },
        "assert_three_coverage_metrics": {
            "total_backlog_entries": len(links),
            "raw_entry_mapped_count": mapped_links,
            "raw_entry_mapped_rate": round(mapped_links / n_links, 4) if links else 0.0,
            "distinct_canonical_entities": len(distinct_canonical_entities),
            "dedup_entity_approved_count": len(approved_canonical_entities),
            "dedup_entity_approved_rate": round(len(approved_canonical_entities) / n_distinct, 4) if links else 0.0,
            "visual_required_entities": visual_needed_entities,
            "visual_required_approved_count": visual_approved_entities,
            "visual_required_approved_rate": round(visual_approved_entities / n_visual_need, 4) if links else 0.0,
            "backlog_status_counts": dict(sorted(link_status_counts.items())),
        },
        "cross_repo_rescue": {
            "assert_unresolved_matched_in_datawheel": len(rescue_candidates),
            "sample_matches": rescue_candidates[:10],
        },
        "asset_health_audit": {
            "synthetic_in_standard_approved": synthetic_in_approved,
            "native_resolution_below_512": low_res_count,
            "needs_matting": needs_matting_count,
        },
        "template_visual_readiness": template_eval,
        "evaluation_benchmarks_summary": [
            {
                "benchmark_id": b.get("benchmark_id"),
                "name": b.get("name"),
                "scale": b.get("scale"),
            }
            for b in (datawheel_data.get("evaluation_benchmarks") or [])
        ],
        "artifacts": {
            "unified_standard_images": {"path": str(unified_path), "sha256": sha256_file(unified_path)},
            "cross_repo_rescue_candidates": {"path": str(rescue_path), "sha256": sha256_file(rescue_path)},
        },
    }
    atomic_write_json(report_path, report)
    return report


def build_demo_asset_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    """Builds synthetic Assert + Datawheel manifest fixtures for offline zero-dependency tests."""
    assert_data = {
        "present": True,
        "assets": [
            {
                "asset_id": "sha256_demo_logo_ford",
                "sha256": "demo_logo_ford_sha",
                "source_entity_id": "ip_ford",
                "canonical_entity_id": "brand:ford",
                "name_en": "Ford",
                "name_zh": "福特汽车",
                "asset_kind": "brand_logo",
                "local_path": "sch96_ip_supplement/brands/ip_ford.png",
                "review_status": "approved_for_declared_reference_kind",
                "is_synthetic_image": False,
                "width": 960,
                "height": 346,
            },
            {
                "asset_id": "sha256_demo_pkmn_025",
                "sha256": "demo_pkmn_025_sha",
                "source_entity_id": "kb_0025_pikachu",
                "canonical_entity_id": "pokemon:0025:pikachu",
                "name_en": "pikachu",
                "name_zh": "皮卡丘",
                "asset_kind": "pokemon_artwork",
                "local_path": "assets/standard_images/pokemon_artwork/0025_pikachu/source.png",
                "review_status": "identity_verified_pending_visual_review",
                "is_synthetic_image": False,
                "width": 475,
                "height": 475,
                "quality_flags": ["native_resolution_below_512"],
            },
        ],
        "links": [
            {
                "entity_id": "ip_ford",
                "title": "Ford",
                "source_domain": "brand",
                "image_route": "official_logo",
                "priority": "P0",
                "canonical_entity_id": "brand:ford",
                "candidate_asset_ids": ["sha256_demo_logo_ford"],
                "approved_asset_ids": ["sha256_demo_logo_ford"],
                "status": "approved_reference",
            },
            {
                "entity_id": "kb_0025_pikachu",
                "title": "pikachu",
                "source_domain": "pk_dex",
                "image_route": "official_artwork",
                "priority": "P1",
                "canonical_entity_id": "pokemon:0025:pikachu",
                "candidate_asset_ids": ["sha256_demo_pkmn_025"],
                "approved_asset_ids": [],
                "status": "identity_verified_pending_visual_review",
            },
            {
                "entity_id": "kb_0999_nike",
                "title": "Nike Swoosh",
                "source_domain": "brand",
                "image_route": "official_logo",
                "priority": "P0",
                "canonical_entity_id": None,
                "candidate_asset_ids": [],
                "approved_asset_ids": [],
                "status": "needs_identity_review",
            },
        ],
        "approved_refs": [
            {
                "entity_id": "ip_ford",
                "canonical_entity_id": "brand:ford",
                "asset_ids": ["sha256_demo_logo_ford"],
                "is_synthetic_image": False,
            }
        ],
        "sports_items": [],
        "sch96_entities": [],
    }
    datawheel_data = {
        "present": True,
        "items": [
            {
                "source_manifest": "brand_logos.json",
                "domain": "brand_logo",
                "canonical_entity_id": "brand:ford",
                "slug": "ford",
                "name_en": "Ford",
                "name_zh": "福特",
                "local_path": "assets/brand_logos/icons/ford.svg",
                "is_synthetic_image": False,
            },
            {
                "source_manifest": "brand_logos.json",
                "domain": "brand_logo",
                "canonical_entity_id": "brand:nike",
                "slug": "nike",
                "name_en": "Nike",
                "name_zh": "耐克",
                "local_path": "assets/brand_logos/icons/nike.svg",
                "is_synthetic_image": False,
            },
        ],
        "visual_index_domains": {"official_flags": 271},
    }
    return assert_data, datawheel_data


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assert-manifest-dir", type=Path, default=None)
    parser.add_argument("--datawheel-manifest-dir", type=Path, default=None)
    parser.add_argument("--template-registry", type=Path, default=None)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.demo:
        assert_data, datawheel_data = build_demo_asset_inputs()
    else:
        assert_data = load_assert_manifests(args.assert_manifest_dir)
        datawheel_data = load_datawheel_manifests(args.datawheel_manifest_dir)
        if not assert_data["present"] and not datawheel_data["present"]:
            raise SystemExit(
                "Specify --demo or at least one valid --assert-manifest-dir / --datawheel-manifest-dir."
            )

    templates = (
        list(iter_records_stream([args.template_registry]))
        if (args.template_registry and args.template_registry.exists())
        else None
    )
    report = align_and_evaluate_standard_assets(
        assert_data=assert_data,
        datawheel_data=datawheel_data,
        output_dir=args.output_dir,
        template_records=templates,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
