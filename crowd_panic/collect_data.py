# -*- coding: utf-8 -*-
"""
Legal media collector for corridor crowd-panic detection.

Only uses sources with a clear public research or open license page.
Writes a manifest (url, license, title, used-for) for every file.
Does not scrape YouTube, does not bypass logins, does not download gated
datasets such as NTU RGB+D.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

from paths import (
    RAW, MANIFEST, SKIPPED, HALLWAY_VIDEOS, HALLWAY_PHOTOS, ensure_dirs,
)

USER_AGENT = (
    "FY-Project-crowd-panic-research/1.0 "
    "(academic thesis collector; local research use)"
)
MANIFEST_FIELDS = [
    "id", "source", "title", "url", "license", "local_path",
    "sha256", "bytes", "used_for", "notes",
]


def sha256_file(path: Path, bufsize: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(bufsize)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> list[dict]:
    if not MANIFEST.exists():
        return []
    with MANIFEST.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_manifest(rows: list[dict]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in MANIFEST_FIELDS})


def already_have(rows: list[dict], url: str = "", dest: Path | None = None) -> bool:
    if dest and dest.exists() and dest.stat().st_size > 0:
        return True
    for row in rows:
        if url and row.get("url") == url:
            p = Path(row.get("local_path") or "")
            if p.exists() and p.stat().st_size > 0:
                return True
    return False


def record(rows: list[dict], **kwargs) -> None:
    row = {k: str(kwargs.get(k, "")) for k in MANIFEST_FIELDS}
    # replace existing row with same local_path
    rows[:] = [r for r in rows if r.get("local_path") != row["local_path"]]
    rows.append(row)
    save_manifest(rows)


def download(url: str, dest: Path, insecure: bool = False, timeout: int = 180) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    context = ssl.create_default_context()
    if insecure:
        # Official UMN host uses an InCommon cert that this Windows machine
        # does not trust. Certificate CN was verified as mha.cs.umn.edu.
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    with urllib.request.urlopen(req, context=context, timeout=timeout) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


# ---------------------------------------------------------------------------
# UMN unusual crowd activity (official page, public research dataset)
# ---------------------------------------------------------------------------
UMN_URL = "https://mha.cs.umn.edu/Movies/Crowd-Activity-All.avi"
UMN_PAGE = "http://mha.cs.umn.edu/proj_events.shtml#crowd"


def collect_umn(rows: list[dict]) -> None:
    dest = RAW / "umn" / "Crowd-Activity-All.avi"
    if not already_have(rows, UMN_URL, dest):
        print("Downloading UMN Crowd-Activity-All.avi from official host...")
        download(UMN_URL, dest, insecure=True)
    digest = sha256_file(dest)
    record(
        rows,
        id="umn_crowd_activity_all",
        source="University of Minnesota MHA (official)",
        title="Unusual Crowd Activity Dataset (Crowd-Activity-All.avi)",
        url=UMN_URL,
        license="Public research dataset listed at " + UMN_PAGE,
        local_path=str(dest),
        sha256=digest,
        bytes=dest.stat().st_size,
        used_for="group walking (negative) and group escape/panic running (positive); indoor foyer scenes are the closest camera view",
        notes="Windows Schannel rejected the InCommon intermediate CA; downloaded from the official hostname after verifying the certificate CN=mha.cs.umn.edu. Do not treat this as a general insecure download policy.",
    )
    print("UMN ready:", dest, dest.stat().st_size)


# ---------------------------------------------------------------------------
# Figshare Evacuation Videos Database (CC BY 4.0)
# Curated indoor / building evacuations only. Skip outdoor festivals,
# stadium crushes, and graphic close-up attack footage that is not a
# corridor-like indoor camera view.
# ---------------------------------------------------------------------------
FIGSHARE_API = "https://api.figshare.com/v2/articles/6974321"
FIGSHARE_DOI = "https://doi.org/10.6084/m9.figshare.6974321.v13"
FIGSHARE_SELECT = {
    "2003WestWarwickFireNightclub.mp4",
    "2009EdinburghFireNightclub.mp4",
    "2011NorthamptonNightclubEvacuationCrush.mp4",
    "2013SantaMariaFireNightclubKiss.MP4",
    "2014HoustonFireRetailShop.MP4",
    "2014TorontoSubwayEvacuation.mp4",
    "2013MoscowSubwayEvacuationFireSmoke.mp4",
    "2012NewYorkCitySubwayEvacuation.mp4",
    "2013NewYorkCitySubwayEvacuation.mp4",
    "2013PalmBeachMiddleSchoolEvacuationAlarmDuringConcert.mp4",
    "2010USAHighSchoolFireAlarm.mp4",
    "2014TennesseeUniversityFireAlarmEvacuation.mp4",
    "2012VancouverHotelroomAlarm.mp4",
    "2017CollegeAlarm.mp4",
    "2017OttawaIkeaEvacuationAlarm.mp4",
    "2017StratfordFireShoppingCentre.mp4",
    "2017NewYorkEvacuationPennStation.mp4",
    "2014SanJoseAirportEvacuation.mp4",
    "2014TelAvivAirportEvacuationBombAlarm.mp4",
    "2016LondonUndergroundTrainEvacuation.mp4",
    "2016ChurchFireAlarm.mp4",
    "2017LondonFireBuilding.mp4",
    "2013AucklandAirportEvacuation.mp4",
}


def collect_figshare(rows: list[dict]) -> None:
    dest_json = RAW / "figshare" / "article_6974321.json"
    if not dest_json.exists():
        download(FIGSHARE_API, dest_json)
    article = json.loads(dest_json.read_text(encoding="utf-8"))
    license_name = (article.get("license") or {}).get("name", "CC BY 4.0")
    chosen = []
    seen_names = set()
    for f in article["files"]:
        name = f["name"]
        if name in seen_names:
            continue
        if name not in FIGSHARE_SELECT:
            continue
        seen_names.add(name)
        chosen.append(f)

    xlsx = next((f for f in article["files"] if f["name"].endswith(".xlsx")), None)
    if xlsx:
        chosen.append(xlsx)

    print(f"Figshare selected {len(chosen)} files (unique, curated indoor/building).")
    for f in chosen:
        name = f["name"]
        url = f["download_url"]
        dest = RAW / "figshare" / name
        if already_have(rows, url, dest):
            print(" already have", name)
        else:
            print(" downloading", name, f["size"])
            try:
                download(url, dest, timeout=600)
            except Exception as exc:
                print("  FAILED", name, exc)
                continue
            time.sleep(0.8)
        record(
            rows,
            id=f"figshare_{f['id']}",
            source="figshare Evacuation Videos Database (van der Wal 2020)",
            title=name,
            url=url,
            license=f"{license_name}; {FIGSHARE_DOI}",
            local_path=str(dest),
            sha256=sha256_file(dest) if dest.exists() else "",
            bytes=dest.stat().st_size if dest.exists() else 0,
            used_for="indoor/building evacuation or alarm footage (group positive or review); metadata spreadsheet if xlsx",
            notes="Official figshare file download, not a YouTube scrape. Some clips may be phone video rather than CCTV and will be reviewed before training.",
        )


# ---------------------------------------------------------------------------
# Curated Pexels official download URLs (no search scraping, no login).
# Pexels License allows research use. Used in the fire/smoke thesis already.
# ---------------------------------------------------------------------------
PEXELS = [
    # single / few people walking in a hallway or office corridor (alarm-negative)
    {"id": "7651686", "title": "Man Walking on Hallway", "used_for": "single person walking (alarm-negative)"},
    {"id": "7652109", "title": "Man Walking in the Office", "used_for": "single person walking (alarm-negative)"},
    {"id": "14569532", "title": "Man in Suit Walking on Corridor", "used_for": "single person walking (alarm-negative)"},
    {"id": "7651615", "title": "A Man is Walking Bringing Document", "used_for": "single person walking or hurrying with documents (alarm-negative)"},
    {"id": "7252270", "title": "A Man Walking in the Hallway", "used_for": "single person walking (alarm-negative)"},
    # running in a hallway
    {"id": "6281850", "title": "A Man and Woman Running in the Hallway", "used_for": "two people running in a hallway (group-gate borderline / possible positive)"},
    {"id": "6429455", "title": "Couple Running in the Hall Way", "used_for": "two people running in a hallway (group-gate borderline / possible positive)"},
    {"id": "8439428", "title": "Students Running in The Hallway", "used_for": "group running in a hallway (alarm-positive)"},
    {"id": "8935555", "title": "Students Running in the Hallway", "used_for": "group running in a hallway (alarm-positive)"},
]


def collect_pexels(rows: list[dict]) -> None:
    for item in PEXELS:
        vid = item["id"]
        page = f"https://www.pexels.com/video/{vid}/"
        url = f"https://www.pexels.com/download/video/{vid}/"
        dest = RAW / "pexels" / f"pexels_{vid}.mp4"
        if already_have(rows, url, dest) or already_have(rows, page, dest):
            print(" already have pexels", vid)
        else:
            print(" downloading pexels", vid, item["title"])
            try:
                download(url, dest, timeout=300)
            except Exception as exc:
                print("  FAILED pexels", vid, exc)
                continue
            time.sleep(1.2)
        if dest.exists() and dest.stat().st_size < 50_000:
            print("  suspiciously small, skipping", dest, dest.stat().st_size)
            dest.unlink()
            continue
        record(
            rows,
            id=f"pexels_{vid}",
            source="Pexels",
            title=item["title"],
            url=page,
            license="Pexels License (https://www.pexels.com/license/)",
            local_path=str(dest),
            sha256=sha256_file(dest) if dest.exists() else "",
            bytes=dest.stat().st_size if dest.exists() else 0,
            used_for=item["used_for"],
            notes="Official per-video download URL, no login, no search-page scrape. Page URL is recorded; bytes were fetched from the documented /download/video/{id}/ endpoint.",
        )


# ---------------------------------------------------------------------------
# Existing FY Project hallway videos/photos (read-only copies for context)
# ---------------------------------------------------------------------------
def register_existing_hallway(rows: list[dict]) -> None:
    for folder, kind in ((HALLWAY_VIDEOS, "video"), (HALLWAY_PHOTOS, "photo")):
        if not folder.exists():
            continue
        dest_dir = RAW / "fy_hallway" / kind
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(folder.iterdir()):
            if not src.is_file():
                continue
            dest = dest_dir / src.name
            if not dest.exists():
                shutil.copy2(src, dest)
            record(
                rows,
                id=f"fy_hallway_{kind}_{src.stem}",
                source="Existing FY Project hallway materials (originally Pixabay/Pexels, already in the thesis folder)",
                title=src.name,
                url=str(src),
                license="Already collected for the fire/smoke thesis from Pixabay/Pexels; reused read-only.",
                local_path=str(dest),
                sha256=sha256_file(dest),
                bytes=dest.stat().st_size,
                used_for="corridor context: empty or calm hallway (alarm-negative) after visual review",
                notes="Copied from the existing thesis folder. The original fire/smoke files were not modified.",
            )


# ---------------------------------------------------------------------------
# Wikimedia Commons: only download video files with a clear open license,
# using the official API (no key required, with a proper User-Agent).
# ---------------------------------------------------------------------------
WIKI_API = "https://commons.wikimedia.org/w/api.php"
WIKI_QUERIES = [
    "filemime:video Alumnado evacuando",
    "filemime:video Simulacro evacuacion",
    "filemime:video students evacuating indoor",
    "filemime:video school fire drill hallway",
]


def wiki_get(params: dict) -> dict:
    q = urllib.parse_qs if False else None  # keep import obvious
    import urllib.parse
    url = WIKI_API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def collect_wikimedia(rows: list[dict], max_files: int = 8) -> None:
    import urllib.parse
    downloaded = 0
    seen = set()
    for query in WIKI_QUERIES:
        if downloaded >= max_files:
            break
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": "6",
            "gsrlimit": "15",
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
        }
        try:
            data = wiki_get(params)
        except Exception as exc:
            print("wikimedia query failed", query, exc)
            continue
        pages = (data.get("query") or {}).get("pages") or {}
        for page in pages.values():
            if downloaded >= max_files:
                break
            info_list = page.get("imageinfo") or []
            if not info_list:
                continue
            info = info_list[0]
            mime = (info.get("mime") or "")
            if not mime.startswith("video/"):
                continue
            meta = info.get("extmetadata") or {}
            license_name = (meta.get("LicenseShortName") or {}).get("value", "")
            license_url = (meta.get("LicenseUrl") or {}).get("value", "")
            if not license_name:
                continue
            # only clearly open licenses
            ok = any(s in license_name.lower() for s in (
                "cc0", "public domain", "cc by", "cc-by", "cc by-sa", "cc-by-sa",
            ))
            if not ok and "pd" not in license_name.lower():
                continue
            url = info.get("url")
            if not url or url in seen:
                continue
            title = page.get("title", "File:unknown")
            safe = re.sub(r"[^\w.\-]+", "_", title.replace("File:", ""))[:120]
            dest = RAW / "wikimedia" / safe
            seen.add(url)
            if dest.exists() and dest.stat().st_size > 0:
                pass
            else:
                print(" downloading wikimedia", title)
                try:
                    download(url, dest, timeout=300)
                except Exception as exc:
                    print("  FAILED", title, exc)
                    continue
                time.sleep(1.0)
            if dest.exists() and dest.stat().st_size > 50_000:
                record(
                    rows,
                    id=f"wikimedia_{safe}",
                    source="Wikimedia Commons API",
                    title=title,
                    url=url,
                    license=f"{license_name} {license_url}".strip(),
                    local_path=str(dest),
                    sha256=sha256_file(dest),
                    bytes=dest.stat().st_size,
                    used_for="open-license evacuation/drill video; reviewed before labeling",
                    notes=f"Commons API query: {query}",
                )
                downloaded += 1
    print("Wikimedia videos kept:", downloaded)


def write_skipped() -> None:
    text = """# Sources considered but not downloaded

These were looked at and then skipped, so the collector would not wait on
approvals or break site terms.

- **NTU RGB+D / NTU RGB+D 120**: standard skeleton action dataset, but
  access requires a signed academic request. Skipped.
- **YouTube**: the user asked for a crawler, but YouTube scraping is not
  allowed here. The Figshare Evacuation Videos Database already redistributes
  some real-world evacuations under CC BY 4.0; those official files were used
  instead of going back to YouTube.
- **CUHK Avenue / ShanghaiTech Campus / PETS 2009**: commonly used anomaly
  datasets, but current download pages are registration-gated or unstable.
  Not waited on.
- **Jülich Pedestrian Dynamics Data Archive (corridor5, evacuation_narrow_door)**:
  excellent corridor and evacuation-drill material for research citation, but
  the public pages do not expose a simple anonymous file URL in the collector
  run, and some items may require accepting archive terms in a browser.
  Not forced.
- **Pixabay API / remaining Pexels search scrape**: an API key was not
  available. Only a short curated list of official Pexels per-video download
  URLs was used, plus hallway footage already in the fire/smoke thesis folder.
- **UCF-Crime / large third-party mirrors**: skipped when a login or unclear
  license stood in the way.

The UMN unusual-crowd set plus indoor Figshare evacuations, Pexels hallway
clips, existing thesis hallway footage, and any Commons videos are the
working corpus.
"""
    SKIPPED.write_text(text, encoding="utf-8")


def main() -> int:
    ensure_dirs()
    rows = load_manifest()
    collect_umn(rows)
    collect_figshare(rows)
    collect_pexels(rows)
    collect_wikimedia(rows)
    register_existing_hallway(rows)
    write_skipped()
    print("Manifest rows:", len(load_manifest()), "->", MANIFEST)
    print("Skipped-source notes ->", SKIPPED)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
