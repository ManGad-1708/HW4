"""fetch_text.py -- OPTIONAL. Adds prospectus / annual-report text embeddings to external.parquet.
Run once, online, on your own machine (needs internet to SEC EDGAR and Hugging Face):

    pip install numpy pandas pyarrow sentence-transformers torch
    python fetch_text.py            # set UA below (or the SEC_UA environment variable) first

What it does, per company in data/companies.csv:
  * ipo_2025H2 / ipo_2026: the latest S-1, S-1/A, F-1 or F-1/A filed strictly BEFORE the listing date
    (information published before the IPO, as the handout allows) that contains the full prospectus
    (amendments that only add exhibits, under 20,000 words, are skipped); section = Prospectus Summary.
  * established: the latest 10-K / 20-F filed before 2025-06-30, so the same text is legal at every
    simulated decision date in backtest.py and at 2 March 2026; section = Item 1 Business / Item 4.
  * Sections are found by their heading lines (not by cross-references or table-of-contents entries);
    boilerplate paragraphs (forward-looking statements, "this summary highlights ...", definitions of
    "we"/"us") and table rows are dropped.
  * Takes the first ~1,500 words of that section, masks the company's own name and ticker,
    embeds 300-word chunks with BAAI/bge-base-en-v1.5 at the pinned revision (run locally) and
    mean-pools them into one unit vector (768 numbers).
  * Writes columns to external.parquet: text_form, text_date, text_accession, text_section, text_words, emb.
    Extracted text is saved to text_cache/ so you can eyeball it, and every downloaded EDGAR file is kept
    (gzipped) in text_cache/raw/, so a rerun works offline (do not commit that folder).
No model is ever asked what it knows about a company: the encoder only turns filing text into numbers.
"""
import gzip
import html
import json
import os
import re
import time
import urllib.request

import numpy as np
import pandas as pd

UA = "Your Name your.email@example.com"          # <-- SEC requires your real name and email
UA = os.environ.get("SEC_UA", UA)               # or set it in the SEC_UA environment variable
MODEL, REVISION = "BAAI/bge-base-en-v1.5", "70e8c52057794ed37381f7da00a03097927500a7"
ESTABLISHED_CUTOFF = "2025-06-30"
N_WORDS, CHUNK = 1500, 300
MIN_PROSPECTUS_WORDS = 20000                    # shorter registration filings are exhibit-only amendments
CACHE = "text_cache"
RAW = os.path.join(CACHE, "raw")
REG_FORMS = {"S-1", "S-1/A", "F-1", "F-1/A"}
ANNUAL_FORMS = {"10-K", "20-F"}


def get(url, binary=False):
    """Download once; later calls (and reruns) read the gzipped copy in text_cache/raw/."""
    path = os.path.join(RAW, re.sub(r"[^A-Za-z0-9._-]", "_", url.split("://", 1)[1]) + ".gz")
    if os.path.exists(path):
        with gzip.open(path, "rb") as fh:
            data = fh.read()
    else:
        if "example.com" in UA:
            raise RuntimeError("not cached and no real User-Agent set (UA / SEC_UA): " + url)
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                time.sleep(0.15)                # stay well below 10 requests/second
                break
            except Exception as e:              # noqa: BLE001
                print("   retry", attempt + 1, url, e)
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(url)
        os.makedirs(RAW, exist_ok=True)
        with gzip.open(path, "wb") as fh:
            fh.write(data)
    return data if binary else data.decode("utf-8", errors="ignore")


def filings(cik):
    """All filings (recent + older pages) as a DataFrame: form, filingDate, accessionNumber, primaryDocument."""
    j = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    frames = [pd.DataFrame(j["filings"]["recent"])]
    for extra in j["filings"].get("files", []):
        frames.append(pd.DataFrame(json.loads(get("https://data.sec.gov/submissions/" + extra["name"]))))
    df = pd.concat(frames, ignore_index=True)
    return df[["form", "filingDate", "accessionNumber", "primaryDocument"]]


def candidates(df, forms, before):
    d = df[df.form.isin(forms) & (df.filingDate < before) & df.primaryDocument.str.contains(r"\.htm", case=False)]
    return d.sort_values(["filingDate", "accessionNumber"], ascending=False)


def to_text(raw):
    """HTML -> text with one block (paragraph, table cell, list item, heading) per line."""
    raw = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?is)<ix:header>.*?</ix:header>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>|</td>|</th>|</li>|</h\d>|</table>", "\n", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    t = html.unescape(html.unescape(raw))
    t = re.sub(r"[​‌‍﻿]", "", t).replace("\xa0", " ")
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    return "\n".join(l.strip() for l in t.split("\n") if l.strip())


def numbers_density(s):
    words = s.split()
    return sum(bool(re.fullmatch(r"[\d,.$()%\-–—]+", w)) for w in words) / max(len(words), 1)


def lines_of(text):
    """Text lines, with split headings ("Item 1." + "Business" in two cells) joined."""
    lines, out = text.split("\n"), []
    i = 0
    while i < len(lines):
        l = lines[i]
        if re.fullmatch(r"(?i)(part\s+i\W*)?items?\s*\d+[a-z]?\s*[.:\-–—]?", l) and i + 1 < len(lines):
            l = l + " " + lines[i + 1]; i += 1
        out.append(l); i += 1
    return out


BOILER = re.compile(r"(?i)^table of contents$|^\(?\d+\)?$")      # page furniture (whole lines)


BOILER_SENT = re.compile(                                          # boilerplate (whole sentences)
    r"(?i)before (making|deciding|you decide)|as used in this (prospectus|report|annual)"
    r"|(the terms|references to) [“\"]?(we|us|our)\b|industry and market data|market and industry data"
    r"|high degree of risk|lose (part or )?all of your investment|materially and adversely affected"
    r"|forward\s*[-‑ ]?\s*looking|private securities litigation|this summary|summary (highlights|is not complete|does not"
    r"|contains selected|provides a brief)|does not contain all|important to you|read (this|the|our) (entire|following"
    r"|whole)|entire prospectus|this prospectus|information (that )?you should consider|context (otherwise )?requires"
    r"|unless otherwise|refers? to\b.{0,80}[“\"]|[“\"]\s*(we|us|our|company)\s*[,”\"]|[“\"][^”\"]{1,60}[”\"]\s*,?\s*(are|is"
    r"|refers?|means)\s+to\b|[“\"]\s*(risk factors|management[’']s discussion|business\b|prospectus summary|use of proceeds"
    r"|capitalization|underwriting|description of)|incorporated (herein )?by reference|free of charge|website"
    r"|telephone|glossary of terms|should be read in conjunction|are defined in|neither we nor the underwriters"
    r"|investors are cautioned|voluntary disclosures|methodolog|pro forma basis")


def clean(lines):
    """Drop table rows (mostly numbers) and very short lines, then boilerplate sentences."""
    keep = [l for l in lines if len(l.split()) >= 4 and not BOILER.search(l) and numbers_density(l) < 0.25]
    sents = re.split(r"(?<=[.!?])[”\"]?\s+(?=[A-Z“\"•(])", " ".join(keep))
    return " ".join(s for s in sents if not BOILER_SENT.search(s))


def is_heading(l):
    return len(l.split()) <= 12


def find_section(lines, start, end, max_lines=4000, min_words=300, require_end=True, squash=False):
    """The first body of >= min_words that starts at a heading line matching `start` and (if require_end) ends at
    the next heading matching `end`; table-of-contents entries and cross-references give tiny bodies and are
    skipped. Failing that, the longest body. squash=True matches headings with all spaces removed (small-caps
    markup splits words: "B USINESS", "Busines s")."""
    key = (lambda l: re.sub(r"\s+", "", l)) if squash else (lambda l: l)
    best = ""
    for i, l in enumerate(lines):
        if not (is_heading(l) and re.search(start, key(l), flags=re.I)):
            continue
        j, closed = i + 1, False
        while j < len(lines) and j < i + max_lines:
            if is_heading(lines[j]) and re.search(end, key(lines[j]), flags=re.I):
                closed = True; break
            j += 1
        body = clean(lines[i + 1: j])
        if (closed or not require_end) and len(body.split()) >= min_words:
            return body
        if len(body.split()) > len(best.split()):
            best = body
    return best


# annual-report headings are matched with spaces removed (squash=True)
ANNUAL_START = r"^(parti\W*)?items?1(and2)?\W*business"
ANNUAL_END = r"^items?(1a\W*risk|1b\W*unresolved|1c\W*cyber|2\W*propert|3\W*legal)"
F20_START = r"^item4\W*informationonthecompany"
F20_END = r"^item(4a\W*unresolved|5\W*operating)"
PROSP_START = r"^(prospectus\s+)?summary$"
PROSP_END = (r"^(the\s+offering|summary\s+risk\s+factors|risk\s+factors(\s+summary)?|summary\s+of\s+(the\s+)?"
             r"(principal\s+|material\s+|key\s+|certain\s+)?risk|risks?\s+(related|associated)\s+(to|with)"
             r"|.*\brisk\s+factors$|summary\s+.*financial|.*implications\s+of\s+being|(our\s+)?corporate\s+information"
             r"|recent\s+developments)")
# one filer whose 20-F is a converted PDF annual report without Item headings: its business section's title
SECTION_HINTS = {"S093": (r"^ourholisticapproachtolithography$", r"^ourmarketplace$")}


def extract(text, kind, stock_id=None):
    """Returns (section label, first N_WORDS words of that section)."""
    lines = lines_of(text)
    if kind == "annual":
        tries = [("item1", ANNUAL_START, ANNUAL_END, True, True), ("item4", F20_START, F20_END, True, True),
                 ("business", r"^business(summary|description|overview)?$",
                  r"^(properties|legalproceedings|riskfactors)$", True, True),
                 ("overview", r"^overview$", r"^$", False, False)]
    else:
        tries = [("summary", PROSP_START, PROSP_END, True, False),
                 ("overview", r"^overview$", r"^(the\s+offering|.*\brisk\s+factors|management)$", True, False),
                 ("business", r"^business$", r"^(management|executive\s+officers.*)$", True, False)]
    if stock_id in SECTION_HINTS:
        tries = [("hint",) + SECTION_HINTS[stock_id] + (False, True)] + tries
    for label, sp, ep, req, sq in tries:
        s = find_section(lines, sp, ep, max_lines=4000 if req else 1500, require_end=req, squash=sq)
        if len(s.split()) >= 300:
            return label, " ".join(s.split()[:N_WORDS])
    # last resort: prose paragraphs (>= 25 words, not boilerplate) after the cover pages
    prose = [l for l in lines[len(lines) // 20:] if len(l.split()) >= 25]
    return "prose", " ".join(clean(prose).split()[:N_WORDS])


GENERIC = set("""advanced micro devices analog research energy scientific health networks global technologies technology
systems solutions group holdings holding international financial services partners therapeutics pharma pharmaceuticals
medical biosciences medicines infrastructure mining refining silver rare earths americas space exploration aerospace
defense applied first central commercial american express home intuitive surgical general data software platforms
communications automation education insurance transportation logistics smart green land life imaging dental park air
black rock coffee station innovations shoulder intelligence blockchain mobile metal resources square sciences chicago
miami carolina boston coastal south north company corp corporation incorporated limited the and one new""".split())
ALIASES = {"S010": ["JPMorganChase", "JPMorgan"], "S020": ["Intuitive"], "S054": ["Citi"], "S058": ["BMS"],
           "S073": ["John Deere"], "S087": ["BD"], "S107": ["NielsenIQ"], "S192": ["SpaceX"]}   # short names not derivable from the EDGAR name
SEP = r"(?:\s*&\s*|\s+and\s+|[\s\-‐‑–]+)"
SUFFIX = (r"(?:[\s,&]+(?:and\s+)?(?:inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|n\.?v"
          r"|holdings?|group)\b\.?)*")


def mask(text, name, ticker, stock_id=None):
    """Replace the company's own name (full name, its first two words, its distinctive words, known short
    aliases) and ticker with 'the Company'. Name matches must start with a capital letter."""
    sub = lambda pat, s: re.sub(pat, lambda m: "the Company" if m.group()[0].isupper() else m.group(), s, flags=re.I)
    core = re.sub(r"(?i)[,.]?\s*\b(inc|corp|corporation|co|company|ltd|limited|plc|llc|n\.?v|holdings?|group|s\.a"
                  r"|/[a-z]{2})\b\.?", " ", str(name))
    words = [w.strip(".,") for w in re.split(r"[\s/]+", re.sub(r"[\s,&/.]+$", "", core)) if w.strip(".,&")]
    phrases = [words] + ([words[:2]] if len(words) >= 3 else [])
    for ws in phrases:
        if len(" ".join(ws)) >= 2:
            pat = SEP.join(re.escape(w) for w in ws)
            text = sub(r"(?<![\w&])(?:the\s+)?" + pat + SUFFIX + r"(?:[’']s)?(?![\w&])", text)
    toks = {t for w in words for t in re.split(r"[\-&]+", w) if len(t) >= 3 and t.lower() not in GENERIC}
    for w in sorted(toks | set(ALIASES.get(stock_id, [])), key=len, reverse=True):
        stem = re.escape(w[:-1]) + r"[’']?" + re.escape(w[-1]) if w.lower().endswith("s") else re.escape(w)
        text = sub(r"\b" + stem + r"(?:[’']s)?\b", text)
    for t in {str(ticker), str(ticker).split("-")[0]}:
        if t != "nan" and len(t) >= 3:          # tickers: case-sensitive; 1-2 letter tickers clash with words
            text = re.sub(r"\b" + re.escape(t) + r"\b", "the Company", text)
    return re.sub(r"\b(the|The) the Company\b", "the Company", text)


def choose_filing(df, r):
    """(filing row, kind, document text) for one company, or (None, kind, None)."""
    if r.status == "established":
        c = candidates(df, ANNUAL_FORMS, ESTABLISHED_CUTOFF).head(1); kind = "annual"
    else:
        c = candidates(df, REG_FORMS, r.listing_date).head(8); kind = "prospectus"
    best = (None, kind, None)
    for f in c.itertuples():
        acc = f.accessionNumber.replace("-", "")
        text = to_text(get(f"https://www.sec.gov/Archives/edgar/data/{int(r.sec_cik)}/{acc}/{f.primaryDocument}"))
        if best[0] is None or len(text.split()) > len(best[2].split()):
            best = (f, kind, text)
        if kind == "annual" or len(text.split()) >= MIN_PROSPECTUS_WORDS:
            return f, kind, text
    return best


def main():
    os.makedirs(CACHE, exist_ok=True)
    c = pd.read_csv("data/companies.csv")
    ext = pd.read_parquet("external.parquet")
    for col in ["emb", "text_form", "text_date", "text_accession", "text_section", "text_words"]:
        ext = ext.drop(columns=col, errors="ignore")
    rows = []
    for r in c.itertuples():
        cache = os.path.join(CACHE, f"{r.stock_id}.txt")
        meta = dict(stock_id=r.stock_id, text_form=None, text_date=None, text_accession=None,
                    text_section=None, text_words=0)
        try:
            f, kind, doc = choose_filing(filings(int(r.sec_cik)), r)
            if f is None:
                print(f"{r.stock_id} {r.ticker}: no suitable filing"); rows.append(meta); continue
            sec, body = extract(doc, kind, r.stock_id)
            txt = mask(body, r.company_name, r.ticker, r.stock_id)
            with open(cache, "w", encoding="utf-8") as fh:
                fh.write(txt)
            meta.update(text_form=f.form, text_date=f.filingDate, text_accession=f.accessionNumber,
                        text_section=sec, text_words=len(txt.split()))
            print(f"{r.stock_id} {str(r.ticker):6s} {f.form:6s} {f.filingDate} {sec:8s} {meta['text_words']:5d} words"
                  f" | {txt[:90]!r}")
        except Exception as e:                  # noqa: BLE001
            print(f"{r.stock_id} {r.ticker}: FAILED {e}")
        rows.append(meta)
    meta = pd.DataFrame(rows)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL, revision=REVISION, device="cpu")
    embs = []
    for r in meta.itertuples():
        cache = os.path.join(CACHE, f"{r.stock_id}.txt")
        if r.text_words < 100 or not os.path.exists(cache):
            embs.append(None); continue
        with open(cache, encoding="utf-8") as fh:
            words = fh.read().split()
        chunks = [" ".join(words[i: i + CHUNK]) for i in range(0, len(words), CHUNK)]
        e = model.encode(chunks, normalize_embeddings=True, batch_size=8).mean(0)
        embs.append((e / np.linalg.norm(e)).astype("float32").tolist())
    meta["emb"] = embs
    out = ext.merge(meta, on="stock_id", how="left")
    out.to_parquet("external.parquet", index=False)
    ok = out.emb.notna().sum()
    print(f"\nwrote external.parquet: {ok}/{len(out)} companies have text embeddings")
    print("missing:", out.loc[out.emb.isna(), "stock_id"].tolist())
    print("sections:", out.text_section.value_counts(dropna=False).to_dict())
    print(f"size: {os.path.getsize('external.parquet') / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
