import json
import random
import re
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

from tqdm import tqdm

from src.config import (
    DATA_DIR,
    GESETZE_DIR,
    OPENLEGALDATA_DIR,
    RII_DIR,
    FOBBE_DIR,
    LEGAL_COMMONS_DIR,
    DIP_DIR,
    GESP_DIR,
    AI_GENERATED_DIR,
    PROCESSED_DIR,
    TEST_SPLIT,
    RANDOM_SEED,
    MAX_DATE,
    SENTENCE_CACHE_PATH,
)
from src.utils.mining import logger, find_xml_files
from src.utils.nlp_utils import (
    extract_text_from_xml,
    sentence_segment,
    is_boilerplate,
)

MAX_DATE_PARSE = date.fromisoformat(MAX_DATE)


def _parse_gesetze_date(xml_content: str) -> date | None:
    match = re.search(r'<ausfertigung-datum[^>]*>(\d{4}-\d{2}-\d{2})</ausfertigung-datum>', xml_content)
    if match:
        return date.fromisoformat(match.group(1))
    root = ElementTree.fromstring(xml_content)
    norm = root.find("norm")
    if norm is not None:
        meta = norm.find("metadaten")
        if meta is not None:
            el = meta.find("ausfertigung-datum")
            if el is not None and el.text:
                try:
                    return date.fromisoformat(el.text.strip())
                except ValueError:
                    pass
    return None


def extract_human_gesetze() -> list[dict]:
    texts = []
    excluded = 0
    for xml_file in find_xml_files(GESETZE_DIR):
        try:
            content = xml_file.read_text(encoding="utf-8", errors="replace")
            doc_date = _parse_gesetze_date(content)
            if doc_date is not None and doc_date > MAX_DATE_PARSE:
                excluded += 1
                continue
            group_id = f"gesetze__{xml_file.stem}"
            paragraphs = extract_text_from_xml(content)
            for p in paragraphs:
                if not is_boilerplate(p):
                    texts.append({"text": p, "label": 0, "source": "gesetze", "group_id": group_id})
        except Exception as e:
            logger.warning(f"Error parsing {xml_file}: {e}")
    if excluded:
        logger.info(f"  Excluded {excluded} Gesetze documents dated after {MAX_DATE}")
    return texts


def extract_human_openlegaldata(max_docs: int = 100_000) -> list[dict]:
    cache_path = OPENLEGALDATA_DIR / "hf_dataset"
    texts = []
    excluded = 0
    if not cache_path.exists():
        logger.warning("OpenLegalData HF cache not found, run --mine --openlegaldata first")
        return texts
    try:
        from datasets import load_from_disk
        dataset = load_from_disk(str(cache_path))
        has_md = "markdown_content" in dataset.column_names
        has_content = "content" in dataset.column_names
        has_date = "date" in dataset.column_names
    except Exception as e:
        logger.warning(f"Cannot load OpenLegalData dataset: {e}")
        return texts
    dataset = dataset.shuffle(seed=RANDOM_SEED)
    for idx, sample in enumerate(dataset):
        if idx >= max_docs:
            break
        content = (sample.get("markdown_content") or sample.get("content", "")) if has_md or has_content else ""
        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="replace")
        if has_date:
            doc_date = sample.get("date", None)
            if doc_date is not None:
                try:
                    d = date.fromisoformat(str(doc_date)[:10])
                    if d > MAX_DATE_PARSE:
                        excluded += 1
                        continue
                except ValueError:
                    pass
        clean = re.sub(r"<[^>]+>", " ", content)
        clean = re.sub(r"\s+", " ", clean).strip()
        if len(clean) >= 100:
            texts.append({"text": clean, "label": 0, "source": "openlegaldata", "group_id": f"openlegaldata__{idx}"})
    if excluded:
        logger.info(f"  Excluded {excluded} OpenLegalData documents dated after {MAX_DATE}")
    return texts

def extract_human_rii(limit: int | None = None) -> list[dict]:
    cache_path = RII_DIR / "judgements.jsonl"
    texts = []
    if cache_path.exists():
        with open(cache_path, encoding="utf-8", errors="replace") as f:
            all_lines = [line for line in f]
        rng = random.Random(RANDOM_SEED)
        rng.shuffle(all_lines)
        for idx, line in enumerate(all_lines):
            if limit and len(texts) >= limit:
                break
            try:
                row = json.loads(line)
                text = row.get("text", "")
                if len(text) >= 100:
                    texts.append({"text": text, "label": 0, "source": "rii", "group_id": f"rii__{idx}"})
            except json.JSONDecodeError:
                continue
    return texts


def extract_human_fobbe() -> list[dict]:
    texts = []
    cache_dir = FOBBE_DIR / "cache_sentences"
    if not cache_dir.exists():
        logger.warning("Fobbe cache_sentences not found, run presplit_cache.py first")
        return texts
    for cache_file in sorted(cache_dir.glob("*.jsonl")):
        with open(cache_file, encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                try:
                    row = json.loads(line)
                    text = row.get("text", "")
                    source = row.get("source", f"fobbe_{cache_file.stem}")
                    if len(text) >= 20:
                        texts.append({"text": text, "label": 0, "source": source, "pre_split": True, "group_id": f"fobbe__{cache_file.stem}__{idx}"})
                except json.JSONDecodeError:
                    continue
    return texts


def extract_human_dip() -> list[dict]:
    texts = []
    for name in ("drucksache_text", "plenarprotokoll_text"):
        cache = DIP_DIR / f"{name}.jsonl"
        if not cache.exists():
            continue
        with open(cache, encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                try:
                    row = json.loads(line)
                    text = row.get("text", "")
                    if len(text) >= 100:
                        texts.append({"text": text, "label": 0, "source": f"dip_{name}", "group_id": f"dip__{name}__{idx}"})
                except json.JSONDecodeError:
                    continue
    return texts


def extract_human_gesp() -> list[dict]:
    texts = []
    cache = GESP_DIR / "texts.jsonl"
    if not cache.exists():
        return texts
    with open(cache, encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            try:
                row = json.loads(line)
                text = row.get("text", "")
                if len(text) >= 100:
                    texts.append({"text": text, "label": 0, "source": f"gesp_{row.get('state','unknown')}", "group_id": f"gesp__{idx}"})
            except json.JSONDecodeError:
                continue
    return texts


def extract_human_legal_commons() -> list[dict]:
    texts = []
    cache_dir = LEGAL_COMMONS_DIR / "cache_sentences"
    if not cache_dir.exists():
        logger.warning("Legal Commons cache_sentences not found, run presplit_cache.py first")
        return texts
    for cache_file in sorted(cache_dir.glob("*.jsonl")):
        with open(cache_file, encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                try:
                    row = json.loads(line)
                    text = row.get("text", "")
                    source = row.get("source", "legal_commons")
                    if len(text) >= 20:
                        texts.append({"text": text, "label": 0, "source": source, "pre_split": True, "group_id": f"legal_commons__{cache_file.stem}__{idx}"})
                except json.JSONDecodeError:
                    continue
    return texts


def extract_ai_texts() -> list[dict]:
    texts = []
    for jsonl_file in AI_GENERATED_DIR.glob("*.jsonl"):
        with open(jsonl_file, encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                try:
                    data = json.loads(line)
                    response = data.get("response", "")
                    texts.append({
                        "text": response,
                        "label": 1,
                        "source": f"ai_{data.get('model','unknown')}",
                        "model": data.get("model", ""),
                        "temperature": data.get("temperature", 0),
                        "group_id": f"ai__{jsonl_file.stem}__{idx}",
                    })
                except json.JSONDecodeError:
                    continue
    return texts


def deduplicate(records: list[dict]) -> list[dict]:
    seen_texts = set()
    unique = []
    for rec in records:
        text = rec["text"].strip().lower()
        if text not in seen_texts:
            seen_texts.add(text)
            unique.append(rec)
    return unique


def sentence_split_records(records: list[dict], batch_size: int = 1024) -> list[dict]:
    already_split = []
    to_split = []
    for r in records:
        if r.pop("pre_split", False):
            already_split.append(r)
        else:
            to_split.append(r)
    if not to_split:
        return already_split
    logger.info(f"Sentence splitting {len(to_split)} records with spaCy sentencizer...")
    import spacy
    nlp = spacy.blank("de")
    nlp.max_length = 10_000_000
    nlp.add_pipe("sentencizer")
    texts_with_records = [(r["text"], r) for r in to_split]
    split_records = []
    from tqdm import tqdm
    for doc, record in tqdm(
        nlp.pipe(texts_with_records, batch_size=batch_size, as_tuples=True),
        total=len(to_split),
        desc="Sentence splitting",
    ):
        for sent in doc.sents:
            s = sent.text.strip()
            if len(s) >= 20:
                split_records.append({**record, "text": s})
    return split_records + already_split


def _load_sentence_cache() -> list[dict] | None:
    if not SENTENCE_CACHE_PATH.exists():
        return None
    logger.info(f"Loading sentence cache from {SENTENCE_CACHE_PATH}...")
    records = []
    with open(SENTENCE_CACHE_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    logger.info(f"Loaded {len(records)} cached sentences")
    return records


def _save_sentence_cache(records: list[dict]):
    logger.info(f"Saving sentence cache to {SENTENCE_CACHE_PATH}...")
    with open(SENTENCE_CACHE_PATH, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info(f"Cached {len(records)} sentences")


def build_dataset(use_openlegaldata: bool = False, use_rii: bool = False,
                  use_fobbe: bool = False, use_legal_commons: bool = False,
                  use_dip: bool = False, use_gesp: bool = False,
                  force_rebuild: bool = False):
    random.seed(RANDOM_SEED)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not force_rebuild:
        cached = _load_sentence_cache()
        if cached is not None:
            all_records = cached
            logger.info(f"Skipping extraction, dedup, and sentence splitting ({len(all_records)} cached sentences)")
            unique_groups = list(set(rec["group_id"] for rec in all_records))
            random.shuffle(unique_groups)
            split_idx = int(len(unique_groups) * TEST_SPLIT)
            test_groups = set(unique_groups[:split_idx])
            train_groups = set(unique_groups[split_idx:])
            _write_splits(all_records, train_groups, test_groups)
            return

    human_records = []
    logger.info("Extracting human texts from Gesetze...")
    human_records.extend(extract_human_gesetze())
    logger.info(f"  Gesetze: {len(human_records)} paragraphs")

    if use_openlegaldata:
        logger.info("Extracting human texts from OpenLegalData...")
        human_records.extend(extract_human_openlegaldata())
        logger.info(f"  OpenLegalData: {len(human_records)} paragraphs cumulative")

    if use_rii:
        logger.info("Extracting human texts from Rechtsprechung-im-Internet...")
        human_records.extend(extract_human_rii())
        logger.info(f"  RII: {len(human_records)} paragraphs cumulative")

    if use_fobbe:
        logger.info("Extracting human texts from Fobbe datasets...")
        human_records.extend(extract_human_fobbe())
        logger.info(f"  Fobbe: {len(human_records)} paragraphs cumulative")

    if use_legal_commons:
        logger.info("Extracting human texts from Legal Commons...")
        human_records.extend(extract_human_legal_commons())
        logger.info(f"  Legal Commons: {len(human_records)} paragraphs cumulative")

    if use_dip:
        logger.info("Extracting human texts from DIP Bundestag...")
        human_records.extend(extract_human_dip())
        logger.info(f"  DIP: {len(human_records)} paragraphs cumulative")

    if use_gesp:
        logger.info("Extracting human texts from GESP state courts...")
        human_records.extend(extract_human_gesp())
        logger.info(f"  GESP: {len(human_records)} paragraphs cumulative")

    logger.info(f"Total human paragraphs: {len(human_records)}")

    logger.info("Extracting AI texts...")
    ai_records = extract_ai_texts()
    logger.info(f"Total AI responses: {len(ai_records)}")

    all_records = human_records + ai_records
    logger.info(f"Total records before dedup: {len(all_records)}")

    all_records = deduplicate(all_records)
    logger.info(f"Total records after dedup: {len(all_records)}")

    all_records = sentence_split_records(all_records)
    logger.info(f"Total sentences after splitting: {len(all_records)}")

    human_records = [r for r in all_records if r["label"] == 0]
    ai_records = [r for r in all_records if r["label"] == 1]
    n_ai = len(ai_records)
    n_human = len(human_records)
    if n_ai > 0 and n_human > n_ai:
        logger.info(f"Downsampling human sentences from {n_human} to {n_ai} (1:1 ratio)")
        random.seed(RANDOM_SEED)
        human_records = random.sample(human_records, n_ai)
        logger.info(f"Human sentences after downsampling: {len(human_records)}")

    all_records = human_records + ai_records

    _save_sentence_cache(all_records)

    unique_groups = list(set(rec["group_id"] for rec in all_records))
    random.shuffle(unique_groups)
    split_idx = int(len(unique_groups) * TEST_SPLIT)
    test_groups = set(unique_groups[:split_idx])
    train_groups = set(unique_groups[split_idx:])
    _write_splits(all_records, train_groups, test_groups)

def _write_splits(all_records: list[dict], train_groups: set, test_groups: set):
    train_records = [r for r in all_records if r["group_id"] in train_groups]
    test_records = [r for r in all_records if r["group_id"] in test_groups]

    train_path = PROCESSED_DIR / "train.jsonl"
    test_path = PROCESSED_DIR / "test.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for rec in train_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(test_path, "w", encoding="utf-8") as f:
        for rec in test_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    label_counts = {0: 0, 1: 0}
    for rec in all_records:
        label_counts[rec["label"]] = label_counts.get(rec["label"], 0) + 1

    logger.info("=" * 50)
    logger.info("Dataset complete:")
    logger.info(f"  Train: {len(train_records)} sentences -> {train_path}")
    logger.info(f"  Test:  {len(test_records)} sentences -> {test_path}")
    logger.info(f"  Human (0): {label_counts.get(0, 0)}")
    logger.info(f"  AI (1):   {label_counts.get(1, 0)}")
    logger.info("=" * 50)


if __name__ == "__main__":
    build_dataset()
