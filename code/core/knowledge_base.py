"""NutriLoop 本地中文营养与配料知识库引擎（零第三方依赖，BM25 + 中文短语 + 精准词典检索）。"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
import unicodedata
from typing import Any

DEFAULT_KB_PATH = Path(__file__).resolve().parents[1] / "configs" / "knowledge_base" / "nutrition_kb.json"

ALLERGEN_OPTIONS: tuple[str, ...] = (
    "花生",
    "坚果",
    "牛奶/乳制品",
    "大豆",
    "小麦/麸质",
    "鸡蛋",
    "芝麻",
    "海鲜/甲壳类",
)

# 精准致敏原触发词表（精心规避“白砂糖→乳糖”“大豆分离蛋白→鸡蛋”“麦芽糊精→小麦”等误报）
ALLERGEN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "花生": ("花生", "落花生", "花生仁", "花生酱", "花生油", "花生蛋白", "花生碎"),
    "坚果": (
        "坚果", "扁桃仁", "巴旦木", "杏仁", "核桃", "腰果", "开心果",
        "榛子", "榛仁", "夏威夷果", "碧根果", "松子", "松仁", "板栗", "腰果仁", "树坚果",
    ),
    "牛奶/乳制品": (
        "牛奶", "生牛乳", "鲜奶", "纯奶", "牛乳", "全脂乳粉", "脱脂乳粉", "乳粉", "奶粉",
        "乳清", "乳清蛋白", "乳清粉", "稀奶油", "淡奶油", "奶油", "黄油", "无水奶油",
        "干酪", "奶酪", "乳酪", "芝士", "炼乳", "酸奶", "发酵乳", "乳糖", "酪蛋白",
        "酪蛋白酸钠", "全脂奶粉", "脱脂奶粉", "复原乳", "奶片", "奶茶", "奶昔", "乳制品",
    ),
    "大豆": (
        "大豆", "黄豆", "大豆分离蛋白", "大豆蛋白", "大豆磷脂", "大豆油",
        "酱油", "豆腐", "豆干", "豆浆", "豆奶", "豆粉", "豆制品", "腐竹", "毛豆", "大豆膳食纤维",
    ),
    "小麦/麸质": (
        "小麦", "小麦粉", "面粉", "全麦粉", "全麦", "面筋", "谷朊粉",
        "麸质", "小麦淀粉", "大麦", "黑麦", "小麦胚芽",
    ),
    "鸡蛋": (
        "鸡蛋", "全蛋", "全蛋液", "蛋液", "蛋黄", "蛋黄粉", "蛋清",
        "鸡蛋白", "蛋粉", "鸡蛋粉", "咸蛋黄", "卤蛋", "水煮蛋", "煮蛋", "茶叶蛋", "鸡蛋干",
    ),
    "芝麻": ("芝麻", "白芝麻", "黑芝麻", "芝麻酱", "芝麻油", "香油"),
    "海鲜/甲壳类": (
        "海鲜", "甲壳类", "虾仁", "虾皮", "虾粉", "鲜虾", "对虾", "南极磷虾",
        "蟹", "蟹黄", "鱼肉", "鱼糜", "鱼粉", "金枪鱼", "三文鱼", "鳕鱼", "带鱼",
        "鱿鱼", "章鱼", "贝类", "扇贝", "鲍鱼", "蚝油", "鱼露", "柴鱼",
    ),
}

# 用户可能输入的常见过敏原别名映射回标准名称
_ALLERGEN_ALIASES: dict[str, str] = {
    "花生": "花生",
    "坚果": "坚果",
    "树坚果": "坚果",
    "核桃": "坚果",
    "扁桃仁": "坚果",
    "牛奶": "牛奶/乳制品",
    "乳制品": "牛奶/乳制品",
    "奶": "牛奶/乳制品",
    "乳糖": "牛奶/乳制品",
    "牛奶/乳制品": "牛奶/乳制品",
    "大豆": "大豆",
    "黄豆": "大豆",
    "小麦": "小麦/麸质",
    "麸质": "小麦/麸质",
    "面筋": "小麦/麸质",
    "小麦/麸质": "小麦/麸质",
    "鸡蛋": "鸡蛋",
    "蛋": "鸡蛋",
    "蛋类": "鸡蛋",
    "芝麻": "芝麻",
    "海鲜": "海鲜/甲壳类",
    "甲壳类": "海鲜/甲壳类",
    "鱼虾": "海鲜/甲壳类",
    "海鲜/甲壳类": "海鲜/甲壳类",
}

# 配料表前三位出现这些高负担基底时触发 GB 7718 降序排列警示
_TOP3_BURDEN_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("植脂末", "奶精", "氢化植物油", "部分氢化植物油", "代可可脂", "起酥油", "人造奶油"),
     "含有植脂末/氢化油或代可可脂等深加工油脂，饱和或潜在反式脂肪负担偏高"),
    (("白砂糖", "蔗糖", "绵白糖", "果葡糖浆", "麦芽糖浆", "玉米糖浆", "葡萄糖浆", "麦芽糊精"),
     "添加糖或高升糖糖浆排位靠前，说明游离糖/快碳占比高"),
    (("棕榈油", "精炼植物油", "食用植物油", "植物油"),
     "油脂排在配料前三位，属于典型高油高热量密度配方"),
    (("食用盐", "精制盐"),
     "食用盐排在配料前三位，说明整体含钠量极易偏高"),
)

# 仅作分组标题、不算独立食材的前缀词
_WRAPPER_TITLES = frozenset({
    "食品添加剂", "添加剂", "配料", "配料表", "主要配料", "成分", "调味料", "复合调味料",
    "致敏物质", "致敏物质提示", "过敏原", "过敏原信息", "温馨提示",
})

_PREFIX_RE = re.compile(
    r"^(?:配料表|配料|主要配料|产品配料|原料|成分表|成分)\s*[:：]\s*",
    re.IGNORECASE,
)
_ALLERGEN_NOTE_RE = re.compile(
    r"(?:致敏物质(?:提示)?|过敏原(?:提示|信息)?|温馨提示)\s*[:：].*$",
    re.IGNORECASE,
)
_PERCENT_TAIL_RE = re.compile(r"(?:[≥≤><]=?\s*)?\d+(?:\.\d+)?\s*%")
_SPLIT_DELIMS = set("、,，;；\n\r/／|")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def _normalize_text(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).strip()


def _tokenize_zh(text: str) -> list[str]:
    """中文字符 unigram + bigram + trigram 混合切词，并保留英文/数字词元。"""
    s = _normalize_text(text).lower()
    tokens: list[str] = []
    tokens.extend(_ASCII_TOKEN_RE.findall(s))
    for run in _CJK_RUN_RE.findall(s):
        n = len(run)
        if n == 1:
            tokens.append(run)
            continue
        for i in range(n):
            tokens.append(run[i])
        for i in range(n - 1):
            tokens.append(run[i : i + 2])
        for i in range(n - 2):
            tokens.append(run[i : i + 3])
    return tokens


def _split_top_level(text: str) -> list[str]:
    """按常见中文配料分隔符切分，但不拆断括号内部的复合配料。"""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in "（([【":
            depth += 1
            buf.append(ch)
        elif ch in "）)]】":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and ch in _SPLIT_DELIMS:
            token = "".join(buf).strip(" 。.·•\t")
            if token:
                parts.append(token)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip(" 。.·•\t")
    if tail:
        parts.append(tail)
    return parts


def _clean_ingredient_name(raw: str) -> str:
    s = _normalize_text(raw)
    s = re.sub(r"^(?:含|其中|添加量?|部分)\s*", "", s)
    s = _PERCENT_TAIL_RE.sub("", s)
    s = s.strip(" 。.·•:：()（）[]【】\t")
    return s


def parse_ingredients_structured(ingredients_text: str) -> dict[str, Any]:
    """解析中文食品配料表，既保留 GB 7718 顶层降序排列，又展开括号内复合配料。"""
    raw = _normalize_text(ingredients_text)
    if not raw:
        return {"top_level": [], "all_items": [], "allergen_note": ""}

    allergen_note = ""
    note_match = _ALLERGEN_NOTE_RE.search(raw)
    if note_match:
        allergen_note = note_match.group(0).strip()
        raw = raw[: note_match.start()].strip(" 。;；\n")

    raw = _PREFIX_RE.sub("", raw).strip()
    top_chunks = _split_top_level(raw)

    top_level: list[str] = []
    all_items: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    rank = 0

    for chunk in top_chunks:
        # 检查是否形如 "植脂末（葡萄糖浆、氢化植物油、酪蛋白酸钠）" 或 "食品添加剂（脱氢乙酸钠、柠檬黄）"
        m = re.match(r"^([^（(\[【]+?)\s*[（(\[【](.+)[）)\]】]\s*$", chunk)
        if m:
            head = _clean_ingredient_name(m.group(1))
            inner = m.group(2)
            # 若括号内只是占比/说明（如 "≥30%" / "固形物≥50%"），保留主体本身
            inner_clean = _clean_ingredient_name(inner)
            looks_like_annotation = (
                not inner_clean
                or re.fullmatch(r"(?:固形物|添加量|含量|以干基计|非转基因|脱脂|全脂|原味|食用级)?[≥≤><=~约\d.%克毫克]+", inner.replace(" ", "")) is not None
            )
            if head and head not in _WRAPPER_TITLES:
                rank += 1
                top_level.append(head)
                if head not in seen_names:
                    seen_names.add(head)
                    all_items.append({"name": head, "rank": rank, "is_sub": False, "parent": None})
            if not looks_like_annotation:
                for sub_raw in _split_top_level(inner):
                    sub = _clean_ingredient_name(sub_raw)
                    if not sub or sub in _WRAPPER_TITLES:
                        continue
                    if sub not in seen_names:
                        seen_names.add(sub)
                        is_wrapper_child = head in _WRAPPER_TITLES
                        if is_wrapper_child:
                            rank += 1
                        all_items.append({
                            "name": sub,
                            "rank": rank,
                            "is_sub": not is_wrapper_child,
                            "parent": None if is_wrapper_child else head,
                        })
        else:
            # 处理 "食品添加剂：柠檬黄、脱氢乙酸钠" 等冒号分段写法
            if "：" in chunk or ":" in chunk:
                prefix, rest = re.split(r"[:：]", chunk, maxsplit=1)
                p_clean = _clean_ingredient_name(prefix)
                if p_clean in _WRAPPER_TITLES:
                    for sub_raw in _split_top_level(rest):
                        sub = _clean_ingredient_name(sub_raw)
                        if sub and sub not in seen_names:
                            rank += 1
                            seen_names.add(sub)
                            all_items.append({"name": sub, "rank": rank, "is_sub": False, "parent": None})
                    continue
            name = _clean_ingredient_name(chunk)
            if not name or name in _WRAPPER_TITLES:
                continue
            rank += 1
            top_level.append(name)
            if name not in seen_names:
                seen_names.add(name)
                all_items.append({"name": name, "rank": rank, "is_sub": False, "parent": None})

    return {
        "top_level": top_level,
        "all_items": all_items,
        "allergen_note": allergen_note,
    }


def parse_ingredients(ingredients_text: str) -> list[str]:
    """提取去重且保序的配料名称列表。"""
    return [item["name"] for item in parse_ingredients_structured(ingredients_text)["all_items"]]


def canonicalize_allergens(user_allergens: list[str] | tuple[str, ...] | None) -> list[str]:
    """标准化用户勾选或自定义的致敏原列表。"""
    if not user_allergens:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in user_allergens:
        s = _normalize_text(raw)
        if not s:
            continue
        canon = _ALLERGEN_ALIASES.get(s, s)
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    return out


def match_allergens_in_text(text: str, user_allergens: list[str] | tuple[str, ...] | None) -> list[str]:
    """检查给定文本（单个配料或整段配料表）是否命中任意用户声明的致敏原。"""
    allergens = canonicalize_allergens(user_allergens)
    if not allergens or not text:
        return []
    norm = _normalize_text(text).lower()
    hits: list[str] = []
    for allergen in allergens:
        keywords = ALLERGEN_KEYWORDS.get(allergen)
        if keywords:
            if any(kw.lower() in norm for kw in keywords):
                hits.append(allergen)
        else:
            # 支持用户自定义的任意过敏原（如“芒果”“菠萝”“荞麦”）
            if allergen.lower() in norm:
                hits.append(allergen)
    return hits


class NutritionKnowledgeBase:
    """基于本地 GB 28050 / GB 7718 / GB 2760 / 膳食指南的轻量 RAG 检索与配料透视引擎。"""

    def __init__(self, kb_path: Path | str | None = None):
        self.kb_path = Path(kb_path) if kb_path is not None else DEFAULT_KB_PATH
        raw = json.loads(self.kb_path.read_text(encoding="utf-8"))
        self.version: str = str(raw.get("version") or "1.0.0")
        self.name: str = str(raw.get("name") or "NutriLoop 营养知识库")
        self.standards: list[str] = list(raw.get("standards") or [])
        self.documents: list[dict[str, Any]] = list(raw.get("documents") or [])
        self._doc_by_id: dict[str, dict[str, Any]] = {d["doc_id"]: d for d in self.documents}

        # 建立 BM25 索引 + 关键词词典索引
        self._doc_tf: list[Counter[str]] = []
        self._doc_len: list[int] = []
        self._df: Counter[str] = Counter()
        self._keyword_index: list[tuple[str, dict[str, Any]]] = []

        for doc in self.documents:
            combined = " ".join([
                str(doc.get("title") or ""),
                " ".join(doc.get("keywords") or []),
                str(doc.get("standard_ref") or ""),
                str(doc.get("content") or ""),
                str(doc.get("advice") or ""),
            ])
            toks = _tokenize_zh(combined)
            tf = Counter(toks)
            self._doc_tf.append(tf)
            self._doc_len.append(max(len(toks), 1))
            for tok in tf:
                self._df[tok] += 1
            for kw in doc.get("keywords") or []:
                kw_norm = _normalize_text(kw).lower()
                if len(kw_norm) >= 2:
                    self._keyword_index.append((kw_norm, doc))

        # 长关键词优先匹配（如“部分氢化植物油”优先于“植物油”，“脱氢乙酸钠”优先于“钠”）
        self._keyword_index.sort(key=lambda pair: len(pair[0]), reverse=True)
        self._avg_dl = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 1.0

    def stats(self) -> dict[str, Any]:
        categories: dict[str, int] = {}
        for doc in self.documents:
            cat = str(doc.get("category") or "other")
            categories[cat] = categories.get(cat, 0) + 1
        return {
            "total_docs": len(self.documents),
            "categories": categories,
            "version": self.version,
            "standards": self.standards,
        }

    def get_doc(self, doc_id: str) -> dict[str, Any] | None:
        return self._doc_by_id.get(doc_id)

    def search(
        self,
        query: str,
        top_k: int = 6,
        *,
        categories: list[str] | tuple[str, ...] | None = None,
        profile_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """混合检索（BM25 + 精准领域词加权 + 标题/画像加权），返回带溯源引用的条款列表。"""
        q_norm = _normalize_text(query)
        if not q_norm:
            # 空查询时返回最核心的国标/指南概览条目
            selected = self.documents
            if categories:
                cat_set = set(categories)
                selected = [d for d in selected if d.get("category") in cat_set]
            return [self._format_hit(d, 1.0, []) for d in selected[: max(1, int(top_k))]]

        q_lower = q_norm.lower()
        q_tokens = _tokenize_zh(q_norm)
        q_unique = list(dict.fromkeys(q_tokens))
        n_docs = max(len(self.documents), 1)
        k1, b = 1.5, 0.75
        cat_set = set(categories) if categories else None

        scored: list[tuple[float, dict[str, Any], list[str]]] = []
        for idx, doc in enumerate(self.documents):
            if cat_set and doc.get("category") not in cat_set:
                continue

            tf = self._doc_tf[idx]
            dl = self._doc_len[idx]
            bm25 = 0.0
            matched_terms: list[str] = []

            for tok in q_unique:
                freq = tf.get(tok, 0)
                if not freq:
                    continue
                df = self._df.get(tok, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                # 双字/三字/英文词权重高于单字
                len_weight = 1.45 if len(tok) >= 2 else 0.35
                bm25 += len_weight * idf * ((freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / self._avg_dl)))
                if len(tok) >= 2 and len(matched_terms) < 8:
                    matched_terms.append(tok)

            # 精准关键词与标题命中加权
            exact_boost = 0.0
            exact_hits: list[str] = []
            title_lower = _normalize_text(doc.get("title") or "").lower()
            if q_lower in title_lower or (len(title_lower) >= 2 and title_lower in q_lower):
                exact_boost += 6.0
                exact_hits.append(doc["title"])

            for kw in doc.get("keywords") or []:
                kw_l = _normalize_text(kw).lower()
                if not kw_l:
                    continue
                if kw_l in q_lower or (len(q_lower) >= 2 and q_lower in kw_l):
                    weight = 5.5 if len(kw_l) >= 3 else 3.2
                    exact_boost += weight
                    if kw not in exact_hits:
                        exact_hits.append(kw)

            if profile_id and profile_id in (doc.get("profiles") or []):
                exact_boost += 1.6

            total_score = bm25 + exact_boost
            if total_score > 0.25:
                merged_terms = list(dict.fromkeys(exact_hits + matched_terms))[:6]
                scored.append((total_score, doc, merged_terms))

        scored.sort(key=lambda item: (-item[0], item[1]["doc_id"]))
        return [
            self._format_hit(doc, round(score, 3), terms)
            for score, doc, terms in scored[: max(1, int(top_k))]
        ]

    def _format_hit(self, doc: dict[str, Any], score: float, matched_terms: list[str]) -> dict[str, Any]:
        content = str(doc.get("content") or "")
        snippet = content if len(content) <= 150 else content[:147] + "…"
        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "category": doc["category"],
            "standard_ref": doc.get("standard_ref") or "",
            "risk_level": doc.get("risk_level") or "info",
            "score": score,
            "matched_terms": matched_terms,
            "snippet": snippet,
            "advice": doc.get("advice") or "",
        }

    def lookup_ingredient_doc(self, ingredient_name: str) -> dict[str, Any] | None:
        """为单个配料匹配最精准的 GB 2760/配料知识库条目。"""
        norm = _normalize_text(ingredient_name).lower()
        if not norm:
            return None
        # 优先匹配 gb2760_additive_ingredient 条目
        best_additive = None
        best_other = None
        for kw, doc in self._keyword_index:
            if kw in norm or (len(norm) >= 2 and norm == kw):
                if doc.get("category") == "gb2760_additive_ingredient":
                    best_additive = doc
                    break
                elif best_other is None and doc.get("category") == "allergen_redline":
                    best_other = doc
        return best_additive or best_other

    def analyze_ingredients(
        self,
        ingredients_text: str,
        user_allergens: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """全面解析配料表：GB 7718 前三位判读 + 逐项添加剂风险定级 + 过敏原红线识别 + 配料纯净度打分。"""
        allergens = canonicalize_allergens(user_allergens)
        structured = parse_ingredients_structured(ingredients_text)
        top_level: list[str] = structured["top_level"]
        raw_items: list[dict[str, Any]] = structured["all_items"]
        allergen_note: str = structured["allergen_note"]

        top3 = top_level[:3]
        top3_warnings: list[str] = []
        for idx, name in enumerate(top3, start=1):
            for triggers, msg in _TOP3_BURDEN_RULES:
                if any(t in name for t in triggers):
                    top3_warnings.append(f"第{idx}位「{name}」{msg}")
                    break
        top3_warning = "；".join(top3_warnings) + "（依据 GB 7718 配料降序排列原则）。" if top3_warnings else None

        items: list[dict[str, Any]] = []
        all_allergen_hits: list[str] = []
        allergen_sources: dict[str, list[str]] = {}
        matched_doc_ids: list[str] = []

        high_count = 0
        caution_count = 0
        safe_count = 0
        additive_count = 0

        for entry in raw_items:
            name = entry["name"]
            rank = int(entry["rank"])
            doc = self.lookup_ingredient_doc(name)
            item_allergens = match_allergens_in_text(name, allergens)

            # 如果知识库条目本身标明了隐形致敏组（如植脂末 → 牛奶/乳制品，大豆磷脂 → 大豆），也纳入红线判定
            if doc and doc.get("allergen_group") and doc["allergen_group"] in allergens:
                if doc["allergen_group"] not in item_allergens:
                    item_allergens.append(doc["allergen_group"])

            for ag in item_allergens:
                if ag not in all_allergen_hits:
                    all_allergen_hits.append(ag)
                allergen_sources.setdefault(ag, [])
                if name not in allergen_sources[ag]:
                    allergen_sources[ag].append(name)

            if item_allergens:
                risk_level = "allergen"
                category = "过敏原红线"
                standard_ref = (doc.get("standard_ref") if doc else None) or "GB 7718-2011 第 4.4.3 条"
                explanation = (
                    f"命中您设置的致敏原「{'、'.join(item_allergens)}」！"
                    + (f" {doc['advice']}" if doc and doc.get("advice") else "请严格避免食用。")
                )
            elif doc is not None:
                raw_risk = doc.get("risk_level") or "safe"
                if raw_risk == "allergen":
                    # 未命中用户已声明过敏原时，仅作常规致敏成分提示，不标红为“过敏原拦截”
                    risk_level = "caution"
                    category = f"常见致敏原料（{doc.get('allergen_group') or '致敏物质'}）"
                    standard_ref = doc.get("standard_ref") or "GB 7718-2011 第 4.4.3 条"
                    explanation = f"属于常见致敏原料（{doc.get('allergen_group') or '致敏物质'}），未命中您当前设置的过敏原。"
                else:
                    risk_level = raw_risk if raw_risk in ("safe", "caution", "high") else "safe"
                    category = doc.get("title") or "已知配料"
                    standard_ref = doc.get("standard_ref") or "GB 2760 / GB 7718"
                    explanation = doc.get("advice") or doc.get("content") or ""
                if doc["doc_id"] not in matched_doc_ids:
                    matched_doc_ids.append(doc["doc_id"])
                if doc["doc_id"].startswith("ADD-") and risk_level in ("caution", "high"):
                    additive_count += 1
            else:
                # 未命中风险添加剂库的常见基础原料（如“饮用水”“速溶红茶粉”“盐水”等）
                risk_level = "safe"
                category = "常规基础原料"
                standard_ref = "GB 7718-2011 常规食品配料"
                explanation = "常规食品原料，未见高风险添加剂或已声明致敏原特征。"

            if risk_level == "high":
                high_count += 1
            elif risk_level == "caution":
                caution_count += 1
            elif risk_level == "safe":
                safe_count += 1

            items.append({
                "name": name,
                "rank": rank,
                "risk_level": risk_level,
                "category": category,
                "standard_ref": standard_ref,
                "explanation": explanation,
                "allergen_hits": item_allergens,
                "is_sub": bool(entry.get("is_sub")),
                "kb_doc_id": doc["doc_id"] if doc else None,
            })

        # 额外复扫包装尾部的“致敏物质提示”与全文（防止遗漏嵌套描述或备注句）
        if allergen_note and allergens:
            note_hits = match_allergens_in_text(allergen_note, allergens)
            for ag in note_hits:
                if ag not in all_allergen_hits:
                    all_allergen_hits.append(ag)
                allergen_sources.setdefault(ag, [])
                if "包装致敏提示" not in allergen_sources[ag]:
                    allergen_sources[ag].append("包装致敏提示")

        if ingredients_text and allergens:
            full_hits = match_allergens_in_text(ingredients_text, allergens)
            for ag in full_hits:
                if ag not in all_allergen_hits:
                    all_allergen_hits.append(ag)
                allergen_sources.setdefault(ag, ["配料表文本"])

        # 计算配料纯净度评分 (0-100)
        if not items:
            purity_score = 70  # 未提供配料表时给中性分，不虚高也不惩罚
        else:
            score = 96
            score -= high_count * 16
            score -= caution_count * 6
            if top3_warnings:
                score -= len(top3_warnings) * 8
            if len(items) > 8:
                score -= min(18, (len(items) - 8) * 2)
            # 极简清洁配料奖励
            if len(items) <= 5 and high_count == 0 and not top3_warnings:
                score += 4
            if safe_count >= 2 and high_count == 0:
                score += 2
            if all_allergen_hits:
                score = min(score, 15)
            purity_score = max(0, min(100, int(round(score))))

        return {
            "parsed": [it["name"] for it in items],
            "count": len(items),
            "top3": top3,
            "top3_warning": top3_warning,
            "items": items,
            "allergen_hits": all_allergen_hits,
            "allergen_sources": allergen_sources,
            "purity_score": purity_score,
            "matched_doc_ids": matched_doc_ids,
            "high_risk_count": high_count,
            "caution_count": caution_count,
            "additive_count": additive_count,
            "allergen_note": allergen_note,
        }
