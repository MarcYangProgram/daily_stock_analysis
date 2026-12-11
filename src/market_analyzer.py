# -*- coding: utf-8 -*-
"""
===================================
大盤複盤分析模塊
===================================

職責：
1. 獲取大盤指數資料（上證、深證、創業板）
2. 搜索市場新聞形成複盤情報
3. 使用大模型生成每日大盤複盤報告
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from inspect import getattr_static
from zoneinfo import ZoneInfo
from typing import Optional, Dict, Any, List, Tuple, Callable

import pandas as pd

from src.agent.provider_trace import resolved_model_provider_identity
from src.config import get_config
from src.report_language import normalize_report_language
from src.search_service import SearchService
from src.core.market_profile import get_profile, MarketProfile
from src.core.market_strategy import get_market_strategy_blueprint
from src.core.trading_calendar import get_market_now
from src.llm.backend_registry import (
    LOCAL_CLI_GENERATION_BACKEND_IDS,
    LITELLM_BACKEND_ID,
    resolve_generation_backend_id,
    resolve_generation_fallback_backend_id,
)
from src.llm.generation_backend import GenerationError, GenerationResult
from src.schemas.market_light import MARKET_LIGHT_REGIONS, MarketLightQuoteCoverage, MarketLightSnapshot
from src.services.run_diagnostics import record_llm_run, record_llm_run_started
from src.services.intelligence_service import IntelligenceService
from data_provider.base import DataFetcherManager
from data_provider.board_rankings import BOARD_MOVERS_SAMPLE_SOURCE
from data_provider.us_index_mapping import get_us_index_yf_symbol

logger = logging.getLogger(__name__)

# Reports are generated on GitHub Actions runners (UTC) but consumed in
# Taiwan: every displayed/generated timestamp in this module uses Taipei
# time (UTC+8) so the report date never lags a calendar day behind. The
# market-local trading date used for data fetching (get_market_now) is
# intentionally NOT changed by this.
TAIPEI_TZ = ZoneInfo("Asia/Taipei")


def _taipei_now() -> datetime:
    """Return the current time as a Taipei-timezone-aware datetime."""
    return datetime.now(TAIPEI_TZ)


_LEGACY_ANALYZER_BACKEND_ID = "legacy_analyzer"

# NOTE: the "数据边界" title and the Chinese review section headings below
# (盘面总览 / 指数结构 / 板块主线 / 资金与情绪 / 明日交易计划 / 风险提示)
# are cross-module contract keys, not free prose: the LLM echoes them verbatim
# into the report and share_image.py substring-matches them to build the
# share-image poster (risk strip, plan, sections). Keep them in simplified
# Chinese; Discord-facing text is normalized to Taiwan Traditional Chinese by
# _to_taiwan_traditional() in notification.py at send time.
_DATA_LIMITS_TITLES = {"zh": "数据边界", "en": "Data Limits", "ko": "데이터 한계"}
_MARKET_STATS_UNAVAILABLE = {
    "zh": "行情源未返回本次市場統計，漲跌家數、漲跌停家數和兩市成交額暫無資料。",
    "en": "Quote providers returned no market statistics. Advance/decline counts, limit-up/down counts, and aggregate turnover are unavailable.",
    "ko": "시세 제공처에서 시장 통계를 받지 못했습니다. 상승·하락 종목 수, 상한가·하한가 종목 수 및 전체 거래대금은 확인할 수 없습니다.",
}

_ENGLISH_SECTION_PATTERNS = {
    "market_summary": r"###\s*(?:1\.\s*)?Market Summary",
    "index_commentary": r"###\s*(?:2\.\s*)?(?:Index Commentary|Major Indices)",
    "sector_highlights": r"###\s*(?:4\.\s*)?(?:Sector Highlights|Sector/Theme Highlights)",
}

_CHINESE_SECTION_PATTERNS = {
    # Accept both simplified and Taiwan traditional headers: the prompt now
    # asks for Taiwan wording, but LLM output may echo either script.
    "market_summary": r"###\s*一、(?:盤面總覽|盘面总览|市場總結|市场总结)",
    "index_commentary": r"###\s*二、(?:指數結構|指数结构|指數點評|指数点评|主要指數|主要指数)",
    "sector_highlights": r"###\s*三、(?:板塊主線|板块主线|熱點解讀|热点解读|板塊表現|板块表现)",
    "funds_sentiment": r"###\s*四、(?:資金與情緒|资金与情绪|資金動向|资金动向)",
    "news_catalysts": r"###\s*五、(?:消息催化|後市展望|后市展望)",
}

# ---------------------------------------------------------------------------
# Issue #1584: 大盤複盤結構化字段（可選增強，全部 fail-open）
# LLM 在報告末尾輸出一個 fenced JSON 附錄，後端提取並剝離後併入 payload。
# ---------------------------------------------------------------------------

# 附錄 JSON 命中任一已知字段才會被採納，避免誤吞正文中的普通代碼塊。
_MARKET_REVIEW_STRUCTURED_KEYS = frozenset({
    "summary",
    "indices",
    "breadth",
    "style_rotation",
    "catalysts",
    "next_day_plan",
    "cross_market_note",
})

_MARKET_REVIEW_FENCE_PATTERN = re.compile(
    r"```[ \t]*(?:json)?[ \t]*\r?\n(?P<body>.*?)```",
    flags=re.DOTALL | re.IGNORECASE,
)

# OR-COR-50abc372：JSON 解碼會保留未配對的 UTF-16 代理碼點（\ud800–\udfff）。它們無法編碼為
# UTF-8，一旦進入 payload，歷史快照寫 SQLite 會拋 UnicodeEncodeError 並丟掉整條複盤記錄。
_MARKET_REVIEW_LONE_SURROGATE_PATTERN = re.compile(r"[\ud800-\udfff]")

# OR-COR-f4725a90：指數點評按內部代碼掛載，但模型常按行情習慣回傳 Yahoo 符號或帶
# 交易所前後綴的代碼（^N225、000001.SH、SZ399001）。下面把它們歸一成匹配鍵；
# 美股別名（SPX / GSPC / DJIA …）直接複用 data_provider 的既有映射。
_MARKET_REVIEW_INDEX_EXCHANGE_PREFIXES = frozenset({"sh", "sz", "bj"})
_MARKET_REVIEW_INDEX_EXCHANGE_SUFFIXES = frozenset({"sh", "sz", "ss", "bj", "hk"})
# Yahoo 符號與內部代碼不一致、且無法由去前綴/後綴推導的別名（小寫、已去掉 ^）。
_MARKET_REVIEW_INDEX_SYMBOL_ALIASES = {
    "hsce": "hscei",  # 恒生國企指數：內部 HSCEI，Yahoo ^HSCE
}

# catalysts[].direction 歸一化映射（中英文均接受）。
_MARKET_REVIEW_CATALYST_DIRECTIONS = {
    "bullish": "bullish",
    "positive": "bullish",
    "up": "bullish",
    "利好": "bullish",
    "偏多": "bullish",
    "bearish": "bearish",
    "negative": "bearish",
    "down": "bearish",
    "利空": "bearish",
    "偏空": "bearish",
    "neutral": "neutral",
    "中性": "neutral",
}

_MARKET_REVIEW_DIGESTED_TRUE = {"true", "yes", "y", "1", "是", "已消化", "已兌現"}
_MARKET_REVIEW_DIGESTED_FALSE = {"false", "no", "n", "0", "否", "未消化", "未兌現"}

_MARKET_REVIEW_APPENDIX_SPEC_ZH = """【結構化資料附錄（系統解析用，必須輸出在報告最後）】
在報告全部內容輸出完畢後，最後追加一個 ```json 代碼塊（這是全文唯一允許出現的代碼塊），內容為如下結構的 JSON：
- 無法判斷的字段一律填 null，嚴禁編造（尤其是成交額等數值）
- 若本市場不提供某類資料（如美股無漲跌家數），相關字段填 null
- indices[].code 必須原樣回傳【主要指數】中每行括號內的指數代碼（如 N225、SPX、sh000001），不要改寫成 ^N225、000001.SH 等行情符號
{
  "summary": {
    "temperature": <0-100 整數或 null，市場溫度>,
    "market_status": "<弱勢調整/震盪分化/強勢擴散/指數強但個股弱等> 或 null",
    "position_advice": "<0-3成/4-5成/5-7成等> 或 null",
    "core_conclusion": "<一句話結論，點明普漲/普跌/權重護盤/成長殺跌/風險偏好回落等結構> 或 null"
  },
  "indices": [
    {"code": "<原樣回傳【主要指數】括號內的指數代碼>", "name": "<指數名稱，如 日經225>", "comment": "<一句話點評> 或 null"}
  ],
  "breadth": {"divergence_diagnosis": "<結合漲跌家數/漲跌停/成交額與指數結構的寬度與分化診斷> 或 null"},
  "style_rotation": {"signal": "<如 成長→防禦> 或 null", "comment": "<風格切換說明> 或 null"},
  "catalysts": [
    {"title": "<事件>", "direction": "bullish|bearish|neutral", "scope": "<影響範圍>", "persistence": "<一次性/短期/中期>", "digested": <true/false，該消息是否已被市場消化>}
  ],
  "next_day_plan": {
    "watchlist": ["<明日觀察點1>", "<明日觀察點2>"],
    "position_advice": "<部位調整建議>",
    "invalidation": "<觸發失效條件> 或 null",
    "notes": null
  },
  "cross_market_note": "<其他市場（美/日/韓等）對明日走勢的綜合參考> 或 null"
}"""

_MARKET_REVIEW_APPENDIX_SPEC_EN = """[Structured Data Appendix (machine-readable, must be the last element of the report)]
After the report content, append ONE ```json fenced block (the only code block allowed in the whole output) with this exact shape:
- Use null for any field you cannot determine from the provided data. Never fabricate values (especially turnover and other figures).
- If a data category is unavailable for this market (e.g. no advancers/decliners stats), fill the related fields with null.
- indices[].code must echo verbatim the code in parentheses after each index under "## Major Indices" (e.g. N225, SPX, sh000001); do not rewrite it as a quote symbol such as ^N225 or 000001.SH
{
  "summary": {
    "temperature": <integer 0-100 or null, market temperature>,
    "market_status": "<weak pullback / choppy divergence / broad strength / index-strong-stock-weak ...> or null",
    "position_advice": "<e.g. 0-30% / 40-50% invested> or null",
    "core_conclusion": "<one sentence naming the structure: broad rally / broad selloff / heavyweight support / growth selloff / risk-appetite pullback> or null"
  },
  "indices": [
    {"code": "<echo the code given in parentheses under Major Indices, verbatim>", "name": "<index name, e.g. Nikkei 225>", "comment": "<one-line comment> or null"}
  ],
  "breadth": {"divergence_diagnosis": "<breadth/divergence diagnosis from advancers, limit counts, turnover and index structure> or null"},
  "style_rotation": {"signal": "<e.g. growth -> defensives> or null", "comment": "<style rotation note> or null"},
  "catalysts": [
    {"title": "<event>", "direction": "bullish|bearish|neutral", "scope": "<impact scope>", "persistence": "<one-off / short-term / mid-term>", "digested": <true/false, whether the market has already priced it in>}
  ],
  "next_day_plan": {
    "watchlist": ["<watch item 1>", "<watch item 2>"],
    "position_advice": "<position adjustment advice>",
    "invalidation": "<invalidation trigger> or null",
    "notes": null
  },
  "cross_market_note": "<cross-market reference from US/JP/KR etc.> or null"
}"""


@dataclass
class MarketIndex:
    """大盤指數資料"""
    code: str                    # 指數代碼
    name: str                    # 指數名稱
    current: float = 0.0         # 當前點位
    change: float = 0.0          # 漲跌點數
    change_pct: float = 0.0      # 漲跌幅(%)
    open: float = 0.0            # 開盤點位
    high: float = 0.0            # 最高點位
    low: float = 0.0             # 最低點位
    prev_close: float = 0.0      # 昨收點位
    volume: float = 0.0          # 成交量（手）
    amount: float = 0.0          # 成交額（元）
    amplitude: float = 0.0       # 振幅(%)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'code': self.code,
            'name': self.name,
            'current': self.current,
            'change': self.change,
            'change_pct': self.change_pct,
            'open': self.open,
            'high': self.high,
            'low': self.low,
            'volume': self.volume,
            'amount': self.amount,
            'amplitude': self.amplitude,
        }


@dataclass
class MarketOverview:
    """市場概覽資料"""
    date: str                           # 日期
    indices: List[MarketIndex] = field(default_factory=list)  # 主要指數
    up_count: int = 0                   # 上漲家數
    down_count: int = 0                 # 下跌家數
    flat_count: int = 0                 # 平盤家數
    limit_up_count: int = 0             # 漲停家數
    limit_down_count: int = 0           # 跌停家數
    total_amount: float = 0.0           # 兩市成交額（億元）
    # north_flow: float = 0.0           # 北向資金淨流入（億元）- 已廢棄，接口不可用
    
    # 板塊漲幅榜
    top_sectors: List[Dict] = field(default_factory=list)     # 漲幅前5板塊
    bottom_sectors: List[Dict] = field(default_factory=list)  # 跌幅前5板塊
    top_concepts: List[Dict] = field(default_factory=list)    # 漲幅前5概念
    bottom_concepts: List[Dict] = field(default_factory=list) # 跌幅前5概念
    market_stats_received: bool = False

    @property
    def has_market_stats(self) -> bool:
        """Distinguish a provider response from the overview's default zeros."""
        return self.market_stats_received or any((
            self.up_count, self.down_count, self.flat_count,
            self.limit_up_count, self.limit_down_count, self.total_amount,
        ))

    tencent_stats_coverage: tuple[int, int] | None = None


@dataclass
class MarketLightReviewResult:
    """Internal market-review parts built from one overview fetch."""

    overview: MarketOverview
    report: str
    market_light_snapshot: Optional[Dict[str, Any]]
    structured_payload: Dict[str, Any] = field(default_factory=dict)


class MarketAnalyzer:
    """
    大盤複盤分析器
    
    功能：
    1. 獲取大盤指數實時行情
    2. 獲取市場漲跌統計
    3. 獲取板塊漲跌榜
    4. 搜索市場新聞
    5. 生成大盤複盤報告
    """
    
    def __init__(
        self,
        search_service: Optional[SearchService] = None,
        analyzer=None,
        region: str = "cn",
        config: Optional[Any] = None,
    ):
        """
        初始化大盤分析器

        Args:
            search_service: 搜索服務實例
            analyzer: AI分析器實例（用於調用LLM）
            region: 市場區域 cn=A股 hk=港股 us=美股 jp=日本 kr=韓國 tw=台股
            config: 本次複盤使用的配置；未傳時讀取全局配置
        """
        self.config = config or get_config()
        self.search_service = search_service
        self.analyzer = analyzer
        self.data_manager = DataFetcherManager()
        self.region = region if region in ("cn", "us", "hk", "jp", "kr", "tw", "au") else "cn"
        self.profile: MarketProfile = get_profile(self.region)
        self.strategy = get_market_strategy_blueprint(self.region)

    def _log_context(self) -> str:
        return f"component=market_review region={self.region}"

    @staticmethod
    def _resolve_configured_response_provider(
        configured_model: str,
        response_model: str,
        model_list: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Match the actual response model against all deployments of one alias."""
        normalized_configured_model = str(configured_model or "").strip()
        normalized_response_model = str(response_model or "").strip().lower()
        if not normalized_configured_model or not normalized_response_model or not model_list:
            return ""

        for entry in model_list:
            params = entry.get("litellm_params", {}) or {}
            model_name = str(entry.get("model_name") or "").strip()
            if not model_name:
                model_name = str(params.get("model") or "").strip()
            if model_name != normalized_configured_model:
                continue

            deployment_model = str(params.get("model") or "").strip()
            if deployment_model.lower() != normalized_response_model:
                continue

            normalized_deployment_model = deployment_model.lower()
            if normalized_deployment_model.startswith("openai/~") or "openrouter" in normalized_deployment_model:
                return "openrouter"

            _resolved_model, resolved_provider = resolved_model_provider_identity(
                deployment_model,
            )
            if resolved_provider:
                return resolved_provider
        return ""

    def _resolve_recorded_provider(
        self,
        *,
        provider: str,
        model: str,
        backend: str,
        usage_provider: str = "",
        response_model: str = "",
    ) -> str:
        """Resolve LiteLLM router aliases before persisting diagnostics."""
        normalized_backend = str(backend or "").strip().lower()
        normalized_model = str(model or "").strip()
        normalized_usage_provider = str(usage_provider or "").strip()
        normalized_response_model = str(response_model or "").strip()
        normalized_provider = str(provider or "").strip()
        resolved_route_provider = ""
        if normalized_backend == "litellm" and normalized_model:
            resolved_route_model, resolved_route_provider = resolved_model_provider_identity(
                normalized_model,
                getattr(self.config, "llm_model_list", None) or [],
            )
            normalized_route = str(resolved_route_model or normalized_model).strip().lower()
            if normalized_route.startswith("openai/~") or "openrouter" in normalized_route:
                resolved_route_provider = "openrouter"
        resolved_response_provider = ""
        if normalized_response_model:
            resolved_response_provider = self._resolve_configured_response_provider(
                normalized_model,
                normalized_response_model,
                getattr(self.config, "llm_model_list", None) or [],
            )
            if resolved_response_provider == "openrouter":
                return resolved_response_provider
        if normalized_usage_provider:
            return normalized_usage_provider
        if normalized_response_model:
            if resolved_response_provider:
                return resolved_response_provider
            if resolved_route_provider == "openrouter":
                return resolved_route_provider
            _wire_model, resolved_provider = resolved_model_provider_identity(
                normalized_response_model,
            )
            if resolved_provider:
                return resolved_provider
        if normalized_backend != "litellm" or not normalized_model:
            return normalized_provider
        return resolved_route_provider or normalized_provider or "openai"

    def _resolve_recorded_error_model(
        self,
        *,
        error: Any,
        fallback_model: str = "",
    ) -> str:
        """Preserve route/model diagnostics for LiteLLM configuration failures."""
        details = getattr(error, "details", None)
        if isinstance(details, dict):
            visited: set[int] = set()

            def _find_error_model(payload: Dict[str, Any]) -> str:
                payload_id = id(payload)
                if payload_id in visited:
                    return ""
                visited.add(payload_id)
                for key in ("last_model", "route_name"):
                    candidate = str(payload.get(key) or "").strip()
                    if candidate:
                        return candidate
                fallback_error = payload.get("fallback_error")
                if isinstance(fallback_error, dict):
                    nested_details = fallback_error.get("details")
                    if isinstance(nested_details, dict):
                        candidate = _find_error_model(nested_details)
                        if candidate:
                            return candidate
                    return _find_error_model(fallback_error)
                return ""

            candidate = _find_error_model(details)
            if candidate:
                return candidate
        backend = str(getattr(error, "backend", "") or "").strip()
        configured_model = str(getattr(self.config, "litellm_model", "") or "").strip()
        normalized_fallback_model = str(fallback_model or "").strip()
        if backend == "litellm":
            return normalized_fallback_model or configured_model or backend
        return normalized_fallback_model or backend

    def _get_output_language(self) -> str:
        """Return the truthful report language (zh/en/ko) for payload and directives."""
        if self.region == "tw":
            return "zh"
        return normalize_report_language(
            getattr(getattr(self, "config", None), "report_language", "zh")
        )

    def _get_review_language(self) -> str:
        # Structural/template language. Korean reuses the English scaffolding;
        # the Korean output directive is applied in the prompt builder.
        language = self._get_output_language()
        return "en" if language == "ko" else language

    def _get_template_review_language(self) -> str:
        return self._get_review_language()

    def _get_market_scope_name(self, review_language: str | None = None) -> str:
        review_language = review_language or self._get_review_language()
        if self.region == "au":
            return "Australian ASX market" if review_language == "en" else "澳大利亞 ASX 市場"
        if self.region == "us":
            return "US market" if review_language == "en" else "美股市場"
        if self.region == "hk":
            return "Hong Kong market" if review_language == "en" else "港股市場"
        if self.region == "jp":
            return "Japan market" if review_language == "en" else "日本市場"
        if self.region == "kr":
            return "Korea market" if review_language == "en" else "韓國市場"
        if self.region == "tw":
            return "Taiwan market" if review_language == "en" else "台股市場"
        if review_language == "en":
            return "A-share market"
        return "A股市場"

    def _get_turnover_unit_label(self) -> str:
        """Return the turnover unit label for the current market/language."""
        if self.region == "au":
            return "AUD bn" if self._get_review_language() == "en" else "十億澳元"
        if self.region == "us":
            return "USD bn" if self._get_review_language() == "en" else "十億美元"
        if self.region == "hk":
            return "HKD bn" if self._get_review_language() == "en" else "十億港元"
        if self.region == "jp":
            return "JPY bn" if self._get_review_language() == "en" else "十億日元"
        if self.region == "kr":
            return "KRW bn" if self._get_review_language() == "en" else "十億韓元"
        if self.region == "tw":
            return "TWD bn" if self._get_review_language() == "en" else "十億新臺幣"
        return "CNY 100m" if self._get_review_language() == "en" else "億"

    def _format_turnover_value(self, amount_raw: float) -> str:
        """Format raw turnover according to market-specific units."""
        if amount_raw == 0.0:
            return "N/A"
        if self.region in ("us", "hk", "jp", "kr", "tw", "au"):
            return f"{amount_raw / 1e9:.2f}"
        if amount_raw > 1e6:
            return f"{amount_raw / 1e8:.0f}"
        return f"{amount_raw:.0f}"

    def _get_index_change_arrow(self, change_pct: float) -> str:
        if change_pct == 0:
            return "⚪"
        color_scheme = getattr(getattr(self, "config", None), "market_review_color_scheme", "green_up")
        if color_scheme == "red_up":
            return "🔴" if change_pct > 0 else "🟢"
        return "🟢" if change_pct > 0 else "🔴"

    def _get_review_title(self, date: str) -> str:
        if self._get_review_language() == "en":
            market_names = {
                "us": "US Market Recap",
                "hk": "HK Market Recap",
                "jp": "Japan Market Recap",
                "kr": "Korea Market Recap",
                "tw": "Taiwan Market Recap",
                "au": "Australian ASX Market Recap",
            }
            market_name = market_names.get(self.region, "A-share Market Recap")
            return f"## {date} {market_name}"
        if self.region == "au":
            return f"## {date} 澳股 ASX 大盤複盤"
        if self.region == "tw":
            return f"## {date} 台股大盤盤後復盤"
        return f"## {date} 大盤復盤"

    def _get_index_hint(self) -> str:
        if self._get_review_language() == "en":
            if self.region == "au":
                return "Analyze S&P/ASX 200 and All Ordinaries with dated Sydney-session evidence; disclose missing data."
            if self.region == "us":
                return "Analyze the key moves in the S&P 500, Nasdaq, Dow, and other major indices."
            if self.region == "hk":
                return "Analyze the key moves in the HSI, Hang Seng Tech, HSCEI, and other major indices."
            if self.region == "jp":
                return "Analyze the key moves in the Nikkei 225, TOPIX, and other major Japanese indices."
            if self.region == "kr":
                return "Analyze the key moves in the KOSPI, KOSDAQ, and other major Korean indices."
            if self.region == "tw":
                return "Analyze TAIEX and the TPEx index; disclose missing indices without inferring their moves."
            return "Analyze the price action in the SSE, SZSE, ChiNext, and other major indices."
        return self.profile.prompt_index_hint

    def _get_strategy_prompt_block(self) -> str:
        if self.region == "tw" and self._get_review_language() == "en":
            return """## Strategy Blueprint: Taiwan Index and News Recap
Assess Taiwan market risk from available TAIEX/TPEx index data and verified news.

### Strategy Principles
- Check index coverage before comparing TAIEX and TPEx direction.
- Distinguish semiconductor heavyweight signals from smaller-company themes.
- Do not invent institutional flows, breadth, aggregate turnover, or sector rankings.

### Analysis Dimensions
- Index Structure: assess trend and divergence only for indices with available data.
- News Catalysts: examine sourced semiconductor, export-chain, and global technology news.

### Action Framework
- Risk-on: available indices and news align; state data limitations.
- Neutral: indices diverge or coverage is incomplete; wait for confirmation.
- Risk-off: indices weaken or external risk rises; prioritize drawdown control."""
        if self.region == "hk" and self._get_review_language() == "en":
            return """## Strategy Blueprint: Hong Kong Market Regime Strategy
Focus on HSI trend, southbound flow dynamics, and sector rotation to define next-session risk posture.

### Strategy Principles
- Read market regime from HSI, HSTECH, and HSCEI alignment first.
- Track southbound capital flow as a key sentiment driver.
- Translate recap into actionable risk-on/risk-off stance with clear invalidation points.

### Analysis Dimensions
- Trend Regime: Classify the market as momentum, range, or risk-off.
  - Are HSI/HSTECH/HSCEI directionally aligned
  - Did volume confirm the move
  - Are key index levels reclaimed or lost
- Capital Flows: Map southbound flow and macro narrative into equity risk appetite.
  - Southbound net flow direction and magnitude
  - USD/HKD and China policy implications
  - Breadth and leadership concentration
- Sector Themes: Identify persistent leaders and vulnerable laggards.
  - Tech/internet platform trend persistence
  - Financials/property sensitivity to policy shifts
  - Defensive vs growth factor rotation

### Action Framework
- Risk-on: broad index breakout with expanding southbound participation.
- Neutral: mixed index signals; focus on selective relative strength.
- Risk-off: failed breakouts and rising volatility; prioritize capital preservation."""
        if self.region == "jp" and self._get_review_language() == "en":
            return """## Strategy Blueprint: Japan Market Regime Strategy
Focus on Nikkei 225, TOPIX, currency dynamics, and global risk appetite to define the next-session trading plan.

### Strategy Principles
- Read Nikkei 225 and TOPIX alignment first, then assess yen moves, semiconductor/export chains, and financials.
- Translate index conclusions into position sizing, trading pace, and risk-control actions.
- Base judgments only on available index data, news, and price action without inventing breadth or sector statistics.

### Analysis Dimensions
- Trend Regime: Classify Japan equities as advancing, range-bound, or defensive.
  - Are Nikkei 225 and TOPIX directionally aligned
  - Have key index ranges been reclaimed or lost
  - Are large-cap weights and growth chains moving together
- Macro & FX: Map yen, rates, and global risk appetite into equity impact.
  - Yen direction and implications for exporters
  - Bank of Japan and US Treasury yield narratives
  - Overseas technology and semiconductor read-through
- Theme Signals: Identify durable leadership and crowded areas to avoid.
  - Semiconductor, automation, and auto-chain persistence
  - Rotation between financials and domestic-demand stocks
  - Whether news catalysts confirm price action

### Action Framework
- Risk-on: major indices rise together with improving external risk appetite and stronger leadership.
- Neutral: index divergence or FX disruption; avoid chasing and wait for confirmation.
- Risk-off: major indices weaken or external risk rises; prioritize position control."""
        if self.region == "kr" and self._get_review_language() == "en":
            return """## Strategy Blueprint: Korea Market Regime Strategy
Focus on KOSPI, KOSDAQ, semiconductor heavyweights, and global technology risk appetite to define the next-session trading plan.

### Strategy Principles
- Read KOSPI and KOSDAQ alignment first, then assess heavyweight signals from Samsung Electronics, SK Hynix, and related technology leaders.
- Separate broad index beta, semiconductor cycle exposure, and growth-stock risk appetite.
- Base judgments only on available index data, news, and price action without inventing breadth or sector statistics.

### Analysis Dimensions
- Trend Regime: Classify Korea equities as advancing, range-bound, or defensive.
  - Are KOSPI and KOSDAQ directionally aligned
  - Are heavyweight technology names supporting the indices
  - Have key support or resistance levels been reclaimed or lost
- Technology Cycle: Map semiconductor, AI hardware, and global technology moves into Korea equity risk.
  - Memory and semiconductor-chain catalysts
  - US technology-market read-through
  - Foreign investor risk appetite signals
- Theme Signals: Identify durable leadership and crowded areas to avoid.
  - Rotation across batteries, autos, and internet platforms
  - KOSDAQ growth-stock risk appetite
  - Whether news catalysts confirm price action

### Action Framework
- Risk-on: KOSPI and KOSDAQ rise together with confirmed technology leadership and improving external risk appetite.
- Neutral: index or heavyweight divergence; keep sizing controlled and wait for confirmation.
- Risk-off: technology heavyweights weaken or external risk rises; prioritize drawdown control."""
        if self.region == "us" and self._get_review_language() == "zh":
            return """## 美股市場三段式複盤策略
聚焦指數趨勢、宏觀敘事與板塊輪動，給出次日風控與部位框架。

### 策略原則
- 先看標普500、納斯達克、道瓊斯是否同向，確認主線是否一致。
- 結合宏觀與流動性指標，識別風險偏好是修復還是轉弱。
- 將複盤輸出映射為“進攻/均衡/防守”動作建議，並給出明確觸發失效條件。

### 分析維度
- 趨勢結構：明確市場處於上衝、震盪還是防守轉向，判斷是否存在關鍵支撐位背離。
- 資金與情緒：區分宏觀政策、貨幣面與波動率對權益風險的影響。
- 主題線索：識別持續性最強的主題與板塊輪動是否形成可交易主線。

### 行動框架
- 進攻：主板塊聯動上行且量能/風險位同步改善。
- 均衡：指數分化或量能未明顯放大，部位保守執行。
- 防守：突破失守且波動率抬升時，優先減碼並保留反彈可交易性。"""
        if not (self.region == "cn" and self._get_review_language() == "en"):
            return self.strategy.to_prompt_block()
        return """## Strategy Blueprint: A-share Three-Phase Recap Strategy
Focus on index trend, liquidity, and sector rotation to shape the next-session trading plan.

### Strategy Principles
- Read index direction first, then confirm liquidity structure, and finally test sector persistence.
- Every conclusion must map to position sizing, trading pace, and risk-control actions.
- Base judgments on today's data and the latest 3-day news flow without inventing unverified information.

### Analysis Dimensions
- Trend Structure: Determine whether the market is in an uptrend, range, or defensive phase.
  - Are the SSE, SZSE, and ChiNext moving in the same direction
  - Is the market advancing on expanding volume or slipping on contracting volume
  - Have key support or resistance levels been reclaimed or broken
- Liquidity & Sentiment: Identify near-term risk appetite and market temperature.
  - Advance/decline breadth and limit-up/limit-down structure
  - Whether turnover is expanding or fading
  - Whether high-beta leaders are showing divergence
- Leading Themes: Distill tradable leadership and areas to avoid.
  - Whether leading sectors have clear event catalysts
  - Whether sector leaders are pulling the group higher
  - Whether weakness is broadening across lagging sectors

### Action Framework
- Offensive: indices rise in sync, turnover expands, and core themes strengthen.
- Balanced: index divergence or low-volume consolidation; keep sizing controlled and wait for confirmation.
- Defensive: indices weaken and laggards broaden; prioritize risk control and de-risking."""

    def _get_strategy_markdown_block(self, review_language: str | None = None) -> str:
        review_language = review_language or self._get_review_language()
        if self.region == "tw" and review_language == "en":
            return """### 6. Strategy Framework
- **Index Structure**: Assess TAIEX/TPEx direction using available data; disclose missing coverage.
- **News Catalysts**: Follow verified semiconductor, export-chain, and global technology news.
- **Data Limits**: No market breadth, institutional flows, aggregate turnover, or sector rankings.
"""
        if self.region == "hk" and review_language == "en":
            return """### 6. Strategy Framework
- **Trend Regime**: Classify the market as momentum, range, or risk-off based on HSI/HSTECH/HSCEI alignment.
- **Capital Flows**: Track southbound flow direction and macro narrative for risk appetite signals.
- **Sector Themes**: Focus on tech/internet platform persistence and financials/property policy sensitivity.
"""
        if self.region == "jp" and review_language == "en":
            return """### 6. Strategy Framework
- **Trend Regime**: Classify Japan equities as advancing, range-bound, or defensive based on Nikkei 225/TOPIX alignment.
- **Macro & FX**: Track yen, rates, and global risk appetite for exporter and financial-sector implications.
- **Theme Signals**: Focus on semiconductor, automation, auto-chain, financial, and domestic-demand rotation.
"""
        if self.region == "kr" and review_language == "en":
            return """### 6. Strategy Framework
- **Trend Regime**: Classify Korea equities as advancing, range-bound, or defensive based on KOSPI/KOSDAQ alignment.
- **Technology Cycle**: Track semiconductor, AI hardware, and global technology read-through for market risk appetite.
- **Theme Signals**: Focus on battery, auto, internet-platform, and KOSDAQ growth-stock rotation.
"""
        if self.region == "us" and review_language == "zh":
            return """### 六、策略框架
- **趨勢結構**：判斷市場在進攻、震盪與防守中的狀態是否一致。
- **資金與情緒**：結合波動率、寬度和主題輪動評估風險偏好。
- **主題主線**：識別可延續和可放大的行業主線與防守線索。
"""
        if not (self.region == "cn" and review_language == "en"):
            return self.strategy.to_markdown_block()
        return """### 6. Strategy Framework
- **Trend Structure**: Determine whether the market is in an uptrend, range, or defensive phase.
- **Liquidity & Sentiment**: Track breadth, turnover expansion, and whether leaders are diverging.
- **Leading Themes**: Focus on sectors with catalysts and sustained leadership while avoiding broadening weakness.
"""

    def _get_market_mood_text(self, mood_key: str, review_language: str | None = None) -> str:
        review_language = review_language or self._get_review_language()
        if review_language == "en":
            mapping = {
                "strong_up": "strong gains",
                "mild_up": "moderate gains",
                "mild_down": "mild losses",
                "strong_down": "clear weakness",
                "range": "range-bound trading",
            }
        else:
            mapping = {
                "strong_up": "強勢上漲",
                "mild_up": "小幅上漲",
                "mild_down": "小幅下跌",
                "strong_down": "明顯下跌",
                "range": "震盪整理",
            }
        return mapping[mood_key]

    def _emit_progress(
        self,
        progress_callback: Optional[Callable[[int, str], None]],
        progress: int,
        message: str,
    ) -> None:
        """Emit stage progress fail-open so callback errors never break market review."""
        if progress_callback is None:
            return
        try:
            progress_callback(int(progress), str(message))
        except Exception as exc:
            logger.debug(
                "[Market] %s action=progress_callback status=failed error=%s",
                self._log_context(),
                exc,
            )

    def _stage_progress_message(self, stage: str) -> str:
        """Return a localized stage progress message matching the review language."""
        if self._get_review_language() == "en":
            messages = {
                "indices": "Fetching major market indices...",
                "market_stats": "Fetching market breadth and turnover stats...",
                "sector_rankings": "Fetching sector and theme rankings...",
                "news": "Searching market news and catalysts...",
                "llm_generate": "Generating market review via LLM (waiting for model response)...",
                "finalize": "Finalizing structured market review report...",
            }
        else:
            messages = {
                "indices": "正在獲取主要指數行情...",
                "market_stats": "正在獲取市場漲跌與成交額統計...",
                "sector_rankings": "正在獲取行業板塊與概念題材榜...",
                "news": "正在檢索市場資訊與熱點新聞...",
                "llm_generate": "正在調用大模型生成複盤報告（等待模型響應）...",
                "finalize": "正在整理結構化複盤報告...",
            }
        return messages.get(stage, "")

    def get_market_overview(
        self,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> MarketOverview:
        """
        獲取市場概覽資料
        
        Returns:
            MarketOverview: 市場概覽資料對象
        """
        # Overview date is the market-local trading date: it is both the
        # report-title date and the MarketLightSnapshot trade_date, so it
        # must come from the market's own timezone (e.g. US data reviewed
        # at Taipei 08:00 belongs to the previous New York trading day),
        # not from the runner's naive local time (UTC) or Taipei wall time.
        # tw/au already used get_market_now(); this extends it to every
        # region instead of leaving a naive datetime.now() fallback.
        now = get_market_now(self.region)
        today = now.strftime('%Y-%m-%d')
        overview = MarketOverview(date=today)
        
        # 1. 獲取主要指數行情（按 region 切換 A 股/美股）
        self._emit_progress(progress_callback, 20, self._stage_progress_message("indices"))
        overview.indices = self._get_main_indices()

        # 2. 獲取漲跌統計（A 股有，美股無等效資料）
        if self.profile.has_market_stats:
            self._emit_progress(progress_callback, 30, self._stage_progress_message("market_stats"))
            self._get_market_statistics(overview)

        # 3. 獲取板塊漲跌榜（A 股有，美股暫無）
        if self.profile.has_sector_rankings:
            self._emit_progress(progress_callback, 45, self._stage_progress_message("sector_rankings"))
            self._get_sector_rankings(overview)
            self._get_concept_rankings(overview)
        
        # 4. 獲取北向資金（可選）
        # self._get_north_flow(overview)
        
        return overview

    
    def _get_main_indices(self) -> List[MarketIndex]:
        """獲取主要指數實時行情"""
        indices = []

        try:
            logger.info("[Market] %s action=get_main_indices status=start", self._log_context())

            # 使用 DataFetcherManager 獲取指數行情（按 region 切換）
            data_list = self.data_manager.get_main_indices(region=self.region)

            if data_list:
                for item in data_list:
                    index = MarketIndex(
                        code=item['code'],
                        name=item['name'],
                        current=item['current'],
                        change=item['change'],
                        change_pct=item['change_pct'],
                        open=item['open'],
                        high=item['high'],
                        low=item['low'],
                        prev_close=item['prev_close'],
                        volume=item['volume'],
                        amount=item['amount'],
                        amplitude=item['amplitude']
                    )
                    indices.append(index)

            if not indices:
                logger.warning("[Market] %s action=get_main_indices status=empty", self._log_context())
            else:
                logger.info(
                    "[Market] %s action=get_main_indices status=success count=%d",
                    self._log_context(),
                    len(indices),
                )

        except Exception as e:
            logger.error("[Market] %s action=get_main_indices status=failed error=%s", self._log_context(), e)

        return indices

    def _get_market_statistics(self, overview: MarketOverview):
        """獲取市場漲跌統計"""
        try:
            logger.info("[Market] %s action=get_market_stats status=start", self._log_context())

            stats = self.data_manager.get_market_stats(purpose=f"market_review:{self.region}")

            if stats:
                overview.up_count = stats.get('up_count', 0)
                overview.down_count = stats.get('down_count', 0)
                overview.flat_count = stats.get('flat_count', 0)
                overview.limit_up_count = stats.get('limit_up_count', 0)
                overview.limit_down_count = stats.get('limit_down_count', 0)
                overview.total_amount = stats.get('total_amount', 0.0)
                overview.market_stats_received = True

                coverage = stats.get("coverage")
                if coverage:
                    overview.tencent_stats_coverage = (coverage["received"], coverage["expected"])
                logger.info(
                    "[Market] %s action=get_market_stats status=success up=%s down=%s flat=%s "
                    "limit_up=%s limit_down=%s amount=%.0f(100M)",
                    self._log_context(),
                    overview.up_count,
                    overview.down_count,
                    overview.flat_count,
                    overview.limit_up_count,
                    overview.limit_down_count,
                    overview.total_amount,
                )
            else:
                logger.warning("[Market] %s action=get_market_stats status=empty", self._log_context())

        except Exception as e:
            logger.error("[Market] %s action=get_market_stats status=failed error=%s", self._log_context(), e)

    def _get_sector_rankings(self, overview: MarketOverview):
        """獲取板塊漲跌榜"""
        try:
            logger.info("[Market] %s action=get_sector_rankings status=start", self._log_context())

            top_sectors, bottom_sectors = self.data_manager.get_sector_rankings(5)

            if top_sectors or bottom_sectors:
                overview.top_sectors = [row for row in top_sectors if row["change_pct"] > 0]
                overview.bottom_sectors = [row for row in bottom_sectors if row["change_pct"] < 0]

                logger.info(
                    "[Market] %s action=get_sector_rankings status=success top=%s bottom=%s",
                    self._log_context(),
                    [s['name'] for s in overview.top_sectors],
                    [s['name'] for s in overview.bottom_sectors],
                )
            else:
                logger.warning("[Market] %s action=get_sector_rankings status=empty", self._log_context())

        except Exception as e:
            logger.error("[Market] %s action=get_sector_rankings status=failed error=%s", self._log_context(), e)

    def _get_concept_rankings(self, overview: MarketOverview):
        """獲取概念/題材漲跌榜（fail-open）。"""
        try:
            logger.info("[Market] %s action=get_concept_rankings status=start", self._log_context())

            limit = 5
            top_concepts, bottom_concepts = self.data_manager.get_concept_rankings(limit, specific_themes=True)
            if not top_concepts and not bottom_concepts:
                top_concepts, bottom_concepts = self.data_manager.get_board_movers_sample_rankings(limit)

            if top_concepts or bottom_concepts:
                overview.top_concepts = top_concepts
                overview.bottom_concepts = bottom_concepts

                logger.info(
                    "[Market] %s action=get_concept_rankings status=success top=%s bottom=%s",
                    self._log_context(),
                    [s.get('name') for s in overview.top_concepts],
                    [s.get('name') for s in overview.bottom_concepts],
                )
            else:
                logger.warning("[Market] %s action=get_concept_rankings status=empty", self._log_context())

        except Exception as e:
            logger.warning("[Market] %s action=get_concept_rankings status=failed error=%s", self._log_context(), e)
    
    # def _get_north_flow(self, overview: MarketOverview):
    #     """獲取北向資金流入"""
    #     try:
    #         logger.info("[大盤] 獲取北向資金...")
    #         
    #         # 獲取北向資金資料
    #         df = ak.stock_hsgt_north_net_flow_in_em(symbol="北上")
    #         
    #         if df is not None and not df.empty:
    #             # 取最新一條資料
    #             latest = df.iloc[-1]
    #             if '當日淨流入' in df.columns:
    #                 overview.north_flow = float(latest['當日淨流入']) / 1e8  # 轉為億元
    #             elif '淨流入' in df.columns:
    #                 overview.north_flow = float(latest['淨流入']) / 1e8
    #                 
    #             logger.info(f"[大盤] 北向資金淨流入: {overview.north_flow:.2f}億")
    #             
    #     except Exception as e:
    #         logger.warning(f"[大盤] 獲取北向資金失敗: {e}")
    
    def search_market_news(self) -> List[Dict]:
        """
        搜索市場新聞
        
        Returns:
            新聞列表
        """
        if not self.search_service:
            logger.warning(
                "[Market] %s action=search_market_news status=skipped reason=no_search_service",
                self._log_context(),
            )
            return []
        
        all_news = []

        # 按 region 使用不同的新聞搜索詞
        search_queries = self.profile.news_queries
        review_language = self._get_review_language()
        market_names = {
            "cn": "大盤" if review_language == "zh" else "A-share market",
            "us": "美股市場" if review_language == "zh" else "US market",
            "hk": "港股市場" if review_language == "zh" else "HK market",
            "jp": "日本股市" if review_language == "zh" else "Japan stock market",
            "kr": "韓國股市" if review_language == "zh" else "Korea stock market",
            "tw": "台股市場" if review_language == "zh" else "Taiwan stock market",
            "au": "澳大利亞 ASX 市場" if review_language == "zh" else "Australian ASX stock market",
        }
        
        try:
            logger.info("[Market] %s action=search_market_news status=start", self._log_context())
            
            # 根據 region 設置搜索上下文名稱，避免美股搜索被解讀為 A 股語境
            market_name = market_names.get(self.region, "大盤")
            for query in search_queries:
                response = self.search_service.search_stock_news(
                    stock_code="market",
                    stock_name=market_name,
                    max_results=3,
                    focus_keywords=query.split()
                )
                if response and response.results:
                    all_news.extend(response.results)
                    logger.info(
                        "[Market] %s action=search_market_news status=query_success count=%d",
                        self._log_context(),
                        len(response.results),
                    )
            
            logger.info(
                "[Market] %s action=search_market_news status=success count=%d",
                self._log_context(),
                len(all_news),
            )
            
        except Exception as e:
            logger.error("[Market] %s action=search_market_news status=failed error=%s", self._log_context(), e)
        
        return all_news
    
    def generate_market_review(
        self,
        overview: MarketOverview,
        news: List,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> str:
        """
        使用大模型生成大盤複盤報告
        
        Args:
            overview: 市場概覽資料
            news: 市場新聞列表 (SearchResult 對象列表)
            
        Returns:
            大盤複盤報告文本
        """
        backend_error = self._get_analyzer_generation_backend_config_error()
        if backend_error is not None:
            logger.error(
                "[Market] %s action=generate_review status=failed error_type=%s error=%s",
                self._log_context(),
                type(backend_error).__name__,
                backend_error,
            )
            record_llm_run(
                success=False,
                provider=backend_error.provider or backend_error.backend,
                model=self._resolve_recorded_error_model(error=backend_error),
                call_type="market_review",
                error_type=type(backend_error).__name__,
                error_message=backend_error,
            )
            raise backend_error

        transport_cfg_err = (
            getattr(self.analyzer, "_transport_config_error", None)
            if self.analyzer is not None
            else None
        )
        if transport_cfg_err is not None and not self.analyzer.is_available():
            provider, model = self._get_analyzer_generation_backend_identity()
            err_code = getattr(transport_cfg_err, "error_code", None) or "native_config_error"
            record_llm_run(
                success=False,
                provider=provider,
                model=model,
                call_type="market_review",
                error_type="NativeConfigError",
                error_message=f"{err_code}: {transport_cfg_err}",
            )
            logger.warning(
                "[Market] %s action=generate_review status=fallback_template reason=%s detail=%s",
                self._log_context(),
                err_code,
                transport_cfg_err,
            )
            return self._with_tw_index_coverage(self._generate_template_review(overview, news), overview)

        if not self.analyzer or not self.analyzer.is_available():
            logger.warning(
                "[Market] %s action=generate_review status=fallback_template reason=no_analyzer",
                self._log_context(),
            )
            return self._with_tw_index_coverage(self._generate_template_review(overview, news), overview)

        # 構建 Prompt
        prompt = self._build_review_prompt(overview, news)

        self._emit_progress(progress_callback, 70, self._stage_progress_message("llm_generate"))
        logger.info("[Market] %s action=generate_review status=start", self._log_context())
        # Use public analyzer APIs so diagnostics reflect the actual execution backend.
        llm_started_at = time.perf_counter()
        provider, model = self._get_analyzer_generation_backend_identity()
        try:
            record_llm_run_started(
                provider=provider,
                model=model,
                call_type="market_review",
            )
            generation_result = self._generate_market_review_with_metadata(
                prompt,
                provider=provider,
                model=model,
            )
            review = generation_result.text if generation_result else None
            generation_diagnostics = (
                getattr(generation_result, "diagnostics", None) if generation_result is not None else None
            )
            if generation_result is not None:
                model = generation_result.model or model
                usage_payload = getattr(generation_result, "usage", None)
                provider = self._resolve_recorded_provider(
                    provider=generation_result.provider or generation_result.backend or provider,
                    model=model,
                    backend=generation_result.backend or "",
                    usage_provider=(
                        usage_payload.get("provider") if isinstance(usage_payload, dict) else ""
                    ),
                    response_model=(
                        usage_payload.get("response_model") if isinstance(usage_payload, dict) else ""
                    ),
                )
        except Exception as exc:
            error_provider = getattr(exc, "provider", None) or getattr(exc, "backend", None) or provider
            error_model = self._resolve_recorded_error_model(
                error=exc,
                fallback_model=model,
            )
            record_llm_run(
                success=False,
                provider=error_provider,
                model=error_model,
                call_type="market_review",
                duration_ms=int((time.perf_counter() - llm_started_at) * 1000),
                error_type=type(exc).__name__,
                error_message=exc,
            )
            raise

        diag_reason = (
            generation_diagnostics.get("reason")
            if isinstance(generation_diagnostics, dict)
            else None
        )
        failed_all_models = diag_reason == "all_models_failed"
        is_native_config_err = diag_reason in {
            "unsupported_provider_requires_gateway",
            "vertex_auth_dependency_missing",
            "missing_vertex_project",
            "unsupported_vertex_model",
            "unsupported_text_completions",
            "conflicting_api_version",
            "missing_api_base",
            "invalid_deployment_param",
        }
        if review:
            recorded_error_type = None
            recorded_error_message: Any = None
        elif is_native_config_err:
            recorded_error_type = "NativeConfigError"
            diag_msg = (
                str(generation_diagnostics.get("message") or "").strip()
                if isinstance(generation_diagnostics, dict)
                else ""
            )
            recorded_error_message = f"{diag_reason}: {diag_msg}" if diag_msg else str(diag_reason)
        elif failed_all_models:
            recorded_error_type = "AllModelsFailed"
            recorded_error_message = generation_diagnostics
        else:
            recorded_error_type = "EmptyResponse"
            recorded_error_message = "empty market review response"
        record_llm_run(
            success=bool(review),
            provider=provider,
            model=model,
            call_type="market_review",
            duration_ms=int((time.perf_counter() - llm_started_at) * 1000),
            error_type=recorded_error_type,
            error_message=recorded_error_message,
        )

        if review:
            logger.info(
                "[Market] %s action=generate_review status=success length=%d",
                self._log_context(),
                len(review),
            )
            # Inject structured data tables into LLM prose sections
            return self._with_tw_index_coverage(self._inject_data_into_review(review, overview, news), overview)

        if is_native_config_err:
            logger.warning(
                "[Market] %s action=generate_review status=fallback_template reason=%s detail=%s",
                self._log_context(),
                diag_reason,
                generation_diagnostics.get("message") if isinstance(generation_diagnostics, dict) else "",
            )
        else:
            logger.warning(
                "[Market] %s action=generate_review status=fallback_template reason=empty_llm_response",
                self._log_context(),
            )
        return self._with_tw_index_coverage(self._generate_template_review(overview, news), overview)

    def _tencent_stats_coverage_note(self, overview: MarketOverview, language: str) -> str:
        coverage = overview.tencent_stats_coverage
        if not coverage:
            return ""
        received, expected = coverage
        count = f"{received:,}/{expected:,}"
        return {
            "zh": f"市場統計來自騰訊行情，覆蓋本地滬深北股票名單中的 {count} 只；統計值僅反映已覆蓋標的。",
            "en": f"Tencent quotes covered {count} stocks on the local mainland roster. Market statistics reflect covered symbols only.",
            "ko": f"텐센트 시세는 중국 본토 종목 명단 중 {count}개를 포함합니다. 시장 통계는 해당 종목만 반영합니다.",
        }[language]

    def _tw_index_coverage_lines(self, overview: MarketOverview) -> List[str]:
        """Keep missing Taiwan index coverage explicit even when an LLM omits it."""
        if self.region != "tw":
            return []
        available = {index.code for index in overview.indices}
        missing = [code for code in ("TWII", "TWOII") if code not in available]
        suffix = {"zh": "行情缺失", "en": "data unavailable", "ko": "데이터 없음"}[self._get_output_language()]
        return [f"- {code}: {suffix}" for code in missing]

    def _with_tw_index_coverage(self, report: str, overview: MarketOverview) -> str:
        lines = self._tw_index_coverage_lines(overview)
        if not lines:
            return report
        title = _DATA_LIMITS_TITLES[self._get_output_language()]
        return f"{report.rstrip()}\n\n### {title}\n" + "\n".join(lines) + "\n"

    def _get_analyzer_generation_backend_config_error(self) -> Optional[GenerationError]:
        """Return analyzer backend config errors without relying on dynamic mock attributes."""
        if self.analyzer is None:
            try:
                resolve_generation_backend_id(self.config)
                resolve_generation_fallback_backend_id(self.config)
            except GenerationError as exc:
                return exc
            return None
        missing = object()
        if getattr_static(self.analyzer, "get_generation_backend_config_error", missing) is missing:
            return None
        method = getattr(self.analyzer, "get_generation_backend_config_error", None)
        if not callable(method):
            return None
        error = method()
        return error if isinstance(error, GenerationError) else None

    def _get_configured_generation_backend_identity(self) -> tuple[str, str]:
        """Best-effort backend identity for legacy analyzers without metadata APIs."""
        backend_id = str(getattr(self.config, "generation_backend", "") or "").strip().lower()
        if not backend_id:
            backend_id = LITELLM_BACKEND_ID
        if backend_id in LOCAL_CLI_GENERATION_BACKEND_IDS:
            return backend_id, backend_id
        return backend_id, str(getattr(self.config, "litellm_model", "") or "")

    def _get_legacy_analyzer_generation_backend_identity(self) -> tuple[str, str]:
        """Return a neutral identity for injected analyzers that expose no metadata APIs."""
        return _LEGACY_ANALYZER_BACKEND_ID, _LEGACY_ANALYZER_BACKEND_ID

    def _get_analyzer_generation_backend_identity(self) -> tuple[str, str]:
        """Use analyzer metadata API when available, otherwise fall back to configured identity."""
        if self.analyzer is None:
            return self._get_configured_generation_backend_identity()
        missing = object()
        if getattr_static(self.analyzer, "get_generation_backend_identity", missing) is not missing:
            method = getattr(self.analyzer, "get_generation_backend_identity", None)
            if callable(method):
                return method()
        return self._get_legacy_analyzer_generation_backend_identity()

    def _generate_market_review_with_metadata(
        self,
        prompt: str,
        *,
        provider: str,
        model: str,
    ) -> Optional[GenerationResult]:
        """Support legacy analyzers that only implement the public generate_text() contract."""
        if self.analyzer is None:
            return None
        missing = object()
        if getattr_static(self.analyzer, "generate_text_with_metadata", missing) is not missing:
            method = getattr(self.analyzer, "generate_text_with_metadata", None)
            if callable(method):
                return method(
                    prompt,
                    max_tokens=8192,
                    temperature=0.7,
                )

        if getattr_static(self.analyzer, "generate_text", missing) is missing:
            raise AttributeError(
                "analyzer must implement generate_text_with_metadata() or generate_text()"
            )
        legacy_method = getattr(self.analyzer, "generate_text", None)
        if not callable(legacy_method):
            raise AttributeError(
                "analyzer must implement generate_text_with_metadata() or generate_text()"
            )
        review = legacy_method(
            prompt,
            max_tokens=8192,
            temperature=0.7,
        )
        if review is None:
            return None
        return GenerationResult(
            text=review,
            provider=provider,
            model=model,
            backend=provider,
            usage={},
        )

    def build_market_review_payload(
        self,
        overview: MarketOverview,
        news: List,
        report: str,
        market_light_snapshot: Optional[Dict[str, Any]] = None,
        llm_structured: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build the structured market-review contract consumed by API, Web, and notifications.

        Issue #1584: ``llm_structured`` is the (already extracted) LLM appendix; every
        enhanced field below is optional and degrades per-field to null/omission so a
        malformed appendix can never break report generation or old consumers.
        """
        language = self._get_output_language()
        sections = self._split_report_sections(report)
        title = self._extract_report_title(report) or self._get_review_title(overview.date).lstrip("# ").strip()
        light = (
            market_light_snapshot or self.build_market_light_snapshot(overview)
            if self._supports_market_light()
            else None
        )
        breadth_dimensions = None
        if isinstance(light, dict):
            dimensions = light.get("dimensions")
            if isinstance(dimensions, dict):
                breadth_dimensions = dimensions.get("breadth")

        breadth_supported = bool(self.profile.has_market_stats)
        if breadth_supported and isinstance(breadth_dimensions, dict) and "available" in breadth_dimensions:
            breadth_supported = bool(breadth_dimensions.get("available"))

        has_breadth_data = False
        if breadth_supported:
            if isinstance(breadth_dimensions, dict) and "available" in breadth_dimensions:
                has_breadth_data = bool(breadth_dimensions.get("available"))
            else:
                breadth_available = overview.up_count + overview.down_count + overview.flat_count > 0
                limit_available = overview.limit_up_count + overview.limit_down_count > 0
                has_breadth_data = bool(breadth_available or limit_available)

        payload = {
            "version": 1,
            "kind": "market_review",
            "region": self.region,
            "language": language,
            "color_scheme": getattr(
                getattr(self, "config", None),
                "market_review_color_scheme",
                "green_up",
            ),
            "title": title,
            "generated_at": _taipei_now().isoformat(),
            "date": overview.date,
            "market_scope": self._get_market_scope_name(language),
            "indices": [idx.to_dict() for idx in overview.indices],
            "sectors": {
                "top": list(overview.top_sectors or []),
                "bottom": list(overview.bottom_sectors or []),
            },
            "concepts": {
                "top": list(overview.top_concepts or []),
                "bottom": list(overview.bottom_concepts or []),
            },
            "news": [self._normalize_news_item(item) for item in (news or [])[:8]],
            "sections": sections,
            "markdown_report": report,
        }

        if light is not None:
            payload["market_light"] = light

        if has_breadth_data:
            payload["breadth"] = {
                "up_count": overview.up_count,
                "down_count": overview.down_count,
                "flat_count": overview.flat_count,
                "limit_up_count": overview.limit_up_count,
                "limit_down_count": overview.limit_down_count,
                "total_amount": overview.total_amount,
                "turnover_unit": self._get_turnover_unit_label(),
            }

        self._apply_structured_market_review_fields(payload, overview, light, llm_structured)

        return payload

    # ------------------------------------------------------------------
    # Issue #1584: 大盤複盤結構化字段（可選增強）
    # ------------------------------------------------------------------

    @classmethod
    def _extract_structured_market_review_appendix(
        cls,
        text: str,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Split the machine-readable fenced-JSON appendix from the review markdown.

        Fail-open: the original text and ``None`` are returned whenever no valid
        appendix exists, so old-style reports stay byte-identical.
        """
        if not text or "```" not in text:
            return text, None
        try:
            matches = list(_MARKET_REVIEW_FENCE_PATTERN.finditer(text))
        except Exception:
            return text, None
        for match in reversed(matches):
            data = cls._parse_market_review_json_candidate(match.group("body"))
            if data is None:
                continue
            if not (_MARKET_REVIEW_STRUCTURED_KEYS & set(data.keys())):
                continue
            head = text[: match.start()].rstrip()
            # 剝離緊鄰附錄、因附錄而遺留的分隔線（如 “---”），保持正文自然收尾。
            head = re.sub(r"\n\s*-{3,}\s*$", "", head).rstrip()
            # Issue #1584: 僅移除附錄 fence 本身，保留其後文本（如資料注入追加的
            # 兜底板塊/概念表），避免剝離附錄時把 fence 之後的內容一併截斷。
            tail = text[match.end():].strip()
            cleaned = f"{head}\n\n{tail}" if tail else head
            return cleaned, data
        return text, None

    @staticmethod
    def _parse_market_review_json_candidate(raw: Any) -> Optional[Dict[str, Any]]:
        try:
            data = json.loads(raw)
        except (TypeError, ValueError, RecursionError):
            # RecursionError：超深嵌套附錄 JSON 解碼超限，按畸形附錄 fail-open，
            # 保留已生成的 Markdown 正文，絕不讓附錄解析打斷複盤主流程。
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _clean_structured_text(value: Any, *, limit: int) -> Optional[str]:
        if not isinstance(value, str):
            return None
        text = value.strip()
        if not text:
            return None
        if _MARKET_REVIEW_LONE_SURROGATE_PATTERN.search(text):
            # 僅剔除未配對的代理碼點：成對代理已被 json 解碼為正常的非 BMP 字符（如 emoji）。
            text = _MARKET_REVIEW_LONE_SURROGATE_PATTERN.sub("", text).strip()
            if not text:
                return None
        return text[:limit]

    @classmethod
    def _index_code_key(cls, value: Any) -> str:
        """Normalize an index code (internal or a common quote symbol) into a matching key.

        ^N225 / 000001.SH / SZ399001 / ^GSPC all reduce to the key of their internal
        code (N225 / sh000001 / sz399001 / SPX). Unknown text is returned lowercased.
        """
        text = str(value or "").strip().lower()
        if not text:
            return ""
        text = text.lstrip("^")  # Yahoo Finance 行情符號前綴
        head, sep, tail = text.partition(".")
        if sep and tail.isdigit() and head in _MARKET_REVIEW_INDEX_EXCHANGE_PREFIXES:
            text = tail  # SH.000001 → 000001
        elif sep and tail in _MARKET_REVIEW_INDEX_EXCHANGE_SUFFIXES:
            text = head  # 000001.SH / HSTECH.HK → 000001 / hstech
        if len(text) == 8 and text[:2] in _MARKET_REVIEW_INDEX_EXCHANGE_PREFIXES and text[2:].isdigit():
            text = text[2:]  # SH000001 / sz399001 → 000001 / 399001
        yf_symbol, _ = get_us_index_yf_symbol(text)
        if yf_symbol:
            return yf_symbol.lstrip("^").lower()  # SPX / GSPC / DJIA → gspc / gspc / dji
        return _MARKET_REVIEW_INDEX_SYMBOL_ALIASES.get(text, text)

    @classmethod
    def _resolve_structured_index_target(
        cls,
        annotation: Dict[str, Any],
        indices: List[Any],
    ) -> Optional[Dict[str, Any]]:
        """Find the payload index an LLM index annotation belongs to.

        OR-COR-f4725a90：先按歸一化代碼匹配（兼容行情符號別名），再按名稱回退
        （精確 → 交叉字段 → 唯一包含）。無法唯一確定時返回 None，絕不猜測掛載。
        """
        rows = [idx for idx in indices if isinstance(idx, dict)]
        by_code = {cls._index_code_key(idx.get("code")): idx for idx in rows}
        by_name = {str(idx.get("name") or "").strip().lower(): idx for idx in rows}

        code_key = cls._index_code_key(annotation.get("code"))
        code_match = by_code.get(code_key) if code_key else None
        raw_code = str(annotation.get("code") or "").strip().lower()
        name_key = str(annotation.get("name") or "").strip().lower()
        name_match = by_name.get(name_key) if name_key else None
        if code_match is not None and name_match is not None and code_match is not name_match:
            # OR-COR-835dbd99：code 與 name 兩個標識各自命中不同行情，標識衝突。
            # 點評歸屬不明，遵循“匹配不唯一/衝突時不掛載”，絕不猜測掛到 code 命中的行。
            return None
        if code_match is not None:
            return code_match
        name_key = str(annotation.get("name") or "").strip().lower()
        if name_key and name_key in by_name:
            return by_name[name_key]
        # 模型偶爾把名稱填進 code、或把代碼填進 name：交叉再試一次。
        if raw_code and raw_code in by_name:
            return by_name[raw_code]
        if name_key and cls._index_code_key(name_key) in by_code:
            return by_code[cls._index_code_key(name_key)]
        # 名稱唯一包含才掛載（如“標普500”⊂“標普500指數”）；“上證”同時命中多個指數則放棄。
        for name_candidate in (name_key, raw_code):
            if not name_candidate:
                continue
            candidates = [
                idx
                for idx in rows
                if (index_name := str(idx.get("name") or "").strip().lower())
                and (name_candidate in index_name or index_name in name_candidate)
            ]
            if len(candidates) == 1:
                return candidates[0]
        return None

    def _apply_structured_market_review_fields(
        self,
        payload: Dict[str, Any],
        overview: MarketOverview,
        light: Optional[Dict[str, Any]],
        llm_structured: Optional[Dict[str, Any]],
    ) -> None:
        """Merge validated structured fragments into the payload (all optional)."""
        structured = self._normalize_structured_market_review_fields(llm_structured)

        summary = structured.get("summary")
        if summary is None and isinstance(llm_structured, dict) and isinstance(llm_structured.get("summary"), dict):
            # Issue #1584: LLM 給出了 summary 但全部字段為 null/非法被歸一化丟棄時，
            # 仍按文檔承諾逐字段兜底（temperature 回落到市場亮燈分），而非整體跳過。
            summary = {
                "temperature": None,
                "market_status": None,
                "position_advice": None,
                "core_conclusion": None,
            }
        if summary is not None:
            if summary.get("temperature") is None and isinstance(light, dict):
                light_score = light.get("score")
                if isinstance(light_score, int) and not isinstance(light_score, bool):
                    summary["temperature"] = light_score
            if any(summary.get(key) is not None for key in summary):
                payload["summary"] = summary

        annotations = structured.get("_index_annotations") or []
        if annotations and isinstance(payload.get("indices"), list):
            for annotation in annotations:
                target = self._resolve_structured_index_target(annotation, payload["indices"])
                if target is None:
                    continue
                if annotation.get("comment"):
                    target["comment"] = annotation["comment"]

        breadth = payload.get("breadth")
        if isinstance(breadth, dict):
            diagnosis = structured.get("divergence_diagnosis") or self._build_divergence_diagnosis(overview)
            if diagnosis:
                breadth["divergence_diagnosis"] = diagnosis

        if structured.get("style_rotation"):
            payload["style_rotation"] = structured["style_rotation"]
        if structured.get("catalysts"):
            payload["catalysts"] = structured["catalysts"]
        if structured.get("next_day_plan"):
            payload["next_day_plan"] = structured["next_day_plan"]
        if structured.get("cross_market_note"):
            payload["cross_market_note"] = structured["cross_market_note"]

    def _normalize_structured_market_review_fields(
        self,
        data: Any,
    ) -> Dict[str, Any]:
        """Validate LLM appendix fields one by one; drop anything malformed."""
        if not isinstance(data, dict):
            return {}
        normalized: Dict[str, Any] = {}
        try:
            summary = self._normalize_structured_summary(data.get("summary"))
            if summary is not None:
                normalized["summary"] = summary
            annotations = self._normalize_structured_index_annotations(data.get("indices"))
            if annotations:
                normalized["_index_annotations"] = annotations
            breadth = data.get("breadth")
            diagnosis = (
                self._clean_structured_text(
                    breadth.get("divergence_diagnosis") if isinstance(breadth, dict) else None,
                    limit=300,
                )
            )
            if diagnosis:
                normalized["divergence_diagnosis"] = diagnosis
            style_rotation = self._normalize_style_rotation(data.get("style_rotation"))
            if style_rotation is not None:
                normalized["style_rotation"] = style_rotation
            catalysts = self._normalize_catalysts(data.get("catalysts"))
            if catalysts:
                normalized["catalysts"] = catalysts
            next_day_plan = self._normalize_next_day_plan(data.get("next_day_plan"))
            if next_day_plan is not None:
                normalized["next_day_plan"] = next_day_plan
            cross_market_note = self._clean_structured_text(data.get("cross_market_note"), limit=400)
            if cross_market_note:
                normalized["cross_market_note"] = cross_market_note
        except Exception as exc:
            # 單字段解析異常時保留已解析部分，絕不影響複盤主流程。
            logger.debug("[Market] %s action=normalize_structured_fields status=degraded error=%s", self._log_context(), exc)
        return normalized

    @classmethod
    def _normalize_structured_summary(cls, value: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(value, dict):
            return None
        temperature = value.get("temperature")
        if isinstance(temperature, bool):
            temperature = None
        elif isinstance(temperature, (int, float, str)):
            try:
                temperature = int(round(float(str(temperature).strip())))
            except (TypeError, ValueError, OverflowError):
                # "1e309" 等超範圍值會讓 float/round 拋 OverflowError，
                # 必須與 TypeError/ValueError 一樣按該字段非法降級，
                # 否則異常冒泡到 _normalize_structured_market_review_fields
                # 的整包 try，吞掉 market_status/indices 等全部兄弟字段。
                temperature = None
        else:
            temperature = None
        if temperature is not None and not 0 <= temperature <= 100:
            temperature = None
        summary = {
            "temperature": temperature,
            "market_status": cls._clean_structured_text(value.get("market_status"), limit=60),
            "position_advice": cls._clean_structured_text(value.get("position_advice"), limit=60),
            "core_conclusion": cls._clean_structured_text(value.get("core_conclusion"), limit=200),
        }
        if all(item is None for item in summary.values()):
            return None
        return summary

    @classmethod
    def _normalize_structured_index_annotations(cls, value: Any) -> List[Dict[str, Any]]:
        if not isinstance(value, list):
            return []
        annotations: List[Dict[str, Any]] = []
        for item in value[:16]:
            if not isinstance(item, dict):
                continue
            code = cls._clean_structured_text(item.get("code"), limit=32)
            name = cls._clean_structured_text(item.get("name"), limit=60)
            if not code and not name:
                continue
            comment = cls._clean_structured_text(item.get("comment"), limit=160)
            if comment is None:
                # OR-COR-91e5bc73：指數行情不含歷史收盤價/均線數值，模型回傳的 ma_status
                # 屬未驗證推斷，已從附錄契約移除、不再接受；無點評的條目直接丟棄。
                continue
            annotations.append({"code": code, "name": name, "comment": comment})
        return annotations

    @classmethod
    def _normalize_style_rotation(cls, value: Any) -> Optional[Dict[str, Any]]:
        if isinstance(value, dict):
            signal = cls._clean_structured_text(value.get("signal"), limit=60)
            comment = cls._clean_structured_text(value.get("comment"), limit=300)
            if signal or comment:
                return {"signal": signal, "comment": comment}
            return None
        comment = cls._clean_structured_text(value, limit=300)
        if comment:
            return {"signal": None, "comment": comment}
        return None

    @classmethod
    def _normalize_catalysts(cls, value: Any) -> List[Dict[str, Any]]:
        if not isinstance(value, list):
            return []
        catalysts: List[Dict[str, Any]] = []
        for item in value[:8]:
            if not isinstance(item, dict):
                continue
            title = cls._clean_structured_text(item.get("title"), limit=120)
            if not title:
                continue
            direction_raw = cls._clean_structured_text(item.get("direction"), limit=20)
            direction = (
                _MARKET_REVIEW_CATALYST_DIRECTIONS.get(direction_raw.lower())
                if direction_raw
                else None
            )
            digested_raw = item.get("digested")
            digested: Optional[bool] = None
            if isinstance(digested_raw, bool):
                digested = digested_raw
            elif isinstance(digested_raw, (str, int)) and not isinstance(digested_raw, float):
                digested_text = str(digested_raw).strip().lower()
                if digested_text in _MARKET_REVIEW_DIGESTED_TRUE:
                    digested = True
                elif digested_text in _MARKET_REVIEW_DIGESTED_FALSE:
                    digested = False
            catalysts.append({
                "title": title,
                "direction": direction,
                "scope": cls._clean_structured_text(item.get("scope"), limit=80),
                "persistence": cls._clean_structured_text(item.get("persistence"), limit=40),
                "digested": digested,
            })
        return catalysts

    @classmethod
    def _normalize_next_day_plan(cls, value: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(value, dict):
            return None
        watchlist: List[str] = []
        raw_watchlist = value.get("watchlist")
        if isinstance(raw_watchlist, list):
            for item in raw_watchlist[:8]:
                text = cls._clean_structured_text(item, limit=80)
                if text:
                    watchlist.append(text)
        plan = {
            "watchlist": watchlist or None,
            "position_advice": cls._clean_structured_text(value.get("position_advice"), limit=80),
            "invalidation": cls._clean_structured_text(value.get("invalidation"), limit=160),
            "notes": cls._clean_structured_text(value.get("notes"), limit=300),
        }
        if all(item is None for item in plan.values()):
            return None
        return plan

    def _build_divergence_diagnosis(self, overview: MarketOverview) -> Optional[str]:
        """Deterministic breadth-vs-index divergence diagnosis (Issue #1584 fallback)."""
        participation = (overview.up_count or 0) + (overview.down_count or 0)
        limit_total = (overview.limit_up_count or 0) + (overview.limit_down_count or 0)
        if participation <= 0 and limit_total <= 0 and not overview.total_amount:
            return None

        is_en = self._get_output_language() == "en"
        index_changes = [idx.change_pct for idx in overview.indices if idx.change_pct is not None]
        avg_change = sum(index_changes) / len(index_changes) if index_changes else None
        up_ratio = (overview.up_count / participation) if participation else None

        parts: List[str] = []
        if up_ratio is not None and avg_change is not None:
            if avg_change >= 0.3 and up_ratio <= 0.45:
                parts.append(
                    (
                        f"major indices averaged {avg_change:+.2f}% but only {up_ratio:.0%} of stocks "
                        "advanced; index and stock breadth diverge, heavyweight support is evident"
                    )
                    if is_en
                    else (
                        f"主要指數平均上漲 {avg_change:+.2f}%，但上漲家數佔比僅 {up_ratio:.0%}，"
                        "指數與個股寬度背離，權重護盤特徵明顯"
                    )
                )
            elif avg_change <= -0.3 and up_ratio >= 0.55:
                parts.append(
                    (
                        f"major indices averaged {avg_change:+.2f}% yet {up_ratio:.0%} of stocks still "
                        "advanced; stock breadth has not weakened in line with the indices"
                    )
                    if is_en
                    else (
                        f"主要指數平均下跌 {avg_change:+.2f}%，但上漲家數佔比仍有 {up_ratio:.0%}，"
                        "個股寬度未隨指數同步走弱"
                    )
                )
        if not parts and up_ratio is not None:
            if up_ratio >= 0.6:
                parts.append(
                    f"{up_ratio:.0%} of stocks advanced, breadth is expanding"
                    if is_en
                    else f"上漲家數佔比 {up_ratio:.0%}，市場寬度擴散"
                )
            elif up_ratio <= 0.4:
                parts.append(
                    f"only {up_ratio:.0%} of stocks advanced, breadth is shrinking"
                    if is_en
                    else f"上漲家數佔比僅 {up_ratio:.0%}，市場寬度收縮"
                )
            elif avg_change is not None and (avg_change >= 0) == (up_ratio >= 0.5):
                # 只有真正做過指數對比、且指數與個股漲跌方向一致，才允許給出“寬度與指數匹配”的結論。
                parts.append(
                    f"{up_ratio:.0%} of stocks advanced, breadth matches the index move"
                    if is_en
                    else f"上漲家數佔比 {up_ratio:.0%}，寬度與指數表現基本匹配"
                )
            elif avg_change is not None:
                # OR-COR-97335eff：指數與個股漲跌方向相反（如指數下跌但上漲家數過半），
                # “匹配”定性缺乏依據，僅陳述觀測值。
                parts.append(
                    f"{up_ratio:.0%} of stocks advanced"
                    if is_en
                    else f"上漲家數佔比 {up_ratio:.0%}"
                )
            else:
                parts.append(
                    f"{up_ratio:.0%} of stocks advanced, advancers and decliners are roughly balanced"
                    if is_en
                    else f"上漲家數佔比 {up_ratio:.0%}，漲跌家數大致均衡"
                )
            if avg_change is None:
                # OR-COR-c81484a4：指數行情全部缺失時沒有做過指數對比，任何“寬度與指數匹配”
                # 的結論都無依據；明確說明僅基於漲跌家數統計、缺少指數對比。
                parts.append(
                    "index quotes unavailable, based on advancers/decliners only with no index comparison"
                    if is_en
                    else "指數行情缺失，僅基於漲跌家數統計、未與指數表現對比"
                )
        if limit_total:
            parts.append(
                f"limit-up {overview.limit_up_count} / limit-down {overview.limit_down_count}"
                if is_en
                else f"漲停 {overview.limit_up_count} 家、跌停 {overview.limit_down_count} 家"
            )
        if overview.total_amount:
            parts.append(
                f"turnover {overview.total_amount:.0f} ({self._get_turnover_unit_label()})"
                if is_en
                else f"成交額 {overview.total_amount:.0f} {self._get_turnover_unit_label()}"
            )
        return "；".join(parts) if parts else None

    def _supports_market_light(self) -> bool:
        return self.region in MARKET_LIGHT_REGIONS

    @staticmethod
    def _extract_report_title(report: str) -> str:
        for line in (report or "").splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                return stripped.lstrip("#").strip()
        return ""

    @classmethod
    def _split_report_sections(cls, report: str) -> List[Dict[str, str]]:
        text = (report or "").strip()
        if not text:
            return []
        matches = list(re.finditer(r"^(#{2,3})\s+(.+?)\s*$", text, flags=re.MULTILINE))
        if not matches:
            return [{"key": "full_review", "title": "Review", "markdown": text}]

        sections: List[Dict[str, str]] = []
        first_match = matches[0]
        starts_with_report_title = first_match.start() == 0 and first_match.group(1) == "##"
        content_start_index = 1 if starts_with_report_title else 0
        intro_start = first_match.end() if starts_with_report_title else 0
        intro_end = (
            matches[1].start()
            if starts_with_report_title and len(matches) > 1
            else (len(text) if starts_with_report_title else matches[0].start())
        )
        intro = text[intro_start:intro_end].strip()
        if intro:
            sections.append({"key": "overview", "title": "Overview", "markdown": intro})

        for index, match in enumerate(matches[content_start_index:], start=content_start_index):
            start = match.end()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            title = match.group(2).strip()
            markdown = text[start:end].strip()
            if not markdown:
                continue
            key = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "_", title).strip("_").lower()
            sections.append({
                "key": key or f"section_{index + 1}",
                "title": title,
                "markdown": markdown,
            })
        return sections

    @classmethod
    def _normalize_news_item(cls, item: Any) -> Dict[str, str]:
        return {
            "title": cls._compact_news_text(cls._get_news_field(item, "title"), limit=120),
            "snippet": cls._compact_news_text(cls._get_news_field(item, "snippet"), limit=260),
            "source": cls._compact_news_text(cls._get_news_field(item, "source"), limit=80),
            "published_date": cls._compact_news_text(cls._get_news_field(item, "published_date"), limit=40),
            "url": cls._compact_news_text(cls._get_news_field(item, "url"), limit=240),
        }
    
    def _inject_data_into_review(
        self,
        review: str,
        overview: MarketOverview,
        news: Optional[List] = None,
    ) -> str:
        """Inject structured data tables into the corresponding LLM prose sections."""
        # Build data blocks
        stats_block = self._build_stats_block(overview)
        indices_block = self._build_indices_block(overview)
        sector_block = self._build_sector_block(overview)
        patterns = (
            _ENGLISH_SECTION_PATTERNS
            if self._get_review_language() == "en"
            else _CHINESE_SECTION_PATTERNS
        )

        if stats_block:
            review = self._insert_after_section(
                review,
                patterns["market_summary"],
                stats_block,
            )

        if indices_block:
            review = self._insert_after_section(
                review,
                patterns["index_commentary"],
                indices_block,
            )

        if sector_block:
            original_review = review
            review = self._insert_after_section(
                review,
                patterns["sector_highlights"],
                sector_block,
            )
            if review == original_review and sector_block not in review:
                fallback_heading = (
                    "### 4. Sector Highlights"
                    if self._get_review_language() == "en"
                    else "### 三、板块主线"
                )
                review = f"{review.rstrip()}\n\n{fallback_heading}\n{sector_block}\n"

        return review

    @staticmethod
    def _insert_after_section(text: str, heading_pattern: str, block: str) -> str:
        """Insert a data block at the end of a markdown section (before the next ### heading)."""
        import re
        # Find the heading
        match = re.search(heading_pattern, text)
        if not match:
            return text
        start = match.end()
        # Find the next ### heading after this one
        next_heading = re.search(r'\n###\s', text[start:])
        if next_heading:
            insert_pos = start + next_heading.start()
        else:
            # No next heading — append at end
            insert_pos = len(text)
        # Insert the block before the next heading, with spacing
        return text[:insert_pos].rstrip() + '\n\n' + block + '\n\n' + text[insert_pos:].lstrip('\n')

    def _build_stats_block(self, overview: MarketOverview) -> str:
        """Build market statistics block."""
        has_stats = overview.has_market_stats
        has_market_signal = bool(self._supports_market_light() and (overview.indices or has_stats))
        if not has_stats and not has_market_signal:
            return ""
        light = self.build_market_light_snapshot(overview) if has_market_signal else None
        if self._get_review_language() == "en":
            lines = []
            if isinstance(light, dict):
                lines.extend(
                    [
                        f"- **Market Signal**: {light['score']}/100 "
                        f"({light['temperature_label']}, {light['label']})",
                        f"- **Drivers**: {'; '.join(light['reasons'])}",
                        f"- **Guidance**: {light['guidance']}",
                    ]
                )
            if has_stats:
                if lines:
                    lines.append("")
                lines.append(
                    f"- **Breadth**: Advancers {overview.up_count} / Decliners {overview.down_count} / "
                    f"Flat {overview.flat_count}; "
                    f"Limit-up {overview.limit_up_count} / Limit-down {overview.limit_down_count}; "
                    f"Turnover {overview.total_amount:.0f} ({self._get_turnover_unit_label()})"
                )
            return "\n".join(lines)
        lines = []
        score = light["score"] if isinstance(light, dict) else None
        label = light["temperature_label"] if isinstance(light, dict) else ""
        participation = overview.up_count + overview.down_count
        up_ratio = overview.up_count / participation if participation else 0.0
        limit_spread = overview.limit_up_count - overview.limit_down_count
        if isinstance(light, dict) and score is not None:
            lines.extend(
                [
                    f"- **盤面信號**：{score}/100（{label}，{light['label']}）",
                    f"- **信號依據**：{'；'.join(light['reasons'])}",
                    f"- **操作建議**：{light['guidance']}",
                ]
            )
        if has_stats:
            if lines:
                lines.append("")
            lines.extend(
                [
                    "| 指標 | 數值 | 觀察 |",
                    "|------|------|------|",
                    # Row labels use Taiwan Traditional Chinese; share_image.py
                    # matches this table in both scripts (_find_table(...,
                    # "上涨", "成交额") or ("上漲", "成交額")) for the poster
                    # breadth strip.
                    f"| 上漲/下跌/平盤 | {overview.up_count} / {overview.down_count} / {overview.flat_count} | 上漲佔比(不含平盤) {up_ratio:.1%} |",
                    f"| 漲停/跌停 | {overview.limit_up_count} / {overview.limit_down_count} | 漲跌停差 {limit_spread:+d} |",
                    f"| 兩市成交額 | {overview.total_amount:.0f} 億 | {self._describe_turnover(overview.total_amount)} |",
                ]
            )
        return "\n".join(lines)

    @staticmethod
    def _get_directional_index_changes(overview: MarketOverview) -> List[float]:
        """Exclude VIX volatility returns from the directional index average."""
        return [
            idx.change_pct
            for idx in overview.indices
            if idx.change_pct is not None
            and str(idx.code or "").strip().upper() not in {"VIX", "^VIX"}
        ]

    def build_market_light_snapshot(self, overview: MarketOverview) -> Dict[str, Any]:
        """Build a deterministic market-light snapshot from structured breadth data."""
        scores = self._build_market_light_scores(overview)
        score = int(scores["score"])
        temperature_label = str(scores["temperature_label"])
        if score >= 60:
            status = "green"
        elif score >= 40:
            status = "yellow"
        else:
            status = "red"

        if self._get_review_language() == "en":
            label_map = {
                "green": "risk-on",
                "yellow": "balanced",
                "red": "risk-off",
            }
            guidance_map = {
                "green": "Risk appetite is acceptable; focus on leading themes and position discipline.",
                "yellow": "Signals are mixed; keep position sizing moderate and wait for confirmation.",
                "red": "Risk is elevated; prioritize drawdown control and avoid chasing weak rebounds.",
            }
            reasons = self._build_market_light_reasons_en(overview, score)
        else:
            label_map = {
                "green": "可進攻",
                "yellow": "需觀察",
                "red": "偏防守",
            }
            guidance_map = {
                "green": "風險偏好尚可，關注主線延續與部位紀律。",
                "yellow": "信號分化，控制部位並等待量價確認。",
                "red": "風險偏高，優先控制回撤，避免追高弱反彈。",
            }
            reasons = self._build_market_light_reasons_zh(overview, score)

        coverage = overview.tencent_stats_coverage
        quote_coverage = MarketLightQuoteCoverage(received=coverage[0], expected=coverage[1]) if coverage else None
        snapshot = MarketLightSnapshot(
            region=self.region,
            trade_date=overview.date,
            status=status,
            label=label_map[status],
            score=score,
            temperature_label=temperature_label,
            reasons=reasons,
            guidance=guidance_map[status],
            dimensions=scores["dimensions"],
            data_quality=str(scores["data_quality"]),
            quote_coverage=quote_coverage,
        )
        return snapshot.model_dump(exclude_none=True)

    def _build_market_light_reasons_zh(self, overview: MarketOverview, score: int) -> List[str]:
        participation = overview.up_count + overview.down_count
        up_ratio = overview.up_count / participation if participation else None
        reasons: List[str] = []
        if up_ratio is not None:
            if up_ratio >= 0.6:
                reasons.append(f"上漲家數佔比 {up_ratio:.0%}，賺錢效應擴散")
            elif up_ratio <= 0.4:
                reasons.append(f"上漲家數佔比 {up_ratio:.0%}，虧錢效應較強")
            else:
                reasons.append(f"上漲家數佔比 {up_ratio:.0%}，市場分化")
        index_changes = self._get_directional_index_changes(overview)
        if index_changes:
            avg_change = sum(index_changes) / len(index_changes)
            reasons.append(f"主要指數平均漲跌幅 {avg_change:+.2f}%")
        if overview.limit_up_count or overview.limit_down_count:
            reasons.append(f"漲跌停差 {overview.limit_up_count - overview.limit_down_count:+d}")
        if not reasons and overview.total_amount:
            reasons.append(f"成交額 {overview.total_amount:.0f} 億，{self._describe_turnover(overview.total_amount)}")
        if not reasons:
            reasons.append("結構化漲跌資料有限，按可用行情綜合判斷")
        return reasons[:4]

    def _build_market_light_reasons_en(self, overview: MarketOverview, score: int) -> List[str]:
        participation = overview.up_count + overview.down_count
        up_ratio = overview.up_count / participation if participation else None
        reasons: List[str] = []
        if up_ratio is not None:
            if up_ratio >= 0.6:
                reasons.append(f"advancers ratio {up_ratio:.0%}, breadth is expanding")
            elif up_ratio <= 0.4:
                reasons.append(f"advancers ratio {up_ratio:.0%}, downside pressure dominates")
            else:
                reasons.append(f"advancers ratio {up_ratio:.0%}, breadth is mixed")
        index_changes = self._get_directional_index_changes(overview)
        if index_changes:
            avg_change = sum(index_changes) / len(index_changes)
            reasons.append(f"average major-index change {avg_change:+.2f}%")
        if overview.limit_up_count or overview.limit_down_count:
            reasons.append(f"limit-up/down spread {overview.limit_up_count - overview.limit_down_count:+d}")
        if not reasons and overview.total_amount:
            reasons.append(f"turnover {overview.total_amount:.0f} ({self._get_turnover_unit_label()})")
        if not reasons:
            reasons.append("limited structured breadth data; using available market inputs")
        return reasons[:4]

    def _build_indices_block(self, overview: MarketOverview) -> str:
        """構建指數行情表格"""
        if not overview.indices:
            return ""
        if self._get_review_language() == "en":
            lines = [
                f"| Index | Last | Change % | Open | High | Low | Amplitude | Turnover ({self._get_turnover_unit_label()}) |",
                "|-------|------|----------|------|------|-----|-----------|-----------------|",
            ]
        else:
            # Table header labels use Taiwan Traditional Chinese;
            # share_image.py matches this table in both scripts
            # (_find_table(..., "指数", "涨跌幅") or ("指數", "漲跌幅"))
            # to build the poster index strip. Discord text is normalized by
            # _to_taiwan_traditional() in notification.py at send time.
            lines = [
                f"| 指數 | 最新 | 漲跌幅 | 開盤 | 最高 | 最低 | 振幅 | 成交額({self._get_turnover_unit_label() if self.region == 'tw' else '億'}) |",
                "|------|------|--------|------|------|------|------|-----------|",
            ]
        for idx in overview.indices:
            arrow = self._get_index_change_arrow(idx.change_pct)
            amount_raw = idx.amount or 0.0
            amount_str = self._format_turnover_value(amount_raw)
            lines.append(
                f"| {idx.name} | {idx.current:.2f} | {arrow} {idx.change_pct:+.2f}% | "
                f"{self._format_optional_number(idx.open)} | {self._format_optional_number(idx.high)} | "
                f"{self._format_optional_number(idx.low)} | {self._format_optional_pct(idx.amplitude)} | {amount_str} |"
            )
        return "\n".join(lines)

    def _build_sector_block(self, overview: MarketOverview) -> str:
        """Build industry and concept ranking blocks."""
        if (
            not overview.top_sectors
            and not overview.bottom_sectors
            and not overview.top_concepts
            and not overview.bottom_concepts
        ):
            return ""
        lines = []
        language = self._get_review_language()
        concepts = overview.top_concepts + overview.bottom_concepts

        def append_ranking(title: str, name_label: str, rows: List[Dict]) -> None:
            if not rows:
                return
            if lines:
                lines.append("")
            lines.extend([
                title,
                f"| {'Rank' if language == 'en' else '排名'} | {name_label} | {'Change' if language == 'en' else '漲跌幅'} |",
                "|------|------|--------|",
            ])
            for rank, item in enumerate(rows[:5], 1):
                lines.append(
                    f"| {rank} | {item.get('name', '-')} | {self._format_signed_pct(item.get('change_pct'))} |"
                )

        if concepts and any(row.get("source") == BOARD_MOVERS_SAMPLE_SOURCE for row in concepts):
            lines.append(
                "Source: Eastmoney board-movers sample, ranked by price change."
                if language == "en" else "口徑：東方財富板塊異動樣本，按漲跌幅排序。"
            )

        if language == "en" and concepts:
            append_ranking("#### Leading Themes", "Theme", overview.top_concepts)
            append_ranking("#### Lagging Themes", "Theme", overview.bottom_concepts)
        elif concepts:
            append_ranking("#### 領漲題材 Top 5", "題材", overview.top_concepts)
            append_ranking("#### 領跌題材 Top 5", "題材", overview.bottom_concepts)
        elif language == "en":
            lines.append("Theme rankings unavailable. Industry rankings are shown for reference.")
            append_ranking("#### Leading Industry Sectors", "Sector", overview.top_sectors)
            append_ranking("#### Lagging Industry Sectors", "Sector", overview.bottom_sectors)
        else:
            lines.append("暫無題材漲跌資料，以下為行業參考。")
            append_ranking("#### 行業板塊領漲 Top 5", "行業板塊", overview.top_sectors)
            append_ranking("#### 行業板塊領跌 Top 5", "行業板塊", overview.bottom_sectors)
        return "\n".join(lines)

    def _build_news_block(self, news: List) -> str:
        """Build a compact source-aware news catalyst list for the rendered report."""
        if not news:
            return ""
        language = self._get_review_language()
        if language == "en":
            lines = [
                "#### News Catalysts",
            ]
        else:
            lines = [
                "#### 近三日市場線索",
            ]

        for idx, item in enumerate(news[:5], 1):
            lines.append(self._format_news_catalyst_line(idx, item, language=language))
        return "\n".join(lines)

    @staticmethod
    def _get_news_field(item: Any, field: str) -> str:
        if hasattr(item, field):
            value = getattr(item, field, "") or ""
        elif isinstance(item, dict):
            value = item.get(field, "") or ""
        else:
            value = ""
        return str(value).strip()

    @classmethod
    def _format_news_catalyst_line(cls, idx: int, item: Any, *, language: str = "zh") -> str:
        fallback_title = "Untitled catalyst" if language == "en" else "未命名線索"
        title = cls._compact_news_text(cls._get_news_field(item, "title"), limit=90) or fallback_title
        source = cls._compact_news_text(cls._get_news_field(item, "source"), limit=40)
        date_text = cls._compact_news_text(cls._get_news_field(item, "published_date"), limit=24)
        url = cls._compact_news_text(cls._get_news_field(item, "url"), limit=0)
        title_text = cls._escape_markdown_link_label(title)
        if url:
            title_text = f"[{title_text}]({url})"
        meta_parts = [part for part in (source, date_text) if part]
        if language == "en":
            meta = f" ({' / '.join(meta_parts)})" if meta_parts else ""
        else:
            meta = f"（{' / '.join(meta_parts)}）" if meta_parts else ""
        return f"- {idx}. {title_text}{meta}"

    @staticmethod
    def _compact_news_text(value: str, *, limit: int) -> str:
        text = " ".join(str(value or "").split())
        if limit <= 0 or len(text) <= limit:
            return text
        return text[: max(0, limit - 3)].rstrip() + "..."

    @staticmethod
    def _format_optional_number(value: float) -> str:
        return "N/A" if value in (None, 0, 0.0) else f"{value:.2f}"

    @staticmethod
    def _format_optional_pct(value: float) -> str:
        return "N/A" if value in (None, 0, 0.0) else f"{value:.2f}%"

    @staticmethod
    def _format_signed_pct(value: Any) -> str:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return "N/A"
        return f"{numeric_value:+.2f}%"

    @classmethod
    def _format_ranking_summary(cls, rows: List[Dict], limit: int = 3) -> str:
        parts = []
        for item in (rows or [])[:limit]:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            parts.append(f"{name}({cls._format_signed_pct(item.get('change_pct'))})")
        return ", ".join(parts)

    @staticmethod
    def _escape_markdown_link_label(value: str) -> str:
        return value.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")

    @staticmethod
    def _describe_turnover(total_amount: float) -> str:
        if total_amount >= 15000:
            return "高活躍度"
        if total_amount >= 9000:
            return "中等活躍"
        if total_amount > 0:
            return "縮量觀望"
        return "暫無資料"

    def _build_market_light_scores(self, overview: MarketOverview) -> Dict[str, Any]:
        """Build the canonical Market Light scores used by reports and alerts."""

        participants = overview.up_count + overview.down_count
        breadth_available = bool(self.profile.has_market_stats and participants > 0)
        breadth_score = 50
        if breadth_available:
            breadth_score = int(overview.up_count / participants * 100)

        index_changes = self._get_directional_index_changes(overview)
        index_available = bool(index_changes)
        index_score = 50
        if index_available:
            avg_change = sum(index_changes) / len(index_changes)
            index_score = int(max(0, min(100, 50 + avg_change * 12)))

        limit_total = overview.limit_up_count + overview.limit_down_count
        limit_available = bool(self.profile.has_market_stats and limit_total > 0)
        limit_score = 50
        if limit_available:
            limit_score = int(overview.limit_up_count / limit_total * 100)

        dimensions = {
            "breadth": {"score": breadth_score, "available": breadth_available},
            "index": {"score": index_score, "available": index_available},
            "limit": {"score": limit_score, "available": limit_available},
        }

        coverage = overview.tencent_stats_coverage
        incomplete_coverage = coverage is not None and coverage[0] < coverage[1]
        if not index_available:
            data_quality = "unavailable"
        elif not incomplete_coverage and all(dimension["available"] for dimension in dimensions.values()):
            data_quality = "ok"
        else:
            data_quality = "partial"

        score = int(round(breadth_score * 0.45 + index_score * 0.35 + limit_score * 0.20))
        if self._get_review_language() == "en":
            if score >= 70:
                label = "risk-on"
            elif score >= 55:
                label = "constructive"
            elif score >= 40:
                label = "mixed"
            else:
                label = "defensive"
        else:
            if score >= 70:
                label = "強勢"
            elif score >= 55:
                label = "偏暖"
            elif score >= 40:
                label = "震盪"
            else:
                label = "偏弱"
        return {
            "score": score,
            "temperature_label": label,
            "dimensions": dimensions,
            "data_quality": data_quality,
        }

    def _build_market_temperature(self, overview: MarketOverview) -> tuple[int, str]:
        scores = self._build_market_light_scores(overview)
        score = int(scores["score"])
        label = str(scores["temperature_label"])
        return score, label

    def _build_output_template_sections(self, review_language: str) -> str:
        """Build LLM output sections according to market data capabilities."""
        if review_language == "en":
            if self.profile.has_market_stats and self.profile.has_sector_rankings:
                return """### 3. Fund Flows
(Interpret only the provided turnover, participation, and flow signals.)

### 4. Sector Highlights
(Distinguish industry-sector moves from concept/theme moves, then analyze drivers and persistence.)

### 5. Outlook
(Provide the near-term outlook based on price action and news.)

### 6. Risk Alerts
(List the main risks to monitor.)

### 7. Strategy Plan
(Provide an offensive/balanced/defensive stance, a position-sizing guideline, one invalidation trigger, and end with "For reference only, not investment advice.")"""

            section_number = 3
            sections: List[str] = []
            if self.profile.has_market_stats:
                sections.append(f"""### {section_number}. Fund Flows
(Interpret only the provided turnover, participation, breadth, and flow signals.)""")
                section_number += 1
            if self.profile.has_sector_rankings:
                sections.append(f"""### {section_number}. Sector Highlights
(Analyze only the provided industry-sector and concept/theme rankings.)""")
                section_number += 1
            sections.extend([
                f"""### {section_number}. News Catalysts
(Connect recent news to index price action and macro/external-market clues. Do not infer unsupported breadth, fund-flow, or sector-ranking data.)""",
                f"""### {section_number + 1}. Outlook
(Provide the near-term outlook based on index price action and the available news.)""",
                f"""### {section_number + 2}. Risk Alerts
(List the main risks to monitor.)""",
                f"""### {section_number + 3}. Strategy Plan
(Provide an offensive/balanced/defensive stance, a position-sizing guideline, one invalidation trigger, and end with "For reference only, not investment advice.")""",
            ])
            return "\n\n".join(sections)

        if self.profile.has_market_stats and self.profile.has_sector_rankings:
            # Section headings stay in simplified Chinese: they are echoed
            # verbatim by the LLM and substring-matched by share_image.py
            # (see _DATA_LIMITS_TITLES note above). Body guidance is TW.
            return """### 三、板块主线
（區分行業板塊與概念題材，分析領漲/領跌背後的邏輯、持續性和是否形成主線）

### 四、资金与情绪
（僅解讀已提供的成交額、漲跌停結構、市場寬度和風險偏好資料）

### 五、消息催化
（結合近三日新聞，提煉真正影響明日交易的催化或擾動）

### 六、明日交易计划
（給出進攻/均衡/防守結論、部位區間、關注方向、迴避方向和一個觸發失效條件）

### 七、风险提示
（列出需要關注的風險點；最後補充“建議僅供參考，不構成投資建議”。）"""

        numerals = ["一", "二", "三", "四", "五", "六", "七", "八"]
        section_number = 3
        sections: List[str] = []

        def add_section(title: str, hint: str) -> None:
            nonlocal section_number
            sections.append(f"### {numerals[section_number - 1]}、{title}\n{hint}")
            section_number += 1

        if self.profile.has_sector_rankings:
            add_section("板块主线", "（僅分析已提供的行業板塊與概念題材榜單，不擴展未提供的資料）")
        if self.profile.has_market_stats:
            add_section("资金与情绪", "（僅解讀已提供的成交額、漲跌停結構、市場寬度和風險偏好資料）")
        add_section(
            "消息催化",
            "（結合近三日新聞和指數表現，提煉真正影響明日交易的催化或擾動；不要推斷未提供的資金流、市場寬度或板塊榜）",
        )
        add_section("明日交易计划", "（給出進攻/均衡/防守結論、部位區間、關注方向、迴避方向和一個觸發失效條件）")
        add_section("风险提示", "（列出需要關注的風險點；最後補充“建議僅供參考，不構成投資建議”。）")
        return "\n\n".join(sections)

    def _build_review_prompt(self, overview: MarketOverview, news: List) -> str:
        """構建複盤報告 Prompt"""
        review_language = self._get_review_language()
        # Korean reuses the English structural template but the model is told to
        # write the entire shell, headings, guidance and conclusion in Korean.
        shell_language_label = "Korean (한국어)" if self._get_output_language() == "ko" else "English"

        # 指數行情資訊（簡潔格式，不用emoji）
        # OR-COR-f4725a90：括號內附內部代碼，供模型在附錄 indices[].code 中原樣回傳。
        indices_text = ""
        for idx in overview.indices:
            direction = "↑" if idx.change_pct > 0 else "↓" if idx.change_pct < 0 else "-"
            indices_text += f"- {idx.name} ({idx.code}): {idx.current:.2f} ({direction}{abs(idx.change_pct):.2f}%)\n"
        
        # 板塊資訊
        top_sectors_text = self._format_ranking_summary(overview.top_sectors)
        bottom_sectors_text = self._format_ranking_summary(overview.bottom_sectors)
        top_concepts_text = self._format_ranking_summary(overview.top_concepts)
        bottom_concepts_text = self._format_ranking_summary(overview.bottom_concepts)
        sampled_themes = any(
            row.get("source") == BOARD_MOVERS_SAMPLE_SOURCE
            for row in overview.top_concepts + overview.bottom_concepts
        )
        
        # 新聞資訊 - 支持 SearchResult 對象或字典
        news_text = ""
        for i, n in enumerate(news[:6], 1):
            # 兼容 SearchResult 對象和字典
            title = self._compact_news_text(self._get_news_field(n, "title"), limit=90)
            snippet = self._compact_news_text(self._get_news_field(n, "snippet"), limit=220)
            source = self._compact_news_text(self._get_news_field(n, "source"), limit=60)
            published_date = self._compact_news_text(self._get_news_field(n, "published_date"), limit=30)
            url = self._compact_news_text(self._get_news_field(n, "url"), limit=180)
            meta_parts = [part for part in (source, published_date) if part]
            meta = f" ({' / '.join(meta_parts)})" if meta_parts else ""
            url_line = f"\n   URL: {url}" if url else ""
            news_text += f"{i}. {title}{meta}\n   {snippet or '-'}{url_line}\n"
        
        has_stats = self.profile.has_market_stats and overview.has_market_stats
        stats_block = ""
        sector_block = ""
        data_limits_block = ""
        source_note = self._tencent_stats_coverage_note(overview, review_language)
        if review_language == "en":
            if has_stats:
                stats_block = f"""## Market Breadth
- Advancers: {overview.up_count} | Decliners: {overview.down_count} | Flat: {overview.flat_count}
- Limit-up: {overview.limit_up_count} | Limit-down: {overview.limit_down_count}
- Turnover: {overview.total_amount:.0f} ({self._get_turnover_unit_label()})"""

            if self.profile.has_sector_rankings:
                sector_block = f"""## Sector / Theme Performance
Concept leading: {top_concepts_text if top_concepts_text else "N/A"}
Concept lagging: {bottom_concepts_text if bottom_concepts_text else "N/A"}
Industry leading: {top_sectors_text if top_sectors_text else "N/A"}
Industry lagging: {bottom_sectors_text if bottom_sectors_text else "N/A"}
Focus on specific themes when available. Use broad industries as context."""
                if sampled_themes:
                    sector_block += "\nConcept rows are a board-movers sample, ranked by price change."

            data_limit_lines = self._tw_index_coverage_lines(overview)
            if not self.profile.has_market_stats:
                data_limit_lines.append(
                    "- Market breadth, aggregate turnover, participation, and fund-flow signals are not available for this market."
                )
            elif not has_stats:
                data_limit_lines.append(f"- {_MARKET_STATS_UNAVAILABLE['en']}")
            if not self.profile.has_sector_rankings:
                data_limit_lines.append("- Sector/theme ranking data is not available for this market.")
            if source_note:
                data_limit_lines.append(f"- {source_note}")
            if data_limit_lines:
                data_limits_block = "## Data Limits\n" + "\n".join(data_limit_lines)
        else:
            if has_stats:
                stats_block = f"""## 市場概況
- 上漲: {overview.up_count} 家 | 下跌: {overview.down_count} 家 | 平盤: {overview.flat_count} 家
- 漲停: {overview.limit_up_count} 家 | 跌停: {overview.limit_down_count} 家
- 兩市成交額: {overview.total_amount:.0f} 億元"""

            if self.profile.has_sector_rankings:
                sector_block = f"""## 板塊表現
概念領漲: {top_concepts_text if top_concepts_text else "暫無資料"}
概念領跌: {bottom_concepts_text if bottom_concepts_text else "暫無資料"}
行業領漲: {top_sectors_text if top_sectors_text else "暫無資料"}
行業領跌: {bottom_sectors_text if bottom_sectors_text else "暫無資料"}
優先分析有行情支持的具體題材，寬泛行業僅作背景參考。"""
                if sampled_themes:
                    sector_block += "\n題材漲跌來自板塊異動樣本，按漲跌幅排序。"

            data_limit_lines = self._tw_index_coverage_lines(overview)
            if not self.profile.has_market_stats:
                data_limit_lines.append("- 該市場暫無漲跌家數、漲跌停、成交額彙總、參與度或資金流信號。")
            elif not has_stats:
                data_limit_lines.append(f"- {_MARKET_STATS_UNAVAILABLE['zh']}")
            if not self.profile.has_sector_rankings:
                data_limit_lines.append("- 該市場暫無行業板塊/概念題材漲跌榜。")
            if source_note:
                data_limit_lines.append(f"- {source_note}")
            if data_limit_lines:
                data_limits_block = "## 数据边界\n" + "\n".join(data_limit_lines)

        data_no_indices_hint = (
            "注意：由於行情資料獲取失敗，請主要根據【市場新聞】進行定性分析和總結，不要編造具體的指數點位。"
            if not indices_text
            else ""
        )
        if review_language == "en":
            data_no_indices_hint = (
                "Note: Market data fetch failed. Rely mainly on [Market News] for qualitative analysis. Do not invent index levels."
                if not indices_text
                else ""
            )
            indices_placeholder = indices_text if indices_text else "No index data (API error)"
            news_placeholder = news_text if news_text else "No relevant news"
            data_boundary_requirement = (
                "- Respect Data Limits: do not invent or over-interpret unsupported breadth, fund-flow, turnover, participation, or sector-ranking data.\n"
                if data_limits_block
                else ""
            )
            market_summary_hint = (
                "2-3 sentences summarizing overall market tone, index moves, and liquidity."
                if has_stats
                else "2-3 sentences summarizing overall market tone, index moves, and available news context."
            )
        else:
            indices_placeholder = indices_text if indices_text else "暫無指數資料（接口異常）"
            news_placeholder = news_text if news_text else "暫無相關新聞"
            data_boundary_requirement = (
                "- 嚴格遵守数据边界：未提供漲跌家數、資金流、成交額彙總或板塊榜時，不要編造或過度解讀。\n"
                if data_limits_block
                else ""
            )
            market_summary_hint = (
                "2-3句話概括指數、漲跌家數、成交額和情緒溫度，明確“強勢/偏暖/震盪/偏弱”判斷"
                if has_stats
                else "2-3句話概括指數表現、新聞線索和整體風險狀態，不要補寫未提供的市場寬度或資金流資料"
            )

        output_template_sections = self._build_output_template_sections(review_language)
        zh_market_scope_name = self._get_market_scope_name("zh")
        zh_report_title = f"{overview.date} 大盤複盤"
        if self.region in ("jp", "kr", "tw", "au"):
            zh_report_title = f"{overview.date} {zh_market_scope_name}大盤複盤"
        workflow_hint = (
            "報告要像交易員盤後工作台：先給結論，再按資料表、主線、催化、計劃展開"
            if self.profile.has_market_stats or self.profile.has_sector_rankings
            else "報告要像交易員盤後工作台：先給結論，再按指數、新聞催化和計劃展開"
        )

        # A 股場景使用中文提示語
        appendix_spec = (
            _MARKET_REVIEW_APPENDIX_SPEC_EN if review_language == "en" else _MARKET_REVIEW_APPENDIX_SPEC_ZH
        )
        if review_language == "en":
            report_title = self._get_review_title(overview.date).removeprefix("## ").strip()
            return f"""You are a professional {self._get_market_scope_name('en')} analyst. Please produce a concise market recap report based on the data below.

[Requirements]
- The report body must be pure Markdown only
- No JSON and no code blocks in the body; the single exception is the structured data appendix (fenced ```json block) required at the very end
- Use emoji sparingly in headings (at most one per heading)
- The entire fixed shell, headings, guidance, and conclusion must be in {shell_language_label}
{data_boundary_requirement}

---

# Today's Market Data

## Date
{overview.date}

## Major Indices
{indices_placeholder}

{stats_block}

{sector_block}

{data_limits_block}

## Market News
{news_placeholder}

{data_no_indices_hint}

{self._get_strategy_prompt_block()}

---

# Output Template (follow this structure)

## {report_title}

### 1. Market Summary
({market_summary_hint})

### 2. Index Commentary
({self._get_index_hint()})

{output_template_sections}

{appendix_spec}

---

Output the report content directly, no extra commentary.
"""

        # A 股場景使用中文提示語
        prompt = f"""你是一位專業的{self._get_market_scope_name('zh')}分析師，請根據以下資料生成一份結構化的{self._get_market_scope_name('zh')}大盤複盤報告。

【重要】輸出要求：
- 正文必須輸出純 Markdown 文本格式
- 正文禁止輸出 JSON、禁止輸出代碼塊；唯一例外是報告末尾按要求輸出的【結構化資料附錄】JSON 代碼塊
- emoji 僅在標題處少量使用（每個標題最多1個）
- {workflow_hint}
- 不要重複列出已由系統注入的表格資料；正文負責解釋表格背後的含義
{data_boundary_requirement}

---

# 今日市場資料

## 日期
{overview.date}

## 主要指數
{indices_placeholder}

{stats_block}

{sector_block}

{data_limits_block}

## 市場新聞
{news_placeholder}

{data_no_indices_hint}

{self._get_strategy_prompt_block()}

---

# 輸出格式模板（請嚴格按此格式輸出）

## {zh_report_title}

> 一句話給出今日市場狀態、核心矛盾和明日優先觀察方向。

### 一、盘面总览
（{market_summary_hint}）

### 二、指数结构
（{self._get_index_hint()}，說明誰在護盤、誰在拖累，以及關鍵支撐/壓力）

{output_template_sections}

{appendix_spec}

---

請直接輸出複盤報告內容，不要輸出其他說明文字。
"""

        if self.region == "tw":
            # 台股複盤：全文台灣繁體中文與台灣股市口語（最高優先級）。
            # 結構化資料附錄的 JSON 鍵名、enum 值不受此限。
            prompt += """

## 輸出語言與用語規範（最高優先級）

- 全文使用台灣繁體中文與台灣股市口語，嚴禁簡體中文或中國大陸慣用語。
- 術語：資料、軟體、影片、資訊、帳戶、品質、透過、程式、網路、買進、賣出、持有、觀望、量能、籌碼、成交量、週轉率、停損、停利、本益比、類股、族群、法人（外資、投信、自營商）。
- 避免中國大陸慣用語：兩市、主力資金、止損、止盈、換手率、板塊（請用「類股」）。
- 台股漲跌幅限制為 10%，稱「漲停/跌停」或「亮燈漲停」；指數請用台灣慣用名稱（如：加權指數、櫃買指數）。
- 報告日期與時間以台灣時間（Asia/Taipei，UTC+8）為準。
- 專有名詞與英文公司名不硬翻。
"""

        return prompt
    
    def _generate_template_review(self, overview: MarketOverview, news: List) -> str:
        """使用模板生成複盤報告（無大模型時的備選方案）"""
        template_language = self._get_template_review_language()
        mood_code = self.profile.mood_index_code
        # 根據 mood_index_code 查找對應指數
        # cn: mood_code="000001"，idx.code 可能為 "sh000001"（以 mood_code 結尾）
        # us: mood_code="SPX"，idx.code 直接為 "SPX"
        mood_index = next(
            (
                idx
                for idx in overview.indices
                if idx.code == mood_code or idx.code.endswith(mood_code)
            ),
            None,
        )
        if mood_index:
            if mood_index.change_pct > 1:
                market_mood = self._get_market_mood_text("strong_up", template_language)
            elif mood_index.change_pct > 0:
                market_mood = self._get_market_mood_text("mild_up", template_language)
            elif mood_index.change_pct > -1:
                market_mood = self._get_market_mood_text("mild_down", template_language)
            else:
                market_mood = self._get_market_mood_text("strong_down", template_language)
        elif self.region in {"tw", "au"}:
            market_mood = "insufficient index data" if template_language == "en" else "指數資料不足"
        else:
            market_mood = self._get_market_mood_text("range", template_language)
        
        # 指數行情（簡潔格式）
        indices_text = ""
        for idx in overview.indices[:4]:
            marker = self._get_index_change_arrow(idx.change_pct)
            indices_text += f"- **{idx.name}**: {idx.current:.2f} ({marker} {idx.change_pct:+.2f}%)\n"
        
        sector_block = self._build_sector_block(overview) if self.profile.has_sector_rankings else ""

        if template_language == "en":
            stats_section = ""
            if self._supports_market_light() or self.profile.has_market_stats:
                stats_block = self._build_stats_block(overview)
                if stats_block:
                    stats_section = f"""
### 3. Breadth & Liquidity
{stats_block}
"""
            sector_section = ""
            if sector_block:
                sector_section = f"""
### 4. Sector / Theme Highlights
{sector_block}
"""
            market_names = {
                "us": "US Market Recap",
                "hk": "HK Market Recap",
                "jp": "Japan Market Recap",
                "kr": "Korea Market Recap",
                "tw": "Taiwan Market Recap",
                "au": "Australian ASX Market Recap",
            }
            market_name = market_names.get(self.region, "A-share Market Recap")
            report = f"""## {overview.date} {market_name}

### 1. Market Summary
Today's {self._get_market_scope_name(template_language)} showed **{market_mood}**.

### 2. Major Indices
{indices_text or "- No index data available"}
{stats_section}
{sector_section}
### 5. Risk Alerts
Market conditions can change quickly. The data above is for reference only and does not constitute investment advice.

{self._get_strategy_markdown_block(template_language)}

---
*Review Time: {_taipei_now().strftime('%H:%M')}*
"""
            return report

        market_labels = {"cn": "A股", "us": "美股", "hk": "港股", "jp": "日股", "kr": "韓股", "tw": "台股", "au": "澳股"}
        market_label = market_labels.get(self.region, "A股")
        dashboard_block = (
            self._build_stats_block(overview)
            if self._supports_market_light() or self.profile.has_market_stats
            else ""
        )
        indices_block = self._build_indices_block(overview)
        has_stats = self.profile.has_market_stats and overview.has_market_stats
        summary_focus = (
            "指數承接、成交額變化和板塊持續性"
            if has_stats and self.profile.has_sector_rankings
            else "指數承接、消息催化和整體風險狀態"
        )
        market_summary_block = (
            dashboard_block
            if dashboard_block
            else (
                "暫無市場寬度資料。"
                if self.profile.has_market_stats
                else "- 當前以主要指數與可用新聞線索評估整體風險狀態。"
            )
        )
        sector_section = (
            f"""
### 三、板塊主線
{sector_block or "- 暫無板塊漲跌榜資料。"}
"""
            if self.profile.has_sector_rankings
            else ""
        )
        funds_section = (
            """
### 四、资金与情绪
- 結合成交額和漲跌家數看，當前更適合等待確認，避免僅憑單一熱點追高。
"""
            if has_stats
            else ""
        )
        return f"""{self._get_review_title(overview.date)}

> 今日{market_label}市場整體呈現**{market_mood}**態勢，優先觀察{summary_focus}。

### 一、盤面總覽
{market_summary_block}

### 二、指數結構
{indices_block or indices_text or "暫無指數資料。"}
{sector_section}
{funds_section}

### 五、消息催化
- 暫無可用新聞時，應降低對題材持續性的確定性判斷。

{self._get_strategy_markdown_block(template_language)}

### 七、风险提示
- 市場有風險，投資需謹慎。以上資料僅供參考，不構成投資建議。

---
*複盤時間: {_taipei_now().strftime('%H:%M')}*
"""
    
    def _run_daily_review_parts(
        self,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> MarketLightReviewResult:
        """Run market review once and keep report/snapshot on the same overview."""
        logger.info("========== Starting Market Review Analysis ==========")

        # 1. 獲取市場概覽
        if progress_callback is not None:
            overview = self.get_market_overview(progress_callback=progress_callback)
        else:
            overview = self.get_market_overview()

        # 2. 搜索市場新聞
        self._emit_progress(progress_callback, 58, self._stage_progress_message("news"))
        news = self.search_market_news()
        news = self._merge_persisted_market_intelligence(news)

        # 3. 生成複盤報告
        if progress_callback is not None:
            report = self.generate_market_review(
                overview,
                news,
                progress_callback=progress_callback,
            )
        else:
            report = self.generate_market_review(overview, news)
        self._emit_progress(progress_callback, 85, self._stage_progress_message("finalize"))
        # Issue #1584: 提取並剝離 LLM 結構化附錄；失敗時保持原報告不變（fail-open）。
        report, llm_structured = self._extract_structured_market_review_appendix(report)
        # OR-COR-6c30b83b：模型只返回有效附錄時正文為空，外層編排（正文為空即不保存/
        # 不推送/直接報錯）會連已解析的附錄字段一起丟棄。回填模板報告兜底，
        # llm_structured 繼續往下傳，保證已解析的結構化字段進入最終結果。
        if not (report or "").strip():
            logger.warning(
                "[Market] %s action=generate_review status=fallback_template reason=appendix_only_response",
                self._log_context(),
            )
            report = self._with_tw_index_coverage(self._generate_template_review(overview, news), overview)
        if self.profile.has_market_stats and not overview.has_market_stats:
            language = self._get_output_language()
            note = _MARKET_STATS_UNAVAILABLE[language]
            if note not in report:
                title = _DATA_LIMITS_TITLES[language]
                report = f"{report.rstrip()}\n\n### {title}\n- {note}\n"
        snapshot = self.build_market_light_snapshot(overview) if self._supports_market_light() else None
        language = self._get_output_language()
        source_note = self._tencent_stats_coverage_note(overview, language)
        if source_note and source_note not in report:
            heading = {"zh": "数据边界", "en": "Data Limits", "ko": "데이터 한계"}[language]
            report = f"{report.rstrip()}\n\n### {heading}\n- {source_note}\n"
        structured_payload = self.build_market_review_payload(
            overview,
            news,
            report,
            snapshot,
            llm_structured=llm_structured,
        )

        logger.info("========== Market Review Analysis Complete ==========")

        return MarketLightReviewResult(
            overview=overview,
            report=report,
            market_light_snapshot=snapshot,
            structured_payload=structured_payload,
        )

    def _merge_persisted_market_intelligence(self, news: List) -> List:
        """Merge local persisted market intelligence and search news with bounded prompt/payload slot preservation."""
        search_news = list(news or [])
        merged_local = []
        seen_urls = {
            self._get_news_field(item, "url")
            for item in search_news
            if self._get_news_field(item, "url")
        }
        try:
            service = IntelligenceService(config=self.config)
            service.refresh_auto_sources()
            payload = service.list_items(
                scope_type="market",
                market=self.region,
                published_days=max(1, int(self.config.get_effective_news_window_days() or 1)),
                page=1,
                page_size=6,
            )
            for item in payload.get("items", []):
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "")
                if url and url in seen_urls:
                    continue
                seen_urls.add(url)
                merged_local.append({
                    "title": item.get("title") or "未命名資訊",
                    "snippet": item.get("summary") or "",
                    "source": item.get("source") or item.get("source_name") or "local-intel",
                    "published_date": item.get("published_at") or "",
                    "url": "" if url.startswith("no-url:intel:") else url,
                })
        except Exception as exc:
            logger.debug("[Market] %s action=load_local_intelligence status=failed error=%s", self._log_context(), exc)
        merged_news = []
        merged_local_index = 0
        merged_search_index = 0
        while merged_local_index < len(merged_local) or merged_search_index < len(search_news):
            if merged_local_index < len(merged_local):
                merged_news.append(merged_local[merged_local_index])
                merged_local_index += 1
            if merged_search_index < len(search_news):
                merged_news.append(search_news[merged_search_index])
                merged_search_index += 1
        return merged_news

    def run_daily_review(
        self,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> str:
        """
        執行每日大盤複盤流程

        Returns:
            複盤報告文本
        """
        if progress_callback is not None:
            return self.run_daily_review_with_snapshot(progress_callback=progress_callback).report
        return self.run_daily_review_with_snapshot().report

    def run_daily_review_with_snapshot(
        self,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> MarketLightReviewResult:
        """Run daily review and return the report plus its structured Market Light snapshot."""
        if progress_callback is not None:
            return self._run_daily_review_parts(progress_callback=progress_callback)
        return self._run_daily_review_parts()


# 測試入口
if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s',
    )
    
    analyzer = MarketAnalyzer()
    
    # 測試獲取市場概覽
    overview = analyzer.get_market_overview()
    print(f"\n=== 市場概覽 ===")
    print(f"日期: {overview.date}")
    print(f"指數數量: {len(overview.indices)}")
    for idx in overview.indices:
        print(f"  {idx.name}: {idx.current:.2f} ({idx.change_pct:+.2f}%)")
    print(f"上漲: {overview.up_count} | 下跌: {overview.down_count}")
    print(f"成交額: {overview.total_amount:.0f}億")
    
    # 測試生成模板報告
    report = analyzer._generate_template_review(overview, [])
    print(f"\n=== 複盤報告 ===")
    print(report)
