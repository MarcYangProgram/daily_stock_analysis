# -*- coding: utf-8 -*-
"""
===================================
A股自選股智能分析系統 - 通知層
===================================

職責：
1. 彙總分析結果生成日報
2. 支持 Markdown 格式輸出
3. 多渠道推送（自動識別）：
   - 企業微信 Webhook
   - 飛書 Webhook
   - Telegram Bot
   - 郵件 SMTP
   - Pushover（手機/桌面推送）
"""
from __future__ import annotations

import inspect
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Any, Mapping, Optional, Sequence, Tuple, TYPE_CHECKING
from zoneinfo import ZoneInfo
from enum import Enum

from src.config import Config, get_config
from src.enums import ReportType
from src.market_phase_summary import format_public_market_status_line, format_public_phase_pack_excerpt
from src.notification_routing import (
    get_notification_route_config,
    split_notification_route_channels,
)
from src.notification_contracts import is_feishu_static_configured
from src.notification_noise import (
    NotificationNoiseDecision,
    evaluate_notification_noise,
    record_notification_noise,
    release_notification_noise,
)
from src.report_language import (
    get_localized_stock_name,
    get_report_labels,
    get_signal_level,
    get_chip_unavailable_reason,
    is_chip_structure_unavailable,
    localize_chip_health,
    localize_conflict_severity,
    localize_consensus_level,
    localize_strategy_signal,
    localize_strategy_skill,
    localize_strategy_conflict_description,
    localize_strategy_synthesis_summary,
    localize_trend_prediction,
    normalize_report_language,
    normalize_strategy_synthesis_payload,
    strategy_invalid_opinion_count,
)
from src.schemas.decision_action import (
    display_action_fields_for_result,
    display_decision_type_for_result,
    display_operation_advice_for_result,
)
from bot.models import BotMessage
from src.utils.sanitize import sanitize_diagnostic_text
from src.formatters import strip_hidden_markdown_metadata
from src.utils.data_processing import (
    signal_attribution_has_content,
    signal_attribution_weight_items,
    normalize_model_used,
)
from src.services.report_renderer import (
    build_checklist_markdown_lines,
    clean_position_value,
    clean_sniper_value,
    flagged_checklist_items,
    format_attribution_weights_line,
)
from src.notification_sender import (
    AstrbotSender,
    CustomWebhookSender,
    DingtalkSender,
    DiscordSender,
    EmailSender,
    FeishuSender,
    GotifySender,
    NtfySender,
    PushoverSender,
    PushplusSender,
    Serverchan3Sender,
    SlackSender,
    TelegramSender,
    WechatSender,
    WecomAibotSender,
    WECHAT_IMAGE_MAX_BYTES,
    resolve_gotify_message_endpoint,
    resolve_ntfy_endpoint,
)

logger = logging.getLogger(__name__)

# Reports are generated on GitHub Actions runners (UTC) but consumed in
# Taiwan: every displayed/generated timestamp in this module uses Taipei
# time (UTC+8) so the report date never lags a calendar day behind.
TAIPEI_TZ = ZoneInfo("Asia/Taipei")


def _taipei_now() -> datetime:
    """Return the current time as a Taipei-timezone-aware datetime."""
    return datetime.now(TAIPEI_TZ)


# Taiwan Traditional Chinese conversion for Discord output.
#
# The analyzer prompt already asks the LLM for Taiwan wording and the report
# templates in this module are written in Taiwan Traditional Chinese, but two
# sources can still arrive in simplified Chinese: shared labels from
# report_language.py (whose `zh` strings are simplified) and free text the
# LLM echoes in simplified form. Normalizing the final Discord payload here
# keeps the fix in one place without touching the shared label module or
# other channels. Only Discord is converted; other channels are untouched.
_TW_PHRASES_SIMPLIFIED = {
    '买入': '買進', '买入信号': '買進訊號', '仓位': '部位', '信息': '資訊', '修复': '修復', '停牌': '暫停交易',
    '减仓': '減碼', '加仓': '加碼', '卖出': '賣出', '卖出信号': '賣出訊號', '反复': '反覆', '台币': '台幣',
    '哪里': '哪裡', '复制': '複製', '复杂': '複雜', '复核': '複核', '复用': '複用', '复盘': '複盤',
    '恢复': '恢復', '持仓': '持股', '持仓者': '持股者', '换手率': '週轉率', '数据': '資料', '新台币': '新臺幣',
    '旅游': '旅遊', '次优买入点': '次佳買進點', '止损': '停損', '止损位': '停損價', '止盈': '停利', '止盈位': '停利價', '游览': '瀏覽', '游戏': '遊戲', '理想买入点': '理想買進點',
    '目标位': '目標價', '程序': '程式', '空仓': '空手', '空仓者': '空手者', '网络': '網路', '视频': '影片',
    '账户': '帳戶', '质量': '品質', '软件': '軟體', '这里': '這裡', '退市': '下市', '通过': '透過',
    '那里': '那裡', '里面': '裡面', '重复': '重複',
}

_TW_PHRASES_TRADITIONAL = {
    '信息': '資訊', '倉位': '部位', '停牌': '暫停交易', '加倉': '加碼', '持倉': '持股', '持倉者': '持股者',
    '換手率': '週轉率', '數據': '資料', '次優買入點': '次佳買進點', '止損': '停損', '止損位': '停損價', '止盈': '停利',
    '止盈位': '停利價', '減倉': '減碼', '理想買入點': '理想買進點', '目標位': '目標價', '程序': '程式', '空倉': '空手',
    '空倉者': '空手者', '網絡': '網路', '視頻': '影片', '買入': '買進', '買入信號': '買進訊號', '賣出信號': '賣出訊號',
    '質量': '品質', '賬戶': '帳戶', '軟件': '軟體', '退市': '下市', '通過': '透過',
}

# Single-character simplified -> traditional map, derived from the
# repository's own Chinese vocabulary (OpenCC s2tw, single-character
# conversion). Ambiguous characters (复/只/干/台/里/制/注/系/著/面/种/游)
# are NOT mapped here; they are handled by the phrase tables above or
# left unchanged when the glyph is identical in both scripts.
_TW_CHARS = {
    '万': '萬', '与': '與', '专': '專', '业': '業', '东': '東', '丢': '丟',
    '两': '兩', '严': '嚴', '个': '個', '临': '臨', '为': '為', '么': '麼',
    '义': '義', '乐': '樂', '习': '習', '书': '書', '买': '買', '争': '爭',
    '于': '於', '亏': '虧', '云': '雲', '亚': '亞', '产': '產', '亿': '億',
    '仅': '僅', '从': '從', '仓': '倉', '仪': '儀', '们': '們', '价': '價',
    '优': '優', '会': '會', '传': '傳', '伪': '偽', '体': '體', '余': '餘',
    '债': '債', '兑': '兌', '兰': '蘭', '关': '關', '内': '內', '写': '寫',
    '冲': '衝', '决': '決', '况': '況', '净': '淨', '准': '準', '减': '減',
    '凑': '湊', '几': '幾', '凭': '憑', '击': '擊', '划': '劃', '则': '則',
    '创': '創', '别': '別', '剥': '剝', '剧': '劇', '务': '務', '动': '動',
    '势': '勢', '区': '區', '协': '協', '单': '單', '卖': '賣', '占': '佔',
    '卢': '盧', '却': '卻', '历': '歷', '压': '壓', '参': '參', '发': '發',
    '变': '變', '叙': '敘', '叶': '葉', '号': '號', '后': '後', '启': '啟',
    '员': '員', '响': '響', '围': '圍', '国': '國', '图': '圖', '场': '場',
    '块': '塊', '声': '聲', '处': '處', '备': '備', '够': '夠', '头': '頭',
    '宁': '寧', '实': '實', '审': '審', '宽': '寬', '对': '對', '导': '導',
    '将': '將', '尔': '爾', '尝': '嘗', '尽': '盡', '层': '層', '属': '屬',
    '币': '幣', '师': '師', '带': '帶', '帧': '幀', '并': '並', '库': '庫',
    '应': '應', '废': '廢', '开': '開', '异': '異', '弃': '棄', '弹': '彈',
    '强': '強', '归': '歸', '当': '當', '录': '錄', '征': '徵', '径': '徑',
    '态': '態', '总': '總', '恒': '恆', '恶': '惡', '惯': '慣', '战': '戰',
    '户': '戶', '执': '執', '扩': '擴', '扰': '擾', '抛': '拋', '护': '護',
    '报': '報', '拟': '擬', '择': '擇', '挂': '掛', '损': '損', '换': '換',
    '据': '據', '携': '攜', '撑': '撐', '敛': '斂', '数': '數', '断': '斷',
    '无': '無', '旧': '舊', '时': '時', '显': '顯', '暂': '暫', '术': '術',
    '机': '機', '杀': '殺', '权': '權', '条': '條', '来': '來', '极': '極',
    '构': '構', '标': '標', '栏': '欄', '样': '樣', '档': '檔', '桥': '橋',
    '检': '檢', '横': '橫', '毕': '畢', '汇': '匯', '汤': '湯', '沟': '溝',
    '没': '沒', '沪': '滬', '泪': '淚', '洁': '潔', '洒': '灑', '浅': '淺',
    '测': '測', '浓': '濃', '润': '潤', '涨': '漲', '温': '溫',
    '满': '滿', '滤': '濾', '灯': '燈', '点': '點', '炼': '煉', '烟': '煙',
    '烦': '煩', '烧': '燒', '热': '熱', '牵': '牽', '状': '狀', '狭': '狹',
    '猎': '獵', '猪': '豬', '猫': '貓', '献': '獻', '玛': '瑪', '环': '環',
    '现': '現', '琼': '瓊', '画': '畫', '疗': '療', '疯': '瘋', '皱': '皺',
    '盐': '鹽', '监': '監', '盖': '蓋', '盗': '盜', '盘': '盤', '矿': '礦',
    '码': '碼', '砖': '磚', '础': '礎', '确': '確', '礼': '禮', '禅': '禪',
    '离': '離', '种': '種', '积': '積', '称': '稱', '税': '稅', '稳': '穩',
    '窝': '窩', '窥': '窺', '竞': '競', '笋': '筍', '筑': '築', '筛': '篩',
    '筹': '籌', '签': '籤', '简': '簡', '篮': '籃', '类': '類', '粮': '糧',
    '紧': '緊', '红': '紅', '约': '約', '级': '級', '纪': '紀', '纯': '純',
    '纳': '納', '线': '線', '组': '組', '细': '細', '终': '終', '经': '經',
    '绑': '綁', '结': '結', '绕': '繞', '给': '給', '绝': '絕', '统': '統',
    '继': '繼', '绩': '績', '绪': '緒', '续': '續', '绳': '繩', '维': '維',
    '综': '綜', '缀': '綴', '缓': '緩', '编': '編', '缠': '纏', '缩': '縮',
    '缴': '繳', '网': '網', '罚': '罰', '职': '職', '联': '聯', '脸': '臉',
    '腾': '騰', '舆': '輿', '舍': '捨', '舰': '艦', '节': '節', '范': '範',
    '荐': '薦', '荡': '蕩', '药': '藥', '获': '獲', '营': '營', '葱': '蔥',
    '蓝': '藍', '蕴': '蘊', '蚀': '蝕', '蚂': '螞', '蝉': '蟬', '补': '補',
    '装': '裝', '见': '見', '观': '觀', '规': '規', '视': '視', '览': '覽',
    '触': '觸', '誉': '譽', '计': '計', '认': '認', '让': '讓', '议': '議',
    '讯': '訊', '记': '記', '许': '許', '论': '論', '讼': '訟', '设': '設',
    '访': '訪', '证': '證', '评': '評', '识': '識', '诉': '訴', '诊': '診',
    '词': '詞', '译': '譯', '试': '試', '话': '話', '询': '詢', '该': '該',
    '详': '詳', '语': '語', '误': '誤', '说': '說', '请': '請', '诺': '諾',
    '读': '讀', '课': '課', '谁': '誰', '调': '調', '谈': '談', '谣': '謠',
    '谨': '謹', '负': '負', '贡': '貢', '财': '財', '责': '責', '败': '敗',
    '货': '貨', '质': '質', '贪': '貪', '贫': '貧', '贱': '賤', '贴': '貼',
    '贵': '貴', '贺': '賀', '贼': '賊', '贾': '賈', '资': '資', '赋': '賦',
    '赎': '贖', '赏': '賞', '赚': '賺', '赛': '賽', '赞': '讚', '赠': '贈',
    '趋': '趨', '跃': '躍', '踪': '蹤', '车': '車', '轨': '軌', '转': '轉',
    '轮': '輪', '轻': '輕', '载': '載', '较': '較', '辑': '輯', '输': '輸',
    '边': '邊', '达': '達', '过': '過', '运': '運', '还': '還', '这': '這',
    '进': '進', '违': '違', '连': '連', '迟': '遲', '适': '適', '选': '選',
    '逻': '邏', '遗': '遺', '邮': '郵', '邻': '鄰', '酱': '醬', '采': '採',
    '释': '釋', '针': '針', '钉': '釘', '钓': '釣', '钟': '鐘', '钱': '錢',
    '铜': '銅', '铝': '鋁', '铭': '銘', '铲': '鏟', '银': '銀', '链': '鏈',
    '错': '錯', '键': '鍵', '长': '長', '闪': '閃', '闭': '閉', '问': '問',
    '间': '間', '闷': '悶', '闻': '聞', '队': '隊', '阳': '陽', '阴': '陰',
    '阵': '陣', '阶': '階', '际': '際', '陈': '陳', '险': '險', '随': '隨',
    '隐': '隱', '雾': '霧', '静': '靜', '韩': '韓', '顶': '頂', '项': '項',
    '顺': '順', '须': '須', '顽': '頑', '顿': '頓', '颂': '頌', '预': '預',
    '领': '領', '颗': '顆', '题': '題', '颜': '顏', '额': '額', '风': '風',
    '飞': '飛', '饭': '飯', '饮': '飲', '马': '馬', '驰': '馳', '驱': '驅',
    '验': '驗', '鱼': '魚', '鸟': '鳥', '鸣': '鳴', '黄': '黃', '齐': '齊',
    '龙': '龍', '龟': '龜',    '电': '電', '脑': '腦', '软': '軟', '频': '頻',

}

_TW_PHRASES_SIMPLIFIED_SORTED = sorted(
    _TW_PHRASES_SIMPLIFIED.items(), key=lambda kv: -len(kv[0])
)
_TW_PHRASES_TRADITIONAL_SORTED = sorted(
    _TW_PHRASES_TRADITIONAL.items(), key=lambda kv: -len(kv[0])
)

_TAI_NON_NTD_RE = re.compile(r"(?<!新)臺|臺(?!幣)")
_FUPAN_FU_RE = re.compile(r"(?<!反)覆盤")


def _to_taiwan_traditional(text: str) -> str:
    """Convert simplified / mainland wording in *text* to Taiwan usage.

    ASCII content (JSON keys, enum values, stock codes, URLs, markdown
    markers, emoji) is untouched; only CJK text is rewritten.
    """
    if not text or not any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return text
    for src, dst in _TW_PHRASES_SIMPLIFIED_SORTED:
        if src in text:
            text = text.replace(src, dst)
    text = "".join(_TW_CHARS.get(ch, ch) for ch in text)
    for src, dst in _TW_PHRASES_TRADITIONAL_SORTED:
        if src in text:
            text = text.replace(src, dst)
    # Taiwan keeps 台 except in the currency name 新臺幣.
    text = _TAI_NON_NTD_RE.sub("台", text)
    text = _FUPAN_FU_RE.sub("複盤", text)
    return text

def _safe_float(value: Any) -> Optional[float]:
    """Best-effort float conversion; handles `"3.2%"` and `"1,234"` shapes."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    text = str(value).strip().replace(",", "")
    if text.endswith("%"):
        text = text[:-1].strip()
    if not text:
        return None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _format_strategy_skill_items(items: Any, report_language: str = "zh") -> str:
    none_text = get_report_labels(report_language).get("none_label", "None")
    if not isinstance(items, list):
        return none_text
    formatted: List[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        skill_id = str(item.get("skill_id") or "").strip()
        signal = str(item.get("signal") or "").strip()
        confidence = item.get("confidence")
        if not skill_id:
            continue
        suffix = f"/{localize_strategy_signal(signal, report_language)}" if signal else ""
        if isinstance(confidence, (int, float)):
            suffix += f"/{confidence:.0%}"
        formatted.append(f"{localize_strategy_skill(skill_id, report_language)}{suffix}")
    return "、".join(formatted) if formatted else none_text


def _append_strategy_synthesis_block(lines: List[str], strategy_synthesis: Any, labels: Dict[str, str], report_language: str) -> None:
    strategy_synthesis = normalize_strategy_synthesis_payload(strategy_synthesis)
    if not strategy_synthesis:
        return
    confidence = strategy_synthesis.get("confidence")
    confidence_text = f"{confidence:.0%}" if isinstance(confidence, (int, float)) else "N/A"
    lines.extend([
        f"### 🧩 {labels['strategy_synthesis_heading']}",
        "",
        (
            f"- {labels['strategy_final_signal_label']}: "
            f"{localize_strategy_signal(strategy_synthesis.get('final_signal', 'N/A'), report_language)} | "
            f"{labels['strategy_consensus_level_label']}: "
            f"{localize_consensus_level(strategy_synthesis.get('consensus_level', 'N/A'), report_language)} | "
            f"{labels['strategy_conflict_label']}: "
            f"{localize_conflict_severity(strategy_synthesis.get('conflict_severity', 'none'), report_language)} "
            f"({strategy_synthesis.get('conflict_count', 0)}) | "
            f"{labels['strategy_confidence_label']}: {confidence_text}"
        ),
    ])
    summary = localize_strategy_synthesis_summary(strategy_synthesis, report_language)
    if summary:
        lines.append(f"- {labels['strategy_summary_label']}: {summary}")
    lines.append(
        f"- {labels['strategy_supporting_skills_label']}: "
        f"{_format_strategy_skill_items(strategy_synthesis.get('supporting_skills'), report_language)}"
    )
    lines.append(
        f"- {labels['strategy_opposing_skills_label']}: "
        f"{_format_strategy_skill_items(strategy_synthesis.get('opposing_skills'), report_language)}"
    )
    invalid_opinion_count = strategy_invalid_opinion_count(strategy_synthesis)
    if invalid_opinion_count:
        invalid_label = labels.get("strategy_invalid_opinions_label", "")
        if invalid_label:
            lines.append(f"- {invalid_label.format(count=invalid_opinion_count)}")
    for conflict in (strategy_synthesis.get("conflicts") or [])[:3]:
        if isinstance(conflict, dict) and conflict.get("conflict_type"):
            participants = conflict.get("participants") or []
            participant_text = "、".join(localize_strategy_skill(participant, report_language) for participant in participants)
            suffix = f"（{participant_text}）" if participant_text else ""
            lines.append(
                f"- {localize_conflict_severity(conflict.get('severity', 'medium'), report_language)}: "
                f"{localize_strategy_conflict_description(conflict.get('conflict_type'), report_language)}{suffix}"
            )
    lines.append("")

if TYPE_CHECKING:
    from src.analyzer import AnalysisResult


class NotificationChannel(Enum):
    """通知渠道類型"""
    WECHAT = "wechat"      # 企業微信
    DINGTALK = "dingtalk"
    FEISHU = "feishu"      # 飛書
    TELEGRAM = "telegram"  # Telegram
    EMAIL = "email"        # 郵件
    PUSHOVER = "pushover"  # Pushover（手機/桌面推送）
    NTFY = "ntfy"          # ntfy
    GOTIFY = "gotify"      # Gotify
    PUSHPLUS = "pushplus"  # PushPlus（國內推送服務）
    SERVERCHAN3 = "serverchan3"  # Server醬3（手機APP推送服務）
    CUSTOM = "custom"      # 自定義 Webhook
    DISCORD = "discord"    # Discord 機器人 (Bot)
    SLACK = "slack"        # Slack
    ASTRBOT = "astrbot"
    WECOM_AIBOT = "wecom_aibot"  # 企微智能機器人（長連接主動推送，默認關）
    UNKNOWN = "unknown"    # 未知


@dataclass
class ChannelAttemptResult:
    """One static notification channel send attempt."""

    channel: str
    success: bool
    error_code: Optional[str] = None
    retryable: bool = False
    latency_ms: Optional[int] = None
    diagnostics: Optional[str] = None


@dataclass
class NotificationDispatchResult:
    """Structured result for notification dispatch diagnostics."""

    dispatched: bool
    success: bool
    status: str
    channel_results: List[ChannelAttemptResult] = field(default_factory=list)
    message: Optional[str] = None


class ChannelDetector:
    """
    渠道檢測器 - 簡化版

    根據配置直接判斷渠道類型（不再需要 URL 解析）
    """

    @staticmethod
    def get_channel_name(channel: NotificationChannel) -> str:
        """獲取渠道中文名稱"""
        names = {
            NotificationChannel.WECHAT: "企業微信",
            NotificationChannel.FEISHU: "飛書",
            NotificationChannel.DINGTALK: "釘釘",
            NotificationChannel.TELEGRAM: "Telegram",
            NotificationChannel.EMAIL: "郵件",
            NotificationChannel.PUSHOVER: "Pushover",
            NotificationChannel.NTFY: "ntfy",
            NotificationChannel.GOTIFY: "Gotify",
            NotificationChannel.PUSHPLUS: "PushPlus",
            NotificationChannel.SERVERCHAN3: "Server醬3",
            NotificationChannel.CUSTOM: "自定義Webhook",
            NotificationChannel.DISCORD: "Discord機器人",
            NotificationChannel.SLACK: "Slack",
            NotificationChannel.ASTRBOT: "ASTRBOT機器人",
            NotificationChannel.WECOM_AIBOT: "企微智能機器人推送",
            NotificationChannel.UNKNOWN: "未知渠道",
        }
        return names.get(channel, "未知渠道")


class NotificationService(
    AstrbotSender,
    CustomWebhookSender,
    DingtalkSender,
    DiscordSender,
    EmailSender,
    FeishuSender,
    GotifySender,
    NtfySender,
    PushoverSender,
    PushplusSender,
    Serverchan3Sender,
    SlackSender,
    TelegramSender,
    WechatSender,
    WecomAibotSender
):
    """
    通知服務

    職責：
    1. 生成 Markdown 格式的分析日報
    2. 向所有已配置的渠道推送消息（多渠道併發）
    3. 支持本地保存日報

    支持的渠道：
    - 企業微信 Webhook
    - 飛書 Webhook
    - Telegram Bot
    - 郵件 SMTP
    - Pushover（手機/桌面推送）

    注意：所有已配置的渠道都會收到推送
    """

    def __init__(self, source_message: Optional[BotMessage] = None):
        """
        初始化通知服務

        檢測所有已配置的渠道，推送時會向所有渠道發送
        """
        config = get_config()
        self._config = config
        self._source_message = source_message
        self._context_channels: List[str] = []

        # Markdown 轉圖片（Issue #289）
        self._markdown_to_image_channels = set(
            getattr(config, 'markdown_to_image_channels', []) or []
        )
        self._markdown_to_image_max_chars = getattr(
            config, 'markdown_to_image_max_chars', 15000
        )

        # 僅分析結果摘要（Issue #262）：true 時只推送彙總，不含個股詳情
        self._report_summary_only = getattr(config, 'report_summary_only', False)
        self._report_show_llm_model = getattr(config, 'report_show_llm_model', True)
        self._history_compare_cache: Dict[Tuple[int, str, Tuple[Tuple[str, str], ...]], Dict[str, List[Dict[str, Any]]]] = {}

        # 初始化各渠道
        AstrbotSender.__init__(self, config)
        CustomWebhookSender.__init__(self, config)
        DiscordSender.__init__(self, config)
        EmailSender.__init__(self, config)
        FeishuSender.__init__(self, config)
        GotifySender.__init__(self, config)
        NtfySender.__init__(self, config)
        PushoverSender.__init__(self, config)
        PushplusSender.__init__(self, config)
        Serverchan3Sender.__init__(self, config)
        SlackSender.__init__(self, config)
        TelegramSender.__init__(self, config)
        WecomAibotSender.__init__(self, config)
        WechatSender.__init__(self, config)
        DingtalkSender.__init__(self, config)

        # 檢測所有已配置的渠道
        self._available_channels = self._detect_all_channels()
        if self._extract_dingtalk_session_webhook() is not None:
            self._context_channels.append("釘釘會話")
        if self._extract_feishu_reply_info() is not None:
            self._context_channels.append("飛書會話")

        if not self._available_channels and not self._context_channels:
            logger.warning("No valid notification channels configured; push notifications will not be sent")
        else:
            channel_names = [ChannelDetector.get_channel_name(ch) for ch in self._available_channels]
            channel_names.extend(self._context_channels)
            logger.info(f"Configured {len(channel_names)} notification channel(s): {', '.join(channel_names)}")

    def _normalize_report_type(self, report_type: Any) -> ReportType:
        """Normalize string/enum input into ReportType."""
        if isinstance(report_type, ReportType):
            return report_type
        return ReportType.from_str(report_type)

    def _get_report_language(self, payload: Optional[Any] = None) -> str:
        """Resolve report language from result payload or global config."""
        if isinstance(payload, list):
            for item in payload:
                language = getattr(item, "report_language", None)
                if language:
                    return normalize_report_language(language)
        elif payload is not None:
            language = getattr(payload, "report_language", None)
            if language:
                return normalize_report_language(language)

        return normalize_report_language(getattr(get_config(), "report_language", "zh"))

    def _get_labels(self, payload: Optional[Any] = None) -> Dict[str, str]:
        return get_report_labels(self._get_report_language(payload))

    def _get_display_name(self, result: AnalysisResult, language: Optional[str] = None) -> str:
        report_language = normalize_report_language(language or self._get_report_language(result))
        return self._escape_md(
            get_localized_stock_name(result.name, result.code, report_language)
        )

    def _get_history_compare_context(self, results: List[AnalysisResult]) -> Dict[str, Any]:
        """Fetch and cache history comparison data for markdown rendering."""
        config = get_config()
        history_compare_n = getattr(config, 'report_history_compare_n', 0)
        if history_compare_n <= 0 or not results:
            return {"history_by_code": {}}

        report_language = self._get_report_language(results)

        cache_key = (
            history_compare_n,
            report_language,
            tuple(sorted((r.code, getattr(r, 'query_id', '') or '') for r in results)),
        )
        if cache_key in self._history_compare_cache:
            return {"history_by_code": self._history_compare_cache[cache_key]}

        try:
            from src.services.history_comparison_service import get_signal_changes_batch

            exclude_ids = {
                r.code: r.query_id
                for r in results
                if getattr(r, 'query_id', None)
            }
            codes = list(dict.fromkeys(r.code for r in results))
            history_by_code = get_signal_changes_batch(
                codes,
                limit=history_compare_n,
                exclude_query_ids=exclude_ids,
                report_language=report_language,
            )
        except Exception as e:
            logger.debug("History comparison skipped: %s", e)
            history_by_code = {}

        self._history_compare_cache[cache_key] = history_by_code
        return {"history_by_code": history_by_code}

    @staticmethod
    def _empty_news_disclosure(result: "AnalysisResult", language: str = "zh") -> Optional[str]:
        """新聞檢索未執行或零命中時返回對應披露文案。

        判定與文案由 src/services/empty_news 統一持有；字符串拼接渲染器與模板
        渲染鏈路共用同一實現，避免同一份分析結果在部分渠道披露、另一些渠道沉默。
        """
        from src.services.empty_news import empty_news_disclosure

        return empty_news_disclosure(result, language)

    @staticmethod
    def _append_data_sources_line(
        lines: List[str],
        result: AnalysisResult,
        labels: Dict[str, str],
    ) -> bool:
        data_sources = getattr(result, "data_sources", None)
        if not isinstance(data_sources, str):
            return False
        data_sources = data_sources.strip()
        if not data_sources:
            return False
        lines.append(f"*📋 {labels['data_sources_label']}：{data_sources}*")
        return True

    def generate_aggregate_report(
        self,
        results: List[AnalysisResult],
        report_type: Any,
        report_date: Optional[str] = None,
    ) -> str:
        """Generate the aggregate report content used by merge/save/push paths."""
        normalized_type = self._normalize_report_type(report_type)
        if normalized_type == ReportType.BRIEF:
            content = self.generate_brief_report(results, report_date=report_date)
        else:
            content = self.generate_dashboard_report(results, report_date=report_date)
        self._last_aggregate_vm_inputs = (
            content,
            list(results or []),
            normalized_type,
            report_date,
        )
        return content

    def _collect_models_used(self, results: List[AnalysisResult]) -> List[str]:
        if not self._should_show_llm_model():
            return []
        models: List[str] = []
        for result in results:
            model = normalize_model_used(getattr(result, "model_used", None))
            if model:
                models.append(model)
        return list(dict.fromkeys(models))

    def _public_phase_pack_excerpt(self, result: AnalysisResult, report_language: str) -> str:
        return format_public_phase_pack_excerpt(
            getattr(result, "market_phase_summary", None),
            getattr(result, "analysis_context_pack_overview", None),
            source=getattr(result, "analysis_visibility_source", None) or "evaluator_snapshot",
            report_language=report_language,
        )

    def _public_market_status_line(self, results: List[AnalysisResult], report_language: str) -> str:
        for result in results or []:
            line = format_public_market_status_line(
                getattr(result, "market_phase_summary", None),
                report_language=report_language,
            )
            if line:
                return line
        return ""

    def _append_market_status_line(
        self,
        lines: List[str],
        results: List[AnalysisResult],
        report_language: str,
    ) -> None:
        status_line = self._public_market_status_line(results, report_language)
        if status_line:
            lines.extend([status_line, ""])
        elif lines and lines[-1] != "":
            lines.append("")

    def _should_show_llm_model(self) -> bool:
        return bool(getattr(self._config, "report_show_llm_model", self._report_show_llm_model))

    def _extract_fundamentals_for_viewmodel(
        self,
        result: AnalysisResult,
        labels: Mapping[str, str],
    ) -> Tuple[Sequence[Any], Sequence[Any], Sequence[str]]:
        """Project financial summary, dividend and related boards for rich renderers."""
        from src.services.report_viewmodel import MetricVM

        blocks = self._get_fundamental_blocks(result)
        report = blocks.get("financial_report") or {}
        growth = blocks.get("growth") or {}
        currency = report.get("currency") if isinstance(report.get("currency"), str) else None

        fin_pairs = (
            (labels.get("report_date_label", "報告期"), self._format_text(report.get("report_date"))),
            (labels.get("revenue_label", "營業收入"), self._format_amount_cn(report.get("revenue"), currency)),
            (labels.get("net_profit_label", "歸母淨利潤"), self._format_amount_cn(report.get("net_profit_parent"), currency)),
            (labels.get("operating_cash_flow_label", "經營現金流"), self._format_amount_cn(report.get("operating_cash_flow"), currency)),
            (labels.get("roe_label", "ROE"), self._format_percent(report.get("roe") if report.get("roe") is not None else growth.get("roe"))),
            (labels.get("revenue_yoy_label", "營收同比"), self._format_percent(growth.get("revenue_yoy"))),
            (labels.get("net_profit_yoy_label", "淨利同比"), self._format_percent(growth.get("net_profit_yoy"))),
            (labels.get("gross_margin_label", "毛利率"), self._format_percent(growth.get("gross_margin"))),
        )
        financials = [MetricVM(label=k, value=v) for k, v in fin_pairs if v and v != "N/A"]

        dividend_data = blocks.get("dividend") or {}
        div_currency = dividend_data.get("currency") if isinstance(dividend_data.get("currency"), str) else currency
        events = dividend_data.get("events") if isinstance(dividend_data.get("events"), list) else []
        latest_event = events[0] if events and isinstance(events[0], dict) else {}
        ttm_count = dividend_data.get("ttm_event_count")
        div_pairs = (
            (labels.get("ttm_cash_dividend_label", "近12月每股分紅"), self._format_per_share(dividend_data.get("ttm_cash_dividend_per_share"), div_currency)),
            (labels.get("ttm_event_count_label", "分紅次數"), str(ttm_count) if isinstance(ttm_count, int) else "N/A"),
            (labels.get("ttm_dividend_yield_label", "TTM 股息率"), self._format_percent(dividend_data.get("ttm_dividend_yield_pct"))),
            (labels.get("latest_ex_dividend_label", "最近除息日"), self._format_text(latest_event.get("ex_dividend_date") or latest_event.get("event_date"))),
        )
        dividend = [MetricVM(label=k, value=v) for k, v in div_pairs if v and v != "N/A"]

        sectors: List[str] = []
        for raw in (blocks.get("belong_boards") or [])[:6]:
            if isinstance(raw, dict):
                name = str(raw.get("name") or "").strip()
            else:
                name = str(raw or "").strip()
            if name and name not in sectors:
                sectors.append(name)

        return financials, dividend, sectors

    def build_report_viewmodel(
        self,
        results: List[AnalysisResult],
        *,
        report_date: Optional[str] = None,
        summary_only: Optional[bool] = None,
        markdown_fallback: str = "",
        market_review: Optional[Any] = None,
        history_by_code: Optional[Dict[str, Any]] = None,
    ):
        """Build the runtime DashboardReportViewModel for channel-native renderers."""
        from src.services.report_viewmodel import build_dashboard_viewmodel

        report_language = self._get_report_language(results)
        effective_summary_only = (
            bool(getattr(self, "_report_summary_only", False))
            if summary_only is None
            else bool(summary_only)
        )
        effective_history = (
            history_by_code
            if history_by_code is not None
            else self._get_history_compare_context(results).get("history_by_code", {})
        )
        effective_market_review = market_review
        if isinstance(effective_market_review, str) and effective_market_review.strip():
            try:
                from src.core.market_review import build_market_review_viewmodel_from_context

                effective_market_review = build_market_review_viewmodel_from_context(
                    report_markdown=effective_market_review,
                    report_language=report_language,
                    report_date=report_date,
                )
            except Exception as mr_exc:
                logger.warning(
                    "Failed to build MarketReviewViewModel from markdown string: %s",
                    mr_exc,
                )
                effective_market_review = None
        return build_dashboard_viewmodel(
            results,
            report_language=report_language,
            report_date=report_date,
            summary_only=effective_summary_only,
            show_llm_model=self._should_show_llm_model(),
            markdown_fallback=markdown_fallback,
            market_status_line=self._public_market_status_line(results, report_language),
            fundamentals_fn=self._extract_fundamentals_for_viewmodel,
            empty_news_fn=self._empty_news_disclosure,
            market_review=effective_market_review,
            history_by_code=effective_history,
        )

    @staticmethod
    def _supports_viewmodel_kwarg(fn: Any) -> bool:
        """Return True only when callable explicitly accepts a ``viewmodel`` parameter."""
        try:
            param = inspect.signature(fn).parameters.get("viewmodel")
        except (TypeError, ValueError):
            return False
        return param is not None and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )

    @staticmethod
    def detect_configured_channels(config: Config) -> List[NotificationChannel]:
        """
        Detect statically configured notification channels from Config.

        This intentionally mirrors sender availability without instantiating
        sender objects, so diagnostics and runtime use the same channel truth.
        Runtime-only context channels are handled by instance methods.
        """
        channels = []

        if getattr(config, "wechat_webhook_url", None):
            channels.append(NotificationChannel.WECHAT)
        if getattr(config, "dingtalk_webhook_url", None):
            channels.append(NotificationChannel.DINGTALK)    

        if is_feishu_static_configured(config):
            channels.append(NotificationChannel.FEISHU)

        if (
            getattr(config, "telegram_bot_token", None)
            and getattr(config, "telegram_chat_id", None)
        ):
            channels.append(NotificationChannel.TELEGRAM)

        if getattr(config, "email_sender", None) and getattr(config, "email_password", None):
            channels.append(NotificationChannel.EMAIL)

        if (
            getattr(config, "pushover_user_key", None)
            and getattr(config, "pushover_api_token", None)
        ):
            channels.append(NotificationChannel.PUSHOVER)

        ntfy_server_url, ntfy_topic = resolve_ntfy_endpoint(getattr(config, "ntfy_url", None))
        if ntfy_server_url and ntfy_topic:
            channels.append(NotificationChannel.NTFY)

        gotify_endpoint = resolve_gotify_message_endpoint(getattr(config, "gotify_url", None))
        if gotify_endpoint and (getattr(config, "gotify_token", None) or "").strip():
            channels.append(NotificationChannel.GOTIFY)

        if getattr(config, "pushplus_token", None):
            channels.append(NotificationChannel.PUSHPLUS)

        if (getattr(config, "serverchan3_sendkey", None) or "").strip():
            channels.append(NotificationChannel.SERVERCHAN3)

        if getattr(config, "custom_webhook_urls", None):
            channels.append(NotificationChannel.CUSTOM)

        if (
            getattr(config, "discord_webhook_url", None)
            or (
                getattr(config, "discord_bot_token", None)
                and getattr(config, "discord_main_channel_id", None)
            )
        ):
            channels.append(NotificationChannel.DISCORD)

        if (
            getattr(config, "slack_webhook_url", None)
            or (
                getattr(config, "slack_bot_token", None)
                and getattr(config, "slack_channel_id", None)
            )
        ):
            channels.append(NotificationChannel.SLACK)

        if getattr(config, "astrbot_url", None):
            channels.append(NotificationChannel.ASTRBOT)

        # 企微智能機器人主動推送（Issue #755 Phase 2，默認關）：總開關 +
        # 推送開關 + 長連接憑據 + 目標 chatid 全部齊備才激活
        if (
            getattr(config, "wecom_aibot_enabled", False)
            and getattr(config, "wecom_aibot_push_enabled", False)
            and getattr(config, "wecom_aibot_bot_id", None)
            and getattr(config, "wecom_aibot_secret", None)
            and (getattr(config, "wecom_aibot_push_chat_id", None) or "").strip()
        ):
            channels.append(NotificationChannel.WECOM_AIBOT)

        return channels

    def _detect_all_channels(self) -> List[NotificationChannel]:
        """
        檢測所有已配置的渠道

        Returns:
            已配置的渠道列表
        """
        return self.detect_configured_channels(self._config)

    def is_available(self) -> bool:
        """檢查通知服務是否可用（至少有一個渠道或上下文渠道）"""
        return len(self._available_channels) > 0 or self._has_context_channel()

    def get_available_channels(self) -> List[NotificationChannel]:
        """獲取所有已配置的渠道"""
        return self._available_channels

    def get_channels_for_route(
        self,
        route_type: Optional[str],
        channels: Optional[List[NotificationChannel]] = None,
    ) -> List[NotificationChannel]:
        """Return channels allowed for a route type.

        ``route_type=None`` keeps the legacy behavior and returns all supplied
        static channels. Empty route config also keeps all supplied channels.
        Non-empty route config that matches no enabled channel returns an empty
        list.
        """
        target_channels = list(channels if channels is not None else self._available_channels)
        if route_type is None:
            return target_channels

        route_config = get_notification_route_config(route_type)
        if route_config is None:
            logger.warning("Unknown notification route type %s, falling back to all configured channels", route_type)
            return target_channels

        configured_route_channels = getattr(self._config, route_config["config_attr"], []) or []
        if not configured_route_channels:
            return target_channels

        valid_channels, invalid_channels = split_notification_route_channels(configured_route_channels)
        if invalid_channels:
            logger.warning(
                "%s contains unknown notification channels, ignoring: %s",
                route_config["env_key"],
                ", ".join(invalid_channels),
            )

        allowed = set(valid_channels)
        return [channel for channel in target_channels if channel.value in allowed]

    def get_channel_names(self) -> str:
        """獲取所有已配置渠道的名稱"""
        names = [ChannelDetector.get_channel_name(ch) for ch in self._available_channels]
        if self._has_context_channel():
            names.append("釘釘會話")
        return ', '.join(names)

    def evaluate_noise_control(
        self,
        content: str,
        *,
        route_type: Optional[str] = None,
        severity: Optional[str] = None,
        dedup_key: Optional[str] = None,
        cooldown_key: Optional[str] = None,
    ) -> NotificationNoiseDecision:
        """Evaluate static-channel notification noise controls."""
        return evaluate_notification_noise(
            self._config,
            content=content,
            route_type=route_type,
            severity=severity,
            dedup_key=dedup_key,
            cooldown_key=cooldown_key,
        )

    @staticmethod
    def record_noise_control(decision: NotificationNoiseDecision) -> None:
        """Record static-channel notification noise state after a successful send."""
        record_notification_noise(decision)

    @staticmethod
    def release_noise_control(decision: NotificationNoiseDecision) -> None:
        """Release static-channel in-flight noise reservation after send failure."""
        release_notification_noise(decision)

    # ===== Context channel =====
    def _has_context_channel(self) -> bool:
        """判斷是否存在基於消息上下文的臨時渠道（如釘釘會話、飛書會話、企微智能機器人會話）"""
        return (
            self._extract_dingtalk_session_webhook() is not None
            or self._extract_feishu_reply_info() is not None
            or self._extract_telegram_context_chat_id() is not None
            or self._extract_wecom_aibot_context() is not None
        )

    def _source_platform(self) -> str:
        """Return normalized platform from the source bot message."""
        platform = getattr(self._source_message, "platform", "")
        if hasattr(platform, "value"):
            platform = platform.value
        return str(platform or "").lower()

    def _extract_telegram_context_chat_id(self) -> Optional[str]:
        """從來源消息中提取 Telegram 上下文 chat_id（用於異步回覆）。"""
        if not isinstance(self._source_message, BotMessage):
            return None
        if self._source_platform() != "telegram":
            return None
        raw_data = getattr(self._source_message, "raw_data", {}) or {}
        for candidate in (
            getattr(self._source_message, "chat_id", ""),
            raw_data.get("chat_id"),
            raw_data.get("message", {}).get("chat", {}).get("id") if isinstance(raw_data.get("message"), dict) else None,
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
            if candidate is not None and not isinstance(candidate, str):
                candidate_text = str(candidate).strip()
                if candidate_text:
                    return candidate_text
        return None

    def should_broadcast_static_channels(self) -> bool:
        """Whether static notification channels should receive this dispatch."""
        return not self._has_context_channel()

    def _extract_wecom_aibot_context(self) -> Optional[Dict[str, str]]:
        """從來源消息中提取企微智能機器人會話標識（用於 aibot_send_msg 異步回覆）。

        會話鍵：群聊為回調幀攜帶的 chatid，單聊為 from.userid（官方協議：單聊
        主動推送 chatid 即填用戶 userid；非超管創建的機器人該值為密文，原樣
        透傳——見 bot/platforms/wecom_aibot.py 的已知限制說明）。
        """
        if not isinstance(self._source_message, BotMessage):
            return None
        if self._source_platform() != "wecom":
            return None
        raw_data = getattr(self._source_message, "raw_data", {}) or {}
        for candidate in (
            getattr(self._source_message, "chat_id", ""),
            raw_data.get("_wecom_chat_id") if isinstance(raw_data, dict) else None,
        ):
            if isinstance(candidate, str) and candidate.strip():
                return {"chat_id": candidate.strip()}
        return None

    def _extract_dingtalk_session_webhook(self) -> Optional[str]:
        """從來源消息中提取釘釘會話 Webhook（用於 Stream 模式回覆）"""
        if not isinstance(self._source_message, BotMessage):
            return None
        raw_data = getattr(self._source_message, "raw_data", {}) or {}
        if not isinstance(raw_data, dict):
            return None
        session_webhook = (
            raw_data.get("_session_webhook")
            or raw_data.get("sessionWebhook")
            or raw_data.get("session_webhook")
            or raw_data.get("session_webhook_url")
        )
        if not session_webhook and isinstance(raw_data.get("headers"), dict):
            session_webhook = raw_data["headers"].get("sessionWebhook")
        return session_webhook

    def _extract_feishu_reply_info(self) -> Optional[Dict[str, str]]:
        """
        從來源消息中提取飛書回覆資訊（用於 Stream 模式回覆）

        Returns:
            包含 chat_id 的字典，或 None
        """
        if not isinstance(self._source_message, BotMessage):
            return None
        if getattr(self._source_message, "platform", "") != "feishu":
            return None
        chat_id = getattr(self._source_message, "chat_id", "")
        if not chat_id:
            return None
        return {"chat_id": chat_id}

    def send_to_context(self, content: str, *, viewmodel: Optional[Any] = None) -> bool:
        """
        向基於消息上下文的渠道發送消息（例如釘釘/飛書/企微/Telegram 會話）

        Args:
            content: Markdown 格式內容
            viewmodel: 可選結構化報告 ViewModel；缺失時若匹配最近一次聚合報告則自動構建
        """
        effective_vm = viewmodel
        if effective_vm is None and self._has_context_channel():
            cached = getattr(self, "_last_aggregate_vm_inputs", None)
            if isinstance(cached, tuple) and len(cached) == 4:
                cached_content, cached_results, cached_type, cached_date = cached
                if cached_content == content and cached_results:
                    try:
                        effective_vm = self.build_report_viewmodel(
                            cached_results,
                            report_date=cached_date,
                            summary_only=bool(
                                getattr(self, "_report_summary_only", False)
                                or cached_type == ReportType.BRIEF
                            ),
                            markdown_fallback=content,
                        )
                    except Exception as vm_exc:
                        logger.warning(
                            "Failed to build context report ViewModel; falling back to Markdown: %s",
                            vm_exc,
                        )
        if effective_vm is not None and self._supports_viewmodel_kwarg(self._send_via_source_context):
            return self._send_via_source_context(content, viewmodel=effective_vm)
        return self._send_via_source_context(content)

    def _send_via_source_context(self, content: str, *, viewmodel: Optional[Any] = None) -> bool:
        """
        使用消息上下文（如釘釘/飛書會話）發送一份報告

        主要用於從機器人 Stream 模式觸發的任務，確保結果能回到觸發的會話。
        """
        success = False

        # 嘗試釘釘會話
        session_webhook = self._extract_dingtalk_session_webhook()
        if session_webhook:
            try:
                if self._send_dingtalk_chunked(session_webhook, content, max_bytes=20000):
                    logger.info("Report sent via DingTalk session (Stream)")
                    success = True
                else:
                    logger.error("Failed to send via DingTalk session (Stream)")
            except Exception as e:
                logger.error(f"DingTalk session (Stream) send exception: {e}")

        # 嘗試飛書會話
        feishu_info = self._extract_feishu_reply_info()
        if feishu_info:
            try:
                sanitized_content = strip_hidden_markdown_metadata(content).strip()
                if viewmodel is not None and self._supports_viewmodel_kwarg(self._send_feishu_stream_reply):
                    feishu_ok = self._send_feishu_stream_reply(
                        feishu_info["chat_id"],
                        sanitized_content,
                        viewmodel=viewmodel,
                    )
                else:
                    feishu_ok = self._send_feishu_stream_reply(
                        feishu_info["chat_id"],
                        sanitized_content,
                    )
                if feishu_ok:
                    logger.info("Report sent via Feishu session (Stream)")
                    success = True
                else:
                    logger.error("Failed to send via Feishu session (Stream)")
            except Exception as e:
                logger.error(f"Feishu session (Stream) send exception: {e}")

        # 嘗試 Telegram 會話上下文（按來源 chat_id 回執）
        telegram_chat_id = self._extract_telegram_context_chat_id()
        if telegram_chat_id:
            try:
                if viewmodel is not None and self._supports_viewmodel_kwarg(self.send_to_telegram):
                    tg_ok = self.send_to_telegram(
                        content,
                        chat_id=telegram_chat_id,
                        viewmodel=viewmodel,
                    )
                else:
                    tg_ok = self.send_to_telegram(content, chat_id=telegram_chat_id)
                if tg_ok:
                    logger.info("Report sent via Telegram context session")
                    success = True
                else:
                    logger.error("Failed to send via Telegram context session")
            except Exception as e:
                logger.error(f"Telegram context session send exception: {e}")

        # 嘗試企微智能機器人會話上下文（aibot_send_msg 回來源會話）
        wecom_context = self._extract_wecom_aibot_context()
        if wecom_context:
            try:
                if viewmodel is not None and self._supports_viewmodel_kwarg(self._send_wecom_aibot_reply):
                    wecom_ok = self._send_wecom_aibot_reply(
                        wecom_context["chat_id"],
                        content,
                        viewmodel=viewmodel,
                    )
                else:
                    wecom_ok = self._send_wecom_aibot_reply(
                        wecom_context["chat_id"],
                        content,
                    )
                if wecom_ok:
                    logger.info("Report sent via WeCom AI Bot session")
                    success = True
                else:
                    logger.error("Failed to send via WeCom AI Bot session")
            except Exception as e:
                logger.error(f"WeCom AI Bot session send exception: {e}")

        return success

    def _send_wecom_aibot_reply(
        self,
        chat_id: str,
        content: str,
        *,
        viewmodel: Optional[Any] = None,
    ) -> bool:
        """透過企微智能機器人長連接（aibot_send_msg）發送消息到來源會話。

        前置條件（官方協議）：目標用戶/會話須先與機器人建過會話；長連接客戶端
        須在運行（WECOM_AIBOT_ENABLED=true 且 SDK 可用）。違反時由適配器回執
        errcode 非零並記日誌，此處按失敗返回。
        """
        try:
            from bot.platforms.wecom_aibot import (
                WECOM_AIBOT_SDK_AVAILABLE,
                get_wecom_aibot_client,
            )
            if not WECOM_AIBOT_SDK_AVAILABLE:
                logger.warning("WeCom AI Bot SDK unavailable, cannot reply to source session")
                return False

            client = get_wecom_aibot_client()
            if client is None:
                logger.warning(
                    "WeCom AI Bot client not ready (disabled or WECOM_AIBOT_BOT_ID/"
                    "WECOM_AIBOT_SECRET not configured), cannot reply to source session"
                )
                return False

            from src.formatters import format_wechat_markdown
            from src.notification_sender.wecom_aibot_sender import (
                WECOM_AIBOT_MAX_TEXT_BYTES,
            )

            vm_chunks: List[str] = []
            if viewmodel is not None:
                try:
                    from src.services.wecom_markdown_renderer import render_wecom_markdown_chunks

                    vm_chunks = render_wecom_markdown_chunks(
                        viewmodel,
                        max_bytes=WECOM_AIBOT_MAX_TEXT_BYTES,
                    )
                except Exception as vm_exc:
                    logger.warning(
                        "WeCom AI Bot semantic markdown render failed, falling back to formatted markdown: %s",
                        vm_exc,
                    )
                    vm_chunks = []

            if vm_chunks:
                if len(vm_chunks) == 1:
                    return bool(client.send_to_chat(chat_id, vm_chunks[0]))
                return self._send_wecom_aibot_reply_chunks_list(client, chat_id, vm_chunks)

            sanitized_content = strip_hidden_markdown_metadata(content).strip()
            if not sanitized_content:
                logger.warning("WeCom AI Bot reply content is empty, skipping")
                return False

            formatted_content = format_wechat_markdown(sanitized_content)
            content_bytes = len(formatted_content.encode("utf-8"))
            if content_bytes > WECOM_AIBOT_MAX_TEXT_BYTES:
                return self._send_wecom_aibot_reply_chunked(
                    client, chat_id, formatted_content, WECOM_AIBOT_MAX_TEXT_BYTES
                )

            return client.send_to_chat(chat_id, formatted_content)
        except ImportError as e:
            logger.error(f"Failed to import WeCom AI Bot module: {e}")
            return False
        except Exception as e:
            logger.error(f"WeCom AI Bot session reply exception: {e}")
            return False

    def _send_wecom_aibot_reply_chunks_list(
        self,
        client,
        chat_id: str,
        chunks: List[str],
    ) -> bool:
        total = len(chunks)
        delivered = 0
        for index, chunk in enumerate(chunks, start=1):
            try:
                ok = client.send_to_chat(chat_id, chunk)
            except Exception as e:
                logger.error(
                    f"WeCom AI Bot reply chunk {index}/{total} raised, "
                    f"delivered {delivered} chunks before failure: {e}"
                )
                return False
            if not ok:
                logger.error(
                    f"WeCom AI Bot reply chunk {index}/{total} failed, "
                    f"delivered {delivered} chunks before failure"
                )
                return False
            delivered += 1
        return True

    def _send_wecom_aibot_reply_chunked(
        self,
        client,
        chat_id: str,
        content: str,
        max_bytes: int,
    ) -> bool:
        """Chunk an oversized WeCom AI Bot session reply within max_bytes."""
        from src.formatters import chunk_content_by_max_bytes

        chunks = chunk_content_by_max_bytes(content, max_bytes, add_page_marker=True)
        return self._send_wecom_aibot_reply_chunks_list(client, chat_id, chunks)

    def _send_feishu_stream_reply(
        self,
        chat_id: str,
        content: str,
        *,
        viewmodel: Optional[Any] = None,
    ) -> bool:
        """
        透過飛書 Stream 模式發送消息到指定會話

        Args:
            chat_id: 飛書會話 ID
            content: 消息內容
            viewmodel: 可選結構化報告 ViewModel

        Returns:
            是否發送成功
        """
        try:
            from bot.platforms.feishu_stream import FeishuReplyClient, FEISHU_SDK_AVAILABLE
            if not FEISHU_SDK_AVAILABLE:
                logger.warning("Feishu SDK unavailable, cannot send Stream reply")
                return False

            from src.config import get_config
            config = get_config()

            app_id = getattr(config, 'feishu_app_id', None)
            app_secret = getattr(config, 'feishu_app_secret', None)

            if not app_id or not app_secret:
                logger.warning("Feishu APP_ID or APP_SECRET not configured")
                return False

            # 創建回覆客戶端
            reply_client = FeishuReplyClient(app_id, app_secret)

            if viewmodel is not None and self._supports_viewmodel_kwarg(reply_client.send_to_chat):
                return reply_client.send_to_chat(chat_id, content, viewmodel=viewmodel)

            # 飛書文本消息有長度限制，需要分批發送
            max_bytes = getattr(config, 'feishu_max_bytes', 20000)
            content = strip_hidden_markdown_metadata(content).strip()
            content_bytes = len(content.encode('utf-8'))

            if content_bytes > max_bytes:
                return self._send_feishu_stream_chunked(reply_client, chat_id, content, max_bytes)

            return reply_client.send_to_chat(chat_id, content)

        except ImportError as e:
            logger.error(f"Failed to import Feishu Stream module: {e}")
            return False
        except Exception as e:
            logger.error(f"Feishu Stream reply exception: {e}")
            return False

    def _send_feishu_stream_chunked(
        self,
        reply_client,
        chat_id: str,
        content: str,
        max_bytes: int
    ) -> bool:
        """
        分批發送長消息到飛書（Stream 模式）

        Args:
            reply_client: FeishuReplyClient 實例
            chat_id: 飛書會話 ID
            content: 完整消息內容
            max_bytes: 單條消息最大字節數

        Returns:
            是否全部發送成功
        """
        import time

        def get_bytes(s: str) -> int:
            return len(s.encode('utf-8'))

        # 按段落或分隔線分割
        if "\n---\n" in content:
            sections = content.split("\n---\n")
            separator = "\n---\n"
        elif "\n### " in content:
            parts = content.split("\n### ")
            sections = [parts[0]] + [f"### {p}" for p in parts[1:]]
            separator = "\n"
        else:
            # 按行分割
            sections = content.split("\n")
            separator = "\n"

        chunks = []
        current_chunk = []
        current_bytes = 0
        separator_bytes = get_bytes(separator)

        for section in sections:
            section_bytes = get_bytes(section) + separator_bytes

            if current_bytes + section_bytes > max_bytes:
                if current_chunk:
                    chunks.append(separator.join(current_chunk))
                current_chunk = [section]
                current_bytes = section_bytes
            else:
                current_chunk.append(section)
                current_bytes += section_bytes

        if current_chunk:
            chunks.append(separator.join(current_chunk))

        # 發送每個分塊
        success = True
        for i, chunk in enumerate(chunks):
            if i > 0:
                time.sleep(0.5)  # 避免請求過快

            if not reply_client.send_to_chat(chat_id, chunk):
                success = False
                logger.error(f"Feishu Stream chunk {i+1}/{len(chunks)} send failed")

        return success

    def generate_daily_report(
        self,
        results: List[AnalysisResult],
        report_date: Optional[str] = None
    ) -> str:
        """
        生成 Markdown 格式的日報（詳細版）

        Args:
            results: 分析結果列表
            report_date: 報告日期（默認今天）

        Returns:
            Markdown 格式的日報內容
        """
        if report_date is None:
            report_date = _taipei_now().strftime('%Y-%m-%d')
        report_language = self._get_report_language(results)
        labels = get_report_labels(report_language)

        # 標題
        report_lines = [
            f"# 📅 {report_date} {labels['report_title']}",
            "",
            f"> {labels['analyzed_prefix']} **{len(results)}** {labels['stock_unit']} | "
            f"{labels['generated_at_label']}：{_taipei_now().strftime('%H:%M:%S')}",
        ]
        self._append_market_status_line(report_lines, results, report_language)
        report_lines.extend(["---", ""])

        # 按評分排序（高分在前）
        sorted_results = sorted(
            results,
            key=lambda x: x.sentiment_score,
            reverse=True
        )

        buy_count, sell_count, hold_count = self._count_display_decisions(results, report_language)
        avg_score = sum(r.sentiment_score for r in results) / len(results) if results else 0

        report_lines.extend([
            f"## 📊 {labels['summary_heading']}",
            "",
            "| 指標 | 數值 |",
            "|------|------|",
            f"| 🟢 {labels['buy_label']} | **{buy_count}** {labels['stock_unit_compact']} |",
            f"| 🟡 {labels['watch_label']} | **{hold_count}** {labels['stock_unit_compact']} |",
            f"| 🔴 {labels['sell_label']} | **{sell_count}** {labels['stock_unit_compact']} |",
            f"| 📈 {labels['avg_score_label']} | **{avg_score:.1f}** |",
            "",
            "---",
            "",
        ])

        # Issue #262: summary_only 時僅輸出摘要，跳過個股詳情
        if self._report_summary_only:
            report_lines.extend([f"## 📊 {labels['summary_heading']}", ""])
            for r in sorted_results:
                signal_text, emoji, _ = self._get_signal_level(r)
                report_lines.append(
                    f"{emoji} **{self._get_display_name(r, report_language)}({r.code})**: "
                    f"{signal_text} | "
                    f"{labels['score_label']} {r.sentiment_score} | "
                    f"{localize_trend_prediction(r.trend_prediction, report_language)}"
                )
                news_disclosure = self._empty_news_disclosure(r, report_language)
                if news_disclosure:
                    report_lines.append(news_disclosure)
        else:
            report_lines.extend([f"## 📈 {labels['report_title']}", ""])
            # 逐個股票的詳細分析
            for result in sorted_results:
                signal_text, emoji, _ = self._get_signal_level(result)
                confidence_stars = result.get_confidence_stars() if hasattr(result, 'get_confidence_stars') else '⭐⭐'

                report_lines.extend([
                    f"### {emoji} {self._get_display_name(result, report_language)} ({result.code})",
                    "",
                    f"**{labels['action_advice_label']}：{signal_text}** | "
                    f"**{labels['score_label']}：{result.sentiment_score}** | "
                    f"**{labels['trend_label']}：{localize_trend_prediction(result.trend_prediction, report_language)}** | "
                    f"**Confidence：{confidence_stars}**",
                    "",
                ])
                self._append_market_snapshot(report_lines, result)

                # 核心看點
                if hasattr(result, 'key_points') and result.key_points:
                    report_lines.extend([
                        f"**🎯 核心看點**：{result.key_points}",
                        "",
                    ])

                # 買進/賣出理由
                if hasattr(result, 'buy_reason') and result.buy_reason:
                    report_lines.extend([
                        f"**💡 操作理由**：{result.buy_reason}",
                        "",
                    ])

                # 走勢分析
                if hasattr(result, 'trend_analysis') and result.trend_analysis:
                    report_lines.extend([
                        "#### 📉 走勢分析",
                        f"{result.trend_analysis}",
                        "",
                    ])

                # 短期/中期展望
                outlook_lines = []
                if hasattr(result, 'short_term_outlook') and result.short_term_outlook:
                    outlook_lines.append(f"- **短期（1-3日）**：{result.short_term_outlook}")
                if hasattr(result, 'medium_term_outlook') and result.medium_term_outlook:
                    outlook_lines.append(f"- **中期（1-2周）**：{result.medium_term_outlook}")
                if outlook_lines:
                    report_lines.extend([
                        "#### 🔮 市場展望",
                        *outlook_lines,
                        "",
                    ])

                # 技術面分析
                tech_lines = []
                if result.technical_analysis:
                    tech_lines.append(f"**綜合**：{result.technical_analysis}")
                if hasattr(result, 'ma_analysis') and result.ma_analysis:
                    tech_lines.append(f"**均線**：{result.ma_analysis}")
                if hasattr(result, 'volume_analysis') and result.volume_analysis:
                    tech_lines.append(f"**量能**：{result.volume_analysis}")
                if hasattr(result, 'pattern_analysis') and result.pattern_analysis:
                    tech_lines.append(f"**形態**：{result.pattern_analysis}")
                if tech_lines:
                    report_lines.extend([
                        "#### 📊 技術面分析",
                        *tech_lines,
                        "",
                    ])

                # 基本面分析
                fund_lines = []
                if hasattr(result, 'fundamental_analysis') and result.fundamental_analysis:
                    fund_lines.append(result.fundamental_analysis)
                if hasattr(result, 'sector_position') and result.sector_position:
                    fund_lines.append(f"**板塊地位**：{result.sector_position}")
                if hasattr(result, 'company_highlights') and result.company_highlights:
                    fund_lines.append(f"**公司亮點**：{result.company_highlights}")
                if fund_lines:
                    report_lines.extend([
                        "#### 🏢 基本面分析",
                        *fund_lines,
                        "",
                    ])

                # 消息面/情緒面
                news_lines = []
                if result.news_summary:
                    news_lines.append(f"**新聞摘要**：{result.news_summary}")
                if hasattr(result, 'market_sentiment') and result.market_sentiment:
                    news_lines.append(f"**市場情緒**：{result.market_sentiment}")
                if hasattr(result, 'hot_topics') and result.hot_topics:
                    news_lines.append(f"**相關熱點**：{result.hot_topics}")
                news_disclosure = self._empty_news_disclosure(result, report_language)
                if news_lines or news_disclosure:
                    report_lines.append("#### 📰 消息面/情緒面")
                    if news_disclosure:
                        report_lines.append(news_disclosure)
                    report_lines.extend(news_lines)
                    report_lines.append("")

                # 綜合分析
                if result.analysis_summary:
                    report_lines.extend([
                        "#### 📝 綜合分析",
                        result.analysis_summary,
                        "",
                    ])

                # 風險提示
                if hasattr(result, 'risk_warning') and result.risk_warning:
                    report_lines.extend([
                        f"⚠️ **風險提示**：{result.risk_warning}",
                        "",
                    ])

                # 資料來源說明
                if hasattr(result, 'search_performed') and result.search_performed:
                    report_lines.append("*🔍 已執行聯網搜索*")
                self._append_data_sources_line(report_lines, result, labels)

                # 錯誤資訊（如果有）
                if not result.success and result.error_message:
                    report_lines.extend([
                        "",
                        f"❌ **分析異常**：{result.error_message[:100]}",
                    ])

                report_lines.extend([
                    "",
                    "---",
                    "",
                ])

        # 底部資訊（去除免責聲明）
        report_lines.extend([
            "",
            f"*{labels['generated_at_label']}：{_taipei_now().strftime('%Y-%m-%d %H:%M:%S')}*",
        ])

        return "\n".join(report_lines)

    @staticmethod
    def _escape_md(name: str) -> str:
        """Escape markdown special characters in stock names (e.g. *ST → \\*ST)."""
        return name.replace('*', r'\*') if name else name

    @staticmethod
    def _clean_sniper_value(value: Any) -> str:
        """Normalize sniper point values and remove redundant label prefixes."""
        return clean_sniper_value(value)

    @staticmethod
    def _phase_decision_list(value: Any) -> List[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    @classmethod
    def _phase_decision_has_content(cls, phase_decision: Dict[str, Any]) -> bool:
        text_keys = (
            "action_window",
            "immediate_action",
            "next_check_time",
            "confidence_reason",
        )
        if any(str(phase_decision.get(key) or "").strip() for key in text_keys):
            return True
        return bool(
            cls._phase_decision_list(phase_decision.get("watch_conditions"))
            or cls._phase_decision_list(phase_decision.get("data_limitations"))
        )

    def _append_phase_decision_block(
        self,
        report_lines: List[str],
        dashboard: Dict[str, Any],
        labels: Dict[str, str],
    ) -> None:
        phase_decision = dashboard.get("phase_decision") if dashboard else None
        if not isinstance(phase_decision, dict):
            return
        if not self._phase_decision_has_content(phase_decision):
            return

        watch_conditions = self._phase_decision_list(phase_decision.get("watch_conditions"))
        data_limitations = self._phase_decision_list(phase_decision.get("data_limitations"))

        report_lines.extend([
            f"### 🛡️ {labels['phase_decision_heading']}",
            "",
            f"| {labels['action_window_label']} | {labels['immediate_action_label']} | {labels['next_check_time_label']} |",
            "|---------|---------|---------|",
            f"| {phase_decision.get('action_window') or 'N/A'} | "
            f"{phase_decision.get('immediate_action') or 'N/A'} | "
            f"{phase_decision.get('next_check_time') or 'N/A'} |",
            "",
        ])

        if watch_conditions:
            report_lines.append(f"**{labels['watch_conditions_label']}**:")
            for condition in watch_conditions:
                report_lines.append(f"- {condition}")
            report_lines.append("")

        confidence_reason = str(phase_decision.get("confidence_reason") or "").strip()
        if confidence_reason:
            report_lines.extend([
                f"**{labels['confidence_reason_label']}**: {confidence_reason}",
                "",
            ])

        if data_limitations:
            report_lines.append(f"**{labels['data_limitations_label']}**:")
            for limitation in data_limitations:
                report_lines.append(f"- {limitation}")
            report_lines.append("")

    def _get_display_operation_advice(
        self,
        result: AnalysisResult,
        report_language: Optional[str] = None,
    ) -> str:
        return display_operation_advice_for_result(
            result,
            report_language=report_language or self._get_report_language(result),
        )

    def _count_display_decisions(
        self,
        results: List[AnalysisResult],
        report_language: Optional[str] = None,
    ) -> Tuple[int, int, int]:
        language = report_language or self._get_report_language(results)
        buckets = [
            display_decision_type_for_result(result, report_language=language)
            for result in results
        ]
        buy_count = sum(1 for bucket in buckets if bucket == "buy")
        sell_count = sum(1 for bucket in buckets if bucket == "sell")
        hold_count = len(buckets) - buy_count - sell_count
        return buy_count, sell_count, hold_count

    def _get_signal_level(self, result: AnalysisResult) -> tuple:
        """Get display text and signal metadata from the resolved action."""
        report_language = self._get_report_language(result)
        display_fields = display_action_fields_for_result(
            result,
            report_language=report_language,
        )
        signal_advice = {
            "buy": "buy",
            "add": "buy",
            "hold": "hold",
            "reduce": "reduce",
            "sell": "sell",
            "watch": "watch",
            "avoid": "hold",
            "alert": "sell",
        }.get(display_fields["action"])
        _, emoji, signal_tag = get_signal_level(
            signal_advice or self._get_display_operation_advice(result, report_language),
            result.sentiment_score,
            report_language,
        )
        return (
            self._get_display_operation_advice(result, report_language),
            emoji,
            signal_tag,
        )

    @staticmethod
    def _as_dict(value: Any) -> Dict[str, Any]:
        """Return *value* if it is a dict, otherwise an empty dict."""
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _as_list(value: Any) -> List[Any]:
        """Return *value* if it is a list, otherwise an empty list."""
        return value if isinstance(value, list) else []

    def generate_dashboard_report(
        self,
        results: List[AnalysisResult],
        report_date: Optional[str] = None
    ) -> str:
        """
        生成決策儀表盤格式的日報（詳細版）

        格式：市場概覽 + 重要資訊 + 核心結論 + 資料透視 + 作戰計劃

        Args:
            results: 分析結果列表
            report_date: 報告日期（默認今天）

        Returns:
            Markdown 格式的決策儀表盤日報
        """
        config = get_config()
        report_language = self._get_report_language(results)
        labels = get_report_labels(report_language)

        def _nlabel(en: str, zh: str, ko: str) -> str:
            if report_language == "en":
                return en
            if report_language == "ko":
                return ko
            return zh

        reason_label = _nlabel("Rationale", "操作理由", "판단 근거")
        # "风险提示" / "技术面" are cross-module contract keys: share_image.py
        # substring-matches them to build the share-image poster. Keep them in
        # simplified Chinese; Discord text is normalized by
        # _to_taiwan_traditional() at send time.
        risk_warning_label = _nlabel("Risk Warning", "风险提示", "리스크 경고")
        technical_heading = _nlabel("Technicals", "技术面", "기술적 분석")
        ma_label = _nlabel("Moving Averages", "均線", "이동평균")
        volume_analysis_label = _nlabel("Volume", "量能", "거래량")
        news_heading = _nlabel("News Flow", "消息面", "뉴스 흐름")
        if getattr(config, 'report_renderer_enabled', False) and results:
            from src.services.report_renderer import render
            out = render(
                platform='markdown',
                results=results,
                report_date=report_date,
                summary_only=self._report_summary_only,
                extra_context={
                    **self._get_history_compare_context(results),
                    "report_language": report_language,
                },
            )
            if out:
                return out

        if report_date is None:
            report_date = _taipei_now().strftime('%Y-%m-%d')

        # 按評分排序（高分在前）
        sorted_results = sorted(results, key=lambda x: x.sentiment_score, reverse=True)

        buy_count, sell_count, hold_count = self._count_display_decisions(results, report_language)

        report_lines = [
            f"# 🎯 {report_date} {labels['dashboard_title']}",
            "",
            f"> {labels['analyzed_prefix']} **{len(results)}** {labels['stock_unit']} | "
            f"🟢{labels['buy_label']}:{buy_count} 🟡{labels['watch_label']}:{hold_count} 🔴{labels['sell_label']}:{sell_count}",
        ]
        self._append_market_status_line(report_lines, results, report_language)

        # === 新增：分析結果摘要 (Issue #112) ===
        if results:
            report_lines.extend([
                f"## 📊 {labels['summary_heading']}",
                "",
            ])
            for r in sorted_results:
                signal_text, signal_emoji, _ = self._get_signal_level(r)
                display_name = self._get_display_name(r, report_language)
                report_lines.append(
                    f"{signal_emoji} **{display_name}({r.code})**: "
                    f"{signal_text} | "
                    f"{labels['score_label']} {r.sentiment_score} | "
                    f"{localize_trend_prediction(r.trend_prediction, report_language)}"
                )
                if self._report_summary_only:
                    news_disclosure = self._empty_news_disclosure(r, report_language)
                    if news_disclosure:
                        report_lines.append(news_disclosure)
                    self._append_data_sources_line(report_lines, r, labels)
            report_lines.extend([
                "",
                "---",
                "",
            ])

        # 逐個股票的決策儀表盤（Issue #262: summary_only 時跳過詳情）
        if not self._report_summary_only:
            for result in sorted_results:
                signal_text, signal_emoji, signal_tag = self._get_signal_level(result)
                raw_dashboard = getattr(result, 'dashboard', None)
                dashboard = raw_dashboard if isinstance(raw_dashboard, dict) else {}

                # 股票名稱（優先使用 dashboard 或 result 中的名稱，轉義 *ST 等特殊字符）
                stock_name = self._get_display_name(result, report_language)

                report_lines.extend([
                    f"## {signal_emoji} {stock_name} ({result.code})",
                    "",
                ])
                # ========== 輿情與基本面概覽（放在最前面）==========
                intel = dashboard.get('intelligence') if isinstance(dashboard, dict) else None
                intel = intel if isinstance(intel, dict) else {}
                if intel:
                    report_lines.extend([
                        f"### 📰 {labels['info_heading']}",
                        "",
                    ])
                    # 輿情情緒總結
                    if intel.get('sentiment_summary'):
                        report_lines.append(f"**💭 {labels['sentiment_summary_label']}**: {intel['sentiment_summary']}")
                    # 業績預期
                    if intel.get('earnings_outlook'):
                        report_lines.append(f"**📊 {labels['earnings_outlook_label']}**: {intel['earnings_outlook']}")
                    # 風險警報（醒目顯示）
                    risk_alerts = intel.get('risk_alerts')
                    if isinstance(risk_alerts, list) and risk_alerts:
                        report_lines.append("")
                        report_lines.append(f"**🚨 {labels['risk_alerts_label']}**:")
                        for alert in risk_alerts:
                            report_lines.append(f"- {alert}")
                    # 利好催化
                    catalysts = intel.get('positive_catalysts')
                    if isinstance(catalysts, list) and catalysts:
                        report_lines.append("")
                        report_lines.append(f"**✨ {labels['positive_catalysts_label']}**:")
                        for cat in catalysts:
                            report_lines.append(f"- {cat}")
                    # 最新消息
                    if intel.get('latest_news'):
                        report_lines.append("")
                        report_lines.append(f"**📢 {labels['latest_news_label']}**: {intel['latest_news']}")
                    report_lines.append("")

                # ========== 核心結論 ==========
                core = dashboard.get('core_conclusion') if isinstance(dashboard, dict) else None
                core = core if isinstance(core, dict) else {}
                one_sentence = core.get('one_sentence', result.analysis_summary)
                time_sense = core.get('time_sensitivity', labels['default_time_sensitivity'])
                pos_advice = core.get('position_advice')
                pos_advice = pos_advice if isinstance(pos_advice, dict) else {}

                report_lines.extend([
                    f"### 📌 {labels['core_conclusion_heading']}",
                    "",
                    f"**{signal_emoji} {signal_text}** | {localize_trend_prediction(result.trend_prediction, report_language)}",
                    "",
                    f"> **{labels['one_sentence_label']}**: {one_sentence}",
                    "",
                    f"⏰ **{labels['time_sensitivity_label']}**: {time_sense}",
                    "",
                ])
                # 持股分類建議
                if pos_advice:
                    report_lines.extend([
                        f"| {labels['position_status_label']} | {labels['action_advice_label']} |",
                        "|---------|---------|",
                        f"| 🆕 **{labels['no_position_label']}** | {pos_advice.get('no_position', self._get_display_operation_advice(result, report_language))} |",
                        f"| 💼 **{labels['has_position_label']}** | {pos_advice.get('has_position', labels['continue_holding'])} |",
                        "",
                    ])

                self._append_market_snapshot(report_lines, result)

                # ========== 資料透視 ==========
                data_persp = dashboard.get('data_perspective') if isinstance(dashboard, dict) else None
                data_persp = data_persp if isinstance(data_persp, dict) else {}
                if data_persp:
                    trend_data = data_persp.get('trend_status')
                    trend_data = trend_data if isinstance(trend_data, dict) else {}
                    price_data = data_persp.get('price_position')
                    price_data = price_data if isinstance(price_data, dict) else {}
                    vol_data = data_persp.get('volume_analysis')
                    vol_data = vol_data if isinstance(vol_data, dict) else {}
                    chip_data = data_persp.get('chip_structure')
                    chip_data = chip_data if isinstance(chip_data, dict) else {}

                    report_lines.extend([
                        f"### 📊 {labels['data_perspective_heading']}",
                        "",
                    ])
                    # 趨勢狀態
                    if trend_data:
                        is_bullish = (
                            f"✅ {labels['yes_label']}"
                            if trend_data.get('is_bullish', False)
                            else f"❌ {labels['no_label']}"
                        )
                        report_lines.extend([
                            f"**{labels['ma_alignment_label']}**: {trend_data.get('ma_alignment', 'N/A')} | "
                            f"{labels['bullish_alignment_label']}: {is_bullish} | "
                            f"{labels['trend_strength_label']}: {trend_data.get('trend_score', 'N/A')}/100",
                            "",
                        ])
                    # 價格位置
                    if price_data:
                        bias_status = price_data.get('bias_status', 'N/A')
                        report_lines.extend([
                            f"| {labels['price_metrics_label']} | {labels['metric_value_label']} |",
                            "|---------|------|",
                            f"| {labels['current_price_label']} | {price_data.get('current_price', 'N/A')} |",
                            f"| {labels['ma5_label']} | {price_data.get('ma5', 'N/A')} |",
                            f"| {labels['ma10_label']} | {price_data.get('ma10', 'N/A')} |",
                            f"| {labels['ma20_label']} | {price_data.get('ma20', 'N/A')} |",
                            f"| {labels['bias_ma5_label']} | {price_data.get('bias_ma5', 'N/A')}% {bias_status} |",
                            f"| {labels['support_level_label']} | {price_data.get('support_level', 'N/A')} |",
                            f"| {labels['resistance_level_label']} | {price_data.get('resistance_level', 'N/A')} |",
                            "",
                        ])
                    # 量能分析
                    if vol_data:
                        report_lines.extend([
                            f"**{labels['volume_label']}**: {labels['volume_ratio_label']} {vol_data.get('volume_ratio', 'N/A')} ({vol_data.get('volume_status', '')}) | "
                            f"{labels['turnover_rate_label']} {vol_data.get('turnover_rate', 'N/A')}%",
                            f"💡 *{vol_data.get('volume_meaning', '')}*",
                            "",
                        ])
                    # 籌碼結構
                    if chip_data:
                        if is_chip_structure_unavailable(chip_data):
                            report_lines.extend([
                                f"**{labels['chip_label']}**: {get_chip_unavailable_reason(chip_data, report_language)}",
                                "",
                            ])
                        else:
                            chip_health = localize_chip_health(chip_data.get('chip_health', 'N/A'), report_language)
                            report_lines.extend([
                                f"**{labels['chip_label']}**: {chip_data.get('profit_ratio', 'N/A')} | {chip_data.get('avg_cost', 'N/A')} | "
                                f"{chip_data.get('concentration', 'N/A')} {chip_health}",
                                "",
                            ])
                    else:
                        chip_unavailable_reason = get_chip_unavailable_reason(data_persp, report_language)
                        if chip_unavailable_reason:
                            report_lines.extend([
                                f"**{labels['chip_label']}**: {chip_unavailable_reason}",
                                "",
                            ])

                self._append_phase_decision_block(report_lines, dashboard, labels)

                # ========== 作戰計劃 ==========
                battle = dashboard.get('battle_plan') if isinstance(dashboard, dict) else None
                battle = battle if isinstance(battle, dict) else {}
                if battle:
                    report_lines.extend([
                        f"### 🎯 {labels['battle_plan_heading']}",
                        "",
                    ])
                    # 狙擊點位
                    sniper = battle.get('sniper_points')
                    sniper = sniper if isinstance(sniper, dict) else {}
                    if sniper:
                        report_lines.extend([
                            f"**📍 {labels['action_points_heading']}**",
                            "",
                            f"| {labels['level_label']} | {labels['level_price_label']} |",
                            "|---------|------|",
                            f"| {labels['ideal_buy_label']} | {self._clean_sniper_value(sniper.get('ideal_buy', 'N/A'))} |",
                            f"| {labels['secondary_buy_label']} | {self._clean_sniper_value(sniper.get('secondary_buy', 'N/A'))} |",
                            f"| {labels['stop_loss_label']} | {self._clean_sniper_value(sniper.get('stop_loss', 'N/A'))} |",
                            f"| {labels['take_profit_label']} | {self._clean_sniper_value(sniper.get('take_profit', 'N/A'))} |",
                            "",
                        ])
                    # 部位策略
                    position = battle.get('position_strategy')
                    position = position if isinstance(position, dict) else {}
                    if position:
                        report_lines.extend([
                            f"**💰 {labels['suggested_position_label']}**: {clean_position_value(position.get('suggested_position'))}",
                            f"- {labels['entry_plan_label']}: {position.get('entry_plan', 'N/A')}",
                            f"- {labels['risk_control_label']}: {position.get('risk_control', 'N/A')}",
                            "",
                        ])
                    # 檢查清單（風險 / 缺失 / 透過 分組，風險置頂）
                    checklist = battle.get('action_checklist') if battle else None
                    if isinstance(checklist, list) and checklist:
                        report_lines.extend(build_checklist_markdown_lines(checklist, labels))

                # ========== 信號歸因分析 ==========
                signal_attr = dashboard.get('signal_attribution', {}) if dashboard else {}
                if signal_attribution_has_content(signal_attr):
                    report_lines.extend([
                        f"### 🧭 {labels['signal_attribution_heading']}",
                        "",
                    ])
                    weights_line = format_attribution_weights_line(
                        signal_attribution_weight_items(signal_attr), labels
                    )
                    if weights_line:
                        report_lines.extend([
                            f"**{labels['attribution_weights_label']}**: {weights_line}",
                            "",
                        ])

                    # 最強信號
                    if signal_attr.get('strongest_bullish_signal'):
                        report_lines.append(f"**🐂 {labels['strongest_bullish_signal_label']}**: {signal_attr['strongest_bullish_signal']}")
                    if signal_attr.get('strongest_bearish_signal'):
                        report_lines.append(f"**🐻 {labels['strongest_bearish_signal_label']}**: {signal_attr['strongest_bearish_signal']}")
                    report_lines.append("")

                # ========== 多策略綜合 ==========
                strategy_synthesis = normalize_strategy_synthesis_payload(
                    dashboard.get('strategy_synthesis') if dashboard else None
                )
                _append_strategy_synthesis_block(report_lines, strategy_synthesis, labels, report_language)

                # 財務摘要 / 股東回報 / 關聯板塊（資料缺失時自動隱藏對應小節）
                self._append_fundamental_blocks(report_lines, result)

                # 如果沒有 dashboard，顯示傳統格式
                if not dashboard:
                    # 操作理由
                    if result.buy_reason:
                        report_lines.extend([
                            f"**💡 {reason_label}**: {result.buy_reason}",
                            "",
                        ])
                    # 風險提示
                    if result.risk_warning:
                        report_lines.extend([
                            f"**⚠️ {risk_warning_label}**: {result.risk_warning}",
                            "",
                        ])
                    # 技術面分析
                    if result.ma_analysis or result.volume_analysis:
                        report_lines.extend([
                            f"### 📊 {technical_heading}",
                            "",
                        ])
                        if result.ma_analysis:
                            report_lines.append(f"**{ma_label}**: {result.ma_analysis}")
                        if result.volume_analysis:
                            report_lines.append(f"**{volume_analysis_label}**: {result.volume_analysis}")
                        report_lines.append("")
                    # 消息面
                    news_disclosure = self._empty_news_disclosure(result, report_language)
                    if result.news_summary or news_disclosure:
                        report_lines.append(f"### 📰 {news_heading}")
                        if news_disclosure:
                            report_lines.append(news_disclosure)
                        if result.news_summary:
                            report_lines.append(f"{result.news_summary}")
                        report_lines.append("")

                if self._append_data_sources_line(report_lines, result, labels):
                    report_lines.append("")

                report_lines.extend([
                    "---",
                    "",
                ])

        # 底部（去除免責聲明）
        report_lines.extend([
            "",
            f"*{labels['generated_at_label']}：{_taipei_now().strftime('%Y-%m-%d %H:%M:%S')}*",
        ])
        models = self._collect_models_used(results)
        if models:
            report_lines.append(f"*{labels['analysis_model_label']}：{', '.join(models)}*")

        return "\n".join(report_lines)

    def generate_wechat_dashboard(self, results: List[AnalysisResult]) -> str:
        """
        生成企業微信決策儀表盤精簡版（控制在4000字符內）

        只保留核心結論和狙擊點位

        Args:
            results: 分析結果列表

        Returns:
            精簡版決策儀表盤
        """
        config = get_config()
        report_language = self._get_report_language(results)
        labels = get_report_labels(report_language)
        if getattr(config, 'report_renderer_enabled', False) and results:
            from src.services.report_renderer import render
            out = render(
                platform='wechat',
                results=results,
                report_date=_taipei_now().strftime('%Y-%m-%d'),
                summary_only=self._report_summary_only,
                extra_context={"report_language": report_language},
            )
            if out:
                return out

        report_date = _taipei_now().strftime('%Y-%m-%d')

        # 按評分排序
        sorted_results = sorted(results, key=lambda x: x.sentiment_score, reverse=True)

        buy_count, sell_count, hold_count = self._count_display_decisions(results, report_language)

        lines = [
            f"## 🎯 {report_date} {labels['dashboard_title']}",
            "",
            f"> {len(results)} {labels['stock_unit']} | "
            f"🟢{labels['buy_label']}:{buy_count} 🟡{labels['watch_label']}:{hold_count} 🔴{labels['sell_label']}:{sell_count}",
        ]
        self._append_market_status_line(lines, results, report_language)

        # Issue #262: summary_only 時僅輸出摘要列表
        if self._report_summary_only:
            lines.append(f"**📊 {labels['summary_heading']}**")
            lines.append("")
            for r in sorted_results:
                signal_text, signal_emoji, _ = self._get_signal_level(r)
                stock_name = self._get_display_name(r, report_language)
                lines.append(
                    f"{signal_emoji} **{stock_name}({r.code})**: "
                    f"{signal_text} | "
                    f"{labels['score_label']} {r.sentiment_score} | "
                    f"{localize_trend_prediction(r.trend_prediction, report_language)}"
                )
                news_disclosure = self._empty_news_disclosure(r, report_language)
                if news_disclosure:
                    lines.append(news_disclosure)
        else:
            for result in sorted_results:
                signal_text, signal_emoji, _ = self._get_signal_level(result)
                dashboard = self._as_dict(getattr(result, 'dashboard', None))
                core = self._as_dict(dashboard.get('core_conclusion'))
                battle = self._as_dict(dashboard.get('battle_plan'))
                intel = self._as_dict(dashboard.get('intelligence'))

                # 股票名稱
                stock_name = self._get_display_name(result, report_language)

                # 標題行：信號等級 + 股票名稱
                lines.append(f"### {signal_emoji} **{signal_text}** | {stock_name}({result.code})")
                lines.append("")

                # 核心決策（一句話）
                raw_one_sentence = core.get('one_sentence', result.analysis_summary) if core else result.analysis_summary
                one_sentence = str(raw_one_sentence) if raw_one_sentence else ""
                if one_sentence:
                    lines.append(f"📌 **{one_sentence[:80]}**")
                    lines.append("")
                # 重要資訊區（輿情+基本面）
                info_lines = []

                # 新聞零命中時必須披露，否則企業微信這一路會靜默省略
                news_disclosure = self._empty_news_disclosure(result, report_language)
                if news_disclosure:
                    info_lines.append(news_disclosure)

                # 業績預期
                if intel.get('earnings_outlook'):
                    outlook = str(intel['earnings_outlook'])[:60]
                    info_lines.append(f"📊 {labels['earnings_outlook_label']}: {outlook}")
                if intel.get('sentiment_summary'):
                    sentiment = str(intel['sentiment_summary'])[:50]
                    info_lines.append(f"💭 {labels['sentiment_summary_label']}: {sentiment}")
                if info_lines:
                    lines.extend(info_lines)
                    lines.append("")

                # 風險警報（最重要，醒目顯示）
                risks = self._as_list(intel.get('risk_alerts'))
                if risks:
                    lines.append(f"🚨 **{labels['risk_alerts_label']}**:")
                    for risk in risks[:2]:  # 最多顯示2條
                        risk_str = str(risk)
                        risk_text = risk_str[:50] + "..." if len(risk_str) > 50 else risk_str
                        lines.append(f"   • {risk_text}")
                    lines.append("")

                # 利好催化
                catalysts = self._as_list(intel.get('positive_catalysts'))
                if catalysts:
                    lines.append(f"✨ **{labels['positive_catalysts_label']}**:")
                    for cat in catalysts[:2]:  # 最多顯示2條
                        cat_str = str(cat)
                        cat_text = cat_str[:50] + "..." if len(cat_str) > 50 else cat_str
                        lines.append(f"   • {cat_text}")
                    lines.append("")

                # 狙擊點位
                sniper = self._as_dict(battle.get('sniper_points'))
                if sniper:
                    ideal_buy, stop_loss, take_profit = (
                        value if value != 'N/A' else ''
                        for value in (
                            clean_sniper_value(sniper.get('ideal_buy')),
                            clean_sniper_value(sniper.get('stop_loss')),
                            clean_sniper_value(sniper.get('take_profit')),
                        )
                    )
                    points = []
                    if ideal_buy:
                        points.append(f"🎯{labels['ideal_buy_label']}:{ideal_buy[:15]}")
                    if stop_loss:
                        points.append(f"🛑{labels['stop_loss_label']}:{stop_loss[:15]}")
                    if take_profit:
                        points.append(f"🎊{labels['take_profit_label']}:{take_profit[:15]}")
                    if points:
                        lines.append(" | ".join(points))
                        lines.append("")

                # 持股建議
                pos_advice = self._as_dict(core.get('position_advice'))
                if pos_advice:
                    no_pos = str(pos_advice.get('no_position', ''))
                    has_pos = str(pos_advice.get('has_position', ''))
                    if no_pos:
                        lines.append(f"🆕 {labels['no_position_label']}: {no_pos[:50]}")
                    if has_pos:
                        lines.append(f"💼 {labels['has_position_label']}: {has_pos[:50]}")
                    lines.append("")

                # 多策略綜合
                strategy_synthesis = normalize_strategy_synthesis_payload(
                    dashboard.get('strategy_synthesis') if dashboard else None
                )
                if strategy_synthesis:
                    lines.append(
                        f"🧩 **{labels['strategy_synthesis_heading']}**: "
                        f"{localize_strategy_signal(strategy_synthesis.get('final_signal', 'N/A'), report_language)} | "
                        f"{labels['strategy_consensus_level_label']} "
                        f"{localize_consensus_level(strategy_synthesis.get('consensus_level', 'N/A'), report_language)} | "
                        f"{labels['strategy_conflict_label']} "
                        f"{localize_conflict_severity(strategy_synthesis.get('conflict_severity', 'none'), report_language)}"
                        f"({strategy_synthesis.get('conflict_count', 0)})"
                    )
                    invalid_count = strategy_invalid_opinion_count(strategy_synthesis)
                    if invalid_count:
                        lines.append(
                            labels.get(
                                'strategy_invalid_opinions_label', ''
                            ).format(count=invalid_count)
                        )
                    summary = localize_strategy_synthesis_summary(strategy_synthesis, report_language)
                    if summary:
                        lines.append(summary[:80])
                    lines.append("")

                # 檢查清單簡化版
                checklist = self._as_list(battle.get('action_checklist'))
                if checklist:
                    # 只顯示風險 / 缺失項（已去除"檢查項N："編號，風險置頂）
                    failed_checks = flagged_checklist_items(checklist)
                    if failed_checks:
                        lines.append(f"**{labels['failed_checks_heading']}**:")
                        for check in failed_checks[:3]:
                            lines.append(f"   {check[:40]}")
                        lines.append("")

                lines.append("---")
                lines.append("")

        # 底部
        lines.append(f"*{labels['report_time_label']}: {_taipei_now().strftime('%H:%M')}*")
        models = self._collect_models_used(results)
        if models:
            lines.append(f"*{labels['analysis_model_label']}: {', '.join(models)}*")

        content = "\n".join(lines)

        return content

    def generate_wechat_summary(self, results: List[AnalysisResult]) -> str:
        """
        生成企業微信精簡版日報（控制在4000字符內）

        Args:
            results: 分析結果列表

        Returns:
            精簡版 Markdown 內容
        """
        report_date = _taipei_now().strftime('%Y-%m-%d')
        report_language = self._get_report_language(results)
        labels = get_report_labels(report_language)

        # 按評分排序
        sorted_results = sorted(results, key=lambda x: x.sentiment_score, reverse=True)

        buy_count, sell_count, hold_count = self._count_display_decisions(results, report_language)
        avg_score = sum(r.sentiment_score for r in results) / len(results) if results else 0

        lines = [
            f"## 📅 {report_date} {labels['report_title']}",
            "",
            f"> {labels['analyzed_prefix']} **{len(results)}** {labels['stock_unit_compact']} | "
            f"🟢{labels['buy_label']}:{buy_count} 🟡{labels['watch_label']}:{hold_count} 🔴{labels['sell_label']}:{sell_count} | "
            f"{labels['avg_score_label']}:{avg_score:.0f}",
        ]
        self._append_market_status_line(lines, results, report_language)

        # 每隻股票精簡資訊（控制長度）
        for result in sorted_results:
            signal_text, emoji, _ = self._get_signal_level(result)

            # 核心資訊行
            lines.append(f"### {emoji} {self._get_display_name(result, report_language)}({result.code})")
            lines.append(
                f"**{signal_text}** | "
                f"{labels['score_label']}:{result.sentiment_score} | "
                f"{localize_trend_prediction(result.trend_prediction, report_language)}"
            )
            news_disclosure = self._empty_news_disclosure(result, report_language)
            if news_disclosure:
                lines.append(news_disclosure)

            # 操作理由（截斷）
            if hasattr(result, 'buy_reason') and result.buy_reason:
                buy_reason_str = str(result.buy_reason)
                reason = buy_reason_str[:80] + "..." if len(buy_reason_str) > 80 else buy_reason_str
                lines.append(f"💡 {reason}")

            # 核心看點
            if hasattr(result, 'key_points') and result.key_points:
                key_points_str = str(result.key_points)
                points = key_points_str[:60] + "..." if len(key_points_str) > 60 else key_points_str
                lines.append(f"🎯 {points}")

            # 風險提示（截斷）
            if hasattr(result, 'risk_warning') and result.risk_warning:
                risk_warning_str = str(result.risk_warning)
                risk = risk_warning_str[:50] + "..." if len(risk_warning_str) > 50 else risk_warning_str
                lines.append(f"⚠️ {risk}")

            lines.append("")

        # 底部（模型行在 --- 之前，Issue #528）
        models = self._collect_models_used(results)
        if models:
            lines.append(f"*{labels['analysis_model_label']}: {', '.join(models)}*")
        lines.extend([
            "---",
            f"*{labels['not_investment_advice']}*",
            f"*{labels['details_report_hint']} reports/report_{report_date.replace('-', '')}.md*"
        ])

        content = "\n".join(lines)

        return content

    def generate_brief_report(
        self,
        results: List[AnalysisResult],
        report_date: Optional[str] = None,
    ) -> str:
        """
        Generate brief report (3-5 sentences per stock) for mobile/push.

        Args:
            results: Analysis results list (use [result] for single stock).
            report_date: Report date (default: today).

        Returns:
            Brief markdown content.
        """
        if report_date is None:
            report_date = _taipei_now().strftime('%Y-%m-%d')
        report_language = self._get_report_language(results)
        labels = get_report_labels(report_language)
        config = get_config()
        if getattr(config, 'report_renderer_enabled', False) and results:
            from src.services.report_renderer import render
            out = render(
                platform='brief',
                results=results,
                report_date=report_date,
                summary_only=False,
                extra_context={"report_language": report_language},
            )
            if out:
                return out
        # Fallback: brief summary from dashboard report
        if not results:
            return f"# {report_date} {labels['brief_title']}\n\n{labels['no_results']}"
        sorted_results = sorted(results, key=lambda x: x.sentiment_score, reverse=True)
        buy_count, sell_count, hold_count = self._count_display_decisions(results, report_language)
        lines = [
            f"# {report_date} {labels['brief_title']}",
            "",
            f"> {len(results)} {labels['stock_unit_compact']} | 🟢{buy_count} 🟡{hold_count} 🔴{sell_count}",
        ]
        self._append_market_status_line(lines, results, report_language)
        for r in sorted_results:
            signal_text, emoji, _ = self._get_signal_level(r)
            name = self._get_display_name(r, report_language)
            dash = self._as_dict(getattr(r, 'dashboard', None))
            core = self._as_dict(dash.get('core_conclusion'))
            one = str(core.get('one_sentence') or r.analysis_summary or '')[:60]
            lines.append(
                f"**{name}({r.code})** {emoji} "
                f"{signal_text} | "
                f"{labels['score_label']} {r.sentiment_score} | {one}"
            )
            news_disclosure = self._empty_news_disclosure(r, report_language)
            if news_disclosure:
                lines.append(news_disclosure)
            if self._append_data_sources_line(lines, r, labels):
                lines.append("")
        lines.append("")
        lines.append(f"*{_taipei_now().strftime('%Y-%m-%d %H:%M:%S')}*")
        models = self._collect_models_used(results)
        if models:
            lines.append(f"*{labels['analysis_model_label']}: {', '.join(models)}*")
        return "\n".join(lines)

    def generate_single_stock_report(self, result: AnalysisResult) -> str:
        """
        生成單隻股票的分析報告（用於單股推送模式 #55）

        格式精簡但資訊完整，適合每分析完一隻股票立即推送

        Args:
            result: 單隻股票的分析結果

        Returns:
            Markdown 格式的單股報告
        """
        report_date = _taipei_now().strftime('%Y-%m-%d %H:%M')
        report_language = self._get_report_language(result)
        labels = get_report_labels(report_language)
        signal_text, signal_emoji, _ = self._get_signal_level(result)
        dashboard = self._as_dict(getattr(result, 'dashboard', None))
        core = self._as_dict(dashboard.get('core_conclusion'))
        battle = self._as_dict(dashboard.get('battle_plan'))
        intel = self._as_dict(dashboard.get('intelligence'))

        # 股票名稱（轉義 *ST 等特殊字符）
        stock_name = self._get_display_name(result, report_language)

        lines = [
            f"## {signal_emoji} {stock_name} ({result.code})",
            "",
            f"> {report_date} | {labels['score_label']}: **{result.sentiment_score}** | {localize_trend_prediction(result.trend_prediction, report_language)}",
            "",
        ]

        excerpt = self._public_phase_pack_excerpt(result, report_language)
        if excerpt:
            lines.extend([excerpt, ""])

        self._append_market_snapshot(lines, result)

        # 核心決策（一句話）
        raw_one_sentence = core.get('one_sentence', result.analysis_summary) if core else result.analysis_summary
        one_sentence = str(raw_one_sentence) if raw_one_sentence else ""
        if one_sentence:
            lines.extend([
                f"### 📌 {labels['core_conclusion_heading']}",
                "",
                f"**{signal_text}**: {one_sentence}",
                "",
            ])

        # 重要資訊（輿情+基本面）
        info_added = False
        news_disclosure = self._empty_news_disclosure(result, report_language)
        if news_disclosure:
            lines.append(f"### 📰 {labels['info_heading']}")
            lines.append("")
            lines.append(news_disclosure)
            info_added = True
        if intel:
            if intel.get('earnings_outlook'):
                if not info_added:
                    lines.append(f"### 📰 {labels['info_heading']}")
                    lines.append("")
                    info_added = True
                lines.append(f"📊 **{labels['earnings_outlook_label']}**: {str(intel['earnings_outlook'])[:100]}")

            if intel.get('sentiment_summary'):
                if not info_added:
                    lines.append(f"### 📰 {labels['info_heading']}")
                    lines.append("")
                    info_added = True
                lines.append(f"💭 **{labels['sentiment_summary_label']}**: {str(intel['sentiment_summary'])[:80]}")

            # 風險警報
            risks = self._as_list(intel.get('risk_alerts'))
            if risks:
                if not info_added:
                    lines.append(f"### 📰 {labels['info_heading']}")
                    lines.append("")
                    info_added = True
                lines.append("")
                lines.append(f"🚨 **{labels['risk_alerts_label']}**:")
                for risk in risks[:3]:
                    lines.append(f"- {str(risk)[:60]}")

            # 利好催化
            catalysts = self._as_list(intel.get('positive_catalysts'))
            if catalysts:
                lines.append("")
                lines.append(f"✨ **{labels['positive_catalysts_label']}**:")
                for cat in catalysts[:3]:
                    lines.append(f"- {str(cat)[:60]}")

        if info_added:
            lines.append("")

        # 狙擊點位
        sniper = self._as_dict(battle.get('sniper_points'))
        if sniper:
            lines.extend([
                f"### 🎯 {labels['action_points_heading']}",
                "",
                f"| {labels['ideal_buy_label']} | {labels['stop_loss_label']} | {labels['take_profit_label']} |",
                "|------|------|------|",
            ])
            ideal_buy = clean_sniper_value(sniper.get('ideal_buy'))
            stop_loss = clean_sniper_value(sniper.get('stop_loss'))
            take_profit = clean_sniper_value(sniper.get('take_profit'))
            lines.append(f"| {ideal_buy} | {stop_loss} | {take_profit} |")
            lines.append("")

        # ========== 信號歸因分析 ==========
        signal_attr = self._as_dict(dashboard.get('signal_attribution'))
        if signal_attribution_has_content(signal_attr):
            lines.extend([
                f"### 🧭 {labels.get('signal_attribution_heading', '信號歸因分析')}",
                "",
            ])
            # 歸因權重（單行緊湊展示）
            weights_line = format_attribution_weights_line(
                signal_attribution_weight_items(signal_attr), labels
            )
            if weights_line:
                lines.extend([
                    f"**{labels.get('attribution_weights_label', '歸因權重')}**: {weights_line}",
                    "",
                ])

            # 最強信號
            bullish = signal_attr.get('strongest_bullish_signal')
            bearish = signal_attr.get('strongest_bearish_signal')
            if bullish:
                lines.append(f"**🐂 {labels.get('strongest_bullish_signal_label', '最強看多信號')}**: {bullish}")
            if bearish:
                lines.append(f"**🐻 {labels.get('strongest_bearish_signal_label', '最強看空信號')}**: {bearish}")
            lines.append("")

        # 持股建議
        pos_advice = self._as_dict(core.get('position_advice'))
        if pos_advice:
            lines.extend([
                f"### 💼 {labels['position_advice_heading']}",
                "",
                f"- 🆕 **{labels['no_position_label']}**: {pos_advice.get('no_position', self._get_display_operation_advice(result, report_language))}",
                f"- 💼 **{labels['has_position_label']}**: {pos_advice.get('has_position', labels['continue_holding'])}",
                "",
            ])

        # 財務摘要 / 股東回報 / 關聯板塊（資料缺失時自動隱藏對應小節）
        self._append_fundamental_blocks(lines, result)

        lines.append("---")
        if self._should_show_llm_model():
            model_used = normalize_model_used(getattr(result, "model_used", None))
            if model_used:
                lines.append(f"*{labels['analysis_model_label']}: {model_used}*")
        lines.append(f"*{labels['not_investment_advice']}*")

        return "\n".join(lines)

    # Display name mapping for realtime data sources
    _SOURCE_DISPLAY_NAMES = {
        "tencent": {"zh": "騰訊財經", "en": "Tencent Finance"},
        "akshare_em": {"zh": "東方財富", "en": "Eastmoney"},
        "akshare_sina": {"zh": "新浪財經", "en": "Sina Finance"},
        "akshare_qq": {"zh": "騰訊財經", "en": "Tencent Finance"},
        "efinance": {"zh": "東方財富(efinance)", "en": "Eastmoney (efinance)"},
        "tushare": {"zh": "Tushare Pro", "en": "Tushare Pro"},
        "sina": {"zh": "新浪財經", "en": "Sina Finance"},
        "stooq": {"zh": "Stooq", "en": "Stooq"},
        "longbridge": {"zh": "長橋", "en": "Longbridge"},
        "fallback": {"zh": "降級兜底", "en": "Fallback"},
    }

    def _get_source_display_name(self, source: Any, language: Optional[str]) -> str:
        raw_source = str(source or "N/A")
        mapping = self._SOURCE_DISPLAY_NAMES.get(raw_source)
        if not mapping:
            return raw_source
        return mapping.get(normalize_report_language(language), mapping.get("en", raw_source))

    def _append_market_snapshot(self, lines: List[str], result: AnalysisResult) -> None:
        snapshot = getattr(result, 'market_snapshot', None)
        if not isinstance(snapshot, dict) or not snapshot:
            return

        report_language = self._get_report_language(result)
        labels = get_report_labels(report_language)

        lines.extend([
            f"### 📈 {labels['market_snapshot_heading']}",
            "",
            f"| {labels['close_label']} | {labels['prev_close_label']} | {labels['open_label']} | {labels['high_label']} | {labels['low_label']} | {labels['change_pct_label']} | {labels['change_amount_label']} | {labels['amplitude_label']} | {labels['volume_label']} | {labels['amount_label']} |",
            "|------|------|------|------|------|-------|-------|------|--------|--------|",
            f"| {snapshot.get('close', 'N/A')} | {snapshot.get('prev_close', 'N/A')} | "
            f"{snapshot.get('open', 'N/A')} | {snapshot.get('high', 'N/A')} | "
            f"{snapshot.get('low', 'N/A')} | {snapshot.get('pct_chg', 'N/A')} | "
            f"{snapshot.get('change_amount', 'N/A')} | {snapshot.get('amplitude', 'N/A')} | "
            f"{snapshot.get('volume', 'N/A')} | {snapshot.get('amount', 'N/A')} |",
        ])

        if "price" in snapshot:
            display_source = self._get_source_display_name(snapshot.get('source', 'N/A'), report_language)
            lines.extend([
                "",
                f"| {labels['current_price_label']} | {labels['volume_ratio_label']} | {labels['turnover_rate_label']} | {labels['source_label']} |",
                "|-------|------|--------|----------|",
                f"| {snapshot.get('price', 'N/A')} | {snapshot.get('volume_ratio', 'N/A')} | "
                f"{snapshot.get('turnover_rate', 'N/A')} | {display_source} |",
            ])

        lines.append("")

    _CURRENCY_SUFFIX = {
        "AUD": "澳元",
        "NZD": "新西蘭元",
        "USD": "美元",
        "HKD": "港元",
        "JPY": "日元",
        "KRW": "韓元",
        "CNY": "元",
        "RMB": "元",
        "CNH": "元",
        "TWD": "新臺幣",  # 台股 (TWSE/TPEx) 以新臺幣計價，避免與 A 股「元」(人民幣) 混淆
    }

    @classmethod
    def _format_amount_cn(cls, value: Any, currency: Optional[str] = None) -> str:
        """Format absolute amounts in 億/萬 + currency suffix; returns N/A on non-numeric.

        ``currency`` accepts ``USD``/``HKD``/``CNY``; unknown values fall back to 元.
        """
        try:
            amount = float(value)
        except (TypeError, ValueError):
            return "N/A"
        if amount != amount:  # NaN
            return "N/A"
        sign = "-" if amount < 0 else ""
        abs_amount = abs(amount)
        suffix = cls._CURRENCY_SUFFIX.get((currency or "").upper(), "元")
        # Compare the rounded figure too, so 99_999_999 reads 1.00 億 rather than 10000.00 萬.
        if abs_amount >= 1e8 or round(abs_amount / 1e4, 2) >= 1e4:
            return f"{sign}{abs_amount / 1e8:.2f} 億{suffix}"
        if abs_amount >= 1e4 or round(abs_amount) >= 1e4:
            return f"{sign}{abs_amount / 1e4:.2f} 萬{suffix}"
        return f"{sign}{abs_amount:.0f} {suffix}"

    @staticmethod
    def _format_percent(value: Any) -> str:
        try:
            return f"{float(value):.2f}%"
        except (TypeError, ValueError):
            return "N/A"

    @classmethod
    def _format_per_share(cls, value: Any, currency: Optional[str] = None) -> str:
        try:
            amount = float(value)
        except (TypeError, ValueError):
            return "N/A"
        if amount != amount:  # NaN
            return "N/A"
        suffix = cls._CURRENCY_SUFFIX.get((currency or "").upper(), "元")
        return f"{amount:.4f} {suffix}"

    @staticmethod
    def _format_text(value: Any) -> str:
        if value is None:
            return "N/A"
        text = str(value).strip()
        return text if text else "N/A"

    def _get_fundamental_blocks(self, result: AnalysisResult) -> Dict[str, Any]:
        """Extract financial_report / dividend / belong_boards / board rankings.

        Falls back to empty containers when fundamental_context is missing or partial,
        so callers can rely on dict shape without re-checking types.
        """
        ctx = getattr(result, "fundamental_context", None)
        if not isinstance(ctx, dict):
            return {
                "financial_report": {},
                "growth": {},
                "dividend": {},
                "belong_boards": [],
                "sector_top": [],
                "sector_bottom": [],
                "concept_top": [],
                "concept_bottom": [],
                "institution": {},
                "institution_status": None,
            }

        earnings_block = ctx.get("earnings") if isinstance(ctx.get("earnings"), dict) else {}
        earnings_data = earnings_block.get("data") if isinstance(earnings_block.get("data"), dict) else {}
        financial_report = earnings_data.get("financial_report") if isinstance(earnings_data.get("financial_report"), dict) else {}
        dividend = earnings_data.get("dividend") if isinstance(earnings_data.get("dividend"), dict) else {}

        growth_block = ctx.get("growth") if isinstance(ctx.get("growth"), dict) else {}
        growth_data = growth_block.get("data") if isinstance(growth_block.get("data"), dict) else {}

        boards_block = ctx.get("boards") if isinstance(ctx.get("boards"), dict) else {}
        boards_data = boards_block.get("data") if isinstance(boards_block.get("data"), dict) else {}
        sector_top = boards_data.get("top") if isinstance(boards_data.get("top"), list) else []
        sector_bottom = boards_data.get("bottom") if isinstance(boards_data.get("bottom"), list) else []
        concept_block = ctx.get("concept_boards") if isinstance(ctx.get("concept_boards"), dict) else {}
        if not concept_block and isinstance(ctx.get("concepts"), dict):
            concept_block = ctx.get("concepts")
        if not concept_block and isinstance(ctx.get("concept_rankings"), dict):
            concept_block = ctx.get("concept_rankings")
        concept_data = concept_block.get("data") if isinstance(concept_block.get("data"), dict) else concept_block
        if not isinstance(concept_data, dict):
            concept_data = {}
        concept_top = concept_data.get("top") if isinstance(concept_data.get("top"), list) else []
        concept_bottom = concept_data.get("bottom") if isinstance(concept_data.get("bottom"), list) else []

        belong_boards = ctx.get("belong_boards") if isinstance(ctx.get("belong_boards"), list) else []

        # 三大法人 (institutional flows) — tw-only; other markets keep status='not_supported'
        # and an empty data dict, so this block only renders for a Taiwan stock with data.
        institution_block = ctx.get("institution") if isinstance(ctx.get("institution"), dict) else {}
        institution_data = institution_block.get("data") if isinstance(institution_block.get("data"), dict) else {}

        return {
            "financial_report": financial_report,
            "growth": growth_data,
            "dividend": dividend,
            "belong_boards": belong_boards,
            "sector_top": sector_top,
            "sector_bottom": sector_bottom,
            "concept_top": concept_top,
            "concept_bottom": concept_bottom,
            "institution": institution_data,
            "institution_status": institution_block.get("status"),
        }

    def _append_fundamental_blocks(self, lines: List[str], result: AnalysisResult) -> None:
        """Append 財務摘要 / 股東回報 / 關聯板塊 markdown blocks.

        Each block is only rendered when at least one cell has data; this keeps
        the email compact when the fundamental pipeline returned partial/failed
        results (e.g. HK/US markets, ETF, or AkShare outages).
        """
        blocks = self._get_fundamental_blocks(result)
        report_language = self._get_report_language(result)
        labels = get_report_labels(report_language)

        self._append_financial_summary(lines, blocks, labels)
        self._append_shareholder_return(lines, blocks, labels)
        self._append_institutional_flow(lines, blocks, labels)
        self._append_related_boards(lines, blocks, labels)

    def _append_financial_summary(
        self,
        lines: List[str],
        blocks: Dict[str, Any],
        labels: Dict[str, str],
    ) -> None:
        report = blocks.get("financial_report") or {}
        growth = blocks.get("growth") or {}
        currency = report.get("currency") if isinstance(report.get("currency"), str) else None
        cells = {
            "report_date": self._format_text(report.get("report_date")),
            "revenue": self._format_amount_cn(report.get("revenue"), currency),
            "net_profit": self._format_amount_cn(report.get("net_profit_parent"), currency),
            "operating_cash_flow": self._format_amount_cn(report.get("operating_cash_flow"), currency),
            "roe": self._format_percent(report.get("roe") if report.get("roe") is not None else growth.get("roe")),
            "revenue_yoy": self._format_percent(growth.get("revenue_yoy")),
            "net_profit_yoy": self._format_percent(growth.get("net_profit_yoy")),
            "gross_margin": self._format_percent(growth.get("gross_margin")),
        }
        if all(v == "N/A" for v in cells.values()):
            return

        lines.extend([
            f"### 💼 {labels['financial_summary_heading']}",
            "",
            (
                f"| {labels['report_date_label']} | {labels['revenue_label']} | "
                f"{labels['net_profit_label']} | {labels['operating_cash_flow_label']} | "
                f"{labels['roe_label']} | {labels['revenue_yoy_label']} | "
                f"{labels['net_profit_yoy_label']} | {labels['gross_margin_label']} |"
            ),
            # 報告期居中，金額/比例右對齊 — 與現有市場快照風格保持一致
            "|:------:|-------:|-------:|-------:|------:|------:|------:|------:|",
            (
                f"| {cells['report_date']} | {cells['revenue']} | {cells['net_profit']} | "
                f"{cells['operating_cash_flow']} | {cells['roe']} | {cells['revenue_yoy']} | "
                f"{cells['net_profit_yoy']} | {cells['gross_margin']} |"
            ),
            "",
        ])

    def _append_shareholder_return(
        self,
        lines: List[str],
        blocks: Dict[str, Any],
        labels: Dict[str, str],
    ) -> None:
        dividend = blocks.get("dividend") or {}
        report = blocks.get("financial_report") or {}
        # Dividends are paid in the trading currency (yfinance `info.currency`)
        # which can differ from the financial-statement currency (e.g. HK ADRs
        # often report `financialCurrency=CNY` but pay dividends in HKD).
        dividend_currency = dividend.get("currency") if isinstance(dividend.get("currency"), str) else None
        if not dividend_currency:
            dividend_currency = report.get("currency") if isinstance(report.get("currency"), str) else None
        events = dividend.get("events") if isinstance(dividend.get("events"), list) else []
        latest_event = events[0] if events else {}
        if not isinstance(latest_event, dict):
            latest_event = {}

        ttm_event_count = dividend.get("ttm_event_count")
        cells = {
            "ttm_cash": self._format_per_share(dividend.get("ttm_cash_dividend_per_share"), dividend_currency),
            "ttm_count": str(ttm_event_count) if isinstance(ttm_event_count, int) else "N/A",
            "ttm_yield": self._format_percent(dividend.get("ttm_dividend_yield_pct")),
            "latest_ex": self._format_text(latest_event.get("ex_dividend_date") or latest_event.get("event_date")),
        }
        if all(v == "N/A" for v in cells.values()):
            return

        lines.extend([
            f"### 💵 {labels['shareholder_return_heading']}",
            "",
            (
                f"| {labels['ttm_cash_dividend_label']} | {labels['ttm_event_count_label']} | "
                f"{labels['ttm_dividend_yield_label']} | {labels['latest_ex_dividend_label']} |"
            ),
            "|---------------------:|----------:|--------:|:--------:|",
            (
                f"| {cells['ttm_cash']} | {cells['ttm_count']} | "
                f"{cells['ttm_yield']} | {cells['latest_ex']} |"
            ),
            "",
        ])

    @classmethod
    def _format_net_shares(cls, value: Any) -> str:
        """Format an institutional net buy/sell in 萬股/億股, signed (+ = net buy).

        Thresholds: abs >= 1e8 -> 億股, >= 1e4 -> 萬股, else 股. A value whose rounded
        figure reaches the next unit also moves up (99_999_999 -> 1.00 億股, 9_999.6 ->
        1.00 萬股). None/NaN/non-numeric -> N/A.
        """
        try:
            amount = float(value)
        except (TypeError, ValueError):
            return "N/A"
        if amount != amount:  # NaN
            return "N/A"
        sign = "+" if amount > 0 else ("-" if amount < 0 else "")
        a = abs(amount)
        # Compare the rounded figure too, so 99_999_999 reads 1.00 億股 rather than 10000.00 萬股.
        if a >= 1e8 or round(a / 1e4, 2) >= 1e4:
            return f"{sign}{a / 1e8:.2f} 億股"
        if a >= 1e4 or round(a) >= 1e4:
            return f"{sign}{a / 1e4:.2f} 萬股"
        return f"{sign}{a:.0f} 股"

    def _append_institutional_flow(
        self,
        lines: List[str],
        blocks: Dict[str, Any],
        labels: Dict[str, str],
    ) -> None:
        """Append the 三大法人 (institutional flows) table — tw-only.

        Renders only when the institution block reached status='ok' (a Taiwan stock
        whose TWSE T86 / TPEx fetch succeeded); every other market keeps
        status='not_supported' and is skipped, so this is strictly additive.
        """
        if blocks.get("institution_status") != "ok":
            return
        inst = blocks.get("institution") or {}
        cells = {
            "foreign": self._format_net_shares(inst.get("foreign_net")),
            "trust": self._format_net_shares(inst.get("trust_net")),
            "dealer": self._format_net_shares(inst.get("dealer_net")),
            "total": self._format_net_shares(inst.get("total_net")),
        }
        if all(v == "N/A" for v in cells.values()):
            return
        date = self._format_text(inst.get("date"))
        source = self._format_text(inst.get("source"))
        lines.extend([
            f"### 📊 {labels['institutional_flow_heading']}（{date} · {source}）",
            "",
            f"> {labels['institutional_flow_note']}",
            "",
            (
                f"| {labels['inst_foreign_label']} | {labels['inst_trust_label']} | "
                f"{labels['inst_dealer_label']} | {labels['inst_total_label']} |"
            ),
            "|-----:|-----:|------:|------------:|",
            f"| {cells['foreign']} | {cells['trust']} | {cells['dealer']} | {cells['total']} |",
            "",
        ])

    def _append_related_boards(
        self,
        lines: List[str],
        blocks: Dict[str, Any],
        labels: Dict[str, str],
    ) -> None:
        belong_boards = blocks.get("belong_boards") or []
        if not belong_boards:
            return

        sector_signals: Dict[str, Tuple[str, float]] = {}
        concept_signals: Dict[str, Tuple[str, float]] = {}

        def add_signals(target: Dict[str, Tuple[str, float]], rows: Any, label: str) -> None:
            for item in rows or []:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                if not name or name in target:
                    continue
                change_pct = _safe_float(item.get("change_pct"))
                if change_pct is not None:
                    target[name] = (label, change_pct)

        add_signals(sector_signals, blocks.get("sector_top"), labels["leading_board_label"])
        add_signals(sector_signals, blocks.get("sector_bottom"), labels["lagging_board_label"])
        add_signals(concept_signals, blocks.get("concept_top"), labels["leading_board_label"])
        add_signals(concept_signals, blocks.get("concept_bottom"), labels["lagging_board_label"])

        def resolve_board_type(name: str, board_type: str) -> str:
            normalized_type = board_type.strip().lower()
            sector_signal = sector_signals.get(name)
            concept_signal = concept_signals.get(name)
            if concept_signal and not sector_signal:
                return "concept"
            if sector_signal and not concept_signal:
                return "sector"

            normalized_name = name.strip().lower()
            if any(marker in normalized_name for marker in ("概念", "题材", "concept", "theme")):
                return "concept"
            if any(marker in normalized_name for marker in ("行业", "industry", "sector")):
                return "sector"

            if normalized_type in {"概念", "概念板块", "题材", "concept", "theme"}:
                return "concept"
            if normalized_type in {"行业", "行业板块", "industry", "sector"}:
                return "sector"
            # A-share belong_boards may omit type for concept/theme labels.
            # Keep a deterministic display type instead of leaking N/A.
            return "concept"

        def resolve_signal(name: str, board_group: str) -> Tuple[Optional[str], Optional[float]]:
            if board_group == "sector":
                return sector_signals.get(name, (None, None))
            if board_group == "concept":
                return concept_signals.get(name, (None, None))
            sector_signal = sector_signals.get(name)
            concept_signal = concept_signals.get(name)
            if sector_signal and not concept_signal:
                return sector_signal
            if concept_signal and not sector_signal:
                return concept_signal
            return None, None

        def board_type_label(board_group: str) -> str:
            if board_group == "sector":
                return labels["industry_boards_heading"]
            return labels["concept_boards_heading"]

        # Pre-resolve rows so signal-bearing boards can show their own
        # percentage, while boards without a matching change stay plain.
        prepared: List[Tuple[str, str, Optional[str], Optional[float]]] = []
        for raw in belong_boards[:5]:
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or "").strip()
            if not name:
                continue
            board_type = self._format_text(raw.get("type"))
            board_group = resolve_board_type(name, board_type)
            status_text, change_pct = resolve_signal(name, board_group)
            prepared.append((name, board_type_label(board_group), status_text, change_pct))

        if not prepared:
            return

        lines.append(f"### 🧩 {labels['related_boards_heading']}")
        lines.append("")
        has_signal = any(status is not None and change_pct is not None for _, _, status, change_pct in prepared)
        if has_signal:
            for name, board_type, status_text, change_pct in prepared:
                details = []
                if status_text is not None and change_pct is not None:
                    details.append(f"{board_type} {status_text} {change_pct:+.2f}%")
                suffix = f" ({', '.join(details)})" if details else ""
                lines.append(f"- {name}{suffix}")
        else:
            lines.append(" / ".join(name for name, _, _, _ in prepared))
        lines.append("")

    def _should_use_image_for_channel(
        self, channel: NotificationChannel, image_bytes: Optional[bytes]
    ) -> bool:
        """
        Decide whether to send as image for the given channel (Issue #289).

        Fallback rules (send as Markdown text instead of image):
        - image_bytes is None: conversion failed / imgkit not installed / content over max_chars
        - WeChat: image exceeds ~2MB limit
        """
        if channel.value not in self._markdown_to_image_channels or image_bytes is None:
            return False
        if channel == NotificationChannel.WECHAT and len(image_bytes) > WECHAT_IMAGE_MAX_BYTES:
            logger.warning(
                "WeCom image size exceeds limit (%d bytes), falling back to Markdown text",
                len(image_bytes),
            )
            return False
        return True

    @staticmethod
    def _sanitize_notification_diagnostics(text: Any) -> str:
        return sanitize_diagnostic_text(text)

    def _send_to_static_channel(
        self,
        channel: NotificationChannel,
        content: str,
        *,
        image_bytes: Optional[bytes],
        email_stock_codes: Optional[List[str]],
        email_send_to_all: bool,
        route_type: Optional[str] = None,
        viewmodel: Optional[Any] = None,
    ) -> bool:
        use_image = self._should_use_image_for_channel(channel, image_bytes)
        sanitized_content = strip_hidden_markdown_metadata(content).strip()
        if channel == NotificationChannel.WECHAT:
            if use_image:
                return self._send_wechat_image(image_bytes)
            if viewmodel is not None and self._supports_viewmodel_kwarg(self.send_to_wechat):
                return self.send_to_wechat(content, viewmodel=viewmodel)
            return self.send_to_wechat(content)
        if channel == NotificationChannel.FEISHU:
            if getattr(self, "_feishu_send_as_file", False) and route_type == "report":
                date_str = _taipei_now().strftime('%Y%m%d')
                filepath = self.save_report_to_file(
                    sanitized_content, filename=f"report_{date_str}.md"
                )
                return self.send_feishu_file(filepath)
            if viewmodel is not None and self._supports_viewmodel_kwarg(self.send_to_feishu):
                return self.send_to_feishu(sanitized_content, viewmodel=viewmodel)
            return self.send_to_feishu(sanitized_content)
        if channel == NotificationChannel.DINGTALK:
            return self.send_to_dingtalk(sanitized_content)
        if channel == NotificationChannel.TELEGRAM:
            if use_image:
                return self._send_telegram_photo(image_bytes)
            if viewmodel is not None and self._supports_viewmodel_kwarg(self.send_to_telegram):
                return self.send_to_telegram(content, viewmodel=viewmodel)
            return self.send_to_telegram(content)
        if channel == NotificationChannel.EMAIL:
            receivers = None
            if email_send_to_all and self._stock_email_groups:
                receivers = self.get_all_email_receivers()
            elif email_stock_codes and self._stock_email_groups:
                receivers = self.get_receivers_for_stocks(email_stock_codes)
            if use_image:
                return self._send_email_with_inline_image(image_bytes, receivers=receivers)
            if viewmodel is not None and self._supports_viewmodel_kwarg(self.send_to_email):
                return self.send_to_email(
                    sanitized_content,
                    receivers=receivers,
                    viewmodel=viewmodel,
                )
            return self.send_to_email(
                sanitized_content,
                receivers=receivers,
            )
        if channel == NotificationChannel.PUSHOVER:
            return self.send_to_pushover(content)
        if channel == NotificationChannel.NTFY:
            return self.send_to_ntfy(sanitized_content)
        if channel == NotificationChannel.GOTIFY:
            return self.send_to_gotify(sanitized_content)
        if channel == NotificationChannel.PUSHPLUS:
            if viewmodel is not None and self._supports_viewmodel_kwarg(self.send_to_pushplus):
                return self.send_to_pushplus(sanitized_content, viewmodel=viewmodel)
            return self.send_to_pushplus(sanitized_content)
        if channel == NotificationChannel.SERVERCHAN3:
            return self.send_to_serverchan3(sanitized_content)
        if channel == NotificationChannel.CUSTOM:
            if use_image:
                return self._send_custom_webhook_image(image_bytes, fallback_content=content)
            return self.send_to_custom(sanitized_content)
        if channel == NotificationChannel.DISCORD:
            # Discord is the Taiwan-facing channel: normalize any simplified
            # labels or LLM free text to Taiwan Traditional Chinese here.
            return self.send_to_discord(_to_taiwan_traditional(content))
        if channel == NotificationChannel.SLACK:
            if use_image:
                return self._send_slack_image(image_bytes, fallback_content=content)
            return self.send_to_slack(content)
        if channel == NotificationChannel.ASTRBOT:
            return self.send_to_astrbot(sanitized_content)
        if channel == NotificationChannel.WECOM_AIBOT:
            if viewmodel is not None and self._supports_viewmodel_kwarg(self.send_to_wecom_aibot_chat):
                return self.send_to_wecom_aibot_chat(sanitized_content, viewmodel=viewmodel)
            return self.send_to_wecom_aibot_chat(sanitized_content)
        logger.warning(f"Unsupported notification channel: {channel}")
        return False

    def send_with_results(
        self,
        content: str,
        email_stock_codes: Optional[List[str]] = None,
        email_send_to_all: bool = False,
        route_type: Optional[str] = None,
        severity: Optional[str] = None,
        dedup_key: Optional[str] = None,
        cooldown_key: Optional[str] = None,
        structured_payload: Optional[Dict[str, Any]] = None,
        viewmodel: Optional[Any] = None,
    ) -> NotificationDispatchResult:
        """
        Send a notification and return per-channel diagnostics.

        ``send()`` keeps the historical bool API and delegates here.

        Fallback rules (Markdown-to-image, Issue #289):
        - When image_bytes is None (conversion failed / imgkit not installed /
          content over max_chars): all channels configured for image will send
          as Markdown text instead.
        - When WeChat image exceeds ~2MB: that channel falls back to Markdown text.

        Args:
            content: 消息內容（Markdown 格式）
            email_stock_codes: 股票代碼列表（可選，用於郵件渠道路由到對應分組郵箱，Issue #268）
            email_send_to_all: 郵件是否發往所有配置郵箱（用於大盤複盤等無股票歸屬的內容）
            route_type: 通知路由類型；None 保持舊行為，report/alert/system_error 按配置過濾靜態渠道
            severity: 通知嚴重級別；未設置時按路由類型推斷
            dedup_key: 可選穩定去重 key；未設置時使用內容 hash
            cooldown_key: 可選冷卻 key；未設置時使用路由/級別默認 key
            structured_payload: 可選的個股或市場結構化結果，僅用於圖片模板精確填充

        Returns:
            Structured dispatch diagnostics.
        """
        if viewmodel is not None and self._supports_viewmodel_kwarg(self.send_to_context):
            context_success = self.send_to_context(content, viewmodel=viewmodel)
        else:
            context_success = self.send_to_context(content)
        if not self.should_broadcast_static_channels():
            if context_success:
                logger.info("Sent via context session, skipping static notification channels")
                return NotificationDispatchResult(
                    dispatched=True,
                    success=True,
                    status="sent",
                    channel_results=[ChannelAttemptResult(channel="__context__", success=True)],
                )
            logger.warning("Interactive context delivery failed; static notification channels skipped")
            return NotificationDispatchResult(
                dispatched=True,
                success=False,
                status="all_failed",
                channel_results=[
                    ChannelAttemptResult(
                        channel="__context__",
                        success=False,
                        error_code="send_failed",
                        retryable=True,
                    )
                ],
                message="interactive context delivery failed; static channels skipped",
            )

        if not self._available_channels:
            if context_success:
                logger.info("Sent via message context channel (no other notification channels configured)")
                return NotificationDispatchResult(
                    dispatched=True,
                    success=True,
                    status="sent",
                    channel_results=[ChannelAttemptResult(channel="__context__", success=True)],
                )
            logger.warning("Notification service unavailable, skipping")
            return NotificationDispatchResult(
                dispatched=False,
                success=False,
                status="no_channel",
                message="notification service unavailable",
            )

        target_channels = self.get_channels_for_route(route_type)
        if not target_channels:
            if context_success:
                logger.info("Sent via message context channel (no other channels after routing)")
                return NotificationDispatchResult(
                    dispatched=True,
                    success=True,
                    status="sent",
                    channel_results=[ChannelAttemptResult(channel="__context__", success=True)],
                )
            logger.warning(
                "Notification route %s matched no configured channels, skipping static notification channels",
                route_type,
            )
            return NotificationDispatchResult(
                dispatched=False,
                success=False,
                status="no_channel",
                message=f"notification route {route_type} has no configured channel",
            )

        noise_decision = self.evaluate_noise_control(
            content,
            route_type=route_type,
            severity=severity,
            dedup_key=dedup_key,
            cooldown_key=cooldown_key,
        )
        if not noise_decision.should_send:
            logger.info(noise_decision.message)
            status = "sent" if context_success else "noise_suppressed"
            results = [ChannelAttemptResult(channel="__context__", success=True)] if context_success else []
            return NotificationDispatchResult(
                dispatched=bool(context_success),
                success=bool(context_success),
                status=status,
                channel_results=results,
                message=noise_decision.message,
            )

        # Markdown to image (Issue #289): convert once if any channel needs it.
        # Per-channel decision via _should_use_image_for_channel (see send() docstring for fallback rules).
        image_bytes = None
        channels_needing_image = {
            ch for ch in target_channels
            if ch.value in self._markdown_to_image_channels
            and ch not in {NotificationChannel.NTFY, NotificationChannel.GOTIFY}
        }
        if channels_needing_image:
            from src.md2img import markdown_to_image
            image_bytes = markdown_to_image(
                content,
                max_chars=self._markdown_to_image_max_chars,
                structured_payload=structured_payload,
            )
            if image_bytes:
                logger.info("Markdown converted to image, sending image to %s",
                            [ch.value for ch in channels_needing_image])
            elif channels_needing_image:
                try:
                    from src.config import get_config
                    engine = getattr(get_config(), "md2img_engine", "wkhtmltoimage")
                except Exception:
                    engine = "wkhtmltoimage"
                hint = (
                    "npm i -g markdown-to-file" if engine == "markdown-to-file"
                    else "wkhtmltopdf (apt install wkhtmltopdf / brew install wkhtmltopdf)"
                )
                logger.warning(
                    "Markdown-to-image conversion failed, falling back to text. "
                    "Check MARKDOWN_TO_IMAGE_CHANNELS and install %s",
                    hint,
                )

        channel_names = ', '.join(ChannelDetector.get_channel_name(ch) for ch in target_channels)
        logger.info(f"Sending notification to {len(target_channels)} channel(s): {channel_names}")

        success_count = 0
        fail_count = 0
        channel_results: List[ChannelAttemptResult] = []

        for channel in target_channels:
            channel_name = ChannelDetector.get_channel_name(channel)
            started_at = time.monotonic()
            try:
                static_kwargs: Dict[str, Any] = {
                    "image_bytes": image_bytes,
                    "email_stock_codes": email_stock_codes,
                    "email_send_to_all": email_send_to_all,
                    "route_type": route_type,
                }
                if viewmodel is not None and self._supports_viewmodel_kwarg(self._send_to_static_channel):
                    static_kwargs["viewmodel"] = viewmodel
                result = self._send_to_static_channel(
                    channel,
                    content,
                    **static_kwargs,
                )
                latency_ms = int((time.monotonic() - started_at) * 1000)

                if result:
                    success_count += 1
                else:
                    fail_count += 1
                channel_results.append(
                    ChannelAttemptResult(
                        channel=channel.value,
                        success=bool(result),
                        error_code=None if result else "send_failed",
                        retryable=not bool(result),
                        latency_ms=latency_ms,
                    )
                )

            except Exception as e:
                logger.error(f"{channel_name} send failed: {e}")
                fail_count += 1
                channel_results.append(
                    ChannelAttemptResult(
                        channel=channel.value,
                        success=False,
                        error_code="exception",
                        retryable=True,
                        latency_ms=int((time.monotonic() - started_at) * 1000),
                        diagnostics=self._sanitize_notification_diagnostics(str(e)),
                    )
                )

        logger.info(f"Notification dispatch completed: {success_count} succeeded, {fail_count} failed")
        if success_count > 0:
            self.record_noise_control(noise_decision)
        else:
            self.release_noise_control(noise_decision)
        success = success_count > 0 or context_success
        if success_count > 0 and fail_count > 0:
            status = "partial_failed"
        elif success_count > 0 or context_success:
            status = "sent"
        else:
            status = "all_failed"
        if context_success:
            channel_results.insert(0, ChannelAttemptResult(channel="__context__", success=True))
        return NotificationDispatchResult(
            dispatched=True,
            success=success,
            status=status,
            channel_results=channel_results,
        )

    def send(
        self,
        content: str,
        email_stock_codes: Optional[List[str]] = None,
        email_send_to_all: bool = False,
        route_type: Optional[str] = None,
        severity: Optional[str] = None,
        dedup_key: Optional[str] = None,
        cooldown_key: Optional[str] = None,
        structured_payload: Optional[Dict[str, Any]] = None,
        viewmodel: Optional[Any] = None,
    ) -> bool:
        """
        統一發送接口 - 向所有已配置的渠道發送。

        Returns:
            是否至少有一個渠道發送成功
        """
        dispatch_kwargs: Dict[str, Any] = {
            "email_stock_codes": email_stock_codes,
            "email_send_to_all": email_send_to_all,
            "route_type": route_type,
            "severity": severity,
            "dedup_key": dedup_key,
            "cooldown_key": cooldown_key,
            "structured_payload": structured_payload,
        }
        if viewmodel is not None and self._supports_viewmodel_kwarg(self.send_with_results):
            dispatch_kwargs["viewmodel"] = viewmodel
        result = self.send_with_results(content, **dispatch_kwargs)
        return bool(result.success)

    def save_report_to_file(
        self,
        content: str,
        filename: Optional[str] = None
    ) -> str:
        """
        保存日報到本地文件

        Args:
            content: 日報內容
            filename: 文件名（可選，默認按日期生成）

        Returns:
            保存的文件路徑
        """
        from pathlib import Path

        if filename is None:
            date_str = _taipei_now().strftime('%Y%m%d')
            filename = f"report_{date_str}.md"

        # 確保 reports 目錄存在（使用項目根目錄下的 reports）
        reports_dir = Path(__file__).parent.parent / 'reports'
        reports_dir.mkdir(parents=True, exist_ok=True)

        filepath = reports_dir / filename

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)

        logger.info(f"Daily report saved to: {filepath}")
        return str(filepath)

    def save_and_send_feishu_file(
        self,
        content: str,
        filename: Optional[str] = None,
    ) -> bool:
        """
        Save report content to a local markdown file and upload it to Feishu.

        This is a convenience wrapper around :meth:`save_report_to_file` +
        :meth:`send_feishu_file`.

        Args:
            content: Report content (Markdown).
            filename: Optional file name; auto-generated from date when omitted.

        Returns:
            Whether the Feishu file upload succeeded.
        """
        filepath = self.save_report_to_file(
            strip_hidden_markdown_metadata(content).strip(),
            filename=filename,
        )
        logger.info("Uploading file to Feishu: %s", filepath)
        return self.send_feishu_file(filepath)


class NotificationBuilder:
    """
    通知消息構建器

    提供便捷的消息構建方法
    """

    @staticmethod
    def build_simple_alert(
        title: str,
        content: str,
        alert_type: str = "info"
    ) -> str:
        """
        構建簡單的提醒消息

        Args:
            title: 標題
            content: 內容
            alert_type: 類型（info, warning, error, success）
        """
        emoji_map = {
            "info": "ℹ️",
            "warning": "⚠️",
            "error": "❌",
            "success": "✅",
        }
        emoji = emoji_map.get(alert_type, "📢")

        return f"{emoji} **{title}**\n\n{content}"

    @staticmethod
    def build_stock_summary(results: List[AnalysisResult]) -> str:
        """
        構建股票摘要（簡短版）

        適用於快速通知
        """
        report_language = normalize_report_language(
            next((getattr(result, "report_language", None) for result in results if getattr(result, "report_language", None)), None)
        )
        labels = get_report_labels(report_language)
        lines = [f"📊 **{labels['summary_heading']}**", ""]

        for r in sorted(results, key=lambda x: x.sentiment_score, reverse=True):
            display_action = display_action_fields_for_result(
                r,
                report_language=report_language,
            )["action"]
            signal_action = {
                "buy": "buy",
                "add": "buy",
                "hold": "hold",
                "reduce": "reduce",
                "sell": "sell",
                "watch": "watch",
                "avoid": "hold",
                "alert": "sell",
            }.get(display_action)
            display_advice = display_operation_advice_for_result(
                r,
                report_language=report_language,
            )
            signal_text, emoji, _ = get_signal_level(
                signal_action or display_advice,
                r.sentiment_score,
                report_language,
            )
            name = get_localized_stock_name(r.name, r.code, report_language)
            lines.append(
                f"{emoji} {name}({r.code}): {display_advice} | "
                f"{labels['score_label']} {r.sentiment_score}"
            )

        return "\n".join(lines)


# 便捷函數
def get_notification_service() -> NotificationService:
    """獲取通知服務實例"""
    return NotificationService()


def send_daily_report(results: List[AnalysisResult]) -> bool:
    """
    發送每日報告的快捷方式

    自動識別渠道並推送
    """
    service = get_notification_service()

    # 生成報告
    report = service.generate_daily_report(results)

    # 保存到本地
    service.save_report_to_file(report)

    # 推送到配置的渠道（自動識別）
    return service.send(report)


if __name__ == "__main__":
    # 測試代碼
    logging.basicConfig(level=logging.DEBUG)
    from src.analyzer import AnalysisResult

    # 模擬分析結果
    test_results = [
        AnalysisResult(
            code='600519',
            name='貴州茅台',
            sentiment_score=75,
            trend_prediction='看多',
            analysis_summary='技術面強勢，消息面利好',
            operation_advice='買進',
            technical_analysis='放量突破 MA20，MACD 金叉',
            news_summary='公司發佈分紅公告，業績超預期',
        ),
        AnalysisResult(
            code='000001',
            name='平安銀行',
            sentiment_score=45,
            trend_prediction='震盪',
            analysis_summary='橫盤整理，等待方向',
            operation_advice='持有',
            technical_analysis='均線粘合，成交量萎縮',
            news_summary='近期無重大消息',
        ),
        AnalysisResult(
            code='300750',
            name='寧德時代',
            sentiment_score=35,
            trend_prediction='看空',
            analysis_summary='技術面走弱，注意風險',
            operation_advice='賣出',
            technical_analysis='跌破 MA10 支撐，量能不足',
            news_summary='行業競爭加劇，毛利率承壓',
        ),
    ]

    service = NotificationService()

    # 顯示檢測到的渠道
    print("=== 通知渠道檢測 ===")
    print(f"當前渠道: {service.get_channel_names()}")
    print(f"渠道列表: {service.get_available_channels()}")
    print(f"服務可用: {service.is_available()}")

    # 生成日報
    print("\n=== 生成日報測試 ===")
    report = service.generate_daily_report(test_results)
    print(report)

    # 保存到文件
    print("\n=== 保存日報 ===")
    filepath = service.save_report_to_file(report)
    print(f"保存成功: {filepath}")

    # 推送測試
    if service.is_available():
        print(f"\n=== 推送測試（{service.get_channel_names()}）===")
        success = service.send(report)
        print(f"推送結果: {'成功' if success else '失敗'}")
    else:
        print("\n通知渠道未配置，跳過推送測試")
