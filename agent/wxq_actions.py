from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np
from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from wxq_data import (
    RankingDataset,
    load_local_dataset,
    pick_best_candidate,
    refresh_commander_ranking,
)

_CURRENT_DATASET: Optional[RankingDataset] = None
_LAST_PRIMARY_HINT: str = ""
_REPEAT_COUNT: int = 0

# =====================================================================
# 1280x720 实机校准坐标 & ROI（结合 S2 实录帧 + MaaAssistantWZWXQ 实战标定）
# =====================================================================
AI_HINT_ROI = [1045, 76, 168, 42]             # 右上角第 1 条提示（避开右侧齿轮 x>=1220）
AI_BACKUP_HINT_ROI = [1045, 130, 145, 38]     # 右上角第 2 条备选提示文本区
AI_BACKUP_TAG_ROI = [1185, 126, 75, 44]       # 校验第 2 行右侧是否存在「备选」字样（防误读天赋名）
ROI_DESIGNATE = [500, 0, 300, 36]             # 顶部两段式交互横幅「请指定英雄使用」
ROI_HERO_PANEL = [40, 500, 240, 110]          # 左侧英雄详情面板（含 剩余数量/关注/出售）
ROI_UNIT_PANEL_NAME = [68, 188, 218, 52]      # 左侧英雄详情面板上的英雄名（卖场上棋子前必验正身）
UPGRADE_BTN_ROI = [20, 480, 220, 210]
SHOP_CARDS_ROI = [30, 180, 1020, 120]
SHOP_OPEN_CHECK_ROI = [1120, 290, 140, 115]   # 覆盖「刷新 / 免费刷新」按钮
AUCTION_NAME_ROI = [15, 195, 1250, 105]       # 拍卖拍品卡名带（不扫下方描述）
AUCTION_BID_BTN_ROI = [980, 580, 170, 130]
CHOICE_OVERLAY_ROI = [120, 175, 1040, 215]    # 严卡 y=175..390（覆盖普通三选一卡名 y≈215 与天赋名 y≈355，彻底避开下方 y>=390 的 AI 推荐理由气泡！）
ROI_TALENT_REFRESH = [550, 615, 220, 75]      # 天赋三选一正下方「刷新」按钮
HAND_CARDS_ROI = [200, 638, 1020, 82]         # 覆盖 y=638..720（兼容单牌下沉至 718 及满手牌叠放）
READY_BTN_ROI = [1120, 500, 155, 95]
FORGE_WHEEL_TEXT_ROI = [265, 175, 735, 345]   # x>=265 彻底排除左侧英雄详情栏误触
FORGE_WHEEL_TEXT_PATTERN = "(攻击|法力|生命|伤害|暴击|普攻|防御|护盾|回复|冷却|速度|物防|法防)"

# 核心稳定按钮坐标（备战/战斗通用，不随状态位移）
BTN_SHOP_TOGGLE = (1195, 652)        # 右下角能量圆盘（Tab 商店 / 打开未领天赋与效果牌选择）：按住 0.10s 稳定切换
BTN_LOCK = (1191, 196)               # 商店锁定按钮
BTN_REFRESH = (1210, 374)            # 商店刷新兜底坐标
BTN_TALENT_REFRESH = (660, 652)      # 天赋三选一正下方刷新按钮兜底坐标
READY_CLOSED_POS = (1195, 545)       # 商店关闭时的准备/开战按钮
READY_OPEN_POS = (1255, 545)         # 商店展开时的开战剑图标

# 拖拽与交互安全常量（参考 RudAns/MaaAssistantWZWXQ 千局实战验证 + 提速防表情轮盘）
SELL_ZONE_LEFT = (37, 551)           # 屏幕左侧「+N 出售」区（远离右下角能量圆盘，100% 命中）
HERO_PANEL_SELL_BTN = (83, 586)      # 左侧英雄详情面板左下角垃圾桶出售图标（仅验名无误后才点）
LEFT_PANEL_EQUIP_SLOTS = [(148, 492), (206, 492), (262, 492)]  # (88,492) 是技能图标(会弹简述展示遮挡棋盘)，真正 3 个装备槽从 x=148 起
TAP_CLOSE_BIG_CARD = (400, 60)       # 顶部场馆纯背景（关放大详情/英雄面板，绝不点到英雄或灵宝）
BOARD_DROP_MAX_Y = 548               # 最下排格范围 y=536..592、手牌上沿 565，落点 548 稳在格内且不碰手牌
BOARD_SCAN_MAX_Y = 562               # 棋盘高亮检测下界严格停在手牌上沿(565)之上，防误扫手牌
HAND_DRAG_MIN_Y = 600                # y >= 600 视为从手牌拖出
HAND_LIFT_DY = 140                   # 手牌拖出前先竖直上提 140px，防斜拖抓错隔壁牌
HAND_LIFT_STEPS = 6                  # 提速后的竖直段步数
AUCTION_LOT_GRIP_DY = -60            # 拍卖选中拍品时点卡面主体，避免点在卡名文字/边框上
BOARD_DROP_SLOTS = [
    (540, 545),
    (640, 545),
    (740, 545),
    (440, 545),
    (840, 545),
    (340, 545),
    (640, 445),
    (540, 445),
]  # 默认优先放最下排安全空位（自动避开已有英雄）
ASSIGN_RIGHT_SAFE_SLOTS = [
    (760, 440),
    (780, 505),
    (680, 440),
    (840, 440),
    (600, 440),
]  # 左侧英雄做「指定」前先右移避开详情面板遮挡（自动避开已有英雄）

_WAIT_KEYWORDS = ("思考中", "等待战斗", "等待拍卖", "待拍卖", "暂无提示")
_BASE_EQUIPS = (
    "风暴巨剑",
    "圣者法典",
    "雷鸣刃",
    "守护者之铠",
    "力量腰带",
    "破碎圣杯",
    "速击之枪",
    "大棒",
)
_EQUIP_KEYWORDS = _BASE_EQUIPS + (
    "名刀", "司命", "自适应", "分身镜", "玄微", "星源", "月影", "贤者", "机关",
    "苍穹", "逐风", "无尽", "制裁", "炽热", "魔典", "御灵", "冥王", "红魔", "魔律",
    "不祥", "极寒", "近卫", "反伤", "霸者", "不死鸟", "魔女", "红莲", "痛苦", "法源",
    "破茧", "聚灵", "回响", "博学", "虚无", "噬神", "日暮", "预言", "辉月", "梦魇",
    "逐日", "闪电", "宗师", "暗影", "破晓", "破军", "泣血", "末世", "永夜", "血魔",
    "冰痕", "极影", "救赎", "奔狼", "星泉", "形昭",
    "铠", "棒", "剑", "甲", "弓", "盾", "鞋", "靴", "杖", "刃", "刀", "枪", "斧",
    "羽", "帽", "爪", "锤", "佩", "书", "戒", "镜", "杯", "纱", "冠", "衣", "袍",
    "法典", "支配", "手套", "斗篷", "腰带", "护臂", "匕首", "圣杯", "武装", "装甲",
)


def _load_cards_dict() -> tuple[set[str], set[str]]:
    candidates = [
        Path(__file__).resolve().parent.parent / "resource" / "data" / "wxq_cards_dict.json",
        Path(__file__).resolve().parent.parent / "assets" / "resource" / "data" / "wxq_cards_dict.json",
    ]
    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                equips = {re.sub(r"[\s·•\-:：]+", "", s) for s in data.get("equips", []) if s}
                heroes = {re.sub(r"[\s·•\-:：]+", "", s) for s in data.get("heroes", []) if s}
                return equips, heroes
            except Exception:
                pass
    return set(), set()


_EQUIP_DICT, _HERO_DICT = _load_cards_dict()


def _get_dataset() -> RankingDataset:
    global _CURRENT_DATASET
    if _CURRENT_DATASET is None:
        _CURRENT_DATASET = load_local_dataset()
    return _CURRENT_DATASET


def _parse_param(raw: Optional[str]) -> dict:
    try:
        data = json.loads(raw or "{}")
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _get_screenshot(context: Context, fresh: bool = False):
    """获取当前帧；严禁跨 post_screencap 缓存 controller 对象。"""
    if fresh or context.tasker.controller.cached_image is None:
        context.tasker.controller.post_screencap().wait()
    return context.tasker.controller.cached_image


def _board_drop(pt: tuple[int, int]) -> tuple[int, int]:
    """将棋盘抓放点钳位到手牌区上方（y <= 545），避免被手牌条吞掉或误抓手牌。"""
    return int(pt[0]), min(int(pt[1]), BOARD_DROP_MAX_Y)


def _tap(context: Context, x: int, y: int, delay: float = 0.08) -> None:
    context.tasker.controller.post_click(int(x), int(y)).wait()
    if delay > 0:
        time.sleep(delay)


def _tap_hold(context: Context, x: int, y: int, hold: float = 0.10, delay: float = 0.12) -> None:
    """短按住—抬起：供能量圆盘开关商店/天赋、装备图标、N选1 等对按下时长敏感的控件使用。"""
    ix, iy = int(x), int(y)
    context.tasker.controller.post_touch_down(ix, iy).wait()
    time.sleep(hold)
    context.tasker.controller.post_touch_up().wait()
    if delay > 0:
        time.sleep(delay)


def _drag(
    context: Context,
    src: tuple[int, int],
    dst: tuple[int, int],
    *,
    from_hand: Optional[bool] = None,
    dynamic_target_check: bool = False,
    aim_hero_body: bool = False,
    hold_before: Optional[float] = None,
    hold_after: float = 0.12,
    delay: float = 0.08,
) -> tuple[int, int]:
    """提速版拟人拖拽：
    - 手牌拖拽：按住 0.22s → 竖直上提 140px（6步×0.020s）→ 平滑平移（9步×0.018s）→ 停顿 0.12s → 抬起（总计 ~0.68s）；
    - 棋盘拖拽：按住 0.16s（低于表情轮盘长按阈值！）→ 平滑移动（10步×0.018s）→ 停顿 0.10s → 抬起（总计 ~0.46s）。
    """
    sx, sy = int(src[0]), int(src[1])
    dx, dy = int(dst[0]), int(dst[1])
    is_hand = (sy >= HAND_DRAG_MIN_Y) if from_hand is None else bool(from_hand)
    hb = (0.22 if is_hand else 0.16) if hold_before is None else hold_before

    context.tasker.controller.post_touch_down(sx, sy).wait()
    time.sleep(hb)

    try:
        if is_hand:
            lift_y = min(sy - HAND_LIFT_DY, max(240, dy))
            for i in range(1, HAND_LIFT_STEPS + 1):
                my = int(sy + (lift_y - sy) * i / HAND_LIFT_STEPS)
                context.tasker.controller.post_touch_move(sx, my).wait()
                time.sleep(0.020)

            if dynamic_target_check:
                time.sleep(0.08)
                mid_img = _get_screenshot(context, fresh=True)
                mid_tile = find_board_white_tile(mid_img, shop_open=False)
                if mid_tile is not None:
                    dx, dy = _board_drop((mid_tile[0], max(240, mid_tile[1] - (28 if aim_hero_body else 8))))
                    print(f"[wxq_drag] Mid-lift dynamic target locked -> ({dx}, {dy})")

            start_x, start_y = sx, lift_y
            rest_steps = 9
        else:
            start_x, start_y = sx, sy
            rest_steps = 10

        for i in range(1, rest_steps + 1):
            mx = int(start_x + (dx - start_x) * i / rest_steps)
            my = int(start_y + (dy - start_y) * i / rest_steps)
            context.tasker.controller.post_touch_move(mx, my).wait()
            time.sleep(0.018)

        time.sleep(hold_after if is_hand else min(hold_after, 0.10))
    finally:
        context.tasker.controller.post_touch_up().wait()

    if delay > 0:
        time.sleep(delay)
    return dx, dy


def _norm(text: str) -> str:
    return re.sub(r"[\s·•\-:：<>《》【】\[\]()（）]+", "", text or "")


def _clean_hint(raw: str) -> str:
    # 清洗左侧折叠箭头/数字噪声（< / K / く / L / V / X / r / 人 / 1 / 7）及末尾 OCR 伪字符（如 '出售李元芳é'）
    cleaned = re.sub(r"^[<KくLVXr人0-9，,\s·]+", "", raw or "").strip()
    cleaned = re.sub(r"[^\u4e00-\u9fff0-9A-Za-z→·]+$", "", cleaned).strip()
    if len(cleaned) >= 4 and cleaned[1:].startswith(
        ("打开商店", "关闭商店", "打开天赋", "打开效果", "刷新天赋", "使用", "上阵", "出售", "购买", "升级", "竞拍", "竟拍", "选择", "移动", "铸造", "转移", "替换", "为", "给")
    ):
        cleaned = cleaned[1:]
    # 清除拍卖气泡混入前缀（如 '张看看吧竞拍赵云' -> '竞拍赵云'）
    m_auc = re.search(r"((?:竞拍|竟拍|拍卖|音拍)[\u4e00-\u9fff0-9·]+)", cleaned)
    if m_auc and not cleaned.startswith(("等待拍卖", "待拍卖")):
        cleaned = m_auc.group(1)
    return cleaned


def _is_known_hero_name(text: str) -> bool:
    o = _norm(text)
    if not o or len(o) > 6:
        return False
    if o in _HERO_DICT:
        return True
    if len(o) >= 2:
        for h in _HERO_DICT:
            if len(h) >= 2 and (o == h or (len(o) >= 2 and h.startswith(o) and len(h) <= len(o) + 2)):
                return True
    return False


def _is_known_equip_name(text: str) -> bool:
    o = _norm(text)
    if not o or len(o) > 10:
        return False
    if _is_known_hero_name(o):
        return False
    if o in _EQUIP_DICT:
        return True
    for eq in _EQUIP_DICT:
        if len(o) >= 2 and (o in eq or eq in o):
            return True
    return any(kw in o for kw in _EQUIP_KEYWORDS)


def _is_equip_card_visual(bgr, cx: int) -> bool:
    """判断手牌中心 cx 处的卡面是否具备装备牌特征（图标周围呈暗黑/深灰底色，非满画幅亮色英雄立绘）。"""
    if bgr is None or bgr.ndim != 3:
        return False
    h, w = bgr.shape[:2]
    x0, x1 = max(0, cx - 50), min(w, cx + 50)
    y0, y1 = max(0, 582), min(h, 610)
    if x1 - x0 < 30 or y1 - y0 < 15:
        return False
    # 取卡面上部左右两角采样（装备牌图标居中，左右角是深灰黑底色）
    left_corner = bgr[y0:y1, x0 : x0 + 20].astype(np.int16)
    right_corner = bgr[y0:y1, x1 - 20 : x1].astype(np.int16)
    for patch in (left_corner, right_corner):
        if patch.size == 0:
            return False
        mean_val = float(patch.max(axis=2).mean())
        mean_sat = float((patch.max(axis=2) - patch.min(axis=2)).mean())
        if mean_val > 95 or mean_sat > 42:
            return False
    return True


def _is_real_hand_card(bgr, cx: int) -> bool:
    """校验 cx 处下方 y=595..690 确实是手牌卡面，而非空手牌槽/蓝色购物篮背景（防止误扫棋盘白格）。"""
    if bgr is None or bgr.ndim != 3:
        return False
    h, w = bgr.shape[:2]
    x0, x1 = max(0, cx - 35), min(w, cx + 35)
    patch = bgr[595:690, x0:x1].astype(np.int16)
    if patch.size == 0:
        return False
    b, r = patch[:, :, 0], patch[:, :, 2]
    std = float(patch.std())
    br_mean = float((b - r).mean())
    bar = bgr[688:715, x0:x1].astype(np.int16)
    bar_br = float((bar[:, :, 0] - bar[:, :, 2]).mean()) if bar.size else 0.0
    # 空槽位：低对比度空地 (std < 28) 或蓝色购物篮/柜台背景 (std < 52 且卡身与底部均显著偏蓝)
    if std < 28.0:
        return False
    if std < 52.0 and br_mean > 24.0 and bar_br > 22.0:
        return False
    return True


def find_board_hero_badges(bgr) -> list[tuple[int, int]]:
    """检测我方棋盘上所有英雄的黑色圆形等级徽章中心 [(bx, by), ...]。"""
    if bgr is None or bgr.ndim != 3:
        return []
    # 扫描我方棋盘等级徽章常见区域（避开敌方血条 y<225 及手牌 y>525）
    x_start, x_end = 220, 980
    y_start, y_end = 225, 520
    sub = bgr[y_start:y_end, x_start:x_end].astype(np.int16)
    mx = sub.max(axis=2)
    mn = sub.min(axis=2)
    # 友好英雄等级徽章圆盘内部呈深黑低饱和（mx < 58, mx-mn < 30）
    dark = (mx < 58) & ((mx - mn) < 30)
    h, w = dark.shape
    ps = np.zeros((h + 1, w + 1), dtype=np.int32)
    ps[1:, 1:] = dark.cumsum(axis=0).cumsum(axis=1)
    wh, ww = 22, 22
    if h <= wh or w <= ww:
        return []
    sums = ps[wh:, ww:] - ps[:-wh, ww:] - ps[wh:, :-ww] + ps[:-wh, :-ww]

    work = sums.copy()
    badges: list[tuple[int, int]] = []
    for _ in range(10):
        mv = int(work.max())
        if mv < 250:  # 22x22=484 像素中至少一半为徽章深黑底色
            break
        iy, ix = np.unravel_index(work.argmax(), work.shape)
        bx = x_start + int(ix) + ww // 2
        by = y_start + int(iy) + wh // 2
        # 校验徽章内有亮色数字（排除纯暗阴影块）
        patch = bgr[max(0, by - 14) : min(720, by + 14), max(0, bx - 14) : min(1280, bx + 14)]
        if int((patch.min(axis=2) > 155).sum()) >= 6:
            badges.append((bx, by))
        y0, y1 = max(0, int(iy) - 52), min(work.shape[0], int(iy) + 52)
        x0, x1 = max(0, int(ix) - 58), min(work.shape[1], int(ix) + 58)
        work[y0:y1, x0:x1] = 0

    return badges


def find_board_hero_bodies(bgr) -> list[tuple[int, int]]:
    """根据我方英雄头顶黑色等级徽章返回对应英雄身体点击点 [(bx, min(by+55, 538)), ...]（下排优先）。"""
    bodies = [(bx, min(by + 55, 538)) for bx, by in find_board_hero_badges(bgr)]
    bodies.sort(key=lambda pt: (-pt[1], pt[0]))
    return bodies


def _pick_unoccupied_slot(
    bgr,
    slots: list[tuple[int, int]],
    repeat_idx: int = 0,
) -> tuple[int, int]:
    """从候选落点中挑选当前没有我方英雄站立的空位，彻底避免「请放置其他网格」或指定右移撞车！"""
    bodies = find_board_hero_bodies(bgr)
    free = [
        pt
        for pt in slots
        if all(abs(pt[0] - bx) >= 68 or abs(pt[1] - by) >= 72 for bx, by in bodies)
    ]
    pool = free if free else slots
    return pool[repeat_idx % len(pool)]


def find_transfer_equip_orb(
    before_bgr,
    after_bgr,
    src_pt: tuple[int, int],
) -> Optional[tuple[int, int]]:
    """通过点击源英雄前后帧差分定位弹出的悬浮装备圆球（验证于 frame_0508 -> frame_0512 钟馗双装备球）。"""
    if before_bgr is None or after_bgr is None or before_bgr.shape != after_bgr.shape:
        return None
    sx, sy = int(src_pt[0]), int(src_pt[1])
    x0, x1 = max(305, sx - 165), min(1120, sx + 165)
    y0, y1 = max(140, sy - 185), min(555, sy + 25)
    if x1 - x0 < 56 or y1 - y0 < 56:
        return None

    diff = np.abs(
        after_bgr[y0:y1, x0:x1].astype(np.int16) - before_bgr[y0:y1, x0:x1].astype(np.int16)
    ).max(axis=2)
    changed = diff > 45
    ch_h, ch_w = changed.shape
    # 屏蔽源英雄中心手势图标区，保留外围半圆悬浮装备球
    cy_rel, cx_rel = sy - y0, sx - x0
    changed[
        max(0, cy_rel - 25) : min(ch_h, cy_rel + 30),
        max(0, cx_rel - 30) : min(ch_w, cx_rel + 30),
    ] = False

    win = 46
    ps = np.zeros((ch_h + 1, ch_w + 1), dtype=np.int32)
    ps[1:, 1:] = changed.cumsum(axis=0).cumsum(axis=1)
    sums = ps[win:, win:] - ps[:-win, win:] - ps[win:, :-win] + ps[:-win, :-win]

    # 提取最多 3 个悬浮球，并优先选中带白色推荐外环的装备球
    work = sums.copy()
    best: Optional[tuple[int, int, int]] = None
    for _ in range(3):
        mv = int(work.max())
        if mv < 550:
            break
        iy, ix = np.unravel_index(work.argmax(), work.shape)
        ox = x0 + int(ix) + win // 2
        oy = y0 + int(iy) + win // 2
        patch = after_bgr[max(0, oy - 28) : min(720, oy + 28), max(0, ox - 28) : min(1280, ox + 28)].astype(np.int16)
        pmn = patch.min(axis=2)
        pmx = patch.max(axis=2)
        white_ring = int(((pmn > 200) & ((pmx - pmn) < 30)).sum())
        score = mv + white_ring * 4
        if best is None or score > best[0]:
            best = (score, ox, oy)
        work[
            max(0, int(iy) - 40) : min(work.shape[0], int(iy) + 40),
            max(0, int(ix) - 40) : min(work.shape[1], int(ix) + 40),
        ] = 0

    return (best[1], best[2]) if best is not None else None


def find_board_white_tile(
    bgr,
    exclude_center: Optional[tuple[int, int]] = None,
    exclude_radius: int = 85,
    shop_open: bool = False,
    prefer_hollow: bool = False,
) -> Optional[tuple[int, int]]:
    """Detect filled white OR hollow pure-white recommended tile strictly on the playable board (y <= 562).

    空心白框检测会自动屏蔽所有英雄头顶等级徽章周围 40px（彻底根除亚瑟银甲/三十而立白色火焰光环误触）。
    """
    if bgr is None or bgr.ndim != 3:
        return None
    y_start = 420 if shop_open else 300
    y_end = BOARD_SCAN_MAX_Y
    x_start, x_end = 220, 995
    sub = bgr[y_start:y_end, x_start:x_end].astype(np.int16)
    b, g, r = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    mn = np.minimum(np.minimum(r, g), b)
    mx = np.maximum(np.maximum(r, g), b)

    def _mask_excl(mask: np.ndarray) -> np.ndarray:
        if exclude_center is not None:
            ex, ey = exclude_center[0] - x_start, exclude_center[1] - y_start
            y0 = max(0, ey - exclude_radius)
            y1 = min(mask.shape[0], ey + exclude_radius)
            x0 = max(0, ex - exclude_radius)
            x1 = min(mask.shape[1], ex + exclude_radius)
            mask[y0:y1, x0:x1] = False
        return mask

    def _find_filled() -> Optional[tuple[int, int]]:
        bright = _mask_excl((mn > 168) & ((mx - mn) < 28))
        h, w = bright.shape
        ps = np.zeros((h + 1, w + 1), dtype=np.int32)
        ps[1:, 1:] = bright.cumsum(axis=0).cumsum(axis=1)
        wh, ww = 42, 86
        if h > wh and w > ww:
            sums = ps[wh:, ww:] - ps[:-wh, ww:] - ps[wh:, :-ww] + ps[:-wh, :-ww]
            if int(sums.max()) >= 480:
                iy, ix = np.unravel_index(sums.argmax(), sums.shape)
                return x_start + int(ix) + ww // 2, y_start + int(iy) + wh // 2
        return None

    def _find_hollow() -> Optional[tuple[int, int]]:
        pure = _mask_excl((mn > 205) & ((mx - mn) < 25))
        # 屏蔽所有英雄头顶等级徽章及白色升级火焰光环（位于徽章 ±40px 内，而真实地板白格在徽章下方 70..135px 处）
        for bx, by in find_board_hero_badges(bgr):
            ly0, ly1 = max(0, by - 36 - y_start), min(pure.shape[0], by + 32 - y_start)
            lx0, lx1 = max(0, bx - 40 - x_start), min(pure.shape[1], bx + 40 - x_start)
            if ly1 > ly0 and lx1 > lx0:
                pure[ly0:ly1, lx0:lx1] = False
        h, w = pure.shape
        ps2 = np.zeros((h + 1, w + 1), dtype=np.int32)
        ps2[1:, 1:] = pure.cumsum(axis=0).cumsum(axis=1)
        wh2, ww2 = 66, 110
        if h > wh2 and w > ww2:
            sums2 = ps2[wh2:, ww2:] - ps2[:-wh2, ww2:] - ps2[wh2:, :-ww2] + ps2[:-wh2, :-ww2]
            if int(sums2.max()) >= 215:
                iy2, ix2 = np.unravel_index(sums2.argmax(), sums2.shape)
                return x_start + int(ix2) + ww2 // 2, y_start + int(iy2) + wh2 // 2
        return None

    if prefer_hollow:
        return _find_hollow() or _find_filled()
    return _find_filled() or _find_hollow()


def find_board_red_candidates(bgr, max_candidates: int = 3) -> list[tuple[int, int]]:
    """返回棋盘区域（y <= 562，绝不误扫手牌上沿）前 N 个粉红/红白高亮候选格。

    兼顾「标准粉红出售框」与「淡粉白出售框（如 frame_0435 白起）」，
    供上层先短点核对英雄详情面板名字再出售，彻底杜绝把李元芳的粉色技能光环当成白起卖掉。
    """
    if bgr is None or bgr.ndim != 3:
        return []
    y_start, y_end = 305, BOARD_SCAN_MAX_Y
    x_start, x_end = 190, 940
    sub = bgr[y_start:y_end, x_start:x_end].astype(np.int16)
    b, g, r = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    # 粉红出售框（偏红低黄，排除橙色头发，同时兼容最左列如甄姬的淡粉白出售框）
    pink_red = (r > 192) & ((r - g) > 16) & ((r - b) > 14) & (np.abs(g - b) < 34)
    h, w = pink_red.shape
    wh, ww = 54, 96
    if h <= wh or w <= ww:
        return []

    candidates: list[tuple[int, int]] = []
    mask = pink_red.copy()
    for _ in range(max_candidates):
        ps = np.zeros((h + 1, w + 1), dtype=np.int32)
        ps[1:, 1:] = mask.cumsum(axis=0).cumsum(axis=1)
        sums = ps[wh:, ww:] - ps[:-wh, ww:] - ps[wh:, :-ww] + ps[:-wh, :-ww]
        max_val = int(sums.max())
        if max_val < 130:
            break
        iy, ix = np.unravel_index(sums.argmax(), sums.shape)
        cx = x_start + int(ix) + ww // 2
        cy = y_start + int(iy) + wh // 2
        candidates.append((cx, cy))
        # 屏蔽已选候选周围 95px，提取下一个独立高亮格
        my0, my1 = max(0, int(iy) - 65), min(h, int(iy) + wh + 65)
        mx0, mx1 = max(0, int(ix) - 70), min(w, int(ix) + ww + 70)
        mask[my0:my1, mx0:mx1] = False

    # 若红框被技能光环干扰，补充一个棋盘空心白/淡粉框作为兜底候选（如 frame_0435 白起）
    if len(candidates) < max_candidates:
        wt = find_board_white_tile(bgr, shop_open=False)
        if wt is not None and all(abs(wt[0] - c[0]) > 75 or abs(wt[1] - c[1]) > 75 for c in candidates):
            candidates.append(wt)

    return candidates


def find_board_red_tile(bgr) -> Optional[tuple[int, int]]:
    cands = find_board_red_candidates(bgr, max_candidates=1)
    return cands[0] if cands else None


def find_red_hand_card(bgr) -> Optional[tuple[int, int]]:
    """Detect a hand card highlighted with a pinkish-red sell border + trash icon (verified on frame_0050)."""
    if bgr is None or bgr.ndim != 3:
        return None
    strip = bgr[554:578, 190:1140].astype(np.int16)
    b, g, r = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
    pink_red = (r > 205) & ((r - g) > 30) & ((r - b) > 30) & (np.abs(g - b) < 35)
    col_sum = pink_red.sum(axis=0)
    cs = np.concatenate([[0], col_sum.cumsum()])
    win = 96
    wsum = cs[win:] - cs[:-win]
    max_val = int(wsum.max())
    if max_val < 150:
        return None
    ix = int(wsum.argmax())
    cx = 190 + ix + win // 2
    if not _is_real_hand_card(bgr, cx):
        return None
    return cx, 645


def find_assign_crosshair(bgr, src_tile: tuple[int, int]) -> tuple[int, int]:
    """Locate the white circular crosshair indicator to the left of a '指定' hero (verified on 指定.png)."""
    sx, sy = src_tile
    fallback = (max(120, sx - 85), max(220, sy - 65))
    if bgr is None or bgr.ndim != 3:
        return fallback
    x0, x1 = max(80, sx - 150), max(110, sx - 35)
    y0, y1 = max(180, sy - 125), min(565, sy + 10)
    if x1 - x0 < 30 or y1 - y0 < 30:
        return fallback
    sub = bgr[y0:y1, x0:x1].astype(np.int16)
    b, g, r = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    mn = np.minimum(np.minimum(r, g), b)
    mx = np.maximum(np.maximum(r, g), b)
    white = (mn > 215) & ((mx - mn) < 25)
    h, w = white.shape
    ps = np.zeros((h + 1, w + 1), dtype=np.int32)
    ps[1:, 1:] = white.cumsum(axis=0).cumsum(axis=1)
    wh, ww = 28, 28
    if h <= wh or w <= ww:
        return fallback
    sums = ps[wh:, ww:] - ps[:-wh, ww:] - ps[wh:, :-ww] + ps[:-wh, :-ww]
    if int(sums.max()) < 45:
        return fallback
    iy, ix = np.unravel_index(sums.argmax(), sums.shape)
    return x0 + int(ix) + ww // 2, y0 + int(iy) + wh // 2


def find_unforged_equip_icon(bgr, hero_tile: tuple[int, int]) -> Optional[tuple[int, int]]:
    """Locate the tiny glowing white-ringed unforged base-equip icon below the hero's level badge."""
    if bgr is None or bgr.ndim != 3 or hero_tile is None:
        return None
    hx, hy = hero_tile
    x0, x1 = max(160, hx - 65), min(1080, hx + 65)
    y0, y1 = max(115, hy - 148), max(180, hy - 28)
    if x1 - x0 < 36 or y1 - y0 < 36:
        return None
    area = bgr[y0:y1, x0:x1].astype(np.int16)
    b, g, r = area[:, :, 0], area[:, :, 1], area[:, :, 2]
    mn = np.minimum(np.minimum(r, g), b)
    mx = np.maximum(np.maximum(r, g), b)
    ring_px = (mn > 190) & ((mx - mn) < 45)
    dil = ring_px.copy()
    dil[1:, :] |= ring_px[:-1, :]
    dil[:-1, :] |= ring_px[1:, :]
    dil[:, 1:] |= ring_px[:, :-1]
    dil[:, :-1] |= ring_px[:, 1:]
    du = dil.astype(np.uint8)
    angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    h, w = du.shape
    best = (0, 0, 0)
    for rad in (13, 14, 15, 16):
        pad = rad + 1
        if h <= 2 * pad or w <= 2 * pad:
            continue
        dy = np.round(rad * np.sin(angles)).astype(int)
        dx = np.round(rad * np.cos(angles)).astype(int)
        acc = np.zeros((h - 2 * pad, w - 2 * pad), dtype=np.uint8)
        for a, b_ in zip(dy, dx):
            acc += du[pad + a : h - pad + a, pad + b_ : w - pad + b_]
        ys, xs = np.where(acc >= 10)
        for iy, ix in zip(ys, xs):
            cy_loc, cx_loc = pad + int(iy), pad + int(ix)
            patch = area[cy_loc - 5 : cy_loc + 6, cx_loc - 5 : cx_loc + 6]
            sat = float((patch.max(axis=2) - patch.min(axis=2)).mean())
            val = float(patch.max(axis=2).mean())
            score = int(acc[iy, ix]) + (4 if sat > 22 else 0) + (3 if val > 65 else 0)
            if score > best[0]:
                best = (score, x0 + cx_loc, y0 + cy_loc)
    if best[0] < 12:
        return None
    return best[1], best[2]


def find_forge_white_circle(bgr, hero_tile: Optional[tuple[int, int]] = None) -> Optional[tuple[int, int]]:
    """定位铸造四选一轮盘上的推荐白环装备（过滤暗色内芯彻底排除黑色等级徽章，优先限定在英雄周围）。"""
    if bgr is None or bgr.ndim != 3:
        return None
    x_start, x_end = 220, 940
    y_start, y_end = 190, 540
    area = bgr[y_start:y_end, x_start:x_end].astype(np.int16)
    b, g, r = area[:, :, 0], area[:, :, 1], area[:, :, 2]
    mn = np.minimum(np.minimum(r, g), b)
    mx = np.maximum(np.maximum(r, g), b)
    white = (mn > 205) & ((mx - mn) < 28)

    dil = white.copy()
    dil[1:, :] |= white[:-1, :]
    dil[:-1, :] |= white[1:, :]
    dil[:, 1:] |= white[:, :-1]
    dil[:, :-1] |= white[:, 1:]
    dil_u8 = dil.astype(np.uint8)

    angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    h, w = dil_u8.shape
    best = (0.0, 0, 0)
    for rad in (28, 42):
        dy = np.round(rad * np.sin(angles)).astype(int)
        dx = np.round(rad * np.cos(angles)).astype(int)
        pad = rad + 2
        if h <= 2 * pad or w <= 2 * pad:
            continue
        acc = np.zeros((h - 2 * pad, w - 2 * pad), dtype=np.uint8)
        for a, b_ in zip(dy, dx):
            acc += dil_u8[pad + a : h - pad + a, pad + b_ : w - pad + b_]
        ys, xs = np.where(acc >= 12)
        for iy, ix in zip(ys, xs):
            cy_loc, cx_loc = pad + int(iy), pad + int(ix)
            gx, gy = x_start + cx_loc, y_start + cy_loc
            # 严格过滤黑色等级徽章（等级徽章内芯亮度均值 < 70 且低饱和）
            inner = area[cy_loc - 10 : cy_loc + 11, cx_loc - 10 : cx_loc + 11]
            inner_val = float(inner.max(axis=2).mean())
            inner_sat = float((inner.max(axis=2) - inner.min(axis=2)).mean())
            if inner_val < 72 and inner_sat < 35:
                continue
            score = float(acc[iy, ix]) + (6.0 if inner_sat > 40 else 0.0)
            if hero_tile is not None:
                dist = ((gx - hero_tile[0]) ** 2 + (gy - hero_tile[1]) ** 2) ** 0.5
                if 50 <= dist <= 240:
                    score += 12.0
                elif dist > 320:
                    score -= 10.0
            if score > best[0]:
                best = (score, gx, gy)

    if best[0] < 13.0:
        return None
    return best[1], best[2]


def find_glowing_hand_card(bgr, prefer_equip_visual: bool = False) -> Optional[tuple[int, int]]:
    """定位带白色/蓝白高亮顶边的真实手牌（校验下方确实有卡面，绝不把棋盘白格当成手牌）。"""
    if bgr is None or bgr.ndim != 3:
        return None
    strip = bgr[562:576, 200:1140].astype(np.int16)
    b, g, r = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
    mn = np.minimum(np.minimum(r, g), b)
    mx = np.maximum(np.maximum(r, g), b)
    glow = (mx > 195) & (mn > 170) & ((mx - mn) < 60)
    col_sum = glow.sum(axis=0)
    cs = np.concatenate([[0], col_sum.cumsum()])
    win = 84
    wsum = cs[win:] - cs[:-win]

    min_score = 22 if prefer_equip_visual else 40
    # 按 20px 步长取候选中心并按亮度降序检查，避免相邻亮卡接缝处被抑制导致漏掉紧挨着的装备牌
    cands = []
    for cx in range(250, 1085, 20):
        ix = cx - 200 - win // 2
        if 0 <= ix < len(wsum):
            val = int(wsum[ix])
            if val >= min_score:
                cands.append((val, cx))
    cands.sort(reverse=True)
    for _, cx in cands:
        if not _is_real_hand_card(bgr, cx):
            continue
        if prefer_equip_visual and not _is_equip_card_visual(bgr, cx):
            continue
        return cx, 645
    return None


def _ocr_all_in_roi(
    context: Context,
    image,
    roi: list[int],
    ocr_node: str = "WXQ_DynamicOCR",
) -> list[tuple[str, tuple[int, int, int, int]]]:
    detail = context.run_recognition(
        ocr_node,
        image,
        pipeline_override={ocr_node: {"recognition": "OCR", "roi": roi}},
    )
    if not detail or not detail.hit:
        return []

    results: list[tuple[str, tuple[int, int, int, int]]] = []
    raw_list = getattr(detail, "all_results", None) or []
    if not raw_list and detail.best_result:
        raw_list = [detail.best_result]

    for item in raw_list:
        text = str(getattr(item, "text", "") or "").strip()
        box = getattr(item, "box", None)
        if text and box and len(box) == 4:
            results.append((text, (int(box[0]), int(box[1]), int(box[2]), int(box[3]))))
    return results


def _ocr_box_in_roi(
    context: Context,
    image,
    roi: list[int],
    expected: Optional[str] = None,
    ocr_node: str = "WXQ_DynamicOCR",
) -> Optional[tuple[str, tuple[int, int, int, int]]]:
    override: dict = {"recognition": "OCR", "roi": roi}
    if expected:
        override["expected"] = expected
    detail = context.run_recognition(
        ocr_node,
        image,
        pipeline_override={ocr_node: override},
    )
    if detail and detail.hit and detail.best_result:
        text = str(getattr(detail.best_result, "text", "") or "").strip()
        box = getattr(detail.best_result, "box", None)
        if box and len(box) == 4:
            return text, (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
    return None


def _ocr_sliding_strip(
    context: Context,
    image,
    roi: list[int],
    win_w: int = 240,
    step: int = 160,
    ocr_node: str = "WXQ_DynamicOCR",
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """先整条快读，再在重叠滑窗中补扫（参考 MaaAssistantWZWXQ 防止满手牌/亮背景拍卖漏字）。"""
    x0, y0, total_w, h = roi
    all_items = _ocr_all_in_roi(context, image, roi, ocr_node=ocr_node)
    seen = list(all_items)
    for sx in range(x0, x0 + total_w - 60, step):
        w = min(win_w, x0 + total_w - sx)
        if w < 80:
            break
        for text, box in _ocr_all_in_roi(context, image, [sx, y0, w, h], ocr_node=ocr_node):
            cx = box[0] + box[2] // 2
            if not any(_norm(t) == _norm(text) and abs((b[0] + b[2] // 2) - cx) < 45 for t, b in seen):
                seen.append((text, box))
    return seen


def _is_forge_wheel_open(context: Context, image, ocr_node: str) -> bool:
    """严格确认四选一铸造轮盘已展开（限定 x>=265 排除左侧详情栏，并排除技能详情弹窗「简述展示」误触）。"""
    if (
        _ocr_box_in_roi(context, image, [260, 100, 320, 120], expected="简述展示", ocr_node=ocr_node)
        is not None
    ):
        return False
    return (
        _ocr_box_in_roi(
            context,
            image,
            FORGE_WHEEL_TEXT_ROI,
            expected=FORGE_WHEEL_TEXT_PATTERN,
            ocr_node=ocr_node,
        )
        is not None
    )


def _has_designate_banner(context: Context, image, ocr_node: str) -> bool:
    """Detect top banner 「请指定英雄使用」 for two-stage equip/spell targeting."""
    return (
        _ocr_box_in_roi(
            context,
            image,
            ROI_DESIGNATE,
            expected="(指定|英雄使用)",
            ocr_node=ocr_node,
        )
        is not None
    )


def _is_hero_panel_open(context: Context, image, ocr_node: str) -> bool:
    return (
        _ocr_box_in_roi(
            context,
            image,
            ROI_HERO_PANEL,
            expected="(剩余|关注|出售)",
            ocr_node=ocr_node,
        )
        is not None
    )


def _read_hero_panel_name(context: Context, image, ocr_node: str) -> str:
    """读取左侧英雄详情面板中的英雄名（ROI_UNIT_PANEL_NAME，来自 MaaAssistantWZWXQ）。"""
    entries = _ocr_all_in_roi(context, image, ROI_UNIT_PANEL_NAME, ocr_node=ocr_node)
    if not entries:
        return ""
    entries.sort(key=lambda item: item[1][0])
    return "".join(t for t, _ in entries).strip()


def _is_shop_open(context: Context, image, ocr_node: str) -> bool:
    return (
        _ocr_box_in_roi(
            context, image, SHOP_OPEN_CHECK_ROI, expected="刷新", ocr_node=ocr_node
        )
        is not None
    )


def _ensure_shop_closed(context: Context, image, ocr_node: str):
    """通过按住右下角能量圆盘 (1195, 652) 稳定收起商店（备战/战斗通用，永不误点开战）。"""
    if _is_shop_open(context, image, ocr_node):
        _tap_hold(context, *BTN_SHOP_TOGGLE, hold=0.10, delay=0.50)
        return _get_screenshot(context, fresh=True)
    return image


def _ensure_shop_open(context: Context, image, ocr_node: str):
    """通过按住右下角能量圆盘 (1195, 652) 稳定打开商店（备战/战斗通用，永不误点开战）。"""
    if not _is_shop_open(context, image, ocr_node):
        _tap_hold(context, *BTN_SHOP_TOGGLE, hold=0.10, delay=0.50)
        return _get_screenshot(context, fresh=True)
    return image


def _complete_designate_if_needed(
    context: Context,
    ocr_node: str,
    fallback_tile: Optional[tuple[int, int]] = None,
) -> bool:
    """两段式交互补点：拖出装备或指定效果牌后若出现「请指定英雄使用」，补点高亮目标英雄。"""
    time.sleep(0.18)
    fresh = _get_screenshot(context, fresh=True)
    if not _has_designate_banner(context, fresh, ocr_node):
        return False
    tile = find_board_white_tile(fresh, shop_open=False) or fallback_tile
    if tile is None:
        return False
    tx, ty = _board_drop((tile[0], max(240, tile[1] - 25)))
    print(f"[wxq_follow_ai_recommend] Detected '请指定英雄使用'; tapping target hero at ({tx}, {ty})")
    _tap_hold(context, tx, ty, hold=0.09, delay=0.32)
    return True


def _match_score(
    target: str,
    observed: str,
    max_observed_len: int = 12,
    strict_title: bool = False,
) -> int:
    if strict_title and any(p in (observed or "") for p in ("，", "。", "、", "！", "？", ",", ".", "；", ";")):
        return 0
    t = _norm(target)
    o = _norm(observed)
    if not t or not o:
        return 0
    if strict_title:
        # 三选一卡名严格拒绝长描述句/灵宝推荐理由气泡（如 '孙尚香跟阵容相关，可能能'）
        if len(o) > max(max_observed_len, len(t) + 3):
            return 0
    elif len(o) > max_observed_len and t not in o:
        return 0
    if t == o:
        return 1000
    if len(o) >= 2 and o in t:
        return 700 + len(o) * 20 + (100 if t.startswith(o) else 0)
    if len(t) >= 2 and t in o:
        return 750 + len(t) * 20
    if len(o) <= len(t) + 2:
        common = sum(1 for ch in set(o) if ch in t)
        if common >= 2 or (len(t) <= 2 and common >= 1 and len(o) <= 3):
            return common * 120
    return 0


def _find_best_text_box_in_entries(
    entries: list[tuple[str, tuple[int, int, int, int]]],
    target_name: str,
    max_observed_len: int = 12,
    strict_title: bool = False,
) -> Optional[tuple[str, tuple[int, int, int, int]]]:
    best: Optional[tuple[int, str, tuple[int, int, int, int]]] = None
    for text, box in entries:
        score = _match_score(
            target_name,
            text,
            max_observed_len=max_observed_len,
            strict_title=strict_title,
        )
        if score > 0 and (best is None or score > best[0]):
            best = (score, text, box)
    if best is None:
        return None
    return best[1], best[2]


def _find_best_text_box_in_roi(
    context: Context,
    image,
    roi: list[int],
    target_name: str,
    ocr_node: str = "WXQ_DynamicOCR",
    max_observed_len: int = 12,
    use_sliding_fallback: bool = False,
    strict_title: bool = False,
) -> Optional[tuple[str, tuple[int, int, int, int]]]:
    entries = _ocr_all_in_roi(context, image, roi, ocr_node=ocr_node)
    hit = _find_best_text_box_in_entries(
        entries,
        target_name,
        max_observed_len=max_observed_len,
        strict_title=strict_title,
    )
    if hit is not None or not use_sliding_fallback:
        return hit
    sliding_entries = _ocr_sliding_strip(context, image, roi, ocr_node=ocr_node)
    return _find_best_text_box_in_entries(
        sliding_entries,
        target_name,
        max_observed_len=max_observed_len,
        strict_title=strict_title,
    )


def _find_settled_choice_box(
    context: Context,
    image,
    target_name: str,
    ocr_node: str = "WXQ_DynamicOCR",
    max_wait: float = 1.0,
) -> Optional[tuple[str, tuple[int, int, int, int]]]:
    """参考 MaaAssistantWZWXQ settle_card_pick：等三选一飞入铺开停稳（连续两帧 ±8px 内）再点击，防动画中途点错隔壁卡！

    分 3 个卡列独立扫描标题区（兼顾普通卡 y=180..255 与天赋卡 y=325..390），彻底避免 PaddleOCR 合并跨卡标题或误扫下方气泡。
    """
    slot_rois = [
        [200, 175, 315, 215],
        [490, 175, 300, 215],
        [765, 175, 325, 215],
    ]

    def _scan_once(img):
        entries: list[tuple[str, tuple[int, int, int, int]]] = []
        for sroi in slot_rois:
            entries.extend(_ocr_all_in_roi(context, img, sroi, ocr_node=ocr_node))
        return _find_best_text_box_in_entries(entries, target_name, max_observed_len=9, strict_title=True)

    first = _scan_once(image)
    if first is None:
        return None

    prev_cx = first[1][0] + first[1][2] // 2
    prev_cy = first[1][1] + first[1][3] // 2
    best = first
    deadline = time.time() + max_wait
    while time.time() < deadline:
        time.sleep(0.14)
        nxt_img = _get_screenshot(context, fresh=True)
        cur = _scan_once(nxt_img)
        if cur is None:
            continue
        cx = cur[1][0] + cur[1][2] // 2
        cy = cur[1][1] + cur[1][3] // 2
        best = cur
        if abs(cx - prev_cx) <= 8 and abs(cy - prev_cy) <= 8:
            return cur
        prev_cx, prev_cy = cx, cy
    return best


def _wait_hero_panel_open(
    context: Context,
    ocr_node: str,
    polls: int = 3,
    interval: float = 0.18,
):
    """参考 MaaAssistantWZWXQ _tap_read_unit：轮询等待可能弹出较慢的左侧英雄详情面板，避免面板后弹出遮住棋子。"""
    for _ in range(polls):
        time.sleep(interval)
        img = _get_screenshot(context, fresh=True)
        if _is_hero_panel_open(context, img, ocr_node):
            return img
    return None


def _find_equip_card_in_hand(context: Context, image, ocr_node: str) -> Optional[tuple[int, int]]:
    """精准识别手牌装备：112件装备字典 + 显式排除118名英雄 + 装备暗底视觉校验，绝不再把英雄牌当装备拖！"""
    glow_equip = find_glowing_hand_card(image, prefer_equip_visual=True)
    hand_entries = _ocr_all_in_roi(context, image, HAND_CARDS_ROI, ocr_node=ocr_node)

    equip_candidates: list[tuple[int, int]] = []
    hero_xs: list[int] = []
    for text, box in hand_entries:
        cx = int(box[0] + box[2] / 2)
        if _is_known_hero_name(text):
            hero_xs.append(cx)
            continue
        if _is_known_equip_name(text):
            equip_candidates.append((cx, max(625, int(box[1] - 25))))

    # 若整条 OCR 没读到装备名（满手牌叠放），用滑窗补扫手牌条
    if not equip_candidates:
        for text, box in _ocr_sliding_strip(context, image, HAND_CARDS_ROI, ocr_node=ocr_node):
            cx = int(box[0] + box[2] / 2)
            if _is_known_hero_name(text):
                hero_xs.append(cx)
                continue
            if _is_known_equip_name(text):
                equip_candidates.append((cx, max(625, int(box[1] - 25))))

    if equip_candidates and glow_equip is not None:
        equip_candidates.sort(key=lambda pt: abs(pt[0] - glow_equip[0]))
        if abs(equip_candidates[0][0] - glow_equip[0]) <= 80:
            return equip_candidates[0]

    if equip_candidates:
        return equip_candidates[0]

    # 兜底仅接受同时通过“装备暗底特征”且不在已识别英雄坐标附近的发光手牌
    if glow_equip is not None and not any(abs(glow_equip[0] - hx) < 55 for hx in hero_xs):
        return glow_equip
    return None


def _extract_top_line_text(entries: list[tuple[str, tuple[int, int, int, int]]]) -> str:
    if not entries:
        return ""
    min_y = min(box[1] for _, box in entries)
    top_line = [item for item in entries if item[1][1] <= min_y + 18]
    top_line.sort(key=lambda item: item[1][0])
    return "".join(t for t, _ in top_line).strip()


def _is_talent_showcase_overlay(context: Context, image, ocr_node: str) -> bool:
    """Detect the post-selection talent showcase overlay (升级 at y=610..700 and no center 刷新)."""
    has_showcase_upgrade = (
        _ocr_box_in_roi(context, image, [130, 610, 90, 90], expected="升级", ocr_node=ocr_node)
        is not None
    )
    if not has_showcase_upgrade:
        return False
    has_talent_refresh = (
        _ocr_box_in_roi(context, image, ROI_TALENT_REFRESH, expected="刷新", ocr_node=ocr_node)
        is not None
    )
    return not has_talent_refresh


def _locate_board_hero_by_name(
    context: Context,
    image,
    target_name: str,
    ocr_node: str,
    close_after: bool = True,
) -> Optional[tuple[int, int]]:
    """当目标英雄位于最下排、脚下高亮格被手牌遮挡时，按头顶等级徽章逐个短点核名定位真实坐标！"""
    bodies = find_board_hero_bodies(image)
    for bx, by in bodies:
        _tap(context, bx, by, delay=0.05)
        panel_img = _wait_hero_panel_open(context, ocr_node, polls=2, interval=0.16)
        if panel_img is not None:
            pname = _read_hero_panel_name(context, panel_img, ocr_node)
            if _match_score(target_name, pname) > 0:
                print(f"[wxq_follow_ai_recommend] Badge-scan located '{pname}' == '{target_name}' at ({bx}, {by})")
                if close_after:
                    _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.18)
                return (bx, by)
            _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.14)
    return None


def _try_open_and_pick_forge(context: Context, image, ocr_node: str) -> bool:
    """打开（如未展开）并点击四选一铸造轮盘中的推荐白环装备（排除黑色等级徽章）。"""
    hero_tile = find_board_white_tile(image, shop_open=False)
    wheel_open = _is_forge_wheel_open(context, image, ocr_node)

    if not wheel_open:
        # 路径 A：直接按住点击英雄等级徽章正下方带白环的小装备图标
        if hero_tile is not None:
            icon_pt = find_unforged_equip_icon(image, hero_tile)
            if icon_pt is not None:
                print(f"[wxq_follow_ai_recommend] Forge wheel closed; hold-tapping glowing equip icon at {icon_pt}")
                _tap_hold(context, icon_pt[0], icon_pt[1], hold=0.10, delay=0.35)
                image = _get_screenshot(context, fresh=True)
                wheel_open = _is_forge_wheel_open(context, image, ocr_node)

        # 路径 B（兜底）：短点高亮英雄；若打开左侧详情栏，依次按住点击左侧装备槽弹出四选一轮盘
        if not wheel_open and hero_tile is not None:
            hx, hy = _board_drop((hero_tile[0], max(240, hero_tile[1] - 25)))
            print(f"[wxq_follow_ai_recommend] Forge still closed; tapping hero at ({hx}, {hy})")
            _tap(context, hx, hy, delay=0.28)
            image = _get_screenshot(context, fresh=True)
            wheel_open = _is_forge_wheel_open(context, image, ocr_node)

        if not wheel_open and _is_hero_panel_open(context, image, ocr_node):
            for slot in LEFT_PANEL_EQUIP_SLOTS:
                print(f"[wxq_follow_ai_recommend] Trying left-panel equip slot {slot} to open forge wheel")
                _tap_hold(context, slot[0], slot[1], hold=0.10, delay=0.28)
                image = _get_screenshot(context, fresh=True)
                wheel_open = _is_forge_wheel_open(context, image, ocr_node)
                if wheel_open:
                    break

    if wheel_open:
        ring = find_forge_white_circle(image, hero_tile=hero_tile)
        if ring is not None:
            print(f"[wxq_follow_ai_recommend] Forge wheel OPEN; hold-tapping white ring at {ring}")
            _tap_hold(context, ring[0], ring[1], hold=0.09, delay=0.25)
            return True
        txt_hit = _ocr_box_in_roi(
            context, image, FORGE_WHEEL_TEXT_ROI, expected=FORGE_WHEEL_TEXT_PATTERN, ocr_node=ocr_node
        )
        if txt_hit:
            _, box = txt_hit
            fx, fy = int(box[0] + box[2] / 2), int(box[1] + box[3] / 2)
            print(f"[wxq_follow_ai_recommend] Forge wheel OPEN (edge fallback); clicking ({fx}, {fy})")
            _tap_hold(context, fx, fy, hold=0.09, delay=0.25)
            return True
    return False


def _execute_hint(
    context: Context,
    image,
    hint: str,
    ocr_node: str,
) -> bool:
    """Execute a single parsed AI hint text. Always driven by text first, then verified visual target."""

    if any(kw in hint for kw in _WAIT_KEYWORDS):
        return False

    # 1. 升级棋手（先确认没有英雄详情面板挡住左下角，防止误点出售）
    if "升级棋手" in hint:
        if _is_hero_panel_open(context, image, ocr_node):
            _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.20)
            image = _get_screenshot(context, fresh=True)
        found = _ocr_box_in_roi(
            context, image, UPGRADE_BTN_ROI, expected="升级", ocr_node=ocr_node
        )
        if found:
            _, box = found
            tx = max(35, int(box[0] + box[2] / 2) - 24)
            ty = int(box[1] + box[3] / 2)
            _tap(context, tx, ty)
            return True
        return False

    # 2. 准备开战
    if "准备开战" in hint or hint == "开战":
        found = _ocr_box_in_roi(
            context, image, READY_BTN_ROI, expected="(开战|准备)", ocr_node=ocr_node
        )
        if found:
            _, box = found
            _tap(context, int(box[0] + box[2] / 2), int(box[1] + box[3] / 2))
        elif _is_shop_open(context, image, ocr_node):
            _tap(context, *READY_OPEN_POS)
        else:
            _tap(context, *READY_CLOSED_POS)
        return True

    # 3a. 打开天赋/效果牌选择 & 刷新天赋（必须在「刷新商店」之前拦截！）
    if ("打开" in hint and ("天赋" in hint or "选择" in hint)) or "天赋未领取" in hint:
        print(f"[wxq_follow_ai_recommend] Open pending selection via BTN_SHOP_TOGGLE for '{hint}'")
        _tap_hold(context, *BTN_SHOP_TOGGLE, hold=0.10, delay=0.50)
        return True

    if "刷新天赋" in hint:
        used_up = _ocr_box_in_roi(
            context, image, ROI_TALENT_REFRESH, expected="已用完", ocr_node=ocr_node
        )
        if used_up is not None:
            print("[wxq_follow_ai_recommend] Talent refresh already exhausted ('刷新次数已用完').")
            return False
        ref_hit = _ocr_box_in_roi(
            context, image, ROI_TALENT_REFRESH, expected="刷新", ocr_node=ocr_node
        )
        if ref_hit:
            _, box = ref_hit
            rx, ry = int(box[0] + box[2] / 2), int(box[1] + box[3] / 2)
            print(f"[wxq_follow_ai_recommend] Clicking talent refresh button at ({rx}, {ry})")
            _tap_hold(context, rx, ry, hold=0.10, delay=0.35)
            return True
        print(f"[wxq_follow_ai_recommend] Fallback talent refresh at {BTN_TALENT_REFRESH}")
        _tap_hold(context, *BTN_TALENT_REFRESH, hold=0.10, delay=0.35)
        return True

    # 3b. 打开 / 关闭 / 锁定商店（统一走右下角能量圆盘 hold-tap，备战/战斗通用，永不误点开战！）
    if "打开商店" in hint or "打开商" in hint:
        _ensure_shop_open(context, image, ocr_node)
        return True

    if "关闭商店" in hint or "关闭商" in hint:
        _ensure_shop_closed(context, image, ocr_node)
        return True

    if "锁定商店" in hint or "锁定" in hint:
        if _is_shop_open(context, image, ocr_node):
            _tap(context, *BTN_LOCK)
        return True

    # 4. 刷新商店（已排在刷新天赋之后，绝不再把天赋页关掉）
    if "刷新" in hint:
        image = _ensure_shop_open(context, image, ocr_node)
        ref_hit = _ocr_box_in_roi(
            context, image, SHOP_OPEN_CHECK_ROI, expected="刷新", ocr_node=ocr_node
        )
        if ref_hit:
            _, box = ref_hit
            _tap(context, int(box[0] + box[2] / 2), int(box[1] + box[3] / 2))
        else:
            _tap(context, *BTN_REFRESH)
        return True

    # 5. 铸造装备（优先点击英雄等级徽章下方发光白环小装备图标展开四选一，再点过滤等级徽章后的推荐白环）
    if "铸造" in hint or "造成" in hint:
        image = _ensure_shop_closed(context, image, ocr_node)
        return _try_open_and_pick_forge(context, image, ocr_node)

    # 6. 转移装备（转移<源>装备→<目标>：按名精准定位目标与源英雄 + 点击源英雄前后帧差分抓取悬浮装备圆球！）
    if "转移" in hint and "装备" in hint:
        image = _ensure_shop_closed(context, image, ocr_node)
        if _is_hero_panel_open(context, image, ocr_node):
            _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.20)
            image = _get_screenshot(context, fresh=True)

        m_tr = re.search(r"转移([\u4e00-\u9fff]+)装备[→\->]+([\u4e00-\u9fff]+)", hint)
        src_name = m_tr.group(1) if m_tr else ""
        dst_name = m_tr.group(2) if m_tr else ""

        # Step A：优先通过徽章核名确定目标英雄坐标（因为点击源英雄前，目标英雄通常没有白色高亮格！）
        dst_pt: Optional[tuple[int, int]] = None
        if dst_name:
            dst_pt = _locate_board_hero_by_name(context, image, dst_name, ocr_node, close_after=True)
            if dst_pt is not None:
                image = _get_screenshot(context, fresh=True)

        # Step B：定位源英雄并保持其选中态（使悬浮装备圆球弹出），记录点击前帧用于差分找球
        before_img = image
        src_pt: Optional[tuple[int, int]] = None
        src_tile = find_board_white_tile(before_img, shop_open=False, prefer_hollow=True)
        if src_tile is not None:
            # 吸附到最近我方英雄身体，避免点偏空地
            bodies = find_board_hero_bodies(before_img)
            cand_pt = _board_drop((src_tile[0], max(240, src_tile[1] - 25)))
            near = [b for b in bodies if abs(b[0] - src_tile[0]) <= 75 and abs(b[1] - src_tile[1]) <= 95]
            if near:
                cand_pt = min(near, key=lambda b: abs(b[0] - src_tile[0]) + abs(b[1] - src_tile[1]))
            _tap(context, cand_pt[0], cand_pt[1], delay=0.05)
            p_img = _wait_hero_panel_open(context, ocr_node, polls=2, interval=0.16)
            if p_img is not None:
                pname = _read_hero_panel_name(context, p_img, ocr_node)
                if (not src_name) or _match_score(src_name, pname) > 0:
                    src_pt = cand_pt
                else:
                    _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.18)
                    before_img = _get_screenshot(context, fresh=True)

        if src_pt is None and src_name:
            src_pt = _locate_board_hero_by_name(context, before_img, src_name, ocr_node, close_after=False)
        if src_pt is None:
            return False

        time.sleep(0.15)
        after_img = _get_screenshot(context, fresh=True)
        if dst_pt is None:
            dst_tile = find_board_white_tile(after_img, exclude_center=src_pt, exclude_radius=85, shop_open=False)
            if dst_tile is None:
                _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.18)
                return False
            dst_pt = _board_drop((dst_tile[0], max(240, dst_tile[1] - 25)))

        equip_pos = (
            find_transfer_equip_orb(before_img, after_img, src_pt)
            or find_unforged_equip_icon(after_img, src_pt)
            or (max(310, src_pt[0] - 95), max(140, src_pt[1] - 55))
        )
        print(
            f"[wxq_follow_ai_recommend] Transfer equip '{hint}': "
            f"src={src_pt} equip_orb={equip_pos} -> dst={dst_pt}"
        )
        _drag(context, equip_pos, _board_drop(dst_pt), from_hand=False)
        return True

    # 7. 给<英雄>穿戴装备 / 为<英雄>替换<装备>（满三件装备时拖入手牌新装并点选推荐替换白环）
    if "穿戴装备" in hint or ("穿戴" in hint and "装备" in hint) or "替换" in hint:
        is_replace = "替换" in hint
        image = _ensure_shop_closed(context, image, ocr_node)
        card_pos = _find_equip_card_in_hand(context, image, ocr_node)
        if card_pos:
            tile = find_board_white_tile(image, shop_open=False)
            hero_verified = False
            if tile is None:
                # 若目标英雄站在最下排导致脚下白格被手牌遮挡（如 frame_0442 给盾山穿戴装备），按等级徽章核名定位目标英雄！
                m_hero = re.search(r"[给为]([\u4e00-\u9fff]+?)(?:穿戴|替换)", hint)
                if m_hero:
                    hero_pt = _locate_board_hero_by_name(context, image, m_hero.group(1), ocr_node, close_after=True)
                    if hero_pt is not None:
                        tile = hero_pt
                        hero_verified = True
                        image = _get_screenshot(context, fresh=True)
            if tile is not None:
                dst_pt = _board_drop(tile) if hero_verified else _board_drop((tile[0], max(240, tile[1] - 28)))
            else:
                dst_pt = BOARD_DROP_SLOTS[0]
            drop = _drag(
                context,
                card_pos,
                dst_pt,
                from_hand=True,
                dynamic_target_check=(tile is None),
                aim_hero_body=True,
            )
            action_tag = "ReplaceEquip" if is_replace else "Equip"
            print(f"[wxq_follow_ai_recommend] {action_tag} {card_pos} -> {drop} for '{hint}'")
            _complete_designate_if_needed(context, ocr_node, fallback_tile=tile or drop)
            time.sleep(0.30 if is_replace else 0.18)
            after_eq = _get_screenshot(context, fresh=True)
            if is_replace:
                # 满装替换：先检替换确认按钮，再检高亮白环（指向建议替换的旧装备）
                rep_btn = _ocr_box_in_roi(
                    context, after_eq, [260, 180, 760, 380], expected="(替换|确认替换)", ocr_node=ocr_node
                )
                if rep_btn:
                    _, rbox = rep_btn
                    rx, ry = int(rbox[0] + rbox[2] / 2), int(rbox[1] + rbox[3] / 2)
                    print(f"[wxq_follow_ai_recommend] ReplaceEquip confirm button at ({rx}, {ry})")
                    _tap_hold(context, rx, ry, hold=0.09, delay=0.28)
                    after_eq = _get_screenshot(context, fresh=True)
                else:
                    ring = find_forge_white_circle(after_eq, hero_tile=tile)
                    if ring is not None:
                        print(f"[wxq_follow_ai_recommend] ReplaceEquip clicking recommended old-equip white ring at {ring}")
                        _tap_hold(context, ring[0], ring[1], hold=0.09, delay=0.28)
                        after_eq = _get_screenshot(context, fresh=True)
            if _is_forge_wheel_open(context, after_eq, ocr_node):
                _try_open_and_pick_forge(context, after_eq, ocr_node)
            return True
        print(f"[wxq_follow_ai_recommend] No valid equip card found in hand for '{hint}' (refused to drag hero card).")
        return False

    # 8a. 英雄指定连线（如“李元芳指定→李信”：先验源英雄正身防止误拖亚瑟；靠左则右移到空位避开详情栏遮挡；支持按名定位目标英雄！）
    if "指定" in hint:
        image = _ensure_shop_closed(context, image, ocr_node)
        if _is_hero_panel_open(context, image, ocr_node):
            _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.20)
            image = _get_screenshot(context, fresh=True)

        m_as = re.search(r"([\u4e00-\u9fff]+)指定[→\->]+([\u4e00-\u9fff]+)", hint)
        src_name = m_as.group(1) if m_as else ""
        dst_name = m_as.group(2) if m_as else ""

        src_pt: Optional[tuple[int, int]] = None
        src_tile = find_board_white_tile(image, shop_open=False, prefer_hollow=True)
        if src_tile is not None:
            bodies = find_board_hero_bodies(image)
            cand_pt = _board_drop((src_tile[0], max(240, src_tile[1] - 25)))
            near = [b for b in bodies if abs(b[0] - src_tile[0]) <= 75 and abs(b[1] - src_tile[1]) <= 95]
            if near:
                cand_pt = min(near, key=lambda b: abs(b[0] - src_tile[0]) + abs(b[1] - src_tile[1]))
            if src_name:
                _tap(context, cand_pt[0], cand_pt[1], delay=0.05)
                p_img = _wait_hero_panel_open(context, ocr_node, polls=2, interval=0.16)
                if p_img is not None:
                    pname = _read_hero_panel_name(context, p_img, ocr_node)
                    if _match_score(src_name, pname) > 0:
                        src_pt = cand_pt
                    _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.18)
                    image = _get_screenshot(context, fresh=True)
            else:
                src_pt = cand_pt

        if src_pt is None and src_name:
            src_pt = _locate_board_hero_by_name(context, image, src_name, ocr_node, close_after=True)
            if src_pt is not None:
                image = _get_screenshot(context, fresh=True)
        if src_pt is None:
            return False

        # 若源英雄靠左（x < 460），点开后左侧英雄详情面板(x=40..300)会遮住左侧白色准星 -> 先右移至空闲右侧格！
        if src_pt[0] < 460:
            safe_dst = _pick_unoccupied_slot(image, ASSIGN_RIGHT_SAFE_SLOTS, _REPEAT_COUNT)
            print(
                f"[wxq_follow_ai_recommend] Assign '{hint}': src {src_pt} too far left (blocked by hero panel); "
                f"moving right to unoccupied {safe_dst} first!"
            )
            _drag(context, _board_drop(src_pt), safe_dst, from_hand=False)
            time.sleep(0.24)
            image = _get_screenshot(context, fresh=True)
            src_pt = safe_dst

        # 先记录目标英雄位置（防止目标英雄在最下排被手牌遮挡导致白格不可见）
        dst_pt: Optional[tuple[int, int]] = None
        if dst_name:
            dst_pt = _locate_board_hero_by_name(context, image, dst_name, ocr_node, close_after=True)
            if dst_pt is not None:
                image = _get_screenshot(context, fresh=True)

        sx, sy = _board_drop(src_pt)
        _tap(context, sx, sy, delay=0.28)
        after_img = _get_screenshot(context, fresh=True)
        crosshair = find_assign_crosshair(after_img, src_pt)
        if dst_pt is None:
            dst_tile = find_board_white_tile(
                after_img, exclude_center=src_pt, exclude_radius=75, shop_open=False
            )
            if dst_tile is not None:
                dst_pt = _board_drop((dst_tile[0], max(240, dst_tile[1] - 25)))
        if dst_pt is not None:
            print(
                f"[wxq_follow_ai_recommend] Assign '{hint}': "
                f"src={src_pt} crosshair={crosshair} -> dst={dst_pt}"
            )
            _drag(context, crosshair, _board_drop(dst_pt), from_hand=False)
            return True
        return False

    # 8b. 移动 / 调整 / 交换棋子位置（修复 frame_0085 拖反：空心纯白框=起点英雄，实心半透明白格=终点空位！）
    if any(k in hint for k in ("移动", "调整", "交换", "换位")):
        image = _ensure_shop_closed(context, image, ocr_node)
        src_tile = find_board_white_tile(image, shop_open=False, prefer_hollow=True)
        if src_tile is None:
            return False
        dst_tile = find_board_white_tile(
            image, exclude_center=src_tile, exclude_radius=75, shop_open=False, prefer_hollow=False
        )
        if dst_tile is None:
            sx, sy = _board_drop((src_tile[0], max(240, src_tile[1] - 25)))
            _tap(context, sx, sy, delay=0.22)
            after_img = _get_screenshot(context, fresh=True)
            dst_tile = find_board_white_tile(
                after_img, exclude_center=src_tile, exclude_radius=75, shop_open=False, prefer_hollow=False
            )
        if dst_tile is not None:
            # 二次校验：用头顶黑色等级徽章判断哪一侧真站着英雄（避免实心格与空心框反了）
            badges = find_board_hero_bodies(image)
            src_has_hero = any(abs(bx - src_tile[0]) < 65 and abs(by - src_tile[1]) < 85 for bx, by in badges)
            dst_has_hero = any(abs(bx - dst_tile[0]) < 65 and abs(by - dst_tile[1]) < 85 for bx, by in badges)
            if dst_has_hero and not src_has_hero:
                src_tile, dst_tile = dst_tile, src_tile
            src_pt = _board_drop((src_tile[0], max(240, src_tile[1] - 25)))
            dst_y = BOARD_DROP_MAX_Y if dst_tile[1] >= 525 else dst_tile[1]
            dst_pt = _board_drop((dst_tile[0], dst_y))
            print(f"[wxq_follow_ai_recommend] Move hero '{hint}': {src_pt} -> {dst_pt}")
            _drag(context, src_pt, dst_pt, from_hand=False)
            return True
        return False

    # 9. 选择类（选择天赋<名> / 选择<名> / 选用<名>：分列严匹配短卡名 + 等飞入动画停稳再点，绝不点气泡或错点隔壁卡！）
    for prefix in ("选择天赋", "选择", "选用"):
        if hint.startswith(prefix):
            target_name = hint.replace(prefix, "", 1).strip()
            if target_name:
                found = _find_settled_choice_box(context, image, target_name, ocr_node=ocr_node)
                if found:
                    matched_text, box = found
                    base_cx = int(box[0] + box[2] / 2)
                    base_cy = int(box[1] + box[3] / 2)
                    # 普通三选一卡名在 y≈215，点卡面主体 y-45；天赋名在 y≈355，点卡名/图标区域
                    default_dy = -45 if base_cy < 275 else 0
                    dy = (default_dy, 0, -60)[min(max(_REPEAT_COUNT - 1, 0), 2)]
                    cx = base_cx
                    cy = max(120, min(520, base_cy + dy))
                    print(f"[wxq_follow_ai_recommend] Hold-tap settled choice '{matched_text}' for '{hint}' at ({cx}, {cy})")
                    _tap_hold(context, cx, cy, hold=0.10, delay=0.35)
                    if prefix == "选择天赋":
                        time.sleep(0.45)
                        _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.30)
                        check_img = _get_screenshot(context, fresh=True)
                        if _is_talent_showcase_overlay(context, check_img, ocr_node):
                            _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.25)
                    return True
            return False

    # 10. 拍卖出价（竞拍<名>：滑窗扫卡名带 -> 点卡面主体 y-60 -> 确认「出价」立即点；若被反选自动补点）
    for prefix in ("竞拍", "竟拍", "拍卖", "音拍", "竞", "拍"):
        if hint.startswith(prefix):
            target_name = hint.replace(prefix, "", 1).strip()
            if target_name:
                found = _find_best_text_box_in_roi(
                    context,
                    image,
                    AUCTION_NAME_ROI,
                    target_name,
                    ocr_node=ocr_node,
                    use_sliding_fallback=True,
                )
                if found:
                    matched_text, box = found
                    cx = int(box[0] + box[2] / 2)
                    cy = max(115, int(box[1] + box[3] / 2) + AUCTION_LOT_GRIP_DY)
                    print(f"[wxq_follow_ai_recommend] Select auction '{matched_text}' body at ({cx}, {cy})")
                    _tap_hold(context, cx, cy, hold=0.09, delay=0.35)
                    fresh = _get_screenshot(context, fresh=True)
                    bid_btn = _ocr_box_in_roi(
                        context, fresh, AUCTION_BID_BTN_ROI, expected="出价", ocr_node=ocr_node
                    )
                    if not bid_btn:
                        # 若拍品原先已被选中导致第一次点击将其取消选中，补点一次重新选中
                        _tap_hold(context, cx, cy, hold=0.09, delay=0.35)
                        fresh = _get_screenshot(context, fresh=True)
                        bid_btn = _ocr_box_in_roi(
                            context, fresh, AUCTION_BID_BTN_ROI, expected="出价", ocr_node=ocr_node
                        )
                    if bid_btn:
                        _, bbox = bid_btn
                        bx, by = int(bbox[0] + bbox[2] / 2), int(bbox[1] + bbox[3] / 2)
                        print(f"[wxq_follow_ai_recommend] Auction '出价' confirmed at ({bx}, {by})")
                        _tap_hold(context, bx, by, hold=0.09, delay=0.18)
                        return True
                    print("[wxq_follow_ai_recommend] Auction '出价' button not visible (preview phase); will retry.")
                    return False
            return False

    # 11. 购买 / 买 <名>
    for prefix in ("购买", "买"):
        if hint.startswith(prefix):
            target_name = hint.replace(prefix, "", 1).strip()
            if target_name:
                image = _ensure_shop_open(context, image, ocr_node)
                shop_hit = _find_best_text_box_in_roi(
                    context, image, SHOP_CARDS_ROI, target_name, ocr_node=ocr_node
                )
                if shop_hit:
                    matched_text, box = shop_hit
                    cx, cy = int(box[0] + box[2] / 2), int(box[1] + box[3] / 2)
                    print(f"[wxq_follow_ai_recommend] Buy '{matched_text}' for '{hint}' at ({cx}, {cy})")
                    _tap(context, cx, cy)
                    return True
            return False

    # 12. 出售 / 卖出 / 卖掉 <名>：
    #     - 12a 手牌粉红框：必须核对 hand_hit 文字也在红框附近（彻底杜绝 10 张满手牌溢出红框误卖古币！）；
    #     - 12b 场上红框（吸附至最近英雄身体防点空地）+ 12b2 全员徽章核名 -> 确认英雄名 == <名> 一键点垃圾桶出售！
    for prefix in ("出售", "卖出", "卖掉"):
        if hint.startswith(prefix):
            target_name = hint.replace(prefix, "", 1).strip()
            if target_name:
                red_hand = find_red_hand_card(image)
                hand_hit = _find_best_text_box_in_roi(
                    context, image, HAND_CARDS_ROI, target_name, ocr_node=ocr_node, use_sliding_fallback=True
                )
                # 12a. 手牌粉红出售框：严格核对目标卡名就在该红框附近（防满手牌「开战后删除」红框在「出售亚瑟」时误卖手牌！）
                if red_hand is not None and hand_hit is not None:
                    hx = int(hand_hit[1][0] + hand_hit[1][2] / 2)
                    if abs(hx - red_hand[0]) <= 95:
                        hy = max(625, int(hand_hit[1][1] - 25))
                        print(
                            f"[wxq_follow_ai_recommend] Sell HAND verified red-border '{target_name}' "
                            f"({hx}, {hy}) -> {SELL_ZONE_LEFT}"
                        )
                        _drag(context, (hx, hy), SELL_ZONE_LEFT, from_hand=True)
                        return True

                # 12b. 隐藏商店；若左侧英雄详情面板已开着，先直接核名出售（或关掉防遮挡左侧棋子！）
                image = _ensure_shop_closed(context, image, ocr_node)
                if _is_hero_panel_open(context, image, ocr_node):
                    open_name = _read_hero_panel_name(context, image, ocr_node)
                    if _match_score(target_name, open_name) > 0:
                        print(
                            f"[wxq_follow_ai_recommend] Hero panel ALREADY open & matches '{open_name}' == '{target_name}'; "
                            f"clicking panel sell button {HERO_PANEL_SELL_BTN}"
                        )
                        _tap_hold(context, *HERO_PANEL_SELL_BTN, hold=0.09, delay=0.22)
                        return True
                    print(f"[wxq_follow_ai_recommend] Closing unrelated open hero panel ('{open_name}') before board sell.")
                    _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.22)
                    image = _get_screenshot(context, fresh=True)

                bodies = find_board_hero_bodies(image)
                red_cands = find_board_red_candidates(image, max_candidates=3)
                unverified_fallback: Optional[tuple[int, int]] = None
                had_mismatch = False
                tried_pts: list[tuple[int, int]] = []
                for cand in red_cands:
                    # 将红框候选吸附到最近我方英雄身体（修复 frame_0205 出售蔡文姬点偏空地触发「未装备舞蹈」！）
                    near = [b for b in bodies if abs(b[0] - cand[0]) <= 80 and abs(b[1] - cand[1]) <= 95]
                    if near:
                        src_pt = min(near, key=lambda b: abs(b[0] - cand[0]) + abs(b[1] - cand[1]))
                    else:
                        src_pt = _board_drop((cand[0], max(240, cand[1] - 25)))
                    if any(abs(src_pt[0] - px) < 35 and abs(src_pt[1] - py) < 35 for px, py in tried_pts):
                        continue
                    tried_pts.append(src_pt)
                    _tap(context, src_pt[0], src_pt[1], delay=0.05)
                    panel_img = _wait_hero_panel_open(context, ocr_node, polls=3, interval=0.18)
                    if panel_img is not None:
                        panel_name = _read_hero_panel_name(context, panel_img, ocr_node)
                        if _match_score(target_name, panel_name) > 0:
                            print(
                                f"[wxq_follow_ai_recommend] Verified BOARD hero '{panel_name}' == '{target_name}' "
                                f"at {src_pt}; clicking panel sell button {HERO_PANEL_SELL_BTN}"
                            )
                            _tap_hold(context, *HERO_PANEL_SELL_BTN, hold=0.09, delay=0.22)
                            after_sell = _get_screenshot(context, fresh=True)
                            if _is_hero_panel_open(context, after_sell, ocr_node):
                                _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.22)
                                _drag(context, src_pt, SELL_ZONE_LEFT, from_hand=False)
                            return True
                        had_mismatch = True
                        print(
                            f"[wxq_follow_ai_recommend] SKIP mismatch BOARD candidate at {src_pt}: "
                            f"panel='{panel_name}' != target='{target_name}'"
                        )
                        _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.20)
                    else:
                        if unverified_fallback is None:
                            unverified_fallback = src_pt

                # 12b2. 若红框候选均不匹配（例如目标英雄在最下排、脚下红框被手牌完全遮挡，如 frame_0561 出售亚瑟），
                # 按我方所有英雄头顶黑色等级徽章逐一短点核名并一键垃圾桶出售！
                located = _locate_board_hero_by_name(context, image, target_name, ocr_node, close_after=False)
                if located is not None:
                    print(
                        f"[wxq_follow_ai_recommend] Badge-scan verified BOARD hero '{target_name}' at {located}; "
                        f"clicking panel sell button {HERO_PANEL_SELL_BTN}"
                    )
                    _tap_hold(context, *HERO_PANEL_SELL_BTN, hold=0.09, delay=0.22)
                    after_sell = _get_screenshot(context, fresh=True)
                    if _is_hero_panel_open(context, after_sell, ocr_node):
                        _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.22)
                        _drag(context, located, SELL_ZONE_LEFT, from_hand=False)
                    return True

                # 12c. 兜底：若手牌文字明确命中 <名>，卖该手牌
                if hand_hit:
                    hx = int(hand_hit[1][0] + hand_hit[1][2] / 2)
                    hy = max(625, int(hand_hit[1][1] - 25))
                    print(
                        f"[wxq_follow_ai_recommend] Sell HAND text-hit '{target_name}' "
                        f"({hx}, {hy}) -> {SELL_ZONE_LEFT}"
                    )
                    _drag(context, (hx, hy), SELL_ZONE_LEFT, from_hand=True)
                    return True

                # 12c2. 仅当场上确实查无此人且非已知英雄名（如被密排手牌遮字的装备/锦囊）时，才回退卖红框手牌
                if red_hand is not None and not _is_known_hero_name(target_name):
                    print(
                        f"[wxq_follow_ai_recommend] Sell HAND non-hero red-border fallback '{target_name}' "
                        f"{red_hand} -> {SELL_ZONE_LEFT}"
                    )
                    _drag(context, red_hand, SELL_ZONE_LEFT, from_hand=True)
                    return True

                # 12d. 严格安全闸门：仅当未发生核名冲突且场上未检出任何徽章时才允许单红框盲拖（绝不再误拖李元芳！）
                if unverified_fallback is not None and len(red_cands) == 1 and not had_mismatch and not bodies:
                    chk = _get_screenshot(context, fresh=True)
                    if _is_hero_panel_open(context, chk, ocr_node):
                        chk_name = _read_hero_panel_name(context, chk, ocr_node)
                        if _match_score(target_name, chk_name) > 0:
                            _tap_hold(context, *HERO_PANEL_SELL_BTN, hold=0.09, delay=0.22)
                            return True
                        _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.22)
                    print(
                        f"[wxq_follow_ai_recommend] Sell BOARD single red-tile '{target_name}' "
                        f"{unverified_fallback} -> {SELL_ZONE_LEFT}"
                    )
                    _drag(context, unverified_fallback, SELL_ZONE_LEFT, from_hand=False)
                    return True
            return False

    # 13. 升级<英雄名> / 上阵 / 使用 / 打出 / 部署 / 穿戴 / 装备 / 用
    # 顺序：先判三选一弹窗（修复锦囊三选一提示「使用赵云 / 使用4阶英雄」一直拖手牌的问题！）-> 手牌精确 OCR -> 真实发光手牌兜底
    for prefix in ("升级", "使用", "上阵", "打出", "部署", "穿戴", "装备", "用"):
        if hint.startswith(prefix):
            body = hint.replace(prefix, "", 1).strip()
            has_arrow = "→" in body
            card_name = body.split("→", 1)[0].strip() if has_arrow else body
            target_hero = body.split("→", 1)[1].strip() if has_arrow else ""
            if card_name:
                # 13a. 当非定向（无 →）且商店未打开时，若三选一弹窗里有精准短卡名（如锦囊开出「使用赵云 / 使用4阶英雄」），优先停稳后直接点击！
                if not has_arrow and prefix in ("使用", "打出", "用", "上阵") and not _is_shop_open(context, image, ocr_node):
                    choice_hit = _find_settled_choice_box(context, image, card_name, ocr_node=ocr_node)
                    if choice_hit:
                        matched_text, box = choice_hit
                        base_cx = int(box[0] + box[2] / 2)
                        base_cy = int(box[1] + box[3] / 2)
                        cy = max(120, base_cy - 45) if base_cy < 275 else base_cy
                        print(f"[wxq_follow_ai_recommend] Hold-tap 3-choice overlay '{matched_text}' for '{hint}' at ({base_cx}, {cy})")
                        _tap_hold(context, base_cx, cy, hold=0.10, delay=0.30)
                        return True

                if has_arrow or prefix in ("上阵", "升级", "穿戴", "装备"):
                    image = _ensure_shop_closed(context, image, ocr_node)

                hand_hit = _find_best_text_box_in_roi(
                    context,
                    image,
                    HAND_CARDS_ROI,
                    card_name,
                    ocr_node=ocr_node,
                    use_sliding_fallback=True,
                )
                if hand_hit:
                    src = (int(hand_hit[1][0] + hand_hit[1][2] / 2), max(625, int(hand_hit[1][1] - 25)))
                else:
                    src = find_glowing_hand_card(image, prefer_equip_visual=prefix in ("穿戴", "装备"))

                if src:
                    shop_open = _is_shop_open(context, image, ocr_node)
                    tile = find_board_white_tile(image, shop_open=shop_open)
                    hero_verified = False
                    # 13b. 定向效果牌（如「使用古币→李元芳」）：若目标英雄脚下无白格或被手牌遮挡（如 frame_0246），
                    # 直接按「→」后的英雄名做徽章核名定位，一次直达目标英雄，绝不再把古币喂给钟馗/亚瑟！
                    if has_arrow and target_hero and (tile is None or _REPEAT_COUNT >= 2):
                        hero_pt = _locate_board_hero_by_name(context, image, target_hero, ocr_node, close_after=True)
                        if hero_pt is not None:
                            tile = hero_pt
                            hero_verified = True
                            image = _get_screenshot(context, fresh=True)

                    is_spell_or_equip = has_arrow or prefix in ("使用", "打出", "用", "穿戴", "装备")
                    fallback = (
                        (640, 430)
                        if prefix in ("使用", "打出", "用")
                        else _pick_unoccupied_slot(image, BOARD_DROP_SLOTS, _REPEAT_COUNT)
                    )
                    if tile is not None and not (prefix == "上阵" and _REPEAT_COUNT >= 3):
                        if hero_verified:
                            dst_pt = _board_drop(tile)
                        elif is_spell_or_equip:
                            dst_pt = _board_drop((tile[0], max(240, tile[1] - 28)))
                        elif tile[1] >= 525:
                            # 修复最下排（尤其是最左下角透视梯形格）被截断到 541 再减 8 变成 533 落在上排边界外的问题！
                            adj_x = tile[0] - 8 if tile[0] < 360 else tile[0]
                            dst_pt = (adj_x, BOARD_DROP_MAX_Y)
                        else:
                            dst_pt = _board_drop(tile)
                    else:
                        dst_pt = fallback

                    drop = _drag(
                        context,
                        src,
                        dst_pt,
                        from_hand=True,
                        dynamic_target_check=(tile is None and is_spell_or_equip and not hero_verified),
                        aim_hero_body=is_spell_or_equip,
                    )
                    print(f"[wxq_follow_ai_recommend] SmartPlay '{card_name}' for '{hint}' {src} -> {drop}")
                    if is_spell_or_equip:
                        _complete_designate_if_needed(context, ocr_node, fallback_tile=tile or drop)
                    return True

                if _is_talent_showcase_overlay(context, image, ocr_node) or _is_hero_panel_open(context, image, ocr_node):
                    _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.25)
                    return True
            return False

    return False


@AgentServer.custom_action("wxq_refresh_data")
class WxqRefreshDataAction(CustomAction):
    """每次启动任务时自动刷新棋手胜率数据并打印 Top 5。"""

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        global _CURRENT_DATASET, _LAST_PRIMARY_HINT, _REPEAT_COUNT
        _LAST_PRIMARY_HINT = ""
        _REPEAT_COUNT = 0

        param = _parse_param(argv.custom_action_param)
        source_url = param.get("source_url") or None
        sort_by = str(param.get("sort_by") or "win_rate")

        dataset = refresh_commander_ranking(source_url=source_url)
        _CURRENT_DATASET = dataset

        top_list = dataset.sorted_commanders(sort_by=sort_by)[:5]
        summary = ", ".join(
            f"{c.name}(胜率{c.win_rate:.1f}%/前四{c.top4_rate:.1f}%/均排{c.avg_rank:.2f})"
            for c in top_list
        )
        print(
            f"[wxq_refresh_data] season={dataset.season} sort_by={sort_by} "
            f"updated_at={dataset.updated_at} top5=[{summary}]"
        )
        return True


@AgentServer.custom_action("wxq_select_best_commander")
class WxqSelectBestCommanderAction(CustomAction):
    """在选棋手界面通过 OCR 识别底部候选棋手，按榜单选择排名最高的一位并点击头像。"""

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        param = _parse_param(argv.custom_action_param)
        sort_by = str(param.get("sort_by") or "win_rate")
        candidate_rois = param.get("candidate_rois") or []
        ocr_node = str(param.get("ocr_node") or "WXQ_DynamicOCR")
        click_y = int(param.get("click_y") or 650)

        if not isinstance(candidate_rois, list) or not candidate_rois:
            return True

        image = _get_screenshot(context)
        if image is None:
            return True

        candidates: list[tuple[str, tuple[int, int]]] = []
        for roi in candidate_rois:
            if not isinstance(roi, list) or len(roi) != 4:
                continue
            hit = _ocr_box_in_roi(context, image, roi, ocr_node=ocr_node)
            if hit:
                text, box = hit
                cx = int(box[0] + box[2] / 2)
                candidates.append((text, (cx, click_y)))

        if not candidates:
            return True

        dataset = _get_dataset()
        picked = pick_best_candidate(candidates, dataset, sort_by=sort_by)
        if picked is None:
            return True

        best_text, (cx, cy), best_stat = picked
        if best_stat:
            print(
                f"[wxq_select_best_commander] Picked '{best_stat.name}' "
                f"(OCR='{best_text}', sort_by={sort_by}, win_rate={best_stat.win_rate}%) at ({cx}, {cy})"
            )
        else:
            print(
                f"[wxq_select_best_commander] No ranking match; fallback to '{best_text}' at ({cx}, {cy})"
            )

        _tap(context, cx, cy, delay=0.45)
        return True


@AgentServer.custom_action("wxq_follow_ai_recommend")
class WxqFollowAIRecommendAction(CustomAction):
    """优先提取右上角第一条提示文字，按文字目标结合高亮与提速拟人手势执行。"""

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        global _LAST_PRIMARY_HINT, _REPEAT_COUNT

        param = _parse_param(argv.custom_action_param)
        hint_roi = param.get("hint_roi") or AI_HINT_ROI
        backup_roi = param.get("backup_roi") or AI_BACKUP_HINT_ROI
        ocr_node = str(param.get("ocr_node") or "WXQ_DynamicOCR")

        image = _get_screenshot(context)
        if image is None:
            return True

        # 最高优先级：如果画面正挂着两段式横幅「请指定英雄使用」，立刻补点场上高亮目标英雄
        if _has_designate_banner(context, image, ocr_node):
            tile = find_board_white_tile(image, shop_open=False)
            if tile is not None:
                tx, ty = _board_drop((tile[0], max(240, tile[1] - 25)))
                print(f"[wxq_follow_ai_recommend] Pending '请指定英雄使用'; tapping highlighted hero at ({tx}, {ty})")
                _tap_hold(context, tx, ty, hold=0.09, delay=0.32)
                return True

        raw_hint = ""
        if argv.reco_detail:
            raw_list = getattr(argv.reco_detail, "all_results", None) or []
            entries = [
                (str(getattr(it, "text", "") or "").strip(), tuple(int(v) for v in it.box))
                for it in raw_list
                if getattr(it, "text", None) and getattr(it, "box", None) and len(it.box) == 4
            ]
            if entries:
                raw_hint = _extract_top_line_text(entries)
            elif argv.reco_detail.best_result:
                raw_hint = str(getattr(argv.reco_detail.best_result, "text", "") or "").strip()

        if not raw_hint:
            hint_entries = _ocr_all_in_roi(context, image, hint_roi, ocr_node=ocr_node)
            raw_hint = _extract_top_line_text(hint_entries)

        hint = _clean_hint(raw_hint)
        if not hint or any(kw in hint for kw in _WAIT_KEYWORDS):
            return True

        if hint == _LAST_PRIMARY_HINT:
            _REPEAT_COUNT += 1
        else:
            _LAST_PRIMARY_HINT = hint
            _REPEAT_COUNT = 1

        if _REPEAT_COUNT < 3:
            print(f"[wxq_follow_ai_recommend] Primary: '{hint}' (repeat={_REPEAT_COUNT})")
            acted = _execute_hint(context, image, hint, ocr_node)
            if not acted and not hint.startswith("选择天赋") and _is_talent_showcase_overlay(context, image, ocr_node):
                print("[wxq_follow_ai_recommend] Talent showcase overlay blocking; tapping (400, 60).")
                _tap(context, *TAP_CLOSE_BIG_CARD, delay=0.25)
            return True

        # 仅当右侧确有「备选」字样时才读第二行（杜绝把右侧天赋名如「升值」误当指令）
        has_backup_tag = (
            _ocr_box_in_roi(context, image, AI_BACKUP_TAG_ROI, expected="备选", ocr_node=ocr_node)
            is not None
        )
        if has_backup_tag:
            backup_entries = _ocr_all_in_roi(context, image, backup_roi, ocr_node=ocr_node)
            backup_hint = _clean_hint(_extract_top_line_text(backup_entries))
            if backup_hint and backup_hint != hint and not any(kw in backup_hint for kw in _WAIT_KEYWORDS):
                print(
                    f"[wxq_follow_ai_recommend] Primary '{hint}' stuck ({_REPEAT_COUNT}x); "
                    f"trying backup: '{backup_hint}'"
                )
                if _execute_hint(context, image, backup_hint, ocr_node):
                    _REPEAT_COUNT = 0
                    return True

        if _REPEAT_COUNT % 2 == 1:
            _execute_hint(context, image, hint, ocr_node)
        return True
