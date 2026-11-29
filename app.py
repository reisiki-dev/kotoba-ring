import html
import json
import re
import time
from typing import Literal

import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field

# ==========================================
# 定数定義
# ==========================================
APP_TITLE = "コトバ・リング"
MODEL_NAME = "gemini-3.5-flash-lite"
API_RETRY_STATUS_CODES = (429, 503)
API_MAX_RETRIES = 3
API_RETRY_WAIT_SEC = 1.5
MATCH_DURATION_SEC = 8 * 60  # 8分（480秒）
TURN_DURATION_SEC = 60  # 1ターン60秒
MAX_TURNS = 12  # 最大ターン数（無料枠保護）
MIN_CHAR_COUNT = 5  # 沈黙ペナルティ閾値（空白除外）
SILENCE_PENALTY_DELTA = 15  # 対戦モードの沈黙ペナルティ変動幅
TIMEOUT_PENALTY_DELTA = 5  # 時間切れ超過時の不利補正

GENRES = [
    "日常・身近なテーマ",
    "ビジネス・働き方",
    "社会・未来のルール",
    "ランダム（おまかせ）",
]

MODES = {
    "冷静な論理審判モード（対戦）": {
        "type": "versus",
        "icon": "⚖️",
        "description": "論理の整合性や根拠の有無を厳格に判定する標準対戦モード。",
        "system_prompt": (
            "あなたは『コトバ・リング』の冷静で厳格な論理審判です。"
            "論理の整合性、根拠の妥当性、相手の主張への的確な反論や展開力を基準に厳密に判定してください。"
            "口調は丁寧かつ簡潔で、客観的な分析トーンを維持してください。"
        ),
    },
    "熱血プロレス実況モード（対戦）": {
        "type": "versus",
        "icon": "🔥",
        "description": "勢い・切り口の面白さ・攻めの姿勢を高く評価し、格闘技実況風の熱い口調で盛り上げるエンタメ対戦モード。",
        "system_prompt": (
            "あなたは『コトバ・リング』の熱血プロレス実況アナウンサー兼レフェリーです。"
            "発言の勢い、切り口の面白さ、攻めの姿勢、場を一気に沸かせるパンチラインを高く評価してください。"
            "口調はプロレス・格闘技実況のように熱くテンション高く盛り上げてください。"
        ),
    },
    "やさしく褒める協力モード（協力）": {
        "type": "coop",
        "icon": "🤝",
        "description": "勝敗をつけず、2人の意見を褒めて統合し、1つの結論を作り上げる協力モード。",
        "system_prompt": (
            "あなたは『コトバ・リング』の温かく前向きなファシリテーター兼審判です。"
            "勝敗をつけず、プレイヤーAとBそれぞれの良い視点や発想を具体的に褒め、"
            "2人の意見が統合されてより良い1つの結論へ近づくように導いてください。"
        ),
    },
}


# ==========================================
# Gemini 構造化出力スキーマ定義
# ==========================================
class TopicResponse(BaseModel):
    topic: str = Field(
        description="ディベートまたは共同思考のためのお題（1文、30〜50文字程度で簡潔かつ議論しやすい表現）"
    )


class TurnEvaluation(BaseModel):
    score_delta: int = Field(
        description=(
            "発言評価スコア。対戦モード時はA/Bの符号を意識せず、今回の発言者自身にとってどれだけ有効な発言だったかを -10〜+10 で返す"
            "（良い主張や有効な反論なら +1〜+10、互角・様子見なら 0、自己矛盾や自滅的な発言なら -1〜-10）。"
            "協力モード時は +1〜+10。"
        )
    )
    summary: str = Field(description="今回の発言の要点（20文字以内）")
    comment: str = Field(description="選択されたモードの口調による審判リアクション（35文字以内）")


class MatchSummary(BaseModel):
    turning_point: str = Field(
        description="勝敗の決定打（協力モードの場合は最大のターニングポイント）。1〜2行（50文字前後）。"
    )
    player_a_review: str = Field(
        description=(
            "対戦モードでA勝利時は勝者Aへの称賛、B勝利時は敗者Aへのフォローと改善点、引き分け時はAの講評。"
            "協力モード時はプレイヤーAの貢献。1〜2行（50文字前後）。"
        )
    )
    player_b_review: str = Field(
        description=(
            "対戦モードでB勝利時は勝者Bへの称賛、A勝利時は敗者Bへのフォローと改善点、引き分け時はBの講評。"
            "協力モード時はプレイヤーBの貢献。1〜2行（50文字前後）。"
        )
    )
    third_perspective: str = Field(
        description="審判からの第3の視点（お題を深めるための補足視点）。1〜2行（50文字前後）。"
    )
    final_conclusion: str = Field(
        description="協力モードの場合は2人の意見から共同作成された最終結論（50〜80文字）。対戦モードの場合は空文字。"
    )


# ==========================================
# セッション状態管理
# ==========================================
def init_session_state() -> None:
    """st.session_state を厳密に初期化する（既存キーは上書きしない）。"""
    defaults = {
        "phase": "top",  # "top" | "battle" | "result"
        "genre": GENRES[0],
        "mode_name": list(MODES.keys())[0],
        "mode_type": MODES[list(MODES.keys())[0]]["type"],
        "topic": "",
        "match_start_time": None,
        "turn_start_time": None,
        "current_player": "A",  # "A" | "B"
        "turn_count": 0,
        "gauge": 50,  # versus: 0〜100 (初期50), coop: 0〜100 (初期0)
        "history": [],  # list[dict]
        "latest_ai_feedback": None,  # dict | None
        "final_summary": None,  # dict | None
        "api_error_message": None,
        "submitting": False,
        "auto_submit_paused": False,
        "audio_enabled": True,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_all_state() -> None:
    """全状態を初期化してトップページへ戻る。"""
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_session_state()


def get_mode_info() -> dict:
    return MODES[st.session_state.mode_name]


# ==========================================
# Gemini API ヘルパー
# ==========================================
def format_api_error(exc: Exception) -> str:
    """API通信エラーを分かりやすい日本語メッセージに変換する。"""
    if isinstance(exc, APIError):
        code = getattr(exc, "code", None)
        if code in (400, 401, 403):
            return (
                f"Gemini APIの認証またはリクエストに失敗しました（コード: {code}）。"
                "APIキーが正しいか、権限が有効かご確認ください。"
            )
        if code == 404:
            return (
                f"指定モデル（{MODEL_NAME}）が見つかりませんでした（コード: 404）。"
                "利用可能なモデル設定またはAPIキーのアクセス権をご確認ください。"
            )
        if code == 429:
            return (
                "Gemini APIの利用上限（レート制限）に達しました（コード: 429）。"
                "しばらく待ってから再度お試しください。"
            )
        if code in (500, 503):
            return (
                f"Gemini APIサーバー側で一時的なエラーが発生しています（コード: {code}）。"
                "数秒待ってから再試行してください。"
            )
        return f"Gemini API通信エラーが発生しました（コード: {code}）: {exc}"
    return f"通信または処理中に予期せぬエラーが発生しました: {exc}"


def get_genai_client() -> genai.Client:
    try:
        api_key = str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        api_key = ""
    if not api_key:
        st.error("サーバー側のAPIキーが未設定です")
        st.stop()
    return genai.Client(api_key=api_key)


def generate_content_with_retry(
    contents: str,
    config: types.GenerateContentConfig,
):
    """Gemini APIを呼び出し、503または429エラー時は1.5秒待機して最大3回まで自動リトライする。"""
    client = get_genai_client()
    for attempt in range(API_MAX_RETRIES + 1):
        try:
            return client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=config,
            )
        except APIError as exc:
            code = getattr(exc, "code", None)
            if code in API_RETRY_STATUS_CODES and attempt < API_MAX_RETRIES:
                time.sleep(API_RETRY_WAIT_SEC)
                continue
            raise


def generate_topic(genre: str, mode_name: str) -> str:
    """選択ジャンルとモードに基づきお題を1つ自動生成する。"""
    mode_info = MODES[mode_name]
    mode_instruction = (
        "賛否や立場が分かれやすく、議論が白熱するテーマにしてください。"
        if mode_info["type"] == "versus"
        else "2人で知恵を出し合って1つの理想的な結論を作り上げやすいテーマにしてください。"
    )
    prompt = (
        f"ジャンル「{genre}」に基づいて、8分間のディベート・思考ゲーム『コトバ・リング』のお題を1つ生成してください。\n"
        f"{mode_instruction}\n"
        "出力は必ず指定されたJSONスキーマに従ってください。"
    )
    response = generate_content_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TopicResponse,
            temperature=0.9,
        ),
    )
    parsed: TopicResponse = response.parsed
    if parsed is None:
        parsed = TopicResponse.model_validate_json(response.text)
    return parsed.topic.strip()


def format_history_for_prompt(history: list[dict]) -> str:
    if not history:
        return "（まだ発言はありません）"
    lines = []
    for i, item in enumerate(history, start=1):
        timeout_note = " [時間切れ強制送信]" if item.get("is_timeout") else ""
        penalty_note = " [沈黙ペナルティ]" if item.get("is_penalty") else ""
        lines.append(
            f"{i}. プレイヤー{item['player']}{timeout_note}{penalty_note}: 「{item['text']}」\n"
            f"   └ AI審判(変動 {item['score_delta']:+d}%): 要約「{item['summary']}」 / コメント「{item['comment']}」"
        )
    return "\n".join(lines)


def evaluate_turn_with_ai(
    player: Literal["A", "B"],
    statement: str,
    is_timeout: bool,
) -> TurnEvaluation:
    """発言確定時にGemini APIへ評価リクエストを送信し、JSON構造化出力を取得する。"""
    mode_info = get_mode_info()
    mode_type = mode_info["type"]
    history_text = format_history_for_prompt(st.session_state.history)

    if mode_type == "versus":
        scoring_rule = (
            "score_delta は必ず -10〜+10 の整数で返してください。\n"
            "・プレイヤーA/Bの符号の向きは意識せず、「今回の発言者自身にとってどれだけ有効な発言だったか」だけを評価してください。\n"
            "・良い主張や有効な反論ならプラス（+1〜+10）、互角・様子見なら 0、自己矛盾や自滅的な発言ならマイナス（-1〜-10）にしてください。\n"
            "※A/B別のゲージ符号変換や時間切れ超過による -5 の追加補正はシステム側で自動適用するため、あなたは発言者自身の有効度のみを -10〜+10 で評価してください。"
        )
    else:
        scoring_rule = (
            "score_delta は必ず +1〜+10 の整数で返してください。\n"
            "2人のアイデアの前進度・統合度・具体性に応じて加点してください。\n"
            "※時間切れ超過の補正はシステム側で適用するため、発言内容そのものを +1〜+10 で評価してください。"
        )

    prompt = (
        f"【お題】\n{st.session_state.topic}\n\n"
        f"【ゲームモード】\n{st.session_state.mode_name}\n\n"
        f"【これまでの会話履歴】\n{history_text}\n\n"
        f"【今回の発言者】\nプレイヤー{player}\n"
        f"【今回の発言テキスト】\n{statement}\n"
        f"【60秒時間切れ超過の有無】\n{'超過あり（時間切れ強制送信）' if is_timeout else '時間内に確定'}\n\n"
        f"【採点・出力ルール】\n"
        f"{scoring_rule}\n"
        "・summary は今回の発言の要点を必ず20文字以内で簡潔にまとめてください。\n"
        "・comment は選択されたモードの口調で必ず35文字以内の審判リアクションを返してください。\n"
        "・必ず指定されたJSONスキーマで返却してください。"
    )

    response = generate_content_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=mode_info["system_prompt"],
            response_mime_type="application/json",
            response_schema=TurnEvaluation,
            temperature=0.7,
        ),
    )
    parsed: TurnEvaluation = response.parsed
    if parsed is None:
        parsed = TurnEvaluation.model_validate_json(response.text)
    return parsed


def generate_match_summary() -> MatchSummary:
    """試合終了時に全履歴から4項目総括（＋協力モード最終結論）を生成する。"""
    mode_info = get_mode_info()
    mode_type = mode_info["type"]
    gauge = st.session_state.gauge
    history_text = format_history_for_prompt(st.session_state.history)

    if mode_type == "versus":
        if gauge > 50:
            outcome_text = f"勝者：プレイヤーA（A {gauge}% 対 B {100 - gauge}%）"
            ab_instruction = (
                "・player_a_review には勝者（プレイヤーA）への称賛を1〜2行で記述してください。\n"
                "・player_b_review には敗者（プレイヤーB）へのフォローと改善点を1〜2行で記述してください。\n"
                "・final_conclusion は空文字 \"\" にしてください。"
            )
        elif gauge < 50:
            outcome_text = f"勝者：プレイヤーB（A {gauge}% 対 B {100 - gauge}%）"
            ab_instruction = (
                "・player_a_review には敗者（プレイヤーA）へのフォローと改善点を1〜2行で記述してください。\n"
                "・player_b_review には勝者（プレイヤーB）への称賛を1〜2行で記述してください。\n"
                "・final_conclusion は空文字 \"\" にしてください。"
            )
        else:
            outcome_text = "結果：引き分け（A 50% 対 B 50%）"
            ab_instruction = (
                "・player_a_review にはプレイヤーAへの称賛と今後の改善点を1〜2行で記述してください。\n"
                "・player_b_review にはプレイヤーBへの称賛と今後の改善点を1〜2行で記述してください。\n"
                "・final_conclusion は空文字 \"\" にしてください。"
            )
    else:
        outcome_text = f"最終達成度：{gauge}%"
        ab_instruction = (
            "・turning_point には協力プロセスにおける最大のターニングポイントを1〜2行で記述してください。\n"
            "・player_a_review にはプレイヤーAの貢献を1〜2行で記述してください。\n"
            "・player_b_review にはプレイヤーBの貢献を1〜2行で記述してください。\n"
            "・final_conclusion には2人の発言を統合した『共同作成された最終結論』を50〜80文字程度で明確に記述してください。"
        )

    prompt = (
        f"【お題】\n{st.session_state.topic}\n\n"
        f"【選択されたAIモード】\n{st.session_state.mode_name}\n\n"
        f"【最終スコア・結果】\n{outcome_text}\n\n"
        f"【全会話履歴】\n{history_text}\n\n"
        "【総括作成ルール】\n"
        "以下の4項目（turning_point, player_a_review, player_b_review, third_perspective）は各1〜2行、"
        "4項目合計で200文字前後になるように凝縮して出力してください。\n"
        f"{ab_instruction}\n"
        "・third_perspective には、お題をさらに深めるための審判からの第3の視点を1〜2行で記述してください。\n"
        "・発言履歴が空または極端に少ない場合でも、お題を踏まえて丁寧かつ適切に総括してください。\n"
        "・必ず指定されたJSONスキーマで返却してください。"
    )

    response = generate_content_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=mode_info["system_prompt"],
            response_mime_type="application/json",
            response_schema=MatchSummary,
            temperature=0.7,
        ),
    )
    parsed: MatchSummary = response.parsed
    if parsed is None:
        parsed = MatchSummary.model_validate_json(response.text)
    return parsed


# ==========================================
# ゲーム進行・判定ロジック
# ==========================================
def check_match_expired() -> bool:
    """全体8分（480秒）経過または最大ターン数到達を判定し、超過していれば画面3へ強制遷移する。"""
    if st.session_state.phase != "battle" or st.session_state.match_start_time is None:
        return False
    elapsed = time.time() - st.session_state.match_start_time
    if elapsed >= MATCH_DURATION_SEC or st.session_state.turn_count >= MAX_TURNS:
        st.session_state.phase = "result"
        st.session_state.final_summary = None
        st.session_state.api_error_message = None
        st.session_state.auto_submit_paused = False
        return True
    return False


def process_turn_submission(raw_text: str, forced_timeout: bool = False) -> bool:
    """発言確定処理（沈黙ペナルティ・時間超過補正・AI判定・ターン交代）。"""
    if st.session_state.submitting:
        return False

    st.session_state.submitting = True
    try:
        # 全体時間切れチェック（最優先で強制終了・入力途中テキスト破棄）
        if check_match_expired():
            return True

        now = time.time()
        turn_elapsed = now - (st.session_state.turn_start_time or now)
        is_timeout = forced_timeout or (turn_elapsed >= TURN_DURATION_SEC)

        player = st.session_state.current_player
        mode_type = get_mode_info()["type"]
        cleaned_text = raw_text.strip()
        non_whitespace_len = len(re.sub(r"\s+", "", cleaned_text))

        # 1. 極少文字数・沈黙ペナルティ（空白除き5文字未満）
        if non_whitespace_len < MIN_CHAR_COUNT:
            if mode_type == "versus":
                # 相手側へ15%押し戻し（Aのターンなら-15、Bのターンなら+15）
                delta = -SILENCE_PENALTY_DELTA if player == "A" else SILENCE_PENALTY_DELTA
            else:
                delta = 0

            st.session_state.gauge = max(0, min(100, st.session_state.gauge + delta))
            summary = "発言不足（沈黙ペナルティ）"
            comment = "発言不足（沈黙ペナルティ）により大幅減点！"

            record = {
                "turn": st.session_state.turn_count + 1,
                "player": player,
                "text": cleaned_text if cleaned_text else "（無言）",
                "score_delta": delta,
                "summary": summary,
                "comment": comment,
                "is_timeout": is_timeout,
                "is_penalty": True,
                "gauge_after": st.session_state.gauge,
            }
            st.session_state.history.append(record)
            st.session_state.latest_ai_feedback = record
            st.session_state.api_error_message = None
            advance_turn()
            return True

        # 2. 通常発言：Gemini API で評価
        try:
            eval_result = evaluate_turn_with_ai(
                player=player,
                statement=cleaned_text,
                is_timeout=is_timeout,
            )
        except Exception as exc:
            st.session_state.api_error_message = format_api_error(exc)
            st.session_state.auto_submit_paused = True
            return False

        # API待ち中に全体8分を過ぎていた場合は結果画面へ
        if check_match_expired():
            return True

        # スコア変動のクランプと時間切れ超過補正
        if mode_type == "versus":
            delta = max(-10, min(10, int(eval_result.score_delta)))
            if player == "B":
                delta *= -1
            if is_timeout:
                # 時間切れ超過時はさらに不利方向へ -5 補正（Aのターンなら-5、Bのターンなら+5）
                delta += -TIMEOUT_PENALTY_DELTA if player == "A" else TIMEOUT_PENALTY_DELTA
        else:
            delta = max(1, min(10, int(eval_result.score_delta)))
            if is_timeout:
                # 協力モードでの時間切れ超過時は不利方向へ -5 補正（下限0）
                delta = max(0, delta - TIMEOUT_PENALTY_DELTA)

        st.session_state.gauge = max(0, min(100, st.session_state.gauge + delta))

        record = {
            "turn": st.session_state.turn_count + 1,
            "player": player,
            "text": cleaned_text,
            "score_delta": delta,
            "summary": eval_result.summary.strip(),
            "comment": eval_result.comment.strip(),
            "is_timeout": is_timeout,
            "is_penalty": False,
            "gauge_after": st.session_state.gauge,
        }
        st.session_state.history.append(record)
        st.session_state.latest_ai_feedback = record
        st.session_state.api_error_message = None

        # 協力モードで達成度が100%に達した場合はその時点で試合終了（結果画面へ遷移）
        if mode_type == "coop" and st.session_state.gauge >= 100:
            st.session_state.phase = "result"
            st.session_state.final_summary = None
            st.session_state.auto_submit_paused = False
            return True

        advance_turn()
        return True
    finally:
        st.session_state.submitting = False


def advance_turn() -> None:
    """次のプレイヤーへターン交代し、最大ターン数到達時は結果画面へ遷移する。"""
    st.session_state.turn_count += 1
    if st.session_state.turn_count >= MAX_TURNS:
        st.session_state.phase = "result"
        st.session_state.final_summary = None
        st.session_state.api_error_message = None
        st.session_state.auto_submit_paused = False
        return
    st.session_state.current_player = (
        "B" if st.session_state.current_player == "A" else "A"
    )
    st.session_state.turn_start_time = time.time()
    st.session_state.auto_submit_paused = False


# ==========================================
# UI コンポーネント描画
# ==========================================
def render_gauge(gauge: int, mode_type: str, compact: bool = False) -> None:
    """対戦モードの綱引きバー / 協力モードの達成度バーを描画する。"""
    outer_margin = "2px 0 0 0" if compact else "8px 0 4px 0"
    label_font = "0.85rem" if compact else "0.95rem"
    sub_font = "0.78rem" if compact else "0.85rem"
    label_mb = "2px" if compact else "4px"
    bar_height = "18px" if compact else "26px"
    bar_radius = "9px" if compact else "13px"

    if mode_type == "coop":
        pct = max(0, min(100, int(gauge)))
        st.markdown(
            f"""
            <div style="margin: {outer_margin};">
                <div style="display:flex; justify-content:space-between; font-weight:700; font-size:{label_font}; margin-bottom:{label_mb};">
                    <span style="color:#047857;">🤝 協力達成度ゲージ</span>
                    <span style="color:#047857;">{pct}% / 100%</span>
                </div>
                <div style="width:100%; height:{bar_height}; background:#e5e7eb; border-radius:{bar_radius}; overflow:hidden; box-shadow: inset 0 1px 3px rgba(0,0,0,0.15);">
                    <div style="width:{pct}%; height:100%; background:linear-gradient(90deg, #10b981, #34d399); transition:width 0.35s ease;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        a_pct = max(0, min(100, int(gauge)))
        b_pct = 100 - a_pct
        st.markdown(
            f"""
            <div style="margin: {outer_margin};">
                <div style="display:flex; justify-content:space-between; font-weight:700; font-size:{label_font}; margin-bottom:{label_mb};">
                    <span style="color:#1d4ed8;">🔵 プレイヤーA: {a_pct}%</span>
                    <span style="color:#6b7280; font-size:{sub_font};">優勢ゲージ</span>
                    <span style="color:#dc2626;">プレイヤーB: {b_pct}% 🔴</span>
                </div>
                <div style="position:relative; width:100%; height:{bar_height}; background:#ef4444; border-radius:{bar_radius}; overflow:hidden; box-shadow: inset 0 1px 3px rgba(0,0,0,0.2);">
                    <div style="width:{a_pct}%; height:100%; background:linear-gradient(90deg, #2563eb, #3b82f6); transition:width 0.35s ease;"></div>
                    <div style="position:absolute; left:50%; top:0; bottom:0; width:2px; background:rgba(255,255,255,0.85);"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_auto_submit_js(
    turn_start_time: float,
    turn_count: int,
    enabled: bool = True,
) -> None:
    """
    60秒到達時にフロントエンド側で入力途中のテキストをフォーカスアウト同期し、
    「発言確定」ボタンを自動クリックして強制送信させる軽量JS。
    APIエラー発生時など enabled=False の場合は既存タイマーを停止し自動送信しない。
    """
    target_ms = int((turn_start_time + TURN_DURATION_SEC) * 1000)
    turn_key = f"{turn_count}_{target_ms}"
    enabled_js = "true" if enabled else "false"
    components.html(
        f"""
        <script>
        (function() {{
            const targetMs = {target_ms};
            const turnKey = "{turn_key}";
            const enabled = {enabled_js};
            const parentWin = window.parent;
            if (!parentWin) return;

            const clearTimers = function() {{
                if (parentWin.__kotobaTimerInterval) {{
                    clearInterval(parentWin.__kotobaTimerInterval);
                    parentWin.__kotobaTimerInterval = null;
                }}
                if (parentWin.__kotobaSubmitTimeout) {{
                    clearTimeout(parentWin.__kotobaSubmitTimeout);
                    parentWin.__kotobaSubmitTimeout = null;
                }}
            }};

            clearTimers();

            if (parentWin.__kotobaSubmitClickHandler) {{
                parentWin.document.removeEventListener(
                    'click',
                    parentWin.__kotobaSubmitClickHandler,
                    true
                );
                parentWin.__kotobaSubmitClickHandler = null;
            }}

            if (!enabled) {{
                return;
            }}

            parentWin.__kotobaSubmitClickHandler = function(e) {{
                const btn = e.target && e.target.closest ? e.target.closest('button') : null;
                if (btn && btn.innerText && btn.innerText.includes('発言確定')) {{
                    parentWin.__kotobaAutoSubmittedTurn = turnKey;
                    clearTimers();
                }}
            }};
            parentWin.document.addEventListener(
                'click',
                parentWin.__kotobaSubmitClickHandler,
                true
            );

            parentWin.__kotobaTimerInterval = setInterval(function() {{
                if (parentWin.__kotobaAutoSubmittedTurn === turnKey) {{
                    clearTimers();
                    return;
                }}
                if (Date.now() >= targetMs) {{
                    parentWin.__kotobaAutoSubmittedTurn = turnKey;
                    clearTimers();

                    const doc = parentWin.document;
                    const textarea = doc.querySelector('textarea[aria-label*="発言を入力"]');
                    if (textarea) {{
                        textarea.blur();
                    }}

                    parentWin.__kotobaSubmitTimeout = setTimeout(function() {{
                        parentWin.__kotobaSubmitTimeout = null;
                        const buttons = Array.from(doc.querySelectorAll('button'));
                        const submitBtn = buttons.find(b => b.innerText && b.innerText.includes('発言確定'));
                        if (submitBtn && !submitBtn.disabled) {{
                            submitBtn.click();
                        }}
                    }}, 180);
                }}
            }}, 250);
        }})();
        </script>
        """,
        height=0,
    )


def render_feedback_audio_js(
    turn_count: int,
    comment: str,
    display_delta: int,
    is_penalty: bool,
    mode_name: str,
    enabled: bool,
    has_feedback: bool,
) -> None:
    """
    判定確定直後に、Web Audio APIによる評価別SEと
    Web Speech APIによるAI審判コメントの日本語読み上げを1回だけ自動再生する。
    """
    if is_penalty or display_delta < 0:
        se_type = "negative"
    elif display_delta >= 7:
        se_type = "critical"
    else:
        se_type = "positive"

    if mode_name == "熱血プロレス実況モード（対戦）":
        speech_rate = 1.25
        speech_pitch = 1.15
    else:
        speech_rate = 1.1
        speech_pitch = 1.0

    comment_js = json.dumps(comment, ensure_ascii=False).replace("</", "<\\/")
    enabled_js = "true" if enabled else "false"
    has_feedback_js = "true" if has_feedback else "false"

    components.html(
        f"""
        <script>
        (function() {{
            const turnCount = {int(turn_count)};
            const seType = "{se_type}";
            const commentText = {comment_js};
            const speechRate = {speech_rate};
            const speechPitch = {speech_pitch};
            const enabled = {enabled_js};
            const hasFeedback = {has_feedback_js};
            const parentWin = window.parent || window;

            if (parentWin.__kotobaSpeechTimeout) {{
                clearTimeout(parentWin.__kotobaSpeechTimeout);
                parentWin.__kotobaSpeechTimeout = null;
            }}

            const synth = parentWin.speechSynthesis || window.speechSynthesis;

            if (!hasFeedback) {{
                parentWin.__kotobaPlayedTurn = 0;
                return;
            }}

            if (!enabled) {{
                parentWin.__kotobaPlayedTurn = turnCount;
                try {{
                    if (synth) synth.cancel();
                }} catch (e) {{}}
                return;
            }}

            if (parentWin.__kotobaPlayedTurn === turnCount) {{
                return;
            }}
            parentWin.__kotobaPlayedTurn = turnCount;

            // 1. Web Audio API による評価別SE再生
            const playSe = function() {{
                try {{
                    const AudioCtx =
                        parentWin.AudioContext ||
                        parentWin.webkitAudioContext ||
                        window.AudioContext ||
                        window.webkitAudioContext;
                    if (!AudioCtx) return;

                    let ctx = parentWin.__kotobaAudioCtx;
                    if (!ctx || ctx.state === 'closed') {{
                        ctx = new AudioCtx();
                        parentWin.__kotobaAudioCtx = ctx;
                    }}
                    if (ctx.state === 'suspended') {{
                        ctx.resume().catch(function() {{}});
                    }}

                    const now = ctx.currentTime + 0.02;

                    if (seType === "negative") {{
                        // 沈黙ペナルティまたはマイナス評価: 低音 sawtooth による2連続ブザー「ブブーッ」
                        const playBuzz = function(start, dur, endFreq) {{
                            const filter = ctx.createBiquadFilter();
                            filter.type = "lowpass";
                            filter.frequency.setValueAtTime(950, start);

                            const gain = ctx.createGain();
                            gain.gain.setValueAtTime(0.0001, start);
                            gain.gain.linearRampToValueAtTime(0.22, start + 0.012);
                            gain.gain.setValueAtTime(0.2, start + dur - 0.03);
                            gain.gain.exponentialRampToValueAtTime(0.0001, start + dur);

                            filter.connect(gain);
                            gain.connect(ctx.destination);

                            [145, 152].forEach(function(baseFreq) {{
                                const osc = ctx.createOscillator();
                                osc.type = "sawtooth";
                                osc.frequency.setValueAtTime(baseFreq, start);
                                if (endFreq) {{
                                    osc.frequency.linearRampToValueAtTime(endFreq, start + dur);
                                }}
                                osc.connect(filter);
                                osc.start(start);
                                osc.stop(start + dur + 0.01);
                            }});
                        }};
                        playBuzz(now, 0.14, null);
                        playBuzz(now + 0.18, 0.28, 128);
                    }} else if (seType === "critical") {{
                        // 高評価・会心の一撃: 鋭いアタック音（ジャキーン）＋上昇和音アルペジオ（テレレレーン）
                        const playAttack = function(start) {{
                            [1567.98, 2093.0, 2637.02].forEach(function(freq, idx) {{
                                const osc = ctx.createOscillator();
                                const gain = ctx.createGain();
                                osc.type = idx === 0 ? "sawtooth" : "triangle";
                                osc.frequency.setValueAtTime(freq * 0.85, start);
                                osc.frequency.exponentialRampToValueAtTime(freq, start + 0.035);
                                gain.gain.setValueAtTime(0.0001, start);
                                gain.gain.linearRampToValueAtTime(0.14, start + 0.008);
                                gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.14);
                                osc.connect(gain);
                                gain.connect(ctx.destination);
                                osc.start(start);
                                osc.stop(start + 0.16);
                            }});
                        }};
                        playAttack(now);

                        const arpNotes = [
                            {{ freq: 523.25, offset: 0.07, dur: 0.11 }},
                            {{ freq: 659.25, offset: 0.14, dur: 0.11 }},
                            {{ freq: 783.99, offset: 0.21, dur: 0.11 }},
                            {{ freq: 1046.50, offset: 0.28, dur: 0.36 }},
                            {{ freq: 1318.51, offset: 0.29, dur: 0.35 }},
                            {{ freq: 1567.98, offset: 0.30, dur: 0.34 }},
                        ];
                        arpNotes.forEach(function(n) {{
                            const t0 = now + n.offset;
                            const osc = ctx.createOscillator();
                            const gain = ctx.createGain();
                            osc.type = "triangle";
                            osc.frequency.setValueAtTime(n.freq, t0);
                            gain.gain.setValueAtTime(0.0001, t0);
                            gain.gain.linearRampToValueAtTime(0.16, t0 + 0.012);
                            gain.gain.exponentialRampToValueAtTime(0.0001, t0 + n.dur);
                            osc.connect(gain);
                            gain.connect(ctx.destination);
                            osc.start(t0);
                            osc.stop(t0 + n.dur + 0.02);
                        }});
                    }} else {{
                        // 通常プラス評価: サイン波による軽快な2音上昇チャイム（ピロン♪）
                        const chimeNotes = [
                            {{ freq: 880.0, offset: 0.0, dur: 0.16 }},
                            {{ freq: 1318.51, offset: 0.11, dur: 0.28 }},
                        ];
                        chimeNotes.forEach(function(n) {{
                            const t0 = now + n.offset;
                            const osc = ctx.createOscillator();
                            const gain = ctx.createGain();
                            osc.type = "sine";
                            osc.frequency.setValueAtTime(n.freq, t0);
                            gain.gain.setValueAtTime(0.0001, t0);
                            gain.gain.linearRampToValueAtTime(0.22, t0 + 0.01);
                            gain.gain.exponentialRampToValueAtTime(0.0001, t0 + n.dur);
                            osc.connect(gain);
                            gain.connect(ctx.destination);
                            osc.start(t0);
                            osc.stop(t0 + n.dur + 0.02);
                        }});
                    }}
                }} catch (e) {{}}
            }};

            playSe();

            // 2. SE再生開始から500ms後に Web Speech API でAI審判コメントを日本語読み上げ
            if (commentText && synth) {{
                parentWin.__kotobaSpeechTimeout = setTimeout(function() {{
                    parentWin.__kotobaSpeechTimeout = null;
                    try {{
                        synth.cancel();
                        const UtterCtor =
                            parentWin.SpeechSynthesisUtterance ||
                            window.SpeechSynthesisUtterance;
                        if (!UtterCtor) return;

                        const utter = new UtterCtor(commentText);
                        utter.lang = "ja-JP";
                        utter.rate = speechRate;
                        utter.pitch = speechPitch;

                        const voices = synth.getVoices ? synth.getVoices() : [];
                        const jaVoice = voices.find(function(v) {{
                            return v.lang && v.lang.toLowerCase().startsWith("ja");
                        }});
                        if (jaVoice) {{
                            utter.voice = jaVoice;
                        }}

                        parentWin.__kotobaCurrentUtterance = utter;
                        synth.speak(utter);
                    }} catch (e) {{}}
                }}, 500);
            }}
        }})();
        </script>
        """,
        height=0,
    )


# ==========================================
# 画面1：トップページ（設定・開始画面）
# ==========================================
def render_top_page() -> None:
    st.markdown(f"# 🎙️ {APP_TITLE}")
    st.markdown("##### AI審判付きディベート・思考対戦Webアプリ")

    # 簡潔な3行のルール説明
    st.info(
        "⏱️ 全体制限時間は8分、1ターンの持ち時間は60秒です。\n\n"
        "💬 表示されたお題に対し、論理的で説得力のある意見を交互に出し合います。\n\n"
        "⚖️ 発言ごとにAI審判が判定し、終了時に優勢だった方の勝利となります（協力モードでは2人で100％を目指します）。"
    )

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if (
            "selected_genre_radio" not in st.session_state
            or st.session_state["selected_genre_radio"] not in GENRES
        ):
            st.session_state["selected_genre_radio"] = st.session_state.genre
        genre = st.radio(
            "📚 お題のジャンル選択",
            options=GENRES,
            key="selected_genre_radio",
        )
        st.session_state.genre = genre

    with col2:
        mode_names = list(MODES.keys())
        if (
            "selected_mode_radio" not in st.session_state
            or st.session_state["selected_mode_radio"] not in mode_names
        ):
            st.session_state["selected_mode_radio"] = st.session_state.mode_name
        mode_name = st.radio(
            "🤖 AI審判の性格（ゲームモード）選択",
            options=mode_names,
            key="selected_mode_radio",
            format_func=lambda m: f"{MODES[m]['icon']} {m}",
        )
        st.session_state.mode_name = mode_name
        st.session_state.mode_type = MODES[mode_name]["type"]
        st.caption(MODES[mode_name]["description"])

    st.divider()

    if st.session_state.api_error_message:
        st.error(st.session_state.api_error_message)

    if st.button(
        "🚀 ゲーム開始",
        type="primary",
        use_container_width=True,
    ):
        selected_genre = st.session_state["selected_genre_radio"]
        selected_mode_name = st.session_state["selected_mode_radio"]
        selected_mode_type = MODES[selected_mode_name]["type"]
        st.session_state.genre = selected_genre
        st.session_state.mode_name = selected_mode_name
        st.session_state.mode_type = selected_mode_type

        with st.spinner("🤖 AI審判がお題を生成中..."):
            try:
                topic = generate_topic(selected_genre, selected_mode_name)
            except Exception as exc:
                st.session_state.api_error_message = format_api_error(exc)
                st.rerun()

        now = time.time()
        st.session_state.topic = topic
        st.session_state.match_start_time = now
        st.session_state.turn_start_time = now
        st.session_state.current_player = "A"
        st.session_state.turn_count = 0
        st.session_state.gauge = 0 if selected_mode_type == "coop" else 50
        st.session_state.history = []
        st.session_state.latest_ai_feedback = None
        st.session_state.final_summary = None
        st.session_state.api_error_message = None
        st.session_state.submitting = False
        st.session_state.auto_submit_paused = False
        st.session_state.phase = "battle"
        st.rerun()


# ==========================================
# 画面2：メインバトル画面（8分間）
# ==========================================
@st.fragment(run_every=1)
def render_match_timer_fragment() -> None:
    """全体残り時間（08:00カウントダウン）を1秒更新し、00:00到達で強制終了する。"""
    if st.session_state.phase != "battle" or st.session_state.match_start_time is None:
        return
    elapsed = time.time() - st.session_state.match_start_time
    remaining = max(0, int(MATCH_DURATION_SEC - elapsed))

    if remaining <= 0:
        st.session_state.phase = "result"
        st.session_state.final_summary = None
        st.session_state.api_error_message = None
        st.session_state.auto_submit_paused = False
        st.rerun(scope="app")

    mins, secs = divmod(remaining, 60)
    color = "#dc2626" if remaining <= 60 else "#111827"
    st.markdown(
        f"""
        <div style="text-align:center; padding:5px 10px; border:1px solid #e5e7eb; border-radius:8px; background:#f9fafb;">
            <div style="font-size:0.75rem; color:#6b7280; font-weight:600; line-height:1.2;">⏱️ 全体残り時間</div>
            <div style="font-size:1.65rem; font-weight:800; color:{color}; font-variant-numeric:tabular-nums; line-height:1.15;">
                {mins:02d}:{secs:02d}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.fragment(run_every=1)
def render_turn_timer_fragment() -> None:
    """ターン残り時間（60秒カウントダウン）を1秒更新し、JS自動送信のフォールバックも担う。"""
    if st.session_state.phase != "battle" or st.session_state.turn_start_time is None:
        return

    now = time.time()
    # 全体タイマー切れチェック
    if st.session_state.match_start_time is not None:
        if now - st.session_state.match_start_time >= MATCH_DURATION_SEC:
            st.session_state.phase = "result"
            st.session_state.final_summary = None
            st.session_state.api_error_message = None
            st.session_state.auto_submit_paused = False
            st.rerun(scope="app")

    elapsed = now - st.session_state.turn_start_time
    remaining = max(0, int(TURN_DURATION_SEC - elapsed))

    turn_count = st.session_state.turn_count
    submit_btn_key = f"submit_btn_{turn_count}"
    can_auto_submit = (
        not st.session_state.auto_submit_paused
        and st.session_state.api_error_message is None
        and not st.session_state.submitting
        and not st.session_state.get(submit_btn_key, False)
    )

    # JS側の自動送信が何らかの理由で動かなかった場合のバックエンド安全フォールバック（+2秒猶予）
    if can_auto_submit and elapsed >= TURN_DURATION_SEC + 2:
        input_key = f"turn_input_{turn_count}"
        draft_text = st.session_state.get(input_key, "")
        process_turn_submission(draft_text, forced_timeout=True)
        st.rerun(scope="app")

    if remaining <= 5:
        badge_bg, badge_color = "#fee2e2", "#dc2626"
    elif remaining <= 10:
        badge_bg, badge_color = "#fef3c7", "#d97706"
    else:
        badge_bg, badge_color = "#e0f2fe", "#0369a1"

    st.markdown(
        f"""
        <div style="display:inline-block; padding:4px 12px; border-radius:999px; background:{badge_bg}; color:{badge_color}; font-weight:800; font-size:0.95rem; font-variant-numeric:tabular-nums;">
            ⏳ ターン残り: {remaining:02d}秒
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_battle_page() -> None:
    if check_match_expired():
        st.rerun()

    # バトル画面を1920x1080（倍率100%）で縦スクロールなしに収めるためのコンパクト調整CSS
    st.markdown(
        """
        <style>
        section.main > div.block-container,
        [data-testid="stMainBlockContainer"] {
            padding-top: 2.3rem !important;
            padding-bottom: 0.75rem !important;
        }
        [data-testid="stVerticalBlock"] {
            gap: 0.45rem !important;
        }
        hr {
            margin: 0.3rem 0 !important;
        }
        [data-testid="stElementContainer"]:has(iframe[height="0"]) {
            height: 0 !important;
            min-height: 0 !important;
            overflow: hidden !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    mode_info = get_mode_info()
    mode_type = mode_info["type"]

    # ------------------------------------------
    # 上段：ステータスエリア
    # ------------------------------------------
    top_left, top_right = st.columns([4, 1])
    with top_left:
        st.markdown(
            f"<div style='font-size:0.8rem; color:#6b7280; margin-bottom:2px;'>🎙️ {APP_TITLE} ｜ {mode_info['icon']} {html.escape(st.session_state.mode_name)} ｜ 📚 {html.escape(st.session_state.genre)}</div>",
            unsafe_allow_html=True,
        )
        safe_topic = html.escape(st.session_state.topic)
        st.markdown(
            f"""
            <div style="padding:7px 12px; border-radius:8px; background:#f8fafc; border-left:5px solid #2563eb; margin-bottom:2px;">
                <div style="font-size:0.75rem; color:#64748b; font-weight:700; line-height:1.2;">📌 現在のお題</div>
                <div style="font-size:1.12rem; font-weight:800; color:#0f172a; margin-top:1px; line-height:1.3;">{safe_topic}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_right:
        render_match_timer_fragment()

    render_gauge(st.session_state.gauge, mode_type, compact=True)
    st.divider()

    # ------------------------------------------
    # 中段：実況・履歴エリア
    # ------------------------------------------
    st.markdown(
        "<div style='font-size:0.95rem; font-weight:700; color:#111827; margin:0;'>📢 AI審判の最新コメント</div>",
        unsafe_allow_html=True,
    )
    latest = st.session_state.latest_ai_feedback
    if latest is None:
        st.markdown(
            """
            <div style="padding:9px 14px; border-radius:10px; background:#fffbeb; border:2px solid #f59e0b; margin-bottom:2px;">
                <div style="font-size:1.0rem; font-weight:800; color:#92400e; line-height:1.3;">🔔 試合開始！プレイヤーAから発言してください！</div>
                <div style="font-size:0.85rem; color:#78350f; margin-top:2px; line-height:1.3;">60秒以内に意見をまとめて「発言確定」を押しましょう（5文字未満は沈黙ペナルティ）。</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        delta_val = (
            -latest["score_delta"]
            if mode_type == "versus" and latest["player"] == "B"
            else latest["score_delta"]
        )
        delta_badge = f"{delta_val:+d}%"
        safe_summary = html.escape(latest["summary"])
        safe_comment = html.escape(latest["comment"])
        border_color = "#dc2626" if latest["is_penalty"] else "#f59e0b"
        bg_color = "#fef2f2" if latest["is_penalty"] else "#fffbeb"
        timeout_tag = " ⏰(時間切れ補正)" if latest["is_timeout"] and not latest["is_penalty"] else ""

        st.markdown(
            f"""
            <div style="padding:9px 14px; border-radius:10px; background:{bg_color}; border:2px solid {border_color}; margin-bottom:2px;">
                <div style="font-size:0.8rem; color:#6b7280; font-weight:700; margin-bottom:2px; line-height:1.25;">
                    {mode_info['icon']} 直前ターン（プレイヤー{latest['player']} / ゲージ変動: {delta_badge}{timeout_tag}）
                </div>
                <div style="font-size:0.92rem; font-weight:700; color:#1f2937; margin-bottom:3px; line-height:1.3;">
                    📝 要約：{safe_summary}
                </div>
                <div style="font-size:1.1rem; font-weight:800; color:#111827; line-height:1.3;">
                    💬 「{safe_comment}」
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        "<div style='font-size:0.95rem; font-weight:700; color:#111827; margin:2px 0 0 0;'>📜 発言ログ履歴</div>",
        unsafe_allow_html=True,
    )
    with st.container(height=165, border=True):
        if not st.session_state.history:
            st.caption("まだ発言履歴はありません。")
        else:
            for item in st.session_state.history:
                p_icon = "🔵" if item["player"] == "A" else "🔴"
                p_color = "#1d4ed8" if item["player"] == "A" else "#dc2626"
                tags = []
                if item["is_penalty"]:
                    tags.append("⚠️沈黙ペナルティ")
                if item["is_timeout"]:
                    tags.append("⏰時間切れ")
                tag_str = f" [{' / '.join(tags)}]" if tags else ""

                safe_text = html.escape(item["text"]).replace("\n", "<br>")
                safe_sum = html.escape(item["summary"])
                safe_com = html.escape(item["comment"])
                display_delta = (
                    -item["score_delta"]
                    if mode_type == "versus" and item["player"] == "B"
                    else item["score_delta"]
                )

                st.markdown(
                    f"""
                    <div style="padding:6px 10px; margin-bottom:6px; border-radius:8px; background:#f8fafc; border-left:4px solid {p_color};">
                        <div style="font-size:0.8rem; font-weight:700; color:{p_color};">
                            #{item['turn']} {p_icon} プレイヤー{item['player']}{html.escape(tag_str)}
                            <span style="color:#4b5563; font-weight:600; margin-left:6px;">(変動 {display_delta:+d}% → {item['gauge_after']}%)</span>
                        </div>
                        <div style="margin:3px 0 4px 0; color:#111827; font-size:0.9rem; line-height:1.35;">{safe_text}</div>
                        <div style="font-size:0.8rem; color:#374151; background:#ffffff; padding:4px 8px; border-radius:6px; border:1px solid #e5e7eb;">
                            <b>🤖 要約:</b> {safe_sum} ／ <b>判定:</b> {safe_com}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.divider()

    # ------------------------------------------
    # 下段：操作エリア（ターン交代制）
    # ------------------------------------------
    player = st.session_state.current_player
    p_icon = "🔵" if player == "A" else "🔴"
    p_color = "#1d4ed8" if player == "A" else "#dc2626"

    if st.session_state.api_error_message:
        st.error(st.session_state.api_error_message)

    turn_header_left, turn_header_right = st.columns([3, 1])
    with turn_header_left:
        st.markdown(
            f"<h4 style='margin:0; padding:0; font-size:1.15rem; color:{p_color};'>{p_icon} プレイヤー{player}のターン</h4>",
            unsafe_allow_html=True,
        )
    with turn_header_right:
        render_turn_timer_fragment()

    # ターンごとに一意なキーを使い、ターン交代時に入力欄を確実に空にする
    input_key = f"turn_input_{st.session_state.turn_count}"
    user_text = st.text_area(
        label=f"プレイヤー{player}の発言を入力してください",
        key=input_key,
        height=85,
        placeholder="ここに意見を入力してください（空白を除き5文字未満は沈黙ペナルティになります）",
    )

    # 60秒到達時の入力途中テキスト自動確定JSを埋め込む（APIエラー時は自動送信停止）
    auto_submit_enabled = (
        not st.session_state.auto_submit_paused
        and st.session_state.api_error_message is None
    )
    if st.session_state.turn_start_time is not None:
        render_auto_submit_js(
            st.session_state.turn_start_time,
            st.session_state.turn_count,
            enabled=auto_submit_enabled,
        )

    btn_col, audio_col = st.columns([1, 2])
    with btn_col:
        submit_btn_key = f"submit_btn_{st.session_state.turn_count}"
        if st.button(
            "✅ 発言確定",
            key=submit_btn_key,
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("🤖 AI審判が判定中..."):
                process_turn_submission(user_text, forced_timeout=False)
            st.rerun()
    with audio_col:
        if "audio_enabled_checkbox" not in st.session_state:
            st.session_state["audio_enabled_checkbox"] = st.session_state.audio_enabled
        audio_enabled = st.checkbox(
            "🔊 音声・SEを有効にする",
            key="audio_enabled_checkbox",
        )
        st.session_state.audio_enabled = audio_enabled

    # 判定確定直後のSE・AI審判コメント読み上げ（ターン切替直後の1回のみ再生）
    if latest is None:
        render_feedback_audio_js(
            turn_count=st.session_state.turn_count,
            comment="",
            display_delta=0,
            is_penalty=False,
            mode_name=st.session_state.mode_name,
            enabled=audio_enabled,
            has_feedback=False,
        )
    else:
        latest_display_delta = (
            -latest["score_delta"]
            if mode_type == "versus" and latest["player"] == "B"
            else latest["score_delta"]
        )
        render_feedback_audio_js(
            turn_count=st.session_state.turn_count,
            comment=latest["comment"],
            display_delta=latest_display_delta,
            is_penalty=bool(latest.get("is_penalty", False)),
            mode_name=st.session_state.mode_name,
            enabled=audio_enabled,
            has_feedback=True,
        )


# ==========================================
# 画面3：試合終了・結果発表画面
# ==========================================
def render_result_page() -> None:
    mode_info = get_mode_info()
    mode_type = mode_info["type"]
    gauge = st.session_state.gauge

    st.markdown(f"# 🏆 {APP_TITLE} — 試合終了・結果発表")
    st.caption(
        f"{mode_info['icon']} {st.session_state.mode_name} ｜ 📚 {st.session_state.genre}"
    )

    safe_topic = html.escape(st.session_state.topic)
    st.markdown(
        f"""
        <div style="padding:12px 16px; border-radius:10px; background:#f8fafc; border-left:6px solid #2563eb; margin-bottom:16px;">
            <div style="font-size:0.8rem; color:#64748b; font-weight:700;">📌 お題</div>
            <div style="font-size:1.25rem; font-weight:800; color:#0f172a;">{safe_topic}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 初回表示時にAI審判の総括を取得
    if st.session_state.final_summary is None and st.session_state.api_error_message is None:
        with st.spinner("🤖 AI審判が試合全体を総括しています..."):
            try:
                summary_obj = generate_match_summary()
                st.session_state.final_summary = summary_obj.model_dump()
            except Exception as exc:
                st.session_state.api_error_message = format_api_error(exc)

    # 最終結果表示
    if mode_type == "versus":
        a_pct = gauge
        b_pct = 100 - gauge
        if a_pct > b_pct:
            headline = "🎉 勝者：プレイヤーA！"
            banner_bg, banner_border = "#eff6ff", "#2563eb"
        elif b_pct > a_pct:
            headline = "🎉 勝者：プレイヤーB！"
            banner_bg, banner_border = "#fef2f2", "#dc2626"
        else:
            headline = "🤝 結果：引き分け！"
            banner_bg, banner_border = "#f3f4f6", "#6b7280"

        st.markdown(
            f"""
            <div style="padding:20px; border-radius:12px; background:{banner_bg}; border:2px solid {banner_border}; text-align:center; margin-bottom:16px;">
                <div style="font-size:1.8rem; font-weight:900; color:#111827;">{headline}</div>
                <div style="font-size:1.2rem; font-weight:700; color:#374151; margin-top:6px;">
                    🔵 プレイヤーA: {a_pct}% 対 🔴 プレイヤーB: {b_pct}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        conclusion_text = ""
        if st.session_state.final_summary:
            conclusion_text = st.session_state.final_summary.get("final_conclusion", "")
        safe_conclusion = html.escape(conclusion_text) if conclusion_text else "（総括生成待ち）"

        st.markdown(
            f"""
            <div style="padding:20px; border-radius:12px; background:#ecfdf5; border:2px solid #10b981; margin-bottom:16px;">
                <div style="text-align:center; font-size:1.8rem; font-weight:900; color:#065f46;">
                    🤝 最終達成度：{gauge}%
                </div>
                <div style="margin-top:12px; padding:12px 16px; background:#ffffff; border-radius:8px; border:1px solid #a7f3d0;">
                    <div style="font-size:0.85rem; font-weight:700; color:#047857;">💡 共同作成された最終結論</div>
                    <div style="font-size:1.1rem; font-weight:700; color:#111827; margin-top:4px;">{safe_conclusion}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_gauge(gauge, mode_type)
    st.divider()

    # AI審判の総括コメント（4項目構成）
    st.markdown("### 🤖 AI審判の総括コメント")

    if st.session_state.api_error_message:
        st.error(st.session_state.api_error_message)
        if st.button("🔄 総括コメントを再取得する"):
            st.session_state.api_error_message = None
            st.session_state.final_summary = None
            st.rerun()
    elif st.session_state.final_summary:
        s = st.session_state.final_summary
        if mode_type == "coop":
            cards = [
                ("⚡ 最大のターニングポイント", s["turning_point"]),
                ("🔵 プレイヤーAの貢献", s["player_a_review"]),
                ("🔴 プレイヤーBの貢献", s["player_b_review"]),
                ("🔭 審判からの第3の視点", s["third_perspective"]),
            ]
        else:
            if gauge > 50:
                cards = [
                    ("⚡ 勝敗の決定打", s["turning_point"]),
                    ("🏅 勝者への称賛（プレイヤーA）", s["player_a_review"]),
                    ("📈 敗者へのフォローと改善点（プレイヤーB）", s["player_b_review"]),
                    ("🔭 審判からの第3の視点", s["third_perspective"]),
                ]
            elif gauge < 50:
                cards = [
                    ("⚡ 勝敗の決定打", s["turning_point"]),
                    ("🏅 勝者への称賛（プレイヤーB）", s["player_b_review"]),
                    ("📈 敗者へのフォローと改善点（プレイヤーA）", s["player_a_review"]),
                    ("🔭 審判からの第3の視点", s["third_perspective"]),
                ]
            else:
                cards = [
                    ("⚡ 勝敗の決定打", s["turning_point"]),
                    ("🔵 プレイヤーAへの講評", s["player_a_review"]),
                    ("🔴 プレイヤーBへの講評", s["player_b_review"]),
                    ("🔭 審判からの第3の視点", s["third_perspective"]),
                ]

        col_l, col_r = st.columns(2)
        for idx, (title, body) in enumerate(cards):
            target_col = col_l if idx % 2 == 0 else col_r
            with target_col:
                st.markdown(
                    f"""
                    <div style="padding:14px 16px; border-radius:10px; background:#f9fafb; border:1px solid #e5e7eb; margin-bottom:12px; min-height:110px;">
                        <div style="font-size:0.95rem; font-weight:800; color:#1f2937; margin-bottom:6px;">{html.escape(title)}</div>
                        <div style="font-size:0.95rem; color:#374151; line-height:1.5;">{html.escape(body)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # 発言ログの振り返り（折りたたみ）
    with st.expander(f"📜 全発言ログを振り返る（全{len(st.session_state.history)}ターン）"):
        if not st.session_state.history:
            st.caption("発言記録はありませんでした。")
        else:
            for item in st.session_state.history:
                p_icon = "🔵" if item["player"] == "A" else "🔴"
                display_delta = (
                    -item["score_delta"]
                    if mode_type == "versus" and item["player"] == "B"
                    else item["score_delta"]
                )
                st.markdown(
                    f"**#{item['turn']} {p_icon} プレイヤー{item['player']}** "
                    f"（変動 `{display_delta:+d}%`）: {item['text']}\n\n"
                    f"> 🤖 要約：{item['summary']} ／ 判定：{item['comment']}"
                )

    st.divider()

    if st.button("🏠 トップページへ戻る", type="primary", use_container_width=True):
        reset_all_state()
        st.rerun()


# ==========================================
# エントリポイント
# ==========================================
def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🎙️",
        layout="wide",
    )
    init_session_state()

    phase = st.session_state.phase
    if phase == "top":
        render_top_page()
    elif phase == "battle":
        render_battle_page()
    elif phase == "result":
        render_result_page()
    else:
        reset_all_state()
        st.rerun()


if __name__ == "__main__":
    main()