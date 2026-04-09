"""
멀티유저/멀티세션 RAG 챗봇 (Supabase + OpenAI/Anthropic/Gemini)
실행: streamlit run multi-users-ref.py
권장 환경 변수: SUPABASE_URL, SUPABASE_ANON_KEY (없으면 사이드바 입력 가능)
"""

from __future__ import annotations

import logging
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

try:
    from langchain_anthropic import ChatAnthropic
except Exception:
    ChatAnthropic = None  # type: ignore

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except Exception:
    ChatGoogleGenerativeAI = None  # type: ignore


LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
_log_path = LOG_DIR / f"multi_users_{datetime.now(timezone.utc).strftime('%Y%m%d')}.log"

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[logging.FileHandler(_log_path, encoding="utf-8")],
)
logger = logging.getLogger("multi_users_ref")

ROOT = Path(__file__).resolve().parents[2]
LOGO_CANDIDATES = [
    Path(__file__).resolve().parent / "영인로고.png",
    ROOT / "4주차" / "code" / "영인로고.png",
]

EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
BATCH_SIZE = 10
OPENAI_MODELS = ["gpt-4o-mini", "gpt-4o"]
ANTHROPIC_MODELS = ["claude-3-5-sonnet-latest", "claude-3-5-haiku-latest"]
GEMINI_MODELS = ["gemini-1.5-flash", "gemini-1.5-pro"]


def normalize_secret_value(value: str) -> str:
    if value is None:
        return ""
    # 복붙 시 섞이기 쉬운 유니코드 대시/스마트 따옴표/제로폭 문자 정리
    normalized = (
        value.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u200b", "")
        .replace("\ufeff", "")
        .strip()
    )
    if normalized.lower().startswith("bearer "):
        normalized = normalized[7:].strip()
    # 앞뒤 따옴표가 포함된 채 복붙된 경우 제거
    if len(normalized) >= 2 and normalized[0] == normalized[-1] and normalized[0] in ("'", '"'):
        normalized = normalized[1:-1].strip()
    return normalized


def is_ascii_text(value: str) -> bool:
    try:
        value.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def is_auth_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "401" in text
        or "invalid_api_key" in text
        or "incorrect api key" in text
        or "authenticationerror" in text
        or "unauthorized" in text
    )


def _resolve_supabase_value(env_key: str, state_key: str) -> str:
    env_value = normalize_secret_value(os.getenv(env_key) or "")
    state_value = normalize_secret_value(st.session_state.get(state_key, "") or "")
    return env_value or state_value


def _resolve_provider_api_key(provider: str) -> str:
    env_keys = {
        "OpenAI": "OPENAI_API_KEY",
        "Anthropic": "ANTHROPIC_API_KEY",
        "Gemini": "GOOGLE_API_KEY",
    }
    state_keys = {
        "OpenAI": "openai_api_key",
        "Anthropic": "anthropic_api_key",
        "Gemini": "gemini_api_key",
    }
    env_value = normalize_secret_value(os.getenv(env_keys.get(provider, ""), "") or "")
    state_value = normalize_secret_value(st.session_state.get(state_keys.get(provider, ""), "") or "")
    return env_value or state_value


def format_vector_for_supabase(vec: list[float]) -> str:
    return "[" + ",".join(str(float(x)) for x in vec) + "]"


def ensure_session(sb: Client, user_id: str, session_id: str, title: str = "새 세션") -> None:
    row = (
        sb.table("chat_sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    if not row.data:
        sb.table("chat_sessions").insert({"id": session_id, "user_id": user_id, "title": title}).execute()


def fetch_sessions(sb: Client, user_id: str) -> list[dict[str, Any]]:
    r = (
        sb.table("chat_sessions")
        .select("id,title,created_at")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )
    return r.data or []


def load_messages_from_db(sb: Client, user_id: str, session_id: str) -> list[dict[str, str]]:
    r = (
        sb.table("chat_messages")
        .select("role,content")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .order("created_at")
        .execute()
    )
    return [{"role": x["role"], "content": x["content"]} for x in (r.data or [])]


def append_message_db(sb: Client, user_id: str, session_id: str, role: str, content: str) -> None:
    sb.table("chat_messages").insert(
        {"user_id": user_id, "session_id": session_id, "role": role, "content": content}
    ).execute()


def update_session_title(sb: Client, user_id: str, session_id: str, title: str) -> None:
    sb.table("chat_sessions").update({"title": title}).eq("user_id", user_id).eq("id", session_id).execute()


def delete_session(sb: Client, user_id: str, session_id: str) -> None:
    sb.table("chat_sessions").delete().eq("user_id", user_id).eq("id", session_id).execute()


def retrieve_by_rpc(
    sb: Client, embeddings: OpenAIEmbeddings, user_id: str, session_id: str, query: str, k: int = 5
) -> list[Document]:
    try:
        qe = embeddings.embed_query(query)
        if len(qe) != EMBED_DIM:
            logger.warning("임베딩 차원 불일치: %s", len(qe))
        r = sb.rpc(
            "match_vector_documents",
            {
                "query_embedding": qe,
                "match_count": k,
                "filter_user_id": user_id,
                "filter_session_id": session_id,
            },
        ).execute()
        docs: list[Document] = []
        for row in r.data or []:
            meta = dict(row.get("metadata") or {})
            meta["file_name"] = row.get("file_name")
            meta["similarity"] = row.get("similarity")
            docs.append(Document(page_content=row["content"], metadata=meta))
        return docs
    except Exception as exc:
        logger.warning("match_vector_documents RPC 실패: %s", exc)
        return []


def insert_vector_batch(
    sb: Client,
    user_id: str,
    session_id: str,
    chunks: list[tuple[str, list[float], dict[str, Any], str]],
) -> None:
    for i in range(0, len(chunks), BATCH_SIZE):
        rows = []
        for content, emb, metadata, file_name in chunks[i : i + BATCH_SIZE]:
            rows.append(
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "content": content,
                    "embedding": format_vector_for_supabase(emb),
                    "metadata": metadata,
                    "file_name": file_name,
                }
            )
        sb.table("vector_documents").insert(rows).execute()


def process_pdf_files(
    sb: Client,
    embeddings: OpenAIEmbeddings,
    user_id: str,
    session_id: str,
    files: list[Any],
    file_names: list[str],
) -> None:
    if not files:
        return
    ensure_session(sb, user_id, session_id)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=120)
    all_chunks: list[tuple[str, list[float], dict[str, Any], str]] = []
    for upload, fname in zip(files, file_names):
        suffix = Path(fname).suffix.lower() or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(upload.getvalue())
            tmp_path = tmp.name
        try:
            pages = PyPDFLoader(tmp_path).load()
            splits = splitter.split_documents(pages)
            for doc in splits:
                text = doc.page_content or ""
                if not text.strip():
                    continue
                meta = dict(doc.metadata or {})
                meta["file_name"] = fname
                emb = embeddings.embed_documents([text])[0]
                all_chunks.append((text, emb, meta, fname))
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    if all_chunks:
        insert_vector_batch(sb, user_id, session_id, all_chunks)


def generate_session_title(llm: Any, user_msg: str, assistant_msg: str) -> str:
    r = llm.invoke(
        [
            SystemMessage(
                content="첫 질문과 답변을 바탕으로 짧은 한국어 세션 제목을 한 줄로만 출력하세요. 따옴표 없이 40자 이내."
            ),
            HumanMessage(content=f"질문:\n{user_msg[:4000]}\n\n답변:\n{assistant_msg[:4000]}"),
        ]
    )
    t = (getattr(r, "content", "") or "").strip().replace("\n", " ")
    return (t[:80] or "새 세션") if t else "새 세션"


def suggest_followups(llm: Any, question: str, answer: str) -> str:
    r = llm.invoke(
        [
            SystemMessage(
                content="사용자가 이어서 물어보면 좋은 질문을 정확히 3개, 한국어로, 번호 1. 2. 3. 형식으로만 출력하세요."
            ),
            HumanMessage(content=f"질문: {question[:2000]}\n\n답변: {answer[:4000]}"),
        ]
    )
    return (getattr(r, "content", "") or "").strip()


def build_llm(provider: str, model: str, api_key: str, streaming: bool = False) -> Any:
    if provider == "OpenAI":
        return ChatOpenAI(model=model, temperature=0.2, api_key=api_key, streaming=streaming)
    if provider == "Anthropic":
        if ChatAnthropic is None:
            raise RuntimeError("langchain-anthropic 패키지가 설치되어 있지 않습니다.")
        return ChatAnthropic(model=model, temperature=0.2, anthropic_api_key=api_key, streaming=streaming)
    if provider == "Gemini":
        if ChatGoogleGenerativeAI is None:
            raise RuntimeError("langchain-google-genai 패키지가 설치되어 있지 않습니다.")
        return ChatGoogleGenerativeAI(model=model, temperature=0.2, google_api_key=api_key)
    raise RuntimeError(f"지원하지 않는 provider: {provider}")


def stream_tokens(llm: Any, messages: list[Any]) -> Iterator[str]:
    for chunk in llm.stream(messages):
        c = getattr(chunk, "content", None)
        if c:
            yield c


def apply_ref_ui_css() -> None:
    st.markdown(
        """
        <style>
        h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
        h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
        h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
        div[data-testid="stChatMessage"] { padding: 0.75rem 1rem; border-radius: 8px; }
        button[kind="primary"] { background-color: #ff69b4 !important; color: white !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    logo_path = next((p for p in LOGO_CANDIDATES if p.is_file()), None)
    left, mid, _ = st.columns([1, 2, 1])
    with left:
        if logo_path:
            st.image(str(logo_path), width=180)
        else:
            st.markdown("### 📚")
    with mid:
        st.markdown(
            """
            <div style="text-align:center;font-size:3rem !important;line-height:1.2;">
            <span style="color:#1f77b4 !important;">PDF 기반</span>
            <span style="color:#ffd700 !important;"> 멀티유저 멀티세션</span>
            <br/>
            <span style="color:#ff69b4 !important;">RAG 챗봇</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def init_session_state() -> None:
    defaults = {
        "messages": [],
        "session_id": str(uuid.uuid4()),
        "session_select_token": None,
        "sb_key": 0,
        "_loaded_pick": None,
        "rag_on": True,
        "uploaded_names": [],
        "auth_user": None,
        "auth_access_token": None,
        "auth_refresh_token": None,
        "llm_provider": "OpenAI",
        "llm_model": OPENAI_MODELS[0],
        "openai_api_key": "",
        "anthropic_api_key": "",
        "gemini_api_key": "",
        "supabase_url_input": "",
        "supabase_anon_key_input": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_screen() -> None:
    st.session_state.messages = []
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.uploaded_names = []
    st.session_state.session_select_token = None
    st.session_state._loaded_pick = None
    st.session_state.sb_key += 1


def session_label(s: dict[str, Any]) -> str:
    sid = str(s.get("id", ""))
    return f"{s.get('title', '제목 없음')} ({sid[:8]}…)"


def active_api_key(provider: str) -> str:
    return _resolve_provider_api_key(provider)


def ensure_auth_session(sb: Client) -> None:
    at = st.session_state.auth_access_token
    rt = st.session_state.auth_refresh_token
    if at and rt:
        try:
            sb.auth.set_session(at, rt)
        except Exception:
            pass


def sidebar_auth(sb: Client) -> None:
    st.markdown("### 사용자 인증")
    if st.session_state.auth_user:
        email = st.session_state.auth_user.get("email", "(unknown)")
        st.success(f"로그인됨: {email}")
        if st.button("로그아웃", use_container_width=True):
            try:
                sb.auth.sign_out()
            except Exception:
                pass
            st.session_state.auth_user = None
            st.session_state.auth_access_token = None
            st.session_state.auth_refresh_token = None
            reset_screen()
            st.rerun()
        return

    login_tab, signup_tab = st.tabs(["로그인", "회원가입"])
    with login_tab:
        login_email = st.text_input("Login ID (email)", key="login_email")
        login_pw = st.text_input("Password", type="password", key="login_pw")
        if st.button("로그인", use_container_width=True, key="btn_login"):
            try:
                res = sb.auth.sign_in_with_password({"email": login_email, "password": login_pw})
                user = getattr(res, "user", None)
                session = getattr(res, "session", None)
                if not user:
                    st.error("로그인 실패: 계정을 확인하세요.")
                    return
                st.session_state.auth_user = {"id": str(user.id), "email": user.email}
                if session:
                    st.session_state.auth_access_token = session.access_token
                    st.session_state.auth_refresh_token = session.refresh_token
                st.success("로그인 성공")
                st.rerun()
            except Exception as exc:
                st.error(f"로그인 실패: {exc}")
    with signup_tab:
        signup_email = st.text_input("새 Login ID (email)", key="signup_email")
        signup_pw = st.text_input("새 Password", type="password", key="signup_pw")
        if st.button("회원가입", use_container_width=True, key="btn_signup"):
            try:
                sb.auth.sign_up({"email": signup_email, "password": signup_pw})
                st.success("회원가입 요청 완료. 이메일 인증 설정 시 메일을 확인하세요.")
            except Exception as exc:
                st.error(f"회원가입 실패: {exc}")


def main() -> None:
    st.set_page_config(page_title="PDF 기반 멀티유저 멀티세션 RAG 챗봇", page_icon="📚", layout="wide")
    apply_ref_ui_css()
    init_session_state()
    render_header()
    st.markdown("---")

    with st.sidebar:
        st.markdown("### Supabase 연결")
        st.session_state.supabase_url_input = st.text_input(
            "SUPABASE_URL (선택 입력)", value=st.session_state.supabase_url_input
        )
        st.session_state.supabase_anon_key_input = st.text_input(
            "SUPABASE_ANON_KEY (선택 입력)",
            type="password",
            value=st.session_state.supabase_anon_key_input,
        )

    try:
        supabase_url = _resolve_supabase_value("SUPABASE_URL", "supabase_url_input")
        supabase_anon_key = _resolve_supabase_value(
            "SUPABASE_ANON_KEY", "supabase_anon_key_input"
        )
        if not supabase_url or not supabase_anon_key:
            st.error(
                "Supabase 초기화 실패: SUPABASE_URL / SUPABASE_ANON_KEY가 필요합니다. "
                "환경 변수로 설정하거나 사이드바에 입력해 주세요."
            )
            st.stop()
        sb = create_client(supabase_url, supabase_anon_key)
        ensure_auth_session(sb)
    except Exception as exc:
        st.error(f"Supabase 초기화 실패: {exc}")
        st.stop()

    with st.sidebar:
        sidebar_auth(sb)
        st.markdown("---")
        st.markdown("### API 키 입력")
        st.session_state.openai_api_key = normalize_secret_value(
            st.text_input(
                "OpenAI API Key (선택 입력, 없으면 OPENAI_API_KEY 사용)",
                type="password",
                value=st.session_state.openai_api_key,
            )
        )
        st.session_state.anthropic_api_key = normalize_secret_value(
            st.text_input(
                "Anthropic API Key (선택 입력, 없으면 ANTHROPIC_API_KEY 사용)",
                type="password",
                value=st.session_state.anthropic_api_key,
            )
        )
        st.session_state.gemini_api_key = normalize_secret_value(
            st.text_input(
                "Gemini API Key (선택 입력, 없으면 GOOGLE_API_KEY 사용)",
                type="password",
                value=st.session_state.gemini_api_key,
            )
        )

        st.markdown("---")
        st.markdown("### 모델 설정")
        provider = st.selectbox("LLM Provider", ["OpenAI", "Anthropic", "Gemini"], index=["OpenAI", "Anthropic", "Gemini"].index(st.session_state.llm_provider))
        st.session_state.llm_provider = provider
        model_options = OPENAI_MODELS if provider == "OpenAI" else ANTHROPIC_MODELS if provider == "Anthropic" else GEMINI_MODELS
        if st.session_state.llm_model not in model_options:
            st.session_state.llm_model = model_options[0]
        st.session_state.llm_model = st.selectbox("LLM Model", model_options, index=model_options.index(st.session_state.llm_model))
        st.session_state.rag_on = st.radio("RAG (PDF 검색)", ["RAG 사용", "사용 안 함"], index=0 if st.session_state.rag_on else 1) == "RAG 사용"

    if not st.session_state.auth_user:
        st.info("사이드바에서 로그인 또는 회원가입 후 사용하세요.")
        st.stop()

    user_id = st.session_state.auth_user["id"]
    key_for_llm = active_api_key(st.session_state.llm_provider)
    if not key_for_llm:
        st.warning(f"{st.session_state.llm_provider} API Key를 입력하세요.")
        st.stop()
    if not is_ascii_text(key_for_llm):
        st.error(
            f"{st.session_state.llm_provider} API Key에 ASCII가 아닌 문자가 포함되어 있습니다. "
            "키를 다시 복사해 붙여넣어 주세요."
        )
        st.stop()

    embeddings = None
    openai_embed_key = _resolve_provider_api_key("OpenAI")
    if openai_embed_key:
        if not is_ascii_text(openai_embed_key):
            st.error("OpenAI API Key에 ASCII가 아닌 문자가 포함되어 있습니다. 키를 다시 입력해 주세요.")
            st.stop()
        embeddings = OpenAIEmbeddings(model=EMBED_MODEL, api_key=openai_embed_key)
    elif st.session_state.rag_on:
        st.warning("RAG를 쓰려면 OpenAI API Key가 필요합니다. (임베딩 모델 고정)")
        st.stop()

    sessions = fetch_sessions(sb, user_id)
    labels_to_id = {session_label(s): s["id"] for s in sessions}
    labels = list(labels_to_id.keys())
    placeholder = "── 목록에서 세션을 고르면 자동 로드 ──"
    options = [placeholder] + labels if labels else [placeholder]

    with st.sidebar:
        st.markdown("---")
        st.markdown("### 세션 관리")
        pick = st.selectbox("세션 선택 (변경 시 자동 로드)", options=options, key=f"session_select_box_{st.session_state.sb_key}")
        if labels and pick != placeholder and pick in labels_to_id:
            sid = labels_to_id[pick]
            if st.session_state._loaded_pick != pick:
                st.session_state._loaded_pick = pick
                st.session_state.session_select_token = sid
                st.session_state.session_id = sid
                st.session_state.messages = load_messages_from_db(sb, user_id, sid)
                st.rerun()

        c1, c2 = st.columns(2)
        with c1:
            if st.button("세션저장", use_container_width=True):
                msgs = st.session_state.messages
                if len(msgs) < 2:
                    st.warning("저장하려면 최소 한 번의 질문/답변이 필요합니다.")
                else:
                    llm_plain = build_llm(st.session_state.llm_provider, st.session_state.llm_model, key_for_llm, streaming=False)
                    u0 = next((m["content"] for m in msgs if m["role"] == "user"), "")
                    a0 = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
                    new_title = generate_session_title(llm_plain, u0, a0)
                    try:
                        ensure_session(sb, user_id, st.session_state.session_id)
                        dup = sb.rpc(
                            "duplicate_session_as_snapshot",
                            {
                                "p_user_id": user_id,
                                "p_source_session_id": st.session_state.session_id,
                                "p_new_title": new_title,
                            },
                        ).execute()
                        new_id = dup.data if isinstance(dup.data, str) else None
                        st.success(f"새 세션으로 저장했습니다. 제목: {new_title}")
                        if new_id:
                            st.caption(f"새 세션 ID: {new_id}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"세션 저장 실패: {exc}")
        with c2:
            if st.button("세션로드", use_container_width=True):
                if not labels or pick == placeholder or pick not in labels_to_id:
                    st.warning("불러올 세션을 선택하세요.")
                else:
                    sid = labels_to_id[pick]
                    st.session_state.session_id = sid
                    st.session_state.messages = load_messages_from_db(sb, user_id, sid)
                    st.success("세션을 불러왔습니다.")
                    st.rerun()

        if st.button("세션삭제", use_container_width=True):
            if not labels or pick == placeholder or pick not in labels_to_id:
                st.warning("삭제할 세션을 선택하세요.")
            else:
                sid = labels_to_id[pick]
                delete_session(sb, user_id, sid)
                if st.session_state.session_id == sid:
                    reset_screen()
                st.success("세션을 삭제했습니다.")
                st.rerun()

        if st.button("화면초기화", use_container_width=True):
            reset_screen()
            st.rerun()

        if st.button("vectordb", use_container_width=True):
            r = (
                sb.table("vector_documents")
                .select("file_name")
                .eq("user_id", user_id)
                .eq("session_id", st.session_state.session_id)
                .execute()
            )
            names = sorted({row["file_name"] for row in (r.data or [])})
            st.text_area("현재 세션 벡터 DB 파일명", "\n".join(names) if names else "(없음)")

        st.markdown("---")
        st.markdown("### PDF 업로드")
        uploads = st.file_uploader("PDF (다중 선택)", type=["pdf"], accept_multiple_files=True)
        if st.button("파일 처리하기") and uploads:
            if embeddings is None:
                st.error("파일 임베딩을 위해 OpenAI API Key가 필요합니다.")
            else:
                try:
                    process_pdf_files(sb, embeddings, user_id, st.session_state.session_id, list(uploads), [u.name for u in uploads])
                    st.success("파일 처리 및 벡터 저장 완료")
                except Exception as exc:
                    st.error(f"파일 처리 실패: {exc}")

    if prompt := st.chat_input("메시지를 입력하세요"):
        ensure_session(sb, user_id, st.session_state.session_id)
        st.session_state.messages.append({"role": "user", "content": prompt})
        append_message_db(sb, user_id, st.session_state.session_id, "user", prompt)

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        prompt = st.session_state.messages[-1]["content"]
        ctx_docs: list[Document] = []
        if st.session_state.rag_on and embeddings is not None:
            ctx_docs = retrieve_by_rpc(sb, embeddings, user_id, st.session_state.session_id, prompt, k=5)

        context_text = "\n\n".join(f"[{d.metadata.get('file_name', '?')}]\n{d.page_content}" for d in ctx_docs)
        sys_parts = [
            "당신은 친절한 한국어 어시스턴트입니다.",
            "제공된 문맥이 있으면 우선 사용하고, 없거나 부족하면 일반 지식으로 답하되 출처를 명확히 하세요.",
        ]
        if context_text:
            sys_parts.append("다음은 검색된 문서 문맥입니다:\n" + context_text)
        system_msg = SystemMessage(content="\n\n".join(sys_parts))

        lc_messages: list[Any] = [system_msg]
        for hm in st.session_state.messages:
            if hm["role"] == "user":
                lc_messages.append(HumanMessage(content=hm["content"]))
            elif hm["role"] == "assistant":
                lc_messages.append(AIMessage(content=hm["content"]))

        try:
            llm_stream = build_llm(
                st.session_state.llm_provider,
                st.session_state.llm_model,
                key_for_llm,
                streaming=True,
            )
            llm_plain = build_llm(
                st.session_state.llm_provider,
                st.session_state.llm_model,
                key_for_llm,
                streaming=False,
            )

            with st.chat_message("assistant"):
                holder = st.empty()
                full = ""
                for piece in stream_tokens(llm_stream, lc_messages):
                    full += piece
                    holder.markdown(full + "▌")
                holder.markdown(full)

                follow = suggest_followups(llm_plain, prompt, full)
                combined = full + "\n\n---\n**이어서 물어볼 만한 질문**\n\n" + follow
                holder.markdown(combined)
        except Exception as exc:
            if is_auth_error(exc):
                combined = (
                    f"{st.session_state.llm_provider} API 인증에 실패했습니다. "
                    "API Key를 다시 확인해 주세요."
                )
            else:
                combined = f"모델 호출 중 오류가 발생했습니다: {exc}"
            with st.chat_message("assistant"):
                st.error(combined)

        st.session_state.messages.append({"role": "assistant", "content": combined})
        append_message_db(sb, user_id, st.session_state.session_id, "assistant", combined)

        user_msgs = [m for m in st.session_state.messages if m["role"] == "user"]
        asst_msgs = [m for m in st.session_state.messages if m["role"] == "assistant"]
        if len(user_msgs) == 1 and len(asst_msgs) == 1:
            try:
                t = generate_session_title(llm_plain, user_msgs[0]["content"], asst_msgs[0]["content"])
                update_session_title(sb, user_id, st.session_state.session_id, t)
            except Exception as exc:
                logger.warning("제목 자동 생성 실패: %s", exc)

        st.rerun()


if __name__ == "__main__":
    main()
